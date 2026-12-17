"""Real Qwen3 (0.6B & 8B) Native GGML Q4_K Quantizer, Pure-Python BPE Tokenizer,
and Live Batched Decode Engine with 1/64 Randomized-Phase Judge, Active-Prefix
Mind-Git Rollback, and Live Dual-GPU Hot-Swap Streaming.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import queue
import struct
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Callable, Dict, Iterator, List, Optional, Tuple
from uuid import uuid4

import numpy as np

from .runtime_bridge import JudgeResult, SpecSassRuntime


# ============================================================================
# 1. Exact Native GGML_TYPE_Q4_K Quantizer & CPU Reference Dequantizer
# ============================================================================
def quantize_f32_to_q4k(W_f32: np.ndarray) -> np.ndarray:
    """Vectorized exact GGML Q4_K quantization (144 bytes / 256 weights).

    Matches `struct BlockQ4K` in `kernels/q4k_gemm_sm86.cu` and `00-engine` bit-for-bit:
      w = d * sc * q4 - dmin * m
    """
    M, K = W_f32.shape
    assert K % 256 == 0, f"K={K} must be divisible by 256 for GGML Q4_K"
    nb = K // 256
    x = np.ascontiguousarray(W_f32, dtype=np.float32).reshape(M, nb, 8, 32)

    w_min = np.minimum(0.0, x.min(axis=-1))
    w_max = x.max(axis=-1)
    span = np.maximum(w_max - w_min, 1e-8)
    scales_f = span / 15.0
    mins_f = -w_min

    max_s = np.maximum(scales_f.max(axis=-1), 1e-12)
    max_m = np.maximum(mins_f.max(axis=-1), 1e-12)

    d_f16 = (max_s / 63.0).astype(np.float16)
    dm_f16 = (max_m / 63.0).astype(np.float16)
    d = np.maximum(d_f16.astype(np.float32), 1e-12)[..., None]
    dm = np.maximum(dm_f16.astype(np.float32), 1e-12)[..., None]

    sc = np.clip(np.rint(scales_f / d), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(mins_f / dm), 0, 63).astype(np.uint8)

    eff_s = np.maximum(d * sc.astype(np.float32), 1e-12)[..., None]
    eff_m = (dm * mn.astype(np.float32))[..., None]

    q4 = np.clip(np.rint((x + eff_m) / eff_s), 0, 15).astype(np.uint8)

    out = np.zeros((M, nb, 144), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(M, nb, 2)
    out[:, :, 2:4] = dm_f16.view(np.uint8).reshape(M, nb, 2)

    out[:, :, 4:8] = (sc[:, :, 0:4] & 0x3F) | ((sc[:, :, 4:8] & 0x30) << 2)
    out[:, :, 8:12] = (mn[:, :, 0:4] & 0x3F) | ((mn[:, :, 4:8] & 0x30) << 2)
    out[:, :, 12:16] = (sc[:, :, 4:8] & 0x0F) | ((mn[:, :, 4:8] & 0x0F) << 4)

    for c in range(4):
        lo = q4[:, :, 2 * c, :]
        hi = q4[:, :, 2 * c + 1, :]
        out[:, :, 16 + c * 32 : 16 + (c + 1) * 32] = (lo & 0x0F) | ((hi & 0x0F) << 4)

    return np.ascontiguousarray(out.reshape(-1))


def dequantize_q4k_cpu(W_raw: np.ndarray, M: int, K: int) -> np.ndarray:
    """Exact CPU FP32 reference dequantizer for unit-testing SM86 Q4_K GEMM parity."""
    nb = K // 256
    raw = W_raw.reshape(M, nb, 144)
    d = raw[:, :, 0:2].copy().view(np.float16).reshape(M, nb, 1).astype(np.float32)
    dm = raw[:, :, 2:4].copy().view(np.float16).reshape(M, nb, 1).astype(np.float32)

    s0 = raw[:, :, 4:8]
    s1 = raw[:, :, 8:12]
    s2 = raw[:, :, 12:16]

    sc = np.zeros((M, nb, 8), dtype=np.float32)
    mn = np.zeros((M, nb, 8), dtype=np.float32)
    sc[:, :, 0:4] = (s0 & 0x3F).astype(np.float32)
    mn[:, :, 0:4] = (s1 & 0x3F).astype(np.float32)
    sc[:, :, 4:8] = ((s2 & 0x0F) | ((s0 & 0xC0) >> 2)).astype(np.float32)
    mn[:, :, 4:8] = (((s2 >> 4) & 0x0F) | ((s1 & 0xC0) >> 2)).astype(np.float32)

    out = np.zeros((M, nb, 8, 32), dtype=np.float32)
    for c in range(4):
        qb = raw[:, :, 16 + c * 32 : 16 + (c + 1) * 32]
        q_lo = (qb & 0x0F).astype(np.float32)
        q_hi = ((qb >> 4) & 0x0F).astype(np.float32)
        out[:, :, 2 * c, :] = d * sc[:, :, 2 * c : 2 * c + 1] * q_lo - dm * mn[:, :, 2 * c : 2 * c + 1]
        out[:, :, 2 * c + 1, :] = d * sc[:, :, 2 * c + 1 : 2 * c + 2] * q_hi - dm * mn[:, :, 2 * c + 1 : 2 * c + 2]
    return out.reshape(M, K)


# ============================================================================
# 2. Pure-Python Byte-Level BPE Tokenizer for Qwen3
# ============================================================================
def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Qwen3Tokenizer:
    """Zero-dependency HuggingFace Qwen3 tokenizer.json encoder/decoder."""

    def __init__(self, model_dir: str | Path) -> None:
        tok_path = Path(model_dir) / "tokenizer.json"
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        for item in data.get("added_tokens", []):
            self.vocab[item["content"]] = int(item["id"])
            self.id_to_tok[int(item["id"])] = item["content"]

        merges_raw = data["model"]["merges"]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges_raw):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = rank

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.eos_id = self.vocab.get("<|im_end|>", 151645)

    def _bpe(self, token: str) -> List[str]:
        word = list(token)
        if len(word) <= 1:
            return word
        while True:
            best_pair = None
            best_rank = 10**12
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        return word

    def encode(self, text: str) -> List[int]:
        import re
        chunks = re.findall(r" ?[^\s\w]+| ?\w+|\s+", text)
        ids: List[int] = []
        for ch in chunks:
            enc = "".join(self.byte_encoder[b] for b in ch.encode("utf-8"))
            for piece in self._bpe(enc):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode(self, ids: List[int]) -> str:
        pieces = []
        raw_bytes = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(int(tid), "")
            if tok.startswith("<|") and tok.endswith("|>"):
                if raw_bytes:
                    pieces.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                pieces.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    raw_bytes.append(b)
        if raw_bytes:
            pieces.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(pieces)


# ============================================================================
# 3. Single-File & Sharded Safetensors -> Native Q4_K Streaming Pack Loader
# ============================================================================
_PACK_HEADER_BYTES = 128 * 1024
_PACK_SOURCE_KEY = "__source__"
_PACK_SOURCE_FORMAT = "safetensors-sha256-v1"
_MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
_SHARD_SAMPLE_BYTES = 1024 * 1024


def _read_exact(f: BinaryIO, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"Short read in {f.name}: expected {size} bytes, got {len(data)}")
    return data


def _json_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class _Shard:
    file: BinaryIO
    size: int
    data_start: int
    tensors: Dict
    header_sha256: str


class _SafetensorsReader:
    """Read BF16/F16/F32 tensors cleanly from either single-file or sharded HF safetensors."""

    def __init__(self, model_dir: Path, files: ExitStack) -> None:
        self.weight_map: Dict[str, str] = {}
        index_path = model_dir / "model.safetensors.index.json"
        try:
            index_json = index_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            shard_files = ["model.safetensors"]
        else:
            self.weight_map = json.loads(index_json)["weight_map"]
            if not isinstance(self.weight_map, dict) or not self.weight_map or not all(
                isinstance(name, str) and name for name in self.weight_map.values()
            ):
                raise ValueError("Invalid safetensors weight_map")
            shard_files = sorted(set(self.weight_map.values()))

        self.source_paths = [index_path]
        self.missing: List[str] = []
        self._shards: Dict[str, _Shard] = {}
        for sf in shard_files:
            path = model_dir / sf
            self.source_paths.append(path)
            try:
                f = files.enter_context(path.open("rb"))
            except FileNotFoundError:
                self.missing.append(sf)
                continue
            size = os.fstat(f.fileno()).st_size
            raw_length = _read_exact(f, 8)
            hlen, = struct.unpack("<Q", raw_length)
            if not 0 < hlen <= min(_MAX_SAFETENSORS_HEADER_BYTES, size - 8):
                raise ValueError(f"Invalid safetensors header length in {f.name}: {hlen}")
            raw_header = _read_exact(f, hlen)
            header = json.loads(raw_header)
            if not isinstance(header, dict):
                raise ValueError(f"Invalid safetensors header in {f.name}")
            digest = hashlib.sha256(raw_length)
            digest.update(raw_header)
            self._shards[sf] = _Shard(f, size, 8 + hlen, header, digest.hexdigest())
            if not self.weight_map:
                self.weight_map.update((key, sf) for key in header if key != "__metadata__")

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def fingerprints(self, config_sha256: str, full_hash: bool) -> Dict[str, str]:
        sampled, full = {}, {}
        for name, shard in self._shards.items():
            f = shard.file
            data_bytes = shard.size - shard.data_start
            first = min(_SHARD_SAMPLE_BYTES, data_bytes)
            last = min(_SHARD_SAMPLE_BYTES, data_bytes - first)
            f.seek(shard.data_start)
            digest = hashlib.sha256(_read_exact(f, first))
            if last:
                f.seek(shard.size - last)
                digest.update(_read_exact(f, last))
            sampled[name] = (shard.size, shard.header_sha256, digest.hexdigest())

            if full_hash:
                f.seek(0)
                digest = hashlib.sha256()
                for offset in range(0, shard.size, _SHARD_SAMPLE_BYTES):
                    digest.update(_read_exact(f, min(_SHARD_SAMPLE_BYTES, shard.size - offset)))
                full[name] = digest.hexdigest()

        identity = {"fingerprint": _json_sha256((config_sha256, self.weight_map, sampled))}
        if full_hash:
            identity["full_fingerprint"] = _json_sha256((config_sha256, self.weight_map, full))
        return identity

    def read_f32(self, key: str) -> np.ndarray:
        shard = self._shards[self.weight_map[key]]
        meta = shard.tensors[key]
        start, end = meta["data_offsets"]
        shape = meta["shape"]
        dtype = meta["dtype"]
        if not 0 <= start <= end <= shard.size - shard.data_start:
            raise ValueError(f"Invalid safetensors offsets for {key} in {shard.file.name}")
        shard.file.seek(shard.data_start + start)
        raw_bytes = _read_exact(shard.file, end - start)
        if dtype == "BF16":
            raw = np.frombuffer(raw_bytes, dtype=np.uint16)
            return ((raw.astype(np.uint32) << 16).view(np.float32)).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw_bytes, dtype=np.float32).copy().reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")


def _layer_shapes(cfg: Dict) -> Dict[str, Tuple[int, ...]]:
    hidden = int(cfg["hidden_size"])
    intermediate = int(cfg["intermediate_size"])
    head = int(cfg["head_dim"])
    query = int(cfg["num_attention_heads"]) * head
    kv = int(cfg["num_key_value_heads"]) * head
    return {
        "self_attn.q_proj": (query, hidden),
        "self_attn.k_proj": (kv, hidden),
        "self_attn.v_proj": (kv, hidden),
        "self_attn.o_proj": (hidden, query),
        "mlp.gate_proj": (intermediate, hidden),
        "mlp.up_proj": (intermediate, hidden),
        "mlp.down_proj": (hidden, intermediate),
        "input_layernorm": (hidden,),
        "post_attention_layernorm": (hidden,),
        "self_attn.q_norm": (head,),
        "self_attn.k_norm": (head,),
    }


def _pack_shapes(cfg: Dict) -> Iterator[Tuple[str, str, Tuple[int, ...]]]:
    hidden, vocab = int(cfg["hidden_size"]), int(cfg["vocab_size"])
    n_layers = int(cfg["num_hidden_layers"])
    if n_layers <= 0:
        raise ValueError("Q4_K pack requires at least one layer")
    yield "embed_tokens", "f16", (vocab, hidden)
    yield "lm_head", "f16", (vocab, hidden)
    yield "final_norm", "f32", (hidden,)
    layers = _layer_shapes(cfg)
    for layer in range(n_layers):
        for name, shape in layers.items():
            if len(shape) == 2:
                rows, cols = shape
                if rows <= 0 or cols <= 0 or cols % 256:
                    raise ValueError(f"Invalid Q4_K projection shape for {name}: {shape}")
                yield f"L{layer}.{name}", "q4k", (rows * (cols // 256) * 144,)
            else:
                yield f"L{layer}.{name}", "f32", shape


def _read_pack_index(f: BinaryIO, cfg: Dict) -> Tuple[Dict, int]:
    f.seek(0)
    if f.read(8) != struct.pack("<Q", _PACK_HEADER_BYTES):
        raise ValueError("Invalid Q4_K pack header length")
    index = json.loads(_read_exact(f, _PACK_HEADER_BYTES))
    if not isinstance(index, dict):
        raise ValueError("Invalid Q4_K pack index")
    offset, tensors = 0, 0
    widths = {"q4k": 1, "f16": 2, "f32": 4}
    for name, dtype, shape in _pack_shapes(cfg):
        nbytes = math.prod(shape) * widths[dtype]
        entry = index.get(name)
        if (min(shape) <= 0 or entry != [offset, nbytes, dtype, list(shape)]
                or type(entry[0]) is not int or type(entry[1]) is not int):
            raise ValueError(f"Invalid Q4_K pack layout for {name}")
        offset += nbytes
        tensors += 1
    if (len(index) != tensors + (_PACK_SOURCE_KEY in index)
            or os.fstat(f.fileno()).st_size != 8 + _PACK_HEADER_BYTES + offset):
        raise ValueError("Invalid Q4_K pack tensor count or payload size")
    return index, offset


def _open_cached_pack(
    cache_path: Path, cfg: Dict, identity: Dict[str, str], *, allow_legacy: bool = False,
) -> Optional[BinaryIO]:
    try:
        cached = cache_path.open("rb")
    except FileNotFoundError:
        return None
    try:
        try:
            index, payload_bytes = _read_pack_index(cached, cfg)
        except ValueError:
            return None
        if not (allow_legacy and _PACK_SOURCE_KEY not in index):
            source = index.get(_PACK_SOURCE_KEY)
            if not isinstance(source, dict) or source.get("payload_bytes") != payload_bytes:
                return None
            fingerprint = source.get("fingerprint")
            if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                    or any(c not in "0123456789abcdef" for c in fingerprint)
                    or any(source.get(key) != value for key, value in identity.items())):
                return None
        pack, cached = cached, None
        return pack
    finally:
        if cached is not None:
            cached.close()


def _check_pack_destination(cache_path: Path, source_paths: Tuple[Path, ...]) -> None:
    resolved = cache_path.resolve()
    try:
        cached = cache_path.stat()
    except FileNotFoundError:
        cached = None
    for path in source_paths:
        same = path.resolve() == resolved
        if not same and cached is not None:
            try:
                same = os.path.samestat(cached, path.stat())
            except FileNotFoundError:
                pass
        if same:
            raise ValueError(f"Q4_K cache path {cache_path} must differ from model input {path}")


def _build_pack(
    reader: _SafetensorsReader, cfg: Dict, cache_path: Path,
    identity: Dict[str, str], progress_cb: Optional[Callable[[str], None]],
    *, source_paths: Tuple[Path, ...],
) -> BinaryIO:
    _check_pack_destination(cache_path, source_paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.name}.{uuid4().hex}.tmp")
    out_f = tmp.open("x+b")
    index: Dict[str, Tuple[int, int, str, List[int]]] = {}
    payload_off = 0
    try:
        out_f.write(struct.pack("<Q", _PACK_HEADER_BYTES))
        out_f.write(b" " * _PACK_HEADER_BYTES)

        def stream_tensor(name: str, arr: np.ndarray, dtype_tag: str) -> None:
            nonlocal payload_off
            arr_c = np.ascontiguousarray(arr)
            raw = memoryview(arr_c).cast("B")
            nbytes = len(raw)
            out_f.write(raw)
            index[name] = (payload_off, nbytes, dtype_tag, list(arr_c.shape))
            payload_off += nbytes

        if progress_cb:
            progress_cb("Quantizing globals (embed_tokens / lm_head / final_norm)...")
        emb_f32 = reader.read_f32("model.embed_tokens.weight")
        emb_f16 = emb_f32.astype(np.float16)
        stream_tensor("embed_tokens", emb_f16, "f16")
        del emb_f32
        if reader.has("lm_head.weight"):
            del emb_f16
            lm_f16 = reader.read_f32("lm_head.weight").astype(np.float16)
            stream_tensor("lm_head", lm_f16, "f16")
            del lm_f16
        else:
            stream_tensor("lm_head", emb_f16, "f16")
            del emb_f16
        stream_tensor("final_norm", reader.read_f32("model.norm.weight"), "f32")

        n_layers = int(cfg["num_hidden_layers"])
        layer_shapes = _layer_shapes(cfg)
        for l in range(n_layers):
            if progress_cb and (l % 6 == 0 or l == n_layers - 1):
                progress_cb(f"Quantizing layer {l + 1}/{n_layers} -> GGML Q4_K...")
            for name, shape in layer_shapes.items():
                key = f"model.layers.{l}.{name}.weight"
                weight = reader.read_f32(key)
                if weight.shape != shape:
                    raise ValueError(f"{key} has shape {weight.shape}, expected {shape}")
                if len(shape) == 2:
                    stream_tensor(f"L{l}.{name}", quantize_f32_to_q4k(weight), "q4k")
                else:
                    stream_tensor(f"L{l}.{name}", weight, "f32")
                del weight

        hdr_bytes = json.dumps({
            **index,
            _PACK_SOURCE_KEY: {**identity, "payload_bytes": payload_off},
        }).encode("utf-8")
        if len(hdr_bytes) > _PACK_HEADER_BYTES:
            raise ValueError(f"Q4_K pack header exceeds {_PACK_HEADER_BYTES} bytes")
        out_f.seek(8)
        out_f.write(hdr_bytes.ljust(_PACK_HEADER_BYTES, b" "))
        out_f.flush()
        _read_pack_index(out_f, cfg)
        os.replace(tmp, cache_path)
        return out_f
    except BaseException:
        out_f.close()
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def prepare_or_load_qwen3_q4k(
    model_dir: str | Path,
    cache_path: str | Path,
    progress_cb: Optional[Callable[[str], None]] = None,
    *,
    full_hash: bool = False,
) -> Iterator[Tuple[Dict, BinaryIO]]:
    """Yield the config and the validated pack file, even if its path is replaced."""
    model_dir = Path(model_dir)
    cache_path = Path(cache_path)
    config_path = model_dir / "config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    config_sha256 = _json_sha256(cfg)
    identity = {"format": _PACK_SOURCE_FORMAT, "config_sha256": config_sha256}
    with ExitStack() as files:
        reader = _SafetensorsReader(model_dir, files)
        missing = ", ".join(reader.missing)
        if missing and full_hash:
            raise FileNotFoundError(f"Full Q4_K source hash requires all weight files; missing in {model_dir}: {missing}")
        if not missing:
            identity.update(reader.fingerprints(config_sha256, full_hash))
        pack = _open_cached_pack(cache_path, cfg, identity, allow_legacy=bool(missing))
        if pack is None:
            if missing:
                raise FileNotFoundError(
                    f"No valid Q4_K pack at {cache_path}; missing weight files in {model_dir}: {missing}"
                )
            source_paths = (config_path, model_dir / "tokenizer.json", *reader.source_paths)
            pack = _build_pack(reader, cfg, cache_path, identity, progress_cb, source_paths=source_paths)

    with pack:
        if missing:
            notice = f"Using Q4_K pack {cache_path} without all source weights; binding was not re-verified."
            if progress_cb is None:
                print(notice, file=sys.stderr)
            else:
                progress_cb(notice)
        pack.seek(0)
        yield cfg, pack


def upload_qwen3_to_gpu(
    rt: SpecSassRuntime,
    cfg: Dict,
    pack_file: BinaryIO,
    batch_B: int = 8,
    max_seq: int = 256,
) -> None:
    """Load the validated Q4_K pack onto the GPU using the open pack file."""
    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    V = int(cfg["vocab_size"])
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])

    index, _ = _read_pack_index(pack_file, cfg)
    rc = rt.lib.qwen3_init_model_h(
        rt.handle, n_layers, H, I, nq, nkv, hd, V, max_seq, batch_B, eps, theta
    )
    if rc != 0:
        raise RuntimeError(f"qwen3_init_model_h failed: {rc}")

    base = 8 + _PACK_HEADER_BYTES

    def load_u8(name: str) -> np.ndarray:
        off, sz, _dt, _sh = index[name]
        pack_file.seek(base + off)
        return np.frombuffer(_read_exact(pack_file, sz), dtype=np.uint8)

    emb = load_u8("embed_tokens")
    lmh = load_u8("lm_head")
    fnm = load_u8("final_norm")
    rc = rt.lib.qwen3_upload_globals_h(rt.handle, emb.ctypes.data, lmh.ctypes.data, fnm.ctypes.data)
    del emb, lmh, fnm
    if rc != 0:
        raise RuntimeError(f"qwen3_upload_globals_h failed: {rc}")

    for l in range(n_layers):
        q = load_u8(f"L{l}.self_attn.q_proj")
        k = load_u8(f"L{l}.self_attn.k_proj")
        v = load_u8(f"L{l}.self_attn.v_proj")
        o = load_u8(f"L{l}.self_attn.o_proj")
        g = load_u8(f"L{l}.mlp.gate_proj")
        u = load_u8(f"L{l}.mlp.up_proj")
        d = load_u8(f"L{l}.mlp.down_proj")
        in_n = load_u8(f"L{l}.input_layernorm")
        po_n = load_u8(f"L{l}.post_attention_layernorm")
        q_n = load_u8(f"L{l}.self_attn.q_norm")
        k_n = load_u8(f"L{l}.self_attn.k_norm")
        rc = rt.lib.qwen3_upload_layer_h(
            rt.handle, l,
            q.ctypes.data, q.nbytes, k.ctypes.data, k.nbytes,
            v.ctypes.data, v.nbytes, o.ctypes.data, o.nbytes,
            g.ctypes.data, g.nbytes, u.ctypes.data, u.nbytes,
            d.ctypes.data, d.nbytes,
            in_n.ctypes.data, po_n.ctypes.data, q_n.ctypes.data, k_n.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"qwen3_upload_layer_h({l}) failed: {rc}")


# ============================================================================
# 4. Live Speculative Decode Controller: 1/64 Judge + Active-Prefix Mind-Git
#    + Live Dual-GPU Champion Hot-Swap Streaming
# ============================================================================
@dataclass
class DecodeRunReport:
    generated_tokens: List[List[int]]
    decoded_texts: List[str]
    provenance_kernel_ids: List[int]
    total_steps: int
    total_batch_tokens: int
    total_ms: float
    tok_per_sec: float
    judge_checks: int
    judge_total_us: float
    judge_overhead_pct: float
    judge_unique_sms: int
    mindgit_commits: int
    mindgit_commit_ms_list: List[float]
    mindgit_commit_bytes_list: List[int]
    mindgit_rollbacks: int
    mindgit_rollback_ms_list: List[float]
    mindgit_rollback_bytes_list: List[int]
    replayed_steps: int
    banned_slots: List[int]
    live_swaps_from_gpu1: int
    fault_caught: bool
    fault_catch_step: int
    fault_max_rel_err: float
    fault_nan_count: int
    sha256_tokens: str
    sha256_kv: str
    step_timings: List[Tuple[int, int, float]] = field(default_factory=list)
    events: List[Dict[str, object]] = field(default_factory=list)


class SpecSassDecoder:
    """Runs live batched Qwen3 (0.6B/8B) decode on GPU 0 with 1/64 randomized-phase
    4/82-SM Judge, active-prefix Mind-Git rollback, and live CUBIN hot-swaps from GPU 1."""

    def __init__(
        self,
        rt: SpecSassRuntime,
        tokenizer: Qwen3Tokenizer,
        batch_B: int = 8,
        n_layers: int = 28,
        golden_slot: int = 0,
        judge_window: int = 64,
        judge_rel_thresh: float = 2e-3,
        judge_abs_thresh: float = 1e-3,
        seed: int = 20261208,
    ) -> None:
        self.rt = rt
        self.tok = tokenizer
        self.B = batch_B
        self.n_layers = n_layers
        self.golden_slot = golden_slot
        self.judge_window = judge_window
        self.judge_rel_thresh = judge_rel_thresh
        self.judge_abs_thresh = judge_abs_thresh
        self.seed = seed

    def _run_one_step(
        self, in_tokens: np.ndarray, pos: int, run_judge: bool, judge_layer: int
    ) -> Tuple[np.ndarray, np.ndarray, float, Optional[JudgeResult]]:
        out_toks = np.zeros(self.B, dtype=np.int32)
        out_logs = np.zeros(self.B, dtype=np.float32)
        step_ms = ctypes.c_double(0.0)
        j_out = (ctypes.c_double * 5)()
        rc = self.rt.lib.qwen3_decode_step_h(
            self.rt.handle,
            in_tokens.ctypes.data,
            int(pos),
            1 if run_judge else 0,
            int(judge_layer),
            out_toks.ctypes.data,
            out_logs.ctypes.data,
            ctypes.byref(step_ms),
            j_out,
        )
        if rc != 0:
            raise RuntimeError(f"qwen3_decode_step_h(pos={pos}) failed: {rc}")
        jres = None
        if run_judge:
            jres = JudgeResult(
                max_abs_err=j_out[0],
                max_rel_err=j_out[1],
                nan_count=int(j_out[2]),
                judge_us=j_out[3],
                judge_unique_sms=int(j_out[4]),
            )
        return out_toks, out_logs, step_ms.value, jres

    def run_decode(
        self,
        prompt_token_lists: List[List[int]],
        gen_steps: int = 96,
        initial_slot: int = 0,
        swap_schedule: Optional[Dict[int, int]] = None,
        incoming_cubins: Optional[queue.Queue] = None,
        enable_judge: bool = True,
        on_step: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> DecodeRunReport:
        """Run batched prefill + autoregressive decode with live kernel hot-swaps
        (both scheduled and asynchronously pushed from GPU 1), 1/64 randomized-phase
        4/82-SM Judge, and active-prefix Mind-Git rollback + bit-exact replay!
        """
        assert len(prompt_token_lists) == self.B
        prompt_len = min(len(p) for p in prompt_token_lists)
        assert prompt_len >= 1

        rc = self.rt.lib.qwen3_clear_kv_h(self.rt.handle)
        if rc != 0:
            raise RuntimeError(f"qwen3_clear_kv_h failed: {rc}")

        rng = np.random.default_rng(self.seed)
        swap_map = dict(swap_schedule or {})

        # Prefill prompt tokens cleanly using Golden Reference kernel, then commit Mind-Git #0
        self.rt.swap_active(self.golden_slot)
        all_tokens: List[List[int]] = [[] for _ in range(self.B)]
        provenance: List[int] = []

        cur_in = np.zeros(self.B, dtype=np.int32)
        next_toks = np.zeros(self.B, dtype=np.int32)
        for p in range(prompt_len):
            for b in range(self.B):
                cur_in[b] = prompt_token_lists[b][p]
                all_tokens[b].append(int(cur_in[b]))
            next_toks, _logs, _ms, _ = self._run_one_step(cur_in, p, False, 0)
            provenance.append(self.golden_slot)

        commit_ring_idx = 0
        commit_id = 0
        commit_ms_list: List[float] = []
        commit_bytes_list: List[int] = []
        rollback_ms_list: List[float] = []
        rollback_bytes_list: List[int] = []

        c_ms, c_bytes = self.rt.mindgit_commit(commit_ring_idx, commit_id, prompt_len - 1, self.golden_slot)
        commit_ms_list.append(c_ms)
        commit_bytes_list.append(c_bytes)
        last_verified_step = -1
        last_verified_slot_idx = commit_ring_idx
        last_verified_next_toks = next_toks.copy()
        last_verified_len = prompt_len
        last_safe_kernel = initial_slot if not self.rt.is_banned(initial_slot) else self.golden_slot

        if initial_slot != self.golden_slot and not self.rt.is_banned(initial_slot):
            self.rt.swap_active(initial_slot)

        n_windows = (gen_steps // self.judge_window) + 2
        window_offsets = [int(rng.integers(0, self.judge_window)) for _ in range(n_windows)]
        window_layers = [int(rng.integers(0, self.n_layers)) for _ in range(n_windows)]

        judge_checks = 0
        judge_total_us = 0.0
        judge_sms_seen = 0
        replayed_steps = 0
        live_swaps_from_gpu1 = 0
        banned_slots: List[int] = []
        fault_caught = False
        fault_catch_step = -1
        fault_max_rel_err = 0.0
        fault_nan_count = 0
        events: List[Dict[str, object]] = []
        step_timings: List[Tuple[int, int, float]] = []

        total_decode_ms = 0.0
        step = 0
        cur_next = next_toks.copy()

        while step < gen_steps:
            pos = prompt_len + step

            # 1. Drain any newly evolved SM86 SASS champions pushed live from GPU 1!
            if incoming_cubins is not None:
                latest_item = None
                while True:
                    try:
                        latest_item = incoming_cubins.get_nowait()
                    except queue.Empty:
                        break
                if latest_item is not None:
                    cubin_bytes, meta = latest_item
                    kname = str(meta.get("kernel_name", "q4k_gemm_b8"))
                    new_slot, load_ms = self.rt.load_mutant(cubin_bytes, kname, batch_cap=self.B)
                    swap_us = self.rt.swap_active(new_slot)
                    live_swaps_from_gpu1 += 1
                    ev_live = {
                        "type": "live_gpu1_swap",
                        "step": step,
                        "pos": pos,
                        "new_slot": new_slot,
                        "load_ms": load_ms,
                        "swap_us": swap_us,
                        "gpu1_meta": meta,
                    }
                    events.append(ev_live)
                    if on_step:
                        on_step(ev_live)

            # 2. Scheduled hot-swap on token boundary (<0.1 us pointer flip)
            if step in swap_map:
                new_slot = swap_map.pop(step)
                if not self.rt.is_banned(new_slot):
                    swap_us = self.rt.swap_active(new_slot)
                    ev = {
                        "type": "swap", "step": step, "pos": pos,
                        "new_slot": new_slot, "swap_us": swap_us,
                    }
                    events.append(ev)
                    if on_step:
                        on_step(ev)

            # 3. 1/64 Randomized-Phase 4/82-SM Green Context Reference Judge trigger
            w_idx = step // self.judge_window
            w_off = step % self.judge_window
            do_judge = enable_judge and (w_off == window_offsets[w_idx])
            if enable_judge and step == gen_steps - 1 and self.rt.active_slot() != self.golden_slot:
                do_judge = True

            cur_in = cur_next.copy()
            for b in range(self.B):
                all_tokens[b].append(int(cur_in[b]))
            act_slot = self.rt.active_slot()
            provenance.append(act_slot)

            cur_next, _logs, step_ms, jres = self._run_one_step(
                cur_in, pos, do_judge, window_layers[w_idx]
            )
            total_decode_ms += step_ms
            step_timings.append((step, act_slot, step_ms))

            if do_judge and jres is not None:
                judge_checks += 1
                judge_total_us += jres.judge_us
                judge_sms_seen = max(judge_sms_seen, jres.judge_unique_sms)

                if jres.diverged(self.judge_rel_thresh, self.judge_abs_thresh):
                    bad_slot = act_slot
                    fault_caught = True
                    fault_catch_step = step
                    fault_max_rel_err = max(fault_max_rel_err, jres.max_rel_err)
                    fault_nan_count = max(fault_nan_count, jres.nan_count)

                    self.rt.ban_slot(bad_slot)
                    if bad_slot not in banned_slots:
                        banned_slots.append(bad_slot)

                    swap_us = self.rt.swap_active(self.golden_slot)
                    rb_ms, rb_bytes = self.rt.mindgit_rollback(last_verified_slot_idx, pos)
                    rollback_ms_list.append(rb_ms)
                    rollback_bytes_list.append(rb_bytes)

                    replay_from = last_verified_step + 1
                    replay_to = step
                    n_replay = replay_to - replay_from + 1

                    for b in range(self.B):
                        del all_tokens[b][last_verified_len:]
                    del provenance[last_verified_len:]
                    cur_next = last_verified_next_toks.copy()

                    ev_catch = {
                        "type": "fault_caught_rollback",
                        "step": step,
                        "bad_slot": bad_slot,
                        "max_abs_err": jres.max_abs_err,
                        "max_rel_err": jres.max_rel_err,
                        "nan_count": jres.nan_count,
                        "judge_us": jres.judge_us,
                        "judge_sms": jres.judge_unique_sms,
                        "rollback_ms": rb_ms,
                        "rollback_mb": rb_bytes / (1024.0 * 1024.0),
                        "swap_us": swap_us,
                        "replay_from": replay_from,
                        "replay_to": replay_to,
                        "n_replay": n_replay,
                    }
                    events.append(ev_catch)
                    if on_step:
                        on_step(ev_catch)

                    for r_step in range(replay_from, replay_to + 1):
                        r_pos = prompt_len + r_step
                        r_in = cur_next.copy()
                        for b in range(self.B):
                            all_tokens[b].append(int(r_in[b]))
                        provenance.append(self.golden_slot)
                        cur_next, _rlogs, r_ms, _ = self._run_one_step(r_in, r_pos, False, 0)
                        total_decode_ms += r_ms
                        replayed_steps += 1

                    commit_id += 1
                    commit_ring_idx = commit_id % 8
                    cm, cb_b = self.rt.mindgit_commit(commit_ring_idx, commit_id, pos, self.golden_slot)
                    commit_ms_list.append(cm)
                    commit_bytes_list.append(cb_b)
                    last_verified_step = step
                    last_verified_slot_idx = commit_ring_idx
                    last_verified_next_toks = cur_next.copy()
                    last_verified_len = len(all_tokens[0])

                    if last_safe_kernel != bad_slot and not self.rt.is_banned(last_safe_kernel):
                        self.rt.swap_active(last_safe_kernel)
                else:
                    last_safe_kernel = act_slot
                    commit_id += 1
                    commit_ring_idx = commit_id % 8
                    cm, cb_b = self.rt.mindgit_commit(commit_ring_idx, commit_id, pos, act_slot)
                    commit_ms_list.append(cm)
                    commit_bytes_list.append(cb_b)
                    last_verified_step = step
                    last_verified_slot_idx = commit_ring_idx
                    last_verified_next_toks = cur_next.copy()
                    last_verified_len = len(all_tokens[0])
                    ev_ok = {
                        "type": "judge_ok",
                        "step": step,
                        "slot": act_slot,
                        "max_abs_err": jres.max_abs_err,
                        "max_rel_err": jres.max_rel_err,
                        "judge_us": jres.judge_us,
                        "judge_sms": jres.judge_unique_sms,
                        "commit_ms": cm,
                        "commit_mb": cb_b / (1024.0 * 1024.0),
                    }
                    events.append(ev_ok)
                    if on_step:
                        on_step(ev_ok)

            if on_step and (step % 4 == 0 or step == gen_steps - 1):
                on_step({
                    "type": "token_tick",
                    "step": step,
                    "pos": pos,
                    "slot": self.rt.active_slot(),
                    "step_ms": step_ms,
                    "batch_tok_s": (self.B / (step_ms * 1e-3)) if step_ms > 0 else 0.0,
                    "sample_text": self.tok.decode(all_tokens[0][prompt_len:]),
                })

            step += 1

        tok_arr = np.asarray(all_tokens, dtype=np.int32)
        sha_tokens = hashlib.sha256(tok_arr.tobytes()).hexdigest()
        kv_bytes = self.rt.mindgit_read_kv(active_pos_count=prompt_len + gen_steps)
        sha_kv = hashlib.sha256(kv_bytes).hexdigest()

        tot_toks = gen_steps * self.B
        tok_s = (tot_toks / (total_decode_ms * 1e-3)) if total_decode_ms > 0 else 0.0
        judge_oh_pct = ((judge_total_us * 1e-3) / total_decode_ms * 100.0) if total_decode_ms > 0 else 0.0

        return DecodeRunReport(
            generated_tokens=all_tokens,
            decoded_texts=[self.tok.decode(t) for t in all_tokens],
            provenance_kernel_ids=provenance,
            total_steps=gen_steps,
            total_batch_tokens=tot_toks,
            total_ms=total_decode_ms,
            tok_per_sec=tok_s,
            judge_checks=judge_checks,
            judge_total_us=judge_total_us,
            judge_overhead_pct=judge_oh_pct,
            judge_unique_sms=judge_sms_seen,
            mindgit_commits=len(commit_ms_list),
            mindgit_commit_ms_list=commit_ms_list,
            mindgit_commit_bytes_list=commit_bytes_list,
            mindgit_rollbacks=len(rollback_ms_list),
            mindgit_rollback_ms_list=rollback_ms_list,
            mindgit_rollback_bytes_list=rollback_bytes_list,
            replayed_steps=replayed_steps,
            banned_slots=banned_slots,
            live_swaps_from_gpu1=live_swaps_from_gpu1,
            fault_caught=fault_caught,
            fault_catch_step=fault_catch_step,
            fault_max_rel_err=fault_max_rel_err,
            fault_nan_count=fault_nan_count,
            sha256_tokens=sha_tokens,
            sha256_kv=sha_kv,
            step_timings=step_timings,
            events=events,
        )
