#!/usr/bin/env python3
"""
test_verify_export_qwen35.py -- scripts/verify_export_qwen35.py on tiny fabricated Qwen3.5 checkpoints
(random F32 weights, the make_synth_hf.py tokenizer), no real weights needed:

  1. untied lm_head with Hv = 3*Hk DeltaNet heads (the Qwen3.8-27B layout), exported Q8_0: PASS
  2. the same file with one lm_head row overwritten: FAIL on lm_head
  3. the same file checked against a config that says tie_word_embeddings true: FAIL on the tied flag
  4. tied, Hk == Hv (the Qwen3.5-2B layout): PASS

Usage: test_verify_export_qwen35.py --work DIR
"""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_synth_hf as ms  # noqa: E402

D, FF, NH, NKV, HD, DK = 128, 64, 2, 1, 64, 128
fails = []


def make(out, hk, hv, tied):
    """Write config.json, tokenizer.json and model.safetensors for a 4-layer (3 DeltaNet + 1 attention) model."""
    os.makedirs(out, exist_ok=True)
    V = ms.VOCAB_SIZE
    types = ["linear_attention"] * 3 + ["full_attention"]
    C = dict(hidden_size=D, intermediate_size=FF, num_hidden_layers=4, num_attention_heads=NH, num_key_value_heads=NKV,
             head_dim=HD, linear_num_key_heads=hk, linear_num_value_heads=hv, linear_key_head_dim=DK,
             linear_value_head_dim=DK, linear_conv_kernel_dim=4, attn_output_gate=True, rms_norm_eps=1e-6, vocab_size=V,
             model_type="qwen3_5_text", layer_types=types,
             rope_parameters=dict(rope_theta=1e7, partial_rotary_factor=0.25))
    json.dump(dict(model_type="qwen3_5", tie_word_embeddings=tied, text_config=C), open(f"{out}/config.json", "w"))
    json.dump(ms.make_tokenizer(), open(f"{out}/tokenizer.json", "w"))
    rng = np.random.default_rng(hk * 10 + hv)
    mat = lambda m, k: (rng.standard_normal((m, k)) / np.sqrt(k)).astype(np.float32)
    vec = lambda n, lo=-0.3, hi=0.3: rng.uniform(lo, hi, n).astype(np.float32)
    P = "model.language_model."
    T = {P + "embed_tokens.weight": rng.standard_normal((V, D)).astype(np.float32), P + "norm.weight": vec(D)}
    if not tied:
        T["lm_head.weight"] = mat(V, D)
    for l, t in enumerate(types):
        p = f"{P}layers.{l}."
        T.update({p + "input_layernorm.weight": vec(D), p + "post_attention_layernorm.weight": vec(D),
                  p + "mlp.gate_proj.weight": mat(FF, D), p + "mlp.up_proj.weight": mat(FF, D),
                  p + "mlp.down_proj.weight": mat(D, FF)})
        if t == "full_attention":
            a = p + "self_attn."
            T.update({a + "q_proj.weight": mat(NH * HD * 2, D), a + "k_proj.weight": mat(NKV * HD, D),
                      a + "v_proj.weight": mat(NKV * HD, D), a + "o_proj.weight": mat(D, NH * HD),
                      a + "q_norm.weight": vec(HD), a + "k_norm.weight": vec(HD)})
        else:
            a = p + "linear_attn."
            cc = 2 * hk * DK + hv * DK
            T.update({a + "in_proj_qkv.weight": mat(cc, D), a + "in_proj_z.weight": mat(hv * DK, D),
                      a + "in_proj_a.weight": mat(hv, D), a + "in_proj_b.weight": mat(hv, D),
                      a + "conv1d.weight": vec(cc * 4, -0.5, 0.5).reshape(cc, 1, 4), a + "A_log": vec(hv, -1, 1),
                      a + "dt_bias": vec(hv, -1, 1), a + "norm.weight": vec(DK, 0.7, 1.3),
                      a + "out_proj.weight": mat(D, hv * DK)})
    hdr, off = {}, 0
    for k, v in T.items():
        hdr[k] = dict(dtype="F32", shape=list(v.shape), data_offsets=[off, off + v.nbytes])
        off += v.nbytes
    hb = json.dumps(hdr).encode()
    hb += b" " * (-len(hb) % 8)
    with open(f"{out}/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for v in T.values():
            f.write(v.tobytes())


def run(*cmd):
    return subprocess.run([sys.executable, *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def export(model, out):
    r = run(os.path.join(HERE, "export_weights.py"), "--model-dir", model, "--out", out)
    if r.returncode:
        sys.exit(f"export failed:\n{r.stdout}")


def verify(name, model, asmbin, expect_pass, expect_msg=""):
    r = run(os.path.join(HERE, "verify_export_qwen35.py"), "--model-dir", model, "--asmbin", asmbin)
    ok = (r.returncode == 0) == expect_pass and expect_msg in r.stdout and "Traceback" not in r.stdout
    print(f"{name:52s} {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append(name)
        print(r.stdout[-3000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    w = ap.parse_args().work
    shutil.rmtree(w, ignore_errors=True)

    untied, f = os.path.join(w, "untied"), os.path.join(w, "untied.asmbin")
    make(untied, 2, 6, tied=False)
    export(untied, f)
    verify("untied lm_head, Hv = 3*Hk", untied, f, True)

    bad = os.path.join(w, "bad_lm_head.asmbin")
    shutil.copy(f, bad)
    with open(bad, "r+b") as fh:
        fh.seek(struct.unpack_from("<Q", fh.read(120), 112)[0])
        fh.write(b"\x7f" * D)  # first lm_head row: every int8 at +127
    verify("one lm_head row overwritten", untied, bad, False, "FAIL: lm_head")

    as_tied = os.path.join(w, "as_tied")
    shutil.copytree(untied, as_tied)
    cfg = json.load(open(f"{as_tied}/config.json"))
    cfg["tie_word_embeddings"] = True
    json.dump(cfg, open(f"{as_tied}/config.json", "w"))
    verify("untied file vs a config that says tied", as_tied, f, False, "tie_word_embeddings=True")

    tied, ft = os.path.join(w, "tied"), os.path.join(w, "tied.asmbin")
    make(tied, 2, 2, tied=True)
    export(tied, ft)
    verify("tied, Hk == Hv", tied, ft, True)

    print("PASS" if not fails else f"FAIL ({len(fails)})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
