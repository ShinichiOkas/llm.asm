"""Exercise the static executable through its GGUF, tokenizer and logits interfaces."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def scalar(value):
    if isinstance(value, str):
        return struct.pack("<I", 8) + string(value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    return struct.pack("<II", 4, value)


def array(items, tag):
    payload = b"".join(string(s) for s in items) if tag == 8 else struct.pack(f"<{len(items)}i", *items)
    return struct.pack("<IIQ", 9, tag, len(items)) + payload


def byte_vocab():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    invisible = [b for b in range(256) if b not in visible]
    alphabet = {b: chr(b) for b in visible}
    alphabet.update({b: chr(256 + i) for i, b in enumerate(invisible)})
    tokens = [alphabet[b] for b in range(256)]
    tokens += ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "ab", "abc"]
    return tokens


def fp32(values):
    return struct.pack(f"<{len(values)}f", *values)


def quant_row(dtype, phase):
    """Independent GGML block encoder with both high and low scale bits set."""
    if dtype in (0, 1):
        group = [((g + phase) % 9 - 4) / 64 for g in range(16)]
        typ = "f" if dtype == 0 else "e"
        return struct.pack("<256" + typ, *(x for x in group for _ in range(16))), group
    if dtype == 8:
        q = [(i + phase) % 13 - 6 for i in range(16)]
        data = b"".join(struct.pack("<e32b", 1/128, *([q[2*g]]*16 + [q[2*g+1]]*16)) for g in range(8))
        return data, [x/128 for x in q]
    if dtype == 14:
        sc = [(i + phase) % 15 - 7 for i in range(16)]
        q = [(i*11 + phase) % 64 for i in range(16)]
        low, high = bytearray(128), bytearray(64)
        for i in range(256):
            val = q[i//16]
            quarter, lane = i % 128 // 32, i % 32
            low[i//128*64 + (quarter % 2)*32 + lane] |= (val & 15) << (4*(quarter//2))
            high[i//128*32 + lane] |= (val >> 4) << (2*quarter)
        return low + high + struct.pack("<16be", *sc, 1/1024), [(v-32)*s/1024 for v,s in zip(q,sc)]
    scales = [(g*9 + phase) % 63 + 1 for g in range(8)]
    mins = [(g*13 + 2*phase) % 64 for g in range(8)]
    q = [(g*7 + phase) % (32 if dtype == 13 else 16) for g in range(8)]
    packed = bytearray(12)
    for g in range(4):
        packed[g] = scales[g] | ((scales[g+4] >> 4) << 6)
        packed[g+4] = mins[g] | ((mins[g+4] >> 4) << 6)
        packed[g+8] = (scales[g+4] & 15) | ((mins[g+4] & 15) << 4)
    low = b"".join(bytes([(q[g] & 15) | ((q[g+1] & 15) << 4)])*32 for g in range(0,8,2))
    high = bytes([sum((v>>4)<<g for g,v in enumerate(q))])*32 if dtype == 13 else b""
    data = struct.pack("<ee",1/4096,1/256) + packed + high + low
    return data, [scales[g]*q[g]/4096 - mins[g]/256 for g in range(8) for _ in range(2)]


def fixture(path, kinds):
    width, heads, ne, used = 256, 1, 4, 2
    tokens = byte_vocab()
    params = dict(full_attention_interval=1, block_count=1, embedding_length=width, expert_count=ne, expert_used_count=used,
                  expert_feed_forward_length=width, expert_shared_feed_forward_length=width)
    params.update({"attention.head_count": heads, "attention.head_count_kv": heads,
                   "attention.key_length":128,"rope.dimension_count":64,"rope.freq_base":1e7,
                   "attention.layer_norm_rms_epsilon":1e-6,"ssm.state_size":128,
                   "ssm.conv_kernel":4,"ssm.group_count":1,"ssm.time_step_rank":1})
    meta = {"qwen35moe."+k:scalar(v) for k,v in params.items()}
    meta.update({"general.architecture":scalar("qwen35moe"),
                 "tokenizer.ggml.tokens":array(tokens,8),
                 "tokenizer.ggml.merges":array(["a b","ab c"],8),
                 "tokenizer.ggml.token_type":array([3 if 256 <= i < 260 else 1 for i in range(len(tokens))],5)})
    rows = []
    def add(name, shape, dtype, data):
        rows.append((name,shape,dtype,data))
    x = [math.sin(i*.09) + .3*math.cos(i*.23) for i in range(width)]
    add("token_embd.weight",(width,len(tokens)),0,fp32(x)*len(tokens))
    add("output.weight",(width,len(tokens)),0,b"".join(fp32([float(j==i) for j in range(width)]) for i in range(len(tokens))))
    add("output_norm.weight",(width,),0,fp32([1]*width))
    def layer(name,shape,values):
        add("blk.0."+name+".weight",shape,0,values)
    for name in ("attn_norm","post_attention_norm"):
        layer(name,(width,),fp32([1]*width))
    for name in ("attn_q_norm","attn_k_norm"):
        layer(name,(128,),fp32([1]*128))
    for name,k,n in [("attn_q",width,256),("attn_k",width,128),("attn_v",width,128),
                     ("attn_output",128,width),("ffn_up_shexp",width,width),
                     ("ffn_gate_shexp",width,width),("ffn_down_shexp",width,width)]:
        layer(name,(k,n),bytes(4*k*n))
    layer("ffn_gate_inp_shexp",(width,),bytes(4*width))
    # Experts 1 and 3 tie on the largest logit. They have different weights.
    logits = [-2.0,0.25,-.5,0.25]
    layer("ffn_gate_inp",(width,ne),b"".join(fp32([a]+[0]*(width-1)) for a in logits))
    tables = []
    for op,(name,dtype) in enumerate(zip(["ffn_gate_exps","ffn_up_exps","ffn_down_exps"],kinds)):
        patterns = [quant_row(dtype,i) for i in range(17)]
        def phase(e,r): return (e*7+r*3+op*5)%len(patterns)
        data = b"".join(patterns[phase(e,r)][0] for e in range(ne) for r in range(width))
        add("blk.0."+name+".weight",(width,width,ne),dtype,data)
        tables.append([[patterns[phase(e,r)][1] for r in range(width)] for e in range(ne)])
    hdr = bytearray(b"GGUF"+struct.pack("<IQQ",3,len(rows),len(meta)))
    for k,v in meta.items(): hdr += string(k)+v
    data = bytearray()
    for name,shape,dtype,buf in rows:
        data += bytes(-len(data)%32)
        hdr += string(name)+struct.pack("<I",len(shape))+struct.pack("<"+"Q"*len(shape),*shape)
        hdr += struct.pack("<IQ",dtype,len(data))
        data += buf
    path.write_bytes(hdr+bytes(-len(hdr)%32)+data)
    def rms(v):
        scale = (sum(a*a for a in v)/len(v) + 1e-6)**-.5
        return [a*scale for a in v]
    def mv(table, vals):
        sums=[sum(vals[i:i+16]) for i in range(0,width,16)]
        return [sum(a*b for a,b in zip(row,sums)) for row in table]
    z=rms(x)
    residual=x.copy()
    for e in (1,3):
        gate=mv(tables[0][e],z)
        up=mv(tables[1][e],z)
        hidden=[u*g/(1+math.exp(-g)) for u,g in zip(up,gate)]
        result=mv(tables[2][e],hidden)
        residual=[a+.5*b for a,b in zip(residual,result)]
    return len(rows), rms(residual)+[0.]*(len(tokens)-width)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("executable")
    parser.add_argument("--gpu", type=int)
    cfg=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        model=Path(d)/"fixture.gguf"
        for kinds in [(12,12,13),(14,8,14),(0,0,1),(1,1,8)]:
            count,expected=fixture(model,kinds)
            cmd=[cfg.executable,"-m",str(model)]
            assert subprocess.check_output(cmd+["--inspect"]).decode().strip()==f"tensor count = {count}"
            ids=subprocess.check_output(cmd+["--tokenize","--raw","-p","abc 9<|im_end|>"])
            assert list(map(int,ids.split()))==[261,32,57,257]
            if cfg.gpu is not None:
                output=subprocess.check_output(cmd+["--gpu",str(cfg.gpu),"--token","65","--dump-logits"])
                got=struct.unpack("<"+"f"*len(expected),output)
                error=max(abs(a-b) for a,b in zip(got,expected))
                assert all(math.isfinite(v) for v in got) and error<2e-4,(kinds,error)
                print(f"Expert formats {kinds}, max logit error {error:.3g}")
        for end in (0,10,32,len(model.read_bytes())-1024):
            model.write_bytes(model.read_bytes()[:end] if end else b"")
            assert subprocess.run(cmd+["--inspect"],stdout=subprocess.DEVNULL).returncode != 0
            fixture(model,(0,0,1))
        print("GGUF spans, tensor index, BPE and raw control tokens passed")


if __name__ == "__main__":
    main()
