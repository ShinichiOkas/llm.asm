#!/usr/bin/env python3
"""gen_gemv_k.py - write gemv_q4k/q5k/q6k/iq4xs_kernel.s (RDNA2 wave32).

  tools/gen_gemv_k.py q4k > gemv_q4k_kernel.s
  tools/gen_gemv_k.py q5k > gemv_q5k_kernel.s
  tools/gen_gemv_k.py q6k > gemv_q6k_kernel.s
  tools/gen_gemv_k.py iq4xs > gemv_iq4xs_kernel.s

All kernels compute y[r] = (acc ? y[r] : 0) + sum_k W[r][k] x[k] with one
wave per 4 rows, 8 waves per 256-thread workgroup (grid = N * 8 work-items).
Each lane owns one 32-value sub-block per iteration, so one iteration covers
1024 columns: K must be a multiple of 1024 and N a multiple of 32.

The weights use repacked K-quant layouts (see gpu_model.asm upload_k*):
every 32-value sub-block s of a row has its 4-bit part in 16 bytes where
byte j holds value j in the low nibble and value 16 + j in the high nibble.

Q4_K  (value = d * sc[s] * q - dmin * m[s], q in 0..15)
  Q  rows of K/2  bytes   16 B per sub-block (nibbles as above)
  S  rows of K/16 bytes   u8 sc, u8 m per sub-block (6-bit values)
  D  rows of K/64 bytes   f16 d | f16 dmin << 16 per 256-value super-block
  kernarg: +0 Q, +8 S, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 D

Q5_K  (value = d * sc[s] * q - dmin * m[s], q in 0..31)
  Q  rows of K/2  bytes   low 4 bits, nibbles as above
  QH rows of K/8  bytes   1 dword per sub-block: value 4w+b keeps bit 4 at
                          bit 8b + w, value 16+4w+b at bit 8b + 4 + w
  S, D                    as Q4_K
  kernarg: +0 Q, +8 QH, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 S, +56 D

IQ4_XS (value = d * sc[s] * kvalues_iq4nl[q], q in 0..15, sc = 6-bit - 32)
  Q  rows of K/2   bytes  nibbles as above (GGUF's own order, copied as is)
  SC rows of K/32  bytes  i8 sc per sub-block
  D  rows of K/128 bytes  f16 d per super-block
  kernarg: +0 Q, +8 SC, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 D
  The 16-entry table is looked up with v_perm_b32 (entries + 128, so bytes
  stay unsigned for v_cvt_f32_ubyte; the bias is removed with -128 * sum x).

Q6_K  (value = d * sc[g] * (q - 32), q in 0..63, g = 16-value group)
  QL rows of K/2   bytes  low 4 bits, nibbles as above
  QH rows of K/4   bytes  2 dwords per sub-block: h0 for values 0..15,
                          h1 for 16..31; value 4w+b (or 16+4w+b) keeps its
                          top 2 bits at bit 8b + 2w
  SC rows of K/16  bytes  i8 scale of values 0..15, i8 scale of 16..31
  D  rows of K/128 bytes  f16 d per super-block
  kernarg: +0 QL, +8 QH, +16 x, +24 y, +32 iters, +36 K, +40 acc, +48 SC, +56 D
"""
import sys

kind = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else ""
assert kind in ("q4k", "q5k", "q6k", "iq4xs")
assert mode in ("", "moe", "moe512", "gdn")
moe = mode in ("moe", "moe512")
GDN = mode == "gdn"              # Q5_K 12288x2048 + fused GDNCONV on rows 0..8191
HALFK = mode == "moe512"         # K = 512: lanes 0-15 and 16-31 take 4 rows each
SWIGLU = mode == "moe"           # gate|up: rows (r, r+1, r+N/2, r+N/2+1) -> silu(gate)*up
assert not moe or kind in ("q4k", "iq4xs")
assert not GDN or kind == "q5k"
o = []
_e = o.append


def e(line):
    if moe and line.startswith("// kd: name="):
        line = line.replace("karg=56", "karg=52").replace("name=gemv_" + kind, "name=gemv_" + kind + "_" + mode)
    elif GDN and line.startswith("// kd: name="):
        line = line.replace("karg=64", "karg=48").replace("name=gemv_q5k", "name=gemv_q5k_gdn")
    _e(line)

X = 16                     # v16..v47: this lane's 32 x values
ACC = 88                   # v88..v91: one accumulator per row

if kind == "q4k":
    e("// kd: name=gemv_q4k karg=56 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q4_K (Q nibbles, S sc/m bytes, D f16 d|dmin).")
    e("// doc: kernarg +0 Q, +8 S, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    # regions: (kernarg sgpr pair of base, row stride shift: stride = K >> sh, first row sgpr)
    regions = [("Q", 4, 1, 16), ("S", 6, 4, 44), ("D", 40, 6, 52)]
    per_row = 6            # q0..q3, S, D
elif kind == "iq4xs":
    e("// kd: name=gemv_iq4xs karg=56 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked IQ4_XS (Q nibbles, SC i8 per 32, D f16 per 256).")
    e("// doc: kernarg +0 Q, +8 SC, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("Q", 4, 1, 16), ("SC", 6, 5, 44), ("D", 40, 7, 52)]
    per_row = 6            # q0..q3, SC, D
elif kind == "q5k":
    e("// kd: name=gemv_q5k karg=64 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q5_K (Q nibbles, QH bit 4, S sc/m bytes, D f16 d|dmin).")
    e("// doc: kernarg +0 Q, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,")
    e("// doc:         +48 S, +56 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("Q", 4, 1, 16), ("QH", 6, 3, 44), ("S", 40, 4, 52), ("D", 42, 6, 60)]
    per_row = 7            # q0..q3, H, S, D
else:
    e("// kd: name=gemv_q6k karg=64 lds=0 vgprs=96")
    e("// doc: y[r] (+)= W[r] . x, W in repacked Q6_K (QL nibbles, QH top bits, SC i8, D f16).")
    e("// doc: kernarg +0 QL, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,")
    e("// doc:         +48 SC, +56 D")
    e("// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.")
    regions = [("QL", 4, 1, 16), ("QH", 6, 2, 44), ("SC", 40, 4, 52), ("D", 42, 7, 60)]
    per_row = 8            # ql0..ql3, h0, h1, SC, D

if moe:
    _e("// doc: MoE variant: the weights of expert ids[slot] start at table[ids[slot]], one")
    _e("// doc: [Q | S/SC | D] block of N rows per expert. slot = workgroup id / 32.")
    _e("// doc: kernarg +0 u64 table[n_expert], +8 u32 ids[], +16 x, +24 y, +32 iters, +36 K,")
    _e("// doc:         +40 acc, +44 u32 N, +48 u32 x stride per slot (bytes); y += slot * N * 4")
    if HALFK:
        _e("// doc: K = 512 (iters = 1): lanes 0-15 take rows r..r+3, lanes 16-31 rows r+4..r+7;")
        _e("// doc: grid N*4 per slot, N % 64 == 0, N / 64 == 32 workgroups per slot.")
    else:
        _e("// doc: grid N*8 per slot, N / 32 == 32 workgroups per slot.")
if GDN:
    _e("// doc: GDN variant: N=12288, K=2048 Q5_K GEMV with fused EW_GDNCONV on rows 0..8191.")
    _e("// doc: kernarg +0 Q, +8 x, +16 z_out (rows 8192..12287), +24 co (rows 0..8191),")
    _e("// doc:         +32 st (L_CST[3][8192]), +40 cw (L_CONV[8192][4])")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx4 s[72:75], s[0:1], 0x20")
else:
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx2 s[12:13], s[0:1], 0x20")
    e("  s_load_dword s39, s[0:1], 0x28")
    if moe:
        e("  s_load_dwordx2 s[42:43], s[0:1], 0x2c")
    elif kind in ("q4k", "iq4xs"):
        e("  s_load_dwordx2 s[40:41], s[0:1], 0x30")
    elif kind == "q5k":
        e("  s_load_dwordx4 s[40:43], s[0:1], 0x30")
    else:
        e("  s_load_dwordx4 s[40:43], s[0:1], 0x30")
# row index s14 = wg * 32 + wave * 4; lane = v1
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s14, v1")
if moe:
    e("  s_lshr_b32 s38, s2, 5")               # slot
    e("  s_and_b32 s2, s2, 31")
if HALFK:
    e("  v_and_b32 v1, 15, v0")
    e("  v_bfe_u32 v7, v0, 4, 1")
    e("  s_lshl_b32 s15, s2, 6")
    e("  s_lshl_b32 s14, s14, 3")
elif SWIGLU:
    e("  v_and_b32 v1, 31, v0")
    e("  s_lshl_b32 s15, s2, 4")
    e("  s_lshl_b32 s14, s14, 1")
else:
    e("  v_and_b32 v1, 31, v0")
    e("  s_lshl_b32 s15, s2, 5")
    e("  s_lshl_b32 s14, s14, 2")
e("  s_add_u32 s14, s15, s14")
# lane offsets: v2 = x (lane*128), v3.. per region
e("  v_lshlrev_b32 v2, 7, v1")
if kind == "q4k":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_lshlrev_b32 v4, 1, v1")          # S: lane*2
    e("  v_lshrrev_b32 v5, 3, v1")
    e("  v_lshlrev_b32 v5, 2, v5")          # D: (lane/8)*4
    lane_regs = {"Q": 3, "S": 4, "D": 5}
    adv = {"Q": 512, "S": 64, "D": 16}
elif kind == "iq4xs":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_mov_b32 v4, v1")                 # SC: lane
    e("  v_lshrrev_b32 v5, 3, v1")
    e("  v_lshlrev_b32 v5, 1, v5")          # D: (lane/8)*2
    lane_regs = {"Q": 3, "SC": 4, "D": 5}
    adv = {"Q": 512, "SC": 32, "D": 8}
    # kvalues_iq4nl + 128, four entries per VGPR (v_perm_b32 table)
    lut = [x + 128 for x in (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)]
    for i in range(4):
        word = sum(lut[4 * i + k] << (8 * k) for k in range(4))
        e(f"  v_mov_b32 v{8 + i}, 0x{word:08x}")
elif kind == "q5k":
    e("  v_lshlrev_b32 v3, 4, v1")          # Q: lane*16
    e("  v_lshlrev_b32 v4, 2, v1")          # QH: lane*4
    e("  v_lshlrev_b32 v5, 1, v1")          # S: lane*2
    e("  v_lshrrev_b32 v6, 3, v1")
    e("  v_lshlrev_b32 v6, 2, v6")          # D: (lane/8)*4
    lane_regs = {"Q": 3, "QH": 4, "S": 5, "D": 6}
    adv = {"Q": 512, "QH": 128, "S": 64, "D": 16}
else:
    e("  v_lshlrev_b32 v3, 4, v1")          # QL: lane*16
    e("  v_lshlrev_b32 v4, 3, v1")          # QH: lane*8
    e("  v_lshlrev_b32 v5, 1, v1")          # SC: lane*2
    e("  v_lshrrev_b32 v6, 3, v1")
    e("  v_lshlrev_b32 v6, 1, v6")          # D: (lane/8)*2
    lane_regs = {"QL": 3, "QH": 4, "SC": 5, "D": 6}
    adv = {"QL": 512, "QH": 256, "SC": 64, "D": 8}
for a in range(4):
    e(f"  v_mov_b32 v{ACC + a}, 0")
e("  s_mov_b32 s27, 0x0f0f0f0f")
if kind == "q5k":
    e("  s_mov_b32 s28, 0x10101010")
if kind == "iq4xs":
    e("  s_mov_b32 s28, 0x07070707")
    e("  s_mov_b32 s29, 0xc3000000")        # -128.0
    e("  s_mov_b32 s30, 0x01010101")
if kind == "q6k":
    e("  s_mov_b32 s28, 0x30303030")
    e("  s_mov_b32 s29, 0xc2000000")        # -32.0
# SGPR map check: row-pointer pairs must not touch the fixed registers
fixed = set(range(0, 16)) | {24, 25, 26, 27, 28, 29, 30, 39} | set(range(32, 32 + len(regions) + 1))
for _n, kp, _sh, first in regions:
    fixed |= {kp, kp + 1}
used = set()
for _n, _kp, _sh, first in regions:
    rng = set(range(first, first + 8))
    assert not (rng & fixed) and not (rng & used), f"SGPR overlap in region {_n}"
    used |= rng
# advance constants
const_sg = {}
nxt = 32
for name, *_ in regions:
    const_sg[name] = nxt
    e(f"  s_movk_i32 s{nxt}, 0x{adv[name]:x}")
    nxt += 1
const_sg["X"] = nxt
e(f"  s_movk_i32 s{nxt}, 0x1000")
e("  s_waitcnt lgkmcnt(0)")
if GDN:
    # Rearrange kernarg pointers and derive QH/S/D from Q (N=12288, K=2048 -> N*K = 0x1800000)
    e("  s_mov_b64 s[68:69], s[8:9]")             # z_out
    e("  s_mov_b64 s[70:71], s[10:11]")           # co
    e("  s_mov_b64 s[8:9], s[6:7]")               # x
    e("  s_add_u32 s6, s4, 0xc00000")             # QH = Q + N*K/2
    e("  s_addc_u32 s7, s5, 0")
    e("  s_add_u32 s40, s6, 0x300000")            # S = QH + N*K/8
    e("  s_addc_u32 s41, s7, 0")
    e("  s_add_u32 s42, s40, 0x180000")           # D = S + N*K/16
    e("  s_addc_u32 s43, s41, 0")
    e("  s_mov_b32 s12, 2")                       # iters = 2048 / 1024
    e("  s_movk_i32 s13, 2048")                   # K
if moe:
    e("  s_lshl_b32 s20, s38, 2")
    e("  s_load_dword s20, s[6:7], s20")      # expert id of this slot
    e("  s_mul_i32 s21, s38, s42")
    e(f"  s_lshl_b32 s21, s21, {1 if SWIGLU else 2}")
    e("  s_add_u32 s10, s10, s21")            # y += slot * (N/2 if SWIGLU else N) * 4
    e("  s_addc_u32 s11, s11, 0")
    e("  s_mul_i32 s21, s38, s43")
    e("  s_add_u32 s8, s8, s21")              # x += slot * stride
    e("  s_addc_u32 s9, s9, 0")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_lshl_b32 s20, s20, 3")
    e("  s_load_dwordx2 s[4:5], s[4:5], s20")
    e("  s_mul_i32 s21, s42, s13")            # N * K
    e("  s_lshl_b32 s26, s14, 2")
    e("  s_add_u32 s24, s10, s26")            # y row pointer s[24:25] = y + row*4
    e("  s_addc_u32 s25, s11, 0")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_cmp_eq_u64 s[4:5], 0")             # cache miss: skip weights, write 0
    e("  s_cbranch_scc1 .Lzero_out")
    e("  s_lshr_b32 s22, s21, 1")
    e("  s_add_u32 s6, s4, s22")              # S / SC = base + N*K/2
    e("  s_addc_u32 s7, s5, 0")
    e(f"  s_lshr_b32 s22, s21, {5 if kind == 'iq4xs' else 4}")
    e("  s_add_u32 s40, s6, s22")             # D
    e("  s_addc_u32 s41, s7, 0")
# per-region row bases: 4 pairs starting at first_sgpr
for name, kpair, sh, first in regions:
    e(f"  s_lshr_b32 s26, s13, {sh}")       # stride = K >> sh
    e("  s_mul_i32 s15, s14, s26")
    e(f"  s_add_u32 s{first}, s{kpair}, s15")
    e(f"  s_addc_u32 s{first + 1}, s{kpair + 1}, 0")
    if SWIGLU:
        e(f"  s_add_u32 s{first + 2}, s{first}, s26")
        e(f"  s_addc_u32 s{first + 3}, s{first + 1}, 0")
        e("  s_lshr_b32 s38, s42, 1")
        e("  s_mul_i32 s38, s38, s26")      # (N/2) * stride
        e(f"  s_add_u32 s{first + 4}, s{first}, s38")
        e(f"  s_addc_u32 s{first + 5}, s{first + 1}, 0")
        e(f"  s_add_u32 s{first + 6}, s{first + 4}, s26")
        e(f"  s_addc_u32 s{first + 7}, s{first + 5}, 0")
    else:
        for r in range(1, 4):
            b = first + 2 * r
            e(f"  s_add_u32 s{b}, s{b - 2}, s26")
            e(f"  s_addc_u32 s{b + 1}, s{b - 1}, 0")
if HALFK:                                   # lanes 16-31: rows r+4..r+7
    for name, kpair, sh, first in regions:
        if sh >= 2:                         # 4 * stride = K >> (sh - 2)
            e(f"  s_lshr_b32 s26, s13, {sh - 2}")
        else:
            e(f"  s_lshl_b32 s26, s13, {2 - sh}")
        e("  v_mul_u32_u24 v12, s26, v7")
        e(f"  v_add_nc_u32 v{lane_regs[name]}, v{lane_regs[name]}, v12")
if not moe and not GDN:
    # y row pointer s[24:25] = y + row*4
    e("  s_lshl_b32 s26, s14, 2")
    e("  s_add_u32 s24, s10, s26")
    e("  s_addc_u32 s25, s11, 0")

e(".Lloop:")
for i in range(8):
    e(f"  global_load_dwordx4 v[{X + 4 * i}:{X + 4 * i + 3}], v2, s[8:9] offset:{16 * i}")
R = 52 if kind in ("q4k", "iq4xs") else 48


def rbase(r):
    return R + per_row * r


def pair(name, r):
    first = [g for g in regions if g[0] == name][0][3]
    return f"s[{first + 2 * r}:{first + 2 * r + 1}]"


for r in range(4):
    b = rbase(r)
    if kind == "q4k":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_ushort v{b + 4}, v4, {pair('S', r)}")
        e(f"  global_load_dword v{b + 5}, v5, {pair('D', r)}")
    elif kind == "iq4xs":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_sbyte v{b + 4}, v4, {pair('SC', r)}")
        e(f"  global_load_ushort v{b + 5}, v5, {pair('D', r)}")
    elif kind == "q5k":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('Q', r)}")
        e(f"  global_load_dword v{b + 4}, v4, {pair('QH', r)}")
        e(f"  global_load_ushort v{b + 5}, v5, {pair('S', r)}")
        e(f"  global_load_dword v{b + 6}, v6, {pair('D', r)}")
    else:
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, {pair('QL', r)}")
        e(f"  global_load_dwordx2 v[{b + 4}:{b + 5}], v4, {pair('QH', r)}")
        e(f"  global_load_ushort v{b + 6}, v5, {pair('SC', r)}")
        e(f"  global_load_ushort v{b + 7}, v6, {pair('D', r)}")
loads_per_row = 3 if kind in ("q4k", "iq4xs") else 4
if kind == "q4k":
    e("  s_waitcnt vmcnt(0)")
else:
    e(f"  s_waitcnt vmcnt({4 * loads_per_row})")

if kind in ("q4k", "q5k", "iq4xs"):
    SX, T, C, TMP, TA, TB, TS, TQ = 84, 85, 86, 87, 76, 77, 78, 79
    THI, TM = 80, 81
    e(f"  v_add_f32 v{SX}, v{X}, v{X + 1}")
    for i in range(2, 32):
        e(f"  v_add_f32 v{SX}, v{X + i}, v{SX}")
else:
    SXL, SXH, TL, TH, C, TQ, TS, TN = 80, 81, 82, 83, 84, 85, 86, 87
    e(f"  v_add_f32 v{SXL}, v{X}, v{X + 1}")
    for i in range(2, 16):
        e(f"  v_add_f32 v{SXL}, v{X + i}, v{SXL}")
    e(f"  v_add_f32 v{SXH}, v{X + 16}, v{X + 17}")
    for i in range(18, 32):
        e(f"  v_add_f32 v{SXH}, v{X + i}, v{SXH}")


def dot4(acc, src_reg, xbase):
    for bb in range(4):
        e(f"  v_cvt_f32_ubyte{bb} v{C}, v{src_reg}")
        e(f"  v_fmac_f32 v{acc}, v{C}, v{xbase + bb}")


def iq4_lut(dst):
    """bytes of v{TMP} (nibbles 0..15) -> kvalues_iq4nl + 128 in v{dst}"""
    e(f"  v_and_b32 v{TS}, s28, v{TMP}")             # index 0..7
    e(f"  v_perm_b32 v{dst}, v9, v8, v{TS}")         # entries 0..7
    e(f"  v_perm_b32 v{THI}, v11, v10, v{TS}")       # entries 8..15
    e(f"  v_lshrrev_b32 v{TS}, 3, v{TMP}")
    e(f"  v_and_b32 v{TS}, s30, v{TS}")              # bit 3 per byte
    e(f"  v_lshlrev_b32 v{TM}, 8, v{TS}")
    e(f"  v_sub_nc_u32 v{TM}, v{TM}, v{TS}")         # 0x00 / 0xFF per byte
    e(f"  v_bfi_b32 v{dst}, v{TM}, v{THI}, v{dst}")


for r in range(4):
    if kind != "q4k":
        e(f"  s_waitcnt vmcnt({(3 - r) * loads_per_row})")
    b = rbase(r)
    if kind == "iq4xs":
        e(f"  v_mov_b32 v{T}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            iq4_lut(TQ)
            dot4(T, TQ, X + 4 * w)
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            iq4_lut(TQ)
            dot4(T, TQ, X + 16 + 4 * w)
        e(f"  v_fmac_f32 v{T}, s29, v{SX}")              # remove the +128 bias
        e(f"  v_cvt_f32_i32 v{TA}, v{b + 4}")            # sc (sign-extended byte)
        e(f"  v_cvt_f32_f16 v{TB}, v{b + 5}")            # d
        e(f"  v_mul_f32 v{TA}, v{TA}, v{TB}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TA}, v{T}")
    elif kind in ("q4k", "q5k"):
        sreg, dreg = (b + 4, b + 5) if kind == "q4k" else (b + 5, b + 6)
        e(f"  v_mov_b32 v{T}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            if kind == "q5k":                            # bit 4 from QH: 8b + w -> 8b + 4
                e(f"  v_lshlrev_b32 v{TS}, {4 - w}, v{b + 4}")
                e(f"  v_and_or_b32 v{TMP}, v{TS}, s28, v{TMP}")
            dot4(T, TMP, X + 4 * w)
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            if kind == "q5k":                            # 8b + 4 + w -> 8b + 4
                hs = b + 4
                if w:
                    e(f"  v_lshrrev_b32 v{TS}, {w}, v{b + 4}")
                    hs = TS
                e(f"  v_and_or_b32 v{TMP}, v{hs}, s28, v{TMP}")
            dot4(T, TMP, X + 16 + 4 * w)
        e(f"  v_cvt_f32_f16 v{TA}, v{dreg}")             # d
        e(f"  v_cvt_f32_ubyte0 v{C}, v{sreg}")           # sc
        e(f"  v_mul_f32 v{TA}, v{TA}, v{C}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TA}, v{T}")
        e(f"  v_lshrrev_b32 v{TB}, 16, v{dreg}")
        e(f"  v_cvt_f32_f16 v{TB}, v{TB}")               # dmin
        e(f"  v_cvt_f32_ubyte1 v{C}, v{sreg}")           # m
        e(f"  v_mul_f32 v{TB}, v{TB}, v{C}")
        e(f"  v_mul_f32 v{TB}, v{TB}, v{SX}")
        e(f"  v_sub_f32 v{ACC + r}, v{ACC + r}, v{TB}")
    else:
        e(f"  v_mov_b32 v{TL}, 0")
        e(f"  v_mov_b32 v{TH}, 0")
        for half, (acc, h, xoff) in enumerate(((TL, b + 4, 0), (TH, b + 5, 16))):
            for w in range(4):
                if half == 0:
                    e(f"  v_and_b32 v{TN}, s27, v{b + w}")
                else:
                    e(f"  v_lshrrev_b32 v{TN}, 4, v{b + w}")
                    e(f"  v_and_b32 v{TN}, s27, v{TN}")
                hs = h
                if w == 0:
                    e(f"  v_lshlrev_b32 v{TS}, 4, v{h}"); hs = TS
                elif w == 1:
                    e(f"  v_lshlrev_b32 v{TS}, 2, v{h}"); hs = TS
                elif w == 3:
                    e(f"  v_lshrrev_b32 v{TS}, 2, v{h}"); hs = TS
                e(f"  v_and_or_b32 v{TQ}, v{hs}, s28, v{TN}")
                dot4(acc, TQ, X + xoff + 4 * w)
        e(f"  v_fmac_f32 v{TL}, s29, v{SXL}")            # sum (q - 32) x
        e(f"  v_fmac_f32 v{TH}, s29, v{SXH}")
        e(f"  v_bfe_i32 v{TS}, v{b + 6}, 0, 8")
        e(f"  v_cvt_f32_i32 v{TS}, v{TS}")
        e(f"  v_mul_f32 v{TL}, v{TS}, v{TL}")
        e(f"  v_bfe_i32 v{TS}, v{b + 6}, 8, 8")
        e(f"  v_cvt_f32_i32 v{TS}, v{TS}")
        e(f"  v_fmac_f32 v{TL}, v{TS}, v{TH}")
        e(f"  v_cvt_f32_f16 v{TS}, v{b + 7}")
        e(f"  v_fmac_f32 v{ACC + r}, v{TS}, v{TL}")

e(f"  v_add_nc_u32 v2, s{const_sg['X']}, v2")
for name, *_ in regions:
    e(f"  v_add_nc_u32 v{lane_regs[name]}, s{const_sg[name]}, v{lane_regs[name]}")
e("  s_sub_u32 s12, s12, 1")
e("  s_cmp_lg_u32 s12, 0")
e("  s_cbranch_scc1 .Lloop")

for m in ((8, 4, 2, 1) if HALFK else (16, 8, 4, 2, 1)):
    for a in range(4):
        e(f"  ds_swizzle_b32 v{92 + a}, v{ACC + a} offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    for a in range(4):
        e(f"  v_add_f32 v{ACC + a}, v{ACC + a}, v{92 + a}")
if GDN:
    # Fused EW_GDNCONV for rows 0..8191 -> co; raw store for rows 8192..12287 -> z_out
    e("  s_mov_b32 exec_lo, 1")
    e("  s_cmp_ge_u32 s14, 8192")
    e("  s_cbranch_scc1 .Lzstore")
    e("  s_lshl_b32 s15, s14, 2")
    e("  v_mov_b32 v2, s15")                      # r * 4
    e("  s_lshl_b32 s16, s14, 4")
    e("  v_mov_b32 v3, s16")                      # r * 16
    e("  s_add_u32 s76, s72, 0x8000")             # st1
    e("  s_addc_u32 s77, s73, 0")
    e("  s_add_u32 s78, s76, 0x8000")             # st2
    e("  s_addc_u32 s79, s77, 0")
    e("  global_load_dwordx4 v[4:7], v2, s[72:73]")
    e("  global_load_dwordx4 v[8:11], v2, s[76:77]")
    e("  global_load_dwordx4 v[12:15], v2, s[78:79]")
    e("  global_load_dwordx4 v[16:19], v3, s[74:75] offset:0")
    e("  global_load_dwordx4 v[20:23], v3, s[74:75] offset:16")
    e("  global_load_dwordx4 v[24:27], v3, s[74:75] offset:32")
    e("  global_load_dwordx4 v[28:31], v3, s[74:75] offset:48")
    e("  s_mov_b32 s26, 0xbfb8aa3b")
    e("  s_waitcnt vmcnt(0)")
    e("  global_store_dwordx4 v2, v[8:11], s[72:73]")
    e("  global_store_dwordx4 v2, v[12:15], s[76:77]")
    e("  global_store_dwordx4 v2, v[88:91], s[78:79]")
    for k in range(4):
        w0 = 16 + 4 * k
        dst = 92 + k
        e(f"  v_mul_f32 v{dst}, v{w0}, v{4 + k}")
        e(f"  v_fmac_f32 v{dst}, v{w0 + 1}, v{8 + k}")
        e(f"  v_fmac_f32 v{dst}, v{w0 + 2}, v{12 + k}")
        e(f"  v_fmac_f32 v{dst}, v{w0 + 3}, v{ACC + k}")
        e(f"  v_mul_f32 v32, s26, v{dst}")
        e("  v_exp_f32 v32, v32")
        e("  v_add_f32 v32, 1.0, v32")
        e("  v_rcp_f32 v32, v32")
        e(f"  v_mul_f32 v{dst}, v{dst}, v32")
    e("  global_store_dwordx4 v2, v[92:95], s[70:71]")
    e("  s_endpgm")
    e(".Lzstore:")
    e("  s_sub_u32 s15, s14, 8192")
    e("  s_lshl_b32 s15, s15, 2")
    e("  v_mov_b32 v2, s15")
    e(f"  global_store_dwordx4 v2, v[{ACC}:{ACC + 3}], s[68:69]")
    e("  s_endpgm")
elif SWIGLU:
    e("  s_mov_b32 exec_lo, 1")
    e("  s_mov_b32 s26, 0xbfb8aa3b")
    e(f"  v_mul_f32 v92, s26, v{ACC}")
    e("  v_exp_f32 v92, v92")
    e("  v_add_f32 v92, 1.0, v92")
    e("  v_rcp_f32 v92, v92")
    e(f"  v_mul_f32 v{ACC}, v{ACC}, v92")
    e(f"  v_mul_f32 v{ACC}, v{ACC}, v{ACC + 2}")
    e(f"  v_mul_f32 v93, s26, v{ACC + 1}")
    e("  v_exp_f32 v93, v93")
    e("  v_add_f32 v93, 1.0, v93")
    e("  v_rcp_f32 v93, v93")
    e(f"  v_mul_f32 v{ACC + 1}, v{ACC + 1}, v93")
    e(f"  v_mul_f32 v{ACC + 1}, v{ACC + 1}, v{ACC + 3}")
    e(".Lzero_out:")
    e("  s_mov_b32 exec_lo, 1")
    e("  v_mov_b32 v2, 0")
    e(f"  global_store_dwordx2 v2, v[{ACC}:{ACC + 1}], s[24:25]")
    e("  s_endpgm")
else:
    if moe:
        e(".Lzero_out:")
    if HALFK:
        e("  s_mov_b32 exec_lo, 0x10001")
        e("  v_lshlrev_b32 v2, 4, v7")
    else:
        e("  s_mov_b32 exec_lo, 1")
        e("  v_mov_b32 v2, 0")
    e("  s_cmp_eq_u32 s39, 0")
    e("  s_cbranch_scc1 .Lstore")
    e("  global_load_dwordx4 v[92:95], v2, s[24:25]")
    e("  s_waitcnt vmcnt(0)")
    for a in range(4):
        e(f"  v_add_f32 v{ACC + a}, v{ACC + a}, v{92 + a}")
    e(".Lstore:")
    e(f"  global_store_dwordx4 v2, v[{ACC}:{ACC + 3}], s[24:25]")
    e("  s_endpgm")
print("\n".join(o))
