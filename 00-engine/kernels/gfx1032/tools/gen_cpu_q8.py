#!/usr/bin/env python3
"""gen_cpu_q8.py - write cpu_q8_kernels.inc: the int8 (Q8_K-style activation) row
kernels of cm_batch (cpu_moe.asm), one variant per token count 1..4.

iq4_row{n}q(rsi = IQ4_XS row of 2048, r9 -> 4 int8 x pointers, then their 4 f32
  per-256 scale pointers) -> xmm0..xmm{n-1} = row . x_j
q4k_row{n}q(rsi = Q4_K row of 512, r9 -> 4 int8 h pointers, their 4 f32 per-256
  scale pointers, their 4 int16 per-32 sum pointers) -> xmm0.. = row . h_j
Both keep rbx, rbp, r12..r15 and jump to cb_red4 (ymm6..9 -> xmm0..3).
"""
T = ["rdi", "rdx", "rcx", "rax"]
D = ["r12", "r13", "r14", "r15"]
o = []
a = o.append


def prologue(frame):
    a("    push    rbx\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    a(f"    sub     rsp, {frame}")
    for i in range(4):
        a(f"    mov     {T[i]}, [r9 + {8 * i}]")
        a(f"    mov     {D[i]}, [r9 + {32 + 8 * i}]")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")


def epilogue(frame, nt, rowb):
    a(f"    add     rsi, {rowb}")
    for i in range(nt):
        a(f"    add     {T[i]}, 256\n    add     {D[i]}, 4")
    a("    dec     r8d\n    jnz     .blk")
    a(f"    add     rsp, {frame}")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbx")
    a("    jmp     cb_red4\n")


def iq4(nt):
    a(f"iq4_row{nt}q:")
    prologue(48)
    a("    vbroadcasti128 ymm13, [iq4_lut]\n    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 8\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    a("    movzx   r9d, word [rsi + 2]\n    mov     r10d, [rsi + 4]")
    for ib in range(8):
        a(f"""    mov     r11d, r10d
    shr     r11d, {4 * ib}
    and     r11d, 15
    mov     ebx, r9d
    shr     ebx, {2 * ib}
    and     ebx, 3
    shl     ebx, 4
    or      r11d, ebx
    sub     r11d, 32
    mov     [rsp + {4 * ib}], r11d""")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for ib in range(8):
        a(f"""    vmovdqu xmm0, [rsi + {8 + 16 * ib}]
    vpsrlw  xmm1, xmm0, 4
    vinserti128 ymm0, ymm0, xmm1, 1
    vpand   ymm0, ymm0, ymm12
    vpshufb ymm10, ymm13, ymm0
    vpabsb  ymm11, ymm10
    vpbroadcastw ymm14, [rsp + {4 * ib}]""")
        for t in range(nt):
            a(f"""    vmovdqu ymm0, [{T[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0""")
    a("    movzx   r10d, word [rsi]\n    vmovd   xmm0, r10d\n    vcvtph2ps xmm0, xmm0")
    for t in range(nt):
        a(f"""    vmulss  xmm1, xmm0, [{D[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    epilogue(48, nt, 136)


def q4k(nt):
    a(f"q4k_row{nt}q:")
    prologue(88)
    a("    vmovdqu ymm0, [r9 + 64]\n    vmovdqu [rsp + 48], ymm0")
    a("    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 2\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    for j in range(8):
        if j < 4:
            a(f"""    movzx   r10d, byte [rsi + {4 + j}]
    and     r10d, 63
    movzx   r11d, byte [rsi + {8 + j}]
    and     r11d, 63""")
        else:
            a(f"""    movzx   r10d, byte [rsi + {8 + j}]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   ebx, byte [rsi + {j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r10d, ebx
    movzx   ebx, byte [rsi + {4 + j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r11d, ebx""")
        a(f"    mov     [rsp + {4 * j}], r10d\n    mov     [rsp + {32 + 2 * j}], r11w")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for k in range(4):
        a(f"""    vmovdqu ymm0, [rsi + {16 + 32 * k}]
    vpand   ymm10, ymm0, ymm12
    vpsrlw  ymm11, ymm0, 4
    vpand   ymm11, ymm11, ymm12
    vpbroadcastw ymm14, [rsp + {8 * k}]
    vpbroadcastw ymm15, [rsp + {8 * k + 4}]""")
        for t in range(nt):
            a(f"""    vpmaddubsw ymm0, ymm10, [{T[t]} + {64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T[t]} + {64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
    a("""    movzx   r10d, word [rsi]
    vmovd   xmm10, r10d
    vcvtph2ps xmm10, xmm10
    movzx   r10d, word [rsi + 2]
    vmovd   xmm11, r10d
    vcvtph2ps xmm11, xmm11
    vmovdqu xmm14, [rsp + 32]""")
    for t in range(nt):
        a(f"""    mov     r10, [rsp + {48 + 8 * t}]
    vpmaddwd xmm0, xmm14, [r10]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [{D[t]}]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm{6 + t}, ymm0, ymm15
    vmulss  xmm1, xmm10, [{D[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1
    add     qword [rsp + {48 + 8 * t}], 16""")
    epilogue(88, nt, 144)


a("; generated by tools/gen_cpu_q8.py")
for line in __doc__.strip().splitlines()[2:]:
    a("; " + line if line else ";")
for n in (1, 2, 3, 4):
    iq4(n)
    q4k(n)
a("section .rodata\nalign 8")
a("iq4_tab:    dq " + ", ".join(f"iq4_row{n}q" for n in (1, 2, 3, 4)))
a("q4k_tab:    dq " + ", ".join(f"q4k_row{n}q" for n in (1, 2, 3, 4)))
a("section .text")
print("\n".join(o))
