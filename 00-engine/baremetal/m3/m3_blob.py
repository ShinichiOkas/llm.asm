"""Pack the M3 engine blob (static ELF64 linked with --emit-relocs) into the
M3 image's blob format.

usage: m3_blob.py BLOB.elf OUT.bin

tokenizer_gguf.asm addresses its tables 32-bit absolute (R_X86_64_32S), so
the blob cannot be PIE; it is linked at a fixed base and the M3 loader moves
it to any address below 2 GB. Output (m3/m3_env.inc M3B_*): a 64-byte header
('BMDENSE1', image bytes, memory bytes, entry offset, fixup count, link base),
the loadable image from the first PT_LOAD (gaps zero-filled), then one
(offset, width) qword pair per absolute reference: R_X86_64_64 (width 8) or
R_X86_64_32 / 32S (width 4) in an allocated section, against a symbol that is
not SHN_ABS. The loader adds (load address - link base) at each. PC-relative
relocations need nothing. Any other type in an allocated section, a PT_INTERP
or a dynamic section is an error.
"""
import struct
import sys

R64, R32, R32S = 1, 10, 11
PC_REL = {2, 4, 24, 26, 41, 42}  # PC32, PLT32, PC64, GOTPC32, GOTPCRELX, REX_GOTPCRELX
PT_LOAD, PT_INTERP, PT_DYNAMIC = 1, 3, 2
SHT_SYMTAB, SHT_RELA = 2, 4
SHF_ALLOC = 2
SHN_ABS = 0xFFF1

elf = open(sys.argv[1], "rb").read()
if elf[:4] != b"\x7fELF" or elf[4] != 2 or struct.unpack_from("<H", elf, 18)[0] != 62:
    sys.exit("not an ELF64 x86-64 file")
(e_entry, e_phoff, e_shoff) = struct.unpack_from("<QQQ", elf, 24)
(e_phentsize, e_phnum, e_shentsize, e_shnum) = struct.unpack_from("<HHHH", elf, 54)

loads = []
for i in range(e_phnum):
    p_type, _fl, p_off, p_vaddr, _pa, p_filesz, p_memsz, _al = struct.unpack_from(
        "<IIQQQQQQ", elf, e_phoff + i * e_phentsize)
    if p_type in (PT_INTERP, PT_DYNAMIC):
        sys.exit("blob needs a dynamic loader")
    if p_type == PT_LOAD:
        loads.append((p_off, p_vaddr, p_filesz, p_memsz))
if not loads:
    sys.exit('no PT_LOAD segments')
base = min(v for _, v, _, _ in loads) & ~0xFFF
file_end = max(v + f for _, v, f, _ in loads) - base
mem_end = (max(v + m for _, v, _, m in loads) - base + 0xFFF) & ~0xFFF
image = bytearray(file_end)
for off, vaddr, size, _ in loads:
    image[vaddr - base:vaddr - base + size] = elf[off:off + size]

secs = [struct.unpack_from("<IIQQQQIIQQ", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
fixups = []
for (_n, sh_type, _f, _a, sh_off, sh_size, sh_link, sh_info, _al, _es) in secs:
    if sh_type != SHT_RELA:
        continue
    target = secs[sh_info]
    if not target[2] & SHF_ALLOC:
        continue
    symtab = secs[sh_link]
    for j in range(sh_size // 24):
        r_off, r_info, _add = struct.unpack_from("<QQq", elf, sh_off + j * 24)
        kind, sym = r_info & 0xFFFFFFFF, r_info >> 32
        if kind in PC_REL:
            continue
        if kind not in (R64, R32, R32S):
            sys.exit(f"relocation type {kind} at {r_off:#x}")
        st_shndx = struct.unpack_from("<H", elf, symtab[4] + sym * 24 + 6)[0]
        if st_shndx == SHN_ABS:
            continue
        if not base <= r_off < base + file_end:
            sys.exit(f"fixup outside the stored image at {r_off:#x}")
        fixups.append((r_off - base, 8 if kind == R64 else 4))

fixups.sort()
hdr = struct.pack("<8sQQQQQ", b"BMDENSE1", file_end, mem_end, e_entry - base, len(fixups), base).ljust(64, b"\0")
out = hdr + bytes(image) + b"".join(struct.pack("<QQ", o, w) for o, w in fixups)
open(sys.argv[2], "wb").write(out)
w4 = sum(1 for _, w in fixups if w == 4)
print(f"m3 blob: link base {base:#x}, image {file_end} B, memory {mem_end} B, entry +{e_entry - base:#x}, "
      f"fixups {len(fixups)} ({w4} 32-bit), file {len(out)} B")
