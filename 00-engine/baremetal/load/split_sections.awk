# Split an upstream elf64 NASM source into the two regions of a flat EFI
# image: text (code + rodata) and bss (reservations for the absolute state
# region). extern/global/bits/default lines are dropped; everything else is
# kept verbatim, in order. Usage: awk -v text=T.inc -v bss=B.inc -f this SRC
BEGIN { out = text; IGNORECASE = 1 }
{ low = tolower($0) }
low ~ /^[ \t]*section[ \t]/ {
    split(low, f, /[ \t]+/); name = (f[1] == "" ? f[3] : f[2])
    out = (name ~ /^\.bss/) ? bss : text
    print "; [split] " $0 > out
    next
}
low ~ /^[ \t]*(extern|global|bits|default)[ \t]/ { print "; [split] " $0 > text; next }
{ print > out }
END { printf "" >> text; printf "" >> bss }
