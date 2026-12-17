/* nettest: loaded at 1 MiB, the multiboot header first */
ENTRY(_start)

SECTIONS
{
    . = 0x00100000;
    .text   : { KEEP(*(.multiboot)) *(.text .text.*) }
    .rodata ALIGN(64)   : { *(.rodata .rodata.*) }
    .data   ALIGN(4096) : { *(.data .data.*) }
    .bss    ALIGN(4096) : { *(.bss .bss.*) *(COMMON) }
    /DISCARD/ : { *(.comment) *(.eh_frame) *(.note .note.*) }
}
