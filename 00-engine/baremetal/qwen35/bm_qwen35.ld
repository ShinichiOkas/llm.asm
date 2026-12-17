ENTRY(bm_qwen35_entry)
SECTIONS
{
    . = 0x400000;
    .text : {
        *(.text.entry)
        *(.text .text.*)
    }
    . = ALIGN(256);
    .rodata : {
        *(.rodata .rodata.*)
    }
    . = ALIGN(64);
    .data : {
        *(.data .data.*)
    }
    . = ALIGN(64);
    __bss_start = .;
    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    }
    . = ALIGN(4096);
    __bss_end = .;
    /DISCARD/ : {
        *(.comment)
        *(.note.*)
        *(.eh_frame*)
    }
}
