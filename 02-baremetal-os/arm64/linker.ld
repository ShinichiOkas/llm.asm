/* QEMU virt, 1 GiB RAM. Each protection boundary is a 2 MiB block. */
ENTRY(_start)
PHDRS {
    text PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
}
SECTIONS {
    . = 0x40080000;
    .text : { *(.text.boot) *(.text*) } :text
    .rodata : { *(.rodata*) } :text
    ASSERT(. <= 0x40200000, "kernel exceeds RX block")

    . = 0x40200000;
    .data : { *(.data*) } :data
    .bss (NOLOAD) : ALIGN(4096) {
        bss_start = .;
        *(.bss*) *(COMMON)
        . = ALIGN(4096);
        l1 = .;
        . += 4096;
        l2 = .;
        . += 4096;
        bss_end = .;
        . += 65536;
        boot_stack = .;
        . += 65536;
        worker_stack = .;
    } :data
    request = 0x40400000;
    ASSERT(. <= request, "stacks overlap boot request")
    arena = 0x40600000;
    model_base = 0x48000000;
    arena_size = model_base - arena;
    model_limit = 0x80000000 - model_base;
}
