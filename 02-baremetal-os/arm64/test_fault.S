/* Exercise the real synchronous exception vector after MMU setup. */
    .text
    .global __wrap_kernel_main
__wrap_kernel_main:
    brk     #0xabcd
