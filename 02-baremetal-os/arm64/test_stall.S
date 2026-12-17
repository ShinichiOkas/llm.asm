/* Test-only CPU1 entry. PSCI succeeds but the worker never publishes idle. */
    .text
    .global __wrap_worker_main
__wrap_worker_main:
    adr     x1, parked
    bl      write_cstr
1:  wfe
    b       1b

parked: .asciz "CPU1 PARKED\n"
