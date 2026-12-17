/* tests/fuzz/fuzz_guard.h -- shared oracle helpers for the bare-metal parser fuzzers.
 *
 * libFuzzer/ASan cannot see NASM memory accesses, so the only reliable memory-safety
 * oracle for the assembly parsers is a hardware guard page: a PROT_NONE page placed
 * immediately after the usable region makes any load/store past the end fault (SIGSEGV).
 * Over-writes into fixed output buffers are caught with zeroed canary zones (checked
 * still-zero after the parse) and with the parsers' own documented output invariants. */
#ifndef FUZZ_GUARD_H
#define FUZZ_GUARD_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/mman.h>

/* Page-aligned region of `usable` bytes followed by one PROT_NONE guard page.
 * Usable bytes live at [ret, ret+usable); any access at >= rounded-up(usable) faults. */
static inline unsigned char *fuzz_guard_region(size_t usable) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t rounded = (usable + (size_t)pg - 1) / (size_t)pg * (size_t)pg;
    unsigned char *m = mmap(NULL, rounded + (size_t)pg, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED || mprotect(m + rounded, (size_t)pg, PROT_NONE)) {
        perror("fuzz_guard_region");
        exit(2);
    }
    return m;
}

/* non-zero iff any of n bytes at p is set (a tripped canary). */
static inline int fuzz_canary_tripped(const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i]) return 1;
    return 0;
}
#endif
