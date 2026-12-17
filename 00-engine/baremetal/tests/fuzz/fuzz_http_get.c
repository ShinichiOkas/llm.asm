/* tests/fuzz/fuzz_http_get.c -- drive load/http_get.inc::hg_consume with arbitrary
 * network bytes abutting a PROT_NONE guard page. */
#include "fuzz_guard.h"
#define RX_CAP   8192
#define DST_CAP  4096

extern void hg_fuzz_run(const void *buf, unsigned long len, void *dst, unsigned long expect);
extern unsigned char hg_phase;
extern unsigned long hg_off;
extern unsigned int  hg_hdr_len;

static unsigned char *g_in, *g_dst;
static void ensure(void){
    if(!g_in){ g_in = fuzz_guard_region(RX_CAP); g_dst = fuzz_guard_region(DST_CAP); }
}

static void one(const uint8_t *d, size_t n){
    if (n > RX_CAP) n = RX_CAP;
    unsigned char *buf = g_in + RX_CAP - n;
    memcpy(buf, d, n);
    /* Expect 64 bytes at the end of g_dst so any overrun past 64 faults on PROT_NONE! */
    unsigned long expect = 64;
    hg_fuzz_run(buf, (unsigned long)n, g_dst + DST_CAP - expect, expect);
    if (hg_hdr_len > 4096) abort();
    if (hg_off > expect) abort();
}

int LLVMFuzzerInitialize(int *a, char ***b){ (void)a;(void)b; ensure(); return 0; }
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n){ ensure(); one(d, n); return 0; }

#ifdef REPLAY_MAIN
int main(int c, char **v){
    ensure();
    static uint8_t b[1 << 16];
    for (int i = 1; i < c; i++){
        FILE *f = fopen(v[i], "rb"); if (!f) { perror(v[i]); return 2; }
        size_t n = fread(b, 1, sizeof b, f); fclose(f);
        one(b, n);
    }
    printf("fuzz_http_get: replayed %d input(s) clean\n", c - 1);
    return 0;
}
#endif
