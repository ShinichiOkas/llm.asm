/* tests/fuzz/fuzz_dhcp.c -- drive the real DHCP options parser (net_dhcp_rx). The fuzz bytes
 * are the BOOTP/DHCP message; the shim forces the gating fields so every input reaches the TLV
 * option walk. The message abuts a PROT_NONE guard page (reads past it fault); zeroed canary
 * zones after net_dhcp_buf and net_udp_tx_buf catch any write past those output buffers. */
#include "fuzz_guard.h"
#define CAP 4096      /* one page: guard sits exactly at g+CAP so the message can abut it */

extern void dhcp_fuzz_init(void);
extern void dhcp_fuzz_run(const void *pkt, unsigned long len);
extern unsigned char cz_dhcp[];
extern unsigned char cz_udptx[];

static unsigned char *g;
static void ensure(void){ if(!g){ g=fuzz_guard_region(CAP); dhcp_fuzz_init(); } }

static void one(const uint8_t *d, size_t n){
    if (n > CAP) n = CAP;
    memset(cz_dhcp, 0, 256);
    memset(cz_udptx, 0, 256);
    unsigned char *buf = g + CAP - n;            /* message end abuts the guard page */
    memcpy(buf, d, n);
    dhcp_fuzz_run(buf, (unsigned long)n);
    if (fuzz_canary_tripped(cz_dhcp, 256)) abort();
    if (fuzz_canary_tripped(cz_udptx, 256)) abort();
}

int LLVMFuzzerInitialize(int *a, char ***b){ (void)a;(void)b; ensure(); return 0; }
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n){ ensure(); one(d,n); return 0; }

#ifdef REPLAY_MAIN
int main(int c, char **v){
    ensure();
    static uint8_t b[1 << 20];
    for (int i = 1; i < c; i++){
        FILE *f = fopen(v[i],"rb"); if(!f){perror(v[i]); return 2;}
        size_t n = fread(b,1,sizeof b,f); fclose(f);
        one(b,n);
    }
    printf("fuzz_dhcp: replayed %d input(s) clean\n", c-1);
    return 0;
}
#endif
