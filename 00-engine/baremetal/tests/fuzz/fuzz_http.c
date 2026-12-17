/* tests/fuzz/fuzz_http.c -- drive the real http_try_handle() with arbitrary request bytes.
 * Exercises the HTTP/1.1 request-line + header parser (method/path/version, Host match,
 * duplicate-header and Transfer-Encoding rejection, decimal Content-Length bounds, bearer
 * auth) and the response builders. The request is placed so its last byte abuts a PROT_NONE
 * guard page: any read past the received bytes faults hard (the only reliable oracle for
 * NASM, which ASan cannot instrument). */
#include "fuzz_guard.h"
#define RX_CAP        24576      /* TCP_RX_BUF_CAP, a whole number of pages */
#define MSG_TEXT_CAP  16384      /* HTTP_MSG_TEXT_CAP */
#define MAX_MSGS      64         /* HTTP_MAX_MSGS   */

extern void http_fuzz_init(void);
extern void http_fuzz_run(const void *buf, unsigned long len);
extern unsigned long http_req_msg_count, http_req_max_tokens;
extern unsigned char *http_msg_text_cur;
extern unsigned char  http_msg_text_buf[];

static unsigned char *g;
static void ensure(void){ if(!g){ g=fuzz_guard_region(RX_CAP); http_fuzz_init(); } }

static void check_invariants(void){
    if (http_req_msg_count > MAX_MSGS) abort();
    if (http_req_max_tokens < 1 || http_req_max_tokens > 4096) abort();
    if (http_msg_text_cur < http_msg_text_buf ||
        http_msg_text_cur > http_msg_text_buf + MSG_TEXT_CAP) abort();
}

static void one(const uint8_t *d, size_t n){
    if (n > RX_CAP) n = RX_CAP;
    unsigned char *buf = g + RX_CAP - n;     /* last input byte abuts the guard page */
    memcpy(buf, d, n);
    http_fuzz_run(buf, (unsigned long)n);
    check_invariants();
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
    printf("fuzz_http: replayed %d input(s) clean\n", c-1);
    return 0;
}
#endif
