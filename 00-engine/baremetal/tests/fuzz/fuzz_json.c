/* tests/fuzz/fuzz_json.c -- drive the real chat-completions JSON parser (http_parse_chat_json,
 * reached through http_try_handle). The fuzz bytes become the request body of a valid, authed
 * POST /v1/chat/completions; the whole request abuts a PROT_NONE guard page so any read past it
 * faults. Over-writes into the parse buffers are caught by the parser's documented output
 * invariants (msg_count, max_tokens, msg_text cursor). */
#include "fuzz_guard.h"
#define RX_CAP        24576
#define MSG_TEXT_CAP  16384
#define MAX_MSGS      64
#define TOKEN "0123456789abcdef0123456789abcdef"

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
    if (n > RX_CAP - 256) n = RX_CAP - 256;   /* leave room for the request headers (< 256 B) */
    char hdr[256];
    int h = snprintf(hdr, sizeof hdr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\n"
        "Authorization: Bearer " TOKEN "\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\n\r\n", n);               /* Content-Length now matches the body */
    size_t total = (size_t)h + n;
    unsigned char *buf = g + RX_CAP - total;               /* request end abuts the guard page */
    memcpy(buf, hdr, (size_t)h);
    memcpy(buf + h, d, n);
    http_fuzz_run(buf, (unsigned long)total);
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
    printf("fuzz_json: replayed %d input(s) clean\n", c-1);
    return 0;
}
#endif
