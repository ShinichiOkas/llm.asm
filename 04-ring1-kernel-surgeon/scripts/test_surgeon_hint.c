/*
 * Host unit test for R1ContextHint NUL-termination in surgeon_set_hint().
 * Build & run:
 *   gcc -O2 -Wall -Wextra -Werror -Ihv scripts/test_surgeon_hint.c -o /tmp/test_surgeon_hint && /tmp/test_surgeon_hint
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "types.h"
#include "fb.h"
#include "svm.h"
#include "smp.h"
#include "llm_engine.h"

/* Stubs required by hv/surgeon.c */
void *hv_memset(void *dst, int c, size_t n) { return memset(dst, c, n); }
void *hv_memcpy(void *dst, const void *src, size_t n) { return memcpy(dst, src, n); }
size_t hv_strlen(const char *s) { return strlen(s); }
int hv_strncmp(const char *a, const char *b, size_t n) { return strncmp(a, b, n); }
int hv_snprintf(char *buf, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
    return r;
}
void kprintf(const char *fmt, ...) { (void)fmt; }
uint64_t read_tsc(void) { return 0; }
void enable_avx2_cpu(void) {}
void xsave_state(void *buf) { (void)buf; }
void xrstor_state(const void *buf) { (void)buf; }
int r1_smp_num_cpus(void) { return 1; }
void r1_smp_dispatch(R1ParallelFn fn, void *ctx) { (void)fn; (void)ctx; }
bool r1_llm_init(R1LlmState *st, const void *model_base, void *arena_64mb, R1ParallelDispatch dispatch) {
    (void)st; (void)model_base; (void)arena_64mb; (void)dispatch;
    return false;
}
int r1_llm_generate(R1LlmState *st, const char *system_msg, const char *user_msg,
                    char *out_text, int max_out_bytes, int max_new_tokens,
                    int *prompt_toks_out, int *gen_toks_out,
                    R1TokenCallback cb, void *cb_ctx) {
    (void)st; (void)system_msg; (void)user_msg; (void)out_text;
    (void)max_out_bytes; (void)max_new_tokens; (void)prompt_toks_out;
    (void)gen_toks_out; (void)cb; (void)cb_ctx;
    return 0;
}
bool guest_gva_to_gpa(uint64_t guest_cr3, uint64_t gva, uint64_t *gpa_out) {
    (void)guest_cr3; (void)gva; *gpa_out = 0; return false;
}
bool guest_read_gva(uint64_t guest_cr3, uint64_t gva, void *dst, size_t len) {
    (void)guest_cr3; (void)gva; (void)dst; (void)len; return false;
}
bool guest_write_gva(uint64_t guest_cr3, uint64_t gva, const void *src, size_t len) {
    (void)guest_cr3; (void)gva; (void)src; (void)len; return false;
}
int x86_decode_len(const uint8_t *code, int max_len) { (void)code; (void)max_len; return 2; }
void fb_draw_thinking_hud(uint32_t event_num, const char *fault_name, uint64_t rip_gva,
                          const uint8_t *orig_bytes, uint8_t insn_len, int n_cores,
                          const char *stream_text) {
    (void)event_num; (void)fault_name; (void)rip_gva; (void)orig_bytes;
    (void)insn_len; (void)n_cores; (void)stream_text;
}
void fb_draw_ai_verdict_hud(uint32_t event_num, const char *fault_name, uint32_t cpl,
                            uint64_t cr2, uint64_t rip_gva, uint64_t rip_gpa,
                            const uint8_t *orig_bytes, uint8_t insn_len,
                            const uint8_t *patch_bytes, uint8_t patch_len,
                            const char *action, const char *diagnosis,
                            int n_cores, uint32_t elapsed_ms, uint32_t gen_toks) {
    (void)event_num; (void)fault_name; (void)cpl; (void)cr2; (void)rip_gva;
    (void)rip_gpa; (void)orig_bytes; (void)insn_len; (void)patch_bytes;
    (void)patch_len; (void)action; (void)diagnosis; (void)n_cores;
    (void)elapsed_ms; (void)gen_toks;
}

#include "../hv/surgeon.c"

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", msg); \
        failures++; \
    } \
} while (0)

int main(void) {
    /* 1. Non-NUL-terminated hint buffers must be forced NUL-terminated by surgeon_set_hint. */
    R1ContextHint raw;
    memset(&raw, 'X', sizeof(raw));
    raw.magic = 0x52314854U;

    surgeon_set_hint(&raw);

    CHECK(g_hint_active == true, "valid magic must activate g_hint");
    CHECK(g_hint.sym[sizeof(g_hint.sym) - 1] == '\0',
          "g_hint.sym must be NUL-terminated");
    CHECK(g_hint.contract[sizeof(g_hint.contract) - 1] == '\0',
          "g_hint.contract must be NUL-terminated");
    CHECK(g_hint.log_tail[sizeof(g_hint.log_tail) - 1] == '\0',
          "g_hint.log_tail must be NUL-terminated");
    CHECK(strlen(g_hint.sym) == sizeof(g_hint.sym) - 1,
          "g_hint.sym prefix bytes preserved");
    CHECK(strlen(g_hint.contract) == sizeof(g_hint.contract) - 1,
          "g_hint.contract prefix bytes preserved");
    CHECK(strlen(g_hint.log_tail) == sizeof(g_hint.log_tail) - 1,
          "g_hint.log_tail prefix bytes preserved");

    /* 2. Already-terminated short strings stay intact. */
    R1ContextHint normal;
    memset(&normal, 0, sizeof(normal));
    normal.magic = 0x52314854U;
    strcpy(normal.sym, "my_func+0x10");
    strcpy(normal.contract, "return 0 on fault");
    strcpy(normal.log_tail, "kernel: ok");

    surgeon_set_hint(&normal);
    CHECK(strcmp(g_hint.sym, "my_func+0x10") == 0, "short sym preserved");
    CHECK(strcmp(g_hint.contract, "return 0 on fault") == 0, "short contract preserved");
    CHECK(strcmp(g_hint.log_tail, "kernel: ok") == 0, "short log_tail preserved");

    /* 3. Invalid magic or NULL disables hint. */
    raw.magic = 0;
    surgeon_set_hint(&raw);
    CHECK(g_hint_active == false, "invalid magic disables hint");
    surgeon_set_hint(NULL);
    CHECK(g_hint_active == false, "NULL disables hint");

    if (failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", failures);
        return 1;
    }
    printf("PASS: surgeon_set_hint NUL-termination verified\n");
    return 0;
}
