/* ============================================================================
 * server.c — Ultra-compact single-EXE Windows mini LLM server for llm.asm
 *
 * Links directly against unmodified shared/{math,matmul,tokenizer,transformer,pretok}.asm
 * (AVX2+FMA+F16C Q8_0 Qwen3-0.6B engine) via win_bridge.asm.
 * Built with /DQWEN35 (build.ps1 -Arch qwen35) it serves the Qwen3.5 hybrid
 * engine instead (.asmbin v3, e.g. Qwen3.5-0.8B: Gated DeltaNet + gated
 * attention), with the Qwen3.5 chat template and XML tool calls.
 *
 * Features:
 *   - Zero external DLLs (only Windows built-in kernel32, ws2_32, synchronization)
 *   - Zero-copy PE overlay bundle loader (MapViewOfFile on self .exe -> 0ms extract)
 *   - Hybrid spin-then-WaitOnAddress lock-free Win32 thread pool (bit-exact 1..64T)
 *   - Prefix KV-cache reuse across multi-turn chat
 *   - OpenAI-compatible HTTP API:
 *       GET  /                     (embedded lightweight chat Web UI)
 *       GET  /health               (server & model status)
 *       GET  /v1/models            (OpenAI models list)
 *       POST /v1/chat/completions  (non-streaming & SSE streaming)
 *       POST /v1/completions       (non-streaming & SSE streaming)
 * ============================================================================ */

#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "synchronization.lib")

/* --- Assembly bridge declarations (win_bridge.asm) --- */
typedef struct {
    uint64_t vocab_size;
    uint64_t max_seq;
    uint64_t eos_1;
    uint64_t eos_2;
    float   *logits;
    float   *probs;
    uint64_t dim;
    uint64_t n_layers;
    uint64_t sample_n;        /* argmax / sampling limit (Qwen3: vocab_size) */
    uint64_t tok_im_start;    /* chat-template ids: Qwen3.5 from the v3 header, */
    uint64_t tok_im_end;      /* Qwen3 from constants.inc                       */
    uint64_t tok_think_start;
    uint64_t tok_think_end;
    uint64_t tok_user;
    uint64_t tok_assistant;
    uint64_t tok_nl;
    uint64_t tok_nl2;
} AsmCtxInfo;

extern int64_t  asm_model_init(const void *base, uint64_t size, uint64_t max_seq);
extern void     asm_model_free(void);
extern void     asm_transformer_forward(uint32_t tok, uint64_t pos, int compute_logits);
extern void     asm_transformer_prefill(const uint32_t *toks, uint64_t n, uint64_t pos0);
extern int64_t  asm_kv_reserve(uint64_t n_tokens);
extern void     asm_kv_trim(uint64_t n_tokens);
extern int64_t  asm_tok_encode_bpe(const uint8_t *text, uint64_t len, uint32_t *out, uint64_t max_toks);
extern uint64_t asm_pretok_next(const uint8_t *text, uint64_t len);
extern int      asm_tok_get_piece(uint32_t tok_id, const uint8_t **out_ptr, uint64_t *out_len);
extern void     asm_ctx_get_info(AsmCtxInfo *out);
extern uint64_t asm_argmax_f32(const float *arr, uint64_t n);
extern uint64_t asm_sample_top_p(float *logits, float *probs, uint64_t vocab,
                                 float temp, float topp, uint64_t *rng, uint64_t top_k);
extern void     asm_quantize_x_q8_0(const float *x, uint64_t K);
extern void     asm_matmul_q8_0_range_any(const void *W, const float *x, float *out,
                                          uint64_t K, uint64_t r0, uint64_t r1);
extern void     asm_gqa_attn_range(uint64_t layer_off, uint64_t pos,
                                   uint64_t scale_gqa_packed, uint64_t h0, uint64_t h1);
#ifdef QWEN35
extern void     asm_deltanet_heads_range(uint64_t h0, uint64_t h1);
#endif

/* --- Data symbols of shared/*.asm (read/written directly) --- */
extern volatile uint64_t q8b_n;          /* matmul.asm: != 0 while a batched-prefill matmul runs */
extern uint32_t          g_prefill_batch; /* transformer.asm: 0 = PREFILL_BATCH_MAX, 1 = per token */
extern const char       *g_model_err;     /* transformer.asm: message of model_init rc=-5 */

#define TOK_TOO_LONG (-1)

/* --- Qwen3 special tokens --- */
#define TOK_IM_START        151644U
#define TOK_IM_END          151645U
#define TOK_TOOL_CALL_START 151657U
#define TOK_TOOL_CALL_END   151658U
#define TOK_TOOL_RESP_START 151665U
#define TOK_TOOL_RESP_END   151666U
#define TOK_THINK_START     151667U
#define TOK_THINK_END       151668U
#define TOK_SYSTEM          8948U
#define TOK_USER            872U
#define TOK_ASSISTANT       77091U
#define TOK_NL              198U
#define TOK_NL2             271U

/* --- PE overlay bundle footer (32 bytes at EOF) --- */
#define BUNDLE_MAGIC "LLMSERV1"
#pragma pack(push, 1)
typedef struct {
    char     magic[8];
    uint64_t offset;
    uint64_t size;
    uint64_t flags;
} BundleFooter;
#pragma pack(pop)

/* --- Global model & runtime state --- */
static HANDLE   g_file_handle   = INVALID_HANDLE_VALUE;
static HANDLE   g_map_handle    = NULL;
static void    *g_map_view      = NULL;
static void    *g_model_base    = NULL;
static uint64_t g_model_size    = 0;
static int      g_model_loaded  = 0;
#ifdef QWEN35
static char     g_model_name[128] = "Qwen3.5-0.8B";
#else
static char     g_model_name[128] = "Qwen3-0.6B";
#endif
static int      g_model_name_set = 0;  /* --model-name given */
static AsmCtxInfo g_info;
static CRITICAL_SECTION g_infer_lock;

/* Prefix KV-cache tracker */
#define MAX_CTX_LIMIT 8192
static uint32_t g_kv_tokens[MAX_CTX_LIMIT];
static uint64_t g_kv_len = 0;

/* Config */
static char     g_host[64] = "127.0.0.1";
static int      g_port     = 8080;
static int      g_threads  = 16;
static uint64_t g_ctx_len  = 2048;
static int      g_use_pretok = 1;  /* Qwen regex pre-tokenizer before BPE (--no-pretok: off) */
static int      g_prefill_bsz = 0; /* --prefill-batch: 0 = engine default (32), 1 = per token */
static int      g_log_ids = 0;     /* --log-ids: print prompt / generated token ids */
#ifdef QWEN35
static void resolve_specials(void); /* added tokens of the vocabulary (after model_init) */
#endif

/* ============================================================================
 * Win32 memory callbacks for shared/transformer.asm
 * ============================================================================ */
void *win_alloc_anon(uint64_t size) {
    void *p = VirtualAlloc(NULL, (SIZE_T)size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return p ? p : (void *)(intptr_t)-1;
}

int64_t win_free_anon(void *ptr, uint64_t size) {
    (void)size;
    if (!ptr || ptr == g_model_base) return 0;
    VirtualFree(ptr, 0, MEM_RELEASE);
    return 0;
}

/* ============================================================================
 * Hybrid spin-then-WaitOnAddress Win32 Thread Pool
 * ============================================================================ */
#define MAX_TP_THREADS 64
#define TP_SPIN_LIMIT  200000

typedef struct {
    __declspec(align(64)) volatile LONG done_gen;
    char pad[60];
} WorkerSlot;

static int              g_tp_n = 1;
static HANDLE           g_tp_handles[MAX_TP_THREADS];
static volatile LONG    g_tp_gen = 0;
static volatile LONG    g_tp_stop = 0;
static volatile LONG    g_tp_waiters = 0;
static WorkerSlot       g_tp_slots[MAX_TP_THREADS];

static const void * volatile g_job_W;
static const void * volatile g_job_x;
static void       * volatile g_job_out;
static uint64_t     volatile g_job_M;
static uint64_t     volatile g_job_K; /* 0 = GQA attention job, JOB_DELTANET = DeltaNet heads */
#define JOB_DELTANET (~(uint64_t)0)

static DWORD WINAPI tp_worker_proc(LPVOID arg) {
    uint64_t tid = (uint64_t)(uintptr_t)arg;
    LONG my_gen = 0;

    for (;;) {
        LONG cur = g_tp_gen;
        if (cur == my_gen) {
            int spun = 0;
            for (int i = 0; i < TP_SPIN_LIMIT; i++) {
                cur = g_tp_gen;
                if (cur != my_gen) { spun = 1; break; }
                YieldProcessor();
            }
            if (!spun) {
                InterlockedIncrement(&g_tp_waiters);
                cur = g_tp_gen;
                if (cur == my_gen) {
                    WaitOnAddress((volatile void *)&g_tp_gen, &my_gen, sizeof(LONG), INFINITE);
                }
                InterlockedDecrement(&g_tp_waiters);
                continue;
            }
        }

        if (g_tp_stop) break;
        my_gen = cur;

        uint64_t M = g_job_M;
        uint64_t N = (uint64_t)g_tp_n;
        uint64_t r0 = (tid * M + N - 1) / N;
        uint64_t r1 = (tid + 1 == N) ? M : (((tid + 1) * M + N - 1) / N);

        if (r1 > r0) {
            uint64_t K = g_job_K;
#ifdef QWEN35
            if (K == JOB_DELTANET) {
                asm_deltanet_heads_range(r0, r1);
            } else
#endif
            if (K != 0) {
                asm_matmul_q8_0_range_any(g_job_W, (const float *)g_job_x, (float *)g_job_out, K, r0, r1);
            } else {
                asm_gqa_attn_range((uint64_t)(uintptr_t)g_job_W,
                                   (uint64_t)(uintptr_t)g_job_x,
                                   (uint64_t)(uintptr_t)g_job_out,
                                   r0, r1);
            }
        }

        MemoryBarrier();
        g_tp_slots[tid].done_gen = my_gen;
    }
    return 0;
}

static void win_tp_init(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_TP_THREADS) n_threads = MAX_TP_THREADS;
    g_tp_n = n_threads;
    g_tp_gen = 0;
    g_tp_stop = 0;
    g_tp_waiters = 0;
    memset(g_tp_slots, 0, sizeof(g_tp_slots));
    memset(g_tp_handles, 0, sizeof(g_tp_handles));

    for (int i = 1; i < n_threads; i++) {
        HANDLE h = CreateThread(NULL, 131072, tp_worker_proc, (LPVOID)(uintptr_t)i, 0, NULL);
        if (!h) {
            g_tp_n = i;
            break;
        }
        g_tp_handles[i] = h;
    }
}

static void win_tp_shutdown(void) {
    if (g_tp_n <= 1) return;
    g_tp_stop = 1;
    InterlockedIncrement(&g_tp_gen);
    WakeByAddressAll((void *)&g_tp_gen);
    for (int i = 1; i < g_tp_n; i++) {
        if (g_tp_handles[i]) {
            WaitForSingleObject(g_tp_handles[i], 2000);
            CloseHandle(g_tp_handles[i]);
            g_tp_handles[i] = NULL;
        }
    }
    g_tp_n = 1;
}

static void tp_dispatch(const void *W, const void *x, void *out, uint64_t M, uint64_t K) {
    if (g_tp_n <= 1) {
#ifdef QWEN35
        if (K == JOB_DELTANET) {
            asm_deltanet_heads_range(0, M);
        } else
#endif
        if (K != 0) {
            asm_matmul_q8_0_range_any(W, (const float *)x, (float *)out, K, 0, M);
        } else {
            asm_gqa_attn_range((uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
                               (uint64_t)(uintptr_t)out, 0, M);
        }
        return;
    }

    g_job_W   = W;
    g_job_x   = x;
    g_job_out = out;
    g_job_M   = M;
    g_job_K   = K;
    MemoryBarrier();

    LONG new_gen = InterlockedIncrement(&g_tp_gen);
    if (g_tp_waiters > 0) {
        WakeByAddressAll((void *)&g_tp_gen);
    }

    uint64_t N = (uint64_t)g_tp_n;
    uint64_t r1 = (M + N - 1) / N;
    if (r1 > 0) {
#ifdef QWEN35
        if (K == JOB_DELTANET) {
            asm_deltanet_heads_range(0, r1);
        } else
#endif
        if (K != 0) {
            asm_matmul_q8_0_range_any(W, (const float *)x, (float *)out, K, 0, r1);
        } else {
            asm_gqa_attn_range((uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x,
                               (uint64_t)(uintptr_t)out, 0, r1);
        }
    }

    for (int tid = 1; tid < g_tp_n; tid++) {
        while (g_tp_slots[tid].done_gen != new_gen) {
            YieldProcessor();
        }
    }
    MemoryBarrier();
}

void win_tp_matmul_q8_0(const void *W, const float *x, float *out, uint64_t M, uint64_t K) {
    /* Batched prefill (q8b_n != 0): bb_matmul already quantized every token's
       activations into the batch slots; workers run the batched kernel. */
    if (q8b_n == 0) asm_quantize_x_q8_0(x, K);
    tp_dispatch(W, x, out, M, K);
}

void win_tp_gqa_attn(uint64_t layer_off, uint64_t pos,
                     uint64_t scale_gqa_packed, uint64_t n_heads) {
    tp_dispatch((const void *)(uintptr_t)layer_off,
                (const void *)(uintptr_t)pos,
                (void *)(uintptr_t)scale_gqa_packed,
                n_heads, 0);
}

#ifdef QWEN35
/* Gated DeltaNet value heads of one layer (job parameters in transformer.asm g_dn_job) */
void win_tp_deltanet(uint64_t n_heads) {
    tp_dispatch(NULL, NULL, NULL, n_heads, JOB_DELTANET);
}
#endif

/* ============================================================================
 * Model loader: external .asmbin OR zero-copy self-EXE PE overlay
 * ============================================================================ */
static int load_model_file(const char *explicit_path) {
    char path[MAX_PATH];
    int from_self = 0;

    if (explicit_path && explicit_path[0]) {
        strncpy(path, explicit_path, sizeof(path) - 1);
        path[sizeof(path) - 1] = '\0';
    } else {
        DWORD n = GetModuleFileNameA(NULL, path, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return -1;
        from_self = 1;
    }

    g_file_handle = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (g_file_handle == INVALID_HANDLE_VALUE) return -2;

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(g_file_handle, &fsz) || fsz.QuadPart < 128) {
        CloseHandle(g_file_handle);
        g_file_handle = INVALID_HANDLE_VALUE;
        return -3;
    }

    g_map_handle = CreateFileMappingA(g_file_handle, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!g_map_handle) {
        CloseHandle(g_file_handle);
        g_file_handle = INVALID_HANDLE_VALUE;
        return -4;
    }

    g_map_view = MapViewOfFile(g_map_handle, FILE_MAP_READ, 0, 0, 0);
    if (!g_map_view) {
        CloseHandle(g_map_handle);
        CloseHandle(g_file_handle);
        g_map_handle = NULL;
        g_file_handle = INVALID_HANDLE_VALUE;
        return -5;
    }

    uint64_t total_sz = (uint64_t)fsz.QuadPart;
    if (from_self) {
        if (total_sz <= sizeof(BundleFooter)) return -6;
        const BundleFooter *ft = (const BundleFooter *)((const uint8_t *)g_map_view + total_sz - sizeof(BundleFooter));
        if (memcmp(ft->magic, BUNDLE_MAGIC, 8) != 0) {
            UnmapViewOfFile(g_map_view); g_map_view = NULL;
            CloseHandle(g_map_handle);   g_map_handle = NULL;
            CloseHandle(g_file_handle);  g_file_handle = INVALID_HANDLE_VALUE;
            return 0; /* No embedded bundle; server runs in UI-only mode */
        }
        if (ft->offset + ft->size > total_sz - sizeof(BundleFooter) || (ft->offset & 63) != 0) {
            return -7;
        }
        g_model_base = (uint8_t *)g_map_view + ft->offset;
        g_model_size = ft->size;
    } else {
        g_model_base = g_map_view;
        g_model_size = total_sz;
    }

    int64_t rc = asm_model_init(g_model_base, g_model_size, g_ctx_len);
    if (rc != 0) {
        fprintf(stderr, "[error] asm_model_init failed: %lld\n", (long long)rc);
        if (rc == -5 && g_model_err) fprintf(stderr, "        %s\n", g_model_err);
        return -8;
    }
    g_prefill_batch = (uint32_t)g_prefill_bsz;

    asm_ctx_get_info(&g_info);
#ifdef QWEN35
    resolve_specials();
    if (!g_model_name_set) {
        if (g_info.dim == 2048) strcpy(g_model_name, "Qwen3.5-2B");
        else if (g_info.dim != 1024) strcpy(g_model_name, "Qwen3.5");
    }
#endif
    g_model_loaded = 1;
    g_kv_len = 0;
    return 1;
}

static void unload_model(void) {
    if (g_model_loaded) {
        asm_model_free();
        g_model_loaded = 0;
    }
    if (g_map_view) { UnmapViewOfFile(g_map_view); g_map_view = NULL; }
    if (g_map_handle) { CloseHandle(g_map_handle); g_map_handle = NULL; }
    if (g_file_handle != INVALID_HANDLE_VALUE) { CloseHandle(g_file_handle); g_file_handle = INVALID_HANDLE_VALUE; }
}

/* ============================================================================
 * Minimal string buffer & JSON helpers (zero dependencies)
 * ============================================================================ */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb, size_t init_cap) {
    sb->cap = init_cap > 64 ? init_cap : 64;
    sb->data = (char *)malloc(sb->cap);
    sb->len = 0;
    if (sb->data) sb->data[0] = '\0';
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static void sb_reserve(StrBuf *sb, size_t add) {
    if (sb->len + add + 1 <= sb->cap) return;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + add + 1) ncap *= 2;
    char *p = (char *)realloc(sb->data, ncap);
    if (!p) return;
    sb->data = p;
    sb->cap = ncap;
}

static void sb_append_mem(StrBuf *sb, const char *s, size_t n) {
    sb_reserve(sb, n);
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append(StrBuf *sb, const char *s) {
    sb_append_mem(sb, s, strlen(s));
}

static void sb_append_json_escaped(StrBuf *sb, const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (c == '"')       sb_append(sb, "\\\"");
        else if (c == '\\') sb_append(sb, "\\\\");
        else if (c == '\b') sb_append(sb, "\\b");
        else if (c == '\f') sb_append(sb, "\\f");
        else if (c == '\n') sb_append(sb, "\\n");
        else if (c == '\r') sb_append(sb, "\\r");
        else if (c == '\t') sb_append(sb, "\\t");
        else if (c < 0x20) {
            char tmp[8];
            snprintf(tmp, sizeof(tmp), "\\u%04x", c);
            sb_append(sb, tmp);
        } else {
            sb_append_mem(sb, (const char *)&c, 1);
        }
    }
}

/* Minimal JSON scanner for OpenAI chat/completions payloads */
static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int parse_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

static void sb_append_utf8(StrBuf *sb, uint32_t cp) {
    uint8_t buf[4];
    if (cp < 0x80) {
        buf[0] = (uint8_t)cp;
        sb_append_mem(sb, (char *)buf, 1);
    } else if (cp < 0x800) {
        buf[0] = (uint8_t)(0xC0 | (cp >> 6));
        buf[1] = (uint8_t)(0x80 | (cp & 0x3F));
        sb_append_mem(sb, (char *)buf, 2);
    } else if (cp < 0x10000) {
        buf[0] = (uint8_t)(0xE0 | (cp >> 12));
        buf[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = (uint8_t)(0x80 | (cp & 0x3F));
        sb_append_mem(sb, (char *)buf, 3);
    } else {
        buf[0] = (uint8_t)(0xF0 | (cp >> 18));
        buf[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        buf[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        buf[3] = (uint8_t)(0x80 | (cp & 0x3F));
        sb_append_mem(sb, (char *)buf, 4);
    }
}

static const char *parse_json_string(const char *p, const char *end, StrBuf *out) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        char c = *p++;
        if (c == '"') return p;
        if (c == '\\' && p < end) {
            char e = *p++;
            switch (e) {
                case '"':  if (out) sb_append_mem(out, "\"", 1); break;
                case '\\': if (out) sb_append_mem(out, "\\", 1); break;
                case '/':  if (out) sb_append_mem(out, "/", 1);  break;
                case 'b':  if (out) sb_append_mem(out, "\b", 1); break;
                case 'f':  if (out) sb_append_mem(out, "\f", 1); break;
                case 'n':  if (out) sb_append_mem(out, "\n", 1); break;
                case 'r':  if (out) sb_append_mem(out, "\r", 1); break;
                case 't':  if (out) sb_append_mem(out, "\t", 1); break;
                case 'u':
                    if (p + 4 <= end) {
                        uint32_t cp = 0;
                        if (parse_hex4(p, &cp)) {
                            p += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                                uint32_t lo = 0;
                                if (parse_hex4(p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    p += 6;
                                }
                            }
                            if (out) sb_append_utf8(out, cp);
                        }
                    }
                    break;
                default:
                    if (out) sb_append_mem(out, &e, 1);
                    break;
            }
        } else {
            if (out) sb_append_mem(out, &c, 1);
        }
    }
    return NULL;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') {
        const char *q = parse_json_string(p, end, NULL);
        return q ? q : end;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                const char *q = parse_json_string(p, end, NULL);
                p = q ? q : end;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

typedef struct {
    char *name;
    char *arguments; /* raw JSON object text */
} ToolCallSpec;

typedef struct {
    char          role[16];
    char         *content;
    ToolCallSpec *tool_calls;
    int           n_tool_calls;
} ChatMsg;

typedef struct {
    ChatMsg *msgs;
    int      n_msgs;
    char   **tools_raw;
    int      n_tools;
    char    *prompt;
    int      max_tokens;
    float    temperature;
    float    top_p;
    uint64_t top_k;    /* 0 = off */
    int      stream;
    int      think;
    uint64_t seed;
} InferReq;

static void infer_req_free(InferReq *r) {
    for (int i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].content);
        for (int j = 0; j < r->msgs[i].n_tool_calls; j++) {
            free(r->msgs[i].tool_calls[j].name);
            free(r->msgs[i].tool_calls[j].arguments);
        }
        free(r->msgs[i].tool_calls);
    }
    free(r->msgs);
    for (int i = 0; i < r->n_tools; i++) free(r->tools_raw[i]);
    free(r->tools_raw);
    free(r->prompt);
}

static char *dup_slice(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static void parse_tools_array(const char *p, const char *end, InferReq *req) {
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return;
    p++;
    int cap = 8;
    req->tools_raw = (char **)calloc((size_t)cap, sizeof(char *));
    req->n_tools = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == ']') break;
        if (*p == ',') { p++; continue; }
        const char *item_start = p;
        const char *item_end = skip_json_value(p, end);
        if (item_end > item_start && *item_start == '{') {
            if (req->n_tools >= cap) {
                cap *= 2;
                req->tools_raw = (char **)realloc(req->tools_raw, (size_t)cap * sizeof(char *));
            }
            req->tools_raw[req->n_tools++] = dup_slice(item_start, (size_t)(item_end - item_start));
        }
        p = item_end;
    }
}

static void parse_fn_object(const char *p, const char *end, ToolCallSpec *tc) {
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        StrBuf key; sb_init(&key, 32);
        const char *q = parse_json_string(p, end, &key);
        if (!q) { sb_free(&key); break; }
        p = skip_ws(q, end);
        if (p < end && *p == ':') p++;
        p = skip_ws(p, end);
        if (strcmp(key.data, "name") == 0 && p < end && *p == '"') {
            StrBuf val; sb_init(&val, 64);
            q = parse_json_string(p, end, &val);
            if (q) { free(tc->name); tc->name = val.data; p = q; }
            else sb_free(&val);
        } else if (strcmp(key.data, "arguments") == 0) {
            if (p < end && *p == '"') {
                StrBuf val; sb_init(&val, 128);
                q = parse_json_string(p, end, &val);
                if (q) { free(tc->arguments); tc->arguments = val.data; p = q; }
                else sb_free(&val);
            } else {
                const char *ve = skip_json_value(p, end);
                free(tc->arguments);
                tc->arguments = dup_slice(p, (size_t)(ve - p));
                p = ve;
            }
        } else {
            p = skip_json_value(p, end);
        }
        sb_free(&key);
    }
}

static void parse_tool_calls_array(const char *p, const char *end, ChatMsg *m) {
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return;
    p++;
    int cap = 4;
    m->tool_calls = (ToolCallSpec *)calloc((size_t)cap, sizeof(ToolCallSpec));
    m->n_tool_calls = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { p = skip_json_value(p, end); continue; }
        const char *obj_end = skip_json_value(p, end);
        ToolCallSpec tc;
        memset(&tc, 0, sizeof(tc));
        /* Support both {"function":{"name":...,"arguments":...}} and flat {"name":...,"arguments":...} */
        const char *q = p + 1;
        while (q < obj_end) {
            q = skip_ws(q, obj_end);
            if (q >= obj_end || *q == '}') break;
            if (*q == ',') { q++; continue; }
            StrBuf key; sb_init(&key, 32);
            const char *r = parse_json_string(q, obj_end, &key);
            if (!r) { sb_free(&key); break; }
            q = skip_ws(r, obj_end);
            if (q < obj_end && *q == ':') q++;
            q = skip_ws(q, obj_end);
            if (strcmp(key.data, "function") == 0 && q < obj_end && *q == '{') {
                const char *fe = skip_json_value(q, obj_end);
                parse_fn_object(q, fe, &tc);
                q = fe;
            } else if (strcmp(key.data, "name") == 0 && q < obj_end && *q == '"') {
                StrBuf val; sb_init(&val, 64);
                r = parse_json_string(q, obj_end, &val);
                if (r) { free(tc.name); tc.name = val.data; q = r; }
                else sb_free(&val);
            } else if (strcmp(key.data, "arguments") == 0) {
                if (q < obj_end && *q == '"') {
                    StrBuf val; sb_init(&val, 128);
                    r = parse_json_string(q, obj_end, &val);
                    if (r) { free(tc.arguments); tc.arguments = val.data; q = r; }
                    else sb_free(&val);
                } else {
                    const char *ve = skip_json_value(q, obj_end);
                    free(tc.arguments);
                    tc.arguments = dup_slice(q, (size_t)(ve - q));
                    q = ve;
                }
            } else {
                q = skip_json_value(q, obj_end);
            }
            sb_free(&key);
        }
        if (tc.name) {
            if (!tc.arguments) tc.arguments = dup_slice("{}", 2);
            if (m->n_tool_calls >= cap) {
                cap *= 2;
                m->tool_calls = (ToolCallSpec *)realloc(m->tool_calls, (size_t)cap * sizeof(ToolCallSpec));
            }
            m->tool_calls[m->n_tool_calls++] = tc;
        } else {
            free(tc.arguments);
        }
        p = obj_end;
    }
}

static void parse_messages_array(const char *p, const char *end, InferReq *req) {
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return;
    p++;
    int cap = 8;
    req->msgs = (ChatMsg *)calloc((size_t)cap, sizeof(ChatMsg));
    req->n_msgs = 0;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { p = skip_json_value(p, end); continue; }
        p++;

        ChatMsg m;
        memset(&m, 0, sizeof(m));
        strcpy(m.role, "user");
        StrBuf content;
        sb_init(&content, 128);

        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end || *p == '}') { if (p < end) p++; break; }
            if (*p == ',') { p++; continue; }
            StrBuf key;
            sb_init(&key, 32);
            const char *q = parse_json_string(p, end, &key);
            if (!q) { sb_free(&key); break; }
            p = skip_ws(q, end);
            if (p < end && *p == ':') p++;
            p = skip_ws(p, end);

            if (strcmp(key.data, "role") == 0 && p < end && *p == '"') {
                StrBuf val; sb_init(&val, 16);
                q = parse_json_string(p, end, &val);
                if (q) {
                    strncpy(m.role, val.data, sizeof(m.role) - 1);
                    p = q;
                }
                sb_free(&val);
            } else if (strcmp(key.data, "content") == 0 && p < end && *p == '"') {
                content.len = 0; content.data[0] = '\0';
                q = parse_json_string(p, end, &content);
                if (q) p = q;
            } else if (strcmp(key.data, "tool_calls") == 0 && p < end && *p == '[') {
                const char *ae = skip_json_value(p, end);
                parse_tool_calls_array(p, ae, &m);
                p = ae;
            } else {
                p = skip_json_value(p, end);
            }
            sb_free(&key);
        }

        m.content = content.data;
        if (req->n_msgs >= cap) {
            cap *= 2;
            req->msgs = (ChatMsg *)realloc(req->msgs, (size_t)cap * sizeof(ChatMsg));
        }
        req->msgs[req->n_msgs++] = m;
    }
}

static void parse_infer_json(const char *body, size_t len, InferReq *req) {
    memset(req, 0, sizeof(*req));
    req->max_tokens  = 256;
    req->temperature = 0.0f;
    req->top_p       = 0.95f;
    req->stream      = 0;
    req->think       = 0;
    req->seed        = (uint64_t)GetTickCount64() | 1ULL;

    const char *p = body, *end = body + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        StrBuf key; sb_init(&key, 32);
        const char *q = parse_json_string(p, end, &key);
        if (!q) { sb_free(&key); break; }
        p = skip_ws(q, end);
        if (p < end && *p == ':') p++;
        p = skip_ws(p, end);

        if (strcmp(key.data, "messages") == 0) {
            const char *arr_end = skip_json_value(p, end);
            parse_messages_array(p, arr_end, req);
            p = arr_end;
        } else if (strcmp(key.data, "tools") == 0 && p < end && *p == '[') {
            const char *arr_end = skip_json_value(p, end);
            parse_tools_array(p, arr_end, req);
            p = arr_end;
        } else if (strcmp(key.data, "prompt") == 0 && p < end && *p == '"') {
            StrBuf val; sb_init(&val, 128);
            q = parse_json_string(p, end, &val);
            if (q) {
                free(req->prompt);
                req->prompt = val.data;
                p = q;
            } else {
                sb_free(&val);
            }
        } else if (strcmp(key.data, "max_tokens") == 0 || strcmp(key.data, "max_completion_tokens") == 0) {
            req->max_tokens = atoi(p);
            if (req->max_tokens < 1) req->max_tokens = 1;
            if (req->max_tokens > 4096) req->max_tokens = 4096;
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "temperature") == 0) {
            req->temperature = (float)atof(p);
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "top_p") == 0) {
            req->top_p = (float)atof(p);
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "top_k") == 0) {
            long long k = atoll(p);
            req->top_k = (k > 0) ? (uint64_t)k : 0;
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "stream") == 0) {
            req->stream = (p < end && *p == 't') ? 1 : 0;
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "think") == 0) {
            req->think = (p < end && (*p == 't' || *p == '1')) ? 1 : 0;
            p = skip_json_value(p, end);
        } else if (strcmp(key.data, "seed") == 0) {
            req->seed = (uint64_t)_strtoui64(p, NULL, 10);
            if (req->seed == 0) req->seed = 1;
            p = skip_json_value(p, end);
        } else {
            p = skip_json_value(p, end);
        }
        sb_free(&key);
    }
}

/* ============================================================================
 * Socket I/O helpers
 * ============================================================================ */
static int send_all(SOCKET s, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, buf + sent, (int)(len - sent), 0);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void send_http_response(SOCKET s, int code, const char *status,
                               const char *ctype, const char *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %llu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        code, status, ctype, (unsigned long long)body_len);
    send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) send_all(s, body, body_len);
}

static void send_sse_headers(SOCKET s) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(s, hdr, strlen(hdr));
}

/* ============================================================================
 * Qwen3 Official ChatML + Tool-Calling tokenization & inference runner
 * ============================================================================ */
/* Tokenizer state below is only touched under g_infer_lock (the BARE_METAL
   tokenizer also uses one static work buffer). */
static int       g_tok_overflow = 0;     /* the prompt did not fit the token buffer */
static uint32_t *g_tok_scratch = NULL;
static uint64_t  g_tok_scratch_cap = 0;

/* Encode text into out[0..room). Returns the token count, or TOK_TOO_LONG.
   With g_use_pretok the text is first cut into the pieces of the Qwen regex
   pre-tokenizer (pretok.asm) and each piece is encoded by itself, like the
   reference tokenizer (Phase 1 --pretok). The BARE_METAL tok_encode_bpe needs
   max_toks >= bytes (its scan path drops the bytes past max_toks), so a piece
   that may not fit in out is encoded into a scratch buffer first. */
static int64_t encode_text(const uint8_t *s, size_t len, uint32_t *out, uint64_t room) {
    uint64_t n = 0;
    while (len > 0) {
        uint64_t plen = g_use_pretok ? asm_pretok_next(s, (uint64_t)len) : (uint64_t)len;
        if (plen == 0 || plen > len) plen = len;
        uint32_t *dst = out + n;
        if (room - n < plen) {
            if (g_tok_scratch_cap < plen) {
                uint32_t *ns = (uint32_t *)realloc(g_tok_scratch, (size_t)plen * sizeof(uint32_t));
                if (!ns) return TOK_TOO_LONG;
                g_tok_scratch = ns;
                g_tok_scratch_cap = plen;
            }
            dst = g_tok_scratch;
        }
        int64_t k = asm_tok_encode_bpe(s, plen, dst, plen);
        if (k < 0 || (uint64_t)k > room - n) return TOK_TOO_LONG;
        if (dst != out + n) memcpy(out + n, dst, (size_t)k * sizeof(uint32_t));
        n += (uint64_t)k;
        s += plen;
        len -= (size_t)plen;
    }
    return (int64_t)n;
}

static uint64_t append_bpe(const char *s, size_t len, uint32_t *out, uint64_t n, uint64_t max_toks) {
    if (!s || len == 0) return n;
    if (n + 16 >= max_toks) { g_tok_overflow = 1; return n; }
    int64_t k = encode_text((const uint8_t *)s, len, out + n, max_toks - n - 16);
    if (k < 0) { g_tok_overflow = 1; return n; }
    return n + (uint64_t)k;
}

static uint64_t append_bpe_cstr(const char *s, uint32_t *out, uint64_t n, uint64_t max_toks) {
    return append_bpe(s, s ? strlen(s) : 0, out, n, max_toks);
}

#ifdef QWEN35
/* ============================================================================
 * Qwen3.5 chat template (models/.../chat_template.jinja) and added tokens
 *
 * The prompt is rendered to text exactly like the Hugging Face template, then
 * tokenized the way the HF tokenizer does it: the added tokens (<|im_start|>,
 * <think>, <tool_call>, ...: the ids from the end-of-text token up to the
 * argmax limit whose piece is "<...>") are matched first, the text between
 * them goes through the regex pre-tokenizer + BPE.
 * ============================================================================ */
#define MAX_SPECIALS 64
static uint32_t       g_sp_id[MAX_SPECIALS];
static const uint8_t *g_sp_str[MAX_SPECIALS];
static uint32_t       g_sp_len[MAX_SPECIALS];
static int            g_n_sp = 0;

static void resolve_specials(void) {
    uint64_t lo = g_info.eos_1;
    if (g_info.eos_2 < lo) lo = g_info.eos_2;
    if (g_info.tok_im_start < lo) lo = g_info.tok_im_start;
    g_n_sp = 0;
    for (uint64_t id = lo; id < g_info.sample_n && g_n_sp < MAX_SPECIALS; id++) {
        const uint8_t *p = NULL;
        uint64_t n = 0;
        if (!asm_tok_get_piece((uint32_t)id, &p, &n) || n < 3 || n > 64) continue;
        if (p[0] != '<' || p[n - 1] != '>') continue;
        g_sp_id[g_n_sp] = (uint32_t)id;
        g_sp_str[g_n_sp] = p;
        g_sp_len[g_n_sp] = (uint32_t)n;
        g_n_sp++;
    }
}

/* encode_text with the added tokens matched first (longest match). */
static int64_t encode_text_sp(const uint8_t *s, size_t len, uint32_t *out, uint64_t room) {
    uint64_t n = 0;
    size_t seg = 0, i = 0;
    while (i < len) {
        int hit = -1;
        if (s[i] == '<') {
            uint32_t best = 0;
            for (int k = 0; k < g_n_sp; k++) {
                if (g_sp_len[k] > best && g_sp_len[k] <= len - i &&
                    memcmp(s + i, g_sp_str[k], g_sp_len[k]) == 0) {
                    hit = k;
                    best = g_sp_len[k];
                }
            }
        }
        if (hit < 0) { i++; continue; }
        if (i > seg) {
            int64_t k = encode_text(s + seg, i - seg, out + n, room - n);
            if (k < 0) return TOK_TOO_LONG;
            n += (uint64_t)k;
        }
        if (n >= room) return TOK_TOO_LONG;
        out[n++] = g_sp_id[hit];
        i += g_sp_len[hit];
        seg = i;
    }
    if (len > seg) {
        int64_t k = encode_text(s + seg, len - seg, out + n, room - n);
        if (k < 0) return TOK_TOO_LONG;
        n += (uint64_t)k;
    }
    return (int64_t)n;
}

static int is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == '\v'; }

/* jinja |trim (Python str.strip(), ASCII whitespace) */
static void sb_append_trimmed(StrBuf *sb, const char *s, size_t n) {
    while (n > 0 && is_ws(*s)) { s++; n--; }
    while (n > 0 && is_ws(s[n - 1])) n--;
    sb_append_mem(sb, s, n);
}

static int trimmed_empty(const char *s) {
    if (!s) return 1;
    while (*s) { if (!is_ws(*s)) return 0; s++; }
    return 1;
}

/* strstr bounded to [s, s+n) */
static const char *memstr(const char *s, size_t n, const char *needle) {
    size_t m = strlen(needle);
    if (m == 0 || m > n) return NULL;
    for (size_t i = 0; i + m <= n; i++)
        if (s[i] == needle[0] && memcmp(s + i, needle, m) == 0) return s + i;
    return NULL;
}

/* Tool-call arguments (a JSON object) as <parameter=k>\nv\n</parameter>\n lines.
   Strings go in unescaped, other values as their JSON text; true/false/null
   become True/False/None like jinja's |string on the Python values. */
static void render_args_q35(StrBuf *sb, const char *args) {
    if (!args) return;
    const char *p = args, *end = args + strlen(args);
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        StrBuf key; sb_init(&key, 32);
        const char *q = parse_json_string(p, end, &key);
        if (!q) { sb_free(&key); break; }
        p = skip_ws(q, end);
        if (p < end && *p == ':') p++;
        p = skip_ws(p, end);
        const char *ve = skip_json_value(p, end);
        sb_append(sb, "<parameter=");
        sb_append_mem(sb, key.data, key.len);
        sb_append(sb, ">\n");
        if (p < end && *p == '"') {
            StrBuf v; sb_init(&v, 64);
            if (parse_json_string(p, end, &v)) sb_append_mem(sb, v.data, v.len);
            sb_free(&v);
        } else if (ve - p == 4 && memcmp(p, "true", 4) == 0) {
            sb_append(sb, "True");
        } else if (ve - p == 5 && memcmp(p, "false", 5) == 0) {
            sb_append(sb, "False");
        } else if (ve - p == 4 && memcmp(p, "null", 4) == 0) {
            sb_append(sb, "None");
        } else {
            sb_append_mem(sb, p, (size_t)(ve - p));
        }
        sb_append(sb, "\n</parameter>\n");
        sb_free(&key);
        p = ve;
    }
}

static int is_tool_resp_wrapped(const char *c) {
    StrBuf t; sb_init(&t, 64);
    sb_append_trimmed(&t, c ? c : "", c ? strlen(c) : 0);
    int r = t.len >= 31 && strncmp(t.data, "<tool_response>", 15) == 0 &&
            strcmp(t.data + t.len - 16, "</tool_response>") == 0;
    sb_free(&t);
    return r;
}

static void render_chat_q35(const InferReq *req, StrBuf *sb) {
    int has_first_sys = (req->n_msgs > 0 && strcmp(req->msgs[0].role, "system") == 0);
    if (req->n_tools > 0) {
        sb_append(sb, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (int t = 0; t < req->n_tools; t++) {
            sb_append(sb, "\n");
            sb_append(sb, req->tools_raw[t]);
        }
        sb_append(sb, "\n</tools>");
        sb_append(sb,
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
            "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
            "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
            "</IMPORTANT>");
        if (has_first_sys && !trimmed_empty(req->msgs[0].content)) {
            sb_append(sb, "\n\n");
            sb_append_trimmed(sb, req->msgs[0].content, strlen(req->msgs[0].content));
        }
        sb_append(sb, "<|im_end|>\n");
    } else if (has_first_sys) {
        sb_append(sb, "<|im_start|>system\n");
        sb_append_trimmed(sb, req->msgs[0].content, strlen(req->msgs[0].content));
        sb_append(sb, "<|im_end|>\n");
    }

    /* last real user query (not a <tool_response> wrapper) */
    int last_query = req->n_msgs - 1;
    for (int i = req->n_msgs - 1; i >= 0; i--) {
        if (strcmp(req->msgs[i].role, "user") == 0 && !is_tool_resp_wrapped(req->msgs[i].content)) {
            last_query = i;
            break;
        }
    }

    for (int i = 0; i < req->n_msgs; i++) {
        const ChatMsg *m = &req->msgs[i];
        const char *c = m->content ? m->content : "";
        if (strcmp(m->role, "system") == 0) {
            if (i == 0) continue;
            sb_append(sb, "<|im_start|>system\n");   /* the template refuses this; be lenient */
            sb_append_trimmed(sb, c, strlen(c));
            sb_append(sb, "<|im_end|>\n");
        } else if (strcmp(m->role, "assistant") == 0) {
            StrBuf ct; sb_init(&ct, strlen(c) + 16);
            sb_append_trimmed(&ct, c, strlen(c));
            const char *body = ct.data;
            size_t body_len = ct.len;
            const char *rs = "";
            size_t rs_len = 0;
            const char *te = memstr(ct.data, ct.len, "</think>");
            if (te) {
                /* reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') */
                const char *r0 = ct.data, *r1 = te;
                while (r1 > r0 && r1[-1] == '\n') r1--;
                for (const char *t = memstr(r0, (size_t)(r1 - r0), "<think>"); t;
                     t = memstr(r0, (size_t)(r1 - r0), "<think>"))
                    r0 = t + 7;
                while (r0 < r1 && *r0 == '\n') r0++;
                while (r0 < r1 && is_ws(*r0)) r0++;          /* reasoning|trim */
                while (r1 > r0 && is_ws(r1[-1])) r1--;
                rs = r0;
                rs_len = (size_t)(r1 - r0);
                /* content = content.split('</think>')[-1].lstrip('\n') */
                const char *last = te;
                for (const char *t = memstr(te + 8, ct.len - (size_t)(te + 8 - ct.data), "</think>"); t;
                     t = memstr(t + 8, ct.len - (size_t)(t + 8 - ct.data), "</think>"))
                    last = t;
                body = last + 8;
                while (*body == '\n') body++;
                body_len = ct.len - (size_t)(body - ct.data);
            }
            if (i > last_query) {
                sb_append(sb, "<|im_start|>assistant\n<think>\n");
                sb_append_mem(sb, rs, rs_len);
                sb_append(sb, "\n</think>\n\n");
            } else {
                sb_append(sb, "<|im_start|>assistant\n");
            }
            sb_append_mem(sb, body, body_len);
            for (int tc = 0; tc < m->n_tool_calls; tc++) {
                if (tc == 0) {
                    StrBuf bt; sb_init(&bt, body_len + 1);
                    sb_append_trimmed(&bt, body, body_len);
                    sb_append(sb, bt.len ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                    sb_free(&bt);
                } else {
                    sb_append(sb, "\n<tool_call>\n<function=");
                }
                sb_append(sb, m->tool_calls[tc].name ? m->tool_calls[tc].name : "");
                sb_append(sb, ">\n");
                render_args_q35(sb, m->tool_calls[tc].arguments);
                sb_append(sb, "</function>\n</tool_call>");
            }
            sb_append(sb, "<|im_end|>\n");
            sb_free(&ct);
        } else if (strcmp(m->role, "tool") == 0) {
            if (i > 0 && strcmp(req->msgs[i - 1].role, "tool") != 0) sb_append(sb, "<|im_start|>user");
            sb_append(sb, "\n<tool_response>\n");
            sb_append_trimmed(sb, c, strlen(c));
            sb_append(sb, "\n</tool_response>");
            if (i + 1 == req->n_msgs || strcmp(req->msgs[i + 1].role, "tool") != 0) sb_append(sb, "<|im_end|>\n");
        } else {
            sb_append(sb, "<|im_start|>");
            sb_append(sb, m->role[0] ? m->role : "user");
            sb_append(sb, "\n");
            sb_append_trimmed(sb, c, strlen(c));
            sb_append(sb, "<|im_end|>\n");
        }
    }
    sb_append(sb, req->think ? "<|im_start|>assistant\n<think>\n"
                             : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

/* Sets g_tok_overflow when the prompt does not fit in max_toks tokens. */
static uint64_t build_prompt_tokens(const InferReq *req, int is_chat, uint32_t *out, uint64_t max_toks) {
    g_tok_overflow = 0;
    StrBuf text;
    sb_init(&text, 1024);
    if (is_chat) render_chat_q35(req, &text);
    else sb_append(&text, req->prompt ? req->prompt : "");
    int64_t k = encode_text_sp((const uint8_t *)text.data, text.len, out, max_toks);
    sb_free(&text);
    if (k < 0) { g_tok_overflow = 1; return 0; }
    return (uint64_t)k;
}

/* "type" of parameter pname of tool fname in the request's tools (JSON text), or NULL. */
static const char *json_member(const char *p, const char *end, const char *key) {
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return NULL;
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        StrBuf k; sb_init(&k, 32);
        const char *q = parse_json_string(p, end, &k);
        if (!q) { sb_free(&k); return NULL; }
        p = skip_ws(q, end);
        if (p < end && *p == ':') p++;
        p = skip_ws(p, end);
        int hit = strcmp(k.data, key) == 0;
        sb_free(&k);
        if (hit) return p;
        p = skip_json_value(p, end);
    }
    return NULL;
}

static int param_is_string(const InferReq *req, const char *fname, const char *pname) {
    for (int t = 0; t < req->n_tools; t++) {
        const char *s = req->tools_raw[t], *end = s + strlen(s);
        const char *fn = json_member(s, end, "function");
        if (!fn) fn = s;
        const char *nm = json_member(fn, end, "name");
        if (!nm || *nm != '"') continue;
        StrBuf v; sb_init(&v, 32);
        parse_json_string(nm, end, &v);
        int same = strcmp(v.data, fname) == 0;
        sb_free(&v);
        if (!same) continue;
        const char *pr = json_member(fn, end, "parameters");
        const char *props = pr ? json_member(pr, end, "properties") : NULL;
        const char *pp = props ? json_member(props, end, pname) : NULL;
        const char *ty = pp ? json_member(pp, end, "type") : NULL;
        if (!ty || *ty != '"') return -1;
        StrBuf tv; sb_init(&tv, 16);
        parse_json_string(ty, end, &tv);
        int r = strcmp(tv.data, "string") == 0;
        sb_free(&tv);
        return r;
    }
    return -1;
}

/* A whole JSON value (number, true/false/null, object, array, string)? */
static int is_json_value(const char *s, size_t n) {
    const char *end = s + n;
    s = skip_ws(s, end);
    if (s >= end) return 0;
    const char *e = skip_json_value(s, end);
    if (skip_ws(e, end) != end || e <= s) return 0;
    size_t L = (size_t)(e - s);
    switch (*s) {
    case 't': return L == 4 && memcmp(s, "true", 4) == 0;
    case 'f': return L == 5 && memcmp(s, "false", 5) == 0;
    case 'n': return L == 4 && memcmp(s, "null", 4) == 0;
    case '"': return L >= 2 && e[-1] == '"';
    case '{': return e[-1] == '}';
    case '[': return e[-1] == ']';
    default:
        if (*s == '-' || (*s >= '0' && *s <= '9')) {
            char buf[64];
            char *x = NULL;
            if (L >= sizeof(buf)) return 0;
            memcpy(buf, s, L);
            buf[L] = '\0';
            strtod(buf, &x);
            return x && *x == '\0';
        }
        return 0;
    }
}

/* <function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function> -> name + JSON arguments */
static void parse_xml_call_q35(const InferReq *req, const char *p, const char *end, ToolCallSpec *tc) {
    const char *f = memstr(p, (size_t)(end - p), "<function=");
    if (!f) return;
    f += 10;
    const char *fe = memchr(f, '>', (size_t)(end - f));
    if (!fe) return;
    const char *ns = f, *ne = fe;
    while (ns < ne && is_ws(*ns)) ns++;
    while (ne > ns && is_ws(ne[-1])) ne--;
    tc->name = dup_slice(ns, (size_t)(ne - ns));
    const char *fclose = memstr(fe, (size_t)(end - fe), "</function>");
    const char *body_end = fclose ? fclose : end;
    StrBuf args; sb_init(&args, 128);
    sb_append(&args, "{");
    int first = 1;
    const char *q = fe + 1;
    for (;;) {
        const char *ps = memstr(q, (size_t)(body_end - q), "<parameter=");
        if (!ps) break;
        ps += 11;
        const char *pe = memchr(ps, '>', (size_t)(body_end - ps));
        if (!pe) break;
        const char *vs = pe + 1;
        const char *vclose = memstr(vs, (size_t)(body_end - vs), "</parameter>");
        const char *ve = vclose ? vclose : body_end;
        const char *next_p = memstr(vs, (size_t)(ve - vs), "<parameter=");   /* missing close tag */
        if (next_p) ve = next_p;
        if (vs < ve && *vs == '\n') vs++;
        if (ve > vs && ve[-1] == '\n') ve--;
        StrBuf pname; sb_init(&pname, 32);
        sb_append_trimmed(&pname, ps, (size_t)(pe - ps));
        if (!first) sb_append(&args, ", ");
        first = 0;
        sb_append(&args, "\"");
        sb_append_json_escaped(&args, (const uint8_t *)pname.data, pname.len);
        sb_append(&args, "\": ");
        int str = param_is_string(req, tc->name, pname.data);
        size_t vl = (size_t)(ve - vs);
        if (str != 1 && is_json_value(vs, vl)) {
            sb_append_mem(&args, vs, vl);
        } else if (str != 1 && vl == 4 && memcmp(vs, "True", 4) == 0) {
            sb_append(&args, "true");                 /* the template renders Python's str() */
        } else if (str != 1 && vl == 5 && memcmp(vs, "False", 5) == 0) {
            sb_append(&args, "false");
        } else if (str != 1 && vl == 4 && memcmp(vs, "None", 4) == 0) {
            sb_append(&args, "null");
        } else {
            sb_append(&args, "\"");
            sb_append_json_escaped(&args, (const uint8_t *)vs, (size_t)(ve - vs));
            sb_append(&args, "\"");
        }
        sb_free(&pname);
        q = vclose ? vclose + 12 : ve;
    }
    sb_append(&args, "}");
    tc->arguments = args.data;
}
#else
/* Sets g_tok_overflow when the prompt does not fit in max_toks tokens. */
static uint64_t build_prompt_tokens(const InferReq *req, int is_chat, uint32_t *out, uint64_t max_toks) {
    uint64_t n = 0;
    g_tok_overflow = 0;
    if (!is_chat) {
        const char *p = req->prompt ? req->prompt : "";
        int64_t k = encode_text((const uint8_t *)p, strlen(p), out, max_toks);
        if (k < 0) { g_tok_overflow = 1; return 0; }
        return (uint64_t)k;
    }

    int start_idx = 0;
    int has_first_sys = (req->n_msgs > 0 && strcmp(req->msgs[0].role, "system") == 0);

    /* Official Qwen3 system header + <tools> block (exact special token IDs) */
    if (req->n_tools > 0) {
        if (n + 16 < max_toks) {
            out[n++] = TOK_IM_START;
            out[n++] = TOK_SYSTEM;
            out[n++] = TOK_NL;
        }
        if (has_first_sys) {
            n = append_bpe_cstr(req->msgs[0].content, out, n, max_toks);
            n = append_bpe_cstr("\n\n", out, n, max_toks);
            start_idx = 1;
        }
        n = append_bpe_cstr(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
            out, n, max_toks);
        for (int t = 0; t < req->n_tools; t++) {
            n = append_bpe_cstr("\n", out, n, max_toks);
            n = append_bpe_cstr(req->tools_raw[t], out, n, max_toks);
        }
        n = append_bpe_cstr(
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n",
            out, n, max_toks);
        if (n + 16 < max_toks) out[n++] = TOK_TOOL_CALL_START;
        n = append_bpe_cstr("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n", out, n, max_toks);
        if (n + 16 < max_toks) {
            out[n++] = TOK_TOOL_CALL_END;
            out[n++] = TOK_IM_END;
            out[n++] = TOK_NL;
        }
    } else if (has_first_sys) {
        if (n + 16 < max_toks) {
            out[n++] = TOK_IM_START;
            out[n++] = TOK_SYSTEM;
            out[n++] = TOK_NL;
        }
        n = append_bpe_cstr(req->msgs[0].content, out, n, max_toks);
        if (n + 16 < max_toks) {
            out[n++] = TOK_IM_END;
            out[n++] = TOK_NL;
        }
        start_idx = 1;
    }

    for (int i = start_idx; i < req->n_msgs; i++) {
        if (n + 16 >= max_toks) { g_tok_overflow = 1; break; }
        const ChatMsg *m = &req->msgs[i];

        if (strcmp(m->role, "tool") == 0) {
            int prev_is_tool = (i > start_idx && strcmp(req->msgs[i - 1].role, "tool") == 0);
            int next_is_tool = (i + 1 < req->n_msgs && strcmp(req->msgs[i + 1].role, "tool") == 0);
            if (!prev_is_tool) {
                out[n++] = TOK_IM_START;
                out[n++] = TOK_USER;
            }
            if (n + 16 < max_toks) {
                out[n++] = TOK_NL;
                out[n++] = TOK_TOOL_RESP_START;
                out[n++] = TOK_NL;
            }
            n = append_bpe_cstr(m->content, out, n, max_toks);
            if (n + 16 < max_toks) {
                out[n++] = TOK_NL;
                out[n++] = TOK_TOOL_RESP_END;
            }
            if (!next_is_tool && n + 16 < max_toks) {
                out[n++] = TOK_IM_END;
                out[n++] = TOK_NL;
            }
            continue;
        }

        uint32_t role_tok = TOK_USER;
        if (strcmp(m->role, "system") == 0) role_tok = TOK_SYSTEM;
        else if (strcmp(m->role, "assistant") == 0) role_tok = TOK_ASSISTANT;

        out[n++] = TOK_IM_START;
        out[n++] = role_tok;
        out[n++] = TOK_NL;

        const char *c = m->content ? m->content : "";
        size_t clen = strlen(c);
        if (clen > 0) n = append_bpe(c, clen, out, n, max_toks);

        if (role_tok == TOK_ASSISTANT && m->n_tool_calls > 0) {
            for (int tc = 0; tc < m->n_tool_calls; tc++) {
                if ((tc == 0 && clen > 0) || tc > 0) {
                    if (n + 16 < max_toks) out[n++] = TOK_NL;
                }
                if (n + 16 < max_toks) out[n++] = TOK_TOOL_CALL_START;
                StrBuf call_json;
                sb_init(&call_json, 128);
                sb_append(&call_json, "\n{\"name\": \"");
                sb_append_json_escaped(&call_json, (const uint8_t *)m->tool_calls[tc].name,
                                       strlen(m->tool_calls[tc].name));
                sb_append(&call_json, "\", \"arguments\": ");
                sb_append(&call_json, m->tool_calls[tc].arguments ? m->tool_calls[tc].arguments : "{}");
                sb_append(&call_json, "}\n");
                n = append_bpe(call_json.data, call_json.len, out, n, max_toks);
                sb_free(&call_json);
                if (n + 16 < max_toks) out[n++] = TOK_TOOL_CALL_END;
            }
        }

        if (n + 16 < max_toks) {
            out[n++] = TOK_IM_END;
            out[n++] = TOK_NL;
        }
    }

    /* A guarded special token above was skipped only if n reached max_toks - 16 */
    if (n + 16 >= max_toks) g_tok_overflow = 1;
    if (n + 10 < max_toks) {
        out[n++] = TOK_IM_START;
        out[n++] = TOK_ASSISTANT;
        out[n++] = TOK_NL;
        if (!req->think) {
            out[n++] = TOK_THINK_START;
            out[n++] = TOK_NL2;
            out[n++] = TOK_THINK_END;
            out[n++] = TOK_NL2;
        }
    }
    return n;
}

#endif /* QWEN35 */

static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static void handle_inference(SOCKET sock, const InferReq *req, int is_chat) {
    if (!g_model_loaded) {
        const char *err = "{\"error\":{\"message\":\"No model loaded. Run with -m <model.asmbin> or pack into single exe.\",\"type\":\"not_implemented\"}}";
        send_http_response(sock, 501, "Not Implemented", "application/json", err, strlen(err));
        return;
    }

    EnterCriticalSection(&g_infer_lock);

    uint64_t max_seq = g_info.max_seq;
    if (max_seq > MAX_CTX_LIMIT) max_seq = MAX_CTX_LIMIT;

    static uint32_t prompt_toks[MAX_CTX_LIMIT];
    uint64_t n_prompt = build_prompt_tokens(req, is_chat, prompt_toks, MAX_CTX_LIMIT);
    if (g_tok_overflow || n_prompt + 1 > max_seq) {
        char err[320];
        int en = snprintf(err, sizeof(err),
            "{\"error\":{\"message\":\"Prompt is too long for the context window (%llu tokens, ctx=%llu). "
            "Shorten the messages or start the server with a larger -c.\","
            "\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            (unsigned long long)n_prompt, (unsigned long long)max_seq);
        send_http_response(sock, 400, "Bad Request", "application/json", err, (size_t)en);
        LeaveCriticalSection(&g_infer_lock);
        return;
    }
    if (n_prompt == 0) {
        prompt_toks[0] = (uint32_t)g_info.tok_nl;
        n_prompt = 1;
    }

    int max_gen = req->max_tokens;
    if (n_prompt + (uint64_t)max_gen > max_seq) {
        max_gen = (int)(max_seq - n_prompt);
        if (max_gen < 1) max_gen = 1;
    }

    /* Paged KV cache (bare-metal engine): back every position this request
       writes (prompt + generated tokens) before the first forward pass. */
    if (asm_kv_reserve(n_prompt + (uint64_t)max_gen) != 0) {
        const char *err = "{\"error\":{\"message\":\"Out of memory for the KV cache\",\"type\":\"server_error\"}}";
        send_http_response(sock, 503, "Service Unavailable", "application/json", err, strlen(err));
        LeaveCriticalSection(&g_infer_lock);
        return;
    }

    /* Prefix KV-cache reuse: find common prefix with previous sequence */
    uint64_t reuse = 0;
    uint64_t min_len = (n_prompt - 1 < g_kv_len) ? (n_prompt - 1) : g_kv_len;
    while (reuse < min_len && g_kv_tokens[reuse] == prompt_toks[reuse]) {
        reuse++;
    }
#ifdef QWEN35
    /* The Gated DeltaNet state (S + conv history) is one running summary of
       every token fed so far; it cannot be rewound to a shorter prefix. Resume
       only when the whole previous sequence is a prefix of this prompt, else
       start over at pos 0 (transformer_forward clears the state there). */
    if (reuse != g_kv_len) reuse = 0;
#endif
    if (g_log_ids) {
        printf("[ids] prompt(%llu):", (unsigned long long)n_prompt);
        for (uint64_t i = 0; i < n_prompt; i++) printf("%s%u", i ? "," : "", prompt_toks[i]);
        printf("\n");
    }

    /* Batched prefill of the new suffix (transformer_prefill: chunks of
       g_prefill_batch tokens, bit-identical to the per-token path) */
    double t0 = now_ms();
    asm_transformer_prefill(prompt_toks + reuse, n_prompt - reuse, reuse);
    memcpy(g_kv_tokens + reuse, prompt_toks + reuse, (size_t)(n_prompt - reuse) * sizeof(uint32_t));
    g_kv_len = n_prompt;
    double t_prefill = now_ms() - t0;

    uint64_t rng = req->seed ? req->seed : 42ULL;
    uint64_t pos = n_prompt;

    if (req->stream) send_sse_headers(sock);

    StrBuf full_out;
    sb_init(&full_out, 512);
    StrBuf chunk;
    sb_init(&chunk, 256);

    double t_dec0 = now_ms();
    int n_gen = 0;
    const char *finish_reason = "length";
    uint8_t utf8_pend[8];
    size_t  utf8_plen = 0;

    for (int step = 0; step < max_gen; step++) {
        uint64_t next_tok;
        if (req->temperature <= 0.0f) {
            next_tok = asm_argmax_f32(g_info.logits, g_info.sample_n);
        } else {
            next_tok = asm_sample_top_p(g_info.logits, g_info.probs, g_info.sample_n,
                                        req->temperature, req->top_p, &rng, req->top_k);
        }
        if (g_log_ids) {
            if (step == 0) printf("[ids] gen:");
            printf("%s%llu", step ? "," : "", (unsigned long long)next_tok);
        }

        if (next_tok == g_info.eos_1 || next_tok == g_info.eos_2) {
            finish_reason = "stop";
            break;
        }

        const uint8_t *piece = NULL;
        uint64_t plen = 0;
        asm_tok_get_piece((uint32_t)next_tok, &piece, &plen);
        n_gen++;

        if (piece && plen > 0) {
            if (req->stream) {
                /* Buffer incomplete trailing UTF-8 multi-byte sequences across BPE tokens */
                StrBuf emit;
                sb_init(&emit, utf8_plen + (size_t)plen);
                if (utf8_plen > 0) {
                    sb_append_mem(&emit, (const char *)utf8_pend, utf8_plen);
                    utf8_plen = 0;
                }
                sb_append_mem(&emit, (const char *)piece, (size_t)plen);

                size_t valid_len = emit.len;
                if (valid_len > 0) {
                    /* Scan back up to 3 bytes to check if tail is an incomplete UTF-8 lead/cont */
                    size_t tail = valid_len;
                    size_t back = 0;
                    while (tail > 0 && back < 3 && (((uint8_t)emit.data[tail - 1]) & 0xC0) == 0x80) {
                        tail--;
                        back++;
                    }
                    if (tail > 0) {
                        uint8_t lead = (uint8_t)emit.data[tail - 1];
                        size_t need = 1;
                        if ((lead & 0x80) == 0x00) need = 1;
                        else if ((lead & 0xE0) == 0xC0) need = 2;
                        else if ((lead & 0xF0) == 0xE0) need = 3;
                        else if ((lead & 0xF8) == 0xF0) need = 4;
                        size_t have = valid_len - (tail - 1);
                        if (have < need && have < sizeof(utf8_pend)) {
                            valid_len = tail - 1;
                            memcpy(utf8_pend, emit.data + valid_len, have);
                            utf8_plen = have;
                        }
                    }
                }

                if (valid_len > 0) {
                    chunk.len = 0; chunk.data[0] = '\0';
                    if (is_chat) {
                        sb_append(&chunk, "data: {\"id\":\"chatcmpl-asm\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                        sb_append(&chunk, g_model_name);
                        sb_append(&chunk, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                    } else {
                        sb_append(&chunk, "data: {\"id\":\"cmpl-asm\",\"object\":\"text_completion\",\"model\":\"");
                        sb_append(&chunk, g_model_name);
                        sb_append(&chunk, "\",\"choices\":[{\"index\":0,\"text\":\"");
                    }
                    sb_append_json_escaped(&chunk, (const uint8_t *)emit.data, valid_len);
                    sb_append(&chunk, is_chat ? "\"},\"finish_reason\":null}]}\n\n" : "\",\"finish_reason\":null}]}\n\n");
                    int s_rc = send_all(sock, chunk.data, chunk.len);
                    sb_free(&emit);
                    if (s_rc != 0) break;
                } else {
                    sb_free(&emit);
                }
            } else {
                sb_append_mem(&full_out, (const char *)piece, (size_t)plen);
            }
        }

        if (step + 1 < max_gen && pos < max_seq) {
            asm_transformer_forward((uint32_t)next_tok, pos, 1);
            g_kv_tokens[pos] = (uint32_t)next_tok;
            pos++;
            g_kv_len = pos;
        }
    }

    double t_dec = now_ms() - t_dec0;
    double tok_s = (t_dec > 0.0) ? ((double)n_gen * 1000.0 / t_dec) : 0.0;
    if (g_log_ids) printf("\n");
    printf("[infer] prompt=%llu (cached=%llu) gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s)\n",
           (unsigned long long)n_prompt, (unsigned long long)reuse, n_gen, t_prefill, t_dec, tok_s);
    fflush(stdout);

    if (req->stream) {
        char tail[320];
        if (is_chat) {
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"chatcmpl-asm\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.1f}}\n\n"
                "data: [DONE]\n\n",
                g_model_name, finish_reason, t_prefill, t_dec, tok_s);
        } else {
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"cmpl-asm\",\"object\":\"text_completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}\n\n"
                "data: [DONE]\n\n",
                g_model_name, finish_reason);
        }
        send_all(sock, tail, strlen(tail));
    } else {
        StrBuf resp;
        sb_init(&resp, full_out.len + 1024);
        char numbuf[256];
        if (is_chat) {
            /* Split optional <think>...</think> reasoning and extract <tool_call>...</tool_call> blocks */
            const char *txt = full_out.data;
            size_t txt_len = full_out.len;
            const char *think_start = NULL;
            size_t think_len = 0;

            const char *te = strstr(txt, "</think>");
            if (te) {
                const char *ts = strstr(txt, "<think>");
                if (ts && ts < te) {
                    think_start = ts + 7;
                    while (think_start < te && (*think_start == '\n' || *think_start == '\r')) think_start++;
                    const char *te_trim = te;
                    while (te_trim > think_start && (te_trim[-1] == '\n' || te_trim[-1] == '\r')) te_trim--;
                    think_len = (size_t)(te_trim - think_start);
                } else {
                    think_start = txt;
                    const char *te_trim = te;
                    while (te_trim > think_start && (te_trim[-1] == '\n' || te_trim[-1] == '\r')) te_trim--;
                    think_len = (size_t)(te_trim - think_start);
                }
                txt = te + 8;
                while (*txt == '\n' || *txt == '\r' || *txt == ' ') txt++;
                txt_len = strlen(txt);
            }

            /* Extract all <tool_call>...</tool_call> entries */
            ToolCallSpec parsed_calls[32];
            int n_parsed = 0;
            StrBuf visible;
            sb_init(&visible, txt_len + 16);

            const char *cur = txt;
            const char *endp = txt + txt_len;
            while (cur < endp) {
                const char *tc_open = strstr(cur, "<tool_call>");
                if (!tc_open || tc_open >= endp) {
                    sb_append_mem(&visible, cur, (size_t)(endp - cur));
                    break;
                }
                if (tc_open > cur) {
                    sb_append_mem(&visible, cur, (size_t)(tc_open - cur));
                }
                const char *inner = tc_open + 11;
                const char *tc_close = strstr(inner, "</tool_call>");
                const char *inner_end = (tc_close && tc_close <= endp) ? tc_close : endp;
                if (n_parsed < 32) {
                    ToolCallSpec tc;
                    memset(&tc, 0, sizeof(tc));
#ifdef QWEN35
                    parse_xml_call_q35(req, inner, inner_end, &tc);
#else
                    parse_fn_object(inner, inner_end, &tc);
#endif
                    if (tc.name) {
                        if (!tc.arguments) tc.arguments = dup_slice("{}", 2);
                        parsed_calls[n_parsed++] = tc;
                    } else {
                        free(tc.arguments);
                    }
                }
                cur = tc_close ? (tc_close + 12) : endp;
            }

            /* Trim visible text whitespace */
            const char *vis_s = visible.data;
            size_t vis_l = visible.len;
            while (vis_l > 0 && (*vis_s == ' ' || *vis_s == '\n' || *vis_s == '\r' || *vis_s == '\t')) { vis_s++; vis_l--; }
            while (vis_l > 0 && (vis_s[vis_l - 1] == ' ' || vis_s[vis_l - 1] == '\n' || vis_s[vis_l - 1] == '\r' || vis_s[vis_l - 1] == '\t')) vis_l--;

            const char *out_finish = (n_parsed > 0) ? "tool_calls" : finish_reason;

            sb_append(&resp, "{\"id\":\"chatcmpl-asm\",\"object\":\"chat.completion\",\"model\":\"");
            sb_append(&resp, g_model_name);
            sb_append(&resp, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (n_parsed > 0 && vis_l == 0) {
                sb_append(&resp, "null");
            } else {
                sb_append(&resp, "\"");
                sb_append_json_escaped(&resp, (const uint8_t *)vis_s, vis_l);
                sb_append(&resp, "\"");
            }
            if (think_start && think_len > 0) {
                sb_append(&resp, ",\"reasoning_content\":\"");
                sb_append_json_escaped(&resp, (const uint8_t *)think_start, think_len);
                sb_append(&resp, "\"");
            }
            if (n_parsed > 0) {
                sb_append(&resp, ",\"tool_calls\":[");
                for (int ci = 0; ci < n_parsed; ci++) {
                    char cid[128];
                    snprintf(cid, sizeof(cid), "%s{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"",
                             ci > 0 ? "," : "", ci);
                    sb_append(&resp, cid);
                    sb_append_json_escaped(&resp, (const uint8_t *)parsed_calls[ci].name, strlen(parsed_calls[ci].name));
                    sb_append(&resp, "\",\"arguments\":\"");
                    sb_append_json_escaped(&resp, (const uint8_t *)parsed_calls[ci].arguments, strlen(parsed_calls[ci].arguments));
                    sb_append(&resp, "\"}}");
                    free(parsed_calls[ci].name);
                    free(parsed_calls[ci].arguments);
                }
                sb_append(&resp, "]");
            }
            snprintf(numbuf, sizeof(numbuf),
                "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%llu,\"completion_tokens\":%d,\"total_tokens\":%llu},"
                "\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.1f}}",
                out_finish, (unsigned long long)n_prompt, n_gen,
                (unsigned long long)(n_prompt + (uint64_t)n_gen), t_prefill, t_dec, tok_s);
            sb_append(&resp, numbuf);
            sb_free(&visible);
        } else {
            sb_append(&resp, "{\"id\":\"cmpl-asm\",\"object\":\"text_completion\",\"model\":\"");
            sb_append(&resp, g_model_name);
            sb_append(&resp, "\",\"choices\":[{\"index\":0,\"text\":\"");
            sb_append_json_escaped(&resp, (const uint8_t *)full_out.data, full_out.len);
            snprintf(numbuf, sizeof(numbuf),
                "\",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%llu,\"completion_tokens\":%d,\"total_tokens\":%llu},"
                "\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.1f}}",
                finish_reason, (unsigned long long)n_prompt, n_gen,
                (unsigned long long)(n_prompt + (uint64_t)n_gen), t_prefill, t_dec, tok_s);
            sb_append(&resp, numbuf);
        }
        send_http_response(sock, 200, "OK", "application/json; charset=utf-8", resp.data, resp.len);
        sb_free(&resp);
    }

    sb_free(&chunk);
    sb_free(&full_out);
    LeaveCriticalSection(&g_infer_lock);
}

/* ============================================================================
 * Embedded lightweight Web Chat UI (GET /)
 * ============================================================================ */
static const char INDEX_HTML[] =
"<!doctype html><html lang='ja'><head><meta charset='utf-8'>"
"<meta name='viewport' content='width=device-width,initial-scale=1'>"
"<title>llm-serv (llm.asm)</title><style>"
"*{box-sizing:border-box}body{margin:0;background:#0f1117;color:#e6edf3;font:14px/1.6 system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}"
"header{padding:10px 16px;background:#161b22;border-bottom:1px solid #30363d;display:flex;align-items:center;gap:12px;flex-wrap:wrap}"
"header b{color:#58a6ff;font-size:15px}header .meta{color:#8b949e;font-size:12px;margin-left:auto}"
"#log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px;max-width:900px;width:100%;margin:0 auto}"
".msg{padding:10px 14px;border-radius:10px;white-space:pre-wrap;word-break:break-word;max-width:85%}"
".user{align-self:flex-end;background:#1f6feb;color:#fff}.assistant{align-self:flex-start;background:#161b22;border:1px solid #30363d}"
"footer{padding:12px 16px;background:#161b22;border-top:1px solid #30363d}"
".bar{max-width:900px;margin:0 auto;display:flex;gap:8px;align-items:center}"
"textarea{flex:1;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:8px 10px;font:inherit;resize:none;height:44px}"
"button{background:#238636;color:#fff;border:0;border-radius:8px;padding:10px 16px;cursor:pointer;font-weight:600}button:disabled{opacity:.5}"
".opt{background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:4px 8px;font-size:12px}"
"</style></head><body>"
"<header><b>llm-serv</b><span id='st' class='meta'>loading...</span>"
"<label style='font-size:12px'><input id='tk' type='checkbox'> think</label>"
"<button class='opt' onclick='clr()'>Clear</button></header>"
"<div id='log'></div>"
"<footer><div class='bar'><textarea id='in' placeholder='Message (Enter to send, Shift+Enter newline)'></textarea>"
"<button id='btn' onclick='go()'>Send</button></div></footer><script>"
"const log=document.getElementById('log'),inp=document.getElementById('in'),btn=document.getElementById('btn'),st=document.getElementById('st');"
"let msgs=[],mdl='';fetch('/health').then(r=>r.json()).then(d=>{mdl=d.model;st.textContent=d.model+(d.model_loaded?' | '+d.threads+'T | ctx='+d.ctx:' | NO MODEL');});"
"function add(r,t){const d=document.createElement('div');d.className='msg '+r;d.textContent=t;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}"
"function clr(){msgs=[];log.innerHTML='';}"
"inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();go();}});"
"async function go(){const t=inp.value.trim();if(!t||btn.disabled)return;inp.value='';msgs.push({role:'user',content:t});add('user',t);"
"const el=add('assistant','');btn.disabled=true;let acc='';try{const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},"
"body:JSON.stringify({model:mdl,messages:msgs,max_tokens:512,temperature:0,stream:true,think:document.getElementById('tk').checked})});"
"if(!r.ok){el.textContent='Error '+r.status+': '+await r.text();return;}"
"const rd=r.body.getReader(),dec=new TextDecoder();let buf='';"
"while(true){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});"
"const lines=buf.split('\\n');buf=lines.pop();for(const ln of lines){if(!ln.startsWith('data: '))continue;const s=ln.slice(6).trim();"
"if(s==='[DONE]')break;try{const j=JSON.parse(s);const c=j.choices?.[0]?.delta?.content;if(c){acc+=c;el.textContent=acc;log.scrollTop=log.scrollHeight;}"
"if(j.timings)st.textContent=mdl+' | '+j.timings.tok_per_sec+' tok/s | prefill '+j.timings.prefill_ms+'ms';}catch{}}}"
"msgs.push({role:'assistant',content:acc});}catch(e){el.textContent='Error: '+e;}finally{btn.disabled=false;inp.focus();}}"
"</script></body></html>";

/* ============================================================================
 * HTTP request reader & router
 * ============================================================================ */
static void handle_client(SOCKET sock) {
    DWORD tv = 30000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));

    StrBuf raw;
    sb_init(&raw, 4096);
    char tmp[4096];
    /* Offset of the blank line ending the headers. An offset, not a pointer:
       sb_append_mem may move raw.data while the body is still arriving. */
    size_t hdr_off = (size_t)-1;
    size_t content_len = 0;

    for (;;) {
        int n = recv(sock, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        sb_append_mem(&raw, tmp, (size_t)n);
        if (hdr_off == (size_t)-1) {
            const char *he = strstr(raw.data, "\r\n\r\n");
            if (he) {
                hdr_off = (size_t)(he - raw.data);
                const char *cl = raw.data;
                while (cl < he) {
                    if (_strnicmp(cl, "Content-Length:", 15) == 0) {
                        content_len = (size_t)_strtoui64(cl + 15, NULL, 10);
                        break;
                    }
                    const char *nl = strstr(cl, "\r\n");
                    if (!nl || nl >= he) break;
                    cl = nl + 2;
                }
            }
        }
        if (hdr_off != (size_t)-1) {
            size_t body_have = raw.len - (hdr_off + 4);
            if (body_have >= content_len) break;
        }
        if (raw.len > 4 * 1024 * 1024) break;
    }

    if (hdr_off == (size_t)-1) {
        sb_free(&raw);
        closesocket(sock);
        return;
    }
    const char *hdr_end = raw.data + hdr_off;

    char method[16] = {0}, path[256] = {0};
    sscanf(raw.data, "%15s %255s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    const char *body = hdr_end + 4;
    size_t body_len = raw.len - (size_t)(body - raw.data);
    if (body_len > content_len) body_len = content_len;

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_response(sock, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        send_http_response(sock, 200, "OK", "text/html; charset=utf-8", INDEX_HTML, sizeof(INDEX_HTML) - 1);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char buf[320];
        int n = snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"llm.asm (pure x86-64 AVX2+FMA+F16C)\","
            "\"model\":\"%s\",\"model_loaded\":%s,\"threads\":%d,\"ctx\":%llu}",
            g_model_name, g_model_loaded ? "true" : "false",
            g_threads, (unsigned long long)(g_model_loaded ? g_info.max_seq : g_ctx_len));
        send_http_response(sock, 200, "OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char buf[384];
        int n = snprintf(buf, sizeof(buf),
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"llm.asm\"}]}",
            g_model_name);
        send_http_response(sock, 200, "OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        InferReq req;
        parse_infer_json(body, body_len, &req);
        handle_inference(sock, &req, 1);
        infer_req_free(&req);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
        InferReq req;
        parse_infer_json(body, body_len, &req);
        handle_inference(sock, &req, 0);
        infer_req_free(&req);
    } else {
        const char *nf = "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}";
        send_http_response(sock, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    sb_free(&raw);
    closesocket(sock);
}

static DWORD WINAPI client_thread_proc(LPVOID arg) {
    SOCKET s = (SOCKET)(uintptr_t)arg;
    handle_client(s);
    return 0;
}

static void print_usage(const char *argv0) {
    printf("llm-serv — Ultra-compact single-EXE mini LLM server (llm.asm)\n"
           "Usage: %s [options]\n"
           "  -m <path>        External .asmbin model (default: embedded in self .exe)\n"
           "  --host <addr>    Bind address (default: 127.0.0.1)\n"
           "  --port <port>    Listen port  (default: 8080)\n"
           "  -t <threads>     Worker threads (default: 16)\n"
           "  -c <ctx>         KV-cache context length (default: 2048)\n"
           "  --model-name <n> Model ID reported by /v1/models (default: %s)\n"
           "  --prefill-batch <n>  Prompt tokens per batched prefill pass\n"
           "                   (default 0 = engine max 32, 1 = per token)\n"
           "  --no-pretok      Skip the Qwen regex pre-tokenizer before BPE\n"
           "  --log-ids        Print the prompt and generated token ids of each request\n"
           "  -h, --help       Show this help\n", argv0, g_model_name);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    g_threads = (int)si.dwNumberOfProcessors;
    if (g_threads > 16) g_threads = 16;
    if (g_threads < 1) g_threads = 1;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            strncpy(g_host, argv[++i], sizeof(g_host) - 1);
        } else if ((strcmp(argv[i], "--port") == 0 || strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            g_port = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            g_threads = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) {
            g_ctx_len = (uint64_t)_strtoui64(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            strncpy(g_model_name, argv[++i], sizeof(g_model_name) - 1);
            g_model_name_set = 1;
        } else if (strcmp(argv[i], "--prefill-batch") == 0 && i + 1 < argc) {
            g_prefill_bsz = atoi(argv[++i]);
            if (g_prefill_bsz < 0) g_prefill_bsz = 0;
            if (g_prefill_bsz > 32) g_prefill_bsz = 32;   /* PREFILL_BATCH_MAX */
        } else if (strcmp(argv[i], "--no-pretok") == 0) {
            g_use_pretok = 0;
        } else if (strcmp(argv[i], "--log-ids") == 0) {
            g_log_ids = 1;
        }
    }

    SetConsoleOutputCP(CP_UTF8);
    InitializeCriticalSection(&g_infer_lock);

    double t0 = now_ms();
    int lrc = load_model_file(model_path);
    if (lrc < 0) {
        fprintf(stderr, "[error] Failed to load model (rc=%d)\n", lrc);
        return 1;
    }

    if (g_model_loaded) {
        win_tp_init(g_threads);
#ifdef QWEN35
        /* recurrent DeltaNet layers: the engine prefills one token at a time */
        printf("[llm-serv] Model loaded in %.1f ms: %s (%.2f MiB, %lluL, dim=%llu, ctx=%llu, %dT, prefill=per-token, pretok=%s, added-tokens=%d)\n",
               now_ms() - t0, g_model_name, (double)g_model_size / (1024.0 * 1024.0),
               (unsigned long long)g_info.n_layers, (unsigned long long)g_info.dim,
               (unsigned long long)g_info.max_seq, g_tp_n,
               g_use_pretok ? "on" : "off", g_n_sp);
#else
        printf("[llm-serv] Model loaded in %.1f ms: %s (%.2f MiB, %lluL, dim=%llu, ctx=%llu, %dT, prefill-batch=%d, pretok=%s)\n",
               now_ms() - t0, g_model_name, (double)g_model_size / (1024.0 * 1024.0),
               (unsigned long long)g_info.n_layers, (unsigned long long)g_info.dim,
               (unsigned long long)g_info.max_seq, g_tp_n,
               g_prefill_bsz ? g_prefill_bsz : 32, g_use_pretok ? "on" : "off");
#endif
    } else {
        printf("[llm-serv] Started in UI-only mode (no embedded model; pass -m <model.asmbin>)\n");
    }

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[error] WSAStartup failed\n");
        return 1;
    }

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        fprintf(stderr, "[error] socket() failed\n");
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)g_port);
    if (inet_pton(AF_INET, g_host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[error] Invalid bind address: %s\n", g_host);
        return 1;
    }

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == SOCKET_ERROR) {
        fprintf(stderr, "[error] bind(%s:%d) failed (err=%d)\n", g_host, g_port, WSAGetLastError());
        return 1;
    }

    if (listen(srv, 16) == SOCKET_ERROR) {
        fprintf(stderr, "[error] listen() failed\n");
        return 1;
    }

    printf("[llm-serv] Listening on http://%s:%d/\n", g_host, g_port);
    printf("  Web UI : http://%s:%d/\n", g_host, g_port);
    printf("  API    : POST http://%s:%d/v1/chat/completions\n", g_host, g_port);
    printf("  Health : GET  http://%s:%d/health\n", g_host, g_port);
    fflush(stdout);

    for (;;) {
        SOCKET cli = accept(srv, NULL, NULL);
        if (cli == INVALID_SOCKET) continue;
        HANDLE h = CreateThread(NULL, 0, client_thread_proc, (LPVOID)(uintptr_t)cli, 0, NULL);
        if (h) CloseHandle(h);
        else handle_client(cli);
    }

    closesocket(srv);
    WSACleanup();
    win_tp_shutdown();
    unload_model();
    DeleteCriticalSection(&g_infer_lock);
    return 0;
}
