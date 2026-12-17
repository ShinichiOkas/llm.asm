#include <assert.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../hv/fb.h"
#include "../hv/llm_engine.h"
#include "../hv/smp.h"
#include "../hv/svm.h"

/* Host stubs for hypervisor symbols referenced by other functions in hv/surgeon.c */
void *hv_memset(void *d, int c, size_t n) { return memset(d, c, n); }
void *hv_memcpy(void *d, const void *s, size_t n) { return memcpy(d, s, n); }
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
uint64_t get_xcr0(void) { return 0; }
void set_xcr0(uint64_t v) { (void)v; }
void enable_avx2_cpu(void) {}
void xsave_state(void *p) { (void)p; }
void xrstor_state(const void *p) { (void)p; }
int r1_smp_num_cpus(void) { return 1; }
void r1_smp_dispatch(R1ParallelFn fn, void *ctx) { (void)fn; (void)ctx; }
bool r1_llm_init(R1LlmState *st, const void *base, void *arena, R1ParallelDispatch disp) {
    (void)st; (void)base; (void)arena; (void)disp; return false;
}
int r1_llm_generate(R1LlmState *st, const char *sys, const char *usr, char *out,
                    int max_out, int max_new, int *pt, int *gt, R1TokenCallback cb, void *ctx) {
    (void)st; (void)sys; (void)usr; (void)out; (void)max_out;
    (void)max_new; (void)pt; (void)gt; (void)cb; (void)ctx; return 0;
}
void fb_draw_thinking_hud(uint32_t ev, const char *f, uint64_t rip,
                          const uint8_t *ob, uint8_t il, int nc, const char *ls) {
    (void)ev; (void)f; (void)rip; (void)ob; (void)il; (void)nc; (void)ls;
}
void fb_draw_ai_verdict_hud(uint32_t ev, const char *f, uint32_t cpl,
                            uint64_t cr2, uint64_t rip, uint64_t gpa,
                            const uint8_t *ob, uint8_t il, const uint8_t *pb, uint8_t pl,
                            const char *act, const char *diag, int nc, uint32_t ms, uint32_t gt) {
    (void)ev; (void)f; (void)cpl; (void)cr2; (void)rip; (void)gpa; (void)ob; (void)il;
    (void)pb; (void)pl; (void)act; (void)diag; (void)nc; (void)ms; (void)gt;
}
bool guest_gva_to_gpa(uint64_t cr3, uint64_t gva, uint64_t *out) {
    (void)cr3; (void)gva; (void)out; return false;
}
bool guest_read_gva(uint64_t cr3, uint64_t gva, void *dst, size_t len) {
    (void)cr3; (void)gva; (void)dst; (void)len; return false;
}
bool guest_write_gva(uint64_t cr3, uint64_t gva, const void *src, size_t len) {
    (void)cr3; (void)gva; (void)src; (void)len; return false;
}

typedef struct {
    const char *name;
    uint8_t bytes[16];
    int len;
    bool expect_ok;
} Case;

int main(void) {
    const Case cases[] = {
        /* Valid surgical patches (from pilot_scenarios & scenarios_600) */
        {"nop x2",                  {0x90, 0x90},                         2, true},
        {"xor eax, eax",            {0x31, 0xC0},                         2, true},
        {"xor eax, eax; nop",       {0x31, 0xC0, 0x90},                   3, true},
        {"xor rax, rax",            {0x48, 0x31, 0xC0},                   3, true},
        {"xor rax, rax; nop",       {0x48, 0x31, 0xC0, 0x90},             4, true},
        {"mov eax, -14",            {0xB8, 0xF2, 0xFF, 0xFF, 0xFF},       5, true},
        {"66 nop (2-byte nop)",     {0x66, 0x90},                         2, true},
        {"0F 1F 00 (3-byte nop)",   {0x0F, 0x1F, 0x00},                   3, true},
        {"cmovz eax, ecx",          {0x0F, 0x44, 0xC1},                   3, true},
        {"movzx eax, cl",           {0x0F, 0xB6, 0xC1},                   3, true},
        {"bswap eax",               {0x0F, 0xC8},                         2, true},
        {"shld eax, ecx, 1",        {0x0F, 0xA4, 0xC8, 0x01},             4, true},
        {"66 48 add rax, imm32",    {0x66, 0x48, 0x81, 0xC0, 0x01, 0x02, 0x03, 0x04}, 8, true},
        {"66 add ax, imm16",        {0x66, 0x81, 0xC0, 0x01, 0x02},       5, true},
        {"pop rax (8F /0)",         {0x8F, 0xC0},                         2, true},
        {"mov al, 1 (C6 /0)",       {0xC6, 0xC0, 0x01},                   3, true},
        {"mov eax, 1 (C7 /0)",      {0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00}, 6, true},
        {"inc al (FE /0)",          {0xFE, 0xC0},                         2, true},
        {"dec al (FE /1)",          {0xFE, 0xC8},                         2, true},
        {"bt eax, 1 (0F BA /4)",    {0x0F, 0xBA, 0xE0, 0x01},             4, true},
        {"lea rax, [rax+8] (8D)",   {0x48, 0x8D, 0x40, 0x08},             4, true},
        {"mov eax, gs (8C /5)",     {0x8C, 0xE8},                         2, true},

        /* Unprefixed forbidden opcodes */
        {"raw hlt",                 {0xF4},                               1, false},
        {"raw cli",                 {0xFA},                               1, false},
        {"raw ret",                 {0xC3},                               1, false},
        {"raw syscall",             {0x0F, 0x05},                         2, false},

        /* Prefixed bypasses that previously slipped past validate_patch_bytes */
        {"REX + hlt",               {0x40, 0xF4},                         2, false},
        {"REX + cli",               {0x40, 0xFA},                         2, false},
        {"REX + sti",               {0x40, 0xFB},                         2, false},
        {"66 + ret",                {0x66, 0xC3},                         2, false},
        {"REX.W + syscall",         {0x48, 0x0F, 0x05},                   3, false},
        {"REX + jmp rel8",          {0x40, 0xEB, 0x00},                   3, false},
        {"REX.W + jmp rax",         {0x48, 0xFF, 0xE0},                   3, false},
        {"REX.W + ud2",             {0x48, 0x0F, 0x0B},                   3, false},
        {"66 + int3",               {0x66, 0xCC},                         2, false},
        {"nop + REX + hlt",         {0x90, 0x40, 0xF4},                   3, false},

        /* REX followed by legacy/REX prefix desync bypasses */
        {"REX + 66 mov ax; hlt",    {0x48, 0x66, 0xB8, 0x11, 0x22, 0xF4, 0x90}, 7, false},
        {"REX + 66 mov ax; syscall",{0x48, 0x66, 0xB8, 0x00, 0x00, 0x0F, 0x05}, 7, false},
        {"REX + REX + hlt",         {0x48, 0x40, 0xF4},                   3, false},
        {"REX + 66 nop",            {0x48, 0x66, 0x90},                   3, false},

        /* x87 D8..DF escape desync bypasses */
        {"fld st(0); hlt",          {0xD9, 0xC0, 0xF4, 0x90},             4, false},
        {"ffree st(0); syscall",    {0xDD, 0xC0, 0x0F, 0x05},             4, false},
        {"bare fld st(0)",          {0xD9, 0xC0},                         2, false},

        /* Additional Ring-0 privileged / control / I/O / segment / direction / string ops */
        {"mov cr0, rax",            {0x0F, 0x22, 0xC0},                   3, false},
        {"mov rax, cr3",            {0x0F, 0x20, 0xD8},                   3, false},
        {"clts",                    {0x0F, 0x06},                         2, false},
        {"wbinvd",                  {0x0F, 0x09},                         2, false},
        {"pop fs",                  {0x0F, 0xA1},                         2, false},
        {"pop gs",                  {0x0F, 0xA9},                         2, false},
        {"lss eax, [rax]",          {0x0F, 0xB2, 0x00},                   3, false},
        {"lfs eax, [rax]",          {0x0F, 0xB4, 0x00},                   3, false},
        {"lgs eax, [rax]",          {0x0F, 0xB5, 0x00},                   3, false},
        {"xrstor/wrfsbase group",   {0x0F, 0xAE, 0xD0},                   3, false},
        {"std",                     {0xFD},                               1, false},
        {"rep stosb",               {0xF3, 0xAA},                         2, false},
        {"rep movsb",               {0xF3, 0xA4},                         2, false},
        {"stosb",                   {0xAA},                               1, false},
        {"movsb",                   {0xA4},                               1, false},
        {"out dx, al",              {0xEE},                               1, false},
        {"in al, dx",               {0xEC},                               1, false},
        {"popfq",                   {0x9D},                               1, false},
        {"mov ss, ax",              {0x8E, 0xD0},                         2, false},
        {"fs: nop",                 {0x64, 0x90},                         2, false},
        {"gs: nop",                 {0x65, 0x90},                         2, false},
        {"lock nop",                {0xF0, 0x90},                         2, false},

        /* EXTRQ / INSERTQ (66/F2 0F 78 imm8 imm8) & under-decoded/unknown 0F opcodes */
        {"EXTRQ hiding hlt",        {0x66, 0x0F, 0x78, 0xC0, 0xB8, 0x00, 0xF4, 0x90, 0x90}, 9, false},
        {"INSERTQ hiding syscall",  {0xF2, 0x0F, 0x78, 0xC1, 0xB8, 0x00, 0x0F, 0x05, 0x90}, 9, false},
        {"3DNow FEMMS; hlt",        {0x0F, 0x0E, 0xF4, 0x90},             4, false},
        {"3DNow 0F 0F; hlt",        {0x0F, 0x0F, 0xC0, 0x0D, 0xF4, 0x90}, 6, false},
        {"RSM; hlt",                {0x0F, 0xAA, 0xF4, 0x90},             4, false},
        {"GETSEC; hlt",             {0x0F, 0x37, 0xF4, 0x90},             4, false},
        {"unknown 0F 04",           {0x0F, 0x04, 0xC0},                   3, false},
        {"0F 38 rejected",          {0x0F, 0x38, 0x00, 0xC0},             4, false},
        {"0F 3A rejected",          {0x0F, 0x3A, 0x0F, 0xC0, 0x01},       5, false},

        /* Reserved ModRM.reg / ModRM.mod group encodings (including AMD XOP 8F /1-7) */
        {"8F /1 reserved (XOP)",    {0x8F, 0xC8},                         2, false},
        {"8F /7 reserved (XOP)",    {0x8F, 0xF8, 0x78, 0x10, 0xC0},       5, false},
        {"C6 /1 reserved",          {0xC6, 0xC8, 0x00},                   3, false},
        {"C6 /7 reserved (XABORT)", {0xC6, 0xF8, 0x00},                   3, false},
        {"C7 /1 reserved",          {0xC7, 0xC8, 0x00, 0x00, 0x00, 0x00}, 6, false},
        {"C7 /7 reserved (XBEGIN)", {0xC7, 0xF8, 0x00, 0x00, 0x00, 0x00}, 6, false},
        {"FE /2 reserved",          {0xFE, 0xD0},                         2, false},
        {"FE /7 reserved",          {0xFE, 0xF8},                         2, false},
        {"0F BA /0 reserved",       {0x0F, 0xBA, 0xC0, 0x01},             4, false},
        {"0F BA /3 reserved",       {0x0F, 0xBA, 0xD8, 0x01},             4, false},
        {"8D LEA mod=3 (#UD)",      {0x8D, 0xC0},                         2, false},
        {"8C MOV Sreg reg=6 (#UD)", {0x8C, 0xF0},                         2, false},
        {"8C MOV Sreg reg=7 (#UD)", {0x8C, 0xF8},                         2, false},
    };

    int failures = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        bool ok = surgeon_validate_patch_bytes(cases[i].bytes, cases[i].len, cases[i].len);
        if (ok != cases[i].expect_ok) {
            fprintf(stderr, "FAIL [%s]: got %d, expected %d\n",
                    cases[i].name, (int)ok, (int)cases[i].expect_ok);
            failures++;
        }
    }

    /* Direct x86_decode_len checks for x87 ModRM, 66+REX.W imm32, REX+legacy, and 0F encodings */
    const uint8_t d9_c0[2] = {0xD9, 0xC0};
    const uint8_t dd_40_08[3] = {0xDD, 0x40, 0x08};
    const uint8_t add_66_48[8] = {0x66, 0x48, 0x81, 0xC0, 0x01, 0x02, 0x03, 0x04};
    const uint8_t rex_66[5] = {0x48, 0x66, 0xB8, 0x11, 0x22};
    const uint8_t extrq[6] = {0x66, 0x0F, 0x78, 0xC0, 0x01, 0x02};
    const uint8_t insertq[6] = {0xF2, 0x0F, 0x78, 0xC1, 0x01, 0x02};
    const uint8_t femms[2] = {0x0F, 0x0E};
    const uint8_t dnow[4] = {0x0F, 0x0F, 0xC0, 0x0D};
    const uint8_t getsec[2] = {0x0F, 0x37};
    const uint8_t rsm[2] = {0x0F, 0xAA};
    if (x86_decode_len(d9_c0, 2) != 2) { fprintf(stderr, "FAIL: x86_decode_len(D9 C0) != 2\n"); failures++; }
    if (x86_decode_len(dd_40_08, 3) != 3) { fprintf(stderr, "FAIL: x86_decode_len(DD 40 08) != 3\n"); failures++; }
    if (x86_decode_len(add_66_48, 8) != 8) { fprintf(stderr, "FAIL: x86_decode_len(66 48 81 C0 imm32) != 8\n"); failures++; }
    if (x86_decode_len(rex_66, 5) != -1) { fprintf(stderr, "FAIL: x86_decode_len(48 66 ...) != -1\n"); failures++; }
    if (x86_decode_len(extrq, 6) != 6) { fprintf(stderr, "FAIL: x86_decode_len(66 0F 78 ...) != 6\n"); failures++; }
    if (x86_decode_len(insertq, 6) != 6) { fprintf(stderr, "FAIL: x86_decode_len(F2 0F 78 ...) != 6\n"); failures++; }
    if (x86_decode_len(femms, 2) != 2) { fprintf(stderr, "FAIL: x86_decode_len(0F 0E) != 2\n"); failures++; }
    if (x86_decode_len(dnow, 4) != 4) { fprintf(stderr, "FAIL: x86_decode_len(0F 0F ...) != 4\n"); failures++; }
    if (x86_decode_len(getsec, 2) != 2) { fprintf(stderr, "FAIL: x86_decode_len(0F 37) != 2\n"); failures++; }
    if (x86_decode_len(rsm, 2) != 2) { fprintf(stderr, "FAIL: x86_decode_len(0F AA) != 2\n"); failures++; }

    /* Exhaustive ModRM.reg/mod checks for group opcodes */
    for (int reg = 0; reg < 8; reg++) {
        uint8_t b8f[2]  = {0x8F, (uint8_t)(0xC0 | (reg << 3))};
        uint8_t bc6[3]  = {0xC6, (uint8_t)(0xC0 | (reg << 3)), 0x00};
        uint8_t bc7[6]  = {0xC7, (uint8_t)(0xC0 | (reg << 3)), 0, 0, 0, 0};
        uint8_t bfe[2]  = {0xFE, (uint8_t)(0xC0 | (reg << 3))};
        uint8_t bba[4]  = {0x0F, 0xBA, (uint8_t)(0xC0 | (reg << 3)), 0x01};
        uint8_t b8c[2]  = {0x8C, (uint8_t)(0xC0 | (reg << 3))};
        if ((x86_decode_len(b8f, 2) == 2) != (reg == 0)) { fprintf(stderr, "FAIL: 8F /%d\n", reg); failures++; }
        if ((x86_decode_len(bc6, 3) == 3) != (reg == 0)) { fprintf(stderr, "FAIL: C6 /%d\n", reg); failures++; }
        if ((x86_decode_len(bc7, 6) == 6) != (reg == 0)) { fprintf(stderr, "FAIL: C7 /%d\n", reg); failures++; }
        if ((x86_decode_len(bfe, 2) == 2) != (reg <= 1)) { fprintf(stderr, "FAIL: FE /%d\n", reg); failures++; }
        if ((x86_decode_len(bba, 4) == 4) != (reg >= 4)) { fprintf(stderr, "FAIL: 0F BA /%d\n", reg); failures++; }
        if ((x86_decode_len(b8c, 2) == 2) != (reg <= 5)) { fprintf(stderr, "FAIL: 8C /%d\n", reg); failures++; }
    }
    const uint8_t lea_reg[2] = {0x8D, 0xC0};
    const uint8_t lea_mem[3] = {0x8D, 0x40, 0x08};
    if (x86_decode_len(lea_reg, 2) != -1) { fprintf(stderr, "FAIL: 8D mod=3 != -1\n"); failures++; }
    if (x86_decode_len(lea_mem, 3) != 3)  { fprintf(stderr, "FAIL: 8D [rax+8] != 3\n"); failures++; }

    if (failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", failures);
        return 1;
    }

    /* Length mismatch & bounds */
    uint8_t nop2[2] = {0x90, 0x90};
    assert(!surgeon_validate_patch_bytes(nop2, 2, 3));
    assert(!surgeon_validate_patch_bytes(nop2, 0, 0));

    printf("ALL RING-1 PATCH VALIDATOR TESTS PASS (%zu cases)\n",
           sizeof(cases) / sizeof(cases[0]));
    return 0;
}
