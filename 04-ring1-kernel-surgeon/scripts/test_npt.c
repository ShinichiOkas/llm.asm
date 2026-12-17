#define _GNU_SOURCE
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "../hv/svm.h"

/* Host stubs for symbols defined in hv/boot.asm and hv/serial.c */
uint64_t host_pml4[512]    __attribute__((aligned(4096)));
uint64_t host_pdpt[512]    __attribute__((aligned(4096)));
uint64_t host_pd[8][512]   __attribute__((aligned(4096)));
uint64_t host_pd_high[512] __attribute__((aligned(4096)));

void *hv_memset(void *d, int c, size_t n) { return memset(d, c, n); }
void flush_host_tlb(void) {}

#define PT_P   (1ULL << 0)
#define PT_W   (1ULL << 1)
#define PT_PS  (1ULL << 7)

#define GUEST_RAM_BASE  0x10000000ULL
#define HV_TEST_BASE    0x00200000ULL
#define LLM_TEST_BASE   0x70000000ULL

static void *map_fixed(uint64_t addr, size_t len) {
    void *p = mmap((void *)(uintptr_t)addr, len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) {
        perror("mmap MAP_FIXED_NOREPLACE");
        return NULL;
    }
    return p;
}

int main(void) {
    /* 1. Map simulated guest RAM (6 pages) and isolated Ring -1 arena sentinels */
    uint8_t *gram = map_fixed(GUEST_RAM_BASE, 6 * 4096);
    uint8_t *hv_pg = map_fixed(HV_TEST_BASE, 4096);
    uint8_t *llm_pg = map_fixed(LLM_TEST_BASE, 4096);
    assert(gram && hv_pg && llm_pg);

    memset(hv_pg, 0xA5, 4096);
    memset(llm_pg, 0x5A, 4096);

    /* Layout inside GUEST_RAM_BASE:
     *   page 0 (+0x0000): pml4
     *   page 1 (+0x1000): pdpt
     *   page 2 (+0x2000): pd
     *   page 3 (+0x3000): pt
     *   page 4 (+0x4000): normal guest data page
     *   page 5 (+0x5000): alternate pdpt for 1 GiB huge-page test
     */
    uint64_t *pml4  = (uint64_t *)(gram + 0x0000);
    uint64_t *pdpt  = (uint64_t *)(gram + 0x1000);
    uint64_t *pd    = (uint64_t *)(gram + 0x2000);
    uint64_t *pt    = (uint64_t *)(gram + 0x3000);
    uint8_t  *gdata = gram + 0x4000;
    uint64_t *pdpt2 = (uint64_t *)(gram + 0x5000);

    uint64_t cr3 = GUEST_RAM_BASE + 0x0000;
    pml4[0] = (GUEST_RAM_BASE + 0x1000) | PT_P | PT_W;
    pdpt[0] = (GUEST_RAM_BASE + 0x2000) | PT_P | PT_W;
    pd[0]   = (GUEST_RAM_BASE + 0x3000) | PT_P | PT_W;
    pd[1]   = HV_TEST_BASE | PT_P | PT_W | PT_PS;   /* 2 MiB huge page at HV_ARENA */

    /* pt[0] -> normal guest RAM, pt[1] -> HV_ARENA, pt[2] -> LLM_ARENA */
    pt[0] = (GUEST_RAM_BASE + 0x4000) | PT_P | PT_W;
    pt[1] = HV_TEST_BASE  | PT_P | PT_W;
    pt[2] = LLM_TEST_BASE | PT_P | PT_W;

    /* Normal guest RAM read/write must succeed */
    uint8_t wbuf[4] = {0x11, 0x22, 0x33, 0x44};
    uint8_t rbuf[4] = {0};
    uint64_t gpa = 0;
    assert(guest_gva_to_gpa(cr3, 0x0000, &gpa));
    assert(gpa == GUEST_RAM_BASE + 0x4000);
    assert(guest_write_gva(cr3, 0x0000, wbuf, sizeof(wbuf)));
    assert(guest_read_gva(cr3, 0x0000, rbuf, sizeof(rbuf)));
    assert(memcmp(wbuf, rbuf, sizeof(wbuf)) == 0);

    /* 4 KiB PTE targeting HV_ARENA must be rejected */
    assert(!guest_gva_to_gpa(cr3, 0x1000, &gpa));
    assert(!guest_read_gva(cr3, 0x1000, rbuf, sizeof(rbuf)));
    assert(!guest_write_gva(cr3, 0x1000, wbuf, sizeof(wbuf)));
    assert(hv_pg[0] == 0xA5);

    /* 4 KiB PTE targeting LLM_ARENA must be rejected */
    assert(!guest_gva_to_gpa(cr3, 0x2000, &gpa));
    assert(!guest_read_gva(cr3, 0x2000, rbuf, sizeof(rbuf)));
    assert(!guest_write_gva(cr3, 0x2000, wbuf, sizeof(wbuf)));
    assert(llm_pg[0] == 0x5A);

    /* Cross-page write from normal guest RAM into HV_ARENA must fail without partial write */
    gdata[0xFFE] = 0xCC;
    gdata[0xFFF] = 0xDD;
    assert(!guest_write_gva(cr3, 0x0FFE, wbuf, sizeof(wbuf)));
    assert(gdata[0xFFE] == 0xCC && gdata[0xFFF] == 0xDD);
    assert(hv_pg[0] == 0xA5 && hv_pg[1] == 0xA5);

    /* 2 MiB huge page covering HV_ARENA must be rejected */
    assert(!guest_gva_to_gpa(cr3, 0x00200000, &gpa));
    assert(!guest_gva_to_gpa(cr3, 0x003FFFFF, &gpa));

    /* 1 GiB huge page covering 0..1 GiB: rejects HV_ARENA, allows outside */
    pml4[1] = (GUEST_RAM_BASE + 0x5000) | PT_P | PT_W;
    pdpt2[0] = 0x00000000ULL | PT_P | PT_W | PT_PS;
    uint64_t gva_1g_base = 1ULL << 39;
    assert(guest_gva_to_gpa(cr3, gva_1g_base + 0x00100000ULL, &gpa));
    assert(gpa == 0x00100000ULL);
    assert(!guest_gva_to_gpa(cr3, gva_1g_base + HV_TEST_BASE, &gpa));
    assert(!guest_gva_to_gpa(cr3, gva_1g_base + 0x003FFFFFULL, &gpa));

    /* Guest page table located inside HV_ARENA or LLM_ARENA must be rejected */
    assert(!guest_gva_to_gpa(HV_TEST_BASE, 0x0000, &gpa));
    assert(!guest_gva_to_gpa(LLM_TEST_BASE, 0x0000, &gpa));

    /* Page-table-alias regression: write targeting a guest PTE that mutates its own
     * mapping to HV_ARENA mid-copy must commit via the preflighted GPA (no partial-write
     * failure and no HV_ARENA touch), while subsequent walks reject the mutated PTE. */
    uint64_t saved_pte0 = pt[0];
    uint64_t pt_pa = GUEST_RAM_BASE + 0x3000;
    pt[0] = pt_pa | PT_P | PT_W; /* GVA 0x0000 aliases pt[] itself */
    uint64_t new_pte0 = HV_TEST_BASE | PT_P | PT_W;
    /* Overwrite bytes 0..7 of pt[0] via GVA 0x0000; earlier bytes switch PTE to HV_ARENA */
    assert(guest_write_gva(cr3, 0x0000, &new_pte0, sizeof(new_pte0)));
    assert(pt[0] == new_pte0);
    assert(hv_pg[0] == 0xA5);
    /* Subsequent translation through the mutated PTE must now be rejected */
    assert(!guest_gva_to_gpa(cr3, 0x0000, &gpa));
    assert(!guest_write_gva(cr3, 0x0000, wbuf, sizeof(wbuf)));
    assert(hv_pg[0] == 0xA5);

    /* Cross-page alias: 16-byte write at GVA 0x1FEFF8 spans pt[510] (aliasing pt at
     * offset 0xFF8 == &pt[511]) into pt[511] (initially gdata). Bytes 0..7 rewrite
     * pt[511] to HV_TEST_BASE; bytes 8..15 must commit to preflighted gdata[0..7]
     * without failing mid-write or touching HV_ARENA. */
    pt[510] = pt_pa | PT_P | PT_W;
    pt[511] = (GUEST_RAM_BASE + 0x4000) | PT_P | PT_W;
    memset(gdata, 0x00, 8);
    uint8_t alias_payload[16];
    memcpy(alias_payload, &new_pte0, 8);
    memset(alias_payload + 8, 0x77, 8);
    assert(guest_write_gva(cr3, 0x1FEFF8ULL, alias_payload, sizeof(alias_payload)));
    assert(pt[511] == new_pte0);
    for (int i = 0; i < 8; i++) assert(gdata[i] == 0x77);
    assert(hv_pg[0] == 0xA5);
    assert(!guest_gva_to_gpa(cr3, 0x1FF000ULL, &gpa));
    pt[0] = saved_pte0;
    pt[510] = 0;
    pt[511] = 0;

    printf("ALL RING-1 NPT ISOLATION TESTS PASS\n");
    return 0;
}
