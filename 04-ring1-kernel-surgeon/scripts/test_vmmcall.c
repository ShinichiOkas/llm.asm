/*
 * Host unit test for Ring -1 VMMCALL privilege (CPL == 0) enforcement.
 * Build & run:
 *   gcc -O2 -Wall -Wextra -Werror -Ihv scripts/test_vmmcall.c hv/main.c -o /tmp/test_vmmcall && /tmp/test_vmmcall
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "types.h"
#include "fb.h"
#include "svm.h"
#include "smp.h"
#include "linux_boot.h"

extern void hv_handle_vmmcall(Vmcb *vmcb, GuestRegs *regs, uint64_t pf_reinjected);

/* Mock state */
static int g_redraw_calls = 0;
static int g_set_hint_calls = 0;
static int g_guest_read_calls = 0;

/* Stubs for hv/main.c external dependencies */
FbInfo g_fb;
void *hv_memset(void *dst, int c, size_t n) { return memset(dst, c, n); }
void serial_init(void) {}
void kprintf(const char *fmt, ...) { (void)fmt; }
uint64_t read_msr(uint32_t msr) { (void)msr; return 0; }
void write_msr(uint32_t msr, uint64_t val) { (void)msr; (void)val; }
void cpuid_raw(uint32_t leaf, uint32_t sub, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    (void)leaf; (void)sub; *a = *b = *c = *d = 0;
}
void fb_init(const FbInfo *info) { (void)info; }
void fb_draw_boot_banner(int n_cores, bool llm_ok) { (void)n_cores; (void)llm_ok; }
bool mb2_parse(uint64_t magic, uint64_t addr, BootAssets *out) { (void)magic; (void)addr; (void)out; return false; }
bool linux_prepare_guest(const BootAssets *assets, LinuxGuestInit *out) { (void)assets; (void)out; return false; }
void host_ensure_mapped(uint64_t phys_addr, uint64_t size) { (void)phys_addr; (void)size; }
uint64_t npt_init(uint64_t fb_addr, uint64_t fb_size) { (void)fb_addr; (void)fb_size; return 0; }
int r1_smp_init(int max_cpus) { (void)max_cpus; return 4; }
int r1_smp_num_cpus(void) { return 4; }
bool surgeon_llm_init(void) { return true; }
bool surgeon_llm_is_ready(void) { return true; }
uint32_t surgeon_get_heal_count(void) { return 7; }
void surgeon_redraw_hud(void) { g_redraw_calls++; }
void surgeon_set_hint(const R1ContextHint *hint) { (void)hint; g_set_hint_calls++; }
SurgeonResult surgeon_handle_fault(Vmcb *vmcb, GuestRegs *regs, uint32_t vector, uint64_t err, uint64_t cr2) {
    (void)vmcb; (void)regs; (void)vector; (void)err; (void)cr2;
    return SURGEON_RES_PASS_TO_LINUX;
}
bool guest_read_gva(uint64_t guest_cr3, uint64_t gva, void *dst, size_t len) {
    (void)guest_cr3; (void)gva;
    g_guest_read_calls++;
    memset(dst, 0, len);
    return true;
}
void svm_vmrun(uint64_t guest_vmcb_pa, uint64_t host_vmcb_pa, GuestRegs *regs) {
    (void)guest_vmcb_pa; (void)host_vmcb_pa; (void)regs;
}

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", msg); \
        failures++; \
    } \
} while (0)

int main(void) {
    const uint64_t expected_gp0 = 13ULL | (3ULL << 8) | (1ULL << 11) | (1ULL << 31);
    const uint64_t cmds[3] = { 0x53555247ULL, 0x53555248ULL, 0x53555249ULL };

    /* 1. Unprivileged callers (CPL = 1, 2, 3) must get #GP(0), not execute commands or advance RIP. */
    for (uint8_t cpl = 1; cpl <= 3; cpl++) {
        for (int i = 0; i < 3; i++) {
            Vmcb vmcb;
            GuestRegs regs;
            memset(&vmcb, 0, sizeof(vmcb));
            memset(&regs, 0, sizeof(regs));
            vmcb.save.cpl = cpl;
            vmcb.save.rip = 0x401000ULL;
            vmcb.control.next_rip = 0x401003ULL;
            vmcb.save.rax = cmds[i];
            regs.rbx = 0x7fff0000ULL;

            g_redraw_calls = 0;
            g_set_hint_calls = 0;
            g_guest_read_calls = 0;

            hv_handle_vmmcall(&vmcb, &regs, 42);

            CHECK(vmcb.control.eventinj == expected_gp0,
                  "non-CPL0 VMMCALL must inject #GP(0)");
            CHECK(vmcb.save.rip == 0x401000ULL,
                  "non-CPL0 VMMCALL must not advance RIP");
            CHECK(vmcb.save.rax == cmds[i],
                  "non-CPL0 VMMCALL must not modify RAX");
            CHECK(g_redraw_calls == 0 && g_set_hint_calls == 0 && g_guest_read_calls == 0,
                  "non-CPL0 VMMCALL must not invoke privileged handlers");
        }
    }

    /* 2. Privileged Ring-0 (CPL = 0) callers still work as expected. */
    {
        Vmcb vmcb;
        GuestRegs regs;
        memset(&vmcb, 0, sizeof(vmcb));
        memset(&regs, 0, sizeof(regs));
        vmcb.save.cpl = 0;
        vmcb.save.rip = 0xffffffff81000000ULL;
        vmcb.control.next_rip = 0xffffffff81000003ULL;
        vmcb.save.rax = 0x53555247ULL;

        hv_handle_vmmcall(&vmcb, &regs, 42);

        CHECK(vmcb.control.eventinj == 0, "CPL0 status VMMCALL must not inject exception");
        CHECK(vmcb.save.rip == 0xffffffff81000003ULL, "CPL0 status VMMCALL must advance RIP");
        CHECK(vmcb.save.rax == 0x4F4B5F52494E4731ULL, "CPL0 status VMMCALL must return signature");
        CHECK(regs.rbx == 7 && regs.rcx == 4 && regs.rdx == 1, "CPL0 status VMMCALL counters");
    }

    {
        Vmcb vmcb;
        GuestRegs regs;
        memset(&vmcb, 0, sizeof(vmcb));
        memset(&regs, 0, sizeof(regs));
        vmcb.save.cpl = 0;
        vmcb.save.rip = 0xffffffff81000010ULL;
        vmcb.save.rax = 0x53555248ULL;
        g_redraw_calls = 0;

        hv_handle_vmmcall(&vmcb, &regs, 0);

        CHECK(vmcb.control.eventinj == 0, "CPL0 redraw VMMCALL must not inject exception");
        CHECK(vmcb.save.rip == 0xffffffff81000013ULL, "CPL0 redraw VMMCALL fallback RIP advance");
        CHECK(vmcb.save.rax == 0 && g_redraw_calls == 1, "CPL0 redraw VMMCALL calls HUD redraw");
    }

    {
        Vmcb vmcb;
        GuestRegs regs;
        memset(&vmcb, 0, sizeof(vmcb));
        memset(&regs, 0, sizeof(regs));
        vmcb.save.cpl = 0;
        vmcb.save.rip = 0xffffffff81000020ULL;
        vmcb.save.rax = 0x53555249ULL;
        regs.rbx = 0xffff888000001000ULL;
        g_set_hint_calls = 0;
        g_guest_read_calls = 0;

        hv_handle_vmmcall(&vmcb, &regs, 0);

        CHECK(vmcb.control.eventinj == 0, "CPL0 hint VMMCALL must not inject exception");
        CHECK(vmcb.save.rip == 0xffffffff81000023ULL, "CPL0 hint VMMCALL advances RIP");
        CHECK(vmcb.save.rax == 0 && g_guest_read_calls == 1 && g_set_hint_calls == 1,
              "CPL0 hint VMMCALL reads GVA and sets hint");
    }

    if (failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", failures);
        return 1;
    }
    printf("PASS: VMMCALL CPL==0 enforcement verified\n");
    return 0;
}
