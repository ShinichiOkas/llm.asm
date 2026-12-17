/* tests/fuzz/fuzz_selftest.c -- positive control: prove the guard-page oracle is armed in this
 * build/environment. A child writes one byte into the PROT_NONE guard page; the parent asserts
 * the child died from SIGSEGV. If the guard were silently disabled, the fuzzers would miss real
 * overflows, so CI runs this before trusting a clean fuzz result. */
#include "fuzz_guard.h"
#include <sys/wait.h>
#include <signal.h>
int main(void){
    pid_t p = fork();
    if (p == 0){ unsigned char *g = fuzz_guard_region(4096); g[4096] = 1; _exit(0); }
    int st; if (waitpid(p,&st,0) < 0){ perror("waitpid"); return 2; }
    if (WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV){
        printf("fuzz_selftest: guard page faults on overrun (oracle armed)\n"); return 0;
    }
    fprintf(stderr,"fuzz_selftest: guard page did NOT fault (status=%d) -- oracle NOT armed\n", st);
    return 1;
}
