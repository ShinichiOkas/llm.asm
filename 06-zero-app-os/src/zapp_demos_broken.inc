; ============================================================================
; src/zapp_demos_broken.inc — Broken Demo UASM Sources & Prompts for Live AI Repair
; Pure x86-64 NASM Assembly (Stage 3 — replaces src/zapp_demos_broken.h)
; ============================================================================

section .rodata

align 16
DEMO_PF_OCEAN_PROMPT:
    db "Ocean blue animated wave shader on 160x120 using ticks_ms, arrows shift phase/freq, Action flashes foam.", 0

align 16
DEMO_PF_OCEAN_UASM:
    db "mov rbp,0x10100000", 10
    db "cmp dword [rbp],0", 10
    db "jnz boot", 10
    db "mov eax,0x102FF000", 10
    db "mov dword [rax],42", 10
    db "mov dword [rbp],1", 10
    db "mov dword [rbp+4],0", 10
    db "mov dword [rbp+8],8", 10
    db "mov dword [rbp+12],0", 10
    db "boot:", 10
    db "test r13d,1", 10
    db "jz no_l", 10
    db "cmp dword [rbp+8],3", 10
    db "jle no_l", 10
    db "dec dword [rbp+8]", 10
    db "no_l:", 10
    db "test r13d,2", 10
    db "jz no_r", 10
    db "cmp dword [rbp+8],22", 10
    db "jge no_r", 10
    db "inc dword [rbp+8]", 10
    db "no_r:", 10
    db "test r13d,4", 10
    db "jz no_u", 10
    db "sub dword [rbp+4],56", 10
    db "no_u:", 10
    db "test r13d,8", 10
    db "jz no_d", 10
    db "add dword [rbp+4],56", 10
    db "no_d:", 10
    db "test r13d,16", 10
    db "jz no_a", 10
    db "mov dword [rbp+12],36", 10
    db "no_a:", 10
    db "cmp dword [rbp+12],0", 10
    db "jle no_f", 10
    db "dec dword [rbp+12]", 10
    db "no_f:", 10
    db "mov r11d,r12d", 10
    db "shr r11d,2", 10
    db "add r11d,[rbp+4]", 10
    db "mov ebx,[rbp+8]", 10
    db "xor r9d,r9d", 10
    db "col:", 10
    db "mov eax,r9d", 10
    db "imul eax,ebx", 10
    db "add eax,r11d", 10
    db "and eax,1023", 10
    db "cmp eax,512", 10
    db "jl tri", 10
    db "mov ecx,1023", 10
    db "sub ecx,eax", 10
    db "mov eax,ecx", 10
    db "tri:", 10
    db "shr eax,4", 10
    db "add eax,44", 10
    db "mov r10d,eax", 10
    db "lea rdi,[r15+r9*4]", 10
    db "xor r8d,r8d", 10
    db "row:", 10
    db "mov edx,r8d", 10
    db "sub edx,r10d", 10
    db "cmp dword [rbp+12],0", 10
    db "je plain", 10
    db "cmp edx,0", 10
    db "jl plain", 10
    db "cmp edx,7", 10
    db "jge plain", 10
    db "mov ecx,0xF2FBFF", 10
    db "jmp put", 10
    db "plain:", 10
    db "cmp edx,0", 10
    db "jl sky", 10
    db "cmp edx,2", 10
    db "jl crest", 10
    db "cmp edx,18", 10
    db "jl mid", 10
    db "mov ecx,0x062044", 10
    db "jmp put", 10
    db "mid:", 10
    db "mov ecx,0x0C5A9C", 10
    db "jmp put", 10
    db "crest:", 10
    db "mov ecx,0x7FD8F8", 10
    db "jmp put", 10
    db "sky:", 10
    db "mov ecx,0x1A3858", 10
    db "cmp r8d,22", 10
    db "jge put", 10
    db "mov ecx,0x27507E", 10
    db "put:", 10
    db "mov [rdi],ecx", 10
    db "add rdi,r14", 10
    db "inc r8d", 10
    db "cmp r8d,120", 10
    db "jl row", 10
    db "inc r9d", 10
    db "cmp r9d,160", 10
    db "jl col", 10
    db "xor eax,eax", 10
    db "jmp exit", 10, 0

align 16
DEMO_PF_MANDEL_PROMPT:
    db "160x120 Q10 Mandelbrot in emerald/purple palette (28 iters). Arrows pan real/imag coordinates, Action cycles tint.", 0

align 16
DEMO_PF_MANDEL_UASM:
    db "mov rbp,0x10100000", 10
    db "cmp dword [rbp],0", 10
    db "jnz ready", 10
    db "mov dword [r15+77824],0x00FF0000", 10
    db "mov dword [rbp],1", 10
    db "mov dword [rbp+4],-512", 10
    db "mov dword [rbp+8],0", 10
    db "mov dword [rbp+12],0", 10
    db "mov dword [rbp+20],-1000", 10
    db "ready:", 10
    db "mov eax,[rbp+4]", 10
    db "test r13d,1", 10
    db "jz pl", 10
    db "sub eax,24", 10
    db "pl:", 10
    db "test r13d,2", 10
    db "jz pr", 10
    db "add eax,24", 10
    db "pr:", 10
    db "cmp eax,-4096", 10
    db "jge cl1", 10
    db "mov eax,-4096", 10
    db "cl1:", 10
    db "cmp eax,4096", 10
    db "jle cl2", 10
    db "mov eax,4096", 10
    db "cl2:", 10
    db "mov [rbp+4],eax", 10
    db "mov eax,[rbp+8]", 10
    db "test r13d,4", 10
    db "jz pu", 10
    db "sub eax,24", 10
    db "pu:", 10
    db "test r13d,8", 10
    db "jz pd", 10
    db "add eax,24", 10
    db "pd:", 10
    db "cmp eax,-4096", 10
    db "jge cl3", 10
    db "mov eax,-4096", 10
    db "cl3:", 10
    db "cmp eax,4096", 10
    db "jle cl4", 10
    db "mov eax,4096", 10
    db "cl4:", 10
    db "mov [rbp+8],eax", 10
    db "test r13d,16", 10
    db "jz nact", 10
    db "mov eax,r12d", 10
    db "sub eax,[rbp+20]", 10
    db "cmp eax,200", 10
    db "jb nact", 10
    db "mov [rbp+20],r12d", 10
    db "inc dword [rbp+12]", 10
    db "and dword [rbp+12],3", 10
    db "nact:", 10
    db "mov rdi,r15", 10
    db "xor r8d,r8d", 10
    db "mov eax,[rbp+8]", 10
    db "sub eax,1200", 10
    db "mov r11d,eax", 10
    db "row:", 10
    db "mov eax,[rbp+4]", 10
    db "sub eax,1600", 10
    db "mov r10d,eax", 10
    db "xor r9d,r9d", 10
    db "pix:", 10
    db "xor esi,esi", 10
    db "xor edx,edx", 10
    db "mov ecx,28", 10
    db "iter:", 10
    db "mov eax,esi", 10
    db "imul eax,esi", 10
    db "sar eax,10", 10
    db "mov ebx,edx", 10
    db "imul ebx,edx", 10
    db "sar ebx,10", 10
    db "mov r13d,eax", 10
    db "add r13d,ebx", 10
    db "cmp r13d,4096", 10
    db "ja escaped", 10
    db "sub eax,ebx", 10
    db "add eax,r10d", 10
    db "imul edx,esi", 10
    db "sar edx,9", 10
    db "add edx,r11d", 10
    db "mov esi,eax", 10
    db "dec ecx", 10
    db "jnz iter", 10
    db "mov eax,28", 10
    db "jmp color", 10
    db "escaped:", 10
    db "dec ecx", 10
    db "mov eax,28", 10
    db "sub eax,ecx", 10
    db "color:", 10
    db "mov ebx,[rbp+12]", 10
    db "and ebx,3", 10
    db "mov r13d,ebx", 10
    db "imul r13d,r13d,6", 10
    db "add r13d,8", 10
    db "imul r13d,eax", 10
    db "and r13d,255", 10
    db "shl r13d,16", 10
    db "mov edx,eax", 10
    db "imul edx,edx,6", 10
    db "and edx,255", 10
    db "shl edx,8", 10
    db "or r13d,edx", 10
    db "mov edx,eax", 10
    db "imul edx,edx,10", 10
    db "imul ebx,eax", 10
    db "shl ebx,1", 10
    db "sub edx,ebx", 10
    db "and edx,255", 10
    db "or r13d,edx", 10
    db "mov [rdi],r13d", 10
    db "add rdi,4", 10
    db "add r10d,20", 10
    db "inc r9d", 10
    db "cmp r9d,160", 10
    db "jb pix", 10
    db "add rdi,r14", 10
    db "sub rdi,640", 10
    db "add r11d,20", 10
    db "inc r8d", 10
    db "cmp r8d,120", 10
    db "jb row", 10
    db "xor eax,eax", 10
    db "jmp exit", 10, 0

align 16
DEMO_UD_MATRIX_PROMPT:
    db "Cyan digital rain on 160x120 (32 columns), Left/Right wind drift, Action bright pulse.", 0

align 16
DEMO_UD_MATRIX_UASM:
    db "mov rbp,0x10100000", 10
    db "cmp dword [rbp],0", 10
    db "jnz init_done", 10
    db "mov dword [rbp],1", 10
    db "mov dword [rbp+4],0", 10
    db "mov dword [rbp+8],0", 10
    db "xor ecx,ecx", 10
    db "init_loop:", 10
    db "mov eax,ecx", 10
    db "imul eax,eax,37", 10
    db "add eax,7", 10
    db "xor edx,edx", 10
    db "mov ebx,120", 10
    db "div ebx", 10
    db "mov [rbp+rcx*4+16],edx", 10
    db "mov eax,ecx", 10
    db "and eax,3", 10
    db "add eax,2", 10
    db "mov [rbp+rcx*4+160],eax", 10
    db "inc ecx", 10
    db "cmp ecx,32", 10
    db "jb init_loop", 10
    db "init_done:", 10
    db "mov eax,[rbp+8]", 10
    db "test eax,eax", 10
    db "jz no_pulse_dec", 10
    db "dec dword [rbp+8]", 10
    db "no_pulse_dec:", 10
    db "test r13d,16", 10
    db "jz no_action", 10
    db "mov dword [rbp+8],12", 10
    db "no_action:", 10
    db "test r13d,1", 10
    db "jz no_left", 10
    db "dec dword [rbp+4]", 10
    db "no_left:", 10
    db "test r13d,2", 10
    db "jz no_right", 10
    db "inc dword [rbp+4]", 10
    db "no_right:", 10
    db "cmp dword [rbp+4],-12", 10
    db "jge low_ok", 10
    db "mov dword [rbp+4],-12", 10
    db "low_ok:", 10
    db "cmp dword [rbp+4],12", 10
    db "jle high_ok", 10
    db "mov dword [rbp+4],12", 10
    db "high_ok:", 10
    db "mov rdi,r15", 10
    db "mov ecx,19200", 10
    db "clear_loop:", 10
    db "mov dword [rdi],0", 10
    db "add rdi,4", 10
    db "dec ecx", 10
    db "jnz clear_loop", 10
    db "xor r8d,r8d", 10
    db "col_loop:", 10
    db "mov eax,r8d", 10
    db "imul eax,eax,5", 10
    db "add eax,2", 10
    db "add eax,[rbp+4]", 10
    db "cmp eax,0", 10
    db "jge x_low_ok", 10
    db "xor eax,eax", 10
    db "x_low_ok:", 10
    db "cmp eax,158", 10
    db "jle x_high_ok", 10
    db "mov eax,158", 10
    db "x_high_ok:", 10
    db "mov r10d,eax", 10
    db "mov r9d,[rbp+r8*4+16]", 10
    db "xor r11d,r11d", 10
    db "t_loop:", 10
    db "mov eax,r9d", 10
    db "sub eax,r11d", 10
    db "js t_next", 10
    db "cmp eax,118", 10
    db "jg t_next", 10
    db "mov edx,r11d", 10
    db "imul edx,edx,0x1818", 10
    db "mov ecx,0x00FFFF", 10
    db "sub ecx,edx", 10
    db "cmp dword [rbp+8],0", 10
    db "jle color_done", 10
    db "test r11d,r11d", 10
    db "jnz color_add", 10
    db "mov ecx,0x00FFFFFF", 10
    db "jmp color_done", 10
    db "color_add:", 10
    db "add ecx,0x000808", 10
    db "color_done:", 10
    db "mov edx,eax", 10
    db "imul edx,edx,640", 10
    db "mov ebx,r10d", 10
    db "shl ebx,2", 10
    db "add edx,ebx", 10
    db "mov rdi,r15", 10
    db "add rdi,rdx", 10
    db "mov [rdi],ecx", 10
    db "mov [rdi+4],ecx", 10
    db "add rdi,r14", 10
    db "mov [rdi],ecx", 10
    db "mov [rdi+4],ecx", 10
    db "t_next:", 10
    db "inc r11d", 10
    db "cmp r11d,8", 10
    db "jb t_loop", 10
    db "mov eax,[rbp+r8*4+160]", 10
    db "add [rbp+r8*4+16],eax", 10
    db "mov eax,[rbp+r8*4+16]", 10
    db "cmp eax,120", 10
    db "jl head_ok", 10
    db "sub eax,120", 10
    db "mov [rbp+r8*4+16],eax", 10
    db "head_ok:", 10
    db "inc r8d", 10
    db "cmp r8d,32", 10
    db "jb col_loop", 10
    db "xor eax,eax", 10, 0

; Keep the game source shared with the guard-page variant in demos.asm.
extern demo160_canary_broken_src

align 16
DEMO_PF_CANARY_PROMPT:
    db "Canary Crossing on 160x120. A yellow bird flaps on Up or Action and glides while held. "
    db "Fly through green pipes in a bright sky. Reset automatically on collision.", 0
