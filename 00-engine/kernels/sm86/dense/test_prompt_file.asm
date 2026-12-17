; Thin shared-object harness for unit-testing prompt_file.inc (load_text_file).
bits 64
default rel

%include "constants.inc"

extern sys_mmap_anon, sys_munmap, sys_fstat, sys_close
global load_text_file

section .text
%include "prompt_file.inc"
