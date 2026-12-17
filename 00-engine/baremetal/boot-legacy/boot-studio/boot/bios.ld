ENTRY(bios_entry)
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
  stack PT_GNU_STACK FLAGS(6);
}
SECTIONS {
  . = 0x10000;
  .text : { *(.entry) *(.text*) } :text
  .rodata : { *(.rodata*) } :text
  . = ALIGN(0x1000);
  .data : { *(.data*) } :data
  ASSERT(. <= 0x20000, "El Torito payload exceeds the BIOS transfer segment")
  /DISCARD/ : { *(.note*) *(.comment) }
}
