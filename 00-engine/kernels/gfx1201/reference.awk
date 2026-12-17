# Translate the gfx1100 reference sources for llvm-mc. Generate an LLVM
# descriptor from their metadata independently of the NASM macros.
NR == 1 {
    if ($1 != "//" || $2 != "kd:" || $4 !~ /^karg=[0-9]+$/ ||
        $5 !~ /^lds=[0-9]+$/ || $6 !~ /^vgprs=[0-9]+$/)
        exit 1
    bandwidth = ($3 == "name=bw")
    print ".section .rodata"
    print ".amdhsa_kernel kernel"
    print "  .amdhsa_kernarg_size", substr($4, 6)
    print "  .amdhsa_group_segment_fixed_size", substr($5, 5)
    print "  .amdhsa_next_free_vgpr", substr($6, 7)
    print "  .amdhsa_next_free_sgpr 96"  # no SGPR allocation field on gfx12
    print "  .amdhsa_user_sgpr_kernarg_segment_ptr 1"
    print "  .amdhsa_system_sgpr_workgroup_id_x 1"
    print "  .amdhsa_wavefront_size32 1"
    print "  .amdhsa_float_denorm_mode_32 0"
    print "  .amdhsa_float_denorm_mode_16_64 3"
    print "  .amdhsa_workgroup_processor_mode 1"
    print "  .amdhsa_memory_ordered 1"
    print "  .amdhsa_forward_progress 1"
    print ".end_amdhsa_kernel"
    print ".text"
    print "kernel:"
    print "  s_mov_b32 s2, ttmp9"
}
# Use a temporary outside the outstanding s_load_b256 destination.
bandwidth && ($1 == "s_lshl_b32" || $1 == "v_add_nc_u32") { sub(/s10,/, "s12,") }
$1 == "s_waitcnt" {
    for (i = 2; i <= NF; ++i) {
        if ($i == "vmcnt(0)") print "  s_wait_loadcnt 0"
        else if ($i == "lgkmcnt(0)") print "  s_wait_kmcnt 0\n  s_wait_dscnt 0"
        else exit 1
    }
    next
}
$1 == "s_barrier" {
    print "  s_barrier_signal -1\n  s_barrier_wait -1"
    next
}
{ print }
