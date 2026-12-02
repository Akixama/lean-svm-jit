//! Round 24 regression, adversarial, and parity tests:
//! - Pass 24A: Single-shift L1 TLB hash `(vm_addr >> 20) & 63` & compact Fixed `shr 32; cmp 4; shl 5`
//! - Pass 24B: Extended `Rcx`-preserving specialized RCE span helpers (`2, 3, 5, 16, 32, 33, 41, 42, 51, 95, 4095`)
//! - Pass 24C: Zero-stack-traffic `Rcx` register save on 2-base specialized RCE (`mov rcx, rax; ...; mov rdx, rcx`)

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn assemble(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        v.extend_from_slice(i);
    }
    v
}

unsafe extern "C" fn fail_on_miss_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    match ctx.cb_kind as i32 {
        CB_KIND_RESOLVE_ADDR => {
            ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
            1
        }
        CB_KIND_SLOW_MEM => {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            1
        }
        _ => {
            ctx.exit_code = SbpfExitCode::SyscallError as u32;
            1
        }
    }
}

fn run_prog(
    prog: &SbpfCompiledProgram,
    text: &[u8],
    cu: i64,
    r1: u64,
    r2: u64,
    regions: &[(u64, &mut [u8], bool)],
) -> (SbpfExitCode, u64, i64, u64) {
    let mut stack = vec![0u8; 8192];
    const STACK_VA: u64 = 0x2_0000_0000;
    let mut regs = [0u64; 11];
    regs[1] = r1;
    regs[2] = r2;
    regs[10] = STACK_VA + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.trampoline_ptr = fail_on_miss_trampoline as *const () as usize as u64;
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: STACK_VA,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);

    for (va, buf, writable) in regions {
        let entry = TlbEntry {
            vaddr: *va,
            read_len: buf.len() as u64,
            write_len: if *writable { buf.len() as u64 } else { 0 },
            host_ptr: buf.as_ptr() as u64,
        };
        let slot = (*va >> 32) as usize;
        if slot < 4 {
            ctx.fixed_regions[slot] = entry;
        } else {
            let b1 = tlb_bucket(*va);
            if ctx.tlb[b1].read_len == 0 {
                ctx.tlb[b1] = entry;
            } else {
                ctx.small_tlb[small_tlb_bucket(*va)] = entry;
            }
        }
    }

    let ec = unsafe {
        prog.run_with_text(
            &mut ctx,
            0,
            text,
            &|_| false,
            &|_| None,
            fail_on_miss_trampoline,
        )
        .expect("no hardware trap")
    };
    (ec, ctx.regs[0], ctx.cu_remaining, ctx.next_pc)
}

#[test]
fn test_r24a_l1_tlb_hash_and_fixed_boundary_soundness() {
    // 1. Verify bit-exact equivalence with legacy XOR hash across the entire 256 MiB
    //    Solana MM_INPUT_START window [0x4_0000_0000, 0x4_1000_0000).
    for mb in 0u64..256 {
        for off in [0u64, 1, 127, 4095, 0xF_FFFF] {
            let va = 0x4_0000_0000u64 + (mb << 20) + off;
            let legacy = (((va >> 20) ^ (va >> 28)) as usize) & 63;
            assert_eq!(tlb_bucket(va), legacy, "mismatch at va={va:#x}");
            assert_eq!(tlb_bucket(va) * 32, ((va >> 15) as usize) & 0x7E0);
        }
    }

    // 2. Test Fixed (rodata with non-zero offset + heap), L1 account, L2 colliding account,
    //    and wrap-below-vaddr OOB rejection (must NEVER wrap -2 + 7 = +5!).
    let text = assemble(&[
        // r0 = *(u64*)[r1 + 0] + *(u64*)[r1 + 8] (RCE_R_15, hits Fixed/L1/L2)
        insn(0x79, 3, 1, 0, 0),
        insn(0x79, 4, 1, 8, 0),
        insn(0x0f, 3, 4, 0, 0),
        // *(u64*)[r2 + 0] = r3; *(u64*)[r2 + 8] = r4 (RCE_W_15)
        insn(0x7b, 2, 3, 0, 0),
        insn(0x7b, 2, 4, 8, 0),
        insn(0xbf, 0, 3, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..Default::default()
    };
    let eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // Fixed rodata (non-zero offset 0x120!) -> L1 writable account
    let mut ro = vec![0u8; 32];
    ro[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    ro[8..16].copy_from_slice(&0x0101_0101_0101_0101u64.to_le_bytes());
    let mut l1_dst = vec![0u8; 32];
    let mut l1_dst_lazy = vec![0u8; 32];
    let ro_va = 0x1_0000_0120u64;
    let dst_va = 0x4_0010_0000u64;

    let (ec_e, r0_e, cu_e, _) = run_prog(&eager, &text, 100, ro_va, dst_va, &[(ro_va, &mut ro, false), (dst_va, &mut l1_dst, true)]);
    let (ec_l, r0_l, cu_l, _) = run_prog(&lazy, &text, 100, ro_va, dst_va, &[(ro_va, &mut ro, false), (dst_va, &mut l1_dst_lazy, true)]);
    assert_eq!(ec_e, SbpfExitCode::Ok);
    assert_eq!(ec_l, SbpfExitCode::Ok);
    assert_eq!(r0_e, 0x1223_3445_5667_7889);
    assert_eq!(r0_e, r0_l);
    assert_eq!(cu_e, 93);
    assert_eq!(cu_e, cu_l);
    assert_eq!(l1_dst, l1_dst_lazy);

    // Adversarial wrap-below-vaddr: r1 = ro_va - 2 MUST trap AccessViolation at pc=0!
    let mut l1_dst2 = vec![0u8; 32];
    let (ec_oob, _, cu_oob, pc_oob) = run_prog(&eager, &text, 100, ro_va - 2, dst_va, &[(ro_va, &mut ro, false), (dst_va, &mut l1_dst2, true)]);
    let (ec_oob_l, _, cu_oob_l, pc_oob_l) = run_prog(&lazy, &text, 100, ro_va - 2, dst_va, &[(ro_va, &mut ro, false), (dst_va, &mut l1_dst2, true)]);
    assert_eq!(ec_oob, SbpfExitCode::AccessViolation);
    assert_eq!(ec_oob_l, SbpfExitCode::AccessViolation);
    assert_eq!(pc_oob, 0);
    assert_eq!(pc_oob_l, 0);
    assert_eq!(cu_oob, cu_oob_l);

    // Colliding L1 bucket -> falls back cleanly to L2 small_tlb!
    let mut l1_a = vec![0u8; 32];
    let mut l2_b = vec![0u8; 32];
    l2_b[0..8].copy_from_slice(&42u64.to_le_bytes());
    l2_b[8..16].copy_from_slice(&58u64.to_le_bytes());
    let va_a = 0x4_0010_0000u64;
    let va_b = 0x4_0010_0200u64; // same L1 bucket as va_a, distinct L2 bucket!
    assert_eq!(tlb_bucket(va_a), tlb_bucket(va_b));
    assert_ne!(small_tlb_bucket(va_a), small_tlb_bucket(va_b));
    let (ec_l2, r0_l2, _, _) = run_prog(&eager, &text, 100, va_b, va_a, &[(va_a, &mut l1_a, true), (va_b, &mut l2_b, false)]);
    assert_eq!(ec_l2, SbpfExitCode::Ok);
    assert_eq!(r0_l2, 100);
    assert_eq!(u64::from_le_bytes(l1_a[0..8].try_into().unwrap()), 100);
}

#[test]
fn test_r24b_extended_specialized_rce_spans_including_4095() {
    // Exercise Pass 24B newly specialized spans:
    // - RCE_R_42 (span=43): *(u8*)[r1+0] + *(u8*)[r1+42]
    // - RCE_W_51 (span=52): *(u32*)[r2+0] = r3; *(u32*)[r2+48] = r4
    // - RCE_R_4095 (span=4096): *(u8*)[r1+0] + *(u8*)[r1+4095]
    // Interleaved with stack accesses to verify `Rcx = host_r10` is preserved!
    let text = assemble(&[
        // Prime Rcx = host_r10
        insn(0x7b, 10, 1, -16, 0),
        // RCE_R_4095 (span=4096): load byte 0 and byte 4095 from r1
        insn(0x71, 3, 1, 0, 0),
        insn(0x71, 4, 1, 4095, 0),
        insn(0x0f, 3, 4, 0, 0),
        // Stack access right after RCE_R_4095 (relies on preserved Rcx!)
        insn(0x7b, 10, 3, -24, 0),
        // RCE_R_42 (span=43): load byte 0 and byte 42 from r1
        insn(0x71, 5, 1, 0, 0),
        insn(0x71, 6, 1, 42, 0),
        insn(0x0f, 5, 6, 0, 0),
        // RCE_W_51 (span=52): store u32 at [r2+0] and [r2+48]
        insn(0x63, 2, 3, 0, 0),
        insn(0x63, 2, 5, 48, 0),
        // Reload stack slot written earlier to verify stack integrity
        insn(0x79, 0, 10, -24, 0),
        insn(0x0f, 0, 5, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..Default::default()
    };
    let eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut src_ok = vec![0u8; 4096];
    src_ok[0] = 10;
    src_ok[42] = 20;
    src_ok[4095] = 30;
    let mut dst_e = vec![0u8; 52];
    let mut dst_l = vec![0u8; 52];
    let src_va = 0x4_0010_0000u64;
    let dst_va = 0x4_0020_0000u64;

    let (ec_e, r0_e, cu_e, _) = run_prog(&eager, &text, 100, src_va, dst_va, &[(src_va, &mut src_ok, false), (dst_va, &mut dst_e, true)]);
    let (ec_l, r0_l, cu_l, _) = run_prog(&lazy, &text, 100, src_va, dst_va, &[(src_va, &mut src_ok, false), (dst_va, &mut dst_l, true)]);
    assert_eq!(ec_e, SbpfExitCode::Ok);
    assert_eq!(ec_l, SbpfExitCode::Ok);
    // r3 = 10 + 30 = 40, r5 = 10 + 20 = 30, r0 = 40 + 30 = 70
    assert_eq!(r0_e, 70);
    assert_eq!(r0_e, r0_l);
    assert_eq!(cu_e, 87);
    assert_eq!(cu_e, cu_l);
    assert_eq!(dst_e, dst_l);
    assert_eq!(u32::from_le_bytes(dst_e[0..4].try_into().unwrap()), 40);
    assert_eq!(u32::from_le_bytes(dst_e[48..52].try_into().unwrap()), 30);

    // Exact 1-byte-short OOB on 4096-byte span (buf len = 4095 -> byte 4095 MUST fault at pc=2!)
    let mut src_short = vec![0u8; 4095];
    src_short[0] = 10;
    let mut dst_short = vec![0u8; 52];
    let (ec_oob, _, cu_oob, pc_oob) = run_prog(&eager, &text, 100, src_va, dst_va, &[(src_va, &mut src_short, false), (dst_va, &mut dst_short, true)]);
    let (ec_oob_l, _, cu_oob_l, pc_oob_l) = run_prog(&lazy, &text, 100, src_va, dst_va, &[(src_va, &mut src_short, false), (dst_va, &mut dst_short, true)]);
    assert_eq!(ec_oob, SbpfExitCode::AccessViolation);
    assert_eq!(ec_oob_l, SbpfExitCode::AccessViolation);
    assert_eq!(pc_oob, 2);
    assert_eq!(pc_oob_l, 2);
    assert_eq!(cu_oob, cu_oob_l);

    // Exact 1-byte-short OOB on 52-byte write span (buf len = 51 -> store at +48 width 4 MUST fault at pc=9!)
    let mut dst_short_w = vec![0u8; 51];
    let (ec_woob, _, cu_woob, pc_woob) = run_prog(&eager, &text, 100, src_va, dst_va, &[(src_va, &mut src_ok, false), (dst_va, &mut dst_short_w, true)]);
    let (ec_woob_l, _, cu_woob_l, pc_woob_l) = run_prog(&lazy, &text, 100, src_va, dst_va, &[(src_va, &mut src_ok, false), (dst_va, &mut dst_short_w, true)]);
    assert_eq!(ec_woob, SbpfExitCode::AccessViolation);
    assert_eq!(ec_woob_l, SbpfExitCode::AccessViolation);
    assert_eq!(pc_woob, 9);
    assert_eq!(pc_woob_l, 9);
    assert_eq!(cu_woob, cu_woob_l);
}

#[test]
fn test_r24c_two_base_rce_rcx_save_hit_and_deopt_parity() {
    // 2-base RCE at block entry (`!rcx_is_host_r10`!) where BOTH bases use specialized spans:
    // base0 = r1 (RCE_R_31: 4 qwords), base1 = r2 (RCE_W_31: 4 qwords), triggering Pass 24C
    // `mov rcx, rax; call RCE_R_31; mov rdx, rcx` (0 stack push/pop, 0 pop in cold deopt!).
    let text = assemble(&[
        insn(0x79, 3, 1, 0, 0),
        insn(0x7b, 2, 3, 0, 0),
        insn(0x79, 4, 1, 8, 0),
        insn(0x7b, 2, 4, 8, 0),
        insn(0x79, 5, 1, 16, 0),
        insn(0x7b, 2, 5, 16, 0),
        insn(0x79, 6, 1, 24, 0),
        insn(0x7b, 2, 6, 24, 0),
        insn(0x0f, 3, 4, 0, 0),
        insn(0x0f, 3, 5, 0, 0),
        insn(0x0f, 3, 6, 0, 0),
        insn(0xbf, 0, 3, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..Default::default()
    };
    let eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut src = vec![0u8; 32];
    for i in 0..4u64 {
        src[(i * 8) as usize..((i + 1) * 8) as usize].copy_from_slice(&((i + 1) * 10).to_le_bytes());
    }
    let mut dst_e = vec![0u8; 32];
    let mut dst_l = vec![0u8; 32];
    let s_va = 0x4_0010_0000u64;
    let d_va = 0x4_0020_0000u64;

    // 1. Both bases hit
    let (ec_e, r0_e, cu_e, _) = run_prog(&eager, &text, 100, s_va, d_va, &[(s_va, &mut src, false), (d_va, &mut dst_e, true)]);
    let (ec_l, r0_l, cu_l, _) = run_prog(&lazy, &text, 100, s_va, d_va, &[(s_va, &mut src, false), (d_va, &mut dst_l, true)]);
    assert_eq!(ec_e, SbpfExitCode::Ok);
    assert_eq!(ec_l, SbpfExitCode::Ok);
    assert_eq!(r0_e, 100);
    assert_eq!(r0_e, r0_l);
    assert_eq!(cu_e, 87);
    assert_eq!(cu_e, cu_l);
    assert_eq!(dst_e, src);
    assert_eq!(dst_l, src);

    // 2. Base 1 (r1, checked SECOND while base_r2 host ptr lives in Rcx!) fails OOB ->
    //    must deopt cleanly with 0 stack pop and fault at pc=6 (`[r1+24]`), AFTER writing [r2+0..24]!
    let mut src_24 = src[0..24].to_vec();
    let mut dst_de = vec![0u8; 32];
    let mut dst_dl = vec![0u8; 32];
    let (ec_de, _, cu_de, pc_de) = run_prog(&eager, &text, 100, s_va, d_va, &[(s_va, &mut src_24, false), (d_va, &mut dst_de, true)]);
    let (ec_dl, _, cu_dl, pc_dl) = run_prog(&lazy, &text, 100, s_va, d_va, &[(s_va, &mut src_24, false), (d_va, &mut dst_dl, true)]);
    assert_eq!(ec_de, SbpfExitCode::AccessViolation);
    assert_eq!(ec_dl, SbpfExitCode::AccessViolation);
    assert_eq!(pc_de, 6);
    assert_eq!(pc_dl, 6);
    assert_eq!(cu_de, cu_dl);
    assert_eq!(dst_de[0..24], src[0..24]);
    assert_eq!(dst_de, dst_dl);

    // 3. Base 2 (r2, checked FIRST!) is RO -> must fault at pc=1 (`[r2+0]` store)!
    let mut dst_ro = vec![0u8; 32];
    let (ec_ro_e, _, cu_ro_e, pc_ro_e) = run_prog(&eager, &text, 100, s_va, d_va, &[(s_va, &mut src, false), (d_va, &mut dst_ro, false)]);
    let (ec_ro_l, _, cu_ro_l, pc_ro_l) = run_prog(&lazy, &text, 100, s_va, d_va, &[(s_va, &mut src, false), (d_va, &mut dst_ro, false)]);
    assert_eq!(ec_ro_e, SbpfExitCode::AccessViolation);
    assert_eq!(ec_ro_l, SbpfExitCode::AccessViolation);
    assert_eq!(pc_ro_e, 1);
    assert_eq!(pc_ro_l, 1);
    assert_eq!(cu_ro_e, cu_ro_l);
}
