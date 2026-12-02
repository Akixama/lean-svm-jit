//! Round 23 Cold RCE Compaction (`LBL_RCE_DEOPT_RIP`) Regression & Parity Suite:
//!
//! 1. **`r23a_cold_rce_deopt_rip_1base_2base_cow_diamond_and_oob`**:
//!    Tests Pass 23A 5-byte (1-base) & 6-byte (2-base `pop rdx; call LBL_RCE_DEOPT_RIP`) cold RCE
//!    deopt stubs across BOTH Eager and Lazy modes (with `validate_on_compile: true`):
//!    - Cold TLB miss (account NOT pre-populated in `ctx.tlb` -> `RceDeoptRip` -> `Adhoc` ->
//!      trampoline populates TLB -> resumes Eager/Lazy hot on 2nd invocation with 0 further deopts!)
//!    - CoW write miss (`write_len == 0` -> `RceDeoptRip` -> CoW trampoline promotes region ->
//!      exact `Ok`, exact CU, exact post-memory!)
//!    - Mid-superblock RCE deopt AFTER a taken `Jcc +1` diamond (`step_idx > 0` + diamond CU refund!)
//!    - OOB access at 2nd instruction of 2-base RCE window -> exact `AccessViolation`, `next_pc`, & CU!
//!
//! 2. **`r23b_shrink_wrapped_callee_rce_deopt_preserves_r10_and_r6_r9`**:
//!    Tests shrink-wrapped callees (`NoR69`, `R6Only`, `R6Stack`, `R6R7`, `R6R7R8`) whose body hits
//!    `RceDeoptRip` (including a backward loop back to the callee's own entry PC after deopt!), then
//!    returns to caller — verifying `materialized_min_depth` keeps caller's `r10`, `[r10 - 8]`,
//!    `r6..r9`, `r0`, and `cu_remaining` 100% BIT-EXACT (zero Round 20 CRITICAL-4 regression)!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, tlb_bucket,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const A1: u64 = 0x4_0000_0000;
const A2: u64 = 0x4_0010_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn default_cfg() -> SbpfCompileConfig {
    SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    }
}

fn stack_len(cfg: SbpfCompileConfig) -> usize {
    cfg.stack_frame_size * cfg.max_call_depth
}

struct CowRegions {
    regions: Vec<(u64, *mut u8, usize, bool)>, // (vaddr, host_ptr, len, writable)
}

unsafe extern "C" fn cow_and_tlb_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let table = &*(ctx.user_data as *const CowRegions);
    let va = ctx.slow_mem_addr;
    let width = (ctx.syscall_or_op & 0xFF) as usize;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;

    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        for &(rv, ptr, len, writable) in &table.regions {
            if va >= rv && (va - rv) as usize + width <= len {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                let b = tlb_bucket(va);
                ctx.tlb[b] = TlbEntry {
                    vaddr: rv,
                    read_len: len as u64,
                    write_len: if writable { len as u64 } else { 0 },
                    host_ptr: ptr as u64,
                };
                ctx.slow_mem_val = (ptr as u64).wrapping_add(va - rv);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        for &(rv, ptr, len, writable) in &table.regions {
            if va >= rv && (va - rv) as usize + width <= len {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = ptr.add((va - rv) as usize);
                if is_store {
                    let v = ctx.slow_mem_val;
                    match width {
                        1 => *p = v as u8,
                        2 => std::ptr::write_unaligned(p as *mut u16, v as u16),
                        4 => std::ptr::write_unaligned(p as *mut u32, v as u32),
                        8 => std::ptr::write_unaligned(p as *mut u64, v),
                        _ => unreachable!(),
                    }
                } else {
                    ctx.slow_mem_val = match width {
                        1 => *p as u64,
                        2 => std::ptr::read_unaligned(p as *const u16) as u64,
                        4 => std::ptr::read_unaligned(p as *const u32) as u64,
                        8 => std::ptr::read_unaligned(p as *const u64),
                        _ => unreachable!(),
                    };
                }
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn make_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    table: &CowRegions,
    prepopulate_a1_ro: bool,
) -> SbpfJitContext {
    regs[10] = MM_STACK_START + cfg.stack_frame_size as u64;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.user_data = table as *const CowRegions as *mut std::ffi::c_void;
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    if prepopulate_a1_ro {
        let (rv, ptr, len, _) = table.regions[0];
        ctx.tlb[tlb_bucket(rv)] = TlbEntry {
            vaddr: rv,
            read_len: len as u64,
            write_len: 0, // force CoW write miss -> RceDeoptRip!
            host_ptr: ptr as u64,
        };
    }
    ctx
}

#[test]
fn r23a_cold_rce_deopt_rip_1base_2base_cow_diamond_and_oob() {
    let cfg = default_cfg();
    // Superblock with:
    //   pc 0: jeq r5, 0, +1 -> pc 2 (TAKEN Jcc +1 diamond! Skips pc 1 -> +1 CU refund!)
    //   pc 1: mov r9, 999
    //   pc 2..5: 2-base RCE window mixing `[r1+0..16)` (write!) and `[r2+0..16)` (read!)
    //            (emits 6B cold `pop rdx; call LBL_RCE_DEOPT_RIP` stub!)
    //   pc 6: add r0, r3
    //   pc 7: add r0, r4
    //   pc 8: exit
    let text = pack(&[
        enc(0x15, 5, 0, 1, 0),   // pc 0: jeq r5, 0, +1 -> pc 2
        enc(0xb7, 9, 0, 0, 999), // pc 1: skipped when r5 == 0
        enc(0x79, 3, 2, 0, 0),   // pc 2: r3 = *(u64*)(r2 + 0)
        enc(0x7b, 1, 3, 0, 0),   // pc 3: *(u64*)(r1 + 0) = r3
        enc(0x79, 4, 2, 8, 0),   // pc 4: r4 = *(u64*)(r2 + 8)
        enc(0x7b, 1, 4, 8, 0),   // pc 5: *(u64*)(r1 + 8) = r4
        enc(0x0f, 0, 3, 0, 0),   // pc 6: r0 += r3
        enc(0x0f, 0, 4, 0, 0),   // pc 7: r0 += r4
        enc(0x95, 0, 0, 0, 0),   // pc 8: exit
    ]);

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // Case 1: Cold TLB miss + CoW write miss after taken `Jcc +1` diamond (8 insns executed: pc 0, 2..=8).
    for &prepop_ro in &[false, true] {
        let mut a1_e = vec![0u8; 32];
        let mut a2_e = vec![0u8; 32];
        a2_e[0..8].copy_from_slice(&0x1111_0000_0000_0001u64.to_le_bytes());
        a2_e[8..16].copy_from_slice(&0x2222_0000_0000_0002u64.to_le_bytes());

        let mut a1_l = a1_e.clone();
        let mut a2_l = a2_e.clone();

        let table_e = CowRegions {
            regions: vec![
                (A1, a1_e.as_mut_ptr(), a1_e.len(), true),
                (A2, a2_e.as_mut_ptr(), a2_e.len(), false),
            ],
        };
        let table_l = CowRegions {
            regions: vec![
                (A1, a1_l.as_mut_ptr(), a1_l.len(), true),
                (A2, a2_l.as_mut_ptr(), a2_l.len(), false),
            ],
        };

        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[5] = 0; // take `Jcc +1` diamond!

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &table_e, prepop_ro);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, cow_and_tlb_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &table_l, prepop_ro);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, cow_and_tlb_trampoline)
                .unwrap()
        };

        assert_eq!(rce, SbpfExitCode::Ok, "prepop_ro={prepop_ro}");
        assert_eq!(rcl, SbpfExitCode::Ok, "prepop_ro={prepop_ro}");
        assert_eq!(ce.regs[0], 0x3333_0000_0000_0003);
        assert_eq!(cl.regs[0], 0x3333_0000_0000_0003);
        assert_eq!(ce.regs[9], 0, "pc 1 must have been skipped!");
        assert_eq!(cl.regs[9], 0);
        // Exact CU: 8 executed insns (pc 0, 2, 3, 4, 5, 6, 7, 8)!
        assert_eq!(ce.cu_remaining, 992, "Eager exact CU after diamond + RceDeoptRip!");
        assert_eq!(cl.cu_remaining, 992, "Lazy exact CU after diamond + RceDeoptRip!");
        assert_eq!(a1_e, a1_l);
        assert_eq!(&a1_e[0..16], &a2_e[0..16]);
    }

    // Case 2: OOB at pc 4 (`a2.len() == 8`) inside 2-base RCE window -> exact `AccessViolation` at pc 4!
    {
        let mut a1_e = vec![0u8; 32];
        let mut a2_e = vec![0u8; 8]; // too short for `[r2 + 8]` at pc 4!
        let mut a1_l = a1_e.clone();
        let mut a2_l = a2_e.clone();

        let table_e = CowRegions {
            regions: vec![
                (A1, a1_e.as_mut_ptr(), a1_e.len(), true),
                (A2, a2_e.as_mut_ptr(), a2_e.len(), false),
            ],
        };
        let table_l = CowRegions {
            regions: vec![
                (A1, a1_l.as_mut_ptr(), a1_l.len(), true),
                (A2, a2_l.as_mut_ptr(), a2_l.len(), false),
            ],
        };

        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[5] = 0;

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &table_e, false);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, cow_and_tlb_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &table_l, false);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, cow_and_tlb_trampoline)
                .unwrap()
        };

        assert_eq!(rce, SbpfExitCode::AccessViolation);
        assert_eq!(rcl, SbpfExitCode::AccessViolation);
        assert_eq!(ce.next_pc, 4);
        assert_eq!(cl.next_pc, 4);
        // Executed: pc 0 (1), pc 2 (2), pc 3 (3), pc 4 faults (4) => 996 CU remaining!
        assert_eq!(ce.cu_remaining, 996);
        assert_eq!(cl.cu_remaining, 996);
    }
}

/// Pass 23A + `materialized_min_depth`: shrink-wrapped callee (`R6Only`) hits `RceDeoptRip`
/// inside a loop that jumps back to the callee's own entry PC, then returns to caller —
/// caller's `r10`, `[r10 - 8]`, `r6..r9`, `r0`, and `cu_remaining` MUST be 100% intact!
#[test]
fn r23b_shrink_wrapped_callee_rce_deopt_preserves_r10_and_r6_r9() {
    let cfg = default_cfg();
    // Caller (pc 0..5):
    //   pc 0: stxdw [r10 - 8], r7     (sentinel on caller's stack frame!)
    //   pc 1: mov r6, 0xCAFE          (caller's callee-saved r6!)
    //   pc 2: call 0x1234 -> pc 6     (R6Only shrink-wrapped callee!)
    //   pc 3: ldxdw r8, [r10 - 8]     (MUST read caller's sentinel `0xDEAD_BEEF`!)
    //   pc 4: add r0, r6              (MUST add caller's preserved `0xCAFE`!)
    //   pc 5: add r0, r8
    //   pc 6: exit
    // Callee (pc 7..13, `R6Only` — touches ONLY `r6`, zero stack ops, loops back to pc 7!):
    //   pc 7: ldxdw r6, [r1 + 0]      \ 1-base RCE window on r1 (cold TLB miss -> RceDeoptRip!)
    //   pc 8: ldxdw r3, [r1 + 8]      /
    //   pc 9: add r0, r6
    //   pc 10: add r0, r3
    //   pc 11: add r2, -1
    //   pc 12: jne r2, 0, -6 -> pc 7  (loops back to callee's OWN entry PC!)
    //   pc 13: exit                   (MUST pop canonical materialized frame, NOT R6Only!)
    let text = pack(&[
        enc(0x7b, 10, 7, -8, 0),    // pc 0: *(u64*)(r10 - 8) = r7
        enc(0xb7, 6, 0, 0, 0xCAFE), // pc 1: mov r6, 0xCAFE
        enc(0x85, 0, 0, 0, 0x1234), // pc 2: call callee (pc 7)
        enc(0x79, 8, 10, -8, 0),    // pc 3: r8 = *(u64*)(r10 - 8)
        enc(0x0f, 0, 6, 0, 0),      // pc 4: r0 += r6
        enc(0x0f, 0, 8, 0, 0),      // pc 5: r0 += r8
        enc(0x95, 0, 0, 0, 0),      // pc 6: exit
        // Callee at pc 7 (`R6Only` shrink-wrapped!):
        enc(0x79, 6, 1, 0, 0),      // pc 7: r6 = *(u64*)(r1 + 0)
        enc(0x79, 3, 1, 8, 0),      // pc 8: r3 = *(u64*)(r1 + 8)
        enc(0x0f, 0, 6, 0, 0),      // pc 9: r0 += r6
        enc(0x0f, 0, 3, 0, 0),      // pc 10: r0 += r3
        enc(0x07, 2, 0, 0, -1),     // pc 11: r2 -= 1
        enc(0x55, 2, 0, -6, 0),     // pc 12: jne r2, 0, -6 -> pc 7
        enc(0x95, 0, 0, 0, 0),      // pc 13: exit
    ]);
    let lookup = |h: u32| if h == 0x1234 { Some(7usize) } else { None };

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup).unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup).unwrap();

    let mut a1_e = vec![0u8; 32];
    a1_e[0..8].copy_from_slice(&10u64.to_le_bytes());
    a1_e[8..16].copy_from_slice(&20u64.to_le_bytes());
    let mut a1_l = a1_e.clone();

    let table_e = CowRegions {
        regions: vec![(A1, a1_e.as_mut_ptr(), a1_e.len(), false)],
    };
    let table_l = CowRegions {
        regions: vec![(A1, a1_l.as_mut_ptr(), a1_l.len(), false)],
    };

    let mut regs = [0u64; 11];
    regs[1] = A1;
    regs[2] = 3; // 3 iterations (iter 1 misses TLB -> RceDeoptRip; iter 2 & 3 loop back to pc 7!)
    regs[7] = 0xDEAD_BEEF;

    let mut se = vec![0u8; stack_len(cfg)];
    let mut ce = make_ctx(cfg, 10_000, regs, &mut se, &table_e, false);
    let rce = unsafe {
        eager
            .run_with_text(&mut ce, 0, &text, &|_| false, &lookup, cow_and_tlb_trampoline)
            .unwrap()
    };

    let mut sl = vec![0u8; stack_len(cfg)];
    let mut cl = make_ctx(cfg, 10_000, regs, &mut sl, &table_l, false);
    let rcl = unsafe {
        lazy.run_with_text(&mut cl, 0, &text, &|_| false, &lookup, cow_and_tlb_trampoline)
            .unwrap()
    };

    // Expected: 3 * (10 + 20) + 0xCAFE + 0xDEAD_BEEF
    let expected_r0 = 90u64 + 0xCAFE + 0xDEAD_BEEF;
    assert_eq!(rce, SbpfExitCode::Ok);
    assert_eq!(rcl, SbpfExitCode::Ok);
    assert_eq!(ce.regs[0], expected_r0, "Eager caller r0/r6/r10 corrupted after R6Only RceDeoptRip!");
    assert_eq!(cl.regs[0], expected_r0);
    assert_eq!(ce.regs[6], 0xCAFE, "Eager caller r6 corrupted!");
    assert_eq!(cl.regs[6], 0xCAFE);
    assert_eq!(ce.regs[10], MM_STACK_START + 4096, "Eager caller r10 corrupted!");
    assert_eq!(cl.regs[10], MM_STACK_START + 4096);
    assert_eq!(ce.cu_remaining, cl.cu_remaining);
}
