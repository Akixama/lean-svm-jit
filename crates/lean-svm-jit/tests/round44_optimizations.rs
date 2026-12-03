//! Round 44 verification tests (Passes 44A, 44B, 44C):
//! - Pass 44A: Wide-span (`256 <= span <= 2048`) Write-RCE two-step CoW materialize (`width = 1`)
//!   + full-span `LBL_RCE_RESOLVE_{CONST_,}W` re-check -> 0 `rce_dup`, 0 CoW deopts on valid
//!   512B CoW writes, and clean non-speculative deopt on short/OOB accounts!
//! - Pass 44B: Full-64-bit `LDDW` cross-register delta (`0x1_0000_xxxx` `.rodata` pointers!)
//!   including `block_ends_with_call` blocks (`4–7B lea` vs `10B movabs`) with exact `prev_zf`!
//! - Pass 44C: Bounded 2-way conditional-branch liveness in `reg_is_dead_in_sb` (plus `abort` /
//!   `sol_panic_` dead-reg rules) and flag-aware `XorRR32` vs `MovImm32(..., 0)` in `checked_add`!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};
use lean_svm_jit::syscalls::SYSCALL_HASHES;
use std::collections::HashSet;

const STACK_VA: u64 = 0x2_0000_0000;
const ACCT_VA: u64 = 0x4_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn push_lddw(insns: &mut Vec<[u8; 8]>, dst: u8, imm: u64) {
    insns.push(enc(0x18, dst, 0, 0, imm as u32 as i32));
    insns.push(enc(0x00, 0, 0, 0, (imm >> 32) as u32 as i32));
}

fn encode_insns(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        out.extend_from_slice(i);
    }
    out
}

#[repr(C)]
struct CowHarness {
    vaddr: u64,
    backing: Vec<u8>,
    cow_materialized: bool,
    resolve_calls: u32,
}

unsafe extern "C" fn cow_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let h = &mut *(ctx.user_data as *mut CowHarness);
    let len = h.backing.len() as u64;
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        h.resolve_calls += 1;
        let addr = ctx.slow_mem_addr;
        let width = ctx.syscall_or_op & 0xFF;
        if addr >= h.vaddr && addr.saturating_add(width) <= h.vaddr + len {
            h.cow_materialized = true;
            let host_base = h.backing.as_mut_ptr() as u64;
            let bucket = lean_svm_jit::sbpf_jit::tlb_bucket(addr);
            ctx.tlb[bucket] = TlbEntry {
                vaddr: h.vaddr,
                read_len: len,
                write_len: len,
                host_ptr: host_base,
            };
            ctx.slow_mem_val = host_base + (addr - h.vaddr);
            return 0;
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let addr = ctx.slow_mem_addr;
        let op = ctx.syscall_or_op;
        let width = (op & 0xFF) as usize;
        let is_store = (op >> 8) & 1 != 0;
        if addr >= h.vaddr && addr.saturating_add(width as u64) <= h.vaddr + len {
            let off = (addr - h.vaddr) as usize;
            if is_store {
                let v = ctx.slow_mem_val.to_le_bytes();
                h.backing[off..off + width].copy_from_slice(&v[..width]);
            } else {
                let mut v = [0u8; 8];
                v[..width].copy_from_slice(&h.backing[off..off + width]);
                ctx.slow_mem_val = u64::from_le_bytes(v);
            }
            return 0;
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn setup_stack(ctx: &mut SbpfJitContext, stack: &mut [u8]) {
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: STACK_VA,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
}

/// Pass 44A: Wide-span (`520B`) Write-RCE uses two-step CoW materialize + full-span re-check
/// (`0` `rce_dup`, `0` deopts on valid 600B CoW slice, exact `AccessViolation` on 200B slice!).
#[test]
fn test_r44a_wide_write_rce_cow_materialize_and_oob_safety() {
    let text = encode_insns(&[
        enc(0x79, 2, 1, 0, 0),     // 0: ldxdw r2, [r1 + 0]
        enc(0x07, 2, 0, 0, 11),    // 1: add64 r2, 11
        enc(0x7b, 1, 2, 512, 0),   // 2: stxdw [r1 + 512], r2   (span = 520 > 255, <= 2048!)
        enc(0x79, 0, 1, 512, 0),   // 3: ldxdw r0, [r1 + 512]
        enc(0x95, 0, 0, 0, 0),     // 4: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0120,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };

    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        if !lazy {
            assert_eq!(
                prog.code_size_stats().cold_rce_dup_bytes,
                0,
                "Pass 44A: 520B Write-RCE must use compact CoW retry + deopt stub (0 rce_dup!)"
            );
        }

        let mut stack = vec![0u8; 4096 * 64];
        let mut regs = [0u64; 11];
        regs[1] = ACCT_VA;
        regs[10] = STACK_VA + 4096;

        // Case 1: 600B CoW slice (initially read-only in TLB -> triggers wide-span CoW retry with 0 deopts!)
        let mut h1 = CowHarness {
            vaddr: ACCT_VA,
            backing: vec![0u8; 600],
            cow_materialized: false,
            resolve_calls: 0,
        };
        h1.backing[0..8].copy_from_slice(&100u64.to_le_bytes());
        let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        ctx.user_data = (&mut h1 as *mut CowHarness) as *mut std::ffi::c_void;
        setup_stack(&mut ctx, &mut stack);
        let bucket = lean_svm_jit::sbpf_jit::tlb_bucket(ACCT_VA);
        ctx.tlb[bucket] = TlbEntry {
            vaddr: ACCT_VA,
            read_len: 600,
            write_len: 0, // read-only CoW!
            host_ptr: h1.backing.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .expect("run")
        };
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(ctx.regs[0], 111, "lazy={lazy}");
        assert!(h1.cow_materialized, "lazy={lazy}: CoW must materialize!");
        assert_eq!(prog.runtime_telemetry().0, 0, "lazy={lazy}: 0 RCE deopts on valid 520B CoW write!");
        assert_eq!(u64::from_le_bytes(h1.backing[512..520].try_into().unwrap()), 111);

        // Case 2: 200B slice (too small for [r1 + 512]) -> wide-span re-check fails -> clean AccessViolation!
        let mut h2 = CowHarness {
            vaddr: ACCT_VA,
            backing: vec![0u8; 200],
            cow_materialized: false,
            resolve_calls: 0,
        };
        let mut ctx2 = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        ctx2.user_data = (&mut h2 as *mut CowHarness) as *mut std::ffi::c_void;
        setup_stack(&mut ctx2, &mut stack);
        let code2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .expect("run")
        };
        assert_eq!(code2, SbpfExitCode::AccessViolation, "lazy={lazy}: OOB 520B write must fault!");
    }
}

/// Pass 44B: Full-64-bit `LDDW` cross-register delta on `0x1_0000_xxxx` `.rodata` pointers in
/// call-ending blocks (`lea rD, [rK + disp]` vs `movabs`, preserving `prev_zf`!).
#[test]
fn test_r44b_lddw_rodata_pointer_delta_in_call_block() {
    let log_h = SYSCALL_HASHES.sol_log;
    let mut insns = Vec::new();
    push_lddw(&mut insns, 1, 0x1_0001_2000);
    push_lddw(&mut insns, 2, 0x1_0001_2040); // diff = +64 -> 4B `lea rsi, [rdi + 64]`!
    push_lddw(&mut insns, 3, 0x1_0001_2000); // diff = 0 -> 3B `mov r9, rdi`!
    insns.push(enc(0x85, 0, 0, 0, log_h as i32)); // ends with call -> `block_ends_with_call = true`
    insns.push(enc(0x0f, 1, 2, 0, 0)); // r1 += r2
    insns.push(enc(0x0f, 1, 3, 0, 0)); // r1 += r3
    insns.push(enc(0xbf, 0, 1, 0, 0)); // r0 = r1
    insns.push(enc(0x95, 0, 0, 0, 0)); // exit
    let text = encode_insns(&insns);

    let mut syscalls = HashSet::new();
    syscalls.insert(log_h);

    unsafe extern "C" fn noop_log_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        // Verify r1, r2, r3 received the exact 64-bit `.rodata` pointers!
        assert_eq!(ctx.regs[1], 0x1_0001_2000);
        assert_eq!(ctx.regs[2], 0x1_0001_2040);
        assert_eq!(ctx.regs[3], 0x1_0001_2000);
        ctx.regs[0] = 0;
        0
    }

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0120,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };

    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|h| syscalls.contains(&h),
            &|_| None,
        )
        .unwrap();
        let mut stack = vec![0u8; 4096 * 64];
        let mut regs = [0u64; 11];
        regs[10] = STACK_VA + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        setup_stack(&mut ctx, &mut stack);
        let code = unsafe {
            prog.run_with_text(
                &mut ctx,
                0,
                &text,
                &|h| syscalls.contains(&h),
                &|_| None,
                noop_log_trampoline,
            )
            .expect("run")
        };
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(
            ctx.regs[0],
            0x1_0001_2000u64 + 0x1_0001_2040u64 + 0x1_0001_2000u64,
            "lazy={lazy}"
        );
    }
}

/// Pass 44C: 2-way conditional-branch liveness in `reg_is_dead_in_sb` + flag-aware `XorRR32`
/// in `checked_add` bool-branch fusion (verifying BOTH overflow and non-overflow paths!).
#[test]
fn test_r44c_two_way_branch_liveness_and_checked_add_xor_zero() {
    let abort_h = SYSCALL_HASHES.abort;
    // Superblock with `checked_add` followed by an unrelated conditional branch whose taken
    // target overwrites `r5` (and fallthrough also overwrites `r5`) -> `r5` is dead via 2-way liveness!
    //   0: mov r3, r1
    //   1: add64 r3, r2
    //   2: mov r5, 1
    //   3: jlt r3, r1, +1
    //   4: mov r5, 0
    //   5: and r5, 1
    //   6: jne r5, 0, +6  -> 13 (abort!)
    //   7: jeq r4, 0, +2  -> 10 (overwrites r5 = 77)
    //   8: mov r5, 55     (fallthrough overwrites r5 = 55)
    //   9: ja +1          -> 11
    //  10: mov r5, 77
    //  11: add64 r3, r5
    //  12: mov r0, r3; exit (at 12/13 -> shift abort to 14)
    let text = encode_insns(&[
        enc(0xbf, 3, 1, 0, 0),              // 0: mov r3, r1
        enc(0x0f, 3, 2, 0, 0),              // 1: add64 r3, r2
        enc(0xb7, 5, 0, 0, 1),              // 2: mov r5, 1
        enc(0xad, 3, 1, 1, 0),              // 3: jlt r3, r1, +1
        enc(0xb7, 5, 0, 0, 0),              // 4: mov r5, 0
        enc(0x57, 5, 0, 0, 1),              // 5: and64 r5, 1
        enc(0x55, 5, 0, 7, 0),              // 6: jne r5, 0, +7 -> 14 (abort)
        enc(0x15, 4, 0, 2, 0),              // 7: jeq r4, 0, +2 -> 10
        enc(0xb7, 5, 0, 0, 55),             // 8: mov r5, 55
        enc(0x05, 0, 0, 1, 0),              // 9: ja +1 -> 11
        enc(0xb7, 5, 0, 0, 77),             // 10: mov r5, 77
        enc(0x0f, 3, 5, 0, 0),              // 11: add64 r3, r5
        enc(0xbf, 0, 3, 0, 0),              // 12: mov r0, r3
        enc(0x95, 0, 0, 0, 0),              // 13: exit
        enc(0x85, 0, 0, 0, abort_h as i32), // 14: abort
        enc(0x95, 0, 0, 0, 0),              // 15: exit
    ]);
    let mut syscalls = HashSet::new();
    syscalls.insert(abort_h);

    unsafe extern "C" fn abort_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        ctx.exit_code = SbpfExitCode::SyscallError as u32;
        1
    }

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0120,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };

    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|h| syscalls.contains(&h),
            &|_| None,
        )
        .unwrap();
        let mut stack = vec![0u8; 4096 * 64];

        for &(r1, r2, r4, exp_ok, exp_r0) in &[
            (10u64, 20u64, 1u64, true, 85u64),
            (10u64, 20u64, 0u64, true, 107u64),
            (u64::MAX, 1u64, 1u64, false, 0u64),
        ] {
            let mut regs = [0u64; 11];
            regs[1] = r1;
            regs[2] = r2;
            regs[4] = r4;
            regs[10] = STACK_VA + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
            setup_stack(&mut ctx, &mut stack);
            let code = unsafe {
                prog.run_with_text(
                    &mut ctx,
                    0,
                    &text,
                    &|h| syscalls.contains(&h),
                    &|_| None,
                    abort_trampoline,
                )
                .expect("run")
            };
            if exp_ok {
                assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy} r4={r4}");
                assert_eq!(ctx.regs[0], exp_r0, "lazy={lazy} r4={r4}");
            } else {
                assert_eq!(code, SbpfExitCode::SyscallError, "lazy={lazy} overflow must abort!");
            }
        }
    }
}
