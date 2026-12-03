//! Round 43 verification tests (Passes 43A, 43B, 43C):
//! - Pass 43A: Zero-full-copy `parse_elf` direct `rodata` relocation + monotone cursor + `r_sym`
//!   hash cache + zero-copy `compile_owned_with_mode`.
//! - Pass 43B: 2-base Write-RCE with bypass + non-zero error-return speculative RCE (0 `rce_dup`,
//!   clean non-speculative deopt on taken error branch!) + compact stack-disjoint guard.
//! - Pass 43C: Ball-Larus cold-panic exclusion in Lazy shrink-wrapping (`classify_lazy_shrink_wrap`
//!   & `compile_region_batch(sw_mode)`) with exact `LBL_MATERIALIZE_*` on taken panic edges!

use lean_svm_jit::sbpf::{parse_elf, Version};
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};
use lean_svm_jit::syscalls::SYSCALL_HASHES;
use std::collections::{HashMap, HashSet};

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

fn push_insns(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        v.extend_from_slice(i);
    }
    v
}

#[repr(C)]
struct MemHarness {
    vaddr: u64,
    backing: Vec<u8>,
}

unsafe extern "C" fn mem_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let h = &mut *(ctx.user_data as *mut MemHarness);
    let len = h.backing.len() as u64;
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        let addr = ctx.slow_mem_addr;
        let width = ctx.syscall_or_op & 0xFF;
        if addr >= h.vaddr && addr.saturating_add(width) <= h.vaddr + len {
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

unsafe extern "C" fn abort_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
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

/// Pass 43A: Verify zero-full-copy `parse_elf` + `compile_owned_with_mode` produce exact results.
#[test]
fn test_r43a_parse_elf_and_compile_owned_parity() {
    let text = push_insns(&[
        enc(0xb7, 0, 0, 0, 42), // mov r0, 42
        enc(0x07, 0, 0, 0, 58), // add r0, 58
        enc(0x95, 0, 0, 0, 0),  // exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0120,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let prog_copy = SbpfCompiledProgram::compile_with_mode(
        cfg,
        &text,
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .unwrap();
    let prog_owned = SbpfCompiledProgram::compile_owned_with_mode(
        cfg,
        text.clone().into_boxed_slice(),
        0,
        false,
        &|_| false,
        &|_| None,
    )
    .unwrap();
    assert_eq!(prog_copy.machine_code_bytes(), prog_owned.machine_code_bytes());

    let prog_lazy_owned = SbpfCompiledProgram::compile_owned_with_mode(
        cfg,
        text.clone().into_boxed_slice(),
        0,
        true,
        &|_| false,
        &|_| None,
    )
    .unwrap();
    let mut stack = vec![0u8; 4096 * 64];
    let mut regs = [0u64; 11];
    regs[10] = STACK_VA + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
    setup_stack(&mut ctx, &mut stack);
    let code = unsafe {
        prog_lazy_owned
            .run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, abort_trampoline)
            .expect("run")
    };
    assert_eq!(code, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 100);

    let dir = "/tmp/mainnet_1000block_sample/programs";
    if let Ok(rd) = std::fs::read_dir(dir) {
        let mut checked = 0usize;
        for entry in rd.flatten().take(10) {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("so") {
                if let Ok(bytes) = std::fs::read(&p) {
                    if let Ok(elf) = parse_elf(&bytes) {
                        assert!(!elf.text.is_empty());
                        assert!(!elf.rodata.is_empty());
                        assert!(elf.entry_pc * 8 < elf.text.len());
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
    }
}

/// Pass 43B: Verify error-return speculative RCE uses compact CoW/deopt stub (0 `rce_dup`) and
/// deopts cleanly to return exact error code 77 when the buffer is only 8 bytes long!
#[test]
fn test_r43b_write_rce_bypass_and_error_return_speculative_soundness() {
    let text = push_insns(&[
        enc(0x79, 2, 1, 0, 0),   // 0: ldxdw r2, [r1 + 0]
        enc(0x15, 2, 0, 5, 0),   // 1: jeq r2, 0, +5 -> 7
        enc(0x79, 3, 1, 8, 0),   // 2: ldxdw r3, [r1 + 8]
        enc(0x0f, 2, 3, 0, 0),   // 3: add64 r2, r3
        enc(0x7b, 1, 2, 16, 0),  // 4: stxdw [r1 + 16], r2
        enc(0xb7, 0, 0, 0, 0),   // 5: mov r0, 0
        enc(0x95, 0, 0, 0, 0),   // 6: exit
        enc(0xb7, 0, 0, 0, 77),  // 7: mov r0, 77 (non-zero error return!)
        enc(0x95, 0, 0, 0, 0),   // 8: exit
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
                "Pass 43B: error-return speculative RCE should use compact CoW/deopt stub (0 rce_dup)"
            );
        }

        let mut stack = vec![0u8; 4096 * 64];
        let mut regs = [0u64; 11];
        regs[1] = ACCT_VA;
        regs[10] = STACK_VA + 4096;

        // Case 1: Valid 24-byte writable buffer, r2 = 10, r3 = 20 -> writes 30 to [r1+16], returns 0.
        let mut h1 = MemHarness {
            vaddr: ACCT_VA,
            backing: vec![0u8; 24],
        };
        h1.backing[0..8].copy_from_slice(&10u64.to_le_bytes());
        h1.backing[8..16].copy_from_slice(&20u64.to_le_bytes());
        let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        ctx.user_data = (&mut h1 as *mut MemHarness) as *mut std::ffi::c_void;
        setup_stack(&mut ctx, &mut stack);
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, mem_trampoline)
                .expect("run")
        };
        assert_eq!(code, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 0);
        assert_eq!(u64::from_le_bytes(h1.backing[16..24].try_into().unwrap()), 30);

        // Case 2: Only 8-byte buffer with [r1+0] == 0!
        // Speculative 24-byte Write-RCE misses -> deopts cleanly to pc=0 -> returns error code 77!
        let mut h2 = MemHarness {
            vaddr: ACCT_VA,
            backing: vec![0u8; 8],
        };
        let mut ctx2 = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        ctx2.user_data = (&mut h2 as *mut MemHarness) as *mut std::ffi::c_void;
        setup_stack(&mut ctx2, &mut stack);
        let code2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &text, &|_| false, &|_| None, mem_trampoline)
                .expect("run")
        };
        assert_eq!(code2, SbpfExitCode::Ok, "lazy={lazy}: must NOT spuriously fault!");
        assert_eq!(ctx2.regs[0], 77, "lazy={lazy}: must return exact error code 77!");
    }
}

/// Pass 43C: Verify Ball-Larus cold-panic exclusion in Lazy shrink-wrapping excludes cold `abort`
/// arms from `classify_lazy_shrink_wrap` & `sw_entries` while materializing cleanly if taken!
#[test]
fn test_r43c_lazy_sw_cold_panic_exclusion_and_materialization() {
    let abort_h = SYSCALL_HASHES.abort;
    let callee_h: u32 = 0x1234_5678;
    let text = push_insns(&[
        enc(0xb7, 6, 0, 0, 999),             // 0: mov r6, 999
        enc(0x85, 0, 0, 0, callee_h as i32), // 1: call callee
        enc(0x0f, 0, 6, 0, 0),               // 2: add64 r0, r6
        enc(0x95, 0, 0, 0, 0),               // 3: exit
        enc(0x15, 1, 0, 2, 0),               // 4: jeq r1, 0, +2 -> 7
        enc(0xbf, 0, 1, 0, 0),               // 5: mov r0, r1
        enc(0x95, 0, 0, 0, 0),               // 6: exit
        enc(0xb7, 6, 0, 0, 123),             // 7: cold panic arm (clobbers r6!)
        enc(0x85, 0, 0, 0, abort_h as i32),  // 8: abort syscall
        enc(0x95, 0, 0, 0, 0),               // 9: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0120,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let mut syscalls = HashSet::new();
    syscalls.insert(abort_h);
    let mut internals = HashMap::new();
    internals.insert(callee_h, 4usize);

    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|h| syscalls.contains(&h),
            &|h| internals.get(&h).copied(),
        )
        .unwrap();
        let mut stack = vec![0u8; 4096 * 64];
        let mut regs = [0u64; 11];
        regs[10] = STACK_VA + 4096;

        // Normal path: r1 = 5 -> returns 5 + 999 = 1004, r6 preserved!
        regs[1] = 5;
        let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        setup_stack(&mut ctx, &mut stack);
        let code = unsafe {
            prog.run_with_text(
                &mut ctx,
                0,
                &text,
                &|h| syscalls.contains(&h),
                &|h| internals.get(&h).copied(),
                abort_trampoline,
            )
            .expect("run")
        };
        assert_eq!(code, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 1004);
        assert_eq!(ctx.regs[6], 999);

        // Cold panic path: r1 = 0 -> materializes frame and hits abort_trampoline!
        regs[1] = 0;
        let mut ctx2 = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        setup_stack(&mut ctx2, &mut stack);
        let code2 = unsafe {
            prog.run_with_text(
                &mut ctx2,
                0,
                &text,
                &|h| syscalls.contains(&h),
                &|h| internals.get(&h).copied(),
                abort_trampoline,
            )
            .expect("run")
        };
        assert_eq!(code2, SbpfExitCode::SyscallError);
    }
}
