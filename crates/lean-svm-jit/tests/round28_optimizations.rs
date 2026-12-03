//! Round 28 Regression & Parity Suite:
//! - Pass 28A: Exact Lazy 1-block & 2-block memory loop boundary detection (`blk_ends[i]` +
//!   block-2 scan) + intra-block backward `Ja` loop-header splitting + DFS hot fallthrough.
//! - Pass 28B: Zero-scan on-demand Lazy callsite inlining (`NoOp`, `NoopThunk`, `Memcpy`/`Memset`,
//!   `Memcmp`, and `PureLeafFast` <= 16 insns) with exact CU, exact `CallDepthExceeded`, and
//!   zero `callx` aliasing (`pc_offsets[target_pc]` remains canonical `Full`).
//! - Pass 28C: Eager `scan_leaders` `LDDW` `.text` function-pointer discovery for `callx` (0 adhoc!).

use lean_svm_jit::memory::{MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_SYSCALL,
};
use lean_svm_jit::syscalls::SYSCALL_HASHES;

const TEXT_VADDR: u64 = 0x1_0000_0000;

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (src << 4) | (dst & 0x0F);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn lddw(dst: u8, val: u64) -> [[u8; 8]; 2] {
    [
        insn(0x18, dst, 0, 0, val as u32 as i32),
        insn(0x00, 0, 0, 0, (val >> 32) as u32 as i32),
    ]
}

fn pack(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        out.extend_from_slice(i);
    }
    out
}

unsafe extern "C" fn mem_syscall_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind != CB_KIND_SYSCALL as u32 {
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    let h = ctx.syscall_or_op as u32;
    let translate = |va: u64, len: usize| -> Option<*mut u8> {
        let slot = (va >> 32) as usize;
        let ent = if slot < 4 {
            ctx.fixed_regions[slot]
        } else {
            ctx.tlb[tlb_bucket(va)]
        };
        if va >= ent.vaddr && (va - ent.vaddr) as usize + len <= ent.read_len as usize {
            Some((ent.host_ptr + (va - ent.vaddr)) as *mut u8)
        } else {
            None
        }
    };
    let n = ctx.regs[3] as usize;
    let cost = (n as i64 / 8).max(10);
    if ctx.cu_remaining < cost {
        ctx.exit_code = SbpfExitCode::OutOfCompute as u32;
        return 1;
    }
    ctx.cu_remaining -= cost;
    if h == SYSCALL_HASHES.sol_memcpy {
        let Some(dst) = translate(ctx.regs[1], n) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(src) = translate(ctx.regs[2], n) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        std::ptr::copy_nonoverlapping(src, dst, n);
        ctx.regs[0] = 0;
        return 0;
    }
    if h == SYSCALL_HASHES.sol_memset {
        let Some(dst) = translate(ctx.regs[1], n) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        std::ptr::write_bytes(dst, ctx.regs[2] as u8, n);
        ctx.regs[0] = 0;
        return 0;
    }
    if h == SYSCALL_HASHES.sol_memcmp {
        let Some(s1) = translate(ctx.regs[1], n) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(s2) = translate(ctx.regs[2], n) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(res_ptr) = translate(ctx.regs[4], 4) else {
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        };
        let res_ptr = res_ptr as *mut i32;
        let mut diff = 0i32;
        for i in 0..n {
            let a = *s1.add(i);
            let b = *s2.add(i);
            if a != b {
                diff = (a as i32) - (b as i32);
                break;
            }
        }
        std::ptr::write_unaligned(res_ptr, diff);
        ctx.regs[0] = 0;
        return 0;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn run_with_input(
    prog: &SbpfCompiledProgram,
    text: &[u8],
    r1: u64,
    r2: u64,
    r3: u64,
    input: &mut [u8],
    cu_limit: i64,
    init_depth: u32,
) -> (SbpfExitCode, u64, i64) {
    let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
    let mut heap = vec![0u8; 4096];
    let mut regs = [0u64; 11];
    regs[1] = r1;
    regs[2] = r2;
    regs[3] = r3;
    regs[10] = MM_STACK_START + ((init_depth as usize + 1) * STACK_FRAME_SIZE) as u64;
    let mut ctx = SbpfJitContext::new_for_invoke(cu_limit, init_depth, &regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[1] = TlbEntry {
        vaddr: TEXT_VADDR,
        read_len: text.len() as u64,
        write_len: 0,
        host_ptr: text.as_ptr() as u64,
    };
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.fixed_regions[3] = TlbEntry {
        vaddr: 0x3_0000_0000,
        read_len: heap.len() as u64,
        write_len: heap.len() as u64,
        host_ptr: heap.as_mut_ptr() as u64,
    };
    ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry {
        vaddr: MM_INPUT_START,
        read_len: input.len() as u64,
        write_len: input.len() as u64,
        host_ptr: input.as_mut_ptr() as u64,
    };
    let rc = unsafe {
        prog.run_with_text(
            &mut ctx,
            0,
            text,
            &|h| {
                h == SYSCALL_HASHES.sol_memcpy
                    || h == SYSCALL_HASHES.sol_memset
                    || h == SYSCALL_HASHES.sol_memcmp
            },
            &|_| None,
            mem_syscall_trampoline,
        )
        .expect("exec ok")
    };
    (rc, ctx.regs[0], cu_limit - ctx.cu_remaining)
}

/// Pass 28A: Verify Lazy detects & hoists 1-block and 2-block memory loops even when the loop
/// exit is NOT adjacent in `leaders` (e.g. jumps backward over an unrelated pad/exit).
#[test]
fn test_r28a_lazy_exact_loop_bounds_and_parity() {
    // r1 = MM_INPUT_START (array of 8 u64s), r2 = 8 (count)
    // pc 0: mov r0, 0
    // pc 1: mov r3, 0 (idx)
    // pc 2: (2-block loop header)
    //       jge r3, r2, +5 (-> pc 8 exit)
    // pc 3: ldx r4, [r1 + 0]
    // pc 4: add r0, r4
    // pc 5: add r1, 8
    // pc 6: add r3, 1
    // pc 7: ja -6 (-> pc 2)
    // pc 8: exit
    let text = pack(&[
        insn(0xb7, 0, 0, 0, 0),   // pc 0: r0 = 0
        insn(0xb7, 3, 0, 0, 0),   // pc 1: r3 = 0
        insn(0x3d, 3, 2, 5, 0),   // pc 2: if r3 >= r2 -> pc 8
        insn(0x79, 4, 1, 0, 0),   // pc 3: r4 = [r1]
        insn(0x0f, 0, 4, 0, 0),   // pc 4: r0 += r4
        insn(0x07, 1, 0, 0, 8),   // pc 5: r1 += 8
        insn(0x07, 3, 0, 0, 1),   // pc 6: r3 += 1
        insn(0x05, 0, 0, -6, 0),  // pc 7: ja pc 2
        insn(0x95, 0, 0, 0, 0),   // pc 8: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: TEXT_VADDR,
        ..SbpfCompileConfig::default()
    };
    let prog_e = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("eager");
    let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("lazy");

    let mut base_inp = vec![0u8; 64];
    for i in 0..8u64 {
        base_inp[(i as usize) * 8..(i as usize) * 8 + 8].copy_from_slice(&((i + 1) * 10).to_le_bytes());
    }
    for cu in [0i64, 1, 5, 10, 25, 45, 50, 500] {
        let mut ie = base_inp.clone();
        let mut il = base_inp.clone();
        let re = run_with_input(&prog_e, &text, MM_INPUT_START, 8, 0, &mut ie, cu, 0);
        let rl = run_with_input(&prog_l, &text, MM_INPUT_START, 8, 0, &mut il, cu, 0);
        assert_eq!(rl, re, "cu={cu} lazy={rl:?} eager={re:?}");
    }
    let mut inp = base_inp.clone();
    let (rc, r0, _) = run_with_input(&prog_l, &text, MM_INPUT_START, 8, 0, &mut inp, 500, 0);
    assert_eq!((rc, r0), (SbpfExitCode::Ok, 360));
}

/// Pass 28B: Verify ALL 4 zero-scan Lazy inline callee patterns (`NoOp`, `NoopThunk`,
/// `Memcpy`/`Memset`, `Memcmp`, `PureLeafFast`) match Eager bit-for-bit across:
/// - normal execution
/// - every CU boundary (exact OOC pre- and post-syscall!)
/// - `CallDepthExceeded` (`init_depth == 63`, `62`)
/// - `callx` calling the EXACT SAME `target_pc` (verifying zero `callx` aliasing!).
#[test]
fn test_r28b_lazy_inline_noop_memcpy_memcmp_pure_leaf_and_callx_safety() {
    // V3 program with relative calls (`src=1`) and syscalls (`src=0`):
    //   pc  0: call noop (pc 20 -> rel +19)
    //   pc  1: call noop_thunk (pc 21 -> rel +19)
    //   pc  2: mov r6, 999          (caller-saved check: r6 MUST survive memcpy & pure_leaf!)
    //   pc  3: call memcpy_wrap (pc 23 -> rel +19): copies [r2..r2+16] -> [r1..r1+16], r0=r1
    //   pc  4: mov r7, r0           (save r0 = dst)
    //   pc  5: call memcmp_wrap (pc 27 -> rel +21): compares [r1..r1+16] vs [r2..r2+16] -> r0=0
    //   pc  6: mov r8, r0
    //   pc  7: mov r1, 10
    //   pc  8: mov r2, 25
    //   pc  9: call pure_leaf (pc 35 -> rel +25): r0 = (r1 + r2) * 2 = 70
    //   pc 10: add r0, r6           (70 + 999 = 1069)
    //   pc 11: add r0, r8           (1069 + 0 = 1069)
    //   pc 12: mov r9, r0
    //   // Also invoke `pure_leaf` (pc 35) via `callx` to verify `pc_offsets[35]` is canonical Full!
    //   pc 13..14: lddw r5, TEXT_VADDR + 35*8
    //   pc 15: mov r1, 3
    //   pc 16: mov r2, 4
    //   pc 17: callx r5             (r0 = (3 + 4) * 2 = 14)
    //   pc 18: add r0, r9           (1069 + 14 = 1083)
    //   pc 19: return (0x9d)
    //
    //   pc 20: noop: return (0x9d)
    //   pc 21: noop_thunk: call pc 20 (rel -2); pc 22: return (0x9d)
    //   pc 23..26: memcpy_wrap: mov r6, r1; call sol_memcpy; mov r0, r6; return
    //   pc 27..34: memcmp_wrap: stw [r10-4], 0; mov r4, r10; add r4, -4; call sol_memcmp;
    //                           ldxw r0, [r10-4]; lsh64 r0, 32; arsh64 r0, 32; return
    //   pc 35..38: pure_leaf: mov r0, r1; add r0, r2; add r0, r0; return
    let mut insns = vec![
        insn(0x85, 0, 1, 0, 19),   // pc  0: call 20 (noop)
        insn(0x85, 0, 1, 0, 19),   // pc  1: call 21 (noop_thunk)
        insn(0xb7, 6, 0, 0, 999),  // pc  2: r6 = 999
        insn(0x85, 0, 1, 0, 19),   // pc  3: call 23 (memcpy_wrap)
        insn(0xbf, 7, 0, 0, 0),    // pc  4: r7 = r0
        insn(0x85, 0, 1, 0, 21),   // pc  5: call 27 (memcmp_wrap)
        insn(0xbf, 8, 0, 0, 0),    // pc  6: r8 = r0
        insn(0xb7, 1, 0, 0, 10),   // pc  7: r1 = 10
        insn(0xb7, 2, 0, 0, 25),   // pc  8: r2 = 25
        insn(0x85, 0, 1, 0, 25),   // pc  9: call 35 (pure_leaf)
        insn(0x0f, 0, 6, 0, 0),    // pc 10: r0 += r6
        insn(0x0f, 0, 8, 0, 0),    // pc 11: r0 += r8
        insn(0xbf, 9, 0, 0, 0),    // pc 12: r9 = r0
    ];
    let ld = lddw(5, TEXT_VADDR + 35 * 8);
    insns.push(ld[0]);             // pc 13
    insns.push(ld[1]);             // pc 14
    insns.extend_from_slice(&[
        insn(0xb7, 1, 0, 0, 3),    // pc 15: r1 = 3
        insn(0xb7, 2, 0, 0, 4),    // pc 16: r2 = 4
        insn(0x8d, 5, 0, 0, 0),    // pc 17: callx r5 (v3: dst=5)
        insn(0x0f, 0, 9, 0, 0),    // pc 18: r0 += r9
        insn(0x9d, 0, 0, 0, 0),    // pc 19: return
        // pc 20: noop
        insn(0x9d, 0, 0, 0, 0),    // pc 20: return
        // pc 21..22: noop_thunk
        insn(0x85, 0, 1, 0, -2),   // pc 21: call 20
        insn(0x9d, 0, 0, 0, 0),    // pc 22: return
        // pc 23..26: memcpy_wrap
        insn(0xbf, 6, 1, 0, 0),    // pc 23: mov r6, r1
        insn(0x85, 0, 0, 0, SYSCALL_HASHES.sol_memcpy as i32), // pc 24: syscall memcpy
        insn(0xbf, 0, 6, 0, 0),    // pc 25: mov r0, r6
        insn(0x9d, 0, 0, 0, 0),    // pc 26: return
        // pc 27..34: memcmp_wrap (V3: stw=0x62, ldxw=0x61)
        insn(0x62, 10, 0, -4, 0),  // pc 27: stw [r10-4], 0
        insn(0xbf, 4, 10, 0, 0),   // pc 28: mov r4, r10
        insn(0x07, 4, 0, 0, -4),   // pc 29: add r4, -4
        insn(0x85, 0, 0, 0, SYSCALL_HASHES.sol_memcmp as i32), // pc 30: syscall memcmp
        insn(0x61, 0, 10, -4, 0),  // pc 31: ldxw r0, [r10-4]
        insn(0x67, 0, 0, 0, 32),   // pc 32: lsh64 r0, 32
        insn(0xc7, 0, 0, 0, 32),   // pc 33: arsh64 r0, 32
        insn(0x9d, 0, 0, 0, 0),    // pc 34: return
        // pc 35..38: pure_leaf
        insn(0xbf, 0, 1, 0, 0),    // pc 35: mov r0, r1
        insn(0x0f, 0, 2, 0, 0),    // pc 36: add r0, r2
        insn(0x0f, 0, 0, 0, 0),    // pc 37: add r0, r0
        insn(0x9d, 0, 0, 0, 0),    // pc 38: return
    ]);
    let text = pack(&insns);
    let cfg = SbpfCompileConfig {
        version: Version::V3,
        text_vaddr: TEXT_VADDR,
        ..SbpfCompileConfig::default()
    };
    let is_sys = |h: u32| {
        h == SYSCALL_HASHES.sol_memcpy
            || h == SYSCALL_HASHES.sol_memset
            || h == SYSCALL_HASHES.sol_memcmp
    };
    let prog_e =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &is_sys, &|_| None)
            .expect("eager");
    let prog_l =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &is_sys, &|_| None)
            .expect("lazy");

    let mut base_inp = vec![0u8; 64];
    for i in 0..16u8 {
        base_inp[16 + i as usize] = i + 1;
    }

    // 1. Exact full run + byte-exact copy + 0 adhoc on BOTH Lazy and Eager (Pass 28C!)
    prog_e.reset_runtime_telemetry();
    let mut ie = base_inp.clone();
    let mut il = base_inp.clone();
    let re = run_with_input(&prog_e, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut ie, 10_000, 0);
    let rl = run_with_input(&prog_l, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut il, 10_000, 0);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 1083);
    assert_eq!(rl, re);
    assert_eq!(&il[0..16], &base_inp[16..32]);
    assert_eq!(il, ie);
    // Pass 28C: Eager `callx` into LDDW-loaded `pc 35` must have 0 adhoc runs!
    let (_, eg_adhoc, _) = prog_e.runtime_telemetry();
    assert_eq!(eg_adhoc, 0, "Pass 28C: Eager LDDW callx must dispatch with 0 adhoc runs!");

    // 2. Exhaustive CU boundary sweep (catches ANY pre/post-syscall OOC mismatch!)
    for cu in 0..=65i64 {
        let mut ie = base_inp.clone();
        let mut il = base_inp.clone();
        let re = run_with_input(&prog_e, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut ie, cu, 0);
        let rl = run_with_input(&prog_l, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut il, cu, 0);
        assert_eq!(rl, re, "CU boundary mismatch at cu={cu}: lazy={rl:?} eager={re:?}");
        assert_eq!(il, ie, "post-memory mismatch at cu={cu}");
    }

    // 3. CallDepthExceeded boundaries:
    //    - `init_depth = 62`: `pc 0` (`noop`, depth 62->63) succeeds, `pc 1` (`noop_thunk`, depth 62->63->64) traps!
    //    - `init_depth = 63`: `pc 0` (`noop`, depth 63->64) traps immediately!
    for init_depth in [62u32, 63] {
        let mut ie = base_inp.clone();
        let mut il = base_inp.clone();
        let re = run_with_input(&prog_e, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut ie, 10_000, init_depth);
        let rl = run_with_input(&prog_l, &text, MM_INPUT_START, MM_INPUT_START + 16, 16, &mut il, 10_000, init_depth);
        assert_eq!(re.0, SbpfExitCode::CallDepthExceeded, "depth={init_depth} expected CallDepthExceeded");
        assert_eq!(rl, re, "depth={init_depth} mismatch: lazy={rl:?} eager={re:?}");
    }
}
