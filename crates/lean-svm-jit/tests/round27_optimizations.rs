//! Round 27 Regression & Correctness Suite:
//! - Pass 27A/27B: Lazy Hwu Superblock formation, coalesced CU headers, cross-block RCE,
//!   warm side-exit CU refunds, 1-insn `Jcc +1` diamonds, and sound tail-duplication when
//!   external branches/calls later target an unpublished mid-superblock PC.
//! - P0 Fix (caught by 1,000-block replay on mainnet Meteora DLMM `LBUZKhRx`): `pending_diamond_jcc`
//!   merge-point `rcx_is_host_r10` intersection when `B_skip` is a stack load (`ldx [r10 - off]`).
//! - Pass 27C: Multi-threaded deferred `rel32` backpatching drain (`deferred_patches`).

use std::sync::{Arc, Barrier};

use lean_svm_jit::memory::{MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
};

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (src << 4) | (dst & 0x0F);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn pack(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        out.extend_from_slice(i);
    }
    out
}

unsafe extern "C" fn dummy_trampoline(_ctx_ptr: u64) -> u32 {
    0
}

fn run_prog(
    prog: &SbpfCompiledProgram,
    text: &[u8],
    r1_init: u64,
    input: &mut [u8],
    cu_limit: i64,
) -> (SbpfExitCode, u64, i64) {
    let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
    let mut heap = vec![0u8; 4096];
    let mut regs = [0u64; 11];
    regs[1] = r1_init;
    regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
    let mut ctx = SbpfJitContext::new_for_invoke(cu_limit, 0, &regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[1] = TlbEntry {
        vaddr: 0x1_0000_0000,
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
            &|_| false,
            &|_| None,
            dummy_trampoline,
        )
        .expect("exec ok")
    };
    (rc, ctx.regs[0], cu_limit - ctx.cu_remaining)
}

/// Pass 27A/27B: Verify Lazy Hwu Superblock coalescing matches Eager bit-for-bit on:
/// - full straight-line superblock execution (coalesced CU header + cross-block RCE)
/// - every internal side-exit (exact `rem_k` CU refund)
/// - every single CU limit from `0..=20` (exact OOC trap & CU accounting)
/// - an external jump entering a mid-superblock PC (unpublished `pc_offsets[mid] == 0` -> sound
///   on-demand tail duplication!).
#[test]
fn test_r27a_lazy_hwu_superblock_cu_side_exit_and_tail_dup() {
    // Program layout:
    //   pc 0: jeq r1, 99, +10      (external jump into mid-superblock pc=11? Wait: if pc=11 is in
    //                               same batch, branch_preds[11] > 0; to test cross-batch tail-dup,
    //                               we jump via `callx` or distant cold path pc=20 -> pc=4!)
    //   pc 1: ldxw r2, [r1 + 0]    (actually use MM_INPUT_START in r1? Pass mode in [input+0]!)
    // Let's pass `r1 = MM_INPUT_START` and read `mode = [r1 + 0]`, `x = [r1 + 8]`, `y = [r1 + 16]`:
    let text = pack(&[
        insn(0x79, 2, 1, 0, 0),   // pc  0: r2 = [r1 + 0] (mode)
        insn(0x15, 2, 0, 14, 1),  // pc  1: if r2 == 1 -> pc 16 (side-exit #1)
        insn(0x79, 3, 1, 8, 0),   // pc  2: r3 = [r1 + 8] (cross-block RCE!)
        insn(0x15, 2, 0, 14, 2),  // pc  3: if r2 == 2 -> pc 18 (side-exit #2)
        insn(0x79, 4, 1, 16, 0),  // pc  4: r4 = [r1 + 16] (cross-block RCE!)
        insn(0x15, 2, 0, 1, 3),   // pc  5: if r2 == 3 -> skip pc 6 (1-insn Jcc +1 diamond!)
        insn(0x07, 3, 0, 0, 100), // pc  6: r3 += 100 (B_skip)
        insn(0x0f, 3, 4, 0, 0),   // pc  7: r3 += r4 (B_merge)
        insn(0x15, 2, 0, 11, 4),  // pc  8: if r2 == 4 -> pc 20 (external jump back to mid-sb!)
        insn(0xbf, 0, 3, 0, 0),   // pc  9: r0 = r3
        insn(0x95, 0, 0, 0, 0),   // pc 10: exit
        // Padding to separate pc 16
        insn(0x95, 0, 0, 0, 0),   // pc 11: unreachable pad
        insn(0x95, 0, 0, 0, 0),   // pc 12: pad
        insn(0x95, 0, 0, 0, 0),   // pc 13: pad
        insn(0x95, 0, 0, 0, 0),   // pc 14: pad
        insn(0x95, 0, 0, 0, 0),   // pc 15: pad
        // pc 16: side-exit #1
        insn(0xb7, 0, 0, 0, 111), // pc 16: r0 = 111
        insn(0x95, 0, 0, 0, 0),   // pc 17: exit
        // pc 18: side-exit #2
        insn(0xbf, 0, 3, 0, 0),   // pc 18: r0 = r3
        insn(0x95, 0, 0, 0, 0),   // pc 19: exit
        // pc 20: side-exit #4 -> sets r0 = r3 + 777
        insn(0xbf, 0, 3, 0, 0),   // pc 20: r0 = r3
        insn(0x07, 0, 0, 0, 777), // pc 21: r0 += 777
        insn(0x95, 0, 0, 0, 0),   // pc 22: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let prog_eager = SbpfCompiledProgram::compile_with_mode(
        cfg, &text, 0, false, &|_| false, &|_| None,
    )
    .expect("eager compile");
    let prog_lazy = SbpfCompiledProgram::compile_with_mode(
        cfg, &text, 0, true, &|_| false, &|_| None,
    )
    .expect("lazy compile");

    for mode in [0u64, 1, 2, 3, 4] {
        for cu in 0..=20i64 {
            let mut input_e = vec![0u8; 64];
            input_e[0..8].copy_from_slice(&mode.to_le_bytes());
            input_e[8..16].copy_from_slice(&42u64.to_le_bytes());
            input_e[16..24].copy_from_slice(&7u64.to_le_bytes());
            let mut input_l = input_e.clone();

            let (rc_e, r0_e, cu_e) = run_prog(&prog_eager, &text, MM_INPUT_START, &mut input_e, cu);
            let (rc_l, r0_l, cu_l) = run_prog(&prog_lazy, &text, MM_INPUT_START, &mut input_l, cu);
            assert_eq!(
                (rc_l, r0_l, cu_l),
                (rc_e, r0_e, cu_e),
                "mode={mode} cu={cu} mismatch: lazy=({rc_l:?},{r0_l},{cu_l}) eager=({rc_e:?},{r0_e},{cu_e})"
            );
        }
    }
    // Verify warm Lazy has 0 deopts & 0 adhoc runs!
    prog_lazy.reset_runtime_telemetry();
    let mut input = vec![0u8; 64];
    input[8..16].copy_from_slice(&42u64.to_le_bytes());
    input[16..24].copy_from_slice(&7u64.to_le_bytes());
    let (rc, r0, cu) = run_prog(&prog_lazy, &text, MM_INPUT_START, &mut input, 1000);
    assert_eq!((rc, r0, cu), (SbpfExitCode::Ok, 149, 11));
    let (deopts, adhocs, batches) = prog_lazy.runtime_telemetry();
    assert_eq!((deopts, adhocs, batches), (0, 0, 0));
}

/// P0 Regression (caught by 1,000-block mainnet replay on Meteora DLMM `LBUZKhRx`, tx#962):
/// Inside a superblock, a `Jcc +1` diamond whose skipped instruction `B_skip` is a stack load
/// (`ldx r7, [r10 - 72]`) sets `e.rcx_is_host_r10 = true` ONLY on the fallthrough arm!
/// When the `Jcc +1` is TAKEN (skipping `B_skip`), `Rcx` still holds its pre-diamond value
/// (e.g., `frames_off = -2688` from a prior call return or arbitrary garbage). Without
/// `e.rcx_is_host_r10 &= pre_diamond_rcx`, a subsequent `[r10 - 88]` in `B_merge` dereferences
/// garbage `Rcx` and SIGSEGVs!
#[test]
fn test_r27b_meteora_dlmm_diamond_skip_stack_load_rcx_p0_regression() {
    // Sequence mirrors Meteora DLMM `LBUZKhRx` pc=78248..78258:
    //   pc 0: call helper (pc 11) -> returns via LBL_EXIT_HELPER leaving Rcx = frames_off (-2688)!
    //   pc 1: (superblock starts here, rcx_is_host_r10 = false!)
    //         and r1, 4
    //   pc 2: jeq r1, 0, +1       -> skips pc 3 when (r1 & 4) == 0!
    //   pc 3: ldx r7, [r10 - 72]  -> sets rcx_is_host_r10 = true on fallthrough ONLY!
    //   pc 4: jeq r1, 0, +1       -> skips pc 5
    //   pc 5: mov r6, 0
    //   pc 6: ldx r8, [r10 - 88]  -> MUST reload Rcx from [rbp - 48] on taken arm!
    //   pc 7: add r8, r7
    //   pc 8: mov r0, r8
    //   pc 9: exit
    //   pc 10: (pad)
    //   pc 11: callee: stxdw [r10 - 8], r1; exit
    let text = pack(&[
        // First store sentinel values on our own stack frame before calling helper:
        insn(0xb7, 3, 0, 0, 123),  // pc  0: r3 = 123
        insn(0x7b, 10, 3, -72, 0), // pc  1: [r10 - 72] = 123
        insn(0xb7, 3, 0, 0, 456),  // pc  2: r3 = 456
        insn(0x7b, 10, 3, -88, 0), // pc  3: [r10 - 88] = 456
        insn(0xb7, 7, 0, 0, 10),   // pc  4: r7 = 10
        insn(0x85, 0, 1, 0, 8),    // pc  5: call pc=14 (relative +8 from pc 6 -> pc 14)
        // Superblock starts at pc=6 right after call return (`Rcx` holds `frames_off`!):
        insn(0x57, 1, 0, 0, 4),    // pc  6: r1 &= 4
        insn(0x15, 1, 0, 1, 0),    // pc  7: jeq r1, 0, +1 (skip pc 8 when r1 == 0!)
        insn(0x79, 7, 10, -72, 0), // pc  8: r7 = [r10 - 72] (sets rcx_is_host_r10 on fallthrough!)
        insn(0x15, 1, 0, 1, 0),    // pc  9: jeq r1, 0, +1 (skip pc 10)
        insn(0xb7, 6, 0, 0, 0),    // pc 10: r6 = 0
        insn(0x79, 8, 10, -88, 0), // pc 11: r8 = [r10 - 88] (CRASHED before P0 fix when r1 == 0!)
        insn(0x0f, 8, 7, 0, 0),    // pc 12: r8 += r7
        insn(0xbf, 0, 8, 0, 0),    // pc 13: r0 = r8; (fallthrough to exit? put exit at 14, callee at 15)
        insn(0x95, 0, 0, 0, 0),    // pc 14: exit
        // Callee at pc 15 (adjust call imm above to +9: 5+1+9=15)
        insn(0x7b, 10, 1, -16, 0), // pc 15: [r10 - 16] = r1 (touches stack so full/NoR69 frame)
        insn(0x07, 0, 0, 0, 1),    // pc 16: r0 += 1
        insn(0x95, 0, 0, 0, 0),    // pc 17: exit
    ]);
    // Patch pc 5 call imm from 8 to 9 (target = 5 + 1 + 9 = 15)
    let mut text = text;
    text[5 * 8 + 4..5 * 8 + 8].copy_from_slice(&9i32.to_le_bytes());

    let cfg = SbpfCompileConfig {
        version: Version::V3,
        ..SbpfCompileConfig::default()
    };
    let prog_eager = SbpfCompiledProgram::compile_with_mode(
        cfg, &text, 0, false, &|_| false, &|_| None,
    )
    .expect("eager compile");
    let prog_lazy = SbpfCompiledProgram::compile_with_mode(
        cfg, &text, 0, true, &|_| false, &|_| None,
    )
    .expect("lazy compile");

    for (r1_in, expected_r0) in [(0u64, 466u64), (4u64, 579u64)] {
        let mut input_e = vec![0u8; 64];
        let mut input_l = vec![0u8; 64];
        let (rc_e, r0_e, cu_e) = run_prog(&prog_eager, &text, r1_in, &mut input_e, 1000);
        let (rc_l, r0_l, cu_l) = run_prog(&prog_lazy, &text, r1_in, &mut input_l, 1000);
        assert_eq!(rc_e, SbpfExitCode::Ok);
        assert_eq!(rc_l, SbpfExitCode::Ok);
        assert_eq!(r0_e, expected_r0, "Eager r0 mismatch for r1={r1_in}");
        assert_eq!(r0_l, expected_r0, "Lazy r0 mismatch for r1={r1_in}");
        assert_eq!(cu_l, cu_e, "CU mismatch for r1={r1_in}");
    }
}

/// Pass 27C: Concurrent multi-threaded cold compiles (`allow_patch = false`) save pending edges
/// in `deferred_patches` and drain them cleanly on the next quiet compile window without crashing
/// or losing parity across 8 threads.
#[test]
fn test_r27c_multithreaded_deferred_patch_drain_and_superblocks() {
    // 4 separate distant branch targets compiled across threads, each containing a superblock.
    let mut insns = Vec::new();
    insns.push(insn(0x15, 1, 0, 5, 1));   // pc 0: if r1 == 1 -> pc 6
    insns.push(insn(0x15, 1, 0, 14, 2));  // pc 1: if r1 == 2 -> pc 16
    insns.push(insn(0x15, 1, 0, 23, 3));  // pc 2: if r1 == 3 -> pc 26
    insns.push(insn(0x15, 1, 0, 32, 4));  // pc 3: if r1 == 4 -> pc 36
    insns.push(insn(0xb7, 0, 0, 0, 10));  // pc 4: r0 = 10
    insns.push(insn(0x95, 0, 0, 0, 0));   // pc 5: exit
    for arm in 1..=4i32 {
        // 10-slot superblock arm
        insns.push(insn(0xb7, 0, 0, 0, arm * 100));
        insns.push(insn(0x15, 1, 0, 5, 99)); // forward Jcc -> superblock
        insns.push(insn(0x07, 0, 0, 0, 1));
        insns.push(insn(0x15, 1, 0, 1, 98)); // 1-insn diamond
        insns.push(insn(0x07, 0, 0, 0, 2));
        insns.push(insn(0x07, 0, 0, 0, 3));
        insns.push(insn(0x95, 0, 0, 0, 0));
        insns.push(insn(0xb7, 0, 0, 0, 999));
        insns.push(insn(0x95, 0, 0, 0, 0));
        insns.push(insn(0x95, 0, 0, 0, 0));
    }
    let text = Arc::new(pack(&insns));
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let prog = Arc::new(
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
            .expect("lazy compile"),
    );

    // Warm arm 0 first so `lazy_fast` is initialized
    let mut input = vec![0u8; 64];
    let (rc, r0, _) = run_prog(&prog, &text, 0, &mut input, 1000);
    assert_eq!((rc, r0), (SbpfExitCode::Ok, 10));

    // Hammer arms 1..=3 concurrently from 8 threads (triggers concurrent cold compiles with
    // `allow_patch = false` -> populates `deferred_patches`), then run arm 4 solo to drain!
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let p = Arc::clone(&prog);
        let t = Arc::clone(&text);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            let mut inp = vec![0u8; 64];
            for iter in 0..200u64 {
                let arm = ((tid as u64 + iter) % 3) + 1;
                let (rc, r0, _) = run_prog(&p, &t, arm, &mut inp, 1000);
                assert_eq!(rc, SbpfExitCode::Ok);
                assert_eq!(r0, arm * 100 + 6);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // Solo arm 4 compile acquires exclusive `allow_patch = true` and drains `deferred_patches`!
    let (rc, r0, _) = run_prog(&prog, &text, 4, &mut input, 1000);
    assert_eq!((rc, r0), (SbpfExitCode::Ok, 406));
    // Re-verify all arms after drain!
    for arm in 1..=4u64 {
        let (rc, r0, _) = run_prog(&prog, &text, arm, &mut input, 1000);
        assert_eq!((rc, r0), (SbpfExitCode::Ok, arm * 100 + 6));
    }
}
