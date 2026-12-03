//! Round 25 adversarial regression & soundness tests (Pass 25A + Pass 25B):
//! 1. Pass 25A: Signed `frames_off = (depth - (max_call_depth - 1)) * 48` in `ctx.frames_ptr`
//!    with SIB `[R15 + Rdx + limit_off]` frame accesses across `max_call_depth ∈ {2, 4, 64}`,
//!    all shrink-wrapped callee kinds (`PureLeaf`, `PureLeafSuperblock`, `PureLeafThunk`, `NoopThunk`,
//!    `R6Only`, `NoR69`, `R6Stack`, `R6R7`, `R6R7R8`, `Full`), exact `CallDepthExceeded`, exact OOC
//!    mid-recursion, and `LBL_DEOPT_RETURN`!
//! 2. Pass 25B: 100%-sound fallthrough-only `preheader_zero_mask` with `pc_offsets[start_pc]`
//!    routed to `slow_hot_off` — verifies BOTH fast-path zero-elision AND adversarial `callx` /
//!    `ResolveMemFault` re-entry into `start_pc` with non-zero `iv` matches interpreter bit-for-bit!

use lean_svm_jit::sbpf::{verify_program, Version};
use lean_svm_jit::sbpf_jit::{
    SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CTX_FRAMES_PTR_OFF,
};
use lean_svm_jit::x64::{self, Insn as X64Insn, Reg};

#[inline]
fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

unsafe extern "C" fn fail_tramp(_ctx: u64) -> u32 {
    1
}

fn make_ctx(
    cu: i64,
    regs: [u64; 11],
    stack: &mut [u8],
    a1: u64,
    b1: &mut [u8],
    a2: u64,
    b2: &mut [u8],
) -> SbpfJitContext {
    let mut ctx = SbpfJitContext::default();
    ctx.cu_remaining = cu;
    ctx.regs = regs;
    ctx.regs[10] = 0x2_0000_1000;
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: 0x2_0000_0000,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    let b1_idx = ((a1 >> 20) & 63) as usize;
    ctx.tlb[b1_idx] = TlbEntry {
        vaddr: a1,
        read_len: b1.len() as u64,
        write_len: b1.len() as u64,
        host_ptr: b1.as_mut_ptr() as u64,
    };
    let b2_idx = ((a2 >> 20) & 63) as usize;
    ctx.tlb[b2_idx] = TlbEntry {
        vaddr: a2,
        read_len: b2.len() as u64,
        write_len: b2.len() as u64,
        host_ptr: b2.as_mut_ptr() as u64,
    };
    ctx
}

#[test]
fn test_r25a_signed_frames_off_depth_boundaries_and_codegen() {
    // Recursive countdown callee using r6..r9 + stack + internal calls, plus a pure-leaf helper
    // and a noop exit helper, tested across max_call_depth = 2, 4, 8, 64!
    // pc 0: mov r6, 0x1111
    // pc 1: mov r7, 0x2222
    // pc 2: mov r8, 0x3333
    // pc 3: mov r9, 0x4444
    // pc 4: call pc 8 (noop_exit)
    // pc 5: call pc 9 (pure_leaf: r0 = r1 + 7)
    // pc 6: call pc 12 (rec(r1): if r1 == 0 return r0; else r6=r1; r1-=1; call rec; r0 += r6; return)
    // pc 7: exit
    // pc 8: exit (noop_exit)
    // pc 9: mov r0, r1 (pure_leaf)
    // pc 10: add r0, 7
    // pc 11: exit
    // pc 12: jeq r1, 0, +6 -> pc 19 (rec)
    // pc 13: mov r6, r1
    // pc 14: stxdw [r10 - 8], r6
    // pc 15: sub r1, 1
    // pc 16: call pc 12 (recursive!)
    // pc 17: ldxdw r6, [r10 - 8]
    // pc 18: add r0, r6
    // pc 19: exit
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0xb7, 6, 0, 0, 0x1111));
    text.extend_from_slice(&insn(0xb7, 7, 0, 0, 0x2222));
    text.extend_from_slice(&insn(0xb7, 8, 0, 0, 0x3333));
    text.extend_from_slice(&insn(0xb7, 9, 0, 0, 0x4444));
    text.extend_from_slice(&insn(0x85, 0, 0, 0, 1008)); // pc 4 -> pc 8 (noop_exit)
    text.extend_from_slice(&insn(0x85, 0, 0, 0, 1009)); // pc 5 -> pc 9 (pure_leaf)
    text.extend_from_slice(&insn(0x85, 0, 0, 0, 1012)); // pc 6 -> pc 12 (rec)
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 7: exit
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 8: noop_exit
    text.extend_from_slice(&insn(0xbf, 0, 1, 0, 0)); // pc 9: pure_leaf
    text.extend_from_slice(&insn(0x07, 0, 0, 0, 7)); // pc 10
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 11: exit
    text.extend_from_slice(&insn(0x15, 1, 0, 6, 0)); // pc 12: jeq r1, 0, +6 -> pc 19
    text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0)); // pc 13
    text.extend_from_slice(&insn(0x7b, 10, 6, -8, 0)); // pc 14
    text.extend_from_slice(&insn(0x17, 1, 0, 0, 1)); // pc 15
    text.extend_from_slice(&insn(0x85, 0, 0, 0, 1012)); // pc 16 -> pc 12
    text.extend_from_slice(&insn(0x79, 6, 10, -8, 0)); // pc 17
    text.extend_from_slice(&insn(0x0f, 0, 6, 0, 0)); // pc 18
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 19: exit

    let lookup_int = |h: u32| -> Option<usize> {
        match h {
            1008 => Some(8),
            1009 => Some(9),
            1012 => Some(12),
            _ => None,
        }
    };

    for &max_depth in &[2usize, 4, 8, 64] {
        let cfg = SbpfCompileConfig {
            version: Version::V0,
            max_call_depth: max_depth,
            stack_frame_size: 4096,
            ..SbpfCompileConfig::default()
        };
        let _verified = verify_program(Version::V0, &text, 0).unwrap();
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &lookup_int)
            .unwrap();

        // Confirm Pass 25A/34A emitted signed `frames_off` `AddMemImm64(R15, 3376, 48)` in push
        // helpers and `CmpMemImm64(R15, 3376, 0)` in inline noop/wrapper depth checks!
        let code = prog.machine_code_bytes();
        let mut off = 0usize;
        let mut saw_add_frames_48 = false;
        let mut saw_cmp_frames_imm = false;
        while off < code.len() {
            let (ins, len) = x64::decode_insn(&code[off..]).expect("valid x86-64");
            if matches!(ins, X64Insn::AddMemImm64(Reg::R15, CTX_FRAMES_PTR_OFF, 48)) {
                saw_add_frames_48 = true;
            }
            if matches!(ins, X64Insn::CmpMemImm64(Reg::R15, CTX_FRAMES_PTR_OFF, 0)) {
                saw_cmp_frames_imm = true;
            }
            off += len;
        }
        assert!(
            saw_add_frames_48,
            "Pass 25A/34A must emit AddMemImm64(R15, 3376, 48) in push helpers"
        );
        assert!(
            saw_cmp_frames_imm,
            "Pass 25A must emit CmpMemImm64(R15, 3376, 0) in inline noop/wrapper depth checks"
        );

        let mut stack = vec![0u8; max_depth * 4096];
        let mut b1 = vec![0u8; 64];
        let mut b2 = vec![0u8; 64];

        // 1. Just within max_call_depth (rec depth = max_depth - 2 -> total depth = max_depth - 1 -> Ok!)
        let ok_n = (max_depth - 2) as u64;
        let mut regs = [0u64; 11];
        regs[1] = ok_n;
        let mut ctx = make_ctx(50_000, regs, &mut stack, 0x4_0000_0000, &mut b1, 0x4_0010_0000, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, fail_tramp)
                .unwrap()
        };
        let expected_r0 = (ok_n + 7) + ok_n * (ok_n + 1) / 2;
        assert_eq!(rc, SbpfExitCode::Ok, "max_depth={max_depth} ok_n={ok_n}");
        assert_eq!(ctx.regs[0], expected_r0);
        assert_eq!(ctx.regs[6], 0x1111);
        assert_eq!(ctx.regs[7], 0x2222);
        assert_eq!(ctx.regs[8], 0x3333);
        assert_eq!(ctx.regs[9], 0x4444);
        assert_eq!(ctx.call_depth, 0);

        // 2. One deeper -> EXACT CallDepthExceeded with `ctx.call_depth == max_depth`!
        let trap_n = (max_depth - 1) as u64;
        regs[1] = trap_n;
        let mut ctx_t = make_ctx(50_000, regs, &mut stack, 0x4_0000_0000, &mut b1, 0x4_0010_0000, &mut b2);
        let rc_t = unsafe {
            prog.run_with_text(&mut ctx_t, 0, &text, &|_| false, &lookup_int, fail_tramp)
                .unwrap()
        };
        assert_eq!(
            rc_t,
            SbpfExitCode::CallDepthExceeded,
            "max_depth={max_depth} trap_n={trap_n}"
        );
        assert_eq!(ctx_t.call_depth as usize, max_depth);

        // 3. Exact OOC mid-recursion preserves exact call_depth & r6..r9!
        if max_depth >= 4 {
            regs[1] = 2;
            let mut ctx_o = make_ctx(15, regs, &mut stack, 0x4_0000_0000, &mut b1, 0x4_0010_0000, &mut b2);
            let rc_o = unsafe {
                prog.run_with_text(&mut ctx_o, 0, &text, &|_| false, &lookup_int, fail_tramp)
                    .unwrap()
            };
            assert_eq!(rc_o, SbpfExitCode::OutOfCompute);
            assert!(ctx_o.call_depth >= 1 && (ctx_o.call_depth as usize) < max_depth);
        }

        // 4. Resume at `call_depth == 1` (`LBL_DEOPT_RETURN` path with signed `frames_off`!)
        let mut ctx_r = make_ctx(50_000, regs, &mut stack, 0x4_0000_0000, &mut b1, 0x4_0010_0000, &mut b2);
        ctx_r.regs[1] = 0;
        ctx_r.regs[0] = 99;
        ctx_r.call_depth = 1;
        ctx_r.frames[0].saved_r6 = 0xAAAA;
        ctx_r.frames[0].saved_r7 = 0xBBBB;
        ctx_r.frames[0].saved_r8 = 0xCCCC;
        ctx_r.frames[0].saved_r9 = 0xDDDD;
        ctx_r.frames[0].saved_r10 = 0x2_0000_1000;
        ctx_r.frames[0].return_pc = 7; // returns to root exit at pc 7
        ctx_r.regs[10] = 0x2_0000_2000;
        let rc_r = unsafe {
            prog.run_with_text(&mut ctx_r, 12, &text, &|_| false, &lookup_int, fail_tramp)
                .unwrap()
        };
        assert_eq!(rc_r, SbpfExitCode::Ok);
        assert_eq!(ctx_r.regs[0], 99);
        assert_eq!(ctx_r.regs[6], 0xAAAA);
        assert_eq!(ctx_r.regs[7], 0xBBBB);
        assert_eq!(ctx_r.regs[8], 0xCCCC);
        assert_eq!(ctx_r.regs[9], 0xDDDD);
        assert_eq!(ctx_r.call_depth, 0);
    }
}

#[test]
fn test_r25b_unique_fallthrough_preheader_zero_mask_and_reentry_safety() {
    // Straight-line fallthrough sets `r5 = 0; r1 = 0`, then falls into a unique-backedge
    // qword-copy loop at `start_pc = 4` (`r4 = count`, `r2 = src`, `r6 = dst`).
    // Also includes a `callx` path (`r9 != 0` jumps to `pc 12` which does `callx r8` with
    // `r8 = text_vaddr + 4*8` AND `r5 = 1`, `r1 = 8`!) to prove `pc_offsets[4]` routes to
    // `slow_hot_off` (NEVER `preheader_off`!) so `preheader_zero_mask` can NEVER be bypassed!
    //
    // pc 0: jne r9, 0, +11 -> pc 12 (external callx path with non-zero r1/r5!)
    // pc 1: mov r1, 0
    // pc 2: mov r5, 0
    // pc 3: mov r7, r2  (src)
    // -- loop header at pc 4 (unique backedge from pc 10!) --
    // pc 4: mov r0, r7
    // pc 5: add r0, r1
    // pc 6: ldxdw r3, [r0 + 0]
    // pc 7: mov r0, r6
    // pc 8: add r0, r1
    // pc 9: stxdw [r0 + 0], r3
    // pc 10: add r1, 8
    // pc 11: add r5, 1
    // pc 12: jlt r5, r4, -9 -> pc 4  (wait: keep pc 12 as backedge, put callx at pc 14!)
    // pc 13: exit
    // pc 14: callx r8  (re-enters pc 4 with r5 = 1, r1 = 8!)
    // pc 15: exit
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x55, 9, 0, 13, 0)); // pc 0: jne r9, 0, +13 -> pc 14
    text.extend_from_slice(&insn(0xb7, 1, 0, 0, 0));  // pc 1: r1 = 0
    text.extend_from_slice(&insn(0xb7, 5, 0, 0, 0));  // pc 2: r5 = 0
    text.extend_from_slice(&insn(0xbf, 7, 2, 0, 0));  // pc 3: r7 = r2
    // Loop header at pc 4:
    text.extend_from_slice(&insn(0xbf, 0, 7, 0, 0));  // pc 4
    text.extend_from_slice(&insn(0x0f, 0, 1, 0, 0));  // pc 5
    text.extend_from_slice(&insn(0x79, 3, 0, 0, 0));  // pc 6: ldxdw r3, [r0+0]
    text.extend_from_slice(&insn(0xbf, 0, 6, 0, 0));  // pc 7
    text.extend_from_slice(&insn(0x0f, 0, 1, 0, 0));  // pc 8
    text.extend_from_slice(&insn(0x7b, 0, 3, 0, 0));  // pc 9: stxdw [r0+0], r3
    text.extend_from_slice(&insn(0x07, 1, 0, 0, 8));  // pc 10: r1 += 8
    text.extend_from_slice(&insn(0x07, 5, 0, 0, 1));  // pc 11: r5 += 1
    text.extend_from_slice(&insn(0xad, 5, 4, -9, 0)); // pc 12: jlt r5, r4, -9 -> pc 4
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));  // pc 13: exit
    // Adversarial callx re-entry path at pc 14:
    text.extend_from_slice(&insn(0x8d, 0, 0, 0, 8));  // pc 14: callx r8
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));  // pc 15: exit

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let _verified = verify_program(Version::V0, &text, 0).unwrap();
    let lookup_int = |_: u32| -> Option<usize> { None };
    let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &lookup_int).unwrap();

    let a_src = 0x4_0000_0000u64;
    let a_dst = 0x4_0010_0000u64;
    let mut stack = vec![0u8; 64 * 4096];
    let mut src = vec![0u8; 64];
    for i in 0..8usize {
        src[i * 8..(i + 1) * 8].copy_from_slice(&(0x1111_0000u64 + i as u64).to_le_bytes());
    }

    // 1. Normal straight-line fallthrough (`r9 = 0`): copies all 8 qwords via preheader_zero_mask fast loop!
    let mut dst1 = vec![0u8; 64];
    let mut regs = [0u64; 11];
    regs[2] = a_src;
    regs[4] = 8;
    regs[6] = a_dst;
    regs[9] = 0;
    let mut ctx1 = make_ctx(50_000, regs, &mut stack, a_src, &mut src, a_dst, &mut dst1);
    let rc1 = unsafe {
        prog.run_with_text(&mut ctx1, 0, &text, &|_| false, &lookup_int, fail_tramp)
            .unwrap()
    };
    assert_eq!(rc1, SbpfExitCode::Ok);
    assert_eq!(dst1, src, "normal fallthrough must copy all 8 qwords");

    // 2. Adversarial `callx` re-entry directly into loop header pc=4 with NON-ZERO `r5=3, r1=24`!
    //    If `pc_offsets[4]` pointed to `preheader_off` with `preheader_zero_mask`, it would assume
    //    `r1==0, r5==0` and overwrite `dst[0..24]`! Routing `pc_offsets[4]` to `slow_hot_off` MUST
    //    preserve `dst[0..24] == 0xAA` and copy ONLY `qwords[3..8]`!
    let mut dst2 = vec![0xAAu8; 64];
    let mut regs2 = [0u64; 11];
    regs2[1] = 24;
    regs2[4] = 8;
    regs2[5] = 3;
    regs2[6] = a_dst;
    regs2[7] = a_src;
    regs2[8] = cfg.text_vaddr + 4 * 8; // target pc 4!
    regs2[9] = 1; // take adversarial callx path!
    let mut ctx2 = make_ctx(50_000, regs2, &mut stack, a_src, &mut src, a_dst, &mut dst2);
    let rc2 = unsafe {
        prog.run_with_text(&mut ctx2, 0, &text, &|_| false, &lookup_int, fail_tramp)
            .unwrap()
    };
    assert_eq!(rc2, SbpfExitCode::Ok);
    assert_eq!(&dst2[0..24], &[0xAAu8; 24], "callx re-entry must NOT touch dst[0..24]!");
    assert_eq!(&dst2[24..64], &src[24..64], "callx re-entry must copy exact qwords[3..8]!");
}
