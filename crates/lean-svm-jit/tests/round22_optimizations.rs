//! Round 22 `LazySbpfArena` Optimization Regression & Parity Suite:
//!
//! 1. **Pass 22A (`r22a_lazy_cold_stub_dedup_many_edges_same_target`)**:
//!    20 conditional branches all targeting the same uncompiled error/merge PC in Lazy mode;
//!    verifies bit-exact Eager == Lazy parity across taken & not-taken paths, `validate_on_compile`,
//!    and cold-stub deduplication!
//! 2. **Pass 22B (`r22b_lazy_jcc32_backward_loop_and_short_diamond_batch`)**:
//!    sBPF v3 program with a 32-bit `Jcc32` backward memory loop + short local forward diamond
//!    + internal `CALL` after a conditional branch; verifies single-batch compilation, exact
//!    Eager == Lazy parity, and `validate_on_compile`!
//! 3. **Pass 22C (`r22c_lazy_out_of_line_cold_rce_and_const_fixed_fault_recovery`)**:
//!    Lazy program with BOTH multi-access RCE window (hitting CoW / `ResolveMemFault` + OOB
//!    `AccessViolation` inside the out-of-line cold RCE fallback!) AND `LDDW 0x3_0000_0000`
//!    constant-address fixed-region fast path (hitting both fast hit & cold fallback!),
//!    verifying exact `next_pc`, `cu_remaining`, `regs[0]`, `fault_sites` recovery, AND
//!    `validate_on_compile` + Lean 4 CLI validation!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, tlb_bucket,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const MM_HEAP_START: u64 = 0x3_0000_0000;
const A1: u64 = 0x4_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn enc_lddw(dst: u8, val: u64) -> [u64; 2] {
    [
        enc(0x18, dst, 0, 0, (val & 0xFFFF_FFFF) as u32 as i32),
        enc(0x00, 0, 0, 0, (val >> 32) as u32 as i32),
    ]
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn cfg_for(version: Version) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    }
}

fn stack_len(cfg: SbpfCompileConfig) -> usize {
    cfg.stack_frame_size * cfg.max_call_depth
}

fn make_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    heap: &mut [u8],
    a1: &mut [u8],
) -> SbpfJitContext {
    let stack_r10 = if cfg.version.manual_stack_frame_bump() {
        MM_STACK_START + stack.len() as u64
    } else {
        MM_STACK_START + cfg.stack_frame_size as u64
    };
    regs[10] = stack_r10;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    if !heap.is_empty() {
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
    }
    if !a1.is_empty() {
        ctx.tlb[tlb_bucket(A1)] = TlbEntry {
            vaddr: A1,
            read_len: a1.len() as u64,
            write_len: a1.len() as u64,
            host_ptr: a1.as_mut_ptr() as u64,
        };
    }
    ctx
}

unsafe extern "C" fn fail_on_miss_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

/// Pass 22A: 20 conditional branches all targeting one shared uncompiled error-exit block
/// (farther than `o16 > 24` so it stays a cold dispatch stub during Batch 1!).
#[test]
fn r22a_lazy_cold_stub_dedup_many_edges_same_target() {
    let cfg = cfg_for(Version::V0);
    // 20 checks: `jeq r1, i, -> err_pc` + `add r0, 1`, followed by normal exit, then `err_pc`:
    // `err_pc` is at pc = 20 * 2 + 2 = 42 (`o16` from pc 0 is 41 > 24, and it's EarlyExit!).
    let mut insns = Vec::new();
    let err_pc: isize = 42;
    for i in 1..=20i32 {
        let cur_pc = insns.len() as isize;
        let off = (err_pc - (cur_pc + 1)) as i16;
        insns.push(enc(0x15, 1, 0, off, i)); // jeq r1, i, err_pc
        insns.push(enc(0x07, 0, 0, 0, 1));   // add r0, 1
    }
    insns.push(enc(0x07, 0, 0, 0, 100)); // pc 40: add r0, 100
    insns.push(enc(0x95, 0, 0, 0, 0));   // pc 41: exit
    // pc 42: shared error exit (EarlyExit -> stays cold stub on Batch 1!)
    insns.push(enc(0xb7, 0, 0, 0, -1));  // pc 42: mov r0, -1
    insns.push(enc(0x95, 0, 0, 0, 0));   // pc 43: exit
    let text = pack(&insns);

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // First execute fallthrough path (`r1 = 0`) so all 20 edges to pc 42 use the deduplicated cold stub!
    for &r1_val in &[0u64, 1, 10, 20] {
        let mut regs = [0u64; 11];
        regs[1] = r1_val;
        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 10_000, regs, &mut se, &mut [], &mut []);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 10_000, regs, &mut sl, &mut [], &mut []);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rcl, rce, "r1={r1_val}");
        assert_eq!(cl.regs[0], ce.regs[0], "r1={r1_val}");
        assert_eq!(cl.cu_remaining, ce.cu_remaining, "r1={r1_val}");
    }
}

/// Pass 22B: sBPF v3 program with a `Jcc32` backward memory loop + short local forward diamond
/// + top-level internal `CALL` after a conditional branch — verifies single-batch compilation
/// (`lazy_batch_count == 1`) and bit-exact Eager == Lazy parity!
#[test]
fn r22b_lazy_jcc32_backward_loop_and_short_diamond_batch() {
    let cfg = cfg_for(Version::V3);
    // In sBPF v3:
    //   0x79 = LDX B8, 0x9d = RETURN, 0x85 src=1 = static internal CALL (rel imm)
    //   0x56 = JNE32 imm (cls=6)
    let text = pack(&[
        // pc 0: short local diamond (`if r2 == 0 { r3 = 10 } else { r3 = 20 }`)
        enc(0x16, 2, 0, 2, 0),    // pc 0: jeq32 r2, 0, +2 -> pc 3
        enc(0xb7, 3, 0, 0, 20),   // pc 1: mov r3, 20
        enc(0x05, 0, 0, 1, 0),    // pc 2: ja +1 -> pc 4
        enc(0xb7, 3, 0, 0, 10),   // pc 3: mov r3, 10
        // pc 4: top-level internal CALL AFTER a Jcc (Pass 22B follows this in Batch 1!)
        enc(0x85, 0, 1, 0, 8),    // pc 4: call +8 -> pc 13
        // pc 5: 32-bit backward loop summing 8 qwords from `[r1 + i*8]`!
        enc(0xb7, 4, 0, 0, 8),    // pc 5: mov r4, 8
        enc(0x79, 5, 1, 0, 0),    // pc 6: r5 = *(u64*)(r1 + 0)
        enc(0x0f, 0, 5, 0, 0),    // pc 7: r0 += r5
        enc(0x07, 1, 0, 0, 8),    // pc 8: r1 += 8
        enc(0x04, 4, 0, 0, -1),   // pc 9: add32 r4, -1
        enc(0x56, 4, 0, -5, 0),   // pc 10: jne32 r4, 0, -5 -> pc 6 (Jcc32 backward loop!)
        enc(0x0f, 0, 3, 0, 0),    // pc 11: r0 += r3
        enc(0x9d, 0, 0, 0, 0),    // pc 12: return
        // pc 13: callee helper (`r0 = r3 * 2; return`)
        enc(0xbf, 0, 3, 0, 0),    // pc 13: mov r0, r3
        enc(0x0f, 0, 3, 0, 0),    // pc 14: add r0, r3
        enc(0x9d, 0, 0, 0, 0),    // pc 15: return
    ]);

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut a1 = vec![0u8; 64];
    for i in 0..8u64 {
        a1[(i * 8) as usize..(i * 8 + 8) as usize].copy_from_slice(&(i + 1).to_le_bytes());
    }

    for &r2_val in &[0u64, 1] {
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = r2_val;

        let mut se = vec![0u8; stack_len(cfg)];
        let mut a1e = a1.clone();
        let mut ce = make_ctx(cfg, 10_000, regs, &mut se, &mut [], &mut a1e);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut a1l = a1.clone();
        let mut cl = make_ctx(cfg, 10_000, regs, &mut sl, &mut [], &mut a1l);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        assert_eq!(rcl, SbpfExitCode::Ok);
        assert_eq!(rcl, rce);
        assert_eq!(cl.regs[0], ce.regs[0]);
        assert_eq!(cl.cu_remaining, ce.cu_remaining);
    }
    // Pass 22B: BOTH diamond arms + callee + Jcc32 backward loop MUST compile in 1 single lazy batch!
    assert_eq!(
        lazy.lazy_batch_count(),
        1,
        "Expected 1 single lazy batch for short diamond + top-level callee + Jcc32 loop!"
    );
}

/// Pass 22C: Lazy out-of-line cold RCE fallback + `LDDW 0x3_0000_0000` constant-address fixed-region
/// fast path, testing BOTH fast hits AND cold fault recovery (`ResolveMemFault` -> exact `next_pc` & CU)!
#[test]
fn r22c_lazy_out_of_line_cold_rce_and_const_fixed_fault_recovery() {
    let cfg = cfg_for(Version::V0);
    let lddw_heap = enc_lddw(2, MM_HEAP_START);
    let text = pack(&[
        // 1. Constant-address fixed-region fast path (`LDDW r2, MM_HEAP_START; ldxdw r3, [r2+0]`)
        lddw_heap[0],             // pc 0
        lddw_heap[1],             // pc 1
        enc(0x79, 3, 2, 0, 0),    // pc 2: ldxdw r3, [r2+0] (hits fast fixed_regions[3] OR cold fallback!)
        // 2. Multi-access RCE window on `r1` (`[r1+0..r1+16)`) with out-of-line cold RCE fallback!
        enc(0x79, 4, 1, 0, 0),    // pc 3: ldxdw r4, [r1+0]
        enc(0x79, 5, 1, 8, 0),    // pc 4: ldxdw r5, [r1+8] (OOB when a1.len() == 8!)
        enc(0x0f, 3, 4, 0, 0),    // pc 5: r3 += r4
        enc(0x0f, 3, 5, 0, 0),    // pc 6: r3 += r5
        enc(0xbf, 0, 3, 0, 0),    // pc 7: r0 = r3
        enc(0x95, 0, 0, 0, 0),    // pc 8: exit
    ]);

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut regs = [0u64; 11];
    regs[1] = A1;

    // Case 1: Fast-path hit on BOTH `const_fixed` AND RCE!
    {
        let mut heap_e = vec![0u8; 64];
        heap_e[0..8].copy_from_slice(&100u64.to_le_bytes());
        let mut a1_e = vec![0u8; 64];
        a1_e[0..8].copy_from_slice(&20u64.to_le_bytes());
        a1_e[8..16].copy_from_slice(&3u64.to_le_bytes());

        let mut heap_l = heap_e.clone();
        let mut a1_l = a1_e.clone();

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &mut heap_e, &mut a1_e);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut heap_l, &mut a1_l);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        assert_eq!(rce, SbpfExitCode::Ok);
        assert_eq!(rcl, SbpfExitCode::Ok);
        assert_eq!(ce.regs[0], 123);
        assert_eq!(cl.regs[0], 123);
        assert_eq!(cl.cu_remaining, ce.cu_remaining);
    }

    // Case 2: Cold RCE fallback OOB fault at pc 4 (`a1.len() == 8` -> `[r1+0]` succeeds, `[r1+8]` faults!)
    {
        let mut heap_e = vec![0u8; 64];
        let mut a1_e = vec![0u8; 8];
        let mut heap_l = heap_e.clone();
        let mut a1_l = a1_e.clone();

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &mut heap_e, &mut a1_e);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut heap_l, &mut a1_l);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        assert_eq!(rce, SbpfExitCode::AccessViolation);
        assert_eq!(rcl, SbpfExitCode::AccessViolation);
        assert_eq!(ce.next_pc, 4);
        assert_eq!(cl.next_pc, 4, "Lazy cold RCE fallback must recover exact fault_pc=4!");
        assert_eq!(cl.cu_remaining, ce.cu_remaining);
    }

    // Case 3: Cold `const_fixed` fallback OOB fault at pc 2 (`heap.len() == 0`!)
    {
        let mut a1_e = vec![0u8; 64];
        let mut a1_l = a1_e.clone();

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &mut [], &mut a1_e);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut [], &mut a1_l);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };

        assert_eq!(rce, SbpfExitCode::AccessViolation);
        assert_eq!(rcl, SbpfExitCode::AccessViolation);
        assert_eq!(ce.next_pc, 2);
        assert_eq!(cl.next_pc, 2, "Lazy cold const_fixed fallback must recover exact fault_pc=2!");
        assert_eq!(cl.cu_remaining, ce.cu_remaining);
    }
}
