//! Round 31 Regression & Correctness Suite:
//! - Pass 31A: Global `Rcx == host_r10` Pinning Across Basic Blocks (`global_rcx_r10 = true`):
//!   * verifies cross-block stack reads/writes, internal calls, and shrink-wrapped inline `EXIT`
//!     epilogues (`R6Stack` using `Rdx` + `SubImm64(Rcx, frame)`) preserve `Rcx == host_r10`
//!   * verifies `LBL_SYSCALL_HELPER` (`next_pc` in `Rdx`) preserves `Rcx == host_r10` across C trampoline
//!   * verifies variable-count shifts (`0x6f, 0x7f, 0xcf`) INSIDE a 2-base RCE window AND
//!     `div`/`mod` (reg & imm, normal & trap) preserve BOTH live RCE pointers AND `Rcx == host_r10`
//!   * verifies hoisted loops (2-stream fast path + overlap bailout) preserve `Rcx == host_r10`
//! - Pass 31B: `Rcx`-Preserving `LBL_RCE_RESOLVE_CONST_{R,W}` (`[rbp - 48] = span_m1`):
//!   * verifies fixed-region hit, L1 TLB hit, exact OOB boundary rejection, read-only CoW rejection,
//!     and `Rcx == host_r10` preservation across non-specialized constant spans!

use lean_svm_jit::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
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

unsafe extern "C" fn test_tramp(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == 0 {
        // Syscall: r0 = r1 + r2 + 1
        ctx.regs[0] = ctx.regs[1].wrapping_add(ctx.regs[2]).wrapping_add(1);
        0
    } else {
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        1
    }
}

fn make_ctx(regs: &[u64; 11], stack: &mut [u8], heap: &mut [u8], input: &mut [u8]) -> SbpfJitContext {
    let mut ctx = SbpfJitContext::new_for_invoke(100_000, 0, regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.fixed_regions[3] = TlbEntry {
        vaddr: MM_HEAP_START,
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
    ctx.sync_fixed_fast();
    ctx
}

/// Pass 31A: Cross-block stack accesses + internal calls + shrink-wrapped inline `EXIT` epilogues
/// (`R6Stack`) + syscalls (`LBL_SYSCALL_HELPER` taking `next_pc` in `Rdx`) all preserve `Rcx == host_r10`!
#[test]
fn test_r31a_global_rcx_across_blocks_calls_exits_and_syscalls() {
    let text = pack(&[
        insn(0x7b, 10, 1, -16, 0),       // pc 0: stxdw [r10-16], r1
        insn(0x7b, 10, 2, -24, 0),       // pc 1: stxdw [r10-24], r2
        insn(0x55, 1, 0, 1, 0),          // pc 2: jne r1, 0, +1 (-> pc 4)
        insn(0xb7, 1, 0, 0, 99),         // pc 3: mov r1, 99
        insn(0x85, 0, 1, 0, 6),          // pc 4: call +6 (-> pc 11)
        insn(0xbf, 1, 0, 0, 0),          // pc 5: mov r1, r0
        insn(0x79, 2, 10, -24, 0),       // pc 6: ldxdw r2, [r10-24]
        insn(0x85, 0, 0, 0, 0x12345678), // pc 7: syscall (r0 = r1 + r2 + 1)
        insn(0x79, 3, 10, -16, 0),       // pc 8: ldxdw r3, [r10-16]
        insn(0x0f, 0, 3, 0, 0),          // pc 9: add r0, r3
        insn(0x95, 0, 0, 0, 0),          // pc 10: exit
        // Callee at pc 11 (R6Stack: touches r6 + callee stack frame, inline EXIT epilogue!):
        insn(0xbf, 6, 1, 0, 0),          // pc 11: mov r6, r1
        insn(0x7b, 10, 6, -8, 0),        // pc 12: stxdw [r10-8], r6
        insn(0x79, 0, 10, -8, 0),        // pc 13: ldxdw r0, [r10-8]
        insn(0x07, 0, 0, 0, 10),         // pc 14: add r0, 10
        insn(0x95, 0, 0, 0, 0),          // pc 15: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|imm| imm == 0x12345678,
            &|imm| (imm == 6).then_some(11),
        )
        .expect("compile r31a blocks/calls/syscalls");
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        let mut regs = [0u64; 11];
        regs[1] = 40;
        regs[2] = 7;
        regs[6] = 0xDEAD_BEEF_CAFE_BABEu64;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = make_ctx(&regs, &mut stack, &mut heap, &mut input);
        let rc = unsafe {
            prog.run_with_text(
                &mut ctx,
                0,
                &text,
                &|imm| imm == 0x12345678,
                &|imm| (imm == 6).then_some(11),
                test_tramp,
            )
            .expect("exec")
        };
        assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy}");
        // callee(40) = 50 -> syscall(50, 7) = 58 -> + 40 = 98
        assert_eq!(ctx.regs[0], 98, "lazy={lazy}");
        assert_eq!(ctx.regs[6], 0xDEAD_BEEF_CAFE_BABEu64, "caller r6 preserved lazy={lazy}");
    }
}

/// Pass 31A: Variable-count shifts (`0x6f, 0x7f, 0xcf`) INSIDE a 2-base RCE window AND
/// `div`/`mod` (reg & imm, normal & div-by-zero trap) preserve BOTH live RCE pointers AND `Rcx == host_r10`!
#[test]
fn test_r31a_shifts_in_rce_and_divmod_preserve_rcx_and_rce_ptrs() {
    let text = pack(&[
        insn(0x7b, 10, 4, -32, 0), // pc 0: stxdw [r10-32], r4
        // 2-base RCE window on r1 (base0) & r2 (base1) with variable shifts in the middle!
        insn(0x79, 5, 1, 0, 0),    // pc 1: ldxdw r5, [r1+0]
        insn(0x6f, 5, 3, 0, 0),    // pc 2: lsh64 r5, r3
        insn(0x79, 6, 2, 0, 0),    // pc 3: ldxdw r6, [r2+0]
        insn(0x7f, 6, 3, 0, 0),    // pc 4: rsh64 r6, r3
        insn(0x7b, 2, 5, 8, 0),    // pc 5: stxdw [r2+8], r5
        insn(0x79, 7, 1, 8, 0),    // pc 6: ldxdw r7, [r1+8]
        insn(0xcf, 7, 3, 0, 0),    // pc 7: arsh64 r7, r3
        insn(0x0f, 5, 6, 0, 0),    // pc 8: add r5, r6
        insn(0x0f, 5, 7, 0, 0),    // pc 9: add r5, r7
        // div/mod (reg & imm) while Rcx == host_r10:
        insn(0x3f, 5, 4, 0, 0),    // pc 10: div64 r5, r4
        insn(0x97, 5, 0, 0, 100),  // pc 11: mod64 r5, 100
        // Reload stack slot right after div/mod (relies on Rcx == host_r10!):
        insn(0x79, 0, 10, -32, 0), // pc 12: ldxdw r0, [r10-32]
        insn(0x0f, 0, 5, 0, 0),    // pc 13: add r0, r5
        insn(0x95, 0, 0, 0, 0),    // pc 14: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
            .expect("compile r31a shifts+divmod");
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        input[0..8].copy_from_slice(&100u64.to_le_bytes());
        input[8..16].copy_from_slice(&(-64i64 as u64).to_le_bytes());
        heap[0..8].copy_from_slice(&256u64.to_le_bytes());
        let mut regs = [0u64; 11];
        regs[1] = MM_INPUT_START;
        regs[2] = MM_HEAP_START;
        regs[3] = 3;
        regs[4] = 7;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = make_ctx(&regs, &mut stack, &mut heap, &mut input);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec")
        };
        assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy}");
        // r5 = 100 << 3 = 800; r6 = 256 >> 3 = 32; r7 = (-64) >> 3 = -8
        // sum = 824; 824 / 7 = 117; 117 % 100 = 17; + 7 (from stack) = 24
        assert_eq!(u64::from_le_bytes(heap[8..16].try_into().unwrap()), 800, "lazy={lazy}");
        assert_eq!(ctx.regs[0], 24, "lazy={lazy}");

        // Div-by-zero trap leaves clean DivideByZero exit code!
        regs[4] = 0;
        let mut ctx_z = make_ctx(&regs, &mut stack, &mut heap, &mut input);
        let rc_z = unsafe {
            prog.run_with_text(&mut ctx_z, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec trap")
        };
        assert_eq!(rc_z, SbpfExitCode::DivideByZero, "lazy={lazy}");
    }
}

/// Pass 31B: `LBL_RCE_RESOLVE_CONST_{R,W}` (`[rbp-48] = span_m1`, `bias = -span_m1`):
/// exercises non-specialized constant span=20 (`span_m1 = 19`) across:
/// - fixed-region hit + subsequent stack access (proving `Rcx == host_r10` preserved!)
/// - L1 TLB hit (`va = 0x5_0000_0000`)
/// - exact OOB boundary (`len = 19` rejected, `len = 20` accepted)
/// - read-only CoW rejection (`write_len = 0` rejected on `CONST_W`)!
#[test]
fn test_r31b_rce_const_fixed_l1_oob_cow_and_rcx_preservation() {
    let text = pack(&[
        insn(0x7b, 10, 2, -16, 0), // pc 0: stxdw [r10-16], r2
        insn(0x79, 3, 1, 0, 0),    // pc 1: ldxdw r3, [r1+0]   (RCE_CONST_W span=20)
        insn(0x7b, 1, 2, 12, 0),   // pc 2: stxdw [r1+12], r2
        insn(0x79, 4, 10, -16, 0), // pc 3: ldxdw r4, [r10-16] (uses Rcx directly!)
        insn(0xbf, 0, 3, 0, 0),    // pc 4: mov r0, r3
        insn(0x0f, 0, 4, 0, 0),    // pc 5: add r0, r4
        insn(0x95, 0, 0, 0, 0),    // pc 6: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
            .expect("compile r31b const rce");
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 64];
        let mut input = vec![0u8; 64];
        heap[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

        // 1. Exact fixed-region boundary HIT (`len == 20`, MM_HEAP_START = fixed_regions[3]):
        let mut regs = [0u64; 11];
        regs[1] = MM_HEAP_START;
        regs[2] = 0xAAAA_BBBB_CCCC_DDDDu64;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = make_ctx(&regs, &mut stack, &mut heap[..20], &mut input);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec")
        };
        assert_eq!(rc, SbpfExitCode::Ok, "fixed exact len=20 lazy={lazy}");
        assert_eq!(
            u64::from_le_bytes(heap[12..20].try_into().unwrap()),
            0xAAAA_BBBB_CCCC_DDDDu64,
            "lazy={lazy}"
        );
        assert_eq!(
            ctx.regs[0],
            0x1122_3344_5566_7788u64.wrapping_add(0xAAAA_BBBB_CCCC_DDDDu64),
            "lazy={lazy}"
        );

        // 2. Exact fixed-region OOB (`len == 19`, 1 byte too short!):
        let mut ctx_oob = make_ctx(&regs, &mut stack, &mut heap[..19], &mut input);
        let rc_oob = unsafe {
            prog.run_with_text(&mut ctx_oob, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec oob")
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation, "fixed OOB len=19 lazy={lazy}");

        // 3. Read-only region (`write_len == 0`) rejected on `CONST_W`:
        let mut ctx_ro = make_ctx(&regs, &mut stack, &mut heap[..20], &mut input);
        ctx_ro.fixed_regions[3].write_len = 0;
        ctx_ro.sync_fixed_fast();
        let rc_ro = unsafe {
            prog.run_with_text(&mut ctx_ro, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec ro")
        };
        assert_eq!(rc_ro, SbpfExitCode::AccessViolation, "fixed RO lazy={lazy}");

        // 4. L1 TLB hit (`va = 0x5_0000_0000`, outside fixed slots 0..4):
        let mut ext = vec![0u8; 64];
        ext[0..8].copy_from_slice(&777u64.to_le_bytes());
        let va = 0x5_0000_0000u64;
        regs[1] = va;
        regs[2] = 223;
        let mut ctx_l1 = make_ctx(&regs, &mut stack, &mut heap[..20], &mut input);
        ctx_l1.tlb[tlb_bucket(va)] = TlbEntry {
            vaddr: va,
            read_len: 20,
            write_len: 20,
            host_ptr: ext.as_mut_ptr() as u64,
        };
        let rc_l1 = unsafe {
            prog.run_with_text(&mut ctx_l1, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec l1")
        };
        assert_eq!(rc_l1, SbpfExitCode::Ok, "L1 exact len=20 lazy={lazy}");
        assert_eq!(u64::from_le_bytes(ext[12..20].try_into().unwrap()), 223, "lazy={lazy}");
        assert_eq!(ctx_l1.regs[0], 1000, "lazy={lazy}");
    }
}

/// Pass 31A: Hoisted 2-stream loop + overlap bailout both restore `Rcx == host_r10`!
#[test]
fn test_r31a_hoisted_loops_and_bailout_preserve_rcx() {
    let text = pack(&[
        insn(0x7b, 10, 4, -24, 0), // pc 0: stxdw [r10-24], r4
        insn(0xb7, 5, 0, 0, 0),    // pc 1: mov r5, 0
        // Loop at pc 2..7:
        insn(0x79, 6, 1, 0, 0),    // pc 2: ldxdw r6, [r1+0]
        insn(0x7b, 2, 6, 0, 0),    // pc 3: stxdw [r2+0], r6
        insn(0x07, 1, 0, 0, 8),    // pc 4: add r1, 8
        insn(0x07, 2, 0, 0, 8),    // pc 5: add r2, 8
        insn(0x07, 5, 0, 0, 1),    // pc 6: add r5, 1
        insn(0xad, 5, 3, -6, 0),   // pc 7: jlt r5, r3, -6 (-> pc 2)
        // Post-loop stack access relies on canonical Rcx == host_r10!
        insn(0x79, 0, 10, -24, 0), // pc 8: ldxdw r0, [r10-24]
        insn(0x0f, 0, 6, 0, 0),    // pc 9: add r0, r6
        insn(0x95, 0, 0, 0, 0),    // pc 10: exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
            .expect("compile r31a loop");
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        for i in 0..8u64 {
            input[(i * 8) as usize..((i + 1) * 8) as usize].copy_from_slice(&(100 + i).to_le_bytes());
        }
        // Fast path (non-overlapping):
        let mut regs = [0u64; 11];
        regs[1] = MM_INPUT_START;
        regs[2] = MM_HEAP_START;
        regs[3] = 8;
        regs[4] = 500;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = make_ctx(&regs, &mut stack, &mut heap, &mut input);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec fast")
        };
        assert_eq!(rc, SbpfExitCode::Ok, "fast loop lazy={lazy}");
        assert_eq!(ctx.regs[0], 607, "lazy={lazy}");

        // Slow bailout path (overlapping src == dst + 8):
        regs[1] = MM_HEAP_START;
        regs[2] = MM_HEAP_START + 8;
        regs[3] = 4;
        regs[4] = 900;
        let mut ctx_ov = make_ctx(&regs, &mut stack, &mut heap, &mut input);
        let rc_ov = unsafe {
            prog.run_with_text(&mut ctx_ov, 0, &text, &|_| false, &|_| None, test_tramp)
                .expect("exec ov")
        };
        assert_eq!(rc_ov, SbpfExitCode::Ok, "bailout loop lazy={lazy}");
        assert_eq!(ctx_ov.regs[0], 900 + 100, "lazy={lazy}");
    }
}
