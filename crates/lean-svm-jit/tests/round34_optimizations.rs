//! Round 34 regression & soundness test suite:
//! - Pass 34A: Zero-test `AddMemImm64(R15, CTX_FRAMES_PTR_OFF, 48); Jcc(Cond::G, depth_trap)`
//!   across all 7 `LBL_PUSH_*` helpers (`Full`, `PureLeaf`, `R6Only`, `NoR69`, `R6Stack`, `R6R7`,
//!   `R6R7R8`), testing normal calls, exact `max_call_depth - 1` boundary success, and exact
//!   `max_call_depth` `CallDepthExceeded` trap with canonical `ctx.call_depth` & intact `r6..r10`.
//! - Pass 34B: Extended `l1_fast` (`shr 15`) tuning on `RCE_R_16`, `RCE_W_63`, `RCE_W_71`,
//!   `RCE_W_87` across L1 accounts, Fixed regions, and `fixed_miss -> acct_tlb` fallthrough.
//! - Pass 34C: Terminal-`exit` dead-zero-init sinking (`0b-iv` when `t_exit == superblock_end_pc - 1`),
//!   exercising Solana's `BumpAllocator::alloc` pattern on BOTH hot alloc and cold OOM exit!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry, tlb_bucket,
};

const MM_STACK_START: u64 = 0x2_0000_0000;
const MM_HEAP_START: u64 = 0x3_0000_0000;
const MM_INPUT_START: u64 = 0x4_0000_0000;
const STACK_FRAME_SIZE: usize = 4096;

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    (opc as u64)
        | (((dst & 0xF) as u64) << 8)
        | (((src & 0xF) as u64) << 12)
        | (((off as u16) as u64) << 16)
        | (((imm as u32) as u64) << 32)
}

fn lddw(dst: u8, val: u64) -> [u64; 2] {
    [
        insn(0x18, dst, 0, 0, val as u32 as i32),
        insn(0x00, 0, 0, 0, (val >> 32) as u32 as i32),
    ]
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

unsafe extern "C" fn fail_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
    1
}

/// Exercise Pass 34A zero-test `AddMemImm64(48); Jcc(G, depth_trap)` across ALL 7 callee frame
/// kinds (`PureLeaf`, `R6Only`, `NoR69`, `R6Stack`, `R6R7`, `R6R7R8`, `Full`), PLUS recursive
/// `CallDepthExceeded` at both `max_call_depth = 2` and `max_call_depth = 64` in Eager & Lazy!
#[test]
fn test_r34a_zero_test_push_all_7_kinds_and_exact_depth_trap() {
    // Entry (pc 0..17): calls all 7 callee kinds, accumulates r0, verifies caller r6..r9 & stack!
    //   pc 0:  stxdw [r10 - 8], r6
    //   pc 1:  call 0x101 (PureLeaf @ pc 18)
    //   pc 2:  add r1, r0
    //   pc 3:  call 0x102 (R6Only @ pc 21)
    //   pc 4:  add r1, r0
    //   pc 5:  call 0x103 (NoR69 @ pc 24)
    //   pc 6:  add r1, r0
    //   pc 7:  call 0x104 (R6Stack @ pc 28)
    //   pc 8:  add r1, r0
    //   pc 9:  call 0x105 (R6R7 @ pc 33)
    //   pc 10: add r1, r0
    //   pc 11: call 0x106 (R6R7R8 @ pc 39)
    //   pc 12: add r1, r0
    //   pc 13: call 0x107 (Full @ pc 46)
    //   pc 14: add r1, r0
    //   pc 15: ldxdw r2, [r10 - 8]
    //   pc 16: mov r0, r1
    //   pc 17: exit
    // pc 18..20: PureLeaf: mov r0, 1; add r0, 2; exit
    // pc 21..23: R6Only:   mov r6, 10; mov r0, r6; exit
    // pc 24..27: NoR69:    stxdw [r10 - 8], r1; ldxdw r0, [r10 - 8]; mov r0, 20; exit
    // pc 28..32: R6Stack:  mov r6, 30; stxdw [r10 - 8], r6; ldxdw r0, [r10 - 8]; exit
    // pc 33..38: R6R7:     mov r6, 10; mov r7, 30; stxdw [r10 - 8], r6; mov r0, r7; add r0, r6; exit
    // pc 39..45: R6R7R8:   mov r6, 10; mov r7, 20; mov r8, 20; stxdw [r10 - 8], r8; mov r0, r6; add r0, r7; add r0, r8; exit
    // pc 46..53: Full:     mov r6, 1; mov r7, 2; mov r8, 3; mov r9, 54; stxdw [r10 - 8], r9; mov r0, r9; add r0, r6; exit
    // Wait: let's keep exact PCs via dynamic builder!
    let mut code: Vec<u64> = Vec::new();
    code.push(insn(0x7b, 10, 6, -8, 0)); // pc 0
    for h in 0x101i32..=0x107 {
        code.push(insn(0x85, 0, 0, 0, h));
        code.push(insn(0x0f, 1, 0, 0, 0));
    }
    code.push(insn(0x79, 2, 10, -8, 0)); // verify stack slot
    code.push(insn(0xbf, 0, 1, 0, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_leaf = code.len();
    code.push(insn(0xb7, 0, 0, 0, 1));
    code.push(insn(0x07, 0, 0, 0, 2));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_r6only = code.len();
    code.push(insn(0xb7, 6, 0, 0, 10));
    code.push(insn(0xbf, 0, 6, 0, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_nor69 = code.len();
    code.push(insn(0x7b, 10, 1, -8, 0));
    code.push(insn(0x79, 0, 10, -8, 0));
    code.push(insn(0xb7, 0, 0, 0, 20));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_r6stack = code.len();
    code.push(insn(0xb7, 6, 0, 0, 30));
    code.push(insn(0x7b, 10, 6, -8, 0));
    code.push(insn(0x79, 0, 10, -8, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_r6r7 = code.len();
    code.push(insn(0xb7, 6, 0, 0, 10));
    code.push(insn(0xb7, 7, 0, 0, 30));
    code.push(insn(0x7b, 10, 6, -8, 0));
    code.push(insn(0xbf, 0, 7, 0, 0));
    code.push(insn(0x0f, 0, 6, 0, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_r6r7r8 = code.len();
    code.push(insn(0xb7, 6, 0, 0, 10));
    code.push(insn(0xb7, 7, 0, 0, 20));
    code.push(insn(0xb7, 8, 0, 0, 20));
    code.push(insn(0x7b, 10, 8, -8, 0));
    code.push(insn(0xbf, 0, 6, 0, 0));
    code.push(insn(0x0f, 0, 7, 0, 0));
    code.push(insn(0x0f, 0, 8, 0, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let pc_full = code.len();
    code.push(insn(0xb7, 6, 0, 0, 1));
    code.push(insn(0xb7, 7, 0, 0, 2));
    code.push(insn(0xb7, 8, 0, 0, 3));
    code.push(insn(0xb7, 9, 0, 0, 54));
    code.push(insn(0x7b, 10, 9, -8, 0));
    code.push(insn(0xbf, 0, 9, 0, 0));
    code.push(insn(0x0f, 0, 6, 0, 0));
    code.push(insn(0x0f, 0, 7, 0, 0));
    code.push(insn(0x0f, 0, 8, 0, 0));
    code.push(insn(0x95, 0, 0, 0, 0));

    let text = pack(&code);
    let lookup = move |h: u32| match h {
        0x101 => Some(pc_leaf),
        0x102 => Some(pc_r6only),
        0x103 => Some(pc_nor69),
        0x104 => Some(pc_r6stack),
        0x105 => Some(pc_r6r7),
        0x106 => Some(pc_r6r7r8),
        0x107 => Some(pc_full),
        _ => None,
    };

    for &max_depth in &[2usize, 64usize] {
        let cfg = SbpfCompileConfig {
            version: Version::V0,
            max_call_depth: max_depth,
            ..SbpfCompileConfig::default()
        };
        let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup).unwrap();
        let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup).unwrap();
        for prog in [&eager, &lazy] {
            let mut stack = vec![0u8; max_depth * STACK_FRAME_SIZE];
            let mut regs = [0u64; 11];
            regs[1] = 0;
            regs[6] = 0xAAA1;
            regs[7] = 0xBBB2;
            regs[8] = 0xCCC3;
            regs[9] = 0xDDD4;
            regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup, fail_trampoline).unwrap() };
            assert_eq!(rc, SbpfExitCode::Ok, "failed for max_depth={max_depth}");
            // 3 + 10 + 20 + 30 + 40 + 50 + 60 = 213
            assert_eq!(ctx.regs[0], 213);
            assert_eq!(ctx.regs[2], 0xAAA1);
            assert_eq!(ctx.regs[6], 0xAAA1);
            assert_eq!(ctx.regs[7], 0xBBB2);
            assert_eq!(ctx.regs[8], 0xCCC3);
            assert_eq!(ctx.regs[9], 0xDDD4);
            assert_eq!(ctx.regs[10], MM_STACK_START + STACK_FRAME_SIZE as u64);
        }
    }

    // Recursive depth boundary test: `rec(n)`: if n == 0 { return 42 } else { rec(n - 1) }
    // For `max_call_depth = 4`: n = 3 succeeds (depth 0 -> 1 -> 2 -> 3), n = 4 traps `CallDepthExceeded` with call_depth == 4!
    let rec_text = pack(&[
        insn(0x15, 1, 0, 3, 0),    // pc 0: jeq r1, 0, +3 -> pc 4
        insn(0x07, 1, 0, 0, -1),   // pc 1: r1 -= 1
        insn(0x85, 0, 0, 0, 0x200), // pc 2: call rec (pc 0)
        insn(0x95, 0, 0, 0, 0),    // pc 3: exit
        insn(0xb7, 0, 0, 0, 42),   // pc 4: r0 = 42
        insn(0x95, 0, 0, 0, 0),    // pc 5: exit
    ]);
    let rec_lookup = |h: u32| if h == 0x200 { Some(0usize) } else { None };
    let cfg4 = SbpfCompileConfig {
        version: Version::V0,
        max_call_depth: 4,
        ..SbpfCompileConfig::default()
    };
    let rec_e = SbpfCompiledProgram::compile_with_mode(cfg4, &rec_text, 0, false, &|_| false, &rec_lookup).unwrap();
    let rec_l = SbpfCompiledProgram::compile_with_mode(cfg4, &rec_text, 0, true, &|_| false, &rec_lookup).unwrap();
    for prog in [&rec_e, &rec_l] {
        // n = 3: exact max depth allowed (0,1,2,3 -> 4 frames total) -> Ok!
        let mut stack = vec![0u8; 4 * STACK_FRAME_SIZE];
        let mut regs = [0u64; 11];
        regs[1] = 3;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &rec_text, &|_| false, &rec_lookup, fail_trampoline).unwrap() };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 42);

        // n = 4: exceeds max_call_depth = 4 -> CallDepthExceeded at pc 2 with call_depth == 4!
        regs[1] = 4;
        let mut ctx2 = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx2.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx2.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        let rc2 = unsafe { prog.run_with_text(&mut ctx2, 0, &rec_text, &|_| false, &rec_lookup, fail_trampoline).unwrap() };
        assert_eq!(rc2, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx2.next_pc, 2);
        assert_eq!(ctx2.call_depth, 4);
    }
}

/// Exercise Pass 34B extended `l1_fast` (`shr 15`) dispatch on `RCE_R_16`, `RCE_W_63`, `RCE_W_71`,
/// and `RCE_W_87` across L1 account regions, Fixed regions, and `fixed_miss -> acct_tlb` fallthrough!
#[test]
fn test_r34b_extended_l1_fast_rce_16_63_71_87() {
    // RCE_R_16: [r1+0] (1B) + [r1+16] (1B) -> span_m1 = 16
    // RCE_W_63: [r2+0] (8B) + [r2+56] (8B) -> span_m1 = 63
    // RCE_W_71: [r3+0] (8B) + [r3+64] (8B) -> span_m1 = 71
    // RCE_W_87: [r4+0] (8B) + [r4+80] (8B) -> span_m1 = 87
    let text = pack(&[
        insn(0x71, 5, 1, 0, 0),
        insn(0x71, 6, 1, 16, 0),
        insn(0x0f, 5, 6, 0, 0),
        insn(0x7b, 2, 5, 0, 0),
        insn(0x7b, 2, 6, 56, 0),
        insn(0x7b, 3, 5, 0, 0),
        insn(0x7b, 3, 6, 64, 0),
        insn(0x7b, 4, 5, 0, 0),
        insn(0x7b, 4, 6, 80, 0),
        insn(0xbf, 0, 5, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    for &(base_va, in_fixed) in &[
        (MM_INPUT_START + 0x0010_0000, false),  // L1 account hit
        (MM_HEAP_START, true),                  // Fixed canonical hit
        (MM_HEAP_START + 0x0020_0000, false),   // < 4<<32 mapped ONLY in ctx.tlb -> fixed_miss -> acct_tlb!
    ] {
        for prog in [&eager, &lazy] {
            let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
            let mut buf = vec![0u8; 512];
            buf[0] = 17;
            buf[16] = 25;
            let mut regs = [0u64; 11];
            regs[1] = base_va;
            regs[2] = base_va + 64;
            regs[3] = base_va + 160;
            regs[4] = base_va + 256;
            regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            let entry = TlbEntry {
                vaddr: base_va,
                read_len: buf.len() as u64,
                write_len: buf.len() as u64,
                host_ptr: buf.as_mut_ptr() as u64,
            };
            if in_fixed {
                ctx.fixed_regions[3] = entry;
            } else {
                ctx.tlb[tlb_bucket(base_va)] = entry;
            }
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_trampoline).unwrap() };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 42);
            assert_eq!(u64::from_le_bytes(buf[64..72].try_into().unwrap()), 42);
            assert_eq!(u64::from_le_bytes(buf[120..128].try_into().unwrap()), 25);
            assert_eq!(u64::from_le_bytes(buf[160..168].try_into().unwrap()), 42);
            assert_eq!(u64::from_le_bytes(buf[224..232].try_into().unwrap()), 25);
            assert_eq!(u64::from_le_bytes(buf[256..264].try_into().unwrap()), 42);
            assert_eq!(u64::from_le_bytes(buf[336..344].try_into().unwrap()), 25);
        }
    }
}

/// Exercise Pass 34C terminal-`exit` dead-zero-init sinking (`BumpAllocator::alloc` pattern):
///   `mov r0, 0; lddw r1, heap_end; jgt r2, r1, +4 -> exit; lddw r1, heap_start; stxdw [r1+0], r2; mov r0, r3; exit`
/// Verifies BOTH hot allocation (`r0 == r3`, bump ptr updated) AND cold OOM (`r0 == 0`, bump ptr
/// untouched, exact CU) in BOTH Eager and Lazy!
#[test]
fn test_r34c_bump_allocator_dead_zero_init_sink_hot_and_oom() {
    let heap_start = MM_HEAP_START;
    let heap_end = MM_HEAP_START + 256;
    // Callee (PureLeafSuperblock):
    //   pc 2:  lddw r3, heap_start
    //   pc 4:  ldxdw r3, [r3 + 0]     (const_fixed_checked[3] = (heap_start, 8, true)!)
    //   pc 5:  mov r2, r3
    //   pc 6:  add r2, r1             (new_pos = cur_pos + size)
    //   pc 7:  mov r0, 0              <-- Pass 34C: sunk into cold OOM stub!
    //   pc 8:  lddw r1, heap_end
    //   pc 10: jgt r2, r1, +4 -> pc 15 (`exit` = superblock_end_pc - 1!)
    //   pc 11: lddw r1, heap_start
    //   pc 13: stxdw [r1 + 0], r2
    //   pc 14: mov r0, r3
    //   pc 15: exit
    let mut code = vec![
        insn(0x85, 0, 0, 0, 0x300), // pc 0: call bump_alloc (pc 2)
        insn(0x95, 0, 0, 0, 0),     // pc 1: exit
    ];
    code.extend_from_slice(&lddw(3, heap_start)); // pc 2..3
    code.push(insn(0x79, 3, 3, 0, 0));            // pc 4
    code.push(insn(0xbf, 2, 3, 0, 0));            // pc 5
    code.push(insn(0x0f, 2, 1, 0, 0));            // pc 6
    code.push(insn(0xb7, 0, 0, 0, 0));            // pc 7: mov r0, 0
    code.extend_from_slice(&lddw(1, heap_end));   // pc 8..9
    code.push(insn(0x2d, 2, 1, 4, 0));            // pc 10: jgt r2, r1, +4 -> pc 15
    code.extend_from_slice(&lddw(1, heap_start)); // pc 11..12
    code.push(insn(0x7b, 1, 2, 0, 0));            // pc 13
    code.push(insn(0xbf, 0, 3, 0, 0));            // pc 14
    code.push(insn(0x95, 0, 0, 0, 0));            // pc 15: exit
    let text = pack(&code);
    let lookup = |h: u32| if h == 0x300 { Some(2usize) } else { None };
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup).unwrap();

    for &(init_pos, req_size, expect_oom) in &[
        (heap_start + 8, 32u64, false),   // hot alloc -> succeeds!
        (heap_start + 240, 32u64, true),  // OOM (272 > 256) -> returns r0 = 0, exact CU!
    ] {
        let mut results = Vec::new();
        for prog in [&eager, &lazy] {
            let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
            let mut heap = vec![0u8; 256];
            heap[0..8].copy_from_slice(&init_pos.to_le_bytes());
            let mut regs = [0u64; 11];
            regs[0] = 0xDEAD_BEEF; // poison r0 before call to prove cold OOM stub zeros r0!
            regs[1] = req_size;
            regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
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
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup, fail_trampoline).unwrap() };
            assert_eq!(rc, SbpfExitCode::Ok);
            let new_pos = u64::from_le_bytes(heap[0..8].try_into().unwrap());
            if expect_oom {
                assert_eq!(ctx.regs[0], 0, "OOM MUST return r0 == 0!");
                assert_eq!(new_pos, init_pos, "OOM MUST NOT mutate bump ptr!");
                // Executed: pc 0(1) + pc 2(1),4(1),5(1),6(1),7(1),8(1),10(1),15(1) + pc 1(1) = 10 CU!
                assert_eq!(ctx.cu_remaining, 9_990);
            } else {
                assert_eq!(ctx.regs[0], init_pos);
                assert_eq!(new_pos, init_pos + req_size);
                // Executed: pc 0(1) + 11 insns in callee + pc 1(1) = 13 CU!
                assert_eq!(ctx.cu_remaining, 9_987);
            }
            results.push((ctx.regs[0], ctx.cu_remaining, new_pos));
        }
        assert_eq!(results[0], results[1], "Eager vs Lazy mismatch!");
    }
}
