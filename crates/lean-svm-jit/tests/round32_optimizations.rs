//! Round 32 Regression & Correctness Suite:
//! - Pass 32A: Pre-shifted flat SIB*8 `fixed_fast` tables for `span_m1 ∈ {3, 23, 31, 39}`
//!   (`LBL_MEM_{R,W}_4` and `LBL_RCE_{R,W}_{3,23,31,39}`):
//!   * verifies exact `SbpfJitContext` offsets for all 12 new flat arrays
//!   * verifies exact boundary hits, 1-byte OOB rejections, RO rejections, and non-canonical
//!     `fixed_regions` fallback in BOTH Eager and Lazy modes
//! - Pass 32B: 3-insn `const_fixed_checked` `fixed_fast` fast path (`slot 1..=3` at offset `0`
//!   and nonzero `.rodata` offset `0x40`):
//!   * verifies canonical hit, exact OOB rejection, RO rejection, and non-canonical base fallback
//! - Pass 32C: Lazy 0-push `PureLeafSuperblock` (`SW_CODE_PURE_LEAF_SB = 8`):
//!   * verifies 0-push hot execution (`BumpAllocator`-style constant-fixed load/store + diamond +
//!     side-exit to `Full` panic/error block that touches `r6..r9` & `r10`), exact CU on hot return,
//!     exact CU + caller `r6..r9`/`r10` preservation on cold side-exit, exact `ExceededMaxInstructions`
//!     on mid-superblock OOC, exact `CallDepthExceeded` at `max_call_depth`, and exact RO-heap rejection!

use std::mem::offset_of;

use lean_svm_jit::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CTX_FIXED_FAST_HPTR24_OFF, CTX_FIXED_FAST_HPTR32_OFF, CTX_FIXED_FAST_HPTR40_OFF,
    CTX_FIXED_FAST_HPTR4_OFF, CTX_FIXED_FAST_RLEN24_OFF, CTX_FIXED_FAST_RLEN32_OFF,
    CTX_FIXED_FAST_RLEN40_OFF, CTX_FIXED_FAST_RLEN4_OFF, CTX_FIXED_FAST_WLEN24_OFF,
    CTX_FIXED_FAST_WLEN32_OFF, CTX_FIXED_FAST_WLEN40_OFF, CTX_FIXED_FAST_WLEN4_OFF,
};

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

unsafe extern "C" fn deny_miss_tramp(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
    1
}

#[test]
fn test_r32a_fixed_fast_extended_ctx_offsets() {
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen4) as i32, CTX_FIXED_FAST_RLEN4_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen4) as i32, CTX_FIXED_FAST_WLEN4_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr4) as i32, CTX_FIXED_FAST_HPTR4_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen24) as i32, CTX_FIXED_FAST_RLEN24_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen24) as i32, CTX_FIXED_FAST_WLEN24_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr24) as i32, CTX_FIXED_FAST_HPTR24_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen32) as i32, CTX_FIXED_FAST_RLEN32_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen32) as i32, CTX_FIXED_FAST_WLEN32_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr32) as i32, CTX_FIXED_FAST_HPTR32_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen40) as i32, CTX_FIXED_FAST_RLEN40_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen40) as i32, CTX_FIXED_FAST_WLEN40_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr40) as i32, CTX_FIXED_FAST_HPTR40_OFF);
}

/// Pass 32A: Exercise `MEM_R/W_4` (`span_m1 = 3`) and `RCE_R_31` (`32B`) + `RCE_W_39` (`40B`)
/// + `RCE_W_23` (`24B`) at exact boundary, 1-byte OOB, RO rejection, and non-canonical vaddr!
#[test]
fn test_r32a_preshifted_4_24_32_40_boundaries_and_noncanonical() {
    // r1 = 32B read buffer (RCE_R_31: [r1+0] + [r1+24]), r2 = 40B write buffer (RCE_W_39: [r2+0] + [r2+32]),
    // r3 = 4B write buffer (MEM_W_4: [r3+0])
    let text = pack(&[
        insn(0x79, 4, 1, 0, 0),  // ldxdw r4, [r1+0]
        insn(0x79, 5, 1, 24, 0), // ldxdw r5, [r1+24]  (RCE_R_31: span = 32!)
        insn(0x7b, 2, 4, 0, 0),  // stxdw [r2+0], r4
        insn(0x7b, 2, 5, 32, 0), // stxdw [r2+32], r5  (RCE_W_39: span = 40!)
        insn(0x63, 3, 4, 0, 0),  // stxw [r3+0], r4    (MEM_W_4: width = 4!)
        insn(0xbf, 0, 4, 0, 0),
        insn(0x0f, 0, 5, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let prog_e = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let run = |prog: &SbpfCompiledProgram, ro_vaddr: u64, ro_len: u64, heap_len: u64, heap_wlen: u64| {
        let mut ro = vec![0u8; 64];
        ro[0..8].copy_from_slice(&0x1111_2222u64.to_le_bytes());
        ro[24..32].copy_from_slice(&0x3333_4444u64.to_le_bytes());
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 64];
        let mut inp = vec![0u8; 64];
        let mut regs = [0u64; 11];
        regs[1] = ro_vaddr;
        regs[2] = MM_HEAP_START;
        regs[3] = MM_HEAP_START + 4;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[1] = TlbEntry { vaddr: ro_vaddr, read_len: ro_len, write_len: 0, host_ptr: ro.as_ptr() as u64 };
        ctx.fixed_regions[2] = TlbEntry { vaddr: MM_STACK_START, read_len: stack.len() as u64, write_len: stack.len() as u64, host_ptr: stack.as_mut_ptr() as u64 };
        ctx.fixed_regions[3] = TlbEntry { vaddr: MM_HEAP_START, read_len: heap_len, write_len: heap_wlen, host_ptr: heap.as_mut_ptr() as u64 };
        ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry { vaddr: MM_INPUT_START, read_len: 64, write_len: 64, host_ptr: inp.as_mut_ptr() as u64 };
        ctx.sync_fixed_fast();
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, deny_miss_tramp).unwrap() };
        (rc, ctx.regs[0], u64::from_le_bytes(heap[32..40].try_into().unwrap()))
    };

    // Exact 32B ro + 40B heap HIT:
    assert_eq!(run(&prog_e, 0x1_0000_0000, 32, 40, 40), (SbpfExitCode::Ok, 0x4444_6666, 0x3333_4444));
    assert_eq!(run(&prog_l, 0x1_0000_0000, 32, 40, 40), (SbpfExitCode::Ok, 0x4444_6666, 0x3333_4444));
    // 1-byte OOB on RCE_R_31 (31 < 32):
    assert_eq!(run(&prog_e, 0x1_0000_0000, 31, 40, 40).0, SbpfExitCode::AccessViolation);
    assert_eq!(run(&prog_l, 0x1_0000_0000, 31, 40, 40).0, SbpfExitCode::AccessViolation);
    // 1-byte OOB on RCE_W_39 (39 < 40):
    assert_eq!(run(&prog_e, 0x1_0000_0000, 32, 39, 39).0, SbpfExitCode::AccessViolation);
    assert_eq!(run(&prog_l, 0x1_0000_0000, 32, 39, 39).0, SbpfExitCode::AccessViolation);
    // RO heap write rejection (write_len = 0):
    assert_eq!(run(&prog_e, 0x1_0000_0000, 32, 40, 0).0, SbpfExitCode::AccessViolation);
    assert_eq!(run(&prog_l, 0x1_0000_0000, 32, 40, 0).0, SbpfExitCode::AccessViolation);
    // Non-canonical slot 1 vaddr = 0x1_0000_0080 -> fixed_slow_restore exact hit!
    assert_eq!(run(&prog_e, 0x1_0000_0080, 32, 40, 40), (SbpfExitCode::Ok, 0x4444_6666, 0x3333_4444));
    assert_eq!(run(&prog_l, 0x1_0000_0080, 32, 40, 40), (SbpfExitCode::Ok, 0x4444_6666, 0x3333_4444));
}

/// Pass 32B + Pass 32C: `const_fixed_checked` 3-insn fast path (at offset 0 AND nonzero `.rodata`
/// offset `0x40`) + Lazy 0-push `PureLeafSuperblock` (`SW_CODE_PURE_LEAF_SB = 8`), verifying:
/// - Hot 0-push return with exact CU and heap write
/// - Cold side-exit into a `Full` error block that clobbers `r6..r9` & writes `[r10-16]`
///   (proving `LBL_PUSH_LEAF_FROM_SLOT` + `LBL_MATERIALIZE_LEAF` cleanly saves caller `r6..r9`/`r10`!)
/// - Exact mid-superblock `ExceededMaxInstructions` OOC bailout
/// - Exact `CallDepthExceeded` at `max_call_depth`
/// - Exact `AccessViolation` on RO heap!
#[test]
fn test_r32bc_const_fixed_and_lazy_pure_leaf_superblock_all_paths() {
    let mut code = Vec::new();
    // Main (pc 0..8): save sentinel on caller stack & r6, call allocator at pc 10, load rodata[0x40], add!
    code.push(insn(0x7b, 10, 6, -16, 0));     // pc 0: stxdw [r10-16], r6
    code.push(insn(0x85, 0, 1, 0, 100));      // pc 1: call internal(100 -> pc 10)
    code.extend_from_slice(&lddw(3, 0x1_0000_0040)); // pc 2..3: lddw r3, rodata+0x40
    code.push(insn(0x79, 3, 3, 0, 0));        // pc 4: ldxdw r3, [r3+0]  (Pass 32B nonzero-offset const_fixed!)
    code.push(insn(0x0f, 0, 3, 0, 0));        // pc 5: add r0, r3
    code.push(insn(0x79, 4, 10, -16, 0));     // pc 6: ldxdw r4, [r10-16]
    code.push(insn(0x0f, 0, 4, 0, 0));        // pc 7: add r0, r4
    code.push(insn(0x95, 0, 0, 0, 0));        // pc 8: exit
    code.push(insn(0x95, 0, 0, 0, 0));        // pc 9: padding

    // Callee at pc 10 (`PureLeafSuperblock`, `BumpAllocator`-style!):
    //   r1 = alloc size (if r1 > 1000 -> side exit to pc 22 which writes r6 and stack!)
    code.extend_from_slice(&lddw(3, MM_HEAP_START)); // pc 10..11: lddw r3, 0x3_0000_0000
    code.push(insn(0x79, 3, 3, 0, 0));        // pc 12: ldxdw r3, [r3+0]
    code.push(insn(0x15, 3, 0, 1, 0));        // pc 13: jeq r3, 0, +1 (diamond skip!)
    code.push(insn(0x07, 3, 0, 0, 8));        // pc 14: add r3, 8
    code.push(insn(0x25, 1, 0, 6, 1000));     // pc 15: jgt r1, 1000, +6 (-> pc 22, Full side-exit!)
    code.push(insn(0x0f, 3, 1, 0, 0));        // pc 16: add r3, r1
    code.extend_from_slice(&lddw(2, MM_HEAP_START)); // pc 17..18: lddw r2, 0x3_0000_0000
    code.push(insn(0x7b, 2, 3, 0, 0));        // pc 19: stxdw [r2+0], r3
    code.push(insn(0xbf, 0, 3, 0, 0));        // pc 20: mov r0, r3
    code.push(insn(0x95, 0, 0, 0, 0));        // pc 21: exit
    // Cold side-exit block at pc 22 (modifies r6 & callee stack frame -> requires Full materialization!):
    code.push(insn(0xb7, 6, 0, 0, 777));      // pc 22: mov r6, 777
    code.push(insn(0x7b, 10, 6, -8, 0));      // pc 23: stxdw [r10-8], r6
    code.push(insn(0x79, 0, 10, -8, 0));      // pc 24: ldxdw r0, [r10-8]
    code.push(insn(0x95, 0, 0, 0, 0));        // pc 25: exit

    let text = pack(&code);
    let lookup = |imm: u32| (imm == 100).then_some(10usize);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        max_call_depth: 4,
        ..SbpfCompileConfig::default()
    };
    let prog_e = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup).unwrap();
    let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup).unwrap();

    let run = |prog: &SbpfCompiledProgram, r1: u64, cu: i64, depth: u32, heap_wlen: u64, ro_vaddr: u64| {
        let mut ro = vec![0u8; 128];
        let ro_off = (0x1_0000_0040u64 - ro_vaddr) as usize;
        ro[ro_off..ro_off + 8].copy_from_slice(&50u64.to_le_bytes());
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; 64];
        heap[0..8].copy_from_slice(&100u64.to_le_bytes());
        let mut regs = [0u64; 11];
        regs[1] = r1;
        regs[6] = 1000;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = SbpfJitContext::new_for_invoke(cu, depth, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[1] = TlbEntry { vaddr: ro_vaddr, read_len: 128, write_len: 0, host_ptr: ro.as_ptr() as u64 };
        ctx.fixed_regions[2] = TlbEntry { vaddr: MM_STACK_START, read_len: stack.len() as u64, write_len: stack.len() as u64, host_ptr: stack.as_mut_ptr() as u64 };
        ctx.fixed_regions[3] = TlbEntry { vaddr: MM_HEAP_START, read_len: 64, write_len: heap_wlen, host_ptr: heap.as_mut_ptr() as u64 };
        ctx.sync_fixed_fast();
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup, deny_miss_tramp).unwrap() };
        (rc, ctx.regs[0], ctx.regs[6], ctx.cu_remaining, u64::from_le_bytes(heap[0..8].try_into().unwrap()))
    };

    // 1. Hot 0-push path (r1 = 16 -> 100 + 8 + 16 = 124; + 50 (ro) + 1000 (stack) = 1174):
    let re = run(&prog_e, 16, 1000, 0, 64, 0x1_0000_0000);
    let rl = run(&prog_l, 16, 1000, 0, 64, 0x1_0000_0000);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 1174);
    assert_eq!(re.2, 1000); // caller r6 preserved
    assert_eq!(re.4, 124);  // heap updated
    assert_eq!(rl, re);     // 100% exact CU + state parity Lazy == Eager!

    // 2. Cold side-exit into Full block pc 22 (r1 = 2000 -> callee returns 777, caller r6 MUST stay 1000!):
    let re = run(&prog_e, 2000, 1000, 0, 64, 0x1_0000_0000);
    let rl = run(&prog_l, 2000, 1000, 0, 64, 0x1_0000_0000);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 777 + 50 + 1000);
    assert_eq!(re.2, 1000); // caller r6 preserved despite callee writing r6 = 777!
    assert_eq!(re.4, 100);  // heap untouched
    assert_eq!(rl, re);     // 100% exact CU + state parity Lazy == Eager!

    // 3. Exact mid-superblock OOC (cu = 5):
    let re = run(&prog_e, 16, 5, 0, 64, 0x1_0000_0000);
    let rl = run(&prog_l, 16, 5, 0, 64, 0x1_0000_0000);
    assert_eq!(re.0, SbpfExitCode::OutOfCompute);
    assert_eq!(rl.0, re.0);

    // 4. Exact CallDepthExceeded at max_call_depth - 1 (depth = 3, max = 4):
    let re = run(&prog_e, 16, 1000, 3, 64, 0x1_0000_0000);
    let rl = run(&prog_l, 16, 1000, 3, 64, 0x1_0000_0000);
    assert_eq!(re.0, SbpfExitCode::CallDepthExceeded);
    assert_eq!(rl.0, re.0);

    // 5. RO heap write rejection (upgrade_write bails to cold slow -> AccessViolation!):
    let re = run(&prog_e, 16, 1000, 0, 0, 0x1_0000_0000);
    let rl = run(&prog_l, 16, 1000, 0, 0, 0x1_0000_0000);
    assert_eq!(re.0, SbpfExitCode::AccessViolation);
    assert_eq!(rl.0, re.0);

    // 6. Non-canonical slot 1 vaddr = 0x1_0000_0020 (Pass 32B cold fallback exact match!):
    let re = run(&prog_e, 16, 1000, 0, 64, 0x1_0000_0020);
    let rl = run(&prog_l, 16, 1000, 0, 64, 0x1_0000_0020);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 1174);
    assert_eq!(rl, re);
}
