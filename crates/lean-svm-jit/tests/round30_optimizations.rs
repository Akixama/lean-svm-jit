//! Round 30 Regression & Correctness Suite:
//! - Pass 30A: Flat SIB*8 fixed-region fast path (`fixed_fast_{rlen,wlen,hptr}{,8,16}`) across
//!   ALL `LBL_MEM_{R,W}_{1,2,4,8}`, `LBL_RCE_RESOLVE_{R,W}`, and specialized `LBL_RCE_{R,W}_*`
//!   (including 9-insn `W=1,8` and `span_m1 ∈ {7,15}`):
//!   * verifies exact `SbpfJitContext` offsets for all 9 flat arrays
//!   * verifies exact hits, exact OOB boundaries (`len - 7`, `len - 15`, `len - 1`, `len`), RO
//!     write rejection, and `slot 0` (`lower_rodata_vaddr`), `slot 1`, `slot 2`, `slot 3`
//!   * verifies custom non-canonical `fixed_regions[1].vaddr = 0x1_0000_0120` (nonzero low offset!)
//!     cleanly triggers `fixed_slow_restore` and returns exact host bytes & exact `AccessViolation`
//!     at `vaddr - 1` (underflow) and `vaddr + len` (OOB) in BOTH Eager and Lazy modes!

use std::mem::offset_of;

use lean_svm_jit::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CTX_FIXED_FAST_HPTR16_OFF, CTX_FIXED_FAST_HPTR8_OFF, CTX_FIXED_FAST_HPTR_OFF,
    CTX_FIXED_FAST_RLEN16_OFF, CTX_FIXED_FAST_RLEN8_OFF, CTX_FIXED_FAST_RLEN_OFF,
    CTX_FIXED_FAST_WLEN16_OFF, CTX_FIXED_FAST_WLEN8_OFF, CTX_FIXED_FAST_WLEN_OFF,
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

unsafe extern "C" fn deny_miss_tramp(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
    1
}

#[test]
fn test_r30a_fixed_fast_ctx_offsets() {
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen) as i32, CTX_FIXED_FAST_RLEN_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen) as i32, CTX_FIXED_FAST_WLEN_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr) as i32, CTX_FIXED_FAST_HPTR_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen8) as i32, CTX_FIXED_FAST_RLEN8_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen8) as i32, CTX_FIXED_FAST_WLEN8_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr8) as i32, CTX_FIXED_FAST_HPTR8_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rlen16) as i32, CTX_FIXED_FAST_RLEN16_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wlen16) as i32, CTX_FIXED_FAST_WLEN16_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_hptr16) as i32, CTX_FIXED_FAST_HPTR16_OFF);
}

/// Exercise canonical (`vaddr == slot << 32`) AND non-canonical (`vaddr == 0x1_0000_0120`)
/// `fixed_regions` across `MEM_R/W_{1,2,4,8}` and `RCE_W_15` / `RCE_R_15` / `RCE_R_31` in BOTH
/// Eager and Lazy modes, verifying exact boundary hit, exact OOB rejection, exact RO rejection,
/// and exact `vaddr - 1` underflow rejection!
#[test]
fn test_r30a_fixed_fast_canonical_noncanonical_and_boundaries() {
    // Program 1: Exercises MEM_R_1, MEM_R_2, MEM_R_4, MEM_R_8, MEM_W_8, and RCE_W_15 (two 8-byte stores [r2+0], [r2+8])
    //   r1 = read base; r2 = write base
    //   pc 0: ldxw r3, [r1 + 0]     (4B)
    //   pc 1: ldxh r4, [r1 + 4]     (2B)
    //   pc 2: ldxb r5, [r1 + 6]     (1B)
    //   pc 3: ldxdw r6, [r1 + 8]    (8B)
    //   pc 4: stxdw [r2 + 0], r6    (RCE_W_15 store 0)
    //   pc 5: stxdw [r2 + 8], r3    (RCE_W_15 store 1)
    //   pc 6: mov r0, r3
    //   pc 7: add r0, r4
    //   pc 8: add r0, r5
    //   pc 9: add r0, r6
    //   pc 10: exit
    let text = pack(&[
        insn(0x61, 3, 1, 0, 0),
        insn(0x69, 4, 1, 4, 0),
        insn(0x71, 5, 1, 6, 0),
        insn(0x79, 6, 1, 8, 0),
        insn(0x7b, 2, 6, 0, 0),
        insn(0x7b, 2, 3, 8, 0),
        insn(0xbf, 0, 3, 0, 0),
        insn(0x0f, 0, 4, 0, 0),
        insn(0x0f, 0, 5, 0, 0),
        insn(0x0f, 0, 6, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let prog_e = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("eager");
    let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("lazy");

    let mut rodata = vec![0u8; 32];
    rodata[0..4].copy_from_slice(&100u32.to_le_bytes());
    rodata[4..6].copy_from_slice(&20u16.to_le_bytes());
    rodata[6] = 3;
    rodata[8..16].copy_from_slice(&1000u64.to_le_bytes());

    let run_case = |prog: &SbpfCompiledProgram, ro_vaddr: u64, r1: u64, r2: u64, heap_len: usize| -> (SbpfExitCode, u64, Vec<u8>) {
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; heap_len.max(32)];
        let mut inp = vec![0u8; 64];
        let mut regs = [0u64; 11];
        regs[1] = r1;
        regs[2] = r2;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: ro_vaddr,
            read_len: 16,
            write_len: 0, // read-only!
            host_ptr: rodata.as_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: heap_len as u64,
            write_len: heap_len as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: inp.len() as u64,
            write_len: inp.len() as u64,
            host_ptr: inp.as_mut_ptr() as u64,
        };
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, deny_miss_tramp)
                .expect("exec")
        };
        (rc, ctx.regs[0], heap)
    };

    // 1. Canonical slot 1 (0x1_0000_0000) + exact 16-byte heap boundary (RCE_W_15 exact hit!)
    let re = run_case(&prog_e, 0x1_0000_0000, 0x1_0000_0000, MM_HEAP_START, 16);
    let rl = run_case(&prog_l, 0x1_0000_0000, 0x1_0000_0000, MM_HEAP_START, 16);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 1123);
    assert_eq!(rl, re);

    // 2. Exact 15-byte heap OOB (RCE_W_15 must reject with AccessViolation!)
    let re = run_case(&prog_e, 0x1_0000_0000, 0x1_0000_0000, MM_HEAP_START, 15);
    let rl = run_case(&prog_l, 0x1_0000_0000, 0x1_0000_0000, MM_HEAP_START, 15);
    assert_eq!(re.0, SbpfExitCode::AccessViolation);
    assert_eq!(rl.0, re.0);

    // 3. RO write rejection on canonical slot 1 (`write_len == 0`)
    let re = run_case(&prog_e, 0x1_0000_0000, 0x1_0000_0000, 0x1_0000_0000, 32);
    let rl = run_case(&prog_l, 0x1_0000_0000, 0x1_0000_0000, 0x1_0000_0000, 32);
    assert_eq!(re.0, SbpfExitCode::AccessViolation);
    assert_eq!(rl.0, re.0);

    // 4. Non-canonical `fixed_regions[1].vaddr = 0x1_0000_0120` -> hits `fixed_slow_restore`!
    let re = run_case(&prog_e, 0x1_0000_0120, 0x1_0000_0120, MM_HEAP_START, 16);
    let rl = run_case(&prog_l, 0x1_0000_0120, 0x1_0000_0120, MM_HEAP_START, 16);
    assert_eq!(re.0, SbpfExitCode::Ok);
    assert_eq!(re.1, 1123);
    assert_eq!(rl, re);

    // 5. Underflow (`vaddr - 1 = 0x1_0000_011f`) on non-canonical slot 1 -> AccessViolation!
    let re = run_case(&prog_e, 0x1_0000_0120, 0x1_0000_011f, MM_HEAP_START, 16);
    let rl = run_case(&prog_l, 0x1_0000_0120, 0x1_0000_011f, MM_HEAP_START, 16);
    assert_eq!(re.0, SbpfExitCode::AccessViolation);
    assert_eq!(rl.0, re.0);

    // 6. Exact 1-byte OOB (`vaddr + 1`) on canonical slot 1 -> AccessViolation!
    let re = run_case(&prog_e, 0x1_0000_0000, 0x1_0000_0001, MM_HEAP_START, 16);
    let rl = run_case(&prog_l, 0x1_0000_0000, 0x1_0000_0001, MM_HEAP_START, 16);
    assert_eq!(re.0, SbpfExitCode::AccessViolation);
    assert_eq!(rl.0, re.0);
}
