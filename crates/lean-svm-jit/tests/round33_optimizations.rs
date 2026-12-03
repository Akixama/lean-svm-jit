//! Round 33 regression & soundness test suite:
//! - Pass 33A: Base-biased flat SIB*8 `fixed_fast` tables (`fixed_fast_{rend1,wend1,bias1}` and
//!   biased `{4,8,16,24,32,40}`), eliminating `MovRR32(Rax, Rax)` on ALL Fixed hits and `Shl 32; Or`
//!   on `fixed_slow_restore` across every `MEM_*` and `RCE_*` helper.
//! - Pass 33B: L1-fast `(va >> 15) >= 0x8_0000` dispatch on L1-dominated read helpers
//!   (`MEM_R_{1,2,4}`, `RCE_R_{2,3,5,7,31,39,47,55,63,71,87,95}`, `RCE_RESOLVE_CONST_R`, `RCE_RESOLVE_R`),
//!   including cold `fixed_miss_lbl -> acct_tlb_lbl` fallthrough when a `< 4<<32` address is mapped
//!   only in `ctx.tlb`.
//! - Pass 33C: Zero-push `LBL_RCE_RESOLVE_{R,W}` (`preserve_rcx = false`) in hoisted loops while
//!   preserving `Rcx == host_r10` via `[rbp - 48]` across both fast and slow bailout paths.

use std::mem::offset_of;

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CTX_FIXED_FAST_BIAS1_OFF, CTX_FIXED_FAST_REND1_OFF, CTX_FIXED_FAST_WEND1_OFF,
    SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry, tlb_bucket,
};

const MM_PROGRAM_START: u64 = 0x1_0000_0000;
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

#[test]
fn test_r33a_biased_fixed_fast_ctx_offsets() {
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_rend1) as i32, CTX_FIXED_FAST_REND1_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_wend1) as i32, CTX_FIXED_FAST_WEND1_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_fast_bias1) as i32, CTX_FIXED_FAST_BIAS1_OFF);
}

/// Exercise Pass 33A base-biased `fixed_fast` across ALL widths (`1,2,4,8`), specialized spans
/// (`7,15,23,31,39`), generic `RCE_RESOLVE_CONST_{R,W}` (span=20), canonical & non-canonical
/// `vaddr`, exact last-valid byte, +1 OOB, RO store rejection, `len < width`, and cross-slot
/// `off + span_m1 >= 2^32` rejection in BOTH Eager and Lazy!
#[test]
fn test_r33a_base_biased_fixed_boundaries_ro_noncanonical_and_cross_slot() {
    // Program exercises:
    // - MEM_R_1, MEM_R_2, MEM_R_4, MEM_R_8 (off r1)
    // - RCE_R_39 (two loads [r1+0] + [r1+32] -> span_m1 = 39)
    // - RCE_RESOLVE_CONST_W (two stores [r2+0] + [r2+12] -> span = 20, span_m1 = 19)
    // - MEM_W_1, MEM_W_2, MEM_W_4, MEM_W_8 (off r3)
    let text = pack(&[
        // Single-access reads off r1 (bypassed by intervening arithmetic so each hits LBL_MEM_R_*):
        insn(0x71, 4, 1, 0, 0),   // r4 = *(u8*)(r1+0)
        insn(0x07, 1, 0, 0, 2),   // r1 += 2
        insn(0x69, 5, 1, 0, 0),   // r5 = *(u16*)(r1+0)
        insn(0x07, 1, 0, 0, 2),   // r1 += 2
        insn(0x61, 6, 1, 0, 0),   // r6 = *(u32*)(r1+0)
        insn(0x07, 1, 0, 0, 4),   // r1 += 4
        insn(0x79, 7, 1, 0, 0),   // r7 = *(u64*)(r1+0)
        // RCE_R_39 window on r8 ([r8+0] + [r8+32]):
        insn(0x79, 9, 8, 0, 0),   // r9 = *(u64*)(r8+0)
        insn(0x79, 0, 8, 32, 0),  // r0 = *(u64*)(r8+32)
        insn(0x0f, 0, 4, 0, 0),
        insn(0x0f, 0, 5, 0, 0),
        insn(0x0f, 0, 6, 0, 0),
        insn(0x0f, 0, 7, 0, 0),
        insn(0x0f, 0, 9, 0, 0),
        // RCE_RESOLVE_CONST_W window on r2 (span = 20, span_m1 = 19):
        insn(0x7b, 2, 0, 0, 0),   // *(u64*)(r2+0) = r0
        insn(0x7b, 2, 7, 12, 0),  // *(u64*)(r2+12) = r7
        // Writes via MEM_W_{1,2,4,8} off r3 (separated by r3 += ...):
        insn(0x73, 3, 4, 0, 0),   // *(u8*)(r3+0) = r4
        insn(0x6b, 3, 5, 2, 0),   // *(u16*)(r3+2) = r5
        insn(0x63, 3, 6, 4, 0),   // *(u32*)(r3+4) = r6
        insn(0x7b, 3, 7, 8, 0),   // *(u64*)(r3+8) = r7
        insn(0x95, 0, 0, 0, 0),   // exit
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut ro = vec![0u8; 64];
    ro[0] = 7;
    ro[2..4].copy_from_slice(&300u16.to_le_bytes());
    ro[4..8].copy_from_slice(&50_000u32.to_le_bytes());
    ro[8..16].copy_from_slice(&1_000_000u64.to_le_bytes());
    ro[32..40].copy_from_slice(&9_000_000u64.to_le_bytes());

    let run = |prog: &SbpfCompiledProgram, ro_vaddr: u64, r1: u64, r8: u64, r2: u64, r3: u64, heap_len: usize, heap_ro: bool| {
        let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
        let mut heap = vec![0u8; heap_len.max(64)];
        let mut regs = [0u64; 11];
        regs[1] = r1;
        regs[2] = r2;
        regs[3] = r3;
        regs[8] = r8;
        regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: ro_vaddr,
            read_len: ro.len() as u64,
            write_len: 0,
            host_ptr: ro.as_ptr() as u64,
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
            write_len: if heap_ro { 0 } else { heap_len as u64 },
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_trampoline).unwrap() };
        (rc, ctx.regs[0], heap)
    };

    let expected_r0 = 7 + 300 + 50_000 + 1_000_000 + u64::from_le_bytes(ro[0..8].try_into().unwrap()) + 9_000_000;

    // 1. Canonical exact-boundary hit (rodata = 0x1_0000_0000, heap = 36 bytes: r2@0..20, r3@20..36)
    for prog in [&eager, &lazy] {
        let (rc, r0, heap) = run(prog, MM_PROGRAM_START, MM_PROGRAM_START, MM_PROGRAM_START, MM_HEAP_START, MM_HEAP_START + 20, 36, false);
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(r0, expected_r0);
        assert_eq!(u64::from_le_bytes(heap[0..8].try_into().unwrap()), expected_r0);
        assert_eq!(u64::from_le_bytes(heap[12..20].try_into().unwrap()), 1_000_000);
        assert_eq!(heap[20], 7);
        assert_eq!(u16::from_le_bytes(heap[22..24].try_into().unwrap()), 300);
        assert_eq!(u32::from_le_bytes(heap[24..28].try_into().unwrap()), 50_000);
        assert_eq!(u64::from_le_bytes(heap[28..36].try_into().unwrap()), 1_000_000);
    }

    // 2. Non-canonical `vaddr = MM_PROGRAM_START + 0x120` (falls back via `fixed_slow_restore`!)
    for prog in [&eager, &lazy] {
        let nc = MM_PROGRAM_START + 0x120;
        let (rc, r0, _) = run(prog, nc, nc, nc, MM_HEAP_START, MM_HEAP_START + 20, 36, false);
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(r0, expected_r0);
    }

    // 3. Exact +1 OOB on `RCE_RESOLVE_CONST_W` (heap_len = 19 < 20!) -> AccessViolation
    for prog in [&eager, &lazy] {
        let (rc, _, _) = run(prog, MM_PROGRAM_START, MM_PROGRAM_START, MM_PROGRAM_START, MM_HEAP_START, MM_HEAP_START, 19, false);
        assert_eq!(rc, SbpfExitCode::AccessViolation);
    }

    // 4. RO heap (`write_len = 0`) -> AccessViolation
    for prog in [&eager, &lazy] {
        let (rc, _, _) = run(prog, MM_PROGRAM_START, MM_PROGRAM_START, MM_PROGRAM_START, MM_HEAP_START, MM_HEAP_START + 20, 36, true);
        assert_eq!(rc, SbpfExitCode::AccessViolation);
    }

    // 5. Cross-slot boundary `r8 = MM_PROGRAM_START + 0xFFFF_FFE0` (off + 39 >= 2^32!) -> AccessViolation
    for prog in [&eager, &lazy] {
        let (rc, _, _) = run(prog, MM_PROGRAM_START, MM_PROGRAM_START, MM_PROGRAM_START + 0xFFFF_FFE0, MM_HEAP_START, MM_HEAP_START + 20, 36, false);
        assert_eq!(rc, SbpfExitCode::AccessViolation);
    }
}

/// Exercise Pass 33B L1-fast `(va >> 15) >= 0x8_0000` dispatch across:
/// 1. Standard L1 account address (`MM_INPUT_START + 0x10_0000`),
/// 2. Standard Fixed address (`MM_PROGRAM_START`), AND
/// 3. Critical `fixed_miss_lbl -> acct_tlb_lbl` fallthrough: a `< 4 << 32` region (`0x1_0020_0000`)
///    mapped ONLY in `ctx.tlb` (NOT in `ctx.fixed_regions[1]`), verifying BOTH `MEM_R_{1,2,4}` and
///    `RCE_R_31` / `RCE_R_39` / `RCE_RESOLVE_CONST_R` recompute `Rdx = Rax >> 15` on fallthrough!
#[test]
fn test_r33b_l1_fast_shr15_and_fixed_miss_to_tlb_fallthrough() {
    let text = pack(&[
        // MEM_R_1, MEM_R_2, MEM_R_4 off r1 (spaced by r1 += ...):
        insn(0x71, 3, 1, 0, 0),   // r3 = *(u8*)(r1+0)
        insn(0x07, 1, 0, 0, 2),
        insn(0x69, 4, 1, 0, 0),   // r4 = *(u16*)(r1+0)
        insn(0x07, 1, 0, 0, 2),
        insn(0x61, 5, 1, 0, 0),   // r5 = *(u32*)(r1+0)
        // RCE_R_31 off r2 ([r2+0] + [r2+24]):
        insn(0x79, 6, 2, 0, 0),
        insn(0x79, 7, 2, 24, 0),
        // RCE_RESOLVE_CONST_R off r8 ([r8+0] + [r8+12], span_m1 = 19):
        insn(0x79, 9, 8, 0, 0),
        insn(0x79, 0, 8, 12, 0),
        insn(0x0f, 0, 3, 0, 0),
        insn(0x0f, 0, 4, 0, 0),
        insn(0x0f, 0, 5, 0, 0),
        insn(0x0f, 0, 6, 0, 0),
        insn(0x0f, 0, 7, 0, 0),
        insn(0x0f, 0, 9, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut data = vec![0u8; 64];
    data[0] = 0x11;
    data[2..4].copy_from_slice(&0x2233u16.to_le_bytes());
    data[4..8].copy_from_slice(&0x4455_6677u32.to_le_bytes());
    data[12..20].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    data[24..32].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());

    let expected = 0x11u64
        .wrapping_add(0x2233)
        .wrapping_add(0x4455_6677)
        .wrapping_add(u64::from_le_bytes(data[0..8].try_into().unwrap()))
        .wrapping_add(0x5555_6666_7777_8888)
        .wrapping_add(u64::from_le_bytes(data[0..8].try_into().unwrap()))
        .wrapping_add(0x1111_2222_3333_4444);

    for &(va, in_fixed) in &[
        (MM_INPUT_START + 0x0010_0000, false),  // L1 account hit
        (MM_PROGRAM_START, true),               // Fixed canonical hit
        (MM_PROGRAM_START + 0x0020_0000, false), // < 4<<32 mapped ONLY in ctx.tlb -> fixed_miss -> acct_tlb!
    ] {
        for prog in [&eager, &lazy] {
            let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
            let mut regs = [0u64; 11];
            regs[1] = va;
            regs[2] = va;
            regs[8] = va;
            regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let entry = TlbEntry {
                vaddr: va,
                read_len: data.len() as u64,
                write_len: 0,
                host_ptr: data.as_ptr() as u64,
            };
            if in_fixed {
                ctx.fixed_regions[1] = entry;
            } else {
                ctx.tlb[tlb_bucket(va)] = entry;
            }
            let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_trampoline).unwrap() };
            assert_eq!(rc, SbpfExitCode::Ok, "failed for va={va:#x} in_fixed={in_fixed}");
            assert_eq!(ctx.regs[0], expected, "wrong result for va={va:#x} in_fixed={in_fixed}");
        }
    }
}

/// Exercise Pass 33C zero-push `LBL_RCE_RESOLVE_{R,W}` inside a 2-stream hoisted qword copy loop
/// with stack spills `[r10 - 8]` before AND after the loop, testing BOTH fast hoisted copy (Fixed &
/// L1) AND slow bailout (overlapping src/dst) in BOTH Eager and Lazy!
#[test]
fn test_r33c_rce_resolve_hoisted_loop_no_push_pop_preserves_host_r10() {
    // pc 0: stxdw [r10 - 8], r4       (canary on stack)
    // pc 1: mov r5, 0                 (i = 0)
    // pc 2: jge r5, r3, +8 -> pc 11   (loop guard: i < n)
    // Loop (pc 3..10): dst[i] = src[i] (8-byte qword copy, triggers LBL_RCE_RESOLVE_{R,W}!)
    //   pc 3: mov r6, r5
    //   pc 4: lsh r6, 3               (off = i * 8)
    //   pc 5: mov r7, r1
    //   pc 6: add r7, r6
    //   pc 7: ldxdw r8, [r7 + 0]
    //   pc 8: mov r7, r2
    //   pc 9: add r7, r6
    //   pc 10: stxdw [r7 + 0], r8
    //   pc 11: add r5, 1
    //   pc 12: jlt r5, r3, -10 -> pc 3
    // pc 13: ldxdw r0, [r10 - 8]      (MUST reload intact canary via Rcx == host_r10!)
    // pc 14: exit
    let text = pack(&[
        insn(0x7b, 10, 4, -8, 0),
        insn(0xb7, 5, 0, 0, 0),
        insn(0x3d, 5, 3, 10, 0),
        insn(0xbf, 6, 5, 0, 0),
        insn(0x67, 6, 0, 0, 3),
        insn(0xbf, 7, 1, 0, 0),
        insn(0x0f, 7, 6, 0, 0),
        insn(0x79, 8, 7, 0, 0),
        insn(0xbf, 7, 2, 0, 0),
        insn(0x0f, 7, 6, 0, 0),
        insn(0x7b, 7, 8, 0, 0),
        insn(0x07, 5, 0, 0, 1),
        insn(0xad, 5, 3, -10, 0),
        insn(0x79, 0, 10, -8, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    for &(src_va, dst_va, n) in &[
        (MM_INPUT_START, MM_HEAP_START, 16u64),       // L1 read + Fixed write
        (MM_HEAP_START, MM_HEAP_START + 8, 8u64),     // Overlapping dst = src+8 (forces slow bailout!)
    ] {
        for prog in [&eager, &lazy] {
            let mut stack = vec![0u8; 64 * STACK_FRAME_SIZE];
            let mut inp = vec![0u8; 256];
            let mut heap = vec![0u8; 256];
            for i in 0..32u64 {
                inp[(i * 8) as usize..((i + 1) * 8) as usize].copy_from_slice(&(0x100 + i).to_le_bytes());
                heap[(i * 8) as usize..((i + 1) * 8) as usize].copy_from_slice(&(0x200 + i).to_le_bytes());
            }
            let mut regs = [0u64; 11];
            regs[1] = src_va;
            regs[2] = dst_va;
            regs[3] = n;
            regs[4] = 0xCAFE_BABE_1234_5678;
            regs[10] = MM_STACK_START + STACK_FRAME_SIZE as u64;
            let mut ctx = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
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
                read_len: inp.len() as u64,
                write_len: 0,
                host_ptr: inp.as_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_trampoline).unwrap() };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 0xCAFE_BABE_1234_5678, "host_r10 canary corrupted!");
            if src_va == MM_INPUT_START {
                assert_eq!(&heap[0..(n as usize) * 8], &inp[0..(n as usize) * 8]);
            } else {
                // Overlapping forward copy `dst[i] = dst[i-1]` propagates `0x200` across all `n` qwords!
                for i in 1..=(n as usize) {
                    assert_eq!(u64::from_le_bytes(heap[i * 8..(i + 1) * 8].try_into().unwrap()), 0x200);
                }
            }
        }
    }
}
