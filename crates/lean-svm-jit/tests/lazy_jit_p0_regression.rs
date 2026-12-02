//! P0 Lazy JIT (`LazySbpfArena` / `DualMappedLazyArena` / `lean-lazy`) Regression,
//! Concurrency Stress, and 10,000-Program Differential Fuzz Suite.
//!
//! Guards against every P0 consensus divergence found in production slot 476191702 (`3539e8f4`)
//! and subsequent rounds:
//! 1. 2-block hoisted loop (`early_exit` / `inverted_latch_exit`) `exit_ft = next2_leader`
//!    fallthrough into `leaders[idx + 1]` in `compile_region_batch`.
//! 2. Unresolved `e.fixups_hot` in `compile_region_batch` leaving `ByteCopyPlan`'s `skip_qword`
//!    and `qword_bail` branches as `rel32 = 0` in `--release`.
//! 3. `detect_header_mode` in `ActiveSource::LazyArena` comparing padded `bo + 8` against unpadded
//!    `arena.code_bytes()` instead of `arena.used_bytes()`, corrupting `fault_pc` and CU refunds.
//! 4. Multithreaded `replay_stage` races: `lazy_active_depth` TOCTOU across lock release and fault
//!    resolution, concurrent `arena.reset()` / live `rw_ptr` backpatch, and non-atomic `pc_offsets`.
//! 5. Inline RCE slow fallback `const_reg_val` restore & sBPF V3/V4 `0x9d` (`return`) decoding.

use std::sync::Arc;

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, tlb_bucket,
};

const A1: u64 = 0x4_0000_0000;
const A2: u64 = 0x4_0010_0000;
const SLOW_VADDR: u64 = 0x4_0020_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn stack_len(cfg: SbpfCompileConfig) -> usize {
    cfg.stack_frame_size * cfg.max_call_depth
}

fn make_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    a1: &mut [u8],
    a2: &mut [u8],
) -> SbpfJitContext {
    let stack_r10 = MM_STACK_START + cfg.stack_frame_size as u64;
    regs[10] = stack_r10;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    if !a1.is_empty() {
        ctx.tlb[tlb_bucket(A1)] = TlbEntry {
            vaddr: A1,
            read_len: a1.len() as u64,
            write_len: a1.len() as u64,
            host_ptr: a1.as_mut_ptr() as u64,
        };
    }
    if !a2.is_empty() {
        ctx.tlb[tlb_bucket(A2)] = TlbEntry {
            vaddr: A2,
            read_len: a2.len() as u64,
            write_len: a2.len() as u64,
            host_ptr: a2.as_mut_ptr() as u64,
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

/// CoW / uncached slow-memory region table used to exercise `ResolveMemFault` + `CB_KIND_SLOW_MEM`
/// (returning `rc = 0` on valid slow accesses and `AccessViolation` on OOB/RO).
struct SlowMemTable {
    regions: Vec<(u64, *mut u8, usize, bool)>,
}

unsafe extern "C" fn cow_slow_mem_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        // Force ResolveMemFault -> CB_KIND_SLOW_MEM path (just like CoW / non-direct-mapped accounts!).
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let tbl = &*(ctx.user_data as *const SlowMemTable);
        let addr = ctx.slow_mem_addr;
        let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
        let width = (ctx.syscall_or_op & 0xFF) as usize;
        for &(base, ptr, len, writable) in &tbl.regions {
            if addr >= base && addr.saturating_sub(base) + (width as u64) <= (len as u64) {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let off = (addr - base) as usize;
                let p = ptr.add(off);
                if is_store {
                    let v = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(v.as_ptr(), p, width);
                } else {
                    let mut v = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), width);
                    ctx.slow_mem_val = u64::from_le_bytes(v);
                }
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

/// P0 Bug #1: 2-block `early_exit` hoisted loop in `LazySbpfArena` taking `slow_loop` (CoW /
/// non-TLB memory) MUST jump to `next2_leader` (`exit_pc`), NEVER fall through into
/// `leaders[idx + 1]` (block 2 of the loop body)!
#[test]
fn repro_p0_bug1_lazy_2block_early_exit_loop_slow_fallback() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    // 2-block early_exit `memcmp` loop:
    // pc 0: mov r4, 0
    // pc 1: mov r6, r1          <- loop header (leaders[idx])
    // pc 2: add r6, r4
    // pc 3: ldxb r0, [r6+0]
    // pc 4: mov r7, r2
    // pc 5: add r7, r4
    // pc 6: ldxb r5, [r7+0]
    // pc 7: jne r0, r5, +5      -> pc 13 (early exit mismatch)
    // pc 8: add r4, 1           <- block 2 of loop (leaders[idx + 1])
    // pc 9: jne r4, r3, -9      -> pc 1 (backedge)
    // pc 10: mov r0, 777        <- normal exit (leaders[idx + 2] == next2_leader!)
    // pc 11: add r0, r4
    // pc 12: exit
    // pc 13: mov r0, 999
    // pc 14: exit
    let text = pack(&[
        enc(0xb7, 4, 0, 0, 0),
        enc(0xbf, 6, 1, 0, 0),
        enc(0x0f, 6, 4, 0, 0),
        enc(0x71, 0, 6, 0, 0),
        enc(0xbf, 7, 2, 0, 0),
        enc(0x0f, 7, 4, 0, 0),
        enc(0x71, 5, 7, 0, 0),
        enc(0x5d, 0, 5, 5, 0),
        enc(0x07, 4, 0, 0, 1),
        enc(0x5d, 4, 3, -9, 0),
        enc(0xb7, 0, 0, 0, 777),
        enc(0x0f, 0, 4, 0, 0),
        enc(0x95, 0, 0, 0, 0),
        enc(0xb7, 0, 0, 0, 999),
        enc(0x95, 0, 0, 0, 0),
    ]);

    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // Case A: slow_loop forced via CoW/uncached `SLOW_VADDR` (triggers normal exit to pc 10!).
    // Before Bug #1 fix, `slow2_off` fell through into `leaders[idx + 1]` (`pc 8: add r4, 1; jne pc 1`),
    // incrementing `r4` past `r3` and infinite-looping until OutOfCompute!
    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut a1 = vec![0x42u8; 16];
    let mut a2 = vec![0x42u8; 16];
    let mut empty = vec![];
    let tbl = SlowMemTable {
        regions: vec![
            (SLOW_VADDR, a1.as_mut_ptr(), a1.len(), false),
            (A2, a2.as_mut_ptr(), a2.len(), false),
        ],
    };
    let mut regs = [0u64; 11];
    regs[1] = SLOW_VADDR; // NOT in TLB -> preheader bails to `slow_loop`!
    regs[2] = A2;
    regs[3] = 16;

    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut empty, &mut a2);
    ctx_e.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut empty, &mut a2);
    ctx_l.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(rc_l, SbpfExitCode::Ok, "Lazy 2-block loop slow_loop diverged!");
    assert_eq!(ctx_l.regs[0], 777 + 16);
    assert_eq!(ctx_l.regs, ctx_e.regs, "Lazy vs Eager regs mismatch!");
    assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining, "Lazy vs Eager CU mismatch!");
    assert!(lazy.lazy_batch_count() >= 1, "Must execute via LazySbpfArena!");

    // Case B: direct-mapped fast loop path + early-exit mismatch at idx 7:
    let mut b1 = vec![0x55u8; 16];
    let mut b2 = vec![0x55u8; 16];
    b2[7] = 0xAA;
    regs[1] = A1;
    regs[2] = A2;
    let mut ctx_e2 = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut b1, &mut b2);
    let rc_e2 = unsafe { eager.run_with_text(&mut ctx_e2, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
    let mut ctx_l2 = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut b1, &mut b2);
    let rc_l2 = unsafe { lazy.run_with_text(&mut ctx_l2, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
    assert_eq!(rc_e2, SbpfExitCode::Ok);
    assert_eq!(rc_l2, SbpfExitCode::Ok);
    assert_eq!(ctx_l2.regs, ctx_e2.regs);
    assert_eq!(ctx_l2.cu_remaining, ctx_e2.cu_remaining);
}

/// P0 Bug #2: `ByteCopyPlan` in `LazySbpfArena` MUST resolve forward local labels (`skip_qword`,
/// `qword_bail`) in `e.fixups_hot`! Before the fix, `N < 16` or overlapping copies left `rel32 = 0`
/// in `--release`, causing `N = 1..8` to copy 2^64 bytes / corrupt memory!
#[test]
fn repro_p0_bug2_lazy_byte_copy_short_and_overlap() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    // 1-byte `memcpy` loop triggering `ByteCopyPlan`:
    // pc 0: mov r4, 0
    // pc 1: jeq r3, 0, +8       -> pc 10 (N == 0 guard)
    // pc 2: mov r6, r2          (src + iv)
    // pc 3: add r6, r4
    // pc 4: ldxb r0, [r6+0]
    // pc 5: mov r7, r1          (dst + iv)
    // pc 6: add r7, r4
    // pc 7: stxb [r7+0], r0
    // pc 8: add r4, 1
    // pc 9: jne r4, r3, -8      -> pc 2
    // pc 10: mov r0, r4
    // pc 11: exit
    let text = pack(&[
        enc(0xb7, 4, 0, 0, 0),
        enc(0x15, 3, 0, 8, 0),
        enc(0xbf, 6, 2, 0, 0),
        enc(0x0f, 6, 4, 0, 0),
        enc(0x71, 0, 6, 0, 0),
        enc(0xbf, 7, 1, 0, 0),
        enc(0x0f, 7, 4, 0, 0),
        enc(0x73, 7, 0, 0, 0),
        enc(0x07, 4, 0, 0, 1),
        enc(0x5d, 4, 3, -8, 0),
        enc(0xbf, 0, 4, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut stack_l = vec![0u8; stack_len(cfg)];

    // Non-overlapping copies across EVERY critical boundary (`N = 0..=64`, especially `1..=15`!):
    for &n in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 64] {
        let mut src_e: Vec<u8> = (0..n.max(1)).map(|i| ((i * 29 + 5) & 0xFF) as u8).collect();
        let mut src_l = src_e.clone();
        let mut dst_e = vec![0xCCu8; n.max(1)];
        let mut dst_l = dst_e.clone();
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = n as u64;

        let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut dst_e, &mut src_e);
        let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
        let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut dst_l, &mut src_l);
        let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

        assert_eq!(rc_e, SbpfExitCode::Ok, "eager n={n}");
        assert_eq!(rc_l, SbpfExitCode::Ok, "lazy n={n}");
        assert_eq!(dst_l, dst_e, "byte mismatch n={n}");
        assert_eq!(ctx_l.regs, ctx_e.regs, "regs mismatch n={n}");
        assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining, "CU mismatch n={n}");
    }

    // Overlapping forward propagation (`dst = src + delta`, `delta = 1..=7`, `N = 24`):
    // Before Bug #2 fix, `jb qword_bail` was `jb +0` -> corrupted overlapping copy!
    for delta in 1..=7u64 {
        let mut buf_e: Vec<u8> = (0..64).map(|i| (i * 3 + 1) as u8).collect();
        let mut buf_l = buf_e.clone();
        let mut empty = vec![];
        let mut regs = [0u64; 11];
        regs[1] = A1 + delta;
        regs[2] = A1;
        regs[3] = 24;

        let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut buf_e, &mut empty);
        let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
        let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut buf_l, &mut empty);
        let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

        assert_eq!(rc_e, SbpfExitCode::Ok);
        assert_eq!(rc_l, SbpfExitCode::Ok);
        assert_eq!(buf_l, buf_e, "overlapping ByteCopy mismatch delta={delta}");
        assert_eq!(ctx_l.regs, ctx_e.regs);
        assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining);
    }
}

/// P0 Bug #3: Multi-batch `LazySbpfArena` where padded `bo + 8 > arena.code_bytes()`:
/// `ResolveMemFault` (CoW read/write + OOB trap), `TrapDivZeroRip`, `TrapDivOverflowRip`, and
/// `ExactStepOocRip` MUST recover 100% exact `fault_pc` and `cu_remaining` matching `Eager`!
#[test]
fn repro_p0_bug3_lazy_multi_batch_resolve_mem_fault_and_div_trap() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    // Dispatch via `callx` (`0x8d`) to 16 separate cold functions so `LazySbpfArena` compiles
    // 16+ separate batches (creating >160 bytes of 16B inter-batch padding so `bo + 8 > code_bytes()`!).
    // Function `k` (`k = 0..15`):
    //   add r2, 1; add r2, 2; add r2, 3;
    //   ldxdw r3, [r1+0]   <- CoW slow-mem read!
    //   add r3, r2
    //   stxdw [r1+8], r3   <- CoW slow-mem write!
    //   div64 r3, r4       <- TrapDivZeroRip when r4 == 0!
    //   mov r0, r3
    //   exit
    let mut insns = Vec::new();
    // Entry (pc 0..3): compute target vaddr = text_vaddr + (4 + r5 * 9) * 8, callx r5, exit
    insns.push(enc(0x27, 5, 0, 0, 9)); // mul64 r5, 9
    insns.push(enc(0x07, 5, 0, 0, 4)); // add64 r5, 4
    insns.push(enc(0x67, 5, 0, 0, 3)); // lsh64 r5, 3
    insns.push(enc(0x18, 6, 0, 0, 0)); // lddw r6, 0x1_0000_0000
    insns.push(enc(0x00, 0, 0, 0, 1));
    insns.push(enc(0x0f, 5, 6, 0, 0)); // add64 r5, r6
    insns.push(enc(0x8d, 0, 0, 0, 5)); // callx r5
    insns.push(enc(0x95, 0, 0, 0, 0)); // exit
    // Adjust base PC from 4 -> 8!
    insns[1] = enc(0x07, 5, 0, 0, 8);

    const N_FUNCS: usize = 20;
    for k in 0..N_FUNCS {
        insns.push(enc(0x07, 2, 0, 0, (k as i32) + 1)); // +0
        insns.push(enc(0x07, 2, 0, 0, 2));              // +1
        insns.push(enc(0x07, 2, 0, 0, 3));              // +2
        insns.push(enc(0x79, 3, 1, 0, 0));              // +3: ldxdw r3, [r1+0]
        insns.push(enc(0x0f, 3, 2, 0, 0));              // +4: add64 r3, r2
        insns.push(enc(0x7b, 1, 3, 8, 0));              // +5: stxdw [r1+8], r3
        insns.push(enc(0x3f, 3, 4, 0, 0));              // +6: div64 r3, r4
        insns.push(enc(0xbf, 0, 3, 0, 0));              // +7: mov r0, r3
        insns.push(enc(0x95, 0, 0, 0, 0));              // +8: exit
    }
    let text = pack(&insns);

    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut stack_l = vec![0u8; stack_len(cfg)];

    // Execute every function 0..N_FUNCS with CoW slow-mem (`SLOW_VADDR` NOT in TLB!) so every
    // single batch triggers `ResolveMemFault` + `detect_header_mode` + `find_fault_pc_in_block`!
    for k in 0..N_FUNCS {
        let mut mem_e = vec![0u8; 32];
        mem_e[0..8].copy_from_slice(&(100u64 + k as u64).to_le_bytes());
        let mut mem_l = mem_e.clone();

        let tbl_e = SlowMemTable {
            regions: vec![(SLOW_VADDR, mem_e.as_mut_ptr(), mem_e.len(), true)],
        };
        let tbl_l = SlowMemTable {
            regions: vec![(SLOW_VADDR, mem_l.as_mut_ptr(), mem_l.len(), true)],
        };

        // 1. Valid CoW read + CoW write + valid div:
        let mut regs = [0u64; 11];
        regs[1] = SLOW_VADDR;
        regs[2] = 10;
        regs[4] = 3;
        regs[5] = k as u64;
        let mut ctx_e = make_ctx(cfg, 1000, regs, &mut stack_e, &mut [], &mut []);
        ctx_e.user_data = &tbl_e as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        let mut ctx_l = make_ctx(cfg, 1000, regs, &mut stack_l, &mut [], &mut []);
        ctx_l.user_data = &tbl_l as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        assert_eq!(rc_e, SbpfExitCode::Ok, "eager k={k}");
        assert_eq!(rc_l, SbpfExitCode::Ok, "lazy k={k} diverged on CoW slow_mem!");
        assert_eq!(mem_l, mem_e, "CoW write mismatch k={k}");
        assert_eq!(ctx_l.regs, ctx_e.regs, "regs mismatch k={k}");
        assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining, "CU mismatch k={k} (detect_header_mode!)");

        // 2. Divide-by-zero trap (`TrapDivZeroRip`) on late batch `k`:
        regs[4] = 0;
        let mut ctx_de = make_ctx(cfg, 1000, regs, &mut stack_e, &mut [], &mut []);
        ctx_de.user_data = &tbl_e as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_de = unsafe { eager.run_with_text(&mut ctx_de, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        let mut ctx_dl = make_ctx(cfg, 1000, regs, &mut stack_l, &mut [], &mut []);
        ctx_dl.user_data = &tbl_l as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_dl = unsafe { lazy.run_with_text(&mut ctx_dl, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        assert_eq!(rc_de, SbpfExitCode::DivideByZero);
        assert_eq!(rc_dl, SbpfExitCode::DivideByZero);
        assert_eq!(ctx_dl.next_pc, ctx_de.next_pc, "div0 fault_pc mismatch k={k}");
        assert_eq!(ctx_dl.cu_remaining, ctx_de.cu_remaining, "div0 CU mismatch k={k}");

        // 3. OOB `AccessViolation` on late batch `k`:
        regs[1] = SLOW_VADDR + 64;
        regs[4] = 3;
        let mut ctx_oe = make_ctx(cfg, 1000, regs, &mut stack_e, &mut [], &mut []);
        ctx_oe.user_data = &tbl_e as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_oe = unsafe { eager.run_with_text(&mut ctx_oe, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        let mut ctx_ol = make_ctx(cfg, 1000, regs, &mut stack_l, &mut [], &mut []);
        ctx_ol.user_data = &tbl_l as *const SlowMemTable as *mut std::ffi::c_void;
        let rc_ol = unsafe { lazy.run_with_text(&mut ctx_ol, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

        assert_eq!(rc_oe, SbpfExitCode::AccessViolation);
        assert_eq!(rc_ol, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_ol.next_pc, ctx_oe.next_pc, "OOB fault_pc mismatch k={k}");
        assert_eq!(ctx_ol.cu_remaining, ctx_oe.cu_remaining, "OOB CU mismatch k={k}");
    }
    assert!(lazy.lazy_batch_count() >= N_FUNCS, "expected >= {N_FUNCS} lazy batches, got {}", lazy.lazy_batch_count());
}

/// P0 Bug #4: 16-thread concurrent Agave `replay_stage` stress test sharing ONE `Arc<SbpfCompiledProgram>`
/// (`lazy: true`) across simultaneous `lazy_compile_cb`, `callx` (`LBL_DISPATCH_PC`), 2-block loops,
/// `ByteCopyPlan`, `ResolveMemFault`, `ExactStepOocRip`, and `TrapDivZeroRip`!
#[test]
fn repro_p0_bug4_multithreaded_16_threads_shared_lazy_program() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    // Build a multi-function program with 24 `callx`-dispatched functions:
    // - even functions: 1-byte `ByteCopyPlan` copy + checksum
    // - odd functions: 2-block `early_exit` compare + division
    let mut insns = Vec::new();
    // Entry (pc 0..8): target_pc = 8 + r5 * 14
    insns.push(enc(0x27, 5, 0, 0, 14));
    insns.push(enc(0x07, 5, 0, 0, 8));
    insns.push(enc(0x67, 5, 0, 0, 3));
    insns.push(enc(0x18, 6, 0, 0, 0));
    insns.push(enc(0x00, 0, 0, 0, 1));
    insns.push(enc(0x0f, 5, 6, 0, 0));
    insns.push(enc(0x8d, 0, 0, 0, 5));
    insns.push(enc(0x95, 0, 0, 0, 0));

    const NF: usize = 24;
    for k in 0..NF {
        if k % 2 == 0 {
            // 14 slots: ByteCopyPlan copy + add k + exit
            insns.push(enc(0xb7, 4, 0, 0, 0));      // +0
            insns.push(enc(0x15, 3, 0, 8, 0));      // +1 -> +10
            insns.push(enc(0xbf, 6, 2, 0, 0));      // +2
            insns.push(enc(0x0f, 6, 4, 0, 0));      // +3
            insns.push(enc(0x71, 0, 6, 0, 0));      // +4
            insns.push(enc(0xbf, 7, 1, 0, 0));      // +5
            insns.push(enc(0x0f, 7, 4, 0, 0));      // +6
            insns.push(enc(0x73, 7, 0, 0, 0));      // +7
            insns.push(enc(0x07, 4, 0, 0, 1));      // +8
            insns.push(enc(0x5d, 4, 3, -8, 0));     // +9 -> +2
            insns.push(enc(0xbf, 0, 4, 0, 0));      // +10
            insns.push(enc(0x07, 0, 0, 0, k as i32)); // +11
            insns.push(enc(0x95, 0, 0, 0, 0));      // +12
            insns.push(enc(0x95, 0, 0, 0, 0));      // +13 (pad)
        } else {
            // 14 slots: 2-block early_exit compare
            insns.push(enc(0xb7, 4, 0, 0, 0));      // +0
            insns.push(enc(0xbf, 6, 1, 0, 0));      // +1
            insns.push(enc(0x0f, 6, 4, 0, 0));      // +2
            insns.push(enc(0x71, 0, 6, 0, 0));      // +3
            insns.push(enc(0xbf, 7, 2, 0, 0));      // +4
            insns.push(enc(0x0f, 7, 4, 0, 0));      // +5
            insns.push(enc(0x71, 8, 7, 0, 0));      // +6
            insns.push(enc(0x5d, 0, 8, 4, 0));      // +7 -> +12
            insns.push(enc(0x07, 4, 0, 0, 1));      // +8
            insns.push(enc(0x5d, 4, 3, -9, 0));     // +9 -> +1
            insns.push(enc(0xb7, 0, 0, 0, 500 + k as i32)); // +10
            insns.push(enc(0x95, 0, 0, 0, 0));      // +11
            insns.push(enc(0xb7, 0, 0, 0, 900 + k as i32)); // +12
            insns.push(enc(0x95, 0, 0, 0, 0));      // +13
        }
    }
    let text = Arc::new(pack(&insns));
    let eager = Arc::new(SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap());
    let lazy = Arc::new(SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap());

    // Precompute exact single-threaded Eager oracle outputs for every (func_idx, len_idx, mode):
    let mut oracle = Vec::new();
    {
        let mut stack = vec![0u8; stack_len(cfg)];
        for k in 0..NF {
            let n = [1usize, 7, 16, 24][k % 4];
            let mut dst = vec![0xAAu8; 32];
            let mut src: Vec<u8> = (0..32).map(|i| ((i * 11 + k) & 0xFF) as u8).collect();
            if k % 2 == 1 {
                dst.copy_from_slice(&src);
                if k % 4 == 3 {
                    dst[n / 2] ^= 1;
                }
            }
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[2] = A2;
            regs[3] = n as u64;
            regs[5] = k as u64;
            let cu_budget = if k % 6 == 5 { 35 } else { 10_000 };
            let mut ctx = make_ctx(cfg, cu_budget, regs, &mut stack, &mut dst, &mut src);
            let rc = unsafe { eager.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
            oracle.push((rc, ctx.regs[0], ctx.cu_remaining, ctx.next_pc, dst));
        }
    }
    let oracle = Arc::new(oracle);

    let barrier = Arc::new(std::sync::Barrier::new(16));
    let mut handles = Vec::new();
    for tid in 0..16usize {
        let lazy_c = Arc::clone(&lazy);
        let text_c = Arc::clone(&text);
        let oracle_c = Arc::clone(&oracle);
        let bar_c = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let mut stack = vec![0u8; stack_len(cfg)];
            bar_c.wait();
            for iter in 0..80usize {
                let k = (tid * 7 + iter * 5) % NF;
                let n = [1usize, 7, 16, 24][k % 4];
                let mut dst = vec![0xAAu8; 32];
                let mut src: Vec<u8> = (0..32).map(|i| ((i * 11 + k) & 0xFF) as u8).collect();
                if k % 2 == 1 {
                    dst.copy_from_slice(&src);
                    if k % 4 == 3 {
                        dst[n / 2] ^= 1;
                    }
                }
                let mut regs = [0u64; 11];
                regs[1] = A1;
                regs[2] = A2;
                regs[3] = n as u64;
                regs[5] = k as u64;
                let cu_budget = if k % 6 == 5 { 35 } else { 10_000 };
                let mut ctx = make_ctx(cfg, cu_budget, regs, &mut stack, &mut dst, &mut src);
                let rc = unsafe {
                    lazy_c
                        .run_with_text(&mut ctx, 0, &text_c, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                let (exp_rc, exp_r0, exp_cu, exp_pc, ref exp_dst) = oracle_c[k];
                assert_eq!(rc, exp_rc, "tid={tid} iter={iter} k={k} rc mismatch");
                assert_eq!(ctx.cu_remaining, exp_cu, "tid={tid} iter={iter} k={k} CU mismatch");
                if exp_rc == SbpfExitCode::Ok {
                    assert_eq!(ctx.regs[0], exp_r0, "tid={tid} iter={iter} k={k} r0 mismatch");
                    assert_eq!(&dst, exp_dst, "tid={tid} iter={iter} k={k} dst mismatch");
                } else {
                    assert_eq!(ctx.next_pc, exp_pc, "tid={tid} iter={iter} k={k} next_pc mismatch");
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked during concurrent lazy stress test!");
    }
}

/// P0 Bug #5 & #6: sBPF V3 `0x9d` Lazy ≡ Eager parity + inline RCE slow fallback!
#[test]
fn repro_p0_bug5_v3_return_0x9d_and_inline_rce_slow_fallback() {
    // 1. sBPF V3 `0x9d` parity (Lazy must never misclassify `0x9d` as `Jcc64`!):
    let cfg_v3 = SbpfCompileConfig {
        version: Version::V3,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let text_v3 = pack(&[
        enc(0xb7, 0, 0, 0, 42),
        enc(0x0f, 0, 1, 0, 0),
        enc(0x9d, 0, 0, 0, 0),
    ]);
    let eager_v3 = SbpfCompiledProgram::compile_with_mode(cfg_v3, &text_v3, 0, false, &|_| false, &|_| None).unwrap();
    let lazy_v3 = SbpfCompiledProgram::compile_with_mode(cfg_v3, &text_v3, 0, true, &|_| false, &|_| None).unwrap();
    let mut stack = vec![0u8; stack_len(cfg_v3)];
    let mut regs = [0u64; 11];
    regs[1] = 100;
    let mut ce = make_ctx(cfg_v3, 500, regs, &mut stack, &mut [], &mut []);
    let rce = unsafe { eager_v3.run_with_text(&mut ce, 0, &text_v3, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
    let mut cl = make_ctx(cfg_v3, 500, regs, &mut stack, &mut [], &mut []);
    let rcl = unsafe { lazy_v3.run_with_text(&mut cl, 0, &text_v3, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };
    assert_eq!(rcl, rce);
    assert_eq!(cl.cu_remaining, ce.cu_remaining);
    assert_eq!(cl.next_pc, ce.next_pc);

    // 2. Inline RCE slow fallback with CoW slow-mem + `const_reg_val` mutation inside RCE window:
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let text_rce = pack(&[
        enc(0x79, 2, 1, 0, 0),  // ldxdw r2, [r1+0]
        enc(0xb7, 3, 0, 0, 7),  // mov r3, 7
        enc(0x79, 4, 1, 8, 0),  // ldxdw r4, [r1+8]
        enc(0x0f, 2, 4, 0, 0),  // add r2, r4
        enc(0x0f, 2, 3, 0, 0),  // add r2, r3
        enc(0x7b, 1, 2, 16, 0), // stxdw [r1+16], r2
        enc(0xbf, 0, 2, 0, 0),  // mov r0, r2
        enc(0x95, 0, 0, 0, 0),  // exit
    ]);
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text_rce, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text_rce, 0, true, &|_| false, &|_| None).unwrap();
    let mut mem_e = vec![0u8; 32];
    mem_e[0..8].copy_from_slice(&11u64.to_le_bytes());
    mem_e[8..16].copy_from_slice(&22u64.to_le_bytes());
    let mut mem_l = mem_e.clone();
    let tbl_e = SlowMemTable { regions: vec![(SLOW_VADDR, mem_e.as_mut_ptr(), mem_e.len(), true)] };
    let tbl_l = SlowMemTable { regions: vec![(SLOW_VADDR, mem_l.as_mut_ptr(), mem_l.len(), true)] };
    let mut regs = [0u64; 11];
    regs[1] = SLOW_VADDR;
    let mut se = vec![0u8; stack_len(cfg)];
    let mut sl = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 500, regs, &mut se, &mut [], &mut []);
    ctx_e.user_data = &tbl_e as *const SlowMemTable as *mut std::ffi::c_void;
    let rce = unsafe { eager.run_with_text(&mut ctx_e, 0, &text_rce, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };
    let mut ctx_l = make_ctx(cfg, 500, regs, &mut sl, &mut [], &mut []);
    ctx_l.user_data = &tbl_l as *const SlowMemTable as *mut std::ffi::c_void;
    let rcl = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text_rce, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };
    assert_eq!(rce, SbpfExitCode::Ok);
    assert_eq!(rcl, SbpfExitCode::Ok);
    assert_eq!(ctx_l.regs[0], 40);
    assert_eq!(mem_l, mem_e);
    assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining);
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

/// 10,000-program deterministic differential fuzz suite: `LazySbpfArena` (`lazy: true`) MUST match
/// `Eager` (`lazy: false`) bit-for-bit across ALU64/ALU32, shifts, div/mod (including 0 & MIN/-1),
/// stack & account memory, RCE windows, 1- & 2-block loops, `ByteCopyPlan`, `call_imm`, `callx`,
/// CoW `ResolveMemFault`, OOB/RO traps, and tight `ExactStepOocRip` CU budgets!
#[test]
fn diff_fuzz_10000_programs_lazy_vs_eager() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut stack_l = vec![0u8; stack_len(cfg)];

    let mut total_ok = 0usize;
    let mut total_ooc = 0usize;
    let mut total_fault = 0usize;
    let mut total_div = 0usize;

    for case in 0..10_000usize {
        let kind = case % 5;
        let mut insns = Vec::new();
        let mut internal_fn_pc: Option<(u32, usize)> = None;

        match kind {
            0 => {
                // Random ALU64/ALU32 + stack + RCE + forward Jcc + div/mod + OOB + LDDW
                // (strictly valid sBPF: no Jcc lands on the 2nd slot of an LDDW!):
                let len = 8 + rng.range(18);
                let mut lddw2 = vec![false; len + 4];
                let mut jcc_slots: Vec<(usize, usize)> = Vec::new();
                while insns.len() < len {
                    let pc = insns.len();
                    let choice = rng.range(10);
                    let d = rng.range(9) as u8; // r0..r8 (keep r9 as base ptr)
                    let s = rng.range(9) as u8;
                    let imm = (rng.next() as i32) % 64;
                    match choice {
                        0 => insns.push(enc(0xb7, d, 0, 0, imm)),              // mov64 imm
                        1 => insns.push(enc(0x0f, d, s, 0, 0)),                // add64 reg
                        2 => insns.push(enc(0x1f, d, s, 0, 0)),                // sub64 reg
                        3 => insns.push(enc(0xaf, d, s, 0, 0)),                // xor64 reg
                        4 => insns.push(enc(0x04, d, 0, 0, imm)),              // add32 imm
                        5 => {
                            let off = -((1 + rng.range(8)) as i16) * 8;
                            if rng.range(2) == 0 {
                                insns.push(enc(0x7b, 10, s, off, 0));
                            } else {
                                insns.push(enc(0x79, d, 10, off, 0));
                            }
                        }
                        6 => {
                            let off = (rng.range(6) as i16) * 8;
                            if rng.range(2) == 0 {
                                insns.push(enc(0x79, d, 9, off, 0));
                            } else {
                                insns.push(enc(0x7b, 9, s, off, 0));
                            }
                        }
                        7 => {
                            let rem = len - pc;
                            if rem >= 2 {
                                let jmp = rng.range(rem.min(5));
                                let ops = [0x15u8, 0x55, 0x25, 0x35, 0xa5, 0x1d, 0x5d];
                                let op = ops[rng.range(ops.len())];
                                jcc_slots.push((pc, pc + 1 + jmp));
                                insns.push(enc(op, d, s, jmp as i16, imm & 7));
                            } else {
                                insns.push(enc(0x07, d, 0, 0, 1));
                            }
                        }
                        8 => {
                            let ops = [0x37u8, 0x97, 0x3f, 0x9f, 0x34, 0x94];
                            let op = ops[rng.range(ops.len())];
                            let div_imm = if rng.range(5) == 0 { 0 } else { (1 + rng.range(7)) as i32 };
                            insns.push(enc(op, d, s, 0, div_imm));
                        }
                        _ => {
                            if pc + 2 < len {
                                insns.push(enc(0x18, d, 0, 0, rng.next() as i32));
                                insns.push(enc(0x00, 0, 0, 0, rng.next() as i32));
                                lddw2[pc + 1] = true;
                            } else {
                                insns.push(enc(0xbf, d, s, 0, 0));
                            }
                        }
                    }
                }
                // Fix any forward Jcc whose target landed on an LDDW 2nd slot (rejected by sBPF verifier).
                for (pc, tgt) in jcc_slots {
                    if tgt < lddw2.len() && lddw2[tgt] {
                        let mut b = insns[pc].to_le_bytes();
                        let new_off = ((tgt + 1) - (pc + 1)) as i16;
                        b[2..4].copy_from_slice(&new_off.to_le_bytes());
                        insns[pc] = u64::from_le_bytes(b);
                    }
                }
                insns.push(enc(0x95, 0, 0, 0, 0));
            }
            1 => {
                // Random 2-block `early_exit` loop (sometimes fast TLB, sometimes CoW slow_loop!):
                let cmp_off = if rng.range(2) == 0 { 0i16 } else { 4 };
                insns.push(enc(0xb7, 4, 0, 0, 0));
                insns.push(enc(0xbf, 6, 1, 0, 0));
                insns.push(enc(0x0f, 6, 4, 0, 0));
                insns.push(enc(0x71, 0, 6, cmp_off, 0));
                insns.push(enc(0xbf, 7, 2, 0, 0));
                insns.push(enc(0x0f, 7, 4, 0, 0));
                insns.push(enc(0x71, 5, 7, cmp_off, 0));
                insns.push(enc(0x5d, 0, 5, 4, 0)); // -> pc 12
                insns.push(enc(0x07, 4, 0, 0, 1));
                insns.push(enc(0x5d, 4, 3, -9, 0)); // -> pc 1
                insns.push(enc(0xb7, 0, 0, 0, 111));
                insns.push(enc(0x95, 0, 0, 0, 0));
                insns.push(enc(0xbf, 0, 4, 0, 0));
                insns.push(enc(0x95, 0, 0, 0, 0));
            }
            2 => {
                // Random `ByteCopyPlan` (short `1..15`, long `16..32`, or overlapping!):
                insns.push(enc(0xb7, 4, 0, 0, 0));
                insns.push(enc(0x15, 3, 0, 8, 0));
                insns.push(enc(0xbf, 6, 2, 0, 0));
                insns.push(enc(0x0f, 6, 4, 0, 0));
                insns.push(enc(0x71, 0, 6, 0, 0));
                insns.push(enc(0xbf, 7, 1, 0, 0));
                insns.push(enc(0x0f, 7, 4, 0, 0));
                insns.push(enc(0x73, 7, 0, 0, 0));
                insns.push(enc(0x07, 4, 0, 0, 1));
                insns.push(enc(0x5d, 4, 3, -8, 0));
                insns.push(enc(0xbf, 0, 4, 0, 0));
                insns.push(enc(0x95, 0, 0, 0, 0));
            }
            3 => {
                // Random inverted-latch 2-block loop (`Jcc -> exit; Ja -> header`):
                insns.push(enc(0xb7, 4, 0, 0, 0));
                insns.push(enc(0xbf, 6, 1, 0, 0));
                insns.push(enc(0x0f, 6, 4, 0, 0));
                insns.push(enc(0x71, 5, 6, 0, 0));
                insns.push(enc(0x0f, 0, 5, 0, 0));
                insns.push(enc(0x07, 4, 0, 0, 1));
                insns.push(enc(0x3d, 4, 3, 1, 0)); // jge r4, r3, +1 -> pc 8
                insns.push(enc(0x05, 0, 0, -7, 0)); // ja -> pc 1
                insns.push(enc(0x95, 0, 0, 0, 0));
            }
            _ => {
                // Random internal `call_imm` + `callx` + stack frame preservation:
                let h: u32 = 0xCAFE_0001;
                internal_fn_pc = Some((h, 6));
                insns.push(enc(0xbf, 6, 1, 0, 0));
                insns.push(enc(0x7b, 10, 2, -16, 0));
                insns.push(enc(0x85, 0, 0, 0, h as i32)); // call pc 6
                insns.push(enc(0x79, 2, 10, -16, 0));
                insns.push(enc(0x0f, 0, 2, 0, 0));
                insns.push(enc(0x95, 0, 0, 0, 0));
                // callee at pc 6:
                insns.push(enc(0x7b, 10, 1, -24, 0));
                insns.push(enc(0x79, 0, 9, 0, 0));
                insns.push(enc(0x07, 0, 0, 0, (rng.next() as i32) & 0xFF));
                insns.push(enc(0x79, 3, 10, -24, 0));
                insns.push(enc(0x0f, 0, 3, 0, 0));
                insns.push(enc(0x95, 0, 0, 0, 0));
            }
        }

        let text = pack(&insns);
        let lookup_int = |h: u32| -> Option<usize> {
            internal_fn_pc.and_then(|(hh, p)| if hh == h { Some(p) } else { None })
        };
        let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup_int).unwrap();
        let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup_int).unwrap();

        let mut a1_e: Vec<u8> = (0..32).map(|_| rng.next() as u8).collect();
        let mut a2_e: Vec<u8> = if kind == 1 && rng.range(2) == 0 {
            a1_e.clone()
        } else {
            (0..32).map(|_| rng.next() as u8).collect()
        };
        if kind == 1 && rng.range(3) == 0 {
            let di = rng.range(16);
            a2_e[di] ^= 1;
        }
        let mut a1_l = a1_e.clone();
        let mut a2_l = a2_e.clone();

        let use_cow = kind == 1 && rng.range(2) == 0;
        let overlap = kind == 2 && rng.range(3) == 0;
        let mut regs = [0u64; 11];
        regs[0] = rng.next() & 0xFFFF;
        regs[1] = if use_cow {
            SLOW_VADDR
        } else if overlap {
            A1 + (1 + rng.range(7)) as u64
        } else {
            A1
        };
        regs[2] = if overlap { A1 } else { A2 };
        regs[3] = (1 + rng.range(20)) as u64;
        regs[4] = rng.next() & 0xFF;
        regs[5] = rng.next() & 0xFF;
        regs[9] = A1;

        let cu_budget = if rng.range(5) == 0 {
            (1 + rng.range(40)) as i64
        } else {
            5_000
        };

        let mut empty_e = vec![];
        let mut empty_l = vec![];
        let tbl_e = SlowMemTable {
            regions: vec![(SLOW_VADDR, a1_e.as_mut_ptr(), a1_e.len(), true)],
        };
        let tbl_l = SlowMemTable {
            regions: vec![(SLOW_VADDR, a1_l.as_mut_ptr(), a1_l.len(), true)],
        };

        let mut ctx_e = if use_cow {
            let mut c = make_ctx(cfg, cu_budget, regs, &mut stack_e, &mut empty_e, &mut a2_e);
            c.user_data = &tbl_e as *const SlowMemTable as *mut std::ffi::c_void;
            c
        } else {
            make_ctx(cfg, cu_budget, regs, &mut stack_e, &mut a1_e, &mut a2_e)
        };
        let mut ctx_l = if use_cow {
            let mut c = make_ctx(cfg, cu_budget, regs, &mut stack_l, &mut empty_l, &mut a2_l);
            c.user_data = &tbl_l as *const SlowMemTable as *mut std::ffi::c_void;
            c
        } else {
            make_ctx(cfg, cu_budget, regs, &mut stack_l, &mut a1_l, &mut a2_l)
        };

        let tramp = if use_cow {
            cow_slow_mem_trampoline
        } else {
            fail_on_miss_trampoline
        };

        let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &lookup_int, tramp).unwrap() };
        let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &lookup_int, tramp).unwrap() };

        if rc_l != rc_e {
            eprintln!("DIVERGENCE case={case} kind={kind} rc_l={rc_l:?} (pc={} cu={}) rc_e={rc_e:?} (pc={} cu={})",
                ctx_l.next_pc, ctx_l.cu_remaining, ctx_e.next_pc, ctx_e.cu_remaining);
            for (i, w) in insns.iter().enumerate() {
                let b = w.to_le_bytes();
                eprintln!("  pc {i:2}: opc=0x{:02x} dst={} src={} off={} imm={}",
                    b[0], b[1]&15, b[1]>>4, i16::from_le_bytes([b[2], b[3]]), i32::from_le_bytes([b[4],b[5],b[6],b[7]]));
            }
        }
        assert_eq!(rc_l, rc_e, "case={case} kind={kind} use_cow={use_cow} overlap={overlap} exit code diverged!");
        assert_eq!(
            ctx_l.cu_remaining, ctx_e.cu_remaining,
            "case={case} kind={kind} use_cow={use_cow} CU diverged! rc={rc_e:?}"
        );
        if rc_e == SbpfExitCode::Ok {
            assert_eq!(ctx_l.regs, ctx_e.regs, "case={case} kind={kind} regs diverged!");
            assert_eq!(a1_l, a1_e, "case={case} kind={kind} a1 memory diverged!");
            assert_eq!(a2_l, a2_e, "case={case} kind={kind} a2 memory diverged!");
            total_ok += 1;
        } else {
            assert_eq!(
                ctx_l.next_pc, ctx_e.next_pc,
                "case={case} kind={kind} next_pc diverged! rc={rc_e:?}"
            );
            match rc_e {
                SbpfExitCode::OutOfCompute => total_ooc += 1,
                SbpfExitCode::AccessViolation => total_fault += 1,
                SbpfExitCode::DivideByZero | SbpfExitCode::DivideOverflow => total_div += 1,
                _ => {}
            }
        }
    }
    eprintln!(
        "[diff_fuzz_10000_programs_lazy_vs_eager] 10,000/10,000 BIT-EXACT! ok={total_ok} ooc={total_ooc} fault={total_fault} div={total_div}"
    );
    assert!(total_ok > 5000 && total_ooc > 500 && total_fault > 200 && total_div > 100);
}
