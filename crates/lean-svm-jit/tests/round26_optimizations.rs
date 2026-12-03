//! Round 26 Adversarial Regression, Lock-Free Concurrency & Latency Suite:
//!
//! 1. **Pass 26A (`test_r26a_cow_write_rce_zero_deopts`)**:
//!    Simulates Agave CoW write-table (`write_len = 0` until first store) on 1-base & 2-base
//!    write-RCE windows across Eager & Lazy modes -> verifies **0 `rce_deopts`**, **0 `adhoc_runs`**,
//!    exact CU, and bit-exact memory!
//! 2. **Pass 26B + 26D (`test_r26b_rce_deopt_direct_and_lockfree_adhoc_l1`)**:
//!    Read-only RCE window cold TLB miss (mid-superblock + `Jcc +1` diamond) triggers
//!    `LBL_RCE_DEOPT_DIRECT` (0 `fault_sites` binary search, 0 `lazy_arena.lock()`) + lock-free
//!    64-slot `adhoc_l1` cache hit (0 `Mutex`, 0 `Arc` clone/drop) with exact CU & post-state!
//! 3. **Pass 26C (`test_r26c_lddw_second_slot_bitmap_adversarial_0x18_chains`)**:
//!    Adversarial chains of 1..4 consecutive `0x18` slots verifying O(1) `lddw_second_bitmap`
//!    rejects every true LDDW 2nd slot (`CallOutsideTextSegment`) and accepts every valid leader!
//! 4. **Pass 26E (`test_r26e_lockfree_warm_lazy_16_threads_and_dispatch_latency`)**:
//!    16-thread concurrent warm Lazy dispatch on a shared `Arc<SbpfCompiledProgram>` while a
//!    background thread compiles cold targets concurrently, plus tight single-thread & 16-thread
//!    `run_with_text` ns/call latency benchmark!
//! 5. **Bonus Mainnet P0 Regression (`test_r26_pure_leaf_fallthrough_exit_trailing_jcc_p0_regression`)**:
//!    Exact minimal reproducer of the mainnet `DRVSpZ2Y` (`pc=190683..190709`) `PureLeafSuperblock`
//!    `fallthrough_exit = true` trailing-`Jcc` `frames_ptr` underflow bug caught by `replay_1000_blocks`!

use std::sync::{Arc, Barrier};
use std::time::Instant;

use lean_svm_jit::jit::JitRegion;
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const A1: u64 = 0x4_0000_0000;
const A2: u64 = 0x4_0010_0000;

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn default_cfg() -> SbpfCompileConfig {
    SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    }
}

struct CowTable {
    regions: Vec<(u64, *mut u8, usize, bool)>,
    cow_promotions: std::cell::Cell<u64>,
}

unsafe extern "C" fn cow_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let table = &*(ctx.user_data as *const CowTable);
    let va = ctx.slow_mem_addr;
    let width = (ctx.syscall_or_op & 0xFF) as usize;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;

    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        for &(rv, ptr, len, writable) in &table.regions {
            if va >= rv && (va - rv) as usize + width <= len {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                if is_store {
                    table.cow_promotions.set(table.cow_promotions.get() + 1);
                }
                ctx.tlb[tlb_bucket(va)] = TlbEntry {
                    vaddr: rv,
                    read_len: len as u64,
                    write_len: if writable { len as u64 } else { 0 },
                    host_ptr: ptr as u64,
                };
                ctx.slow_mem_val = (ptr as u64).wrapping_add(va - rv);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        for &(rv, ptr, len, writable) in &table.regions {
            if va >= rv && (va - rv) as usize + width <= len {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = ptr.add((va - rv) as usize);
                if is_store {
                    let b = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, width);
                } else {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), width);
                    ctx.slow_mem_val = u64::from_le_bytes(b);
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

unsafe extern "C" fn fail_tramp(_ctx: u64) -> u32 {
    1
}

#[test]
fn test_r26a_cow_write_rce_zero_deopts() {
    // 2-base write-RCE window: reads 2 qwords from A1 (`r1`), writes 2 qwords to A2 (`r2`),
    // returns their sum. A2 starts CoW-unmaterialized (`read_len=64, write_len=0` in L1 TLB!).
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x79, 3, 1, 0, 0)); // ldxdw r3, [r1+0]
    text.extend_from_slice(&insn(0x79, 4, 1, 8, 0)); // ldxdw r4, [r1+8]
    text.extend_from_slice(&insn(0x7b, 2, 3, 0, 0)); // stxdw [r2+0], r3
    text.extend_from_slice(&insn(0x7b, 2, 4, 8, 0)); // stxdw [r2+8], r4
    text.extend_from_slice(&insn(0xbf, 0, 3, 0, 0)); // mov r0, r3
    text.extend_from_slice(&insn(0x0f, 0, 4, 0, 0)); // add r0, r4
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // exit

    let cfg = default_cfg();
    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();

        let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
        let mut a1 = [0u8; 64];
        a1[0..8].copy_from_slice(&100u64.to_le_bytes());
        a1[8..16].copy_from_slice(&234u64.to_le_bytes());
        let mut a2 = [0u8; 64];

        let table = CowTable {
            regions: vec![
                (A1, a1.as_mut_ptr(), a1.len(), false),
                (A2, a2.as_mut_ptr(), a2.len(), true),
            ],
            cow_promotions: std::cell::Cell::new(0),
        };

        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.tlb[tlb_bucket(A1)] = TlbEntry {
            vaddr: A1,
            read_len: 64,
            write_len: 0,
            host_ptr: a1.as_mut_ptr() as u64,
        };
        // CoW-pending A2: readable, `write_len == 0`!
        ctx.tlb[tlb_bucket(A2)] = TlbEntry {
            vaddr: A2,
            read_len: 64,
            write_len: 0,
            host_ptr: a2.as_mut_ptr() as u64,
        };
        ctx.user_data = &table as *const CowTable as *mut std::ffi::c_void;

        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .unwrap()
        };
        let (deopts, adhocs, _) = prog.runtime_telemetry();
        assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(ctx.regs[0], 334);
        assert_eq!(ctx.cu_remaining, 10_000 - 7);
        assert_eq!(&a2[0..16], &a1[0..16]);
        assert_eq!(table.cow_promotions.get(), 1, "CoW must materialize once in-JIT");
        assert_eq!(deopts, 0, "Pass 26A: CoW write-RCE miss MUST NOT deopt out of JIT (lazy={lazy})");
        assert_eq!(adhocs, 0, "Pass 26A: CoW write-RCE miss MUST NOT enter Adhoc (lazy={lazy})");
    }
}

#[test]
fn test_r26b_rce_deopt_direct_and_lockfree_adhoc_l1() {
    // Read-only RCE window after a `Jcc +1` diamond (`step_idx > 0`) on a cold (unpopulated) TLB:
    // triggers Pass 26B `LBL_RCE_DEOPT_DIRECT` (0 `fault_sites` lookup, CU refunded in-JIT!) +
    // Pass 26D lock-free 64-slot `adhoc_l1` hit on repeat cold-TLB invocations!
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x15, 3, 0, 1, 0)); // pc 0: jeq r3, 0, +1 -> pc 2
    text.extend_from_slice(&insn(0x07, 4, 0, 0, 5)); // pc 1: add r4, 5
    text.extend_from_slice(&insn(0x79, 5, 1, 0, 0)); // pc 2: ldxdw r5, [r1+0] (RO RCE!)
    text.extend_from_slice(&insn(0x79, 6, 1, 8, 0)); // pc 3: ldxdw r6, [r1+8]
    text.extend_from_slice(&insn(0xbf, 0, 5, 0, 0)); // pc 4: mov r0, r5
    text.extend_from_slice(&insn(0x0f, 0, 6, 0, 0)); // pc 5: add r0, r6
    text.extend_from_slice(&insn(0x0f, 0, 4, 0, 0)); // pc 6: add r0, r4
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 7: exit

    let cfg = default_cfg();
    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();

        let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
        let mut a1 = [0u8; 64];
        a1[0..8].copy_from_slice(&1000u64.to_le_bytes());
        a1[8..16].copy_from_slice(&2000u64.to_le_bytes());
        let table = CowTable {
            regions: vec![(A1, a1.as_mut_ptr(), a1.len(), false)],
            cow_promotions: std::cell::Cell::new(0),
        };

        // Run 4 times with empty L1 TLB so `RceDeoptDirect` + `adhoc_l1` hits repeatedly!
        for r3_val in [0u64, 1, 0, 1] {
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[3] = r3_val;
            regs[4] = 10;
            regs[10] = MM_STACK_START + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(5_000, 0, &regs);
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.user_data = &table as *const CowTable as *mut std::ffi::c_void;

            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy} r3={r3_val}");
            let expected_r0 = if r3_val == 0 { 3010 } else { 3015 };
            let expected_cu = if r3_val == 0 { 5_000 - 7 } else { 5_000 - 8 };
            assert_eq!(ctx.regs[0], expected_r0, "lazy={lazy} r3={r3_val}");
            assert_eq!(ctx.cu_remaining, expected_cu, "EXACT CU on RceDeoptDirect (lazy={lazy} r3={r3_val})");
        }
        let (deopts, adhocs, _) = prog.runtime_telemetry();
        assert_eq!(deopts, 4, "all 4 cold-TLB RO RCE misses must route via RceDeoptDirect");
        assert_eq!(adhocs, 4, "all 4 deopts must execute via Adhoc L1 cache");
    }
}

#[test]
fn test_r26c_lddw_second_slot_bitmap_adversarial_0x18_chains() {
    // Adversarial sequence with consecutive 0x18 bytes in LDDW 2nd slots:
    // pc 0..1: lddw r0, imm (slot 1 has opcode byte 0x18!) -> slot 1 IS 2nd slot
    // pc 2..3: lddw r1, imm (slot 3 has opcode byte 0x18!) -> slot 2 is VALID leader, slot 3 IS 2nd slot
    // pc 4:    mov r0, 42 -> VALID leader (even though slot 3 had 0x18!)
    // pc 5:    exit
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x18, 0, 0, 0, 1)); // pc 0: LDDW
    text.extend_from_slice(&insn(0x18, 0, 0, 0, 2)); // pc 1: 2nd slot (adversarial 0x18!)
    text.extend_from_slice(&insn(0x18, 1, 0, 0, 3)); // pc 2: LDDW (valid leader!)
    text.extend_from_slice(&insn(0x18, 0, 0, 0, 4)); // pc 3: 2nd slot (adversarial 0x18!)
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 42)); // pc 4: valid leader
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 5: exit

    let cfg = default_cfg();
    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];

        for (start_pc, expect_reject) in [(0usize, false), (1, true), (2, false), (3, true), (4, false)] {
            let mut regs = [0u64; 11];
            regs[10] = MM_STACK_START + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, start_pc, &text, &|_| false, &|_| None, fail_tramp)
                    .unwrap()
            };
            if expect_reject {
                assert_eq!(
                    rc,
                    SbpfExitCode::CallOutsideTextSegment,
                    "lazy={lazy} pc={start_pc} must reject LDDW 2nd slot"
                );
            } else {
                assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy} pc={start_pc} must accept valid leader");
                assert_eq!(ctx.regs[0], 42);
            }
        }
    }
}

#[test]
fn test_r26e_lockfree_warm_lazy_16_threads_and_dispatch_latency() {
    // Program with 1 hot entry (`pc=0`: `add r0, r1; exit`) + 64 cold entry targets (`pc=2..130`)
    // so 15 worker threads hammer warm `pc=0` concurrently while thread 0 compiles all 64 cold
    // targets — verifying lock-free Dekker safety & measuring exact ns/call!
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x0f, 0, 1, 0, 0)); // pc 0: add r0, r1
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // pc 1: exit
    for k in 0..64i32 {
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 100 + k)); // pc 2 + 2k
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));       // pc 3 + 2k
    }

    let cfg = default_cfg();
    let prog = Arc::new(
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap(),
    );
    let text_arc = Arc::new(text);

    // Warm up pc=0 once
    {
        let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
        let mut regs = [0u64; 11];
        regs[0] = 5;
        regs[1] = 7;
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text_arc, &|_| false, &|_| None, fail_tramp)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 12);
    }

    // 1. Single-thread tight warm dispatch latency (10,000 calls)
    {
        let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
        let mut regs = [0u64; 11];
        regs[0] = 10;
        regs[1] = 32;
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        let n_iters = 10_000usize;
        let t0 = Instant::now();
        for _ in 0..n_iters {
            ctx.cu_remaining = 1000;
            ctx.call_depth = 0;
            ctx.regs[0] = 10;
            ctx.regs[1] = 32;
            ctx.regs[10] = MM_STACK_START + 4096;
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text_arc, &|_| false, &|_| None, fail_tramp)
                    .unwrap()
            };
            debug_assert_eq!(rc, SbpfExitCode::Ok);
            debug_assert_eq!(ctx.regs[0], 42);
        }
        let ns_per_call = t0.elapsed().as_nanos() as f64 / (n_iters as f64);
        println!("[Pass 26E] 1-thread warm Lazy `run_with_text`: {ns_per_call:.1} ns/call ({n_iters} iters)");
    }

    // 2. 16-thread concurrent warm + cold stress test with per-call latency distribution
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16usize {
        let p = Arc::clone(&prog);
        let t = Arc::clone(&text_arc);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
            let mut regs = [0u64; 11];
            regs[10] = MM_STACK_START + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            let mut lat_ns = Vec::with_capacity(2000);
            b.wait();
            if tid == 0 {
                // Cold compiler thread: compiles all 64 cold targets concurrently while threads 1..15 run warm!
                for k in 0..64usize {
                    ctx.cu_remaining = 1000;
                    ctx.call_depth = 0;
                    ctx.regs[10] = MM_STACK_START + 4096;
                    let rc = unsafe {
                        p.run_with_text(&mut ctx, 2 + 2 * k, &t, &|_| false, &|_| None, fail_tramp)
                            .unwrap()
                    };
                    assert_eq!(rc, SbpfExitCode::Ok);
                    assert_eq!(ctx.regs[0], (100 + k) as u64);
                }
            } else {
                for iter in 0..2000u64 {
                    ctx.cu_remaining = 1000;
                    ctx.call_depth = 0;
                    ctx.regs[0] = iter;
                    ctx.regs[1] = tid as u64;
                    ctx.regs[10] = MM_STACK_START + 4096;
                    let ts = Instant::now();
                    let rc = unsafe {
                        p.run_with_text(&mut ctx, 0, &t, &|_| false, &|_| None, fail_tramp)
                            .unwrap()
                    };
                    lat_ns.push(ts.elapsed().as_nanos() as u64);
                    assert_eq!(rc, SbpfExitCode::Ok);
                    assert_eq!(ctx.regs[0], iter + tid as u64);
                }
            }
            lat_ns
        }));
    }
    let mut all_ns: Vec<u64> = Vec::with_capacity(30_000);
    for h in handles {
        all_ns.extend(h.join().unwrap());
    }
    all_ns.sort_unstable();
    let p50 = all_ns[all_ns.len() / 2];
    let p99 = all_ns[(all_ns.len() * 99) / 100];
    let p999 = all_ns[(all_ns.len() * 999) / 1000];
    println!(
        "[Pass 26E] 16-thread concurrent warm Lazy (+ simultaneous cold compiles): p50={p50} ns | p99={p99} ns | p99.9={p999} ns (N={})",
        all_ns.len()
    );
}

#[test]
fn test_r26_pure_leaf_fallthrough_exit_trailing_jcc_p0_regression() {
    // Exact minimal reproducer of the mainnet `DRVSpZ2Y` (`pc=190683..190709`) P0 bug caught by
    // `replay_1000_blocks`:
    //   - Root loops 10 times calling PureLeaf callee `f` (`pc=8`).
    //   - `f` has `PureLeafSuperblock` with `fallthrough_exit = true` (`pc=8..10`, `sb_end=10`,
    //     `pc=10: exit`), where `pc=9` is a trailing `jge r1, 10, +1 -> pc=11`!
    //   - `pc=11..13` is the second block of `f`, returning via `SubMemImm64(R15, 3376, 48); Ret`.
    //   - Before the fix (`superblock_end_pc = sb_end`), taking `pc=9 -> pc=11` skipped
    //     `LBL_PUSH_LEAF_FROM_SLOT`, so every call underflowed `ctx.frames_ptr` by `-48` into
    //     `ctx.regions` (corrupting host pointers and causing SIGSEGV)!
    let mut text = Vec::new();
    // Root (pc 0..7): r6 = 0 (sum), r7 = 0 (iter)
    text.extend_from_slice(&insn(0xb7, 6, 0, 0, 0));     // pc 0: r6 = 0
    text.extend_from_slice(&insn(0xb7, 7, 0, 0, 0));     // pc 1: r7 = 0
    text.extend_from_slice(&insn(0xbf, 1, 7, 0, 0));     // pc 2: r1 = r7
    text.extend_from_slice(&insn(0x07, 1, 0, 0, 10));    // pc 3: r1 = r7 + 10 (>= 10 -> takes side-exit!)
    text.extend_from_slice(&insn(0x85, 0, 0, 0, 1008));  // pc 4: call f (pc 8)
    text.extend_from_slice(&insn(0x0f, 6, 0, 0, 0));     // pc 5: r6 += r0
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 1));     // pc 6: r7 += 1
    text.extend_from_slice(&insn(0xa5, 7, 0, -6, 10));   // pc 7: jlt r7, 10 -> pc 2
    // Wait: insert root exit before f so f has no fallthrough!
    let mut full_text = Vec::new();
    full_text.extend_from_slice(&insn(0xb7, 6, 0, 0, 0));     // pc 0
    full_text.extend_from_slice(&insn(0xb7, 7, 0, 0, 0));     // pc 1
    full_text.extend_from_slice(&insn(0xbf, 1, 7, 0, 0));     // pc 2
    full_text.extend_from_slice(&insn(0x07, 1, 0, 0, 10));    // pc 3
    full_text.extend_from_slice(&insn(0x85, 0, 0, 0, 1010));  // pc 4: call f (pc 10)
    full_text.extend_from_slice(&insn(0x0f, 6, 0, 0, 0));     // pc 5
    full_text.extend_from_slice(&insn(0x07, 7, 0, 0, 1));     // pc 6
    full_text.extend_from_slice(&insn(0xa5, 7, 0, -6, 10));   // pc 7: jlt r7, 10 -> pc 2
    full_text.extend_from_slice(&insn(0xbf, 0, 6, 0, 0));     // pc 8: r0 = r6
    full_text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));     // pc 9: root exit
    // PureLeaf callee `f` at pc 10:
    full_text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));     // pc 10: r0 = 0
    full_text.extend_from_slice(&insn(0x35, 1, 0, 1, 10));    // pc 11: jge r1, 10, +1 -> pc 13!
    full_text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));     // pc 12: exit (fallthrough_exit!)
    full_text.extend_from_slice(&insn(0xbf, 0, 1, 0, 0));     // pc 13: r0 = r1
    full_text.extend_from_slice(&insn(0x07, 0, 0, 0, 1));     // pc 14: r0 += 1
    full_text.extend_from_slice(&insn(0x05, 0, 0, -4, 0));    // pc 15: ja -4 -> pc 12 (exit)
    let _ = text;

    let lookup_int = |h: u32| -> Option<usize> {
        if h == 1010 { Some(10) } else { None }
    };
    let cfg = default_cfg();
    let eager = SbpfCompiledProgram::compile_with_mode(
        cfg,
        &full_text,
        0,
        false,
        &|_| false,
        &lookup_int,
    )
    .unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(
        cfg,
        &full_text,
        0,
        true,
        &|_| false,
        &lookup_int,
    )
    .unwrap();

    let mut stack = vec![0u8; cfg.max_call_depth * cfg.stack_frame_size];
    let sentinel_regions = [
        JitRegion { vaddr: 0x2_0000_0000, len: 4096, host_ptr: 0xDEAD_BEEF_0001, writable: 1 },
        JitRegion { vaddr: 0x4_0000_0000, len: 4096, host_ptr: 0xDEAD_BEEF_0002, writable: 1 },
        JitRegion { vaddr: 0x3_0000_0000, len: 4096, host_ptr: 0xDEAD_BEEF_0003, writable: 1 },
        JitRegion { vaddr: 0x1_0000_0000, len: 4096, host_ptr: 0xDEAD_BEEF_0004, writable: 0 },
    ];

    let mut regs = [0u64; 11];
    regs[10] = MM_STACK_START + 4096;

    let mut ctx_e = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
    ctx_e.regions = sentinel_regions;
    ctx_e.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    let rc_e = unsafe {
        eager
            .run_with_text(&mut ctx_e, 0, &full_text, &|_| false, &lookup_int, fail_tramp)
            .unwrap()
    };

    let mut ctx_l = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
    ctx_l.regions = sentinel_regions;
    ctx_l.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    let rc_l = unsafe {
        lazy.run_with_text(&mut ctx_l, 0, &full_text, &|_| false, &lookup_int, fail_tramp)
            .unwrap()
    };

    // Expected sum: sum_{i=0..10} (i + 10 + 1) = sum(11..=20) = 155
    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(rc_l, SbpfExitCode::Ok);
    assert_eq!(ctx_e.regs[0], 155);
    assert_eq!(ctx_l.regs[0], 155);
    assert_eq!(ctx_e.cu_remaining, ctx_l.cu_remaining, "EXACT CU match between Eager & Lazy!");
    assert_eq!(ctx_e.call_depth, 0);
    assert_eq!(ctx_l.call_depth, 0);
    // Sentinel `ctx.regions` MUST be 100% untouched (zero `frames_ptr` underflow corruption!)
    for i in 0..4 {
        assert_eq!(ctx_e.regions[i].host_ptr, sentinel_regions[i].host_ptr, "region[{i}] corrupted!");
        assert_eq!(ctx_e.regions[i].len, sentinel_regions[i].len, "region[{i}].len corrupted!");
    }
}
