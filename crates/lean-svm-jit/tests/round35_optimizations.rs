//! Round 35 optimization & soundness regression tests:
//! - Pass 35A: Cold CoW Write-RCE Retry (`LBL_RCE_COW_RESOLVE_W`) — 0 CoW deopts, 0 duplicated
//!   slow-path body, exact OOB/RO direct-deopt fault PC without spurious CoW, 1-base & 2-base!
//! - Pass 35B: 5-byte zero-`mov` RIP-relative Cold OOC stubs (`call LBL_EXACT_OOC_COLD_RIP`) —
//!   exact OOC at every CU boundary `1..k` in Eager & Lazy!
//! - Pass 35C: Shared cold `LBL_RCE_FIXED_SLOW_TAIL_{R,W}` & `LBL_RCE_L2_TAIL_{R,W}` across all
//!   35 specialized RCE helpers (non-canonical fixed regions, L2 `small_tlb` hit/miss, `Rcx` intact)!
//! - Pass 35D: Compact 5-insn `PureLeafSuperblock` & `PureLeafThunk` prologue (`cmp [r15+3376], 0|-48`,
//!   `mov [r15+3372], eax`, `LBL_PUSH_LEAF_FROM_SLOT`) — hot hit, OOM cold materialization, OOC & depth!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::jit::JitRegion;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};
use lean_svm_jit::x64::{self, Cond, Insn as X64Insn, Reg};
use std::sync::atomic::{AtomicUsize, Ordering};

const MM_RODATA_START: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const MM_HEAP_START: u64 = 0x3_0000_0000;
const MM_INPUT_START: u64 = 0x4_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn push_insns(out: &mut Vec<u8>, insns: &[[u8; 8]]) {
    for i in insns {
        out.extend_from_slice(i);
    }
}

static COW_MAT_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn cow_test_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let kind = ctx.cb_kind as i32;
    let addr = ctx.slow_mem_addr;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
    let width = (ctx.syscall_or_op & 0xFF) as u64;

    if kind == CB_KIND_RESOLVE_ADDR {
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                if is_store && r.writable == 2 {
                    COW_MAT_COUNT.fetch_add(1, Ordering::Relaxed);
                    let entry = TlbEntry {
                        vaddr: r.vaddr,
                        read_len: r.len,
                        write_len: r.len,
                        host_ptr: r.host_ptr,
                    };
                    ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                }
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }

    if kind == CB_KIND_SLOW_MEM {
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = (r.host_ptr.wrapping_add(addr - r.vaddr)) as *mut u8;
                let w = width as usize;
                if is_store {
                    let b = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, w);
                } else {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), w);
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

fn make_cow_ctx(
    cu: i64,
    regs: [u64; 11],
    stack: &mut [u8],
    heap: &mut [u8],
    input: &mut [u8],
    rodata: &[u8],
    ro_vaddr: u64,
) -> SbpfJitContext {
    let mut r = regs;
    r[10] = MM_STACK_START + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &r);
    ctx.regions = [
        JitRegion {
            vaddr: MM_STACK_START,
            len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion {
            vaddr: MM_INPUT_START,
            len: input.len() as u64,
            host_ptr: input.as_mut_ptr() as u64,
            writable: 2, // CoW!
        },
        JitRegion {
            vaddr: MM_HEAP_START,
            len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion {
            vaddr: ro_vaddr,
            len: rodata.len() as u64,
            host_ptr: rodata.as_ptr() as u64,
            writable: 0,
        },
    ];
    ctx.fixed_regions[1] = TlbEntry {
        vaddr: ro_vaddr,
        read_len: rodata.len() as u64,
        write_len: 0,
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
        read_len: heap.len() as u64,
        write_len: heap.len() as u64,
        host_ptr: heap.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    // CoW input in L1: readable, write_len = 0!
    ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry {
        vaddr: MM_INPUT_START,
        read_len: input.len() as u64,
        write_len: 0,
        host_ptr: input.as_mut_ptr() as u64,
    };
    ctx
}

#[test]
fn test_r35a_cow_write_rce_zero_deopt_and_exact_oob_ro_fault() {
    // 2-base RCE: read from `r2` (rodata/heap), write 24 bytes to `r1` (CoW input!), plus stack op
    // verifying `Rcx == host_r10` survives `LBL_RCE_COW_RESOLVE_W` intact!
    let mut text = Vec::new();
    push_insns(
        &mut text,
        &[
            enc(0x7b, 10, 3, -8, 0),  // stxdw [r10-8], r3 (marker on stack)
            enc(0x79, 4, 2, 0, 0),    // r4 = [r2+0]
            enc(0x79, 5, 2, 8, 0),    // r5 = [r2+8]
            enc(0x7b, 1, 4, 0, 0),    // [r1+0] = r4  (CoW first-write!)
            enc(0x7b, 1, 5, 8, 0),    // [r1+8] = r5
            enc(0x7b, 1, 3, 16, 0),   // [r1+16] = r3
            enc(0x79, 0, 10, -8, 0),  // r0 = [r10-8] (must still read marker via pinned Rcx!)
            enc(0x0f, 0, 4, 0, 0),    // r0 += r4
            enc(0x0f, 0, 5, 0, 0),    // r0 += r5
            enc(0x95, 0, 0, 0, 0),    // exit
        ],
    );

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
            &|_| false,
            &|_| None,
        )
        .unwrap();

        let mut stack = vec![0u8; 64 * 4096];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        let mut rodata = vec![0u8; 4096];
        rodata[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        rodata[8..16].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());

        // 1. CoW first-write to `MM_INPUT_START`: MUST materialize in-JIT with ZERO RCE deopts!
        COW_MAT_COUNT.store(0, Ordering::Relaxed);
        prog.reset_runtime_telemetry();
        let mut regs = [0u64; 11];
        regs[1] = MM_INPUT_START + 64;
        regs[2] = MM_RODATA_START;
        regs[3] = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut ctx = make_cow_ctx(1000, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "lazy={lazy}");
        let (deopts, adhocs, _) = prog.runtime_telemetry();
        assert_eq!(deopts, 0, "Pass 35A CoW first-write must have 0 RCE deopts (lazy={lazy})");
        assert_eq!(adhocs, 0, "Pass 35A CoW first-write must have 0 Adhoc runs (lazy={lazy})");
        assert_eq!(COW_MAT_COUNT.load(Ordering::Relaxed), 1);
        assert_eq!(
            ctx.regs[0],
            0xDEAD_BEEF_CAFE_BABEu64
                .wrapping_add(0x1111_2222_3333_4444)
                .wrapping_add(0x5555_6666_7777_8888)
        );
        assert_eq!(ctx.cu_remaining, 990);
        assert_eq!(u64::from_le_bytes(input[64..72].try_into().unwrap()), 0x1111_2222_3333_4444);
        assert_eq!(u64::from_le_bytes(input[72..80].try_into().unwrap()), 0x5555_6666_7777_8888);
        assert_eq!(u64::from_le_bytes(input[80..88].try_into().unwrap()), 0xDEAD_BEEF_CAFE_BABE);

        // 2. Write to RO `.rodata` (`r1 = MM_RODATA_START + 64`): MUST trap AccessViolation at pc=3
        //    with exact CU consumed (4 insns: pc 0, 1, 2, 3 -> 996) and 0 CoW materializations!
        COW_MAT_COUNT.store(0, Ordering::Relaxed);
        regs[1] = MM_RODATA_START + 64;
        let mut ctx = make_cow_ctx(1000, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation, "RO write must trap (lazy={lazy})");
        assert_eq!(ctx.next_pc, 3, "exact faulting store PC=3 (lazy={lazy})");
        assert_eq!(ctx.cu_remaining, 996, "exact CU consumed before fault (lazy={lazy})");
        assert_eq!(COW_MAT_COUNT.load(Ordering::Relaxed), 0);

        // 3. OOB read on `base_r2` (`r2 = MM_RODATA_START + 4096`): MUST trap at pc=1 with 0 CoW!
        COW_MAT_COUNT.store(0, Ordering::Relaxed);
        regs[1] = MM_INPUT_START + 64;
        regs[2] = MM_RODATA_START + 4096;
        let mut ctx = make_cow_ctx(1000, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation, "OOB base2 read must trap (lazy={lazy})");
        assert_eq!(ctx.next_pc, 1, "exact faulting load PC=1 (lazy={lazy})");
        assert_eq!(COW_MAT_COUNT.load(Ordering::Relaxed), 0, "base2 OOB must NOT materialize base1 CoW!");
    }
}

#[test]
fn test_r35b_five_byte_cold_ooc_exact_boundaries() {
    // 6-instruction basic block + branch into 4-instruction block: verify exact OOC at EVERY CU 1..10!
    let mut text = Vec::new();
    push_insns(
        &mut text,
        &[
            enc(0x07, 1, 0, 0, 1),   // pc=0: r1 += 1
            enc(0x07, 1, 0, 0, 2),   // pc=1: r1 += 2
            enc(0x07, 1, 0, 0, 3),   // pc=2: r1 += 3
            enc(0x07, 1, 0, 0, 4),   // pc=3: r1 += 4
            enc(0xbf, 0, 1, 0, 0),   // pc=4: r0 = r1
            enc(0x15, 2, 0, 1, 99),  // pc=5: jeq r2, 99, +1
            enc(0x07, 0, 0, 0, 10),  // pc=6: r0 += 10
            enc(0x07, 0, 0, 0, 20),  // pc=7: r0 += 20
            enc(0x07, 0, 0, 0, 30),  // pc=8: r0 += 30
            enc(0x95, 0, 0, 0, 0),   // pc=9: exit
        ],
    );
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };

    // Verify cold OOC stub in Eager is strictly 5 bytes per block (no `mov eax, imm32` before `call`)!
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .unwrap();
    let stats = eager.code_size_stats();
    assert_eq!(
        stats.cold_ooc_bytes,
        stats.compiled_blocks * 5,
        "Pass 35B cold OOC stubs must be exactly 5 bytes per block! stats={stats:?}"
    );

    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
            .unwrap();
        let mut stack = vec![0u8; 64 * 4096];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        let rodata = vec![0u8; 4096];

        for cu in 1i64..=12 {
            let mut regs = [0u64; 11];
            regs[1] = 100;
            let mut ctx = make_cow_ctx(cu, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                    .unwrap()
            };
            if cu < 10 {
                assert_eq!(rc, SbpfExitCode::OutOfCompute, "cu={cu} lazy={lazy}");
                assert_eq!(ctx.cu_remaining, 0, "exact 0 CU on OOC (cu={cu}, lazy={lazy})");
                assert_eq!(ctx.next_pc, cu as u64, "exact OOC PC (cu={cu}, lazy={lazy})");
            } else {
                assert_eq!(rc, SbpfExitCode::Ok, "cu={cu} lazy={lazy}");
                assert_eq!(ctx.regs[0], 170);
                assert_eq!(ctx.cu_remaining, cu - 10);
            }
        }
    }
}

#[test]
fn test_r35c_shared_cold_rce_tails_noncanonical_fixed_and_l2() {
    // 16-byte specialized RCE read (`LBL_RCE_R_15`) hitting:
    // (a) non-canonical `.rodata` (`ro_vaddr = MM_RODATA_START + 0x1000` -> `LBL_RCE_FIXED_SLOW_TAIL_R`),
    // (b) L1-evicted input hitting L2 `small_tlb` (`LBL_RCE_L2_TAIL_R`),
    // both preserving pinned `Rcx == host_r10`!
    let mut text = Vec::new();
    push_insns(
        &mut text,
        &[
            enc(0x7b, 10, 3, -8, 0),  // [r10-8] = r3
            enc(0x79, 4, 1, 0, 0),    // r4 = [r1+0]
            enc(0x79, 5, 1, 8, 0),    // r5 = [r1+8]  (span=16 -> LBL_RCE_R_15!)
            enc(0x79, 0, 10, -8, 0),  // r0 = [r10-8] (checks Rcx preserved!)
            enc(0x0f, 0, 4, 0, 0),
            enc(0x0f, 0, 5, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ],
    );
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };

    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
            .unwrap();
        let mut stack = vec![0u8; 64 * 4096];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        let mut rodata = vec![0u8; 4096];
        rodata[0..8].copy_from_slice(&0x1000_0000_0000_0001u64.to_le_bytes());
        rodata[8..16].copy_from_slice(&0x2000_0000_0000_0002u64.to_le_bytes());
        input[128..136].copy_from_slice(&0x3000_0000_0000_0003u64.to_le_bytes());
        input[136..144].copy_from_slice(&0x4000_0000_0000_0004u64.to_le_bytes());

        // (a) Non-canonical `.rodata` -> exercises `LBL_RCE_FIXED_SLOW_TAIL_R`!
        let mut regs = [0u64; 11];
        regs[1] = MM_RODATA_START + 0x1000;
        regs[3] = 0xAA;
        let mut ctx = make_cow_ctx(
            1000,
            regs,
            &mut stack,
            &mut heap,
            &mut input,
            &rodata,
            MM_RODATA_START + 0x1000,
        );
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "non-canonical fixed tail (lazy={lazy})");
        assert_eq!(ctx.regs[0], 0x3000_0000_0000_0003u64 + 0xAA);

        // (b) Evict L1, install L2 `small_tlb` -> exercises `LBL_RCE_L2_TAIL_R`!
        regs[1] = MM_INPUT_START + 128;
        let mut ctx = make_cow_ctx(1000, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry::default();
        ctx.small_tlb[small_tlb_bucket(MM_INPUT_START + 128)] = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: input.len() as u64,
            write_len: input.len() as u64,
            host_ptr: input.as_mut_ptr() as u64,
        };
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "L2 tail hit (lazy={lazy})");
        assert_eq!(ctx.regs[0], 0x7000_0000_0000_0007u64 + 0xAA);
        let (deopts, _, _) = prog.runtime_telemetry();
        assert_eq!(deopts, 0);
    }
}

#[test]
fn test_r35d_compact_pure_leaf_superblock_and_thunk_prologue() {
    // Caller at pc=0 calls `PureLeafSuperblock` at pc=4 (`BumpAllocator`-style: hot path returns
    // `r1 + 7`, cold side-exit branches to pc=9 `mov r0, 0xBAD; exit` materializing via
    // `LBL_PUSH_LEAF_FROM_SLOT`!). Also a 2-insn `PureLeafThunk` at pc=2 calling pc=4!
    let mut text = Vec::new();
    push_insns(
        &mut text,
        &[
            // pc=0: call pc=2 (PureLeafThunk) or pc=4 (PureLeafSuperblock)
            enc(0x85, 0, 0, 0, 1001), // pc=0: call thunk (pc=2)
            enc(0x95, 0, 0, 0, 0),    // pc=1: exit
            // pc=2: PureLeafThunk -> calls pc=4, exits
            enc(0x85, 0, 0, 0, 1002), // pc=2: call leaf_sb (pc=4)
            enc(0x95, 0, 0, 0, 0),    // pc=3: exit
            // pc=4: PureLeafSuperblock (5 insns hot, 2 insns cold side-exit)
            enc(0xbf, 0, 1, 0, 0),    // pc=4: r0 = r1
            enc(0x15, 1, 0, 3, 0),    // pc=5: if r1 == 0 goto pc=9 (cold side-exit!)
            enc(0x07, 0, 0, 0, 7),    // pc=6: r0 += 7
            enc(0x07, 0, 0, 0, 1),    // pc=7: r0 += 1
            enc(0x95, 0, 0, 0, 0),    // pc=8: exit
            // pc=9: cold side-exit block
            enc(0xb7, 0, 0, 0, 0xBAD), // pc=9: r0 = 0xBAD
            enc(0x95, 0, 0, 0, 0),     // pc=10: exit
        ],
    );
    let lookup_int = |h: u32| match h {
        1001 => Some(2usize),
        1002 => Some(4usize),
        _ => None,
    };

    // Confirm Pass 35D emitted `CmpMemImm64(R15, 3376, 0)` + `Store32(R15, Rax, 3372)`!
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        max_call_depth: 4,
        ..SbpfCompileConfig::default()
    };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup_int)
        .unwrap();
    let code = eager.machine_code_bytes();
    let mut off = 0usize;
    let mut saw_cmp_m48 = false;
    let mut saw_store_tail = false;
    while off < code.len() {
        let (ins, len) = x64::decode_insn(&code[off..]).expect("valid x86-64");
        if matches!(ins, X64Insn::CmpMemImm64(Reg::R15, 3376, -48)) {
            saw_cmp_m48 = true;
        }
        if matches!(ins, X64Insn::Store32(Reg::R15, Reg::Rax, 3372)) {
            saw_store_tail = true;
        }
        let _ = Cond::Ge;
        off += len;
    }
    assert!(saw_cmp_m48, "Pass 35D must emit CmpMemImm64(R15, 3376, -48) for PureLeafThunk");
    assert!(saw_store_tail, "Pass 35D must emit Store32(R15, Rax, 3372) in PureLeafSuperblock/Thunk");

    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &lookup_int)
            .unwrap();
        let mut stack = vec![0u8; 4 * 4096];
        let mut heap = vec![0u8; 4096];
        let mut input = vec![0u8; 4096];
        let rodata = vec![0u8; 4096];

        // 1. Hot path (r1 = 10 -> r0 = 18, exact CU = 1(call)+1(call)+5(sb)+1(exit)+1(exit) = 9)
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_cow_ctx(100, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "hot path (lazy={lazy})");
        assert_eq!(ctx.regs[0], 18);
        assert_eq!(ctx.cu_remaining, 91);

        // 2. Cold side-exit path (r1 = 0 -> materializes frame via `CTX_SLOW_MEM_TAIL_OFF` -> r0 = 0xBAD,
        //    exact CU = 1(call)+1(call)+2(pc4..5)+2(pc9..10)+1(exit)+1(exit) = 8!)
        regs[1] = 0;
        let mut ctx = make_cow_ctx(100, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "cold side-exit (lazy={lazy})");
        assert_eq!(ctx.regs[0], 0xBAD);
        assert_eq!(ctx.cu_remaining, 92);

        // 3. Exact CallDepthExceeded with max_call_depth = 2 (pc=0 -> pc=2 ok at depth 1 -> pc=4 exceeds depth 2!)
        let cfg_d2 = SbpfCompileConfig {
            version: Version::V0,
            max_call_depth: 2,
            ..SbpfCompileConfig::default()
        };
        let prog_d2 = SbpfCompiledProgram::compile_with_mode(
            cfg_d2,
            &text,
            0,
            lazy,
            &|_| false,
            &lookup_int,
        )
        .unwrap();
        regs[1] = 10;
        let mut ctx = make_cow_ctx(100, regs, &mut stack, &mut heap, &mut input, &rodata, MM_RODATA_START);
        let rc = unsafe {
            prog_d2
                .run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, cow_test_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::CallDepthExceeded, "depth=2 trap (lazy={lazy})");
        assert_eq!(ctx.next_pc, 2, "must trap at pc=2 call (lazy={lazy})");
    }
}
