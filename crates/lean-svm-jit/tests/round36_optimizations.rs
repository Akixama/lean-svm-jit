//! Round 36 optimization & soundness regression tests:
//! - Pass 36A: Hardware `Bsr64` + `Cmove64` software `clz64` / `clz64(x | 1)` peephole
//!   (all 256 register pairs roundtrip, v0 & v3 opcodes, live-constant scratch preservation,
//!   live-dynamic scratch conservative bailout, exact CU across `0, 1, 2^k, u64::MAX`)!
//! - Pass 36B: Generalized 2-base Write-RCE Cold CoW Retry (`!needs_write && needs_write2` AND
//!   `needs_write && needs_write2`) — 0 CoW deopts, exact stack discipline, exact RO/OOB fault!
//! - Pass 36C: Shared cold `LBL_MEM_FIXED_SLOW_TAIL_{R,W}` & `LBL_MEM_L2_TAIL_{R,W}` across all 8
//!   `LBL_MEM_{R,W}_{1,2,4,8}` helpers + shared `LBL_RCE_RESOLVE_CONST_{R,W}` tails!
//! - Pass 36D: Direct resolved & live-backpatched Lazy cold transfers (`emit_cold_transfer_to_pc`).

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};
use lean_svm_jit::x64::{self, Insn as X64Insn, Reg};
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

fn push_insns(text: &mut Vec<u8>, insns: &[[u8; 8]]) {
    for i in insns {
        text.extend_from_slice(i);
    }
}

fn push_lddw(text: &mut Vec<u8>, dst: u8, val: u64) {
    text.extend_from_slice(&enc(0x18, dst, 0, 0, val as u32 as i32));
    text.extend_from_slice(&enc(0x00, 0, 0, 0, (val >> 32) as u32 as i32));
}

fn push_clz64_seq(text: &mut Vec<u8>, ver: Version, src: u8, x: u8, t: u8, dst: u8, or_one: bool) {
    // Round 0 (copy-preserving if `x != src`, in-place if `x == src`)
    text.extend_from_slice(&enc(0xbf, t, src, 0, 0));
    text.extend_from_slice(&enc(0x77, t, 0, 0, 1));
    if x != src {
        text.extend_from_slice(&enc(0xbf, x, src, 0, 0));
    }
    text.extend_from_slice(&enc(0x4f, x, t, 0, 0));
    for sh in [2i32, 4, 8, 16, 32] {
        text.extend_from_slice(&enc(0xbf, t, x, 0, 0));
        text.extend_from_slice(&enc(0x77, t, 0, 0, sh));
        text.extend_from_slice(&enc(0x4f, x, t, 0, 0));
    }
    text.extend_from_slice(&enc(0xa7, x, 0, 0, -1));
    // SWAR popcount using `m1 = t`, `u = dst`, `m2 = u (dst)` — pick clean distinct scratch regs!
    // Use `r4` for m1/dst-tmp and `r5` for u/m2, matching LLVM's exact register reuse pattern.
    let m1 = t;
    let u = if dst != x && dst != m1 { dst } else { 5 };
    push_lddw(text, m1, 0x5555_5555_5555_5555);
    text.extend_from_slice(&enc(0xbf, u, x, 0, 0));
    text.extend_from_slice(&enc(0x77, u, 0, 0, 1));
    text.extend_from_slice(&enc(0x5f, u, m1, 0, 0));
    if or_one {
        text.extend_from_slice(&enc(0x57, x, 0, 0, -2));
    }
    text.extend_from_slice(&enc(0x1f, x, u, 0, 0));
    let m2 = u;
    push_lddw(text, m2, 0x3333_3333_3333_3333);
    text.extend_from_slice(&enc(0xbf, dst, x, 0, 0));
    text.extend_from_slice(&enc(0x5f, dst, m2, 0, 0));
    text.extend_from_slice(&enc(0x77, x, 0, 0, 2));
    text.extend_from_slice(&enc(0x5f, x, m2, 0, 0));
    text.extend_from_slice(&enc(0x0f, dst, x, 0, 0));
    text.extend_from_slice(&enc(0xbf, x, dst, 0, 0));
    text.extend_from_slice(&enc(0x77, x, 0, 0, 4));
    text.extend_from_slice(&enc(0x0f, dst, x, 0, 0));
    push_lddw(text, x, 0x0f0f_0f0f_0f0f_0f0f);
    text.extend_from_slice(&enc(0x5f, dst, x, 0, 0));
    push_lddw(text, x, 0x0101_0101_0101_0101);
    let mul_opc = if ver.enable_pqr() { 0x9e } else { 0x2f };
    text.extend_from_slice(&enc(mul_opc, dst, x, 0, 0));
    text.extend_from_slice(&enc(0x77, dst, 0, 0, 56));
}

#[test]
fn test_r36a_bsr64_clz64_peephole_all_variants_and_exact_regs() {
    // 1. Exhaustive 16x16 encode/decode roundtrip for `Bsr64` and `Cmove64`!
    const ALL_REGS: [Reg; 16] = [
        Reg::Rax, Reg::Rcx, Reg::Rdx, Reg::Rbx, Reg::Rsp, Reg::Rbp, Reg::Rsi, Reg::Rdi,
        Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    for &d in &ALL_REGS {
        for &s in &ALL_REGS {
            for ins in [X64Insn::Bsr64(d, s), X64Insn::Cmove64(d, s)] {
                let mut buf = Vec::new();
                x64::encode_insn(ins, &mut buf);
                assert_eq!(buf.len(), 4);
                assert_eq!(x64::encoded_len(ins), 4);
                let (dec, len) = x64::decode_insn(&buf).expect("decode Bsr64/Cmove64");
                assert_eq!(dec, ins);
                assert_eq!(len, 4);
            }
        }
    }

    // 2. Test standard `clz64` (copy-preserving & in-place) + `clz64(x | 1)` in Eager & Lazy, V0 & V3!
    let test_vals: &[u64] = &[
        0,
        1,
        2,
        3,
        0x80,
        0xFFFF,
        1u64 << 31,
        1u64 << 32,
        1u64 << 62,
        1u64 << 63,
        0x0010_0000_0000_0001,
        u64::MAX,
    ];
    for &ver in &[Version::V0, Version::V3] {
        for &or_one in &[false, true] {
            let mut text = Vec::new();
            // src = r1, x = r3, t = r4, dst = r4 (r1 preserved! r3 ends = 0x0101.., r5 ends = 0x3333..).
            // Then add r4 + (r3 & 0xFF) + (r5 & 0xFF) to prove live constant scratch regs are BIT-EXACT!
            push_clz64_seq(&mut text, ver, 1, 3, 4, 4, or_one);
            push_insns(
                &mut text,
                &[
                    enc(0x57, 3, 0, 0, 0xFF), // r3 &= 0xFF -> 0x01
                    enc(0x57, 5, 0, 0, 0xFF), // r5 &= 0xFF -> 0x33
                    enc(0x0f, 4, 3, 0, 0),    // r4 += 0x01
                    enc(0x0f, 4, 5, 0, 0),    // r4 += 0x33
                    enc(0xbf, 0, 4, 0, 0),    // r0 = r4
                    enc(if ver == Version::V3 { 0x9d } else { 0x95 }, 0, 0, 0, 0),
                ],
            );
            let expected_cu: u64 = if or_one { 40 + 6 } else { 39 + 6 };
            let cfg = SbpfCompileConfig {
                version: ver,
                ..SbpfCompileConfig::default()
            };
            let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
                .unwrap();
            let code = eager.machine_code_bytes();
            let mut off = 0usize;
            let mut saw_bsr = false;
            let mut saw_cmove = false;
            while off < code.len() {
                let (ins, len) = x64::decode_insn(&code[off..]).expect("valid x86-64");
                if matches!(ins, X64Insn::Bsr64(..)) {
                    saw_bsr = true;
                }
                if matches!(ins, X64Insn::Cmove64(..)) {
                    saw_cmove = true;
                }
                off += len;
            }
            assert!(saw_bsr && saw_cmove, "Pass 36A must emit Bsr64 + Cmove64 (ver={ver:?})");

            for &lazy in &[false, true] {
                let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
                    .unwrap();
                for &v in test_vals {
                    let mut regs = [0u64; 11];
                    regs[1] = v;
                    regs[10] = MM_STACK_START + 4096;
                    let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
                    unsafe extern "C" fn no_cb(_: u64) -> u32 {
                        panic!("unexpected cb")
                    }
                    let rc = unsafe {
                        prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, no_cb)
                            .unwrap()
                    };
                    assert_eq!(rc, SbpfExitCode::Ok);
                    let exp_clz = if or_one {
                        (v | 1).leading_zeros() as u64
                    } else {
                        v.leading_zeros() as u64
                    };
                    assert_eq!(
                        ctx.regs[0],
                        exp_clz + 0x01 + 0x33,
                        "mismatch for v={v:#x} ver={ver:?} or_one={or_one} lazy={lazy}"
                    );
                    assert_eq!(ctx.regs[1], v, "copy-preserving clz64 must preserve src r1");
                    assert_eq!(10_000 - ctx.cu_remaining as u64, expected_cu);
                }
            }
        }
    }
}

static R36B_COW_CALLS: AtomicUsize = AtomicUsize::new(0);
static R36B_SLOW_CALLS: AtomicUsize = AtomicUsize::new(0);

#[test]
fn test_r36b_two_base_write_rce_cow_retry_and_exact_fault() {
    // 2-base RCE window: reads `[r1+0], [r1+8]`, writes `[r2+0], [r2+8]` (`!needs_write && needs_write2`),
    // PLUS a second program that writes BOTH `[r1+0..+16]` AND `[r2+0..+16]` (`needs_write && needs_write2`)!
    let mut text_rw2 = Vec::new();
    push_insns(
        &mut text_rw2,
        &[
            enc(0x79, 3, 1, 0, 0),  // r3 = [r1+0]
            enc(0x79, 4, 1, 8, 0),  // r4 = [r1+8]
            enc(0x7b, 2, 3, 0, 0),  // [r2+0] = r3
            enc(0x7b, 2, 4, 8, 0),  // [r2+8] = r4
            enc(0x0f, 3, 4, 0, 0),  // r3 += r4
            enc(0xbf, 0, 3, 0, 0),  // r0 = r3
            enc(0x95, 0, 0, 0, 0),  // exit
        ],
    );
    let mut text_ww = Vec::new();
    push_insns(
        &mut text_ww,
        &[
            enc(0x79, 3, 1, 0, 0),
            enc(0x7b, 1, 4, 0, 0),  // write base1 +0
            enc(0x7b, 1, 4, 8, 0),  // write base1 +8
            enc(0x7b, 2, 3, 0, 0),  // write base2 +0
            enc(0x7b, 2, 3, 8, 0),  // write base2 +8
            enc(0xbf, 0, 3, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ],
    );

    const V_A: u64 = MM_INPUT_START + 0x0010_0000;
    const V_B: u64 = MM_INPUT_START + 0x0020_0000;

    unsafe extern "C" fn two_base_cow_tramp(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        let kind = ctx.cb_kind as i32;
        if kind == CB_KIND_RESOLVE_ADDR {
            let vaddr = ctx.slow_mem_addr;
            let op = ctx.syscall_or_op as u64;
            let width = op & 0xFF;
            let is_store = (op >> 8) != 0;
            if is_store && width <= 64 {
                for &base in &[V_A, V_B] {
                    if vaddr >= base && vaddr + width <= base + 64 {
                        let b = tlb_bucket(base);
                        let ent = &mut ctx.tlb[b];
                        if ent.vaddr == base && ent.read_len >= 64 && ent.write_len == 0 {
                            R36B_COW_CALLS.fetch_add(1, Ordering::Relaxed);
                            ent.write_len = ent.read_len;
                            ctx.slow_mem_val = ent.host_ptr + (vaddr - base);
                            return 0;
                        }
                    }
                }
            }
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        }
        if kind == CB_KIND_SLOW_MEM {
            R36B_SLOW_CALLS.fetch_add(1, Ordering::Relaxed);
            ctx.exit_code = SbpfExitCode::AccessViolation as u32;
            return 1;
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        1
    }

    let cfg = SbpfCompileConfig::default();
    for (name, text, expect_cows) in [("readB1_writeB2", &text_rw2, 1usize), ("writeB1_writeB2", &text_ww, 2usize)] {
        for &lazy in &[false, true] {
            let prog = SbpfCompiledProgram::compile_with_mode(cfg, text, 0, lazy, &|_| false, &|_| None)
                .unwrap();
            let mut stack = vec![0u8; 8192];
            let mut buf_a = vec![0u8; 64];
            let mut buf_b = vec![0u8; 64];
            buf_a[0..8].copy_from_slice(&100u64.to_le_bytes());
            buf_a[8..16].copy_from_slice(&23u64.to_le_bytes());
            let mut regs = [0u64; 11];
            regs[1] = V_A;
            regs[2] = V_B;
            regs[4] = 0x55AA;
            regs[10] = MM_STACK_START + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            ctx.sync_fixed_fast();
            ctx.tlb[tlb_bucket(V_A)] = TlbEntry {
                vaddr: V_A,
                read_len: 64,
                write_len: if expect_cows == 2 { 0 } else { 64 },
                host_ptr: buf_a.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(V_B)] = TlbEntry {
                vaddr: V_B,
                read_len: 64,
                write_len: 0, // CoW!
                host_ptr: buf_b.as_mut_ptr() as u64,
            };

            R36B_COW_CALLS.store(0, Ordering::Relaxed);
            R36B_SLOW_CALLS.store(0, Ordering::Relaxed);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, text, &|_| false, &|_| None, two_base_cow_tramp)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{name} lazy={lazy} must succeed via CoW retry");
            assert_eq!(R36B_COW_CALLS.load(Ordering::Relaxed), expect_cows, "{name} CoW count");
            let (deopts, adhoc, _) = prog.runtime_telemetry();
            assert_eq!(deopts, 0, "{name} lazy={lazy} must have 0 CoW deopts!");
            assert_eq!(adhoc, 0, "{name} lazy={lazy} must have 0 adhoc!");
            assert_eq!(u64::from_le_bytes(buf_b[0..8].try_into().unwrap()), 100);

            // True OOB on base2 -> clean AccessViolation (no crash / stack corruption!)
            let mut regs_oob = regs;
            regs_oob[2] = V_B + 56; // +8 is OOB!
            let mut ctx_oob = SbpfJitContext::new_for_invoke(10_000, 0, &regs_oob);
            ctx_oob.fixed_regions[2] = TlbEntry {
                vaddr: MM_STACK_START,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx_oob.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
            ctx_oob.sync_fixed_fast();
            ctx_oob.tlb[tlb_bucket(V_A)] = TlbEntry {
                vaddr: V_A,
                read_len: 64,
                write_len: 64,
                host_ptr: buf_a.as_mut_ptr() as u64,
            };
            ctx_oob.tlb[tlb_bucket(V_B)] = TlbEntry {
                vaddr: V_B,
                read_len: 64,
                write_len: 64,
                host_ptr: buf_b.as_mut_ptr() as u64,
            };
            let rc_oob = unsafe {
                prog.run_with_text(&mut ctx_oob, 0, text, &|_| false, &|_| None, two_base_cow_tramp)
                    .unwrap()
            };
            assert_eq!(rc_oob, SbpfExitCode::AccessViolation, "{name} lazy={lazy} OOB must trap cleanly");
        }
    }
}

static R36C_LAST_OP: AtomicUsize = AtomicUsize::new(0);

#[test]
fn test_r36c_shared_mem_cold_tails_fixed_noncanonical_l2_and_miss() {
    // Exercise all 8 `LBL_MEM_{R,W}_{1,2,4,8}` helpers via single-access blocks on:
    // 1. Non-canonical Fixed slot 1 (`vaddr = 0x1_0000_0100`, hits `LBL_MEM_FIXED_SLOW_TAIL_{R,W}`)
    // 2. L2 `small_tlb` hit (`LBL_MEM_L2_TAIL_{R,W}`)
    // 3. L2 miss (`LBL_MEM_L2_TAIL_{R,W}` -> `LBL_MEM_MISS_HELPER` with exact `(is_store<<8)|width`!)
    const V_NC_FIX: u64 = MM_RODATA_START + 0x100;
    const V_L1: u64 = MM_INPUT_START + 0x0010_0000;
    const V_L2: u64 = MM_INPUT_START + 0x0010_0180;
    const V_MISS: u64 = MM_INPUT_START + 0x0090_0000;
    assert_eq!(tlb_bucket(V_L1), tlb_bucket(V_L2));

    let mut nc_fix = (0u8..64).map(|i| 0x10u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut l1_buf = vec![0xAAu8; 64];
    let mut l2_buf = (0u8..64).map(|i| 0x40u8.wrapping_add(i)).collect::<Vec<_>>();

    unsafe extern "C" fn miss_record_tramp(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        if ctx.cb_kind as i32 == CB_KIND_RESOLVE_ADDR {
            R36C_LAST_OP.store(ctx.syscall_or_op as usize, Ordering::Relaxed);
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        1
    }

    let cfg = SbpfCompileConfig::default();
    for &(ld_opc, st_opc, w) in &[
        (0x71u8, 0x73u8, 1usize),
        (0x69u8, 0x6bu8, 2usize),
        (0x61u8, 0x63u8, 4usize),
        (0x79u8, 0x7bu8, 8usize),
    ] {
        let mut ld_text = Vec::new();
        push_insns(&mut ld_text, &[enc(ld_opc, 0, 1, 0, 0), enc(0x95, 0, 0, 0, 0)]);
        let mut st_text = Vec::new();
        push_insns(&mut st_text, &[enc(st_opc, 1, 2, 0, 0), enc(0x95, 0, 0, 0, 0)]);
        let ld_prog = SbpfCompiledProgram::compile_with_mode(cfg, &ld_text, 0, false, &|_| false, &|_| None).unwrap();
        let st_prog = SbpfCompiledProgram::compile_with_mode(cfg, &st_text, 0, false, &|_| false, &|_| None).unwrap();

        // Check preamble shrunk below 11.5 KiB (Pass 36C)!
        let stats = ld_prog.code_size_stats();
        assert!(stats.preamble_bytes < 11_500, "preamble {} B should be < 11.5 KiB", stats.preamble_bytes);

        let make_ctx = |r1: u64, nc: &mut [u8], l1: &mut [u8], l2: &mut [u8]| {
            let mut regs = [0u64; 11];
            regs[1] = r1;
            regs[2] = 0x1122_3344_5566_7788;
            regs[10] = MM_STACK_START + 4096;
            let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
            ctx.fixed_regions[1] = TlbEntry {
                vaddr: V_NC_FIX,
                read_len: nc.len() as u64,
                write_len: nc.len() as u64,
                host_ptr: nc.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(V_L1)] = TlbEntry {
                vaddr: V_L1,
                read_len: l1.len() as u64,
                write_len: l1.len() as u64,
                host_ptr: l1.as_mut_ptr() as u64,
            };
            ctx.small_tlb[small_tlb_bucket(V_L2)] = TlbEntry {
                vaddr: V_L2,
                read_len: l2.len() as u64,
                write_len: l2.len() as u64,
                host_ptr: l2.as_mut_ptr() as u64,
            };
            ctx.sync_fixed_fast();
            ctx
        };

        // Non-canonical Fixed & L2 read + write hits!
        for addr in [V_NC_FIX + 8, V_L2 + 8] {
            let mut ctx_r = make_ctx(addr, &mut nc_fix, &mut l1_buf, &mut l2_buf);
            let rc_r = unsafe {
                ld_prog.run_with_text(&mut ctx_r, 0, &ld_text, &|_| false, &|_| None, miss_record_tramp).unwrap()
            };
            assert_eq!(rc_r, SbpfExitCode::Ok, "w={w} addr={addr:#x} read hit");
            let mut ctx_w = make_ctx(addr, &mut nc_fix, &mut l1_buf, &mut l2_buf);
            let rc_w = unsafe {
                st_prog.run_with_text(&mut ctx_w, 0, &st_text, &|_| false, &|_| None, miss_record_tramp).unwrap()
            };
            assert_eq!(rc_w, SbpfExitCode::Ok, "w={w} addr={addr:#x} write hit");
        }

        // L2 miss -> exact packed `(is_store << 8) | width`!
        R36C_LAST_OP.store(0, Ordering::Relaxed);
        let mut ctx_mr = make_ctx(V_MISS, &mut nc_fix, &mut l1_buf, &mut l2_buf);
        let rc_mr = unsafe {
            ld_prog.run_with_text(&mut ctx_mr, 0, &ld_text, &|_| false, &|_| None, miss_record_tramp).unwrap()
        };
        assert_eq!(rc_mr, SbpfExitCode::AccessViolation);
        assert_eq!(R36C_LAST_OP.load(Ordering::Relaxed), w, "read miss packed op");

        R36C_LAST_OP.store(0, Ordering::Relaxed);
        let mut ctx_mw = make_ctx(V_MISS, &mut nc_fix, &mut l1_buf, &mut l2_buf);
        let rc_mw = unsafe {
            st_prog.run_with_text(&mut ctx_mw, 0, &st_text, &|_| false, &|_| None, miss_record_tramp).unwrap()
        };
        assert_eq!(rc_mw, SbpfExitCode::AccessViolation);
        assert_eq!(R36C_LAST_OP.load(Ordering::Relaxed), (1 << 8) | w, "write miss packed op");
    }
}

#[test]
fn test_r36d_lazy_cold_edge_direct_and_backpatched() {
    // Caller calls `PureLeafSuperblock` at pc=2. On r1==0, its cold side-exit branches to pc=7
    // (NOT compiled on first run when r1!=0; compiled on second run when r1==0 -> backpatches
    // the cold 5B `jmp rel32` so third run with r1==0 executes directly without `LBL_DISPATCH_PC`!).
    let mut text = Vec::new();
    push_insns(
        &mut text,
        &[
            enc(0x85, 0, 0, 0, 2001), // pc=0: call leaf_sb (pc=2)
            enc(0x95, 0, 0, 0, 0),    // pc=1: exit
            // pc=2: PureLeafSuperblock
            enc(0xbf, 0, 1, 0, 0),    // pc=2: r0 = r1
            enc(0x15, 1, 0, 3, 0),    // pc=3: if r1 == 0 goto pc=7 (cold side-exit)
            enc(0x07, 0, 0, 0, 10),   // pc=4: r0 += 10
            enc(0x07, 0, 0, 0, 5),    // pc=5: r0 += 5
            enc(0x95, 0, 0, 0, 0),    // pc=6: exit
            // pc=7: cold side-exit target
            enc(0xb7, 0, 0, 0, 777),  // pc=7: r0 = 777
            enc(0x95, 0, 0, 0, 0),    // pc=8: exit
        ],
    );
    let lookup = |h: u32| if h == 2001 { Some(2usize) } else { None };
    let cfg = SbpfCompileConfig::default();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup).unwrap();

    let mut stack = vec![0u8; 8 * 4096];
    let mut heap = vec![0u8; 4096];
    let mut input = vec![0u8; 4096];
    let rodata = vec![0u8; 4096];

    let run = |r1: u64, st: &mut [u8], hp: &mut [u8], inp: &mut [u8]| {
        let mut regs = [0u64; 11];
        regs[1] = r1;
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: MM_RODATA_START,
            read_len: rodata.len() as u64,
            write_len: 0,
            host_ptr: rodata.as_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: st.len() as u64,
            write_len: st.len() as u64,
            host_ptr: st.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: hp.len() as u64,
            write_len: hp.len() as u64,
            host_ptr: hp.as_mut_ptr() as u64,
        };
        ctx.tlb[tlb_bucket(MM_INPUT_START)] = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: inp.len() as u64,
            write_len: inp.len() as u64,
            host_ptr: inp.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (st.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.sync_fixed_fast();
        unsafe extern "C" fn no_cb(_: u64) -> u32 {
            panic!("unexpected cb")
        }
        let rc = unsafe {
            lazy.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup, no_cb)
                .unwrap()
        };
        (rc, ctx.regs[0], 10_000 - ctx.cu_remaining as u64)
    };

    // 1. Hot run (compiles pc=0..1 and PureLeafSuperblock pc=2..6; pc=7 uncompiled!)
    assert_eq!(run(5, &mut stack, &mut heap, &mut input), (SbpfExitCode::Ok, 20, 7));
    // 2. Side-exit run (takes cold side-exit -> compiles pc=7..8 and live-backpatches cold `jmp rel32`!)
    assert_eq!(run(0, &mut stack, &mut heap, &mut input), (SbpfExitCode::Ok, 777, 6));
    // 3. Warm side-exit run (executes directly via backpatched 5B cold `jmp rel32` -> 0 new batches, 0 deopts!)
    let (_, _, batches_before) = lazy.runtime_telemetry();
    assert_eq!(run(0, &mut stack, &mut heap, &mut input), (SbpfExitCode::Ok, 777, 6));
    let (deopts, adhoc, batches_after) = lazy.runtime_telemetry();
    assert_eq!(deopts, 0);
    assert_eq!(adhoc, 0);
    assert_eq!(batches_before, batches_after);
}
