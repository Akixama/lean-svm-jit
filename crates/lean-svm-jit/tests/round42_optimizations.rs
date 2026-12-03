//! Round 42 verification tests (Passes 42A, 42B, 42C):
//! - Pass 42A: Positive-immediate 32-bit `and64` (`w=0`, REX elided on `r0..r3`) AND cross-register
//!   `LDDW` constant delta (`mov`/`lea [rK + disp]`, 3–7B vs 10B `movabs`) preserving `prev_zf`!
//! - Pass 42B: Cold-mode (`rce_dup`) backpatched lazy edges (`jmp +5; call LBL_DISPATCH_PC_RIP; jmp -10`,
//!   `rel32 != 0`) + 2B `fast_jcc_rel8` forward skips inside speculative RCE fallbacks on BOTH
//!   hit and speculative-miss (taking the cold fallback branch & warming backpatch)!
//! - Pass 42C: Commuted Step-3B hardware `clz64` (`bsr64`+`cmove64`) across boundary inputs
//!   (`0, 1, 2, 1<<63, u64::MAX, 0x0000_0001_2345_6789`) AND `qword_cmp` 2B `rel8` loop!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};

const STACK_VA: u64 = 0x2_0000_0000;
const ACCT_VA: u64 = 0x4_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn push_lddw(insns: &mut Vec<[u8; 8]>, dst: u8, imm: u64) {
    insns.push(enc(0x18, dst, 0, 0, imm as u32 as i32));
    insns.push(enc(0x00, 0, 0, 0, (imm >> 32) as u32 as i32));
}

fn encode_insns(insns: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for i in insns {
        out.extend_from_slice(i);
    }
    out
}

#[repr(C)]
struct MemHarness {
    vaddr: u64,
    backing: Vec<u8>,
}

unsafe extern "C" fn mem_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let h = &mut *(ctx.user_data as *mut MemHarness);
    let len = h.backing.len() as u64;
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        let addr = ctx.slow_mem_addr;
        let op = ctx.syscall_or_op;
        let width = op & 0xFF;
        if addr >= h.vaddr && addr.saturating_add(width) <= h.vaddr + len {
            let host_base = h.backing.as_mut_ptr() as u64;
            let bucket = lean_svm_jit::sbpf_jit::tlb_bucket(addr);
            ctx.tlb[bucket] = TlbEntry {
                vaddr: h.vaddr,
                read_len: len,
                write_len: len,
                host_ptr: host_base,
            };
            ctx.slow_mem_val = host_base + (addr - h.vaddr);
            return 0;
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let addr = ctx.slow_mem_addr;
        let op = ctx.syscall_or_op;
        let width = (op & 0xFF) as usize;
        let is_store = (op >> 8) & 1 != 0;
        if addr >= h.vaddr && addr.saturating_add(width as u64) <= h.vaddr + len {
            let off = (addr - h.vaddr) as usize;
            if is_store {
                let v = ctx.slow_mem_val.to_le_bytes();
                h.backing[off..off + width].copy_from_slice(&v[..width]);
            } else {
                let mut v = [0u8; 8];
                v[..width].copy_from_slice(&h.backing[off..off + width]);
                ctx.slow_mem_val = u64::from_le_bytes(v);
            }
            return 0;
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn run_both_twice(
    text: &[u8],
    version: Version,
    regs_init: [u64; 10],
    cu_budget: i64,
    backing: &[u8],
) -> ((SbpfExitCode, u64, i64), (SbpfExitCode, u64, i64)) {
    let cfg = SbpfCompileConfig {
        version,
        ..Default::default()
    };
    let lookup_sys = |_h: u32| -> bool { false };
    let lookup_int = |_h: u32| -> Option<usize> { None };

    let run_one = |lazy: bool| -> (SbpfExitCode, u64, i64) {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            text,
            0,
            lazy,
            &lookup_sys,
            &lookup_int,
        )
        .expect("compile");
        let mut last = (SbpfExitCode::Ok, 0u64, 0i64);
        // Run twice on the SAME compiled program to exercise Pass 1 cold + Pass 2 warm backpatched paths!
        for _ in 0..2 {
            let mut stack = vec![0u8; 4096];
            let stack_top = STACK_VA + 4096;
            let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
            let mut h = MemHarness {
                vaddr: ACCT_VA,
                backing: backing.to_vec(),
            };
            let mut regs = [0u64; 11];
            regs[..10].copy_from_slice(&regs_init);
            regs[10] = stack_top;
            let mut ctx = SbpfJitContext::new_for_invoke(cu_budget, 0, &regs);
            ctx.user_data = (&mut h as *mut MemHarness) as *mut std::ffi::c_void;
            ctx.stack_bias = stack_bias;
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: STACK_VA,
                read_len: 4096,
                write_len: 4096,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            let code = unsafe {
                prog.run_with_text(&mut ctx, 0, text, &lookup_sys, &lookup_int, mem_trampoline)
                    .expect("run")
            };
            let cu_used = cu_budget.saturating_sub(ctx.cu_remaining);
            let cur = (code, ctx.regs[0], cu_used);
            if last.2 != 0 {
                assert_eq!(cur, last, "Pass 1 vs Pass 2 mismatch (lazy={lazy})");
            }
            last = cur;
        }
        last
    };

    (run_one(false), run_one(true))
}

#[test]
fn test_r42a_and64_pos_imm32_and_lddw_cross_reg_delta_preserves_zf() {
    let mut insns = Vec::new();
    // Force superblock with internal branch (`saw_internal_branch = true`) so Pass 42A LDDW delta fires!
    // pc=0: jeq r1, 0 -> skip_zero (off = +16)
    insns.push(enc(0x15, 1, 0, 16, 0));
    // pc=1: and64 r1, 0xff (w=0 32-bit zero-ext, clears upper 32 bits of 0xDEAD_BEEF_1234_5678!)
    insns.push(enc(0x57, 1, 0, 0, 0xff));
    // pc=2: and64 r2, 0xffff (w=0 32-bit zero-ext, sets ZF if low 16 bits == 0!)
    insns.push(enc(0x57, 2, 0, 0, 0xffff));
    // pc=3..4: lddw r3, 0x0000_0003_0000_0008 (10B movabs)
    push_lddw(&mut insns, 3, 0x0000_0003_0000_0008);
    // pc=5..6: lddw r4, 0x0000_0003_0000_0008 (exact match -> 3B MovRR64(r4, r3), preserves ZF of r2!)
    push_lddw(&mut insns, 4, 0x0000_0003_0000_0008);
    // pc=7..8: lddw r5, 0x0000_0003_0000_0000 (disp8 -8 -> 4B LeaDisp64(r5, r3, -8), preserves ZF of r2!)
    push_lddw(&mut insns, 5, 0x0000_0003_0000_0000);
    // pc=9..10: lddw r3, 0x0000_0003_0004_0000 (disp32 +262136 -> 7B LeaDisp64(r3, r3, ...), preserves ZF of r2!)
    push_lddw(&mut insns, 3, 0x0000_0003_0004_0000);
    // pc=11: jeq r2, 0 -> r2_was_zero (tests that LDDW deltas preserved ZF of r2!)
    insns.push(enc(0x15, 2, 0, 7, 0)); // target pc=19
    // pc=12..16: combine r1 ^ r2 ^ r3 ^ r4 ^ r5 -> r0; exit
    insns.push(enc(0xaf, 1, 2, 0, 0));
    insns.push(enc(0xaf, 1, 3, 0, 0));
    insns.push(enc(0xaf, 1, 4, 0, 0));
    insns.push(enc(0xaf, 1, 5, 0, 0));
    insns.push(enc(0xbf, 0, 1, 0, 0));
    insns.push(enc(0x95, 0, 0, 0, 0)); // pc=17: exit
    // pc=18 (skip_zero): r0 = 777; exit  [adjust pc=0 off to 17!]
    insns.push(enc(0xb7, 0, 0, 0, 777));
    insns.push(enc(0x95, 0, 0, 0, 0)); // pc=19: exit -> wait, adjust pc=11 target to pc=20!
    // pc=20 (r2_was_zero): r0 = r1 + r3 + r4 + r5; exit
    insns.push(enc(0x0f, 1, 3, 0, 0));
    insns.push(enc(0x0f, 1, 4, 0, 0));
    insns.push(enc(0x0f, 1, 5, 0, 0));
    insns.push(enc(0xbf, 0, 1, 0, 0));
    insns.push(enc(0x95, 0, 0, 0, 0));

    // Patch exact branch offsets: pc=0 -> pc=18 (+17), pc=11 -> pc=20 (+8)
    insns[0] = enc(0x15, 1, 0, 17, 0);
    insns[11] = enc(0x15, 2, 0, 8, 0);
    let text = encode_insns(&insns);

    // Case 1: r1 high bits set, r2 low 16 bits non-zero
    let mut r = [0u64; 10];
    r[1] = 0xDEAD_BEEF_1234_5678;
    r[2] = 0xCAFE_BABE_0000_1234;
    let exp1 = 0x78u64 ^ 0x1234u64 ^ 0x3_0004_0000u64 ^ 0x3_0000_0008u64 ^ 0x3_0000_0000u64;
    let (eg, lz) = run_both_twice(&text, Version::V0, r, 10_000, &[]);
    assert_eq!(eg, (SbpfExitCode::Ok, exp1, 14));
    assert_eq!(lz, eg);

    // Case 2: r2 high bits non-zero, low 16 bits ZERO -> `and64 r2, 0xffff` sets ZF=1 -> jumps to pc=20!
    r[2] = 0xCAFE_BABE_1234_0000;
    let exp2 = 0x78u64.wrapping_add(0x3_0004_0000).wrapping_add(0x3_0000_0008).wrapping_add(0x3_0000_0000);
    let (eg, lz) = run_both_twice(&text, Version::V0, r, 10_000, &[]);
    assert_eq!(eg, (SbpfExitCode::Ok, exp2, 13));
    assert_eq!(lz, eg);
}

#[test]
fn test_r42b_cold_rce_dup_backpatched_edges_and_rel8_skips() {
    // Speculative Read-RCE window across a WARM non-panic branch (`if r2 == 0 goto short_exit`),
    // forcing `rce_dup` emission with an internal branch inside `cold_emit_mode`!
    // When `backing` is only 8 bytes long (`r2 == 0`), the speculative 16-byte RCE check misses,
    // enters `rce_dup`, executes `[r1+0]` via `LBL_MEM_*`, takes the internal `jeq r2, 0` (2B rel8
    // + Pass 42B backpatched `jmp +5; call LBL_DISPATCH_PC_RIP; jmp -10`!), and returns `[r1+0]`!
    // Running TWICE exercises BOTH cold compilation & warm backpatched direct-jmp execution!
    let insns = [
        enc(0x79, 3, 1, 0, 0),    // pc=0: r3 = [r1 + 0]
        enc(0x15, 2, 0, 4, 0),    // pc=1: if r2 == 0 goto pc=6 (short_exit)
        enc(0x79, 4, 1, 8, 0),    // pc=2: r4 = [r1 + 8] (speculative span = 16!)
        enc(0x0f, 3, 4, 0, 0),    // pc=3: r3 += r4
        enc(0xbf, 0, 3, 0, 0),    // pc=4: r0 = r3
        enc(0x95, 0, 0, 0, 0),    // pc=5: exit
        enc(0x07, 3, 0, 0, 100),  // pc=6 (short_exit): r3 += 100
        enc(0xbf, 0, 3, 0, 0),    // pc=7: r0 = r3
        enc(0x95, 0, 0, 0, 0),    // pc=8: exit
    ];
    let text = encode_insns(&insns);

    // 1. Short 8-byte account with r2 == 0 -> speculative 16B RCE misses -> executes `rce_dup` twice!
    let short_buf = 55u64.to_le_bytes();
    let mut r = [0u64; 10];
    r[1] = ACCT_VA;
    r[2] = 0;
    let (eg, lz) = run_both_twice(&text, Version::V0, r, 10_000, &short_buf);
    assert_eq!(eg, (SbpfExitCode::Ok, 155, 5));
    assert_eq!(lz, eg);

    // 2. Full 16-byte account with r2 == 1 -> hot RCE fast path hits!
    let mut full_buf = vec![0u8; 16];
    full_buf[0..8].copy_from_slice(&11u64.to_le_bytes());
    full_buf[8..16].copy_from_slice(&22u64.to_le_bytes());
    r[2] = 1;
    let (eg, lz) = run_both_twice(&text, Version::V0, r, 10_000, &full_buf);
    assert_eq!(eg, (SbpfExitCode::Ok, 33, 6));
    assert_eq!(lz, eg);
}

#[test]
fn test_r42c_commuted_step3b_clz64_and_qword_cmp_rel8() {
    // 1. Commuted Step-3B `clz64` (`dst == x` in-place: `mov tmp, x; rsh tmp, 2; and x, m2; and tmp, m2; add x, tmp`)
    let mut insns = Vec::new();
    // Bit-smear r1 in-place using r2 as scratch
    for sh in [1i32, 2, 4, 8, 16, 32] {
        insns.push(enc(0xbf, 2, 1, 0, 0));
        insns.push(enc(0x77, 2, 0, 0, sh));
        insns.push(enc(0x4f, 1, 2, 0, 0));
    }
    insns.push(enc(0xa7, 1, 0, 0, -1));
    push_lddw(&mut insns, 3, 0x5555_5555_5555_5555);
    insns.push(enc(0xbf, 2, 1, 0, 0));
    insns.push(enc(0x77, 2, 0, 0, 1));
    insns.push(enc(0x5f, 2, 3, 0, 0));
    insns.push(enc(0x1f, 1, 2, 0, 0));
    // Commuted Step 3B: `mov r2, r1; rsh r2, 2; and r1, r4; and r2, r4; add r1, r2`!
    push_lddw(&mut insns, 4, 0x3333_3333_3333_3333);
    insns.push(enc(0xbf, 2, 1, 0, 0));
    insns.push(enc(0x77, 2, 0, 0, 2));
    insns.push(enc(0x5f, 1, 4, 0, 0));
    insns.push(enc(0x5f, 2, 4, 0, 0));
    insns.push(enc(0x0f, 1, 2, 0, 0));
    // Step 3C + 3D
    insns.push(enc(0xbf, 2, 1, 0, 0));
    insns.push(enc(0x77, 2, 0, 0, 4));
    insns.push(enc(0x0f, 1, 2, 0, 0));
    push_lddw(&mut insns, 5, 0x0f0f_0f0f_0f0f_0f0f);
    insns.push(enc(0x5f, 1, 5, 0, 0));
    push_lddw(&mut insns, 6, 0x0101_0101_0101_0101);
    insns.push(enc(0x2f, 1, 6, 0, 0));
    insns.push(enc(0x77, 1, 0, 0, 56));
    // Overwrite dead scratch r2 before exit
    insns.push(enc(0xb7, 2, 0, 0, 0));
    insns.push(enc(0xbf, 0, 1, 0, 0));
    insns.push(enc(0x95, 0, 0, 0, 0));
    let text = encode_insns(&insns);

    for &x in &[0u64, 1, 2, 7, 1 << 31, 1 << 63, u64::MAX, 0x0000_0001_2345_6789] {
        let mut r = [0u64; 10];
        r[1] = x;
        let (eg, lz) = run_both_twice(&text, Version::V0, r, 10_000, &[]);
        assert_eq!(eg.0, SbpfExitCode::Ok);
        assert_eq!(eg.1, x.leading_zeros() as u64, "clz64 mismatch for x={x:#x}");
        assert_eq!(lz, eg);
    }

    // 2. Qword-cmp loop exercising Pass 42C's 2-byte `fast_jcc_rel8` mismatch branch!
    // Compare two 32-byte slices at `[r1+0..32]` vs `[r1+32..64]` (`r2 = r1 + 32`, `r3 = 0`, `r4 = 4`)
    let cmp_insns = [
        enc(0x79, 5, 1, 0, 0),    // pc=0 (loop): r5 = [r1]
        enc(0x79, 6, 2, 0, 0),    // pc=1: r6 = [r2]
        enc(0x5d, 5, 6, 5, 0),    // pc=2: jne r5, r6 -> pc=8 (mismatch)
        enc(0x07, 1, 0, 0, 8),    // pc=3: r1 += 8
        enc(0x07, 2, 0, 0, 8),    // pc=4: r2 += 8
        enc(0x07, 3, 0, 0, 1),    // pc=5: r3 += 1
        enc(0xad, 3, 4, -7, 0),   // pc=6: jlt r3, r4 -> pc=0
        enc(0xb7, 0, 0, 0, 1),    // pc=7 (match): r0 = 1
        enc(0x95, 0, 0, 0, 0),    // pc=8: exit (if jumped from pc=2, r0 == 0!)
    ];
    let cmp_text = encode_insns(&cmp_insns);
    let mut eq_buf = vec![0xABu8; 64];
    let mut r = [0u64; 10];
    r[1] = ACCT_VA;
    r[2] = ACCT_VA + 32;
    r[3] = 0;
    r[4] = 4;
    let (eg, lz) = run_both_twice(&cmp_text, Version::V0, r, 10_000, &eq_buf);
    assert_eq!(eg, (SbpfExitCode::Ok, 1, 4 * 7 + 2));
    assert_eq!(lz, eg);

    // Mismatch at qword #2 (offset 16): 2 full iters + 3 insns + exit = 18 CU, r0 = 0
    eq_buf[32 + 16] = 0xCD;
    let (eg, lz) = run_both_twice(&cmp_text, Version::V0, r, 10_000, &eq_buf);
    assert_eq!(eg, (SbpfExitCode::Ok, 0, 2 * 7 + 3 + 1));
    assert_eq!(lz, eg);
}
