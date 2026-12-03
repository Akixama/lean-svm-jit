//! Round 41 verification tests (Passes 41A, 41B, 41C):
//! - Pass 41A: Dead-temp 64-bit in-memory RMW fusion (`AddMemImm64`, `SubMemImm64`, `AddMemRR64`,
//!   `SubMemRR64`) inside Write-RCE windows AND static `r10`-relative stack, plus `reg_is_dead_in_sb`
//!   1-hop `ja` & callee-saved `r6..r9` deadness on `exit` (and live `r1..r5` preservation!).
//! - Pass 41B: Reg-reg `jlt64 rD, rS; sub64 rD, rS`, swapped `jgt64 rS, rD; sub64 rD, rS`, and
//!   gap-1/2 pure-ALU/LEA hoisting (`jlt64 r8, 16; mov r2, r3; add r2, r6; add64 r8, -16`), verifying
//!   exact taken undo + exact CU refund AND exact fallthrough!
//! - Pass 41C: Lazy-on-demand `lddw_second_bitmap` 1-byte `text[(pc-1)*8] != 0x18` fast path AND
//!   exact `0x18 0x18` chain `callx` trapping!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};
use lean_svm_jit::x64::{Insn as X64Insn, Reg, decode_insn, encode_insn};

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

fn run_both(
    text: &[u8],
    version: Version,
    regs_init: [u64; 10],
    cu_budget: i64,
    backing: &[u8],
) -> ((SbpfExitCode, u64, i64, Vec<u8>), (SbpfExitCode, u64, i64, Vec<u8>)) {
    let cfg = SbpfCompileConfig {
        version,
        ..Default::default()
    };
    let lookup_sys = |_h: u32| -> bool { false };
    let lookup_int = |_h: u32| -> Option<usize> { None };

    let run_one = |lazy: bool| -> (SbpfExitCode, u64, i64, Vec<u8>) {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            text,
            0,
            lazy,
            &lookup_sys,
            &lookup_int,
        )
        .expect("compile");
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
        (code, ctx.regs[0], cu_used, h.backing)
    };

    (run_one(false), run_one(true))
}

#[test]
fn test_r41a_in_memory_rmw_fusion_rce_and_stack_and_addmemrr64_codec() {
    // 1. Verify `AddMemRR64` encode/decode roundtrip across base/src regs and displacements.
    for &(b, s, disp) in &[
        (Reg::Rax, Reg::Rdi, 0i32),
        (Reg::Rcx, Reg::R14, -16i32),
        (Reg::Rdx, Reg::R10, 128i32),
    ] {
        let mut buf = Vec::new();
        encode_insn(X64Insn::AddMemRR64(b, disp, s), &mut buf);
        assert_eq!(decode_insn(&buf), Some((X64Insn::AddMemRR64(b, disp, s), buf.len())));
    }

    // 2. End-to-end execution of ALL 4 RMW forms (AddImm, SubImm, AddReg, SubReg) inside BOTH
    //    Write-RCE (`r1` = ACCT_VA) and static stack (`r10 - 16`), with dead temps overwritten
    //    directly AND callee-saved `r6` dead across 1-hop `ja -> exit`!
    let insns = [
        // Static stack slot [r10 - 16] = 100
        enc(0x7a, 10, 0, -16, 100),
        // RMW AddImm on static stack: [r10 - 16] += 25 (r4 dead immediately after!)
        enc(0x79, 4, 10, -16, 0),
        enc(0x07, 4, 0, 0, 25),
        enc(0x7b, 10, 4, -16, 0),
        enc(0xb7, 4, 0, 0, 7), // overwrites r4
        // RMW AddReg on static stack: [r10 - 16] += r4 (7) -> 132 (r5 dead immediately after!)
        enc(0x79, 5, 10, -16, 0),
        enc(0x0f, 5, 4, 0, 0),
        enc(0x7b, 10, 5, -16, 0),
        enc(0xb7, 5, 0, 0, 10), // overwrites r5
        // Write-RCE window on r1 (`[r1+0]` and `[r1+8]`):
        // [r1 + 0] -= 3 (SubImm, r2 dead!)
        enc(0x79, 2, 1, 0, 0),
        enc(0x17, 2, 0, 0, 3),
        enc(0x7b, 1, 2, 0, 0),
        enc(0xb7, 2, 0, 0, 0),
        // [r1 + 8] -= r5 (SubReg, r3 dead!)
        enc(0x79, 3, 1, 8, 0),
        enc(0x1f, 3, 5, 0, 0),
        enc(0x7b, 1, 3, 8, 0),
        enc(0xb7, 3, 0, 0, 0),
        // Load [r10-16] + [r1+0] + [r1+8] into r0
        enc(0x79, 0, 10, -16, 0),
        enc(0x79, 2, 1, 0, 0),
        enc(0x0f, 0, 2, 0, 0),
        enc(0x79, 3, 1, 8, 0),
        enc(0x0f, 0, 3, 0, 0),
        // Final RMW on [r1 + 16] += -1 using callee-saved r6 dead via 1-hop `ja -> exit`!
        enc(0x79, 6, 1, 16, 0),
        enc(0x07, 6, 0, 0, -1),
        enc(0x7b, 1, 6, 16, 0),
        enc(0x05, 0, 0, 1, 0), // ja +1 -> pc=27 (exit)
        enc(0xb7, 0, 0, 0, 999), // skipped
        enc(0x95, 0, 0, 0, 0),   // pc=27: exit
    ];
    let text = encode_insns(&insns);
    let mut backing = vec![0u8; 24];
    backing[0..8].copy_from_slice(&50u64.to_le_bytes());
    backing[8..16].copy_from_slice(&80u64.to_le_bytes());
    backing[16..24].copy_from_slice(&42u64.to_le_bytes());

    let mut regs = [0u64; 10];
    regs[1] = ACCT_VA;
    let (eg, lz) = run_both(&text, Version::V0, regs, 10_000, &backing);
    // Expected: [r10-16]=132, [r1+0]=47, [r1+8]=70 -> r0 = 249; [r1+16]=41; CU = 27 (skipped pc=26)
    assert_eq!(eg.0, SbpfExitCode::Ok);
    assert_eq!(eg.1, 132 + 47 + 70);
    assert_eq!(eg.2, 27);
    assert_eq!(u64::from_le_bytes(eg.3[0..8].try_into().unwrap()), 47);
    assert_eq!(u64::from_le_bytes(eg.3[8..16].try_into().unwrap()), 70);
    assert_eq!(u64::from_le_bytes(eg.3[16..24].try_into().unwrap()), 41);
    assert_eq!(lz, eg);
}

#[test]
fn test_r41b_jlt_jgt_reg_sub_and_gap2_lea_hoist_exact() {
    // Tests ALL THREE Pass 41B forms in ONE superblock:
    //  1) Gap-2 LEA hoist (Jupiter v6 #1 pattern): `jlt r8, 16, fail; mov r2, r3; add r2, r6; add r8, -16`
    //  2) Reg-reg `jlt64`: `jlt r8, r4, fail; sub r8, r4`
    //  3) Swapped reg-reg `jgt64`: `jgt r5, r8, fail; sub r8, r5` (r5 > r8 <-> r8 < r5!)
    let insns = [
        // pc=0:  jlt r8, 16 -> pc=12 (fail)  [off = 12 - 1 = +11]
        enc(0xa5, 8, 0, 11, 16),
        // pc=1:  mov r2, r3
        enc(0xbf, 2, 3, 0, 0),
        // pc=2:  add r2, r6  (gap-2 LEA: r2 = r3 + r6!)
        enc(0x0f, 2, 6, 0, 0),
        // pc=3:  add r8, -16
        enc(0x07, 8, 0, 0, -16),
        // pc=4:  jlt r8, r4 -> pc=12 (fail)  [off = 12 - 5 = +7]
        enc(0xad, 8, 4, 7, 0),
        // pc=5:  sub r8, r4
        enc(0x1f, 8, 4, 0, 0),
        // pc=6:  jgt r5, r8 -> pc=12 (fail)  [off = 12 - 7 = +5]
        enc(0x2d, 5, 8, 5, 0),
        // pc=7:  sub r8, r5
        enc(0x1f, 8, 5, 0, 0),
        // pc=8:  r0 = r2 + r8 (fallthrough!)
        enc(0xbf, 0, 2, 0, 0),
        enc(0x0f, 0, 8, 0, 0),
        enc(0x95, 0, 0, 0, 0), // pc=10: exit (CU = 11)
        enc(0x95, 0, 0, 0, 0), // pc=11: pad
        // pc=12 (fail): return r8 + (r2 << 32) to prove r8 was restored AND gap-2 did NOT clobber r2 on pc=0 fail!
        enc(0x67, 2, 0, 0, 32),
        enc(0x4f, 8, 2, 0, 0),
        enc(0xbf, 0, 8, 0, 0),
        enc(0x95, 0, 0, 0, 0), // pc=15: exit
    ];
    let text = encode_insns(&insns);

    // r2_init = 7, r3 = 10, r6 = 20 (so gap-2 sets r2 = 30), r4 = 10, r5 = 5
    let mk_regs = |r8: u64| {
        let mut r = [0u64; 10];
        r[2] = 7;
        r[3] = 10;
        r[4] = 10;
        r[5] = 5;
        r[6] = 20;
        r[8] = r8;
        r
    };
    let cases: &[(u64, u64, i64)] = &[
        // Fail at pc=0 (r8=15 < 16): r8 restored to 15, r2 STILL 7 (gap-2 did NOT run!), CU = 1 + 4 = 5
        (15, (7u64 << 32) | 15, 5),
        // Pass pc=0..3 (r8=9, r2=30), fail at pc=4 (9 < 10): r8 restored to 9, r2=30, CU = 5 + 4 = 9
        (25, (30u64 << 32) | 9, 9),
        // Pass pc=0..5 (r8=4, r2=30), fail at pc=6 (5 > 4): r8 restored to 4, r2=30, CU = 7 + 4 = 11
        (30, (30u64 << 32) | 4, 11),
        // Pass all (r8=31 -> 15 -> 5 -> 0): r0 = 30 + 0 = 30, CU = 11
        (31, 30, 11),
        // Pass all (r8=100 -> 84 -> 74 -> 69): r0 = 30 + 69 = 99, CU = 11
        (100, 99, 11),
    ];
    for &(r8_init, expected_r0, expected_cu) in cases {
        let (eg, lz) = run_both(&text, Version::V0, mk_regs(r8_init), 10_000, &[]);
        assert_eq!(
            (eg.0, eg.1, eg.2),
            (SbpfExitCode::Ok, expected_r0, expected_cu),
            "Eager mismatch for r8_init={r8_init}"
        );
        assert_eq!(
            (lz.0, lz.1, lz.2),
            (SbpfExitCode::Ok, expected_r0, expected_cu),
            "Lazy mismatch for r8_init={r8_init}"
        );
    }
}

#[test]
fn test_r41c_lazy_lddw_second_slot_fast_path_and_chained_0x18() {
    // Tests Pass 41C lazy-on-demand `lddw_second_bitmap` across:
    //  - Valid `callx` target immediately after non-0x18 slot (1-byte fast path -> false -> succeeds!)
    //  - Invalid `callx` into LDDW 2nd slot (`pc=5`) whose predecessor is `0x18` -> traps!
    //  - Valid `callx` into `pc=6` right AFTER an LDDW whose 2nd slot happens to have byte0 == 0x18
    //    (chained `0x18 0x18`: `pc=5` has byte0==0x18 as data, so `pc=6` IS a valid instruction!)
    let text_vaddr = 0x1_0000_0000u64;
    let insns = [
        // pc=0: callx r1
        enc(0x8d, 0, 0, 0, 1),
        // pc=1: exit
        enc(0x95, 0, 0, 0, 0),
        // pc=2: valid target (prev slot is 0x95 != 0x18 -> 1-byte fast path!)
        enc(0xb7, 0, 0, 0, 77),
        // pc=3: exit
        enc(0x95, 0, 0, 0, 0),
        // pc=4..5: LDDW whose 2nd slot's raw byte 0 is 0x18!
        enc(0x18, 2, 0, 0, 0x1234),
        [0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        // pc=6: valid target whose prev slot (pc=5) has raw byte0 == 0x18 (triggers lazy bitmap!)
        enc(0xb7, 0, 0, 0, 88),
        // pc=7: exit
        enc(0x95, 0, 0, 0, 0),
    ];
    let text = encode_insns(&insns);

    // 1. callx pc=2 (fast path: prev opc = 0x95 != 0x18) -> Ok, r0 = 77
    let mut r = [0u64; 10];
    r[1] = text_vaddr + 2 * 8;
    let (eg, lz) = run_both(&text, Version::V0, r, 10_000, &[]);
    assert_eq!((eg.0, eg.1), (SbpfExitCode::Ok, 77));
    assert_eq!((lz.0, lz.1), (SbpfExitCode::Ok, 77));

    // 2. callx pc=5 (true LDDW 2nd slot -> traps CallOutsideTextSegment!)
    r[1] = text_vaddr + 5 * 8;
    let (eg, lz) = run_both(&text, Version::V0, r, 10_000, &[]);
    assert_eq!(eg.0, SbpfExitCode::CallOutsideTextSegment);
    assert_eq!(lz.0, SbpfExitCode::CallOutsideTextSegment);

    // 3. callx pc=6 (preceded by LDDW2 data slot with byte0==0x18 -> valid target -> Ok, r0 = 88!)
    r[1] = text_vaddr + 6 * 8;
    let (eg, lz) = run_both(&text, Version::V0, r, 10_000, &[]);
    assert_eq!((eg.0, eg.1), (SbpfExitCode::Ok, 88));
    assert_eq!((lz.0, lz.1), (SbpfExitCode::Ok, 88));
}
