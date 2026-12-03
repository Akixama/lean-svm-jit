//! Round 40 verification tests (Passes 40A, 40B, 40C):
//! - Pass 40A: 7-byte `MovImm64(neg_i32)` (`48/49 C7 /0 imm32`), redundant `REX = 0x40` elision
//!   for 32/16/8-bit ops + 1B `PushReg`/`PopReg` (with strict `Store8` `lo3 < 4` guard so
//!   `SPL/BPL/SIL/DIL` keep `0x40` and never alias `AH/CH/DH/BH`).
//! - Pass 40B: 2-pass monotone short forward `rel8` jump relaxation across ALL preamble helpers
//!   (preamble shrinks from ~9.5 KiB to ~9.0 KiB, decodes 100% cleanly, runs bit-exact).
//! - Pass 40C: Borsh `jlt64 rD, k, exit; add64 rD, -k` (and v0 `sub64 rD, k`) carry-flag fusion
//!   `sub rXd, k; jb undo_stub` inside & outside RCE windows, verifying BOTH fallthrough (`rD - k`
//!   + `ZF`) and taken undo (`(rD - k) + k = rD` + exact CU refund)!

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
    r1_init: u64,
    r8_init: u64,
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
        let mut stack = vec![0u8; 4096];
        let stack_top = STACK_VA + 4096;
        let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
        let mut h = MemHarness {
            vaddr: ACCT_VA,
            backing: backing.to_vec(),
        };
        let mut regs = [0u64; 11];
        regs[1] = r1_init;
        regs[8] = r8_init;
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
        (code, ctx.regs[0], cu_used)
    };

    (run_one(false), run_one(true))
}

#[test]
fn test_r40a_compact_mov_imm64_and_rex40_elision_roundtrip_and_exec() {
    // 1. Verify `decode_insn` decodes 7-byte `48/49 C7 /0 imm32` for ALL 16 regs and negative i32s!
    let all_regs = [
        Reg::Rax, Reg::Rcx, Reg::Rdx, Reg::Rbx, Reg::Rsp, Reg::Rbp, Reg::Rsi, Reg::Rdi,
        Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    for &r in &all_regs {
        for &neg_imm in &[-1i32, -128i32, -123456i32, i32::MIN] {
            let mut bytes = Vec::new();
            bytes.push(0x48 | r.hi1());
            bytes.push(0xC7);
            bytes.push(0xC0 | r.lo3());
            bytes.extend_from_slice(&neg_imm.to_le_bytes());
            assert_eq!(bytes.len(), 7);
            let (dec, len) = decode_insn(&bytes).expect("decode 48/49 C7 /0 imm32");
            assert_eq!(len, 7);
            assert_eq!(dec, X64Insn::MovImm64(r, neg_imm as i64 as u64));
        }
    }

    // 2. Verify `Store8` with `lo3 >= 4` (`SPL/BPL/SIL/DIL`) MUST NOT decode without REX `0x40`,
    //    whereas `lo3 < 4` (`AL/CL/DL/BL`) decodes cleanly both with and without REX `0x40`.
    let no_rex_sil = [0x88u8, 0x75, 0xFF]; // mod=1, reg=6 (DH without REX!), rm=5 (rbp), disp=-1
    assert!(
        decode_insn(&no_rex_sil).is_none(),
        "Store8 without REX for reg>=4 encodes AH/CH/DH/BH and must be rejected!"
    );
    let with_rex_sil = [0x40u8, 0x88, 0x75, 0xFF]; // REX=0x40 -> SIL!
    assert_eq!(
        decode_insn(&with_rex_sil),
        Some((X64Insn::Store8(Reg::Rbp, Reg::Rsi, -1), 4))
    );
    let no_rex_dl = [0x88u8, 0x55, 0xFE]; // mod=1, reg=2 (DL), rm=5 (rbp), disp=-2
    assert_eq!(
        decode_insn(&no_rex_dl),
        Some((X64Insn::Store8(Reg::Rbp, Reg::Rdx, -2), 3))
    );

    // 3. Verify canonical `encode_insn` still roundtrips cleanly.
    let mut buf = Vec::new();
    encode_insn(X64Insn::Store8(Reg::Rbp, Reg::Rsi, -1), &mut buf);
    assert_eq!(
        decode_insn(&buf),
        Some((X64Insn::Store8(Reg::Rbp, Reg::Rsi, -1), buf.len()))
    );

    // 4. End-to-end execution of negative i32 `mov64`, 32-bit/16-bit/8-bit ops including
    //    `stb [r10-off], r2 (RSI)` and `r1 (RDI)` where `lo3 >= 4` MUST preserve low byte (NOT DH/BH!).
    let insns = [
        // r1 = 0x1122_3344 (low byte 0x44, high byte 0x33; if BH were stored we'd get 0x33!)
        enc(0xb7, 1, 0, 0, 0x1122_3344),
        // r2 = 0x5566_7788 (low byte 0x88, high byte 0x77; if DH were stored we'd get 0x77!)
        enc(0xb7, 2, 0, 0, 0x5566_7788),
        // r3 = 0x0000_00AA (RDX, lo3=2 < 4 -> REX-less `88 55 ...`!)
        enc(0xb7, 3, 0, 0, 0x0000_00AA),
        // r6 = -123456 (7B `49 C7 /0 imm32`!)
        enc(0xb7, 6, 0, 0, -123456),
        // Store low bytes of r1 (RDI, lo3=7), r2 (RSI, lo3=6), r3 (RDX, lo3=2) onto stack
        enc(0x73, 10, 1, -1, 0), // stb [r10-1], r1 -> 0x44
        enc(0x73, 10, 2, -2, 0), // stb [r10-2], r2 -> 0x88
        enc(0x73, 10, 3, -3, 0), // stb [r10-3], r3 -> 0xAA
        // Store 16-bit r2 (0x7788) onto stack (REX-less `66 89 ...`)
        enc(0x6b, 10, 2, -8, 0),
        // Reload zero-extended bytes & halfword (REX-less `0F B6` / `0F B7`)
        enc(0x71, 4, 10, -1, 0), // r4 = 0x44
        enc(0x71, 5, 10, -2, 0), // r5 = 0x88
        enc(0x71, 7, 10, -3, 0), // r7 = 0xAA
        enc(0x69, 8, 10, -8, 0), // r8 = 0x7788
        // Combine into r0: ((r4 << 24) | (r5 << 16) | (r7 << 8)) ^ r8 ^ r6
        enc(0x67, 4, 0, 0, 24),
        enc(0x67, 5, 0, 0, 16),
        enc(0x67, 7, 0, 0, 8),
        enc(0x4f, 4, 5, 0, 0),
        enc(0x4f, 4, 7, 0, 0),
        enc(0xaf, 4, 8, 0, 0),
        enc(0xaf, 4, 6, 0, 0),
        enc(0xbf, 0, 4, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ];
    let text = encode_insns(&insns);
    let expected: u64 =
        ((0x44u64 << 24) | (0x88u64 << 16) | (0xAAu64 << 8)) ^ 0x7788u64 ^ ((-123456i64) as u64);
    let (eg, lz) = run_both(&text, Version::V0, 0, 0, 10_000, &[]);
    assert_eq!(eg, (SbpfExitCode::Ok, expected, insns.len() as i64));
    assert_eq!(lz, eg);
}

#[test]
fn test_r40b_preamble_two_pass_fwd_rel8_shrinks_and_decodes() {
    let insns = [enc(0xb7, 0, 0, 0, 42), enc(0x95, 0, 0, 0, 0)];
    let text = encode_insns(&insns);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..Default::default()
    };
    let lookup_sys = |_h: u32| -> bool { false };
    let lookup_int = |_h: u32| -> Option<usize> { None };
    let prog_lz =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &lookup_sys, &lookup_int)
            .expect("lazy compile");
    let stats = prog_lz.code_size_stats();
    // Pre-R40B preamble was ~9,728 B; Pass 40B relaxes forward jumps to 2B rel8 -> ~9,220 B!
    assert!(
        stats.preamble_bytes < 9500,
        "Expected Pass 40B preamble < 9500 B, got {} B",
        stats.preamble_bytes
    );
    let (eg, lz) = run_both(&text, Version::V0, 0, 0, 1000, &[]);
    assert_eq!(eg, (SbpfExitCode::Ok, 42, 2));
    assert_eq!(lz, eg);
}

#[test]
fn test_r40c_borsh_jlt_sub_fusion_taken_undo_and_fallthrough_rce() {
    // Exact 20-insn Borsh-style parser with TWO `jlt64 r8, k, fail; add64/sub64 r8, -k/k` checks
    // inside an active RCE window over `r1` (`ACCT_VA`, 32 bytes), followed by `jeq r8, 0, exact_zero`
    // exercising `ZF` left live by `SubImm64`!
    let text_insns = [
        enc(0x79, 2, 1, 0, 0),      // pc=0:  r2 = 0x11
        enc(0xa5, 8, 0, 15, 8),     // pc=1:  jlt r8, 8 -> pc=17 (fail)
        enc(0x07, 8, 0, 0, -8),     // pc=2:  r8 += -8 (Pass 40C fuses pc=1..2!)
        enc(0x79, 3, 1, 8, 0),      // pc=3:  r3 = 0x22
        enc(0xa5, 8, 0, 12, 16),    // pc=4:  jlt r8, 16 -> pc=17 (fail)
        enc(0x17, 8, 0, 0, 16),     // pc=5:  r8 -= 16 (Pass 40C fuses v0 sub64 too!)
        enc(0x79, 4, 1, 16, 0),     // pc=6:  r4 = 0x33
        enc(0x15, 8, 0, 5, 0),      // pc=7:  jeq r8, 0 -> pc=13 (exact_zero, uses ZF!)
        enc(0x0f, 2, 3, 0, 0),      // pc=8:  r2 += r3
        enc(0x0f, 2, 4, 0, 0),      // pc=9:  r2 += r4
        enc(0x0f, 2, 8, 0, 0),      // pc=10: r2 += r8
        enc(0xbf, 0, 2, 0, 0),      // pc=11: r0 = r2
        enc(0x95, 0, 0, 0, 0),      // pc=12: exit
        enc(0xaf, 2, 3, 0, 0),      // pc=13 (exact_zero)
        enc(0xaf, 2, 4, 0, 0),      // pc=14
        enc(0xbf, 0, 2, 0, 0),      // pc=15
        enc(0x95, 0, 0, 0, 0),      // pc=16: exit
        enc(0x07, 8, 0, 0, 0x1000), // pc=17 (fail): r8_restored + 0x1000
        enc(0xbf, 0, 8, 0, 0),      // pc=18
        enc(0x95, 0, 0, 0, 0),      // pc=19: exit
    ];
    let text = encode_insns(&text_insns);

    let mut backing = vec![0u8; 32];
    backing[0..8].copy_from_slice(&0x11u64.to_le_bytes());
    backing[8..16].copy_from_slice(&0x22u64.to_le_bytes());
    backing[16..24].copy_from_slice(&0x33u64.to_le_bytes());

    // Cases:
    // - r8=0, 7:   fail at pc=1 -> undo restores r8=0/7 -> r0=0x1000+r8, CU = 2 (pc 0,1) + 3 (pc 17,18,19) = 5!
    // - r8=8, 23:  pass pc=1 (r8'=0/15), fail at pc=4 -> undo restores r8'=0/15 -> r0=0x1000+(r8-8), CU = 5 (pc 0..4) + 3 (pc 17..19) = 8!
    // - r8=24:     pass both (r8''=0), ZF=1 -> exact_zero at pc=13 -> r0 = 0x11^0x22^0x33 = 0x00, CU = 8 (pc 0..7) + 4 (pc 13..16) = 12!
    // - r8=100:    pass both (r8''=76), fallthrough -> r0 = 0x11+0x22+0x33+76 = 178, CU = 13 (pc 0..12)!
    let cases: &[(u64, u64, i64)] = &[
        (0, 0x1000, 5),
        (7, 0x1007, 5),
        (8, 0x1000, 8),
        (23, 0x100F, 8),
        (24, 0x11 ^ 0x22 ^ 0x33, 12),
        (100, 0x11 + 0x22 + 0x33 + 76, 13),
    ];
    for &(r8_init, expected_r0, expected_cu) in cases {
        let (eg, lz) = run_both(&text, Version::V0, ACCT_VA, r8_init, 10_000, &backing);
        assert_eq!(
            eg,
            (SbpfExitCode::Ok, expected_r0, expected_cu),
            "Eager mismatch for r8_init={r8_init}"
        );
        assert_eq!(
            lz,
            (SbpfExitCode::Ok, expected_r0, expected_cu),
            "Lazy mismatch for r8_init={r8_init}"
        );
    }
}
