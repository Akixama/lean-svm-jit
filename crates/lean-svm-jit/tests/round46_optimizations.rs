//! Round 46 regression & correctness tests:
//!   - Pass 46A: Single-pass monotone in-place forward `rel8` compaction (`compact_hot_fwd_rel8`)
//!     in both Eager and Lazy modes across nested forward/backward/diamond/loop branches.
//!   - Pass 46B: Zero-heap-alloc section header scan + fused `.text` copy & v0..v2 `0x85` tagging
//!     in `parse_elf_shared_text` matching `parse_elf` bit-for-bit.
//!   - Pass 46C: Universal `test r, r` lowering for ALL 10 non-`set` `jcc imm == 0` conditions
//!     (`jeq/jne/jgt/jge/jlt/jle/jsgt/jsge/jslt/jsle`, 64-bit & 32-bit) + power-of-two `mul`/`div`
//!     using compact `0xD1` shift-by-1 and 32-bit low-reg REX elision.

use lean_svm_jit::builtins::SPL_TOKEN_2022_PROGRAM_ELF;
use lean_svm_jit::sbpf::{parse_elf, parse_elf_shared_text, Version};
use lean_svm_jit::sbpf_jit::{
    SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
};

fn emit_insn(buf: &mut Vec<u8>, opc: u8, dst: u8, src: u8, off: i16, imm: i32) {
    buf.push(opc);
    buf.push((src << 4) | (dst & 0x0F));
    buf.extend_from_slice(&off.to_le_bytes());
    buf.extend_from_slice(&imm.to_le_bytes());
}

unsafe extern "C" fn dummy_trampoline(_ctx: u64) -> u32 {
    0
}

fn run_prog(cfg: SbpfCompileConfig, text: &[u8], r1_in: u64) -> (u64, u64) {
    let mut results = [0u64; 2];
    for (idx, lazy) in [false, true].into_iter().enumerate() {
        let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
            cfg,
            text,
            0,
            lazy,
            &|_| false,
        )
        .expect("compile_borrowed_tagged_calls");
        let mut stack = vec![0u8; 64 * 4096];
        let stack_vaddr = 0x2_0000_0000u64;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 50_000;
        ctx.regs[1] = r1_in;
        ctx.regs[10] = stack_vaddr + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(stack_vaddr);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, text, &|_| false, &|_| None, dummy_trampoline)
        }
        .expect("run");
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}, r1_in={r1_in}");
        results[idx] = ctx.regs[0];
    }
    assert_eq!(results[0], results[1], "Eager vs Lazy mismatch for r1_in={r1_in}");
    (results[0], results[1])
}

#[test]
fn test_r46a_hot_fwd_rel8_compaction_eager_and_lazy() {
    // Chain of 6 short forward conditional + unconditional branches inside a backward loop,
    // exercising simultaneous forward `JccRel32 -> rel8`, `JmpRel32 -> rel8`, and backward loop `rel8`!
    let mut text = Vec::new();
    emit_insn(&mut text, 0xb7, 0, 0, 0, 0); // pc 0: r0 = 0
    emit_insn(&mut text, 0xb7, 2, 0, 0, 0); // pc 1: i = 0
    // loop header (pc 2):
    emit_insn(&mut text, 0x3d, 2, 1, 13, 0); // pc 2: if i >= r1 goto exit (pc 16)
    emit_insn(&mut text, 0xbf, 3, 2, 0, 0); // pc 3: r3 = i
    emit_insn(&mut text, 0x57, 3, 0, 0, 1); // pc 4: r3 &= 1
    emit_insn(&mut text, 0x15, 3, 0, 2, 0); // pc 5: if r3 == 0 goto even (pc 8)
    emit_insn(&mut text, 0x07, 0, 0, 0, 3); // pc 6: r0 += 3
    emit_insn(&mut text, 0x05, 0, 0, 1, 0); // pc 7: ja next (pc 9)
    // even (pc 8):
    emit_insn(&mut text, 0x07, 0, 0, 0, 7); // pc 8: r0 += 7
    // next (pc 9):
    emit_insn(&mut text, 0xbf, 4, 2, 0, 0); // pc 9: r4 = i
    emit_insn(&mut text, 0x57, 4, 0, 0, 3); // pc 10: r4 &= 3
    emit_insn(&mut text, 0x55, 4, 0, 1, 0); // pc 11: if r4 != 0 goto skip (pc 13)
    emit_insn(&mut text, 0x07, 0, 0, 0, 11); // pc 12: r0 += 11
    // skip (pc 13):
    emit_insn(&mut text, 0x07, 2, 0, 0, 1); // pc 13: i += 1
    emit_insn(&mut text, 0x05, 0, 0, -13, 0); // pc 14: ja loop (pc 2)
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // pc 15: (unreachable pad)
    // exit (pc 16):
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // pc 16: exit

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    for n in [0u64, 1, 4, 15, 32] {
        let mut expected = 0u64;
        for i in 0..n {
            expected += if (i & 1) == 0 { 7 } else { 3 };
            if (i & 3) == 0 {
                expected += 11;
            }
        }
        let (res, _) = run_prog(cfg, &text, n);
        assert_eq!(res, expected, "n={n}");
    }
}

#[test]
fn test_r46b_zero_alloc_shdrs_and_fused_text_tag_parity() {
    let copied = parse_elf(SPL_TOKEN_2022_PROGRAM_ELF).expect("parse_elf");
    let shared = parse_elf_shared_text(SPL_TOKEN_2022_PROGRAM_ELF).expect("parse_elf_shared_text");
    assert_eq!(copied.version, shared.version);
    assert_eq!(copied.rodata_vaddr, shared.rodata_vaddr);
    assert_eq!(copied.text_vaddr, shared.text_vaddr);
    assert_eq!(copied.entry_pc, shared.entry_pc);
    assert_eq!(copied.rodata, shared.rodata);
    assert_eq!(copied.text.as_slice(), shared.text());
}

#[test]
fn test_r46c_test_zero_all_jcc_conds_and_pow2_shift1_exact() {
    // Exercise ALL 10 non-`set` 64-bit `jcc r1, 0` conditions (including `jgt`/`jge`/`jlt`/`jle`/`jsgt`/`jsle`
    // newly lowered via `test r, r` in Pass 46C!) plus `* 2` and `/ 2` (0xD1 shift-by-1).
    let conds: &[(u8, u64)] = &[
        (0x15, 1 << 0), // jeq  r1, 0
        (0x25, 1 << 1), // jgt  r1, 0
        (0x35, 1 << 2), // jge  r1, 0
        (0x55, 1 << 3), // jne  r1, 0
        (0x65, 1 << 4), // jsgt r1, 0
        (0x75, 1 << 5), // jsge r1, 0
        (0xa5, 1 << 6), // jlt  r1, 0
        (0xb5, 1 << 7), // jle  r1, 0
        (0xc5, 1 << 8), // jslt r1, 0
        (0xd5, 1 << 9), // jsle r1, 0
    ];
    let mut text = Vec::new();
    emit_insn(&mut text, 0xb7, 0, 0, 0, 0); // r0 = 0
    for &(opc, bit) in conds {
        // if cond(r1, 0) { r0 |= bit }
        emit_insn(&mut text, opc, 1, 0, 1, 0); // if cond(r1, 0) goto +1 (set bit)
        emit_insn(&mut text, 0x05, 0, 0, 1, 0); // else skip
        emit_insn(&mut text, 0x47, 0, 0, 0, bit as i32); // r0 |= bit
    }
    // Also exercise `* 2` (`0x27`) and `/ 2` (`0x37`) using compact `0xD1` shift-by-1!
    emit_insn(&mut text, 0x27, 0, 0, 0, 2); // r0 *= 2
    emit_insn(&mut text, 0x37, 0, 0, 0, 2); // r0 /= 2
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // exit

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let inputs: &[u64] = &[0, 1, 42, u64::MAX, 0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF];
    let zero = 0u64;
    for &x in inputs {
        let sx = x as i64;
        let mut expected = 0u64;
        if x == zero { expected |= 1 << 0; }
        if x > zero { expected |= 1 << 1; }
        if x >= zero { expected |= 1 << 2; }
        if x != zero { expected |= 1 << 3; }
        if sx > 0 { expected |= 1 << 4; }
        if sx >= 0 { expected |= 1 << 5; }
        if x < zero { expected |= 1 << 6; }
        if x <= zero { expected |= 1 << 7; }
        if sx < 0 { expected |= 1 << 8; }
        if sx <= 0 { expected |= 1 << 9; }
        let (res, _) = run_prog(cfg, &text, x);
        assert_eq!(res, expected, "x={x:#x}");
    }
}
