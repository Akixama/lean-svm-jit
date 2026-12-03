//! Round 45 regression & correctness tests:
//!   - Pass 45A: Biased `Rcx = host_r10 - 128` stack frame addressing (disp8 reach `[-256..-1]`,
//!     fused stack-address unbias, `sol_memcmp_` wrapper, RCE stack-disjoint guard, call-frame
//!     save/restore & runtime `saved_r10` unbias, plus `fast_load_rcx`/`fast_store_rcx` REX elision).
//!   - Pass 45B: Zero-duplicate-copy `parse_elf_shared_text` + direct PC-relative tagged calls
//!     (`SbpfCompiledProgram::compile_borrowed_tagged_calls`) matching `parse_elf` + `HashMap` 1:1.
//!   - Pass 45C: Constant-register reuse in `emit_stimm` and `0xb7`/`0xb4`, compact 2–3B `0xD1`
//!     shift-by-1, and 32-bit shift/imul REX elision.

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

#[test]
fn test_r45a_biased_host_r10_disp8_and_stack_frames() {
    // Exercise stack accesses across `[-256..-1]` (including `-256`, `-136`, `-128`, `-8`),
    // deeper slots (`-300`), `lea r1, [r10 - 200]`, `mov r2, r10`, and nested internal call frames!
    let mut text = Vec::new();
    // Main (pc 0):
    emit_insn(&mut text, 0xb7, 1, 0, 0, 0x1234_5678); // pc 0: mov64 r1, 0x12345678
    emit_insn(&mut text, 0x7b, 10, 1, -256, 0); // pc 1: stxdw [r10 - 256], r1 (biased -128 -> disp8!)
    emit_insn(&mut text, 0x7b, 10, 1, -128, 0); // pc 2: stxdw [r10 - 128], r1 (biased 0 -> disp0!)
    emit_insn(&mut text, 0x7a, 10, 0, -200, 42); // pc 3: stdw [r10 - 200], 42 (biased -72 -> disp8!)
    emit_insn(&mut text, 0x7a, 10, 0, -304, 7); // pc 4: stdw [r10 - 304], 7 (disp32)
    emit_insn(&mut text, 0xbf, 2, 10, 0, 0); // pc 5: mov64 r2, r10
    emit_insn(&mut text, 0x07, 2, 0, 0, -200); // pc 6: add64 r2, -200 (fused lea [rcx - 72]; sub bias)
    emit_insn(&mut text, 0x79, 3, 2, 0, 0); // pc 7: ldxdw r3, [r2 + 0] (static stack alias -> 42)
    emit_insn(&mut text, 0x79, 4, 10, -256, 0); // pc 8: ldxdw r4, [r10 - 256]
    emit_insn(&mut text, 0x79, 5, 10, -128, 0); // pc 9: ldxdw r5, [r10 - 128]
    emit_insn(&mut text, 0x0f, 3, 4, 0, 0); // pc 10: add64 r3, r4
    emit_insn(&mut text, 0x0f, 3, 5, 0, 0); // pc 11: add64 r3, r5
    emit_insn(&mut text, 0x79, 4, 10, -304, 0); // pc 12: ldxdw r4, [r10 - 304]
    emit_insn(&mut text, 0x0f, 3, 4, 0, 0); // pc 13: add64 r3, r4
    emit_insn(&mut text, 0x85, 0, 1, 0, 2); // pc 14: call callee (pc 17)
    emit_insn(&mut text, 0x0f, 0, 3, 0, 0); // pc 15: add64 r0, r3
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // pc 16: exit
    // Callee (pc 17): writes its own frame at [r10 - 160] & returns value
    emit_insn(&mut text, 0x7a, 10, 0, -160, 100); // pc 17: stdw [r10 - 160], 100
    emit_insn(&mut text, 0x79, 0, 10, -160, 0); // pc 18: ldxdw r0, [r10 - 160]
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // pc 19: exit

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let expected = 42u64 + 0x1234_5678 + 0x1234_5678 + 7 + 100;
    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
        )
        .expect("compile_borrowed_tagged_calls");

        let mut stack = vec![0u8; 64 * 4096];
        let stack_vaddr = 0x2_0000_0000u64;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 10_000;
        ctx.regs[10] = stack_vaddr + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(stack_vaddr);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, dummy_trampoline)
        }
        .expect("run");
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(ctx.regs[0], expected, "lazy={lazy}");
        assert_eq!(ctx.regs[10], stack_vaddr + 4096, "r10 unbiased lazy={lazy}");
    }
}

#[test]
fn test_r45b_parse_elf_shared_text_and_tagged_calls_parity() {
    // Compare `parse_elf` vs `parse_elf_shared_text` on the bundled SPL Token-2022 ELF!
    let elf_bytes = SPL_TOKEN_2022_PROGRAM_ELF;
    let copied = parse_elf(elf_bytes).expect("parse_elf");
    let shared = parse_elf_shared_text(elf_bytes).expect("parse_elf_shared_text");
    assert_eq!(copied.version, shared.version);
    assert_eq!(copied.rodata_vaddr, shared.rodata_vaddr);
    assert_eq!(copied.text_vaddr, shared.text_vaddr);
    assert_eq!(copied.entry_pc, shared.entry_pc);
    assert_eq!(copied.rodata, shared.rodata);
    assert_eq!(copied.text.as_slice(), shared.text());
    if !copied.version.static_syscalls() {
        assert!(shared.text_range.is_some(), "v0..v2 ELF must share .text inside rodata");
        assert!(shared.separate_text.is_empty(), "0 duplicate .text allocation");
    }

    // Verify Eager compilation via `compile_borrowed_tagged_calls` succeeds cleanly!
    let cfg = SbpfCompileConfig {
        version: shared.version,
        text_vaddr: shared.text_vaddr,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let prog = SbpfCompiledProgram::compile_borrowed_tagged_calls(
        cfg,
        shared.text(),
        shared.entry_pc,
        false,
        &|_| false,
    )
    .expect("compile_borrowed_tagged_calls on Token-2022");
    assert!(prog.machine_code_length() > 0);
}

#[test]
fn test_r45c_const_reg_reuse_and_shift1_exact() {
    // Exercise constant-register reuse in `emit_stimm` & `0xb7`/`0xb4`, plus 64-bit & 32-bit `0xD1` shift-by-1!
    let mut text = Vec::new();
    emit_insn(&mut text, 0xb7, 1, 0, 0, 0); // mov64 r1, 0
    emit_insn(&mut text, 0xb7, 2, 0, 0, 0x12345); // mov64 r2, 0x12345
    emit_insn(&mut text, 0xb7, 3, 0, 0, 0x12345); // mov64 r3, 0x12345 (reuses r2!)
    emit_insn(&mut text, 0xb4, 4, 0, 0, 0x12345); // mov32 r4, 0x12345 (reuses r2!)
    emit_insn(&mut text, 0x7a, 10, 0, -8, 0); // stdw [r10 - 8], 0 (reuses r1=0!)
    emit_insn(&mut text, 0x7a, 10, 0, -16, 0x12345); // stdw [r10 - 16], 0x12345 (reuses r2!)
    emit_insn(&mut text, 0x67, 2, 0, 0, 1); // lsh64 r2, 1 (0xD1 3B!)
    emit_insn(&mut text, 0x77, 3, 0, 0, 1); // rsh64 r3, 1 (0xD1 3B!)
    emit_insn(&mut text, 0x64, 4, 0, 0, 1); // lsh32 r4, 1 (0xD1 2-3B!)
    emit_insn(&mut text, 0x74, 4, 0, 0, 1); // rsh32 r4, 1 (0xD1 2-3B!)
    emit_insn(&mut text, 0xc7, 3, 0, 0, 1); // arsh64 r3, 1
    emit_insn(&mut text, 0xc4, 4, 0, 0, 1); // arsh32 r4, 1
    emit_insn(&mut text, 0x79, 5, 10, -8, 0); // ldxdw r5, [r10 - 8] (0)
    emit_insn(&mut text, 0x79, 6, 10, -16, 0); // ldxdw r6, [r10 - 16] (0x12345)
    emit_insn(&mut text, 0xbf, 0, 2, 0, 0); // r0 = r2
    emit_insn(&mut text, 0x0f, 0, 3, 0, 0); // r0 += r3
    emit_insn(&mut text, 0x0f, 0, 4, 0, 0); // r0 += r4
    emit_insn(&mut text, 0x0f, 0, 5, 0, 0); // r0 += r5
    emit_insn(&mut text, 0x0f, 0, 6, 0, 0); // r0 += r6
    emit_insn(&mut text, 0x95, 0, 0, 0, 0); // exit

    let expected = (0x12345u64 << 1) + (0x12345u64 >> 2) + (0x12345u64 >> 1) + 0 + 0x12345u64;
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    for lazy in [false, true] {
        let prog = SbpfCompiledProgram::compile_borrowed_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile");
        let mut stack = vec![0u8; 4096];
        let stack_vaddr = 0x2_0000_0000u64;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 10_000;
        ctx.regs[10] = stack_vaddr + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(stack_vaddr);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, dummy_trampoline)
        }
        .expect("run");
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(ctx.regs[0], expected, "lazy={lazy}");
    }
}
