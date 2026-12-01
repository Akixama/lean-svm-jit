//! ABI offset checks, x86-64 codec roundtrip, Lean↔Rust bit-for-bit x86-64 byte conformance,
//! `llvm-objdump` x86-64 disassembly validation, and Eager vs On-the-Fly JIT speed benchmarks.

use std::mem::offset_of;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use lean_svm_jit::crypto::fnv1a64;
use lean_svm_jit::jit::{
    compile_basic_block, compile_program, JitContext, CTX_CALLX_TBL_OFF, CTX_CALL_DEPTH_OFF,
    CTX_CU_OFF, CTX_EXIT_CODE_OFF, CTX_FRAMES_OFF, CTX_NEXT_PC_OFF, CTX_NUM_SLOTS_OFF,
    CTX_REGIONS_OFF, CTX_REGS_OFF, CTX_STACK_BIAS_OFF, CTX_SYSCALL_OFF, CTX_TRAMPOLINE_OFF,
};
use lean_svm_jit::sbpf::{parse_elf, verify_program, Version};
use lean_svm_jit::sbpf_jit::{
    debug_emit_direct_map_helpers, SbpfJitContext, TlbEntry, CTX_CB_KIND_OFF, CTX_COMPILE_CB_OFF,
    CTX_COMPILE_DATA_OFF, CTX_FIXED_REGIONS_OFF, CTX_FRAMES_PTR_OFF, CTX_HOST_RSP_OFF,
    CTX_SLOW_MEM_ADDR_OFF, CTX_SLOW_MEM_CALLS_OFF, CTX_SLOW_MEM_TAIL_OFF, CTX_SLOW_MEM_VAL_OFF,
    CTX_SMALL_TLB_OFF, CTX_STACK_BIAS_OFF as SBPF_CTX_STACK_BIAS_OFF, CTX_TLB_OFF,
    CTX_USER_DATA_OFF,
};
use lean_svm_jit::x64::{self, Cond, Insn, Reg};

#[test]
fn jit_context_abi_offsets_match_lean() {
    assert_eq!(offset_of!(JitContext, cu_remaining) as i32, CTX_CU_OFF);
    assert_eq!(offset_of!(JitContext, exit_code) as i32, CTX_EXIT_CODE_OFF);
    assert_eq!(offset_of!(JitContext, call_depth) as i32, CTX_CALL_DEPTH_OFF);
    assert_eq!(offset_of!(JitContext, next_pc) as i32, CTX_NEXT_PC_OFF);
    assert_eq!(offset_of!(JitContext, syscall_hash) as i32, CTX_SYSCALL_OFF);
    assert_eq!(offset_of!(JitContext, trampoline_ptr) as i32, CTX_TRAMPOLINE_OFF);
    assert_eq!(offset_of!(JitContext, callx_table) as i32, CTX_CALLX_TBL_OFF);
    assert_eq!(offset_of!(JitContext, num_slots) as i32, CTX_NUM_SLOTS_OFF);
    assert_eq!(offset_of!(JitContext, regs) as i32, CTX_REGS_OFF);
    assert_eq!(offset_of!(JitContext, regions) as i32, CTX_REGIONS_OFF);
    assert_eq!(offset_of!(JitContext, frames) as i32, CTX_FRAMES_OFF);
    assert_eq!(offset_of!(JitContext, stack_bias) as i32, CTX_STACK_BIAS_OFF);
}

#[test]
fn x64_encode_decode_roundtrip_exhaustive() {
    let all_regs = [
        Reg::Rax, Reg::Rcx, Reg::Rdx, Reg::Rbx, Reg::Rsp, Reg::Rbp, Reg::Rsi, Reg::Rdi,
        Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    let all_conds = [
        Cond::E, Cond::Ne, Cond::B, Cond::Be, Cond::A, Cond::Ae,
        Cond::L, Cond::Le, Cond::G, Cond::Ge, Cond::S, Cond::Ns,
    ];

    let check = |i: Insn| {
        let mut buf = Vec::new();
        x64::encode_insn(i, &mut buf);
        assert_eq!(buf.len(), x64::encoded_len(i), "encoded_len mismatch for {i:?}");
        let (dec, n) = x64::decode_insn(&buf).unwrap_or_else(|| panic!("decode failed for {i:?}: {buf:02x?}"));
        assert_eq!(dec, i);
        assert_eq!(n, buf.len());
    };

    check(Insn::Ret);
    check(Insn::Cqo);
    check(Insn::Cdq);
    check(Insn::JmpRel32(-12345));
    for cc in all_conds {
        check(Insn::JccRel32(cc, 0x123456));
    }
    for &d in &all_regs {
        check(Insn::PushReg(d));
        check(Insn::PopReg(d));
        check(Insn::MovImm64(d, 0xDEAD_BEEF_CAFE_BABE));
        check(Insn::MovImm32(d, 0x1234_5678));
        check(Insn::AddImm64(d, -42));
        check(Insn::SubImm32(d, 999));
        check(Insn::Neg64(d));
        check(Insn::Neg32(d));
        check(Insn::Div64(d));
        check(Insn::Idiv64(d));
        check(Insn::Div32(d));
        check(Insn::Idiv32(d));
        check(Insn::ShlImm64(d, 17));
        check(Insn::SarCl32(d));
        check(Insn::Rol64Imm(d, 13));
        check(Insn::Ror64Imm(d, 51));
        check(Insn::Rol32Imm(d, 7));
        check(Insn::Ror32Imm(d, 25));
        check(Insn::Rol16Imm(d, 8));
        check(Insn::Bswap32(d));
        check(Insn::Bswap64(d));
        check(Insn::SubMemImm64(d, 128, 7));
        check(Insn::StoreMemImm32(d, 8, -1));
        check(Insn::JmpReg(d));
        check(Insn::CallReg(d));
        for &s in &all_regs {
            check(Insn::MovRR64(d, s));
            check(Insn::MovRR32(d, s));
            check(Insn::Movsx64_32(d, s));
            check(Insn::AddRR64(d, s));
            check(Insn::ImulRR64(d, s));
            check(Insn::ImulImm64(d, s, 100));
            check(Insn::ImulImm32(d, s, -42));
            check(Insn::CmpRR64(d, s));
            check(Insn::TestRR32(d, s));
            check(Insn::Load64(d, s, 272));
            check(Insn::Load32(d, s, -16));
            check(Insn::Load16z(d, s, 0));
            check(Insn::Load8z(d, s, 56));
            check(Insn::Store64(d, s, 272));
            check(Insn::Store32(d, s, 12));
            check(Insn::Store16(d, s, 0));
            check(Insn::Store8(d, s, 4));
            check(Insn::LeaDisp64(d, s, -128));
            check(Insn::SubMemRR64(d, 0, s));
            check(Insn::CmpMemRR64(d, 0, s));
            check(Insn::AddRegMem64(d, s, 24));
            check(Insn::SubRegMem64(d, s, -16));
            if s != Reg::Rsp {
                check(Insn::LoadSib64(d, Reg::Rdx, s, 16));
                check(Insn::LoadSib32(d, Reg::Rcx, s, -8));
                check(Insn::LoadSib16z(d, Reg::Rdx, s, 0));
                check(Insn::LoadSib8z(d, Reg::Rcx, s, 4));
                check(Insn::StoreSib64(Reg::Rdx, s, 24, d));
                check(Insn::StoreSib32(Reg::Rcx, s, 0, d));
                check(Insn::StoreSib16(Reg::Rdx, s, -2, d));
                check(Insn::StoreSib8(Reg::Rcx, s, 1, d));
                check(Insn::LeaSib64(d, Reg::Rdx, s, 3, -64));
                check(Insn::CmpMemSibRR64(Reg::R15, s, 7520, d));
                check(Insn::AddRegMemSib64(d, Reg::R15, s, 7536));
                check(Insn::SubRegMemSib64(d, Reg::R15, s, 3408));
            }
        }
    }
}

fn hex_encode(bs: &[u8]) -> String {
    let mut s = String::with_capacity(bs.len() * 2);
    for b in bs {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Bit-for-bit conformance test comparing Lean 4 verified JIT output vs Rust JIT output
/// on synthetic raw programs AND all 8 real `percolator-lean` `.so` ELFs!
#[test]
fn lean_rust_bit_exact_x64_conformance() {
    let lean_bin = Path::new("../../.lake/build/bin/lean-svm-jit-conformance");
    if !lean_bin.exists() {
        eprintln!("Skipping Lean CLI conformance (binary not built at {lean_bin:?})");
        return;
    }

    // 1. Synthetic multi-opcode program (ALU64, ALU32, div, load/store, branch, call, exit)
    let raw_insns: &[[u8; 8]] = &[
        [0xb7, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00], // mov64 r0, 42
        [0xb7, 0x02, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00], // mov64 r2, 7
        [0x3f, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // div64 r0, r2
        [0x7b, 0x0a, 0xf8, 0xff, 0x00, 0x00, 0x00, 0x00], // stxdw [r10 - 8], r0
        [0x79, 0xa3, 0xf8, 0xff, 0x00, 0x00, 0x00, 0x00], // ldxdw r3, [r10 - 8]
        [0x1d, 0x30, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00], // jeq r0, r3, +1
        [0xb7, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00], // mov64 r0, 1
        [0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // exit
    ];
    let text: Vec<u8> = raw_insns.iter().flat_map(|x| x.iter().copied()).collect();
    let verified = verify_program(Version::V3, &text, 0).unwrap();
    let rust_eager = compile_program(&verified);
    let rust_otf = compile_basic_block(&verified, verified.blocks[0]);

    let out = Command::new(lean_bin)
        .args(["--raw", "v3", &hex_encode(&text)])
        .output()
        .expect("run lean-svm-jit-conformance");
    assert!(out.status.success(), "Lean CLI failed: {:?}", out);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lean_eager_hex = stdout
        .lines()
        .find_map(|l| l.strip_prefix("eager_hex="))
        .expect("eager_hex line");
    let lean_otf_hex = stdout
        .lines()
        .find_map(|l| l.strip_prefix("otf_hex="))
        .expect("otf_hex line");

    assert_eq!(hex_encode(&rust_eager.bytes), lean_eager_hex, "Eager x86-64 bytes diverged!");
    assert_eq!(hex_encode(&rust_otf.bytes), lean_otf_hex, "On-the-Fly x86-64 bytes diverged!");

    // Verify canonical System V AMD64 frame pointer prologue (`push rbp; mov rbp, rsp`) at entry!
    let (i0, n0) = x64::decode_insn(&rust_eager.bytes).expect("decode entry insn 0");
    let (i1, _n1) = x64::decode_insn(&rust_eager.bytes[n0..]).expect("decode entry insn 1");
    assert_eq!(i0, Insn::PushReg(Reg::Rbp), "JIT entry must start with push rbp");
    assert_eq!(i1, Insn::MovRR64(Reg::Rbp, Reg::Rsp), "JIT entry must follow with mov rbp, rsp");

    // Validate every single emitted x86-64 byte via BOTH verified decoder AND `llvm-mc --disassemble --triple=x86_64`!
    let mut off = 0usize;
    while off < rust_eager.bytes.len() {
        let (_insn, n) = x64::decode_insn(&rust_eager.bytes[off..])
            .unwrap_or_else(|| panic!("verified x64 decoder failed at offset {off}"));
        off += n;
    }
    if let Ok(ver_out) = Command::new("llvm-mc").arg("--version").output() {
        if ver_out.status.success() {
            use std::io::Write;
            use std::process::Stdio;
            let mut hex_in = String::with_capacity(rust_eager.bytes.len() * 5);
            for b in &rust_eager.bytes {
                use std::fmt::Write as _;
                let _ = write!(&mut hex_in, "0x{b:02x} ");
            }
            let mut child = Command::new("llvm-mc")
                .args(["--disassemble", "--triple=x86_64-unknown-linux-gnu"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(hex_in.as_bytes()).unwrap();
            let dis = child.wait_with_output().unwrap();
            let stderr = String::from_utf8_lossy(&dis.stderr);
            assert!(
                dis.status.success() && !stderr.contains("invalid instruction"),
                "llvm-mc rejected emitted x86-64 bytes!\nstderr:\n{stderr}"
            );
        }
    }

    // 2. Real `percolator-lean` production `.so` ELFs (all 8 programs!)
    let perc_dir = Path::new("/home/ubuntu/percolator-lean/build");
    if perc_dir.is_dir() {
        let mut checked = 0usize;
        for entry in std::fs::read_dir(perc_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("so") {
                continue;
            }
            let elf_bytes = std::fs::read(&path).unwrap();
            let elf = parse_elf(&elf_bytes).unwrap();
            let prog = verify_program(elf.version, &elf.text, elf.entry_pc).unwrap();

            let t0 = Instant::now();
            let eager = compile_program(&prog);
            let eager_us = t0.elapsed().as_micros();

            let entry_blk_idx = prog.pc_to_block[prog.entry_pc].unwrap();
            let t1 = Instant::now();
            let otf = compile_basic_block(&prog, prog.blocks[entry_blk_idx]);
            let otf_us = t1.elapsed().as_micros();

            let lean_out = Command::new(lean_bin)
                .args(["--elf", path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(lean_out.status.success());
            let s = String::from_utf8(lean_out.stdout).unwrap();
            let expected_eager = format!(
                "eager_bytes={} eager_fnv={:016x}",
                eager.bytes.len(),
                fnv1a64(&eager.bytes)
            );
            let expected_otf = format!(
                "otf_entry_bytes={} otf_entry_fnv={:016x}",
                otf.bytes.len(),
                fnv1a64(&otf.bytes)
            );
            assert!(
                s.contains(&expected_eager),
                "Lean↔Rust Eager mismatch on {path:?}:\nRust: {expected_eager}\nLean:\n{s}"
            );
            assert!(
                s.contains(&expected_otf),
                "Lean↔Rust On-the-Fly mismatch on {path:?}:\nRust: {expected_otf}\nLean:\n{s}"
            );
            eprintln!(
                "[CONFORMANCE OK] {:24} | slots={:5} blocks={:4} | Eager={:7}B ({:5}µs) | OnTheFly(entry)={:4}B ({:3}µs)",
                path.file_name().unwrap().to_string_lossy(),
                prog.num_slots,
                prog.blocks.len(),
                eager.bytes.len(),
                eager_us,
                otf.bytes.len(),
                otf_us
            );
            checked += 1;
        }
        assert!(checked >= 8, "expected all 8 percolator-lean .so programs");
    }
}

/// Verify every `SbpfJitContext` & `TlbEntry` field offset matches `LeanSvmJit/DirectMapJit.lean`.
#[test]
fn sbpf_jit_context_abi_offsets_match_lean() {
    assert_eq!(offset_of!(SbpfJitContext, cu_remaining) as i32, CTX_CU_OFF);
    assert_eq!(offset_of!(SbpfJitContext, exit_code) as i32, CTX_EXIT_CODE_OFF);
    assert_eq!(offset_of!(SbpfJitContext, call_depth) as i32, CTX_CALL_DEPTH_OFF);
    assert_eq!(offset_of!(SbpfJitContext, next_pc) as i32, CTX_NEXT_PC_OFF);
    assert_eq!(offset_of!(SbpfJitContext, syscall_or_op) as i32, CTX_SYSCALL_OFF);
    assert_eq!(offset_of!(SbpfJitContext, trampoline_ptr) as i32, CTX_TRAMPOLINE_OFF);
    assert_eq!(offset_of!(SbpfJitContext, callx_table) as i32, CTX_CALLX_TBL_OFF);
    assert_eq!(offset_of!(SbpfJitContext, num_slots) as i32, CTX_NUM_SLOTS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, regs) as i32, CTX_REGS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, regions) as i32, CTX_REGIONS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, frames) as i32, CTX_FRAMES_OFF);
    assert_eq!(offset_of!(SbpfJitContext, user_data) as i32, CTX_USER_DATA_OFF);
    assert_eq!(offset_of!(SbpfJitContext, slow_mem_addr) as i32, CTX_SLOW_MEM_ADDR_OFF);
    assert_eq!(offset_of!(SbpfJitContext, slow_mem_val) as i32, CTX_SLOW_MEM_VAL_OFF);
    assert_eq!(offset_of!(SbpfJitContext, cb_kind) as i32, CTX_CB_KIND_OFF);
    assert_eq!(offset_of!(SbpfJitContext, slow_mem_tail) as i32, CTX_SLOW_MEM_TAIL_OFF);
    assert_eq!(offset_of!(SbpfJitContext, frames_ptr) as i32, CTX_FRAMES_PTR_OFF);
    assert_eq!(offset_of!(SbpfJitContext, tlb) as i32, CTX_TLB_OFF);
    assert_eq!(offset_of!(SbpfJitContext, small_tlb) as i32, CTX_SMALL_TLB_OFF);
    assert_eq!(offset_of!(SbpfJitContext, slow_mem_calls) as i32, CTX_SLOW_MEM_CALLS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, fixed_regions) as i32, CTX_FIXED_REGIONS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, stack_bias) as i32, SBPF_CTX_STACK_BIAS_OFF);
    assert_eq!(offset_of!(SbpfJitContext, host_rsp) as i32, CTX_HOST_RSP_OFF);
    assert_eq!(offset_of!(SbpfJitContext, compile_cb) as i32, CTX_COMPILE_CB_OFF);
    assert_eq!(offset_of!(SbpfJitContext, compile_data) as i32, CTX_COMPILE_DATA_OFF);

    // 32-byte TlbEntry stride & exact field offsets used by DirectMapJit.lean + DirectMapProofs.lean
    assert_eq!(std::mem::size_of::<TlbEntry>(), 32);
    assert_eq!(offset_of!(TlbEntry, vaddr), 0);
    assert_eq!(offset_of!(TlbEntry, read_len), 8);
    assert_eq!(offset_of!(TlbEntry, write_len), 16);
    assert_eq!(offset_of!(TlbEntry, host_ptr), 24);
}

/// Bit-for-bit Lean 4 ↔ Rust x86-64 machine-code conformance test for all 9 Direct Mapping helpers
/// (`LBL_MEM_{LD,ST}_{1,2,4,8}` and `LBL_LOOP_RESOLVE_REGION`) proven in `DirectMapProofs.lean`.
#[test]
fn lean_rust_direct_map_helpers_bit_exact() {
    let lean_bin = Path::new("../../.lake/build/bin/lean-svm-jit-conformance");
    if !lean_bin.exists() {
        eprintln!("Skipping Lean CLI Direct Mapping conformance (binary not built at {lean_bin:?})");
        return;
    }

    let out = Command::new(lean_bin)
        .arg("--direct-map-helpers")
        .output()
        .expect("run lean-svm-jit-conformance --direct-map-helpers");
    assert!(out.status.success(), "Lean CLI failed: {:?}", out);
    let stdout = String::from_utf8(out.stdout).unwrap();

    let rust_helpers = debug_emit_direct_map_helpers();
    assert_eq!(rust_helpers.len(), 9);
    for (name, rust_bytes) in &rust_helpers {
        let prefix = format!("{name}=");
        let lean_hex = stdout
            .lines()
            .find_map(|l| l.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing Lean helper output for {name}"));
        let rust_hex = hex_encode(rust_bytes);
        assert_eq!(
            rust_hex, lean_hex,
            "Lean↔Rust Direct Mapping helper `{name}` x86-64 bytes diverged!"
        );

        // Also validate every single emitted byte decodes cleanly with zero `#UD`!
        let mut off = 0usize;
        while off < rust_bytes.len() {
            let (_insn, n) = x64::decode_insn(&rust_bytes[off..])
                .unwrap_or_else(|| panic!("x64::decode_insn failed in {name} at offset {off}"));
            off += n;
        }
    }
}
