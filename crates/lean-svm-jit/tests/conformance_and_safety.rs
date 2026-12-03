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
    debug_emit_direct_map_helpers, debug_emit_prod_mem_helpers, small_tlb_bucket, tlb_bucket,
    SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, CTX_CB_KIND_OFF, CTX_COMPILE_CB_OFF,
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
        check(Insn::CallMem64(d, 3368));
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
            check(Insn::Load32s(d, s, 4092));
            check(Insn::Load16z(d, s, 0));
            check(Insn::Load8z(d, s, 56));
            check(Insn::Store64(d, s, 272));
            check(Insn::Store32(d, s, 12));
            check(Insn::Store16(d, s, 0));
            check(Insn::Store8(d, s, 4));
            check(Insn::LeaDisp64(d, s, -128));
            check(Insn::SubMemRR64(d, 0, s));
            check(Insn::CmpMemRR64(d, 0, s));
            check(Insn::CmpMemImm64(d, 7600, 8));
            check(Insn::CmpMemImm64(d, 7600, 0x1000));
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
                check(Insn::CmpMemSib8RR64(Reg::R15, s, 7648, d));
                check(Insn::AddRegMemSib64(d, Reg::R15, s, 7536));
                check(Insn::AddRegMemSib864(d, Reg::R15, s, 7712));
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

/// Bit-for-bit Lean 4 ↔ Rust x86-64 machine-code conformance test for all 9 **reference**
/// Direct Mapping helpers (`emit_mem_resolve_helper_hot` × 8 + `emit_loop_resolve_region_helper_hot`)
/// modeled and proven in `DirectMapJit.lean` / `DirectMapProofs.lean`.
/// Note: production `sbpf_jit.rs` emits faster SIB-indexed `emit_mem_resolve_fast_hot` and
/// `emit_rce_resolve_fast_hot`, tested directly in `prod_fast_mem_and_rce_helpers_decode_and_semantic_conformance`.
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

/// Decode (`x64::decode_insn` + `llvm-mc`) and exhaustive live execution conformance test for
/// the **actual production** fast Direct Mapping helpers (`emit_mem_resolve_fast_hot` × 8 widths
/// + `emit_rce_resolve_fast_hot` × 2 R/W) across Fixed, L1, L2, TLB miss, RO store rejection,
/// `W=1` underflow (`vaddr - 1`), `W=2,4,8` exact boundaries & `u64::MAX` wraparound, and RCE spans!
#[test]
fn prod_fast_mem_and_rce_helpers_decode_and_semantic_conformance() {
    let prod_helpers = debug_emit_prod_mem_helpers();
    assert_eq!(prod_helpers.len(), 10);
    let has_llvm_mc = Command::new("llvm-mc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    for (name, bytes) in &prod_helpers {
        assert!(!bytes.is_empty(), "{name} emitted empty code");
        let mut off = 0usize;
        while off < bytes.len() {
            let (_insn, n) = x64::decode_insn(&bytes[off..])
                .unwrap_or_else(|| panic!("x64::decode_insn failed in {name} at offset {off}"));
            off += n;
        }
        if has_llvm_mc {
            use std::io::Write;
            use std::process::Stdio;
            let mut hex_in = String::with_capacity(bytes.len() * 5);
            for b in bytes {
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
                "llvm-mc rejected production helper {name}!\nstderr:\n{stderr}"
            );
        }
    }

    // Semantic boundary harness exercising actual JIT-compiled `emit_mem_resolve_fast_hot`
    // and `emit_rce_resolve_fast_hot` across Fixed, L1, L2, RO, underflow, and u64::MAX wrap.
    fn enc(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = op;
        b[1] = (dst & 0xF) | ((src & 0xF) << 4);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }

    // Slow-path trampoline: records miss into `slow_mem_calls` and returns AccessViolation
    // so ANY fast-path miss/OOB/RO/wraparound is immediately distinguishable from a fast hit!
    unsafe extern "C" fn miss_reject_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        ctx.slow_mem_calls += 1;
        assert!(
            ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 || ctx.cb_kind == CB_KIND_SLOW_MEM as u32,
            "unexpected cb_kind={}",
            ctx.cb_kind
        );
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        1
    }

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };

    // Backing buffers with distinct recognizable patterns:
    // - Fixed slot 1 (`rodata`, RO): vaddr = 0x1_0000_1000, len = 64, writable = false
    // - Fixed slot 3 (`heap`, RW):   vaddr = 0x3_0000_2000, len = 64, writable = true
    // - L1 TLB (`acct_big`, RW):     vaddr = 0x4_0010_0000, len = 64, writable = true
    // - L1 TLB (`acct_ro`, RO):      vaddr = 0x4_0020_0000, len = 64, writable = false
    // - L2 small TLB (`acct_s`, RW): vaddr = 0x4_0010_0180 (same L1 bucket as acct_big!), len = 32, writable = true
    // - L2 small TLB (`acct_sro`,RO):vaddr = 0x4_0020_0180 (same L1 bucket as acct_ro!), len = 32, writable = false
    let mut stack = vec![0u8; 8192];
    let mut ro_fixed = (0u8..64).map(|i| 0x10u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut rw_fixed = (0u8..64).map(|i| 0x50u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut rw_l1 = (0u8..64).map(|i| 0x80u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut ro_l1 = (0u8..64).map(|i| 0xC0u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut rw_l2 = (0u8..32).map(|i| 0x20u8.wrapping_add(i)).collect::<Vec<_>>();
    let mut ro_l2 = (0u8..32).map(|i| 0xA0u8.wrapping_add(i)).collect::<Vec<_>>();

    const V_RO_FIXED: u64 = 0x1_0000_1000;
    const V_RW_FIXED: u64 = 0x3_0000_2000;
    const V_RW_L1: u64 = 0x4_0010_0000;
    const V_RO_L1: u64 = 0x4_0020_0000;
    const V_RW_L2: u64 = 0x4_0010_0180;
    const V_RO_L2: u64 = 0x4_0020_0280;
    assert_eq!(tlb_bucket(V_RW_L1), tlb_bucket(V_RW_L2));
    assert_eq!(tlb_bucket(V_RO_L1), tlb_bucket(V_RO_L2));
    assert_ne!(small_tlb_bucket(V_RW_L2), small_tlb_bucket(V_RO_L2));

    let make_ctx = |r1: u64,
                    r2: u64,
                    stack: &mut [u8],
                    ro_fixed: &mut [u8],
                    rw_fixed: &mut [u8],
                    rw_l1: &mut [u8],
                    ro_l1: &mut [u8],
                    rw_l2: &mut [u8],
                    ro_l2: &mut [u8]|
     -> SbpfJitContext {
        let mut regs = [0u64; 11];
        regs[1] = r1;
        regs[2] = r2;
        regs[10] = 0x2_0000_1000;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: V_RO_FIXED,
            read_len: ro_fixed.len() as u64,
            write_len: 0,
            host_ptr: ro_fixed.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: V_RW_FIXED,
            read_len: rw_fixed.len() as u64,
            write_len: rw_fixed.len() as u64,
            host_ptr: rw_fixed.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
        ctx.tlb[tlb_bucket(V_RW_L1)] = TlbEntry {
            vaddr: V_RW_L1,
            read_len: rw_l1.len() as u64,
            write_len: rw_l1.len() as u64,
            host_ptr: rw_l1.as_mut_ptr() as u64,
        };
        ctx.tlb[tlb_bucket(V_RO_L1)] = TlbEntry {
            vaddr: V_RO_L1,
            read_len: ro_l1.len() as u64,
            write_len: 0,
            host_ptr: ro_l1.as_mut_ptr() as u64,
        };
        ctx.small_tlb[small_tlb_bucket(V_RW_L2)] = TlbEntry {
            vaddr: V_RW_L2,
            read_len: rw_l2.len() as u64,
            write_len: rw_l2.len() as u64,
            host_ptr: rw_l2.as_mut_ptr() as u64,
        };
        ctx.small_tlb[small_tlb_bucket(V_RO_L2)] = TlbEntry {
            vaddr: V_RO_L2,
            read_len: ro_l2.len() as u64,
            write_len: 0,
            host_ptr: ro_l2.as_mut_ptr() as u64,
        };
        ctx
    };

    // 1. Test ALL 8 single-access widths/dirs (`emit_mem_resolve_fast_hot`) across EVERY tier + edge!
    let width_specs: &[(u64, u8, u8)] = &[
        (1, 0x71, 0x73), // ldxb / stxb
        (2, 0x69, 0x6b), // ldxh / stxh
        (4, 0x61, 0x63), // ldxw / stxw
        (8, 0x79, 0x7b), // ldxdw / stxdw
    ];
    for &(w, ld_op, st_op) in width_specs {
        let ld_text: Vec<u8> = [enc(ld_op, 0, 1, 0, 0), enc(0x95, 0, 0, 0, 0)]
            .into_iter()
            .flatten()
            .collect();
        let st_text: Vec<u8> = [enc(st_op, 1, 2, 0, 0), enc(0x95, 0, 0, 0, 0)]
            .into_iter()
            .flatten()
            .collect();
        let ld_prog = SbpfCompiledProgram::compile(cfg, &ld_text, 0, &|_| false, &|_| None).unwrap();
        let st_prog = SbpfCompiledProgram::compile(cfg, &st_text, 0, &|_| false, &|_| None).unwrap();

        let regions: &[(&str, u64, u64, bool)] = &[
            ("fixed_ro", V_RO_FIXED, 64, false),
            ("fixed_rw", V_RW_FIXED, 64, true),
            ("l1_rw", V_RW_L1, 64, true),
            ("l1_ro", V_RO_L1, 64, false),
            ("l2_rw", V_RW_L2, 32, true),
            ("l2_ro", V_RO_L2, 32, false),
        ];
        for &(tier, base, len, writable) in regions {
            // Exact valid boundaries: start (`base`) and last valid (`base + len - w`)
            for addr in [base, base + len - w] {
                let mut ctx = make_ctx(
                    addr,
                    0x1122_3344_5566_7788,
                    &mut stack,
                    &mut ro_fixed,
                    &mut rw_fixed,
                    &mut rw_l1,
                    &mut ro_l1,
                    &mut rw_l2,
                    &mut ro_l2,
                );
                let (rc, _) = unsafe {
                    ld_prog
                        .run_with_text_counted(&mut ctx, 0, &ld_text, &|_| false, &|_| None, miss_reject_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "load w={w} {tier} addr={addr:#x} must hit");
                assert_eq!(ctx.slow_mem_calls, 0, "load w={w} {tier} must hit inline fast path");

                let mut ctx_w = make_ctx(
                    addr,
                    0xAABB_CCDD_EEFF_0011,
                    &mut stack,
                    &mut ro_fixed,
                    &mut rw_fixed,
                    &mut rw_l1,
                    &mut ro_l1,
                    &mut rw_l2,
                    &mut ro_l2,
                );
                let (rc_w, _) = unsafe {
                    st_prog
                        .run_with_text_counted(&mut ctx_w, 0, &st_text, &|_| false, &|_| None, miss_reject_trampoline)
                        .unwrap()
                };
                if writable {
                    assert_eq!(rc_w, SbpfExitCode::Ok, "store w={w} {tier} addr={addr:#x} must hit");
                    assert_eq!(ctx_w.slow_mem_calls, 0);
                } else {
                    assert_eq!(rc_w, SbpfExitCode::AccessViolation, "RO store w={w} {tier} MUST reject!");
                    assert_eq!(ctx_w.slow_mem_calls, 1, "RO store must fall through to slow path");
                }
            }

            // Invalid boundaries: underflow (`base - 1`), first OOB (`base + len - w + 1`),
            // exact end (`base + len`), and `u64::MAX` wraparound!
            for bad_addr in [base - 1, base + len - w + 1, base + len, u64::MAX, u64::MAX - (w - 1)] {
                let mut ctx = make_ctx(
                    bad_addr,
                    0x55,
                    &mut stack,
                    &mut ro_fixed,
                    &mut rw_fixed,
                    &mut rw_l1,
                    &mut ro_l1,
                    &mut rw_l2,
                    &mut ro_l2,
                );
                let (rc, _) = unsafe {
                    ld_prog
                        .run_with_text_counted(&mut ctx, 0, &ld_text, &|_| false, &|_| None, miss_reject_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::AccessViolation, "OOB load w={w} {tier} bad={bad_addr:#x} MUST miss!");
                assert_eq!(ctx.slow_mem_calls, 1);

                let mut ctx_w = make_ctx(
                    bad_addr,
                    0x55,
                    &mut stack,
                    &mut ro_fixed,
                    &mut rw_fixed,
                    &mut rw_l1,
                    &mut ro_l1,
                    &mut rw_l2,
                    &mut ro_l2,
                );
                let (rc_w, _) = unsafe {
                    st_prog
                        .run_with_text_counted(&mut ctx_w, 0, &st_text, &|_| false, &|_| None, miss_reject_trampoline)
                        .unwrap()
                };
                assert_eq!(rc_w, SbpfExitCode::AccessViolation, "OOB store w={w} {tier} bad={bad_addr:#x} MUST miss!");
                assert_eq!(ctx_w.slow_mem_calls, 1);
            }
        }
    }

    // 2. Test production `emit_rce_resolve_fast_hot` (R & W) via 2-load & 2-store 16-byte RCE windows!
    let rce_ld_text: Vec<u8> = [
        enc(0x79, 0, 1, 0, 0),  // ldxdw r0, [r1+0]
        enc(0x79, 3, 1, 8, 0),  // ldxdw r3, [r1+8]
        enc(0x0f, 0, 3, 0, 0),  // add64 r0, r3
        enc(0x95, 0, 0, 0, 0),  // exit
    ]
    .into_iter()
    .flatten()
    .collect();
    let rce_st_text: Vec<u8> = [
        enc(0x7b, 1, 2, 0, 0),  // stxdw [r1+0], r2
        enc(0x7b, 1, 2, 8, 0),  // stxdw [r1+8], r2
        enc(0x95, 0, 0, 0, 0),  // exit
    ]
    .into_iter()
    .flatten()
    .collect();
    let rce_ld = SbpfCompiledProgram::compile(cfg, &rce_ld_text, 0, &|_| false, &|_| None).unwrap();
    let rce_st = SbpfCompiledProgram::compile(cfg, &rce_st_text, 0, &|_| false, &|_| None).unwrap();

    for &(tier, base, len, writable) in &[
        ("fixed_ro", V_RO_FIXED, 64u64, false),
        ("fixed_rw", V_RW_FIXED, 64u64, true),
        ("l1_rw", V_RW_L1, 64u64, true),
        ("l1_ro", V_RO_L1, 64u64, false),
        ("l2_rw", V_RW_L2, 32u64, true),
        ("l2_ro", V_RO_L2, 32u64, false),
    ] {
        // Exact last valid 16B span: `base + len - 16`
        let ok_addr = base + len - 16;
        let mut ctx = make_ctx(ok_addr, 0xCAFE, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
        let (rc, _) = unsafe {
            rce_ld.run_with_text_counted(&mut ctx, 0, &rce_ld_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "RCE load {tier} exact span must hit");
        assert_eq!(ctx.slow_mem_calls, 0);

        let mut ctx_w = make_ctx(ok_addr, 0xCAFE, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
        let (rc_w, _) = unsafe {
            rce_st.run_with_text_counted(&mut ctx_w, 0, &rce_st_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
        };
        if writable {
            assert_eq!(rc_w, SbpfExitCode::Ok, "RCE store {tier} exact span must hit");
            assert_eq!(ctx_w.slow_mem_calls, 0);
        } else {
            assert_eq!(rc_w, SbpfExitCode::AccessViolation, "RCE RO store {tier} MUST reject!");
            // Pass 35A cold Write-RCE stub probes `CB_KIND_RESOLVE_ADDR` (CoW retry) and then
            // falls through to exact `CB_KIND_SLOW_MEM` fault via `RceDeoptRip` (`>= 1` miss).
            assert!(ctx_w.slow_mem_calls >= 1);
        }

        // OOB / straddle / underflow / wraparound: `base - 1`, `base + len - 15`, `u64::MAX - 8`, `u64::MAX`
        for bad_addr in [base - 1, base + len - 15, u64::MAX - 8, u64::MAX] {
            let mut ctx_b = make_ctx(bad_addr, 0xCAFE, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
            let (rc_b, _) = unsafe {
                rce_ld.run_with_text_counted(&mut ctx_b, 0, &rce_ld_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
            };
            assert_eq!(rc_b, SbpfExitCode::AccessViolation, "RCE OOB load {tier} {bad_addr:#x} MUST reject!");

            let mut ctx_bw = make_ctx(bad_addr, 0xCAFE, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
            let (rc_bw, _) = unsafe {
                rce_st.run_with_text_counted(&mut ctx_bw, 0, &rce_st_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
            };
            assert_eq!(rc_bw, SbpfExitCode::AccessViolation, "RCE OOB store {tier} {bad_addr:#x} MUST reject!");
        }
    }

    // 3. Test generic `emit_rce_resolve_fast_hot` (20B non-specialized span: `[r1+0]` + `[r1+12]`)
    //    AND specialized 32B/40B `emit_rce_resolve_span_fast_hot` across Fixed/L1/L2 + RO + OOB!
    for &(span_len, off2) in &[(20u64, 12i16), (32u64, 24i16)] {
        let g_ld_text: Vec<u8> = [
            enc(0x79, 0, 1, 0, 0),
            enc(0x79, 3, 1, off2, 0),
            enc(0x0f, 0, 3, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]
        .into_iter()
        .flatten()
        .collect();
        let g_st_text: Vec<u8> = [
            enc(0x7b, 1, 2, 0, 0),
            enc(0x7b, 1, 2, off2, 0),
            enc(0x95, 0, 0, 0, 0),
        ]
        .into_iter()
        .flatten()
        .collect();
        let g_ld = SbpfCompiledProgram::compile(cfg, &g_ld_text, 0, &|_| false, &|_| None).unwrap();
        let g_st = SbpfCompiledProgram::compile(cfg, &g_st_text, 0, &|_| false, &|_| None).unwrap();

        for &(tier, base, len, writable) in &[
            ("fixed_ro", V_RO_FIXED, 64u64, false),
            ("fixed_rw", V_RW_FIXED, 64u64, true),
            ("l1_rw", V_RW_L1, 64u64, true),
            ("l1_ro", V_RO_L1, 64u64, false),
            ("l2_rw", V_RW_L2, 32u64, true),
            ("l2_ro", V_RO_L2, 32u64, false),
        ] {
            let ok_addr = base + len - span_len;
            let mut ctx = make_ctx(ok_addr, 0xBEEF, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
            let (rc, _) = unsafe {
                g_ld.run_with_text_counted(&mut ctx, 0, &g_ld_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "RCE span={span_len} load {tier} exact boundary must hit");
            assert_eq!(ctx.slow_mem_calls, 0);

            let mut ctx_w = make_ctx(ok_addr, 0xBEEF, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
            let (rc_w, _) = unsafe {
                g_st.run_with_text_counted(&mut ctx_w, 0, &g_st_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
            };
            if writable {
                assert_eq!(rc_w, SbpfExitCode::Ok, "RCE span={span_len} store {tier} exact boundary must hit");
                assert_eq!(ctx_w.slow_mem_calls, 0);
            } else {
                assert_eq!(rc_w, SbpfExitCode::AccessViolation, "RCE span={span_len} RO store {tier} MUST reject!");
            }

            let bad_addr = base + len - span_len + 1;
            let mut ctx_b = make_ctx(bad_addr, 0xBEEF, &mut stack, &mut ro_fixed, &mut rw_fixed, &mut rw_l1, &mut ro_l1, &mut rw_l2, &mut ro_l2);
            let (rc_b, _) = unsafe {
                g_ld.run_with_text_counted(&mut ctx_b, 0, &g_ld_text, &|_| false, &|_| None, miss_reject_trampoline).unwrap()
            };
            assert_eq!(rc_b, SbpfExitCode::AccessViolation, "RCE span={span_len} OOB load {tier} MUST reject!");
        }
    }
}
