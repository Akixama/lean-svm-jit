//! End-to-End Lean 4 Verified Translation Validator Integration & Negative Mutation Tests.
//!
//! Compiles real sBPF programs (synthetic + real mainnet `pinocchio_token_program.so` +
//! real mainnet Pump.fun & Jupiter v6 ELFs) with the ACTUAL Rust `sbpf_jit.rs` compiler
//! in BOTH `Eager` and `LazyArena` modes, exports their raw emitted x86-64 bytes +
//! `block_entries` + `pc_offsets`, and validates them through the kernel-verified Lean 4
//! binary `lean-jit-validate`.
//!
//! Also runs 5 REQUIRED Negative Mutation Tests injecting each of the P0 consensus bugs
//! fixed in `b29f95b` (Bug #1 wrong fallthrough, Bug #3 header OOB & wrong CU header,
//! Bug #4 unresolved `rel32 == 0` fixup, Bug #5 clobbered guest register, Bug #6
//! misclassified sBPF v3 `0x9d` return), asserting `lean-jit-validate` rejects ALL 5
//! with specific machine-readable error diagnostics.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use lean_svm_jit::sbpf::{parse_elf, Version};
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
};

fn cfg_for(version: Version) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: 0x1_0000_0000,
        stack_frame_size: 4096,
        max_call_depth: 64,
    }
}

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&(imm as u32).to_le_bytes());
    b
}

fn assemble(words: &[[u8; 8]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(words.len() * 8);
    for w in words {
        v.extend_from_slice(w);
    }
    v
}

unsafe extern "C" fn dummy_trampoline(_ctx_ptr: u64) -> u32 {
    0
}

fn find_validator_bin() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let bin = repo_root.join(".lake/build/bin/lean-jit-validate");
    if bin.exists() {
        return bin;
    }
    // Build automatically if missing.
    let lake = Path::new("/home/ubuntu/.elan/bin/lake");
    let lake_cmd = if lake.exists() {
        lake.as_os_str()
    } else {
        std::ffi::OsStr::new("lake")
    };
    let status = Command::new(lake_cmd)
        .args(["build", "lean-jit-validate"])
        .current_dir(repo_root)
        .status()
        .expect("invoke lake build lean-jit-validate");
    assert!(status.success(), "lake build lean-jit-validate failed");
    assert!(bin.exists(), "missing validator binary at {}", bin.display());
    bin
}

fn run_lean_validator(artifact: &str) -> (bool, String, String) {
    let bin = find_validator_bin();
    let mut child = Command::new(&bin)
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lean-jit-validate");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin
            .write_all(artifact.as_bytes())
            .expect("write artifact to validator stdin");
    }
    let out = child.wait_with_output().expect("wait lean-jit-validate");
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    (out.status.success(), stdout, stderr)
}

fn run_program(prog: &SbpfCompiledProgram, text: &[u8], entry_pc: usize, r1: u64, r2: u64) -> SbpfExitCode {
    let mut stack = vec![0u8; 4096 * 64];
    let mut input = vec![0u8; 4096];
    for (i, b) in input.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(3).wrapping_add(1);
    }
    let mut regs = [0u64; 11];
    regs[1] = r1;
    regs[2] = r2;
    regs[10] = 0x2_0000_0000 + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: 0x2_0000_0000,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
    ctx.tlb[tlb_bucket(0x4_0000_0000)] = TlbEntry {
        vaddr: 0x4_0000_0000,
        read_len: input.len() as u64,
        write_len: input.len() as u64,
        host_ptr: input.as_mut_ptr() as u64,
    };
    unsafe {
        prog.run_with_text_resolved_syscalls(
            &mut ctx,
            entry_pc,
            text,
            &|_| None,
            &|_| None,
            dummy_trampoline,
        )
        .expect("execute compiled program")
    }
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    assert_eq!(bytes.len() % 2, 0);
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16).unwrap() as u8;
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
    }
    out
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn parse_artifact_field<'a>(art: &'a str, key: &str) -> &'a str {
    let prefix = format!("{key}=");
    art.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing field {key} in artifact"))
}

fn parse_artifact_blocks(art: &str) -> Vec<(usize, usize, usize)> {
    art.lines()
        .filter_map(|l| l.strip_prefix("block="))
        .map(|v| {
            let parts: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
            (parts[0], parts[1], parts[2])
        })
        .collect()
}

// ============================================================================
// 1. Positive Tests: Real Rust `sbpf_jit.rs` Output (Eager & LazyArena)
// ============================================================================

#[test]
fn validator_accepts_real_eager_and_lazy_alu_lea_branches_and_loops() {
    // Program A: Pure ALU + LEA fusion (`mov r0, r1; add r0, 16`) + `mov r3, 0` (`xor`) + shifts + exit.
    let prog_alu = assemble(&[
        // Block 0 (pc 0..6): pure ALU + LEA fusion + zero-mov + shift + exit
        insn(0xbf, 0, 1, 0, 0),    // mov64 r0, r1
        insn(0x07, 0, 0, 0, 16),   // add64 r0, 16  (fuses to `lea r8, [rdi+16]`)
        insn(0xb7, 3, 0, 0, 0),    // mov64 r3, 0   (peephole `xor r9d, r9d`)
        insn(0x0f, 0, 2, 0, 0),    // add64 r0, r2
        insn(0x67, 0, 0, 0, 1),    // lsh64 r0, 1   (peephole `add r8, r8` or `shl r8, 1`)
        insn(0x95, 0, 0, 0, 0),    // exit
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_alu,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_alu");
        let ec = run_program(&prog, &prog_alu, 0, 10, 20);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_alu)
            .expect("export artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid prog_alu (lazy={lazy}): {stderr}");
        println!("[prog_alu lazy={lazy}] {stdout}");
        assert!(
            stdout.contains("pure_alu=1 semantic_verified=1")
                || stdout.contains("semantic_verified=1")
                || stdout.contains("pure_alu_cov=100%"),
            "expected semantic verification of pure ALU block, got: {stdout}"
        );
    }

    // Program B: 2-block hoisted early-exit memory loop (exact shape of P0 Bug #1 & #4!)
    // r1 = src ptr (0x4_0000_0000), r2 = len (32), r0 = sum
    let prog_loop = assemble(&[
        insn(0xb7, 0, 0, 0, 0),     // pc 0: mov r0, 0
        insn(0xb7, 3, 0, 0, 0),     // pc 1: mov r3, 0 (idx)
        // Loop header block 1 (pc 2..5): load byte, early-exit if byte == 0xFF
        insn(0xbf, 4, 1, 0, 0),     // pc 2: mov r4, r1
        insn(0x0f, 4, 3, 0, 0),     // pc 3: add r4, r3
        insn(0x71, 5, 4, 0, 0),     // pc 4: ldxb r5, [r4+0]
        insn(0x15, 5, 0, 3, 0xFF),  // pc 5: jeq r5, 0xFF, +3 (pc 9 exit)
        // Loop block 2 (pc 6..9): accumulate, increment, backedge to pc 2
        insn(0x0f, 0, 5, 0, 0),     // pc 6: add r0, r5
        insn(0x07, 3, 0, 0, 1),     // pc 7: add r3, 1
        insn(0xad, 3, 2, -7, 0),    // pc 8: jlt r3, r2, -7 (pc 2)
        // Post-loop exit (pc 9..11)
        insn(0x07, 0, 0, 0, 7),     // pc 9: add r0, 7
        insn(0x95, 0, 0, 0, 0),     // pc 10: exit
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_loop,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_loop");
        let ec = run_program(&prog, &prog_loop, 0, 0x4_0000_0000, 32);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_loop)
            .expect("export loop artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid 2-block loop (lazy={lazy}): {stderr}");
        println!("[prog_loop lazy={lazy}] {stdout}");
    }

    // Program C: sBPF v3 program with `0x9d` RETURN opcode (exact shape of P0 Bug #6!)
    let prog_v3 = assemble(&[
        insn(0xb7, 0, 0, 0, 123),   // pc 0: mov64 r0, 123
        insn(0x15, 1, 0, 1, 0),     // pc 1: jeq r1, 0, +1 (pc 3)
        insn(0x9d, 0, 0, 0, 0),     // pc 2: v3 RETURN (0x9d)
        insn(0x07, 0, 0, 0, 1),     // pc 3: add64 r0, 1
        insn(0x9d, 0, 0, 0, 0),     // pc 4: v3 RETURN (0x9d)
    ]);

    for &lazy in &[false, true] {
        let cfg = cfg_for(Version::V3);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &prog_v3,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile prog_v3");
        let ec = run_program(&prog, &prog_v3, 0, 0, 0);
        assert_eq!(ec, SbpfExitCode::Ok);
        let art = prog
            .export_validation_artifact(&prog_v3)
            .expect("export v3 artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected valid sBPF v3 0x9d program (lazy={lazy}): {stderr}");
        println!("[prog_v3 lazy={lazy}] {stdout}");
    }
}

#[test]
fn validator_accepts_real_mainnet_pinocchio_token_and_pump_jup_elfs() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. Real mainnet `pinocchio_token_program.so` (Eager)
    let ptoken_path = manifest_dir.join("programs/pinocchio_token_program.so");
    if ptoken_path.exists() {
        let elf_bytes = std::fs::read(&ptoken_path).expect("read pinocchio_token_program.so");
        let loaded = parse_elf(&elf_bytes).expect("parse pinocchio_token_program.so");
        let cfg = cfg_for(loaded.version);
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &loaded.text,
            loaded.entry_pc,
            false,
            &|_| true,
            &|_| None,
        )
        .expect("compile pinocchio_token_program.so eager");
        let art = prog
            .export_validation_artifact(&loaded.text)
            .expect("export pinocchio artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected pinocchio_token_program.so: {stderr}");
        println!("[mainnet pinocchio_token_program.so eager] {stdout}");
    }

    // 2. Real mainnet Pump.fun & Jupiter v6 ELFs from bundled fixtures (Eager)
    let mut mainnet_elfs_validated = 0usize;
    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        assert!(gz_path.exists(), "missing bundled mainnet fixture {}", gz_path.display());
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .expect("gzip -dc fixture");
        assert!(out.status.success(), "gzip -dc failed for {fixture_name}");
        let buf = out.stdout;
        // Skip header: slot(8) + block_time(8) + mainnet_cu(8) + payer(32) = 56 bytes
        let mut off = 56usize;
        let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        for pi in 0..n_progs {
            off += 32; // program pubkey
            let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let elf_bytes = &buf[off..off + elf_len];
            off += elf_len;
            if elf_len < 64 || &elf_bytes[0..4] != b"\x7fELF" {
                continue;
            }
            let Ok(loaded) = parse_elf(elf_bytes) else {
                continue;
            };
            let cfg = SbpfCompileConfig {
                version: loaded.version,
                text_vaddr: loaded.text_vaddr,
                stack_frame_size: 4096,
                max_call_depth: 64,
            };
            let prog = SbpfCompiledProgram::compile_with_mode(
                cfg,
                &loaded.text,
                loaded.entry_pc,
                false,
                &|_| true,
                &|_| None,
            )
            .expect("compile mainnet ELF");
            let art = prog
                .export_validation_artifact(&loaded.text)
                .expect("export mainnet ELF artifact");
            let (ok, stdout, stderr) = run_lean_validator(&art);
            assert!(
                ok,
                "validator rejected mainnet ELF {fixture_name}[{pi}]: {stderr}"
            );
            println!("[mainnet {fixture_name} elf#{pi} eager] {stdout}");
            mainnet_elfs_validated += 1;
        }
    }
    assert!(
        mainnet_elfs_validated >= 5,
        "expected >= 5 real mainnet ELFs from pump + jup6 fixtures, got {mainnet_elfs_validated}"
    );
}

#[test]
fn validator_accepts_real_mainnet_lazy_arena_execution() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ptoken_path = manifest_dir.join("programs/pinocchio_token_program.so");
    assert!(ptoken_path.exists(), "missing pinocchio_token_program.so");

    let run_lazy_elf = |label: &str, elf_bytes: &[u8]| {
        let loaded = parse_elf(elf_bytes).expect("parse mainnet ELF");
        let cfg = SbpfCompileConfig {
            version: loaded.version,
            text_vaddr: loaded.text_vaddr,
            stack_frame_size: 4096,
            max_call_depth: 64,
        };
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &loaded.text,
            loaded.entry_pc,
            true, // LazyArena mode!
            &|_| true,
            &|_| None,
        )
        .expect("compile mainnet ELF lazy");
        // Execute once with mapped rodata/stack/heap/input so `lazy_compile_cb` compiles
        // real mainnet entry batches on the fly into `DualMappedLazyArena`.
        let mut rodata = loaded.rodata.clone();
        let mut stack = vec![0u8; 4096 * 64];
        let mut heap = vec![0u8; 32 * 1024];
        let mut input = vec![0u8; 4096];
        let mut regs = [0u64; 11];
        regs[1] = 0x4_0000_0000;
        regs[10] = 0x2_0000_0000 + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(50_000, 0, &regs);
        ctx.fixed_regions[0] = TlbEntry {
            vaddr: loaded.rodata_vaddr,
            read_len: rodata.len() as u64,
            write_len: 0,
            host_ptr: rodata.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: 0x4_0000_0000,
            read_len: input.len() as u64,
            write_len: input.len() as u64,
            host_ptr: input.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
        for r in ctx.fixed_regions {
            if r.read_len > 0 {
                let b = tlb_bucket(r.vaddr);
                ctx.tlb[b] = r;
            }
        }
        let _ec = unsafe {
            prog.run_with_text_resolved_syscalls(
                &mut ctx,
                loaded.entry_pc,
                &loaded.text,
                &|_| None,
                &|_| None,
                dummy_trampoline,
            )
        };
        let art = prog
            .export_validation_artifact(&loaded.text)
            .expect("export mainnet LazyArena artifact");
        let (ok, stdout, stderr) = run_lean_validator(&art);
        assert!(ok, "validator rejected mainnet LazyArena {label}: {stderr}");
        println!("[mainnet {label} lazy] {stdout}");
    };

    let ptoken_bytes = std::fs::read(&ptoken_path).expect("read pinocchio_token_program.so");
    run_lazy_elf("pinocchio_token_program.so", &ptoken_bytes);

    for fixture_name in &["pump", "jup6"] {
        let gz_path = manifest_dir.join(format!("tests/fixtures/{fixture_name}.bin.gz"));
        let out = Command::new("gzip")
            .args(["-dc", gz_path.to_str().unwrap()])
            .output()
            .expect("gzip -dc fixture");
        assert!(out.status.success());
        let buf = out.stdout;
        let off = 56 + 4 + 32;
        let elf_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        let elf0 = &buf[off + 4..off + 4 + elf_len];
        run_lazy_elf(&format!("{fixture_name} elf#0"), elf0);
    }
}

// ============================================================================
// 2. FIVE REQUIRED NEGATIVE MUTATION TESTS (Reproducing P0 Bugs #1, #3, #4, #5, #6!)
// ============================================================================

#[test]
fn negative_mutation_1_catches_p0_bug1_wrong_fallthrough() {
    // Build a real 2-block straight-line program where block 0 (pc 0..2) falls through to block 1 (pc 2..4).
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 10),   // pc 0: mov r0, 10
        insn(0x15, 1, 0, 2, 0),    // pc 1: jeq r1, 0, +2 (pc 4)  -- falls through to pc 2!
        insn(0x07, 0, 0, 0, 5),    // pc 2: add r0, 5
        insn(0x05, 0, 0, 1, 0),    // pc 3: ja +1 (pc 5)
        insn(0xb7, 0, 0, 0, 99),   // pc 4: mov r0, 99
        insn(0x95, 0, 0, 0, 0),    // pc 5: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("compile lazy");
    assert_eq!(run_program(&prog, &text, 0, 1, 0), SbpfExitCode::Ok);
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Mutate block[1]'s `start_pc` from `2` to `1` (exact P0 Bug #1 shape: block 0 falls through
    // into a block whose `start_pc` is `leaders[idx + 1]` instead of `expectedFtPc`!).
    let blocks = parse_artifact_blocks(&art);
    assert!(blocks.len() >= 2);
    let (b1_off, b1_sp, b1_ic) = blocks[1];
    let old_line = format!("block={b1_off},{b1_sp},{b1_ic}");
    let bad_sp = if b1_sp == 1 { 4 } else { 1 };
    let bad_line = format!("block={b1_off},{bad_sp},{b1_ic}");
    let mutated = art.replacen(&old_line, &bad_line, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_CFG_FALLTHROUGH"),
        "expected ERR_CFG_FALLTHROUGH for P0 Bug #1 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 1 / P0 Bug #1 CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_2_catches_p0_bug3_header_oob_and_cu_mismatch() {
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 7),
        insn(0x07, 0, 0, 0, 3),
        insn(0x95, 0, 0, 0, 0),
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("compile lazy");
    assert_eq!(run_program(&prog, &text, 0, 0, 0), SbpfExitCode::Ok);
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Sub-mutation 2a: `bo + 8 > used_bytes` (exact P0 Bug #3 where `detect_header_mode` used
    // `code_bytes()` instead of `used_bytes()`!).
    let blocks = parse_artifact_blocks(&art);
    let (b0_off, _, _) = blocks[0];
    let old_used = format!("used_bytes={}", parse_artifact_field(&art, "used_bytes"));
    let bad_used = format!("used_bytes={}", b0_off + 4);
    let mutated_oob = art.replacen(&old_used, &bad_used, 1);
    let (ok_oob, _, stderr_oob) = run_lean_validator(&mutated_oob);
    assert!(
        !ok_oob && stderr_oob.contains("ERR_HEADER_BOUNDS"),
        "expected ERR_HEADER_BOUNDS for P0 Bug #3a mutation, got ok={ok_oob} stderr='{stderr_oob}'"
    );
    println!("[Mutation 2a / P0 Bug #3 OOB CAUGHT] {stderr_oob}");

    // Sub-mutation 2b: Corrupt CU immediate byte in block 0's `sub qword [r15], k` header (`49 83 2F k` or `49 81 2F k32`).
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    assert!(x64[b0_off] == 0x49 && (x64[b0_off + 1] == 0x83 || x64[b0_off + 1] == 0x81) && x64[b0_off + 2] == 0x2F);
    x64[b0_off + 3] = x64[b0_off + 3].wrapping_add(1); // wrong CU count!
    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated_cu = art.replacen(&old_hex, &bad_hex, 1);
    let (ok_cu, _, stderr_cu) = run_lean_validator(&mutated_cu);
    assert!(
        !ok_cu && stderr_cu.contains("ERR_HEADER_CU"),
        "expected ERR_HEADER_CU for P0 Bug #3b mutation, got ok={ok_cu} stderr='{stderr_cu}'"
    );
    println!("[Mutation 2b / P0 Bug #3 CU Mismatch CAUGHT] {stderr_cu}");
}

#[test]
fn negative_mutation_3_catches_p0_bug4_unresolved_rel32_zero_fixup() {
    let text = assemble(&[
        insn(0x15, 1, 0, 1, 0),    // pc 0: jeq r1, 0, +1 (pc 2)
        insn(0xb7, 0, 0, 0, 11),   // pc 1: mov r0, 11
        insn(0x95, 0, 0, 0, 0),    // pc 2: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Find the `0F 8x rel32` conditional jump inside block 0 and zero its `rel32` displacement
    // (reproducing P0 Bug #4 where `e.fixups_hot` left `jb +0` / `je +0` unpatched!).
    let blocks = parse_artifact_blocks(&art);
    let (b0_off, _, _) = blocks[0];
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    // Skip CU header (`49 83 2F k 0F 88 rel32` = 10B) and zero the first `0F 8x` inside the body!
    let mut patched = false;
    for pos in (b0_off + 10)..x64.len().saturating_sub(6) {
        if x64[pos] == 0x0F && (0x80..=0x8F).contains(&x64[pos + 1]) {
            x64[pos + 2..pos + 6].copy_from_slice(&0u32.to_le_bytes());
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate body 0F 8x branch to mutate");

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated = art.replacen(&old_hex, &bad_hex, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_UNRESOLVED_FIXUP"),
        "expected ERR_UNRESOLVED_FIXUP for P0 Bug #4 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 3 / P0 Bug #4 Unresolved Fixup CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_4_catches_p0_bug5_clobbered_guest_register() {
    // Pure ALU + exit block starting at pc 0 modifying ONLY `r0` (never touches `r2` = `rsi`!).
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 42),   // pc 0: mov r0, 42
        insn(0x07, 0, 0, 0, 100),  // pc 1: add r0, 100
        insn(0x95, 0, 0, 0, 0),    // pc 2: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, stdout0, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");
    assert!(
        stdout0.contains("semantic_verified=1"),
        "expected block 0 to be semantically verified before mutation, got: {stdout0}"
    );

    // Locate Block 0 (start_pc == 0) and mutate `mov r8d, 42` (`41 B8 2A 00 00 00`) into
    // `mov esi, 42` (`40 BE 2A 00 00 00`), clobbering untouched guest `r2` (`rsi`)!
    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, _, _) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    let body_off = b0_off + 10; // after 10B mode1 CU header
    assert_eq!(x64[body_off], 0x41, "expected REX.B mov r8d");
    assert_eq!(x64[body_off + 1], 0xB8, "expected mov imm32 opcode");
    x64[body_off] = 0x40;     // REX (B=0)
    x64[body_off + 1] = 0xBE; // opcode B8 + 6 (`rsi` = guest `r2`!)

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let mutated = art.replacen(&old_hex, &bad_hex, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_SEMANTIC_BLOCK"),
        "expected ERR_SEMANTIC_BLOCK for P0 Bug #5 register-clobber mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 4 / P0 Bug #5 Guest Register Clobber CAUGHT] {stderr}");
}

#[test]
fn negative_mutation_5_catches_p0_bug6_v3_return_0x9d_misclassification() {
    let text = assemble(&[
        insn(0xb7, 0, 0, 0, 5),     // pc 0: mov r0, 5
        insn(0x9d, 0, 0, 0, 0),     // pc 1: v3 RETURN (0x9d)
        insn(0xb7, 0, 0, 0, 9),     // pc 2: mov r0, 9
        insn(0x9d, 0, 0, 0, 0),     // pc 3: v3 RETURN (0x9d)
    ]);
    let cfg = cfg_for(Version::V3);
    let prog = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("compile eager v3");
    let art = prog.export_validation_artifact(&text).expect("export");
    let (ok0, _, err0) = run_lean_validator(&art);
    assert!(ok0, "baseline must pass: {err0}");

    // Mutate block 0 (sp=0, ic=2) to pretend `0x9d` at pc 1 did NOT terminate the block
    // (claiming ic=3 spanning across `0x9d` AND matching CU header k=3 — reproducing P0 Bug #6!).
    let blocks = parse_artifact_blocks(&art);
    let &(b0_off, b0_sp, b0_ic) = blocks.iter().find(|&&(_, sp, _)| sp == 0).expect("block sp=0");
    assert_eq!(b0_ic, 2);
    let mut x64 = hex_to_bytes(parse_artifact_field(&art, "x64_hex"));
    x64[b0_off + 3] = 3; // match mutated ic=3 in CU header so it reaches the v3 `0x9d` check!

    let old_hex = format!("x64_hex={}", parse_artifact_field(&art, "x64_hex"));
    let bad_hex = format!("x64_hex={}", bytes_to_hex(&x64));
    let old_blk = format!("block={b0_off},{b0_sp},{b0_ic}");
    let bad_blk = format!("block={b0_off},{b0_sp},3");
    let mutated = art
        .replacen(&old_hex, &bad_hex, 1)
        .replacen(&old_blk, &bad_blk, 1);

    let (ok, stdout, stderr) = run_lean_validator(&mutated);
    assert!(
        !ok && stderr.contains("ERR_V3_RETURN_CLASSIFICATION"),
        "expected ERR_V3_RETURN_CLASSIFICATION for P0 Bug #6 mutation, got ok={ok} stdout='{stdout}' stderr='{stderr}'"
    );
    println!("[Mutation 5 / P0 Bug #6 V3 0x9d Return Misclassification CAUGHT] {stderr}");
}
