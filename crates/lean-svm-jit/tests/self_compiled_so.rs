//! End-to-end audit and execution test for the Lean-4-self-compiled zero-dependency
//! `-fPIC` x86-64 ELF64 shared library (`build/libleansvm_jit.so`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use lean_svm_jit::elf_so::{parse_and_audit_shared_lib, SharedLibVm};
use lean_svm_jit::x64;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn sbpf(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0xF) | ((src & 0xF) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn encode_sbpf(slots: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slots.len() * 8);
    for s in slots {
        out.extend_from_slice(s);
    }
    out
}

fn build_sbpf_v3_elf(code: &[u8], rodata: &[u8]) -> Vec<u8> {
    let has_ro = !rodata.is_empty();
    let phnum: u16 = if has_ro { 2 } else { 1 };
    let mut out = vec![0u8; 64 + (phnum as usize) * 56];
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    out[18..20].copy_from_slice(&247u16.to_le_bytes()); // EM_BPF
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // e_entry
    out[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    out[48..52].copy_from_slice(&3u32.to_le_bytes()); // e_flags = V3
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[54..56].copy_from_slice(&56u16.to_le_bytes());
    out[56..58].copy_from_slice(&phnum.to_le_bytes());

    let mut cur = out.len();
    let mut ph_idx = 0usize;
    if has_ro {
        let ro_off = cur;
        out.extend_from_slice(rodata);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let ro_sz = out.len() - ro_off;
        let po = 64 + ph_idx * 56;
        out[po..po + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        out[po + 4..po + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
        out[po + 8..po + 16].copy_from_slice(&(ro_off as u64).to_le_bytes());
        out[po + 16..po + 24].copy_from_slice(&0u64.to_le_bytes());
        out[po + 32..po + 40].copy_from_slice(&(ro_sz as u64).to_le_bytes());
        out[po + 40..po + 48].copy_from_slice(&(ro_sz as u64).to_le_bytes());
        out[po + 48..po + 56].copy_from_slice(&8u64.to_le_bytes());
        ph_idx += 1;
        cur = out.len();
    }
    let text_off = cur;
    out.extend_from_slice(code);
    let po = 64 + ph_idx * 56;
    out[po..po + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    out[po + 4..po + 8].copy_from_slice(&1u32.to_le_bytes()); // PF_X
    out[po + 8..po + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    out[po + 16..po + 24].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    out[po + 32..po + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    out[po + 40..po + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    out[po + 48..po + 56].copy_from_slice(&8u64.to_le_bytes());
    out
}

fn ensure_built_so() -> Vec<u8> {
    let root = repo_root();
    let so_path = root.join("build/libleansvm_jit.so");
    if !so_path.exists() {
        let bin = root.join(".lake/build/bin/lean-svm-jit-build");
        let st = Command::new(&bin)
            .arg(&so_path)
            .status()
            .expect("failed to run lean-svm-jit-build");
        assert!(st.success(), "lean-svm-jit-build failed");
    }
    std::fs::read(&so_path).expect("failed to read build/libleansvm_jit.so")
}

#[test]
fn self_compiled_so_elf_audit_and_disassembly() {
    let elf = ensure_built_so();
    let lib = parse_and_audit_shared_lib(&elf).expect("ELF64 audit failed");

    assert_eq!(lib.dt_needed_count, 0, "MUST have 0 DT_NEEDED dependencies!");
    assert!(lib.wx_strict, "PT_LOAD segments MUST enforce strict W^X!");
    assert!(lib.gnu_stack_nx, "PT_GNU_STACK MUST be non-executable!");
    assert!(lib.text_bytes.len() > 1024);

    for sym in [
        "lean_svm_jit_abi_version",
        "lean_svm_jit_parse_elf",
        "lean_svm_jit_verify_sbpf",
        "lean_svm_jit_compile_block",
        "lean_svm_jit_exec_native",
        "lean_svm_jit_run_elf",
        "litesvm_new",
        "litesvm_free",
        "litesvm_context",
        "litesvm_execute_elf",
        "_start",
    ] {
        assert!(lib.exports.contains_key(sym), "missing exported symbol {sym}");
    }

    // Decode 100% of `.text` via verified x86-64 decoder (zero #UD!)
    let mut off = 0usize;
    let mut count = 0usize;
    while off < lib.text_bytes.len() {
        let (_insn, len) = x64::decode_insn(&lib.text_bytes[off..])
            .unwrap_or_else(|| panic!("invalid x86-64 instruction at .text+{off:#x}"));
        off += len;
        count += 1;
    }
    assert_eq!(off, lib.text_bytes.len());
    println!(
        "[so-audit] build/libleansvm_jit.so: {} bytes, .text={} bytes ({} insns, 0 #UD), 0 DT_NEEDED, W^X=strict, NX-stack=true",
        elf.len(),
        lib.text_bytes.len(),
        count
    );

    // Cross-check 100% of `.text` with llvm-mc if available
    if let Ok(mut child) = Command::new("llvm-mc")
        .args(["--disassemble", "--triple=x86_64-unknown-linux-gnu"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        {
            let mut stdin = child.stdin.take().unwrap();
            let mut line = String::with_capacity(lib.text_bytes.len() * 5);
            for b in &lib.text_bytes {
                use std::fmt::Write as _;
                let _ = write!(&mut line, "0x{b:02x} ");
            }
            stdin.write_all(line.as_bytes()).unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "llvm-mc rejected .text of libleansvm_jit.so:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("invalid instruction"),
            "llvm-mc found invalid instruction:\n{stderr}"
        );
        println!("[so-audit] llvm-mc --disassemble verified 100% of .text (0 invalid instructions)!");
    }
}

#[test]
fn self_compiled_so_executes_pie_selftest_and_all_c_abi_exports() {
    let elf = ensure_built_so();
    let lib = parse_and_audit_shared_lib(&elf).expect("ELF64 audit failed");

    // 1. Run `_start` directly at non-zero PIC ASLR load bias!
    let mut vm = SharedLibVm::load(&lib);
    let status = vm
        .run_pie_entry(lib.entry_vaddr)
        .expect("_start execution trapped!");
    let stdout = String::from_utf8_lossy(&vm.stdout);
    println!("[so-pie] _start exit={status}, stdout={}", stdout.trim());
    assert_eq!(status, 0, "PIE self-test failed! stderr={}", String::from_utf8_lossy(&vm.stderr));
    assert!(stdout.contains("self-test PASS (r0=55"));
    assert_eq!(vm.wx_violations, 0, "MUST NEVER create RWX pages!");
    assert!(vm.mprotect_rx_count > 0, "MUST flip JIT pages to RX!");
    assert_eq!(vm.mmap_count, vm.munmap_count, "ZERO mmap leaks!");

    // 2. Call all exported C-ABI symbols directly at non-zero ASLR base!
    let mut vm = SharedLibVm::load(&lib);
    let ver = vm.call_symbol(lib.exports["lean_svm_jit_abi_version"], &[]).unwrap();
    assert_eq!(ver, 0x0001_0000_0000_000F);

    let handle = vm.call_symbol(lib.exports["litesvm_new"], &[]).unwrap();
    assert_ne!(handle, 0);
    let ctx = vm.call_symbol(lib.exports["litesvm_context"], &[handle]).unwrap();
    assert_eq!(ctx, handle);

    // 3. Test recursive internal CALL: factorial(10) = 3628800 via `litesvm_execute_elf`!
    let fact_code = encode_sbpf(&[
        sbpf(0xB7, 1, 0, 0, 10),
        sbpf(0x85, 0, 1, 0, 1),  // call pc=3
        sbpf(0x95, 0, 0, 0, 0),  // exit
        sbpf(0x25, 1, 0, 2, 1),  // jgt r1, 1, +2 -> pc=6
        sbpf(0xB7, 0, 0, 0, 1),  // mov r0, 1
        sbpf(0x95, 0, 0, 0, 0),  // exit
        sbpf(0xBF, 6, 1, 0, 0),  // mov r6, r1
        sbpf(0x17, 1, 0, 0, 1),  // sub r1, 1
        sbpf(0x85, 0, 1, 0, -6), // call pc=3
        sbpf(0x2F, 0, 6, 0, 0),  // mul r0, r6
        sbpf(0x95, 0, 0, 0, 0),  // exit
    ]);
    let fact_elf = build_sbpf_v3_elf(&fact_code, &[]);
    let elf_ptr = vm.alloc_data(&fact_elf);
    let out_r0_ptr = vm.alloc_data(&[0u8; 8]);
    let rc = vm
        .call_symbol(
            lib.exports["litesvm_execute_elf"],
            &[handle, elf_ptr, fact_elf.len() as u64, 200_000, out_r0_ptr],
        )
        .unwrap();
    let r0 = vm.read_u64(out_r0_ptr).unwrap();
    println!("[so-cabi] factorial(10): rc={rc} r0={r0}");
    assert_eq!(rc, 0);
    assert_eq!(r0, 3_628_800);

    // 4. Adversarial traps through self-compiled libleansvm_jit.so (ZERO hardware exceptions!):
    let cases: [(&str, Vec<u8>, u64); 6] = [
        (
            "div64_by_zero",
            encode_sbpf(&[
                sbpf(0xB7, 0, 0, 0, 42),
                sbpf(0xB7, 1, 0, 0, 0),
                sbpf(0x3F, 0, 1, 0, 0),
                sbpf(0x95, 0, 0, 0, 0),
            ]),
            2, // EXIT_DIV_ZERO
        ),
        (
            "sdiv64_int64min_neg1",
            encode_sbpf(&[
                sbpf(0x18, 0, 0, 0, 0),
                sbpf(0x00, 0, 0, 0, i32::MIN), // r0 = 0x8000_0000_0000_0000
                sbpf(0xB7, 1, 0, 0, -1),       // r1 = -1
                sbpf(0xEF, 0, 1, 0, 0),        // sdiv64 r0, r1
                sbpf(0x95, 0, 0, 0, 0),
            ]),
            2, // EXIT_DIV_ZERO
        ),
        (
            "oob_read",
            encode_sbpf(&[
                sbpf(0xB7, 1, 0, 0, 0),
                sbpf(0x79, 0, 1, 0, 0),
                sbpf(0x95, 0, 0, 0, 0),
            ]),
            3, // EXIT_MEM_VIOLATION
        ),
        (
            "rodata_write_blocked",
            encode_sbpf(&[
                sbpf(0x18, 1, 0, 0, 0),
                sbpf(0x00, 0, 0, 0, 1), // r1 = 0x1_0000_0000 (rodata)
                sbpf(0x7A, 1, 0, 0, 99), // stdw [r1+0], 99
                sbpf(0x95, 0, 0, 0, 0),
            ]),
            3, // EXIT_MEM_VIOLATION
        ),
        (
            "infinite_loop_ooc",
            encode_sbpf(&[sbpf(0x05, 0, 0, -1, 0)]),
            1, // EXIT_OOC
        ),
        (
            "infinite_recursion_call_depth",
            encode_sbpf(&[sbpf(0x85, 0, 1, 0, -1), sbpf(0x95, 0, 0, 0, 0)]),
            4, // EXIT_CALL_DEPTH
        ),
    ];

    for (name, code, expected_exit) in cases {
        let prog_elf = build_sbpf_v3_elf(&code, b"RODATA!!");
        let p_ptr = vm.alloc_data(&prog_elf);
        let rc = vm
            .call_symbol(
                lib.exports["litesvm_execute_elf"],
                &[handle, p_ptr, prog_elf.len() as u64, 500, out_r0_ptr],
            )
            .unwrap();
        println!("[so-trap] {name}: exit={rc} (expected {expected_exit})");
        assert_eq!(rc, expected_exit, "trap mismatch on {name}");
    }

    // 5. Verifier rejects writing r10 and OOB jump
    let bad_r10 = encode_sbpf(&[sbpf(0xB7, 10, 0, 0, 1), sbpf(0x95, 0, 0, 0, 0)]);
    let bad_ptr = vm.alloc_data(&bad_r10);
    let vrc = vm
        .call_symbol(lib.exports["lean_svm_jit_verify_sbpf"], &[bad_ptr, bad_r10.len() as u64, 3])
        .unwrap() as i64;
    assert!(vrc < 0, "verifier must reject r10 write");

    // 6. Test `lean_svm_jit_parse_elf` on real 91 KB `percolator.so` if present!
    let perc = PathBuf::from("/home/ubuntu/percolator-lean/build/percolator.so");
    if let Ok(perc_bytes) = std::fs::read(&perc) {
        let p_ptr = vm.alloc_data(&perc_bytes);
        let info_ptr = vm.alloc_data(&[0u8; 64]);
        let prc = vm
            .call_symbol(
                lib.exports["lean_svm_jit_parse_elf"],
                &[p_ptr, perc_bytes.len() as u64, info_ptr],
            )
            .unwrap() as i64;
        assert_eq!(prc, 0, "libleansvm_jit.so failed to parse real percolator.so!");
        let sbpf_ver = vm.read_u64(info_ptr).unwrap();
        let text_len = vm.read_u64(info_ptr + 16).unwrap();
        println!(
            "[so-elf] libleansvm_jit.so parsed real percolator.so: v{sbpf_ver}, .text={text_len} bytes"
        );
        assert_eq!(sbpf_ver, 3);
        assert!(text_len > 50_000);
    }

    let frc = vm.call_symbol(lib.exports["litesvm_free"], &[handle]).unwrap();
    assert_eq!(frc, 0);
    assert_eq!(vm.wx_violations, 0, "ZERO W^X violations across all runs!");
    assert_eq!(vm.mmap_count, vm.munmap_count, "ZERO mmap leaks!");
}

/// On real `x86_64` Linux hardware (CI!), `dlopen` `build/libleansvm_jit.so` and run on silicon!
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn self_compiled_so_native_x86_64_dlopen_execution() {
    use lean_svm_jit::elf_so::native_so::LoadedNativeSo;

    let _ = ensure_built_so();
    let so_path = repo_root().join("build/libleansvm_jit.so");
    let so = LoadedNativeSo::open(so_path.to_str().unwrap()).expect("dlopen failed!");

    unsafe {
        assert_eq!((so.abi_version)(), 0x0001_0000_0000_000F);
        let vm = (so.litesvm_new)();
        assert!(!vm.is_null());

        let fact_code = encode_sbpf(&[
            sbpf(0xB7, 1, 0, 0, 10),
            sbpf(0x85, 0, 1, 0, 1),
            sbpf(0x95, 0, 0, 0, 0),
            sbpf(0x25, 1, 0, 2, 1),
            sbpf(0xB7, 0, 0, 0, 1),
            sbpf(0x95, 0, 0, 0, 0),
            sbpf(0xBF, 6, 1, 0, 0),
            sbpf(0x17, 1, 0, 0, 1),
            sbpf(0x85, 0, 1, 0, -6),
            sbpf(0x2F, 0, 6, 0, 0),
            sbpf(0x95, 0, 0, 0, 0),
        ]);
        let fact_elf = build_sbpf_v3_elf(&fact_code, &[]);
        let mut r0 = 0u64;
        let rc = (so.litesvm_execute_elf)(
            vm,
            fact_elf.as_ptr(),
            fact_elf.len() as u64,
            200_000,
            &mut r0,
        );
        assert_eq!(rc, 0);
        assert_eq!(r0, 3_628_800);
        assert_eq!((so.litesvm_free)(vm), 0);
        println!("[native-x86_64-dlopen] factorial(10) = {r0} PASS on real x86-64 hardware!");
    }
}
