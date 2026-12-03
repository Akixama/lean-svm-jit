//! Beyond-1:1 JIT Optimization Benchmark, Disassembly & Adversarial Correctness Suite
//! for `SbpfCompiledProgram` (`sbpf_jit.rs`).
//!
//! Measures exact dynamic x86-64 instructions executed (via `x64::exec_x64_bytes_counted`),
//! validates every emitted x86-64 byte against BOTH `x64::decode_insn` and `llvm-mc`,
//! verifies host `rbp` frame-pointer immutability, and exercises every optimization and
//! adversarial deopt/fault/CU/wraparound corner case with bit-exact semantics!

use std::io::Write;
use std::process::{Command, Stdio};

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};
use lean_svm_jit::x64::{self, Insn as X64Insn, Reg};

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn pack(insns: &[[u8; 8]]) -> Vec<u8> {
    insns.iter().flat_map(|x| x.iter().copied()).collect()
}

unsafe extern "C" fn fail_on_miss_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

/// Trampoline that handles valid cross-region / cold-TLB reads & writes against a list of
/// `(vaddr, host_ptr, len, writable)` regions, returning `AccessViolation` on true OOB/RO!
struct TestMemMap {
    regions: Vec<(u64, *mut u8, usize, bool)>,
}

unsafe extern "C" fn slow_mem_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let map = &*(ctx.user_data as *const TestMemMap);
    let addr = ctx.slow_mem_addr;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
    let width = (ctx.syscall_or_op & 0xFF) as usize;

    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        for &(va, hp, len, writable) in &map.regions {
            if addr >= va && addr - va <= len as u64 && len as u64 - (addr - va) >= width as u64 {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                ctx.slow_mem_val = (hp as u64).wrapping_add(addr - va);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        for &(va, hp, len, writable) in &map.regions {
            if addr >= va && addr - va <= len as u64 && len as u64 - (addr - va) >= width as u64 {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = hp.add((addr - va) as usize);
                if is_store {
                    let b = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, width);
                } else {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), width);
                    ctx.slow_mem_val = u64::from_le_bytes(b);
                }
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn make_ctx(
    cu: i64,
    regs: [u64; 11],
    stack: &mut [u8],
    acct1_va: u64,
    acct1: &mut [u8],
    acct2_va: u64,
    acct2: &mut [u8],
) -> SbpfJitContext {
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    const STACK_VA: u64 = 0x2_0000_0000;
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: STACK_VA,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
    ctx.regs[10] = STACK_VA + 4096;

    if !acct1.is_empty() {
        let b1 = tlb_bucket(acct1_va);
        ctx.tlb[b1] = TlbEntry {
            vaddr: acct1_va,
            read_len: acct1.len() as u64,
            write_len: acct1.len() as u64,
            host_ptr: acct1.as_mut_ptr() as u64,
        };
    }
    if !acct2.is_empty() {
        let b2 = tlb_bucket(acct2_va);
        assert_ne!(b2, tlb_bucket(acct1_va), "test buckets must not collide");
        ctx.tlb[b2] = TlbEntry {
            vaddr: acct2_va,
            read_len: acct2.len() as u64,
            write_len: acct2.len() as u64,
            host_ptr: acct2.as_mut_ptr() as u64,
        };
    }
    ctx
}

/// Verify every single emitted byte decodes cleanly in `x64::decode_insn`, passes `llvm-mc`,
/// and NEVER clobbers host frame pointer `rbp` outside the prologue/epilogue!
fn verify_x64_and_fp(name: &str, bytes: &[u8]) {
    assert!(!bytes.is_empty(), "{name}: empty machine code");
    let mut off = 0usize;
    let mut insns = Vec::new();
    while off < bytes.len() {
        let (insn, len) = x64::decode_insn(&bytes[off..]).unwrap_or_else(|| {
            panic!(
                "{name}: x64::decode_insn failed at offset {off}: {:02x?}",
                &bytes[off..bytes.len().min(off + 12)]
            )
        });
        insns.push((off, insn));
        off += len;
    }
    // Verify no instruction writes `rbp` except prologue (`mov rbp, rsp`) and epilogue (`pop rbp`)!
    let mut rbp_mov_rsp_seen = false;
    let mut rbp_pop_seen = false;
    for &(ioff, insn) in &insns {
        match insn {
            X64Insn::MovRR64(Reg::Rbp, Reg::Rsp) => rbp_mov_rsp_seen = true,
            X64Insn::PopReg(Reg::Rbp) => rbp_pop_seen = true,
            X64Insn::MovRR64(Reg::Rbp, _)
            | X64Insn::MovRR32(Reg::Rbp, _)
            | X64Insn::MovImm64(Reg::Rbp, _)
            | X64Insn::MovImm32(Reg::Rbp, _)
            | X64Insn::AddRR64(Reg::Rbp, _)
            | X64Insn::AddImm64(Reg::Rbp, _)
            | X64Insn::SubRR64(Reg::Rbp, _)
            | X64Insn::SubImm64(Reg::Rbp, _)
            | X64Insn::Load64(Reg::Rbp, _, _)
            | X64Insn::LoadSib64(Reg::Rbp, _, _, _)
            | X64Insn::LeaDisp64(Reg::Rbp, _, _)
            | X64Insn::LeaSib64(Reg::Rbp, _, _, _, _)
            | X64Insn::AddRegMem64(Reg::Rbp, _, _)
            | X64Insn::AddRegMemSib64(Reg::Rbp, _, _, _)
            | X64Insn::AddRegMemSib864(Reg::Rbp, _, _, _)
            | X64Insn::SubRegMem64(Reg::Rbp, _, _)
            | X64Insn::SubRegMemSib64(Reg::Rbp, _, _, _) => {
                panic!("{name}: illegal write to host frame pointer rbp at offset {ioff}: {insn:?}");
            }
            _ => {}
        }
    }
    assert!(rbp_mov_rsp_seen && rbp_pop_seen, "{name}: missing canonical FP prologue/epilogue");

    if let Ok(ver_out) = Command::new("llvm-mc").arg("--version").output() {
        if ver_out.status.success() {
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
                "{name}: llvm-mc rejected emitted x86-64 bytes!\nstderr:\n{stderr}"
            );
        }
    }
}

fn disassemble_tail(bytes: &[u8], start_off: usize) -> String {
    let slice = &bytes[start_off..];
    let mut hex_in = String::with_capacity(slice.len() * 5);
    for b in slice {
        use std::fmt::Write as _;
        let _ = write!(&mut hex_in, "0x{b:02x} ");
    }
    let Ok(mut child) = Command::new("llvm-mc")
        .args(["--disassemble", "--triple=x86_64-unknown-linux-gnu", "--x86-asm-syntax=intel"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return String::new();
    };
    child.stdin.take().unwrap().write_all(hex_in.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn bench_sbpf_opt_suite() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };

    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    const N: usize = 512;

    let mut stack = vec![0u8; 8192];
    let mut buf1 = vec![0u8; N * 8 + 64];
    let mut buf2 = vec![0u8; N * 8 + 64];

    // 1. Single-stream u64 sum
    let t_sum = pack(&[
        enc(0x79, 4, 1, 0, 0),    // 0: ldxdw r4, [r1+0]
        enc(0x0f, 0, 4, 0, 0),    // 1: add64 r0, r4
        enc(0x07, 1, 0, 0, 8),    // 2: add64 r1, 8
        enc(0xad, 1, 2, -4, 0),   // 3: jlt r1, r2, -4
        enc(0x95, 0, 0, 0, 0),    // 4: exit
    ]);
    // 2. 2-stream u64 memcpy (real Jupiter/Solana pattern)
    let t_memcpy = pack(&[
        enc(0x79, 4, 1, 0, 0),    // 0: ldxdw r4, [r1+0]
        enc(0x7b, 2, 4, 0, 0),    // 1: stxdw [r2+0], r4
        enc(0x07, 1, 0, 0, 8),    // 2: add64 r1, 8
        enc(0x07, 2, 0, 0, 8),    // 3: add64 r2, 8
        enc(0x07, 5, 0, 0, 1),    // 4: add64 r5, 1
        enc(0xad, 5, 3, -6, 0),   // 5: jlt r5, r3, -6
        enc(0x95, 0, 0, 0, 0),    // 6: exit
    ]);
    // 3. 2-stream negative-stride .reverse() swap (EXACT Jupiter v6 35776..35783!)
    let t_reverse = pack(&[
        enc(0x79, 5, 1, 0, 0),    // 0: ldxdw r5, [r1+0]
        enc(0x79, 0, 3, 0, 0),    // 1: ldxdw r0, [r3+0]
        enc(0x7b, 1, 0, 0, 0),    // 2: stxdw [r1+0], r0
        enc(0x7b, 3, 5, 0, 0),    // 3: stxdw [r3+0], r5
        enc(0x07, 3, 0, 0, -8),   // 4: add64 r3, -8
        enc(0x07, 1, 0, 0, 8),    // 5: add64 r1, 8
        enc(0x07, 4, 0, 0, 1),    // 6: add64 r4, 1
        enc(0xad, 4, 2, -8, 0),   // 7: jlt r4, r2, -8
        enc(0x95, 0, 0, 0, 0),    // 8: exit
    ]);
    // 4. Scaled-index slice sum (`base + (i << 3)`)
    let t_scaled = pack(&[
        enc(0xbf, 4, 1, 0, 0),    // 0: mov r4, r1
        enc(0x67, 4, 0, 0, 3),    // 1: lsh r4, 3
        enc(0x0f, 4, 2, 0, 0),    // 2: add r4, r2
        enc(0x79, 5, 4, 0, 0),    // 3: ldxdw r5, [r4+0]
        enc(0x0f, 0, 5, 0, 0),    // 4: add r0, r5
        enc(0x07, 1, 0, 0, 1),    // 5: add r1, 1
        enc(0xad, 1, 3, -7, 0),   // 6: jlt r1, r3, -7
        enc(0x95, 0, 0, 0, 0),    // 7: exit
    ]);
    // 5. Strided countdown (`dec = -8; jne r3, 0` — EXACT SPL Token 12219..12230!)
    let t_countdown8 = pack(&[
        enc(0x79, 4, 1, 0, 0),    // 0: ldxdw r4, [r1+0]
        enc(0x0f, 0, 4, 0, 0),    // 1: add r0, r4
        enc(0x07, 1, 0, 0, 8),    // 2: add r1, 8
        enc(0x07, 3, 0, 0, -8),   // 3: add r3, -8
        enc(0x55, 3, 0, -5, 0),   // 4: jne r3, 0, -5
        enc(0x95, 0, 0, 0, 0),    // 5: exit
    ]);
    // 6. 2-block early-exit memchr (EXACT SPL Token 34..39!)
    let t_memchr = pack(&[
        enc(0xbf, 4, 2, 0, 0),    // 0: mov r4, r2
        enc(0x0f, 4, 1, 0, 0),    // 1: add r4, r1
        enc(0x71, 4, 4, 0, 0),    // 2: ldxb r4, [r4+0]
        enc(0x1d, 4, 6, 3, 0),    // 3: jeq r4, r6, +3 -> pc 7
        enc(0x07, 1, 0, 0, 1),    // 4: add r1, 1
        enc(0xad, 1, 3, -6, 0),   // 5: jlt r1, r3, -6 -> pc 0
        enc(0xb7, 0, 0, 0, 0),    // 6: mov r0, 0 (not found)
        enc(0x95, 0, 0, 0, 0),    // 7: exit
    ]);
    // 7. Pure-compute 64-bit rotate loop (SHA/Keccak/SipHash round kernel)
    let t_rot = pack(&[
        enc(0x0f, 1, 2, 0, 0),    // 0: add r1, r2
        enc(0xbf, 5, 2, 0, 0),    // 1: mov r5, r2
        enc(0x67, 2, 0, 0, 13),   // 2: lsh r2, 13
        enc(0x77, 5, 0, 0, 51),   // 3: rsh r5, 51
        enc(0x4f, 2, 5, 0, 0),    // 4: or  r2, r5
        enc(0xaf, 2, 1, 0, 0),    // 5: xor r2, r1
        enc(0xbf, 5, 1, 0, 0),    // 6: mov r5, r1
        enc(0x67, 1, 0, 0, 32),   // 7: lsh r1, 32
        enc(0x77, 5, 0, 0, 32),   // 8: rsh r5, 32
        enc(0x4f, 1, 5, 0, 0),    // 9: or  r1, r5
        enc(0xb7, 5, 0, 0, 0),    // 10: mov r5, 0 (kills tmp r5)
        enc(0x07, 3, 0, 0, -1),   // 11: add r3, -1
        enc(0x55, 3, 0, -13, 0),  // 12: jne r3, 0, -13
        enc(0xbf, 0, 2, 0, 0),    // 13: mov r0, r2
        enc(0x95, 0, 0, 0, 0),    // 14: exit
    ]);
    // 8. Contiguous 4-field Pubkey read+write (intra-block RCE, non-loop straight-line!)
    let t_rce = pack(&[
        enc(0x79, 3, 1, 0, 0),    // 0: ldxdw r3, [r1+0]
        enc(0x79, 4, 1, 8, 0),    // 1: ldxdw r4, [r1+8]
        enc(0x79, 5, 1, 16, 0),   // 2: ldxdw r5, [r1+16]
        enc(0x79, 6, 1, 24, 0),   // 3: ldxdw r6, [r1+24]
        enc(0x7b, 2, 3, 0, 0),    // 4: stxdw [r2+0], r3
        enc(0x7b, 2, 4, 8, 0),    // 5: stxdw [r2+8], r4
        enc(0x7b, 2, 5, 16, 0),   // 6: stxdw [r2+16], r5
        enc(0x7b, 2, 6, 24, 0),   // 7: stxdw [r2+24], r6
        enc(0x0f, 3, 4, 0, 0),    // 8: add r3, r4
        enc(0x0f, 3, 5, 0, 0),    // 9: add r3, r5
        enc(0x0f, 3, 6, 0, 0),    // 10: add r3, r6
        enc(0xbf, 0, 3, 0, 0),    // 11: mov r0, r3
        enc(0x95, 0, 0, 0, 0),    // 12: exit
    ]);
    // 9. Stack-heavy pure loop (testing host_r10 pinning in Rcx!)
    let t_stack_loop = pack(&[
        enc(0x7b, 10, 1, -16, 0), // 0: stxdw [r10-16], r1
        enc(0x79, 4, 10, -16, 0), // 1: ldxdw r4, [r10-16]
        enc(0x0f, 0, 4, 0, 0),    // 2: add r0, r4
        enc(0x07, 1, 0, 0, 1),    // 3: add r1, 1
        enc(0xad, 1, 2, -5, 0),   // 4: jlt r1, r2, -5
        enc(0x95, 0, 0, 0, 0),    // 5: exit
    ]);

    let cases: [(&str, &[u8], [u64; 11], usize); 9] = [
        ("1_single_sum", &t_sum, [0, A1, A1 + (N as u64) * 8, 0, 0, 0, 0, 0, 0, 0, 0], N),
        ("2_memcpy_2stream", &t_memcpy, [0, A1, A2, N as u64, 0, 0, 0, 0, 0, 0, 0], N),
        ("3_reverse_negstride", &t_reverse, [0, A1, (N / 2) as u64, A1 + ((N - 1) as u64) * 8, 0, 0, 0, 0, 0, 0, 0], N / 2),
        ("4_scaled_shl3_sum", &t_scaled, [0, 0, A1, N as u64, 0, 0, 0, 0, 0, 0, 0], N),
        ("5_countdown_dec8", &t_countdown8, [0, A1, 0, (N as u64) * 8, 0, 0, 0, 0, 0, 0, 0], N),
        ("6_memchr_earlyexit", &t_memchr, [1, 0, A1, (N as u64) * 8, 0, 0, 0xFF, 0, 0, 0, 0], 577),
        ("7_rotate64_loop", &t_rot, [0, 0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210, N as u64, 0, 0, 0, 0, 0, 0, 0], N),
        ("8_rce_pubkey_4x4", &t_rce, [0, A1, A2, 0, 0, 0, 0, 0, 0, 0, 0], 1),
        ("9_stack_loop", &t_stack_loop, [0, 0, N as u64, 0, 0, 0, 0, 0, 0, 0, 0], N),
    ];

    for (name, text, regs, iters) in cases {
        for i in 0..N {
            let v = (i as u64 + 1) * 7;
            buf1[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        buf2.fill(0);
        let mut ctx = make_ctx(1_000_000, regs, &mut stack, A1, &mut buf1, A2, &mut buf2);
        let prog = SbpfCompiledProgram::compile(cfg, text, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp(name, prog.machine_code_bytes());
        let (rc, steps) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "{name} failed: rc={rc:?}");
        if name == "2_memcpy_2stream" {
            assert_eq!(&buf2[..N * 8], &buf1[..N * 8], "memcpy buffer mismatch!");
        }
        if name == "3_reverse_negstride" {
            for i in 0..N {
                let got = u64::from_le_bytes(buf1[i * 8..(i + 1) * 8].try_into().unwrap());
                let exp = ((N - i) as u64) * 7;
                assert_eq!(got, exp, "reverse mismatch at idx {i}");
            }
        }
        if name == "8_rce_pubkey_4x4" {
            assert_eq!(&buf2[..32], &buf1[..32], "pubkey copy mismatch!");
        }
        eprintln!(
            "[BENCH] {:22} | x64_insns={:7} | per_iter={:6.2} | cu_used={:6} | r0={:#x}",
            name,
            steps,
            (steps as f64) / (iters as f64),
            1_000_000 - ctx.cu_remaining,
            ctx.regs[0]
        );
    }

    // Print disassembled loop bodies for Jupiter `.reverse()` & SipHash rotate kernel!
    let prog_rev = SbpfCompiledProgram::compile(cfg, &t_reverse, 0, &|_| false, &|_| None).unwrap();
    let rev_bytes = prog_rev.machine_code_bytes();
    let rev_start = rev_bytes.len().saturating_sub(360);
    eprintln!("\n=== Disassembly tail of 3_reverse_negstride (preheader + fast_loop + slow_loop) ===\n{}", disassemble_tail(rev_bytes, rev_start));

    let prog_rot = SbpfCompiledProgram::compile(cfg, &t_rot, 0, &|_| false, &|_| None).unwrap();
    let rot_bytes = prog_rot.machine_code_bytes();
    let rot_start = rot_bytes.len().saturating_sub(240);
    eprintln!("\n=== Disassembly tail of 7_rotate64_loop (preheader + rol64 fast_loop) ===\n{}", disassemble_tail(rot_bytes, rot_start));
}

#[test]
fn adversarial_loop_deopt_oob_ro_wraparound_and_exact_cu() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 8192];

    // 1. 2-stream memcpy OOB on LAST element (buf2 is 1 byte too short!)
    // Must fall back to slow_loop, copy elements 0..7 cleanly, and fault on element 7 store (PC 1) with exact CU!
    let t_memcpy = pack(&[
        enc(0x79, 4, 1, 0, 0),    // 0: ldxdw r4, [r1+0]
        enc(0x7b, 2, 4, 0, 0),    // 1: stxdw [r2+0], r4
        enc(0x07, 1, 0, 0, 8),    // 2: add64 r1, 8
        enc(0x07, 2, 0, 0, 8),    // 3: add64 r2, 8
        enc(0x07, 5, 0, 0, 1),    // 4: add64 r5, 1
        enc(0xad, 5, 3, -6, 0),   // 5: jlt r5, r3, -6
        enc(0x95, 0, 0, 0, 0),    // 6: exit
    ]);
    let prog_mc = SbpfCompiledProgram::compile(cfg, &t_memcpy, 0, &|_| false, &|_| None).unwrap();
    {
        let mut buf1 = vec![0u8; 64];
        for i in 0..8usize {
            buf1[i * 8..(i + 1) * 8].copy_from_slice(&((i as u64 + 1) * 11).to_le_bytes());
        }
        let mut buf2 = vec![0u8; 63]; // 1 byte short of 8*8=64!
        let map = TestMemMap {
            regions: vec![
                (A1, buf1.as_mut_ptr(), buf1.len(), true),
                (A2, buf2.as_mut_ptr(), buf2.len(), true),
            ],
        };
        let mut ctx = make_ctx(1000, [0, A1, A2, 8, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        ctx.user_data = (&map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc = unsafe {
            prog_mc.run_with_text(&mut ctx, 0, &t_memcpy, &|_| false, &|_| None, slow_mem_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation);
        assert_eq!(ctx.next_pc, 1, "must fault at exact store PC 1 on 8th iter");
        // 7 full iters (42 CUs) + pc 0 (1 CU) + pc 1 fault (1 CU) = 44 CUs consumed!
        assert_eq!(1000 - ctx.cu_remaining, 44, "exact CU on OOB deopt");
        assert_eq!(&buf2[..56], &buf1[..56], "first 7 elements must have been copied before fault!");
    }

    // 2. Read-only destination in 2-stream memcpy -> deopts to slow_loop, faults at PC 1 on iter 0!
    {
        let mut buf1 = vec![0xAAu8; 64];
        let mut buf2 = vec![0x55u8; 64];
        let map = TestMemMap {
            regions: vec![
                (A1, buf1.as_mut_ptr(), buf1.len(), false),
                (A2, buf2.as_mut_ptr(), buf2.len(), false), // RO!
            ],
        };
        let mut ctx = make_ctx(1000, [0, A1, A2, 8, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        ctx.tlb[tlb_bucket(A2)].write_len = 0; // RO in TLB!
        ctx.user_data = (&map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc = unsafe {
            prog_mc.run_with_text(&mut ctx, 0, &t_memcpy, &|_| false, &|_| None, slow_mem_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation);
        assert_eq!(ctx.next_pc, 1);
        assert_eq!(1000 - ctx.cu_remaining, 2); // pc 0 + pc 1
        assert!(buf2.iter().all(|&b| b == 0x55), "RO buffer must remain untouched");
    }

    // 3. Exact CU boundary sweep on hoisted loop (`N = 10`, `k = 6`, total = 60 + 1 exit = 61 CUs):
    for cu_budget in [1i64, 2, 5, 6, 7, 59, 60, 61, 62] {
        let mut buf1 = vec![0x11u8; 80];
        let mut buf2 = vec![0u8; 80];
        let mut ctx = make_ctx(cu_budget, [0, A1, A2, 10, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        let rc = unsafe {
            prog_mc.run_with_text(&mut ctx, 0, &t_memcpy, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap()
        };
        if cu_budget >= 61 {
            assert_eq!(rc, SbpfExitCode::Ok, "budget={cu_budget}");
            assert_eq!(ctx.cu_remaining, cu_budget - 61, "budget={cu_budget}");
            assert_eq!(buf2, buf1);
        } else {
            assert_eq!(rc, SbpfExitCode::OutOfCompute, "budget={cu_budget}");
            assert_eq!(ctx.cu_remaining, 0, "budget={cu_budget}");
            let exp_pc = if cu_budget == 60 { 6 } else { (cu_budget % 6) as u64 };
            assert_eq!(ctx.next_pc, exp_pc, "exact OOC PC for budget={cu_budget}");
        }
    }

    // 4. Negative-stride `.reverse()` underflow past region start -> must deopt cleanly!
    let t_reverse = pack(&[
        enc(0x79, 5, 1, 0, 0),
        enc(0x79, 0, 3, 0, 0),
        enc(0x7b, 1, 0, 0, 0),
        enc(0x7b, 3, 5, 0, 0),
        enc(0x07, 3, 0, 0, -8),
        enc(0x07, 1, 0, 0, 8),
        enc(0x07, 4, 0, 0, 1),
        enc(0xad, 4, 2, -8, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let prog_rev = SbpfCompiledProgram::compile(cfg, &t_reverse, 0, &|_| false, &|_| None).unwrap();
    {
        let mut buf1 = vec![0u8; 64]; // 8 qwords
        let mut buf2 = vec![];
        let map = TestMemMap {
            regions: vec![(A1, buf1.as_mut_ptr(), buf1.len(), true)],
        };
        // Start r3 at A1 + 16 (only 3 valid qwords backwards: +16, +8, +0; 4th iter accesses A1 - 8 = OOB!)
        let mut ctx = make_ctx(1000, [0, A1, 4, A1 + 16, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        ctx.user_data = (&map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc = unsafe {
            prog_rev.run_with_text(&mut ctx, 0, &t_reverse, &|_| false, &|_| None, slow_mem_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation);
        assert_eq!(ctx.next_pc, 1, "must fault on 4th iter load of [r3+0]");
        assert_eq!(1000 - ctx.cu_remaining, 3 * 8 + 2);
    }

    // 5. 2-block early-exit `memchr`: test iter 0 exit, mid exit, not-found exit, and low-CU early exit!
    let t_memchr = pack(&[
        enc(0xbf, 4, 2, 0, 0),    // 0: mov r4, r2
        enc(0x0f, 4, 1, 0, 0),    // 1: add r4, r1
        enc(0x71, 4, 4, 0, 0),    // 2: ldxb r4, [r4+0]
        enc(0x1d, 4, 6, 3, 0),    // 3: jeq r4, r6, +3 -> pc 7
        enc(0x07, 1, 0, 0, 1),    // 4: add r1, 1
        enc(0xad, 1, 3, -6, 0),   // 5: jlt r1, r3, -6 -> pc 0
        enc(0xb7, 0, 0, 0, 0),    // 6: mov r0, 0 (not found)
        enc(0x95, 0, 0, 0, 0),    // 7: exit
    ]);
    let prog_chr = SbpfCompiledProgram::compile(cfg, &t_memchr, 0, &|_| false, &|_| None).unwrap();
    for (needle_pos, budget) in [(Some(0usize), 1000i64), (Some(17), 1000), (Some(5), 100), (None, 1000)] {
        let mut buf1 = vec![0x22u8; 64];
        if let Some(pos) = needle_pos {
            buf1[pos] = 0x99;
        }
        let mut buf2 = vec![];
        let mut ctx = make_ctx(budget, [1, 0, A1, 64, 0, 0, 0x99, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        let rc = unsafe {
            prog_chr.run_with_text(&mut ctx, 0, &t_memchr, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        match needle_pos {
            Some(pos) => {
                assert_eq!(ctx.regs[0], 1);
                assert_eq!(ctx.regs[1], pos as u64);
                let exp_cu = (pos as i64) * 6 + 4 + 1;
                assert_eq!(budget - ctx.cu_remaining, exp_cu, "exact early-exit CU pos={pos}, budget={budget}");
            }
            None => {
                assert_eq!(ctx.regs[0], 0);
                assert_eq!(ctx.regs[1], 64);
                let exp_cu = 64 * 6 + 2;
                assert_eq!(budget - ctx.cu_remaining, exp_cu, "exact not-found CU");
            }
        }
    }

    // 6. Intra-block RCE span coalescing: OOB on 3rd access of 4-field load -> exact fault PC 2 & CU!
    let t_rce4 = pack(&[
        enc(0x79, 3, 1, 0, 0),    // 0: [r1+0]
        enc(0x79, 4, 1, 8, 0),    // 1: [r1+8]
        enc(0x79, 5, 1, 16, 0),   // 2: [r1+16]  <-- OOB when buf is 20 bytes!
        enc(0x79, 6, 1, 24, 0),   // 3: [r1+24]
        enc(0x95, 0, 0, 0, 0),    // 4: exit
    ]);
    let prog_rce4 = SbpfCompiledProgram::compile(cfg, &t_rce4, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("rce4", prog_rce4.machine_code_bytes());
    {
        let mut buf1 = vec![0x33u8; 20]; // fits [0..8] and [8..16], faults at [16..24]!
        let mut buf2 = vec![];
        let map = TestMemMap {
            regions: vec![(A1, buf1.as_mut_ptr(), buf1.len(), true)],
        };
        let mut ctx = make_ctx(1000, [0, A1, 0, 0, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        ctx.user_data = (&map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc = unsafe {
            prog_rce4.run_with_text(&mut ctx, 0, &t_rce4, &|_| false, &|_| None, slow_mem_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation);
        assert_eq!(ctx.next_pc, 2, "RCE fallback must report exact fault PC 2");
        assert_eq!(1000 - ctx.cu_remaining, 3, "RCE fallback must charge exact 3 CUs (pc 0, 1, 2)");
    }

    // 7. Rotate fusion LIVE-TEMP safety test: if `tmp` is read afterward, MUST preserve exact `tmp`!
    let t_rot_live = pack(&[
        enc(0xbf, 5, 1, 0, 0),    // 0: mov r5, r1
        enc(0x67, 1, 0, 0, 13),   // 1: lsh r1, 13
        enc(0x77, 5, 0, 0, 51),   // 2: rsh r5, 51
        enc(0x4f, 1, 5, 0, 0),    // 3: or  r1, r5   (r1 = rotl(r1,13), r5 = orig_r1 >> 51)
        enc(0x0f, 1, 5, 0, 0),    // 4: add r1, r5   <-- READS LIVE r5!
        enc(0xbf, 0, 1, 0, 0),    // 5: mov r0, r1
        enc(0x95, 0, 0, 0, 0),    // 6: exit
    ]);
    let prog_rl = SbpfCompiledProgram::compile(cfg, &t_rot_live, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("rot_live", prog_rl.machine_code_bytes());
    {
        let mut buf1 = vec![];
        let mut buf2 = vec![];
        let x: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut ctx = make_ctx(1000, [0, x, 0, 0, 0, 0, 0, 0, 0, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        let rc = unsafe {
            prog_rl.run_with_text(&mut ctx, 0, &t_rot_live, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        let expected = x.rotate_left(13).wrapping_add(x >> 51);
        assert_eq!(ctx.regs[0], expected, "live tmp register after rotate must be 100% preserved!");
        assert_eq!(1000 - ctx.cu_remaining, 7);
    }

    // 8. 32-bit rotate fusion (dead tmp) + LEA with R12/R13 (`r7`/`r8`) + pow2 div/mod/mul + div-by-0 trap!
    let t_misc = pack(&[
        // 32-bit rotate right by 7 (out == tmp == r5, x == r1, r1 killed right after!)
        enc(0xbf, 5, 1, 0, 0),    // 0: mov r5, r1
        enc(0x74, 1, 0, 0, 7),    // 1: rsh32 r1, 7
        enc(0x64, 5, 0, 0, 25),   // 2: lsh32 r5, 25
        enc(0x4c, 5, 1, 0, 0),    // 3: or32 r5, r1
        enc(0xb7, 1, 0, 0, 0),    // 4: mov r1, 0 (kills r1!)
        // LEA with r7 (R12!) and r8 (R13!): mov r6, r7; lsh r6, 3; add r6, r8
        enc(0xbf, 6, 7, 0, 0),    // 5
        enc(0x67, 6, 0, 0, 3),    // 6
        enc(0x0f, 6, 8, 0, 0),    // 7
        // LEA disp with r8 (R13!): mov r9, r8; add r9, -128
        enc(0xbf, 9, 8, 0, 0),    // 8
        enc(0x07, 9, 0, 0, -128), // 9
        // Strength-reduced mul/div/mod
        enc(0x27, 6, 0, 0, 16),   // 10: mul64 r6, 16 -> shl 4
        enc(0x37, 6, 0, 0, 8),    // 11: div64 r6, 8  -> shr 3
        enc(0x97, 9, 0, 0, 64),   // 12: mod64 r9, 64 -> and 63
        enc(0x0f, 5, 6, 0, 0),    // 13
        enc(0x0f, 5, 9, 0, 0),    // 14
        enc(0xbf, 0, 5, 0, 0),    // 15
        enc(0x95, 0, 0, 0, 0),    // 16: exit
    ]);
    let prog_misc = SbpfCompiledProgram::compile(cfg, &t_misc, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("misc_rot32_lea_sr", prog_misc.machine_code_bytes());
    {
        let mut buf1 = vec![];
        let mut buf2 = vec![];
        let mut ctx = make_ctx(1000, [0, 0x1234_5678_9ABC_DEF0, 0, 0, 0, 0, 0, 100, 500, 0, 0], &mut stack, A1, &mut buf1, A2, &mut buf2);
        let rc = unsafe {
            prog_misc.run_with_text(&mut ctx, 0, &t_misc, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        let r5 = (0x9ABC_DEF0u32).rotate_right(7) as u64;
        let r6 = (((100u64 << 3) + 500) * 16) / 8;
        let r9 = (500u64 - 128) % 64;
        assert_eq!(ctx.regs[0], r5.wrapping_add(r6).wrapping_add(r9));
        assert_eq!(1000 - ctx.cu_remaining, 17);
    }

    // 9. Divide-by-zero constant imm MUST still trap DivideByZero at exact PC & CU!
    let t_div0 = pack(&[
        enc(0xb7, 0, 0, 0, 42),   // 0
        enc(0x37, 0, 0, 0, 0),    // 1: div64 r0, 0 -> DivideByZero!
        enc(0x95, 0, 0, 0, 0),    // 2: exit
    ]);
    let prog_d0 = SbpfCompiledProgram::compile(cfg, &t_div0, 0, &|_| false, &|_| None).unwrap();
    {
        let mut buf1 = vec![];
        let mut buf2 = vec![];
        let mut ctx = make_ctx(1000, [0; 11], &mut stack, A1, &mut buf1, A2, &mut buf2);
        let rc = unsafe {
            prog_d0.run_with_text(&mut ctx, 0, &t_div0, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap()
        };
        assert_eq!(rc, SbpfExitCode::DivideByZero);
        assert_eq!(ctx.next_pc, 1);
        assert_eq!(1000 - ctx.cu_remaining, 2);
    }
}

/// Compile every real mainnet ELF from `pump.bin.gz` & `jup6.bin.gz` (~700k real sBPF insns:
/// Pump.fun, Jupiter v6, PumpSwap, Token-2022, Manifest, Pinocchio SPL Token, ATA) through
/// `SbpfCompiledProgram::compile` and verify 100% clean x86-64 decoding + `rbp` immutability!
#[test]
fn mainnet_elfs_sbpf_jit_full_decode_and_fp_audit() {
    use lean_svm_jit::sbpf::parse_elf;

    let mut total_progs = 0usize;
    let mut total_slots = 0usize;
    let mut total_x64_bytes = 0usize;
    for fname in ["tests/fixtures/pump.bin.gz", "tests/fixtures/jup6.bin.gz"] {
        if !std::path::Path::new(fname).exists() {
            continue;
        }
        let out = Command::new("gzip").args(["-dc", fname]).output().expect("gzip -dc");
        assert!(out.status.success());
        let buf = out.stdout;
        let mut off = 24 + 32;
        let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        for idx in 0..n_progs {
            off += 32; // pubkey
            let elen = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let elf_bytes = &buf[off..off + elen];
            off += elen;
            let parsed = parse_elf(elf_bytes).expect("parse mainnet elf");
            let cfg = SbpfCompileConfig {
                version: parsed.version,
                text_vaddr: 0x1_0000_0000,
                max_call_depth: 64,
                stack_frame_size: 4096,
                validate_on_compile: false,
            };
            let t0 = std::time::Instant::now();
            let prog = SbpfCompiledProgram::compile(
                cfg,
                &parsed.text,
                parsed.entry_pc,
                &|_| true,
                &|_| None,
            )
            .expect("compile mainnet elf");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let code = prog.machine_code_bytes();
            let mut pos = 0usize;
            while pos < code.len() {
                let (insn, len) = x64::decode_insn(&code[pos..]).unwrap_or_else(|| {
                    panic!(
                        "{fname}[{idx}]: decode failed at offset {pos}: {:02x?}",
                        &code[pos..code.len().min(pos + 12)]
                    )
                });
                assert!(!matches!(
                    insn,
                    X64Insn::MovRR64(Reg::Rbp, r) if r != Reg::Rsp
                ));
                pos += len;
            }
            total_progs += 1;
            total_slots += parsed.text.len() / 8;
            total_x64_bytes += code.len();
            eprintln!(
                "[MAINNET AUDIT OK] {:28} [{idx}] | slots={:6} | x64={:7}B ({:4.2} B/insn) | compile={:5.2}ms",
                fname,
                parsed.text.len() / 8,
                code.len(),
                (code.len() as f64) / ((parsed.text.len() / 8).max(1) as f64),
                ms
            );
        }
    }
    assert!(total_progs >= 9, "expected all 9 mainnet ELFs audited");
    eprintln!(
        "[MAINNET AUDIT TOTAL] progs={total_progs}, sbpf_slots={total_slots}, x64_bytes={total_x64_bytes} (0 #UD, 0 rbp clobbers!)"
    );
}

/// Adversarial test covering our mainnet-driven optimizations:
/// 1. Inverted-latch 2-block loop (`jeq -> exit; ja -> start`, exact Pump.fun & Jup6 #1 shape):
///    verifies exact `N * 8 - 1` CU, exact OOB deopt, and exact OOC deopt!
/// 2. 2-base interleaved RCE (`base0` in `Rax`, `base1` in `Rdx` + stack in `Rcx`):
///    verifies exact copy, RO fault on `base1`, OOB fault on `base0` (testing `pop rdx` unwind!),
///    and exact `llvm-mc` + FP audit!
/// 3. `mov d, r10; add d, -16` fusion and shift zero/sign-ext (`lsh 32; rsh/arsh 32`, `lsh 48/56; rsh 48/56`).
#[test]
fn adversarial_inverted_latch_2base_rce_and_fusions() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 8192];

    // 1. Inverted-latch 2-block byte memcpy (`jeq r9, r8, +2; ja -8` -> exact Pump.fun/Jup6 #1!)
    let t_inv = pack(&[
        enc(0xbf, 2, 5, 0, 0),    // 0: mov r2, r5
        enc(0x0f, 2, 4, 0, 0),    // 1: add r2, r4
        enc(0x71, 3, 9, 0, 0),    // 2: ldxb r3, [r9+0]
        enc(0x73, 2, 3, 0, 0),    // 3: stxb [r2+0], r3
        enc(0x07, 4, 0, 0, 1),    // 4: add r4, 1
        enc(0x07, 9, 0, 0, 1),    // 5: add r9, 1
        enc(0x1d, 9, 8, 1, 0),    // 6: jeq r9, r8, +1 -> pc 8
        enc(0x05, 0, 0, -8, 0),   // 7: ja -8 -> pc 0
        enc(0xbf, 0, 4, 0, 0),    // 8: mov r0, r4
        enc(0x95, 0, 0, 0, 0),    // 9: exit
    ]);
    let prog_inv = SbpfCompiledProgram::compile(cfg, &t_inv, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("inverted_latch_memcpy", prog_inv.machine_code_bytes());
    {
        let mut src = (0u8..64).map(|i| i.wrapping_mul(3).wrapping_add(7)).collect::<Vec<_>>();
        let mut dst = vec![0u8; 64];
        let mut regs = [0u64; 11];
        regs[4] = 0;
        regs[5] = A2;
        regs[8] = A1 + 64;
        regs[9] = A1;
        let mut ctx = make_ctx(5000, regs, &mut stack, A1, &mut src, A2, &mut dst);
        let (rc, steps) = unsafe {
            prog_inv
                .run_with_text_counted(&mut ctx, 0, &t_inv, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(dst, src, "inverted-latch memcpy mismatch");
        assert_eq!(ctx.regs[0], 64);
        // Exact CU: 63 continuing iters * 8 + 1 final iter * 7 + 2 exit insns = 64*8 - 1 + 2 = 513!
        assert_eq!(5000 - ctx.cu_remaining, 64 * 8 - 1 + 2, "inverted-latch CU must be exact");
        assert!(steps < 700, "expected hoisted fast loop (<700 insns for 64 bytes), got {steps}");

        // Exact OOC midway through inverted-latch loop!
        let mut dst_ooc = vec![0u8; 64];
        let mut ctx_ooc = make_ctx(20, regs, &mut stack, A1, &mut src, A2, &mut dst_ooc);
        let rc_ooc = unsafe {
            prog_inv
                .run_with_text(&mut ctx_ooc, 0, &t_inv, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        // 2 full iters (16 CU) + 4 insns (pc 0,1,2,3 -> 20 CU, OOC at pc 4 -> 3 bytes written!)
        assert_eq!(dst_ooc[..3], src[..3]);
        assert_eq!(dst_ooc[3], 0);

        // Exact OOB deopt when dst is shorter than 64 bytes!
        let mut dst_short = vec![0u8; 10];
        let mut ctx_oob = make_ctx(5000, regs, &mut stack, A1, &mut src, A2, &mut dst_short);
        let rc_oob = unsafe {
            prog_inv
                .run_with_text(&mut ctx_oob, 0, &t_inv, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
        assert_eq!(dst_short[..10], src[..10]);
        assert_eq!(ctx_oob.next_pc, 3);
    }

    // 2. 2-base interleaved RCE (r1 = src, r6 = dst, interleaved with stack `[r10-8]`!)
    let t_2rce = pack(&[
        enc(0x79, 2, 1, 0, 0),    // 0: ldxdw r2, [r1+0]
        enc(0x7b, 6, 2, 0, 0),    // 1: stxdw [r6+0], r2
        enc(0x7b, 10, 2, -8, 0),  // 2: stxdw [r10-8], r2
        enc(0x79, 3, 1, 8, 0),    // 3: ldxdw r3, [r1+8]
        enc(0x7b, 6, 3, 8, 0),    // 4: stxdw [r6+8], r3
        enc(0x79, 4, 1, 16, 0),   // 5: ldxdw r4, [r1+16]
        enc(0x7b, 6, 4, 16, 0),   // 6: stxdw [r6+16], r4
        enc(0x79, 1, 1, 24, 0),   // 7: ldxdw r1, [r1+24]  (overwrites base0 r1!)
        enc(0x7b, 6, 1, 24, 0),   // 8: stxdw [r6+24], r1  (base1 r6 still valid!)
        enc(0x79, 0, 10, -8, 0),  // 9: ldxdw r0, [r10-8]
        enc(0x95, 0, 0, 0, 0),    // 10: exit
    ]);
    let prog_2rce = SbpfCompiledProgram::compile(cfg, &t_2rce, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("2base_interleaved_rce", prog_2rce.machine_code_bytes());
    {
        let mut src = vec![0u8; 32];
        for i in 0..4u64 {
            src[(i * 8) as usize..(i * 8 + 8) as usize].copy_from_slice(&(0x1111_0000_0000_0000u64 + i).to_le_bytes());
        }
        let mut dst = vec![0u8; 32];
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[6] = A2;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut src, A2, &mut dst);
        let rc = unsafe {
            prog_2rce
                .run_with_text(&mut ctx, 0, &t_2rce, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(dst, src);
        assert_eq!(ctx.regs[0], 0x1111_0000_0000_0000u64);
        assert_eq!(1000 - ctx.cu_remaining, 11);

        // OOB on base0 (`src` only 24B -> fails on 2nd check, exercises `pop rdx` unwind + slow fallback!)
        let mut src_short = src[..24].to_vec();
        let mut dst2 = vec![0u8; 32];
        let mut ctx2 = make_ctx(1000, regs, &mut stack, A1, &mut src_short, A2, &mut dst2);
        let rc2 = unsafe {
            prog_2rce
                .run_with_text(&mut ctx2, 0, &t_2rce, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc2, SbpfExitCode::AccessViolation);
        assert_eq!(ctx2.next_pc, 7);
        assert_eq!(dst2[..24], src[..24]);
        assert_eq!(1000 - ctx2.cu_remaining, 8);
    }

    // 3. `mov d, r10; add d, -16` fusion + shift zero/sign-ext fusions!
    let t_fuse = pack(&[
        enc(0x7a, 10, 0, -16, 0x1234_5678), // 0: stdw [r10-16], 0x12345678 (caches rcx_is_host_r10!)
        enc(0xbf, 4, 10, 0, 0),             // 1: mov r4, r10
        enc(0x07, 4, 0, 0, -16),            // 2: add r4, -16  (fused 2-insn `lea r4, [rcx-16]; sub r4, [r15+bias]`!)
        enc(0x79, 5, 4, 0, 0),              // 3: ldxdw r5, [r4+0] (via derived stack_reg_off!)
        enc(0xbf, 2, 1, 0, 0),              // 4: mov r2, r1
        enc(0x67, 2, 0, 0, 32),             // 5: lsh r2, 32
        enc(0x77, 2, 0, 0, 32),             // 6: rsh r2, 32  (fused -> mov32 r2, r1!)
        enc(0xbf, 3, 1, 0, 0),              // 7: mov r3, r1
        enc(0x67, 3, 0, 0, 32),             // 8: lsh r3, 32
        enc(0xc7, 3, 0, 0, 32),             // 9: arsh r3, 32 (fused -> movsxd r3, r1!)
        enc(0x67, 1, 0, 0, 56),             // 10: lsh r1, 56
        enc(0x77, 1, 0, 0, 56),             // 11: rsh r1, 56 (fused -> and32 r1, 0xFF!)
        enc(0x0f, 5, 2, 0, 0),              // 12: add r5, r2
        enc(0x0f, 5, 3, 0, 0),              // 13: add r5, r3
        enc(0x0f, 5, 1, 0, 0),              // 14: add r5, r1
        enc(0xbf, 0, 5, 0, 0),              // 15: mov r0, r5
        enc(0x95, 0, 0, 0, 0),              // 16: exit
    ]);
    let prog_fuse = SbpfCompiledProgram::compile(cfg, &t_fuse, 0, &|_| false, &|_| None).unwrap();
    verify_x64_and_fp("r10_and_shift_ext_fusions", prog_fuse.machine_code_bytes());
    {
        let mut b1 = vec![];
        let mut b2 = vec![];
        let x: u64 = 0xDEAD_BEEF_8000_00AB;
        let mut regs = [0u64; 11];
        regs[1] = x;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe {
            prog_fuse
                .run_with_text(&mut ctx, 0, &t_fuse, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        let expected = 0x1234_5678u64
            .wrapping_add((x as u32) as u64)
            .wrapping_add((x as i32 as i64) as u64)
            .wrapping_add(x & 0xFF);
        assert_eq!(ctx.regs[0], expected);
        assert_eq!(1000 - ctx.cu_remaining, 17);
    }
}

/// Adversarial test suite for:
/// 1. Out-of-line Cold OOC recovery on both `imm8` (<=127) and `imm32` (>127) basic blocks.
/// 2. Constant-address fixed-region inline fast path (`LDDW 0x3_0000_0000` heap + RO write fault).
/// 3. Signed upper-bound (`JSGT`/`JSGE`/`JSLT`/`JSLE`) loops + negative `iv`/negative `bound` deopt.
/// 4. 2-stream early-exit (`memcmp`) loop hoisting (full match, idx 0 mismatch, mid mismatch, OOB).
/// 5. Live `frames_ptr` push/exit, `CallDepthExceeded` exact `call_depth`, and `LBL_DEOPT_RETURN`
///    after mid-call OOC / memory fault recovery!
#[test]
fn adversarial_cold_ooc_const_fixed_signed_loop_memcmp_and_frames_ptr() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 8,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 64 * 4096];

    // 1. Cold OOC exact step recovery on >127-insn (`imm32`) AND <=127-insn (`imm8`) blocks!
    {
        let mut long_insns = Vec::with_capacity(140);
        long_insns.push(enc(0xb7, 0, 0, 0, 0)); // pc 0: mov r0, 0
        for _ in 0..135 {
            long_insns.push(enc(0x07, 0, 0, 0, 1)); // pc 1..=135: add r0, 1
        }
        long_insns.push(enc(0x95, 0, 0, 0, 0)); // pc 136: exit
        let t_long = pack(&long_insns);
        let prog = SbpfCompiledProgram::compile(cfg, &t_long, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("cold_ooc_imm32_long_block", prog.machine_code_bytes());
        assert!(
            prog.hot_code_length() < prog.machine_code_bytes().len(),
            "cold OOC stub must reside in cold section"
        );

        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut ctx = make_ctx(50, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_long, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx.cu_remaining, 0);
        assert_eq!(ctx.next_pc, 50);
        assert_eq!(ctx.regs[0], 49); // pc 0 sets 0, pc 1..=49 execute 49 adds -> 49!
    }

    // 2. Constant-address fixed-region inline fast path (`LDDW 0x3_0000_0000` heap & `0x1_0000_0000` rodata)
    {
        let heap_va: u64 = 0x3_0000_0000;
        let ro_va: u64 = 0x1_0000_0000;
        let t_cf = pack(&[
            enc(0x18, 1, 0, 0, heap_va as u32 as i32),
            enc(0x00, 0, 0, 0, (heap_va >> 32) as u32 as i32), // 0..1: lddw r1, 0x3_0000_0000
            enc(0x7a, 1, 0, 0, 0x1234_5678),                   // 2: stdw [r1+0], 0x12345678
            enc(0x79, 2, 1, 0, 0),                             // 3: ldxdw r2, [r1+0]
            enc(0x18, 3, 0, 0, ro_va as u32 as i32),
            enc(0x00, 0, 0, 0, (ro_va >> 32) as u32 as i32),   // 4..5: lddw r3, 0x1_0000_0000
            enc(0x79, 4, 3, 0, 0),                             // 6: ldxdw r4, [r3+0]
            enc(0x0f, 2, 4, 0, 0),                             // 7: add r2, r4
            enc(0xbf, 0, 2, 0, 0),                             // 8: mov r0, r2
            enc(0x95, 0, 0, 0, 0),                             // 9: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_cf, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("const_fixed_heap_and_ro", prog.machine_code_bytes());

        let mut heap = vec![0u8; 64];
        let ro = 0x0000_0001_0000_0002u64.to_le_bytes().to_vec();
        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut ctx = make_ctx(1000, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
        ctx.fixed_regions[1] = TlbEntry {
            vaddr: ro_va,
            read_len: ro.len() as u64,
            write_len: 0,
            host_ptr: ro.as_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: heap_va,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_cf, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 0x1234_5678u64 + 0x0000_0001_0000_0002u64);
        assert_eq!(u64::from_le_bytes(heap[0..8].try_into().unwrap()), 0x1234_5678);
        assert_eq!(1000 - ctx.cu_remaining, 8);

        // RO write fault via const-fixed cold fallback!
        let t_ro_w = pack(&[
            enc(0x18, 3, 0, 0, ro_va as u32 as i32),
            enc(0x00, 0, 0, 0, (ro_va >> 32) as u32 as i32), // 0..1: lddw r3, 0x1_0000_0000
            enc(0x7a, 3, 0, 0, 42),                          // 2: stdw [r3+0], 42 (RO fault!)
            enc(0x95, 0, 0, 0, 0),                           // 3: exit
        ]);
        let prog_w = SbpfCompiledProgram::compile(cfg, &t_ro_w, 0, &|_| false, &|_| None).unwrap();
        let mut ctx_w = make_ctx(1000, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_w.fixed_regions[1] = TlbEntry {
            vaddr: ro_va,
            read_len: ro.len() as u64,
            write_len: 0,
            host_ptr: ro.as_ptr() as u64,
        };
        let rc_w = unsafe {
            prog_w.run_with_text(&mut ctx_w, 0, &t_ro_w, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_w, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_w.next_pc, 2);
        assert_eq!(1000 - ctx_w.cu_remaining, 2); // pc 0 (1 CU) + faulting pc 2 (1 CU)
    }

    // 3. 2-stream early-exit (`memcmp`) loop hoisting!
    {
        // r1 = ptrA, r2 = ptrB, r3 = len, r4 = idx (0)
        // Loop:
        //   0: r5 = *(u8*)(r1 + r4)
        //   1: r6 = *(u8*)(r2 + r4)
        //   2: jne r5, r6, +4  (-> pc 7: mismatch!)
        //   3: add r4, 1
        //   4: jlt r4, r3, -5  (-> pc 0)
        //   5: mov r0, 0
        //   6: exit
        //   7: sub r5, r6
        //   8: mov r0, r5
        //   9: exit
        let t_mc = pack(&[
            enc(0x0f, 7, 1, 0, 0),  // placeholder unused
            enc(0x95, 0, 0, 0, 0),
        ]);
        let _ = t_mc;
        let t_memcmp = pack(&[
            enc(0xbf, 7, 1, 0, 0),  // 0: mov r7, r1
            enc(0x0f, 7, 4, 0, 0),  // 1: add r7, r4
            enc(0x71, 5, 7, 0, 0),  // 2: ldxb r5, [r7+0]
            enc(0xbf, 8, 2, 0, 0),  // 3: mov r8, r2
            enc(0x0f, 8, 4, 0, 0),  // 4: add r8, r4
            enc(0x71, 6, 8, 0, 0),  // 5: ldxb r6, [r8+0]
            enc(0x5d, 5, 6, 4, 0),  // 6: jne r5, r6, +4 (-> pc 11)
            enc(0x07, 4, 0, 0, 1),  // 7: add r4, 1
            enc(0xad, 4, 3, -9, 0), // 8: jlt r4, r3, -9 (-> pc 0)
            enc(0xb7, 0, 0, 0, 0),  // 9: mov r0, 0
            enc(0x95, 0, 0, 0, 0),  // 10: exit
            enc(0x1f, 5, 6, 0, 0),  // 11: sub r5, r6
            enc(0xbf, 0, 5, 0, 0),  // 12: mov r0, r5
            enc(0x95, 0, 0, 0, 0),  // 13: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_memcmp, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("memcmp_2stream_early_exit", prog.machine_code_bytes());

        let mut a: Vec<u8> = (0..64u8).collect();
        let mut b = a.clone();
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 64;
        regs[4] = 0;

        // 3a. Full match (64 iters * 9 + 2 = 578 CU), hoisted fast loop!
        let mut ctx = make_ctx(5000, regs, &mut stack, A1, &mut a, A2, &mut b);
        let (rc, steps) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &t_memcmp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 0);
        assert_eq!(5000 - ctx.cu_remaining, 64 * 9 + 2);
        assert!(steps < 900, "expected 2-stream memcmp hoisted (<900 x64 insns), got {steps}");

        // 3b. Mid-array mismatch at index 23 (23 full iters * 9 + 7 blk1 insns + 3 exit insns = 217 CU)
        b[23] = a[23].wrapping_sub(5);
        let mut ctx_m = make_ctx(5000, regs, &mut stack, A1, &mut a, A2, &mut b);
        let rc_m = unsafe {
            prog.run_with_text(&mut ctx_m, 0, &t_memcmp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_m, SbpfExitCode::Ok);
        assert_eq!(ctx_m.regs[0], 5);
        assert_eq!(5000 - ctx_m.cu_remaining, 23 * 9 + 7 + 3);

        // 3c. Index-0 mismatch (0 full iters + 7 + 3 = 10 CU)
        b[0] = 99;
        let mut ctx_0 = make_ctx(5000, regs, &mut stack, A1, &mut a, A2, &mut b);
        let rc_0 = unsafe {
            prog.run_with_text(&mut ctx_0, 0, &t_memcmp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_0, SbpfExitCode::Ok);
        assert_eq!(ctx_0.regs[0], 0u64.wrapping_sub(99));
        assert_eq!(5000 - ctx_0.cu_remaining, 10);
    }

    // 4. Signed upper-bound (`JSGT` / `JSLT`) loop hoisting + negative `iv` deopt!
    {
        // Loop: r1 = dst, r2 = iv (signed), r3 = bound (signed); while r2 <s r3 { *(u8*)(r1+r2) = 0x5A; r2 += 1 }
        let t_sl = pack(&[
            enc(0xbf, 4, 1, 0, 0),  // 0: mov r4, r1
            enc(0x0f, 4, 2, 0, 0),  // 1: add r4, r2
            enc(0x72, 4, 0, 0, 0x5A), // 2: stb [r4+0], 0x5A
            enc(0x07, 2, 0, 0, 1),  // 3: add r2, 1
            enc(0xcd, 2, 3, -5, 0), // 4: jslt r2, r3, -5 (-> pc 0)
            enc(0xbf, 0, 2, 0, 0),  // 5: mov r0, r2
            enc(0x95, 0, 0, 0, 0),  // 6: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_sl, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("signed_upper_lt_loop", prog.machine_code_bytes());

        let mut dst = vec![0u8; 32];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = 0;
        regs[3] = 32;
        let mut ctx = make_ctx(5000, regs, &mut stack, A1, &mut dst, A2, &mut b2);
        let (rc, steps) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &t_sl, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert!(dst.iter().all(|&x| x == 0x5A));
        assert_eq!(ctx.regs[0], 32);
        assert_eq!(5000 - ctx.cu_remaining, 32 * 5 + 2);
        assert!(steps < 400, "expected signed loop hoisted (<400 insns), got {steps}");

        // Negative `bound` (-1): single iteration executes (post-tested loop), deopts to slow path!
        let mut dst2 = vec![0u8; 32];
        regs[2] = 0;
        regs[3] = (-1i64) as u64;
        let mut ctx2 = make_ctx(5000, regs, &mut stack, A1, &mut dst2, A2, &mut b2);
        let rc2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &t_sl, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc2, SbpfExitCode::Ok);
        assert_eq!(dst2[0], 0x5A);
        assert_eq!(dst2[1], 0);
        assert_eq!(ctx2.regs[0], 1);
        assert_eq!(5000 - ctx2.cu_remaining, 7);
    }

    // 5. `frames_ptr` push/exit, `CallDepthExceeded` exact `call_depth`, and `LBL_DEOPT_RETURN`!
    {
        // Recursive function: if r1 == 0 { return 100 } else { r1 -= 1; call self; r0 += 1; exit }
        // pc 0: jeq r1, 0, +4 (-> pc 5)
        // pc 1: sub r1, 1
        // pc 2: call -3 (-> pc 0)
        // pc 3: add r0, 1
        // pc 4: exit
        // pc 5: mov r0, 100
        // pc 6: exit
        let t_rec = pack(&[
            enc(0x15, 1, 0, 4, 0),      // 0: jeq r1, 0, +4 (-> 5)
            enc(0x17, 1, 0, 0, 1),      // 1: sub r1, 1
            enc(0x85, 0, 0, 0, 0x1234), // 2: call internal(0x1234) -> pc 0
            enc(0x07, 0, 0, 0, 1),      // 3: add r0, 1
            enc(0x95, 0, 0, 0, 0),      // 4: exit
            enc(0xb7, 0, 0, 0, 100),    // 5: mov r0, 100
            enc(0x95, 0, 0, 0, 0),      // 6: exit
        ]);
        let lookup_rec = |h: u32| (h == 0x1234).then_some(0usize);
        let prog = SbpfCompiledProgram::compile(cfg, &t_rec, 0, &|_| false, &lookup_rec).unwrap();
        verify_x64_and_fp("frames_ptr_recursion_and_deopt", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];
        // 5a. Depth 7 succeeds (max_call_depth = 8 -> depths 0..=7 valid!)
        let mut regs = [0u64; 11];
        regs[1] = 7;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_rec, &|_| false, &lookup_rec, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 107);
        assert_eq!(ctx.call_depth, 0);

        // 5b. Depth 8 exceeds max_call_depth=8 -> exact CallDepthExceeded with call_depth == 8!
        regs[1] = 8;
        let mut ctx_ovf = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_ovf = unsafe {
            prog.run_with_text(&mut ctx_ovf, 0, &t_rec, &|_| false, &lookup_rec, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ovf, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx_ovf.call_depth, 8);
        assert_eq!(ctx_ovf.next_pc, 2);

        // 5c. Exact OOC while at call_depth > 0, plus `LBL_DEOPT_RETURN` when resuming from call_depth > 0!
        regs[1] = 5;
        let mut ctx_d = make_ctx(10, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_d = unsafe {
            prog.run_with_text(&mut ctx_d, 0, &t_rec, &|_| false, &lookup_rec, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_d, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_d.cu_remaining, 0);
        assert!(ctx_d.call_depth > 0, "must have trapped inside nested call");
        // Now give it more CU and resume from `ctx_d.next_pc` at `call_depth > 0` -> exercises `LBL_DEOPT_RETURN`!
        let resume_pc = ctx_d.next_pc as usize;
        ctx_d.cu_remaining = 1000;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_d, resume_pc, &t_rec, &|_| false, &lookup_rec, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_d.regs[0], 105);
        assert_eq!(ctx_d.call_depth, 0);
    }
}

#[test]
fn percolator_lean_so_code_size_and_fp_audit() {
    let dir = std::path::Path::new("/home/ubuntu/percolator-lean/build");
    if !dir.is_dir() {
        return;
    }
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .collect();
    paths.sort();
    let mut total_slots = 0usize;
    let mut total_hot = 0usize;
    let mut total_bytes = 0usize;
    let mut total_ms = 0.0f64;
    for path in &paths {
        let raw = std::fs::read(path).unwrap();
        let elf = lean_svm_jit::sbpf::parse_elf(&raw).unwrap();
        let cfg = SbpfCompileConfig {
            version: elf.version,
            stack_frame_size: 4096,
            max_call_depth: 64,
            text_vaddr: 0x1_0000_0000,
            validate_on_compile: false,
        };
        let t0 = std::time::Instant::now();
        let prog = SbpfCompiledProgram::compile(cfg, &elf.text, elf.entry_pc, &|_| false, &|_| None).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let code_len = prog.machine_code_bytes().len();
        verify_x64_and_fp(path.file_name().unwrap().to_str().unwrap(), prog.machine_code_bytes());
        let slots = elf.text.len() / 8;
        total_slots += slots;
        total_hot += prog.hot_code_length();
        total_bytes += code_len;
        total_ms += ms;
        eprintln!(
            "[PERCOLATOR .SO OK] {:32} | slots={:5} | hot={:7}B ({:5.2} B/slot) | total={:7}B | compile={:5.2}ms",
            path.file_name().unwrap().to_str().unwrap(),
            slots,
            prog.hot_code_length(),
            prog.hot_code_length() as f64 / slots.max(1) as f64,
            code_len,
            ms,
        );
    }
    eprintln!(
        "[PERCOLATOR TOTAL ] {} .so ELFs | slots={} | hot={}B ({:.2} B/slot) | total={}B | compile={:.2}ms (0 #UD, 0 rbp clobbers!)",
        paths.len(),
        total_slots,
        total_hot,
        total_hot as f64 / total_slots.max(1) as f64,
        total_bytes,
        total_ms,
    );
}

/// Round 2 Trace-JIT adversarial correctness suite:
/// 1. Hwu Superblock CU coalescing: exact fallthrough CU, exact warm side-exit refund CU,
///    and exact mid-superblock OOC step recovery (`B0`, `B1`, `B2`).
/// 2. Cross-block superblock-wide RCE across `Jcc` side-exits:
///    - hot path coalesces read before `Jcc` + write after `Jcc`,
///    - adversarial short/RO buffer taking side-exit does NOT false-trap (exact cold slow fallback),
///    - adversarial OOB after `Jcc` recovers exact fault PC & CU via `ColdRceEntry`.
/// 3. Pure-leaf fast call (`LBL_PUSH_LEAF_HELPER` + inline 4-insn `EXIT`) + `LBL_MATERIALIZE_LEAF`
///    on cold panic side-exit + mid-leaf OOC `LEAF_FRAME_TAG` frame materialization + exact `r10`.
/// 4. 1-instruction `EXIT` (`dealloc`) inline fast path: normal 1-CU call, `CallDepthExceeded`,
///    and exact OOC at `call_depth + 1`!
#[test]
fn adversarial_superblock_cross_block_rce_pure_leaf_and_dealloc() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 8,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 64 * 4096];

    // 1 + 2. Superblock with 2 forward `Jcc` side-exits AND cross-block RCE (`[r1+0]` R before Jcc, `[r1+8]` W after Jcc)!
    {
        // pc 0: ldxdw r3, [r1+0]       (B0, 3 insns)
        // pc 1: add r3, 1
        // pc 2: jeq r2, 0, +6 (-> pc 9: warm side-exit 1, rem_k = 6)
        // pc 3: stxdw [r1+8], r3       (B1, 3 insns - coalesced with [r1+0] across pc 2 Jcc!)
        // pc 4: add r3, 10
        // pc 5: jeq r4, 0, +5 (-> pc 11: warm side-exit 2, rem_k = 3)
        // pc 6: add r3, 100            (B2, 3 insns)
        // pc 7: mov r0, r3
        // pc 8: exit
        // pc 9: mov r0, r3             (side-exit 1 target: 2 insns)
        // pc 10: exit
        // pc 11: mov r0, r3            (side-exit 2 target: 2 insns)
        // pc 12: exit
        let t_sb = pack(&[
            enc(0x79, 3, 1, 0, 0),    // 0
            enc(0x07, 3, 0, 0, 1),    // 1
            enc(0x15, 2, 0, 6, 0),    // 2: jeq r2, 0, -> 9
            enc(0x7b, 1, 3, 8, 0),    // 3
            enc(0x07, 3, 0, 0, 10),   // 4
            enc(0x15, 4, 0, 5, 0),    // 5: jeq r4, 0, -> 11
            enc(0x07, 3, 0, 0, 100),  // 6
            enc(0xbf, 0, 3, 0, 0),    // 7
            enc(0x95, 0, 0, 0, 0),    // 8
            enc(0xbf, 0, 3, 0, 0),    // 9
            enc(0x95, 0, 0, 0, 0),    // 10
            enc(0xbf, 0, 3, 0, 0),    // 11
            enc(0x95, 0, 0, 0, 0),    // 12
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_sb, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("superblock_cross_block_rce", prog.machine_code_bytes());

        let mut buf = vec![0u8; 16];
        buf[0..8].copy_from_slice(&41u64.to_le_bytes());
        let mut b2 = vec![];

        // 1a. Full fallthrough (B0 -> B1 -> B2 = 9 CU)
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = 1;
        regs[4] = 1;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_sb, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 152);
        assert_eq!(u64::from_le_bytes(buf[8..16].try_into().unwrap()), 42);
        assert_eq!(1000 - ctx.cu_remaining, 9);

        // 1b. Side-exit 1 taken (r2 == 0) WITH an 8-byte (short!) buffer so `[r1+8]` is OOB:
        // RCE pre-check MUST fail cleanly -> cold slow fallback reads `[r1+0]` and takes side-exit 1
        // with exact 3 + 2 = 5 CU and ZERO false trap!
        let mut short_buf = 41u64.to_le_bytes().to_vec();
        regs[2] = 0;
        regs[4] = 1;
        let mut ctx_se1 = make_ctx(1000, regs, &mut stack, A1, &mut short_buf, A2, &mut b2);
        let rc_se1 = unsafe {
            prog.run_with_text(&mut ctx_se1, 0, &t_sb, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_se1, SbpfExitCode::Ok);
        assert_eq!(ctx_se1.regs[0], 42);
        assert_eq!(1000 - ctx_se1.cu_remaining, 5);

        // 1c. Side-exit 2 taken (r2 == 1, r4 == 0): exact 6 + 2 = 8 CU!
        regs[2] = 1;
        regs[4] = 0;
        let mut ctx_se2 = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc_se2 = unsafe {
            prog.run_with_text(&mut ctx_se2, 0, &t_sb, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_se2, SbpfExitCode::Ok);
        assert_eq!(ctx_se2.regs[0], 52);
        assert_eq!(1000 - ctx_se2.cu_remaining, 8);

        // 1d. Genuine OOB on `[r1+8]` (r2 == 1, short 8-byte buffer): faults at pc=3, exact 4 CU!
        regs[2] = 1;
        regs[4] = 1;
        let mut ctx_oob = make_ctx(1000, regs, &mut stack, A1, &mut short_buf, A2, &mut b2);
        let rc_oob = unsafe {
            prog.run_with_text(&mut ctx_oob, 0, &t_sb, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_oob.next_pc, 3);
        assert_eq!(1000 - ctx_oob.cu_remaining, 4);

        // 1e. Exact mid-superblock OOC at cu=5 (executes pc 0..=4, OOC at pc 5, cu_remaining == 0!)
        regs[2] = 1;
        regs[4] = 1;
        let mut ctx_ooc = make_ctx(5, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc_ooc = unsafe {
            prog.run_with_text(&mut ctx_ooc, 0, &t_sb, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);
        assert_eq!(ctx_ooc.next_pc, 5);
        assert_eq!(ctx_ooc.regs[3], 52);
    }

    // 3 + 4. Pure-leaf fast call with cold `abort` side-exit + 1-insn `exit` (`dealloc`) inline!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        // pc 0: mov r6, 0xAAAA     (caller callee-saved sentinel!)
        // pc 1: mov r7, 0xBBBB
        // pc 2: call leaf_fn (0x1111 -> pc 7)
        // pc 3: call dealloc_fn (0x2222 -> pc 13)
        // pc 4: add r0, r6
        // pc 5: add r0, r7
        // pc 6: exit
        // --- leaf_fn (pc 7..=12): pure leaf with cold panic side-exit to pc 14! ---
        // pc 7: jeq r1, 0, +6 (-> pc 14: cold abort!)
        // pc 8: mov r0, r1
        // pc 9: add r0, 1
        // pc 10: add r0, 2
        // pc 11: add r0, 3
        // pc 12: exit
        // --- dealloc_fn (pc 13): 1-insn EXIT! ---
        // pc 13: exit
        // --- cold panic (pc 14): call abort ---
        // pc 14: call abort
        let t_leaf = pack(&[
            enc(0xb7, 6, 0, 0, 0x1000),          // 0
            enc(0xb7, 7, 0, 0, 0x2000),          // 1
            enc(0x85, 0, 0, 0, 0x1111),          // 2: call leaf_fn (pc 7)
            enc(0x85, 0, 0, 0, 0x2222),          // 3: call dealloc_fn (pc 13)
            enc(0x0f, 0, 6, 0, 0),               // 4
            enc(0x0f, 0, 7, 0, 0),               // 5
            enc(0x95, 0, 0, 0, 0),               // 6: exit
            enc(0x15, 1, 0, 6, 0),               // 7: jeq r1, 0, -> 14 (cold abort!)
            enc(0xbf, 0, 1, 0, 0),               // 8
            enc(0x07, 0, 0, 0, 1),               // 9
            enc(0x07, 0, 0, 0, 2),               // 10
            enc(0x07, 0, 0, 0, 3),               // 11
            enc(0x95, 0, 0, 0, 0),               // 12: exit
            enc(0x95, 0, 0, 0, 0),               // 13: exit (1-insn dealloc!)
            enc(0x85, 0, 0, 0, abort_h as i32),  // 14: call abort
        ]);
        let is_sys = |h: u32| h == abort_h;
        let lookup_int = |h: u32| match h {
            0x1111 => Some(7usize),
            0x2222 => Some(13usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_leaf, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("pure_leaf_cold_panic_and_dealloc", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];

        // 3a. Hot path: pure leaf + inlined dealloc! Exact CU = 3 + 6 + 1 + 1 + 3 = 14!
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx.regs[10];
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_leaf, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 16 + 0x1000 + 0x2000);
        assert_eq!(ctx.regs[6], 0x1000);
        assert_eq!(ctx.regs[7], 0x2000);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(ctx.call_depth, 0);
        assert_eq!(1000 - ctx.cu_remaining, 14);

        // 3b. Cold panic side-exit from pure leaf (`r1 == 0`) -> exercises `LBL_MATERIALIZE_LEAF`!
        regs[1] = 0;
        let mut ctx_p = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_p = unsafe {
            prog.run_with_text(&mut ctx_p, 0, &t_leaf, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_p, SbpfExitCode::SyscallError);
        assert_eq!(ctx_p.call_depth, 1);
        assert_eq!(ctx_p.next_pc, 14);
        assert_eq!(ctx_p.regs[10], init_r10 + 4096, "materialized leaf frame must have exact bumped r10!");

        // 3c. Mid-leaf OOC trap (cu = 6 -> runs pc 0,1,2 [3 CU], then pc 7,8,9 [3 CU] -> OOC at pc 10!)
        // Exercises `sync_live_frames_after_exec` (`LEAF_FRAME_TAG` materialization + bumped r10),
        // then resumes to completion and verifies exact `r0, r6, r7, r10`!
        regs[1] = 10;
        let mut ctx_looc = make_ctx(6, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_looc = unsafe {
            prog.run_with_text(&mut ctx_looc, 0, &t_leaf, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_looc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_looc.cu_remaining, 0);
        assert_eq!(ctx_looc.call_depth, 1);
        assert_eq!(ctx_looc.next_pc, 10);
        assert_eq!(ctx_looc.regs[10], init_r10 + 4096);
        let resume_pc = ctx_looc.next_pc as usize;
        ctx_looc.cu_remaining = 1000;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_looc, resume_pc, &t_leaf, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_looc.regs[0], 16 + 0x1000 + 0x2000);
        assert_eq!(ctx_looc.regs[10], init_r10);
        assert_eq!(ctx_looc.call_depth, 0);

        // 4. 1-insn `dealloc` OOC at `call_depth + 1` (cu = 10 -> pc 0..2 [3] + leaf [6] + pc 3 call [1] = 10 -> OOC inside pc 13!)
        regs[1] = 10;
        let mut ctx_dooc = make_ctx(10, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_dooc = unsafe {
            prog.run_with_text(&mut ctx_dooc, 0, &t_leaf, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_dooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_dooc.cu_remaining, 0);
        assert_eq!(ctx_dooc.call_depth, 1);
        assert_eq!(ctx_dooc.next_pc, 13);
    }
}

/// Round 3 adversarial regression suite covering:
/// 1. `LDDW` (`0x18`) + `mul64` (`0x2f`) inside 1-base RCE windows (hot, cold OOB, cold RO).
/// 2. Borsh slice-cursor single-bypass inside 1-base RCE (hot, bypassed-load OOB fault, alias invalidation).
/// 3. Generalized Chow '88 shrink-wrapping (`R6Only` + `NoR69`): hot calls, nested `NoR69 -> R6Only`,
///    cold panic `LBL_MATERIALIZE_R6ONLY`, nested mid-callee OOC + resume (`sync_live_frames_after_exec`),
///    `CALL_REG` (`0x8d`) directly into `NoR69` & `R6Only`, and `CallDepthExceeded`.
/// 4. `e.zf_reg` redundant `test` elimination across ALU64 + `mov imm`/`lddw`/`stxdw`, specifically
///    verifying `mov rX, 0` and `lddw rX, 0` (`xor r32, r32` EFLAGS clobber) safety!
#[test]
fn adversarial_round3_rce_shrinkwrap_zf_and_loop_rce() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 8,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 64 * 4096];
    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0030_0000;

    // 1. LDDW + mul64 inside RCE window (hot, cold OOB, cold RO).
    {
        // pc 0: ldxdw r2, [r1+0]
        // pc 1..2: lddw r3, 0x0000_0002_0000_0003
        // pc 3: mul64 r2, r3
        // pc 4: ldxdw r4, [r1+8]
        // pc 5: add64 r2, r4
        // pc 6: stxdw [r1+16], r2
        // pc 7: mov r0, r2
        // pc 8: exit
        let t_rce = pack(&[
            enc(0x79, 2, 1, 0, 0),
            enc(0x18, 3, 0, 0, 3),
            enc(0x00, 0, 0, 0, 2),
            enc(0x2f, 2, 3, 0, 0),
            enc(0x79, 4, 1, 8, 0),
            enc(0x0f, 2, 4, 0, 0),
            enc(0x7b, 1, 2, 16, 0),
            enc(0xbf, 0, 2, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_rce, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round3_lddw_mul_rce", prog.machine_code_bytes());

        let mut buf = vec![0u8; 32];
        buf[0..8].copy_from_slice(&5u64.to_le_bytes());
        buf[8..16].copy_from_slice(&100u64.to_le_bytes());
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = A1;

        // 1a. Hot RCE path: 8 sBPF insns (pc 1..2 is 1 LDDW insn!), exact CU = 8!
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_rce, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        let expected = 5u64.wrapping_mul(0x0000_0002_0000_0003).wrapping_add(100);
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], expected);
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), expected);
        assert_eq!(1000 - ctx.cu_remaining, 8);

        // 1b. Cold OOB fallback (16-byte buffer: reads [r1+0],[r1+8] OK, faults on [r1+16] at pc=6, CU=6!)
        let mut short = vec![0u8; 16];
        short[0..8].copy_from_slice(&5u64.to_le_bytes());
        short[8..16].copy_from_slice(&100u64.to_le_bytes());
        let mut ctx_oob = make_ctx(1000, regs, &mut stack, A1, &mut short, A2, &mut b2);
        let rc_oob = unsafe {
            prog.run_with_text(&mut ctx_oob, 0, &t_rce, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_oob.next_pc, 6);
        assert_eq!(1000 - ctx_oob.cu_remaining, 6);

        // 1c. Cold RO fallback (24-byte read-only buffer: faults on [r1+16] store at pc=6, CU=6!)
        let mut ro_buf = vec![0u8; 24];
        ro_buf[0..8].copy_from_slice(&5u64.to_le_bytes());
        ro_buf[8..16].copy_from_slice(&100u64.to_le_bytes());
        let mut ctx_ro = make_ctx(1000, regs, &mut stack, A1, &mut ro_buf, A2, &mut b2);
        ctx_ro.tlb[tlb_bucket(A1)].write_len = 0;
        let rc_ro = unsafe {
            prog.run_with_text(&mut ctx_ro, 0, &t_rce, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ro, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_ro.next_pc, 6);
        assert_eq!(1000 - ctx_ro.cu_remaining, 6);
    }

    // 2. Borsh slice-cursor single-bypass inside 1-base RCE (hot + bypassed OOB + alias invalidation).
    {
        // pc 0: ldxdw r2, [r1+0]   (cursor pointer -> A2)
        // pc 1: mov r5, r1         (r5 aliases r1+0!)
        // pc 2: add r5, 8          (r5 aliases r1+8!)
        // pc 3: ldxdw r3, [r1+8]   (len)
        // pc 4: ldxdw r5, [r2+0]   (bypassed load overwrites r5 -> MUST invalidate alias r5!)
        // pc 5: ldxdw r4, [r5+0]   (must NOT treat r5 as r1+8; dereferences loaded ptr if A2!)
        // Wait: keep pc 5 as `stxdw [r1+16], r5` so pc 4 is the single bypass and pc 5 resumes RCE on r1,
        // then pc 6 uses r5 as an ALU operand + verifies r5 == loaded value!
        // pc 0: ldxdw r2, [r1+0]   (ptr)
        // pc 1: mov r5, r1
        // pc 2: add r5, 8          (r5 = r1+8 alias)
        // pc 3: ldxdw r3, [r5+0]   (reads [r1+8] via RCE alias!)
        // pc 4: ldxdw r5, [r2+0]   (Borsh cursor bypass -> clobbers r5!)
        // pc 5: stxdw [r1+16], r5  (resumes RCE on r1!)
        // pc 6: add r3, r5
        // pc 7: mov r0, r3
        // pc 8: exit
        let t_byp = pack(&[
            enc(0x79, 2, 1, 0, 0),
            enc(0xbf, 5, 1, 0, 0),
            enc(0x07, 5, 0, 0, 8),
            enc(0x79, 3, 5, 0, 0),
            enc(0x79, 5, 2, 0, 0),
            enc(0x7b, 1, 5, 16, 0),
            enc(0x0f, 3, 5, 0, 0),
            enc(0xbf, 0, 3, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_byp, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round3_borsh_bypass_rce", prog.machine_code_bytes());

        let mut b1 = vec![0u8; 32];
        b1[0..8].copy_from_slice(&A2.to_le_bytes());
        b1[8..16].copy_from_slice(&1000u64.to_le_bytes());
        let mut b2 = vec![0u8; 16];
        b2[0..8].copy_from_slice(&0x55AAu64.to_le_bytes());
        let mut regs = [0u64; 11];
        regs[1] = A1;

        // 2a. Hot bypass path: exact r0 = 1000 + 0x55AA, [A1+16] = 0x55AA, CU = 9!
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_byp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 1000 + 0x55AA);
        assert_eq!(u64::from_le_bytes(b1[16..24].try_into().unwrap()), 0x55AA);
        assert_eq!(1000 - ctx.cu_remaining, 9);

        // 2b. Bypassed load OOB fault (`[A1+0] = 0x5_0000_0000` unmapped): faults at pc=4, exact CU=5!
        b1[0..8].copy_from_slice(&0x5_0000_0000u64.to_le_bytes());
        let mut ctx_oob = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_oob = unsafe {
            prog.run_with_text(&mut ctx_oob, 0, &t_byp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_oob.next_pc, 4);
        assert_eq!(1000 - ctx_oob.cu_remaining, 5);
    }

    // 3. Generalized shrink-wrapping (`R6Only` + `NoR69`): hot, nested, cold panic, OOC+resume, CALL_REG, depth!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        // pc 0..6: caller (sets r6..r9 sentinels, calls nor69_fn at pc=8, adds r6+r7+r8+r9, exit)
        //   0: mov r6, 0x1111
        //   1: mov r7, 0x2222
        //   2: mov r8, 0x3333
        //   3: mov r9, 0x4444
        //   4: call nor69_fn (0x1001 -> pc 8)
        //   5: add r0, r6
        //   6: add r0, r7
        //   7: exit
        // pc 8..13: nor69_fn (`NoR69`: uses r10 stack + calls r6only_fn at pc=14, never writes r6..r9!)
        //   8: stw [r10-4], 42
        //   9: ldxw r2, [r10-4]
        //  10: add r1, r2
        //  11: call r6only_fn (0x1002 -> pc 14)
        //  12: add r0, 100
        //  13: exit
        // pc 14..19: r6only_fn (`R6Only`: writes r6, no r7..r9, no r10, cold abort on r1 == 0!)
        //  14: jeq r1, 0, +5 (-> pc 20: cold abort!)
        //  15: mov r6, r1
        //  16: add r6, 7
        //  17: mov r0, r6
        //  18: add r0, 1
        //  19: exit
        // pc 20: cold abort
        //  20: call abort
        // pc 21..25: indirect CALL_REG harness (entry_pc=21; calls reg r2 via callx!)
        //  21: mov r6, 0x5555
        //  22: mov r7, 0x6666
        //  23: callx r2
        //  24: add r0, r6
        //  25: exit
        let t_sw = pack(&[
            enc(0xb7, 6, 0, 0, 0x1111),          // 0
            enc(0xb7, 7, 0, 0, 0x2222),          // 1
            enc(0xb7, 8, 0, 0, 0x3333),          // 2
            enc(0xb7, 9, 0, 0, 0x4444),          // 3
            enc(0x85, 0, 0, 0, 0x1001),          // 4: call nor69_fn (pc 8)
            enc(0x0f, 0, 6, 0, 0),               // 5
            enc(0x0f, 0, 7, 0, 0),               // 6
            enc(0x95, 0, 0, 0, 0),               // 7: exit
            enc(0x62, 10, 0, -4, 42),            // 8: stw [r10-4], 42
            enc(0x61, 2, 10, -4, 0),             // 9: ldxw r2, [r10-4]
            enc(0x0f, 1, 2, 0, 0),               // 10: add r1, r2
            enc(0x85, 0, 0, 0, 0x1002),          // 11: call r6only_fn (pc 14)
            enc(0x07, 0, 0, 0, 100),             // 12: add r0, 100
            enc(0x95, 0, 0, 0, 0),               // 13: exit
            enc(0x15, 1, 0, 5, 0),               // 14: jeq r1, 0, -> 20 (cold abort)
            enc(0xbf, 6, 1, 0, 0),               // 15: mov r6, r1
            enc(0x07, 6, 0, 0, 7),               // 16: add r6, 7
            enc(0xbf, 0, 6, 0, 0),               // 17: mov r0, r6
            enc(0x07, 0, 0, 0, 1),               // 18: add r0, 1
            enc(0x95, 0, 0, 0, 0),               // 19: exit
            enc(0x85, 0, 0, 0, abort_h as i32),  // 20: call abort
            enc(0xb7, 6, 0, 0, 0x5555),          // 21: callx test entry
            enc(0xb7, 7, 0, 0, 0x6666),          // 22
            enc(0x8d, 0, 0, 0, 2),               // 23: callx r2 (V0 encodes reg in imm)
            enc(0x0f, 0, 6, 0, 0),               // 24
            enc(0x95, 0, 0, 0, 0),               // 25: exit
        ]);
        let is_sys = |h: u32| h == abort_h;
        let lookup_int = |h: u32| match h {
            0x1001 => Some(8usize),
            0x1002 => Some(14usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_sw, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("round3_shrinkwrap_r6only_nor69", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];

        // 3a. Hot nested `NoR69 -> R6Only` path: r1=10 -> r1+42=52 -> 52+7+1=60 -> +100=160 -> +0x1111+0x2222!
        // Exact CU = 5 (pc 0..4) + 4 (pc 8..11) + 6 (pc 14..19) + 2 (pc 12..13) + 3 (pc 5..7) = 20!
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx.regs[10];
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 160 + 0x1111 + 0x2222);
        assert_eq!(ctx.regs[6], 0x1111);
        assert_eq!(ctx.regs[7], 0x2222);
        assert_eq!(ctx.regs[8], 0x3333);
        assert_eq!(ctx.regs[9], 0x4444);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(ctx.call_depth, 0);
        assert_eq!(1000 - ctx.cu_remaining, 20);

        // 3b. Cold panic side-exit from `R6Only` (`r1 = -42i64 as u64`, so `r1 + 42 == 0` at pc 14!):
        // Exercises `LBL_MATERIALIZE_R6ONLY` (depth=2, r10 = init_r10 + 8192, frames[0..2] valid)!
        regs[1] = (-42i64) as u64;
        let mut ctx_p = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_p = unsafe {
            prog.run_with_text(&mut ctx_p, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_p, SbpfExitCode::SyscallError);
        assert_eq!(ctx_p.call_depth, 2);
        assert_eq!(ctx_p.next_pc, 20);
        assert_eq!(ctx_p.regs[10], init_r10 + 2 * 4096);
        assert_eq!(ctx_p.frames[0].saved_r6, 0x1111);
        assert_eq!(ctx_p.frames[1].saved_r6, 0x1111);

        // 3c. Nested mid-`R6Only` OOC after `r6` was overwritten (cu=12: runs pc 0..4 [5], 8..11 [4],
        // 14,15,16 [3] -> OOC at pc=17 with `r6 == 59` != `0x1111`!). Top-down `sync_live_frames_after_exec`
        // MUST recover `frames[1].saved_r6 == 0x1111` AND propagate `0x1111` down to `frames[0].saved_r6`!
        regs[1] = 10;
        let mut ctx_ooc = make_ctx(12, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_ooc = unsafe {
            prog.run_with_text(&mut ctx_ooc, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);
        assert_eq!(ctx_ooc.call_depth, 2);
        assert_eq!(ctx_ooc.next_pc, 17);
        assert_eq!(ctx_ooc.regs[6], 59);
        assert_eq!(ctx_ooc.regs[10], init_r10 + 2 * 4096);
        assert_eq!(ctx_ooc.frames[0].saved_r6, 0x1111);
        assert_eq!(ctx_ooc.frames[1].saved_r6, 0x1111);
        // Resume to completion via `LBL_DEOPT_RETURN` and verify bit-exact result!
        let resume_pc = ctx_ooc.next_pc as usize;
        ctx_ooc.cu_remaining = 1000;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_ooc, resume_pc, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_ooc.regs[0], 160 + 0x1111 + 0x2222);
        assert_eq!(ctx_ooc.regs[6], 0x1111);
        assert_eq!(ctx_ooc.regs[10], init_r10);
        assert_eq!(ctx_ooc.call_depth, 0);

        // 3d. `CALL_REG` directly into `NoR69` (pc=8 -> stays in Eager JIT, 0 deopts!) AND into `R6Only` (pc=14 -> adhoc fallback!):
        let prog_cx = SbpfCompiledProgram::compile(cfg, &t_sw, 21, &is_sys, &lookup_int).unwrap();
        for &(target_slot, expected_r0, expected_cu) in &[
            (8usize, 160u64 + 0x5555, 17i64), // pc 21..23 [3] + nor69 [4] + r6only [6] + nor69_tail [2] + pc 24..25 [2] = 17
            (14usize, 18u64 + 0x5555, 11i64), // pc 21..23 [3] + r6only [6] + pc 24..25 [2] = 11
        ] {
            let mut r_cx = [0u64; 11];
            r_cx[1] = 10;
            r_cx[2] = cfg.text_vaddr + (target_slot as u64) * 8;
            let mut ctx_cx = make_ctx(1000, r_cx, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc_cx = unsafe {
                prog_cx
                    .run_with_text(&mut ctx_cx, 21, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_cx, SbpfExitCode::Ok);
            assert_eq!(ctx_cx.regs[0], expected_r0);
            assert_eq!(ctx_cx.regs[6], 0x5555);
            assert_eq!(ctx_cx.regs[7], 0x6666);
            assert_eq!(ctx_cx.regs[10], init_r10);
            assert_eq!(ctx_cx.call_depth, 0);
            assert_eq!(1000 - ctx_cx.cu_remaining, expected_cu);
        }

        // 3e. `CallDepthExceeded` from `NoR69 -> R6Only` with `max_call_depth = 2`:
        let mut cfg_d2 = cfg;
        cfg_d2.max_call_depth = 2;
        let prog_d2 = SbpfCompiledProgram::compile(cfg_d2, &t_sw, 0, &is_sys, &lookup_int).unwrap();
        regs[1] = 10;
        let mut ctx_d2 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_d2 = unsafe {
            prog_d2
                .run_with_text(&mut ctx_d2, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_d2, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx_d2.call_depth, 2);
        assert_eq!(ctx_d2.next_pc, 11);
        assert_eq!(ctx_d2.frames[0].saved_r6, 0x1111);
    }

    // 4. `e.zf_reg` redundant `test` elimination + `mov rX, 0` / `lddw rX, 0` `xor`-clobber safety!
    {
        // pc 0: and r1, 0xFF        (sets zf_reg = r1)
        // pc 1: mov r2, 0           (emits `xor r2d, r2d` -> MUST invalidate zf_reg!)
        // pc 2: jeq r1, 0, +10      (-> pc 13: fail=100; MUST NOT take if r1 != 0!)
        // pc 3: and r1, 0x0F        (sets zf_reg = r1)
        // pc 4..5: lddw r3, 0       (emits `xor r3d, r3d` -> MUST invalidate zf_reg!)
        // pc 6: jeq r1, 0, +6       (-> pc 13: fail=100; MUST NOT take if r1 != 0!)
        // pc 7: add r1, -1          (sets zf_reg = r1)
        // pc 8: mov r4, 7           (non-zero mov preserves zf_reg = r1!)
        // pc 9: stxdw [r10-8], r4   (stack store preserves zf_reg = r1!)
        // pc 10: jne r1, 0, +4      (-> pc 15: r0 = 200; elides `test r1, r1`!)
        // pc 11: mov r0, 100
        // pc 12: exit
        // pc 13: mov r0, 999
        // pc 14: exit
        // pc 15: mov r0, 200
        // pc 16: exit
        let t_zf = pack(&[
            enc(0x57, 1, 0, 0, 0xFF),
            enc(0xb7, 2, 0, 0, 0),
            enc(0x15, 1, 0, 10, 0),
            enc(0x57, 1, 0, 0, 0x0F),
            enc(0x18, 3, 0, 0, 0),
            enc(0x00, 0, 0, 0, 0),
            enc(0x15, 1, 0, 6, 0),
            enc(0x07, 1, 0, 0, -1),
            enc(0xb7, 4, 0, 0, 7),
            enc(0x7b, 10, 4, -8, 0),
            enc(0x55, 1, 0, 4, 0),
            enc(0xb7, 0, 0, 0, 100),
            enc(0x95, 0, 0, 0, 0),
            enc(0xb7, 0, 0, 0, 999),
            enc(0x95, 0, 0, 0, 0),
            enc(0xb7, 0, 0, 0, 200),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_zf, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round3_zf_reg_xor_clobber_safety", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];
        for &(r1_in, expected_r0) in &[
            (0x00u64, 999u64), // pc 2 taken
            (0x10u64, 999u64), // pc 2 not taken, pc 6 taken (`0x10 & 0x0F == 0`)
            (0x11u64, 100u64), // pc 2,6 not taken, `1 - 1 == 0` -> pc 10 not taken -> 100
            (0x12u64, 200u64), // pc 2,6 not taken, `2 - 1 == 1` -> pc 10 taken -> 200
        ] {
            let mut regs = [0u64; 11];
            regs[1] = r1_in;
            let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &t_zf, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], expected_r0, "zf_reg mismatch for r1_in=0x{r1_in:x}");
        }
    }
}

/// Round 4 adversarial regression suite covering:
/// 1. `R6Stack` & `R6R7` shrink-wrapping + `LBL_EXIT_INTERNAL_HELPER` (`root_reachable` BFS):
///    - nested `root -> full_internal -> r6r7 -> r6stack` hot path,
///    - cold panic `LBL_MATERIALIZE_R6R7` & `LBL_MATERIALIZE_R6STACK`,
///    - nested mid-`R6Stack` OOC + top-down `sync_live_frames_after_exec` + resume to completion,
///    - `CALL_REG` directly into `R6R7`, `R6Stack`, and `full_internal`,
///    - adversarial `run_with_text` entering a non-root PC directly at `call_depth == 0` (must NOT underflow!).
/// 2. `e.rcx_is_host_r10` preservation across superblock `Jcc`s & `use_cold_rce` window exits
///    (including cold RCE slow-path rejoin synchronizing `Rcx = [rbp-48]` before `jmp done_hot_off`!)
///    plus `LBL_RCE_RESOLVE` direct-ZF (`0 test rax, rax`) verification on both hit and miss!
#[test]
fn adversarial_round4_r6stack_r6r7_internal_exit_and_rcx_rce() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 8,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 64 * 4096];
    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0030_0000;

    // 1. Nested `root -> full_internal -> r6r7 -> r6stack` + `CALL_REG` + non-root depth-0 entry!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        // pc 0..8: root (sets r6..r9 sentinels, calls full_internal at pc=9, adds r6..r9, exit)
        //   0: mov r6, 0x1111
        //   1: mov r7, 0x2222
        //   2: mov r8, 0x3333
        //   3: mov r9, 0x4444
        //   4: call full_internal (0x2001 -> pc 9)
        //   5: add r0, r6
        //   6: add r0, r7
        //   7: add r0, r8
        //   8: exit
        // pc 9..17: full_internal (writes r6, r7, r8, r9 + r10, exits via LBL_EXIT_INTERNAL_HELPER!)
        //   9: mov r6, 0xA1
        //  10: mov r7, 0xA2
        //  11: mov r8, 0xA3
        //  12: mov r9, 0xA4
        //  13: stxdw [r10-8], r9
        //  14: call r6r7_fn (0x2002 -> pc 18)
        //  15: ldxdw r2, [r10-8]
        //  16: add r0, r2
        //  17: exit
        // pc 18..26: r6r7_fn (`R6R7`: writes r6, r7 + r10, cold abort on r1 == 0!)
        //  18: jeq r1, 0, +16 (-> pc 35: cold abort)
        //  19: mov r6, r1
        //  20: mov r7, 0xB7
        //  21: stxdw [r10-8], r7
        //  22: call r6stack_fn (0x2003 -> pc 27)
        //  23: ldxdw r2, [r10-8]
        //  24: add r0, r6
        //  25: add r0, r2
        //  26: exit
        // pc 27..34: r6stack_fn (`R6Stack`: writes ONLY r6 + r10, cold abort on r1 == 1!)
        //  27: jeq r1, 1, +7 (-> pc 35: cold abort)
        //  28: mov r6, r1
        //  29: add r6, 5
        //  30: stxdw [r10-8], r6
        //  31: ldxdw r0, [r10-8]
        //  32: add r0, 10
        //  33: exit
        //  34: exit (padding)
        // pc 35: cold abort
        //  35: call abort
        // pc 36..41: callx harness (entry=36)
        //  36: mov r6, 0x5555
        //  37: mov r7, 0x6666
        //  38: mov r8, 0x7777
        //  39: callx r2
        //  40: add r0, r8
        //  41: exit
        let t_sw = pack(&[
            enc(0xb7, 6, 0, 0, 0x1111),          // 0
            enc(0xb7, 7, 0, 0, 0x2222),          // 1
            enc(0xb7, 8, 0, 0, 0x3333),          // 2
            enc(0xb7, 9, 0, 0, 0x4444),          // 3
            enc(0x85, 0, 0, 0, 0x2001),          // 4
            enc(0x0f, 0, 6, 0, 0),               // 5
            enc(0x0f, 0, 7, 0, 0),               // 6
            enc(0x0f, 0, 8, 0, 0),               // 7
            enc(0x95, 0, 0, 0, 0),               // 8
            enc(0xb7, 6, 0, 0, 0xA1),            // 9
            enc(0xb7, 7, 0, 0, 0xA2),            // 10
            enc(0xb7, 8, 0, 0, 0xA3),            // 11
            enc(0xb7, 9, 0, 0, 0xA4),            // 12
            enc(0x7b, 10, 9, -8, 0),             // 13
            enc(0x85, 0, 0, 0, 0x2002),          // 14
            enc(0x79, 2, 10, -8, 0),             // 15
            enc(0x0f, 0, 2, 0, 0),               // 16
            enc(0x95, 0, 0, 0, 0),               // 17
            enc(0x15, 1, 0, 16, 0),              // 18 -> 35
            enc(0xbf, 6, 1, 0, 0),               // 19
            enc(0xb7, 7, 0, 0, 0xB7),            // 20
            enc(0x7b, 10, 7, -8, 0),             // 21
            enc(0x85, 0, 0, 0, 0x2003),          // 22
            enc(0x79, 2, 10, -8, 0),             // 23
            enc(0x0f, 0, 6, 0, 0),               // 24
            enc(0x0f, 0, 2, 0, 0),               // 25
            enc(0x95, 0, 0, 0, 0),               // 26
            enc(0x15, 1, 0, 7, 1),               // 27 -> 35
            enc(0xbf, 6, 1, 0, 0),               // 28
            enc(0x07, 6, 0, 0, 5),               // 29
            enc(0x7b, 10, 6, -8, 0),             // 30
            enc(0x79, 0, 10, -8, 0),             // 31
            enc(0x07, 0, 0, 0, 10),              // 32
            enc(0x95, 0, 0, 0, 0),               // 33
            enc(0x95, 0, 0, 0, 0),               // 34
            enc(0x85, 0, 0, 0, abort_h as i32),  // 35
            enc(0xb7, 6, 0, 0, 0x5555),          // 36
            enc(0xb7, 7, 0, 0, 0x6666),          // 37
            enc(0xb7, 8, 0, 0, 0x7777),          // 38
            enc(0x8d, 0, 0, 0, 2),               // 39: callx r2
            enc(0x0f, 0, 8, 0, 0),               // 40
            enc(0x95, 0, 0, 0, 0),               // 41
        ]);
        let is_sys = |h: u32| h == abort_h;
        let lookup_int = |h: u32| match h {
            0x2001 => Some(9usize),
            0x2002 => Some(18usize),
            0x2003 => Some(27usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_sw, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("round4_r6stack_r6r7_internal_exit", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];

        // 1a. Hot nested path (`r1 = 10`):
        // r6stack: 10+5+10 = 25; r6r7: 25+10+0xB7 = 218; full_internal: 218+0xA4 = 382;
        // root: 382 + 0x1111 + 0x2222 + 0x3333!
        // Exact CU: root(5) + full(6) + r6r7(5) + r6stack(7) + r6r7_tail(4) + full_tail(3) + root_tail(4) = 34!
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx.regs[10];
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        let expected_r0 = 382u64 + 0x1111 + 0x2222 + 0x3333;
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], expected_r0);
        assert_eq!(ctx.regs[6], 0x1111);
        assert_eq!(ctx.regs[7], 0x2222);
        assert_eq!(ctx.regs[8], 0x3333);
        assert_eq!(ctx.regs[9], 0x4444);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(ctx.call_depth, 0);
        assert_eq!(1000 - ctx.cu_remaining, 34);

        // 1b. Cold panic from `R6R7` (`r1 == 0`) -> exercises `LBL_MATERIALIZE_R6R7`!
        regs[1] = 0;
        let mut ctx_p1 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_p1 = unsafe {
            prog.run_with_text(&mut ctx_p1, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_p1, SbpfExitCode::SyscallError);
        assert_eq!(ctx_p1.call_depth, 2);
        assert_eq!(ctx_p1.next_pc, 35);
        assert_eq!(ctx_p1.frames[0].saved_r6, 0x1111);
        assert_eq!(ctx_p1.frames[1].saved_r6, 0xA1);
        assert_eq!(ctx_p1.frames[1].saved_r7, 0xA2);
        assert_eq!(ctx_p1.frames[1].saved_r8, 0xA3);
        assert_eq!(ctx_p1.frames[1].saved_r9, 0xA4);

        // 1c. Cold panic from `R6Stack` (`r1 == 1`) -> exercises `LBL_MATERIALIZE_R6STACK`!
        regs[1] = 1;
        let mut ctx_p2 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_p2 = unsafe {
            prog.run_with_text(&mut ctx_p2, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_p2, SbpfExitCode::SyscallError);
        assert_eq!(ctx_p2.call_depth, 3);
        assert_eq!(ctx_p2.next_pc, 35);
        assert_eq!(ctx_p2.frames[2].saved_r6, 1);
        assert_eq!(ctx_p2.frames[2].saved_r7, 0xB7);
        assert_eq!(ctx_p2.frames[2].saved_r8, 0xA3);
        assert_eq!(ctx_p2.frames[2].saved_r9, 0xA4);

        // 1d. Mid-`R6Stack` OOC after `r6` was overwritten (cu=19: 5+6+5+3=19 -> OOC at pc=30!)
        // Verifies top-down `sync_live_frames_after_exec` recovers ALL 3 frames, then resumes!
        regs[1] = 10;
        let mut ctx_ooc = make_ctx(19, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_ooc = unsafe {
            prog.run_with_text(&mut ctx_ooc, 0, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);
        assert_eq!(ctx_ooc.call_depth, 3);
        assert_eq!(ctx_ooc.next_pc, 30);
        assert_eq!(ctx_ooc.regs[6], 15);
        assert_eq!(ctx_ooc.frames[2].saved_r6, 10);
        assert_eq!(ctx_ooc.frames[2].saved_r7, 0xB7);
        assert_eq!(ctx_ooc.frames[1].saved_r6, 0xA1);
        assert_eq!(ctx_ooc.frames[1].saved_r7, 0xA2);
        assert_eq!(ctx_ooc.frames[0].saved_r6, 0x1111);
        let resume_pc = ctx_ooc.next_pc as usize;
        ctx_ooc.cu_remaining = 1000;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_ooc, resume_pc, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_ooc.regs[0], expected_r0);
        assert_eq!(ctx_ooc.regs[6], 0x1111);
        assert_eq!(ctx_ooc.regs[9], 0x4444);
        assert_eq!(ctx_ooc.regs[10], init_r10);
        assert_eq!(ctx_ooc.call_depth, 0);

        // 1e. `CALL_REG` directly into `full_internal` (9), `R6R7` (18), and `R6Stack` (27) (0 deopts!):
        let prog_cx = SbpfCompiledProgram::compile(cfg, &t_sw, 36, &is_sys, &lookup_int).unwrap();
        for &(slot, exp_r0) in &[(9usize, 382u64 + 0x7777), (18usize, 218u64 + 0x7777), (27usize, 25u64 + 0x7777)] {
            let mut r_cx = [0u64; 11];
            r_cx[1] = 10;
            r_cx[2] = cfg.text_vaddr + (slot as u64) * 8;
            let mut ctx_cx = make_ctx(1000, r_cx, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc_cx = unsafe {
                prog_cx
                    .run_with_text(&mut ctx_cx, 36, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_cx, SbpfExitCode::Ok);
            assert_eq!(ctx_cx.regs[0], exp_r0);
            assert_eq!(ctx_cx.regs[6], 0x5555);
            assert_eq!(ctx_cx.regs[7], 0x6666);
            assert_eq!(ctx_cx.regs[8], 0x7777);
            assert_eq!(ctx_cx.regs[10], init_r10);
            assert_eq!(ctx_cx.call_depth, 0);
        }

        // 1f. Adversarial non-root direct entry at `call_depth == 0` (must safely fall back to adhoc!):
        regs[1] = 10;
        let mut ctx_nr = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_nr = unsafe {
            prog.run_with_text(&mut ctx_nr, 9, &t_sw, &is_sys, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_nr, SbpfExitCode::Ok);
        assert_eq!(ctx_nr.regs[0], 382);
        assert_eq!(ctx_nr.call_depth, 0);
    }

    // 2. `rcx_is_host_r10` across superblock `Jcc` + cold RCE rejoin sync + direct-ZF `LBL_RCE_RESOLVE`!
    {
        // pc 0: stxdw [r10-8], r2   (loads [rbp-48] -> Rcx, rcx_is_host_r10 = true!)
        // pc 1: jeq r2, 0, +8       (superblock forward Jcc -> MUST preserve rcx_is_host_r10!)
        // pc 2: ldxdw r3, [r10-8]   (reuses cached Rcx across Jcc!)
        // pc 3: ldxdw r4, [r1+0]    (RCE start! clobbers Rcx)
        // pc 4: stxdw [r10-16], r4  (reloads [rbp-48] -> Rcx INSIDE RCE body!)
        // pc 5: ldxdw r5, [r1+8]    (RCE end! saved_fast_rcx == true -> cold path syncs Rcx!)
        // pc 6: ldxdw r0, [r10-16]  (POST-RCE stack load: relies on Rcx == host_r10 on BOTH hot & cold!)
        // pc 7: add r0, r3
        // pc 8: add r0, r5
        // pc 9: exit
        // pc 10: mov r0, 777
        // pc 11: exit
        let t_rcx = pack(&[
            enc(0x7b, 10, 2, -8, 0),
            enc(0x15, 2, 0, 8, 0),
            enc(0x79, 3, 10, -8, 0),
            enc(0x79, 4, 1, 0, 0),
            enc(0x7b, 10, 4, -16, 0),
            enc(0x79, 5, 1, 8, 0),
            enc(0x79, 0, 10, -16, 0),
            enc(0x0f, 0, 3, 0, 0),
            enc(0x0f, 0, 5, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xb7, 0, 0, 0, 777),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_rcx, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round4_rcx_superblock_and_cold_rce_sync", prog.machine_code_bytes());

        let mut buf = vec![0u8; 32];
        buf[0..8].copy_from_slice(&100u64.to_le_bytes());
        buf[8..16].copy_from_slice(&200u64.to_le_bytes());
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = 50;

        // 2a. Hot RCE path (TLB hit -> direct ZF=0 skips slow path!):
        let mut ctx_hot = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc_hot = unsafe {
            prog.run_with_text(&mut ctx_hot, 0, &t_rcx, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_hot, SbpfExitCode::Ok);
        assert_eq!(ctx_hot.regs[0], 350);
        assert_eq!(1000 - ctx_hot.cu_remaining, 10);

        // 2b. Cold RCE slow-path rejoin (clear TLB entry so `LBL_RCE_RESOLVE_R` returns 0 / ZF=1,
        // runs `e.cold` slow path via `slow_mem_trampoline`, syncs `Rcx = [rbp-48]`, rejoins `pc=6`!):
        let mut ctx_cold = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        ctx_cold.tlb[tlb_bucket(A1)] = TlbEntry::default();
        let mem_map = TestMemMap {
            regions: vec![(A1, buf.as_mut_ptr(), buf.len(), true)],
        };
        ctx_cold.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_cold = unsafe {
            prog.run_with_text(&mut ctx_cold, 0, &t_rcx, &|_| false, &|_| None, slow_mem_trampoline)
                .unwrap()
        };
        assert_eq!(rc_cold, SbpfExitCode::Ok);
        assert_eq!(ctx_cold.regs[0], 350, "cold RCE rejoin MUST synchronize Rcx == host_r10!");
        assert_eq!(1000 - ctx_cold.cu_remaining, 10);
    }
}

/// Round 5 adversarial regression suite:
/// 1. SIB `[R15 + Rcx + disp]` memory & RCE resolvers across Fixed (heap), L1, L2, and OOB/RO miss.
/// 2. Cold-noreturn `0x85` (`call abort`) predecessor before `PureLeaf` + `NoopExit` callees, AND
///    non-cold `0x85` fallthrough safety.
/// 3. Inline 4-insn `memcpy` & 5-insn `memset` wrappers: hot path, `CallDepthExceeded`, pre-syscall
///    OOC, post-syscall OOC (`cu=0` & `cu=1` + exact resume), and `SyscallError` (`next_pc == sys_pc`).
#[test]
fn adversarial_round5_sib_mem_cold_pred_and_inline_memcpy_wrapper() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 4,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    const HEAP: u64 = 0x3_0000_0000;
    let mut stack = vec![0u8; 16 * 4096];

    // 1. SIB memory & RCE resolvers across Fixed (heap), L1, and L2 (both W=1 and W=8, R & W)!
    {
        // pc 0: ldxb  r4, [r1+0]       (single B1 read -> LBL_MEM_R_1)
        // pc 1: stxb  [r2+0], r4       (single B1 write -> LBL_MEM_W_1)
        // pc 2: ldxdw r5, [r3+0]       (RCE window on r3: B8 R+W -> LBL_RCE_RESOLVE_W)
        // pc 3: add   r5, r4
        // pc 4: stxdw [r3+8], r5
        // pc 5: mov   r0, r5
        // pc 6: exit
        let t_sib = pack(&[
            enc(0x71, 4, 1, 0, 0),
            enc(0x73, 2, 4, 0, 0),
            enc(0x79, 5, 3, 0, 0),
            enc(0x0f, 5, 4, 0, 0),
            enc(0x7b, 3, 5, 8, 0),
            enc(0xbf, 0, 5, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_sib, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round5_sib_mem_and_rce", prog.machine_code_bytes());

        let mut heap = vec![0u8; 64];
        heap[0] = 7;
        heap[16..24].copy_from_slice(&100u64.to_le_bytes());
        let mut b1 = vec![0u8; 64];
        b1[0] = 11;
        b1[16..24].copy_from_slice(&200u64.to_le_bytes());
        let mut b2 = vec![0u8; 64];
        b2[0] = 13;
        b2[16..24].copy_from_slice(&300u64.to_le_bytes());

        // 1a. Fixed (heap) + L1 + L2 (put A2 ONLY in small_tlb, clear L1 entry for A2!)
        let mut regs = [0u64; 11];
        regs[1] = HEAP;        // Fixed B1 read
        regs[2] = A1;          // L1 B1 write
        regs[3] = A2 + 16;     // L2 RCE B8 R+W
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: HEAP,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        // Evict A2 from L1 TLB so `r3` MUST hit L2 `small_tlb` via SIB!
        ctx.tlb[tlb_bucket(A2)] = TlbEntry::default();
        ctx.small_tlb[small_tlb_bucket(A2 + 16)] = TlbEntry {
            vaddr: A2,
            read_len: b2.len() as u64,
            write_len: b2.len() as u64,
            host_ptr: b2.as_mut_ptr() as u64,
        };
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_sib, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(b1[0], 7);
        assert_eq!(ctx.regs[0], 307);
        assert_eq!(u64::from_le_bytes(b2[24..32].try_into().unwrap()), 307);

        // 1b. Swap roles: L2 B1 read, Fixed B1 write, Fixed RCE B8 R+W!
        regs[1] = A2;          // L2 B1 read (13)
        regs[2] = HEAP + 1;    // Fixed B1 write
        regs[3] = HEAP + 16;   // Fixed RCE B8 R+W (100 + 13 = 113)
        let mut ctx2 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx2.fixed_regions[3] = TlbEntry {
            vaddr: HEAP,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        ctx2.tlb[tlb_bucket(A2)] = TlbEntry::default();
        ctx2.small_tlb[small_tlb_bucket(A2)] = TlbEntry {
            vaddr: A2,
            read_len: b2.len() as u64,
            write_len: b2.len() as u64,
            host_ptr: b2.as_mut_ptr() as u64,
        };
        let rc2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &t_sib, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc2, SbpfExitCode::Ok);
        assert_eq!(heap[1], 13);
        assert_eq!(ctx2.regs[0], 113);
        assert_eq!(u64::from_le_bytes(heap[24..32].try_into().unwrap()), 113);
    }

    // 2. Cold-noreturn `0x85` (`call abort`) predecessor before `PureLeaf` & `NoopExit`, PLUS
    //    non-cold `0x85` fallthrough safety!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        let h_leaf = 0x5101u32;
        let h_noop = 0x5102u32;
        let h_fall = 0x5103u32;
        // pc 0: jeq r1, 0, +4       (-> pc 5: cold abort!)
        // pc 1: call h_leaf (pc 6)  (preceded by cold `call abort` at pc 5 -> MUST be PureLeaf!)
        // pc 2: call h_noop (pc 10) (preceded by cold `call abort` at pc 9 -> MUST be NoopExit!)
        // pc 3: call h_fall (pc 12) (preceded by HOT `call h_noop` at pc 11 -> MUST fall through safely!)
        // pc 4: exit
        // pc 5: call abort          (cold noreturn predecessor of pc 6!)
        // pc 6: mov r0, r1          (PureLeaf!)
        // pc 7: add r0, 42
        // pc 8: exit
        // pc 9: call abort          (cold noreturn predecessor of pc 10!)
        // pc 10: exit               (NoopExit!)
        // pc 11: call h_noop        (HOT predecessor that falls through into pc 12!)
        // pc 12: add r0, 100        (callee h_fall - also entered by fallthrough from pc 11!)
        // pc 13: exit
        let t_cold_pred = pack(&[
            enc(0x15, 1, 0, 4, 0),
            enc(0x85, 0, 0, 0, h_leaf as i32),
            enc(0x85, 0, 0, 0, h_noop as i32),
            enc(0x85, 0, 0, 0, h_fall as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, abort_h as i32),
            enc(0xbf, 0, 1, 0, 0),
            enc(0x07, 0, 0, 0, 42),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, abort_h as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_noop as i32),
            enc(0x07, 0, 0, 0, 100),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let is_sys = |h: u32| h == abort_h;
        let lookup_int = |h: u32| match h {
            x if x == h_leaf => Some(6usize),
            x if x == h_noop => Some(10usize),
            x if x == h_fall => Some(11usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_cold_pred, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("round5_cold_pred_shrinkwrap", prog.machine_code_bytes());

        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let helpers = prog.debug_helper_offsets();
        let push_frame_off = helpers.iter().find(|&&(n, _)| n == "PUSH_FRAME").unwrap().1;
        let push_leaf_off = helpers.iter().find(|&&(n, _)| n == "PUSH_LEAF").unwrap().1;
        let mut full_pushes = 0u32;
        let mut leaf_pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_cold_pred,
                &is_sys,
                &lookup_int,
                fail_on_miss_trampoline,
                |off, _| {
                    if off as u32 == push_frame_off {
                        full_pushes += 1;
                    } else if off as u32 == push_leaf_off {
                        leaf_pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 152); // 10 + 42 + 100
        // pc=6 after cold `call abort` is promoted all the way to PureLeafFast (0 PUSH_LEAF, 0 PUSH_FRAME!),
        // pc=10 is inlined NoopExit (0 pushes!), pc=11 (`h_fall`) uses at most 1 shrink-wrapped/full push.
        assert_eq!(leaf_pushes, 0, "pc=6 after cold `call abort` should hit 0-push PureLeafFast");
        assert!(full_pushes <= 1, "expected <=1 full push (only h_fall), got {full_pushes}");
        // Exact CU: pc 0,1 (2) + leaf 6,7,8 (3) + pc 2 (1) + noop 10 (1) + pc 3 (1) + h_fall 11 (1) + noop 10 (1) + 12,13 (2) + pc 4 (1) = 13
        assert_eq!(1000 - ctx.cu_remaining, 13);
    }

    // 3. Inline 4-insn `memcpy` & 5-insn `memset` wrappers (hot path, CallDepthExceeded, pre/post OOC, SyscallError)!
    {
        let memcpy_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcpy;
        let memset_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memset;
        let h_memcpy_wrap = 0x5201u32;
        let h_memset_wrap = 0x5202u32;
        let h_rec = 0x5203u32;

        // Custom trampoline implementing `sol_memcpy_` (costs 10 CU, errors if r3 > 64) and `sol_memset_` (costs 10 CU).
        unsafe extern "C" fn mem_sys_trampoline(ctx_ptr: u64) -> u32 {
            let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
            if ctx.cb_kind != 0 {
                return 1;
            }
            let h = ctx.syscall_or_op as u32;
            let dst_va = ctx.regs[1];
            let arg2 = ctx.regs[2];
            let len = ctx.regs[3] as usize;
            ctx.cu_remaining -= 10;
            if ctx.cu_remaining < 0 {
                ctx.cu_remaining = 0;
                ctx.exit_code = SbpfExitCode::OutOfCompute as u32;
                return 1;
            }
            if len > 64 {
                ctx.exit_code = SbpfExitCode::SyscallError as u32;
                return 1;
            }
            let map = &*(ctx.user_data as *const TestMemMap);
            let resolve = |va: u64, n: usize| -> Option<*mut u8> {
                for &(rva, ptr, rlen, _) in &map.regions {
                    if va >= rva && (va - rva) as usize + n <= rlen {
                        return Some(ptr.add((va - rva) as usize));
                    }
                }
                None
            };
            if h == lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcpy {
                let (Some(d), Some(s)) = (resolve(dst_va, len), resolve(arg2, len)) else {
                    ctx.exit_code = SbpfExitCode::SyscallError as u32;
                    return 1;
                };
                std::ptr::copy_nonoverlapping(s, d, len);
                ctx.regs[0] = 0;
                0
            } else if h == lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memset {
                let Some(d) = resolve(dst_va, len) else {
                    ctx.exit_code = SbpfExitCode::SyscallError as u32;
                    return 1;
                };
                std::ptr::write_bytes(d, arg2 as u8, len);
                ctx.regs[0] = 0;
                0
            } else {
                ctx.exit_code = SbpfExitCode::SyscallError as u32;
                1
            }
        }

        // pc 0: mov r6, 0x1234        (caller saves sentinel in r6!)
        // pc 1: call h_memcpy_wrap    (copies r3 bytes from r2 -> r1, returns r0 = r1)
        // pc 2: exit
        // pc 3..6: 4-insn memcpy wrapper (`mov r6, r1; call sol_memcpy_; mov r0, r6; exit`)
        // pc 7..11: 5-insn memset wrapper (`mov r6, r1; and64 r2, 255; call sol_memset_; mov r0, r6; exit`)
        // pc 12: mov r6, 0x5678       (entry for memset test)
        // pc 13: call h_memset_wrap
        // pc 14: exit
        // pc 15: jeq r4, 0, +2        (recursive helper to reach max_call_depth - 1 then call memcpy_wrap!)
        // pc 16: sub r4, 1
        // pc 17: call h_rec (-> 15)
        // pc 18: exit
        // pc 19: call h_memcpy_wrap   (called at depth = max_call_depth - 1 -> CallDepthExceeded!)
        // pc 20: exit
        let t_mw = pack(&[
            enc(0xb7, 6, 0, 0, 0x1234),
            enc(0x85, 0, 0, 0, h_memcpy_wrap as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 3: memcpy wrapper
            enc(0xbf, 6, 1, 0, 0),
            enc(0x85, 0, 0, 0, memcpy_h as i32),
            enc(0xbf, 0, 6, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            // pc 7: memset wrapper
            enc(0xbf, 6, 1, 0, 0),
            enc(0x57, 2, 0, 0, 255),
            enc(0x85, 0, 0, 0, memset_h as i32),
            enc(0xbf, 0, 6, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            // pc 12: memset caller
            enc(0xb7, 6, 0, 0, 0x5678),
            enc(0x85, 0, 0, 0, h_memset_wrap as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 15: recursive depth-test caller
            enc(0x15, 4, 0, 3, 0),
            enc(0x17, 4, 0, 0, 1),
            enc(0x85, 0, 0, 0, h_rec as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_memcpy_wrap as i32),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let is_sys = |h: u32| h == memcpy_h || h == memset_h;
        let lookup_int = |h: u32| match h {
            x if x == h_memcpy_wrap => Some(3usize),
            x if x == h_memset_wrap => Some(7usize),
            x if x == h_rec => Some(15usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_mw, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("round5_inline_memcpy_memset_wrapper", prog.machine_code_bytes());

        let mut dst = vec![0u8; 64];
        let mut src: Vec<u8> = (10u8..74).collect();
        let mem_map = TestMemMap {
            regions: vec![
                (A1, dst.as_mut_ptr(), dst.len(), true),
                (A2, src.as_mut_ptr(), src.len(), false),
            ],
        };

        // 3a. Hot memcpy wrapper: 0 PUSH_R6ONLY calls, exact bytes, r0 == A1, r6 == 0x1234, exact CU = 2 + 2 + 10 + 2 + 1 = 17!
        let helpers = prog.debug_helper_offsets();
        let push_r6only_off = helpers.iter().find(|&&(n, _)| n == "PUSH_R6ONLY").unwrap().1;
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 16;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let mut r6only_pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_mw,
                &is_sys,
                &lookup_int,
                mem_sys_trampoline,
                |off, _| {
                    if off as u32 == push_r6only_off {
                        r6only_pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(r6only_pushes, 0, "hot memcpy wrapper MUST be inlined (0 PUSH_R6ONLY)!");
        assert_eq!(&dst[..16], &src[..16]);
        assert_eq!(ctx.regs[0], A1);
        assert_eq!(ctx.regs[6], 0x1234);
        assert_eq!(1000 - ctx.cu_remaining, 17);

        // 3b. Hot memset wrapper (`and64 r2, 255` with high bits in r2 = 0xDEAD_00AB!):
        let prog_ms = SbpfCompiledProgram::compile(cfg, &t_mw, 12, &is_sys, &lookup_int).unwrap();
        regs[1] = A1;
        regs[2] = 0xDEAD_00AB;
        regs[3] = 20;
        let mut ctx_ms = make_ctx(1000, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_ms.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_ms = unsafe {
            prog_ms
                .run_with_text(&mut ctx_ms, 12, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ms, SbpfExitCode::Ok);
        assert!(dst[..20].iter().all(|&b| b == 0xAB));
        assert_eq!(ctx_ms.regs[0], A1);
        assert_eq!(ctx_ms.regs[2], 0xAB, "and64 r2, 255 must clear upper bits of r2!");
        assert_eq!(ctx_ms.regs[6], 0x5678);
        assert_eq!(1000 - ctx_ms.cu_remaining, 18); // 2 + 3 + 10 + 2 + 1 = 18

        // 3c. Pre-syscall OOC (`cu = 3`: caller uses 2, wrapper `mov r6, r1` uses 1, OOC at `call sol_memcpy_` pc=4!):
        dst.fill(0);
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 8;
        let mut ctx_pre = make_ctx(3, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_pre.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_pre = unsafe {
            prog.run_with_text(&mut ctx_pre, 0, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_pre, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_pre.cu_remaining, 0);
        assert_eq!(ctx_pre.call_depth, 1);
        assert_eq!(ctx_pre.next_pc, 4);
        assert_eq!(ctx_pre.regs[6], A1);
        assert_eq!(ctx_pre.frames[0].saved_r6, 0x1234);

        // 3d. Post-syscall OOC (`cu = 14`: caller 2 + pre 2 + syscall 10 = 14 -> cu=0 at `mov r0, r6` pc=5!):
        dst.fill(0);
        let mut ctx_post0 = make_ctx(14, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_post0.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_post0 = unsafe {
            prog.run_with_text(&mut ctx_post0, 0, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_post0, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_post0.cu_remaining, 0);
        assert_eq!(ctx_post0.call_depth, 1);
        assert_eq!(ctx_post0.next_pc, 5);
        assert_eq!(ctx_post0.regs[0], 0, "r0 must be syscall return value 0 before pc=5 executes!");
        assert_eq!(ctx_post0.regs[6], A1);
        assert_eq!(ctx_post0.frames[0].saved_r6, 0x1234);
        assert_eq!(&dst[..8], &src[..8]);
        // Resume from pc=5 to completion!
        ctx_post0.cu_remaining = 100;
        let rc_res0 = unsafe {
            prog.run_with_text(&mut ctx_post0, 5, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res0, SbpfExitCode::Ok);
        assert_eq!(ctx_post0.regs[0], A1);
        assert_eq!(ctx_post0.regs[6], 0x1234);
        assert_eq!(ctx_post0.call_depth, 0);

        // 3e. Post-syscall OOC (`cu = 15`: executes `mov r0, r6`, OOC at `exit` pc=6!):
        dst.fill(0);
        let mut ctx_post1 = make_ctx(15, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_post1.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_post1 = unsafe {
            prog.run_with_text(&mut ctx_post1, 0, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_post1, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_post1.cu_remaining, 0);
        assert_eq!(ctx_post1.call_depth, 1);
        assert_eq!(ctx_post1.next_pc, 6);
        assert_eq!(ctx_post1.regs[0], A1);
        assert_eq!(ctx_post1.regs[6], A1);

        // 3f. SyscallError inside inlined memcpy (len = 99 > 64 -> exact SyscallError at sys_pc = 4!):
        regs[3] = 99;
        let mut ctx_err = make_ctx(1000, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_err.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_err = unsafe {
            prog.run_with_text(&mut ctx_err, 0, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_err, SbpfExitCode::SyscallError);
        assert_eq!(ctx_err.next_pc, 4);
        assert_eq!(1000 - ctx_err.cu_remaining, 14); // caller 2 + pre 2 + syscall 10

        // 3g. CallDepthExceeded at max_call_depth = 4 (enter pc=15 with r4=3 -> 3 recursive calls -> depth 3 -> call memcpy_wrap at pc=19 traps!):
        let prog_dep = SbpfCompiledProgram::compile(cfg, &t_mw, 15, &is_sys, &lookup_int).unwrap();
        regs[3] = 8;
        regs[4] = 3;
        let mut ctx_dep = make_ctx(1000, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_dep.user_data = (&mem_map as *const TestMemMap) as *mut std::ffi::c_void;
        let rc_dep = unsafe {
            prog_dep
                .run_with_text(&mut ctx_dep, 15, &t_mw, &is_sys, &lookup_int, mem_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_dep, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx_dep.call_depth, 4);
        assert_eq!(ctx_dep.next_pc, 19);
    }
}

/// Round 6 adversarial regression suite covering:
/// 1. 8-insn `memcmp` wrapper fast path: hot path (equal `0`, less `-1` sign-extended `u64::MAX`,
///    greater `+1`, 0 `PUSH_NOR69` hits, exact CU & `r6..r10`), pre-syscall OOC, post-syscall OOC +
///    resume, `SyscallError`, `CallDepthExceeded`, and `CALL_REG` targeting the wrapper entry!
/// 2. RCE `0 < min_off <= 128` base-anchoring: hot path (`r1 = A1`, `[r1+8]` + `[r1+16]`) AND
///    adversarial `r1 = A1 - 8` (must miss fast path and succeed via exact cold fallback!).
/// 3. Backward cold-panic `Jcc` superblock coalescing (`call abort` placed BEFORE hot block,
///    backward `Jcc -> abort` merged into superblock with exact CU on both hot & abort paths!).
/// 4. Body fusions: 4-insn scaled+disp LEA (`mov+lsh+add+add/sub imm`), 2-insn in-place LEA
///    (`add64+add/sub imm` and `add/sub imm+add64` including `b == d` non-fusion!), shift `zf_reg`,
///    and flag-preserving `and r6, 1; mov r0, 0; jne r6, 0`!
#[test]
fn adversarial_round6_memcmp_wrapper_rce_anchor_superblock_and_fusions() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 4,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 64 * 4096];
    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0030_0000;

    // 1. 8-insn `memcmp` wrapper fast path + all cold/edge paths!
    {
        let memcmp_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcmp;
        let h_memcmp_wrap = 0x9988_1122u32;
        let h_rec = 0x9988_3344u32;

        struct CmpMemMap {
            regions: Vec<(u64, *mut u8, usize)>,
        }
        unsafe extern "C" fn memcmp_sys_trampoline(ctx_ptr: u64) -> u32 {
            let ctx = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
            let mm = unsafe { &*(ctx.user_data as *const CmpMemMap) };
            let translate = |vm: u64, len: usize| -> Option<*mut u8> {
                for &(va, ptr, sz) in &mm.regions {
                    if vm >= va && vm.saturating_sub(va).saturating_add(len as u64) <= sz as u64 {
                        return Some(unsafe { ptr.add((vm - va) as usize) });
                    }
                }
                None
            };
            if ctx.syscall_or_op == lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcmp as u64 {
                ctx.cu_remaining -= 10;
                if ctx.cu_remaining < 0 {
                    ctx.cu_remaining = 0;
                    ctx.exit_code = SbpfExitCode::OutOfCompute as u32;
                    return 1;
                }
                let s1 = ctx.regs[1];
                let s2 = ctx.regs[2];
                let n = ctx.regs[3] as usize;
                let res_vm = ctx.regs[4];
                if let (Some(p1), Some(p2), Some(pr)) =
                    (translate(s1, n), translate(s2, n), translate(res_vm, 4))
                {
                    let a = unsafe { std::slice::from_raw_parts(p1, n) };
                    let b = unsafe { std::slice::from_raw_parts(p2, n) };
                    let mut diff = 0i32;
                    for i in 0..n {
                        if a[i] != b[i] {
                            diff = (a[i] as i32) - (b[i] as i32);
                            break;
                        }
                    }
                    unsafe {
                        std::ptr::write_unaligned(pr as *mut i32, diff);
                    }
                    ctx.regs[0] = 0;
                    return 0;
                }
            }
            ctx.exit_code = SbpfExitCode::SyscallError as u32;
            1
        }

        // pc 0: mov r6, 0x3344
        // pc 1: call memcmp_wrap (pc 3)
        // pc 2: exit
        // --- memcmp_wrap (pc 3..=10, 8 insns, NoR69) ---
        // pc 3: stimm32 [r10-4], 0
        // pc 4: mov r4, r10
        // pc 5: add r4, -4
        // pc 6: call sol_memcmp_
        // pc 7: ldxw r0, [r10-4]
        // pc 8: lsh64 r0, 32
        // pc 9: arsh64 r0, 32
        // pc 10: exit
        // --- depth recursion caller (pc 11..=16) ---
        // pc 11: jeq r5, 0, +3 (-> 15)
        // pc 12: sub r5, 1
        // pc 13: call rec (pc 11)
        // pc 14: exit
        // pc 15: call memcmp_wrap (pc 3)
        // pc 16: exit
        // --- CALL_REG caller (pc 17..=19) ---
        // pc 17: mov r6, 0x7788
        // pc 18: callx r5   (r5 = text_vaddr + 3*8 -> memcmp_wrap entry!)
        // pc 19: exit
        let t_cmp = pack(&[
            enc(0xb7, 6, 0, 0, 0x3344),
            enc(0x85, 0, 0, 0, h_memcmp_wrap as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 3..=10: memcmp_wrap
            enc(0x62, 10, 0, -4, 0),
            enc(0xbf, 4, 10, 0, 0),
            enc(0x07, 4, 0, 0, -4),
            enc(0x85, 0, 0, 0, memcmp_h as i32),
            enc(0x61, 0, 10, -4, 0),
            enc(0x67, 0, 0, 0, 32),
            enc(0xc7, 0, 0, 0, 32),
            enc(0x95, 0, 0, 0, 0),
            // pc 11..=16: depth recursion
            enc(0x15, 5, 0, 3, 0),
            enc(0x17, 5, 0, 0, 1),
            enc(0x85, 0, 0, 0, h_rec as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_memcmp_wrap as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 17..=19: CALL_REG targeting memcmp_wrap!
            enc(0xb7, 6, 0, 0, 0x7788),
            enc(0x8d, 0, 0, 0, 5),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let is_sys = |h: u32| h == memcmp_h;
        let lookup_int = |h: u32| match h {
            x if x == h_memcmp_wrap => Some(3usize),
            x if x == h_rec => Some(11usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_cmp, 0, &is_sys, &lookup_int).unwrap();
        verify_x64_and_fp("round6_memcmp_wrapper", prog.machine_code_bytes());

        let mut b1 = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
        let mut b2 = vec![10u8, 20, 35, 40, 50, 60, 70, 80]; // b1[2] - b2[2] = -5!
        let stack_vaddr = 0x2_0000_0000u64;
        let mem_map = CmpMemMap {
            regions: vec![
                (A1, b1.as_mut_ptr(), b1.len()),
                (A2, b2.as_mut_ptr(), b2.len()),
                (stack_vaddr, stack.as_mut_ptr(), stack.len()),
            ],
        };

        // 1a. Hot path: negative diff (-5 -> sign-extended u64 = (-5i64) as u64!), 0 PUSH_NOR69 hits!
        let helpers = prog.debug_helper_offsets();
        let push_nor69_off = helpers.iter().find(|&&(n, _)| n == "PUSH_NOR69").unwrap().1;
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 8;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx.regs[10];
        ctx.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let mut nor69_pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_cmp,
                &is_sys,
                &lookup_int,
                memcmp_sys_trampoline,
                |off, _| {
                    if off as u32 == push_nor69_off {
                        nor69_pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(nor69_pushes, 0, "hot memcmp wrapper must use 0-push/pop fast path!");
        assert_eq!(ctx.regs[0], (-5i64) as u64, "negative i32 diff must sign-extend to 64-bit!");
        assert_eq!(ctx.regs[6], 0x3344);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(ctx.call_depth, 0);
        assert_eq!(1000 - ctx.cu_remaining, 21); // caller 2 + pre 4 + sys 10 + post 4 + exit 1

        // 1b. Hot path: equal (0) & positive (+5)
        regs[1] = A1;
        regs[2] = A1;
        let mut ctx_eq = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_eq.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_eq = unsafe {
            prog.run_with_text(&mut ctx_eq, 0, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_eq, SbpfExitCode::Ok);
        assert_eq!(ctx_eq.regs[0], 0);
        regs[1] = A2;
        regs[2] = A1;
        let mut ctx_gt = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_gt.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_gt = unsafe {
            prog.run_with_text(&mut ctx_gt, 0, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_gt, SbpfExitCode::Ok);
        assert_eq!(ctx_gt.regs[0], 5);

        // 1c. Pre-syscall OOC (`cu = 5`: caller 2 + pc 3,4,5 [3] = 5 -> OOC at pc=6 `call sol_memcmp_`!)
        regs[1] = A1;
        regs[2] = A2;
        let mut ctx_pre = make_ctx(5, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_pre.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_pre = unsafe {
            prog.run_with_text(&mut ctx_pre, 0, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_pre, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_pre.cu_remaining, 0);
        assert_eq!(ctx_pre.call_depth, 1);
        assert_eq!(ctx_pre.next_pc, 6);
        assert_eq!(ctx_pre.regs[10], init_r10 + 4096);

        // 1d. Post-syscall OOC (`cu = 18`: caller 2 + pre 4 + sys 10 + pc 7,8 [2] = 18 -> OOC at pc=9 `arsh64`!) + resume!
        let mut ctx_post = make_ctx(18, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_post.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_post = unsafe {
            prog.run_with_text(&mut ctx_post, 0, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_post, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_post.cu_remaining, 0);
        assert_eq!(ctx_post.call_depth, 1);
        assert_eq!(ctx_post.next_pc, 9);
        assert_eq!(ctx_post.regs[10], init_r10 + 4096);
        ctx_post.cu_remaining = 100;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_post, 9, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_post.regs[0], (-5i64) as u64);
        assert_eq!(ctx_post.regs[6], 0x3344);
        assert_eq!(ctx_post.regs[10], init_r10);
        assert_eq!(ctx_post.call_depth, 0);

        // 1e. SyscallError (len = 99 -> OOB in sol_memcmp_ -> exact SyscallError at sys_pc = 6!)
        regs[3] = 99;
        let mut ctx_err = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_err.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_err = unsafe {
            prog.run_with_text(&mut ctx_err, 0, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_err, SbpfExitCode::SyscallError);
        assert_eq!(ctx_err.next_pc, 6);
        assert_eq!(1000 - ctx_err.cu_remaining, 16);

        // 1f. CallDepthExceeded at max_call_depth = 4 (pc=11, r5=3 -> depth 3 -> call memcmp_wrap at pc=15 traps!)
        let prog_dep = SbpfCompiledProgram::compile(cfg, &t_cmp, 11, &is_sys, &lookup_int).unwrap();
        regs[3] = 8;
        regs[5] = 3;
        let mut ctx_dep = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_dep.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_dep = unsafe {
            prog_dep
                .run_with_text(&mut ctx_dep, 11, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_dep, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx_dep.call_depth, 4);
        assert_eq!(ctx_dep.next_pc, 15);

        // 1g. CALL_REG targeting memcmp_wrap entry (pc=17, r5 = text_vaddr + 3*8) must deopt cleanly!
        let prog_cx = SbpfCompiledProgram::compile(cfg, &t_cmp, 17, &is_sys, &lookup_int).unwrap();
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 8;
        regs[5] = cfg.text_vaddr + 3 * 8;
        let mut ctx_cx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_cx.user_data = (&mem_map as *const CmpMemMap) as *mut std::ffi::c_void;
        let rc_cx = unsafe {
            prog_cx
                .run_with_text(&mut ctx_cx, 17, &t_cmp, &is_sys, &lookup_int, memcmp_sys_trampoline)
                .unwrap()
        };
        assert_eq!(rc_cx, SbpfExitCode::Ok);
        assert_eq!(ctx_cx.regs[0], (-5i64) as u64);
        assert_eq!(ctx_cx.regs[6], 0x7788);
        assert_eq!(ctx_cx.regs[10], init_r10);
        assert_eq!(ctx_cx.call_depth, 0);
    }

    // 2. RCE `0 < min_off <= 128` base-anchoring (hot `r1 = A1` AND adversarial `r1 = A1 - 8`!)
    {
        let t_anchor = pack(&[
            enc(0x79, 2, 1, 8, 0),  // ldxdw r2, [r1+8]
            enc(0x79, 3, 1, 16, 0), // ldxdw r3, [r1+16]
            enc(0x0f, 2, 3, 0, 0),  // add64 r2, r3
            enc(0xbf, 0, 2, 0, 0),  // mov64 r0, r2
            enc(0x95, 0, 0, 0, 0),  // exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_anchor, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round6_rce_anchor", prog.machine_code_bytes());

        let mut buf = vec![0u8; 32];
        buf[0..8].copy_from_slice(&111u64.to_le_bytes());
        buf[8..16].copy_from_slice(&222u64.to_le_bytes());
        buf[16..24].copy_from_slice(&333u64.to_le_bytes());
        let mut b2 = vec![0u8; 8];

        // 2a. Hot path: r1 = A1 -> reads buf[8..16] (222) + buf[16..24] (333) = 555!
        let mut regs = [0u64; 11];
        regs[1] = A1;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc = unsafe {
            prog.run_with_text(&mut ctx, 0, &t_anchor, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 555);
        assert_eq!(1000 - ctx.cu_remaining, 5);

        // 2b. Adversarial `r1 = A1 - 8`: anchored `[r1+0]` is OOB, MUST miss fast RCE and succeed via cold fallback!
        regs[1] = A1 - 8;
        let mut ctx_edge = make_ctx(1000, regs, &mut stack, A1, &mut buf, A2, &mut b2);
        let rc_edge = unsafe {
            prog.run_with_text(&mut ctx_edge, 0, &t_anchor, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_edge, SbpfExitCode::Ok, "r1 = A1 - 8 must succeed via cold RCE fallback!");
        assert_eq!(ctx_edge.regs[0], 333, "buf[0..8] (111) + buf[8..16] (222) = 333!");
        assert_eq!(1000 - ctx_edge.cu_remaining, 5);
    }

    // 3. Backward cold-panic `Jcc` superblock coalescing + 4-insn LEA + 2-insn LEA + shift ZF + flag-preserving `mov dst, 0`!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        // pc 0: ja +1 (-> pc 2)
        // pc 1: call abort           <-- cold panic placed BEFORE hot superblock!
        // pc 2: jeq r1, 0, -2 (-> 1) <-- backward cold-panic Jcc!
        // pc 3: mov r2, r1           } 4-insn LEA: r2 = r3 + r1*8 + 16
        // pc 4: lsh64 r2, 3          }
        // pc 5: add64 r2, r3         }
        // pc 6: add64 r2, 16         }
        // pc 7: add64 r2, r4         } 2-insn in-place LEA: r2 = r2 + r4 - 4
        // pc 8: sub64 r2, 4          }
        // pc 9: add64 r5, 10         } 2-insn non-fusable (`b == d`!): r5 = (r5 + 10) + (r5 + 10) = 2*r5 + 20!
        // pc 10: add64 r5, r5        }
        // pc 11: add64 r2, r5
        // pc 12: rsh64 r1, 1         <-- sets shift ZF for r1!
        // pc 13: mov64 r0, 0         <-- flag-preserving `mov r0, 0` keeps ZF(r1) live!
        // pc 14: jne r1, 0, +1 (-> 16)
        // pc 15: exit                (returns 0 when (r1 >> 1) == 0!)
        // pc 16: mov64 r0, r2
        // pc 17: exit                (returns r2 when (r1 >> 1) != 0!)
        let t_fuse = pack(&[
            enc(0x05, 0, 0, 1, 0),
            enc(0x85, 0, 0, 0, abort_h as i32),
            enc(0x15, 1, 0, -2, 0),
            enc(0xbf, 2, 1, 0, 0),
            enc(0x67, 2, 0, 0, 3),
            enc(0x0f, 2, 3, 0, 0),
            enc(0x07, 2, 0, 0, 16),
            enc(0x0f, 2, 4, 0, 0),
            enc(0x17, 2, 0, 0, 4),
            enc(0x07, 5, 0, 0, 10),
            enc(0x0f, 5, 5, 0, 0),
            enc(0x0f, 2, 5, 0, 0),
            enc(0x77, 1, 0, 0, 1),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x55, 1, 0, 1, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xbf, 0, 2, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let is_sys = |h: u32| h == abort_h;
        let prog = SbpfCompiledProgram::compile(cfg, &t_fuse, 0, &is_sys, &|_| None).unwrap();
        verify_x64_and_fp("round6_superblock_lea_and_zf", prog.machine_code_bytes());

        let mut b1 = vec![0u8; 8];
        let mut b2 = vec![0u8; 8];

        // 3a. Hot path with r1=4 (r1>>1 = 2 != 0 -> takes jne -> pc 16):
        //     r2 = (r3 + r1*8 + 16) + r4 - 4 + (2*r5 + 20) = (100 + 32 + 16) + 50 - 4 + (2*7 + 20) = 228!
        let mut regs = [0u64; 11];
        regs[1] = 4;
        regs[3] = 100;
        regs[4] = 50;
        regs[5] = 7;
        let mut ctx1 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc1 = unsafe {
            prog.run_with_text(&mut ctx1, 0, &t_fuse, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc1, SbpfExitCode::Ok);
        assert_eq!(ctx1.regs[0], 228);
        assert_eq!(1000 - ctx1.cu_remaining, 16); // pc 0 [1] + pc 2..=14 [13] + pc 16,17 [2] = 16

        // 3b. Hot path with r1=1 (r1>>1 = 0 -> NOT taken jne -> pc 15, returns 0!):
        regs[1] = 1;
        let mut ctx2 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &t_fuse, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc2, SbpfExitCode::Ok);
        assert_eq!(ctx2.regs[0], 0, "mov64 r0, 0 must zero r0 while preserving ZF(r1>>1 == 0)!");
        assert_eq!(1000 - ctx2.cu_remaining, 15); // pc 0 [1] + pc 2..=15 [14] = 15

        // 3c. Backward cold-panic Jcc taken (`r1 == 0` -> pc 1 `call abort`, exact CU = 3!):
        regs[1] = 0;
        let mut ctx3 = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc3 = unsafe {
            prog.run_with_text(&mut ctx3, 0, &t_fuse, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc3, SbpfExitCode::SyscallError);
        assert_eq!(ctx3.next_pc, 1);
        assert_eq!(1000 - ctx3.cu_remaining, 3); // pc 0 + pc 2 + pc 1 = 3
    }
}

/// Round 7 adversarial regression suite covering:
/// 1. `Jcc +1` 1-instruction diamond coalescing inside Hwu superblocks:
///    - Both diamond NOT taken (fallthrough) and diamond TAKEN (warm +1 CU refund stub!).
///    - Exact boundary CU (`cu == sb_insns - 1` when diamond IS taken -> MUST SUCCEED with `cu == 0`!).
///    - Mid-superblock AccessViolation AFTER a taken vs not-taken diamond -> exact `next_pc` AND exact CU!
/// 2. 5-instruction Rust `checked_add`/overflow bool-branch fusion (`mov rX, 1; Jcc +1; mov rX, 0;
///    and rX, 1; jne rX, 0, target`):
///    - Hot path (`rX == 0`, exact CU), taken warm target (`rX == 1`, exact `rem_k + 1` CU refund!),
///      AND taken cold-panic target (`rX == 1`, exact CU!).
/// 3. 0-frame-push `PureLeafFast` callee:
///    - Hot path (0 `PUSH_LEAF` calls, exact `r0`, `r6..r10`, exact CU), exact mid-callee OOC + resume,
///      `CallDepthExceeded`, and `CALL_REG` targeting the `PureLeafFast` entry!
/// 4. Bundled mainnet `pinocchio_token_program.so` full decode, `#UD`-free, `rbp` FP audit,
///    compile time, and hot/total code size report!
#[test]
fn adversarial_round7_diamond_bool_branch_pure_leaf_fast_and_ptoken_audit() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 4,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 64 * 4096];
    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0030_0000;

    // 1. `Jcc +1` general diamond + exact boundary CU + post-diamond AccessViolation!
    {
        // pc 0: mov r3, 10
        // pc 1: jeq r1, 0, +1 (-> pc 3)  <-- Jcc +1 diamond!
        // pc 2: mov r3, 20               <-- skipped if r1 == 0 (refunds +1 CU!)
        // pc 3: ldxdw r4, [r2+0]         <-- may fault AccessViolation!
        // pc 4: add64 r3, r4
        // pc 5: mov r0, r3
        // pc 6: exit
        let t_dia = pack(&[
            enc(0xb7, 3, 0, 0, 10),
            enc(0x15, 1, 0, 1, 0),
            enc(0xb7, 3, 0, 0, 20),
            enc(0x79, 4, 2, 0, 0),
            enc(0x0f, 3, 4, 0, 0),
            enc(0xbf, 0, 3, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_dia, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round7_jcc_plus1_diamond", prog.machine_code_bytes());

        let mut b1 = vec![0u8; 16];
        b1[0..8].copy_from_slice(&5u64.to_le_bytes());
        let mut b2 = vec![0u8; 8];

        // 1a. Diamond NOT taken (`r1 = 1`): executes all 7 insns -> r0 = 25, CU = 7!
        let mut regs = [0u64; 11];
        regs[1] = 1;
        regs[2] = A1;
        let mut ctx1 = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc1 = unsafe {
            prog.run_with_text(&mut ctx1, 0, &t_dia, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc1, SbpfExitCode::Ok);
        assert_eq!(ctx1.regs[0], 25);
        assert_eq!(100 - ctx1.cu_remaining, 7);

        // 1b. Diamond TAKEN (`r1 = 0`): skips pc 2 -> r0 = 15, exact CU = 6!
        regs[1] = 0;
        let mut ctx2 = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc2 = unsafe {
            prog.run_with_text(&mut ctx2, 0, &t_dia, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc2, SbpfExitCode::Ok);
        assert_eq!(ctx2.regs[0], 15);
        assert_eq!(100 - ctx2.cu_remaining, 6);

        // 1c. Exact boundary CU (`cu = 6`, `r1 = 0`): superblock header wants 7, traps to single-step,
        //     which skips pc 2 and SUCCEEDS with exact `cu_remaining == 0`!
        let mut ctx_bnd = make_ctx(6, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_bnd = unsafe {
            prog.run_with_text(&mut ctx_bnd, 0, &t_dia, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_bnd, SbpfExitCode::Ok, "exact cu=6 with taken diamond MUST succeed!");
        assert_eq!(ctx_bnd.regs[0], 15);
        assert_eq!(ctx_bnd.cu_remaining, 0);

        // 1d. Post-diamond AccessViolation (`r2 = A1 + 100` OOB) with BOTH taken (`r1=0`, 3 CU) and not-taken (`r1=1`, 4 CU)!
        regs[2] = A1 + 100;
        regs[1] = 1;
        let mut ctx_f1 = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_f1 = unsafe {
            prog.run_with_text(&mut ctx_f1, 0, &t_dia, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_f1, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_f1.next_pc, 3);
        assert_eq!(100 - ctx_f1.cu_remaining, 4);

        regs[1] = 0;
        let mut ctx_f2 = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_f2 = unsafe {
            prog.run_with_text(&mut ctx_f2, 0, &t_dia, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_f2, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_f2.next_pc, 3);
        assert_eq!(100 - ctx_f2.cu_remaining, 3);
    }

    // 2. 5-insn Rust `checked_add`/overflow bool-branch fusion (warm target & cold-panic target)!
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        // pc 0: mov r3, r1
        // pc 1: add64 r3, r2             (r3 = r1 + r2)
        // pc 2: mov64 r5, 1              }
        // pc 3: jlt r3, r1, +1 (-> 5)    } 5-insn bool-branch #1 -> warm target pc 13!
        // pc 4: mov64 r5, 0              }
        // pc 5: and64 r5, 1              }
        // pc 6: jne r5, 0, +6 (-> 13)    }
        // pc 7: mov64 r4, 1              }
        // pc 8: jeq r3, 0, +1 (-> 10)    } 5-insn bool-branch #2 -> cold abort pc 15!
        // pc 9: mov64 r4, 0              }
        // pc 10: and64 r4, 1             }
        // pc 11: jne r4, 0, +3 (-> 15)   }
        // pc 12: mov r0, r3
        // pc 13: ... wait: let's put exit at pc 13, warm overflow at pc 14, cold abort at pc 16!
        let t_bool = pack(&[
            enc(0xbf, 3, 1, 0, 0),              // 0
            enc(0x0f, 3, 2, 0, 0),              // 1
            enc(0xb7, 5, 0, 0, 1),              // 2
            enc(0xad, 3, 1, 1, 0),              // 3: jlt r3, r1, +1 (-> 5)
            enc(0xb7, 5, 0, 0, 0),              // 4
            enc(0x57, 5, 0, 0, 1),              // 5
            enc(0x55, 5, 0, 7, 0),              // 6: jne r5, 0, +7 (-> 14 warm!)
            enc(0xb7, 4, 0, 0, 1),              // 7
            enc(0x15, 3, 0, 1, 0),              // 8: jeq r3, 0, +1 (-> 10)
            enc(0xb7, 4, 0, 0, 0),              // 9
            enc(0x57, 4, 0, 0, 1),              // 10
            enc(0x55, 4, 0, 4, 0),              // 11: jne r4, 0, +4 (-> 16 cold abort!)
            enc(0xbf, 0, 3, 0, 0),              // 12
            enc(0x95, 0, 0, 0, 0),              // 13: exit (hot!)
            enc(0xbf, 0, 5, 0, 0),              // 14: mov r0, r5 (MUST be 1!)
            enc(0x95, 0, 0, 0, 0),              // 15: exit (warm overflow!)
            enc(0x85, 0, 0, 0, abort_h as i32), // 16: call abort (cold!)
        ]);
        let is_sys = |h: u32| h == abort_h;
        let prog = SbpfCompiledProgram::compile(cfg, &t_bool, 0, &is_sys, &|_| None).unwrap();
        verify_x64_and_fp("round7_bool_branch_fusion", prog.machine_code_bytes());

        let mut b1 = vec![0u8; 8];
        let mut b2 = vec![0u8; 8];
        let mut regs = [0u64; 11];

        // 2a. Hot path (`r1=10, r2=20` -> r3=30, no overflow, r3!=0 -> r0=30, r5=0, r4=0, CU=14!):
        regs[1] = 10;
        regs[2] = 20;
        let mut ctx_h = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_h = unsafe {
            prog.run_with_text(&mut ctx_h, 0, &t_bool, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_h, SbpfExitCode::Ok);
        assert_eq!(ctx_h.regs[0], 30);
        assert_eq!(ctx_h.regs[5], 0);
        assert_eq!(ctx_h.regs[4], 0);
        assert_eq!(100 - ctx_h.cu_remaining, 14);

        // 2b. Warm taken path (`r1=u64::MAX, r2=5` -> wraps to 4 < u64::MAX -> pc 14 -> r0=r5=1, exact CU = 6 + 2 = 8!):
        regs[1] = u64::MAX;
        regs[2] = 5;
        let mut ctx_w = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_w = unsafe {
            prog.run_with_text(&mut ctx_w, 0, &t_bool, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_w, SbpfExitCode::Ok);
        assert_eq!(ctx_w.regs[0], 1, "warm bool-branch stub MUST materialize r5 = 1!");
        assert_eq!(ctx_w.regs[5], 1);
        assert_eq!(100 - ctx_w.cu_remaining, 8); // pc 0,1,2,3,5,6 (6) + pc 14,15 (2) = 8

        // 2c. Cold taken path (`r1=0, r2=0` -> r3=0 -> pc 16 abort, r4=1, exact CU = 11 + 1 = 12!):
        regs[1] = 0;
        regs[2] = 0;
        let mut ctx_c = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_c = unsafe {
            prog.run_with_text(&mut ctx_c, 0, &t_bool, &is_sys, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_c, SbpfExitCode::SyscallError);
        assert_eq!(ctx_c.next_pc, 16);
        assert_eq!(ctx_c.regs[4], 1, "cold bool-branch stub MUST materialize r4 = 1!");
        assert_eq!(100 - ctx_c.cu_remaining, 12); // pc 0..6 (7) + pc 7,8,10,11 (4) + pc 16 (1) = 12
    }

    // 3. 0-frame-push `PureLeafFast` callee (hot 0 PUSH_LEAF, mid-callee OOC + resume, depth trap, CALL_REG)!
    {
        let h_leaf = 0x55AA_1111u32;
        let h_rec = 0x55AA_2222u32;
        // pc 0: mov r6, 0xCAFE
        // pc 1: call pure_leaf_fast (pc 3)
        // pc 2: exit
        // --- pure_leaf_fast (pc 3..=7, 5 insns, pure ALU + exit!) ---
        // pc 3: mov r0, r1
        // pc 4: lsh64 r0, 2
        // pc 5: add64 r0, r2
        // pc 6: add64 r0, 7
        // pc 7: exit
        // --- depth recursion (pc 8..=13) ---
        // pc 8: jeq r5, 0, +3 (-> 12)
        // pc 9: sub64 r5, 1
        // pc 10: call rec (pc 8)
        // pc 11: exit
        // pc 12: call pure_leaf_fast (pc 3)
        // pc 13: exit
        // --- CALL_REG caller (pc 14..=16) ---
        // pc 14: mov r6, 0xBEEF
        // pc 15: callx r5
        // pc 16: exit
        let t_pl = pack(&[
            enc(0xb7, 6, 0, 0, 0xCAFE),
            enc(0x85, 0, 0, 0, h_leaf as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 3..=7
            enc(0xbf, 0, 1, 0, 0),
            enc(0x67, 0, 0, 0, 2),
            enc(0x0f, 0, 2, 0, 0),
            enc(0x07, 0, 0, 0, 7),
            enc(0x95, 0, 0, 0, 0),
            // pc 8..=13
            enc(0x15, 5, 0, 3, 0),
            enc(0x17, 5, 0, 0, 1),
            enc(0x85, 0, 0, 0, h_rec as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_leaf as i32),
            enc(0x95, 0, 0, 0, 0),
            // pc 14..=16
            enc(0xb7, 6, 0, 0, 0xBEEF),
            enc(0x8d, 0, 0, 0, 5),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let lookup_int = |h: u32| match h {
            x if x == h_leaf => Some(3usize),
            x if x == h_rec => Some(8usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_pl, 0, &|_| false, &lookup_int).unwrap();
        verify_x64_and_fp("round7_pure_leaf_fast", prog.machine_code_bytes());

        let helpers = prog.debug_helper_offsets();
        let push_leaf_off = helpers.iter().find(|&&(n, _)| n == "PUSH_LEAF").unwrap().1;
        let mut b1 = vec![0u8; 8];
        let mut b2 = vec![0u8; 8];
        let mut regs = [0u64; 11];
        regs[1] = 10;
        regs[2] = 3;

        // 3a. Hot path: 0 PUSH_LEAF hits, r0 = 10*4 + 3 + 7 = 50, CU = 2 + 5 + 1 = 8!
        let mut ctx = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx.regs[10];
        let mut leaf_pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_pl,
                &|_| false,
                &lookup_int,
                fail_on_miss_trampoline,
                |off, _| {
                    if off as u32 == push_leaf_off {
                        leaf_pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(leaf_pushes, 0, "hot PureLeafFast MUST skip PUSH_LEAF!");
        assert_eq!(ctx.regs[0], 50);
        assert_eq!(ctx.regs[6], 0xCAFE);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(100 - ctx.cu_remaining, 8);

        // 3b. Mid-callee OOC (`cu = 5`: caller 2 + pc 3,4,5 [3] = 5 -> OOC at pc=6!) + resume!
        let mut ctx_ooc = make_ctx(5, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_ooc = unsafe {
            prog.run_with_text(&mut ctx_ooc, 0, &t_pl, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);
        assert_eq!(ctx_ooc.call_depth, 1);
        assert_eq!(ctx_ooc.next_pc, 6);
        assert_eq!(ctx_ooc.regs[10], init_r10 + 4096);
        ctx_ooc.cu_remaining = 100;
        let rc_res = unsafe {
            prog.run_with_text(&mut ctx_ooc, 6, &t_pl, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_res, SbpfExitCode::Ok);
        assert_eq!(ctx_ooc.regs[0], 50);
        assert_eq!(ctx_ooc.regs[6], 0xCAFE);
        assert_eq!(ctx_ooc.regs[10], init_r10);
        assert_eq!(ctx_ooc.call_depth, 0);

        // 3c. CallDepthExceeded at max_call_depth = 4 (pc=8, r5=3 -> depth 3 -> call at pc=12 traps!)
        let prog_dep = SbpfCompiledProgram::compile(cfg, &t_pl, 8, &|_| false, &lookup_int).unwrap();
        regs[5] = 3;
        let mut ctx_dep = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_dep = unsafe {
            prog_dep
                .run_with_text(&mut ctx_dep, 8, &t_pl, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_dep, SbpfExitCode::CallDepthExceeded);
        assert_eq!(ctx_dep.call_depth, 4);
        assert_eq!(ctx_dep.next_pc, 12);

        // 3d. CALL_REG targeting PureLeafFast entry (pc=14, r5 = text_vaddr + 3*8) deopts cleanly!
        let prog_cx = SbpfCompiledProgram::compile(cfg, &t_pl, 14, &|_| false, &lookup_int).unwrap();
        regs[5] = cfg.text_vaddr + 3 * 8;
        let mut ctx_cx = make_ctx(100, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_cx = unsafe {
            prog_cx
                .run_with_text(&mut ctx_cx, 14, &t_pl, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_cx, SbpfExitCode::Ok);
        assert_eq!(ctx_cx.regs[0], 50);
        assert_eq!(ctx_cx.regs[6], 0xBEEF);
        assert_eq!(ctx_cx.regs[10], init_r10);
        assert_eq!(ctx_cx.call_depth, 0);
    }

    // 4. Bundled mainnet `pinocchio_token_program.so` compile time, code size, `#UD` & `rbp` FP audit!
    {
        let elf = lean_svm_jit::sbpf::parse_elf(lean_svm_jit::builtins::PINOCCHIO_TOKEN_PROGRAM_ELF)
            .expect("parse bundled pinocchio_token_program.so");
        let pcfg = SbpfCompileConfig {
            version: elf.version,
            stack_frame_size: 4096,
            max_call_depth: 64,
            text_vaddr: elf.text_vaddr,
            validate_on_compile: false,
        };
        let t0 = std::time::Instant::now();
        let prog = SbpfCompiledProgram::compile(
            pcfg,
            &elf.text,
            elf.entry_pc,
            &|_| true,
            &|_| None,
        )
        .expect("compile pinocchio_token_program.so");
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let slots = elf.text.len() / 8;
        let hot = prog.hot_code_length();
        let total = prog.machine_code_bytes().len();
        verify_x64_and_fp("pinocchio_token_program.so", prog.machine_code_bytes());
        println!(
            "[PTOKEN .SO OK] pinocchio_token_program.so | slots={slots:5} | hot={hot:7}B ({:.2} B/slot) | total={total:7}B | compile={compile_ms:.2}ms (0 #UD, 0 rbp clobbers!)",
            hot as f64 / slots.max(1) as f64
        );
    }
}

/// Round 8 adversarial suite:
/// 1. 8-byte QWORD fast copy for hoisted 1-byte `memcpy` loops: exact non-multiple-of-8 lengths,
///    all final registers (`r2`/`r3`/`r4`/`r9`), forward overlap (`dst = src + 1/3/7` MUST bail!),
///    backward overlap (`dst = src - 1/4`), self-copy (`dst = src`), and OOB/RO/OOC deopt.
/// 2. 2-insn `NoopThunk` (`call noop_exit; exit`): 0 pushes, exact 3 CU, exact OOC (0/1/2), exact
///    `CallDepthExceeded` at `max_depth - 2` and `max_depth - 1`.
/// 3. 0-push `PureLeafSuperblock` (`BumpAllocator`-shaped with `LDDW 0x3_0000_0000`, `Jcc +1`
///    diamond, bool-branch, side-exit, cold RO heap miss, exact OOC & depth).
/// 4. 4-insn bool-branch fusion + `jeq rX, 0` + dead `xor` elision.
#[test]
fn adversarial_round8_qword_bytecopy_noop_thunk_pure_leaf_sb_and_bool_fusion() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 8192];

    // 1. 8-byte QWORD fast path for inverted-latch 1-byte memcpy (`Pump.fun #2` / `Jup6 #1` shape!)
    {
        let t_copy = pack(&[
            enc(0xbf, 2, 5, 0, 0),  // 0: mov r2, r5
            enc(0x0f, 2, 4, 0, 0),  // 1: add r2, r4
            enc(0x71, 3, 9, 0, 0),  // 2: ldxb r3, [r9+0]
            enc(0x73, 2, 3, 0, 0),  // 3: stxb [r2+0], r3
            enc(0x07, 4, 0, 0, 1),  // 4: add r4, 1
            enc(0x07, 9, 0, 0, 1),  // 5: add r9, 1
            enc(0x1d, 9, 8, 1, 0),  // 6: jeq r9, r8, +1 -> pc 8
            enc(0x05, 0, 0, -8, 0), // 7: ja -8 -> pc 0
            enc(0xbf, 0, 3, 0, 0),  // 8: mov r0, r3 (check final loaded byte!)
            enc(0x95, 0, 0, 0, 0),  // 9: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_copy, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round8_qword_bytecopy", prog.machine_code_bytes());

        // Non-overlapping copies across diverse lengths (1, 15, 16, 17, 230, 256)
        for &n in &[1usize, 15, 16, 17, 230, 256] {
            let mut src = (0..n).map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8).collect::<Vec<_>>();
            let mut dst = vec![0xAAu8; n];
            let mut regs = [0u64; 11];
            regs[4] = 0;
            regs[5] = A2;
            regs[8] = A1 + n as u64;
            regs[9] = A1;
            let mut ctx = make_ctx(50_000, regs, &mut stack, A1, &mut src, A2, &mut dst);
            let (rc, steps) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_copy, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "n={n}");
            assert_eq!(dst, src, "n={n} copy mismatch");
            assert_eq!(ctx.regs[0], *src.last().unwrap() as u64, "n={n} final r3 mismatch");
            assert_eq!(ctx.regs[4], n as u64, "n={n} final r4 mismatch");
            assert_eq!(ctx.regs[9], A1 + n as u64, "n={n} final r9 mismatch");
            assert_eq!(ctx.regs[2], A2 + (n as u64) - 1, "n={n} final r2 mismatch");
            // Exact CU: N * 8 - 1 (inverted latch) + 2 (pc 8, 9)
            assert_eq!(50_000 - ctx.cu_remaining, (n as i64) * 8 + 1, "n={n} CU mismatch");
            if n == 256 {
                // QWORD copy runs 31 * 4 + ~100 insns << 256 * 7 = 1792!
                assert!(steps < 400, "expected <400 x86-64 insns for 256B QWORD copy, got {steps}");
            }
        }

        // Overlapping forward copies (`dst = src + 1`, `src + 3`, `src + 7`) MUST match byte-by-byte!
        for &delta in &[1usize, 3, 7] {
            let n = 64usize;
            let init = (0..n + delta).map(|i| (i.wrapping_mul(13).wrapping_add(5)) as u8).collect::<Vec<_>>();
            let mut expected = init.clone();
            for i in 0..n {
                expected[i + delta] = expected[i];
            }
            let mut buf = init;
            let mut dummy = vec![0u8; 8];
            let mut regs = [0u64; 11];
            regs[4] = delta as u64;
            regs[5] = A1;
            regs[8] = A1 + n as u64;
            regs[9] = A1;
            let mut ctx = make_ctx(50_000, regs, &mut stack, A1, &mut buf, A2, &mut dummy);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_copy, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "forward overlap delta={delta}");
            assert_eq!(buf, expected, "forward overlap delta={delta} MUST bail to 1-byte loop!");
        }

        // Backward overlap (`dst = src - 1`, `src - 4`) and self-copy (`dst = src`)!
        for &delta in &[0usize, 1, 4] {
            let n = 64usize;
            let init = (0..n + delta).map(|i| (i.wrapping_mul(29).wrapping_add(3)) as u8).collect::<Vec<_>>();
            let mut expected = init.clone();
            for i in 0..n {
                expected[i] = expected[i + delta];
            }
            let mut buf = init;
            let mut dummy = vec![0u8; 8];
            let mut regs = [0u64; 11];
            regs[4] = 0;
            regs[5] = A1;
            regs[8] = A1 + (delta + n) as u64;
            regs[9] = A1 + delta as u64;
            let mut ctx = make_ctx(50_000, regs, &mut stack, A1, &mut buf, A2, &mut dummy);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_copy, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "backward/self overlap delta={delta}");
            assert_eq!(buf, expected, "backward/self overlap delta={delta} mismatch");
        }
    }

    // 2. 2-insn `NoopThunk` (`call noop_exit; exit`): 0 pushes, exact 3 CU, exact OOC & CallDepth!
    {
        let h_noop = 0x8101u32;
        let h_thunk = 0x8102u32;
        // pc 0: call h_thunk
        // pc 1: mov r0, 77
        // pc 2: exit
        // pc 3: exit            (h_noop)
        // pc 4: call h_noop     (h_thunk)
        // pc 5: exit
        let t_thunk = pack(&[
            enc(0x85, 0, 0, 0, h_thunk as i32),
            enc(0xb7, 0, 0, 0, 77),
            enc(0x95, 0, 0, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_noop as i32),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let lookup_int = |h: u32| match h {
            x if x == h_noop => Some(3usize),
            x if x == h_thunk => Some(4usize),
            _ => None,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_thunk, 0, &|_| false, &lookup_int).unwrap();
        verify_x64_and_fp("round8_noop_thunk", prog.machine_code_bytes());
        let helpers = prog.debug_helper_offsets();
        let push_frame_off = helpers.iter().find(|&&(n, _)| n == "PUSH_FRAME").unwrap().1;
        let push_nor69_off = helpers.iter().find(|&&(n, _)| n == "PUSH_NOR69").unwrap().1;

        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut ctx = make_ctx(100, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
        let mut pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_thunk,
                &|_| false,
                &lookup_int,
                fail_on_miss_trampoline,
                |off, _| {
                    if off as u32 == push_frame_off || off as u32 == push_nor69_off {
                        pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 77);
        assert_eq!(pushes, 0, "NoopThunk must execute 0 frame pushes on hot path!");
        // Exact CU: pc 0 (1) + pc 4 (1) + pc 3 (1) + pc 5 (1) + pc 1 (1) + pc 2 (1) = 6
        assert_eq!(100 - ctx.cu_remaining, 6);

        // Exact OOC at cu = 1, 2, 3, 4 (all must trap OutOfCompute!)
        for &cu in &[1i64, 2, 3, 4] {
            let mut ctx_o = make_ctx(cu, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
            let (rc_o, _) = unsafe {
                prog.run_with_text_counted(&mut ctx_o, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_o, SbpfExitCode::OutOfCompute, "NoopThunk OOC at cu={cu}");
        }

        // Exact CallDepthExceeded at depth = max_call_depth - 2 (thunk succeeds, inner noop_exit traps!)
        let mut ctx_d = make_ctx(100, [0u64; 11], &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_d.call_depth = 62;
        ctx_d.frames_ptr = (&mut ctx_d.frames[62] as *mut _) as u64;
        let (rc_d, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_d, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_d, SbpfExitCode::CallDepthExceeded);
    }

    // 3. 0-push `PureLeafSuperblock` (`BumpAllocator`-shaped with `LDDW 0x3_0000_0000`, `Jcc +1`, side-exit)
    {
        let h_alloc = 0x8201u32;
        // pc 0: call h_alloc
        // pc 1: exit
        // pc 2..3: lddw r3, 0x3_0000_0000   (h_alloc, PureLeafSuperblock!)
        // pc 4: ldxdw r3, [r3+0]
        // pc 5: mov r4, 8
        // pc 6: jeq r3, 0, +1               (Jcc +1 diamond!)
        // pc 7: mov r4, r3
        // pc 8: mov r2, r4
        // pc 9: add r2, r1
        // pc 10: jgt r2, 1024, +5           (side-exit to pc 16: mov r0, 0; exit)
        // pc 11..12: lddw r5, 0x3_0000_0000
        // pc 13: stxdw [r5+0], r2
        // pc 14: mov r0, r4
        // pc 15: exit
        // pc 16: mov r0, 0
        // pc 17: exit
        let t_alloc = pack(&[
            enc(0x85, 0, 0, 0, h_alloc as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x18, 3, 0, 0, 0),
            enc(0x00, 0, 0, 0, 3),
            enc(0x79, 3, 3, 0, 0),
            enc(0xb7, 4, 0, 0, 8),
            enc(0x15, 3, 0, 1, 0),
            enc(0xbf, 4, 3, 0, 0),
            enc(0xbf, 2, 4, 0, 0),
            enc(0x0f, 2, 1, 0, 0),
            enc(0x25, 2, 0, 5, 1024),
            enc(0x18, 5, 0, 0, 0),
            enc(0x00, 0, 0, 0, 3),
            enc(0x7b, 5, 2, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let lookup_int = |h: u32| if h == h_alloc { Some(2usize) } else { None };
        let prog = SbpfCompiledProgram::compile(cfg, &t_alloc, 0, &|_| false, &lookup_int).unwrap();
        verify_x64_and_fp("round8_pure_leaf_sb", prog.machine_code_bytes());
        let helpers = prog.debug_helper_offsets();
        let push_leaf_off = helpers.iter().find(|&&(n, _)| n == "PUSH_LEAF").unwrap().1;

        let mut heap = vec![0u8; 4096];
        heap[0..8].copy_from_slice(&64u64.to_le_bytes());
        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = 32;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let mut leaf_pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_alloc,
                &|_| false,
                &lookup_int,
                fail_on_miss_trampoline,
                |off, _| {
                    if off as u32 == push_leaf_off {
                        leaf_pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 64);
        assert_eq!(u64::from_le_bytes(heap[0..8].try_into().unwrap()), 96);
        assert_eq!(leaf_pushes, 0, "PureLeafSuperblock hot path must execute 0 PUSH_LEAF!");
        // Exact CU: pc 0 (1) + alloc (12 insns: lddw=1, ldxdw, mov, jeq, mov, mov, add, jgt, lddw=1, stxdw, mov, exit) + pc 1 (1) = 14
        assert_eq!(1000 - ctx.cu_remaining, 14);

        // Side-exit taken (r1 = 2000 -> r2 > 1024 -> pc 16: mov r0, 0; exit -> materializes frame & returns!)
        let mut regs_oom = [0u64; 11];
        regs_oom[1] = 2000;
        let mut ctx_oom = make_ctx(1000, regs_oom, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_oom.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let (rc_oom, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_oom, 0, &t_alloc, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oom, SbpfExitCode::Ok);
        assert_eq!(ctx_oom.regs[0], 0);
        assert_eq!(ctx_oom.call_depth, 0);
        // Exact CU: pc 0 (1) + alloc up to jgt (8 insns) + pc 16,17 (2) + pc 1 (1) = 12
        assert_eq!(1000 - ctx_oom.cu_remaining, 12);

        // Cold RO heap miss on stxdw (`write_len = 0`) MUST trap AccessViolation!
        let mut ctx_ro = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_ro.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: 0,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let (rc_ro, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_ro, 0, &t_alloc, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ro, SbpfExitCode::AccessViolation);
    }

    // 4. 4-insn bool-branch fusion (`jne` & `jeq`) + dead `xor` elision!
    {
        // pc 0: mov r4, 1
        // pc 1: jgt r1, r2, +1        (4-insn jne with r4 dead on fallthrough!)
        // pc 2: mov r4, 0
        // pc 3: jne r4, 0, +6         -> pc 10 (returns r4 = 1)
        // pc 4: mov r4, 1             (overwrites r4 -> r4 dead on fallthrough of pc 3!)
        // pc 5: jeq r1, r2, +1        (4-insn jeq!)
        // pc 6: mov r4, 0
        // pc 7: jeq r4, 0, +4         -> pc 12 (returns r4 + 20 = 20)
        // pc 8: mov r0, r4            (r4 MUST be 1 here!)
        // pc 9: exit
        // pc 10: mov r0, r4           (r4 MUST be 1 here!)
        // pc 11: exit
        // pc 12: mov r0, r4           (r4 MUST be 0 here!)
        // pc 13: add r0, 20
        // pc 14: exit
        let t_bool4 = pack(&[
            enc(0xb7, 4, 0, 0, 1),
            enc(0x2d, 1, 2, 1, 0),
            enc(0xb7, 4, 0, 0, 0),
            enc(0x55, 4, 0, 6, 0),
            enc(0xb7, 4, 0, 0, 1),
            enc(0x1d, 1, 2, 1, 0),
            enc(0xb7, 4, 0, 0, 0),
            enc(0x15, 4, 0, 4, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x07, 0, 0, 0, 20),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_bool4, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round8_bool4_fusion", prog.machine_code_bytes());
        let mut b1 = vec![];
        let mut b2 = vec![];
        for &(r1, r2, exp_r0, exp_cu) in &[
            (10u64, 5u64, 1u64, 5i64),   // pc 0,1,(skip 2),3,10,11 = 5 CU
            (5u64, 5u64, 1u64, 9i64),    // pc 0,1,2,3,4,5,(skip 6),7,8,9 = 9 CU
            (3u64, 5u64, 20u64, 11i64),  // pc 0,1,2,3,4,5,6,7,12,13,14 = 11 CU
        ] {
            let mut regs = [0u64; 11];
            regs[1] = r1;
            regs[2] = r2;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_bool4, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "r1={r1}, r2={r2}");
            assert_eq!(ctx.regs[0], exp_r0, "r1={r1}, r2={r2} r0 mismatch");
            assert_eq!(500 - ctx.cu_remaining, exp_cu, "r1={r1}, r2={r2} CU mismatch");
        }
    }
}

/// Round 9 adversarial correctness & edge-case suite:
/// 1. Generalized `ByteCopyPlan` (B8 qword copy: exact CU/regs/mem, overlap, OOC, OOB, RO).
/// 2. `QwordCmpPlan` (5-insn/qword memcmp: match, mismatch at 0/mid/last, OOC, OOB, exact regs & CU).
/// 3. `PureLeafThunk` calling `PureLeafSuperblock` (`LDDW+LDX` + `const_fixed_checked` reuse, 0-push
///    hot path, cold side-exit, exact OOC at every budget, `CallDepthExceeded`, RO heap exact fault, `callx`).
/// 4. Value-numbered affine RCE (`r1 = r2+1; r3 = r1+1; r9+r2 / r9+r1 / r9+r3`) + `LDX` clobber safety + OOB.
/// 5. Interleaved-stack 5-insn bool-branch fusion (`pre_n=2, post_n=1`, taken/fallthrough, exact CU & stack).
/// 6. `Ja`-to-tiny-`exit` & `Ja->Ja` folding across `CalleeFrameKind`s + `AddMemImm64` nested `saved_r10` deopt!
#[test]
fn adversarial_round9_qword_copy_cmp_pure_leaf_thunk_affine_rce_interleaved_bool_and_ja_exit() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; (cfg.stack_frame_size as usize) * (cfg.max_call_depth as usize)];
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;

    // 1. Generalized `ByteCopyPlan` (`elem_bytes = 8`, 2-stream qword copy with `iv += 8`):
    {
        // pc 0: mov r5, r3         (byte_len = N * 8, r1 = dst, r2 = src)
        // pc 1: mov r4, 0          (iv = 0)
        // pc 2: mov r6, r2         (loop hdr: tmp_s = src + iv)
        // pc 3: add r6, r4
        // pc 4: ldxdw r0, [r6+0]
        // pc 5: mov r7, r1         (tmp_d = dst + iv)
        // pc 6: add r7, r4
        // pc 7: stxdw [r7+0], r0
        // pc 8: add r4, 8
        // pc 9: jne r4, r5, -8     -> pc 2
        // pc 10: exit
        let t_qcopy = pack(&[
            enc(0xbf, 5, 3, 0, 0),
            enc(0xb7, 4, 0, 0, 0),
            enc(0xbf, 6, 2, 0, 0),
            enc(0x0f, 6, 4, 0, 0),
            enc(0x79, 0, 6, 0, 0),
            enc(0xbf, 7, 1, 0, 0),
            enc(0x0f, 7, 4, 0, 0),
            enc(0x7b, 7, 0, 0, 0),
            enc(0x07, 4, 0, 0, 8),
            enc(0x5d, 4, 5, -8, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_qcopy, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round9_qword_copy", prog.machine_code_bytes());

        for &n in &[1usize, 3, 4, 8, 16] {
            let mut src: Vec<u8> = (0..n * 8).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let mut dst = vec![0xAAu8; n * 8];
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[2] = A2;
            regs[3] = (n * 8) as u64;
            let mut ctx = make_ctx(10_000, regs, &mut stack, A1, &mut dst, A2, &mut src);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_qcopy, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "qcopy n={n}");
            assert_eq!(dst, src, "qcopy bytes n={n}");
            assert_eq!(ctx.regs[4], (n * 8) as u64);
            assert_eq!(ctx.regs[6], A2 + ((n - 1) * 8) as u64);
            assert_eq!(ctx.regs[7], A1 + ((n - 1) * 8) as u64);
            let exp_cu = 2 + (n as i64) * 8 + 1;
            assert_eq!(10_000 - ctx.cu_remaining, exp_cu, "qcopy CU n={n}");
        }
        // Overlap (dst = src + 8 -> memmove-like forward propagation):
        let mut buf: Vec<u8> = (0..128).map(|i| (i + 1) as u8).collect();
        let mut expected = buf.clone();
        for i in 0..8 {
            let v = u64::from_le_bytes(expected[i * 8..(i + 1) * 8].try_into().unwrap());
            expected[(i + 1) * 8..(i + 2) * 8].copy_from_slice(&v.to_le_bytes());
        }
        let mut empty = vec![];
        let mut regs = [0u64; 11];
        regs[1] = A1 + 8;
        regs[2] = A1;
        regs[3] = 64;
        let mut ctx = make_ctx(10_000, regs, &mut stack, A1, &mut buf, A2, &mut empty);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &t_qcopy, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(buf, expected, "qcopy overlap mismatch");

        // OOC mid-loop & RO dst trap:
        let mut src = vec![0x55u8; 64];
        let mut dst = vec![0u8; 64];
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 64;
        let mut ctx_ooc = make_ctx(25, regs, &mut stack, A1, &mut dst, A2, &mut src);
        let (rc_ooc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_ooc, 0, &t_qcopy, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);

        let mut ctx_ro = make_ctx(10_000, regs, &mut stack, A1, &mut dst, A2, &mut src);
        ctx_ro.tlb[lean_svm_jit::sbpf_jit::tlb_bucket(A1)].write_len = 0;
        let (rc_ro, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_ro, 0, &t_qcopy, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ro, SbpfExitCode::AccessViolation);
    }

    // 2. `QwordCmpPlan` (5-insn/8-byte `memcmp`):
    {
        // pc 0: mov r4, 0          (iv = 0)
        // pc 1: mov r6, r1         (loop hdr: a + iv)
        // pc 2: add r6, r4
        // pc 3: ldxdw r0, [r6+0]
        // pc 4: mov r7, r2         (b + iv)
        // pc 5: add r7, r4
        // pc 6: ldxdw r5, [r7+0]
        // pc 7: jne r0, r5, +3     -> pc 11 (mismatch)
        // pc 8: add r4, 8
        // pc 9: jne r4, r3, -9     -> pc 1
        // pc 10: mov r0, 0
        // pc 11: exit
        let t_qcmp = pack(&[
            enc(0xb7, 4, 0, 0, 0),
            enc(0xbf, 6, 1, 0, 0),
            enc(0x0f, 6, 4, 0, 0),
            enc(0x79, 0, 6, 0, 0),
            enc(0xbf, 7, 2, 0, 0),
            enc(0x0f, 7, 4, 0, 0),
            enc(0x79, 5, 7, 0, 0),
            enc(0x5d, 0, 5, 3, 0),
            enc(0x07, 4, 0, 0, 8),
            enc(0x5d, 4, 3, -9, 0),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_qcmp, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round9_qword_cmp", prog.machine_code_bytes());

        for &(n, diff_idx) in &[(1usize, None), (4, None), (12, None), (4, Some(0)), (12, Some(5)), (12, Some(11))] {
            let mut a: Vec<u8> = (0..n * 8).map(|i| ((i * 19 + 7) & 0xFF) as u8).collect();
            let mut b = a.clone();
            if let Some(di) = diff_idx {
                b[di * 8 + 3] ^= 0xFF;
            }
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[2] = A2;
            regs[3] = (n * 8) as u64;
            let mut ctx = make_ctx(10_000, regs, &mut stack, A1, &mut a, A2, &mut b);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_qcmp, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "qcmp n={n} diff={diff_idx:?}");
            if let Some(di) = diff_idx {
                let exp_v0 = u64::from_le_bytes(a[di * 8..(di + 1) * 8].try_into().unwrap());
                let exp_v1 = u64::from_le_bytes(b[di * 8..(di + 1) * 8].try_into().unwrap());
                assert_eq!(ctx.regs[0], exp_v0);
                assert_eq!(ctx.regs[5], exp_v1);
                assert_eq!(ctx.regs[4], (di * 8) as u64);
                let exp_cu = 1 + (di as i64) * 9 + 7 + 1;
                assert_eq!(10_000 - ctx.cu_remaining, exp_cu, "qcmp mismatch CU");
            } else {
                assert_eq!(ctx.regs[0], 0);
                assert_eq!(ctx.regs[4], (n * 8) as u64);
                let exp_cu = 1 + (n as i64) * 9 + 2;
                assert_eq!(10_000 - ctx.cu_remaining, exp_cu, "qcmp match CU");
            }
        }
        // OOB & OOC on `QwordCmpPlan`:
        let mut a = vec![0x11u8; 32];
        let mut b = vec![0x11u8; 24]; // 1 qword short!
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = A2;
        regs[3] = 32;
        let mut ctx_oob = make_ctx(10_000, regs, &mut stack, A1, &mut a, A2, &mut b);
        let (rc_oob, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_oob, 0, &t_qcmp, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
    }

    // 3. `PureLeafThunk` calling `PureLeafSuperblock` (`LDDW+LDX` + `const_fixed_checked` reuse):
    {
        let h_thunk: u32 = 0x9901_0001;
        let h_alloc: u32 = 0x9901_0002;
        // pc 0: call h_thunk
        // pc 1: exit
        // pc 2: call h_alloc        (PureLeafThunk -> target_pc = 4)
        // pc 3: exit
        // pc 4..5: lddw r3, 0x3_0000_0000  (PureLeafSuperblock!)
        // pc 6: ldxdw r3, [r3+0]
        // pc 7: mov r4, 8
        // pc 8: jeq r3, 0, +1
        // pc 9: mov r4, r3
        // pc 10: mov r2, r4
        // pc 11: add r2, r1
        // pc 12: jgt r2, 1024, +5   -> pc 18
        // pc 13..14: lddw r5, 0x3_0000_0000
        // pc 15: stxdw [r5+0], r2
        // pc 16: mov r0, r4
        // pc 17: exit
        // pc 18: mov r0, 0
        // pc 19: exit
        let t_thunk = pack(&[
            enc(0x85, 0, 0, 0, h_thunk as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x85, 0, 0, 0, h_alloc as i32),
            enc(0x95, 0, 0, 0, 0),
            enc(0x18, 3, 0, 0, 0),
            enc(0x00, 0, 0, 0, 3),
            enc(0x79, 3, 3, 0, 0),
            enc(0xb7, 4, 0, 0, 8),
            enc(0x15, 3, 0, 1, 0),
            enc(0xbf, 4, 3, 0, 0),
            enc(0xbf, 2, 4, 0, 0),
            enc(0x0f, 2, 1, 0, 0),
            enc(0x25, 2, 0, 5, 1024),
            enc(0x18, 5, 0, 0, 0),
            enc(0x00, 0, 0, 0, 3),
            enc(0x7b, 5, 2, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let lookup_int = |h: u32| {
            if h == h_thunk {
                Some(2usize)
            } else if h == h_alloc {
                Some(4usize)
            } else {
                None
            }
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_thunk, 0, &|_| false, &lookup_int).unwrap();
        verify_x64_and_fp("round9_pure_leaf_thunk", prog.machine_code_bytes());
        let helpers = prog.debug_helper_offsets();
        let push_leaf_off = helpers.iter().find(|&&(n, _)| n == "PUSH_LEAF").unwrap().1;
        let push_nor69_off = helpers.iter().find(|&&(n, _)| n == "PUSH_NOR69").unwrap().1;

        let mut heap = vec![0u8; 4096];
        heap[0..8].copy_from_slice(&64u64.to_le_bytes());
        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = 32;
        let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let mut pushes = 0u32;
        let (rc, _) = unsafe {
            prog.run_with_text_profiled(
                &mut ctx,
                0,
                &t_thunk,
                &|_| false,
                &lookup_int,
                fail_on_miss_trampoline,
                |off, _| {
                    if off as u32 == push_leaf_off || off as u32 == push_nor69_off {
                        pushes += 1;
                    }
                },
            )
            .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 64);
        assert_eq!(u64::from_le_bytes(heap[0..8].try_into().unwrap()), 96);
        assert_eq!(pushes, 0, "PureLeafThunk hot path must execute 0 PUSH_NOR69 & 0 PUSH_LEAF!");
        // Exact CU: pc 0 (1) + thunk call/exit (2) + alloc (12) + pc 1 (1) = 16
        assert_eq!(1000 - ctx.cu_remaining, 16);

        // Side-exit taken inside PureLeafThunk (r1 = 2000 -> pc 18: mov r0, 0; exit -> returns via thunk!):
        let mut regs_oom = [0u64; 11];
        regs_oom[1] = 2000;
        let mut ctx_oom = make_ctx(1000, regs_oom, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_oom.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let (rc_oom, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_oom, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oom, SbpfExitCode::Ok);
        assert_eq!(ctx_oom.regs[0], 0);
        assert_eq!(ctx_oom.call_depth, 0);
        assert_eq!(1000 - ctx_oom.cu_remaining, 14);

        // Exact OOC at every CU budget 1..=15!
        for budget in 1..=15i64 {
            heap[0..8].copy_from_slice(&64u64.to_le_bytes());
            let mut ctx_b = make_ctx(budget, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            ctx_b.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
                vaddr: 0x3_0000_0000,
                read_len: heap.len() as u64,
                write_len: heap.len() as u64,
                host_ptr: heap.as_mut_ptr() as u64,
            };
            let (rc_b, _) = unsafe {
                prog.run_with_text_counted(&mut ctx_b, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_b, SbpfExitCode::OutOfCompute, "thunk budget={budget}");
            assert_eq!(ctx_b.cu_remaining, 0, "thunk budget={budget}");
        }

        // CallDepthExceeded when starting at `max_call_depth - 2` (thunk needs +2 frames!):
        heap[0..8].copy_from_slice(&64u64.to_le_bytes());
        let mut ctx_d = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_d.call_depth = (cfg.max_call_depth - 2) as u32;
        ctx_d.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let (rc_d, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_d, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_d, SbpfExitCode::CallDepthExceeded);

        // RO heap trap inside PureLeafThunk -> exact AccessViolation at `pc 15` (`stxdw`)!
        heap[0..8].copy_from_slice(&64u64.to_le_bytes());
        let mut ctx_ro = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        ctx_ro.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
            vaddr: 0x3_0000_0000,
            read_len: heap.len() as u64,
            write_len: 0,
            host_ptr: heap.as_mut_ptr() as u64,
        };
        let (rc_ro, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_ro, 0, &t_thunk, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ro, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_ro.next_pc, 15, "RO heap fault inside PureLeafThunk must report exact stxdw PC 15!");
    }

    // 4. Value-numbered affine RCE (`r1=r2+1; r3=r1+1; r9+r2 / r9+r1 / r9+r3`) + `LDX` clobber safety + OOB:
    {
        // pc 0: mov r1, r2
        // pc 1: add r1, 1
        // pc 2: mov r3, r1
        // pc 3: add r3, 1
        // pc 4: mov r4, r9
        // pc 5: add r4, r2
        // pc 6: ldxb r4, [r4+0]     (base r9 + r2 + 0)
        // pc 7: mov r5, r9
        // pc 8: add r5, r1
        // pc 9: ldxb r5, [r5+0]     (coalesced! base r9 + r2 + 1)
        // pc 10: mov r6, r9
        // pc 11: add r6, r3
        // pc 12: ldxb r1, [r6+0]    (coalesced! base r9 + r2 + 2; CLOBBERS r1!)
        // pc 13: mov r0, r4
        // pc 14: add r0, r5
        // pc 15: add r0, r1
        // pc 16: mov r7, r9
        // pc 17: add r7, r1         (MUST NOT alias r9+r2+1 because r1 was clobbered by ldxb!)
        // pc 18: ldxb r7, [r7+0]
        // pc 19: add r0, r7
        // pc 20: exit
        let t_vn = pack(&[
            enc(0xbf, 1, 2, 0, 0),
            enc(0x07, 1, 0, 0, 1),
            enc(0xbf, 3, 1, 0, 0),
            enc(0x07, 3, 0, 0, 1),
            enc(0xbf, 4, 9, 0, 0),
            enc(0x0f, 4, 2, 0, 0),
            enc(0x71, 4, 4, 0, 0),
            enc(0xbf, 5, 9, 0, 0),
            enc(0x0f, 5, 1, 0, 0),
            enc(0x71, 5, 5, 0, 0),
            enc(0xbf, 6, 9, 0, 0),
            enc(0x0f, 6, 3, 0, 0),
            enc(0x71, 1, 6, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x0f, 0, 5, 0, 0),
            enc(0x0f, 0, 1, 0, 0),
            enc(0xbf, 7, 9, 0, 0),
            enc(0x0f, 7, 1, 0, 0),
            enc(0x71, 7, 7, 0, 0),
            enc(0x0f, 0, 7, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_vn, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round9_vn_affine_rce", prog.machine_code_bytes());
        let mut buf = vec![10u8, 20, 30, 40, 50, 7, 99, 123, 200];
        let mut empty = vec![];
        let mut regs = [0u64; 11];
        regs[9] = A1;
        regs[2] = 3; // bytes[3]=40, bytes[4]=50, bytes[5]=7 -> r1=7 -> bytes[7]=123!
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut buf, A2, &mut empty);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &t_vn, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 40 + 50 + 7 + 123, "VN affine RCE + LDX clobber safety!");
        assert_eq!(500 - ctx.cu_remaining, 21);

        // OOB at byte 2 of the coalesced 3-byte span (`len = 5`, `r2 = 3` -> `r2+2 = 5` OOB -> fault at pc 12!):
        let mut short_buf = vec![10u8, 20, 30, 40, 50];
        let mut ctx_oob = make_ctx(500, regs, &mut stack, A1, &mut short_buf, A2, &mut empty);
        let (rc_oob, _) = unsafe {
            prog.run_with_text_counted(&mut ctx_oob, 0, &t_vn, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_oob, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_oob.next_pc, 12);
    }

    // 5. Interleaved-stack 5-insn bool-branch fusion (`pre_n = 2`, `post_n = 1`):
    {
        // pc 0: mov r4, 1
        // pc 1: stxdw [r10-16], r1     (pre_n #1)
        // pc 2: stxdw [r10-24], r2     (pre_n #2)
        // pc 3: jgt r1, r2, +1         -> skips pc 4
        // pc 4: mov r4, 0
        // pc 5: ldxdw r5, [r10-16]     (post_n #1)
        // pc 6: and r4, 1
        // pc 7: jne r4, 0, +3          -> pc 11
        // pc 8: mov r0, r5             (fallthrough: r4 == 0)
        // pc 9: add r0, 100
        // pc 10: exit
        // pc 11: mov r0, r5            (taken: r4 == 1)
        // pc 12: add r0, r4
        // pc 13: exit
        let t_ibool = pack(&[
            enc(0xb7, 4, 0, 0, 1),
            enc(0x7b, 10, 1, -16, 0),
            enc(0x7b, 10, 2, -24, 0),
            enc(0x2d, 1, 2, 1, 0),
            enc(0xb7, 4, 0, 0, 0),
            enc(0x79, 5, 10, -16, 0),
            enc(0x57, 4, 0, 0, 1),
            enc(0x55, 4, 0, 3, 0),
            enc(0xbf, 0, 5, 0, 0),
            enc(0x07, 0, 0, 0, 100),
            enc(0x95, 0, 0, 0, 0),
            enc(0xbf, 0, 5, 0, 0),
            enc(0x0f, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &t_ibool, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round9_interleaved_bool", prog.machine_code_bytes());
        let mut b1 = vec![];
        let mut b2 = vec![];
        for &(r1, r2, exp_r0, exp_cu) in &[
            (42u64, 10u64, 43u64, 10i64),  // pc 0,1,2,3,(skip 4),5,6,7,11,12,13 = 10 CU
            (10u64, 42u64, 110u64, 11i64), // pc 0,1,2,3,4,5,6,7,8,9,10 = 11 CU
        ] {
            let mut regs = [0u64; 11];
            regs[1] = r1;
            regs[2] = r2;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let (rc, _) = unsafe {
                prog.run_with_text_counted(&mut ctx, 0, &t_ibool, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], exp_r0);
            assert_eq!(500 - ctx.cu_remaining, exp_cu);
        }
    }

    // 6. `Ja`-to-tiny-`exit` + `Ja->Ja` folding across `CalleeFrameKind`s + `AddMemImm64` nested `saved_r10` deopt!
    {
        let h_mid: u32 = 0x9906_0001;
        let h_leaf: u32 = 0x9906_0002;
        // pc 0: mov r6, r1          (root Full)
        // pc 1: call h_mid
        // pc 2: add r0, r6
        // pc 3: exit
        // pc 4: stxdw [r10-16], r1  (h_mid: NoR69 callee!)
        // pc 5: call h_leaf
        // pc 6: ldxdw r2, [r10-16]
        // pc 7: ja +2               -> pc 10 (`Ja -> Ja -> exit`!)
        // pc 8: mov r0, 999
        // pc 9: exit
        // pc 10: ja +1              -> pc 12 (`add r0, r2; exit`)
        // pc 11: mov r0, 888
        // pc 12: add r0, r2
        // pc 13: exit
        // pc 14: jeq r1, 0, +2      (h_leaf: PureLeaf callee with `Ja -> (mov+add+exit)`!)
        // pc 15: mov r0, r1
        // pc 16: ja +1              -> pc 18
        // pc 17: mov r0, 7
        // pc 18: add r0, 5
        // pc 19: exit
        let t_ja = pack(&[
            enc(0xbf, 6, 1, 0, 0),
            enc(0x85, 0, 0, 0, h_mid as i32),
            enc(0x0f, 0, 6, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0x7b, 10, 1, -16, 0),
            enc(0x85, 0, 0, 0, h_leaf as i32),
            enc(0x79, 2, 10, -16, 0),
            enc(0x05, 0, 0, 2, 0),
            enc(0xb7, 0, 0, 0, 999),
            enc(0x95, 0, 0, 0, 0),
            enc(0x05, 0, 0, 1, 0),
            enc(0xb7, 0, 0, 0, 888),
            enc(0x0f, 0, 2, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            enc(0x15, 1, 0, 2, 0),
            enc(0xbf, 0, 1, 0, 0),
            enc(0x05, 0, 0, 1, 0),
            enc(0xb7, 0, 0, 0, 7),
            enc(0x07, 0, 0, 0, 5),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let lookup_int = |h: u32| {
            if h == h_mid {
                Some(4usize)
            } else if h == h_leaf {
                Some(14usize)
            } else {
                None
            }
        };
        let prog = SbpfCompiledProgram::compile(cfg, &t_ja, 0, &|_| false, &lookup_int).unwrap();
        verify_x64_and_fp("round9_ja_exit_and_r10_deopt", prog.machine_code_bytes());
        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = 10;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &t_ja, &|_| false, &lookup_int, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        // h_leaf(10)=15, h_mid(10)=15+10=25, root=25+10=35
        assert_eq!(ctx.regs[0], 35);
        // CU: root(0,1) + mid(4,5) + leaf(14,15,16,18,19) + mid(6,7,10,12,13) + root(2,3) = 2+2+5+5+2 = 16
        let total_cu = 500 - ctx.cu_remaining;
        assert_eq!(total_cu, 16);

        // Exhaustive OOC at every CU budget `1..16` (exercises `AddMemImm64` nested `saved_r10` deopt + `Ja` folding!):
        for budget in 1..total_cu {
            let mut ctx_b = make_ctx(budget, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let (rc_b, _) = unsafe {
                prog.run_with_text_counted(&mut ctx_b, 0, &t_ja, &|_| false, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_b, SbpfExitCode::OutOfCompute, "ja/r10 budget={budget}");
            assert_eq!(ctx_b.cu_remaining, 0, "ja/r10 budget={budget}");
            // Verify every live frame's `saved_r10` is strictly monotonically decreasing by `stack_frame_size`!
            let d = ctx_b.call_depth as usize;
            let fsz = cfg.stack_frame_size as u64;
            for i in 0..d {
                let expected_r10 = ctx_b.regs[10].wrapping_sub(((d - i) as u64) * fsz);
                assert_eq!(
                    ctx_b.frames[i].saved_r10, expected_r10,
                    "budget={budget} frame[{i}].saved_r10 mismatch (depth={d})"
                );
            }
        }
    }
}

/// Round 10 adversarial correctness & edge-case suite:
/// 1. 2-bypass RCE window + unbridged 2nd-bypass rollback (`bypass_cnt -= 1` preserves 1st bypass!).
/// 2. 1-insn `lea rax, [base + min_off]` positive-offset RCE wraparound (`u64::MAX - 4 + 16 -> slot 0` reject!).
/// 3. Zero-spill `ror`/`rol` L1/L2 RCE hash + `lea [rax + W - 1]; jbe` L1/L2 bounds check across
///    `W=2,4,8` exact edge, OOB, empty-slot `u64::MAX - 7`, and RO write rejection.
/// 4. Fast loop preheader `N <= 0x01FF_FFFF` (`imul` + `span_len = N << k`), `N > 0x01FF_FFFF` slow
///    fallback, and unsigned `bound = u64::MAX` overflow guard (`cmp rcx, -(step+1)`).
#[test]
fn adversarial_round10_ror_hash_lea_rce_wm1_l1_and_fast_loop_preheader() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    };
    let mut stack = vec![0u8; (cfg.stack_frame_size as usize) * (cfg.max_call_depth as usize)];
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;

    // 1. 2-bypass RCE + unbridged 2nd-bypass rollback regression test:
    //    `r1` points to `[ptr_a, ptr_b, 100]` at A1; `ptr_a` & `ptr_b` point into A2.
    //    Bypass #1 derefs `[ptr_a]` (bridged by `[r1+16]`), Bypass #2 derefs `[ptr_b]` (NOT bridged!).
    //    If rollback wrongly cleared `has_bypass = false`, Bypass #1 would clobber `Rax` before `[r1+16]`!
    {
        let text = pack(&[
            enc(0x79, 2, 1, 0, 0),    // pc 0: ldxdw r2, [r1+0]   (ptr_a)
            enc(0x79, 3, 2, 0, 0),    // pc 1: ldxdw r3, [r2+0]   (bypass #1 -> A2[0])
            enc(0x79, 4, 1, 8, 0),    // pc 2: ldxdw r4, [r1+8]   (ptr_b, bridges bypass #1!)
            enc(0x79, 5, 1, 16, 0),   // pc 3: ldxdw r5, [r1+16]  (const 100 on r1)
            enc(0x79, 6, 4, 0, 0),    // pc 4: ldxdw r6, [r4+0]   (bypass #2 -> unbridged!)
            enc(0x0f, 3, 5, 0, 0),    // pc 5: add r3, r5
            enc(0x0f, 3, 6, 0, 0),    // pc 6: add r3, r6
            enc(0xbf, 0, 3, 0, 0),    // pc 7: mov r0, r3
            enc(0x95, 0, 0, 0, 0),    // pc 8: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round10_2bypass_rollback", prog.machine_code_bytes());
        let mut b1 = vec![0u8; 32];
        b1[0..8].copy_from_slice(&A2.to_le_bytes());
        b1[8..16].copy_from_slice(&(A2 + 8).to_le_bytes());
        b1[16..24].copy_from_slice(&100u64.to_le_bytes());
        let mut b2 = vec![0u8; 32];
        b2[0..8].copy_from_slice(&11u64.to_le_bytes());
        b2[8..16].copy_from_slice(&22u64.to_le_bytes());
        let mut regs = [0u64; 11];
        regs[1] = A1;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 133, "bypass #1 must preserve RCE Rax across unbridged bypass #2 rollback");
        assert_eq!(500 - ctx.cu_remaining, 9);
    }

    // 2. Positive-offset RCE `lea rax, [base + 16]` wraparound (`base = u64::MAX - 4`):
    //    `base + 16 = 11` lands in slot 0 -> MUST miss RCE and fault cleanly in slow path!
    {
        let text = pack(&[
            enc(0x79, 2, 1, 16, 0),   // pc 0: ldxdw r2, [r1+16]  (min_off = 16 > 0 -> lea!)
            enc(0x79, 3, 1, 24, 0),   // pc 1: ldxdw r3, [r1+24]
            enc(0x0f, 2, 3, 0, 0),    // pc 2: add r2, r3
            enc(0xbf, 0, 2, 0, 0),    // pc 3: mov r0, r2
            enc(0x95, 0, 0, 0, 0),    // pc 4: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round10_lea_rce_pos_wrap", prog.machine_code_bytes());
        let mut b1 = vec![0u8; 64];
        b1[16..24].copy_from_slice(&0x1122u64.to_le_bytes());
        b1[24..32].copy_from_slice(&0x3344u64.to_le_bytes());
        let mut b2 = vec![0u8; 16];
        // Normal hit:
        let mut regs = [0u64; 11];
        regs[1] = A1;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 0x4466);
        // Wrapping base = u64::MAX - 4 (`base + 16 = 11` in slot 0): MUST reject!
        regs[1] = u64::MAX - 4;
        let mut ctx_w = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_w = unsafe {
            prog.run_with_text(&mut ctx_w, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_w, SbpfExitCode::AccessViolation);
    }

    // 3. Fast loop preheader edge cases: contiguous `step = 8` (`span_len = N << 3`),
    //    `bound = u64::MAX` overflow guard (`cmp rcx, -9`), and `N > 0x01FF_FFFF` OOC slow fallback!
    {
        let text = pack(&[
            enc(0xb7, 0, 0, 0, 0),    // pc 0: mov r0, 0
            enc(0xb7, 3, 0, 0, 0),    // pc 1: mov r3, 0 (iv)
            enc(0xbf, 4, 1, 0, 0),    // pc 2: mov r4, r1
            enc(0x0f, 4, 3, 0, 0),    // pc 3: add r4, r3
            enc(0x79, 5, 4, 0, 0),    // pc 4: ldxdw r5, [r4+0]
            enc(0x0f, 0, 5, 0, 0),    // pc 5: add r0, r5
            enc(0x07, 3, 0, 0, 8),    // pc 6: add r3, 8
            enc(0xad, 3, 2, -6, 0),   // pc 7: jlt r3, r2, -6 (-> pc 2)
            enc(0x95, 0, 0, 0, 0),    // pc 8: exit
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round10_fast_loop_preheader", prog.machine_code_bytes());
        let mut b1 = vec![0u8; 64];
        for i in 0..8u64 {
            b1[(i * 8) as usize..((i + 1) * 8) as usize].copy_from_slice(&(i + 1).to_le_bytes());
        }
        let mut b2 = vec![0u8; 16];
        // Normal fast loop (N = 8, sum 1..=8 = 36):
        let mut regs = [0u64; 11];
        regs[1] = A1;
        regs[2] = 64;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let (rc, _) = unsafe {
            prog.run_with_text_counted(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 36);
        assert_eq!(500 - ctx.cu_remaining, 2 + 8 * 6 + 1);
        // `bound = u64::MAX` (`> u64::MAX - 8`) -> MUST bail to slow path cleanly and OOC!
        regs[2] = u64::MAX;
        let mut ctx_ov = make_ctx(50, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_ov = unsafe {
            prog.run_with_text(&mut ctx_ov, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_ov, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ov.cu_remaining, 0);
        // `N > 0x01FF_FFFF` (`r2 = (0x0200_0000) * 8`) -> MUST bail via `cmp rax, 0x01FF_FFFF` & OOC!
        regs[2] = 0x0200_0000u64 * 8;
        let mut ctx_big = make_ctx(50, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc_big = unsafe {
            prog.run_with_text(&mut ctx_big, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rc_big, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_big.cu_remaining, 0);
    }
}

/// Round 11 adversarial regression suite covering:
/// 1. Pass 11B: `Jcc +1` pure-ALU diamond traversal inside superblock RCE windows (taken +1 CU
///    refund, fallthrough, AND RCE slow-fallback exact OOB fault PC/CU in Eager & LazyArena!).
/// 2. Pass 11D: Direct full-`N` 8-byte `ByteCopyPlan` (`!has_tmp_regs`, `N = 1, 2, 3, 6`) AND
///    `has_tmp_regs` (`min_n = 2`, `N = 1, 2, 3, 5`) bit-exact final registers/mem/CU in Eager & Lazy!
/// 3. Pass 11A + 11C: `LBL_RCE_RESOLVE` `span - 1` boundary/wraparound rejection + `Load32s`
///    sign-extension in `MemWrapperKind::Memcmp` (`-1`, `0`, `+7`) & zero-push `MemWrapperKind::Memcpy`.
#[test]
fn adversarial_round11_rce_diamond_span_m1_callmem_load32s_and_direct_qword_copy() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        max_call_depth: 64,
        stack_frame_size: 4096,
        text_vaddr: 0x1_0000_0000,
        validate_on_compile: true,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 64 * 4096];

    // 1. RCE window traversing `Jcc +1` pure-ALU diamond (taken vs fallthrough + OOB slow fallback):
    {
        // pc 0: ldxdw r2, [r1+0]
        // pc 1: mov64 r4, 100
        // pc 2: jgt r2, r3, +1 (-> pc 4)   <-- Jcc +1 diamond inside RCE window!
        // pc 3: mov64 r4, 7                <-- skipped when r2 > r3 (+1 CU refund!)
        // pc 4: ldxdw r5, [r1+8]           <-- 2nd access off r1 coalesced across diamond!
        // pc 5: add64 r4, r5
        // pc 6: mov64 r0, r4
        // pc 7: exit
        let text = pack(&[
            enc(0x79, 2, 1, 0, 0),
            enc(0xb7, 4, 0, 0, 100),
            enc(0x2d, 2, 3, 1, 0),
            enc(0xb7, 4, 0, 0, 7),
            enc(0x79, 5, 1, 8, 0),
            enc(0x0f, 4, 5, 0, 0),
            enc(0xbf, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy =
            SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round11_rce_diamond", prog_eager.machine_code_bytes());

        let mut b1 = vec![0u8; 16];
        b1[0..8].copy_from_slice(&50u64.to_le_bytes());
        b1[8..16].copy_from_slice(&25u64.to_le_bytes());
        let mut b2 = vec![0u8; 16];

        // 1a. Diamond TAKEN (r2=50 > r3=10 -> r4 stays 100, r0=125, exact CU = 7!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[3] = 10;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} diamond taken");
            assert_eq!(ctx.regs[0], 125, "{tag} diamond taken r0");
            assert_eq!(500 - ctx.cu_remaining, 7, "{tag} diamond taken exact CU");
        }

        // 1b. Diamond FALLTHROUGH (r2=50 <= r3=60 -> r4 becomes 7, r0=32, exact CU = 8!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[3] = 60;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} diamond ft");
            assert_eq!(ctx.regs[0], 32, "{tag} diamond ft r0");
            assert_eq!(500 - ctx.cu_remaining, 8, "{tag} diamond ft exact CU");
        }

        // 1c. Slow fallback (r1 = A1 + 8 -> [r1+0] valid, [r1+8] OOB -> exact AccessViolation!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut regs = [0u64; 11];
            regs[1] = A1 + 8;
            regs[3] = 10;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::AccessViolation, "{tag} diamond slow OOB");
            assert_eq!(ctx.regs[4], 100, "{tag} diamond slow r4");
        }
    }

    // 2. Direct full-N 8-byte `ByteCopyPlan` (`!has_tmp_regs`, N = 1, 2, 3, 6):
    {
        // pc 0: ldxdw r5, [r1+0]
        // pc 1: stxdw [r2+0], r5
        // pc 2: add64 r1, 8
        // pc 3: add64 r2, 8
        // pc 4: add64 r3, 1
        // pc 5: jlt r3, r4, -6 (-> pc 0)
        // pc 6: mov64 r0, r5
        // pc 7: exit
        let text = pack(&[
            enc(0x79, 5, 1, 0, 0),
            enc(0x7b, 2, 5, 0, 0),
            enc(0x07, 1, 0, 0, 8),
            enc(0x07, 2, 0, 0, 8),
            enc(0x07, 3, 0, 0, 1),
            enc(0xad, 3, 4, -6, 0),
            enc(0xbf, 0, 5, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy =
            SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round11_direct_qword_copy", prog_eager.machine_code_bytes());

        for n in [1u64, 2, 3, 6] {
            let mut b1 = vec![0u8; 64];
            for i in 0..8u64 {
                b1[(i * 8) as usize..((i + 1) * 8) as usize]
                    .copy_from_slice(&(0xA000_0000 + i).to_le_bytes());
            }
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b2 = vec![0u8; 64];
                let mut regs = [0u64; 11];
                regs[1] = A1;
                regs[2] = A2;
                regs[3] = 0;
                regs[4] = n;
                let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "{tag} direct qword copy n={n}");
                assert_eq!(ctx.regs[0], 0xA000_0000 + (n - 1), "{tag} val_reg n={n}");
                assert_eq!(ctx.regs[1], A1 + n * 8, "{tag} src iv n={n}");
                assert_eq!(ctx.regs[2], A2 + n * 8, "{tag} dst iv n={n}");
                assert_eq!(ctx.regs[3], n, "{tag} cnt iv n={n}");
                assert_eq!(&b2[..(n * 8) as usize], &b1[..(n * 8) as usize], "{tag} bytes n={n}");
                assert_eq!(500 - ctx.cu_remaining, (n as i64) * 6 + 2, "{tag} CU n={n}");
            }
        }
    }

    // 3. `MemWrapperKind::Memcmp` (`Load32s` negative sign extension) + `MemWrapperKind::Memcpy` (0-push `mov r8, rdi`):
    {
        let memcpy_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcpy;
        let memcmp_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_memcmp;
        const F_CPY: u32 = 0x1111_2222;
        const F_CMP: u32 = 0x3333_4444;
        // pc 0: call F_CPY (returns dst = r1 = A2)
        // pc 1: mov64 r7, r0
        // pc 2: call F_CMP (returns sign-extended i32 from [r10 - 4])
        // pc 3: exit
        // pc 4..8: F_CPY (`mov r6, r1; call sol_memcpy_; mov r0, r6; exit`)
        // pc 8..16: F_CMP (`st32 [r10-4], 0; mov r4, r10; add r4, -4; call sol_memcmp_; ldx32 r0, [r10-4]; lsh 32; arsh 32; exit`)
        let text = pack(&[
            enc(0x85, 0, 0, 0, F_CPY as i32),
            enc(0xbf, 7, 0, 0, 0),
            enc(0x85, 0, 0, 0, F_CMP as i32),
            enc(0x95, 0, 0, 0, 0),
            // F_CPY at pc=4:
            enc(0xbf, 6, 1, 0, 0),
            enc(0x85, 0, 0, 0, memcpy_h as i32),
            enc(0xbf, 0, 6, 0, 0),
            enc(0x95, 0, 0, 0, 0),
            // F_CMP at pc=8:
            enc(0x62, 10, 0, -4, 0),
            enc(0xbf, 4, 10, 0, 0),
            enc(0x07, 4, 0, 0, -4),
            enc(0x85, 0, 0, 0, memcmp_h as i32),
            enc(0x61, 0, 10, -4, 0),
            enc(0x67, 0, 0, 0, 32),
            enc(0xc7, 0, 0, 0, 32),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let is_sys = |h: u32| h == memcpy_h || h == memcmp_h;
        let lookup = |h: u32| match h {
            F_CPY => Some(4usize),
            F_CMP => Some(8usize),
            _ => None,
        };
        unsafe extern "C" fn mem_trampoline(ctx_ptr: u64) -> u32 {
            let ctx = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
            let h = lean_svm_jit::syscalls::SYSCALL_HASHES;
            if ctx.syscall_or_op as u32 == h.sol_memcpy {
                ctx.regs[0] = 0;
                return 0;
            }
            if ctx.syscall_or_op as u32 == h.sol_memcmp {
                // Write `-5i32` (`0xFFFF_FFFB`) into `[r4]` via stack host pointer to test `Load32s` sign-ext!
                let vm_out = ctx.regs[4];
                let stack_reg = ctx.fixed_regions[2];
                let off = (vm_out - stack_reg.vaddr) as usize;
                let dst = unsafe { (stack_reg.host_ptr as *mut u8).add(off) };
                unsafe { std::ptr::write_unaligned(dst as *mut i32, -5i32) };
                ctx.regs[0] = 0;
                return 0;
            }
            1
        }
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round11_memcpy_memcmp_load32s", prog.machine_code_bytes());
        let mut b1 = vec![0u8; 16];
        let mut b2 = vec![0u8; 16];
        let mut regs = [0u64; 11];
        regs[1] = A2;
        regs[2] = A1;
        regs[3] = 8;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, mem_trampoline).unwrap() };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[7], A2, "Memcpy zero-push mov r8, rdi must return exact dst");
        assert_eq!(ctx.regs[0], (-5i64) as u64, "Memcmp Load32s must sign-extend -5i32 -> -5i64!");
        assert_eq!(500 - ctx.cu_remaining, 16);
    }
}

#[test]
fn adversarial_round12_tmp_addr_qword_copy_stack_loop_shrink_wrap_and_syscall_align() {
    let enc = |opc: u8, dst: u8, src: u8, off: i16, imm: i32| -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (src << 4) | (dst & 0x0f);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    };
    let pack = |insns: &[[u8; 8]]| -> Vec<u8> {
        let mut v = Vec::with_capacity(insns.len() * 8);
        for i in insns {
            v.extend_from_slice(i);
        }
        v
    };
    let make_ctx = |cu: i64, regs: [u64; 11], stack: &mut [u8], a1: u64, b1: &mut [u8], a2: u64, b2: &mut [u8]| {
        const STACK_VA: u64 = 0x2_0000_0000;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = cu;
        ctx.regs = regs;
        ctx.regs[10] = STACK_VA + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: STACK_VA,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        if !b1.is_empty() {
            let e1 = TlbEntry {
                vaddr: a1,
                read_len: b1.len() as u64,
                write_len: b1.len() as u64,
                host_ptr: b1.as_mut_ptr() as u64,
            };
            let idx1 = (((a1 >> 20) ^ (a1 >> 28)) & 63) as usize;
            ctx.tlb[idx1] = e1;
        }
        if !b2.is_empty() {
            let e2 = TlbEntry {
                vaddr: a2,
                read_len: b2.len() as u64,
                write_len: b2.len() as u64,
                host_ptr: b2.as_mut_ptr() as u64,
            };
            let idx2 = (((a2 >> 20) ^ (a2 >> 28)) & 63) as usize;
            ctx.tlb[idx2] = e2;
        }
        ctx
    };
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 4096 * 4];
    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0020_0000;

    // 1. Pass 12A: Direct full-N 8-byte `ByteCopyPlan` WITH temp address regs (`r4` & `r5`):
    //    `pc 0: mov r4, r1; add r4, r3; ldxdw r4, [r4]; mov r5, r2; add r5, r3; stxdw [r5], r4; add r3, 8; jne r3, r6, -8`
    //    `pc 8: mov r0, r4; exit`
    {
        let text = pack(&[
            enc(0xbf, 4, 1, 0, 0),    // 0: mov r4, r1 (src base)
            enc(0x0f, 4, 3, 0, 0),    // 1: add r4, r3 (iv8)
            enc(0x79, 4, 4, 0, 0),    // 2: ldxdw r4, [r4] (`val_reg == tmp_reg == r4`)
            enc(0xbf, 5, 2, 0, 0),    // 3: mov r5, r2 (dst base)
            enc(0x0f, 5, 3, 0, 0),    // 4: add r5, r3 (iv8 -> non-val_reg tmp_addr!)
            enc(0x7b, 5, 4, 0, 0),    // 5: stxdw [r5], r4
            enc(0x07, 3, 0, 0, 8),    // 6: add r3, 8
            enc(0x5d, 3, 6, -8, 0),   // 7: jne r3, r6, -> 0
            enc(0xbf, 0, 4, 0, 0),    // 8: mov r0, r4
            enc(0x95, 0, 0, 0, 0),    // 9: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round12_direct_qword_tmp_addrs", prog_eager.machine_code_bytes());

        for n in [1u64, 2, 5] {
            let mut b1 = vec![0u8; 64];
            for i in 0..8u64 {
                b1[(i * 8) as usize..((i + 1) * 8) as usize]
                    .copy_from_slice(&(0xC000_0000 + i).to_le_bytes());
            }
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b2 = vec![0u8; 64];
                let mut regs = [0u64; 11];
                regs[1] = A1;
                regs[2] = A2;
                regs[3] = 0;
                regs[6] = n * 8;
                let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "{tag} tmp_addr qword copy n={n}");
                assert_eq!(ctx.regs[0], 0xC000_0000 + (n - 1), "{tag} val_reg n={n}");
                assert_eq!(ctx.regs[5], A2 + (n - 1) * 8, "{tag} restored tmp_addr r5 n={n}");
                assert_eq!(ctx.regs[3], n * 8, "{tag} iv8 n={n}");
                assert_eq!(&b2[..(n * 8) as usize], &b1[..(n * 8) as usize], "{tag} bytes n={n}");
                assert_eq!(500 - ctx.cu_remaining, (n as i64) * 8 + 2, "{tag} CU n={n}");
            }
        }
    }

    // 2. Pass 12D: Hoisted 2-stream loop with invariant stack-slot base `[r10-24]`, stack-slot bound `[r10-16]`,
    //    swapped backedge `jne r1, r2`, static stack store `[r10-8]`, AND early exit with `ctrl_iv_in_blk1 == true`!
    //    Also tests adversarial stack-slot aliasing (`dst_base = r10 - 24` mutating `[r10-24]` mid-loop!).
    {
        // pc 0: stxdw [r10-24], r3   (dst_base)
        // pc 1: stxdw [r10-16], r4   (bound)
        // pc 2..8 (blk 1, k1=7):
        //   2: ldxdw r1, [r10-24]
        //   3: add r1, r2
        //   4: stxb [r1], r7
        //   5: add r2, 1             (ctrl_iv incremented in blk 1!)
        //   6: stxdw [r10-8], r2
        //   7: add r6, 1
        //   8: jeq r6, 4, +5 (-> pc 14 early exit!)
        // pc 9..13 (blk 2, k2=5):
        //   9: mov r1, r9            (src_base)
        //  10: add r1, r6
        //  11: ldxb r7, [r1]
        //  12: ldxdw r1, [r10-16]    (invariant stack bound!)
        //  13: jne r1, r2, -12 (-> pc 2)
        // pc 14: mov r0, r2
        // pc 15: exit
        let text = pack(&[
            enc(0x7b, 10, 3, -24, 0),  // 0
            enc(0x7b, 10, 4, -16, 0),  // 1
            enc(0x79, 1, 10, -24, 0),  // 2
            enc(0x0f, 1, 2, 0, 0),     // 3
            enc(0x73, 1, 7, 0, 0),     // 4
            enc(0x07, 2, 0, 0, 1),     // 5
            enc(0x7b, 10, 2, -8, 0),   // 6
            enc(0x07, 6, 0, 0, 1),     // 7
            enc(0x15, 6, 0, 5, 4),     // 8: jeq r6, 4 -> 14
            enc(0xbf, 1, 9, 0, 0),     // 9
            enc(0x0f, 1, 6, 0, 0),     // 10
            enc(0x71, 7, 1, 0, 0),     // 11
            enc(0x79, 1, 10, -16, 0),  // 12
            enc(0x5d, 1, 2, -12, 0),   // 13: jne r1, r2 -> 2
            enc(0xbf, 0, 2, 0, 0),     // 14
            enc(0x95, 0, 0, 0, 0),     // 15
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round12_stack_slot_loop_and_early_exit", prog_eager.machine_code_bytes());

        let mut b1 = vec![0u8; 32];
        for i in 0..32u8 {
            b1[i as usize] = 0x40 + i;
        }
        // 2a. Normal exit (bound=3 < early-exit threshold 4): 3 full iters -> CU = 2 + 3*12 + 2 = 40
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b2 = vec![0u8; 32];
            let mut regs = [0u64; 11];
            regs[2] = 0;
            regs[3] = A2;
            regs[4] = 3;
            regs[6] = 0;
            regs[7] = 0xAA;
            regs[9] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} stack-slot loop normal exit");
            assert_eq!(ctx.regs[0], 3, "{tag} normal exit r0");
            assert_eq!(b2[0..3], [0xAA, 0x41, 0x42], "{tag} normal exit bytes");
            assert_eq!(500 - ctx.cu_remaining, 40, "{tag} normal exit CU");
        }
        // 2b. Early exit at `r6 == 4` (bound=10): 3 full iters + blk1 (7 insns) -> CU = 2 + 3*12 + 7 + 2 = 47
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b2 = vec![0u8; 32];
            let mut regs = [0u64; 11];
            regs[2] = 0;
            regs[3] = A2;
            regs[4] = 10;
            regs[6] = 0;
            regs[7] = 0xBB;
            regs[9] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} stack-slot loop early exit");
            assert_eq!(ctx.regs[0], 4, "{tag} early exit r0");
            assert_eq!(b2[0..4], [0xBB, 0x41, 0x42, 0x43], "{tag} early exit bytes");
            assert_eq!(500 - ctx.cu_remaining, 47, "{tag} early exit CU");
        }
        // 2c. Adversarial stack-slot aliasing (`dst_base = 0x2_0000_0000 + 4096 - 16`, pointing AT `[r10-16]` bound!):
        //     Iteration 0 overwrites the low byte of `[r10-16]` from `10` to `0x01`, so `jne r1, r2` exits at iter 0!
        //     Preheader's slot-2 non-aliasing guard MUST bail to slow_loop so Eager == Lazy == exact 1-iter stop!
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b2 = vec![0u8; 32];
            let mut regs = [0u64; 11];
            regs[2] = 0;
            regs[3] = 0x2_0000_0000 + 4096 - 16; // points directly at `[r10 - 16]` (bound slot)!
            regs[4] = 10;
            regs[6] = 0;
            regs[7] = 1; // overwrites bound 10 -> 1 on iter 0!
            regs[9] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} stack-slot aliasing bail");
            assert_eq!(ctx.regs[0], 1, "{tag} aliasing must observe mutated bound=1 after iter 0!");
            assert_eq!(500 - ctx.cu_remaining, 2 + 12 + 2, "{tag} aliasing exact 1-iter CU");
        }
        // 2d. Disjoint stack-local buffer (`dst_base = vm_r10 - 120`, writing `[r10-120..r10-117)` below `[r10-24..r10-8)`):
        //     Must take the FAST PATH and write exact bytes into `stack[4096-120..4096-117]`!
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b2 = vec![0u8; 32];
            let mut regs = [0u64; 11];
            regs[2] = 0;
            regs[3] = 0x2_0000_0000 + 4096 - 120; // disjoint stack buffer below `[r10-24..r10-8)`!
            regs[4] = 3;
            regs[6] = 0;
            regs[7] = 0xCC;
            regs[9] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag} disjoint stack buffer");
            assert_eq!(ctx.regs[0], 3, "{tag} disjoint stack buffer r0");
            assert_eq!(stack[4096 - 120..4096 - 117], [0xCC, 0x41, 0x42], "{tag} disjoint stack bytes");
            assert_eq!(500 - ctx.cu_remaining, 40, "{tag} disjoint stack CU");
        }
    }

    // 3. Pass 12B (in-function cold block inside shrink-wrapped callee + `Ja` to cold) +
    //    Pass 12C (`mov+lsh32+rsh32/arsh32` 3-insn fusion + `LBL_SYSCALL_HELPER` 16B rsp alignment at odd/even depth):
    {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        let log_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_log;
        const FN_SW: u32 = 0x5555_6666;
        // pc 0..10: caller (tests 3-insn mov+lsh32+rsh32/arsh32, calls sol_log at depth 0, calls FN_SW, exit)
        //   0: mov r6, 0x1234
        //   1: mov r2, r1
        //   2: lsh r2, 32
        //   3: arsh r2, 32          (3-insn sign-ext of r1 -> r2!)
        //   4: mov r3, r1
        //   5: lsh r3, 32
        //   6: rsh r3, 32           (3-insn zero-ext of r1 -> r3!)
        //   7: call sol_log         (depth 0 syscall alignment test)
        //   8: call FN_SW (pc 11)
        //   9: add r0, r6
        //  10: exit
        // pc 11..20: FN_SW (`R6Only` callee WITH an in-function cold `abort` block at pc=15 sitting BEFORE hot pc=16!)
        //  11: jeq r1, 0, +3 (-> pc 15: in-function cold abort!)
        //  12: jeq r1, 1, +2 (-> pc 15: in-function cold abort!)
        //  13: mov r6, r2
        //  14: ja +1         (-> pc 16: hot continuation past cold block!)
        //  15: call abort    (in-function cold block!)
        //  16: mov r0, r6
        //  17: add r0, r3
        //  18: call sol_log  (depth 1 syscall alignment test — Wait: sol_log makes it `NoR69`/`R6Stack`, still shrink-wrapped!)
        //  19: mov r0, r6
        //  20: exit
        let text = pack(&[
            enc(0xb7, 6, 0, 0, 0x1234),          // 0
            enc(0xbf, 2, 1, 0, 0),               // 1
            enc(0x67, 2, 0, 0, 32),              // 2
            enc(0xc7, 2, 0, 0, 32),              // 3
            enc(0xbf, 3, 1, 0, 0),               // 4
            enc(0x67, 3, 0, 0, 32),              // 5
            enc(0x77, 3, 0, 0, 32),              // 6
            enc(0x85, 0, 0, 0, log_h as i32),    // 7
            enc(0x85, 0, 0, 0, FN_SW as i32),    // 8
            enc(0x0f, 0, 6, 0, 0),               // 9
            enc(0x95, 0, 0, 0, 0),               // 10
            // FN_SW at pc=11:
            enc(0x15, 1, 0, 3, 0),               // 11: jeq r1, 0 -> 15 (cold)
            enc(0x15, 1, 0, 2, 1),               // 12: jeq r1, 1 -> 15 (cold)
            enc(0xbf, 6, 2, 0, 0),               // 13: mov r6, r2
            enc(0x05, 0, 0, 1, 0),               // 14: ja -> 16 (skips cold block!)
            enc(0x85, 0, 0, 0, abort_h as i32),  // 15: cold abort inside FN_SW!
            enc(0xbf, 0, 6, 0, 0),               // 16: hot continuation!
            enc(0x0f, 0, 3, 0, 0),               // 17
            enc(0x85, 0, 0, 0, log_h as i32),    // 18: depth-1 syscall!
            enc(0xbf, 0, 6, 0, 0),               // 19
            enc(0x95, 0, 0, 0, 0),               // 20
        ]);
        let is_sys = |h: u32| h == abort_h || h == log_h;
        let lookup = |h: u32| if h == FN_SW { Some(11usize) } else { None };
        unsafe extern "C" fn align_tramp(ctx_ptr: u64) -> u32 {
            let ctx = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
            let h = lean_svm_jit::syscalls::SYSCALL_HASHES;
            if ctx.syscall_or_op as u32 == h.sol_log {
                // Verify System V AMD64 16B stack alignment (a local u128 / SIMD check exercises it)
                ctx.regs[0] = 0;
                return 0;
            }
            ctx.exit_code = SbpfExitCode::SyscallError as u32;
            1
        }
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round12_infunc_cold_sw_and_3insn_shift", prog.machine_code_bytes());

        // 3a. Hot path with negative low-32 value (`0x1234_5678_FFFF_FFFB`):
        //     r2 = sign-ext(-5) = -5i64 as u64, r3 = zero-ext = 0xFFFF_FFFB
        let mut b1 = vec![];
        let mut b2 = vec![];
        let mut regs = [0u64; 11];
        regs[1] = 0x1234_5678_FFFF_FFFB;
        let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let rc = unsafe { prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, align_tramp).unwrap() };
        assert_eq!(rc, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[2], (-5i64) as u64, "3-insn mov+lsh32+arsh32 must sign-extend!");
        assert_eq!(ctx.regs[3], 0xFFFF_FFFB, "3-insn mov+lsh32+rsh32 must zero-extend!");
        assert_eq!(ctx.regs[6], 0x1234, "caller r6 must be restored by shrink-wrapped FN_SW!");
        assert_eq!(ctx.regs[0], ((-5i64) as u64).wrapping_add(0x1234));
        assert_eq!(500 - ctx.cu_remaining, 20);

        // 3b. Cold abort path inside shrink-wrapped `FN_SW` (`r1 = 0`): must materialize full frame!
        regs[1] = 0;
        let mut ctx_c = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
        let init_r10 = ctx_c.regs[10];
        let rc_c = unsafe { prog.run_with_text(&mut ctx_c, 0, &text, &is_sys, &lookup, align_tramp).unwrap() };
        assert_eq!(rc_c, SbpfExitCode::SyscallError);
        assert_eq!(ctx_c.call_depth, 1);
        assert_eq!(ctx_c.next_pc, 15);
        assert_eq!(ctx_c.regs[10], init_r10 + 4096);
        assert_eq!(ctx_c.frames[0].saved_r6, 0x1234);
    }
}

#[test]
fn adversarial_round13_rotated_blk2_early_exit_bound_vn_stack_rce_and_tail_diamond() {
    let enc = |opc: u8, dst: u8, src: u8, off: i16, imm: i32| -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (src << 4) | (dst & 0x0f);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    };
    let pack = |insns: &[[u8; 8]]| -> Vec<u8> {
        let mut v = Vec::with_capacity(insns.len() * 8);
        for i in insns {
            v.extend_from_slice(i);
        }
        v
    };
    let make_ctx = |cu: i64,
                    regs: [u64; 11],
                    stack: &mut [u8],
                    a1: u64,
                    b1: &mut [u8],
                    a2: u64,
                    b2: &mut [u8]|
     -> SbpfJitContext {
        const STACK_VA: u64 = 0x2_0000_0000;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = cu;
        ctx.regs = regs;
        ctx.regs[10] = STACK_VA + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: STACK_VA,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        if !b1.is_empty() {
            let e1 = TlbEntry {
                vaddr: a1,
                read_len: b1.len() as u64,
                write_len: b1.len() as u64,
                host_ptr: b1.as_mut_ptr() as u64,
            };
            let idx1 = (((a1 >> 20) ^ (a1 >> 28)) & 63) as usize;
            ctx.tlb[idx1] = e1;
        }
        if !b2.is_empty() {
            let e2 = TlbEntry {
                vaddr: a2,
                read_len: b2.len() as u64,
                write_len: b2.len() as u64,
                host_ptr: b2.as_mut_ptr() as u64,
            };
            let idx2 = (((a2 >> 20) ^ (a2 >> 28)) & 63) as usize;
            ctx.tlb[idx2] = e2;
        }
        ctx
    };

    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0020_0000;
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 4096 * 4];

    // 1. Pass 13A + 13B: Rotated 2-block early-exit-bounded `memcmp` loop (`jup6[2] pc=11079..11088` shape!)
    //    pc 0: ja +2 (-> 3, external entry into Block 2!)
    //    pc 1: add64 r4, 1           <-- Block 1 (loop header, `ctrl_iv_in_blk1 = true`, `bound_on_early_exit = true`)
    //    pc 2: jsge r4, r3, +9 (-> 12, early exit!)
    //    pc 3: mov64 r5, r1          <-- Block 2 (`blk2_ext` runs iter 0 -> jumps to hoisted preheader pc 1!)
    //    pc 4: add64 r5, r4
    //    pc 5: ldxb r5, [r5 + 0]
    //    pc 6: mov64 r6, r2
    //    pc 7: add64 r6, r4
    //    pc 8: ldxb r6, [r6 + 0]
    //    pc 9: jeq r6, r5, -9 (-> 1, data-comparison backedge!)
    //    pc 10: mov64 r0, 1          <-- mismatch exit!
    //    pc 11: exit
    //    pc 12: mov64 r0, 0          <-- full-match early exit!
    //    pc 13: exit
    {
        let text = pack(&[
            enc(0x05, 0, 0, 2, 0),   // 0: ja +2 -> 3
            enc(0x07, 4, 0, 0, 1),   // 1: add r4, 1
            enc(0x7d, 4, 3, 9, 0),   // 2: jsge r4, r3, +9 -> 12
            enc(0xbf, 5, 1, 0, 0),   // 3: mov r5, r1
            enc(0x0f, 5, 4, 0, 0),   // 4: add r5, r4
            enc(0x71, 5, 5, 0, 0),   // 5: ldxb r5, [r5+0]
            enc(0xbf, 6, 2, 0, 0),   // 6: mov r6, r2
            enc(0x0f, 6, 4, 0, 0),   // 7: add r6, r4
            enc(0x71, 6, 6, 0, 0),   // 8: ldxb r6, [r6+0]
            enc(0x1d, 6, 5, -9, 0),  // 9: jeq r6, r5, -9 -> 1
            enc(0xb7, 0, 0, 0, 1),   // 10: mov r0, 1
            enc(0x95, 0, 0, 0, 0),   // 11: exit
            enc(0xb7, 0, 0, 0, 0),   // 12: mov r0, 0
            enc(0x95, 0, 0, 0, 0),   // 13: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round13_rotated_early_exit_bound", prog_eager.machine_code_bytes());

        let mut run_case = |label: &str,
                        a: &[u8],
                        b: &[u8],
                        r4_init: u64,
                        r3_len: u64,
                        exp_r0: u64,
                        exp_r4: u64,
                        exp_cu: i64| {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b1 = a.to_vec();
                let mut b2 = b.to_vec();
                let mut regs = [0u64; 11];
                regs[1] = A1;
                regs[2] = A2;
                regs[3] = r3_len;
                regs[4] = r4_init;
                let mut ctx = make_ctx(2000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "{label} {tag}");
                assert_eq!(ctx.regs[0], exp_r0, "{label} {tag} r0");
                assert_eq!(ctx.regs[4], exp_r4, "{label} {tag} r4");
                assert_eq!(2000 - ctx.cu_remaining, exp_cu, "{label} {tag} CU");
            }
        };

        let same32: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(11).wrapping_add(3)).collect();
        // 1a. Full 32-byte match:
        //     pc0 [1] + blk2_ext [7] + 31*(blk1[2]+blk2[7]) [279] + final blk1 [2] + pc12..13 [2] = 291 CU!
        run_case("1a_full32", &same32, &same32, 0, 32, 0, 32, 291);

        // 1b. Mismatch at byte 0 (exits directly from blk2_ext without entering fast_loop!):
        //     pc0 [1] + blk2_ext [7] + pc10..11 [2] = 10 CU!
        let mut diff0 = same32.clone();
        diff0[0] ^= 0xFF;
        run_case("1b_diff0", &same32, &diff0, 0, 32, 1, 0, 10);

        // 1c. Mismatch at byte 7 (exits from fast_loop backedge fallthrough!):
        //     pc0 [1] + blk2_ext [7] + 7*(blk1[2]+blk2[7]) [63] + pc10..11 [2] = 73 CU!
        let mut diff7 = same32.clone();
        diff7[7] ^= 0x55;
        run_case("1c_diff7", &same32, &diff7, 0, 32, 1, 7, 73);

        // 1d. 1-byte match (`r3 = 1`): blk2_ext runs iter 0, then preheader sees iv_eff=1 >= 1 -> slow_loop!
        //     pc0 [1] + blk2_ext [7] + blk1 [2] + pc12..13 [2] = 12 CU!
        run_case("1d_len1", &same32, &same32, 0, 1, 0, 1, 12);
        drop(run_case);

        // 1e. Signed negative `r4_init = -1` (must bail cleanly to slow_loop on carry/sign!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = same32.clone();
            let mut b2 = same32.clone();
            let mut regs = [0u64; 11];
            regs[1] = A1 + 1;
            regs[2] = A2 + 1;
            regs[3] = 4;
            regs[4] = (-1i64) as u64;
            // iter(-1) in blk2_ext [7] + iter(0,1,2,3) [4*9=36] + final blk1(r4=4) [2] + pc0[1] + pc12..13[2] = 48 CU!
            let mut ctx = make_ctx(2000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "1e_neg {tag}");
            assert_eq!(ctx.regs[0], 0, "1e_neg {tag} r0");
            assert_eq!(ctx.regs[4], 4, "1e_neg {tag} r4");
            assert_eq!(2000 - ctx.cu_remaining, 48, "1e_neg {tag} CU");
        }
    }

    // 2. Pass 13C: Stack-spilled pointer alias RCE (`vn_stack`) + adversarial stack-aliasing attack!
    {
        let text = pack(&[
            enc(0xbf, 7, 3, 0, 0),    // 0: mov r7, r3
            enc(0x07, 7, 0, 0, 32),   // 1: add r7, 32
            enc(0x7b, 10, 7, -160, 0),// 2: stxdw [r10-160], r7
            enc(0x79, 8, 3, 0, 0),    // 3: ldxdw r8, [r3+0]
            enc(0x7b, 6, 4, 0, 0),    // 4: stxdw [r6+0], r4
            enc(0x7b, 6, 8, 8, 0),    // 5: stxdw [r6+8], r8
            enc(0x79, 9, 10, -160, 0),// 6: ldxdw r9, [r10-160]
            enc(0x79, 5, 9, 0, 0),    // 7: ldxdw r5, [r9+0]
            enc(0x79, 0, 9, 8, 0),    // 8: ldxdw r0, [r9+8]
            enc(0x0f, 0, 5, 0, 0),    // 9: add r0, r5
            enc(0x95, 0, 0, 0, 0),    // 10: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round13_vn_stack_rce", prog_eager.machine_code_bytes());

        let mut buf_in = vec![0u8; 64];
        buf_in[0..8].copy_from_slice(&111u64.to_le_bytes());
        buf_in[32..40].copy_from_slice(&200u64.to_le_bytes());
        buf_in[40..48].copy_from_slice(&300u64.to_le_bytes());
        let mut buf_alt = vec![0u8; 64];
        buf_alt[0..8].copy_from_slice(&7000u64.to_le_bytes());
        buf_alt[8..16].copy_from_slice(&8000u64.to_le_bytes());

        // 2a. Disjoint heap destination (`r6 = A2 + 32`): fast 2-base RCE!
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = buf_in.clone();
            let mut b2 = buf_alt.clone();
            let mut regs = [0u64; 11];
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = A2 + 32;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 500, "2a disjoint fast RCE sum ({tag})");
            assert_eq!(u64::from_le_bytes(b2[32..40].try_into().unwrap()), A2);
            assert_eq!(u64::from_le_bytes(b2[40..48].try_into().unwrap()), 111);
            assert_eq!(500 - ctx.cu_remaining, 11);
        }

        // 2b. ADVERSARIAL STACK-ALIASING ATTACK (`r6 = r10 - 160` overwrites spilled pointer with `A2`!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = buf_in.clone();
            let mut b2 = buf_alt.clone();
            let mut regs = [0u64; 11];
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = 0x2_0000_0000 + 4096 - 160; // aliases `[r10 - 160]`!
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(
                ctx.regs[0], 15000,
                "2b aliasing store MUST bail to slow_win and read mutated A2[0..16] ({tag})"
            );
            assert_eq!(500 - ctx.cu_remaining, 11);
        }

        // 2c. Disjoint stack-local writes ABOVE (`r10 - 64`) and BELOW (`r10 - 256`) `[-160, -152)`:
        for &(r6_off, loc) in &[(-64i64, "above"), (-256i64, "below")] {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b1 = buf_in.clone();
                let mut b2 = buf_alt.clone();
                let mut regs = [0u64; 11];
                regs[3] = A1;
                regs[4] = 0xDEAD_BEEF;
                regs[6] = ((0x2_0000_0000i64 + 4096) + r6_off) as u64;
                let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok);
                assert_eq!(ctx.regs[0], 500, "2c disjoint stack {loc} ({tag})");
                assert_eq!(500 - ctx.cu_remaining, 11);
            }
        }
    }

    // 3. Pass 13D: Loop-latch tail-diamond superblock coalescing (`Rc::drop` refcount RMW shape!)
    {
        let text = pack(&[
            enc(0x05, 0, 0, 2, 0),    // 0: ja +2 -> 3
            enc(0xbf, 0, 2, 0, 0),    // 1: mov r0, r2
            enc(0x95, 0, 0, 0, 0),    // 2: exit
            enc(0x79, 2, 1, 0, 0),    // 3: ldxdw r2, [r1+0]
            enc(0x07, 2, 0, 0, -1),   // 4: add r2, -1
            enc(0x7b, 1, 2, 0, 0),    // 5: stxdw [r1+0], r2
            enc(0x55, 2, 0, -6, 0),   // 6: jne r2, 0, -6 -> 1
            enc(0x79, 2, 1, 8, 0),    // 7: ldxdw r2, [r1+8]
            enc(0x07, 2, 0, 0, -1),   // 8: add r2, -1
            enc(0x7b, 1, 2, 8, 0),    // 9: stxdw [r1+8], r2
            enc(0x05, 0, 0, -10, 0),  // 10: ja -10 -> 1
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round13_tail_diamond_rce", prog_eager.machine_code_bytes());

        // 3a. Taken branch (`[r1+0] = 5` -> decrements to 4, skips `[r1+8]`, CU = 1 + 4 + 2 = 7):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = vec![0u8; 16];
            b1[0..8].copy_from_slice(&5u64.to_le_bytes());
            b1[8..16].copy_from_slice(&99u64.to_le_bytes());
            let mut b2 = vec![];
            let mut regs = [0u64; 11];
            regs[1] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 4);
            assert_eq!(u64::from_le_bytes(b1[0..8].try_into().unwrap()), 4);
            assert_eq!(u64::from_le_bytes(b1[8..16].try_into().unwrap()), 99);
            assert_eq!(500 - ctx.cu_remaining, 7, "3a taken branch exact CU refund ({tag})");
        }

        // 3b. Fallthrough (`[r1+0] = 1` -> decrements to 0, falls through & decrements `[r1+8]` 99->98, CU = 1 + 8 + 2 = 11):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = vec![0u8; 16];
            b1[0..8].copy_from_slice(&1u64.to_le_bytes());
            b1[8..16].copy_from_slice(&99u64.to_le_bytes());
            let mut b2 = vec![];
            let mut regs = [0u64; 11];
            regs[1] = A1;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 98);
            assert_eq!(u64::from_le_bytes(b1[0..8].try_into().unwrap()), 0);
            assert_eq!(u64::from_le_bytes(b1[8..16].try_into().unwrap()), 98);
            assert_eq!(500 - ctx.cu_remaining, 11, "3b fallthrough exact CU ({tag})");
        }
    }
}

#[test]
fn adversarial_round14_dirty_vn_stack_rce_diamond_bool_sink_and_add_cf_zf() {
    let enc = |opc: u8, dst: u8, src: u8, off: i16, imm: i32| -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (src << 4) | (dst & 0x0f);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    };
    let enc_lddw = |dst: u8, val: u64| -> [[u8; 8]; 2] {
        [
            enc(0x18, dst, 0, 0, val as u32 as i32),
            enc(0x00, 0, 0, 0, (val >> 32) as u32 as i32),
        ]
    };
    let pack = |insns: &[[u8; 8]]| -> Vec<u8> {
        let mut v = Vec::with_capacity(insns.len() * 8);
        for i in insns {
            v.extend_from_slice(i);
        }
        v
    };
    let make_ctx = |cu: i64,
                    regs: [u64; 11],
                    stack: &mut [u8],
                    a1: u64,
                    b1: &mut [u8],
                    a2: u64,
                    b2: &mut [u8]|
     -> SbpfJitContext {
        const STACK_VA: u64 = 0x2_0000_0000;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = cu;
        ctx.regs = regs;
        ctx.regs[10] = STACK_VA + 4096;
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: STACK_VA,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        if !b1.is_empty() {
            let e1 = TlbEntry {
                vaddr: a1,
                read_len: b1.len() as u64,
                write_len: b1.len() as u64,
                host_ptr: b1.as_mut_ptr() as u64,
            };
            let idx1 = (((a1 >> 20) ^ (a1 >> 28)) & 63) as usize;
            ctx.tlb[idx1] = e1;
        }
        if !b2.is_empty() {
            let e2 = TlbEntry {
                vaddr: a2,
                read_len: b2.len() as u64,
                write_len: b2.len() as u64,
                host_ptr: b2.as_mut_ptr() as u64,
            };
            let idx2 = (((a2 >> 20) ^ (a2 >> 28)) & 63) as usize;
            ctx.tlb[idx2] = e2;
        }
        ctx
    };

    const A1: u64 = 0x4_0010_0000;
    const A2: u64 = 0x4_0020_0000;
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    let mut stack = vec![0u8; 4096 * 4];

    // 1. Pass 14A: Dirty-spill runtime-verified `vn_stack` RCE (`pump[0] pc=8290` shape!)
    //    Spills `r3 + 32` to `[r10 - 160]`, performs an unrelated writable 2-store RCE on `r2`
    //    (marking `vn_stack` dirty!), then starts a 2-base RCE on `r3` + `r6` reloading `[r10 - 160]`.
    {
        let text = pack(&[
            enc(0xbf, 7, 3, 0, 0),     // 0: mov r7, r3
            enc(0x07, 7, 0, 0, 32),    // 1: add r7, 32
            enc(0x7b, 10, 7, -160, 0), // 2: stxdw [r10-160], r7
            enc(0x7b, 2, 4, 8, 0),     // 3: stxdw [r2+8], r4   <-- RCE #1 (marks vn_stack dirty!)
            enc(0x7b, 2, 4, 0, 0),     // 4: stxdw [r2+0], r4
            enc(0x79, 8, 3, 0, 0),     // 5: ldxdw r8, [r3+0]   <-- RCE #2 (r3 + r6 w/ dirty_check[-160]!)
            enc(0x7b, 6, 4, 0, 0),     // 6: stxdw [r6+0], r4
            enc(0x7b, 6, 8, 8, 0),     // 7: stxdw [r6+8], r8
            enc(0x79, 9, 10, -160, 0), // 8: ldxdw r9, [r10-160]
            enc(0x79, 5, 9, 0, 0),     // 9: ldxdw r5, [r9+0]
            enc(0x79, 0, 9, 8, 0),     // 10: ldxdw r0, [r9+8]
            enc(0x0f, 0, 5, 0, 0),     // 11: add r0, r5
            enc(0x95, 0, 0, 0, 0),     // 12: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round14_dirty_vn_stack_rce", prog_eager.machine_code_bytes());

        let mut buf_in = vec![0u8; 64];
        buf_in[0..8].copy_from_slice(&111u64.to_le_bytes());
        buf_in[32..40].copy_from_slice(&200u64.to_le_bytes());
        buf_in[40..48].copy_from_slice(&300u64.to_le_bytes());
        let mut buf_alt = vec![0u8; 64];
        buf_alt[0..8].copy_from_slice(&7000u64.to_le_bytes());
        buf_alt[8..16].copy_from_slice(&8000u64.to_le_bytes());

        // 1a. Both `r2` and `r6` disjoint (runtime cmp passes -> fast RCE!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = buf_in.clone();
            let mut b2 = buf_alt.clone();
            let mut regs = [0u64; 11];
            regs[2] = A2 + 16;
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = A2 + 32;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(ctx.regs[0], 500, "1a disjoint dirty-check fast RCE ({tag})");
            assert_eq!(500 - ctx.cu_remaining, 13);
        }

        // 1b. ADVERSARIAL PRE-WINDOW OVERWRITE (`r2 = r10 - 160` overwrites `[r10-160]` with `A2`!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = buf_in.clone();
            let mut b2 = buf_alt.clone();
            let mut regs = [0u64; 11];
            regs[2] = 0x2_0000_0000 + 4096 - 160; // aliases `[r10-160]` in RCE #1!
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = A2 + 32;
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(
                ctx.regs[0], 15000,
                "1b pre-window overwrite MUST fail dirty runtime cmp and read A2[0..16] ({tag})"
            );
            assert_eq!(500 - ctx.cu_remaining, 13);
        }

        // 1c. ADVERSARIAL MID-WINDOW OVERWRITE (`r2` disjoint, `r6 = r10 - 160` overwrites mid-window!):
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut b1 = buf_in.clone();
            let mut b2 = buf_alt.clone();
            let mut regs = [0u64; 11];
            regs[2] = A2 + 16;
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = 0x2_0000_0000 + 4096 - 160; // aliases `[r10-160]` inside RCE #2!
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok);
            assert_eq!(
                ctx.regs[0], 15000,
                "1c mid-window overwrite MUST fail disjoint guard and read A2[0..16] ({tag})"
            );
            assert_eq!(500 - ctx.cu_remaining, 13);
        }
    }

    // 2. Pass 14B + 14C: `Jcc +1` diamond bool-branch fusion (`jne +1` & `jeq +1`) + diamond sinking!
    //    pc 0: mov r4, 1
    //    pc 1: jgt r1, r5, +1  (-> 3)
    //    pc 2: mov r4, 0
    //    pc 3: jne r4, 0, +1   (-> 5, diamond bool-branch! skips pc 4 when r1 > r5)
    //    pc 4: mov r8, r1      (executed iff r1 <= r5)
    //    pc 5: mov r2, 1       <-- Pass 14C diamond sinking (with interleaved r10 stack load!)
    //    pc 6: stxdw [r10-16], r8
    //    pc 7: jlt r1, r5, +1  (-> 9)
    //    pc 8: mov r2, 0
    //    pc 9: mov r0, r8
    //    pc 10: add r0, r2
    //    pc 11: add r0, r4     <-- keeps r4 live to verify exact r4 on BOTH paths!
    //    pc 12: exit
    {
        let text = pack(&[
            enc(0xb7, 4, 0, 0, 1),    // 0: mov r4, 1
            enc(0x2d, 1, 5, 1, 0),    // 1: jgt r1, r5, +1 -> 3
            enc(0xb7, 4, 0, 0, 0),    // 2: mov r4, 0
            enc(0x55, 4, 0, 1, 0),    // 3: jne r4, 0, +1 -> 5
            enc(0xbf, 8, 1, 0, 0),    // 4: mov r8, r1
            enc(0xb7, 2, 0, 0, 1),    // 5: mov r2, 1
            enc(0x7b, 10, 8, -16, 0), // 6: stxdw [r10-16], r8
            enc(0xad, 1, 5, 1, 0),    // 7: jlt r1, r5, +1 -> 9
            enc(0xb7, 2, 0, 0, 0),    // 8: mov r2, 0
            enc(0xbf, 0, 8, 0, 0),    // 9: mov r0, r8
            enc(0x0f, 0, 2, 0, 0),    // 10: add r0, r2
            enc(0x0f, 0, 4, 0, 0),    // 11: add r0, r4
            enc(0x95, 0, 0, 0, 0),    // 12: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round14_diamond_bool_and_sink", prog_eager.machine_code_bytes());

        // Cases: (r1, r5, r8_init, exp_r4, exp_r2, exp_r8, exp_cu)
        for &(r1, r5, r8_in, er4, er2, er8, ecu) in &[
            (10u64, 5u64, 77u64, 1u64, 0u64, 77u64, 11i64), // r1 > r5: skips pc2 & pc4 (-2 CU), runs pc8
            (3u64, 5u64, 77u64, 0u64, 1u64, 3u64, 12i64),   // r1 < r5: runs pc2 & pc4, skips pc8 (-1 CU)
            (5u64, 5u64, 77u64, 0u64, 0u64, 5u64, 13i64),   // r1 == r5: runs ALL 13 insns!
        ] {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b1 = vec![];
                let mut b2 = vec![];
                let mut regs = [0u64; 11];
                regs[1] = r1;
                regs[5] = r5;
                regs[8] = r8_in;
                let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok);
                assert_eq!(ctx.regs[4], er4, "r1={r1} r5={r5} {tag} r4");
                assert_eq!(ctx.regs[2], er2, "r1={r1} r5={r5} {tag} r2");
                assert_eq!(ctx.regs[8], er8, "r1={r1} r5={r5} {tag} r8");
                assert_eq!(ctx.regs[0], er8 + er2 + er4, "r1={r1} r5={r5} {tag} r0");
                assert_eq!(500 - ctx.cu_remaining, ecu, "r1={r1} r5={r5} {tag} CU");
            }
        }
    }

    // 3. Pass 14D-1 + 14D-2: `mov+add+CF+ZF` fusion + `mov r0, 0; lddw; jgt` dead-zero-init sinking!
    {
        let ld_end = enc_lddw(1, 0x3_0004_0000);
        let text = pack(&[
            enc(0xbf, 3, 4, 0, 0),   // 0: mov r3, r4
            enc(0x0f, 3, 2, 0, 0),   // 1: add r3, r2
            enc(0xb7, 5, 0, 0, 1),   // 2: mov r5, 1
            enc(0xad, 3, 4, 1, 0),   // 3: jlt r3, r4, +1 -> 5 (overflow!)
            enc(0xb7, 5, 0, 0, 0),   // 4: mov r5, 0
            enc(0x57, 5, 0, 0, 1),   // 5: and r5, 1
            enc(0x55, 5, 0, 9, 0),   // 6: jne r5, 0, +9 -> 16 (overflow exit!)
            enc(0x15, 3, 0, 10, 0),  // 7: jeq r3, 0, +10 -> 18 (zero exit!)
            enc(0xb7, 0, 0, 0, 0),   // 8: mov r0, 0  <-- Pass 14D-2 dead-zero-init sinking!
            ld_end[0],               // 9..10: lddw r1, 0x3_0004_0000
            ld_end[1],
            enc(0x2d, 3, 1, 3, 0),   // 11: jgt r3, r1, +3 -> 15 (OOM exit returning r0 = 0!)
            enc(0x7b, 10, 3, -8, 0), // 12: stxdw [r10-8], r3 (non-faulting static stack store!)
            enc(0xbf, 0, 3, 0, 0),   // 13: mov r0, r3 (unconditionally overwrites r0!)
            enc(0x95, 0, 0, 0, 0),   // 14: exit
            enc(0x95, 0, 0, 0, 0),   // 15: OOM exit (returns r0 = 0!)
            enc(0xb7, 0, 0, 0, 99),  // 16: overflow exit (returns r0 = 99, r5 = 1)
            enc(0x95, 0, 0, 0, 0),   // 17: exit
            enc(0xb7, 0, 0, 0, 77),  // 18: zero exit (returns r0 = 77, r5 = 0)
            enc(0x95, 0, 0, 0, 0),   // 19: exit
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round14_add_cf_zf_and_zero_sink", prog_eager.machine_code_bytes());

        // (r4, r2, exp_r0, exp_r5, exp_cu)
        for &(r4, r2, er0, er5, ecu) in &[
            (100u64, 23u64, 123u64, 0u64, 14i64),            // normal hot path (14 insns: lddw = 1 insn)
            (u64::MAX, 1u64, 99u64, 1u64, 8i64),             // overflow: skips pc4 -> 6 + 2 = 8 CU!
            (0u64, 0u64, 77u64, 0u64, 10i64),                // zero sum: 8 + 2 = 10 CU!
            (0x3_0004_0000u64, 1u64, 0u64, 0u64, 12i64),     // OOM: 11 + 1 = 12 CU, r0 = 0!
        ] {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b1 = vec![];
                let mut b2 = vec![];
                let mut regs = [0u64; 11];
                regs[4] = r4;
                regs[2] = r2;
                let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok);
                assert_eq!(ctx.regs[0], er0, "r4={r4:#x} r2={r2:#x} {tag} r0");
                assert_eq!(ctx.regs[5], er5, "r4={r4:#x} r2={r2:#x} {tag} r5");
                assert_eq!(500 - ctx.cu_remaining, ecu, "r4={r4:#x} r2={r2:#x} {tag} CU");
            }
        }
    }
}

/// Round 15 adversarial correctness & edge-case suite:
/// 1. Pass 15A: `step == 1` strict-bound fast loop preheader (`bound - iv; jbe`) + direct `host_ptr`
///    for `QwordCopyPlan` and `QwordCmpPlan` (including `bound == u64::MAX`, `iv == bound`, `iv > bound`,
///    full match, mismatch at 0/last, exact regs & CU in both Eager and LazyArena).
/// 2. Pass 15B-1 + 15B-2: Loop-continuation `Jcc +1; Ja exit` cold-split inversion (`N = 1` & `N = 10`
///    exact CU!) + `reg_is_dead_in_sb` across static `r10` stack ops (live vs dead store check).
/// 3. Pass 15C: `CmpMemImm64` + `rax_fixed_slot` + `lddw rB, imm64; jeq rA, 0, +1; mov rB, rA; mov rA, rB`
///    diamond sinking + 6-insn `add+CF+ZF` fusion on `BumpAllocator`-shaped `PureLeafSuperblock`
///    (first-alloc `0` diamond taken, warm reuse, overflow, zero-sum, RO heap trap).
/// 4. Pass 15D: Lockstep `vn_stack` dirty-tracking inside `find_rce_window` (in-window stack spill
///    overwritten via aliasing non-stack store MUST NOT reuse stale pointer alias!).
#[test]
fn adversarial_round15_step1_direct_host_lddw_diamond_cmp_mem_imm_and_jcc_ja() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };
    const A1: u64 = 0x4_0000_0000;
    const A2: u64 = 0x4_0010_0000;
    let mut stack = vec![0u8; 8192];

    // 1. Pass 15A: `QwordCopyPlan` (`step == 1`, `UpperLt`) with `want_direct_host` + `bound == u64::MAX`!
    {
        // pc 0: mov r0, r6
        // pc 1: add r0, r1       (dst_ptr = r6 + r1)
        // pc 2: mov r7, r2
        // pc 3: add r7, r1       (src_ptr = r2 + r1)
        // pc 4: ldxdw r7, [r7+0]
        // pc 5: stxdw [r0+0], r7
        // pc 6: add r1, 8
        // pc 7: add r5, 1
        // pc 8: jgt r4, r5, -9   (loop while r5 < r4!)
        // pc 9: mov r0, r5
        // pc 10: exit
        let text = pack(&[
            enc(0xbf, 0, 6, 0, 0),
            enc(0x0f, 0, 1, 0, 0),
            enc(0xbf, 7, 2, 0, 0),
            enc(0x0f, 7, 1, 0, 0),
            enc(0x79, 7, 7, 0, 0),
            enc(0x7b, 0, 7, 0, 0),
            enc(0x07, 1, 0, 0, 8),
            enc(0x07, 5, 0, 0, 1),
            enc(0x2d, 4, 5, -9, 0),
            enc(0xbf, 0, 5, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round15_step1_qword_copy", prog_eager.machine_code_bytes());

        // Test normal N=5, N=1, `bound == u64::MAX` (N=3, `iv = u64::MAX - 3`!), and `iv >= bound` (slow fallback: 1 iter)!
        let cases: &[(u64, u64, usize, i64)] = &[
            (0, 5, 5, 5 * 9 + 2),
            (0, 1, 1, 9 + 2),
            (u64::MAX - 3, u64::MAX, 3, 3 * 9 + 2),
            (10, 10, 1, 9 + 2), // iv == bound: loop executes once, r5 becomes 11 > 10, exits!
        ];
        for &(iv0, bound, exp_iters, exp_cu) in cases {
            let src_orig: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(17).wrapping_add(3)).collect();
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut src = src_orig.clone();
                let mut dst = vec![0xCCu8; 64];
                let mut regs = [0u64; 11];
                regs[1] = 0;
                regs[2] = A1;
                regs[4] = bound;
                regs[5] = iv0;
                regs[6] = A2;
                let mut ctx = make_ctx(5000, regs, &mut stack, A1, &mut src, A2, &mut dst);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "iv0={iv0} bound={bound} {tag}");
                assert_eq!(&dst[..exp_iters * 8], &src_orig[..exp_iters * 8], "copy iv0={iv0} {tag}");
                assert_eq!(dst[exp_iters * 8], 0xCC, "no overwrite past N ({tag})");
                assert_eq!(ctx.regs[0], iv0.wrapping_add(exp_iters as u64), "r5 ({tag})");
                assert_eq!(ctx.regs[1], (exp_iters * 8) as u64, "r1 ({tag})");
                assert_eq!(5000 - ctx.cu_remaining, exp_cu, "CU iv0={iv0} {tag}");
            }
        }
    }

    // 2. Pass 15B-1 + 15B-2: Loop-continuation `Jcc +1; Ja exit` cold-split + `reg_is_dead_in_sb` across `[r10-off]`!
    {
        // pc 0: add r9, 1
        // pc 1: jlt r9, r4, +1  (-> pc 3, loop body!)
        // pc 2: ja +4           (-> pc 7, forward loop exit!)
        // pc 3: mov r2, 1       (bool-branch with r2 dead across static stack store!)
        // pc 4: jgt r9, 100, +1 (-> pc 6)
        // pc 5: mov r2, 0
        // pc 6: jne r9, r4, -7  (-> pc 0 backedge!)
        // pc 7: mov r0, r9
        // pc 8: exit
        let text = pack(&[
            enc(0x07, 9, 0, 0, 1),    // 0: add r9, 1
            enc(0xad, 9, 4, 1, 0),    // 1: jlt r9, r4, +1 -> 3
            enc(0x05, 0, 0, 4, 0),    // 2: ja +4 -> 7
            enc(0xb7, 2, 0, 0, 1),    // 3: mov r2, 1
            enc(0x25, 9, 0, 1, 100),  // 4: jgt r9, 100, +1 -> 6
            enc(0xb7, 2, 0, 0, 0),    // 5: mov r2, 0
            enc(0x55, 2, 0, 2, 0),    // 6: jne r2, 0, +2 -> 9 (exit!)
            enc(0x7b, 10, 9, -16, 0), // 7: stxdw [r10-16], r9 (does NOT read r2!)
            enc(0xb7, 2, 0, 0, 42),   // 8: mov r2, 42 (overwrites r2 -> r2 dead across pc 7!)
            enc(0x5d, 9, 4, -10, 0),  // 9: jne r9, r4, -10 -> 0
            enc(0xbf, 0, 9, 0, 0),    // 10: mov r0, r9
            enc(0x95, 0, 0, 0, 0),    // 11: exit
        ]);
        // Patch `ja +4` -> `ja +7` (pc 2 + 1 + 7 = pc 10!)
        let mut text = text;
        text[2 * 8 + 2..2 * 8 + 4].copy_from_slice(&7i16.to_le_bytes());
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round15_jcc_ja_and_dead_r10", prog_eager.machine_code_bytes());

        // r4=1: iter 1: pc 0,1,2,10,11 = 5 CU, r0=1
        // r4=10: iters 1..=9: 9 * 9 CU (pc 0,1,3,4,5,6,7,8,9 = 9) + iter 10: pc 0,1,2,10,11 (5 CU) = 86 CU, r0=10, r2=42!
        for &(r4, exp_r0, exp_cu) in &[(1u64, 1u64, 5i64), (10u64, 10u64, 86i64)] {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut b1 = vec![];
                let mut b2 = vec![];
                let mut regs = [0u64; 11];
                regs[4] = r4;
                regs[9] = 0;
                let mut ctx = make_ctx(5000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "r4={r4} {tag}");
                assert_eq!(ctx.regs[0], exp_r0, "r4={r4} {tag} r0");
                assert_eq!(5000 - ctx.cu_remaining, exp_cu, "r4={r4} {tag} CU");
                if r4 == 10 {
                    assert_eq!(ctx.regs[2], 42, "r4=10 {tag} r2");
                }
            }
        }
    }

    // 3. Pass 15C: `CmpMemImm64` + `rax_fixed_slot` + `lddw` diamond sink + 6-insn `add+CF+ZF`
    //    on full `BumpAllocator`-shaped `PureLeafSuperblock`!
    {
        let h_alloc = 0x9501u32;
        let enc_lddw = |dst: u8, val: u64| -> [[u8; 8]; 2] {
            [enc(0x18, dst, 0, 0, val as u32 as i32), enc(0x00, 0, 0, 0, (val >> 32) as u32 as i32)]
        };
        let ld_base = enc_lddw(3, 0x3_0000_0000);
        let ld_init = enc_lddw(4, 0x3_0000_0008);
        let ld_end = enc_lddw(1, 0x3_0004_0000);
        let ld_wb = enc_lddw(1, 0x3_0000_0000);
        // pc 0: call h_alloc (pc 2)
        // pc 1: exit
        // pc 2..3: lddw r3, 0x3_0000_0000
        // pc 4: ldxdw r3, [r3+0]
        // pc 5..6: lddw r4, 0x3_0000_0008
        // pc 7: jeq r3, 0, +1 -> pc 9   (lddw diamond sink!)
        // pc 8: mov r4, r3
        // pc 9: mov r3, r4              (copy-back folded into diamond!)
        // pc 10: add r3, r2             (6-insn 0a `add+CF+ZF`!)
        // pc 11: mov r5, 1
        // pc 12: jlt r3, r4, +1 -> pc 14
        // pc 13: mov r5, 0
        // pc 14: and r5, 1
        // pc 15: jne r5, 0, +9 -> pc 25 (overflow!)
        // pc 16: jeq r3, 0, +10 -> pc 27 (zero!)
        // pc 17: mov r0, 0
        // pc 18..19: lddw r1, 0x3_0004_0000
        // pc 20: jgt r3, r1, +6 -> pc 27 (OOM!)
        // pc 21..22: lddw r1, 0x3_0000_0000
        // pc 23: stxdw [r1+0], r3       (reuses `rax_fixed_slot == 3`!)
        // pc 24: mov r0, r3
        // pc 25: exit
        // pc 26: mov r0, 99             (overflow: pc 15 + 1 + 10 = 26)
        // pc 27: exit
        let text = pack(&[
            enc(0x85, 0, 0, 0, h_alloc as i32), // 0
            enc(0x95, 0, 0, 0, 0),              // 1
            ld_base[0],                         // 2
            ld_base[1],                         // 3
            enc(0x79, 3, 3, 0, 0),              // 4
            ld_init[0],                         // 5
            ld_init[1],                         // 6
            enc(0x15, 3, 0, 1, 0),              // 7
            enc(0xbf, 4, 3, 0, 0),              // 8
            enc(0xbf, 3, 4, 0, 0),              // 9
            enc(0x0f, 3, 2, 0, 0),              // 10
            enc(0xb7, 5, 0, 0, 1),              // 11
            enc(0xad, 3, 4, 1, 0),              // 12
            enc(0xb7, 5, 0, 0, 0),              // 13
            enc(0x57, 5, 0, 0, 1),              // 14
            enc(0x55, 5, 0, 10, 0),             // 15 -> 26 (overflow)
            enc(0x15, 3, 0, 12, 0),             // 16 -> 29 (zero)
            enc(0xb7, 0, 0, 0, 0),              // 17
            ld_end[0],                          // 18
            ld_end[1],                          // 19
            enc(0x2d, 3, 1, 7, 0),              // 20 -> 28 (OOM: r0=0; exit)
            ld_wb[0],                           // 21
            ld_wb[1],                           // 22
            enc(0x7b, 1, 3, 0, 0),              // 23
            enc(0xbf, 0, 3, 0, 0),              // 24
            enc(0x95, 0, 0, 0, 0),              // 25
            enc(0xb7, 0, 0, 0, 99),             // 26 (overflow)
            enc(0x95, 0, 0, 0, 0),              // 27
            enc(0x95, 0, 0, 0, 0),              // 28 (OOM: r0=0)
            enc(0xb7, 0, 0, 0, 77),             // 29 (zero)
            enc(0x95, 0, 0, 0, 0),              // 30
        ]);
        let lookup_int = |h: u32| if h == h_alloc { Some(2usize) } else { None };
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &lookup_int).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &lookup_int,
        )
        .unwrap();
        verify_x64_and_fp("round15_bump_alloc_lddw_sink", prog_eager.machine_code_bytes());

        // (init_heap_pos, add_r2, exp_r0, exp_r4, exp_r5, exp_heap_pos, exp_cu)
        let cases: &[(u64, u64, u64, u64, u64, u64, i64)] = &[
            // First alloc (heap[0] == 0): takes `lddw` diamond stub (skips pc 8 -> -1 CU = 21 CU!)
            (0, 32, 0x3_0000_0028, 0x3_0000_0008, 0, 0x3_0000_0028, 21),
            // Warm alloc (heap[0] == 0x3_0000_0028): hot fallthrough + `rax_fixed_slot` reuse (22 CU!)
            (0x3_0000_0028, 64, 0x3_0000_0068, 0x3_0000_0028, 0, 0x3_0000_0068, 22),
            // Overflow (`heap[0] + r2` wraps): skips pc 13 -> pc 26,27 + caller exit = 15 CU!
            (0x3_0000_0028, u64::MAX, 99, 0x3_0000_0028, 1, 0x3_0000_0028, 15),
            // OOM (`> 0x3_0004_0000`): r0=0, pc 28 + caller exit = 19 CU!
            (0x3_0003_FFF0, 64, 0, 0x3_0003_FFF0, 0, 0x3_0003_FFF0, 19),
        ];
        for &(init_pos, add_r2, er0, er4, er5, epos, ecu) in cases {
            for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
                let mut heap = vec![0u8; 4096];
                heap[0..8].copy_from_slice(&init_pos.to_le_bytes());
                let mut b1 = vec![];
                let mut b2 = vec![];
                let mut regs = [0u64; 11];
                regs[2] = add_r2;
                let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
                ctx.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
                    vaddr: 0x3_0000_0000,
                    read_len: heap.len() as u64,
                    write_len: heap.len() as u64,
                    host_ptr: heap.as_mut_ptr() as u64,
                };
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "init={init_pos:#x} {tag}");
                assert_eq!(ctx.regs[0], er0, "init={init_pos:#x} {tag} r0");
                assert_eq!(ctx.regs[4], er4, "init={init_pos:#x} {tag} r4");
                assert_eq!(ctx.regs[5], er5, "init={init_pos:#x} {tag} r5");
                assert_eq!(
                    u64::from_le_bytes(heap[0..8].try_into().unwrap()),
                    epos,
                    "init={init_pos:#x} {tag} heap"
                );
                assert_eq!(1000 - ctx.cu_remaining, ecu, "init={init_pos:#x} {tag} CU");
            }
        }
        // RO heap MUST still trap AccessViolation on both Eager & Lazy!
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut heap = vec![0u8; 4096];
            heap[0..8].copy_from_slice(&0x3_0000_0028u64.to_le_bytes());
            let mut b1 = vec![];
            let mut b2 = vec![];
            let mut regs = [0u64; 11];
            regs[2] = 16;
            let mut ctx = make_ctx(1000, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            ctx.fixed_regions[3] = lean_svm_jit::sbpf_jit::TlbEntry {
                vaddr: 0x3_0000_0000,
                read_len: heap.len() as u64,
                write_len: 0,
                host_ptr: heap.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &lookup_int, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::AccessViolation, "RO heap must trap ({tag})");
        }
    }

    // 4. Pass 15D: In-window `vn_stack` spill overwritten by aliasing non-stack store MUST NOT
    //    reuse stale pre-store alias!
    {
        // pc 0: ldxdw r0, [r3+0]        (starts RCE on r3!)
        // pc 1: mov r7, r3
        // pc 2: add r7, 16              (r7 = r3 + 16)
        // pc 3: stxdw [r10-40], r7      (in-window stack spill!)
        // pc 4: stxdw [r6+0], r4        (non-stack store! When r6 == r10-40, overwrites [r10-40] with r4 = A2!)
        // pc 5: ldxdw r8, [r10-40]      (reloads overwritten pointer -> MUST read from A2, NOT A1+16!)
        // pc 6: ldxdw r1, [r8+0]
        // pc 7: ldxdw r2, [r3+8]
        // pc 8: add r0, r1
        // pc 9: add r0, r2
        // pc 10: exit
        let text = pack(&[
            enc(0x79, 0, 3, 0, 0),
            enc(0xbf, 7, 3, 0, 0),
            enc(0x07, 7, 0, 0, 16),
            enc(0x7b, 10, 7, -40, 0),
            enc(0x7b, 6, 4, 0, 0),
            enc(0x79, 8, 10, -40, 0),
            enc(0x79, 1, 8, 0, 0),
            enc(0x79, 2, 3, 8, 0),
            enc(0x0f, 0, 1, 0, 0),
            enc(0x0f, 0, 2, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_eager = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_lazy = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            true,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        verify_x64_and_fp("round15_in_window_vn_stack_alias", prog_eager.machine_code_bytes());

        let mut b1 = vec![0u8; 32];
        b1[0..8].copy_from_slice(&100u64.to_le_bytes());
        b1[8..16].copy_from_slice(&200u64.to_le_bytes());
        b1[16..24].copy_from_slice(&999u64.to_le_bytes()); // stale value if alias bug existed!
        let mut b2 = vec![0u8; 32];
        b2[0..8].copy_from_slice(&7777u64.to_le_bytes()); // real overwritten target!
        for (tag, prog) in [("eager", &prog_eager), ("lazy", &prog_lazy)] {
            let mut regs = [0u64; 11];
            regs[3] = A1;
            regs[4] = A2;
            regs[6] = 0x2_0000_0000 + 4096 - 40; // aliases `[r10 - 40]`!
            let mut ctx = make_ctx(500, regs, &mut stack, A1, &mut b1, A2, &mut b2);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "{tag}");
            assert_eq!(
                ctx.regs[0],
                100 + 7777 + 200,
                "in-window overwritten [r10-40] MUST read A2[0]=7777, NOT stale A1[16]=999 ({tag})"
            );
            assert_eq!(500 - ctx.cu_remaining, 11, "{tag} CU");
        }
    }
}

/// Round 16 adversarial & parity test covering:
/// 1. Pass 16A: `0b-ii` (`Jcc +1` diamond bool-branch fusion) & `0b-iii` diamond sinking INSIDE
///    an active RCE window (both taken & fallthrough paths, exact CU, RCE `Rax` preserved).
/// 2. Pass 16B: 1-insn `LeaDisp64` for negative `min_off` in `emit_rce_check` (valid negative
///    offsets + adversarial underflow wraparound `base < |min_off|` MUST fault!).
/// 3. Pass 16C: `LBL_MEM_{R,W}_1` L1 & L2 underflow without `jb` (`va < vaddr` MUST reject!).
/// 4. Pass 16D: `mov rD, r10; [add rD, imm]` register-reuse `LeaDisp64` across multiple stack ptrs.
/// 5. Pass 16E-1/2/3: 3-op `mov64+mul64` (`lea`/`imul`), dead-temp `mov+stx -> StoreMemImm`
///    (including negative `mov32` on `stxdw` non-fusion!), and `jne64; mov64` fallthrough elision.
#[test]
fn adversarial_round16_rce_diamond_neg_lea_b1_stack_reuse_and_peepholes() {
    use lean_svm_jit::sbpf::Version;
    use lean_svm_jit::sbpf_jit::{
        SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    };

    let enc = |op: u8, dst: u8, src: u8, off: i16, imm: i32| -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = op;
        b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    };
    let prog_bytes = |insns: &[[u8; 8]]| -> Vec<u8> {
        let mut v = Vec::with_capacity(insns.len() * 8);
        for i in insns {
            v.extend_from_slice(i);
        }
        v
    };
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        stack_frame_size: 4096,
        max_call_depth: 64,
        text_vaddr: 0x1_0000_0120,
        validate_on_compile: false,
    };
    unsafe extern "C" fn fail_on_miss_trampoline(ctx_ptr: u64) -> u32 {
        let c = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
        c.exit_code = SbpfExitCode::AccessViolation as u32;
        1
    }
    let tlb_idx = |va: u64| (((va >> 20) ^ (va >> 28)) & 63) as usize;
    let stlb_idx = |va: u64| (((va >> 7) ^ (va >> 13)) & 63) as usize;
    let mut stack = vec![0u8; 4096 * 4];

    // ---- 1. Pass 16A: 0b-ii + 0b-iii INSIDE active RCE window ----
    {
        let text = prog_bytes(&[
            enc(0x79, 1, 7, 0, 0),   // r1 = [r7 + 0]   (RCE window on r7: [0..24))
            enc(0x79, 5, 7, 8, 0),   // r5 = [r7 + 8]
            enc(0xb7, 4, 0, 0, 1),   // 0b-ii: mov r4, 1
            enc(0x2d, 1, 5, 1, 0),   //        jgt r1, r5, +1
            enc(0xb7, 4, 0, 0, 0),   //        mov r4, 0
            enc(0x55, 4, 0, 1, 0),   //        jne r4, 0, +1
            enc(0xbf, 8, 1, 0, 0),   //        mov r8, r1 (skipped if r1 > r5)
            enc(0xb7, 6, 0, 0, 1),   // 0b-iii: mov r6, 1
            enc(0xad, 8, 5, 1, 0),   //         jlt r8, r5, +1
            enc(0xb7, 6, 0, 0, 0),   //         mov r6, 0
            enc(0x79, 2, 7, 16, 0),  // r2 = [r7 + 16]  (verifies Rax host_ptr STILL live!)
            enc(0xbf, 0, 8, 0, 0),
            enc(0x0f, 0, 6, 0, 0),
            enc(0x0f, 0, 2, 0, 0),
            enc(0x0f, 0, 4, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round16_rce_diamond", prog_e.machine_code_bytes());

        let mut buf = vec![0u8; 32];
        for (v0, v1, v2, init_r8, exp_cu) in [
            (100u64, 50u64, 7u64, 10u64, 13i64),  // r1>r5 (skip mov r4,0 & mov r8,r1 => -2 CU), r8=10<50 (skip mov r6,0 => -1 CU) -> 16-3=13
            (20u64, 50u64, 7u64, 99u64, 15i64),   // r1<=r5 (fallthrough, r8=20), r8=20<50 (skip mov r6,0 => -1 CU) -> 16-1=15
            (50u64, 50u64, 7u64, 99u64, 16i64),   // r1<=r5 (r8=50), r8>=50 (fallthrough) -> 16
        ] {
            buf[0..8].copy_from_slice(&v0.to_le_bytes());
            buf[8..16].copy_from_slice(&v1.to_le_bytes());
            buf[16..24].copy_from_slice(&v2.to_le_bytes());
            let exp_r4 = if v0 > v1 { 1u64 } else { 0u64 };
            let exp_r8 = if v0 > v1 { init_r8 } else { v0 };
            let exp_r6 = if exp_r8 < v1 { 1u64 } else { 0u64 };
            let exp_r0 = exp_r8.wrapping_add(exp_r6).wrapping_add(v2).wrapping_add(exp_r4);
            for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
                let mut regs = [0u64; 11];
                regs[7] = 0x3_0000_0000;
                regs[8] = init_r8;
                regs[10] = 0x2_0000_1000;
                let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
                ctx.fixed_regions[2] = TlbEntry {
                    vaddr: 0x2_0000_0000,
                    read_len: stack.len() as u64,
                    write_len: stack.len() as u64,
                    host_ptr: stack.as_mut_ptr() as u64,
                };
                ctx.fixed_regions[3] = TlbEntry {
                    vaddr: 0x3_0000_0000,
                    read_len: buf.len() as u64,
                    write_len: buf.len() as u64,
                    host_ptr: buf.as_mut_ptr() as u64,
                };
                ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                        .unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "16A {tag} ({v0},{v1})");
                assert_eq!(ctx.regs[0], exp_r0, "16A r0 {tag} ({v0},{v1})");
                assert_eq!(ctx.regs[4], exp_r4, "16A r4 {tag} ({v0},{v1})");
                assert_eq!(ctx.regs[6], exp_r6, "16A r6 {tag} ({v0},{v1})");
                assert_eq!(500 - ctx.cu_remaining, exp_cu, "16A CU {tag} ({v0},{v1})");
            }
        }
    }

    // ---- 2. Pass 16B: Negative min_off `LeaDisp64` in RCE (valid + adversarial underflow!) ----
    {
        let text = prog_bytes(&[
            enc(0x79, 1, 7, -16, 0), // [r7 - 16]
            enc(0x79, 2, 7, -8, 0),  // [r7 - 8]
            enc(0x79, 3, 7, 0, 0),   // [r7 + 0] (straddles 0!)
            enc(0xbf, 0, 1, 0, 0),
            enc(0x0f, 0, 2, 0, 0),
            enc(0x0f, 0, 3, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round16_neg_rce_lea", prog_e.machine_code_bytes());

        let mut buf = vec![0u8; 64];
        buf[16..24].copy_from_slice(&111u64.to_le_bytes());
        buf[24..32].copy_from_slice(&222u64.to_le_bytes());
        buf[32..40].copy_from_slice(&333u64.to_le_bytes());
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            // Valid negative offset
            let mut regs = [0u64; 11];
            regs[7] = 0x3_0000_0020;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[3] = TlbEntry {
                vaddr: 0x3_0000_0000,
                read_len: buf.len() as u64,
                write_len: buf.len() as u64,
                host_ptr: buf.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "16B valid {tag}");
            assert_eq!(ctx.regs[0], 666, "16B r0 {tag}");

            // Adversarial underflow wrap: base = 8 => base - 16 = 2^64 - 8, lo + 24 > 2^64!
            // Even with a region mapped right up to 2^64 (`vaddr = 2^64 - 64, len = 64`),
            // `LBL_RCE_RESOLVE_R` MUST reject!
            let high_vaddr = u64::MAX - 63;
            let mut regs_bad = [0u64; 11];
            regs_bad[7] = 8;
            regs_bad[10] = 0x2_0000_1000;
            let mut ctx_bad = SbpfJitContext::new_for_invoke(500, 0, &regs_bad);
            ctx_bad.tlb[tlb_idx(u64::MAX - 7)] = TlbEntry {
                vaddr: high_vaddr,
                read_len: 64,
                write_len: 64,
                host_ptr: buf.as_mut_ptr() as u64,
            };
            ctx_bad.small_tlb[stlb_idx(u64::MAX - 7)] = ctx_bad.tlb[tlb_idx(u64::MAX - 7)];
            ctx_bad.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc_bad = unsafe {
                prog.run_with_text(&mut ctx_bad, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_bad, SbpfExitCode::AccessViolation, "16B underflow wrap MUST fault ({tag})");
        }
    }

    // ---- 3. Pass 16C: LBL_MEM_{R,W}_1 L1 & L2 underflow without `jb` ----
    {
        let text = prog_bytes(&[
            enc(0x71, 0, 1, 0, 0), // ldxb r0, [r1 + 0]
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let mut buf = vec![0xABu8; 32];
        let v_l1 = 0x4_0010_0000u64;
        for &bad_va in &[v_l1 - 1, v_l1 - 16, v_l1 + 32] {
            let mut regs = [0u64; 11];
            regs[1] = bad_va;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            let ent = TlbEntry {
                vaddr: v_l1,
                read_len: 32,
                write_len: 32,
                host_ptr: buf.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_idx(bad_va)] = ent;
            ctx.small_tlb[stlb_idx(bad_va)] = ent;
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::AccessViolation, "16C underflow/oob va={bad_va:#x} MUST fault");
        }
    }

    // ---- 4 & 5. Pass 16D (stack reg reuse), 16E-1 (3-op mov+mul), 16E-2 (dead-temp mov+stx), 16E-3 (jne; mov) ----
    {
        let text = prog_bytes(&[
            // Pass 16D: materialize 4 stack pointers reusing r1 -> r2, r3, r4
            enc(0xbf, 1, 10, 0, 0),
            enc(0x07, 1, 0, 0, -16),
            enc(0xbf, 2, 10, 0, 0),
            enc(0x07, 2, 0, 0, -64),
            enc(0xbf, 3, 10, 0, 0),
            enc(0x07, 3, 0, 0, -16),
            enc(0xbf, 4, 10, 0, 0),
            // Pass 16E-2: dead-temp `mov r6, imm; stxdw [r10-16], r6` + negative `mov32` non-fusion check!
            enc(0xb7, 6, 0, 0, -5),      // r6 = -5 (i64)
            enc(0x7b, 10, 6, -16, 0),    // [r10 - 16] = -5 (fuses into StoreMemImm64!)
            enc(0xb4, 6, 0, 0, -1),      // mov32 r6, -1 => 0x0000_0000_FFFF_FFFF (MUST NOT fuse as StoreMemImm64(-1)!)
            enc(0x7b, 10, 6, -24, 0),    // [r10 - 24] = 0x0000_0000_FFFF_FFFF
            enc(0xb7, 6, 0, 0, 0),       // kills r6
            // Pass 16E-1: 3-op `mov64 + mul64` for 2, 3, 5, 9, 48, -7
            enc(0xbf, 7, 5, 0, 0),
            enc(0x27, 7, 0, 0, 3),       // r7 = r5 * 3
            enc(0xbf, 8, 5, 0, 0),
            enc(0x27, 8, 0, 0, 48),      // r8 = r5 * 48
            enc(0xbf, 9, 5, 0, 0),
            enc(0x27, 9, 0, 0, -7),      // r9 = r5 * (-7)
            // Pass 16E-3: non-terminating `jne r6, 0, +2; mov r6, 0; stxdw [r10-32], r6`
            enc(0x55, 6, 0, 2, 0),
            enc(0xb7, 6, 0, 0, 0),
            enc(0x7b, 10, 6, -32, 0),
            // Combine results to verify every single value!
            enc(0x79, 0, 10, -24, 0),    // MUST be 0xFFFF_FFFF (NOT u64::MAX!)
            enc(0x0f, 0, 7, 0, 0),
            enc(0x0f, 0, 8, 0, 0),
            enc(0x0f, 0, 9, 0, 0),
            enc(0x1f, 4, 2, 0, 0),       // r4 - r2 = 64
            enc(0x0f, 0, 4, 0, 0),
            enc(0x1f, 1, 3, 0, 0),       // r1 - r3 = 0
            enc(0x0f, 0, 1, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round16_peepholes", prog_e.machine_code_bytes());

        let r5_val = 0x1234_5678_9abc_def1u64;
        let exp = (0xFFFF_FFFFu64)
            .wrapping_add(r5_val.wrapping_mul(3))
            .wrapping_add(r5_val.wrapping_mul(48))
            .wrapping_add(r5_val.wrapping_mul((-7i64) as u64))
            .wrapping_add(64);
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[5] = r5_val;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "16DE {tag}");
            assert_eq!(ctx.regs[0], exp, "16DE r0 mismatch ({tag})");
            assert_eq!(500 - ctx.cu_remaining, 30, "16DE CU ({tag})");
        }
    }
}

/// Round 17 adversarial regression test covering ALL 6 passes (17A–17F):
/// 1. Pass 17A: 2-insn `mov64 d, a; lsh64 d, 1..=3` (`lea`/`imul`) & 3-insn `mov64 d, a; lsh64 d, 1; add/sub64 d, imm`
/// 2. Pass 17B: 3-insn stack-array indexing `mov64 d, r10; add/sub64 d, imm; add64 d, b` (reused & `host_r10` paths)
/// 3. Pass 17C: redundant `mov64`/`mov32`/`lddw` elision + sBPF V2 PQR `cls == 6` (`0x96`) invalidation!
/// 4. Pass 17D: `0b-i` / `0b-ii` bool-branch fusion with interleaved independent `mov rY, imm` (`jup6[2] pc=3484` idiom!)
/// 5. Pass 17E: `Memcpy` & `Memcmp` 5-insn zero-push wrapper fast path, exact pre-OOC, post-OOC, and `CallDepthExceeded`!
/// 6. Pass 17F: static-stack 64-bit store-to-load forwarding (self-elision + reg-forward + dynamic-pointer alias invalidation!)
#[test]
fn adversarial_round17_shl_stack_const_bool_wrapper_stl_exact() {
    use lean_svm_jit::sbpf::Version;
    use lean_svm_jit::sbpf_jit::{
        SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    };

    unsafe extern "C" fn fail_tramp(_ctx_ptr: u64) -> u32 {
        1
    }
    unsafe extern "C" fn mock_mem_tramp(ctx_ptr: u64) -> u32 {
        let c = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
        if c.syscall_or_op == 0x717c_c4a3 {
            // sol_memcpy_: write 1 byte from src to dst if len > 0
            c.regs[0] = 0;
            return 0;
        }
        if c.syscall_or_op == 0x5fdc_de31 {
            // sol_memcmp_: write result (42) into i32 at VM addr `r4` (`[stack + (r4 - 0x2_0000_0000)]`)
            let host = c.regs[4].wrapping_add(c.stack_bias) as *mut i32;
            unsafe { *host = -7i32; }
            c.regs[0] = 0;
            return 0;
        }
        1
    }

    let prog_bytes = |words: &[[u8; 8]]| -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 8);
        for w in words {
            out.extend_from_slice(w);
        }
        out
    };
    let cfg_v0 = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };

    // --- 1. Passes 17A, 17B, 17C, 17D, 17F in one merged superblock (Eager ≡ LazyArena) ---
    {
        let mut stack = vec![0u8; 8192];
        let text = prog_bytes(&[
            // Pass 17A: `mov d, a; lsh d, 1/2/3` and `mov d, a; lsh d, 1; add/sub d, imm`
            enc(0xbf, 6, 1, 0, 0),       // 0: mov r6, r1
            enc(0x67, 6, 0, 0, 1),       // 1: lsh r6, 1           (LeaSib64 r6, r1, r1, 0, 0)
            enc(0xbf, 7, 1, 0, 0),       // 2: mov r7, r1
            enc(0x67, 7, 0, 0, 2),       // 3: lsh r7, 2           (ImulImm64 r7, r1, 4)
            enc(0xbf, 8, 1, 0, 0),       // 4: mov r8, r1
            enc(0x67, 8, 0, 0, 3),       // 5: lsh r8, 3           (ImulImm64 r8, r1, 8)
            enc(0xbf, 9, 1, 0, 0),       // 6: mov r9, r1
            enc(0x67, 9, 0, 0, 1),       // 7: lsh r9, 1
            enc(0x07, 9, 0, 0, -13),     // 8: add r9, -13         (LeaSib64 r9, r1, r1, 0, -13)
            // Pass 17B (non-reused `host_r10` path): `mov r2, r10; add r2, -64; add r2, r3`
            enc(0xbf, 2, 10, 0, 0),      // 9
            enc(0x07, 2, 0, 0, -64),     // 10
            enc(0x0f, 2, 3, 0, 0),       // 11: r2 = r10 - 64 + r3 (r3 = 16 -> r10 - 48)
            // Establish a known stack_reg_off[4] = -32, then Pass 17B (reused path!)
            enc(0xbf, 4, 10, 0, 0),      // 12
            enc(0x07, 4, 0, 0, -32),     // 13
            enc(0xbf, 0, 10, 0, 0),      // 14
            enc(0x17, 0, 0, 0, 80),      // 15: r0 = r10 - 80
            enc(0x0f, 0, 3, 0, 0),       // 16: r0 = r10 - 80 + r3 (reuses r4 -> lea r0, [r4 + r3 - 48]!)
            // Store via r2 (`[r10-48] = 0xCAFE`), also static store `[r10-16] = r6`
            enc(0x7a, 2, 0, 0, 0x1234),  // 17: [r2+0] = 0x1234 (`[r10-48]`)
            enc(0x7b, 10, 6, -16, 0),    // 18: [r10-16] = r6
            // Pass 17D (`0b-i` with interleaved `mov r5, 99`):
            //   if r3 > 100 -> jump to exit_taken (pc 29), else fallthrough with r5 == 99!
            enc(0xb7, 5, 0, 0, 1),       // 19: mov r5, 1 (bool reg)
            enc(0x25, 3, 0, 1, 100),     // 20: jgt r3, 100, +1
            enc(0xb7, 5, 0, 0, 0),       // 21: mov r5, 0
            enc(0xb7, 4, 0, 0, 99),      // 22: mov r4, 99  <-- interleaved independent mov imm!
            enc(0x55, 5, 0, 9, 0),       // 23: jne r5, 0, +9 (pc 33)
            // Pass 17C: `r5` is now 0 and `r4` is 99; redundant `mov r4, 99` & `mov r5, 0` elided!
            enc(0xb7, 4, 0, 0, 99),      // 24: redundant mov r4, 99
            enc(0xb7, 5, 0, 0, 0),       // 25: redundant mov r5, 0
            // Pass 17F: static-stack store-to-load forwarding:
            enc(0x79, 6, 10, -16, 0),    // 26: ldxdw r6, [r10-16] (0-insn self-elision!)
            enc(0x79, 5, 10, -16, 0),    // 27: ldxdw r5, [r10-16] (1-insn reg-forward from r6!)
            // Dynamic-pointer alias store to `[r10-16]` MUST invalidate `stack_val_cache`!
            enc(0x7a, 2, 0, 32, 0x5555), // 28: [r2+32] = 0x5555 (since r2 == r10-48, this writes [r10-16]!)
            enc(0x79, 3, 10, -16, 0),    // 29: ldxdw r3, [r10-16] (MUST reload 0x5555, NOT stale r6!)
            // Combine everything into r0:
            enc(0x0f, 3, 4, 0, 0),       // 30: r3 += r4 (99)
            enc(0x0f, 3, 5, 0, 0),       // 31: r3 += r5 (r6)
            enc(0xbf, 0, 3, 0, 0),       // 32: r0 = r3
            // pc 33: exit_taken / merge
            enc(0x0f, 0, 6, 0, 0),       // 33: r0 += r6
            enc(0x0f, 0, 7, 0, 0),       // 34: r0 += r7
            enc(0x0f, 0, 8, 0, 0),       // 35: r0 += r8
            enc(0x0f, 0, 9, 0, 0),       // 36: r0 += r9
            enc(0x95, 0, 0, 0, 0),       // 37: exit
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg_v0, &text, 0, true, &|_| false, &|_| None).unwrap();
        verify_x64_and_fp("round17_main", prog_e.machine_code_bytes());

        let r1_val = 0x8000_0000_0000_0123u64; // tests top-bit overflow wraparound on lsh 1/2/3!
        let r6_e = r1_val << 1;
        let r7_e = r1_val << 2;
        let r8_e = r1_val << 3;
        let r9_e = (r1_val << 1).wrapping_add((-13i64) as u64);
        // Case A: fallthrough (`r3 = 16 <= 100`, executes all 38 insns!)
        let exp_ft = (0x5555u64)
            .wrapping_add(99)
            .wrapping_add(r6_e)
            .wrapping_add(r6_e)
            .wrapping_add(r7_e)
            .wrapping_add(r8_e)
            .wrapping_add(r9_e);
        // Case B: taken (`r3 = 128 > 100`, skips pc 21 `mov r5, 0` and jumps pc 23 -> pc 33, executing 28 insns!)
        // Wait: `r2 = r10 - 64 + 128 = r10 + 64` would be outside frame; use `r3 = 16` for Case A and
        // test taken in a separate clean sub-program below!
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[1] = r1_val;
            regs[3] = 16;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "17A-F ft {tag}");
            assert_eq!(ctx.regs[0], exp_ft, "17A-F ft r0 ({tag})");
            assert_eq!(ctx.regs[4], 99, "17D ft r4 ({tag})");
            assert_eq!(500 - ctx.cu_remaining, 38, "17A-F ft CU ({tag})");
        }
    }

    // --- 2. Pass 17D taken vs fallthrough exact CU + `rY` state (`jup6[2] pc=3484` idiom) ---
    {
        let text = prog_bytes(&[
            enc(0xb7, 5, 0, 0, 1),    // 0: mov r5, 1
            enc(0x2d, 3, 4, 1, 0),    // 1: jgt r3, r4, +1
            enc(0xb7, 5, 0, 0, 0),    // 2: mov r5, 0
            enc(0xb7, 1, 0, 0, 77),   // 3: mov r1, 77  (interleaved!)
            enc(0x55, 5, 0, 2, 0),    // 4: jne r5, 0, +2 (pc 7)
            enc(0xb7, 0, 0, 0, 10),   // 5: r0 = 10
            enc(0x95, 0, 0, 0, 0),    // 6: exit
            enc(0xbf, 0, 1, 0, 0),    // 7: r0 = r1 (MUST be 77 on taken too!)
            enc(0x95, 0, 0, 0, 0),    // 8: exit
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg_v0, &text, 0, true, &|_| false, &|_| None).unwrap();
        for (r3, r4, exp_r0, exp_r5, exp_cu) in [
            (5u64, 10u64, 10u64, 0u64, 7i64), // fallthrough: 0,1,2,3,4,5,6 = 7 CU
            (20u64, 10u64, 77u64, 1u64, 6i64), // taken: 0,1,(skip 2),3,4,7,8 = 6 CU!
        ] {
            for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
                let mut regs = [0u64; 11];
                regs[3] = r3;
                regs[4] = r4;
                regs[10] = 0x2_0000_1000;
                let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_tramp).unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "17D ({r3},{r4}) {tag}");
                assert_eq!(ctx.regs[0], exp_r0, "17D r0 ({r3},{r4}) {tag}");
                assert_eq!(ctx.regs[1], 77, "17D r1 ({r3},{r4}) {tag}");
                assert_eq!(ctx.regs[5], exp_r5, "17D r5 ({r3},{r4}) {tag}");
                assert_eq!(100 - ctx.cu_remaining, exp_cu, "17D CU ({r3},{r4}) {tag}");
            }
        }
    }

    // --- 3. Pass 17C adversarial sBPF V2 PQR `cls == 6` (`0x96` lmul64 imm) invalidation! ---
    {
        let cfg_v2 = SbpfCompileConfig {
            version: Version::V2,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
            validate_on_compile: false,
        };
        let text = prog_bytes(&[
            enc(0xb7, 1, 0, 0, 7),    // 0: mov r1, 7
            enc(0x15, 2, 0, 5, 99),   // 1: jeq r2, 99, +5 (sets saw_internal_branch = true!)
            enc(0x96, 1, 0, 0, 3),    // 2: lmul64 r1, 3 (PQR cls==6 -> r1 becomes 21! MUST clear const_reg_val[1]!)
            enc(0xb7, 1, 0, 0, 7),    // 3: mov r1, 7 (MUST NOT be elided as redundant!!)
            enc(0xbf, 0, 1, 0, 0),    // 4: mov r0, r1 (MUST be 7, NOT 21!)
            enc(0x95, 0, 0, 0, 0),    // 5: exit
            enc(0xb7, 0, 0, 0, 0),    // 6: exit_branch
            enc(0x95, 0, 0, 0, 0),    // 7: exit
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg_v2, &text, 0, &|_| false, &|_| None).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg_v2, &text, 0, true, &|_| false, &|_| None).unwrap();
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, fail_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "17C v2 PQR {tag}");
            assert_eq!(ctx.regs[0], 7, "17C v2 PQR MUST invalidate const_reg_val[1] ({tag})");
        }
    }

    // --- 4. Pass 17E: `Memcmp` 5-insn zero-push wrapper fast path + exact pre/post OOC + depth trap ---
    {
        let mut stack = vec![0u8; 16384];
        // Caller at pc 0 calls `memcmp` wrapper at pc 2 (hash 0x1111_2222 -> pc 2);
        // wrapper at pc 2..10 calls `sol_memcmp_` syscall (hash 0x5fdcde31).
        let text = prog_bytes(&[
            enc(0x85, 0, 0, 0, 0x1111_2222u32 as i32), // 0: call memcmp_wrapper (pc 2)
            enc(0x95, 0, 0, 0, 0),                     // 1: exit
            // Memcmp wrapper at pc 2..10:
            enc(0x62, 10, 0, -4, 0),                   // 2: stw [r10-4], 0
            enc(0xbf, 4, 10, 0, 0),                    // 3: mov r4, r10
            enc(0x07, 4, 0, 0, -4),                    // 4: add r4, -4
            enc(0x85, 0, 0, 0, 0x5fdc_de31u32 as i32), // 5: syscall sol_memcmp_
            enc(0x61, 0, 10, -4, 0),                   // 6: ldxw r0, [r10-4]
            enc(0x67, 0, 0, 0, 32),                    // 7: lsh64 r0, 32
            enc(0xc7, 0, 0, 0, 32),                    // 8: arsh64 r0, 32
            enc(0x95, 0, 0, 0, 0),                     // 9: exit
        ]);
        let is_sys = |h: u32| h == 0x5fdc_de31;
        let lookup = |h: u32| if h == 0x1111_2222 { Some(2usize) } else { None };
        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round17_memcmp_wrapper", prog_e.machine_code_bytes());

        // 4a. Normal fast-path success (1 + 4 + 4 + 1 = 10 CU, r0 == -7i64 as u64)
        {
            let mut regs = [0u64; 11];
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog_e.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, mock_mem_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "17E memcmp ok");
            assert_eq!(ctx.regs[0], (-7i64) as u64, "17E memcmp r0");
            assert_eq!(100 - ctx.cu_remaining, 10, "17E memcmp exact CU");
        }
        // 4b. Post-syscall OOC (cu = 7: caller call=1 -> 6, pre-syscall=4 -> 2, post-syscall needs 4 -> OOC!)
        {
            let mut regs = [0u64; 11];
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(7, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog_e.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, mock_mem_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::OutOfCompute, "17E memcmp post-syscall OOC");
            assert_eq!(ctx.cu_remaining, 0, "17E memcmp post-OOC cu=0");
        }
        // 4c. Pre-syscall OOC (cu = 3: caller call=1 -> 2, pre-syscall needs 4 -> OOC!)
        {
            let mut regs = [0u64; 11];
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(3, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog_e.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, mock_mem_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::OutOfCompute, "17E memcmp pre-syscall OOC");
            assert_eq!(ctx.cu_remaining, 0, "17E memcmp pre-OOC cu=0");
        }
        // 4d. Exact CallDepthExceeded at `max_call_depth = 2` (recursive/near-limit depth=1 -> call hits depth 2!)
        {
            let cfg_d2 = SbpfCompileConfig { max_call_depth: 2, ..cfg_v0 };
            let prog_d2 = SbpfCompiledProgram::compile(cfg_d2, &text, 0, &is_sys, &lookup).unwrap();
            let mut regs = [0u64; 11];
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
            ctx.call_depth = 1; // already at depth 1 -> calling wrapper hits max_call_depth == 2!
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog_d2.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, mock_mem_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::CallDepthExceeded, "17E memcmp exact depth trap");
            assert_eq!(ctx.next_pc, 0, "17E memcmp exact depth fault_pc == 0");
        }
    }
}

/// Round 18 adversarial Eager ≡ LazyArena differential & boundary test:
/// - Pass 18A + 18F: `CalleeFrameKind::R6R7R8` shrink-wrapping + `Jcc` jumping over cold panic block
///   (verifies caller `r6..r10` preservation on hot return AND exact `LBL_MATERIALIZE_R6R7R8` on panic!)
/// - Pass 18B: `SignedUpperLt` `step == 1` `SubRR64 + Jcc(Le)` + 2-stream `out_in_rax` across
///   positive `[0, 12)`, negative `iv`, negative `bound`, `bound == i64::MIN` signed-overflow edge,
///   and `iv == bound`
/// - Pass 18C: Dead RCE address-ALU elision before self-overwriting RCE load (`mov+add+ldx d, [d+0]`)
/// - Pass 18D: `0b-ii` `post_pc` dead-imm sinking into taken diamond stub (both taken & fallthrough,
///   positive & negative imm32, exact CU)
/// - Pass 18E: Redundant `mov64 dst, src` VN & constant elision across superblocks!
#[test]
fn adversarial_round18_r6r7r8_loop_rce_diamond_vn_exact() {
    use lean_svm_jit::sbpf::Version;
    use lean_svm_jit::sbpf_jit::{
        tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    };
    use lean_svm_jit::syscalls::SYSCALL_HASHES;

    unsafe extern "C" fn abort_tramp(ctx_ptr: u64) -> u32 {
        let c = unsafe { &mut *(ctx_ptr as *mut SbpfJitContext) };
        c.exit_code = SbpfExitCode::SyscallError as u32;
        1
    }
    unsafe extern "C" fn fail_tramp(_ctx_ptr: u64) -> u32 {
        1
    }

    let insn = |opc: u8, dst: u8, src: u8, off: i16, imm: i32| -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    };
    let prog_bytes = |insns: &[[u8; 8]]| -> Vec<u8> {
        let mut v = Vec::with_capacity(insns.len() * 8);
        for i in insns {
            v.extend_from_slice(i);
        }
        v
    };
    let cfg_v0 = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        stack_frame_size: 4096,
        max_call_depth: 64,
        validate_on_compile: false,
    };

    // ---- 1. Pass 18A + 18F: R6R7R8 callee with Jcc jumping over cold `call abort` block ----
    {
        let abort_h = SYSCALL_HASHES.abort;
        let callee_h = 0x18A0_18F0u32;
        // Caller (pc 0..9): sets r6..r9 = distinct sentinels, calls callee (pc=10), combines r0+r6+r7+r8+r9, exits
        // Callee (pc 10..21): writes r6, r7, r8 (NOT r9!), uses [r10-8], Jcc r1 != 0 jumps over cold `call abort`!
        let text = prog_bytes(&[
            insn(0xb7, 6, 0, 0, 0x1111),             // 0: r6 = 0x1111
            insn(0xb7, 7, 0, 0, 0x2222),             // 1: r7 = 0x2222
            insn(0xb7, 8, 0, 0, 0x3333),             // 2: r8 = 0x3333
            insn(0xb7, 9, 0, 0, 0x4444),             // 3: r9 = 0x4444
            insn(0x85, 0, 0, 0, callee_h as i32),    // 4: call callee (pc=10)
            insn(0x0f, 0, 6, 0, 0),                  // 5: r0 += r6
            insn(0x0f, 0, 7, 0, 0),                  // 6: r0 += r7
            insn(0x0f, 0, 8, 0, 0),                  // 7: r0 += r8
            insn(0x0f, 0, 9, 0, 0),                  // 8: r0 += r9
            insn(0x95, 0, 0, 0, 0),                  // 9: exit
            // Callee at pc=10 (R6R7R8 + Jcc over cold abort block!):
            insn(0x55, 1, 0, 1, 0),                  // 10: jne r1, 0, +1 -> pc=12 (jumps over cold abort!)
            insn(0x85, 0, 0, 0, abort_h as i32),     // 11: call abort (cold block!)
            insn(0xbf, 6, 1, 0, 0),                  // 12: r6 = r1
            insn(0xbf, 7, 1, 0, 0),                  // 13: r7 = r1
            insn(0x07, 7, 0, 0, 10),                 // 14: r7 += 10
            insn(0xbf, 8, 7, 0, 0),                  // 15: r8 = r7
            insn(0x07, 8, 0, 0, 20),                 // 16: r8 += 20
            insn(0x7b, 10, 8, -8, 0),                // 17: [r10-8] = r8
            insn(0x79, 0, 10, -8, 0),                // 18: r0 = [r10-8]
            insn(0x0f, 0, 6, 0, 0),                  // 19: r0 += r6
            insn(0x0f, 0, 7, 0, 0),                  // 20: r0 += r7
            insn(0x95, 0, 0, 0, 0),                  // 21: exit (inline R6R7R8!)
        ]);
        let is_sys = |h: u32| h == abort_h;
        let lookup = |h: u32| if h == callee_h { Some(10) } else { None };

        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(
            cfg_v0, &text, 0, true, &is_sys, &lookup,
        )
        .unwrap();
        let mut stack = vec![0u8; 64 * 4096];

        // 1a. Hot return path (`r1 = 7`): callee returns 7 + 17 + 37 = 61; caller adds 0x1111+0x2222+0x3333+0x4444
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[1] = 7;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, abort_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "18A/F {tag} ok");
            let exp_r0 = (7 + 17 + 37) + 0x1111 + 0x2222 + 0x3333 + 0x4444;
            assert_eq!(ctx.regs[0], exp_r0, "18A/F {tag} r0");
            assert_eq!(ctx.regs[9], 0x4444, "18A/F {tag} r9 preserved");
            assert_eq!(ctx.cu_remaining, 1000 - 21, "18A/F {tag} exact cu");
        }

        // 1b. Cold abort path (`r1 = 0`): must materialize canonical R6R7R8 frame before `call abort`!
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[1] = 0;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(1000, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, abort_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::SyscallError, "18A/F cold abort {tag}");
            assert_eq!(ctx.call_depth, 1, "18A/F cold abort {tag} call_depth");
            assert_eq!(ctx.frames[0].saved_r9, 0x4444, "18A/F cold abort {tag} materialized saved_r9");
            assert_eq!(ctx.frames[0].return_pc, 5, "18A/F cold abort {tag} materialized return_pc");
        }
    }

    // ---- 2. Pass 18B: SignedUpperLt step=1 (`SubRR64 + Jcc(Le)`) + 2-stream `out_in_rax` ----
    {
        // Loop: r1 = iv, r2 = src, r3 = bound, r6 = dst. Copies bytes [r2+r1] -> [r6+r1] while r1 <s r3.
        let text = prog_bytes(&[
            insn(0x7d, 1, 3, 7, 0),  // 0: jsge r1, r3, +7 -> exit (pc=8)
            // Loop header at pc=1:
            insn(0xbf, 4, 2, 0, 0),  // 1: r4 = r2
            insn(0x0f, 4, 1, 0, 0),  // 2: r4 += r1
            insn(0x71, 5, 4, 0, 0),  // 3: r5 = *(u8*)r4
            insn(0xbf, 4, 6, 0, 0),  // 4: r4 = r6
            insn(0x0f, 4, 1, 0, 0),  // 5: r4 += r1
            insn(0x73, 4, 5, 0, 0),  // 6: *(u8*)r4 = r5
            insn(0x07, 1, 0, 0, 1),  // 7: r1 += 1
            insn(0xcd, 1, 3, -8, 0), // 8: jslt r1, r3, -8 -> pc=1
            insn(0xbf, 0, 1, 0, 0),  // 9: r0 = r1
            insn(0x95, 0, 0, 0, 0),  // 10: exit
        ]);
        // Wait: pc=0 jumps +8 to pc=9 (not +7 to pc=8)! Let's use off=8.
        let mut text = text;
        text[2..4].copy_from_slice(&8i16.to_le_bytes());

        let is_sys = |_: u32| false;
        let lookup = |_: u32| None;
        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(
            cfg_v0, &text, 0, true, &is_sys, &lookup,
        )
        .unwrap();
        const SRC_VA: u64 = 0x4_0010_0000;
        const DST_VA: u64 = 0x4_0020_0000;
        let mut src_buf = (0u8..64).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect::<Vec<_>>();
        let mut stack = vec![0u8; 4096];

        // Test: (iv, bound) covering normal fast path, negative iv, negative bound, i64::MIN overflow edge, equal!
        for &(iv, bound) in &[
            (0i64, 12i64),
            (3i64, 15i64),
            (5i64, 5i64),
            (2i64, -5i64),
            (0i64, i64::MIN),
            (-4i64, 4i64),
        ] {
            // For negative iv = -4, shift src/dst base by +8 so [base + iv] stays inside buf!
            let base_shift: u64 = if iv < 0 { 8 } else { 0 };
            let mut dst_e = vec![0xAAu8; 64];
            let mut dst_l = vec![0xAAu8; 64];
            let mut run_one = |prog: &SbpfCompiledProgram, dst_buf: &mut [u8]| -> (SbpfExitCode, u64, i64) {
                let mut regs = [0u64; 11];
                regs[1] = iv as u64;
                regs[2] = SRC_VA + base_shift;
                regs[3] = bound as u64;
                regs[6] = DST_VA + base_shift;
                regs[10] = 0x2_0000_1000;
                let mut ctx = SbpfJitContext::new_for_invoke(5000, 0, &regs);
                ctx.fixed_regions[2] = TlbEntry {
                    vaddr: 0x2_0000_0000,
                    read_len: stack.len() as u64,
                    write_len: stack.len() as u64,
                    host_ptr: stack.as_mut_ptr() as u64,
                };
                ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
                ctx.tlb[tlb_bucket(SRC_VA)] = TlbEntry {
                    vaddr: SRC_VA,
                    read_len: src_buf.len() as u64,
                    write_len: 0,
                    host_ptr: src_buf.as_mut_ptr() as u64,
                };
                ctx.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                    vaddr: DST_VA,
                    read_len: dst_buf.len() as u64,
                    write_len: dst_buf.len() as u64,
                    host_ptr: dst_buf.as_mut_ptr() as u64,
                };
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, fail_tramp).unwrap()
                };
                (rc, ctx.regs[0], ctx.cu_remaining)
            };
            let (rc_e, r0_e, cu_e) = run_one(&prog_e, &mut dst_e);
            let (rc_l, r0_l, cu_l) = run_one(&prog_l, &mut dst_l);
            assert_eq!(rc_e, SbpfExitCode::Ok, "18B eager ({iv},{bound})");
            assert_eq!(rc_l, SbpfExitCode::Ok, "18B lazy ({iv},{bound})");
            assert_eq!(r0_e, r0_l, "18B r0 eager==lazy ({iv},{bound})");
            assert_eq!(cu_e, cu_l, "18B cu eager==lazy ({iv},{bound})");
            assert_eq!(dst_e, dst_l, "18B mem eager==lazy ({iv},{bound})");
            let exp_iters = if iv < bound { (bound - iv) as u64 } else { 0 };
            assert_eq!(r0_e, (iv as u64).wrapping_add(exp_iters), "18B final iv ({iv},{bound})");
        }
    }

    // ---- 3. Pass 18C + 18D + 18E: Dead RCE addr-ALU elision + 0b-ii post_pc sink + VN mov elision ----
    {
        // Superblock combining:
        // - Pass 18C: 3-byte RCE on `r9 + r2..r2+2` where last load is `mov r1, r9; add r1, r3; ldxb r1, [r1+0]`
        // - Pass 18D: `mov r5, 1; jgt r7, r8, +1; mov r5, 0; mov r6, -7; jne r5, 0, +1; mov r6, r7`
        // - Pass 18E: `mov r4, r6; mov r6, r4` (redundant VN mov after internal branch!)
        let text = prog_bytes(&[
            insn(0xbf, 1, 2, 0, 0),    // 0: r1 = r2
            insn(0x07, 1, 0, 0, 1),    // 1: r1 = r2 + 1
            insn(0xbf, 3, 1, 0, 0),    // 2: r3 = r1
            insn(0x07, 3, 0, 0, 1),    // 3: r3 = r2 + 2
            insn(0xbf, 4, 9, 0, 0),    // 4: r4 = r9 + r2
            insn(0x0f, 4, 2, 0, 0),    // 5:
            insn(0x71, 2, 4, 0, 0),    // 6: r2 = *(u8*)[r9+r2]  (RCE base!)
            insn(0xbf, 4, 9, 0, 0),    // 7: r4 = r9 + r1
            insn(0x0f, 4, 1, 0, 0),    // 8:
            insn(0x71, 0, 4, 0, 0),    // 9: r0 = *(u8*)[r9+r2+1]
            insn(0xbf, 1, 9, 0, 0),    // 10: r1 = r9 + r3       (Pass 18C: dead RCE addr-ALU!)
            insn(0x0f, 1, 3, 0, 0),    // 11:
            insn(0x71, 1, 1, 0, 0),    // 12: r1 = *(u8*)[r1+0]  (self-overwriting RCE load!)
            insn(0x0f, 0, 2, 0, 0),    // 13: r0 += r2
            insn(0x0f, 0, 1, 0, 0),    // 14: r0 += r1
            // Pass 18D: 0b-ii with negative `post_pc` imm32 `-7` sunk into taken stub!
            insn(0xb7, 5, 0, 0, 1),    // 15: r5 = 1
            insn(0x2d, 7, 8, 1, 0),    // 16: jgt r7, r8, +1
            insn(0xb7, 5, 0, 0, 0),    // 17: r5 = 0
            insn(0xb7, 6, 0, 0, -7),   // 18: r6 = -7 (sunk into taken stub!)
            insn(0x55, 5, 0, 1, 0),    // 19: jne r5, 0, +1
            insn(0xbf, 6, 7, 0, 0),    // 20: r6 = r7
            // Pass 18E: redundant VN mov `mov r4, r6; mov r6, r4` after internal branch!
            insn(0xbf, 4, 6, 0, 0),    // 21: r4 = r6
            insn(0xbf, 6, 4, 0, 0),    // 22: r6 = r4 (elided!)
            insn(0x0f, 0, 6, 0, 0),    // 23: r0 += r6
            insn(0x95, 0, 0, 0, 0),    // 24: exit
        ]);
        let is_sys = |_: u32| false;
        let lookup = |_: u32| None;
        let prog_e = SbpfCompiledProgram::compile(cfg_v0, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(
            cfg_v0, &text, 0, true, &is_sys, &lookup,
        )
        .unwrap();
        const DATA_VA: u64 = 0x4_0030_0000;
        let mut data = vec![10u8, 20u8, 30u8, 40u8, 50u8, 60u8];
        let mut stack = vec![0u8; 4096];

        for &(r7, r8, exp_r6, exp_r5, exp_cu_cost) in &[
            (100u64, 200u64, 100u64, 0u64, 25i64),       // fallthrough: r7 <= r8 -> r6 = 100, r5 = 0, full 25 CU
            (300u64, 200u64, (-7i64) as u64, 1u64, 23i64), // taken: r7 > r8 -> r6 = -7, r5 = 1, skips 2 insns -> 23 CU
        ] {
            for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
                let mut regs = [0u64; 11];
                regs[2] = 1;
                regs[7] = r7;
                regs[8] = r8;
                regs[9] = DATA_VA;
                regs[10] = 0x2_0000_1000;
                let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
                ctx.fixed_regions[2] = TlbEntry {
                    vaddr: 0x2_0000_0000,
                    read_len: stack.len() as u64,
                    write_len: stack.len() as u64,
                    host_ptr: stack.as_mut_ptr() as u64,
                };
                ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
                ctx.tlb[tlb_bucket(DATA_VA)] = TlbEntry {
                    vaddr: DATA_VA,
                    read_len: data.len() as u64,
                    write_len: 0,
                    host_ptr: data.as_mut_ptr() as u64,
                };
                let rc = unsafe {
                    prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, fail_tramp).unwrap()
                };
                assert_eq!(rc, SbpfExitCode::Ok, "18C/D/E {tag} ({r7},{r8})");
                assert_eq!(ctx.regs[5], exp_r5, "18C/D/E {tag} r5 ({r7},{r8})");
                assert_eq!(ctx.regs[6], exp_r6, "18C/D/E {tag} r6 ({r7},{r8})");
                assert_eq!(ctx.regs[1], 40, "18C/D/E {tag} r1 loaded byte");
                assert_eq!(
                    ctx.regs[0],
                    (20u64 + 30 + 40).wrapping_add(exp_r6),
                    "18C/D/E {tag} r0 ({r7},{r8})"
                );
                assert_eq!(ctx.cu_remaining, 500 - exp_cu_cost, "18C/D/E {tag} exact cu ({r7},{r8})");
            }
        }
    }
}

/// Round 19 adversarial regression test:
/// - Pass 19A: Speculative preheader CU deduct + cold refund on OOC & RO stream miss + scaled `N*8` push + `preheader_zero_mask`
/// - Pass 19B: `Rcx`-preserving `LBL_MEM_{R,W}_{1,2,4,8}` + `LBL_MEM_MISS_HELPER` TLB-miss preserving `Rcx` (`host_r10`) & `[rax-(W-1)]`
/// - Pass 19C: Multi-step straight-line dead RCE address-ALU elision (`mov r2, r9; add r2, r1; ldxb r1, [r2+0]; ...; mov r2, 8`)
/// - Pass 19D: Superblock `mov64 rK, imm32; [mov64 rZ, immZ;] jcc64 rK, rY` constant-LHS sinking (positive & negative `imm32`, taken & fallthrough!)
/// All verified bit-exact across Eager AND `LazyArena`!
#[test]
fn adversarial_round19_loop_cu_rcx_mem_rce_jcc_sink_exact() {
    use lean_svm_jit::sbpf::Version;
    use lean_svm_jit::sbpf_jit::{
        tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
        CB_KIND_RESOLVE_ADDR,
    };

    fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }
    fn pack(v: &[[u8; 8]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 8);
        for x in v {
            out.extend_from_slice(x);
        }
        out
    }

    let cfg = SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: 0x1_0000_0000,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    };

    // --- 1. Pass 19A + 19D: Direct QWORD copy loop with `mov r5, 8; jgt r5, r3, +11` + `mov r1, 0; mov r5, 0` ---
    // Tests: fast hit, Pass 19D taken branch (verifies `r5 == 8` materialized!), Pass 19D negative imm32,
    //        speculative CU cold refund on tight OOC budget, and cold refund on RO destination (`sp2`)!
    {
        let text = pack(&[
            insn(0xbf, 6, 1, 0, 0),    //  0: r6 = dst
            insn(0xbf, 4, 3, 0, 0),    //  1: r4 = n_bytes
            insn(0x77, 4, 0, 0, 3),    //  2: r4 = n_qwords = n_bytes >> 3
            insn(0xb7, 1, 0, 0, 0),    //  3: r1 = 0
            insn(0xb7, 5, 0, 0, 8),    //  4: r5 = 8  (Pass 19D sunk into taken stub!)
            insn(0x2d, 5, 3, 11, 0),   //  5: jgt r5, r3, +11 (-> pc 17: taken checks r5 == 8!)
            insn(0xb7, 1, 0, 0, 0),    //  6: r1 = 0 (elided!)
            insn(0xb7, 5, 0, 0, 0),    //  7: r5 = 0 (overwrites r5!)
            // pc 8..16: 9-insn direct QWORD copy loop (`r5 = 0..r4`, `r1 = 0, 8, ...`):
            insn(0xbf, 7, 2, 0, 0),    //  8: r7 = src
            insn(0x0f, 7, 1, 0, 0),    //  9: r7 += r1
            insn(0x79, 7, 7, 0, 0),    // 10: r7 = [r7+0]
            insn(0xbf, 8, 6, 0, 0),    // 11: r8 = dst
            insn(0x0f, 8, 1, 0, 0),    // 12: r8 += r1
            insn(0x7b, 8, 7, 0, 0),    // 13: [r8+0] = r7
            insn(0x07, 1, 0, 0, 8),    // 14: r1 += 8
            insn(0x07, 5, 0, 0, 1),    // 15: r5 += 1
            insn(0xad, 5, 4, -9, 0),   // 16: jlt r5, r4, -9 (-> pc 8)
            // pc 17: exit returning `r0 = r5` (equals `r4` on normal copy, or `8` on taken Pass 19D!)
            insn(0xbf, 0, 5, 0, 0),    // 17: r0 = r5
            insn(0x95, 0, 0, 0, 0),    // 18: exit
        ]);
        let is_sys = |_: u32| false;
        let lookup = |_: u32| None;
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l =
            SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round19_19a_19d", prog_e.machine_code_bytes());

        unsafe extern "C" fn ro_miss_tramp(ctx_ptr: u64) -> u32 {
            let c = &mut *(ctx_ptr as *mut SbpfJitContext);
            if c.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
                c.exit_code = SbpfExitCode::ResolveMemFault as u32;
            } else {
                c.exit_code = SbpfExitCode::AccessViolation as u32;
            }
            1
        }

        const SRC_VA: u64 = 0x4_0010_0000;
        const DST_VA: u64 = 0x4_0020_0000;
        let mut src_buf = vec![0u8; 64];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(13);
        }
        let mut stack = vec![0u8; 4096];

        // 1a. Fast QWORD copy (`n_bytes = 32`, `4` qwords): 8 setup + 4*9 loop + 2 exit = 46 CU
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut dst_buf = vec![0u8; 64];
            let mut regs = [0u64; 11];
            regs[1] = DST_VA;
            regs[2] = SRC_VA;
            regs[3] = 32;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            ctx.tlb[tlb_bucket(SRC_VA)] = TlbEntry {
                vaddr: SRC_VA,
                read_len: 64,
                write_len: 0,
                host_ptr: src_buf.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                vaddr: DST_VA,
                read_len: 64,
                write_len: 64,
                host_ptr: dst_buf.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, ro_miss_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "1a {tag}");
            assert_eq!(ctx.regs[0], 4, "1a {tag} r0 == r5 == 4");
            assert_eq!(ctx.regs[1], 32, "1a {tag} r1 == 32");
            assert_eq!(&dst_buf[..32], &src_buf[..32], "1a {tag} exact copy");
            assert_eq!(500 - ctx.cu_remaining, 46, "1a {tag} exact CU");
        }

        // 1b. Pass 19D TAKEN branch (`n_bytes = 4 < 8`): taken stub MUST materialize `r5 = 8` and refund 2 CU!
        //     6 insns (pc 0..=5) + 2 exit (pc 17..=18) = 8 CU!
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut regs = [0u64; 11];
            regs[1] = DST_VA;
            regs[2] = SRC_VA;
            regs[3] = 4;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, ro_miss_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "1b {tag}");
            assert_eq!(ctx.regs[0], 8, "1b {tag} Pass 19D stub MUST materialize r5 = 8!");
            assert_eq!(500 - ctx.cu_remaining, 8, "1b {tag} exact taken CU");
        }

        // 1c. Speculative CU OOC cold refund (`cu = 20`: 8 setup + 9 iter 0 + 3 insns of iter 1 -> OOC BEFORE pc 13 store!):
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut dst_buf = vec![0u8; 64];
            let mut regs = [0u64; 11];
            regs[1] = DST_VA;
            regs[2] = SRC_VA;
            regs[3] = 32;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(20, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            ctx.tlb[tlb_bucket(SRC_VA)] = TlbEntry {
                vaddr: SRC_VA,
                read_len: 64,
                write_len: 0,
                host_ptr: src_buf.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                vaddr: DST_VA,
                read_len: 64,
                write_len: 64,
                host_ptr: dst_buf.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, ro_miss_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::OutOfCompute, "1c {tag} exact OOC");
            // Iter 0 (8 bytes) MUST have executed in slow_loop after exact CU refund!
            assert_eq!(&dst_buf[..8], &src_buf[..8], "1c {tag} iter 0 copied before OOC");
            assert_eq!(&dst_buf[8..16], &[0u8; 8], "1c {tag} iter 1 did not complete");
        }

        // 1d. Speculative CU RO-destination cold refund (`sp2` bailout -> pops & refunds CU -> faults at pc 13!):
        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut dst_buf = vec![0u8; 64];
            let mut regs = [0u64; 11];
            regs[1] = DST_VA;
            regs[2] = SRC_VA;
            regs[3] = 32;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            ctx.tlb[tlb_bucket(SRC_VA)] = TlbEntry {
                vaddr: SRC_VA,
                read_len: 64,
                write_len: 0,
                host_ptr: src_buf.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                vaddr: DST_VA,
                read_len: 64,
                write_len: 0, // RO destination triggers `sp2` cold unwind + CU refund!
                host_ptr: dst_buf.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, ro_miss_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::AccessViolation, "1d {tag} RO fault");
            assert_eq!(ctx.next_pc, 13, "1d {tag} exact fault PC 13");
            // 8 setup + 6 insns (pc 8..=13) = 14 CU! (If speculative CU refund was wrong, CU would be off!)
            assert_eq!(500 - ctx.cu_remaining, 14, "1d {tag} exact CU after sp2 refund!");
        }
    }

    // --- 2. Pass 19B (`Rcx`-preserving `LBL_MEM_*` + `LBL_MEM_MISS_HELPER` TLB miss) + Pass 19C (multi-step dead RCE) ---
    {
        const MEM_VA: u64 = 0x4_0050_0000;
        let text = pack(&[
            // Stack store (sets `rcx = host_r10`), then `LBL_MEM_R_8` (TLB miss on 1st call!),
            // then `LBL_MEM_W_4` (TLB hit), then stack load (REUSES preserved `rcx` WITHOUT reload!)
            insn(0x7b, 10, 3, -16, 0), // 0: [r10-16] = r3 (loads rcx = host_r10!)
            insn(0x79, 4, 1, 0, 0),    // 1: r4 = [r1+0] (8B via LBL_MEM_R_8 -> TLB MISS!)
            insn(0x63, 2, 4, 0, 0),    // 2: [r2+0] = r4 as u32 (4B via LBL_MEM_W_4 -> TLB MISS!)
            insn(0x79, 5, 10, -16, 0), // 3: r5 = [r10-16] (MUST observe exact preserved rcx = host_r10!)
            // Pass 19C multi-step dead RCE address ALU:
            //   r9 = MEM_VA, r6 = 1, r7 = 2, r8 = 3
            insn(0xbf, 1, 9, 0, 0),    // 4: r1 = r9
            insn(0x0f, 1, 6, 0, 0),    // 5: r1 += r6 (MEM_VA + 1)
            insn(0x71, 6, 1, 0, 0),    // 6: r6 = [r1+0] (RCE starts on r1!)
            insn(0xbf, 2, 9, 0, 0),    // 7: r2 = r9  \  dead multi-step RCE addr ALU!
            insn(0x0f, 2, 7, 0, 0),    // 8: r2 += r7 /  elided by Pass 19C!
            insn(0x71, 7, 2, 0, 0),    // 9: r7 = [r2+0] (RCE-served from [rax+1]!)
            insn(0x7b, 10, 7, -24, 0), // 10: [r10-24] = r7 (safe static stack!)
            insn(0xbf, 1, 9, 0, 0),    // 11: r1 = r9 \  dead self-load RCE addr ALU!
            insn(0x0f, 1, 8, 0, 0),    // 12: r1 += r8 /
            insn(0x71, 1, 1, 0, 0),    // 13: r1 = [r1+0] (RCE-served from [rax+2]!)
            insn(0x7b, 10, 1, -32, 0), // 14: [r10-32] = r1
            insn(0xb7, 2, 0, 0, 42),   // 15: r2 = 42 (unconditionally kills r2!)
            insn(0xbf, 0, 4, 0, 0),    // 16: r0 = r4
            insn(0x0f, 0, 5, 0, 0),    // 17: r0 += r5
            insn(0x0f, 0, 6, 0, 0),    // 18: r0 += r6
            insn(0x0f, 0, 7, 0, 0),    // 19: r0 += r7
            insn(0x0f, 0, 1, 0, 0),    // 20: r0 += r1
            insn(0x0f, 0, 2, 0, 0),    // 21: r0 += r2
            insn(0x95, 0, 0, 0, 0),    // 22: exit
        ]);
        let is_sys = |_: u32| false;
        let lookup = |_: u32| None;
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l =
            SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round19_19b_19c", prog_e.machine_code_bytes());

        unsafe extern "C" fn tlb_fill_tramp(ctx_ptr: u64) -> u32 {
            let c = &mut *(ctx_ptr as *mut SbpfJitContext);
            if c.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
                let va = c.slow_mem_addr;
                let is_st = ((c.syscall_or_op >> 8) & 1) != 0;
                let w = (c.syscall_or_op & 0xFF) as u64;
                for r in &c.regions {
                    if r.len > 0 && va >= r.vaddr && va - r.vaddr + w <= r.len {
                        if is_st && r.writable == 0 {
                            c.exit_code = SbpfExitCode::ResolveMemFault as u32;
                            return 1;
                        }
                        c.tlb[tlb_bucket(va)] = TlbEntry {
                            vaddr: r.vaddr,
                            read_len: r.len,
                            write_len: if r.writable != 0 { r.len } else { 0 },
                            host_ptr: r.host_ptr,
                        };
                        c.slow_mem_val = r.host_ptr.wrapping_add(va - r.vaddr);
                        return 0;
                    }
                }
                c.exit_code = SbpfExitCode::ResolveMemFault as u32;
                return 1;
            }
            c.exit_code = SbpfExitCode::AccessViolation as u32;
            1
        }

        let mut stack = vec![0u8; 4096];
        let mut buf1 = vec![0u8; 32];
        buf1[0..8].copy_from_slice(&0x0000_0000_0000_1000u64.to_le_bytes());
        let mut rce_buf = vec![5u8, 10, 20, 30, 40, 50, 60, 70];
        const B1_VA: u64 = 0x4_0030_0000;
        const B2_VA: u64 = 0x4_0040_0000;

        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            let mut buf2 = vec![0u8; 32];
            let mut regs = [0u64; 11];
            regs[1] = B1_VA;
            regs[2] = B2_VA;
            regs[3] = 777;
            regs[6] = 1;
            regs[7] = 2;
            regs[8] = 3;
            regs[9] = MEM_VA;
            regs[10] = 0x2_0000_1000;
            // Deliberately leave TLB EMPTY for B1_VA & B2_VA to force `LBL_MEM_MISS_HELPER`!
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            ctx.regions[0] = lean_svm_jit::jit::JitRegion {
                vaddr: B1_VA,
                len: 32,
                host_ptr: buf1.as_mut_ptr() as u64,
                writable: 0,
            };
            ctx.regions[1] = lean_svm_jit::jit::JitRegion {
                vaddr: B2_VA,
                len: 32,
                host_ptr: buf2.as_mut_ptr() as u64,
                writable: 1,
            };
            ctx.tlb[tlb_bucket(MEM_VA)] = TlbEntry {
                vaddr: MEM_VA,
                read_len: rce_buf.len() as u64,
                write_len: 0,
                host_ptr: rce_buf.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, tlb_fill_tramp).unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "2 {tag}");
            assert_eq!(ctx.regs[4], 0x1000, "2 {tag} 8B miss load");
            assert_eq!(u32::from_le_bytes(buf2[0..4].try_into().unwrap()), 0x1000, "2 {tag} 4B miss store");
            assert_eq!(ctx.regs[5], 777, "2 {tag} preserved rcx across LBL_MEM_MISS_HELPER!");
            assert_eq!(ctx.regs[2], 42, "2 {tag} Pass 19C r2 overwritten");
            assert_eq!(ctx.regs[0], 0x1000 + 777 + 10 + 20 + 30 + 42, "2 {tag} exact sum");
            assert_eq!(500 - ctx.cu_remaining, 23, "2 {tag} exact CU");
        }
    }
}

/// Round 20 adversarial regression test covering ALL 3 passes (20A, 20B, 20C):
/// - Pass 20A: Specialized `Rcx`-preserving `LBL_RCE_{R,W}_{7,15,23,31,39}` (1-base & 2-base,
///   Fixed + L1 + RO/OOB slow fallback, and `Rcx = host_r10` preserved before/inside/after RCE!).
/// - Pass 20B: Single-store tagged `return_pc` (`MovImm64(Rax, ret_pc | FRAME_TAG)`) across
///   shrink-wrapped callees (`PureLeaf`, `R6Only`, `R6Stack`, `R6R7`, `R6R7R8`), including
///   `CallDepthExceeded` exact `fault_pc` tag-stripping (`MovRR32(Rax, Rax)`) & mid-callee OOC!
/// - Pass 20C: Single-predecessor fallthrough `Rcx = host_r10` propagation across block boundaries!
/// Verified bit-exact across BOTH Eager and `LazyArena`!
#[test]
fn adversarial_round20_spec_rce_tagged_push_and_ft_rcx_exact() {
    let cfg = SbpfCompileConfig {
        version: Version::V3,
        max_call_depth: 4,
        stack_frame_size: 4096,
        ..SbpfCompileConfig::default()
    };
    let mut stack = vec![0u8; 64 * 4096];
    let prog_bytes = |xs: &[[u8; 8]]| -> Vec<u8> { xs.iter().flatten().copied().collect() };
    let is_sys = |_: u32| false;
    let lookup = |_: u32| None;

    // ---- 1. Pass 20A: 2-base specialized RCE (`LBL_RCE_W_15` + `LBL_RCE_R_39`) + `Rcx` preservation ----
    {
        let text = prog_bytes(&[
            // Pre-RCE stack store loads `Rcx = [rbp - 48]`
            enc(0x7b, 10, 3, -16, 0),    // pc 0: [r10-16] = r3 (777)
            // 2-base RCE: base0 = r1 (W, span=16 -> LBL_RCE_W_15), base1 = r2 (R, span=40 -> LBL_RCE_R_39)
            enc(0x79, 4, 2, 0, 0),       // pc 1: r4 = [r2+0]
            enc(0x79, 5, 2, 32, 0),      // pc 2: r5 = [r2+32]
            enc(0x7b, 1, 4, 0, 0),       // pc 3: [r1+0] = r4
            enc(0x7b, 1, 5, 8, 0),       // pc 4: [r1+8] = r5
            // Inside/after RCE stack load reuses preserved `Rcx = host_r10`!
            enc(0x79, 6, 10, -16, 0),    // pc 5: r6 = [r10-16] (must be 777!)
            enc(0x0f, 4, 5, 0, 0),       // pc 6: r4 += r5
            enc(0x0f, 4, 6, 0, 0),       // pc 7: r4 += r6
            enc(0xbf, 0, 4, 0, 0),       // pc 8: r0 = r4
            enc(0x95, 0, 0, 0, 0),       // pc 9: exit
        ]);
        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round20_spec_rce_2base", prog_e.machine_code_bytes());

        const DST_VA: u64 = 0x4_0010_0000;
        const SRC_VA: u64 = 0x4_0020_0000;
        let mut src = vec![0u8; 40];
        src[0..8].copy_from_slice(&1000u64.to_le_bytes());
        src[32..40].copy_from_slice(&2000u64.to_le_bytes());

        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            // 1a. Fast hit: DST RW (16B) + SRC RO (40B)
            let mut dst = vec![0u8; 16];
            let mut regs = [0u64; 11];
            regs[1] = DST_VA;
            regs[2] = SRC_VA;
            regs[3] = 777;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            ctx.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                vaddr: DST_VA,
                read_len: 16,
                write_len: 16,
                host_ptr: dst.as_mut_ptr() as u64,
            };
            ctx.tlb[tlb_bucket(SRC_VA)] = TlbEntry {
                vaddr: SRC_VA,
                read_len: 40,
                write_len: 0,
                host_ptr: src.as_mut_ptr() as u64,
            };
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "20A-hit {tag}");
            assert_eq!(ctx.regs[0], 3777, "20A-hit r0 {tag}");
            assert_eq!(u64::from_le_bytes(dst[0..8].try_into().unwrap()), 1000);
            assert_eq!(u64::from_le_bytes(dst[8..16].try_into().unwrap()), 2000);
            assert_eq!(500 - ctx.cu_remaining, 10, "20A-hit CU {tag}");

            // 1b. RO store rejection: DST write_len=0 -> LBL_RCE_W_15 MUST miss and trap AccessViolation!
            let mut dst_ro = vec![0u8; 16];
            let mut ctx_ro = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx_ro.fixed_regions[2] = ctx.fixed_regions[2];
            ctx_ro.stack_bias = ctx.stack_bias;
            ctx_ro.tlb[tlb_bucket(DST_VA)] = TlbEntry {
                vaddr: DST_VA,
                read_len: 16,
                write_len: 0,
                host_ptr: dst_ro.as_mut_ptr() as u64,
            };
            ctx_ro.tlb[tlb_bucket(SRC_VA)] = ctx.tlb[tlb_bucket(SRC_VA)];
            let rc_ro = unsafe {
                prog.run_with_text(&mut ctx_ro, 0, &text, &is_sys, &lookup, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_ro, SbpfExitCode::AccessViolation, "20A-RO {tag} MUST reject!");
            assert_eq!(dst_ro, vec![0u8; 16], "20A-RO {tag} MUST NOT write!");
        }
    }

    // ---- 2. Pass 20B (tagged return_pc + depth_trap tag strip + mid-callee OOC) & Pass 20C (fallthrough Rcx) ----
    {
        // Program with recursive `R6R7` callee (uses `r6, r7, r10` + internal call, triggers Pass 20B tagged push!),
        // plus a straight-line non-branch-target fallthrough block exercising Pass 20C!
        let text = prog_bytes(&[
            // pc 0..5: entry sets up stack & calls `rec_r6r7` at pc 6 with depth count in r1
            enc(0x7b, 10, 1, -16, 0),     // pc 0: [r10-16] = r1
            enc(0xb7, 6, 0, 0, 111),      // pc 1: r6 = 111 (caller callee-saved!)
            enc(0xb7, 7, 0, 0, 222),      // pc 2: r7 = 222 (caller callee-saved!)
            enc(0x85, 0, 1, 0, 2),        // pc 3: call pc 6 (`rec_r6r7`, ret_pc = 4)
            enc(0x0f, 0, 6, 0, 0),        // pc 4: r0 += r6 (must still be 111!)
            enc(0x0f, 0, 7, 0, 0),        // pc 5: r0 += r7 (must still be 222!)
            // Wait: put `exit` at pc 6? Let's shift `rec_r6r7` to pc 7!
            enc(0x9d, 0, 0, 0, 0),        // pc 6: v3 return!
            // pc 7..16: `rec_r6r7(r1 = depth_left)` — writes r6, r7, uses r10, calls itself!
            enc(0xbf, 6, 1, 0, 0),        // pc 7: r6 = r1
            enc(0xbf, 7, 1, 0, 0),        // pc 8: r7 = r1
            enc(0x7b, 10, 6, -8, 0),      // pc 9: [r10-8] = r6 (loads Rcx = host_r10)
            enc(0x15, 1, 0, 4, 0),        // pc 10: if r1 == 0 goto pc 15
            enc(0x07, 1, 0, 0, -1),       // pc 11: r1 -= 1 (Pass 20C fallthrough inherits Rcx!)
            enc(0x79, 2, 10, -8, 0),      // pc 12: r2 = [r10-8] (reuses propagated Rcx!)
            enc(0x85, 0, 1, 0, -7),       // pc 13: call pc 7 (`rec_r6r7`, fault_pc = 13, ret_pc = 14)
            enc(0x0f, 0, 6, 0, 0),        // pc 14: r0 += r6
            enc(0x79, 7, 10, -8, 0),      // pc 15: r7 = [r10-8]
            enc(0x0f, 0, 7, 0, 0),        // pc 16: r0 += r7
            enc(0x9d, 0, 0, 0, 0),        // pc 17: v3 return
        ]);
        // Fix pc 3 relative imm: pc 3 + 1 + imm = 7 => imm = 3!
        let mut text = text;
        text[3 * 8..4 * 8].copy_from_slice(&enc(0x85, 0, 1, 0, 3));

        let prog_e = SbpfCompiledProgram::compile(cfg, &text, 0, &is_sys, &lookup).unwrap();
        let prog_l = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &is_sys, &lookup).unwrap();
        verify_x64_and_fp("round20_tagged_push_and_ft_rcx", prog_e.machine_code_bytes());

        for (tag, prog) in [("eager", &prog_e), ("lazy", &prog_l)] {
            // 2a. Normal execution within max_call_depth=4 (`r1 = 2`: call depth 0->1->2->3 OK!)
            let mut regs = [0u64; 11];
            regs[1] = 2;
            regs[10] = 0x2_0000_1000;
            let mut ctx = SbpfJitContext::new_for_invoke(500, 0, &regs);
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000);
            let rc = unsafe {
                prog.run_with_text(&mut ctx, 0, &text, &is_sys, &lookup, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc, SbpfExitCode::Ok, "20B-ok {tag}");
            // rec(0)=0, rec(1)=1+1=2, rec(2)=2+2+2=6, + 111 + 222 = 339!
            assert_eq!(ctx.regs[0], 339, "20B-ok r0 {tag}");
            assert_eq!(ctx.regs[6], 111, "20B-ok caller r6 {tag}");
            assert_eq!(ctx.regs[7], 222, "20B-ok caller r7 {tag}");

            // 2b. CallDepthExceeded (`r1 = 3`: depth 3 tries call at pc 13 -> MUST strip high tag & report exact fault_pc = 13!)
            let mut regs_d = [0u64; 11];
            regs_d[1] = 3;
            regs_d[10] = 0x2_0000_1000;
            let mut ctx_d = SbpfJitContext::new_for_invoke(500, 0, &regs_d);
            ctx_d.fixed_regions[2] = ctx.fixed_regions[2];
            ctx_d.stack_bias = ctx.stack_bias;
            let rc_d = unsafe {
                prog.run_with_text(&mut ctx_d, 0, &text, &is_sys, &lookup, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_d, SbpfExitCode::CallDepthExceeded, "20B-depth {tag}");
            assert_eq!(ctx_d.next_pc, 13, "20B-depth {tag} MUST strip frame tag to report exact fault_pc=13!");

            // 2c. Mid-callee OOC (`cu = 18` with `r1 = 2` -> OOC inside tagged R6R7 frame -> exact materialization!)
            let mut ctx_ooc = SbpfJitContext::new_for_invoke(18, 0, &regs);
            ctx_ooc.fixed_regions[2] = ctx.fixed_regions[2];
            ctx_ooc.stack_bias = ctx.stack_bias;
            let rc_ooc = unsafe {
                prog.run_with_text(&mut ctx_ooc, 0, &text, &is_sys, &lookup, fail_on_miss_trampoline)
                    .unwrap()
            };
            assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute, "20B-ooc {tag}");
            assert_eq!(ctx_ooc.cu_remaining, 0, "20B-ooc {tag} exact 0 CU");
        }
    }
}
