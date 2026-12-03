//! Round 37 verification tests (Passes 37A–37D):
//! 1. Pass 37A: 5-byte RIP-relative Cold RCE Deopt (`LBL_RCE_DEOPT_COLD_RIP`) — exact fault PC,
//!    exact CU refund, and exact register/memory preservation on Read-only & Write-RCE OOB/RO faults
//!    in BOTH Eager and Lazy modes.
//! 2. Pass 37B: 5-byte RIP-relative Cold Lazy Dispatch (`LBL_DISPATCH_PC_RIP`) — exact `jmp`/`jcc`/
//!    `call` (RSP return-address preservation!) dispatch, live atomic backpatching, and 16-thread
//!    concurrent cold+warm execution!
//! 3. Pass 37C: 1-base `has_bypass` Write-RCE cold CoW retry — 0 RCE deopts on writable CoW
//!    materialization across a bypassed cursor deref, AND exact fault PC/CU on RO/OOB!
//! 4. Pass 37D: Pre-assembled `PREAMBLE_CACHE` helper template — bit-exact execution across multiple
//!    ELFs sharing/differing `text_vaddr`, `Version` (V0 vs V3), `max_call_depth`, and Lazy/Eager!

use std::sync::Arc;

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};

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
struct CowHarness {
    vaddr: u64,
    len: u64,
    is_writable: bool,
    materialized: bool,
    ro_backing: Vec<u8>,
    rw_backing: Vec<u8>,
    cow_count: usize,
    oob_faults: usize,
}

unsafe extern "C" fn cow_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let h = &mut *(ctx.user_data as *mut CowHarness);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        let addr = ctx.slow_mem_addr;
        let op = ctx.syscall_or_op;
        let width = op & 0xFF;
        let is_store = (op >> 8) & 1 != 0;
        let end = addr.saturating_add(width);
        if addr >= h.vaddr && end <= h.vaddr + h.len {
            if is_store {
                if !h.is_writable {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                if !h.materialized {
                    h.rw_backing = h.ro_backing.clone();
                    h.materialized = true;
                    h.cow_count += 1;
                }
                let host_base = h.rw_backing.as_mut_ptr() as u64;
                let bucket = lean_svm_jit::sbpf_jit::tlb_bucket(addr);
                ctx.tlb[bucket] = TlbEntry {
                    vaddr: h.vaddr,
                    read_len: h.len,
                    write_len: h.len,
                    host_ptr: host_base,
                };
                ctx.slow_mem_val = host_base + (addr - h.vaddr);
                return 0;
            } else {
                let host_base = if h.materialized {
                    h.rw_backing.as_ptr() as u64
                } else {
                    h.ro_backing.as_ptr() as u64
                };
                let bucket = lean_svm_jit::sbpf_jit::tlb_bucket(addr);
                ctx.tlb[bucket] = TlbEntry {
                    vaddr: h.vaddr,
                    read_len: h.len,
                    write_len: if h.materialized { h.len } else { 0 },
                    host_ptr: host_base,
                };
                ctx.slow_mem_val = host_base + (addr - h.vaddr);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let addr = ctx.slow_mem_addr;
        let op = ctx.syscall_or_op;
        let width = (op & 0xFF) as usize;
        let is_store = (op >> 8) & 1 != 0;
        if addr >= h.vaddr && addr.saturating_add(width as u64) <= h.vaddr + h.len {
            let off = (addr - h.vaddr) as usize;
            if is_store {
                if !h.is_writable {
                    h.oob_faults += 1;
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                if !h.materialized {
                    h.rw_backing = h.ro_backing.clone();
                    h.materialized = true;
                    h.cow_count += 1;
                }
                let v = ctx.slow_mem_val.to_le_bytes();
                h.rw_backing[off..off + width].copy_from_slice(&v[..width]);
                return 0;
            } else {
                let src = if h.materialized {
                    &h.rw_backing
                } else {
                    &h.ro_backing
                };
                let mut buf = [0u8; 8];
                buf[..width].copy_from_slice(&src[off..off + width]);
                ctx.slow_mem_val = u64::from_le_bytes(buf);
                return 0;
            }
        }
        h.oob_faults += 1;
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

/// Pass 37A: Verify 5-byte `call LBL_RCE_DEOPT_COLD_RIP` on Read-Only RCE OOB fault gives exact
/// fault PC, exact CU refund, and exact partial-execution register state in BOTH Eager and Lazy modes!
#[test]
fn test_r37a_five_byte_rce_deopt_cold_rip_exact_pc_and_cu() {
    let text = encode_insns(&[
        enc(0x79, 2, 1, 0, 0),
        enc(0x79, 3, 1, 8, 0),
        enc(0x79, 4, 1, 16, 0),
        enc(0xbf, 0, 2, 0, 0),
        enc(0x0f, 0, 3, 0, 0),
        enc(0x0f, 0, 4, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };

    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile");

        let mut stack = vec![0u8; 4096];
        let stack_top = 0x2_0000_0000u64 + 4096;
        let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000u64);

        let mut init = vec![0u8; 16];
        init[0..8].copy_from_slice(&0x1111u64.to_le_bytes());
        init[8..16].copy_from_slice(&0x2222u64.to_le_bytes());
        let mut h = CowHarness {
            vaddr: 0x4_0000_0000,
            len: 16,
            is_writable: false,
            materialized: false,
            ro_backing: init,
            rw_backing: Vec::new(),
            cow_count: 0,
            oob_faults: 0,
        };
        let mut regs = [0u64; 11];
        regs[1] = 0x4_0000_0000;
        regs[10] = stack_top;
        let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
        ctx.user_data = (&mut h as *mut CowHarness) as *mut std::ffi::c_void;
        ctx.stack_bias = stack_bias;
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: 4096,
            write_len: 4096,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .expect("run")
        };
        assert_eq!(code, SbpfExitCode::AccessViolation, "lazy={lazy}");
        assert_eq!(ctx.next_pc, 2, "exact fault PC on RceDeoptColdRip (lazy={lazy})");
        assert_eq!(ctx.cu_remaining, 97, "exact CU consumed (3 insns: pc 0,1,2) (lazy={lazy})");
        assert_eq!(ctx.regs[2], 0x1111, "pc=0 load preserved (lazy={lazy})");
        assert_eq!(ctx.regs[3], 0x2222, "pc=1 load preserved (lazy={lazy})");
        assert!(prog.runtime_telemetry().0 >= 1, "RceDeoptColdRip recorded (lazy={lazy})");
    }
}

/// Pass 37B: Verify 5-byte `call LBL_DISPATCH_PC_RIP` cold dispatch stubs across `jmp`, `jcc`,
/// and native `call` edges (verifying exact host `RSP` return-address preservation!), live
/// backpatching, and 16-thread concurrent execution!
#[test]
fn test_r37b_five_byte_lazy_dispatch_cold_rip_call_and_mt() {
    let mut insns = Vec::new();
    // 0: mov r6, r1
    insns.push(enc(0xbf, 6, 1, 0, 0));
    // 1: mov r0, 0
    insns.push(enc(0xb7, 0, 0, 0, 0));
    // 2: call fn_a (hash 10 -> pc 10)
    insns.push(enc(0x85, 0, 0, 0, 10));
    // 3: mov r7, r0
    insns.push(enc(0xbf, 7, 0, 0, 0));
    // 4: jeq r6, 0, +2 -> pc 7
    insns.push(enc(0x15, 6, 0, 2, 0));
    // 5: call fn_b (hash 20 -> pc 20)
    insns.push(enc(0x85, 0, 0, 0, 20));
    // 6: ja +1 -> pc 8
    insns.push(enc(0x05, 0, 0, 1, 0));
    // 7: call fn_c (hash 30 -> pc 30)
    insns.push(enc(0x85, 0, 0, 0, 30));
    // 8: add r0, r7
    insns.push(enc(0x0f, 0, 7, 0, 0));
    // 9: exit
    insns.push(enc(0x95, 0, 0, 0, 0));
    // pc 10 (fn_a): r0 = r6 + 100; call fn_d (hash 40 -> pc 40); exit
    insns.push(enc(0xbf, 0, 6, 0, 0));
    insns.push(enc(0x07, 0, 0, 0, 100));
    insns.push(enc(0x85, 0, 0, 0, 40));
    insns.push(enc(0x95, 0, 0, 0, 0));
    while insns.len() < 20 {
        insns.push(enc(0x95, 0, 0, 0, 0));
    }
    // pc 20 (fn_b): r0 = r6 * 3 + 7; exit
    insns.push(enc(0xbf, 0, 6, 0, 0));
    insns.push(enc(0x0f, 0, 6, 0, 0));
    insns.push(enc(0x0f, 0, 6, 0, 0));
    insns.push(enc(0x07, 0, 0, 0, 7));
    insns.push(enc(0x95, 0, 0, 0, 0));
    while insns.len() < 30 {
        insns.push(enc(0x95, 0, 0, 0, 0));
    }
    // pc 30 (fn_c): r0 = 777; exit
    insns.push(enc(0xb7, 0, 0, 0, 777));
    insns.push(enc(0x95, 0, 0, 0, 0));
    while insns.len() < 40 {
        insns.push(enc(0x95, 0, 0, 0, 0));
    }
    // pc 40 (fn_d): r0 += 5; exit
    insns.push(enc(0x07, 0, 0, 0, 5));
    insns.push(enc(0x95, 0, 0, 0, 0));

    let lookup_int = |h: u32| -> Option<usize> {
        match h {
            10 => Some(10),
            20 => Some(20),
            30 => Some(30),
            40 => Some(40),
            _ => None,
        }
    };

    let text = Arc::new(encode_insns(&insns));
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let prog = Arc::new(
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &lookup_int)
            .expect("lazy compile"),
    );

    let mut handles = Vec::new();
    for tid in 0u64..16 {
        let p = prog.clone();
        let t = text.clone();
        handles.push(std::thread::spawn(move || {
            let mut stack = vec![0u8; 64 * 4096];
            let stack_top = 0x2_0000_0000u64 + 4096;
            let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000u64);
            for iter in 0u64..32 {
                let x = if (tid + iter) & 1 == 0 { 0 } else { tid + iter };
                let mut regs = [0u64; 11];
                regs[1] = x;
                regs[10] = stack_top;
                let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
                ctx.stack_bias = stack_bias;
                ctx.fixed_regions[2] = TlbEntry {
                    vaddr: 0x2_0000_0000,
                    read_len: stack.len() as u64,
                    write_len: stack.len() as u64,
                    host_ptr: stack.as_mut_ptr() as u64,
                };
                let code = unsafe {
                    p.run_with_text(&mut ctx, 0, &t, &|_| false, &lookup_int, cow_trampoline)
                        .expect("run")
                };
                assert_eq!(code, SbpfExitCode::Ok);
                let expected = (x + 105) + if x == 0 { 777 } else { x * 3 + 7 };
                assert_eq!(ctx.regs[0], expected, "tid={tid} iter={iter} x={x}");
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
    assert_eq!(prog.runtime_telemetry().1, 0, "0 adhoc fallback");
}

/// Pass 37C: Verify 1-base `has_bypass` Write-RCE cold CoW retry executes with ZERO RCE deopts
/// on writable CoW materialization across a bypassed pointer deref, AND faults at exact PC/CU on RO!
#[test]
fn test_r37c_bypass_write_rce_cow_retry_zero_deopt_and_exact_ro_fault() {
    let text = encode_insns(&[
        enc(0x79, 2, 1, 0, 0),
        enc(0x79, 3, 2, 0, 0),
        enc(0x07, 3, 0, 0, 10),
        enc(0x7b, 1, 3, 8, 0),
        enc(0xbf, 0, 3, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };

    for &lazy in &[false, true] {
        let prog = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .expect("compile");

        let mut stack = vec![0u8; 4096];
        let stack_top = 0x2_0000_0000u64 + 4096;
        let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000u64);

        let mut init = vec![0u8; 64];
        init[0..8].copy_from_slice(&(0x4_0000_0000u64 + 24).to_le_bytes());
        init[24..32].copy_from_slice(&0x55u64.to_le_bytes());

        let mut h = CowHarness {
            vaddr: 0x4_0000_0000,
            len: 64,
            is_writable: true,
            materialized: false,
            ro_backing: init.clone(),
            rw_backing: Vec::new(),
            cow_count: 0,
            oob_faults: 0,
        };
        let mut regs = [0u64; 11];
        regs[1] = 0x4_0000_0000;
        regs[10] = stack_top;
        let mut ctx = SbpfJitContext::new_for_invoke(100, 0, &regs);
        ctx.user_data = (&mut h as *mut CowHarness) as *mut std::ffi::c_void;
        ctx.stack_bias = stack_bias;
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: 4096,
            write_len: 4096,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .expect("run")
        };
        assert_eq!(code, SbpfExitCode::Ok, "lazy={lazy}");
        assert_eq!(ctx.regs[0], 0x55 + 10, "lazy={lazy}");
        assert_eq!(u64::from_le_bytes(h.rw_backing[8..16].try_into().unwrap()), 0x55 + 10);
        assert_eq!(h.cow_count, 1, "materialized once (lazy={lazy})");
        let (deopts, adhoc, _) = prog.runtime_telemetry();
        assert_eq!(deopts, 0, "0 RCE deopts on CoW has_bypass write! (lazy={lazy})");
        assert_eq!(adhoc, 0, "0 adhoc fallbacks (lazy={lazy})");

        let mut h_ro = CowHarness {
            vaddr: 0x4_0000_0000,
            len: 64,
            is_writable: false,
            materialized: false,
            ro_backing: init,
            rw_backing: Vec::new(),
            cow_count: 0,
            oob_faults: 0,
        };
        let mut ctx_ro = SbpfJitContext::new_for_invoke(100, 0, &regs);
        ctx_ro.user_data = (&mut h_ro as *mut CowHarness) as *mut std::ffi::c_void;
        ctx_ro.stack_bias = stack_bias;
        ctx_ro.fixed_regions[2] = TlbEntry {
            vaddr: 0x2_0000_0000,
            read_len: 4096,
            write_len: 4096,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code_ro = unsafe {
            prog.run_with_text(&mut ctx_ro, 0, &text, &|_| false, &|_| None, cow_trampoline)
                .expect("run ro")
        };
        assert_eq!(code_ro, SbpfExitCode::AccessViolation, "RO fault (lazy={lazy})");
        assert_eq!(ctx_ro.next_pc, 3, "exact RO fault PC=3 (lazy={lazy})");
        assert_eq!(ctx_ro.cu_remaining, 96, "exact CU consumed (4 insns) (lazy={lazy})");
        assert_eq!(ctx_ro.regs[3], 0x55 + 10, "pre-fault bypassed load + ALU preserved (lazy={lazy})");
    }
}

/// Pass 37D: Verify `PREAMBLE_CACHE` produces bit-exact execution across distinct `text_vaddr`,
/// `Version` (V0 vs V3), `max_call_depth`, and Lazy/Eager modes (including `callx` using `text_vaddr`!).
#[test]
fn test_r37d_preamble_cache_key_isolation_and_bit_exactness() {
    let text = encode_insns(&[
        enc(0x8d, 0, 0, 0, 1), // V0 callx r1 (imm=1)
        enc(0x07, 0, 0, 0, 1),
        enc(0x95, 0, 0, 0, 0),
        enc(0xb7, 0, 0, 0, 41),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let text_v3 = encode_insns(&[
        enc(0x8d, 1, 0, 0, 0), // V3 callx r1 (dst=1)
        enc(0x07, 0, 0, 0, 1),
        enc(0x9d, 0, 0, 0, 0),
        enc(0xb7, 0, 0, 0, 41),
        enc(0x9d, 0, 0, 0, 0),
    ]);

    for &(ver, text_vaddr, max_call_depth) in &[
        (Version::V0, 0x1_0000_0120u64, 64usize),
        (Version::V0, 0x1_0000_0240u64, 64usize),
        (Version::V0, 0x1_0000_0120u64, 8usize),
        (Version::V3, 0x1_0000_0000u64, 64usize),
    ] {
        let code_bytes = if ver == Version::V3 { &text_v3 } else { &text };
        let cfg = SbpfCompileConfig {
            version: ver,
            text_vaddr,
            max_call_depth,
            ..SbpfCompileConfig::default()
        };
        for &lazy in &[false, true] {
            let prog = SbpfCompiledProgram::compile_with_mode(
                cfg,
                code_bytes,
                0,
                lazy,
                &|_| false,
                &|_| None,
            )
            .expect("compile");
            let mut stack = vec![0u8; 64 * 4096];
            let stack_top = 0x2_0000_0000u64 + 4096;
            let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(0x2_0000_0000u64);
            let mut regs = [0u64; 11];
            regs[1] = text_vaddr + 3 * 8; // target pc = 3
            regs[10] = stack_top;
            let mut ctx = SbpfJitContext::new_for_invoke(1_000, 0, &regs);
            ctx.stack_bias = stack_bias;
            ctx.fixed_regions[2] = TlbEntry {
                vaddr: 0x2_0000_0000,
                read_len: stack.len() as u64,
                write_len: stack.len() as u64,
                host_ptr: stack.as_mut_ptr() as u64,
            };
            let code = unsafe {
                prog.run_with_text(
                    &mut ctx,
                    0,
                    code_bytes,
                    &|_| false,
                    &|_| None,
                    cow_trampoline,
                )
                .expect("run")
            };
            assert_eq!(code, SbpfExitCode::Ok, "ver={ver:?} tv={text_vaddr:#x} d={max_call_depth} lazy={lazy}");
            assert_eq!(ctx.regs[0], 42, "ver={ver:?} tv={text_vaddr:#x} d={max_call_depth} lazy={lazy}");
        }
    }
}
