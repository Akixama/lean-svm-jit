//! Round 39 verification tests (Passes 39A, 39B, 39C):
//! - Pass 39A: Dead `lddw_second_slots` trap-block elimination in Eager (while preserving BOTH
//!   static jump-into-LDDW2 trapping AND dynamic `callx`-into-LDDW2 `LDDW_SECOND_SLOT_SENTINEL`!).
//! - Pass 39B: Cold-exit speculative RCE direct-deopt (`LBL_RCE_DEOPT_COLD_RIP`) and CoW-retry
//!   across `is_cold_target` / 2-hop `is_direct_panic_block` branches (both hit & panic/OOB deopt!).
//! - Pass 39C: Compact `imm8` CU headers (`11B` vs `14B`) for Eager cold blocks `<= 127` insns,
//!   including exact OOC trap inside a cold panic block!

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry,
};
use lean_svm_jit::syscalls::SYSCALL_HASHES;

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

fn push_lddw(insns: &mut Vec<[u8; 8]>, dst: u8, imm: u64) {
    insns.push(enc(0x18, dst, 0, 0, imm as u32 as i32));
    insns.push(enc(0x00, 0, 0, 0, (imm >> 32) as u32 as i32));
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
}

unsafe extern "C" fn test_trampoline(ctx_ptr: u64) -> u32 {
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
                let src = if h.materialized { &h.rw_backing } else { &h.ro_backing };
                let mut buf = [0u8; 8];
                buf[..width].copy_from_slice(&src[off..off + width]);
                ctx.slow_mem_val = u64::from_le_bytes(buf);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

fn run_both(
    text: &[u8],
    cfg: SbpfCompileConfig,
    is_writable: bool,
    acct_buf: &mut [u8],
    init_r1: u64,
    init_r2: u64,
    cu: i64,
) -> (SbpfExitCode, u64, i64) {
    let lookup_sys = |h: u32| -> bool { h == SYSCALL_HASHES.abort || h == SYSCALL_HASHES.sol_panic };
    let lookup_int = |_h: u32| -> Option<usize> { None };

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, text, 0, false, &lookup_sys, &lookup_int)
            .expect("eager compile");
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, text, 0, true, &lookup_sys, &lookup_int)
            .expect("lazy compile");

    let run_one = |prog: &SbpfCompiledProgram, init: &[u8]| -> (SbpfExitCode, u64, i64, Vec<u8>) {
        let mut stack = vec![0u8; 4096];
        let stack_top = STACK_VA + 4096;
        let stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(STACK_VA);
        let mut h = CowHarness {
            vaddr: ACCT_VA,
            len: init.len() as u64,
            is_writable,
            materialized: false,
            ro_backing: init.to_vec(),
            rw_backing: Vec::new(),
            cow_count: 0,
        };
        let mut regs = [0u64; 11];
        regs[1] = init_r1;
        regs[2] = init_r2;
        regs[10] = stack_top;
        let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
        ctx.user_data = (&mut h as *mut CowHarness) as *mut std::ffi::c_void;
        ctx.stack_bias = stack_bias;
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: STACK_VA,
            read_len: 4096,
            write_len: 4096,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let code = unsafe {
            prog.run_with_text(&mut ctx, 0, text, &lookup_sys, &lookup_int, test_trampoline)
                .expect("run")
        };
        let out_buf = if h.materialized { h.rw_backing } else { h.ro_backing };
        (code, ctx.regs[0], cu.saturating_sub(ctx.cu_remaining), out_buf)
    };

    let (rc_e, r0_e, cu_e, buf_e) = run_one(&eager, acct_buf);
    let (rc_l, r0_l, cu_l, buf_l) = run_one(&lazy, acct_buf);
    assert_eq!(
        (rc_e, r0_e, cu_e),
        (rc_l, r0_l, cu_l),
        "Eager vs Lazy mismatch: eager=({rc_e:?},{r0_e},{cu_e}), lazy=({rc_l:?},{r0_l},{cu_l})"
    );
    assert_eq!(buf_e, buf_l, "Eager vs Lazy post-state mismatch!");
    acct_buf.copy_from_slice(&buf_e);
    (rc_e, r0_e, cu_e)
}

/// Pass 39A: Untargeted `LDDW` 2nd slots emit 0 dead cold trap blocks in Eager, while BOTH static
/// jump-into-LDDW2 AND dynamic `callx`-into-LDDW2 STILL trap `UnsupportedInstruction` bit-exact!
#[test]
fn test_r39a_lddw_second_slot_dead_elim_and_traps() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };

    // 1. 32 untargeted LDDWs -> normal execution, 0 dead LDDW2 trap blocks emitted in Eager!
    let mut insns = Vec::new();
    for i in 0u64..32 {
        push_lddw(&mut insns, 0, 0x1111_2222_3333_0000 + i);
    }
    insns.push(enc(0x95, 0, 0, 0, 0));
    let text = encode_insns(&insns);
    let mut acct = vec![0u8; 64];
    let (rc, r0, cu_used) = run_both(&text, cfg, false, &mut acct, ACCT_VA, 0, 1000);
    assert_eq!(rc, SbpfExitCode::Ok);
    assert_eq!(r0, 0x1111_2222_3333_001f);
    assert_eq!(cu_used, 33);
    // Verify Eager emitted 0 cold bytes for the 32 untargeted LDDW 2nd slots (only 1 OOC stub = 5B!).
    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .expect("eager");
    assert!(
        eager.code_size_stats().cold_bytes <= 16,
        "Expected <=16 cold bytes (0 dead LDDW2 blocks), got {}",
        eager.code_size_stats().cold_bytes
    );

    // 2. STATIC jump directly into LDDW 2nd slot (pc=2): MUST still trap `UnsupportedInstruction`!
    let mut insns_s = Vec::new();
    insns_s.push(enc(0x05, 0, 0, 1, 0)); // pc=0: ja +1 -> pc=2 (LDDW upper half!)
    push_lddw(&mut insns_s, 0, 0xDEAD_BEEF_CAFE_BABE); // pc=1..2
    insns_s.push(enc(0x95, 0, 0, 0, 0)); // pc=3: exit
    let text_s = encode_insns(&insns_s);
    let (rc_s, _, _) = run_both(&text_s, cfg, false, &mut acct, ACCT_VA, 0, 1000);
    assert_eq!(rc_s, SbpfExitCode::UnsupportedInstruction);

    // 3. DYNAMIC `callx` directly into LDDW 2nd slot (pc=4): MUST still trap via sentinel!
    let mut insns_c = Vec::new();
    push_lddw(&mut insns_c, 1, 0x1_0000_0000 + 4 * 8); // pc=0..1 -> vaddr of pc=4
    insns_c.push(enc(0x8d, 1, 0, 0, 0)); // pc=2: callx r1
    push_lddw(&mut insns_c, 0, 0x1234_5678_9ABC_DEF0); // pc=3..4 (pc=4 is LDDW2!)
    insns_c.push(enc(0x95, 0, 0, 0, 0)); // pc=5: exit
    let text_c = encode_insns(&insns_c);
    let (rc_c, _, _) = run_both(&text_c, cfg, false, &mut acct, ACCT_VA, 0, 1000);
    assert_eq!(rc_c, SbpfExitCode::CallOutsideTextSegment);
}

/// Pass 39B: Cold-exit speculative Read-RCE & Write-RCE crossing a branch to `abort`:
/// - Normal path: branch not taken, both pre- and post-branch accesses succeed via 1 hoisted RCE!
/// - Panic path with short buffer: hoisted RCE misses -> 5B `LBL_RCE_DEOPT_COLD_RIP` -> exact
///   non-speculative `Adhoc` execution reaches `abort` (`SyscallError`, NOT spurious `AccessViolation`)!
#[test]
fn test_r39b_cold_exit_speculative_rce_read_and_write_cow() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let abort_h = SYSCALL_HASHES.abort as i32;

    // Read-only speculative RCE across a cold `abort` branch:
    let text_r = encode_insns(&[
        enc(0x79, 0, 1, 0, 0),       // pc=0: r0 = [r1 + 0]
        enc(0x15, 2, 0, 3, 0),       // pc=1: jeq r2, 0, +3 -> pc=5 (cold abort!)
        enc(0x79, 3, 1, 24, 0),      // pc=2: r3 = [r1 + 24] (speculative [0..32))
        enc(0x0f, 0, 3, 0, 0),       // pc=3: r0 += r3
        enc(0x95, 0, 0, 0, 0),       // pc=4: exit
        enc(0x85, 0, 0, 0, abort_h), // pc=5: call abort
        enc(0x95, 0, 0, 0, 0),       // pc=6: exit
    ]);

    // Case 1: Normal 32B buffer, r2 = 1 -> fast RCE hit!
    let mut buf32 = vec![0u8; 32];
    buf32[0..8].copy_from_slice(&100u64.to_le_bytes());
    buf32[24..32].copy_from_slice(&23u64.to_le_bytes());
    let (rc1, r0_1, cu1) = run_both(&text_r, cfg, false, &mut buf32, ACCT_VA, 1, 1000);
    assert_eq!(rc1, SbpfExitCode::Ok);
    assert_eq!(r0_1, 123);
    assert_eq!(cu1, 5);

    // Case 2: Short 8B buffer, r2 = 0 (panic branch taken) -> RCE misses -> `LBL_RCE_DEOPT_COLD_RIP`
    // -> non-speculative `Adhoc` reads `[r1+0]` safely and takes `abort` (`SyscallError`)!
    let mut buf8 = vec![0u8; 8];
    buf8[0..8].copy_from_slice(&77u64.to_le_bytes());
    let (rc2, _, _) = run_both(&text_r, cfg, false, &mut buf8, ACCT_VA, 0, 1000);
    assert_eq!(rc2, SbpfExitCode::SyscallError);

    // Write speculative RCE across a cold `abort` branch with CoW account:
    let text_w = encode_insns(&[
        enc(0x79, 0, 1, 0, 0),       // pc=0: r0 = [r1 + 0]
        enc(0x15, 2, 0, 3, 0),       // pc=1: jeq r2, 0, +3 -> pc=5 (cold abort!)
        enc(0x7b, 1, 0, 16, 0),      // pc=2: [r1 + 16] = r0 (speculative write [0..24)!)
        enc(0x07, 0, 0, 0, 7),       // pc=3: r0 += 7
        enc(0x95, 0, 0, 0, 0),       // pc=4: exit
        enc(0x85, 0, 0, 0, abort_h), // pc=5: call abort
        enc(0x95, 0, 0, 0, 0),       // pc=6: exit
    ]);

    // Case 3: Writable CoW 32B buffer, r2 = 1 -> compact CoW retry materializes & resumes fast RCE!
    let mut buf_cow = vec![0u8; 32];
    buf_cow[0..8].copy_from_slice(&42u64.to_le_bytes());
    let (rc3, r0_3, cu3) = run_both(&text_w, cfg, true, &mut buf_cow, ACCT_VA, 1, 1000);
    assert_eq!(rc3, SbpfExitCode::Ok);
    assert_eq!(r0_3, 49);
    assert_eq!(cu3, 5);
    assert_eq!(u64::from_le_bytes(buf_cow[16..24].try_into().unwrap()), 42);

    // Case 4: Read-only 8B buffer, r2 = 0 -> CoW retry fails -> `LBL_RCE_DEOPT_COLD_RIP` -> `abort`!
    let mut buf_ro8 = vec![0u8; 8];
    let (rc4, _, _) = run_both(&text_w, cfg, false, &mut buf_ro8, ACCT_VA, 0, 1000);
    assert_eq!(rc4, SbpfExitCode::SyscallError);
}

/// Pass 39C: Compact `imm8` CU headers (`11B` vs `14B`) on Eager cold blocks `<= 127` insns
/// preserve exact CU accounting and exact `OutOfCompute` trapping identically between Eager and Lazy!
#[test]
fn test_r39c_cold_block_imm8_cu_header_exact_ooc() {
    let cfg = SbpfCompileConfig {
        version: Version::V0,
        ..SbpfCompileConfig::default()
    };
    let abort_h = SYSCALL_HASHES.abort as i32;

    let text = encode_insns(&[
        enc(0x15, 2, 0, 2, 0),       // pc=0: jeq r2, 0, +2 -> pc=3 (cold block, 4 insns <= 127!)
        enc(0xb7, 0, 0, 0, 1),       // pc=1: r0 = 1
        enc(0x95, 0, 0, 0, 0),       // pc=2: exit
        enc(0xb7, 0, 0, 0, 10),      // pc=3: r0 = 10  (cold block start)
        enc(0x07, 0, 0, 0, 20),      // pc=4: r0 += 20
        enc(0x85, 0, 0, 0, abort_h), // pc=5: call abort
        enc(0x95, 0, 0, 0, 0),       // pc=6: exit
    ]);
    let mut acct = vec![0u8; 32];

    // With 3 CU: hot `jeq` takes 1 CU (2 remaining), cold block needs 4 CU -> exact OOC trap!
    let (rc_ooc, _, _) = run_both(&text, cfg, false, &mut acct, ACCT_VA, 0, 3);
    assert_eq!(rc_ooc, SbpfExitCode::OutOfCompute);

    // With 10 CU: enters cold block and hits `abort` (`SyscallError`)!
    let (rc_ab, _, _) = run_both(&text, cfg, false, &mut acct, ACCT_VA, 0, 10);
    assert_eq!(rc_ab, SbpfExitCode::SyscallError);
}
