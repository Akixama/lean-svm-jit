//! Round 21 Production Mainnet Optimization Regression & Parity Suite:
//!
//! 1. **Pass 21A (`r21a_sbpf_v2_r10_rce_1base_2base_and_oob`)**:
//!    sBPF v2 (`manual_stack_frame_bump == true`, `!use_host_r10`) `r10` RCE coalescing:
//!    - 1-base `[r10 + off]` mixed store/load cluster (1/2/4/8B, positive & negative offsets)
//!    - 2-base `[r1 + off]` + `[r10 + off]` mixed window
//!    - `add64 r10, -64` mid-block cleanly breaking the RCE window and shifting stack frame
//!    - Exact OOB `AccessViolation` fallback when `[r10 + off]` crosses the stack boundary
//!    - Both Eager & Lazy with `validate_on_compile: true` + Lean 4 CLI artifact validation!
//!
//! 2. **Pass 21B (`r21b_extended_specialized_rce_spans_rcx_preserved`)**:
//!    All 6 newly specialized `Rcx`-preserving RCE helpers (`span_m1 ∈ {11, 47, 55, 63, 71, 87}`):
//!    - Read-only (`LBL_RCE_R_*`) and Read-Write (`LBL_RCE_W_*`) windows sandwiched between
//!      `[r10 - 8]` stack accesses to verify `Rcx = host_r10` preservation
//!    - Exact OOB fallback when `[base + span - 1]` exceeds region length by 1 byte
//!    - Verifies the exact specialized `RCE_{R,W}_*` helper is called (not generic `RCE_RESOLVE_*`)!
//!
//! 3. **Pass 21C (`r21c_lazy_callx_lddw_second_slot_and_0x18_upper_imm`)**:
//!    O(1) backward `0x18`-parity `LDDW` second-slot detection + lazy-on-`callx` sentinel marking:
//!    - Adversarial `LDDW` whose second slot has opcode byte `0x18` (run lengths 0, 1, 2, 3, 4)
//!    - Multi-batch Lazy execution where Batch 1 has NO `callx` and Batch 2 executes `callx`
//!      targeting an `LDDW` second slot from Batch 1 (trapping `CallOutsideTextSegment`) AND
//!      targeting `pc + 2` after an `0x18`-upper-imm `LDDW` (succeeding!)

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, tlb_bucket,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const A1: u64 = 0x4_0000_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn cfg_for(version: Version) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    }
}

fn stack_len(cfg: SbpfCompileConfig) -> usize {
    cfg.stack_frame_size * cfg.max_call_depth
}

fn make_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    a1: &mut [u8],
) -> SbpfJitContext {
    let stack_r10 = if cfg.version.manual_stack_frame_bump() {
        MM_STACK_START + stack.len() as u64
    } else {
        MM_STACK_START + cfg.stack_frame_size as u64
    };
    regs[10] = stack_r10;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    if !a1.is_empty() {
        ctx.tlb[tlb_bucket(A1)] = TlbEntry {
            vaddr: A1,
            read_len: a1.len() as u64,
            write_len: a1.len() as u64,
            host_ptr: a1.as_mut_ptr() as u64,
        };
    }
    ctx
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

/// Pass 21A: sBPF v2 (`manual_stack_frame_bump == true`, `!use_host_r10`) `r10` RCE coalescing:
/// 1-base `[r10+off]`, 2-base `[r1+off]` + `[r10+off]`, `add64 r10, -64` window break, and OOB trap.
#[test]
fn r21a_sbpf_v2_r10_rce_1base_2base_and_oob() {
    let cfg = cfg_for(Version::V2);
    // In sBPF v2 (`move_mem_classes() == true`):
    //   0x2c = LDX B1, 0x3c = LDX B2, 0x8c = LDX B4, 0x9c = LDX B8
    //   0x2f = STX B1, 0x3f = STX B2, 0x8f = STX B4, 0x9f = STX B8
    //   0x27 = STIMM B1, 0x37 = STIMM B2, 0x87 = STIMM B4, 0x97 = STIMM B8
    //   0x95 = EXIT
    // Note: in v2, `r10` starts at top of stack (`MM_STACK_START + stack.len()`).
    let text = pack(&[
        // 1. Allocate 64B stack frame: `add64 r10, -64`
        enc(0x07, 10, 0, 0, -64),
        // 2. 1-base `[r10 + off]` RCE cluster (writes & reads across [r10+0..r10+32))
        enc(0x9f, 10, 1, 0, 0),    // *(u64*)(r10 + 0) = r1
        enc(0x9f, 10, 2, 8, 0),    // *(u64*)(r10 + 8) = r2
        enc(0x87, 10, 0, 16, 0x1234_5678), // *(u32*)(r10 + 16) = 0x12345678
        enc(0x27, 10, 0, 20, 0x5A),        // *(u8*)(r10 + 20) = 0x5A
        enc(0x9c, 3, 10, 0, 0),    // r3 = *(u64*)(r10 + 0)
        enc(0x9c, 4, 10, 8, 0),    // r4 = *(u64*)(r10 + 8)
        enc(0x8c, 5, 10, 16, 0),   // r5 = *(u32*)(r10 + 16)
        enc(0x2c, 6, 10, 20, 0),   // r6 = *(u8*)(r10 + 20)
        // 3. `add64 r10, -64` MUST break the RCE window cleanly!
        enc(0x07, 10, 0, 0, -64),
        // 4. 2-base RCE cluster mixing `[r7 + off]` (A1) and `[r10 + off]`!
        enc(0x9c, 8, 7, 0, 0),     // r8 = *(u64*)(r7 + 0)
        enc(0x9f, 10, 8, 0, 0),    // *(u64*)(r10 + 0) = r8
        enc(0x9c, 9, 7, 8, 0),     // r9 = *(u64*)(r7 + 8)
        enc(0x9f, 10, 9, 8, 0),    // *(u64*)(r10 + 8) = r9
        enc(0x9c, 0, 10, 0, 0),    // r0 = *(u64*)(r10 + 0)
        enc(0x0f, 0, 9, 0, 0),     // r0 += r9
        enc(0x0f, 0, 3, 0, 0),     // r0 += r3
        enc(0x0f, 0, 4, 0, 0),     // r0 += r4
        enc(0x0f, 0, 5, 0, 0),     // r0 += r5
        enc(0x0f, 0, 6, 0, 0),     // r0 += r6
        // Verify previous frame at `[r10 + 64]` is still intact!
        enc(0x9c, 8, 10, 64, 0),   // r8 = *(u64*)(r10 + 64) == original r1
        enc(0x0f, 0, 8, 0, 0),     // r0 += r8
        enc(0x07, 10, 0, 0, 128),  // restore r10
        enc(0x95, 0, 0, 0, 0),     // exit
    ]);

    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
        .expect("v2 eager compile + runtime validation");
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None)
        .expect("v2 lazy compile");

    let mut a1 = vec![0u8; 64];
    a1[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    a1[8..16].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    let mut regs = [0u64; 11];
    regs[1] = 0x1000_0000_0000_0001;
    regs[2] = 0x2000_0000_0000_0002;
    regs[7] = A1;

    let expected_r0 = 0x1111_2222_3333_4444u64
        .wrapping_add(0x0102_0304_0506_0708)
        .wrapping_add(regs[1])
        .wrapping_add(regs[2])
        .wrapping_add(0x1234_5678)
        .wrapping_add(0x5A)
        .wrapping_add(regs[1]);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut a1_e = a1.clone();
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut a1_e);
    let helper_by_off: std::collections::HashMap<usize, &'static str> = eager
        .debug_helper_offsets()
        .into_iter()
        .map(|(n, o)| (o as usize, n))
        .collect();
    let mut helper_calls: std::collections::HashMap<&'static str, u64> =
        std::collections::HashMap::new();
    let (rc_e, _) = unsafe {
        eager
            .run_with_text_profiled(
                &mut ctx_e,
                0,
                &text,
                &|_| false,
                &|_| None,
                fail_on_miss_trampoline,
                |off, _| {
                    if let Some(&name) = helper_by_off.get(&off) {
                        *helper_calls.entry(name).or_insert(0) += 1;
                    }
                },
            )
            .unwrap()
    };
    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(ctx_e.regs[0], expected_r0);
    assert_eq!(ctx_e.cu_remaining, 10_000 - 24);
    assert_eq!(ctx_e.regs[10], MM_STACK_START + stack_e.len() as u64);

    // Confirm `[r10 + off]` was ACTUALLY coalesced via RCE (0 individual `MEM_*` calls!).
    let mem_calls: u64 = [
        "MEM_R_1", "MEM_R_2", "MEM_R_4", "MEM_R_8", "MEM_W_1", "MEM_W_2", "MEM_W_4", "MEM_W_8",
    ]
    .iter()
    .map(|k| *helper_calls.get(k).unwrap_or(&0))
    .sum();
    assert_eq!(
        mem_calls, 0,
        "Pass 21A expected 0 individual LBL_MEM_* calls on v2 r10 RCE clusters, got {mem_calls} ({:?})",
        helper_calls
    );

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut a1_l = a1.clone();
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut a1_l);
    let rc_l = unsafe {
        lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
            .unwrap()
    };
    assert_eq!(rc_l, SbpfExitCode::Ok);
    assert_eq!(ctx_l.regs[0], expected_r0);
    assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining);
    assert_eq!(ctx_l.regs[10], ctx_e.regs[10]);

    // OOB check: second `[r10 + off]` access crosses top of stack (`[r10 + 0]` is OOB when `r10 == top`!).
    let text_oob = pack(&[
        enc(0x9f, 10, 1, -8, 0), // pc 0: in-bounds *(u64*)(r10 - 8) = r1
        enc(0x9c, 0, 10, 0, 0),  // pc 1: OOB *(u64*)(r10 + 0) -> AccessViolation!
        enc(0x95, 0, 0, 0, 0),   // pc 2: exit
    ]);
    let eager_oob =
        SbpfCompiledProgram::compile_with_mode(cfg, &text_oob, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy_oob =
        SbpfCompiledProgram::compile_with_mode(cfg, &text_oob, 0, true, &|_| false, &|_| None)
            .unwrap();

    let mut se = vec![0u8; stack_len(cfg)];
    let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &mut []);
    let rce = unsafe {
        eager_oob
            .run_with_text(&mut ce, 0, &text_oob, &|_| false, &|_| None, fail_on_miss_trampoline)
            .unwrap()
    };
    assert_eq!(rce, SbpfExitCode::AccessViolation);
    assert_eq!(ce.next_pc, 1);
    assert_eq!(ce.cu_remaining, 998);

    let mut sl = vec![0u8; stack_len(cfg)];
    let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut []);
    let rcl = unsafe {
        lazy_oob
            .run_with_text(&mut cl, 0, &text_oob, &|_| false, &|_| None, fail_on_miss_trampoline)
            .unwrap()
    };
    assert_eq!(rcl, SbpfExitCode::AccessViolation);
    assert_eq!(cl.next_pc, 1);
    assert_eq!(cl.cu_remaining, 998);
}

/// Pass 21B: All 6 newly specialized `Rcx`-preserving RCE helpers (`span_m1 ∈ {11, 47, 55, 63, 71, 87}`)
/// in BOTH read-only (`RCE_R_*`) and read-write (`RCE_W_*`) modes, verifying exact results,
/// `Rcx = host_r10` preservation, helper dispatch, and 1-byte-short OOB rejection.
#[test]
fn r21b_extended_specialized_rce_spans_rcx_preserved() {
    let cfg = cfg_for(Version::V0);
    for &span_m1 in &[11u32, 47, 55, 63, 71, 87] {
        let span = (span_m1 + 1) as usize;
        // High offset for final 4B (if span_m1 == 11) or 8B access so total span == span_m1 + 1!
        let (hi_ld_opc, hi_st_opc, hi_off) = if span_m1 == 11 {
            (0x61u8, 0x63u8, 8i16) // 4B at +8 -> [0, 12) => span_m1 = 11
        } else {
            (0x79u8, 0x7bu8, (span - 8) as i16) // 8B at +(span-8) -> [0, span) => span_m1
        };

        for &is_write in &[false, true] {
            let text = if is_write {
                pack(&[
                    enc(0x7b, 10, 2, -8, 0),    // *(u64*)(r10 - 8) = r2  (primes Rcx = host_r10!)
                    enc(0x7b, 1, 3, 0, 0),      // *(u64*)(r1 + 0) = r3
                    enc(hi_st_opc, 1, 4, hi_off, 0), // *(u32/u64*)(r1 + hi_off) = r4
                    enc(0x79, 5, 1, 0, 0),      // r5 = *(u64*)(r1 + 0)
                    enc(hi_ld_opc, 6, 1, hi_off, 0), // r6 = *(u32/u64*)(r1 + hi_off)
                    enc(0x79, 0, 10, -8, 0),    // r0 = *(u64*)(r10 - 8) (uses preserved Rcx!)
                    enc(0x0f, 0, 5, 0, 0),      // r0 += r5
                    enc(0x0f, 0, 6, 0, 0),      // r0 += r6
                    enc(0x95, 0, 0, 0, 0),      // exit
                ])
            } else {
                pack(&[
                    enc(0x7b, 10, 2, -8, 0),    // *(u64*)(r10 - 8) = r2  (primes Rcx = host_r10!)
                    enc(0x79, 5, 1, 0, 0),      // r5 = *(u64*)(r1 + 0)
                    enc(hi_ld_opc, 6, 1, hi_off, 0), // r6 = *(u32/u64*)(r1 + hi_off)
                    enc(0x79, 0, 10, -8, 0),    // r0 = *(u64*)(r10 - 8) (uses preserved Rcx!)
                    enc(0x0f, 0, 5, 0, 0),      // r0 += r5
                    enc(0x0f, 0, 6, 0, 0),      // r0 += r6
                    enc(0x95, 0, 0, 0, 0),      // exit
                ])
            };

            let eager = SbpfCompiledProgram::compile_with_mode(
                cfg, &text, 0, false, &|_| false, &|_| None,
            )
            .unwrap();
            let lazy = SbpfCompiledProgram::compile_with_mode(
                cfg, &text, 0, true, &|_| false, &|_| None,
            )
            .unwrap();

            let mut a1 = vec![0u8; span];
            a1[0..8].copy_from_slice(&0xAAA0_0000_0000_0001u64.to_le_bytes());
            if span_m1 == 11 {
                a1[8..12].copy_from_slice(&0x1234_5678u32.to_le_bytes());
            } else {
                a1[span - 8..span].copy_from_slice(&0xBBB0_0000_0000_0002u64.to_le_bytes());
            }

            let mut regs = [0u64; 11];
            regs[1] = A1;
            regs[2] = 0x5555_6666_7777_8888;
            regs[3] = 0x1111_2222_3333_4444;
            regs[4] = 0x0000_0000_2233_4455;

            let expected_r0 = if is_write {
                regs[2].wrapping_add(regs[3]).wrapping_add(if span_m1 == 11 {
                    regs[4] & 0xFFFF_FFFF
                } else {
                    regs[4]
                })
            } else {
                regs[2]
                    .wrapping_add(0xAAA0_0000_0000_0001)
                    .wrapping_add(if span_m1 == 11 {
                        0x1234_5678
                    } else {
                        0xBBB0_0000_0000_0002
                    })
            };

            let mut stack_e = vec![0u8; stack_len(cfg)];
            let mut a1_e = a1.clone();
            let mut ctx_e = make_ctx(cfg, 1_000, regs, &mut stack_e, &mut a1_e);
            let helper_by_off: std::collections::HashMap<usize, &'static str> = eager
                .debug_helper_offsets()
                .into_iter()
                .map(|(n, o)| (o as usize, n))
                .collect();
            let mut helper_calls: std::collections::HashMap<&'static str, u64> =
                std::collections::HashMap::new();
            let (rc_e, _) = unsafe {
                eager
                    .run_with_text_profiled(
                        &mut ctx_e,
                        0,
                        &text,
                        &|_| false,
                        &|_| None,
                        fail_on_miss_trampoline,
                        |off, _| {
                            if let Some(&name) = helper_by_off.get(&off) {
                                *helper_calls.entry(name).or_insert(0) += 1;
                            }
                        },
                    )
                    .unwrap()
            };
            assert_eq!(rc_e, SbpfExitCode::Ok, "span_m1={span_m1} is_write={is_write}");
            assert_eq!(ctx_e.regs[0], expected_r0, "span_m1={span_m1} is_write={is_write}");

            let helper_name = format!("RCE_{}_{}", if is_write { "W" } else { "R" }, span_m1);
            assert_eq!(
                *helper_calls.get(helper_name.as_str()).unwrap_or(&0),
                1,
                "Expected specialized helper {helper_name} to be called once, got {:?}",
                helper_calls
            );

            let mut stack_l = vec![0u8; stack_len(cfg)];
            let mut a1_l = a1.clone();
            let mut ctx_l = make_ctx(cfg, 1_000, regs, &mut stack_l, &mut a1_l);
            let rc_l = unsafe {
                lazy.run_with_text(
                    &mut ctx_l,
                    0,
                    &text,
                    &|_| false,
                    &|_| None,
                    fail_on_miss_trampoline,
                )
                .unwrap()
            };
            assert_eq!(rc_l, SbpfExitCode::Ok);
            assert_eq!(ctx_l.regs[0], expected_r0);
            assert_eq!(ctx_l.cu_remaining, ctx_e.cu_remaining);

            // 1-byte-short OOB check: region len = span - 1 MUST trap `AccessViolation`!
            let mut a1_short = vec![0u8; span - 1];
            let mut stack_s = vec![0u8; stack_len(cfg)];
            let mut ctx_s = make_ctx(cfg, 1_000, regs, &mut stack_s, &mut a1_short);
            let rc_s = unsafe {
                eager
                    .run_with_text(
                        &mut ctx_s,
                        0,
                        &text,
                        &|_| false,
                        &|_| None,
                        fail_on_miss_trampoline,
                    )
                    .unwrap()
            };
            assert_eq!(
                rc_s,
                SbpfExitCode::AccessViolation,
                "1-byte-short OOB MUST fault for span_m1={span_m1} is_write={is_write}"
            );
        }
    }
}

/// Pass 21C: O(1) backward `0x18`-parity `LDDW` second-slot detection + lazy-on-`callx`
/// sentinel marking, including adversarial `0x18` upper-imm bytes and deferred Batch 2 `callx`!
#[test]
fn r21c_lazy_callx_lddw_second_slot_and_0x18_upper_imm() {
    let cfg = cfg_for(Version::V0);
    // Program layout:
    //   pc 0: jeq r1, 0, +4 -> pc 5 (Branch 1: Batch 1 follows fallthrough pc 1..4 without `callx`!)
    //   pc 1: lddw r2, ...          (opc = 0x18)
    //   pc 2: upper slot with 0x18! (opc = 0x18 — run18Before(2) == 1 (ODD -> second slot!))
    //   pc 3: mov r0, 42            (opc = 0xb7 — run18Before(3) == 2 (EVEN -> valid insn!))
    //   pc 4: exit
    //   pc 5: callx r3              (Compiled lazily in Batch 2 when r1 == 0!)
    //   pc 6: exit
    //   pc 7: lddw r4, ...          (opc = 0x18)
    //   pc 8: upper slot 0x18       (run=1 -> second slot)
    //   pc 9: lddw r5, ...          (opc = 0x18, run=2 -> valid first slot)
    //   pc 10: upper slot 0x18      (run=3 -> second slot!)
    //   pc 11: mov r0, 99           (run=4 -> valid insn!)
    //   pc 12: exit
    let text = pack(&[
        enc(0x15, 1, 0, 4, 0),    // pc 0: jeq r1, 0, +4 -> pc 5
        enc(0x18, 2, 0, 0, 0x11), // pc 1: LDDW slot 0
        enc(0x18, 0, 0, 0, 0x22), // pc 2: LDDW slot 1 (opcode byte = 0x18!)
        enc(0xb7, 0, 0, 0, 42),   // pc 3: mov r0, 42
        enc(0x95, 0, 0, 0, 0),    // pc 4: exit
        enc(0x8d, 0, 0, 0, 3),    // pc 5: callx r3
        enc(0x95, 0, 0, 0, 0),    // pc 6: exit
        enc(0x18, 4, 0, 0, 0x33), // pc 7: LDDW slot 0
        enc(0x18, 0, 0, 0, 0x44), // pc 8: LDDW slot 1 (0x18)
        enc(0x18, 5, 0, 0, 0x55), // pc 9: LDDW slot 0 (run=2 -> valid!)
        enc(0x18, 0, 0, 0, 0x66), // pc 10: LDDW slot 1 (run=3 -> INVALID!)
        enc(0xb7, 0, 0, 0, 99),   // pc 11: mov r0, 99 (run=4 -> valid!)
        enc(0x95, 0, 0, 0, 0),    // pc 12: exit
    ]);

    let eager =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None)
            .unwrap();
    let lazy =
        SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // First run Lazy with r1 = 1 so Batch 1 executes pc 0..4 (NO `callx` compiled yet!).
    {
        let mut regs = [0u64; 11];
        regs[1] = 1;
        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut []);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rcl, SbpfExitCode::Ok);
        assert_eq!(cl.regs[0], 42);
    }

    // Now test `callx` targets across run lengths 1, 2, 3, 4 on BOTH Eager and the ALREADY-WARMED Lazy!
    let cases: &[(usize, SbpfExitCode, u64)] = &[
        (2, SbpfExitCode::CallOutsideTextSegment, 0),  // run=1 (odd) -> MUST TRAP!
        (3, SbpfExitCode::Ok, 42),                     // run=2 (even) -> MUST SUCCEED!
        (8, SbpfExitCode::CallOutsideTextSegment, 0),  // run=1 (odd) -> MUST TRAP!
        (10, SbpfExitCode::CallOutsideTextSegment, 0), // run=3 (odd) -> MUST TRAP!
        (11, SbpfExitCode::Ok, 99),                    // run=4 (even) -> MUST SUCCEED!
    ];

    for &(target_pc, exp_rc, exp_r0) in cases {
        let mut regs = [0u64; 11];
        regs[1] = 0; // branch to pc 5 (`callx r3`)
        regs[3] = TEXT_VADDR + (target_pc as u64) * 8;

        let mut se = vec![0u8; stack_len(cfg)];
        let mut ce = make_ctx(cfg, 1_000, regs, &mut se, &mut []);
        let rce = unsafe {
            eager
                .run_with_text(&mut ce, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rce, exp_rc, "Eager callx target_pc={target_pc}");
        if exp_rc == SbpfExitCode::Ok {
            assert_eq!(ce.regs[0], exp_r0, "Eager r0 target_pc={target_pc}");
        }

        let mut sl = vec![0u8; stack_len(cfg)];
        let mut cl = make_ctx(cfg, 1_000, regs, &mut sl, &mut []);
        let rcl = unsafe {
            lazy.run_with_text(&mut cl, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline)
                .unwrap()
        };
        assert_eq!(rcl, exp_rc, "Lazy callx target_pc={target_pc}");
        assert_eq!(cl.cu_remaining, ce.cu_remaining, "CU parity target_pc={target_pc}");
        if exp_rc == SbpfExitCode::Ok {
            assert_eq!(cl.regs[0], exp_r0, "Lazy r0 target_pc={target_pc}");
        }
    }
}
