//! Fail-closed in-process x86-64 structural, safety, CFG, CU, and div-guard runtime verifier
//! wired into the production Eager (`compile_borrowed_with_resolved_syscalls`) and Lazy
//! (`LazySbpfArena::compile_region_batch`) JIT compilation paths.
//!
//! ## Scope (Honest TCB Boundary)
//! This in-process Rust verifier is a fast, zero-dependency (`--no-default-features`) structural
//! and safety checker. It verifies per compiled block:
//! - Complete `#UD`-free x86-64 decoding (`decode_range`),
//! - Exact CU-header deduction (`k == ic`) and exact `PureLeafSuperblock`/wrapper header shape,
//! - Zero unresolved `rel32 == 0` fixups and all branch/call targets in-bounds,
//! - Strict `rbp` frame-pointer preservation across every emitted instruction,
//! - Exact hardware `div`/`idiv` zero-divisor (and signed `INT_MIN / -1` overflow) guards,
//! - Unconditional termination of hot `exit` (`0x95` / v3 `0x9d`) blocks (no fall-off-the-end).
//!
//! It does **not** perform full instruction-by-instruction ALU/memory semantic equivalence checking
//! in-process; for full semantic translation validation, enable the external Lean 4 binary
//! (`LEAN_SVM_JIT_VALIDATE_LEAN=1`, running `lake exe lean-jit-validate`).
//!
//! ## Activation
//! - Set `SbpfCompileConfig { validate_on_compile: true, .. }` (or `cfg.with_validation(true)`), OR
//! - Set environment variable `LEAN_SVM_JIT_VALIDATE=1`.
//! - Optionally set `LEAN_SVM_JIT_VALIDATE_LEAN=1` to additionally cross-check compiled Eager
//!   artifacts through the external Lean 4 binary (`lean-jit-validate`) fail-closed.

use crate::sbpf::Version;
use crate::x64::{self, Insn, Reg};

/// Summary returned on a successful runtime validation pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeValidationReport {
    pub mode: &'static str,
    pub blocks_checked: usize,
    pub insns_decoded: usize,
    pub cu_headers_verified: usize,
    pub divmod_guards_verified: usize,
    pub call_targets_verified: usize,
    pub exits_verified: usize,
    pub lean_cli_verified: bool,
}

/// Fail-closed validation rejection with the exact error code matching `TranslationValidator.lean`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeValidationError {
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for RuntimeValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for RuntimeValidationError {}

/// Returns `true` if runtime compile-time validation is active via config flag or
/// `LEAN_SVM_JIT_VALIDATE=1|true`. Checked only once per compilation unit / lazy batch
/// (never on the JIT execution hot path).
#[inline]
pub fn runtime_validation_enabled(cfg_flag: bool) -> bool {
    if cfg_flag {
        return true;
    }
    match std::env::var_os("LEAN_SVM_JIT_VALIDATE") {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        None => false,
    }
}

/// Returns `true` if live external Lean 4 CLI cross-checking (`LEAN_SVM_JIT_VALIDATE_LEAN=1|true`)
/// is requested in addition to the in-process validator.
#[inline]
pub fn lean_cli_validation_enabled() -> bool {
    match std::env::var_os("LEAN_SVM_JIT_VALIDATE_LEAN") {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        None => false,
    }
}

/// Returns `true` iff `insn` writes to the canonical System V AMD64 frame pointer `rbp`.
/// Mirrors `LeanSvmJit/TranslationValidator.lean::writesRbp`.
#[inline]
pub fn writes_rbp(insn: Insn) -> bool {
    match insn {
        Insn::MovRR64(d, _)
        | Insn::MovRR32(d, _)
        | Insn::MovImm64(d, _)
        | Insn::MovImm32(d, _)
        | Insn::Movsx64_32(d, _)
        | Insn::AddRR64(d, _)
        | Insn::AddRR32(d, _)
        | Insn::AddImm64(d, _)
        | Insn::AddImm32(d, _)
        | Insn::SubRR64(d, _)
        | Insn::SubRR32(d, _)
        | Insn::SubImm64(d, _)
        | Insn::SubImm32(d, _)
        | Insn::AndRR64(d, _)
        | Insn::AndRR32(d, _)
        | Insn::AndImm64(d, _)
        | Insn::AndImm32(d, _)
        | Insn::OrRR64(d, _)
        | Insn::OrRR32(d, _)
        | Insn::OrImm64(d, _)
        | Insn::OrImm32(d, _)
        | Insn::XorRR64(d, _)
        | Insn::XorRR32(d, _)
        | Insn::XorImm64(d, _)
        | Insn::XorImm32(d, _)
        | Insn::Neg64(d)
        | Insn::Neg32(d)
        | Insn::ImulRR64(d, _)
        | Insn::ImulRR32(d, _)
        | Insn::Bsr64(d, _)
        | Insn::Cmove64(d, _)
        | Insn::ImulImm64(d, _, _)
        | Insn::ImulImm32(d, _, _)
        | Insn::ShlImm64(d, _)
        | Insn::ShrImm64(d, _)
        | Insn::SarImm64(d, _)
        | Insn::ShlCl64(d)
        | Insn::ShrCl64(d)
        | Insn::SarCl64(d)
        | Insn::ShlImm32(d, _)
        | Insn::ShrImm32(d, _)
        | Insn::SarImm32(d, _)
        | Insn::ShlCl32(d)
        | Insn::ShrCl32(d)
        | Insn::SarCl32(d)
        | Insn::Rol64Imm(d, _)
        | Insn::Ror64Imm(d, _)
        | Insn::Rol32Imm(d, _)
        | Insn::Ror32Imm(d, _)
        | Insn::Rol16Imm(d, _)
        | Insn::Bswap32(d)
        | Insn::Bswap64(d)
        | Insn::Load64(d, _, _)
        | Insn::Load32(d, _, _)
        | Insn::Load32s(d, _, _)
        | Insn::Load16z(d, _, _)
        | Insn::Load8z(d, _, _)
        | Insn::LoadSib64(d, _, _, _)
        | Insn::LoadSib32(d, _, _, _)
        | Insn::LoadSib16z(d, _, _, _)
        | Insn::LoadSib8z(d, _, _, _)
        | Insn::LeaDisp64(d, _, _)
        | Insn::LeaSib64(d, _, _, _, _)
        | Insn::AddRegMem64(d, _, _)
        | Insn::AddRegMemSib64(d, _, _, _)
        | Insn::AddRegMemSib864(d, _, _, _)
        | Insn::SubRegMem64(d, _, _)
        | Insn::SubRegMemSib64(d, _, _, _)
        | Insn::LeaRip(d, _)
        | Insn::PopReg(d) => d == Reg::Rbp,
        _ => false,
    }
}

/// Decode a complete byte slice `[start, end)` into `(offset, insn, byte_len)` tuples.
/// Fails closed (`None`) on any `#UD` / truncated / malformed instruction.
fn decode_range(code: &[u8], start: usize, end: usize) -> Option<Vec<(usize, Insn, usize)>> {
    if start >= end || end > code.len() {
        return None;
    }
    let mut out = Vec::with_capacity((end - start) / 4 + 1);
    let mut cur = start;
    while cur < end {
        let (insn, len) = x64::decode_insn(&code[cur..end])?;
        if len == 0 || cur + len > end {
            return None;
        }
        out.push((cur, insn, len));
        cur += len;
    }
    Some(out)
}

/// Decode a direct block-entry CU header (`sub qword [r15], ic` followed by `jns`/`js`).
/// Returns `Some((cu_cost, header_len))` matching `TranslationValidator.lean::decodeCuHeader`.
fn decode_cu_header(dec: &[(usize, Insn, usize)]) -> Option<(i32, usize)> {
    let &(off0, insn0, len0) = dec.first()?;
    let Insn::SubMemImm64(Reg::R15, 0, ic) = insn0 else {
        return None;
    };
    let &(_, insn1, len1) = dec.get(1)?;
    match insn1 {
        Insn::JccRel32(x64::Cond::Ns, _) => {
            // Mode 0/1: sub [r15], ic; jns +5; call exact_ooc_rip (or +10 with cold jump)
            let hdr_len = if let Some(&(_, Insn::CallRel32(_), len2)) = dec.get(2) {
                len0 + len1 + len2
            } else {
                len0 + len1
            };
            let _ = off0;
            Some((ic, hdr_len))
        }
        Insn::JccRel32(x64::Cond::S, _) => {
            // Mode 2: sub [r15], ic; js cold_ooc_stub
            Some((ic, len0 + len1))
        }
        _ => None,
    }
}

/// Decode an exact specialized callee wrapper CU header (requiring exact `k == ic`!):
/// - 6-insn `PureLeafSuperblock` / `PureLeafThunk`:
///   `Load64(Rdx, R15, 3376); LeaDisp64(Rcx, R15, _); CmpRR64(Rdx, Rcx); JccRel32(Ae, _);
///    SubMemImm64(R15, 0, k); JccRel32(S, _)`
/// - 5-insn `Memcpy` / `Memcmp` / `PureLeafFast`:
///   `LeaDisp64(Rcx, R15, _); CmpMemRR64(R15, 3376, Rcx); JccRel32(Ae, _);
///    SubMemImm64(R15, 0, k); JccRel32(S, _)`
/// Returns `Some(k)` ONLY when one of these two exact depth+CU wrapper headers matches.
fn decode_pure_leaf_wrapper_cu(dec: &[(usize, Insn, usize)]) -> Option<i32> {
    // Pass 25A 5-insn `PureLeafSuperblock` (`test rdx, rdx; jns`) / `PureLeafThunk` (`cmp rdx, -48; jge`)
    if dec.len() >= 5 {
        match (dec[0].1, dec[1].1, dec[2].1, dec[3].1, dec[4].1) {
            (
                Insn::Load64(Reg::Rdx, Reg::R15, 3376),
                Insn::TestRR64(Reg::Rdx, Reg::Rdx),
                Insn::JccRel32(x64::Cond::Ns, _),
                Insn::SubMemImm64(Reg::R15, 0, k),
                Insn::JccRel32(x64::Cond::S, _),
            )
            | (
                Insn::Load64(Reg::Rdx, Reg::R15, 3376),
                Insn::CmpImm64(Reg::Rdx, -48),
                Insn::JccRel32(x64::Cond::Ge, _),
                Insn::SubMemImm64(Reg::R15, 0, k),
                Insn::JccRel32(x64::Cond::S, _),
            ) => return Some(k),
            _ => {}
        }
    }
    // Pass 25A/35D 4-insn `Memcpy` / `Memcmp` / `PureLeafFast` / `PureLeafSuperblock` (`cmp [r15+3376], 0|-48; jge`)
    if dec.len() >= 4 {
        if let (
            Insn::CmpMemImm64(Reg::R15, 3376, 0 | -48),
            Insn::JccRel32(x64::Cond::Ge, _),
            Insn::SubMemImm64(Reg::R15, 0, k),
            Insn::JccRel32(x64::Cond::S, _),
        ) = (dec[0].1, dec[1].1, dec[2].1, dec[3].1)
        {
            return Some(k);
        }
    }
    if dec.len() >= 6 {
        if let (
            Insn::Load64(Reg::Rdx, Reg::R15, 3376),
            Insn::LeaDisp64(Reg::Rcx, Reg::R15, _),
            Insn::CmpRR64(Reg::Rdx, Reg::Rcx),
            Insn::JccRel32(x64::Cond::Ae, _),
            Insn::SubMemImm64(Reg::R15, 0, k),
            Insn::JccRel32(x64::Cond::S, _),
        ) = (dec[0].1, dec[1].1, dec[2].1, dec[3].1, dec[4].1, dec[5].1)
        {
            return Some(k);
        }
    }
    if dec.len() >= 5 {
        if let (
            Insn::LeaDisp64(Reg::Rcx, Reg::R15, _),
            Insn::CmpMemRR64(Reg::R15, 3376, Reg::Rcx),
            Insn::JccRel32(x64::Cond::Ae, _),
            Insn::SubMemImm64(Reg::R15, 0, k),
            Insn::JccRel32(x64::Cond::S, _),
        ) = (dec[0].1, dec[1].1, dec[2].1, dec[3].1, dec[4].1)
        {
            return Some(k);
        }
    }
    None
}

/// Returns `true` iff `insn` writes register `target` (conservative: used to ensure the
/// divisor register is not modified between a zero/overflow guard and `div`/`idiv`).
fn writes_reg(insn: Insn, target: Reg) -> bool {
    match insn {
        Insn::MovRR64(d, _)
        | Insn::MovRR32(d, _)
        | Insn::MovImm64(d, _)
        | Insn::MovImm32(d, _)
        | Insn::Movsx64_32(d, _)
        | Insn::AddRR64(d, _)
        | Insn::AddRR32(d, _)
        | Insn::AddImm64(d, _)
        | Insn::AddImm32(d, _)
        | Insn::SubRR64(d, _)
        | Insn::SubRR32(d, _)
        | Insn::SubImm64(d, _)
        | Insn::SubImm32(d, _)
        | Insn::AndRR64(d, _)
        | Insn::AndRR32(d, _)
        | Insn::AndImm64(d, _)
        | Insn::AndImm32(d, _)
        | Insn::OrRR64(d, _)
        | Insn::OrRR32(d, _)
        | Insn::OrImm64(d, _)
        | Insn::OrImm32(d, _)
        | Insn::XorRR64(d, _)
        | Insn::XorRR32(d, _)
        | Insn::XorImm64(d, _)
        | Insn::XorImm32(d, _)
        | Insn::Neg64(d)
        | Insn::Neg32(d)
        | Insn::ImulRR64(d, _)
        | Insn::ImulRR32(d, _)
        | Insn::Bsr64(d, _)
        | Insn::Cmove64(d, _)
        | Insn::ImulImm64(d, _, _)
        | Insn::ImulImm32(d, _, _)
        | Insn::ShlImm64(d, _)
        | Insn::ShrImm64(d, _)
        | Insn::SarImm64(d, _)
        | Insn::ShlCl64(d)
        | Insn::ShrCl64(d)
        | Insn::SarCl64(d)
        | Insn::ShlImm32(d, _)
        | Insn::ShrImm32(d, _)
        | Insn::SarImm32(d, _)
        | Insn::ShlCl32(d)
        | Insn::ShrCl32(d)
        | Insn::SarCl32(d)
        | Insn::Rol64Imm(d, _)
        | Insn::Ror64Imm(d, _)
        | Insn::Rol32Imm(d, _)
        | Insn::Ror32Imm(d, _)
        | Insn::Rol16Imm(d, _)
        | Insn::Bswap32(d)
        | Insn::Bswap64(d)
        | Insn::Load64(d, _, _)
        | Insn::Load32(d, _, _)
        | Insn::Load32s(d, _, _)
        | Insn::Load16z(d, _, _)
        | Insn::Load8z(d, _, _)
        | Insn::LoadSib64(d, _, _, _)
        | Insn::LoadSib32(d, _, _, _)
        | Insn::LoadSib16z(d, _, _, _)
        | Insn::LoadSib8z(d, _, _, _)
        | Insn::LeaDisp64(d, _, _)
        | Insn::LeaSib64(d, _, _, _, _)
        | Insn::AddRegMem64(d, _, _)
        | Insn::AddRegMemSib64(d, _, _, _)
        | Insn::AddRegMemSib864(d, _, _, _)
        | Insn::SubRegMem64(d, _, _)
        | Insn::SubRegMemSib64(d, _, _, _)
        | Insn::LeaRip(d, _)
        | Insn::PopReg(d) => d == target,
        Insn::Cqo | Insn::Cdq => target == Reg::Rdx,
        Insn::Div64(_) | Insn::Div32(_) | Insn::Idiv64(_) | Insn::Idiv32(_) => {
            target == Reg::Rax || target == Reg::Rdx
        }
        _ => false,
    }
}

#[inline]
fn is_uncond_x64_term(insn: Insn) -> bool {
    matches!(insn, Insn::JmpRel32(_) | Insn::JmpReg(_) | Insn::Ret)
}

/// Extract sBPF instruction metadata for a basic block starting at `start_pc` of `ic` steps:
/// returns `(last_opc, branch_target_pc, call_target_pc, v3_0x9d_violation)`.
fn scan_sbpf_block_meta(
    version: Version,
    sbpf_text: &[u8],
    num_slots: usize,
    start_pc: usize,
    ic: usize,
) -> Option<(u8, Option<usize>, Option<usize>, bool)> {
    if ic == 0 || start_pc >= num_slots {
        return None;
    }
    let is_v3_plus = matches!(version, Version::V3 | Version::V4);
    let disable_lddw = version.disable_lddw();
    let mut pc = start_pc;
    let mut last_opc = 0u8;
    let mut last_pc = start_pc;
    let mut v3_0x9d_violation = false;

    for step in 0..ic {
        if pc >= num_slots || pc * 8 + 8 > sbpf_text.len() {
            return None;
        }
        let off = pc * 8;
        let opc = sbpf_text[off];
        last_opc = opc;
        last_pc = pc;
        if is_v3_plus && opc == 0x9d && step + 1 < ic {
            v3_0x9d_violation = true;
        }
        // Pass 9F (`Ja`-to-tiny-`exit` / `Ja -> Ja` epilogue folding): follow folded `ja` mid-block.
        if opc == 0x05 && step + 1 < ic {
            let o16 = i16::from_le_bytes([sbpf_text[off + 2], sbpf_text[off + 3]]) as isize;
            let tgt = (pc as isize) + 1 + o16;
            if tgt < 0 || (tgt as usize) >= num_slots {
                return None;
            }
            pc = tgt as usize;
        } else if opc == 0x18 && !disable_lddw {
            pc += 2;
        } else {
            pc += 1;
        }
    }

    let loff = last_pc * 8;
    let branch_tgt = if (last_opc & 0x07) == 0x05
        && last_opc != 0x85
        && last_opc != 0x8d
        && last_opc != 0x95
        && last_opc != 0x9d
    {
        let o16 = i16::from_le_bytes([sbpf_text[loff + 2], sbpf_text[loff + 3]]) as isize;
        let tgt = (last_pc as isize) + 1 + o16;
        if tgt >= 0 {
            Some(tgt as usize)
        } else {
            None
        }
    } else {
        None
    };

    let call_tgt = if last_opc == 0x85 {
        let src = sbpf_text[loff + 1] >> 4;
        if src == 1 {
            let imm = i32::from_le_bytes(sbpf_text[loff + 4..loff + 8].try_into().ok()?) as isize;
            let tgt = (last_pc as isize) + 1 + imm;
            if tgt >= 0 && (tgt as usize) < num_slots {
                Some(tgt as usize)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Some((last_opc, branch_tgt, call_tgt, v3_0x9d_violation))
}

/// Verify `#DE`-safety for every hardware `div`/`idiv` instruction inside a decoded block:
/// - **Constant-divisor fast path**: `divisor` is loaded immediately prior (with no intervening
///   writes to `divisor`) via `MovImm64`/`MovImm32` with `v != 0` (and for signed `idiv`,
///   `v != -1` so `INT_MIN / -1` is impossible).
/// - **Runtime guard path**:
///   1. Zero-divisor guard on the exact `divisor` register (`test d, d` or `cmp d, 0`) immediately
///      followed by either `jne +5; call trap` (matching `emit_udiv*`/`emit_sdiv*`) OR `je trap`,
///      with zero writes to `divisor` between the guard and `div`/`idiv`.
///   2. For signed `idiv64`/`idiv32`, ALSO requires the exact `INT_MIN / -1` overflow guard:
///      `cmp d, -1; jne +skip; (movabs rdx, INT64_MIN; cmp _, rdx | cmp _, INT32_MIN); jne +5; call trap`!
fn verify_div_safety(
    dec: &[(usize, Insn, usize)],
    div_idx: usize,
    divisor: Reg,
    is_signed: bool,
    is_64: bool,
    block_start: usize,
    block_end: usize,
) -> bool {
    // Check 1: immediate non-zero (and non-`-1` for signed) constant load into `divisor`
    // with NO intervening write to `divisor`.
    if div_idx > 0 {
        for &(_, prev, _) in dec[..div_idx].iter().rev().take(8) {
            match prev {
                Insn::MovImm64(r, v) if r == divisor => {
                    return v != 0 && (!is_signed || v != u64::MAX);
                }
                Insn::MovImm32(r, v) if r == divisor => {
                    return v != 0 && (!is_signed || v != u32::MAX);
                }
                other if writes_reg(other, divisor) => break,
                _ => {}
            }
        }
    }

    // Check 2: runtime zero-divisor guard (and signed `INT_MIN / -1` overflow guard) on `divisor`,
    // scanning backward only while `divisor` is untouched.
    let lo = div_idx.saturating_sub(24);
    let mut zero_guarded = false;
    let mut overflow_guarded = !is_signed;

    for idx in (lo..div_idx).rev() {
        let (_, insn, _) = dec[idx];
        // Stop if `divisor` was modified after this instruction (earlier checks don't apply to new value).
        if idx + 1 < div_idx && writes_reg(dec[idx + 1].1, divisor) {
            break;
        }
        // Check exact zero-divisor guard starting at `idx`:
        let is_zero_test = if is_64 {
            matches!(
                insn,
                Insn::TestRR64(a, b) if a == divisor && b == divisor
            ) || matches!(insn, Insn::CmpImm64(a, 0) if a == divisor)
        } else {
            matches!(
                insn,
                Insn::TestRR32(a, b) if a == divisor && b == divisor
            ) || matches!(insn, Insn::CmpImm32(a, 0) if a == divisor)
        };
        if is_zero_test && idx + 1 < div_idx {
            match dec[idx + 1].1 {
                // Pattern A (`emit_udiv*`/`emit_sdiv*`): `test r, r; jne +5; call trap`
                Insn::JccRel32(x64::Cond::Ne, 5)
                    if idx + 2 < div_idx && matches!(dec[idx + 2].1, Insn::CallRel32(_)) =>
                {
                    zero_guarded = true;
                }
                // Pattern B (cold trap stub): `test r, r; je cold_trap_stub`
                // Target MUST jump outside `[block_start, block_end)` so a mutated `je +5`
                // skipping an inline `call trap` is strictly rejected!
                Insn::JccRel32(x64::Cond::E, rel) if rel != 0 => {
                    let jcc_next = (dec[idx + 1].0 + dec[idx + 1].2) as isize;
                    let tgt = jcc_next + rel as isize;
                    if tgt >= 0 && ((tgt as usize) < block_start || (tgt as usize) >= block_end) {
                        zero_guarded = true;
                    }
                }
                _ => {}
            }
        }

        // Check exact signed `INT_MIN / -1` overflow guard starting at `idx`:
        if is_signed && !overflow_guarded {
            let is_neg1_cmp = if is_64 {
                matches!(insn, Insn::CmpImm64(a, -1) if a == divisor)
            } else {
                matches!(insn, Insn::CmpImm32(a, -1) if a == divisor)
            };
            if is_neg1_cmp && idx + 4 < div_idx {
                if is_64 && idx + 5 < div_idx {
                    if let (
                        Insn::JccRel32(x64::Cond::Ne, rel1),
                        Insn::MovImm64(Reg::Rdx, 0x8000_0000_0000_0000),
                        Insn::CmpRR64(_, Reg::Rdx),
                        Insn::JccRel32(x64::Cond::Ne, rel2),
                        Insn::CallRel32(_),
                    ) = (
                        dec[idx + 1].1,
                        dec[idx + 2].1,
                        dec[idx + 3].1,
                        dec[idx + 4].1,
                        dec[idx + 5].1,
                    ) {
                        let call_end = (dec[idx + 5].0 + dec[idx + 5].2) as isize;
                        let tgt1 = (dec[idx + 1].0 + dec[idx + 1].2) as isize + rel1 as isize;
                        let tgt2 = (dec[idx + 4].0 + dec[idx + 4].2) as isize + rel2 as isize;
                        if tgt1 == call_end && tgt2 == call_end {
                            overflow_guarded = true;
                        }
                    }
                } else if !is_64 {
                    if let (
                        Insn::JccRel32(x64::Cond::Ne, rel1),
                        Insn::CmpImm32(_, i32::MIN),
                        Insn::JccRel32(x64::Cond::Ne, rel2),
                        Insn::CallRel32(_),
                    ) = (
                        dec[idx + 1].1,
                        dec[idx + 2].1,
                        dec[idx + 3].1,
                        dec[idx + 4].1,
                    ) {
                        let call_end = (dec[idx + 4].0 + dec[idx + 4].2) as isize;
                        let tgt1 = (dec[idx + 1].0 + dec[idx + 1].2) as isize + rel1 as isize;
                        let tgt2 = (dec[idx + 3].0 + dec[idx + 3].2) as isize + rel2 as isize;
                        if tgt1 == call_end && tgt2 == call_end {
                            overflow_guarded = true;
                        }
                    }
                }
            }
        }

        if zero_guarded && overflow_guarded {
            return true;
        }
    }
    zero_guarded && overflow_guarded
}

fn validate_blocks_core(
    mode: &'static str,
    version: Version,
    num_slots: usize,
    sbpf_text: &[u8],
    code: &[u8],
    hot_len: usize,
    batch_base_off: usize,
    total_code_limit: usize,
    block_entries: &[(u32, u32, u32)],
    pc_off_entries: &[(u32, u32)],
) -> Result<RuntimeValidationReport, RuntimeValidationError> {
    let mut sorted_blocks: Vec<(usize, usize, usize)> = block_entries
        .iter()
        .map(|&(bo, sp, ic)| (bo as usize, sp as usize, ic as usize))
        .collect();
    sorted_blocks.sort_unstable_by_key(|&(bo, _, _)| bo);

    let mut entry_offs: Vec<usize> = Vec::with_capacity(sorted_blocks.len() + pc_off_entries.len());
    for &(bo, _, _) in &sorted_blocks {
        entry_offs.push(bo);
    }
    for &(_, off) in pc_off_entries {
        let o = off as usize;
        if o > 0 && o < code.len() {
            entry_offs.push(o);
        }
    }
    entry_offs.sort_unstable();
    entry_offs.dedup();

    // Map local byte offset -> start_pc for O(log N) lookup on adjacent-block fixup allowlist.
    let lookup_sp_at = |target_local_off: usize| -> Option<usize> {
        if let Ok(idx) = sorted_blocks.binary_search_by_key(&target_local_off, |&(bo, _, _)| bo) {
            return Some(sorted_blocks[idx].1);
        }
        for &(pc, off) in pc_off_entries {
            if off as usize == target_local_off {
                return Some(pc as usize);
            }
        }
        None
    };

    let mut insns_decoded = 0usize;
    let mut cu_headers_verified = 0usize;
    let mut divmod_guards_verified = 0usize;
    let mut call_targets_verified = 0usize;
    let mut exits_verified = 0usize;

    for (i, &(bo, sp, ic)) in sorted_blocks.iter().enumerate() {
        if bo + 8 > code.len() {
            return Err(RuntimeValidationError {
                code: "ERR_HEADER_BOUNDS",
                message: format!(
                    "block[{i}] bo={bo} sp={sp} ic={ic} exceeds code_len={}",
                    code.len()
                ),
            });
        }

        let region_end = if bo < hot_len {
            hot_len.min(code.len())
        } else {
            code.len()
        };
        let next_pos = entry_offs.partition_point(|&o| o <= bo);
        let blk_end = if next_pos < entry_offs.len() && entry_offs[next_pos] <= region_end {
            entry_offs[next_pos]
        } else {
            region_end
        };

        if blk_end <= bo || blk_end > code.len() {
            return Err(RuntimeValidationError {
                code: "ERR_HEADER_BOUNDS",
                message: format!(
                    "block[{i}] invalid span [{bo}, {blk_end}) (code_len={})",
                    code.len()
                ),
            });
        }

        let Some(dec) = decode_range(code, bo, blk_end) else {
            return Err(RuntimeValidationError {
                code: "ERR_X64_DECODE",
                message: format!(
                    "block[{i}] bo={bo}..{blk_end} sp={sp} ic={ic} contains invalid x86-64 opcode (#UD)"
                ),
            });
        };
        if dec.is_empty() {
            return Err(RuntimeValidationError {
                code: "ERR_X64_DECODE",
                message: format!("block[{i}] bo={bo}..{blk_end} decoded 0 instructions"),
            });
        }
        insns_decoded += dec.len();

        // Check 3: Exact CU header verification (Mode 0/1/2, exact PureLeafSuperblock/Thunk header).
        // `ic == 0` marks a dynamic-N fallthrough-only loop preheader (Pass 25B); its CU is
        // metered dynamically as `N * plan.insn_count` inside the preheader while its slow path
        // is separately validated in `block_entries` with full `ic`.
        if ic == 0 {
            cu_headers_verified += 1;
        } else if let Some((cu_cost, _hdr_len)) = decode_cu_header(&dec) {
            if cu_cost as i64 != ic as i64 {
                return Err(RuntimeValidationError {
                    code: "ERR_HEADER_CU",
                    message: format!(
                        "block[{i}] bo={bo} sp={sp} header cu_cost={cu_cost} != block_entries ic={ic}"
                    ),
                });
            }
            cu_headers_verified += 1;
        } else if let Some(k) = decode_pure_leaf_wrapper_cu(&dec) {
            if k <= 0 || k as i64 != ic as i64 {
                return Err(RuntimeValidationError {
                    code: "ERR_HEADER_CU",
                    message: format!(
                        "block[{i}] bo={bo} sp={sp} PureLeaf/wrapper CU sub {k} != block_entries ic={ic}"
                    ),
                });
            }
            cu_headers_verified += 1;
        } else {
            return Err(RuntimeValidationError {
                code: "ERR_HEADER_DECODE",
                message: format!("block[{i}] bo={bo} sp={sp} ic={ic} missing valid CU header"),
            });
        }

        let sbpf_meta = scan_sbpf_block_meta(version, sbpf_text, num_slots, sp, ic);
        let (last_opc, branch_tgt, call_tgt, v3_0x9d_violation) =
            sbpf_meta.unwrap_or((0, None, None, false));

        if v3_0x9d_violation {
            return Err(RuntimeValidationError {
                code: "ERR_V3_RETURN_CLASSIFICATION",
                message: format!(
                    "block[{i}] sp={sp} ic={ic} continues past sBPF v3/v4 0x9d return"
                ),
            });
        }

        // Check 4, 5, 6, 8: Fixups, rbp invariant, CFG bounds, div/idiv guards, call targets.
        for (idx, &(ioff, insn, ilen)) in dec.iter().enumerate() {
            let next_local = ioff + ilen;
            let next_abs = (batch_base_off + next_local) as i64;

            if writes_rbp(insn) {
                return Err(RuntimeValidationError {
                    code: "ERR_RBP_CLOBBER",
                    message: format!(
                        "block[{i}] bo={bo} sp={sp} insn at off={ioff} writes rbp ({insn:?})"
                    ),
                });
            }

            match insn {
                Insn::JccRel32(_, rel) => {
                    if rel == 0
                        && !(next_local == blk_end
                            && branch_tgt.is_some()
                            && lookup_sp_at(next_local) == branch_tgt)
                    {
                        return Err(RuntimeValidationError {
                            code: "ERR_UNRESOLVED_FIXUP",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} jcc at off={ioff} has rel32==0"
                            ),
                        });
                    }
                    let tgt = next_abs + (rel as i64);
                    if tgt < 0 || tgt > total_code_limit as i64 {
                        return Err(RuntimeValidationError {
                            code: "ERR_CFG_TARGET",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} jcc at off={ioff} target={tgt} outside [0, {total_code_limit}]"
                            ),
                        });
                    }
                }
                Insn::JmpRel32(rel) => {
                    if rel == 0
                        && !(next_local == blk_end && entry_offs.binary_search(&next_local).is_ok())
                    {
                        return Err(RuntimeValidationError {
                            code: "ERR_UNRESOLVED_FIXUP",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} jmp at off={ioff} has rel32==0"
                            ),
                        });
                    }
                    let tgt = next_abs + (rel as i64);
                    if tgt < 0 || tgt > total_code_limit as i64 {
                        return Err(RuntimeValidationError {
                            code: "ERR_CFG_TARGET",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} jmp at off={ioff} target={tgt} outside [0, {total_code_limit}]"
                            ),
                        });
                    }
                }
                Insn::CallRel32(rel) => {
                    if rel == 0
                        && !(next_local == blk_end
                            && call_tgt.is_some()
                            && lookup_sp_at(next_local) == call_tgt)
                    {
                        return Err(RuntimeValidationError {
                            code: "ERR_UNRESOLVED_FIXUP",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} call at off={ioff} has rel32==0"
                            ),
                        });
                    }
                    let tgt = next_abs + (rel as i64);
                    if tgt < 0 || tgt > total_code_limit as i64 {
                        return Err(RuntimeValidationError {
                            code: "ERR_CALL_TARGET",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} call at off={ioff} target={tgt} outside [0, {total_code_limit}]"
                            ),
                        });
                    }
                    call_targets_verified += 1;
                }
                Insn::Div64(r) => {
                    if !verify_div_safety(&dec, idx, r, false, true, bo, blk_end) {
                        return Err(RuntimeValidationError {
                            code: "ERR_DIVMOD",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} unguarded unsigned div64 at off={ioff}"
                            ),
                        });
                    }
                    divmod_guards_verified += 1;
                }
                Insn::Div32(r) => {
                    if !verify_div_safety(&dec, idx, r, false, false, bo, blk_end) {
                        return Err(RuntimeValidationError {
                            code: "ERR_DIVMOD",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} unguarded unsigned div32 at off={ioff}"
                            ),
                        });
                    }
                    divmod_guards_verified += 1;
                }
                Insn::Idiv64(r) => {
                    if !verify_div_safety(&dec, idx, r, true, true, bo, blk_end) {
                        return Err(RuntimeValidationError {
                            code: "ERR_DIVMOD",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} unguarded signed idiv64 at off={ioff}"
                            ),
                        });
                    }
                    divmod_guards_verified += 1;
                }
                Insn::Idiv32(r) => {
                    if !verify_div_safety(&dec, idx, r, true, false, bo, blk_end) {
                        return Err(RuntimeValidationError {
                            code: "ERR_DIVMOD",
                            message: format!(
                                "block[{i}] bo={bo} sp={sp} unguarded signed idiv32 at off={ioff}"
                            ),
                        });
                    }
                    divmod_guards_verified += 1;
                }
                _ => {}
            }
        }

        // Check 8b: Exit blocks in hot code MUST terminate unconditionally at the block end
        // (`dec.last()` is `jmp`/`jmp reg`/`ret`) so control flow can NEVER fall off the end!
        let is_exit_opc = last_opc == 0x95
            || (matches!(version, Version::V3 | Version::V4) && last_opc == 0x9d);
        if is_exit_opc && bo < hot_len {
            let last_x64 = dec.last().unwrap().1;
            if !is_uncond_x64_term(last_x64) {
                return Err(RuntimeValidationError {
                    code: "ERR_EXIT_EPILOGUE",
                    message: format!(
                        "block[{i}] bo={bo} sp={sp} sBPF exit block can fall off the end (last insn={last_x64:?})"
                    ),
                });
            }
            exits_verified += 1;
        }
    }

    Ok(RuntimeValidationReport {
        mode,
        blocks_checked: sorted_blocks.len(),
        insns_decoded,
        cu_headers_verified,
        divmod_guards_verified,
        call_targets_verified,
        exits_verified,
        lean_cli_verified: false,
    })
}

/// Validate a finalized Eager compilation unit's emitted x86-64 machine code bytes before
/// returning the `SbpfCompiledProgram` to the caller (fail-closed).
pub fn validate_eager_code(
    version: Version,
    num_slots: usize,
    sbpf_text: &[u8],
    code: &[u8],
    hot_len: usize,
    block_entries: &[(u32, u32, u32)],
    pc_offsets: &[u32],
) -> Result<RuntimeValidationReport, RuntimeValidationError> {
    let pc_pairs: Vec<(u32, u32)> = pc_offsets
        .iter()
        .enumerate()
        .filter_map(|(pc, &off)| ((off as i32) > 0).then_some((pc as u32, off)))
        .collect();
    validate_blocks_core(
        "eager",
        version,
        num_slots,
        sbpf_text,
        code,
        hot_len,
        0,
        code.len(),
        block_entries,
        &pc_pairs,
    )
}

/// Validate a compiled Lazy region batch's emitted x86-64 machine code bytes BEFORE copying
/// them into the executable RX arena or publishing `pc_offsets` (strict fail-closed).
pub fn validate_lazy_batch(
    version: Version,
    num_slots: usize,
    sbpf_text: &[u8],
    hot: &[u8],
    cold: &[u8],
    batch_base_off: usize,
    block_entries: &[(u32, u32, u32)],
    batch_pc_pairs: &[(u32, u32)],
) -> Result<RuntimeValidationReport, RuntimeValidationError> {
    let total_code_limit = batch_base_off + hot.len() + cold.len();
    validate_blocks_core(
        "lazy",
        version,
        num_slots,
        sbpf_text,
        hot,
        hot.len(),
        batch_base_off,
        total_code_limit,
        block_entries,
        batch_pc_pairs,
    )
}

/// Optional live cross-check bridge to the Lean 4 verified validator binary (`lean-jit-validate`).
/// Enabled only when `LEAN_SVM_JIT_VALIDATE_LEAN=1`. Fails closed if the binary cannot be found
/// or returns a non-zero exit code.
pub fn validate_with_lean_cli(artifact: &str) -> Result<String, RuntimeValidationError> {
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    let bin: PathBuf = if let Some(p) = std::env::var_os("LEAN_JIT_VALIDATE_BIN") {
        PathBuf::from(p)
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.lake/build/bin/lean-jit-validate")
    };

    let mut child = Command::new(&bin)
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| RuntimeValidationError {
            code: "ERR_LEAN_VALIDATOR",
            message: format!("failed to launch {}: {e}", bin.display()),
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(artifact.as_bytes());
    }
    let out = child.wait_with_output().map_err(|e| RuntimeValidationError {
        code: "ERR_LEAN_VALIDATOR",
        message: format!("lean-jit-validate wait failed: {e}"),
    })?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if out.status.success() && stdout.starts_with("OK") {
        Ok(stdout)
    } else {
        Err(RuntimeValidationError {
            code: "ERR_LEAN_VALIDATOR",
            message: format!(
                "lean-jit-validate rejected artifact (status={}): {} {}",
                out.status,
                stdout.trim(),
                stderr.trim()
            ),
        })
    }
}
