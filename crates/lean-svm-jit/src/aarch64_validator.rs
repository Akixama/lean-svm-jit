//! Fail-closed in-process AArch64 (ARM64) structural, safety, CFG, CU, and memory-sandbox
//! compile-time verifier for `aarch64_jit.rs` (`#[cfg(all(target_arch = "aarch64", unix))]`).
//!
//! Mirrors `runtime_validator.rs` with zero external dependencies (`--no-default-features`).
//! Activated whenever `SbpfCompileConfig::validate_on_compile == true` OR `LEAN_SVM_JIT_VALIDATE=1`.
//!
//! ## Enforced Security & Correctness Invariants
//! 1. **Strict instruction whitelist**: Every emitted 32-bit ARM64 word must decode into the
//!    exact whitelisted ALU/branch/load/store subset. Rejects `SVC`/`HVC`/`SMC`/`BRK`/`HLT`,
//!    `MSR`/`MRS`/system insns, atomics, literal loads, unpatched `0x0000_0000`, and any
//!    unrecognized encoding.
//! 2. **Prologue/epilogue & register preservation**: Verifies canonical `STP`/`LDP` frame setup
//!    and teardown, and forbids basic-block code from clobbering `X19` (`ctx`), `X26` (`code_base`),
//!    `X28` (`pc_table`), `X29` (`fp`), `X30` (`lr` except via whitelisted helper `BL`), or `SP`.
//! 3. **Control-flow integrity**: Every `B`/`BL`/`B.cond`/`CBZ`/`CBNZ` target is strictly in-bounds;
//!    basic-block `BL` targets ONLY whitelisted runtime helpers; `BLR` is forbidden in basic-block
//!    code (permitted only in helpers via `X16` loaded from `ctx.trampoline_ptr`); every `BR` in
//!    basic-block code must branch through `ADD Xd, X26, Xd, LSL #2` (bounded by `code_base`).
//! 4. **Memory-access sandboxing & `mem_fault_sites`**: Basic-block loads/stores may only access
//!    whitelisted `ctx` slots (`X19`), call-frame slots (`X3`), `pc_table` (`X28`), or bounds-checked
//!    guest host pointers (`X1`); `mem_fault_sites` must be strictly sorted ascending and point
//!    exclusively to valid `BL helper_addr_*` return sites.
//! 5. **Mandatory CU metering**: Every compiled block leader in `pc_table` must begin with an exact
//!    `SUBS X20, X20, ...; B.LT ooc_stub` CU deduction (or an immediate `InvalidInstruction` trap).

#![cfg(all(target_arch = "aarch64", unix))]

use crate::runtime_validator::RuntimeValidationError;

const X1: u32 = 1;
const X3: u32 = 3;
const X6: u32 = 6;
const X7: u32 = 7;
const X8: u32 = 8;
const X16: u32 = 16;
const X_CTX: u32 = 19;
const X_CU: u32 = 20;
const X_CODE_BASE: u32 = 26;
const X_PC_TABLE: u32 = 28;
const X_FP: u32 = 29;
const X_LR: u32 = 30;
const X_SP: u32 = 31;

const OFF_EXIT_CODE: u32 = 8;
const OFF_NEXT_PC: u32 = 16;
const OFF_SYSCALL_OR_OP: u32 = 24;
const OFF_TRAMPOLINE_PTR: u32 = 32;
const OFF_REGION0_LEN: u32 = 152;
const OFF_REGION2_LEN: u32 = 216;
const OFF_CB_KIND: u32 = 3368;

/// Summary returned on a successful AArch64 compile-time validation pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aarch64ValidationReport {
    pub words_decoded: usize,
    pub blocks_checked: usize,
    pub cu_headers_verified: usize,
    pub branches_verified: usize,
    pub mem_fault_sites_verified: usize,
}

/// Metadata passed from `aarch64_jit` to the fail-closed ARM64 validator.
pub struct Aarch64UnitMeta<'a> {
    pub words: &'a [u32],
    pub pc_table: &'a [u32],
    pub mem_fault_sites: &'a [(u32, u32, u32)],
    pub common_exit_word: usize,
    pub return_ok_word: usize,
    pub helper_syscall_word: usize,
    pub helper_resolve_mem_word: usize,
    pub helper_addr_table: [usize; 8],
    pub blocks_start_word: usize,
}

/// Decoded instruction in the strict whitelisted AArch64 subset emitted by `aarch64_jit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aarch64Insn {
    MovWide { rd: u32, is_64: bool },
    AddSubImm { rd: u32, rn: u32, is_sub: bool, sets_flags: bool, is_64: bool, imm12: u32 },
    AddSubReg { rd: u32, rn: u32, rm: u32, lsl: u32, is_sub: bool, sets_flags: bool, is_64: bool },
    CcmpReg { rn: u32, rm: u32, cond: u32 },
    LogicalReg { rd: u32, rn: u32, rm: u32, is_64: bool },
    ShiftVar { rd: u32, rn: u32, rm: u32, is_64: bool },
    Bitfield { rd: u32, rn: u32, is_64: bool },
    MulDiv { rd: u32, rn: u32, rm: u32, is_64: bool },
    Rev { rd: u32, rn: u32 },
    LdrUoff { rt: u32, rn: u32, byte_off: u32, width: u8 },
    StrUoff { rt: u32, rn: u32, byte_off: u32, width: u8 },
    Ldr32RegLsl2 { rt: u32, rn: u32, rm: u32 },
    Stp { rt1: u32, rt2: u32, rn: u32, pre_index: bool, imm_bytes: i32 },
    Ldp { rt1: u32, rt2: u32, rn: u32, post_index: bool, imm_bytes: i32 },
    B { word_off: i32 },
    Bl { word_off: i32 },
    BCond { cond: u32, word_off: i32 },
    Cbz32 { rt: u32, word_off: i32, is_nz: bool },
    Br { rn: u32 },
    Blr { rn: u32 },
    Ret,
}

#[inline]
fn sign_extend(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Strictly decode one 32-bit ARM64 instruction word against the exact `aarch64_jit` whitelist.
/// Returns `None` for ANY system/exception/trap/barrier/SIMD/unrecognized encoding (fail-closed!).
pub fn decode_aarch64(w: u32) -> Option<Aarch64Insn> {
    if w == 0 || w == u32::MAX {
        return None;
    }

    // Explicit defense-in-depth rejection of exception/system space (bits [28:24] == 10100 & op0 == 0b1101_0100/0101)
    if (w & 0xFF00_0000) == 0xD400_0000 || (w & 0xFF00_0000) == 0xD500_0000 {
        return None;
    }

    // RET (exact X30)
    if w == 0xD65F_03C0 {
        return Some(Aarch64Insn::Ret);
    }
    // BR Xn
    if (w & 0xFFFF_FC1F) == 0xD61F_0000 {
        return Some(Aarch64Insn::Br { rn: (w >> 5) & 31 });
    }
    // BLR Xn
    if (w & 0xFFFF_FC1F) == 0xD63F_0000 {
        return Some(Aarch64Insn::Blr { rn: (w >> 5) & 31 });
    }
    // B imm26 / BL imm26
    if (w & 0xFC00_0000) == 0x1400_0000 {
        return Some(Aarch64Insn::B { word_off: sign_extend(w & 0x03FF_FFFF, 26) });
    }
    if (w & 0xFC00_0000) == 0x9400_0000 {
        return Some(Aarch64Insn::Bl { word_off: sign_extend(w & 0x03FF_FFFF, 26) });
    }
    // B.cond imm19
    if (w & 0xFF00_0010) == 0x5400_0000 {
        return Some(Aarch64Insn::BCond {
            cond: w & 0xF,
            word_off: sign_extend((w >> 5) & 0x7_FFFF, 19),
        });
    }
    // CBZ / CBNZ (32-bit)
    if (w & 0xFE00_0000) == 0x3400_0000 {
        return Some(Aarch64Insn::Cbz32 {
            rt: w & 31,
            word_off: sign_extend((w >> 5) & 0x7_FFFF, 19),
            is_nz: ((w >> 24) & 1) != 0,
        });
    }

    // MOVZ / MOVN / MOVK (64-bit: 0xD280/0x9280/0xF280, 32-bit: 0x5280/0x7280)
    let top9 = w & 0xFF80_0000;
    if matches!(top9, 0xD280_0000 | 0x9280_0000 | 0xF280_0000 | 0x5280_0000 | 0x7280_0000) {
        let is_64 = (w >> 31) != 0;
        let hw = (w >> 21) & 3;
        if !is_64 && hw >= 2 {
            return None;
        }
        return Some(Aarch64Insn::MovWide { rd: w & 31, is_64 });
    }

    // ADD / SUB / SUBS immediate (64-bit & 32-bit, sh in {0, 1})
    let top8 = w & 0xFF00_0000;
    if matches!(
        top8,
        0x9100_0000 | 0xD100_0000 | 0xF100_0000 | 0x1100_0000 | 0x5100_0000 | 0x7100_0000
    ) {
        let sh = (w >> 22) & 3;
        if sh > 1 {
            return None;
        }
        return Some(Aarch64Insn::AddSubImm {
            rd: w & 31,
            rn: (w >> 5) & 31,
            is_sub: ((w >> 30) & 1) != 0,
            sets_flags: ((w >> 29) & 1) != 0,
            is_64: (w >> 31) != 0,
            imm12: (w >> 10) & 0xFFF,
        });
    }

    // ADD / SUB / SUBS shifted register (LSL only: shift == 00)
    if (w & 0x1FE0_0000) == 0x0B00_0000 {
        let op_bits = (w >> 29) & 7;
        // Allowed: 000=ADD32, 010=SUB32, 011=SUBS32, 100=ADD64, 110=SUB64, 111=SUBS64
        if matches!(op_bits, 0 | 2 | 3 | 4 | 6 | 7) {
            let is_64 = (w >> 31) != 0;
            let lsl = (w >> 10) & 63;
            if !is_64 && lsl >= 32 {
                return None;
            }
            return Some(Aarch64Insn::AddSubReg {
                rd: w & 31,
                rn: (w >> 5) & 31,
                rm: (w >> 16) & 31,
                lsl,
                is_sub: ((w >> 30) & 1) != 0,
                sets_flags: ((w >> 29) & 1) != 0,
                is_64,
            });
        }
    }

    // CCMP Xn, Xm, #nzcv, cond
    if (w & 0xFFE0_0C10) == 0xFA40_0000 {
        return Some(Aarch64Insn::CcmpReg {
            rn: (w >> 5) & 31,
            rm: (w >> 16) & 31,
            cond: (w >> 12) & 0xF,
        });
    }

    // Logical shifted register: AND/ORR/EOR/ANDS (32/64, shift=00 imm6=0) + EOR64 LSR
    if (w & 0x1F20_0000) == 0x0A00_0000 {
        let n_bit = (w >> 21) & 1;
        let shift = (w >> 22) & 3;
        let imm6 = (w >> 10) & 63;
        if n_bit == 0 {
            let is_64 = (w >> 31) != 0;
            if (shift == 0 && imm6 == 0) || (is_64 && (w & 0xFFE0_0000) == 0xCA40_0000) {
                return Some(Aarch64Insn::LogicalReg {
                    rd: w & 31,
                    rn: (w >> 5) & 31,
                    rm: (w >> 16) & 31,
                    is_64,
                });
            }
        }
    }

    // Variable shifts & integer division (Data-processing 2-source: LSLV/LSRV/ASRV/UDIV/SDIV)
    if (w & 0x7FE0_0000) == 0x1AC0_0000 {
        let op2 = (w >> 10) & 0x3F;
        let is_64 = (w >> 31) != 0;
        if matches!(op2, 0x08 | 0x09 | 0x0A) {
            return Some(Aarch64Insn::ShiftVar {
                rd: w & 31,
                rn: (w >> 5) & 31,
                rm: (w >> 16) & 31,
                is_64,
            });
        }
        if matches!(op2, 0x02 | 0x03) {
            return Some(Aarch64Insn::MulDiv {
                rd: w & 31,
                rn: (w >> 5) & 31,
                rm: (w >> 16) & 31,
                is_64,
            });
        }
    }

    // Bitfield: UBFM / SBFM (64-bit: N=1, 32-bit: N=0)
    if matches!(w & 0xFFC0_0000, 0xD340_0000 | 0x9340_0000 | 0x5300_0000 | 0x1300_0000) {
        let is_64 = (w >> 31) != 0;
        let immr = (w >> 16) & 63;
        let imms = (w >> 10) & 63;
        if !is_64 && (immr >= 32 || imms >= 32) {
            return None;
        }
        return Some(Aarch64Insn::Bitfield {
            rd: w & 31,
            rn: (w >> 5) & 31,
            is_64,
        });
    }

    // Multiply / MSUB / UMULH / SMULH
    if (w & 0x7FE0_FC00) == 0x1B00_7C00
        || (w & 0x7FE0_8000) == 0x1B00_8000
        || (w & 0xFFE0_FC00) == 0x9BC0_7C00
        || (w & 0xFFE0_FC00) == 0x9B40_7C00
    {
        return Some(Aarch64Insn::MulDiv {
            rd: w & 31,
            rn: (w >> 5) & 31,
            rm: (w >> 16) & 31,
            is_64: (w >> 31) != 0,
        });
    }

    // REV16_32 / REV32 / REV64
    if matches!(w & 0xFFFF_FC00, 0x5AC0_0400 | 0x5AC0_0800 | 0xDAC0_0C00) {
        return Some(Aarch64Insn::Rev {
            rd: w & 31,
            rn: (w >> 5) & 31,
        });
    }

    // Unsigned-offset LDR / STR (B1, B2, B4, B8)
    let ls_opc = w & 0xFFC0_0000;
    if let Some((is_load, width, shift)) = match ls_opc {
        0x3940_0000 => Some((true, 1u8, 0u32)),
        0x7940_0000 => Some((true, 2u8, 1u32)),
        0xB940_0000 => Some((true, 4u8, 2u32)),
        0xF940_0000 => Some((true, 8u8, 3u32)),
        0x3900_0000 => Some((false, 1u8, 0u32)),
        0x7900_0000 => Some((false, 2u8, 1u32)),
        0xB900_0000 => Some((false, 4u8, 2u32)),
        0xF900_0000 => Some((false, 8u8, 3u32)),
        _ => None,
    } {
        let imm12 = (w >> 10) & 0xFFF;
        let byte_off = imm12 << shift;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        return Some(if is_load {
            Aarch64Insn::LdrUoff { rt, rn, byte_off, width }
        } else {
            Aarch64Insn::StrUoff { rt, rn, byte_off, width }
        });
    }

    // LDR Wt, [Xn, Xm, LSL #2]
    if (w & 0xFFE0_FC00) == 0xB860_7800 {
        return Some(Aarch64Insn::Ldr32RegLsl2 {
            rt: w & 31,
            rn: (w >> 5) & 31,
            rm: (w >> 16) & 31,
        });
    }

    // 64-bit STP/LDP (signed offset, pre-index, post-index)
    if let Some((is_load, pre_or_post)) = match w & 0xFFC0_0000 {
        0xA980_0000 => Some((false, true)),  // STP pre
        0xA900_0000 => Some((false, false)), // STP off
        0xA8C0_0000 => Some((true, true)),   // LDP post
        0xA940_0000 => Some((true, false)),  // LDP off
        _ => None,
    } {
        let imm7 = sign_extend((w >> 15) & 0x7F, 7);
        let rt2 = (w >> 10) & 31;
        let rn = (w >> 5) & 31;
        let rt1 = w & 31;
        return Some(if is_load {
            Aarch64Insn::Ldp { rt1, rt2, rn, post_index: pre_or_post, imm_bytes: imm7 * 8 }
        } else {
            Aarch64Insn::Stp { rt1, rt2, rn, pre_index: pre_or_post, imm_bytes: imm7 * 8 }
        });
    }

    None
}

/// Returns the destination register written by `insn`, if any (and `sp_written` flag for SP updates).
fn written_reg(insn: Aarch64Insn) -> (Option<u32>, bool) {
    match insn {
        Aarch64Insn::MovWide { rd, .. }
        | Aarch64Insn::LogicalReg { rd, .. }
        | Aarch64Insn::ShiftVar { rd, .. }
        | Aarch64Insn::Bitfield { rd, .. }
        | Aarch64Insn::MulDiv { rd, .. }
        | Aarch64Insn::Rev { rd, .. } => {
            if rd == 31 { (None, false) } else { (Some(rd), false) }
        }
        Aarch64Insn::AddSubImm { rd, sets_flags, .. } => {
            if sets_flags {
                if rd == 31 { (None, false) } else { (Some(rd), false) }
            } else if rd == X_SP {
                (None, true)
            } else {
                (Some(rd), false)
            }
        }
        Aarch64Insn::AddSubReg { rd, .. } => {
            if rd == 31 { (None, false) } else { (Some(rd), false) }
        }
        Aarch64Insn::LdrUoff { rt, .. } | Aarch64Insn::Ldr32RegLsl2 { rt, .. } => {
            if rt == 31 { (None, false) } else { (Some(rt), false) }
        }
        Aarch64Insn::Stp { rn, pre_index, .. } => (None, pre_index && rn == X_SP),
        Aarch64Insn::Ldp { rn, post_index, .. } => (None, post_index && rn == X_SP),
        Aarch64Insn::Bl { .. } => (Some(X_LR), false),
        _ => (None, false),
    }
}

fn err(code: &'static str, msg: impl Into<String>) -> RuntimeValidationError {
    RuntimeValidationError { code, message: msg.into() }
}

/// Fail-closed validation of a compiled AArch64 unit before `mmap` / execution.
pub fn validate_aarch64_unit(meta: &Aarch64UnitMeta<'_>) -> Result<Aarch64ValidationReport, RuntimeValidationError> {
    let words = meta.words;
    let n = words.len();
    if n < 32 || meta.blocks_start_word > n || meta.common_exit_word >= meta.blocks_start_word {
        return Err(err("A64_LAYOUT", format!("invalid unit layout: words={n}, blocks_start={}", meta.blocks_start_word)));
    }

    // 1. Decode EVERY single 32-bit word against the strict whitelist.
    let mut decoded = Vec::with_capacity(n);
    for (idx, &w) in words.iter().enumerate() {
        let Some(insn) = decode_aarch64(w) else {
            return Err(err(
                "A64_ILLEGAL_INSN",
                format!("word[{idx}] = 0x{w:08x} is outside the whitelisted AArch64 subset"),
            ));
        };
        decoded.push(insn);
    }

    // 2. Verify canonical entry prologue at word 0 and exit epilogue at `common_exit_word`.
    match decoded[0] {
        Aarch64Insn::Stp { rt1: X_FP, rt2: X_LR, rn: X_SP, pre_index: true, imm_bytes: -96 } => {}
        other => return Err(err("A64_PROLOGUE", format!("expected STP fp,lr,[sp,#-96]! at word 0, got {other:?}"))),
    }
    let exit_end = meta.common_exit_word + 20;
    if exit_end > meta.blocks_start_word {
        return Err(err("A64_EPILOGUE", "common_exit_word out of helper region"));
    }
    match (decoded[exit_end - 2], decoded[exit_end - 1]) {
        (
            Aarch64Insn::Ldp { rt1: X_FP, rt2: X_LR, rn: X_SP, post_index: true, imm_bytes: 96 },
            Aarch64Insn::Ret,
        ) => {}
        pair => return Err(err("A64_EPILOGUE", format!("malformed epilogue at common_exit: {pair:?}"))),
    }

    // Build set of whitelisted BL helper entry words
    let mut allowed_bl_targets = [0usize; 9];
    allowed_bl_targets[0] = meta.helper_syscall_word;
    allowed_bl_targets[1..9].copy_from_slice(&meta.helper_addr_table);
    for &t in &allowed_bl_targets {
        if t >= meta.blocks_start_word {
            return Err(err("A64_HELPER_OOB", format!("helper entry {t} outside helper region")));
        }
    }

    // 3. Global branch-target bounds + per-instruction safety checks.
    let mut branches_verified = 0usize;
    let mut prev_helper_blr_ok = false;
    for (idx, &insn) in decoded.iter().enumerate() {
        let in_block = idx >= meta.blocks_start_word;

        // Check PC-relative branch targets
        let rel_target: Option<isize> = match insn {
            Aarch64Insn::B { word_off }
            | Aarch64Insn::Bl { word_off }
            | Aarch64Insn::BCond { word_off, .. }
            | Aarch64Insn::Cbz32 { word_off, .. } => Some((idx as isize) + (word_off as isize)),
            _ => None,
        };
        if let Some(tgt) = rel_target {
            if tgt < 0 || (tgt as usize) >= n {
                return Err(err(
                    "A64_BRANCH_OOB",
                    format!("branch at word[{idx}] targets out-of-bounds word {tgt} (len={n})"),
                ));
            }
            if tgt as usize == idx {
                return Err(err("A64_SELF_BRANCH", format!("zero-offset branch at word[{idx}]")));
            }
            branches_verified += 1;
            if in_block {
                if let Aarch64Insn::Bl { .. } = insn {
                    if !allowed_bl_targets.contains(&(tgt as usize)) {
                        return Err(err(
                            "A64_UNWHITELISTED_BL",
                            format!("basic-block BL at word[{idx}] targets non-helper word {tgt}"),
                        ));
                    }
                }
            }
        }

        // Check BLR (only allowed inside runtime helpers, immediately after loading trampoline_ptr into X16!)
        if let Aarch64Insn::Blr { rn } = insn {
            if in_block {
                return Err(err("A64_BLOCK_BLR", format!("indirect BLR forbidden in basic-block word[{idx}]")));
            }
            if rn != X16 || !prev_helper_blr_ok {
                return Err(err("A64_HELPER_BLR", format!("unauthorized BLR X{rn} at helper word[{idx}]")));
            }
        }
        // Track helper `LDR X16, [X19, #OFF_TRAMPOLINE_PTR]; MOV X0, X19; BLR X16`
        prev_helper_blr_ok = match insn {
            Aarch64Insn::LdrUoff { rt: X16, rn: X_CTX, byte_off: OFF_TRAMPOLINE_PTR, width: 8 } => true,
            Aarch64Insn::LogicalReg { rd: 0, rn: 31, rm: X_CTX, is_64: true } if prev_helper_blr_ok => true,
            _ => false,
        };

        if !in_block {
            continue;
        }

        // 4. Basic-block register preservation: X8/X19/X26/X28/X29/SP MUST NEVER be modified!
        let (wr_reg, sp_mod) = written_reg(insn);
        if sp_mod {
            return Err(err("A64_SP_CLOBBER", format!("basic-block word[{idx}] modifies SP: {insn:?}")));
        }
        if let Some(r) = wr_reg {
            if matches!(r, X8 | X_CTX | X_CODE_BASE | X_PC_TABLE | X_FP) {
                return Err(err(
                    "A64_RESERVED_REG_CLOBBER",
                    format!("basic-block word[{idx}] clobbers reserved register X{r}: {insn:?}"),
                ));
            }
            if r == X_LR && !matches!(insn, Aarch64Insn::Bl { .. }) {
                return Err(err(
                    "A64_LR_CLOBBER",
                    format!("basic-block word[{idx}] clobbers LR outside BL: {insn:?}"),
                ));
            }
        }
        if matches!(insn, Aarch64Insn::Stp { .. } | Aarch64Insn::Ldp { .. } | Aarch64Insn::Ret) {
            return Err(err(
                "A64_BLOCK_STACK_OR_RET",
                format!("basic-block word[{idx}] uses forbidden STP/LDP/RET: {insn:?}"),
            ));
        }

        // 5. Indirect BR in basic-block code MUST follow `ADD Xd, X26, Xd, LSL #2`!
        if let Aarch64Insn::Br { rn } = insn {
            let bounded = idx > meta.blocks_start_word
                && matches!(
                    decoded[idx - 1],
                    Aarch64Insn::AddSubReg {
                        rd,
                        rn: X_CODE_BASE,
                        rm,
                        lsl: 2,
                        is_sub: false,
                        sets_flags: false,
                        is_64: true,
                    } if rd == rn && rm == rn
                );
            if !bounded {
                return Err(err(
                    "A64_UNBOUNDED_BR",
                    format!("basic-block BR X{rn} at word[{idx}] not preceded by ADD X{rn}, X26, X{rn}, LSL #2"),
                ));
            }
        }

        // 6. Memory-access sandboxing inside basic blocks:
        //    Allowed base registers:
        //    - X19 (`ctx`) for whitelisted context fields only,
        //    - X3 (call-frame slot in `ctx.frames[depth]` or `&flat_regions[slot]`, offsets 0..=40),
        //    - X28 (`pc_table`) via `Ldr32RegLsl2`,
        //    - X1 (resolved host pointer from `emit_mem_addr_fast` / `BL helper_addr_*`, offset 0),
        //    - X6 (block-local bounds-checked r10 stack span host base, offset < 4096),
        //    - X7 (block-local bounds-checked non-r10 load span host base, offset < 4096).
        match insn {
            Aarch64Insn::LdrUoff { rn, byte_off, .. } => {
                let ok = (rn == X1 && byte_off == 0)
                    || (rn == X3 && byte_off <= 40 && byte_off % 8 == 0)
                    || ((rn == X6 || rn == X7) && byte_off < 4096)
                    || (rn == X_CTX && matches!(byte_off, OFF_REGION0_LEN | OFF_REGION2_LEN));
                if !ok {
                    return Err(err(
                        "A64_UNSANDBOXED_LOAD",
                        format!("basic-block LDR at word[{idx}] uses unwhitelisted base X{rn} + {byte_off}"),
                    ));
                }
            }
            Aarch64Insn::StrUoff { rn, byte_off, .. } => {
                let ok = (rn == X1 && byte_off == 0)
                    || (rn == X3 && byte_off <= 40 && byte_off % 8 == 0)
                    || (rn == X6 && byte_off < 4096)
                    || (rn == X_CTX
                        && matches!(
                            byte_off,
                            OFF_EXIT_CODE | OFF_NEXT_PC | OFF_SYSCALL_OR_OP | OFF_CB_KIND
                        ));
                if !ok {
                    return Err(err(
                        "A64_UNSANDBOXED_STORE",
                        format!("basic-block STR at word[{idx}] uses unwhitelisted base X{rn} + {byte_off}"),
                    ));
                }
            }
            Aarch64Insn::Ldr32RegLsl2 { rn, .. } => {
                if rn != X_PC_TABLE {
                    return Err(err(
                        "A64_UNSANDBOXED_TABLE_LOAD",
                        format!("basic-block Ldr32RegLsl2 at word[{idx}] uses non-pc_table base X{rn}"),
                    ));
                }
            }
            _ => {}
        }
    }

    // 7. Verify `mem_fault_sites` is strictly sorted ascending and points to valid `BL helper_addr_*` return sites.
    let mut prev_ret = 0u32;
    for (i, &(ret_word, _fault_pc, _cu_refund)) in meta.mem_fault_sites.iter().enumerate() {
        if i > 0 && ret_word <= prev_ret {
            return Err(err(
                "A64_FAULT_SITES_UNSORTED",
                format!("mem_fault_sites[{i}] ret_word={ret_word} <= prev={prev_ret}"),
            ));
        }
        prev_ret = ret_word;
        let rw = ret_word as usize;
        if rw == 0 || rw >= n || rw <= meta.blocks_start_word {
            return Err(err(
                "A64_FAULT_SITE_OOB",
                format!("mem_fault_sites[{i}] ret_word={rw} out of block bounds"),
            ));
        }
        let bl_idx = rw - 1;
        let Aarch64Insn::Bl { word_off } = decoded[bl_idx] else {
            return Err(err(
                "A64_FAULT_SITE_NO_BL",
                format!("mem_fault_sites[{i}] word[{bl_idx}] is not BL (got {:?})", decoded[bl_idx]),
            ));
        };
        let bl_tgt = ((bl_idx as isize) + (word_off as isize)) as usize;
        if !meta.helper_addr_table.contains(&bl_tgt) {
            return Err(err(
                "A64_FAULT_SITE_BAD_HELPER",
                format!("mem_fault_sites[{i}] BL at word[{bl_idx}] targets {bl_tgt}, not helper_addr_table"),
            ));
        }
        // Check guest LDR/STR [X1, #0] occurs at rw (or after up to 4 MOVZ/MOVK imm insns for StImm)
        let mut found_mem_op = false;
        for probe in rw..(rw + 5).min(n) {
            match decoded[probe] {
                Aarch64Insn::LdrUoff { rn: X1, byte_off: 0, .. }
                | Aarch64Insn::StrUoff { rn: X1, byte_off: 0, .. } => {
                    found_mem_op = true;
                    break;
                }
                Aarch64Insn::MovWide { rd: 0, .. } => continue,
                _ => break,
            }
        }
        if !found_mem_op {
            return Err(err(
                "A64_FAULT_SITE_NO_MEMOP",
                format!("mem_fault_sites[{i}] at word[{rw}] not followed by guest LDR/STR [X1, #0]"),
            ));
        }
    }

    // 8. Verify every compiled block in `pc_table` is in-bounds and begins with CU metering (or InvalidInstruction trap).
    let mut blocks_checked = 0usize;
    let mut cu_headers_verified = 0usize;
    for (pc, &w_u32) in meta.pc_table.iter().enumerate() {
        if w_u32 == u32::MAX {
            continue;
        }
        let w = w_u32 as usize;
        if w < meta.blocks_start_word || w + 2 > n {
            return Err(err(
                "A64_PC_TABLE_OOB",
                format!("pc_table[{pc}] = {w} outside block region {}..{n}", meta.blocks_start_word),
            ));
        }
        blocks_checked += 1;
        // Pattern A: `SUBS X20, X20, #ic; B.LT ooc_stub`
        let has_imm_cu = matches!(
            (decoded[w], decoded[w + 1]),
            (
                Aarch64Insn::AddSubImm { rd: X_CU, rn: X_CU, is_sub: true, sets_flags: true, is_64: true, imm12 },
                Aarch64Insn::BCond { cond: 11, .. }
            ) if imm12 > 0
        );
        if has_imm_cu {
            cu_headers_verified += 1;
            continue;
        }
        // Pattern B: `MOVZ/MOVK X0, ic; SUBS X20, X20, X0; B.LT ooc_stub` (huge block >= 4096 insns)
        let mut p = w;
        while p < n && matches!(decoded[p], Aarch64Insn::MovWide { rd: 0, .. }) {
            p += 1;
        }
        let has_reg_cu = p > w
            && p + 1 < n
            && matches!(
                (decoded[p], decoded[p + 1]),
                (
                    Aarch64Insn::AddSubReg { rd: X_CU, rn: X_CU, rm: 0, lsl: 0, is_sub: true, sets_flags: true, is_64: true },
                    Aarch64Insn::BCond { cond: 11, .. }
                )
            );
        if has_reg_cu {
            cu_headers_verified += 1;
            continue;
        }
        // Pattern C: immediate InvalidInstruction trap (`MOV* X0, pc; STR X0, [X19, #OFF_NEXT_PC]`)
        let is_invalid_trap = p > w
            && p < n
            && matches!(
                decoded[p],
                Aarch64Insn::StrUoff { rt: 0, rn: X_CTX, byte_off: OFF_NEXT_PC, width: 8 }
            );
        if !is_invalid_trap {
            return Err(err(
                "A64_MISSING_CU_HEADER",
                format!("block pc={pc} at word[{w}] missing mandatory CU deduction header (got {:?}, {:?})", decoded[w], decoded[w + 1]),
            ));
        }
    }

    Ok(Aarch64ValidationReport {
        words_decoded: n,
        blocks_checked,
        cu_headers_verified,
        branches_verified,
        mem_fault_sites_verified: meta.mem_fault_sites.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64_jit::compile_aarch64_for_validation_test;
    use crate::sbpf_jit::SbpfCompileConfig;

    /// Build a minimal valid sBPF program with coalesced stack ops + standalone loads.
    fn sample_sbpf_program() -> Vec<u8> {
        let mut text = Vec::new();
        // mov64 r0, 42  (0xb7, dst=0, imm=42)
        text.extend_from_slice(&[0xb7, 0x00, 0x00, 0x00, 42, 0, 0, 0]);
        // ldxw r1, [r10 - 4] (0x61, dst=1, src=10, off=-4)
        text.extend_from_slice(&[0x61, 0xa1, 0xfc, 0xff, 0, 0, 0, 0]);
        // stxw [r10 - 8], r0 (0x63, dst=10, src=0, off=-8)
        text.extend_from_slice(&[0x63, 0x0a, 0xf8, 0xff, 0, 0, 0, 0]);
        // ldxw r2, [r1 + 0] (0x61, dst=2, src=1, off=0)
        text.extend_from_slice(&[0x61, 0x12, 0x00, 0x00, 0, 0, 0, 0]);
        // ldxw r3, [r2 + 0] (0x61, dst=3, src=2, off=0)
        text.extend_from_slice(&[0x61, 0x23, 0x00, 0x00, 0, 0, 0, 0]);
        // exit (0x95)
        text.extend_from_slice(&[0x95, 0x00, 0x00, 0x00, 0, 0, 0, 0]);
        text
    }

    #[test]
    fn test_valid_aarch64_unit_passes() {
        let text = sample_sbpf_program();
        let cfg = SbpfCompileConfig::default().with_validation(true);
        let snap = compile_aarch64_for_validation_test(cfg, &text, &[0], true).unwrap();
        let meta = Aarch64UnitMeta {
            words: &snap.words,
            pc_table: &snap.pc_table,
            mem_fault_sites: &snap.mem_fault_sites,
            common_exit_word: snap.common_exit_word,
            return_ok_word: snap.return_ok_word,
            helper_syscall_word: snap.helper_syscall_word,
            helper_resolve_mem_word: snap.helper_resolve_mem_word,
            helper_addr_table: snap.helper_addr_table,
            blocks_start_word: snap.blocks_start_word,
        };
        let rep = validate_aarch64_unit(&meta).expect("valid compiled unit must pass");
        assert!(rep.words_decoded > 50);
        assert_eq!(rep.blocks_checked, 1);
        assert_eq!(rep.cu_headers_verified, 1);
        assert_eq!(rep.mem_fault_sites_verified, 2);
    }

    #[test]
    fn test_negative_mutations_fail_closed() {
        let text = sample_sbpf_program();
        let cfg = SbpfCompileConfig::default();
        let base = compile_aarch64_for_validation_test(cfg, &text, &[0], true).unwrap();
        let run_validate = |words: &[u32], fault_sites: &[(u32, u32, u32)]| {
            validate_aarch64_unit(&Aarch64UnitMeta {
                words,
                pc_table: &base.pc_table,
                mem_fault_sites: fault_sites,
                common_exit_word: base.common_exit_word,
                return_ok_word: base.return_ok_word,
                helper_syscall_word: base.helper_syscall_word,
                helper_resolve_mem_word: base.helper_resolve_mem_word,
                helper_addr_table: base.helper_addr_table,
                blocks_start_word: base.blocks_start_word,
            })
        };

        // 1. Forged SVC #0 (syscall escape)
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD400_0001; // SVC #0
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_ILLEGAL_INSN");

        // 2. Forged MRS X0, TPIDR_EL0 (system register read)
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD53B_D040;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_ILLEGAL_INSN");

        // 3. Forged BRK #0
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD420_0000;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_ILLEGAL_INSN");

        // 4. Forged clobber of X19 (ctx pointer): MOVZ X19, #0
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD280_0013;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_RESERVED_REG_CLOBBER");

        // 5. Forged clobber of SP: SUB SP, SP, #16
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD100_43FF;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_SP_CLOBBER");

        // 6. Out-of-bounds branch B +100000
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0x1400_0000 | 100_000u32;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_BRANCH_OOB");

        // 7. Unauthorized indirect BLR X0 inside basic block
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD63F_0000;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_BLOCK_BLR");

        // 8. Unbounded indirect BR X0 inside basic block
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xD61F_0000;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_UNBOUNDED_BR");

        // 9. Unsandboxed arbitrary load: LDR X0, [X9, #0]
        let mut m = base.words.clone();
        m[base.blocks_start_word + 2] = 0xF940_0120;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_UNSANDBOXED_LOAD");

        // 10. Missing CU deduction header (replace SUBS X20, X20, #4 with MOVZ X0, #0)
        let mut m = base.words.clone();
        m[base.blocks_start_word] = 0xD280_0000;
        assert_eq!(run_validate(&m, &base.mem_fault_sites).unwrap_err().code, "A64_MISSING_CU_HEADER");

        // 11. Unsorted mem_fault_sites
        let mut fs = base.mem_fault_sites.clone();
        fs.reverse();
        assert_eq!(run_validate(&base.words, &fs).unwrap_err().code, "A64_FAULT_SITES_UNSORTED");
    }
}
