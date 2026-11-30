//! Full `solana-sbpf` v0..=v4 compatibility x86-64 JIT backend built directly on
//! `lean-svm-jit`'s verified x86-64 instruction encoder (`x64::Insn`), register allocation
//! (`r0..r10` → `r8, rdi, rsi, r9, r10, r11, rbx, r12, r13, r14, rbp`, `r15` = `ctx`),
//! pooled strict-W^X `NativeCodeBuffer` (on `x86_64`), and verified x86-64 executor (on non-`x86_64`).
//!
//! Architecture (zero external dependencies):
//! - **True single-pass streaming direct byte emitter (`FastEmitter`)**: writes verified x86-64
//!   machine code directly into split `hot` / `cold` buffers with zero intermediate `Vec<SbpfOp>`,
//!   `Vec<Block>`, `Vec<JitItem>`, or per-block `block_ops` allocations; zero double encoding;
//!   direct hot↔cold offset fixups (zero per-block local labels); backward jumps resolved on the
//!   spot; zero-byte fallthrough & `mov64 rX, rX` no-ops.
//! - **Shared L1i-hot leaf helpers**:
//!   - Core epilogue, traps, exact-OOC, and cold slow-mem trampoline emitted at offset 0 of `cold`
//!     so cold stubs resolve backward in 0 fixups.
//!   - On-demand memory resolvers (`LBL_MEM_R_{1,2,4,8}`, `LBL_MEM_W_{1,2,4,8}`) implementing
//!     1-shift (`va >> 32 < 4`) non-account direct dispatch + 2-level unaligned software TLB.
//!   - On-demand syscall, push-frame, exit, and `callx` helpers.
//! - **Zero-scan O(1) Lazy mode** (`compile_borrowed_with_mode(..., lazy = true)`): ~60–90 ns
//!   regardless of program size; zero upfront decoding, partitioning, `memcpy`, or `mmap`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::jit::{
    CTX_CALLX_TBL_OFF, CTX_CALL_DEPTH_OFF, CTX_CU_OFF, CTX_EXIT_CODE_OFF, CTX_NEXT_PC_OFF,
    CTX_NUM_SLOTS_OFF, CTX_REGS_OFF, CTX_SYSCALL_OFF, CTX_TRAMPOLINE_OFF, EXIT_CODE_CONTINUE,
    JitCallFrame, JitRegion, map_reg,
};
use crate::sbpf::{AluOp, EndianKind, JmpCond, MemWidth, Version};
use crate::x64::{self, Cond, Insn as X64Insn, Reg};

// Additional offsets appended after the Lean-frozen 0..3344 prefix of `JitContext`.
pub const CTX_USER_DATA_OFF: i32 = 3344;
pub const CTX_SLOW_MEM_ADDR_OFF: i32 = 3352;
pub const CTX_SLOW_MEM_VAL_OFF: i32 = 3360;
pub const CTX_CB_KIND_OFF: i32 = 3368;
pub const CTX_SLOW_MEM_TAIL_OFF: i32 = 3372;
pub const CTX_FRAMES_PTR_OFF: i32 = 3376;
pub const CTX_TLB_OFF: i32 = 3384;
pub const CTX_SMALL_TLB_OFF: i32 = 5432;
pub const CTX_SLOW_MEM_CALLS_OFF: i32 = 7480;
pub const CTX_FIXED_REGIONS_OFF: i32 = 7488;

pub const TLB_SIZE: usize = 64;
pub const TLB_MASK: i32 = (TLB_SIZE as i32) - 1;

/// 32-byte inline software TLB entry (`write_len = 0` for read-only regions so stores need
/// zero extra writable check/branch on the hot path!).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct TlbEntry {
    pub vaddr: u64,     // +0
    pub read_len: u64,  // +8
    pub write_len: u64, // +16 (== read_len if writable, else 0)
    pub host_ptr: u64,  // +24
}

/// Level-1 bucket index for large regions (`rodata`, `stack`, `heap`, and 1 MiB+ direct-mapped
/// accounts at arbitrary unaligned offsets): `((vm_addr >> 20) ^ (vm_addr >> 28)) & 63`.
#[inline]
pub const fn tlb_bucket(vm_addr: u64) -> usize {
    (((vm_addr >> 20) ^ (vm_addr >> 28)) as usize) & (TLB_SIZE - 1)
}

/// Level-2 bucket index for small direct-mapped accounts (< 64 KiB, e.g., 165-byte SPL Token
/// accounts packed at arbitrary unaligned offsets in the same 1 MiB page):
/// `((vm_addr >> 7) ^ (vm_addr >> 13)) & 63`.
#[inline]
pub const fn small_tlb_bucket(vm_addr: u64) -> usize {
    (((vm_addr >> 7) ^ (vm_addr >> 13)) as usize) & (TLB_SIZE - 1)
}

pub const CB_KIND_SYSCALL: i32 = 0;
pub const CB_KIND_SLOW_MEM: i32 = 1;

/// Exact exit codes returned in `SbpfJitContext::exit_code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SbpfExitCode {
    Ok = 0,
    OutOfCompute = 1,
    DivideByZero = 2,
    DivideOverflow = 3,
    AccessViolation = 4,
    CallDepthExceeded = 5,
    CallOutsideTextSegment = 6,
    ExecutionOverrun = 7,
    UnsupportedInstruction = 8,
    InvalidInstruction = 9,
    SyscallError = 10,
    ExactStepOoc = 11,
    Continue = 0xFFFF_FFFF,
}

impl SbpfExitCode {
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Ok,
            1 => Self::OutOfCompute,
            2 => Self::DivideByZero,
            3 => Self::DivideOverflow,
            4 => Self::AccessViolation,
            5 => Self::CallDepthExceeded,
            6 => Self::CallOutsideTextSegment,
            7 => Self::ExecutionOverrun,
            8 => Self::UnsupportedInstruction,
            9 => Self::InvalidInstruction,
            10 => Self::SyscallError,
            11 => Self::ExactStepOoc,
            0xFFFF_FFFF => Self::Continue,
            _ => Self::UnsupportedInstruction,
        }
    }
}

/// `#[repr(C)]` runtime context shared between host Rust and compiled x86-64 machine code.
/// Offsets `0..3344` are byte-for-byte identical to `crate::jit::JitContext`.
#[repr(C)]
pub struct SbpfJitContext {
    pub cu_remaining: i64,            // offset 0
    pub exit_code: u32,               // offset 8
    pub call_depth: u32,              // offset 12
    pub next_pc: u64,                 // offset 16 (on exit/trap: exact PC; on Continue: target PC)
    pub syscall_or_op: u64,           // offset 24 (syscall hash OR packed (dst<<16 | is_store<<8 | width))
    pub trampoline_ptr: u64,          // offset 32 (unsafe extern "C" fn(ctx_ptr: u64) -> u32)
    pub callx_table: u64,             // offset 40 (*const u32 pc_offsets table of length num_slots, or 0)
    pub num_slots: u64,               // offset 48
    pub regs: [u64; 11],              // offset 56..144
    pub regions: [JitRegion; 4],      // offset 144..272
    pub frames: [JitCallFrame; 64],   // offset 272..3344
    pub user_data: *mut c_void,       // offset 3344
    pub slow_mem_addr: u64,           // offset 3352
    pub slow_mem_val: u64,            // offset 3360
    pub cb_kind: u32,                 // offset 3368 (0 = syscall, 1 = slow_mem)
    pub slow_mem_tail: u32,           // offset 3372 (remaining instructions in block after this mem op)
    pub frames_ptr: u64,              // offset 3376 (pointer to active JitCallFrame array)
    pub tlb: [TlbEntry; TLB_SIZE],        // offset 3384..5432
    pub small_tlb: [TlbEntry; TLB_SIZE],  // offset 5432..7480
    pub slow_mem_calls: u64,              // offset 7480
    pub fixed_regions: [TlbEntry; 4],     // offset 7488..7616
}

impl Default for SbpfJitContext {
    fn default() -> Self {
        Self {
            cu_remaining: 0,
            exit_code: 0,
            call_depth: 0,
            next_pc: 0,
            syscall_or_op: 0,
            trampoline_ptr: 0,
            callx_table: 0,
            num_slots: 0,
            regs: [0u64; 11],
            regions: [JitRegion::default(); 4],
            frames: [JitCallFrame::default(); 64],
            user_data: std::ptr::null_mut(),
            slow_mem_addr: 0,
            slow_mem_val: 0,
            cb_kind: 0,
            slow_mem_tail: 0,
            frames_ptr: 0,
            tlb: [TlbEntry::default(); TLB_SIZE],
            small_tlb: [TlbEntry::default(); TLB_SIZE],
            slow_mem_calls: 0,
            fixed_regions: [TlbEntry::default(); 4],
        }
    }
}

/// Compile configuration passed by `solana-sbpf` `Executable::jit_compile`.
#[derive(Debug, Clone, Copy)]
pub struct SbpfCompileConfig {
    pub version: Version,
    pub text_vaddr: u64,
    pub max_call_depth: usize,
    pub stack_frame_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbpfCompileError {
    UnsupportedInstruction,
    AllocationFailed(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SbpfOp {
    Alu64Imm { op: AluOp, dst: u8, imm: i32 },
    Alu64Reg { op: AluOp, dst: u8, src: u8 },
    Alu32Imm { op: AluOp, dst: u8, imm: i32 },
    Alu32Reg { op: AluOp, dst: u8, src: u8 },
    Endian { kind: EndianKind, dst: u8 },
    Lddw { dst: u8, imm: u64 },
    Ldx { w: MemWidth, dst: u8, src: u8, off: i16 },
    Stx { w: MemWidth, dst: u8, src: u8, off: i16 },
    StImm { w: MemWidth, dst: u8, off: i16, imm: i32 },
    Ja { target_pc: isize },
    Jcc64Imm { cond: JmpCond, dst: u8, target_pc: isize, imm: i32 },
    Jcc64Reg { cond: JmpCond, dst: u8, src: u8, target_pc: isize },
    Jcc32Imm { cond: JmpCond, dst: u8, target_pc: isize, imm: i32 },
    Jcc32Reg { cond: JmpCond, dst: u8, src: u8, target_pc: isize },
    CallImm { target_pc: usize },
    CallSyscall { hash: u32 },
    CallReg { reg: u8 },
    Exit,
    TrapUnsupported,
    TrapInvalid,
}

impl SbpfOp {
    #[inline(always)]
    const fn slots(self) -> usize {
        match self {
            Self::Lddw { .. } => 2,
            _ => 1,
        }
    }

    #[inline(always)]
    const fn is_terminator(self) -> bool {
        matches!(
            self,
            Self::Ja { .. }
                | Self::Jcc64Imm { .. }
                | Self::Jcc64Reg { .. }
                | Self::Jcc32Imm { .. }
                | Self::Jcc32Reg { .. }
                | Self::CallImm { .. }
                | Self::CallSyscall { .. }
                | Self::CallReg { .. }
                | Self::Exit
                | Self::TrapUnsupported
                | Self::TrapInvalid
        )
    }
}

const ALL_GUEST_REGS: [(usize, Reg); 11] = [
    (0, Reg::R8),
    (1, Reg::Rdi),
    (2, Reg::Rsi),
    (3, Reg::R9),
    (4, Reg::R10),
    (5, Reg::R11),
    (6, Reg::Rbx),
    (7, Reg::R12),
    (8, Reg::R13),
    (9, Reg::R14),
    (10, Reg::Rbp),
];

// Global label IDs (< NUM_GLOBAL_LBLS)
const LBL_CODE_BASE: u32 = 0;
const LBL_EPILOGUE: u32 = 1;
const LBL_EPILOGUE_NOSTORE: u32 = 2;
const LBL_TRAP_DIV_ZERO: u32 = 3;
const LBL_TRAP_DIV_OVERFLOW: u32 = 4;
const LBL_TRAP_DEPTH: u32 = 5;
const LBL_TRAP_CALL_OUTSIDE: u32 = 6;
const LBL_TRAP_UNSUPPORTED: u32 = 7;
const LBL_TRAP_INVALID: u32 = 8;
const LBL_EXACT_OOC: u32 = 9;
const LBL_EXACT_OOC_1: u32 = 10;
const LBL_MEM_R_1: u32 = 11;
const LBL_MEM_R_2: u32 = 12;
const LBL_MEM_R_4: u32 = 13;
const LBL_MEM_R_8: u32 = 14;
const LBL_MEM_W_1: u32 = 15;
const LBL_MEM_W_2: u32 = 16;
const LBL_MEM_W_4: u32 = 17;
const LBL_MEM_W_8: u32 = 18;
const LBL_SLOW_MEM_HELPER: u32 = 19;
const LBL_SYSCALL_HELPER: u32 = 20;
const LBL_PUSH_FRAME_HELPER: u32 = 21;
const LBL_EXIT_HELPER: u32 = 22;
const LBL_CALL_REG_HELPER: u32 = 23;
const NUM_GLOBAL_LBLS: usize = 24;

const LBL_BLOCK_BASE: u32 = 32;
const LBL_LOCAL_BASE: u32 = 0x4000_0000;

const OFF_UNSET: u32 = u32::MAX;
const COLD_FLAG: u32 = 0x8000_0000;
const MAX_BUF_BYTES: usize = 0x7FFF_0000;

/// 256-byte lookup table for `scan_leaders`: 1 iff opcode can affect basic-block leaders
/// (`cls == 5`, `cls == 6`, `0x18` LDDW, `0xd4`/`0xdc` Endian).
const CONTROL_OP_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let cls = i & 7;
        if cls == 5 || cls == 6 || i == 0x18 || i == 0xd4 || i == 0xdc {
            t[i] = 1;
        }
        i += 1;
    }
    t
};

#[inline(always)]
const fn mem_resolve_lbl(w: MemWidth, is_store: bool) -> u32 {
    match (w, is_store) {
        (MemWidth::B1, false) => LBL_MEM_R_1,
        (MemWidth::B2, false) => LBL_MEM_R_2,
        (MemWidth::B4, false) => LBL_MEM_R_4,
        (MemWidth::B8, false) => LBL_MEM_R_8,
        (MemWidth::B1, true) => LBL_MEM_W_1,
        (MemWidth::B2, true) => LBL_MEM_W_2,
        (MemWidth::B4, true) => LBL_MEM_W_4,
        (MemWidth::B8, true) => LBL_MEM_W_8,
    }
}

/// Pending mid-block `tail` patch inside `cold` (resolved once the streaming block ends).
#[derive(Clone, Copy)]
struct TailPatch {
    cold_imm_pos: u32,
    step_idx: u32,
    negate: bool,
}

/// True single-pass split `hot`/`cold` direct x86-64 byte emitter.
struct FastEmitter {
    hot: Vec<u8>,
    cold: Vec<u8>,
    /// Label-based fixups inside `hot`: `(patch_pos_in_hot, target_lbl)`.
    fixups_hot: Vec<(u32, u32)>,
    /// Direct offset fixups from `hot` to `cold`: `(patch_pos_in_hot, target_cold_off)`.
    fixups_hot_to_cold: Vec<(u32, u32)>,
    /// Label-based fixups inside `cold`: `(patch_pos_in_cold, target_lbl)`.
    fixups_cold: Vec<(u32, u32)>,
    /// Direct offset fixups from `cold` to `hot`: `(patch_pos_in_cold, target_hot_off)`.
    fixups_cold_to_hot: Vec<(u32, u32)>,
    global_offs: [u32; NUM_GLOBAL_LBLS],
    used_globals: u32,
    /// Block start offsets in `hot` (`0` = unmapped since offset 0 is always prologue).
    pc_offsets: Vec<u32>,
    local_offs: Vec<u32>,
    tail_patches: Vec<TailPatch>,
    /// When `true`, emitting a direct-chaining lazy function/region batch for `LazySbpfArena`:
    /// - Edges to `fallthrough_pc` emit 0 bytes (direct fallthrough).
    /// - Edges to any target in `lazy_batch_leaders` emit a direct intra-batch jump (0 cold stubs).
    /// - Cross-batch edges record `(hot_patch_pos, target_pc)` in `lazy_edges` for direct
    ///   patching (if already compiled in arena) or backpatching (when target compiles later).
    lazy_batch_mode: bool,
    /// Sorted ascending list of block leader PCs included in the current lazy batch.
    lazy_batch_leaders: Vec<usize>,
    /// `(hot_rel32_patch_pos, target_pc)` for intra-batch block jumps in `LazySbpfArena` mode.
    lazy_batch_internal_edges: Vec<(u32, usize)>,
    /// `(hot_rel32_patch_pos, target_pc)` for cross-batch outgoing edges in `LazySbpfArena` mode.
    lazy_edges: Vec<(u32, usize)>,
    eager: bool,
    num_slots: usize,
}

impl FastEmitter {
    fn new(eager: bool, num_slots: usize) -> Self {
        let mut global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        global_offs[LBL_CODE_BASE as usize] = 0;
        // Modest initial capacities avoid 30+ MiB over-allocation on sparse/empty programs while
        // keeping small/medium ELFs allocation-free. In non-eager mode (single adhoc block),
        // keep buffers compact (well below glibc's 128 KiB mmap threshold) to avoid per-miss mmap churn!
        let (hot_cap, cold_cap, fh_cap, fhc_cap, fc_cap, fch_cap) = if eager {
            (
                (num_slots.min(16_384)) * 8 + 256,
                (num_slots.min(16_384)) * 4 + 1024,
                256,
                256,
                64,
                64,
            )
        } else {
            (1024, 512, 32, 32, 16, 16)
        };
        Self {
            hot: Vec::with_capacity(hot_cap),
            cold: Vec::with_capacity(cold_cap),
            fixups_hot: Vec::with_capacity(fh_cap),
            fixups_hot_to_cold: Vec::with_capacity(fhc_cap),
            fixups_cold: Vec::with_capacity(fc_cap),
            fixups_cold_to_hot: Vec::with_capacity(fch_cap),
            global_offs,
            used_globals: 0,
            pc_offsets: if eager { vec![0u32; num_slots] } else { Vec::new() },
            local_offs: Vec::with_capacity(32),
            tail_patches: Vec::with_capacity(16),
            lazy_batch_mode: false,
            lazy_batch_leaders: Vec::new(),
            lazy_batch_internal_edges: Vec::new(),
            lazy_edges: Vec::new(),
            eager,
            num_slots,
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn new_lazy_batch(num_slots: usize, leaders: Vec<usize>, est_insns: usize) -> Self {
        let mut global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        global_offs[LBL_CODE_BASE as usize] = 0;
        // Always stay well below glibc's 128 KiB mmap threshold so allocations hit thread tcache.
        let hot_cap = (est_insns * 16 + 256).min(65_536);
        let cold_cap = (est_insns * 4 + 256).min(16_384);
        let nb = leaders.len();
        Self {
            hot: Vec::with_capacity(hot_cap),
            cold: Vec::with_capacity(cold_cap),
            fixups_hot: Vec::with_capacity(nb * 2 + 16),
            fixups_hot_to_cold: Vec::with_capacity(nb * 2 + 16),
            fixups_cold: Vec::with_capacity(nb + 16),
            fixups_cold_to_hot: Vec::with_capacity(nb + 16),
            global_offs,
            used_globals: 0,
            pc_offsets: Vec::new(),
            local_offs: Vec::with_capacity(32),
            tail_patches: Vec::with_capacity(16),
            lazy_batch_mode: true,
            lazy_batch_leaders: leaders,
            lazy_batch_internal_edges: Vec::with_capacity(nb * 2),
            lazy_edges: Vec::with_capacity(16),
            eager: false,
            num_slots,
        }
    }

    #[inline(always)]
    fn fresh_local(&mut self) -> u32 {
        let idx = self.local_offs.len() as u32;
        self.local_offs.push(OFF_UNSET);
        LBL_LOCAL_BASE + idx
    }

    #[inline(always)]
    fn mark_used(&mut self, lbl: u32) {
        if (lbl as usize) < NUM_GLOBAL_LBLS {
            self.used_globals |= 1u32 << lbl;
        }
    }

    #[inline(always)]
    fn is_used(&self, lbl: u32) -> bool {
        (self.used_globals & (1u32 << lbl)) != 0
    }

    #[inline(always)]
    fn define_hot(&mut self, lbl: u32) {
        let off = self.hot.len() as u32;
        if (lbl as usize) < NUM_GLOBAL_LBLS {
            self.global_offs[lbl as usize] = off;
        } else if lbl >= LBL_LOCAL_BASE {
            self.local_offs[(lbl - LBL_LOCAL_BASE) as usize] = off;
        } else if lbl >= LBL_BLOCK_BASE && self.eager {
            let pc = (lbl - LBL_BLOCK_BASE) as usize;
            if pc < self.pc_offsets.len() {
                self.pc_offsets[pc] = off;
            }
        }
    }

    #[inline(always)]
    fn define_cold(&mut self, lbl: u32) {
        let off = (self.cold.len() as u32) | COLD_FLAG;
        if (lbl as usize) < NUM_GLOBAL_LBLS {
            self.global_offs[lbl as usize] = off;
        } else if lbl >= LBL_LOCAL_BASE {
            self.local_offs[(lbl - LBL_LOCAL_BASE) as usize] = off;
        }
    }

    #[inline(always)]
    fn lookup_defined(&self, lbl: u32) -> u32 {
        if (lbl as usize) < NUM_GLOBAL_LBLS {
            self.global_offs[lbl as usize]
        } else if lbl >= LBL_LOCAL_BASE {
            self.local_offs[(lbl - LBL_LOCAL_BASE) as usize]
        } else if lbl >= LBL_BLOCK_BASE && self.eager {
            let pc = (lbl - LBL_BLOCK_BASE) as usize;
            let o = *self.pc_offsets.get(pc).unwrap_or(&0);
            if o == 0 { OFF_UNSET } else { o }
        } else {
            OFF_UNSET
        }
    }

    #[inline(always)]
    fn emit_hot(&mut self, i: X64Insn) {
        x64::encode_insn(i, &mut self.hot);
    }

    #[inline(always)]
    fn emit_hot_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            x64::encode_insn(i, &mut self.hot);
        }
    }

    #[inline(always)]
    fn emit_cold(&mut self, i: X64Insn) {
        x64::encode_insn(i, &mut self.cold);
    }

    #[inline(always)]
    fn emit_cold_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            x64::encode_insn(i, &mut self.cold);
        }
    }

    #[inline(always)]
    fn jmp_hot(&mut self, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.hot.len() + 1) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) == 0 {
            let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
            self.hot.push(0xE9);
            self.hot.extend_from_slice(&rel.to_le_bytes());
        } else if def != OFF_UNSET {
            self.hot.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            self.fixups_hot_to_cold.push((patch_off, def & !COLD_FLAG));
        } else {
            self.hot.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            self.fixups_hot.push((patch_off, lbl));
        }
    }

    #[inline(always)]
    fn jcc_hot(&mut self, cc: Cond, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.hot.len() + 2) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) == 0 {
            let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
            self.hot.extend_from_slice(&[0x0F, cc.opcode()]);
            self.hot.extend_from_slice(&rel.to_le_bytes());
        } else if def != OFF_UNSET {
            self.hot.extend_from_slice(&[0x0F, cc.opcode(), 0, 0, 0, 0]);
            self.fixups_hot_to_cold.push((patch_off, def & !COLD_FLAG));
        } else {
            self.hot.extend_from_slice(&[0x0F, cc.opcode(), 0, 0, 0, 0]);
            self.fixups_hot.push((patch_off, lbl));
        }
    }

    /// Emit `jcc rel32` in `hot` targeting a known offset in `cold` (zero local label!).
    #[inline(always)]
    fn jcc_hot_to_cold_off(&mut self, cc: Cond, cold_off: u32) {
        let patch_off = (self.hot.len() + 2) as u32;
        self.hot.extend_from_slice(&[0x0F, cc.opcode(), 0, 0, 0, 0]);
        self.fixups_hot_to_cold.push((patch_off, cold_off));
    }

    /// Emit `jcc rel32` placeholder in `hot` and return `patch_off` (caller binds to `cold_off` later).
    #[inline(always)]
    fn jcc_hot_placeholder(&mut self, cc: Cond) -> u32 {
        let patch_off = (self.hot.len() + 2) as u32;
        self.hot.extend_from_slice(&[0x0F, cc.opcode(), 0, 0, 0, 0]);
        patch_off
    }

    #[inline(always)]
    fn call_hot(&mut self, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.hot.len() + 1) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) == 0 {
            let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
            self.hot.push(0xE8);
            self.hot.extend_from_slice(&rel.to_le_bytes());
        } else if def != OFF_UNSET {
            self.hot.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            self.fixups_hot_to_cold.push((patch_off, def & !COLD_FLAG));
        } else {
            self.hot.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            self.fixups_hot.push((patch_off, lbl));
        }
    }

    #[inline(always)]
    fn jmp_cold(&mut self, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.cold.len() + 1) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) != 0 {
            let tgt = def & !COLD_FLAG;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            self.cold.push(0xE9);
            self.cold.extend_from_slice(&rel.to_le_bytes());
        } else if def != OFF_UNSET {
            self.cold.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            self.fixups_cold_to_hot.push((patch_off, def));
        } else {
            self.cold.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            self.fixups_cold.push((patch_off, lbl));
        }
    }

    /// Emit `jmp rel32` in `cold` targeting a known offset in `hot` (zero local label!).
    #[inline(always)]
    fn jmp_cold_to_hot_off(&mut self, hot_off: u32) {
        let patch_off = (self.cold.len() + 1) as u32;
        self.cold.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        self.fixups_cold_to_hot.push((patch_off, hot_off));
    }

    #[inline(always)]
    fn jcc_cold(&mut self, cc: Cond, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.cold.len() + 2) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) != 0 {
            let tgt = def & !COLD_FLAG;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            self.cold.extend_from_slice(&[0x0F, cc.opcode()]);
            self.cold.extend_from_slice(&rel.to_le_bytes());
        } else {
            self.cold.extend_from_slice(&[0x0F, cc.opcode(), 0, 0, 0, 0]);
            self.fixups_cold.push((patch_off, lbl));
        }
    }

    #[inline(always)]
    fn call_cold(&mut self, lbl: u32) {
        self.mark_used(lbl);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.cold.len() + 1) as u32;
        if def != OFF_UNSET && (def & COLD_FLAG) != 0 {
            let tgt = def & !COLD_FLAG;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            self.cold.push(0xE8);
            self.cold.extend_from_slice(&rel.to_le_bytes());
        } else {
            self.cold.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            self.fixups_cold.push((patch_off, lbl));
        }
    }

    #[inline(always)]
    fn lea_code_base_hot(&mut self, dst: Reg) {
        let next_ip = (self.hot.len() + 7) as i64;
        x64::encode_insn(X64Insn::LeaRip(dst, (-next_ip) as i32), &mut self.hot);
    }

    #[inline(always)]
    fn lea_code_base_cold(&mut self, dst: Reg) {
        x64::encode_insn(X64Insn::LeaRip(dst, 0), &mut self.cold);
        let patch_off = (self.cold.len() - 4) as u32;
        self.fixups_cold_to_hot.push((patch_off, 0));
    }

    fn finalize(mut self) -> Result<AssembledUnit, SbpfCompileError> {
        if self.hot.len() >= MAX_BUF_BYTES || self.cold.len() >= MAX_BUF_BYTES {
            return Err(SbpfCompileError::AllocationFailed("emitted code exceeds 2 GiB"));
        }
        let hot_len = self.hot.len() as u32;

        // Direct hot -> cold fixups (no label table lookup!).
        for &(patch_off, cold_tgt) in &self.fixups_hot_to_cold {
            let tgt = hot_len + cold_tgt;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            self.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        // Direct cold -> hot fixups (no label table lookup!).
        for &(patch_off, hot_tgt) in &self.fixups_cold_to_hot {
            let next_ip = hot_len + patch_off + 4;
            let rel = (hot_tgt as i64 - next_ip as i64) as i32;
            let p = patch_off as usize;
            self.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }

        let resolve = |lbl: u32| -> u32 {
            let raw = if (lbl as usize) < NUM_GLOBAL_LBLS {
                self.global_offs[lbl as usize]
            } else if lbl >= LBL_LOCAL_BASE {
                self.local_offs[(lbl - LBL_LOCAL_BASE) as usize]
            } else if lbl >= LBL_BLOCK_BASE && self.eager {
                let pc = (lbl - LBL_BLOCK_BASE) as usize;
                *self.pc_offsets.get(pc).unwrap_or(&0)
            } else {
                0
            };
            if raw == OFF_UNSET {
                0
            } else if (raw & COLD_FLAG) != 0 {
                hot_len + (raw & !COLD_FLAG)
            } else {
                raw
            }
        };

        for &(patch_off, lbl) in &self.fixups_hot {
            let tgt = resolve(lbl);
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            self.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for &(patch_off, lbl) in &self.fixups_cold {
            let tgt = resolve(lbl);
            let next_ip = hot_len + patch_off + 4;
            let rel = (tgt as i64 - next_ip as i64) as i32;
            let p = patch_off as usize;
            self.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }

        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let native = x64::NativeCodeBuffer::from_two_slices(&self.hot, &self.cold)
                .map_err(SbpfCompileError::AllocationFailed)?;
            Ok(AssembledUnit {
                pc_offsets: self.pc_offsets,
                num_slots: self.num_slots,
                native,
            })
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.hot.extend_from_slice(&self.cold);
            Ok(AssembledUnit {
                bytes: self.hot,
                pc_offsets: self.pc_offsets,
                num_slots: self.num_slots,
            })
        }
    }
}

#[inline(always)]
const fn sext32_to_64(imm: i32) -> u64 {
    (imm as i64) as u64
}

#[inline(always)]
const fn zext32(x: u64) -> u64 {
    x & 0xFFFF_FFFF
}

#[inline(always)]
const fn map_jmp_cond(c: JmpCond) -> Cond {
    match c {
        JmpCond::Eq => Cond::E,
        JmpCond::Ne => Cond::Ne,
        JmpCond::Gt => Cond::A,
        JmpCond::Ge => Cond::Ae,
        JmpCond::Lt => Cond::B,
        JmpCond::Le => Cond::Be,
        JmpCond::Sgt => Cond::G,
        JmpCond::Sge => Cond::Ge,
        JmpCond::Slt => Cond::L,
        JmpCond::Sle => Cond::Le,
        JmpCond::Set => Cond::Ne,
    }
}

/// Decode a single sBPF instruction at slot `pc` using a single unaligned u64 load.
#[inline(always)]
fn decode_one(
    ver: Version,
    text: &[u8],
    num_slots: usize,
    pc: usize,
    lookup_syscall: &dyn Fn(u32) -> bool,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> Result<SbpfOp, SbpfCompileError> {
    let off = pc * 8;
    let raw = u64::from_le_bytes(text[off..off + 8].try_into().unwrap());
    let opc = raw as u8;
    let regs = (raw >> 8) as u8;
    let dst = regs & 0x0F;
    let src = regs >> 4;
    let o16 = (raw >> 16) as i16;
    let imm_u = (raw >> 32) as u32;
    let imm_s = imm_u as i32;
    let target_pc = (pc as isize) + 1 + (o16 as isize);

    let op = match opc {
        0x18 if !ver.disable_lddw() => {
            if pc + 1 >= num_slots {
                return Err(SbpfCompileError::UnsupportedInstruction);
            }
            let off2 = (pc + 1) * 8;
            let raw2 = u64::from_le_bytes(text[off2..off2 + 8].try_into().unwrap());
            let imm2_u = (raw2 >> 32) as u32;
            let full = (imm_u as u64) | ((imm2_u as u64) << 32);
            SbpfOp::Lddw { dst, imm: full }
        }
        // Classic LDX
        0x71 if !ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B1, dst, src, off: o16 },
        0x69 if !ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B2, dst, src, off: o16 },
        0x61 if !ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B4, dst, src, off: o16 },
        0x79 if !ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B8, dst, src, off: o16 },
        // Classic STX
        0x73 if !ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B1, dst, src, off: o16 },
        0x6b if !ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B2, dst, src, off: o16 },
        0x63 if !ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B4, dst, src, off: o16 },
        0x7b if !ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B8, dst, src, off: o16 },
        // Classic ST_IMM
        0x72 if !ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B1, dst, off: o16, imm: imm_s },
        0x6a if !ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B2, dst, off: o16, imm: imm_s },
        0x62 if !ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B4, dst, off: o16, imm: imm_s },
        0x7a if !ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B8, dst, off: o16, imm: imm_s },

        // ALU32 IMM
        0x04 => SbpfOp::Alu32Imm { op: AluOp::Add, dst, imm: imm_s },
        0x14 => SbpfOp::Alu32Imm { op: AluOp::Sub, dst, imm: imm_s },
        0x24 if !ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Mul, dst, imm: imm_s },
        0x34 if !ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Div, dst, imm: imm_s },
        0x44 => SbpfOp::Alu32Imm { op: AluOp::Or, dst, imm: imm_s },
        0x54 => SbpfOp::Alu32Imm { op: AluOp::And, dst, imm: imm_s },
        0x64 => SbpfOp::Alu32Imm { op: AluOp::Lsh, dst, imm: imm_s },
        0x74 => SbpfOp::Alu32Imm { op: AluOp::Rsh, dst, imm: imm_s },
        0x84 if !ver.disable_neg() => SbpfOp::Alu32Imm { op: AluOp::Neg, dst, imm: 0 },
        0x94 if !ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Mod, dst, imm: imm_s },
        0xa4 => SbpfOp::Alu32Imm { op: AluOp::Xor, dst, imm: imm_s },
        0xb4 => SbpfOp::Alu32Imm { op: AluOp::Mov, dst, imm: imm_s },
        0xc4 => SbpfOp::Alu32Imm { op: AluOp::Arsh, dst, imm: imm_s },

        // ALU32 REG / V2 moved LDX
        0x0c => SbpfOp::Alu32Reg { op: AluOp::Add, dst, src },
        0x1c => SbpfOp::Alu32Reg { op: AluOp::Sub, dst, src },
        0x2c if ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B1, dst, src, off: o16 },
        0x2c if !ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Mul, dst, src },
        0x3c if ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B2, dst, src, off: o16 },
        0x3c if !ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Div, dst, src },
        0x4c => SbpfOp::Alu32Reg { op: AluOp::Or, dst, src },
        0x5c => SbpfOp::Alu32Reg { op: AluOp::And, dst, src },
        0x6c => SbpfOp::Alu32Reg { op: AluOp::Lsh, dst, src },
        0x7c => SbpfOp::Alu32Reg { op: AluOp::Rsh, dst, src },
        0x8c if ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B4, dst, src, off: o16 },
        0x9c if ver.move_mem_classes() => SbpfOp::Ldx { w: MemWidth::B8, dst, src, off: o16 },
        0x9c if !ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Mod, dst, src },
        0xac => SbpfOp::Alu32Reg { op: AluOp::Xor, dst, src },
        0xbc => SbpfOp::Alu32Reg { op: AluOp::Mov, dst, src },
        0xcc => SbpfOp::Alu32Reg { op: AluOp::Arsh, dst, src },

        // ALU64 IMM / V2 moved ST_IMM
        0x07 => SbpfOp::Alu64Imm { op: AluOp::Add, dst, imm: imm_s },
        0x17 => SbpfOp::Alu64Imm { op: AluOp::Sub, dst, imm: imm_s },
        0x27 if ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B1, dst, off: o16, imm: imm_s },
        0x27 if !ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Mul, dst, imm: imm_s },
        0x37 if ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B2, dst, off: o16, imm: imm_s },
        0x37 if !ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Div, dst, imm: imm_s },
        0x47 => SbpfOp::Alu64Imm { op: AluOp::Or, dst, imm: imm_s },
        0x57 => SbpfOp::Alu64Imm { op: AluOp::And, dst, imm: imm_s },
        0x67 => SbpfOp::Alu64Imm { op: AluOp::Lsh, dst, imm: imm_s },
        0x77 => SbpfOp::Alu64Imm { op: AluOp::Rsh, dst, imm: imm_s },
        0x87 if ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B4, dst, off: o16, imm: imm_s },
        0x87 if !ver.disable_neg() => SbpfOp::Alu64Imm { op: AluOp::Neg, dst, imm: 0 },
        0x97 if ver.move_mem_classes() => SbpfOp::StImm { w: MemWidth::B8, dst, off: o16, imm: imm_s },
        0x97 if !ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Mod, dst, imm: imm_s },
        0xa7 => SbpfOp::Alu64Imm { op: AluOp::Xor, dst, imm: imm_s },
        0xb7 => SbpfOp::Alu64Imm { op: AluOp::Mov, dst, imm: imm_s },
        0xc7 => SbpfOp::Alu64Imm { op: AluOp::Arsh, dst, imm: imm_s },
        0xf7 if ver.disable_lddw() => SbpfOp::Alu64Imm { op: AluOp::Hor64, dst, imm: imm_s },

        // ALU64 REG / V2 moved STX
        0x0f => SbpfOp::Alu64Reg { op: AluOp::Add, dst, src },
        0x1f => SbpfOp::Alu64Reg { op: AluOp::Sub, dst, src },
        0x2f if ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B1, dst, src, off: o16 },
        0x2f if !ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Mul, dst, src },
        0x3f if ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B2, dst, src, off: o16 },
        0x3f if !ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Div, dst, src },
        0x4f => SbpfOp::Alu64Reg { op: AluOp::Or, dst, src },
        0x5f => SbpfOp::Alu64Reg { op: AluOp::And, dst, src },
        0x6f => SbpfOp::Alu64Reg { op: AluOp::Lsh, dst, src },
        0x7f => SbpfOp::Alu64Reg { op: AluOp::Rsh, dst, src },
        0x8f if ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B4, dst, src, off: o16 },
        0x9f if ver.move_mem_classes() => SbpfOp::Stx { w: MemWidth::B8, dst, src, off: o16 },
        0x9f if !ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Mod, dst, src },
        0xaf => SbpfOp::Alu64Reg { op: AluOp::Xor, dst, src },
        0xbf => SbpfOp::Alu64Reg { op: AluOp::Mov, dst, src },
        0xcf => SbpfOp::Alu64Reg { op: AluOp::Arsh, dst, src },

        // Class 0x06 / 0x0E: V2 PQR vs V3/V4 JMP32
        0x16 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Eq, dst, target_pc, imm: imm_s },
        0x1e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Eq, dst, src, target_pc },
        0x26 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Gt, dst, target_pc, imm: imm_s },
        0x2e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Gt, dst, src, target_pc },
        0x36 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Uhmul, dst, imm: imm_s },
        0x36 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Ge, dst, target_pc, imm: imm_s },
        0x3e if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Uhmul, dst, src },
        0x3e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Ge, dst, src, target_pc },
        0x46 if ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Div, dst, imm: imm_s },
        0x46 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Set, dst, target_pc, imm: imm_s },
        0x4e if ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Div, dst, src },
        0x4e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Set, dst, src, target_pc },
        0x56 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Div, dst, imm: imm_s },
        0x56 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Ne, dst, target_pc, imm: imm_s },
        0x5e if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Div, dst, src },
        0x5e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Ne, dst, src, target_pc },
        0x66 if ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Mod, dst, imm: imm_s },
        0x66 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Sgt, dst, target_pc, imm: imm_s },
        0x6e if ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Mod, dst, src },
        0x6e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Sgt, dst, src, target_pc },
        0x76 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Mod, dst, imm: imm_s },
        0x76 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Sge, dst, target_pc, imm: imm_s },
        0x7e if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Mod, dst, src },
        0x7e if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Sge, dst, src, target_pc },
        0x86 if ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Mul, dst, imm: imm_s },
        0x8e if ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Mul, dst, src },
        0x96 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Mul, dst, imm: imm_s },
        0x9e if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Mul, dst, src },
        0xa6 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Lt, dst, target_pc, imm: imm_s },
        0xae if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Lt, dst, src, target_pc },
        0xb6 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Shmul, dst, imm: imm_s },
        0xb6 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Le, dst, target_pc, imm: imm_s },
        0xbe if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Shmul, dst, src },
        0xbe if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Le, dst, src, target_pc },
        0xc6 if ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Sdiv, dst, imm: imm_s },
        0xc6 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Slt, dst, target_pc, imm: imm_s },
        0xce if ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Sdiv, dst, src },
        0xce if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Slt, dst, src, target_pc },
        0xd6 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Sdiv, dst, imm: imm_s },
        0xd6 if ver.enable_jmp32() => SbpfOp::Jcc32Imm { cond: JmpCond::Sle, dst, target_pc, imm: imm_s },
        0xde if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Sdiv, dst, src },
        0xde if ver.enable_jmp32() => SbpfOp::Jcc32Reg { cond: JmpCond::Sle, dst, src, target_pc },
        0xe6 if ver.enable_pqr() => SbpfOp::Alu32Imm { op: AluOp::Smod, dst, imm: imm_s },
        0xee if ver.enable_pqr() => SbpfOp::Alu32Reg { op: AluOp::Smod, dst, src },
        0xf6 if ver.enable_pqr() => SbpfOp::Alu64Imm { op: AluOp::Smod, dst, imm: imm_s },
        0xfe if ver.enable_pqr() => SbpfOp::Alu64Reg { op: AluOp::Smod, dst, src },

        // Endianness
        0xd4 if !ver.disable_le() => match imm_u {
            16 => SbpfOp::Endian { kind: EndianKind::Le16, dst },
            32 => SbpfOp::Endian { kind: EndianKind::Le32, dst },
            64 => SbpfOp::Endian { kind: EndianKind::Le64, dst },
            _ => SbpfOp::TrapInvalid,
        },
        0xdc => match imm_u {
            16 => SbpfOp::Endian { kind: EndianKind::Be16, dst },
            32 => SbpfOp::Endian { kind: EndianKind::Be32, dst },
            64 => SbpfOp::Endian { kind: EndianKind::Be64, dst },
            _ => SbpfOp::TrapInvalid,
        },

        // JMP64
        0x05 => SbpfOp::Ja { target_pc },
        0x15 => SbpfOp::Jcc64Imm { cond: JmpCond::Eq, dst, target_pc, imm: imm_s },
        0x25 => SbpfOp::Jcc64Imm { cond: JmpCond::Gt, dst, target_pc, imm: imm_s },
        0x35 => SbpfOp::Jcc64Imm { cond: JmpCond::Ge, dst, target_pc, imm: imm_s },
        0x45 => SbpfOp::Jcc64Imm { cond: JmpCond::Set, dst, target_pc, imm: imm_s },
        0x55 => SbpfOp::Jcc64Imm { cond: JmpCond::Ne, dst, target_pc, imm: imm_s },
        0x65 => SbpfOp::Jcc64Imm { cond: JmpCond::Sgt, dst, target_pc, imm: imm_s },
        0x75 => SbpfOp::Jcc64Imm { cond: JmpCond::Sge, dst, target_pc, imm: imm_s },
        0xa5 => SbpfOp::Jcc64Imm { cond: JmpCond::Lt, dst, target_pc, imm: imm_s },
        0xb5 => SbpfOp::Jcc64Imm { cond: JmpCond::Le, dst, target_pc, imm: imm_s },
        0xc5 => SbpfOp::Jcc64Imm { cond: JmpCond::Slt, dst, target_pc, imm: imm_s },
        0xd5 => SbpfOp::Jcc64Imm { cond: JmpCond::Sle, dst, target_pc, imm: imm_s },
        0x1d => SbpfOp::Jcc64Reg { cond: JmpCond::Eq, dst, src, target_pc },
        0x2d => SbpfOp::Jcc64Reg { cond: JmpCond::Gt, dst, src, target_pc },
        0x3d => SbpfOp::Jcc64Reg { cond: JmpCond::Ge, dst, src, target_pc },
        0x4d => SbpfOp::Jcc64Reg { cond: JmpCond::Set, dst, src, target_pc },
        0x5d => SbpfOp::Jcc64Reg { cond: JmpCond::Ne, dst, src, target_pc },
        0x6d => SbpfOp::Jcc64Reg { cond: JmpCond::Sgt, dst, src, target_pc },
        0x7d => SbpfOp::Jcc64Reg { cond: JmpCond::Sge, dst, src, target_pc },
        0xad => SbpfOp::Jcc64Reg { cond: JmpCond::Lt, dst, src, target_pc },
        0xbd => SbpfOp::Jcc64Reg { cond: JmpCond::Le, dst, src, target_pc },
        0xcd => SbpfOp::Jcc64Reg { cond: JmpCond::Slt, dst, src, target_pc },
        0xdd => SbpfOp::Jcc64Reg { cond: JmpCond::Sle, dst, src, target_pc },

        // CALL_IMM
        0x85 => {
            let mut resolved = None;
            if !ver.static_syscalls() || src == 0 {
                if lookup_syscall(imm_u) {
                    resolved = Some(SbpfOp::CallSyscall { hash: imm_u });
                }
            }
            if ver.static_syscalls() {
                let tgt = (pc as i64).saturating_add(1).saturating_add(imm_s as i64);
                if tgt >= 0 && (tgt as usize) < num_slots && src == 1 {
                    resolved = Some(SbpfOp::CallImm {
                        target_pc: tgt as usize,
                    });
                }
            } else if resolved.is_none() {
                if let Some(tgt) = lookup_internal(imm_u) {
                    resolved = Some(SbpfOp::CallImm { target_pc: tgt });
                }
            }
            resolved.unwrap_or(SbpfOp::TrapUnsupported)
        }

        // CALL_REG
        0x8d => {
            let reg = if ver.callx_uses_src() {
                src
            } else if ver.callx_uses_dst() {
                dst
            } else {
                if imm_u > 10 {
                    return Err(SbpfCompileError::UnsupportedInstruction);
                }
                imm_u as u8
            };
            SbpfOp::CallReg { reg }
        }

        // EXIT
        0x95 => SbpfOp::Exit,

        _ => return Err(SbpfCompileError::UnsupportedInstruction),
    };
    Ok(op)
}

#[inline(always)]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
fn get_bit(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

/// Fast LUT-accelerated bitset scan over raw `.text` (`num_slots / 8` bytes, L2-resident even for 10 MiB).
fn scan_leaders(
    ver: Version,
    text: &[u8],
    num_slots: usize,
    entry_pc: usize,
    lookup_syscall: &dyn Fn(u32) -> bool,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> Result<(Vec<u64>, Vec<usize>), SbpfCompileError> {
    let mut leaders = vec![0u64; (num_slots + 63) / 64];
    let mut lddw_second_slots = Vec::new();
    if num_slots == 0 {
        return Ok((leaders, lddw_second_slots));
    }
    set_bit(&mut leaders, 0);
    if entry_pc < num_slots {
        set_bit(&mut leaders, entry_pc);
    }

    let enable_jmp32 = ver.enable_jmp32();
    let disable_lddw = ver.disable_lddw();
    let static_syscalls = ver.static_syscalls();

    let mut pc = 0usize;
    while pc < num_slots {
        let off = pc * 8;
        let opc = text[off];
        if CONTROL_OP_LUT[opc as usize] == 0 {
            pc += 1;
            continue;
        }
        if opc == 0x18 {
            if !disable_lddw {
                if pc + 1 >= num_slots {
                    return Err(SbpfCompileError::UnsupportedInstruction);
                }
                set_bit(&mut leaders, pc + 1);
                lddw_second_slots.push(pc + 1);
                pc += 2;
                continue;
            }
            pc += 1;
            continue;
        }
        let cls = opc & 0x07;
        if cls == 0x05 {
            if opc == 0x85 {
                let src = text[off + 1] >> 4;
                let imm_u = u32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
                if static_syscalls {
                    if src == 1 {
                        let tgt = (pc as i64).saturating_add(1).saturating_add((imm_u as i32) as i64);
                        if tgt >= 0 && (tgt as usize) < num_slots {
                            set_bit(&mut leaders, tgt as usize);
                        }
                    }
                } else if !lookup_syscall(imm_u) {
                    if let Some(tgt) = lookup_internal(imm_u) {
                        if tgt < num_slots {
                            set_bit(&mut leaders, tgt);
                        }
                    }
                }
                if pc + 1 < num_slots {
                    set_bit(&mut leaders, pc + 1);
                }
            } else if opc == 0x8d || opc == 0x95 {
                if pc + 1 < num_slots {
                    set_bit(&mut leaders, pc + 1);
                }
            } else {
                let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
                let tgt = (pc as isize) + 1 + (o16 as isize);
                if tgt >= 0 && (tgt as usize) < num_slots {
                    set_bit(&mut leaders, tgt as usize);
                }
                if pc + 1 < num_slots {
                    set_bit(&mut leaders, pc + 1);
                }
            }
        } else if cls == 0x06 && enable_jmp32 {
            let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
            let tgt = (pc as isize) + 1 + (o16 as isize);
            if tgt >= 0 && (tgt as usize) < num_slots {
                set_bit(&mut leaders, tgt as usize);
            }
            if pc + 1 < num_slots {
                set_bit(&mut leaders, pc + 1);
            }
        } else if opc == 0xd4 || opc == 0xdc {
            let imm_u = u32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
            if imm_u != 16 && imm_u != 32 && imm_u != 64 && pc + 1 < num_slots {
                set_bit(&mut leaders, pc + 1);
            }
        }
        pc += 1;
    }

    Ok((leaders, lddw_second_slots))
}

fn emit_load_guest_regs_hot(e: &mut FastEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit_hot(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_load_guest_regs_cold(e: &mut FastEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit_cold(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_store_guest_regs_cold(e: &mut FastEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit_cold(X64Insn::Store64(Reg::R15, xr, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_prologue(e: &mut FastEmitter) {
    e.emit_hot_all(&[
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::Rbp),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::PushReg(Reg::R14),
        X64Insn::PushReg(Reg::R15),
        X64Insn::PushReg(Reg::Rax),
        X64Insn::MovRR64(Reg::R15, Reg::Rdi),
    ]);
    emit_load_guest_regs_hot(e);
}

/// Emit compact core cold helpers (~240 bytes) at offset 0 of `cold` BEFORE compiling blocks.
/// Because these are already defined in `cold`, EVERY cold OOC stub, trap stub, and slow-mem call
/// resolves backward in place with ZERO entries added to `fixups_cold`!
fn emit_core_cold_helpers(e: &mut FastEmitter) {
    // Epilogues
    e.define_cold(LBL_EPILOGUE);
    emit_store_guest_regs_cold(e);
    e.define_cold(LBL_EPILOGUE_NOSTORE);
    e.emit_cold_all(&[
        X64Insn::PopReg(Reg::Rax),
        X64Insn::PopReg(Reg::R15),
        X64Insn::PopReg(Reg::R14),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbp),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::Ret,
    ]);

    // ExactStepOoc helpers (k > 1 and k == 1)
    e.define_cold(LBL_EXACT_OOC);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::R15, CTX_CU_OFF),
        X64Insn::AddRR64(Reg::Rdx, Reg::Rcx),
        X64Insn::Store64(Reg::R15, Reg::Rdx, CTX_CU_OFF),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
        X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            SbpfExitCode::ExactStepOoc as i32,
        ),
    ]);
    e.jmp_cold(LBL_EPILOGUE);

    e.define_cold(LBL_EXACT_OOC_1);
    e.emit_cold_all(&[
        X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, -1),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
        X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            SbpfExitCode::ExactStepOoc as i32,
        ),
    ]);
    e.jmp_cold(LBL_EPILOGUE);

    // Trap stubs (each expects Rax = fault_pc)
    for &(lbl, code) in &[
        (LBL_TRAP_DIV_ZERO, SbpfExitCode::DivideByZero),
        (LBL_TRAP_DIV_OVERFLOW, SbpfExitCode::DivideOverflow),
        (LBL_TRAP_DEPTH, SbpfExitCode::CallDepthExceeded),
        (LBL_TRAP_CALL_OUTSIDE, SbpfExitCode::CallOutsideTextSegment),
        (LBL_TRAP_UNSUPPORTED, SbpfExitCode::UnsupportedInstruction),
        (LBL_TRAP_INVALID, SbpfExitCode::InvalidInstruction),
    ] {
        e.define_cold(lbl);
        e.emit_cold_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, code as i32),
        ]);
        e.jmp_cold(LBL_EPILOGUE);
    }
}

fn emit_mem_resolve_helper(e: &mut FastEmitter, w: MemWidth, is_store: bool) {
    let lbl = mem_resolve_lbl(w, is_store);
    e.define_cold(lbl);
    let width_i32 = w.bytes() as i32;
    let fixed_len_off = if is_store { CTX_FIXED_REGIONS_OFF + 16 } else { CTX_FIXED_REGIONS_OFF + 8 };
    let l1_len_off = if is_store { CTX_TLB_OFF + 16 } else { CTX_TLB_OFF + 8 };
    let l2_len_off = if is_store { CTX_SMALL_TLB_OFF + 16 } else { CTX_SMALL_TLB_OFF + 8 };

    let fixed_miss_lbl = e.fresh_local();
    let acct_tlb_lbl = e.fresh_local();
    let l2_probe_lbl = e.fresh_local();
    let slow_miss_lbl = e.fresh_local();
    let hit_lbl = e.fresh_local();

    // 1. Non-account 1-shift direct dispatch (`vm_addr >> 32 < 4`: rodata/stack/heap).
    e.emit_cold_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 32),
        X64Insn::CmpImm64(Reg::Rcx, 4),
    ]);
    e.jcc_cold(Cond::Ae, acct_tlb_lbl);
    e.emit_cold_all(&[
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::B, fixed_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, fixed_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_cold(Cond::B, fixed_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::A, fixed_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_FIXED_REGIONS_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
    ]);
    e.jmp_cold(hit_lbl);

    e.define_cold(fixed_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
    ]);

    // 2. Level-1 64-entry account software TLB (`((va>>20)^(va>>28)) & 63`).
    e.define_cold(acct_tlb_lbl);
    e.emit_cold_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 20),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rdx, 28),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_TLB_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::B, l2_probe_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l1_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_cold(Cond::B, l2_probe_lbl);
    e.emit_cold_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::A, l2_probe_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
    ]);
    e.jmp_cold(hit_lbl);

    // 3. Level-2 64-entry small-account software TLB (`((va>>7)^(va>>13)) & 63`).
    e.define_cold(l2_probe_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_TLB_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 7),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rdx, 13),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::B, slow_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l2_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_cold(Cond::B, slow_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_cold(Cond::A, slow_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_SMALL_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
    ]);

    e.define_cold(hit_lbl);
    e.emit_cold_all(&[X64Insn::TestRR64(Reg::Rax, Reg::Rax), X64Insn::Ret]);

    e.define_cold(slow_miss_lbl);
    e.emit_cold_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_ADDR_OFF),
        X64Insn::XorRR32(Reg::Rax, Reg::Rax),
        X64Insn::Ret,
    ]);
}

/// Emit on-demand shared helpers in `cold` (only those actually referenced by the program!).
fn emit_optional_cold_helpers(cfg: SbpfCompileConfig, e: &mut FastEmitter) {
    for &(w, is_store) in &[
        (MemWidth::B1, false),
        (MemWidth::B2, false),
        (MemWidth::B4, false),
        (MemWidth::B8, false),
        (MemWidth::B1, true),
        (MemWidth::B2, true),
        (MemWidth::B4, true),
        (MemWidth::B8, true),
    ] {
        if e.is_used(mem_resolve_lbl(w, is_store)) {
            emit_mem_resolve_helper(e, w, is_store);
        }
    }

    if e.is_used(LBL_SLOW_MEM_HELPER) {
        let err_lbl = e.fresh_local();
        e.define_cold(LBL_SLOW_MEM_HELPER);
        e.emit_cold_all(&[
            X64Insn::PushReg(Reg::Rax),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::Store64(Reg::R15, Reg::Rcx, CTX_SYSCALL_OFF),
            X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_SLOW_MEM_TAIL_OFF),
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_CU_OFF),
            X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_CU_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_SLOW_MEM),
        ]);
        emit_store_guest_regs_cold(e);
        e.emit_cold_all(&[
            X64Insn::MovRR64(Reg::Rdi, Reg::R15),
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
            X64Insn::CallReg(Reg::Rax),
            X64Insn::TestRR32(Reg::Rax, Reg::Rax),
        ]);
        e.jcc_cold(Cond::Ne, err_lbl);
        emit_load_guest_regs_cold(e);
        e.emit_cold_all(&[
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_SLOW_MEM_VAL_OFF),
            X64Insn::PopReg(Reg::Rcx),
            X64Insn::Ret,
        ]);
        e.define_cold(err_lbl);
        e.emit_cold_all(&[X64Insn::PopReg(Reg::Rcx), X64Insn::PopReg(Reg::Rcx)]);
        e.jmp_cold(LBL_EPILOGUE_NOSTORE);
    }

    if e.is_used(LBL_SYSCALL_HELPER) {
        let err_lbl = e.fresh_local();
        e.define_cold(LBL_SYSCALL_HELPER);
        e.emit_cold_all(&[
            X64Insn::PushReg(Reg::Rax),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SYSCALL_OFF),
            X64Insn::Store64(Reg::R15, Reg::Rcx, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_SYSCALL),
        ]);
        emit_store_guest_regs_cold(e);
        e.emit_cold_all(&[
            X64Insn::MovRR64(Reg::Rdi, Reg::R15),
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
            X64Insn::CallReg(Reg::Rax),
            X64Insn::TestRR32(Reg::Rax, Reg::Rax),
        ]);
        e.jcc_cold(Cond::Ne, err_lbl);
        emit_load_guest_regs_cold(e);
        e.emit_cold_all(&[X64Insn::PopReg(Reg::Rcx), X64Insn::Ret]);
        e.define_cold(err_lbl);
        e.emit_cold_all(&[X64Insn::PopReg(Reg::Rcx), X64Insn::PopReg(Reg::Rcx)]);
        e.jmp_cold(LBL_EPILOGUE_NOSTORE);
    }

    if e.is_used(LBL_CALL_REG_HELPER) {
        e.define_cold(LBL_CALL_REG_HELPER);
        e.emit_cold(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF));
        e.call_cold(LBL_PUSH_FRAME_HELPER);
        let in_bounds = e.fresh_local();
        e.emit_cold_all(&[
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_SLOW_MEM_ADDR_OFF),
            X64Insn::MovImm64(Reg::Rcx, cfg.text_vaddr),
            X64Insn::SubRR64(Reg::Rax, Reg::Rcx),
            X64Insn::ShrImm64(Reg::Rax, 3),
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
            X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
        ]);
        e.jcc_cold(Cond::B, in_bounds);
        e.emit_cold(X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF));
        e.jmp_cold(LBL_TRAP_CALL_OUTSIDE);

        e.define_cold(in_bounds);
        let miss = e.fresh_local();
        if e.eager {
            e.emit_cold_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc_cold(Cond::E, miss);
            e.emit_cold_all(&[
                X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                X64Insn::ShlImm64(Reg::Rdx, 2),
                X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                X64Insn::Load32(Reg::Rdx, Reg::Rcx, 0),
                X64Insn::TestRR32(Reg::Rdx, Reg::Rdx),
            ]);
            e.jcc_cold(Cond::E, miss);
            e.lea_code_base_cold(Reg::Rcx);
            e.emit_cold_all(&[X64Insn::AddRR64(Reg::Rcx, Reg::Rdx), X64Insn::JmpReg(Reg::Rcx)]);
        }
        e.define_cold(miss);
        e.emit_cold_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp_cold(LBL_EPILOGUE);
    }

    if e.is_used(LBL_PUSH_FRAME_HELPER) {
        e.define_cold(LBL_PUSH_FRAME_HELPER);
        if cfg.max_call_depth <= 1 {
            e.emit_cold_all(&[
                X64Insn::Load32(Reg::Rdx, Reg::R15, CTX_CALL_DEPTH_OFF),
                X64Insn::AddImm32(Reg::Rdx, 1),
                X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
                X64Insn::PopReg(Reg::Rdx),
            ]);
            e.jmp_cold(LBL_TRAP_DEPTH);
        } else {
            let ok = e.fresh_local();
            e.emit_cold_all(&[
                X64Insn::Load32(Reg::Rdx, Reg::R15, CTX_CALL_DEPTH_OFF),
                X64Insn::AddImm32(Reg::Rdx, 1),
                X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
                X64Insn::CmpImm32(Reg::Rdx, cfg.max_call_depth as i32),
            ]);
            e.jcc_cold(Cond::B, ok);
            e.emit_cold(X64Insn::PopReg(Reg::Rdx));
            e.jmp_cold(LBL_TRAP_DEPTH);

            e.define_cold(ok);
            e.emit_cold_all(&[
                X64Insn::SubImm32(Reg::Rdx, 1),
                X64Insn::MovImm32(Reg::Rax, 48),
                X64Insn::ImulRR64(Reg::Rdx, Reg::Rax),
                X64Insn::Load64(Reg::Rax, Reg::R15, CTX_FRAMES_PTR_OFF),
                X64Insn::AddRR64(Reg::Rdx, Reg::Rax),
                X64Insn::Store64(Reg::Rdx, Reg::Rbx, 0),
                X64Insn::Store64(Reg::Rdx, Reg::R12, 8),
                X64Insn::Store64(Reg::Rdx, Reg::R13, 16),
                X64Insn::Store64(Reg::Rdx, Reg::R14, 24),
                X64Insn::Store64(Reg::Rdx, Reg::Rbp, 32),
                X64Insn::Store64(Reg::Rdx, Reg::Rcx, 40),
            ]);
            if !cfg.version.manual_stack_frame_bump() && cfg.stack_frame_size != 0 {
                e.emit_cold(X64Insn::AddImm64(Reg::Rbp, cfg.stack_frame_size as i32));
            }
            e.emit_cold(X64Insn::Ret);
        }
    }

    if e.is_used(LBL_EXIT_HELPER) {
        let pop_lbl = e.fresh_local();
        e.define_cold(LBL_EXIT_HELPER);
        e.emit_cold_all(&[
            X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
            X64Insn::TestRR32(Reg::Rcx, Reg::Rcx),
        ]);
        e.jcc_cold(Cond::Ne, pop_lbl);
        e.emit_cold_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, SbpfExitCode::Ok as i32),
        ]);
        e.jmp_cold(LBL_EPILOGUE);

        e.define_cold(pop_lbl);
        e.emit_cold_all(&[
            X64Insn::SubImm32(Reg::Rcx, 1),
            X64Insn::Store32(Reg::R15, Reg::Rcx, CTX_CALL_DEPTH_OFF),
            X64Insn::MovImm32(Reg::Rdx, 48),
            X64Insn::ImulRR64(Reg::Rcx, Reg::Rdx),
            X64Insn::Load64(Reg::Rdx, Reg::R15, CTX_FRAMES_PTR_OFF),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
            X64Insn::Load64(Reg::Rbx, Reg::Rcx, 0),
            X64Insn::Load64(Reg::R12, Reg::Rcx, 8),
            X64Insn::Load64(Reg::R13, Reg::Rcx, 16),
            X64Insn::Load64(Reg::R14, Reg::Rcx, 24),
            X64Insn::Load64(Reg::Rbp, Reg::Rcx, 32),
            X64Insn::Load64(Reg::Rax, Reg::Rcx, 40),
        ]);
        let miss = e.fresh_local();
        if e.eager {
            e.emit_cold_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
            ]);
            e.jcc_cold(Cond::Ae, miss);
            e.emit_cold_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc_cold(Cond::E, miss);
            e.emit_cold_all(&[
                X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                X64Insn::ShlImm64(Reg::Rdx, 2),
                X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                X64Insn::Load32(Reg::Rdx, Reg::Rcx, 0),
                X64Insn::TestRR32(Reg::Rdx, Reg::Rdx),
            ]);
            e.jcc_cold(Cond::E, miss);
            e.lea_code_base_cold(Reg::Rcx);
            e.emit_cold_all(&[X64Insn::AddRR64(Reg::Rcx, Reg::Rdx), X64Insn::JmpReg(Reg::Rcx)]);
        }
        e.define_cold(miss);
        e.emit_cold_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp_cold(LBL_EPILOGUE);
    }
}

/// Emit a terminating trap directly in `hot` (only reached as block terminator so tail == 0!).
#[inline(always)]
fn emit_trap_hot_zero_tail(e: &mut FastEmitter, fault_pc: usize, trap_lbl: u32) {
    e.emit_hot(X64Insn::MovImm32(Reg::Rax, fault_pc as u32));
    e.jmp_hot(trap_lbl);
}

/// Emit a cold mid-block trap stub with a deferred `-tail` patch; returns its `cold` offset.
#[inline(always)]
fn emit_trap_cold_stub(e: &mut FastEmitter, fault_pc: usize, step_idx: u32, trap_lbl: u32) -> u32 {
    let cold_off = e.cold.len() as u32;
    e.emit_cold(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, 0));
    let imm_pos = (e.cold.len() - 4) as u32;
    e.tail_patches.push(TailPatch {
        cold_imm_pos: imm_pos,
        step_idx,
        negate: true,
    });
    e.emit_cold(X64Insn::MovImm32(Reg::Rax, fault_pc as u32));
    e.jmp_cold(trap_lbl);
    cold_off
}

fn emit_udiv64(e: &mut FastEmitter, dst: Reg, is_mod: bool, pc: usize, step_idx: u32) {
    let div0_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_ZERO);
    e.emit_hot(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc_hot_to_cold_off(Cond::E, div0_off);
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_udiv32(e: &mut FastEmitter, dst: Reg, is_mod: bool, pc: usize, step_idx: u32) {
    let div0_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_ZERO);
    e.emit_hot(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc_hot_to_cold_off(Cond::E, div0_off);
    e.emit_hot_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv64(e: &mut FastEmitter, dst: Reg, is_mod: bool, pc: usize, step_idx: u32) {
    let div0_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_ZERO);
    let ovf_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_OVERFLOW);
    let do_div = e.fresh_local();
    e.emit_hot(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc_hot_to_cold_off(Cond::E, div0_off);
    e.emit_hot(X64Insn::CmpImm64(Reg::Rcx, -1));
    e.jcc_hot(Cond::Ne, do_div);
    e.emit_hot_all(&[
        X64Insn::MovImm64(Reg::Rdx, 0x8000_0000_0000_0000),
        X64Insn::CmpRR64(dst, Reg::Rdx),
    ]);
    e.jcc_hot_to_cold_off(Cond::E, ovf_off);
    e.define_hot(do_div);
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::Cqo,
        X64Insn::Idiv64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv32(e: &mut FastEmitter, dst: Reg, is_mod: bool, pc: usize, step_idx: u32) {
    let div0_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_ZERO);
    let ovf_off = emit_trap_cold_stub(e, pc, step_idx, LBL_TRAP_DIV_OVERFLOW);
    let do_div = e.fresh_local();
    e.emit_hot(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc_hot_to_cold_off(Cond::E, div0_off);
    e.emit_hot(X64Insn::CmpImm32(Reg::Rcx, -1));
    e.jcc_hot(Cond::Ne, do_div);
    e.emit_hot(X64Insn::CmpImm32(dst, i32::MIN));
    e.jcc_hot_to_cold_off(Cond::E, ovf_off);
    e.define_hot(do_div);
    e.emit_hot_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::Cdq,
        X64Insn::Idiv32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

#[derive(Clone, Copy)]
enum StoreVal {
    Reg(Reg),
    Imm(i32),
}

/// Compact hot memory access calling shared L1i-hot leaf resolver + direct-offset cold stub
/// (zero local labels allocated!).
#[inline(always)]
fn emit_mem_access(
    e: &mut FastEmitter,
    w: MemWidth,
    pc: usize,
    step_idx: u32,
    load_dst: Option<u8>,
    store_val: Option<StoreVal>,
) {
    let is_store = store_val.is_some();
    let cold_off = e.cold.len() as u32;

    // Hot path: 1 leaf call + 1 predicted-not-taken jz + 1 direct load/store.
    e.call_hot(mem_resolve_lbl(w, is_store));
    e.jcc_hot_to_cold_off(Cond::E, cold_off);
    match (load_dst, store_val) {
        (Some(dst), None) => {
            let xd = map_reg(dst);
            let insn = match w {
                MemWidth::B1 => X64Insn::Load8z(xd, Reg::Rax, 0),
                MemWidth::B2 => X64Insn::Load16z(xd, Reg::Rax, 0),
                MemWidth::B4 => X64Insn::Load32(xd, Reg::Rax, 0),
                MemWidth::B8 => X64Insn::Load64(xd, Reg::Rax, 0),
            };
            e.emit_hot(insn);
        }
        (None, Some(StoreVal::Reg(xs))) => {
            let insn = match w {
                MemWidth::B1 => X64Insn::Store8(Reg::Rax, xs, 0),
                MemWidth::B2 => X64Insn::Store16(Reg::Rax, xs, 0),
                MemWidth::B4 => X64Insn::Store32(Reg::Rax, xs, 0),
                MemWidth::B8 => X64Insn::Store64(Reg::Rax, xs, 0),
            };
            e.emit_hot(insn);
        }
        (None, Some(StoreVal::Imm(imm))) => match w {
            MemWidth::B1 => e.emit_hot_all(&[
                X64Insn::MovImm32(Reg::Rcx, imm as u32),
                X64Insn::Store8(Reg::Rax, Reg::Rcx, 0),
            ]),
            MemWidth::B2 => e.emit_hot_all(&[
                X64Insn::MovImm32(Reg::Rcx, imm as u32),
                X64Insn::Store16(Reg::Rax, Reg::Rcx, 0),
            ]),
            MemWidth::B4 => e.emit_hot_all(&[
                X64Insn::MovImm32(Reg::Rcx, imm as u32),
                X64Insn::Store32(Reg::Rax, Reg::Rcx, 0),
            ]),
            MemWidth::B8 => e.emit_hot_all(&[
                X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)),
                X64Insn::Store64(Reg::Rax, Reg::Rcx, 0),
            ]),
        },
        _ => unreachable!(),
    }
    let resume_hot_off = e.hot.len() as u32;

    // Out-of-line cold stub with deferred `tail` imm32 patch.
    match store_val {
        Some(StoreVal::Reg(xs)) => {
            e.emit_cold(X64Insn::Store64(Reg::R15, xs, CTX_SLOW_MEM_VAL_OFF));
        }
        Some(StoreVal::Imm(imm)) => {
            match w {
                MemWidth::B8 => e.emit_cold(X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm))),
                _ => e.emit_cold(X64Insn::MovImm32(Reg::Rax, imm as u32)),
            }
            e.emit_cold(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_VAL_OFF));
        }
        None => {}
    }
    let dst_bits = (load_dst.unwrap_or(0) as u32) << 16;
    let store_bit = if is_store { 1u32 << 8 } else { 0 };
    let packed = dst_bits | store_bit | (w.bytes() as u32);
    e.emit_cold_all(&[
        X64Insn::MovImm32(Reg::Rax, pc as u32),
        X64Insn::MovImm32(Reg::Rcx, packed),
        X64Insn::MovImm32(Reg::Rdx, 0),
    ]);
    let tail_imm_pos = (e.cold.len() - 4) as u32;
    e.tail_patches.push(TailPatch {
        cold_imm_pos: tail_imm_pos,
        step_idx,
        negate: false,
    });
    e.call_cold(LBL_SLOW_MEM_HELPER);
    if let Some(dst) = load_dst {
        e.emit_cold(X64Insn::MovRR64(map_reg(dst), Reg::Rax));
    }
    e.jmp_cold_to_hot_off(resume_hot_off);
}

/// Emit a cold `Continue(target_pc)` exit stub for a lazy edge and return its `cold` offset.
#[inline(always)]
fn emit_cold_continue_stub(e: &mut FastEmitter, target_pc: isize) -> u32 {
    let cold_off = e.cold.len() as u32;
    e.emit_cold_all(&[
        X64Insn::MovImm64(Reg::Rax, target_pc as u64),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
        X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
    ]);
    e.jmp_cold(LBL_EPILOGUE);
    cold_off
}

#[inline(always)]
fn emit_transfer(e: &mut FastEmitter, target_pc: isize, fallthrough_pc: Option<usize>) {
    if e.lazy_batch_mode {
        if target_pc >= 0 && (target_pc as usize) < e.num_slots {
            let t = target_pc as usize;
            if fallthrough_pc == Some(t) {
                // Zero-byte fallthrough to the immediately following block in this batch!
                return;
            }
            if e.lazy_batch_leaders.binary_search(&t).is_ok() {
                // Direct intra-batch jump (patched directly inside `e.hot`; zero cold stub!)
                let patch_off = (e.hot.len() + 1) as u32;
                e.hot.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
                e.lazy_batch_internal_edges.push((patch_off, t));
                return;
            }
            let cold_off = emit_cold_continue_stub(e, target_pc);
            let patch_off = (e.hot.len() + 1) as u32;
            e.hot.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            e.fixups_hot_to_cold.push((patch_off, cold_off));
            e.lazy_edges.push((patch_off, t));
            return;
        }
    }
    if e.eager && target_pc >= 0 && (target_pc as usize) < e.num_slots {
        let t = target_pc as usize;
        if fallthrough_pc == Some(t) {
            return;
        }
        e.jmp_hot(LBL_BLOCK_BASE + (t as u32));
    } else {
        e.emit_hot_all(&[
            X64Insn::MovImm64(Reg::Rax, target_pc as u64),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp_hot(LBL_EPILOGUE);
    }
}

#[inline(always)]
fn emit_jcc(
    e: &mut FastEmitter,
    cond: JmpCond,
    target_pc: isize,
    next_pc: usize,
    fallthrough_pc: Option<usize>,
) {
    let xcc = map_jmp_cond(cond);
    if e.lazy_batch_mode {
        if target_pc >= 0 && (target_pc as usize) < e.num_slots {
            let t = target_pc as usize;
            if e.lazy_batch_leaders.binary_search(&t).is_ok() {
                // Direct intra-batch conditional jump (zero cold stub!)
                let patch_off = (e.hot.len() + 2) as u32;
                e.hot.extend_from_slice(&[0x0F, xcc.opcode(), 0, 0, 0, 0]);
                e.lazy_batch_internal_edges.push((patch_off, t));
            } else {
                let cold_off = emit_cold_continue_stub(e, target_pc);
                let patch_off = (e.hot.len() + 2) as u32;
                e.hot.extend_from_slice(&[0x0F, xcc.opcode(), 0, 0, 0, 0]);
                e.fixups_hot_to_cold.push((patch_off, cold_off));
                e.lazy_edges.push((patch_off, t));
            }
        } else {
            let cold_off = emit_cold_continue_stub(e, target_pc);
            e.jcc_hot_to_cold_off(xcc, cold_off);
        }
        emit_transfer(e, next_pc as isize, fallthrough_pc);
        return;
    }
    if e.eager && target_pc >= 0 && (target_pc as usize) < e.num_slots {
        e.jcc_hot(xcc, LBL_BLOCK_BASE + (target_pc as u32));
        if fallthrough_pc != Some(next_pc) {
            emit_transfer(e, next_pc as isize, None);
        }
    } else {
        let taken = e.fresh_local();
        e.jcc_hot(xcc, taken);
        emit_transfer(e, next_pc as isize, None);
        e.define_hot(taken);
        emit_transfer(e, target_pc, None);
    }
}

#[inline(always)]
fn compile_op(
    cfg: SbpfCompileConfig,
    pc: usize,
    step_idx: u32,
    op: SbpfOp,
    fallthrough_pc: Option<usize>,
    e: &mut FastEmitter,
) {
    let ver = cfg.version;
    let next_pc = pc + op.slots();
    match op {
        SbpfOp::Alu64Imm { op, dst, imm } => {
            let xd = map_reg(dst);
            match op {
                AluOp::Add => e.emit_hot(X64Insn::AddImm64(xd, imm)),
                AluOp::Sub => {
                    if ver.swap_sub_imm() {
                        e.emit_hot_all(&[
                            X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                            X64Insn::SubRR64(Reg::Rax, xd),
                            X64Insn::MovRR64(xd, Reg::Rax),
                        ]);
                    } else {
                        e.emit_hot(X64Insn::SubImm64(xd, imm));
                    }
                }
                AluOp::Mul => e.emit_hot_all(&[
                    X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                    X64Insn::ImulRR64(xd, Reg::Rax),
                ]),
                AluOp::Div => {
                    let d = if ver.enable_pqr() {
                        zext32(sext32_to_64(imm))
                    } else {
                        sext32_to_64(imm)
                    };
                    e.emit_hot(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, false, pc, step_idx);
                }
                AluOp::Mod => {
                    let d = if ver.enable_pqr() {
                        zext32(sext32_to_64(imm))
                    } else {
                        sext32_to_64(imm)
                    };
                    e.emit_hot(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, true, pc, step_idx);
                }
                AluOp::Sdiv => {
                    e.emit_hot(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, false, pc, step_idx);
                }
                AluOp::Smod => {
                    e.emit_hot(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, true, pc, step_idx);
                }
                AluOp::Or => e.emit_hot(X64Insn::OrImm64(xd, imm)),
                AluOp::And => e.emit_hot(X64Insn::AndImm64(xd, imm)),
                AluOp::Xor => e.emit_hot(X64Insn::XorImm64(xd, imm)),
                AluOp::Mov => e.emit_hot(X64Insn::MovImm64(xd, sext32_to_64(imm))),
                AluOp::Neg => e.emit_hot(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit_hot(X64Insn::ShlImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Rsh => e.emit_hot(X64Insn::ShrImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Arsh => e.emit_hot(X64Insn::SarImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Uhmul => e.emit_hot_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm32(Reg::Rcx, imm as u32),
                    X64Insn::Mul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Shmul => e.emit_hot_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)),
                    X64Insn::Imul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Hor64 => {
                    let hi = ((imm as u32) as u64) << 32;
                    e.emit_hot_all(&[
                        X64Insn::MovImm64(Reg::Rax, hi),
                        X64Insn::OrRR64(xd, Reg::Rax),
                    ]);
                }
            }
        }
        SbpfOp::Alu64Reg { op, dst, src } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            match op {
                AluOp::Add => e.emit_hot(X64Insn::AddRR64(xd, xs)),
                AluOp::Sub => e.emit_hot(X64Insn::SubRR64(xd, xs)),
                AluOp::Mul => e.emit_hot(X64Insn::ImulRR64(xd, xs)),
                AluOp::Div => {
                    e.emit_hot(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_udiv64(e, xd, false, pc, step_idx);
                }
                AluOp::Mod => {
                    e.emit_hot(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_udiv64(e, xd, true, pc, step_idx);
                }
                AluOp::Sdiv => {
                    e.emit_hot(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, false, pc, step_idx);
                }
                AluOp::Smod => {
                    e.emit_hot(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, true, pc, step_idx);
                }
                AluOp::Or => e.emit_hot(X64Insn::OrRR64(xd, xs)),
                AluOp::And => e.emit_hot(X64Insn::AndRR64(xd, xs)),
                AluOp::Xor => e.emit_hot(X64Insn::XorRR64(xd, xs)),
                AluOp::Mov => {
                    if dst != src {
                        e.emit_hot(X64Insn::MovRR64(xd, xs));
                    }
                }
                AluOp::Neg => e.emit_hot(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit_hot_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShlCl64(xd)]),
                AluOp::Rsh => e.emit_hot_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShrCl64(xd)]),
                AluOp::Arsh => e.emit_hot_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::SarCl64(xd)]),
                AluOp::Uhmul => e.emit_hot_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::Mul64(xs),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Shmul => e.emit_hot_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::Imul64(xs),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Hor64 => {}
            }
        }
        SbpfOp::Alu32Imm { op, dst, imm } => {
            let xd = map_reg(dst);
            let need_sext = !ver.explicit_sign_ext();
            match op {
                AluOp::Add => {
                    e.emit_hot(X64Insn::AddImm32(xd, imm));
                    if need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Sub => {
                    if ver.swap_sub_imm() {
                        e.emit_hot_all(&[
                            X64Insn::MovImm32(Reg::Rax, imm as u32),
                            X64Insn::SubRR32(Reg::Rax, xd),
                            X64Insn::MovRR32(xd, Reg::Rax),
                        ]);
                    } else {
                        e.emit_hot(X64Insn::SubImm32(xd, imm));
                    }
                    if need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Mul => {
                    e.emit_hot_all(&[
                        X64Insn::MovImm32(Reg::Rax, imm as u32),
                        X64Insn::ImulRR32(xd, Reg::Rax),
                    ]);
                    if !ver.enable_pqr() && need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Div => {
                    e.emit_hot(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, false, pc, step_idx);
                }
                AluOp::Mod => {
                    e.emit_hot(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, true, pc, step_idx);
                }
                AluOp::Sdiv => {
                    e.emit_hot(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, false, pc, step_idx);
                }
                AluOp::Smod => {
                    e.emit_hot(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, true, pc, step_idx);
                }
                AluOp::Or => e.emit_hot(X64Insn::OrImm32(xd, imm)),
                AluOp::And => e.emit_hot(X64Insn::AndImm32(xd, imm)),
                AluOp::Xor => e.emit_hot(X64Insn::XorImm32(xd, imm)),
                AluOp::Mov => e.emit_hot(X64Insn::MovImm32(xd, imm as u32)),
                AluOp::Neg => e.emit_hot(X64Insn::Neg32(xd)),
                AluOp::Lsh => e.emit_hot(X64Insn::ShlImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Rsh => e.emit_hot(X64Insn::ShrImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Arsh => e.emit_hot(X64Insn::SarImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
            }
        }
        SbpfOp::Alu32Reg { op, dst, src } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            let need_sext = !ver.explicit_sign_ext();
            match op {
                AluOp::Add => {
                    e.emit_hot(X64Insn::AddRR32(xd, xs));
                    if need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Sub => {
                    e.emit_hot(X64Insn::SubRR32(xd, xs));
                    if need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Mul => {
                    e.emit_hot(X64Insn::ImulRR32(xd, xs));
                    if !ver.enable_pqr() && need_sext {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xd));
                    }
                }
                AluOp::Div => {
                    e.emit_hot(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_udiv32(e, xd, false, pc, step_idx);
                }
                AluOp::Mod => {
                    e.emit_hot(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_udiv32(e, xd, true, pc, step_idx);
                }
                AluOp::Sdiv => {
                    e.emit_hot(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, false, pc, step_idx);
                }
                AluOp::Smod => {
                    e.emit_hot(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, true, pc, step_idx);
                }
                AluOp::Or => e.emit_hot(X64Insn::OrRR32(xd, xs)),
                AluOp::And => e.emit_hot(X64Insn::AndRR32(xd, xs)),
                AluOp::Xor => e.emit_hot(X64Insn::XorRR32(xd, xs)),
                AluOp::Mov => {
                    if ver.explicit_sign_ext() {
                        e.emit_hot(X64Insn::Movsx64_32(xd, xs));
                    } else {
                        e.emit_hot(X64Insn::MovRR32(xd, xs));
                    }
                }
                AluOp::Neg => e.emit_hot(X64Insn::Neg32(xd)),
                AluOp::Lsh => e.emit_hot_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShlCl32(xd)]),
                AluOp::Rsh => e.emit_hot_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShrCl32(xd)]),
                AluOp::Arsh => e.emit_hot_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::SarCl32(xd)]),
                AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
            }
        }
        SbpfOp::Endian { kind, dst } => {
            let xd = map_reg(dst);
            match kind {
                EndianKind::Le16 => e.emit_hot(X64Insn::AndImm64(xd, 0xFFFF)),
                EndianKind::Le32 => e.emit_hot(X64Insn::MovRR32(xd, xd)),
                EndianKind::Le64 => {}
                EndianKind::Be16 => e.emit_hot_all(&[
                    X64Insn::AndImm64(xd, 0xFFFF),
                    X64Insn::Rol16Imm(xd, 8),
                ]),
                EndianKind::Be32 => e.emit_hot(X64Insn::Bswap32(xd)),
                EndianKind::Be64 => e.emit_hot(X64Insn::Bswap64(xd)),
            }
        }
        SbpfOp::Lddw { dst, imm } => e.emit_hot(X64Insn::MovImm64(map_reg(dst), imm)),
        SbpfOp::Ldx { w, dst, src, off } => {
            e.emit_hot(X64Insn::MovRR64(Reg::Rax, map_reg(src)));
            if off != 0 {
                e.emit_hot(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, step_idx, Some(dst), None);
        }
        SbpfOp::Stx { w, dst, src, off } => {
            e.emit_hot(X64Insn::MovRR64(Reg::Rax, map_reg(dst)));
            if off != 0 {
                e.emit_hot(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, step_idx, None, Some(StoreVal::Reg(map_reg(src))));
        }
        SbpfOp::StImm { w, dst, off, imm } => {
            e.emit_hot(X64Insn::MovRR64(Reg::Rax, map_reg(dst)));
            if off != 0 {
                e.emit_hot(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, step_idx, None, Some(StoreVal::Imm(imm)));
        }
        SbpfOp::Ja { target_pc } => emit_transfer(e, target_pc, fallthrough_pc),
        SbpfOp::Jcc64Imm { cond, dst, target_pc, imm } => {
            let xd = map_reg(dst);
            match cond {
                JmpCond::Set => e.emit_hot(X64Insn::TestImm64(xd, imm)),
                _ => e.emit_hot(X64Insn::CmpImm64(xd, imm)),
            }
            emit_jcc(e, cond, target_pc, next_pc, fallthrough_pc);
        }
        SbpfOp::Jcc64Reg { cond, dst, src, target_pc } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            match cond {
                JmpCond::Set => e.emit_hot(X64Insn::TestRR64(xd, xs)),
                _ => e.emit_hot(X64Insn::CmpRR64(xd, xs)),
            }
            emit_jcc(e, cond, target_pc, next_pc, fallthrough_pc);
        }
        SbpfOp::Jcc32Imm { cond, dst, target_pc, imm } => {
            let xd = map_reg(dst);
            match cond {
                JmpCond::Set => e.emit_hot(X64Insn::TestImm32(xd, imm)),
                _ => e.emit_hot(X64Insn::CmpImm32(xd, imm)),
            }
            emit_jcc(e, cond, target_pc, next_pc, fallthrough_pc);
        }
        SbpfOp::Jcc32Reg { cond, dst, src, target_pc } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            match cond {
                JmpCond::Set => e.emit_hot(X64Insn::TestRR32(xd, xs)),
                _ => e.emit_hot(X64Insn::CmpRR32(xd, xs)),
            }
            emit_jcc(e, cond, target_pc, next_pc, fallthrough_pc);
        }
        SbpfOp::CallImm { target_pc } => {
            e.emit_hot_all(&[
                X64Insn::MovImm32(Reg::Rax, pc as u32),
                X64Insn::MovImm32(Reg::Rcx, next_pc as u32),
            ]);
            e.call_hot(LBL_PUSH_FRAME_HELPER);
            if cfg.max_call_depth <= 1 {
                return;
            }
            if target_pc < e.num_slots {
                emit_transfer(e, target_pc as isize, fallthrough_pc);
            } else {
                emit_trap_hot_zero_tail(e, pc, LBL_TRAP_CALL_OUTSIDE);
            }
        }
        SbpfOp::CallSyscall { hash } => {
            e.emit_hot_all(&[
                X64Insn::MovImm32(Reg::Rax, hash),
                X64Insn::MovImm32(Reg::Rcx, pc as u32),
            ]);
            e.call_hot(LBL_SYSCALL_HELPER);
            emit_transfer(e, next_pc as isize, fallthrough_pc);
        }
        SbpfOp::CallReg { reg } => {
            e.emit_hot_all(&[
                X64Insn::Store64(Reg::R15, map_reg(reg), CTX_SLOW_MEM_ADDR_OFF),
                X64Insn::MovImm32(Reg::Rax, pc as u32),
                X64Insn::MovImm32(Reg::Rcx, next_pc as u32),
            ]);
            e.jmp_hot(LBL_CALL_REG_HELPER);
        }
        SbpfOp::Exit => {
            e.emit_hot(X64Insn::MovImm32(Reg::Rax, pc as u32));
            e.jmp_hot(LBL_EXIT_HELPER);
        }
        SbpfOp::TrapUnsupported => emit_trap_hot_zero_tail(e, pc, LBL_TRAP_UNSUPPORTED),
        SbpfOp::TrapInvalid => emit_trap_hot_zero_tail(e, pc, LBL_TRAP_INVALID),
    }
}

/// Begin a streaming basic block: emit placeholder `sub [r15+CU], 0; jl <ooc>` and return
/// `(k_patch_pos, ooc_jcc_patch_pos)`.
#[inline(always)]
fn begin_streaming_block(e: &mut FastEmitter, start_pc: usize) -> (usize, u32) {
    e.define_hot(LBL_BLOCK_BASE + (start_pc as u32));
    e.emit_hot(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, 0));
    let k_patch_pos = e.hot.len() - 4;
    let ooc_jcc_patch_pos = e.jcc_hot_placeholder(Cond::L);
    e.tail_patches.clear();
    (k_patch_pos, ooc_jcc_patch_pos)
}

/// Finish a streaming basic block: patch `k`, emit its cold OOC stub (0 fixups in `cold`!),
/// and patch any mid-block `tail` immediates in `cold`.
#[inline(always)]
fn finish_streaming_block(
    e: &mut FastEmitter,
    start_pc: usize,
    insn_count: u32,
    k_patch_pos: usize,
    ooc_jcc_patch_pos: u32,
) {
    e.hot[k_patch_pos..k_patch_pos + 4].copy_from_slice(&(insn_count as i32).to_le_bytes());

    let cold_ooc_off = e.cold.len() as u32;
    e.fixups_hot_to_cold.push((ooc_jcc_patch_pos, cold_ooc_off));
    e.emit_cold(X64Insn::MovImm32(Reg::Rax, start_pc as u32));
    if insn_count == 1 {
        e.jmp_cold(LBL_EXACT_OOC_1);
    } else {
        e.emit_cold(X64Insn::MovImm32(Reg::Rcx, insn_count));
        e.jmp_cold(LBL_EXACT_OOC);
    }

    for tp in &e.tail_patches {
        let tail = (insn_count - (tp.step_idx + 1)) as i32;
        let val = if tp.negate { -tail } else { tail };
        let p = tp.cold_imm_pos as usize;
        e.cold[p..p + 4].copy_from_slice(&val.to_le_bytes());
    }
    e.tail_patches.clear();
}

struct AssembledUnit {
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    bytes: Vec<u8>,
    pc_offsets: Vec<u32>,
    num_slots: usize,
    #[cfg(all(target_arch = "x86_64", unix))]
    native: x64::NativeCodeBuffer,
}

// SAFETY: `NativeCodeBuffer` is immutable RX mapped memory after sealing and `pc_offsets` is
// immutable read-only memory; concurrent reads/executions across threads are data-race-free.
unsafe impl Send for AssembledUnit {}
unsafe impl Sync for AssembledUnit {}

impl AssembledUnit {
    #[inline]
    fn code_len(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.native.len()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.bytes.len()
        }
    }

    #[inline]
    fn code_bytes(&self) -> &[u8] {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.native.as_slice()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.bytes.as_slice()
        }
    }

    #[inline]
    fn mem_size(&self) -> usize {
        self.code_len()
            .saturating_add(self.pc_offsets.len().saturating_mul(std::mem::size_of::<u32>()))
    }

    unsafe fn execute_at_start(
        &self,
        ctx: &mut SbpfJitContext,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        enable_callx_table: bool,
    ) -> Result<(), x64::HardwareTrap> {
        ctx.trampoline_ptr = trampoline as usize as u64;
        ctx.num_slots = self.num_slots as u64;
        ctx.callx_table = if enable_callx_table && !self.pc_offsets.is_empty() {
            self.pc_offsets.as_ptr() as u64
        } else {
            0
        };
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let _ = trampoline;
            self.native.call(ctx as *mut SbpfJitContext as *mut u8);
            Ok(())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            x64::exec_x64_bytes(&self.bytes, ctx as *mut SbpfJitContext as u64, trampoline)
        }
    }
}

/// Fixed-capacity direct-chaining lazy arena for `SbpfCompiledProgram` on `x86_64`.
///
/// Allocated lazily on the **first execution** (so `jit_compile_lean_lazy()` stays ~80 ns and
/// 168 B RAM). Compiles only executed basic blocks into a single 2 MiB strict-W^X
/// `FixedNativeArena`, shares one set of L1i-hot helpers, and backpatches block-to-block
/// `jmp`/`jcc` edges directly so warm lazy execution runs at full native Eager speed with
/// zero Rust round-trips inside loops.
#[cfg(all(target_arch = "x86_64", unix))]
struct LazySbpfArena {
    arena: x64::FixedNativeArena,
    trampoline_addr: u64,
    helper_addrs: [u64; NUM_GLOBAL_LBLS],
    /// Offset from `arena.base_addr()` for each compiled `pc` (`0` = not yet compiled).
    /// Fixed-length `num_slots` (never reallocated), passed as `ctx.callx_table` so `Exit` and
    /// `CallReg` dispatch directly in native hardware!
    pc_offsets: Vec<u32>,
    dirty_pcs: Vec<usize>,
    pending_patches: HashMap<usize, Vec<usize>>,
    /// Number of active native frames currently executing inside `self.arena`.
    /// Mutations (`append_and_patch`, `pc_offsets` writes) ONLY occur when `active_depth == 0`,
    /// making concurrent threads data-race-free and same-thread re-entrant self-CPI deadlock-free.
    active_depth: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for LazySbpfArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl LazySbpfArena {
    const ARENA_CAP_BYTES: usize = 4 * 1024 * 1024;

    fn init(cfg: SbpfCompileConfig, num_slots: usize) -> Result<Self, SbpfCompileError> {
        let mut arena = x64::FixedNativeArena::new(Self::ARENA_CAP_BYTES)
            .map_err(SbpfCompileError::AllocationFailed)?;
        let (trampoline_addr, helper_addrs) = Self::emit_preamble(&mut arena, cfg, num_slots)?;
        Ok(Self {
            arena,
            trampoline_addr,
            helper_addrs,
            pc_offsets: vec![0u32; num_slots],
            dirty_pcs: Vec::with_capacity(64),
            pending_patches: HashMap::new(),
            active_depth: 0,
        })
    }

    fn emit_preamble(
        arena: &mut x64::FixedNativeArena,
        cfg: SbpfCompileConfig,
        num_slots: usize,
    ) -> Result<(u64, [u64; NUM_GLOBAL_LBLS]), SbpfCompileError> {
        let mut e = FastEmitter::new(true, 0);
        // `eager = true` inside preamble so `LBL_EXIT_HELPER` and `LBL_CALL_REG_HELPER` use
        // `pc_offsets` + `LeaRip(LBL_CODE_BASE)` for direct native dispatch!
        e.num_slots = num_slots;
        e.used_globals = u32::MAX;

        // Shared entry trampoline at offset 0 (`extern "C" fn(ctx: *mut u8, body_addr: u64)`).
        e.emit_hot_all(&[
            X64Insn::PushReg(Reg::Rbx),
            X64Insn::PushReg(Reg::Rbp),
            X64Insn::PushReg(Reg::R12),
            X64Insn::PushReg(Reg::R13),
            X64Insn::PushReg(Reg::R14),
            X64Insn::PushReg(Reg::R15),
            X64Insn::PushReg(Reg::Rax),
            X64Insn::MovRR64(Reg::Rax, Reg::Rsi), // preserve body_addr before load_guest_regs
            X64Insn::MovRR64(Reg::R15, Reg::Rdi),
        ]);
        emit_load_guest_regs_hot(&mut e);
        e.emit_hot(X64Insn::JmpReg(Reg::Rax));

        emit_core_cold_helpers(&mut e);
        emit_optional_cold_helpers(cfg, &mut e);

        let hot_len = e.hot.len() as u32;
        for &(patch_off, cold_tgt) in &e.fixups_hot_to_cold {
            let tgt = hot_len + cold_tgt;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            e.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for &(patch_off, hot_tgt) in &e.fixups_cold_to_hot {
            let next_ip = hot_len + patch_off + 4;
            let rel = (hot_tgt as i64 - next_ip as i64) as i32;
            let p = patch_off as usize;
            e.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        let resolve = |lbl: u32| -> u32 {
            let raw = if (lbl as usize) < NUM_GLOBAL_LBLS {
                e.global_offs[lbl as usize]
            } else if lbl >= LBL_LOCAL_BASE {
                e.local_offs[(lbl - LBL_LOCAL_BASE) as usize]
            } else {
                0
            };
            if raw == OFF_UNSET {
                0
            } else if (raw & COLD_FLAG) != 0 {
                hot_len + (raw & !COLD_FLAG)
            } else {
                raw
            }
        };
        for &(patch_off, lbl) in &e.fixups_hot {
            let tgt = resolve(lbl);
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            e.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for &(patch_off, lbl) in &e.fixups_cold {
            let tgt = resolve(lbl);
            let next_ip = hot_len + patch_off + 4;
            let rel = (tgt as i64 - next_ip as i64) as i32;
            let p = patch_off as usize;
            e.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }

        let mut code = Vec::with_capacity(e.hot.len() + e.cold.len());
        code.extend_from_slice(&e.hot);
        code.extend_from_slice(&e.cold);
        let (trampoline_addr, _) = arena
            .append_and_patch(&code, &[], &[])
            .map_err(SbpfCompileError::AllocationFailed)?;

        let mut helper_addrs = [0u64; NUM_GLOBAL_LBLS];
        for lbl in 0..NUM_GLOBAL_LBLS {
            helper_addrs[lbl] = trampoline_addr + (resolve(lbl as u32) as u64);
        }
        Ok((trampoline_addr, helper_addrs))
    }

    /// Compile `start_pc` and its bounded function-local reachable CFG (up to 96 blocks /
    /// 1,024 instructions, without following `CallImm` into uncalled callees) into this arena
    /// in a single strict-W^X `append_and_patch()` call (2 `mprotect`s per whole function instead
    /// of per basic block!), and backpatch all waiting incoming edges.
    /// Caller MUST hold lock and ensure `self.active_depth == 0`.
    fn compile_block(
        &mut self,
        cfg: SbpfCompileConfig,
        start_pc: usize,
        text: &[u8],
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<u64, SbpfCompileError> {
        self.compile_region_batch(cfg, start_pc, text, lookup_syscall, lookup_internal, true)
    }

    fn compile_region_batch(
        &mut self,
        cfg: SbpfCompileConfig,
        start_pc: usize,
        text: &[u8],
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
        allow_wrap: bool,
    ) -> Result<u64, SbpfCompileError> {
        use std::collections::{HashSet, VecDeque};
        const MAX_LAZY_BATCH_BLOCKS: usize = 96;
        const MAX_LAZY_BATCH_INSNS: usize = 1024;
        let abort_hash = crate::syscalls::SYSCALL_HASHES.abort;
        let panic_hash = crate::syscalls::SYSCALL_HASHES.sol_panic;

        let n = self.pc_offsets.len();

        // Pass 1: Bounded function-local CFG discovery (BFS over branches, fallthroughs, and
        // call/syscall return continuations; never follows `CallImm` targets into other functions).
        let mut queue: VecDeque<usize> = VecDeque::with_capacity(32);
        let mut seen: HashSet<usize> = HashSet::with_capacity(32);
        let mut leaders: Vec<usize> = Vec::with_capacity(32);
        queue.push_back(start_pc);
        seen.insert(start_pc);
        let mut total_insns = 0usize;

        while let Some(b_start) = queue.pop_front() {
            if b_start >= n || self.pc_offsets[b_start] != 0 {
                continue;
            }
            if leaders.len() >= MAX_LAZY_BATCH_BLOCKS
                || (total_insns >= MAX_LAZY_BATCH_INSNS && !leaders.is_empty())
            {
                break;
            }
            leaders.push(b_start);
            let mut cur = b_start;
            let mut blk_insns = 0usize;
            let mut terminated = false;
            while cur < n
                && blk_insns < MAX_LAZY_BLOCK_INSNS
                && (total_insns < MAX_LAZY_BATCH_INSNS || blk_insns == 0)
            {
                if cur != b_start && (self.pc_offsets[cur] != 0 || seen.contains(&cur)) {
                    break;
                }
                let pc = cur;
                let op = match decode_one(cfg.version, text, n, pc, lookup_syscall, lookup_internal)
                {
                    Ok(op) => op,
                    Err(_) => SbpfOp::TrapUnsupported,
                };
                cur += op.slots();
                blk_insns += 1;
                total_insns += 1;
                if op.is_terminator() {
                    terminated = true;
                    match op {
                        SbpfOp::Ja { target_pc } => {
                            if target_pc >= 0 && (target_pc as usize) < n {
                                let t = target_pc as usize;
                                if self.pc_offsets[t] == 0 && seen.insert(t) {
                                    queue.push_back(t);
                                }
                            }
                        }
                        SbpfOp::Jcc64Imm { target_pc, .. }
                        | SbpfOp::Jcc64Reg { target_pc, .. }
                        | SbpfOp::Jcc32Imm { target_pc, .. }
                        | SbpfOp::Jcc32Reg { target_pc, .. } => {
                            if cur < n && self.pc_offsets[cur] == 0 && seen.insert(cur) {
                                queue.push_back(cur);
                            }
                            if target_pc >= 0 && (target_pc as usize) < n {
                                let t = target_pc as usize;
                                if self.pc_offsets[t] == 0 && seen.insert(t) {
                                    queue.push_back(t);
                                }
                            }
                        }
                        SbpfOp::CallSyscall { hash } => {
                            if hash != abort_hash
                                && hash != panic_hash
                                && cur < n
                                && self.pc_offsets[cur] == 0
                                && seen.insert(cur)
                            {
                                queue.push_back(cur);
                            }
                        }
                        SbpfOp::CallImm { .. } | SbpfOp::CallReg { .. } => {
                            // Enqueue caller's return continuation (`pc + 1`) so returning from
                            // callees hits `pc_offsets[return_pc]` directly with 0 misses!
                            if cur < n && self.pc_offsets[cur] == 0 && seen.insert(cur) {
                                queue.push_back(cur);
                            }
                        }
                        SbpfOp::Exit | SbpfOp::TrapUnsupported | SbpfOp::TrapInvalid => {}
                        _ => {}
                    }
                    break;
                }
            }
            if !terminated && cur < n && self.pc_offsets[cur] == 0 && seen.insert(cur) {
                queue.push_back(cur);
            }
        }

        leaders.sort_unstable();
        leaders.dedup();
        let start_idx = leaders
            .binary_search(&start_pc)
            .expect("start_pc must be in lazy batch leaders");

        // Pass 2: Stream all discovered blocks in sorted PC order into one `FastEmitter`
        // (enabling 0-byte fallthroughs and direct intra-batch jumps with 0 cold stubs).
        let num_leaders = leaders.len();
        let mut e = FastEmitter::new_lazy_batch(n, leaders, total_insns);
        let mut block_hot_offs: Vec<u32> = Vec::with_capacity(num_leaders);

        for idx in 0..num_leaders {
            let b_start = e.lazy_batch_leaders[idx];
            let next_leader = e.lazy_batch_leaders.get(idx + 1).copied();
            block_hot_offs.push(e.hot.len() as u32);

            let (k_patch_pos, ooc_jcc_patch_pos) = begin_streaming_block(&mut e, b_start);
            let mut cur = b_start;
            let mut step_idx = 0u32;
            let mut terminated = false;
            while cur < n && (step_idx as usize) < MAX_LAZY_BLOCK_INSNS {
                if cur != b_start {
                    if self.pc_offsets[cur] != 0 {
                        break;
                    }
                    if let Some(nl) = next_leader {
                        if cur >= nl {
                            break;
                        }
                    }
                }
                let pc = cur;
                let op = match decode_one(cfg.version, text, n, pc, lookup_syscall, lookup_internal)
                {
                    Ok(op) => op,
                    Err(_) => SbpfOp::TrapUnsupported,
                };
                let slots = op.slots();
                let is_term = op.is_terminator();
                compile_op(cfg, pc, step_idx, op, next_leader, &mut e);
                cur += slots;
                step_idx += 1;
                if is_term {
                    terminated = true;
                    break;
                }
            }
            if !terminated {
                emit_transfer(&mut e, cur as isize, next_leader);
            }
            finish_streaming_block(&mut e, b_start, step_idx, k_patch_pos, ooc_jcc_patch_pos);
        }

        // Resolve all intra-batch edges directly in `e.hot` (0 cold stubs, 0 self_patches!).
        for &(patch_off, target_pc) in &e.lazy_batch_internal_edges {
            let tgt_idx = e
                .lazy_batch_leaders
                .binary_search(&target_pc)
                .expect("intra-batch target must be in lazy_batch_leaders");
            let tgt_hot_off = block_hot_offs[tgt_idx];
            let rel = (tgt_hot_off as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            e.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }

        let hot_len = e.hot.len() as u32;
        // Patch internal hot <-> cold jumps (OOC stubs, slow_mem stubs, cold continue stubs).
        for &(patch_off, cold_tgt) in &e.fixups_hot_to_cold {
            let tgt = hot_len + cold_tgt;
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            let p = patch_off as usize;
            e.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for &(patch_off, hot_tgt) in &e.fixups_cold_to_hot {
            let next_ip = hot_len + patch_off + 4;
            let rel = (hot_tgt as i64 - next_ip as i64) as i32;
            let p = patch_off as usize;
            e.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
        }

        let mut self_patches: Vec<(usize, u64)> = Vec::with_capacity(
            e.fixups_hot.len() + e.fixups_cold.len() + e.lazy_edges.len(),
        );
        for &(patch_off, lbl) in &e.fixups_hot {
            if (lbl as usize) < NUM_GLOBAL_LBLS {
                self_patches.push((patch_off as usize, self.helper_addrs[lbl as usize]));
            } else if lbl >= LBL_LOCAL_BASE {
                let raw = e.local_offs[(lbl - LBL_LOCAL_BASE) as usize];
                let tgt = if (raw & COLD_FLAG) != 0 {
                    hot_len + (raw & !COLD_FLAG)
                } else {
                    raw
                };
                let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
                let p = patch_off as usize;
                e.hot[p..p + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }
        for &(patch_off, lbl) in &e.fixups_cold {
            if (lbl as usize) < NUM_GLOBAL_LBLS {
                self_patches.push((
                    (hot_len + patch_off) as usize,
                    self.helper_addrs[lbl as usize],
                ));
            } else if lbl >= LBL_LOCAL_BASE {
                let raw = e.local_offs[(lbl - LBL_LOCAL_BASE) as usize];
                let tgt = if (raw & COLD_FLAG) != 0 {
                    hot_len + (raw & !COLD_FLAG)
                } else {
                    raw
                };
                let next_ip = hot_len + patch_off + 4;
                let rel = (tgt as i64 - next_ip as i64) as i32;
                let p = patch_off as usize;
                e.cold[p..p + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }

        let base = self.arena.base_addr();
        let mut new_pending: Vec<(u32, usize)> = Vec::new();
        for &(hot_patch_off, target_pc) in &e.lazy_edges {
            let off = self.pc_offsets[target_pc];
            if off != 0 {
                self_patches.push((hot_patch_off as usize, base + (off as u64)));
            } else {
                new_pending.push((hot_patch_off, target_pc));
            }
        }

        let mut code = Vec::with_capacity(e.hot.len() + e.cold.len());
        code.extend_from_slice(&e.hot);
        code.extend_from_slice(&e.cold);

        let mut incoming: Vec<(usize, usize)> = Vec::new();
        for (idx, &b_start) in e.lazy_batch_leaders.iter().enumerate() {
            if let Some(sites) = self.pending_patches.remove(&b_start) {
                let hot_off = block_hot_offs[idx] as usize;
                for arena_site in sites {
                    incoming.push((arena_site, hot_off));
                }
            }
        }

        let (dst_addr, wrapped) = self
            .arena
            .append_and_patch(&code, &self_patches, &incoming)
            .map_err(SbpfCompileError::AllocationFailed)?;

        if wrapped {
            if !allow_wrap {
                return Err(SbpfCompileError::AllocationFailed(
                    "lazy batch exceeds fixed arena capacity",
                ));
            }
            // Fixed arena wrapped cleanly: reset, re-emit preamble at offset 0, clear tables,
            // and recompile this batch in the fresh arena.
            self.arena.reset();
            for &pc in &self.dirty_pcs {
                self.pc_offsets[pc] = 0;
            }
            self.dirty_pcs.clear();
            self.pending_patches.clear();
            let (tramp, helpers) = Self::emit_preamble(&mut self.arena, cfg, n)?;
            self.trampoline_addr = tramp;
            self.helper_addrs = helpers;
            return self.compile_region_batch(
                cfg,
                start_pc,
                text,
                lookup_syscall,
                lookup_internal,
                false,
            );
        }

        let batch_base_off = (dst_addr - self.arena.base_addr()) as u32;
        for (idx, &b_start) in e.lazy_batch_leaders.iter().enumerate() {
            self.pc_offsets[b_start] = batch_base_off + block_hot_offs[idx];
            self.dirty_pcs.push(b_start);
        }
        for (hot_patch_off, target_pc) in new_pending {
            let arena_rel_off = (batch_base_off as usize) + (hot_patch_off as usize);
            self.pending_patches
                .entry(target_pc)
                .or_default()
                .push(arena_rel_off);
        }
        Ok(dst_addr + (block_hot_offs[start_idx] as u64))
    }
}

/// Complete compiled `solana-sbpf` program backed by `lean-svm-jit` x86-64 machine code.
pub struct SbpfCompiledProgram {
    cfg: SbpfCompileConfig,
    num_slots: usize,
    owned_text: Option<Box<[u8]>>,
    eager_unit: Option<AssembledUnit>,
    #[cfg(all(target_arch = "x86_64", unix))]
    lazy_arena: Mutex<Option<LazySbpfArena>>,
    adhoc_cache: Mutex<HashMap<(usize, bool), Arc<AssembledUnit>>>,
}

impl std::fmt::Debug for SbpfCompiledProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SbpfCompiledProgram")
            .field("version", &self.cfg.version)
            .field("num_slots", &self.num_slots)
            .field(
                "machine_code_bytes",
                &self.eager_unit.as_ref().map_or(0, |u| u.code_len()),
            )
            .finish()
    }
}

const MAX_LAZY_BLOCK_INSNS: usize = 256;

impl SbpfCompiledProgram {
    pub fn compile(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<Self, SbpfCompileError> {
        Self::compile_with_mode(cfg, text, entry_pc, false, lookup_syscall, lookup_internal)
    }

    pub fn compile_with_mode(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lazy: bool,
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<Self, SbpfCompileError> {
        let mut prog = Self::compile_borrowed_with_mode(
            cfg,
            text,
            entry_pc,
            lazy,
            lookup_syscall,
            lookup_internal,
        )?;
        prog.owned_text = Some(text.to_vec().into_boxed_slice());
        Ok(prog)
    }

    /// Zero-copy compilation for hosts (like `solana-sbpf` `Executable<C>`) that pass `text` and
    /// symbol resolvers again at `run_with_text()` time.
    pub fn compile_borrowed_with_mode(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lazy: bool,
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<Self, SbpfCompileError> {
        let num_slots = text.len() / 8;
        if lazy || num_slots == 0 {
            return Ok(Self {
                cfg,
                num_slots,
                owned_text: None,
                eager_unit: None,
                #[cfg(all(target_arch = "x86_64", unix))]
                lazy_arena: Mutex::new(None),
                adhoc_cache: Mutex::new(HashMap::new()),
            });
        }

        let (leaders, lddw_second_slots) = scan_leaders(
            cfg.version,
            text,
            num_slots,
            entry_pc,
            lookup_syscall,
            lookup_internal,
        )?;

        let mut e = FastEmitter::new(true, num_slots);
        emit_core_cold_helpers(&mut e);
        emit_prologue(&mut e);

        // Dynamic entry dispatch via `ctx.next_pc` into `pc_offsets` (u32 table).
        let miss = e.fresh_local();
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF),
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
            X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
        ]);
        e.jcc_hot(Cond::Ae, miss);
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
            X64Insn::ShlImm64(Reg::Rax, 2),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
            X64Insn::Load32(Reg::Rax, Reg::Rcx, 0),
            X64Insn::TestRR32(Reg::Rax, Reg::Rax),
        ]);
        e.jcc_hot(Cond::E, miss);
        e.lea_code_base_hot(Reg::Rcx);
        e.emit_hot_all(&[X64Insn::AddRR64(Reg::Rcx, Reg::Rax), X64Insn::JmpReg(Reg::Rcx)]);
        e.define_hot(miss);
        e.emit_hot(X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            EXIT_CODE_CONTINUE,
        ));
        e.jmp_hot(LBL_EPILOGUE);

        // True single-pass streaming decode + direct emit (zero `block_ops` buffer!).
        let mut cur = 0usize;
        while cur < num_slots {
            if !get_bit(&leaders, cur) {
                cur += 1;
                continue;
            }
            let start_pc = cur;
            let (k_patch_pos, ooc_jcc_patch_pos) = begin_streaming_block(&mut e, start_pc);
            let mut step_idx = 0u32;
            let mut terminated = false;
            loop {
                let pc = cur;
                let op = decode_one(
                    cfg.version,
                    text,
                    num_slots,
                    pc,
                    lookup_syscall,
                    lookup_internal,
                )?;
                let slots = op.slots();
                let next = pc + slots;
                let is_term = op.is_terminator();
                let ft = if is_term && next < num_slots && get_bit(&leaders, next) {
                    Some(next)
                } else {
                    None
                };
                compile_op(cfg, pc, step_idx, op, ft, &mut e);
                cur = next;
                step_idx += 1;
                if is_term {
                    terminated = true;
                    break;
                }
                if cur >= num_slots || get_bit(&leaders, cur) {
                    break;
                }
            }
            if !terminated {
                let ft = if cur < num_slots && get_bit(&leaders, cur) {
                    Some(cur)
                } else {
                    None
                };
                emit_transfer(&mut e, cur as isize, ft);
            }
            finish_streaming_block(&mut e, start_pc, step_idx, k_patch_pos, ooc_jcc_patch_pos);
        }

        // Emit 1-slot trap blocks for every LDDW 2nd slot.
        for pc2 in lddw_second_slots {
            let (k_patch_pos, ooc_jcc_patch_pos) = begin_streaming_block(&mut e, pc2);
            emit_trap_hot_zero_tail(&mut e, pc2, LBL_TRAP_UNSUPPORTED);
            finish_streaming_block(&mut e, pc2, 1, k_patch_pos, ooc_jcc_patch_pos);
        }

        emit_optional_cold_helpers(cfg, &mut e);
        let eager_unit = Some(e.finalize()?);

        Ok(Self {
            cfg,
            num_slots,
            owned_text: None,
            eager_unit,
            #[cfg(all(target_arch = "x86_64", unix))]
            lazy_arena: Mutex::new(None),
            adhoc_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn machine_code_length(&self) -> usize {
        if let Some(u) = &self.eager_unit {
            u.code_len()
        } else {
            let adhoc: usize = {
                let guard = self.adhoc_cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.values().map(|u| u.code_len()).sum()
            };
            #[cfg(all(target_arch = "x86_64", unix))]
            let lazy_used: usize = {
                let guard = self.lazy_arena.lock().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().map_or(0, |a| a.arena.used())
            };
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            let lazy_used: usize = 0;
            adhoc.saturating_add(lazy_used)
        }
    }

    pub fn machine_code_bytes(&self) -> &[u8] {
        self.eager_unit.as_ref().map_or(&[], |u| u.code_bytes())
    }

    pub fn mem_size(&self) -> usize {
        let base = std::mem::size_of::<Self>()
            .saturating_add(self.owned_text.as_ref().map_or(0, |t| t.len()));
        if let Some(u) = &self.eager_unit {
            base.saturating_add(u.mem_size())
        } else {
            let adhoc: usize = {
                let guard = self.adhoc_cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.values().map(|u| u.mem_size()).sum()
            };
            #[cfg(all(target_arch = "x86_64", unix))]
            let lazy_mem: usize = {
                let guard = self.lazy_arena.lock().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().map_or(0, |a| {
                    a.arena
                        .used()
                        .saturating_add(a.pc_offsets.len().saturating_mul(std::mem::size_of::<u32>()))
                })
            };
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            let lazy_mem: usize = 0;
            base.saturating_add(adhoc).saturating_add(lazy_mem)
        }
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    fn compile_adhoc_unit(
        &self,
        start_pc: usize,
        single_step: bool,
        text: &[u8],
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<AssembledUnit, SbpfCompileError> {
        let n = self.num_slots;
        let max_insns = if single_step { 1 } else { MAX_LAZY_BLOCK_INSNS };
        let mut e = FastEmitter::new(false, n);
        emit_core_cold_helpers(&mut e);
        emit_prologue(&mut e);
        let (k_patch_pos, ooc_jcc_patch_pos) = begin_streaming_block(&mut e, start_pc);

        let mut cur = start_pc;
        let mut step_idx = 0u32;
        let mut terminated = false;
        while cur < n && (step_idx as usize) < max_insns {
            let pc = cur;
            let op = match decode_one(self.cfg.version, text, n, pc, lookup_syscall, lookup_internal)
            {
                Ok(op) => op,
                Err(_) => SbpfOp::TrapUnsupported,
            };
            let slots = op.slots();
            let is_term = op.is_terminator();
            compile_op(self.cfg, pc, step_idx, op, None, &mut e);
            cur += slots;
            step_idx += 1;
            if is_term {
                terminated = true;
                break;
            }
        }
        if !terminated {
            emit_transfer(&mut e, cur as isize, None);
        }
        finish_streaming_block(&mut e, start_pc, step_idx, k_patch_pos, ooc_jcc_patch_pos);
        emit_optional_cold_helpers(self.cfg, &mut e);
        e.finalize()
    }

    /// # Safety
    /// `ctx` must hold valid host region pointers, `user_data`, and `trampoline`.
    pub unsafe fn run(
        &self,
        ctx: &mut SbpfJitContext,
        start_pc: usize,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<SbpfExitCode, x64::HardwareTrap> {
        let text = self.owned_text.as_deref().unwrap_or(&[]);
        self.run_with_text(ctx, start_pc, text, &|_| false, &|_| None, trampoline)
    }

    /// # Safety
    /// `ctx` must hold valid host region pointers, `user_data`, and `trampoline`.
    pub unsafe fn run_with_text(
        &self,
        ctx: &mut SbpfJitContext,
        start_pc: usize,
        text: &[u8],
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<SbpfExitCode, x64::HardwareTrap> {
        let mut extra_frames: Vec<JitCallFrame> = if self.cfg.max_call_depth > 64 {
            vec![JitCallFrame::default(); self.cfg.max_call_depth]
        } else {
            Vec::new()
        };
        ctx.frames_ptr = if extra_frames.is_empty() {
            ctx.frames.as_mut_ptr() as u64
        } else {
            extra_frames.as_mut_ptr() as u64
        };

        let num_slots = self.num_slots;
        let mut cur_pc = start_pc;
        let mut single_step_mode = false;

        loop {
            if ctx.cu_remaining <= 0 {
                ctx.next_pc = cur_pc as u64;
                ctx.exit_code = SbpfExitCode::OutOfCompute as u32;
                return Ok(SbpfExitCode::OutOfCompute);
            }
            if cur_pc >= num_slots {
                ctx.cu_remaining -= 1;
                ctx.next_pc = cur_pc as u64;
                ctx.exit_code = SbpfExitCode::ExecutionOverrun as u32;
                return Ok(SbpfExitCode::ExecutionOverrun);
            }

            ctx.next_pc = cur_pc as u64;

            let can_use_eager = !single_step_mode
                && self
                    .eager_unit
                    .as_ref()
                    .and_then(|u| u.pc_offsets.get(cur_pc).copied())
                    .is_some_and(|off| off != 0);

            if can_use_eager {
                let unit = self.eager_unit.as_ref().unwrap();
                unit.execute_at_start(ctx, trampoline, true)?;
            } else {
                #[cfg(all(target_arch = "x86_64", unix))]
                let ran_in_lazy_arena = if !single_step_mode && self.eager_unit.is_none() {
                    let dispatch: Option<(u64, u64, u64)> = {
                        let mut guard = self
                            .lazy_arena
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            if let Ok(a) = LazySbpfArena::init(self.cfg, num_slots) {
                                *guard = Some(a);
                            }
                        }
                        if let Some(lazy) = guard.as_mut() {
                            let existing_off = lazy.pc_offsets[cur_pc];
                            if existing_off != 0 {
                                let body_addr = lazy.arena.base_addr() + (existing_off as u64);
                                lazy.active_depth += 1;
                                Some((
                                    lazy.trampoline_addr,
                                    body_addr,
                                    lazy.pc_offsets.as_ptr() as u64,
                                ))
                            } else if lazy.active_depth == 0 {
                                match lazy.compile_block(
                                    self.cfg,
                                    cur_pc,
                                    text,
                                    lookup_syscall,
                                    lookup_internal,
                                ) {
                                    Ok(body_addr) => {
                                        lazy.active_depth += 1;
                                        Some((
                                            lazy.trampoline_addr,
                                            body_addr,
                                            lazy.pc_offsets.as_ptr() as u64,
                                        ))
                                    }
                                    Err(_) => None,
                                }
                            } else {
                                // Concurrent thread or re-entrant self-CPI hit a cold block while
                                // arena pages are executing: fall back to isolated `adhoc_cache`
                                // (zero `mprotect` on active pages, zero deadlock!).
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some((tramp_addr, body_addr, tbl_ptr)) = dispatch {
                        struct DepthGuard<'a>(&'a Mutex<Option<LazySbpfArena>>);
                        impl Drop for DepthGuard<'_> {
                            fn drop(&mut self) {
                                let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(lazy) = g.as_mut() {
                                    lazy.active_depth = lazy.active_depth.saturating_sub(1);
                                }
                            }
                        }
                        let _depth_guard = DepthGuard(&self.lazy_arena);
                        ctx.trampoline_ptr = trampoline as usize as u64;
                        ctx.num_slots = num_slots as u64;
                        ctx.callx_table = tbl_ptr;
                        x64::FixedNativeArena::call_trampoline(
                            tramp_addr,
                            ctx as *mut SbpfJitContext as *mut u8,
                            body_addr,
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(all(target_arch = "x86_64", unix)))]
                let ran_in_lazy_arena = false;

                if !ran_in_lazy_arena {
                    let key = (cur_pc, single_step_mode);
                    let unit = {
                        let mut guard = self
                            .adhoc_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(u) = guard.get(&key) {
                            Arc::clone(u)
                        } else {
                            const MAX_ADHOC_CACHE_ENTRIES: usize = 16_384;
                            if guard.len() >= MAX_ADHOC_CACHE_ENTRIES {
                                guard.clear();
                            }
                            let compiled = Arc::new(
                                self.compile_adhoc_unit(
                                    cur_pc,
                                    single_step_mode,
                                    text,
                                    lookup_syscall,
                                    lookup_internal,
                                )
                                .expect("adhoc block compilation"),
                            );
                            guard.insert(key, Arc::clone(&compiled));
                            compiled
                        }
                    };
                    unit.execute_at_start(ctx, trampoline, false)?;
                }
            }

            let code = SbpfExitCode::from_u32(ctx.exit_code);
            match code {
                SbpfExitCode::Continue => {
                    cur_pc = ctx.next_pc as usize;
                    continue;
                }
                SbpfExitCode::ExactStepOoc => {
                    cur_pc = ctx.next_pc as usize;
                    single_step_mode = true;
                    continue;
                }
                other => return Ok(other),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::CTX_REGIONS_OFF;

    #[test]
    fn sbpf_jit_ctx_offsets_match_lean() {
        assert_eq!(std::mem::offset_of!(SbpfJitContext, cu_remaining) as i32, CTX_CU_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, exit_code) as i32, CTX_EXIT_CODE_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, call_depth) as i32, CTX_CALL_DEPTH_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, next_pc) as i32, CTX_NEXT_PC_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, syscall_or_op) as i32, CTX_SYSCALL_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, trampoline_ptr) as i32, CTX_TRAMPOLINE_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, callx_table) as i32, CTX_CALLX_TBL_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, num_slots) as i32, CTX_NUM_SLOTS_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, regs) as i32, CTX_REGS_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, regions) as i32, CTX_REGIONS_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, user_data) as i32, CTX_USER_DATA_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, slow_mem_addr) as i32, CTX_SLOW_MEM_ADDR_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, slow_mem_val) as i32, CTX_SLOW_MEM_VAL_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, cb_kind) as i32, CTX_CB_KIND_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, slow_mem_tail) as i32, CTX_SLOW_MEM_TAIL_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, frames_ptr) as i32, CTX_FRAMES_PTR_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, tlb) as i32, CTX_TLB_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, small_tlb) as i32, CTX_SMALL_TLB_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, slow_mem_calls) as i32, CTX_SLOW_MEM_CALLS_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, fixed_regions) as i32, CTX_FIXED_REGIONS_OFF);
        assert_eq!(std::mem::size_of::<TlbEntry>(), 32);
    }
}
