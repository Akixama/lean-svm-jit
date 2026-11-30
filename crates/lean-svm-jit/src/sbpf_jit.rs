//! Full `solana-sbpf` v0..=v4 compatibility x86-64 JIT backend built directly on
//! `lean-svm-jit`'s verified x86-64 instruction encoder (`x64::Insn`), register allocation
//! (`r0..r10` → `r8, rdi, rsi, r9, r10, r11, rbx, r12, r13, r14, rbp`, `r15` = `ctx`),
//! W^X `NativeCodeBuffer` (on `x86_64`), and verified x86-64 executor (on non-`x86_64`).
//!
//! Zero external dependencies. Provides 100% parity with `solana-sbpf`'s interpreter on:
//! - All ISA versions `V0..=V4` (including V0/V1/V2 hashed internal calls, V1/V2 dynamic stack
//!   frames, V2 PQR / moved memory classes / explicit sign ext / swapped sub imm / `hor64`,
//!   V3/V4 static syscalls / `jmp32` / `callx` dst reg).
//! - Exact `final_pc` (`vm.registers[11]`), exact `due_insn_count`, exact `instruction_count`,
//!   and exact `EbpfError` variant on every trap (including `DivideByZero` vs `DivideOverflow`,
//!   `CallDepthExceeded`, `CallOutsideTextSegment`, `ExecutionOverrun`, `UnsupportedInstruction`,
//!   `InvalidInstruction`, `ExceededMaxInstructions`, `SyscallError`, `AccessViolation`, and
//!   `StackAccessViolation`).
//! - Fast-path inline 4-region x86-64 memory bounds checking with cold slow-path fallback to
//!   `solana-sbpf`'s `MemoryMapping` (`>4` regions, unaligned regions, `AccessViolationHandler`
//!   COW redirection with mid-block CU consumption).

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
    pub callx_table: u64,             // offset 40 (*const u64 of length num_slots, or 0)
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
    /// Level-1 64-entry direct-mapped inline software TLB (2 KiB, 1 MiB buckets) for `rodata`,
    /// `stack`, `heap`, and large direct-mapped accounts at arbitrary unaligned offsets.
    pub tlb: [TlbEntry; TLB_SIZE],        // offset 3384..5432
    /// Level-2 64-entry direct-mapped inline software TLB (2 KiB, 128-byte buckets) for small
    /// direct-mapped accounts (< 64 KiB) packed at arbitrary unaligned offsets in the same page.
    pub small_tlb: [TlbEntry; TLB_SIZE],  // offset 5432..7480
    /// Counter of host `MemoryMapping` slow-path calls (for diagnostics & benchmarking).
    pub slow_mem_calls: u64,              // offset 7480
    /// Direct 4 GiB slot table (`slot = vm_addr >> 32 < 4`) for non-account regions:
    /// `[0] = V3/V4 rodata`, `[1] = V0..V2 rodata`, `[2] = stack`, `[3] = heap`.
    /// Populated ONLY when a slot contains a single contiguous non-COW `MemoryRegion` (empty
    /// `read_len = write_len = 0` otherwise, e.g., V0 stack frame gaps). Lets non-account accesses
    /// skip BOTH the software TLB hash AND `MemoryMapping` via a single `shr rcx, 32`!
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
    /// Static or legacy internal call (pushes frame, then checks `target_pc < num_slots`).
    CallImm { target_pc: usize },
    /// External syscall resolved by key hash.
    CallSyscall { hash: u32 },
    /// Indirect register call (`callx`).
    CallReg { reg: u8 },
    Exit,
    /// Runtime `EbpfError::UnsupportedInstruction` (e.g., 2nd slot of `lddw` or unresolved `call`).
    TrapUnsupported,
    /// Runtime `EbpfError::InvalidInstruction` (e.g., `le`/`be` with imm not in {16, 32, 64}).
    TrapInvalid,
}

impl SbpfOp {
    #[inline]
    const fn slots(self) -> usize {
        match self {
            Self::Lddw { .. } => 2,
            _ => 1,
        }
    }

    #[inline]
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

#[derive(Debug, Clone, Copy)]
struct Block {
    start_pc: usize,
    end_pc: usize,
    insn_count: usize,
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

const LBL_EPILOGUE: usize = 0;
const LBL_EPILOGUE_NOSTORE: usize = 1;
const LBL_TRAP_DIV_ZERO: usize = 2;
const LBL_TRAP_DIV_OVERFLOW: usize = 3;
const LBL_TRAP_DEPTH: usize = 4;
const LBL_TRAP_CALL_OUTSIDE: usize = 5;
const LBL_TRAP_UNSUPPORTED: usize = 6;
const LBL_TRAP_INVALID: usize = 7;
const NUM_GLOBAL_LBLS: usize = 8;
const LBL_BLOCK_BASE: usize = 16;
const LBL_LOCAL_BASE: usize = 10_000_000;

#[derive(Debug, Clone, Copy)]
enum JitItem {
    Insn(X64Insn),
    Label(usize),
    JmpLbl(usize),
    JccLbl(Cond, usize),
}

impl JitItem {
    #[inline]
    const fn byte_len(self) -> usize {
        match self {
            Self::Insn(i) => x64::encoded_len(i),
            Self::Label(_) => 0,
            Self::JmpLbl(_) => 5,
            Self::JccLbl(_, _) => 6,
        }
    }
}

struct Emitter {
    items: Vec<JitItem>,
    next_lbl: usize,
    eager: bool,
    num_slots: usize,
}

impl Emitter {
    fn new(cap: usize, eager: bool, num_slots: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            next_lbl: LBL_LOCAL_BASE,
            eager,
            num_slots,
        }
    }
    #[inline]
    fn emit(&mut self, i: X64Insn) {
        self.items.push(JitItem::Insn(i));
    }
    #[inline]
    fn emit_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            self.items.push(JitItem::Insn(i));
        }
    }
    #[inline]
    fn label(&mut self, id: usize) {
        self.items.push(JitItem::Label(id));
    }
    #[inline]
    fn jmp(&mut self, id: usize) {
        self.items.push(JitItem::JmpLbl(id));
    }
    #[inline]
    fn jcc(&mut self, cc: Cond, id: usize) {
        self.items.push(JitItem::JccLbl(cc, id));
    }
    #[inline]
    fn fresh_label(&mut self) -> usize {
        let id = self.next_lbl;
        self.next_lbl += 1;
        id
    }
}

#[inline]
const fn sext32_to_64(imm: i32) -> u64 {
    (imm as i64) as u64
}

#[inline]
const fn zext32(x: u64) -> u64 {
    x & 0xFFFF_FFFF
}

#[inline]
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

fn decode_program(
    cfg: SbpfCompileConfig,
    text: &[u8],
    lookup_syscall: &dyn Fn(u32) -> bool,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> Result<Vec<SbpfOp>, SbpfCompileError> {
    let ver = cfg.version;
    let num_slots = text.len() / 8;
    let mut ops = vec![SbpfOp::TrapUnsupported; num_slots];
    let mut pc = 0usize;
    while pc < num_slots {
        let off = pc * 8;
        let opc = text[off];
        let regs = text[off + 1];
        let dst = regs & 0x0F;
        let src = (regs >> 4) & 0x0F;
        let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
        let imm_u = u32::from_le_bytes([text[off + 4], text[off + 5], text[off + 6], text[off + 7]]);
        let imm_s = imm_u as i32;
        let target_pc = (pc as isize) + 1 + (o16 as isize);

        // Guard dst/src bounds against x86-64 register map (valid sBPF regs are 0..=10).
        // Unverified inputs with invalid register numbers fail cleanly at compile time.
        let bad = || Err(SbpfCompileError::UnsupportedInstruction);

        let op = match opc {
            0x18 if !ver.disable_lddw() => {
                if pc + 1 >= num_slots {
                    return bad();
                }
                let off2 = (pc + 1) * 8;
                let imm2_u = u32::from_le_bytes([
                    text[off2 + 4],
                    text[off2 + 5],
                    text[off2 + 6],
                    text[off2 + 7],
                ]);
                let full = (imm_u as u64) | ((imm2_u as u64) << 32);
                ops[pc] = SbpfOp::Lddw { dst, imm: full };
                ops[pc + 1] = SbpfOp::TrapUnsupported;
                pc += 2;
                continue;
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

            // CALL_IMM (mirrors `solana-sbpf/src/interpreter.rs` lines 565-600)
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
                        return bad();
                    }
                    imm_u as u8
                };
                SbpfOp::CallReg { reg }
            }

            // EXIT
            0x95 => SbpfOp::Exit,

            _ => return bad(),
        };
        ops[pc] = op;
        pc += 1;
    }
    Ok(ops)
}

fn partition_blocks(ops: &[SbpfOp], entry_pc: usize) -> (Vec<bool>, Vec<Block>) {
    let n = ops.len();
    let mut is_leader = vec![false; n];
    if n == 0 {
        return (is_leader, Vec::new());
    }
    is_leader[0] = true;
    if entry_pc < n {
        is_leader[entry_pc] = true;
    }
    let mut pc = 0usize;
    while pc < n {
        let op = ops[pc];
        let slots = op.slots();
        let next = pc + slots;
        if let SbpfOp::Lddw { .. } = op {
            // Second half of LDDW is a valid target slot that traps with UnsupportedInstruction.
            if pc + 1 < n {
                is_leader[pc + 1] = true;
            }
        }
        match op {
            SbpfOp::Ja { target_pc }
            | SbpfOp::Jcc64Imm { target_pc, .. }
            | SbpfOp::Jcc64Reg { target_pc, .. }
            | SbpfOp::Jcc32Imm { target_pc, .. }
            | SbpfOp::Jcc32Reg { target_pc, .. } => {
                if target_pc >= 0 && (target_pc as usize) < n {
                    is_leader[target_pc as usize] = true;
                }
                if next < n {
                    is_leader[next] = true;
                }
            }
            SbpfOp::CallImm { target_pc } => {
                if target_pc < n {
                    is_leader[target_pc] = true;
                }
                if next < n {
                    is_leader[next] = true;
                }
            }
            SbpfOp::CallSyscall { .. }
            | SbpfOp::CallReg { .. }
            | SbpfOp::Exit
            | SbpfOp::TrapUnsupported
            | SbpfOp::TrapInvalid => {
                if next < n {
                    is_leader[next] = true;
                }
            }
            _ => {}
        }
        pc = next;
    }

    let mut blocks = Vec::new();
    let mut cur = 0usize;
    while cur < n {
        if !is_leader[cur] {
            cur += 1;
            continue;
        }
        let start = cur;
        let mut count = 0usize;
        loop {
            let op = ops[cur];
            let slots = op.slots();
            count += 1;
            cur += slots;
            if op.is_terminator() || cur >= n || is_leader[cur] {
                break;
            }
            // If this instruction was an LDDW, we skipped over cur-1 (the 2nd half),
            // which was marked `is_leader[pc+1] = true`. We must also emit a standalone
            // 1-slot trap block for that 2nd half (done below!).
        }
        blocks.push(Block {
            start_pc: start,
            end_pc: cur,
            insn_count: count,
        });
    }

    // Add 1-slot trap blocks for every LDDW 2nd slot so `callx` or `entry_pc` landing on
    // the 2nd half of an LDDW executes a real 1-CU `TrapUnsupported` block!
    let mut pc2 = 0usize;
    while pc2 < n {
        if let SbpfOp::Lddw { .. } = ops[pc2] {
            if pc2 + 1 < n {
                blocks.push(Block {
                    start_pc: pc2 + 1,
                    end_pc: pc2 + 2,
                    insn_count: 1,
                });
            }
            pc2 += 2;
        } else {
            pc2 += 1;
        }
    }

    (is_leader, blocks)
}

fn emit_load_guest_regs(e: &mut Emitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_store_guest_regs(e: &mut Emitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Store64(Reg::R15, xr, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_prologue(e: &mut Emitter) {
    e.emit_all(&[
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::Rbp),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::PushReg(Reg::R14),
        X64Insn::PushReg(Reg::R15),
        X64Insn::PushReg(Reg::Rax),
        X64Insn::MovRR64(Reg::R15, Reg::Rdi),
    ]);
    emit_load_guest_regs(e);
}

fn emit_epilogue_and_traps(e: &mut Emitter) {
    e.label(LBL_EPILOGUE);
    emit_store_guest_regs(e);
    e.label(LBL_EPILOGUE_NOSTORE);
    e.emit_all(&[
        X64Insn::PopReg(Reg::Rax),
        X64Insn::PopReg(Reg::R15),
        X64Insn::PopReg(Reg::R14),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbp),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::Ret,
    ]);
    for &(lbl, code) in &[
        (LBL_TRAP_DIV_ZERO, SbpfExitCode::DivideByZero),
        (LBL_TRAP_DIV_OVERFLOW, SbpfExitCode::DivideOverflow),
        (LBL_TRAP_DEPTH, SbpfExitCode::CallDepthExceeded),
        (LBL_TRAP_CALL_OUTSIDE, SbpfExitCode::CallOutsideTextSegment),
        (LBL_TRAP_UNSUPPORTED, SbpfExitCode::UnsupportedInstruction),
        (LBL_TRAP_INVALID, SbpfExitCode::InvalidInstruction),
    ] {
        e.label(lbl);
        e.emit(X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, code as i32));
        e.jmp(LBL_EPILOGUE);
    }
}

/// Emit a mid-block trap stub: refunds `tail` unexecuted instructions back to `cu_remaining`,
/// stores `fault_pc` to `ctx.next_pc`, and jumps to `trap_lbl`.
fn emit_trap_with_pc(e: &mut Emitter, fault_pc: usize, tail: usize, trap_lbl: usize) {
    if tail > 0 {
        e.emit(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, -(tail as i32)));
    }
    e.emit_all(&[
        X64Insn::MovImm64(Reg::Rax, fault_pc as u64),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
    ]);
    e.jmp(trap_lbl);
}

fn emit_udiv64(e: &mut Emitter, dst: Reg, is_mod: bool, pc: usize, tail: usize) {
    let ok = e.fresh_label();
    e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::Ne, ok);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_ZERO);
    e.label(ok);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_udiv32(e: &mut Emitter, dst: Reg, is_mod: bool, pc: usize, tail: usize) {
    let ok = e.fresh_label();
    e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::Ne, ok);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_ZERO);
    e.label(ok);
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv64(e: &mut Emitter, dst: Reg, is_mod: bool, pc: usize, tail: usize) {
    let not_zero = e.fresh_label();
    let do_div = e.fresh_label();
    e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::Ne, not_zero);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_ZERO);
    e.label(not_zero);
    e.emit(X64Insn::CmpImm64(Reg::Rcx, -1));
    e.jcc(Cond::Ne, do_div);
    e.emit_all(&[
        X64Insn::MovImm64(Reg::Rdx, 0x8000_0000_0000_0000),
        X64Insn::CmpRR64(dst, Reg::Rdx),
    ]);
    e.jcc(Cond::Ne, do_div);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_OVERFLOW);
    e.label(do_div);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::Cqo,
        X64Insn::Idiv64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv32(e: &mut Emitter, dst: Reg, is_mod: bool, pc: usize, tail: usize) {
    let not_zero = e.fresh_label();
    let do_div = e.fresh_label();
    e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::Ne, not_zero);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_ZERO);
    e.label(not_zero);
    e.emit(X64Insn::CmpImm32(Reg::Rcx, -1));
    e.jcc(Cond::Ne, do_div);
    e.emit(X64Insn::CmpImm32(dst, i32::MIN));
    e.jcc(Cond::Ne, do_div);
    emit_trap_with_pc(e, pc, tail, LBL_TRAP_DIV_OVERFLOW);
    e.label(do_div);
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::Cdq,
        X64Insn::Idiv32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

/// Fast-path inline 4-region x86-64 bounds check + slow-path host `MemoryMapping` fallback.
/// Expects `Rax = vm_addr`.
/// For loads (`store_val = None`), loads into `dst_reg`.
/// For stores (`store_val = Some(StoreVal)`), stores register or immediate value.
#[derive(Clone, Copy)]
enum StoreVal {
    Reg(Reg),
    Imm(i32),
}

fn emit_mem_access(
    e: &mut Emitter,
    w: MemWidth,
    pc: usize,
    tail: usize,
    load_dst: Option<u8>,
    store_val: Option<StoreVal>,
) {
    let is_store = store_val.is_some();
    let done_lbl = e.fresh_label();
    let hit_lbl = e.fresh_label();
    let fixed_miss_lbl = e.fresh_label();
    let acct_tlb_lbl = e.fresh_label();
    let l2_probe_lbl = e.fresh_label();
    let slow_restore_lbl = e.fresh_label();
    let width_i32 = w.bytes() as i32;
    let fixed_len_off = if is_store { CTX_FIXED_REGIONS_OFF + 16 } else { CTX_FIXED_REGIONS_OFF + 8 };
    let l1_len_off = if is_store { CTX_TLB_OFF + 16 } else { CTX_TLB_OFF + 8 };
    let l2_len_off = if is_store { CTX_SMALL_TLB_OFF + 16 } else { CTX_SMALL_TLB_OFF + 8 };

    // Non-account fast path (`slot = vm_addr >> 32 < 4`: rodata / stack / heap):
    // 1 bit-shift + direct 4-slot table lookup — skips BOTH the TLB hash AND `MemoryMapping`!
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 32),
        X64Insn::CmpImm64(Reg::Rcx, 4),
    ]);
    e.jcc(Cond::Ae, acct_tlb_lbl);
    e.emit_all(&[
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc(Cond::B, fixed_miss_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, fixed_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc(Cond::B, fixed_miss_lbl);
    e.emit_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc(Cond::A, fixed_miss_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_FIXED_REGIONS_OFF + 24),
        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
    ]);
    e.jmp(hit_lbl);

    // Non-account miss (e.g., V0 stack frame gaps, RO write, or custom multi-region slot):
    // restore exact `vm_addr` and fall through to TLB -> `MemoryMapping`.
    e.label(fixed_miss_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
    ]);

    // Level-1 fast path (account regions `vm_addr >= 0x4_0000_0000` + multi-region fallback):
    // O(1) probe into 64-entry large-region TLB (`((va>>20)^(va>>28)) & 63`).
    e.label(acct_tlb_lbl);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 20),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rdx, 28),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_TLB_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx), // rax = off
    ]);
    e.jcc(Cond::B, l2_probe_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l1_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc(Cond::B, l2_probe_lbl);
    e.emit_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc(Cond::A, l2_probe_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
    ]);
    e.jmp(hit_lbl);

    // Level-2 fast path (ONLY executed on L1 miss): restore `Rax = vm_addr`, then O(1) probe
    // into 64-entry small-account TLB (`((va>>7)^(va>>13)) & 63`) for tightly packed unaligned
    // small accounts (< 64 KiB) sharing a 1 MiB window.
    e.label(l2_probe_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_TLB_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx), // restore exact vm_addr
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 7),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rdx, 13),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx), // rax = off
    ]);
    e.jcc(Cond::B, slow_restore_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l2_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc(Cond::B, slow_restore_lbl);
    e.emit_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc(Cond::A, slow_restore_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_SMALL_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
    ]);

    // Shared memory load/store on either L1 or L2 hit (`Rcx = verified host_addr`).
    e.label(hit_lbl);
    match (load_dst, store_val) {
        (Some(dst), None) => {
            let xd = map_reg(dst);
            let insn = match w {
                MemWidth::B1 => X64Insn::Load8z(xd, Reg::Rcx, 0),
                MemWidth::B2 => X64Insn::Load16z(xd, Reg::Rcx, 0),
                MemWidth::B4 => X64Insn::Load32(xd, Reg::Rcx, 0),
                MemWidth::B8 => X64Insn::Load64(xd, Reg::Rcx, 0),
            };
            e.emit(insn);
        }
        (None, Some(StoreVal::Reg(xs))) => {
            let insn = match w {
                MemWidth::B1 => X64Insn::Store8(Reg::Rcx, xs, 0),
                MemWidth::B2 => X64Insn::Store16(Reg::Rcx, xs, 0),
                MemWidth::B4 => X64Insn::Store32(Reg::Rcx, xs, 0),
                MemWidth::B8 => X64Insn::Store64(Reg::Rcx, xs, 0),
            };
            e.emit(insn);
        }
        (None, Some(StoreVal::Imm(imm))) => match w {
            MemWidth::B1 => e.emit_all(&[
                X64Insn::MovImm32(Reg::Rax, imm as u32),
                X64Insn::Store8(Reg::Rcx, Reg::Rax, 0),
            ]),
            MemWidth::B2 => e.emit_all(&[
                X64Insn::MovImm32(Reg::Rax, imm as u32),
                X64Insn::Store16(Reg::Rcx, Reg::Rax, 0),
            ]),
            MemWidth::B4 => e.emit_all(&[
                X64Insn::MovImm32(Reg::Rax, imm as u32),
                X64Insn::Store32(Reg::Rcx, Reg::Rax, 0),
            ]),
            MemWidth::B8 => e.emit_all(&[
                X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                X64Insn::Store64(Reg::Rcx, Reg::Rax, 0),
            ]),
        },
        _ => unreachable!(),
    }
    e.jmp(done_lbl);

    // Cold slow path: restore `Rax = vm_addr = off + small_tlb[idx].vaddr`, then invoke host
    // `MemoryMapping` (`load_first_attempt`/`second_attempt` or store) + refill TLB.
    e.label(slow_restore_lbl);
    e.emit_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_ADDR_OFF),
    ]);
    match store_val {
        Some(StoreVal::Reg(xs)) => {
            e.emit(X64Insn::Store64(Reg::R15, xs, CTX_SLOW_MEM_VAL_OFF));
        }
        Some(StoreVal::Imm(imm)) => {
            let val = match w {
                MemWidth::B8 => sext32_to_64(imm),
                _ => (imm as u32) as u64,
            };
            e.emit_all(&[
                X64Insn::MovImm64(Reg::Rax, val),
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_VAL_OFF),
            ]);
        }
        None => {}
    }
    emit_store_guest_regs(e);
    if tail > 0 {
        e.emit(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, -(tail as i32)));
    }
    let dst_bits = (load_dst.unwrap_or(0) as u64) << 16;
    let store_bit = if is_store { 1u64 << 8 } else { 0 };
    let packed = dst_bits | store_bit | w.bytes();
    e.emit_all(&[
        X64Insn::MovImm64(Reg::Rax, packed),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SYSCALL_OFF),
        X64Insn::MovImm64(Reg::Rax, pc as u64),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
        X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_SLOW_MEM),
        X64Insn::StoreMemImm32(Reg::R15, CTX_SLOW_MEM_TAIL_OFF, tail as i32),
        X64Insn::MovRR64(Reg::Rdi, Reg::R15),
        X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
        X64Insn::CallReg(Reg::Rax),
        X64Insn::TestRR32(Reg::Rax, Reg::Rax),
    ]);
    e.jcc(Cond::Ne, LBL_EPILOGUE_NOSTORE);
    emit_load_guest_regs(e);
    if let Some(dst) = load_dst {
        e.emit(X64Insn::Load64(map_reg(dst), Reg::R15, CTX_SLOW_MEM_VAL_OFF));
    }
    e.label(done_lbl);
}

fn emit_transfer(e: &mut Emitter, target_pc: isize) {
    if e.eager && target_pc >= 0 && (target_pc as usize) < e.num_slots {
        e.jmp(LBL_BLOCK_BASE + (target_pc as usize));
    } else {
        e.emit_all(&[
            X64Insn::MovImm64(Reg::Rax, target_pc as u64),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp(LBL_EPILOGUE);
    }
}

fn emit_jcc(e: &mut Emitter, cond: JmpCond, target_pc: isize, next_pc: usize) {
    let xcc = map_jmp_cond(cond);
    if e.eager && target_pc >= 0 && (target_pc as usize) < e.num_slots {
        e.jcc(xcc, LBL_BLOCK_BASE + (target_pc as usize));
        // Fallthrough to next_pc
        if next_pc < e.num_slots {
            e.jmp(LBL_BLOCK_BASE + next_pc);
        } else {
            emit_transfer(e, next_pc as isize);
        }
    } else {
        let taken = e.fresh_label();
        e.jcc(xcc, taken);
        emit_transfer(e, next_pc as isize);
        e.label(taken);
        emit_transfer(e, target_pc);
    }
}

fn emit_push_frame(cfg: SbpfCompileConfig, e: &mut Emitter, fault_pc: usize, ret_pc: usize) {
    if cfg.max_call_depth <= 1 {
        // `call_depth` becomes 1 >= max_call_depth -> immediate CallDepthExceeded!
        e.emit_all(&[
            X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
            X64Insn::AddImm32(Reg::Rcx, 1),
            X64Insn::Store32(Reg::R15, Reg::Rcx, CTX_CALL_DEPTH_OFF),
        ]);
        emit_trap_with_pc(e, fault_pc, 0, LBL_TRAP_DEPTH);
        return;
    }
    let ok = e.fresh_label();
    e.emit_all(&[
        X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rcx),
        X64Insn::AddImm32(Reg::Rdx, 1),
        X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
        X64Insn::CmpImm32(Reg::Rdx, cfg.max_call_depth as i32),
    ]);
    e.jcc(Cond::B, ok);
    emit_trap_with_pc(e, fault_pc, 0, LBL_TRAP_DEPTH);
    e.label(ok);
    e.emit_all(&[
        X64Insn::MovImm32(Reg::Rdx, 48),
        X64Insn::ImulRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::Load64(Reg::Rdx, Reg::R15, CTX_FRAMES_PTR_OFF),
        X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::Store64(Reg::Rcx, Reg::Rbx, 0),
        X64Insn::Store64(Reg::Rcx, Reg::R12, 8),
        X64Insn::Store64(Reg::Rcx, Reg::R13, 16),
        X64Insn::Store64(Reg::Rcx, Reg::R14, 24),
        X64Insn::Store64(Reg::Rcx, Reg::Rbp, 32),
        X64Insn::MovImm64(Reg::Rdx, ret_pc as u64),
        X64Insn::Store64(Reg::Rcx, Reg::Rdx, 40),
    ]);
    if !cfg.version.manual_stack_frame_bump() && cfg.stack_frame_size != 0 {
        e.emit(X64Insn::AddImm64(Reg::Rbp, cfg.stack_frame_size as i32));
    }
}

fn compile_op(
    cfg: SbpfCompileConfig,
    pc: usize,
    tail: usize,
    op: SbpfOp,
    e: &mut Emitter,
) {
    let ver = cfg.version;
    let next_pc = pc + op.slots();
    match op {
        SbpfOp::Alu64Imm { op, dst, imm } => {
            let xd = map_reg(dst);
            match op {
                AluOp::Add => e.emit(X64Insn::AddImm64(xd, imm)),
                AluOp::Sub => {
                    if ver.swap_sub_imm() {
                        e.emit_all(&[
                            X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                            X64Insn::SubRR64(Reg::Rax, xd),
                            X64Insn::MovRR64(xd, Reg::Rax),
                        ]);
                    } else {
                        e.emit(X64Insn::SubImm64(xd, imm));
                    }
                }
                AluOp::Mul => e.emit_all(&[
                    X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                    X64Insn::ImulRR64(xd, Reg::Rax),
                ]),
                AluOp::Div => {
                    let d = if ver.enable_pqr() {
                        zext32(sext32_to_64(imm))
                    } else {
                        sext32_to_64(imm)
                    };
                    e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, false, pc, tail);
                }
                AluOp::Mod => {
                    let d = if ver.enable_pqr() {
                        zext32(sext32_to_64(imm))
                    } else {
                        sext32_to_64(imm)
                    };
                    e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, true, pc, tail);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, false, pc, tail);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, true, pc, tail);
                }
                AluOp::Or => e.emit(X64Insn::OrImm64(xd, imm)),
                AluOp::And => e.emit(X64Insn::AndImm64(xd, imm)),
                AluOp::Xor => e.emit(X64Insn::XorImm64(xd, imm)),
                AluOp::Mov => e.emit(X64Insn::MovImm64(xd, sext32_to_64(imm))),
                AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit(X64Insn::ShlImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Rsh => e.emit(X64Insn::ShrImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Arsh => e.emit(X64Insn::SarImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Uhmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm32(Reg::Rcx, imm as u32),
                    X64Insn::Mul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Shmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)),
                    X64Insn::Imul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Hor64 => {
                    let hi = ((imm as u32) as u64) << 32;
                    e.emit_all(&[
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
                AluOp::Add => e.emit(X64Insn::AddRR64(xd, xs)),
                AluOp::Sub => e.emit(X64Insn::SubRR64(xd, xs)),
                AluOp::Mul => e.emit(X64Insn::ImulRR64(xd, xs)),
                AluOp::Div => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_udiv64(e, xd, false, pc, tail);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_udiv64(e, xd, true, pc, tail);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, false, pc, tail);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, true, pc, tail);
                }
                AluOp::Or => e.emit(X64Insn::OrRR64(xd, xs)),
                AluOp::And => e.emit(X64Insn::AndRR64(xd, xs)),
                AluOp::Xor => e.emit(X64Insn::XorRR64(xd, xs)),
                AluOp::Mov => e.emit(X64Insn::MovRR64(xd, xs)),
                AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShlCl64(xd)]),
                AluOp::Rsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShrCl64(xd)]),
                AluOp::Arsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::SarCl64(xd)]),
                AluOp::Uhmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::Mul64(xs),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Shmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::Imul64(xs),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Hor64 => {}
            }
        }
        SbpfOp::Alu32Imm { op, dst, imm } => {
            let xd = map_reg(dst);
            let maybe_sext = |e: &mut Emitter| {
                if !ver.explicit_sign_ext() {
                    e.emit(X64Insn::Movsx64_32(xd, xd));
                }
            };
            match op {
                AluOp::Add => {
                    e.emit(X64Insn::AddImm32(xd, imm));
                    maybe_sext(e);
                }
                AluOp::Sub => {
                    if ver.swap_sub_imm() {
                        e.emit_all(&[
                            X64Insn::MovImm32(Reg::Rax, imm as u32),
                            X64Insn::SubRR32(Reg::Rax, xd),
                            X64Insn::MovRR32(xd, Reg::Rax),
                        ]);
                    } else {
                        e.emit(X64Insn::SubImm32(xd, imm));
                    }
                    maybe_sext(e);
                }
                AluOp::Mul => {
                    e.emit_all(&[
                        X64Insn::MovImm32(Reg::Rax, imm as u32),
                        X64Insn::ImulRR32(xd, Reg::Rax),
                    ]);
                    if !ver.enable_pqr() {
                        maybe_sext(e);
                    }
                }
                AluOp::Div => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, false, pc, tail);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, true, pc, tail);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, false, pc, tail);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, true, pc, tail);
                }
                AluOp::Or => e.emit(X64Insn::OrImm32(xd, imm)),
                AluOp::And => e.emit(X64Insn::AndImm32(xd, imm)),
                AluOp::Xor => e.emit(X64Insn::XorImm32(xd, imm)),
                AluOp::Mov => e.emit(X64Insn::MovImm32(xd, imm as u32)),
                AluOp::Neg => e.emit(X64Insn::Neg32(xd)),
                AluOp::Lsh => e.emit(X64Insn::ShlImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Rsh => e.emit(X64Insn::ShrImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Arsh => e.emit(X64Insn::SarImm32(xd, ((imm as u32) & 31) as u8)),
                AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
            }
        }
        SbpfOp::Alu32Reg { op, dst, src } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            let maybe_sext = |e: &mut Emitter| {
                if !ver.explicit_sign_ext() {
                    e.emit(X64Insn::Movsx64_32(xd, xd));
                }
            };
            match op {
                AluOp::Add => {
                    e.emit(X64Insn::AddRR32(xd, xs));
                    maybe_sext(e);
                }
                AluOp::Sub => {
                    e.emit(X64Insn::SubRR32(xd, xs));
                    maybe_sext(e);
                }
                AluOp::Mul => {
                    e.emit(X64Insn::ImulRR32(xd, xs));
                    if !ver.enable_pqr() {
                        maybe_sext(e);
                    }
                }
                AluOp::Div => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_udiv32(e, xd, false, pc, tail);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_udiv32(e, xd, true, pc, tail);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, false, pc, tail);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, true, pc, tail);
                }
                AluOp::Or => e.emit(X64Insn::OrRR32(xd, xs)),
                AluOp::And => e.emit(X64Insn::AndRR32(xd, xs)),
                AluOp::Xor => e.emit(X64Insn::XorRR32(xd, xs)),
                AluOp::Mov => {
                    if ver.explicit_sign_ext() {
                        e.emit(X64Insn::Movsx64_32(xd, xs));
                    } else {
                        e.emit(X64Insn::MovRR32(xd, xs));
                    }
                }
                AluOp::Neg => e.emit(X64Insn::Neg32(xd)),
                AluOp::Lsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShlCl32(xd)]),
                AluOp::Rsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShrCl32(xd)]),
                AluOp::Arsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::SarCl32(xd)]),
                AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
            }
        }
        SbpfOp::Endian { kind, dst } => {
            let xd = map_reg(dst);
            match kind {
                EndianKind::Le16 => e.emit(X64Insn::AndImm64(xd, 0xFFFF)),
                EndianKind::Le32 => e.emit(X64Insn::MovRR32(xd, xd)),
                EndianKind::Le64 => {}
                EndianKind::Be16 => e.emit_all(&[
                    X64Insn::AndImm64(xd, 0xFFFF),
                    X64Insn::Rol16Imm(xd, 8),
                ]),
                EndianKind::Be32 => e.emit(X64Insn::Bswap32(xd)),
                EndianKind::Be64 => e.emit(X64Insn::Bswap64(xd)),
            }
        }
        SbpfOp::Lddw { dst, imm } => e.emit(X64Insn::MovImm64(map_reg(dst), imm)),
        SbpfOp::Ldx { w, dst, src, off } => {
            e.emit(X64Insn::MovRR64(Reg::Rax, map_reg(src)));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, tail, Some(dst), None);
        }
        SbpfOp::Stx { w, dst, src, off } => {
            e.emit(X64Insn::MovRR64(Reg::Rax, map_reg(dst)));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, tail, None, Some(StoreVal::Reg(map_reg(src))));
        }
        SbpfOp::StImm { w, dst, off, imm } => {
            e.emit(X64Insn::MovRR64(Reg::Rax, map_reg(dst)));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            emit_mem_access(e, w, pc, tail, None, Some(StoreVal::Imm(imm)));
        }
        SbpfOp::Ja { target_pc } => emit_transfer(e, target_pc),
        SbpfOp::Jcc64Imm { cond, dst, target_pc, imm } => {
            let xd = map_reg(dst);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestImm64(xd, imm)),
                _ => e.emit(X64Insn::CmpImm64(xd, imm)),
            }
            emit_jcc(e, cond, target_pc, next_pc);
        }
        SbpfOp::Jcc64Reg { cond, dst, src, target_pc } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestRR64(xd, xs)),
                _ => e.emit(X64Insn::CmpRR64(xd, xs)),
            }
            emit_jcc(e, cond, target_pc, next_pc);
        }
        SbpfOp::Jcc32Imm { cond, dst, target_pc, imm } => {
            let xd = map_reg(dst);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestImm32(xd, imm)),
                _ => e.emit(X64Insn::CmpImm32(xd, imm)),
            }
            emit_jcc(e, cond, target_pc, next_pc);
        }
        SbpfOp::Jcc32Reg { cond, dst, src, target_pc } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestRR32(xd, xs)),
                _ => e.emit(X64Insn::CmpRR32(xd, xs)),
            }
            emit_jcc(e, cond, target_pc, next_pc);
        }
        SbpfOp::CallImm { target_pc } => {
            emit_push_frame(cfg, e, pc, next_pc);
            if cfg.max_call_depth <= 1 {
                return;
            }
            if target_pc < e.num_slots {
                emit_transfer(e, target_pc as isize);
            } else {
                emit_trap_with_pc(e, pc, 0, LBL_TRAP_CALL_OUTSIDE);
            }
        }
        SbpfOp::CallSyscall { hash } => {
            emit_store_guest_regs(e);
            e.emit_all(&[
                X64Insn::MovImm64(Reg::Rax, hash as u64),
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SYSCALL_OFF),
                X64Insn::MovImm64(Reg::Rax, pc as u64),
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_SYSCALL),
                X64Insn::MovRR64(Reg::Rdi, Reg::R15),
                X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
                X64Insn::CallReg(Reg::Rax),
                X64Insn::TestRR32(Reg::Rax, Reg::Rax),
            ]);
            e.jcc(Cond::Ne, LBL_EPILOGUE_NOSTORE);
            emit_load_guest_regs(e);
            emit_transfer(e, next_pc as isize);
        }
        SbpfOp::CallReg { reg } => {
            // Read target address BEFORE `push_frame` (matches `interpreter.rs` for e.g. `callx r10`).
            e.emit(X64Insn::Store64(Reg::R15, map_reg(reg), CTX_SLOW_MEM_ADDR_OFF));
            emit_push_frame(cfg, e, pc, next_pc);
            if cfg.max_call_depth <= 1 {
                return;
            }
            let in_bounds = e.fresh_label();
            e.emit_all(&[
                X64Insn::Load64(Reg::Rax, Reg::R15, CTX_SLOW_MEM_ADDR_OFF),
                X64Insn::MovImm64(Reg::Rcx, cfg.text_vaddr),
                X64Insn::SubRR64(Reg::Rax, Reg::Rcx),
                X64Insn::ShrImm64(Reg::Rax, 3),
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
            ]);
            e.jcc(Cond::B, in_bounds);
            emit_trap_with_pc(e, pc, 0, LBL_TRAP_CALL_OUTSIDE);
            e.label(in_bounds);

            let miss = e.fresh_label();
            if e.eager {
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                    X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
                ]);
                e.jcc(Cond::E, miss);
                e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                    X64Insn::ShlImm64(Reg::Rdx, 3),
                    X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                    X64Insn::Load64(Reg::Rdx, Reg::Rcx, 0),
                    X64Insn::TestRR64(Reg::Rdx, Reg::Rdx),
                ]);
                e.jcc(Cond::E, miss);
                e.emit(X64Insn::JmpReg(Reg::Rdx));
            }
            e.label(miss);
            e.emit_all(&[
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
            ]);
            e.jmp(LBL_EPILOGUE);
        }
        SbpfOp::Exit => {
            let pop_lbl = e.fresh_label();
            e.emit_all(&[
                X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
                X64Insn::TestRR32(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc(Cond::Ne, pop_lbl);
            e.emit_all(&[
                X64Insn::MovImm64(Reg::Rax, pc as u64),
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, SbpfExitCode::Ok as i32),
            ]);
            e.jmp(LBL_EPILOGUE);
            e.label(pop_lbl);
            e.emit_all(&[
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
            let miss = e.fresh_label();
            if e.eager {
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                    X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
                ]);
                e.jcc(Cond::Ae, miss);
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                    X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
                ]);
                e.jcc(Cond::E, miss);
                e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                    X64Insn::ShlImm64(Reg::Rdx, 3),
                    X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                    X64Insn::Load64(Reg::Rdx, Reg::Rcx, 0),
                    X64Insn::TestRR64(Reg::Rdx, Reg::Rdx),
                ]);
                e.jcc(Cond::E, miss);
                e.emit(X64Insn::JmpReg(Reg::Rdx));
            }
            e.label(miss);
            e.emit_all(&[
                X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
            ]);
            e.jmp(LBL_EPILOGUE);
        }
        SbpfOp::TrapUnsupported => emit_trap_with_pc(e, pc, tail, LBL_TRAP_UNSUPPORTED),
        SbpfOp::TrapInvalid => emit_trap_with_pc(e, pc, tail, LBL_TRAP_INVALID),
    }
}

fn compile_block(cfg: SbpfCompileConfig, ops: &[SbpfOp], blk: Block, e: &mut Emitter) {
    e.label(LBL_BLOCK_BASE + blk.start_pc);
    let k = blk.insn_count as i32;
    let body_ok = e.fresh_label();
    e.emit(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, k));
    e.jcc(Cond::Ge, body_ok);
    // Budget < k: restore pre-block `cu_remaining` and step exact remaining instructions!
    e.emit_all(&[
        X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, -k),
        X64Insn::MovImm64(Reg::Rax, blk.start_pc as u64),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
        X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            SbpfExitCode::ExactStepOoc as i32,
        ),
    ]);
    e.jmp(LBL_EPILOGUE);
    e.label(body_ok);

    let mut pc = blk.start_pc;
    let mut step_idx = 0usize;
    let mut terminated = false;
    while pc < blk.end_pc {
        let op = ops[pc];
        let tail = blk.insn_count.saturating_sub(step_idx + 1);
        compile_op(cfg, pc, tail, op, e);
        terminated = op.is_terminator();
        pc += op.slots();
        step_idx += 1;
    }
    if !terminated {
        emit_transfer(e, blk.end_pc as isize);
    }
}

struct AssembledUnit {
    bytes: Vec<u8>,
    pc_offsets: Vec<Option<usize>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    native: x64::NativeCodeBuffer,
    #[cfg(all(target_arch = "x86_64", unix))]
    callx_table: Vec<u64>,
}

// SAFETY: `NativeCodeBuffer` is immutable RX mapped memory after sealing and `callx_table`
// points into it; concurrent reads/executions across threads are completely data-race-free.
unsafe impl Send for AssembledUnit {}
unsafe impl Sync for AssembledUnit {}

impl AssembledUnit {
    fn assemble(
        num_slots: usize,
        items: &[JitItem],
        max_local_lbl: usize,
    ) -> Result<Self, SbpfCompileError> {
        let local_count = max_local_lbl.saturating_sub(LBL_LOCAL_BASE);
        let mut global_offs = [0usize; NUM_GLOBAL_LBLS];
        let mut pc_offsets = vec![None; num_slots];
        let mut local_offs = vec![0usize; local_count];
        let mut pos = 0usize;
        for &item in items {
            match item {
                JitItem::Label(id) => {
                    if id < NUM_GLOBAL_LBLS {
                        global_offs[id] = pos;
                    } else if id >= LBL_LOCAL_BASE {
                        local_offs[id - LBL_LOCAL_BASE] = pos;
                    } else if id >= LBL_BLOCK_BASE {
                        let pc = id - LBL_BLOCK_BASE;
                        if pc < num_slots {
                            pc_offsets[pc] = Some(pos);
                        }
                    }
                }
                _ => pos += item.byte_len(),
            }
        }
        let resolve = |id: usize| -> usize {
            if id < NUM_GLOBAL_LBLS {
                global_offs[id]
            } else if id >= LBL_LOCAL_BASE {
                local_offs[id - LBL_LOCAL_BASE]
            } else if id >= LBL_BLOCK_BASE {
                let pc = id - LBL_BLOCK_BASE;
                pc_offsets.get(pc).and_then(|&o| o).unwrap_or(0)
            } else {
                0
            }
        };
        let mut bytes = Vec::with_capacity(pos);
        let mut cur = 0usize;
        for &item in items {
            match item {
                JitItem::Label(_) => {}
                JitItem::Insn(i) => {
                    let start = bytes.len();
                    x64::encode_insn(i, &mut bytes);
                    cur += bytes.len() - start;
                }
                JitItem::JmpLbl(id) => {
                    let tgt = resolve(id);
                    let next_pos = cur + 5;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JmpRel32(rel), &mut bytes);
                    cur = next_pos;
                }
                JitItem::JccLbl(cc, id) => {
                    let tgt = resolve(id);
                    let next_pos = cur + 6;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut bytes);
                    cur = next_pos;
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        let (native, callx_table) = {
            let native = x64::NativeCodeBuffer::from_bytes(&bytes)
                .map_err(SbpfCompileError::AllocationFailed)?;
            let base = native.base_addr();
            let mut tbl = vec![0u64; num_slots];
            for (pc, off) in pc_offsets.iter().enumerate() {
                if let Some(o) = off {
                    tbl[pc] = base + (*o as u64);
                }
            }
            (native, tbl)
        };
        Ok(Self {
            bytes,
            pc_offsets,
            #[cfg(all(target_arch = "x86_64", unix))]
            native,
            #[cfg(all(target_arch = "x86_64", unix))]
            callx_table,
        })
    }

    unsafe fn execute_at_start(
        &self,
        ctx: &mut SbpfJitContext,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        enable_callx_table: bool,
    ) -> Result<(), x64::HardwareTrap> {
        ctx.trampoline_ptr = trampoline as usize as u64;
        ctx.num_slots = self.pc_offsets.len() as u64;
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let _ = trampoline;
            ctx.callx_table = if enable_callx_table {
                self.callx_table.as_ptr() as u64
            } else {
                0
            };
            self.native.call(ctx as *mut SbpfJitContext as *mut u8);
            Ok(())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let base = self.bytes.as_ptr() as u64;
            let mut local_tbl = Vec::new();
            if enable_callx_table {
                local_tbl.resize(self.pc_offsets.len(), 0u64);
                for (pc, off) in self.pc_offsets.iter().enumerate() {
                    if let Some(o) = off {
                        local_tbl[pc] = base + (*o as u64);
                    }
                }
                ctx.callx_table = local_tbl.as_ptr() as u64;
            } else {
                ctx.callx_table = 0;
            }
            x64::exec_x64_bytes(&self.bytes, ctx as *mut SbpfJitContext as u64, trampoline)
        }
    }
}

/// Complete compiled `solana-sbpf` program backed by `lean-svm-jit` x86-64 machine code.
pub struct SbpfCompiledProgram {
    cfg: SbpfCompileConfig,
    ops: Vec<SbpfOp>,
    is_leader: Vec<bool>,
    /// Eager whole-program compiled unit (entry dispatches dynamically via `ctx.next_pc`!).
    eager_unit: Option<AssembledUnit>,
    /// On-demand compiled single-block cache for mid-block `callx` targets and 1-insn OOC tail steps.
    /// Key: `(start_pc, single_step)`.
    adhoc_cache: Mutex<HashMap<(usize, bool), Arc<AssembledUnit>>>,
}

impl std::fmt::Debug for SbpfCompiledProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SbpfCompiledProgram")
            .field("version", &self.cfg.version)
            .field("num_slots", &self.ops.len())
            .field(
                "machine_code_bytes",
                &self.eager_unit.as_ref().map_or(0, |u| u.bytes.len()),
            )
            .finish()
    }
}

impl SbpfCompiledProgram {
    /// Compile raw sBPF `.text` bytes into executable x86-64 machine code.
    ///
    /// When `lazy == false`, compiles all basic blocks eagerly in one O(N) pass.
    /// When `lazy == true`, decodes and partitions blocks with zero upfront codegen and
    /// compiles each executed basic block lazily on first entry.
    pub fn compile(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<Self, SbpfCompileError> {
        Self::compile_with_mode(cfg, text, entry_pc, false, lookup_syscall, lookup_internal)
    }

    /// Compile raw sBPF `.text` bytes in either eager (`lazy == false`) or on-the-fly lazy
    /// (`lazy == true`) mode.
    pub fn compile_with_mode(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lazy: bool,
        lookup_syscall: &dyn Fn(u32) -> bool,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<Self, SbpfCompileError> {
        let ops = decode_program(cfg, text, lookup_syscall, lookup_internal)?;
        let num_slots = ops.len();
        let (is_leader, blocks) = partition_blocks(&ops, entry_pc);
        let eager_unit = if lazy || num_slots == 0 {
            None
        } else {
            let mut e = Emitter::new(num_slots * 12 + 128, true, num_slots);
            emit_prologue(&mut e);
            // Dynamic entry dispatch via `ctx.next_pc` into `callx_table`!
            let miss = e.fresh_label();
            e.emit_all(&[
                X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF),
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
            ]);
            e.jcc(Cond::Ae, miss);
            e.emit_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                X64Insn::ShlImm64(Reg::Rax, 3),
                X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
                X64Insn::Load64(Reg::Rax, Reg::Rcx, 0),
                X64Insn::TestRR64(Reg::Rax, Reg::Rax),
            ]);
            e.jcc(Cond::E, miss);
            e.emit(X64Insn::JmpReg(Reg::Rax));
            e.label(miss);
            e.emit(X64Insn::StoreMemImm32(
                Reg::R15,
                CTX_EXIT_CODE_OFF,
                EXIT_CODE_CONTINUE,
            ));
            e.jmp(LBL_EPILOGUE);

            for blk in blocks {
                compile_block(cfg, &ops, blk, &mut e);
            }
            emit_epilogue_and_traps(&mut e);
            Some(AssembledUnit::assemble(num_slots, &e.items, e.next_lbl)?)
        };
        Ok(Self {
            cfg,
            ops,
            is_leader,
            eager_unit,
            adhoc_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn machine_code_length(&self) -> usize {
        if let Some(u) = &self.eager_unit {
            u.bytes.len()
        } else {
            let guard = self.adhoc_cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.values().map(|u| u.bytes.len()).sum()
        }
    }

    pub fn machine_code_bytes(&self) -> &[u8] {
        self.eager_unit.as_ref().map_or(&[], |u| u.bytes.as_slice())
    }

    pub fn mem_size(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.ops.len().saturating_mul(std::mem::size_of::<SbpfOp>()))
            .saturating_add(self.is_leader.len())
            .saturating_add(self.machine_code_length())
    }

    pub fn num_slots(&self) -> usize {
        self.ops.len()
    }

    fn compile_adhoc_unit(
        &self,
        start_pc: usize,
        single_step: bool,
    ) -> Result<AssembledUnit, SbpfCompileError> {
        let n = self.ops.len();
        let blk = if single_step {
            let op = self.ops[start_pc];
            Block {
                start_pc,
                end_pc: (start_pc + op.slots()).min(n),
                insn_count: 1,
            }
        } else {
            let mut cur = start_pc;
            let mut count = 0usize;
            while cur < n {
                let op = self.ops[cur];
                count += 1;
                cur += op.slots();
                if op.is_terminator() || (cur < n && self.is_leader[cur]) {
                    break;
                }
            }
            Block {
                start_pc,
                end_pc: cur,
                insn_count: count,
            }
        };
        let mut e = Emitter::new(blk.insn_count * 16 + 64, false, n);
        emit_prologue(&mut e);
        compile_block(self.cfg, &self.ops, blk, &mut e);
        emit_epilogue_and_traps(&mut e);
        AssembledUnit::assemble(n, &e.items, e.next_lbl)
    }

    /// Execute starting from `start_pc` with full exactness on CU budget, traps, and `final_pc`.
    ///
    /// # Safety
    /// `ctx` must hold valid host region pointers, `user_data`, and `trampoline`.
    pub unsafe fn run(
        &self,
        ctx: &mut SbpfJitContext,
        start_pc: usize,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<SbpfExitCode, x64::HardwareTrap> {
        // Point `frames_ptr` at inline `ctx.frames` (or allocate larger backing if max_call_depth > 64).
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

        let num_slots = self.ops.len();
        let mut cur_pc = start_pc;
        let mut single_step_mode = false;

        loop {
            // Check OOC BEFORE ExecutionOverrun & decode (matches `interpreter.rs` lines 202-208!).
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
                    .and_then(|u| u.pc_offsets.get(cur_pc).copied().flatten())
                    .is_some();

            if can_use_eager {
                let unit = self.eager_unit.as_ref().unwrap();
                unit.execute_at_start(ctx, trampoline, true)?;
            } else {
                let key = (cur_pc, single_step_mode);
                let unit = {
                    let mut guard = self
                        .adhoc_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(u) = guard.get(&key) {
                        Arc::clone(u)
                    } else {
                        // Hard DoS cap on lazy adhoc block cache: prevent unbounded `mmap` growth
                        // against adversarial 100K-block programs while preserving 100% determinism.
                        const MAX_ADHOC_CACHE_ENTRIES: usize = 1024;
                        if guard.len() >= MAX_ADHOC_CACHE_ENTRIES {
                            guard.clear();
                        }
                        let compiled = Arc::new(
                            self.compile_adhoc_unit(cur_pc, single_step_mode)
                                .expect("adhoc block compilation"),
                        );
                        guard.insert(key, Arc::clone(&compiled));
                        compiled
                    }
                };
                unit.execute_at_start(ctx, trampoline, false)?;
            }

            let code = SbpfExitCode::from_u32(ctx.exit_code);
            match code {
                SbpfExitCode::Continue => {
                    cur_pc = ctx.next_pc as usize;
                    // Stay in `single_step_mode` only if budget is still tiny; if a syscall
                    // or handler changed budget or we branched, we can re-try eager mode!
                    if single_step_mode && ctx.cu_remaining > 1 {
                        // Staying in single_step_mode when budget is small is cheap & exact.
                    }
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
