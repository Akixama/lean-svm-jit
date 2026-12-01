//! Full `solana-sbpf` v0..=v4 compatibility x86-64 JIT backend built directly on
//! `lean-svm-jit`'s verified x86-64 instruction encodings (`x64::Insn`), register allocation
//! (`r0..r10` → `r8, rdi, rsi, r9, r10, r11, rbx, r12, r13, r14, rbp`, `r15` = `ctx`),
//! pooled strict-W^X `NativeCodeBuffer` (on `x86_64`), and verified x86-64 executor (on non-`x86_64`).
//!
//! Architecture (zero external dependencies):
//! - **Single-buffer streaming raw-pointer emitter (`FastEmitter`)** with fused `decode + emit`:
//!   - Shared L1i-hot helpers emitted once at offset 0 so every helper call (`LBL_MEM_*`,
//!     `LBL_EXACT_OOC_RIP`, `LBL_TRAP_DIV_*_RIP`, `LBL_SYSCALL_HELPER`, `LBL_PUSH_FRAME_HELPER`,
//!     `LBL_EXIT_HELPER`, `LBL_CALL_REG_HELPER`) resolves backward in place with **zero fixups**.
//!   - **Zero cold memory stubs & zero post-call `jz` branches**: TLB misses jump directly from
//!     `LBL_MEM_*` to shared `LBL_MEM_MISS_HELPER` (`CB_KIND_RESOLVE_ADDR`), which resolves
//!     `host_ptr` and `ret`s straight back to the caller's load/store; rare COW / `AccessViolation`
//!     faults resolve exact `(fault_pc, tail)` from `ret_addr - code_base`.
//!   - **Zero cold OOC & div-trap stubs**: `sub [r15+CU], k; jns +5; call LBL_EXACT_OOC_RIP` and
//!     `test rcx, rcx; jnz +5; call LBL_TRAP_DIV_ZERO_RIP` resolve exact `(start_pc, fault_pc, k)`
//!     from `ret_addr` with zero per-block/per-div cold stubs.
//!   - **Static `[r10 + off]` stack fast path** for fixed-frame sBPF (`V0..=V2`): 3 instructions
//!     (17 bytes, zero call, zero branch, zero TLB lookup) proven safe by `stack_r10_static_bounds_safe`.
//!   - **Thread-local scratch reuse** eliminates repeated `mmap`/page-fault/`munmap` churn during
//!     eager compilation, while **monotonic page-sealing lazy CFG batching (`MonotonicLazyArena`)**
//!     compiles preamble + entry or subsequent bounded batches (up to 128 blocks / 1,536 insns)
//!     with **strictly 1 monotonic `mprotect(RW -> RX)` per batch**, zero `RX -> RW` backpatching,
//!     and pooled `pc_offsets` + slabs.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::jit::{
    CTX_CALLX_TBL_OFF, CTX_CALL_DEPTH_OFF, CTX_CU_OFF, CTX_EXIT_CODE_OFF, CTX_NEXT_PC_OFF,
    CTX_NUM_SLOTS_OFF, CTX_REGS_OFF, CTX_SYSCALL_OFF, CTX_TRAMPOLINE_OFF, EXIT_CODE_CONTINUE,
    JitCallFrame, JitRegion, map_reg,
};
use crate::sbpf::{JmpCond, MemWidth, Version};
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
pub const CTX_STACK_BIAS_OFF: i32 = 7616;
pub const CTX_HOST_RSP_OFF: i32 = 7624;
pub const CTX_COMPILE_CB_OFF: i32 = 7632;
pub const CTX_COMPILE_DATA_OFF: i32 = 7640;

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
pub const CB_KIND_RESOLVE_ADDR: i32 = 2;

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
    ResolveMemFault = 12,
    ExactStepOocRip = 13,
    TrapDivZeroRip = 14,
    TrapDivOverflowRip = 15,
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
            12 => Self::ResolveMemFault,
            13 => Self::ExactStepOocRip,
            14 => Self::TrapDivZeroRip,
            15 => Self::TrapDivOverflowRip,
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
    pub cb_kind: u32,                 // offset 3368 (0 = syscall, 1 = slow_mem, 2 = resolve_addr)
    pub slow_mem_tail: u32,           // offset 3372 (remaining instructions in block after this mem op)
    pub frames_ptr: u64,              // offset 3376 (pointer to active JitCallFrame array)
    pub tlb: [TlbEntry; TLB_SIZE],        // offset 3384..5432
    pub small_tlb: [TlbEntry; TLB_SIZE],  // offset 5432..7480
    pub slow_mem_calls: u64,              // offset 7480
    pub fixed_regions: [TlbEntry; 4],     // offset 7488..7616
    /// Precomputed `stack_host_ptr.wrapping_sub(MM_STACK_START)` when fixed-frame stack is
    /// verified writable and covers full `config.stack_size()`; `0` forces safe fallback.
    pub stack_bias: u64,                  // offset 7616
    /// Saved host `rsp` from JIT prologue so `LBL_EPILOGUE` unwinds arbitrary native `CALL` depth in 1 insn.
    pub host_rsp: u64,                    // offset 7624
    /// Optional in-JIT lazy compilation callback `extern "C" fn(ctx_ptr: u64, target_pc: u64) -> u64`.
    pub compile_cb: u64,                  // offset 7632
    /// Opaque stack-local pointer for `compile_cb`.
    pub compile_data: u64,                // offset 7640
}

impl SbpfJitContext {
    /// Fast invocation constructor: initializes active header/register fields and zeroes
    /// `tlb`, `small_tlb`, and `fixed_regions` **once** while leaving unused `regions` and
    /// write-before-read `frames[call_depth..64]` unzeroed (saving ~3.2 KiB of redundant
    /// `memset` per transaction compared to `Default::default()` + `sync_tlb`).
    #[inline]
    pub fn new_for_invoke(cu_remaining: i64, call_depth: u32, regs: &[u64; 11]) -> Self {
        let mut uninit = std::mem::MaybeUninit::<Self>::uninit();
        let ptr = uninit.as_mut_ptr();
        unsafe {
            std::ptr::addr_of_mut!((*ptr).cu_remaining).write(cu_remaining);
            std::ptr::addr_of_mut!((*ptr).exit_code).write(0);
            std::ptr::addr_of_mut!((*ptr).call_depth).write(call_depth);
            std::ptr::addr_of_mut!((*ptr).next_pc).write(0);
            std::ptr::addr_of_mut!((*ptr).syscall_or_op).write(0);
            std::ptr::addr_of_mut!((*ptr).trampoline_ptr).write(0);
            std::ptr::addr_of_mut!((*ptr).callx_table).write(0);
            std::ptr::addr_of_mut!((*ptr).num_slots).write(0);
            std::ptr::addr_of_mut!((*ptr).regs).write(*regs);
            // If starting at nonzero call_depth, zero active frame slots; all higher slots are
            // written in full by `LBL_PUSH_FRAME_HELPER` before any `exit` can read them.
            if call_depth > 0 {
                let n = (call_depth as usize).min(64);
                let fp = std::ptr::addr_of_mut!((*ptr).frames) as *mut JitCallFrame;
                std::ptr::write_bytes(fp, 0, n);
            }
            std::ptr::addr_of_mut!((*ptr).user_data).write(std::ptr::null_mut());
            std::ptr::addr_of_mut!((*ptr).slow_mem_addr).write(0);
            std::ptr::addr_of_mut!((*ptr).slow_mem_val).write(0);
            std::ptr::addr_of_mut!((*ptr).cb_kind).write(0);
            std::ptr::addr_of_mut!((*ptr).slow_mem_tail).write(0);
            std::ptr::addr_of_mut!((*ptr).frames_ptr).write(0);
            std::ptr::write_bytes(std::ptr::addr_of_mut!((*ptr).tlb), 0, 1);
            std::ptr::write_bytes(std::ptr::addr_of_mut!((*ptr).small_tlb), 0, 1);
            std::ptr::addr_of_mut!((*ptr).slow_mem_calls).write(0);
            std::ptr::write_bytes(std::ptr::addr_of_mut!((*ptr).fixed_regions), 0, 1);
            std::ptr::addr_of_mut!((*ptr).stack_bias).write(0);
            std::ptr::addr_of_mut!((*ptr).host_rsp).write(0);
            std::ptr::addr_of_mut!((*ptr).compile_cb).write(0);
            std::ptr::addr_of_mut!((*ptr).compile_data).write(0);
            uninit.assume_init()
        }
    }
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
            stack_bias: 0,
            host_rsp: 0,
            compile_cb: 0,
            compile_data: 0,
        }
    }
}

/// Static compilation parameters matching `solana-sbpf` `Config` + `SBPFVersion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SbpfCompileConfig {
    pub version: Version,
    pub text_vaddr: u64,
    pub max_call_depth: usize,
    pub stack_frame_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SbpfCompileError {
    UnsupportedInstruction,
    AllocationFailed(&'static str),
}

#[derive(Debug, Clone, Copy)]
enum MemFaultOp {
    Ldx { w: MemWidth, dst: u8 },
    Stx { w: MemWidth, src: u8 },
    StImm { w: MemWidth, imm: i32 },
    Other,
}

/// Stack-frame slot holding active sBPF `r10` (`vm_r10 + stack_bias` when `use_host_r10` is
/// active, or canonical `vm_r10` otherwise), positioned at `[rbp - 48]` inside the 64-byte
/// JIT entry frame so host `rbp` remains an unbroken System V AMD64 frame pointer for the
/// entire duration of JIT execution (enabling `perf --call-graph fp` / `samply` / `gdb` unwinding).
const HOST_R10_RBP_OFF: i32 = -48;

const ALL_GUEST_REGS_R0_R9: [(usize, Reg); 10] = [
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
];

// Global label IDs (< NUM_GLOBAL_LBLS)
const LBL_CODE_BASE: u32 = 0;
const LBL_EPILOGUE: u32 = 1;
const LBL_EPILOGUE_NOSTORE: u32 = 2;
const LBL_EXACT_OOC_RIP: u32 = 3;
const LBL_TRAP_DIV_ZERO_RIP: u32 = 4;
const LBL_TRAP_DIV_OVERFLOW_RIP: u32 = 5;
const LBL_TRAP_DEPTH: u32 = 6;
const LBL_TRAP_CALL_OUTSIDE: u32 = 7;
const LBL_TRAP_UNSUPPORTED: u32 = 8;
const LBL_TRAP_INVALID: u32 = 9;
const LBL_MEM_MISS_HELPER: u32 = 10;
const LBL_MEM_R_1: u32 = 11;
const LBL_MEM_R_2: u32 = 12;
const LBL_MEM_R_4: u32 = 13;
const LBL_MEM_R_8: u32 = 14;
const LBL_MEM_W_1: u32 = 15;
const LBL_MEM_W_2: u32 = 16;
const LBL_MEM_W_4: u32 = 17;
const LBL_MEM_W_8: u32 = 18;
const LBL_SYSCALL_HELPER: u32 = 19;
const LBL_PUSH_FRAME_HELPER: u32 = 20;
const LBL_EXIT_HELPER: u32 = 21;
const LBL_CALL_REG_HELPER: u32 = 22;
const LBL_DISPATCH_PC: u32 = 23;
const LBL_DEOPT_RETURN: u32 = 24;
const LBL_LOOP_RESOLVE_REGION: u32 = 25;
const NUM_GLOBAL_LBLS: usize = 26;

const LBL_BLOCK_BASE: u32 = 32;
const LBL_LOCAL_BASE: u32 = 0x4000_0000;

const OFF_UNSET: u32 = u32::MAX;
const MAX_BUF_BYTES: usize = 0x7FFF_0000;
const MAX_SCRATCH_CAP: usize = 16 * 1024 * 1024;
#[cfg(all(target_arch = "x86_64", unix))]
const PENDING_TAG: u32 = 0x8000_0000;
#[cfg(all(target_arch = "x86_64", unix))]
const PENDING_MASK: u32 = 0x7FFF_FFFF;

const SYM_CACHE_TAG_EMPTY: u8 = 0;
const SYM_CACHE_TAG_SYSCALL: u8 = 1;
const SYM_CACHE_TAG_INTERNAL: u8 = 2;
const SYM_CACHE_TAG_UNRESOLVED: u8 = 3;

#[derive(Clone, Copy)]
struct SymCacheEntry {
    hash: u32,
    tag: u8,
    val: u64,
}

impl SymCacheEntry {
    const EMPTY: Self = Self {
        hash: 0,
        tag: SYM_CACHE_TAG_EMPTY,
        val: 0,
    };
}

#[inline(always)]
fn resolve_call_cached(
    cache: &mut [SymCacheEntry; 256],
    hash: u32,
    resolve_syscall: &dyn Fn(u32) -> Option<u64>,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> (u8, u64) {
    let idx = ((hash ^ (hash >> 16)) as usize) & 255;
    let ent = unsafe { *cache.get_unchecked(idx) };
    if ent.hash == hash && ent.tag != SYM_CACHE_TAG_EMPTY {
        return (ent.tag, ent.val);
    }
    let (tag, val) = if let Some(target) = resolve_syscall(hash) {
        (SYM_CACHE_TAG_SYSCALL, target)
    } else if let Some(pc) = lookup_internal(hash) {
        (SYM_CACHE_TAG_INTERNAL, pc as u64)
    } else {
        (SYM_CACHE_TAG_UNRESOLVED, 0)
    };
    unsafe {
        *cache.get_unchecked_mut(idx) = SymCacheEntry { hash, tag, val };
    }
    (tag, val)
}

/// 256-byte lookup table: 1 iff opcode can affect basic-block boundaries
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

const STACK_OFF_UNKNOWN: i32 = i32::MIN;

/// 256-byte LUT for per-block `r10`-alias tracking (`stack_reg_off`):
/// 0 = modifies `dst` (invalidate `stack_reg_off[dst]` immediately),
/// 1 = does not modify `dst` (`stx`, `stimm`, `cls 5/6`),
/// 2 = managed in its match arm (`0xbf`, `0x07`, `0x17`, `ldx`).
const fn build_stack_alias_lut(move_mem: bool) -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let cls = i & 7;
        if cls == 5 || cls == 6 {
            t[i] = 1;
        }
        i += 1;
    }
    t[0xbf] = 2;
    t[0x07] = 2;
    t[0x17] = 2;
    let ldx_v0: [usize; 4] = [0x71, 0x69, 0x61, 0x79];
    let st_v0: [usize; 8] = [0x73, 0x6b, 0x63, 0x7b, 0x72, 0x6a, 0x62, 0x7a];
    let ldx_v2: [usize; 4] = [0x2c, 0x3c, 0x8c, 0x9c];
    let st_v2: [usize; 8] = [0x2f, 0x3f, 0x8f, 0x9f, 0x27, 0x37, 0x87, 0x97];
    let ldx = if move_mem { ldx_v2 } else { ldx_v0 };
    let st = if move_mem { st_v2 } else { st_v0 };
    let mut j = 0usize;
    while j < ldx.len() {
        t[ldx[j]] = 2;
        j += 1;
    }
    let mut k = 0usize;
    while k < st.len() {
        t[st[k]] = 1;
        k += 1;
    }
    t
}

const STACK_ALIAS_V0_LUT: [u8; 256] = build_stack_alias_lut(false);
const STACK_ALIAS_V2_LUT: [u8; 256] = build_stack_alias_lut(true);

/// 256-byte LUT for per-block same-address RMW CSE (`last_mem_rax`):
/// 0 = clobbers `Rax` or `Rdx` (clear `last_mem_rax`),
/// 1 = pure ALU preserving `Rax` & `Rdx` (keep iff `dst != cached_base` and `!(host_r10 && src == 10)`),
/// 2 = memory op (managed directly inside `emit_ldx`/`emit_stx`/`emit_stimm`).
const fn build_mem_rax_preserve_lut(move_mem: bool) -> [u8; 256] {
    let mut t = [0u8; 256];
    let pure_alu: [usize; 38] = [
        0x18, 0xbf, 0x0f, 0x1f, 0x4f, 0x5f, 0x6f, 0x7f, 0xaf, 0xcf,
        0xb7, 0x07, 0x17, 0x47, 0x57, 0x67, 0x77, 0xa7, 0xc7,
        0xb4, 0x04, 0x14, 0x44, 0x54, 0x64, 0x74, 0xa4, 0xc4,
        0xbc, 0x0c, 0x1c, 0x4c, 0x5c, 0x6c, 0x7c, 0xac, 0xcc,
        0x84,
    ];
    let mut i = 0usize;
    while i < pure_alu.len() {
        t[pure_alu[i]] = 1;
        i += 1;
    }
    if !move_mem {
        t[0x87] = 1; // neg64 in V0..V1 (ST_IMM B4 in V2)
    }
    let mem_v0: [usize; 12] = [0x71, 0x69, 0x61, 0x79, 0x73, 0x6b, 0x63, 0x7b, 0x72, 0x6a, 0x62, 0x7a];
    let mem_v2: [usize; 12] = [0x2c, 0x3c, 0x8c, 0x9c, 0x2f, 0x3f, 0x8f, 0x9f, 0x27, 0x37, 0x87, 0x97];
    let mem = if move_mem { mem_v2 } else { mem_v0 };
    let mut j = 0usize;
    while j < mem.len() {
        t[mem[j]] = 2;
        j += 1;
    }
    t
}

const MEM_RAX_PRESERVE_V0_LUT: [u8; 256] = build_mem_rax_preserve_lut(false);
const MEM_RAX_PRESERVE_V2_LUT: [u8; 256] = build_mem_rax_preserve_lut(true);

/// 256-byte LUT for per-block `rcx_is_host_r10` caching:
/// 0 = clobbers `Rcx` or terminates block (clear `rcx_is_host_r10`),
/// 1 = pure ALU/endian/LDDW preserving `Rcx` (keep unless `src == 10` on a reg-src op != `0xbf`),
/// 2 = memory op (managed directly inside `emit_ldx`/`emit_stx`/`emit_stimm`).
const fn build_rcx_preserve_lut(move_mem: bool) -> [u8; 256] {
    let mut t = [0u8; 256];
    let pure_rcx: [usize; 34] = [
        0x18, 0xbf, 0x0f, 0x1f, 0x4f, 0x5f, 0xaf,
        0xb7, 0x07, 0x17, 0x47, 0x57, 0x67, 0x77, 0xa7, 0xc7, 0xf7,
        0xb4, 0x04, 0x14, 0x24, 0x44, 0x54, 0x64, 0x74, 0x84, 0xa4, 0xc4,
        0xbc, 0x0c, 0x1c, 0x4c, 0x5c, 0xac,
    ];
    let mut i = 0usize;
    while i < pure_rcx.len() {
        t[pure_rcx[i]] = 1;
        i += 1;
    }
    t[0xd4] = 1;
    t[0xdc] = 1;
    if !move_mem {
        t[0x27] = 1; // mul64 imm
        t[0x2f] = 1; // mul64 reg
        t[0x2c] = 1; // mul32 reg
        t[0x87] = 1; // neg64
    }
    let mem_v0: [usize; 12] = [0x71, 0x69, 0x61, 0x79, 0x73, 0x6b, 0x63, 0x7b, 0x72, 0x6a, 0x62, 0x7a];
    let mem_v2: [usize; 12] = [0x2c, 0x3c, 0x8c, 0x9c, 0x2f, 0x3f, 0x8f, 0x9f, 0x27, 0x37, 0x87, 0x97];
    let mem = if move_mem { mem_v2 } else { mem_v0 };
    let mut j = 0usize;
    while j < mem.len() {
        t[mem[j]] = 2;
        j += 1;
    }
    t
}

const RCX_PRESERVE_V0_LUT: [u8; 256] = build_rcx_preserve_lut(false);
const RCX_PRESERVE_V2_LUT: [u8; 256] = build_rcx_preserve_lut(true);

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

#[inline(always)]
const fn rex(w: u8, r: u8, x: u8, b: u8) -> u8 {
    0x40 | (w << 3) | (r << 2) | (x << 1) | b
}

#[inline(always)]
const fn modrm(m: u8, reg: u8, rm: u8) -> u8 {
    (m << 6) | ((reg & 7) << 3) | (rm & 7)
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

/// Thread-local reusable scratch buffers for eager compilation (eliminates repeated 5+ MiB
/// glibc `mmap` / page-fault / `munmap` overhead across `jit_compile()` calls).
struct EagerScratch {
    hot: Vec<u8>,
    fixups: Vec<(u32, u32)>,
}

thread_local! {
    static EAGER_SCRATCH: RefCell<EagerScratch> = const {
        RefCell::new(EagerScratch {
            hot: Vec::new(),
            fixups: Vec::new(),
        })
    };
}

#[cfg(all(target_arch = "x86_64", unix))]
static LAZY_ARENA_POOL: Mutex<Vec<LazySbpfArena>> = Mutex::new(Vec::new());

#[cfg(all(target_arch = "x86_64", unix))]
fn acquire_pooled_lazy_arena(num_slots: usize) -> Result<LazySbpfArena, SbpfCompileError> {
    if let Ok(mut pool) = LAZY_ARENA_POOL.lock() {
        let mut best_ge: Option<(usize, usize)> = None;
        let mut best_lt: Option<(usize, usize)> = None;
        for (i, a) in pool.iter().enumerate() {
            let len = a.pc_offsets.len();
            if len >= num_slots {
                if match best_ge { None => true, Some((_, blen)) => len < blen } {
                    best_ge = Some((i, len));
                }
            } else if match best_lt { None => true, Some((_, blen)) => len > blen } {
                best_lt = Some((i, len));
            }
        }
        if let Some((idx, _)) = best_ge {
            let mut a = pool.swap_remove(idx);
            a.num_slots = num_slots;
            a.batch_count = 0;
            return Ok(a);
        }
        if let Some((idx, _)) = best_lt {
            let mut a = pool.swap_remove(idx);
            a.pc_offsets.resize(num_slots, 0);
            a.num_slots = num_slots;
            a.batch_count = 0;
            return Ok(a);
        }
    }
    let arena = x64::DualMappedLazyArena::new_pooled(LazySbpfArena::ARENA_CAP_BYTES)
        .map_err(SbpfCompileError::AllocationFailed)?;
    Ok(LazySbpfArena {
        arena,
        trampoline_addr: 0,
        helper_addrs: [0u64; NUM_GLOBAL_LBLS],
        preamble_cfg: None,
        preamble_len: 0,
        num_slots,
        pc_offsets: vec![0u32; num_slots],
        dirty_pcs: Vec::with_capacity(512),
        block_entries: Vec::with_capacity(512),
        pending_nodes: Vec::with_capacity(1024),
        sym_cache: [SymCacheEntry::EMPTY; 256],
        batch_count: 0,
    })
}

#[cfg(all(target_arch = "x86_64", unix))]
fn release_pooled_lazy_arena(mut a: LazySbpfArena) {
    const MAX_POOL_ENTRIES: usize = 8;
    const MAX_POOLED_SLOTS: usize = 4 * 1024 * 1024;
    for &pc in &a.dirty_pcs {
        a.pc_offsets[pc] = 0;
    }
    a.dirty_pcs.clear();
    a.block_entries.clear();
    a.pending_nodes.clear();
    a.sym_cache.fill(SymCacheEntry::EMPTY);
    a.batch_count = 0;
    if a.pc_offsets.capacity() > MAX_POOLED_SLOTS {
        return;
    }
    match a.arena.reset_keeping_prefix(a.preamble_len) {
        Ok(true) => {}
        Ok(false) => {
            a.preamble_cfg = None;
            a.preamble_len = 0;
        }
        Err(_) => return,
    }
    if let Ok(mut pool) = LAZY_ARENA_POOL.lock() {
        if pool.len() < MAX_POOL_ENTRIES {
            pool.push(a);
        }
    }
}

/// Thread-local reusable scratch state for zero-allocation, zero-move lazy trace compilation.
#[cfg(all(target_arch = "x86_64", unix))]
struct LazyScratch {
    queue: std::collections::VecDeque<(usize, u8, bool)>,
    seen_gen: Vec<u32>,
    cur_gen: u32,
    leaders: Vec<usize>,
    block_hot_offs: Vec<u32>,
    incoming_patches: Vec<(usize, usize)>,
    emitter: FastEmitter,
}

#[cfg(all(target_arch = "x86_64", unix))]
impl LazyScratch {
    fn new() -> Self {
        Self {
            queue: std::collections::VecDeque::with_capacity(64),
            seen_gen: Vec::new(),
            cur_gen: 0,
            leaders: Vec::with_capacity(128),
            block_hot_offs: Vec::with_capacity(128),
            incoming_patches: Vec::with_capacity(64),
            emitter: FastEmitter::new_lazy_reusable(),
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
thread_local! {
    static LAZY_SCRATCH: RefCell<LazyScratch> = RefCell::new(LazyScratch::new());
}

/// Single-buffer raw-pointer streaming x86-64 emitter.
///
/// In Eager mode, `cold` is completely unused (0 bytes, 0 allocations) and all shared helpers are
/// emitted at offset 0 so helper calls resolve backward in place with 0 fixups.
/// In Lazy trace mode, `cold` holds only 10-byte `LBL_DISPATCH_PC` side-exit stubs for uncompiled
/// branches/calls (directly backpatched via dual-mapped RW alias in 2 ns once compiled).
struct FastEmitter {
    hot: Vec<u8>,
    cold: Vec<u8>,
    fixups_hot: Vec<(u32, u32)>,
    fixups_hot_to_cold: Vec<(u32, u32)>,
    fixups_cold: Vec<(u32, u32)>,
    global_offs: [u32; NUM_GLOBAL_LBLS],
    pc_offsets: Vec<u32>,
    /// `(hot_off, start_pc, insn_count)` sorted strictly ascending by `hot_off`.
    block_entries: Vec<(u32, u32, u32)>,
    local_offs: Vec<u32>,
    lazy_batch_mode: bool,
    lazy_dual_patch: bool,
    /// `(hot_patch_off, tgt_leader_idx)` for forward intra-batch edges (0 `binary_search` in Pass 3!).
    lazy_batch_internal_edges: Vec<(u32, usize)>,
    lazy_batch_pending_edges: Vec<(u32, usize)>,
    lazy_existing_pc_offsets: *const u32,
    lazy_batch_rx_base: u64,
    lazy_arena_rx_base: u64,
    lazy_helper_addrs: [u64; NUM_GLOBAL_LBLS],
    lazy_seen_gen: *const u32,
    lazy_gen_tag: u32,
    lazy_block_hot_offs: *const u32,
    lazy_cur_leader_idx: usize,
    eager: bool,
    use_stack_fast: bool,
    /// Per-block constant offset from `r10` for each guest register (`STACK_OFF_UNKNOWN` if unknown;
    /// `stack_reg_off[10] == 0`). Enables zero-translation `[rbp + off]` loads/stores for BOTH
    /// `[r10 + off]` AND derived stack pointers (`mov rX, r10; add rX, imm; ldx/stx [rX + off]`).
    stack_reg_off: [i32; 11],
    /// Per-block 1-entry cache of the translated host address currently in `Rax`:
    /// `(base_reg, off, width_bytes, proved_writable)`. When `!proved_writable`, `Rdx` holds
    /// `TlbEntry.write_len` (`> 0` iff writable), eliminating redundant `LBL_MEM_W_*` calls on RMW!
    last_mem_rax: Option<(u8, i16, u8, bool)>,
    /// True inside a loop-versioned fast body where `Rdx` holds the preheader-proven region
    /// `host_bias = region.host_ptr - region.vaddr` (skips all `LBL_MEM_*` calls & bounds checks!).
    loop_fast_bias_in_rdx: bool,
    /// Per-block cache tracking whether `Rcx` currently holds active `host_r10` from `[rbp - 48]`
    /// so consecutive stack accesses emit 0 reload instructions while keeping `rbp` as host FP!
    rcx_is_host_r10: bool,
    num_slots: usize,
}

impl FastEmitter {
    fn new_eager(
        num_slots: usize,
        mut hot: Vec<u8>,
        mut fixups: Vec<(u32, u32)>,
        use_stack_fast: bool,
    ) -> Self {
        let mut global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        global_offs[LBL_CODE_BASE as usize] = 0;
        hot.clear();
        let target_hot = (num_slots.min(262_144)) * 16 + 4096;
        if hot.capacity() < target_hot {
            hot.reserve(target_hot - hot.capacity());
        }
        fixups.clear();
        let target_fix = (num_slots / 6).min(65_536) + 64;
        if fixups.capacity() < target_fix {
            fixups.reserve(target_fix - fixups.capacity());
        }
        Self {
            hot,
            cold: Vec::new(),
            fixups_hot: fixups,
            fixups_hot_to_cold: Vec::new(),
            fixups_cold: Vec::new(),
            global_offs,
            pc_offsets: vec![0u32; num_slots],
            block_entries: Vec::with_capacity((num_slots / 5).min(65_536) + 16),
            local_offs: Vec::with_capacity(32),
            lazy_batch_mode: false,
            lazy_dual_patch: false,
            lazy_batch_internal_edges: Vec::new(),
            lazy_batch_pending_edges: Vec::new(),
            lazy_existing_pc_offsets: std::ptr::null(),
            lazy_batch_rx_base: 0,
            lazy_arena_rx_base: 0,
            lazy_helper_addrs: [0u64; NUM_GLOBAL_LBLS],
            lazy_seen_gen: std::ptr::null(),
            lazy_gen_tag: 0,
            lazy_block_hot_offs: std::ptr::null(),
            lazy_cur_leader_idx: 0,
            eager: true,
            use_stack_fast,
            stack_reg_off: [STACK_OFF_UNKNOWN; 11],
            last_mem_rax: None,
            loop_fast_bias_in_rdx: false,
            rcx_is_host_r10: false,
            num_slots,
        }
    }

    fn new_compact(num_slots: usize, eager_dispatch: bool, use_stack_fast: bool) -> Self {
        let mut global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        global_offs[LBL_CODE_BASE as usize] = 0;
        Self {
            hot: Vec::with_capacity(4096),
            cold: Vec::new(),
            fixups_hot: Vec::with_capacity(64),
            fixups_hot_to_cold: Vec::new(),
            fixups_cold: Vec::new(),
            global_offs,
            pc_offsets: Vec::new(),
            block_entries: Vec::with_capacity(4),
            local_offs: Vec::with_capacity(32),
            lazy_batch_mode: false,
            lazy_dual_patch: false,
            lazy_batch_internal_edges: Vec::new(),
            lazy_batch_pending_edges: Vec::new(),
            lazy_existing_pc_offsets: std::ptr::null(),
            lazy_batch_rx_base: 0,
            lazy_arena_rx_base: 0,
            lazy_helper_addrs: [0u64; NUM_GLOBAL_LBLS],
            lazy_seen_gen: std::ptr::null(),
            lazy_gen_tag: 0,
            lazy_block_hot_offs: std::ptr::null(),
            lazy_cur_leader_idx: 0,
            eager: eager_dispatch,
            use_stack_fast,
            stack_reg_off: [STACK_OFF_UNKNOWN; 11],
            last_mem_rax: None,
            loop_fast_bias_in_rdx: false,
            rcx_is_host_r10: false,
            num_slots,
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn new_lazy_reusable() -> Self {
        let mut global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        global_offs[LBL_CODE_BASE as usize] = 0;
        Self {
            hot: Vec::with_capacity(32 * 1024),
            cold: Vec::with_capacity(2048),
            fixups_hot: Vec::with_capacity(64),
            fixups_hot_to_cold: Vec::with_capacity(128),
            fixups_cold: Vec::with_capacity(128),
            global_offs,
            pc_offsets: Vec::new(),
            block_entries: Vec::with_capacity(128),
            local_offs: Vec::with_capacity(32),
            lazy_batch_mode: true,
            lazy_dual_patch: true,
            lazy_batch_internal_edges: Vec::with_capacity(128),
            lazy_batch_pending_edges: Vec::with_capacity(128),
            lazy_existing_pc_offsets: std::ptr::null(),
            lazy_batch_rx_base: 0,
            lazy_arena_rx_base: 0,
            lazy_helper_addrs: [0u64; NUM_GLOBAL_LBLS],
            lazy_seen_gen: std::ptr::null(),
            lazy_gen_tag: 0,
            lazy_block_hot_offs: std::ptr::null(),
            lazy_cur_leader_idx: 0,
            eager: false,
            use_stack_fast: true,
            stack_reg_off: [STACK_OFF_UNKNOWN; 11],
            last_mem_rax: None,
            loop_fast_bias_in_rdx: false,
            rcx_is_host_r10: false,
            num_slots: 0,
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn reset_lazy_batch(
        &mut self,
        num_slots: usize,
        existing_pc_offsets: *const u32,
        est_insns: usize,
        include_preamble: bool,
        dual_patch: bool,
        batch_rx_base: u64,
        arena_rx_base: u64,
        helper_addrs: &[u64; NUM_GLOBAL_LBLS],
        seen_gen_ptr: *const u32,
        gen_tag: u32,
        block_hot_offs_ptr: *const u32,
    ) {
        self.hot.clear();
        let target_hot = (est_insns * 16 + if include_preamble { 4096 } else { 256 }).min(131_072);
        self.hot.reserve(target_hot);
        self.cold.clear();
        self.fixups_hot.clear();
        self.fixups_hot_to_cold.clear();
        self.fixups_cold.clear();
        self.global_offs = [OFF_UNSET; NUM_GLOBAL_LBLS];
        self.global_offs[LBL_CODE_BASE as usize] = 0;
        self.block_entries.clear();
        self.local_offs.clear();
        self.lazy_batch_internal_edges.clear();
        self.lazy_batch_pending_edges.clear();
        self.lazy_batch_mode = true;
        self.lazy_dual_patch = dual_patch;
        self.lazy_existing_pc_offsets = existing_pc_offsets;
        self.lazy_batch_rx_base = if include_preamble { 0 } else { batch_rx_base };
        self.lazy_arena_rx_base = arena_rx_base;
        self.lazy_helper_addrs = *helper_addrs;
        self.lazy_seen_gen = seen_gen_ptr;
        self.lazy_gen_tag = gen_tag;
        self.lazy_block_hot_offs = block_hot_offs_ptr;
        self.lazy_cur_leader_idx = 0;
        self.eager = false;
        self.use_stack_fast = true;
        self.stack_reg_off = [STACK_OFF_UNKNOWN; 11];
        self.last_mem_rax = None;
        self.loop_fast_bias_in_rdx = false;
        self.rcx_is_host_r10 = false;
        self.num_slots = num_slots;
    }

    /// Ensure at least `extra` bytes of spare capacity in `self.hot` (1 branch per sBPF insn).
    #[inline(always)]
    fn reserve_hot(&mut self, extra: usize) {
        if self.hot.capacity() - self.hot.len() < extra {
            self.hot.reserve(extra.max(self.hot.len()));
        }
    }

    // ---- Unchecked raw-pointer verified byte writers (caller ensures `reserve_hot`) ----

    #[inline(always)]
    unsafe fn put1(&mut self, b0: u8) {
        let l = self.hot.len();
        *self.hot.as_mut_ptr().add(l) = b0;
        self.hot.set_len(l + 1);
    }

    #[inline(always)]
    unsafe fn put2(&mut self, b0: u8, b1: u8) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        self.hot.set_len(l + 2);
    }

    #[inline(always)]
    unsafe fn put3(&mut self, b0: u8, b1: u8, b2: u8) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        *p.add(2) = b2;
        self.hot.set_len(l + 3);
    }

    #[inline(always)]
    unsafe fn put4(&mut self, b0: u8, b1: u8, b2: u8, b3: u8) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        *p.add(2) = b2;
        *p.add(3) = b3;
        self.hot.set_len(l + 4);
    }

    #[inline(always)]
    unsafe fn put5(&mut self, b0: u8, b1: u8, b2: u8, b3: u8, b4: u8) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        *p.add(2) = b2;
        *p.add(3) = b3;
        *p.add(4) = b4;
        self.hot.set_len(l + 5);
    }

    #[inline(always)]
    unsafe fn put1_u32(&mut self, b0: u8, v: u32) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        std::ptr::write_unaligned(p.add(1) as *mut u32, v.to_le());
        self.hot.set_len(l + 5);
    }

    #[inline(always)]
    unsafe fn put2_u32(&mut self, b0: u8, b1: u8, v: u32) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        std::ptr::write_unaligned(p.add(2) as *mut u32, v.to_le());
        self.hot.set_len(l + 6);
    }

    #[inline(always)]
    unsafe fn put2_u64(&mut self, b0: u8, b1: u8, v: u64) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        std::ptr::write_unaligned(p.add(2) as *mut u64, v.to_le());
        self.hot.set_len(l + 10);
    }

    #[inline(always)]
    unsafe fn put3_u32(&mut self, b0: u8, b1: u8, b2: u8, v: u32) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        *p.add(2) = b2;
        std::ptr::write_unaligned(p.add(3) as *mut u32, v.to_le());
        self.hot.set_len(l + 7);
    }

    #[inline(always)]
    unsafe fn put4_u32(&mut self, b0: u8, b1: u8, b2: u8, b3: u8, v: u32) {
        let l = self.hot.len();
        let p = self.hot.as_mut_ptr().add(l);
        *p = b0;
        *p.add(1) = b1;
        *p.add(2) = b2;
        *p.add(3) = b3;
        std::ptr::write_unaligned(p.add(4) as *mut u32, v.to_le());
        self.hot.set_len(l + 8);
    }

    // ---- Fast verified x86-64 emitters (bit-exact with `x64::decode_insn`) ----

    #[inline(always)]
    unsafe fn fast_rr(&mut self, w: u8, op: u8, d: Reg, s: Reg) {
        self.put3(rex(w, s.hi1(), 0, d.hi1()), op, modrm(3, s.lo3(), d.lo3()));
    }

    #[inline(always)]
    unsafe fn fast_imm32(&mut self, w: u8, op: u8, ext: u8, d: Reg, imm: i32) {
        if op == 0x81 && (-128..=127).contains(&imm) {
            self.put4(rex(w, 0, 0, d.hi1()), 0x83, modrm(3, ext, d.lo3()), imm as i8 as u8);
        } else {
            self.put3_u32(rex(w, 0, 0, d.hi1()), op, modrm(3, ext, d.lo3()), imm as u32);
        }
    }

    #[inline(always)]
    unsafe fn fast_mov64_rr(&mut self, d: Reg, s: Reg) {
        self.fast_rr(1, 0x89, d, s);
    }

    #[inline(always)]
    unsafe fn fast_mov32_rr(&mut self, d: Reg, s: Reg) {
        self.fast_rr(0, 0x89, d, s);
    }

    #[inline(always)]
    unsafe fn fast_movsx64_32(&mut self, d: Reg, s: Reg) {
        self.put3(rex(1, d.hi1(), 0, s.hi1()), 0x63, modrm(3, d.lo3(), s.lo3()));
    }

    #[inline(always)]
    unsafe fn fast_mov_imm64(&mut self, d: Reg, imm: u64) {
        if imm <= u32::MAX as u64 {
            self.fast_mov_imm32(d, imm as u32);
        } else {
            self.put2_u64(rex(1, 0, 0, d.hi1()), 0xB8 + d.lo3(), imm);
        }
    }

    #[inline(always)]
    unsafe fn fast_mov_imm32(&mut self, d: Reg, imm: u32) {
        if imm == 0 {
            self.fast_rr(0, 0x31, d, d);
        } else {
            self.put2_u32(rex(0, 0, 0, d.hi1()), 0xB8 + d.lo3(), imm);
        }
    }

    #[inline(always)]
    unsafe fn fast_jcc_rel8(&mut self, cc: Cond, rel: i8) {
        self.put2(0x70 | (cc.opcode() & 0x0F), rel as u8);
    }

    #[inline(always)]
    unsafe fn fast_load_rax(&mut self, w: MemWidth, xd: Reg, disp: i32) {
        let (r, l) = (xd.hi1(), xd.lo3());
        if disp == 0 {
            match w {
                MemWidth::B8 => self.put3(rex(1, r, 0, 0), 0x8B, modrm(0, l, 0)),
                MemWidth::B4 => self.put3(rex(0, r, 0, 0), 0x8B, modrm(0, l, 0)),
                MemWidth::B2 => self.put4(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(0, l, 0)),
                MemWidth::B1 => self.put4(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(0, l, 0)),
            }
        } else if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x8B, modrm(1, l, 0), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x8B, modrm(1, l, 0), d8),
                MemWidth::B2 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(1, l, 0), d8),
                MemWidth::B1 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(1, l, 0), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x8B, modrm(2, l, 0), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x8B, modrm(2, l, 0), disp as u32),
                MemWidth::B2 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(2, l, 0), disp as u32),
                MemWidth::B1 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(2, l, 0), disp as u32),
            }
        }
    }

    #[inline(always)]
    unsafe fn fast_store_rax(&mut self, w: MemWidth, xs: Reg, disp: i32) {
        let (r, l) = (xs.hi1(), xs.lo3());
        if disp == 0 {
            match w {
                MemWidth::B8 => self.put3(rex(1, r, 0, 0), 0x89, modrm(0, l, 0)),
                MemWidth::B4 => self.put3(rex(0, r, 0, 0), 0x89, modrm(0, l, 0)),
                MemWidth::B2 => self.put4(0x66, rex(0, r, 0, 0), 0x89, modrm(0, l, 0)),
                MemWidth::B1 => self.put3(rex(0, r, 0, 0), 0x88, modrm(0, l, 0)),
            }
        } else if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x89, modrm(1, l, 0), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x89, modrm(1, l, 0), d8),
                MemWidth::B2 => self.put5(0x66, rex(0, r, 0, 0), 0x89, modrm(1, l, 0), d8),
                MemWidth::B1 => self.put4(rex(0, r, 0, 0), 0x88, modrm(1, l, 0), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x89, modrm(2, l, 0), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x89, modrm(2, l, 0), disp as u32),
                MemWidth::B2 => self.put4_u32(0x66, rex(0, r, 0, 0), 0x89, modrm(2, l, 0), disp as u32),
                MemWidth::B1 => self.put3_u32(rex(0, r, 0, 0), 0x88, modrm(2, l, 0), disp as u32),
            }
        }
    }

    #[inline(always)]
    unsafe fn fast_store_imm_rax(&mut self, w: MemWidth, disp: i32, imm: i32) {
        match w {
            MemWidth::B1 => {
                self.fast_mov_imm32(Reg::Rcx, imm as u32);
                self.fast_store_rax(MemWidth::B1, Reg::Rcx, disp);
            }
            MemWidth::B2 => {
                self.fast_mov_imm32(Reg::Rcx, imm as u32);
                self.fast_store_rax(MemWidth::B2, Reg::Rcx, disp);
            }
            MemWidth::B4 => {
                self.fast_mov_imm32(Reg::Rcx, imm as u32);
                self.fast_store_rax(MemWidth::B4, Reg::Rcx, disp);
            }
            MemWidth::B8 => {
                self.fast_mov_imm64(Reg::Rcx, sext32_to_64(imm));
                self.fast_store_rax(MemWidth::B8, Reg::Rcx, disp);
            }
        }
    }

    /// Direct `[rbp + disp]` host-stack load (4-5B for `disp8`, 7-8B for `disp32`; `Mod=1/2`
    /// verified by `LeanSvmJit/X64.lean:decodeMemDisp32` since `Rbp.lo3() == 5`).
    #[inline(always)]
    unsafe fn fast_load_rbp(&mut self, w: MemWidth, xd: Reg, disp: i32) {
        let (r, l) = (xd.hi1(), xd.lo3());
        if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x8B, modrm(1, l, 5), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x8B, modrm(1, l, 5), d8),
                MemWidth::B2 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(1, l, 5), d8),
                MemWidth::B1 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(1, l, 5), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x8B, modrm(2, l, 5), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x8B, modrm(2, l, 5), disp as u32),
                MemWidth::B2 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(2, l, 5), disp as u32),
                MemWidth::B1 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(2, l, 5), disp as u32),
            }
        }
    }

    /// Direct `[rbp + disp]` host-stack store (4-5B for `disp8`, 7-8B for `disp32`).
    #[inline(always)]
    unsafe fn fast_store_rbp(&mut self, w: MemWidth, xs: Reg, disp: i32) {
        let (r, l) = (xs.hi1(), xs.lo3());
        if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x89, modrm(1, l, 5), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x89, modrm(1, l, 5), d8),
                MemWidth::B2 => self.put5(0x66, rex(0, r, 0, 0), 0x89, modrm(1, l, 5), d8),
                MemWidth::B1 => self.put4(rex(0, r, 0, 0), 0x88, modrm(1, l, 5), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x89, modrm(2, l, 5), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x89, modrm(2, l, 5), disp as u32),
                MemWidth::B2 => self.put4_u32(0x66, rex(0, r, 0, 0), 0x89, modrm(2, l, 5), disp as u32),
                MemWidth::B1 => self.put3_u32(rex(0, r, 0, 0), 0x88, modrm(2, l, 5), disp as u32),
            }
        }
    }

    /// Ensure `Rcx` holds active `host_r10` loaded from `[rbp + HOST_R10_RBP_OFF]` (4 B, L1 hit).
    #[inline(always)]
    unsafe fn ensure_rcx_host_r10(&mut self) {
        if !self.rcx_is_host_r10 {
            self.fast_load_rbp(MemWidth::B8, Reg::Rcx, HOST_R10_RBP_OFF);
            self.rcx_is_host_r10 = true;
        }
    }

    /// Direct `[rcx + disp]` host-stack load (`Rcx.lo3() == 1`: 3B disp0, 4B disp8, 7B disp32).
    #[inline(always)]
    unsafe fn fast_load_rcx(&mut self, w: MemWidth, xd: Reg, disp: i32) {
        let (r, l) = (xd.hi1(), xd.lo3());
        if disp == 0 {
            match w {
                MemWidth::B8 => self.put3(rex(1, r, 0, 0), 0x8B, modrm(0, l, 1)),
                MemWidth::B4 => self.put3(rex(0, r, 0, 0), 0x8B, modrm(0, l, 1)),
                MemWidth::B2 => self.put4(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(0, l, 1)),
                MemWidth::B1 => self.put4(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(0, l, 1)),
            }
        } else if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x8B, modrm(1, l, 1), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x8B, modrm(1, l, 1), d8),
                MemWidth::B2 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(1, l, 1), d8),
                MemWidth::B1 => self.put5(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(1, l, 1), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x8B, modrm(2, l, 1), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x8B, modrm(2, l, 1), disp as u32),
                MemWidth::B2 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB7, modrm(2, l, 1), disp as u32),
                MemWidth::B1 => self.put4_u32(rex(0, r, 0, 0), 0x0F, 0xB6, modrm(2, l, 1), disp as u32),
            }
        }
    }

    /// Direct `[rcx + disp]` host-stack store (`Rcx.lo3() == 1`).
    #[inline(always)]
    unsafe fn fast_store_rcx(&mut self, w: MemWidth, xs: Reg, disp: i32) {
        let (r, l) = (xs.hi1(), xs.lo3());
        if disp == 0 {
            match w {
                MemWidth::B8 => self.put3(rex(1, r, 0, 0), 0x89, modrm(0, l, 1)),
                MemWidth::B4 => self.put3(rex(0, r, 0, 0), 0x89, modrm(0, l, 1)),
                MemWidth::B2 => self.put4(0x66, rex(0, r, 0, 0), 0x89, modrm(0, l, 1)),
                MemWidth::B1 => self.put3(rex(0, r, 0, 0), 0x88, modrm(0, l, 1)),
            }
        } else if (-128..=127).contains(&disp) {
            let d8 = disp as i8 as u8;
            match w {
                MemWidth::B8 => self.put4(rex(1, r, 0, 0), 0x89, modrm(1, l, 1), d8),
                MemWidth::B4 => self.put4(rex(0, r, 0, 0), 0x89, modrm(1, l, 1), d8),
                MemWidth::B2 => self.put5(0x66, rex(0, r, 0, 0), 0x89, modrm(1, l, 1), d8),
                MemWidth::B1 => self.put4(rex(0, r, 0, 0), 0x88, modrm(1, l, 1), d8),
            }
        } else {
            match w {
                MemWidth::B8 => self.put3_u32(rex(1, r, 0, 0), 0x89, modrm(2, l, 1), disp as u32),
                MemWidth::B4 => self.put3_u32(rex(0, r, 0, 0), 0x89, modrm(2, l, 1), disp as u32),
                MemWidth::B2 => self.put4_u32(0x66, rex(0, r, 0, 0), 0x89, modrm(2, l, 1), disp as u32),
                MemWidth::B1 => self.put3_u32(rex(0, r, 0, 0), 0x88, modrm(2, l, 1), disp as u32),
            }
        }
    }

    /// Direct `[rcx + disp] = imm` store using `Rax` as temp (preserves BOTH `Rcx` and `Rdx`).
    #[inline(always)]
    unsafe fn fast_store_imm_rcx(&mut self, w: MemWidth, disp: i32, imm: i32) {
        self.last_mem_rax = None;
        match w {
            MemWidth::B1 => {
                self.fast_mov_imm32(Reg::Rax, imm as u32);
                self.fast_store_rcx(MemWidth::B1, Reg::Rax, disp);
            }
            MemWidth::B2 => {
                self.fast_mov_imm32(Reg::Rax, imm as u32);
                self.fast_store_rcx(MemWidth::B2, Reg::Rax, disp);
            }
            MemWidth::B4 => {
                self.fast_mov_imm32(Reg::Rax, imm as u32);
                self.fast_store_rcx(MemWidth::B4, Reg::Rax, disp);
            }
            MemWidth::B8 => {
                self.fast_mov_imm64(Reg::Rax, sext32_to_64(imm));
                self.fast_store_rcx(MemWidth::B8, Reg::Rax, disp);
            }
        }
    }

    #[inline(always)]
    fn fresh_local(&mut self) -> u32 {
        let idx = self.local_offs.len() as u32;
        self.local_offs.push(OFF_UNSET);
        LBL_LOCAL_BASE + idx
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
    fn emit_cold_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            x64::encode_insn(i, &mut self.cold);
        }
    }

    #[inline(always)]
    fn jmp_hot(&mut self, lbl: u32) {
        self.reserve_hot(8);
        let patch_off = (self.hot.len() + 1) as u32;
        if self.lazy_batch_rx_base != 0 && (lbl as usize) < NUM_GLOBAL_LBLS {
            let tgt_rx = self.lazy_helper_addrs[lbl as usize];
            let next_ip = self.lazy_batch_rx_base + (patch_off as u64) + 4;
            let rel = ((tgt_rx as i64) - (next_ip as i64)) as i32;
            unsafe {
                self.put1_u32(0xE9, rel as u32);
            }
            return;
        }
        let def = self.lookup_defined(lbl);
        unsafe {
            if def != OFF_UNSET {
                let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
                self.put1_u32(0xE9, rel as u32);
            } else {
                self.put1_u32(0xE9, 0);
                self.fixups_hot.push((patch_off, lbl));
            }
        }
    }

    #[inline(always)]
    fn jcc_hot(&mut self, cc: Cond, lbl: u32) {
        self.reserve_hot(8);
        let patch_off = (self.hot.len() + 2) as u32;
        if self.lazy_batch_rx_base != 0 && (lbl as usize) < NUM_GLOBAL_LBLS {
            let tgt_rx = self.lazy_helper_addrs[lbl as usize];
            let next_ip = self.lazy_batch_rx_base + (patch_off as u64) + 4;
            let rel = ((tgt_rx as i64) - (next_ip as i64)) as i32;
            unsafe {
                self.put2_u32(0x0F, cc.opcode(), rel as u32);
            }
            return;
        }
        let def = self.lookup_defined(lbl);
        unsafe {
            if def != OFF_UNSET {
                let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
                self.put2_u32(0x0F, cc.opcode(), rel as u32);
            } else {
                self.put2_u32(0x0F, cc.opcode(), 0);
                self.fixups_hot.push((patch_off, lbl));
            }
        }
    }

    #[inline(always)]
    fn jcc_hot_to_cold_off(&mut self, cc: Cond, cold_off: u32) {
        self.reserve_hot(8);
        let patch_off = (self.hot.len() + 2) as u32;
        unsafe {
            self.put2_u32(0x0F, cc.opcode(), 0);
        }
        self.fixups_hot_to_cold.push((patch_off, cold_off));
    }

    #[inline(always)]
    fn call_hot(&mut self, lbl: u32) {
        self.reserve_hot(8);
        let patch_off = (self.hot.len() + 1) as u32;
        if self.lazy_batch_rx_base != 0 && (lbl as usize) < NUM_GLOBAL_LBLS {
            let tgt_rx = self.lazy_helper_addrs[lbl as usize];
            let next_ip = self.lazy_batch_rx_base + (patch_off as u64) + 4;
            let rel = ((tgt_rx as i64) - (next_ip as i64)) as i32;
            unsafe {
                self.put1_u32(0xE8, rel as u32);
            }
            return;
        }
        let def = self.lookup_defined(lbl);
        unsafe {
            if def != OFF_UNSET {
                let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
                self.put1_u32(0xE8, rel as u32);
            } else {
                self.put1_u32(0xE8, 0);
                self.fixups_hot.push((patch_off, lbl));
            }
        }
    }

    #[inline(always)]
    fn jmp_cold(&mut self, lbl: u32) {
        let patch_off = (self.cold.len() + 1) as u32;
        self.cold.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        self.fixups_cold.push((patch_off, lbl));
    }

    #[inline(always)]
    fn lea_code_base_hot(&mut self, dst: Reg) {
        let next_ip = (self.hot.len() + 7) as i64;
        x64::encode_insn(X64Insn::LeaRip(dst, (-next_ip) as i32), &mut self.hot);
    }

    #[inline(always)]
    fn lea_label_hot(&mut self, dst: Reg, lbl: u32) {
        self.reserve_hot(8);
        let def = self.lookup_defined(lbl);
        let patch_off = (self.hot.len() + 3) as u32;
        unsafe {
            if def != OFF_UNSET {
                let rel = (def as i64 - (patch_off as i64 + 4)) as i32;
                self.put3_u32(rex(1, dst.hi1(), 0, 0), 0x8D, modrm(0, dst.lo3(), 5), rel as u32);
            } else {
                self.put3_u32(rex(1, dst.hi1(), 0, 0), 0x8D, modrm(0, dst.lo3(), 5), 0);
                self.fixups_hot.push((patch_off, lbl));
            }
        }
    }

    /// Resolve all forward fixups in `self.hot`, returning `(AssembledUnit, hot_buf, fixups_buf)`.
    fn finalize_into_unit(mut self) -> Result<(AssembledUnit, Vec<u8>, Vec<(u32, u32)>), SbpfCompileError> {
        if self.hot.len() >= MAX_BUF_BYTES {
            return Err(SbpfCompileError::AllocationFailed("emitted code exceeds 2 GiB"));
        }

        let global_offs = self.global_offs;
        let local_offs = &self.local_offs;
        let pc_offsets = &self.pc_offsets;
        let eager = self.eager;
        let hot_ptr = self.hot.as_mut_ptr();

        for &(patch_off, lbl) in &self.fixups_hot {
            let tgt = if (lbl as usize) < NUM_GLOBAL_LBLS {
                global_offs[lbl as usize]
            } else if lbl >= LBL_LOCAL_BASE {
                local_offs[(lbl - LBL_LOCAL_BASE) as usize]
            } else if lbl >= LBL_BLOCK_BASE && eager {
                let pc = (lbl - LBL_BLOCK_BASE) as usize;
                *pc_offsets.get(pc).unwrap_or(&0)
            } else {
                0
            };
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            unsafe {
                std::ptr::write_unaligned(hot_ptr.add(patch_off as usize) as *mut u32, (rel as u32).to_le());
            }
        }

        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let native = x64::NativeCodeBuffer::from_bytes(&self.hot)
                .map_err(SbpfCompileError::AllocationFailed)?;
            let unit = AssembledUnit {
                native,
                pc_offsets: self.pc_offsets,
                block_entries: self.block_entries,
                num_slots: self.num_slots,
            };
            Ok((unit, self.hot, self.fixups_hot))
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let bytes = std::mem::take(&mut self.hot);
            let unit = AssembledUnit {
                bytes,
                pc_offsets: self.pc_offsets,
                block_entries: self.block_entries,
                num_slots: self.num_slots,
            };
            Ok((unit, Vec::new(), self.fixups_hot))
        }
    }
}

/// Decode only memory op metadata for rare COW / AccessViolation fault recovery.
#[inline(always)]
fn decode_mem_op(ver: Version, text: &[u8], pc: usize) -> MemFaultOp {
    let off = pc * 8;
    if off + 8 > text.len() {
        return MemFaultOp::Other;
    }
    let raw = u64::from_le_bytes(text[off..off + 8].try_into().unwrap());
    let opc = raw as u8;
    let regs = (raw >> 8) as u8;
    let dst = regs & 0x0F;
    let src = regs >> 4;
    let imm_s = ((raw >> 32) as u32) as i32;
    match opc {
        0x71 if !ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B1, dst },
        0x69 if !ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B2, dst },
        0x61 if !ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B4, dst },
        0x79 if !ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B8, dst },
        0x73 if !ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B1, src },
        0x6b if !ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B2, src },
        0x63 if !ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B4, src },
        0x7b if !ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B8, src },
        0x72 if !ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B1, imm: imm_s },
        0x6a if !ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B2, imm: imm_s },
        0x62 if !ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B4, imm: imm_s },
        0x7a if !ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B8, imm: imm_s },
        0x2c if ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B1, dst },
        0x3c if ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B2, dst },
        0x8c if ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B4, dst },
        0x9c if ver.move_mem_classes() => MemFaultOp::Ldx { w: MemWidth::B8, dst },
        0x27 if ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B1, imm: imm_s },
        0x37 if ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B2, imm: imm_s },
        0x87 if ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B4, imm: imm_s },
        0x97 if ver.move_mem_classes() => MemFaultOp::StImm { w: MemWidth::B8, imm: imm_s },
        0x2f if ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B1, src },
        0x3f if ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B2, src },
        0x8f if ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B4, src },
        0x9f if ver.move_mem_classes() => MemFaultOp::Stx { w: MemWidth::B8, src },
        _ => MemFaultOp::Other,
    }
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
    resolve_syscall: &dyn Fn(u32) -> Option<u64>,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
    sym_cache: &mut [SymCacheEntry; 256],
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
                } else {
                    let (tag, val) =
                        resolve_call_cached(sym_cache, imm_u, resolve_syscall, lookup_internal);
                    if tag == SYM_CACHE_TAG_INTERNAL && (val as usize) < num_slots {
                        set_bit(&mut leaders, val as usize);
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

// ============================================================================
// Shared L1i-hot helpers emitted ONCE at offset 0 of `hot` (0 forward fixups!)
// ============================================================================

#[inline(always)]
const fn use_host_r10(cfg: SbpfCompileConfig, use_stack_fast: bool) -> bool {
    use_stack_fast && !cfg.version.manual_stack_frame_bump()
}

fn emit_load_guest_regs_hot(cfg: SbpfCompileConfig, e: &mut FastEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS_R0_R9 {
        e.emit_hot(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
    // Keep host `Rbp` strictly intact as the System V AMD64 frame pointer, and store active
    // sBPF `r10` (`vm_r10 + stack_bias` when `use_host_r10` is active, else `vm_r10`) in
    // `[rbp + HOST_R10_RBP_OFF]`. Uses `Rcx`/`Rdx` (dead at all 4 call sites; `Rax` is live
    // with `body_addr` in the lazy trampoline).
    e.emit_hot(X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_REGS_OFF + 80));
    if use_host_r10(cfg, e.use_stack_fast) {
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rdx, Reg::R15, CTX_STACK_BIAS_OFF),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
        ]);
    }
    e.emit_hot(X64Insn::Store64(Reg::Rbp, Reg::Rcx, HOST_R10_RBP_OFF));
}

fn emit_store_guest_regs_hot(cfg: SbpfCompileConfig, e: &mut FastEmitter) {
    let host_r10 = use_host_r10(cfg, e.use_stack_fast);
    for &(idx, xr) in &ALL_GUEST_REGS_R0_R9 {
        e.emit_hot(X64Insn::Store64(Reg::R15, xr, CTX_REGS_OFF + (idx as i32) * 8));
    }
    e.emit_hot(X64Insn::Load64(Reg::Rax, Reg::Rbp, HOST_R10_RBP_OFF));
    if host_r10 {
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_STACK_BIAS_OFF),
            X64Insn::SubRR64(Reg::Rax, Reg::Rcx),
        ]);
    }
    e.emit_hot(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_REGS_OFF + 80));
}

fn emit_prologue(cfg: SbpfCompileConfig, e: &mut FastEmitter) {
    // Standard System V AMD64 frame pointer prologue (`push rbp; mov rbp, rsp`):
    // `[rbp + 8]` = caller return address, `[rbp + 0]` = saved caller `rbp`,
    // `[rbp - 48]` = active guest `r10` slot (7 pushes + 8B retaddr = 64B, 16-byte aligned).
    // `rbp` is NEVER clobbered during JIT execution so profilers (`perf --call-graph fp`,
    // `samply`, `gdb`) unwind cleanly across the JIT entry point from any JIT PC or host call!
    e.emit_hot_all(&[
        X64Insn::PushReg(Reg::Rbp),
        X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::PushReg(Reg::R14),
        X64Insn::PushReg(Reg::R15),
        X64Insn::PushReg(Reg::Rax),
        X64Insn::MovRR64(Reg::R15, Reg::Rdi),
        X64Insn::Store64(Reg::R15, Reg::Rsp, CTX_HOST_RSP_OFF),
    ]);
    e.lea_label_hot(Reg::Rcx, LBL_DEOPT_RETURN);
    e.emit_hot(X64Insn::PushReg(Reg::Rcx));
    emit_load_guest_regs_hot(cfg, e);
}

fn emit_mem_resolve_helper_hot(e: &mut FastEmitter, w: MemWidth, is_store: bool) {
    let lbl = mem_resolve_lbl(w, is_store);
    e.define_hot(lbl);
    let width_i32 = w.bytes() as i32;
    let fixed_len_off = if is_store { CTX_FIXED_REGIONS_OFF + 16 } else { CTX_FIXED_REGIONS_OFF + 8 };
    let l1_len_off = if is_store { CTX_TLB_OFF + 16 } else { CTX_TLB_OFF + 8 };
    let l2_len_off = if is_store { CTX_SMALL_TLB_OFF + 16 } else { CTX_SMALL_TLB_OFF + 8 };

    let fixed_miss_lbl = e.fresh_local();
    let acct_tlb_lbl = e.fresh_local();
    let l2_probe_lbl = e.fresh_local();
    let slow_miss_lbl = e.fresh_local();

    // 1. Non-account 1-shift direct dispatch (`vm_addr >> 32 < 4`: rodata/stack/heap).
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rcx, 32),
        X64Insn::CmpImm64(Reg::Rcx, 4),
    ]);
    e.jcc_hot(Cond::Ae, acct_tlb_lbl);
    e.emit_hot_all(&[
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_hot(Cond::B, fixed_miss_lbl);
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, fixed_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_hot(Cond::B, fixed_miss_lbl);
    e.emit_hot_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_hot(Cond::A, fixed_miss_lbl);
    if !is_store {
        e.emit_hot(X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF + 16));
    }
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_FIXED_REGIONS_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
        X64Insn::Ret,
    ]);

    e.define_hot(fixed_miss_lbl);
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_FIXED_REGIONS_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
    ]);

    // 2. Level-1 64-entry account software TLB (`((va>>20)^(va>>28)) & 63`).
    e.define_hot(acct_tlb_lbl);
    e.emit_hot_all(&[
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
    e.jcc_hot(Cond::B, l2_probe_lbl);
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l1_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_hot(Cond::B, l2_probe_lbl);
    e.emit_hot_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_hot(Cond::A, l2_probe_lbl);
    if !is_store {
        e.emit_hot(X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_TLB_OFF + 16));
    }
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
        X64Insn::Ret,
    ]);

    // 3. Level-2 64-entry small-account software TLB (`((va>>7)^(va>>13)) & 63`).
    e.define_hot(l2_probe_lbl);
    e.emit_hot_all(&[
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
    e.jcc_hot(Cond::B, slow_miss_lbl);
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, l2_len_off),
        X64Insn::CmpImm64(Reg::Rdx, width_i32),
    ]);
    e.jcc_hot(Cond::B, slow_miss_lbl);
    e.emit_hot_all(&[
        X64Insn::SubImm64(Reg::Rdx, width_i32),
        X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
    ]);
    e.jcc_hot(Cond::A, slow_miss_lbl);
    if !is_store {
        e.emit_hot(X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF + 16));
    }
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rcx, Reg::Rcx, CTX_SMALL_TLB_OFF + 24),
        X64Insn::AddRR64(Reg::Rax, Reg::Rcx),
        X64Insn::Ret,
    ]);

    // 4. TLB miss: restore `vm_addr` in Rax, pack `(is_store << 8) | width` in Rcx, tail-jump
    //    to shared `LBL_MEM_MISS_HELPER` (0 cold stubs at call sites!).
    e.define_hot(slow_miss_lbl);
    let packed = (((is_store as u32) << 8) | (w.bytes() as u32)) as u32;
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rdx, Reg::Rcx, CTX_SMALL_TLB_OFF),
        X64Insn::AddRR64(Reg::Rax, Reg::Rdx),
        X64Insn::MovImm32(Reg::Rcx, packed),
    ]);
    e.jmp_hot(LBL_MEM_MISS_HELPER);
}

/// Shared loop-preheader region resolver (`LBL_LOOP_RESOLVE_REGION`).
///
/// Inputs: `Rax = lo_vm`, `Rcx = span_len (>= 1)`, `Rdx = needs_write (0 or 1)`, `R15 = ctx`.
/// Outputs:
/// - Hit (entire `[lo_vm, lo_vm + span_len)` covered by one region with required permissions):
///   `Rax = 1`, `Rdx = region.host_ptr.wrapping_sub(region.vaddr)` (exact 64-bit host bias!).
/// - Miss (OOB / RO / COW / cross-region / TLB miss): `Rax = 0` (caller falls back to slow loop).
/// Preserves ALL guest registers `r0..r10` and `R15`.
fn emit_loop_resolve_region_helper_hot(e: &mut FastEmitter) {
    e.define_hot(LBL_LOOP_RESOLVE_REGION);
    e.emit_hot_all(&[
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::MovRR64(Reg::Rbx, Reg::Rax), // rbx = lo_vm
        X64Insn::MovRR64(Reg::R12, Reg::Rcx), // r12 = span_len
        X64Insn::MovRR64(Reg::R13, Reg::Rdx), // r13 = needs_write
    ]);

    let try_l1 = e.fresh_local();
    let try_l2 = e.fresh_local();
    let miss_lbl = e.fresh_local();
    let hit_lbl = e.fresh_local();

    let emit_check_entry = |e: &mut FastEmitter, base_off: i32, next_lbl: u32| {
        let wlen_lbl = e.fresh_local();
        let got_len_lbl = e.fresh_local();
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rax, Reg::Rcx, base_off), // vaddr
            X64Insn::MovRR64(Reg::Rdx, Reg::Rbx),          // lo_vm
            X64Insn::SubRR64(Reg::Rdx, Reg::Rax),          // offset = lo_vm - vaddr
        ]);
        e.jcc_hot(Cond::B, next_lbl);
        e.emit_hot(X64Insn::TestRR64(Reg::R13, Reg::R13));
        e.jcc_hot(Cond::Ne, wlen_lbl);
        e.emit_hot(X64Insn::Load64(Reg::Rax, Reg::Rcx, base_off + 8)); // read_len
        e.jmp_hot(got_len_lbl);
        e.define_hot(wlen_lbl);
        e.emit_hot(X64Insn::Load64(Reg::Rax, Reg::Rcx, base_off + 16)); // write_len
        e.define_hot(got_len_lbl);
        e.emit_hot(X64Insn::CmpRR64(Reg::Rax, Reg::R12)); // len < span_len?
        e.jcc_hot(Cond::B, next_lbl);
        e.emit_hot_all(&[
            X64Insn::SubRR64(Reg::Rax, Reg::R12), // len - span_len
            X64Insn::CmpRR64(Reg::Rdx, Reg::Rax), // offset > len - span_len?
        ]);
        e.jcc_hot(Cond::A, next_lbl);
        // Hit! Compute host_bias = host_ptr - vaddr in Rdx.
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rdx, Reg::Rcx, base_off + 24),
            X64Insn::Load64(Reg::Rax, Reg::Rcx, base_off),
            X64Insn::SubRR64(Reg::Rdx, Reg::Rax),
        ]);
        e.jmp_hot(hit_lbl);
    };

    // 1. Non-account direct slot `fixed_regions[lo_vm >> 32]`
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rbx),
        X64Insn::ShrImm64(Reg::Rcx, 32),
        X64Insn::CmpImm64(Reg::Rcx, 4),
    ]);
    e.jcc_hot(Cond::Ae, try_l1);
    e.emit_hot_all(&[
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
    ]);
    emit_check_entry(e, CTX_FIXED_REGIONS_OFF, try_l1);

    // 2. L1 account TLB `((lo_vm >> 20) ^ (lo_vm >> 28)) & 63`
    e.define_hot(try_l1);
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rbx),
        X64Insn::ShrImm64(Reg::Rcx, 20),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rbx),
        X64Insn::ShrImm64(Reg::Rdx, 28),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
    ]);
    emit_check_entry(e, CTX_TLB_OFF, try_l2);

    // 3. L2 small-account TLB `((lo_vm >> 7) ^ (lo_vm >> 13)) & 63`
    e.define_hot(try_l2);
    e.emit_hot_all(&[
        X64Insn::MovRR64(Reg::Rcx, Reg::Rbx),
        X64Insn::ShrImm64(Reg::Rcx, 7),
        X64Insn::MovRR64(Reg::Rdx, Reg::Rbx),
        X64Insn::ShrImm64(Reg::Rdx, 13),
        X64Insn::XorRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AndImm64(Reg::Rcx, TLB_MASK),
        X64Insn::ShlImm64(Reg::Rcx, 5),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
    ]);
    emit_check_entry(e, CTX_SMALL_TLB_OFF, miss_lbl);

    e.define_hot(miss_lbl);
    e.emit_hot_all(&[
        X64Insn::XorRR32(Reg::Rax, Reg::Rax),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::Ret,
    ]);

    e.define_hot(hit_lbl);
    e.emit_hot_all(&[
        X64Insn::MovImm32(Reg::Rax, 1),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::Ret,
    ]);
}

/// Emit all shared helpers (~2.1 KiB) once at offset 0 so every block call/jump resolves backward
/// immediately with **zero fixups** and **zero per-block/per-mem cold stubs**.
fn emit_all_helpers_hot(cfg: SbpfCompileConfig, e: &mut FastEmitter, direct_dispatch: bool) {
    // Epilogues (restore saved host `rsp` in 1 insn to unwind any native `CALL` depth cleanly!)
    e.define_hot(LBL_EPILOGUE);
    emit_store_guest_regs_hot(cfg, e);
    e.define_hot(LBL_EPILOGUE_NOSTORE);
    e.emit_hot_all(&[
        X64Insn::Load64(Reg::Rsp, Reg::R15, CTX_HOST_RSP_OFF),
        X64Insn::PopReg(Reg::Rax),
        X64Insn::PopReg(Reg::R15),
        X64Insn::PopReg(Reg::R14),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::PopReg(Reg::Rbp),
        X64Insn::Ret,
    ]);

    // ExactStepOocRip: called via compact 14B header
    // `sub qword [r15], k (7B); jns +5 (2B); call LBL_EXACT_OOC_RIP (5B)`.
    // Pops `ret_addr = code_base + block_hot_off + 14`, reads `k` at `[ret_addr - 11]`, restores
    // CU, stores `block_hot_off` in `CTX_SLOW_MEM_VAL_OFF`, and exits cleanly.
    e.define_hot(LBL_EXACT_OOC_RIP);
    e.emit_hot_all(&[
        X64Insn::PopReg(Reg::Rax),
        X64Insn::Load32(Reg::Rcx, Reg::Rax, -11),
        X64Insn::Load64(Reg::Rdx, Reg::R15, CTX_CU_OFF),
        X64Insn::AddRR64(Reg::Rdx, Reg::Rcx),
        X64Insn::Store64(Reg::R15, Reg::Rdx, CTX_CU_OFF),
    ]);
    e.lea_code_base_hot(Reg::Rdx);
    e.emit_hot_all(&[
        X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
        X64Insn::SubImm64(Reg::Rax, 14),
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_VAL_OFF),
        X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, SbpfExitCode::ExactStepOocRip as i32),
    ]);
    e.jmp_hot(LBL_EPILOGUE);

    // Return-address divide-by-zero / divide-overflow trap handlers (0 cold stubs!)
    for &(lbl, code) in &[
        (LBL_TRAP_DIV_ZERO_RIP, SbpfExitCode::TrapDivZeroRip),
        (LBL_TRAP_DIV_OVERFLOW_RIP, SbpfExitCode::TrapDivOverflowRip),
    ] {
        e.define_hot(lbl);
        e.emit_hot(X64Insn::PopReg(Reg::Rax));
        e.lea_code_base_hot(Reg::Rdx);
        e.emit_hot_all(&[
            X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_VAL_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, code as i32),
        ]);
        e.jmp_hot(LBL_EPILOGUE);
    }

    // Standard terminating trap stubs (expect Rax = fault_pc)
    for &(lbl, code) in &[
        (LBL_TRAP_DEPTH, SbpfExitCode::CallDepthExceeded),
        (LBL_TRAP_CALL_OUTSIDE, SbpfExitCode::CallOutsideTextSegment),
        (LBL_TRAP_UNSUPPORTED, SbpfExitCode::UnsupportedInstruction),
        (LBL_TRAP_INVALID, SbpfExitCode::InvalidInstruction),
    ] {
        e.define_hot(lbl);
        e.emit_hot_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, code as i32),
        ]);
        e.jmp_hot(LBL_EPILOGUE);
    }

    // Shared memory TLB-miss resolver (called via tail-jmp from LBL_MEM_*; [rsp] = caller ret_addr).
    // Dynamically 16-byte aligns `rsp` so arbitrary native `CALL` depth obeys System V AMD64 ABI!
    {
        let err_lbl = e.fresh_local();
        e.define_hot(LBL_MEM_MISS_HELPER);
        e.emit_hot_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SLOW_MEM_ADDR_OFF),
            X64Insn::Store64(Reg::R15, Reg::Rcx, CTX_SYSCALL_OFF),
            X64Insn::Load64(Reg::Rdx, Reg::Rsp, 0),
        ]);
        e.lea_code_base_hot(Reg::Rcx);
        e.emit_hot_all(&[
            X64Insn::SubRR64(Reg::Rdx, Reg::Rcx),
            X64Insn::Store64(Reg::R15, Reg::Rdx, CTX_SLOW_MEM_VAL_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_RESOLVE_ADDR),
        ]);
        emit_store_guest_regs_hot(cfg, e);
        e.emit_hot_all(&[
            X64Insn::MovRR64(Reg::Rcx, Reg::Rsp),
            X64Insn::AndImm64(Reg::Rsp, -16),
            X64Insn::PushReg(Reg::Rcx),
            X64Insn::PushReg(Reg::Rcx),
            X64Insn::MovRR64(Reg::Rdi, Reg::R15),
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
            X64Insn::CallReg(Reg::Rax),
            X64Insn::PopReg(Reg::Rcx),
            X64Insn::MovRR64(Reg::Rsp, Reg::Rcx),
            X64Insn::TestRR32(Reg::Rax, Reg::Rax),
        ]);
        e.jcc_hot(Cond::Ne, err_lbl);
        emit_load_guest_regs_hot(cfg, e);
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_SLOW_MEM_VAL_OFF),
            X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
            X64Insn::Ret,
        ]);
        e.define_hot(err_lbl);
        e.jmp_hot(LBL_EPILOGUE_NOSTORE);
    }

    // 8 shared L1i-hot leaf memory resolvers + loop-preheader region resolver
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
        emit_mem_resolve_helper_hot(e, w, is_store);
    }
    emit_loop_resolve_region_helper_hot(e);

    // Syscall helper (dynamically 16-byte aligns `rsp` before calling host trampoline)
    {
        let err_lbl = e.fresh_local();
        e.define_hot(LBL_SYSCALL_HELPER);
        e.emit_hot_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SYSCALL_OFF),
            X64Insn::Store64(Reg::R15, Reg::Rcx, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_CB_KIND_OFF, CB_KIND_SYSCALL),
        ]);
        emit_store_guest_regs_hot(cfg, e);
        e.emit_hot_all(&[
            X64Insn::MovRR64(Reg::Rcx, Reg::Rsp),
            X64Insn::AndImm64(Reg::Rsp, -16),
            X64Insn::PushReg(Reg::Rcx),
            X64Insn::PushReg(Reg::Rcx),
            X64Insn::MovRR64(Reg::Rdi, Reg::R15),
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
            X64Insn::CallReg(Reg::Rax),
            X64Insn::PopReg(Reg::Rcx),
            X64Insn::MovRR64(Reg::Rsp, Reg::Rcx),
            X64Insn::TestRR32(Reg::Rax, Reg::Rax),
        ]);
        e.jcc_hot(Cond::Ne, err_lbl);
        emit_load_guest_regs_hot(cfg, e);
        e.emit_hot(X64Insn::Ret);
        e.define_hot(err_lbl);
        e.jmp_hot(LBL_EPILOGUE_NOSTORE);
    }

    // Push-frame helper (expects Rax = fault_pc, Rcx = return_pc)
    {
        e.define_hot(LBL_PUSH_FRAME_HELPER);
        if cfg.max_call_depth <= 1 {
            e.emit_hot_all(&[
                X64Insn::Load32(Reg::Rdx, Reg::R15, CTX_CALL_DEPTH_OFF),
                X64Insn::AddImm32(Reg::Rdx, 1),
                X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
            ]);
            e.jmp_hot(LBL_TRAP_DEPTH);
        } else {
            let ok = e.fresh_local();
            e.emit_hot_all(&[
                X64Insn::Load32(Reg::Rdx, Reg::R15, CTX_CALL_DEPTH_OFF),
                X64Insn::AddImm32(Reg::Rdx, 1),
                X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
                X64Insn::CmpImm32(Reg::Rdx, cfg.max_call_depth as i32),
            ]);
            e.jcc_hot(Cond::B, ok);
            e.jmp_hot(LBL_TRAP_DEPTH);

            e.define_hot(ok);
            e.emit_hot_all(&[
                X64Insn::SubImm32(Reg::Rdx, 1),
                X64Insn::MovImm32(Reg::Rax, 48),
                X64Insn::ImulRR64(Reg::Rdx, Reg::Rax),
                X64Insn::Load64(Reg::Rax, Reg::R15, CTX_FRAMES_PTR_OFF),
                X64Insn::AddRR64(Reg::Rdx, Reg::Rax),
                X64Insn::Store64(Reg::Rdx, Reg::Rbx, 0),
                X64Insn::Store64(Reg::Rdx, Reg::R12, 8),
                X64Insn::Store64(Reg::Rdx, Reg::R13, 16),
                X64Insn::Store64(Reg::Rdx, Reg::R14, 24),
                X64Insn::Load64(Reg::Rax, Reg::Rbp, HOST_R10_RBP_OFF),
                X64Insn::Store64(Reg::Rdx, Reg::Rax, 32),
                X64Insn::Store64(Reg::Rdx, Reg::Rcx, 40),
            ]);
            if !cfg.version.manual_stack_frame_bump() && cfg.stack_frame_size != 0 {
                e.emit_hot_all(&[
                    X64Insn::AddImm64(Reg::Rax, cfg.stack_frame_size as i32),
                    X64Insn::Store64(Reg::Rbp, Reg::Rax, HOST_R10_RBP_OFF),
                ]);
            }
            e.emit_hot(X64Insn::Ret);
        }
    }

    // Dynamic PC dispatch helper (expects Rax = in-bounds target_pc).
    // 1. If `(pc_offsets[target_pc] as i32) > 0`: jumps directly to `code_base + off` (~3 L1 cycles).
    // 2. Else if `ctx.compile_cb != 0`: invokes direct in-JIT lazy compiler (`Runtime_CompileLazy`)
    //    preserving the hardware CALL/RET stack and saving only the 6 caller-saved guest regs, then
    //    jumps straight into the newly compiled trace (ZERO epilogue/trampoline round-trip!).
    // 3. Else (or on >4 MiB arena wrap): falls back to `Continue(target_pc)` via `LBL_EPILOGUE`.
    {
        let miss = e.fresh_local();
        let fallback_continue = e.fresh_local();
        e.define_hot(LBL_DISPATCH_PC);
        if direct_dispatch {
            e.emit_hot_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc_hot(Cond::E, miss);
            e.emit_hot_all(&[
                X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                X64Insn::ShlImm64(Reg::Rdx, 2),
                X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                X64Insn::Load32(Reg::Rdx, Reg::Rcx, 0),
                X64Insn::TestRR32(Reg::Rdx, Reg::Rdx),
            ]);
            // `0` = uncompiled, bit-31 set (`< 0` signed) = uncompiled with intrusive pending list!
            e.jcc_hot(Cond::Le, miss);
            e.lea_code_base_hot(Reg::Rcx);
            e.emit_hot_all(&[X64Insn::AddRR64(Reg::Rcx, Reg::Rdx), X64Insn::JmpReg(Reg::Rcx)]);
        }
        e.define_hot(miss);
        e.emit_hot(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF));
        if direct_dispatch {
            e.emit_hot_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_COMPILE_CB_OFF),
                X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc_hot(Cond::E, fallback_continue);
            // Save only System V caller-saved guest regs (`r0..r5`); `r6..r10` + `r15` are callee-saved!
            e.emit_hot_all(&[
                X64Insn::PushReg(Reg::R8),
                X64Insn::PushReg(Reg::Rdi),
                X64Insn::PushReg(Reg::Rsi),
                X64Insn::PushReg(Reg::R9),
                X64Insn::PushReg(Reg::R10),
                X64Insn::PushReg(Reg::R11),
                X64Insn::MovRR64(Reg::Rdx, Reg::Rsp),
                X64Insn::AndImm64(Reg::Rsp, -16),
                X64Insn::PushReg(Reg::Rdx),
                X64Insn::PushReg(Reg::Rdx),
                X64Insn::MovRR64(Reg::Rdi, Reg::R15),
                X64Insn::MovRR64(Reg::Rsi, Reg::Rax),
                X64Insn::CallReg(Reg::Rcx),
                X64Insn::PopReg(Reg::Rdx),
                X64Insn::MovRR64(Reg::Rsp, Reg::Rdx),
                X64Insn::PopReg(Reg::R11),
                X64Insn::PopReg(Reg::R10),
                X64Insn::PopReg(Reg::R9),
                X64Insn::PopReg(Reg::Rsi),
                X64Insn::PopReg(Reg::Rdi),
                X64Insn::PopReg(Reg::R8),
                X64Insn::TestRR64(Reg::Rax, Reg::Rax),
            ]);
            e.jcc_hot(Cond::E, fallback_continue);
            e.emit_hot(X64Insn::JmpReg(Reg::Rax));
        }
        e.define_hot(fallback_continue);
        e.emit_hot(X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            EXIT_CODE_CONTINUE,
        ));
        e.jmp_hot(LBL_EPILOGUE);
    }

    // Deopt return sentinel (popped by `LBL_EXIT_HELPER`'s `ret` when a frame was entered from
    // Rust instead of native `call`). Re-pushes itself in constant stack space, then dispatches
    // `Rax = return_pc` via `LBL_DISPATCH_PC` (or exits `Continue(Rax)` if out-of-bounds).
    {
        e.define_hot(LBL_DEOPT_RETURN);
        e.lea_label_hot(Reg::Rcx, LBL_DEOPT_RETURN);
        e.emit_hot_all(&[
            X64Insn::PushReg(Reg::Rcx),
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
            X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
        ]);
        e.jcc_hot(Cond::B, LBL_DISPATCH_PC);
        e.emit_hot_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp_hot(LBL_EPILOGUE);
    }

    // CallReg helper (called via native `call LBL_CALL_REG_HELPER`; tail-jumps to target so
    // callee's `ret` returns directly via hardware RSB to caller!).
    {
        e.define_hot(LBL_CALL_REG_HELPER);
        e.emit_hot(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF));
        e.call_hot(LBL_PUSH_FRAME_HELPER);
        e.emit_hot_all(&[
            X64Insn::Load64(Reg::Rax, Reg::R15, CTX_SLOW_MEM_ADDR_OFF),
            X64Insn::MovImm64(Reg::Rcx, cfg.text_vaddr),
            X64Insn::SubRR64(Reg::Rax, Reg::Rcx),
            X64Insn::ShrImm64(Reg::Rax, 3),
            X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
            X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
        ]);
        e.jcc_hot(Cond::B, LBL_DISPATCH_PC);
        e.emit_hot(X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF));
        e.jmp_hot(LBL_TRAP_CALL_OUTSIDE);
    }

    // Exit helper (expects Rax = exit_pc). Uses native x86-64 `ret` for hardware RSB prediction!
    {
        let pop_lbl = e.fresh_local();
        e.define_hot(LBL_EXIT_HELPER);
        e.emit_hot_all(&[
            X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
            X64Insn::TestRR32(Reg::Rcx, Reg::Rcx),
        ]);
        e.jcc_hot(Cond::Ne, pop_lbl);
        e.emit_hot_all(&[
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, SbpfExitCode::Ok as i32),
        ]);
        e.jmp_hot(LBL_EPILOGUE);

        e.define_hot(pop_lbl);
        e.emit_hot_all(&[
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
            X64Insn::Load64(Reg::Rdx, Reg::Rcx, 32),
            X64Insn::Store64(Reg::Rbp, Reg::Rdx, HOST_R10_RBP_OFF),
            X64Insn::Load64(Reg::Rax, Reg::Rcx, 40),
            X64Insn::Ret,
        ]);
    }
}

// ============================================================================
// Fused Single-Pass Instruction Emitter (0 SbpfOp enum, 0 cold stubs, 0 helper fixups!)
// ============================================================================

#[inline(always)]
fn emit_trap_hot(e: &mut FastEmitter, fault_pc: usize, trap_lbl: u32) {
    e.reserve_hot(16);
    unsafe { e.fast_mov_imm32(Reg::Rax, fault_pc as u32); }
    e.jmp_hot(trap_lbl);
}

#[inline(always)]
fn emit_udiv64(e: &mut FastEmitter, dst: Reg, is_mod: bool) {
    e.reserve_hot(36);
    unsafe {
        e.fast_rr(1, 0x85, Reg::Rcx, Reg::Rcx); // test rcx, rcx
        e.fast_jcc_rel8(Cond::Ne, 5);
    }
    e.call_hot(LBL_TRAP_DIV_ZERO_RIP);
    unsafe {
        e.fast_mov64_rr(Reg::Rax, dst);
        e.fast_rr(0, 0x31, Reg::Rdx, Reg::Rdx); // xor edx, edx
        e.put3(rex(1, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 6, Reg::Rcx.lo3())); // div rcx
        e.fast_mov64_rr(dst, if is_mod { Reg::Rdx } else { Reg::Rax });
    }
}

#[inline(always)]
fn emit_udiv32(e: &mut FastEmitter, dst: Reg, is_mod: bool) {
    e.reserve_hot(36);
    unsafe {
        e.fast_rr(0, 0x85, Reg::Rcx, Reg::Rcx); // test ecx, ecx
        e.fast_jcc_rel8(Cond::Ne, 5);
    }
    e.call_hot(LBL_TRAP_DIV_ZERO_RIP);
    unsafe {
        e.fast_mov32_rr(Reg::Rax, dst);
        e.fast_rr(0, 0x31, Reg::Rdx, Reg::Rdx); // xor edx, edx
        e.put3(rex(0, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 6, Reg::Rcx.lo3())); // div ecx
        e.fast_mov32_rr(dst, if is_mod { Reg::Rdx } else { Reg::Rax });
    }
}

#[inline(always)]
fn emit_sdiv64(e: &mut FastEmitter, dst: Reg, is_mod: bool) {
    e.reserve_hot(72);
    unsafe {
        e.fast_rr(1, 0x85, Reg::Rcx, Reg::Rcx); // test rcx, rcx
        e.fast_jcc_rel8(Cond::Ne, 5);
    }
    e.call_hot(LBL_TRAP_DIV_ZERO_RIP);
    unsafe {
        e.fast_imm32(1, 0x81, 7, Reg::Rcx, -1); // cmp rcx, -1 (4B via 0x83)
        e.fast_jcc_rel8(Cond::Ne, 20); // skip 10 + 3 + 2 + 5 = 20B
        e.fast_mov_imm64(Reg::Rdx, 0x8000_0000_0000_0000); // 10B
        e.fast_rr(1, 0x39, dst, Reg::Rdx); // cmp dst, rdx (3B)
        e.fast_jcc_rel8(Cond::Ne, 5); // 2B
    }
    e.call_hot(LBL_TRAP_DIV_OVERFLOW_RIP); // 5B
    unsafe {
        e.fast_mov64_rr(Reg::Rax, dst);
        e.put2(0x48, 0x99); // cqo
        e.put3(rex(1, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 7, Reg::Rcx.lo3())); // idiv rcx
        e.fast_mov64_rr(dst, if is_mod { Reg::Rdx } else { Reg::Rax });
    }
}

#[inline(always)]
fn emit_sdiv32(e: &mut FastEmitter, dst: Reg, is_mod: bool) {
    e.reserve_hot(64);
    unsafe {
        e.fast_rr(0, 0x85, Reg::Rcx, Reg::Rcx);
        e.fast_jcc_rel8(Cond::Ne, 5);
    }
    e.call_hot(LBL_TRAP_DIV_ZERO_RIP);
    unsafe {
        e.fast_imm32(0, 0x81, 7, Reg::Rcx, -1); // cmp ecx, -1 (4B via 0x83)
        e.fast_jcc_rel8(Cond::Ne, 14); // skip 7 + 2 + 5 = 14B
        e.fast_imm32(0, 0x81, 7, dst, i32::MIN); // cmp dst32, i32::MIN (7B)
        e.fast_jcc_rel8(Cond::Ne, 5); // 2B
    }
    e.call_hot(LBL_TRAP_DIV_OVERFLOW_RIP); // 5B
    unsafe {
        e.fast_mov32_rr(Reg::Rax, dst);
        e.put1(0x99); // cdq
        e.put3(rex(0, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 7, Reg::Rcx.lo3())); // idiv ecx
        e.fast_mov32_rr(dst, if is_mod { Reg::Rdx } else { Reg::Rax });
    }
}

/// Resolve guest register `reg` as a canonical VM value.
/// Since host `Rbp` is reserved as the System V AMD64 frame pointer, sBPF `r10` lives at
/// `[rbp + HOST_R10_RBP_OFF]`. When `reg == 10`, loads it into `tmp` and (when `host_r10`)
/// subtracts `ctx.stack_bias` using `Rdx` as scratch.
#[inline(always)]
unsafe fn emit_read_vm_reg(host_r10: bool, e: &mut FastEmitter, reg: u8, tmp: Reg) -> Reg {
    if reg == 10 {
        if tmp == Reg::Rcx {
            e.rcx_is_host_r10 = false;
        }
        e.fast_load_rbp(MemWidth::B8, tmp, HOST_R10_RBP_OFF);
        if host_r10 {
            // Load64(Rdx, R15, CTX_STACK_BIAS_OFF): 49 8B 97 <disp32>
            e.put3_u32(
                rex(1, Reg::Rdx.hi1(), 0, 1),
                0x8B,
                modrm(2, Reg::Rdx.lo3(), 7),
                CTX_STACK_BIAS_OFF as u32,
            );
            e.fast_rr(1, 0x29, tmp, Reg::Rdx);
        }
        tmp
    } else {
        map_reg(reg)
    }
}

/// Returns `Some(total_rbp_off)` iff `[base_reg + off]` (of width `w`) is statically proven inside
/// the current fixed stack frame `[-stack_frame_size, 0)` (either directly via `r10` OR via a
/// block-local `r10`-derived alias tracked in `e.stack_reg_off`).
#[inline(always)]
fn static_stack_rbp_off(
    cfg: SbpfCompileConfig,
    e: &FastEmitter,
    base_reg: u8,
    off: i16,
    w: MemWidth,
) -> Option<i32> {
    if !use_host_r10(cfg, e.use_stack_fast) || (base_reg as usize) >= 11 {
        return None;
    }
    let base_off = e.stack_reg_off[base_reg as usize];
    if base_off == STACK_OFF_UNKNOWN {
        return None;
    }
    let total = base_off.checked_add(off as i32)?;
    if total >= -(cfg.stack_frame_size as i32) && total.checked_add(w.bytes() as i32)? <= 0 {
        Some(total)
    } else {
        None
    }
}

#[inline(always)]
fn emit_ldx(cfg: SbpfCompileConfig, e: &mut FastEmitter, w: MemWidth, dst: u8, src: u8, off: i16) {
    let xd = map_reg(dst);
    let host_r10 = use_host_r10(cfg, e.use_stack_fast);
    e.reserve_hot(48);
    if let Some(rbp_off) = static_stack_rbp_off(cfg, e, src, off, w) {
        unsafe {
            e.ensure_rcx_host_r10();
            e.fast_load_rcx(w, xd, rbp_off);
        }
        if (dst as usize) < 10 {
            e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
        }
        if let Some((cbase, _, _, _)) = e.last_mem_rax {
            if cbase == dst {
                e.last_mem_rax = None;
            }
        }
        return;
    }
    if e.loop_fast_bias_in_rdx {
        let hit = matches!(e.last_mem_rax, Some((cb, co, cw, _)) if cb == src && co == off && (w.bytes() as u8) <= cw);
        unsafe {
            if !hit {
                e.fast_mov64_rr(Reg::Rax, map_reg(src));
                if off != 0 {
                    e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
                }
                e.fast_rr(1, 0x01, Reg::Rax, Reg::Rdx); // rax = vm_addr + host_bias (Rdx)
            }
            e.fast_load_rax(w, xd, 0);
        }
        if (dst as usize) < 10 {
            e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
        }
        e.last_mem_rax = if dst == src {
            None
        } else if hit {
            e.last_mem_rax
        } else {
            Some((src, off, w.bytes() as u8, true))
        };
        return;
    }
    if let Some((cb, co, cw, _)) = e.last_mem_rax {
        if cb == src && co == off && (w.bytes() as u8) <= cw {
            unsafe {
                e.fast_load_rax(w, xd, 0);
            }
            if (dst as usize) < 10 {
                e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
            }
            if dst == src {
                e.last_mem_rax = None;
            }
            return;
        }
    }
    unsafe {
        let base_xr = emit_read_vm_reg(host_r10, e, src, Reg::Rax);
        if base_xr != Reg::Rax {
            e.fast_mov64_rr(Reg::Rax, base_xr);
        }
        if off != 0 {
            e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
        }
    }
    e.call_hot(mem_resolve_lbl(w, false));
    e.rcx_is_host_r10 = false;
    unsafe {
        e.fast_load_rax(w, xd, 0);
    }
    if (dst as usize) < 10 {
        e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
    }
    e.last_mem_rax = if dst == src {
        None
    } else {
        Some((src, off, w.bytes() as u8, false))
    };
}

#[inline(always)]
fn emit_stx(cfg: SbpfCompileConfig, e: &mut FastEmitter, w: MemWidth, dst: u8, src: u8, off: i16) {
    let host_r10 = use_host_r10(cfg, e.use_stack_fast);
    e.reserve_hot(64);
    if let Some(rbp_off) = static_stack_rbp_off(cfg, e, dst, off, w) {
        unsafe {
            let xs = if src == 10 {
                e.last_mem_rax = None;
                emit_read_vm_reg(host_r10, e, src, Reg::Rax)
            } else {
                map_reg(src)
            };
            e.ensure_rcx_host_r10();
            e.fast_store_rcx(w, xs, rbp_off);
        }
        return;
    }
    if e.loop_fast_bias_in_rdx {
        let hit = matches!(e.last_mem_rax, Some((cb, co, cw, _)) if cb == dst && co == off && (w.bytes() as u8) <= cw);
        unsafe {
            if !hit {
                e.fast_mov64_rr(Reg::Rax, map_reg(dst));
                if off != 0 {
                    e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
                }
                e.fast_rr(1, 0x01, Reg::Rax, Reg::Rdx);
            }
            e.fast_store_rax(w, map_reg(src), 0);
        }
        if !hit {
            e.last_mem_rax = Some((dst, off, w.bytes() as u8, true));
        }
        return;
    }
    if let Some((cb, co, cw, cwritable)) = e.last_mem_rax {
        if cb == dst && co == off && (w.bytes() as u8) <= cw {
            if !cwritable {
                unsafe {
                    e.fast_rr(1, 0x85, Reg::Rdx, Reg::Rdx); // test rdx, rdx (write_len > 0?)
                    let jnz_pos = e.hot.len();
                    e.fast_jcc_rel8(Cond::Ne, 0);
                    let after_jnz = e.hot.len();
                    let base_xr = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                    if base_xr != Reg::Rax {
                        e.fast_mov64_rr(Reg::Rax, base_xr);
                    }
                    if off != 0 {
                        e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
                    }
                    e.call_hot(mem_resolve_lbl(w, true));
                    e.rcx_is_host_r10 = false;
                    let skip = (e.hot.len() - after_jnz) as i8;
                    e.hot[jnz_pos + 1] = skip as u8;
                }
            }
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_store_rax(w, xs, 0);
            }
            let new_w = if cwritable { cw } else { w.bytes() as u8 };
            e.last_mem_rax = Some((dst, off, new_w, true));
            return;
        }
    }
    unsafe {
        let base_xr = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
        if base_xr != Reg::Rax {
            e.fast_mov64_rr(Reg::Rax, base_xr);
        }
        if off != 0 {
            e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
        }
    }
    e.call_hot(mem_resolve_lbl(w, true));
    e.rcx_is_host_r10 = false;
    unsafe {
        let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
        e.fast_store_rax(w, xs, 0);
    }
    e.last_mem_rax = Some((dst, off, w.bytes() as u8, true));
}

#[inline(always)]
fn emit_stimm(cfg: SbpfCompileConfig, e: &mut FastEmitter, w: MemWidth, dst: u8, off: i16, imm: i32) {
    let host_r10 = use_host_r10(cfg, e.use_stack_fast);
    e.reserve_hot(64);
    if let Some(rbp_off) = static_stack_rbp_off(cfg, e, dst, off, w) {
        unsafe {
            e.ensure_rcx_host_r10();
            e.fast_store_imm_rcx(w, rbp_off, imm);
        }
        return;
    }
    if e.loop_fast_bias_in_rdx {
        let hit = matches!(e.last_mem_rax, Some((cb, co, cw, _)) if cb == dst && co == off && (w.bytes() as u8) <= cw);
        unsafe {
            if !hit {
                e.fast_mov64_rr(Reg::Rax, map_reg(dst));
                if off != 0 {
                    e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
                }
                e.fast_rr(1, 0x01, Reg::Rax, Reg::Rdx);
            }
            e.rcx_is_host_r10 = false;
            e.fast_store_imm_rax(w, 0, imm);
        }
        if !hit {
            e.last_mem_rax = Some((dst, off, w.bytes() as u8, true));
        }
        return;
    }
    if let Some((cb, co, cw, cwritable)) = e.last_mem_rax {
        if cb == dst && co == off && (w.bytes() as u8) <= cw {
            if !cwritable {
                unsafe {
                    e.fast_rr(1, 0x85, Reg::Rdx, Reg::Rdx);
                    let jnz_pos = e.hot.len();
                    e.fast_jcc_rel8(Cond::Ne, 0);
                    let after_jnz = e.hot.len();
                    let base_xr = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                    if base_xr != Reg::Rax {
                        e.fast_mov64_rr(Reg::Rax, base_xr);
                    }
                    if off != 0 {
                        e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
                    }
                    e.call_hot(mem_resolve_lbl(w, true));
                    let skip = (e.hot.len() - after_jnz) as i8;
                    e.hot[jnz_pos + 1] = skip as u8;
                }
            }
            e.rcx_is_host_r10 = false;
            unsafe {
                e.fast_store_imm_rax(w, 0, imm);
            }
            let new_w = if cwritable { cw } else { w.bytes() as u8 };
            e.last_mem_rax = Some((dst, off, new_w, true));
            return;
        }
    }
    unsafe {
        let base_xr = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
        if base_xr != Reg::Rax {
            e.fast_mov64_rr(Reg::Rax, base_xr);
        }
        if off != 0 {
            e.fast_imm32(1, 0x81, 0, Reg::Rax, off as i32);
        }
    }
    e.call_hot(mem_resolve_lbl(w, true));
    e.rcx_is_host_r10 = false;
    unsafe {
        e.fast_store_imm_rax(w, 0, imm);
    }
    e.last_mem_rax = Some((dst, off, w.bytes() as u8, true));
}

/// Emit a compact 8-11B cold dispatch stub (`mov eax, target_pc; jmp LBL_DISPATCH_PC`).
#[inline(always)]
fn emit_cold_dispatch_stub(e: &mut FastEmitter, target_pc: usize) -> u32 {
    let cold_off = e.cold.len() as u32;
    let imm = target_pc as u32;
    if imm == 0 {
        e.cold.extend_from_slice(&[0x40, 0x31, 0xC0]); // xor eax, eax (3B)
    } else {
        let b = imm.to_le_bytes();
        e.cold.extend_from_slice(&[0x40, 0xB8, b[0], b[1], b[2], b[3]]); // mov eax, imm32 (6B)
    }
    e.jmp_cold(LBL_DISPATCH_PC);
    cold_off
}

/// Emit a cold `Continue(target_pc)` exit stub for an out-of-bounds lazy edge.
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

/// O(1) lazy edge emitter (`op_kind`: 0 = `jmp`, 1 = `call`, 2 = `jcc(cc_opc)`).
///
/// - Intra-batch backward edge: resolved in-place immediately (0 fixup pushes!).
/// - Intra-batch forward edge: pushes `(patch_off, tgt_idx)` directly (0 `binary_search` in Pass 3!).
/// - Already-compiled cross-batch edge: resolved in-place against `lazy_batch_rx_base` (0 `self_patches`!).
/// - Uncompiled edge: emits 10B cold dispatch stub + registers intrusive bit-31 pending backpatch!
#[inline(always)]
fn emit_lazy_edge_hot(e: &mut FastEmitter, op_kind: u8, cc_opc: u8, t: usize) {
    let tag = if !e.lazy_seen_gen.is_null() {
        unsafe { *e.lazy_seen_gen.add(t) }
    } else {
        0
    };
    if (tag & !0xFF) == e.lazy_gen_tag && (tag & 0xFF) != 0 {
        let tgt_idx = ((tag & 0xFF) - 1) as usize;
        e.reserve_hot(8);
        let patch_off = (e.hot.len() + if op_kind == 2 { 2 } else { 1 }) as u32;
        if tgt_idx <= e.lazy_cur_leader_idx {
            let tgt_hot_off = unsafe { *e.lazy_block_hot_offs.add(tgt_idx) };
            let rel = (tgt_hot_off as i64 - (patch_off as i64 + 4)) as i32;
            unsafe {
                match op_kind {
                    0 => e.put1_u32(0xE9, rel as u32),
                    1 => e.put1_u32(0xE8, rel as u32),
                    _ => e.put2_u32(0x0F, cc_opc, rel as u32),
                }
            }
        } else {
            unsafe {
                match op_kind {
                    0 => e.put1_u32(0xE9, 0),
                    1 => e.put1_u32(0xE8, 0),
                    _ => e.put2_u32(0x0F, cc_opc, 0),
                }
            }
            e.lazy_batch_internal_edges.push((patch_off, tgt_idx));
        }
        return;
    }
    if !e.lazy_existing_pc_offsets.is_null() {
        let existing_off = unsafe { *e.lazy_existing_pc_offsets.add(t) };
        if (existing_off as i32) > 0 {
            e.reserve_hot(8);
            let patch_off = (e.hot.len() + if op_kind == 2 { 2 } else { 1 }) as u32;
            let tgt_rx = e.lazy_arena_rx_base + (existing_off as u64);
            let next_ip = e.lazy_batch_rx_base + (patch_off as u64) + 4;
            let rel = ((tgt_rx as i64) - (next_ip as i64)) as i32;
            unsafe {
                match op_kind {
                    0 => e.put1_u32(0xE9, rel as u32),
                    1 => e.put1_u32(0xE8, rel as u32),
                    _ => e.put2_u32(0x0F, cc_opc, rel as u32),
                }
            }
            return;
        }
    }
    if op_kind == 0 && !e.lazy_dual_patch {
        e.reserve_hot(16);
        unsafe {
            e.fast_mov_imm32(Reg::Rax, t as u32);
        }
        e.jmp_hot(LBL_DISPATCH_PC);
        return;
    }
    let cold_off = emit_cold_dispatch_stub(e, t);
    e.reserve_hot(8);
    let patch_off = (e.hot.len() + if op_kind == 2 { 2 } else { 1 }) as u32;
    unsafe {
        match op_kind {
            0 => e.put1_u32(0xE9, 0),
            1 => e.put1_u32(0xE8, 0),
            _ => e.put2_u32(0x0F, cc_opc, 0),
        }
    }
    e.fixups_hot_to_cold.push((patch_off, cold_off));
    if e.lazy_dual_patch {
        e.lazy_batch_pending_edges.push((patch_off, t));
    }
}

#[inline(always)]
fn emit_transfer(e: &mut FastEmitter, target_pc: isize, fallthrough_pc: Option<usize>) {
    if e.lazy_batch_mode {
        if target_pc >= 0 && (target_pc as usize) < e.num_slots {
            let t = target_pc as usize;
            if fallthrough_pc == Some(t) {
                return;
            }
            emit_lazy_edge_hot(e, 0, 0, t);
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

/// Emit a native hardware-RSB `call rel32` to internal sBPF callee `target_pc`, followed by
/// return continuation `return_pc` (0 bytes if `fallthrough_pc == Some(return_pc)`!).
#[inline(always)]
fn emit_native_call(
    e: &mut FastEmitter,
    target_pc: usize,
    return_pc: usize,
    fallthrough_pc: Option<usize>,
) {
    if e.lazy_batch_mode {
        emit_lazy_edge_hot(e, 1, 0, target_pc);
        emit_transfer(e, return_pc as isize, fallthrough_pc);
        return;
    }
    if e.eager {
        e.call_hot(LBL_BLOCK_BASE + (target_pc as u32));
        emit_transfer(e, return_pc as isize, fallthrough_pc);
    } else {
        emit_transfer(e, target_pc as isize, None);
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
        // Branch inversion: when Ball-Larus skipped the cold fallthrough arm and placed `target_pc`
        // immediately next (`fallthrough_pc == Some(target_pc)`), invert `jcc` so the 99% hot
        // path becomes a 0-byte straight-line fallthrough (saves 5B `jmp` + 1 taken branch!).
        if target_pc >= 0
            && fallthrough_pc == Some(target_pc as usize)
            && Some(next_pc) != fallthrough_pc
        {
            let inv_cc = xcc.invert();
            if next_pc < e.num_slots {
                emit_lazy_edge_hot(e, 2, inv_cc.opcode(), next_pc);
            } else {
                let cold_off = emit_cold_continue_stub(e, next_pc as isize);
                e.jcc_hot_to_cold_off(inv_cc, cold_off);
            }
            return;
        }
        if target_pc >= 0 && (target_pc as usize) < e.num_slots {
            emit_lazy_edge_hot(e, 2, xcc.opcode(), target_pc as usize);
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

/// Fused decode + emit of a single sBPF instruction at `pc`.
/// Returns `(slots_consumed, is_terminator)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_sbpf_insn(
    cfg: SbpfCompileConfig,
    text: &[u8],
    num_slots: usize,
    pc: usize,
    fallthrough_pc: Option<usize>,
    resolve_syscall: &dyn Fn(u32) -> Option<u64>,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
    sym_cache: Option<&mut [SymCacheEntry; 256]>,
    e: &mut FastEmitter,
) -> (usize, bool) {
    let ver = cfg.version;
    let off = pc * 8;
    let raw = unsafe { std::ptr::read_unaligned(text.as_ptr().add(off) as *const u64).to_le() };
    let opc = raw as u8;
    let regs = (raw >> 8) as u8;
    let dst = regs & 0x0F;
    let src = regs >> 4;
    let o16 = (raw >> 16) as i16;
    let imm_u = (raw >> 32) as u32;
    let imm_s = imm_u as i32;

    e.reserve_hot(72);
    let need_sext = !ver.explicit_sign_ext();
    let host_r10 = use_host_r10(cfg, e.use_stack_fast);

    // 1-load LUT maintenance of per-block `r10`-alias offsets (`stack_reg_off`),
    // same-address RMW host-pointer CSE (`last_mem_rax`), and cached `host_r10` (`rcx_is_host_r10`).
    let (alias_kind, mem_kind, rcx_kind) = if ver.move_mem_classes() {
        (
            STACK_ALIAS_V2_LUT[opc as usize],
            MEM_RAX_PRESERVE_V2_LUT[opc as usize],
            RCX_PRESERVE_V2_LUT[opc as usize],
        )
    } else {
        (
            STACK_ALIAS_V0_LUT[opc as usize],
            MEM_RAX_PRESERVE_V0_LUT[opc as usize],
            RCX_PRESERVE_V0_LUT[opc as usize],
        )
    };
    if alias_kind == 0 && (dst as usize) < 10 {
        e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
    }
    if mem_kind == 0 {
        e.last_mem_rax = None;
    } else if mem_kind == 1 {
        if (ver.swap_sub_imm() && (opc == 0x17 || opc == 0x14))
            || (host_r10 && src == 10 && opc != 0x18 && (opc & 0x08) != 0)
            || matches!(e.last_mem_rax, Some((cb, _, _, _)) if cb == dst)
        {
            e.last_mem_rax = None;
        }
    }
    if rcx_kind == 0
        || (rcx_kind == 1 && src == 10 && opc != 0x18 && opc != 0xbf && (opc & 0x08) != 0)
    {
        e.rcx_is_host_r10 = false;
    }

    match opc {
        // ---- LDDW (2 slots) ----
        0x18 if !ver.disable_lddw() => {
            if pc + 1 >= num_slots {
                emit_trap_hot(e, pc, LBL_TRAP_UNSUPPORTED);
                return (1, true);
            }
            let raw2 = unsafe {
                std::ptr::read_unaligned(text.as_ptr().add(off + 8) as *const u64).to_le()
            };
            let full = (imm_u as u64) | (((raw2 >> 32) as u64) << 32);
            unsafe { e.fast_mov_imm64(map_reg(dst), full); }
            (2, false)
        }

        // ---- Classic LDX / STX / ST_IMM (V0..V1) ----
        0x71 if !ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B1, dst, src, o16); (1, false) }
        0x69 if !ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B2, dst, src, o16); (1, false) }
        0x61 if !ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B4, dst, src, o16); (1, false) }
        0x79 if !ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B8, dst, src, o16); (1, false) }
        0x73 if !ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B1, dst, src, o16); (1, false) }
        0x6b if !ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B2, dst, src, o16); (1, false) }
        0x63 if !ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B4, dst, src, o16); (1, false) }
        0x7b if !ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B8, dst, src, o16); (1, false) }
        0x72 if !ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B1, dst, o16, imm_s); (1, false) }
        0x6a if !ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B2, dst, o16, imm_s); (1, false) }
        0x62 if !ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B4, dst, o16, imm_s); (1, false) }
        0x7a if !ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B8, dst, o16, imm_s); (1, false) }

        // ---- ALU64 REG (hottest opcodes!) + V2 moved STX ----
        0xbf => {
            if dst != src {
                let xd = map_reg(dst);
                unsafe {
                    if src == 10 {
                        // Load guest `r10` from `[rbp + HOST_R10_RBP_OFF]` (subtracting
                        // `ctx.stack_bias` when `host_r10` is active to materialize canonical
                        // VM `r10` into `xd`), while recording `stack_reg_off[dst] = 0`!
                        e.fast_load_rbp(MemWidth::B8, xd, HOST_R10_RBP_OFF);
                        if host_r10 {
                            e.put3_u32(
                                rex(1, Reg::Rdx.hi1(), 0, 1),
                                0x8B,
                                modrm(2, Reg::Rdx.lo3(), 7),
                                CTX_STACK_BIAS_OFF as u32,
                            );
                            e.fast_rr(1, 0x29, xd, Reg::Rdx);
                        }
                    } else {
                        e.fast_mov64_rr(xd, map_reg(src));
                    }
                }
                if (dst as usize) < 10 {
                    e.stack_reg_off[dst as usize] = if (src as usize) < 11 {
                        e.stack_reg_off[src as usize]
                    } else {
                        STACK_OFF_UNKNOWN
                    };
                }
            }
            (1, false)
        }
        0x0f => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(1, 0x01, map_reg(dst), xs);
            }
            (1, false)
        }
        0x1f => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(1, 0x29, map_reg(dst), xs);
            }
            (1, false)
        }
        0x2f if ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B1, dst, src, o16); (1, false) }
        0x2f if !ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.put4(rex(1, xd.hi1(), 0, xs.hi1()), 0x0F, 0xAF, modrm(3, xd.lo3(), xs.lo3()));
            }
            (1, false)
        }
        0x3f if ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B2, dst, src, o16); (1, false) }
        0x3f if !ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_udiv64(e, map_reg(dst), false);
            (1, false)
        }
        0x4f => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(1, 0x09, map_reg(dst), xs);
            }
            (1, false)
        }
        0x5f => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(1, 0x21, map_reg(dst), xs);
            }
            (1, false)
        }
        0x6f => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
                e.put3(rex(1, 0, 0, xd.hi1()), 0xD3, modrm(3, 4, xd.lo3()));
            }
            (1, false)
        }
        0x7f => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
                e.put3(rex(1, 0, 0, xd.hi1()), 0xD3, modrm(3, 5, xd.lo3()));
            }
            (1, false)
        }
        0x8f if ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B4, dst, src, o16); (1, false) }
        0x9f if ver.move_mem_classes() => { emit_stx(cfg, e, MemWidth::B8, dst, src, o16); (1, false) }
        0x9f if !ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_udiv64(e, map_reg(dst), true);
            (1, false)
        }
        0xaf => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(1, 0x31, map_reg(dst), xs);
            }
            (1, false)
        }
        0xcf => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
                e.put3(rex(1, 0, 0, xd.hi1()), 0xD3, modrm(3, 7, xd.lo3()));
            }
            (1, false)
        }

        // ---- ALU64 IMM + V2 moved ST_IMM ----
        0xb7 => { unsafe { e.fast_mov_imm64(map_reg(dst), sext32_to_64(imm_s)); } (1, false) }
        0x07 => {
            if imm_s != 0 {
                if dst == 10 {
                    // sBPF v3/v4 manual stack frame bump (`add64 r10, imm`) updates `[rbp - 48]`
                    // without ever clobbering the host frame pointer `rbp`!
                    unsafe {
                        e.fast_load_rbp(MemWidth::B8, Reg::Rcx, HOST_R10_RBP_OFF);
                        e.fast_imm32(1, 0x81, 0, Reg::Rcx, imm_s);
                        e.fast_store_rbp(MemWidth::B8, Reg::Rcx, HOST_R10_RBP_OFF);
                    }
                    e.rcx_is_host_r10 = host_r10;
                    for s in &mut e.stack_reg_off[..10] {
                        *s = STACK_OFF_UNKNOWN;
                    }
                } else {
                    unsafe { e.fast_imm32(1, 0x81, 0, map_reg(dst), imm_s); }
                    if (dst as usize) < 10 && e.stack_reg_off[dst as usize] != STACK_OFF_UNKNOWN {
                        e.stack_reg_off[dst as usize] = e.stack_reg_off[dst as usize]
                            .checked_add(imm_s)
                            .unwrap_or(STACK_OFF_UNKNOWN);
                    }
                }
            }
            (1, false)
        }
        0x17 => {
            let xd = map_reg(dst);
            unsafe {
                if ver.swap_sub_imm() {
                    e.fast_mov_imm64(Reg::Rax, sext32_to_64(imm_s));
                    e.fast_rr(1, 0x29, Reg::Rax, xd);
                    e.fast_mov64_rr(xd, Reg::Rax);
                    if (dst as usize) < 10 {
                        e.stack_reg_off[dst as usize] = STACK_OFF_UNKNOWN;
                    }
                } else if imm_s != 0 {
                    e.fast_imm32(1, 0x81, 5, xd, imm_s);
                    if (dst as usize) < 10 && e.stack_reg_off[dst as usize] != STACK_OFF_UNKNOWN {
                        e.stack_reg_off[dst as usize] = e.stack_reg_off[dst as usize]
                            .checked_sub(imm_s)
                            .unwrap_or(STACK_OFF_UNKNOWN);
                    }
                }
            }
            (1, false)
        }
        0x27 if ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B1, dst, o16, imm_s); (1, false) }
        0x27 if !ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov_imm64(Reg::Rax, sext32_to_64(imm_s));
                e.put4(rex(1, xd.hi1(), 0, 0), 0x0F, 0xAF, modrm(3, xd.lo3(), 0));
            }
            (1, false)
        }
        0x37 if ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B2, dst, o16, imm_s); (1, false) }
        0x37 if !ver.enable_pqr() => {
            let d = if ver.enable_pqr() { zext32(sext32_to_64(imm_s)) } else { sext32_to_64(imm_s) };
            unsafe { e.fast_mov_imm64(Reg::Rcx, d); }
            emit_udiv64(e, map_reg(dst), false);
            (1, false)
        }
        0x47 => {
            if imm_s != 0 {
                unsafe { e.fast_imm32(1, 0x81, 1, map_reg(dst), imm_s); }
            }
            (1, false)
        }
        0x57 => {
            if imm_s == 0 {
                let xd = map_reg(dst);
                unsafe { e.fast_rr(0, 0x31, xd, xd); }
            } else if imm_s != -1 {
                unsafe { e.fast_imm32(1, 0x81, 4, map_reg(dst), imm_s); }
            }
            (1, false)
        }
        0x67 => {
            let sh = (imm_u & 63) as u8;
            if sh != 0 {
                let xd = map_reg(dst);
                unsafe { e.put4(rex(1, 0, 0, xd.hi1()), 0xC1, modrm(3, 4, xd.lo3()), sh); }
            }
            (1, false)
        }
        0x77 => {
            let sh = (imm_u & 63) as u8;
            if sh != 0 {
                let xd = map_reg(dst);
                unsafe { e.put4(rex(1, 0, 0, xd.hi1()), 0xC1, modrm(3, 5, xd.lo3()), sh); }
            }
            (1, false)
        }
        0x87 if ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B4, dst, o16, imm_s); (1, false) }
        0x87 if !ver.disable_neg() => {
            let xd = map_reg(dst);
            unsafe { e.put3(rex(1, 0, 0, xd.hi1()), 0xF7, modrm(3, 3, xd.lo3())); }
            (1, false)
        }
        0x97 if ver.move_mem_classes() => { emit_stimm(cfg, e, MemWidth::B8, dst, o16, imm_s); (1, false) }
        0x97 if !ver.enable_pqr() => {
            let d = if ver.enable_pqr() { zext32(sext32_to_64(imm_s)) } else { sext32_to_64(imm_s) };
            unsafe { e.fast_mov_imm64(Reg::Rcx, d); }
            emit_udiv64(e, map_reg(dst), true);
            (1, false)
        }
        0xa7 => {
            if imm_s != 0 {
                unsafe { e.fast_imm32(1, 0x81, 6, map_reg(dst), imm_s); }
            }
            (1, false)
        }
        0xc7 => {
            let sh = (imm_u & 63) as u8;
            if sh != 0 {
                let xd = map_reg(dst);
                unsafe { e.put4(rex(1, 0, 0, xd.hi1()), 0xC1, modrm(3, 7, xd.lo3()), sh); }
            }
            (1, false)
        }
        0xf7 if ver.disable_lddw() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov_imm64(Reg::Rax, (imm_u as u64) << 32);
                e.fast_rr(1, 0x09, xd, Reg::Rax);
            }
            (1, false)
        }

        // ---- ALU32 IMM ----
        0xb4 => { unsafe { e.fast_mov_imm32(map_reg(dst), imm_u); } (1, false) }
        0x04 => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_imm32(0, 0x81, 0, xd, imm_s);
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x14 => {
            let xd = map_reg(dst);
            unsafe {
                if ver.swap_sub_imm() {
                    e.fast_mov_imm32(Reg::Rax, imm_u);
                    e.fast_rr(0, 0x29, Reg::Rax, xd);
                    e.fast_mov32_rr(xd, Reg::Rax);
                } else {
                    e.fast_imm32(0, 0x81, 5, xd, imm_s);
                }
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x24 if !ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov_imm32(Reg::Rax, imm_u);
                e.put4(rex(0, xd.hi1(), 0, 0), 0x0F, 0xAF, modrm(3, xd.lo3(), 0));
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x34 if !ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_udiv32(e, map_reg(dst), false);
            (1, false)
        }
        0x44 => { unsafe { e.fast_imm32(0, 0x81, 1, map_reg(dst), imm_s); } (1, false) }
        0x54 => { unsafe { e.fast_imm32(0, 0x81, 4, map_reg(dst), imm_s); } (1, false) }
        0x64 => {
            let xd = map_reg(dst);
            unsafe { e.put4(rex(0, 0, 0, xd.hi1()), 0xC1, modrm(3, 4, xd.lo3()), (imm_u & 31) as u8); }
            (1, false)
        }
        0x74 => {
            let xd = map_reg(dst);
            unsafe { e.put4(rex(0, 0, 0, xd.hi1()), 0xC1, modrm(3, 5, xd.lo3()), (imm_u & 31) as u8); }
            (1, false)
        }
        0x84 if !ver.disable_neg() => {
            let xd = map_reg(dst);
            unsafe { e.put3(rex(0, 0, 0, xd.hi1()), 0xF7, modrm(3, 3, xd.lo3())); }
            (1, false)
        }
        0x94 if !ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_udiv32(e, map_reg(dst), true);
            (1, false)
        }
        0xa4 => { unsafe { e.fast_imm32(0, 0x81, 6, map_reg(dst), imm_s); } (1, false) }
        0xc4 => {
            let xd = map_reg(dst);
            unsafe { e.put4(rex(0, 0, 0, xd.hi1()), 0xC1, modrm(3, 7, xd.lo3()), (imm_u & 31) as u8); }
            (1, false)
        }

        // ---- ALU32 REG + V2 moved LDX ----
        0xbc => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if ver.explicit_sign_ext() {
                    e.fast_movsx64_32(xd, xs);
                } else {
                    e.fast_mov32_rr(xd, xs);
                }
            }
            (1, false)
        }
        0x0c => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(0, 0x01, xd, xs);
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x1c => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(0, 0x29, xd, xs);
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x2c if ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B1, dst, src, o16); (1, false) }
        0x2c if !ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.put4(rex(0, xd.hi1(), 0, xs.hi1()), 0x0F, 0xAF, modrm(3, xd.lo3(), xs.lo3()));
                if need_sext { e.fast_movsx64_32(xd, xd); }
            }
            (1, false)
        }
        0x3c if ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B2, dst, src, o16); (1, false) }
        0x3c if !ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_udiv32(e, map_reg(dst), false);
            (1, false)
        }
        0x4c => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(0, 0x09, map_reg(dst), xs);
            }
            (1, false)
        }
        0x5c => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(0, 0x21, map_reg(dst), xs);
            }
            (1, false)
        }
        0x6c => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
                e.put3(rex(0, 0, 0, xd.hi1()), 0xD3, modrm(3, 4, xd.lo3()));
            }
            (1, false)
        }
        0x7c => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
                e.put3(rex(0, 0, 0, xd.hi1()), 0xD3, modrm(3, 5, xd.lo3()));
            }
            (1, false)
        }
        0x8c if ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B4, dst, src, o16); (1, false) }
        0x9c if ver.move_mem_classes() => { emit_ldx(cfg, e, MemWidth::B8, dst, src, o16); (1, false) }
        0x9c if !ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_udiv32(e, map_reg(dst), true);
            (1, false)
        }
        0xac => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_rr(0, 0x31, map_reg(dst), xs);
            }
            (1, false)
        }
        0xcc => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
                e.put3(rex(0, 0, 0, xd.hi1()), 0xD3, modrm(3, 7, xd.lo3()));
            }
            (1, false)
        }

        // ---- Endianness ----
        0xd4 if !ver.disable_le() => {
            let xd = map_reg(dst);
            match imm_u {
                16 => { unsafe { e.fast_imm32(1, 0x81, 4, xd, 0xFFFF); } (1, false) }
                32 => { unsafe { e.fast_mov32_rr(xd, xd); } (1, false) }
                64 => (1, false),
                _ => { emit_trap_hot(e, pc, LBL_TRAP_INVALID); (1, true) }
            }
        }
        0xdc => {
            let xd = map_reg(dst);
            match imm_u {
                16 => {
                    unsafe {
                        e.fast_imm32(1, 0x81, 4, xd, 0xFFFF);
                        e.put5(0x66, rex(0, 0, 0, xd.hi1()), 0xC1, modrm(3, 0, xd.lo3()), 8);
                    }
                    (1, false)
                }
                32 => { unsafe { e.put3(rex(0, 0, 0, xd.hi1()), 0x0F, 0xC8 + xd.lo3()); } (1, false) }
                64 => { unsafe { e.put3(rex(1, 0, 0, xd.hi1()), 0x0F, 0xC8 + xd.lo3()); } (1, false) }
                _ => { emit_trap_hot(e, pc, LBL_TRAP_INVALID); (1, true) }
            }
        }

        // ---- V2 PQR & V3/V4 JMP32 ----
        0x16 | 0x26 | 0x36 | 0x46 | 0x56 | 0x66 | 0x76 | 0xa6 | 0xb6 | 0xc6 | 0xd6
            if ver.enable_jmp32() =>
        {
            let cond = match opc {
                0x16 => JmpCond::Eq,
                0x26 => JmpCond::Gt,
                0x36 => JmpCond::Ge,
                0x46 => JmpCond::Set,
                0x56 => JmpCond::Ne,
                0x66 => JmpCond::Sgt,
                0x76 => JmpCond::Sge,
                0xa6 => JmpCond::Lt,
                0xb6 => JmpCond::Le,
                0xc6 => JmpCond::Slt,
                _ => JmpCond::Sle,
            };
            unsafe {
                let xd = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                if opc == 0x46 {
                    e.fast_imm32(0, 0xF7, 0, xd, imm_s);
                } else {
                    e.fast_imm32(0, 0x81, 7, xd, imm_s);
                }
            }
            emit_jcc(e, cond, (pc as isize) + 1 + (o16 as isize), pc + 1, fallthrough_pc);
            (1, true)
        }
        0x1e | 0x2e | 0x3e | 0x4e | 0x5e | 0x6e | 0x7e | 0xae | 0xbe | 0xce | 0xde
            if ver.enable_jmp32() =>
        {
            let cond = match opc {
                0x1e => JmpCond::Eq,
                0x2e => JmpCond::Gt,
                0x3e => JmpCond::Ge,
                0x4e => JmpCond::Set,
                0x5e => JmpCond::Ne,
                0x6e => JmpCond::Sgt,
                0x7e => JmpCond::Sge,
                0xae => JmpCond::Lt,
                0xbe => JmpCond::Le,
                0xce => JmpCond::Slt,
                _ => JmpCond::Sle,
            };
            unsafe {
                let xd = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if opc == 0x4e {
                    e.fast_rr(0, 0x85, xd, xs);
                } else {
                    e.fast_rr(0, 0x39, xd, xs);
                }
            }
            emit_jcc(e, cond, (pc as isize) + 1 + (o16 as isize), pc + 1, fallthrough_pc);
            (1, true)
        }
        // PQR ops (when `!enable_jmp32()` and `enable_pqr()`)
        0x86 if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov_imm32(Reg::Rax, imm_u);
                e.put4(rex(0, xd.hi1(), 0, 0), 0x0F, 0xAF, modrm(3, xd.lo3(), 0));
            }
            (1, false)
        }
        0x8e if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.put4(rex(0, xd.hi1(), 0, xs.hi1()), 0x0F, 0xAF, modrm(3, xd.lo3(), xs.lo3()));
            }
            (1, false)
        }
        0x96 if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov_imm64(Reg::Rax, sext32_to_64(imm_s));
                e.put4(rex(1, xd.hi1(), 0, 0), 0x0F, 0xAF, modrm(3, xd.lo3(), 0));
            }
            (1, false)
        }
        0x9e if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.put4(rex(1, xd.hi1(), 0, xs.hi1()), 0x0F, 0xAF, modrm(3, xd.lo3(), xs.lo3()));
            }
            (1, false)
        }
        0x36 if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov64_rr(Reg::Rax, xd);
                e.fast_mov_imm32(Reg::Rcx, imm_u);
                e.put3(rex(1, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 4, Reg::Rcx.lo3()));
                e.fast_mov64_rr(xd, Reg::Rdx);
            }
            (1, false)
        }
        0x3e if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov64_rr(Reg::Rax, xd);
                e.put3(rex(1, 0, 0, xs.hi1()), 0xF7, modrm(3, 4, xs.lo3()));
                e.fast_mov64_rr(xd, Reg::Rdx);
            }
            (1, false)
        }
        0x46 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_udiv32(e, map_reg(dst), false);
            (1, false)
        }
        0x4e if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_udiv32(e, map_reg(dst), false);
            (1, false)
        }
        0x56 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm64(Reg::Rcx, zext32(sext32_to_64(imm_s))); }
            emit_udiv64(e, map_reg(dst), false);
            (1, false)
        }
        0x5e if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_udiv64(e, map_reg(dst), false);
            (1, false)
        }
        0x66 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_udiv32(e, map_reg(dst), true);
            (1, false)
        }
        0x6e if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_udiv32(e, map_reg(dst), true);
            (1, false)
        }
        0x76 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm64(Reg::Rcx, zext32(sext32_to_64(imm_s))); }
            emit_udiv64(e, map_reg(dst), true);
            (1, false)
        }
        0x7e if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_udiv64(e, map_reg(dst), true);
            (1, false)
        }
        0xb6 if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                e.fast_mov64_rr(Reg::Rax, xd);
                e.fast_mov_imm64(Reg::Rcx, sext32_to_64(imm_s));
                e.put3(rex(1, 0, 0, Reg::Rcx.hi1()), 0xF7, modrm(3, 5, Reg::Rcx.lo3()));
                e.fast_mov64_rr(xd, Reg::Rdx);
            }
            (1, false)
        }
        0xbe if ver.enable_pqr() => {
            let xd = map_reg(dst);
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov64_rr(Reg::Rax, xd);
                e.put3(rex(1, 0, 0, xs.hi1()), 0xF7, modrm(3, 5, xs.lo3()));
                e.fast_mov64_rr(xd, Reg::Rdx);
            }
            (1, false)
        }
        0xc6 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_sdiv32(e, map_reg(dst), false);
            (1, false)
        }
        0xce if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_sdiv32(e, map_reg(dst), false);
            (1, false)
        }
        0xd6 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm64(Reg::Rcx, sext32_to_64(imm_s)); }
            emit_sdiv64(e, map_reg(dst), false);
            (1, false)
        }
        0xde if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_sdiv64(e, map_reg(dst), false);
            (1, false)
        }
        0xe6 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm32(Reg::Rcx, imm_u); }
            emit_sdiv32(e, map_reg(dst), true);
            (1, false)
        }
        0xee if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                e.fast_mov32_rr(Reg::Rcx, xs);
            }
            emit_sdiv32(e, map_reg(dst), true);
            (1, false)
        }
        0xf6 if ver.enable_pqr() => {
            unsafe { e.fast_mov_imm64(Reg::Rcx, sext32_to_64(imm_s)); }
            emit_sdiv64(e, map_reg(dst), true);
            (1, false)
        }
        0xfe if ver.enable_pqr() => {
            unsafe {
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if xs != Reg::Rcx {
                    e.fast_mov64_rr(Reg::Rcx, xs);
                }
            }
            emit_sdiv64(e, map_reg(dst), true);
            (1, false)
        }

        // ---- JMP64 ----
        0x05 => {
            emit_transfer(e, (pc as isize) + 1 + (o16 as isize), fallthrough_pc);
            (1, true)
        }
        0x15 | 0x25 | 0x35 | 0x45 | 0x55 | 0x65 | 0x75 | 0xa5 | 0xb5 | 0xc5 | 0xd5 => {
            let cond = match opc {
                0x15 => JmpCond::Eq,
                0x25 => JmpCond::Gt,
                0x35 => JmpCond::Ge,
                0x45 => JmpCond::Set,
                0x55 => JmpCond::Ne,
                0x65 => JmpCond::Sgt,
                0x75 => JmpCond::Sge,
                0xa5 => JmpCond::Lt,
                0xb5 => JmpCond::Le,
                0xc5 => JmpCond::Slt,
                _ => JmpCond::Sle,
            };
            unsafe {
                let xd = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                if opc == 0x45 {
                    e.fast_imm32(1, 0xF7, 0, xd, imm_s);
                } else if imm_s == 0 && matches!(cond, JmpCond::Eq | JmpCond::Ne | JmpCond::Slt | JmpCond::Sge) {
                    e.fast_rr(1, 0x85, xd, xd); // test xd, xd (3B vs 4-7B cmp, macro-fuses with jcc!)
                } else {
                    e.fast_imm32(1, 0x81, 7, xd, imm_s);
                }
            }
            emit_jcc(e, cond, (pc as isize) + 1 + (o16 as isize), pc + 1, fallthrough_pc);
            (1, true)
        }
        0x1d | 0x2d | 0x3d | 0x4d | 0x5d | 0x6d | 0x7d | 0xad | 0xbd | 0xcd | 0xdd => {
            let cond = match opc {
                0x1d => JmpCond::Eq,
                0x2d => JmpCond::Gt,
                0x3d => JmpCond::Ge,
                0x4d => JmpCond::Set,
                0x5d => JmpCond::Ne,
                0x6d => JmpCond::Sgt,
                0x7d => JmpCond::Sge,
                0xad => JmpCond::Lt,
                0xbd => JmpCond::Le,
                0xcd => JmpCond::Slt,
                _ => JmpCond::Sle,
            };
            unsafe {
                let xd = emit_read_vm_reg(host_r10, e, dst, Reg::Rax);
                let xs = emit_read_vm_reg(host_r10, e, src, Reg::Rcx);
                if opc == 0x4d {
                    e.fast_rr(1, 0x85, xd, xs);
                } else {
                    e.fast_rr(1, 0x39, xd, xs);
                }
            }
            emit_jcc(e, cond, (pc as isize) + 1 + (o16 as isize), pc + 1, fallthrough_pc);
            (1, true)
        }

        // ---- CALL_IMM / SYSCALL ----
        0x85 => {
            let (syscall_target, call_tgt) = if !ver.static_syscalls() {
                if let Some(cache) = sym_cache {
                    let (tag, val) =
                        resolve_call_cached(cache, imm_u, resolve_syscall, lookup_internal);
                    if tag == SYM_CACHE_TAG_SYSCALL {
                        (Some(val), None)
                    } else if tag == SYM_CACHE_TAG_INTERNAL {
                        (None, Some(val as usize))
                    } else {
                        (None, None)
                    }
                } else if let Some(target) = resolve_syscall(imm_u) {
                    (Some(target), None)
                } else {
                    (None, lookup_internal(imm_u))
                }
            } else if src == 0 {
                let sys_tgt = if let Some(cache) = sym_cache {
                    let (tag, val) =
                        resolve_call_cached(cache, imm_u, resolve_syscall, &|_| None);
                    (tag == SYM_CACHE_TAG_SYSCALL).then_some(val)
                } else {
                    resolve_syscall(imm_u)
                };
                (sys_tgt, None)
            } else if src == 1 {
                let tgt = (pc as i64).saturating_add(1).saturating_add(imm_s as i64);
                if tgt >= 0 && (tgt as usize) < num_slots {
                    (None, Some(tgt as usize))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            if let Some(target_payload) = syscall_target {
                unsafe {
                    e.fast_mov_imm64(Reg::Rax, target_payload);
                    e.fast_mov_imm32(Reg::Rcx, pc as u32);
                }
                e.call_hot(LBL_SYSCALL_HELPER);
                emit_transfer(e, (pc + 1) as isize, fallthrough_pc);
                return (1, true);
            }
            if let Some(target_pc) = call_tgt {
                unsafe {
                    e.fast_mov_imm32(Reg::Rax, pc as u32);
                    e.fast_mov_imm32(Reg::Rcx, (pc + 1) as u32);
                }
                e.call_hot(LBL_PUSH_FRAME_HELPER);
                if cfg.max_call_depth > 1 {
                    if target_pc < e.num_slots {
                        emit_native_call(e, target_pc, pc + 1, fallthrough_pc);
                    } else {
                        emit_trap_hot(e, pc, LBL_TRAP_CALL_OUTSIDE);
                    }
                }
            } else {
                emit_trap_hot(e, pc, LBL_TRAP_UNSUPPORTED);
            }
            (1, true)
        }

        // ---- CALL_REG ----
        0x8d => {
            let reg = if ver.callx_uses_src() {
                src
            } else if ver.callx_uses_dst() {
                dst
            } else if imm_u <= 10 {
                imm_u as u8
            } else {
                emit_trap_hot(e, pc, LBL_TRAP_UNSUPPORTED);
                return (1, true);
            };
            unsafe {
                let xr = emit_read_vm_reg(host_r10, e, reg, Reg::Rcx);
                // Store64(R15, xr, CTX_SLOW_MEM_ADDR_OFF)
                e.put3_u32(
                    rex(1, xr.hi1(), 0, 1),
                    0x89,
                    modrm(2, xr.lo3(), 7),
                    CTX_SLOW_MEM_ADDR_OFF as u32,
                );
                e.fast_mov_imm32(Reg::Rax, pc as u32);
                e.fast_mov_imm32(Reg::Rcx, (pc + 1) as u32);
            }
            if e.eager || e.lazy_batch_mode {
                e.call_hot(LBL_CALL_REG_HELPER);
                emit_transfer(e, (pc + 1) as isize, fallthrough_pc);
            } else {
                e.jmp_hot(LBL_CALL_REG_HELPER);
            }
            (1, true)
        }

        // ---- EXIT ----
        0x95 => {
            unsafe { e.fast_mov_imm32(Reg::Rax, pc as u32); }
            e.jmp_hot(LBL_EXIT_HELPER);
            (1, true)
        }

        _ => {
            emit_trap_hot(e, pc, LBL_TRAP_UNSUPPORTED);
            (1, true)
        }
    }
}

/// Begin a streaming basic block: emit compact 14-byte header
/// `sub qword [r15], k (7B); jns +5 (2B); call LBL_EXACT_OOC_RIP (5B)`
/// with **0 cold stubs** and **0 fixups** (in Eager mode).
/// Returns `(block_hot_off, k_patch_pos)`.
#[inline(always)]
fn begin_streaming_block(e: &mut FastEmitter, start_pc: usize) -> (u32, usize) {
    e.stack_reg_off = [STACK_OFF_UNKNOWN; 11];
    e.stack_reg_off[10] = 0;
    e.last_mem_rax = None;
    e.rcx_is_host_r10 = false;
    let block_hot_off = e.hot.len() as u32;
    e.define_hot(LBL_BLOCK_BASE + (start_pc as u32));
    e.reserve_hot(24);
    let k_patch_pos = e.hot.len() + 3;
    unsafe {
        // SubMemImm64(R15, 0, 0): 49 81 2F <imm32> (7 B; CTX_CU_OFF == 0!)
        e.put3_u32(0x49, 0x81, 0x2F, 0);
        // JccRel8(Cond::Ns, 5): 79 05 (2 B)
        e.fast_jcc_rel8(Cond::Ns, 5);
    }
    // CallRel32(LBL_EXACT_OOC_RIP) (5 B; backward to preamble = 0 fixups in Eager!)
    e.call_hot(LBL_EXACT_OOC_RIP);
    (block_hot_off, k_patch_pos)
}

#[inline(always)]
fn finish_streaming_block(
    e: &mut FastEmitter,
    block_hot_off: u32,
    start_pc: usize,
    insn_count: u32,
    k_patch_pos: usize,
) {
    unsafe {
        std::ptr::write_unaligned(
            e.hot.as_mut_ptr().add(k_patch_pos) as *mut u32,
            insn_count.to_le(),
        );
    }
    e.block_entries.push((block_hot_off, start_pc as u32, insn_count));
}

// ============================================================================
// Bytecode Loop Identification & Address-Translation Hoisting Pass
// (Dual-Versioned Preheader Guard + Register-Pinned Host Bias in `Rdx`)
// ============================================================================

const SYM_NONE: u8 = 0xFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopBoundOp {
    Reg(u8),
    Imm(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopBound {
    InvariantOnly,
    UpperLt { iv: u8, step: u64, bound: LoopBoundOp },
    UpperLe { iv: u8, step: u64, bound: LoopBoundOp },
    UpperNe { iv: u8, step: u64, bound: LoopBoundOp },
    CountdownNe0 { cnt: u8, ptr_iv: u8, step: u64 },
}

#[derive(Debug, Clone, Copy)]
struct LoopPlan {
    start_pc: usize,
    end_pc: usize,
    insn_count: u32,
    base_reg: Option<u8>,
    iv_reg: Option<u8>,
    min_off: i64,
    max_end: i64,
    needs_write: bool,
    bound: LoopBound,
    backedge_cond: JmpCond,
    backedge_is_reg: bool,
    backedge_dst: u8,
    backedge_src: u8,
    backedge_imm_s: i32,
    backedge_is_set: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymAddr {
    Unknown,
    Affine { base: u8, iv: u8, off: i64 },
}

/// Decode memory-op `(is_load, is_store, base_reg, dst_reg, off, width)` for loop analysis.
#[inline(always)]
fn decode_mem_meta(ver: Version, opc: u8, dst: u8, src: u8, o16: i16) -> Option<(bool, bool, u8, u8, i16, MemWidth)> {
    let mm = ver.move_mem_classes();
    match opc {
        0x71 if !mm => Some((true, false, src, dst, o16, MemWidth::B1)),
        0x69 if !mm => Some((true, false, src, dst, o16, MemWidth::B2)),
        0x61 if !mm => Some((true, false, src, dst, o16, MemWidth::B4)),
        0x79 if !mm => Some((true, false, src, dst, o16, MemWidth::B8)),
        0x73 if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B1)),
        0x6b if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B2)),
        0x63 if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B4)),
        0x7b if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B8)),
        0x72 if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B1)),
        0x6a if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B2)),
        0x62 if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B4)),
        0x7a if !mm => Some((false, true, dst, 0xFF, o16, MemWidth::B8)),
        0x2c if mm => Some((true, false, src, dst, o16, MemWidth::B1)),
        0x3c if mm => Some((true, false, src, dst, o16, MemWidth::B2)),
        0x8c if mm => Some((true, false, src, dst, o16, MemWidth::B4)),
        0x9c if mm => Some((true, false, src, dst, o16, MemWidth::B8)),
        0x2f if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B1)),
        0x3f if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B2)),
        0x8f if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B4)),
        0x9f if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B8)),
        0x27 if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B1)),
        0x37 if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B2)),
        0x87 if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B4)),
        0x97 if mm => Some((false, true, dst, 0xFF, o16, MemWidth::B8)),
        _ => None,
    }
}

/// Exact whitelist of non-trapping, non-`Rdx`-clobbering ALU opcodes allowed inside `fast_loop`.
#[inline(always)]
fn is_safe_loop_alu(ver: Version, opc: u8) -> bool {
    match opc {
        0x0f | 0x1f | 0x4f | 0x5f | 0x6f | 0x7f | 0xaf | 0xbf | 0xcf
        | 0x07 | 0x17 | 0x47 | 0x57 | 0x67 | 0x77 | 0xa7 | 0xb7 | 0xc7
        | 0x0c | 0x1c | 0x4c | 0x5c | 0x6c | 0x7c | 0xac | 0xbc | 0xcc
        | 0x04 | 0x14 | 0x44 | 0x54 | 0x64 | 0x74 | 0xa4 | 0xb4 | 0xc4 => true,
        0x2f | 0x27 | 0x2c | 0x24 if !ver.enable_pqr() && !ver.move_mem_classes() => true,
        0x87 if !ver.disable_neg() && !ver.move_mem_classes() => true,
        0x84 if !ver.disable_neg() => true,
        0xf7 if ver.disable_lddw() => true,
        _ => false,
    }
}

/// Fast O(k) bytecode loop analyzer: identifies single-block natural memory loops (`Jcc64 -> start_pc`)
/// whose non-stack memory accesses all follow a single loop-invariant or affine-IV pointer stream,
/// enabling preheader-guarded address-translation hoisting (`Rdx = host_ptr - vaddr`)!
fn analyze_memory_loop(
    cfg: SbpfCompileConfig,
    text: &[u8],
    num_slots: usize,
    start_pc: usize,
    end_limit: usize,
    use_stack_fast: bool,
) -> Option<LoopPlan> {
    const MAX_OPT_LOOP_INSNS: usize = 64;
    let ver = cfg.version;
    let host_r10 = use_host_r10(cfg, use_stack_fast);
    let disable_lddw = ver.disable_lddw();
    let enable_jmp32 = ver.enable_jmp32();
    let swap_sub = ver.swap_sub_imm();
    let limit = end_limit.min(num_slots);

    // Pass A: locate backedge Jcc64 -> start_pc, verify no Rdx-clobbering/trapping ops,
    // and collect per-register write counts & single-step induction variables.
    let mut cur = start_pc;
    let mut insn_count = 0u32;
    let mut writes = [0u16; 11];
    let mut iv_step = [0i64; 11];
    let mut non_stack_mem_count = 0u32;
    let mut stack_off = [STACK_OFF_UNKNOWN; 11];
    stack_off[10] = 0;

    let (end_pc, backedge_cond, backedge_is_reg, backedge_dst, backedge_src, backedge_imm_s, backedge_is_set);
    loop {
        if cur >= limit || (insn_count as usize) >= MAX_OPT_LOOP_INSNS {
            return None;
        }
        let off = cur * 8;
        let raw = unsafe { std::ptr::read_unaligned(text.as_ptr().add(off) as *const u64).to_le() };
        let opc = raw as u8;
        let regs = (raw >> 8) as u8;
        let dst = regs & 0x0F;
        let src = regs >> 4;
        let o16 = (raw >> 16) as i16;
        let imm_u = (raw >> 32) as u32;
        let imm_s = imm_u as i32;

        if opc == 0x18 && !disable_lddw {
            if cur + 1 >= limit || dst >= 10 {
                return None;
            }
            writes[dst as usize] += 1;
            stack_off[dst as usize] = STACK_OFF_UNKNOWN;
            cur += 2;
            insn_count += 1;
            continue;
        }

        let cls = opc & 0x07;
        if cls == 0x05 {
            // Must be Jcc64 jumping back to `start_pc`!
            if matches!(opc, 0x05 | 0x85 | 0x8d | 0x95) {
                return None;
            }
            let tgt = (cur as isize) + 1 + (o16 as isize);
            if tgt != start_pc as isize {
                return None;
            }
            if dst >= 10 || ((opc & 0x08) != 0 && src >= 10) {
                return None;
            }
            let (is_reg, cond, is_set) = match opc {
                0x15 => (false, JmpCond::Eq, false),
                0x25 => (false, JmpCond::Gt, false),
                0x35 => (false, JmpCond::Ge, false),
                0x45 => (false, JmpCond::Set, true),
                0x55 => (false, JmpCond::Ne, false),
                0x65 => (false, JmpCond::Sgt, false),
                0x75 => (false, JmpCond::Sge, false),
                0xa5 => (false, JmpCond::Lt, false),
                0xb5 => (false, JmpCond::Le, false),
                0xc5 => (false, JmpCond::Slt, false),
                0xd5 => (false, JmpCond::Sle, false),
                0x1d => (true, JmpCond::Eq, false),
                0x2d => (true, JmpCond::Gt, false),
                0x3d => (true, JmpCond::Ge, false),
                0x4d => (true, JmpCond::Set, true),
                0x5d => (true, JmpCond::Ne, false),
                0x6d => (true, JmpCond::Sgt, false),
                0x7d => (true, JmpCond::Sge, false),
                0xad => (true, JmpCond::Lt, false),
                0xbd => (true, JmpCond::Le, false),
                0xcd => (true, JmpCond::Slt, false),
                0xdd => (true, JmpCond::Sle, false),
                _ => return None,
            };
            insn_count += 1;
            end_pc = cur;
            backedge_cond = cond;
            backedge_is_reg = is_reg;
            backedge_dst = dst;
            backedge_src = src;
            backedge_imm_s = imm_s;
            backedge_is_set = is_set;
            break;
        }
        if cls == 0x06 && enable_jmp32 {
            return None;
        }
        if opc == 0xd4 || opc == 0xdc {
            if imm_u != 16 && imm_u != 32 && imm_u != 64 {
                return None;
            }
            if dst >= 10 {
                return None;
            }
            writes[dst as usize] += 1;
            stack_off[dst as usize] = STACK_OFF_UNKNOWN;
            cur += 1;
            insn_count += 1;
            continue;
        }
        if let Some((is_load, is_store, base_r, load_dst, mem_off, w)) =
            decode_mem_meta(ver, opc, dst, src, o16)
        {
            let is_stx = is_store
                && ((opc & 0x07) == 0x03 || (ver.move_mem_classes() && (opc & 0x0F) == 0x0F));
            if base_r > 10 || (is_stx && src >= 10) {
                return None;
            }
            let is_static_stack = host_r10
                && (base_r as usize) < 11
                && stack_off[base_r as usize] != STACK_OFF_UNKNOWN
                && stack_off[base_r as usize]
                    .checked_add(mem_off as i32)
                    .is_some_and(|tot| {
                        tot >= -(cfg.stack_frame_size as i32)
                            && tot.checked_add(w.bytes() as i32).is_some_and(|e| e <= 0)
                    });
            if !is_static_stack {
                if base_r == 10 {
                    return None;
                }
                non_stack_mem_count += 1;
            }
            if is_load {
                if load_dst >= 10 {
                    return None;
                }
                writes[load_dst as usize] += 1;
                stack_off[load_dst as usize] = STACK_OFF_UNKNOWN;
            }
            cur += 1;
            insn_count += 1;
            continue;
        }

        // Pure ALU instruction: strict whitelist of safe, non-trapping, non-Rdx-clobbering ops.
        if !is_safe_loop_alu(ver, opc) || dst >= 10 {
            return None;
        }
        if (opc & 0x08) != 0 && src >= 10 {
            return None;
        }
        writes[dst as usize] += 1;
        if opc == 0x07 && imm_s != 0 {
            iv_step[dst as usize] = imm_s as i64;
            if stack_off[dst as usize] != STACK_OFF_UNKNOWN {
                stack_off[dst as usize] = stack_off[dst as usize]
                    .checked_add(imm_s)
                    .unwrap_or(STACK_OFF_UNKNOWN);
            }
        } else if opc == 0x17 && !swap_sub && imm_s != 0 {
            iv_step[dst as usize] = -(imm_s as i64);
            if stack_off[dst as usize] != STACK_OFF_UNKNOWN {
                stack_off[dst as usize] = stack_off[dst as usize]
                    .checked_sub(imm_s)
                    .unwrap_or(STACK_OFF_UNKNOWN);
            }
        } else if opc == 0xbf {
            iv_step[dst as usize] = 0;
            stack_off[dst as usize] = if (src as usize) < 11 {
                stack_off[src as usize]
            } else {
                STACK_OFF_UNKNOWN
            };
        } else {
            iv_step[dst as usize] = 0;
            stack_off[dst as usize] = STACK_OFF_UNKNOWN;
        }
        cur += 1;
        insn_count += 1;
    }

    if non_stack_mem_count == 0 {
        return None;
    }

    let is_inv = |r: u8| -> bool { (r as usize) < 10 && writes[r as usize] == 0 };
    let is_iv = |r: u8| -> Option<i64> {
        if (r as usize) < 10 && writes[r as usize] == 1 && iv_step[r as usize] != 0 {
            Some(iv_step[r as usize])
        } else {
            None
        }
    };

    // Pass B: extract loop bound from the backedge Jcc64.
    let mut countdown_cnt: Option<u8> = None;
    let bound_kind = if let Some(step) = is_iv(backedge_dst) {
        if step > 0 {
            let b_op = if backedge_is_reg {
                if is_inv(backedge_src) {
                    Some(LoopBoundOp::Reg(backedge_src))
                } else {
                    None
                }
            } else {
                let c = sext32_to_64(backedge_imm_s);
                if c > 0 && c <= u64::MAX - (step as u64) {
                    Some(LoopBoundOp::Imm(c))
                } else {
                    None
                }
            };
            match (backedge_cond, b_op) {
                (JmpCond::Lt, Some(b)) => LoopBound::UpperLt {
                    iv: backedge_dst,
                    step: step as u64,
                    bound: b,
                },
                (JmpCond::Le, Some(b)) => LoopBound::UpperLe {
                    iv: backedge_dst,
                    step: step as u64,
                    bound: b,
                },
                (JmpCond::Ne, Some(b)) if (step as u64).is_power_of_two() && step <= 0x4000_0000 => {
                    LoopBound::UpperNe {
                        iv: backedge_dst,
                        step: step as u64,
                        bound: b,
                    }
                }
                _ => LoopBound::InvariantOnly,
            }
        } else if step == -1
            && !backedge_is_reg
            && backedge_imm_s == 0
            && matches!(backedge_cond, JmpCond::Ne | JmpCond::Gt)
        {
            countdown_cnt = Some(backedge_dst);
            LoopBound::InvariantOnly // upgraded to CountdownNe0 if a positive-stride ptr_iv is used
        } else {
            LoopBound::InvariantOnly
        }
    } else {
        LoopBound::InvariantOnly
    };

    // Pass C: symbolic affine pointer analysis over `start_pc .. end_pc`.
    let mut sym = [SymAddr::Unknown; 11];
    for r in 0..10u8 {
        if is_inv(r) {
            sym[r as usize] = SymAddr::Affine {
                base: r,
                iv: SYM_NONE,
                off: 0,
            };
        } else if let Some(step) = is_iv(r) {
            if step > 0 {
                sym[r as usize] = SymAddr::Affine {
                    base: SYM_NONE,
                    iv: r,
                    off: 0,
                };
            }
        }
    }
    let mut stack_off2 = [STACK_OFF_UNKNOWN; 11];
    stack_off2[10] = 0;

    let mut stream_base: Option<u8> = None;
    let mut stream_iv: Option<u8> = None;
    let mut stream_set = false;
    let mut min_off = i64::MAX;
    let mut max_end = i64::MIN;
    let mut needs_write = false;

    let mut pc = start_pc;
    while pc < end_pc {
        let off = pc * 8;
        let raw = unsafe { std::ptr::read_unaligned(text.as_ptr().add(off) as *const u64).to_le() };
        let opc = raw as u8;
        let regs = (raw >> 8) as u8;
        let dst = regs & 0x0F;
        let src = regs >> 4;
        let o16 = (raw >> 16) as i16;
        let imm_s = ((raw >> 32) as u32) as i32;

        if opc == 0x18 && !disable_lddw {
            sym[dst as usize] = SymAddr::Unknown;
            stack_off2[dst as usize] = STACK_OFF_UNKNOWN;
            pc += 2;
            continue;
        }
        if let Some((is_load, is_store, base_r, load_dst, mem_off, w)) =
            decode_mem_meta(ver, opc, dst, src, o16)
        {
            let is_static_stack = host_r10
                && (base_r as usize) < 11
                && stack_off2[base_r as usize] != STACK_OFF_UNKNOWN
                && stack_off2[base_r as usize]
                    .checked_add(mem_off as i32)
                    .is_some_and(|tot| {
                        tot >= -(cfg.stack_frame_size as i32)
                            && tot.checked_add(w.bytes() as i32).is_some_and(|e| e <= 0)
                    });
            if !is_static_stack {
                let SymAddr::Affine { base, iv, off: sym_off } = sym[base_r as usize] else {
                    return None;
                };
                let b_opt = if base == SYM_NONE { None } else { Some(base) };
                let iv_opt = if iv == SYM_NONE { None } else { Some(iv) };
                if !stream_set {
                    stream_base = b_opt;
                    stream_iv = iv_opt;
                    stream_set = true;
                } else if stream_base != b_opt || stream_iv != iv_opt {
                    return None;
                }
                let eff_off = sym_off.checked_add(mem_off as i64)?;
                let eff_end = eff_off.checked_add(w.bytes() as i64)?;
                if eff_off < min_off {
                    min_off = eff_off;
                }
                if eff_end > max_end {
                    max_end = eff_end;
                }
                if is_store {
                    needs_write = true;
                }
            }
            if is_load {
                sym[load_dst as usize] = SymAddr::Unknown;
                stack_off2[load_dst as usize] = STACK_OFF_UNKNOWN;
            }
            pc += 1;
            continue;
        }
        match opc {
            0xbf => {
                sym[dst as usize] = sym[src as usize];
                stack_off2[dst as usize] = stack_off2[src as usize];
            }
            0x07 => {
                if let SymAddr::Affine { base, iv, off: o } = sym[dst as usize] {
                    sym[dst as usize] = match o.checked_add(imm_s as i64) {
                        Some(no) => SymAddr::Affine { base, iv, off: no },
                        None => SymAddr::Unknown,
                    };
                }
                if stack_off2[dst as usize] != STACK_OFF_UNKNOWN {
                    stack_off2[dst as usize] = stack_off2[dst as usize]
                        .checked_add(imm_s)
                        .unwrap_or(STACK_OFF_UNKNOWN);
                }
            }
            0x17 if !swap_sub => {
                if let SymAddr::Affine { base, iv, off: o } = sym[dst as usize] {
                    sym[dst as usize] = match o.checked_sub(imm_s as i64) {
                        Some(no) => SymAddr::Affine { base, iv, off: no },
                        None => SymAddr::Unknown,
                    };
                }
                if stack_off2[dst as usize] != STACK_OFF_UNKNOWN {
                    stack_off2[dst as usize] = stack_off2[dst as usize]
                        .checked_sub(imm_s)
                        .unwrap_or(STACK_OFF_UNKNOWN);
                }
            }
            0x0f => {
                // `add64 dst, src`: combine invariant base + IV (e.g. `mov r4, r3; add r4, r7`)
                let combined = match (sym[dst as usize], sym[src as usize]) {
                    (
                        SymAddr::Affine { base: b, iv: SYM_NONE, off: o1 },
                        SymAddr::Affine { base: SYM_NONE, iv: v, off: o2 },
                    )
                    | (
                        SymAddr::Affine { base: SYM_NONE, iv: v, off: o1 },
                        SymAddr::Affine { base: b, iv: SYM_NONE, off: o2 },
                    ) if b != SYM_NONE && v != SYM_NONE => o1
                        .checked_add(o2)
                        .map(|no| SymAddr::Affine { base: b, iv: v, off: no })
                        .unwrap_or(SymAddr::Unknown),
                    _ => SymAddr::Unknown,
                };
                sym[dst as usize] = combined;
                stack_off2[dst as usize] = STACK_OFF_UNKNOWN;
            }
            _ => {
                sym[dst as usize] = SymAddr::Unknown;
                stack_off2[dst as usize] = STACK_OFF_UNKNOWN;
            }
        }
        pc += 1;
    }

    if !stream_set || min_off >= max_end {
        return None;
    }
    let const_span = max_end.checked_sub(min_off)?;
    if const_span <= 0 || const_span > 0x3FFF_FFFF || min_off.unsigned_abs() > (i32::MAX as u64) {
        return None;
    }

    let final_bound = match stream_iv {
        None => {
            stream_base?;
            LoopBound::InvariantOnly
        }
        Some(iv) => match bound_kind {
            LoopBound::UpperLt { iv: biv, step, bound } if biv == iv => {
                LoopBound::UpperLt { iv: biv, step, bound }
            }
            LoopBound::UpperLe { iv: biv, step, bound } if biv == iv => {
                LoopBound::UpperLe { iv: biv, step, bound }
            }
            LoopBound::UpperNe { iv: biv, step, bound } if biv == iv => {
                LoopBound::UpperNe { iv: biv, step, bound }
            }
            LoopBound::InvariantOnly => {
                let cnt = countdown_cnt?;
                let step = is_iv(iv)?;
                if step <= 0 || step > (i32::MAX as i64) {
                    return None;
                }
                LoopBound::CountdownNe0 {
                    cnt,
                    ptr_iv: iv,
                    step: step as u64,
                }
            }
            _ => return None,
        },
    };

    Some(LoopPlan {
        start_pc,
        end_pc,
        insn_count,
        base_reg: stream_base,
        iv_reg: stream_iv,
        min_off,
        max_end,
        needs_write,
        bound: final_bound,
        backedge_cond,
        backedge_is_reg,
        backedge_dst,
        backedge_src,
        backedge_imm_s,
        backedge_is_set,
    })
}

/// Emit the loop-versioning preheader guard: computes exact `(lo_vm, span_len)` with full
/// 64-bit unsigned overflow checks, calls `LBL_LOOP_RESOLVE_REGION`, and jumps to `slow_patches`
/// on any guard failure. On fallthrough, `Rdx` holds `region.host_ptr - region.vaddr`!
fn emit_loop_preheader(
    e: &mut FastEmitter,
    plan: &LoopPlan,
    slow_patches: &mut [u32; 12],
    slow_cnt: &mut usize,
) {
    let jcc_slow = |e: &mut FastEmitter, cc: Cond, sp: &mut [u32; 12], cnt: &mut usize| {
        e.reserve_hot(8);
        let patch_off = (e.hot.len() + 2) as u32;
        unsafe {
            e.put2_u32(0x0F, cc.opcode(), 0);
        }
        sp[*cnt] = patch_off;
        *cnt += 1;
    };

    let const_span = (plan.max_end - plan.min_off) as i32;

    // 1. Compute `span_len` into `Rcx`.
    match plan.bound {
        LoopBound::InvariantOnly => {
            e.reserve_hot(16);
            unsafe {
                e.fast_mov_imm32(Reg::Rcx, const_span as u32);
            }
        }
        LoopBound::UpperLt { iv, step, bound }
        | LoopBound::UpperLe { iv, step, bound }
        | LoopBound::UpperNe { iv, step, bound } => {
            let xiv = map_reg(iv);
            e.reserve_hot(96);
            match bound {
                LoopBoundOp::Reg(b) => unsafe {
                    e.fast_mov64_rr(Reg::Rcx, map_reg(b));
                },
                LoopBoundOp::Imm(c) => unsafe {
                    e.fast_mov_imm64(Reg::Rcx, c);
                },
            }
            // Verify entry ordering so `delta >= 0` and no wrap occurs on `iv + step`.
            unsafe {
                e.fast_rr(1, 0x39, xiv, Reg::Rcx); // cmp iv, bound
            }
            match plan.bound {
                LoopBound::UpperLe { .. } => jcc_slow(e, Cond::A, slow_patches, slow_cnt),
                _ => jcc_slow(e, Cond::Ae, slow_patches, slow_cnt),
            }
            if matches!(bound, LoopBoundOp::Reg(_)) {
                unsafe {
                    e.fast_mov_imm64(Reg::Rax, u64::MAX - step);
                    e.fast_rr(1, 0x39, Reg::Rcx, Reg::Rax); // cmp bound, u64::MAX - step
                }
                jcc_slow(e, Cond::A, slow_patches, slow_cnt);
            }
            // Compute `max_delta` in `Rcx`:
            match plan.bound {
                LoopBound::UpperNe { .. } => {
                    unsafe {
                        e.fast_rr(1, 0x29, Reg::Rcx, xiv); // diff = bound - iv > 0
                    }
                    if step > 1 {
                        unsafe {
                            e.fast_imm32(1, 0xF7, 0, Reg::Rcx, (step as i32) - 1);
                        }
                        jcc_slow(e, Cond::Ne, slow_patches, slow_cnt);
                    }
                    unsafe {
                        e.fast_imm32(1, 0x81, 5, Reg::Rcx, step as i32); // max_delta = diff - step
                    }
                }
                _ => {
                    if matches!(plan.bound, LoopBound::UpperLt { .. }) {
                        unsafe {
                            e.fast_imm32(1, 0x81, 5, Reg::Rcx, 1); // bound - 1
                        }
                    }
                    unsafe {
                        e.fast_rr(1, 0x29, Reg::Rcx, xiv); // delta = (bound [- 1]) - iv >= 0
                    }
                    if step > 1 {
                        if step.is_power_of_two() && step <= 0x4000_0000 {
                            let mask = !((step as i32) - 1);
                            unsafe {
                                e.fast_imm32(1, 0x81, 4, Reg::Rcx, mask);
                            }
                        } else {
                            // Exact `max_delta = (delta / step) * step` (runs once per loop!)
                            e.emit_hot_all(&[
                                X64Insn::MovRR64(Reg::Rax, Reg::Rcx),
                                X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
                                X64Insn::MovImm64(Reg::Rcx, step),
                                X64Insn::Div64(Reg::Rcx),
                                X64Insn::ImulRR64(Reg::Rax, Reg::Rcx),
                                X64Insn::MovRR64(Reg::Rcx, Reg::Rax),
                            ]);
                        }
                    }
                }
            }
            // `span_len = max_delta + const_span` (reject on carry!)
            e.reserve_hot(24);
            unsafe {
                e.fast_imm32(1, 0x81, 0, Reg::Rcx, const_span);
            }
            jcc_slow(e, Cond::B, slow_patches, slow_cnt);
        }
        LoopBound::CountdownNe0 { cnt, step, .. } => {
            let xcnt = map_reg(cnt);
            e.reserve_hot(64);
            unsafe {
                e.fast_mov64_rr(Reg::Rax, xcnt);
                e.fast_rr(1, 0x85, Reg::Rax, Reg::Rax); // test cnt, cnt
            }
            jcc_slow(e, Cond::E, slow_patches, slow_cnt);
            e.emit_hot_all(&[
                X64Insn::SubImm64(Reg::Rax, 1), // cnt - 1
                X64Insn::MovImm64(Reg::Rdx, step),
                X64Insn::Mul64(Reg::Rdx), // rdx:rax = (cnt - 1) * step
                X64Insn::TestRR64(Reg::Rdx, Reg::Rdx),
            ]);
            jcc_slow(e, Cond::Ne, slow_patches, slow_cnt);
            e.reserve_hot(24);
            unsafe {
                e.fast_mov64_rr(Reg::Rcx, Reg::Rax);
                e.fast_imm32(1, 0x81, 0, Reg::Rcx, const_span);
            }
            jcc_slow(e, Cond::B, slow_patches, slow_cnt);
        }
    }

    // 2. Compute `lo_vm = [base] + [iv] + min_off` into `Rax` (reject on unsigned carry/borrow!).
    e.reserve_hot(48);
    match (plan.base_reg, plan.iv_reg) {
        (Some(b), Some(iv)) => {
            unsafe {
                e.fast_mov64_rr(Reg::Rax, map_reg(b));
                e.fast_rr(1, 0x01, Reg::Rax, map_reg(iv));
            }
            jcc_slow(e, Cond::B, slow_patches, slow_cnt);
        }
        (Some(b), None) => unsafe {
            e.fast_mov64_rr(Reg::Rax, map_reg(b));
        },
        (None, Some(iv)) => unsafe {
            e.fast_mov64_rr(Reg::Rax, map_reg(iv));
        },
        (None, None) => unreachable!(),
    }
    if plan.min_off > 0 {
        unsafe {
            e.fast_imm32(1, 0x81, 0, Reg::Rax, plan.min_off as i32);
        }
        jcc_slow(e, Cond::B, slow_patches, slow_cnt);
    } else if plan.min_off < 0 {
        let neg = (-plan.min_off) as i32;
        unsafe {
            e.fast_imm32(1, 0x81, 5, Reg::Rax, neg);
        }
        jcc_slow(e, Cond::B, slow_patches, slow_cnt);
    }

    // 3. Call shared `LBL_LOOP_RESOLVE_REGION` -> returns `Rax = 1, Rdx = host_bias` on hit!
    e.reserve_hot(24);
    unsafe {
        e.fast_mov_imm32(Reg::Rdx, u32::from(plan.needs_write));
    }
    e.call_hot(LBL_LOOP_RESOLVE_REGION);
    e.reserve_hot(16);
    unsafe {
        e.fast_rr(0, 0x85, Reg::Rax, Reg::Rax); // test eax, eax
    }
    jcc_slow(e, Cond::E, slow_patches, slow_cnt);
}

/// Emit a dual-versioned memory loop (`[preheader] -> [fast_loop (Rdx = host_bias)] | [slow_loop]`).
/// Both Eager and Lazy call this helper; `e.fixups_hot` stays 100% untouched.
#[allow(clippy::too_many_arguments)]
fn emit_loop_optimized_block(
    cfg: SbpfCompileConfig,
    text: &[u8],
    num_slots: usize,
    plan: &LoopPlan,
    fallthrough_pc: Option<usize>,
    resolve_syscall: &dyn Fn(u32) -> Option<u64>,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
    mut sym_cache: Option<&mut [SymCacheEntry; 256]>,
    e: &mut FastEmitter,
) {
    let start_pc = plan.start_pc;
    let end_pc = plan.end_pc;
    let exit_pc = (end_pc + 1) as isize;
    let xcc = map_jmp_cond(plan.backedge_cond);

    // Define `LBL_BLOCK_BASE + start_pc` at the PREHEADER so external entries run the guard once.
    e.define_hot(LBL_BLOCK_BASE + (start_pc as u32));

    let mut slow_patches = [0u32; 12];
    let mut slow_cnt = 0usize;
    emit_loop_preheader(e, plan, &mut slow_patches, &mut slow_cnt);

    // Helper to emit the backedge compare + direct backward Jcc to `loop_hot_off`.
    let emit_backedge = |e: &mut FastEmitter, loop_hot_off: u32, exit_ft: Option<usize>| {
        e.reserve_hot(24);
        let xd = map_reg(plan.backedge_dst);
        unsafe {
            if plan.backedge_is_reg {
                let xs = map_reg(plan.backedge_src);
                if plan.backedge_is_set {
                    e.fast_rr(1, 0x85, xd, xs);
                } else {
                    e.fast_rr(1, 0x39, xd, xs);
                }
            } else if plan.backedge_is_set {
                e.fast_imm32(1, 0xF7, 0, xd, plan.backedge_imm_s);
            } else if plan.backedge_imm_s == 0
                && matches!(
                    plan.backedge_cond,
                    JmpCond::Eq | JmpCond::Ne | JmpCond::Slt | JmpCond::Sge
                )
            {
                e.fast_rr(1, 0x85, xd, xd);
            } else {
                e.fast_imm32(1, 0x81, 7, xd, plan.backedge_imm_s);
            }
            let patch_off = (e.hot.len() + 2) as u32;
            let rel = (loop_hot_off as i64 - (patch_off as i64 + 4)) as i32;
            e.put2_u32(0x0F, xcc.opcode(), rel as u32);
        }
        emit_transfer(e, exit_pc, exit_ft);
    };

    // ---- 1. FAST LOOP BODY (`Rdx` holds preheader-proven `host_bias` — ZERO LBL_MEM calls!) ----
    let fast_hot_off = e.hot.len() as u32;
    e.stack_reg_off = [STACK_OFF_UNKNOWN; 11];
    e.stack_reg_off[10] = 0;
    e.last_mem_rax = None;
    e.rcx_is_host_r10 = false;
    e.reserve_hot(24);
    let fast_k_patch_pos = e.hot.len() + 3;
    unsafe {
        e.put3_u32(0x49, 0x81, 0x2F, 0);
        e.fast_jcc_rel8(Cond::Ns, 5);
    }
    e.call_hot(LBL_EXACT_OOC_RIP);

    e.loop_fast_bias_in_rdx = true;
    let mut cur = start_pc;
    while cur < end_pc {
        let (slots, _) = emit_sbpf_insn(
            cfg,
            text,
            num_slots,
            cur,
            None,
            resolve_syscall,
            lookup_internal,
            sym_cache.as_deref_mut(),
            e,
        );
        cur += slots;
    }
    e.loop_fast_bias_in_rdx = false;
    // Exit transfer MUST pass `None` because `slow_loop` sits immediately after `fast_loop`!
    emit_backedge(e, fast_hot_off, None);
    finish_streaming_block(e, fast_hot_off, start_pc, plan.insn_count, fast_k_patch_pos);

    // ---- 2. SLOW FALLBACK LOOP (standard LBL_MEM_* / COW / AccessViolation exact semantics) ----
    let slow_hot_off = e.hot.len() as u32;
    let hot_ptr = e.hot.as_mut_ptr();
    for &patch_off in &slow_patches[..slow_cnt] {
        let rel = (slow_hot_off as i64 - (patch_off as i64 + 4)) as i32;
        unsafe {
            std::ptr::write_unaligned(
                hot_ptr.add(patch_off as usize) as *mut u32,
                (rel as u32).to_le(),
            );
        }
    }

    e.stack_reg_off = [STACK_OFF_UNKNOWN; 11];
    e.stack_reg_off[10] = 0;
    e.last_mem_rax = None;
    e.rcx_is_host_r10 = false;
    e.reserve_hot(24);
    let slow_k_patch_pos = e.hot.len() + 3;
    unsafe {
        e.put3_u32(0x49, 0x81, 0x2F, 0);
        e.fast_jcc_rel8(Cond::Ns, 5);
    }
    e.call_hot(LBL_EXACT_OOC_RIP);

    let mut cur = start_pc;
    while cur < end_pc {
        let (slots, _) = emit_sbpf_insn(
            cfg,
            text,
            num_slots,
            cur,
            None,
            resolve_syscall,
            lookup_internal,
            sym_cache.as_deref_mut(),
            e,
        );
        cur += slots;
    }
    emit_backedge(e, slow_hot_off, fallthrough_pc);
    finish_streaming_block(e, slow_hot_off, start_pc, plan.insn_count, slow_k_patch_pos);
}

/// Cold-only trap/COW locator: re-emits ONLY the single faulting block (`start_pc`, `insn_count`)
/// into a tiny local `FastEmitter` to find exact `(fault_pc, step_idx)` matching `rel_hot_off`.
fn find_fault_pc_in_block(
    cfg: SbpfCompileConfig,
    text: &[u8],
    num_slots: usize,
    start_pc: usize,
    insn_count: u32,
    rel_hot_off: u32,
    use_stack_fast: bool,
    resolve_syscall: &dyn Fn(u32) -> Option<u64>,
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> (usize, u32) {
    let mut e = FastEmitter::new_compact(num_slots, false, use_stack_fast);
    // Dummy defined globals so every call/jmp has exact 5-byte length.
    e.global_offs = [0u32; NUM_GLOBAL_LBLS];
    let _ = begin_streaming_block(&mut e, start_pc);
    let mut cur = start_pc;
    for step_idx in 0..insn_count {
        if cur >= num_slots {
            break;
        }
        let before = e.hot.len() as u32;
        let (slots, _) = emit_sbpf_insn(
            cfg,
            text,
            num_slots,
            cur,
            None,
            resolve_syscall,
            lookup_internal,
            None,
            &mut e,
        );
        let after = e.hot.len() as u32;
        if rel_hot_off > before && rel_hot_off <= after {
            return (cur, step_idx);
        }
        cur += slots;
    }
    (start_pc, 0)
}

/// An assembled x86-64 code unit (backed by pooled strict-W^X `NativeCodeBuffer` on `x86_64`).
struct AssembledUnit {
    #[cfg(all(target_arch = "x86_64", unix))]
    native: x64::NativeCodeBuffer,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    bytes: Vec<u8>,
    pc_offsets: Vec<u32>,
    /// `(hot_off, start_pc, insn_count)` sorted strictly ascending by `hot_off`.
    block_entries: Vec<(u32, u32, u32)>,
    num_slots: usize,
}

impl AssembledUnit {
    fn code_len(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        { self.native.len() }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        { self.bytes.len() }
    }

    fn code_bytes(&self) -> &[u8] {
        #[cfg(all(target_arch = "x86_64", unix))]
        { self.native.as_slice() }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        { &self.bytes }
    }

    fn mem_size(&self) -> usize {
        let code_mem = {
            #[cfg(all(target_arch = "x86_64", unix))]
            { (self.native.len().max(1) + 4095) & !4095 }
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            { self.bytes.len() }
        };
        code_mem
            .saturating_add(self.pc_offsets.len().saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(
                self.block_entries
                    .len()
                    .saturating_mul(std::mem::size_of::<(u32, u32, u32)>()),
            )
    }

    unsafe fn execute_at_start(
        &self,
        ctx: &mut SbpfJitContext,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        pass_callx: bool,
    ) -> Result<(), x64::HardwareTrap> {
        ctx.trampoline_ptr = trampoline as usize as u64;
        ctx.num_slots = self.num_slots as u64;
        ctx.compile_cb = 0;
        ctx.compile_data = 0;
        ctx.callx_table = if pass_callx && !self.pc_offsets.is_empty() {
            self.pc_offsets.as_ptr() as u64
        } else {
            0
        };
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.native.call(ctx as *mut SbpfJitContext as *mut u8);
            Ok(())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            x64::exec_x64_bytes(&self.bytes, ctx as *mut SbpfJitContext as u64, trampoline)
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ColdBlockKind {
    Normal,
    EarlyExit,
    Panic,
}

/// Ball-Larus (PLDI '93) static cold-block classifier (pure byte scan, 0 symbol lookups!):
/// - `Panic`: <= 8 insns (at most 1 `Ja` hop) ending in `sol_panic` or `abort`.
/// - `EarlyExit`: <= 6 insns (at most 1 `Ja` hop) ending in `0x95` (`EXIT`, typical `Result::?` Err).
/// - `Normal`: anything else.
#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
fn classify_cold_block(
    text: &[u8],
    n: usize,
    start_pc: usize,
    disable_lddw: bool,
    static_syscalls: bool,
    abort_hash: u32,
    panic_hash: u32,
) -> ColdBlockKind {
    let mut cur = start_pc;
    let mut steps = 0usize;
    let mut hops = 0usize;
    while cur < n && steps < 8 {
        let off = cur * 8;
        let opc = text[off];
        if CONTROL_OP_LUT[opc as usize] == 0 {
            cur += 1;
            steps += 1;
            continue;
        }
        if opc == 0x18 {
            cur += if disable_lddw { 1 } else { 2 };
            steps += 1;
            continue;
        }
        if opc == 0x05 && hops == 0 {
            let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
            let tgt = (cur as isize) + 1 + (o16 as isize);
            if tgt >= 0 && (tgt as usize) < n {
                cur = tgt as usize;
                hops += 1;
                steps += 1;
                continue;
            }
            return ColdBlockKind::Normal;
        }
        if opc == 0x95 && steps < 6 {
            return ColdBlockKind::EarlyExit;
        }
        if opc == 0x85 {
            let src = text[off + 1] >> 4;
            let imm_u = u32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
            if (!static_syscalls || src == 0) && (imm_u == abort_hash || imm_u == panic_hash) {
                return ColdBlockKind::Panic;
            }
        }
        return ColdBlockKind::Normal;
    }
    ColdBlockKind::Normal
}

/// Dual-mapped strict-W^X demand-driven trace/superblock lazy arena for `SbpfCompiledProgram` on `x86_64`.
///
/// Zero-allocation literature architecture:
/// - **Dual-mapped W^X (`memfd_create` RW + RX aliases)**: 0 `mprotect` syscalls, 0 TLB shootdowns,
///   16-byte tight packing, and 2 ns direct caller `jmp`/`jcc`/`call` `rel32` backpatching.
/// - **Pooled arena + cached shared preamble**: 0 allocations, 0 `mprotect`, and 0 preamble
///   re-emission across ELFs with matching `SbpfCompileConfig`!
/// - **Single-pass in-place displacement resolution + two-slice `append_two_and_patch`**: 0
///   `fixups_hot`, 0 `self_patches`, 0 `hot.extend(cold)`, and O(1) bit-packed `seen_gen` lookup!
/// - **L1-resident 256-entry `sym_cache`** + **Ball-Larus (PLDI '93) panic/early-exit skip +
///   branch inversion + bounded speculation depth (`MAX_SPEC_DEPTH = 2`)**.
/// - **Direct in-JIT `Runtime_CompileLazy` (`CTX_COMPILE_CB_OFF`)**: compiles misses without
///   tearing down the hardware `CALL`/`RET` stack or bouncing through `LBL_EPILOGUE`/`call_trampoline`.
#[cfg(all(target_arch = "x86_64", unix))]
struct LazySbpfArena {
    arena: x64::DualMappedLazyArena,
    trampoline_addr: u64,
    helper_addrs: [u64; NUM_GLOBAL_LBLS],
    preamble_cfg: Option<SbpfCompileConfig>,
    preamble_len: usize,
    num_slots: usize,
    /// `0` = uncompiled; `bit 31 == 1` = uncompiled with intrusive head into `pending_nodes`;
    /// `(val as i32) > 0` = compiled arena-relative byte offset.
    pc_offsets: Vec<u32>,
    dirty_pcs: Vec<usize>,
    /// `(arena_rel_hot_off, start_pc, insn_count)` strictly increasing by `arena_rel_hot_off`.
    block_entries: Vec<(u32, u32, u32)>,
    /// Flat intrusive linked-list nodes `(caller_arena_rel_off, next_tagged_head)`.
    pending_nodes: Vec<(u32, u32)>,
    /// 4 KB L1-resident direct-mapped cache `(hash -> syscall target | internal pc | unresolved)`.
    sym_cache: [SymCacheEntry; 256],
    batch_count: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for LazySbpfArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl LazySbpfArena {
    const ARENA_CAP_BYTES: usize = 4 * 1024 * 1024;

    /// Acquire a pooled arena (0 allocs, 0 zeroing, reuses shared preamble when `cfg` matches)
    /// AND compile Trace #1 (`start_pc`).
    fn init_and_compile_first(
        cfg: SbpfCompileConfig,
        num_slots: usize,
        start_pc: usize,
        text: &[u8],
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<(Self, u64), SbpfCompileError> {
        let mut this = acquire_pooled_lazy_arena(num_slots)?;
        let reuse_preamble =
            this.preamble_cfg == Some(cfg) && this.preamble_len > 0 && this.arena.is_dual_mapped();
        if !reuse_preamble && this.preamble_len > 0 {
            if let Err(err) = this.arena.reset() {
                release_pooled_lazy_arena(this);
                return Err(SbpfCompileError::AllocationFailed(err));
            }
            this.preamble_cfg = None;
            this.preamble_len = 0;
        }
        match this.compile_region_batch(
            cfg,
            start_pc,
            text,
            resolve_syscall,
            lookup_internal,
            !reuse_preamble,
            false,
            true,
        ) {
            Ok(body_addr) => Ok((this, body_addr)),
            Err(e) => {
                release_pooled_lazy_arena(this);
                Err(e)
            }
        }
    }

    fn emit_preamble_into(cfg: SbpfCompileConfig, e: &mut FastEmitter) {
        // Shared entry trampoline at offset 0 (`extern "C" fn(ctx: *mut u8, body_addr: u64)`).
        // Standard System V AMD64 frame pointer prologue (`push rbp; mov rbp, rsp`):
        // `[rbp + 8]` = caller return address, `[rbp + 0]` = saved caller `rbp`,
        // `[rbp - 48]` = active guest `r10` slot (7 pushes + 8B retaddr = 64B, 16-byte aligned).
        e.emit_hot_all(&[
            X64Insn::PushReg(Reg::Rbp),
            X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
            X64Insn::PushReg(Reg::Rbx),
            X64Insn::PushReg(Reg::R12),
            X64Insn::PushReg(Reg::R13),
            X64Insn::PushReg(Reg::R14),
            X64Insn::PushReg(Reg::R15),
            X64Insn::PushReg(Reg::Rax),
            X64Insn::MovRR64(Reg::Rax, Reg::Rsi),
            X64Insn::MovRR64(Reg::R15, Reg::Rdi),
            X64Insn::Store64(Reg::R15, Reg::Rsp, CTX_HOST_RSP_OFF),
        ]);
        e.lea_label_hot(Reg::Rcx, LBL_DEOPT_RETURN);
        e.emit_hot(X64Insn::PushReg(Reg::Rcx));
        emit_load_guest_regs_hot(cfg, e);
        e.emit_hot(X64Insn::JmpReg(Reg::Rax));

        emit_all_helpers_hot(cfg, e, true);

        let global_offs = e.global_offs;
        let local_offs = &e.local_offs;
        let hot_ptr = e.hot.as_mut_ptr();
        for &(patch_off, lbl) in &e.fixups_hot {
            let tgt = if (lbl as usize) < NUM_GLOBAL_LBLS {
                global_offs[lbl as usize]
            } else {
                local_offs[(lbl - LBL_LOCAL_BASE) as usize]
            };
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            unsafe {
                std::ptr::write_unaligned(
                    hot_ptr.add(patch_off as usize) as *mut u32,
                    (rel as u32).to_le(),
                );
            }
        }
        e.fixups_hot.clear();
        e.local_offs.clear();
    }

    fn compile_block(
        &mut self,
        cfg: SbpfCompileConfig,
        start_pc: usize,
        text: &[u8],
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
        allow_wrap: bool,
        allow_patch: bool,
    ) -> Result<u64, SbpfCompileError> {
        self.compile_region_batch(
            cfg,
            start_pc,
            text,
            resolve_syscall,
            lookup_internal,
            false,
            allow_wrap,
            allow_patch,
        )
    }

    fn compile_region_batch(
        &mut self,
        cfg: SbpfCompileConfig,
        start_pc: usize,
        text: &[u8],
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
        include_preamble: bool,
        allow_wrap: bool,
        allow_patch: bool,
    ) -> Result<u64, SbpfCompileError> {
        let dual_mapped = self.arena.is_dual_mapped();
        let max_batch_blocks: usize = if dual_mapped { 64 } else { 128 };
        let max_batch_insns: usize = if dual_mapped { 768 } else { 1536 };
        let max_inline_call_depth: u8 = if dual_mapped { 3 } else { 2 };
        let abort_hash = crate::syscalls::SYSCALL_HASHES.abort;
        let panic_hash = crate::syscalls::SYSCALL_HASHES.sol_panic;

        let n = self.num_slots;
        let ver = cfg.version;
        let enable_jmp32 = ver.enable_jmp32();
        let disable_lddw = ver.disable_lddw();
        let static_syscalls = ver.static_syscalls();

        // Borrow `LAZY_SCRATCH` in-place (ZERO struct/Vec moves, ZERO allocations!).
        let wrap_needed: Result<Option<u64>, SbpfCompileError> = LAZY_SCRATCH.with(|cell| {
            let mut scratch_ref = cell.borrow_mut();
            let scratch = &mut *scratch_ref;

            if scratch.seen_gen.len() < n {
                scratch.seen_gen.resize(n, 0);
            }
            scratch.cur_gen = scratch.cur_gen.wrapping_add(1) & 0x00FF_FFFF;
            if scratch.cur_gen == 0 {
                scratch.seen_gen.fill(0);
                scratch.cur_gen = 1;
            }
            let gen_tag = scratch.cur_gen << 8;
            let seen_gen = &mut scratch.seen_gen;
            let queue = &mut scratch.queue;
            let leaders = &mut scratch.leaders;
            let e = &mut scratch.emitter;
            queue.clear();
            leaders.clear();

            if start_pc < n {
                seen_gen[start_pc] = gen_tag;
                queue.push_back((start_pc, 0u8, true));
            }
            let mut total_insns = 0usize;

            // Pass 1: Fast LUT-accelerated trace discovery + Ball-Larus panic/early-exit skip.
            while let Some((b_start, call_depth, is_uncond)) = queue.pop_front() {
                if b_start >= n || (self.pc_offsets[b_start] as i32) > 0 {
                    continue;
                }
                if leaders.len() >= max_batch_blocks
                    || (total_insns >= max_batch_insns && !leaders.is_empty())
                {
                    break;
                }
                leaders.push(b_start);
                let mut cur = b_start;
                let mut blk_insns = 0usize;
                let mut terminated = false;
                while cur < n
                    && blk_insns < MAX_LAZY_BLOCK_INSNS
                    && (total_insns < max_batch_insns || blk_insns == 0)
                {
                    if cur != b_start
                        && ((self.pc_offsets[cur] as i32) > 0
                            || (seen_gen[cur] & !0xFF) == gen_tag)
                    {
                        break;
                    }
                    let off = cur * 8;
                    let opc = text[off];
                    if CONTROL_OP_LUT[opc as usize] == 0 {
                        cur += 1;
                        blk_insns += 1;
                        total_insns += 1;
                        continue;
                    }
                    if opc == 0x18 {
                        if !disable_lddw {
                            if cur + 1 >= n {
                                terminated = true;
                                break;
                            }
                            cur += 2;
                        } else {
                            cur += 1;
                        }
                        blk_insns += 1;
                        total_insns += 1;
                        continue;
                    }
                    if opc == 0xd4 || opc == 0xdc {
                        let imm_u = u32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
                        cur += 1;
                        blk_insns += 1;
                        total_insns += 1;
                        if imm_u != 16 && imm_u != 32 && imm_u != 64 {
                            terminated = true;
                            break;
                        }
                        continue;
                    }
                    let cls = opc & 0x07;
                    if cls == 0x05 {
                        blk_insns += 1;
                        total_insns += 1;
                        terminated = true;
                        let next_pc = cur + 1;
                        if opc == 0x05 {
                            let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
                            let tgt = (cur as isize) + 1 + (o16 as isize);
                            if tgt >= 0 && (tgt as usize) < n {
                                let t = tgt as usize;
                                if (self.pc_offsets[t] as i32) <= 0
                                    && (seen_gen[t] & !0xFF) != gen_tag
                                {
                                    seen_gen[t] = gen_tag;
                                    queue.push_back((t, call_depth, is_uncond));
                                }
                            }
                        } else if opc == 0x85 {
                            let src = text[off + 1] >> 4;
                            let imm_u =
                                u32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
                            let (is_sys, call_tgt) = if !static_syscalls {
                                let (tag, val) = resolve_call_cached(
                                    &mut self.sym_cache,
                                    imm_u,
                                    resolve_syscall,
                                    lookup_internal,
                                );
                                if tag == SYM_CACHE_TAG_SYSCALL {
                                    (true, None)
                                } else if tag == SYM_CACHE_TAG_INTERNAL {
                                    (false, Some(val as usize))
                                } else {
                                    (false, None)
                                }
                            } else if src == 0 {
                                let (tag, _) = resolve_call_cached(
                                    &mut self.sym_cache,
                                    imm_u,
                                    resolve_syscall,
                                    &|_| None,
                                );
                                (tag == SYM_CACHE_TAG_SYSCALL, None)
                            } else if src == 1 {
                                let tgt = (cur as i64)
                                    .saturating_add(1)
                                    .saturating_add((imm_u as i32) as i64);
                                if tgt >= 0 && (tgt as usize) < n {
                                    (false, Some(tgt as usize))
                                } else {
                                    (false, None)
                                }
                            } else {
                                (false, None)
                            };
                            if is_sys {
                                if imm_u != abort_hash
                                    && imm_u != panic_hash
                                    && next_pc < n
                                    && (self.pc_offsets[next_pc] as i32) <= 0
                                    && (seen_gen[next_pc] & !0xFF) != gen_tag
                                {
                                    seen_gen[next_pc] = gen_tag;
                                    queue.push_back((next_pc, call_depth, is_uncond));
                                }
                            } else {
                                if next_pc < n
                                    && (self.pc_offsets[next_pc] as i32) <= 0
                                    && (seen_gen[next_pc] & !0xFF) != gen_tag
                                {
                                    seen_gen[next_pc] = gen_tag;
                                    queue.push_back((next_pc, call_depth, is_uncond));
                                }
                                if is_uncond && call_depth < max_inline_call_depth {
                                    if let Some(t) = call_tgt {
                                        if t < n
                                            && (self.pc_offsets[t] as i32) <= 0
                                            && (seen_gen[t] & !0xFF) != gen_tag
                                        {
                                            seen_gen[t] = gen_tag;
                                            queue.push_back((t, call_depth + 1, true));
                                        }
                                    }
                                }
                            }
                        } else if opc == 0x8d {
                            if next_pc < n
                                && (self.pc_offsets[next_pc] as i32) <= 0
                                && (seen_gen[next_pc] & !0xFF) != gen_tag
                            {
                                seen_gen[next_pc] = gen_tag;
                                queue.push_back((next_pc, call_depth, false));
                            }
                        } else if opc != 0x95 {
                            // Jcc64
                            let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
                            let tgt = (cur as isize) + 1 + (o16 as isize);
                            let tgt_in = if tgt >= 0 && (tgt as usize) < n {
                                Some(tgt as usize)
                            } else {
                                None
                            };
                            if dual_mapped {
                                // Split intra-block backward loop headers cleanly on Batch 1 so
                                // single-block memory loops qualify for preheader translation hoisting
                                // without an extra lazy batch or duplicated loop body.
                                if o16 < 0 {
                                    if let Some(t) = tgt_in {
                                        if t > b_start
                                            && t <= cur
                                            && (self.pc_offsets[t] as i32) <= 0
                                            && (seen_gen[t] & !0xFF) != gen_tag
                                        {
                                            seen_gen[t] = gen_tag;
                                            queue.push_front((t, call_depth, is_uncond));
                                        }
                                    }
                                }
                                let ft_kind = if next_pc < n {
                                    classify_cold_block(
                                        text,
                                        n,
                                        next_pc,
                                        disable_lddw,
                                        static_syscalls,
                                        abort_hash,
                                        panic_hash,
                                    )
                                } else {
                                    ColdBlockKind::Normal
                                };
                                if ft_kind == ColdBlockKind::Panic {
                                    if let Some(t) = tgt_in {
                                        if (self.pc_offsets[t] as i32) <= 0
                                            && (seen_gen[t] & !0xFF) != gen_tag
                                        {
                                            seen_gen[t] = gen_tag;
                                            queue.push_back((t, call_depth, is_uncond));
                                        }
                                    }
                                } else {
                                    let tgt_kind = tgt_in.map_or(ColdBlockKind::Normal, |t| {
                                        classify_cold_block(
                                            text,
                                            n,
                                            t,
                                            disable_lddw,
                                            static_syscalls,
                                            abort_hash,
                                            panic_hash,
                                        )
                                    });
                                    if ft_kind == ColdBlockKind::EarlyExit
                                        && tgt_kind == ColdBlockKind::Normal
                                    {
                                        if let Some(t) = tgt_in {
                                            if (self.pc_offsets[t] as i32) <= 0
                                                && (seen_gen[t] & !0xFF) != gen_tag
                                            {
                                                seen_gen[t] = gen_tag;
                                                queue.push_back((t, call_depth, is_uncond));
                                            }
                                        }
                                    } else {
                                        let next_uncond = if tgt_kind == ColdBlockKind::Panic
                                            || (tgt_kind == ColdBlockKind::EarlyExit
                                                && ft_kind == ColdBlockKind::Normal)
                                        {
                                            is_uncond
                                        } else {
                                            false
                                        };
                                        if next_pc < n
                                            && (self.pc_offsets[next_pc] as i32) <= 0
                                            && (seen_gen[next_pc] & !0xFF) != gen_tag
                                        {
                                            seen_gen[next_pc] = gen_tag;
                                            queue.push_back((next_pc, call_depth, next_uncond));
                                        }
                                    }
                                }
                            } else {
                                if next_pc < n
                                    && (self.pc_offsets[next_pc] as i32) <= 0
                                    && (seen_gen[next_pc] & !0xFF) != gen_tag
                                {
                                    seen_gen[next_pc] = gen_tag;
                                    queue.push_back((next_pc, call_depth, false));
                                }
                                if let Some(t) = tgt_in {
                                    if (self.pc_offsets[t] as i32) <= 0
                                        && (seen_gen[t] & !0xFF) != gen_tag
                                    {
                                        seen_gen[t] = gen_tag;
                                        queue.push_back((t, call_depth, false));
                                    }
                                }
                            }
                        }
                        break;
                    } else if cls == 0x06 && enable_jmp32 {
                        blk_insns += 1;
                        total_insns += 1;
                        terminated = true;
                        let next_pc = cur + 1;
                        let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
                        let tgt = (cur as isize) + 1 + (o16 as isize);
                        let tgt_in = if tgt >= 0 && (tgt as usize) < n {
                            Some(tgt as usize)
                        } else {
                            None
                        };
                        if dual_mapped {
                            let ft_kind = if next_pc < n {
                                classify_cold_block(
                                    text,
                                    n,
                                    next_pc,
                                    disable_lddw,
                                    static_syscalls,
                                    abort_hash,
                                    panic_hash,
                                )
                            } else {
                                ColdBlockKind::Normal
                            };
                            if ft_kind == ColdBlockKind::Panic {
                                if let Some(t) = tgt_in {
                                    if (self.pc_offsets[t] as i32) <= 0
                                        && (seen_gen[t] & !0xFF) != gen_tag
                                    {
                                        seen_gen[t] = gen_tag;
                                        queue.push_back((t, call_depth, is_uncond));
                                    }
                                }
                            } else {
                                let tgt_kind = tgt_in.map_or(ColdBlockKind::Normal, |t| {
                                    classify_cold_block(
                                        text,
                                        n,
                                        t,
                                        disable_lddw,
                                        static_syscalls,
                                        abort_hash,
                                        panic_hash,
                                    )
                                });
                                if ft_kind == ColdBlockKind::EarlyExit
                                    && tgt_kind == ColdBlockKind::Normal
                                {
                                    if let Some(t) = tgt_in {
                                        if (self.pc_offsets[t] as i32) <= 0
                                            && (seen_gen[t] & !0xFF) != gen_tag
                                        {
                                            seen_gen[t] = gen_tag;
                                            queue.push_back((t, call_depth, is_uncond));
                                        }
                                    }
                                } else {
                                    let next_uncond = if tgt_kind == ColdBlockKind::Panic
                                        || (tgt_kind == ColdBlockKind::EarlyExit
                                            && ft_kind == ColdBlockKind::Normal)
                                    {
                                        is_uncond
                                    } else {
                                        false
                                    };
                                    if next_pc < n
                                        && (self.pc_offsets[next_pc] as i32) <= 0
                                        && (seen_gen[next_pc] & !0xFF) != gen_tag
                                    {
                                        seen_gen[next_pc] = gen_tag;
                                        queue.push_back((next_pc, call_depth, next_uncond));
                                    }
                                }
                            }
                        } else {
                            if next_pc < n
                                && (self.pc_offsets[next_pc] as i32) <= 0
                                && (seen_gen[next_pc] & !0xFF) != gen_tag
                            {
                                seen_gen[next_pc] = gen_tag;
                                queue.push_back((next_pc, call_depth, false));
                            }
                            if let Some(t) = tgt_in {
                                if (self.pc_offsets[t] as i32) <= 0
                                    && (seen_gen[t] & !0xFF) != gen_tag
                                {
                                    seen_gen[t] = gen_tag;
                                    queue.push_back((t, call_depth, false));
                                }
                            }
                        }
                        break;
                    } else {
                        cur += 1;
                        blk_insns += 1;
                        total_insns += 1;
                    }
                }
                if !terminated
                    && cur < n
                    && (self.pc_offsets[cur] as i32) <= 0
                    && (seen_gen[cur] & !0xFF) != gen_tag
                {
                    seen_gen[cur] = gen_tag;
                    queue.push_back((cur, call_depth, is_uncond));
                }
            }

            leaders.sort_unstable();
            leaders.dedup();
            let num_leaders = leaders.len();
            debug_assert!(num_leaders <= 255);
            // Pack `(gen_tag | (idx + 1))` directly into `seen_gen` for O(1) leader lookup (0 binary_search!).
            for (idx, &b_start) in leaders.iter().enumerate() {
                seen_gen[b_start] = gen_tag | ((idx + 1) as u32);
            }
            let start_idx = ((seen_gen[start_pc] & 0xFF) - 1) as usize;

            // Pass 2: Zero-move, single-pass in-place-resolved streaming emission.
            let block_hot_offs = &mut scratch.block_hot_offs;
            block_hot_offs.clear();
            block_hot_offs.reserve(num_leaders);

            let dst_rx = self.arena.next_rx_addr();
            let arena_base = self.arena.base_addr();
            let existing_ptr = if include_preamble {
                std::ptr::null()
            } else {
                self.pc_offsets.as_ptr()
            };
            e.reset_lazy_batch(
                n,
                existing_ptr,
                total_insns,
                include_preamble,
                dual_mapped,
                dst_rx,
                arena_base,
                &self.helper_addrs,
                seen_gen.as_ptr(),
                gen_tag,
                block_hot_offs.as_ptr(),
            );
            let mut pre_len = 0usize;
            if include_preamble {
                Self::emit_preamble_into(cfg, e);
                pre_len = e.hot.len();
            }

            for idx in 0..num_leaders {
                let b_start = leaders[idx];
                let next_leader = leaders.get(idx + 1).copied();
                let loop_limit = next_leader.unwrap_or(n).min(b_start.saturating_add(65));
                if let Some(plan) = analyze_memory_loop(cfg, text, n, b_start, loop_limit, true) {
                    let body_uncompiled = (b_start + 1..=plan.end_pc)
                        .all(|p| (self.pc_offsets[p] as i32) <= 0);
                    if body_uncompiled {
                        let preheader_off = e.hot.len() as u32;
                        block_hot_offs.push(preheader_off);
                        e.lazy_cur_leader_idx = idx;
                        emit_loop_optimized_block(
                            cfg,
                            text,
                            n,
                            &plan,
                            next_leader,
                            resolve_syscall,
                            lookup_internal,
                            Some(&mut self.sym_cache),
                            e,
                        );
                        continue;
                    }
                }
                let (block_hot_off, k_patch_pos) = begin_streaming_block(e, b_start);
                block_hot_offs.push(block_hot_off);
                e.lazy_cur_leader_idx = idx;

                let mut cur = b_start;
                let mut step_idx = 0u32;
                let mut terminated = false;
                while cur < n && (step_idx as usize) < MAX_LAZY_BLOCK_INSNS {
                    if cur != b_start {
                        if (self.pc_offsets[cur] as i32) > 0 {
                            break;
                        }
                        if let Some(nl) = next_leader {
                            if cur >= nl {
                                break;
                            }
                        }
                    }
                    let (slots, is_term) = emit_sbpf_insn(
                        cfg,
                        text,
                        n,
                        cur,
                        next_leader,
                        resolve_syscall,
                        lookup_internal,
                        Some(&mut self.sym_cache),
                        e,
                    );
                    cur += slots;
                    step_idx += 1;
                    if is_term {
                        terminated = true;
                        break;
                    }
                }
                if !terminated {
                    emit_transfer(e, cur as isize, next_leader);
                }
                finish_streaming_block(e, block_hot_off, b_start, step_idx, k_patch_pos);
            }

            // Pass 3: Resolve ONLY forward intra-batch edges directly by `tgt_idx` (0 binary_search!).
            let hot_ptr = e.hot.as_mut_ptr();
            for &(patch_off, tgt_idx) in &e.lazy_batch_internal_edges {
                let tgt_hot_off = block_hot_offs[tgt_idx];
                let rel = (tgt_hot_off as i64 - (patch_off as i64 + 4)) as i32;
                unsafe {
                    std::ptr::write_unaligned(
                        hot_ptr.add(patch_off as usize) as *mut u32,
                        (rel as u32).to_le(),
                    );
                }
            }

            let hot_len = e.hot.len() as u32;
            for &(patch_off, cold_tgt) in &e.fixups_hot_to_cold {
                let tgt = hot_len + cold_tgt;
                let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
                unsafe {
                    std::ptr::write_unaligned(
                        hot_ptr.add(patch_off as usize) as *mut u32,
                        (rel as u32).to_le(),
                    );
                }
            }

            // Resolve cold stub jumps directly in `e.cold` (0 `self_patches`, 0 `hot.extend(cold)`!).
            if !e.cold.is_empty() {
                let cold_ptr = e.cold.as_mut_ptr();
                if include_preamble {
                    let global_offs = e.global_offs;
                    for &(patch_off, lbl) in &e.fixups_cold {
                        if (lbl as usize) < NUM_GLOBAL_LBLS {
                            let tgt = global_offs[lbl as usize];
                            let abs_patch = hot_len + patch_off;
                            let rel = (tgt as i64 - (abs_patch as i64 + 4)) as i32;
                            unsafe {
                                std::ptr::write_unaligned(
                                    cold_ptr.add(patch_off as usize) as *mut u32,
                                    (rel as u32).to_le(),
                                );
                            }
                        }
                    }
                } else {
                    for &(patch_off, lbl) in &e.fixups_cold {
                        if (lbl as usize) < NUM_GLOBAL_LBLS {
                            let tgt_rx = self.helper_addrs[lbl as usize];
                            let next_ip = dst_rx + (hot_len as u64) + (patch_off as u64) + 4;
                            let rel = ((tgt_rx as i64) - (next_ip as i64)) as i32;
                            unsafe {
                                std::ptr::write_unaligned(
                                    cold_ptr.add(patch_off as usize) as *mut u32,
                                    (rel as u32).to_le(),
                                );
                            }
                        }
                    }
                }
            }
            debug_assert!(e.fixups_hot.is_empty());

            // Walk intrusive bit-31 pending patch lists (O(1), 0 HashMap, 0 alloc!).
            let incoming = &mut scratch.incoming_patches;
            incoming.clear();
            if dual_mapped && allow_patch && !self.pending_nodes.is_empty() {
                for (idx, &b_start) in leaders.iter().enumerate() {
                    let mut cur = self.pc_offsets[b_start];
                    if (cur & PENDING_TAG) != 0 {
                        let local_tgt_off = block_hot_offs[idx] as usize;
                        while (cur & PENDING_TAG) != 0 {
                            let (caller_rel_off, next) =
                                self.pending_nodes[(cur & PENDING_MASK) as usize];
                            incoming.push((caller_rel_off as usize, local_tgt_off));
                            cur = next;
                        }
                    }
                }
            }

            let (dst_addr, wrapped) = self
                .arena
                .append_two_and_patch(&e.hot, &e.cold, incoming)
                .map_err(SbpfCompileError::AllocationFailed)?;

            if wrapped {
                return Ok(None);
            }
            debug_assert_eq!(dst_addr, dst_rx);

            if include_preamble {
                self.trampoline_addr = dst_addr;
                for lbl in 0..NUM_GLOBAL_LBLS {
                    self.helper_addrs[lbl] = dst_addr + (e.global_offs[lbl] as u64);
                }
                self.preamble_len = pre_len;
                self.preamble_cfg = Some(cfg);
            }
            self.batch_count += 1;

            let batch_base_off = (dst_addr - arena_base) as u32;
            for (idx, &b_start) in leaders.iter().enumerate() {
                let abs_off = batch_base_off + block_hot_offs[idx];
                let prev = self.pc_offsets[b_start];
                if prev == 0 {
                    self.dirty_pcs.push(b_start);
                }
                self.pc_offsets[b_start] = abs_off;
            }
            for &(local_off, b_start, insn_cnt) in &e.block_entries {
                self.block_entries
                    .push((batch_base_off + local_off, b_start, insn_cnt));
            }
            if dual_mapped {
                for &(hot_patch_off, target_pc) in &e.lazy_batch_pending_edges {
                    let cur = self.pc_offsets[target_pc];
                    if (cur as i32) <= 0 {
                        let node_idx = self.pending_nodes.len() as u32;
                        if node_idx < PENDING_MASK {
                            let arena_rel_off = batch_base_off + hot_patch_off;
                            self.pending_nodes.push((arena_rel_off, cur));
                            if cur == 0 {
                                self.dirty_pcs.push(target_pc);
                            }
                            self.pc_offsets[target_pc] = PENDING_TAG | node_idx;
                        }
                    }
                }
            }

            if scratch.seen_gen.len() > 2_000_000 {
                scratch.seen_gen.clear();
                scratch.seen_gen.shrink_to_fit();
            }
            Ok(Some(dst_addr + (block_hot_offs[start_idx] as u64)))
        });

        match wrap_needed? {
            Some(addr) => Ok(addr),
            None => {
                if !allow_wrap {
                    return Err(SbpfCompileError::AllocationFailed(
                        "lazy trace exceeds arena capacity",
                    ));
                }
                self.arena
                    .reset()
                    .map_err(SbpfCompileError::AllocationFailed)?;
                self.preamble_cfg = None;
                self.preamble_len = 0;
                for &pc in &self.dirty_pcs {
                    self.pc_offsets[pc] = 0;
                }
                self.dirty_pcs.clear();
                self.block_entries.clear();
                self.pending_nodes.clear();
                self.compile_region_batch(
                    cfg,
                    start_pc,
                    text,
                    resolve_syscall,
                    lookup_internal,
                    true,
                    false,
                    true,
                )
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
struct LazyCompileEnv<'a> {
    prog: &'a SbpfCompiledProgram,
    text: &'a [u8],
    resolve_syscall: &'a dyn Fn(u32) -> Option<u64>,
    lookup_internal: &'a dyn Fn(u32) -> Option<usize>,
}

/// Direct in-JIT lazy compilation callback (`Runtime_CompileLazy`): compiles the missing trace
/// straight into `DualMappedLazyArena` without unwinding `CALL`/`RET` or exiting to Rust!
#[cfg(all(target_arch = "x86_64", unix))]
unsafe extern "C" fn lazy_compile_cb(ctx_ptr: u64, target_pc: u64) -> u64 {
    let ctx = &*(ctx_ptr as *const SbpfJitContext);
    if ctx.compile_data == 0 {
        return 0;
    }
    let env = &*(ctx.compile_data as *const LazyCompileEnv<'_>);
    let pc = target_pc as usize;
    if pc >= env.prog.num_slots {
        return 0;
    }
    let mut guard = env.prog.lazy_arena.lock().unwrap_or_else(|e| e.into_inner());
    let Some(lazy) = guard.as_mut() else {
        return 0;
    };
    let existing = lazy.pc_offsets[pc];
    if (existing as i32) > 0 {
        return lazy.arena.base_addr() + (existing as u64);
    }
    let active = env
        .prog
        .lazy_active_depth
        .load(std::sync::atomic::Ordering::Relaxed);
    match lazy.compile_block(
        env.prog.cfg,
        pc,
        env.text,
        env.resolve_syscall,
        env.lookup_internal,
        false,
        active <= 1,
    ) {
        Ok(body_addr) => body_addr,
        Err(_) => 0,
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
    #[cfg(all(target_arch = "x86_64", unix))]
    lazy_active_depth: std::sync::atomic::AtomicUsize,
    /// Keyed by `(start_pc, single_step, use_stack_fast)`.
    adhoc_cache: Mutex<HashMap<(usize, bool, bool), Arc<AssembledUnit>>>,
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for SbpfCompiledProgram {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.lazy_arena.lock() {
            if let Some(a) = guard.take() {
                release_pooled_lazy_arena(a);
            }
        }
    }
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
        Self::compile_borrowed_with_resolved_syscalls(
            cfg,
            text,
            entry_pc,
            lazy,
            &|h| lookup_syscall(h).then_some(u64::from(h)),
            lookup_internal,
        )
    }

    /// Zero-copy compilation with **compile-time syscall target resolution**: `resolve_syscall(hash)`
    /// returns `Some(target_u64)` (e.g. direct 64-bit `BuiltinFunction` pointer) baked directly
    /// into emitted `movabs rax, target_u64` at every syscall site, eliminating per-call runtime
    /// `FunctionRegistry::lookup_by_key` overhead!
    pub fn compile_borrowed_with_resolved_syscalls(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lazy: bool,
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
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
                #[cfg(all(target_arch = "x86_64", unix))]
                lazy_active_depth: std::sync::atomic::AtomicUsize::new(0),
                adhoc_cache: Mutex::new(HashMap::new()),
            });
        }

        let mut sym_cache = [SymCacheEntry::EMPTY; 256];
        let (leaders, lddw_second_slots) = scan_leaders(
            cfg.version,
            text,
            num_slots,
            entry_pc,
            resolve_syscall,
            lookup_internal,
            &mut sym_cache,
        )?;

        let (scratch_hot, scratch_fixups) = EAGER_SCRATCH.with(|s| {
            let mut b = s.borrow_mut();
            (std::mem::take(&mut b.hot), std::mem::take(&mut b.fixups))
        });

        let mut e = FastEmitter::new_eager(num_slots, scratch_hot, scratch_fixups, true);

        // Offset 0: jump over shared helpers to entry prologue + dynamic dispatch.
        let entry_lbl = e.fresh_local();
        e.jmp_hot(entry_lbl);
        emit_all_helpers_hot(cfg, &mut e, true);

        e.define_hot(entry_lbl);
        emit_prologue(cfg, &mut e);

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
            X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
        ]);
        e.jcc_hot(Cond::E, miss);
        e.emit_hot_all(&[
            X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
            X64Insn::ShlImm64(Reg::Rdx, 2),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
            X64Insn::Load32(Reg::Rdx, Reg::Rcx, 0),
            X64Insn::TestRR32(Reg::Rdx, Reg::Rdx),
        ]);
        e.jcc_hot(Cond::E, miss);
        e.lea_code_base_hot(Reg::Rcx);
        e.emit_hot_all(&[X64Insn::AddRR64(Reg::Rcx, Reg::Rdx), X64Insn::JmpReg(Reg::Rcx)]);
        e.define_hot(miss);
        e.emit_hot(X64Insn::StoreMemImm32(
            Reg::R15,
            CTX_EXIT_CODE_OFF,
            EXIT_CODE_CONTINUE,
        ));
        e.jmp_hot(LBL_EPILOGUE);

        // Single-pass fused decode + emit over all basic blocks!
        let mut lddw_idx = 0usize;
        let mut pc = 0usize;
        while pc < num_slots {
            if !get_bit(&leaders, pc) {
                pc += 1;
                continue;
            }
            while lddw_idx < lddw_second_slots.len() && lddw_second_slots[lddw_idx] < pc {
                lddw_idx += 1;
            }
            if lddw_idx < lddw_second_slots.len() && lddw_second_slots[lddw_idx] == pc {
                pc += 1;
                continue;
            }
            let start_pc = pc;
            let mut loop_limit = num_slots.min(start_pc.saturating_add(65));
            for p in (start_pc + 1)..loop_limit {
                if get_bit(&leaders, p) {
                    loop_limit = p;
                    break;
                }
            }
            if let Some(plan) =
                analyze_memory_loop(cfg, text, num_slots, start_pc, loop_limit, true)
            {
                let next_expected = plan.end_pc + 1;
                let ft = if next_expected < num_slots && get_bit(&leaders, next_expected) {
                    while lddw_idx < lddw_second_slots.len()
                        && lddw_second_slots[lddw_idx] < next_expected
                    {
                        lddw_idx += 1;
                    }
                    let is_lddw2 = lddw_second_slots
                        .get(lddw_idx)
                        .is_some_and(|&s| s == next_expected);
                    if is_lddw2 { None } else { Some(next_expected) }
                } else {
                    None
                };
                emit_loop_optimized_block(
                    cfg,
                    text,
                    num_slots,
                    &plan,
                    ft,
                    resolve_syscall,
                    lookup_internal,
                    Some(&mut sym_cache),
                    &mut e,
                );
                pc = next_expected;
                continue;
            }
            let (block_hot_off, k_patch_pos) = begin_streaming_block(&mut e, start_pc);
            let mut cur = start_pc;
            let mut step_idx = 0u32;
            let mut terminated = false;
            while cur < num_slots {
                if cur != start_pc && get_bit(&leaders, cur) {
                    break;
                }
                let next_expected = cur + 1;
                let ft = if next_expected < num_slots && get_bit(&leaders, next_expected) {
                    let is_lddw2 = lddw_second_slots
                        .get(lddw_idx)
                        .is_some_and(|&s| s == next_expected);
                    if is_lddw2 { None } else { Some(next_expected) }
                } else {
                    None
                };
                let (slots, is_term) = emit_sbpf_insn(
                    cfg,
                    text,
                    num_slots,
                    cur,
                    ft,
                    resolve_syscall,
                    lookup_internal,
                    Some(&mut sym_cache),
                    &mut e,
                );
                cur += slots;
                step_idx += 1;
                if is_term {
                    terminated = true;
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
            finish_streaming_block(&mut e, block_hot_off, start_pc, step_idx, k_patch_pos);
            pc = cur;
        }

        // Emit 1-slot trap blocks for every LDDW 2nd slot.
        for pc2 in lddw_second_slots {
            let (block_hot_off, k_patch_pos) = begin_streaming_block(&mut e, pc2);
            emit_trap_hot(&mut e, pc2, LBL_TRAP_UNSUPPORTED);
            finish_streaming_block(&mut e, block_hot_off, pc2, 1, k_patch_pos);
        }

        let (eager_unit, ret_hot, ret_fixups) = e.finalize_into_unit()?;
        EAGER_SCRATCH.with(|s| {
            let mut b = s.borrow_mut();
            if ret_hot.capacity() <= MAX_SCRATCH_CAP {
                b.hot = ret_hot;
            }
            if ret_fixups.capacity() <= MAX_SCRATCH_CAP / 8 {
                b.fixups = ret_fixups;
            }
        });

        Ok(Self {
            cfg,
            num_slots,
            owned_text: None,
            eager_unit: Some(eager_unit),
            #[cfg(all(target_arch = "x86_64", unix))]
            lazy_arena: Mutex::new(None),
            #[cfg(all(target_arch = "x86_64", unix))]
            lazy_active_depth: std::sync::atomic::AtomicUsize::new(0),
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
                guard.as_ref().map_or(0, |a| a.arena.code_bytes())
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
                        .mapped_bytes()
                        .saturating_add(a.num_slots.saturating_mul(std::mem::size_of::<u32>()))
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

    pub fn lazy_batch_count(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let guard = self.lazy_arena.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map_or(0, |a| a.batch_count)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            0
        }
    }

    fn compile_adhoc_unit(
        &self,
        start_pc: usize,
        single_step: bool,
        use_stack_fast: bool,
        text: &[u8],
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
        lookup_internal: &dyn Fn(u32) -> Option<usize>,
    ) -> Result<AssembledUnit, SbpfCompileError> {
        let n = self.num_slots;
        let max_insns = if single_step { 1 } else { MAX_LAZY_BLOCK_INSNS };
        let mut e = FastEmitter::new_compact(n, false, use_stack_fast);
        let entry_lbl = e.fresh_local();
        e.jmp_hot(entry_lbl);
        emit_all_helpers_hot(self.cfg, &mut e, false);
        e.define_hot(entry_lbl);
        emit_prologue(self.cfg, &mut e);

        let (block_hot_off, k_patch_pos) = begin_streaming_block(&mut e, start_pc);
        let mut cur = start_pc;
        let mut step_idx = 0u32;
        let mut terminated = false;
        while cur < n && (step_idx as usize) < max_insns {
            let (slots, is_term) = emit_sbpf_insn(
                self.cfg,
                text,
                n,
                cur,
                None,
                resolve_syscall,
                lookup_internal,
                None,
                &mut e,
            );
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
        finish_streaming_block(&mut e, block_hot_off, start_pc, step_idx, k_patch_pos);
        let (unit, _, _) = e.finalize_into_unit()?;
        Ok(unit)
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
        self.run_with_text_resolved_syscalls(
            ctx,
            start_pc,
            text,
            &|h| lookup_syscall(h).then_some(u64::from(h)),
            lookup_internal,
            trampoline,
        )
    }

    /// Execute with **compile-time syscall target resolution**: `resolve_syscall(hash)` returns
    /// the resolved 64-bit target baked directly into `ctx.syscall_or_op` at syscall callsites
    /// (both eager and lazy paths).
    ///
    /// # Safety
    /// `ctx` must hold valid host region pointers, `user_data`, and `trampoline`.
    pub unsafe fn run_with_text_resolved_syscalls(
        &self,
        ctx: &mut SbpfJitContext,
        start_pc: usize,
        text: &[u8],
        resolve_syscall: &dyn Fn(u32) -> Option<u64>,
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

        // Only use the fast static `[r10+off]` stack path when `stack_bias != 0` (or V3+ which
        // never emits the static stack fast path anyway).
        let stack_fast_ok = self.cfg.version.manual_stack_frame_bump() || ctx.stack_bias != 0;

        let convert_frames_to_vm_r10 =
            |ctx: &mut SbpfJitContext, extra_frames: &mut Vec<JitCallFrame>, ssm: &mut bool| {
                if !*ssm && use_host_r10(self.cfg, stack_fast_ok) && ctx.call_depth > 0 {
                    let depth = ctx.call_depth as usize;
                    let frames_slice: &mut [JitCallFrame] = if extra_frames.is_empty() {
                        let len = depth.min(ctx.frames.len());
                        &mut ctx.frames[..len]
                    } else {
                        let len = depth.min(extra_frames.len());
                        &mut extra_frames[..len]
                    };
                    for fr in frames_slice {
                        fr.saved_r10 = fr.saved_r10.wrapping_sub(ctx.stack_bias);
                    }
                }
                *ssm = true;
            };

        let num_slots = self.num_slots;
        let mut cur_pc = start_pc;
        let mut single_step_mode = false;

        #[derive(Clone, Copy)]
        enum ActiveSource {
            Eager,
            #[cfg(all(target_arch = "x86_64", unix))]
            LazyArena,
            Adhoc { block_hot_off: u32, start_pc: u32, insn_count: u32, stack_fast: bool },
        }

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

            let can_use_eager = stack_fast_ok
                && !single_step_mode
                && self
                    .eager_unit
                    .as_ref()
                    .and_then(|u| u.pc_offsets.get(cur_pc).copied())
                    .is_some_and(|off| off != 0);

            let active_src: ActiveSource;

            if can_use_eager {
                let unit = self.eager_unit.as_ref().unwrap();
                unit.execute_at_start(ctx, trampoline, true)?;
                active_src = ActiveSource::Eager;
            } else {
                #[cfg(all(target_arch = "x86_64", unix))]
                let ran_in_lazy_arena =
                    if stack_fast_ok && !single_step_mode && self.eager_unit.is_none() {
                        let dispatch: Option<(u64, u64, u64)> = {
                            let mut guard = self
                                .lazy_arena
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            if guard.is_none() {
                                match LazySbpfArena::init_and_compile_first(
                                    self.cfg,
                                    num_slots,
                                    cur_pc,
                                    text,
                                    resolve_syscall,
                                    lookup_internal,
                                ) {
                                    Ok((a, body_addr)) => {
                                        let tramp = a.trampoline_addr;
                                        let tbl = a.pc_offsets.as_ptr() as u64;
                                        *guard = Some(a);
                                        Some((tramp, body_addr, tbl))
                                    }
                                    Err(_) => None,
                                }
                            } else if let Some(lazy) = guard.as_mut() {
                                let existing_off = lazy.pc_offsets[cur_pc];
                                if (existing_off as i32) > 0 {
                                    let body_addr = lazy.arena.base_addr() + (existing_off as u64);
                                    Some((
                                        lazy.trampoline_addr,
                                        body_addr,
                                        lazy.pc_offsets.as_ptr() as u64,
                                    ))
                                } else {
                                    let active = self
                                        .lazy_active_depth
                                        .load(std::sync::atomic::Ordering::Relaxed);
                                    let allow_wrap = active == 0;
                                    match lazy.compile_block(
                                        self.cfg,
                                        cur_pc,
                                        text,
                                        resolve_syscall,
                                        lookup_internal,
                                        allow_wrap,
                                        active == 0,
                                    ) {
                                        Ok(body_addr) => Some((
                                            lazy.trampoline_addr,
                                            body_addr,
                                            lazy.pc_offsets.as_ptr() as u64,
                                        )),
                                        Err(_) => None,
                                    }
                                }
                            } else {
                                None
                            }
                        };
                        if let Some((tramp_addr, body_addr, tbl_ptr)) = dispatch {
                            struct DepthGuard<'a>(&'a std::sync::atomic::AtomicUsize);
                            impl Drop for DepthGuard<'_> {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, std::sync::atomic::Ordering::Release);
                                }
                            }
                            self.lazy_active_depth
                                .fetch_add(1, std::sync::atomic::Ordering::Acquire);
                            let _depth_guard = DepthGuard(&self.lazy_active_depth);
                            let compile_env = LazyCompileEnv {
                                prog: self,
                                text,
                                resolve_syscall,
                                lookup_internal,
                            };
                            ctx.trampoline_ptr = trampoline as usize as u64;
                            ctx.num_slots = num_slots as u64;
                            ctx.callx_table = tbl_ptr;
                            ctx.compile_cb = lazy_compile_cb as usize as u64;
                            ctx.compile_data = (&compile_env as *const LazyCompileEnv<'_>) as u64;
                            x64::DualMappedLazyArena::call_trampoline(
                                tramp_addr,
                                ctx as *mut SbpfJitContext as *mut u8,
                                body_addr,
                            );
                            ctx.compile_cb = 0;
                            ctx.compile_data = 0;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                #[cfg(not(all(target_arch = "x86_64", unix)))]
                let ran_in_lazy_arena = false;

                if ran_in_lazy_arena {
                    #[cfg(all(target_arch = "x86_64", unix))]
                    {
                        active_src = ActiveSource::LazyArena;
                    }
                    #[cfg(not(all(target_arch = "x86_64", unix)))]
                    {
                        unreachable!();
                    }
                } else {
                    let adhoc_stack_fast = stack_fast_ok && !single_step_mode;
                    let key = (cur_pc, single_step_mode, adhoc_stack_fast);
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
                                    adhoc_stack_fast,
                                    text,
                                    resolve_syscall,
                                    lookup_internal,
                                )
                                .expect("adhoc block compilation"),
                            );
                            guard.insert(key, Arc::clone(&compiled));
                            compiled
                        }
                    };
                    unit.execute_at_start(ctx, trampoline, false)?;
                    let (b_off, b_pc, b_insns) = unit
                        .block_entries
                        .first()
                        .copied()
                        .unwrap_or((0, cur_pc as u32, 1));
                    active_src = ActiveSource::Adhoc {
                        block_hot_off: b_off,
                        start_pc: b_pc,
                        insn_count: b_insns,
                        stack_fast: adhoc_stack_fast,
                    };
                }
            }

            let lookup_entry = |hot_off: u32| -> (u32, u32, u32, bool) {
                match active_src {
                    ActiveSource::Eager => {
                        let entries = &self.eager_unit.as_ref().unwrap().block_entries;
                        let idx = entries
                            .partition_point(|&(off, _, _)| off <= hot_off)
                            .saturating_sub(1);
                        let (bo, sp, ic) = entries[idx];
                        (bo, sp, ic, true)
                    }
                    #[cfg(all(target_arch = "x86_64", unix))]
                    ActiveSource::LazyArena => {
                        let guard = self.lazy_arena.lock().unwrap_or_else(|e| e.into_inner());
                        let entries = &guard.as_ref().unwrap().block_entries;
                        let idx = entries
                            .partition_point(|&(off, _, _)| off <= hot_off)
                            .saturating_sub(1);
                        let (bo, sp, ic) = entries[idx];
                        (bo, sp, ic, true)
                    }
                    ActiveSource::Adhoc {
                        block_hot_off,
                        start_pc,
                        insn_count,
                        stack_fast,
                    } => (block_hot_off, start_pc, insn_count, stack_fast),
                }
            };

            let code = SbpfExitCode::from_u32(ctx.exit_code);
            match code {
                SbpfExitCode::Continue => {
                    cur_pc = ctx.next_pc as usize;
                    continue;
                }
                SbpfExitCode::ExactStepOoc => {
                    cur_pc = ctx.next_pc as usize;
                    convert_frames_to_vm_r10(ctx, &mut extra_frames, &mut single_step_mode);
                    continue;
                }
                SbpfExitCode::ExactStepOocRip => {
                    let block_hot_off = ctx.slow_mem_val as u32;
                    let (_, sp, _, _) = lookup_entry(block_hot_off);
                    cur_pc = sp as usize;
                    convert_frames_to_vm_r10(ctx, &mut extra_frames, &mut single_step_mode);
                    continue;
                }
                SbpfExitCode::TrapDivZeroRip | SbpfExitCode::TrapDivOverflowRip => {
                    let ret_hot_off = ctx.slow_mem_val as u32;
                    let (bo, sp, ic, sf) = lookup_entry(ret_hot_off);
                    let (fault_pc, step_idx) = if single_step_mode {
                        (cur_pc, 0)
                    } else {
                        find_fault_pc_in_block(
                            self.cfg,
                            text,
                            num_slots,
                            sp as usize,
                            ic,
                            ret_hot_off.saturating_sub(bo),
                            sf,
                            resolve_syscall,
                            lookup_internal,
                        )
                    };
                    let tail = ic.saturating_sub(step_idx + 1);
                    ctx.cu_remaining += tail as i64;
                    ctx.next_pc = fault_pc as u64;
                    let final_code = if code == SbpfExitCode::TrapDivZeroRip {
                        SbpfExitCode::DivideByZero
                    } else {
                        SbpfExitCode::DivideOverflow
                    };
                    ctx.exit_code = final_code as u32;
                    return Ok(final_code);
                }
                SbpfExitCode::ResolveMemFault => {
                    let ret_hot_off = ctx.slow_mem_val as u32;
                    let (bo, sp, ic, sf) = lookup_entry(ret_hot_off);
                    let (fault_pc, step_idx) = if single_step_mode {
                        (cur_pc, 0)
                    } else {
                        find_fault_pc_in_block(
                            self.cfg,
                            text,
                            num_slots,
                            sp as usize,
                            ic,
                            ret_hot_off.saturating_sub(bo),
                            sf,
                            resolve_syscall,
                            lookup_internal,
                        )
                    };
                    let tail = ic.saturating_sub(step_idx + 1);
                    ctx.cu_remaining += tail as i64;

                    let op = decode_mem_op(self.cfg.version, text, fault_pc);
                    let (width, is_store, dst_reg, store_val) = match op {
                        MemFaultOp::Ldx { w, dst } => (w.bytes() as u64, 0u64, dst as u64, 0u64),
                        MemFaultOp::Stx { w, src } => {
                            (w.bytes() as u64, 1u64, 15u64, ctx.regs[src as usize])
                        }
                        MemFaultOp::StImm { w, imm } => {
                            (w.bytes() as u64, 1u64, 15u64, sext32_to_64(imm))
                        }
                        MemFaultOp::Other => {
                            (ctx.syscall_or_op & 0xFF, (ctx.syscall_or_op >> 8) & 1, 15, 0)
                        }
                    };
                    ctx.next_pc = fault_pc as u64;
                    ctx.slow_mem_tail = 0;
                    ctx.syscall_or_op = (dst_reg << 16) | (is_store << 8) | width;
                    ctx.slow_mem_val = store_val;
                    ctx.cb_kind = CB_KIND_SLOW_MEM as u32;

                    let rc = trampoline(ctx as *mut SbpfJitContext as u64);
                    if rc == 0 {
                        if is_store == 0 && (dst_reg as usize) < 11 {
                            ctx.regs[dst_reg as usize] = ctx.slow_mem_val;
                        }
                        cur_pc = fault_pc + 1;
                        continue;
                    }
                    let final_code = SbpfExitCode::from_u32(ctx.exit_code);
                    if final_code == SbpfExitCode::ExactStepOoc {
                        cur_pc = ctx.next_pc as usize;
                        convert_frames_to_vm_r10(ctx, &mut extra_frames, &mut single_step_mode);
                        continue;
                    }
                    return Ok(final_code);
                }
                other => return Ok(other),
            }
        }
    }
}

/// Emit standalone bytes of all 9 Direct Mapping helpers (`LBL_MEM_{LD,ST}_{1,2,4,8}` and
/// `LBL_LOOP_RESOLVE_REGION`) with `LBL_MEM_MISS_HELPER` anchored at offset 0, for bit-for-bit
/// Lean 4 ↔ Rust machine-code conformance testing (`tests/conformance_and_safety.rs`).
#[doc(hidden)]
pub fn debug_emit_direct_map_helpers() -> Vec<(&'static str, Vec<u8>)> {
    let resolve = |mut e: FastEmitter| -> Vec<u8> {
        let hot_ptr = e.hot.as_mut_ptr();
        for &(patch_off, lbl) in &e.fixups_hot {
            let tgt = if (lbl as usize) < NUM_GLOBAL_LBLS {
                e.global_offs[lbl as usize]
            } else if lbl >= LBL_LOCAL_BASE {
                e.local_offs[(lbl - LBL_LOCAL_BASE) as usize]
            } else {
                0
            };
            let rel = (tgt as i64 - (patch_off as i64 + 4)) as i32;
            unsafe {
                std::ptr::write_unaligned(
                    hot_ptr.add(patch_off as usize) as *mut u32,
                    (rel as u32).to_le(),
                );
            }
        }
        e.hot
    };

    let mut out = Vec::with_capacity(9);
    for &(name, w, is_store) in &[
        ("mem_ld_1", MemWidth::B1, false),
        ("mem_ld_2", MemWidth::B2, false),
        ("mem_ld_4", MemWidth::B4, false),
        ("mem_ld_8", MemWidth::B8, false),
        ("mem_st_1", MemWidth::B1, true),
        ("mem_st_2", MemWidth::B2, true),
        ("mem_st_4", MemWidth::B4, true),
        ("mem_st_8", MemWidth::B8, true),
    ] {
        let mut e = FastEmitter::new_compact(0, true, false);
        e.define_hot(LBL_MEM_MISS_HELPER);
        emit_mem_resolve_helper_hot(&mut e, w, is_store);
        out.push((name, resolve(e)));
    }
    let mut e = FastEmitter::new_compact(0, true, false);
    emit_loop_resolve_region_helper_hot(&mut e);
    out.push(("loop_resolve_region", resolve(e)));
    out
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
        assert_eq!(std::mem::offset_of!(SbpfJitContext, stack_bias) as i32, CTX_STACK_BIAS_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, host_rsp) as i32, CTX_HOST_RSP_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, compile_cb) as i32, CTX_COMPILE_CB_OFF);
        assert_eq!(std::mem::offset_of!(SbpfJitContext, compile_data) as i32, CTX_COMPILE_DATA_OFF);
        assert_eq!(std::mem::size_of::<TlbEntry>(), 32);
    }

    #[test]
    fn fast_emitter_bytes_decode_cleanly() {
        // Compile a rich program exercising ALU, shifts, div, mem, stack, branches, calls, exit,
        // and verify EVERY SINGLE emitted x86-64 byte decodes via `x64::decode_insn` (Lean #UD-free!).
        let text: Vec<u8> = [
            0xb7, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, // mov64 r0, 5
            0x7b, 0x0a, 0xf8, 0xff, 0x00, 0x00, 0x00, 0x00, // stxdw [r10-8], r0 (disp8)
            0x79, 0xa2, 0xf8, 0xff, 0x00, 0x00, 0x00, 0x00, // ldxdw r2, [r10-8] (disp8)
            0xbf, 0xa1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // mov64 r1, r10
            0x07, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, // add64 r1, -256
            0x7b, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // stxdw [r1+0], r0 (disp32 via rbp!)
            0x73, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, // stxb [r1+8], r0
            0x6b, 0x01, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, // stxh [r1+10], r0
            0x63, 0x01, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, // stxw [r1+12], r0
            0x71, 0x13, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, // ldxb r3, [r1+8]
            0x69, 0x14, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, // ldxh r4, [r1+10]
            0x61, 0x15, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, // ldxw r5, [r1+12]
            0x7b, 0xaa, 0xf0, 0xff, 0x00, 0x00, 0x00, 0x00, // stxdw [r10-16], r10
            0x0f, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // add64 r0, r2
            0x37, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, // div64 r0, 2
            0x55, 0x00, 0xf2, 0xff, 0x00, 0x00, 0x00, 0x00, // jne r0, 0, -14
            0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
        ]
        .to_vec();
        let cfg = SbpfCompileConfig {
            version: Version::V0,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };
        let prog = SbpfCompiledProgram::compile(cfg, &text, 0, &|_| false, &|_| None).unwrap();
        let bytes = prog.machine_code_bytes();
        assert!(!bytes.is_empty());
        let mut off = 0usize;
        while off < bytes.len() {
            let (_insn, len) = x64::decode_insn(&bytes[off..])
                .unwrap_or_else(|| panic!("invalid x86-64 encoding at offset {off}: {:02x?}", &bytes[off..bytes.len().min(off + 12)]));
            assert!(len > 0);
            off += len;
        }
    }

    fn encode_sbpf(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }

    fn verify_all_bytes_decode(bytes: &[u8]) {
        assert!(!bytes.is_empty());
        let mut off = 0usize;
        while off < bytes.len() {
            let (_insn, len) = x64::decode_insn(&bytes[off..]).unwrap_or_else(|| {
                panic!(
                    "invalid x86-64 encoding at offset {off}: {:02x?}",
                    &bytes[off..bytes.len().min(off + 12)]
                )
            });
            assert!(len > 0);
            off += len;
        }
    }

    #[test]
    fn loop_pass_identifies_and_decodes_cleanly() {
        let cfg = SbpfCompileConfig {
            version: Version::V0,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };

        // 1. UpperLt strided RMW loop (power-of-2 stride 64, matches 10x1MiB sequential pattern)
        let mut text_pow2 = Vec::new();
        for insn in [
            encode_sbpf(0xb7, 0, 0, 0, 0),    // pc 0: mov64 r0, 0
            encode_sbpf(0xb7, 7, 0, 0, 0),    // pc 1: mov64 r7, 0
            encode_sbpf(0xbf, 4, 3, 0, 0),    // pc 2: mov64 r4, r3   <-- loop header
            encode_sbpf(0x0f, 4, 7, 0, 0),    // pc 3: add64 r4, r7
            encode_sbpf(0x79, 5, 4, 0, 0),    // pc 4: ldxdw r5, [r4+0]
            encode_sbpf(0x0f, 0, 5, 0, 0),    // pc 5: add64 r0, r5
            encode_sbpf(0xaf, 5, 7, 0, 0),    // pc 6: xor64 r5, r7
            encode_sbpf(0x7b, 4, 5, 0, 0),    // pc 7: stxdw [r4+0], r5
            encode_sbpf(0x07, 7, 0, 0, 64),   // pc 8: add64 r7, 64
            encode_sbpf(0xad, 7, 8, -8, 0),   // pc 9: jlt r7, r8, -8 -> pc 2
            encode_sbpf(0x95, 0, 0, 0, 0),    // pc 10: exit
        ] {
            text_pow2.extend_from_slice(&insn);
        }
        let plan = analyze_memory_loop(cfg, &text_pow2, 11, 2, 10, true)
            .expect("should detect UpperLt pow2 RMW loop");
        assert_eq!(plan.start_pc, 2);
        assert_eq!(plan.end_pc, 9);
        assert_eq!(plan.base_reg, Some(3));
        assert_eq!(plan.iv_reg, Some(7));
        assert!(plan.needs_write);
        assert_eq!(plan.min_off, 0);
        assert_eq!(plan.max_end, 8);
        let prog = SbpfCompiledProgram::compile(cfg, &text_pow2, 0, &|_| false, &|_| None).unwrap();
        verify_all_bytes_decode(prog.machine_code_bytes());

        // 2. Non-power-of-2 stride (24) + UpperLe + CountdownNe0 + InvariantOnly
        let mut text_misc = Vec::new();
        for insn in [
            // Non-pow2 UpperLt (stride 24)
            encode_sbpf(0x79, 5, 3, 0, 0),    // pc 0: ldxdw r5, [r3+0]
            encode_sbpf(0x0f, 0, 5, 0, 0),    // pc 1: add64 r0, r5
            encode_sbpf(0x07, 3, 0, 0, 24),   // pc 2: add64 r3, 24
            encode_sbpf(0xad, 3, 8, -4, 0),   // pc 3: jlt r3, r8, -4 -> pc 0
            // CountdownNe0 (pointer IV + countdown reg)
            encode_sbpf(0x79, 5, 4, 8, 0),    // pc 4: ldxdw r5, [r4+8]
            encode_sbpf(0x0f, 0, 5, 0, 0),    // pc 5: add64 r0, r5
            encode_sbpf(0x07, 4, 0, 0, 8),    // pc 6: add64 r4, 8
            encode_sbpf(0x07, 6, 0, 0, -1),   // pc 7: add64 r6, -1
            encode_sbpf(0x55, 6, 0, -5, 0),   // pc 8: jne r6, 0, -5 -> pc 4
            // InvariantOnly (RMW on fixed pointer)
            encode_sbpf(0x79, 5, 2, 0, 0),    // pc 9: ldxdw r5, [r2+0]
            encode_sbpf(0x07, 5, 0, 0, 1),    // pc 10: add64 r5, 1
            encode_sbpf(0x7b, 2, 5, 0, 0),    // pc 11: stxdw [r2+0], r5
            encode_sbpf(0x07, 6, 0, 0, -1),   // pc 12: add64 r6, -1
            encode_sbpf(0x55, 6, 0, -5, 0),   // pc 13: jne r6, 0, -5 -> pc 9
            encode_sbpf(0x95, 0, 0, 0, 0),    // pc 14: exit
        ] {
            text_misc.extend_from_slice(&insn);
        }
        assert!(analyze_memory_loop(cfg, &text_misc, 15, 0, 4, true).is_some());
        assert!(matches!(
            analyze_memory_loop(cfg, &text_misc, 15, 4, 9, true).map(|p| p.bound),
            Some(LoopBound::CountdownNe0 { cnt: 6, step: 8, .. })
        ));
        assert!(matches!(
            analyze_memory_loop(cfg, &text_misc, 15, 9, 14, true).map(|p| p.bound),
            Some(LoopBound::InvariantOnly)
        ));
        let prog2 =
            SbpfCompiledProgram::compile(cfg, &text_misc, 0, &|_| false, &|_| None).unwrap();
        verify_all_bytes_decode(prog2.machine_code_bytes());

        // 3. Execute `text_pow2` end-to-end against a 1 KiB writable buffer in `tlb` and verify
        //    bit-exact result, mutated buffer, exact CU count, and 0 slow_mem_calls!
        unsafe extern "C" fn fail_tramp(_ctx_ptr: u64) -> u32 {
            1
        }
        let mut buf = vec![0u8; 1024];
        for i in 0..(1024 / 64) {
            let v = (i as u64 + 1) * 100;
            buf[i * 64..i * 64 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let vaddr = 0x4_0000_0000u64;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 10_000;
        ctx.regs[3] = vaddr;
        ctx.regs[8] = 1024;
        let bucket = (((vaddr >> 20) ^ (vaddr >> 28)) & 63) as usize;
        ctx.tlb[bucket] = TlbEntry {
            vaddr,
            read_len: 1024,
            write_len: 1024,
            host_ptr: buf.as_mut_ptr() as u64,
        };
        let exit = unsafe { prog.run(&mut ctx, 0, fail_tramp) }.unwrap();
        assert_eq!(exit, SbpfExitCode::Ok);
        let expected_sum: u64 = (1..=16).map(|i| i * 100).sum();
        assert_eq!(ctx.regs[0], expected_sum);
        assert_eq!(ctx.slow_mem_calls, 0);
        // 2 setup insns + 16 * 8 loop insns + 1 exit = 131 CUs
        assert_eq!(10_000 - ctx.cu_remaining, 131);
        for i in 0..16usize {
            let got = u64::from_le_bytes(buf[i * 64..i * 64 + 8].try_into().unwrap());
            let orig = (i as u64 + 1) * 100;
            assert_eq!(got, orig ^ ((i * 64) as u64));
        }

        // 4. Verify read-only region (`write_len == 0`) falls back to `slow_loop` and faults at
        //    exact `stxdw` PC 7 with exact CU accounting!
        unsafe extern "C" fn ro_tramp(ctx_ptr: u64) -> u32 {
            let c = &mut *(ctx_ptr as *mut SbpfJitContext);
            if c.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
                c.exit_code = SbpfExitCode::ResolveMemFault as u32;
                1
            } else {
                c.exit_code = SbpfExitCode::AccessViolation as u32;
                1
            }
        }
        let mut ctx_ro = SbpfJitContext::default();
        ctx_ro.cu_remaining = 10_000;
        ctx_ro.regs[3] = vaddr;
        ctx_ro.regs[8] = 1024;
        ctx_ro.tlb[bucket] = TlbEntry {
            vaddr,
            read_len: 1024,
            write_len: 0,
            host_ptr: buf.as_mut_ptr() as u64,
        };
        let exit_ro = unsafe { prog.run(&mut ctx_ro, 0, ro_tramp) }.unwrap();
        assert_eq!(exit_ro, SbpfExitCode::AccessViolation);
        assert_eq!(ctx_ro.next_pc, 7);
        // 2 setup insns + 6 insns up to & including pc 7 (`stxdw`) = 8 CUs!
        assert_eq!(10_000 - ctx_ro.cu_remaining, 8);

        // 5. Verify OOC mid-loop stops at exact CU budget without corrupting state!
        let mut ctx_ooc = SbpfJitContext::default();
        ctx_ooc.cu_remaining = 50;
        ctx_ooc.regs[3] = vaddr;
        ctx_ooc.regs[8] = 1024;
        ctx_ooc.tlb[bucket] = TlbEntry {
            vaddr,
            read_len: 1024,
            write_len: 1024,
            host_ptr: buf.as_mut_ptr() as u64,
        };
        let exit_ooc = unsafe { prog.run(&mut ctx_ooc, 0, fail_tramp) }.unwrap();
        assert_eq!(exit_ooc, SbpfExitCode::OutOfCompute);
        assert_eq!(ctx_ooc.cu_remaining, 0);
    }

    #[test]
    fn test_compile_time_syscall_target_baked_into_movabs_rax() {
        // sBPF v3 static syscall (opc=0x85, src=0, imm=0x207559bd) followed by exit (0x95).
        let hash: u32 = 0x2075_59bd;
        let resolved_ptr: u64 = 0x0000_5555_dead_beef;
        let mut text = Vec::new();
        text.extend_from_slice(&(((hash as u64) << 32) | 0x85u64).to_le_bytes());
        text.extend_from_slice(&0x95u64.to_le_bytes());

        let cfg = SbpfCompileConfig {
            version: Version::V3,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };
        let prog = SbpfCompiledProgram::compile_borrowed_with_resolved_syscalls(
            cfg,
            &text,
            0,
            false,
            &|h| (h == hash).then_some(resolved_ptr),
            &|_| None,
        )
        .unwrap();
        let code = prog.machine_code_bytes();
        // `movabs rax, 0x00005555deadbeef` = REX.W (0x48) + 0xB8 + little-endian 8-byte imm64
        let mut needle = Vec::with_capacity(10);
        needle.push(0x48);
        needle.push(0xB8);
        needle.extend_from_slice(&resolved_ptr.to_le_bytes());
        assert!(
            code.windows(needle.len()).any(|w| w == needle.as_slice()),
            "expected compile-time resolved 64-bit syscall pointer in emitted x86-64 code"
        );
    }

    #[test]
    fn test_new_for_invoke_initializes_active_fields_and_tlbs() {
        let regs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0x2_0000_1000];
        let ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
        assert_eq!(ctx.cu_remaining, 200_000);
        assert_eq!(ctx.exit_code, 0);
        assert_eq!(ctx.call_depth, 0);
        assert_eq!(ctx.next_pc, 0);
        assert_eq!(ctx.syscall_or_op, 0);
        assert_eq!(ctx.regs, regs);
        assert_eq!(ctx.slow_mem_calls, 0);
        assert_eq!(ctx.stack_bias, 0);
        assert!(ctx.fixed_regions.iter().all(|e| e.read_len == 0 && e.write_len == 0));
        assert!(ctx.tlb.iter().all(|e| e.read_len == 0 && e.write_len == 0));
        assert!(ctx.small_tlb.iter().all(|e| e.read_len == 0 && e.write_len == 0));
    }

    #[test]
    fn test_jit_entry_frame_pointer_prologue_epilogue_and_no_rbp_clobber() {
        // Rich program exercising stack spills, r10 alias, stxdw [r10-16], r10, stimm,
        // internal call/exit, syscall, and V0/V3 stack handling.
        let mut text = Vec::new();
        for insn in [
            encode_sbpf(0xb7, 0, 0, 0, 42),        // pc 0: mov64 r0, 42
            encode_sbpf(0x7b, 10, 0, -8, 0),       // pc 1: stxdw [r10-8], r0
            encode_sbpf(0x7b, 10, 10, -16, 0),     // pc 2: stxdw [r10-16], r10
            encode_sbpf(0x7a, 10, 0, -24, 0x1234), // pc 3: stdw [r10-24], 0x1234
            encode_sbpf(0xbf, 1, 10, 0, 0),        // pc 4: mov64 r1, r10
            encode_sbpf(0x07, 1, 0, 0, -64),       // pc 5: add64 r1, -64
            encode_sbpf(0x7b, 1, 0, 0, 0),         // pc 6: stxdw [r1+0], r0
            encode_sbpf(0x79, 2, 1, 0, 0),         // pc 7: ldxdw r2, [r1+0]
            encode_sbpf(0x85, 0, 0, 0, 0x11223344u32 as i32), // pc 8: syscall
            encode_sbpf(0x85, 0, 0, 0, 1),         // pc 9: internal call -> pc 11
            encode_sbpf(0x95, 0, 0, 0, 0),         // pc 10: exit
            // callee at pc 11:
            encode_sbpf(0x7b, 10, 2, -8, 0),       // pc 11: stxdw [r10-8], r2
            encode_sbpf(0x79, 0, 10, -8, 0),       // pc 12: ldxdw r0, [r10-8]
            encode_sbpf(0x07, 0, 0, 0, 100),       // pc 13: add64 r0, 100
            encode_sbpf(0x95, 0, 0, 0, 0),         // pc 14: exit
        ] {
            text.extend_from_slice(&insn);
        }
        let cfg = SbpfCompileConfig {
            version: Version::V0,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };
        let prog = SbpfCompiledProgram::compile(
            cfg,
            &text,
            0,
            &|h| h == 0x11223344,
            &|h| (h == 1).then_some(11),
        )
        .unwrap();
        let bytes = prog.machine_code_bytes();

        // Decode all emitted instructions with their offsets.
        let mut insns: Vec<(usize, X64Insn)> = Vec::new();
        let mut off = 0usize;
        while off < bytes.len() {
            let (ins, n) = x64::decode_insn(&bytes[off..])
                .unwrap_or_else(|| panic!("decode failed at {off}"));
            insns.push((off, ins));
            off += n;
        }

        // Offset 0 jumps over shared helpers straight to the JIT entry prologue.
        let entry_off = match insns[0].1 {
            X64Insn::JmpRel32(rel) => (5isize + rel as isize) as usize,
            other => panic!("expected JmpRel32 at offset 0, got {other:?}"),
        };
        let entry_idx = insns
            .iter()
            .position(|&(o, _)| o == entry_off)
            .expect("entry offset must align with decoded instruction");

        // Verify canonical System V AMD64 frame pointer prologue at JIT entry!
        let pro: Vec<X64Insn> = insns[entry_idx..entry_idx + 10]
            .iter()
            .map(|&(_, i)| i)
            .collect();
        assert_eq!(
            pro,
            vec![
                X64Insn::PushReg(Reg::Rbp),
                X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
                X64Insn::PushReg(Reg::Rbx),
                X64Insn::PushReg(Reg::R12),
                X64Insn::PushReg(Reg::R13),
                X64Insn::PushReg(Reg::R14),
                X64Insn::PushReg(Reg::R15),
                X64Insn::PushReg(Reg::Rax),
                X64Insn::MovRR64(Reg::R15, Reg::Rdi),
                X64Insn::Store64(Reg::R15, Reg::Rsp, CTX_HOST_RSP_OFF),
            ],
            "JIT entry prologue must establish canonical frame pointer (push rbp; mov rbp, rsp)"
        );

        // Verify matching epilogue teardown ending in `pop rbx; pop rbp; ret`!
        let epilogue_seq = [
            X64Insn::Load64(Reg::Rsp, Reg::R15, CTX_HOST_RSP_OFF),
            X64Insn::PopReg(Reg::Rax),
            X64Insn::PopReg(Reg::R15),
            X64Insn::PopReg(Reg::R14),
            X64Insn::PopReg(Reg::R13),
            X64Insn::PopReg(Reg::R12),
            X64Insn::PopReg(Reg::Rbx),
            X64Insn::PopReg(Reg::Rbp),
            X64Insn::Ret,
        ];
        assert!(
            insns
                .windows(epilogue_seq.len())
                .any(|w| w.iter().zip(&epilogue_seq).all(|(&(_, a), &b)| a == b)),
            "expected matching frame pointer epilogue teardown"
        );

        // Verify NO instruction anywhere in the entire compiled binary writes to `Reg::Rbp`
        // except `MovRR64(Rbp, Rsp)` at entry and `PopReg(Rbp)` in the epilogue!
        let writes_rbp = |ins: X64Insn| -> bool {
            match ins {
                X64Insn::MovRR64(d, _)
                | X64Insn::MovRR32(d, _)
                | X64Insn::MovImm64(d, _)
                | X64Insn::MovImm32(d, _)
                | X64Insn::Movsx64_32(d, _)
                | X64Insn::AddRR64(d, _)
                | X64Insn::AddRR32(d, _)
                | X64Insn::AddImm64(d, _)
                | X64Insn::AddImm32(d, _)
                | X64Insn::SubRR64(d, _)
                | X64Insn::SubRR32(d, _)
                | X64Insn::SubImm64(d, _)
                | X64Insn::SubImm32(d, _)
                | X64Insn::ImulRR64(d, _)
                | X64Insn::ImulRR32(d, _)
                | X64Insn::OrRR64(d, _)
                | X64Insn::OrRR32(d, _)
                | X64Insn::OrImm64(d, _)
                | X64Insn::OrImm32(d, _)
                | X64Insn::AndRR64(d, _)
                | X64Insn::AndRR32(d, _)
                | X64Insn::AndImm64(d, _)
                | X64Insn::AndImm32(d, _)
                | X64Insn::XorRR64(d, _)
                | X64Insn::XorRR32(d, _)
                | X64Insn::XorImm64(d, _)
                | X64Insn::XorImm32(d, _)
                | X64Insn::Neg64(d)
                | X64Insn::Neg32(d)
                | X64Insn::ShlImm64(d, _)
                | X64Insn::ShrImm64(d, _)
                | X64Insn::SarImm64(d, _)
                | X64Insn::ShlCl64(d)
                | X64Insn::ShrCl64(d)
                | X64Insn::SarCl64(d)
                | X64Insn::ShlImm32(d, _)
                | X64Insn::ShrImm32(d, _)
                | X64Insn::SarImm32(d, _)
                | X64Insn::ShlCl32(d)
                | X64Insn::ShrCl32(d)
                | X64Insn::SarCl32(d)
                | X64Insn::Rol16Imm(d, _)
                | X64Insn::Bswap32(d)
                | X64Insn::Bswap64(d)
                | X64Insn::Load64(d, _, _)
                | X64Insn::Load32(d, _, _)
                | X64Insn::Load16z(d, _, _)
                | X64Insn::Load8z(d, _, _)
                | X64Insn::LeaRip(d, _)
                | X64Insn::PopReg(d) => d == Reg::Rbp,
                _ => false,
            }
        };
        let rbp_writers: Vec<(usize, X64Insn)> = insns
            .iter()
            .copied()
            .filter(|&(_, ins)| writes_rbp(ins))
            .collect();
        assert_eq!(
            rbp_writers.len(),
            2,
            "host `rbp` must ONLY be written by `mov rbp, rsp` (prologue) and `pop rbp` (epilogue); found: {rbp_writers:?}"
        );
        assert!(matches!(rbp_writers[0].1, X64Insn::PopReg(Reg::Rbp)));
        assert_eq!(rbp_writers[1], (insns[entry_idx + 1].0, X64Insn::MovRR64(Reg::Rbp, Reg::Rsp)));

        // Execute end-to-end with `host_r10` active (`stack_bias != 0`) and verify exact state!
        unsafe extern "C" fn ok_syscall(ctx_ptr: u64) -> u32 {
            let c = &mut *(ctx_ptr as *mut SbpfJitContext);
            assert_eq!(c.cb_kind, CB_KIND_SYSCALL as u32);
            assert_eq!(c.syscall_or_op, 0x11223344);
            assert_eq!(c.regs[10], 0x2_0000_1000);
            c.regs[0] = 77;
            0
        }
        let mut stack_buf = vec![0u8; 4096 * 4];
        let stack_vaddr = 0x2_0000_0000u64;
        let init_r10 = stack_vaddr + 4096;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 10_000;
        ctx.regs[10] = init_r10;
        ctx.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(stack_vaddr);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack_buf.len() as u64,
            write_len: stack_buf.len() as u64,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        let exit = unsafe { prog.run(&mut ctx, 0, ok_syscall) }.unwrap();
        assert_eq!(exit, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 142); // callee loaded r2=42, added 100
        assert_eq!(ctx.regs[10], init_r10);
        // Check stack writes in caller frame (offset 4096 - 8, 4096 - 16, 4096 - 24, 4096 - 64)
        assert_eq!(u64::from_le_bytes(stack_buf[4088..4096].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(stack_buf[4080..4088].try_into().unwrap()), init_r10);
        assert_eq!(u64::from_le_bytes(stack_buf[4072..4080].try_into().unwrap()), 0x1234);
        assert_eq!(u64::from_le_bytes(stack_buf[4032..4040].try_into().unwrap()), 42);
        // Check callee frame write (r10 bumped by +4096 -> offset 8192 - 8)
        assert_eq!(u64::from_le_bytes(stack_buf[8184..8192].try_into().unwrap()), 42);
    }

    #[test]
    fn test_v2_manual_stack_bump_and_v3_preserve_host_frame_pointer() {
        // 1. sBPF V2 program using manual `add64 r10, -64` / `add64 r10, 64` + moved mem ops (`0x9f`/`0x9c`).
        let mut text_v2 = Vec::new();
        for insn in [
            encode_sbpf(0x07, 10, 0, 0, -64),      // pc 0: add64 r10, -64
            encode_sbpf(0xb7, 0, 0, 0, 99),        // pc 1: mov64 r0, 99
            encode_sbpf(0x9f, 10, 0, 0, 0),        // pc 2: stxdw [r10+0], r0 (V2 opcode 0x9f)
            encode_sbpf(0xbf, 1, 10, 0, 0),        // pc 3: mov64 r1, r10
            encode_sbpf(0x9c, 2, 1, 0, 0),         // pc 4: ldxdw r2, [r1+0] (V2 opcode 0x9c)
            encode_sbpf(0x0f, 0, 2, 0, 0),         // pc 5: add64 r0, r2
            encode_sbpf(0x07, 10, 0, 0, 64),       // pc 6: add64 r10, 64
            encode_sbpf(0x95, 0, 0, 0, 0),         // pc 7: exit
        ] {
            text_v2.extend_from_slice(&insn);
        }
        let cfg_v2 = SbpfCompileConfig {
            version: Version::V2,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };
        let prog_v2 = SbpfCompiledProgram::compile(cfg_v2, &text_v2, 0, &|_| false, &|_| None).unwrap();
        verify_all_bytes_decode(prog_v2.machine_code_bytes());

        unsafe extern "C" fn fail_tramp(_ctx_ptr: u64) -> u32 {
            1
        }
        let mut stack_buf = vec![0u8; 4096];
        let stack_vaddr = 0x2_0000_0000u64;
        let init_r10 = stack_vaddr + 4096;
        let mut ctx = SbpfJitContext::default();
        ctx.cu_remaining = 10_000;
        ctx.regs[10] = init_r10;
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack_buf.len() as u64,
            write_len: stack_buf.len() as u64,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        let exit = unsafe { prog_v2.run(&mut ctx, 0, fail_tramp) }.unwrap();
        assert_eq!(exit, SbpfExitCode::Ok);
        assert_eq!(ctx.regs[0], 198);
        assert_eq!(ctx.regs[10], init_r10);
        assert_eq!(u64::from_le_bytes(stack_buf[4032..4040].try_into().unwrap()), 99);

        // 2. sBPF V3 program with `host_r10` active + classic `stxdw`/`ldxdw` + `jmp32`.
        let mut text_v3 = Vec::new();
        for insn in [
            encode_sbpf(0xb7, 0, 0, 0, 55),        // pc 0: mov64 r0, 55
            encode_sbpf(0x7b, 10, 0, -8, 0),       // pc 1: stxdw [r10-8], r0
            encode_sbpf(0x79, 1, 10, -8, 0),       // pc 2: ldxdw r1, [r10-8]
            encode_sbpf(0x16, 1, 0, 1, 55),        // pc 3: jeq32 r1, 55, +1 -> pc 5
            encode_sbpf(0xb7, 0, 0, 0, 0),         // pc 4: mov64 r0, 0 (skipped)
            encode_sbpf(0x95, 0, 0, 0, 0),         // pc 5: exit
        ] {
            text_v3.extend_from_slice(&insn);
        }
        let cfg_v3 = SbpfCompileConfig {
            version: Version::V3,
            text_vaddr: 0x1_0000_0000,
            max_call_depth: 64,
            stack_frame_size: 4096,
        };
        let prog_v3 = SbpfCompiledProgram::compile(cfg_v3, &text_v3, 0, &|_| false, &|_| None).unwrap();
        verify_all_bytes_decode(prog_v3.machine_code_bytes());
        let mut ctx3 = SbpfJitContext::default();
        ctx3.cu_remaining = 10_000;
        ctx3.regs[10] = init_r10;
        ctx3.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(stack_vaddr);
        ctx3.fixed_regions[2] = TlbEntry {
            vaddr: stack_vaddr,
            read_len: stack_buf.len() as u64,
            write_len: stack_buf.len() as u64,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        let exit3 = unsafe { prog_v3.run(&mut ctx3, 0, fail_tramp) }.unwrap();
        assert_eq!(exit3, SbpfExitCode::Ok);
        assert_eq!(ctx3.regs[0], 55);
        assert_eq!(ctx3.regs[10], init_r10);
    }
}
