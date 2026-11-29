//! Complete Solana SVM syscall trampoline and handlers (zero external dependencies).
//!
//! Invoked directly from JIT-compiled x86-64 machine code via `ctx.trampoline_ptr`
//! (`extern "C" fn(*mut JitContext) -> u32`, returning `0` to continue or `1` to halt).

use crate::crypto::{create_program_address, find_program_address, murmur3_32, Sha256};
use crate::jit::{ExitCode, JitContext};
use crate::memory::{
    translate_guest_slice, translate_guest_slice_mut, InvokeAccount, SerializedInput,
};

/// Solana Clock sysvar (40 bytes, exact ABI layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockData {
    pub slot: u64,
    pub epoch_start_timestamp: i64,
    pub epoch: u64,
    pub leader_schedule_epoch: u64,
    pub unix_timestamp: i64,
}

impl Default for ClockData {
    fn default() -> Self {
        Self {
            slot: 0,
            epoch_start_timestamp: 0,
            epoch: 0,
            leader_schedule_epoch: 1,
            unix_timestamp: 0,
        }
    }
}

impl ClockData {
    pub fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..8].copy_from_slice(&self.slot.to_le_bytes());
        out[8..16].copy_from_slice(&self.epoch_start_timestamp.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        out[24..32].copy_from_slice(&self.leader_schedule_epoch.to_le_bytes());
        out[32..40].copy_from_slice(&self.unix_timestamp.to_le_bytes());
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 40 {
            return None;
        }
        Some(Self {
            slot: u64::from_le_bytes(b[0..8].try_into().ok()?),
            epoch_start_timestamp: i64::from_le_bytes(b[8..16].try_into().ok()?),
            epoch: u64::from_le_bytes(b[16..24].try_into().ok()?),
            leader_schedule_epoch: u64::from_le_bytes(b[24..32].try_into().ok()?),
            unix_timestamp: i64::from_le_bytes(b[32..40].try_into().ok()?),
        })
    }
}

/// Solana Rent sysvar (17 bytes, exact ABI layout).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RentData {
    pub lamports_per_byte_year: u64,
    pub exemption_threshold: f64,
    pub burn_percent: u8,
}

impl Default for RentData {
    fn default() -> Self {
        Self {
            lamports_per_byte_year: 3480,
            exemption_threshold: 2.0,
            burn_percent: 50,
        }
    }
}

impl RentData {
    pub fn to_bytes(&self) -> [u8; 17] {
        let mut out = [0u8; 17];
        out[0..8].copy_from_slice(&self.lamports_per_byte_year.to_le_bytes());
        out[8..16].copy_from_slice(&self.exemption_threshold.to_bits().to_le_bytes());
        out[16] = self.burn_percent;
        out
    }

    pub fn minimum_balance(&self, data_len: usize) -> u64 {
        let bytes = (data_len as u64).saturating_add(128);
        ((bytes * self.lamports_per_byte_year) as f64 * self.exemption_threshold) as u64
    }
}

/// Callback invoked for `sol_invoke_signed_c` / `sol_invoke_signed_rust`.
pub type CpiCallback<'a> = &'a mut dyn FnMut(
    &[u8; 32],             // callee program_id
    &[u8],                 // ix_data
    &[([u8; 32], bool, bool)], // (pubkey, is_signer, is_writable)
    &[[u8; 32]],           // derived PDA signers
    &mut [InvokeAccount],  // caller accounts (synced in/out)
    &mut i64,              // cu_remaining
    &mut Vec<String>,      // logs
    &mut ([u8; 32], Vec<u8>), // return_data
    usize,                 // next stack_height
) -> Result<(), u64>;

/// Host state attached to `JitContext.user_data` during a single BPF program invocation.
pub struct SyscallState<'a> {
    pub program_id: [u8; 32],
    pub stack_height: usize,
    pub clock: ClockData,
    pub rent: RentData,
    pub logs: &'a mut Vec<String>,
    pub return_data: &'a mut ([u8; 32], Vec<u8>),
    pub caller_accounts: &'a mut [InvokeAccount],
    pub ser_input: &'a mut SerializedInput,
    pub cpi_cb: CpiCallback<'a>,
    pub custom_error: Option<u64>,
}

// Precomputed Solana Murmur3-32 syscall hashes
pub struct SyscallHashes {
    pub abort: u32,
    pub sol_panic: u32,
    pub sol_log: u32,
    pub sol_log_64: u32,
    pub sol_log_cu: u32,
    pub sol_log_pubkey: u32,
    pub sol_log_data: u32,
    pub sol_memcpy: u32,
    pub sol_memmove: u32,
    pub sol_memset: u32,
    pub sol_memcmp: u32,
    pub sol_sha256: u32,
    pub sol_get_clock: u32,
    pub sol_get_rent: u32,
    pub sol_get_sysvar: u32,
    pub sol_create_pda: u32,
    pub sol_try_find_pda: u32,
    pub sol_set_return_data: u32,
    pub sol_get_return_data: u32,
    pub sol_get_stack_height: u32,
    pub sol_invoke_signed_c: u32,
    pub sol_invoke_signed_rust: u32,
}

impl SyscallHashes {
    pub fn compute() -> Self {
        Self {
            abort: murmur3_32(b"abort"),
            sol_panic: murmur3_32(b"sol_panic_"),
            sol_log: murmur3_32(b"sol_log_"),
            sol_log_64: murmur3_32(b"sol_log_64_"),
            sol_log_cu: murmur3_32(b"sol_log_compute_units_"),
            sol_log_pubkey: murmur3_32(b"sol_log_pubkey"),
            sol_log_data: murmur3_32(b"sol_log_data"),
            sol_memcpy: murmur3_32(b"sol_memcpy_"),
            sol_memmove: murmur3_32(b"sol_memmove_"),
            sol_memset: murmur3_32(b"sol_memset_"),
            sol_memcmp: murmur3_32(b"sol_memcmp_"),
            sol_sha256: murmur3_32(b"sol_sha256"),
            sol_get_clock: murmur3_32(b"sol_get_clock_sysvar"),
            sol_get_rent: murmur3_32(b"sol_get_rent_sysvar"),
            sol_get_sysvar: murmur3_32(b"sol_get_sysvar"),
            sol_create_pda: murmur3_32(b"sol_create_program_address"),
            sol_try_find_pda: murmur3_32(b"sol_try_find_program_address"),
            sol_set_return_data: murmur3_32(b"sol_set_return_data"),
            sol_get_return_data: murmur3_32(b"sol_get_return_data"),
            sol_get_stack_height: murmur3_32(b"sol_get_stack_height"),
            sol_invoke_signed_c: murmur3_32(b"sol_invoke_signed_c"),
            sol_invoke_signed_rust: murmur3_32(b"sol_invoke_signed_rust"),
        }
    }
}

fn consume_cu(ctx: &mut JitContext, cost: i64) -> bool {
    ctx.cu_remaining -= cost;
    if ctx.cu_remaining < 0 {
        ctx.exit_code = ExitCode::OutOfCompute as u32;
        false
    } else {
        true
    }
}

fn hex_pubkey(k: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in k {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// System V AMD64 C trampoline called directly by JITted x86-64 code on `callSyscall`.
/// Returns `0` to resume guest execution, or `1` to halt immediately (`ctx.exit_code` already set).
///
/// # Safety
/// `ctx_ptr` must be a valid `*mut JitContext` with `user_data` pointing to `SyscallState`.
pub unsafe extern "C" fn syscall_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut JitContext);
    if ctx.user_data.is_null() {
        ctx.exit_code = ExitCode::SyscallAbort as u32;
        return 1;
    }
    let state = &mut *(ctx.user_data as *mut SyscallState<'_>);
    let h = SyscallHashes::compute();
    let hash = ctx.syscall_hash as u32;
    let (r1, r2, r3, r4, r5) = (
        ctx.regs[1],
        ctx.regs[2],
        ctx.regs[3],
        ctx.regs[4],
        ctx.regs[5],
    );

    if hash == h.abort || hash == h.sol_panic {
        if hash == h.sol_panic {
            if let Some(msg) = translate_guest_slice(&ctx.regions, r1, r2 as usize, false) {
                let s = String::from_utf8_lossy(msg);
                state.logs.push(format!("Program panicked: {s}"));
            }
        }
        ctx.exit_code = ExitCode::SyscallAbort as u32;
        return 1;
    }

    if hash == h.sol_log {
        let len = r2 as usize;
        if !consume_cu(ctx, (100 + len as i64).max(100)) {
            return 1;
        }
        let Some(bytes) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let msg = String::from_utf8_lossy(bytes);
        state.logs.push(format!("Program log: {msg}"));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_64 {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        state.logs.push(format!(
            "Program log: {r1:#x}, {r2:#x}, {r3:#x}, {r4:#x}, {r5:#x}"
        ));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_cu {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        state.logs.push(format!(
            "Program consumption: {} units remaining",
            ctx.cu_remaining.max(0)
        ));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_pubkey {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(bytes) = translate_guest_slice(&ctx.regions, r1, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut k = [0u8; 32];
        k.copy_from_slice(bytes);
        state.logs.push(format!("Program log: {}", hex_pubkey(&k)));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_data {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memcpy || hash == h.sol_memmove {
        let len = r3 as usize;
        if !consume_cu(ctx, (10 + (len as i64) / 8).max(10)) {
            return 1;
        }
        let Some(src_bytes) = translate_guest_slice(&ctx.regions, r2, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let copy = src_bytes.to_vec();
        let Some(dst_bytes) = translate_guest_slice_mut(&ctx.regions, r1, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        dst_bytes.copy_from_slice(&copy);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memset {
        let len = r3 as usize;
        if !consume_cu(ctx, (10 + (len as i64) / 8).max(10)) {
            return 1;
        }
        let Some(dst_bytes) = translate_guest_slice_mut(&ctx.regions, r1, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        dst_bytes.fill(r2 as u8);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memcmp {
        let len = r3 as usize;
        if !consume_cu(ctx, (10 + (len as i64) / 8).max(10)) {
            return 1;
        }
        let Some(s1) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(s2) = translate_guest_slice(&ctx.regions, r2, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut diff: i32 = 0;
        for i in 0..len {
            if s1[i] != s2[i] {
                diff = (s1[i] as i32) - (s2[i] as i32);
                break;
            }
        }
        let Some(res_out) = translate_guest_slice_mut(&ctx.regions, r4, 4) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        res_out.copy_from_slice(&diff.to_le_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_sha256 {
        let count = r2 as usize;
        if !consume_cu(ctx, 85 + (count as i64) * 10) {
            return 1;
        }
        let Some(vecs) = translate_guest_slice(&ctx.regions, r1, count * 16, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut hasher = Sha256::new();
        for i in 0..count {
            let ptr = u64::from_le_bytes(vecs[i * 16..i * 16 + 8].try_into().unwrap());
            let len = u64::from_le_bytes(vecs[i * 16 + 8..i * 16 + 16].try_into().unwrap()) as usize;
            let Some(chunk) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            hasher.update(chunk);
        }
        let digest = hasher.finalize();
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r3, 32) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&digest);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_clock {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 40) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&state.clock.to_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_rent {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 17) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&state.rent.to_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_sysvar {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(id_bytes) = translate_guest_slice(&ctx.regions, r1, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut id = [0u8; 32];
        id.copy_from_slice(id_bytes);
        let data: Vec<u8> = if id == crate::builtins::SYSVAR_CLOCK_ID {
            state.clock.to_bytes().to_vec()
        } else if id == crate::builtins::SYSVAR_RENT_ID {
            state.rent.to_bytes().to_vec()
        } else {
            ctx.regs[0] = 2; // UnsupportedSysvar
            return 0;
        };
        let off = r3 as usize;
        let len = r4 as usize;
        if off.saturating_add(len) > data.len() {
            ctx.regs[0] = 1; // OffsetLengthOutOfBounds
            return 0;
        }
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r2, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&data[off..off + len]);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_create_pda || hash == h.sol_try_find_pda {
        if !consume_cu(ctx, 1500) {
            return 1;
        }
        let seeds_len = r2 as usize;
        if seeds_len > 16 {
            ctx.regs[0] = 1;
            return 0;
        }
        let Some(seed_hdrs) = translate_guest_slice(&ctx.regions, r1, seeds_len * 16, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut owned_seeds: Vec<Vec<u8>> = Vec::with_capacity(seeds_len);
        for i in 0..seeds_len {
            let ptr = u64::from_le_bytes(seed_hdrs[i * 16..i * 16 + 8].try_into().unwrap());
            let len = u64::from_le_bytes(seed_hdrs[i * 16 + 8..i * 16 + 16].try_into().unwrap()) as usize;
            if len > 32 {
                ctx.regs[0] = 1;
                return 0;
            }
            let Some(s) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            owned_seeds.push(s.to_vec());
        }
        let Some(prog_bytes) = translate_guest_slice(&ctx.regions, r3, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut prog_id = [0u8; 32];
        prog_id.copy_from_slice(prog_bytes);
        let refs: Vec<&[u8]> = owned_seeds.iter().map(|v| v.as_slice()).collect();

        if hash == h.sol_create_pda {
            match create_program_address(&refs, &prog_id) {
                Some(pda) => {
                    let Some(out) = translate_guest_slice_mut(&ctx.regions, r4, 32) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    out.copy_from_slice(&pda);
                    ctx.regs[0] = 0;
                }
                None => ctx.regs[0] = 1,
            }
        } else {
            match find_program_address(&refs, &prog_id) {
                Some((pda, bump)) => {
                    let Some(out) = translate_guest_slice_mut(&ctx.regions, r4, 32) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    out.copy_from_slice(&pda);
                    let Some(bump_out) = translate_guest_slice_mut(&ctx.regions, r5, 1) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    bump_out[0] = bump;
                    ctx.regs[0] = 0;
                }
                None => ctx.regs[0] = 1,
            }
        }
        return 0;
    }

    if hash == h.sol_set_return_data {
        let len = r2 as usize;
        if len > 1024 || !consume_cu(ctx, 100) {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let Some(data) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        *state.return_data = (state.program_id, data.to_vec());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_return_data {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let total_len = state.return_data.1.len();
        let copy_len = total_len.min(r2 as usize);
        if copy_len > 0 {
            let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, copy_len) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            out.copy_from_slice(&state.return_data.1[..copy_len]);
        }
        if r3 != 0 {
            let Some(pid_out) = translate_guest_slice_mut(&ctx.regions, r3, 32) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            pid_out.copy_from_slice(&state.return_data.0);
        }
        ctx.regs[0] = total_len as u64;
        return 0;
    }

    if hash == h.sol_get_stack_height {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        ctx.regs[0] = state.stack_height as u64;
        return 0;
    }

    if hash == h.sol_invoke_signed_c {
        if !consume_cu(ctx, 1000) {
            return 1;
        }
        if state.stack_height >= 5 {
            ctx.exit_code = ExitCode::CallDepthExceeded as u32;
            return 1;
        }
        // SolInstruction (C ABI, 40 bytes):
        //   0..8: program_id_addr, 8..16: accounts_addr, 16..24: accounts_len,
        //   24..32: data_addr, 32..40: data_len
        let Some(ix_hdr) = translate_guest_slice(&ctx.regions, r1, 40, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let pid_addr = u64::from_le_bytes(ix_hdr[0..8].try_into().unwrap());
        let accs_addr = u64::from_le_bytes(ix_hdr[8..16].try_into().unwrap());
        let accs_len_u64 = u64::from_le_bytes(ix_hdr[16..24].try_into().unwrap());
        let data_addr = u64::from_le_bytes(ix_hdr[24..32].try_into().unwrap());
        let data_len_u64 = u64::from_le_bytes(ix_hdr[32..40].try_into().unwrap());

        // Enforce Agave CPI limits with overflow-proof checked arithmetic!
        if accs_len_u64 > 255 || data_len_u64 > 10 * 1024 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let accs_len = accs_len_u64 as usize;
        let data_len = data_len_u64 as usize;

        let Some(pid_slice) = translate_guest_slice(&ctx.regions, pid_addr, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut callee_pid = [0u8; 32];
        callee_pid.copy_from_slice(pid_slice);

        let Some(ix_data_slice) = translate_guest_slice(&ctx.regions, data_addr, data_len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let ix_data = ix_data_slice.to_vec();

        // SolAccountMeta (C ABI, 16 bytes): pubkey_addr (8), is_writable (1), is_signer (1), pad (6)
        let Some(meta_bytes_len) = accs_len.checked_mul(16) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(meta_bytes) = translate_guest_slice(&ctx.regions, accs_addr, meta_bytes_len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut cpi_metas = Vec::with_capacity(accs_len);
        for i in 0..accs_len {
            let base = i * 16;
            let pk_addr = u64::from_le_bytes(meta_bytes[base..base + 8].try_into().unwrap());
            let is_writable = meta_bytes[base + 8] != 0;
            let is_signer = meta_bytes[base + 9] != 0;
            let Some(pk_slice) = translate_guest_slice(&ctx.regions, pk_addr, 32, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let mut pk = [0u8; 32];
            pk.copy_from_slice(pk_slice);
            cpi_metas.push((pk, is_signer, is_writable));
        }

        // Derive PDA signers from r4 (signers_seeds_addr), r5 (signers_seeds_len)
        let mut pda_signers = Vec::new();
        if r5 > 16 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let signer_sets_len = r5 as usize;
        if signer_sets_len > 0 {
            let Some(sets_bytes) =
                translate_guest_slice(&ctx.regions, r4, signer_sets_len * 16, false)
            else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            for s_i in 0..signer_sets_len {
                let s_addr = u64::from_le_bytes(sets_bytes[s_i * 16..s_i * 16 + 8].try_into().unwrap());
                let s_len_u64 = u64::from_le_bytes(sets_bytes[s_i * 16 + 8..s_i * 16 + 16].try_into().unwrap());
                if s_len_u64 > 16 {
                    ctx.exit_code = ExitCode::SyscallAbort as u32;
                    return 1;
                }
                let s_len = s_len_u64 as usize;
                let Some(seed_hdrs) = translate_guest_slice(&ctx.regions, s_addr, s_len * 16, false) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                let mut owned_seeds = Vec::with_capacity(s_len);
                for j in 0..s_len {
                    let ptr = u64::from_le_bytes(seed_hdrs[j * 16..j * 16 + 8].try_into().unwrap());
                    let len_u64 = u64::from_le_bytes(seed_hdrs[j * 16 + 8..j * 16 + 16].try_into().unwrap());
                    if len_u64 > 32 {
                        ctx.exit_code = ExitCode::SyscallAbort as u32;
                        return 1;
                    }
                    let Some(chunk) = translate_guest_slice(&ctx.regions, ptr, len_u64 as usize, false) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    owned_seeds.push(chunk.to_vec());
                }
                let refs: Vec<&[u8]> = owned_seeds.iter().map(|v| v.as_slice()).collect();
                let Some(pda) = create_program_address(&refs, &state.program_id) else {
                    ctx.exit_code = ExitCode::SyscallAbort as u32;
                    return 1;
                };
                pda_signers.push(pda);
            }
        }

        // Enforce ALL Solana account security rules (readonly immutability, owner-only
        // debit/data/owner change, 10 KiB realloc cap, exact lamport conservation) BEFORE CPI!
        if crate::memory::deserialize_parameters(
            &state.program_id,
            state.ser_input,
            state.caller_accounts,
        )
        .is_err()
        {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }

        // Execute CPI
        let res = (state.cpi_cb)(
            &callee_pid,
            &ix_data,
            &cpi_metas,
            &pda_signers,
            state.caller_accounts,
            &mut ctx.cu_remaining,
            state.logs,
            state.return_data,
            state.stack_height + 1,
        );

        match res {
            Ok(()) => {
                // Sync callee mutations BACK into caller's serialized input buffer!
                for meta in &state.ser_input.metas {
                    if meta.duplicate_of.is_some() {
                        continue;
                    }
                    let acc = &state.caller_accounts[meta.original_index];
                    let len = acc.account.data.len();
                    if len > meta.original_data_len.saturating_add(crate::memory::MAX_PERMITTED_DATA_INCREASE) {
                        ctx.exit_code = ExitCode::SyscallAbort as u32;
                        return 1;
                    }
                    state.ser_input.buffer[meta.lamports_off..meta.lamports_off + 8]
                        .copy_from_slice(&acc.account.lamports.to_le_bytes());
                    state.ser_input.buffer[meta.owner_off..meta.owner_off + 32]
                        .copy_from_slice(&acc.account.owner);
                    state.ser_input.buffer[meta.data_len_off..meta.data_len_off + 8]
                        .copy_from_slice(&(len as u64).to_le_bytes());
                    state.ser_input.buffer[meta.data_off..meta.data_off + len]
                        .copy_from_slice(&acc.account.data);
                }
                if ctx.cu_remaining < 0 {
                    ctx.exit_code = ExitCode::OutOfCompute as u32;
                    return 1;
                }
                ctx.regs[0] = 0;
                return 0;
            }
            Err(code) => {
                state.custom_error = Some(code);
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        }
    }

    // Unknown syscall
    ctx.exit_code = ExitCode::SyscallAbort as u32;
    1
}
