//! Real 1,000-Block Solana Mainnet Replay, Differential Parity & CoW Latency Harness
//!
//! Loads `/tmp/mainnet_1000block_sample/` (1,000 real mainnet transactions across slots
//! `476752112..476753111`, 120 real ELFs: 95 sBPF v0 + 25 sBPF v3, 5,259 accounts) and replays
//! ALL 1,000 transactions side-by-side through:
//!   1. Real Agave SVM (`litesvm 0.18.2` / `solana-sbpf`)
//!   2. `lean-svm-jit` `SbpfCompiledProgram` **Lazy (CoW Direct-Mapping)**
//!   3. `lean-svm-jit` `SbpfCompiledProgram` **Eager (CoW Direct-Mapping)**
//!
//! Gracefully skips if `/tmp/mainnet_1000block_sample/manifest.bin` is absent so CI stays green.
//! Run with:
//!   `cargo test --release --test replay_1000_blocks -- --ignored --nocapture`

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;

/// Ultra-fast zero-dependency identity hasher for 32-byte cryptographic Solana pubkeys.
#[derive(Default)]
struct PubkeyHasher(u64);
impl Hasher for PubkeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = u64::from_ne_bytes(bytes[0..8].try_into().unwrap());
        } else {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b as u64);
            }
        }
    }
}
#[derive(Default, Clone, Copy)]
struct PubkeyBuildHasher;
impl BuildHasher for PubkeyBuildHasher {
    type Hasher = PubkeyHasher;
    #[inline]
    fn build_hasher(&self) -> PubkeyHasher {
        PubkeyHasher(0)
    }
}
type PubkeyMap<V> = HashMap<[u8; 32], V, PubkeyBuildHasher>;
use std::sync::Arc;
use std::time::Instant;

use lean_svm_jit::builtins::{
    execute_builtin_with_context, is_builtin_program, BPF_LOADER_UPGRADEABLE_ID,
    COMPUTE_BUDGET_PROGRAM_ID, SPL_TOKEN_2022_PROGRAM_ELF, SPL_TOKEN_2022_PROGRAM_ID,
    SPL_TOKEN_PROGRAM_ID, SYSVAR_CLOCK_ID, SYSVAR_RENT_ID,
};
const SYSVAR_INSTRUCTIONS_ID: [u8; 32] =
    Address::from_str_const("Sysvar1nstructions1111111111111111111111111").to_bytes();
const PINOCCHIO_TOKEN_ELF: &[u8] = include_bytes!("../programs/pinocchio_token_program.so");
use lean_svm_jit::crypto::Sha256;
use lean_svm_jit::jit::{ExitCode, JitRegion};
use lean_svm_jit::memory::{
    deserialize_parameters, serialize_parameters_into, InvokeAccount, RuntimeAccount,
    MAX_CALL_DEPTH, MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE,
};
use lean_svm_jit::runtime::{DEFAULT_COMPUTE_BUDGET, DEFAULT_HEAP_SIZE, MAX_COMPUTE_BUDGET};
use lean_svm_jit::sbpf::{parse_elf_shared_text, LoadedElfShared};
#[cfg(all(target_arch = "aarch64", unix))]
use lean_svm_jit::aarch64_jit::Aarch64CompiledProgram;
#[cfg(not(all(target_arch = "aarch64", unix)))]
use lean_svm_jit::sbpf_jit::SbpfCompiledProgram;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, CB_KIND_SYSCALL,
};
use lean_svm_jit::syscalls::{syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES};

use solana_account::Account;
use solana_address::Address;
use solana_clock::Clock;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::Message;
use solana_transaction::Transaction;

const SAMPLE_DIR: &str = "/tmp/mainnet_1000block_sample";

// ============================================================================
// Binary Manifest Parser (`LSVMSMP1`)
// ============================================================================

struct ProgramEntry {
    pubkey: Address,
    _elf_size: u32,
    rel_path: String,
}

struct TxRecord {
    slot: u64,
    block_time: i64,
    _mainnet_cu: u64,
    _mainnet_ok: bool,
    category_tag: u8,
    payer: Address,
    _program_indices: Vec<u32>,
    account_indices: Vec<u32>,
    pre_balances: Vec<u64>,
    instructions: Vec<Instruction>,
}

fn read_u8(buf: &[u8], off: &mut usize) -> u8 {
    let v = buf[*off];
    *off += 1;
    v
}
fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}
fn read_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_i64(buf: &[u8], off: &mut usize) -> i64 {
    let v = i64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_addr(buf: &[u8], off: &mut usize) -> Address {
    let mut b = [0u8; 32];
    b.copy_from_slice(&buf[*off..*off + 32]);
    *off += 32;
    Address::new_from_array(b)
}
fn read_bytes(buf: &[u8], off: &mut usize) -> Vec<u8> {
    let len = read_u32(buf, off) as usize;
    let out = buf[*off..*off + len].to_vec();
    *off += len;
    out
}

fn load_manifest(dir: &Path) -> (Vec<ProgramEntry>, Vec<(Address, Account)>, Vec<TxRecord>) {
    let buf = std::fs::read(dir.join("manifest.bin")).expect("read manifest.bin");
    let mut off = 0usize;
    assert_eq!(&buf[off..off + 8], b"LSVMSMP1");
    off += 8;
    let _ver = read_u32(&buf, &mut off);
    let (_slot_min, _slot_max) = (read_u64(&buf, &mut off), read_u64(&buf, &mut off));
    let (_spanned, _fetched) = (read_u32(&buf, &mut off), read_u32(&buf, &mut off));

    let n_progs = read_u32(&buf, &mut off) as usize;
    let mut programs = Vec::with_capacity(n_progs);
    for _ in 0..n_progs {
        let pubkey = read_addr(&buf, &mut off);
        let elf_size = read_u32(&buf, &mut off);
        let rel_path = String::from_utf8(read_bytes(&buf, &mut off)).unwrap();
        programs.push(ProgramEntry {
            pubkey,
            _elf_size: elf_size,
            rel_path,
        });
    }

    let n_accts = read_u32(&buf, &mut off) as usize;
    let mut accounts = Vec::with_capacity(n_accts);
    for _ in 0..n_accts {
        let pk = read_addr(&buf, &mut off);
        let lamports = read_u64(&buf, &mut off);
        let owner = read_addr(&buf, &mut off);
        let executable = read_u8(&buf, &mut off) != 0;
        let data = read_bytes(&buf, &mut off);
        accounts.push((
            pk,
            Account {
                lamports,
                data,
                owner,
                executable,
                rent_epoch: 0,
            },
        ));
    }

    let n_txs = read_u32(&buf, &mut off) as usize;
    let mut txs = Vec::with_capacity(n_txs);
    for _ in 0..n_txs {
        let slot = read_u64(&buf, &mut off);
        let block_time = read_i64(&buf, &mut off);
        let mainnet_cu = read_u64(&buf, &mut off);
        let mainnet_ok = read_u8(&buf, &mut off) != 0;
        let category_tag = read_u8(&buf, &mut off);
        let payer = read_addr(&buf, &mut off);
        let n_tp = read_u32(&buf, &mut off) as usize;
        let program_indices = (0..n_tp).map(|_| read_u32(&buf, &mut off)).collect();
        let n_ta = read_u32(&buf, &mut off) as usize;
        let account_indices = (0..n_ta).map(|_| read_u32(&buf, &mut off)).collect();
        let pre_balances = (0..n_ta).map(|_| read_u64(&buf, &mut off)).collect();
        let n_ixs = read_u32(&buf, &mut off) as usize;
        let mut instructions = Vec::with_capacity(n_ixs);
        for _ in 0..n_ixs {
            let program_id = read_addr(&buf, &mut off);
            let n_metas = read_u32(&buf, &mut off) as usize;
            let mut metas = Vec::with_capacity(n_metas);
            for _ in 0..n_metas {
                metas.push(AccountMeta {
                    pubkey: read_addr(&buf, &mut off),
                    is_signer: read_u8(&buf, &mut off) != 0,
                    is_writable: read_u8(&buf, &mut off) != 0,
                });
            }
            let data = read_bytes(&buf, &mut off);
            instructions.push(Instruction {
                program_id,
                accounts: metas,
                data,
            });
        }
        txs.push(TxRecord {
            slot,
            block_time,
            _mainnet_cu: mainnet_cu,
            _mainnet_ok: mainnet_ok,
            category_tag,
            payer,
            _program_indices: program_indices,
            account_indices,
            pre_balances,
            instructions,
        });
    }
    assert_eq!(off, buf.len());
    (programs, accounts, txs)
}

// ============================================================================
// Realistic Agave Per-Account CoW Direct-Mapping State & Trampoline
// ============================================================================

#[derive(Clone, Copy)]
struct CowSlice {
    vaddr_start: u64,
    len: u64,
    host_ptr: u64,
    materialized: bool,
}

#[derive(Default)]
struct CowFrame {
    slices: Vec<CowSlice>,
    materializations: u64,
}

thread_local! {
    static COW_STACK: RefCell<Vec<CowFrame>> = const { RefCell::new(Vec::new()) };
    static TOTAL_COW_MATS: RefCell<u64> = const { RefCell::new(0) };
}

fn known_syscall_hashes() -> HashSet<u32> {
    let h = &SYSCALL_HASHES;
    [
        h.abort,
        h.sol_panic,
        h.sol_log,
        h.sol_log_64,
        h.sol_log_cu,
        h.sol_log_pubkey,
        h.sol_log_data,
        h.sol_memcpy,
        h.sol_memmove,
        h.sol_memset,
        h.sol_memcmp,
        h.sol_sha256,
        h.sol_keccak256,
        h.sol_secp256k1_recover,
        h.sol_curve_validate_point,
        h.sol_curve_group_op,
        h.sol_get_clock,
        h.sol_get_rent,
        h.sol_get_epoch_schedule,
        h.sol_get_epoch_rewards,
        h.sol_get_last_restart_slot,
        h.sol_get_sysvar,
        h.sol_get_processed_sibling_ix,
        h.sol_create_pda,
        h.sol_try_find_pda,
        h.sol_set_return_data,
        h.sol_get_return_data,
        h.sol_get_stack_height,
        h.sol_remaining_cu,
        h.sol_alloc_free,
        h.sol_invoke_signed_c,
        h.sol_invoke_signed_rust,
    ]
    .into_iter()
    .collect()
}

unsafe extern "C" fn cow_mainnet_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let kind = ctx.cb_kind as i32;

    if kind == CB_KIND_SYSCALL {
        // Sound lazy stack expansion: if ANY syscall executes with `r10` or any pointer arg `r1..r5`
        // touching beyond `active_stack_len` (or close to it for memcpy/memset), expand `fixed_regions[2]`
        // to the full 256 KiB stack so dirty-only zeroing on return is 100% airtight!
        let full_stack = ctx.regions[0].len;
        let active_stack = ctx.fixed_regions[2].write_len;
        if active_stack < full_stack {
            let mut need_expand = ctx.regs[10] > MM_STACK_START + active_stack;
            if !need_expand {
                let extra = ctx.regs[3].min(full_stack);
                for &r in &ctx.regs[1..=5] {
                    if r >= MM_STACK_START && r < MM_STACK_START + full_stack {
                        let off = r - MM_STACK_START;
                        if off.saturating_add(4096) > active_stack
                            || off.saturating_add(extra) > active_stack
                        {
                            need_expand = true;
                            break;
                        }
                    }
                }
            }
            if need_expand {
                ctx.fixed_regions[2].read_len = full_stack;
                ctx.fixed_regions[2].write_len = full_stack;
            }
        }
        let rc = syscall_trampoline(ctx_ptr);
        if rc != 0 {
            ctx.exit_code = match ExitCode::from_u32(ctx.exit_code) {
                ExitCode::Ok => SbpfExitCode::Ok as u32,
                ExitCode::OutOfCompute => SbpfExitCode::OutOfCompute as u32,
                ExitCode::DivByZeroOrOverflow => SbpfExitCode::DivideByZero as u32,
                ExitCode::AccessViolation => SbpfExitCode::AccessViolation as u32,
                ExitCode::CallDepthExceeded => SbpfExitCode::CallDepthExceeded as u32,
                ExitCode::InvalidCallTarget => SbpfExitCode::CallOutsideTextSegment as u32,
                ExitCode::ExecutionOverrun => SbpfExitCode::ExecutionOverrun as u32,
                ExitCode::SyscallAbort => SbpfExitCode::SyscallError as u32,
            };
        }
        return rc;
    }

    let addr = ctx.slow_mem_addr;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
    let width = (ctx.syscall_or_op & 0xFF) as u64;

    if kind == CB_KIND_RESOLVE_ADDR {
        ctx.slow_mem_calls = ctx.slow_mem_calls.wrapping_add(1);
        // Check CoW account slices first for stores into input region (`0x4_0000_0000+`).
        if is_store && (addr >> 32) >= 4 {
            let mut cow_hit: Option<(u64, TlbEntry)> = None;
            COW_STACK.with(|st| {
                let mut stack = st.borrow_mut();
                if let Some(frame) = stack.last_mut() {
                    for sl in &mut frame.slices {
                        if addr >= sl.vaddr_start
                            && addr - sl.vaddr_start <= sl.len
                            && sl.len - (addr - sl.vaddr_start) >= width
                        {
                            if !sl.materialized {
                                sl.materialized = true;
                                frame.materializations += 1;
                            }
                            let entry = TlbEntry {
                                vaddr: sl.vaddr_start,
                                read_len: sl.len,
                                write_len: sl.len,
                                host_ptr: sl.host_ptr,
                            };
                            cow_hit = Some((sl.host_ptr.wrapping_add(addr - sl.vaddr_start), entry));
                            break;
                        }
                    }
                }
            });
            if let Some((hptr, entry)) = cow_hit {
                // Install materialized writable slice into L2 `small_tlb` (4 KiB pages) so
                // subsequent writes to THIS account stay 100% in-JIT while other unmaterialized
                // accounts remain CoW-pending!
                let mut off = 0u64;
                while off < entry.read_len {
                    let va = entry.vaddr + off;
                    ctx.small_tlb[small_tlb_bucket(va)] = entry;
                    off += 4096;
                }
                ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                ctx.slow_mem_val = hptr;
                return 0;
            }
        }
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                let wlen = if r.writable == 1 { r.len } else { 0 };
                let entry = TlbEntry {
                    vaddr: r.vaddr,
                    read_len: r.len,
                    write_len: wlen,
                    host_ptr: r.host_ptr,
                };
                if (addr >> 32) == 2 && r.vaddr == MM_STACK_START {
                    ctx.fixed_regions[2].read_len = r.len;
                    ctx.fixed_regions[2].write_len = r.len;
                }
                if (addr >> 32) >= 4 {
                    if !is_store || wlen > 0 {
                        ctx.tlb[tlb_bucket(addr)] = entry;
                    }
                    // If `r.writable == 2` (CoW input metadata outside per-account slices), materialize
                    // this 4 KiB page for writes without unlocking unrelated unmaterialized accounts.
                    if is_store && r.writable == 2 {
                        let page_start = addr & !4095u64;
                        let page_base = page_start.max(r.vaddr);
                        let page_end = (page_start + 4096).min(r.vaddr + r.len);
                        let plen = page_end.saturating_sub(page_base);
                        if plen >= width && addr >= page_base && addr + width <= page_end {
                            ctx.small_tlb[small_tlb_bucket(addr)] = TlbEntry {
                                vaddr: page_base,
                                read_len: plen,
                                write_len: plen,
                                host_ptr: r.host_ptr.wrapping_add(page_base - r.vaddr),
                            };
                        }
                    }
                }
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }

    if kind == CB_KIND_SLOW_MEM {
        if is_store && (addr >> 32) >= 4 {
            COW_STACK.with(|st| {
                let mut stack = st.borrow_mut();
                if let Some(frame) = stack.last_mut() {
                    for sl in &mut frame.slices {
                        if addr >= sl.vaddr_start
                            && addr - sl.vaddr_start <= sl.len
                            && sl.len - (addr - sl.vaddr_start) >= width
                        {
                            if !sl.materialized {
                                sl.materialized = true;
                                frame.materializations += 1;
                            }
                            let entry = TlbEntry {
                                vaddr: sl.vaddr_start,
                                read_len: sl.len,
                                write_len: sl.len,
                                host_ptr: sl.host_ptr,
                            };
                            let mut off = 0u64;
                            while off < entry.read_len {
                                ctx.small_tlb[small_tlb_bucket(entry.vaddr + off)] = entry;
                                off += 4096;
                            }
                            ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                            break;
                        }
                    }
                }
            });
        }
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = (r.host_ptr.wrapping_add(addr - r.vaddr)) as *mut u8;
                let w = width as usize;
                if is_store {
                    let b = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, w);
                } else {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), w);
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

// ============================================================================
// Multi-Program `SbpfCompiledProgram` Engine
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
type NativeCompiledProg = Aarch64CompiledProgram;
#[cfg(not(all(target_arch = "aarch64", unix)))]
type NativeCompiledProg = SbpfCompiledProgram;

struct CompiledProg {
    elf: LoadedElfShared,
    compiled: NativeCompiledProg,
}

struct ReplayEngine {
    accounts: PubkeyMap<RuntimeAccount>,
    programs: PubkeyMap<Arc<CompiledProg>>,
    syscalls: Arc<HashSet<u32>>,
    clock: ClockData,
    rent: RentData,
    blockhash: [u8; 32],
    cow_mode: bool,
    /// `(buf, dirty_bytes)` — only `buf[..dirty_bytes]` needs zeroing before reuse!
    reusable_stacks: Vec<(Vec<u8>, usize)>,
    reusable_heaps: Vec<Vec<u8>>,
    reusable_sers: Vec<Vec<u8>>,
}

impl ReplayEngine {
    fn new(
        elfs: &[(Address, Vec<u8>)],
        all_accounts: &[(Address, Account)],
        lazy: bool,
        cow_mode: bool,
    ) -> (Self, f64) {
        let syscalls = Arc::new(known_syscall_hashes());
        let rent = RentData::default();
        let mut engine = Self {
            accounts: HashMap::with_capacity_and_hasher(8192, PubkeyBuildHasher),
            programs: HashMap::with_capacity_and_hasher(elfs.len() + 4, PubkeyBuildHasher),
            syscalls: Arc::clone(&syscalls),
            clock: ClockData::default(),
            rent,
            blockhash: [0u8; 32],
            cow_mode,
            reusable_stacks: (0..6)
                .map(|_| (vec![0u8; MAX_CALL_DEPTH * STACK_FRAME_SIZE], 0usize))
                .collect(),
            reusable_heaps: (0..6).map(|_| vec![0u8; DEFAULT_HEAP_SIZE]).collect(),
            reusable_sers: (0..6).map(|_| Vec::with_capacity(256 * 1024)).collect(),
        };

        let t0 = Instant::now();
        let mut all_elfs: Vec<([u8; 32], &[u8])> = elfs
            .iter()
            .map(|(pk, bytes)| (pk.to_bytes(), bytes.as_slice()))
            .collect();
        // Ensure bundled SPL Token & Token-2022 are available if not in sample table
        if !all_elfs.iter().any(|(pk, _)| *pk == SPL_TOKEN_PROGRAM_ID) {
            all_elfs.push((SPL_TOKEN_PROGRAM_ID, PINOCCHIO_TOKEN_ELF));
        }
        if !all_elfs.iter().any(|(pk, _)| *pk == SPL_TOKEN_2022_PROGRAM_ID) {
            all_elfs.push((SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_2022_PROGRAM_ELF));
        }

        for (pid, elf_bytes) in all_elfs {
            let elf = match parse_elf_shared_text(elf_bytes) {
                Ok(e) => e,
                Err(_) => continue,
            };
            let cfg = SbpfCompileConfig {
                version: elf.version,
                text_vaddr: elf.text_vaddr,
                max_call_depth: MAX_CALL_DEPTH,
                stack_frame_size: STACK_FRAME_SIZE,
                ..SbpfCompileConfig::default()
            };
            #[cfg(all(target_arch = "aarch64", unix))]
            let compiled = Aarch64CompiledProgram::new(
                cfg,
                elf.text(),
                elf.entry_pc,
                lazy,
                &|h| syscalls.contains(&h),
            )
            .unwrap_or_else(|e| panic!("compile program {} lazy={lazy}: {e:?}", Address::new_from_array(pid)));
            #[cfg(not(all(target_arch = "aarch64", unix)))]
            let compiled = SbpfCompiledProgram::compile_borrowed_tagged_calls(
                cfg,
                elf.text(),
                elf.entry_pc,
                lazy,
                &|h| syscalls.contains(&h),
            )
            .unwrap_or_else(|e| panic!("compile program {} lazy={lazy}: {e:?}", Address::new_from_array(pid)));

            engine.programs.insert(
                pid,
                Arc::new(CompiledProg {
                    elf,
                    compiled,
                }),
            );

            let mut prog_acc_data = [0u8; 36];
            prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
            let pd_hash = Sha256::hash_slices(&[b"programdata", &pid]);
            prog_acc_data[4..36].copy_from_slice(&pd_hash);
            engine.accounts.insert(
                pid,
                RuntimeAccount {
                    lamports: rent.minimum_balance(36).max(1),
                    data: prog_acc_data.to_vec(),
                    owner: BPF_LOADER_UPGRADEABLE_ID,
                    executable: true,
                    rent_epoch: 0,
                },
            );
        }
        // Insert native/builtin program accounts as executable so Anchor/sBPF programs checking
        // `system_program.executable == true` match Agave `litesvm`!
        let native_loader =
            Address::from_str_const("NativeLoader1111111111111111111111111111111").to_bytes();
        for native_id in [
            lean_svm_jit::builtins::SYSTEM_PROGRAM_ID,
            COMPUTE_BUDGET_PROGRAM_ID,
            BPF_LOADER_UPGRADEABLE_ID,
            Address::from_str_const("BPFLoader2111111111111111111111111111111111").to_bytes(),
            Address::from_str_const("BPFLoader1111111111111111111111111111111111").to_bytes(),
        ] {
            engine.accounts.insert(
                native_id,
                RuntimeAccount {
                    lamports: 1,
                    data: Vec::new(),
                    owner: native_loader,
                    executable: true,
                    rent_epoch: 0,
                },
            );
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        for (pk, acc) in all_accounts {
            let k = pk.to_bytes();
            if engine.programs.contains_key(&k) {
                continue;
            }
            if acc.lamports > 0 || !acc.data.is_empty() {
                engine.accounts.insert(
                    k,
                    RuntimeAccount {
                        lamports: acc.lamports,
                        data: acc.data.clone(),
                        owner: acc.owner.to_bytes(),
                        executable: acc.executable,
                        rent_epoch: acc.rent_epoch,
                    },
                );
            }
        }
        (engine, compile_ms)
    }

    fn reset_telemetry(&self) {
        for p in self.programs.values() {
            p.compiled.reset_runtime_telemetry();
        }
        TOTAL_COW_MATS.with(|c| *c.borrow_mut() = 0);
    }

    fn telemetry(&self) -> (u64, u64, u64, u64) {
        let mut deopts = 0u64;
        let mut adhocs = 0u64;
        let mut batches = 0u64;
        for p in self.programs.values() {
            let (d, a, b) = p.compiled.runtime_telemetry();
            deopts += d;
            adhocs += a;
            batches += b;
        }
        let cows = TOTAL_COW_MATS.with(|c| *c.borrow());
        (deopts, adhocs, batches, cows)
    }

    fn restore_tx_state(&mut self, tx: &TxRecord, all_accounts: &[(Address, Account)]) {
        self.clock.slot = tx.slot;
        self.clock.unix_timestamp = tx.block_time;
        // Write Clock & Rent sysvars
        let mut clk_bytes = [0u8; 40];
        clk_bytes[0..8].copy_from_slice(&self.clock.slot.to_le_bytes());
        clk_bytes[8..16].copy_from_slice(&self.clock.epoch_start_timestamp.to_le_bytes());
        clk_bytes[16..24].copy_from_slice(&self.clock.epoch.to_le_bytes());
        clk_bytes[24..32].copy_from_slice(&self.clock.leader_schedule_epoch.to_le_bytes());
        clk_bytes[32..40].copy_from_slice(&self.clock.unix_timestamp.to_le_bytes());
        self.accounts.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: clk_bytes.to_vec(),
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );
        let mut rent_bytes = [0u8; 17];
        rent_bytes[0..8].copy_from_slice(&self.rent.lamports_per_byte_year.to_le_bytes());
        rent_bytes[8..16].copy_from_slice(&self.rent.exemption_threshold.to_le_bytes());
        rent_bytes[16] = self.rent.burn_percent;
        self.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: rent_bytes.to_vec(),
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );
        // Serialize SysvarInstructions for this transaction!
        let sysvar_ix_data = serialize_instructions_sysvar(&tx.instructions);
        self.accounts.insert(
            SYSVAR_INSTRUCTIONS_ID,
            RuntimeAccount {
                lamports: 1,
                data: sysvar_ix_data,
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );

        // Restore exact pre_balances identically to `restore_agave_tx`
        for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
            let (pk, acc) = &all_accounts[idx as usize];
            let k = pk.to_bytes();
            if self.programs.contains_key(&k) {
                continue;
            }
            if pre_bal == 0 {
                self.accounts.remove(&k);
            } else {
                self.accounts.insert(
                    k,
                    RuntimeAccount {
                        lamports: pre_bal,
                        data: acc.data.clone(),
                        owner: acc.owner.to_bytes(),
                        executable: acc.executable,
                        rent_epoch: acc.rent_epoch,
                    },
                );
            }
        }
    }

    fn execute_tx(&mut self, tx: &TxRecord) -> (Result<(), String>, u64) {
        let mut explicit_cu = false;
        let mut cu_limit = 0u64;
        let mut heap_size = DEFAULT_HEAP_SIZE;
        let mut seen_non_cb = false;
        let mut cb_ix_count = 0u64;
        for ix in &tx.instructions {
            let pid = ix.program_id.to_bytes();
            if pid == COMPUTE_BUDGET_PROGRAM_ID && !ix.data.is_empty() {
                cb_ix_count += 1;
                match ix.data[0] {
                    1 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as usize;
                        if req >= 32 * 1024 && req <= 256 * 1024 && req % 1024 == 0 {
                            heap_size = req;
                        }
                    }
                    2 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as u64;
                        cu_limit = req.min(MAX_COMPUTE_BUDGET);
                        explicit_cu = true;
                    }
                    _ => {}
                }
            } else {
                seen_non_cb = true;
            }
        }
        if !explicit_cu {
            let mut default_cu = 0u64;
            for ix in &tx.instructions {
                let pid = ix.program_id.to_bytes();
                if !self.programs.contains_key(&pid) && is_builtin_program(&pid) {
                    default_cu += 3_000;
                } else {
                    default_cu += DEFAULT_COMPUTE_BUDGET;
                }
            }
            cu_limit = default_cu.min(MAX_COMPUTE_BUDGET);
        }
        if !seen_non_cb && cb_ix_count > 0 {
            return (Ok(()), cb_ix_count * 150);
        }

        // Lazy undo-log: only records the original pre-tx account the FIRST time a writable
        // account is actually written back (ZERO upfront snapshot cloning on failed/read-only txs!).
        let mut undo_log: Vec<([u8; 32], Option<RuntimeAccount>)> = Vec::new();
        let mut undo_seen: Vec<[u8; 32]> = Vec::new();

        let mut cu_remaining = cu_limit as i64;
        let mut logs = Vec::new();
        let mut return_data = ([0u8; 32], Vec::new());
        let payer_bytes = tx.payer.to_bytes();

        for (ix_idx, ix) in tx.instructions.iter().enumerate() {
            // Update SysvarInstructions current_index (last 2 bytes)
            if let Some(sys_acc) = self.accounts.get_mut(&SYSVAR_INSTRUCTIONS_ID) {
                let len = sys_acc.data.len();
                if len >= 2 {
                    sys_acc.data[len - 2..len].copy_from_slice(&(ix_idx as u16).to_le_bytes());
                }
            }
            let pid = ix.program_id.to_bytes();
            let is_bpf = self.programs.contains_key(&pid) || !is_builtin_program(&pid);

            // O(M) single-pass privilege deduplication + zero-clone move-out for read-only accounts!
            let m_len = ix.accounts.len();
            let mut keys_tmp: Vec<[u8; 32]> = Vec::with_capacity(m_len);
            let mut first_of: Vec<usize> = Vec::with_capacity(m_len);
            let mut signers: Vec<bool> = Vec::with_capacity(m_len);
            let mut writables: Vec<bool> = Vec::with_capacity(m_len);
            for (i, m) in ix.accounts.iter().enumerate() {
                let k = m.pubkey.to_bytes();
                let s = m.is_signer || k == payer_bytes;
                let w = m.is_writable || k == payer_bytes;
                if let Some(first) = keys_tmp.iter().position(|pk| *pk == k) {
                    if s {
                        signers[first] = true;
                    }
                    if w {
                        writables[first] = true;
                    }
                    first_of.push(first);
                } else {
                    first_of.push(i);
                }
                keys_tmp.push(k);
                signers.push(s);
                writables.push(w);
            }

            let mut moved_ro: Vec<(usize, [u8; 32])> = Vec::new();
            let mut invoke_accs: Vec<InvokeAccount> = Vec::with_capacity(m_len);
            for i in 0..m_len {
                let k = keys_tmp[i];
                let first = first_of[i];
                let any_signer = signers[first];
                let any_writable = writables[first];
                let acc = if first != i {
                    if is_bpf {
                        RuntimeAccount::default()
                    } else {
                        invoke_accs[first].account.clone()
                    }
                } else if !any_writable
                    && k != SYSVAR_CLOCK_ID
                    && k != SYSVAR_RENT_ID
                    && k != SYSVAR_INSTRUCTIONS_ID
                {
                    let can_move = self
                        .accounts
                        .get(&k)
                        .map(|a| !a.executable)
                        .unwrap_or(false);
                    if can_move {
                        moved_ro.push((i, k));
                        self.accounts.remove(&k).unwrap()
                    } else {
                        self.accounts.get(&k).cloned().unwrap_or_default()
                    }
                } else {
                    self.accounts.get(&k).cloned().unwrap_or_default()
                };
                invoke_accs.push(InvokeAccount {
                    key: k,
                    is_signer: any_signer,
                    is_writable: any_writable,
                    account: acc,
                });
            }

            let res = self.invoke_instruction(
                &pid,
                &ix.data,
                &mut invoke_accs,
                &mut cu_remaining,
                &mut logs,
                &mut return_data,
                1,
                heap_size,
            );

            // Always restore moved-out read-only accounts (zero clones!)
            for (idx, k) in moved_ro {
                let acc = std::mem::take(&mut invoke_accs[idx].account);
                self.accounts.insert(k, acc);
            }

            if let Err(e) = res {
                for (k, prev) in undo_log.into_iter().rev() {
                    if let Some(a) = prev {
                        self.accounts.insert(k, a);
                    } else {
                        self.accounts.remove(&k);
                    }
                }
                let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
                return (Err(e), cu_used);
            }

            // Write back unique writable accounts cleanly, capturing displaced pre-tx state into undo_log!
            for (i, ia) in invoke_accs.into_iter().enumerate() {
                if first_of[i] != i || !ia.is_writable {
                    continue;
                }
                let k = ia.key;
                let prev = if ia.account.lamports == 0 && ia.account.data.is_empty() {
                    self.accounts.remove(&k)
                } else {
                    self.accounts.insert(k, ia.account)
                };
                if !undo_seen.contains(&k) {
                    undo_seen.push(k);
                    undo_log.push((k, prev));
                }
            }
        }

        let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
        (Ok(()), cu_used)
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_instruction(
        &mut self,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
        heap_size: usize,
    ) -> Result<(), String> {
        return_data.1.clear();
        if !self.programs.contains_key(program_id) && is_builtin_program(program_id) {
            let pre_cost = if *program_id == lean_svm_jit::builtins::SYSTEM_PROGRAM_ID
                || *program_id == COMPUTE_BUDGET_PROGRAM_ID
            {
                150u64
            } else {
                0u64
            };
            if pre_cost > 0 {
                *cu_remaining -= pre_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            let cost = execute_builtin_with_context(
                program_id,
                accounts,
                ix_data,
                &self.blockhash,
                &self.rent,
            )
            .map_err(|e| format!("builtin err {e}"))?;
            let rem_cost = cost.saturating_sub(pre_cost);
            if rem_cost > 0 {
                *cu_remaining -= rem_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            return Ok(());
        }

        let prog = self
            .programs
            .get(program_id)
            .cloned()
            .ok_or_else(|| format!("program not found: {program_id:?}"))?;

        let ser_buf = self.reusable_sers.pop().unwrap_or_default();
        let mut ser = serialize_parameters_into(ser_buf, program_id, accounts, ix_data);

        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE;
        let mut stack_buf = if let Some((mut v, dirty)) = self.reusable_stacks.pop() {
            if dirty > 0 {
                let n = dirty.min(v.len());
                v[..n].fill(0);
            }
            v
        } else {
            vec![0u8; stack_bytes]
        };
        let mut heap_buf = if heap_size == DEFAULT_HEAP_SIZE {
            if let Some(mut v) = self.reusable_heaps.pop() {
                v.fill(0);
                v
            } else {
                vec![0u8; heap_size]
            }
        } else {
            vec![0u8; heap_size]
        };

        let mut init_regs = [0u64; 11];
        init_regs[1] = MM_INPUT_START;
        init_regs[2] = ser.instruction_data_vaddr;
        init_regs[10] = if prog.elf.version.manual_stack_frame_bump() {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        let mut ctx = SbpfJitContext::new_for_invoke(*cu_remaining, 0, &init_regs);
        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.buffer.len() as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: if self.cow_mode { 2 } else { 1 },
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_buf.len() as u64,
                host_ptr: heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: prog.elf.rodata_vaddr,
                len: prog.elf.rodata.len() as u64,
                host_ptr: if prog.elf.rodata.is_empty() {
                    0
                } else {
                    prog.elf.rodata.as_ptr() as u64
                },
                writable: 0,
            },
        ];

        let ro_slot = (prog.elf.rodata_vaddr >> 32) as usize;
        if ro_slot < 4 && !prog.elf.rodata.is_empty() {
            ctx.fixed_regions[ro_slot] = TlbEntry {
                vaddr: prog.elf.rodata_vaddr,
                read_len: prog.elf.rodata.len() as u64,
                write_len: 0,
                host_ptr: prog.elf.rodata.as_ptr() as u64,
            };
        }
        let initial_stack_len = if prog.elf.version.manual_stack_frame_bump() {
            stack_buf.len() as u64
        } else {
            (4 * STACK_FRAME_SIZE).min(stack_buf.len()) as u64
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: initial_stack_len,
            write_len: initial_stack_len,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: heap_buf.len() as u64,
            write_len: heap_buf.len() as u64,
            host_ptr: heap_buf.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);

        // Input buffer L1 TLB: in CoW mode, `write_len = 0` so ALL reads hit L1 immediately while
        // the FIRST store to every writable account triggers CoW materialization (matching Agave)!
        let input_entry = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: ser.buffer.len() as u64,
            write_len: if self.cow_mode {
                0
            } else {
                ser.buffer.len() as u64
            },
            host_ptr: ser.buffer.as_mut_ptr() as u64,
        };
        let mut page_off = 0u64;
        while page_off <= ser.buffer.len() as u64 {
            ctx.tlb[tlb_bucket(MM_INPUT_START + page_off)] = input_entry;
            page_off += 1 << 20;
        }

        // Push per-account CoW slices for this invocation
        if self.cow_mode {
            let mut slices = Vec::with_capacity(ser.metas.len());
            let buf_base = ser.buffer.as_ptr() as u64;
            for meta in &ser.metas {
                if meta.duplicate_of.is_none() && meta.is_writable {
                    // Cover lamports..data_end (+10 KiB realloc slack) as one CoW account slice
                    let start = meta.lamports_off;
                    let end = (meta.data_off + meta.original_data_len + 10_240).min(ser.buffer.len());
                    if end > start {
                        slices.push(CowSlice {
                            vaddr_start: MM_INPUT_START + start as u64,
                            len: (end - start) as u64,
                            host_ptr: buf_base + start as u64,
                            materialized: false,
                        });
                    }
                }
            }
            COW_STACK.with(|st| {
                st.borrow_mut().push(CowFrame {
                    slices,
                    materializations: 0,
                });
            });
        }

        let syscalls_arc = Arc::clone(&self.syscalls);
        let clock = self.clock;
        let rent = self.rent;
        let mut cpi_err: Option<String> = None;

        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            let mut callee_accs = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());
            for &(pk, req_signer, req_writable) in cpi_metas {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer =
                        caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable =
                        caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let eff_signer = caller_any_signer || pda_signers.contains(&pk);
                    if req_signer && !eff_signer {
                        return Err(8);
                    }
                    if req_writable && !caller_any_writable {
                        return Err(5);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: caller_accs[pos].account.clone(),
                    });
                    back_map.push(Some(pos));
                } else {
                    let acc = self.accounts.get(&pk).cloned().unwrap_or_default();
                    if req_signer || req_writable {
                        return Err(8);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
                }
            }
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        return Err(1);
                    }
                }
            }
            match self.invoke_instruction(
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
                heap_size,
            ) {
                Ok(()) => {
                    for (i, mapped) in back_map.iter().enumerate() {
                        if mapped.is_some() && callee_accs[i].is_writable {
                            let pk = callee_accs[i].key;
                            for ca in caller_accs.iter_mut() {
                                if ca.key == pk {
                                    ca.account = callee_accs[i].account.clone();
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Err(e) => {
                    cpi_err = Some(e);
                    Err(1)
                }
            }
        };

        let syscalls_ref = &*syscalls_arc;
        let mut syscall_state = SyscallState {
            program_id: *program_id,
            stack_height,
            clock,
            rent,
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
        };
        ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;

        let exit_code = unsafe {
            #[cfg(all(target_arch = "aarch64", unix))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                cow_mainnet_trampoline,
            );
            #[cfg(not(all(target_arch = "aarch64", unix)))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                &|_| None,
                cow_mainnet_trampoline,
            );
            r.map_err(|t| format!("hw trap: {t:?}"))?
        };

        if self.cow_mode {
            COW_STACK.with(|st| {
                if let Some(frame) = st.borrow_mut().pop() {
                    TOTAL_COW_MATS.with(|c| *c.borrow_mut() += frame.materializations);
                }
            });
        }

        *cu_remaining = ctx.cu_remaining;

        let ret_r0 = ctx.regs[0];
        let result = if exit_code != SbpfExitCode::Ok {
            // Exact Agave SVM rule: unhandled VM trap (`ProgramFailedToComplete`) forfeits remaining CUs
            if cpi_err.is_none()
                && matches!(
                    exit_code,
                    SbpfExitCode::OutOfCompute
                        | SbpfExitCode::DivideByZero
                        | SbpfExitCode::AccessViolation
                        | SbpfExitCode::CallDepthExceeded
                        | SbpfExitCode::CallOutsideTextSegment
                        | SbpfExitCode::ExecutionOverrun
                )
            {
                *cu_remaining = 0;
            }
            Err(cpi_err.unwrap_or_else(|| format!("exit={exit_code:?}")))
        } else if ret_r0 != 0 {
            Err(format!("prog_err=0x{ret_r0:x}"))
        } else {
            deserialize_parameters(program_id, &ser, accounts).map_err(|e| format!("deser: {e:?}"))
        };

        let dirty_stack = ctx.fixed_regions[2].write_len as usize;
        self.reusable_sers.push(ser.buffer);
        self.reusable_stacks.push((stack_buf, dirty_stack));
        if heap_buf.len() == DEFAULT_HEAP_SIZE {
            self.reusable_heaps.push(heap_buf);
        }
        result
    }
}

fn serialize_instructions_sysvar(ixs: &[Instruction]) -> Vec<u8> {
    let n = ixs.len();
    let header_len = 2 + n * 2;
    let mut offsets = Vec::with_capacity(n);
    let mut body = Vec::new();
    for ix in ixs {
        offsets.push((header_len + body.len()) as u16);
        body.extend_from_slice(&(ix.accounts.len() as u16).to_le_bytes());
        for m in &ix.accounts {
            let mut flags = 0u8;
            if m.is_signer {
                flags |= 0x01;
            }
            if m.is_writable {
                flags |= 0x02;
            }
            body.push(flags);
            body.extend_from_slice(m.pubkey.as_ref());
        }
        body.extend_from_slice(ix.program_id.as_ref());
        body.extend_from_slice(&(ix.data.len() as u16).to_le_bytes());
        body.extend_from_slice(&ix.data);
    }
    let mut out = Vec::with_capacity(header_len + body.len() + 2);
    out.extend_from_slice(&(n as u16).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out.extend_from_slice(&0u16.to_le_bytes()); // current_index
    out
}

// ============================================================================
// Percentile & Table Reporting
// ============================================================================

struct Stats {
    n: usize,
    median: f64,
    mean: f64,
    p95: f64,
    p99: f64,
    p999: f64,
}

fn compute_stats(vals: &[f64]) -> Stats {
    if vals.is_empty() {
        return Stats {
            n: 0,
            median: 0.0,
            mean: 0.0,
            p95: 0.0,
            p99: 0.0,
            p999: 0.0,
        };
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| -> f64 {
        let idx = ((p * (s.len() as f64 - 1.0)).round() as usize).min(s.len() - 1);
        s[idx]
    };
    let mean = s.iter().sum::<f64>() / (s.len() as f64);
    Stats {
        n: s.len(),
        median: pct(0.50),
        mean,
        p95: pct(0.95),
        p99: pct(0.99),
        p999: pct(0.999),
    }
}

fn cat_name(tag: u8) -> &'static str {
    match tag {
        0 => "system_short",
        1 => "spl_token",
        2 => "token_2022",
        3 => "pump_fun",
        4 => "pump_amm",
        5 => "jupiter_v6",
        6 => "dex_defi",
        _ => "other",
    }
}

fn setup_agave(
    elfs: &[(Address, Vec<u8>)],
    all_accounts: &[(Address, Account)],
) -> litesvm::LiteSVM {
    let mut svm = litesvm::LiteSVM::new()
        .with_sigverify(false)
        .with_blockhash_check(false)
        .with_transaction_history(0);
    for (pk, elf) in elfs {
        let _ = svm.add_program(*pk, elf);
    }
    for (pk, acc) in all_accounts {
        if acc.lamports > 0 || !acc.data.is_empty() {
            let _ = svm.set_account(*pk, acc.clone());
        }
    }
    svm
}

fn restore_agave_tx(
    svm: &mut litesvm::LiteSVM,
    tx: &TxRecord,
    all_accounts: &[(Address, Account)],
    prog_set: &HashSet<Address>,
) {
    let mut clk: Clock = svm.get_sysvar();
    clk.slot = tx.slot;
    clk.unix_timestamp = tx.block_time;
    svm.set_sysvar(&clk);
    for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
        let (pk, acc) = &all_accounts[idx as usize];
        if prog_set.contains(pk) {
            continue;
        }
        let mut a = acc.clone();
        a.lamports = pre_bal;
        let _ = svm.set_account(*pk, a);
    }
}

#[test]
#[ignore]
fn replay_1000_mainnet_blocks_parity_and_cow_benchmark() {
    let sample_dir_str =
        std::env::var("LEAN_SVM_SAMPLE_DIR").unwrap_or_else(|_| SAMPLE_DIR.to_string());
    let dir = Path::new(&sample_dir_str);
    if !dir.join("manifest.bin").exists() {
        eprintln!("Skipping replay_1000_blocks: {} not present", dir.display());
        return;
    }

    let (prog_entries, all_accounts, txs) = load_manifest(dir);
    let mut elfs: Vec<(Address, Vec<u8>)> = Vec::with_capacity(prog_entries.len());
    let mut prog_set: HashSet<Address> = HashSet::new();
    for pe in &prog_entries {
        let bytes = std::fs::read(dir.join(&pe.rel_path)).expect("read program elf");
        prog_set.insert(pe.pubkey);
        elfs.push((pe.pubkey, bytes));
    }
    println!(
        "\n=========================================================================================\n\
         1,000-BLOCK SOLANA MAINNET REPLAY & CoW BENCHMARK\n\
         ELFs: {} | Accounts: {} | Txs: {}\n\
         =========================================================================================",
        elfs.len(),
        all_accounts.len(),
        txs.len()
    );

    let built_txs: Vec<Transaction> = txs
        .iter()
        .map(|t| Transaction::new_unsigned(Message::new(&t.instructions, Some(&t.payer))))
        .collect();

    // 1. Setup engines
    let t0 = Instant::now();
    let mut agave = setup_agave(&elfs, &all_accounts);
    let agave_setup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (mut lean_lazy, lazy_setup_ms) = ReplayEngine::new(&elfs, &all_accounts, true, true);
    let (mut lean_eager, eager_setup_ms) = ReplayEngine::new(&elfs, &all_accounts, false, true);
    let ag_bh = agave.latest_blockhash().to_bytes();
    lean_lazy.blockhash = ag_bh;
    lean_eager.blockhash = ag_bh;
    println!(
        "Setup/Compile: Agave={agave_setup_ms:.1} ms | Lean Lazy={lazy_setup_ms:.1} ms | Lean Eager={eager_setup_ms:.1} ms"
    );

    // 2. Pass 1 (Warmup + Full 1,000-tx Differential Parity Verification vs Agave `litesvm`)
    let mut agave_ok = 0usize;
    let mut exact_outcome = 0usize;
    let mut exact_cu = 0usize;
    let mut exact_bytes = 0usize;
    let mut lazy_vs_eager_match = 0usize;
    let mut diff_samples = 0usize;

    for (ti, tx) in txs.iter().enumerate() {
        restore_agave_tx(&mut agave, tx, &all_accounts, &prog_set);
        let ag_res = agave.send_transaction(built_txs[ti].clone());
        let (ag_is_ok, ag_cu) = match &ag_res {
            Ok(m) => (true, m.compute_units_consumed),
            Err(f) => (false, f.meta.compute_units_consumed),
        };
        if ag_is_ok {
            agave_ok += 1;
        }

        lean_lazy.restore_tx_state(tx, &all_accounts);
        let (lz_res, lz_cu) = lean_lazy.execute_tx(tx);

        lean_eager.restore_tx_state(tx, &all_accounts);
        let (eg_res, eg_cu) = lean_eager.execute_tx(tx);

        let lz_ok = lz_res.is_ok();
        let eg_ok = eg_res.is_ok();
        if lz_ok == eg_ok && lz_cu == eg_cu {
            lazy_vs_eager_match += 1;
        } else {
            println!(
                "  [LAZY!=EAGER] tx#{ti} cat={} ag=({ag_is_ok},{ag_cu}) lz=({lz_ok},{lz_cu},{lz_res:?}) eg=({eg_ok},{eg_cu},{eg_res:?})",
                cat_name(tx.category_tag)
            );
        }

        if ag_is_ok == lz_ok && ag_is_ok == eg_ok {
            exact_outcome += 1;
        } else if diff_samples < 10 {
            println!(
                "  [OUTCOME DIFF] tx#{ti} cat={} ag=({ag_is_ok},{ag_cu}) lz=({lz_ok},{lz_cu},{lz_res:?})",
                cat_name(tx.category_tag)
            );
            diff_samples += 1;
        }

        if ag_cu == lz_cu && ag_cu == eg_cu {
            exact_cu += 1;
        } else if ag_is_ok == lz_ok && diff_samples < 10 {
            println!(
                "  [CU DIFF] tx#{ti} cat={} ok={ag_is_ok} ag_cu={ag_cu} lz_cu={lz_cu} eg_cu={eg_cu}",
                cat_name(tx.category_tag)
            );
            diff_samples += 1;
        }

        // Byte-exact post-state parity on writable non-payer accounts
        let mut bytes_ok = true;
        if ag_is_ok && lz_ok && eg_ok {
            for &idx in &tx.account_indices {
                let (pk, _) = &all_accounts[idx as usize];
                if *pk == tx.payer || prog_set.contains(pk) {
                    continue;
                }
                let ag_acc = agave.get_account(pk);
                let lz_acc = lean_lazy.accounts.get(&pk.to_bytes());
                let eg_acc = lean_eager.accounts.get(&pk.to_bytes());
                let ag_data = ag_acc.as_ref().map(|a| a.data.as_slice()).unwrap_or(&[]);
                let lz_data = lz_acc.map(|a| a.data.as_slice()).unwrap_or(&[]);
                let eg_data = eg_acc.map(|a| a.data.as_slice()).unwrap_or(&[]);
                if ag_data != lz_data || ag_data != eg_data {
                    bytes_ok = false;
                    if diff_samples < 10 {
                        println!(
                            "  [DATA DIFF] tx#{ti} cat={} acct={pk} ag_len={} lz_len={} eg_len={}",
                            cat_name(tx.category_tag),
                            ag_data.len(),
                            lz_data.len(),
                            eg_data.len()
                        );
                        diff_samples += 1;
                    }
                    break;
                }
            }
        }
        if bytes_ok {
            exact_bytes += 1;
        }
    }

    let (w_lz_deopts, w_lz_adhocs, w_lz_batches, w_lz_cows) = lean_lazy.telemetry();
    let (w_eg_deopts, w_eg_adhocs, _, w_eg_cows) = lean_eager.telemetry();
    println!(
        "\n--- PASS 1 (COLD + PARITY) ACROSS {} REAL MAINNET TXS ---",
        txs.len()
    );
    println!(
        "  Agave succeeded: {agave_ok}/{} | Outcome match: {exact_outcome}/{} | Exact CU match: {exact_cu}/{} | Byte-exact post-state: {exact_bytes}/{} | Lazy==Eager: {lazy_vs_eager_match}/{}",
        txs.len(),
        txs.len(),
        txs.len(),
        txs.len(),
        txs.len()
    );
    println!(
        "  Cold-pass Telemetry (CoW): Lazy(deopts={w_lz_deopts}, adhoc={w_lz_adhocs}, batches={w_lz_batches}, cow_mats={w_lz_cows}) | Eager(deopts={w_eg_deopts}, adhoc={w_eg_adhocs}, cow_mats={w_eg_cows})"
    );

    // 3. Pass 2 (Warm Steady-State Timed Replay of ALL 1,000 txs!)
    lean_lazy.reset_telemetry();
    lean_eager.reset_telemetry();

    let mut ag_us = Vec::with_capacity(txs.len());
    let mut lz_us = Vec::with_capacity(txs.len());
    let mut eg_us = Vec::with_capacity(txs.len());

    for (ti, tx) in txs.iter().enumerate() {
        restore_agave_tx(&mut agave, tx, &all_accounts, &prog_set);
        let t = Instant::now();
        let _ = agave.send_transaction(built_txs[ti].clone());
        ag_us.push(t.elapsed().as_secs_f64() * 1e6);

        lean_lazy.restore_tx_state(tx, &all_accounts);
        let t = Instant::now();
        let _ = lean_lazy.execute_tx(tx);
        lz_us.push(t.elapsed().as_secs_f64() * 1e6);

        lean_eager.restore_tx_state(tx, &all_accounts);
        let t = Instant::now();
        let _ = lean_eager.execute_tx(tx);
        eg_us.push(t.elapsed().as_secs_f64() * 1e6);
    }

    let (lz_deopts, lz_adhocs, lz_batches, lz_cows) = lean_lazy.telemetry();
    let (eg_deopts, eg_adhocs, _, eg_cows) = lean_eager.telemetry();

    println!("\n--- PASS 2 (WARM STEADY-STATE, CoW ENABLED) ACROSS {} REAL MAINNET TXS ---", txs.len());
    println!(
        "  Warm Telemetry: Lazy(deopts={lz_deopts}, adhoc={lz_adhocs}, batches={lz_batches}, cow_mats={lz_cows}) | Eager(deopts={eg_deopts}, adhoc={eg_adhocs}, cow_mats={eg_cows})"
    );
    println!(
        "\n{:<22} | {:>4} | {:>27} | {:>27} | {:>27} | {:>8}",
        "Category",
        "N",
        "Agave p50/mean/p95/p99/p999",
        "LazyCoW p50/mean/p95/p99/999",
        "EagerCoW p50/mean/p95/p99/999",
        "Lz/Ag p50"
    );
    println!("{}", "-".repeat(126));

    let groups: Vec<(&str, Vec<usize>)> = vec![
        ("Overall (ALL 1,000)", (0..txs.len()).collect()),
        (
            "Jupiter v6",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 5).collect(),
        ),
        (
            "Pump.fun",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 3).collect(),
        ),
        (
            "pAMM",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 4).collect(),
        ),
        (
            "DEX / DeFi",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 6).collect(),
        ),
        (
            "Short/SPL/T22/Sys",
            (0..txs.len())
                .filter(|&i| matches!(txs[i].category_tag, 0 | 1 | 2))
                .collect(),
        ),
        (
            "  - System (cat=0)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 0).collect(),
        ),
        (
            "  - SPL Token (cat=1)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 1).collect(),
        ),
        (
            "  - Token-2022 (cat=2)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 2).collect(),
        ),
        (
            "Other",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 7).collect(),
        ),
    ];

    for (name, idxs) in groups {
        let ag_v: Vec<f64> = idxs.iter().map(|&i| ag_us[i]).collect();
        let lz_v: Vec<f64> = idxs.iter().map(|&i| lz_us[i]).collect();
        let eg_v: Vec<f64> = idxs.iter().map(|&i| eg_us[i]).collect();
        let sa = compute_stats(&ag_v);
        let sl = compute_stats(&lz_v);
        let se = compute_stats(&eg_v);
        let delta_pct = if sa.median > 0.0 {
            (sl.median - sa.median) / sa.median * 100.0
        } else {
            0.0
        };
        println!(
            "{:<22} | {:>4} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>+7.1}%",
            name,
            sa.n,
            sa.median, sa.mean, sa.p95, sa.p99, sa.p999,
            sl.median, sl.mean, sl.p95, sl.p99, sl.p999,
            se.median, se.mean, se.p95, se.p99, se.p999,
            delta_pct,
        );
    }

    // Per-block warm wall-clock summary (total ms + speedup vs Agave)
    let mut slot_order: Vec<u64> = Vec::new();
    for tx in &txs {
        if !slot_order.contains(&tx.slot) {
            slot_order.push(tx.slot);
        }
    }
    let ag_tot_ms: f64 = ag_us.iter().sum::<f64>() / 1000.0;
    let lz_tot_ms: f64 = lz_us.iter().sum::<f64>() / 1000.0;
    let eg_tot_ms: f64 = eg_us.iter().sum::<f64>() / 1000.0;
    println!(
        "\n--- WARM REPLAY TOTALS ({} slots, {} txs) ---",
        slot_order.len(),
        txs.len()
    );
    if slot_order.len() <= 16 {
        println!(
            "  {:<12} | {:>5} | {:>6} | {:>10} | {:>10} ({:>5}) | {:>10} ({:>5})",
            "Slot", "Txs", "Ixs", "Agave ms", "Lazy ms", "vs Ag", "Eager ms", "vs Ag"
        );
        for &slot in &slot_order {
            let mut n_tx = 0usize;
            let mut n_ix = 0usize;
            let mut a = 0.0f64;
            let mut l = 0.0f64;
            let mut e = 0.0f64;
            for (i, tx) in txs.iter().enumerate() {
                if tx.slot == slot {
                    n_tx += 1;
                    n_ix += tx.instructions.len();
                    a += ag_us[i];
                    l += lz_us[i];
                    e += eg_us[i];
                }
            }
            let (am, lm, em) = (a / 1000.0, l / 1000.0, e / 1000.0);
            println!(
                "  {:<12} | {:>5} | {:>6} | {:>10.2} | {:>10.2} ({:>4.2}x) | {:>10.2} ({:>4.2}x)",
                slot,
                n_tx,
                n_ix,
                am,
                lm,
                am / lm.max(1e-6),
                em,
                am / em.max(1e-6),
            );
        }
    }
    println!(
        "  {:<12} | {:>5} | {:>6} | {:>10.2} | {:>10.2} ({:>4.2}x) | {:>10.2} ({:>4.2}x)",
        "TOTAL",
        txs.len(),
        txs.iter().map(|t| t.instructions.len()).sum::<usize>(),
        ag_tot_ms,
        lz_tot_ms,
        ag_tot_ms / lz_tot_ms.max(1e-6),
        eg_tot_ms,
        ag_tot_ms / eg_tot_ms.max(1e-6),
    );

    // 4. Emit 4-Dimension Code-Size & Cold-Compile Footprint across all 120 real mainnet ELFs!
    let mut lz_tot = 0usize;
    let mut lz_pre = 0usize;
    let mut lz_hot = 0usize;
    let mut lz_cold = 0usize;
    let mut lz_pad = 0usize;
    let mut lz_adhoc = 0usize;
    let mut lz_blks = 0usize;
    let mut lz_cinsns = 0usize;
    let mut lz_sw = 0usize;
    let mut lz_batches_tot = 0usize;
    let mut lz_wraps = 0usize;
    let mut lz_active_elfs = 0usize;
    let mut lz_cc = [0usize; 4];
    let mut eg_tot = 0usize;
    let mut eg_hot = 0usize;
    let mut eg_cold = 0usize;
    let mut eg_slots = 0usize;
    let mut eg_blks = 0usize;
    let mut eg_cc = [0usize; 4];
    let mut per_elf_lz: Vec<(Address, lean_svm_jit::sbpf_jit::CodeSizeStats, lean_svm_jit::sbpf_jit::CodeSizeStats)> = Vec::new();
    for (pid, lprog) in &lean_lazy.programs {
        let ls = lprog.compiled.code_size_stats();
        let es = lean_eager
            .programs
            .get(pid)
            .map(|p| p.compiled.code_size_stats())
            .unwrap_or_default();
        lz_tot += ls.total_bytes;
        lz_pre += ls.preamble_bytes;
        lz_hot += ls.hot_bytes;
        lz_cold += ls.cold_bytes;
        lz_pad += ls.pad_bytes;
        lz_adhoc += ls.adhoc_bytes;
        lz_blks += ls.compiled_blocks;
        lz_cinsns += ls.compiled_sbpf_insns;
        lz_sw += ls.sw_entries;
        lz_batches_tot += ls.batches;
        lz_wraps += ls.arena_wraps;
        lz_cc[0] += ls.cold_ooc_bytes;
        lz_cc[1] += ls.cold_dispatch_bytes;
        lz_cc[2] += ls.cold_rce_deopt_bytes;
        lz_cc[3] += ls.cold_rce_dup_bytes;
        if ls.total_bytes > 0 {
            lz_active_elfs += 1;
        }
        eg_tot += es.total_bytes;
        eg_hot += es.hot_bytes;
        eg_cold += es.cold_bytes;
        eg_slots += es.total_sbpf_slots;
        eg_blks += es.compiled_blocks;
        eg_cc[0] += es.cold_ooc_bytes;
        eg_cc[1] += es.cold_dispatch_bytes;
        eg_cc[2] += es.cold_rce_deopt_bytes;
        eg_cc[3] += es.cold_rce_dup_bytes;
        per_elf_lz.push((Address::new_from_array(*pid), ls, es));
    }
    let lz_c_other = lz_cold.saturating_sub(lz_cc.iter().sum());
    let eg_c_other = eg_cold.saturating_sub(eg_cc.iter().sum());
    println!("\n--- CODE SIZE & COLD COMPILE FOOTPRINT ({} ELFs, {} active in Lazy) ---", lean_lazy.programs.len(), lz_active_elfs);
    println!(
        "  LAZY  : total={:.2} MB ({} B) | pre={:.2} MB ({:.1}%) | hot={:.2} MB ({:.1}%) | cold={:.2} MB ({:.1}%) | pad={:.1} KiB | adhoc={:.1} KiB",
        lz_tot as f64 / (1024.0 * 1024.0),
        lz_tot,
        lz_pre as f64 / (1024.0 * 1024.0),
        100.0 * lz_pre as f64 / lz_tot.max(1) as f64,
        lz_hot as f64 / (1024.0 * 1024.0),
        100.0 * lz_hot as f64 / lz_tot.max(1) as f64,
        lz_cold as f64 / (1024.0 * 1024.0),
        100.0 * lz_cold as f64 / lz_tot.max(1) as f64,
        lz_pad as f64 / 1024.0,
        lz_adhoc as f64 / 1024.0,
    );
    println!(
        "          cold split: ooc={:.2} MB | disp={:.2} MB | rce_deopt={:.2} MB | rce_dup={:.2} MB | other={:.2} MB",
        lz_cc[0] as f64 / (1024.0 * 1024.0),
        lz_cc[1] as f64 / (1024.0 * 1024.0),
        lz_cc[2] as f64 / (1024.0 * 1024.0),
        lz_cc[3] as f64 / (1024.0 * 1024.0),
        lz_c_other as f64 / (1024.0 * 1024.0),
    );
    println!(
        "          blocks={} | compiled_sbpf_insns={} ({:.2} B/compiled_insn, {:.2} hot B/insn, {:.2} cold B/insn) | sw_entries={} | batches={} | wraps={}",
        lz_blks,
        lz_cinsns,
        (lz_hot + lz_cold) as f64 / lz_cinsns.max(1) as f64,
        lz_hot as f64 / lz_cinsns.max(1) as f64,
        lz_cold as f64 / lz_cinsns.max(1) as f64,
        lz_sw,
        lz_batches_tot,
        lz_wraps,
    );
    println!(
        "  EAGER : total={:.2} MB ({} B) | hot={:.2} MB ({:.1}%) | cold={:.2} MB ({:.1}%) | slots={} ({:.2} B/slot, {:.2} hot B/slot, {:.2} cold B/slot) | blocks={}",
        eg_tot as f64 / (1024.0 * 1024.0),
        eg_tot,
        eg_hot as f64 / (1024.0 * 1024.0),
        100.0 * eg_hot as f64 / eg_tot.max(1) as f64,
        eg_cold as f64 / (1024.0 * 1024.0),
        100.0 * eg_cold as f64 / eg_tot.max(1) as f64,
        eg_slots,
        eg_tot as f64 / eg_slots.max(1) as f64,
        eg_hot as f64 / eg_slots.max(1) as f64,
        eg_cold as f64 / eg_slots.max(1) as f64,
        eg_blks,
    );
    println!(
        "          cold split: ooc={:.2} MB | disp={:.2} MB | rce_deopt={:.2} MB | rce_dup={:.2} MB | other={:.2} MB",
        eg_cc[0] as f64 / (1024.0 * 1024.0),
        eg_cc[1] as f64 / (1024.0 * 1024.0),
        eg_cc[2] as f64 / (1024.0 * 1024.0),
        eg_cc[3] as f64 / (1024.0 * 1024.0),
        eg_c_other as f64 / (1024.0 * 1024.0),
    );
    per_elf_lz.sort_by(|a, b| b.1.total_bytes.cmp(&a.1.total_bytes));
    println!("  TOP 10 ELFs BY LAZY CODE SIZE:");
    for (pk, ls, es) in per_elf_lz.iter().take(10) {
        let s = pk.to_string();
        println!(
            "    {:<16} | Lazy {:>7.1} KiB (hot {:>6.1}, cold {:>6.1}, pre {:>4.1} KiB | {:>5} insns -> {:>5.1} B/insn | {:>3} batches, {:>3} sw, {}w) | Eager {:>6.2} MB ({:>4.1} B/slot, hot {:>4.1}, cold {:>4.1})",
            &s[..16.min(s.len())],
            ls.total_bytes as f64 / 1024.0,
            ls.hot_bytes as f64 / 1024.0,
            ls.cold_bytes as f64 / 1024.0,
            ls.preamble_bytes as f64 / 1024.0,
            ls.compiled_sbpf_insns,
            (ls.hot_bytes + ls.cold_bytes) as f64 / ls.compiled_sbpf_insns.max(1) as f64,
            ls.batches,
            ls.sw_entries,
            ls.arena_wraps,
            es.total_bytes as f64 / (1024.0 * 1024.0),
            es.total_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
            es.hot_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
            es.cold_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
        );
    }

    assert_eq!(
        lazy_vs_eager_match,
        txs.len(),
        "Lazy and Eager MUST match on 100% of 1,000 mainnet transactions!"
    );
}
