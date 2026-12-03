//! Succinct, zero-dependency Solana native & SPL built-in programs:
//! - System Program (`11111111111111111111111111111111`)
//! - Compute Budget Program (`ComputeBudget111111111111111111111111111111`)
//! - Associated Token Account Program (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`)
//!
//! Bundled real mainnet sBPF ELFs automatically deployed by `SvmEngine::new()`:
//! - SPL Token Program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`): `pinocchio_token_program.so`
//! - SPL Token-2022 Program (`TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`): `spl_token_2022.so`

use crate::crypto::{find_program_address, Sha256};
use crate::memory::InvokeAccount;
use crate::syscalls::RentData;

pub const SYSTEM_PROGRAM_ID: [u8; 32] = [0u8; 32];

/// `ComputeBudget111111111111111111111111111111`
pub const COMPUTE_BUDGET_PROGRAM_ID: [u8; 32] = [
    3, 6, 70, 111, 229, 33, 23, 50, 255, 236, 173, 186, 114, 195, 155, 231, 188, 140, 229, 187,
    197, 247, 18, 107, 44, 67, 155, 58, 64, 0, 0, 0,
];

/// `TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`
pub const SPL_TOKEN_PROGRAM_ID: [u8; 32] = [
    6, 221, 246, 225, 215, 101, 161, 147, 217, 203, 225, 70, 206, 235, 121, 172, 28, 180, 133, 237,
    95, 91, 55, 145, 58, 140, 245, 133, 126, 255, 0, 169,
];

/// Real Solana mainnet SPL Token (`p-token` / `pinocchio_token_program.so`) sBPF ELF binary,
/// automatically deployed at `SPL_TOKEN_PROGRAM_ID` by `SvmEngine::new()`.
pub const PINOCCHIO_TOKEN_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/pinocchio_token_program.so");

/// `TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`
pub const SPL_TOKEN_2022_PROGRAM_ID: [u8; 32] = [
    6, 221, 246, 225, 238, 117, 143, 222, 24, 66, 93, 188, 228, 108, 205, 218, 182, 26, 252, 77,
    131, 185, 13, 39, 254, 189, 249, 40, 216, 161, 139, 252,
];

/// Real Solana mainnet SPL Token-2022 (`spl_token_2022.so`) sBPF ELF binary,
/// automatically deployed at `SPL_TOKEN_2022_PROGRAM_ID` by `SvmEngine::new()`.
pub const SPL_TOKEN_2022_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/spl_token_2022.so");

/// `ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`
pub const ATA_PROGRAM_ID: [u8; 32] = [
    140, 151, 37, 143, 78, 36, 137, 241, 187, 61, 16, 41, 20, 142, 13, 131, 11, 90, 19, 153, 218,
    255, 16, 132, 4, 142, 123, 216, 219, 233, 248, 89,
];

/// `BPFLoaderUpgradeab1e11111111111111111111111`
pub const BPF_LOADER_UPGRADEABLE_ID: [u8; 32] = [
    2, 168, 246, 145, 78, 136, 161, 176, 226, 16, 21, 62, 247, 99, 174, 43, 0, 194, 185, 61, 22,
    193, 36, 210, 192, 83, 122, 16, 4, 128, 0, 0,
];

/// `SysvarC1ock11111111111111111111111111111111`
pub const SYSVAR_CLOCK_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 199, 116, 201, 40, 86, 99, 152, 105, 29, 94, 182, 139, 94, 184, 163, 155,
    75, 109, 92, 115, 85, 91, 33, 0, 0, 0, 0,
];

/// `SysvarRent111111111111111111111111111111111`
pub const SYSVAR_RENT_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 44, 92, 81, 33, 140, 201, 76, 61, 74, 241, 127, 88, 218, 238, 8, 155, 161,
    253, 68, 227, 219, 217, 138, 0, 0, 0, 0,
];

/// `SysvarEpochSchedu1e111111111111111111111111`
pub const SYSVAR_EPOCH_SCHEDULE_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 220, 63, 238, 2, 211, 228, 127, 1, 0, 248, 176, 84, 247, 148, 46, 96, 89,
    30, 63, 80, 135, 25, 168, 5, 0, 0, 0,
];

/// `SysvarEpochRewards1111111111111111111111111`
pub const SYSVAR_EPOCH_REWARDS_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 220, 63, 238, 2, 165, 88, 191, 131, 206, 102, 225, 68, 66, 42, 28, 52,
    149, 11, 39, 193, 134, 155, 90, 156, 0, 0, 0,
];

/// `SysvarLastRestartS1ot1111111111111111111111`
pub const SYSVAR_LAST_RESTART_SLOT_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 6, 221, 225, 205, 63, 148, 125, 202, 180, 200, 244, 244, 245, 27, 173, 15,
    152, 19, 184, 0, 210, 137, 71, 31, 192, 0, 0,
];

/// `SysvarS1otHashes111111111111111111111111111`
pub const SYSVAR_SLOT_HASHES_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 47, 10, 175, 198, 242, 101, 227, 251, 119, 204, 122, 218, 130, 197, 41,
    208, 190, 59, 19, 110, 45, 0, 85, 32, 0, 0, 0,
];

/// `SysvarStakeHistory1111111111111111111111111`
pub const SYSVAR_STAKE_HISTORY_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 53, 132, 208, 254, 237, 155, 179, 67, 29, 19, 32, 107, 229, 68, 40, 27,
    87, 184, 86, 108, 197, 55, 95, 244, 0, 0, 0,
];

/// `SysvarRecentB1ockHashes11111111111111111111`
pub const SYSVAR_RECENT_BLOCKHASHES_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 44, 86, 142, 224, 138, 132, 95, 115, 210, 151, 136, 207, 3, 92, 49, 69,
    178, 26, 179, 68, 216, 6, 46, 169, 64, 0, 0,
];

/// `SysvarFees111111111111111111111111111111111`
pub const SYSVAR_FEES_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 226, 90, 141, 131, 80, 60, 37, 26, 122, 240, 113, 38, 253, 114, 0, 223,
    111, 196, 237, 82, 106, 156, 144, 0, 0, 0, 0,
];

/// `Sysvar1nstructions1111111111111111111111111`
pub const SYSVAR_INSTRUCTIONS_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
];

/// `Sysvar1111111111111111111111111111111111111`
pub const SYSVAR_OWNER_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 117, 247, 41, 199, 61, 147, 64, 143, 33, 97, 32, 6, 126, 216, 140, 118,
    224, 140, 40, 127, 193, 148, 96, 0, 0, 0, 0,
];

/// `1nc1nerator11111111111111111111111111111111` (exempt from post-tx rent-exemption checks)
pub const INCINERATOR_ID: [u8; 32] = [
    0, 51, 144, 114, 141, 52, 17, 96, 121, 189, 201, 17, 191, 255, 0, 219, 212, 77, 46, 205, 204,
    247, 156, 166, 225, 0, 56, 225, 0, 0, 0, 0,
];

pub fn is_builtin_program(program_id: &[u8; 32]) -> bool {
    *program_id == SYSTEM_PROGRAM_ID
        || *program_id == COMPUTE_BUDGET_PROGRAM_ID
        || *program_id == ATA_PROGRAM_ID
}

/// Execute a built-in program instruction in-place. Returns `Ok(cu_cost)` or `Err(error_code)`.
pub fn execute_builtin(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<u64, u64> {
    execute_builtin_with_context(program_id, accounts, data, &[0u8; 32], &RentData::default())
}

/// Execute a built-in program instruction with explicit blockhash and rent context
/// (required for exact `AdvanceNonceAccount` / `InitializeNonceAccount` / `WithdrawNonceAccount` parity).
pub fn execute_builtin_with_context(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    rent: &RentData,
) -> Result<u64, u64> {
    if *program_id == SYSTEM_PROGRAM_ID {
        exec_system_program(accounts, data, blockhash, rent).map(|()| 150)
    } else if *program_id == COMPUTE_BUDGET_PROGRAM_ID {
        Ok(150)
    } else if *program_id == ATA_PROGRAM_ID {
        exec_ata_program(accounts, data).map(|()| 5_000)
    } else {
        Err(1)
    }
}

const MAX_PERMITTED_DATA_LENGTH: u64 = 10 * 1024 * 1024;
const MAX_SEED_LEN: usize = 32;
const PDA_MARKER: &[u8; 21] = b"ProgramDerivedAddress";
const DEFAULT_LAMPORTS_PER_SIGNATURE: u64 = 5_000;

/// Exact Solana `Pubkey::create_with_seed(base, seed, owner)`.
fn create_with_seed(base: &[u8; 32], seed: &str, owner: &[u8; 32]) -> Result<[u8; 32], u64> {
    if seed.len() > MAX_SEED_LEN {
        return Err(13u64 << 32); // MaxSeedLengthExceeded
    }
    if &owner[owner.len() - PDA_MARKER.len()..] == PDA_MARKER {
        return Err(18u64 << 32); // IllegalOwner
    }
    Ok(Sha256::hash_slices(&[base, seed.as_bytes(), owner]))
}

/// Exact Solana `DurableNonce::from_blockhash(blockhash)`.
fn durable_nonce_from_blockhash(blockhash: &[u8; 32]) -> [u8; 32] {
    Sha256::hash_slices(&[b"DURABLE_NONCE", blockhash])
}

/// Parse a bincode-encoded UTF-8 `String` (`u64` LE byte length + UTF-8 bytes).
fn read_bincode_str<'a>(data: &'a [u8], off: &mut usize) -> Result<&'a str, u64> {
    if *off + 8 > data.len() {
        return Err(3u64 << 32); // InvalidInstructionData
    }
    let len = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap()) as usize;
    *off += 8;
    if len > 1280 || *off + len > data.len() {
        return Err(3u64 << 32);
    }
    let s = std::str::from_utf8(&data[*off..*off + len]).map_err(|_| 3u64 << 32)?;
    *off += len;
    Ok(s)
}

fn has_signer(accounts: &[InvokeAccount], key: &[u8; 32]) -> bool {
    accounts.iter().any(|a| a.key == *key && a.is_signer)
}

fn sys_allocate(
    account: &mut InvokeAccount,
    signer_ok: bool,
    space: u64,
) -> Result<(), u64> {
    if !signer_ok {
        return Err(8u64 << 32); // MissingRequiredSignature
    }
    if !account.is_writable {
        return Err(5); // Readonly
    }
    if !account.account.data.is_empty() || account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(1u64 << 32); // SystemError::AccountAlreadyInUse (Custom(0))
    }
    if space > MAX_PERMITTED_DATA_LENGTH {
        return Err(3); // SystemError::InvalidAccountDataLength
    }
    account.account.data = vec![0u8; space as usize];
    Ok(())
}

fn sys_assign(
    account: &mut InvokeAccount,
    signer_ok: bool,
    owner: &[u8; 32],
) -> Result<(), u64> {
    if account.account.owner == *owner {
        return Ok(());
    }
    if !signer_ok {
        return Err(8u64 << 32); // MissingRequiredSignature
    }
    if !account.is_writable {
        return Err(5);
    }
    if account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(23u64 << 32); // InvalidAccountOwner
    }
    account.account.owner = *owner;
    Ok(())
}

fn sys_transfer_verified(
    accounts: &mut [InvokeAccount],
    from_idx: usize,
    to_idx: usize,
    lamports: u64,
) -> Result<(), u64> {
    if !accounts[from_idx].is_writable || !accounts[to_idx].is_writable {
        return Err(5); // Readonly
    }
    if !accounts[from_idx].account.data.is_empty() {
        return Err(2u64 << 32); // InvalidArgument: Transfer from account with data disallowed
    }
    if accounts[from_idx].account.lamports < lamports {
        return Err(1); // SystemError::ResultWithNegativeLamports
    }
    if accounts[from_idx].key == accounts[to_idx].key {
        return Ok(());
    }
    accounts[from_idx].account.lamports -= lamports;
    accounts[to_idx].account.lamports = accounts[to_idx]
        .account
        .lamports
        .checked_add(lamports)
        .ok_or(6u64 << 32)?;
    Ok(())
}

/// Deserialize Solana `nonce::versions::Versions` (80-byte bincode format).
/// Returns `(is_legacy, Option<(authority, durable_nonce, lamports_per_signature)>)`.
fn parse_nonce_state(data: &[u8]) -> Result<(bool, Option<([u8; 32], [u8; 32], u64)>), u64> {
    if data.len() < 8 {
        return Err(4u64 << 32); // InvalidAccountData
    }
    let version = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let is_legacy = match version {
        0 => true,
        1 => false,
        _ => return Err(4u64 << 32),
    };
    let state = u32::from_le_bytes(data[4..8].try_into().unwrap());
    match state {
        0 => Ok((is_legacy, None)), // Uninitialized
        1 => {
            if data.len() < 80 {
                return Err(4u64 << 32);
            }
            let mut authority = [0u8; 32];
            authority.copy_from_slice(&data[8..40]);
            let mut durable_nonce = [0u8; 32];
            durable_nonce.copy_from_slice(&data[40..72]);
            let lps = u64::from_le_bytes(data[72..80].try_into().unwrap());
            Ok((is_legacy, Some((authority, durable_nonce, lps))))
        }
        _ => Err(4u64 << 32),
    }
}

fn write_nonce_state(
    data: &mut [u8],
    initialized: Option<([u8; 32], [u8; 32], u64)>,
) -> Result<(), u64> {
    match initialized {
        None => {
            if data.len() < 8 {
                return Err(5u64 << 32); // AccountDataTooSmall
            }
            data[0..4].copy_from_slice(&1u32.to_le_bytes()); // Versions::Current
            data[4..8].copy_from_slice(&0u32.to_le_bytes()); // State::Uninitialized
            Ok(())
        }
        Some((authority, durable_nonce, lps)) => {
            if data.len() < 80 {
                return Err(5u64 << 32); // AccountDataTooSmall
            }
            data[0..4].copy_from_slice(&1u32.to_le_bytes()); // Versions::Current
            data[4..8].copy_from_slice(&1u32.to_le_bytes()); // State::Initialized
            data[8..40].copy_from_slice(&authority);
            data[40..72].copy_from_slice(&durable_nonce);
            data[72..80].copy_from_slice(&lps.to_le_bytes());
            Ok(())
        }
    }
}

fn exec_system_program(
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    rent: &RentData,
) -> Result<(), u64> {
    if data.len() < 4 {
        return Err(2); // InvalidInstructionData
    }
    let disc = u32::from_le_bytes(data[0..4].try_into().unwrap());
    match disc {
        // 0: CreateAccount { lamports: u64, space: u64, owner: [u8; 32] }
        0 => {
            if data.len() < 52 || accounts.len() < 2 {
                return Err(2);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let space = u64::from_le_bytes(data[12..20].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[20..52]);
            let to_signer = has_signer(accounts, &accounts[1].key);
            if accounts[1].account.lamports > 0 {
                return Err(1); // AccountAlreadyInUse
            }
            sys_allocate(&mut accounts[1], to_signer, space)?;
            sys_assign(&mut accounts[1], to_signer, &owner)?;
            if !accounts[0].is_signer {
                return Err(8); // MissingRequiredSignature
            }
            sys_transfer_verified(accounts, 0, 1, lamports)
        }
        // 1: Assign { owner: [u8; 32] }
        1 => {
            if data.len() < 36 || accounts.is_empty() {
                return Err(2);
            }
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[4..36]);
            let signer_ok = has_signer(accounts, &accounts[0].key);
            sys_assign(&mut accounts[0], signer_ok, &owner)
        }
        // 2: Transfer { lamports: u64 }
        2 => {
            if data.len() < 12 || accounts.len() < 2 {
                return Err(2);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            if !accounts[0].is_signer {
                return Err(8);
            }
            sys_transfer_verified(accounts, 0, 1, lamports)
        }
        // 3: CreateAccountWithSeed { base: [u8; 32], seed: String, lamports: u64, space: u64, owner: [u8; 32] }
        3 => {
            if data.len() < 4 + 32 + 8 + 8 + 8 + 32 || accounts.len() < 2 {
                return Err(2);
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 48 > data.len() {
                return Err(2);
            }
            let lamports = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let space = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off + 16..off + 48]);
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[1].key != derived {
                return Err(6); // SystemError::AddressWithSeedMismatch
            }
            let base_signer = has_signer(accounts, &base);
            if accounts[1].account.lamports > 0 {
                return Err(1); // AccountAlreadyInUse
            }
            sys_allocate(&mut accounts[1], base_signer, space)?;
            sys_assign(&mut accounts[1], base_signer, &owner)?;
            if !accounts[0].is_signer {
                return Err(8);
            }
            sys_transfer_verified(accounts, 0, 1, lamports)
        }
        // 4: AdvanceNonceAccount
        4 => {
            if accounts.len() < 2 {
                return Err(11u64 << 32); // NotEnoughAccountKeys
            }
            if accounts[1].key != SYSVAR_RECENT_BLOCKHASHES_ID {
                return Err(2u64 << 32); // InvalidArgument
            }
            if !accounts[0].is_writable {
                return Err(2u64 << 32);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(23u64 << 32); // InvalidAccountOwner
            }
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            let Some((authority, cur_nonce, _)) = parsed else {
                return Err(4u64 << 32); // InvalidAccountData (Uninitialized)
            };
            if !has_signer(accounts, &authority) {
                return Err(8u64 << 32); // MissingRequiredSignature
            }
            let next_nonce = durable_nonce_from_blockhash(blockhash);
            if cur_nonce == next_nonce {
                return Err(6); // SystemError::NonceBlockhashNotExpired
            }
            write_nonce_state(
                &mut accounts[0].account.data,
                Some((authority, next_nonce, DEFAULT_LAMPORTS_PER_SIGNATURE)),
            )
        }
        // 5: WithdrawNonceAccount(lamports: u64)
        5 => {
            if data.len() < 12 || accounts.len() < 4 {
                return Err(2);
            }
            if accounts[2].key != SYSVAR_RECENT_BLOCKHASHES_ID
                || accounts[3].key != SYSVAR_RENT_ID
            {
                return Err(2u64 << 32);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            if !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(2u64 << 32);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(23u64 << 32);
            }
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            match parsed {
                None => {
                    if lamports > accounts[0].account.lamports {
                        return Err(6u64 << 32); // InsufficientFunds
                    }
                    if !has_signer(accounts, &accounts[0].key) {
                        return Err(8u64 << 32);
                    }
                }
                Some((authority, cur_nonce, _)) => {
                    if lamports == accounts[0].account.lamports {
                        let next_nonce = durable_nonce_from_blockhash(blockhash);
                        if cur_nonce == next_nonce {
                            return Err(6); // NonceBlockhashNotExpired
                        }
                        if !has_signer(accounts, &authority) {
                            return Err(8u64 << 32);
                        }
                        write_nonce_state(&mut accounts[0].account.data, None)?;
                    } else {
                        let min_bal = rent.minimum_balance(accounts[0].account.data.len());
                        let needed = lamports.checked_add(min_bal).ok_or(6u64 << 32)?;
                        if needed > accounts[0].account.lamports {
                            return Err(6u64 << 32);
                        }
                        if !has_signer(accounts, &authority) {
                            return Err(8u64 << 32);
                        }
                    }
                }
            }
            if accounts[0].key != accounts[1].key {
                accounts[0].account.lamports -= lamports;
                accounts[1].account.lamports = accounts[1]
                    .account
                    .lamports
                    .checked_add(lamports)
                    .ok_or(6u64 << 32)?;
            }
            Ok(())
        }
        // 6: InitializeNonceAccount(authority: [u8; 32])
        6 => {
            if data.len() < 36 || accounts.len() < 3 {
                return Err(2);
            }
            if accounts[1].key != SYSVAR_RECENT_BLOCKHASHES_ID
                || accounts[2].key != SYSVAR_RENT_ID
            {
                return Err(2u64 << 32);
            }
            if !accounts[0].is_writable {
                return Err(2u64 << 32);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(23u64 << 32);
            }
            let mut authority = [0u8; 32];
            authority.copy_from_slice(&data[4..36]);
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            if parsed.is_some() {
                return Err(4u64 << 32); // Already initialized
            }
            let min_bal = rent.minimum_balance(accounts[0].account.data.len());
            if accounts[0].account.lamports < min_bal {
                return Err(6u64 << 32);
            }
            let next_nonce = durable_nonce_from_blockhash(blockhash);
            write_nonce_state(
                &mut accounts[0].account.data,
                Some((authority, next_nonce, DEFAULT_LAMPORTS_PER_SIGNATURE)),
            )
        }
        // 7: AuthorizeNonceAccount(new_authority: [u8; 32])
        7 => {
            if data.len() < 36 || accounts.is_empty() {
                return Err(2);
            }
            if !accounts[0].is_writable {
                return Err(2u64 << 32);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(23u64 << 32);
            }
            let mut new_auth = [0u8; 32];
            new_auth.copy_from_slice(&data[4..36]);
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            let Some((authority, cur_nonce, lps)) = parsed else {
                return Err(4u64 << 32);
            };
            if !has_signer(accounts, &authority) {
                return Err(8u64 << 32);
            }
            write_nonce_state(&mut accounts[0].account.data, Some((new_auth, cur_nonce, lps)))
        }
        // 8: Allocate { space: u64 }
        8 => {
            if data.len() < 12 || accounts.is_empty() {
                return Err(2);
            }
            let space = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let signer_ok = has_signer(accounts, &accounts[0].key);
            sys_allocate(&mut accounts[0], signer_ok, space)
        }
        // 9: AllocateWithSeed { base: [u8; 32], seed: String, space: u64, owner: [u8; 32] }
        9 => {
            if data.len() < 4 + 32 + 8 + 8 + 32 || accounts.is_empty() {
                return Err(2);
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 40 > data.len() {
                return Err(2);
            }
            let space = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off + 8..off + 40]);
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[0].key != derived {
                return Err(6); // AddressWithSeedMismatch
            }
            let base_signer = has_signer(accounts, &base);
            sys_allocate(&mut accounts[0], base_signer, space)?;
            sys_assign(&mut accounts[0], base_signer, &owner)
        }
        // 10: AssignWithSeed { base: [u8; 32], seed: String, owner: [u8; 32] }
        10 => {
            if data.len() < 4 + 32 + 8 + 32 || accounts.is_empty() {
                return Err(2);
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 32 > data.len() {
                return Err(2);
            }
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off..off + 32]);
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[0].key != derived {
                return Err(6);
            }
            let base_signer = has_signer(accounts, &base);
            sys_assign(&mut accounts[0], base_signer, &owner)
        }
        // 11: TransferWithSeed { lamports: u64, from_seed: String, from_owner: [u8; 32] }
        11 => {
            if data.len() < 4 + 8 + 8 + 32 || accounts.len() < 3 {
                return Err(2);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let mut off = 12;
            let from_seed = read_bincode_str(data, &mut off)?;
            if off + 32 > data.len() {
                return Err(2);
            }
            let mut from_owner = [0u8; 32];
            from_owner.copy_from_slice(&data[off..off + 32]);
            if !accounts[1].is_signer {
                return Err(8u64 << 32);
            }
            let derived = create_with_seed(&accounts[1].key, from_seed, &from_owner)?;
            if accounts[0].key != derived {
                return Err(6);
            }
            sys_transfer_verified(accounts, 0, 2, lamports)
        }
        // 12: UpgradeNonceAccount
        12 => {
            if accounts.is_empty() {
                return Err(11u64 << 32);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(23u64 << 32);
            }
            if !accounts[0].is_writable {
                return Err(2u64 << 32);
            }
            let (is_legacy, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            if !is_legacy {
                return Err(2u64 << 32);
            }
            let Some((authority, cur_bh, lps)) = parsed else {
                return Err(2u64 << 32);
            };
            let upgraded_nonce = durable_nonce_from_blockhash(&cur_bh);
            write_nonce_state(
                &mut accounts[0].account.data,
                Some((authority, upgraded_nonce, lps)),
            )
        }
        _ => Err(2),
    }
}

/// Associated Token Account program (`Create` = 0, `CreateIdempotent` = 1).
fn exec_ata_program(accounts: &mut [InvokeAccount], data: &[u8]) -> Result<(), u64> {
    let idempotent = data.first().copied() == Some(1);
    if accounts.len() < 6 {
        return Err(2);
    }
    let owner = accounts[2].key;
    let mint = accounts[3].key;
    let token_prog = accounts[5].key;
    let (expected_ata, _) = find_program_address(&[&owner, &token_prog, &mint], &ATA_PROGRAM_ID)
        .ok_or(2u64)?;
    if accounts[1].key != expected_ata {
        return Err(2);
    }
    if !accounts[1].account.data.is_empty() {
        return if idempotent { Ok(()) } else { Err(6) };
    }
    let rent_lamports = 2_039_280u64;
    if !accounts[0].is_signer || accounts[0].account.lamports < rent_lamports {
        return Err(1);
    }
    accounts[0].account.lamports -= rent_lamports;
    accounts[1].account.lamports += rent_lamports;
    accounts[1].account.owner = token_prog;
    accounts[1].account.data = vec![0u8; 165];
    accounts[1].account.data[0..32].copy_from_slice(&mint);
    accounts[1].account.data[32..64].copy_from_slice(&owner);
    accounts[1].account.data[108] = 1; // Initialized
    Ok(())
}
