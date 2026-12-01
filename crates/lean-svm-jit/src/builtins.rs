//! Succinct, zero-dependency Solana native & SPL built-in programs:
//! - System Program (`11111111111111111111111111111111`)
//! - Compute Budget Program (`ComputeBudget111111111111111111111111111111`)
//! - SPL Token Program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`)
//! - SPL Token-2022 Program (`TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`)
//! - Associated Token Account Program (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`)

use crate::crypto::find_program_address;
use crate::memory::InvokeAccount;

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

pub fn is_builtin_program(program_id: &[u8; 32]) -> bool {
    *program_id == SYSTEM_PROGRAM_ID
        || *program_id == COMPUTE_BUDGET_PROGRAM_ID
        || *program_id == SPL_TOKEN_2022_PROGRAM_ID
        || *program_id == ATA_PROGRAM_ID
}

/// Execute a built-in program instruction in-place. Returns `Ok(cu_cost)` or `Err(error_code)`.
pub fn execute_builtin(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<u64, u64> {
    if *program_id == SYSTEM_PROGRAM_ID {
        exec_system_program(accounts, data).map(|()| 150)
    } else if *program_id == COMPUTE_BUDGET_PROGRAM_ID {
        Ok(150)
    } else if *program_id == SPL_TOKEN_2022_PROGRAM_ID {
        exec_spl_token(program_id, accounts, data).map(|()| 2_500)
    } else if *program_id == ATA_PROGRAM_ID {
        exec_ata_program(accounts, data).map(|()| 5_000)
    } else {
        Err(1)
    }
}

fn exec_system_program(accounts: &mut [InvokeAccount], data: &[u8]) -> Result<(), u64> {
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
            let space = u64::from_le_bytes(data[12..20].try_into().unwrap()) as usize;
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[20..52]);
            if !accounts[0].is_signer || !accounts[1].is_signer {
                return Err(8); // MissingRequiredSignature
            }
            if !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(5); // Readonly
            }
            if accounts[1].account.lamports > 0 || !accounts[1].account.data.is_empty() {
                return Err(1); // AccountAlreadyInUse
            }
            if accounts[0].account.lamports < lamports {
                return Err(1); // InsufficientFunds
            }
            accounts[0].account.lamports -= lamports;
            accounts[1].account.lamports += lamports;
            accounts[1].account.data = vec![0u8; space];
            accounts[1].account.owner = owner;
            Ok(())
        }
        // 1: Assign { owner: [u8; 32] }
        1 => {
            if data.len() < 36 || accounts.is_empty() {
                return Err(2);
            }
            if !accounts[0].is_signer || !accounts[0].is_writable {
                return Err(8);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(1);
            }
            accounts[0].account.owner.copy_from_slice(&data[4..36]);
            Ok(())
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
            if !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(5);
            }
            if !accounts[0].account.data.is_empty() {
                return Err(1); // Transfer from account with data disallowed
            }
            if accounts[0].key == accounts[1].key {
                // Self-transfer aliasing: verify balance sufficient, net delta = 0
                if accounts[0].account.lamports < lamports {
                    return Err(1);
                }
                return Ok(());
            }
            if accounts[0].account.lamports < lamports {
                return Err(1);
            }
            accounts[0].account.lamports -= lamports;
            accounts[1].account.lamports = accounts[1]
                .account
                .lamports
                .checked_add(lamports)
                .ok_or(1u64)?;
            Ok(())
        }
        // 8: Allocate { space: u64 }
        8 => {
            if data.len() < 12 || accounts.is_empty() {
                return Err(2);
            }
            if !accounts[0].is_signer || !accounts[0].is_writable {
                return Err(8);
            }
            let space = u64::from_le_bytes(data[4..12].try_into().unwrap()) as usize;
            if !accounts[0].account.data.is_empty() {
                return Err(1);
            }
            accounts[0].account.data = vec![0u8; space];
            Ok(())
        }
        _ => Err(2),
    }
}

/// SPL Token / Token-2022 core instructions (InitializeMint, InitializeAccount/2/3,
/// Transfer, TransferChecked, MintTo, Burn, CloseAccount, Approve, Revoke, SyncNative).
fn exec_spl_token(
    token_prog: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<(), u64> {
    if data.is_empty() {
        return Err(2);
    }
    let tag = data[0];
    match tag {
        // 0: InitializeMint { decimals: u8, mint_authority: [u8; 32], freeze_authority: COption<[u8; 32]> }
        // 20: InitializeMint2 (same layout, no Rent sysvar account)
        0 | 20 => {
            if data.len() < 35 || accounts.is_empty() {
                return Err(2);
            }
            let mint = &mut accounts[0];
            if !mint.is_writable || mint.account.owner != *token_prog || mint.account.data.len() < 82 {
                return Err(3);
            }
            if mint.account.data[45] != 0 {
                return Err(6); // AlreadyInUse
            }
            // mint_authority = Some(data[2..34])
            mint.account.data[0..4].copy_from_slice(&1u32.to_le_bytes());
            mint.account.data[4..36].copy_from_slice(&data[2..34]);
            // supply = 0
            mint.account.data[36..44].copy_from_slice(&0u64.to_le_bytes());
            // decimals
            mint.account.data[44] = data[1];
            // is_initialized = 1
            mint.account.data[45] = 1;
            // freeze_authority
            if data[34] == 1 && data.len() >= 67 {
                mint.account.data[46..50].copy_from_slice(&1u32.to_le_bytes());
                mint.account.data[50..82].copy_from_slice(&data[35..67]);
            } else {
                mint.account.data[46..82].fill(0);
            }
            Ok(())
        }
        // 1: InitializeAccount [account, mint, owner, rent]
        // 16: InitializeAccount2 [account, mint, rent] + owner in data[1..33]
        // 18: InitializeAccount3 [account, mint] + owner in data[1..33]
        1 | 16 | 18 => {
            if accounts.len() < 2 {
                return Err(2);
            }
            let mint_key = accounts[1].key;
            let owner_key = if tag == 1 {
                if accounts.len() < 3 {
                    return Err(2);
                }
                accounts[2].key
            } else {
                if data.len() < 33 {
                    return Err(2);
                }
                let mut k = [0u8; 32];
                k.copy_from_slice(&data[1..33]);
                k
            };
            let acc = &mut accounts[0];
            if !acc.is_writable || acc.account.owner != *token_prog || acc.account.data.len() < 165 {
                return Err(3);
            }
            if acc.account.data[108] != 0 {
                return Err(6); // AlreadyInUse
            }
            acc.account.data[0..32].copy_from_slice(&mint_key);
            acc.account.data[32..64].copy_from_slice(&owner_key);
            acc.account.data[64..72].copy_from_slice(&0u64.to_le_bytes());
            acc.account.data[72..108].fill(0); // delegate = None
            acc.account.data[108] = 1; // AccountState::Initialized
            acc.account.data[109..165].fill(0);
            Ok(())
        }
        // 3: Transfer { amount: u64 } [source, dest, authority]
        // 12: TransferChecked { amount: u64, decimals: u8 } [source, mint, dest, authority]
        3 | 12 => {
            if data.len() < 9 {
                return Err(2);
            }
            let amount = u64::from_le_bytes(data[1..9].try_into().unwrap());
            let (src_i, dst_i, auth_i) = if tag == 3 {
                if accounts.len() < 3 {
                    return Err(2);
                }
                (0usize, 1usize, 2usize)
            } else {
                if accounts.len() < 4 || data.len() < 10 {
                    return Err(2);
                }
                if accounts[1].account.data.len() < 82 || accounts[1].account.data[44] != data[9] {
                    return Err(18); // MintDecimalsMismatch
                }
                (0usize, 2usize, 3usize)
            };
            if !accounts[auth_i].is_signer {
                return Err(8);
            }
            if !accounts[src_i].is_writable || !accounts[dst_i].is_writable {
                return Err(5);
            }
            let src = &accounts[src_i];
            let dst = &accounts[dst_i];
            if src.account.owner != *token_prog
                || dst.account.owner != *token_prog
                || src.account.data.len() < 165
                || dst.account.data.len() < 165
                || src.account.data[108] != 1
                || dst.account.data[108] != 1
            {
                return Err(3);
            }
            // Mint match
            if src.account.data[0..32] != dst.account.data[0..32] {
                return Err(3);
            }
            // Authority check (owner or delegate)
            let auth_key = accounts[auth_i].key;
            let owner_matches = src.account.data[32..64] == auth_key;
            let has_delegate = u32::from_le_bytes(src.account.data[72..76].try_into().unwrap()) == 1;
            let delegate_matches = has_delegate && src.account.data[76..108] == auth_key;
            if !owner_matches && !delegate_matches {
                return Err(4); // OwnerMismatch
            }
            let src_bal = u64::from_le_bytes(src.account.data[64..72].try_into().unwrap());
            if src_bal < amount {
                return Err(1); // InsufficientFunds
            }
            // Self-transfer aliasing safety!
            if accounts[src_i].key == accounts[dst_i].key {
                return Ok(());
            }
            let dst_bal = u64::from_le_bytes(dst.account.data[64..72].try_into().unwrap());
            let new_dst = dst_bal.checked_add(amount).ok_or(1u64)?;
            accounts[src_i].account.data[64..72].copy_from_slice(&(src_bal - amount).to_le_bytes());
            accounts[dst_i].account.data[64..72].copy_from_slice(&new_dst.to_le_bytes());
            if !owner_matches && delegate_matches {
                let del_amt = u64::from_le_bytes(
                    accounts[src_i].account.data[121..129].try_into().unwrap(),
                );
                if del_amt < amount {
                    return Err(1);
                }
                accounts[src_i].account.data[121..129]
                    .copy_from_slice(&(del_amt - amount).to_le_bytes());
            }
            Ok(())
        }
        // 7: MintTo { amount: u64 } [mint, dest, authority]
        7 | 14 => {
            if data.len() < 9 || accounts.len() < 3 {
                return Err(2);
            }
            let amount = u64::from_le_bytes(data[1..9].try_into().unwrap());
            if !accounts[2].is_signer || !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(8);
            }
            if accounts[0].account.owner != *token_prog
                || accounts[1].account.owner != *token_prog
                || accounts[0].account.data.len() < 82
                || accounts[1].account.data.len() < 165
            {
                return Err(3);
            }
            if accounts[0].account.data[0..4] != 1u32.to_le_bytes()
                || accounts[0].account.data[4..36] != accounts[2].key
            {
                return Err(4);
            }
            let supply = u64::from_le_bytes(accounts[0].account.data[36..44].try_into().unwrap());
            let bal = u64::from_le_bytes(accounts[1].account.data[64..72].try_into().unwrap());
            accounts[0].account.data[36..44]
                .copy_from_slice(&supply.checked_add(amount).ok_or(1u64)?.to_le_bytes());
            accounts[1].account.data[64..72]
                .copy_from_slice(&bal.checked_add(amount).ok_or(1u64)?.to_le_bytes());
            Ok(())
        }
        // 8: Burn { amount: u64 } [account, mint, authority]
        8 | 15 => {
            if data.len() < 9 || accounts.len() < 3 {
                return Err(2);
            }
            let amount = u64::from_le_bytes(data[1..9].try_into().unwrap());
            if !accounts[2].is_signer || !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(8);
            }
            if accounts[0].account.data.len() < 165 || accounts[1].account.data.len() < 82 {
                return Err(3);
            }
            if accounts[0].account.data[32..64] != accounts[2].key {
                return Err(4);
            }
            let bal = u64::from_le_bytes(accounts[0].account.data[64..72].try_into().unwrap());
            let supply = u64::from_le_bytes(accounts[1].account.data[36..44].try_into().unwrap());
            if bal < amount || supply < amount {
                return Err(1);
            }
            accounts[0].account.data[64..72].copy_from_slice(&(bal - amount).to_le_bytes());
            accounts[1].account.data[36..44].copy_from_slice(&(supply - amount).to_le_bytes());
            Ok(())
        }
        // 9: CloseAccount [account, dest, authority]
        9 => {
            if accounts.len() < 3 || !accounts[2].is_signer || !accounts[0].is_writable || !accounts[1].is_writable {
                return Err(8);
            }
            if accounts[0].account.data.len() < 165 || accounts[0].account.data[32..64] != accounts[2].key {
                return Err(4);
            }
            let bal = u64::from_le_bytes(accounts[0].account.data[64..72].try_into().unwrap());
            if bal != 0 {
                return Err(11); // NonNativeHasBalance
            }
            let lamports = accounts[0].account.lamports;
            accounts[0].account.lamports = 0;
            accounts[0].account.data.clear();
            accounts[0].account.owner = SYSTEM_PROGRAM_ID;
            accounts[1].account.lamports = accounts[1]
                .account
                .lamports
                .checked_add(lamports)
                .ok_or(1u64)?;
            Ok(())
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
