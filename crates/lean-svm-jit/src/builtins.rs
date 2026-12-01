//! Succinct, zero-dependency Solana native & SPL built-in programs:
//! - System Program (`11111111111111111111111111111111`)
//! - Compute Budget Program (`ComputeBudget111111111111111111111111111111`)
//! - SPL Token Program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`)
//! - SPL Token-2022 Program (`TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`)
//! - Associated Token Account Program (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`)

use crate::crypto::find_program_address;
use crate::memory::{InvokeAccount, RuntimeAccount};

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
        || *program_id == SPL_TOKEN_PROGRAM_ID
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
    } else if *program_id == SPL_TOKEN_PROGRAM_ID || *program_id == SPL_TOKEN_2022_PROGRAM_ID {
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

/// `1nc1nerator11111111111111111111111111111111`: token accounts owned by it (or by the System
/// program) may be burned or closed without the owner, as in SPL Token.
const INCINERATOR_ID: [u8; 32] = [
    0x00, 0x33, 0x90, 0x72, 0x8d, 0x34, 0x11, 0x60, 0x79, 0xbd, 0xc9, 0x11, 0xbf, 0xff, 0x00, 0xdb,
    0xd4, 0x4d, 0x2e, 0xcd, 0xcc, 0xf7, 0x9c, 0xa6, 0xe1, 0x00, 0x38, 0xe1, 0x00, 0x00, 0x00, 0x00,
];

/// `spl_token::error::TokenError` codes, returned as `InstructionError::Custom(code)`.
mod token_error {
    pub const INSUFFICIENT_FUNDS: u64 = 1;
    pub const MINT_MISMATCH: u64 = 3;
    pub const OWNER_MISMATCH: u64 = 4;
    pub const FIXED_SUPPLY: u64 = 5;
    pub const NATIVE_NOT_SUPPORTED: u64 = 10;
    pub const NON_NATIVE_HAS_BALANCE: u64 = 11;
    pub const INVALID_INSTRUCTION: u64 = 12;
    pub const INVALID_STATE: u64 = 13;
    pub const OVERFLOW: u64 = 14;
    pub const MINT_CANNOT_FREEZE: u64 = 16;
    pub const ACCOUNT_FROZEN: u64 = 17;
    pub const MINT_DECIMALS_MISMATCH: u64 = 18;
}

/// Builtin `ProgramError`s in Agave's program-return encoding (`n << 32`).
mod program_error {
    pub const INVALID_ACCOUNT_DATA: u64 = 4 << 32;
    pub const INCORRECT_PROGRAM_ID: u64 = 7 << 32;
    pub const MISSING_REQUIRED_SIGNATURE: u64 = 8 << 32;
    pub const UNINITIALIZED_ACCOUNT: u64 = 10 << 32;
    pub const NOT_ENOUGH_ACCOUNT_KEYS: u64 = 11 << 32;
}

const ACCOUNT_INITIALIZED: u8 = 1;
const ACCOUNT_FROZEN_STATE: u8 = 2;

fn need(accounts: &[InvokeAccount], n: usize) -> Result<(), u64> {
    if accounts.len() < n { Err(program_error::NOT_ENOUGH_ACCOUNT_KEYS) } else { Ok(()) }
}

fn read_amount(data: &[u8]) -> Result<u64, u64> {
    data.get(1..9).map(|b| u64::from_le_bytes(b.try_into().unwrap())).ok_or(token_error::INVALID_INSTRUCTION)
}

fn read_coption_key(d: &[u8]) -> Result<Option<[u8; 32]>, u64> {
    match u32::from_le_bytes(d[0..4].try_into().unwrap()) {
        0 => Ok(None),
        1 => Ok(Some(d[4..36].try_into().unwrap())),
        _ => Err(program_error::INVALID_ACCOUNT_DATA),
    }
}

fn write_coption_key(d: &mut [u8], v: Option<[u8; 32]>) {
    match v {
        Some(k) => {
            d[0..4].copy_from_slice(&1u32.to_le_bytes());
            d[4..36].copy_from_slice(&k);
        }
        // Like `pack_coption_key`: `None` clears the tag and leaves the stale key bytes.
        None => d[0..4].fill(0),
    }
}

/// Base length check as `Pack::unpack`: exact for SPL Token, at least the base for Token-2022
/// (extensions follow the base state and are left untouched).
fn base_len_ok(token_prog: &[u8; 32], len: usize, base: usize) -> bool {
    if *token_prog == SPL_TOKEN_2022_PROGRAM_ID { len >= base } else { len == base }
}

/// `spl_token::state::Account` (165 bytes).
struct TokenAccountState {
    mint: [u8; 32],
    owner: [u8; 32],
    amount: u64,
    delegate: Option<[u8; 32]>,
    state: u8,
    is_native: Option<u64>,
    delegated_amount: u64,
    close_authority: Option<[u8; 32]>,
}

impl TokenAccountState {
    fn unpack(token_prog: &[u8; 32], account: &RuntimeAccount) -> Result<Self, u64> {
        let d = &account.data;
        if !base_len_ok(token_prog, d.len(), 165) {
            return Err(program_error::INVALID_ACCOUNT_DATA);
        }
        let state = d[108];
        if state > ACCOUNT_FROZEN_STATE {
            return Err(program_error::INVALID_ACCOUNT_DATA);
        }
        let is_native = match u32::from_le_bytes(d[109..113].try_into().unwrap()) {
            0 => None,
            1 => Some(u64::from_le_bytes(d[113..121].try_into().unwrap())),
            _ => return Err(program_error::INVALID_ACCOUNT_DATA),
        };
        let parsed = Self {
            mint: d[0..32].try_into().unwrap(),
            owner: d[32..64].try_into().unwrap(),
            amount: u64::from_le_bytes(d[64..72].try_into().unwrap()),
            delegate: read_coption_key(&d[72..108])?,
            state,
            is_native,
            delegated_amount: u64::from_le_bytes(d[121..129].try_into().unwrap()),
            close_authority: read_coption_key(&d[129..165])?,
        };
        if parsed.state == 0 {
            return Err(program_error::UNINITIALIZED_ACCOUNT);
        }
        Ok(parsed)
    }

    fn pack(&self, d: &mut [u8]) {
        d[0..32].copy_from_slice(&self.mint);
        d[32..64].copy_from_slice(&self.owner);
        d[64..72].copy_from_slice(&self.amount.to_le_bytes());
        write_coption_key(&mut d[72..108], self.delegate);
        d[108] = self.state;
        match self.is_native {
            Some(v) => {
                d[109..113].copy_from_slice(&1u32.to_le_bytes());
                d[113..121].copy_from_slice(&v.to_le_bytes());
            }
            None => d[109..121].fill(0),
        }
        d[121..129].copy_from_slice(&self.delegated_amount.to_le_bytes());
        write_coption_key(&mut d[129..165], self.close_authority);
    }

    fn is_frozen(&self) -> bool {
        self.state == ACCOUNT_FROZEN_STATE
    }
}

/// `spl_token::state::Mint` (82 bytes).
struct MintState {
    mint_authority: Option<[u8; 32]>,
    supply: u64,
    decimals: u8,
    freeze_authority: Option<[u8; 32]>,
}

impl MintState {
    fn unpack(token_prog: &[u8; 32], account: &RuntimeAccount) -> Result<Self, u64> {
        let d = &account.data;
        if !base_len_ok(token_prog, d.len(), 82) {
            return Err(program_error::INVALID_ACCOUNT_DATA);
        }
        let initialized = match d[45] {
            0 => false,
            1 => true,
            _ => return Err(program_error::INVALID_ACCOUNT_DATA),
        };
        let parsed = Self {
            mint_authority: read_coption_key(&d[0..36])?,
            supply: u64::from_le_bytes(d[36..44].try_into().unwrap()),
            decimals: d[44],
            freeze_authority: read_coption_key(&d[46..82])?,
        };
        if !initialized {
            return Err(program_error::UNINITIALIZED_ACCOUNT);
        }
        Ok(parsed)
    }

    fn pack(&self, d: &mut [u8]) {
        write_coption_key(&mut d[0..36], self.mint_authority);
        d[36..44].copy_from_slice(&self.supply.to_le_bytes());
    }
}

/// `Processor::validate_owner` for a single (non-multisig) signer.
fn validate_owner(expected: &[u8; 32], authority: &InvokeAccount) -> Result<(), u64> {
    if authority.key != *expected {
        return Err(token_error::OWNER_MISMATCH);
    }
    if !authority.is_signer {
        return Err(program_error::MISSING_REQUIRED_SIGNATURE);
    }
    Ok(())
}

/// `Processor::check_account_owner`.
fn check_owned(token_prog: &[u8; 32], account: &InvokeAccount) -> Result<(), u64> {
    if account.account.owner != *token_prog { Err(program_error::INCORRECT_PROGRAM_ID) } else { Ok(()) }
}

fn owned_by_system_or_incinerator(owner: &[u8; 32]) -> bool {
    *owner == SYSTEM_PROGRAM_ID || *owner == INCINERATOR_ID
}

/// Authorize spending `amount` from `src` as SPL Token's transfer and burn do: a signing delegate
/// spends its allowance (cleared when it reaches zero); otherwise the owner must sign.
fn spend_authority(src: &mut TokenAccountState, authority: &InvokeAccount, amount: u64, debit_allowance: bool) -> Result<(), u64> {
    match src.delegate {
        Some(delegate) if delegate == authority.key => {
            validate_owner(&delegate, authority)?;
            if src.delegated_amount < amount {
                return Err(token_error::INSUFFICIENT_FUNDS);
            }
            if debit_allowance {
                src.delegated_amount -= amount;
                if src.delegated_amount == 0 {
                    src.delegate = None;
                }
            }
            Ok(())
        }
        _ => validate_owner(&src.owner, authority),
    }
}

/// SPL Token / Token-2022 core instructions (InitializeMint, InitializeAccount/2/3, Transfer,
/// TransferChecked, MintTo/Checked, Burn/Checked, CloseAccount, Approve/Checked, Revoke,
/// FreezeAccount, ThawAccount), following `spl_token::processor::Processor` check for check.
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
        // 3: Transfer { amount } [source, dest, authority]
        // 12: TransferChecked { amount, decimals } [source, mint, dest, authority]
        3 | 12 => {
            let checked = tag == 12;
            let amount = read_amount(data)?;
            let decimals = if checked { *data.get(9).ok_or(token_error::INVALID_INSTRUCTION)? } else { 0 };
            let (src_i, dst_i, auth_i) = if checked { (0, 2, 3) } else { (0, 1, 2) };
            need(accounts, auth_i + 1)?;
            let mut src = TokenAccountState::unpack(token_prog, &accounts[src_i].account)?;
            let mut dst = TokenAccountState::unpack(token_prog, &accounts[dst_i].account)?;
            if src.is_frozen() || dst.is_frozen() {
                return Err(token_error::ACCOUNT_FROZEN);
            }
            if src.amount < amount {
                return Err(token_error::INSUFFICIENT_FUNDS);
            }
            if src.mint != dst.mint {
                return Err(token_error::MINT_MISMATCH);
            }
            if checked {
                if accounts[1].key != src.mint {
                    return Err(token_error::MINT_MISMATCH);
                }
                if MintState::unpack(token_prog, &accounts[1].account)?.decimals != decimals {
                    return Err(token_error::MINT_DECIMALS_MISMATCH);
                }
            }
            let self_transfer = accounts[src_i].key == accounts[dst_i].key;
            spend_authority(&mut src, &accounts[auth_i], amount, !self_transfer)?;
            if self_transfer || amount == 0 {
                check_owned(token_prog, &accounts[src_i])?;
                check_owned(token_prog, &accounts[dst_i])?;
            }
            if self_transfer {
                return Ok(());
            }
            src.amount -= amount;
            // As p-token: balances of one mint never sum past its supply, so this add is not checked.
            dst.amount = dst.amount.wrapping_add(amount);
            if src.is_native.is_some() {
                let src_lamports = accounts[src_i].account.lamports.checked_sub(amount).ok_or(token_error::OVERFLOW)?;
                let dst_lamports = accounts[dst_i].account.lamports.checked_add(amount).ok_or(token_error::OVERFLOW)?;
                accounts[src_i].account.lamports = src_lamports;
                accounts[dst_i].account.lamports = dst_lamports;
            }
            src.pack(&mut accounts[src_i].account.data);
            dst.pack(&mut accounts[dst_i].account.data);
            Ok(())
        }
        // 7: MintTo { amount } / 14: MintToChecked { amount, decimals } [mint, dest, authority]
        7 | 14 => {
            let amount = read_amount(data)?;
            need(accounts, 3)?;
            let mut dst = TokenAccountState::unpack(token_prog, &accounts[1].account)?;
            if dst.is_frozen() {
                return Err(token_error::ACCOUNT_FROZEN);
            }
            if dst.is_native.is_some() {
                return Err(token_error::NATIVE_NOT_SUPPORTED);
            }
            if accounts[0].key != dst.mint {
                return Err(token_error::MINT_MISMATCH);
            }
            let mut mint = MintState::unpack(token_prog, &accounts[0].account)?;
            if tag == 14 && mint.decimals != *data.get(9).ok_or(token_error::INVALID_INSTRUCTION)? {
                return Err(token_error::MINT_DECIMALS_MISMATCH);
            }
            match mint.mint_authority {
                Some(authority) => validate_owner(&authority, &accounts[2])?,
                None => return Err(token_error::FIXED_SUPPLY),
            }
            if amount == 0 {
                check_owned(token_prog, &accounts[0])?;
                check_owned(token_prog, &accounts[1])?;
            }
            // As p-token: the supply is checked; an account balance never exceeds it, so its add is not.
            mint.supply = mint.supply.checked_add(amount).ok_or(token_error::OVERFLOW)?;
            dst.amount = dst.amount.wrapping_add(amount);
            dst.pack(&mut accounts[1].account.data);
            mint.pack(&mut accounts[0].account.data);
            Ok(())
        }
        // 8: Burn { amount } / 15: BurnChecked { amount, decimals } [account, mint, authority]
        8 | 15 => {
            let amount = read_amount(data)?;
            need(accounts, 3)?;
            let mut src = TokenAccountState::unpack(token_prog, &accounts[0].account)?;
            let mut mint = MintState::unpack(token_prog, &accounts[1].account)?;
            if src.is_frozen() {
                return Err(token_error::ACCOUNT_FROZEN);
            }
            if src.is_native.is_some() {
                return Err(token_error::NATIVE_NOT_SUPPORTED);
            }
            if src.amount < amount {
                return Err(token_error::INSUFFICIENT_FUNDS);
            }
            if accounts[1].key != src.mint {
                return Err(token_error::MINT_MISMATCH);
            }
            if tag == 15 && mint.decimals != *data.get(9).ok_or(token_error::INVALID_INSTRUCTION)? {
                return Err(token_error::MINT_DECIMALS_MISMATCH);
            }
            if !owned_by_system_or_incinerator(&src.owner) {
                spend_authority(&mut src, &accounts[2], amount, true)?;
            }
            if amount == 0 {
                check_owned(token_prog, &accounts[0])?;
                check_owned(token_prog, &accounts[1])?;
            }
            src.amount -= amount;
            // As p-token: an account balance never exceeds the supply, so this is not checked.
            mint.supply = mint.supply.wrapping_sub(amount);
            src.pack(&mut accounts[0].account.data);
            mint.pack(&mut accounts[1].account.data);
            Ok(())
        }
        // 9: CloseAccount [account, dest, authority]
        9 => {
            need(accounts, 3)?;
            if accounts[0].key == accounts[1].key {
                return Err(program_error::INVALID_ACCOUNT_DATA);
            }
            let src = TokenAccountState::unpack(token_prog, &accounts[0].account)?;
            if src.is_native.is_none() && src.amount != 0 {
                return Err(token_error::NON_NATIVE_HAS_BALANCE);
            }
            let authority = src.close_authority.unwrap_or(src.owner);
            if !owned_by_system_or_incinerator(&src.owner) {
                validate_owner(&authority, &accounts[2])?;
            } else if accounts[1].key != INCINERATOR_ID {
                return Err(program_error::INVALID_ACCOUNT_DATA);
            }
            let lamports = accounts[0].account.lamports;
            accounts[1].account.lamports = accounts[1].account.lamports.checked_add(lamports).ok_or(token_error::OVERFLOW)?;
            accounts[0].account.lamports = 0;
            accounts[0].account.data.clear();
            accounts[0].account.owner = SYSTEM_PROGRAM_ID;
            Ok(())
        }
        // 4: Approve { amount } [source, delegate, owner]
        // 13: ApproveChecked { amount, decimals } [source, mint, delegate, owner]
        4 | 13 => {
            let checked = tag == 13;
            let amount = read_amount(data)?;
            let (delegate_i, owner_i) = if checked { (2, 3) } else { (1, 2) };
            need(accounts, owner_i + 1)?;
            let mut src = TokenAccountState::unpack(token_prog, &accounts[0].account)?;
            if src.is_frozen() {
                return Err(token_error::ACCOUNT_FROZEN);
            }
            if checked {
                if accounts[1].key != src.mint {
                    return Err(token_error::MINT_MISMATCH);
                }
                if MintState::unpack(token_prog, &accounts[1].account)?.decimals != *data.get(9).ok_or(token_error::INVALID_INSTRUCTION)? {
                    return Err(token_error::MINT_DECIMALS_MISMATCH);
                }
            }
            validate_owner(&src.owner, &accounts[owner_i])?;
            src.delegate = Some(accounts[delegate_i].key);
            src.delegated_amount = amount;
            src.pack(&mut accounts[0].account.data);
            Ok(())
        }
        // 5: Revoke [source, owner]
        5 => {
            need(accounts, 2)?;
            let mut src = TokenAccountState::unpack(token_prog, &accounts[0].account)?;
            if src.is_frozen() {
                return Err(token_error::ACCOUNT_FROZEN);
            }
            // The owner or the current delegate may revoke.
            let authority = match src.delegate {
                Some(delegate) if delegate == accounts[1].key => delegate,
                _ => src.owner,
            };
            validate_owner(&authority, &accounts[1])?;
            src.delegate = None;
            src.delegated_amount = 0;
            src.pack(&mut accounts[0].account.data);
            Ok(())
        }
        // 10: FreezeAccount / 11: ThawAccount [account, mint, freeze authority]
        10 | 11 => {
            let freeze = tag == 10;
            need(accounts, 3)?;
            let mut src = TokenAccountState::unpack(token_prog, &accounts[0].account)?;
            if freeze == src.is_frozen() {
                return Err(token_error::INVALID_STATE);
            }
            if src.is_native.is_some() {
                return Err(token_error::NATIVE_NOT_SUPPORTED);
            }
            if accounts[1].key != src.mint {
                return Err(token_error::MINT_MISMATCH);
            }
            match MintState::unpack(token_prog, &accounts[1].account)?.freeze_authority {
                Some(authority) => validate_owner(&authority, &accounts[2])?,
                None => return Err(token_error::MINT_CANNOT_FREEZE),
            }
            src.state = if freeze { ACCOUNT_FROZEN_STATE } else { ACCOUNT_INITIALIZED };
            src.pack(&mut accounts[0].account.data);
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
