//! Differential fuzzing of the built-in Token-2022 program against the real one (spl_token_2022 in litesvm).
//!
//! Each case builds random mints and token accounts in the SPL layout (wrong mints, frozen or
//! uninitialized accounts, delegates, wrapped SOL, close authorities) and sends one random token
//! instruction to real `litesvm` (which runs the real SPL Token program) and to lean-svm-jit in
//! eager and lazy mode. Outcomes and every byte of every touched account are compared.
//!
//! Run: `cargo test --release --test spl_token_differential -- --nocapture`
//! (`SPL_FUZZ_CASES` sets the number of cases; default 3000).

use std::collections::BTreeMap;

use lean_svm_jit::builtins::SPL_TOKEN_2022_PROGRAM_ID;
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const TOKEN_RENT: u64 = 2_039_280;
const MINT_RENT: u64 = 1_461_600;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    fn chance(&mut self, percent: u64) -> bool { self.below(100) < percent }
}

fn coption_key(out: &mut Vec<u8>, key: Option<[u8; 32]>) {
    match key {
        Some(k) => { out.extend_from_slice(&1u32.to_le_bytes()); out.extend_from_slice(&k); }
        None => out.extend_from_slice(&[0u8; 36]),
    }
}

#[derive(Clone, Debug)]
struct TokenAccount { mint: usize, owner: usize, amount: u64, delegate: Option<usize>, delegated: u64, state: u8, native: bool, close_authority: Option<usize> }

#[derive(Clone, Debug)]
struct Mint { authority: Option<usize>, supply: u64, decimals: u8, initialized: bool, freeze_authority: Option<usize> }

struct World { people: Vec<Keypair>, mint_keys: Vec<Address>, account_keys: Vec<Address>, mints: Vec<Mint>, accounts: Vec<TokenAccount> }

impl World {
    fn person(&self, i: usize) -> [u8; 32] { self.people[i].pubkey().to_bytes() }

    fn mint_account(&self, m: &Mint) -> Account {
        let mut d = Vec::with_capacity(82);
        coption_key(&mut d, m.authority.map(|i| self.person(i)));
        d.extend_from_slice(&m.supply.to_le_bytes());
        d.push(m.decimals);
        d.push(m.initialized as u8);
        coption_key(&mut d, m.freeze_authority.map(|i| self.person(i)));
        Account { lamports: MINT_RENT, data: d, owner: Address::new_from_array(SPL_TOKEN_2022_PROGRAM_ID), executable: false, rent_epoch: 0 }
    }

    fn token_account(&self, a: &TokenAccount) -> Account {
        let mut d = Vec::with_capacity(165);
        d.extend_from_slice(self.mint_keys[a.mint].as_ref());
        d.extend_from_slice(&self.person(a.owner));
        d.extend_from_slice(&a.amount.to_le_bytes());
        coption_key(&mut d, a.delegate.map(|i| self.person(i)));
        d.push(a.state);
        if a.native { d.extend_from_slice(&1u32.to_le_bytes()); d.extend_from_slice(&TOKEN_RENT.to_le_bytes()); } else { d.extend_from_slice(&[0u8; 12]); }
        d.extend_from_slice(&a.delegated.to_le_bytes());
        coption_key(&mut d, a.close_authority.map(|i| self.person(i)));
        let lamports = if a.native { TOKEN_RENT.saturating_add(a.amount) } else { TOKEN_RENT };
        Account { lamports, data: d, owner: Address::new_from_array(SPL_TOKEN_2022_PROGRAM_ID), executable: false, rent_epoch: 0 }
    }
}

fn amount(r: &mut Rng, around: &[u64]) -> u64 {
    match r.below(6) {
        0 => 0,
        1 => 1,
        2 | 3 => { let v = around[r.below(around.len() as u64) as usize]; [v, v.saturating_add(1), v.saturating_sub(1)][r.below(3) as usize] }
        4 => r.below(1_000_000),
        _ => if r.chance(50) { u64::MAX } else { r.next() },
    }
}

fn random_world(r: &mut Rng) -> World {
    let people: Vec<Keypair> = (0..3).map(|_| Keypair::new()).collect();
    let mint_keys = vec![Address::new_unique(), Address::new_unique()];
    let account_keys = vec![Address::new_unique(), Address::new_unique(), Address::new_unique()];
    let mints = (0..2).map(|_| Mint {
        authority: if r.chance(85) { Some(r.below(2) as usize) } else { None },
        supply: [1_000_000, 0, u64::MAX - 5, r.below(10_000_000)][r.below(4) as usize],
        decimals: [0u8, 6, 9][r.below(3) as usize],
        initialized: r.chance(95),
        freeze_authority: if r.chance(40) { Some(r.below(2) as usize) } else { None },
    }).collect();
    let accounts = (0..3).map(|_| {
        let delegate = if r.chance(35) { Some(r.below(3) as usize) } else { None };
        TokenAccount {
            mint: if r.chance(80) { 0 } else { 1 },
            owner: r.below(2) as usize,
            amount: [1_000, 0, 1, 500_000, u64::MAX - 1][r.below(5) as usize],
            delegate,
            delegated: if delegate.is_some() { [0, 1, 400, 1_000, 5_000][r.below(5) as usize] } else { 0 },
            state: if r.chance(85) { 1 } else if r.chance(50) { 2 } else { 0 },
            native: r.chance(12),
            close_authority: if r.chance(20) { Some(r.below(3) as usize) } else { None },
        }
    }).collect();
    World { people, mint_keys, account_keys, mints, accounts }
}

/// One random token instruction. Returns (name, instruction, index of the signing person).
fn random_instruction(r: &mut Rng, w: &World) -> (&'static str, Instruction, Option<usize>) {
    let tok = Address::new_from_array(SPL_TOKEN_2022_PROGRAM_ID);
    let acc = |i: usize, writable: bool| if writable { AccountMeta::new(w.account_keys[i], false) } else { AccountMeta::new_readonly(w.account_keys[i], false) };
    let mint = |i: usize, writable: bool| if writable { AccountMeta::new(w.mint_keys[i], false) } else { AccountMeta::new_readonly(w.mint_keys[i], false) };
    let signer = r.below(3) as usize;
    let auth = AccountMeta::new_readonly(w.people[signer].pubkey(), true);
    let src = r.below(3) as usize;
    let dst = if r.chance(8) { src } else if r.chance(10) { 0 } else { 1 + r.below(2) as usize };
    let m = if r.chance(85) { w.accounts[src].mint } else { 1 - w.accounts[src].mint };
    let balances: Vec<u64> = w.accounts.iter().flat_map(|a| [a.amount, a.delegated]).chain(w.mints.iter().map(|m| m.supply)).collect();
    let amt = amount(r, &balances);
    let dec = if r.chance(85) { w.mints[m].decimals } else { 7 };
    let with = |tag: u8, extra: &[u8]| { let mut d = vec![tag]; d.extend_from_slice(extra); d };
    let amt_bytes = amt.to_le_bytes();
    let amt_dec: Vec<u8> = amt_bytes.iter().copied().chain([dec]).collect();
    let (name, accounts, data): (&'static str, Vec<AccountMeta>, Vec<u8>) = match r.below(13) {
        0 => ("Transfer", vec![acc(src, true), acc(dst, true), auth], with(3, &amt_bytes)),
        1 | 2 => ("TransferChecked", vec![acc(src, true), mint(m, false), acc(dst, true), auth], with(12, &amt_dec)),
        3 => ("MintTo", vec![mint(m, true), acc(dst, true), auth], with(7, &amt_bytes)),
        4 => ("MintToChecked", vec![mint(m, true), acc(dst, true), auth], with(14, &amt_dec)),
        5 => ("Burn", vec![acc(src, true), mint(m, true), auth], with(8, &amt_bytes)),
        6 => ("BurnChecked", vec![acc(src, true), mint(m, true), auth], with(15, &amt_dec)),
        7 => ("CloseAccount", vec![acc(src, true), AccountMeta::new(w.people[2].pubkey(), false), auth], vec![9]),
        8 => ("Approve", vec![acc(src, true), AccountMeta::new_readonly(w.people[(signer + 1) % 3].pubkey(), false), auth], with(4, &amt_bytes)),
        9 => ("Revoke", vec![acc(src, true), auth], vec![5]),
        10 => ("FreezeAccount", vec![acc(src, true), mint(m, false), auth], vec![10]),
        11 => ("ThawAccount", vec![acc(src, true), mint(m, false), auth], vec![11]),
        _ => ("ApproveChecked", vec![acc(src, true), mint(m, false), AccountMeta::new_readonly(w.people[(signer + 1) % 3].pubkey(), false), auth], with(13, &amt_dec)),
    };
    (name, Instruction { program_id: tok, accounts, data }, Some(signer))
}

type Snapshot = (String, Vec<(String, Option<(u64, String, String)>)>);

macro_rules! execute {
    ($svm:expr, $w:expr, $ix:expr, $signer:expr) => {{
        let svm = &mut $svm;
        let payer = Keypair::new();
        svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        for (k, m) in $w.mint_keys.iter().zip(&$w.mints) { svm.set_account(*k, $w.mint_account(m)).unwrap(); }
        for (k, a) in $w.account_keys.iter().zip(&$w.accounts) { svm.set_account(*k, $w.token_account(a)).unwrap(); }
        let msg = Message::new_with_blockhash(&[$ix.clone()], Some(&payer.pubkey()), &svm.latest_blockhash());
        let mut signers: Vec<&Keypair> = vec![&payer];
        if let Some(s) = $signer { signers.push(&$w.people[s]); }
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &signers).unwrap();
        let outcome = match svm.send_transaction(tx) {
            Ok(_) => "ok".to_string(),
            Err(e) => {
                let s = format!("{:?}", e.err);
                normalize_error(s.strip_prefix("InstructionError(0, ").and_then(|x| x.strip_suffix(')')).unwrap_or(&s))
            }
        };
        let keys: Vec<(String, Address)> = $w.mint_keys.iter().enumerate().map(|(i, k)| (format!("mint{i}"), *k))
            .chain($w.account_keys.iter().enumerate().map(|(i, k)| (format!("acct{i}"), *k)))
            .chain($w.people.iter().enumerate().map(|(i, p)| (format!("person{i}"), p.pubkey()))).collect();
        let state = keys.into_iter().map(|(n, k)| (n, svm.get_account(&k).filter(|a| a.lamports > 0).map(|a| (a.lamports, hex(&a.data), a.owner.to_string())))).collect();
        (outcome, state) as Snapshot
    }};
}

/// Builtin `ProgramError`s come back from the JIT as `Custom(n << 32)` (Agave's program-return
/// encoding), or as `Builtin(Name)` once the runtime decodes them; name them the way LiteSVM does.
fn normalize_error(e: &str) -> String {
    if let Some(name) = e.strip_prefix("Builtin(").and_then(|x| x.strip_suffix(')')) {
        return name.to_string();
    }
    const BUILTIN: [&str; 27] = ["", "Custom(0)", "InvalidArgument", "InvalidInstructionData", "InvalidAccountData",
        "AccountDataTooSmall", "InsufficientFunds", "IncorrectProgramId", "MissingRequiredSignature", "AccountAlreadyInitialized",
        "UninitializedAccount", "NotEnoughAccountKeys", "AccountBorrowFailed", "MaxSeedLengthExceeded", "InvalidSeeds", "BorshIoError",
        "AccountNotRentExempt", "UnsupportedSysvar", "IllegalOwner", "MaxAccountsDataAllocationsExceeded", "InvalidRealloc",
        "MaxInstructionTraceLengthExceeded", "BuiltinProgramsMustConsumeComputeUnits", "InvalidAccountOwner", "ArithmeticOverflow",
        "Immutable", "IncorrectAuthority"];
    if let Some(n) = e.strip_prefix("Custom(").and_then(|x| x.strip_suffix(')')).and_then(|x| x.parse::<u64>().ok()) {
        let hi = (n >> 32) as usize;
        if hi != 0 && n & 0xffff_ffff == 0 && hi < BUILTIN.len() {
            return BUILTIN[hi].to_string();
        }
    }
    e.to_string()
}

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

fn first_difference(a: &Snapshot, b: &Snapshot) -> String {
    for ((n, x), (_, y)) in a.1.iter().zip(&b.1) {
        if x != y {
            return match (x, y) {
                (Some((la, da, oa)), Some((lb, db, ob))) => {
                    let byte = da.as_bytes().chunks(2).zip(db.as_bytes().chunks(2)).position(|(p, q)| p != q);
                    format!("{n}: lamports {la} vs {lb}, owner {} , first differing data byte {byte:?}", if oa == ob { "same".into() } else { format!("{oa} vs {ob}") })
                }
                _ => format!("{n}: {} vs {}", if x.is_some() { "exists" } else { "absent" }, if y.is_some() { "exists" } else { "absent" }),
            };
        }
    }
    String::new()
}

#[test]
fn spl_token_builtin_matches_litesvm() {
    let cases: u64 = std::env::var("SPL_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    let mut r = Rng(0x5eed_1234_abcd_0001);
    // (instruction, kind, litesvm outcome, jit outcome) -> (count, example)
    let mut groups: BTreeMap<(String, String, String, String), (u64, String)> = BTreeMap::new();
    let mut agree = 0u64;
    for case in 0..cases {
        let w = random_world(&mut r);
        let (name, ix, signer) = random_instruction(&mut r, &w);
        let reference = execute!(RefLiteSVM::new(), w, ix, signer);
        let eager = execute!(JitLiteSVM::new().with_jit_mode(JitMode::Eager), w, ix, signer);
        let lazy = execute!(JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly), w, ix, signer);
        assert_eq!(eager, lazy, "case {case}: eager and lazy JIT modes diverge");
        if eager == reference { agree += 1; continue; }
        let kind = match (reference.0 == "ok", eager.0 == "ok") {
            (false, true) => "JIT accepts, Agave rejects",
            (true, false) => "JIT rejects, Agave accepts",
            (true, true) => "both succeed, state differs",
            (false, false) => if reference.1 != eager.1 { "both fail, state differs" } else { "both fail, different error" },
        };
        let detail = if reference.0 == "ok" && eager.0 == "ok" { first_difference(&reference, &eager) } else { String::new() };
        let example = format!("case {case}: mints {:?}\n      accounts {:?}\n      ix data {} accounts {:?}\n      {detail}",
            w.mints, w.accounts, hex(&ix.data), ix.accounts.iter().map(|a| (a.is_signer, a.is_writable)).collect::<Vec<_>>());
        let e = groups.entry((name.into(), kind.into(), reference.0.clone(), eager.0.clone())).or_insert((0, example));
        e.0 += 1;
    }
    println!("\n{cases} cases, {agree} identical in LiteSVM and both JIT modes\n");
    for ((name, kind, refo, jito), (count, example)) in &groups {
        if kind == "both fail, different error" && std::env::var("SPL_FUZZ_CODES").is_err() { continue; }
        println!("{count:>5}  {name}: {kind}  (LiteSVM {refo} / JIT {jito})\n      {example}\n");
    }
    let codes: u64 = groups.iter().filter(|(k, _)| k.1 == "both fail, different error").map(|(_, v)| v.0).sum();
    println!("{codes} cases where both reject with different error codes (set SPL_FUZZ_CODES=1 to list)");
    assert_eq!(agree, cases, "the built-in SPL Token program diverged from LiteSVM in {} of {cases} cases", cases - agree);
}

// ---- Minimal reproducers ---------------------------------------------------------------------
// Each builds one exact state and one instruction and requires both JIT modes to end with the same
// outcome and account state as LiteSVM. All six diverged in the SPL Token built-in before cdb7514; 1-5 still diverge for Token-2022.

fn fixed_world(mints: [Mint; 2], accounts: [TokenAccount; 3]) -> World {
    World { people: (0..3).map(|_| Keypair::new()).collect(), mint_keys: vec![Address::new_unique(), Address::new_unique()],
        account_keys: vec![Address::new_unique(), Address::new_unique(), Address::new_unique()], mints: mints.to_vec(), accounts: accounts.to_vec() }
}
fn mint(authority: usize) -> Mint { Mint { authority: Some(authority), supply: 1_000_000, decimals: 6, initialized: true, freeze_authority: None } }
fn holder(mint: usize, owner: usize, amount: u64) -> TokenAccount { TokenAccount { mint, owner, amount, delegate: None, delegated: 0, state: 1, native: false, close_authority: None } }

fn compare(label: &str, w: &World, ix: Instruction, signer: usize, focus: &str) {
    let reference = execute!(RefLiteSVM::new(), w, ix, Some(signer));
    let jit = execute!(JitLiteSVM::new().with_jit_mode(JitMode::Eager), w, ix, Some(signer));
    let lazy = execute!(JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly), w, ix, Some(signer));
    // Decoded token-account fields: lamports, amount, delegate tag, delegated amount.
    let pick = |s: &Snapshot| s.1.iter().find(|(n, _)| n == focus).and_then(|(_, a)| a.clone()).map(|(l, d, _)| {
        let b: Vec<u8> = (0..d.len() / 2).map(|i| u8::from_str_radix(&d[2 * i..2 * i + 2], 16).unwrap()).collect();
        if b.len() < 165 {
            return format!("lamports {l}");
        }
        let u = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        format!("lamports {l}, amount {}, delegate tag {}, delegated {}", u(64), b[72], u(121))
    });
    println!("{label}\n  LiteSVM: {}  {focus}={:?}\n  JIT:     {}  {focus}={:?}  (lazy identical: {})\n", reference.0, pick(&reference), jit.0, pick(&jit), jit == lazy);
    assert_eq!(jit, reference, "{label}: eager JIT differs from LiteSVM");
    assert_eq!(lazy, reference, "{label}: lazy JIT differs from LiteSVM");
}

#[test]
fn spl_token_minimal_reproducers() {
    let tok = Address::new_from_array(SPL_TOKEN_2022_PROGRAM_ID);
    let ix = |accounts: Vec<AccountMeta>, data: Vec<u8>| Instruction { program_id: tok, accounts, data };
    let amt = |tag: u8, a: u64| { let mut d = vec![tag]; d.extend_from_slice(&a.to_le_bytes()); d };

    // 1. MintTo mint A into an account that holds mint B.
    let w = fixed_world([mint(0), mint(0)], [holder(1, 1, 0), holder(0, 1, 0), holder(0, 1, 0)]);
    compare("1. MintTo of mint A into a mint-B account (signed by A's mint authority)", &w,
        ix(vec![AccountMeta::new(w.mint_keys[0], false), AccountMeta::new(w.account_keys[0], false), AccountMeta::new_readonly(w.people[0].pubkey(), true)], amt(7, 500)), 0, "acct0");

    // 2. TransferChecked naming mint B for accounts of mint A (same decimals).
    let w = fixed_world([mint(0), mint(0)], [holder(0, 0, 1_000), holder(0, 1, 0), holder(0, 1, 0)]);
    let mut d = amt(12, 400); d.push(6);
    compare("2. TransferChecked of mint-A accounts naming mint B", &w,
        ix(vec![AccountMeta::new(w.account_keys[0], false), AccountMeta::new_readonly(w.mint_keys[1], false), AccountMeta::new(w.account_keys[1], false), AccountMeta::new_readonly(w.people[0].pubkey(), true)], d), 0, "acct1");

    // 3. CloseAccount by the owner when a different close authority is set.
    let mut closing = holder(0, 0, 0); closing.close_authority = Some(1);
    let w = fixed_world([mint(0), mint(0)], [closing, holder(0, 1, 0), holder(0, 1, 0)]);
    compare("3. CloseAccount signed by the owner; close authority is someone else", &w,
        ix(vec![AccountMeta::new(w.account_keys[0], false), AccountMeta::new(w.people[2].pubkey(), false), AccountMeta::new_readonly(w.people[0].pubkey(), true)], vec![9]), 0, "acct0");

    // 4. Burn from a frozen account.
    let mut frozen = holder(0, 0, 1_000); frozen.state = 2;
    let w = fixed_world([mint(0), mint(0)], [frozen, holder(0, 1, 0), holder(0, 1, 0)]);
    compare("4. Burn from a frozen account by its owner", &w,
        ix(vec![AccountMeta::new(w.account_keys[0], false), AccountMeta::new(w.mint_keys[0], false), AccountMeta::new_readonly(w.people[0].pubkey(), true)], amt(8, 100)), 0, "acct0");

    // 5. A delegate spends its whole allowance: SPL Token clears the delegate.
    let mut delegated = holder(0, 0, 1_000); delegated.delegate = Some(1); delegated.delegated = 400;
    let w = fixed_world([mint(0), mint(0)], [delegated, holder(0, 2, 0), holder(0, 2, 0)]);
    compare("5. Delegate transfers its full 400 allowance (bytes 72..76 = delegate tag, 121..129 = delegated amount)", &w,
        ix(vec![AccountMeta::new(w.account_keys[0], false), AccountMeta::new(w.account_keys[1], false), AccountMeta::new_readonly(w.people[1].pubkey(), true)], amt(3, 400)), 1, "acct0");

    // 6. The owner closes their account to themselves. The destination is also the signing authority,
    //    so one account appears in two metas; its rent must arrive rather than be lost to the other copy.
    let w = fixed_world([mint(0), mint(0)], [holder(0, 0, 0), holder(0, 1, 0), holder(0, 1, 0)]);
    compare("6. CloseAccount to the owner, who also signs (one account in two metas)", &w,
        ix(vec![AccountMeta::new(w.account_keys[0], false), AccountMeta::new(w.people[0].pubkey(), false), AccountMeta::new_readonly(w.people[0].pubkey(), true)], vec![9]), 0, "person0");
}
