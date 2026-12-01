//! Rent-state transitions must match Agave: a transaction fails with
//! `InsufficientFundsForRent { account_index }` when a writable account ends it in a disallowed
//! rent state (including SIMD-0392 grandfathering and the incinerator exemption), and the fee payer
//! is checked when the fee is charged. Every case runs on real `litesvm` and both JIT modes.

use std::str::FromStr;

use lean_svm_jit::runtime::INCINERATOR_ID;
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

/// Rent-exempt minimum for a 0-byte account under LiteSVM 0.18.2's default (mainnet) features.
const MIN_EMPTY: u64 = 650_240;

fn system_account(lamports: u64) -> Account {
    Account { lamports, data: vec![], owner: Address::default(), executable: false, rent_epoch: 0 }
}

fn transfer(from: Address, to: Address, lamports: u64) -> Instruction {
    let mut data = vec![2, 0, 0, 0];
    data.extend_from_slice(&lamports.to_le_bytes());
    Instruction { program_id: Address::default(), accounts: vec![AccountMeta::new(from, true), AccountMeta::new(to, false)], data }
}

struct Case {
    name: &'static str,
    payer: Option<u64>,
    source: u64,
    dest: Option<u64>,
    to_incinerator: bool,
    amount: u64,
    expect: Option<&'static str>,
}

/// Runs the case on one runtime and returns (error Debug or "ok", source lamports, dest lamports).
macro_rules! run_on {
    ($svm:expr, $case:expr, $payer:expr, $source:expr, $dest:expr) => {{
        let svm = &mut $svm;
        match $case.payer {
            Some(l) => { svm.set_account($payer.pubkey(), system_account(l)).unwrap(); }
            None => { svm.airdrop(&$payer.pubkey(), 10_000_000_000).unwrap(); }
        }
        svm.set_account($source.pubkey(), system_account($case.source)).unwrap();
        if let Some(l) = $case.dest { svm.set_account($dest, system_account(l)).unwrap(); }
        let msg = Message::new_with_blockhash(&[transfer($source.pubkey(), $dest, $case.amount)], Some(&$payer.pubkey()), &svm.latest_blockhash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&$payer, &$source]).unwrap();
        let outcome = match svm.send_transaction(tx) { Ok(_) => "ok".to_string(), Err(e) => format!("{:?}", e.err) };
        let lamports = |a: &Address| svm.get_account(a).map(|x| x.lamports).unwrap_or(0);
        (outcome, lamports(&$source.pubkey()), lamports(&$dest))
    }};
}

#[test]
fn incinerator_id_matches() {
    assert_eq!(Address::new_from_array(INCINERATOR_ID), Address::from_str("1nc1nerator11111111111111111111111111111111").unwrap());
}

#[test]
fn rent_state_transitions_match_litesvm() {
    let rent_error = |i: u8| -> &'static str {
        match i { 0 => "InsufficientFundsForRent { account_index: 0 }", 1 => "InsufficientFundsForRent { account_index: 1 }", _ => "InsufficientFundsForRent { account_index: 2 }" }
    };
    let cases = [
        Case { name: "new account below minimum", payer: None, source: 10_000_000, dest: None, to_incinerator: false, amount: 1, expect: Some(rent_error(2)) },
        Case { name: "new account one below minimum", payer: None, source: 10_000_000, dest: None, to_incinerator: false, amount: MIN_EMPTY - 1, expect: Some(rent_error(2)) },
        Case { name: "new account at minimum", payer: None, source: 10_000_000, dest: None, to_incinerator: false, amount: MIN_EMPTY, expect: None },
        Case { name: "source left below minimum", payer: None, source: 1_000_000, dest: Some(10_000_000), to_incinerator: false, amount: 500_000, expect: Some(rent_error(1)) },
        Case { name: "source drained to zero", payer: None, source: 1_000_000, dest: None, to_incinerator: false, amount: 1_000_000, expect: None },
        Case { name: "rent-paying account topped up (SIMD-0392 grandfathered)", payer: None, source: 10_000_000, dest: Some(100), to_incinerator: false, amount: 1, expect: None },
        Case { name: "rent-paying account debited", payer: None, source: 100, dest: Some(10_000_000), to_incinerator: false, amount: 50, expect: Some(rent_error(1)) },
        Case { name: "incinerator is exempt", payer: None, source: 10_000_000, dest: None, to_incinerator: true, amount: 1, expect: None },
        Case { name: "fee pushes payer below minimum", payer: Some(MIN_EMPTY + 5_000), source: 10_000_000, dest: Some(10_000_000), to_incinerator: false, amount: 1, expect: Some(rent_error(0)) },
    ];

    for case in &cases {
        let payer = Keypair::new();
        let source = Keypair::new();
        let dest = if case.to_incinerator { Address::new_from_array(INCINERATOR_ID) } else { Address::new_unique() };

        let reference = run_on!(RefLiteSVM::new(), case, payer, source, dest);
        assert_eq!(reference.0, case.expect.unwrap_or("ok"), "[{}] LiteSVM did not behave as the test expects", case.name);

        for mode in [JitMode::Eager, JitMode::OnTheFly] {
            let jit = run_on!(JitLiteSVM::new().with_jit_mode(mode), case, payer, source, dest);
            assert_eq!(jit, reference, "[{} / {mode:?}] (outcome, source, dest): jit={jit:?} litesvm={reference:?}", case.name);
        }
    }
}
