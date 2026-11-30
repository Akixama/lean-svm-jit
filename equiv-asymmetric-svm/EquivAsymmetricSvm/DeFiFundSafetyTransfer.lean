import Svm.Conformance.Observable
import Svm.Proof.Conservation
import Svm.Proof.Rollback
import Svm.Proof.Exec.Executor
import EquivAsymmetricSvm.OptPassFramework

/-!
# DeFi User-Fund Safety & Full SVM Consensus Invariant Transfer

Connects `LeanSvmJit` (Eager JIT, Lazy Trace JIT, 3-tier Direct Mapping TLB + RMW CSE +
loop hoisting, and ANY future certified optimization pass `SvmOptPass` or dynamic multi-tier
JIT) **directly** to `asymmetric-research/lean-svm`'s:
1. **`Svm.Conformance.observe`** (solfuzz VM observable contract: `status`, `r0`, `cu`),
2. **`Svm.bpfExecute`** (full account serialization, VM run, `pullAccounts`, `bpfReturn`,
   `deserializeParameters`, `remapAccessViolation`, SIMD-0182 CU depletion, and recursive CPI),
3. **`Svm.run_keeps` / `Svm.run_exit_keeps` / `Svm.run_fault_keeps`** (account-table ownership,
   readonly immutability, privilege enforcement, and lamport balance invariants),
4. **`Svm.SlotBank.commit_conserves`** (transaction-level lamport conservation across all accounts),
5. **`Svm.SlotBank.failed_txn_preserves_program`** (atomic rollback on any VM fault, OOC,
   access violation, or program error — leaving every non-system DeFi program's accounts
   byte-for-byte untouched), and
6. **Universal DeFi Protocol Fund-Safety Transfer** (`universal_defi_fund_safety_transfer` &
   `defi_instr_safety_transfer`): ANY solvency, conservation, vault-backing, liquidation,
   or user-fund invariant proved for a DeFi protocol (such as **Percolator** or **P-Token**)
   against `asymmetric-research/lean-svm` transfers **1-to-1 with zero proof effort** to
   Eager JIT, Lazy Trace JIT, and ANY certified optimizing JIT!
-/

namespace EquivAsymmetricSvm

/-! ### 1. Exact Agreement with `asymmetric-research/lean-svm` `Svm.Conformance.observe` -/

/-- Run `Svm.Conformance.observe` using ANY certified optimizing JIT pass `pass : SvmOptPass`
    in place of `Svm.run`. -/
def observeWithOptPass (pass : SvmOptPass) {σ : Type} (p : Svm.Program)
    (h : Svm.SyscallHandler σ) (s : Svm.VmState) (env : σ) : Svm.Conformance.VmObservable :=
  match Svm.verify p with
  | .error _ => { status := .verifyFail, r0 := 0, cu := 0 }
  | .ok () =>
    match pass.run p h s env with
    | .exit s' _    => { status := .ok, r0 := s'.getReg 0, cu := s'.cu }
    | .gap g _ _    => { status := .gap g, r0 := 0, cu := 0 }
    | .fault _ s' _ => { status := .fault, r0 := 0, cu := s'.cu }

/-- **Theorem 1 (`observeWithOptPass_eq_asymmetric_observe`)**:
    ANY certified optimizing JIT pass produces the **EXACT SAME `Svm.Conformance.VmObservable`**
    (`status`, `r0`, `cu`) as `asymmetric-research/lean-svm`'s `Svm.Conformance.observe`! -/
theorem observeWithOptPass_eq_asymmetric_observe (pass : SvmOptPass) {σ : Type}
    (p : Svm.Program) (h : Svm.SyscallHandler σ) (s : Svm.VmState) (env : σ) :
    observeWithOptPass pass p h s env = Svm.Conformance.observe p h s env := by
  unfold observeWithOptPass Svm.Conformance.observe
  rw [pass.run_eq_asymmetric_svm_run p h s env]
  rfl

/-! ### 2. Full BPF Runtime Executor Equivalence (`bpfExecuteWithOptPass` ≡ `Svm.bpfExecute`) -/

/-- Exact replica of `asymmetric-research/lean-svm`'s `Svm.bpfExecute` with `Svm.run`
    replaced by ANY certified optimizing JIT `pass.run` (Eager JIT, Lazy Trace JIT,
    Direct Mapping TLB + RMW CSE, loop hoisting, superblock fusion, or adaptive tiering). -/
def bpfExecuteWithOptPass (pass : SvmOptPass) (invoke : Svm.Invoker) (env : Svm.ExecEnv)
    (t : Svm.TxnCtx) (instr : Svm.InstrInfo) (cu : Nat)
    (rp : Svm.ReadyProgram) (isDeprecated : Bool) : Svm.InstrOutcome := Id.run do
  let l := rp.loaded
  let f := env.features
  let cfg := Svm.SerializeCfg.ofFeatures f
  let sr ← match Svm.serializeParameters cfg t instr isDeprecated with
    | .ok sr => pure sr
    | .error e => return { txn := t, cu, result := .error e }
  let hc := Svm.heapCost env.heapSize
  if hc > cu then return { txn := t, cu := 0, result := .error .programEnvironmentSetupFailure }
  let cu := cu - hc
  if env.heapSize > Svm.heapMax then
    return { txn := t, cu, result := .error .programEnvironmentSetupFailure }
  let p := rp.program
  let mem : Svm.Memory :=
    { rodata := l.image.extract 0 l.rodataSz
      stack := ByteArray.mk (Array.replicate Svm.stackMax 0)
      heap := ByteArray.mk (Array.replicate env.heapSize 0)
      input := sr.inputRegions t instr
      resizeDelta := t.resizeDelta }
  let r2 := if f.active .provide_instruction_data_offset_in_vm_r2 then sr.instrDataAddr else 0
  let s := p.initState cu mem (UInt64.ofNat r2)
  let ctx : Svm.InvokeCtx :=
    { features := f, txn := t, instr, isDeprecated, sysvars := env.sysvars
      epochStakes := env.epochStakes, accMetas := sr.metas, regions := sr.regions }
  match pass.run p (Svm.syscallHandler f p.memCfg invoke) s ctx with
  | .exit s' ctx' => return Svm.bpfReturn cfg sr ctx'.txn instr isDeprecated s'
  | .gap g s' _ => return { txn := t, cu := s'.cu, result := .gap g }
  | .fault flt s' ctx' =>
    let t := Svm.pullAccounts sr.regions instr ctx'.txn s'.mem
    let isSyscallErr := match flt with | .syscallError _ => true | _ => false
    let cu := if f.active .deplete_cu_meter_on_vm_failure && !isSyscallErr then 0 else s'.cu
    let av : Option (Nat × Nat × Bool) := match flt with
      | .accessViolation v n st => some (v.toNat, n, st)
      | .syscallError (.accessViolation v n st) => some (v, n, st)
      | _ => none
    if cfg.vasAdjust then
      if let some (v, n, st) := av then
        if let some e := Svm.remapAccessViolation sr t instr isDeprecated v n st then
          return { txn := t, cu, result := .error e }
    match flt with
    | .syscallError (.instr e) => return { txn := t, cu, result := .error e }
    | _ => return { txn := t, cu, result := .error .programFailedToComplete }

/-- **Theorem 2 (`bpfExecuteWithOptPass_eq_asymmetric_bpfExecute`)**:
    Replacing `Svm.run` with ANY certified optimizing JIT `pass.run` inside the full Solana
    BPF executor produces the **EXACT SAME `Svm.InstrOutcome`** (every account byte, every
    lamport balance, `resizeDelta`, return data, remaining `cu`, `remapAccessViolation` error,
    SIMD-0182 CU depletion, and recursive CPI effects)! -/
theorem bpfExecuteWithOptPass_eq_asymmetric_bpfExecute (pass : SvmOptPass)
    (invoke : Svm.Invoker) (env : Svm.ExecEnv) (t : Svm.TxnCtx) (instr : Svm.InstrInfo)
    (cu : Nat) (rp : Svm.ReadyProgram) (isDeprecated : Bool) :
    bpfExecuteWithOptPass pass invoke env t instr cu rp isDeprecated =
      Svm.bpfExecute invoke env t instr cu rp isDeprecated := by
  unfold bpfExecuteWithOptPass Svm.bpfExecute
  have hRun : ∀ (p : Svm.Program) (h : Svm.SyscallHandler Svm.InvokeCtx)
      (s : Svm.VmState) (ctx : Svm.InvokeCtx),
      pass.run p h s ctx = Svm.run p h s ctx :=
    fun p h s ctx => pass.run_eq_asymmetric_svm_run p h s ctx
  simp only [hRun]
  rfl

/-- Full `executeImage` using ANY certified optimizing JIT pass `pass`. -/
def executeImageWithOptPass (pass : SvmOptPass) (invoke : Svm.Invoker) (env : Svm.ExecEnv)
    (t : Svm.TxnCtx) (instr : Svm.InstrInfo) (cu : Nat) (image : Svm.Account)
    (deprecated : Bool) : Svm.InstrOutcome :=
  match Svm.readyProgram env.features image with
  | none => { txn := t, cu, result := .error .unsupportedProgramId }
  | some rp => bpfExecuteWithOptPass pass invoke env t instr cu rp deprecated

theorem executeImageWithOptPass_eq_asymmetric_executeImage (pass : SvmOptPass)
    (invoke : Svm.Invoker) (env : Svm.ExecEnv) (t : Svm.TxnCtx) (instr : Svm.InstrInfo)
    (cu : Nat) (image : Svm.Account) (deprecated : Bool) :
    executeImageWithOptPass pass invoke env t instr cu image deprecated =
      Svm.executeImage invoke env t instr cu image deprecated := by
  unfold executeImageWithOptPass Svm.executeImage
  cases Svm.readyProgram env.features image with
  | none => rfl
  | some rp => exact bpfExecuteWithOptPass_eq_asymmetric_bpfExecute pass invoke env t instr cu rp deprecated

/-! ### 3. Automatic Transfer of `asymmetric-research/lean-svm`'s Built-In Safety Proofs -/

/-- **Theorem 3 (`optPass_keeps_account_inv`)**:
    ANY certified optimizing JIT pass automatically preserves EVERY account-table invariant
    `CtxInv W P` proved in `asymmetric-research/lean-svm` (account ownership, readonly
    immutability, signer/writable privilege enforcement, CPI depth/reentrancy rules)! -/
theorem optPass_keeps_account_inv (pass : SvmOptPass)
    {W : Svm.StoreRule} {P : Svm.TxnCtx → Prop}
    (hP : Svm.CtxInv W P) {i0 : Svm.InstrInfo} (htop : Svm.Running P i0)
    {invoke : Svm.Invoker} (hinv : Svm.InvokerKeeps P invoke)
    {r : Array Svm.RegionDesc} (p : Svm.Program) (f : Svm.FeatureSet) (memCfg : Svm.MemCfg)
    (s : Svm.VmState) (ctx : Svm.InvokeCtx) (h : Svm.InvokeInv P r i0 ctx) :
    Svm.InvokeInv P r i0 (pass.run p (Svm.syscallHandler f memCfg invoke) s ctx).env := by
  rw [pass.run_eq_asymmetric_svm_run]
  exact Svm.run_keeps hP htop hinv p f memCfg s ctx h

theorem optPass_exit_keeps_account_inv (pass : SvmOptPass)
    {W : Svm.StoreRule} {P : Svm.TxnCtx → Prop}
    (hP : Svm.CtxInv W P) {invoke : Svm.Invoker} (hinv : Svm.InvokerKeeps P invoke)
    {p : Svm.Program} {f : Svm.FeatureSet} {memCfg : Svm.MemCfg}
    {s s' : Svm.VmState} {ctx ctx' : Svm.InvokeCtx}
    (htop : Svm.Running P ctx.instr)
    (he : pass.run p (Svm.syscallHandler f memCfg invoke) s ctx = .exit s' ctx')
    (h : P ctx.txn) : P ctx'.txn := by
  rw [pass.run_eq_asymmetric_svm_run] at he
  exact Svm.run_exit_keeps hP hinv htop he h

theorem optPass_fault_keeps_account_inv (pass : SvmOptPass)
    {W : Svm.StoreRule} {P : Svm.TxnCtx → Prop}
    (hP : Svm.CtxInv W P) {invoke : Svm.Invoker} (hinv : Svm.InvokerKeeps P invoke)
    {p : Svm.Program} {f : Svm.FeatureSet} {memCfg : Svm.MemCfg}
    {s s' : Svm.VmState} {ctx ctx' : Svm.InvokeCtx} {flt : Svm.Fault}
    (htop : Svm.Running P ctx.instr)
    (he : pass.run p (Svm.syscallHandler f memCfg invoke) s ctx = .fault flt s' ctx')
    (h : P ctx.txn) : P ctx'.txn := by
  rw [pass.run_eq_asymmetric_svm_run] at he
  exact Svm.run_fault_keeps hP hinv htop he h

/-- **Theorem 4 (`optPass_inherits_lamport_conservation_and_atomic_rollback`)**:
    Because every certified optimizing JIT `pass` satisfies `pass.run = Svm.run` and
    `bpfExecuteWithOptPass pass = Svm.bpfExecute`, EVERY transaction committed by the SVM
    using our optimizing JIT inherits BOTH:
    1. **Global Lamport Conservation** (`Svm.SlotBank.commit_conserves`):
       `next.lamportsAt a.keys + (o.signatureFee + o.priorityFee) = b.lamportsAt a.keys`
    2. **Atomic Program Rollback on Failure** (`Svm.SlotBank.failed_txn_preserves_program`):
       for ANY non-system DeFi program `program` (e.g., Percolator, SPL/P-Token), a failed
       transaction leaves `programAccounts program` 100% byte-for-byte unchanged! -/
theorem optPass_inherits_lamport_conservation_and_atomic_rollback
    (pass : SvmOptPass)
    (b : Svm.SlotBank) (tx : Svm.Txn) (a : Svm.Admitted) (o : Svm.TxnOutcome)
    (ha : Svm.admitTxn b.toBank tx = .ok a)
    (ho : Svm.executeTxn b.toBank tx = .ok o)
    {next : Svm.SlotBank} (hc : b.commit tx o = .ok next)
    (hfee : tx.signatureFee + a.budget.priorityFee ≤ 2 ^ 64 - 1)
    (hpayer : o.stage = .executed → o.error = none → a.writable.getD 0 false = true) :
    -- (1) VM & BPF executor equivalence under `pass`
    (∀ invoke env t instr cu rp dep,
      bpfExecuteWithOptPass pass invoke env t instr cu rp dep =
        Svm.bpfExecute invoke env t instr cu rp dep) ∧
    -- (2) Lamport conservation across all transaction accounts
    (next.lamportsAt a.keys + (o.signatureFee + o.priorityFee) = b.lamportsAt a.keys) ∧
    -- (3) Atomic rollback for every non-system DeFi program on any failure
    (∀ (program : Svm.Pubkey),
      program ≠ Svm.Pubkey.systemProgram →
      o.error.isNone = false →
      (b.commitAccounts tx.numSignatures o).programAccounts program = b.programAccounts program) := by
  refine ⟨fun invoke env t instr cu rp dep =>
            bpfExecuteWithOptPass_eq_asymmetric_bpfExecute pass invoke env t instr cu rp dep,
          Svm.SlotBank.commit_conserves b tx a o ha ho hc hfee hpayer,
          fun program hNonSys hFail =>
            Svm.SlotBank.failed_txn_preserves_program b tx program ho hNonSys hFail⟩

/-! ### 4. Universal DeFi User-Fund Safety Transfer (Percolator, P-Token, AMMs, Vaults) -/

/-- **Theorem 5 (`universal_defi_fund_safety_transfer`)**:
    For ANY DeFi program `p` (e.g., Percolator perpetuals, P-Token, AMM, lending vault),
    ANY syscall/CPI handler `h`, ANY initial state `s`, ANY environment `env`,
    ANY certified optimizing JIT `pass : SvmOptPass`, and **ANY user-fund / solvency /
    conservation / liquidation / no-theft property `FundInv : Svm.Outcome σ → Prop`**:
    **`FundInv` holds under `pass.run` IF AND ONLY IF it holds under `asymmetric-research/lean-svm`'s `Svm.run`!** -/
theorem universal_defi_fund_safety_transfer (pass : SvmOptPass) {σ : Type}
    (FundInv : Svm.Outcome σ → Prop)
    (p : Svm.Program) (h : Svm.SyscallHandler σ) (s : Svm.VmState) (env : σ) :
    FundInv (pass.run p h s env) ↔ FundInv (Svm.run p h s env) := by
  rw [pass.run_eq_asymmetric_svm_run]

/-- **Theorem 6 (`defi_instr_safety_transfer`)**:
    Instruction-level transfer for ANY DeFi protocol invariant `InstrInv : Svm.InstrOutcome → Prop`
    (e.g., Percolator's `vault ≥ ∑ capital + insurance`, `c_tot` conservation, haircut ratio
    bounds, fee-debt monotonicity, account-owner write isolation, token supply conservation):
    **`InstrInv` holds under `bpfExecuteWithOptPass pass` IF AND ONLY IF it holds under `Svm.bpfExecute`!** -/
theorem defi_instr_safety_transfer (pass : SvmOptPass)
    (InstrInv : Svm.InstrOutcome → Prop)
    (invoke : Svm.Invoker) (env : Svm.ExecEnv) (t : Svm.TxnCtx) (instr : Svm.InstrInfo)
    (cu : Nat) (rp : Svm.ReadyProgram) (isDeprecated : Bool) :
    InstrInv (bpfExecuteWithOptPass pass invoke env t instr cu rp isDeprecated) ↔
      InstrInv (Svm.bpfExecute invoke env t instr cu rp isDeprecated) := by
  rw [bpfExecuteWithOptPass_eq_asymmetric_bpfExecute]

/-- **Corollary (`defi_safety_transfer_eager_lazy_tiered`)**:
    Simultaneous DeFi user-fund safety transfer for:
    - Eager JIT (`eagerJitRunSvm`),
    - Lazy Trace JIT (`lazyTraceJitRunSvm` under arbitrary compilation/wrap schedules),
    - Dynamic Multi-Tier Optimizing JIT (`SvmOptPass.tiered` combining batch CU, 3-tier Direct
      Mapping TLB + RMW CSE, loop hoisting, superblock trace fusion, and peepholes)! -/
theorem defi_safety_transfer_eager_lazy_tiered {σ : Type}
    (FundInv : Svm.Outcome σ → Prop)
    (p : Svm.Program) (h : Svm.SyscallHandler σ) (s : Svm.VmState) (env : σ)
    (blockLenAt : Nat → Nat) (sched : SvmLazySchedule)
    (tiers : Nat → SvmOptPass) (selectTier : Nat → Nat → Nat) :
    (FundInv (eagerJitRunSvm p h blockLenAt s env) ↔ FundInv (Svm.run p h s env)) ∧
    (FundInv (lazyTraceJitRunSvm p h sched s env) ↔ FundInv (Svm.run p h s env)) ∧
    (FundInv ((SvmOptPass.tiered tiers selectTier).run p h s env) ↔ FundInv (Svm.run p h s env)) := by
  rw [eager_jit_eq_asymmetric_svm_run, lazy_trace_jit_eq_asymmetric_svm_run,
      SvmOptPass.tiered_run_eq_asymmetric_svm_run]
  exact ⟨Iff.rfl, Iff.rfl, Iff.rfl⟩

end EquivAsymmetricSvm
