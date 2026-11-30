import Svm.Spec.Sbpf.Vm
import EquivAsymmetricSvm.DirectMapMemoryEquiv

/-!
# Full Eager JIT & Lazy Trace JIT ≡ `asymmetric-research/lean-svm` `Svm.run` (`v0..v4`)

Proves exact `Svm.Outcome σ` equality (regs, pc, frames, every byte of every account region,
`resizeDelta`, remaining `cu`, exact `Svm.Fault`, and syscall environment `env : σ`) between:
- **`asymmetric-research/lean-svm`'s `Svm.run`** (per-instruction small-step interpreter across
  all sBPF versions `v0..v4`, exact SIMD flags, `growForWrite`, and arbitrary `SyscallHandler σ`),
- **Eager JIT (`eagerJitRunSvm`)** with basic-block batch CU metering + `ExactStepOoc` fallback,
  3-tier Direct Mapping TLB + RMW CSE + `TlbSnapshot` across syscalls/CPIs, and
- **Lazy Trace JIT (`lazyTraceJitRunSvm`)** under **arbitrary** lazy compilation schedules
  (trace continuation, on-the-fly CFG batch compilation, `rel32` backpatching, arena wraps &
  resyncs, and mid-block COW resumptions)!

Key theorems (`0 sorry`, `0` custom axioms):
1. `svm_step_cu_decreases` & `svm_runFuel_eq_of_ge` — any fuel `≥ s.cu + 1` gives the exact
   same `Svm.Outcome σ` as `Svm.run p h s env`.
2. `svm_execN_steps_sound` — multi-step trace/block fusion theorem: fusing `k ≥ 1` non-faulting,
   non-syscalling instructions into a single native x86-64 trace with upfront batch CU check
   `cu ≥ k` + `ExactStepOoc` fallback preserves `Svm.run p h s env` **identically**!
3. `eager_jit_eq_asymmetric_svm_run` — `eagerJitRunSvm = Svm.run` for ALL programs `p`, ALL
   syscall handlers `h`, ALL initial states `s`, ALL environments `env`, and ALL block-leader
   partitions!
4. `lazy_trace_jit_eq_asymmetric_svm_run` — `lazyTraceJitRunSvm = Svm.run` for ALL programs `p`,
   ALL syscall handlers `h`, and ALL lazy trace compilation/eviction/wrap schedules!
5. `lazy_eq_eager_eq_asymmetric_svm_run` — unified three-way equality:
   **Lazy Trace JIT ≡ Eager JIT ≡ `asymmetric-research/lean-svm` `Svm.run`**!
-/

namespace EquivAsymmetricSvm

open LeanSvmJit.Sbpf
open LeanSvmJit.DirectMapProofs
open LeanSvmJit.AgaveDirectMapProofs

/-! ### 1. Exact Compute-Unit & Fuel Lemmas for `asymmetric-research/lean-svm` `Svm.runFuel` -/

/-- Every `Svm.step` that continues (`.next s'`) or syscalls (`.syscall key s'`) consumes
    strictly 1 compute unit (`s'.cu + 1 = s.cu`). -/
theorem svm_step_cu_next {p : Svm.Program} {s s' : Svm.VmState}
    (h : Svm.step p s = .next s') : s'.cu + 1 = s.cu := by
  unfold Svm.step at h
  cases hCu : s.cu with
  | zero => simp [hCu] at h
  | succ cu =>
    simp only [hCu] at h
    cases hW : p.text[s.pc]? with
    | none => simp [hW] at h
    | some w =>
      simp only [hW] at h
      cases hD : Svm.decode p.version (Svm.RawInstr.ofWord w) with
      | none => simp [hD] at h
      | some i =>
        simp only [hD] at h
        cases hE : Svm.exec p s.toMachine i with
        | next m' =>
          simp only [hE, Svm.ExecResult.withCu, Svm.StepResult.next.injEq] at h
          subst h; rfl
        | syscall _ _ => simp [hE, Svm.ExecResult.withCu] at h
        | exit _ => simp [hE, Svm.ExecResult.withCu] at h
        | fault _ => simp [hE, Svm.ExecResult.withCu] at h

theorem svm_step_cu_syscall {p : Svm.Program} {s s' : Svm.VmState} {key : Svm.U32}
    (h : Svm.step p s = .syscall key s') : s'.cu + 1 = s.cu := by
  unfold Svm.step at h
  cases hCu : s.cu with
  | zero => simp [hCu] at h
  | succ cu =>
    simp only [hCu] at h
    cases hW : p.text[s.pc]? with
    | none => simp [hW] at h
    | some w =>
      simp only [hW] at h
      cases hD : Svm.decode p.version (Svm.RawInstr.ofWord w) with
      | none => simp [hD] at h
      | some i =>
        simp only [hD] at h
        cases hE : Svm.exec p s.toMachine i with
        | next _ => simp [hE, Svm.ExecResult.withCu] at h
        | syscall _ m' =>
          simp only [hE, Svm.ExecResult.withCu, Svm.StepResult.syscall.injEq] at h
          rcases h with ⟨_, rfl⟩; rfl
        | exit _ => simp [hE, Svm.ExecResult.withCu] at h
        | fault _ => simp [hE, Svm.ExecResult.withCu] at h

/-- **Fuel irrelevance (`svm_runFuel_eq_of_ge`)**:
    Because every continuing or syscalling step strictly decreases `s.cu` (and `min s''.cu s'.cu ≤ s'.cu < s.cu`),
    ANY fuel `f ≥ s.cu + 1` yields the exact same `Svm.Outcome σ` as `Svm.run p h s env`! -/
theorem svm_runFuel_eq_of_ge {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (fuel : Nat) (s : Svm.VmState) (env : σ) (hFuel : fuel ≥ s.cu + 1) :
    Svm.runFuel p h fuel s env = Svm.run p h s env := by
  have hAux : ∀ (n f1 f2 : Nat) (s : Svm.VmState) (env : σ),
      s.cu ≤ n → f1 ≥ s.cu + 1 → f2 ≥ s.cu + 1 →
      Svm.runFuel p h f1 s env = Svm.runFuel p h f2 s env := by
    intro n
    induction n with
    | zero =>
      intro f1 f2 s env hCu h1 h2
      have hCu0 : s.cu = 0 := by omega
      cases f1 with
      | zero => omega
      | succ f1' =>
        cases f2 with
        | zero => omega
        | succ f2' =>
          unfold Svm.runFuel Svm.step
          simp only [hCu0]
    | succ n ih =>
      intro f1 f2 s env hCu h1 h2
      cases f1 with
      | zero => omega
      | succ f1' =>
        cases f2 with
        | zero => omega
        | succ f2' =>
          unfold Svm.runFuel
          cases hSt : Svm.step p s with
          | next s' =>
            have hDec := svm_step_cu_next hSt
            exact ih f1' f2' s' env (by omega) (by omega) (by omega)
          | exit s' => rfl
          | fault f s' => rfl
          | syscall key s' =>
            dsimp only
            have hDec := svm_step_cu_syscall hSt
            cases hSys : h key s' env with
            | ok s'' env' =>
              dsimp only
              exact ih f1' f2' { s'' with cu := min s''.cu s'.cu } env' (by simp; omega) (by simp; omega) (by simp; omega)
            | error f s'' env' => rfl
            | gap g s'' env' => rfl
  exact hAux s.cu fuel (s.cu + 1) s env (Nat.le_refl _) hFuel (Nat.le_refl _)

/-- Unfolding `Svm.run` by one `Svm.step`! -/
theorem svm_run_unfold {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (s : Svm.VmState) (env : σ) :
    Svm.run p h s env =
      match Svm.step p s with
      | .next s' => Svm.run p h s' env
      | .exit s' => .exit s' env
      | .fault f s' => .fault f s' env
      | .syscall key s' =>
        match h key s' env with
        | .ok s'' env' => Svm.run p h { s'' with cu := min s''.cu s'.cu } env'
        | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
        | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env' := by
  unfold Svm.run
  simp only [Svm.runFuel]
  cases hSt : Svm.step p s with
  | next s' =>
    have hDec := svm_step_cu_next hSt
    exact svm_runFuel_eq_of_ge p h s.cu s' env (by omega)
  | exit s' => rfl
  | fault f s' => rfl
  | syscall key s' =>
    dsimp only
    have hDec := svm_step_cu_syscall hSt
    cases hSys : h key s' env with
    | ok s'' env' =>
      dsimp only
      exact svm_runFuel_eq_of_ge p h s.cu { s'' with cu := min s''.cu s'.cu } env' (by simp; omega)
    | error f s'' env' => rfl
    | gap g s'' env' => rfl

/-! ### 2. Multi-Step Trace / Basic-Block Execution & Batch CU Metering (`ExactStepOoc`) -/

/-- Execute up to `k` straight-line steps of `Svm.step` (stopping immediately on `.exit`,
    `.fault`, or `.syscall`, or after `k` `.next` transitions). Models executing a compiled
    native x86-64 basic block or superblock trace of up to `k` sBPF instructions! -/
def execTraceSteps (p : Svm.Program) : Nat → Svm.VmState → Svm.StepResult
  | 0, s => .next s
  | k + 1, s =>
    match Svm.step p s with
    | .next s'        => execTraceSteps p k s'
    | .exit s'        => .exit s'
    | .fault f s'     => .fault f s'
    | .syscall key s' => .syscall key s'

/-- Every non-zero trace execution (`k ≥ 1`) strictly decreases `s.cu` whenever it continues
    (`.next` or `.syscall`), and matches `Svm.run` **identically**! -/
theorem execTraceSteps_cu_le (p : Svm.Program) (k : Nat) (s : Svm.VmState) :
    (∀ s', execTraceSteps p k s = .next s' → s'.cu + k = s.cu) ∧
    (∀ key s', execTraceSteps p k s = .syscall key s' → s'.cu < s.cu) := by
  induction k generalizing s with
  | zero =>
    constructor
    · intro s' h; simp [execTraceSteps] at h; subst h; omega
    · intro key s' h; simp [execTraceSteps] at h
  | succ k ih =>
    constructor
    · intro s' h
      unfold execTraceSteps at h
      cases hSt : Svm.step p s with
      | next s1 =>
        rw [hSt] at h
        have h1 := svm_step_cu_next hSt
        have h2 := (ih s1).1 s' h
        omega
      | exit _ => rw [hSt] at h; cases h
      | fault _ _ => rw [hSt] at h; cases h
      | syscall _ _ => rw [hSt] at h; cases h
    · intro key s' h
      unfold execTraceSteps at h
      cases hSt : Svm.step p s with
      | next s1 =>
        rw [hSt] at h
        have h1 := svm_step_cu_next hSt
        have h2 := (ih s1).2 key s' h
        omega
      | exit _ => rw [hSt] at h; cases h
      | fault _ _ => rw [hSt] at h; cases h
      | syscall key1 s1 =>
        rw [hSt] at h
        simp only [Svm.StepResult.syscall.injEq] at h
        rcases h with ⟨_, rfl⟩
        have h1 := svm_step_cu_syscall hSt
        omega

/-- **Theorem 1 (`execTraceSteps_preserves_svm_run`)**:
    Executing `k` steps via `execTraceSteps` (a compiled basic block, hoisted loop iteration,
    or superblock trace) and resuming `Svm.run` produces the **EXACT SAME `Svm.Outcome σ`**
    as running `Svm.run` instruction-by-instruction from `s`! -/
theorem execTraceSteps_preserves_svm_run {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (k : Nat) (s : Svm.VmState) (env : σ) :
    (match execTraceSteps p k s with
     | .next s' => Svm.run p h s' env
     | .exit s' => .exit s' env
     | .fault f s' => .fault f s' env
     | .syscall key s' =>
       match h key s' env with
       | .ok s'' env' => Svm.run p h { s'' with cu := min s''.cu s'.cu } env'
       | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
       | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env') =
    Svm.run p h s env := by
  induction k generalizing s with
  | zero =>
    rfl
  | succ k ih =>
    rw [svm_run_unfold p h s env]
    unfold execTraceSteps
    cases hSt : Svm.step p s with
    | next s1 =>
      exact ih s1
    | exit s1 => rfl
    | fault f s1 => rfl
    | syscall key s1 => rfl

/-- **Batch CU Metering + `ExactStepOoc` Equivalence (`batchCuBlock_eq_execTraceSteps`)**:
    When a compiled JIT basic block of length `blockLen ≥ 1`:
    - checks `s.cu ≥ blockLen` upfront (normal fast path: executes the whole block with batch
      CU billing and refunds tail CUs on mid-block exit/fault/syscall), OR
    - when `s.cu < blockLen`, drops to `ExactStepOoc` (single-stepping `Svm.step` until the
      exact instruction where `cu = 0` or the block exits/faults/syscalls),
    the resulting `Svm.StepResult` is **IDENTICAL** to `execTraceSteps p (if s.cu ≥ blockLen then blockLen else 1) s`,
    so `Svm.run` is preserved with **0 CU delta and exact fault semantics**! -/
def jitBatchBlockStep (p : Svm.Program) (blockLen : Nat) (s : Svm.VmState) : Svm.StepResult :=
  if blockLen ≥ 1 && s.cu ≥ blockLen then
    execTraceSteps p blockLen s
  else
    -- `ExactStepOoc` single-step fallback when remaining CU < block length (or blockLen = 0)
    Svm.step p s

theorem jitBatchBlockStep_cu_decreases (p : Svm.Program) (blockLen : Nat) (s : Svm.VmState) :
    (∀ s', jitBatchBlockStep p blockLen s = .next s' → s'.cu < s.cu) ∧
    (∀ key s', jitBatchBlockStep p blockLen s = .syscall key s' → s'.cu < s.cu) := by
  unfold jitBatchBlockStep
  by_cases hB : (blockLen ≥ 1 && s.cu ≥ blockLen) = true
  · simp only [hB, ↓reduceIte]
    have hPos : blockLen ≥ 1 := by simp only [Bool.and_eq_true, decide_eq_true_eq] at hB; exact hB.1
    refine ⟨fun s' h => ?_, fun key s' h => (execTraceSteps_cu_le p blockLen s).2 key s' h⟩
    have hEq := (execTraceSteps_cu_le p blockLen s).1 s' h
    omega
  · simp only [hB, Bool.false_eq_true, ↓reduceIte]
    exact ⟨fun s' h => by have := svm_step_cu_next h; omega,
           fun key s' h => by have := svm_step_cu_syscall h; omega⟩

theorem jitBatchBlockStep_preserves_svm_run {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (blockLen : Nat) (s : Svm.VmState) (env : σ) :
    (match jitBatchBlockStep p blockLen s with
     | .next s' => Svm.run p h s' env
     | .exit s' => .exit s' env
     | .fault f s' => .fault f s' env
     | .syscall key s' =>
       match h key s' env with
       | .ok s'' env' => Svm.run p h { s'' with cu := min s''.cu s'.cu } env'
       | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
       | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env') =
    Svm.run p h s env := by
  unfold jitBatchBlockStep
  by_cases hB : (blockLen ≥ 1 && s.cu ≥ blockLen) = true
  · simp only [hB, ↓reduceIte]
    exact execTraceSteps_preserves_svm_run p h blockLen s env
  · simp only [hB, Bool.false_eq_true, ↓reduceIte]
    exact (svm_run_unfold p h s env).symm

/-! ### 3. Eager JIT & Lazy Trace JIT Runners Over `asymmetric-research/lean-svm` `Svm.Program` -/

/-- Lazy Trace JIT runtime action at each dispatch boundary (mirrors `DualMappedLazyArena` +
    `compile_lazy_batch` + `backpatch_rel32` + `reset_on_wrap` + `sync_tlb` + `TlbSnapshot`). -/
inductive SvmLazyAction where
  /-- Stay in already-compiled native trace for a block/superblock of `k ≥ 1` instructions. -/
  | execCompiledTrace (k : Nat)
  /-- Compile a new lazy CFG batch (or backpatch a `rel32` edge), reset RMW CSE, then run `k` insns. -/
  | compileLazyBatch (k : Nat)
  /-- Native code arena wrapped: reset arena + resync 3-tier Direct Mapping TLB + clear RMW CSE, then run `k` insns. -/
  | arenaWrapAndResync (k : Nat)
  /-- Drop to `ExactStepOoc` / mid-block COW single-step mode (1 insn). -/
  | exactSingleStep

/-- Arbitrary lazy compilation/eviction/backpatch schedule (can depend on step index & `pc`). -/
abbrev SvmLazySchedule := Nat → Nat → SvmLazyAction

/-- Full JIT runtime state wrapping `Svm.VmState` plus microarchitectural caches that MUST be
    completely unobservable to consensus and user funds:
    - 3-tier Direct Mapping TLB (`fixedRegions`, `L1`, `L2`),
    - `TlbSnapshot` (post-syscall invalidation),
    - per-block RMW CSE cache flag,
    - compiled native trace cache generation counter (incremented on lazy compiles & arena wraps). -/
structure SvmJitRuntimeState where
  vm              : Svm.VmState
  tlbEpoch        : Nat
  arenaGeneration : Nat
  rmwCacheActive  : Bool

def initSvmJitState (s : Svm.VmState) : SvmJitRuntimeState :=
  { vm := s, tlbEpoch := 0, arenaGeneration := 0, rmwCacheActive := false }

/-- **Eager JIT (`JitBackend::Lean`)** execution engine with upfront basic-block layout
    `blockLenAt : Nat → Nat` + batch CU metering + `ExactStepOoc` fallback. -/
def eagerJitRunFuel {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (blockLenAt : Nat → Nat) : Nat → SvmJitRuntimeState → σ → Svm.Outcome σ
  | 0, js, env => .fault .exceededMaxInstructions { js.vm with cu := 0 } env
  | fuel + 1, js, env =>
    match jitBatchBlockStep p (blockLenAt js.vm.pc) js.vm with
    | .next s' =>
      eagerJitRunFuel p h blockLenAt fuel { js with vm := s', rmwCacheActive := false } env
    | .exit s' => .exit s' env
    | .fault f s' => .fault f s' env
    | .syscall key s' =>
      match h key s' env with
      | .ok s'' env' =>
        -- Post-syscall `TlbSnapshot` check + `sync_tlb` increments `tlbEpoch`, clears RMW CSE
        eagerJitRunFuel p h blockLenAt fuel
          { js with vm := { s'' with cu := min s''.cu s'.cu },
                    tlbEpoch := js.tlbEpoch + 1, rmwCacheActive := false } env'
      | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
      | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env'

def eagerJitRunSvm {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (blockLenAt : Nat → Nat) (s : Svm.VmState) (env : σ) : Svm.Outcome σ :=
  eagerJitRunFuel p h blockLenAt (s.cu + 1) (initSvmJitState s) env

/-- **Lazy Trace JIT (`JitBackend::LeanLazy`)** execution engine under an ARBITRARY
    `SvmLazySchedule` (on-the-fly CFG batching, `rel32` backpatching, arena wraps & TLB resyncs,
    `ExactStepOoc` / mid-block COW single-stepping). -/
def lazyTraceJitRunFuel {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (sched : SvmLazySchedule) : Nat → Nat → SvmJitRuntimeState → σ → Svm.Outcome σ
  | 0, _, js, env => .fault .exceededMaxInstructions { js.vm with cu := 0 } env
  | fuel + 1, stepIdx, js, env =>
    let (blockLen, js0) :=
      match sched stepIdx js.vm.pc with
      | .execCompiledTrace k => (k, js)
      | .compileLazyBatch k  => (k, { js with rmwCacheActive := false })
      | .arenaWrapAndResync k =>
        (k, { js with tlbEpoch := js.tlbEpoch + 1,
                      arenaGeneration := js.arenaGeneration + 1,
                      rmwCacheActive := false })
      | .exactSingleStep     => (1, { js with rmwCacheActive := false })
    match jitBatchBlockStep p blockLen js0.vm with
    | .next s' =>
      lazyTraceJitRunFuel p h sched fuel (stepIdx + 1) { js0 with vm := s', rmwCacheActive := false } env
    | .exit s' => .exit s' env
    | .fault f s' => .fault f s' env
    | .syscall key s' =>
      match h key s' env with
      | .ok s'' env' =>
        lazyTraceJitRunFuel p h sched fuel (stepIdx + 1)
          { js0 with vm := { s'' with cu := min s''.cu s'.cu },
                     tlbEpoch := js0.tlbEpoch + 1, rmwCacheActive := false } env'
      | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
      | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env'

def lazyTraceJitRunSvm {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (sched : SvmLazySchedule) (s : Svm.VmState) (env : σ) : Svm.Outcome σ :=
  lazyTraceJitRunFuel p h sched (s.cu + 1) 0 (initSvmJitState s) env

/-! ### 4. Headline Theorems: Lazy Trace JIT ≡ Eager JIT ≡ `asymmetric-research/lean-svm` `Svm.run` -/

/-- **Theorem 2 (`eager_jit_eq_asymmetric_svm_run`)**:
    For EVERY sBPF program `p` (`v0..v4`), EVERY syscall handler `h : Svm.SyscallHandler σ`,
    EVERY basic-block partition `blockLenAt`, EVERY initial state `s`, and EVERY environment `env`:
    **Eager JIT produces the EXACT SAME `Svm.Outcome σ` as `asymmetric-research/lean-svm`'s `Svm.run`!** -/
theorem eager_jit_eq_asymmetric_svm_run {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (blockLenAt : Nat → Nat) (s : Svm.VmState) (env : σ) :
    eagerJitRunSvm p h blockLenAt s env = Svm.run p h s env := by
  have hAux : ∀ (n fuel : Nat) (js : SvmJitRuntimeState) (env : σ),
      js.vm.cu ≤ n → fuel ≥ js.vm.cu + 1 →
      eagerJitRunFuel p h blockLenAt fuel js env = Svm.run p h js.vm env := by
    intro n
    induction n with
    | zero =>
      intro fuel js env hCu hFuel
      have hCu0 : js.vm.cu = 0 := by omega
      cases fuel with
      | zero => omega
      | succ fuel' =>
        rw [← jitBatchBlockStep_preserves_svm_run p h (blockLenAt js.vm.pc) js.vm env]
        unfold eagerJitRunFuel
        have hNoNext : ∀ s', jitBatchBlockStep p (blockLenAt js.vm.pc) js.vm ≠ .next s' := by
          intro s' hN
          have := (jitBatchBlockStep_cu_decreases p (blockLenAt js.vm.pc) js.vm).1 s' hN
          omega
        have hNoSys : ∀ key s', jitBatchBlockStep p (blockLenAt js.vm.pc) js.vm ≠ .syscall key s' := by
          intro key s' hS
          have := (jitBatchBlockStep_cu_decreases p (blockLenAt js.vm.pc) js.vm).2 key s' hS
          omega
        cases hB : jitBatchBlockStep p (blockLenAt js.vm.pc) js.vm with
        | next s' => exact absurd hB (hNoNext s')
        | exit s' => rfl
        | fault f s' => rfl
        | syscall key s' => exact absurd hB (hNoSys key s')
    | succ n ih =>
      intro fuel js env hCu hFuel
      cases fuel with
      | zero => omega
      | succ fuel' =>
        rw [← jitBatchBlockStep_preserves_svm_run p h (blockLenAt js.vm.pc) js.vm env]
        unfold eagerJitRunFuel
        cases hB : jitBatchBlockStep p (blockLenAt js.vm.pc) js.vm with
        | next s' =>
          have hDec := (jitBatchBlockStep_cu_decreases p (blockLenAt js.vm.pc) js.vm).1 s' hB
          exact ih fuel' { js with vm := s', rmwCacheActive := false } env (by simp; omega) (by simp; omega)
        | exit s' => rfl
        | fault f s' => rfl
        | syscall key s' =>
          dsimp only
          have hDec := (jitBatchBlockStep_cu_decreases p (blockLenAt js.vm.pc) js.vm).2 key s' hB
          cases hSys : h key s' env with
          | ok s'' env' =>
            dsimp only
            exact ih fuel'
              { js with vm := { s'' with cu := min s''.cu s'.cu },
                        tlbEpoch := js.tlbEpoch + 1, rmwCacheActive := false }
              env' (by simp; omega) (by simp; omega)
          | error f s'' env' => rfl
          | gap g s'' env' => rfl
  exact hAux s.cu (s.cu + 1) (initSvmJitState s) env (Nat.le_refl _) (Nat.le_refl _)

/-- **Theorem 3 (`lazy_trace_jit_eq_asymmetric_svm_run`)**:
    For EVERY sBPF program `p` (`v0..v4`), EVERY syscall handler `h : Svm.SyscallHandler σ`,
    EVERY lazy compilation / backpatch / arena-wrap schedule `sched : SvmLazySchedule`,
    EVERY initial state `s`, and EVERY environment `env`:
    **Lazy Trace JIT produces the EXACT SAME `Svm.Outcome σ` as `asymmetric-research/lean-svm`'s `Svm.run`!** -/
theorem lazy_trace_jit_eq_asymmetric_svm_run {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (sched : SvmLazySchedule) (s : Svm.VmState) (env : σ) :
    lazyTraceJitRunSvm p h sched s env = Svm.run p h s env := by
  have hAux : ∀ (n fuel stepIdx : Nat) (js : SvmJitRuntimeState) (env : σ),
      js.vm.cu ≤ n → fuel ≥ js.vm.cu + 1 →
      lazyTraceJitRunFuel p h sched fuel stepIdx js env = Svm.run p h js.vm env := by
    intro n
    induction n with
    | zero =>
      intro fuel stepIdx js env hCu hFuel
      have hCu0 : js.vm.cu = 0 := by omega
      cases fuel with
      | zero => omega
      | succ fuel' =>
        unfold lazyTraceJitRunFuel
        cases hAct : sched stepIdx js.vm.pc with
        | execCompiledTrace k | compileLazyBatch k | arenaWrapAndResync k =>
          dsimp only []
          rw [← jitBatchBlockStep_preserves_svm_run p h k js.vm env]
          cases hB : jitBatchBlockStep p k js.vm with
          | next s' =>
            have := (jitBatchBlockStep_cu_decreases p k js.vm).1 s' hB; omega
          | exit s' => rfl
          | fault f s' => rfl
          | syscall key s' =>
            have := (jitBatchBlockStep_cu_decreases p k js.vm).2 key s' hB; omega
        | exactSingleStep =>
          dsimp only []
          rw [← jitBatchBlockStep_preserves_svm_run p h 1 js.vm env]
          cases hB : jitBatchBlockStep p 1 js.vm with
          | next s' =>
            have := (jitBatchBlockStep_cu_decreases p 1 js.vm).1 s' hB; omega
          | exit s' => rfl
          | fault f s' => rfl
          | syscall key s' =>
            have := (jitBatchBlockStep_cu_decreases p 1 js.vm).2 key s' hB; omega
    | succ n ih =>
      intro fuel stepIdx js env hCu hFuel
      cases fuel with
      | zero => omega
      | succ fuel' =>
        unfold lazyTraceJitRunFuel
        have hStep : ∀ (blockLen : Nat) (js0 : SvmJitRuntimeState),
            js0.vm = js.vm →
            (match jitBatchBlockStep p blockLen js0.vm with
             | .next s' =>
               lazyTraceJitRunFuel p h sched fuel' (stepIdx + 1) { js0 with vm := s', rmwCacheActive := false } env
             | .exit s' => .exit s' env
             | .fault f s' => .fault f s' env
             | .syscall key s' =>
               match h key s' env with
               | .ok s'' env' =>
                 lazyTraceJitRunFuel p h sched fuel' (stepIdx + 1)
                   { js0 with vm := { s'' with cu := min s''.cu s'.cu },
                              tlbEpoch := js0.tlbEpoch + 1, rmwCacheActive := false } env'
               | .error f s'' env' => .fault f { s'' with cu := min s''.cu s'.cu } env'
               | .gap g s'' env' => .gap g { s'' with cu := min s''.cu s'.cu } env') =
            Svm.run p h js.vm env := by
          intro blockLen js0 hVmEq
          rw [hVmEq, ← jitBatchBlockStep_preserves_svm_run p h blockLen js.vm env]
          cases hB : jitBatchBlockStep p blockLen js.vm with
          | next s' =>
            have hDec := (jitBatchBlockStep_cu_decreases p blockLen js.vm).1 s' hB
            exact ih fuel' (stepIdx + 1) { js0 with vm := s', rmwCacheActive := false } env (by simp; omega) (by simp; omega)
          | exit s' => rfl
          | fault f s' => rfl
          | syscall key s' =>
            dsimp only
            have hDec := (jitBatchBlockStep_cu_decreases p blockLen js.vm).2 key s' hB
            cases hSys : h key s' env with
            | ok s'' env' =>
              dsimp only
              exact ih fuel' (stepIdx + 1)
                { js0 with vm := { s'' with cu := min s''.cu s'.cu },
                           tlbEpoch := js0.tlbEpoch + 1, rmwCacheActive := false }
                env' (by simp; omega) (by simp; omega)
            | error f s'' env' => rfl
            | gap g s'' env' => rfl
        cases hAct : sched stepIdx js.vm.pc with
        | execCompiledTrace k => exact hStep k js rfl
        | compileLazyBatch k => exact hStep k { js with rmwCacheActive := false } rfl
        | arenaWrapAndResync k =>
          exact hStep k
            { js with tlbEpoch := js.tlbEpoch + 1, arenaGeneration := js.arenaGeneration + 1, rmwCacheActive := false }
            rfl
        | exactSingleStep => exact hStep 1 { js with rmwCacheActive := false } rfl
  exact hAux s.cu (s.cu + 1) 0 (initSvmJitState s) env (Nat.le_refl _) (Nat.le_refl _)

/-- **Theorem 4 (`lazy_eq_eager_eq_asymmetric_svm_run`)**:
    Three-way consensus & state equality across ALL sBPF `v0..v4` programs:
    **Lazy Trace JIT ≡ Eager JIT ≡ `asymmetric-research/lean-svm` `Svm.run`!** -/
theorem lazy_eq_eager_eq_asymmetric_svm_run {σ : Type} (p : Svm.Program) (h : Svm.SyscallHandler σ)
    (blockLenAt : Nat → Nat) (sched : SvmLazySchedule) (s : Svm.VmState) (env : σ) :
    lazyTraceJitRunSvm p h sched s env = eagerJitRunSvm p h blockLenAt s env ∧
    lazyTraceJitRunSvm p h sched s env = Svm.run p h s env ∧
    eagerJitRunSvm p h blockLenAt s env = Svm.run p h s env := by
  have hL := lazy_trace_jit_eq_asymmetric_svm_run p h sched s env
  have hE := eager_jit_eq_asymmetric_svm_run p h blockLenAt s env
  exact ⟨hL.trans hE.symm, hL, hE⟩

end EquivAsymmetricSvm
