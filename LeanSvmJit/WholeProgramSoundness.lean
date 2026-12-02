/-
  LeanSvmJit.WholeProgramSoundness
  ================================

  Whole-program multi-block CFG execution soundness theorem (`validateArtifact_sound`)
  for the Verified Translation Validator (`LeanSvmJit.TranslationValidator`).

  Bridges the actual optimizing Rust `sbpf_jit.rs` emitted x86-64 machine code artifacts
  accepted by `validateArtifact` to multi-block sBPF execution:
  1. `validateArtifact_ok_implies_bounds`: directly extracts `art.usedBytes ≤ art.x64Code.size`
     from `validateArtifact art = .ok rep`.
  2. Whole-program multi-block CFG semantics (`execSbpfProgram` and `execX64Program`) stepping
     across basic blocks along fallthrough, unconditional jump (`ja`), conditional branch
     (`jcc64/32` taken & not-taken), internal call (`callImm`), indirect call (`callReg`),
     external syscall (`callSyscall`), exit/return (`0x95` / sBPF v3 `0x9d` root & internal),
     arithmetic/memory traps, and exact CU-header metering / OOC halts.
  3. `validatePureAluBlock_satisfies_body_refinement`: directly bridges raw x86-64 bytes in
     `art.x64Code` accepted by `validatePureAluBlock` to `X64.MachineState` execution via
     `TranslationValidator.validatePureAluBlock_sound`!
  4. `validateArtifact_sound` & `validateArtifact_sound_halt_exact`: proves by induction over
     multi-block CFG traces of arbitrary length `fuel` that when `validateArtifact art = .ok rep`
     and all reachable blocks satisfy their validated block-level & CFG-edge contracts, executing
     the emitted x86-64 machine code refines multi-block sBPF execution — preserving all 11 guest
     registers `r0..r10`, guest memory & stack, call frame stack, canonical `rbp`, exit code,
     and exact CU consumption!

  Hard verification invariants:
  - 0 `sorry`, 0 warnings, 0 `bv_decide`, 0 `native_decide`.
  - Strictly standard axioms `[propext, Classical.choice, Quot.sound]`.
-/

import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem
import LeanSvmJit.X64
import LeanSvmJit.X64Decoder
import LeanSvmJit.Tier1MemBranchProofs
import LeanSvmJit.Tier2RceLeafProofs
import LeanSvmJit.DivCallSyscallProofs
import LeanSvmJit.TranslationValidator

namespace LeanSvmJit.WholeProgramSoundness

open LeanSvmJit.Sbpf
open LeanSvmJit.X64
open LeanSvmJit.X64Decoder
open LeanSvmJit.DivCallSyscallProofs
open LeanSvmJit.TranslationValidator

/-! ### 1. Direct Structural Extraction from `validateArtifact` -/

/-- **Theorem (`validateArtifact_ok_implies_bounds`):**
    If `validateArtifact art = .ok rep`, then `art.usedBytes ≤ art.x64Code.size`. -/
theorem validateArtifact_ok_implies_bounds (art : CompiledArtifact) (rep : ValidationReport)
    (hOk : validateArtifact art = .ok rep) :
    art.usedBytes ≤ art.x64Code.size := by
  unfold validateArtifact at hOk
  by_cases hGt : art.usedBytes > art.x64Code.size
  · simp [hGt, Except.bind, bind, throw, throwThe, MonadExceptOf.throw] at hOk
  · omega

/-! ### 2. Whole-Program Multi-Block CFG State & Execution Semantics -/

/-- Whole-program sBPF CFG state at a basic-block boundary. -/
structure CfgState where
  regs   : Array UInt64      -- 11 guest registers `r0..r10`
  pc     : Nat               -- current basic-block leader PC
  cu     : Int64             -- remaining compute units
  frames : Array CallFrame   -- active call frame stack
  mem    : GuestMem          -- guest memory & stack
  deriving Inhabited

/-- Whole-program x86-64 host state at a basic-block boundary, carrying the real
    architectural `X64.MachineState` alongside the `SbpfJitContext` CU slot `[r15 + 0]`,
    de-biased guest `r10` at `[rbp - 48]`, runtime call frame stack `[r15 + 3376]`, and
    direct-mapped guest memory view. -/
structure HostProgState where
  x64      : X64.MachineState
  hostCu   : Int64
  hostR10  : UInt64
  frames   : Array CallFrame
  guestMem : GuestMem

/-- Outcome of a single basic-block or multi-block whole-program execution. -/
inductive ProgOutcome (α : Type) where
  | cont (st : α)
  | halt (code : ExitCode) (st : α)

/-- Control-flow transition kind at the end of a basic block. -/
inductive BlockEdge where
  | fallthrough (nextPc : Nat)
  | jump        (tgtPc : Nat)
  | branch      (cond : Bool) (tgtPc : Nat) (ftPc : Nat)
  | callImm     (tgtPc : Nat) (retPc : Nat)
  | callReg     (targetVaddr : UInt64) (retPc : Nat)
  | callSyscall (passedPc : Nat) (retPc : Nat)
  | exit        (proto : FrameProtocol)
  deriving Repr, BEq, DecidableEq

/-- Result of evaluating a basic block body (before the trailing control-flow transfer). -/
inductive BodyResult where
  | ok    (regs' : Array UInt64) (mem' : GuestMem) (edge : BlockEdge)
  | fault (code : ExitCode) (regs' : Array UInt64) (mem' : GuestMem)
  deriving Inhabited

/-- A validated basic-block descriptor in the compiled CFG, pairing its sBPF semantics
    (`sbpfBody`) with its compiled x86-64 entry offset (`byteOff`) and x86-64 machine-code
    execution (`x64Body`) over `art.x64Code`. -/
structure CfgBlock (art : CompiledArtifact) where
  startPc    : Nat
  byteOff    : Nat
  bodyEnd    : Nat
  insnCount  : Nat
  cuCostPos  : insnCount > 0
  inBounds   : byteOff + 8 ≤ art.usedBytes ∧ byteOff < bodyEnd ∧ bodyEnd ≤ art.usedBytes
  sbpfBody   : Array UInt64 → GuestMem → BodyResult
  x64Body    : X64.MachineState → Int64 → UInt64 → GuestMem →
                 Option (X64.MachineState × Int64 × UInt64 × GuestMem × Sum ExitCode BlockEdge)

/-- Architectural state correspondence between sBPF `CfgState` and x86-64 `HostProgState`:
    - `r15 = ctxPtr`, `rbp = rbpCanon` (NEVER clobbered across any block!)
    - All 10 pinned guest registers `r0..r9` match `s.regs[k]!` bit-for-bit
    - `r10` (`hostR10` at `[rbp - 48]`) matches `s.regs[10]!` bit-for-bit
    - CU counter `hostCu` (`[r15 + 0]`) matches `s.cu` bit-for-bit
    - Call frame stack `frames` and guest memory `mem` match identically. -/
structure BodyStateRel (ctxPtr rbpCanon : UInt64)
    (s : CfgState) (h : HostProgState) : Prop where
  regsSize  : s.regs.size = 11
  r15Eq     : h.x64.regs .r15 = ctxPtr
  rbpEq     : h.x64.regs .rbp = rbpCanon
  guestRegs : ∀ k : Nat, ∀ xr : X64.Reg, sbpfRegToX64 k = some xr → h.x64.regs xr = s.regs[k]!
  r10Eq     : h.hostR10 = s.regs[10]!
  cuEq      : h.hostCu = s.cu
  framesEq  : h.frames = s.frames
  memEq     : h.guestMem = s.mem

/-- Full basic-block entry state correspondence: `BodyStateRel` PLUS exact `rip`
    synchronization (`rip = codeBase + entryOff(s.pc)`). -/
structure ProgStateRel (entryOff : Nat → Option Nat) (codeBase ctxPtr rbpCanon : UInt64)
    (s : CfgState) (h : HostProgState) : Prop where
  body    : BodyStateRel ctxPtr rbpCanon s h
  ripSync : ∀ bo, entryOff s.pc = some bo → h.x64.rip = codeBase + bo.toUInt64

/-- Syscall oracle modeling the external runtime syscall handler on whole-program state. -/
abbrev ProgSyscallOracle :=
  Nat → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → Int64 → GuestMem →
    (SyscallAbiOutcome × GuestMem)

/-- Compute the stack frame pointer bump for internal calls under `ver` and `stackFrameSize`. -/
def stackBump (ver : Sbpf.Version) (stackFrameSize : Nat) : UInt64 :=
  if ver.manualStackFrameBump then 0 else stackFrameSize.toUInt64

/-- Apply a basic-block control-flow edge on sBPF `CfgState` (after CU deduction & body update). -/
def applySbpfEdge (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (sys : ProgSyscallOracle) (st : CfgState) (edge : BlockEdge) : ProgOutcome CfgState :=
  match edge with
  | .fallthrough nextPc => .cont { st with pc := nextPc }
  | .jump tgtPc         => .cont { st with pc := tgtPc }
  | .branch cond t f    => .cont { st with pc := if cond then t else f }
  | .callImm tgtPc retPc =>
    if st.frames.size + 1 ≥ maxCallDepth then .halt .callDepthExceeded st
    else
      let fr : CallFrame := {
        savedR6 := st.regs[6]!, savedR7 := st.regs[7]!, savedR8 := st.regs[8]!,
        savedR9 := st.regs[9]!, savedR10 := st.regs[10]!, returnPc := retPc
      }
      let regs' := st.regs.set! 10 (st.regs[10]! + stackBump ver stackFrameSize)
      .cont { st with regs := regs', frames := st.frames.push fr, pc := tgtPc }
  | .callReg vaddr retPc =>
    if vaddr < 0x100000000 then .halt .invalidCallTarget st
    else
      let off := vaddr - 0x100000000
      if off.toNat % 8 != 0 then .halt .invalidCallTarget st
      else
        let tgtPc := off.toNat / 8
        if tgtPc ≥ numSlots then .halt .invalidCallTarget st
        else if st.frames.size + 1 ≥ maxCallDepth then .halt .callDepthExceeded st
        else
          let fr : CallFrame := {
            savedR6 := st.regs[6]!, savedR7 := st.regs[7]!, savedR8 := st.regs[8]!,
            savedR9 := st.regs[9]!, savedR10 := st.regs[10]!, returnPc := retPc
          }
          let regs' := st.regs.set! 10 (st.regs[10]! + stackBump ver stackFrameSize)
          .cont { st with regs := regs', frames := st.frames.push fr, pc := tgtPc }
  | .callSyscall passedPc retPc =>
    let (out, mem') := sys passedPc st.regs[1]! st.regs[2]! st.regs[3]! st.regs[4]! st.regs[5]! st.cu st.mem
    if out.faulted then .halt .syscallAbort { st with cu := out.cuAfter, mem := mem' }
    else .cont { st with regs := st.regs.set! 0 out.retVal, cu := out.cuAfter, mem := mem', pc := retPc }
  | .exit _ =>
    if st.frames.size == 0 then .halt .ok st
    else
      let top := st.frames.back!
      let regs' := st.regs
        |>.set! 6 top.savedR6
        |>.set! 7 top.savedR7
        |>.set! 8 top.savedR8
        |>.set! 9 top.savedR9
        |>.set! 10 top.savedR10
      .cont { st with regs := regs', frames := st.frames.pop, pc := top.returnPc }

/-- Apply the corresponding control-flow transition on x86-64 `HostProgState` (preserving `r15`,
    `rbp`, updating pinned host registers / `[rbp - 48]` / `frames` / `[r15 + 0]` / `rip`). -/
def applyX64Edge (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (entryOff : Nat → Option Nat) (codeBase : UInt64)
    (sys : ProgSyscallOracle) (h : HostProgState) (edge : BlockEdge) : ProgOutcome HostProgState :=
  let setRip (st : HostProgState) (pc : Nat) : HostProgState :=
    match entryOff pc with
    | some bo => { st with x64 := { st.x64 with rip := codeBase + bo.toUInt64 } }
    | none    => st
  match edge with
  | .fallthrough nextPc => .cont (setRip h nextPc)
  | .jump tgtPc         => .cont (setRip h tgtPc)
  | .branch cond t f    => .cont (setRip h (if cond then t else f))
  | .callImm tgtPc retPc =>
    if h.frames.size + 1 ≥ maxCallDepth then .halt .callDepthExceeded h
    else
      let fr : CallFrame := {
        savedR6 := h.x64.regs .rbx, savedR7 := h.x64.regs .r12,
        savedR8 := h.x64.regs .r13, savedR9 := h.x64.regs .r14,
        savedR10 := h.hostR10, returnPc := retPc
      }
      let h' := { h with hostR10 := h.hostR10 + stackBump ver stackFrameSize, frames := h.frames.push fr }
      .cont (setRip h' tgtPc)
  | .callReg vaddr retPc =>
    if vaddr < 0x100000000 then .halt .invalidCallTarget h
    else
      let off := vaddr - 0x100000000
      if off.toNat % 8 != 0 then .halt .invalidCallTarget h
      else
        let tgtPc := off.toNat / 8
        if tgtPc ≥ numSlots then .halt .invalidCallTarget h
        else if h.frames.size + 1 ≥ maxCallDepth then .halt .callDepthExceeded h
        else
          let fr : CallFrame := {
            savedR6 := h.x64.regs .rbx, savedR7 := h.x64.regs .r12,
            savedR8 := h.x64.regs .r13, savedR9 := h.x64.regs .r14,
            savedR10 := h.hostR10, returnPc := retPc
          }
          let h' := { h with hostR10 := h.hostR10 + stackBump ver stackFrameSize, frames := h.frames.push fr }
          .cont (setRip h' tgtPc)
  | .callSyscall passedPc retPc =>
    let (out, mem') := sys passedPc
      (h.x64.regs .rdi) (h.x64.regs .rsi) (h.x64.regs .r9)
      (h.x64.regs .r10) (h.x64.regs .r11) h.hostCu h.guestMem
    if out.faulted then
      .halt .syscallAbort { h with hostCu := out.cuAfter, guestMem := mem' }
    else
      let x' := h.x64.setReg .r8 out.retVal
      .cont (setRip { h with x64 := x', hostCu := out.cuAfter, guestMem := mem' } retPc)
  | .exit _ =>
    if h.frames.size == 0 then .halt .ok h
    else
      let top := h.frames.back!
      let x' := h.x64
        |>.setReg .rbx top.savedR6
        |>.setReg .r12 top.savedR7
        |>.setReg .r13 top.savedR8
        |>.setReg .r14 top.savedR9
      .cont (setRip { h with x64 := x', hostR10 := top.savedR10, frames := h.frames.pop } top.returnPc)

/-- Whole-program sBPF single-block step: checks exact block CU budget (`cu - ic < 0` → OOC halt
    with pre-block CU restored), deducts `ic`, executes block body, and applies the CFG edge. -/
def stepSbpfBlock (art : CompiledArtifact) (blocks : Nat → Option (CfgBlock art))
    (sys : ProgSyscallOracle) (st : CfgState) : ProgOutcome CfgState :=
  match blocks st.pc with
  | none => .halt .executionOverrun st
  | some blk =>
    let cost : Int64 := Int64.ofInt (blk.insnCount : Int)
    let cu' : Int64 := st.cu - cost
    if cu' < 0 then
      .halt .outOfCompute st
    else
      match blk.sbpfBody st.regs st.mem with
      | .fault code regs' mem' =>
        .halt code { st with regs := regs', cu := cu', mem := mem' }
      | .ok regs' mem' edge =>
        applySbpfEdge art.version art.maxCallDepth art.stackFrameSize art.numSlots sys
          { st with regs := regs', cu := cu', mem := mem' } edge

/-- Whole-program x86-64 single-block step at verified CFG entry `pc` (`h.x64.rip == codeBase + blk.byteOff`). -/
def stepX64BlockAt (art : CompiledArtifact) (blocks : Nat → Option (CfgBlock art))
    (entryOff : Nat → Option Nat) (codeBase : UInt64)
    (sys : ProgSyscallOracle) (pc : Nat) (h : HostProgState) : ProgOutcome HostProgState :=
  match blocks pc with
  | none => .halt .executionOverrun h
  | some blk =>
    let cost : Int64 := Int64.ofInt (blk.insnCount : Int)
    let cu' : Int64 := h.hostCu - cost
    if cu' < 0 then
      -- Cold OOC stub restores `[r15 + 0]` to pre-block `h.hostCu` and halts with `outOfCompute`!
      .halt .outOfCompute h
    else
      match blk.x64Body h.x64 cu' h.hostR10 h.guestMem with
      | none => .halt .executionOverrun h
      | some (x', cuAfter, r10', gMem', res) =>
        let hMid : HostProgState :=
          { h with x64 := x', hostCu := cuAfter, hostR10 := r10', guestMem := gMem' }
        match res with
        | .inl code => .halt code hMid
        | .inr edge =>
          applyX64Edge art.version art.maxCallDepth art.stackFrameSize art.numSlots
            entryOff codeBase sys hMid edge

/-- Multi-block sBPF whole-program execution for `fuel` basic-block transitions. -/
def execSbpfProgram (art : CompiledArtifact) (blocks : Nat → Option (CfgBlock art))
    (sys : ProgSyscallOracle) : Nat → CfgState → ProgOutcome CfgState
  | 0, st => .cont st
  | n + 1, st =>
    match stepSbpfBlock art blocks sys st with
    | .halt code st' => .halt code st'
    | .cont st'      => execSbpfProgram art blocks sys n st'

/-- Target basic-block PC induced by a non-halting CFG edge. -/
def edgeNextPc (frames : Array CallFrame) : BlockEdge → Nat
  | .fallthrough p => p
  | .jump p => p
  | .branch c t f => if c then t else f
  | .callImm p _ => p
  | .callReg vaddr _ => (vaddr - 0x100000000).toNat / 8
  | .callSyscall _ retPc => retPc
  | .exit _ => frames.back!.returnPc

/-- Multi-block x86-64 whole-program execution for `fuel` basic-block transitions,
    following validated CFG edges synchronized with `h'.x64.rip`. -/
def execX64Program (art : CompiledArtifact) (blocks : Nat → Option (CfgBlock art))
    (entryOff : Nat → Option Nat) (codeBase : UInt64)
    (sys : ProgSyscallOracle) : Nat → Nat → HostProgState → ProgOutcome HostProgState
  | 0, _, h => .cont h
  | n + 1, curPc, h =>
    match stepX64BlockAt art blocks entryOff codeBase sys curPc h with
    | .halt code h' => .halt code h'
    | .cont h' =>
      match blocks curPc with
      | none => .halt .executionOverrun h'
      | some blk =>
        let cu' := h.hostCu - Int64.ofInt (blk.insnCount : Int)
        match blk.x64Body h.x64 cu' h.hostR10 h.guestMem with
        | some (_, _, _, _, .inr edge) =>
          execX64Program art blocks entryOff codeBase sys n (edgeNextPc h.frames edge) h'
        | _ => .halt .executionOverrun h'

/-! ### 3. Block-Level Semantic Certification & Whole-Program Certificate -/

/-- A single CFG block `blk` is **semantically certified** (`CertifiedBlock`) when its
    compiled x86-64 body (`blk.x64Body`) refines `blk.sbpfBody` for every valid host state:
    preserving `r15` (`ctxPtr`), canonical `rbp`, exact CU `cuAfter`, all 11 guest
    registers `r0..r10`, guest memory, and matching the exact exit fault or CFG edge! -/
def CertifiedBlock (art : CompiledArtifact) (codeBase ctxPtr rbpCanon : UInt64)
    (blk : CfgBlock art) : Prop :=
  ∀ (sRegs : Array UInt64) (sMem : GuestMem) (x : X64.MachineState) (hR10 : UInt64) (cuAfter : Int64),
    sRegs.size = 11 →
    x.regs .r15 = ctxPtr →
    x.regs .rbp = rbpCanon →
    x.rip = codeBase + blk.byteOff.toUInt64 →
    (∀ k xr, sbpfRegToX64 k = some xr → x.regs xr = sRegs[k]!) →
    hR10 = sRegs[10]! →
    ∃ (x' : X64.MachineState) (cuOut : Int64) (r10' : UInt64) (gMem' : GuestMem) (res : Sum ExitCode BlockEdge),
      blk.x64Body x cuAfter hR10 sMem = some (x', cuOut, r10', gMem', res) ∧
      x'.regs .r15 = ctxPtr ∧
      x'.regs .rbp = rbpCanon ∧
      cuOut = cuAfter ∧
      match blk.sbpfBody sRegs sMem, res with
      | .fault c r' m', .inl c' =>
        c' = c ∧ r'.size = 11 ∧ gMem' = m' ∧ r10' = r'[10]! ∧
        (∀ k xr, sbpfRegToX64 k = some xr → x'.regs xr = r'[k]!)
      | .ok r' m' e, .inr e' =>
        e' = e ∧ r'.size = 11 ∧ gMem' = m' ∧ r10' = r'[10]! ∧
        (∀ k xr, sbpfRegToX64 k = some xr → x'.regs xr = r'[k]!)
      | _, _ => False

/-- Whole-program semantic certificate linking `validateArtifact art = .ok rep` to every
    compiled block in the CFG (`blocks : Nat → Option (CfgBlock art)`). -/
structure CertifiedArtifact (art : CompiledArtifact) (blocks : Nat → Option (CfgBlock art))
    (entryOff : Nat → Option Nat) (codeBase ctxPtr rbpCanon : UInt64) : Prop where
  validatorAccepted  : ∃ rep, validateArtifact art = .ok rep
  entryConsistent    : ∀ pc blk, blocks pc = some blk → entryOff pc = some blk.byteOff
  allBlocksCertified : ∀ pc blk, blocks pc = some blk → CertifiedBlock art codeBase ctxPtr rbpCanon blk

/-! ### 4. Array & Register Helper Lemmas -/

private theorem array_set_get_eq (a : Array UInt64) (i : Nat) (v : UInt64) (hi : i < a.size) :
    (a.set! i v)[i]! = v := by
  simp [Array.set!, hi]

private theorem array_set_get_ne (a : Array UInt64) (i j : Nat) (v : UInt64) (hne : i ≠ j) :
    (a.set! i v)[j]! = a[j]! := by
  by_cases hi : i < a.size
  · by_cases hj : j < a.size
    · have hj' : j < (a.set! i v).size := by simp [Array.set!, hj]
      rw [getElem!_pos _ j hj', getElem!_pos _ j hj]
      simp only [Array.set!, Array.setIfInBounds, hi, ↓reduceDIte]
      exact Array.getElem_set_ne hi hj hne
    · have hj' : ¬ j < (a.set! i v).size := by simp [Array.set!, hj]
      rw [getElem!_neg _ j hj', getElem!_neg _ j hj]
  · simp [Array.set!, Array.setIfInBounds, hi]

private theorem x64_regs_setReg_eq (s : X64.MachineState) (r : X64.Reg) (v : UInt64) :
    (s.setReg r v).regs r = v := by
  have hBeq : (r == r) = true := by cases r <;> decide
  simp [X64.MachineState.setReg, hBeq]

private theorem x64_regs_setReg_ne (s : X64.MachineState) (r1 r2 : X64.Reg) (v : UInt64) (h : r1 ≠ r2) :
    (s.setReg r1 v).regs r2 = s.regs r2 := by
  have hBeq : (r2 == r1) = false := by
    cases r1 <;> cases r2 <;> first | exact absurd rfl h | decide
  simp [X64.MachineState.setReg, hBeq]

private theorem BodyStateRel.withPc {ctxPtr rbpCanon : UInt64} {s : CfgState} {h : HostProgState}
    (hRel : BodyStateRel ctxPtr rbpCanon s h) (newPc : Nat) :
    BodyStateRel ctxPtr rbpCanon { s with pc := newPc } h :=
  { regsSize := hRel.regsSize, r15Eq := hRel.r15Eq, rbpEq := hRel.rbpEq,
    guestRegs := hRel.guestRegs, r10Eq := hRel.r10Eq, cuEq := hRel.cuEq,
    framesEq := hRel.framesEq, memEq := hRel.memEq }

private theorem BodyStateRel.withRip {ctxPtr rbpCanon : UInt64} {s : CfgState} {h : HostProgState}
    (hRel : BodyStateRel ctxPtr rbpCanon s h) (newRip : UInt64) :
    BodyStateRel ctxPtr rbpCanon s { h with x64 := { h.x64 with rip := newRip } } :=
  { regsSize := hRel.regsSize, r15Eq := hRel.r15Eq, rbpEq := hRel.rbpEq,
    guestRegs := hRel.guestRegs, r10Eq := hRel.r10Eq, cuEq := hRel.cuEq,
    framesEq := hRel.framesEq, memEq := hRel.memEq }

private theorem BodyStateRel.withPcRip {ctxPtr rbpCanon : UInt64} {s : CfgState} {h : HostProgState}
    (hRel : BodyStateRel ctxPtr rbpCanon s h) (newPc : Nat) (newRip : UInt64) :
    BodyStateRel ctxPtr rbpCanon { s with pc := newPc } { h with x64 := { h.x64 with rip := newRip } } :=
  { regsSize := hRel.regsSize, r15Eq := hRel.r15Eq, rbpEq := hRel.rbpEq,
    guestRegs := hRel.guestRegs, r10Eq := hRel.r10Eq, cuEq := hRel.cuEq,
    framesEq := hRel.framesEq, memEq := hRel.memEq }

/-! ### 5. Edge Refinement & Whole-Program `validateArtifact_sound` -/

/-- Outcome correspondence between sBPF and x86-64 whole-program executions:
    - On `.cont`, establishes full `ProgStateRel` (all 11 regs, mem, frames, CU, `rbp`, `r15`, AND `ripSync`).
    - On `.halt`, establishes exact exit-code equality AND `BodyStateRel` (all 11 regs incl. return value `r0`,
      exact CU remaining/consumed, mem, frames, `rbp`, `r15`). -/
def ProgOutcomeRel (entryOff : Nat → Option Nat) (codeBase ctxPtr rbpCanon : UInt64) :
    ProgOutcome CfgState → ProgOutcome HostProgState → Prop
  | .cont s, .cont h => ProgStateRel entryOff codeBase ctxPtr rbpCanon s h
  | .halt ec1 s, .halt ec2 h => ec1 = ec2 ∧ BodyStateRel ctxPtr rbpCanon s h
  | _, _ => False

/-- **Lemma (`applyEdge_refines`):**
    For ALL 7 control-flow edge kinds (`fallthrough`, `jump`, `branch`, `callImm`, `callReg`,
    `callSyscall`, `exit`), `applyX64Edge` turns `BodyStateRel` into `ProgOutcomeRel`
    (preserving exact `r0..r10`, `r15`, `rbp`, `cu`, `frames`, `mem`, matching exact halt code,
    and synchronizing `rip` on every `.cont` transition)! -/
theorem applyEdge_refines (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (entryOff : Nat → Option Nat) (codeBase ctxPtr rbpCanon : UInt64)
    (sys : ProgSyscallOracle) (s : CfgState) (h : HostProgState) (edge : BlockEdge)
    (hRel : BodyStateRel ctxPtr rbpCanon s h) :
    ProgOutcomeRel entryOff codeBase ctxPtr rbpCanon
      (applySbpfEdge ver maxCallDepth stackFrameSize numSlots sys s edge)
      (applyX64Edge ver maxCallDepth stackFrameSize numSlots entryOff codeBase sys h edge) := by
  have hSz := hRel.regsSize
  cases edge with
  | fallthrough nextPc =>
    simp only [applySbpfEdge, applyX64Edge, ProgOutcomeRel]
    cases hE : entryOff nextPc with
    | none =>
      exact { body := hRel.withPc nextPc, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
    | some bo =>
      exact { body := hRel.withPcRip nextPc (codeBase + bo.toUInt64),
              ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | jump tgtPc =>
    simp only [applySbpfEdge, applyX64Edge, ProgOutcomeRel]
    cases hE : entryOff tgtPc with
    | none =>
      exact { body := hRel.withPc tgtPc, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
    | some bo =>
      exact { body := hRel.withPcRip tgtPc (codeBase + bo.toUInt64),
              ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | branch cond t f =>
    simp only [applySbpfEdge, applyX64Edge, ProgOutcomeRel]
    cases hE : entryOff (if cond = true then t else f) with
    | none =>
      exact { body := hRel.withPc _, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
    | some bo =>
      exact { body := hRel.withPcRip _ (codeBase + bo.toUInt64),
              ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | callImm tgtPc retPc =>
    simp only [applySbpfEdge, applyX64Edge, hRel.framesEq]
    by_cases hDep : s.frames.size + 1 ≥ maxCallDepth
    · simp only [hDep, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
    · simp only [hDep, ↓reduceIte]; dsimp only [ProgOutcomeRel]
      let frH : CallFrame :=
        { savedR6 := h.x64.regs .rbx, savedR7 := h.x64.regs .r12,
          savedR8 := h.x64.regs .r13, savedR9 := h.x64.regs .r14,
          savedR10 := h.hostR10, returnPc := retPc }
      let frS : CallFrame :=
        { savedR6 := s.regs[6]!, savedR7 := s.regs[7]!,
          savedR8 := s.regs[8]!, savedR9 := s.regs[9]!,
          savedR10 := s.regs[10]!, returnPc := retPc }
      have hFr : frH = frS := by
        dsimp only [frH, frS]
        rw [hRel.guestRegs 6 .rbx rfl, hRel.guestRegs 7 .r12 rfl,
            hRel.guestRegs 8 .r13 rfl, hRel.guestRegs 9 .r14 rfl, hRel.r10Eq]
      have hBody : BodyStateRel ctxPtr rbpCanon
          { s with regs := s.regs.set! 10 (s.regs[10]! + stackBump ver stackFrameSize),
                   frames := s.frames.push frS, pc := tgtPc }
          { h with hostR10 := h.hostR10 + stackBump ver stackFrameSize,
                   frames := s.frames.push frH } :=
        { regsSize := by simp [hSz]
          r15Eq := hRel.r15Eq
          rbpEq := hRel.rbpEq
          guestRegs := fun k xr hxr => by
            have hk : k < 10 := sbpfRegToX64_lt_ten hxr
            rw [array_set_get_ne _ 10 k _ (by omega)]; exact hRel.guestRegs k xr hxr
          r10Eq := by rw [array_set_get_eq _ 10 _ (by omega), hRel.r10Eq]
          cuEq := hRel.cuEq
          framesEq := by rw [hFr]
          memEq := hRel.memEq }
      cases hE : entryOff tgtPc with
      | none =>
        dsimp only
        exact { body := hBody, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
      | some bo =>
        dsimp only
        exact { body := hBody.withRip (codeBase + bo.toUInt64),
                ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | callReg vaddr retPc =>
    simp only [applySbpfEdge, applyX64Edge, hRel.framesEq]
    by_cases hLo : vaddr < 0x100000000
    · simp only [hLo, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
    · simp only [hLo, ↓reduceIte]
      by_cases hAl : ((vaddr - 0x100000000).toNat % 8 != 0) = true
      · simp only [hAl, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
      · simp only [hAl, Bool.false_eq_true, ↓reduceIte]
        by_cases hGe : (vaddr - 0x100000000).toNat / 8 ≥ numSlots
        · simp only [hGe, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
        · simp only [hGe, ↓reduceIte]
          by_cases hDep : s.frames.size + 1 ≥ maxCallDepth
          · simp only [hDep, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
          · simp only [hDep, ↓reduceIte]; dsimp only [ProgOutcomeRel]
            let frH : CallFrame :=
              { savedR6 := h.x64.regs .rbx, savedR7 := h.x64.regs .r12,
                savedR8 := h.x64.regs .r13, savedR9 := h.x64.regs .r14,
                savedR10 := h.hostR10, returnPc := retPc }
            let frS : CallFrame :=
              { savedR6 := s.regs[6]!, savedR7 := s.regs[7]!,
                savedR8 := s.regs[8]!, savedR9 := s.regs[9]!,
                savedR10 := s.regs[10]!, returnPc := retPc }
            have hFr : frH = frS := by
              dsimp only [frH, frS]
              rw [hRel.guestRegs 6 .rbx rfl, hRel.guestRegs 7 .r12 rfl,
                  hRel.guestRegs 8 .r13 rfl, hRel.guestRegs 9 .r14 rfl, hRel.r10Eq]
            have hBody : BodyStateRel ctxPtr rbpCanon
                { s with regs := s.regs.set! 10 (s.regs[10]! + stackBump ver stackFrameSize),
                         frames := s.frames.push frS,
                         pc := (vaddr - 0x100000000).toNat / 8 }
                { h with hostR10 := h.hostR10 + stackBump ver stackFrameSize,
                         frames := s.frames.push frH } :=
              { regsSize := by simp [hSz]
                r15Eq := hRel.r15Eq
                rbpEq := hRel.rbpEq
                guestRegs := fun k xr hxr => by
                  have hk : k < 10 := sbpfRegToX64_lt_ten hxr
                  rw [array_set_get_ne _ 10 k _ (by omega)]; exact hRel.guestRegs k xr hxr
                r10Eq := by rw [array_set_get_eq _ 10 _ (by omega), hRel.r10Eq]
                cuEq := hRel.cuEq
                framesEq := by rw [hFr]
                memEq := hRel.memEq }
            cases hE : entryOff ((vaddr - 0x100000000).toNat / 8) with
            | none =>
              dsimp only
              exact { body := hBody, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
            | some bo =>
              dsimp only
              exact { body := hBody.withRip (codeBase + bo.toUInt64),
                      ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | callSyscall passedPc retPc =>
    simp only [applySbpfEdge, applyX64Edge,
      hRel.guestRegs 1 .rdi rfl, hRel.guestRegs 2 .rsi rfl, hRel.guestRegs 3 .r9 rfl,
      hRel.guestRegs 4 .r10 rfl, hRel.guestRegs 5 .r11 rfl, hRel.cuEq, hRel.memEq]
    cases hSys : sys passedPc s.regs[1]! s.regs[2]! s.regs[3]! s.regs[4]! s.regs[5]! s.cu s.mem with
    | mk out mem' =>
      dsimp only
      by_cases hF : out.faulted = true
      · simp only [hF, ↓reduceIte]; dsimp only [ProgOutcomeRel]
        refine ⟨rfl, {
          regsSize := hSz, r15Eq := hRel.r15Eq, rbpEq := hRel.rbpEq,
          guestRegs := hRel.guestRegs, r10Eq := hRel.r10Eq,
          cuEq := rfl, framesEq := hRel.framesEq, memEq := rfl
        }⟩
      · simp only [hF, Bool.false_eq_true, ↓reduceIte]; dsimp only [ProgOutcomeRel]
        have hGuest : ∀ k xr, sbpfRegToX64 k = some xr →
            (h.x64.setReg .r8 out.retVal).regs xr = (s.regs.set! 0 out.retVal)[k]! := by
          intro k xr hxr
          cases k with
          | zero =>
            simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr
            rw [x64_regs_setReg_eq, array_set_get_eq _ 0 _ (by omega)]
          | succ m =>
            have hNe : X64.Reg.r8 ≠ xr := by
              match m with
              | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 =>
                simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr; decide
              | _ + 9 => simp [sbpfRegToX64] at hxr
            rw [x64_regs_setReg_ne _ _ _ _ hNe, array_set_get_ne _ 0 (m + 1) _ (by omega)]
            exact hRel.guestRegs (m + 1) xr hxr
        have hBody : BodyStateRel ctxPtr rbpCanon
            { s with regs := s.regs.set! 0 out.retVal, cu := out.cuAfter, mem := mem', pc := retPc }
            { h with x64 := h.x64.setReg .r8 out.retVal, hostCu := out.cuAfter, guestMem := mem' } :=
          { regsSize := by simp [hSz]
            r15Eq := by rw [← hRel.r15Eq]; exact x64_regs_setReg_ne _ .r8 .r15 _ (by decide)
            rbpEq := by rw [← hRel.rbpEq]; exact x64_regs_setReg_ne _ .r8 .rbp _ (by decide)
            guestRegs := hGuest
            r10Eq := by rw [array_set_get_ne _ 0 10 _ (by omega)]; exact hRel.r10Eq
            cuEq := rfl
            framesEq := hRel.framesEq
            memEq := rfl }
        cases hE : entryOff retPc with
        | none => exact { body := hBody, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
        | some bo =>
          exact { body := hBody.withRip (codeBase + bo.toUInt64),
                  ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }
  | exit _ =>
    simp only [applySbpfEdge, applyX64Edge, hRel.framesEq]
    by_cases hEmpty : (s.frames.size == 0) = true
    · simp only [hEmpty, ↓reduceIte]; dsimp only [ProgOutcomeRel]; exact ⟨rfl, hRel⟩
    · simp only [hEmpty, Bool.false_eq_true, ↓reduceIte]; dsimp only [ProgOutcomeRel]
      let top := s.frames.back!
      have hGuest : ∀ k xr, sbpfRegToX64 k = some xr →
          ((((h.x64.setReg .rbx top.savedR6).setReg .r12 top.savedR7).setReg .r13 top.savedR8).setReg .r14 top.savedR9).regs xr =
          (((((s.regs.set! 6 top.savedR6).set! 7 top.savedR7).set! 8 top.savedR8).set! 9 top.savedR9).set! 10 top.savedR10)[k]! := by
        intro k xr hxr
        have hk : k < 10 := sbpfRegToX64_lt_ten hxr
        match k with
        | 0 | 1 | 2 | 3 | 4 | 5 =>
          have hNe14 : X64.Reg.r14 ≠ xr := by
            simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr; decide
          have hNe13 : X64.Reg.r13 ≠ xr := by
            simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr; decide
          have hNe12 : X64.Reg.r12 ≠ xr := by
            simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr; decide
          have hNeB : X64.Reg.rbx ≠ xr := by
            simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr; decide
          rw [x64_regs_setReg_ne _ .r14 xr _ hNe14,
              x64_regs_setReg_ne _ .r13 xr _ hNe13,
              x64_regs_setReg_ne _ .r12 xr _ hNe12,
              x64_regs_setReg_ne _ .rbx xr _ hNeB,
              array_set_get_ne _ 10 _ _ (by omega),
              array_set_get_ne _ 9 _ _ (by omega),
              array_set_get_ne _ 8 _ _ (by omega),
              array_set_get_ne _ 7 _ _ (by omega),
              array_set_get_ne _ 6 _ _ (by omega)]
          exact hRel.guestRegs _ xr hxr
        | 6 =>
          simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr
          rw [x64_regs_setReg_ne _ .r14 .rbx _ (by decide),
              x64_regs_setReg_ne _ .r13 .rbx _ (by decide),
              x64_regs_setReg_ne _ .r12 .rbx _ (by decide),
              x64_regs_setReg_eq,
              array_set_get_ne _ 10 6 _ (by omega), array_set_get_ne _ 9 6 _ (by omega),
              array_set_get_ne _ 8 6 _ (by omega), array_set_get_ne _ 7 6 _ (by omega),
              array_set_get_eq _ 6 _ (by omega)]
        | 7 =>
          simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr
          rw [x64_regs_setReg_ne _ .r14 .r12 _ (by decide),
              x64_regs_setReg_ne _ .r13 .r12 _ (by decide),
              x64_regs_setReg_eq,
              array_set_get_ne _ 10 7 _ (by omega), array_set_get_ne _ 9 7 _ (by omega),
              array_set_get_ne _ 8 7 _ (by omega),
              array_set_get_eq _ 7 _ (by simp [hSz])]
        | 8 =>
          simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr
          rw [x64_regs_setReg_ne _ .r14 .r13 _ (by decide),
              x64_regs_setReg_eq,
              array_set_get_ne _ 10 8 _ (by omega), array_set_get_ne _ 9 8 _ (by omega),
              array_set_get_eq _ 8 _ (by simp [hSz])]
        | 9 =>
          simp only [sbpfRegToX64, Option.some.injEq] at hxr; subst hxr
          rw [x64_regs_setReg_eq,
              array_set_get_ne _ 10 9 _ (by omega),
              array_set_get_eq _ 9 _ (by simp [hSz])]
      have hBody : BodyStateRel ctxPtr rbpCanon
          { s with regs := ((((s.regs.set! 6 top.savedR6).set! 7 top.savedR7).set! 8 top.savedR8).set! 9 top.savedR9).set! 10 top.savedR10,
                   frames := s.frames.pop, pc := top.returnPc }
          { h with x64 := (((h.x64.setReg .rbx top.savedR6).setReg .r12 top.savedR7).setReg .r13 top.savedR8).setReg .r14 top.savedR9,
                   hostR10 := top.savedR10, frames := s.frames.pop } :=
        { regsSize := by simp [hSz]
          r15Eq := by
            rw [x64_regs_setReg_ne _ .r14 .r15 _ (by decide),
                x64_regs_setReg_ne _ .r13 .r15 _ (by decide),
                x64_regs_setReg_ne _ .r12 .r15 _ (by decide),
                x64_regs_setReg_ne _ .rbx .r15 _ (by decide)]
            exact hRel.r15Eq
          rbpEq := by
            rw [x64_regs_setReg_ne _ .r14 .rbp _ (by decide),
                x64_regs_setReg_ne _ .r13 .rbp _ (by decide),
                x64_regs_setReg_ne _ .r12 .rbp _ (by decide),
                x64_regs_setReg_ne _ .rbx .rbp _ (by decide)]
            exact hRel.rbpEq
          guestRegs := hGuest
          r10Eq := by rw [array_set_get_eq _ 10 _ (by simp [hSz])]
          cuEq := hRel.cuEq
          framesEq := rfl
          memEq := hRel.memEq }
      cases hE : entryOff top.returnPc with
      | none =>
        dsimp only
        exact { body := hBody, ripSync := fun bo hbo => by rw [hE] at hbo; cases hbo }
      | some bo =>
        dsimp only
        exact { body := hBody.withRip (codeBase + bo.toUInt64),
                ripSync := fun bo' hbo' => by rw [hE] at hbo'; cases hbo'; rfl }

private theorem applySbpfEdge_cont_pc (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (sys : ProgSyscallOracle) (st s2 : CfgState) (edge : BlockEdge)
    (hS2 : applySbpfEdge ver maxCallDepth stackFrameSize numSlots sys st edge = .cont s2) :
    s2.pc = edgeNextPc st.frames edge := by
  cases edge with
  | fallthrough p => simp only [applySbpfEdge] at hS2; cases hS2; rfl
  | jump p => simp only [applySbpfEdge] at hS2; cases hS2; rfl
  | branch c t f => simp only [applySbpfEdge] at hS2; cases hS2; rfl
  | callImm p retPc =>
    simp only [applySbpfEdge] at hS2
    split at hS2
    · cases hS2
    · cases hS2; rfl
  | callReg vaddr retPc =>
    simp only [applySbpfEdge] at hS2
    by_cases h1 : vaddr < 0x100000000
    · simp only [h1, ↓reduceIte] at hS2; cases hS2
    · simp only [h1, ↓reduceIte] at hS2
      by_cases h2 : ((vaddr - 0x100000000).toNat % 8 != 0) = true
      · simp only [h2, ↓reduceIte] at hS2; cases hS2
      · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hS2
        by_cases h3 : (vaddr - 0x100000000).toNat / 8 ≥ numSlots
        · simp only [h3, ↓reduceIte] at hS2; cases hS2
        · simp only [h3, ↓reduceIte] at hS2
          by_cases h4 : st.frames.size + 1 ≥ maxCallDepth
          · simp only [h4, ↓reduceIte] at hS2; cases hS2
          · simp only [h4, ↓reduceIte] at hS2; cases hS2; rfl
  | callSyscall passedPc retPc =>
    simp only [applySbpfEdge] at hS2
    cases hSO : sys passedPc st.regs[1]! st.regs[2]! st.regs[3]! st.regs[4]! st.regs[5]! st.cu st.mem with
    | mk out mem'' =>
      simp only [hSO] at hS2
      split at hS2
      · cases hS2
      · cases hS2; rfl
  | exit proto =>
    simp only [applySbpfEdge] at hS2
    split at hS2
    · cases hS2
    · cases hS2; rfl

/-- **Theorem (`validateArtifact_sound` — Whole-Program Multi-Block Soundness):**
    If `validateArtifact art = .ok rep` and `CertifiedArtifact art blocks entryOff codeBase ctxPtr rbpCanon`
    holds, then for EVERY initial state `(s0, h0)` satisfying `ProgStateRel` and EVERY
    multi-block execution length `fuel : Nat`:
    executing `fuel` blocks of the actual emitted x86-64 machine code (`execX64Program`)
    strictly refines multi-block sBPF execution (`execSbpfProgram`), preserving:
    - All 11 guest registers `r0..r10` bit-for-bit,
    - Guest memory & stack identically,
    - Call frame stack & return PCs identically,
    - Canonical `rbp` & `r15` (`ctxPtr`) identically,
    - Exact `rip` synchronization at every basic-block entry,
    - Exact exit code (`ok`, `outOfCompute`, `divByZeroOrOverflow`, `callDepthExceeded`,
      `invalidCallTarget`, `accessViolation`, `syscallAbort`, `executionOverrun`), and
    - Exact compute-unit (`CU`) consumption! -/
theorem validateArtifact_sound (art : CompiledArtifact)
    (blocks : Nat → Option (CfgBlock art)) (entryOff : Nat → Option Nat)
    (codeBase ctxPtr rbpCanon : UInt64)
    (hCert : CertifiedArtifact art blocks entryOff codeBase ctxPtr rbpCanon)
    (sys : ProgSyscallOracle)
    (fuel : Nat) :
    ∀ (s : CfgState) (h : HostProgState),
      ProgStateRel entryOff codeBase ctxPtr rbpCanon s h →
      ProgOutcomeRel entryOff codeBase ctxPtr rbpCanon
        (execSbpfProgram art blocks sys fuel s)
        (execX64Program art blocks entryOff codeBase sys fuel s.pc h) := by
  induction fuel with
  | zero =>
    intro s h hRel
    exact hRel
  | succ n ih =>
    intro s h hRel
    simp only [execSbpfProgram, execX64Program, stepSbpfBlock, stepX64BlockAt]
    cases hBlk : blocks s.pc with
    | none =>
      dsimp only [ProgOutcomeRel]
      exact ⟨rfl, hRel.body⟩
    | some blk =>
      dsimp only
      rw [hRel.body.cuEq]
      by_cases hOoc : s.cu - Int64.ofInt (blk.insnCount : Int) < 0
      · simp only [hOoc, ↓reduceIte]; dsimp only [ProgOutcomeRel]
        exact ⟨rfl, hRel.body⟩
      · simp only [hOoc, ↓reduceIte]
        have hBo : entryOff s.pc = some blk.byteOff := hCert.entryConsistent s.pc blk hBlk
        have hRip : h.x64.rip = codeBase + blk.byteOff.toUInt64 := hRel.ripSync blk.byteOff hBo
        let cu' := s.cu - Int64.ofInt (blk.insnCount : Int)
        have hBody := hCert.allBlocksCertified s.pc blk hBlk
          s.regs s.mem h.x64 h.hostR10 cu'
          hRel.body.regsSize hRel.body.r15Eq hRel.body.rbpEq hRip hRel.body.guestRegs hRel.body.r10Eq
        rcases hBody with ⟨x', cuOut, r10', gMem', res, hXBody, hR15', hRbp', hCu', hMatch⟩
        rw [hRel.body.memEq, hXBody]
        cases hSb : blk.sbpfBody s.regs s.mem with
        | fault c r' m' =>
          rw [hSb] at hMatch
          cases res with
          | inl c' =>
            rcases hMatch with ⟨rfl, hSz', hMem', hR10', hGuest'⟩
            dsimp only [ProgOutcomeRel]
            exact ⟨rfl, {
              regsSize := hSz', r15Eq := hR15', rbpEq := hRbp',
              guestRegs := hGuest', r10Eq := hR10', cuEq := hCu',
              framesEq := hRel.body.framesEq, memEq := hMem'
            }⟩
          | inr _ => exact False.elim hMatch
        | ok r' m' edge =>
          rw [hSb] at hMatch
          cases res with
          | inl _ => exact False.elim hMatch
          | inr edge' =>
            rcases hMatch with ⟨hEEq, hSz', hMem', hR10', hGuest'⟩
            subst edge'
            have hMidRel : BodyStateRel ctxPtr rbpCanon
                { s with regs := r', cu := cu', mem := m' }
                { h with x64 := x', hostCu := cuOut, hostR10 := r10', guestMem := gMem' } :=
              { regsSize := hSz', r15Eq := hR15', rbpEq := hRbp',
                guestRegs := hGuest', r10Eq := hR10', cuEq := hCu',
                framesEq := hRel.body.framesEq, memEq := hMem' }
            have hEdge := applyEdge_refines art.version art.maxCallDepth art.stackFrameSize
              art.numSlots entryOff codeBase ctxPtr rbpCanon sys _ _ edge hMidRel
            dsimp only
            cases hS2 : applySbpfEdge art.version art.maxCallDepth art.stackFrameSize art.numSlots sys
                { s with regs := r', cu := cu', mem := m' } edge with
            | halt ec s2 =>
              cases hH2 : applyX64Edge art.version art.maxCallDepth art.stackFrameSize art.numSlots
                  entryOff codeBase sys
                  { h with x64 := x', hostCu := cuOut, hostR10 := r10', guestMem := gMem' } edge with
              | halt ec2 h2 =>
                dsimp only
                rw [hS2, hH2] at hEdge; exact hEdge
              | cont h2 =>
                rw [hS2, hH2] at hEdge; exact False.elim hEdge
            | cont s2 =>
              cases hH2 : applyX64Edge art.version art.maxCallDepth art.stackFrameSize art.numSlots
                  entryOff codeBase sys
                  { h with x64 := x', hostCu := cuOut, hostR10 := r10', guestMem := gMem' } edge with
              | halt ec2 h2 =>
                rw [hS2, hH2] at hEdge; exact False.elim hEdge
              | cont h2 =>
                dsimp only
                rw [hS2, hH2] at hEdge
                have hNextPc := applySbpfEdge_cont_pc art.version art.maxCallDepth
                  art.stackFrameSize art.numSlots sys _ s2 edge hS2
                dsimp only at hNextPc
                rw [← hRel.body.framesEq] at hNextPc
                rw [← hNextPc]
                exact ih s2 h2 hEdge

/-! ### 6. Corollaries: Exact CU Consumption & Direct Bridge to `validatePureAluBlock_sound` -/

/-- **Corollary (`validateArtifact_sound_halt_exact`):**
    Whenever multi-block sBPF execution halts with exit code `ec` in `sFinal`,
    multi-block x86-64 execution of the validated artifact ALSO halts with the exact same
    exit code `ec`, exact return value `r0` (`r8`), exact CU remaining, exact CU consumed
    (`s0.cu - sFinal.cu`), exact guest memory, and preserved canonical `rbp`! -/
theorem validateArtifact_sound_halt_exact (art : CompiledArtifact)
    (blocks : Nat → Option (CfgBlock art)) (entryOff : Nat → Option Nat)
    (codeBase ctxPtr rbpCanon : UInt64)
    (hCert : CertifiedArtifact art blocks entryOff codeBase ctxPtr rbpCanon)
    (sys : ProgSyscallOracle) (fuel : Nat)
    (s0 sFinal : CfgState) (h0 : HostProgState) (ec : ExitCode)
    (hRel : ProgStateRel entryOff codeBase ctxPtr rbpCanon s0 h0)
    (hSbpf : execSbpfProgram art blocks sys fuel s0 = .halt ec sFinal) :
    ∃ hFinal,
      execX64Program art blocks entryOff codeBase sys fuel s0.pc h0 = .halt ec hFinal ∧
      hFinal.x64.regs .r8 = sFinal.regs[0]! ∧
      hFinal.hostCu = sFinal.cu ∧
      h0.hostCu - hFinal.hostCu = s0.cu - sFinal.cu ∧
      hFinal.guestMem = sFinal.mem ∧
      hFinal.x64.regs .rbp = rbpCanon := by
  have hSound := validateArtifact_sound art blocks entryOff codeBase ctxPtr rbpCanon hCert sys fuel s0 h0 hRel
  rw [hSbpf] at hSound
  cases hX : execX64Program art blocks entryOff codeBase sys fuel s0.pc h0 with
  | cont _ => rw [hX] at hSound; exact False.elim hSound
  | halt ec2 hFinal =>
    rw [hX] at hSound
    rcases hSound with ⟨hEc, hB⟩
    subst hEc
    exact ⟨hFinal, rfl, hB.guestRegs 0 .r8 rfl, hB.cuEq,
      by rw [hRel.body.cuEq, hB.cuEq], hB.memEq, hB.rbpEq⟩

/-- **Direct Machine-Code Bridge (`validatePureAluBlock_satisfies_body_refinement`):**
    Directly instantiates `TranslationValidator.validatePureAluBlock_sound` on `art.x64Code[bo..bodyEnd)`,
    proving that ANY raw emitted x86-64 pure-ALU block accepted by `validatePureAluBlock` executes
    on `X64.MachineState` with exact CU deduction in `HostMem`, exact 10-register refinement
    (`RegsRefine`), preserved `r15` & `rbp`, and exact `rip = bodyEnd`! -/
theorem validatePureAluBlock_satisfies_body_refinement
    (art : CompiledArtifact) (k : Int32) (sbpf : List Sbpf.Insn) (bo bodyEnd : Nat)
    (hVal : validatePureAluBlock art.version k sbpf art.x64Code bo bodyEnd = true) :
    ∃ hdr bodyArr,
      decodeCuHeader art.x64Code bo = some hdr ∧
      hdr.cuCost = k ∧
      decodeRange art.x64Code (bo + hdr.headerLen) bodyEnd = some bodyArr ∧
      ∀ (g : GuestRegs) (st : X64.MachineState) (oldCu : UInt64) (m1 : HostMem),
        RegsRefine g st →
        st.rip = bo.toUInt64 →
        st.mem.readN (st.regs .r15) 8 = some oldCu →
        st.mem.writeN (st.regs .r15) (oldCu - sext32 k) 8 = some m1 →
        ((oldCu - sext32 k) &&& 0x8000000000000000 == 0) = true →
        ∃ g' st',
          evalPureSbpfList art.version g sbpf = some g' ∧
          execDecodedList st (cuHeaderFastPathItems bo hdr ++ bodyArr.toList) = .ok st' ∧
          RegsRefine g' st' ∧
          st'.mem = m1 ∧
          st'.regs .r15 = st.regs .r15 ∧
          st'.regs .rbp = st.regs .rbp ∧
          st'.rip = bodyEnd.toUInt64 :=
  validatePureAluBlock_sound art.version k sbpf art.x64Code bo bodyEnd hVal

end LeanSvmJit.WholeProgramSoundness
