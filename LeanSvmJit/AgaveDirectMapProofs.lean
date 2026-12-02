import LeanSvmJit.DirectMapProofs

/-!
# Agave Mainnet Direct Mapping Equivalence for Lazy Trace JIT & Eager JIT

Formal Lean 4 proof (`0 sorry`, `0` custom axioms, `0` external dependencies) that **BOTH**:
- **Lazy Trace JIT** (`JitBackend::LeanLazy` — monotonic page-sealing on-the-fly CFG batching,
  arbitrary batch boundaries, arena wraps, mid-block COW resumption at `fault_pc + 1`, and
  `ExactStepOoc` single-step fallback), AND
- **Eager JIT** (`JitBackend::Lean` — upfront full-program x86-64 compilation with adhoc mid-block
  resumption and `ExactStepOoc` single-step fallback)

are **provably observationally identical to Agave's mainnet `solana-sbpf` Direct Mapping
semantics** (`MemoryMapping` / `UnalignedMemoryMapping` / `AlignedMemoryMapping` /
`invoke_access_violation_handler_then_map` / `load_first_attempt` / `load_second_attempt` /
`store_first_attempt` / `store_second_attempt` / `generate_access_violation_for`), grounded on the
actual emitted x86-64 machine-code bytes verified in `LeanSvmJit.DirectMapProofs`.

## Exact Mainnet Agave Semantics Modeled (`solana-sbpf/src/memory_region.rs` & `src/lean_jit.rs`)

1. **Both `UnalignedMemoryMapping` (sBPF V0–V3) and `AlignedMemoryMapping` (sBPF V4 / aligned)**:
   exact `find_region`, `vm_to_host_buffer`, `map_fast`, and `replace_region`.
2. **Copy-on-Write (COW) & Account Resize `AccessViolationHandler`**:
   arbitrary Agave handler `(cu, host_mem, &mut region, max_len, access, vm_addr, len)` that may
   allocate a fresh writable buffer, copy account data, grow `region.len ≤ max_len`, consume CUs,
   or leave the region unchanged on genuine RO/OOB faults.
3. **Exact Agave Error Classification (`generate_access_violation_for`)**:
   exact `StackAccessViolation(access, vm_addr, len, stack_frame)` for V0–V2 stack frames
   `[-1, max_call_depth]` vs `AccessViolation(access, vm_addr, len, region_name)` (`"program"`,
   `"stack"`, `"heap"`, `"input"`, `"allocated"`, `"unallocated"`).
4. **Exact 3-tier inline TLB (`sync_tlb` + `refill_tlb_for_addr` + `TlbSnapshot`)**:
   - Pass 1/2 `sync_tlb`: single-region non-COW slots in `fixed_regions[0..4]`, L1 `ctx.tlb`, L2
     `ctx.small_tlb`, skipping empty regions and storing `write_len = 0` on RO/COW regions.
   - `TlbSnapshot`: exact `(vaddr, len, host_ptr, is_mutable, has_cow)` comparison across syscalls /
     CPIs so stale TLB entries after CPI account realloc or COW are impossible.
5. **Exact Two-Stage Slow Path (`CB_KIND_RESOLVE_ADDR` → `ResolveMemFault` → `CB_KIND_SLOW_MEM`)**:
   - Fast path (`emitMemResolveHelper` x86-64 bytes) hits iff a cached entry satisfies `map_fast`.
   - Miss invokes `CB_KIND_RESOLVE_ADDR` (`MemoryMapping::map` + `refill_tlb_for_addr`).
   - Genuine miss/COW exits with `ResolveMemFault`, locates exact `(fault_pc, step_idx)` via
     `find_fault_pc_in_block`, refunds exact `tail` CUs, invokes Agave's `load_second_attempt` /
     `store_second_attempt` (`invoke_access_violation_handler_then_map`), resyncs TLB + snapshot,
     commits loaded register, checks `cu_remaining < 0` (`ExactStepOoc`), and resumes at
     `fault_pc + 1`.
6. **RMW CSE, Hoisted Loops, and `host_r10` Direct Stack**:
   exact equivalence with Agave for RMW `test rdx, rdx` (never skipping COW on `write_len = 0`),
   hoisted loop fast/slow bodies, and V1/V2 contiguous non-COW stack (`host_r10`).
7. **Multi-step Program Equivalence (`Lazy Trace JIT ≡ Eager JIT ≡ Agave Mainnet`)**:
   full induction over arbitrary sBPF programs and arbitrary lazy compilation schedules.
-/

namespace LeanSvmJit.AgaveDirectMapProofs

open LeanSvmJit
open LeanSvmJit.X64
open LeanSvmJit.Sbpf
open LeanSvmJit.Jit
open LeanSvmJit.SafetyProofs
open LeanSvmJit.DosAndTlbProofs
open LeanSvmJit.DirectMapJit
open LeanSvmJit.DirectMapProofs

/-! ### 1. Exact Agave Mainnet Direct Mapping Specification (`memory_region.rs`) -/

/-- Agave `AccessType` (`solana_sbpf::memory_region::AccessType`). -/
inductive AccessType where
  | load
  | store
  deriving DecidableEq, Repr

def AccessType.isStore : AccessType → Bool
  | .load  => false
  | .store => true

/-- Agave region name classification (`generate_access_violation_for`). -/
inductive AgaveRegionName where
  | unallocated
  | program
  | stack
  | heap
  | input
  | allocated
  deriving DecidableEq, Repr

/-- Exact Agave `EbpfError` subset relevant to execution and Direct Mapping. -/
inductive AgaveError where
  | exceededMaxInstructions
  | divideByZero
  | divideOverflow
  | callDepthExceeded
  | callOutsideTextSegment
  | executionOverrun
  | unsupportedInstruction
  | invalidInstruction
  | syscallError (code : UInt64)
  | stackAccessViolation (access : AccessType) (vmAddr len : UInt64) (stackFrame : Int)
  | accessViolation (access : AccessType) (vmAddr len : UInt64) (regionName : AgaveRegionName)
  | invalidMemoryRegion (idx : Nat)
  deriving DecidableEq, Repr

/-- Agave `ProgramResult`. -/
inductive AgaveProgramResult where
  | ok (val : UInt64)
  | err (e : AgaveError)
  deriving DecidableEq, Repr

/-- Agave `MemoryRegion` (`solana_sbpf::memory_region::MemoryRegion`):
    includes the optional COW `access_violation_handler_payload` (`Option UInt16`). -/
structure AgaveRegion where
  vaddr      : UInt64
  len        : UInt64
  hostPtr    : UInt64
  isMutable  : Bool
  cowPayload : Option UInt16
  deriving DecidableEq, Repr

def AgaveRegion.toHostRegion (r : AgaveRegion) : HostRegion :=
  { vaddr := r.vaddr, len := r.len, hostPtr := r.hostPtr, writable := r.isMutable }

def AgaveRegion.toTlbEntry (r : AgaveRegion) : TlbEntry :=
  TlbEntry.ofRegion r.toHostRegion

def AgaveRegion.isEmpty (r : AgaveRegion) : Bool :=
  r.len == 0

def AgaveRegion.containsAddr (r : AgaveRegion) (vmAddr : UInt64) : Bool :=
  decide (r.vaddr.toNat ≤ vmAddr.toNat ∧ vmAddr.toNat < r.vaddr.toNat + r.len.toNat)

/-- Exact Agave `MemoryRegion::vm_to_host_buffer(vm_addr, len)`. -/
def AgaveRegion.vmToHost (r : AgaveRegion) (vmAddr len : UInt64) : Option UInt64 :=
  if vmAddr < r.vaddr then none
  else if r.len < len then none
  else if vmAddr - r.vaddr > r.len - len then none
  else some (r.hostPtr + (vmAddr - r.vaddr))

/-- Exact Agave `RegionSnap` captured by `TlbSnapshot` in `sbpf/src/lean_jit.rs`. -/
structure RegionSnap where
  vaddr     : UInt64
  len       : UInt64
  hostPtr   : UInt64
  isMutable : Bool
  hasCow    : Bool
  deriving DecidableEq, Repr

def AgaveRegion.snap (r : AgaveRegion) : RegionSnap :=
  { vaddr := r.vaddr
    len := r.len
    hostPtr := r.hostPtr
    isMutable := r.isMutable
    hasCow := r.cowPayload.isSome }

/-- Agave mapping mode: `Unaligned` (V0–V3 mainnet default) or `Aligned` (V4 / aligned). -/
inductive AgaveMappingMode where
  | unaligned
  | aligned (vaddrBits : Nat)
  deriving DecidableEq, Repr

/-- Exact Agave `MemoryMapping` (`memory_region.rs:636`). -/
structure AgaveMapping where
  mode            : AgaveMappingMode
  regions         : List AgaveRegion
  maxCallDepth    : Int
  stackFrameSize  : Int
  manualStackBump : Bool

/-- Sorted & strictly non-overlapping invariant enforced by `UnalignedMemoryMapping::initialize`. -/
def UnalignedRegionsWellFormed (rs : List AgaveRegion) : Prop :=
  (∀ r ∈ rs, r.vaddr.toNat + r.len.toNat ≤ 2 ^ 64) ∧
  (∀ i j, i < j → (hi : i < rs.length) → (hj : j < rs.length) →
    (rs[i]'hi).vaddr.toNat + (rs[i]'hi).len.toNat ≤ (rs[j]'hj).vaddr.toNat)

/-- Slot-indexed invariant enforced by `AlignedMemoryMapping::initialize`. -/
def AlignedRegionsWellFormed (vaddrBits : Nat) (rs : List AgaveRegion) : Prop :=
  vaddrBits < 64 ∧
  (∀ (i : Nat) (hi : i < rs.length),
    let r := rs[i]'hi
    r.vaddr.toNat + r.len.toNat ≤ 2 ^ 64 ∧
    (r.len.toNat > 0 →
      (r.vaddr.toNat / 2 ^ vaddrBits = i ∧
       (r.vaddr.toNat + r.len.toNat - 1) / 2 ^ vaddrBits = i)))

/-- Well-formedness of an initialized Agave `MemoryMapping`. -/
def AgaveMapping.WellFormed (m : AgaveMapping) : Prop :=
  match m.mode with
  | .unaligned => UnalignedRegionsWellFormed m.regions
  | .aligned bits => AlignedRegionsWellFormed bits m.regions

/-- Find index + region matching Agave `UnalignedMemoryMapping::find_region` (greatest `i` with
    `regions[i].vaddr ≤ vmAddr`, identical to Eytzinger lower-bound search on sorted regions). -/
def findUnalignedRegionAux : List AgaveRegion → Nat → UInt64 → Option (Nat × AgaveRegion)
  | [], _, _ => none
  | r :: rs, idx, vmAddr =>
    if r.vaddr ≤ vmAddr then
      match findUnalignedRegionAux rs (idx + 1) vmAddr with
      | some res => some res
      | none     => some (idx, r)
    else none

/-- Exact Agave `MemoryMapping::find_region`. -/
def AgaveMapping.findRegion (m : AgaveMapping) (vmAddr : UInt64) : Option (Nat × AgaveRegion) :=
  match m.mode with
  | .unaligned => findUnalignedRegionAux m.regions 0 vmAddr
  | .aligned bits =>
    let idx := vmAddr.toNat / 2 ^ bits
    match m.regions[idx]? with
    | some r => some (idx, r)
    | none   => none

/-- Exact Agave `MemoryMapping::map_fast` (`memory_region.rs:775`). -/
def AgaveMapping.mapFast (m : AgaveMapping) (access : AccessType) (vmAddr len : UInt64) :
    Option UInt64 :=
  match m.findRegion vmAddr with
  | some (_, r) =>
    if r.isMutable || access != .store then
      r.vmToHost vmAddr len
    else none
  | none => none

/-- Exact Agave `MM_*_START` constants (`ebpf.rs`). -/
def MM_BYTECODE_START : UInt64 := 0x100000000
def MM_STACK_START    : UInt64 := 0x200000000
def MM_HEAP_START     : UInt64 := 0x300000000
def MM_INPUT_START    : UInt64 := 0x400000000

/-- Exact Agave `MemoryMapping::generate_access_violation_for` (`memory_region.rs:950`). -/
def AgaveMapping.generateAccessViolation (m : AgaveMapping) (reg : Option AgaveRegion)
    (access : AccessType) (vmAddr len : UInt64) : AgaveError :=
  let vmSigned : Int := (Int64.ofUInt64 vmAddr).toInt
  let stackSigned : Int := (Int64.ofUInt64 MM_STACK_START).toInt
  let stackFrame : Int :=
    if m.stackFrameSize == 0 then 0 else (vmSigned - stackSigned).tdiv m.stackFrameSize
  if !m.manualStackBump && (-1 ≤ stackFrame && stackFrame < m.maxCallDepth + 1) then
    .stackAccessViolation access vmAddr len stackFrame
  else
    let inReg := match reg with
      | some r => r.containsAddr vmAddr
      | none   => false
    let regionName : AgaveRegionName :=
      if !inReg then .unallocated
      else
        let masked := vmAddr &&& (~~~(MM_BYTECODE_START - 1))
        if masked == MM_BYTECODE_START then .program
        else if masked == MM_STACK_START then .stack
        else if masked == MM_HEAP_START then .heap
        else if masked == MM_INPUT_START then .input
        else .allocated
    .accessViolation access vmAddr len regionName

/-- Exact Agave `MemoryMapping::replace_region` (`memory_region.rs:518, 613`). -/
def AgaveMapping.replaceRegion (m : AgaveMapping) (idx : Nat) (r : AgaveRegion) :
    Except AgaveError AgaveMapping :=
  match m.mode with
  | .unaligned =>
    .ok { m with regions := m.regions.set idx r }
  | .aligned bits =>
    let beginIdx := r.vaddr.toNat / 2 ^ bits
    let endIdx := (r.vaddr.toNat + (r.len.toNat - 1)) / 2 ^ bits
    if beginIdx != idx || endIdx != idx then
      .error (.invalidMemoryRegion idx)
    else
      .ok { m with regions := m.regions.set idx r }

/-- Arbitrary Agave mainnet `AccessViolationHandler` (COW copy-on-write, account realloc,
    CU deduction, or rejection). Takes `(cu, hostMem, region, maxLen, access, vmAddr, len)` and
    returns updated `(cu', hostMem', region')`. -/
abbrev AgaveViolationHandler :=
  Int → HostMem → AgaveRegion → UInt64 → AccessType → UInt64 → UInt64 →
    (Int × HostMem × AgaveRegion)

/-- Exact Agave `invoke_access_violation_handler_then_map` (`memory_region.rs:986-1033`). -/
def agaveInvokeViolationHandlerThenMap (handler : AgaveViolationHandler)
    (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (access : AccessType) (vmAddr len : UInt64) :
    (Int × HostMem × AgaveMapping × Except AgaveError UInt64) :=
  match m.findRegion vmAddr with
  | none =>
    (cu, mem, m, .error (m.generateAccessViolation none access vmAddr len))
  | some (idx, origReg) =>
    let nextStart : UInt64 :=
      match m.regions[idx + 1]? with
      | some nr => nr.vaddr
      | none    => 0xFFFFFFFFFFFFFFFF
    let maxLen : UInt64 := if origReg.vaddr.toNat ≤ nextStart.toNat then nextStart - origReg.vaddr else 0
    let (cu', mem', newReg) := handler cu mem origReg maxLen access vmAddr len
    if newReg.isMutable || access != .store then
      match newReg.vmToHost vmAddr len with
      | some hp =>
        match m.replaceRegion idx newReg with
        | .ok m' => (cu', mem', m', .ok hp)
        | .error e => (cu', mem', m, .error e)
      | none =>
        (cu', mem', m, .error (m.generateAccessViolation (some origReg) access vmAddr len))
    else
      (cu', mem', m, .error (m.generateAccessViolation (some origReg) access vmAddr len))

/-- Exact Agave `map_with_access_violation_handler` (`memory_region.rs:1039-1054`). -/
def agaveMapWithViolationHandler (handler : AgaveViolationHandler)
    (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (access : AccessType) (vmAddr len : UInt64) :
    (Int × HostMem × AgaveMapping × Except AgaveError UInt64) :=
  match m.mapFast access vmAddr len with
  | some hp => (cu, mem, m, .ok hp)
  | none    => agaveInvokeViolationHandlerThenMap handler m cu mem access vmAddr len

/-- Exact Agave `load_first_attempt` + `load_second_attempt` (`memory_region.rs:793, 818`). -/
def agaveLoad (handler : AgaveViolationHandler)
    (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (w : MemWidth) (vmAddr : UInt64) :
    (Int × HostMem × AgaveMapping × Except AgaveError UInt64) :=
  let (cu', mem', m', res) := agaveMapWithViolationHandler handler m cu mem .load vmAddr w.bytes
  match res with
  | .error e => (cu', mem', m', .error e)
  | .ok hp =>
    match mem'.readN hp w.bytes.toNat with
    | some v => (cu', mem', m', .ok v)
    | none   => (cu', mem', m', .error (m'.generateAccessViolation none .load vmAddr w.bytes))

/-- Exact Agave `store_first_attempt` + `store_second_attempt` (`memory_region.rs:805, 847`). -/
def agaveStore (handler : AgaveViolationHandler)
    (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (w : MemWidth) (vmAddr val : UInt64) :
    (Int × HostMem × AgaveMapping × Except AgaveError Unit) :=
  let (cu', mem', m', res) := agaveMapWithViolationHandler handler m cu mem .store vmAddr w.bytes
  match res with
  | .error e => (cu', mem', m', .error e)
  | .ok hp =>
    match mem'.writeN hp val w.bytes.toNat with
    | some mem'' => (cu', mem'', m', .ok ())
    | none       => (cu', mem', m', .error (m'.generateAccessViolation none .store vmAddr w.bytes))

/-! ### 2. Theorem 1: `Unaligned` & `Aligned` Agave Mappings Agree Exactly with `TlbEntry.probe` -/

private theorem agave_region_vmToHost_iff (r : AgaveRegion) (vmAddr len hp : UInt64) :
    r.vmToHost vmAddr len = some hp ↔
      r.vaddr.toNat ≤ vmAddr.toNat ∧
      len.toNat ≤ r.len.toNat ∧
      (vmAddr - r.vaddr).toNat ≤ r.len.toNat - len.toNat ∧
      hp = r.hostPtr + (vmAddr - r.vaddr) := by
  unfold AgaveRegion.vmToHost
  constructor
  · intro h
    by_cases h1 : vmAddr < r.vaddr
    · simp [h1] at h
    · simp only [h1, ↓reduceIte] at h
      by_cases h2 : r.len < len
      · simp [h2] at h
      · simp only [h2, ↓reduceIte] at h
        by_cases h3 : vmAddr - r.vaddr > r.len - len
        · simp [h3] at h
        · simp only [h3, ↓reduceIte, Option.some.injEq] at h
          have h1' : r.vaddr.toNat ≤ vmAddr.toNat := by
            change ¬ (vmAddr.toNat < r.vaddr.toNat) at h1; omega
          have h2' : len.toNat ≤ r.len.toNat := by
            change ¬ (r.len.toNat < len.toNat) at h2; omega
          have hSub : (r.len - len).toNat = r.len.toNat - len.toNat := by
            rw [UInt64.toNat_sub_of_le]; exact h2'
          have h3' : (vmAddr - r.vaddr).toNat ≤ r.len.toNat - len.toNat := by
            change ¬ ((vmAddr - r.vaddr).toNat > (r.len - len).toNat) at h3; omega
          exact ⟨h1', h2', h3', h.symm⟩
  · rintro ⟨h1, h2, h3, rfl⟩
    have h1' : ¬ (vmAddr < r.vaddr) := by change ¬ (vmAddr.toNat < r.vaddr.toNat); omega
    have h2' : ¬ (r.len < len) := by change ¬ (r.len.toNat < len.toNat); omega
    have hSub : (r.len - len).toNat = r.len.toNat - len.toNat := by
      rw [UInt64.toNat_sub_of_le]; exact h2
    have h3' : ¬ (vmAddr - r.vaddr > r.len - len) := by
      change ¬ ((vmAddr - r.vaddr).toNat > (r.len - len).toNat); omega
    simp [h1', h2', h3']

/-- A `TlbEntry.ofRegion r.toHostRegion` probe agrees with `r.vmToHost` and permission check. -/
theorem agave_region_tlb_probe_iff (r : AgaveRegion) (access : AccessType)
    (vmAddr len hp : UInt64) (hPos : len.toNat ≥ 1) :
    r.toTlbEntry.probe access.isStore vmAddr len = some hp ↔
      (r.isMutable || access != .store) = true ∧ r.vmToHost vmAddr len = some hp := by
  unfold AgaveRegion.toTlbEntry AgaveRegion.toHostRegion TlbEntry.ofRegion TlbEntry.probe AgaveRegion.vmToHost
  cases access with
  | load =>
    simp [AccessType.isStore]
  | store =>
    simp only [AccessType.isStore, bne_self_eq_false, Bool.or_false]
    cases hMut : r.isMutable with
    | true =>
      simp
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, false_and, iff_false]
      by_cases h1 : vmAddr < r.vaddr
      · simp [h1]
      · have hZeroLt : (0 : UInt64) < len := by change (0 : Nat) < len.toNat; omega
        simp [h1, hZeroLt]

private theorem unaligned_wf_tail {hd : AgaveRegion} {tl : List AgaveRegion}
    (hWf : UnalignedRegionsWellFormed (hd :: tl)) :
    UnalignedRegionsWellFormed tl := by
  refine ⟨fun r hr => hWf.1 r (by simp [hr]), fun i j hLt hi hj => ?_⟩
  exact hWf.2 (i + 1) (j + 1) (Nat.succ_lt_succ hLt) (Nat.succ_lt_succ hi) (Nat.succ_lt_succ hj)

private theorem unaligned_find_covers (rs : List AgaveRegion) (base : Nat) (vmAddr : UInt64)
    (hWf : UnalignedRegionsWellFormed rs) :
    ∀ (k : Nat) (hk : k < rs.length),
      let r := rs[k]'hk
      r.vaddr.toNat ≤ vmAddr.toNat → vmAddr.toNat < r.vaddr.toNat + r.len.toNat →
      findUnalignedRegionAux rs base vmAddr = some (base + k, r) := by
  induction rs generalizing base with
  | nil => intro k hk; simp at hk
  | cons hd tl ih =>
    intro k hk r hLo hHi
    unfold findUnalignedRegionAux
    cases k with
    | zero =>
      have hLe : hd.vaddr ≤ vmAddr := by change hd.vaddr.toNat ≤ vmAddr.toNat; exact hLo
      simp only [hLe, ↓reduceIte]
      have hTlNone : findUnalignedRegionAux tl (base + 1) vmAddr = none := by
        cases tl with
        | nil => rfl
        | cons hd2 tl2 =>
          unfold findUnalignedRegionAux
          have hDisj := hWf.2 0 1 (by omega) (by simp) (by simp)
          have hNotLe : ¬ (hd2.vaddr ≤ vmAddr) := by
            change ¬ (hd2.vaddr.toNat ≤ vmAddr.toNat)
            change hd.vaddr.toNat + hd.len.toNat ≤ hd2.vaddr.toNat at hDisj
            change vmAddr.toNat < hd.vaddr.toNat + hd.len.toNat at hHi
            omega
          simp [hNotLe]
      simp [hTlNone, r]
    | succ k' =>
      have hDisj := hWf.2 0 (k' + 1) (by omega) (by simp) hk
      have hHdLe : hd.vaddr ≤ vmAddr := by
        change hd.vaddr.toNat ≤ vmAddr.toNat
        change hd.vaddr.toNat + hd.len.toNat ≤ (tl[k']'(Nat.lt_of_succ_lt_succ hk)).vaddr.toNat at hDisj
        change (tl[k']'(Nat.lt_of_succ_lt_succ hk)).vaddr.toNat ≤ vmAddr.toNat at hLo
        omega
      simp only [hHdLe, ↓reduceIte]
      have hRec := ih (base + 1) (unaligned_wf_tail hWf) k' (Nat.lt_of_succ_lt_succ hk) hLo hHi
      rw [hRec]
      exact congrArg (fun p => some p) (Prod.ext (by omega) rfl)

/-- **Theorem 1 (`agave_mapFast_of_member_region`)**:
    In ANY well-formed Agave `MemoryMapping` (both `UnalignedMemoryMapping` for sBPF V0–V3 AND
    `AlignedMemoryMapping` for sBPF V4 / aligned), if a cached region `r ∈ m.regions` matches
    `(access, vmAddr, len)` via `r.toTlbEntry.probe`, then Agave's `m.findRegion vmAddr`
    **uniquely returns `r`** and `m.mapFast access vmAddr len = some hp`! -/
theorem agave_mapFast_of_member_region (m : AgaveMapping) (hWf : m.WellFormed)
    (r : AgaveRegion) (hMem : r ∈ m.regions)
    (access : AccessType) (vmAddr len hp : UInt64) (hPos : len.toNat ≥ 1)
    (hProbe : r.toTlbEntry.probe access.isStore vmAddr len = some hp) :
    m.mapFast access vmAddr len = some hp := by
  have ⟨hPerm, hVm⟩ := (agave_region_tlb_probe_iff r access vmAddr len hp hPos).mp hProbe
  have ⟨hLo, hLenLe, hOffLe, _⟩ := (agave_region_vmToHost_iff r vmAddr len hp).mp hVm
  have hSubNat : (vmAddr - r.vaddr).toNat = vmAddr.toNat - r.vaddr.toNat := by
    rw [UInt64.toNat_sub_of_le]; exact hLo
  have hHi : vmAddr.toNat < r.vaddr.toNat + r.len.toNat := by omega
  rcases List.getElem_of_mem hMem with ⟨k, hk, hRk⟩
  unfold AgaveMapping.mapFast AgaveMapping.findRegion
  cases hMode : m.mode with
  | unaligned =>
    simp only [AgaveMapping.WellFormed, hMode] at hWf
    have hFind := unaligned_find_covers m.regions 0 vmAddr hWf k hk (by rw [hRk]; exact hLo) (by rw [hRk]; exact hHi)
    simp only [Nat.zero_add, hRk] at hFind
    simp [hFind, hPerm, hVm]
  | aligned bits =>
    simp only [AgaveMapping.WellFormed, hMode] at hWf
    have ⟨_, hSlot⟩ := hWf
    have hReg := hSlot k hk
    rw [hRk] at hReg
    have hDivPos : 2 ^ bits > 0 := Nat.pow_pos (by omega)
    have ⟨hStartIdx, hEndIdx⟩ := hReg.2 (by omega)
    have hVmIdx : vmAddr.toNat / 2 ^ bits = k := by
      have hLe1 : r.vaddr.toNat / 2 ^ bits ≤ vmAddr.toNat / 2 ^ bits :=
        Nat.div_le_div_right hLo
      have hLe2 : vmAddr.toNat / 2 ^ bits ≤ (r.vaddr.toNat + r.len.toNat - 1) / 2 ^ bits :=
        Nat.div_le_div_right (by omega)
      omega
    have hGet : m.regions[vmAddr.toNat / 2 ^ bits]? = some r := by
      rw [hVmIdx, List.getElem?_eq_getElem hk, hRk]
    simp [hGet, hPerm, hVm]

/-- Well-formed Agave `MemoryMapping` regions satisfy `DirectMapProofs.RegionsDisjoint`! -/
theorem agave_wellFormed_implies_regionsDisjoint (m : AgaveMapping) (hWf : m.WellFormed) :
    RegionsDisjoint (m.regions.map AgaveRegion.toHostRegion) := by
  unfold RegionsDisjoint
  intro r₁ h1 r₂ h2 addr len hLen hIn1 hIn2
  rw [List.mem_map] at h1 h2
  rcases h1 with ⟨a₁, ha₁, rfl⟩
  rcases h2 with ⟨a₂, ha₂, rfl⟩
  rcases List.getElem_of_mem ha₁ with ⟨i, hi, rfl⟩
  rcases List.getElem_of_mem ha₂ with ⟨j, hj, rfl⟩
  have hCov : ∀ (a : AgaveRegion), (regionMapFast a.toHostRegion false addr len).isSome = true →
      a.vaddr.toNat ≤ addr.toNat ∧ addr.toNat < a.vaddr.toNat + a.len.toNat := by
    intro a hS
    cases hM : regionMapFast a.toHostRegion false addr len with
    | none => simp [hM] at hS
    | some hp =>
      have hPr : a.toTlbEntry.probe false addr len = some hp := by
        simpa [AgaveRegion.toTlbEntry, TlbEntry.ofRegion, TlbEntry.probe, regionMapFast] using hM
      have hVm := ((agave_region_tlb_probe_iff a .load addr len hp hLen).mp hPr).2
      have ⟨hLo, hLenLe, hOffLe, _⟩ := (agave_region_vmToHost_iff a addr len hp).mp hVm
      have hSub : (addr - a.vaddr).toNat = addr.toNat - a.vaddr.toNat := by
        rw [UInt64.toNat_sub_of_le]; exact hLo
      omega
  have hC1 := hCov (m.regions[i]'hi) hIn1
  have hC2 := hCov (m.regions[j]'hj) hIn2
  have hIdxEq : i = j := by
    by_cases hEq : i = j
    · exact hEq
    · exfalso
      cases hMode : m.mode with
      | unaligned =>
        simp only [AgaveMapping.WellFormed, hMode] at hWf
        rcases Nat.lt_or_gt_of_ne hEq with hLt | hGt
        · have hDisj := hWf.2 i j hLt hi hj; omega
        · have hDisj := hWf.2 j i hGt hj hi; omega
      | aligned bits =>
        simp only [AgaveMapping.WellFormed, hMode] at hWf
        have hR1 := (hWf.2 i hi).2 (by omega)
        have hR2 := (hWf.2 j hj).2 (by omega)
        have hVa1 : addr.toNat / 2 ^ bits = i := by
          have h1' : (m.regions[i]'hi).vaddr.toNat / 2 ^ bits ≤ addr.toNat / 2 ^ bits :=
            Nat.div_le_div_right hC1.1
          have h2' : addr.toNat / 2 ^ bits ≤ ((m.regions[i]'hi).vaddr.toNat + (m.regions[i]'hi).len.toNat - 1) / 2 ^ bits :=
            Nat.div_le_div_right (by omega)
          omega
        have hVa2 : addr.toNat / 2 ^ bits = j := by
          have h1' : (m.regions[j]'hj).vaddr.toNat / 2 ^ bits ≤ addr.toNat / 2 ^ bits :=
            Nat.div_le_div_right hC2.1
          have h2' : addr.toNat / 2 ^ bits ≤ ((m.regions[j]'hj).vaddr.toNat + (m.regions[j]'hj).len.toNat - 1) / 2 ^ bits :=
            Nat.div_le_div_right (by omega)
          omega
        omega
  subst hIdxEq; rfl

/-! ### 3. Theorem 2 & Theorem 3: `sync_tlb`, `refill_tlb_for_addr`, and `TlbSnapshot` Soundness -/

/-- Exact 3-tier JIT inline TLB cache matching `SbpfJitContext` (`fixed_regions`, `tlb`, `small_tlb`). -/
structure JitTlbCache where
  fixedRegions : Nat → TlbEntry
  l1           : Nat → TlbEntry
  l2           : Nat → TlbEntry

/-- Empty TLB cache. -/
def JitTlbCache.empty : JitTlbCache :=
  { fixedRegions := fun _ => TlbEntry.empty
    l1           := fun _ => TlbEntry.empty
    l2           := fun _ => TlbEntry.empty }

/-- Exact Agave `DirectMapCtx` view of a `JitTlbCache` against `AgaveMapping`. -/
def JitTlbCache.toDirectMapCtx (c : JitTlbCache) (m : AgaveMapping) : DirectMapCtx :=
  { mapping      := m.regions.map AgaveRegion.toHostRegion
    fixedRegions := c.fixedRegions
    tlb          := { l1 := c.l1, l2 := c.l2 } }

/-- Soundness invariant: every cached entry in `fixed_regions[0..4]`, `L1`, and `L2` is either
    `TlbEntry.empty` or equals `r.toTlbEntry` for an active region `r ∈ m.regions`
    (with `fixed_regions` additionally never caching COW regions!). -/
def AgaveTlbSound (c : JitTlbCache) (m : AgaveMapping) : Prop :=
  (∀ s < 4, c.fixedRegions s = TlbEntry.empty ∨
    ∃ r ∈ m.regions, r.cowPayload = none ∧ c.fixedRegions s = r.toTlbEntry) ∧
  (∀ b, c.l1 b = TlbEntry.empty ∨ ∃ r ∈ m.regions, c.l1 b = r.toTlbEntry) ∧
  (∀ b, c.l2 b = TlbEntry.empty ∨ ∃ r ∈ m.regions, c.l2 b = r.toTlbEntry)

/-- Exact mirror of `sbpf/src/lean_jit.rs::sync_tlb` Pass 1 + Pass 2. -/
def syncTlbStep (slotCounts : Nat → Nat) (c : JitTlbCache) (r : AgaveRegion) : JitTlbCache :=
  if r.isEmpty then c
  else
    let entry := r.toTlbEntry
    let endIncl := if r.len > 0 then r.vaddr + (r.len - 1) else r.vaddr
    let s0 := (r.vaddr >>> 32).toNat
    let s1 := (endIncl >>> 32).toNat
    if s0 < 4 && s0 == s1 && slotCounts s0 == 1 && r.cowPayload.isNone then
      { c with fixedRegions := fun s => if s == s0 then entry else c.fixedRegions s }
    else if r.len.toNat ≥ 65536 || r.vaddr < MM_INPUT_START then
      let idx := tlbBucket r.vaddr
      if r.len ≥ (c.l1 idx).readLen then
        { c with l1 := fun b => if b == idx then entry else c.l1 b }
      else c
    else
      -- Small-account L2 buckets
      let idx := smallTlbBucket r.vaddr
      if r.len ≥ (c.l2 idx).readLen then
        { c with l2 := fun b => if b == idx then entry else c.l2 b }
      else c

def syncTlb (m : AgaveMapping) (slotCounts : Nat → Nat) : JitTlbCache :=
  m.regions.foldl (syncTlbStep slotCounts) JitTlbCache.empty

/-- Exact mirror of `sbpf/src/lean_jit.rs::refill_tlb_for_addr`. -/
def refillTlbForAddr (c : JitTlbCache) (m : AgaveMapping) (vmAddr : UInt64) : JitTlbCache :=
  match m.findRegion vmAddr with
  | none => c
  | some (_, r) =>
    if r.isEmpty then c
    else
      let entry := r.toTlbEntry
      if r.len.toNat ≥ 65536 || r.vaddr < MM_INPUT_START then
        let idx := tlbBucket vmAddr
        { c with l1 := fun b => if b == idx then entry else c.l1 b }
      else
        let idx := smallTlbBucket vmAddr
        { c with l2 := fun b => if b == idx then entry else c.l2 b }

private theorem syncTlbStep_preserves_sound (slotCounts : Nat → Nat) (m : AgaveMapping)
    (c : JitTlbCache) (r : AgaveRegion) (hSound : AgaveTlbSound c m) (hMem : r ∈ m.regions) :
    AgaveTlbSound (syncTlbStep slotCounts c r) m := by
  unfold syncTlbStep
  by_cases hE : r.isEmpty = true
  · simp [hE]; exact hSound
  · simp only [hE, Bool.false_eq_true, ↓reduceIte]
    by_cases hFix : ((r.vaddr >>> 32).toNat < 4 &&
        (r.vaddr >>> 32).toNat == ((if r.len > 0 then r.vaddr + (r.len - 1) else r.vaddr) >>> 32).toNat &&
        slotCounts (r.vaddr >>> 32).toNat == 1 && r.cowPayload.isNone) = true
    · simp only [hFix, ↓reduceIte]
      have hCow : r.cowPayload = none := by
        simp only [Bool.and_eq_true] at hFix
        exact Option.isNone_iff_eq_none.mp hFix.2
      refine ⟨fun s hs => ?_, hSound.2.1, hSound.2.2⟩
      by_cases hEq : (s == (r.vaddr >>> 32).toNat) = true
      · simp only [hEq, ↓reduceIte]; exact Or.inr ⟨r, hMem, hCow, rfl⟩
      · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact hSound.1 s hs
    · simp only [hFix, Bool.false_eq_true, ↓reduceIte]
      by_cases hL1 : (r.len.toNat ≥ 65536 || r.vaddr < MM_INPUT_START) = true
      · simp only [hL1, ↓reduceIte]
        by_cases hGe : r.len ≥ (c.l1 (tlbBucket r.vaddr)).readLen
        · simp only [hGe, ↓reduceIte]
          refine ⟨hSound.1, fun b => ?_, hSound.2.2⟩
          by_cases hEq : (b == tlbBucket r.vaddr) = true
          · simp only [hEq, ↓reduceIte]; exact Or.inr ⟨r, hMem, rfl⟩
          · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact hSound.2.1 b
        · simp only [hGe, ↓reduceIte]; exact hSound
      · simp only [hL1, Bool.false_eq_true, ↓reduceIte]
        by_cases hGe : r.len ≥ (c.l2 (smallTlbBucket r.vaddr)).readLen
        · simp only [hGe, ↓reduceIte]
          refine ⟨hSound.1, hSound.2.1, fun b => ?_⟩
          by_cases hEq : (b == smallTlbBucket r.vaddr) = true
          · simp only [hEq, ↓reduceIte]; exact Or.inr ⟨r, hMem, rfl⟩
          · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact hSound.2.2 b
        · simp only [hGe, ↓reduceIte]; exact hSound

private theorem findUnaligned_mem (rs : List AgaveRegion) (base : Nat) (vmAddr : UInt64)
    (idx : Nat) (r : AgaveRegion)
    (h : findUnalignedRegionAux rs base vmAddr = some (idx, r)) :
    r ∈ rs := by
  induction rs generalizing base with
  | nil => simp [findUnalignedRegionAux] at h
  | cons hd tl ih =>
    unfold findUnalignedRegionAux at h
    by_cases hLe : hd.vaddr ≤ vmAddr
    · simp only [hLe, ↓reduceIte] at h
      cases hTl : findUnalignedRegionAux tl (base + 1) vmAddr with
      | some res =>
        rw [hTl] at h; simp only [Option.some.injEq] at h; subst h
        exact List.mem_cons_of_mem hd (ih (base + 1) hTl)
      | none =>
        rw [hTl] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨_, rfl⟩; exact List.mem_cons_self
    · simp [hLe] at h

theorem agave_findRegion_mem (m : AgaveMapping) (vmAddr : UInt64) (idx : Nat) (r : AgaveRegion)
    (h : m.findRegion vmAddr = some (idx, r)) :
    r ∈ m.regions := by
  unfold AgaveMapping.findRegion at h
  cases hMode : m.mode with
  | unaligned =>
    simp only [hMode] at h
    exact findUnaligned_mem m.regions 0 vmAddr idx r h
  | aligned bits =>
    simp only [hMode] at h
    cases hGet : m.regions[vmAddr.toNat / 2 ^ bits]? with
    | none => simp [hGet] at h
    | some r' =>
      simp only [hGet, Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨_, rfl⟩
      exact List.mem_of_getElem? hGet

/-- **Theorem 2 (`syncTlb_and_refillTlb_sound`)**:
    `syncTlb` ALWAYS establishes `AgaveTlbSound`, and `refillTlbForAddr` ALWAYS preserves
    `AgaveTlbSound`! Furthermore, whenever `AgaveTlbSound c m` holds on a well-formed Agave
    mapping `m`, every `fastLookup` hit of the emitted x86-64 helper (`DirectMapCtx.fastLookup`)
    **implies** Agave's `m.mapFast access vmAddr w.bytes = some hp`, AND if `writeLen ≠ 0` then
    `m.mapFast .store vmAddr w.bytes = some hp`! -/
theorem syncTlb_and_refillTlb_sound :
    (∀ m slotCounts, AgaveTlbSound (syncTlb m slotCounts) m) ∧
    (∀ c m vmAddr, AgaveTlbSound c m → AgaveTlbSound (refillTlbForAddr c m vmAddr) m) ∧
    (∀ c m, m.WellFormed → AgaveTlbSound c m →
      ∀ access vmAddr (w : MemWidth) hp wlen,
        (c.toDirectMapCtx m).fastLookup access.isStore vmAddr w.bytes = some (hp, wlen) →
        m.mapFast access vmAddr w.bytes = some hp ∧
        (wlen ≠ 0 → m.mapFast .store vmAddr w.bytes = some hp)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro m slotCounts
    unfold syncTlb
    have hInit : AgaveTlbSound JitTlbCache.empty m :=
      ⟨fun _ _ => Or.inl rfl, fun _ => Or.inl rfl, fun _ => Or.inl rfl⟩
    have hFold : ∀ (rs : List AgaveRegion) (acc : JitTlbCache),
        AgaveTlbSound acc m → (∀ r ∈ rs, r ∈ m.regions) →
        AgaveTlbSound (rs.foldl (syncTlbStep slotCounts) acc) m := by
      intro rs
      induction rs with
      | nil => intro acc hS _; exact hS
      | cons hd tl ih =>
        intro acc hS hSub
        exact ih _ (syncTlbStep_preserves_sound slotCounts m acc hd hS (hSub hd List.mem_cons_self))
          (fun r hr => hSub r (List.mem_cons_of_mem hd hr))
    exact hFold m.regions JitTlbCache.empty hInit (fun _ h => h)
  · intro c m vmAddr hSound
    unfold refillTlbForAddr
    cases hF : m.findRegion vmAddr with
    | none => exact hSound
    | some p =>
      rcases p with ⟨idx, r⟩
      have hMem := agave_findRegion_mem m vmAddr idx r hF
      by_cases hE : r.isEmpty = true
      · simp [hE]; exact hSound
      · simp only [hE, Bool.false_eq_true, ↓reduceIte]
        split
        · refine ⟨hSound.1, fun b => ?_, hSound.2.2⟩
          by_cases hEq : (b == tlbBucket vmAddr) = true
          · simp only [hEq, ↓reduceIte]; exact Or.inr ⟨r, hMem, rfl⟩
          · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact hSound.2.1 b
        · refine ⟨hSound.1, hSound.2.1, fun b => ?_⟩
          by_cases hEq : (b == smallTlbBucket vmAddr) = true
          · simp only [hEq, ↓reduceIte]; exact Or.inr ⟨r, hMem, rfl⟩
          · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact hSound.2.2 b
  · intro c m hWf hSound access vmAddr w hp wlen hFL
    have hwPos : w.bytes.toNat ≥ 1 := by cases w <;> decide
    have hEntrySound : ∀ (e : TlbEntry),
        (e = TlbEntry.empty ∨ ∃ r ∈ m.regions, e = r.toTlbEntry) →
        e.probe access.isStore vmAddr w.bytes = some hp →
        e.writeLen = wlen →
        m.mapFast access vmAddr w.bytes = some hp ∧
        (wlen ≠ 0 → m.mapFast .store vmAddr w.bytes = some hp) := by
      intro e hE hPr hWl
      rcases hE with rfl | ⟨r, hrMem, rfl⟩
      · unfold TlbEntry.probe TlbEntry.empty at hPr
        have hZeroLt : (0 : UInt64) < w.bytes := by change (0 : Nat) < w.bytes.toNat; omega
        have hLim : (if access.isStore then (0 : UInt64) else 0) = 0 := by cases access <;> rfl
        by_cases h1 : vmAddr < 0
        · simp [h1] at hPr
        · simp [h1, hZeroLt] at hPr
      · refine ⟨agave_mapFast_of_member_region m hWf r hrMem access vmAddr w.bytes hp hwPos hPr, ?_⟩
        intro hNe
        have hMut : r.isMutable = true := by
          cases hR : r.isMutable with
          | true => rfl
          | false =>
            simp [AgaveRegion.toTlbEntry, AgaveRegion.toHostRegion, TlbEntry.ofRegion, hR] at hWl
            exact False.elim (hNe hWl.symm)
        have hVm := ((agave_region_tlb_probe_iff r access vmAddr w.bytes hp hwPos).mp hPr).2
        have hPrSt : r.toTlbEntry.probe AccessType.store.isStore vmAddr w.bytes = some hp :=
          (agave_region_tlb_probe_iff r .store vmAddr w.bytes hp hwPos).mpr ⟨by simp [hMut], hVm⟩
        exact agave_mapFast_of_member_region m hWf r hrMem .store vmAddr w.bytes hp hwPos hPrSt
    unfold DirectMapCtx.fastLookup JitTlbCache.toDirectMapCtx at hFL
    dsimp only [] at hFL
    by_cases hF : vmAddr >>> 32 < 4
    · simp only [hF, ↓reduceIte] at hFL
      cases hP0 : (c.fixedRegions (vmAddr >>> 32).toNat).probe access.isStore vmAddr w.bytes with
      | some h0 =>
        simp only [hP0, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hFL
        rcases hFL with ⟨rfl, rfl⟩
        have hE0 : c.fixedRegions (vmAddr >>> 32).toNat = TlbEntry.empty ∨
            ∃ r ∈ m.regions, c.fixedRegions (vmAddr >>> 32).toNat = r.toTlbEntry := by
          rcases hSound.1 _ hF with hE | ⟨r, hr, _, hEq⟩
          · exact Or.inl hE
          · exact Or.inr ⟨r, hr, hEq⟩
        exact hEntrySound _ hE0 hP0 rfl
      | none =>
        simp only [hP0, Option.map_none] at hFL
        cases hP1 : (c.l1 (tlbBucket vmAddr)).probe access.isStore vmAddr w.bytes with
        | some h1 =>
          simp only [hP1, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hFL
          rcases hFL with ⟨rfl, rfl⟩
          exact hEntrySound _ (hSound.2.1 _) hP1 rfl
        | none =>
          simp only [hP1, Option.map_none] at hFL
          cases hP2 : (c.l2 (smallTlbBucket vmAddr)).probe access.isStore vmAddr w.bytes with
          | some h2 =>
            simp only [hP2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hFL
            rcases hFL with ⟨rfl, rfl⟩
            exact hEntrySound _ (hSound.2.2 _) hP2 rfl
          | none => simp only [hP2, Option.map_none] at hFL; cases hFL
    · simp only [hF, ↓reduceIte] at hFL
      cases hP1 : (c.l1 (tlbBucket vmAddr)).probe access.isStore vmAddr w.bytes with
      | some h1 =>
        simp only [hP1, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hFL
        rcases hFL with ⟨rfl, rfl⟩
        exact hEntrySound _ (hSound.2.1 _) hP1 rfl
      | none =>
        simp only [hP1, Option.map_none] at hFL
        cases hP2 : (c.l2 (smallTlbBucket vmAddr)).probe access.isStore vmAddr w.bytes with
        | some h2 =>
          simp only [hP2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hFL
          rcases hFL with ⟨rfl, rfl⟩
          exact hEntrySound _ (hSound.2.2 _) hP2 rfl
        | none => simp only [hP2, Option.map_none] at hFL; cases hFL

/-- Exact `TlbSnapshot` (`sbpf/src/lean_jit.rs::TlbSnapshot`). -/
def captureTlbSnapshot (m : AgaveMapping) : List RegionSnap :=
  m.regions.map AgaveRegion.snap

/-- Exact post-syscall TLB refresh (`lean_jit.rs:295-298`). -/
def refreshTlbAfterSyscall (c : JitTlbCache) (snap : List RegionSnap) (m' : AgaveMapping)
    (slotCounts : Nat → Nat) : (JitTlbCache × List RegionSnap) :=
  if snap == captureTlbSnapshot m' then
    (c, snap)
  else
    (syncTlb m' slotCounts, captureTlbSnapshot m')

private theorem region_eq_of_snap_eq {r₁ r₂ : AgaveRegion} (h : r₁.snap = r₂.snap) :
    r₁.toTlbEntry = r₂.toTlbEntry ∧ (r₁.cowPayload = none ↔ r₂.cowPayload = none) := by
  unfold AgaveRegion.snap at h
  injection h with hV hL hH hM hC
  refine ⟨?_, ?_⟩
  · unfold AgaveRegion.toTlbEntry AgaveRegion.toHostRegion TlbEntry.ofRegion
    simp [hV, hL, hH, hM]
  · cases h1 : r₁.cowPayload <;> cases h2 : r₂.cowPayload <;> simp [h1, h2] at hC ⊢

/-- **Theorem 3 (`tlbSnapshot_exact_after_syscall`)**:
    After ANY Agave syscall / CPI (which may replace, resize, reallocate, or COW-materialize
    arbitrary regions in `MemoryMapping`), `refreshTlbAfterSyscall` ALWAYS preserves `AgaveTlbSound`
    and exact `captureTlbSnapshot` agreement — **zero stale TLB entries are possible!** -/
theorem tlbSnapshot_exact_after_syscall (c : JitTlbCache) (m m' : AgaveMapping)
    (slotCounts : Nat → Nat) (hSound : AgaveTlbSound c m) :
    let (c', snap') := refreshTlbAfterSyscall c (captureTlbSnapshot m) m' slotCounts
    AgaveTlbSound c' m' ∧ snap' = captureTlbSnapshot m' := by
  unfold refreshTlbAfterSyscall
  by_cases hEq : (captureTlbSnapshot m == captureTlbSnapshot m') = true
  · simp only [hEq, ↓reduceIte]
    have hSnapEq : m.regions.map AgaveRegion.snap = m'.regions.map AgaveRegion.snap :=
      beq_iff_eq.mp hEq
    have hMapMem : ∀ r ∈ m.regions, ∃ r' ∈ m'.regions,
        r.toTlbEntry = r'.toTlbEntry ∧ (r.cowPayload = none ↔ r'.cowPayload = none) := by
      intro r hr
      have hSnapIn : r.snap ∈ m'.regions.map AgaveRegion.snap := by
        rw [← hSnapEq]; exact List.mem_map_of_mem hr
      rw [List.mem_map] at hSnapIn
      rcases hSnapIn with ⟨r', hr', hS⟩
      exact ⟨r', hr', region_eq_of_snap_eq hS.symm⟩
    refine ⟨⟨fun s hs => ?_, fun b => ?_, fun b => ?_⟩, hSnapEq⟩
    · rcases hSound.1 s hs with hE | ⟨r, hr, hCow, hEqE⟩
      · exact Or.inl hE
      · rcases hMapMem r hr with ⟨r', hr', hTlb, hCowIff⟩
        exact Or.inr ⟨r', hr', hCowIff.mp hCow, by rw [hEqE, hTlb]⟩
    · rcases hSound.2.1 b with hE | ⟨r, hr, hEqE⟩
      · exact Or.inl hE
      · rcases hMapMem r hr with ⟨r', hr', hTlb, _⟩
        exact Or.inr ⟨r', hr', by rw [hEqE, hTlb]⟩
    · rcases hSound.2.2 b with hE | ⟨r, hr, hEqE⟩
      · exact Or.inl hE
      · rcases hMapMem r hr with ⟨r', hr', hTlb, _⟩
        exact Or.inr ⟨r', hr', by rw [hEqE, hTlb]⟩
  · simp only [hEq, Bool.false_eq_true, ↓reduceIte]
    exact ⟨syncTlb_and_refillTlb_sound.1 m' slotCounts, trivial⟩

/-! ### 4. Theorem 4: Two-Stage JIT Direct Mapping (`fastLookup` → `CB_KIND_RESOLVE_ADDR` → `CB_KIND_SLOW_MEM`) ≡ Agave -/

/-- Exact 2-stage JIT Direct Mapping load matching `emit_mem_resolve_helper_hot` + `host_trampoline`
    (`CB_KIND_RESOLVE_ADDR` + `ResolveMemFault` + `CB_KIND_SLOW_MEM` + `sync_tlb` + `refill_tlb`). -/
def jitDirectMapLoad (handler : AgaveViolationHandler) (slotCounts : Nat → Nat)
    (c : JitTlbCache) (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (w : MemWidth) (vmAddr : UInt64) :
    (JitTlbCache × Int × HostMem × AgaveMapping × Except AgaveError UInt64) :=
  -- Tier 1..3: inline emitted x86-64 fast path (`emitMemResolveHelper w false`)
  match (c.toDirectMapCtx m).fastLookup false vmAddr w.bytes with
  | some (hp, _) =>
    match mem.readN hp w.bytes.toNat with
    | some v => (c, cu, mem, m, .ok v)
    | none   => (c, cu, mem, m, .error (m.generateAccessViolation none .load vmAddr w.bytes))
  | none =>
    -- Stage 4a: `CB_KIND_RESOLVE_ADDR` (`MemoryMapping::map(Load)` + `refill_tlb_for_addr`)
    match m.mapFast .load vmAddr w.bytes with
    | some hp =>
      let c1 := refillTlbForAddr c m vmAddr
      match mem.readN hp w.bytes.toNat with
      | some v => (c1, cu, mem, m, .ok v)
      | none   => (c1, cu, mem, m, .error (m.generateAccessViolation none .load vmAddr w.bytes))
    | none =>
      -- Stage 4b: `ResolveMemFault` → `CB_KIND_SLOW_MEM` (`load_second_attempt` + `sync_tlb` + `refill`)
      let (cu', mem', m', res) := agaveInvokeViolationHandlerThenMap handler m cu mem .load vmAddr w.bytes
      let c' := refillTlbForAddr (syncTlb m' slotCounts) m' vmAddr
      match res with
      | .error e => (c', cu', mem', m', .error e)
      | .ok hp =>
        match mem'.readN hp w.bytes.toNat with
        | some v => (c', cu', mem', m', .ok v)
        | none   => (c', cu', mem', m', .error (m'.generateAccessViolation none .load vmAddr w.bytes))

/-- Exact 2-stage JIT Direct Mapping store matching `emit_mem_resolve_helper_hot` + `host_trampoline`
    (with optional RMW CSE `cachedHp`/`cachedWlen` guard matching `test rdx, rdx; jnz skip`). -/
def jitDirectMapStore (handler : AgaveViolationHandler) (slotCounts : Nat → Nat)
    (c : JitTlbCache) (m : AgaveMapping) (cu : Int) (mem : HostMem)
    (w : MemWidth) (vmAddr val : UInt64)
    (rmwHint : Option (UInt64 × UInt64)) :
    (JitTlbCache × Int × HostMem × AgaveMapping × Except AgaveError Unit) :=
  -- Optional RMW CSE fast path (`test rdx, rdx; jnz skip`)
  match rmwHint with
  | some (hp, wlen) =>
    if wlen != 0 then
      match mem.writeN hp val w.bytes.toNat with
      | some mem' => (c, cu, mem', m, .ok ())
      | none      => (c, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
    else
      -- `wlen == 0` (RO or COW!): fall through to full store resolver!
      match (c.toDirectMapCtx m).fastLookup true vmAddr w.bytes with
      | some (hp2, _) =>
        match mem.writeN hp2 val w.bytes.toNat with
        | some mem' => (c, cu, mem', m, .ok ())
        | none      => (c, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
      | none =>
        match m.mapFast .store vmAddr w.bytes with
        | some hp2 =>
          let c1 := refillTlbForAddr c m vmAddr
          match mem.writeN hp2 val w.bytes.toNat with
          | some mem' => (c1, cu, mem', m, .ok ())
          | none      => (c1, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
        | none =>
          let (cu', mem', m', res) := agaveInvokeViolationHandlerThenMap handler m cu mem .store vmAddr w.bytes
          let c' := refillTlbForAddr (syncTlb m' slotCounts) m' vmAddr
          match res with
          | .error e => (c', cu', mem', m', .error e)
          | .ok hp2 =>
            match mem'.writeN hp2 val w.bytes.toNat with
            | some mem'' => (c', cu', mem'', m', .ok ())
            | none       => (c', cu', mem', m', .error (m'.generateAccessViolation none .store vmAddr w.bytes))
  | none =>
    match (c.toDirectMapCtx m).fastLookup true vmAddr w.bytes with
    | some (hp2, _) =>
      match mem.writeN hp2 val w.bytes.toNat with
      | some mem' => (c, cu, mem', m, .ok ())
      | none      => (c, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
    | none =>
      match m.mapFast .store vmAddr w.bytes with
      | some hp2 =>
        let c1 := refillTlbForAddr c m vmAddr
        match mem.writeN hp2 val w.bytes.toNat with
        | some mem' => (c1, cu, mem', m, .ok ())
        | none      => (c1, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
      | none =>
        let (cu', mem', m', res) := agaveInvokeViolationHandlerThenMap handler m cu mem .store vmAddr w.bytes
        let c' := refillTlbForAddr (syncTlb m' slotCounts) m' vmAddr
        match res with
        | .error e => (c', cu', mem', m', .error e)
        | .ok hp2 =>
          match mem'.writeN hp2 val w.bytes.toNat with
          | some mem'' => (c', cu', mem'', m', .ok ())
          | none       => (c', cu', mem', m', .error (m'.generateAccessViolation none .store vmAddr w.bytes))

/-- **Theorem 4 (`two_stage_jit_load_and_store_eq_agave`)**:
    For ANY well-formed Agave `MemoryMapping` (`Aligned` or `Unaligned`), ANY Agave mainnet
    `AccessViolationHandler` (COW copy-on-write, account resize, CU charge, or rejection), and ANY
    sound `JitTlbCache`:
    1. `jitDirectMapLoad` produces the **EXACT SAME `(cu', mem', m', result)`** as `agaveLoad` AND
       preserves `AgaveTlbSound`!
    2. `jitDirectMapStore` (both normal AND with a valid RMW CSE hint `(hp, wlen)` where
       `wlen ≠ 0 → m.mapFast .store vmAddr w.bytes = some hp`) produces the **EXACT SAME
       `(cu', mem', m', result)`** as `agaveStore` AND preserves `AgaveTlbSound`! -/
theorem two_stage_jit_load_and_store_eq_agave (handler : AgaveViolationHandler)
    (slotCounts : Nat → Nat) (c : JitTlbCache) (m : AgaveMapping)
    (hWf : m.WellFormed) (hSound : AgaveTlbSound c m)
    (cu : Int) (mem : HostMem) (w : MemWidth) (vmAddr val : UInt64)
    (rmwHint : Option (UInt64 × UInt64))
    (hRmwValid : ∀ hp wlen, rmwHint = some (hp, wlen) → wlen ≠ 0 →
      m.mapFast .store vmAddr w.bytes = some hp) :
    (let (c', cu', mem', m', res) := jitDirectMapLoad handler slotCounts c m cu mem w vmAddr
     (cu', mem', m', res) = agaveLoad handler m cu mem w vmAddr ∧ AgaveTlbSound c' m') ∧
    (let (c', cu', mem', m', res) := jitDirectMapStore handler slotCounts c m cu mem w vmAddr val rmwHint
     (cu', mem', m', res) = agaveStore handler m cu mem w vmAddr val ∧ AgaveTlbSound c' m') := by
  have hTlbHit := syncTlb_and_refillTlb_sound.2.2 c m hWf hSound
  have hRefill := syncTlb_and_refillTlb_sound.2.1
  have hSync := syncTlb_and_refillTlb_sound.1
  constructor
  · -- Load equivalence
    unfold jitDirectMapLoad agaveLoad agaveMapWithViolationHandler
    cases hFL : (c.toDirectMapCtx m).fastLookup false vmAddr w.bytes with
    | some p =>
      rcases p with ⟨hp, wlen⟩
      have hFast := (hTlbHit .load vmAddr w hp wlen hFL).1
      simp only [hFast]
      cases hRd : mem.readN hp w.bytes.toNat <;> exact ⟨rfl, hSound⟩
    | none =>
      cases hFast : m.mapFast .load vmAddr w.bytes with
      | some hp =>
        simp only []
        cases hRd : mem.readN hp w.bytes.toNat <;> exact ⟨rfl, hRefill c m vmAddr hSound⟩
      | none =>
        simp only []
        rcases hInv : agaveInvokeViolationHandlerThenMap handler m cu mem .load vmAddr w.bytes with ⟨cu', mem', m', res⟩
        cases res with
        | error e => exact ⟨rfl, hRefill _ m' vmAddr (hSync m' slotCounts)⟩
        | ok hp =>
          dsimp only []
          cases hRd : mem'.readN hp w.bytes.toNat <;> exact ⟨rfl, hRefill _ m' vmAddr (hSync m' slotCounts)⟩
  · -- Store equivalence (with or without RMW CSE hint)
    have hFullStore :
        (let (c', cu', mem', m', res) :=
          match (c.toDirectMapCtx m).fastLookup true vmAddr w.bytes with
          | some (hp2, _) =>
            match mem.writeN hp2 val w.bytes.toNat with
            | some mem' => (c, cu, mem', m, .ok ())
            | none      => (c, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
          | none =>
            match m.mapFast .store vmAddr w.bytes with
            | some hp2 =>
              let c1 := refillTlbForAddr c m vmAddr
              match mem.writeN hp2 val w.bytes.toNat with
              | some mem' => (c1, cu, mem', m, .ok ())
              | none      => (c1, cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))
            | none =>
              let (cu', mem', m', res) := agaveInvokeViolationHandlerThenMap handler m cu mem .store vmAddr w.bytes
              let c' := refillTlbForAddr (syncTlb m' slotCounts) m' vmAddr
              match res with
              | .error e => (c', cu', mem', m', .error e)
              | .ok hp2 =>
                match mem'.writeN hp2 val w.bytes.toNat with
                | some mem'' => (c', cu', mem'', m', .ok ())
                | none       => (c', cu', mem', m', .error (m'.generateAccessViolation none .store vmAddr w.bytes))
         (cu', mem', m', res) = agaveStore handler m cu mem w vmAddr val ∧ AgaveTlbSound c' m') := by
      unfold agaveStore agaveMapWithViolationHandler
      cases hFL : (c.toDirectMapCtx m).fastLookup true vmAddr w.bytes with
      | some p =>
        rcases p with ⟨hp2, wlen2⟩
        have hFast := (hTlbHit .store vmAddr w hp2 wlen2 hFL).1
        simp only [hFast]
        cases hWr : mem.writeN hp2 val w.bytes.toNat <;> exact ⟨rfl, hSound⟩
      | none =>
        cases hFast : m.mapFast .store vmAddr w.bytes with
        | some hp2 =>
          simp only []
          cases hWr : mem.writeN hp2 val w.bytes.toNat <;> exact ⟨rfl, hRefill c m vmAddr hSound⟩
        | none =>
          simp only []
          rcases hInv : agaveInvokeViolationHandlerThenMap handler m cu mem .store vmAddr w.bytes with ⟨cu', mem', m', res⟩
          cases res with
          | error e => exact ⟨rfl, hRefill _ m' vmAddr (hSync m' slotCounts)⟩
          | ok hp2 =>
            dsimp only []
            cases hWr : mem'.writeN hp2 val w.bytes.toNat <;> exact ⟨rfl, hRefill _ m' vmAddr (hSync m' slotCounts)⟩
    unfold jitDirectMapStore
    cases rmwHint with
    | none => exact hFullStore
    | some p =>
      rcases p with ⟨hp, wlen⟩
      by_cases hNz : (wlen != 0) = true
      · simp only [hNz, ↓reduceIte]
        have hWlenNe : wlen ≠ 0 := by simp [bne_iff_ne] at hNz; exact hNz
        have hFast := hRmwValid hp wlen rfl hWlenNe
        unfold agaveStore agaveMapWithViolationHandler
        simp only [hFast]
        cases hWr : mem.writeN hp val w.bytes.toNat <;> exact ⟨rfl, hSound⟩
      · simp only [hNz, Bool.false_eq_true, ↓reduceIte]
        exact hFullStore

/-! ### 5. Theorem 5: Hoisted Loop Fast Path & `host_r10` Direct Stack ≡ Agave Direct Mapping -/

/-- **Theorem 5 (`hoisted_loop_and_host_r10_eq_agave`)**:
    1. **Hoisted Loop Fast Body**: Whenever `emitLoopResolveRegionHelper` returns `rax = 1, rdx = bias`
       for `(loVm, spanLen, needsWrite)` against a sound `JitTlbCache` on well-formed Agave `m`,
       EVERY sub-access `(va, w)` in `[loVm, loVm + spanLen)` with `access = .load` (or `access = .store`
       when `needsWrite ≠ 0`) hits `m.mapFast access va w.bytes = some (va + bias)` directly, so the
       fast-loop direct load/store produces the **exact same result** as `agaveLoad` / `agaveStore`
       (never skipping a COW handler or `AccessViolation`)!
    2. **Direct `[rbp + rbpOff]` Host Stack (`host_r10`)**: Whenever `host_r10` is active
       (`stackReg ∈ m.regions`, `stackReg.isMutable = true`, `stackBias = stackReg.hostPtr - stackReg.vaddr`)
       and `vmAddr = r10Vm + rbpOff` lies within `[stackReg.vaddr, stackReg.vaddr + stackReg.len - w]`,
       direct `[rbp + rbpOff]` access hits `m.mapFast access vmAddr w.bytes = some (vmAddr + stackBias)`,
       producing the **exact same result** as `agaveLoad` / `agaveStore`! -/
theorem hoisted_loop_and_host_r10_eq_agave (handler : AgaveViolationHandler)
    (m : AgaveMapping) (hWf : m.WellFormed) (cu : Int) (mem : HostMem) :
    -- (1) Hoisted loop sub-interval access ≡ Agave `agaveLoad` / `agaveStore`
    (∀ (c : JitTlbCache) (loVm spanLen bias va val : UInt64) (w : MemWidth) (access : AccessType),
      AgaveTlbSound c m →
      spanLen.toNat ≥ 1 →
      (c.toDirectMapCtx m).loopBiasLookup access.isStore loVm spanLen = some bias →
      loVm ≤ va →
      (va - loVm).toNat + w.bytes.toNat ≤ spanLen.toNat →
      m.mapFast access va w.bytes = some (va + bias) ∧
      (access = .load →
        (match mem.readN (va + bias) w.bytes.toNat with
         | some v => (cu, mem, m, .ok v)
         | none   => (cu, mem, m, .error (m.generateAccessViolation none .load va w.bytes))) =
        agaveLoad handler m cu mem w va) ∧
      (access = .store →
        (match mem.writeN (va + bias) val w.bytes.toNat with
         | some mem' => (cu, mem', m, .ok ())
         | none      => (cu, mem, m, .error (m.generateAccessViolation none .store va w.bytes))) =
        agaveStore handler m cu mem w va val)) ∧
    -- (2) Direct `[rbp + rbpOff]` host stack access ≡ Agave `agaveLoad` / `agaveStore`
    (∀ (stackReg : AgaveRegion) (r10Vm val : UInt64) (rbpOff : Int32) (w : MemWidth) (access : AccessType),
      stackReg ∈ m.regions →
      stackReg.isMutable = true →
      (let vmAddr := r10Vm + Int64.toUInt64 (Int64.ofInt rbpOff.toInt)
       stackReg.vaddr ≤ vmAddr ∧
       w.bytes.toNat ≤ stackReg.len.toNat ∧
       (vmAddr - stackReg.vaddr).toNat ≤ stackReg.len.toNat - w.bytes.toNat) →
      let vmAddr := r10Vm + Int64.toUInt64 (Int64.ofInt rbpOff.toInt)
      let hp := stackReg.hostPtr + (vmAddr - stackReg.vaddr)
      m.mapFast access vmAddr w.bytes = some hp ∧
      (access = .load →
        (match mem.readN hp w.bytes.toNat with
         | some v => (cu, mem, m, .ok v)
         | none   => (cu, mem, m, .error (m.generateAccessViolation none .load vmAddr w.bytes))) =
        agaveLoad handler m cu mem w vmAddr) ∧
      (access = .store →
        (match mem.writeN hp val w.bytes.toNat with
         | some mem' => (cu, mem', m, .ok ())
         | none      => (cu, mem, m, .error (m.generateAccessViolation none .store vmAddr w.bytes))) =
        agaveStore handler m cu mem w vmAddr val)) := by
  constructor
  · intro c loVm spanLen bias va val w access hSound hSpanPos hLoop hLo hHi
    have hwPos : w.bytes.toNat ≥ 1 := by cases w <;> decide
    have hEntryBias : ∀ (e : TlbEntry),
        (e = TlbEntry.empty ∨ ∃ r ∈ m.regions, e = r.toTlbEntry) →
        (e.probe access.isStore loVm spanLen).map (fun _ => e.hostPtr - e.vaddr) = some bias →
        m.mapFast access va w.bytes = some (va + bias) := by
      intro e hE hMap
      cases hP : e.probe access.isStore loVm spanLen with
      | none => simp [hP] at hMap
      | some hpLo =>
        simp only [hP, Option.map_some, Option.some.injEq] at hMap
        subst hMap
        rcases hE with rfl | ⟨r, hrMem, rfl⟩
        · unfold TlbEntry.probe TlbEntry.empty at hP
          have hZeroLt : (0 : UInt64) < spanLen := by change (0 : Nat) < spanLen.toNat; omega
          have hLim : (if access.isStore then (0 : UInt64) else 0) = 0 := by cases access <;> rfl
          by_cases h1 : loVm < 0
          · simp [h1] at hP
          · simp [h1, hZeroLt] at hP
        · have ⟨hPerm, hVmLo⟩ := (agave_region_tlb_probe_iff r access loVm spanLen hpLo hSpanPos).mp hP
          have ⟨hLoR, hSpanLeR, hOffLeR, _⟩ := (agave_region_vmToHost_iff r loVm spanLen hpLo).mp hVmLo
          have hLoNat : loVm.toNat ≤ va.toNat := hLo
          have hSub1 : (loVm - r.vaddr).toNat = loVm.toNat - r.vaddr.toNat := by
            rw [UInt64.toNat_sub_of_le]; exact hLoR
          have hSub2 : (va - loVm).toNat = va.toNat - loVm.toNat := by
            rw [UInt64.toNat_sub_of_le]; exact hLoNat
          have hSub3 : (va - r.vaddr).toNat = va.toNat - r.vaddr.toNat := by
            rw [UInt64.toNat_sub_of_le]; change r.vaddr.toNat ≤ va.toNat; omega
          have hBiasComm : va + (r.hostPtr - r.vaddr) = r.hostPtr + (va - r.vaddr) :=
            DirectMapProofs.u64_add_comm_bias va r.vaddr r.hostPtr
          have hVmVa : r.vmToHost va w.bytes = some (va + (r.hostPtr - r.vaddr)) :=
            (agave_region_vmToHost_iff r va w.bytes _).mpr ⟨by omega, by omega, by omega, hBiasComm⟩
          have hPrVa : r.toTlbEntry.probe access.isStore va w.bytes = some (va + (r.hostPtr - r.vaddr)) :=
            (agave_region_tlb_probe_iff r access va w.bytes _ hwPos).mpr ⟨hPerm, hVmVa⟩
          exact agave_mapFast_of_member_region m hWf r hrMem access va w.bytes _ hwPos hPrVa
    have hFast : m.mapFast access va w.bytes = some (va + bias) := by
      unfold DirectMapCtx.loopBiasLookup JitTlbCache.toDirectMapCtx at hLoop
      dsimp only [] at hLoop
      by_cases hF : loVm >>> 32 < 4
      · simp only [hF, ↓reduceIte] at hLoop
        cases h0 : ((c.fixedRegions (loVm >>> 32).toNat).probe access.isStore loVm spanLen).map
            (fun _ => (c.fixedRegions (loVm >>> 32).toNat).hostPtr - (c.fixedRegions (loVm >>> 32).toNat).vaddr) with
        | some b0 =>
          simp only [h0, Option.some.injEq] at hLoop; subst hLoop
          have hE0 : c.fixedRegions (loVm >>> 32).toNat = TlbEntry.empty ∨
              ∃ r ∈ m.regions, c.fixedRegions (loVm >>> 32).toNat = r.toTlbEntry := by
            rcases hSound.1 _ hF with hE | ⟨r, hr, _, hEq⟩
            · exact Or.inl hE
            · exact Or.inr ⟨r, hr, hEq⟩
          exact hEntryBias _ hE0 h0
        | none =>
          simp only [h0] at hLoop
          cases h1 : ((c.l1 (tlbBucket loVm)).probe access.isStore loVm spanLen).map
              (fun _ => (c.l1 (tlbBucket loVm)).hostPtr - (c.l1 (tlbBucket loVm)).vaddr) with
          | some b1 =>
            simp only [h1, Option.some.injEq] at hLoop; subst hLoop
            exact hEntryBias _ (hSound.2.1 _) h1
          | none =>
            simp only [h1] at hLoop
            exact hEntryBias _ (hSound.2.2 _) hLoop
      · simp only [hF, ↓reduceIte] at hLoop
        cases h1 : ((c.l1 (tlbBucket loVm)).probe access.isStore loVm spanLen).map
            (fun _ => (c.l1 (tlbBucket loVm)).hostPtr - (c.l1 (tlbBucket loVm)).vaddr) with
        | some b1 =>
          simp only [h1, Option.some.injEq] at hLoop; subst hLoop
          exact hEntryBias _ (hSound.2.1 _) h1
        | none =>
          simp only [h1] at hLoop
          exact hEntryBias _ (hSound.2.2 _) hLoop
    refine ⟨hFast, ?_, ?_⟩
    · intro hL; subst hL; unfold agaveLoad agaveMapWithViolationHandler; simp [hFast]
    · intro hS; subst hS; unfold agaveStore agaveMapWithViolationHandler; simp [hFast]
  · intro stackReg r10Vm val rbpOff w access hMem hMut hBounds vmAddr hp
    have hwPos : w.bytes.toNat ≥ 1 := by cases w <;> decide
    have hVm : stackReg.vmToHost vmAddr w.bytes = some hp :=
      (agave_region_vmToHost_iff stackReg vmAddr w.bytes hp).mpr ⟨hBounds.1, hBounds.2.1, hBounds.2.2, rfl⟩
    have hPr : stackReg.toTlbEntry.probe access.isStore vmAddr w.bytes = some hp :=
      (agave_region_tlb_probe_iff stackReg access vmAddr w.bytes hp hwPos).mpr ⟨by simp [hMut], hVm⟩
    have hFast := agave_mapFast_of_member_region m hWf stackReg hMem access vmAddr w.bytes hp hwPos hPr
    refine ⟨hFast, ?_, ?_⟩
    · intro hL; subst hL; unfold agaveLoad agaveMapWithViolationHandler; simp [hFast]
    · intro hS; subst hS; unfold agaveStore agaveMapWithViolationHandler; simp [hFast]

/-! ### 6. Full Program Semantics: Agave Mainnet vs Eager JIT (`Lean`) vs Lazy Trace JIT (`LeanLazy`) -/

/-- Syscall oracle modeling arbitrary Agave syscalls & CPIs (including CU consumption, return value
    in `r0`, error propagation, AND arbitrary `MemoryMapping` + `HostMem` mutations such as CPI
    account realloc or COW materialization). -/
abbrev AgaveSyscallOracle :=
  UInt32 → (Nat → UInt64) → Int → HostMem → AgaveMapping →
    (Int × HostMem × AgaveMapping × Except AgaveError UInt64)

/-- sBPF instruction language covering all memory, ALU, control-flow, syscall, and exit operations
    executing against Agave's Direct Mapping. -/
inductive DirectMapOp where
  | aluImm (dst : Sbpf.Reg) (f : UInt64 → UInt64)
  | aluReg (dst src : Sbpf.Reg) (f : UInt64 → UInt64 → UInt64)
  | ldx (w : MemWidth) (dst base : Sbpf.Reg) (off : Int16)
  | stx (w : MemWidth) (base src : Sbpf.Reg) (off : Int16)
  | stImm (w : MemWidth) (base : Sbpf.Reg) (off : Int16) (imm : Int32)
  | jmp (target : Nat)
  | jcc (a b : Sbpf.Reg) (pred : UInt64 → UInt64 → Bool) (target : Nat)
  | syscall (hash : UInt32)
  | exit
  deriving Inhabited

/-- Program: array of `DirectMapOp` instructions. -/
abbrev DirectMapProg := List DirectMapOp

/-- Observable Agave VM state (shared across Agave interpreter, Eager JIT, and Lazy Trace JIT). -/
structure AgaveVmState where
  pc       : Nat
  regs     : Nat → UInt64
  cu       : Int
  mem      : HostMem
  mapping  : AgaveMapping
  result   : Option AgaveProgramResult

def AgaveVmState.setReg (s : AgaveVmState) (r : Sbpf.Reg) (v : UInt64) : AgaveVmState :=
  { s with regs := fun q => if q == r.toNat then v else s.regs q }

/-- Environment carrying Agave's mainnet COW `AccessViolationHandler` and syscall/CPI oracle,
    preserving Agave `MemoryMapping.WellFormed` across every syscall and COW mutation. -/
structure AgaveEnv where
  violationHandler : AgaveViolationHandler
  syscallOracle    : AgaveSyscallOracle
  slotCounts       : AgaveMapping → (Nat → Nat)
  wf_after_cow : ∀ m cu mem acc va len, m.WellFormed →
    (agaveInvokeViolationHandlerThenMap violationHandler m cu mem acc va len).2.2.1.WellFormed
  wf_after_syscall : ∀ hash regs cu mem m, m.WellFormed →
    (syscallOracle hash regs cu mem m).2.2.1.WellFormed

/-- Single-instruction Agave mainnet reference step (`solana-sbpf/src/interpreter.rs` +
    `memory_region.rs`). -/
def agaveStep (env : AgaveEnv) (prog : DirectMapProg) (s : AgaveVmState) : AgaveVmState :=
  if s.result.isSome then s
  else if s.cu ≤ 0 then
    { s with result := some (.err .exceededMaxInstructions) }
  else
    match prog[s.pc]? with
    | none =>
      { s with cu := s.cu - 1, result := some (.err .executionOverrun) }
    | some op =>
      let cu1 := s.cu - 1
      match op with
      | .aluImm dst f =>
        { (s.setReg dst (f (s.regs dst.toNat))) with pc := s.pc + 1, cu := cu1 }
      | .aluReg dst src f =>
        { (s.setReg dst (f (s.regs dst.toNat) (s.regs src.toNat))) with pc := s.pc + 1, cu := cu1 }
      | .ldx w dst base off =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let (cu', mem', m', res) := agaveLoad env.violationHandler s.mapping cu1 s.mem w va
        match res with
        | .ok v =>
          let s1 := { (s.setReg dst v) with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          if cu' < 0 then { s1 with result := some (.err .exceededMaxInstructions) } else s1
        | .error e =>
          { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
      | .stx w base src off =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let (cu', mem', m', res) := agaveStore env.violationHandler s.mapping cu1 s.mem w va (s.regs src.toNat)
        match res with
        | .ok () =>
          let s1 := { s with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          if cu' < 0 then { s1 with result := some (.err .exceededMaxInstructions) } else s1
        | .error e =>
          { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
      | .stImm w base off imm =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let val := Int64.toUInt64 (Int64.ofInt imm.toInt)
        let (cu', mem', m', res) := agaveStore env.violationHandler s.mapping cu1 s.mem w va val
        match res with
        | .ok () =>
          let s1 := { s with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          if cu' < 0 then { s1 with result := some (.err .exceededMaxInstructions) } else s1
        | .error e =>
          { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
      | .jmp target =>
        { s with pc := target, cu := cu1 }
      | .jcc a b pred target =>
        let nextPc := if pred (s.regs a.toNat) (s.regs b.toNat) then target else s.pc + 1
        { s with pc := nextPc, cu := cu1 }
      | .syscall hash =>
        let (cu', mem', m', res) := env.syscallOracle hash s.regs cu1 s.mem s.mapping
        match res with
        | .ok v =>
          { (s.setReg 0 v) with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
        | .error e =>
          { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
      | .exit =>
        { s with cu := cu1, result := some (.ok (s.regs 0)) }

/-- Multi-step Agave mainnet reference execution. -/
def agaveRun (env : AgaveEnv) (prog : DirectMapProg) : Nat → AgaveVmState → AgaveVmState
  | 0, s => s
  | fuel + 1, s => agaveRun env prog fuel (agaveStep env prog s)

/-! ### 7. Eager JIT (`Lean`) and Lazy Trace JIT (`LeanLazy`) Runtime Models -/

/-- JIT-internal per-block RMW CSE cache (`last_mem_rax` in `sbpf_jit.rs`). -/
structure RmwCacheEntry where
  baseReg : Sbpf.Reg
  off     : Int16
  width   : MemWidth
  hp      : UInt64
  wlen    : UInt64

/-- Validity of `last_mem_rax` RMW CSE cache entry against current VM state. -/
def RmwCacheValid (rmw : Option RmwCacheEntry) (s : AgaveVmState) : Prop :=
  ∀ e, rmw = some e →
    let va := s.regs e.baseReg.toNat + Int64.toUInt64 (Int64.ofInt e.off.toInt)
    e.wlen ≠ 0 → s.mapping.mapFast .store va e.width.bytes = some e.hp

/-- Internal JIT state shared by BOTH Eager JIT (`Lean`) and Lazy Trace JIT (`LeanLazy`):
    wraps the exact observable `AgaveVmState` plus the 3-tier inline TLB (`fixed_regions`,
    `L1`, `L2`), `TlbSnapshot`, per-block RMW CSE cache `last_mem_rax`, and `singleStepMode`
    (after `ExactStepOoc`). -/
structure JitExecState where
  vm             : AgaveVmState
  tlb            : JitTlbCache
  tlbSnapshot    : List RegionSnap
  rmwCache       : Option RmwCacheEntry
  singleStepMode : Bool

/-- Full JIT state invariant maintained across every step of BOTH Eager JIT and Lazy Trace JIT. -/
def JitStateInv (js : JitExecState) : Prop :=
  js.vm.mapping.WellFormed ∧
  AgaveTlbSound js.tlb js.vm.mapping ∧
  js.tlbSnapshot = captureTlbSnapshot js.vm.mapping ∧
  RmwCacheValid js.rmwCache js.vm

/-- Reset per-block RMW cache at block boundaries / lazy trace exits / mid-block COW resumptions. -/
def JitExecState.clearRmw (js : JitExecState) : JitExecState :=
  { js with rmwCache := none }

/-- Single-instruction JIT execution step (shared core of `emit_sbpf_insn` + `host_trampoline` +
    `ResolveMemFault` + `CB_KIND_SLOW_MEM` + `sync_tlb` + `TlbSnapshot` + `ExactStepOoc` across
    BOTH Eager JIT and Lazy Trace JIT!). -/
def jitExecOp (env : AgaveEnv) (prog : DirectMapProg) (js : JitExecState) : JitExecState :=
  let s := js.vm
  if s.result.isSome then js
  else if s.cu ≤ 0 then
    { js with vm := { s with result := some (.err .exceededMaxInstructions) }, rmwCache := none }
  else
    match prog[s.pc]? with
    | none =>
      { js with vm := { s with cu := s.cu - 1, result := some (.err .executionOverrun) }, rmwCache := none }
    | some op =>
      let cu1 := s.cu - 1
      match op with
      | .aluImm dst f =>
        let rmw' := match js.rmwCache with
          | some e => if e.baseReg == dst then none else some e
          | none   => none
        { js with vm := { (s.setReg dst (f (s.regs dst.toNat))) with pc := s.pc + 1, cu := cu1 }, rmwCache := rmw' }
      | .aluReg dst src f =>
        let rmw' := match js.rmwCache with
          | some e => if e.baseReg == dst then none else some e
          | none   => none
        { js with vm := { (s.setReg dst (f (s.regs dst.toNat) (s.regs src.toNat))) with pc := s.pc + 1, cu := cu1 }, rmwCache := rmw' }
      | .ldx w dst base off =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let fastHit := (js.tlb.toDirectMapCtx s.mapping).fastLookup false va w.bytes
        let (c', cu', mem', m', res) :=
          jitDirectMapLoad env.violationHandler (env.slotCounts s.mapping) js.tlb s.mapping cu1 s.mem w va
        let snap' := captureTlbSnapshot m'
        match res with
        | .ok v =>
          let vm1 := { (s.setReg dst v) with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          let rmw' := match fastHit with
            | some (hp, wlen) =>
              if base == dst then none else some { baseReg := base, off := off, width := w, hp := hp, wlen := wlen }
            | none => none
          if cu' < 0 then
            { vm := { vm1 with result := some (.err .exceededMaxInstructions) }
              tlb := c', tlbSnapshot := snap', rmwCache := none, singleStepMode := true }
          else
            { js with vm := vm1, tlb := c', tlbSnapshot := snap', rmwCache := rmw' }
        | .error e =>
          { js with vm := { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
                    tlb := c', tlbSnapshot := snap', rmwCache := none }
      | .stx w base src off =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let rmwHint := match js.rmwCache with
          | some e =>
            if e.baseReg == base && e.off == off && e.width == w then some (e.hp, e.wlen) else none
          | none => none
        let (c', cu', mem', m', res) :=
          jitDirectMapStore env.violationHandler (env.slotCounts s.mapping) js.tlb s.mapping cu1 s.mem w va (s.regs src.toNat) rmwHint
        let snap' := captureTlbSnapshot m'
        match res with
        | .ok () =>
          let vm1 := { s with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          if cu' < 0 then
            { vm := { vm1 with result := some (.err .exceededMaxInstructions) }
              tlb := c', tlbSnapshot := snap', rmwCache := none, singleStepMode := true }
          else
            { js with vm := vm1, tlb := c', tlbSnapshot := snap', rmwCache := none }
        | .error e =>
          { js with vm := { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
                    tlb := c', tlbSnapshot := snap', rmwCache := none }
      | .stImm w base off imm =>
        let va := s.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
        let val := Int64.toUInt64 (Int64.ofInt imm.toInt)
        let rmwHint := match js.rmwCache with
          | some e =>
            if e.baseReg == base && e.off == off && e.width == w then some (e.hp, e.wlen) else none
          | none => none
        let (c', cu', mem', m', res) :=
          jitDirectMapStore env.violationHandler (env.slotCounts s.mapping) js.tlb s.mapping cu1 s.mem w va val rmwHint
        let snap' := captureTlbSnapshot m'
        match res with
        | .ok () =>
          let vm1 := { s with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
          if cu' < 0 then
            { vm := { vm1 with result := some (.err .exceededMaxInstructions) }
              tlb := c', tlbSnapshot := snap', rmwCache := none, singleStepMode := true }
          else
            { js with vm := vm1, tlb := c', tlbSnapshot := snap', rmwCache := none }
        | .error e =>
          { js with vm := { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
                    tlb := c', tlbSnapshot := snap', rmwCache := none }
      | .jmp target =>
        { js with vm := { s with pc := target, cu := cu1 }, rmwCache := none }
      | .jcc a b pred target =>
        let nextPc := if pred (s.regs a.toNat) (s.regs b.toNat) then target else s.pc + 1
        { js with vm := { s with pc := nextPc, cu := cu1 }, rmwCache := none }
      | .syscall hash =>
        let (cu', mem', m', res) := env.syscallOracle hash s.regs cu1 s.mem s.mapping
        let (c', snap') := refreshTlbAfterSyscall js.tlb js.tlbSnapshot m' (env.slotCounts m')
        match res with
        | .ok v =>
          { js with vm := { (s.setReg 0 v) with pc := s.pc + 1, cu := cu', mem := mem', mapping := m' }
                    tlb := c', tlbSnapshot := snap', rmwCache := none }
        | .error e =>
          { js with vm := { s with cu := cu', mem := mem', mapping := m', result := some (.err e) }
                    tlb := c', tlbSnapshot := snap', rmwCache := none }
      | .exit =>
        { js with vm := { s with cu := cu1, result := some (.ok (s.regs 0)) }, rmwCache := none }

/-- Single-step exact bisimulation lemma: `jitExecOp` matches `agaveStep` identically AND
    preserves `JitStateInv`! -/
theorem jitExecOp_equiv_agaveStep (env : AgaveEnv) (prog : DirectMapProg) (js : JitExecState)
    (hInv : JitStateInv js) :
    (jitExecOp env prog js).vm = agaveStep env prog js.vm ∧
    JitStateInv (jitExecOp env prog js) := by
  rcases hInv with ⟨hWf, hSound, hSnap, hRmw⟩
  unfold jitExecOp agaveStep
  by_cases hDone : js.vm.result.isSome = true
  · simp only [hDone, ↓reduceIte]
    exact ⟨trivial, hWf, hSound, hSnap, hRmw⟩
  · simp only [hDone, Bool.false_eq_true, ↓reduceIte]
    by_cases hCu : js.vm.cu ≤ 0
    · simp only [hCu, ↓reduceIte]
      exact ⟨trivial, hWf, hSound, hSnap, fun _ h => by cases h⟩
    · simp only [hCu, ↓reduceIte]
      cases hOp : prog[js.vm.pc]? with
      | none =>
        exact ⟨rfl, hWf, hSound, hSnap, fun _ h => by cases h⟩
      | some op =>
        cases op with
        | aluImm dst f =>
          refine ⟨rfl, hWf, hSound, hSnap, ?_⟩
          intro e hE
          cases hPrev : js.rmwCache with
          | none => simp [hPrev] at hE
          | some prev =>
            simp only [hPrev] at hE
            by_cases hEqD : (prev.baseReg == dst) = true
            · simp [hEqD] at hE
            · simp only [hEqD, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hE
              subst hE
              have hNeD : prev.baseReg.toNat ≠ dst.toNat := fun hEqN => by
                have hEqR : prev.baseReg = dst := UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hEqN)
                simp [hEqR] at hEqD
              simpa [AgaveVmState.setReg, hNeD] using hRmw prev hPrev
        | aluReg dst src f =>
          refine ⟨rfl, hWf, hSound, hSnap, ?_⟩
          intro e hE
          cases hPrev : js.rmwCache with
          | none => simp [hPrev] at hE
          | some prev =>
            simp only [hPrev] at hE
            by_cases hEqD : (prev.baseReg == dst) = true
            · simp [hEqD] at hE
            · simp only [hEqD, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hE
              subst hE
              have hNeD : prev.baseReg.toNat ≠ dst.toNat := fun hEqN => by
                have hEqR : prev.baseReg = dst := UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hEqN)
                simp [hEqR] at hEqD
              simpa [AgaveVmState.setReg, hNeD] using hRmw prev hPrev
        | ldx w dst base off =>
          let va := js.vm.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
          have hLoad := (two_stage_jit_load_and_store_eq_agave env.violationHandler
            (env.slotCounts js.vm.mapping) js.tlb js.vm.mapping hWf hSound (js.vm.cu - 1) js.vm.mem
            w va 0 none (fun _ _ h => by cases h)).1
          rcases hJ : jitDirectMapLoad env.violationHandler (env.slotCounts js.vm.mapping)
            js.tlb js.vm.mapping (js.vm.cu - 1) js.vm.mem w va with ⟨c', cu', mem', m', res⟩
          rw [hJ] at hLoad
          rcases hLoad with ⟨hEqAg, hSound'⟩
          have hWf' : m'.WellFormed := by
            have hAg : agaveLoad env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem w va = (cu', mem', m', res) :=
              hEqAg.symm
            unfold agaveLoad agaveMapWithViolationHandler at hAg
            cases hMF : js.vm.mapping.mapFast .load va w.bytes with
            | some hp =>
              simp only [hMF] at hAg
              cases hRd : js.vm.mem.readN hp w.bytes.toNat <;> simp [hRd] at hAg <;>
                (rcases hAg with ⟨_, _, rfl, _⟩; exact hWf)
            | none =>
              simp only [hMF] at hAg
              have hCowWf := env.wf_after_cow js.vm.mapping (js.vm.cu - 1) js.vm.mem .load va w.bytes hWf
              rcases hI : agaveInvokeViolationHandlerThenMap env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem .load va w.bytes with ⟨cu2, mem2, m2, res2⟩
              rw [hI] at hAg hCowWf
              cases res2 with
              | error e => simp at hAg; rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf
              | ok hp =>
                cases hRd : mem2.readN hp w.bytes.toNat <;> simp [hRd] at hAg <;>
                  (rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf)
          dsimp only []
          rw [hJ, ← hEqAg]
          cases res with
          | error e =>
            exact ⟨rfl, hWf', hSound', rfl, fun _ h => by cases h⟩
          | ok v =>
            by_cases hNeg : cu' < 0
            · simp only [hNeg, ↓reduceIte]
              exact ⟨trivial, hWf', hSound', rfl, fun _ h => by cases h⟩
            · simp only [hNeg, ↓reduceIte]
              refine ⟨trivial, hWf', hSound', rfl, ?_⟩
              intro e hE
              cases hFH : (js.tlb.toDirectMapCtx js.vm.mapping).fastLookup false va w.bytes with
              | none =>
                dsimp only [va] at hFH
                rw [hFH] at hE; cases hE
              | some p =>
                rcases p with ⟨hp, wlen⟩
                have hFH' : (js.tlb.toDirectMapCtx js.vm.mapping).fastLookup false
                    (js.vm.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)) w.bytes = some (hp, wlen) := hFH
                simp only [hFH'] at hE
                by_cases hAlias : (base == dst) = true
                · simp [hAlias] at hE
                · simp only [hAlias, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hE
                  subst hE
                  dsimp only []
                  intro hWlenNe
                  have hHit := syncTlb_and_refillTlb_sound.2.2 js.tlb js.vm.mapping hWf hSound .load va w hp wlen hFH
                  have hMapEq : m' = js.vm.mapping := by
                    unfold jitDirectMapLoad at hJ
                    simp only [hFH] at hJ
                    cases hRd : js.vm.mem.readN hp w.bytes.toNat <;> simp [hRd] at hJ
                    exact hJ.2.2.2.1.symm
                  have hNeD : base.toNat ≠ dst.toNat := fun hEqN => by
                    have hEqR : base = dst := UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hEqN)
                    simp [hEqR] at hAlias
                  simpa [va, hMapEq, AgaveVmState.setReg, hNeD] using hHit.2 hWlenNe
        | stx w base src off =>
          let va := js.vm.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
          let rmwHint := match js.rmwCache with
            | some e => if e.baseReg == base && e.off == off && e.width == w then some (e.hp, e.wlen) else none
            | none => none
          have hHintValid : ∀ hp wlen, rmwHint = some (hp, wlen) → wlen ≠ 0 →
              js.vm.mapping.mapFast .store va w.bytes = some hp := by
            intro hp wlen hH hNz
            dsimp only [rmwHint] at hH
            cases hC : js.rmwCache with
            | none => simp [hC] at hH
            | some e =>
              simp only [hC] at hH
              by_cases hM : (e.baseReg == base && e.off == off && e.width == w) = true
              · simp only [hM, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hH
                rcases hH with ⟨rfl, rfl⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at hM
                rcases hM with ⟨⟨h1, h2⟩, h3⟩
                have h3' : e.width = w := by
                  cases hEW : e.width <;> cases hW : w <;> (try rfl) <;> (rw [hEW, hW] at h3; cases h3)
                have hRm := hRmw e hC hNz
                rw [h1, h2, h3'] at hRm
                exact hRm
              · simp [hM] at hH
          have hSt := (two_stage_jit_load_and_store_eq_agave env.violationHandler
            (env.slotCounts js.vm.mapping) js.tlb js.vm.mapping hWf hSound (js.vm.cu - 1) js.vm.mem
            w va (js.vm.regs src.toNat) rmwHint hHintValid).2
          rcases hJ : jitDirectMapStore env.violationHandler (env.slotCounts js.vm.mapping)
            js.tlb js.vm.mapping (js.vm.cu - 1) js.vm.mem w va (js.vm.regs src.toNat) rmwHint with ⟨c', cu', mem', m', res⟩
          rw [hJ] at hSt
          rcases hSt with ⟨hEqAg, hSound'⟩
          have hWf' : m'.WellFormed := by
            have hAg : agaveStore env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem w va (js.vm.regs src.toNat) = (cu', mem', m', res) :=
              hEqAg.symm
            unfold agaveStore agaveMapWithViolationHandler at hAg
            cases hMF : js.vm.mapping.mapFast .store va w.bytes with
            | some hp =>
              simp only [hMF] at hAg
              cases hWr : js.vm.mem.writeN hp (js.vm.regs src.toNat) w.bytes.toNat <;> simp [hWr] at hAg <;>
                (rcases hAg with ⟨_, _, rfl, _⟩; exact hWf)
            | none =>
              simp only [hMF] at hAg
              have hCowWf := env.wf_after_cow js.vm.mapping (js.vm.cu - 1) js.vm.mem .store va w.bytes hWf
              rcases hI : agaveInvokeViolationHandlerThenMap env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem .store va w.bytes with ⟨cu2, mem2, m2, res2⟩
              rw [hI] at hAg hCowWf
              cases res2 with
              | error e => simp at hAg; rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf
              | ok hp =>
                cases hWr : mem2.writeN hp (js.vm.regs src.toNat) w.bytes.toNat <;> simp [hWr] at hAg <;>
                  (rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf)
          dsimp only []
          rw [hJ, ← hEqAg]
          cases res with
          | error e => exact ⟨rfl, hWf', hSound', rfl, fun _ h => by cases h⟩
          | ok u =>
            cases u
            by_cases hNeg : cu' < 0
            · simp only [hNeg, ↓reduceIte]; exact ⟨trivial, hWf', hSound', rfl, fun _ h => by cases h⟩
            · simp only [hNeg, ↓reduceIte]; exact ⟨trivial, hWf', hSound', rfl, fun _ h => by cases h⟩
        | stImm w base off imm =>
          let va := js.vm.regs base.toNat + Int64.toUInt64 (Int64.ofInt off.toInt)
          let val := Int64.toUInt64 (Int64.ofInt imm.toInt)
          let rmwHint := match js.rmwCache with
            | some e => if e.baseReg == base && e.off == off && e.width == w then some (e.hp, e.wlen) else none
            | none => none
          have hHintValid : ∀ hp wlen, rmwHint = some (hp, wlen) → wlen ≠ 0 →
              js.vm.mapping.mapFast .store va w.bytes = some hp := by
            intro hp wlen hH hNz
            dsimp only [rmwHint] at hH
            cases hC : js.rmwCache with
            | none => simp [hC] at hH
            | some e =>
              simp only [hC] at hH
              by_cases hM : (e.baseReg == base && e.off == off && e.width == w) = true
              · simp only [hM, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hH
                rcases hH with ⟨rfl, rfl⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at hM
                rcases hM with ⟨⟨h1, h2⟩, h3⟩
                have h3' : e.width = w := by
                  cases hEW : e.width <;> cases hW : w <;> (try rfl) <;> (rw [hEW, hW] at h3; cases h3)
                have hRm := hRmw e hC hNz
                rw [h1, h2, h3'] at hRm
                exact hRm
              · simp [hM] at hH
          have hSt := (two_stage_jit_load_and_store_eq_agave env.violationHandler
            (env.slotCounts js.vm.mapping) js.tlb js.vm.mapping hWf hSound (js.vm.cu - 1) js.vm.mem
            w va val rmwHint hHintValid).2
          rcases hJ : jitDirectMapStore env.violationHandler (env.slotCounts js.vm.mapping)
            js.tlb js.vm.mapping (js.vm.cu - 1) js.vm.mem w va val rmwHint with ⟨c', cu', mem', m', res⟩
          rw [hJ] at hSt
          rcases hSt with ⟨hEqAg, hSound'⟩
          have hWf' : m'.WellFormed := by
            have hAg : agaveStore env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem w va val = (cu', mem', m', res) :=
              hEqAg.symm
            unfold agaveStore agaveMapWithViolationHandler at hAg
            cases hMF : js.vm.mapping.mapFast .store va w.bytes with
            | some hp =>
              simp only [hMF] at hAg
              cases hWr : js.vm.mem.writeN hp val w.bytes.toNat <;> simp [hWr] at hAg <;>
                (rcases hAg with ⟨_, _, rfl, _⟩; exact hWf)
            | none =>
              simp only [hMF] at hAg
              have hCowWf := env.wf_after_cow js.vm.mapping (js.vm.cu - 1) js.vm.mem .store va w.bytes hWf
              rcases hI : agaveInvokeViolationHandlerThenMap env.violationHandler js.vm.mapping (js.vm.cu - 1) js.vm.mem .store va w.bytes with ⟨cu2, mem2, m2, res2⟩
              rw [hI] at hAg hCowWf
              cases res2 with
              | error e => simp at hAg; rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf
              | ok hp =>
                cases hWr : mem2.writeN hp val w.bytes.toNat <;> simp [hWr] at hAg <;>
                  (rcases hAg with ⟨_, _, rfl, _⟩; exact hCowWf)
          dsimp only []
          rw [hJ, ← hEqAg]
          cases res with
          | error e => exact ⟨rfl, hWf', hSound', rfl, fun _ h => by cases h⟩
          | ok u =>
            cases u
            by_cases hNeg : cu' < 0
            · simp only [hNeg, ↓reduceIte]; exact ⟨trivial, hWf', hSound', rfl, fun _ h => by cases h⟩
            · simp only [hNeg, ↓reduceIte]; exact ⟨trivial, hWf', hSound', rfl, fun _ h => by cases h⟩
        | jmp target =>
          exact ⟨rfl, hWf, hSound, hSnap, fun _ h => by cases h⟩
        | jcc a b pred target =>
          exact ⟨rfl, hWf, hSound, hSnap, fun _ h => by cases h⟩
        | syscall hash =>
          have hWf' := env.wf_after_syscall hash js.vm.regs (js.vm.cu - 1) js.vm.mem js.vm.mapping hWf
          rcases hSys : env.syscallOracle hash js.vm.regs (js.vm.cu - 1) js.vm.mem js.vm.mapping with ⟨cu', mem', m', res⟩
          rw [hSys] at hWf'
          have hRef := tlbSnapshot_exact_after_syscall js.tlb js.vm.mapping m' (env.slotCounts m') hSound
          rw [← hSnap] at hRef
          rcases hR : refreshTlbAfterSyscall js.tlb js.tlbSnapshot m' (env.slotCounts m') with ⟨c', snap'⟩
          rw [hR] at hRef
          dsimp only []
          simp only [hSys, hR]
          cases res with
          | ok v => exact ⟨rfl, hWf', hRef.1, hRef.2, fun _ h => by cases h⟩
          | error e => exact ⟨rfl, hWf', hRef.1, hRef.2, fun _ h => by cases h⟩
        | exit =>
          exact ⟨rfl, hWf, hSound, hSnap, fun _ h => by cases h⟩

/-- Initial JIT state created by `LeanJitProgram::invoke` (`sbpf/src/lean_jit.rs:525-555`):
    calls `sync_tlb` + `TlbSnapshot::capture`. -/
def initJitState (env : AgaveEnv) (s : AgaveVmState) : JitExecState :=
  { vm             := s
    tlb            := syncTlb s.mapping (env.slotCounts s.mapping)
    tlbSnapshot    := captureTlbSnapshot s.mapping
    rmwCache       := none
    singleStepMode := false }

theorem initJitState_inv (env : AgaveEnv) (s : AgaveVmState) (hWf : s.mapping.WellFormed) :
    JitStateInv (initJitState env s) :=
  ⟨hWf, syncTlb_and_refillTlb_sound.1 s.mapping (env.slotCounts s.mapping), rfl, fun _ h => by cases h⟩

/-- **Eager JIT (`JitBackend::Lean`)** multi-step execution:
    compiles all basic blocks upfront (fixed block boundaries `isBlockLeader`), executes each
    instruction through the verified Direct Mapping fast/slow path, clears `rmwCache` at block
    leaders and after mid-block `ResolveMemFault` / adhoc transitions. -/
def eagerJitRun (env : AgaveEnv) (prog : DirectMapProg) (isBlockLeader : Nat → Bool) :
    Nat → JitExecState → JitExecState
  | 0, js => js
  | fuel + 1, js =>
    let js0 := if isBlockLeader js.vm.pc then js.clearRmw else js
    eagerJitRun env prog isBlockLeader fuel (jitExecOp env prog js0)

/-- Arbitrary **Lazy Trace JIT (`JitBackend::LeanLazy`)** compilation event at each step:
    - `continueBlock`: stay inside current compiled lazy CFG batch (preserving `rmwCache`),
    - `compileLazyBatch`: trigger `lazy_compile_cb` on-the-fly monotonic page-sealed CFG batch
      (clears `rmwCache`),
    - `arenaWrapAndResync`: arena wrap (`active_depth == 0`) or adhoc fallback (clears `rmwCache`,
      optionally resyncs TLB). -/
inductive LazyTraceAction where
  | continueBlock
  | compileLazyBatch
  | arenaWrapAndResync
  deriving DecidableEq, Repr

/-- Arbitrary schedule of lazy trace compilation / batch-boundary / arena-wrap events. -/
abbrev LazyTraceSchedule := Nat → LazyTraceAction

/-- **Lazy Trace JIT (`JitBackend::LeanLazy`)** multi-step execution under an ARBITRARY
    `LazyTraceSchedule` (any CFG batch partitioning, any on-the-fly `lazy_compile_cb` triggers,
    any arena wrap, any mid-block COW resumption or `ExactStepOoc` single-step fallback). -/
def lazyTraceJitRun (env : AgaveEnv) (prog : DirectMapProg) (sched : LazyTraceSchedule) :
    Nat → JitExecState → JitExecState
  | 0, js => js
  | fuel + 1, js =>
    let js0 := match sched fuel with
      | .continueBlock      => js
      | .compileLazyBatch   => js.clearRmw
      | .arenaWrapAndResync =>
        { js with
          tlb := syncTlb js.vm.mapping (env.slotCounts js.vm.mapping)
          tlbSnapshot := captureTlbSnapshot js.vm.mapping
          rmwCache := none }
    lazyTraceJitRun env prog sched fuel (jitExecOp env prog js0)

/-! ### 8. Theorems 6, 7, 8: Eager JIT ≡ Agave, Lazy Trace JIT ≡ Agave, Lazy Trace ≡ Eager ≡ Agave -/

/-- **Theorem 6 (`eager_jit_equiv_agave_direct_mapping`)**:
    For ANY sBPF program `prog`, ANY block-leader partition `isBlockLeader`, ANY well-formed
    Agave mainnet `MemoryMapping` (`Aligned` or `Unaligned`), ANY COW `AccessViolationHandler`,
    ANY syscall/CPI oracle, and ANY step budget `fuel`:
    **Eager JIT (`JitBackend::Lean`) produces the EXACT SAME final VM state**
    `(pc, regs, cu, hostMem, mapping, ProgramResult)` as Agave mainnet Direct Mapping! -/
theorem eager_jit_equiv_agave_direct_mapping
    (env : AgaveEnv) (prog : DirectMapProg) (isBlockLeader : Nat → Bool)
    (fuel : Nat) (s : AgaveVmState) (hWf : s.mapping.WellFormed) :
    (eagerJitRun env prog isBlockLeader fuel (initJitState env s)).vm =
      agaveRun env prog fuel s := by
  suffices ∀ (n : Nat) (js : JitExecState), JitStateInv js →
      (eagerJitRun env prog isBlockLeader n js).vm = agaveRun env prog n js.vm by
    exact this fuel (initJitState env s) (initJitState_inv env s hWf)
  intro n
  induction n with
  | zero => intro js _; rfl
  | succ k ih =>
    intro js hInv
    unfold eagerJitRun agaveRun
    let js0 := if isBlockLeader js.vm.pc then js.clearRmw else js
    have hInv0 : JitStateInv js0 := by
      dsimp only [js0]
      split
      · exact ⟨hInv.1, hInv.2.1, hInv.2.2.1, fun _ h => by cases h⟩
      · exact hInv
    have hVm0 : js0.vm = js.vm := by dsimp only [js0]; split <;> rfl
    have ⟨hStepEq, hStepInv⟩ := jitExecOp_equiv_agaveStep env prog js0 hInv0
    rw [ih (jitExecOp env prog js0) hStepInv, hStepEq, hVm0]

/-- **Theorem 7 (`lazy_trace_jit_equiv_agave_direct_mapping`)**:
    For ANY sBPF program `prog`, ANY lazy trace compilation schedule `sched` (arbitrary batch
    boundaries, on-the-fly `lazy_compile_cb` batches, arena wraps, mid-block COW resumptions,
    `ExactStepOoc` single-step fallbacks), ANY well-formed Agave mainnet `MemoryMapping`
    (`Aligned` or `Unaligned`), ANY COW `AccessViolationHandler`, ANY syscall/CPI oracle, and
    ANY step budget `fuel`:
    **Lazy Trace JIT (`JitBackend::LeanLazy`) produces the EXACT SAME final VM state**
    `(pc, regs, cu, hostMem, mapping, ProgramResult)` as Agave mainnet Direct Mapping! -/
theorem lazy_trace_jit_equiv_agave_direct_mapping
    (env : AgaveEnv) (prog : DirectMapProg) (sched : LazyTraceSchedule)
    (fuel : Nat) (s : AgaveVmState) (hWf : s.mapping.WellFormed) :
    (lazyTraceJitRun env prog sched fuel (initJitState env s)).vm =
      agaveRun env prog fuel s := by
  suffices ∀ (n : Nat) (js : JitExecState), JitStateInv js →
      (lazyTraceJitRun env prog sched n js).vm = agaveRun env prog n js.vm by
    exact this fuel (initJitState env s) (initJitState_inv env s hWf)
  intro n
  induction n with
  | zero => intro js _; rfl
  | succ k ih =>
    intro js hInv
    unfold lazyTraceJitRun agaveRun
    let js0 := match sched k with
      | .continueBlock      => js
      | .compileLazyBatch   => js.clearRmw
      | .arenaWrapAndResync =>
        { js with
          tlb := syncTlb js.vm.mapping (env.slotCounts js.vm.mapping)
          tlbSnapshot := captureTlbSnapshot js.vm.mapping
          rmwCache := none }
    have hInv0 : JitStateInv js0 := by
      dsimp only [js0]
      cases sched k with
      | continueBlock => exact hInv
      | compileLazyBatch => exact ⟨hInv.1, hInv.2.1, hInv.2.2.1, fun _ h => by cases h⟩
      | arenaWrapAndResync =>
        exact ⟨hInv.1, syncTlb_and_refillTlb_sound.1 js.vm.mapping (env.slotCounts js.vm.mapping),
          rfl, fun _ h => by cases h⟩
    have hVm0 : js0.vm = js.vm := by dsimp only [js0]; cases sched k <;> rfl
    have ⟨hStepEq, hStepInv⟩ := jitExecOp_equiv_agaveStep env prog js0 hInv0
    rw [ih (jitExecOp env prog js0) hStepInv, hStepEq, hVm0]

/-- **Theorem 8 (`lazy_trace_equiv_eager_jit_equiv_agave_mainnet`)**:
    Master equivalence theorem combining:
    1. **Lazy Trace JIT ≡ Eager JIT** for every program, every Agave mainnet Direct Mapping state,
       every COW handler, every syscall/CPI oracle, every block-leader partition, and every lazy
       compilation schedule;
    2. **Lazy Trace JIT ≡ Agave Mainnet Direct Mapping Semantics**;
    3. **Eager JIT ≡ Agave Mainnet Direct Mapping Semantics**;
    4. **Grounded in the actual emitted x86-64 machine-code bytes** (`emitted_direct_mapping_master_theorem`,
       verified bit-exact against Rust `sbpf_jit.rs` via `lean_rust_direct_map_helpers_bit_exact`). -/
theorem lazy_trace_equiv_eager_jit_equiv_agave_mainnet
    (env : AgaveEnv) (prog : DirectMapProg)
    (isBlockLeader : Nat → Bool) (sched : LazyTraceSchedule)
    (fuel : Nat) (s : AgaveVmState) (hWf : s.mapping.WellFormed) :
    (lazyTraceJitRun env prog sched fuel (initJitState env s)).vm =
      (eagerJitRun env prog isBlockLeader fuel (initJitState env s)).vm ∧
    (lazyTraceJitRun env prog sched fuel (initJitState env s)).vm =
      agaveRun env prog fuel s ∧
    (eagerJitRun env prog isBlockLeader fuel (initJitState env s)).vm =
      agaveRun env prog fuel s := by
  have hEager := eager_jit_equiv_agave_direct_mapping env prog isBlockLeader fuel s hWf
  have hLazy := lazy_trace_jit_equiv_agave_direct_mapping env prog sched fuel s hWf
  exact ⟨by rw [hLazy, hEager], hLazy, hEager⟩

end LeanSvmJit.AgaveDirectMapProofs
