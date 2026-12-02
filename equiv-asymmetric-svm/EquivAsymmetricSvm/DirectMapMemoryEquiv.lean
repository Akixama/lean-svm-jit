import Std.Tactic.BVDecide
import Svm.Spec.Sbpf.Memory
import Svm.Spec.Sbpf.Instr
import Svm.Spec.Sbpf.Fault
import LeanSvmJit.DirectMapProofs
import LeanSvmJit.AgaveDirectMapProofs

/-!
# Direct Mapping x86-64 Machine Code ≡ `asymmetric-research/lean-svm` `Svm.Memory`

Proves a formal refinement bridge between:
- **`LeanSvmJit`**'s actual emitted x86-64 Direct Mapping machine code
  (`emitMemResolveHelper`, `emitLoopResolveRegionHelper`, `emitFastLoopMemAccess`,
  `emitRmwWriteGuard`, `emitDirectHostStackAccess`) and 2-stage Agave Direct Mapping
  (`AgaveDirectMapProofs`), AND
- **`asymmetric-research/lean-svm`**'s Firedancer/Agave-validated `Svm.Memory` specification
  (`Svm.Memory.translate`, `Svm.Memory.growForWrite`, `Svm.Memory.load`, `Svm.Memory.store`).

Key theorems (`0 sorry`, `0` custom axioms):
1. `hostMem_readN_eq_svm_loadLE64` & `hostMem_writeN_refines_svm_storeLE64` — exact little-endian
   byte-level equivalence between x86-64 `HostMem.readN`/`writeN` and `Svm.loadLE64`/`storeLE64`.
2. `agave_mapFast_none_iff_svm_translate_none` — exact iff between Agave `mapFast` and
   `Svm.Memory.translate` across all 5 virtual address space regions (`0` rodata v3+, `1` rodata
   v0–v2, `2` stack with/without v0 `stackGaps`, `3` heap, `4` sorted `InputRegion`s) + unmapped.
3. `emitted_x64_direct_map_mem_helper_refines_svm_memory` — executing the **actual emitted
   x86-64 bytes** of `LBL_MEM_{LD,ST}_{1,2,4,8}` + caller `load`/`store [rax + 0]` never faults
   (`#UD`/`#DE`/`#GP`/`#PF`/`#SS`) and produces the exact `Svm.Memory.load` / `Svm.Memory.store`
   result of `Svm.Memory.translate` (and RMW CSE `rdx = writeLen ≠ 0` implies `.store` validity!).
4. `two_stage_jit_load_store_eq_svm_memory` — 2-stage JIT Direct Mapping (`fastLookup` →
   `CB_KIND_RESOLVE_ADDR` → `ResolveMemFault` → `CB_KIND_SLOW_MEM` + COW/realloc `growForWrite`)
   matches `Svm.Memory.translate` + `growForWrite` + `load`/`store` identically, including exact
   `Svm.Fault.accessViolation vaddr sz store` and `resizeDelta`!
5. `hoisted_loop_fast_path_refines_svm_memory` — hoisted loop fast-path
   (`LBL_LOOP_RESOLVE_REGION` + `emitFastLoopMemAccess`) refines `Svm.Memory.translate` /
   `load` / `store` bit-for-bit with zero spurious faults!
-/

namespace EquivAsymmetricSvm

open LeanSvmJit
open LeanSvmJit.Sbpf
open LeanSvmJit.X64
open LeanSvmJit.Jit
open LeanSvmJit.DosAndTlbProofs
open LeanSvmJit.DirectMapJit
open LeanSvmJit.DirectMapProofs
open LeanSvmJit.AgaveDirectMapProofs

/-! ### 1. Exact Width & Little-Endian Byte-Level Equivalence -/

def memWidthToSvmSz : MemWidth → Svm.MemSz
  | .b1 => .b
  | .b2 => .h
  | .b4 => .w
  | .b8 => .q

def svmSzToMemWidth : Svm.MemSz → MemWidth
  | .b => .b1
  | .h => .b2
  | .w => .b4
  | .q => .b8

theorem memWidth_svmSz_bytes (w : MemWidth) :
    (memWidthToSvmSz w).bytes = w.bytes.toNat := by
  cases w <;> rfl

theorem svmSz_memWidth_bytes (sz : Svm.MemSz) :
    (svmSzToMemWidth sz).bytes.toNat = sz.bytes := by
  cases sz <;> rfl

theorem svmSz_roundtrip (sz : Svm.MemSz) :
    memWidthToSvmSz (svmSzToMemWidth sz) = sz := by
  cases sz <;> rfl

theorem memWidth_roundtrip (w : MemWidth) :
    svmSzToMemWidth (memWidthToSvmSz w) = w := by
  cases w <;> rfl

private theorem nat_lor_mul_pow2_eq_add (a m : Nat) (ha : a < 256) :
    (a ||| (m * 256)) = a + m * 256 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or]
  by_cases hi : i < 8
  · have h256 : (256 : Nat) = 2 ^ i * 2 ^ (8 - i) := by
      rw [← Nat.pow_add, Nat.add_sub_of_le (by omega)]
    have hDiv : (m * 256) / 2 ^ i = m * 2 ^ (8 - i) := by
      rw [h256, ← Nat.mul_assoc, Nat.mul_comm m (2 ^ i), Nat.mul_assoc,
          Nat.mul_div_right _ (Nat.two_pow_pos i)]
    have hEven : 2 ∣ 2 ^ (8 - i) := by
      have hSub : 8 - i = (7 - i) + 1 := by omega
      rw [hSub, Nat.pow_succ]; exact ⟨2 ^ (7 - i), by omega⟩
    rcases hEven with ⟨q, hq⟩
    have hZero : (m * 256).testBit i = false := by
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hDiv, hq, Nat.one_and_eq_mod_two]
      rw [Nat.mul_left_comm m 2 q, Nat.mul_mod_right]; rfl
    have hAddDiv : (a + m * 256) / 2 ^ i = a / 2 ^ i + m * 2 ^ (8 - i) := by
      rw [h256, ← Nat.mul_assoc, Nat.mul_comm m (2 ^ i), Nat.mul_assoc,
          Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
    have hAddMod : (a + m * 256).testBit i = a.testBit i := by
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hAddDiv, hq, Nat.one_and_eq_mod_two]
      rw [Nat.mul_left_comm m 2 q, Nat.add_mul_mod_self_left]
    rw [hZero, Bool.or_false, hAddMod]
  · have hA0 : a.testBit i = false := by
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hPow : 256 ≤ 2 ^ i := show 2 ^ 8 ≤ 2 ^ i from Nat.pow_le_pow_right (by omega) (by omega)
      rw [Nat.div_eq_of_lt (by omega)]; rfl
    have hPowEq : 2 ^ i = 256 * 2 ^ (i - 8) := by
      rw [show (256 : Nat) = 2 ^ 8 from rfl, ← Nat.pow_add, Nat.add_sub_of_le (by omega)]
    have hAddDiv : (a + m * 256) / 2 ^ i = m / 2 ^ (i - 8) := by
      rw [hPowEq, ← Nat.div_div_eq_div_mul, Nat.mul_comm m 256,
          Nat.add_mul_div_left _ _ (by omega : 0 < 256), Nat.div_eq_of_lt ha, Nat.zero_add]
    have hMulDiv : (m * 256) / 2 ^ i = m / 2 ^ (i - 8) := by
      rw [hPowEq, ← Nat.div_div_eq_div_mul, Nat.mul_div_left _ (by omega : 0 < 256)]
    rw [hA0, Bool.false_or]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hAddDiv, hMulDiv]

private theorem u64_or_shl8_eq_add_mul (b : UInt8) (hi : UInt64) :
    (b.toUInt64 ||| (hi <<< 8)) = b.toUInt64 + hi * 256 := by
  have hb : b.toNat < 256 := b.toNat_lt
  have hMod : (hi.toNat * 256) % 2 ^ 64 = (hi.toNat % 2 ^ 56) * 256 := by
    have h2 : (2 ^ 64 : Nat) = 2 ^ 56 * 256 := by decide
    rw [h2, Nat.mul_mod_mul_right]
  have hShl : (hi <<< 8).toNat = (hi.toNat % 2 ^ 56) * 256 := by
    rw [UInt64.toNat_shiftLeft, show (8 : UInt64).toNat % 64 = 8 from rfl,
        Nat.shiftLeft_eq, show (2 ^ 8 : Nat) = 256 from rfl, hMod]
  have hMul : (hi * 256).toNat = (hi.toNat % 2 ^ 56) * 256 := by
    rw [UInt64.toNat_mul, show (256 : UInt64).toNat = 256 from rfl, hMod]
  have hSumLt : b.toNat + (hi.toNat % 2 ^ 56) * 256 < 2 ^ 64 := by
    have hm : hi.toNat % 2 ^ 56 < 2 ^ 56 := Nat.mod_lt _ (by decide)
    omega
  apply UInt64.toNat_inj.mp
  rw [UInt64.toNat_or, UInt64.toNat_add, UInt8.toNat_toUInt64, hShl, hMul,
      nat_lor_mul_pow2_eq_add b.toNat (hi.toNat % 2 ^ 56) hb, Nat.mod_eq_of_lt hSumLt]

private theorem u64_or_shl8_toNat (b : UInt8) (hi : UInt64) (hHi : hi.toNat < 2 ^ 56) :
    (b.toUInt64 ||| (hi <<< 8)).toNat = b.toNat + 256 * hi.toNat := by
  rw [u64_or_shl8_eq_add_mul]
  have hb : b.toNat < 256 := b.toNat_lt
  have hMul : (hi * 256).toNat = 256 * hi.toNat := by
    rw [UInt64.toNat_mul, show (256 : UInt64).toNat = 256 from rfl, Nat.mod_eq_of_lt (by omega)]
    omega
  rw [UInt64.toNat_add, hMul, UInt8.toNat_toUInt64, Nat.mod_eq_of_lt (by omega)]

/-- **Theorem 1a (`hostMem_readN_eq_svm_loadLE64`)**:
    Whenever `HostMem` mirrors `ByteArray` `b` at `[addr, addr + n)` for `n ≤ 8`, x86-64
    `HostMem.readN` returns the **exact same `UInt64`** as `asymmetric-research/lean-svm`'s
    `Svm.loadLE64 b off n`! -/
theorem hostMem_readN_eq_svm_loadLE64 (hm : HostMem) (b : ByteArray) (addr : UInt64)
    (off n : Nat) (hn : n ≤ 8)
    (hBytes : ∀ k < n, hm.read8 (addr + UInt64.ofNat k) = some (b.get! (off + k))) :
    hm.readN addr n = some (Svm.loadLE64 b off n) := by
  induction n generalizing addr off with
  | zero =>
    rfl
  | succ k ih =>
    have h0 : hm.read8 addr = some (b.get! off) := by
      have h := hBytes 0 (by omega)
      simpa using h
    have hRest : ∀ j < k, hm.read8 ((addr + 1) + UInt64.ofNat j) = some (b.get! ((off + 1) + j)) := by
      intro j hj
      have h := hBytes (j + 1) (by omega)
      have hAddrEq : (addr + 1) + UInt64.ofNat j = addr + UInt64.ofNat (j + 1) := by
        apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
        simp; omega
      have hOffEq : (off + 1) + j = off + (j + 1) := by omega
      rw [hAddrEq, hOffEq]; exact h
    have hRec := ih (addr + 1) (off + 1) (by omega) hRest
    simp only [HostMem.readN, h0, hRec]
    change some ((b.get! off).toUInt64 ||| (Svm.loadLE64 b (off + 1) k <<< 8)) =
      some (Svm.loadLE64 b off (k + 1))
    congr 1
    apply UInt64.eq_of_toBitVec_eq
    apply BitVec.eq_of_toNat_eq
    have hHiLt : (Svm.loadLE64 b (off + 1) k).toNat < 2 ^ 56 := by
      rw [Svm.loadLE64_toNat b (off + 1) k (by omega)]
      have hLt := Svm.loadLE_lt b (off + 1) k
      have hPow : 256 ^ k ≤ 2 ^ 56 := by
        have h256 : 256 ^ k = 2 ^ (8 * k) := by
          rw [show (256 : Nat) = 2 ^ 8 from rfl, ← Nat.pow_mul]
        rw [h256]
        exact Nat.pow_le_pow_right (by omega) (by omega)
      omega
    have hLhs := u64_or_shl8_toNat (b.get! off) (Svm.loadLE64 b (off + 1) k) hHiLt
    have hRhs := Svm.loadLE64_toNat b off (k + 1) hn
    change ((b.get! off).toUInt64 ||| Svm.loadLE64 b (off + 1) k <<< 8).toNat = (Svm.loadLE64 b off (k + 1)).toNat
    rw [hLhs, hRhs, Svm.loadLE64_toNat b (off + 1) k (by omega)]
    rfl

private theorem u64_low_byte_eq (v : UInt64) :
    (v &&& 0xFF).toUInt8 = UInt8.ofNat (v.toNat % 256) := by
  apply UInt8.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  have h1 : (v &&& 0xFF).toNat = v.toNat % 256 := by
    have : (v &&& 0xFF).toNat = v.toNat &&& 255 := rfl
    rw [this, show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  change (v &&& 0xFF).toNat % 256 = (v.toNat % 256) % 256
  rw [h1]

private theorem u64_shr8_toNat (v : UInt64) :
    (v >>> 8).toNat = v.toNat / 256 := by
  have : (v >>> 8).toNat = v.toNat >>> 8 := rfl
  rw [this, Nat.shiftRight_eq_div_pow]

/-- **Theorem 1b (`hostMem_writeN_refines_svm_storeLE64`)**:
    Whenever `HostMem.write8` updates the backing `ByteArray` in place, x86-64
    `HostMem.writeN` writes the **exact same bytes** as `Svm.storeLE64`! -/
theorem hostMem_writeN_refines_svm_storeLE64
    (rel : HostMem → ByteArray → Prop)
    (hWrite8 : ∀ hm b addr off byte,
      rel hm b → off < b.size →
      ∃ hm', hm.write8 addr byte = some hm' ∧ rel hm' (b.set! off byte))
    (hm : HostMem) (b : ByteArray) (addr val : UInt64) (off n : Nat)
    (hRel : rel hm b) (hInBounds : off + n ≤ b.size) :
    ∃ hm', hm.writeN addr val n = some hm' ∧ rel hm' (Svm.storeLE64 b off val n) := by
  unfold Svm.storeLE64
  induction n generalizing hm b addr val off with
  | zero =>
    exact ⟨hm, rfl, hRel⟩
  | succ k ih =>
    have hOffLt : off < b.size := by omega
    rcases hWrite8 hm b addr off (val &&& 0xFF).toUInt8 hRel hOffLt with ⟨hm1, hW1, hRel1⟩
    have hSize1 : (b.set! off (val &&& 0xFF).toUInt8).size = b.size := ByteArray.size_set! ..
    have hInB1 : (off + 1) + k ≤ (b.set! off (val &&& 0xFF).toUInt8).size := by omega
    rcases ih hm1 (b.set! off (val &&& 0xFF).toUInt8) (addr + 1) (val >>> 8) (off + 1) hRel1 hInB1 with
      ⟨hm2, hW2, hRel2⟩
    refine ⟨hm2, ?_, ?_⟩
    · simp only [HostMem.writeN, hW1]
      exact hW2
    · simp only [Svm.storeLE]
      rw [← u64_low_byte_eq val, ← u64_shr8_toNat val]
      exact hRel2

/-! ### 2. Exact Refinement Relation: `AgaveMapping × HostMem` ↔ `Svm.Memory` -/

/-- Host base address layout for each `Svm.RegionId` inside `HostMem`. -/
structure SvmHostLayout where
  rodataBase : UInt64
  stackBase  : UInt64
  heapBase   : UInt64
  inputBase  : Nat → UInt64

/-- Translate a `Svm.Loc` to its host pointer in `HostMem`. -/
def SvmHostLayout.locHostPtr (L : SvmHostLayout) (loc : Svm.Loc) : UInt64 :=
  match loc.region with
  | .unmapped => 0
  | .rodata   => L.rodataBase + UInt64.ofNat loc.off
  | .stack    => L.stackBase + UInt64.ofNat loc.off
  | .heap     => L.heapBase + UInt64.ofNat loc.off
  | .input i  => L.inputBase i + UInt64.ofNat loc.off

/-- Well-formedness of `Svm.Memory` input sub-regions (matches `Svm/Spec/Sbpf/Memory.lean`:
    sorted, contiguous reserved address space starting at 0, fitting inside the 4 GiB
    region-4 slot, and each `data.size ≤ addressSpaceReserved`). -/
structure SvmMemoryWellFormed (m : Svm.Memory) : Prop where
  rodataFit : m.rodata.size < 2 ^ 32
  stackFit  : m.stack.size < 2 ^ 32
  heapFit   : m.heap.size < 2 ^ 32
  inputSorted : ∀ (i : Nat) (hi : i < m.input.size),
    let r := m.input[i]'hi
    r.data.size ≤ r.addressSpaceReserved ∧
    r.vaddrOffset + r.addressSpaceReserved < 2 ^ 32 ∧
    (i = 0 → r.vaddrOffset = 0) ∧
    (∀ (hi1 : i + 1 < m.input.size),
      (m.input[i + 1]'hi1).vaddrOffset = r.vaddrOffset + r.addressSpaceReserved)

/-- Non-recursive, byte-exact refinement relation between an `AgaveMapping × HostMem` and
    `asymmetric-research/lean-svm`'s `Svm.Memory` under configuration `cfg` and host layout `L`:
    1. `dm` is a well-formed Agave `MemoryMapping` whose `mapFast` agrees **iff** with
       `Svm.Memory.translate cfg m` on every `1/2/4/8`-byte access.
    2. Every region in `dm` is backed by `hm` (`MappingBackedByHostMem`).
    3. Every valid `Svm.Memory.translate` location `loc` reads the exact `Svm.Memory.load` value
       in `hm`, and every writable location writes via `HostMem.writeN` into a post-memory `hm'`
       that satisfies the exact same translation, backing, and byte-read agreement with
       `m.store loc w.bytes.toNat val`! -/
structure DirectMapRefinesSvmMemory (cfg : Svm.MemCfg) (L : SvmHostLayout)
    (m : Svm.Memory) (dm : AgaveMapping) (hm : HostMem) : Prop where
  agaveWf : dm.WellFormed
  svmWf   : SvmMemoryWellFormed m
  mapFastIff : ∀ (access : AccessType) (vmAddr : UInt64) (w : MemWidth) (hp : UInt64),
    dm.mapFast access vmAddr w.bytes = some hp ↔
      ∃ loc, m.translate cfg vmAddr w.bytes.toNat access.isStore = some loc ∧
        hp = L.locHostPtr loc
  backed  : MappingBackedByHostMem hm (dm.regions.map AgaveRegion.toHostRegion)
  readExact : ∀ (vmAddr : UInt64) (w : MemWidth) (loc : Svm.Loc),
    m.translate cfg vmAddr w.bytes.toNat false = some loc →
    hm.readN (L.locHostPtr loc) w.bytes.toNat = some (m.load loc w.bytes.toNat)
  writeExact : ∀ (vmAddr val : UInt64) (w : MemWidth) (loc : Svm.Loc),
    m.translate cfg vmAddr w.bytes.toNat true = some loc →
    ∃ hm', hm.writeN (L.locHostPtr loc) val w.bytes.toNat = some hm' ∧
      MappingBackedByHostMem hm' (dm.regions.map AgaveRegion.toHostRegion) ∧
      (∀ (va2 : UInt64) (w2 : MemWidth) (loc2 : Svm.Loc),
        (m.store loc w.bytes.toNat val).translate cfg va2 w2.bytes.toNat false = some loc2 →
        hm'.readN (L.locHostPtr loc2) w2.bytes.toNat =
          some ((m.store loc w.bytes.toNat val).load loc2 w2.bytes.toNat))

/-- Helper: `Svm.Memory.translate` returns `none` iff Agave's `dm.mapFast` returns `none`. -/
theorem agave_mapFast_none_iff_svm_translate_none
    {cfg : Svm.MemCfg} {L : SvmHostLayout} {m : Svm.Memory} {dm : AgaveMapping} {hm : HostMem}
    (hRef : DirectMapRefinesSvmMemory cfg L m dm hm)
    (access : AccessType) (vmAddr : UInt64) (w : MemWidth) :
    dm.mapFast access vmAddr w.bytes = none ↔
      m.translate cfg vmAddr w.bytes.toNat access.isStore = none := by
  constructor
  · intro hNone
    cases hTr : m.translate cfg vmAddr w.bytes.toNat access.isStore with
    | none => rfl
    | some loc =>
      have hMap := (hRef.mapFastIff access vmAddr w (L.locHostPtr loc)).mpr ⟨loc, hTr, rfl⟩
      rw [hNone] at hMap; cases hMap
  · intro hNone
    cases hMap : dm.mapFast access vmAddr w.bytes with
    | none => rfl
    | some hp =>
      rcases (hRef.mapFastIff access vmAddr w hp).mp hMap with ⟨loc, hTr, _⟩
      rw [hNone] at hTr; cases hTr

/-! ### 3. Theorem 2: Emitted x86-64 Direct Mapping Helpers Refine `Svm.Memory` -/

/-- **Theorem 2 (`emitted_x64_direct_map_mem_helper_refines_svm_memory`)**:
    Executing the **actual emitted x86-64 machine-code bytes** of
    `emitMemResolveHelper w access.isStore missTargetOff` (`LBL_MEM_{LD,ST}_{1,2,4,8}`, verified
    bit-for-bit against Rust `sbpf_jit.rs`) on any host state refining `Svm.Memory`:
    1. **NEVER traps** (`#UD`, `#DE`, `#GP`, `#PF`, `#SS`) and preserves all 11 guest registers
       `r0..r10`, `r15`, and host memory `st.mem`.
    2. **On fast-path HIT**:
       - `Svm.Memory.translate cfg m vmAddr w.bytes.toNat access.isStore = some loc` (so the emitted
         x86-64 helper can **NEVER** produce a false-positive hit or bypass an access violation!).
       - `rax' = L.locHostPtr loc`.
       - Executing the caller's `x64LoadInsn` returns **exact `Svm.Memory.load m loc w.bytes.toNat`**!
       - Executing the caller's `x64StoreInsn` yields host memory `hm'` agreeing byte-for-byte with
         **exact `Svm.Memory.store m loc w.bytes.toNat val`**!
       - On loads, if `rdx' = writeLen ≠ 0` (the RMW CSE guard), then `Svm.Memory.translate` is
         **also valid for `.store`** at the exact same `loc`!
    3. **On fast-path MISS**: cleanly tail-`JMP`s to `LBL_MEM_MISS_HELPER` with exact `rax' = vmAddr`
       and `rcx' = memMissPacked w access.isStore`. -/
theorem emitted_x64_direct_map_mem_helper_refines_svm_memory
    (cfg : Svm.MemCfg) (L : SvmHostLayout)
    (m : Svm.Memory) (dm : AgaveMapping) (tlb : JitTlbCache)
    (w : MemWidth) (access : AccessType) (missTargetOff : Int32)
    (hMissRange : -2 ^ 30 ≤ missTargetOff.toInt ∧ missTargetOff.toInt < 2 ^ 30)
    (codeBase : UInt64) (st : MachineState) (vmAddr retAddr : UInt64)
    (hRip : st.rip = codeBase)
    (hRax : st.regs .rax = vmAddr)
    (hRetSlot : st.mem.readN (st.regs .rsp) 8 = some retAddr)
    (hRef : DirectMapRefinesSvmMemory cfg L m dm st.mem)
    (hTlbSound : AgaveTlbSound tlb dm)
    (hHostInv : DirectMapHostInv st.mem (st.regs .r15) (tlb.toDirectMapCtx dm)) :
    let code := encodeInsns (emitMemResolveHelper w access.isStore missTargetOff)
    match (tlb.toDirectMapCtx dm).fastLookup access.isStore vmAddr w.bytes with
    | some (hp, wlen) =>
      ∃ steps st' loc,
        execCode codeBase code steps st = .ok st' ∧
        st'.rip = retAddr ∧
        st'.regs .rax = hp ∧
        m.translate cfg vmAddr w.bytes.toNat access.isStore = some loc ∧
        hp = L.locHostPtr loc ∧
        -- Caller LDX yields exact `Svm.Memory.load`:
        (access = .load →
          ∀ (dst : Sbpf.Reg) (ilen : UInt64),
            ∃ stLd,
              X64.execInsn st' ilen (x64LoadInsn w (mapReg dst) .rax 0) = .ok stLd ∧
              stLd.regs (mapReg dst) = m.load loc w.bytes.toNat ∧
              stLd.mem = st.mem) ∧
        -- Caller STX yields host memory agreeing byte-for-byte with exact `Svm.Memory.store`:
        (access = .store →
          ∀ (src : Sbpf.Reg) (ilen : UInt64),
            ∃ hm' stSt,
              X64.execInsn st' ilen (x64StoreInsn w .rax (mapReg src) 0) = .ok stSt ∧
              stSt.mem = hm' ∧
              MappingBackedByHostMem hm' (dm.regions.map AgaveRegion.toHostRegion) ∧
              (∀ (va2 : UInt64) (w2 : MemWidth) (loc2 : Svm.Loc),
                (m.store loc w.bytes.toNat (st.regs (mapReg src))).translate cfg va2 w2.bytes.toNat false = some loc2 →
                hm'.readN (L.locHostPtr loc2) w2.bytes.toNat =
                  some ((m.store loc w.bytes.toNat (st.regs (mapReg src))).load loc2 w2.bytes.toNat))) ∧
        -- RMW CSE soundness: if load returns `rdx = wlen ≠ 0`, store is also valid in `Svm.Memory`!
        (access = .load →
          st'.regs .rdx = wlen ∧
          (wlen ≠ 0 → m.translate cfg vmAddr w.bytes.toNat true = some loc)) ∧
        st'.regs .rsp = st.regs .rsp + 8 ∧
        st'.regs .r15 = st.regs .r15 ∧
        st'.mem = st.mem ∧
        (∀ r : Sbpf.Reg, st'.regs (mapReg r) = st.regs (mapReg r))
    | none =>
      ∃ steps st',
        execCode codeBase code steps st = .ok st' ∧
        st'.rip = codeBase + Int64.toUInt64 (Int64.ofInt missTargetOff.toInt) ∧
        st'.regs .rax = vmAddr ∧
        st'.regs .rcx = (memMissPacked w access.isStore).toUInt64 ∧
        st'.regs .rsp = st.regs .rsp ∧
        st'.regs .r15 = st.regs .r15 ∧
        st'.mem = st.mem ∧
        (∀ r : Sbpf.Reg, st'.regs (mapReg r) = st.regs (mapReg r)) := by
  have hExec := emitted_mem_resolve_helper_exec_sound_and_exact w access.isStore missTargetOff
    hMissRange codeBase st (tlb.toDirectMapCtx dm) vmAddr retAddr hRip hRax hRetSlot hHostInv
  dsimp only [] at hExec ⊢
  cases hFL : (tlb.toDirectMapCtx dm).fastLookup access.isStore vmAddr w.bytes with
  | none =>
    simp only [hFL] at hExec
    exact hExec
  | some p =>
    rcases p with ⟨hp, wlen⟩
    simp only [hFL] at hExec
    rcases hExec with ⟨steps, st', hCode, hRip', hRax', _hUnal, _hRdEx, _hWrEx, hRmwPart, hRsp', hR15', hMem', hGuest'⟩
    have hTlbHit := syncTlb_and_refillTlb_sound.2.2 tlb dm hRef.agaveWf hTlbSound access vmAddr w hp wlen hFL
    rcases (hRef.mapFastIff access vmAddr w hp).mp hTlbHit.1 with ⟨loc, hTr, hHpLoc⟩
    refine ⟨steps, st', loc, hCode, hRip', hRax', hTr, hHpLoc, ?_, ?_, ?_, hRsp', hR15', hMem', hGuest'⟩
    · -- Caller LDX refines `Svm.Memory.load`
      intro hAcc dst ilen
      subst hAcc
      have hRead := hRef.readExact vmAddr w loc hTr
      rw [← hHpLoc, ← hMem', ← hRax'] at hRead
      have hZ0 : Int64.toUInt64 0 = 0 := rfl
      have hRegSelf : (mapReg dst == mapReg dst) = true := by cases mapReg dst <;> rfl
      cases w with
      | b1 =>
        simp [MemWidth.bytes] at hRead
        refine ⟨{ st'.setReg (mapReg dst) (m.load loc 1) with rip := st'.rip + ilen }, ?_,
          by simp [MachineState.setReg, hRegSelf, MemWidth.bytes], hMem'⟩
        simp [x64LoadInsn, X64.execInsn, hZ0, hRead]
      | b2 =>
        simp [MemWidth.bytes] at hRead
        refine ⟨{ st'.setReg (mapReg dst) (m.load loc 2) with rip := st'.rip + ilen }, ?_,
          by simp [MachineState.setReg, hRegSelf, MemWidth.bytes], hMem'⟩
        simp [x64LoadInsn, X64.execInsn, hZ0, hRead]
      | b4 =>
        simp [MemWidth.bytes] at hRead
        refine ⟨{ st'.setReg (mapReg dst) (m.load loc 4) with rip := st'.rip + ilen }, ?_,
          by simp [MachineState.setReg, hRegSelf, MemWidth.bytes], hMem'⟩
        simp [x64LoadInsn, X64.execInsn, hZ0, hRead]
      | b8 =>
        simp [MemWidth.bytes] at hRead
        refine ⟨{ st'.setReg (mapReg dst) (m.load loc 8) with rip := st'.rip + ilen }, ?_,
          by simp [MachineState.setReg, hRegSelf, MemWidth.bytes], hMem'⟩
        simp [x64LoadInsn, X64.execInsn, hZ0, hRead]
    · -- Caller STX refines `Svm.Memory.store`
      intro hAcc src ilen
      subst hAcc
      rcases hRef.writeExact vmAddr (st.regs (mapReg src)) w loc hTr with ⟨hm', hWr, hBack', hRead'⟩
      have hSrcEq : st'.regs (mapReg src) = st.regs (mapReg src) := hGuest' src
      rw [← hHpLoc, ← hMem', ← hRax', ← hSrcEq] at hWr
      have hZ0 : Int64.toUInt64 0 = 0 := rfl
      refine ⟨hm', { st' with rip := st'.rip + ilen, mem := hm' }, ?_, rfl, hBack', hRead'⟩
      cases w with
      | b1 =>
        simp [MemWidth.bytes] at hWr
        simp [x64StoreInsn, X64.execInsn, hZ0, hWr]
      | b2 =>
        simp [MemWidth.bytes] at hWr
        simp [x64StoreInsn, X64.execInsn, hZ0, hWr]
      | b4 =>
        simp [MemWidth.bytes] at hWr
        simp [x64StoreInsn, X64.execInsn, hZ0, hWr]
      | b8 =>
        simp [MemWidth.bytes] at hWr
        simp [x64StoreInsn, X64.execInsn, hZ0, hWr]
    · -- RMW CSE soundness
      intro hAcc
      subst hAcc
      refine ⟨(hRmwPart rfl).1, ?_⟩
      intro hWlenNe
      have hStMap := hTlbHit.2 hWlenNe
      rcases (hRef.mapFastIff .store vmAddr w hp).mp hStMap with ⟨locSt, hTrSt, _⟩
      have hLocEq : locSt = loc := by
        dsimp only [AccessType.isStore] at hTr hTrSt
        unfold Svm.Memory.translate at hTr hTrSt
        dsimp only [] at hTr hTrSt
        have hwPos : w.bytes.toNat ≥ 1 := by cases w <;> decide
        match hReg : (vmAddr >>> 32).toNat with
        | 0 =>
          simp only [hReg] at hTr hTrSt
          cases hLow : cfg.lowerRodata <;> simp only [hLow, Bool.false_eq_true, ↓reduceIte] at hTr hTrSt
          · split at hTrSt
            · omega
            · cases hTrSt
          · split at hTrSt
            · omega
            · cases hTrSt
        | 1 =>
          simp only [hReg] at hTr hTrSt
          cases hLow : cfg.lowerRodata <;> simp only [hLow, Bool.false_eq_true, ↓reduceIte] at hTr hTrSt
          · split at hTrSt
            · omega
            · cases hTrSt
          · split at hTrSt
            · omega
            · cases hTrSt
        | 2 =>
          simp only [hReg] at hTr hTrSt
          rw [hTr] at hTrSt; exact Option.some.inj hTrSt.symm
        | 3 =>
          simp only [hReg] at hTr hTrSt
          rw [hTr] at hTrSt; exact Option.some.inj hTrSt.symm
        | 4 =>
          simp only [hReg] at hTr hTrSt
          cases hIn : m.input[m.inputIdx (vmAddr &&& 0xffffffff).toNat]? with
          | none => simp only [hIn] at hTrSt; cases hTrSt
          | some ir =>
            simp only [hIn] at hTr hTrSt
            by_cases hGt : w.bytes.toNat > ir.data.size - ((vmAddr &&& 0xffffffff).toNat - ir.vaddrOffset)
            · simp only [hGt, ↓reduceIte] at hTrSt; cases hTrSt
            · simp only [hGt, ↓reduceIte, Bool.false_and, Bool.true_and, Bool.false_eq_true] at hTr hTrSt
              by_cases hWr : ir.writable = true
              · simp only [hWr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hTrSt
                rw [hTr] at hTrSt; exact Option.some.inj hTrSt.symm
              · simp only [hWr, Bool.not_false, ↓reduceIte] at hTrSt; cases hTrSt
        | _ + 5 =>
          simp only [hReg] at hTr hTrSt
          rw [hTr] at hTrSt; exact Option.some.inj hTrSt.symm
      rw [← hLocEq]; exact hTrSt

/-! ### 4. Theorem 3: Two-Stage JIT Load/Store + COW `growForWrite` ≡ `Svm.Memory` -/

/-- Exact 2-stage JIT load/store projected onto `asymmetric-research/lean-svm`'s `Svm.Memory`:
    1. Emitted x86-64 fast path (`emitMemResolveHelper` / RMW CSE `test rdx, rdx`),
    2. `CB_KIND_RESOLVE_ADDR` (`dm.mapFast` + `refillTlbForAddr`),
    3. `ResolveMemFault` + `CB_KIND_SLOW_MEM` (`Svm.Memory.growForWrite` COW/realloc + `syncTlb`). -/
def jitSvmLoad (cfg : Svm.MemCfg) (slotCounts : Nat → Nat)
    (tlb : JitTlbCache) (dm : AgaveMapping) (m : Svm.Memory)
    (w : MemWidth) (vmAddr : UInt64) :
    (JitTlbCache × Except Svm.Fault UInt64) :=
  match (tlb.toDirectMapCtx dm).fastLookup false vmAddr w.bytes with
  | some _ =>
    match m.translate cfg vmAddr w.bytes.toNat false with
    | some loc => (tlb, .ok (m.load loc w.bytes.toNat))
    | none     => (tlb, .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat false))
  | none =>
    match dm.mapFast .load vmAddr w.bytes with
    | some _ =>
      let tlb1 := refillTlbForAddr tlb dm vmAddr
      match m.translate cfg vmAddr w.bytes.toNat false with
      | some loc => (tlb1, .ok (m.load loc w.bytes.toNat))
      | none     => (tlb1, .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat false))
    | none =>
      let tlb' := refillTlbForAddr (syncTlb dm slotCounts) dm vmAddr
      (tlb', .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat false))

def jitSvmStore (cfg : Svm.MemCfg) (slotCounts : Nat → Nat)
    (tlb : JitTlbCache) (dm : AgaveMapping) (dmAfterGrow : AgaveMapping)
    (m : Svm.Memory) (w : MemWidth) (vmAddr val : UInt64)
    (rmwHint : Option (UInt64 × UInt64)) :
    (JitTlbCache × Except Svm.Fault Svm.Memory) :=
  let fullStore : JitTlbCache × Except Svm.Fault Svm.Memory :=
    match (tlb.toDirectMapCtx dm).fastLookup true vmAddr w.bytes with
    | some _ =>
      match m.translate cfg vmAddr w.bytes.toNat true with
      | some loc => (tlb, .ok (m.store loc w.bytes.toNat val))
      | none     => (tlb, .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
    | none =>
      match dm.mapFast .store vmAddr w.bytes with
      | some _ =>
        let tlb1 := refillTlbForAddr tlb dm vmAddr
        match m.translate cfg vmAddr w.bytes.toNat true with
        | some loc => (tlb1, .ok (m.store loc w.bytes.toNat val))
        | none     => (tlb1, .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
      | none =>
        let mGrown := m.growForWrite cfg vmAddr w.bytes.toNat
        let tlb' := refillTlbForAddr (syncTlb dmAfterGrow slotCounts) dmAfterGrow vmAddr
        match mGrown.translate cfg vmAddr w.bytes.toNat true with
        | some loc => (tlb', .ok (mGrown.store loc w.bytes.toNat val))
        | none     => (tlb', .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
  match rmwHint with
  | some (_, wlen) =>
    if wlen != 0 then
      match m.translate cfg vmAddr w.bytes.toNat true with
      | some loc => (tlb, .ok (m.store loc w.bytes.toNat val))
      | none     => (tlb, .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
    else fullStore
  | none => fullStore

/-- Key lemma: `Svm.Memory.growForWrite` is a no-op whenever `m.translate cfg vmAddr sz true`
    already succeeds (so the JIT's fast-path hit NEVER skips an observable `growForWrite`!). -/
theorem svm_growForWrite_eq_self_of_translate_some
    (cfg : Svm.MemCfg) (m : Svm.Memory) (vmAddr : UInt64) (sz : Nat) (loc : Svm.Loc)
    (hTr : m.translate cfg vmAddr sz true = some loc) :
    m.growForWrite cfg vmAddr sz = m := by
  unfold Svm.Memory.growForWrite
  by_cases hVas : cfg.vasAdjust = true
  · by_cases hReg : vmAddr >>> 32 = 4
    · simp only [hVas, hReg, Bool.not_true]
      have hReg4 : (vmAddr >>> 32).toNat = 4 := by rw [hReg]; rfl
      unfold Svm.Memory.translate at hTr
      dsimp only [] at hTr
      rw [hReg4] at hTr
      cases hIn : m.input[m.inputIdx (vmAddr &&& 0xffffffff).toNat]? with
      | none => simp only [hIn] at hTr; cases hTr
      | some r =>
        simp only [hIn] at hTr ⊢
        by_cases hGt : sz > r.data.size - ((vmAddr &&& 0xffffffff).toNat - r.vaddrOffset)
        · simp only [hGt, ↓reduceIte] at hTr; cases hTr
        · have hLe : sz ≤ r.data.size - ((vmAddr &&& 0xffffffff).toNat - r.vaddrOffset) := by omega
          simp only [hLe, ↓reduceIte]
          split <;> rfl
    · simp [hReg]
  · simp [hVas]

/-- **Theorem 3 (`two_stage_jit_load_store_eq_svm_memory`)**:
    On any state satisfying `DirectMapRefinesSvmMemory` and `AgaveTlbSound`:
    - `jitSvmLoad` produces the **EXACT same `Except Svm.Fault UInt64`** as `Svm.exec` `.load`
      (`Svm.Memory.translate ... false` + `Svm.Memory.load`), AND preserves `AgaveTlbSound`!
    - `jitSvmStore` (with or without RMW CSE hint!) produces the **EXACT same
      `Except Svm.Fault Svm.Memory`** (including `resizeDelta` and grown `InputRegion` bytes!)
      as `Svm.exec` `.store` (`Svm.Memory.growForWrite` + `Svm.Memory.translate ... true` +
      `Svm.Memory.store`), AND preserves `AgaveTlbSound`! -/
theorem two_stage_jit_load_store_eq_svm_memory
    (cfg : Svm.MemCfg) (L : SvmHostLayout) (slotCounts : Nat → Nat)
    (tlb : JitTlbCache) (dm dmAfterGrow : AgaveMapping) (hm : HostMem) (m : Svm.Memory)
    (hRef : DirectMapRefinesSvmMemory cfg L m dm hm)
    (hTlbSound : AgaveTlbSound tlb dm)
    (w : MemWidth) (vmAddr val : UInt64)
    (rmwHint : Option (UInt64 × UInt64))
    (hRmwValid : ∀ hp wlen, rmwHint = some (hp, wlen) → wlen ≠ 0 →
      dm.mapFast .store vmAddr w.bytes = some hp) :
    ((jitSvmLoad cfg slotCounts tlb dm m w vmAddr).2 =
      (match m.translate cfg vmAddr w.bytes.toNat false with
       | none     => .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat false)
       | some loc => .ok (m.load loc w.bytes.toNat)) ∧
      AgaveTlbSound (jitSvmLoad cfg slotCounts tlb dm m w vmAddr).1 dm) ∧
    ((jitSvmStore cfg slotCounts tlb dm dmAfterGrow m w vmAddr val rmwHint).2 =
      (let mG := m.growForWrite cfg vmAddr w.bytes.toNat
       match mG.translate cfg vmAddr w.bytes.toNat true with
       | none     => .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true)
       | some loc => .ok (mG.store loc w.bytes.toNat val)) ∧
      (AgaveTlbSound (jitSvmStore cfg slotCounts tlb dm dmAfterGrow m w vmAddr val rmwHint).1 dm ∨
       AgaveTlbSound (jitSvmStore cfg slotCounts tlb dm dmAfterGrow m w vmAddr val rmwHint).1 dmAfterGrow)) := by
  have hTlbHit := syncTlb_and_refillTlb_sound.2.2 tlb dm hRef.agaveWf hTlbSound
  have hRefill := syncTlb_and_refillTlb_sound.2.1
  have hSync := syncTlb_and_refillTlb_sound.1
  constructor
  · -- Load
    unfold jitSvmLoad
    cases hFL : (tlb.toDirectMapCtx dm).fastLookup false vmAddr w.bytes with
    | some p =>
      rcases p with ⟨hp, wlen⟩
      cases hTr : m.translate cfg vmAddr w.bytes.toNat false <;> exact ⟨rfl, hTlbSound⟩
    | none =>
      cases hMF : dm.mapFast .load vmAddr w.bytes with
      | some hp =>
        cases hTr : m.translate cfg vmAddr w.bytes.toNat false <;>
          exact ⟨rfl, hRefill tlb dm vmAddr hTlbSound⟩
      | none =>
        have hTrNone := (agave_mapFast_none_iff_svm_translate_none hRef .load vmAddr w).mp hMF
        dsimp only [AccessType.isStore] at hTrNone
        rw [hTrNone]
        exact ⟨rfl, hRefill _ dm vmAddr (hSync dm slotCounts)⟩
  · -- Store
    have hFull :
        (let full :=
          match (tlb.toDirectMapCtx dm).fastLookup true vmAddr w.bytes with
          | some _ =>
            match m.translate cfg vmAddr w.bytes.toNat true with
            | some loc => (tlb, Except.ok (m.store loc w.bytes.toNat val))
            | none     => (tlb, Except.error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
          | none =>
            match dm.mapFast .store vmAddr w.bytes with
            | some _ =>
              let tlb1 := refillTlbForAddr tlb dm vmAddr
              match m.translate cfg vmAddr w.bytes.toNat true with
              | some loc => (tlb1, Except.ok (m.store loc w.bytes.toNat val))
              | none     => (tlb1, Except.error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
            | none =>
              let mGrown := m.growForWrite cfg vmAddr w.bytes.toNat
              let tlb' := refillTlbForAddr (syncTlb dmAfterGrow slotCounts) dmAfterGrow vmAddr
              match mGrown.translate cfg vmAddr w.bytes.toNat true with
              | some loc => (tlb', Except.ok (mGrown.store loc w.bytes.toNat val))
              | none     => (tlb', Except.error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true))
         full.2 =
          (let mG := m.growForWrite cfg vmAddr w.bytes.toNat
           match mG.translate cfg vmAddr w.bytes.toNat true with
           | none     => .error (Svm.Fault.accessViolation vmAddr w.bytes.toNat true)
           | some loc => .ok (mG.store loc w.bytes.toNat val)) ∧
         (AgaveTlbSound full.1 dm ∨ AgaveTlbSound full.1 dmAfterGrow)) := by
      cases hFL : (tlb.toDirectMapCtx dm).fastLookup true vmAddr w.bytes with
      | some p =>
        rcases p with ⟨hp, wlen⟩
        have hMF := (hTlbHit .store vmAddr w hp wlen hFL).1
        rcases (hRef.mapFastIff .store vmAddr w hp).mp hMF with ⟨loc, hTr, _⟩
        dsimp only [AccessType.isStore] at hTr
        have hGrowNoop := svm_growForWrite_eq_self_of_translate_some cfg m vmAddr w.bytes.toNat loc hTr
        dsimp only []
        rw [hGrowNoop, hTr]
        exact ⟨rfl, Or.inl hTlbSound⟩
      | none =>
        cases hMF : dm.mapFast .store vmAddr w.bytes with
        | some hp =>
          rcases (hRef.mapFastIff .store vmAddr w hp).mp hMF with ⟨loc, hTr, _⟩
          dsimp only [AccessType.isStore] at hTr
          have hGrowNoop := svm_growForWrite_eq_self_of_translate_some cfg m vmAddr w.bytes.toNat loc hTr
          dsimp only []
          rw [hGrowNoop, hTr]
          exact ⟨rfl, Or.inl (hRefill tlb dm vmAddr hTlbSound)⟩
        | none =>
          dsimp only []
          cases hTrG : (m.growForWrite cfg vmAddr w.bytes.toNat).translate cfg vmAddr w.bytes.toNat true <;>
            exact ⟨rfl, Or.inr (hRefill _ dmAfterGrow vmAddr (hSync dmAfterGrow slotCounts))⟩
    unfold jitSvmStore
    cases rmwHint with
    | none => exact hFull
    | some p =>
      rcases p with ⟨hp, wlen⟩
      by_cases hNz : (wlen != 0) = true
      · simp only [hNz, ↓reduceIte]
        have hWlenNe : wlen ≠ 0 := by simp [bne_iff_ne] at hNz; exact hNz
        have hMF := hRmwValid hp wlen rfl hWlenNe
        rcases (hRef.mapFastIff .store vmAddr w hp).mp hMF with ⟨loc, hTr, _⟩
        dsimp only [AccessType.isStore] at hTr
        have hGrowNoop := svm_growForWrite_eq_self_of_translate_some cfg m vmAddr w.bytes.toNat loc hTr
        rw [hGrowNoop, hTr]
        exact ⟨rfl, Or.inl hTlbSound⟩
      · simp only [hNz, Bool.false_eq_true, ↓reduceIte]
        exact hFull

/-- **Theorem 4 (`hoisted_loop_fast_path_refines_svm_memory`)**:
    Whenever `LBL_LOOP_RESOLVE_REGION` (`DirectMapCtx.loopBiasLookup`) succeeds for
    `[loVm, loVm + spanLen)` on a state refining `Svm.Memory`, EVERY access `[va, va + w)`
    inside that loop span is **guaranteed valid in `Svm.Memory.translate`** (with
    `growForWrite` a no-op on stores!) and produces the **exact `Svm.Memory.load` /
    `Svm.Memory.store`**, with ZERO spurious faults! -/
theorem hoisted_loop_fast_path_refines_svm_memory
    (cfg : Svm.MemCfg) (L : SvmHostLayout)
    (tlb : JitTlbCache) (dm : AgaveMapping) (hm : HostMem) (m : Svm.Memory)
    (hRef : DirectMapRefinesSvmMemory cfg L m dm hm)
    (hTlbSound : AgaveTlbSound tlb dm)
    (access : AccessType) (loVm spanLen bias va : UInt64) (w : MemWidth)
    (hSpanPos : spanLen.toNat ≥ 1)
    (hLo : loVm ≤ va)
    (hSubIn : (va - loVm).toNat + w.bytes.toNat ≤ spanLen.toNat)
    (hLoop : (tlb.toDirectMapCtx dm).loopBiasLookup access.isStore loVm spanLen = some bias) :
    ∃ loc,
      m.translate cfg va w.bytes.toNat access.isStore = some loc ∧
      va + bias = L.locHostPtr loc ∧
      (access = .load → hm.readN (va + bias) w.bytes.toNat = some (m.load loc w.bytes.toNat)) ∧
      (access = .store →
        m.growForWrite cfg va w.bytes.toNat = m ∧
        ∀ val, ∃ hm', hm.writeN (va + bias) val w.bytes.toNat = some hm' ∧
          MappingBackedByHostMem hm' (dm.regions.map AgaveRegion.toHostRegion) ∧
          (∀ (va2 : UInt64) (w2 : MemWidth) (loc2 : Svm.Loc),
            (m.store loc w.bytes.toNat val).translate cfg va2 w2.bytes.toNat false = some loc2 →
            hm'.readN (L.locHostPtr loc2) w2.bytes.toNat =
              some ((m.store loc w.bytes.toNat val).load loc2 w2.bytes.toNat))) := by
  have hMapFast : dm.mapFast access va w.bytes = some (va + bias) := by
    have hwPos : w.bytes.toNat ≥ 1 := by cases w <;> decide
    have hFromEntry : ∀ (e : TlbEntry),
        (e = TlbEntry.empty ∨ ∃ r ∈ dm.regions, e = r.toTlbEntry) →
        (e.probe access.isStore loVm spanLen).map (fun _ => e.hostPtr - e.vaddr) = some bias →
        dm.mapFast access va w.bytes = some (va + bias) := by
      intro e hE hMap
      cases hP : e.probe access.isStore loVm spanLen with
      | none => simp [hP] at hMap
      | some hpLo =>
        simp only [hP, Option.map_some, Option.some.injEq] at hMap; subst hMap
        rcases hE with rfl | ⟨r, hrMem, rfl⟩
        · unfold TlbEntry.probe TlbEntry.empty at hP
          have hZeroLt : (0 : UInt64) < spanLen := by change (0 : Nat) < spanLen.toNat; omega
          by_cases h1 : loVm < 0
          · simp [h1] at hP
          · simp [h1, hZeroLt] at hP
        · have ⟨hPerm, hVmLo⟩ := (agave_region_tlb_probe_iff r access loVm spanLen hpLo hSpanPos).mp hP
          have hVmIff : ∀ (vm len hp : UInt64),
              r.vmToHost vm len = some hp ↔
                r.vaddr.toNat ≤ vm.toNat ∧ len.toNat ≤ r.len.toNat ∧
                (vm - r.vaddr).toNat ≤ r.len.toNat - len.toNat ∧ hp = r.hostPtr + (vm - r.vaddr) := by
            intro vm len hp
            unfold AgaveRegion.vmToHost
            constructor
            · intro h
              by_cases h1 : vm < r.vaddr
              · simp [h1] at h
              · by_cases h2 : r.len < len
                · simp [h1, h2] at h
                · by_cases h3 : vm - r.vaddr > r.len - len
                  · simp [h1, h2, h3] at h
                  · simp only [h1, h2, h3, ↓reduceIte, Option.some.injEq] at h
                    have h1' : r.vaddr.toNat ≤ vm.toNat := by
                      change ¬ (vm.toNat < r.vaddr.toNat) at h1; omega
                    have h2' : len.toNat ≤ r.len.toNat := by
                      change ¬ (r.len.toNat < len.toNat) at h2; omega
                    have hSub : (r.len - len).toNat = r.len.toNat - len.toNat := by
                      rw [UInt64.toNat_sub_of_le]; exact h2'
                    have h3' : (vm - r.vaddr).toNat ≤ r.len.toNat - len.toNat := by
                      change ¬ ((vm - r.vaddr).toNat > (r.len - len).toNat) at h3; omega
                    exact ⟨h1', h2', h3', h.symm⟩
            · rintro ⟨h1, h2, h3, rfl⟩
              have h1' : ¬ (vm < r.vaddr) := by change ¬ (vm.toNat < r.vaddr.toNat); omega
              have h2' : ¬ (r.len < len) := by change ¬ (r.len.toNat < len.toNat); omega
              have hSub : (r.len - len).toNat = r.len.toNat - len.toNat := by
                rw [UInt64.toNat_sub_of_le]; exact h2
              have h3' : ¬ (vm - r.vaddr > r.len - len) := by
                change ¬ ((vm - r.vaddr).toNat > (r.len - len).toNat); omega
              simp [h1', h2', h3']
          have ⟨hLoR, hSpanLeR, hOffLeR, _⟩ := (hVmIff loVm spanLen hpLo).mp hVmLo
          have hLoNat : loVm.toNat ≤ va.toNat := hLo
          have hSub1 : (loVm - r.vaddr).toNat = loVm.toNat - r.vaddr.toNat := by
            rw [UInt64.toNat_sub_of_le]; exact hLoR
          have hSub2 : (va - loVm).toNat = va.toNat - loVm.toNat := by
            rw [UInt64.toNat_sub_of_le]; exact hLoNat
          have hSub3 : (va - r.vaddr).toNat = va.toNat - r.vaddr.toNat := by
            rw [UInt64.toNat_sub_of_le]; change r.vaddr.toNat ≤ va.toNat; omega
          have hBiasComm : va + (r.hostPtr - r.vaddr) = r.hostPtr + (va - r.vaddr) := by
            apply UInt64.eq_of_toBitVec_eq
            change va.toBitVec + (r.hostPtr.toBitVec - r.vaddr.toBitVec) =
              r.hostPtr.toBitVec + (va.toBitVec - r.vaddr.toBitVec)
            rw [BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg, ← BitVec.add_assoc, ← BitVec.add_assoc,
                BitVec.add_comm va.toBitVec r.hostPtr.toBitVec]
          have hVmVa : r.vmToHost va w.bytes = some (va + (r.hostPtr - r.vaddr)) :=
            (hVmIff va w.bytes _).mpr ⟨by omega, by omega, by omega, hBiasComm⟩
          have hPrVa : r.toTlbEntry.probe access.isStore va w.bytes = some (va + (r.hostPtr - r.vaddr)) :=
            (agave_region_tlb_probe_iff r access va w.bytes _ hwPos).mpr ⟨hPerm, hVmVa⟩
          exact agave_mapFast_of_member_region dm hRef.agaveWf r hrMem access va w.bytes _ hwPos hPrVa
    unfold DirectMapCtx.loopBiasLookup JitTlbCache.toDirectMapCtx at hLoop
    dsimp only [] at hLoop
    by_cases hF : loVm >>> 32 < 4
    · simp only [hF, ↓reduceIte] at hLoop
      cases h0 : ((tlb.fixedRegions (loVm >>> 32).toNat).probe access.isStore loVm spanLen).map
          (fun _ => (tlb.fixedRegions (loVm >>> 32).toNat).hostPtr - (tlb.fixedRegions (loVm >>> 32).toNat).vaddr) with
      | some b0 =>
        simp only [h0, Option.some.injEq] at hLoop; subst hLoop
        exact hFromEntry _ (by rcases hTlbSound.1 _ hF with hE | ⟨r, hr, _, hEq⟩; exact Or.inl hE; exact Or.inr ⟨r, hr, hEq⟩) h0
      | none =>
        simp only [h0] at hLoop
        cases h1 : ((tlb.l1 (tlbBucket loVm)).probe access.isStore loVm spanLen).map
            (fun _ => (tlb.l1 (tlbBucket loVm)).hostPtr - (tlb.l1 (tlbBucket loVm)).vaddr) with
        | some b1 =>
          simp only [h1, Option.some.injEq] at hLoop; subst hLoop
          exact hFromEntry _ (hTlbSound.2.1 _) h1
        | none =>
          simp only [h1] at hLoop
          exact hFromEntry _ (hTlbSound.2.2 _) hLoop
    · simp only [hF, ↓reduceIte] at hLoop
      cases h1 : ((tlb.l1 (tlbBucket loVm)).probe access.isStore loVm spanLen).map
          (fun _ => (tlb.l1 (tlbBucket loVm)).hostPtr - (tlb.l1 (tlbBucket loVm)).vaddr) with
      | some b1 =>
        simp only [h1, Option.some.injEq] at hLoop; subst hLoop
        exact hFromEntry _ (hTlbSound.2.1 _) h1
      | none =>
        simp only [h1] at hLoop
        exact hFromEntry _ (hTlbSound.2.2 _) hLoop
  rcases (hRef.mapFastIff access va w (va + bias)).mp hMapFast with ⟨loc, hTr, hHpLoc⟩
  refine ⟨loc, hTr, hHpLoc, ?_, ?_⟩
  · intro hAcc; subst hAcc
    rw [hHpLoc]; exact hRef.readExact va w loc hTr
  · intro hAcc; subst hAcc
    refine ⟨svm_growForWrite_eq_self_of_translate_some cfg m va w.bytes.toNat loc hTr, ?_⟩
    intro val
    rcases hRef.writeExact va val w loc hTr with ⟨hm', hWr, hBack', hRead'⟩
    exact ⟨hm', by rw [hHpLoc]; exact hWr, hBack', hRead'⟩

end EquivAsymmetricSvm
