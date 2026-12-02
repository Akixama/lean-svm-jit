/-
  LeanSvmJit.X64Proofs
  Formal bit-exact roundtrip proofs for the x86-64 encoder and decoder (`0 sorry`, `0` custom axioms):
  - `parseU32LE_le32` / `parseI32LE_le32i` / `parseU64LE_le64`
  - `decodeMemDisp32_encodeMemDisp32`
  - `x64_decode_encode_roundtrip`: ∀ i rest, decodeInsn (encodeInsn i ++ rest) = some (i, rest)
  - `x64_encode_injective`: encodeInsn i₁ = encodeInsn i₂ → i₁ = i₂
  - `x64_encode_nonempty`: encodeInsn i ≠ []
-/

import LeanSvmJit.X64

namespace LeanSvmJit.X64

theorem reg_hi1_lo3_roundtrip (r : Reg) : decodeReg r.hi1 r.lo3 = some r := by
  cases r <;> rfl

theorem cond_ofOpcode_opcode (c : Cond) : Cond.ofOpcode c.opcode = some c := by
  cases c <;> rfl

private theorem reg_lo3_lt (r : Reg) : r.lo3 < 8 := by cases r <;> decide
private theorem reg_hi1_le (r : Reg) : r.hi1 ≤ 1 := by cases r <;> decide

private theorem u8_eq_zero_or_one {x : UInt8} (h : x ≤ 1) : x = 0 ∨ x = 1 := by
  have hn : x.toNat ≤ 1 := h
  have : x.toNat = 0 ∨ x.toNat = 1 := by omega
  rcases this with h0 | h1
  · left; exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h0)
  · right; exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h1)

private theorem u32_and_ff_toNat (x : UInt32) : (x &&& 0xFF).toUInt8.toUInt32.toNat = x.toNat % 2 ^ 8 := by
  have h1 : (x &&& 0xFF).toNat = x.toNat % 2 ^ 8 := by
    rw [UInt32.toNat_and]
    change x.toNat &&& (2 ^ 8 - 1) = x.toNat % 2 ^ 8
    exact Nat.and_two_pow_sub_one_eq_mod x.toNat 8
  have hlt : x.toNat % 2 ^ 8 < 2 ^ 8 := Nat.mod_lt _ (by decide)
  rw [UInt8.toNat_toUInt32, UInt32.toNat_toUInt8, h1, Nat.mod_eq_of_lt hlt]

theorem le32_roundtrip_u32 (v : UInt32) :
    ((v &&& 0xFF).toUInt8.toUInt32 |||
      (((v >>> 8) &&& 0xFF).toUInt8.toUInt32 <<< 8) |||
      (((v >>> 16) &&& 0xFF).toUInt8.toUInt32 <<< 16) |||
      (((v >>> 24) &&& 0xFF).toUInt8.toUInt32 <<< 24)) = v := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (_ : UInt32).toNat = v.toNat
  simp only [UInt32.toNat_or, UInt32.toNat_shiftLeft, u32_and_ff_toNat, UInt32.toNat_shiftRight]
  have hv : v.toNat < 2 ^ 32 := v.toBitVec.isLt
  have hm8 : (8 : UInt32).toNat % 32 = 8 := rfl
  have hm16 : (16 : UInt32).toNat % 32 = 16 := rfl
  have hm24 : (24 : UInt32).toNat % 32 = 24 := rfl
  simp only [hm8, hm16, hm24]
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hi : i < 32
  · have hR : i < 8 ∨ (8 ≤ i ∧ i < 16) ∨ (16 ≤ i ∧ i < 24) ∨ (24 ≤ i ∧ i < 32) := by omega
    rcases hR with h0 | ⟨h1a, h1b⟩ | ⟨h2a, h2b⟩ | ⟨h3a, h3b⟩
    · simp [hi, h0, show ¬ (8 ≤ i) by omega, show ¬ (16 ≤ i) by omega, show ¬ (24 ≤ i) by omega]
    · simp [hi, show ¬ (i < 8) by omega, h1a, show i - 8 < 8 by omega,
        show ¬ (16 ≤ i) by omega, show ¬ (24 ≤ i) by omega, show 8 + (i - 8) = i by omega]
    · simp [hi, show ¬ (i < 8) by omega, show ¬ (i - 8 < 8) by omega, h2a,
        show i - 16 < 8 by omega, show ¬ (24 ≤ i) by omega, show 16 + (i - 16) = i by omega]
    · simp [hi, show ¬ (i < 8) by omega, show ¬ (i - 8 < 8) by omega,
        show ¬ (i - 16 < 8) by omega, h3a, show i - 24 < 8 by omega, show 24 + (i - 24) = i by omega]
  · have hF : v.toNat.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv (Nat.pow_le_pow_right (by omega) (by omega)))
    simp [hi, show ¬ (i < 8) by omega, hF]

theorem parseU32LE_le32 (v : UInt32) (rest : List UInt8) :
    parseU32LE (le32 v ++ rest) = some (v, rest) := by
  simp only [le32, List.cons_append, List.nil_append, parseU32LE, le32_roundtrip_u32]

theorem int32_ofUInt32_toUInt32 (v : Int32) : Int32.ofUInt32 v.toUInt32 = v := by
  cases v; rfl

theorem parseI32LE_le32i (v : Int32) (rest : List UInt8) :
    parseI32LE (le32i v ++ rest) = some (v, rest) := by
  simp only [parseI32LE, le32i, parseU32LE_le32, Option.map_some, int32_ofUInt32_toUInt32]

theorem le64_roundtrip_u64 (v : UInt64) :
    (v.toUInt32.toUInt64 ||| ((v >>> 32).toUInt32.toUInt64 <<< 32)) = v := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (_ : UInt64).toNat = v.toNat
  simp only [UInt64.toNat_or, UInt64.toNat_shiftLeft, UInt32.toNat_toUInt64,
    UInt64.toNat_toUInt32, UInt64.toNat_shiftRight]
  have hv : v.toNat < 2 ^ 64 := v.toBitVec.isLt
  have hm32 : (32 : UInt64).toNat % 64 = 32 := rfl
  simp only [hm32]
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hi : i < 64
  · by_cases h32 : i < 32
    · simp [hi, h32, show ¬ (32 ≤ i) by omega]
    · simp [hi, h32, show 32 ≤ i by omega, show i - 32 < 32 by omega, show 32 + (i - 32) = i by omega]
  · have hF : v.toNat.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv (Nat.pow_le_pow_right (by omega) (by omega)))
    simp [hi, show ¬ (i < 32) by omega, hF]

theorem parseU64LE_le64 (v : UInt64) (rest : List UInt8) :
    parseU64LE (le64 v ++ rest) = some (v, rest) := by
  unfold parseU64LE le64
  rw [List.append_assoc, parseU32LE_le32]
  simp only [bind, Option.bind, parseU32LE_le32, pure, le64_roundtrip_u64]

private theorem nat_testBit_false_of_lt {n k i : Nat} (hn : n < 2 ^ k) (hki : k ≤ i) :
    n.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by omega) hki))

private theorem modrm_fields (mv rf rm : UInt8) (hm : mv < 4) (h1 : rf < 8) (h2 : rm < 8) :
    ((modrm mv rf rm >>> 6) &&& 3) = mv ∧
    ((modrm mv rf rm >>> 3) &&& 7) = rf ∧
    (modrm mv rf rm &&& 7) = rm := by
  have hmv : mv.toNat < 2 ^ 2 := hm
  have hrf : rf.toNat < 2 ^ 3 := h1
  have hrm : rm.toNat < 2 ^ 3 := h2
  have hModrmNat : (modrm mv rf rm).toNat =
      (((mv.toNat % 2 ^ 2) <<< 6) % 2 ^ 8) ||| (((rf.toNat % 2 ^ 3) <<< 3) % 2 ^ 8) ||| (rm.toNat % 2 ^ 3) := by
    simp only [modrm, UInt8.toNat_or, UInt8.toNat_shiftLeft, UInt8.toNat_and]
    have ha3 : ∀ x : UInt8, x.toNat &&& (3 : UInt8).toNat = x.toNat % 2 ^ 2 :=
      fun x => Nat.and_two_pow_sub_one_eq_mod x.toNat 2
    have ha7 : ∀ x : UInt8, x.toNat &&& (7 : UInt8).toNat = x.toNat % 2 ^ 3 :=
      fun x => Nat.and_two_pow_sub_one_eq_mod x.toNat 3
    have hm6 : (6 : UInt8).toNat % 8 = 6 := rfl
    have hm3 : (3 : UInt8).toNat % 8 = 3 := rfl
    rw [ha3, ha7, ha7, hm6, hm3]
  have ha3 : ∀ x : UInt8, (x &&& 3).toNat = x.toNat % 2 ^ 2 := fun x => by
    rw [UInt8.toNat_and]; exact Nat.and_two_pow_sub_one_eq_mod x.toNat 2
  have ha7 : ∀ x : UInt8, (x &&& 7).toNat = x.toNat % 2 ^ 3 := fun x => by
    rw [UInt8.toNat_and]; exact Nat.and_two_pow_sub_one_eq_mod x.toNat 3
  refine ⟨?_, ?_, ?_⟩
  · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change (((modrm mv rf rm >>> 6) &&& 3) : UInt8).toNat = mv.toNat
    rw [ha3, UInt8.toNat_shiftRight, show (6 : UInt8).toNat % 8 = 6 from rfl, hModrmNat]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases h : i < 2
    · simp [h, show 6 + i < 8 by omega, show 6 ≤ 6 + i by omega,
        show 6 + i - 6 = i by omega, show ¬ (6 + i - 3 < 3) by omega, show ¬ (6 + i < 3) by omega]
    · simp [h, nat_testBit_false_of_lt (i := i) hmv (by omega)]
  · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change (((modrm mv rf rm >>> 3) &&& 7) : UInt8).toNat = rf.toNat
    rw [ha7, UInt8.toNat_shiftRight, show (3 : UInt8).toNat % 8 = 3 from rfl, hModrmNat]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases h : i < 3
    · simp [h, show 3 + i < 8 by omega, show ¬ (6 ≤ 3 + i) by omega, show 3 ≤ 3 + i by omega,
        show 3 + i - 3 = i by omega, show ¬ (3 + i < 3) by omega]
    · simp [h, nat_testBit_false_of_lt (i := i) hrf (by omega)]
  · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change ((modrm mv rf rm &&& 7) : UInt8).toNat = rm.toNat
    rw [ha7, hModrmNat]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases h : i < 3
    · simp [h, show ¬ (6 ≤ i) by omega, show ¬ (3 ≤ i) by omega]
    · simp [h, nat_testBit_false_of_lt (i := i) hrm (by omega)]

private theorem rex_fields (w r b : UInt8) (hw : w ≤ 1) (hr : r ≤ 1) (hb : b ≤ 1) :
    (rex w r 0 b &&& 0xF0) = 0x40 ∧
    ((rex w r 0 b >>> 3) &&& 1) = w ∧
    ((rex w r 0 b >>> 2) &&& 1) = r ∧
    ((rex w r 0 b >>> 1) &&& 1) = 0 ∧
    (rex w r 0 b &&& 1) = b := by
  rcases u8_eq_zero_or_one hw with rfl | rfl <;>
  rcases u8_eq_zero_or_one hr with rfl | rfl <;>
  rcases u8_eq_zero_or_one hb with rfl | rfl <;> decide

theorem decodeMemDisp32_encodeMemDisp32 (regF : UInt8) (hRegF : regF < 8)
    (base : Reg) (disp : Int32) (rest : List UInt8) :
    decodeMemDisp32 base.hi1 (encodeMemDisp32 regF base disp ++ rest) =
      some (regF, base, disp, rest) := by
  have ⟨hm1, hm2, hm3⟩ := modrm_fields 2 regF base.lo3 (by decide) hRegF (reg_lo3_lt base)
  unfold encodeMemDisp32
  split
  · rename_i hEq
    simp only [List.cons_append, decodeMemDisp32, hm1, hm2, hm3, reg_hi1_lo3_roundtrip,
      hEq, parseI32LE_le32i, BEq.rfl, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
      Option.map_some]
  · rename_i hNe
    have hNe' : (base.lo3 == 4) = false := by
      cases h : (base.lo3 == 4)
      · rfl
      · exact absurd h hNe
    simp only [List.cons_append, decodeMemDisp32, hm1, hm2, hm3, reg_hi1_lo3_roundtrip,
      hNe', parseI32LE_le32i, BEq.rfl, Bool.false_eq_true, ↓reduceIte, Option.map_some]

private theorem encodeMemDisp32_cons (regF : UInt8) (base : Reg) (disp : Int32) :
    ∃ tail, encodeMemDisp32 regF base disp = modrm 2 regF base.lo3 :: tail := by
  unfold encodeMemDisp32
  split <;> exact ⟨_, rfl⟩

/-- Every canonical REX byte (`0x40..0x4F`) is distinct from the 5 non-REX leading opcodes. -/
private theorem rex_is_not_leading_opc (w r b : UInt8) (hw : w ≤ 1) (hr : r ≤ 1) (hb : b ≤ 1) :
    rex w r 0 b ≠ 0xC3 ∧ rex w r 0 b ≠ 0x99 ∧ rex w r 0 b ≠ 0xE9 ∧
    rex w r 0 b ≠ 0x0F ∧ rex w r 0 b ≠ 0x66 := by
  rcases u8_eq_zero_or_one hw with rfl | rfl <;>
  rcases u8_eq_zero_or_one hr with rfl | rfl <;>
  rcases u8_eq_zero_or_one hb with rfl | rfl <;> decide

/-- Fast tactic: discharges any REX-prefixed instruction in O(1) without 256-case splitting. -/
macro "prove_rex_rr" w:term "," r1:ident "," r2:ident : tactic =>
  `(tactic| (
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields $w ($r1).hi1 ($r2).hi1 (by decide) (reg_hi1_le $r1) (reg_hi1_le $r2)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 ($r1).lo3 ($r2).lo3 (by decide) (reg_lo3_lt $r1) (reg_lo3_lt $r2)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc $w ($r1).hi1 ($r2).hi1 (by decide) (reg_hi1_le $r1) (reg_hi1_le $r2)
    simp only [encodeInsn, List.cons_append, List.nil_append, decodeInsn,
      s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip,
      bne_self_eq_false, beq_self_eq_true, Bool.false_eq_true, Bool.true_eq_false,
      Bool.false_and, Bool.and_false, Bool.true_and, Bool.and_true,
      Bool.false_or, Bool.or_false, ↓reduceIte]
    try rfl
    try decide))

macro "prove_rex_ext" w:term "," ext:term "," r:ident : tactic =>
  `(tactic| (
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields $w 0 ($r).hi1 (by decide) (by decide) (reg_hi1_le $r)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 $ext ($r).lo3 (by decide) (by decide) (reg_lo3_lt $r)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc $w 0 ($r).hi1 (by decide) (by decide) (reg_hi1_le $r)
    simp only [encodeInsn, List.cons_append, List.nil_append, decodeInsn,
      s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip,
      parseI32LE_le32i, Option.map_some,
      bne_self_eq_false, beq_self_eq_true, Bool.false_eq_true, Bool.true_eq_false,
      Bool.false_and, Bool.and_false, Bool.true_and, Bool.and_true,
      Bool.false_or, Bool.or_false, ↓reduceIte]
    try rfl
    try decide))

set_option linter.unusedSimpArgs false in
/-- Master x86-64 Codec Roundtrip Theorem:
    Every instruction emitted by `encodeInsn` decodes uniquely and unambiguously back to itself
    for ALL register combinations, immediate values, and trailing byte streams (`#UD`-free). -/
theorem x64_decode_encode_roundtrip (i : Insn) (rest : List UInt8) :
    decodeInsn (encodeInsn i ++ rest) = some (i, rest) := by
  cases i with
  | ret => rfl
  | cqo => rfl
  | cdq => rfl
  | jmpRel32 rel =>
    simp [encodeInsn, decodeInsn, parseI32LE_le32i]
  | jccRel32 cc rel =>
    cases cc <;> simp [encodeInsn, decodeInsn, Cond.opcode, Cond.ofOpcode, parseI32LE_le32i]
  | callRel32 rel =>
    have h := parseI32LE_le32i rel rest
    simp only [le32i, le32, List.cons_append, List.nil_append] at h
    simp only [encodeInsn, le32i, le32, List.cons_append, List.nil_append]
    rw [decodeInsn]
    · simp only [show ((0xE8 : UInt8) &&& 0xF0 != 0x40) = true from by decide,
        show ((0xE8 : UInt8) == 0xE8) = true from by decide, ↓reduceIte, h, Option.map_some]
    · decide
    · decide
    · decide
    · decide
    · intro _ _ hEq _; exact absurd hEq (by decide)
  | leaRip dst rel =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 dst.hi1 0 (by decide) (reg_hi1_le dst) (by decide)
    have ⟨m1, m2, m3⟩ := modrm_fields 0 dst.lo3 5 (by decide) (reg_lo3_lt dst) (by decide)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 dst.hi1 0 (by decide) (reg_hi1_le dst) (by decide)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3,
      reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | syscall => rfl
  | pushReg r => cases r <;> rfl
  | popReg r => cases r <;> rfl
  | movImm64 dst imm =>
    cases dst <;> simp [encodeInsn, decodeInsn, rex, Reg.hi1, Reg.lo3, Reg.code, decodeReg,
      Reg.ofCode, parseU64LE_le64]
  | movImm32 dst imm =>
    cases dst <;> simp [encodeInsn, decodeInsn, rex, Reg.hi1, Reg.lo3, Reg.code, decodeReg,
      Reg.ofCode, parseU32LE_le32]
  | movRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | movRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | movsx64_32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 dst.lo3 src.lo3 (by decide) (reg_lo3_lt dst) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | addRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | addRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | addImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 0 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | addImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 0 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | subRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | subRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | subImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | subImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | andRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | andRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | andImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | andImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | orRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | orRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | orImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 1 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | orImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 1 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | xorRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | xorRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 src.lo3 dst.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 dst.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | xorImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 6 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | xorImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 6 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | neg64 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 3 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | neg32 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 3 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | imulRR64 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 dst.lo3 src.lo3 (by decide) (reg_lo3_lt dst) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | imulRR32 dst src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 dst.lo3 src.lo3 (by decide) (reg_lo3_lt dst) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 dst.hi1 src.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | mul64 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | imul64 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | div64 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 6 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | idiv64 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | div32 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 6 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | idiv32 src =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 src.lo3 (by decide) (by decide) (reg_lo3_lt src)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 src.hi1 (by decide) (by decide) (reg_hi1_le src)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shlImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shrImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | sarImm64 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shlCl64 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shrCl64 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | sarCl64 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shlImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shrImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | sarImm32 dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shlCl32 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | shrCl32 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 5 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | sarCl32 dst =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | rol16Imm dst imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 dst.hi1 (by decide) (by decide) (reg_hi1_le dst)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 0 dst.lo3 (by decide) (by decide) (reg_lo3_lt dst)
    simp [encodeInsn, decodeInsn, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | bswap32 dst => cases dst <;> rfl
  | bswap64 dst => cases dst <;> rfl
  | cmpRR64 a b =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 b.lo3 a.lo3 (by decide) (reg_lo3_lt b) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | cmpRR32 a b =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 b.lo3 a.lo3 (by decide) (reg_lo3_lt b) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | cmpImm64 a imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 a.lo3 (by decide) (by decide) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | cmpImm32 a imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 7 a.lo3 (by decide) (by decide) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | testRR64 a b =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 b.lo3 a.lo3 (by decide) (reg_lo3_lt b) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | testRR32 a b =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 b.lo3 a.lo3 (by decide) (reg_lo3_lt b) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 b.hi1 a.hi1 (by decide) (reg_hi1_le b) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | testImm64 a imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 0 a.lo3 (by decide) (by decide) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | testImm32 a imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 0 a.lo3 (by decide) (by decide) (reg_lo3_lt a)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 a.hi1 (by decide) (by decide) (reg_hi1_le a)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip, parseI32LE_le32i]
  | load64 dst base disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 dst.lo3 (reg_lo3_lt dst) base disp rest, reg_hi1_lo3_roundtrip]
  | load32 dst base disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 dst.lo3 (reg_lo3_lt dst) base disp rest, reg_hi1_lo3_roundtrip]
  | load16z dst base disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 dst.lo3 (reg_lo3_lt dst) base disp rest, reg_hi1_lo3_roundtrip]
  | load8z dst base disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 dst.hi1 base.hi1 (by decide) (reg_hi1_le dst) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 dst.lo3 (reg_lo3_lt dst) base disp rest, reg_hi1_lo3_roundtrip]
  | store64 base src disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    have ⟨m1, _, _⟩ := modrm_fields 2 src.lo3 base.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt base)
    have hMem := decodeMemDisp32_encodeMemDisp32 src.lo3 (reg_lo3_lt src) base disp rest
    obtain ⟨tail, hCons⟩ := encodeMemDisp32_cons src.lo3 base disp
    rw [hCons, List.cons_append] at hMem
    simp [encodeInsn, hCons, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, hMem, reg_hi1_lo3_roundtrip]
  | store32 base src disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    have ⟨m1, _, _⟩ := modrm_fields 2 src.lo3 base.lo3 (by decide) (reg_lo3_lt src) (reg_lo3_lt base)
    have hMem := decodeMemDisp32_encodeMemDisp32 src.lo3 (reg_lo3_lt src) base disp rest
    obtain ⟨tail, hCons⟩ := encodeMemDisp32_cons src.lo3 base disp
    rw [hCons, List.cons_append] at hMem
    simp [encodeInsn, hCons, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, hMem, reg_hi1_lo3_roundtrip]
  | store16 base src disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 src.lo3 (reg_lo3_lt src) base disp rest, reg_hi1_lo3_roundtrip]
  | store8 base src disp =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 src.hi1 base.hi1 (by decide) (reg_hi1_le src) (reg_hi1_le base)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      decodeMemDisp32_encodeMemDisp32 src.lo3 (reg_lo3_lt src) base disp rest, reg_hi1_lo3_roundtrip]
  | subMemImm64 base disp imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 1 0 base.hi1 (by decide) (by decide) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 1 0 base.hi1 (by decide) (by decide) (reg_hi1_le base)
    have ⟨m1, _, _⟩ := modrm_fields 2 5 base.lo3 (by decide) (by decide) (reg_lo3_lt base)
    have hMem := decodeMemDisp32_encodeMemDisp32 5 (by decide) base disp (le32i imm ++ rest)
    obtain ⟨tail, hCons⟩ := encodeMemDisp32_cons 5 base disp
    rw [hCons, List.cons_append] at hMem
    simp [encodeInsn, hCons, List.append_assoc, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, hMem, parseI32LE_le32i]
  | storeMemImm32 base disp imm =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 base.hi1 (by decide) (by decide) (reg_hi1_le base)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 base.hi1 (by decide) (by decide) (reg_hi1_le base)
    have hMem := decodeMemDisp32_encodeMemDisp32 0 (by decide) base disp (le32i imm ++ rest)
    simp [encodeInsn, List.append_assoc, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5,
      hMem, parseI32LE_le32i]
  | jmpReg r =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 r.hi1 (by decide) (by decide) (reg_hi1_le r)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 4 r.lo3 (by decide) (by decide) (reg_lo3_lt r)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 r.hi1 (by decide) (by decide) (reg_hi1_le r)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]
  | callReg r =>
    have ⟨h1, h2, h3, h4, h5⟩ := rex_fields 0 0 r.hi1 (by decide) (by decide) (reg_hi1_le r)
    have ⟨m1, m2, m3⟩ := modrm_fields 3 2 r.lo3 (by decide) (by decide) (reg_lo3_lt r)
    have ⟨s1, s2, s3, s4, s5⟩ := rex_is_not_leading_opc 0 0 r.hi1 (by decide) (by decide) (reg_hi1_le r)
    simp [encodeInsn, decodeInsn, s1, s2, s3, s4, s5, h1, h2, h3, h4, h5, m1, m2, m3, reg_hi1_lo3_roundtrip]

/-- Injectivity of canonical x86-64 encoding. -/
theorem x64_encode_injective {i₁ i₂ : Insn} (h : encodeInsn i₁ = encodeInsn i₂) : i₁ = i₂ := by
  have h1 := x64_decode_encode_roundtrip i₁ []
  have h2 := x64_decode_encode_roundtrip i₂ []
  rw [List.append_nil] at h1 h2
  rw [h, h2] at h1
  injection h1 with hPair
  exact (Prod.mk.inj hPair).1.symm

/-- Every encoded x86-64 instruction emits at least 1 byte. -/
theorem x64_encode_nonempty (i : Insn) : encodeInsn i ≠ [] := by
  cases i <;> simp [encodeInsn, encodeMemDisp32]

end LeanSvmJit.X64
