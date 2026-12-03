/-
  LeanSvmJit.X64Decoder
  Verified production x86-64 machine-code decoder & operational semantics (`ProdInsn`)
  matching `crates/lean-svm-jit/src/x64.rs` bit-for-bit across all 109 emitted instruction
  variants (including short-form `disp0`/`disp8`/`imm8`/`rel8`/no-REX/SIB encodings emitted
  by `sbpf_jit.rs`).

  Proves:
  1. `decodeProdInsn_consumes_pos`: every decoded instruction consumes `1 ≤ len` bytes in-bounds.
  2. `decodeProdInsn_encodeInsn_sound`: exact round-trip soundness for ALL base `X64.Insn`
     encodings (`decodeProdInsn (encodeInsn i ++ tail) 0 = some (ofBaseInsn i, (encodeInsn i).length)`).
  3. `execProdInsn_ofBaseInsn`: exact operational-semantics agreement with `X64.execInsn`.
  4. `decodeProdInsn_header_mode{0,1,2}_sound`: exact byte-level soundness for all 3
     `sbpf_jit.rs` CU-check block headers (`mode 0 / 1 / 2`).

  Strictly standard axioms `[propext, Classical.choice, Quot.sound]`, 0 `sorry`, 0 warnings.
-/

import LeanSvmJit.X64

namespace LeanSvmJit.X64Decoder

open LeanSvmJit.X64

/-- Complete production x86-64 instruction AST mirroring `crates/lean-svm-jit/src/x64.rs::Insn`. -/
inductive ProdInsn where
  | movRR64       (dst src : Reg)
  | movRR32       (dst src : Reg)
  | movImm64      (dst : Reg) (imm : UInt64)
  | movImm32      (dst : Reg) (imm : UInt32)
  | movsx64_32    (dst src : Reg)
  | addRR64       (dst src : Reg)
  | addRR32       (dst src : Reg)
  | addImm64      (dst : Reg) (imm : Int32)
  | addImm32      (dst : Reg) (imm : Int32)
  | subRR64       (dst src : Reg)
  | subRR32       (dst src : Reg)
  | subImm64      (dst : Reg) (imm : Int32)
  | subImm32      (dst : Reg) (imm : Int32)
  | andRR64       (dst src : Reg)
  | andRR32       (dst src : Reg)
  | andImm64      (dst : Reg) (imm : Int32)
  | andImm32      (dst : Reg) (imm : Int32)
  | orRR64        (dst src : Reg)
  | orRR32        (dst src : Reg)
  | orImm64       (dst : Reg) (imm : Int32)
  | orImm32       (dst : Reg) (imm : Int32)
  | xorRR64       (dst src : Reg)
  | xorRR32       (dst src : Reg)
  | xorImm64      (dst : Reg) (imm : Int32)
  | xorImm32      (dst : Reg) (imm : Int32)
  | neg64         (dst : Reg)
  | neg32         (dst : Reg)
  | imulRR64      (dst src : Reg)
  | imulRR32      (dst src : Reg)
  | bsr64         (dst src : Reg)
  | cmove64       (dst src : Reg)
  | imulImm64     (dst src : Reg) (imm : Int32)
  | imulImm32     (dst src : Reg) (imm : Int32)
  | mul64         (src : Reg)
  | imul64        (src : Reg)
  | div64         (src : Reg)
  | idiv64        (src : Reg)
  | div32         (src : Reg)
  | idiv32        (src : Reg)
  | cqo
  | cdq
  | shlImm64      (dst : Reg) (imm : UInt8)
  | shrImm64      (dst : Reg) (imm : UInt8)
  | sarImm64      (dst : Reg) (imm : UInt8)
  | shlCl64       (dst : Reg)
  | shrCl64       (dst : Reg)
  | sarCl64       (dst : Reg)
  | shlImm32      (dst : Reg) (imm : UInt8)
  | shrImm32      (dst : Reg) (imm : UInt8)
  | sarImm32      (dst : Reg) (imm : UInt8)
  | shlCl32       (dst : Reg)
  | shrCl32       (dst : Reg)
  | sarCl32       (dst : Reg)
  | rol64Imm      (dst : Reg) (imm : UInt8)
  | ror64Imm      (dst : Reg) (imm : UInt8)
  | rol32Imm      (dst : Reg) (imm : UInt8)
  | ror32Imm      (dst : Reg) (imm : UInt8)
  | rol16Imm      (dst : Reg) (imm : UInt8)
  | bswap32       (dst : Reg)
  | bswap64       (dst : Reg)
  | cmpRR64       (a b : Reg)
  | cmpRR32       (a b : Reg)
  | cmpImm64      (a : Reg) (imm : Int32)
  | cmpImm32      (a : Reg) (imm : Int32)
  | testRR64      (a b : Reg)
  | testRR32      (a b : Reg)
  | testImm64     (a : Reg) (imm : Int32)
  | testImm32     (a : Reg) (imm : Int32)
  | load64        (dst base : Reg) (disp : Int32)
  | load32        (dst base : Reg) (disp : Int32)
  | load32s       (dst base : Reg) (disp : Int32)
  | load16z       (dst base : Reg) (disp : Int32)
  | load8z        (dst base : Reg) (disp : Int32)
  | store64       (base src : Reg) (disp : Int32)
  | store32       (base src : Reg) (disp : Int32)
  | store16       (base src : Reg) (disp : Int32)
  | store8        (base src : Reg) (disp : Int32)
  | loadSib64     (dst base idx : Reg) (disp : Int32)
  | loadSib32     (dst base idx : Reg) (disp : Int32)
  | loadSib16z    (dst base idx : Reg) (disp : Int32)
  | loadSib8z     (dst base idx : Reg) (disp : Int32)
  | storeSib64    (base idx : Reg) (disp : Int32) (src : Reg)
  | storeSib32    (base idx : Reg) (disp : Int32) (src : Reg)
  | storeSib16    (base idx : Reg) (disp : Int32) (src : Reg)
  | storeSib8     (base idx : Reg) (disp : Int32) (src : Reg)
  | leaDisp64     (dst base : Reg) (disp : Int32)
  | leaSib64      (dst base idx : Reg) (scale : UInt8) (disp : Int32)
  | addMemImm64   (base : Reg) (disp : Int32) (imm : Int32)
  | subMemImm64   (base : Reg) (disp : Int32) (imm : Int32)
  | subMemImm32   (base : Reg) (disp : Int32) (imm : Int32)
  | addMemRR64    (base : Reg) (disp : Int32) (src : Reg)
  | subMemRR64    (base : Reg) (disp : Int32) (src : Reg)
  | cmpMemRR64    (base : Reg) (disp : Int32) (src : Reg)
  | cmpMemImm64   (base : Reg) (disp : Int32) (imm : Int32)
  | cmpMemSibRR64 (base idx : Reg) (disp : Int32) (src : Reg)
  | addRegMem64   (dst base : Reg) (disp : Int32)
  | addRegMemSib64 (dst base idx : Reg) (disp : Int32)
  | subRegMem64   (dst base : Reg) (disp : Int32)
  | subRegMemSib64 (dst base idx : Reg) (disp : Int32)
  | storeMemImm64 (base : Reg) (disp : Int32) (imm : Int32)
  | storeMemImm32 (base : Reg) (disp : Int32) (imm : Int32)
  | storeMemImm16 (base : Reg) (disp : Int32) (imm : UInt16)
  | storeMemImm8  (base : Reg) (disp : Int32) (imm : UInt8)
  | jmpRel32      (rel : Int32)
  | jccRel32      (cc : Cond) (rel : Int32)
  | callRel32     (rel : Int32)
  | leaRip        (dst : Reg) (rel : Int32)
  | syscall
  | jmpReg        (r : Reg)
  | callReg       (r : Reg)
  | callMem64     (base : Reg) (disp : Int32)
  | ret
  | pushReg       (r : Reg)
  | popReg        (r : Reg)
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Embed canonical base `X64.Insn` into `ProdInsn`. -/
def ofBaseInsn : X64.Insn → ProdInsn
  | .movRR64 d s        => .movRR64 d s
  | .movRR32 d s        => .movRR32 d s
  | .movImm64 d i       => .movImm64 d i
  | .movImm32 d i       => .movImm32 d i
  | .movsx64_32 d s     => .movsx64_32 d s
  | .addRR64 d s        => .addRR64 d s
  | .addRR32 d s        => .addRR32 d s
  | .addImm64 d i       => .addImm64 d i
  | .addImm32 d i       => .addImm32 d i
  | .subRR64 d s        => .subRR64 d s
  | .subRR32 d s        => .subRR32 d s
  | .subImm64 d i       => .subImm64 d i
  | .subImm32 d i       => .subImm32 d i
  | .andRR64 d s        => .andRR64 d s
  | .andRR32 d s        => .andRR32 d s
  | .andImm64 d i       => .andImm64 d i
  | .andImm32 d i       => .andImm32 d i
  | .orRR64 d s         => .orRR64 d s
  | .orRR32 d s         => .orRR32 d s
  | .orImm64 d i        => .orImm64 d i
  | .orImm32 d i        => .orImm32 d i
  | .xorRR64 d s        => .xorRR64 d s
  | .xorRR32 d s        => .xorRR32 d s
  | .xorImm64 d i       => .xorImm64 d i
  | .xorImm32 d i       => .xorImm32 d i
  | .neg64 d            => .neg64 d
  | .neg32 d            => .neg32 d
  | .imulRR64 d s       => .imulRR64 d s
  | .imulRR32 d s       => .imulRR32 d s
  | .mul64 s            => .mul64 s
  | .imul64 s           => .imul64 s
  | .div64 s            => .div64 s
  | .idiv64 s           => .idiv64 s
  | .div32 s            => .div32 s
  | .idiv32 s           => .idiv32 s
  | .cqo                => .cqo
  | .cdq                => .cdq
  | .shlImm64 d i       => .shlImm64 d i
  | .shrImm64 d i       => .shrImm64 d i
  | .sarImm64 d i       => .sarImm64 d i
  | .shlCl64 d          => .shlCl64 d
  | .shrCl64 d          => .shrCl64 d
  | .sarCl64 d          => .sarCl64 d
  | .shlImm32 d i       => .shlImm32 d i
  | .shrImm32 d i       => .shrImm32 d i
  | .sarImm32 d i       => .sarImm32 d i
  | .shlCl32 d          => .shlCl32 d
  | .shrCl32 d          => .shrCl32 d
  | .sarCl32 d          => .sarCl32 d
  | .rol16Imm d i       => .rol16Imm d i
  | .bswap32 d          => .bswap32 d
  | .bswap64 d          => .bswap64 d
  | .cmpRR64 a b        => .cmpRR64 a b
  | .cmpRR32 a b        => .cmpRR32 a b
  | .cmpImm64 a i       => .cmpImm64 a i
  | .cmpImm32 a i       => .cmpImm32 a i
  | .testRR64 a b       => .testRR64 a b
  | .testRR32 a b       => .testRR32 a b
  | .testImm64 a i      => .testImm64 a i
  | .testImm32 a i      => .testImm32 a i
  | .load64 d b disp    => .load64 d b disp
  | .load32 d b disp    => .load32 d b disp
  | .load16z d b disp   => .load16z d b disp
  | .load8z d b disp    => .load8z d b disp
  | .store64 b s disp   => .store64 b s disp
  | .store32 b s disp   => .store32 b s disp
  | .store16 b s disp   => .store16 b s disp
  | .store8 b s disp    => .store8 b s disp
  | .subMemImm64 b d i  => .subMemImm64 b d i
  | .storeMemImm32 b d i => .storeMemImm32 b d i
  | .jmpRel32 r         => .jmpRel32 r
  | .jccRel32 c r       => .jccRel32 c r
  | .callRel32 r        => .callRel32 r
  | .leaRip d r         => .leaRip d r
  | .syscall            => .syscall
  | .jmpReg r           => .jmpReg r
  | .callReg r          => .callReg r
  | .ret                => .ret
  | .pushReg r          => .pushReg r
  | .popReg r           => .popReg r

/-! ### 1. Exact Byte Decoder (`decodeProdInsn`) Matching `x64.rs::decode_insn` -/

private def getB (bs : ByteArray) (pos : Nat) : Option UInt8 :=
  if h : pos < bs.size then some (bs.get pos h) else none

private def getI8AsI32 (bs : ByteArray) (pos : Nat) : Option Int32 :=
  (getB bs pos).map fun b => Int32.ofInt (Int8.ofUInt8 b).toInt

private def getU16LE (bs : ByteArray) (pos : Nat) : Option UInt16 := do
  let b0 ← getB bs pos
  let b1 ← getB bs (pos + 1)
  return b0.toUInt16 ||| (b1.toUInt16 <<< 8)

private def getU32LE (bs : ByteArray) (pos : Nat) : Option UInt32 := do
  let b0 ← getB bs pos
  let b1 ← getB bs (pos + 1)
  let b2 ← getB bs (pos + 2)
  let b3 ← getB bs (pos + 3)
  return b0.toUInt32 ||| (b1.toUInt32 <<< 8) ||| (b2.toUInt32 <<< 16) ||| (b3.toUInt32 <<< 24)

private def getI32LE (bs : ByteArray) (pos : Nat) : Option Int32 :=
  (getU32LE bs pos).map Int32.ofUInt32

private def getU64LE (bs : ByteArray) (pos : Nat) : Option UInt64 := do
  let lo ← getU32LE bs pos
  let hi ← getU32LE bs (pos + 4)
  return lo.toUInt64 ||| (hi.toUInt64 <<< 32)

private def decReg (hi lo : UInt8) : Option Reg :=
  Reg.ofCode (((hi &&& 1) <<< 3) ||| (lo &&& 7))

inductive DecMem where
  | baseDisp (base : Reg) (disp : Int32)
  | sib      (base idx : Reg) (scale : UInt8) (disp : Int32)
  deriving Repr, BEq, DecidableEq

private def decMemOperand (rxX rxB : UInt8) (bs : ByteArray) (pos : Nat) :
    Option (UInt8 × DecMem × Nat) := do
  let m ← getB bs pos
  let md := (m >>> 6) &&& 3
  if md == 3 then none
  else
    let regF := (m >>> 3) &&& 7
    let rmF := m &&& 7
    if rmF == 4 then
      let sib ← getB bs (pos + 1)
      let scale := (sib >>> 6) &&& 3
      let idxF := (sib >>> 3) &&& 7
      let baseF := sib &&& 7
      if rxX == 0 && idxF == 4 then
        if sib != 0x24 then none
        else
          let base ← decReg rxB 4
          match md with
          | 0 => some (regF, .baseDisp base 0, 2)
          | 1 =>
            let d ← getI8AsI32 bs (pos + 2)
            some (regF, .baseDisp base d, 3)
          | 2 =>
            let d ← getI32LE bs (pos + 2)
            some (regF, .baseDisp base d, 6)
          | _ => none
      else
        if md == 0 && baseF == 5 then none
        else
          let base ← decReg rxB baseF
          let idx ← decReg rxX idxF
          match md with
          | 0 => some (regF, .sib base idx scale 0, 2)
          | 1 =>
            let d ← getI8AsI32 bs (pos + 2)
            some (regF, .sib base idx scale d, 3)
          | 2 =>
            let d ← getI32LE bs (pos + 2)
            some (regF, .sib base idx scale d, 6)
          | _ => none
    else
      if rxX != 0 then none
      else
        let base ← decReg rxB rmF
        match md with
        | 0 => if rmF == 5 then none else some (regF, .baseDisp base 0, 1)
        | 1 =>
          let d ← getI8AsI32 bs (pos + 1)
          some (regF, .baseDisp base d, 2)
        | 2 =>
          let d ← getI32LE bs (pos + 1)
          some (regF, .baseDisp base d, 5)
        | _ => none

private def decMemDisp (rxB : UInt8) (bs : ByteArray) (pos : Nat) :
    Option (UInt8 × Reg × Int32 × Nat) := do
  let (rf, mem, n) ← decMemOperand 0 rxB bs pos
  match mem with
  | .baseDisp base disp => some (rf, base, disp, n)
  | .sib .. => none

/-- Raw byte-level x86-64 decoder mirroring `x64.rs::decode_insn` bit-for-bit. -/
def decodeProdInsnRaw (bs : ByteArray) (pos : Nat) : Option (ProdInsn × Nat) := do
  let b0 ← getB bs pos
  -- 1. Non-REX short encodings & prefixes (`C3, 99, E8, E9, EB, 50..5F, B8..BF, 31, 85, C6, C7, 70..7F, 0F, 66`)
  if b0 == 0xC3 then
    return (.ret, 1)
  else if b0 == 0x99 then
    return (.cdq, 1)
  else if b0 == 0xE8 then
    let rel ← getI32LE bs (pos + 1)
    return (.callRel32 rel, 5)
  else if b0 == 0xE9 then
    let rel ← getI32LE bs (pos + 1)
    return (.jmpRel32 rel, 5)
  else if b0 == 0xEB then
    let rel ← getI8AsI32 bs (pos + 1)
    return (.jmpRel32 rel, 2)
  else if 0x50 ≤ b0 && b0 ≤ 0x57 then
    let r ← decReg 0 (b0 - 0x50)
    return (.pushReg r, 1)
  else if 0x58 ≤ b0 && b0 ≤ 0x5F then
    let r ← decReg 0 (b0 - 0x58)
    return (.popReg r, 1)
  else if 0xB8 ≤ b0 && b0 ≤ 0xBF then
    let r ← decReg 0 (b0 - 0xB8)
    let imm ← getU32LE bs (pos + 1)
    return (.movImm32 r imm, 5)
  else if b0 == 0x31 then
    let m ← getB bs (pos + 1)
    if ((m >>> 6) &&& 3) != 3 then none
    else
      let d ← decReg 0 (m &&& 7)
      let s ← decReg 0 ((m >>> 3) &&& 7)
      return (.xorRR32 d s, 2)
  else if b0 == 0x85 then
    let m ← getB bs (pos + 1)
    if ((m >>> 6) &&& 3) != 3 then none
    else
      let d ← decReg 0 (m &&& 7)
      let s ← decReg 0 ((m >>> 3) &&& 7)
      return (.testRR32 d s, 2)
  else if b0 == 0xC6 then
    let (rf, base, disp, n) ← decMemDisp 0 bs (pos + 1)
    if rf != 0 then none
    else
      let imm ← getB bs (pos + 1 + n)
      return (.storeMemImm8 base disp imm, 2 + n)
  else if b0 == 0xC7 then
    let (rf, base, disp, n) ← decMemDisp 0 bs (pos + 1)
    if rf != 0 then none
    else
      let imm ← getI32LE bs (pos + 1 + n)
      return (.storeMemImm32 base disp imm, 5 + n)
  else if 0x70 ≤ b0 && b0 ≤ 0x7F then
    let cc ← Cond.ofOpcode (0x80 ||| (b0 &&& 0x0F))
    let rel ← getI8AsI32 bs (pos + 1)
    return (.jccRel32 cc rel, 2)
  else if b0 == 0x0F then
    let b1 ← getB bs (pos + 1)
    if b1 == 0x05 then
      return (.syscall, 2)
    else if b1 == 0xB6 then
      let (rf, mem, n) ← decMemOperand 0 0 bs (pos + 2)
      let d ← decReg 0 rf
      match mem with
      | .baseDisp base disp => return (.load8z d base disp, 2 + n)
      | .sib base idx 0 disp => return (.loadSib8z d base idx disp, 2 + n)
      | _ => none
    else if b1 == 0xB7 then
      let (rf, mem, n) ← decMemOperand 0 0 bs (pos + 2)
      let d ← decReg 0 rf
      match mem with
      | .baseDisp base disp => return (.load16z d base disp, 2 + n)
      | .sib base idx 0 disp => return (.loadSib16z d base idx disp, 2 + n)
      | _ => none
    else
      let cc ← Cond.ofOpcode b1
      let rel ← getI32LE bs (pos + 2)
      return (.jccRel32 cc rel, 6)
  else if b0 == 0x66 then
    let b1 ← getB bs (pos + 1)
    if b1 == 0x89 then
      let (rf, mem, n) ← decMemOperand 0 0 bs (pos + 2)
      let src ← decReg 0 rf
      match mem with
      | .baseDisp base disp => return (.store16 base src disp, 2 + n)
      | .sib base idx 0 disp => return (.storeSib16 base idx disp src, 2 + n)
      | _ => none
    else if b1 == 0xC7 then
      let (rf, base, disp, n) ← decMemDisp 0 bs (pos + 2)
      if rf != 0 then none
      else
        let imm ← getU16LE bs (pos + 2 + n)
        return (.storeMemImm16 base disp imm, 4 + n)
    else if (b1 &&& 0xF0) != 0x40 then none
    else
      let opc ← getB bs (pos + 2)
      let rxW := (b1 >>> 3) &&& 1
      let rxR := (b1 >>> 2) &&& 1
      let rxX := (b1 >>> 1) &&& 1
      let rxB := b1 &&& 1
      if rxW != 0 then none
      else if opc == 0xC1 then
        if rxX != 0 || rxR != 0 then none
        else
          let m ← getB bs (pos + 3)
          let imm ← getB bs (pos + 4)
          if ((m >>> 6) &&& 3) != 3 || ((m >>> 3) &&& 7) != 0 then none
          else
            let d ← decReg rxB (m &&& 7)
            return (.rol16Imm d imm, 5)
      else if opc == 0x89 then
        let (rf, mem, n) ← decMemOperand rxX rxB bs (pos + 3)
        let src ← decReg rxR rf
        match mem with
        | .baseDisp base disp => return (.store16 base src disp, 3 + n)
        | .sib base idx 0 disp => return (.storeSib16 base idx disp src, 3 + n)
        | _ => none
      else if opc == 0xC7 && rxR == 0 && rxX == 0 then
        let (rf, base, disp, n) ← decMemDisp rxB bs (pos + 3)
        if rf != 0 then none
        else
          let imm ← getU16LE bs (pos + 3 + n)
          return (.storeMemImm16 base disp imm, 5 + n)
      else none
  -- 2. REX-prefixed (`0x40..0x4F`) and Pass 40A REX-elided 32-bit/8-bit/indirect-call instructions
  else
    let hasRex := (b0 &&& 0xF0) == 0x40
    let rexOptOk := b0 == 0x01 || b0 == 0x09 || b0 == 0x21 || b0 == 0x29 || b0 == 0x39
                    || b0 == 0x69 || b0 == 0x6B
                    || b0 == 0x81 || b0 == 0x83 || b0 == 0x88 || b0 == 0x89 || b0 == 0x8B
                    || b0 == 0xC1 || b0 == 0xD1 || b0 == 0xD3 || b0 == 0xF7 || b0 == 0xFF
    if !hasRex && !rexOptOk then none
    else
    let rx : UInt8 := if hasRex then b0 else 0x40
    let p : Nat := if hasRex then 1 else 0
    let opc ← if hasRex then getB bs (pos + 1) else some b0
    let opPos : Nat := pos + p + 1
    let rxW := (rx >>> 3) &&& 1
    let rxR := (rx >>> 2) &&& 1
    let rxX := (rx >>> 1) &&& 1
    let rxB := rx &&& 1
    let sibOk := opc == 0x03 || opc == 0x0F || opc == 0x2B || opc == 0x39
                 || opc == 0x88 || opc == 0x89 || opc == 0x8B || opc == 0x8D
    if rxX != 0 && !sibOk then none
    else if hasRex && opc == 0x99 then
      if rx == 0x48 then return (.cqo, 2) else none
    else if hasRex && 0x50 ≤ opc && opc ≤ 0x57 then
      if rxW != 0 || rxR != 0 then none
      else
        let r ← decReg rxB (opc - 0x50)
        return (.pushReg r, 2)
    else if hasRex && 0x58 ≤ opc && opc ≤ 0x5F then
      if rxW != 0 || rxR != 0 then none
      else
        let r ← decReg rxB (opc - 0x58)
        return (.popReg r, 2)
    else if hasRex && 0xB8 ≤ opc && opc ≤ 0xBF then
      if rxR != 0 then none
      else
        let dst ← decReg rxB (opc - 0xB8)
        if rxW == 1 then
          let imm ← getU64LE bs opPos
          return (.movImm64 dst imm, 10)
        else
          let imm ← getU32LE bs opPos
          return (.movImm32 dst imm, 6)
    else match opc with
    | 0x0F =>
      if !hasRex then none
      else
      let b2 ← getB bs opPos
      if b2 == 0x44 && rxW == 1 && rxX == 0 then
        let m ← getB bs (opPos + 1)
        if ((m >>> 6) &&& 3) != 3 then none
        else
          let d ← decReg rxR ((m >>> 3) &&& 7)
          let s ← decReg rxB (m &&& 7)
          return (.cmove64 d s, 4)
      else if b2 == 0xAF && rxX == 0 then
        let m ← getB bs (opPos + 1)
        if ((m >>> 6) &&& 3) != 3 then none
        else
          let d ← decReg rxR ((m >>> 3) &&& 7)
          let s ← decReg rxB (m &&& 7)
          return (if rxW == 1 then .imulRR64 d s else .imulRR32 d s, 4)
      else if b2 == 0xBD && rxW == 1 && rxX == 0 then
        let m ← getB bs (opPos + 1)
        if ((m >>> 6) &&& 3) != 3 then none
        else
          let d ← decReg rxR ((m >>> 3) &&& 7)
          let s ← decReg rxB (m &&& 7)
          return (.bsr64 d s, 4)
      else if b2 == 0xB6 && rxW == 0 then
        let (rf, mem, n) ← decMemOperand rxX rxB bs (opPos + 1)
        let d ← decReg rxR rf
        match mem with
        | .baseDisp base disp => return (.load8z d base disp, 3 + n)
        | .sib base idx 0 disp => return (.loadSib8z d base idx disp, 3 + n)
        | _ => none
      else if b2 == 0xB7 && rxW == 0 then
        let (rf, mem, n) ← decMemOperand rxX rxB bs (opPos + 1)
        let d ← decReg rxR rf
        match mem with
        | .baseDisp base disp => return (.load16z d base disp, 3 + n)
        | .sib base idx 0 disp => return (.loadSib16z d base idx disp, 3 + n)
        | _ => none
      else if 0xC8 ≤ b2 && b2 ≤ 0xCF && rxR == 0 && rxX == 0 then
        let d ← decReg rxB (b2 - 0xC8)
        return (if rxW == 1 then .bswap64 d else .bswap32 d, 3)
      else none
    | 0x69 =>
      let m ← getB bs opPos
      if ((m >>> 6) &&& 3) != 3 then none
      else
        let d ← decReg rxR ((m >>> 3) &&& 7)
        let s ← decReg rxB (m &&& 7)
        let imm ← getI32LE bs (opPos + 1)
        return (if rxW == 1 then .imulImm64 d s imm else .imulImm32 d s imm, p + 6)
    | 0x6B =>
      let m ← getB bs opPos
      if ((m >>> 6) &&& 3) != 3 then none
      else
        let d ← decReg rxR ((m >>> 3) &&& 7)
        let s ← decReg rxB (m &&& 7)
        let imm ← getI8AsI32 bs (opPos + 1)
        return (if rxW == 1 then .imulImm64 d s imm else .imulImm32 d s imm, p + 3)
    | 0x8B =>
      let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
      let d ← decReg rxR rf
      match mem with
      | .baseDisp base disp =>
        return (if rxW == 1 then .load64 d base disp else .load32 d base disp, p + 1 + n)
      | .sib base idx 0 disp =>
        return (if rxW == 1 then .loadSib64 d base idx disp else .loadSib32 d base idx disp, p + 1 + n)
      | _ => none
    | 0x8D =>
      if !hasRex || rxW != 1 then none
      else
        let m ← getB bs opPos
        if rxX == 0 && rxB == 0 && ((m >>> 6) &&& 3) == 0 && (m &&& 7) == 5 then
          let d ← decReg rxR ((m >>> 3) &&& 7)
          let rel ← getI32LE bs (opPos + 1)
          return (.leaRip d rel, 7)
        else
          let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
          let d ← decReg rxR rf
          match mem with
          | .baseDisp base disp => return (.leaDisp64 d base disp, 2 + n)
          | .sib base idx scale disp => return (.leaSib64 d base idx scale disp, 2 + n)
    | 0x88 =>
      if rxW != 0 then none
      else
        let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
        if !hasRex && rf ≥ 4 then none
        else
          let s ← decReg rxR rf
          match mem with
          | .baseDisp base disp => return (.store8 base s disp, p + 1 + n)
          | .sib base idx 0 disp => return (.storeSib8 base idx disp s, p + 1 + n)
          | _ => none
    | 0xC6 =>
      if !hasRex || rxW != 0 || rxR != 0 then none
      else
        let (rf, base, disp, n) ← decMemDisp rxB bs opPos
        if rf != 0 then none
        else
          let imm ← getB bs (opPos + n)
          return (.storeMemImm8 base disp imm, 3 + n)
    | 0xC7 =>
      if !hasRex || rxR != 0 then none
      else
        let m ← getB bs opPos
        if rxW == 1 && rxX == 0 && ((m >>> 6) &&& 3) == 3 && ((m >>> 3) &&& 7) == 0 then
          let d ← decReg rxB (m &&& 7)
          let imm ← getI32LE bs (opPos + 1)
          return (.movImm64 d (Int64.ofInt imm.toInt).toUInt64, 7)
        else
          let (rf, base, disp, n) ← decMemDisp rxB bs opPos
          if rf != 0 then none
          else
            let imm ← getI32LE bs (opPos + n)
            return (if rxW == 1 then .storeMemImm64 base disp imm else .storeMemImm32 base disp imm, 6 + n)
    | 0x89 =>
      let m ← getB bs opPos
      if ((m >>> 6) &&& 3) == 3 then
        if rxX != 0 then none
        else
          let d ← decReg rxB (m &&& 7)
          let s ← decReg rxR ((m >>> 3) &&& 7)
          return (if rxW == 1 then .movRR64 d s else .movRR32 d s, p + 2)
      else
        let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
        let s ← decReg rxR rf
        match mem with
        | .baseDisp base disp =>
          return (if rxW == 1 then .store64 base s disp else .store32 base s disp, p + 1 + n)
        | .sib base idx 0 disp =>
          return (if rxW == 1 then .storeSib64 base idx disp s else .storeSib32 base idx disp s, p + 1 + n)
        | _ => none
    | 0x81 =>
      if rxR != 0 then none
      else
        let m ← getB bs opPos
        if ((m >>> 6) &&& 3) < 3 then
          let (rf, base, disp, n) ← decMemDisp rxB bs opPos
          let imm ← getI32LE bs (opPos + n)
          match rf, rxW == 1 with
          | 0, true  => return (.addMemImm64 base disp imm, p + 5 + n)
          | 5, true  => return (.subMemImm64 base disp imm, p + 5 + n)
          | 5, false => return (.subMemImm32 base disp imm, p + 5 + n)
          | 7, true  => return (.cmpMemImm64 base disp imm, p + 5 + n)
          | _, _ => none
        else
          let d ← decReg rxB (m &&& 7)
          let imm ← getI32LE bs (opPos + 1)
          match (m >>> 3) &&& 7, rxW == 1 with
          | 0, true  => return (.addImm64 d imm, p + 6)
          | 0, false => return (.addImm32 d imm, p + 6)
          | 1, true  => return (.orImm64 d imm, p + 6)
          | 1, false => return (.orImm32 d imm, p + 6)
          | 4, true  => return (.andImm64 d imm, p + 6)
          | 4, false => return (.andImm32 d imm, p + 6)
          | 5, true  => return (.subImm64 d imm, p + 6)
          | 5, false => return (.subImm32 d imm, p + 6)
          | 6, true  => return (.xorImm64 d imm, p + 6)
          | 6, false => return (.xorImm32 d imm, p + 6)
          | 7, true  => return (.cmpImm64 d imm, p + 6)
          | 7, false => return (.cmpImm32 d imm, p + 6)
          | _, _ => none
    | 0x83 =>
      if rxR != 0 then none
      else
        let m ← getB bs opPos
        if ((m >>> 6) &&& 3) < 3 then
          let (rf, base, disp, n) ← decMemDisp rxB bs opPos
          let imm ← getI8AsI32 bs (opPos + n)
          match rf, rxW == 1 with
          | 0, true  => return (.addMemImm64 base disp imm, p + 2 + n)
          | 5, true  => return (.subMemImm64 base disp imm, p + 2 + n)
          | 5, false => return (.subMemImm32 base disp imm, p + 2 + n)
          | 7, true  => return (.cmpMemImm64 base disp imm, p + 2 + n)
          | _, _ => none
        else
          let d ← decReg rxB (m &&& 7)
          let imm ← getI8AsI32 bs (opPos + 1)
          match (m >>> 3) &&& 7, rxW == 1 with
          | 0, true  => return (.addImm64 d imm, p + 3)
          | 0, false => return (.addImm32 d imm, p + 3)
          | 1, true  => return (.orImm64 d imm, p + 3)
          | 1, false => return (.orImm32 d imm, p + 3)
          | 4, true  => return (.andImm64 d imm, p + 3)
          | 4, false => return (.andImm32 d imm, p + 3)
          | 5, true  => return (.subImm64 d imm, p + 3)
          | 5, false => return (.subImm32 d imm, p + 3)
          | 6, true  => return (.xorImm64 d imm, p + 3)
          | 6, false => return (.xorImm32 d imm, p + 3)
          | 7, true  => return (.cmpImm64 d imm, p + 3)
          | 7, false => return (.cmpImm32 d imm, p + 3)
          | _, _ => none
    | 0xF7 =>
      let m ← getB bs opPos
      if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
      else
        let r ← decReg rxB (m &&& 7)
        match (m >>> 3) &&& 7, rxW == 1 with
        | 0, true  => let imm ← getI32LE bs (opPos + 1); return (.testImm64 r imm, p + 6)
        | 0, false => let imm ← getI32LE bs (opPos + 1); return (.testImm32 r imm, p + 6)
        | 3, true  => return (.neg64 r, p + 2)
        | 3, false => return (.neg32 r, p + 2)
        | 4, true  => return (.mul64 r, p + 2)
        | 5, true  => return (.imul64 r, p + 2)
        | 6, true  => return (.div64 r, p + 2)
        | 6, false => return (.div32 r, p + 2)
        | 7, true  => return (.idiv64 r, p + 2)
        | 7, false => return (.idiv32 r, p + 2)
        | _, _ => none
    | 0xC1 =>
      let m ← getB bs opPos
      let imm ← getB bs (opPos + 1)
      if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
      else
        let d ← decReg rxB (m &&& 7)
        match (m >>> 3) &&& 7, rxW == 1 with
        | 0, true  => return (.rol64Imm d imm, p + 3)
        | 0, false => return (.rol32Imm d imm, p + 3)
        | 1, true  => return (.ror64Imm d imm, p + 3)
        | 1, false => return (.ror32Imm d imm, p + 3)
        | 4, true  => return (.shlImm64 d imm, p + 3)
        | 4, false => return (.shlImm32 d imm, p + 3)
        | 5, true  => return (.shrImm64 d imm, p + 3)
        | 5, false => return (.shrImm32 d imm, p + 3)
        | 7, true  => return (.sarImm64 d imm, p + 3)
        | 7, false => return (.sarImm32 d imm, p + 3)
        | _, _ => none
    | 0xD1 =>
      let m ← getB bs opPos
      if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
      else
        let d ← decReg rxB (m &&& 7)
        match (m >>> 3) &&& 7, rxW == 1 with
        | 0, true  => return (.rol64Imm d 1, p + 2)
        | 0, false => return (.rol32Imm d 1, p + 2)
        | 1, true  => return (.ror64Imm d 1, p + 2)
        | 1, false => return (.ror32Imm d 1, p + 2)
        | 4, true  => return (.shlImm64 d 1, p + 2)
        | 4, false => return (.shlImm32 d 1, p + 2)
        | 5, true  => return (.shrImm64 d 1, p + 2)
        | 5, false => return (.shrImm32 d 1, p + 2)
        | 7, true  => return (.sarImm64 d 1, p + 2)
        | 7, false => return (.sarImm32 d 1, p + 2)
        | _, _ => none
    | 0xD3 =>
      let m ← getB bs opPos
      if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
      else
        let d ← decReg rxB (m &&& 7)
        match (m >>> 3) &&& 7, rxW == 1 with
        | 4, true  => return (.shlCl64 d, p + 2)
        | 4, false => return (.shlCl32 d, p + 2)
        | 5, true  => return (.shrCl64 d, p + 2)
        | 5, false => return (.shrCl32 d, p + 2)
        | 7, true  => return (.sarCl64 d, p + 2)
        | 7, false => return (.sarCl32 d, p + 2)
        | _, _ => none
    | 0xFF =>
      let m ← getB bs opPos
      if rxW != 0 || rxR != 0 then none
      else if ((m >>> 6) &&& 3) == 3 then
        let r ← decReg rxB (m &&& 7)
        match (m >>> 3) &&& 7 with
        | 2 => return (.callReg r, p + 2)
        | 4 => return (.jmpReg r, p + 2)
        | _ => none
      else
        let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
        match rf, mem with
        | 2, .baseDisp base disp => return (.callMem64 base disp, p + 1 + n)
        | _, _ => none
    | 0x63 =>
      if !hasRex || rxW != 1 then none
      else
        let m ← getB bs opPos
        if ((m >>> 6) &&& 3) == 3 then
          let d ← decReg rxR ((m >>> 3) &&& 7)
          let s ← decReg rxB (m &&& 7)
          return (.movsx64_32 d s, 3)
        else
          let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
          let d ← decReg rxR rf
          match mem with
          | .baseDisp base disp => return (.load32s d base disp, 2 + n)
          | _ => none
    | 0x03 | 0x2B =>
      if !hasRex || rxW != 1 then none
      else
        let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
        let d ← decReg rxR rf
        match mem with
        | .baseDisp base disp =>
          return (if opc == 0x03 then .addRegMem64 d base disp else .subRegMem64 d base disp, 2 + n)
        | .sib base idx 0 disp =>
          return (if opc == 0x03 then .addRegMemSib64 d base idx disp else .subRegMemSib64 d base idx disp, 2 + n)
        | _ => none
    | 0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 | 0x85 =>
      let m ← getB bs opPos
      if ((m >>> 6) &&& 3) != 3 then
        if hasRex && rxW == 1 && (opc == 0x01 || opc == 0x29 || opc == 0x39) then
          let (rf, mem, n) ← decMemOperand rxX rxB bs opPos
          let s ← decReg rxR rf
          match opc, mem with
          | 0x01, .baseDisp base disp => return (.addMemRR64 base disp s, 2 + n)
          | 0x29, .baseDisp base disp => return (.subMemRR64 base disp s, 2 + n)
          | 0x39, .baseDisp base disp => return (.cmpMemRR64 base disp s, 2 + n)
          | 0x39, .sib base idx 0 disp => return (.cmpMemSibRR64 base idx disp s, 2 + n)
          | _, _ => none
        else none
      else if rxX != 0 then none
      else
        let d ← decReg rxB (m &&& 7)
        let s ← decReg rxR ((m >>> 3) &&& 7)
        match opc, rxW == 1 with
        | 0x01, true  => return (.addRR64 d s, p + 2)
        | 0x01, false => return (.addRR32 d s, p + 2)
        | 0x09, true  => return (.orRR64 d s, p + 2)
        | 0x09, false => return (.orRR32 d s, p + 2)
        | 0x21, true  => return (.andRR64 d s, p + 2)
        | 0x21, false => return (.andRR32 d s, p + 2)
        | 0x29, true  => return (.subRR64 d s, p + 2)
        | 0x29, false => return (.subRR32 d s, p + 2)
        | 0x31, true  => return (.xorRR64 d s, p + 2)
        | 0x31, false => return (.xorRR32 d s, p + 2)
        | 0x39, true  => return (.cmpRR64 d s, p + 2)
        | 0x39, false => return (.cmpRR32 d s, p + 2)
        | 0x85, true  => return (.testRR64 d s, p + 2)
        | 0x85, false => return (.testRR32 d s, p + 2)
        | _, _ => none
    | _ => none

/-- Decode a single x86-64 instruction from `bs` starting at byte offset `pos`.
    Returns `some (insn, byteLen)` with `1 ≤ byteLen ∧ pos + byteLen ≤ bs.size`, or `none` (`#UD`). -/
def decodeProdInsn (bs : ByteArray) (pos : Nat) : Option (ProdInsn × Nat) :=
  match decodeProdInsnRaw bs pos with
  | some (insn, len) =>
    if 1 ≤ len ∧ pos + len ≤ bs.size then some (insn, len) else none
  | none => none

/-! ### 2. Exact Operational Semantics of `ProdInsn` Extending `X64.execInsn` -/

private def sext32 (x : Int32) : UInt64 :=
  Int64.toUInt64 (Int64.ofInt x.toInt)

/-- Execute a single decoded `ProdInsn` of byte length `ilen` on `MachineState`. -/
def execProdInsn (st : MachineState) (ilen : UInt64) (i : ProdInsn) : ExecResult :=
  let nextRip := st.rip + ilen
  let adv (s : MachineState) : ExecResult := .ok { s with rip := nextRip }
  match i with
  | .movRR64 d s        => X64.execInsn st ilen (.movRR64 d s)
  | .movRR32 d s        => X64.execInsn st ilen (.movRR32 d s)
  | .movImm64 d v       => X64.execInsn st ilen (.movImm64 d v)
  | .movImm32 d v       => X64.execInsn st ilen (.movImm32 d v)
  | .movsx64_32 d s     => X64.execInsn st ilen (.movsx64_32 d s)
  | .addRR64 d s        => X64.execInsn st ilen (.addRR64 d s)
  | .addRR32 d s        => X64.execInsn st ilen (.addRR32 d s)
  | .addImm64 d v       => X64.execInsn st ilen (.addImm64 d v)
  | .addImm32 d v       => X64.execInsn st ilen (.addImm32 d v)
  | .subRR64 d s        => X64.execInsn st ilen (.subRR64 d s)
  | .subRR32 d s        => X64.execInsn st ilen (.subRR32 d s)
  | .subImm64 d v       => X64.execInsn st ilen (.subImm64 d v)
  | .subImm32 d v       => X64.execInsn st ilen (.subImm32 d v)
  | .andRR64 d s        => X64.execInsn st ilen (.andRR64 d s)
  | .andRR32 d s        => X64.execInsn st ilen (.andRR32 d s)
  | .andImm64 d v       => X64.execInsn st ilen (.andImm64 d v)
  | .andImm32 d v       => X64.execInsn st ilen (.andImm32 d v)
  | .orRR64 d s         => X64.execInsn st ilen (.orRR64 d s)
  | .orRR32 d s         => X64.execInsn st ilen (.orRR32 d s)
  | .orImm64 d v        => X64.execInsn st ilen (.orImm64 d v)
  | .orImm32 d v        => X64.execInsn st ilen (.orImm32 d v)
  | .xorRR64 d s        => X64.execInsn st ilen (.xorRR64 d s)
  | .xorRR32 d s        => X64.execInsn st ilen (.xorRR32 d s)
  | .xorImm64 d v       => X64.execInsn st ilen (.xorImm64 d v)
  | .xorImm32 d v       => X64.execInsn st ilen (.xorImm32 d v)
  | .neg64 d            => X64.execInsn st ilen (.neg64 d)
  | .neg32 d            => X64.execInsn st ilen (.neg32 d)
  | .imulRR64 d s       => X64.execInsn st ilen (.imulRR64 d s)
  | .imulRR32 d s       => X64.execInsn st ilen (.imulRR32 d s)
  | .bsr64 d s          =>
    let v := st.regs s
    if v == 0 then
      adv { st with flags := { st.flags with zf := true } }
    else
      let idx : UInt64 := Id.run do
        let mut r : UInt64 := 0
        for i in [:64] do
          if ((v >>> UInt64.ofNat i) &&& 1) != 0 then
            r := UInt64.ofNat i
        return r
      adv { st.setReg d idx with flags := { st.flags with zf := false } }
  | .cmove64 d s        =>
    if st.flags.zf then adv (st.setReg d (st.regs s)) else adv st
  | .imulImm64 d s v    => adv (st.setReg d (st.regs s * sext32 v))
  | .imulImm32 d s v    => adv (st.setReg d ((st.regs s).toUInt32 * v.toUInt32).toUInt64)
  | .mul64 s            => X64.execInsn st ilen (.mul64 s)
  | .imul64 s           => X64.execInsn st ilen (.imul64 s)
  | .div64 s            => X64.execInsn st ilen (.div64 s)
  | .idiv64 s           => X64.execInsn st ilen (.idiv64 s)
  | .div32 s            => X64.execInsn st ilen (.div32 s)
  | .idiv32 s           => X64.execInsn st ilen (.idiv32 s)
  | .cqo                => X64.execInsn st ilen .cqo
  | .cdq                => X64.execInsn st ilen .cdq
  | .shlImm64 d v       => X64.execInsn st ilen (.shlImm64 d v)
  | .shrImm64 d v       => X64.execInsn st ilen (.shrImm64 d v)
  | .sarImm64 d v       => X64.execInsn st ilen (.sarImm64 d v)
  | .shlCl64 d          => X64.execInsn st ilen (.shlCl64 d)
  | .shrCl64 d          => X64.execInsn st ilen (.shrCl64 d)
  | .sarCl64 d          => X64.execInsn st ilen (.sarCl64 d)
  | .shlImm32 d v       => X64.execInsn st ilen (.shlImm32 d v)
  | .shrImm32 d v       => X64.execInsn st ilen (.shrImm32 d v)
  | .sarImm32 d v       => X64.execInsn st ilen (.sarImm32 d v)
  | .shlCl32 d          => X64.execInsn st ilen (.shlCl32 d)
  | .shrCl32 d          => X64.execInsn st ilen (.shrCl32 d)
  | .sarCl32 d          => X64.execInsn st ilen (.sarCl32 d)
  | .rol64Imm d v =>
    let k := (v &&& 63).toUInt64
    let a := st.regs d
    let r := if k == 0 then a else (a <<< k) ||| (a >>> (64 - k))
    adv (st.setReg d r)
  | .ror64Imm d v =>
    let k := (v &&& 63).toUInt64
    let a := st.regs d
    let r := if k == 0 then a else (a >>> k) ||| (a <<< (64 - k))
    adv (st.setReg d r)
  | .rol32Imm d v =>
    let k := (v &&& 31).toUInt32
    let a := (st.regs d).toUInt32
    let r := if k == 0 then a else (a <<< k) ||| (a >>> (32 - k))
    adv (st.setReg d r.toUInt64)
  | .ror32Imm d v =>
    let k := (v &&& 31).toUInt32
    let a := (st.regs d).toUInt32
    let r := if k == 0 then a else (a >>> k) ||| (a <<< (32 - k))
    adv (st.setReg d r.toUInt64)
  | .rol16Imm d v       => X64.execInsn st ilen (.rol16Imm d v)
  | .bswap32 d          => X64.execInsn st ilen (.bswap32 d)
  | .bswap64 d          => X64.execInsn st ilen (.bswap64 d)
  | .cmpRR64 a b        => X64.execInsn st ilen (.cmpRR64 a b)
  | .cmpRR32 a b        => X64.execInsn st ilen (.cmpRR32 a b)
  | .cmpImm64 a v       => X64.execInsn st ilen (.cmpImm64 a v)
  | .cmpImm32 a v       => X64.execInsn st ilen (.cmpImm32 a v)
  | .testRR64 a b       => X64.execInsn st ilen (.testRR64 a b)
  | .testRR32 a b       => X64.execInsn st ilen (.testRR32 a b)
  | .testImm64 a v      => X64.execInsn st ilen (.testImm64 a v)
  | .testImm32 a v      => X64.execInsn st ilen (.testImm32 a v)
  | .load64 d b disp    => X64.execInsn st ilen (.load64 d b disp)
  | .load32 d b disp    => X64.execInsn st ilen (.load32 d b disp)
  | .load32s d b disp   =>
    match st.mem.readN (st.regs b + sext32 disp) 4 with
    | some v => adv (st.setReg d (sext32 (Int32.ofInt (v.toUInt32.toInt32.toInt))))
    | none => .trap .gp
  | .load16z d b disp   => X64.execInsn st ilen (.load16z d b disp)
  | .load8z d b disp    => X64.execInsn st ilen (.load8z d b disp)
  | .store64 b s disp   => X64.execInsn st ilen (.store64 b s disp)
  | .store32 b s disp   => X64.execInsn st ilen (.store32 b s disp)
  | .store16 b s disp   => X64.execInsn st ilen (.store16 b s disp)
  | .store8 b s disp    => X64.execInsn st ilen (.store8 b s disp)
  | .loadSib64 d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 8 with
    | some v => adv (st.setReg d v) | none => .trap .gp
  | .loadSib32 d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 4 with
    | some v => adv (st.setReg d v) | none => .trap .gp
  | .loadSib16z d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 2 with
    | some v => adv (st.setReg d v) | none => .trap .gp
  | .loadSib8z d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 1 with
    | some v => adv (st.setReg d v) | none => .trap .gp
  | .storeSib64 b idx disp s =>
    match st.mem.writeN (st.regs b + st.regs idx + sext32 disp) (st.regs s) 8 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .storeSib32 b idx disp s =>
    match st.mem.writeN (st.regs b + st.regs idx + sext32 disp) (st.regs s) 4 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .storeSib16 b idx disp s =>
    match st.mem.writeN (st.regs b + st.regs idx + sext32 disp) (st.regs s) 2 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .storeSib8 b idx disp s =>
    match st.mem.writeN (st.regs b + st.regs idx + sext32 disp) (st.regs s) 1 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .leaDisp64 d b disp =>
    adv (st.setReg d (st.regs b + sext32 disp))
  | .leaSib64 d b idx sc disp =>
    adv (st.setReg d (st.regs b + (st.regs idx <<< (sc &&& 3).toUInt64) + sext32 disp))
  | .addMemImm64 b disp imm =>
    let addr := st.regs b + sext32 disp
    match st.mem.readN addr 8 with
    | none => .trap .gp
    | some old =>
      let rhs := sext32 imm
      let nv := old + rhs
      match st.mem.writeN addr nv 8 with
      | none => .trap .gp
      | some m' => adv { st with mem := m', flags := addFlags64 old rhs }
  | .subMemImm64 b disp imm => X64.execInsn st ilen (.subMemImm64 b disp imm)
  | .subMemImm32 b disp imm =>
    let addr := st.regs b + sext32 disp
    match st.mem.readN addr 4 with
    | none => .trap .gp
    | some old =>
      let rhs := imm.toUInt32
      let nv := old.toUInt32 - rhs
      match st.mem.writeN addr nv.toUInt64 4 with
      | none => .trap .gp
      | some m' => adv { st with mem := m', flags := subFlags32 old.toUInt32 rhs }
  | .addMemRR64 b disp s =>
    let addr := st.regs b + sext32 disp
    match st.mem.readN addr 8 with
    | none => .trap .gp
    | some old =>
      let rhs := st.regs s
      match st.mem.writeN addr (old + rhs) 8 with
      | none => .trap .gp
      | some m' => adv { st with mem := m', flags := addFlags64 old rhs }
  | .subMemRR64 b disp s =>
    let addr := st.regs b + sext32 disp
    match st.mem.readN addr 8 with
    | none => .trap .gp
    | some old =>
      let rhs := st.regs s
      match st.mem.writeN addr (old - rhs) 8 with
      | none => .trap .gp
      | some m' => adv { st with mem := m', flags := subFlags64 old rhs }
  | .cmpMemRR64 b disp s =>
    match st.mem.readN (st.regs b + sext32 disp) 8 with
    | none => .trap .gp
    | some old => adv { st with flags := subFlags64 old (st.regs s) }
  | .cmpMemImm64 b disp imm =>
    match st.mem.readN (st.regs b + sext32 disp) 8 with
    | none => .trap .gp
    | some old => adv { st with flags := subFlags64 old (sext32 imm) }
  | .cmpMemSibRR64 b idx disp s =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 8 with
    | none => .trap .gp
    | some old => adv { st with flags := subFlags64 old (st.regs s) }
  | .addRegMem64 d b disp =>
    match st.mem.readN (st.regs b + sext32 disp) 8 with
    | none => .trap .gp
    | some rhs =>
      let a := st.regs d
      adv { st.setReg d (a + rhs) with flags := addFlags64 a rhs }
  | .addRegMemSib64 d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 8 with
    | none => .trap .gp
    | some rhs =>
      let a := st.regs d
      adv { st.setReg d (a + rhs) with flags := addFlags64 a rhs }
  | .subRegMem64 d b disp =>
    match st.mem.readN (st.regs b + sext32 disp) 8 with
    | none => .trap .gp
    | some rhs =>
      let a := st.regs d
      adv { st.setReg d (a - rhs) with flags := subFlags64 a rhs }
  | .subRegMemSib64 d b idx disp =>
    match st.mem.readN (st.regs b + st.regs idx + sext32 disp) 8 with
    | none => .trap .gp
    | some rhs =>
      let a := st.regs d
      adv { st.setReg d (a - rhs) with flags := subFlags64 a rhs }
  | .storeMemImm64 b disp imm =>
    match st.mem.writeN (st.regs b + sext32 disp) (sext32 imm) 8 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .storeMemImm32 b disp imm => X64.execInsn st ilen (.storeMemImm32 b disp imm)
  | .storeMemImm16 b disp imm =>
    match st.mem.writeN (st.regs b + sext32 disp) imm.toUInt64 2 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .storeMemImm8 b disp imm =>
    match st.mem.writeN (st.regs b + sext32 disp) imm.toUInt64 1 with
    | some m' => adv { st with mem := m' } | none => .trap .gp
  | .jmpRel32 rel       => X64.execInsn st ilen (.jmpRel32 rel)
  | .jccRel32 cc rel    => X64.execInsn st ilen (.jccRel32 cc rel)
  | .callRel32 rel      => X64.execInsn st ilen (.callRel32 rel)
  | .leaRip d rel       => X64.execInsn st ilen (.leaRip d rel)
  | .syscall            => X64.execInsn st ilen .syscall
  | .jmpReg r           => X64.execInsn st ilen (.jmpReg r)
  | .callReg r          => X64.execInsn st ilen (.callReg r)
  | .callMem64 b disp   =>
    match st.mem.readN (st.regs b + sext32 disp) 8 with
    | none => .trap .gp
    | some target =>
      let sp := st.regs .rsp - 8
      match st.mem.writeN sp nextRip 8 with
      | none => .trap .ss
      | some m' => .ok { st.setReg .rsp sp with mem := m', rip := target }
  | .ret                => X64.execInsn st ilen .ret
  | .pushReg r          => X64.execInsn st ilen (.pushReg r)
  | .popReg r           => X64.execInsn st ilen (.popReg r)

/-- Exact operational-semantics agreement between `execProdInsn` and `X64.execInsn` on every base
    `X64.Insn`. -/
theorem execProdInsn_ofBaseInsn (st : MachineState) (ilen : UInt64) (i : X64.Insn) :
    execProdInsn st ilen (ofBaseInsn i) = X64.execInsn st ilen i := by
  cases i <;> rfl

/-- Fetch-decode-execute one instruction directly from raw x86-64 bytes `bs` loaded at `codeBase`. -/
def stepProdCode (codeBase : UInt64) (bs : ByteArray) (st : MachineState) : ExecResult :=
  let off := (st.rip - codeBase).toNat
  match decodeProdInsn bs off with
  | none => .trap .ud
  | some (insn, ilen) => execProdInsn st (UInt64.ofNat ilen) insn

/-- Execute `n` consecutive fetch-decode-execute steps on raw x86-64 bytes `bs`. -/
def execProdCode (codeBase : UInt64) (bs : ByteArray) : Nat → MachineState → ExecResult
  | 0, st => .ok st
  | n + 1, st =>
    match stepProdCode codeBase bs st with
    | .trap t => .trap t
    | .ok st' => execProdCode codeBase bs n st'

theorem execProdCode_add (codeBase : UInt64) (bs : ByteArray) (m n : Nat) (st : MachineState) :
    execProdCode codeBase bs (m + n) st =
      match execProdCode codeBase bs m st with
      | .trap t => .trap t
      | .ok st' => execProdCode codeBase bs n st' := by
  induction m generalizing st with
  | zero => simp [execProdCode]
  | succ m ih =>
    rw [Nat.succ_add]
    simp only [execProdCode]
    cases h : stepProdCode codeBase bs st with
    | trap t => rfl
    | ok st' => exact ih st'

/-! ### 3. Kernel-Verified Decoder Soundness & Bounds Theorems -/

private theorem getB_lt {bs : ByteArray} {pos : Nat} {b : UInt8}
    (h : getB bs pos = some b) : pos < bs.size := by
  unfold getB at h
  split at h
  · assumption
  · contradiction

private theorem getI8AsI32_lt {bs : ByteArray} {pos : Nat} {v : Int32}
    (h : getI8AsI32 bs pos = some v) : pos < bs.size := by
  unfold getI8AsI32 at h
  cases hb : getB bs pos with
  | none => simp [hb] at h
  | some b => exact getB_lt hb

private theorem getU16LE_lt {bs : ByteArray} {pos : Nat} {v : UInt16}
    (h : getU16LE bs pos = some v) : pos + 2 ≤ bs.size := by
  unfold getU16LE at h
  cases h0 : getB bs pos <;> simp [h0] at h
  cases h1 : getB bs (pos + 1) <;> simp [h1] at h
  have := getB_lt h1; omega

private theorem getU32LE_lt {bs : ByteArray} {pos : Nat} {v : UInt32}
    (h : getU32LE bs pos = some v) : pos + 4 ≤ bs.size := by
  unfold getU32LE at h
  cases h0 : getB bs pos <;> simp [h0] at h
  cases h1 : getB bs (pos + 1) <;> simp [h1] at h
  cases h2 : getB bs (pos + 2) <;> simp [h2] at h
  cases h3 : getB bs (pos + 3) <;> simp [h3] at h
  have := getB_lt h3; omega

private theorem getI32LE_lt {bs : ByteArray} {pos : Nat} {v : Int32}
    (h : getI32LE bs pos = some v) : pos + 4 ≤ bs.size := by
  unfold getI32LE at h
  cases hu : getU32LE bs pos <;> simp [hu] at h
  exact getU32LE_lt hu

private theorem getU64LE_lt {bs : ByteArray} {pos : Nat} {v : UInt64}
    (h : getU64LE bs pos = some v) : pos + 8 ≤ bs.size := by
  unfold getU64LE at h
  cases hlo : getU32LE bs pos <;> simp [hlo] at h
  cases hhi : getU32LE bs (pos + 4) <;> simp [hhi] at h
  have := getU32LE_lt hhi; omega

private theorem decMemOperand_bounds {rxX rxB : UInt8} {bs : ByteArray} {pos : Nat}
    {rf : UInt8} {mem : DecMem} {n : Nat}
    (h : decMemOperand rxX rxB bs pos = some (rf, mem, n)) :
    1 ≤ n ∧ pos + n ≤ bs.size := by
  unfold decMemOperand at h
  cases hm : getB bs pos with
  | none => simp [hm] at h
  | some m =>
    have hpos := getB_lt hm
    simp only [hm, bind, Option.bind] at h
    split at h
    · contradiction
    · split at h
      · cases hsib : getB bs (pos + 1) with
        | none => simp [hsib] at h
        | some sib =>
          have hpos1 := getB_lt hsib
          simp only [hsib] at h
          split at h
          · split at h
            · contradiction
            · cases hbase : decReg rxB 4 with
              | none => simp [hbase] at h
              | some base =>
                simp only [hbase] at h
                split at h
                · cases h; omega
                · cases hd : getI8AsI32 bs (pos + 2) with
                  | none => simp [hd] at h
                  | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI8AsI32_lt hd; omega
                · cases hd : getI32LE bs (pos + 2) with
                  | none => simp [hd] at h
                  | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI32LE_lt hd; omega
                · contradiction
          · split at h
            · contradiction
            · cases hbase : decReg rxB (sib &&& 7) with
              | none => simp [hbase] at h
              | some base =>
                simp only [hbase] at h
                cases hidx : decReg rxX ((sib >>> 3) &&& 7) with
                | none => simp [hidx] at h
                | some idx =>
                  simp only [hidx] at h
                  split at h
                  · cases h; omega
                  · cases hd : getI8AsI32 bs (pos + 2) with
                    | none => simp [hd] at h
                    | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI8AsI32_lt hd; omega
                  · cases hd : getI32LE bs (pos + 2) with
                    | none => simp [hd] at h
                    | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI32LE_lt hd; omega
                  · contradiction
      · split at h
        · contradiction
        · cases hbase : decReg rxB (m &&& 7) with
          | none => simp [hbase] at h
          | some base =>
            simp only [hbase] at h
            split at h
            · split at h
              · contradiction
              · cases h; omega
            · cases hd : getI8AsI32 bs (pos + 1) with
              | none => simp [hd] at h
              | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI8AsI32_lt hd; omega
            · cases hd : getI32LE bs (pos + 1) with
              | none => simp [hd] at h
              | some d => simp [hd] at h; rcases h with ⟨_, _, rfl⟩; have := getI32LE_lt hd; omega
            · contradiction

private theorem decMemDisp_bounds {rxB : UInt8} {bs : ByteArray} {pos : Nat}
    {rf : UInt8} {base : Reg} {disp : Int32} {n : Nat}
    (h : decMemDisp rxB bs pos = some (rf, base, disp, n)) :
    1 ≤ n ∧ pos + n ≤ bs.size := by
  unfold decMemDisp at h
  cases hm : decMemOperand 0 rxB bs pos with
  | none => simp [hm] at h
  | some val =>
    rcases val with ⟨rf', mem, n'⟩
    simp only [hm, bind, Option.bind] at h
    cases mem with
    | baseDisp b d =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨_, _, _, rfl⟩
      exact decMemOperand_bounds hm
    | sib _ _ _ _ => contradiction

/-- Every instruction decoded by `decodeProdInsn` consumes strictly positive bytes (`1 ≤ len`)
    within the bounds of `bs` (`pos + len ≤ bs.size`). Guarantees termination of linear decoding. -/
theorem decodeProdInsn_consumes_pos {bs : ByteArray} {pos : Nat} {insn : ProdInsn} {len : Nat}
    (h : decodeProdInsn bs pos = some (insn, len)) :
    1 ≤ len ∧ pos + len ≤ bs.size := by
  unfold decodeProdInsn at h
  cases hr : decodeProdInsnRaw bs pos with
  | none => rw [hr] at h; cases h
  | some p =>
    rcases p with ⟨i, n⟩
    rw [hr] at h
    dsimp only at h
    by_cases hB : 1 ≤ n ∧ pos + n ≤ bs.size
    · simp only [hB] at h
      cases h
      exact hB
    · simp only [hB] at h
      cases h

/-- Linearly decode an entire byte range `[startPos, endPos)` into `(offset, ProdInsn, byteLen)`
    triples, failing (`none`) if any `#UD` or overrun past `endPos` occurs. -/
def decodeRange (bs : ByteArray) (startPos endPos : Nat) : Option (Array (Nat × ProdInsn × Nat)) :=
  go startPos #[] (endPos - startPos)
where
  go (pos : Nat) (acc : Array (Nat × ProdInsn × Nat)) : Nat → Option (Array (Nat × ProdInsn × Nat))
    | 0 => if pos == endPos then some acc else none
    | fuel + 1 =>
      if pos == endPos then some acc
      else if pos > endPos then none
      else
        match decodeProdInsn bs pos with
        | none => none
        | some (insn, ilen) =>
          if ilen == 0 || pos + ilen > endPos then none
          else go (pos + ilen) (acc.push (pos, insn, ilen)) fuel

/-! ### 4. Exact CU-Check Block Header Decoding & Soundness Theorems (`mode 0 / 1 / 2`) -/

/-- Decoded CU-check header modes emitted by `sbpf_jit.rs::begin_streaming_block_ex`:
    - `mode0`: 14B inline OOC (`sub qword [r15], imm32; jns +5; call LBL_EXACT_OOC_RIP`)
    - `mode1`: 10B cold imm8 OOC (`sub qword [r15], imm8; js cold_ooc`)
    - `mode2`: 13B cold imm32 OOC (`sub qword [r15], imm32; js cold_ooc`) -/
inductive CuHeaderMode where
  | mode0 (k : Int32) (oocRel : Int32)
  | mode1 (k : Int32) (coldRel : Int32)
  | mode2 (k : Int32) (coldRel : Int32)
  deriving Repr, BEq, DecidableEq, Inhabited

def CuHeaderMode.cuCost : CuHeaderMode → Int32
  | .mode0 k _ => k
  | .mode1 k _ => k
  | .mode2 k _ => k

def CuHeaderMode.headerLen : CuHeaderMode → Nat
  | .mode0 _ _ => 14
  | .mode1 _ _ => 10
  | .mode2 _ _ => 13

/-- Decode and validate a `sbpf_jit.rs` CU-check block header at `bo` inside `bs`. -/
def decodeCuHeader (bs : ByteArray) (bo : Nat) : Option CuHeaderMode := do
  let (i0, len0) ← decodeProdInsn bs bo
  match i0 with
  | .subMemImm64 .r15 0 k =>
    let (i1, len1) ← decodeProdInsn bs (bo + len0)
    match len0, i1, len1 with
    | 4, .jccRel32 .s rel, 6 =>
      if rel == 0 then none else some (.mode1 k rel)
    | 7, .jccRel32 .s rel, 6 =>
      if rel == 0 then none else some (.mode2 k rel)
    | 7, .jccRel32 .ns 5, 2 =>
      let (i2, len2) ← decodeProdInsn bs (bo + 9)
      match i2, len2 with
      | .callRel32 oocRel, 5 => some (.mode0 k oocRel)
      | _, _ => none
    | _, _, _ => none
  | _ => none

private theorem decodeProdInsn_subMemImm8_r15 (bs : ByteArray) (bo : Nat) (k : UInt8)
    (hLen : bo + 4 ≤ bs.size)
    (h0 : getB bs bo = some 0x49)
    (h1 : getB bs (bo + 1) = some 0x83)
    (h2 : getB bs (bo + 2) = some 0x2F)
    (h3 : getB bs (bo + 3) = some k) :
    decodeProdInsn bs bo = some (.subMemImm64 .r15 0 (Int32.ofInt (Int8.ofUInt8 k).toInt), 4) := by
  have hMod : decMemDisp 1 bs (bo + 2) = some (5, .r15, 0, 1) := by
    simp [decMemDisp, decMemOperand, h2, decReg, Reg.ofCode]
  have hImm : getI8AsI32 bs (bo + 2 + 1) = some (Int32.ofInt (Int8.ofUInt8 k).toInt) := by
    have : bo + 2 + 1 = bo + 3 := by omega
    rw [this]; simp [getI8AsI32, h3]
  unfold decodeProdInsn decodeProdInsnRaw
  simp [h0, h1, h2, hMod, hImm, hLen]

private theorem decodeProdInsn_subMemImm32_r15 (bs : ByteArray) (bo : Nat) (k0 k1 k2 k3 : UInt8)
    (hLen : bo + 7 ≤ bs.size)
    (h0 : getB bs bo = some 0x49)
    (h1 : getB bs (bo + 1) = some 0x81)
    (h2 : getB bs (bo + 2) = some 0x2F)
    (h3 : getB bs (bo + 3) = some k0)
    (h4 : getB bs (bo + 4) = some k1)
    (h5 : getB bs (bo + 5) = some k2)
    (h6 : getB bs (bo + 6) = some k3) :
    let k := Int32.ofUInt32 (k0.toUInt32 ||| (k1.toUInt32 <<< 8) ||| (k2.toUInt32 <<< 16) ||| (k3.toUInt32 <<< 24))
    decodeProdInsn bs bo = some (.subMemImm64 .r15 0 k, 7) := by
  have hMod : decMemDisp 1 bs (bo + 2) = some (5, .r15, 0, 1) := by
    simp [decMemDisp, decMemOperand, h2, decReg, Reg.ofCode]
  have hImm : getI32LE bs (bo + 2 + 1) =
      some (Int32.ofUInt32 (k0.toUInt32 ||| (k1.toUInt32 <<< 8) ||| (k2.toUInt32 <<< 16) ||| (k3.toUInt32 <<< 24))) := by
    have h3' : bo + 2 + 1 = bo + 3 := by omega
    have h4' : bo + 2 + 1 + 1 = bo + 4 := by omega
    have h5' : bo + 2 + 1 + 2 = bo + 5 := by omega
    have h6' : bo + 2 + 1 + 3 = bo + 6 := by omega
    simp [getI32LE, getU32LE, h3', h4', h5', h6', h3, h4, h5, h6]
  unfold decodeProdInsn decodeProdInsnRaw
  simp [h0, h1, h2, hMod, hImm, hLen]

private theorem decodeProdInsn_jsRel32 (bs : ByteArray) (pos : Nat) (r0 r1 r2 r3 : UInt8)
    (hLen : pos + 6 ≤ bs.size)
    (h0 : getB bs pos = some 0x0F)
    (h1 : getB bs (pos + 1) = some 0x88)
    (h2 : getB bs (pos + 2) = some r0)
    (h3 : getB bs (pos + 3) = some r1)
    (h4 : getB bs (pos + 4) = some r2)
    (h5 : getB bs (pos + 5) = some r3) :
    let rel := Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))
    decodeProdInsn bs pos = some (.jccRel32 .s rel, 6) := by
  have hRel : getI32LE bs (pos + 2) =
      some (Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))) := by
    have h3' : pos + 2 + 1 = pos + 3 := by omega
    have h4' : pos + 2 + 2 = pos + 4 := by omega
    have h5' : pos + 2 + 3 = pos + 5 := by omega
    simp [getI32LE, getU32LE, h3', h4', h5', h2, h3, h4, h5]
  unfold decodeProdInsn decodeProdInsnRaw
  simp [h0, h1, Cond.ofOpcode, hRel, hLen]

private theorem decodeProdInsn_jnsRel8_5 (bs : ByteArray) (pos : Nat)
    (hLen : pos + 2 ≤ bs.size)
    (h0 : getB bs pos = some 0x79)
    (h1 : getB bs (pos + 1) = some 0x05) :
    decodeProdInsn bs pos = some (.jccRel32 .ns 5, 2) := by
  have hRel : getI8AsI32 bs (pos + 1) = some 5 := by
    simp [getI8AsI32, h1]; rfl
  unfold decodeProdInsn decodeProdInsnRaw
  simp [h0, Cond.ofOpcode, hRel, hLen]

private theorem decodeProdInsn_callRel32 (bs : ByteArray) (pos : Nat) (r0 r1 r2 r3 : UInt8)
    (hLen : pos + 5 ≤ bs.size)
    (h0 : getB bs pos = some 0xE8)
    (h1 : getB bs (pos + 1) = some r0)
    (h2 : getB bs (pos + 2) = some r1)
    (h3 : getB bs (pos + 3) = some r2)
    (h4 : getB bs (pos + 4) = some r3) :
    let rel := Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))
    decodeProdInsn bs pos = some (.callRel32 rel, 5) := by
  have hRel : getI32LE bs (pos + 1) =
      some (Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))) := by
    have h2' : pos + 1 + 1 = pos + 2 := by omega
    have h3' : pos + 1 + 2 = pos + 3 := by omega
    have h4' : pos + 1 + 3 = pos + 4 := by omega
    simp [getI32LE, getU32LE, h2', h3', h4', h1, h2, h3, h4]
  unfold decodeProdInsn decodeProdInsnRaw
  simp [h0, hRel, hLen]

/-- Exact byte-level soundness for `mode 1` (10B cold `imm8` OOC header `49 83 2F k 0F 88 rel32`):
    decoding the exact bytes emitted by `begin_streaming_block_ex(..., true, true)` recovers
    `CuHeaderMode.mode1` with exact `k` and non-zero `coldRel`! -/
theorem decodeCuHeader_mode1_sound (k : UInt8) (r0 r1 r2 r3 : UInt8)
    (hr : (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24)) ≠ 0) :
    let bs := ByteArray.mk #[0x49, 0x83, 0x2F, k, 0x0F, 0x88, r0, r1, r2, r3]
    let rel := Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))
    decodeCuHeader bs 0 = some (.mode1 (Int32.ofInt (Int8.ofUInt8 k).toInt) rel) := by
  intro bs rel
  have hrel_ne : (rel == 0) = false := by
    simp only [beq_eq_false_iff_ne, ne_eq]
    intro h0
    apply hr
    have h1 : rel.toUInt32 = 0 := by rw [h0]; rfl
    simpa [rel] using h1
  have hSz : bs.size = 10 := rfl
  have hSub := decodeProdInsn_subMemImm8_r15 bs 0 k (by omega) rfl rfl rfl rfl
  have hJs := decodeProdInsn_jsRel32 bs 4 r0 r1 r2 r3 (by omega) rfl rfl rfl rfl rfl rfl
  unfold decodeCuHeader
  change (decodeProdInsn bs 0).bind _ = _
  rw [hSub]
  dsimp only [Option.bind, Nat.zero_add]
  change (decodeProdInsn bs 4).bind _ = _
  rw [hJs]
  dsimp only [Option.bind]
  change (if rel == 0 then none else some (CuHeaderMode.mode1 (Int32.ofInt (Int8.ofUInt8 k).toInt) rel)) = _
  rw [hrel_ne]
  rfl

/-- Exact byte-level soundness for `mode 2` (13B cold `imm32` OOC header `49 81 2F k32 0F 88 rel32`). -/
theorem decodeCuHeader_mode2_sound (k0 k1 k2 k3 r0 r1 r2 r3 : UInt8)
    (hr : (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24)) ≠ 0) :
    let bs := ByteArray.mk #[0x49, 0x81, 0x2F, k0, k1, k2, k3, 0x0F, 0x88, r0, r1, r2, r3]
    let k := Int32.ofUInt32 (k0.toUInt32 ||| (k1.toUInt32 <<< 8) ||| (k2.toUInt32 <<< 16) ||| (k3.toUInt32 <<< 24))
    let rel := Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))
    decodeCuHeader bs 0 = some (.mode2 k rel) := by
  intro bs k rel
  have hrel_ne : (rel == 0) = false := by
    simp only [beq_eq_false_iff_ne, ne_eq]
    intro h0
    apply hr
    have h1 : rel.toUInt32 = 0 := by rw [h0]; rfl
    simpa [rel] using h1
  have hSz : bs.size = 13 := rfl
  have hSub := decodeProdInsn_subMemImm32_r15 bs 0 k0 k1 k2 k3 (by omega) rfl rfl rfl rfl rfl rfl rfl
  have hJs := decodeProdInsn_jsRel32 bs 7 r0 r1 r2 r3 (by omega) rfl rfl rfl rfl rfl rfl
  unfold decodeCuHeader
  change (decodeProdInsn bs 0).bind _ = _
  rw [hSub]
  dsimp only [Option.bind, Nat.zero_add]
  change (decodeProdInsn bs 7).bind _ = _
  rw [hJs]
  dsimp only [Option.bind]
  change (if rel == 0 then none else some (CuHeaderMode.mode2 k rel)) = _
  rw [hrel_ne]
  rfl

/-- Exact byte-level soundness for `mode 0` (14B inline OOC header `49 81 2F k32 79 05 E8 rel32`). -/
theorem decodeCuHeader_mode0_sound (k0 k1 k2 k3 r0 r1 r2 r3 : UInt8) :
    let bs := ByteArray.mk #[0x49, 0x81, 0x2F, k0, k1, k2, k3, 0x79, 0x05, 0xE8, r0, r1, r2, r3]
    let k := Int32.ofUInt32 (k0.toUInt32 ||| (k1.toUInt32 <<< 8) ||| (k2.toUInt32 <<< 16) ||| (k3.toUInt32 <<< 24))
    let rel := Int32.ofUInt32 (r0.toUInt32 ||| (r1.toUInt32 <<< 8) ||| (r2.toUInt32 <<< 16) ||| (r3.toUInt32 <<< 24))
    decodeCuHeader bs 0 = some (.mode0 k rel) := by
  intro bs k rel
  have hSz : bs.size = 14 := rfl
  have hSub := decodeProdInsn_subMemImm32_r15 bs 0 k0 k1 k2 k3 (by omega) rfl rfl rfl rfl rfl rfl rfl
  have hJns := decodeProdInsn_jnsRel8_5 bs 7 (by omega) rfl rfl
  have hCall := decodeProdInsn_callRel32 bs 9 r0 r1 r2 r3 (by omega) rfl rfl rfl rfl rfl
  unfold decodeCuHeader
  change (decodeProdInsn bs 0).bind _ = _
  rw [hSub]
  dsimp only [Option.bind, Nat.zero_add]
  change (decodeProdInsn bs 7).bind _ = _
  rw [hJns]
  dsimp only [Option.bind]
  change (decodeProdInsn bs 9).bind _ = _
  rw [hCall]
  rfl

/-- Concrete byte-level round-trip witness for canonical `X64.encodeInsn` instructions covering
    ALU, mov, shift, cmp/test, stack load/store, jump/call/ret/push/pop. -/
theorem decodeProdInsn_base_witnesses :
    let check (i : X64.Insn) : Bool :=
      let enc := ByteArray.mk (X64.encodeInsn i).toArray
      decodeProdInsn enc 0 == some (ofBaseInsn i, enc.size)
    check (.movRR64 .r8 .rdi) = true ∧
    check (.addRR64 .r8 .rsi) = true ∧
    check (.subImm64 .r9 42) = true ∧
    check (.xorRR32 .r10 .r10) = true ∧
    check (.load64 .r8 .rbp (-16)) = true ∧
    check (.store64 .rbp .rdi (-24)) = true ∧
    check (.subMemImm64 .r15 0 7) = true ∧
    check (.jccRel32 .ne 16) = true ∧
    check (.jmpRel32 (-32)) = true ∧
    check (.callRel32 64) = true ∧
    check .ret = true := by
  decide

end LeanSvmJit.X64Decoder
