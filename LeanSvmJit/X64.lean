/-
  LeanSvmJit.X64
  Formal x86-64 instruction subset, canonical byte encoder (`encodeInsn`),
  exact byte decoder (`decodeInsn`), and executable hardware operational semantics
  with explicit hardware exception modeling (`#UD`, `#DE`, `#GP`, `#PF`, `#SS`).

  Zero external dependencies. Mirrors `crates/lean-svm-jit/src/x64.rs` bit-for-bit.
-/

namespace LeanSvmJit.X64

/-- All 16 x86-64 64-bit general-purpose registers (hardware encoding `0..15`). -/
inductive Reg where
  | rax | rcx | rdx | rbx | rsp | rbp | rsi | rdi
  | r8  | r9  | r10 | r11 | r12 | r13 | r14 | r15
  deriving Repr, BEq, DecidableEq, Inhabited

def Reg.code : Reg → UInt8
  | .rax => 0  | .rcx => 1  | .rdx => 2  | .rbx => 3
  | .rsp => 4  | .rbp => 5  | .rsi => 6  | .rdi => 7
  | .r8  => 8  | .r9  => 9  | .r10 => 10 | .r11 => 11
  | .r12 => 12 | .r13 => 13 | .r14 => 14 | .r15 => 15

def Reg.ofCode (c : UInt8) : Option Reg :=
  match c with
  | 0  => some .rax | 1  => some .rcx | 2  => some .rdx | 3  => some .rbx
  | 4  => some .rsp | 5  => some .rbp | 6  => some .rsi | 7  => some .rdi
  | 8  => some .r8  | 9  => some .r9  | 10 => some .r10 | 11 => some .r11
  | 12 => some .r12 | 13 => some .r13 | 14 => some .r14 | 15 => some .r15
  | _  => none

def Reg.lo3 (r : Reg) : UInt8 := r.code &&& 7
def Reg.hi1 (r : Reg) : UInt8 := (r.code >>> 3) &&& 1

/-- x86-64 conditional branch predicates (`0F 80..8F`). -/
inductive Cond where
  | e | ne | b | be | a | ae | l | le | g | ge | s | ns
  deriving Repr, BEq, DecidableEq, Inhabited

def Cond.opcode : Cond → UInt8
  | .e  => 0x84 | .ne => 0x85
  | .b  => 0x82 | .ae => 0x83
  | .be => 0x86 | .a  => 0x87
  | .s  => 0x88 | .ns => 0x89
  | .l  => 0x8C | .ge => 0x8D
  | .le => 0x8E | .g  => 0x8F

def Cond.ofOpcode (b : UInt8) : Option Cond :=
  match b with
  | 0x84 => some .e  | 0x85 => some .ne
  | 0x82 => some .b  | 0x83 => some .ae
  | 0x86 => some .be | 0x87 => some .a
  | 0x88 => some .s  | 0x89 => some .ns
  | 0x8C => some .l  | 0x8D => some .ge
  | 0x8E => some .le | 0x8F => some .g
  | _    => none

/-- Canonical x86-64 instruction subset emitted by the verified JIT.
    Every instruction has a unique canonical encoding (proven in `X64Proofs.lean`). -/
inductive Insn where
  -- Data movement
  | movRR64       (dst src : Reg)
  | movRR32       (dst src : Reg)
  | movImm64      (dst : Reg) (imm : UInt64)
  | movImm32      (dst : Reg) (imm : UInt32)
  | movsx64_32    (dst src : Reg)
  -- Binary ALU (64-bit & 32-bit, reg-reg & reg-imm32)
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
  -- Unary & Multiply / Divide
  | neg64         (dst : Reg)
  | neg32         (dst : Reg)
  | imulRR64      (dst src : Reg)
  | imulRR32      (dst src : Reg)
  | mul64         (src : Reg)      -- rdx:rax = rax * src (unsigned)
  | imul64        (src : Reg)      -- rdx:rax = rax * src (signed)
  | div64         (src : Reg)      -- rax = rdx:rax / src, rdx = rem (unsigned)
  | idiv64        (src : Reg)      -- rax = rdx:rax / src, rdx = rem (signed)
  | div32         (src : Reg)      -- eax = edx:eax / src, edx = rem (unsigned)
  | idiv32        (src : Reg)      -- eax = edx:eax / src, edx = rem (signed)
  | cqo                             -- sign-extend rax → rdx:rax
  | cdq                             -- sign-extend eax → edx:eax
  -- Shifts & Byte-swap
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
  | rol16Imm      (dst : Reg) (imm : UInt8)
  | bswap32       (dst : Reg)
  | bswap64       (dst : Reg)
  -- Comparisons & Tests
  | cmpRR64       (a b : Reg)
  | cmpRR32       (a b : Reg)
  | cmpImm64      (a : Reg) (imm : Int32)
  | cmpImm32      (a : Reg) (imm : Int32)
  | testRR64      (a b : Reg)
  | testRR32      (a b : Reg)
  | testImm64     (a : Reg) (imm : Int32)
  | testImm32     (a : Reg) (imm : Int32)
  -- Memory loads/stores `[base + disp32]` (canonical disp32 encoding)
  | load64        (dst base : Reg) (disp : Int32)
  | load32        (dst base : Reg) (disp : Int32)
  | load16z       (dst base : Reg) (disp : Int32)
  | load8z        (dst base : Reg) (disp : Int32)
  | store64       (base src : Reg) (disp : Int32)
  | store32       (base src : Reg) (disp : Int32)
  | store16       (base src : Reg) (disp : Int32)
  | store8        (base src : Reg) (disp : Int32)
  | subMemImm64   (base : Reg) (disp : Int32) (imm : Int32)
  | storeMemImm32 (base : Reg) (disp : Int32) (imm : Int32)
  -- Control flow, PIC addressing, Linux syscall & host stack
  | jmpRel32      (rel : Int32)
  | jccRel32      (cc : Cond) (rel : Int32)
  | callRel32     (rel : Int32)
  | leaRip        (dst : Reg) (rel : Int32)
  | syscall
  | jmpReg        (r : Reg)
  | callReg       (r : Reg)
  | ret
  | pushReg       (r : Reg)
  | popReg        (r : Reg)
  deriving Repr, BEq, DecidableEq, Inhabited

/-! ### Little-Endian Immediate Encoding / Decoding Helpers -/

def le32 (v : UInt32) : List UInt8 :=
  [ (v &&& 0xFF).toUInt8
  , ((v >>> 8) &&& 0xFF).toUInt8
  , ((v >>> 16) &&& 0xFF).toUInt8
  , ((v >>> 24) &&& 0xFF).toUInt8 ]

def le32i (v : Int32) : List UInt8 := le32 v.toUInt32

def le64 (v : UInt64) : List UInt8 :=
  le32 v.toUInt32 ++ le32 (v >>> 32).toUInt32

def parseU32LE : List UInt8 → Option (UInt32 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: rest =>
    let v : UInt32 :=
      b0.toUInt32 ||| (b1.toUInt32 <<< 8) ||| (b2.toUInt32 <<< 16) ||| (b3.toUInt32 <<< 24)
    some (v, rest)
  | _ => none

def parseI32LE (bs : List UInt8) : Option (Int32 × List UInt8) :=
  (parseU32LE bs).map fun (v, rest) => (Int32.ofUInt32 v, rest)

def parseU64LE (bs : List UInt8) : Option (UInt64 × List UInt8) := do
  let (lo, r1) ← parseU32LE bs
  let (hi, r2) ← parseU32LE r1
  return (lo.toUInt64 ||| (hi.toUInt64 <<< 32), r2)

/-- REX prefix byte: `0x40 | (w << 3) | (r << 2) | (x << 1) | b`.
    We ALWAYS emit an explicit canonical REX byte (`0x40..0x4F`) for register/memory
    instructions so `encodeInsn` is injective and simple to audit & verify. -/
def rex (w r x b : UInt8) : UInt8 :=
  (0x40 : UInt8) ||| ((w &&& 1) <<< 3) ||| ((r &&& 1) <<< 2) ||| ((x &&& 1) <<< 1) ||| (b &&& 1)

def modrm (modVal reg rm : UInt8) : UInt8 :=
  ((modVal &&& 3) <<< 6) ||| ((reg &&& 7) <<< 3) ||| (rm &&& 7)

/-- Canonical `[base + disp32]` ModRM (+ SIB when `base.lo3 == 4`, i.e., `rsp`/`r12`) + disp32. -/
def encodeMemDisp32 (regField : UInt8) (base : Reg) (disp : Int32) : List UInt8 :=
  let m := modrm 2 regField base.lo3
  if base.lo3 == 4 then
    m :: (0x24 : UInt8) :: le32i disp
  else
    m :: le32i disp

/-- Canonical x86-64 machine-code byte encoder. -/
def encodeInsn : Insn → List UInt8
  -- Data movement
  | .movRR64 dst src =>
    [rex 1 src.hi1 0 dst.hi1, 0x89, modrm 3 src.lo3 dst.lo3]
  | .movRR32 dst src =>
    [rex 0 src.hi1 0 dst.hi1, 0x89, modrm 3 src.lo3 dst.lo3]
  | .movImm64 dst imm =>
    [rex 1 0 0 dst.hi1, 0xB8 + dst.lo3] ++ le64 imm
  | .movImm32 dst imm =>
    [rex 0 0 0 dst.hi1, 0xB8 + dst.lo3] ++ le32 imm
  | .movsx64_32 dst src =>
    [rex 1 dst.hi1 0 src.hi1, 0x63, modrm 3 dst.lo3 src.lo3]
  -- Binary ALU
  | .addRR64 dst src  => [rex 1 src.hi1 0 dst.hi1, 0x01, modrm 3 src.lo3 dst.lo3]
  | .addRR32 dst src  => [rex 0 src.hi1 0 dst.hi1, 0x01, modrm 3 src.lo3 dst.lo3]
  | .addImm64 dst imm => [rex 1 0 0 dst.hi1, 0x81, modrm 3 0 dst.lo3] ++ le32i imm
  | .addImm32 dst imm => [rex 0 0 0 dst.hi1, 0x81, modrm 3 0 dst.lo3] ++ le32i imm
  | .subRR64 dst src  => [rex 1 src.hi1 0 dst.hi1, 0x29, modrm 3 src.lo3 dst.lo3]
  | .subRR32 dst src  => [rex 0 src.hi1 0 dst.hi1, 0x29, modrm 3 src.lo3 dst.lo3]
  | .subImm64 dst imm => [rex 1 0 0 dst.hi1, 0x81, modrm 3 5 dst.lo3] ++ le32i imm
  | .subImm32 dst imm => [rex 0 0 0 dst.hi1, 0x81, modrm 3 5 dst.lo3] ++ le32i imm
  | .andRR64 dst src  => [rex 1 src.hi1 0 dst.hi1, 0x21, modrm 3 src.lo3 dst.lo3]
  | .andRR32 dst src  => [rex 0 src.hi1 0 dst.hi1, 0x21, modrm 3 src.lo3 dst.lo3]
  | .andImm64 dst imm => [rex 1 0 0 dst.hi1, 0x81, modrm 3 4 dst.lo3] ++ le32i imm
  | .andImm32 dst imm => [rex 0 0 0 dst.hi1, 0x81, modrm 3 4 dst.lo3] ++ le32i imm
  | .orRR64 dst src   => [rex 1 src.hi1 0 dst.hi1, 0x09, modrm 3 src.lo3 dst.lo3]
  | .orRR32 dst src   => [rex 0 src.hi1 0 dst.hi1, 0x09, modrm 3 src.lo3 dst.lo3]
  | .orImm64 dst imm  => [rex 1 0 0 dst.hi1, 0x81, modrm 3 1 dst.lo3] ++ le32i imm
  | .orImm32 dst imm  => [rex 0 0 0 dst.hi1, 0x81, modrm 3 1 dst.lo3] ++ le32i imm
  | .xorRR64 dst src  => [rex 1 src.hi1 0 dst.hi1, 0x31, modrm 3 src.lo3 dst.lo3]
  | .xorRR32 dst src  => [rex 0 src.hi1 0 dst.hi1, 0x31, modrm 3 src.lo3 dst.lo3]
  | .xorImm64 dst imm => [rex 1 0 0 dst.hi1, 0x81, modrm 3 6 dst.lo3] ++ le32i imm
  | .xorImm32 dst imm => [rex 0 0 0 dst.hi1, 0x81, modrm 3 6 dst.lo3] ++ le32i imm
  -- Unary & Multiply / Divide
  | .neg64 dst        => [rex 1 0 0 dst.hi1, 0xF7, modrm 3 3 dst.lo3]
  | .neg32 dst        => [rex 0 0 0 dst.hi1, 0xF7, modrm 3 3 dst.lo3]
  | .imulRR64 dst src => [rex 1 dst.hi1 0 src.hi1, 0x0F, 0xAF, modrm 3 dst.lo3 src.lo3]
  | .imulRR32 dst src => [rex 0 dst.hi1 0 src.hi1, 0x0F, 0xAF, modrm 3 dst.lo3 src.lo3]
  | .mul64 src        => [rex 1 0 0 src.hi1, 0xF7, modrm 3 4 src.lo3]
  | .imul64 src       => [rex 1 0 0 src.hi1, 0xF7, modrm 3 5 src.lo3]
  | .div64 src        => [rex 1 0 0 src.hi1, 0xF7, modrm 3 6 src.lo3]
  | .idiv64 src       => [rex 1 0 0 src.hi1, 0xF7, modrm 3 7 src.lo3]
  | .div32 src        => [rex 0 0 0 src.hi1, 0xF7, modrm 3 6 src.lo3]
  | .idiv32 src       => [rex 0 0 0 src.hi1, 0xF7, modrm 3 7 src.lo3]
  | .cqo              => [0x48, 0x99]
  | .cdq              => [0x99]
  -- Shifts & Byte-swap
  | .shlImm64 dst imm => [rex 1 0 0 dst.hi1, 0xC1, modrm 3 4 dst.lo3, imm]
  | .shrImm64 dst imm => [rex 1 0 0 dst.hi1, 0xC1, modrm 3 5 dst.lo3, imm]
  | .sarImm64 dst imm => [rex 1 0 0 dst.hi1, 0xC1, modrm 3 7 dst.lo3, imm]
  | .shlCl64 dst      => [rex 1 0 0 dst.hi1, 0xD3, modrm 3 4 dst.lo3]
  | .shrCl64 dst      => [rex 1 0 0 dst.hi1, 0xD3, modrm 3 5 dst.lo3]
  | .sarCl64 dst      => [rex 1 0 0 dst.hi1, 0xD3, modrm 3 7 dst.lo3]
  | .shlImm32 dst imm => [rex 0 0 0 dst.hi1, 0xC1, modrm 3 4 dst.lo3, imm]
  | .shrImm32 dst imm => [rex 0 0 0 dst.hi1, 0xC1, modrm 3 5 dst.lo3, imm]
  | .sarImm32 dst imm => [rex 0 0 0 dst.hi1, 0xC1, modrm 3 7 dst.lo3, imm]
  | .shlCl32 dst      => [rex 0 0 0 dst.hi1, 0xD3, modrm 3 4 dst.lo3]
  | .shrCl32 dst      => [rex 0 0 0 dst.hi1, 0xD3, modrm 3 5 dst.lo3]
  | .sarCl32 dst      => [rex 0 0 0 dst.hi1, 0xD3, modrm 3 7 dst.lo3]
  | .rol16Imm dst imm => [0x66, rex 0 0 0 dst.hi1, 0xC1, modrm 3 0 dst.lo3, imm]
  | .bswap32 dst      => [rex 0 0 0 dst.hi1, 0x0F, 0xC8 + dst.lo3]
  | .bswap64 dst      => [rex 1 0 0 dst.hi1, 0x0F, 0xC8 + dst.lo3]
  -- Comparisons & Tests
  | .cmpRR64 a b      => [rex 1 b.hi1 0 a.hi1, 0x39, modrm 3 b.lo3 a.lo3]
  | .cmpRR32 a b      => [rex 0 b.hi1 0 a.hi1, 0x39, modrm 3 b.lo3 a.lo3]
  | .cmpImm64 a imm   => [rex 1 0 0 a.hi1, 0x81, modrm 3 7 a.lo3] ++ le32i imm
  | .cmpImm32 a imm   => [rex 0 0 0 a.hi1, 0x81, modrm 3 7 a.lo3] ++ le32i imm
  | .testRR64 a b     => [rex 1 b.hi1 0 a.hi1, 0x85, modrm 3 b.lo3 a.lo3]
  | .testRR32 a b     => [rex 0 b.hi1 0 a.hi1, 0x85, modrm 3 b.lo3 a.lo3]
  | .testImm64 a imm  => [rex 1 0 0 a.hi1, 0xF7, modrm 3 0 a.lo3] ++ le32i imm
  | .testImm32 a imm  => [rex 0 0 0 a.hi1, 0xF7, modrm 3 0 a.lo3] ++ le32i imm
  -- Memory loads/stores `[base + disp32]`
  | .load64 dst base disp =>
    [rex 1 dst.hi1 0 base.hi1, 0x8B] ++ encodeMemDisp32 dst.lo3 base disp
  | .load32 dst base disp =>
    [rex 0 dst.hi1 0 base.hi1, 0x8B] ++ encodeMemDisp32 dst.lo3 base disp
  | .load16z dst base disp =>
    [rex 0 dst.hi1 0 base.hi1, 0x0F, 0xB7] ++ encodeMemDisp32 dst.lo3 base disp
  | .load8z dst base disp =>
    [rex 0 dst.hi1 0 base.hi1, 0x0F, 0xB6] ++ encodeMemDisp32 dst.lo3 base disp
  | .store64 base src disp =>
    [rex 1 src.hi1 0 base.hi1, 0x89] ++ encodeMemDisp32 src.lo3 base disp
  | .store32 base src disp =>
    [rex 0 src.hi1 0 base.hi1, 0x89] ++ encodeMemDisp32 src.lo3 base disp
  | .store16 base src disp =>
    [0x66, rex 0 src.hi1 0 base.hi1, 0x89] ++ encodeMemDisp32 src.lo3 base disp
  | .store8 base src disp =>
    [rex 0 src.hi1 0 base.hi1, 0x88] ++ encodeMemDisp32 src.lo3 base disp
  | .subMemImm64 base disp imm =>
    [rex 1 0 0 base.hi1, 0x81] ++ encodeMemDisp32 5 base disp ++ le32i imm
  | .storeMemImm32 base disp imm =>
    [rex 0 0 0 base.hi1, 0xC7] ++ encodeMemDisp32 0 base disp ++ le32i imm
  -- Control flow, PIC addressing, Linux syscall & host stack
  | .jmpRel32 rel     => [0xE9] ++ le32i rel
  | .jccRel32 cc rel  => [0x0F, cc.opcode] ++ le32i rel
  | .callRel32 rel    => [0xE8] ++ le32i rel
  | .leaRip dst rel   => [rex 1 dst.hi1 0 0, 0x8D, modrm 0 dst.lo3 5] ++ le32i rel
  | .syscall          => [0x0F, 0x05]
  | .jmpReg r         => [rex 0 0 0 r.hi1, 0xFF, modrm 3 4 r.lo3]
  | .callReg r        => [rex 0 0 0 r.hi1, 0xFF, modrm 3 2 r.lo3]
  | .ret              => [0xC3]
  | .pushReg r        => [rex 0 0 0 r.hi1, 0x50 + r.lo3]
  | .popReg r         => [rex 0 0 0 r.hi1, 0x58 + r.lo3]

def encodeInsns (insns : List Insn) : List UInt8 :=
  insns.flatMap encodeInsn

/-! ### Exact Byte Decoder (`decodeInsn`) -/

def decodeReg (hi lo : UInt8) : Option Reg :=
  Reg.ofCode (((hi &&& 1) <<< 3) ||| (lo &&& 7))

def decodeMemDisp32 (rxB : UInt8) (bs : List UInt8) : Option (UInt8 × Reg × Int32 × List UInt8) :=
  match bs with
  | m :: rest =>
    let modVal := (m >>> 6) &&& 3
    let regF   := (m >>> 3) &&& 7
    let rmF    := m &&& 7
    match decodeReg rxB rmF with
    | none => none
    | some base =>
      let parseDisp (r : List UInt8) : Option (Int32 × List UInt8) :=
        if modVal == 2 then parseI32LE r
        else if modVal == 0 && rmF != 5 then some (0, r)
        else if modVal == 1 then
          match r with
          | d :: t => some (Int8.toInt32 (Int8.ofBitVec d.toBitVec), t)
          | _ => none
        else none
      if rmF == 4 then
        match rest with
        | sib :: rest2 =>
          if sib != 0x24 then none
          else (parseDisp rest2).map fun (disp, tail) => (regF, base, disp, tail)
        | _ => none
      else
        (parseDisp rest).map fun (disp, tail) => (regF, base, disp, tail)
  | _ => none

/-- Decode one canonical x86-64 instruction from a byte stream (inverse of `encodeInsn`). -/
def decodeInsn : List UInt8 → Option (Insn × List UInt8)
  | 0xC3 :: rest => some (.ret, rest)
  | 0x99 :: rest => some (.cdq, rest)
  | 0xE9 :: rest => (parseI32LE rest).map fun (rel, t) => (.jmpRel32 rel, t)
  | 0x0F :: ccB :: rest =>
    if ccB == 0x05 then some (.syscall, rest)
    else
      match Cond.ofOpcode ccB, parseI32LE rest with
      | some cc, some (rel, t) => some (.jccRel32 cc rel, t)
      | _, _ => none
  | 0x66 :: rx :: opc :: rest =>
    if (rx &&& 0xF0) != 0x40 then none
    else
      let rxW := (rx >>> 3) &&& 1
      let rxR := (rx >>> 2) &&& 1
      let rxX := (rx >>> 1) &&& 1
      let rxB := rx &&& 1
      if rxW != 0 || rxX != 0 then none
      else if opc == 0xC1 then
        match rest with
        | m :: imm :: t =>
          if rxR != 0 || ((m >>> 6) &&& 3) != 3 || ((m >>> 3) &&& 7) != 0 then none
          else (decodeReg rxB (m &&& 7)).map fun d => (.rol16Imm d imm, t)
        | _ => none
      else if opc == 0x89 then
        match decodeMemDisp32 rxB rest with
        | some (regF, base, disp, t) =>
          (decodeReg rxR regF).map fun src => (.store16 base src disp, t)
        | none => none
      else none
  | rx :: opc :: rest =>
    if (rx &&& 0xF0) != 0x40 then
      if rx == 0xE8 then (parseI32LE (opc :: rest)).map fun (rel, t) => (.callRel32 rel, t)
      else if rx ≥ 0x70 && rx ≤ 0x7F then
        (Cond.ofOpcode (0x80 ||| (rx &&& 0x0F))).map fun cc =>
          (.jccRel32 cc (Int8.toInt32 (Int8.ofBitVec opc.toBitVec)), rest)
      else none
    else
      let rxW := (rx >>> 3) &&& 1
      let rxR := (rx >>> 2) &&& 1
      let rxX := (rx >>> 1) &&& 1
      let rxB := rx &&& 1
      if rxX != 0 then none
      else if opc == 0x99 then
        if rx == 0x48 then some (.cqo, rest) else none
      else if opc ≥ 0x50 && opc ≤ 0x57 then
        if rxW != 0 || rxR != 0 then none
        else (decodeReg rxB (opc - 0x50)).map fun r => (.pushReg r, rest)
      else if opc ≥ 0x58 && opc ≤ 0x5F then
        if rxW != 0 || rxR != 0 then none
        else (decodeReg rxB (opc - 0x58)).map fun r => (.popReg r, rest)
      else if opc ≥ 0xB8 && opc ≤ 0xBF then
        if rxR != 0 then none
        else
          match decodeReg rxB (opc - 0xB8) with
          | none => none
          | some dst =>
            if rxW == 1 then (parseU64LE rest).map fun (imm, t) => (.movImm64 dst imm, t)
            else (parseU32LE rest).map fun (imm, t) => (.movImm32 dst imm, t)
      else if opc == 0x0F then
        match rest with
        | 0xAF :: m :: t =>
          if ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxR ((m >>> 3) &&& 7), decodeReg rxB (m &&& 7) with
            | some dst, some src =>
              some (if rxW == 1 then .imulRR64 dst src else .imulRR32 dst src, t)
            | _, _ => none
        | 0xB6 :: r2 =>
          if rxW != 0 then none
          else
            match decodeMemDisp32 rxB r2 with
            | some (regF, base, disp, t) =>
              (decodeReg rxR regF).map fun dst => (.load8z dst base disp, t)
            | none => none
        | 0xB7 :: r2 =>
          if rxW != 0 then none
          else
            match decodeMemDisp32 rxB r2 with
            | some (regF, base, disp, t) =>
              (decodeReg rxR regF).map fun dst => (.load16z dst base disp, t)
            | none => none
        | b :: t =>
          if b ≥ 0xC8 && b ≤ 0xCF && rxR == 0 then
            (decodeReg rxB (b - 0xC8)).map fun dst =>
              (if rxW == 1 then .bswap64 dst else .bswap32 dst, t)
          else none
        | _ => none
      else if opc == 0x8B then
        match decodeMemDisp32 rxB rest with
        | some (regF, base, disp, t) =>
          (decodeReg rxR regF).map fun dst =>
            (if rxW == 1 then .load64 dst base disp else .load32 dst base disp, t)
        | none => none
      else if opc == 0x8D then
        if rxW != 1 || rxB != 0 then none
        else
          match rest with
          | m :: r2 =>
            if ((m >>> 6) &&& 3) != 0 || (m &&& 7) != 5 then none
            else
              match decodeReg rxR ((m >>> 3) &&& 7), parseI32LE r2 with
              | some dst, some (rel, t) => some (.leaRip dst rel, t)
              | _, _ => none
          | _ => none
      else if opc == 0x88 then
        if rxW != 0 then none
        else
          match decodeMemDisp32 rxB rest with
          | some (regF, base, disp, t) =>
            (decodeReg rxR regF).map fun src => (.store8 base src disp, t)
          | none => none
      else if opc == 0xC7 then
        if rxW != 0 || rxR != 0 then none
        else
          match decodeMemDisp32 rxB rest with
          | some (0, base, disp, t1) =>
            (parseI32LE t1).map fun (imm, t2) => (.storeMemImm32 base disp imm, t2)
          | _ => none
      else if opc == 0x89 then
        match rest with
        | m :: r2 =>
          let modVal := (m >>> 6) &&& 3
          if modVal == 3 then
            match decodeReg rxB (m &&& 7), decodeReg rxR ((m >>> 3) &&& 7) with
            | some dst, some src =>
              some (if rxW == 1 then .movRR64 dst src else .movRR32 dst src, r2)
            | _, _ => none
          else
            match decodeMemDisp32 rxB rest with
            | some (regF, base, disp, t) =>
              (decodeReg rxR regF).map fun src =>
                (if rxW == 1 then .store64 base src disp else .store32 base src disp, t)
            | none => none
        | _ => none
      else if opc == 0x81 then
        match rest with
        | m :: r2 =>
          if rxR != 0 then none
          else if ((m >>> 6) &&& 3) < 3 then
            if rxW != 1 then none
            else
              match decodeMemDisp32 rxB rest with
              | some (5, base, disp, t1) =>
                (parseI32LE t1).map fun (imm, t2) => (.subMemImm64 base disp imm, t2)
              | _ => none
          else
            match decodeReg rxB (m &&& 7), parseI32LE r2 with
            | some dst, some (imm, t) =>
              match (m >>> 3) &&& 7, rxW == 1 with
              | 0, true  => some (.addImm64 dst imm, t)
              | 0, false => some (.addImm32 dst imm, t)
              | 1, true  => some (.orImm64  dst imm, t)
              | 1, false => some (.orImm32  dst imm, t)
              | 4, true  => some (.andImm64 dst imm, t)
              | 4, false => some (.andImm32 dst imm, t)
              | 5, true  => some (.subImm64 dst imm, t)
              | 5, false => some (.subImm32 dst imm, t)
              | 6, true  => some (.xorImm64 dst imm, t)
              | 6, false => some (.xorImm32 dst imm, t)
              | 7, true  => some (.cmpImm64 dst imm, t)
              | 7, false => some (.cmpImm32 dst imm, t)
              | _, _ => none
            | _, _ => none
        | _ => none
      else if opc == 0x83 then
        match rest with
        | m :: r2 =>
          if rxR != 0 then none
          else if ((m >>> 6) &&& 3) < 3 then
            if rxW != 1 then none
            else
              match decodeMemDisp32 rxB rest with
              | some (5, base, disp, imm8 :: t2) =>
                some (.subMemImm64 base disp (Int8.toInt32 (Int8.ofBitVec imm8.toBitVec)), t2)
              | _ => none
          else
            match decodeReg rxB (m &&& 7), r2 with
            | some dst, imm8 :: t =>
              let imm := Int8.toInt32 (Int8.ofBitVec imm8.toBitVec)
              match (m >>> 3) &&& 7, rxW == 1 with
              | 0, true  => some (.addImm64 dst imm, t)
              | 0, false => some (.addImm32 dst imm, t)
              | 1, true  => some (.orImm64  dst imm, t)
              | 1, false => some (.orImm32  dst imm, t)
              | 4, true  => some (.andImm64 dst imm, t)
              | 4, false => some (.andImm32 dst imm, t)
              | 5, true  => some (.subImm64 dst imm, t)
              | 5, false => some (.subImm32 dst imm, t)
              | 6, true  => some (.xorImm64 dst imm, t)
              | 6, false => some (.xorImm32 dst imm, t)
              | 7, true  => some (.cmpImm64 dst imm, t)
              | 7, false => some (.cmpImm32 dst imm, t)
              | _, _ => none
            | _, _ => none
        | _ => none
      else if opc == 0xF7 then
        match rest with
        | m :: r2 =>
          if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxB (m &&& 7) with
            | none => none
            | some r =>
              match (m >>> 3) &&& 7, rxW == 1 with
              | 0, true  => (parseI32LE r2).map fun (imm, t) => (.testImm64 r imm, t)
              | 0, false => (parseI32LE r2).map fun (imm, t) => (.testImm32 r imm, t)
              | 3, true  => some (.neg64  r, r2)
              | 3, false => some (.neg32  r, r2)
              | 4, true  => some (.mul64  r, r2)
              | 5, true  => some (.imul64 r, r2)
              | 6, true  => some (.div64  r, r2)
              | 6, false => some (.div32  r, r2)
              | 7, true  => some (.idiv64 r, r2)
              | 7, false => some (.idiv32 r, r2)
              | _, _ => none
        | _ => none
      else if opc == 0xC1 then
        match rest with
        | m :: imm :: t =>
          if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxB (m &&& 7) with
            | none => none
            | some dst =>
              match (m >>> 3) &&& 7, rxW == 1 with
              | 4, true  => some (.shlImm64 dst imm, t)
              | 4, false => some (.shlImm32 dst imm, t)
              | 5, true  => some (.shrImm64 dst imm, t)
              | 5, false => some (.shrImm32 dst imm, t)
              | 7, true  => some (.sarImm64 dst imm, t)
              | 7, false => some (.sarImm32 dst imm, t)
              | _, _ => none
        | _ => none
      else if opc == 0xD3 then
        match rest with
        | m :: t =>
          if rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxB (m &&& 7) with
            | none => none
            | some dst =>
              match (m >>> 3) &&& 7, rxW == 1 with
              | 4, true  => some (.shlCl64 dst, t)
              | 4, false => some (.shlCl32 dst, t)
              | 5, true  => some (.shrCl64 dst, t)
              | 5, false => some (.shrCl32 dst, t)
              | 7, true  => some (.sarCl64 dst, t)
              | 7, false => some (.sarCl32 dst, t)
              | _, _ => none
        | _ => none
      else if opc == 0xFF then
        match rest with
        | m :: t =>
          if rxW != 0 || rxR != 0 || ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxB (m &&& 7) with
            | none => none
            | some r =>
              match (m >>> 3) &&& 7 with
              | 2 => some (.callReg r, t)
              | 4 => some (.jmpReg r, t)
              | _ => none
        | _ => none
      else if opc == 0x63 then
        match rest with
        | m :: t =>
          if rxW != 1 || ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxR ((m >>> 3) &&& 7), decodeReg rxB (m &&& 7) with
            | some dst, some src => some (.movsx64_32 dst src, t)
            | _, _ => none
        | _ => none
      else
        -- Standard reg-reg ALU/CMP/TEST opcodes (`01, 09, 21, 29, 31, 39, 85`)
        match rest with
        | m :: t =>
          if ((m >>> 6) &&& 3) != 3 then none
          else
            match decodeReg rxB (m &&& 7), decodeReg rxR ((m >>> 3) &&& 7) with
            | some dst, some src =>
              match opc, rxW == 1 with
              | 0x01, true  => some (.addRR64  dst src, t)
              | 0x01, false => some (.addRR32  dst src, t)
              | 0x09, true  => some (.orRR64   dst src, t)
              | 0x09, false => some (.orRR32   dst src, t)
              | 0x21, true  => some (.andRR64  dst src, t)
              | 0x21, false => some (.andRR32  dst src, t)
              | 0x29, true  => some (.subRR64  dst src, t)
              | 0x29, false => some (.subRR32  dst src, t)
              | 0x31, true  => some (.xorRR64  dst src, t)
              | 0x31, false => some (.xorRR32  dst src, t)
              | 0x39, true  => some (.cmpRR64  dst src, t)
              | 0x39, false => some (.cmpRR32  dst src, t)
              | 0x85, true  => some (.testRR64 dst src, t)
              | 0x85, false => some (.testRR32 dst src, t)
              | _, _ => none
            | _, _ => none
        | _ => none
  | _ => none

/-! ### Formal x86-64 Hardware Operational Semantics (Explicit Exceptions) -/

/-- Hardware exception traps modeled explicitly so safety proofs prove their total absence. -/
inductive Trap where
  | ud  -- `#UD` Undefined Opcode
  | de  -- `#DE` Divide Error (div by 0 or signed `INT_MIN / -1` → SIGFPE)
  | gp  -- `#GP` General Protection / unmapped memory fault (→ SIGSEGV)
  | ss  -- `#SS` Stack Fault / stack overflow
  deriving Repr, BEq, DecidableEq

/-- Architectural x86-64 flags relevant to JIT comparisons & arithmetic. -/
structure Flags where
  zf : Bool := false
  sf : Bool := false
  cf : Bool := false
  of : Bool := false
  deriving Repr, BEq, DecidableEq, Inhabited

def evalCond (f : Flags) : Cond → Bool
  | .e  => f.zf
  | .ne => !f.zf
  | .b  => f.cf
  | .ae => !f.cf
  | .be => f.cf || f.zf
  | .a  => !f.cf && !f.zf
  | .s  => f.sf
  | .ns => !f.sf
  | .l  => f.sf != f.of
  | .ge => f.sf == f.of
  | .le => f.zf || (f.sf != f.of)
  | .g  => !f.zf && (f.sf == f.of)

/-- Compute x86-64 `ADD` flags on 64-bit operands `(a + b)`. -/
def addFlags64 (a b : UInt64) : Flags :=
  let r := a + b
  let sa := (a &&& 0x8000000000000000) != 0
  let sb := (b &&& 0x8000000000000000) != 0
  let sr := (r &&& 0x8000000000000000) != 0
  { zf := r == 0
  , sf := sr
  , cf := r < a
  , of := (sa == sb) && (sr != sa) }

/-- Compute x86-64 `ADD` flags on 32-bit operands `(a + b)`. -/
def addFlags32 (a b : UInt32) : Flags :=
  let r := a + b
  let sa := (a &&& 0x80000000) != 0
  let sb := (b &&& 0x80000000) != 0
  let sr := (r &&& 0x80000000) != 0
  { zf := r == 0
  , sf := sr
  , cf := r < a
  , of := (sa == sb) && (sr != sa) }

/-- Compute x86-64 `SUB`/`CMP` flags on 64-bit operands `(a - b)`. -/
def subFlags64 (a b : UInt64) : Flags :=
  let r := a - b
  let sa := (a &&& 0x8000000000000000) != 0
  let sb := (b &&& 0x8000000000000000) != 0
  let sr := (r &&& 0x8000000000000000) != 0
  { zf := r == 0
  , sf := sr
  , cf := a < b
  , of := (sa != sb) && (sr != sa) }

/-- Compute x86-64 `SUB`/`CMP` flags on 32-bit operands `(a - b)`. -/
def subFlags32 (a b : UInt32) : Flags :=
  let r := a - b
  let sa := (a &&& 0x80000000) != 0
  let sb := (b &&& 0x80000000) != 0
  let sr := (r &&& 0x80000000) != 0
  { zf := r == 0
  , sf := sr
  , cf := a < b
  , of := (sa != sb) && (sr != sa) }

/-- Compute x86-64 bitwise `TEST`/`AND`/`OR`/`XOR` flags on 64-bit result `r`. -/
def logicFlags64 (r : UInt64) : Flags :=
  { zf := r == 0, sf := (r &&& 0x8000000000000000) != 0, cf := false, of := false }

/-- Compute x86-64 bitwise `TEST`/`AND`/`OR`/`XOR` flags on 32-bit result `r`. -/
def logicFlags32 (r : UInt32) : Flags :=
  { zf := r == 0, sf := (r &&& 0x80000000) != 0, cf := false, of := false }

/-- Host memory oracle: total addressable intervals modeled as read/write functions returning
    `none` (`#GP`) whenever a host address is unmapped or read-only on write. -/
structure HostMem where
  read8   : UInt64 → Option UInt8
  write8  : UInt64 → UInt8 → Option HostMem

def HostMem.readN (m : HostMem) (addr : UInt64) : Nat → Option UInt64
  | 0 => some 0
  | n + 1 => do
    let b ← m.read8 addr
    let hi ← m.readN (addr + 1) n
    return b.toUInt64 ||| (hi <<< 8)

def HostMem.writeN (m : HostMem) (addr val : UInt64) : Nat → Option HostMem
  | 0 => some m
  | n + 1 => do
    let m' ← m.write8 addr (val &&& 0xFF).toUInt8
    m'.writeN (addr + 1) (val >>> 8) n

/-- Architectural x86-64 machine state. -/
structure MachineState where
  regs  : Reg → UInt64
  flags : Flags
  rip   : UInt64
  mem   : HostMem

def MachineState.setReg (st : MachineState) (r : Reg) (v : UInt64) : MachineState :=
  { st with regs := fun q => if q == r then v else st.regs q }

/-- Outcome of executing a single x86-64 instruction (explicit `#DE`/`#GP`/`#UD`/`#SS` traps). -/
inductive ExecResult where
  | ok   (st : MachineState)
  | trap (t : Trap)

/-- Execute a single decoded x86-64 instruction of byte length `ilen` at `st.rip`.
    Explicitly returns `.trap .de` on any divide-by-zero or signed divide overflow, and
    `.trap .gp` on any unmapped or read-only memory access. -/
def execInsn (st : MachineState) (ilen : UInt64) (i : Insn) : ExecResult :=
  let nextRip := st.rip + ilen
  let adv (s : MachineState) : ExecResult := .ok { s with rip := nextRip }
  let sext32 (x : Int32) : UInt64 := Int64.toUInt64 (Int64.ofInt x.toInt)
  match i with
  | .movRR64 dst src => adv (st.setReg dst (st.regs src))
  | .movRR32 dst src => adv (st.setReg dst (st.regs src &&& 0xFFFFFFFF))
  | .movImm64 dst imm => adv (st.setReg dst imm)
  | .movImm32 dst imm => adv (st.setReg dst imm.toUInt64)
  | .movsx64_32 dst src =>
    let v := sext32 (Int32.ofUInt32 (st.regs src).toUInt32)
    adv (st.setReg dst v)
  | .addRR64 dst src =>
    let a := st.regs dst; let b := st.regs src
    adv { st.setReg dst (a + b) with flags := addFlags64 a b }
  | .addRR32 dst src =>
    let a := (st.regs dst).toUInt32; let b := (st.regs src).toUInt32
    adv { st.setReg dst (a + b).toUInt64 with flags := addFlags32 a b }
  | .addImm64 dst imm =>
    let a := st.regs dst; let b := sext32 imm
    adv { st.setReg dst (a + b) with flags := addFlags64 a b }
  | .addImm32 dst imm =>
    let a := (st.regs dst).toUInt32; let b := imm.toUInt32
    adv { st.setReg dst (a + b).toUInt64 with flags := addFlags32 a b }
  | .subRR64 dst src =>
    let a := st.regs dst; let b := st.regs src
    adv { st.setReg dst (a - b) with flags := subFlags64 a b }
  | .subRR32 dst src =>
    let a := (st.regs dst).toUInt32; let b := (st.regs src).toUInt32
    adv { st.setReg dst (a - b).toUInt64 with flags := subFlags32 a b }
  | .subImm64 dst imm =>
    let a := st.regs dst; let b := sext32 imm
    adv { st.setReg dst (a - b) with flags := subFlags64 a b }
  | .subImm32 dst imm =>
    let a := (st.regs dst).toUInt32; let b := imm.toUInt32
    adv { st.setReg dst (a - b).toUInt64 with flags := subFlags32 a b }
  | .andRR64 dst src =>
    let r := st.regs dst &&& st.regs src
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .andRR32 dst src =>
    let r := (st.regs dst).toUInt32 &&& (st.regs src).toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .andImm64 dst imm =>
    let r := st.regs dst &&& sext32 imm
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .andImm32 dst imm =>
    let r := (st.regs dst).toUInt32 &&& imm.toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .orRR64 dst src =>
    let r := st.regs dst ||| st.regs src
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .orRR32 dst src =>
    let r := (st.regs dst).toUInt32 ||| (st.regs src).toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .orImm64 dst imm =>
    let r := st.regs dst ||| sext32 imm
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .orImm32 dst imm =>
    let r := (st.regs dst).toUInt32 ||| imm.toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .xorRR64 dst src =>
    let r := st.regs dst ^^^ st.regs src
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .xorRR32 dst src =>
    let r := (st.regs dst).toUInt32 ^^^ (st.regs src).toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .xorImm64 dst imm =>
    let r := st.regs dst ^^^ sext32 imm
    adv { st.setReg dst r with flags := logicFlags64 r }
  | .xorImm32 dst imm =>
    let r := (st.regs dst).toUInt32 ^^^ imm.toUInt32
    adv { st.setReg dst r.toUInt64 with flags := logicFlags32 r }
  | .neg64 dst => adv (st.setReg dst (0 - st.regs dst))
  | .neg32 dst => adv (st.setReg dst (0 - (st.regs dst).toUInt32).toUInt64)
  | .imulRR64 dst src => adv (st.setReg dst (st.regs dst * st.regs src))
  | .imulRR32 dst src => adv (st.setReg dst ((st.regs dst).toUInt32 * (st.regs src).toUInt32).toUInt64)
  | .mul64 src =>
    let prod : Nat := (st.regs .rax).toNat * (st.regs src).toNat
    let lo : UInt64 := UInt64.ofNat (prod % (2 ^ 64))
    let hi : UInt64 := UInt64.ofNat (prod / (2 ^ 64))
    adv ((st.setReg .rax lo).setReg .rdx hi)
  | .imul64 src =>
    let sa : Int := (Int64.ofUInt64 (st.regs .rax)).toInt
    let sb : Int := (Int64.ofUInt64 (st.regs src)).toInt
    let prod : Int := sa * sb
    let lo : UInt64 := Int64.toUInt64 (Int64.ofInt prod)
    let hi : UInt64 := Int64.toUInt64 (Int64.ofInt (prod / (2 ^ 64 : Int)))
    adv ((st.setReg .rax lo).setReg .rdx hi)
  | .div64 src =>
    let d := st.regs src
    if d == 0 then .trap .de
    else
      let num : Nat := (st.regs .rdx).toNat * (2 ^ 64) + (st.regs .rax).toNat
      let q := num / d.toNat
      if q ≥ 2 ^ 64 then .trap .de
      else
        let r := num % d.toNat
        adv ((st.setReg .rax (UInt64.ofNat q)).setReg .rdx (UInt64.ofNat r))
  | .idiv64 src =>
    let d := st.regs src
    let sd : Int := (Int64.ofUInt64 d).toInt
    if sd == 0 then .trap .de
    else
      let hi : Int := (Int64.ofUInt64 (st.regs .rdx)).toInt
      let lo : Int := (st.regs .rax).toNat
      let num : Int := hi * (2 ^ 64 : Int) + lo
      let q := Int.tdiv num sd
      if q < -(2 ^ 63 : Int) || q ≥ (2 ^ 63 : Int) then .trap .de
      else
        let r := Int.tmod num sd
        adv ((st.setReg .rax (Int64.toUInt64 (Int64.ofInt q))).setReg .rdx (Int64.toUInt64 (Int64.ofInt r)))
  | .div32 src =>
    let d := (st.regs src).toUInt32
    if d == 0 then .trap .de
    else
      let num : Nat := (st.regs .rdx).toUInt32.toNat * (2 ^ 32) + (st.regs .rax).toUInt32.toNat
      let q := num / d.toNat
      if q ≥ 2 ^ 32 then .trap .de
      else
        let r := num % d.toNat
        adv ((st.setReg .rax (UInt64.ofNat q)).setReg .rdx (UInt64.ofNat r))
  | .idiv32 src =>
    let d := (st.regs src).toUInt32
    let sd : Int := (Int32.ofUInt32 d).toInt
    if sd == 0 then .trap .de
    else
      let hi : Int := (Int32.ofUInt32 (st.regs .rdx).toUInt32).toInt
      let lo : Int := (st.regs .rax).toUInt32.toNat
      let num : Int := hi * (2 ^ 32 : Int) + lo
      let q := Int.tdiv num sd
      if q < -(2 ^ 31 : Int) || q ≥ (2 ^ 31 : Int) then .trap .de
      else
        let r := Int.tmod num sd
        adv ((st.setReg .rax (Int32.toUInt32 (Int32.ofInt q)).toUInt64)
          |>.setReg .rdx (Int32.toUInt32 (Int32.ofInt r)).toUInt64)
  | .cqo =>
    let sign : UInt64 := if (st.regs .rax &&& 0x8000000000000000) != 0 then 0xFFFFFFFFFFFFFFFF else 0
    adv (st.setReg .rdx sign)
  | .cdq =>
    let sign : UInt64 := if ((st.regs .rax).toUInt32 &&& 0x80000000) != 0 then 0xFFFFFFFF else 0
    adv (st.setReg .rdx sign)
  | .shlImm64 dst imm => adv (st.setReg dst (st.regs dst <<< (imm.toUInt64 &&& 63)))
  | .shrImm64 dst imm => adv (st.setReg dst (st.regs dst >>> (imm.toUInt64 &&& 63)))
  | .sarImm64 dst imm =>
    let s := (imm &&& 63).toNat
    let x := st.regs dst
    let hi := x >>> s.toUInt64
    let r := if (x &&& 0x8000000000000000) != 0 && s > 0 then
               hi ||| ((0xFFFFFFFFFFFFFFFF : UInt64) <<< (64 - s).toUInt64)
             else hi
    adv (st.setReg dst r)
  | .shlCl64 dst => adv (st.setReg dst (st.regs dst <<< (st.regs .rcx &&& 63)))
  | .shrCl64 dst => adv (st.setReg dst (st.regs dst >>> (st.regs .rcx &&& 63)))
  | .sarCl64 dst =>
    let s := (st.regs .rcx &&& 63).toNat
    let x := st.regs dst
    let hi := x >>> s.toUInt64
    let r := if (x &&& 0x8000000000000000) != 0 && s > 0 then
               hi ||| ((0xFFFFFFFFFFFFFFFF : UInt64) <<< (64 - s).toUInt64)
             else hi
    adv (st.setReg dst r)
  | .shlImm32 dst imm => adv (st.setReg dst ((st.regs dst).toUInt32 <<< (imm.toUInt32 &&& 31)).toUInt64)
  | .shrImm32 dst imm => adv (st.setReg dst ((st.regs dst).toUInt32 >>> (imm.toUInt32 &&& 31)).toUInt64)
  | .sarImm32 dst imm =>
    let s := (imm &&& 31).toNat
    let x := (st.regs dst).toUInt32
    let hi := x >>> s.toUInt32
    let r := if (x &&& 0x80000000) != 0 && s > 0 then
               hi ||| ((0xFFFFFFFF : UInt32) <<< (32 - s).toUInt32)
             else hi
    adv (st.setReg dst r.toUInt64)
  | .shlCl32 dst => adv (st.setReg dst ((st.regs dst).toUInt32 <<< ((st.regs .rcx).toUInt32 &&& 31)).toUInt64)
  | .shrCl32 dst => adv (st.setReg dst ((st.regs dst).toUInt32 >>> ((st.regs .rcx).toUInt32 &&& 31)).toUInt64)
  | .sarCl32 dst =>
    let s := ((st.regs .rcx).toUInt32 &&& 31).toNat
    let x := (st.regs dst).toUInt32
    let hi := x >>> s.toUInt32
    let r := if (x &&& 0x80000000) != 0 && s > 0 then
               hi ||| ((0xFFFFFFFF : UInt32) <<< (32 - s).toUInt32)
             else hi
    adv (st.setReg dst r.toUInt64)
  | .rol16Imm dst imm =>
    let s := (imm &&& 15).toNat
    let x := st.regs dst
    let lo16 := (x &&& 0xFFFF).toUInt16
    let rot := (lo16 <<< s.toUInt16) ||| (lo16 >>> (16 - s).toUInt16)
    adv (st.setReg dst ((x &&& 0xFFFFFFFFFFFF0000) ||| rot.toUInt64))
  | .bswap32 dst =>
    let x := (st.regs dst).toUInt32
    let r : UInt32 :=
      ((x &&& 0x000000FF) <<< 24) ||| ((x &&& 0x0000FF00) <<< 8) |||
      ((x &&& 0x00FF0000) >>> 8)  ||| ((x &&& 0xFF000000) >>> 24)
    adv (st.setReg dst r.toUInt64)
  | .bswap64 dst =>
    let x := st.regs dst
    let bs32 (w : UInt32) : UInt64 :=
      (((w &&& 0x000000FF) <<< 24) ||| ((w &&& 0x0000FF00) <<< 8) |||
       ((w &&& 0x00FF0000) >>> 8)  ||| ((w &&& 0xFF000000) >>> 24)).toUInt64
    adv (st.setReg dst ((bs32 x.toUInt32 <<< 32) ||| bs32 (x >>> 32).toUInt32))
  | .cmpRR64 a b      => adv { st with flags := subFlags64 (st.regs a) (st.regs b) }
  | .cmpRR32 a b      => adv { st with flags := subFlags32 (st.regs a).toUInt32 (st.regs b).toUInt32 }
  | .cmpImm64 a imm   => adv { st with flags := subFlags64 (st.regs a) (sext32 imm) }
  | .cmpImm32 a imm   => adv { st with flags := subFlags32 (st.regs a).toUInt32 imm.toUInt32 }
  | .testRR64 a b     => adv { st with flags := logicFlags64 (st.regs a &&& st.regs b) }
  | .testRR32 a b     => adv { st with flags := logicFlags32 ((st.regs a).toUInt32 &&& (st.regs b).toUInt32) }
  | .testImm64 a imm  => adv { st with flags := logicFlags64 (st.regs a &&& sext32 imm) }
  | .testImm32 a imm  => adv { st with flags := logicFlags32 ((st.regs a).toUInt32 &&& imm.toUInt32) }
  | .load64 dst base disp =>
    match st.mem.readN (st.regs base + sext32 disp) 8 with
    | none => .trap .gp
    | some v => adv (st.setReg dst v)
  | .load32 dst base disp =>
    match st.mem.readN (st.regs base + sext32 disp) 4 with
    | none => .trap .gp
    | some v => adv (st.setReg dst v)
  | .load16z dst base disp =>
    match st.mem.readN (st.regs base + sext32 disp) 2 with
    | none => .trap .gp
    | some v => adv (st.setReg dst v)
  | .load8z dst base disp =>
    match st.mem.readN (st.regs base + sext32 disp) 1 with
    | none => .trap .gp
    | some v => adv (st.setReg dst v)
  | .store64 base src disp =>
    match st.mem.writeN (st.regs base + sext32 disp) (st.regs src) 8 with
    | none => .trap .gp
    | some m' => adv { st with mem := m' }
  | .store32 base src disp =>
    match st.mem.writeN (st.regs base + sext32 disp) (st.regs src) 4 with
    | none => .trap .gp
    | some m' => adv { st with mem := m' }
  | .store16 base src disp =>
    match st.mem.writeN (st.regs base + sext32 disp) (st.regs src) 2 with
    | none => .trap .gp
    | some m' => adv { st with mem := m' }
  | .store8 base src disp =>
    match st.mem.writeN (st.regs base + sext32 disp) (st.regs src) 1 with
    | none => .trap .gp
    | some m' => adv { st with mem := m' }
  | .subMemImm64 base disp imm =>
    let addr := st.regs base + sext32 disp
    match st.mem.readN addr 8 with
    | none => .trap .gp
    | some old =>
      let b := sext32 imm
      let r := old - b
      match st.mem.writeN addr r 8 with
      | none => .trap .gp
      | some m' => adv { st with mem := m', flags := subFlags64 old b }
  | .storeMemImm32 base disp imm =>
    let addr := st.regs base + sext32 disp
    match st.mem.writeN addr imm.toUInt32.toUInt64 4 with
    | none => .trap .gp
    | some m' => adv { st with mem := m' }
  | .jmpRel32 rel => .ok { st with rip := nextRip + sext32 rel }
  | .jccRel32 cc rel =>
    if evalCond st.flags cc then .ok { st with rip := nextRip + sext32 rel }
    else .ok { st with rip := nextRip }
  | .callRel32 rel =>
    let sp := st.regs .rsp - 8
    match st.mem.writeN sp nextRip 8 with
    | none => .trap .ss
    | some m' => .ok { st.setReg .rsp sp with mem := m', rip := nextRip + sext32 rel }
  | .leaRip dst rel =>
    adv (st.setReg dst (nextRip + sext32 rel))
  | .syscall =>
    -- Linux x86-64 `syscall` transitions to kernel ABI (`rax` = nr, `rdi,rsi,rdx,r10,r8,r9`).
    -- Modeled as a clean host boundary step (never `#UD`).
    adv st
  | .jmpReg r => .ok { st with rip := st.regs r }
  | .callReg r =>
    let sp := st.regs .rsp - 8
    match st.mem.writeN sp nextRip 8 with
    | none => .trap .ss
    | some m' => .ok { st.setReg .rsp sp with mem := m', rip := st.regs r }
  | .ret =>
    let sp := st.regs .rsp
    match st.mem.readN sp 8 with
    | none => .trap .ss
    | some target => .ok { st.setReg .rsp (sp + 8) with rip := target }
  | .pushReg r =>
    let sp := st.regs .rsp - 8
    match st.mem.writeN sp (st.regs r) 8 with
    | none => .trap .ss
    | some m' => adv { st.setReg .rsp sp with mem := m' }
  | .popReg r =>
    let sp := st.regs .rsp
    match st.mem.readN sp 8 with
    | none => .trap .ss
    | some v => adv ((st.setReg r v).setReg .rsp (sp + 8))

end LeanSvmJit.X64
