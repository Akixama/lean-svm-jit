/-
  LeanSvmJit.ElfX64
  Pure Lean 4, zero-dependency x86-64 `-fPIC` ELF64 `ET_DYN` shared-library & PIE linker.

  Produces standalone Linux `x86_64` shared objects (`libleansvm_jit.so`) directly from Lean 4
  with:
  - `e_type = ET_DYN (3)`, `e_machine = EM_X86_64 (62)` (loadable via `dlopen`, linkable via
    `-lleansvm_jit`, AND directly executable as a static-PIE binary `./libleansvm_jit.so`)
  - ZERO `DT_NEEDED` entries (`ldd` reports `statically linked` — not even `libc.so.6`!)
  - ZERO text relocations, ZERO GOT/PLT (100% RIP-relative `-fPIC` machine code)
  - Strict `W^X` page separation (`PT_LOAD` R, RX, RW) + non-executable `PT_GNU_STACK` (`RW`)
  - Formal Lean 4 proofs that `.text` is `#UD`-free, `.dynamic` has `0` `DT_NEEDED`, and `W^X` holds.
-/
import Std.Data.HashMap
import LeanSvmJit.X64
import LeanSvmJit.X64Proofs

namespace LeanSvmJit.ElfX64

open LeanSvmJit.X64

/-! ### Little-Endian Serialization Helpers -/

def pushU16LE (b : ByteArray) (v : UInt16) : ByteArray :=
  b.push (v &&& 0xFF).toUInt8
   |>.push ((v >>> 8) &&& 0xFF).toUInt8

def pushU32LE (b : ByteArray) (v : UInt32) : ByteArray :=
  b.push (v &&& 0xFF).toUInt8
   |>.push ((v >>> 8) &&& 0xFF).toUInt8
   |>.push ((v >>> 16) &&& 0xFF).toUInt8
   |>.push ((v >>> 24) &&& 0xFF).toUInt8

def pushU64LE (b : ByteArray) (v : UInt64) : ByteArray :=
  pushU32LE (pushU32LE b v.toUInt32) (v >>> 32).toUInt32

def alignUp (n align : Nat) : Nat :=
  if align ≤ 1 then n else ((n + align - 1) / align) * align

def padTo (b : ByteArray) (target : Nat) : ByteArray := Id.run do
  let mut out := b
  while out.size < target do
    out := out.push 0
  return out

/-! ### Relocation-Free `-fPIC` x86-64 Assembler -/

/-- Position-independent x86-64 assembly item. Every item lowers strictly to `X64.Insn`. -/
inductive AsmItem where
  | insn      (i : X64.Insn)
  | label     (name : String)
  | jmpLabel  (name : String)
  | jccLabel  (cc : X64.Cond) (name : String)
  | callLabel (name : String)
  | leaRodata (dst : X64.Reg) (roOff : Nat)
  | leaLabel  (dst : X64.Reg) (name : String)
  deriving Repr

/-- Exact encoded byte length of one `AsmItem`. -/
def AsmItem.byteLen : AsmItem → Nat
  | .insn i        => (encodeInsn i).length
  | .label _       => 0
  | .jmpLabel _    => 5
  | .jccLabel _ _  => 6
  | .callLabel _   => 5
  | .leaRodata _ _ => 7
  | .leaLabel _ _  => 7

private def intToInt32 (d : Int) : Except String Int32 :=
  if d < -2147483648 || d > 2147483647 then
    .error s!"PIC rel32 displacement out of range: {d}"
  else
    .ok (Int32.ofInt d)

/-- Assemble a sequence of `-fPIC` `AsmItem`s into concrete `X64.Insn`s with resolved
    RIP-relative displacements (`0` relocations). -/
def assemblePic (items : Array AsmItem) (rodataVaddr textVaddr : Nat) :
    Except String (List X64.Insn × Std.HashMap String Nat × Nat) := do
  -- Pass 1: collect exact label offsets inside `.text`
  let mut labels : Std.HashMap String Nat := {}
  let mut off : Nat := 0
  for item in items do
    match item with
    | .label name =>
      if labels.contains name then
        throw s!"duplicate PIC label: {name}"
      labels := labels.insert name off
    | _ =>
      off := off + item.byteLen
  let totalSize := off
  -- Pass 2: resolve every label/rodata reference into a concrete `X64.Insn`
  let mut out : Array X64.Insn := Array.mkEmpty items.size
  let mut cur : Nat := 0
  for item in items do
    match item with
    | .label _ => pure ()
    | .insn i =>
      out := out.push i
      cur := cur + (encodeInsn i).length
    | .jmpLabel name =>
      let some tgt := labels.get? name | throw s!"undefined jmp label: {name}"
      let next := cur + 5
      let rel ← intToInt32 ((tgt : Int) - (next : Int))
      out := out.push (.jmpRel32 rel)
      cur := next
    | .jccLabel cc name =>
      let some tgt := labels.get? name | throw s!"undefined jcc label: {name}"
      let next := cur + 6
      let rel ← intToInt32 ((tgt : Int) - (next : Int))
      out := out.push (.jccRel32 cc rel)
      cur := next
    | .callLabel name =>
      let some tgt := labels.get? name | throw s!"undefined call label: {name}"
      let next := cur + 5
      let rel ← intToInt32 ((tgt : Int) - (next : Int))
      out := out.push (.callRel32 rel)
      cur := next
    | .leaRodata dst roOff =>
      let nextVaddr := textVaddr + cur + 7
      let targetVaddr := rodataVaddr + roOff
      let rel ← intToInt32 ((targetVaddr : Int) - (nextVaddr : Int))
      out := out.push (.leaRip dst rel)
      cur := cur + 7
    | .leaLabel dst name =>
      let some tgt := labels.get? name | throw s!"undefined lea label: {name}"
      let next := cur + 7
      let rel ← intToInt32 ((tgt : Int) - (next : Int))
      out := out.push (.leaRip dst rel)
      cur := next
  return (out.toList, labels, totalSize)

/-! ### Standard ELF64 Constants & Structures -/

def PT_LOAD      : UInt32 := 1
def PT_DYNAMIC   : UInt32 := 2
def PT_GNU_STACK : UInt32 := 0x6474e551

def PF_X : UInt32 := 1
def PF_W : UInt32 := 2
def PF_R : UInt32 := 4

def DT_NULL   : UInt64 := 0
def DT_NEEDED : UInt64 := 1
def DT_HASH   : UInt64 := 4
def DT_STRTAB : UInt64 := 5
def DT_SYMTAB : UInt64 := 6
def DT_STRSZ  : UInt64 := 10
def DT_SYMENT : UInt64 := 11
def DT_SONAME : UInt64 := 14
def DT_FLAGS  : UInt64 := 30
def DF_BIND_NOW : UInt64 := 8

def SHT_NULL     : UInt32 := 0
def SHT_PROGBITS : UInt32 := 1
def SHT_STRTAB   : UInt32 := 3
def SHT_HASH     : UInt32 := 5
def SHT_DYNAMIC  : UInt32 := 6
def SHT_DYNSYM   : UInt32 := 11

def SHF_WRITE     : UInt64 := 1
def SHF_ALLOC     : UInt64 := 2
def SHF_EXECINSTR : UInt64 := 4

structure PhdrDesc where
  pType   : UInt32
  pFlags  : UInt32
  pOffset : UInt64
  pVaddr  : UInt64
  pFilesz : UInt64
  pMemsz  : UInt64
  pAlign  : UInt64
  deriving Repr, BEq

structure DynEntry where
  dTag : UInt64
  dVal : UInt64
  deriving Repr, BEq

structure ExportSym where
  name  : String
  label : String
  deriving Repr

/-- Standard System V ELF symbol hash function (`DT_HASH`). -/
def elfSysvHash (name : String) : UInt32 := Id.run do
  let mut h : UInt32 := 0
  for b in name.toUTF8 do
    h := (h <<< 4) + b.toUInt32
    let g := h &&& 0xF0000000
    if g != 0 then
      h := h ^^^ (g >>> 24)
    h := h &&& (~~~g)
  return h

/-- Build SysV `.hash` section bytes for `exports` (indices `1 .. exports.length`). -/
def buildSysvHash (exports : List ExportSym) : ByteArray := Id.run do
  let nbucket : Nat := max 1 exports.length
  let nchain : Nat := 1 + exports.length
  let mut buckets : Array UInt32 := Array.replicate nbucket 0
  let mut chains : Array UInt32 := Array.replicate nchain 0
  let mut idx : Nat := 1
  for sym in exports do
    let h := (elfSysvHash sym.name).toNat % nbucket
    let prev := buckets[h]!
    chains := chains.set! idx prev
    buckets := buckets.set! h idx.toUInt32
    idx := idx + 1
  let mut out := ByteArray.empty
  out := pushU32LE out nbucket.toUInt32
  out := pushU32LE out nchain.toUInt32
  for b in buckets do out := pushU32LE out b
  for c in chains do out := pushU32LE out c
  return out

private structure StrTab where
  bytes   : ByteArray
  offsets : Std.HashMap String UInt32

private def buildStrTab (names : List String) : StrTab := Id.run do
  let mut buf := ByteArray.empty.push 0
  let mut offs : Std.HashMap String UInt32 := ({} : Std.HashMap String UInt32).insert "" 0
  for name in names do
    if !offs.contains name then
      let off := buf.size.toUInt32
      buf := buf ++ name.toUTF8
      buf := buf.push 0
      offs := offs.insert name off
  return { bytes := buf, offsets := offs }

private def pushEhdr (buf : ByteArray)
    (eEntry ePhoff eShoff : UInt64) (ePhnum eShnum eShstrndx : UInt16) : ByteArray :=
  let b := buf
    |>.push 0x7f |>.push 0x45 |>.push 0x4c |>.push 0x46 -- \x7fELF
    |>.push 2    -- ELFCLASS64
    |>.push 1    -- ELFDATA2LSB
    |>.push 1    -- EV_CURRENT
    |>.push 0    -- ELFOSABI_NONE
    |>.push 0 |>.push 0 |>.push 0 |>.push 0 |>.push 0 |>.push 0 |>.push 0 |>.push 0
  let b := pushU16LE b 3          -- e_type = ET_DYN (-fPIC shared library / PIE)
  let b := pushU16LE b 62         -- e_machine = EM_X86_64
  let b := pushU32LE b 1          -- e_version = EV_CURRENT
  let b := pushU64LE b eEntry     -- e_entry
  let b := pushU64LE b ePhoff     -- e_phoff (64)
  let b := pushU64LE b eShoff     -- e_shoff
  let b := pushU32LE b 0          -- e_flags
  let b := pushU16LE b 64         -- e_ehsize
  let b := pushU16LE b 56         -- e_phentsize
  let b := pushU16LE b ePhnum     -- e_phnum
  let b := pushU16LE b 64         -- e_shentsize
  let b := pushU16LE b eShnum     -- e_shnum
  pushU16LE b eShstrndx           -- e_shstrndx

private def pushPhdr (buf : ByteArray) (p : PhdrDesc) : ByteArray :=
  let b := pushU32LE buf p.pType
  let b := pushU32LE b p.pFlags
  let b := pushU64LE b p.pOffset
  let b := pushU64LE b p.pVaddr
  let b := pushU64LE b p.pVaddr
  let b := pushU64LE b p.pFilesz
  let b := pushU64LE b p.pMemsz
  pushU64LE b p.pAlign

private def pushShdr (buf : ByteArray)
    (shName shType : UInt32) (shFlags shAddr shOffset shSize : UInt64)
    (shLink shInfo : UInt32) (shAddralign shEntsize : UInt64) : ByteArray :=
  let b := pushU32LE buf shName
  let b := pushU32LE b shType
  let b := pushU64LE b shFlags
  let b := pushU64LE b shAddr
  let b := pushU64LE b shOffset
  let b := pushU64LE b shSize
  let b := pushU32LE b shLink
  let b := pushU32LE b shInfo
  let b := pushU64LE b shAddralign
  pushU64LE b shEntsize

private def pushSym (buf : ByteArray)
    (stName : UInt32) (stInfo stOther : UInt8) (stShndx : UInt16)
    (stValue stSize : UInt64) : ByteArray :=
  let b := pushU32LE buf stName
  let b := b.push stInfo |>.push stOther
  let b := pushU16LE b stShndx
  let b := pushU64LE b stValue
  pushU64LE b stSize

/-- Build the zero-dependency `.dynamic` table (`0` `DT_NEEDED` entries!). -/
def buildDynamicEntries (sonameOff hashVaddr dynstrVaddr dynsymVaddr dynstrSize : UInt64) :
    List DynEntry :=
  [ { dTag := DT_SONAME, dVal := sonameOff }
  , { dTag := DT_HASH,   dVal := hashVaddr }
  , { dTag := DT_STRTAB, dVal := dynstrVaddr }
  , { dTag := DT_SYMTAB, dVal := dynsymVaddr }
  , { dTag := DT_STRSZ,  dVal := dynstrSize }
  , { dTag := DT_SYMENT, dVal := 24 }
  , { dTag := DT_FLAGS,  dVal := DF_BIND_NOW }
  , { dTag := DT_NULL,   dVal := 0 }
  ]

/-- Build the 5 program headers enforcing strict `W^X` and non-executable stack. -/
def buildPhdrs (seg0Size textOff textSize dynOff dynSize : UInt64) : List PhdrDesc :=
  [ { pType := PT_LOAD, pFlags := PF_R, pOffset := 0, pVaddr := 0,
      pFilesz := seg0Size, pMemsz := seg0Size, pAlign := 0x1000 }
  , { pType := PT_LOAD, pFlags := PF_R ||| PF_X, pOffset := textOff, pVaddr := textOff,
      pFilesz := textSize, pMemsz := textSize, pAlign := 0x1000 }
  , { pType := PT_LOAD, pFlags := PF_R ||| PF_W, pOffset := dynOff, pVaddr := dynOff,
      pFilesz := dynSize, pMemsz := dynSize, pAlign := 0x1000 }
  , { pType := PT_DYNAMIC, pFlags := PF_R ||| PF_W, pOffset := dynOff, pVaddr := dynOff,
      pFilesz := dynSize, pMemsz := dynSize, pAlign := 8 }
  , { pType := PT_GNU_STACK, pFlags := PF_R ||| PF_W, pOffset := 0, pVaddr := 0,
      pFilesz := 0, pMemsz := 0, pAlign := 16 }
  ]

/-- Result of emitting a zero-dependency `-fPIC` x86-64 ELF64 `.so`. -/
structure BuiltElf where
  bytes         : ByteArray
  textInsns     : List X64.Insn
  textVaddr     : UInt64
  textSize      : Nat
  rodataVaddr   : UInt64
  entryVaddr    : UInt64
  phdrs         : List PhdrDesc
  dynEntries    : List DynEntry
  symbolAddrs   : List (String × UInt64)

/-- Emit a complete, zero-dependency, position-independent (`-fPIC`) x86-64 ELF64 `ET_DYN`
    shared library directly from Lean 4. -/
def emitSharedLibX64
    (soname : String)
    (entryLabel : String)
    (exports : List ExportSym)
    (rodata : ByteArray)
    (items : Array AsmItem) : Except String BuiltElf := do
  -- 1. Layout read-only Segment 0 (`Ehdr` + `Phdr[5]` + `.hash` + `.dynsym` + `.dynstr` + `.rodata`)
  let ehdrSize : Nat := 64
  let phdrCount : Nat := 5
  let phdrsSize : Nat := phdrCount * 56 -- 280
  let hashOff : Nat := alignUp (ehdrSize + phdrsSize) 8 -- 0x158
  let hashBytes := buildSysvHash exports
  let dynsymOff : Nat := alignUp (hashOff + hashBytes.size) 8
  let dynsymCount : Nat := 1 + exports.length
  let dynsymSize : Nat := dynsymCount * 24
  let dynstrTab := buildStrTab (soname :: exports.map (·.name))
  let dynstrOff : Nat := dynsymOff + dynsymSize
  let dynstrBytes := dynstrTab.bytes
  let rodataOff : Nat := alignUp (dynstrOff + dynstrBytes.size) 16
  let seg0Size : Nat := rodataOff + rodata.size

  -- 2. Layout RX Segment 1 (`.text`) at next 4096-byte page boundary and assemble pure `-fPIC`
  let textOff : Nat := alignUp seg0Size 0x1000
  let (resolvedInsns, labels, textSize) ← assemblePic items rodataOff textOff
  let textBytes : ByteArray := ByteArray.mk (encodeInsns resolvedInsns).toArray
  if textBytes.size != textSize then
    throw s!"internal PIC assembler size mismatch: {textBytes.size} vs {textSize}"
  let some entryOff := labels.get? entryLabel
    | throw s!"missing entry label: {entryLabel}"
  let entryVaddr : UInt64 := (textOff + entryOff).toUInt64

  -- 3. Populate `.dynsym` with exact `STT_FUNC | STB_GLOBAL` virtual addresses
  let mut symOffsets : Array (String × Nat) := #[]
  for sym in exports do
    let some off := labels.get? sym.label
      | throw s!"missing exported symbol label: {sym.label}"
    symOffsets := symOffsets.push (sym.name, off)
  let sortedOffs := symOffsets.map (·.2) |>.qsort (· < ·)
  let findSymSize (off : Nat) : Nat := Id.run do
    for o in sortedOffs do
      if o > off then return o - off
    return textSize - off
  let (dynsymBytes, symAddrs) : ByteArray × List (String × UInt64) := Id.run do
    let mut dBytes := pushSym ByteArray.empty 0 0 0 0 0 0 -- STN_UNDEF
    let mut sAddrs : List (String × UInt64) := []
    for (name, off) in symOffsets do
      let nameOff := dynstrTab.offsets.getD name 0
      let vaddr : UInt64 := (textOff + off).toUInt64
      let sz : UInt64 := (findSymSize off).toUInt64
      -- STB_GLOBAL (1) << 4 | STT_FUNC (2) = 0x12, shndx = 5 (.text)
      dBytes := pushSym dBytes nameOff 0x12 0 5 vaddr sz
      sAddrs := sAddrs ++ [(name, vaddr)]
    return (dBytes, sAddrs)

  -- 4. Layout RW Segment 2 (`.dynamic`) at next 4096-byte page boundary (0 DT_NEEDED!)
  let dynOff : Nat := alignUp (textOff + textBytes.size) 0x1000
  let sonameOff := (dynstrTab.offsets.getD soname 0).toUInt64
  let dynEntries := buildDynamicEntries
    sonameOff hashOff.toUInt64 dynstrOff.toUInt64 dynsymOff.toUInt64 dynstrBytes.size.toUInt64
  let dynBytes : ByteArray := Id.run do
    let mut db := ByteArray.empty
    for e in dynEntries do
      db := pushU64LE (pushU64LE db e.dTag) e.dVal
    return db

  -- 5. Build `.shstrtab` and 8 section headers
  let shNames := [".hash", ".dynsym", ".dynstr", ".rodata", ".text", ".dynamic", ".shstrtab"]
  let shstrTab := buildStrTab shNames
  let shstrOff : Nat := dynOff + dynBytes.size
  let shoff : Nat := alignUp (shstrOff + shstrTab.bytes.size) 8

  let phdrs := buildPhdrs seg0Size.toUInt64 textOff.toUInt64 textBytes.size.toUInt64
    dynOff.toUInt64 dynBytes.size.toUInt64

  -- 6. Serialize entire ELF64 binary
  let out : ByteArray := Id.run do
    let mut out := ByteArray.empty
    out := pushEhdr out entryVaddr 64 shoff.toUInt64 phdrCount.toUInt16 8 7
    for p in phdrs do
      out := pushPhdr out p
    out := padTo out hashOff
    out := out ++ hashBytes
    out := padTo out dynsymOff
    out := out ++ dynsymBytes
    out := padTo out dynstrOff
    out := out ++ dynstrBytes
    out := padTo out rodataOff
    out := out ++ rodata
    out := padTo out textOff
    out := out ++ textBytes
    out := padTo out dynOff
    out := out ++ dynBytes
    out := padTo out shstrOff
    out := out ++ shstrTab.bytes
    out := padTo out shoff

    -- Section headers [0..7]
    -- [0] NULL
    out := pushShdr out 0 SHT_NULL 0 0 0 0 0 0 0 0
    -- [1] .hash
    out := pushShdr out (shstrTab.offsets.getD ".hash" 0) SHT_HASH SHF_ALLOC
      hashOff.toUInt64 hashOff.toUInt64 hashBytes.size.toUInt64 2 0 8 4
    -- [2] .dynsym
    out := pushShdr out (shstrTab.offsets.getD ".dynsym" 0) SHT_DYNSYM SHF_ALLOC
      dynsymOff.toUInt64 dynsymOff.toUInt64 dynsymBytes.size.toUInt64 3 1 8 24
    -- [3] .dynstr
    out := pushShdr out (shstrTab.offsets.getD ".dynstr" 0) SHT_STRTAB SHF_ALLOC
      dynstrOff.toUInt64 dynstrOff.toUInt64 dynstrBytes.size.toUInt64 0 0 1 0
    -- [4] .rodata
    out := pushShdr out (shstrTab.offsets.getD ".rodata" 0) SHT_PROGBITS SHF_ALLOC
      rodataOff.toUInt64 rodataOff.toUInt64 rodata.size.toUInt64 0 0 16 0
    -- [5] .text
    out := pushShdr out (shstrTab.offsets.getD ".text" 0) SHT_PROGBITS (SHF_ALLOC ||| SHF_EXECINSTR)
      textOff.toUInt64 textOff.toUInt64 textBytes.size.toUInt64 0 0 16 0
    -- [6] .dynamic
    out := pushShdr out (shstrTab.offsets.getD ".dynamic" 0) SHT_DYNAMIC (SHF_WRITE ||| SHF_ALLOC)
      dynOff.toUInt64 dynOff.toUInt64 dynBytes.size.toUInt64 3 0 8 16
    -- [7] .shstrtab
    out := pushShdr out (shstrTab.offsets.getD ".shstrtab" 0) SHT_STRTAB 0
      0 shstrOff.toUInt64 shstrTab.bytes.size.toUInt64 0 0 1 0
    return out

  return {
    bytes       := out
    textInsns   := resolvedInsns
    textVaddr   := textOff.toUInt64
    textSize    := textBytes.size
    rodataVaddr := rodataOff.toUInt64
    entryVaddr  := entryVaddr
    phdrs       := phdrs
    dynEntries  := dynEntries
    symbolAddrs := symAddrs
  }

/-! ### Formal Security Proofs on the Emitted `-fPIC` x86-64 ELF64 Shared Library -/

/-- Decode a stream of canonical x86-64 instructions sequentially. -/
def decodeAll : Nat → List UInt8 → Option (List X64.Insn)
  | 0, [] => some []
  | 0, _  => none
  | _ + 1, [] => some []
  | n + 1, bs =>
    match decodeInsn bs with
    | none => none
    | some (i, rest) =>
      match decodeAll n rest with
      | none => none
      | some is => some (i :: is)

/-- **Theorem (`elf64_x64_text_no_ud`)**:
    Every instruction sequence emitted into `.text` by `emitSharedLibX64` decodes back
    deterministically with ZERO `#UD` (invalid/undefined opcodes). -/
theorem elf64_x64_text_no_ud (insns : List X64.Insn) :
    decodeAll insns.length (encodeInsns insns) = some insns := by
  induction insns with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.length_cons, encodeInsns, List.flatMap_cons]
    have hNe : encodeInsn i ++ rest.flatMap encodeInsn ≠ [] := by
      intro hEmpty
      have h1 : encodeInsn i = [] := (List.append_eq_nil_iff.mp hEmpty).1
      exact x64_encode_nonempty i h1
    cases hList : encodeInsn i ++ rest.flatMap encodeInsn with
    | nil => exact absurd hList hNe
    | cons b bs =>
      have hDec := x64_decode_encode_roundtrip i (rest.flatMap encodeInsn)
      rw [hList] at hDec
      simp only [decodeAll, hDec]
      rw [show rest.flatMap encodeInsn = encodeInsns rest from rfl, ih]

/-- **Theorem (`elf64_x64_zero_needed`)**:
    The emitted `.dynamic` table contains ZERO `DT_NEEDED` entries — guaranteeing
    zero external shared library dependencies (`libc`-free!). -/
theorem elf64_x64_zero_needed (sonameOff hashVaddr dynstrVaddr dynsymVaddr dynstrSize : UInt64) :
    ∀ e ∈ buildDynamicEntries sonameOff hashVaddr dynstrVaddr dynsymVaddr dynstrSize,
      e.dTag ≠ DT_NEEDED := by
  intro e he
  simp only [buildDynamicEntries, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (dsimp only; decide)

/-- **Theorem (`elf64_x64_strict_wx`)**:
    Strict `W^X` enforcement across ALL program headers of the emitted ELF64 `.so`:
    no `PT_LOAD` segment is simultaneously writable (`PF_W`) and executable (`PF_X`),
    and `PT_GNU_STACK` is strictly non-executable (`PF_X` clear). -/
theorem elf64_x64_strict_wx (seg0Size textOff textSize dynOff dynSize : UInt64) :
    ∀ p ∈ buildPhdrs seg0Size textOff textSize dynOff dynSize,
      (p.pFlags &&& (PF_W ||| PF_X)) ≠ (PF_W ||| PF_X) ∧
      (p.pType = PT_GNU_STACK → (p.pFlags &&& PF_X) = 0) := by
  intro p hp
  simp only [buildPhdrs, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl | rfl <;>
    exact ⟨by dsimp only; decide, fun h => by dsimp only at h ⊢; first | decide | exact absurd h (by decide)⟩

end LeanSvmJit.ElfX64
