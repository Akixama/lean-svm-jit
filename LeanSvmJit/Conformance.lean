/-
  LeanSvmJit.Conformance
  CLI conformance oracle: parses an sBPF ELF `.so` (or built-in test suite),
  verifies it, compiles it via `compileProgram` (Eager) and `compileBasicBlock` (On-the-Fly),
  and emits exact hex x86-64 bytes for bit-for-bit Lean↔Rust conformance testing.
-/

import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem
import LeanSvmJit.X64
import LeanSvmJit.Jit
import LeanSvmJit.DirectMapJit

namespace LeanSvmJit.Conformance

open LeanSvmJit.Sbpf
open LeanSvmJit.Jit
open LeanSvmJit.DirectMapJit

def hexDigit (n : UInt8) : Char :=
  if n < 10 then Char.ofNat (48 + n.toNat)
  else Char.ofNat (87 + n.toNat)

def bytesToHex (bs : ByteArray) : String := Id.run do
  let mut s := ""
  for i in [0:bs.size] do
    let b := bs.get! i
    s := s.push (hexDigit (b >>> 4))
    s := s.push (hexDigit (b &&& 0x0F))
  return s

/-- FNV-1a 64-bit digest (fast, zero-dep byte fingerprint). -/
def fnv1a64 (bs : ByteArray) : UInt64 := Id.run do
  let mut h : UInt64 := 0xcbf29ce484222325
  for i in [0:bs.size] do
    h := (h ^^^ (bs.get! i).toUInt64) * 0x100000001b3
  return h

def u64ToHex (v : UInt64) : String := Id.run do
  let mut s := ""
  for i in [0:16] do
    let sh : UInt64 := ((15 - i) * 4).toUInt64
    let nib : UInt8 := ((v >>> sh) &&& 0xF).toUInt8
    s := s.push (hexDigit nib)
  return s

def dumpElfFile (path : String) (dumpFullHex : Bool) : IO UInt32 := do
  let bytes ← IO.FS.readBinFile path
  match parseElf bytes with
  | .error e =>
    IO.eprintln s!"parseElf error: {repr e}"
    return 1
  | .ok elf =>
    match verifyProgram elf.version elf.text elf.entryPc with
    | .error e =>
      IO.eprintln s!"verifyProgram error: {repr e}"
      return 2
    | .ok prog =>
      let eager := compileProgram prog
      let entryBlk := match prog.pcToBlock[prog.entryPc]! with
        | some bi => prog.blocks[bi]!
        | none => prog.blocks[0]!
      let otf := compileBasicBlock prog entryBlk
      IO.println s!"file={path}"
      IO.println s!"version={repr elf.version} slots={prog.numSlots} blocks={prog.blocks.size} entryPc={prog.entryPc}"
      IO.println s!"eager_bytes={eager.bytes.size} eager_fnv={u64ToHex (fnv1a64 eager.bytes)}"
      IO.println s!"otf_entry_bytes={otf.bytes.size} otf_entry_fnv={u64ToHex (fnv1a64 otf.bytes)}"
      if dumpFullHex then
        IO.println s!"eager_hex={bytesToHex eager.bytes}"
        IO.println s!"otf_entry_hex={bytesToHex otf.bytes}"
      return 0

def runRawHex (verStr : String) (hexText : String) : IO UInt32 := do
  let ver : Version := match verStr with
    | "v0" => .v0 | "v1" => .v1 | "v2" => .v2 | _ => .v3
  let parseNibble (c : Char) : Option UInt8 :=
    if '0' ≤ c && c ≤ '9' then some (c.toNat - 48).toUInt8
    else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 87).toUInt8
    else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 55).toUInt8
    else none
  let chars := hexText.toList.filter (fun c => !c.isWhitespace)
  if chars.length % 2 != 0 then
    IO.eprintln "odd hex length"
    return 1
  let mut bs := ByteArray.emptyWithCapacity (chars.length / 2)
  let rec go : List Char → ByteArray → Option ByteArray
    | a :: b :: rest, acc =>
      match parseNibble a, parseNibble b with
      | some ha, some hb => go rest (acc.push ((ha <<< 4) ||| hb))
      | _, _ => none
    | [], acc => some acc
    | _, _ => none
  match go chars bs with
  | none => IO.eprintln "invalid hex"; return 1
  | some text =>
    match verifyProgram ver text 0 with
    | .error e => IO.eprintln s!"verify error: {repr e}"; return 2
    | .ok prog =>
      let eager := compileProgram prog
      let otf := compileBasicBlock prog prog.blocks[0]!
      IO.println s!"eager_hex={bytesToHex eager.bytes}"
      IO.println s!"otf_hex={bytesToHex otf.bytes}"
      return 0

def dumpDirectMapHelpers : IO UInt32 := do
  let cases : List (String × List X64.Insn) := [
    ("mem_ld_1", emitMemResolveHelper .b1 false 0),
    ("mem_ld_2", emitMemResolveHelper .b2 false 0),
    ("mem_ld_4", emitMemResolveHelper .b4 false 0),
    ("mem_ld_8", emitMemResolveHelper .b8 false 0),
    ("mem_st_1", emitMemResolveHelper .b1 true 0),
    ("mem_st_2", emitMemResolveHelper .b2 true 0),
    ("mem_st_4", emitMemResolveHelper .b4 true 0),
    ("mem_st_8", emitMemResolveHelper .b8 true 0),
    ("loop_resolve_region", emitLoopResolveRegionHelper)
  ]
  for (name, insns) in cases do
    let bs := ByteArray.mk (X64.encodeInsns insns).toArray
    IO.println s!"{name}={bytesToHex bs}"
  return 0

end LeanSvmJit.Conformance

def main (args : List String) : IO UInt32 :=
  match args with
  | ["--elf", path] => LeanSvmJit.Conformance.dumpElfFile path false
  | ["--elf-hex", path] => LeanSvmJit.Conformance.dumpElfFile path true
  | ["--raw", ver, hex] => LeanSvmJit.Conformance.runRawHex ver hex
  | ["--direct-map-helpers"] => LeanSvmJit.Conformance.dumpDirectMapHelpers
  | _ => do
    IO.println "Usage: lean-svm-jit-conformance [--elf <path.so> | --elf-hex <path.so> | --raw <v0|v1|v2|v3> <hex> | --direct-map-helpers]"
    return 0
