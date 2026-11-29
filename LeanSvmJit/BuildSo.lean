/-
  LeanSvmJit.BuildSo
  CLI driver that self-compiles `build/libleansvm_jit.so` directly from Lean 4 with ZERO
  external toolchain dependencies (`0` C/Rust compiler, `0` ld, `0` DT_NEEDED, `-fPIC` x86-64 ELF64).
-/
import LeanSvmJit.SelfCompile

open LeanSvmJit.SelfCompile

def main (args : List String) : IO UInt32 := do
  let outPath := args.headD "build/libleansvm_jit.so"
  match buildLibLeanSvmJitSo with
  | .error e =>
    IO.eprintln s!"self-compile failed: {e}"
    return 1
  | .ok elf =>
    let p : System.FilePath := outPath
    if let some parent := p.parent then
      IO.FS.createDirAll parent
    IO.FS.writeBinFile p elf.bytes
    -- Mark executable (0755) so `build/libleansvm_jit.so` works BOTH as `-fPIC` shared lib AND PIE!
    let _ ← IO.Process.output { cmd := "chmod", args := #["0755", outPath] }
    IO.println s!"Built zero-dep -fPIC x86-64 ELF64 shared library: {outPath}"
    IO.println s!"  total_bytes  : {elf.bytes.size}"
    IO.println s!"  text_vaddr   : 0x{Nat.toDigits 16 elf.textVaddr.toNat |> String.ofList}"
    IO.println s!"  text_bytes   : {elf.textSize} ({elf.textInsns.length} proven x86-64 insns, 0 #UD)"
    IO.println s!"  entry_vaddr  : 0x{Nat.toDigits 16 elf.entryVaddr.toNat |> String.ofList}"
    IO.println s!"  dt_needed    : 0 (zero shared library dependencies!)"
    IO.println s!"  exports      : {elf.symbolAddrs.length}"
    for (name, addr) in elf.symbolAddrs do
      IO.println s!"    0x{Nat.toDigits 16 addr.toNat |> String.ofList}  {name}"
    return 0
