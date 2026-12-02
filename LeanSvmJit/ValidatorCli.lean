/-
  LeanSvmJit.ValidatorCli
  =======================

  Zero-dependency CLI executable (`lean-jit-validate`) wrapping the kernel-verified
  Translation Validator (`LeanSvmJit.TranslationValidator`).

  Usage:
    lean-jit-validate <artifact-file>
    lean-jit-validate --stdin

  Exit codes:
    0 : PASS (prints machine-readable `OK mode=... version=... blocks=... insns=... pure_alu=... semantic_verified=... coverage=...%`)
    1 : FAIL (prints specific error tag e.g. `ERR_HEADER_BOUNDS`, `ERR_HEADER_CU`,
              `ERR_X64_DECODE`, `ERR_UNRESOLVED_FIXUP`, `ERR_RBP_CLOBBER`,
              `ERR_V3_RETURN_CLASSIFICATION`, `ERR_CFG_FALLTHROUGH`, `ERR_CFG_TARGET`,
              `ERR_SEMANTIC_BLOCK`)
    2 : Usage / IO error
-/

import LeanSvmJit.TranslationValidator

open LeanSvmJit.TranslationValidator

def runValidateText (content : String) (strict : Bool := false) : IO UInt32 := do
  match parseArtifact content with
  | .error e =>
    IO.eprintln e
    return 1
  | .ok art =>
    let res := if strict then validateArtifactStrict art else validateArtifact art
    match res with
    | .error e =>
      IO.eprintln e
      return 1
    | .ok rep =>
      let aluPct : Nat :=
        if rep.pureAluBlocks == 0 then 100
        else (rep.semanticVerifiedBlocks * 100) / rep.pureAluBlocks
      let totalPct : Nat :=
        if rep.blocksTotal == 0 then 100
        else (rep.anyTierVerifiedBlocks * 100) / rep.blocksTotal
      IO.println s!"OK mode={rep.mode} version={rep.version} blocks={rep.blocksTotal} insns={rep.insnsTotal} pure_alu={rep.semanticVerifiedBlocks}/{rep.pureAluBlocks}({aluPct}%) t1_mem_br={rep.tier1MemBranchVerified}/{rep.tier1MemBranchEligible} t2_rce={rep.tier2RceVerified}/{rep.tier2RceBlocks} t2_leaf={rep.tier2PureLeafVerified}/{rep.tier2PureLeafBlocks} t3_loops={rep.tier3LoopsVerified}/{rep.tier3LoopsTotal} t3_bytecopy={rep.tier3ByteCopyVerified} divmod={rep.divModVerifiedBlocks} calls={rep.callVerifiedBlocks} syscalls={rep.syscallVerifiedBlocks} callx={rep.callRegVerifiedBlocks} exits={rep.exitVerifiedBlocks} total_semantic={rep.anyTierVerifiedBlocks}/{rep.blocksTotal}({totalPct}%) struct_only={rep.structurallyOnlyBlocks}"
      return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--stdin"] =>
    let stdin ← IO.getStdin
    let content ← stdin.readToEnd
    runValidateText content false
  | ["--strict", "--stdin"] | ["--stdin", "--strict"] =>
    let stdin ← IO.getStdin
    let content ← stdin.readToEnd
    runValidateText content true
  | ["--strict", path] | [path, "--strict"] =>
    try
      let content ← IO.FS.readFile path
      runValidateText content true
    catch e =>
      IO.eprintln s!"ERR_IO: {e}"
      return 2
  | [path] =>
    try
      let content ← IO.FS.readFile path
      runValidateText content false
    catch e =>
      IO.eprintln s!"ERR_IO: {e}"
      return 2
  | _ =>
    IO.eprintln "Usage: lean-jit-validate [--strict] (<artifact-file> | --stdin)"
    return 2
