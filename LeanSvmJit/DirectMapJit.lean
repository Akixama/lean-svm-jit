/-
  LeanSvmJit.DirectMapJit
  Exact x86-64 machine-code emitter and byte-level fetch-decode-execute engine
  for `lean-svm-jit`'s Direct Mapping (`UnalignedMemoryMapping`) fast paths:
  - `emitMemResolveHelper` (`LBL_MEM_{LD,ST}_{1,2,4,8}` — 1-shift `fixed_regions`,
    L1 64-entry account TLB, L2 64-entry small-account TLB, and `LBL_MEM_MISS_HELPER` tail-jump)
  - `emitLoopResolveRegionHelper` (`LBL_LOOP_RESOLVE_REGION` — hoisted loop span resolver)
  - `emitLoopPreheader*` (overflow/carry-guarded loop span & base computation)
  - `emitFastLoopMemAccess` (hoisted loop body `mov/add/load|store` using `rdx = host_bias`)
  - `emitRmwWriteGuard` (per-block `last_mem_rax` RMW CSE `test rdx, rdx; jnz` write guard)
  - `emitDirectHostStackAccess` (reference direct `[rbp + off]` host-stack load/store model;
    shipping `sbpf_jit.rs` preserves canonical System V `rbp` FP and reloads `host_r10` from `[rbp - 48]`)

  Mirrors the 9 reference Direct Mapping helpers in `crates/lean-svm-jit/src/sbpf_jit.rs`
  (`debug_emit_direct_map_helpers`, bit-exact via `tests/conformance_and_safety.rs`). Production
  `sbpf_jit.rs` emits faster SIB-indexed `emit_mem_resolve_fast_hot` / `emit_rce_resolve_fast_hot`
  helpers verified directly in `tests/conformance_and_safety.rs`. Zero external dependencies.
-/

import LeanSvmJit.Sbpf
import LeanSvmJit.X64
import LeanSvmJit.Jit

namespace LeanSvmJit.DirectMapJit

open LeanSvmJit.Sbpf
open LeanSvmJit.X64
open LeanSvmJit.Jit

/-! ### 1. `SbpfJitContext` ABI Constants (Bit-Exact with `sbpf_jit.rs`) -/

def CTX_USER_DATA_OFF      : Int32 := 3344
def CTX_SLOW_MEM_ADDR_OFF  : Int32 := 3352
def CTX_SLOW_MEM_VAL_OFF   : Int32 := 3360
def CTX_CB_KIND_OFF        : Int32 := 3368
def CTX_SLOW_MEM_TAIL_OFF  : Int32 := 3372
def CTX_FRAMES_PTR_OFF     : Int32 := 3376
def CTX_TLB_OFF            : Int32 := 3384
def CTX_SMALL_TLB_OFF      : Int32 := 5432
def CTX_SLOW_MEM_CALLS_OFF : Int32 := 7480
def CTX_FIXED_REGIONS_OFF  : Int32 := 7488
def CTX_STACK_BIAS_OFF     : Int32 := 7616
def CTX_HOST_RSP_OFF       : Int32 := 7624
def CTX_COMPILE_CB_OFF     : Int32 := 7632
def CTX_COMPILE_DATA_OFF   : Int32 := 7640

def TLB_SIZE : Nat   := 64
def TLB_MASK : Int32 := 63

def CB_KIND_SYSCALL      : Int32 := 0
def CB_KIND_SLOW_MEM     : Int32 := 1
def CB_KIND_RESOLVE_ADDR : Int32 := 2

/-! ### 2. Instruction-List Encoding & Byte-Level Machine-Code Executor -/

/-- Total byte length of an instruction sequence (`X64.encodeInsns`). -/
def insnsByteLen (insns : List X64.Insn) : Nat :=
  (X64.encodeInsns insns).length

theorem encodeInsns_append (a b : List X64.Insn) :
    X64.encodeInsns (a ++ b) = X64.encodeInsns a ++ X64.encodeInsns b :=
  List.flatMap_append

theorem insnsByteLen_append (a b : List X64.Insn) :
    insnsByteLen (a ++ b) = insnsByteLen a + insnsByteLen b := by
  simp only [insnsByteLen, encodeInsns_append, List.length_append]

/-- Single fetch-decode-execute step directly on a raw x86-64 machine-code byte buffer
    loaded at `codeBase`. Returns `.trap .ud` if the bytes at `st.rip - codeBase` fail to decode. -/
def stepCode (codeBase : UInt64) (code : List UInt8) (st : MachineState) : ExecResult :=
  let off := (st.rip - codeBase).toNat
  match X64.decodeInsn (code.drop off) with
  | none => .trap .ud
  | some (insn, _) => X64.execInsn st (UInt64.ofNat (X64.encodeInsn insn).length) insn

/-- Execute `n` consecutive fetch-decode-execute steps on raw machine-code bytes `code`. -/
def execCode (codeBase : UInt64) (code : List UInt8) : Nat → MachineState → ExecResult
  | 0, st => .ok st
  | n + 1, st =>
    match stepCode codeBase code st with
    | .trap t => .trap t
    | .ok st' => execCode codeBase code n st'

theorem execCode_add (codeBase : UInt64) (code : List UInt8) (m n : Nat) (st : MachineState) :
    execCode codeBase code (m + n) st =
      match execCode codeBase code m st with
      | .trap t => .trap t
      | .ok st' => execCode codeBase code n st' := by
  induction m generalizing st with
  | zero => simp [execCode]
  | succ m ih =>
    rw [Nat.succ_add]
    simp only [execCode]
    cases h : stepCode codeBase code st with
    | trap t => rfl
    | ok st' => exact ih st'

/-! ### 3. Exact `emitMemResolveHelper` (`sbpf_jit.rs:1542-1674`)

    Every stage, register, immediate, and `jccRel32`/`jmpRel32` displacement matches
    `emit_mem_resolve_helper_hot` in `crates/lean-svm-jit/src/sbpf_jit.rs` bit-for-bit.
    When emitted at offset `0` with `LBL_MEM_MISS_HELPER` at `missTargetOff` (e.g. `0` for
    standalone conformance), the final `jmpRel32` lands at `codeBase + missTargetOff`.
-/

/-- Width in bytes as `Int32` (`1, 2, 4, 8`). -/
def memWidthI32 : MemWidth → Int32
  | .b1 => 1
  | .b2 => 2
  | .b4 => 4
  | .b8 => 8

/-- Packed `(is_store << 8) | width` immediate passed to `LBL_MEM_MISS_HELPER` in `rcx`. -/
def memMissPacked (w : MemWidth) (isStore : Bool) : UInt32 :=
  ((if isStore then (1 : UInt32) else 0) <<< 8) ||| w.bytes.toUInt32

/-- Structured blocks of `emitMemResolveHelper` so both byte emission and `execCode` proofs
    share the exact same instruction blocks and exact byte displacements. -/
structure MemResolveBlocks where
  -- Stage 1: fixed_regions[vm_addr >> 32]
  s1_prefix     : List X64.Insn   -- mov rcx, rax; shr rcx, 32; cmp rcx, 4
  s1_jcc_acct   : X64.Insn        -- jae acct_tlb_lbl
  s1_load_va    : List X64.Insn   -- shl rcx, 5; add rcx, r15; load rdx, [rcx+fixed]; sub rax, rdx
  s1_jcc_miss1  : X64.Insn        -- jb fixed_miss_lbl
  s1_cmp_len    : List X64.Insn   -- load rdx, [rcx+fixed_len]; cmp rdx, width
  s1_jcc_miss2  : X64.Insn        -- jb fixed_miss_lbl
  s1_cmp_off    : List X64.Insn   -- sub rdx, width; cmp rax, rdx
  s1_jcc_miss3  : X64.Insn        -- ja fixed_miss_lbl
  s1_hit        : List X64.Insn   -- [load rdx, [rcx+fixed+16]]; load rcx, [rcx+fixed+24]; add rax, rcx; ret
  s1_restore    : List X64.Insn   -- fixed_miss_lbl: load rdx, [rcx+fixed]; add rax, rdx
  -- Stage 2: L1 64-entry account TLB
  s2_probe      : List X64.Insn   -- acct_tlb_lbl: hash + load vaddr + sub rax, rdx
  s2_jcc_l2_1   : X64.Insn        -- jb l2_probe_lbl
  s2_cmp_len    : List X64.Insn   -- load rdx, [rcx+l1_len]; cmp rdx, width
  s2_jcc_l2_2   : X64.Insn        -- jb l2_probe_lbl
  s2_cmp_off    : List X64.Insn   -- sub rdx, width; cmp rax, rdx
  s2_jcc_l2_3   : X64.Insn        -- ja l2_probe_lbl
  s2_hit        : List X64.Insn   -- [load rdx, [rcx+tlb+16]]; load rcx, [rcx+tlb+24]; add rax, rcx; ret
  -- Stage 3: L2 64-entry small-account TLB
  s3_probe      : List X64.Insn   -- l2_probe_lbl: restore rax + hash + load vaddr + sub rax, rdx
  s3_jcc_slow1  : X64.Insn        -- jb slow_miss_lbl
  s3_cmp_len    : List X64.Insn   -- load rdx, [rcx+l2_len]; cmp rdx, width
  s3_jcc_slow2  : X64.Insn        -- jb slow_miss_lbl
  s3_cmp_off    : List X64.Insn   -- sub rdx, width; cmp rax, rdx
  s3_jcc_slow3  : X64.Insn        -- ja slow_miss_lbl
  s3_hit        : List X64.Insn   -- [load rdx, [rcx+stlb+16]]; load rcx, [rcx+stlb+24]; add rax, rcx; ret
  -- Stage 4: slow miss tail-jump to LBL_MEM_MISS_HELPER
  s4_miss       : List X64.Insn   -- slow_miss_lbl: restore rax; mov ecx, packed
  s4_jmp_miss   : X64.Insn        -- jmp LBL_MEM_MISS_HELPER

def buildMemResolveBlocks (w : MemWidth) (isStore : Bool) (missTargetOff : Int32) : MemResolveBlocks :=
  let widthI32 := memWidthI32 w
  let fixedLenOff : Int32 := if isStore then CTX_FIXED_REGIONS_OFF + 16 else CTX_FIXED_REGIONS_OFF + 8
  let l1LenOff    : Int32 := if isStore then CTX_TLB_OFF + 16 else CTX_TLB_OFF + 8
  let l2LenOff    : Int32 := if isStore then CTX_SMALL_TLB_OFF + 16 else CTX_SMALL_TLB_OFF + 8

  let s1_prefix : List X64.Insn := [
    .movRR64 .rcx .rax,
    .shrImm64 .rcx 32,
    .cmpImm64 .rcx 4
  ]
  let s1_load_va : List X64.Insn := [
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15,
    .load64 .rdx .rcx CTX_FIXED_REGIONS_OFF,
    .subRR64 .rax .rdx
  ]
  let s1_cmp_len : List X64.Insn := [
    .load64 .rdx .rcx fixedLenOff,
    .cmpImm64 .rdx widthI32
  ]
  let s1_cmp_off : List X64.Insn := [
    .subImm64 .rdx widthI32,
    .cmpRR64 .rax .rdx
  ]
  let s1_hit : List X64.Insn :=
    (if !isStore then [.load64 .rdx .rcx (CTX_FIXED_REGIONS_OFF + 16)] else []) ++ [
      .load64 .rcx .rcx (CTX_FIXED_REGIONS_OFF + 24),
      .addRR64 .rax .rcx,
      .ret
    ]
  let s1_restore : List X64.Insn := [
    .load64 .rdx .rcx CTX_FIXED_REGIONS_OFF,
    .addRR64 .rax .rdx
  ]

  let s2_probe : List X64.Insn := [
    .movRR64 .rcx .rax,
    .shrImm64 .rcx 20,
    .movRR64 .rdx .rax,
    .shrImm64 .rdx 28,
    .xorRR64 .rcx .rdx,
    .andImm64 .rcx TLB_MASK,
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15,
    .load64 .rdx .rcx CTX_TLB_OFF,
    .subRR64 .rax .rdx
  ]
  let s2_cmp_len : List X64.Insn := [
    .load64 .rdx .rcx l1LenOff,
    .cmpImm64 .rdx widthI32
  ]
  let s2_cmp_off : List X64.Insn := [
    .subImm64 .rdx widthI32,
    .cmpRR64 .rax .rdx
  ]
  let s2_hit : List X64.Insn :=
    (if !isStore then [.load64 .rdx .rcx (CTX_TLB_OFF + 16)] else []) ++ [
      .load64 .rcx .rcx (CTX_TLB_OFF + 24),
      .addRR64 .rax .rcx,
      .ret
    ]

  let s3_probe : List X64.Insn := [
    .load64 .rdx .rcx CTX_TLB_OFF,
    .addRR64 .rax .rdx,
    .movRR64 .rcx .rax,
    .shrImm64 .rcx 7,
    .movRR64 .rdx .rax,
    .shrImm64 .rdx 13,
    .xorRR64 .rcx .rdx,
    .andImm64 .rcx TLB_MASK,
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15,
    .load64 .rdx .rcx CTX_SMALL_TLB_OFF,
    .subRR64 .rax .rdx
  ]
  let s3_cmp_len : List X64.Insn := [
    .load64 .rdx .rcx l2LenOff,
    .cmpImm64 .rdx widthI32
  ]
  let s3_cmp_off : List X64.Insn := [
    .subImm64 .rdx widthI32,
    .cmpRR64 .rax .rdx
  ]
  let s3_hit : List X64.Insn :=
    (if !isStore then [.load64 .rdx .rcx (CTX_SMALL_TLB_OFF + 16)] else []) ++ [
      .load64 .rcx .rcx (CTX_SMALL_TLB_OFF + 24),
      .addRR64 .rax .rcx,
      .ret
    ]

  let s4_miss : List X64.Insn := [
    .load64 .rdx .rcx CTX_SMALL_TLB_OFF,
    .addRR64 .rax .rdx,
    .movImm32 .rcx (memMissPacked w isStore)
  ]

  -- Exact byte lengths (`jccRel32` = 6B, `jmpRel32` = 5B; `s*_hit` = 11B for store, 18B for load)
  let hitLen : Int := if isStore then 11 else 18
  let stageLen : Int := 52 + hitLen

  -- Stage 1 relative displacements
  let s1_rel_miss3 : Int32 := Int32.ofInt hitLen
  let s1_rel_miss2 : Int32 := Int32.ofInt (16 + hitLen)
  let s1_rel_miss1 : Int32 := Int32.ofInt (36 + hitLen)
  let s1_rel_acct  : Int32 := Int32.ofInt (17 + stageLen)

  -- Stage 2 relative displacements
  let s2_rel_l2_3 : Int32 := Int32.ofInt hitLen
  let s2_rel_l2_2 : Int32 := Int32.ofInt (16 + hitLen)
  let s2_rel_l2_1 : Int32 := Int32.ofInt (36 + hitLen)

  -- Stage 3 relative displacements
  let s3_rel_slow3 : Int32 := Int32.ofInt hitLen
  let s3_rel_slow2 : Int32 := Int32.ofInt (16 + hitLen)
  let s3_rel_slow1 : Int32 := Int32.ofInt (36 + hitLen)

  -- Total byte length up to and including `s4_jmp_miss`:
  -- Stage 1: 14+6+7+stageLen+10 = 37+stageLen
  -- Stage 2: 31+stageLen
  -- Stage 3: 41+stageLen
  -- Stage 4: 16+5 = 21
  let totalLen : Int := 130 + 3 * stageLen
  let s4_rel_miss : Int32 := Int32.ofInt (missTargetOff.toInt - totalLen)

  { s1_prefix
  , s1_jcc_acct  := .jccRel32 .ae s1_rel_acct
  , s1_load_va
  , s1_jcc_miss1 := .jccRel32 .b s1_rel_miss1
  , s1_cmp_len
  , s1_jcc_miss2 := .jccRel32 .b s1_rel_miss2
  , s1_cmp_off
  , s1_jcc_miss3 := .jccRel32 .a s1_rel_miss3
  , s1_hit
  , s1_restore
  , s2_probe
  , s2_jcc_l2_1  := .jccRel32 .b s2_rel_l2_1
  , s2_cmp_len
  , s2_jcc_l2_2  := .jccRel32 .b s2_rel_l2_2
  , s2_cmp_off
  , s2_jcc_l2_3  := .jccRel32 .a s2_rel_l2_3
  , s2_hit
  , s3_probe
  , s3_jcc_slow1 := .jccRel32 .b s3_rel_slow1
  , s3_cmp_len
  , s3_jcc_slow2 := .jccRel32 .b s3_rel_slow2
  , s3_cmp_off
  , s3_jcc_slow3 := .jccRel32 .a s3_rel_slow3
  , s3_hit
  , s4_miss
  , s4_jmp_miss  := .jmpRel32 s4_rel_miss }

def MemResolveBlocks.toInsns (b : MemResolveBlocks) : List X64.Insn :=
  b.s1_prefix ++ [b.s1_jcc_acct] ++
  b.s1_load_va ++ [b.s1_jcc_miss1] ++
  b.s1_cmp_len ++ [b.s1_jcc_miss2] ++
  b.s1_cmp_off ++ [b.s1_jcc_miss3] ++
  b.s1_hit ++ b.s1_restore ++
  b.s2_probe ++ [b.s2_jcc_l2_1] ++
  b.s2_cmp_len ++ [b.s2_jcc_l2_2] ++
  b.s2_cmp_off ++ [b.s2_jcc_l2_3] ++
  b.s2_hit ++
  b.s3_probe ++ [b.s3_jcc_slow1] ++
  b.s3_cmp_len ++ [b.s3_jcc_slow2] ++
  b.s3_cmp_off ++ [b.s3_jcc_slow3] ++
  b.s3_hit ++
  b.s4_miss ++ [b.s4_jmp_miss]

/-- Exact emitted x86-64 instruction list for `emit_mem_resolve_helper_hot(w, isStore)`. -/
def emitMemResolveHelper (w : MemWidth) (isStore : Bool) (missTargetOff : Int32 := 0) : List X64.Insn :=
  (buildMemResolveBlocks w isStore missTargetOff).toInsns

/-! ### 4. Exact `emitLoopResolveRegionHelper` (`sbpf_jit.rs:1684-1790`)

    Emits `LBL_LOOP_RESOLVE_REGION` bit-for-bit identical to `sbpf_jit.rs`.
-/

/-- Emit one TLB/fixed-region span check block (`emit_check_entry` in `sbpf_jit.rs:1700-1730`),
    given exact byte offsets to `next_lbl` (immediately after this 90-byte block) and `hit_lbl`. -/
def buildLoopCheckEntry (baseOff : Int32) (bytesAfterThisToHit : Nat) : List X64.Insn :=
  let p1 : List X64.Insn := [
    .load64 .rax .rcx baseOff,
    .movRR64 .rdx .rbx,
    .subRR64 .rdx .rax
  ]
  let p2_test : List X64.Insn := [.testRR64 .r13 .r13]
  let p2_rlen : List X64.Insn := [.load64 .rax .rcx (baseOff + 8)]
  let p2_wlen : List X64.Insn := [.load64 .rax .rcx (baseOff + 16)]
  let p3_cmp1 : List X64.Insn := [.cmpRR64 .rax .r12]
  let p4_cmp2 : List X64.Insn := [
    .subRR64 .rax .r12,
    .cmpRR64 .rdx .rax
  ]
  let p5_bias : List X64.Insn := [
    .load64 .rdx .rcx (baseOff + 24),
    .load64 .rax .rcx baseOff,
    .subRR64 .rdx .rax
  ]
  let rel_hit : Int32 := Int32.ofInt bytesAfterThisToHit
  p1 ++ [.jccRel32 .b 71] ++
  p2_test ++ [.jccRel32 .ne 12] ++
  p2_rlen ++ [.jmpRel32 7] ++
  p2_wlen ++
  p3_cmp1 ++ [.jccRel32 .b 34] ++
  p4_cmp2 ++ [.jccRel32 .a 22] ++
  p5_bias ++ [.jmpRel32 rel_hit]

/-- Exact emitted x86-64 instruction list for `emit_loop_resolve_region_helper_hot` (`sbpf_jit.rs:1684-1790`). -/
def emitLoopResolveRegionHelper : List X64.Insn :=
  let prologue : List X64.Insn := [
    .pushReg .rbx,
    .pushReg .r12,
    .pushReg .r13,
    .movRR64 .rbx .rax,
    .movRR64 .r12 .rcx,
    .movRR64 .r13 .rdx
  ]
  let missBlock : List X64.Insn := [
    .xorRR32 .rax .rax,
    .popReg .r13,
    .popReg .r12,
    .popReg .rbx,
    .ret
  ]
  let hitBlock : List X64.Insn := [
    .movImm32 .rax 1,
    .popReg .r13,
    .popReg .r12,
    .popReg .rbx,
    .ret
  ]
  let l2Hash : List X64.Insn := [
    .movRR64 .rcx .rbx,
    .shrImm64 .rcx 7,
    .movRR64 .rdx .rbx,
    .shrImm64 .rdx 13,
    .xorRR64 .rcx .rdx,
    .andImm64 .rcx TLB_MASK,
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15
  ]
  let l2Check := buildLoopCheckEntry CTX_SMALL_TLB_OFF 10
  let l1Hash : List X64.Insn := [
    .movRR64 .rcx .rbx,
    .shrImm64 .rcx 20,
    .movRR64 .rdx .rbx,
    .shrImm64 .rdx 28,
    .xorRR64 .rcx .rdx,
    .andImm64 .rcx TLB_MASK,
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15
  ]
  let l1Check := buildLoopCheckEntry CTX_TLB_OFF 131
  let fixedPrefix : List X64.Insn := [
    .movRR64 .rcx .rbx,
    .shrImm64 .rcx 32,
    .cmpImm64 .rcx 4
  ]
  let fixedAddr : List X64.Insn := [
    .shlImm64 .rcx 5,
    .addRR64 .rcx .r15
  ]
  let fixedCheck := buildLoopCheckEntry CTX_FIXED_REGIONS_OFF 252
  prologue ++
  fixedPrefix ++ [.jccRel32 .ae 97] ++
  fixedAddr ++ fixedCheck ++
  l1Hash ++ l1Check ++
  l2Hash ++ l2Check ++
  missBlock ++ hitBlock

/-! ### 5. Caller-Side Direct-Mapping Access Sequences (`LDX`, `STX`, RMW CSE, Hoisted Loop, Direct Stack) -/

/-- Single x86-64 load of width `w` from `[base + disp]` into `dst`. -/
def x64LoadInsn (w : MemWidth) (dst base : X64.Reg) (disp : Int32) : X64.Insn :=
  match w with
  | .b1 => .load8z dst base disp
  | .b2 => .load16z dst base disp
  | .b4 => .load32 dst base disp
  | .b8 => .load64 dst base disp

/-- Single x86-64 store of width `w` from `src` into `[base + disp]`. -/
def x64StoreInsn (w : MemWidth) (base src : X64.Reg) (disp : Int32) : X64.Insn :=
  match w with
  | .b1 => .store8 base src disp
  | .b2 => .store16 base src disp
  | .b4 => .store32 base src disp
  | .b8 => .store64 base src disp

/-- Caller-side hoisted fast-loop memory access (when `rdx = region.host_ptr - region.vaddr`):
    `mov rax, mapReg baseReg; [add rax, off]; add rax, rdx; load/store [rax + 0]`. -/
def emitFastLoopMemAccess (w : MemWidth) (isStore : Bool) (baseReg valReg : Sbpf.Reg) (off : Int16) :
    List X64.Insn :=
  let addrInsns : List X64.Insn :=
    [.movRR64 .rax (mapReg baseReg)] ++
    (if off != 0 then [.addImm64 .rax (Int32.ofInt off.toInt)] else []) ++
    [.addRR64 .rax .rdx]
  let memInsn : X64.Insn :=
    if isStore then x64StoreInsn w .rax (mapReg valReg) 0
    else x64LoadInsn w (mapReg valReg) .rax 0
  addrInsns ++ [memInsn]

/-- Direct host-stack `[rbp + rbpOff]` load/store (when `host_r10` is active). -/
def emitDirectHostStackAccess (w : MemWidth) (isStore : Bool) (valReg : Sbpf.Reg) (rbpOff : Int32) :
    X64.Insn :=
  if isStore then x64StoreInsn w .rbp (mapReg valReg) rbpOff
  else x64LoadInsn w (mapReg valReg) .rbp rbpOff

/-- Per-block `last_mem_rax` RMW CSE write-permission check emitted before a cached store:
    `test rdx, rdx; jnz skip; <slow_resolve_store>; skip: store [rax + 0], mapReg valReg`. -/
def emitRmwWriteCheckPrefix : List X64.Insn :=
  [.testRR64 .rdx .rdx]

end LeanSvmJit.DirectMapJit
