# lean-svm-jit

A **zero-dependency Solana sBPF (v0..v3) → native x86-64 JIT compiler** and **drop-in `LiteSVM` / validator runtime**, backed by **Lean 4 formal verification** (`0 sorry`, `0` custom axioms, `0` external Lean dependencies) of its reference x86-64 codec, core instruction lowering, reference Direct Mapping helpers, and abstract runtime/boundary models — plus a **standalone `-fPIC` x86-64 ELF64 shared library (`build/libleansvm_jit.so`)** self-compiled directly from Lean 4.

---

## Core Design Goals

1. **Self-Compiled Zero-Dependency `-fPIC` x86-64 ELF64 Shared Library (`build/libleansvm_jit.so`)**
   - Emits a standalone **25 KB `-fPIC` x86-64 ELF64 shared library (`ET_DYN`, `EM_X86_64`)** directly from Lean 4 without LLVM/clang/rustc:
     - **ZERO `DT_NEEDED` dependencies** (`ldd build/libleansvm_jit.so` → `statically linked` — not even `libc.so.6`)
     - **ZERO text relocations, ZERO GOT/PLT** (RIP-relative `-fPIC` x86-64 machine code)
     - **Strict `W^X` ELF segments** (`R`, `R E`, `RW`) + non-executable `PT_GNU_STACK` (`RW`)
     - Works via **`dlopen("libleansvm_jit.so", RTLD_NOW)`**, **`-Lbuild -lleansvm_jit`** (`include/lean_svm_jit.h`), **Rust**, AND **direct static-PIE execution (`./build/libleansvm_jit.so`)**.
2. **Formal Verification in Lean 4 (Reference JIT, Codec & Abstract Models)**
   - **Zero `#UD` (undefined opcodes)**: canonical x86-64 encoder/decoder roundtrip (`x64_decode_encode_roundtrip`) proven across all 77 instructions, plus `jit_assembled_no_ud` and `elf64_x64_text_no_ud`.
   - **Zero `#DE` / `SIGFPE` in reference lowering**: inline divisor-zero and signed `INT64_MIN / -1` guards (`x64_div64_no_de`, `x64_div32_no_de`, `x64_idiv64_no_de`).
   - **Overflow-free bounds checks & call-frame bounds**: inline 4-region guest bounds checks (`jit_mem_bounds_overflow_free`, `jit_mem_bounds_iff_offsetOf`, `host_readN_in_bounds`) and 64-deep shadow frame bounds (`call_frame_in_ctx_bounds`).
   - **Termination, single-instruction refinement & linear $O(N)$ code size**: basic-block CU metering (`cu_metering_terminates`, `sbpf_terminates_within_cu`), single-instruction ALU/PQR/Endian/Jcc lowering proofs, `jit_linear_code_size_no_jit_bomb` over `compileInsnFull` (all opcodes including `stImm`), and ELF structural proofs (`elf64_x64_zero_needed`, `elf64_x64_strict_wx`).
   - See **[Formal Proof Scope vs. Empirical Verification](#formal-proof-scope-vs-empirical-verification)** below for exact boundaries between what is proven in Lean 4 and what is empirically verified on the optimizing Rust backend.
3. **High-Performance Optimizing Rust JIT (`sbpf_jit.rs` / `opt_jit.rs`) + Constant-Memory `TxWorkspace`**
   - `JitMode::Eager`: single-pass optimizing compiler with superblocks, cross-block RCE, shrink-wrapping, cold panic sinking, direct-ZF, `Jcc +1` diamond & bool-branch fusion, `PureLeafFast` / syscall wrapper fast paths, and canonical System V AMD64 `rbp` frame pointer (`host_r10` spilled at `[rbp - 48]`, reloaded into `rcx`).
   - `JitMode::OnTheFly`: lazy block/trace JIT supporting both strict single-mapping `mprotect(RW ↔ RX)` arenas (`NativeArena` / `FixedNativeArena`) and Linux **`DualMappedLazyArena`** (simultaneous RW + RX `memfd_create` mappings, `0` `mprotect`s, direct `write_unaligned` `rel32` backpatching under single-threaded arena ownership).
   - **Constant Memory Per Transaction (`TxWorkspace`)**: preallocates guest/JIT buffers upfront (`FixedNativeArena` with deterministic reset-on-wrap), verified at runtime via a custom `#[global_allocator]` (`tests/zero_alloc_tx.rs`: **`0` heap allocations, `0` reallocs, `0` allocated bytes, `1` upfront `mmap` across 100 transactions**).
4. **Zero-Dependency Rust Validator Engine + Drop-in `LiteSVM` Crate (with Real Mainnet SPL Token)**
   - `cargo check --no-default-features` compiles the complete Rust JIT + SVM engine (`sbpf`, `x64`, `jit`, `sbpf_jit`, `elf_so`, `memory`, `syscalls`, `builtins`, `crypto`, `runtime`) with **0 external Cargo crates**.
   - Auto-deploys bundled mainnet **`pinocchio_token_program.so`** at `TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA` (no diverging hand-rolled SPL Token stub), with exact duplicate-account writeback parity.
   - Default `litesvm-compat` feature exposes the drop-in `LiteSVM` API (`litesvm = "0.18.2"` is strictly a `[dev-dependency]` for differential fuzzing).

---

## Formal Proof Scope vs. Empirical Verification

We explicitly separate what is **machine-checked in Lean 4** from what is **empirically verified in Rust**:

### Formally Proven in Lean 4 (`0 sorry`, `0` custom/compiler axioms)
- **Trusted proof basis:** **100% strictly `[propext, Classical.choice, Quot.sound]`** across the **entire** `LeanSvmJit` package — **0 `sorry`**, **0 `bv_decide`**, **0 `native_decide`**, **0 `Lean.ofReduceBool`**, **0 `Lean.trustCompiler`**, **0 custom axioms** (**513** source `theorem` declarations, exhaustively verified via `Lean.collectAxioms`).
- **What IS formally proven:**
  1. **Whole-Program Multi-Block Soundness (`WholeProgramSoundness.lean`):**
     - Proves **`validateArtifact_sound`** and **`validateArtifact_sound_halt_exact`**: if `validateArtifact` accepts a compiled artifact whose basic blocks are semantically certified, then multi-block execution of the actual emitted x86-64 machine code (`execX64Program`) strictly refines multi-block sBPF CFG execution (`execSbpfProgram`) across fallthrough, jump, conditional branch, internal `call`, indirect `callx`, `syscall`, `exit`/v3 `return 0x9d`, and exact CU-metering transitions — preserving all 11 guest registers `r0..r10`, guest memory & stack, call-frame stack, canonical `rbp`/`r15`, exit code, and exact CU consumption.
     - Directly bridges `TranslationValidator.validatePureAluBlock_sound` to block-body refinement via `validatePureAluBlock_satisfies_body_refinement`.
  2. **Production x86-64 Decoder & Expanded Semantic Translation Validator against actual Rust `sbpf_jit.rs` bytes** (`X64Decoder.lean`, `TranslationValidator.lean`, `Tier1MemBranchProofs.lean`, `Tier2RceLeafProofs.lean`, `Tier3LoopByteCopyProofs.lean`, `DivCallSyscallProofs.lean`, `ValidatorCli.lean`, `lake exe lean-jit-validate`):
     - **Decoder & Pure-ALU Core:** Decodes real Rust-emitted x86-64 `ByteArray` into the 112-variant `ProdInsn` AST (`execProdInsn_ofBaseInsn`, `decodeProdInsn_consumes_pos`, `decodeCuHeader_mode{0,1,2}_sound`), with kernel-verified `validatePureAluBlock_sound` proving ALU64/ALU32/LDDW/LEA-fusion/XOR-zeroing/self-add-shift-by-1 lowering + CU subtraction + untouched-guest-register preservation.
     - **Tier 1 — Memory (`ldx`/`stx`/`stImm` 1/2/4/8B) & Branches/Fusions (`Tier1MemBranchProofs.lean`, 28 theorems):** Proves exact 64-bit/32-bit `CMP`/`TEST` + `Jcc` equivalence across all unsigned/signed/strict/non-strict conditions (`mapJmpCond_sub{64,32}_exact`, `mapJmpCond_test{64,32}_set_exact`, `mapJmpCond_testZero{64,32}_exact`, `invertCond_exact`, `validateJccSequence_sound`), `zf_reg` reuse (`zfReg_reuse_sound`), `Jcc +1` diamond coalescing (`diamond_jcc_plus1_sound`), bool-branch fusion (`bool_branch_fusion_sound`, `diamond_bool_branch_fusion_sound`, `lddw_diamond_sink_exact`, `r17_bool_branch_interleaved_mov_sound`, `r18_diamond_post_imm_sink_sound`, `r19_jcc_const_lhs_sink_exact`), `mov+lsh(1..3)` / stack-array LEA / redundant const & VN-mov elision / static-stack store-to-load forwarding / single-pred fallthrough `Rcx` propagation (`r17_shl_mul_exact`, `r17_stack_array_lea_exact`, `r17_redundant_const_elision_exact`, `r17_static_stack_stl_forward_exact`, `r18_redundant_mov_vn_elision_exact`, `r20_fallthrough_rcx_r10_preserve_sound`), exact load/store width/zero-extension/offset (`isExactLoad_sound`, `isExactStoreReg_sound`), and stack-fast `r10`-relative bounds (`stack_fast_bounds_sound`). Wired into `validateArtifact` (`ERR_TIER1_MEM`, `ERR_TIER1_BRANCH`).
     - **Tier 2 — RCE Hoisted Range-Check Windows & `PureLeafSuperblock` / `NoopThunk` (`Tier2RceLeafProofs.lean`, 18 theorems):** Proves unguarded `[rax+disp]`/`[rdx+disp]` accesses inside an RCE window (`min_off..max_off`, 1-base & 2-base) stay strictly in-bounds with CoW write check enforcement (`rce_window_access_in_bounds`), single- and multi-step dead RCE address-ALU elision (`r18_dead_rce_addr_alu_elision_exact`, `r19_dead_rce_addr_multi_step_elision_exact`), `Rcx`-preserving shifted host-pointer `[rax - (W - 1)]` fast memory access & specialized constant-span RCE helpers (`r19_mem_fast_shifted_host_ptr_exact`, `r20_rce_specialized_span_shifted_ptr_exact`), 1-insn `lea [base + min_off]` positive- and negative-offset wraparound soundness (`rce_lea_pos_wrap_slot0`, `rce_lea_neg_wrap_sound`), 1-byte `LBL_MEM_{R,W}_1` `jb`-free L1/L2 bounds exactness (`mem_b1_sub_no_jb_sound`), zero-spill `ror`/`rol` L1/L2 TLB hash exactness (`rce_ror_rol_hash_exact`), 2-branch `lea [rax + W - 1]; cmp [len], rdx; jbe` L1/L2 bounds exactness (`mem_l1_lea_wm1_bounds_exact`), 1-branch `span - 1` L1/L2 RCE bounds exactness (`rce_l1_span_m1_bounds_exact`), `Jcc +1` pure-ALU diamond RCE preservation (`rce_diamond_preserves_window_sound`), runtime-verified dirty stack-spill alias reuse (`rce_dirty_stack_alias_runtime_check_sound`), slow-fallback guest-register preservation (`rce_slow_fallback_preserves_guest_regs`), `PureLeafSuperblock` call-depth + merged `sb_k` CU deduction + cold OOC CU restore (`pureLeafSuperblock_cu_and_depth_sound`), and `NoopThunk` exactness (`noopThunk_sound`). Wired into `validateArtifact` (`ERR_TIER2_RCE`, `ERR_TIER2_PURE_LEAF`).
     - **Tier 3 — Hoisted Memory Loops & Generalized `ByteCopyPlan` (`Tier3LoopByteCopyProofs.lean`, 17 theorems):** Proves 1-byte→8-byte QWORD chunk copy + byte tail equivalence under the exact overlap guard `!(0 < dst - src < 8)` (`byteCopyPlan_qword_sound`, `byteCopyPlan_overlap_guard_exact`) + constructive corrupting-overlap counterexample (`byteCopyPlan_overlap_counterexample`), 8-byte QWORD copy unconditional exactness (`qwordCopyPlan_exact`) + direct temp-address restore (`qwordCopyPlan_tmp_addr_exact`), exact upfront, speculative-with-cold-refund, & deferred early-exit loop CU accounting (`hoistedLoop_cu_exact`, `hoistedLoop_deferred_early_exit_cu_exact`, `early_exit_blk1_iv_cu_exact`, `early_exit_bounded_blk1_iv_trip_and_cu_exact`, `r19_speculative_cu_deduct_refund_exact`), zero-IV base carry-free elision (`r19_zero_iv_base_no_carry`), exact stack-slot interval disjointness guard (`exact_stack_slot_interval_disjoint`), fast `N <= 0x01FF_FFFF` `imul` CU & contiguous power-of-2 span preheader soundness (`loop_preheader_fast_cu_and_span_sound`, `step1_strict_trip_count_sub_exact`, `r18_signed_step1_sub_jle_exact`), and SIB loop-body address bounds (`hoistedLoop_sib_in_bounds`). Wired into `validateArtifact` (`ERR_BYTECOPY_OVERLAP_GUARD`, `ERR_LOOP_EXIT`).
     - **Div/Mod, Internal Calls, Exits/v3 Returns, Syscalls & `callx` (`DivCallSyscallProofs.lean`):** Proves guarded unsigned/signed 32/64-bit `DIV`/`MOD`/`SDIV`/`SMOD` soundness (`{u,s}{div,mod}{64,32}_guarded_sound`, including `#DE` divide-by-zero & `INT64_MIN / -1`, `INT32_MIN / -1` overflow traps) and strength-reduced constant divisors (`1`, powers of 2, safe signed immediates), `HOR64` lowering (`hor64_emit_sound`), internal call frame-depth, single-store tagged `return_pc` + depth-trap tag stripping (`r20_tagged_retpc_store64_and_trap_strip_exact`), & `rbp` preservation (`internalCall_preserves_rbp_and_depth`, `internalCall_inlineNoop_sound`), all 9 shrink-wrapped exit/v3-return epilogue protocols incl. `R6R7R8` (`exit_epilogue_protocol_sound`), and syscall / indirect `callx` ABI marshaling (`syscall_callsite_sound`, `callReg_callsite_sound`). Wired into `validateArtifact` (`ERR_DIVMOD`, `ERR_CALL_RETPC`, `ERR_CALL_TARGET`, `ERR_SYSCALL_ABI`, `ERR_CALL_REG`, `ERR_EXIT_EPILOGUE`).
     - **Real Mainnet Validation Coverage (`tests/translation_validator_test.rs`):** Validated across **10 real mainnet ELFs** (`pinocchio_token_program.so`, all 3 Pump.fun ELFs, all 6 Jupiter v6 ELFs incl. sBPF V3 `jup6[3]`): **120,721 blocks**, **2,074,013 real Rust-emitted x86-64 instructions** — Pure-ALU `24,150 / 24,554` (**98.35%**), Tier 1 Mem+Branch `48,913 / 51,074` (**95.77%**), Tier 2 RCE `18,965 / 18,965` (**100%**), Tier 2 `PureLeafSuperblock` `3 / 3` (**100%**), Tier 3 Hoisted Loops `352 / 352` (**100%**, incl. `4` real mainnet `ByteCopyPlan` loops across `pump[0]`, `pump[1]`, `jup6[2]`, `jup6[5]`), plus `1,592` internal calls, `33,541` syscalls, `637` `callx` indirect calls, `7,773` exit epilogues, and `122` div/mod blocks → total unique blocks semantically validated **`81,707 / 120,721` (67.68% overall**, up from 39.31%, +28.37pp); plus **3 real mainnet `LazyArena` live executions** (`pinocchio_token_program.so` `80/112` = **71%**, `pump[0]` `7/10` = **70%**, `jup6[0]` `13/18` = **72%** — **`100/140` = 71.4%** of executed hot blocks); AND **15/15 negative mutation tests**.
  3. **Formal `Svm.step` Correspondence (`SvmStepEquiv.lean`):**
     - Proves instruction-by-instruction semantic equivalence (`stepInsn_equiv_svm_step`, `runFuel_equiv_svm_runFuel`, `evalAlu64_equiv_svm`, `evalAlu32_equiv_svm`, `evalJcc64_equiv_svm`, `evalJcc32_equiv_svm`, `evalEndian_equiv_svm`) between `lean-svm-jit`'s sBPF semantics (`SbpfSem.lean`) and `lean-svm`'s `Svm.step` across ALU32/64, memory loads/stores, branches/jumps, div/mod, endian, and call/exit, explicitly documenting intentional extensions (sBPF v3 `0x9d` return opcode and signed `Int64` CU metering).
  4. **Production Compile-Time Runtime Validation (`crates/lean-svm-jit/src/runtime_validator.rs`):**
     - Wired directly into **Eager** (`compile_borrowed_with_resolved_syscalls`), **Lazy** (`LazySbpfArena::compile_region_batch`, fail-closed BEFORE bytes are copied into the RX arena or published in `pc_offsets`), and **Ad-hoc exact-OOC** compilation paths.
     - Enabled via `SbpfCompileConfig { validate_on_compile: true, .. }` (`.with_validation(true)`) or env `LEAN_SVM_JIT_VALIDATE=1` (with zero execution overhead when disabled), plus optional live Lean 4 CLI cross-check via `LEAN_SVM_JIT_VALIDATE_LEAN=1`.
     - Verified live on all 10 mainnet ELFs in Eager mode + live LazyArena execution of Pinocchio, Pump.fun, and Jupiter v6 + 6 fail-closed byte-corruption rejection tests (`#UD`, CU mismatch, `rbp` clobber, unresolved `rel32 == 0` fixup, OOB CFG target, unguarded `div`).
  5. **Multi-Threaded `LazySbpfArena` Concurrency Safety Proofs** (`LazyArenaConcurrency.lean`):
     - Models `Mutex<LazyArenaState>` + `RwLock<()>` `exec_lock` + `Release`/`Acquire` `pc_offsets` publication and proves `no_use_after_reset`, `no_concurrent_cross_modifying_patch`, and `published_pc_offsets_valid`.
     - Includes an explicit constructive 2-thread counterexample (`old_3539e8f4_protocol_unsafe`) proving the pre-fix `3539e8f4` protocol suffered concurrent use-after-reset / cross-modifying-code races under multi-threaded replay.
  6. **77-instruction canonical x86-64 codec** (`X64.lean` / `X64Proofs.lean`): encode/decode roundtrip, injectivity, and non-emptiness.
  7. **Reference unoptimized sBPF → x86-64 compiler** (`Jit.lean`, `SafetyProofs.lean`, `BountyProofs.lean`, `equiv-asymmetric-svm/OpCodegenEquiv.lean`): single-instruction ALU64/32, PQR64/32, NEG, HOR64, LDDW, Endian, and Jcc64/32 lowering, `compileInsnFull` linear $O(N)$ code size (including `stImm`), CU termination, and `#UD`/`#DE`/`#GP`/`#SS`-freedom of the reference model. Bit-exact parity with Rust's reference `jit.rs` emitter is checked in `tests/conformance_and_safety.rs::lean_rust_bit_exact_x64_conformance`.
  8. **9 reference Direct Mapping helpers** (`DirectMapJit.lean` / `DirectMapProofs.lean`): raw-byte execution proofs over `emitMemResolveHelper` (8 widths/directions) + `emitLoopResolveRegionHelper`, plus the direct `[rbp + off]` host-stack model. Bit-exact parity with Rust's reference `debug_emit_direct_map_helpers()` is checked in `tests/conformance_and_safety.rs::lean_rust_direct_map_helpers_bit_exact`.
  9. **Abstract runtime, TLB, W^X & boundary models** (`BoundaryProofs.lean`, `DosAndTlbProofs.lean`, `AdversarialProofs.lean`, `AgaveDirectMapProofs.lean`): 2-level unaligned TLB refinement, COW invalidation, `TlbSnapshot` post-syscall invalidation, single-mapping `mprotect(RW ↔ RX)` `WxInvariant`, `callx`/`exit` CFI model, `MAX_ADHOC_CACHE_ENTRIES = 16384` cache cap, and IX/CPI boundary invariants.
  10. **Self-compiled ELF structural properties** (`ElfX64.lean` / `BountyProofs.lean::self_compiled_so_verified`): proves `libleansvm_jit.so` has `#UD`-free `.text`, `0 DT_NEEDED`, and `W^X` ELF program headers (it does **not** formally prove full end-to-end functional equivalence of the self-compiled C-ABI binary).
  11. **`equiv-asymmetric-svm` Lean-level pass & trace-simulation framework** (`OptPassFramework.lean`, `VmJitEquiv.lean`, `DeFiFundSafetyTransfer.lean`): proves compositional trace-simulation combinators, bit-exact `Svm.aluEval`/`Svm.pqrEval` strength-reduction identities, and invariant-transfer lemmas over Lean's `Svm.run` model.

### Remaining Trusted Computing Base (TCB) & Empirical Verification
We are explicit about what remains in the TCB and outside end-to-end Lean semantic refinement:
- **x86-64 architectural operational semantics model (`X64.lean` / `X64Decoder.lean`)**: Our formal proofs verify x86-64 instruction decoding and execution against our Lean 4 x86-64 ISA specification, which is a trusted specification of Intel/AMD x86-64 hardware semantics (empirically corroborated by 10,000-program Lazy-vs-Eager differential fuzzing, 2,000 SPL Token differential cases vs `litesvm 0.18.2`, `llvm-mc` disassembly checks, and bit-exact live mainnet Pump.fun & Jupiter v6 execution).
- **Remaining unmodeled block bodies (~33.3% of mainnet blocks)**: Complex multi-branch Hwu superblocks with internal side-exits, mixed inline stack-slot + register-pressure blocks, and cold panic/unreachability blocks — still validated by `lean-jit-validate` and the in-process runtime validator for header bounds, exact CU cost, `0 #UD`, `0` unresolved `rel32 == 0` fixups, `0 rbp` clobbers, V3 `0x9d` classification, and CFG fallthrough/targets, and verified functionally by exhaustive unit, adversarial, and differential fuzz tests.
- **Runtime helper assembly stubs, artifact serializer & in-process validator mirror**: Shared helper stubs (`emit_mem_resolve_fast_hot` × 8, `emit_rce_resolve_fast_hot` × 2, prologue/epilogue, push/pop frame helpers, syscall trampoline), `SbpfCompiledProgram::export_validation_artifact`, `ValidatorCli.lean`, and `runtime_validator.rs` (when `LEAN_SVM_JIT_VALIDATE_LEAN=1` is not active), plus the Lean 4 kernel/compiler, Rust compiler, Linux kernel (`memfd_create`/`mprotect`), and x86-64 CPU.
- **Production SIB-indexed Direct Mapping helpers** (`emit_mem_resolve_fast_hot` × 8 + `emit_rce_resolve_fast_hot` × 2): verified `#UD`-free and exhaustively tested across Fixed, L1, L2, TLB miss, RO store rejection, `W=1` underflow (`vaddr - 1`), `W=2,4,8` exact bounds & `u64::MAX` wraparound, and RCE spans in `tests/conformance_and_safety.rs::prod_fast_mem_and_rce_helpers_decode_and_semantic_conformance`.
- **Canonical System V AMD64 `rbp` frame pointer**: production `sbpf_jit.rs` keeps `rbp` as the host frame pointer (`push rbp; mov rbp, rsp`) for perf/DWARF/unwinder compatibility and spills `host_r10` at `[rbp - 48]` (`HOST_R10_RBP_OFF`) reloaded into `rcx`, audited across all 10 mainnet ELFs, all 8 `percolator-lean` ELFs, and `pinocchio_token_program.so` (`0 #UD`, `0 rbp clobbers`).
- **Linux `DualMappedLazyArena`**: uses two simultaneous `memfd_create` virtual aliases (`RW` + `RX`) protected by `Mutex<LazyArenaState>` + `RwLock<()>` `exec_lock` (modeled in `LazyArenaConcurrency.lean` and stress-tested under 16-thread contention in `tests/lazy_jit_p0_regression.rs`).
- **Differential & live mainnet parity**: 0 CU delta and bit-exact account state on live mainnet Pump.fun & Jupiter v6 transactions (`29/29` accounts), `10,000` randomized Lazy-vs-Eager programs (`tests/lazy_jit_p0_regression.rs`), `2,000/2,000` randomized SPL Token differential cases vs `litesvm 0.18.2`, `1,000` diverse sBPF v0/v3 programs, `67/67` mainnet ELFs, and `500` random programs.

---

## Quick Start

### 1. Verify All Lean 4 Proofs & Self-Compile `build/libleansvm_jit.so`

```bash
lake build
./.lake/build/bin/lean-svm-jit-build build/libleansvm_jit.so

# Inspect zero-dependency -fPIC ELF64 shared library:
readelf -h -l -d --dyn-syms build/libleansvm_jit.so
ldd build/libleansvm_jit.so    # statically linked (0 DT_NEEDED!)

# Run directly as a standalone static-PIE executable on x86_64 Linux:
./build/libleansvm_jit.so
# -> lean-svm-jit: self-test PASS (r0=55, 0 deps, -fPIC W^X native x86-64 JIT)

# Link & dlopen from C on x86_64 Linux:
gcc -O2 tests_c/test_libleansvm_jit.c -Iinclude -Lbuild -lleansvm_jit -Wl,-rpath,'$ORIGIN/build' -ldl -o test_c_so
./test_c_so
```

### 2. Verify Zero-Dep Rust Core & Run Full Release Test Suite

```bash
cd crates/lean-svm-jit
cargo check --no-default-features --all-targets
cargo tree --no-default-features -e normal --depth 1   # 0 external crates!
cargo test --release --lib --tests
cargo test --release --no-default-features --lib --tests
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| `LeanSvmJit/Sbpf.lean` | sBPF v0..v3 ISA (Agave 4.x / `solana-sbpf 0.26.0` flags), strict ELF64 `.so` loader, static verifier |
| `LeanSvmJit/SbpfSem.lean` | Executable sBPF operational semantics (4-region memory, 64-deep frames, CU meter, syscalls) |
| `LeanSvmJit/X64.lean` | Canonical 77-instruction x86-64 ISA subset, byte encoder, exact decoder, hardware semantics (`#UD`/`#DE`/`#GP`/`#SS`) |
| `LeanSvmJit/X64Proofs.lean` | Formal proofs: `x64_decode_encode_roundtrip`, `x64_encode_injective`, `x64_encode_nonempty` |
| `LeanSvmJit/X64Decoder.lean` | Verified 112-variant production x86-64 decoder (`ProdInsn`, incl. `load32s`, `callMem64`, `cmpMemImm64`) for raw `sbpf_jit.rs`-emitted `ByteArray`s + CU-header soundness proofs (`execProdInsn_ofBaseInsn`, `decodeProdInsn_consumes_pos`, `decodeCuHeader_mode{0,1,2}_sound`) |
| `LeanSvmJit/TranslationValidator.lean` | Kernel-verified translation validator (`validatePureAluBlock_sound`, non-vacuous witnesses) + full 3-tier Eager/`LazyArena` artifact validator (`validateArtifact`) enforcing structural, CFG, Tier 1 Mem+Branch, Tier 2 RCE+`PureLeafSuperblock`, and Tier 3 Hoisted Loop+`ByteCopyPlan` invariants |
| `LeanSvmJit/Tier1MemBranchProofs.lean` | 28 strictly standard-axiom Tier 1 theorems: 64/32-bit `CMP`/`TEST`+`Jcc` condition polarity & inversion, `zf_reg` reuse, `Jcc +1` diamond coalescing, bool-branch, diamond bool-branch, interleaved-mov bool-branch, `0b-ii` `post_pc` dead-imm sinking, `jcc` const-LHS/RHS sinking & `lddw` diamond sinking, `mov+lsh(1..3)` / stack-array LEA / redundant-const & VN-mov elision / static-stack store-to-load forwarding / single-pred fallthrough `Rcx` propagation, exact `ldx`/`stx` width/offset/zero-ext, and stack-fast `r10`-relative bounds |
| `LeanSvmJit/Tier2RceLeafProofs.lean` | 18 strictly standard-axiom Tier 2 theorems: RCE window `[min_off, max_off)` bounds & CoW write check, single/multi-step dead RCE addr-ALU elision, `Rcx`-preserving shifted host-ptr `[rax-(W-1)]` fast mem access & specialized constant-span RCE helpers (`LBL_RCE_{R,W}_{7,15,23,31,39}`), positive/negative `lea [base+min_off]` wrap soundness, 1B `LBL_MEM_{R,W}_1` `jb`-free bounds, zero-spill `ror`/`rol` TLB hash, 2-branch `lea [rax+W-1]` bounds, 1-branch `span-1` RCE bounds, `Jcc +1` diamond RCE preservation, runtime-verified dirty stack-spill alias reuse, slow-fallback guest-register preservation, `PureLeafSuperblock` depth/CU/cold-restore soundness, and `NoopThunk` soundness |
| `LeanSvmJit/Tier3LoopByteCopyProofs.lean` | 17 strictly standard-axiom Tier 3 theorems: `ByteCopyPlan` 1B→8B QWORD + byte tail equivalence (`byteCopyPlan_qword_sound`), exact `!(0 < dst - src < 8)` overlap guard + constructive counterexample, 8B QWORD copy unconditional exactness (`qwordCopyPlan_exact`) + temp-addr restore (`qwordCopyPlan_tmp_addr_exact`), upfront, speculative-with-cold-refund & deferred early-exit loop CU accounting (`early_exit_blk1_iv_cu_exact`, `early_exit_bounded_blk1_iv_trip_and_cu_exact`, `r19_speculative_cu_deduct_refund_exact`), zero-IV carry-free base elision (`r19_zero_iv_base_no_carry`), exact stack-slot interval disjointness (`exact_stack_slot_interval_disjoint`), fast `N <= 0x01FF_FFFF` preheader `imul`/contiguous-span & unsigned/signed `step=1` sub trip-count soundness (`step1_strict_trip_count_sub_exact`, `r18_signed_step1_sub_jle_exact`), and SIB bounds |
| `LeanSvmJit/DivCallSyscallProofs.lean` | Guarded 32/64-bit unsigned & signed `DIV`/`MOD`/`SDIV`/`SMOD` (`#DE` zero & `INT_MIN/-1` traps + strength-reduced immediates), `HOR64`, internal calls, all 9 shrink-wrapped exit/v3-return protocols (incl. `R6R7R8`), syscalls, and `callx` soundness proofs + executable validator checkers |
| `LeanSvmJit/WholeProgramSoundness.lean` | Multi-block CFG execution semantics & whole-program soundness theorems (`validateArtifact_sound`, `validateArtifact_sound_halt_exact`, `validatePureAluBlock_satisfies_body_refinement`) bridging certified blocks across all 7 CFG edge kinds |
| `LeanSvmJit/SvmStepEquiv.lean` | Formal instruction-by-instruction semantic equivalence (`stepInsn_equiv_svm_step`, `runFuel_equiv_svm_runFuel`) between `lean-svm-jit`'s `SbpfSem` and `lean-svm`'s `Svm.step` (documenting sBPF v3 `0x9d` & signed `Int64` CU extensions) |
| `LeanSvmJit/ValidatorCli.lean` | Standalone Lean CLI (`lake exe lean-jit-validate`) validating exported Rust `sbpf_jit.rs` artifacts via stdin/file |
| `LeanSvmJit/LazyArenaConcurrency.lean` | Formal multi-threaded `LazySbpfArena` concurrency safety proofs (`no_use_after_reset`, `no_concurrent_cross_modifying_patch`, `published_pc_offsets_valid`) + constructive 2-thread counterexample `old_3539e8f4_protocol_unsafe` |
| `LeanSvmJit/Jit.lean` | Reference 0-spill sBPF → x86-64 JIT (`compileProgram` Eager + `compileBasicBlock` On-the-Fly, bit-exact with Rust `jit.rs`) |
| `LeanSvmJit/SafetyProofs.lean` | Formal proofs of `#UD`/`#DE`/`#GP`/`#SS`-freedom, CU termination, and ALU/branch refinement for the reference JIT |
| `LeanSvmJit/BountyProofs.lean` | Model proofs for store isolation, `.rodata` immutability, frame disjointness, exact CU, atomic rollback, upfront arena model, and `libleansvm_jit.so` structural ELF checks (`#UD`-free / `0 DT_NEEDED` / `W^X`) |
| `LeanSvmJit/BoundaryProofs.lean` | 14 formal IX & CPI boundary model proofs (readonly immutability, owner-only debit/data/owner change, 10 KiB realloc cap, lamport conservation, CPI depth $\le 4$, no signer/writable escalation, PDA domain separation, pre-CPI sync & CU monotonicity, multi-IX induction) |
| `LeanSvmJit/DosAndTlbProofs.lean` | 12 whole-system model proofs: 2-level unaligned TLB refinement, COW invalidation, `compileInsnFull` linear $O(N)$ code size (incl. `stImm`), cache-wrap livelock freedom, `ExactStepOoc`, single-mapping `W^X`, `callx`/`ret` CFI, cache/TLB-oblivious determinism, loop hoisting, RMW CSE, direct host stack model, and `TlbSnapshot` |
| `LeanSvmJit/AdversarialProofs.lean` | Adversarial whole-system model theorems covering `JitMode.eager` and `JitMode.onTheFly` (`MAX_ADHOC_CACHE_ENTRIES = 16384`, cache non-escape, CFI + host-zone disjointness, single-mapping `W^X`, eager≡lazy determinism, `compileInsnFull` linear size) |
| `LeanSvmJit/DirectMapJit.lean` | Bit-exact x86-64 emitter for the 9 reference Direct Mapping helpers (`debug_emit_direct_map_helpers`) + reference direct `[rbp + off]` stack model + raw-byte `stepCode`/`execCode` engine |
| `LeanSvmJit/DirectMapProofs.lean` | Raw-byte x86-64 execution proofs over the 9 reference Direct Mapping helpers (`directMap_helpers_no_ud`, `emitted_mem_resolve_helper_exec_sound_and_exact`, `emitted_loop_resolve_region_helper_exec_sound_and_exact`, `emitted_direct_mapping_master_theorem`) |
| `LeanSvmJit/AgaveDirectMapProofs.lean` | Formal Agave Direct Mapping equivalence models (Lazy ≡ Eager ≡ Agave `UnalignedMemoryMapping` V0–V3 & `AlignedMemoryMapping` V4, COW `AccessViolationHandler`, `TlbSnapshot`, `ExactStepOoc`) |
| `equiv-asymmetric-svm/` | Dedicated Lean 4 sub-package connecting the Lean models to [`asymmetric-research/lean-svm`](https://github.com/asymmetric-research/lean-svm) (`rev = 61170a60b7ce`): reference Direct Mapping helpers ≡ `Svm.Memory`, per-opcode single-insn codegen ≡ `Svm.aluEval`/`pqrEval`/`negEval`/`endianEval`/`Cond.eval{,32}`, Lean-level `SvmOptPass` trace-simulation framework & `Svm.run` invariant-transfer lemmas |
| `LeanSvmJit/ElfX64.lean` | Pure Lean 4 `-fPIC` x86-64 ELF64 `ET_DYN` linker/emitter + `W^X`, `0 DT_NEEDED`, `#UD`-free proofs |
| `LeanSvmJit/SelfCompile.lean` | Self-compiled sBPF→x86-64 JIT, ELF loader, verifier, raw-syscall W^X executor & LiteSVM C ABI |
| `LeanSvmJit/BuildSo.lean` | CLI binary (`lean-svm-jit-build`) emitting `build/libleansvm_jit.so` |
| `include/lean_svm_jit.h` | Zero-dependency C ABI header for `build/libleansvm_jit.so` |
| `tests_c/test_libleansvm_jit.c` | Native `x86_64` C integration test (`-lleansvm_jit` + `dlopen`/`dlsym`) |
| `BENCHMARKS.md` | Real `x86_64` benchmark tables vs Agave, zero-alloc `TxWorkspace` results, and `percolator-lean` `.so` compile times |
| `crates/lean-svm-jit/` | Zero-dependency Rust JIT (`sbpf_jit.rs`, `opt_jit.rs`, `TxWorkspace`, `SvmEngine`), bundled mainnet `pinocchio_token_program.so`, drop-in `LiteSVM`, conformance & adversarial test suites, and differential fuzzers |

---

## Real `x86_64` Hardware Benchmarks & Dynamic Instruction Profiles

### 1. Latest Optimizing Rust JIT (`sbpf_jit.rs`, Round 20) — Mainnet Dynamic x86-64 Profile

Measured directly on real captured mainnet transactions (`tests/bench_sbpf_mainnet_pump_jup.rs`, **0 CU delta**, **29/29 live accounts bit-exact** in both Eager & `LazyArena`, canonical System V `rbp` FP, `0 #UD`, `0 rbp clobbers`):

| Real Mainnet Workload | Baseline (Round 0) | Round 19 | **Round 20 (Current)** | Total Improvement |
| --- | ---: | ---: | ---: | ---: |
| **Pump.fun** (`61,190` CU, 3 ELFs, 9 accounts) | `102,914` insns (`1.682/CU`) | `53,633` (`0.876/CU`) | **`52,903` insns (`0.865/CU`)** | **`-48.6%` dynamic insns (`-730` vs R19!!)**, `rbp-48 -84`, `PUSH+EXIT -109`, **`70` iTLB pages (`-7`)**, Hot `-11.2 KiB` |
| **Jupiter v6** (`97,094` CU, 6 ELFs, 20 accounts) | `298,139` insns (`3.071/CU`) | `169,109` (`1.742/CU`) | **`167,222` insns (`1.722/CU`)** | **`-43.9%` dynamic insns (`-1,887` vs R19!!)**, `rbp-48 -212`, `PUSH+EXIT -314`, Hot `-6.8 KiB` |
| **`percolator-lean`** (9 `.so` ELFs, `30,290` slots) | — | `361,934 B` (`11.95 B/slot`) | **`388,295 B` hot (`12.82 B/slot`)** | `2.88 ms` compile (all 9 ELFs, `0 #UD`, `0 rbp` clobbers) |
| **`pinocchio_token_program.so`** (`11,805` slots) | — | `128,597 B` (`10.89 B/slot`) | **`130,392 B` hot (`11.05 B/slot`)** | `1.15 ms` compile, `217,470 B` total |

### 2. Real Mainnet Transactions inside `solana-sbpf 0.28.0` (CI Run [`46375983524`](https://github.com/aeyakovenko/sbpf/actions/runs/46375983524), `ubuntu-latest` `x86_64`, **0 CU delta** & bit-exact post-state)

Uses `DualMappedLazyArena` (dual RW/RX `memfd_create` mappings, `0` `mprotect`s, direct `rel32` backpatching), single-pass in-place lazy emitter + Ball-Larus cold-block skip/branch inversion, pooled preamble reuse, loop address-translation hoisting, per-block RMW host-pointer CSE, and exact post-syscall `TlbSnapshot` invalidation:

| Real Mainnet Transaction | Metric | Stock Agave JIT | Parrot (`parrot/perf`) | `lean-svm-jit` Eager | **`lean-svm-jit` Lazy (Zero-Cache)** |
| --- | --- | ---: | ---: | ---: | ---: |
| **Pump.fun** (`61,190` CUs, `29ceb80a`, 3 ELFs / 2.1 MiB) | Uncached `jit + 1st` (med) | `8.18 ms` (`5.32 ms`) | `6.87 ms` | `9.59 ms` (`6.96 ms`) | **`1.22 ms` (`0.78 ms` — `8.8×` Parrot)** |
| **Pump.fun** | Warm median | `193.2 µs` | `213.7 µs` | `137.8 µs` | **`136.0 µs` (`1.42×` Agave / `1.57×` Parrot)** |
| **Pump.fun** | Emitted code / batches | `6.88 MB` | `4.26 MB` | `3.10 MB` | **`138 KB` / `222` batches** |
| **Jupiter v6** (`97,094` CUs, `2487c083`, 6 ELFs / 4.5 MiB) | Uncached `jit + 1st` (med) | `14.54 ms` (`11.43 ms`) | `9.83 ms` | `18.13 ms` (`15.77 ms`) | **`3.38 ms` (`2.58 ms` — `3.8×` Parrot)** |
| **Jupiter v6** | Warm median | `541.7 µs` | `582.9 µs` | **`324.3 µs`** | **`325.0 µs` (`1.67×` Agave / `1.79×` Parrot)** |
| **Jupiter v6** | Emitted code / batches | `13.60 MB` | `8.63 MB` | `6.20 MB` | **`459 KB` / `745` batches** |

### 3. Direct Mapping (`UnalignedMemoryMapping`, 10 Accounts × 1 MiB & 165 B + COW, CI Run `46375983524`, `x86_64`)

| Workload (24 regions, prime unaligned offsets) | CUs | Agave JIT | `lean-svm-jit` Eager | **`lean-svm-jit` Lazy (warm)** | **Speedup vs Agave** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **10 × 1 MiB sequential scan+write** (`327,690` mem ops, loop-hoisted) | 1,310,784 | `1,373.9 µs` | **`354.6 µs`** | **`354.6 µs`** (`355.8 µs` cold, `0.7 µs` compile) | **`3.87×`** (`1/327,690` fallbacks) |
| **10 × 165 B small-acct ping-pong** (same 1 MiB page, RMW CSE) | 104,024 | `373.7 µs` | **`45.7 µs`** | `58.9 µs` (`55.4 µs` cold, `0.4 µs` compile) | **`8.18×`** / `6.35×` |
| **10 × 1 MiB random load+store** (`60,000` mem ops, RMW CSE) | 520,006 | `917.4 µs` | **`173.9 µs`** | **`174.7 µs`** | **`5.27×`** / **`5.25×`** |
| **10 × 1 MiB ping-pong** (Parrot: `888.1 µs` / `1.04×` Agave) | 253,976 | `944.5 µs` | `253.1 µs` | **`246.8 µs`** | **`3.83×`** (**`3.60×` Parrot**) |
| **10 × 1 MiB RO → RW COW handler** (`AccessViolationHandler`) | 254,976 | PASS | PASS | PASS | bit-exact (`10` COW redirects) |

### 4. Replay-Stage $N$-Tx Batch Optimizing Lazy JIT (CI Run `46317740085`, `ubuntu-latest` `x86_64`, **0 CU delta** & bit-exact state)

| Real `x86_64` Batch Workload | Agave Eager Cached | Baseline Lazy | **Optimized Batch Lazy** | **vs Agave** | **vs Base Lazy** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DeFi/Anchor Loop** (300 txs × 60,028 CUs) | 162.6 µs/tx | 34.5 µs/tx | **5.6 µs/tx** | **28.78×** | **6.11×** |
| **REAL Mainnet `spl_token-3.5.0.so`** (200× Transfer, 4,645 CUs) | 114.5 µs/tx | 45.6 µs/tx | **10.7 µs/tx** | **10.70×** | **4.26×** |
| **REAL Mainnet `pinocchio_token_program.so`** (200× Transfer, 76 CUs) | 113.4 µs/tx | 32.7 µs/tx | **4.9 µs/tx** | **23.29×** | **6.71×** |
| **REAL Mainnet `spl_token_2022-11.0.0.so`** (200× Transfer, 1,457 CUs) | 108.5 µs/tx | 43.7 µs/tx | **12.5 µs/tx** | **8.67×** | **3.49×** |

### 5. Single-Tx & Zero-Cache Head-to-Head (CI Run `46308559966`, `ubuntu-latest` `x86_64`)

Measured head-to-head on GitHub Actions `ubuntu-latest` (`tests/bench_vs_agave.rs`, asserting bit-for-bit identical account post-state — see [`BENCHMARKS.md`](BENCHMARKS.md) for full details):

| Workload (Run `46308559966` `x86_64`) | Agave Eager Cached | `lean-svm-jit` Eager | `lean-svm-jit` Lazy Cached | `lean-svm-jit` Lazy **ZERO-CACHE** |
| --- | ---: | ---: | ---: | ---: |
| **Cold 100 KB ELF** (98 KB, 8,022 blocks, runs 2/8,022) | 436.8 µs *(cold)* | 1,892.6 µs | **345.2 µs (1.27×)** *(192.7 µs / 2.29× in Run 1)* | **345.2 µs (1.27×)** |
| **Hot ALU self-loop** (30,000 iters = 150K CUs) | 44.4 µs | **33.5 µs (1.32×)** | **33.7 µs (1.32×)** | 55.3 µs *(**28.9 µs / 1.01×** in Run 1)* |
| **Multi-block + internal call** (8,000 iters × 4 blocks + call) | 62.9 µs | **44.9 µs (1.40×)** | **57.8 µs (1.09×)** | 142.6 µs |
| **Hot stack + input memory** (10,000 iters = 100K CUs) | 313.2 µs | **51.0 µs (6.15×)** | **51.2 µs (6.12×)** | **78.2 µs (4.00× — beats Agave cached!)** |
| **100 KB ELF warm dispatch** (12,500 slots, 100 handlers) | 16.8 µs | **10.5 µs (1.59×)** | **10.7 µs (1.57×)** | 27.9 µs *(14.8 µs in Run 1)* |

---

## Verification & Test Results

- **Lean 4 Proofs (`lake build`)**: `82/82` jobs, `0` errors, `0` warnings, `0 sorry`, `0 bv_decide`, `0 native_decide`, `0 Lean.ofReduceBool`, `0 Lean.trustCompiler`, `0` custom axioms — **513** source `theorem` declarations, strictly `[propext, Classical.choice, Quot.sound]`, including whole-program **`validateArtifact_sound`** (`WholeProgramSoundness.lean`), **`stepInsn_equiv_svm_step`** (`SvmStepEquiv.lean`), Div/Mod + Call/Exit/Syscall/CallReg (`DivCallSyscallProofs.lean`, all 9 shrink-wrapped exit protocols incl. `R6R7R8` & `r20_tagged_retpc_store64_and_trap_strip_exact`), `qwordCopyPlan_exact`, Round 10–20 RCE/TLB/loop/branch/peephole proofs (`rce_lea_pos_wrap_slot0`, `rce_lea_neg_wrap_sound`, `mem_b1_sub_no_jb_sound`, `rce_ror_rol_hash_exact`, `mem_l1_lea_wm1_bounds_exact`, `loop_preheader_fast_cu_and_span_sound`, `step1_strict_trip_count_sub_exact`, `r18_signed_step1_sub_jle_exact`, `r19_speculative_cu_deduct_refund_exact`, `r19_zero_iv_base_no_carry`, `rce_l1_span_m1_bounds_exact`, `rce_diamond_preserves_window_sound`, `rce_dirty_stack_alias_runtime_check_sound`, `r18_dead_rce_addr_alu_elision_exact`, `r19_dead_rce_addr_multi_step_elision_exact`, `r19_mem_fast_shifted_host_ptr_exact`, `r20_rce_specialized_span_shifted_ptr_exact`, `diamond_bool_branch_fusion_sound`, `lddw_diamond_sink_exact`, `r17_bool_branch_interleaved_mov_sound`, `r18_diamond_post_imm_sink_sound`, `r19_jcc_const_lhs_sink_exact`, `r17_shl_mul_exact`, `r17_stack_array_lea_exact`, `r17_redundant_const_elision_exact`, `r17_static_stack_stl_forward_exact`, `r18_redundant_mov_vn_elision_exact`, `r20_fallthrough_rcx_r10_preserve_sound`, `qwordCopyPlan_tmp_addr_exact`, `exact_stack_slot_interval_disjoint`, `early_exit_blk1_iv_cu_exact`, `early_exit_bounded_blk1_iv_trip_and_cu_exact`, `lsh32_rsh32_zext32_exact`), Tier 1–3 proofs, and `LazyArenaConcurrency.lean`.
- **End-to-End Lean 4 Verified Translation Validator & Runtime Validator (`tests/translation_validator_test.rs`, `lake exe lean-jit-validate`)**: `22/22` tests pass on actual Round 20 Rust `sbpf_jit.rs` bytes:
  - **10 real mainnet ELFs** in Eager mode (**120,721 blocks**, **2,074,013 x86-64 insns**): Pure-ALU `24,150/24,554` (`98.35%`), Tier 1 Mem+Branch `48,913/51,074` (`95.77%`), Tier 2 RCE `18,965/18,965` (`100%`), Tier 2 `PureLeafSuperblock` `3/3` (`100%`), Tier 3 Hoisted Loops `352/352` (`100%` incl. `4` real mainnet `ByteCopyPlan` loops), plus `1,592` internal calls, `33,541` syscalls, `637` `callx` indirect calls, `7,773` exit epilogues, and `122` div/mod blocks → total unique blocks semantically validated **`81,707 / 120,721` (`67.68%`)** (up from `39.31%`, `+28.37pp`).
  - **3 real mainnet `LazyArena` live executions**: `pinocchio_token_program.so` `80/112` (`71%`), `pump[0]` `7/10` (`70%`), `jup6[0]` `13/18` (`72%`) → **`100/140` (`71.4%`)**.
  - **15/15 Lean CLI negative mutation tests** + **4/4 Production Runtime Validation tests** (`runtime_validator.rs` with `validate_on_compile: true` / `LEAN_SVM_JIT_VALIDATE=1`: live Eager validation of all 10 mainnet ELFs, live LazyArena validation of Pinocchio + Pump.fun + Jupiter v6 inside `compile_region_batch`, 6/6 fail-closed byte-corruption rejections, and live Lean 4 CLI bridge accept/reject).
- **Full Rust Test Suites**: `cargo test --release --lib --tests` (`90/90` passed, `0` warnings) and `cargo test --release --no-default-features --lib --tests` (`73/73` passed, `0` warnings).
- **Lean ↔ Rust Conformance (`tests/conformance_and_safety.rs`)**:
  - `lean_rust_bit_exact_x64_conformance`: bit-exact match between Lean `Jit.lean` and Rust `jit.rs` across synthetic programs and all 8 `percolator-lean` `.so` ELFs.
  - `lean_rust_direct_map_helpers_bit_exact`: bit-exact match between Lean `DirectMapJit.lean` and Rust's 9 reference helpers (`debug_emit_direct_map_helpers`).
  - `prod_fast_mem_and_rce_helpers_decode_and_semantic_conformance`: `x64::decode_insn` + `llvm-mc` disassembly and exhaustive boundary execution (Fixed, L1, L2, miss, RO, `W=1` underflow, `W=2,4,8` exact limits & `u64::MAX` wraparound, RCE spans) on the **actual production** `emit_mem_resolve_fast_hot` × 8 and `emit_rce_resolve_fast_hot` × 2 helpers.
  - `sbpf_jit_context_abi_offsets_match_lean`: exact `SbpfJitContext` and `TlbEntry` layout checks.
- **Bundled Mainnet SPL Token Differential Fuzz (`tests/spl_token_mainnet_diff.rs`)**: `2,000/2,000` randomized SPL Token instructions across `OnTheFly` & `Eager` modes + 7 targeted edge-case reproducers + duplicate-account builtin writeback tests vs `litesvm = "0.18.2"` — **0 outcome, CU, or account-state divergences**.
- **DoS-Immune Caller-Preallocated Fixed Batch Cache (`tests/zero_alloc_batch_dos.rs`) & Constant Memory Per Tx (`tests/zero_alloc_tx.rs`)**: verified under a custom `#[global_allocator]` — **`0` heap allocations, `0` reallocs, `0` allocated bytes, `1` upfront `mmap`**.
- **IX & CPI Boundary Security (`tests/boundary_security.rs`)**: atomic rollback on read-only/external/unbalanced/realloc violations, duplicate-account privilege union & writeback, pre-CPI lamport-forging block, signer/writable escalation blocks, and CPI depth $\ge 5$ block.
- **Self-Compiled `-fPIC` Shared Library (`build/libleansvm_jit.so`, `tests/self_compiled_so.rs`)**: `25,272` bytes (`18,224` B `.text`, `0 #UD` verified by Lean 4 & `llvm-mc`, `0 DT_NEEDED`, strict `W^X`, NX `PT_GNU_STACK`).
- **Exact CU & Differential Fuzzing vs Agave 4.x (`tests/diff_1000_programs_cu.rs`, `tests/diff_fuzz_litesvm.rs`)**: `67/67` mainnet `.so` ELFs, `25/25` syscall CU matrix scenarios, `1,000` diverse sBPF v0/v3 programs (`2,000` runs), `500` random programs (`1,000` runs), and `100` self-compiled `.so` differential runs — **0 CU or state divergences**.
