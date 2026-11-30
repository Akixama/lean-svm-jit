# lean-svm-jit

A **provably safe, zero-dependency Solana sBPF (v0..v3) → native x86-64 JIT compiler** and **drop-in `LiteSVM` / validator replacement**, formally verified in **Lean 4** (`0 sorry`, `0` custom axioms, `0` external Lean dependencies) — and **self-compiled directly from Lean 4 into a standalone, zero-dependency `-fPIC` x86-64 ELF64 shared library (`build/libleansvm_jit.so`)**.

---

## Core Design Goals

1. **Self-Compiled Zero-Dependency `-fPIC` x86-64 ELF64 Shared Library (`build/libleansvm_jit.so`)**
   - Just like [`lean-svm`](https://github.com/aeyakovenko/lean-svm) emits Solana sBPF `.so` binaries directly from Lean 4 without LLVM/clang/rustc, `lean-svm-jit` self-compiles its own verified sBPF→x86-64 JIT compiler, ELF64 loader, static verifier, W^X `mmap`/`mprotect`/`munmap` runtime, and LiteSVM C ABI directly from Lean 4 into a **25 KB `-fPIC` x86-64 ELF64 shared library (`ET_DYN`, `EM_X86_64`)**:
     - **ZERO `DT_NEEDED` dependencies** (`ldd build/libleansvm_jit.so` → `statically linked` — not even `libc.so.6`!)
     - **ZERO text relocations, ZERO GOT/PLT** (100% RIP-relative `-fPIC` x86-64 machine code)
     - **Strict `W^X` segments** (`R`, `R E`, `RW`) + non-executable `PT_GNU_STACK` (`RW`)
     - Works simultaneously via **`dlopen("libleansvm_jit.so", RTLD_NOW)`**, **`-Lbuild -lleansvm_jit`** (`include/lean_svm_jit.h`), **Rust drop-in `LiteSVM`**, AND **direct static-PIE execution (`./build/libleansvm_jit.so`)**!
2. **Provably Safe Native x86-64 Machine Code (Lean 4 Formal Verification)**
   - **Zero `#UD` (undefined opcodes)**: canonical x86-64 encoder/decoder roundtrip (`x64_decode_encode_roundtrip`) proven across all 77 instructions, plus `jit_assembled_no_ud` and `elf64_x64_text_no_ud`.
   - **Zero `#DE` / `SIGFPE`**: inline divisor-zero and signed `INT64_MIN / -1` guards (`x64_div64_no_de`, `x64_div32_no_de`, `x64_idiv64_no_de`).
   - **Zero `#GP` / `#PF` / `SIGSEGV` / Sandbox Escape**: overflow-free inline 4-region guest bounds checks (`rodata` read-only, `stack` RW, `heap` RW, `input` RW; `jit_mem_bounds_overflow_free`, `jit_mem_bounds_iff_offsetOf`, `host_readN_in_bounds`).
   - **Zero `#SS` / ROP**: bounded 64-deep shadow call frame stack (`call_frame_in_ctx_bounds`).
   - **Exact Termination & Semantic Refinement**: basic-block CU metering (`cu_metering_terminates`, `sbpf_terminates_within_cu`), bit-exact ALU & branch refinement (`jit_alu64Reg_refines_sbpf`, `jit_jcc64_refines_sbpf`, `jit_jcc32_refines_sbpf`), and ELF security proofs (`elf64_x64_zero_needed`, `elf64_x64_strict_wx`).
3. **Fast Block-Chaining Lazy JIT + Constant-Memory Single Upfront Allocation (`TxWorkspace`)**
   - `JitMode::Eager`: linear `O(N)` single-pass compilation (~3.0 ms for full 91.8 KB `percolator.so`).
   - `JitMode::OnTheFly`: direct native **block-chaining lazy JIT** backed by a strict-`W^X` `NativeArena` (hot self-loops compile to direct relative `jmp`/`jcc`; cross-block jumps & internal `call`/`exit` chain natively via `ctx.callx_table` with ZERO host roundtrips; entry block compiles in **5 µs** on `percolator.so`).
   - **Constant Memory Per Transaction (`TxWorkspace`)**: allocates ALL guest/JIT memory ONCE upfront (`FixedNativeArena` with deterministic reset-on-wrap, `JitContext`, guest stack/heap/input slabs, block-chaining tables, and reusable emitter scratch). Formally proven in Lean 4 (`tx_constant_memory_upfront_alloc`, `jit_host_stack_constant_64`, `fixed_arena_sequence_zero_allocs`) and verified at runtime via a custom `#[global_allocator]` (`tests/zero_alloc_tx.rs`: **`0` heap allocations, `0` reallocs, `0` allocated bytes, `1` upfront `mmap` across 100 transactions**).
4. **Zero-Dependency Rust Validator Engine + Drop-in `LiteSVM` Crate**
   - `cargo check --no-default-features` compiles the complete Rust JIT + SVM engine (`sbpf`, `x64`, `jit`, `elf_so`, `memory`, `syscalls`, `builtins`, `crypto`, `runtime`) with **0 external Cargo crates**.
   - Default `litesvm-compat` feature exposes the drop-in `LiteSVM` API (`litesvm = "0.18.2"` is strictly a `[dev-dependency]` for differential fuzzing).

---

## Quick Start

### 1. Verify All Lean 4 Proofs & Self-Compile `build/libleansvm_jit.so` (Zero External Dependencies)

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

### 2. Verify Zero-Dep Rust Core & Run 600-Program Differential Fuzzer vs Real `litesvm`

```bash
cd crates/lean-svm-jit
cargo check --no-default-features --all-targets
cargo tree --no-default-features -e normal --depth 1   # 0 external crates!
cargo test --release -- --nocapture
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| `LeanSvmJit/Sbpf.lean` | sBPF v0..v3 ISA (exact Agave 4.x / `solana-sbpf 0.26.0` flags), strict ELF64 `.so` loader, static verifier |
| `LeanSvmJit/SbpfSem.lean` | Executable sBPF operational semantics (4-region memory, 64-deep frames, CU meter, syscalls) |
| `LeanSvmJit/X64.lean` | Canonical 77-instruction x86-64 ISA subset, byte encoder, exact decoder, hardware semantics (`#UD`/`#DE`/`#GP`/`#SS`) |
| `LeanSvmJit/X64Proofs.lean` | Formal proofs: `x64_decode_encode_roundtrip`, `x64_encode_injective`, `x64_encode_nonempty` |
| `LeanSvmJit/Jit.lean` | Formally verified 0-spill sBPF → x86-64 JIT (`compileProgram` Eager + `compileBasicBlock` On-the-Fly) |
| `LeanSvmJit/SafetyProofs.lean` | Formal proofs of `#UD`/`#DE`/`#GP`/`#SS`-freedom, CU termination, and ALU/branch refinement |
| `LeanSvmJit/BountyProofs.lean` | 25 end-to-end bounty-chain & constant-memory proofs (full ISA refinement, store isolation, `.rodata` immutability, frame disjointness, exact CU, atomic rollback, `jit_bounty_bridge`, `self_compiled_so_verified`, `tx_constant_memory_upfront_alloc`) |
| `LeanSvmJit/BoundaryProofs.lean` | 14 formal IX & CPI boundary proofs (readonly immutability, owner-only debit/data/owner change, 10 KiB realloc cap, lamport conservation, CPI depth $\le 4$, no signer/writable escalation, PDA domain separation, pre-CPI sync & CU monotonicity, multi-IX induction) |
| `LeanSvmJit/DosAndTlbProofs.lean` | 12 whole-system Safety, Direct-Mapping Software TLB, Loop-Hoisting, RMW CSE, Direct Host Stack, Algorithmic-Complexity DoS, W^X/CFI & Consensus-Determinism theorems (`tlb_2level_sound_refines_unaligned_mapping`, `non_account_shift_dispatch_sound`, `tlb_cow_invalidation_no_stale_ptr`, `jit_linear_code_size_no_jit_bomb`, `jit_cache_wrap_bounded_recompiles_no_livelock`, `jit_exact_step_ooc_refines_per_insn_metering`, `jit_strict_wx_state_machine`, `jit_cfi_callx_and_ret_no_rop`, `jit_cache_and_tlb_oblivious_determinism`, `loop_preheader_hoist_sound`, `rmw_cse_write_guard_sound`, `host_r10_stack_direct_sound`, `tlb_exact_snapshot_no_stale_after_syscall`) |
| `LeanSvmJit/AdversarialProofs.lean` | 8 adversarial whole-system theorems covering **BOTH `JitMode.eager` AND `JitMode.onTheFly` (lazy)**: JIT-cache non-escape across upgrades/evictions/`dirty_overflowed`/versions (`jit_cache_no_escape_cross_program_and_upgrade`), no-RCE/spray/host-escape (`jit_no_rce_spray_or_host_escape_both_modes`), eager==lazy consensus determinism (`jit_eager_lazy_cache_determinism_no_fork`), TLB+CPI/IX/TX boundary isolation (`jit_tlb_cpi_ix_tx_boundary_isolation`), unified anti-DoS (`jit_adversarial_dos_bounds_both_modes`), and `master_adversarial_svm_security` |
| `LeanSvmJit/DirectMapJit.lean` | Bit-exact x86-64 machine-code emitter mirroring Rust `sbpf_jit.rs` Direct Mapping helpers (`LBL_MEM_{LD,ST}_{1,2,4,8}`, `LBL_LOOP_RESOLVE_REGION`, hoisted fast-loop body, RMW CSE guard, direct `[rbp + off]` stack) + raw-byte fetch-decode-execute engine (`stepCode`/`execCode`) |
| `LeanSvmJit/DirectMapProofs.lean` | 11 public (57 total) raw-byte x86-64 Direct Mapping proofs executed directly over the emitted machine-code bytes (`directMap_helpers_no_ud`, `emitted_mem_resolve_helper_exec_sound_and_exact`, `emitted_ldx_and_stx_exec_refines_direct_mapping`, `emitted_rmw_cse_write_guard_exec_sound`, `emitted_loop_resolve_region_helper_exec_sound_and_exact`, `emitted_fast_loop_mem_access_exec_refines_direct_mapping`, `emitted_loop_preheader_arith_guards_exec_sound`, `emitted_direct_host_stack_access_exec_sound`, `emitted_direct_mapping_master_theorem`) — proves zero `#UD`/`#DE`/`#GP`/`#PF`/`#SS`, zero spurious Direct-Mapping exceptions, and exact `UnalignedMemoryMapping` refinement |
| `LeanSvmJit/AgaveDirectMapProofs.lean` | 13 public (19 total) formal **Agave Mainnet Direct Mapping Equivalence** proofs showing **Lazy Trace JIT ≡ Eager JIT ≡ Agave Mainnet `solana-sbpf`** (`UnalignedMemoryMapping` V0–V3 & `AlignedMemoryMapping` V4, COW/realloc `AccessViolationHandler`, exact `StackAccessViolation`/`AccessViolation` classification, `sync_tlb` + `refill_tlb_for_addr` + `TlbSnapshot`, 2-stage `CB_KIND_RESOLVE_ADDR`→`ResolveMemFault`→`CB_KIND_SLOW_MEM` + `ExactStepOoc`, RMW CSE, hoisted loops, `host_r10` direct stack, and multi-step program bisimulation under arbitrary lazy trace schedules: `lazy_trace_equiv_eager_jit_equiv_agave_mainnet`) |
| `equiv-asymmetric-svm/` | Dedicated Lean 4 sub-package (keeping core `lean-svm-jit` 100% zero-dep) proving **machine-checked equivalence directly against [`asymmetric-research/lean-svm`](https://github.com/asymmetric-research/lean-svm)** (`rev = 61170a60b7ce`): emitted x86-64 Direct Mapping helpers ≡ `Svm.Memory` (`DirectMapMemoryEquiv.lean`), **full per-opcode & emitted x86-64 codegen ≡ `Svm.aluEval`/`Svm.pqrEval`/`Svm.negEval`/`Svm.endianEval`/`Svm.Cond.eval{,32}`** across all `v0..v3` version flags, ALU64/32, PQR64/32, NEG, HOR64, LDDW, Endian, and Jcc64/32 (`OpCodegenEquiv.lean`, `x64_jit_full_opcode_refinement_master`), Eager JIT & Lazy Trace JIT ≡ `Svm.run` (`VmJitEquiv.lean`), compositional **Certified Optimizer Pass Framework** (`SvmOptPass`, `ofTraceSimulation`, dynamic multi-tier `SvmOptPass.tiered`, + bit-exact `Svm.aluEval`/`Svm.pqrEval` peephole & power-of-2 strength-reduction proofs in `OptPassFramework.lean`), and automatic transfer of `Svm.Conformance.observe`, `Svm.bpfExecute`, `Svm.run_keeps`, `Svm.SlotBank.commit_conserves`, `Svm.SlotBank.failed_txn_preserves_program`, and ANY DeFi protocol fund-safety invariant (e.g., Percolator, P-Token) (`DeFiFundSafetyTransfer.lean`, `master_asymmetric_svm_jit_opt_equivalence`) |
| `LeanSvmJit/ElfX64.lean` | Pure Lean 4 `-fPIC` x86-64 ELF64 `ET_DYN` linker/emitter + formal `W^X`, `0 DT_NEEDED`, `#UD`-free proofs |
| `LeanSvmJit/SelfCompile.lean` | Self-compiled sBPF→x86-64 JIT, ELF loader, verifier, raw-syscall W^X executor & LiteSVM C ABI |
| `LeanSvmJit/BuildSo.lean` | CLI binary (`lean-svm-jit-build`) emitting `build/libleansvm_jit.so` |
| `include/lean_svm_jit.h` | Zero-dependency C ABI header for `build/libleansvm_jit.so` |
| `tests_c/test_libleansvm_jit.c` | Native `x86_64` C integration test (`-lleansvm_jit` + `dlopen`/`dlsym`) |
| `BENCHMARKS.md` | Full real `x86_64` benchmark tables vs Agave (`solana-sbpf 0.26.0`), zero-alloc `TxWorkspace` results, and `percolator-lean` `.so` compile times |
| `crates/lean-svm-jit/` | Zero-dependency Rust JIT (`TxWorkspace` + `SvmEngine`), drop-in `LiteSVM`, Agave benchmarks (`bench_vs_agave.rs`), `#[global_allocator]` 0-alloc test (`zero_alloc_tx.rs`), IX/CPI security tests (`boundary_security.rs`), & 600-program differential fuzzer |

---

## Real `x86_64` Hardware Benchmarks vs Agave (`solana-sbpf 0.28.0`) & Parrot (`anza-xyz/sbpf parrot/perf`)

### 1. Real Mainnet Transactions inside `solana-sbpf 0.28.0` (CI Run [`46375983524`](https://github.com/aeyakovenko/sbpf/actions/runs/46375983524), `ubuntu-latest` `x86_64`, **0 CU delta** & bit-exact SHA-256 post-state)

Uses `DualMappedLazyArena` (strict W^X RW/RX `memfd_create` aliases, `0` `mprotect`s, 2 ns direct `rel32` backpatching), single-pass in-place lazy emitter + Ball-Larus cold-block skip/branch inversion, pooled preamble reuse, **direct host stack pointer in `rbp` (`r10`) + `r10`-alias propagation**, **bytecode loop address-translation hoisting (`LBL_LOOP_RESOLVE_REGION`)**, **per-block same-address RMW host-pointer CSE**, and **exact zero-collision post-syscall TLB snapshot checking**:

| Real Mainnet Transaction | Metric | Stock Agave JIT | Parrot (`parrot/perf`) | `lean-svm-jit` Eager | **`lean-svm-jit` Lazy (Zero-Cache)** |
| --- | --- | ---: | ---: | ---: | ---: |
| **Pump.fun** (`61,190` CUs, `29ceb80a`, 3 ELFs / 2.1 MiB) | Uncached `jit + 1st` (med) | `8.18 ms` (`5.32 ms`) | `6.87 ms` | `9.59 ms` (`6.96 ms`) | **`1.22 ms` (`0.78 ms` — `8.8×` Parrot)** |
| **Pump.fun** | Warm median | `193.2 µs` | `213.7 µs` | `137.8 µs` | **`136.0 µs` (`1.42×` Agave / `1.57×` Parrot)** |
| **Pump.fun** | Emitted code / batches | `6.88 MB` | `4.26 MB` | `3.10 MB` | **`138 KB` / `222` batches** |
| **Jupiter v6** (`97,094` CUs, `2487c083`, 6 ELFs / 4.5 MiB) | Uncached `jit + 1st` (med) | `14.54 ms` (`11.43 ms`) | `9.83 ms` | `18.13 ms` (`15.77 ms`) | **`3.38 ms` (`2.58 ms` — `3.8×` Parrot)** |
| **Jupiter v6** | Warm median | `541.7 µs` | `582.9 µs` | **`324.3 µs`** | **`325.0 µs` (`1.67×` Agave / `1.79×` Parrot)** |
| **Jupiter v6** | Emitted code / batches | `13.60 MB` | `8.63 MB` | `6.20 MB` | **`459 KB` / `745` batches** |

### 2. Apples-to-Apples Direct Mapping (`UnalignedMemoryMapping`, 10 Accounts × 1 MiB & 165 B + COW, CI Run `46375983524`, `x86_64`)

| Workload (24 regions, prime unaligned offsets) | CUs | Agave JIT | `lean-svm-jit` Eager | **`lean-svm-jit` Lazy (warm)** | **Speedup vs Agave** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **10 × 1 MiB sequential scan+write** (`327,690` mem ops, loop-hoisted) | 1,310,784 | `1,373.9 µs` | **`354.6 µs`** | **`354.6 µs`** (`355.8 µs` cold, `0.7 µs` compile) | **`3.87×`** (`1/327,690` fallbacks) |
| **10 × 165 B small-acct ping-pong** (same 1 MiB page, RMW CSE) | 104,024 | `373.7 µs` | **`45.7 µs`** | `58.9 µs` (`55.4 µs` cold, `0.4 µs` compile) | **`8.18×`** / `6.35×` |
| **10 × 1 MiB random load+store** (`60,000` mem ops, RMW CSE) | 520,006 | `917.4 µs` | **`173.9 µs`** | **`174.7 µs`** | **`5.27×`** / **`5.25×`** |
| **10 × 1 MiB ping-pong** (Parrot: `888.1 µs` / `1.04×` Agave) | 253,976 | `944.5 µs` | `253.1 µs` | **`246.8 µs`** | **`3.83×`** (**`3.60×` Parrot**) |
| **10 × 1 MiB RO → RW COW handler** (`AccessViolationHandler`) | 254,976 | PASS | PASS | PASS | bit-exact (`10` COW redirects) |

### 3. Replay-Stage $N$-Tx Batch Optimizing Lazy JIT (CI Run `46317740085`, `ubuntu-latest` `x86_64`, **0 CU delta** & bit-exact state)

Includes **static `r10` stack BCE**, **intra-block contiguous span RCE**, **input-first probing**, **peepholes (pow2 `div`/`mod` → `shr`/`and`, zeroing `xor`, identity elision)**, **compile-time `const` syscall hashes**, and **trace-batched direct `jmp/jcc rel32` TB backpatching** inside a caller-preallocated fixed-memory `FixedBatchJitCache`:

| Real `x86_64` Batch Workload | Agave Eager Cached | Baseline Lazy | **Optimized Batch Lazy** | **vs Agave** | **vs Base Lazy** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DeFi/Anchor Loop** (300 txs × 60,028 CUs) | 162.6 µs/tx | 34.5 µs/tx | **5.6 µs/tx** | **28.78×** | **6.11×** |
| **REAL Mainnet `spl_token-3.5.0.so`** (200× Transfer, 4,645 CUs) | 114.5 µs/tx | 45.6 µs/tx | **10.7 µs/tx** | **10.70×** | **4.26×** |
| **REAL Mainnet `pinocchio_token_program.so`** (200× Transfer, 76 CUs) | 113.4 µs/tx | 32.7 µs/tx | **4.9 µs/tx** | **23.29×** | **6.71×** |
| **REAL Mainnet `spl_token_2022-11.0.0.so`** (200× Transfer, 1,457 CUs) | 108.5 µs/tx | 43.7 µs/tx | **12.5 µs/tx** | **8.67×** | **3.49×** |

### Single-Tx & Zero-Cache Head-to-Head (CI Run `46308559966`, `ubuntu-latest` `x86_64`)

Measured head-to-head on GitHub Actions `ubuntu-latest` (`x86_64` native hardware JIT for both Agave and `lean-svm-jit`, `tests/bench_vs_agave.rs`, asserting bit-for-bit identical account post-state on every workload — see [`BENCHMARKS.md`](BENCHMARKS.md) for all CI runs and full breakdown):

| Workload (Run `46308559966` `x86_64`) | Agave Eager Cached | `lean-svm-jit` Eager | `lean-svm-jit` Lazy Cached | `lean-svm-jit` Lazy **ZERO-CACHE** |
| --- | ---: | ---: | ---: | ---: |
| **Cold 100 KB ELF** (98 KB, 8,022 blocks, runs 2/8,022) | 436.8 µs *(cold)* | 1,892.6 µs | **345.2 µs (1.27×)** *(192.7 µs / 2.29× in Run 1)* | **345.2 µs (1.27×)** |
| **Hot ALU self-loop** (30,000 iters = 150K CUs) | 44.4 µs | **33.5 µs (1.32×)** | **33.7 µs (1.32×)** | 55.3 µs *(**28.9 µs / 1.01×** in Run 1)* |
| **Multi-block + internal call** (8,000 iters × 4 blocks + call) | 62.9 µs | **44.9 µs (1.40×)** | **57.8 µs (1.09×)** | 142.6 µs |
| **Hot stack + input memory** (10,000 iters = 100K CUs) | 313.2 µs | **51.0 µs (6.15×)** | **51.2 µs (6.12×)** | **78.2 µs (4.00× — beats Agave cached!)** |
| **100 KB ELF warm dispatch** (12,500 slots, 100 handlers) | 16.8 µs | **10.5 µs (1.59×)** | **10.7 µs (1.57×)** | 27.9 µs *(14.8 µs in Run 1)* |

---

## Verification Results

- **Lean 4 Proofs (`lake build`)**: `0` errors, `0` warnings, `0 sorry`, `0` custom axioms (`#print axioms` checked across **124** public / **247** total Lean 4 theorems: x86-64 roundtrip, `#UD`/`#DE`/`#GP`/`#SS`-freedom, ELF security, bounty-bridge, constant-memory, JIT optimizations, IX/CPI boundaries, 2-level unaligned Direct-Mapping TLB + COW invalidation, **raw-byte emitted x86-64 Direct Mapping safety & refinement (`emitted_direct_mapping_master_theorem`)**, **Lazy Trace JIT ≡ Eager JIT ≡ Agave Mainnet Direct Mapping equivalence (`lazy_trace_equiv_eager_jit_equiv_agave_mainnet`)** across both `UnalignedMemoryMapping` (V0–V3) and `AlignedMemoryMapping` (V4), COW/realloc `AccessViolationHandler`, exact `TlbSnapshot` post-syscall invalidation, 2-stage `ResolveMemFault`/`ExactStepOoc`, loop hoisting, RMW CSE, direct host stack `rbp`, linear $O(N)$ anti-JIT-bomb, arena-wrap livelock freedom, strict `W^X`, `callx`/`ret` CFI, AND adversarial whole-system security covering both `Eager` and `OnTheFly`).
- **Machine-Checked Equivalence to [`asymmetric-research/lean-svm`](https://github.com/asymmetric-research/lean-svm) (`cd equiv-asymmetric-svm && lake build`)**: `346/346` jobs, `0` errors, `0` warnings, `0 sorry`, `0` custom axioms (`[propext, Classical.choice, Quot.sound]` on `master_asymmetric_svm_jit_opt_equivalence`). Proves emitted x86-64 Direct Mapping ≡ `Svm.Memory`, full per-opcode emitted x86-64 codegen ≡ `Svm.aluEval`/`Svm.pqrEval`/`Svm.endianEval`/`Svm.Cond.eval{,32}` (`x64_jit_full_opcode_refinement_master`), Lazy Trace JIT ≡ Eager JIT ≡ `Svm.run` (`v0..v4`), compositional `SvmOptPass` + dynamic adaptive tiering (`SvmOptPass.tiered`) + bit-exact `Svm.aluEval`/`Svm.pqrEval` strength reduction, exact `Svm.Conformance.observe` & `Svm.bpfExecute` agreement, and 1-to-1 transfer of `Svm.SlotBank.commit_conserves`, `Svm.SlotBank.failed_txn_preserves_program`, `Svm.run_keeps`, and ANY DeFi user-fund / solvency invariant (Percolator, P-Token, AMMs, vaults).
- **`solana-sbpf 0.28.0` Drop-In Integration ([`aeyakovenko/sbpf`](https://github.com/aeyakovenko/sbpf))**: full `V0..=V4` ISA + 2-level unaligned `UnalignedMemoryMapping` software TLB + COW `AccessViolationHandler` + exact zero-collision post-syscall TLB snapshot + loop address-translation hoisting + RMW CSE + direct host stack `rbp` — **436/436** official `solana-sbpf` tests pass on real `x86_64` CI across `SBPF_JIT_BACKEND=lean|lean-lazy|agave`, **`3.83×–8.18×` faster** than Agave's JIT on unaligned Direct-Mapping benchmarks (`99.96%–100.00%` inline hit rate), **`1.42×–1.67×` faster** than Agave (`1.57×–1.79×` faster than Parrot) warm on real mainnet Pump.fun & Jupiter v6, and **`3.8×–8.8×` faster** than Parrot uncached with zero cache.
- **DoS-Immune Caller-Preallocated Fixed Batch Cache (`FixedBatchJitCache`, `tests/zero_alloc_batch_dos.rs`)**: non-growable `Box<[T]>` pools + 1 upfront W^X `FixedNativeArena` + `MAX_TRACE_INSNS = 512` giant-block chunking — verified under a custom `#[global_allocator]` across 64 programs thrashing an 8-slot cache (250 LRU evictions), mid-batch upgrades, pool wraps, and a 20,000-insn branchless DoS block: **`allocs = 0`, `reallocs = 0`, `alloc_bytes = 0`, `mmaps = 1`, `warm_mprotects = 0`**.
- **Constant Memory Per Tx (`tests/zero_alloc_tx.rs`)**: `100` full transactions (50 cached + 50 zero-code-cache lazy JIT) + tiny 4 KiB wrap stress test under a custom `#[global_allocator]` on real `x86_64` — **`0` heap allocations, `0` reallocs, `0` allocated bytes, `1` upfront `mmap` total (`64.9 µs/tx`)**.
- **IX & CPI Boundary Security (`tests/boundary_security.rs`)**: atomic rollback on read-only/external/unbalanced/realloc violations, duplicate account privilege union & sync, pre-CPI lamport-forging block, signer/writable escalation blocks, and CPI depth $\ge 5$ block.
- **Self-Compiled `-fPIC` Shared Library (`build/libleansvm_jit.so`)**: `25,272` bytes (`18,224` B `.text`, `3,047` proven x86-64 instructions, `0` `#UD` verified by both Lean 4 & `llvm-mc`, `0` `DT_NEEDED`, strict `W^X`, NX `PT_GNU_STACK`).
- **Lean ↔ Rust Bit-for-Bit Conformance (`tests/conformance_and_safety.rs`)**: 100% identical x86-64 machine-code bytes across **all 9 Direct Mapping helpers** (`lean_rust_direct_map_helpers_bit_exact`: `LBL_MEM_{LD,ST}_{1,2,4,8}` + `LBL_LOOP_RESOLVE_REGION`), exact `SbpfJitContext` & `TlbEntry` ABI offsets (`sbpf_jit_context_abi_offsets_match_lean`), synthetic tests, and all 8 real production `percolator-lean` `.so` ELFs (`percolator.so`: 11,427 slots, 3,728 blocks — Eager `3,040 µs` vs On-the-Fly entry `5 µs`).
- **Exact CU & Real Mainnet Program Parity vs Agave 4.x (`litesvm = "0.18.2"` / `solana-sbpf 0.26.0`, `tests/diff_1000_programs_cu.rs`)**:
  - **67/67 real Solana mainnet `.so` ELFs** loaded, verified, JIT-compiled, and executed head-to-head (`201/201` runs, **0 CU delta**, **0 load/exec mismatches**): all 9 `litesvm` mainnet programs (`spl_token-3.5.0`, `pinocchio_token_program`, `spl_token_2022-11.0.0`, `spl_associated_token_account-1.1.1`, `spl_memo-1.0.0`, `spl_memo-4.0.0`, `address_lookup_table`, `core_bpf_stake-1.0.1`, `core_bpf_stake-5.0.0`) + **58 live mainnet top programs** (`jupiter_v6`, `jupiter_perps`, `raydium_amm_v4`, `raydium_clmm`, `orca_whirlpool`, `meteora_dlmm`, `kamino_lending`, `drift_v2`, `mango_v4`, `zeta_v2`, `marginfi_v2`, `marinade_finance`, `jito_stake_pool`, `sanctum_s_controller`, `phoenix_v1`, `openbook_v2`, `pump_fun`, `pump_swap`, `metaplex_token_meta`, `squads_v4`, `pyth_receiver`, `wormhole_core`, `debridge_dln`, `light_system`, etc.).
  - **Full state-mutating real mainnet transactions (0 CU delta & bit-exact state)**:
    - `spl_token-3.5.0.so`: `InitMint=2920`, `InitAcc=4501`, `MintTo=4492`, `Transfer=4645`, `Burn=4707` CUs
    - `pinocchio_token_program.so`: `InitMint=87`, `InitAcc=150`, `MintTo=119`, `Transfer=76`, `Burn=123` CUs
    - `spl_token_2022-11.0.0.so`: `InitMint=1388`, `InitAcc=1895`, `MintTo=1282`, `Transfer=1457`, `Burn=1371` CUs
    - `spl_associated_token_account-1.1.1.so`: `CreateATA` (PDA derivation + 4 nested `sol_invoke_signed_rust` CPIs into `spl_token-3.5.0.so` & `SystemProgram`) = **`20275` CUs**
    - `spl_memo-4.0.0.so`: `SignedMemo=513` CUs
  - **25/25 Solana syscall exact-CU matrix scenarios** (`sol_log_*`, `sol_mem*`, `sol_sha256`, `sol_keccak256`, `sol_get_*_sysvar`, `sol_try_find_program_address`, `sol_*_return_data`, `sol_get_stack_height`, `sol_invoke_signed_c/rust`) — **0 CU delta & bit-exact output**.
  - **1,000/1,000 diverse sBPF v0 + v3 programs** × 2 modes (`Eager` + `OnTheFly` = `2,000` JIT runs) — **0 CU divergences, 0 state divergences**.
- **Differential Fuzzing vs Real `litesvm = "0.18.2"` (`tests/diff_fuzz_litesvm.rs`)**:
  - `500/500` random sBPF v3 programs × 2 modes (`Eager` + `OnTheFly`) = `1,000` JIT runs — **0 CU divergences, 0 state divergences**.
  - `100/100` random sBPF v3 programs via **self-compiled `build/libleansvm_jit.so`** — **0 divergences**.
  - Adversarial safety suite (`div64/0`, `mod32/0`, `sdiv64(INT64_MIN, -1)`, OOB wraparound read, `.rodata` write, infinite loop OOC, 65-deep recursion, `factorial(10)`, syscalls, System transfer, real `matcher.so`) — **0 hardware traps, 0 divergences**.
