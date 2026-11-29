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
| `LeanSvmJit/ElfX64.lean` | Pure Lean 4 `-fPIC` x86-64 ELF64 `ET_DYN` linker/emitter + formal `W^X`, `0 DT_NEEDED`, `#UD`-free proofs |
| `LeanSvmJit/SelfCompile.lean` | Self-compiled sBPF→x86-64 JIT, ELF loader, verifier, raw-syscall W^X executor & LiteSVM C ABI |
| `LeanSvmJit/BuildSo.lean` | CLI binary (`lean-svm-jit-build`) emitting `build/libleansvm_jit.so` |
| `include/lean_svm_jit.h` | Zero-dependency C ABI header for `build/libleansvm_jit.so` |
| `tests_c/test_libleansvm_jit.c` | Native `x86_64` C integration test (`-lleansvm_jit` + `dlopen`/`dlsym`) |
| `crates/lean-svm-jit/` | Zero-dependency Rust JIT (`TxWorkspace` + `SvmEngine`), drop-in `LiteSVM`, Agave benchmarks (`bench_vs_agave.rs`), `#[global_allocator]` 0-alloc test (`zero_alloc_tx.rs`), & 600-program differential fuzzer |

---

## Real `x86_64` Hardware Benchmarks vs Agave (`litesvm 0.18.2` / `solana-sbpf 0.26.0`)

Measured head-to-head on GitHub Actions `ubuntu-latest` (`x86_64` native hardware JIT for both Agave and `lean-svm-jit`, `tests/bench_vs_agave.rs`, asserting bit-for-bit identical account post-state on every workload):

| Workload | Agave Eager Cached | `lean-svm-jit` Eager | `lean-svm-jit` Lazy Cached | `lean-svm-jit` Lazy **ZERO-CACHE** |
| --- | ---: | ---: | ---: | ---: |
| **Cold 100 KB ELF** (98 KB, 8,022 blocks, runs 2/8,022) | 441.5 µs *(cold)* | 1,410.4 µs | **192.7 µs (2.29× faster)** | **192.7 µs (2.29× faster)** |
| **Hot ALU self-loop** (30,000 iters = 150K CUs) | 29.1 µs | **23.0 µs (1.27×)** | **22.9 µs (1.27×)** | **28.9 µs (1.01× — beats Agave cached!)** |
| **Hot stack + input memory** (10,000 iters = 100K CUs) | 208.8 µs | **39.7 µs (5.26×)** | **38.0 µs (5.49×)** | **53.6 µs (3.90× — beats Agave cached!)** |
| **100 KB ELF warm dispatch** (12,500 slots, 100 handlers) | 13.5 µs | **9.9 µs (1.36×)** | **9.6 µs (1.41×)** | 14.8 µs (0.91×) |
| **Multi-block + internal call** (8,000 iters × 4 blocks + call) | 40.8 µs | **33.5 µs (1.22×)** | 57.7 µs (0.71×) | 80.8 µs (0.51×) |

---

## Verification Results

- **Lean 4 Proofs (`lake build`)**: `0` errors, `0` warnings, `0 sorry`, `0` custom axioms (`#print axioms` checked across all 41 core, safety, ELF, bounty-bridge, and constant-memory theorems in CI).
- **Constant Memory Per Tx (`tests/zero_alloc_tx.rs`)**: `100` full transactions (50 cached + 50 zero-code-cache lazy JIT) + tiny 4 KiB wrap stress test under a custom `#[global_allocator]` — **`0` heap allocations, `0` reallocs, `0` allocated bytes, `1` upfront `mmap` total**.
- **Self-Compiled `-fPIC` Shared Library (`build/libleansvm_jit.so`)**: `25,272` bytes (`18,224` B `.text`, `3,047` proven x86-64 instructions, `0` `#UD` verified by both Lean 4 & `llvm-mc`, `0` `DT_NEEDED`, strict `W^X`, NX `PT_GNU_STACK`).
- **Lean ↔ Rust Bit-for-Bit Conformance**: 100% identical x86-64 machine-code bytes across synthetic tests and all 8 real production `percolator-lean` `.so` ELFs (`percolator.so`: 11,427 slots, 3,728 blocks — Eager `3,040 µs` vs On-the-Fly entry `5 µs`).
- **Differential Fuzzing vs Real `litesvm = "0.18.2"`**:
  - `500/500` random sBPF v3 programs × 2 modes (`Eager` + `OnTheFly`) = `1,000` JIT runs — **0 divergences**.
  - `100/100` random sBPF v3 programs via **self-compiled `build/libleansvm_jit.so`** — **0 divergences**.
  - Adversarial safety suite (`div64/0`, `mod32/0`, `sdiv64(INT64_MIN, -1)`, OOB wraparound read, `.rodata` write, infinite loop OOC, 65-deep recursion, `factorial(10)`, syscalls, System transfer, real `matcher.so`) — **0 hardware traps, 0 divergences**.
