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
3. **Fast Eager `O(N)` & On-the-Fly Lazy Basic-Block JIT**
   - `JitMode::Eager`: linear `O(N)` single-pass compilation (~5 ms for full 91.8 KB `percolator.so`).
   - `JitMode::OnTheFly`: lazy basic-block JIT (~73 µs cold-start for `percolator.so` entry block — **68× faster cold start**; cold blocks are never compiled).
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
| `LeanSvmJit/ElfX64.lean` | Pure Lean 4 `-fPIC` x86-64 ELF64 `ET_DYN` linker/emitter + formal `W^X`, `0 DT_NEEDED`, `#UD`-free proofs |
| `LeanSvmJit/SelfCompile.lean` | Self-compiled sBPF→x86-64 JIT, ELF loader, verifier, raw-syscall W^X executor & LiteSVM C ABI |
| `LeanSvmJit/BuildSo.lean` | CLI binary (`lean-svm-jit-build`) emitting `build/libleansvm_jit.so` |
| `include/lean_svm_jit.h` | Zero-dependency C ABI header for `build/libleansvm_jit.so` |
| `tests_c/test_libleansvm_jit.c` | Native `x86_64` C integration test (`-lleansvm_jit` + `dlopen`/`dlsym`) |
| `crates/lean-svm-jit/` | Zero-dependency Rust JIT & drop-in `LiteSVM` crate + `elf_so` loader + 600-program differential fuzzer |

---

## Verification Results

- **Lean 4 Proofs (`lake build`)**: `0` errors, `0` warnings, `0 sorry`, `0` custom axioms (`#print axioms` checked in CI).
- **Self-Compiled `-fPIC` Shared Library (`build/libleansvm_jit.so`)**: `25,272` bytes (`18,224` B `.text`, `3,047` proven x86-64 instructions, `0` `#UD` verified by both Lean 4 & `llvm-mc`, `0` `DT_NEEDED`, strict `W^X`, NX `PT_GNU_STACK`).
- **Lean ↔ Rust Bit-for-Bit Conformance**: 100% identical x86-64 machine-code bytes across synthetic tests and all 8 real production `percolator-lean` `.so` ELFs (`percolator.so`: 11,433 slots, 3,728 blocks — Eager `4,956 µs` vs On-the-Fly entry `73 µs`).
- **Differential Fuzzing vs Real `litesvm = "0.18.2"`**:
  - `500/500` random sBPF v3 programs × 2 modes (`Eager` + `OnTheFly`) = `1,000` JIT runs — **0 divergences**.
  - `100/100` random sBPF v3 programs via **self-compiled `build/libleansvm_jit.so`** — **0 divergences**.
  - Adversarial safety suite (`div64/0`, `mod32/0`, `sdiv64(INT64_MIN, -1)`, OOB wraparound read, `.rodata` write, infinite loop OOC, 65-deep recursion, `factorial(10)`, syscalls, System transfer, real `matcher.so`) — **0 hardware traps, 0 divergences**.
