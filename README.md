# lean-svm-jit

A **provably safe, zero-dependency** Solana sBPF (`v0..v3`) → native **x86-64 JIT compiler** and **drop-in `LiteSVM` replacement**, formally verified in Lean 4 (`0 sorry`, `0` custom axioms, `0` external Lean dependencies).

Designed to be succinct, easy to audit, fast enough to JIT **on the fly as basic blocks execute**, and clean enough to drop directly into a Solana validator or test harness.

---

## Highlights

- **Zero External Dependencies (`--no-default-features`)**:
  - The core Rust validator engine (`sbpf`, `x64`, `jit`, `memory`, `syscalls`, `builtins`, `crypto`, `runtime::SvmEngine`) has **0 external Cargo dependencies** — no LLVM, no Cranelift, no `solana_sbpf`, no `libc`, no crypto crates (includes pure-Rust FIPS 180-4 SHA-256, Murmur3-32, and Ed25519 curve PDA verification).
  - Enable the default `litesvm-compat` feature for a drop-in `LiteSVM` replacement (`LiteSVM::new()`, `add_program`, `set_account`, `get_account`, `airdrop`, `send_transaction`, `simulate_transaction`, `set_sysvar`/`get_sysvar`, `warp_to_slot`, `latest_blockhash`, `expire_blockhash`).
- **Two Verified JIT Compilation Modes (`JitMode`)**:
  - **`JitMode::OnTheFly` (default)**: Lazy basic-block JIT — compiles ONLY the basic blocks actually reached by execution on first hit and caches them. Cold code in large programs is **never compiled**.
  - **`JitMode::Eager`**: Single-pass `O(N)` linear whole-program native x86-64 compiler with direct `jmp`/`jcc` threading.
- **Bit-for-Bit Lean 4 ↔ Rust Conformance**:
  - The Lean 4 verified compiler ([`LeanSvmJit/Jit.lean`](LeanSvmJit/Jit.lean)) and the Rust runtime compiler ([`crates/lean-svm-jit/src/jit.rs`](crates/lean-svm-jit/src/jit.rs)) emit **bit-for-bit identical x86-64 machine code**, tested across synthetic programs and all 8 real production `percolator-lean` `.so` ELFs (up to 91.8 KB / 11,433 instructions / 1.48 MB native x86-64).
- **Zero-Spill 16-Register Allocation**:
  - All 11 sBPF registers live permanently in native x86-64 registers (`r0→r8, r1→rdi, r2→rsi, r3→r9, r4→r10, r5→r11, r6→rbx, r7→r12, r8→r13, r9→r14, r10→rbp`), with `r15` pinned immutably to `ctx: *mut JitContext`, `rsp` 16-byte aligned, and `rax/rcx/rdx` as scratch.
- **Native Hardware Execution + Cross-Arch Verification**:
  - On `x86_64` Unix: allocates W^X pages (`RW` → `RX` via direct `mmap`/`mprotect`) and executes the verified native x86-64 machine code directly on hardware.
  - On non-`x86_64` hosts (e.g. `aarch64`): executes the **exact emitted x86-64 machine-code bytes** through the verified x86-64 decoder/executor with explicit `#UD`/`#DE`/`#GP`/`#SS` trap detection.

---

## Formal Safety & Refinement Proofs (Lean 4)

All proofs compile with `lake build` (**0 `sorry`**, **0 custom axioms**, **0 warnings**, **0 external Lean packages**):

| Module | Theorem | Property Proven |
|---|---|---|
| [`X64Proofs.lean`](LeanSvmJit/X64Proofs.lean) | `x64_decode_encode_roundtrip` | Every emitted x86-64 instruction uniquely decodes back to itself (zero `#UD`) |
| [`X64Proofs.lean`](LeanSvmJit/X64Proofs.lean) | `x64_encode_injective` | Canonical x86-64 encoding is injective |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `mapReg_injective`, `mapReg_disjoint_runtime` | All 11 guest registers are pairwise distinct and disjoint from `r15` (`ctx`), `rsp`, and scratch regs |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `jit_assembled_no_ud` | Every instruction in Eager and On-the-Fly assembled output decodes cleanly (zero `#UD`) |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `x64_div64_no_de`, `x64_div32_no_de`, `x64_idiv64_no_de` | Inline guards prevent hardware `#DE` (SIGFPE) for all 64/32-bit inputs incl. `0` and `INT_MIN / -1` |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `jit_mem_bounds_overflow_free`, `jit_mem_bounds_iff_offsetOf`, `host_readN_in_bounds` | Inline 4-region bounds checks are 64-bit overflow-free, match guest semantics iff, block RO writes, and prevent `#GP`/`#PF` (SIGSEGV) without guard-page UB |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `call_frame_in_ctx_bounds` | Shadow call frames (`depth < 64`) stay strictly inside `JitContext` (zero `#SS` / ROP) |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `cu_metering_terminates`, `sbpf_terminates_within_cu` | Basic-block CU deduction guarantees bounded termination (no infinite loops) |
| [`SafetyProofs.lean`](LeanSvmJit/SafetyProofs.lean) | `jit_jcc64_refines_sbpf`, `jit_jcc32_refines_sbpf`, `jit_alu64Reg_refines_sbpf` | Bit-exact semantic refinement of all 11 64-bit & 32-bit sBPF branch predicates and ALU64 ops |

---

## Benchmarks (Real Production sBPF v3 ELFs)

Measured with `cargo test --release --test conformance_and_safety -- --nocapture` (every program bit-for-bit verified against Lean 4):

| Program (`.so`) | sBPF Slots | Basic Blocks | Eager JIT Size | Eager Compile | On-the-Fly (entry block) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `evil_matcher.so` | 156 | 52 | 22,652 B | 70 µs | 441 B (**3 µs**) | **23x** |
| `matcher.so` | 743 | 256 | 70,690 B | 202 µs | 770 B (**9 µs**) | **22x** |
| `limit_matcher.so` | 1,768 | 631 | 200,452 B | 599 µs | 441 B (**18 µs**) | **33x** |
| `oracle_adapter.so` | 2,503 | 823 | 267,519 B | 820 µs | 441 B (**24 µs**) | **34x** |
| `percolator_vault.so` | 2,499 | 725 | 309,976 B | 981 µs | 441 B (**25 µs**) | **39x** |
| `reward_module.so` | 2,547 | 773 | 296,107 B | 870 µs | 441 B (**25 µs**) | **35x** |
| `oracle_amm_matcher.so` | 3,007 | 967 | 387,288 B | 1,347 µs | 441 B (**45 µs**) | **30x** |
| `percolator.so` (91.8 KB) | 11,433 | 3,728 | 1,477,921 B | 5,141 µs | 441 B (**107 µs**) | **48x** |

---

## Quick Start

### 1. Drop-In `LiteSVM` Usage (Rust)

```rust
use lean_svm_jit::{JitMode, LiteSVM};

let mut svm = LiteSVM::new().with_jit_mode(JitMode::OnTheFly);
svm.airdrop(&payer.pubkey(), 1_000_000_000).unwrap();
svm.add_program(program_id, &elf_bytes).unwrap();
let meta = svm.send_transaction(tx).unwrap();
```

### 2. Zero-Dependency Validator Engine (`--no-default-features`)

```bash
cd crates/lean-svm-jit
cargo check --no-default-features
```

### 3. Verify Lean 4 Proofs & Run Differential Fuzzer against `litesvm`

```bash
# Build Lean 4 formal proofs & conformance CLI
lake build

# Run Lean↔Rust bit-for-bit conformance + 500-program LiteSVM differential fuzzer
cd crates/lean-svm-jit
cargo test --release -- --nocapture
```

---

## Repository Layout

```text
LeanSvmJit/
  Sbpf.lean            # sBPF v0..v3 ISA, ELF64 loader, static verifier, basic-block partitioner
  SbpfSem.lean         # Formal executable sBPF v0..v3 operational semantics
  X64.lean             # Canonical x86-64 ISA, encoder, decoder, and hardware semantics (explicit traps)
  X64Proofs.lean       # Codec roundtrip & injectivity proofs (zero #UD)
  Jit.lean             # Verified Eager & On-the-Fly sBPF → x86-64 JIT compiler
  SafetyProofs.lean    # Formal #UD/#DE/#GP/#SS-freedom, CU termination & refinement proofs
  Conformance.lean     # CLI emitting exact x86-64 machine code for Lean↔Rust conformance
crates/lean-svm-jit/
  src/
    crypto.rs          # Zero-dep SHA-256, Murmur3-32, Ed25519 PDA curve check, FNV-1a
    sbpf.rs            # 1:1 mirror of LeanSvmJit/Sbpf.lean
    x64.rs             # 1:1 mirror of LeanSvmJit/X64.lean + W^X mmap native x86-64 executor
    jit.rs             # 1:1 mirror of LeanSvmJit/Jit.lean (Eager + On-the-Fly lazy JIT)
    memory.rs          # Exact Solana 4-region VM memory & BPF parameter ABI
    syscalls.rs        # Solana syscall trampoline (log, sha256, memcpy/set/cmp, clock/rent, PDA, CPI)
    builtins.rs        # System, ComputeBudget, SPL Token, Token-2022, ATA builtins
    runtime.rs         # Zero-dep SvmEngine + drop-in LiteSVM compatibility layer
  tests/
    conformance_and_safety.rs  # ABI offsets, exhaustive x64 codec, Lean↔Rust byte conformance, llvm-mc
    diff_fuzz_litesvm.rs       # 500-program differential fuzzer + adversarial traps vs real litesvm 0.18.2
```
