# Real `x86_64` Benchmarks: `lean-svm-jit` vs Agave (`solana-sbpf 0.26.0`)

All numbers below were measured on real `x86_64` Linux hardware (GitHub Actions `ubuntu-latest`, `cargo test --release -- --nocapture`), where **both** Agave (`litesvm = "0.18.2"` / `solana-sbpf 0.26.0`) and `lean-svm-jit` execute native `x86_64` JIT machine code. Every benchmark asserts **bit-for-bit identical post-state account data** against Agave before reporting timings.

Reproduce locally on any `x86_64` Linux machine:
```bash
cd crates/lean-svm-jit
cargo test --release --test bench_vs_agave -- --nocapture
cargo test --release --no-default-features --test zero_alloc_tx -- --nocapture
cargo test --release --test conformance_and_safety -- --nocapture
```

---

## 1. Head-to-Head Native `x86_64` Execution vs Agave Eager Cached JIT

### CI Run `46308559966` (commit `2c8f08b`, `ubuntu-latest` `x86_64`)

| Workload | Agave Eager Cached | `lean-svm-jit` Eager | `lean-svm-jit` Lazy Cached | `lean-svm-jit` Lazy **ZERO-CACHE** |
| --- | ---: | ---: | ---: | ---: |
| **Cold 100 KB ELF** (98,392 B, 8,022 blocks; lazy compiles `2/8,022`) | 436.8 µs *(cold)* | 1,892.6 µs (0.23×) | **345.2 µs (1.27× faster)** | **345.2 µs (1.27× faster)** |
| **Hot ALU self-loop** (30,000 iters = 150K CUs) | 44.4 µs | **33.5 µs (1.32× faster)** | **33.7 µs (1.32× faster)** | 55.3 µs (0.80×) |
| **Multi-block + internal call** (8,000 iters × 4 blocks + `call`/`exit`) | 62.9 µs | **44.9 µs (1.40× faster)** | **57.8 µs (1.09× faster)** | 142.6 µs (0.44×) |
| **Hot stack + input memory** (10,000 iters = 100K CUs) | 313.2 µs | **51.0 µs (6.15× faster)** | **51.2 µs (6.12× faster)** | **78.2 µs (4.00× faster than Agave cached!)** |
| **100 KB ELF warm dispatch** (12,500 slots, 100 handlers) | 16.8 µs | **10.5 µs (1.59× faster)** | **10.7 µs (1.57× faster)** | 27.9 µs (0.60×) |

### CI Run `46307672759` (commit `b2fe226`, `ubuntu-latest` `x86_64`)

| Workload | Agave Eager Cached | `lean-svm-jit` Eager | `lean-svm-jit` Lazy Cached | `lean-svm-jit` Lazy **ZERO-CACHE** |
| --- | ---: | ---: | ---: | ---: |
| **Cold 100 KB ELF** (98,392 B, 8,022 blocks; lazy compiles `2/8,022`) | 441.5 µs *(cold)* | 1,410.4 µs (0.31×) | **192.7 µs (2.29× faster)** | **192.7 µs (2.29× faster)** |
| **Hot ALU self-loop** (30,000 iters = 150K CUs) | 29.1 µs | **23.0 µs (1.27× faster)** | **22.9 µs (1.27× faster)** | **28.9 µs (1.01× — beats Agave cached!)** |
| **Multi-block + internal call** (8,000 iters × 4 blocks + `call`/`exit`) | 40.8 µs | **33.5 µs (1.22× faster)** | 57.7 µs (0.71×) | 80.8 µs (0.51×) |
| **Hot stack + input memory** (10,000 iters = 100K CUs) | 208.8 µs | **39.7 µs (5.26× faster)** | **38.0 µs (5.49× faster)** | **53.6 µs (3.90× faster than Agave cached!)** |
| **100 KB ELF warm dispatch** (12,500 slots, 100 handlers) | 13.5 µs | **9.9 µs (1.36× faster)** | **9.6 µs (1.41× faster)** | 14.8 µs (0.91×) |

### Why `lean-svm-jit` Beats Agave
1. **Zero-spill 16-register allocation**: all 11 sBPF registers (`r0..r10`) stay permanently live in native x86-64 registers (`r8, rdi, rsi, r9, r10, r11, rbx, r12, r13, r14, rbp`) with `r15 = ctx`.
2. **Inline 4-region bounds check (5–6× faster memory loops)**: stack (`rIdx = 0`) and input (`rIdx = 1`) hit on the first 1–2 inline integer comparisons without calling Agave's memory-region translation helper or relying on guard-page `SIGSEGV` handlers.
3. **Direct block-chaining lazy W^X `NativeArena`**: self-loops compile to direct relative `jmp`/`jcc` (0 overhead vs Eager); cross-block transfers, `callImm`, `callx`, and nested `exit` chain directly through `ctx.callx_table` with zero host roundtrips and zero `mmap`/`munmap` per block.

---

## 2. Constant-Memory Single-Upfront-Allocation Benchmark (`tests/zero_alloc_tx.rs`)

Measured on real `x86_64` hardware (CI Run `46308559966`) under a custom `#[global_allocator]` counting every `alloc` / `realloc` call (`--no-default-features`, 0 external crates):

| Test | Transactions | Lazy Blocks Compiled | Heap `allocs` | Heap `reallocs` | Allocated Bytes | Total `mmap`s | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **100 full txs** (50 cached + 50 zero-code-cache reset, 2,000-iter multi-block+call+stack loop) | 100 | 408 | **0** | **0** | **0 B** | **1** *(upfront)* | **64.9 µs / tx** |
| **Adversarial 4 KiB tiny-arena wrap** (`wraps = 20`, `used = 788 / 4096 B`) | 10 | — | **0** | **0** | **0 B** | **1** *(upfront)* | — |

---

## 3. Real Production `percolator-lean` `.so` Compilation Times (`tests/conformance_and_safety.rs`)

Bit-for-bit verified between Lean 4 (`LeanSvmJit/Jit.lean`) and Rust (`crates/lean-svm-jit/src/jit.rs`):

| Program (`.so`) | sBPF Slots | Basic Blocks | Eager Code Size | Eager Compile | On-the-Fly Entry Block | On-the-Fly Compile | Cold-Start Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `percolator.so` | 11,427 | 3,728 | 1,476,922 B | 3,040 µs | 476 B | **5 µs** | **608×** |
| `oracle_amm_matcher.so` | 3,007 | 967 | 387,288 B | 855 µs | 476 B | **4 µs** | **214×** |
| `reward_module.so` | 2,547 | 773 | 296,107 B | 562 µs | 476 B | **2 µs** | **281×** |
| `oracle_adapter.so` | 2,503 | 823 | 267,519 B | 586 µs | 476 B | **3 µs** | **195×** |
| `percolator_vault.so` | 2,499 | 725 | 309,976 B | 637 µs | 476 B | **3 µs** | **212×** |
| `limit_matcher.so` | 1,768 | 631 | 200,452 B | 371 µs | 476 B | **1 µs** | **371×** |
| `matcher.so` | 743 | 256 | 70,690 B | 145 µs | 805 B | **2 µs** | **73×** |
| `evil_matcher.so` | 156 | 52 | 22,652 B | 56 µs | 476 B | **1 µs** | **56×** |
