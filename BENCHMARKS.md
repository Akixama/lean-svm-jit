# Real `x86_64` Benchmarks: `lean-svm-jit` vs Agave (`solana-sbpf 0.26.0`)

All numbers below were measured on real `x86_64` Linux hardware (GitHub Actions `ubuntu-latest`, `cargo test --release -- --nocapture`), where **both** Agave (`litesvm = "0.18.2"` / `solana-sbpf 0.26.0`) and `lean-svm-jit` execute native `x86_64` JIT machine code. Every benchmark asserts **bit-for-bit identical post-state account data** against Agave before reporting timings.

Reproduce locally on any `x86_64` Linux machine:
```bash
cd crates/lean-svm-jit
cargo test --release --test bench_batch_replay -- --nocapture
cargo test --release --test bench_vs_agave -- --nocapture
cargo test --release --no-default-features --test zero_alloc_batch_dos -- --nocapture
cargo test --release --no-default-features --test zero_alloc_tx -- --nocapture
cargo test --release --test conformance_and_safety -- --nocapture
```

---

## 0A. Real Mainnet Transactions (Pump.fun & Jupiter v6) & Direct Mapping (`UnalignedMemoryMapping`) inside `solana-sbpf 0.28.0`

Measured on real `x86_64` Linux hardware inside [`aeyakovenko/sbpf`](https://github.com/aeyakovenko/sbpf) (**CI Run [`46375983524`](https://github.com/aeyakovenko/sbpf/actions/runs/46375983524/job/141703488944)**, `lean-svm-jit` `b79f99d` / `sbpf` `fee25a5`, `ubuntu-latest` `x86_64`) against stock Agave (`solana-sbpf 0.28.0`) and Parrot (`anza-xyz/sbpf parrot/perf`). Includes dual-mapped W^X `DualMappedLazyArena` (0 `mprotect`s), single-pass lazy emitter + Ball-Larus cold-block skip/branch inversion, pooled preamble reuse, **direct host stack `rbp` (`r10`) + `r10`-alias propagation**, **bytecode loop address-translation hoisting (`LBL_LOOP_RESOLVE_REGION`)**, **per-block same-address RMW CSE (`last_mem_rax`)**, and **exact zero-collision post-syscall TLB snapshots**.

### Real Mainnet Transactions (`bench_mainnet_pump_jup_sbpf` & `bench_parrot_pump_jup`, bit-exact CUs & SHA-256 post-state)

| Real Mainnet Tx | Backend | CUs | Digest | Cold `jit + 1st` (`uncached_med`) | Warm Median | Emitted Code | Lazy Batches |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Pump.fun** (3 ELFs / 2.1 MiB) | Agave (`solana-sbpf`) | 61,190 | `29ceb80a` | `8.18 ms` (`5.32 ms`) | `193.2 µs` | `6,882,951 B` | — |
| **Pump.fun** | Parrot (`parrot/perf`) | 61,190 | `29ceb80a` | `6.87 ms` | `213.7 µs` | `4,261,476 B` | — |
| **Pump.fun** | `lean-svm-jit` Eager | 61,190 | `29ceb80a` | `9.59 ms` (`6.96 ms`) | `137.8 µs` (`1.40×` Agave) | `3,103,585 B` | — |
| **Pump.fun** | **`lean-svm-jit` Lazy** | **61,190** | **`29ceb80a`** | **`1.22 ms` (`0.78 ms` — `8.8×` Parrot)** | **`136.0 µs` (`1.42×` Agave / `1.57×` Parrot)** | **`138,022 B`** | **`222`** |
| **Jupiter v6** (6 ELFs / 4.5 MiB) | Agave (`solana-sbpf`) | 97,094 | `2487c083` | `14.54 ms` (`11.43 ms`) | `541.7 µs` | `13,603,097 B` | — |
| **Jupiter v6** | Parrot (`parrot/perf`) | 97,094 | `2487c083` | `9.83 ms` | `582.9 µs` | `8,628,019 B` | — |
| **Jupiter v6** | `lean-svm-jit` Eager | 97,094 | `2487c083` | `18.13 ms` (`15.77 ms`) | **`324.3 µs` (`1.67×` Agave / `1.80×` Parrot)** | `6,201,576 B` | — |
| **Jupiter v6** | **`lean-svm-jit` Lazy** | **97,094** | **`2487c083`** | **`3.38 ms` (`2.58 ms` — `3.8×` Parrot)** | **`325.0 µs` (`1.67×` Agave / `1.79×` Parrot)** | **`458,726 B`** | **`745`** |

### Apples-to-Apples Direct Mapping (`UnalignedMemoryMapping`, 24 regions, prime unaligned offsets `[137..229]` + RO→RW COW)

| Workload (`bench_direct_mapping_10x1mb`, Run `46375983524`) | CUs | Slow Fallbacks | Inline Hit Rate | Stock Agave JIT | `lean-svm-jit` Eager | **`lean-svm-jit` Lazy (warm)** | **Real `x86_64` Speedup** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10 × 1 MiB unaligned sequential scan+write** (loop-hoisted) | 1,310,784 | `1 / 327,690` | **100.00%** | `1,373.9 µs` | **`354.6 µs`** | **`354.6 µs`** (`355.8 µs` cold) | **`3.87×` faster** |
| **10 × 165 B unaligned small-acct ping-pong** (same 1 MiB page) | 104,024 | `6 / 60,020` | **99.99%** | `373.7 µs` | **`45.7 µs`** | `58.9 µs` (`55.4 µs` cold) | **`8.18×` / `6.35×` faster** |
| **10 × 1 MiB unaligned random load+store** (20k random) | 520,006 | `24 / 60,000` | **99.96%** | `917.4 µs` | **`173.9 µs`** | **`174.7 µs`** | **`5.27×` / `5.25×` faster** |
| **10 × 1 MiB unaligned ping-pong** (Parrot: `888.1 µs` / `1.04×`) | 253,976 | `10 / 122,900` | **99.99%** | `944.5 µs` | `253.1 µs` | **`246.8 µs`** | **`3.83×` Agave / `3.60×` Parrot** |
| **10 × 1 MiB unaligned ping-pong + RO→RW COW handler** | 254,976 | `30 / 122,900` | **99.98%** | bit-exact PASS | bit-exact PASS | bit-exact PASS | 10 COW redirects verified |

- **436/436 official `solana-sbpf` tests** (including all 149 `tests/execution.rs` tests with 2,000,000-program `test_total_chaos` + `tests/exercise_instructions.rs`) pass on real `x86_64` CI across all 3 selectable backends (`SBPF_JIT_BACKEND=lean`, `lean-lazy`, `agave`).

---

## 0. Replay-Stage $N$-Tx Batch Optimizing Lazy JIT vs Agave (`tests/bench_batch_replay.rs`)

Measured on real `x86_64` Linux hardware (**CI Run `46317740085`**, commit `960404d`, `ubuntu-latest` `x86_64`) with **ALL 6 classic JIT optimizations enabled** (static `r10` stack BCE + live `rcx`, intra-block contiguous base-pointer span RCE, input-first region probing, peepholes + power-of-2 `div`/`mod` → `shr`/`and`, compile-time `const` Murmur3 syscall table, and trace-batched direct `jmp/jcc rel32` TB backpatching with `0` warm `mprotect`s). Every single tx asserts **exact 0-CU delta** and **bit-for-bit identical post-state** vs Agave `litesvm = "0.18.2"` (`solana-sbpf 0.26.0`):

| Real `x86_64` Batch Workload | Agave Eager Cached | Baseline Lazy | **Optimized Batch Lazy** | **vs Agave** | **vs Base Lazy** | Traces / Backpatches / Hits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **DeFi/Anchor Loop** (300 txs × 60,028 CUs) | 162.6 µs/tx | 34.5 µs/tx (4.71×) | **5.6 µs/tx** | **28.78× faster** | **6.11× faster** | 2 traces / 1 patch / 299/300 hits |
| **REAL Mainnet `spl_token-3.5.0.so`** (200× Transfer, 4,645 CUs) | 114.5 µs/tx | 45.6 µs/tx (2.51×) | **10.7 µs/tx** | **10.70× faster** | **4.26× faster** | 47 traces / 56 patches / 199/200 hits |
| **REAL Mainnet `pinocchio_token_program.so`** (200× Transfer, 76 CUs) | 113.4 µs/tx | 32.7 µs/tx (3.47×) | **4.9 µs/tx** | **23.29× faster** | **6.71× faster** | 5 traces / 27 patches / 199/200 hits |
| **REAL Mainnet `spl_token_2022-11.0.0.so`** (200× Transfer, 1,457 CUs) | 108.5 µs/tx | 43.7 µs/tx (2.48×) | **12.5 µs/tx** | **8.67× faster** | **3.49× faster** | 55 traces / 117 patches / 199/200 hits |

- **Zero warm `mprotect`s** across tx #2..#N; **10.7 billion CUs/sec per single core** on the DeFi/Anchor loop and **~93k–204k real mainnet SPL/Pinocchio token transfers/sec per core**.
- **Production DoS-Immune Caller-Preallocated Fixed Memory (`FixedBatchJitCache`, `tests/zero_alloc_batch_dos.rs`)**: non-growable `Box<[T]>` slot/PC/dirty/backpatch pools + 1 upfront W^X `FixedNativeArena` + `MAX_TRACE_INSNS = 512` giant-block anti-DoS chunking — verified under a custom `#[global_allocator]` with **`allocs = 0`, `reallocs = 0`, `alloc_bytes = 0`, `mmaps = 1`** across 64 programs thrashing an 8-slot cache (250 LRU evictions), mid-batch program upgrades, pool wraps, and a 20,000-instruction branchless single-basic-block DoS program!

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
