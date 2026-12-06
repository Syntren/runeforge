# RuneForge — Experimental Performance & Compiler Benchmarks

All measurements were collected directly on the target workstation using the deterministic headless harness (`./target/release/runeforge --bench --runs 5`, 1 warmup + 5 measured runs, fixed `seed = 42`, reporting **median** and **p95**).

## 1. Test Machine Specification
- **CPU**: 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80 GHz (4 cores / 8 threads, max 4.70 GHz, AVX2 / FMA / AVX-512)
- **GPU**: Intel Corporation TigerLake-LP GT2 [Iris Xe Graphics] (Vulkan / Wayland)
- **RAM**: 7.4 GiB DDR4
- **OS**: Fedora Linux 44 (x86_64)
- **Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0`
- **PGO Tools**: `llvm-profdata` / `cargo-pgo` not pre-installed on this machine (reproducible PGO commands provided in Section 5).

---

## 2. Cumulative Speedup Summary (Stage 6 Baseline → Stage 8 Final)

| Scenario | Stage 6 Baseline (median / p95) | Stage 8 Final (median / p95) | Throughput (Final) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks, 4-Mage 6–8 rune chaos) | 245.71 ms / 247.39 ms | **61.11 ms** / 61.91 ms | **65,451 steps/s** (`0.0153 ms/step`) | **4.02×** |
| **Elemental_Stress** (3,000 ticks, 2.8k fluid/fire/acid/lava + wind + craters + lightning) | 331.33 ms / 333.73 ms | **167.89 ms** / 177.08 ms | **17,869 steps/s** (`0.0560 ms/step`) | **1.97×** |
| **Parallel_Rollout_4M** (16 arenas × 4 mages = 64 agents, 2,000 arena-steps) | 234.80 ms / 237.91 ms | **27.02 ms** / 31.43 ms | **74,009 arena-steps/s** (296k agent-steps/s) | **8.69×** |
| **PPO_Update** (8,192 transitions, 4 epochs, mb=256, GRU backprop) | 3,853.75 ms / 3,965.28 ms | **1,337.10 ms** / 1,357.42 ms | **1.34 s / update** | **2.88×** |

### Per-Phase Profile Comparison (500-tick mixed workload)
| Phase | Stage 6 Baseline | Stage 8 Final | Phase Speedup |
| :--- | ---: | ---: | ---: |
| `nn_batch_infer` (4 mages MLP+GRU) | 0.3392 ms/step (71.3%) | **0.0354 ms/step** (23.9%) | **9.58×** |
| `fluid_wind_fields` (160×80 Eulerian) | 0.0385 ms/step (8.1%) | **0.0117 ms/step** (7.9%) | **3.29×** |
| `rune_and_clash_exec` | 0.0019 ms/step (0.4%) | **0.0006 ms/step** (0.4%) | **3.17×** |
| `obs_build` (4 × 148-dim + ActionMask) | 0.0046 ms/step (1.0%) | **0.0019 ms/step** (1.3%) | **2.42×** |
| `particles_physics` (1.2k active) | 0.0793 ms/step (16.7%) | **0.0829 ms/step** (56.1%) | ~1.0× (1.97× under full 2.8k stress) |

---

## 3. Stage 7 — Experimental Simulation, Physics & PPO A/B Log (11 Experiments)

| Exp | Hypothesis / Optimization | Key Metric Before → After (median / p95) | Verdict | Technical Explanation |
| :--- | :--- | :--- | :--- | :--- |
| **Exp 1** | Dirty-chunk `[u64; 20]` bitmask + sleep state for `800×400` terrain grid | `terrain_grid`: `0.0116 → 0.0100 ms/step` (`-13.8%`), `Parallel_Rollout`: `234.80 → 231.86 ms` | **Accepted** | Eliminated 1,250-byte heap `Vec<bool>` scan; `leading_zeros()` skips 64 sleeping chunks per cycle. |
| **Exp 2** | Zero-alloc bitmask `cell_flags: Vec<u8>` + `spawn_scratch` in `step_particles` | `Arena_Chaos_4M`: `247.50 → 237.32 ms` (`-4.1%`, p95 `251.46 → 239.91 ms`) | **Accepted** | Removed 6 heap allocations/frees per tick (5 `Vec<bool>` = 64 KB → 1 pre-allocated 12.8 KB `Vec<u8>`). |
| **Exp 3** | Full SoA Particle Pool (`px, py, pvx, pvy, plife, pkind`) + branchless physics LUT | `Elemental_Stress`: `334.79 → 326.84 ms` (`-2.4%`, p95 `340.33 → 331.29 ms`) | **Accepted** | Packed particle fields contiguously for cache locality and replaced 9-way `match` with `[f32; 9]` LUTs. |
| **Exp 4** | SIMD `wide::f32x8` vectorization of 2D Eulerian wind/pressure/temp/steam fields | `fluid_wind_fields`: `0.0393 → 0.0110 ms/step` (**3.57×**); `Arena_Chaos`: `236.56 → 103.51 ms` (**2.29×**); `Elemental_Stress`: `326.84 → 232.82 ms` (**1.40×**) | **Accepted** | Processed 8 field cells per SIMD vector with branchless `.max(0.0)` thermal updrafts & pressure gradients. |
| **Exp 5** | Cached `CompiledSpell` embeddings, mana costs & weave flags on `MageState` | `obs_build`: `0.0048 → 0.0020 ms/step` (**2.40×**); `rune_and_clash_exec`: `0.0019 → 0.0004 ms/step` (**4.75×**); `Arena_Chaos`: `103.51 → 97.35 ms`; `Parallel_Rollout`: `224.14 → 212.22 ms` | **Accepted** | Eliminated per-tick spell recompilation and `Vec` allocations inside `build_observation_into` and `compute_action_mask`. |
| **Exp 6** | Manual `wide::f32x8` in BOTH `LinearLayer::forward` AND `LinearLayer::backward` | `nn_batch_infer`: `0.3387 → 0.2570 ms/step` (`-24.1%`), **BUT** `PPO_Update`: `3809.32 → 5408.59 ms` (**+42% slower!**) | **Rejected (backward reverted)** | Manual `f32x8::new([grow[i], ...])` + `copy_from_slice` in `backward` inhibited LLVM's clean auto-vectorization of the saxpy loop on default SSE2 target. Reverted `backward` while keeping SIMD `forward`. |
| **Exp 7** | SIMD `forward` + clean auto-vec `backward` + Padé `[5/6]` rational `fast_tanh` / `fast_sigmoid` (`< 1e-4` error) | `PPO_Update`: `3809.32 → 3188.82 ms` (**-16.3%**); `nn_batch_infer`: `0.3387 → 0.2685 ms/step` (**-20.7%**) | **Accepted** | Replaced costly `libm::tanhf`/`expf` calls in GRU gates with branchless rational Padé approximation verified to `< 2e-5` max error via unit test. |
| **Exp 8** | Parallel minibatch gradient reduction in `PPO_Update` via Rayon `par_chunks(32)` | `PPO_Update`: `3188.82 → 1490.54 ms` (**2.14× faster**, p95 `3349.57 → 1503.09 ms`) | **Accepted** | Saturated all 8 logical CPU threads across each 256-sample minibatch (`256 / 32 = 8` chunks) before AdamW. |
| **Exp 9** | 4-way Batched SIMD GEMM (`forward_batch4` / `sample_action_batch4`) for 4-Mage arenas | `Parallel_Rollout_4M`: `216.87 → 43.49 ms` (**4.99× faster**); `nn_batch_infer`: `0.3233 → 0.0606 ms/step` (**5.33× faster**) | **Accepted** | Loaded each `128×128` weight row from L1/L2 cache **once** and computed all 4 mages in parallel SIMD accumulators, cutting weight memory traffic by 4×. |
| **Exp 10** | Rayon `par_chunks(64).fold(...)` thread-local grad buffers in `PPO_Update` | `PPO_Update`: `1487.67 → 1938.28 ms` (**+30.3% slower!**) | **Rejected & Reverted** | With chunk size 64 on minibatch 256 (`256 / 64 = 4` chunks), only 4 of 8 hyperthreads were utilized. Reverted to `par_chunks(32)`. |
| **Exp 11** | Reciprocal multiplication (`* 0.05`, `* 0.25`) + `#[inline(always)]` `is_solid_world` & `field_coords` | `Elemental_Stress`: `232.83 → 194.20 ms` (**-16.6%**, p95 `234.00 → 197.64 ms`) | **Accepted** | Replaced floating-point division + `.floor()` in the hottest per-particle collision & field coordinate lookups with single-cycle multiply-cast. |

---

## 4. Stage 8 — Build, Compiler & Allocator Benchmark Matrix

| Build Config | Binary Size | `Arena_Chaos_4M` (median / p95) | `Elemental_Stress` (median / p95) | `Parallel_Rollout_4M` (median / p95) | `PPO_Update` (median / p95) | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **A: Default Release** (`lto=false, cgu=16, unwind`) | 17 MB | 92.83 / 94.25 ms | 193.54 / 195.61 ms | 43.68 / 46.32 ms | 1520.94 / 1531.29 ms | Baseline |
| **B: LTO Thin** (`lto="thin", cgu=1, abort`) | 12 MB | 92.98 / 96.59 ms | 194.20 / 197.64 ms | 44.59 / 47.02 ms | 1484.84 / 1530.43 ms | Smaller binary, `-2.4%` PPO |
| **C: LTO Fat** (`lto="fat", cgu=1, abort`) | 11 MB | 82.71 / 83.32 ms | 221.81 / 269.13 ms | 45.90 / 47.71 ms | 1534.32 / 1730.81 ms | `-11%` Arena, smallest binary |
| **D: LTO Fat + `target-cpu=native`** (AVX2/FMA) | 11 MB | 63.58 / 64.28 ms | 171.29 / 176.92 ms | 27.70 / 29.16 ms | 1351.96 / 1359.25 ms | **Huge AVX2/FMA win (`-31%` to `-40%`)** |
| **E: Build D + `mimalloc` allocator** | **11 MB** | **61.11 / 61.91 ms** | **167.89 / 177.08 ms** | **27.02 / 31.43 ms** | **1337.10 / 1357.42 ms** | **Adopted (best across all 4!)** |

*Portability note*: `Cargo.toml` sets `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, and `mimalloc` for portable release binaries. Native AVX2/FMA instructions (`-C target-cpu=native`) are invoked via `scripts/build_native.sh` rather than hardcoded in `.cargo/config.toml` so binaries remain portable across x86_64 CPUs by default.

---

## 5. Exact Reproduction & Optional PGO Commands

### Standard Portable Benchmark
```bash
cargo build --release
./target/release/runeforge --bench --runs 5
```

### Native AVX2/FMA Build & Benchmark (Recommended Locally)
```bash
./scripts/build_native.sh
```

### Profile-Guided Optimization (PGO) Build (Requires `llvm-profdata`)
```bash
# 1. Build instrumented binary
RUSTFLAGS="-C target-cpu=native -C profile-generate=/tmp/runeforge-pgo" cargo build --release
# 2. Collect representative profile
./target/release/runeforge --bench --runs 3
# 3. Merge profile data
llvm-profdata merge -o /tmp/runeforge-pgo/merged.profdata /tmp/runeforge-pgo/*.profraw
# 4. Rebuild with PGO
RUSTFLAGS="-C target-cpu=native -C profile-use=/tmp/runeforge-pgo/merged.profdata" cargo build --release
./target/release/runeforge --bench --runs 5
```
