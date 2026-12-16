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

---

## 6. RuneForge v2.0.0 Benchmarks & Stage 12 A/B Optimization Log

RuneForge **v2.0.0** introduced a significantly richer neural and perceptual pipeline:
- **Real-Time 40-Rune Live Weaving** (`RUNE_ACTION_COUNT = 43` grammar-masked heads for both Main Hand and Off Hand, `4 ticks/rune`).
- **Full 2D Spatial Vision** (`LocalGrid 6×15×11` egocentric terrain/liquids/hazards/projectiles/wind/mages + `GlobalGrid 4×16×8` arena overview + `SCALAR_OBS_DIM = 192` with live opponent telegraphing, last-4 cast history, and 10-feature behavioral style profile).
- **`SpatialGRUActorCritic` (~200K params)**: `SpatialEncoder (152→64)` + `MLP (256→192)` + `GRU(160)` with Best-of-3 persistent hidden state across rounds.

### 6.1 Cumulative v2.0.0 Speedup Summary (Stage 12 Baseline → v2.0.0 Final, Native AVX2/FMA + LTO Fat + `mimalloc`)

| Scenario | v2.0.0 Baseline (median / p95) | v2.0.0 Optimized (median / p95) | Throughput (Final) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks, Sighted Live-Weaving Sensei v2) | 61.63 ms / 62.11 ms | **54.96 ms** / 56.20 ms | **72,775 steps/s** (`0.0137 ms/step`) | **1.12×** |
| **Elemental_Stress** (3,000 ticks, 2.8k fluid/fire/acid/lava + wind + craters + lightning) | 175.45 ms / 176.42 ms | **159.47 ms** / 166.98 ms | **18,813 steps/s** (`0.0532 ms/step`) | **1.10×** |
| **Parallel_Rollout_Bo3** (16 arenas × 4 mages = 64 v2 agents, 2,000 arena-steps) | 460.55 ms / 474.77 ms | **59.87 ms** / 65.57 ms | **33,408 arena-steps/s** (133.6k agent-steps/s) | **7.69×** |
| **PPO_Update_v2** (8,192 transitions, 4 epochs, mb=256, `SpatialGRUActorCritic`) | 3,016.76 ms / 3,077.59 ms | **962.33 ms** / 969.94 ms | **0.96 s / update** | **3.13×** |

### 6.2 Per-Phase Profile Comparison v2.0 (avg over 400 ticks, 4 mages)

| Phase | v2.0.0 Baseline | v2.0.0 Optimized | Phase Speedup |
| :--- | ---: | ---: | ---: |
| `gru_and_heads_fwd` (`SpatialEncoder` + `MLP` + `GRU(160)` + dual 43-rune heads) | 0.6563 ms/step (79.0%) | **0.0582 ms/step** (28.8%) | **11.28×** |
| `spatial_grid_build` (4 × `LocalGrid 6×15×11` + `GlobalGrid 4×16×8` + 8 DDA rays) | 0.0659 ms/step (7.9%) | **0.0415 ms/step** (20.6%) | **1.59×** |
| `particles_physics` (1.2k active) | 0.0721 ms/step (8.7%) | **0.0686 ms/step** (34.0%) | **1.05×** |
| `terrain_grid` (`800×400` dirty-chunk cellular) | 0.0181 ms/step (2.2%) | **0.0175 ms/step** (8.7%) | **1.03×** |
| `fluid_wind_fields` (`160×80` SIMD Eulerian) | 0.0140 ms/step (1.7%) | **0.0116 ms/step** (5.7%) | **1.21×** |
| `spatial_encoder_fwd` (strided spatial pooling) | 0.0045 ms/step (0.5%) | **0.0044 ms/step** (2.2%) | **1.02×** |
| `grammar_masking` (4 × dual 43-action masks) | 0.0001 ms/step (0.0%) | **0.0001 ms/step** (0.1%) | **1.00×** |
| **Total 4-Mage Tick (Physics + Vision + NN)** | **0.8309 ms/step** | **0.2019 ms/step** | **4.12×** |

### 6.3 Stage 12 — Isolated A/B Optimization Log (7 Experiments)

| Exp | Hypothesis / Optimization | Key Metric Before → After (median / p95) | Verdict | Technical Explanation |
| :--- | :--- | :--- | :--- | :--- |
| **v2-Exp 1** | 4-way Batched SIMD Inference (`GruCellV2::forward_batch4` + `SpatialGRUActorCritic::sample_action_batch4`) | `Parallel_Rollout_Bo3`: `460.55 → 68.80 ms` (**6.69× faster**, p95 `474.77 → 73.37 ms`); `gru_and_heads_fwd`: `0.6563 → 0.0731 ms/step` (**8.98×**) | **Accepted** | Streams every weight matrix (`spatial_fc`, `fc_fused`, all 6 `GRU(160)` matrices, and both 43-way rune heads) from L2/L3 cache **once** across all 4 mages simultaneously. |
| **v2-Exp 2** | Manual `wide::f32x8::new([..])` + `to_array()` in `LinearLayer::backward` + `backward_no_dx` | `PPO_Update_v2`: `3,039.17 → 4,146.31 ms` (**-36.4% regression!**) | **Rejected & Reverted** | On `target-cpu=native` (AVX2/AVX-512), LLVM's auto-vectorizer already emits optimal FMA loops on clean slice zips; manual `f32x8::new([arr[i], ...])` + `copy_from_slice` added bounds checks and inhibited 16-wide AVX-512 auto-vectorization. |
| **v2-Exp 3** | 4-Sample Batched PPO Forward + Clean Auto-Vectorized `LinearLayer::backward_batch4` & `backward_batch4_no_dx` (skips unused `d_x` on `u_r`, `u_z`, `spatial_fc`) | `PPO_Update_v2`: `3,016.76 → 1,198.65 ms` (**2.52× faster**, `-60.3%`, p95 `3,077.59 → 1,211.65 ms`) | **Accepted** | Combines 4× weight/gradient cache reuse per row with zero-bounds-check `const IN` loops that LLVM auto-vectorizes cleanly into native FMA instructions, plus eliminates 33% memory traffic on terminal layers. |
| **v2-Exp 4** | Rayon `par_chunks(64).fold(...)` per-thread gradient buffers (replacing `par_chunks(32).map(...)` per-chunk heap allocations) | `PPO_Update_v2`: `1,198.65 → 983.67 ms` (**-17.9% / 1.22× faster**, p95 `1,211.65 → 1,000.84 ms`) | **Accepted** | Unlike v1.0 (80K params), v2.0's 200K-param gradient buffer (~800 KB) made per-chunk allocation & reduction bandwidth-bound; `fold` + `par_chunks(64)` cut gradient reduction traffic by >50% and broke the **< 1.0 s** barrier. |
| **v2-Exp 5** | Incremental dirty-chunk `global_solid` / `global_metal` (`16×8`) cache on `TerrainGrid` + direct integer `LocalGrid` indexing + zero-wind `sqrt` skip + precomputed 8-ray directions | `spatial_grid_build`: `0.0490 → 0.0412 ms/step` (**-15.9%**); `Parallel_Rollout_Bo3`: `66.33 → 63.44 ms` (**-4.4%**, p95 `72.35 → 69.34 ms`) | **Accepted** | Replaced 512 random terrain reads per mage per tick with O(1) `copy_from_slice` from the terrain's dirty-tracked global cache and removed redundant `floor()`/`cos()`/`sin()`/`sqrt()` calls. |
| **v2-Exp 6** | 2-Row Output Tiling (`o, o+1`) + zero-bounds-check `chunks_exact(8)` in `LinearLayer::forward_batch4` | `Parallel_Rollout_Bo3`: `63.44 → 59.87 ms` (**-5.6%**, p95 `69.34 → 65.57 ms`); `PPO_Update_v2`: `983.67 → 962.33 ms` (**-2.2%**, p95 `1,000.84 → 969.94 ms`) | **Accepted** | Halved input vector reloads (`vx0..vx3`) per output pair and removed per-lane slice indexing overhead via `chunks_exact(8)` + `try_from`. |
| **v2-Exp 7** | Compact `u64` bitmask (`mask43_to_u64` + `trailing_zeros()`) inside `softmax_masked_43` | `Parallel_Rollout_Bo3`: `59.87 → 61.71 ms` (`-3.1%`); `PPO_Update_v2`: `962.33 → 1,028.17 ms` (`-6.8%`) | **Rejected & Reverted** | Packing 43 bools + data-dependent `while m != 0` loops introduced branch mispredictions compared to the fixed `0..43` unrolled `cmov` loop. |

---

## 7. RuneForge v2.2.0 Real `--train` End-to-End Throughput (4-Agent League + `faer` + `minGRU(128)` + `ACTION_REPEAT=4`)

See **[RESEARCH_EXPERIMENTS.md](file:///mnt/storage/My/Projects/Researches/runeforge/RESEARCH_EXPERIMENTS.md)** for the full 16-experiment R&D log (8 Speed + 8 Architecture/RL experiments).

| Metric (`--train --mode all --envs 16`, 4 active agents) | v2.1.0 Baseline | v2.2.0 Final | Speedup |
| :--- | ---: | ---: | ---: |
| **End-to-End `arena_steps/s`** | 2,408 arena_st/s | **32,242 arena_st/s** (`33,717` profiled) | **13.4×** |
| **End-to-End `agent_steps/s`** | 7,225 agent_st/s | **96,733 agent_st/s** (`101,160` profiled) | **13.4×** |
| `ppo_backward_and_optim` (per 15 updates) | 20,161.58 ms | **730.53 ms** | **27.6×** |
| `policy_forward_rollout` (per 15 updates) | 13,165.12 ms | **1,137.65 ms** | **11.6×** |
| `checkpoint_compress_io` (`lz4_flex`) | 204.91 ms | **5.59 ms** | **36.7×** |
| Supervised BC Pretrain (`10k` mirrored samples) | 7.65 s | **1.55 s** | **4.9×** |

---

## 8. Real End-to-End `--train --profile-train` Progression (v2.2.2 → v2.3.0)

Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS='-C target-cpu=native' cargo build --release`, `--train --fresh --bc-steps 0 --profile-train --updates 20 --envs 16`):

| Version | Throughput (`arena_st/s` / `agent_st/s`) | `sim_step` (20 upd) | `policy_fwd` | `ppo_backward` | Active Runes | Unit Tests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v2.2.2** | `30,935` / `92,836` | `756.3 ms` (20.3%) | `1,596.8 ms` (42.9%) | `1,177.0 ms` (31.6%) | `26/40` | `36/36` |
| **v2.3.0** (Collapse + 3-Layer Fluids + Wall-Slam + 40-Rune Overhaul) | **`28,116` / `84,377`** (peak `89.7k`) | `1,103.5 ms` (27.0%) | `1,632.1 ms` (39.9%) | `1,156.0 ms` (28.3%) | **`27/40`** | **`40/40`** |

---

## 9. RuneForge v3.0.0 Benchmarks (Single-Hand 44 Runes & All-Seeing Vision)

Measured on the target workstation (`i7-1165G7`, `RUSTFLAGS='-C target-cpu=native' cargo build --release`) using:
`./target/release/runeforge --train --fresh --bc-steps 6000 --bc-epochs 8 --profile-train --updates 40 --envs 16 --save /tmp/v300_chk`

- **BC Pretrain (`6,000` Sensei v3 samples, `8` epochs, Left+Right symmetric)**: `1.55 s` | `BC_Loss = 1.1905` | `Rune_Acc = 92.5%` | `WR vs Sensei = 25.0% (Left 25.0% / Right 25.0%)`
- **40-Update PPO Rollout + Update Throughput (profiled)**: **`25,453 arena_steps/s`** | **`76,380 agent_steps/s`** (`9,035.1 ms` active compute; `24,333 arena_steps/s` / `73,019 agent_steps/s` end-to-end in `9.45 s`)
  - `sim_step`: `2,022.40 ms` (`22.4%`)
  - `obs_and_spatial_grid`: `460.43 ms` (`5.1%`)
  - `policy_forward_rollout`: `4,165.27 ms` (`46.1%`)
  - `ppo_backward_and_optim`: `2,352.80 ms` (`26.0%`)
  - `sensei_eval_overhead`: `34.17 ms` (`0.4%`)
- **Post-Train 30-Match Deterministic Eval (`Gen 40`, `235,971 env steps`, `Sim 1h 7m / 241,971 ticks`)**:
  - `SenseiWR_30`: **`40.0%`** (`Left: 46.7% | Right: 33.3%`) | `TopElo`: **`1176.0`**
  - `AvgSpellLen`: **`2.73`** | `ActiveRunes (>1%)`: **`14/44`** (including `Warp` at `2.3%`)

---

## 10. RuneForge v3.1.0 Headless Regression Check (Dark Arcane Visual Overhaul)

Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS='-C target-cpu=native' cargo build --release`) using:
`./target/release/runeforge --train --fresh --bc-steps 0 --profile-train --updates 20 --envs 16 --save /tmp/v310_chk`

- **20-Update PPO Rollout + Update Throughput (profiled)**: **`25,754 arena_steps/s`** | **`77,279 agent_steps/s`** (`4,467.7 ms` active compute; `24,645 arena_steps/s` / `73,952 agent_steps/s` end-to-end in `4.67 s`) — **0% regression vs v3.0.0 (`76,380 agent_steps/s`)**!
  - `sim_step`: `991.97 ms` (`22.2%`)
  - `obs_and_spatial_grid`: `231.34 ms` (`5.2%`)
  - `policy_forward_rollout`: `1,976.90 ms` (`44.2%`)
  - `ppo_backward_and_optim`: `1,267.45 ms` (`28.4%`)
- **Unit & GPU WGSL Validation Tests**: **`46/46 passed`**, `0` compiler warnings.

---

## 11. RuneForge v3.2.0 Verification & 120-Update Control Run

Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS='-C target-cpu=native' cargo build --release`) using:
`./target/release/runeforge --train --fresh --bc-steps 8000 --bc-epochs 10 --profile-train --updates 120 --envs 16 --save /tmp/v320_chk`

- **BC Pretrain (`8,000` Sensei T2+T3 samples, `10` epochs, Left+Right symmetric)**: `2.84 s` | `BC_Loss = 0.8622` | `Rune_Acc = 92.2%` | `WR vs Sensei = 25.0% (Left 25.0% / Right 25.0%)`
- **120-Update PPO Rollout + Update Throughput (profiled)**: **`25,626 arena_steps/s`** | **`76,900 agent_steps/s`** (peak **`83,273 agent_steps/s`**; `24,176 arena_steps/s` / `72,549 agent_steps/s` end-to-end in `28.55 s`)
  - `sim_step`: `5,994.79 ms` (`22.3%`)
  - `obs_and_spatial_grid`: `1,352.07 ms` (`5.0%`)
  - `policy_forward_rollout`: `11,907.36 ms` (`44.2%`)
  - `ppo_backward_and_optim`: `7,315.66 ms` (`27.2%`)
  - `sensei_eval_overhead`: `299.52 ms` (`1.1%`)
  - `checkpoint_compress_io`: `63.07 ms` (`0.2%`)
- **Post-Train 40-Match Gauntlet Eval (`Gen 120`, `698,181 env steps`, `Sim 3h 16m / 706,181 ticks`)**:
  - `SenseiWR_40`: `15.0%` (`Left: 10.0% | Right: 20.0%`) | `Gauntlet Tiers`: `T1 20.0% | T2 0.0% | T3 30.0% | T4 10.0%`
  - `TopElo`: `1165.3` (peak `1201.6`) | **`Mean Dmg Dealt/Tk`: `16.9 / 175.7`** (`2.8×` vs v3.1.0 `6.0`)
  - `AvgSpellLen`: `2.46` | `ActiveRunes (>1%)`: `14/44` | **Top-10 Runes**: `Bolt (30.6%), Fire (14.0%), Self (10.0%), Lightning (9.4%), Accelerate (8.8%), Cleanse (5.5%), Wind (5.3%), Ice (3.5%), Shatter (2.6%), Earth (2.3%)` (`Shield` turtle exploit eliminated!)
- **Unit & GPU WGSL Validation Tests**: **`51/51 passed`**, `0` compiler warnings.

---

## 12. RuneForge v3.2.1 Verification & Direct A/B Proof (BC-Only vs BC + 200 PPO Updates)

Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS='-C target-cpu=native' cargo build --release`, `seed = 42`, `envs = 16`, `--mode all`):

- **Point A (`BC-Only`, 0 PPO updates)**: `--train --fresh --bc-steps 8000 --bc-epochs 10 --updates 0 --envs 16`
  - BC Pretrain: `2.20 s` | `BC_Loss = 3.5218` | `Rune_Acc = 73.6%` | `WR vs Sensei = 50.0%`
  - **40-Match Gauntlet (`T1–T4`)**: `SenseiWR_40 = 17.5%` (`Left: 20.0% | Right: 15.0%`) | `T1 30.0% | T2 10.0% | T3 20.0% | T4 10.0%` | **`Mean Dmg Dealt/Tk = 6.5 / 161.1`**
  - **10-Match Telemetry vs `T1 Novice`**: `Wait = 103.6/match`, `CLEAR = 4.0`, `Cleanse = 0.5`, `CAST_Off = 6.1`, `mean_ang_err = 8.8°`, `aim_y >= WORLD_H - 100: 0.0%`
- **Point B (`BC + 200 PPO Updates`, Persistent Arenas + Exact Truncated GAE + Masked `head_aim`)**: `--train --resume /tmp/v321_bc0.rfv2 --bc-steps 0 --profile-train --mode all --updates 200 --envs 16`
  - **200-Update Throughput (profiled)**: **`25,501 arena_steps/s`** | **`76,513 agent_steps/s`** (`45,110.5 ms` active compute; `23,495 arena_steps/s` / `70,497 agent_steps/s` end-to-end in `48.96 s`, `1,158,344 env steps`, `Sim 5h 23m`)
    - `sim_step`: `11,226.25 ms` (`24.9%`)
    - `obs_and_spatial_grid`: `2,243.17 ms` (`5.0%`)
    - `policy_forward_rollout`: `19,197.48 ms` (`42.6%`)
    - `ppo_backward_and_optim`: `12,011.61 ms` (`26.6%`)
    - `sensei_eval_overhead`: `431.94 ms` (`1.0%`)
  - **40-Match Gauntlet (`T1–T4`)**: **`SenseiWR_40 = 22.5%`** (`Left: 25.0% | Right: 20.0%`, `+5.0 pp` over Point A) | `T1 30.0% | T2 30.0% | T3 0.0% | T4 30.0%` | **`Mean Dmg Dealt/Tk = 13.2 / 157.3`** (**`2.03×` damage dealt** vs Point A `6.5`, lower damage taken)
  - **10-Match Telemetry vs `T1 Novice`**: `Wait = 63.3/match` (`-39%` vs Point A, `-57%` vs v3.2.0 `145.8`), `CLEAR = 4.9`, `Cleanse = 0.6` (`-85%` vs v3.2.0 `4.1`), `CAST_Off = 5.2` (`4.3×` vs v3.2.0 `1.2`), `mean_ang_err = 21.6°` (improved from `31.1°` in v3.2.0), `aim_y >= WORLD_H - 100: 0.0%`
- **Unit & GPU WGSL Validation Tests**: **`55/55 passed`**, `0` compiler warnings.

---

## 13. RuneForge v3.3.0 Benchmarks (`Exp 9y`: Structured `2×2` Conv + DeepSets + Polar Aim + Asymmetric HL-Gauss + Auto-Ladder)

See **[RL_ARCHITECTURE_RESEARCH.md](file:///mnt/storage/My/Projects/Researches/runeforge/RL_ARCHITECTURE_RESEARCH.md)** for the complete `Exp 0 – Exp 9y` R&D report and **[AGENTS.md](AGENTS.md)** for architecture schemas and `v3.4.0` optimization targets.

Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS="-C target-cpu=native"` AVX2/FMA/AVX-512, commit `6a999b8`, `61/61` unit & GPU WGSL tests passing, `0` warnings):

### 13.1 Deterministic Microbenchmark Harness (`./target/release/runeforge --bench --runs 5`, `seed = 42`)

| Scenario / Phase | Median | p95 | Throughput / Share |
| :--- | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks) | **`128.30 ms`** | `167.29 ms` | **`31,176 steps/s`** (`0.0321 ms/step`) |
| **Elemental_Stress** (3,000 ticks) | **`215.80 ms`** | `227.97 ms` | **`13,902 steps/s`** (`0.0719 ms/step`) |
| **Parallel_Rollout_Bo3** (2,000 steps) | **`262.92 ms`** | `361.23 ms` | **`7,607 steps/s`** (`0.1315 ms/step`) |
| **PPO_Update_v2** (8,192 trans, `305K`-param Actor+Critic) | **`540.19 ms`** | `666.54 ms` | **`540.19 ms/update`** |
| *Per-Phase (400 ticks, 4 mages)*: `gru_and_heads_fwd` | `0.1755 ms/step` | — | `44.9%` |
| *Per-Phase*: `particles_physics` | `0.0875 ms/step` | — | `22.4%` |
| *Per-Phase*: `spatial_grid_build` | `0.0826 ms/step` | — | `21.1%` |
| *Per-Phase*: `terrain_grid` | `0.0262 ms/step` | — | `6.7%` |
| *Per-Phase*: `fluid_wind_fields` | `0.0145 ms/step` | — | `3.7%` |
| *Per-Phase*: `spatial_encoder_fwd` | `0.0047 ms/step` | — | `1.2%` |
| *Per-Phase*: `grammar_masking` | `0.0001 ms/step` | — | `0.0%` |

### 13.2 Real End-to-End `--train --fresh --profile-train` & 40-Match Gauntlet (`T1–T4`, `envs = 16`, `pop = 4`)

- **3-Minute Uncontended Baseline (`Exp 8`, commit `32821b6`, `458` updates)**: `46,600` profiled / `43,800` end-to-end `agent_steps/s`, `SenseiWR_40 = 60.0% (L 60%|R 60%, T1 60%|T2 80%|T3 60%|T4 40%)`, `Mean Dmg 78.4 / 48.8`, `aim_err = 2.6° / 2.8°`.
- **10-Minute Clean `--fresh` Verification Run (`Exp 9y`, commit `6a999b8`, `--bc-steps 8000 --bc-epochs 10 --minutes 10 --autosave-every 100 --profile-train`)**:
  - **BC Pretrain (`8,000` Sighted Sensei v3 samples, `[T3,T4,T4,T2]`, 10 epochs)**: `13.91 s` | `BC_Loss = 1.6866` | `Rune_Acc = 95.6%` | `WR vs Sensei = 50.0% (L 75.0% / R 25.0%)`
  - **PPO Training (`600.12 s` wall-clock, `752` updates, `4,332,096` env steps, `Sim 20h 5m`, under concurrent host browser CPU load)**:
    - Profiled compute (`553,228.4 ms`): **`7,816 arena_steps/s`** | **`23,447 agent_steps/s`** (`7,205` / `21,615` e2e including BC & `--autosave-every 100`)
    - Breakdown: `ppo_backward_and_optim` `208,305.30 ms` (`37.7%`), `sim_step` `170,459.76 ms` (`30.8%`), `policy_forward_rollout` `131,233.07 ms` (`23.7%`), `obs_and_spatial_grid` `36,816.58 ms` (`6.7%`), `checkpoint_compress_io` `3,555.80 ms` (`0.6%`), `sensei_eval_overhead` `2,857.92 ms` (`0.5%`)
    - **Auto Sensei Ladder Promotions**: `T1 → T2` (`Upd 270`, `75.0% WR`) → `T3` (`Upd 420`, `75.0% WR`) → **`T4 Grandmaster`** (`Upd 720`, `75.0% WR`)
  - **Post-Train 40-Match Gauntlet (`T1–T4`)**:
    - **`SenseiWR_40`**: **`67.5%`** (`Left: 70.0% | Right: 65.0%`) | **Tiers**: **`T1 70.0% | T2 60.0% | T3 80.0% | T4 60.0%`**
    - **`Elo`**: **`1202.1`** (peak **`1261.5`**) | **`Mean Dmg Dealt/Tk`**: **`119.6 / 52.9`**
    - **`AvgSpellLen`**: `5.40` | **`AgentActiveRunes (>1%)`**: **`19/44`** (`SimTotal 22/44`) | **`Warp_Casts = 1`**, **`Manip_Casts = 27`**
    - **Agent Top-10 Runes**: `Earth(20.0%), Beam(17.0%), Fire(9.6%), HeavyArc(5.5%), Split(5.2%), Chain(4.8%), Pierce(4.7%), OnHit(4.0%), Duration(3.6%), Wind(3.6%)`
    - **10-Match Telemetry**: `T1` (`aim_err = 0.0°`, `hit_rate = 8.6%`, `Wait = 86.7/m`, `CLEAR = 0.20/m`, `CAST_Off = 3.4/m`) · `T2` (`aim_err = 0.0°`, `hit_rate = 17.2%`, `Wait = 78.7/m`, `CLEAR = 0.00/m`, `CAST_Off = 2.9/m`)

---

## 14. RuneForge v3.4.0 Benchmarks & Optimization Sprint (`MaxRunes = 16`, 45 Runes / `ManaFont`, `Opt-Exp 0..10`)

See **[OPTIMIZATION_v34_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/OPTIMIZATION_v34_REPORT.md)** for the full `Opt-Exp 0..10` A/B sprint table and Golden-Trace verification. Measured on the same Intel Core i7-1165G7 (`RUSTFLAGS="-C target-cpu=native"`, `65/65` unit + GPU WGSL + Golden-Trace tests passing, `0` warnings):

### 14.1 Phase 1 Baseline (`Opt-Exp 0`, `8b66148`) vs Optimized Final (`Opt-Exp 10`, `3c23a04`) — `--bench --runs 5` (`seed = 42`)

| Scenario / Phase | Phase 1 (`Opt-Exp 0`) | Final (`Opt-Exp 10`) | Change / Throughput |
| :--- | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks) | `115.63 ms` (p95 `121.38`) | **`107.36 ms`** (p95 `109.92`) | **`-7.2%`** (`37,258 steps/s`) |
| **Elemental_Stress** (3,000 ticks) | `172.17 ms` (p95 `176.44`) | **`169.82 ms`** (p95 `171.02`) | **`-1.4%`** (`17,666 steps/s`) |
| **Parallel_Rollout_Bo3** (2,000 steps) | `144.40 ms` (p95 `152.14`) | **`64.94 ms`** (p95 `148.27`) | **`-55.0%` (`2.22×`, `30,799 steps/s`)** |
| **PPO_Update_v2** (8,192 trans, `v44`) | `348.35 ms` (p95 `359.49`) | **`276.51 ms`** (p95 `296.12`) | **`-20.6%`** |
| *Per-Phase (400 ticks)*: `gru_and_heads_fwd` | `0.1144 ms/step` (`45.6%`) | **`0.0774 ms/step`** (`34.2%`) | **`-32.3%`** |
| *Per-Phase*: `particles_physics` | `0.0556 ms/step` (`22.2%`) | `0.0641 ms/step` (`28.3%`) | *(Dense 16K path preserved)* |
| *Per-Phase*: `spatial_grid_build` | `0.0523 ms/step` (`20.8%`) | **`0.0483 ms/step`** (`21.3%`) | **`-7.6%`** |
| *Per-Phase*: `fluid_wind_fields` | `0.0090 ms/step` (`3.6%`) | **`0.0081 ms/step`** (`3.6%`) | **`-10.0%`** |

### 14.2 Real `--train --profile-train` Verification (`envs = 16`, `pop = 4`)

- **Steady-State 60-Update Benchmark (`--bc-steps 0 --updates 60 --autosave-every 0`)**:
  - `Opt-Exp 0`: `27,579.5 ms` (`12,518 arena_st/s | 37,556 agent_st/s`)
  - **`Opt-Exp 10`**: **`21,041.1 ms`** (**`16,408 arena_st/s | 49,228 agent_st/s`**, peak **`60,643 agent_st/s`**, **`+31.1%` active throughput**)
  - Breakdown (`Opt-Exp 0 → Opt-Exp 10`): `sim_step` `8,865.67 → 6,739.75 ms` (`-24.0%`), `obs_and_spatial_grid` `1,831.92 → 1,469.49 ms` (`-19.8%`), `policy_forward_rollout` `5,579.09 → 3,960.86 ms` (`-29.0%`), `ppo_backward_and_optim` `11,302.85 → 8,870.98 ms` (`-21.5%`).
- **Apples-to-Apples 150-Update Run (`--fresh --bc-steps 8000 --bc-epochs 10 --updates 150`)**:
  - Wall-Clock Elapsed: `78.73 s` (`Opt-Exp 0`) → **`63.10 s`** (`Opt-Exp 10`, **`+24.8%` e2e**; active compute `74,566.6 → 58,207.0 ms` = **`+28.1%`**; `sim -19.7%`, `obs -15.4%`, `fwd -22.5%`, `ppo -24.3%`).
  - Both `/tmp/v340_base.rfv2` evaluations pre/post Phase 2 matched identically: `SenseiWR_40 = 35.0%`, `Elo 1042.2`, `AvgSpellLen 2.99`.
- **5-Minute Control Run (`--train --fresh --bc-steps 8000 --bc-epochs 10 --minutes 5 --save /tmp/v340_5min`)**:
  - **Training (`300.36 s`, `723` updates, `4,164,305` env steps, `Sim 19h 18m`)**: **`15,036 arena_steps/s | 45,108 agent_steps/s`** profiled active (`13,838 / 41,513` e2e). Promoted **`T1 → T2` (Upd 150) → `T3` (Upd 360) → `T4 Grandmaster` (Upd 660)** with `MaxRunes 4 → 8 → 16`.
  - **40-Match Gauntlet (`--eval /tmp/v340_5min`, `0.20 s`)**: **`SenseiWR_40 = 47.5%`** (`L 55.0% | R 40.0%`, `T1 50% | T2 50% | T3 40% | T4 50%`), `Elo = 1240.2`, `Mean Dmg 40.6 / 92.5`, **`AvgSpellLen = 6.56`**, **`AgentActiveRunes = 32/45`**, `aim_err = 0.4°`, `hit_rate(T2) = 13.6%`, `Manip_Casts = 44`, `Warp_Casts = 4`.
- **GUI Smoke Test**: `timeout 4 ./target/release/runeforge` initialized Vulkan/Wayland cleanly (`GUI_EXIT=124`).


---

## 15. `v3.5.0` — Continuous PIC/FLIP-Lite Fluids, Screen-Space Metaball WGSL Pipeline & 69-Rune Mega-Expansion

Measured on `research/v3.5-fluids-69runes` with `RUSTFLAGS="-C target-cpu=native"` (`CHECKPOINT_VERSION_V2 = 45`, `RUNE_COUNT = 69`, `RUNE_ACTION_COUNT = 72`, `RUNE_VOCAB_SIZE = 70`, `72/72` tests passing, `0` warnings, zero `unsafe`).

### 15.1 Hardware & Kernel Microbenchmarks (`./target/release/runeforge --bench --runs 5`)

| Benchmark | Median Time | p95 Time | Throughput | Latency / Step |
| :--- | :---: | :---: | :---: | :---: |
| **`Arena_Chaos_4M`** (`4000 ticks`) | `118.03 ms` | `118.60 ms` | `33,890 steps/s` | `0.0295 ms/step` |
| **`Elemental_Stress`** (`3000 ticks`) | **`160.73 ms`** | `173.86 ms` | **`18,665 steps/s`** | `0.0536 ms/step` |
| **`Parallel_Rollout_Bo3`** (`2000 steps`) | `76.23 ms` | `147.99 ms` | `26,235 steps/s` | `0.0381 ms/step` |
| **`PPO_Update_v2`** (`8192 trans`) | `299.54 ms` | `308.20 ms` | — | `299.54 ms/update` |

*Per-phase profile (`400` ticks, `4` mages):*
- `gru_and_heads_fwd`: `0.0788 ms/step` (`32.2%`)
- `particles_physics`: `0.0735 ms/step` (`30.1%`)
- `spatial_grid_build`: `0.0588 ms/step` (`24.1%`)
- `terrain_grid`: `0.0149 ms/step` (`6.1%`)
- `spatial_encoder_fwd`: `0.0102 ms/step` (`4.2%`)
- `fluid_wind_fields`: `0.0080 ms/step` (`3.3%`)
- `grammar_masking`: `0.0002 ms/step` (`0.1%`)

### 15.2 Fresh 3-Minute Headless `--train --profile-train` (`16` envs, `8000`-step `BC`, Sensei Auto-Ladder)

- **BC Pretrain (`8000` samples, `10` epochs)**: `9.97 s`, `BC_Loss = 1.3338`, `Rune_Acc = 95.2%`, `WR vs Sensei = 62.5%` (`Left 75.0% / Right 50.0%`).
- **Auto-Ladder & Updates**: `383` PPO updates (`2,210,645` env steps, `10h 16m` simulated combat) in `180.17 s` wall-clock; promoted `T1 -> T2` (upd 85, `WR 75.0%`) and `T2 -> T3` (upd 295, `WR 83.3%`) and reached `MaxRunes = 16` (upd 340).
- **Throughput**: **`39,776 agent_steps/s`** active (`13,258 arena_steps/s`, `166,131.8 ms` active time; `36,677 agent_steps/s` wall-clock).
  - `ppo_backward_and_optim`: `66,585.89 ms` (`40.1%`)
  - `sim_step`: `52,828.52 ms` (`31.8%`)
  - `policy_forward_rollout`: `32,826.52 ms` (`19.8%`)
  - `obs_and_spatial_grid`: `11,859.67 ms` (`7.1%`)
  - `sensei_eval_overhead`: `1,166.28 ms` (`0.7%`)
  - `checkpoint_compress_io`: `864.90 ms` (`0.5%`)

### 15.3 40-Match Gauntlet Evaluation (`--eval /tmp/v350_3min.rfv2`, `0.51 s`)

- **Score**: `SenseiWR_40 = 37.5%` (`Left 40.0% | Right 35.0%`), Tiers `T1 50.0% | T2 20.0% | T3 40.0% | T4 40.0%`, `Elo = 1041.9`, `Mean Dmg Dealt/Tk = 55.3 / 111.9`.
- **Arsenal Usage (`69` Runes)**: `AvgSpellLen = 3.71`, **`AgentActiveRunes (>1%) = 27 / 69`** (`SimTotal 26 / 69`), with new v3.5.0 rune **`Sacrifice`** already entering Top-10 (`Self 11.4%, Wind 11.3%, Redirect 7.8%, Bolt 6.1%, Hurl 4.6%, Fire 4.4%, Zone 2.8%, HeavyArc 2.7%, Lightning 2.2%, Sacrifice 2.1%`).
- **GUI Smoke Test (`timeout 4 ./target/release/runeforge`)**: Clean Vulkan/Wayland initialization, `fluid_resolve.wgsl` + all `effects.wgsl` shaders validated (`EXIT_CODE = 124`, zero `wgpu` validation errors).

---

## 16. v3.6.0 Release Benchmarks (`100% v45` Compatible, `80/80` Tests, `0` Warnings, `0` `unsafe`)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, fixed `seed = 42`):

| Benchmark | Median Time | p95 Time | Throughput | Latency / Step |
| :--- | :---: | :---: | :---: | :---: |
| **`Arena_Chaos_4M`** (`4000 ticks`) | **`116.20 ms`** | `117.73 ms` | **`34,425 steps/s`** | `0.0290 ms/step` |
| **`Elemental_Stress`** (`3000 ticks`) | `186.02 ms` | `186.70 ms` | `16,127 steps/s` | `0.0620 ms/step` |
| **`Parallel_Rollout_Bo3`** (`2000 steps`) | `107.08 ms` | `121.12 ms` | `18,678 steps/s` | `0.0535 ms/step` |
| **`PPO_Update_v2`** (`8192 trans`) | **`299.86 ms`** | `314.54 ms` | — | `299.86 ms/update` |

- **Per-phase profile (`400` ticks, `4` mages)**: `gru_and_heads_fwd` `0.0879 ms` (`31.7%`), `particles_physics` `0.0823 ms` (`29.8%`), `spatial_grid_build` `0.0680 ms` (`24.6%`), `terrain_grid` `0.0166 ms` (`6.0%`), `spatial_encoder_fwd` `0.0114 ms` (`4.1%`), `fluid_wind_fields` `0.0103 ms` (`3.7%`), `grammar_masking` `0.0002 ms` (`0.1%`).
- **`v45` Checkpoint Compatibility (`--eval models/autosave_latest.rfv2`, `0.20 s`)**: Loaded `Gen 96348` (`552,384,556` steps, `Sim 106d 13h`) cleanly — `SenseiWR_40 = 85.0%` (`Left 90.0% | Right 80.0%`, `T1 80% / T2 80% / T3 90% / T4 90%`, `Elo 1572.1`, `Mean Dmg Dealt/Tk 215.5 / 16.8`).
- **Verification**: `80/80` unit & GPU/Golden-Trace tests passed (`1.04s`), `0` compiler warnings, `0` `unsafe` blocks in `src/`, GUI smoke test (`timeout 4 ./target/release/runeforge`, exit code `124`).

---

## 17. v3.7.0 Release Benchmarks (`84` Runes, `v46` Upgraded Vision, `83/83` Tests, `0` Warnings, `0` `unsafe`)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, fixed `seed = 42`, `CHECKPOINT_VERSION_V2 = 46`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 87`, `FIELD_ENT = 10×10`, `CORE_SCALAR_DIM = 72`, `SCALAR_OBS_DIM = 356`, `FUSED_IN_DIM = 400`, `CRITIC_FUSED_IN_DIM = 418`):

### 17.1 Hardware & Kernel Microbenchmarks (`--bench --runs 5`, v3.7.0 vs v3.6.0)

| Benchmark | v3.6.0 Median | v3.7.0 Median | v3.7.0 p95 | v3.7.0 Throughput | Delta vs v3.6.0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arena_Chaos_4M`** (`4000 ticks`) | `116.20 ms` | **`119.02 ms`** | `119.97 ms` | `33,609 steps/s` | `+2.4%` (`+15` Mythic runes) |
| **`Elemental_Stress`** (`3000 ticks`) | `186.02 ms` | **`154.78 ms`** | `158.30 ms` | **`19,382 steps/s`** | **`-16.8%` faster** |
| **`Parallel_Rollout_Bo3`** (`2000 steps`) | `107.08 ms` | **`77.34 ms`** | `184.22 ms` | **`25,860 steps/s`** | **`-27.8%` faster** |
| **`PPO_Update_v2`** (`8192 trans`) | `299.86 ms` | **`289.56 ms`** | `299.81 ms` | `289.56 ms/update` | **`-3.4%` faster** |

- **Per-phase profile (`400` ticks, `4` mages)**: `gru_and_heads_fwd` `0.0801 ms` (`33.4%`), `particles_physics` `0.0706 ms` (`29.4%`), `spatial_grid_build` `0.0571 ms` (`23.8%`), `terrain_grid` `0.0145 ms` (`6.1%`), `spatial_encoder_fwd` `0.0097 ms` (`4.0%`), `fluid_wind_fields` `0.0076 ms` (`3.2%`), `grammar_masking` `0.0003 ms` (`0.1%`).

### 17.2 Real `v45 -> v46` Checkpoint Migration & Double Verification

- **Migration (`--migrate-v45 models/autosave_latest.rfv2 models/legend_v370_migrated.rfv2`, `0.41 s`)**: Migrated `4` agents + `24` HoF policies (`313,405 -> 320,164` params/agent, `8,775,340` v45 params preserved bit-exact; `FieldEnc 7->10` & `fc_fused +12` zero-initialized; `Gen 96348`, `SimTime 106d 13h`, `TopElo 1572.1`, `Tier T4`, `MaxRunes 16`).
- **Pre-Train `--eval models/legend_v370_migrated.rfv2` (`0.20 s`)**: `SenseiWR_40 = 82.5%` (`Left 85.0% | Right 80.0%`, `T1 80% / T2 80% / T3 90% / T4 80%`, `Elo 1572.1`, `Mean Dmg Dealt/Tk 215.3 / 24.9`, `aim_err = 0.0°`).
- **2-Min Post-Migration `--train --resume models/legend_v370_migrated.rfv2 --bc-steps 0 --minutes 2 --profile-train --save /tmp/v370_migrated_2m.rfv2`**:
  - `278` PPO updates in `120.13 s` (`Gen 96348 -> 96626`, `553,981,700` steps, `Sim 106d 20h 46m`), **`43,042 agent_steps/s`** active (`14,352 arena_steps/s`) / `39,872 agent_steps/s` e2e, `0` NaN.
  - Balanced multi-map/multi-mode rotation (`2,624` rounds): Modes `1v1 31% | 2v2 41% | FFA 28%`, Biomes `Spire 21% | Magma 19% | Temple 20% | Sky 20% | Vault 20%`.
  - Timing breakdown (`111,282.4 ms` active): `sim_step 36.9%`, `ppo_backward_and_optim 35.2%`, `policy_forward_rollout 18.9%`, `obs_and_spatial_grid 7.9%`, `sensei_eval_overhead 0.6%`, `checkpoint_compress_io 0.4%`.
- **Post-2m `--eval /tmp/v370_migrated_2m.rfv2` (`0.24 s`)**: **`SenseiWR_40 = 85.0%`** (`Left 90.0% | Right 80.0%`, `T1 80% / T2 90% / T3 80% / T4 90%`, `Elo 1522.6`, `Mean Dmg Dealt/Tk 238.6 / 26.0`, `aim_err = 0.0°`).
- **Verification**: `83/83` unit, Golden-Trace & GPU WGSL validation tests passed (`1.73 s`), `0` compiler warnings, `0` `unsafe` blocks in `src/`, GUI smoke test (`timeout 4 ./target/release/runeforge`, `GUI_EXIT = 124`).

---

## 18. v3.8.0 Release Benchmarks (`POP / Unweave`, `+4` Perception Channels `v47`, `7` Biomes, `94/94` Tests, `0` Warnings, `0` `unsafe`)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, fixed `seed = 42`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `CORE_SCALAR_DIM = 76`, `SCALAR_OBS_DIM = 360`, `FUSED_IN_DIM = 404`, `CRITIC_FUSED_IN_DIM = 422`, `Biome::ALL.len() = 7`):

### 18.1 Hardware & Kernel Microbenchmarks (`--bench --runs 5`, v3.8.0 vs v3.7.0)

| Benchmark | v3.7.0 Median | v3.8.0 Median | v3.8.0 p95 | v3.8.0 Throughput | Delta vs v3.7.0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arena_Chaos_4M`** (`4000 ticks`) | `119.02 ms` | **`106.96 ms`** | `108.82 ms` | **`37,399 steps/s`** | **`-10.1%` faster** |
| **`Elemental_Stress`** (`3000 ticks`) | `154.78 ms` | **`153.94 ms`** | `155.51 ms` | **`19,488 steps/s`** | **`-0.5%` faster** |
| **`Parallel_Rollout_Bo3`** (`2000 steps`) | `77.34 ms` | **`72.65 ms`** | `212.31 ms` | **`27,528 steps/s`** | **`-6.1%` faster** |
| **`PPO_Update_v2`** (`8192 trans`) | `289.56 ms` | **`280.31 ms`** | `281.95 ms` | `280.31 ms/update` | **`-3.2%` faster** |

- **Per-phase profile (`400` ticks, `4` mages)**: `gru_and_heads_fwd` `0.0793 ms` (`33.2%`), `particles_physics` `0.0691 ms` (`28.9%`), `spatial_grid_build` `0.0594 ms` (`24.8%`), `terrain_grid` `0.0138 ms` (`5.8%`), `spatial_encoder_fwd` `0.0097 ms` (`4.0%`), `fluid_wind_fields` `0.0075 ms` (`3.1%`), `grammar_masking` `0.0003 ms` (`0.1%`).

### 18.2 2-Min Headless Training, 7-Biome Distribution & Verification

- **2-Min `--train --bc-steps 0 --minutes 2 --profile-train --save /tmp/v380_verify.rfv2`**:
  - `281` PPO updates in `120.09 s` (`1,616,997` env steps, `7h 29m` sim time), **`43,762 agent_steps/s`** active (`14,586 arena_steps/s`) / `40,396 agent_steps/s` e2e, `0` NaN.
  - Balanced 7-biome × 3-mode rotation (`1,083` rounds): Modes `1v1 63% | 2v2 23% | FFA 14%`; Biomes `Spire 16% | Magma 16% | Temple 14% | Sky 14% | Vault 13% | Glacier 13% | Sanctum 14%`.
  - Action telemetry: `Heal Casts 322 | POP Unweaves 20,937 (total live casts: 21,285)`.
  - Timing breakdown (`110,857.8 ms` active): `sim_step 36.2%`, `ppo_backward_and_optim 35.9%`, `policy_forward_rollout 19.6%`, `obs_and_spatial_grid 7.9%`, `checkpoint_compress_io 0.4%`.
- **Verification**: `94/94` unit, Golden-Trace & GPU WGSL validation tests passed (`1.02 s`), bit-exact `v46 -> v47` migration verified (`test_migrate_v46_to_v47_preserves_old_logits_bit_exact`), `0` compiler warnings, `0` `unsafe` blocks in `src/`, GUI smoke test (`timeout 4 ./target/release/runeforge`, `GUI_EXIT = 124`).

---

## 19. v3.9.0 Release Benchmarks (Full `1×–4×` Rune Resonance for 84 Runes, `100% v47` Compatible, `104/104` Tests, `0` Warnings, `0` `unsafe`)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, fixed `seed = 42`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`):

### 19.1 Hardware & Kernel Microbenchmarks (`--bench --runs 5`, v3.9.0 vs v3.8.0)

| Benchmark | v3.8.0 Median | v3.9.0 Median | v3.9.0 p95 | v3.9.0 Throughput | Delta vs v3.8.0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arena_Chaos_4M`** (`4000 ticks`) | `106.96 ms` | **`76.80 ms`** | `80.67 ms` | **`52,080 steps/s`** (`0.0192 ms/step`) | **`-28.2%` faster** |
| **`Elemental_Stress`** (`3000 ticks`) | `153.94 ms` | **`134.75 ms`** | `139.19 ms` | **`22,263 steps/s`** (`0.0449 ms/step`) | **`-12.5%` faster** |
| **`Parallel_Rollout_Bo3`** (`2000 steps`) | `72.65 ms` | **`75.99 ms`** | `202.35 ms` | `26,319 steps/s` (`0.0380 ms/step`) | `+4.6%` |
| **`PPO_Update_v2`** (`8192 trans`) | `280.31 ms` | **`284.65 ms`** | `347.30 ms` | `284.65 ms/update` | `+1.5%` |

- **Per-phase profile (`400` ticks, `4` mages)**: `gru_and_heads_fwd` `0.0803 ms` (`35.8%`), `particles_physics` `0.0582 ms` (`25.9%`), `spatial_grid_build` `0.0566 ms` (`25.2%`), `terrain_grid` `0.0111 ms` (`4.9%`), `spatial_encoder_fwd` `0.0103 ms` (`4.6%`), `fluid_wind_fields` `0.0078 ms` (`3.5%`), `grammar_masking` `0.0003 ms` (`0.1%`).

### 19.2 1-Min Headless Training, `v47` Eval & Verification

- **1-Min `--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1 --save /tmp/v390_verify.rfv2`**:
  - BC Pretrain: `1.02 s` | `BC_Loss = 10.9566` | `Rune_Acc = 58.4%` | `WR vs Sensei = 37.5%` (`Left 25.0% / Right 50.0%`).
  - PPO Train: `133` updates in `60.02 s` (`767,121` env steps, `600` rounds, `18,992` live casts), **`38,243 agent_steps/s`** e2e (`12,748 arena_steps/s`), `0` NaN.
  - Reloaded `--eval /tmp/v390_verify.rfv2` (`0.74 s`, bit-identical): `SenseiWR_50 = 14.0%`, `Elo = 828.8`, `AvgSpellLen = 5.10`, `AgentActiveRunes = 23/84`.
- **`v47` Checkpoint Compatibility (`--eval models/best_champion.rfv2`, `0.76 s`)**: Loaded `Gen 60280` (`346,721,018` steps, `Sim 66d 21h`) cleanly — `SenseiWR_50 = 80.0%` (`T1 40% T2 60% T3 100% T4 80% T5 80% | T6 100% T7 80% T8 80% T9 80% T10 100%`, `Left 76.0% | Right 84.0%`, `Elo 1709.4`, `Mean Dmg Dealt/Tk = 412.1 / 119.7`).
- **Verification**: `104/104` unit, Golden-Trace & GPU WGSL validation tests passed (`2.91 s`), `0` compiler warnings, `0` `unsafe` blocks in `src/`, GUI smoke test (`timeout 4 ./target/release/runeforge`, `GUI_EXIT = 124`).

---

## RuneForge v4.0.0 (`v48`, 88 Runes, 7 Interactive Biomes & Deep Elemental Reactions)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, `seed = 42`, `110/110` tests passing in `2.86 s`, `0` warnings, `0` `unsafe`):

| Scenario | Median | p95 | Throughput |
| :--- | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks) | **86.65 ms** | 101.09 ms | **46,163 steps/s** (`0.0217 ms/step`) |
| **Elemental_Stress** (3,000 ticks) | **141.76 ms** | 143.83 ms | **21,162 steps/s** (`0.0473 ms/step`) |
| **Parallel_Rollout_Bo3** (2,000 steps) | **73.67 ms** | 252.65 ms | **27,147 steps/s** (`0.0368 ms/step`) |
| **PPO_Update_v2** (8,192 transitions, `v48`, 92 actions) | **281.33 ms** | 289.73 ms | **281.33 ms/update** |

- **1-Min Fresh Headless Training (`--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1`)**: **39,044 agent_steps/s** (**12,013 arena_steps/s**), `126` PPO updates (`726,967` env steps, `524` rounds across all 7 interactive biomes & 4 modes `1v1 38% | 2v2 25% | FFA 16% | 3v1 21%`), `AvgSpellLen = 4.07`, `AgentActiveRunes = 21/88`, `SenseiWR_50 = 30.0%` after 60 s from scratch, `0` NaN.

---

## RuneForge v4.1.0 (`v49`, AlphaStar PFSP + Resonance-Aware `RuneBufSeq` + `--arena`)

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, `./target/release/runeforge --bench --runs 5`, `seed = 42`, `113/113` tests passing in `3.38 s`, `0` warnings, `0` `unsafe`, GUI smoke test `GUI_EXIT = 124`):

| Scenario | Median | p95 | Throughput |
| :--- | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks) | **97.45 ms** | 101.18 ms | **41,048 steps/s** (`0.0244 ms/step`) |
| **Elemental_Stress** (3,000 ticks) | **167.78 ms** | 169.39 ms | **17,881 steps/s** (`0.0559 ms/step`) |
| **Parallel_Rollout_Bo3** (2,000 steps) | **113.82 ms** | 120.38 ms | **17,572 steps/s** (`0.0569 ms/step`) |
| **PPO_Update_v2** (8,192 transitions, `v49`, 92 actions) | **304.17 ms** | 310.37 ms | **304.17 ms/update** |

- **Per-phase profile (`400` ticks, `4` mages)**: `gru_and_heads_fwd` `0.0875 ms` (`36.5%`), `particles_physics` `0.0659 ms` (`27.5%`), `spatial_grid_build` `0.0541 ms` (`22.6%`), `terrain_grid` `0.0126 ms` (`5.2%`), `spatial_encoder_fwd` `0.0110 ms` (`4.6%`), `fluid_wind_fields` `0.0081 ms` (`3.4%`), `grammar_masking` `0.0003 ms` (`0.1%`).
- **4-Min Wall-Clock A/B (`v4.1.0` `v49` vs `v4.0.0` `v48`, `--fresh --bc-steps 6000 --bc-epochs 8 --minutes 4 --mode all`)**:
  - **Baseline `v4.0.0` (`Exp 0`):** `SenseiWR_50 = 28.0%` (`T6–T10 = 16.0%`), `Mean Dmg = 152.9 / 220.0` (`0.70×`), `36,595 agent_steps/s` (`470` upd).
  - **`v4.1.0` (`PFSP + Resonance-Aware RuneBufSeq`):** `SenseiWR_50 = 48.0%` (**+20.0 pp**, `T6–T10 = 52.0%`), `Mean Dmg = 250.4 / 148.8` (**1.68×**), `37,100 agent_steps/s` (`472` upd), **`--arena` = `64.3%` (27/42) vs `v4.0.0`** (`Mean Dmg 193.8 vs 115.2`).

---

## v4.4.0 Brain & Capacity Architecture Benchmarks (`v50`, `RUSTFLAGS="-C target-cpu=native"`)

Measured via `./target/release/runeforge --bench --runs 5` after accepting `RuneStateEnc (88→32)`, 4-Head Relational Cross-Entity Attention (`21` entities), 1D Causal Depthwise Conv (`k=3`) in `RuneBufSeq`, expanded `head_aux` (`AUX_DIM 5→9`), and Asymmetric Critic `PRIV_CRITIC_DIM 18→26` + Critic SimBa Pre-RMSNorm ResFFN (`128→192→128`):

| Scenario | `v4.3.0` (`e714a19`, `v49`) median / p95 | `v4.4.0` (`v50`) median / p95 | `v4.4.0` Throughput |
| :--- | ---: | ---: | ---: |
| **Arena_Chaos_4M** (4,000 ticks) | 124.93 ms / 129.32 ms | 159.48 ms / 172.16 ms | 25,082 steps/s (`0.0399 ms/step`) |
| **Elemental_Stress** (3,000 ticks) | 140.11 ms / 144.18 ms | 168.90 ms / 169.89 ms | 17,762 steps/s (`0.0563 ms/step`) |
| **Parallel_Rollout_Bo3** (2,000 steps) | 75.24 ms / 213.67 ms | 149.97 ms / 153.76 ms | 13,336 steps/s (`0.0750 ms/step`) |
| **PPO_Update_v2** (8,192 trans) | 278.57 ms / 285.37 ms | 369.93 ms / 385.72 ms | 369.93 ms/update |

Real 10-minute `--train --fresh --mode all --profile-train` throughput on `v4.4.0`: **33,842 agent_steps/s e2e** (**36,815 active**), **1,086 updates / 6.26M env steps** (`1d 5h` simulated combat), **0 NaN**, lifting 10-minute `SenseiWR_50` from **34.0% → 56.0%** (`+22.0 pp`), `DraftWR_14` from **21.4% → 35.7%** (`+14.3 pp`), and winning direct 42-match `--arena` **52.4% (22/42)** with **+47.1%** damage advantage (`217.4` vs `147.8`). See [RL_V44_RESEARCH_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/RL_V44_RESEARCH_REPORT.md) for all 9 isolated A/B experiments.

---

## RuneForge v4.5.0 (`Brain v51` + 3-Tier Combat Drills) Verification Benchmarks

Measured on the target workstation (`RUSTFLAGS="-C target-cpu=native"`, `rustc 1.100.0`, `--bench --runs 5` + 4-minute fresh `--train --mode all --profile-train`):

| Benchmark / Metric | Result (v4.5.0 / `v51`) | Notes |
| :--- | ---: | :--- |
| **`Arena_Chaos_4M`** (4,000 ticks) | **151.49 ms** median / 153.69 ms p95 | **26,405 steps/s** (`0.0379 ms/step`) |
| **`Elemental_Stress`** (3,000 ticks) | **158.47 ms** median / 159.32 ms p95 | **18,932 steps/s** (`0.0528 ms/step`) |
| **`Parallel_Rollout_Bo3`** (2,000 steps) | **111.25 ms** median / 119.95 ms p95 | **17,977 steps/s** (`0.0556 ms/step`) |
| **`PPO_Update_v2`** (8,192 transitions) | **374.28 ms** median / 386.53 ms p95 | 14-ch Local + 8-ch Global + 32-ent Attention + 100 self scalars |
| **4-Min Fresh `--train --mode all`** | **10,001 arena_st/s / 31,255 agent_st/s** | 389 updates, `10h 25m` sim, T1→T2 promoted (`75%` WR), `LeagueActiveRunes 39/88` |
| **Cross-Version `--arena` (`v51 vs v50`)** | **0.74 s** (42 paired-seed matches) | Direct duel vs frozen `v50` (`models/autosave_latest.rfv2`) via `v50_compat.rs` |
| **Release Test Suite** | **123 / 123 passed** (`5.85 s`) | `0` compiler warnings, `0` `unsafe` blocks, exact `f64` FD gradients & L↔R symmetry |

---

## RuneForge v4.7.0 (`v51` Engine & Observation R&D Optimization Sprint, `Opt-Exp 0..12`)

Measured on Intel Core i7-1165G7 (`RUSTFLAGS="-C target-cpu=native"`, `rustc 1.100.0`, cooled `43–45°C`), keeping 100% bit-exact `v51` physics/rewards/PPO schemas and zero edits to `src/bench/golden_trace.rs` or `models/*.rfv2`. Full 12-experiment log in **[OPTIMIZATION_V47_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/OPTIMIZATION_V47_REPORT.md)**:

| Benchmark / Metric | `Opt-Exp 0` (v4.6.0 / v51) | `Opt-Exp Final` (v4.7.0 / v51) | Speedup / Change |
| :--- | :---: | :---: | :--- |
| **`Arena_Chaos_4M`** (`4,000` ticks) | `146.11 ms` (`27,377 steps/s`) | **`121.75 ms` (`32,854 steps/s`)** | **`+20.0%` throughput** (`-16.7%` latency) |
| **`Elemental_Stress`** (`3,000` ticks) | `138.99 ms` (`21,585 steps/s`) | `138.90 ms` (`21,598 steps/s`) | Stable (`-0.1%`) |
| **`Parallel_Rollout_Bo3`** (`2,000` steps) | `100.36 ms` (`19,929 steps/s`) | **`84.51 ms` (`23,666 steps/s`)** | **`+18.8%` throughput** (`-15.8%` latency) |
| **`spatial_encoder_fwd`** (`pool_spatial_features`) | `0.0150 ms/step` | **`0.0034 ms/step`** | **`4.4×` faster** (`-77.3%`, branchless `f32x8`) |
| **`spatial_grid_build`** | `0.0634 ms/step` | **`0.0518 ms/step`** | **`-18.3%`** (`O(1)` abyss cache, `raycast_dda`, Top-K) |
| **`gru_and_heads_fwd`** | `0.1084 ms/step` | **`0.0960 ms/step`** | **`-11.4%`** (faster pooled input + SIMD) |
| **Per-Phase Sum (`run_phase_profile_v2`)** | `0.2653 ms/step` | **`0.2295 ms/step`** | **`-13.5%`** across all 7 phases |
| **Steady-State `60u` `--train --bc-steps 0`** | `31.12 s` (`34,672` E2E / `36,883` active) | **`27.96 s` (`38,600` E2E / `39,146` active)** | **`+11.3%` E2E** (`obs -16.4%`, `fwd -10.4%`, `sim -9.5%`) |
| **Full E2E `150u` `--train --bc-steps 6000`** | `83.49 s` (`32,311` E2E / `35,350` active) | **`74.17 s` (`36,373` E2E / `36,810` active)** | **`-11.2%` elapsed** (`+12.6%` E2E, `obs -12.7%`) |
| **Cross-Version `--arena` (`v51 vs v50`)** | `0.74 s` (v4.5 baseline) | **`0.67 s`** (42 matches vs `v441` legend) | `v50_compat.rs` 100% preserved |
| **Release Test Suite & GUI Smoke** | `124 / 124` | **`124 / 124 passed`** (`0` warnings, `0` `unsafe`) | Clean GUI exit `124` (`timeout 4`) |
