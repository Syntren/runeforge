# AGENTS.md — RuneForge Contributor & AI Coding Agent Guide

## 1. Repository Architecture

| Module / Path | Responsibility |
| :--- | :--- |
| [src/main.rs](file:///mnt/storage/My/Projects/RuneForge/src/main.rs) | CLI entrypoint (`--bench`, `--eval`, `--train`, `--fresh`, `--resume`, `--minutes`, `--updates`, `--sensei`, `--profile-train`, `--save`), native GUI startup. |
| [src/runes/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/runes/mod.rs) | 44 physical `Rune` definitions across 6 categories, `[Delivery -> Modifiers* -> Effect+\|Manip+ -> Trigger...]` live grammar masking (`RUNE_ACTION_COUNT = 47`), spell compilation. |
| [src/sim/](file:///mnt/storage/My/Projects/RuneForge/src/sim/mod.rs) | Deterministic 60 Hz 2D physics (`FIXED_DT = 1/60`): `terrain.rs` (`800×400` destructible material grid & fracturing `TerrainChunk`s), `fields.rs` (`160×80` SIMD wind/fluid/temp/steam + SoA particles), `entities.rs` (`MageState`, bounded 2D cursor), `spells.rs` (44-rune execution, manipulators, beam clashes). |
| [src/rl/spatial.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/spatial.rs) | `SpatialObservation`, `LiveActionMask`, `LocalGrid` (`9×12×16`) / `GlobalGrid` (`6×8×16`) + `SPATIAL_POOL_DIM = 624`, discrete polar aim encoding/decoding (`21×5` relative + `16×5` ego), horizontal mirroring (`mirror_spatial_obs`, `mirror_action`, `mirror_discrete_polar_bin`). |
| [src/rl/obs.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/obs.rs) | `RewardSnapshot`, `compute_step_reward`, `SingleHandAction`, `PRIV_CRITIC_DIM = 16`, `compute_critic_privileged_features`, `mirror_priv_critic`. |
| [src/rl/ppo_v2.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/ppo_v2.rs) | `SpatialGRUActorCritic` (`CHECKPOINT_VERSION_V2 = 43`), `StructuredEncoder`, `CriticNet` (`HL-Gauss 31` bins `[-4.2, +4.2]`), `BcActorAnchor`, `head_aux` (`AUX_DIM = 5`), `faer` batched GEMM + `par_iter` AdamW + T-BPTT (`TBPTT_HORIZON = 32`), `add_conditional_entropy_grad`, `debug_verify_finite_diff_gradients`. |
| [src/rl/league.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/league.rs) | 4-agent non-clone league (**Vaelor, Nyxis, Kaelen, Sorin**), `PersistentTrainEnv` (`round_rune_counts`, `round_clear_counts`), `SenseiTier` (`T1–T4`), Auto-Ladder (`evaluate_vs_sensei_split`), 40-match `evaluate_policy_30_matches` gauntlet, hyperparameter-only PBT (`pbt_evolve_step`). |
| [src/rl/checkpoint.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/checkpoint.rs) | `RFV2` (zlib) / `RFV3` (`lz4_flex`) serializer (`CHECKPOINT_VERSION_V3 = 43`), fast header metadata scan (`CheckpointMeta`), `models/` best-checkpoint autoloading. |
| [src/rl/cli_train.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/cli_train.rs) | Headless CLI training/eval loop, `--profile-train` timing reporter, Ctrl+C / SIGTERM safe autosave (`models/autosave_latest.rfv2`). |
| [src/bench/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/bench/mod.rs) | Deterministic `--bench --runs N` harness (`Arena_Chaos_4M`, `Elemental_Stress`, `Parallel_Rollout_Bo3`, `PPO_Update_v2`) and per-phase microprofiler. |
| [src/render/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/render/mod.rs) & [src/ui/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/ui/mod.rs) | 4-pass `wgpu` Dark Arcane renderer, GUI loop (`ACTION_REPEAT = 4`, `cached_ai_inputs`, `act_eval`), `Play P1` controls (`WASD`/Arrows, `Space` jump, `R` CLEAR, `C` camera reset, `V` toggle `AI Vision Inspector`). |

---

## 2. Schemas & Hard Invariants

### Observation, Action & Checkpoint Schemas
- **`SpatialObservation`** (`src/rl/spatial.rs`):
  - `local_grid`: `9 × 12 × 16` (`LOCAL_FLAT = 1728`, `48 px/cell` egocentric window `[Solid, Metal, Fire, Acid/Lava, EnemyProj/Zone/Beam, Grav/Boulder, Wind, Mage, Water]`), pooled `2×2` stride-2 to `9×6×8`.
  - `global_grid`: `6 × 8 × 16` (`GLOBAL_FLAT = 768`, `[Solid, Metal, Fire/Acid/Lava, Mages, Water, VoidLevel]`), pooled to `6×4×8` (`SPATIAL_POOL_DIM = 432 + 192 = 624`).
  - `scalar`: `SCALAR_OBS_DIM = 272` (`0..60` core self/cursor/matter/rays, `PROJ_BASE=60` `8×8`, `FIELD_ENT_BASE=124` `4×7`, `OPP_BASE=152` `3×40` enemy-first sorted).
  - `rune_buf_ids`: `[u8; 8]` (`RUNE_VOCAB_SIZE = 45`: `0 = Empty`, `1..=44 = (Rune as u8) + 1`).
  - `priv_critic` (training only): `[f32; 16]` (`PRIV_CRITIC_DIM = 16`).
- **`SingleHandAction`** & Aim Decoding:
  - Discrete heads: `move_dir (3)`, `jump (2)`, `rune_act (47)`: `0 = Wait`, `1 = CAST`, `2 = CLEAR`, `3..=46 = Rune[0..43]`.
  - Autoregressive polar aim (`aim_ctx(64) + aim_rune_emb[rune_act]`): `mode (2)`, `rel_ang (21)` (`REL_ANG_BINS_DEG`), `ego_ang (16)`, `dist (5)` (`REL_DIST_MULTS` / `EGO_DIST_FRACS`).
- **Checkpoints (`.rfv2`)**:
  - Current version: `CHECKPOINT_VERSION_V2 = 43`. Always bump `CHECKPOINT_VERSION_V2` when adding/resizing weights or changing `SpatialObservation` / `PRIV_CRITIC_DIM` layouts (`models/*.rfv2` is gitignored).

### Non-Negotiable Simulation, Symmetry & Evaluation Rules
1. **Zero Anti-Goodhart / Cheating Tolerance**: NEVER weaken `SenseiTier` (`T1–T4`) AI, simplify 3-layer physics, reduce the 44 runes, add aim-bot snapping inside `SimState`, or loosen unit-test assertions to pass checks.
2. **Exact Mirror Symmetry**: Any change to observations, polar bins, or `PRIV_CRITIC` **must** preserve exact `Left ↔ Right` mirroring (`test_v3_mirror_obs_and_action_symmetry`, `test_hl_gauss_and_priv_critic_symmetry`, `test_hybrid_polar_aim_mirror_and_roundtrip`).
3. **Training / Eval / GUI Parity**: All inference paths (`league.rs`, `cli_train.rs`, `render/mod.rs`) step neural policies at `ACTION_REPEAT = 4` (`15 Hz`), clearing `rune_action = 0` and `jump = false` on sub-ticks `1..3` while holding movement/aim.
4. **Sentinel Index Invariant**: `PersistentTrainEnv::round_rune_counts[slot][0]` corresponds to token `0` (empty slot) and **must always remain `0`** (enforced by `test_exp9_ladder_curriculum_and_bc_smoothing`). Track non-rune per-round counters (such as `round_clear_counts`) in separate fields.
5. **Anti-CLEAR Contract**: `compute_step_reward` must subtract `-0.35` on `clear_cd` increase (`test_exp7_kl_anchor_and_anti_clear_reward`); `kl_anchor` automatically frees after `ppo_step_count > 360`.

---

## 3. Build, Test, Train & Eval Commands

```bash
# Always build/test with native CPU instructions locally (AVX2/FMA/AVX-512)
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Deterministic hardware & PPO microbenchmarks
./target/release/runeforge --bench --runs 5

# Fresh training (Sensei Auto-Ladder, 16 envs, --profile-train telemetry)
./target/release/runeforge --train --fresh --bc-steps 8000 --bc-epochs 10 \
  --minutes 10 --autosave-every 100 --profile-train --save models/best_champion.rfv2

# Deterministic 40-Match Gauntlet Eval Suite (10 matches per tier T1–T4, 5L+5R)
./target/release/runeforge --eval models/best_champion.rfv2

# Launch Dark Arcane GUI (press V for AI Vision Inspector)
./target/release/runeforge
```

---

## 4. RL & Performance Pitfalls Learned (Avoid Repeating)

- **Global vs Conditional Entropy**: Raising global `entropy_coef` (`0.006 → 0.015`) destabilizes aiming/movement and causes lazy `Self+Redirect` turtling (`42.5% WR`). Isolate diversity pressure strictly inside conditional masked rune slots `[3..47)` via `add_conditional_entropy_grad`, and clamp PBT `entropy_coef` to `[0.004, 0.012]`.
- **Negative Per-Rune Penalties Penalize Multi-Rune Spells**: Subtracting reward per repeated rune harms 3–5 rune combos `N×` more than 2-rune spam (`Self+Redirect`). Use small once-per-round novelty (`+0.17` on first use) + mild `d_weaves` (`0.025`) instead.
- **Unrestricted `d_weaves` Bloats Spell Length**: High `d_weaves` (`>= 0.05`) + `novelty > 0.25` after `MaxRunes = 8` unlocks pushes `AvgSpellLen` to `4.5–5.2` junk weaves, starving `CAST_Off` and hurting DPS.
- **`CLEAR` Drift Post-KL Anchor**: After `kl_anchor` drops at step `360`, random rollout mistakes can make `CLEAR (2)` look falsely attractive if only `-0.35` is charged. Keep `round_clear_counts` progressive penalty (`-0.35` extra on `3rd+` clear in a round) and low `T_clear` at eval.
- **`f32` Finite-Diff Loss Cancellation**: When extending `debug_verify_finite_diff_gradients`, accumulate total `a_loss`/`c_loss` in **`f64`** before taking `(L(θ+ε) - L(θ-ε)) / (2ε)` to avoid `~1e-2` quantization steps on `512`-sample minibatches.
- **No `rg` Guaranteed**: On minimal Linux images, prefer `grep -rn` if `ripgrep` (`rg`) is absent.

---

## 5. Hotspots for v3.4.0 Full Optimization

Observed on `i7-1165G7` (`Exp 9y`, commit `6a999b8`) under **real `--train --profile-train`** (`752` updates, `envs = 16`, `7,816 arena_st/s` / `23,447 agent_st/s` loaded; peak `~46.6k agent_st/s` on 3-min uncontended runs) and **`--bench --runs 5`**:

### Real `--train --profile-train` Breakdown (`752` updates)
| Stage | Share of Active Time | Root Cause & v3.4.0 Optimization Direction |
| :--- | :---: | :--- |
| **`ppo_backward_and_optim`** | **`37.7%`** (`~37.7–40.4%`) | Dominated by `faer` SGEMM across 2 epochs × `mb=512` (`FUSED_IN_DIM=388/404`, `SwiGLU 128↔192`, `2× minGRU(128)`) + AdamW passes over `305K` params across 4 agents. Next wins: fused SwiGLU backward kernels, persistent Rayon scratchpools across epochs/agents, and AVX-512 SIMD AdamW update. |
| **`sim_step`** | **`30.8%`** (`~29.7–31.2%`) | 60 Hz 3-layer physics across 16 parallel arenas (`2×2`/FFA4): particle collisions, `TerrainChunk` settling, fluid/wind fields. Next wins: SIMD-vectorized SoA particle physics and spatial-hash broadphase for chunk-projectile intersections. |
| **`policy_forward_rollout`** | **`23.7%`** (`~21.5–24.6%`) | 3-phase batched GEMM forward per `ACTION_REPEAT = 4` tick across 16 arenas (Actor + Privileged Critic). Next wins: pack actor+critic encoder shared spatial pooling / quantized `f16`/`int8` rollout inference or fused `SwiGLU` + `minGRU` single-pass kernel. |
| **`obs_and_spatial_grid`** | **`6.7%`** | Building `LocalGrid(9×12×16)` + `GlobalGrid(6×8×16)` + `SCALAR_OBS(272)`. Next wins: incremental dirty tracking on puddle/fire grid layers matching `TerrainGrid`. |
| **`checkpoint_compress_io` + `sensei_eval_overhead`** | **`0.6%` + `0.5%`** | Already negligible (`lz4_flex`, eval every 30 updates). |

### `--bench --runs 5` Per-Phase Breakdown (400 ticks, 4 mages, median)
| Phase | Latency / Tick | Share | Scenario Throughputs (`--bench --runs 5`) |
| :--- | :---: | :---: | :--- |
| `gru_and_heads_fwd` | `0.1755 ms/step` | **`44.9%`** | `Arena_Chaos_4M`: **`128.30 ms`** (`31,176 steps/s`, p95 `167.29 ms`) |
| `particles_physics` | `0.0875 ms/step` | **`22.4%`** | `Elemental_Stress`: **`215.80 ms`** (`13,902 steps/s`, p95 `227.97 ms`) |
| `spatial_grid_build` | `0.0826 ms/step` | **`21.1%`** | `Parallel_Rollout_Bo3`: **`262.92 ms`** (`7,607 steps/s`, p95 `361.23 ms`) |
| `terrain_grid` | `0.0262 ms/step` | `6.7%` | `PPO_Update_v2` (8,192 trans): **`540.19 ms`** (p95 `666.54 ms`) |
| `fluid_wind_fields` | `0.0145 ms/step` | `3.7%` | |
| `spatial_encoder_fwd` | `0.0047 ms/step` | `1.2%` | |
| `grammar_masking` | `0.0001 ms/step` | `0.0%` | |
