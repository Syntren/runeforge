# AGENTS.md — RuneForge Contributor & AI Coding Agent Guide

## 0. Shared R&D Knowledge Base

> [!IMPORTANT]
> Before starting any optimization or RL architecture experiment, read **[/mnt/storage/My/Projects/Researches/INDEX.md](file:///mnt/storage/My/Projects/Researches/INDEX.md)** first (`Proven Wins` & `Rejected Pitfalls` across `RuneForge` and `elementa-rl`). Save all new experimental/optimization reports into `/mnt/storage/My/Projects/Researches/runeforge/` and update `INDEX.md`.

## 1. Repository Architecture

| Module / Path | Responsibility |
| :--- | :--- |
| [src/main.rs](file:///mnt/storage/My/Projects/RuneForge/src/main.rs) | CLI entrypoint (`--bench`, `--eval`, `--train`, `--fresh`, `--resume`, `--minutes`, `--updates`, `--sensei`, `--profile-train`, `--save`), native GUI startup. |
| [src/runes/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/runes/mod.rs) | 88 physical `Rune` definitions across 6 categories (45 base + 24 in v3.5.0 + 15 Mythic in v3.7.0 + 4 World/Reaction runes in v4.0.0: `Briar`, `SoulLink`, `NullField`, `Catalyst`), `MAX_SPELL_RUNES = 16`, `MAX_RESONANCE_TIER = 4`, `[Delivery -> Modifiers* -> Effect+\|Manip+ -> Trigger...]` live grammar masking (`RUNE_ACTION_COUNT = 92` (`91 = POP`)), spell compilation. |
| [src/sim/](file:///mnt/storage/My/Projects/RuneForge/src/sim/mod.rs) | Deterministic 60 Hz 2D physics (`FIXED_DT = 1/60`): `terrain.rs` (`800×400` destructible material grid & fracturing `TerrainChunk`s), `fields.rs` (`160×80` L1-pipelined SIMD wind/fluid/temp/`oil_density`/`smoke_density`/steam, continuous PIC/FLIP-lite incompressibility/cohesion + sparse `active_fidxs` SoA particles), `entities.rs` (`MageState`, `max_mana()`, bounded 2D cursor), `spells.rs` (84-rune execution (v3.7.0 adds `Obelisk`, `AstralEcho`, `BlackHole`, `Maelstrom`, `WorldSlash`, `Portal`, `Rewind`, `Mimic`, `SpiritWalk`, `Domain`, `Devour`, `ChronoHaste`, `Golem`, `Architect`, `Solidify`; v3.5.0): `Meteor`/`Tether`/`Nova`/`Boomerang`/`Prism`, `Sticky`/`Proximity`/`Phase`/`Cluster`/`Sacrifice`/`OnShieldBreak`, `Oil`/`Smoke`/`Magnet`/`Quake`/`FrostSpike`, `Dispel`/`Stasis`/`Jinx`/`Decoy`/`Anchor`, `Levitator`/`Pulverize`/`Multiply`). |
| [src/rl/spatial.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/spatial.rs) | `SpatialObservation`, `LiveActionMask` (blocking `Sacrifice` proportionally at `hp <= next_sac_hp_cost + 0.12 * max_hp`, `Heal` at `heal_cd > 0` or `hp >= max_hp - 8.0`), `LocalGrid` (`14×12×16`) / `GlobalGrid` (`8×8×16`) + `SPATIAL_POOL_DIM = 928`, Smoke LOS/stealth occlusion (`smoke_density >= 2`), enemy `DecoyIllusion` & v3.5 field entities, per-arena `fill_arena_global_grid` cache, `local_cell_xy`, discrete polar aim encoding/decoding (`21×5` relative + `16×5` ego), horizontal mirroring (`mirror_spatial_obs`, `mirror_action`, `mirror_discrete_polar_bin`). |
| [src/rl/obs.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/obs.rs) | `RewardSnapshot`, `compute_step_reward`, `SingleHandAction`, `PRIV_CRITIC_DIM = 26`, `compute_critic_privileged_features`, `mirror_priv_critic`. |
| [src/rl/ppo_v2.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/ppo_v2.rs) | `SpatialGRUActorCritic` (`CHECKPOINT_VERSION_V2 = 51`), `StructuredEncoder` (`FieldEnc 10×10` with `team_sign` & Portal/v4.0 exits, `+12` self-awareness scalars, `64`-dim compact `16`-slot `RuneBufSeq` with `89×8` vocab), `CriticNet` (`HL-Gauss 31` bins `[-4.2, +4.2]`), `BcActorAnchor`, `head_rune` (`128×92`), `head_aux` (`AUX_DIM = 9`), `PpoScratch`/`PolGatherScratch`, `f32x8` SIMD kernels (`AdamW`, `RMSNorm`, `SwiGLU`, `minGRU`, `m <= 16` GEMM microkernel), `Accum::Replace` `faer` SGEMM + T-BPTT (`TBPTT_HORIZON = 32`), `debug_verify_finite_diff_gradients`. |
| [src/rl/league.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/league.rs) | 4-agent non-clone league (**Vaelor, Nyxis, Kaelen, Sorin**), `PersistentTrainEnv` (v3.9.1 uniform 7-biome × 4-mode (`1v1/2v2/FFA/3v1`) rotation with `TimeOfDay`/`Weather` & `rounds_played_by_mode`/`rounds_played_by_biome`, `round_rune_counts`, `round_clear_counts`), `LiveTournament` (7-biome bag rotation), `SenseiTier` (`T1–T10`, `SENSEI_MAX_TIER = 10`, `88/88`-rune `SENSEI_SPELLBOOK`), `curriculum_max_runes` (`4..16`), Auto-Ladder (`evaluate_vs_sensei_split`), 50-match `SenseiWR_50` gauntlet (5 matches/tier across 7 biomes), hyperparameter-only PBT (`pbt_evolve_step`). |
| [src/rl/checkpoint.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/checkpoint.rs) | `RFV2` (zlib) / `RFV3` (`lz4_flex`) serializer (`CHECKPOINT_VERSION_V3 = 51`), atomic `<path>.tmp` + `sync_all()` + `rename` writes, fast header metadata scan (`CheckpointMeta`), `models/` best-checkpoint autoloading. |
| [src/rl/cli_train.rs](file:///mnt/storage/My/Projects/RuneForge/src/rl/cli_train.rs) | Headless CLI training/eval loop, `--profile-train` timing reporter, Ctrl+C / SIGTERM safe autosave (`models/autosave_latest.rfv2`). |
| [src/bench/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/bench/mod.rs) & [src/bench/golden_trace.rs](file:///mnt/storage/My/Projects/RuneForge/src/bench/golden_trace.rs) | Deterministic `--bench --runs N` harness (`Arena_Chaos_4M`, `Elemental_Stress`, `Parallel_Rollout_Bo3`, `PPO_Update_v2`), per-phase microprofiler, and differential Golden-Trace parity suite (`test_golden_sim_and_obs_parity`, `test_golden_nn_forward_backward_parity`). |
| [src/render/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/render/mod.rs), [src/render/audio.rs](file:///mnt/storage/My/Projects/RuneForge/src/render/audio.rs), [src/render/fluid_resolve.wgsl](file:///mnt/storage/My/Projects/RuneForge/src/render/fluid_resolve.wgsl), [src/render/effects.wgsl](file:///mnt/storage/My/Projects/RuneForge/src/render/effects.wgsl) & [src/ui/mod.rs](file:///mnt/storage/My/Projects/RuneForge/src/ui/mod.rs) | Dark Arcane `wgpu` renderer + GUI-only presentation: offscreen `fluid_tex_a/b` (`Rgba16Float`) metaball iso-surface (`Water`/`Acid`/`Lava`/`Oil`/`Smoke`), ornate SDF staff, 54 rune glyphs (`gid 0..53`), 6 Mythic VFX + `3v1` Boss Aura sub-shaders (`sub 14..20`), rotating faceted `ArcaneCrystal` (`kind 18u`), pure-Rust procedural `rodio` SFX (`AudioEngine`, silent headless fallback), spring-damped `Auto-Director` camera + `Cinema FX` micro-slowmo (`1x`/`2x`), `Grimoire` 84-rune tab & `Hall of Deadly Combos`, GUI loop (`ACTION_REPEAT = 4`, `cached_ai_inputs`, `act_eval`), category-tabbed `Play P1` controls. |

---

## 2. Schemas & Hard Invariants

### Observation, Action & Checkpoint Schemas
- **`SpatialObservation`** (`src/rl/spatial.rs`):
  - `local_grid`: `14 × 12 × 16` (`LOCAL_FLAT = 2688`, `48 px/cell` egocentric window `[Solid, Metal, Fire, Acid/Lava, EnemyProj/Zone/Beam, Grav/Boulder, Wind, Mage, Water]`), pooled `2×2` stride-2 to `9×6×8`.
  - `global_grid`: `6 × 8 × 16` (`GLOBAL_FLAT = 768`, `[Solid, Metal, Fire/Acid/Lava, Mages, Water, VoidLevel]`), pooled to `6×4×8` (`SPATIAL_POOL_DIM = 432 + 192 = 624`).
  - `scalar`: `SCALAR_OBS_DIM = 360` (`0..76` core self/cursor/matter/rays + 12 Mythic + 4 v3.8.0 channels `[buf_over_max_mana, pop_ready, abyss_left, abyss_right]`, `PROJ_BASE=76` `8×8`, `FIELD_ENT_BASE=140` `10×10` priority-filled with `team_sign` & Portal exits, `OPP_BASE=240` `3×40` enemy-first sorted).
  - `rune_buf_ids`: `[u8; 16]` (`RUNE_BUF_SLOTS = 16`, `RUNE_VOCAB_SIZE = 89`: `0 = Empty`, `1..=88 = (Rune as u8) + 1`), compactly encoded to `BUF_EMBED_DIM = 64` (`4×8` tail + `MaxPool(16) + MeanPool(16)` -> `FUSED_IN_DIM = 468`).
  - `priv_critic` (training only): `[f32; 26]` (`PRIV_CRITIC_DIM = 26`, adds normalized `max_mana`, `overcharge_timer`, opponent CDs, Draft status & opponent abyss sensors -> `CRITIC_FUSED_IN_DIM = 494`).
- **`SingleHandAction`** & Aim Decoding:
  - Discrete heads: `move_dir (3)`, `jump (2)`, `rune_act (92)`: `0 = Wait`, `1 = CAST`, `2 = CLEAR`, `3..=90 = Rune[0..87]`, `91 = POP` (`Unweave`).
  - Autoregressive polar aim (`aim_ctx(64) + aim_rune_emb[rune_act]`): `mode (2)`, `rel_ang (21)` (`REL_ANG_BINS_DEG`), `ego_ang (16)`, `dist (5)` (`REL_DIST_MULTS` / `EGO_DIST_FRACS`).
- **Checkpoints (`.rfv2`)**:
  - Current version: `CHECKPOINT_VERSION_V2 = 51` (v4.4.1; `v49_compat.rs` preserves cross-version `v50 vs v49` `--arena`). Always bump `CHECKPOINT_VERSION_V2` when adding/resizing weights or changing `SpatialObservation` / `PRIV_CRITIC_DIM` layouts (`models/*.rfv2` is gitignored).

### Non-Negotiable Simulation, Symmetry & Evaluation Rules
1. **Zero Anti-Goodhart / Cheating Tolerance**: NEVER weaken `SenseiTier` (`T1–T10`) AI, simplify 3-layer physics, reduce the 84 runes or `MAX_SPELL_RUNES = 16`, add aim-bot snapping inside `SimState`, or loosen unit-test assertions to pass checks. Keep `0%` GPU/visual allocation inside headless `--train` and zero `unsafe` code in `src/`.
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

# Deterministic 50-Match Gauntlet Eval Suite (5 matches per tier T1–T10 across 7 biomes)
./target/release/runeforge --eval models/best_champion.rfv2

# Seamless v46 -> v47 (POP action + 4 perception channels, AdamW preserved) bit-exact weight migration
./target/release/runeforge --migrate-v46 models/autosave_latest.rfv2 models/legend_v380_migrated.rfv2

# Legacy v45 (69 runes) -> v46 (84 runes, FieldEnc 10x10, +12 self-awareness) bit-exact weight migration
./target/release/runeforge --migrate-v45 models/autosave_latest.rfv2 models/legend_v370_migrated.rfv2

# Legacy v44 (45 runes) -> v45 (69 runes) checkpoint weight migration
./target/release/runeforge --migrate-v44 models/legend_v341_82d.rfv2 models/legend_v350_migrated.rfv2

# Launch Dark Arcane GUI (press V for AI Vision Inspector)
./target/release/runeforge
```

---

## 4. RL & Performance Pitfalls Learned (Avoid Repeating)

- **Global vs Conditional Entropy**: Raising global `entropy_coef` (`0.006 → 0.015`) destabilizes aiming/movement and causes lazy `Self+Redirect` turtling (`42.5% WR`). Isolate diversity pressure strictly inside conditional masked rune slots `[3..87)` via `add_conditional_entropy_grad`, and clamp PBT `entropy_coef` to `[0.004, 0.012]`.
- **Negative Per-Rune Penalties Penalize Multi-Rune Spells**: Subtracting reward per repeated rune harms 3–5 rune combos `N×` more than 2-rune spam (`Self+Redirect`). Use small once-per-round novelty (`+0.17` on first use) + mild `d_weaves` (`0.025`) instead.
- **Unrestricted `d_weaves` Bloats Spell Length**: High `d_weaves` (`>= 0.05`) + `novelty > 0.25` after deeper rune caps unlock pushes `AvgSpellLen` into junk weaves, starving `CAST_Off` and hurting DPS. Keep `0.85×` mana discount strictly from the 3rd+ trigger segment and anti-spam inside each segment.
- **`CLEAR` Drift Post-KL Anchor**: After `kl_anchor` drops at step `360`, random rollout mistakes can make `CLEAR (2)` look falsely attractive if only `-0.35` is charged. Keep `round_clear_counts` progressive penalty (`-0.35` extra on `3rd+` clear in a round) and low `T_clear` at eval.
- **`f32` Finite-Diff Loss Cancellation**: When extending `debug_verify_finite_diff_gradients`, accumulate total `a_loss`/`c_loss` in **`f64`** before taking `(L(θ+ε) - L(θ-ε)) / (2ε)` to avoid `~1e-2` quantization steps on `512`-sample minibatches.
- **No Per-Call Weight Packing on Small Batches**: `memcpy`ing full layer weights into packed scratch per forward/backward call (`Opt-Exp 2(pack)`) regresses `m = 4..16` rollout by `>2×`. Use contiguous zero-copy `f32x8::mul_add` microkernels for `m <= 16` (`gemm_fwd_bias`) and keep `faer` BLAS SGEMM for `m > 16`.
- **No `rg` Guaranteed**: On minimal Linux images, prefer `grep -rn` if `ripgrep` (`rg`) is absent.

---

## 5. v3.4.0 Engine Performance Profile (`Opt-Exp 0 → Opt-Exp 10`)

Observed on `i7-1165G7` (`research/v3.4-arcane-opt`, commit `3c23a04`, see [OPTIMIZATION_v34_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/OPTIMIZATION_v34_REPORT.md)):

### Real `--train --profile-train` (`60` steady-state upd / `150` e2e upd / `723` upd 5-min, `envs = 16`)
| Stage | `Opt-Exp 0` (150u) | `Opt-Exp 10` (150u) | 60-Upd Steady-State / Opts Applied |
| :--- | :---: | :---: | :--- |
| **`ppo_backward_and_optim`** | `32,734.08 ms` (`43.9%`) | **`24,783.43 ms`** (`42.6%`, **`-24.3%`**) | `PpoScratch` + `f32x8` `AdamW`/`RMSNorm`/`SwiGLU`/`minGRU` + `Accum::Replace` `gw` & sparse zeroing |
| **`sim_step`** | `21,410.52 ms` (`28.7%`) | **`17,183.21 ms`** (`29.5%`, **`-19.7%`**) | Sparse `active_fidxs` + `dense_reset`, L1-pipelined `step_fields`, headless zero-alloc visual guard |
| **`policy_forward_rollout`** | `14,873.01 ms` (`19.9%`) | **`11,527.98 ms`** (`19.8%`, **`-22.5%`**) | `PolGatherScratch` + inline `[&Obs; 64]`, `f32x8::mul_add` `m<=16` GEMM kernel, conditional aim head |
| **`obs_and_spatial_grid`** | `4,770.32 ms` (`6.4%`) | **`4,037.21 ms`** (`6.9%`, **`-15.4%`**) | Shared per-arena `fill_arena_global_grid`, floor-free `local_cell_xy`, hoisted `wind_row` |
| **Throughput** | `34,694` active `agent_st/s` | **`44,447`** active `agent_st/s` (**`+28.1%`**) | 60u steady-state: **`49,228 agent_st/s`** (peak `60,643`); 5-min (`723u`): **`45,108 agent_st/s`** |

### `--bench --runs 5` (`Opt-Exp 10`, `400` ticks, 4 mages, median)
| Phase | Latency / Tick | Share | Scenario Throughputs (`--bench --runs 5`) |
| :--- | :---: | :---: | :--- |
| `gru_and_heads_fwd` | `0.0774 ms/step` | **`34.2%`** | `Arena_Chaos_4M`: **`107.36 ms`** (`37,258 steps/s`, p95 `109.92 ms`) |
| `particles_physics` | `0.0641 ms/step` | **`28.3%`** | `Elemental_Stress`: **`169.82 ms`** (`17,666 steps/s`, p95 `171.02 ms`) |
| `spatial_grid_build` | `0.0483 ms/step` | **`21.3%`** | `Parallel_Rollout_Bo3`: **`64.94 ms`** (`30,799 steps/s`, p95 `148.27 ms`) |
| `terrain_grid` | `0.0184 ms/step` | `8.1%` | `PPO_Update_v2` (8,192 trans): **`276.51 ms`** (p95 `296.12 ms`) |
| `spatial_encoder_fwd` | `0.0099 ms/step` | `4.4%` | |
| `fluid_wind_fields` | `0.0081 ms/step` | `3.6%` | |
| `grammar_masking` | `0.0001 ms/step` | `0.1%` | |

---

## 6. v3.5.0 Continuous Fluids + 69-Rune Baseline

Measured on `research/v3.5-fluids-69runes` (`72` release unit/golden/WGSL tests passing, `0` warnings, zero `unsafe`):

- **`--bench --runs 5`**: `Arena_Chaos_4M = 118.03 ms` (`33,890 steps/s`, p95 `118.60 ms`), `Elemental_Stress = 160.73 ms` (`18,665 steps/s`, p95 `173.86 ms`), `Parallel_Rollout_Bo3 = 76.23 ms` (`26,235 steps/s`, p95 `147.99 ms`), `PPO_Update_v2 = 299.54 ms` (p95 `308.20 ms`); per-phase: `gru_and_heads_fwd = 0.0788 ms/step` (`32.2%`), `particles_physics = 0.0735 ms/step` (`30.1%`), `spatial_grid_build = 0.0588 ms/step` (`24.1%`), `terrain_grid = 0.0149 ms/step` (`6.1%`), `spatial_encoder_fwd = 0.0102 ms/step` (`4.2%`), `fluid_wind_fields = 0.0080 ms/step` (`3.3%`), `grammar_masking = 0.0002 ms/step` (`0.1%`).
- **Fresh 3-Min `--train --fresh --bc-steps 8000 --bc-epochs 10 --minutes 3 --profile-train`**: `39,776 agent_steps/s` active (`13,258 arena_steps/s`, `383` updates in `180.17s`), BC pretrain `95.2%` rune accuracy in `9.97s`, promoted `T1 -> T2 -> T3` & unlocked `MaxRunes = 16`; `--eval` 40-match gauntlet reached `37.5% SenseiWR_40` (`T1 50.0% | T2 20.0% | T3 40.0% | T4 40.0%`, `Elo 1041.9`, `27/69` active runes, `Sacrifice` in Top-10).

---

## 7. v3.7.0 84-Rune Mythic Expansion & v46 Upgraded Vision Baseline

Measured on `research/v3.7-mythic-84runes` (`83/83` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 46`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 87`, `SCALAR_OBS_DIM = 356`, `FUSED_IN_DIM = 400`, `CRITIC_FUSED_IN_DIM = 418`):

- **`--bench --runs 5`**: `Arena_Chaos_4M = 119.02 ms` (`33,609 steps/s`, p95 `119.97 ms`), `Elemental_Stress = 154.78 ms` (`19,382 steps/s`, p95 `158.30 ms`), `Parallel_Rollout_Bo3 = 77.34 ms` (`25,860 steps/s`, p95 `184.22 ms`), `PPO_Update_v2 = 289.56 ms` (p95 `299.81 ms`).
- **Real `v45 -> v46` Migration (`--migrate-v45 models/autosave_latest.rfv2 models/legend_v370_migrated.rfv2`, `0.41 s`)**: `4` agents + `24` HoF policies migrated (`313,405 -> 320,164` params/agent, `8,775,340` v45 params preserved bit-exact); immediate `--eval`: `SenseiWR_40 = 82.5%` (`T1 80% / T2 80% / T3 90% / T4 80%`, `Elo 1572.1`, `aim_err = 0.0°`).
- **2-Min Post-Migration `--train --resume` (`278` updates, `120.13 s`)**: `43,042 agent_steps/s` active (`39,872` e2e), `0` NaN, all 5 biomes balanced (`19%–21%`), post-train `--eval`: **`SenseiWR_40 = 85.0%`** (`Left 90.0% | Right 80.0%`, `T1 80% / T2 90% / T3 80% / T4 90%`, `Mean Dmg Dealt/Tk = 238.6 / 26.0`, `aim_err = 0.0°`).

---

## 8. v3.7.1 Isolated `--save`, Physical `Beam Clash` & 16-Rune Mana Audit (`100% v46` Compatible)

Measured on `main` (`86/86` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 46`, `RUNE_COUNT = 84`, `MAX_SPELL_RUNES = 16`):

- **`--save <custom_path>` Isolation**: `save_cli_periodic_checkpoint` and final save in `src/rl/cli_train.rs` write strictly to `<custom_path>` without touching `models/autosave_latest.rfv2` (`test_cli_save_custom_path_does_not_overwrite_autosave`).
- **`Beam` Telegraph & Physical `Beam Clash`**: `Rune::Beam` (`18 MP`) spawns `ActiveBeam` (`0.12s` / 7-tick telegraph visible in `LocalGrid Ch4` & `effects.wgsl` + `0.22s` / 13-tick active window, max 1 hit per mage via `hit_mages_mask`). Crossing or head-on enemy beams trigger mutual annihilation (`<=20%` diff, both cut off at `(cx, cy)` with `0.5×` payload detonation) or overpower (`>20%` diff, residual `(p_strong - p_weak) * 0.65`), plus `SfxKind::BeamClash` (`COUNT = 22`).
- **16-Rune Mana Scaling**: `segment_mana_mult` (`seg 0–1: 1.00×`, `seg 2: 0.78×`, `seg 3: 0.65×`, `seg 4+: 0.55×`) guarantees 16-rune light/Sacrifice combos fit `100 MP` (`<= 95 MP`) and heavy 16-rune Mythic + `Beam` combos fit `ManaFont` Overcharge (`160–185 MP`).
- **`--bench --runs 5`**: `Arena_Chaos_4M = 116.64 ms` (`34,294 steps/s`, p95 `118.41 ms`), `Elemental_Stress = 155.27 ms` (`19,321 steps/s`, p95 `162.53 ms`), `Parallel_Rollout_Bo3 = 72.52 ms` (`27,580 steps/s`, p95 `76.27 ms`), `PPO_Update_v2 = 282.66 ms` (p95 `292.96 ms`).

---

## 9. v3.7.4 Survivability Balance & Longer Tactical Duels (`100% v46` Compatible)

Measured on `main` (`89/89` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 46`, `RUNE_COUNT = 84`, `MAX_SPELL_RUNES = 16`):

- **1.7× Base Mage HP (`250 → 425 HP`) & Softer Burst Compression**: `MAGE_MAX_HP = 425.0`; all HP normalizations in `SpatialObservation`, `compute_critic_privileged_features`, and GUI HP bars divide strictly by `m.max_hp()` for 100% `v46` compatibility. Per-cast/0.35s burst compression in `apply_damage` tightened from `0..90` (cap `150`) to **`0..75` 1:1, `>75` at `0.35×`, hard cap `125 HP`**.
- **Proportional Reward Scaling (`src/rl/obs.rs`)**: `d_dealt * 0.076`, `d_taken * 0.025`, `d_healed * 0.016`, `d_ally_healed * 0.018` — preserving `v46` Critic return scale and the strict anti-exploit inequality (`0.016 < 0.025`).
- **Faster Buffed `Rune::Heal` (`1.5s` CD, `12 MP`, `+45%` Heal) & Tactical `Rune::Shield` (`2.5s` CD)**: `Heal` restores `49.3` Self / `40.6` AoE HP at `12 MP` (`-25%`), masked when `heal_cd > 0` or `hp >= max_hp - 10.0`; `Sensei T2–T4` heals below `68%` HP. `Shield` CD reduced `5.2s → 2.5s` while retaining `shield_hp > 10.0` anti-turtle masking, `1.35×` Duration cap, Shield-Gating, and `Dispel`/`OnShieldBreak` counters.
- **Verified `v46` Checkpoint Compatibility (`models/autosave_latest.rfv2`, SHA-256 unchanged)**: `--eval` (`0.63s`, `SenseiWR_40 = 67.5%`, `308.1 / 106.6` dmg) and 2-min `--train --resume --save /tmp/v374_verify.rfv2` (`241` updates, **`36,932 agent_steps/s`** active / `34,573` e2e, `966` rounds, avg round `~23.9 s`, `Heal` entering Sim Top-10 at `2.9%`, `AgentActiveRunes 19 → 27/84`).

---

## 10. v3.8.0 `POP / Unweave`, 16-Rune Deadlock Fixes, `+4` Perception Channels (`v47`), 7 Biomes & GUI Readability

Measured on `research/v3.8-unweave-7biomes` (`94/94` release unit/golden/WGSL tests passing in `1.02 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `CORE_SCALAR_DIM = 76`, `SCALAR_OBS_DIM = 360`, `FUSED_IN_DIM = 468`, `CRITIC_FUSED_IN_DIM = 494`):

- **`POP / Unweave` (`RUNE_ACTION_POP = 87`) & 16-Rune Deadlock Fixes**: `POP` removes the last woven rune (`0 MP`, `0.25s` CD, max `4` per cast; bypasses cap during Overcharge mana deadlock), guarded by `max_buf_len_since_cast` anti-farm watermark, `-0.06` mild penalty (`0.0` deadlock amnesty for `POP`/`CLEAR`), and conditional entropy strictly over `[3..87)`. Fixed all 3 deadlock sources: Trigger lookahead at slots 15–16, mixed `Heal` casts allowed on `heal_cd`/full HP (`is_pure_heal_spell`), and un-damped `CLEAR`/`POP` in `act_eval` under mana deadlock.
- **`+4` Perception Channels (`72..76`) & Bit-Exact `--migrate-v46`**: Added `buf_over_max_mana`, `pop_ready`, `abyss_left` (`x - 42 px`), and `abyss_right` (`x + 42 px`) with exact `74 <-> 75` mirror swap and `87 -> 87` action mirror. `--migrate-v46 <src> <dst>` preserves all 4 active agents + HoF policies and `AdamW` moments with bit-exact old logits (`0..87`) and `POP` init bias `-1.8`.
- **7 Biomes (`+2` Maps) & GUI Readability (`0%` Headless Overhead)**: Added **Frozen Glacier Citadel** (symmetric meltable `Ice` bridges over open abyss + Arctic Aurora 3-layer parallax) and **Obsidian Prism Sanctum** (vertical `Material::Metal` columns & suspended decks + Obsidian Monolith parallax). Added GUI-only `RuneWeave`/`RunePop`/`SpellClear` VFX & pentatonic procedural SFX (`SfxKind::COUNT = 25`), `◎ Focus` camera/highlight mode, `+1f` frame step (`.` hotkey), status auras + `len/16` buffer arc, and `Round Summary` card with `draw_runic_chip` tiles.
- **`--bench --runs 5`**: `Arena_Chaos_4M = 106.96 ms` (`37,399 steps/s`, p95 `108.82 ms`), `Elemental_Stress = 153.94 ms` (`19,488 steps/s`, p95 `155.51 ms`), `Parallel_Rollout_Bo3 = 72.65 ms` (`27,528 steps/s`, p95 `212.31 ms`), `PPO_Update_v2 = 280.31 ms` (p95 `281.95 ms`), `grammar_masking = 0.0003 ms/step (0.1%)`.
- **2-Min `--train --bc-steps 0 --minutes 2 --profile-train --save /tmp/v380_verify.rfv2` + `--eval`**: `281` updates (`1.62M` env steps, `7h 29m` sim time), **`43,762 agent_steps/s`** active (`40,396` e2e), `0` NaN, all 7 biomes evenly balanced (`Spire 16% | Magma 16% | Temple 14% | Sky 14% | Vault 13% | Glacier 13% | Sanctum 14%`, `1,083` rounds), `Heal Casts 322 | POP Unweaves 20,937`, GUI smoke test `GUI_EXIT = 124`.
---

## 11. v3.8.1 10-Tier Sensei (`T1–T10`), Advanced Movement, T10 Counter-Spell Matrix & Ceremonial Sensei Skin (`100% v47` Compatible)

Measured on `main` (`95/95` release unit/golden/WGSL tests passing in `1.23 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`, `SENSEI_MAX_TIER = 10`, `0%` headless overhead):

- **Advanced Sensei Movement, 7-Map Navigation & Anti-Stuck Recovery (`src/rl/league.rs`)**: Honest action-space navigation (`move_x`, `jump`, `aim`, 88 rune actions) using `abyss_left` / `abyss_right` and terrain lookahead across all 7 biomes — chasm jumping, high-ground seeking, optimal range control, tiered anti-stuck recovery (`0.6s–1.2s` via `Warp` / `SpiritWalk` / `Portal` / `Quake` / `Shatter`), and tiered reactive dodging (`T1–T2` minimal, `T3–T6` projectile/zone evasion, `T7–T10` perpendicular dodge vs projectiles & `ActiveBeam` telegraphs, `BlackHole`/`Maelstrom` vortex escape, and abyss-edge awareness vs `ForcePush`/`Wind`).
- **10-Tier Sensei Ladder (`T1 Novice` → `T10 Sovereign`) & Full T10 Real-Time Counter-Spell Matrix**: Replaced `T1..=T4` with `T1..=T10` (`MaxRunes`: `4, 6, 8, 10, 12, 14, 16, 16, 16, 16`) with smooth curriculum promotion, `T4–T10` BC pretraining across all 7 biomes, and 50-match `--eval` gauntlet (`SenseiWR_50`, 5 matches/tier across all 7 biomes). `T10 Sovereign` executes real-time counters: `Beam Clash` / `Warp` / `Shield` / `Devour` vs enemy `ActiveBeam`, `Dispel` / `OnShieldBreak` vs `Shield`/`Domain`/`Obelisk`/`Golem`, `Jinx` vs enemy `>= 6`-rune weaves, `Cleanse` / `Water` vs debuffs, `Rewind` / `Stasis` / `SpiritWalk` + `Heal` (`1.5s` CD) + `Shield` (`2.5s` CD) at `< 35%` HP, `Devour` / `Reflect` / `Warp` vs heavy projectiles, `ForcePush` / `Wind` / `Maelstrom` / `Fire` near abysses & ice bridges, and instant `POP` (action `87`) on Overcharge mana deadlock.
- **Ceremonial Sensei Skin in GUI (`src/sim/entities.rs`, `src/render/mod.rs`, `src/render/effects.wgsl`, `src/ui/mod.rs`, GUI-only)**: `MageState` carries `is_sensei: bool` and `sensei_tier: u8` (`0%` headless overhead). Senseis wear ivory/pearl-white ceremonial robes with gold trim (`effects.wgsl kind == 6u`), a tier-scaled golden runic halo/crown (`3` rays at `T1` → `12` rays + radiant white-gold aura at `T10 Sovereign`), a world-space gold `SENSEI T#` label above the HP bar, golden-bordered `Live Mages` cards (`[SENSEI T# — <Title>]` vs `[NN Gen #]`), and a 1-click `vs T#` (`T1..T10`) duel selector in the top bar.
- **Verified 1-Min `--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1 --save /tmp/v381_verify.rfv2` + `--eval`**: `130` updates (`750k` env steps, `3h 28m` sim time), **`37,234 agent_steps/s`** e2e (`12,411 arena_steps/s`), `0` NaN, all 7 biomes balanced (`Spire 13% | Magma 15% | Temple 15% | Sky 15% | Vault 17% | Glacier 13% | Sanctum 13%`, `524` rounds), `Heal Casts 1,937 | POP Unweaves 1,415`, `--eval` `0.39 s` (`SenseiWR_50 = 26.0%`, `29/84` active runes), GUI smoke test `EXIT_CODE = 124`.

---

## 12. v3.8.2 Physical Counters (`Water`/`Lava`/`Acid`/`TerrainChunk`/`Zone`), 84/84-Rune Sensei Spellbook & Aggressive 16-Rune `T10 Sovereign` (`100% v47` Compatible)

Measured on `main` (`98/98` release unit/golden/WGSL tests passing in `2.36 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **Engine Physical Counters (`src/sim/fields.rs`, `src/sim/mod.rs`, `src/sim/spells.rs`)**: Fair physics-level counters working identically for NN agents, Senseis, and human players:
  - **`Water` (`Water + Lightning` meta)**: `Ice` / `FrostSpike` freezes water particles/cells into solid `Material::Ice` (breaking conductivity); `Fire` / `Heat` / `Supernova` evaporates water to `Steam` and dries `Wet`; `Wind` / `ForcePush` / `Maelstrom` blows water away; `Cleanse` removes `Wet`, `Oiled`, `Acid`, `Burn`, `Slow`, `Jinx`.
  - **`Lava`**: `Water` / `Ice` / `FrostSpike` quenches lava into solid `Material::Stone` + `Steam`; `Wind` / `ForcePush` repels lava droplets.
  - **`Acid`**: `Water` neutralizes/dilutes acid into harmless `Steam`; `Cleanse` removes corrosion; `Shield` / `BarrierDome` absorbs contact damage.
  - **`TerrainChunk` (`Hurl` / `Earth` / `Quake` boulders)**: `ForcePush` / `Wind` / `Reflect` deflects flying enemy chunks back toward the attacker and flips `owner`; `Shatter` / `Pulverize` / `WorldSlash` / `Devour` shatters or consumes enemy chunks mid-air. Also fixed unshielded `TerrainChunk` multi-tick phase-through in `step_boulders` via physical momentum transfer & separation.
  - **Enemy Turrets (`Zone` / `RuneTrap` / `Obelisk` / `Golem`)**: `Dispel`, `Devour`, `BlackHole`, and `WorldSlash` destroy or sharply drain enemy `Zone`s, `RuneTrap`s, and `Obelisk`s and damage enemy `Golem`s.
- **Full 84/84-Rune Situational `SENSEI_SPELLBOOK` (`src/rl/league.rs`)**: Structured tactical spellbook covering **all 84/84 runes (`Rune::ALL`)** across `FastPoke`, `CounterWater`, `CounterLava`, `CounterAcid`, `CounterChunk`, `CounterTurret`, `CounterDefense`, `ArenaControl`, `EfficientUlt` (5 real 14–16 rune mana-efficient chains `<= 94 MP`), and `OverchargeUlt` (3 real 15–16 rune Overcharge chains `120–135 MP`), verified by unit test to compile and pass live step-by-step `compute_live_action_mask`.
- **Monotonic `T1–T10` Difficulty & Relentless `T6–T10` Tempo (`src/rl/league.rs`)**: Added commit-window anti-thrash (`find_committed_spell`), enemy-vs-biome fluid distinction (`owner >= 0`), emergency abyss-fall `Warp` rescue, `Phase` wall-piercing (`Bolt -> Phase -> Accelerate -> Fire/Ice`), and two-phase `ManaFont` Overcharge + `EfficientUlt` 14–16 rune casting on `T7–T10`. Strictly monotonic ladder verified (`T10 > T5 > T1`).
- **Verified `v3.8.2` Live Checks (`models/autosave_latest.rfv2` untouched, SHA-256 unchanged)**:
  - `--eval models/autosave_latest.rfv2` (`0.64 s`): `SenseiWR_50 = 72.0%` (`T1 40% T2 60% T3 80% T4 80% T5 60% | T6 100% T7 60% T8 80% T9 100% T10 60%`, `T10` dropped 66d `Zone+Water+Hurl` meta WR from `80% → 60%`).
  - 1-min `--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1 --save /tmp/v382_verify.rfv2` + `--eval`: `135` updates (`778,903` env steps, `3h 36m` sim time), **`38,644 agent_steps/s`** e2e (`12,881 arena_steps/s`), `0` NaN, all 7 biomes balanced (`13%–17%` each, `468` rounds), `Heal Casts 1,107 | POP Unweaves 17,426`, `--eval` `0.52 s` (`AgentActiveRunes 19/84`, `AvgSpellLen 5.00`), GUI smoke test `GUI_EXIT = 124`.
---

## 13. v3.8.3 `Warp` Fizzle/Loop Fix, Targeted `T6–T10` Combat Strengthening & Docs Cleanup (`100% v47` Compatible)

Measured on `main` (`99/99` release unit/golden/WGSL tests passing in `2.36 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **Physics Fix for `Rune::Warp` & `find_safe_blink_pos` (`src/sim/spells.rs`, `src/sim/entities.rs`)**: `Self -> Warp` now explicitly teleports toward the mage's 2D cursor `(m.aim_x, m.aim_y)` clamped to `CURSOR_MAX_RADIUS` (`620 px`) and arena bounds. `find_safe_blink_pos` ignores initial `16 px` wall-graze along the ray and falls back to direct target clearance + upward-biased 16-angle spiral search (`r = 18..230 px`) + upward origin escape spiral (`r = 48..270 px`) with `MAGE_RADIUS * 0.85` AABB checks, enabling reliable escape from pits/corners/thin walls. Added runtime-only `last_warp_time` / `last_warp_dist` tracking on `MageState` and `stuck_timer = 0.0` reset on real blinks (`>= 24 px`).
- **Safe Sensei `Warp` Aiming & Hard Anti-Loop (`src/rl/league.rs`)**: Added `find_safe_warp_target` (verified open-air AABB, no `Lava`/`Acid`, `!has_abyss_below`, `dist >= 110 px`, prefers outside enemy `Zone`), `step_warp_with_cursor_gate` (holds `CAST` as `WAIT` until cursor travels `>= 90 px` from mage and within `110 px` of target), and `can_sensei_warp` (`1.2s` CD after normal Warp, `2.5s` lockout + fallback to `Quake`/`Shatter`/`ForcePush`/attack if `last_warp_dist < 40 px`). Diagnostic sparring (`T6`/`T9`/`T10` vs `models/autosave_latest.rfv2`) dropped zero-displacement Warps from `1/2` (`T6`), `8/9` (`T9`, `max_consec=5`), `12/13` (`T10`, `max_consec=12`, `max_stuck=1452 ticks`) down to **`0/19` across all three tiers** (`avg 213–272 px`, `max_consec=0`, `T10 max_stuck = 78–98 ticks`).
- **Targeted `T6–T10` Combat Strengthening (`src/rl/league.rs`)**: Fixed CD-blocked buffer deadlocks, preserved ready-to-cast spells in `step_live_recipe_masked`, added high-priority anti-`Zone` (`Dispel`/`Warp`/`Shield`), hitscan/instant aim for `Zone`/`Beam`, mana-gated `T6–T10` burst combos, proactive `Shield`/`Heal`, and safe advantage gating for `14–16R` Ults.
- **Verified `v3.8.3` Live Checks (`models/autosave_latest.rfv2` untouched, SHA-256 unchanged)**:
  - `--eval models/autosave_latest.rfv2` (`0.68 s`): `SenseiWR_50 = 74.0%` (`T1 40% T2 60% T3 100% T4 80% T5 80% | T6 100% T7 60% T8 80% T9 80% T10 60%`, `Left 72.0% | Right 76.0%`), Sensei `Mean Dmg` increased **`103.3 → 127.7`** (`+23.6%`), `T9` Sensei wins `0/5 → 1/5`, `T10` & `T7` each `2/5`; GUI smoke test `GUI_EXIT = 124`.
---

## 14. v3.8.4 Full Physical/Fluid `Shield` Protection, `1×–4×` `Shield`/`Heal` Stacking with Visual Tiers & Sensei Progression (`100% v47` Compatible)

Measured on `main` (`101/101` release unit/golden/WGSL tests passing in `2.38 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **Full Physical & Fluid `Shield` Protection (`src/sim/mod.rs`, `src/sim/entities.rs`, `src/sim/spells.rs`)**: Active `Shield` (and `BarrierDome`) now absorbs `Wall Slam`, `TerrainChunk` impacts, hostile/combat `Water`/`Acid`/`Lava`/`Fire`/`Oil` contact, and `Water + Lightning` electrical conduction (with Shield-Gating). While `shield_hp > 0.0`, mages are insulated from `Wet`, `Oiled` (including Oil movement slow), and `Acid` debuffs and gain `35%–50%` knockback damping against fluid/water impacts (`shield_fluid_kb_mult()` by `shield_tier 1..=4`). `Sacrifice`, `Void KO`, and `Dispel` (+ `OnShieldBreak`) continue to bypass or strip shields cleanly.
- **`1×–4×` Stacking for `Rune::Shield` and `Rune::Heal` (`src/runes/mod.rs`, `src/sim/entities.rs`, `src/sim/spells.rs`)**: `valid_rune_mask` / `compute_live_action_mask` allow weaving up to `4` copies of `Rune::Shield` or `Rune::Heal` in one spell (blocking the 5th copy while preserving anti-spam for other runes and existing `Shield`/`Heal` CD/HP gates). Power scales via `stack_power_mult`: **`1× = 1.00×`, `2× = 1.75×`, `3× = 2.35×`, `4× = 2.85×`** (Shield also gains `+12%` duration/stack capped at `5.2s`, runtime `shield_tier: u8`, and CD `2.5 / 2.9 / 3.3 / 3.7 s`; Heal scales for `Self`, `Zone`/`AoE`, and `2v2` allies, adds a `3×–4×` cleansing pulse removing `Wet`/`Burn`/`Acid`, uses CD `1.5 / 1.85 / 2.2 / 2.55 s`, and preserves `0.016 < 0.025` anti-exploit reward inequality). `Rune::meta()` in `Grimoire` updated.
- **GUI-Only Visual & Audio Evolution (`src/render/effects.wgsl`, `src/render/mod.rs`, `src/render/audio.rs`, `0%` Headless Overhead)**: 4 distinct WGSL shield tiers (`1×` translucent azure sphere, `2×` double sapphire-teal hex ring, `3×` rotating azure-violet runic aegis, `4×` violet-gold Imperial Bastion with orbiting gold sparks), `VisualEvent::ShieldRipple` on `Wall Slam` / `Water+Lightning` / `TerrainChunk` absorption, `VisualEvent::HealBurst` (scaled emerald-gold sparks + double renewal wave at `3×–4×`), and `SfxKind::HealMajor` (`COUNT = 26`) harmonic chord.
- **Progressive `T1–T10` Sensei Shield/Heal Stacking (`src/rl/league.rs`)**: Added `2×–4×` `Shield` and `Heal` entries to `SENSEI_SPELLBOOK` (`CounterDefense`) and tier-progressive selection in `SenseiBrain` (`T1–T2`: `1×`, `T3–T5`: `2×`, `T6–T8`: `3×`, `T9–T10`: adaptive `2×–4×` Imperial Bastion under Overcharge/heavy pressure & `3×–4×` Heal at `<35%` HP), automatically covered by `--bc-steps` pretraining.
- **Verified `v3.8.4` Live Checks (`models/autosave_latest.rfv2` untouched, SHA-256 unchanged)**:
  - `--eval models/autosave_latest.rfv2` (`1.05 s`): `SenseiWR_50 = 62.0%` (`T1 60% T2 60% T3 60% T4 40% T5 60% | T6 80% T7 80% T8 60% T9 80% T10 40%`, `Left 60.0% | Right 64.0%`, `Elo 1002.0`, `Mean Dmg 329.0 / 103.8`).
  - 1-min `--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1 --save /tmp/v384_verify.rfv2`: `126` updates (`726,994` env steps), **`36,014 agent_steps/s`** e2e (`12,005 arena_steps/s`), `0` NaN, `507` rounds (`1v1 51% | 2v2 25% | FFA 23%`), `Heal Casts 478 | POP Unweaves 19,805`; GUI smoke test `GUI_EXIT = 124`.
---

## 15. v3.9.0 Full `1×–4×` Rune Resonance System (All 84 Runes), WGSL Geometric Halo Rings, Collapsed `×2/×3/×4` Chips & `T1–T10` Sensei Progression (`100% v47` Compatible)

Measured on `research/v3.9-rune-resonance` (`104/104` release unit/golden/WGSL tests passing in `2.91 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2 = 47`, `RUNE_COUNT = 84`, `RUNE_ACTION_COUNT = 88`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **Unified `1×–4×` Consecutive Resonance Core (`src/runes/mod.rs`, `src/rl/spatial.rs`)**: Generalized `Shield`/`Heal` stacking into a unified consecutive Resonance system (`MAX_RESONANCE_TIER = 4`: `1 = Base`, `2 = Empowered`, `3 = Awakened`, `4 = Ascended`) for all **84/84 runes** without altering the 88-action space or v47 checkpoint layout. `compile_spell` collapses consecutive identical runes (`collapse_consecutive_runes`) into a single boosted node with `tier: u8` (`1..=4`) and `CompiledSpell::max_resonance_tier`, scaling via `resonance_power_mult` (`1.00× / 1.75× / 2.35× / 2.85×`) and `resonance_scale_mult` (`1.00× / 1.18× / 1.36× / 1.55×`) with honest per-copy mana cost. `valid_rune_mask` / `compute_live_action_mask` allow `1..=4` consecutive repeats (blocking 5th consecutive and non-consecutive in-segment duplicates) while enforcing `Sacrifice` anti-suicide (`hp <= 30.0 + 15.0 * current_sac_count`), `Shield`/`Heal` CD/HP gates, `Cleanse` debuff gating, and `Mimic` gating.
- **Full `84/84`-Rune Mechanical Evolutions (`src/sim/entities.rs`, `src/sim/fields.rs`, `src/sim/mod.rs`, `src/sim/spells.rs`)**: Runtime `tier: u8` (`1..=4`) on all spell entities (`Projectile`, `ActiveBeam`, `Zone`, `RuneTrap`, `Obelisk`, `Portal`, `Golem`, `Domain`, `Decoy`, `Prism`, `TerrainChunk`) with genuine `T2/T3/T4` mechanical evolutions across all 84 runes (including `Fire` T3 Blue Fire / T4 Starfire, `Beam` T2–T4 clash power & width, `Golem` HP `95/135/175/220`, `Dispel` T1 vs `dispel_resist` / T3 `shield_lockout` / T4 buff-burn, `Stasis` `0.25/0.20/0.167/0.125` slow, `Portal` T4 split with `portal_split_done` recursion lock, `Obelisk` `1.0/0.85/0.72/0.60s` fire rate + T4 death blast, `Prism` 3/3/4/5-ray refraction, `Cluster` 4/5/6/8 bomblets) while preserving `MAX_PARTICLES = 16_000`, `MAX_CHUNKS = 48`, and `125 HP` burst cap.
- **GUI-Only WGSL Resonance Shapes, Collapsed `×2/×3/×4` Chips & Harmonic Audio (`src/render/effects.wgsl`, `src/render/mod.rs`, `src/ui/mod.rs`, `0%` Headless Overhead)**: Added procedural WGSL `kind == 19u` Resonance Geometric Halo Ring (`T2` sapphire twin-arc, `T3` amethyst 6-petal sigil, `T4` ascended gold 8-fold star-mandala with HDR bloom), `resonance_shift_color` / `resonance_ring_color` across active entities & weaves, collapsed orbital rune glyphs around mage staves, harmonic `rodio` overtones (perfect fifth `1.498×` on T2+, octave `1.995×` on T4), collapsed `×2/×3/×4` color-coded chips in `draw_runic_chip`/`draw_runic_chain`, and `Resonance (×2→×4)` specs + search in `Grimoire`.
- **Progressive `T1–T10` Sensei Resonance (`src/rl/league.rs`)**: Updated `SENSEI_SPELLBOOK` and `sensei_action_tier` so `T1–T2` use `1×`, `T3–T5` weave `2×`, `T6–T8` weave `3×`, and `T9–T10` unleash `4×` Ascended combos + 16-rune Resonance ults (`16R Ascended Starfire Cataclysm`, `16R Sovereign Resonance Apocalypse`), covering 84/84 runes with verified `T1 < T5 < T10` monotonicity.
- **Verified `v3.9.0` Live Checks (`models/autosave_latest.rfv2` untouched, SHA-256 unchanged)**:
  - `--bench --runs 5`: `Arena_Chaos_4M = 76.80 ms` (`52,080 steps/s`), `Elemental_Stress = 134.75 ms` (`22,263 steps/s`), `Parallel_Rollout_Bo3 = 75.99 ms` (`26,319 steps/s`), `PPO_Update_v2 = 284.65 ms`, `grammar_masking = 0.0003 ms/step (0.1%)`.
  - `--eval models/best_champion.rfv2` (`0.76 s`, v47 compatible): `SenseiWR_50 = 80.0%` (`Left 76.0% | Right 84.0%`, `Elo 1709.4`, `Mean Dmg 412.1 / 119.7`).
  - 1-min `--train --fresh --bc-steps 2000 --bc-epochs 3 --minutes 1 --save /tmp/v390_verify.rfv2`: `133` updates (`767,121` env steps), **`38,243 agent_steps/s`** e2e (`12,748 arena_steps/s`), `0` NaN, `600` rounds, `18,992` live casts; GUI smoke test `GUI_EXIT = 124`.

## v4.1.0 Architecture & Training Notes (v49)
- `CHECKPOINT_VERSION_V2 = 49`, `CHECKPOINT_VERSION_V3 = 49` (Resonance-Aware `StructuredEncoder`: `buf_res_emb` `[4×8]`, `buf_pool_res_emb` `[4×16]`).
- AlphaStar PFSP opponent sampling in `LeagueManager` (`pfsp_wr_agents`, `pfsp_wr_hof`, `p ∝ (1 - wr)^2`, 15% uniform tail).
- `--arena <model_a> <model_b>` CLI runs 42 paired-seed 1v1 matches (7 biomes × 3L/3R) with automatic `v48` compatibility for `v4.1.0` vs `v4.0.0` benchmarking.
## v4.2.0 4 League Archetypes (`88/88`), Proportional `Sacrifice`, Anti-`POP`/`CLEAR` & `T1–T3` Anti-Forgetting (`100% v49` Compatible)

Measured on `research/v4.2-archetypes-balance` (`116/116` release unit/golden/WGSL tests passing in `3.55 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2/V3 = 49`, `RUNE_COUNT = 88`, `RUNE_ACTION_COUNT = 92`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **4 League Specializations (`AgentArchetype` in `src/rl/obs.rs`, `src/rl/league.rs`, `src/ui/mod.rs`)**: Deterministic slot-bound archetypes (`0`: **Vaelor · Catalyst**, `1`: **Nyxis · Arcane**, `2`: **Kaelen · Architect**, `3`: **Sorin · Combo**) covering all `88/88` runes exhaustively (`16 + 22 + 24 + 26`, with `GravityWell` in `ArchitectPhysics`) with **zero forbidden runes**. Combat-verified mastery reward (`0.0` for empty air casts, hard round cap `<= +1.80`, exact `Left ↔ Right` mirror symmetry), thematic `--fresh` BC pretraining (`60%` universal `T1–T10` + `40%` school-focused from `SENSEI_SPELLBOOK`), expanded `--eval` telemetry (`LeagueActiveRunes (>1%): X/88` + per-archetype `Archetype Top-3`), and GUI-only colored badges in `Live Mages`, `Round Summary`, and `Tournament`.
- **Proportional `Sacrifice` Rebalance (`src/runes/mod.rs`, `src/sim/spells.rs`, `src/rl/spatial.rs`)**: Replaced flat HP costs (`-15..-45`) with `m.max_hp()` fractions (`T1: 9% / -32% MP / +28% pwr`, `T2: 14% / -42% MP / +45% pwr`, `T3: 18% / -50% MP / +62% pwr`, `T4: 22% / -58% MP / +80% pwr` + haste burst); proportional anti-suicide mask `m.hp <= next_sac_hp_cost + 0.12 * m.max_hp()`. `Zone` and `Hurl` remain strictly unrestricted.
- **Anti-`POP`/`CLEAR` Frenzy & `T1–T3` Anti-Forgetting (`src/sim/spells.rs`, `src/rl/obs.rs`, `src/rl/ppo_v2.rs`, `src/rl/league.rs`)**: Non-deadlock `POP` CD `0.25s → 0.40s` with progressive penalty (`-0.12` on 1st–2nd, `-0.22` on 3rd+); non-deadlock `CLEAR` preserves `-0.35` base (`test_exp7_kl_anchor_and_anti_clear_reward`) plus `-0.35` on 3rd–4th and `-0.50` on 5th+; full `0.0s` CD & `0.0` penalty amnesty in Overcharge mana deadlock (`buf_over_max_mana`). `act_eval` applies `-1.25` CLEAR / `-1.10` POP logit damping outside deadlock (amnesty in deadlock). `pick_sensei` reserves an `18%` (`>= 15%`) fast `T1–T3` floor at `tier >= 4`.
- **Verified `v4.2.0` Live Checks (`models/autosave_latest.rfv2` & `models/best_champion.rfv2` SHA-256 unchanged)**:
  - `--eval models/autosave_latest.rfv2` (`1.14 s`, `v49` compatible): `SenseiWR_50 = 76.0%` (`Left 72.0% | Right 80.0%`, `Elo 1778.1`), `LeagueActiveRunes (>1%): 7/88`.
  - 3-min `--train --fresh --bc-steps 6000 --bc-epochs 8 --minutes 3 --mode all --profile-train`: `364` updates (`2,108,164` env steps), **`37,757 agent_steps/s`** e2e (**`40,271`** profiled active), `0` NaN, `T1 → T2` promoted; `--eval`: `SenseiWR_50 = 34.0%` (`T1 80%`), **`LeagueActiveRunes (>1%): 27/88`**, `CLEAR = 0.00/m` on T1/T2; GUI smoke test `GUI_EXIT = 124`.

## v4.3.0 Per-Rune Cast Rotational Cooldowns, Symmetric Arena-Draft (`~45%` Train + GUI Toggle) & Pure Universal Agents (`100% v49` Compatible)

Measured on `research/v4.3-rotation-draft` (`117/117` release unit/golden/WGSL tests passing in `3.56 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2/V3 = 49`, `RUNE_COUNT = 88`, `RUNE_ACTION_COUNT = 92`, `MAX_SPELL_RUNES = 16`, `0%` headless overhead):

- **Pure Universal Agents (Clean Removal of v4.2.0 Specializations)**: Removed `AgentArchetype`, `compute_archetype_mastery_reward`, `arch_events`, `round_arch_reward`, 40% school-focused BC splitting, and GUI colored specialization badges (`Live Mages`, `Round Summary`, `Tournament`). Restored 100% universal reward and universal `T1–T10` (`88/88`) BC pretraining (40% Arena-Draft / 60% Full-88, all with rotational CDs) while retaining `LeagueActiveRunes (>1%): X/88` and `League Top-3` for `Vaelor / Nyxis / Kaelen / Sorin` in `--eval`.
- **Per-Rune Cast Rotational Cooldowns (`src/runes/mod.rs`, `src/sim/entities.rs`, `src/sim/mod.rs`, `src/sim/spells.rs`, `src/rl/spatial.rs`)**: Added runtime `MageState::rune_cooldowns: [f32; RUNE_COUNT]` ticked by `dt * haste_cd_mult` (so `ChronoHaste` accelerates rotational CDs). On successful `CAST` only (never during `1×–4×` resonance weaving, `POP`, or `CLEAR`), each unique cast rune receives `max(existing, cd)`: `SelfCast`/`Bolt = 0.0s`, other `Delivery = 3.2s`, `Elemental`/`Manipulation`/`Arcane = 3.0s`, `Trigger`/`Modifier = 2.2s`. Integrated directly into `compute_live_action_mask` and `apply_live_rune_action` with zero `v49` layout changes; `Zone` and `Hurl` remain completely unnerfed.
- **Symmetric Arena-Draft (`src/sim/mod.rs`, `src/rl/league.rs`, `src/rl/cli_train.rs`, `src/ui/mod.rs`, `src/render/mod.rs`)**: `SimState::generate_draft_pool(rng)` symmetrically opens `32–36` runes per round (`Self`/`Bolt` always open + guaranteed minimums: `4` other `Delivery`, `2` `Trigger`, `5` `Modifier`, `7` `Elemental`, `6` `Arcane` incl. `>=2` of `{Shield, Heal, Warp, Cleanse}`, `4` `Manipulation`) identically for all mages (`Left ↔ Right` exact symmetry). Active in `~45%` of `--train` rounds (`Draft Rounds: XX%` in Summary), evaluated via deterministic `DraftWR_14` (`14` matches, `7` biomes × `L/R` vs `T5`/`T8`) in `--eval`, with Draft- and CD-aware `SenseiBrain` fallback. GUI-only `Draft` top-bar toggle (default off, `DRAFT XX/88` badge when active) and `Play P1` palette dimming/countdown timers (`2.4s`) for rotational/spell CDs and Draft bans.
- **Verified `v4.3.0` Live Checks (`models/autosave_latest.rfv2` SHA-256 unchanged: `13f6723506aac0d3d0c24843ece8e3e35570add05b24fc40cb682e2cf40de9a5`)**:
  - `--eval models/autosave_latest.rfv2` (`1.44 s`, `v49` compatible): `SenseiWR_50 = 72.0%` (`Left 76.0% | Right 68.0%`, `Elo 1707.9`), `DraftWR_14 = 50.0%`, `AgentActiveRunes (>1%): 15/88`, `LeagueActiveRunes (>1%): 23/88`, `Zone = 11.9%`, `Hurl = 10.6%`, `CLEAR = 0.00/m`.
  - 4-min `--train --fresh --bc-steps 6000 --bc-epochs 8 --minutes 4 --mode all --profile-train`: `513` updates (`2,958,623` env steps), **`39,903 agent_steps/s`** e2e (**`42,788`** profiled active), `0` NaN, `T1 → T3` promoted, `Draft Rounds = 45.7% (690/1509)`, `POP/live_casts = 21,855 / 62,722 (0.35)`; `--eval`: `SenseiWR_50 = 20.0%`, `DraftWR_14 = 42.9%`, **`AgentActiveRunes (>1%): 34/88`**, **`LeagueActiveRunes (>1%): 40/88`**, `AvgSpellLen = 6.11`, `CLEAR = 0.00/m`; GUI smoke test `GUI_EXIT = 124`.

## v4.4.1 Fast `Heal`/`Shield` Sustain, 2-Stage `72 px` Abyss Sensor, Cast-Only Novelty & Polish (`100% v50` Compatible)

Measured on `fix/v4.4.1-sustain-abyss-polish` (`120/120` release unit/golden/WGSL tests passing in `3.84 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2/V3 = 50`, `RUNE_COUNT = 88`, `RUNE_ACTION_COUNT = 92`, `PRIV_CRITIC_DIM = 26`, `AUX_DIM = 9`, `0%` headless overhead):

- **Dedicated `Heal`/`Shield` Cooldowns & Sustain Balance (`src/runes/mod.rs`, `src/sim/spells.rs`, `src/rl/spatial.rs`, `src/rl/obs.rs`)**: `cast_rotation_cd()` returns `0.0` for `SelfCast`, `Bolt`, `Heal`, and `Shield` so `heal_cd` (`1.5–2.55s`) and `shield_cd` (`2.5–3.7s`) are never overwritten by the flat `3.0s` rotational CD; `RuneStateEnc` exposes `(me.heal_cd / 2.55).clamp(0.0, 1.0)` and `(me.statuses.shield_cd / 3.7).clamp(0.0, 1.0)`; `compute_step_reward` uses `d_healed * 0.022` and `d_ally_healed * 0.024` (`0.022 < 0.025` anti-exploit preserved).
- **2-Stage `72 px` Abyss Sensor, Cast-Only Novelty & PBT Clamp (`src/rl/spatial.rs`, `src/rl/obs.rs`, `src/rl/league.rs`)**: Channels `74`/`75` report `1.0` at `x ± 36 px` and `0.5` at `x ± 72 px` with exact `74 ↔ 75` mirror symmetry; `apply_cast_rune_novelty` awards `+0.17` strictly on successful `CAST` (`cur.total_casts > prev.total_casts`) with `round_rune_counts[slot][0] == 0` invariant preserved; `pbt_evolve_step` clamps `entropy_coef` to `[0.004, 0.0085]`.
- **Verified `v4.4.1` Live Checks (all `models/*.rfv2` SHA-256 unchanged)**:
  - `--eval models/v440_86d_84wr_champion.rfv2` (`1.74 s`, `v50` compatible): `SenseiWR_50 = 84.0%` (`Left 84.0% | Right 84.0%`, `T6 100% T7 80% T8 100% T9 100% T10 60%`), `DraftWR_14 = 57.1%`, `Mean Dmg = 378.3 / 109.4`.
  - 2-min `--train --resume models/v440_86d_84wr_champion.rfv2 --bc-steps 0 --minutes 2 --mode all --profile-train --save /tmp/v441_resume_check.rfv2`: `221` updates, `34,386 agent_steps/s` e2e (`36,667` active), `0 NaN`, `Heal Casts = 607,207`, `POP = 1,274 / 10,930,418 live_casts`; post-train `--eval`: `SenseiWR_50 = 84.0%` (`Left 84.0% | Right 84.0%`), **`DraftWR_14 = 92.9%`**, **`LeagueActiveRunes (>1%): 23/88`** (`AgentActiveRunes: 18/88`); GUI smoke test `GUI_EXIT = 124`.

## v4.6.0 Dark Arcane Visual & Combat Polish (`100% v51` Compatible, `0%` Headless Overhead)

Measured on `feat/v4.6-dark-arcane-visual-polish` (`124/124` release unit/golden/WGSL tests passing in `5.58 s`, `0` warnings, `0` `unsafe`, `CHECKPOINT_VERSION_V2/V3 = 51`, `src/bench/golden_trace.rs` untouched & bit-exact, `0%` headless overhead):

- **Spellcraft Choreography (`Weave` / `POP` / `CANCEL` / `CAST`) (`src/render/mod.rs`, `src/render/effects.wgsl`, `src/render/audio.rs`, `src/sim/mod.rs`, `src/sim/spells.rs`)**: Strictly GUI-only (`if self.record_visual_events` + `RenderVfxState` inside `Renderer`). Added `0.14s` orbital glyph scale-in (`0.2 → 1.15 → 1.0`), staff-crystal pull thread, tier-colored resonance pulses, detached reverse-arc `POP` glyph + sparks + echo ring, simultaneous `CLEAR` hexagonal crystal shard shatter (`sub == 21u`) + dissipation ring + upgraded `SfxKind::SpellClear`, and aim-oriented procedural WGSL `Cast Mandala` (`kind == 20u`) + staff recoil + `SfxKind::CastRelease` (`SfxKind::COUNT = 33`).
- **2D Dynamic Magical Lighting & Terrain Combat Decals (`src/render/arena.wgsl`, `src/render/effects.wgsl`, `src/render/mod.rs`, `src/ui/mod.rs`)**: Capped dynamic 2D magic light uniform at `32` lights/frame with Reinhard soft highlight compression in `arena.wgsl`, bound `@group(0) @binding(1)` `lights` into `effects.wgsl` to illuminate mage silhouettes (`kind == 6u`) and capes (`kind == 3u`), and added a top-bar `Lights` toggle (`UiState::lights_enabled`, default `true`). Added a `128`-entry GUI-only ring buffer of `is_solid_world`-masked terrain combat decals (`sub == 22u`: Scorch, Frost, Acid, ArcaneBurn, fading over `16–22s`, cleared on round restart).
- **Combat Juice, Biome Telegraphs & Living Atmospheres (`src/render/mod.rs`, `src/render/effects.wgsl`, `src/ui/mod.rs`)**: World-space floating Damage/Heal/Shield combat numbers (`max 48`, anti-overlap + `0.20s` DoT aggregation for `< 4 HP`), `0.40s` `Warp` afterimage + blink ribbon + arrival ring (`dist >= 24 px`), hexagonal `ShieldBreak` shards, pulsing `SoulLink`/`Tether` chains + `SoulLinkPulse` orbs, biome hazard telegraphs (`Meteor`, `Stalactite`, `Magma Geyser`, `Tesla Coil`, `Updraft`), and `96` ambient biome particles.
- **Verified `v4.6.0` Live Checks (all `models/*.rfv2` SHA-256 unchanged, `src/bench/golden_trace.rs` 0 bytes changed)**:
  - `RUSTFLAGS="-C target-cpu=native" cargo test --release`: `124/124` passing in `5.58 s` (incl. `test_v460_headless_zero_visual_events_and_spellcraft_vfx`, `wgsl_shaders_and_bind_group_layouts_validate_on_gpu`, and both `golden_trace` parity tests), `0` warnings, `0` `unsafe`.
  - `--bench --runs 5`: `Arena_Chaos_4M = 126.81 ms` (`31,544 steps/s`), `Elemental_Stress = 142.33 ms` (`21,077 steps/s`), `Parallel_Rollout_Bo3 = 187.66 ms` (`10,658 steps/s`), `PPO_Update_v2 = 367.27 ms`.
  - 1-min `--train --fresh --bc-steps 0 --minutes 1 --mode all --profile-train --save /tmp/v460_verify.rfv2`: `101` updates (`581,254` env steps), **`10,267 arena_steps/s | 32,084 agent_steps/s`** active (`9,663 / 30,197` e2e), `0 NaN`; GUI smoke test `GUI_EXIT = 124`.

## v4.7.0 `v51` Engine & Observation R&D Optimization Sprint (`Opt-Exp 0..12`, `100% v51` Compatible)

Measured on `opt/v4.7-v51-engine-opt` (`124/124` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `src/bench/golden_trace.rs` 0 bytes changed, all `models/*.rfv2` SHA-256 unchanged; full sprint table in [OPTIMIZATION_V47_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/OPTIMIZATION_V47_REPORT.md)):

- **`Opt-Exp 1` (`src/rl/league.rs`)**: Reusable `RolloutScratch` + zero-clone policy indexing + in-place `compute_gae_segment` directly on `slot_trajs` (`-7.9%` `60u` E2E elapsed: `31.12 → 28.65 s`, `+8.63%` E2E `agent_st/s`).
- **`Opt-Exp 4` (`src/sim/fields.rs`, `src/rl/spatial.rs`)**: `ElementalFields::has_dense_smoke` fast-gate in `is_smoke_occluded` + cached per-mage occlusion + 12B `FieldCand` partial Top-17 `select_nth_unstable_by` (tie-break sort `<=17` & deferred `[f32; 10]`) + Top-12 `PROJ`.
- **`Opt-Exp 5` (`src/sim/terrain.rs`)**: `O(1)` self-verifying `col_max_solid_gy: [i16; GRID_W]` cache for `has_abyss_below` (checking `cells[mgy * GRID_W + gx] != Empty` against direct test mutations).
- **`Opt-Exp 9` (`src/rl/spatial.rs`)**: Branchless `wide::f32x8` (`CmpGt::blend`) `pool_2x2_plane_avg`/`pool_2x2_plane_signed_max` (`w = 16`, **`4.4×` faster `spatial_encoder_fwd`**: `0.0150 → 0.0034 ms/step`, `-11.4%` `gru_and_heads_fwd`) + `u128` `buf_mask` replacing `88× .contains()` in `compute_live_action_mask`.
- **`Opt-Exp 12` (`src/sim/terrain.rs`)**: Axis-aligned fast paths in `raycast_dda` (contiguous slice `.position`/`.rposition` for `dy == 0.0`, integer column scan for `dx == 0.0`, unsigned bounds checks; `-18.3%` `spatial_grid_build` vs baseline).
- **Apples-to-Apples (`Opt-Exp Final` vs `Opt-Exp 0`)**:
  - `--bench --runs 5`: `Arena_Chaos_4M = 146.11 → 121.75 ms` (`32,854 steps/s`, **`+20.0%`**), `Parallel_Rollout_Bo3 = 100.36 → 84.51 ms` (`23,666 steps/s`, **`+18.8%`**), `Elemental_Stress = 138.90 ms`, 7-phase sum `0.2653 → 0.2295 ms/step` (`-13.5%`).
  - `60u` (`bc-steps 0`): `31.12 → 27.96 s` (`38,600` E2E / `39,146` active `agent_st/s`, **`+11.3%` E2E**, `obs -16.4%`, `fwd -10.4%`, `sim -9.5%`).
  - `150u` (`bc-steps 6000`): `83.49 → 74.17 s` (`36,373` E2E / `36,810` active `agent_st/s`, **`+12.6%` E2E**, `obs -12.7%`, `--eval 1.40 s`, `--arena v51 vs v50 0.67 s`, `GUI_EXIT = 124`).

---

## v4.7.2 Tactical Mastery R&D Sprint (`Exp 0..9`, `100% v51` Compatible)

Measured on `research/v4.7.2-tactical-mastery` (`128/128` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `src/bench/golden_trace.rs` `0` bytes changed, all `models/*.rfv2` SHA-256 unchanged; full sprint report in [RL_V472_TACTICAL_MASTERY_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/RL_V472_TACTICAL_MASTERY_REPORT.md)):
- **Drill-Only Combo-Aware Guided Rollouts (`src/rl/ppo_v2.rs`, `src/rl/league.rs`)**: Exploration-only hints (`Self → Heal/Shield/Cleanse/Warp → CAST` and BFS navigation) active strictly on `3/16` drill arenas (`slot == 0 && matches!(env.opp, OppPool::Drill(..))`), recomputing exact current-policy `old_log_prob` so PPO remains 100% on-policy (`ratio = 1.0`, zero supervised loss). All `13/16` live combat arenas and all `--eval`/`--arena` paths are 100% unguided.
- **Geodesic BFS Potential Shaping (`src/sim/drills.rs`)**: Strictly telescopic 32px BFS distance field (+15% sub-cell smooth tie-breaker) initialized at tick 0 in `setup_drill_sim` for `Movement` drills.
- **Anti-Exploit Live-Combat Tactical Credit (`src/rl/obs.rs`)**: `shield_absorbed_enemy` (`0.035/hp`, cap `0.45`, `0.0` on `self_dmg`), `Cleanse` (`+0.24` gated by `recent_enemy_hit_6s || in_sustain_drill`), `Warp` abyss rescue (`+0.25` gated by `recent_enemy_hit_3s || in_abyss_drill`).
- **Verified Dual `10m vs 10m` Duels (`v4.7.2` vs `v4.7.1` `07c82c1`)**:
  - `--fresh`: `SenseiWR_50 = 54.0% vs 36.0%` (`+18.0 pp`), `DraftWR_14 = 57.1% vs 35.7%`, `Combat Tactical = 50 vs 22` (`H:15 S:3 W:16 C:16`), `42-match --arena = 61.9% (26/42)`, `Elo = 1004.2 vs 934.7`.
  - `--resume`: `SenseiWR_50 = 74.0% vs 72.0%` (`T10 60% vs 0%`), `DrillBench_18 = 55.6% vs 44.4%` (`Move 33.3% vs 0.0%`), `CLEAR = 0.00/m vs 2.80–4.20/m`, `42-match --arena = 47.6%` (`Mean Dmg 198.9 vs 191.6`), `34,142 vs 34,071 agent_st/s`.

## v4.7.1 Combat Drills R&D Sprint (`Drill-Exp 0..14`, `100% v51` Compatible)

Measured on `research/v4.7.1-drills-rd` (`127/127` release unit/golden/WGSL tests passing, `0` warnings, `0` `unsafe`, `src/bench/golden_trace.rs` `0` bytes changed, all `models/*.rfv2` SHA-256 unchanged; full sprint report in [RL_V471_DRILLS_RESEARCH_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/RL_V471_DRILLS_RESEARCH_REPORT.md)):

- **Accepted Drill Upgrades (`Exp 1, 3, 5, 11, 12`, `0%` obs/network leakage)**:
  - **Independent 3-Family Auto-Ladders & Zero Draft Bans (`Exp 1`, `src/sim/drills.rs`, `src/rl/league.rs`)**: Runtime-only `drill_tiers: [u8; 3]` & `drill_family_emas: [f32; 3]` promote independently (`>= 10` rounds & `>= 75%` EMA) with `20%` anti-forgetting lower-tier replay while keeping `v51` checkpoints intact; drills force `draft_mode = false` (all `88` runes unbanned).
  - **Honest Visible `BarrierDome` Geometry (`Exp 3`, `src/sim/drills.rs`)**: `Movement T1/T2` spawn a visible physical `110 px` `BarrierDome` synced onto the mannequin (`LocalGrid Ch10` + `FieldEnc 0.42`) without changing global PvP `BarrierDome` balance, plus a fast-capture speed bonus.
  - **Adaptive Drill Ratio (`1..3/16`) & PFSP (`Exp 5, 12`, `src/rl/league.rs`)**: `adaptive_drill_arenas_for` scales drill share between `3/16` (`mean EMA < 70%`), `2/16` (partial), and `1/16` (`all T3 >= 75%`) strictly from `1v1` slots, paired with `0.20`-floored PFSP (`p ∝ (1 - wr)^2`).
  - **Tier 3 Hybrid Gauntlet (`Exp 11`, `src/sim/drills.rs`)**: Unifies `T3` onto hazard arenas (`Sky`/`Glacier`/`Magma`) with periodic `4.6s` telegraphed `ActiveBeam`/`Boulder` pressure and replaces `Sustain T3`'s `5s` invisible immunity with a physical `4× Shield` (`220 HP`, `shield_tier = 4`).
  - **Objective Drill Timeout Truthfulness (`Exp 12`, `src/rl/league.rs`)**: `OppPool::Drill` timeouts (`winner_team == None`) evaluate as `false` rather than `(hp0 - hp1)` (`425 vs 1 HP` dummy), eliminating false `Movement` promotions.
- **Verified `10m vs 10m` Duel (`v4.7.1` vs `v4.7.0` `bbbc880`, `--bc-steps 8000 --bc-epochs 10 --mode all`)**:
  - **`v4.7.1` vs `v4.7.0` (`--eval` under identical `v4.7.1` binary)**: `1,283 vs 1,015` updates (`38,440 vs 30,415 agent_st/s` e2e), **`SenseiWR_50 = 46.0% vs 26.0%`** (`+20.0 pp`, `T9 80% / T10 60%`), **`DraftWR_14 = 42.9% vs 14.3%`** (`+28.6 pp`), **`DrillBench_18 = 33.3% vs 27.8%`** (`Move 33.3% vs 16.7%`, `Void 1 vs 2`), **`Mean Dmg = 218.3 vs 143.9`** (`+51.7%`), **`aim_err = 1.0° vs 4.5°/7.3°`**, **`Warp_Casts = 11 vs 0`**, `42-match --arena = 50.0% (21/42)` with `Mean Dmg = 164.7 vs 121.2` (`+35.9%`).
  - **Compatibility**: `--eval models/autosave_latest.rfv2` (`SenseiWR_50 = 62.0%`), cross-version `v51 vs v50` `--arena` (`1.12 s`), `--bench --runs 5` (`Arena_Chaos_4M = 123.70 ms`), `GUI_EXIT = 124`.

## v4.7.3 Long-Horizon Fix R&D Sprint (`Exp 1..20`, Champion `Exp 18`, `100% v51` Compatible)

Measured on `research/v4.7.3-long-horizon-fix` (`132/132` release tests passing, `0` warnings, `0` `unsafe`, `src/bench/golden_trace.rs` `0` bytes changed, all `models/*.rfv2` SHA-256 unchanged; full sprint report in [RL_V473_LONG_HORIZON_FIX_REPORT.md](file:///mnt/storage/My/Projects/Researches/runeforge/RL_V473_LONG_HORIZON_FIX_REPORT.md)):
- **Convex Sunk-Weave Wall (`src/rl/obs.rs`)**: `0.0` penalty for `1..5` runes (preserving `4x Resonance` and crisp 3–5 rune combos), convex marginal penalty `-(0.050 + 0.090*(prev.buf_len - 5)).min(0.35)` on `6+` runes + holding cap `0.020` (with `buf_over_max_mana` deadlock amnesty) + `d_manip = 0.020` + cast novelty cap `0.68`.
- **Full-Episode `h=0` `minGRU` Mirror Augmentation & Balanced Batch (`src/rl/ppo_v2.rs`, `src/rl/league.rs`)**: `recompute_mirrored_segments` strictly from `h = 0` on combat + `Movement` drills (never off-policy guided drills), `minibatch_size = 512`, `1v1 Sensei 0.50`, `PFSP floor = 0.20`, anti-lock `adaptive_drill_arenas_for_gen` (`gen >= 2200 => 2`, `gen >= 4500 => 1`), widened `Shield` threat window (`440px`/`340px`, `init_p 0.36`), and non-turtling anti-exploit live-combat retention top-up.
- **Gravity-Safe Geodesic BFS & Symmetric Spawn (`src/sim/drills.rs`, `src/rl/league.rs`)**: blocks routing through deep open abyss, ensures `AlchemicalVault` passability, and preserves `Left ↔ Right` symmetry.
- **30m Champion `Exp 18` Benchmark (`34.5k agent_st/s`)**: `SenseiWR_50 = 76.0%` (`T10 100%`, `L 68% / R 84% = 16 pp`), `DraftWR_14 = 50.0%`, `AvgSpellLen = 3.82`, `CLEAR = 0.00/m`, `hit_rate = 38.5%/19.4%`, `CAST_Off = 10.4/12.4/m`, `Void = 3`, `Shield = 12`, `--arena` vs 20d `v4.7.2` **`78.6%` (`33/42`, `Sky 6/6`, `Magma 6/6`)**, vs 6.8d `v4.7.0` **`52.4%` (`22/42`)**, vs 129d `v4.4.1` **`28.6%` (`12/42`)**.
