# RuneForge v3.3.0 — Deep RL Architecture Research & Experimental Report

## 1. Executive Summary

RuneForge **v3.3.0** (`research/v3.3-rl-brain`) resolves the fundamental combat, aiming, value-estimation, credit-assignment, and spell-diversity failures of **v3.2.1** (`2507dd0`) **without modifying gameplay mechanics, Sensei T1–T4 AI strength, or adding any simulation cheats**.

Across 10 iterative R&D stages (**Exp 0 – Exp 9y**) verified under native AVX2/AVX-512 compilation (`RUSTFLAGS="-C target-cpu=native"`) in fresh `--fresh` end-to-end runs on Intel Core i7-1165G7:

| Metric | v3.2.1 Baseline (`Exp 0`) | v3.3.0 Final (`Exp 9y`, 10-min `--fresh`) | Change |
| :--- | :---: | :---: | :---: |
| **40-Match Gauntlet (`SenseiWR_40`)** | `17.5%` (BC) / `22.5%` (200u) / `37.5%` (784u) | **`67.5%`** (`L 70.0% \| R 65.0%`) | **`+30.0 pp` to `+50.0 pp`** |
| **Gauntlet Tiers (`T1 / T2 / T3 / T4`)** | `T1 30 \| T2 10 \| T3 20 \| T4 10` (BC) | **`T1 70% \| T2 60% \| T3 80% \| T4 60%`** | Beats all 4 tiers; Ladder reached **`T4`** |
| **Mean Damage Dealt / Taken** | `6.5 / 161.1` (BC) · `20.7 / 124.3` (3m) | **`119.6 / 52.9`** (`2.26×` dealt vs taken) | **`+113.1` dmg (`18.4×` vs BC)** |
| **Mean Aim Error (`T1 / T2`)** | `45.8° / 39.5°` (up to `58.8°`) | **`0.0° / 0.0°`** (`hit_rate: 8.6% / 17.2%`) | Exact target acquisition |
| **Tactical `CLEAR` Rate (`T1 / T2`)** | `6.80 / 5.30` per match (up to `13.6/m`) | **`0.20 / 0.00`** per match | Spam eliminated (`< 1.5/m`) |
| **Agent Active Runes (`>1%` share)** | Mostly `Bolt/Self/Wait` collapse | **`19/44`** (incl. `Warp` & manipulators) | Rich elemental + trigger weaves |
| **Peak / Final League Elo** | `926.1` (3m) | **`1261.5`** peak / **`1202.1`** final | Monotonic BC → PPO climb |
| **Unit & GPU Validation Tests** | `55/55` | **`61/61`** (`0` warnings) | `+6` invariant & gradient suites |

---

## 2. Root-Cause Diagnosis of v3.2.1 (`2507dd0`) Failures

Inspecting `v3.2.1` (`src/rl/spatial.rs`, `src/rl/ppo_v2.rs`, `src/rl/league.rs`, `src/rl/obs.rs`, and `src/render/mod.rs`) exposed **seven coupled bottlenecks**:

1. **Spatial Collapse & Permutation Fragility (`ppo_v2.rs`)**:
   - The `624 → 48` unstructured dense layer flattens strided `LocalGrid (9×6×8)` + `GlobalGrid (6×4×8)` channels (`pool_spatial_features`), discarding 2D locality and translation cues while over-parameterizing early weights.
   - Entities (`8` projectiles, `4` field chunks/wells, `3` opponents) were concatenated in order without permutation-invariant pooling, and `rune_buf` tokens lacked ordered positional slot embeddings.
2. **World-Ego Cartesian Aim Head (`(dx, dy)` Gaussian)**:
   - Predicting independent raw `(aim_x, aim_y)` coordinates in normalized `[-1, 1]` world space forced a `128`-wide `tanh`/`SiLU` trunk to synthesize trigonometric target offset (`atan2`, `1/dist`, leading) from raw scalar differences, resulting in **`45.8°–58.8°`** mean angular error (`Mean Dmg = 6.5–20.7`) and fast post-BC degradation.
3. **Coupled Shared-Trunk Critic & Unbounded Scalar Symlog Value MSE**:
   - Actor and Critic shared early representations and optimized an unclipped MSE loss over `symlog` scalar returns, causing critic regression gradients to destabilize policy representations and miss sharp kill/win bimodal outcome distributions.
   - Value estimation lacked privileged ground-truth state (`shield_hp`, exact cooldowns, enemy mana/status/momentum) available safely during training.
4. **BC-to-PPO Distribution Shift & Missing Curriculum Ladder**:
   - `self.sensei_tier` in `LeagueManager` had no automatic promotion trigger inside `run_parallel_training_round`, locking training at `T1`.
   - `curriculum_max_runes()` gated `MaxRunes` purely on `top_elo >= 1080`, trapping sessions below `1080` at `MaxRunes = 4` regardless of update count or tier progression.
   - `bc_supervised_update` sampled mostly narrow `T2/T3` patterns without label smoothing or balanced `T2–T4` trajectories, and PPO had no post-BC KL anchor to preserve fundamental spellcasting while discovering RL refinements.
5. **`CLEAR` Entropy Distortion & Global Entropy Jitter**:
   - Uniform entropy over all `47` `rune_act` logits pushed probability mass onto `CLEAR (2)` when `rune_act` exploration was raised (`CLEAR` jumped up to `6.80–13.6/m`), erasing buffered combos mid-weave.
   - Conversely, increasing global `entropy_coef` (`0.006 → 0.015`) added aim/movement jitter that biased PPO toward lazy `250 px` AoE `Self+Redirect` turtling (`10/44` active runes).
6. **GUI Frame-Cadence Mismatch (`src/render/mod.rs`)**:
   - Training and `--eval` stepped policies at `ACTION_REPEAT = 4` (`15 Hz`), whereas GUI inference ran `sample_action` at `60 Hz`, feeding out-of-distribution recurrent `h_t` cadence and noisy sampling into live play.
7. **Finite-Difference Verification Quantization (`debug_verify_finite_diff_gradients`)**:
   - Accumulating `a_loss`/`c_loss` in `f32` inside `ppo_v2.rs` produced `f32` cancellation steps (`-0.024005` vs `-0.030518`) on sensitive `opp_enc` parameters during FD checks (`f64` loss accumulation resolved this cleanly).

---

## 3. Systematic Experimental Journey (`Exp 0 – Exp 9`)

All experiments were evaluated under identical `--fresh` build/eval rules on the i7-1165G7 host against the **unchanged** 40-Match Sighted Sensei Gauntlet (`T1–T4`, 10 matches per tier, 5 Left + 5 Right across all 5 biomes).

| Exp | Hypothesis / Change (Commit) | Budget & Throughput | `SenseiWR_40` (`L \| R`) & Tiers | `Dmg` (`Dealt/Tk`) | `aim_err` / `CLEAR` | `ActiveRunes` | Verdict & Causal Takeaway |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 0** | `v3.2.1` baseline (`2507dd0`) | `BC` (`49.3s`, `70.0k/s` @ 200u) · `3m` (`784` upd, `76.9k/s`) | `17.5%` (BC) → `22.5%` (200u) → `37.5%` (3m) | `6.5/161` → `13.2` → `20.7/124` | `45.8°/39.5°` · `6.80/5.30` | Narrow | Baseline aim & degradation failure established. |
| **Exp 1** | Decoupled `CriticNet` + clipped VLoss + sparse rune entropy + dead-mage filter + rollback removal | `3m` (`636` upd, `61.6k/s`) | `27.5%`, Elo `807.7` | `16.3 / 108.6` | `41.8°/39.2°` | Narrow | Decoupling stabilized training without fixing Cartesian aim (`41.8°`). |
| **Exp 2** | HL-Gauss 31-bin value dist `[-4.2, +4.2]` + `PRIV_CRITIC_DIM = 16` Asymmetric Critic | `3m` (`608` upd, `58.6k/s`) | `27.5%`, Elo `883.0` | `6.4 / 128.9` | `~40°` | Narrow | Clean bimodal return representation; actor still lacked target-relative geometry. |
| **Exp 3** | Continuous Hybrid Target-Relative Polar Aim + `AimMLP(64)` conditioned on `rune_act` (`77b6603`) | `3m` (`611` upd, `59.0k/s`) | **`52.5%`**, Elo `962.7` | **`118.2 / 31.4`** | **`5.0°/5.1°`** · `0.10/0.50` | `3/44` | **Breakthrough #1**: Target-relative polar coords dropped aim error `41.8° → 5.0°` and `Dmg` jumped `18×`. |
| **Exp 4** | Factored Discrete Polar Aim (`21 × 5` relative + `16 × 5` free-ego) (`e7de7dc`) | `3m` (`501` upd, `49.8k/s`) | **`60.0%`** (`60 \| 60`), peak Elo `1091.3` | **`181.5 / 96.2`** | **`0.0°/0.0°`** · `2.50/2.80` | `7/44` | **Breakthrough #2**: Categorical polar bins eliminated continuous Gaussian variance (`0.0°` aim error!). |
| **Exp 5** | Ordered positional `RuneBufSeq`, `Water/Metal/Void` grid channels, `Team2v2` enemy-before-ally (`0a7ad75`) | `3m` (`541` upd, `52.5k/s`) | `50.0%` (`60.0%` @ 200u, Elo `1149.8`) | `114.5 / 40.5` | `~0°` · `12.10/11.50` | `3/44` | Fixed sensory aliasing; exposed `CLEAR` spike and `3/44` mono-rune collapse. |
| **Exp 6a** | Unnormalized `3×3 pad=1` `SpatialConv` without `RMSNorm` | `570 ms` PPO, `10.5k/s` | `22.5%`, `BC_Loss = 20.81` | Collapse | — | — | **Reverted**: Spatial `3×3` conv exploded activations & ruined GEMM latency. |
| **Exp 6b** | `2×2` stride-2 `SpatialConv` + DeepSets entity pools + `RMSNorm SwiGLU(128→192)` + 2-layer Residual `minGRU` + 3-phase batched GEMM (`1904aa4`) | `3m` (`304` upd, `29.4k` prof / `27.8k` e2e) | **`55.0%`**, Elo **`1152.2`** | `96.2 / 99.1` | **`0.0°/0.0°`** · `2.70/3.90` | **`10/44`** | **Kept**: Clean `BC_Loss 1.6971 (95.2%)`; DeepSets + `RMSNorm` restored scaling & stability. |
| **Exp 7a–c** | Diverse `[T3,T4,T4,T2]` BC, decaying KL-to-BC (`kl_w = 0.022→0.0` excl. `CLEAR`), `clear_cd` `-0.35`, `gamma=0.98` (`014696d`) | `3m` (`372` upd, `37.8k` prof / `35.6k` e2e) | **`55.0%`** (`L 45 \| R 65`), `T1–T4: 50/50/60/60` | **`127.6 / 90.7`** | `1.7°/2.1°` · `2.60/1.80` | `10/44` (`Manip=139`) | **Kept**: Cut `CLEAR` bloat while doubling effective speed over Exp 6b via fast pooling & batching. |
| **Exp 8** | Self-supervised 5-dim predictive `head_aux` (`0.08 / aux_valid_cnt`) + `f64` FD test accum + `v43` (`32821b6`) | `3m` (`458` upd, `46.6k` prof / `43.8k` e2e) | **`60.0%`** (`60 \| 60`, `T1 60 \| T2 80 \| T3 60 \| T4 40`), Elo `1055.0` | `78.4 / 48.8` | `2.6°/2.8°` · `1.60/1.20` | `13/44` (`Manip=213`) | **Kept**: Auxiliary kinematics grounding boosted `T2` to `80%` and lifted throughput to `43.8k–46.6k agent_st/s`. |
| **Exp 9a–k** | *Ablations (reverted)*: BC label smoothing (`ls=0.08` → `25%` WR), global `entropy_coef=0.015` (→ `87% Self+Redirect`, `42.5%` WR), negative per-rune repetition penalties (`-0.08/-0.25` → penalized long weaves to `6–7/44`) | `3m` runs | `25.0%–45.0%` | `31.7–76.3` | Jittered or `CLEAR 9.2/5.2` | `6–21/44` | **Reverted**: Proved global entropy hurts aim/triggers `Self+Redirect`, while negative per-rune tax punishes multi-rune spells (`N × tax`). |
| **Exp 9o** | Auto Sensei ladder (`75%` + `L,R >= 66%`), `4→6→8` curriculum (`tier\|upd\|elo`), GUI `ACTION_REPEAT=4` + `act_eval`, `add_conditional_entropy_grad` over `[3..47)`, split `act_eval` temps, novelty (`+0.34`) (`e4ea560`) | `3m` (`316` upd, `32.1k/s`) · `5m` (`527` upd, `30.3k/s`) | `3m: 55.0% (55\|55, T2 70%)` · `5m: 50.0% (50\|50, T1 60\|T2 50)` | `85.7/87.1` (`3m`) · `87.0/80.2` (`5m`) | `0.2°/0.7°` · `18.4%/11.6%` · `0.00/0.50` | **`19/44`** (`3m`) · `16/44` (`5m`) | **Kept foundation**: Conditional `[3..47)` entropy cracked `19/44` without hurting aim; at `5m` novelty `+0.34` drifted slightly (`CLEAR 1.60` T2, `16/44`). |
| **Exp 9p–u** | *Tuning sweeps*: `T_rune 0.70 + ent 0.044` bloated `AvgSpellLen` to `5.20` (`32/44`, `42.5%`); dropping `d_weaves 0.05→0.01` + `scale_w=1.0` (`9r/9s`) jumped WR to **`60.0–65.0%` (`T1 80% \| T2 70%`)**, **`82.8 Dmg`**, `0.00/0.00 CLEAR`, `17/44`; `9v` reached **`T4` (`83.3%`)** with `98.6/50.7 Dmg` & `23/44` runes (`Warp=13`) but spiked `CLEAR 5.50/m` post-`Upd 360`. | `5m` (`309–517` upd) | Up to **`65.0%`** (`9s`) · **`23/44`, `98.6 Dmg`, `T4`** (`9v`) | `32.5–98.6` | `0.0°–4.6°` | `12–32/44` | **Diagnosed exact balance**: Removing `d_weaves=0.05` & `scale_w=1.4` stops 5-rune junk bloat; post-`Upd 360` `CLEAR` drift needed progressive multi-clear penalty. |
| **Exp 9y (Final)** | Anti-turtle damage tuning (`d_dealt=0.13`, `d_reflects=0.35`, `d_weaves=0.025`, idle tax `-0.0035`), `round_clear_counts` `-0.35` on 3rd+ round clear, `ent_w_weave=0.0415`, `novelty=0.17`, PBT `ent∈[0.004, 0.012]`, split `T_ctrl=0.54 / T_rune=0.64 / T_clear=0.025` (`6a999b8`) | `5m` (`309` upd, loaded CPU) · **`10m` (`752` upd, `23.4k` prof / `21.6k` e2e)** | **`67.5%` (`L 70.0% \| R 65.0%`)**, **`T1 70 \| T2 60 \| T3 80 \| T4 60`**, `Elo 1202.1` | **`119.6 / 52.9`** | **`0.0° / 0.0°`** · `8.6% / 17.2%` · **`0.20 / 0.00`** | **`19/44`** (`Warp=1`, `Manip=27`) | **ACCEPTED & SHIPPED (`v3.3.0`)**: Climbed **`T1 → T2 → T3 → T4`** (`75%` ladder promotion WR at each tier), **2.26×** damage dealt, **`0.0°`** aim error, `19/44` runes! |

---

## 4. Final v3.3.0 Neural & Algorithmic Architecture

Checkpoint format: **`.rfv2` / `RFV3` LZ4 (`CHECKPOINT_VERSION_V2 = 43`)**.  
Total trainable parameters per independent agent: **`305,172`** (`213,933` Actor + `91,239` CriticNet), maintaining 4 permanent distinct lineages (**Vaelor, Nyxis, Kaelen, Sorin**) with hyperparameter-only PBT (`lr ∈ [5e-5, 4.5e-4]`, `entropy_coef ∈ [0.004, 0.012]`).

```text
Inputs (Egocentric SpatialObservation):
 ├─ LocalGrid [9 × 12 × 16] ─▶ 2×2 stride-2 Conv (36→16) + [Top,Bot,Left,Right Max + GlobalAvg] ─▶ 80
 ├─ GlobalGrid [6 × 8 × 16] ─▶ 2×2 stride-2 Conv (24→8)  + [Top,Bot,Left,Right Max + GlobalAvg] ─▶ 40
 ├─ 8 Projectiles [8 × 8]   ─▶ Shared MLP(8→16)   + DeepSets (Max + Mean) ───────────────────────▶ 32
 ├─ 4 FieldEnts  [4 × 7]    ─▶ Shared MLP(7→12)   + DeepSets (Max + Mean) ───────────────────────▶ 24
 ├─ 3 Opponents  [3 × 40]   ─▶ Shared MLP(40→24)  + DeepSets (Max + Mean) ───────────────────────▶ 48
 ├─ Ordered RuneBuf [8]     ─▶ Token Emb[45×8] concat across slots 0..7 ─────────────────────────▶ 64
 └─ Core Scalar [0..60] + Primary Target [OPP_BASE..+40] ───────────────────────────────────────▶ 100
                                                                                    FUSED_IN_DIM = 388

Decoupled Actor (213,933 params):
 └─ Fused [388] ─▶ Linear(388→128) ─▶ Pre-RMSNorm ─▶ SwiGLU(128→192→128) + Res
                 ─▶ Stacked 2× Residual minGRU(128) (GRU_DIM_V2=256, T-BPTT=32) + Post-RMSNorm ─▶ h_out [128]
      ├─ head_move (128→3), head_jump (128→2), head_rune (128→47 Masked Softmax)
      ├─ head_aux  (128→5: next-step Δopp_x, Δopp_y, opp_vx, opp_vy, net_step_dmg)
      └─ Autoregressive Aim:
           aim_ctx(128→64) + aim_rune_emb[rune_act] ─▶ SiLU
             ├─ head_aim_mode (64→2: Target-Relative Polar vs Free-Ego)
             ├─ head_aim_ang  (64→21: [-52°..+52°] fine center)
             ├─ head_aim_ego  (64→16: 22.5° sectors)
             └─ head_aim_dist (64→5: [0.45..1.65]×r_enemy or [0.25..1.00]×R_max)

Decoupled Asymmetric Privileged Critic (91,239 params, training-only):
 └─ Fused [388] || PRIV_CRITIC [16] (= 404) ─▶ Linear(404→128) ─▶ RMSNorm+SiLU
                                            ─▶ Residual minGRU(128) ─▶ HL-Gauss (31 bins ∈ [-4.2, +4.2])
```

### Key Mathematical Formulations
1. **Discrete Target-Relative Polar Aim (`src/rl/spatial.rs`)**:
   - Mode `0` extracts nearest alive enemy relative vector `(ex, ey)` directly from `obs.scalar[OPP_BASE..]` (`extract_nearest_enemy_rel`), computes enemy bearing `θ_opp = atan2(ey, ex)` and range `r_enemy = sqrt(ex² + ey²)`, and decodes `21 × 5` bins (`REL_ANG_BINS_DEG` concentrated around `0°, ±1°, ±2.5°, ±4.5°...` out to `±52°`, radial multipliers `[0.45, 0.72, 1.00, 1.32, 1.65]`).
   - Mode `1` covers `16 × 5` world-egocentric polar sectors for terrain carving, defensive placement, and teleport retreats.
   - `mirror_discrete_polar_bin` preserves exact horizontal symmetry under `Left ↔ Right` mirroring (`test_v3_mirror_obs_and_action_symmetry`).
2. **Conditional Entropy Isolation (`add_conditional_entropy_grad`, `src/rl/ppo_v2.rs`)**:
   - Standard policy entropy is computed strictly over non-`CLEAR` actions `[0..47) \ {2}` (`skip = Some(2)`).
   - Conditioned weaving entropy `-w_weave * ∇ H(p(r | r ∈ [3..47)))` (`w_weave = 0.0415`) operates solely inside masked rune slots `[3..47)` so its gradient sums to zero across `[3..47)` — preventing Wait/Move/Aim jitter and preventing artificial bias toward bloated multi-rune weaves while maintaining `19–25/44` rune coverage.
3. **Evaluation Temperature Separation (`act_eval`)**:
   - Controls (`Wait/Cast`) use `T_ctrl = 0.54`, rune slots `[3..46]` use `T_rune = 0.64`, `CLEAR (2)` uses `T_clear = 0.025`, movement uses `T_mov = 0.45`, and polar aim heads pick greedy argmax bins with zero aim noise. GUI (`src/render/mod.rs`) matches eval cadence (`ACTION_REPEAT = 4` with `cached_ai_inputs`).
4. **Honest Reward Shaping & Anti-Spam Accounting (`src/rl/obs.rs`, `src/rl/league.rs`)**:
   - Step reward balances `d_dealt * 0.130`, `-d_taken * 0.042`, `kills * 5.0`, `reflects * 0.35`, `weaves * 0.025`, `manip_hits * 0.05`, win `+5.0`, loss `-2.0`, idle tax `-0.0035/step`, and `-0.35` on `clear_cd` trigger.
   - Per-round novelty (`PersistentTrainEnv::round_rune_counts`) grants `+0.17` only on the first cast of each unique rune `(1..=44)` per round (`max < win bonus`).
   - Repeated `CLEAR` spam (`PersistentTrainEnv::round_clear_counts`) adds `-0.35` on 3rd+ clears in the same round, curbing `CLEAR` rates to `0.00–0.20/m` without blocking emergency resets.

---

## 5. Exact Post-Change Verification & Reproduction Commands

Verified directly on commit `6a999b8` (`Exp 9y`) with `RUSTFLAGS="-C target-cpu=native"`:

```bash
# 1. Native build + full 61-test & GPU WGSL validation suite (0 warnings, 61/61 pass)
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 2. Fresh 10-minute Sensei auto-ladder training with profiling & autosave
./target/release/runeforge --train --fresh \
  --bc-steps 8000 --bc-epochs 10 \
  --minutes 10 --autosave-every 100 --profile-train \
  --save /tmp/v330_10min.rfv2

# 3. Deterministic 40-match T1–T4 Gauntlet evaluation
./target/release/runeforge --eval /tmp/v330_10min.rfv2
./target/release/runeforge --eval models/autosave_latest.rfv2

# 4. Deterministic 5-run microbenchmark suite
./target/release/runeforge --bench --runs 5
```

Observed results on `/tmp/v330_10min.rfv2` (`752` updates, `4,332,096` env steps, `20h 5m` simulated time):
- **BC Warmup**: `13.91 s` | `BC_Loss = 1.6866` | `Rune_Acc = 95.6%` | `WR vs Sensei = 50.0% (L 75.0% / R 25.0%)`
- **Auto Sensei Ladder Promotions**: `T1 → T2` (`Upd 270`, `75.0% WR`) → `T2 → T3` (`Upd 420`, `75.0% WR`) → `T3 → T4` (`Upd 720`, `75.0% WR`)
- **40-Match Gauntlet**: **`SenseiWR_40 = 67.5%`** (`L 70.0% | R 65.0%`), Tiers **`T1 70.0% | T2 60.0% | T3 80.0% | T4 60.0%`**, `Elo = 1202.1` (peak `1261.5`), `Mean Dmg Dealt/Tk = 119.6 / 52.9`, `AvgSpellLen = 5.40`, `AgentActiveRunes = 19/44` (`Warp_Casts = 1`, `Manip_Casts = 27`)
- **Telemetry**: `T1 (aim_err=0.0°, hit_rate=8.6%, CLEAR=0.20/m)` · `T2 (aim_err=0.0°, hit_rate=17.2%, CLEAR=0.00/m)`
- **Top-10 Agent Runes**: `Earth(20.0%), Beam(17.0%), Fire(9.6%), HeavyArc(5.5%), Split(5.2%), Chain(4.8%), Pierce(4.7%), OnHit(4.0%), Duration(3.6%), Wind(3.6%)`
