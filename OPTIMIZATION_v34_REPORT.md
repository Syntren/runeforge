# RuneForge v3.4.0 — Optimization Sprint & Golden-Trace Parity Report (`Opt-Exp 0..10`)

Branch: `research/v3.4-arcane-opt` (based on `v3.3.0`, commit `a766b95`)  
Target CPU: Intel Core i7-1165G7 (4C/8T, AVX2/FMA/AVX-512, `RUSTFLAGS="-C target-cpu=native"`)  
Checkpoints / Schema: `CHECKPOINT_VERSION_V2 = 44`, `MAX_SPELL_RUNES = 16`, `RUNE_COUNT = 45` (`ManaFont`), `PRIV_CRITIC_DIM = 18`  

---

## 1. Horizon-Style Integrity Rules Verified

Every kept optimization passed without ANY simplification or parameter reduction:
- **Zero Model / Physics Shrinking**: Kept `SpatialGRUActorCritic` (`CHECKPOINT_VERSION_V2 = 44`), `FUSED_IN_DIM = 388`, `CRITIC_FUSED_IN_DIM = 406`, `SwiGLU (128 -> 192 -> 128)`, `2 × minGRU(128)`, `TBPTT_HORIZON = 32`, `MAX_PARTICLES = 16_000`, `MAX_CHUNKS = 48`, `MAX_SPELL_RUNES = 16`, `ACTION_REPEAT = 4`, and full `Sensei T1–T4` strength.
- **Differential Golden-Trace Parity**:
  - `test_golden_sim_and_obs_parity`: `600` ticks across seeds `42` and `1337` checking `solid_cells`, `particles`, `chunks`, `mana_font_used`, `manip_used`, `total_live_casts`, `rune_buf_ids` (exact) + particle/chunk coordinate sums, mage states, `local_grid`, `global_grid`, `scalar`, and `priv_critic` (`max_abs_diff <= 1e-4`).
  - `test_golden_nn_forward_backward_parity`: seed `202604` forward `Actor`/`Critic`/`head_aux` logits + `ppo_update_faer` + `AdamW` gradient/param parity (`<= 1e-4`).
- **Binary Checkpoint Compatibility**: `--eval /tmp/v340_base` produced identical results before (`Opt-Exp 0`) and after (`Opt-Exp 10`) all optimizations: `SenseiWR_40 = 35.0%` (`L 40.0% | R 30.0%`, `T1 50% | T2 30% | T3 50% | T4 10%`), `Elo = 1042.2`, `Mean Dmg 47.7 / 145.5`, `AvgSpellLen = 2.99`, `ActiveRunes = 17/45`.

---

## 2. Experiment Log (`Opt-Exp 0..10`)

Measured with `RUSTFLAGS="-C target-cpu=native"`, `0` compiler warnings, and mandatory `10–15 s` thermal cooldown between fat-LTO builds and benchmarks.

| Exp | Commit | Direction & Hypothesis | `--bench PPO_Update` / `Bo3` | 60-Upd `--train` Active (`arena_st/s` / `agent_st/s`) | Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`Opt-Exp 0`** | `8b66148` | Phase 1 Baseline (`MaxRunes = 16`, `ManaFont`, SDF staff & rune glyphs, Golden-Trace) | `348.35 ms` / `144.40 ms` | `12,518` / `37,556` (`27,579.5 ms`) | **Baseline** |
| **`Opt-Exp 1`** | `8037e5f` | Zero-alloc `PpoScratch`, `MinGruBatchWorkspace::dh_carry`, `ensure_len_f32` | `350.82 ms` / `133.59 ms` | `ppo/sim`: `1.275x → 1.251x` | **Keep** |
| *`Opt-Exp 2(pack)`* | *Reverted* | Per-call `w_pack` (`~520 KB memcpy`) + row copies (`pack_dy`/`pack_dw`) on small `m = 4` | `396.17 ms` / `302.40 ms` | *Regressed* | **Reverted** |
| **`Opt-Exp 2`** | `211aa8a` | `wide::f32x8` SIMD `adamw_apply` (2×8 unrolled, branchless finite mask, precomputed `inv_bc1`/`inv_bc2`) + `l2_norm_f32` | `328.20 ms` / `151.06 ms` | `12,325` / `36,978` (`ppo/sim`: `1.194x`) | **Keep** |
| **`Opt-Exp 3`** | `e12ac3f` | `f32x8` `fast_tanh_x8`/`sigmoid_x8`, `swiglu`, `rms_norm_*`, `minGRU` fwd/bwd; `Accum::Replace` `dx`; direct `d_conv_act` | `288.45 ms` / `125.89 ms` | `ppo/sim`: `1.194x → 1.051x` | **Keep** |
| **`Opt-Exp 4`** | `76878ee` | `Accum::Replace` weight `gw` + zero `gb`; sparse `zero_actor/critic_accum_grads` (~4 KB vs 1.2 MB); full `ensure_len_f32`; `rms_norm_silu_copy`; `f32x8` aim | `288.13 ms` / `134.17 ms` | `12,148` / `36,445` (`ppo/sim`: `1.021x`, `70°C`) | **Keep** |
| **`Opt-Exp 5`** | `6c3f4c2` | Persistent `PolGatherScratch` + inline `[&Obs; 64]`/`[&[Rune]; 64]` zero-alloc rollout; `f32x8` + hoisted regions in `ConvWorkspace`/`EntityWorkspace` | `267.80 ms` / `122.49 ms` | `12,155` / `36,467` (`ppo/sim`: `0.981x`) | **Keep** |
| **`Opt-Exp 6`** | `5851827` | Direct `f32x8::mul_add` GEMM microkernel (`m <= 16`: `1/2/4-row`); deferred conditional aim head in `sample_discrete_aim`; zero-copy `sample_action_batch4` | `293.30 ms` / `130.52 ms` (`gru_and_heads`: `0.0983→0.0631 ms`) | `12,682` / `38,049` (`fwd/sim`: `0.613x→0.549x`) | **Keep** |
| **`Opt-Exp 7`** | `908a867` | Sparse `active_fidxs` + `dense_reset` (`n > 2800`) particle density clearing & `n == 0` early return; L1-pipelined `step_fields` | `300.24 ms` / `74.20 ms` (`Elemental_Stress`: `169.16 ms` w/ dense opt) | **`13,741`** / **`41,226`** (`sim_step`: `9704→8323 ms`, **`-14.2%`**) | **Keep** |
| **`Opt-Exp 8`** | `3861032` | Gate `format!`/`String` `push_event`/`push_popup`/`clash_flashes` on `record_visual_events`; stack `[bool; 64]` / `[(usize,usize); 8]`; boulder/well early-outs | `310.24 ms` / `71.76 ms` (`Arena_Chaos_4M`: `111.97 ms`) | `13,410` / `40,232` (peak `50,204 agent_st/s`, `sim_step 32.8%`) | **Keep** |
| **`Opt-Exp 9`** | `e29a00b` | Per-arena shared `fill_arena_global_grid` + `build_spatial_observation_cached` across `league.rs` & `bench/mod.rs` | `300.97 ms` / `74.35 ms` (`spatial_grid_build`: `0.0746→0.0568 ms`) | `13,344` / `40,034` (peak **`55,962 agent_st/s`**) | **Keep** |
| **`Opt-Exp 10`** | `3c23a04` | Floor-free `local_cell_xy`, row-hoisted `wind_row`, branch-free `solid_cnt`/`metal_cnt`, `> 1` sort guards, split `pool_spatial_features` | **`276.51 ms`** / **`64.94 ms`** | **`16,408`** / **`49,228`** (peak **`60,643 agent_st/s`**, `21,041.1 ms`) | **Keep** |

> **Why `Opt-Exp 2(pack)` was reverted**: Packing `w_pack` (`~520 KB`) per call and copying intermediate gradient rows inside `faer` calls overwhelmed GEMM savings on small rollout batches (`m = 4`), causing `Parallel_Rollout_Bo3` to jump `133.59 → 302.40 ms`. Keeping packed-free L1-resident `f32x8::mul_add` kernels (`Opt-Exp 6`) achieved **4.6× faster** rollout (`64.94 ms`) with zero `memcpy` overhead.

---

## 3. Before (`Opt-Exp 0`) → After (`Opt-Exp 10`) Summary

### A. Deterministic `--bench --runs 5` (`seed = 42`)
- **`Arena_Chaos_4M (4,000 ticks)`**: `115.63 ms` (`34,593 st/s`) → **`107.36 ms`** (`37,258 st/s`, p95 `109.92 ms`, **`-7.2%`**)
- **`Elemental_Stress (3,000 ticks)`**: `172.17 ms` (`17,424 st/s`) → **`169.82 ms`** (`17,666 st/s`, p95 `171.02 ms`, **`-1.4%`**)
- **`Parallel_Rollout_Bo3 (2,000 steps)`**: `144.40 ms` (`13,851 st/s`) → **`64.94 ms`** (`30,799 st/s`, p95 `148.27 ms`, **`2.22×` faster / `-55.0%`**)
- **`PPO_Update_v2 (8,192 trans)`**: `348.35 ms` (p95 `359.49 ms`) → **`276.51 ms`** (p95 `296.12 ms`, **`-20.6%`**)
- **Per-Phase (`400 ticks, 4 mages`)**: `gru_and_heads_fwd` `0.1144 → 0.0774 ms/step` (`-32.3%`), `fluid_wind_fields` `0.0090 → 0.0081 ms/step` (`-10.0%`), `spatial_grid_build` `0.0523 → 0.0483 ms/step`.

### B. Apples-to-Apples 150-Update `--train --fresh --bc-steps 8000 --bc-epochs 10 --profile-train`
- **Wall-Clock Elapsed (inc. BC)**: `78.73 s` → **`63.10 s`** (**`-15.63 s` / `+24.8%` end-to-end speedup**)
- **Active Profiled Throughput**: `11,566 arena_st/s | 34,694 agent_st/s` (`74,566.6 ms`) → **`14,817 arena_st/s | 44,447 agent_st/s`** (`58,207.0 ms`, **`+28.1%`**)
- **Stage Breakdown**:
  - `sim_step`: `21,410.52 ms` → **`17,183.21 ms`** (**`-19.7%`**)
  - `obs_and_spatial_grid`: `4,770.32 ms` → **`4,037.21 ms`** (**`-15.4%`**)
  - `policy_forward_rollout`: `14,873.01 ms` → **`11,527.98 ms`** (**`-22.5%`**)
  - `ppo_backward_and_optim`: `32,734.08 ms` → **`24,783.43 ms`** (**`-24.3%`**)

### C. 5-Minute Fresh Control Run (`/tmp/v340_5min`)
- **`300.36 s` wall-clock (`723` updates, `4,164,305` env steps, `Sim 19h 18m`)**: **`15,036 arena_steps/s | 45,108 agent_steps/s`** profiled active (`13,838 / 41,513` e2e).
- **Curriculum & Auto-Ladder**: `T1 → T2` (`Upd 150`, `75.0% WR`) → `T3` (`Upd 360`, `75.0% WR`) → **`T4 Grandmaster`** (`Upd 660`, `75.0% WR`), unlocking `MaxRunes 4 → 8 → 16`.
- **40-Match Gauntlet (`--eval /tmp/v340_5min`, `0.20 s`)**: `SenseiWR_40 = 47.5%` (`L 55.0% | R 40.0%`, **`T1 50% | T2 50% | T3 40% | T4 50%`**), `Elo = 1240.2`, `Mean Dmg 40.6 / 92.5`, **`AvgSpellLen = 6.56`**, **`AgentActiveRunes = 32/45`** (`SimTotal 31/45`), `aim_err = 0.4°`, `hit_rate(T2) = 13.6%`, `Manip_Casts = 44`, `Warp_Casts = 4`.
