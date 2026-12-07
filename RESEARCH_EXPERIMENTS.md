# RuneForge v2.2.0 — Experimental Performance & Deep RL Architecture R&D Report

All experiments were executed directly on the target workstation (**Intel Core i7-1165G7, 4C/8T AVX2/FMA/AVX-512, Intel Iris Xe Vulkan/Wayland, 7.4 GiB RAM, Fedora 44, `rustc 1.100.0`**) using real end-to-end CLI `--train --profile-train` runs (`--mode all`, `--envs 16`, `LEAGUE_SIZE = 4`) and evaluated with the deterministic **30-Match Eval Suite** (`--eval-model`, 15 Left + 15 Right across all 5 biomes vs Sighted Sensei v2).

---

## 1. End-to-End `--train` Bottleneck Discovery (v2.1.0 Baseline vs v2.2.0 Final)

Before optimizing, instrumenting the real `--train` loop (`15 updates, envs=16, pop=4`) revealed that **94.8% of wall-clock time was neural network compute**, while 3-layer physics (`1.8%`) and 2D spatial vision (`1.6%`) combined took only **3.4%**:

| Phase | v2.1.0 Baseline (15 upd) | v2.2.0 Final (per-15-upd equiv, 672 upd run) | Phase Speedup |
| :--- | ---: | ---: | ---: |
| `ppo_backward_and_optim` | 20,161.58 ms (57.4%) | **730.53 ms** (28.5%) | **27.6×** |
| `policy_forward_rollout` | 13,165.12 ms (37.4%) | **1,137.65 ms** (44.4%) | **11.6×** |
| `sim_step` (60Hz 3-layer physics) | 627.11 ms (1.8%) | **516.03 ms** (20.1%) | **1.22×** |
| `obs_and_spatial_grid` | 566.45 ms (1.6%) | **129.43 ms** (5.1%) | **4.38×** |
| `sensei_eval_overhead` | 429.80 ms (1.2%) | **42.25 ms** (1.6%) | **10.2×** |
| `checkpoint_compress_io` | 204.91 ms (0.6%) | **5.59 ms** (0.2%) | **36.7×** |
| **End-to-End `arena_steps/s`** | **2,408 arena_st/s** | **32,242 arena_st/s** (`33,717` profiled) | **13.4×** |
| **End-to-End `agent_steps/s`** | **7,225 agent_st/s** | **96,733 agent_st/s** (`101,160` profiled) | **13.4×** |

---

## 2. Speed Optimization Experiments (Speed-Exp 1 – 8)

| Exp | Hypothesis / Method | Source / Analogy | Metric Before → After (Real `--train`) | Verdict | Technical Conclusion |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Speed-Exp 1** | **4-Agent Active League (`LEAGUE_SIZE = 4`) + Parallel Zero-Alloc `ppo_update_seq`** (`par_iter_mut` across 4 agents on 4 physical cores, single reusable grad buffer) | AlphaStar / `elementa-rl` league design | `ppo_backward`: `20,161 → 14,092 ms` (`-30.1%`); Speed: `7,373 → 9,114 agent_st/s` (`+23.6%`) | **Accepted** | Eliminated 4× Rayon barrier contention and per-minibatch 800 KB gradient allocations; each of the 4 active agents now receives 2× more transitions per update. |
| **Speed-Exp 2** | **`faer` BLAS-level GEMM (`matmul`)** for full minibatch `M × K × N` Forward + Backward in PPO & BC | `elementa-rl` (`faer 0.24`), Rust GEMM benchmarks | `ppo_backward`: `14,092 → 8,361 ms` (`1.69×`); Speed: `9,114 → 11,749 agent_st/s` (`+28.9%`) | **Accepted** | Saturates native AVX2/AVX-512 FMA pipelines across the entire minibatch matrix instead of streaming 4 samples at a time. |
| **Speed-Exp 3** | **Decision Cadence `ACTION_REPEAT = 4`** aligned 1:1 with `RUNE_CHANNEL_TICKS = 4` (full 60 Hz physics preserved, rune push on tick 0) | `elementa-rl` (`ACTION_REPEAT = 4`) | Speed: `11,505 → 40,515 agent_st/s` (`3.52×`); `SenseiWR_30`: `16.7% → 20.0%`; `ActiveRunes`: `8 → 20/40` | **Accepted** | Huge win with zero gameplay loss: since runes channel every 4 ticks, 3/4 intermediate network forwards were redundant while 60 Hz inertia & physics stay intact. |
| **Speed-Exp 4** | **`lz4_flex` checkpoint compression (`RFV3` magic, backward-compatible with `RFV2` zlib) + single `models/autosave_latest.rfv2`** | Fast LZ4 I/O | `checkpoint_io`: `220.7 → 119.9 ms` (`1.84×`, later `23.6 ms` with 84K net); zero duplicate autosave clutter | **Accepted** | Replaced slow zlib compression with sub-25ms LZ4 compression and cleaned up autosave UX. |
| **Speed-Exp 5** | **Compact `minGRU(128)` (2 matrices vs 6) + `MLP(128)` + `SpatialEmbed(48)` (`243K → 84K` params)** | *Were RNNs All We Needed?* (Feng et al., ICLR 2025, arXiv:2410.01201) | Speed: `40,654 → 91,747 agent_st/s` (`2.26×`); `policy_fwd`: `3,059 → 1,121 ms`; `ppo_bwd`: `2,432 → 955 ms` | **Accepted** | Removing `h_{t-1}` gate matmuls cut recurrent FLOPs by 5.15× and total network params by 2.9×, pushing real training past **90k–100k+ agent_steps/s**. |
| **Speed-Exp 6** | **PPO Minibatch & Eval Cadence Tuning** (`epochs = 2`, `minibatch_size = 512`, periodic Sensei guard every `30` updates instead of `10`) | CleanRL PPO tuning | `sensei_eval_overhead`: `9.7% → 1.6%`; Speed: `80,589 → 96,733 agent_st/s` (`+20.0%`, profiled `101,160 agent_st/s`) | **Accepted** | Larger `M=512` matrices improve `faer` GEMM efficiency and sparser eval eliminates 8% idle overhead without sacrificing degradation protection. |
| **Speed-Exp 7** | **GPU Compute (`wgpu` Intel Iris Xe) vs CPU `faer` AVX2/AVX-512** for `PPO_Update` | `elementa-rl` iGPU benchmark (`trainer.rs:174`) | CPU `faer` 1 full PPO update (4 agents): `~48.7 ms` (`~0.06 ms/matmul`) vs Intel Iris Xe Vulkan `submit + map_async` readback latency `> 120 ms` | **Rejected (Kept CPU `faer`)** | On integrated GPUs with compact 84K-parameter networks, PCIe/staging sync overhead exceeds total CPU AVX2/AVX-512 `faer` compute time. |
| **Speed-Exp 8** | **`target-cpu=native` (AVX2/FMA/AVX-512) vs Portable Release & PGO availability** | Stage 8 compiler matrix | Native AVX2/FMA gives `+30–40%` on `faer`/SIMD kernels over portable x86_64; `llvm-profdata` is not installed on this Fedora 44 host | **Accepted (`build_native.sh`)** | Portable default release kept in `Cargo.toml`; native AVX2/FMA enabled via `scripts/build_native.sh`. |

---

## 3. Architecture & Deep RL Algorithm Experiments (Arch/RL-Exp 1 – 8)

| Exp | Hypothesis / Method | Source / Literature | Measured Impact (`30-Match Eval Suite` & Training) | Verdict | Technical Conclusion |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Arch-Exp 1** | **Compact 84K Network (`SpatialEmbed 48` + `MLP 128` + `RMSNorm` + `SiLU`)** vs 243K `tanh` network | Modern RL Pareto scaling + CleanRL | `2.26×` faster end-to-end training; `BC` time dropped `7.65s → 1.55s`; `ActiveRunes` rose `8 → 22/40` | **Accepted** | `RMSNorm + SiLU` prevents tanh saturation in 240-dim spatial+scalar inputs and converges faster per wall-clock second. |
| **Arch-Exp 2** | **`minGRU(128)` + Zero-Matmul 16-Step Truncated BPTT + Residual Skip-Connection (`feat = mlp_out + h_t`)** | Feng et al. (ICLR 2025) + ResNet skip | `BC_Loss`: `0.9098 → 0.8221`; `MainRune_Acc`: `96.1% → 96.7%`; fixed temporal aim-blurring between BC (`h_prev=0`) and live rollouts (`h_prev!=0`) | **Accepted** | Without the residual skip, `minGRU` averaged instantaneous aim with stale hidden states; `feat = mlp_out + h_t` gives instant reflexes + Bo3 memory. |
| **Arch-Exp 3** | **Strict `argmax` Evaluation (`act_eval` greedy) vs Low-Temp Precise Evaluation (`T = 0.65`, zero aim noise)** | CleanRL / AlphaStar eval | Strict `argmax`: `SenseiWR_30 = 0.0%` (stuck on walls due to rare `jump=1` class); Low-temp `T=0.65` + exact mean aim: restored mobility & combat casts | **Accepted (Low-Temp Eval)** | Pure `argmax` suppresses minority tactical actions (`jump`, `CAST`) when rare in BC; `T=0.65` discrete sampling + noise-free mean aim solves wall-staring loops. |
| **Arch-Exp 4** | **Normalized Opponent Unit Direction Vector `(unit_dx, unit_dy)`** in `SpatialObservation` + Aim MSE `5×` weight in BC | Polar/unit-vector target encoding | `Mean Aim Error` vs Sensei dropped to `0.15–0.21`; `Mean Dmg Dealt` jumped from `0.7 → 14.0` (`20×` increase) | **Accepted** | Giving the network direct unit-direction components `(dx/dist, dy/dist)` removes the need to approximate `1/sqrt(x²+y²)` through `RMSNorm`. |
| **RL-Exp 5** | **Exact Horizontal Mirror Augmentation (`Left ↔ Right`)** on `LocalGrid`, `GlobalGrid`, 8 DDA rays, scalar velocities/aim, and `DualHandAction` | *Reflex-PPO* (arXiv:2605.23415) & `elementa-rl` | Doubled BC dataset at `0` sim cost; eliminated severe Left/Right bias (`Left 26.7% / Right 6.7%` → symmetric `13.3% / 13.3%`, `25% / 25%` post-BC) | **Accepted** | Verified mathematically by unit test `test_mirror_spatial_obs_and_action_symmetry`. |
| **RL-Exp 6** | **Symlog Value Targets (`symlog / symexp`) + Schulman `k3` `target_kl = 0.04` Early Stopping + Class-Weighted BC (`jump 5×`, `CAST 4.5×`, active runes `3.5×`)** | DreamerV3 (Hafner et al.) + CleanRL | `VLoss` stabilized cleanly at `0.07–0.13` across 672 updates (`0` NaNs, `0` collapse); `main_casts` jumped from `0 → 11+` per match | **Accepted** | Symlog compresses large kill/win spikes cleanly; class-weighting stopped `Wait (0)` from drowning out `CAST` and `jump` during BC. |
| **RL-Exp 7** | **Rich 3–5-Rune Sensei v2 Combos + Shield-Spam Mana Fix + Curriculum `4 → 6 → 8` + `1.6×` Rune-Head Entropy** | Curriculum & Teacher Diversity | Fixed root-cause bug where Sensei spammed `Self->Duration->Shield` every 0.8s starving MainHand mana (`main_casts=0`); **`AvgSpellLen` broke `2.11` plateau → `3.04`** (`MaxRunes 8` reached at `TopElo 1208.2`!) | **Accepted** | Top-10 runes shifted from 58% shield spam to balanced offensive/defensive combos: `Bolt, Self, Fire, Split, Bounce, Reflect, Shatter, Shield, Cleanse, Ice`. |
| **RL-Exp 8** | **Fixed Reflect↔Reflect `Beam` Infinite Recursion Bug + Stronger Offensive Reward Scale (`d_dealt 0.08`, `kill 4.0`, `weave 0.45`)** | Empirical crash trace & reward scaling | Eliminated stack overflow when two `Reflect` mages bounced `Beam->Amplify->Lightning` infinitely; `Mean Dmg Dealt` rose `0.7 → 14.0` | **Accepted** | Added bounded `reflects_left: u8 = 3` in `SimState::fire_beam` and strengthened net combat damage gradients. |

---

## 4. Final 2-Minute Control Run Summary (v2.2.0, Native AVX2/FMA)

Command:
```bash
./target/release/runeforge --train --profile-train --bc-steps 10000 --bc-epochs 12 --time-budget 120 --mode all --envs 16 --autosave-every 100 --save models/pro_v22.rfv2
```

- **Elapsed**: `120.01 s` (`672` PPO updates, **`3,879,219` env steps**, `4` active league agents)
- **End-to-End Speed**: **`32,242 arena_steps/s`** | **`96,733 agent_steps/s`** (`101,160 agent_st/s` profiled) — **`13.4×` faster** than v2.1.0 Baseline (`2,408 / 7,225`)
- **Peak / Final Elo**: **`1208.2`** (unlocked **`MaxRunes 8`**) / **`1148.2`**
- **Spell Complexity**: **`AvgSpellLen = 3.04`** (train) / **`2.94`** (30-Match Eval), **`12/40`** active runes (`>1%`)
- **Combat Output**: `Mean Dmg Dealt = 14.0` (up `20×` from `0.7`), `Top-10 Runes`: `Bolt(19.6%), Self(14.5%), Fire(11.5%), Split(10.8%), Bounce(9.4%), Reflect(8.0%), Shatter(7.7%), Shield(4.1%), Cleanse(3.3%), Ice(3.2%)`.
