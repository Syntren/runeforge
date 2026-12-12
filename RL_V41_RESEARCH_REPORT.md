# RuneForge v4.1.0 — Deep RL Brain Architecture & Self-Play R&D Report

**Branch:** `research/v4.1-rl-brain-sprint` (from `main` `v4.0.0`, commit `1902ee8`)  
**Release Tag:** `v4.1.0` (`CHECKPOINT_VERSION_V2 = 49`, `CHECKPOINT_VERSION_V3 = 49`)  
**Invariants Verified:** Frozen `v4.0.0` world (88 runes, `1×–4×` resonance, 7 symmetric interactive biomes, `1v1`/`2v2`/`FFA`/`3v1`, Void-suicide fix, `Sensei T1–T10`), zero agent specializations, `0` `unsafe` blocks in `src/`, `0` compiler warnings, exact Left↔Right mirror symmetry, `f64` finite-difference gradient verification, `models/best_champion.rfv2` untouched (`sha256: 40c9c974ae6ebe0a4302a5692a759a30e5dd4feb49d49d757d8901a71fca43d1`).

---

## 1. Experimental Protocol & `--arena` Sparring Harness (Phase 0)

Every hypothesis was tested in strict isolation under an identical **4-minute wall-clock budget**:
```bash
./target/release/runeforge --train --fresh --bc-steps 6000 --bc-epochs 8 --minutes 4 --mode all --profile-train --save /tmp/v41_expX.rfv2
```
In addition to the 50-match `Sensei T1–T10` gauntlet (`SenseiWR_50`), we added **`--arena <model_a> <model_b>`** — a deterministic **42-match 1v1 paired-seed sparring harness** (7 biomes × 6 matches: 3 Left + 3 Right per biome, `seed = 42`, `ACTION_REPEAT = 4`, `act_eval`, with bit-exact legacy `v48` checkpoint decoding for direct `v4.1.0` vs `v4.0.0` duels).

---

## 2. Complete Wall-Clock A/B Results (`Exp 0 .. Exp 5`)

| Exp | Hypothesis | SenseiWR_50 (T1–T5 \| T6–T10) | L / R WR | Elo | Mean Dmg (Dealt/Tk) | AvgSpellLen | ActiveRunes (/88) | Speed (`agent_st/s` / Upd) | `--arena` vs Prev Best | `--arena` vs `Exp 0` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Exp 0** | **Baseline `v4.0.0` (`1902ee8`, `v48`)** | **28.0%** (40.0% \| 16.0%) | 32.0% / 24.0% | 913.9 | 152.9 / 220.0 (0.70×) | 3.27 | 27/88 | 36,595 / 470 | — | 50.0% | **BASELINE** |
| **Exp 1** | **AlphaStar PFSP** (`p ∝ (1 - wr)^2`, 15% uniform tail) | **44.0%** (44.0% \| 44.0%) | 48.0% / 40.0% | 905.6 | 226.0 / 157.5 (1.43×) | 3.24 | 22/88 | 37,598 / 483 | **61.9%** (26/42) | **61.9%** (26/42) | **ACCEPT** |
| **Exp 2** | **SPO** (Simple Policy Optimization, Xie et al. ICML 2025) | 38.0% (36.0% \| 40.0%) | 44.0% / 32.0% | 979.5 | 231.8 / 198.5 (1.17×) | 2.77 | 19/88 | 35,889 / 461 | 42.9% (18/42) | — | **REJECT** |
| **Exp 3** | **L2-Init** (Kumar et al. CoLLAs 2024, `λ = 1.5e-3`) | 30.0% (36.0% \| 24.0%) | 32.0% / 28.0% | 921.1 | 170.1 / 203.7 (0.84×) | 5.82 | 24/88 | 36,092 / 464 | 28.6% (12/42) | — | **REJECT** |
| **Exp 4** | **Resonance-Aware 16-Slot `RuneBufSeq`** (`1×–4×` tier emb, `v49`) | **48.0%** (44.0% \| **52.0%**) | 56.0% / 40.0% | 926.1 | **250.4 / 148.8 (1.68×)** | 2.18 | 6/88 | 37,100 / 472 | **54.8%** (23/42) | **64.3%** (27/42) | **ACCEPT** |
| **Exp 5** | **Cosine KL + High Weave Entropy (`0.062`) + GAE `0.96`** | 40.0% (44.0% \| 36.0%) | 44.0% / 36.0% | 908.5 | 185.7 / 191.6 (0.97×) | 3.01 | 31/88 | 37,015 / 475 | 28.6% (12/42) | 59.5% (25/42) | **REJECT** |

---

## 3. Technical Analysis of Accepted & Rejected Hypotheses

### Accepted Improvements in `v4.1.0`
1. **AlphaStar PFSP (`Exp 1`, `src/rl/league.rs`):**
   - Tracks per-agent EMA winrate matrices (`α = 0.15`) against both live league peers (`pfsp_wr_agents`) and Hall-of-Fame snapshots (`pfsp_wr_hof`).
   - Samples opponents with `p(opp) ∝ (1 - wr)^2` (85%) plus a 15% uniform anti-forgetting tail.
   - **Impact:** Massive **+16.0 pp** jump in `SenseiWR_50` (`28.0% → 44.0%`), **+28.0 pp** on high tiers (`T6–T10: 16.0% → 44.0%`), **61.9%** head-to-head `--arena` winrate over `v4.0.0`, and **zero** throughput penalty (`37,598 agent_steps/s`).
2. **Resonance-Aware 16-Slot `RuneBufSeq` Encoder (`Exp 4`, `src/rl/ppo_v2.rs`, `v49`):**
   - Computes exact per-slot consecutive resonance run length (`tier ∈ 1..=4`) over active buffer slots and adds learned zero-initialized `buf_res_emb` (`4 × 8`) to tail slots and `buf_pool_res_emb` (`4 × 16`) to 16-slot Max+Mean pooling.
   - Analytically differentiated and verified against `f64` finite-difference gradients (`debug_verify_finite_diff_gradients`) with exact Left↔Right invariance and bit-exact `v48` decoding for cross-version `--arena` duels.
   - **Impact:** Lifted `SenseiWR_50` to **48.0%** (**+20.0 pp** over `v4.0.0`), `T6–T10` to **52.0%**, damage ratio from `0.70×` (`152.9/220.0`) to **`1.68×` (`250.4/148.8`)**, and **64.3% (27/42)** in direct 1v1 `--arena` vs `v4.0.0` (`Left 57.1% | Right 71.4%`, `Mean Dmg 193.8 vs 115.2`) with zero throughput loss (`472` updates in 4 min).

### Rejected Hypotheses (Reverted)
1. **SPO (`Exp 2`):** On RuneForge's multi-head factored action space (movement + jump + 92-action rune + conditional 3-head polar aim), joint importance ratios have high variance; SPO's quadratic penalty `-|A|/(2ε)(r-1)²` applied strong reverse gradients on outlier multi-head steps instead of cleanly zeroing them like PPO-clip + early-KL stopping (`0.04`), dropping `SenseiWR_50` to `38.0%` and losing `42.9%` in `--arena`.
2. **L2-Init (`Exp 3`):** Capturing random pre-BC weights as `θ₀` with `λ = 1.5e-3` pulled BC-pretrained policy logits back toward random noise, causing over-weaving (`AvgSpellLen = 5.82`) and dropping `--arena` to `28.6%`. (Future work: anchor L2-Init post-BC or apply only to critic/trunk layers with `λ ≤ 2e-4` on multi-day runs.)
3. **High Weave Entropy `0.062` + Cosine KL + GAE `0.96` (`Exp 5`):** Successfully lifted `AgentActiveRunes` from `6/88` to `31/88` (35/88 in arena), confirming the exploration lever works, but `0.062` diluted combat sharpness (`40.0%` WR50, `28.6%` vs `Exp 4`).

---

## 4. Verification Summary (`v4.1.0`)
- **Build:** `RUSTFLAGS="-C target-cpu=native" cargo build --release` — `0` warnings, `0` `unsafe` in `src/`.
- **Tests:** `113/113` unit & integration tests passing in `3.38 s` (`cargo test --release`, including `test_v410_pfsp_winrate_matrix_and_hard_opponent_priority`, `test_v410_resonance_aware_buf_encoder_and_gradients`, `test_v410_arena_42_match_paired_seed_determinism`, mirror symmetry, and `f64` finite-diff gradients).
- **Benchmarks (`--bench --runs 5`, fat-LTO native AVX2/FMA):** `Arena_Chaos_4M = 97.45 ms` (`41,048 steps/s`), `Elemental_Stress = 167.78 ms` (`17,881 steps/s`), `Parallel_Rollout_Bo3 = 113.82 ms` (`17,572 steps/s`), `PPO_Update_v2 = 304.17 ms`.
- **GUI Smoke Test:** `timeout 4 ./target/release/runeforge` exited cleanly (`GUI_EXIT = 124`, zero panics).
- **Checkpoint Integrity:** `models/best_champion.rfv2` verified unchanged (`40c9c974ae6ebe0a4302a5692a759a30e5dd4feb49d49d757d8901a71fca43d1`).
