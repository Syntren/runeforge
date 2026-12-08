# RuneForge (v3.2.1)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Mages weave custom spells **live during combat from all 44 physical runes** in a single focused weaving buffer, aim with **direct bounded 2D cursor control**, cancel spells instantaneously with tactical `CLEAR`, shatter platforms into **real material `TerrainChunk`s**, fight across a **4-Tier Sensei Ladder (`T1 Novice` → `T4 Grandmaster`)**, and render inside a **Dark Arcane** custom 4-pass `wgpu` WGSL pipeline.

---

## Highlights (v2.0.0 – v3.2.1)

- **v3.2.1 Persistent RL Arenas, Exact Truncated GAE/T-BPTT, Masked `head_aim`, Anti-Spam `Cleanse`/`CLEAR` & Per-Biome Bedrock Clamp**:
  - **Persistent Training Arenas (`Vec<PersistentTrainEnv>`) & Exact GAE/T-BPTT**: 16 parallel arenas persist across PPO updates and reset only on true `sim.round_over`. GAE is computed per `(env, slot)` before merging, bootstrapping `V(s_T, h_T)` on rollout truncation (`truncated && !terminated`) and resetting to `0.0` on true termination, with zero cross-arena value or T-BPTT leakage.
  - **Directional-Cast Masked `head_aim` Gradients & Sharper Eval**: `head_aim` and `aim_log_std` receive gradients strictly on directional casts (`is_directional_cast`) normalized by active cast count, with fresh post-BC AdamW moments and tighter `act_eval` sampling (`T = 0.30`).
  - **Anti-Spam `Cleanse` (`4.5s` CD, blocked without debuffs) & `CLEAR` (`0.55s` CD)**: prevents empty `Cleanse`/`CLEAR` farming while preserving instant tactical cancels; `Sensei T3/T4` triggers `CLEAR` only on direct incoming threats within `160 px`.
  - **Exact Per-Biome Bedrock Clamp (`TerrainGrid::playable_max_y()`)**: clamps AI and `Play P1` cursors `16 px` above each biome's solid `Material::Bedrock` floor (`WORLD_H - 120` on *Shattered Sky Islands*).

- **v3.2.0 Direct 2D Cursor, Instant `CLEAR`, Fracturing `TerrainChunk`s, Anti-Turtle Balance & 4-Tier Sensei Ladder**:
  - **Direct Bounded 2D Cursor (`620 px` radius)**: replaces sluggish angular inertia with direct `(dx, dy)` targeting (`260 px/tick` max step) strictly clamped inside the arena above bedrock (`x ∈ [24, W-24], y ∈ [24, H-96]`).
  - **Instant Tactical `CLEAR`**: available whenever `rune_buf` is non-empty (even during `channel_cd` or `silenced`), instantly clears the buffer and resets `channel_cd = 0` with zero mana/GCD penalty, enabling rapid counter-weaving.
  - **Physical Fracturing `TerrainChunk`s**: replaces generic round boulders with realistic rectangular-polygonal fractured chunks (`Stone`, `Wood`, `Ice`, `Metal`, `Soil`, `CorrodedStone`, `Magma`) with material-specific WGSL textures, secondary impact fracturing (`Ice → IceShard`, `Stone → 2 shards`, `Wood` ignites in fire, `Metal` conducts `Lightning` mid-air, heavy chunks crush weaker materials), floor settling (`MAX_CHUNKS = 48`), and full AI visibility (`LocalGrid Ch5` + `FIELD_ENT_BASE`).
  - **Anti-Turtle Shield Balance & Empowered 4 Manipulators**: `Shield` now enforces `5.5s` cooldown + `1.35×` max `Duration` cap and is masked out while active (`shield_hp > 10.0`), eliminating infinite-shield stalling; `Gather`, `Hurl`, `Transmute`, and `Redirect` cheaply manipulate particles, projectiles, and `TerrainChunk`s (or rip chunks directly from terrain).
  - **4-Tier Sensei Difficulty Ladder (`--sensei <auto|1|2|3|4>`) & 40-Match Gauntlet (`--eval`)**: `T1 Novice`, `T2 Adept`, `T3 Master`, `T4 Grandmaster` with automatic progression (`1 → 2 → 3 → 4` at `>= 65%` WR, 20% anti-forgetting lower-tier replay) alongside `35% Live Self-Play + 35% Hall of Fame + 30% Sensei`, persisted `sensei_tier` in `.rfv2`, and all 4 tiers selectable in the GUI.
- **v3.1.0 Dark Arcane Visual Overhaul (0% Headless Overhead)**:
  - Procedural `Rgba8Unorm` terrain materials with air-mask bevels and dynamic destruction cracks (`hp_ratio < 0.85`), 5-biome 3-layer parallax skies, animated hooded mages with Verlet capes & recoil staves, unique SDF shaders (`kind 0..14`), GUI-only floating combat popups & `FX Shake`, and Dark Arcane `egui` HUD.
- **High-Speed RL Engine (`76,900 agent_steps/s` / `25,626 arena_steps/s` in v3.2.0)**:
  - **4 Permanent Independent Agents (`Vaelor`, `Nyxis`, `Kaelen`, `Sorin`)**, `SpatialEncoder(512→48, SiLU)` + `MLP(320→128, RMSNorm + SiLU)` + **Residual `minGRU(128)`** with 16-step zero-matmul **Truncated BPTT**, **`faer` BLAS-level GEMM**, `ACTION_REPEAT = 4`, and **Exact Horizontal Mirror Augmentation (`Left ↔ Right`)**.

---

## Complete 44-Rune Specification

Grammar: `[Delivery] -> [Modifiers*] -> [Effect+ | Manipulation+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+ | Manipulation+])*` (`2–8` runes)

| Category | Count | Runes |
| :--- | :---: | :--- |
| **1. Delivery** | 8 | `Self`, `Touch`, `Bolt`, `Beam`, `Orb`, `Zone`, `Orbit`, `RuneTrap` |
| **2. Triggers** | 5 | `OnHit`, `OnExpire`, `Delay`, `Pulse`, `Chain` |
| **3. Modifiers** | 9 | `Amplify`, `Aoe`, `Split`, `Accelerate`, `Homing`, `Bounce`, `Pierce`, `HeavyArc`, `Duration` |
| **4. Elemental & Force** | 10 | `Fire`, `Water`, `Ice`, `Lightning`, `Earth`, `Wind`, `GravityWell`, `Acid`, `Shatter`, `ForcePush` |
| **5. Arcane & Sustain** | 8 | `Heal`, `Siphon`, `Shield`, `Reflect`, `Cleanse`, `Warp`, `Swap`, `ManaDrain` |
| **6. Physical Manipulation** | 4 | `Gather`, `Hurl`, `Transmute`, `Redirect` |

---

## Zero-Friction Quickstart & CLI Training

```bash
# Launch the Dark Arcane GUI arena (auto-loads best v3 checkpoint if present)
cargo run --release

# Zero-friction training helper (native AVX2/FMA build + auto-resume + auto Sensei ladder)
./train.sh                           # Continuous training until Ctrl+C (auto-saves cleanly)
./train.sh --minutes 15              # Train for 15 minutes wall-clock (Sensei auto-ladder)
./train.sh --fresh --minutes 10      # Fresh 4-agent session with T2+T3 Sensei BC warmup
./train.sh --sensei 3 --minutes 10   # Train against fixed Sensei Tier 3 (Master)
./train.sh --eval                    # Run 40-Match Gauntlet Eval Suite (T1–T4) on latest/best model

# Direct CLI examples
cargo run --release -- --train --fresh --minutes 10 --sensei auto --save pro_v3
cargo run --release -- --train --resume pro_v3 --updates 300 --profile-train --save pro_v3_cont
cargo run --release -- --eval pro_v3

# Run all 55 unit & GPU WGSL validation tests
cargo test --release

# Build with native AVX2/FMA/AVX-512 optimizations & run benchmarks
./scripts/build_native.sh
```

See **[RESEARCH_EXPERIMENTS.md](RESEARCH_EXPERIMENTS.md)** for the full R&D lab report and **[BENCHMARKS.md](BENCHMARKS.md)** for hardware & compiler benchmark tables.

## License
MIT License — see [LICENSE](LICENSE).
