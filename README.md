# RuneForge (v2.3.0)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Inspired by the physical dual-hand combat of *ElementaRL* and the sequential spellcrafting of *Noita / Ars Nouveau / Magicka*, mages weave custom spells **live during combat from all 40 runes**, perceive the entire arena through **2D Spatial Vision**, read their opponent's live hand telegraphs & cast history, and adapt across **Best-of-3** rounds using a persistent **`minGRU`** hidden state.

---

## Highlights (v2.0.0 – v2.3.0)

- **Real-Time 40-Rune Live Weaving**: Both Main Hand and Off Hand maintain independent `LiveRuneBuffer` states (`4 ticks/rune`, `43` discrete actions: `Wait`, `Cast`, `Clear`, + all `40` runes) enforced by strict step-wise `-1e9` grammar & mana masking.
- **Ultra-Fast v2.2.0 RL Engine (`96,733 agent_steps/s` / `32,242 arena_steps/s` end-to-end on CPU, `13.4×` over v2.1.0)**:
  - **4 Permanent Independent Agents (`Vaelor`, `Nyxis`, `Kaelen`, `Sorin`, zero clone monoculture)**: distinct orthogonal weight initializations, contrasting colors, diverse exploration profiles, hyperparameters-only PBT (never copying weights or names between agents), personal per-agent degradation rollback guards, **4-Mage Tournament Bracket** (`Semifinals → Grand Final`), and **Anti-Forgetting Opponent Pool**.
- **v2.3.0 Destructible Structural Collapse, True 3-Layer Fluids & 40-Rune Overhaul**: destructible `Stone` central column on *Grand Mage Spire*, zero-alloc `200×100` BFS structural collapse turning unsupported platforms into falling boulders/debris, 4-neighbor pressure-gradient puddles for `Water`/`Acid`/`Lava` (`MAX_PARTICLES = 16,000`) with direct environmental hazard damage, kinetic `WALL SLAM!` impacts, full mid-air `Boulder`/`Beam`/`Projectile` clashing, and complete fixes for `Bounce`, `OnExpire`, `Swap`, `Blink`, `Self->Earth`, `Touch`, `Orbit`, `RuneTrap`, `HeavyArc`, `GravityWell`, `Reflect`, and `Shield`.
- **Strict Anti-Spam Live Grammar & Clean 4-Tab UI (`Arena | Tournament | Analytics | Models & Train`)**: max 2 unique modifiers per segment (no duplicate modifier spam or dangling trigger/delivery tails), compact live 40-rune weaving bar in `Play P1` / `Sandbox`, Mage-vs-Mage elastic body separation, 40-entry live `Combat Events` feed, and crisp circular twinkling night stars.
  - **Compact SOTA Architecture (`~84K` params)**: `SpatialEncoder(152→48, SiLU)` + `MLP(240→128, RMSNorm + SiLU)` + **Residual `minGRU(128)`** (Feng et al., ICLR 2025) with 16-step zero-matmul **Truncated BPTT**, **Symlog Value Targets** (DreamerV3), **`target_kl` early stopping**, and **`faer` BLAS-level AVX2/AVX-512 GEMM** for both BC and PPO.
  - **`ACTION_REPEAT = 4`** aligned 1:1 with `RUNE_CHANNEL_TICKS = 4` (full 60 Hz physics preserved), **Exact Horizontal Mirror Augmentation (`Left ↔ Right`)**, **3–5-Rune Sensei v2** combos, and **30-Match Deterministic Eval Suite (`--eval-model`)**.
- **Clean 2-Row Top Bar & Full `Models & Train` Manager**:
  - Fast **`lz4_flex`** compressed `.rfv2` checkpoints with uncompressed JSON headers, atomic writes, full **AdamW** state preservation, one-click **`Load & Resume Training`**, **`Run 30-Match Eval`**, **`Assign to F1..F4`**, and single clean `models/autosave_latest.rfv2` + record-only `models/best_champion.rfv2`.
- **Custom 4-Pass `wgpu` WGSL Renderer & AI Vision Inspector (`V`)**: 2D raymarched shadowed lighting, orbiting live rune glyphs, growing pre-cast mandalas, Dual-Kawase HDR Bloom, GravityWell lensing, and floating `AI Vision Inspector`.

---

## Complete 40-Rune Specification

Grammar: `[Delivery] -> [Modifiers*] -> [Effect+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+])*` (`2–8` runes)

| Category | Count | Runes |
| :--- | :---: | :--- |
| **1. Delivery** | 8 | `Self`, `Touch`, `Bolt`, `Beam`, `Orb`, `Zone`, `Orbit`, `RuneTrap` |
| **2. Triggers** | 5 | `OnHit`, `OnExpire`, `Delay`, `Pulse`, `Chain` |
| **3. Modifiers** | 9 | `Amplify`, `Aoe`, `Split`, `Accelerate`, `Homing`, `Bounce`, `Pierce`, `HeavyArc`, `Duration` |
| **4. Elemental & Force** | 10 | `Fire`, `Water`, `Ice`, `Lightning`, `Earth`, `Wind`, `GravityWell`, `Acid`, `Shatter`, `ForcePush` |
| **5. Arcane & Sustain** | 8 | `Heal`, `Siphon`, `Shield`, `Reflect`, `Cleanse`, `Blink`, `Swap`, `ManaDrain` |

---

## Building, CLI Training, Evaluation & Performance

```bash
# Run full GUI arena, Models & Train, Live 4-Mage Tournament & TURBO TRAIN
cargo run --release

# Run all 30 unit & GPU WGSL validation tests
cargo test --release

# Headless CLI training on 100% CPU (4-agent multi-mode league, BC warmup + PPO, Ctrl+C saves cleanly)
cargo run --release -- --train --bc-steps 10000 --bc-epochs 12 --updates 300 --mode all --envs 16 --save models/pro_v1.rfv2

# Wall-clock budgeted training with live per-phase profiling
cargo run --release -- --train --profile-train --bc-steps 10000 --time-budget 180 --mode all --envs 16 --save models/pro_v2.rfv2

# Resume & continue training from any saved .rfv2 checkpoint (add --reset-optimizer to fine-tune)
cargo run --release -- --train --resume models/pro_v1.rfv2 --updates 300 --save models/pro_v2.rfv2

# Run deterministic 30-Match Eval Suite (15 Left + 15 Right across all 5 biomes vs Sensei v2)
cargo run --release -- --eval-model models/pro_v1.rfv2

# Build with native AVX2/FMA/AVX-512 optimizations & run benchmarks
./scripts/build_native.sh
```

See **[RESEARCH_EXPERIMENTS.md](RESEARCH_EXPERIMENTS.md)** for the full 16-experiment v2.2.0 R&D lab report and **[BENCHMARKS.md](BENCHMARKS.md)** for hardware & compiler benchmark tables.

## License
MIT License — see [LICENSE](LICENSE).
