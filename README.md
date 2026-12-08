# RuneForge (v3.0.0)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Mages weave custom spells **live during combat from all 44 physical runes** in a single focused weaving buffer, perceive the entire arena through **All-Seeing 2D Spatial Vision**, manipulate arena matter (`Water`, `Acid`, `Lava`, `Fire`, `BlueFire`, `IceShard`, `Debris`, `Boulder`s, and projectiles) with physical manipulators and dual-role **`Warp`**, read their opponent's live telegraph & cast history, and adapt across **Best-of-3** rounds using a persistent **`minGRU`** hidden state.

---

## Highlights (v2.0.0 – v3.0.0)

- **v3.0.0 Single-Hand 44-Rune Weaving & Single-Spell Elemental Fusions**:
  - Focused single live buffer (`LiveRuneBuffer`, `4 ticks/rune`, `47` discrete actions: `Wait`, `Cast`, `Clear`, + all `44` runes) enforced by strict step-wise `-1e9` grammar & mana masking — eliminating two-hand mana conflicts.
  - All 6 elemental fusions trigger seamlessly inside a **single cast** (`+15%` power + double mandala + `Combat Events` log): `Fire+Wind` (**Blue Fire Jet**), `Earth+Fire` (**Magma Boulder**), `Water+Ice` (**Cryo Wall**), `Water+Lightning` (**Storm Arc**), `GravityWell+(Bolt/Earth/ForcePush)` (**Orbital Singularity**), and `Shield+Reflect` (**Prismatic Dome**).
- **Dual-Role `Warp` & 4 Physical Manipulators (`640 px` 2D Cursor)**:
  - **`Warp`**: as `Self -> Warp`, teleports the caster to the 2D cursor `(aim_x, aim_y)` with `0.15s` `dodge_timer` i-frames and spatial portals; as a modifier (`Bolt -> Warp -> Fire`), teleports the spell's origin directly to `(aim_x, aim_y)` (`+35%` mana) for behind-cover strikes.
  - **`Gather`, `Hurl`, `Transmute`, `Redirect`**: physically collect loose arena particles/boulders into orbiting payloads, transmute matter (`Water → Acid`, `Acid → Lava`, `Fire → BlueFire`, `Debris → IceShard`), launch kinetic+elemental volleys, and deflect nearby enemy projectiles.
- **All-Seeing AI Vision (`SpatialObservation v3`) & `Sensei v3`**:
  - `8`-channel `LocalGrid (16×12, 48 px/cell, 768×576 px)` + `4`-channel `GlobalGrid (16×8)` (`SPATIAL_POOL_DIM = 512`) + `SCALAR_OBS_DIM = 272`: own state, single `rune_buf`, 8 DDA rays, exact 2D cursor + 9 probes under cursor, nearby manipulable matter, **8 nearest projectiles/traps/orbs**, **4 nearest zones/beams/boulders/wells**, and **3 opponents** (including `enemy_cursor_rel_x/y`).
  - Updated `AI Vision Inspector (V)` in GUI displaying all 8 local channels, cursor marker, and tracked projectiles.
- **Cumulative Simulated Time (`total_sim_ticks` at `60 Hz`)**:
  - Persisted in `.rfv2` v3 checkpoints across `--resume` and `Continue Training`, displayed in CLI progress lines (`Sim 1h 7m`), CLI Summary, GUI top bar, `Models & Train` cards, and `Analytics`.
- **High-Speed RL Engine (`76,380 agent_steps/s` / `25,453 arena_steps/s` in v3.0.0)**:
  - **4 Permanent Independent Agents (`Vaelor`, `Nyxis`, `Kaelen`, `Sorin`)**, `SpatialEncoder(512→48, SiLU)` + `MLP(320→128, RMSNorm + SiLU)` + **Residual `minGRU(128)`** with 16-step zero-matmul **Truncated BPTT**, **Symlog Value Targets**, **`target_kl` early stopping**, **`faer` BLAS-level GEMM**, `ACTION_REPEAT = 4`, and **Exact Horizontal Mirror Augmentation (`Left ↔ Right`)**.
- **Destructible Structural Collapse & 3-Layer Fluids (v2.3.0+)**:
  - Destructible `Stone` central column on *Grand Mage Spire*, zero-alloc `200×100` BFS structural collapse turning unsupported platforms into falling boulders/debris, and 4-neighbor pressure-gradient puddles (`MAX_PARTICLES = 16,000`).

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

## Building, CLI Training, Evaluation & Performance

```bash
# Run full GUI arena, Models & Train, Live 4-Mage Tournament & TURBO TRAIN
cargo run --release

# Run all 44 unit & GPU WGSL validation tests
cargo test --release

# Headless CLI training on 100% CPU (4-agent multi-mode league, BC warmup + PPO, Ctrl+C saves cleanly)
cargo run --release -- --train --bc-steps 10000 --bc-epochs 12 --updates 300 --mode all --envs 16 --save models/pro_v3.rfv2

# Wall-clock budgeted training with live per-phase profiling
cargo run --release -- --train --profile-train --bc-steps 10000 --time-budget 180 --mode all --envs 16 --save models/pro_v3.rfv2

# Resume & continue training from any saved v3 .rfv2 checkpoint (add --reset-optimizer to fine-tune)
cargo run --release -- --train --resume models/pro_v3.rfv2 --updates 300 --save models/pro_v3_cont.rfv2

# Run deterministic 30-Match Eval Suite (15 Left + 15 Right across all 5 biomes vs Sensei v3)
cargo run --release -- --eval models/pro_v3.rfv2

# Build with native AVX2/FMA/AVX-512 optimizations & run benchmarks
./scripts/build_native.sh
```

See **[RESEARCH_EXPERIMENTS.md](RESEARCH_EXPERIMENTS.md)** for the full R&D lab report and **[BENCHMARKS.md](BENCHMARKS.md)** for hardware & compiler benchmark tables.

## License
MIT License — see [LICENSE](LICENSE).
