# RuneForge (v3.1.0)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Mages weave custom spells **live during combat from all 44 physical runes** in a single focused weaving buffer, perceive the entire arena through **All-Seeing 2D Spatial Vision**, manipulate arena matter (`Water`, `Acid`, `Lava`, `Fire`, `BlueFire`, `IceShard`, `Debris`, `Boulder`s, and projectiles) with physical manipulators and dual-role **`Warp`**, and fight inside a **Dark Arcane** custom 4-pass `wgpu` WGSL renderer.

---

## Highlights (v2.0.0 – v3.1.0)

- **v3.1.0 Dark Arcane Visual Overhaul (0% Headless Training Overhead)**:
  - **Procedural Textured Destructible Materials (`Rgba8Unorm` metadata `terrain_tex`)**: unique procedural WGSL textures for all 7 materials (`Stone` ashlar masonry, `Soil` strata + biome moss/charred crust, `Wood` horizontal planks, `Ice` faceted crystals, `Metal` riveted steel plates, `Bedrock` runic basalt, `CorrodedStone` glowing fissures), directional air-mask bevels/shadows, **dynamic destruction cracks (`hp_ratio < 0.85`)**, and 3-layer biome-aware parallax skies with weather (`Rain`, `Windstorm`, `Ashfall`).
  - **Animated Mages & Status VFX**: velocity lean, jump squash/stretch, run bob, layered hooded silhouette with directional eyes, Verlet cape, recoil-animated Arcane Staff with buffer-colored crystal tip, and on-body status effects (`Burning`, `Wet`, `Frozen` crystal, `Corroded`, hexagonal `Shield` dome, prismatic `Reflect` arc, `Warp` afterimage & spatial portals).
  - **Unique SDF Shaders for All 44 Runes (`effects.wgsl`, `kind 0..14`)**: comet-spear `Bolt`s, pulsing `Orb`s, faceted `IceShard`/`Debris` shards, cracked & molten `Magma Boulder`s, animated `Fire`/`BlueFire` tongues, cohesive metaball fluids (`Water`/`Acid`/`Lava`), spiral `Warp` rifts & `GravityWell` singularities, wavy plasma `Beam`s, jagged `Lightning`, pulsing `RuneTrap`s, and dedicated VFX for `Gather`, `Hurl`, `Transmute`, and `Redirect`.
  - **Game-Feel & Polished Dark Arcane HUD**: GUI-only `VisualEvent` ring buffer (`record_visual_events = false` in headless `--train` → `0%` overhead), floating world-space combat popups (`-28`, `CRIT 66!`, `+34`, `WARP!`, `WALL SLAM!`, `COLLAPSE!`, fusion names), toggleable `FX Shake`, Dark Arcane `egui` palette (`#0E1018` / `#151824` / `#7C5CFF`), and color-coded rune pills in `Live Mages` & `Play P1`.
- **v3.0.0 Single-Hand 44-Rune Weaving, Dual-Role `Warp`, 4 Manipulators & All-Seeing Vision**:
  - Single `LiveRuneBuffer` (`4 ticks/rune`, `47` masked actions), single-spell elemental fusions (`+15%` power), `640 px` 2D cursor, `LocalGrid 8×16×12` + `GlobalGrid 4×16×8` (`SPATIAL_POOL_DIM = 512`) + `SCALAR_OBS_DIM = 272` (exact cursor + 9 probes, 8 nearest projectiles/traps/orbs, 4 nearest zones/beams/boulders/wells, 3 opponents with `enemy_cursor`), and persistent **Simulated Time (`total_sim_ticks` at `60 Hz`)**.
- **High-Speed RL Engine (`77,279 agent_steps/s` / `25,754 arena_steps/s` in v3.1.0)**:
  - **4 Permanent Independent Agents (`Vaelor`, `Nyxis`, `Kaelen`, `Sorin`)**, `SpatialEncoder(512→48, SiLU)` + `MLP(320→128, RMSNorm + SiLU)` + **Residual `minGRU(128)`** with 16-step zero-matmul **Truncated BPTT**, **Symlog Value Targets**, **`faer` BLAS-level GEMM**, `ACTION_REPEAT = 4`, and **Exact Horizontal Mirror Augmentation (`Left ↔ Right`)**.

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

# Zero-friction training helper (native AVX2/FMA build + auto-resume)
./train.sh                         # Continuous training until Ctrl+C (auto-saves cleanly)
./train.sh --minutes 15            # Train for 15 minutes wall-clock
./train.sh --fresh --minutes 10    # Start a brand-new 4-agent session with Sensei v3 BC warmup
./train.sh --eval                  # Run 30-Match Deterministic Eval Suite on latest/best model

# Direct CLI examples
cargo run --release -- --train --fresh --minutes 10 --save pro_v3
cargo run --release -- --train --resume pro_v3 --updates 300 --profile-train --save pro_v3_cont
cargo run --release -- --eval pro_v3

# Run all 46 unit & GPU WGSL validation tests
cargo test --release

# Build with native AVX2/FMA/AVX-512 optimizations & run benchmarks
./scripts/build_native.sh
```

See **[RESEARCH_EXPERIMENTS.md](RESEARCH_EXPERIMENTS.md)** for the full R&D lab report and **[BENCHMARKS.md](BENCHMARKS.md)** for hardware & compiler benchmark tables.

## License
MIT License — see [LICENSE](LICENSE).
