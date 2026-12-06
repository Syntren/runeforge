# RuneForge (v2.0.1)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Inspired by the physical dual-hand combat of *ElementaRL* and the sequential spellcrafting of *Noita / Ars Nouveau / Magicka*, mages weave custom spells **live during combat from all 40 runes**, perceive the entire arena through **2D Spatial Vision**, read their opponent's live hand telegraphs & cast history, and adapt across **Best-of-3** rounds using a persistent **GRU** hidden state.

---

## Highlights (v2.0.0 – v2.0.1)

- **Real-Time 40-Rune Live Weaving**: No fixed 4-slot loadout lock-in. Both Main Hand and Off Hand maintain independent `LiveRuneBuffer` states (`4 ticks/rune`, `43` discrete actions: `Wait`, `Cast`, `Clear`, + all `40` runes) enforced by strict step-wise `-1e9` grammar & mana masking so every cast is 100% valid.
- **Full 2D Spatial Vision (`SpatialObservation`)**:
  - **Local Egocentric Grid (`6 × 15 × 11`)** centered on the mage (`64` world units/cell, strict world-Y alignment): solid terrain, conductive metal & water, fire/blue-fire/acid/lava hazards, incoming enemy projectiles & gravity wells, wind & boulders, and ally/enemy positions.
  - **Global Arena Overview (`4 × 16 × 8`)**: incremental dirty-chunk cached terrain/metal map, rising Sudden Death void, hazards, and all living mages.
  - **Live Opponent Telegraphing & Behavioral Profile (`192`-dim scalar)**: what the opponent is actively weaving in both hands right now, last-4 cast embeddings, and a 10-feature style profile.
- **Best-of-3 Opponent Adaptation (`SpatialGRUActorCritic`)**: `SpatialEncoder (152→64)` + `MLP (256→192)` + `GRU(160)` with dual 43-way grammar-masked rune heads. Across rounds of the same Bo3 match, the GRU hidden state is preserved while a `round_boundary` flag signals the reset—resetting to zero only when facing a new opponent.
- **Clean 2-Row Top Bar & Full `Models & Train` Manager (v2.0.1)**:
  - Compact 2-row top bar with zero clipping on `1280×720` / `1366×768` / `1920×1080`, always-visible **`Save Model`** / **`Load Model`** buttons, and live active-trainer status badge.
  - Fast compressed binary **`.rfv2` (`v2.1`)** checkpoints in `models/` with uncompressed JSON headers (instant directory scan) and atomic `.tmp` + rename writes—storing full **AdamW (`m`, `v`, `t`)** state for seamless training resumption (both **Single Model** and **Full League + Hall of Fame**).
  - One-click **`Load & Resume Training`** (with optional `Reset optimizer (fine-tune)`), **`Assign to F1..F4`** without overwriting the active trainer, **`Auto-Save`** every `N` updates & on clean exit (`models/autosave_league.rfv2`, `models/best_elo.rfv2`), startup **`Resume Last Session`** banner, live training curves, and **Headless CLI Training** with graceful `Ctrl+C` checkpointing.
- **Live Rune Telemetry & AI Vision Inspector (`V`)**: Orbiting live rune glyphs and growing pre-cast mandalas around both hands, floating `AI Vision Inspector` (`15×11` `LocalGrid` + LOS + live opponent telegraph), and live sequential Bo1/Bo3 Tournament Bracket.

---

## Core Mechanics & Architecture

### 1. Dual-Hand Live Weaving, Resonance & Mid-Air Spell Clashing
- **Physical Cursor Inertia**: Bounded angular cursor velocity (`7.5 rad/s`) makes dodging, leading shots, and mid-air interception genuine mechanical skills.
- **Main Hand & Off Hand (`Converge` vs `Guard`)**:
  - Both hands weave runes independently at `4 ticks/rune` (`15 runes/sec`) and can release simultaneously in **`Converge`** mode (aimed at the primary cursor for **Dual-Cast Weaving**) or **`Guard`** mode (self-defense/cleanse/heal, incoming projectile `Reflect`/`Earth` blocks, or reactive flight recoil without disturbing Main Hand aim).
- **Dual-Cast Weaving (`0.15s` resonance window in `Converge` mode, `+15%` power + dual counter-rotating mandala)**:
  - `Fire + Wind` → **Blue Fire Jet** (extreme heat + high reactive flight recoil)
  - `Earth + Fire` → **Magma Boulder** (shatters into `Lava` craters on impact)
  - `Water + Ice` → **Cryo Wall** (instant solid ice barrier + ice shards)
  - `Water + Lightning` → **Storm Arc** (wet trail + immediate conductive chain lightning)
  - `GravityWell + Bolt/Earth/ForcePush` → **Orbital Singularity** (amplified gravity pull & projectile capture)
  - `Shield + Reflect` → **Prismatic Dome** (extended barrier + mirror reflection)
- **Mid-Air Spell Clashing**: Crossing `Beam` vs `Beam` triggers an intersection shockwave; `Fire` vs `Water` vaporizes into `Steam`; `Ice` vs `Water` freezes mid-air; heavy `Earth` crushes light `Bolt`; `Wind` and `ForcePush` deflect trajectories; `GravityWell` captures projectiles into spiral orbits; `Reflect` mirrors spells back with flipped ownership.

### 2. Large `3200 × 1600` Destructible Arena & 3-Layer Physics
- **Layer 1 — Destructible Terrain (`800 × 400`, 4 units/cell)**: `Soil`, `Stone`, `Bedrock`, `Ice`, `Metal`, `Wood`, `CorrodedStone` with dirty-chunk `[u64; 20]` bitmask collapse and incremental `16×8` global cache across **5 biomes** (*Grand Mage Spire*, *Obsidian Magma Rift*, *Sunken Flooded Temple*, *Shattered Sky Islands*, *Alchemical Vault*), dynamic `Day/Dusk/Night`, and `Clear/Rain/Windstorm/Ashfall` weather.
- **Layer 2 — Eulerian Fields & Hybrid Fluids**: SIMD `f32x8` 2D wind/pressure/temperature/steam fields (`160 × 80`), SoA particle pool (`Water`, `Acid`, `Lava`, `Fire`, `BlueFire`, `Steam`, `IceShard`, `Ember`, `Spark`), full phase transitions, and stamped-BFS `Lightning` conductivity across `Water`/`Metal` (`2.2×` crit on `Wet`).
- **Layer 3 — Rigid-Body Mages, Boulders & Long-Fight Rules**: `250 HP / 150 Mana`, grounded vs airborne mana regen (`+22/s` vs `+9/s`), Verlet capes, guaranteed safe spawns (`find_safe_spawn`), and **Sudden Death** after `90s` (`+15%` damage, `-15%` Healing Dampening every `15s`, rising arcane void).

### 3. Transparent AI Control & Custom `wgpu` WGSL Renderer
- **Zero Hidden Fallbacks**: Every fighter displays its exact brain badge (`[NN · Gen N]`, `[NN · Untrained]`, `[Sensei Script]`, `[Human P1]`). Sighted Dynamic **Sensei v2** weaves real-time counter-spells using all 40 runes for Dojo pre-training and sparring.
- **4-Pass Custom WGSL Pipeline**:
  1. Arena + 2D Raymarched Shadowed Lighting (`arena.wgsl`)
  2. Instanced Effects, Orbiting Live Rune Glyphs, Growing Pre-Cast Mandalas, Beams, Lightning & Verlet Capes (`effects.wgsl`)
  3. Dual-Kawase HDR Bloom (`bloom_kawase.wgsl`)
  4. GravityWell Gravitational Lensing + ACES Tone Mapping (`composite.wgsl`) + **`egui` Interactive Lab**

---

## Complete 40-Rune Specification

Grammar: `[Delivery] -> [Modifiers*] -> [Effect+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+])*` (`2–8` runes)

| Category | Count | Runes |
| :--- | :---: | :--- |
| **1. Delivery** | 8 | `Self`, `Touch`, `Bolt`, `Beam`, `Orb`, `Zone`, `Orbit`, `RuneTrap` |
| **2. Triggers** | 5 | `OnHit`, `OnExpire`, `Delay`, `Pulse`, `Chain` |
| **3. Modifiers** | 9 | `Amplify`, `AOE`, `Split`, `Accelerate`, `Homing`, `Bounce`, `Pierce`, `HeavyArc`, `Duration` |
| **4. Elemental & Force** | 10 | `Fire`, `Water`, `Ice`, `Lightning`, `Earth`, `Wind`, `GravityWell`, `Acid`, `Shatter`, `ForcePush` |
| **5. Arcane & Sustain** | 8 | `Heal`, `Siphon`, `Shield`, `Reflect`, `Cleanse`, `Blink`, `Swap`, `ManaDrain` |

---

## `Play P1` & Camera Controls
- **`A / D`**: Move left / right
- **`W / Space`**: Jump / Double-jump
- **Mouse**: Steer inertial aim cursor
- **`LMB` / `Q`**: Queue **Main Hand** live recipe (`4 ticks/rune` fair weaving cadence)
- **`RMB` / `E`**: Queue **Off Hand** live recipe (`LMB + RMB` triggers **Dual-Cast Weaving**)
- **`Shift`**: Toggle `OffHandMode` (`Converge` / `Guard`)
- **`V`**: Toggle floating **AI Vision Inspector** (`LocalGrid 15×11` + LOS + live opponent telegraph)
- **Middle Mouse Drag / Scroll / `C`**: Free camera pan, zoom, and reset

---

## Building, Running, CLI Training & Performance

```bash
# Run full GUI arena (defaults to 1v1 Duel), Models & Train, Live Tournament & TURBO TRAIN
cargo run --release

# Run all 29 unit & GPU WGSL validation tests
cargo test --release

# Headless CLI training on 100% CPU (saves .rfv2 checkpoint with full AdamW state; Ctrl+C saves cleanly)
cargo run --release -- --train --updates 200 --mode 1v1 --envs 16 --sensei-warmup 600 --save models/pro_v1.rfv2

# Resume & continue training from any saved .rfv2 checkpoint (add --reset-optimizer to fine-tune)
cargo run --release -- --train --resume models/pro_v1.rfv2 --updates 300 --autosave-every 25 --save models/pro_v2.rfv2

# Run reproducible v2.0 4-scenario headless benchmarks
cargo run --release -- --bench --runs 5

# Build with native AVX2/FMA optimizations & benchmark
./scripts/build_native.sh
```

### Benchmark Highlights (Intel Core i7-1165G7, native AVX2/FMA + LTO Fat + `mimalloc`)
- **`Arena_Chaos_4M`** (4,000 ticks, Sighted Live-Weaving Sensei v2): **54.96 ms** (**72,775 steps/s**, **1.12×** over v2.0 baseline)
- **`Elemental_Stress`** (3,000 ticks, 2.8k particles + wind + craters + lightning): **159.47 ms** (**18,813 steps/s**, **1.10×**)
- **`Parallel_Rollout_Bo3`** (16 arenas / 64 v2 agents with 2D Spatial Vision + GRU(160) + dual 43-rune heads): **59.87 ms** (**33,408 arena-steps/s** = **133.6k agent-steps/s**, **7.69×** over v2.0 baseline)
- **`PPO_Update_v2`** (8,192 transitions, 4 epochs, 200K-param `SpatialGRUActorCritic`): **962.33 ms** (**3.13×** over v2.0 baseline)

See **[BENCHMARKS.md](BENCHMARKS.md)** for the full Stage 7, Stage 8, and Stage 12 A/B optimization logs (18 total experiments) and reproduction instructions.

## License
MIT License — see [LICENSE](LICENSE).
