# RuneForge

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Inspired by the physical dual-hand combat of *ElementaRL* and the sequential spellcrafting of *Noita / Ars Nouveau / Magicka*, mages compose custom 2–8 rune spells from **40 runes**, cast from **both hands simultaneously**, weave resonant **Dual-Cast** combinations, clash spells mid-air, and evolve their **Grimoires** through **Multi-Agent PPO + GRU** and **Population-Based Training (PBT)**.

---

## Core Mechanics & Architecture

### 1. Dual-Hand Casting, Dual-Cast Weaving & Mid-Air Spell Clashing
- **Physical Cursor Inertia**: Each mage steers a single 2D cursor with bounded angular velocity (`7.5 rad/s`), making dodging, leading shots, and projectile interception genuine skills.
- **Main Hand & Off Hand Grimoires**:
  - **Main Hand (Slots 1–2)** always targets the primary inertial cursor.
  - **Off Hand (Slots 3–4)** can fire simultaneously in the same tick in either **`Converge`** mode (aimed at the primary cursor for double salvos & Weaving) or **`Guard`** mode (auto-oriented locally toward self for `Shield`/`Heal`/`Cleanse`, toward incoming enemy projectiles for `Reflect`/`Earth` blocks, or opposite velocity for reactive flight without disturbing Main Hand aim).
- **Dual-Cast Weaving (`0.15s` resonance window in `Converge` mode, `+15%` power + dual counter-rotating mandala)**:
  - `Fire + Wind` → **Blue Fire Jet** (extreme temperature + high reactive flight recoil)
  - `Earth + Fire` → **Magma Boulder** (shatters into `Lava` craters on impact)
  - `Water + Ice` → **Cryo Wall** (instant solid ice barrier + ice shards)
  - `Water + Lightning` → **Storm Arc** (wet trail + immediate conductive chain lightning)
  - `GravityWell + Bolt/Earth/ForcePush` → **Orbital Singularity** (amplified gravity pull & projectile capture)
  - `Shield + Reflect` → **Prismatic Dome** (extended barrier + mirror reflection)
- **Mid-Air Spell Clashing**: Crossing `Beam` vs `Beam` creates a shockwave intersection explosion; `Fire` vs `Water` vaporizes into `Steam`; `Ice` vs `Water` freezes mid-air; heavy `Earth` crushes light `Bolt`; `Wind` and `ForcePush` deflect trajectories; `GravityWell` captures enemy projectiles into spiral orbits; `Reflect` mirrors projectiles and beams back with flipped ownership.

### 2. Large `3200 × 1600` Destructible Arena & 3-Layer Physics
- **Layer 1 — Destructible Terrain (`800 × 400` grid, 4 units/cell)**: `Soil`, `Stone`, `Bedrock`, `Ice`, `Metal`, `Wood`, `CorrodedStone` with dirty-chunk `[u64; 20]` bitmask collapse across **5 biomes** (*Grand Mage Spire*, *Obsidian Magma Rift*, *Sunken Flooded Temple*, *Shattered Sky Islands*, *Alchemical Vault*), dynamic `Day/Dusk/Night`, and `Clear/Rain/Windstorm/Ashfall` weather.
- **Layer 2 — Eulerian Fields & Hybrid Fluids**: SIMD `f32x8` 2D wind/pressure/temperature/steam fields (`160 × 80`), SoA particle pool (`Water`, `Acid`, `Lava`, `Fire`, `BlueFire`, `Steam`, `IceShard`, `Ember`, `Spark`), full phase transitions (`Fire+Water→Steam`, `Water+Ice→Solid Ice`, `Lava+Water→Stone+Steam`, `Fire+Wind→BlueFire`), and stamped-BFS `Lightning` conductivity across `Water`/`Metal` (`2.2×` crit on `Wet`).
- **Layer 3 — Rigid-Body Mages, Boulders & Long-Fight Rules**: `250 HP / 150 Mana`, grounded vs airborne mana regen (`+22/s` vs `+9/s`), Verlet capes, and **Sudden Death** after `90s` (`+15%` damage and `-15%` **Healing Dampening** every `15s` + rising arcane void).

### 3. Multi-Agent Deep RL (`PPO + GRU` + Action Masking + PBT League)
- **148-dim Observation**: Self state, 3 nearest mages (ally/enemy/statuses), 8 radial terrain rays, nearest threat projectile & gravity well, local wind, all 4 Grimoire spell embeddings, cooldown/mana flags, and pairwise Dual-Cast Weaving compatibility.
- **Factorized Dual-Hand Action Space**: Continuous 2D `tanh`-Gaussian aim + 5 discrete heads (`Move`, `Jump`, `MainHand`, `OffHand`, `OffHandMode`) with **strict `-1e9` Action Masking** before softmax.
- **Honest Combat Rewards**: Purely tied to net damage dealt, eliminations, projectile reflects, clutch low-HP heals, and match victory (zero cast-spam or spell-length shaping).
- **Sensei Dojo, Arcane Curriculum & PBT**: Scripted Sensei pre-training, Elo-driven curriculum (`2–3 → 4 → 5–6 → 8 runes`), multi-agent Elo, Hall of Fame archive, and PBT Grimoire mutation/crossover.

### 4. Custom `wgpu` WGSL Rendering Pipeline
1. **Arena + 2D Raymarched Shadowed Lighting** (`arena.wgsl`)
2. **Instanced Effects, Dual Mandalas, Beams, Lightning & Verlet Capes** (`effects.wgsl`)
3. **Dual-Kawase HDR Bloom** (`bloom_kawase.wgsl`)
4. **GravityWell Gravitational Lensing + ACES Tone Mapping** (`composite.wgsl`) + **`egui` Interactive Lab**

---

## Complete 40-Rune Specification

Grammar: `[Delivery] -> [Modifiers*] -> [Effect+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+])*` (2–8 runes)

| Category | Count | Runes |
| :--- | :---: | :--- |
| **1. Delivery** | 8 | `Self`, `Touch`, `Bolt`, `Beam`, `Orb`, `Zone`, `Orbit`, `RuneTrap` |
| **2. Triggers** | 5 | `OnHit`, `OnExpire`, `Delay`, `Pulse`, `Chain` |
| **3. Modifiers** | 9 | `Amplify`, `AOE`, `Split`, `Accelerate`, `Homing`, `Bounce`, `Pierce`, `HeavyArc`, `Duration` |
| **4. Elemental & Force** | 10 | `Fire`, `Water`, `Ice`, `Lightning`, `Earth`, `Wind`, `GravityWell`, `Acid`, `Shatter`, `ForcePush` |
| **5. Arcane & Sustain** | 8 | `Heal`, `Siphon`, `Shield`, `Reflect`, `Cleanse`, `Blink`, `Swap`, `ManaDrain` |

---

## `Play P1` Controls
- **`A / D`**: Move left / right
- **`W / Space`**: Jump / Double-jump
- **Mouse**: Steer inertial aim cursor
- **`LMB` / `Q`**: Cast **Main Hand** Slot 1 / Slot 2
- **`RMB` / `E`**: Cast **Off Hand** Slot 3 / Slot 4 (`LMB + RMB` triggers **Dual-Cast Weaving**)
- **`Shift`**: Toggle `OffHandMode` (`Converge` / `Guard`)
- **Middle Mouse Drag / Scroll**: Manual camera pan & zoom

---

## Building, Running & Performance

```bash
# Run full GUI arena, Grimoire Forge, League & TURBO TRAIN
cargo run --release

# Run all unit tests
cargo test --release

# Run reproducible 4-scenario headless benchmarks
cargo run --release -- --bench --runs 5

# Build with native AVX2/FMA optimizations & benchmark
./scripts/build_native.sh
```

### Benchmark Highlights (Intel Core i7-1165G7, native AVX2/FMA + LTO Fat + `mimalloc`)
- **`Arena_Chaos_4M`** (4,000 ticks, 4 mages): **61.11 ms** (**65,451 steps/s**, **4.02×** over Stage 6)
- **`Elemental_Stress`** (3,000 ticks, 2.8k particles): **167.89 ms** (**17,869 steps/s**, **1.97×**)
- **`Parallel_Rollout_4M`** (16 arenas / 64 agents): **27.02 ms** (**74,009 arena-steps/s** = **296k agent-steps/s**, **8.69×**)
- **`PPO_Update`** (8,192 transitions, 4 epochs): **1,337.10 ms** (**2.88×**)

See **[BENCHMARKS.md](BENCHMARKS.md)** for the full 11-experiment optimization log, compiler matrix, and reproduction instructions.

## License
MIT License — see [LICENSE](LICENSE).
