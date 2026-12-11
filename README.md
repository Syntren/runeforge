# RuneForge (v3.7.4)

**RuneForge** is a high-performance 2D Deep RL elemental mage combat arena built from scratch in **100% stable Rust**. Mages weave custom **2–16 rune** spells **live during combat from all 84 physical runes** in a single focused weaving buffer, aim with **direct bounded 2D cursor control**, cancel spells instantaneously with tactical `CLEAR`, pour continuous PIC/FLIP-lite fluids rendered via **Screen-Space Metaball Iso-Surfaces**, hide behind stealth `Smoke` screens, shatter platforms into **real material `TerrainChunk`s**, fight across a **4-Tier Sensei Ladder (`T1 Novice` → `T4 Grandmaster`)**, and render inside a **Dark Arcane** custom `wgpu` WGSL pipeline with ornate SDF crystal staves and 54 procedural rune glyphs.

---

## Highlights (v2.0.0 – v3.7.4)

- **v3.7.4 Survivability Balance & Longer Tactical Duels (`1.7× HP`, Faster Buffed `Heal 1.5s` & Tactical `Shield 2.5s`, `100% v46` Compatible, `89/89` Tests, `0` Warnings, `0` `unsafe`)**:
  - **Higher Mage Survivability & Softer Burst Cap (`src/sim/entities.rs`, `src/sim/mod.rs`, `src/rl/obs.rs`)**: Base mage health raised `1.7×` (`250 → 425 HP`) with strict `m.max_hp()` normalization across `SpatialObservation`, Asymmetric Critic features, and GUI HP bars for seamless `v46` checkpoint compatibility. Per-cast burst compression tightened to **`0..75` 1:1, `>75` at `0.35×`, hard cap `125 HP`**; step rewards scaled proportionally (`+0.076` dealt, `-0.025` taken, `+0.016` self-heal, `+0.018` ally-heal) while preserving the strict anti-exploit inequality (`heal_reward < damage_penalty`).
  - **Faster Buffed `Rune::Heal` (`1.5s` CD, `12 MP`, `+45%` Power) & `Sensei T2–T4` Sustain**: `heal_cd` cut from `4.5s → 1.5s`, heal output boosted `+45%` (`49.3` Self / `40.6` AoE), base mana reduced `-25%` (`16 → 12 MP`), anti-spam masking retained at `hp >= max_hp - 10.0`, and `Sensei T2–T4` heal threshold raised `< 55% → < 68%` HP.
  - **Faster Tactical `Rune::Shield` (`2.5s` CD, Anti-Turtle Preserved)**: `shield_cd` reduced to `2.5s` while keeping `shield_hp > 10.0` anti-turtle masking, `1.35×` Duration cap, physical Shield-Gating, `BarrierDome`, `Dispel`, and `OnShieldBreak` counters, with `Grimoire` metadata synced.

- **v3.7.1 Isolated `--save`, Physical `Beam Clash` & 16-Rune Mana Audit (`100% v46` Compatible, `86/86` Tests, `0` Warnings, `0` `unsafe`)**:
  - **Strict `--save <custom_path>` Isolation (`src/rl/cli_train.rs`)**: Passing `--save <custom_path>` saves both periodic autosaves and final checkpoints strictly to `<custom_path>` without ever calling `autosave_default()` over `models/autosave_latest.rfv2`; default `./train.sh` / `--train` without `--save` preserves standard `models/autosave_latest.rfv2` autosaving.
  - **Balanced `Beam` (`+4 MP`, `0.12s` Telegraph + `0.22s` Active) & Physical `Beam Clash` (`src/sim/spells.rs`, `src/render/`)**: `Rune::Beam` base mana raised `14 → 18 MP` with zero cooldown; casting spawns a compact `ActiveBeam` (zero-alloc when empty) with a `0.12s` (7-tick) thin aiming telegraph visible in `LocalGrid Ch4`, `FieldEnc`, and `effects.wgsl` followed by a `0.22s` (13-tick) active ray hitting each target at most once per cast. Intersecting enemy beams (crossing or head-on) resolve physically by `power = base_dmg * power_mult`: **Mutual Annihilation** (`|p1 - p2| <= 20%`) cuts both beams at `(cx, cy)` with zero damage behind and detonates both rune payloads at `0.5×`; **Overpower** (`> 20%`) stops the weaker ray and reduces the stronger ray's residual power to `(p_strong - p_weak) * 0.65`, accompanied by GUI `BEAM CLASH!` flash/popup and procedural `SfxKind::BeamClash` DSP audio (`0%` headless overhead).
  - **16-Rune Spell Mana Economy Audit (`src/runes/mod.rs`)**: Deep trigger-segment scaling (`seg 0–1: 1.00×`, `seg 2: 0.78×`, `seg 3: 0.65×`, `seg 4+: 0.55×`) keeps 2–4 rune spam casts untouched while ensuring 16-rune light/Sacrifice spells fit on base `100 MP` (`<= 95 MP` mask cap) and heavy 16-rune Mythic + `Beam` combos pass `valid_rune_mask` and cast reliably under `ManaFont` Overcharge (`160–185 MP`).

- **v3.7.0 84-Rune Mythic Expansion, Upgraded Entity Vision (`v46`) & Seamless `--migrate-v45` (`83/83` Tests, `0` Warnings, `0` `unsafe`)**:
  - **15 Physical Mythic Runes (`69 → 84` Total, `RUNE_VOCAB_SIZE = 85`, `RUNE_ACTION_COUNT = 87`)**:
    - *Delivery (`+1 → 14`) & Modifier (`+1 → 15`)*: `Obelisk` (destructible 65 HP turret auto-firing segment effects every 1.0s), `AstralEcho` (ghostly afterimage replaying the segment after 1.1s with recursion lock).
    - *Elemental & Force (`+3 → 18`)*: `BlackHole` (devours terrain, `TerrainChunk`s, fluids & enemy projectiles to scale Supernova detonation), `Maelstrom` (mobile tornado dynamically mutating into Fire/Storm/Acid tornadoes), `WorldSlash` (0.35s telegraphed 420 px dimensional rift carving solid terrain & triggering `Structural Collapse`).
    - *Arcane & Sustain (`+7 → 21`)*: `Portal` (bidirectional momentum-preserving portal pair with 0.25s anti-pingpong CD), `Rewind` (150-tick zero-alloc ring buffer restoring 65% lost HP on Self or recalling enemies 2.0s back), `Mimic` (replays last enemy spell at -35% mana, masked until enemy casts), `SpiritWalk` (1.8s ethereal phase through solid terrain + exit shockwave/crater), `Domain` (340 px physics-warping field with Wind/Ice/Fire/Lightning/Arcane modes), `Devour` (110° arcane vortex absorbing threats into MP/HP + counter-pulse), `ChronoHaste` (1.55× speed, 2.0× CD & 2× faster rune weaving).
    - *Physical Manipulation (`+3 → 10`)*: `Golem` (autonomous 95 HP Stone/Ice/Metal construct intercepting projectiles & ramming foes), `Architect` (sculpts solid Stone/Ice/Metal walls & bridges with material synergies), `Solidify` (compresses fluids into `TerrainChunk`s or turns `Smoke` into a `ShadowDecoy`).
  - **Upgraded Entity Vision (`CHECKPOINT_VERSION_V2 = 46`, `SCALAR_OBS_DIM = 356`, `FUSED_IN_DIM = 400`, `CRITIC_FUSED_IN_DIM = 418`)**: Priority-sorted `10×10` `FieldEnc` with `team_sign` (`+1` ally / `-1` enemy) and Portal exit coordinates `(ex, ey)`, expanded `LocalGrid Ch5`, `+12` Mythic self-awareness channels (`CORE_SCALAR_DIM: 60 → 72`), exact `Left ↔ Right` mirror symmetry, and `Sensei T2–T4` Mythic combos.
  - **Bit-Exact `--migrate-v45` & Verified Benchmarks**: `--migrate-v45` migrates all 4 agents + 24 HoF policies (`313,405 → 320,164` params/agent) in `0.41s`, preserving `82.5%` immediate `SenseiWR_40` and reaching **`85.0% SenseiWR_40`** (`238.6 / 26.0` dmg, `0.0°` aim err, `43,042 agent_st/s` active) after just 2 minutes of post-migration training.
  - **GUI-Only Mythic Presentation (`0%` Headless Overhead)**: 15 unique SDF rune glyphs (`gid 39..53`), 6 Mythic VFX sub-shaders (`sub 14..19` in `effects.wgsl`), 6 new procedural DSP SFX in `src/render/audio.rs` (`SfxKind::COUNT = 21`), and full 84-rune `Grimoire` & `Play P1` support.

- **v3.6.0 Smart Self/Ally Healing, Guaranteed Multi-Map/Multi-Mode Training & All-Biomes Tournament (`100% v45` Compatible)**:
  - **Smart Anti-Abuse `Rune::Heal` (`4.5s` CD, Full-HP Mask, Non-Exploitable Reward)**: `MageState::heal_cd` ticks down in `step_mages`; `compute_live_action_mask` blocks `Rune::Heal` (and `CAST` with `Heal` in buffer) whenever `heal_cd > 0` or `hp >= max_hp - 8.0`. Real HP restored (`d_healed`, capped at `max_hp`) awards `+d_healed * 0.025 < d_taken * 0.042` (making self-damage farming strictly net-negative) plus `+d_ally_healed * 0.030` for healing teammates in `2v2 Team`; `Sensei T2–T4` weaves `Self -> Heal` / `Self -> Heal -> Duration` below `55%` HP.
  - **Guaranteed 5-Biome × 3-Mode Training & CLI Telemetry (`--mode all`)**: All 16 persistent arenas initialize evenly across all 5 biomes (`env_idx % 5`) and all 3 modes (`50% 1v1 / 25% 2v2 / 25% FFA4`), strictly switching to a new biome plus rotating `TimeOfDay`/`Weather` on every `round_over` (including GUI `TURBO TRAIN`). CLI startup and summary report `Modes Played` and `Biomes Played` percentages, and `train.sh` auto-rebuilds whenever `src/` or `Cargo.toml` is newer than `./target/release/runeforge`.
  - **All-5-Biomes Live Tournament (`All Maps / Lock Map`)**: `LiveTournament` (Semifinals → 3rd Place Match → Grand Final, Bo3/Bo1) draws from a shuffled 5-biome bag with zero consecutive repeats, auto-syncing the active arena biome, top-bar selector, live banner, and bracket cards.
  - **Procedural Rust SFX (`src/render/audio.rs`, GUI-only, `0%` Headless Overhead)**: Pure DSP synthesizer via `rodio` (zero `.wav` assets, silent fallback without audio device, `14`-voice cap, soft `tanh` clipping, `45 ms` throttle) covering elemental casts (`Fire`/`Water`/`Ice`/`Lightning`/`Acid`/`Earth`/`Wind`), combat highlights (`OIL BLAST!`, `COLLAPSE!`, `WALL SLAM!`, `SHIELD BREAK!`, `CRYSTAL SHATTERED!`, `Warp`/`Anchor`, `Heal`/`ManaFont`, `KO!`), slowmo/Stasis pitch-down & lowpass, plus top-bar `SFX / Mute` button and `0..100%` volume slider.
  - **Cinematic `Auto-Director` + Micro-Slowmo `Cinema FX` (`src/render/mod.rs`, GUI-only)**: Spring-damped `Camera2D::update_auto` with close-duel (`< 380 px`), `10–16` rune weave, and active `ArcaneCrystal` zoom-in, smooth zoom-out on leaps/collapses, and `Play P1` player/enemy/cursor framing. `Cinema FX` toggle (`1x`/`2x` only, never `TURBO TRAIN`) triggers `0.25s` micro-slowmo (`0.30x → 1.0x`, `1.8s` CD) on `KO!`, `COLLAPSE!`, `WALL SLAM! >= 18 dmg`, `SHIELD BREAK!`, and `CRYSTAL SHATTERED!`.
  - **`Grimoire` Encyclopedia Tab & `Hall of Deadly Combos` (`src/ui/mod.rs`, `src/runes/mod.rs`, GUI-only)**: Filterable/searchable 69-rune catalog across all 6 categories (MP cost, CD, mechanics, synergy, live `rune_usage_totals` `%`, top session user) paired with a live Top-10 `Hall of Deadly Combos` board.
  - **Physical `Sudden Death` & Central `ArcaneCrystal` (`src/sim/mod.rs`, `src/render/effects.wgsl`, `100% v45` Compatible)**: At `SUDDEN_DEATH_START (90.0s)`, floored biomes erupt with rising physical `Lava` (`MAX_PARTICLES = 16_000`) while `ShatteredSkyIslands` drives inward storm `Wind` from both edges. A once-per-round `ArcaneCrystal` (`85 HP`, `22 px`, `effects.wgsl kind 18u`) spawns at `18.0s` in central air, exposed in `FIELD_ENT_BASE` with exact mirror symmetry; shattering it awards `Overcharge` (`max_mana = 160`, `+45 MP`, `6.0s` regen), `+0.60` PPO reward, 24 `Spark` particles, and `CRYSTAL SHATTERED!`.

- **v3.5.0 True Continuous Fluids + 24-Rune Mega-Expansion (`69` Runes Total, Screen-Space Metaball WGSL Pipeline, Smoke Stealth Vision, `CHECKPOINT_VERSION_V2 = 45`)**:
  - **Continuous PIC/FLIP-Lite Fluids & Gases (`src/sim/fields.rs`, `oil_density`, `smoke_density`)**: Cell-level pressure equalization across 4+ neighbors, overflow upward lift (incompressibility), per-fluid velocity cohesion, and distinct rheology for **`Water`** (fast pooling), **`Acid`** (terrain corrosion), **`Lava`** (viscous magma that solidifies on contact with `Water` into `Material::Stone` + `Steam`), **`Oil`** (heavy tar slowing movement/jumps `0.48× / 0.60×` with **chain fire detonation** on sparks/flame/lightning), and buoyant **`Smoke`** (wind-swept stealth cloud).
  - **Screen-Space Metaball Fluid Pipeline (`src/render/fluid_resolve.wgsl`, `0%` Headless Overhead)**: Additive Gaussian splats (`fluid_tex_a` for `Water/Acid/Lava/Oil`, `fluid_tex_b` for `Smoke/Steam/Fire_glow/Foam`, `Rgba16Float`) resolved via smooth iso-surface thresholding (`smoothstep(0.36, 0.50)`), 2D finite-difference surface normals, glossy specular meniscus, boiling magma HDR glow into Dual-Kawase Bloom, and layered volumetric smoke clouds.
  - **24 Physical New Runes (`45 → 69` Total) & Sensei `T2–T4` Combos**:
    - *Delivery (`+5`)*: `Meteor` (sky barrage over walls), `Tether` (elastic harpoon conducting `Lightning` & `Fire`), `Nova` (360° shockwave), `Boomerang` (outbound + hover + curved return with `Gather`), `Prism` (crystal node splitting incoming `Beam`s into 3 refracted beams).
    - *Modifiers (`+5`) & Trigger (`+1`)*: `Sticky` (attaches bomb/effect to moving mage/chunk), `Proximity` (`<= 55 px` fuse), `Phase` (pierces solid terrain at `0.75×` dmg), `Cluster` (`4` falling sub-munitions), `Sacrifice` (`-15 HP` ignoring Shield for `-45%` mana & `+35%` power, masked at `hp <= 30`), `OnShieldBreak` (counters `Shield`/`BarrierDome`/`Reflect`).
    - *Elemental & Force (`+5`)*: `Oil`, `Smoke` (real RL stealth: occludes enemy `LOS = 0` & masks `LocalGrid Ch7` when `smoke_density >= 2`), `Magnet` (pulls metallic chunks & lightning arcs), `Quake` (ground-hugging tremor up to `340 px`), `FrostSpike` (grows destructible `Ice`/`Stone` spikes).
    - *Arcane & Control (`+5`)*: `Dispel` (strips enemy `BarrierDome`, `ManaFont`, `Zone`, `RuneTrap`, `GravityWell`, `Stasis`, `Prism`, `Decoy`, `Shield`, `Overcharge`), `Stasis` (`4×` chrono slowdown dome), `Jinx` (forces enemy `CLEAR` + `0.70s` weave lock), `Decoy` (mimics mage in enemy obs until hit), `Anchor` (spatial recall mark with `0.15s` i-frames).
    - *Manipulation (`+3`)*: `Levitator` (anti-gravity lift field), `Pulverize` (shatters `TerrainChunk`s into `18` `Debris` shards or compresses `>= 15` particles into a chunk), `Multiply` (doubles local particles up to `+80` cap).
  - **Verified `v3.5.0` Performance & Convergence**: `Elemental_Stress = 160.73 ms` (`18,665 steps/s`, faster than `v3.4.0`), `39,776 agent_st/s` active `--train` throughput, `27/69` active runes and `T1 → T3` promotion in 3 minutes, exact `Left ↔ Right` symmetry, and `72/72` tests passing (`0` warnings, zero `unsafe`).

- **v3.4.0 Arcane Upgrade & Full Engine Optimization (`MaxRunes = 16`, 45th Rune `ManaFont`, Ornate SDF Staff/Glyphs, `49.2k` / Peak `60.6k agent_st/s`, `2.22×` Rollout Bench Speedup)**:
  - **Ornate SDF Arcane Staff & Procedural Rune Glyphs (`effects.wgsl`)**: Multi-element carved SDF staff with golden/metallic claws, levitating faceted element-colored crystal, shaft rune notches, live energy weave tether to orbiting buffer runes, escalating charge mandala rings at `4+ / 8+ / 12+` runes, and 15 crisp SDF rune glyphs across orbital buffers, `RuneTrap`s, and cast mandalas (`0%` headless `--train` overhead).
  - **Extended `MaxRunes = 16` & 45th Rune `ManaFont` (`CHECKPOINT_VERSION_V2 = 44`, `PRIV_CRITIC_DIM = 18`)**: Smooth `4 → 8 → 12 → 16` Sensei curriculum ladder with compact 64-dim `RuneBufSeq` (`4×8` tail + `MaxPool(16) + MeanPool(16)` preserving `FUSED_IN_DIM = 388`), dynamic mana cap (`cost <= max_mana * 0.95`), `0.85×` trigger-depth cost scaling from segment 3+, and `ManaFont` (`Self` Overcharge up to `185+ Max MP` with `+22 MP/s` + anti-spam lockout vs positioned `Ley-Line` `+55 Max MP` / `+26 MP/s` risk/reward field zone).
  - **Horizon-Verified 10-Experiment Engine Optimization Sprint ([OPTIMIZATION_v34_REPORT.md](OPTIMIZATION_v34_REPORT.md))**: Zero-alloc `PpoScratch`/`PolGatherScratch`, sparse `active_fidxs` + L1 row-pipelined `ElementalFields`, `wide::f32x8` kernels (`AdamW`, `RMSNorm`, `SwiGLU`, `minGRU`, `m <= 16` direct GEMM microkernel), `Accum::Replace` `gw` GEMMs, per-arena shared `GlobalGrid` caching, and floor-free `local_cell_xy` — cutting `--train` 150-upd elapsed time `-19.8%` (`78.73s → 63.10s`, `+28.1%` active `agent_st/s`), `PPO_Update_v2` `-20.6%` (`348.35 → 276.51 ms`), and `Parallel_Rollout_Bo3` **`2.22×` faster** (`144.40 → 64.94 ms`) while passing **100% Differential Golden-Trace Parity** and achieving `T1 → T4 Grandmaster` (`47.5% SenseiWR_40`, `T4 50%`, `AvgSpellLen 6.56`, `32/45` active runes) in just 5 minutes (`723` updates).

- **v3.3.0 Deep RL Brain Architecture Overhaul (`67.5% SenseiWR_40`, `0.0°` Aim Error, `T1→T4` Auto-Ladder, `19/44` Active Runes)**:
  - **Structured Egocentric Vision (`305K` params, `CHECKPOINT_VERSION_V2 = 43`)**: `2×2` stride-2 `SpatialConv` with symmetric `(Top, Bot, Left, Right Max + GlobalAvg)` pooling (`LocalGrid 9×12×16` + `GlobalGrid 6×8×16`), permutation-invariant DeepSets entity encoders (`8` projectiles, `4` field chunks, `3` opponents), ordered positional `RuneBufSeq`, Pre/Post-`RMSNorm SwiGLU(128→192→128)` ResBlock, and 2-layer stacked residual `minGRU(128)` (`T-BPTT = 32`).
  - **Autoregressive Discrete Polar Aim (`21×5` Relative + `16×5` Free-Ego)**: Conditioned on `aim_ctx + aim_rune_emb[rune_act]`, eliminating v3.2.1's `45.8°–58.8°` Cartesian aiming failure down to **`0.0°` mean angular error** (`119.6 / 52.9` damage dealt vs taken, exact `Left ↔ Right` symmetry).
  - **Decoupled Asymmetric Privileged Critic & Auxiliary Predictive Head**: Independent `CriticNet` consuming `PRIV_CRITIC_DIM = 16` ground-truth combat channels into an `HL-Gauss` `31`-bin value distribution (`[-4.2, +4.2]`), paired with a 5-dim next-step opponent kinematics/impact predictor (`head_aux`).
  - **Auto Sensei Ladder, Conditional Rune Entropy & GUI Parity**: Automatic `T1 → T2 → T3 → T4` progression (`75%` split-spawn gate) with `4 → 6 → 8` rune unlocking, `add_conditional_entropy_grad` over `[3..47)` excluding `CLEAR (2)`, once-per-round novelty (`round_rune_counts`) + progressive repeated-`CLEAR` spam penalty (`round_clear_counts`), decaying post-BC KL anchor (`T2–T4` BC warmup), and `ACTION_REPEAT = 4` `act_eval` GUI cadence (`cached_ai_inputs`).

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

## Complete 84-Rune Specification

Grammar: `[Delivery] -> [Modifiers*] -> [Effect+ | Manipulation+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+ | Manipulation+])*` (`2–16` runes, `RUNE_ACTION_COUNT = 87`)

| Category | Count | Runes |
| :--- | :---: | :--- |
| **1. Delivery** | 14 | `Self`, `Touch`, `Bolt`, `Beam`, `Orb`, `Zone`, `Orbit`, `RuneTrap`, `Meteor`, `Tether`, `Nova`, `Boomerang`, `Prism`, `Obelisk` |
| **2. Triggers** | 6 | `OnHit`, `OnExpire`, `Delay`, `Pulse`, `Chain`, `OnShieldBreak` |
| **3. Modifiers** | 15 | `Amplify`, `Aoe`, `Split`, `Accelerate`, `Homing`, `Bounce`, `Pierce`, `HeavyArc`, `Duration`, `Sticky`, `Proximity`, `Phase`, `Cluster`, `Sacrifice`, `AstralEcho` |
| **4. Elemental & Force** | 18 | `Fire`, `Water`, `Ice`, `Lightning`, `Earth`, `Wind`, `GravityWell`, `Acid`, `Shatter`, `ForcePush`, `Oil`, `Smoke`, `Magnet`, `Quake`, `FrostSpike`, `BlackHole`, `Maelstrom`, `WorldSlash` |
| **5. Arcane & Sustain** | 21 | `Heal`, `Siphon`, `Shield`, `Reflect`, `Cleanse`, `Warp`, `Swap`, `ManaDrain`, `ManaFont`, `Dispel`, `Stasis`, `Jinx`, `Decoy`, `Anchor`, `Portal`, `Rewind`, `Mimic`, `SpiritWalk`, `Domain`, `Devour`, `ChronoHaste` |
| **6. Physical Manipulation** | 10 | `Gather`, `Hurl`, `Transmute`, `Redirect`, `Levitator`, `Pulverize`, `Multiply`, `Golem`, `Architect`, `Solidify` |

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
./target/release/runeforge --migrate-v45 models/autosave_latest.rfv2 models/legend_v370_migrated.rfv2
./target/release/runeforge --migrate-v44 models/legend_v341_82d.rfv2 models/legend_v350_migrated.rfv2

# Run all 83 unit, Golden-Trace & GPU WGSL validation tests
RUSTFLAGS="-C target-cpu=native" cargo test --release

# Build with native AVX2/FMA/AVX-512 optimizations & run benchmarks
./scripts/build_native.sh
```

See **[OPTIMIZATION_v34_REPORT.md](OPTIMIZATION_v34_REPORT.md)** for the `v3.4.0` optimization sprint (`Opt-Exp 0..10`) & Golden-Trace parity report, **[RL_ARCHITECTURE_RESEARCH.md](RL_ARCHITECTURE_RESEARCH.md)** for the `v3.3.0` (`Exp 0–9y`) Deep RL architecture R&D report, **[AGENTS.md](AGENTS.md)** for contributor & agent invariants / optimization schemas, **[RESEARCH_EXPERIMENTS.md](RESEARCH_EXPERIMENTS.md)** for the `v2.2.0` throughput R&D report, and **[BENCHMARKS.md](BENCHMARKS.md)** for hardware & compiler benchmark tables.

## License
MIT License — see [LICENSE](LICENSE).
