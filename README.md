# RuneForge

**RuneForge** is a high-performance 2D Deep RL mage combat arena written in 100% stable Rust, combining dual-hand elemental physics (*ElementaRL*-inspired cursor inertia, reactive flight, mid-air spell clashing) with a 40-rune sequential spellcrafting system (*Noita / Ars Nouveau / Magicka*).

## Highlights
- **3200 × 1600 Destructible Arena** with 3-layer elemental physics (800×400 destructible material grid, Eulerian wind/temperature/fluid/conductivity fields, rigid-body mages & boulders).
- **40 Sequential Runes & Dual-Hand Casting**: Main Hand (Slots 1–2) + Off Hand (Slots 3–4, `Converge` / `Guard`), **Dual-Cast Weaving**, and **Mid-Air Spell Clashing**.
- **Multi-Agent Deep RL**: 4-Mage FFA / 2v2 / 1v1 **PPO + GRU** with factorized dual-hand action space, strict Action Masking, Sensei Dojo pre-training, and PBT Grimoire Evolution.
- **Custom `wgpu` WGSL Rendering**: 2D shadowed lighting, dual counter-rotating runic mandalas, distortion pass, and Dual-Kawase HDR bloom.

## Building & Running
```bash
cargo build --release
cargo run --release
cargo run --release -- --bench --runs 5
cargo test --release
```

## License
MIT License — see [LICENSE](LICENSE).
