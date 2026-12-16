use rodio::{buffer::SamplesBuffer, OutputStream, OutputStreamHandle, Sink};
use std::f32::consts::TAU;
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: u32 = 44_100;
const MAX_VOICES: usize = 14;
const THROTTLE_MS: u64 = 45;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum SfxKind {
    Fire = 0,
    Water = 1,
    Ice = 2,
    Lightning = 3,
    Acid = 4,
    Earth = 5,
    Wind = 6,
    OilBlast = 7,
    ChunkBreak = 8,
    WallSlam = 9,
    ShieldBreak = 10,
    Warp = 11,
    Heal = 12,
    Ko = 13,
    CrystalShatter = 14,
    BlackHole = 15,
    WorldSlash = 16,
    PortalRewind = 17,
    GolemConstruct = 18,
    Devour = 19,
    Domain = 20,
    BeamClash = 21,
    RuneWeave = 22,
    RunePop = 23,
    SpellClear = 24,
    HealMajor = 25,
    Briar = 26,
    SoulLink = 27,
    NullField = 28,
    Catalyst = 29,
    TeslaArc = 30,
    StormCloud = 31,
    CastRelease = 32,
}

impl SfxKind {
    pub const COUNT: usize = 33;
    pub const ALL: [SfxKind; Self::COUNT] = [
        SfxKind::Fire,
        SfxKind::Water,
        SfxKind::Ice,
        SfxKind::Lightning,
        SfxKind::Acid,
        SfxKind::Earth,
        SfxKind::Wind,
        SfxKind::OilBlast,
        SfxKind::ChunkBreak,
        SfxKind::WallSlam,
        SfxKind::ShieldBreak,
        SfxKind::Warp,
        SfxKind::Heal,
        SfxKind::Ko,
        SfxKind::CrystalShatter,
        SfxKind::BlackHole,
        SfxKind::WorldSlash,
        SfxKind::PortalRewind,
        SfxKind::GolemConstruct,
        SfxKind::Devour,
        SfxKind::Domain,
        SfxKind::BeamClash,
        SfxKind::RuneWeave,
        SfxKind::RunePop,
        SfxKind::SpellClear,
        SfxKind::HealMajor,
        SfxKind::Briar,
        SfxKind::SoulLink,
        SfxKind::NullField,
        SfxKind::Catalyst,
        SfxKind::TeslaArc,
        SfxKind::StormCloud,
        SfxKind::CastRelease,
    ];
}

#[inline]
fn next_noise(state: &mut u64) -> f32 {
    // Fast deterministic xorshift64* white noise in [-1, 1]
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

/// Pure procedural DSP synthesizer (zero external WAV assets, safe in headless tests).
/// Returns mono f32 samples at 44.1 kHz, strictly finite and soft-clipped within [-1.0, 1.0].
pub fn synthesize_sfx(kind: SfxKind, pitch_scale: f32) -> Vec<f32> {
    let pitch = pitch_scale.clamp(0.42, 2.45);
    let dur_s = match kind {
        SfxKind::Fire => 0.24,
        SfxKind::Water => 0.22,
        SfxKind::Ice => 0.20,
        SfxKind::Lightning => 0.19,
        SfxKind::Acid => 0.26,
        SfxKind::Earth => 0.28,
        SfxKind::Wind => 0.30,
        SfxKind::OilBlast => 0.48,
        SfxKind::ChunkBreak => 0.32,
        SfxKind::WallSlam => 0.28,
        SfxKind::ShieldBreak => 0.34,
        SfxKind::Warp => 0.26,
        SfxKind::Heal => 0.36,
        SfxKind::Ko => 0.62,
        SfxKind::CrystalShatter => 0.44,
        SfxKind::BlackHole => 0.52,
        SfxKind::WorldSlash => 0.34,
        SfxKind::PortalRewind => 0.38,
        SfxKind::GolemConstruct => 0.40,
        SfxKind::Devour => 0.36,
        SfxKind::Domain => 0.56,
        SfxKind::BeamClash => 0.42,
        SfxKind::RuneWeave => 0.095,
        SfxKind::RunePop => 0.11,
        SfxKind::SpellClear => 0.18,
        SfxKind::HealMajor => 0.52,
        SfxKind::Briar => 0.30,
        SfxKind::SoulLink => 0.36,
        SfxKind::NullField => 0.44,
        SfxKind::Catalyst => 0.38,
        SfxKind::TeslaArc => 0.26,
        SfxKind::StormCloud => 0.48,
        SfxKind::CastRelease => 0.20,
    } / pitch.min(1.0).max(0.55);

    let n = ((dur_s * SAMPLE_RATE as f32) as usize).clamp(512, 44_100);
    let mut out = Vec::with_capacity(n);
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((kind as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut lp = 0.0_f32;
    let mut lp2 = 0.0_f32;
    let mut phase = 0.0_f32;
    let mut phase2 = 0.0_f32;
    let dt = 1.0 / (SAMPLE_RATE as f32);

    // Slowmo / Stasis dulls high frequencies automatically
    let slowmo_alpha = if pitch < 0.96 { (0.14 + 0.45 * pitch).clamp(0.18, 0.95) } else { 0.95 };

    for i in 0..n {
        let t = i as f32 * dt;
        let u = (i as f32) / (n as f32);
        let noise = next_noise(&mut rng_state);

        let raw = match kind {
            SfxKind::Fire => {
                // Crackling whoosh + warm low roar
                let env = (u * 14.0).min(1.0) * (-u * 4.5).exp();
                lp += (noise - lp) * (0.12 * pitch).clamp(0.03, 0.35);
                let crackle = if noise.abs() > 0.88 { noise * 0.65 } else { 0.0 };
                phase += TAU * (110.0 * pitch * (1.0 - 0.35 * u)) * dt;
                (lp * 1.15 + crackle + phase.sin() * 0.22) * env * 0.72
            }
            SfxKind::Water => {
                // Bubbly splash + sweeping bandpass noise
                let env = (u * 18.0).min(1.0) * (-u * 5.2).exp();
                let f_bub = (320.0 + 480.0 * (u * 9.0).sin().abs()) * pitch;
                phase += TAU * f_bub * dt;
                lp += (noise - lp) * (0.24 * pitch).clamp(0.05, 0.50);
                (phase.sin() * 0.38 + (noise - lp) * 0.32 + lp * 0.30) * env * 0.62
            }
            SfxKind::Ice => {
                // Crisp crystalline chime + frosty crack
                let env = (u * 35.0).min(1.0) * (-u * 6.5).exp();
                phase += TAU * (1480.0 * pitch) * dt;
                phase2 += TAU * (2220.0 * pitch) * dt;
                let hp = noise - lp;
                lp += (noise - lp) * 0.35;
                (phase.sin() * 0.42 + phase2.sin() * 0.32 + hp * 0.35) * env * 0.60
            }
            SfxKind::Lightning => {
                // Sharp electric snap + sawtooth buzz
                let env = (u * 50.0).min(1.0) * (-u * 7.8).exp();
                let freq = (920.0 * (1.0 - 0.65 * u) + 120.0 * (u * 38.0).sin()) * pitch;
                phase += TAU * freq * dt;
                let saw = ((phase / TAU).fract() * 2.0 - 1.0) * 0.45;
                let snap = if u < 0.08 { noise * 0.95 } else { noise * 0.38 };
                (saw + snap) * env * 0.72
            }
            SfxKind::Acid => {
                // Sizzling high-pass hiss + bubbling low tone
                let env = (u * 16.0).min(1.0) * (-u * 4.2).exp();
                lp += (noise - lp) * 0.20;
                let hiss = noise - lp;
                phase += TAU * ((240.0 + 90.0 * (u * 14.0).sin()) * pitch) * dt;
                (hiss * 0.58 + phase.sin() * 0.22) * env * 0.58
            }
            SfxKind::Earth => {
                // Heavy stone thud + sub rumble
                let env = (u * 40.0).min(1.0) * (-u * 5.5).exp();
                let f = (135.0 * (1.0 - 0.65 * u)).max(36.0) * pitch;
                phase += TAU * f * dt;
                lp += (noise - lp) * (0.08 * pitch).clamp(0.02, 0.22);
                (phase.sin() * 0.72 + lp * 0.85) * env * 0.85
            }
            SfxKind::Wind => {
                // Sweeping airy gust
                let env = (u * 6.0).min(1.0) * (1.0 - u).powf(1.3);
                let cut = (0.06 + 0.18 * (u * std::f32::consts::PI).sin()) * pitch;
                lp += (noise - lp) * cut.clamp(0.02, 0.40);
                lp2 += (lp - lp2) * (cut * 0.5).clamp(0.01, 0.25);
                ((lp - lp2) * 1.9 + lp2 * 0.45) * env * 0.68
            }
            SfxKind::OilBlast => {
                // Massive low-frequency detonation + roaring fire tail
                let env = (u * 60.0).min(1.0) * (-u * 3.4).exp();
                let sub_f = (95.0 * (-u * 3.0).exp() + 28.0) * pitch;
                phase += TAU * sub_f * dt;
                lp += (noise - lp) * (0.10 * pitch).clamp(0.02, 0.25);
                let punch = if u < 0.06 { noise * 0.8 } else { 0.0 };
                (phase.sin() * 0.85 + lp * 1.15 + punch) * env * 0.95
            }
            SfxKind::ChunkBreak => {
                // Rocky fracture crunch + tumbling debris clicks
                let env = (u * 45.0).min(1.0) * (-u * 5.2).exp();
                lp += (noise - lp) * (0.14 * pitch).clamp(0.03, 0.30);
                let pebbles = if (t * 48.0).sin() > 0.75 { noise * 0.55 } else { 0.0 };
                phase += TAU * (160.0 * (1.0 - 0.5 * u) * pitch) * dt;
                (phase.sin() * 0.45 + lp * 0.90 + pebbles) * env * 0.82
            }
            SfxKind::WallSlam => {
                // Deep bass impact
                let env = (u * 70.0).min(1.0) * (-u * 6.4).exp();
                let f = (120.0 * (-u * 4.5).exp() + 34.0) * pitch;
                phase += TAU * f * dt;
                lp += (noise - lp) * 0.07;
                (phase.sin() * 0.92 + lp * 0.70) * env * 0.92
            }
            SfxKind::ShieldBreak => {
                // Crystalline glass-shield shatter arpeggio + sparkle
                let env = (u * 55.0).min(1.0) * (-u * 4.8).exp();
                phase += TAU * (1180.0 * pitch) * dt;
                phase2 += TAU * (1770.0 * (1.0 - 0.22 * u) * pitch) * dt;
                let hp = noise - lp;
                lp += (noise - lp) * 0.28;
                (phase.sin() * 0.38 + phase2.sin() * 0.34 + hp * 0.46) * env * 0.78
            }
            SfxKind::Warp => {
                // Spatial upward-downward phase whoosh
                let env = (u * 12.0).min(1.0) * (1.0 - u).powf(1.2);
                let f = (220.0 + 760.0 * (u * std::f32::consts::PI).sin()) * pitch;
                phase += TAU * f * dt;
                phase2 += TAU * (f * 1.5) * dt;
                (phase.sin() * 0.48 + phase2.sin() * 0.22 + noise * 0.12) * env * 0.62
            }
            SfxKind::Heal => {
                // Harmonic warm bell chord (C5 -> E5 -> G5)
                let env = (u * 20.0).min(1.0) * (-u * 4.2).exp();
                phase += TAU * (523.25 * pitch) * dt;
                phase2 += TAU * (659.25 * pitch) * dt;
                let h3 = (t * TAU * 783.99 * pitch).sin();
                (phase.sin() * 0.42 + phase2.sin() * 0.32 + h3 * 0.24) * env * 0.62
            }
            SfxKind::HealMajor => {
                // Rich stacked-Heal harmonic arpeggiated chord (C5 + E5 + G5 + B5 + D6)
                let env = (u * 18.0).min(1.0) * (-u * 3.1).exp();
                phase += TAU * (523.25 * pitch) * dt;
                phase2 += TAU * (659.25 * pitch) * dt;
                let h3 = (t * TAU * 783.99 * pitch).sin() * ((u - 0.05).max(0.0) * 16.0).min(1.0);
                let h4 = (t * TAU * 987.77 * pitch).sin() * ((u - 0.12).max(0.0) * 14.0).min(1.0);
                let h5 = (t * TAU * 1174.66 * pitch).sin() * ((u - 0.20).max(0.0) * 12.0).min(1.0);
                (phase.sin() * 0.32 + phase2.sin() * 0.25 + h3 * 0.22 + h4 * 0.16 + h5 * 0.14) * env * 0.70
            }
            SfxKind::Ko => {
                // Dramatic low arcane gong with shimmering overtones
                let env = (u * 40.0).min(1.0) * (-u * 2.8).exp();
                phase += TAU * (98.0 * pitch) * dt;
                phase2 += TAU * (147.0 * pitch) * dt;
                let h3 = (t * TAU * 294.0 * pitch).sin() * (-u * 5.0).exp();
                let h4 = (t * TAU * 441.0 * pitch).sin() * (-u * 6.5).exp();
                (phase.sin() * 0.62 + phase2.sin() * 0.36 + h3 * 0.25 + h4 * 0.16) * env * 0.90
            }
            SfxKind::CrystalShatter => {
                // Resonant crystal chord explosion + sparkle
                let env = (u * 60.0).min(1.0) * (-u * 3.8).exp();
                phase += TAU * (880.0 * pitch) * dt;
                phase2 += TAU * (1318.5 * pitch) * dt;
                let sub = (t * TAU * 165.0 * pitch).sin() * (-u * 5.0).exp();
                let hp = noise - lp;
                lp += (noise - lp) * 0.22;
                (phase.sin() * 0.36 + phase2.sin() * 0.30 + sub * 0.45 + hp * 0.38) * env * 0.82
            }
            SfxKind::BlackHole => {
                // Deep gravitational sub-bass hum + downward implosion sweep
                let env = (u * 14.0).min(1.0) * (-u * 3.4).exp();
                let freq = (74.0 - 38.0 * u) * pitch;
                phase += TAU * freq * dt;
                phase2 += TAU * (freq * 2.0) * dt;
                let wobble = (t * TAU * 14.0).sin() * 0.35 + 0.65;
                lp += (noise - lp) * 0.08;
                (phase.sin() * 0.70 * wobble + phase2.sin() * 0.22 + lp * 0.20) * env * 0.90
            }
            SfxKind::WorldSlash => {
                // Razor-sharp metallic dimensional cleave
                let env = (u * 80.0).min(1.0) * (-u * 6.5).exp();
                let sweep = (2300.0 - 1800.0 * u) * pitch;
                phase += TAU * sweep * dt;
                phase2 += TAU * (sweep * 1.498) * dt;
                let hp = noise - lp;
                lp += (noise - lp) * 0.35;
                (phase.sin() * 0.44 + phase2.sin() * 0.24 + hp * 0.42) * env * 0.85
            }
            SfxKind::PortalRewind => {
                // Harmonic temporal shimmer / phase-shifted arpeggio
                let env = (u * 12.0).min(1.0) * (-u * 3.8).exp();
                let f1 = (520.0 + 440.0 * (u * TAU).sin()) * pitch;
                phase += TAU * f1 * dt;
                phase2 += TAU * (f1 * 1.5) * dt;
                (phase.sin() * 0.45 + phase2.sin() * 0.35) * env * 0.82
            }
            SfxKind::GolemConstruct => {
                // Heavy resonant stone/crystal construction rumble
                let env = (u * 35.0).min(1.0) * (-u * 4.5).exp();
                phase += TAU * ((104.0 - 48.0 * u) * pitch) * dt;
                lp += (noise - lp) * 0.14;
                (phase.sin() * 0.65 + lp * 0.45) * env * 0.88
            }
            SfxKind::Devour => {
                // Reverse-envelope vacuum suction whoosh
                let env = (u * u) * (1.0 - (u - 0.85).max(0.0) * 6.0).max(0.0);
                let sweep = (180.0 + 720.0 * u) * pitch;
                phase += TAU * sweep * dt;
                lp += (noise - lp) * 0.24;
                (phase.sin() * 0.42 + lp * 0.45) * env * 0.85
            }
            SfxKind::Domain => {
                // Grand resonant low-chord + crystalline overtone
                let env = (u * 16.0).min(1.0) * (-u * 2.8).exp();
                let root = 130.8 * pitch;
                phase += TAU * root * dt;
                phase2 += TAU * (root * 1.5) * dt;
                let oct = (t * TAU * root * 2.0).sin() * 0.20 + (t * TAU * root * 3.0).sin() * 0.14;
                (phase.sin() * 0.42 + phase2.sin() * 0.28 + oct) * env * 0.88
            }
            SfxKind::BeamClash => {
                // Resonant electric-arcane impact: sharp sub-punch + metallic FM crackle + ring
                let env = (u * 45.0).min(1.0) * (-u * 4.2).exp();
                let sub_freq = (240.0 * (-u * 5.0).exp() + 72.0) * pitch;
                let arc_freq = (620.0 + 420.0 * (u * 22.0).sin()) * pitch;
                phase += TAU * sub_freq * dt;
                phase2 += TAU * arc_freq * dt;
                let crackle = (phase2 * 2.1 + noise * 0.85).sin() * 0.34;
                let ring = (t * TAU * 980.0 * pitch).sin() * 0.18 * (-u * 6.5).exp();
                lp += (noise - lp) * 0.32;
                (phase.sin() * 0.52 + crackle + ring + lp * 0.24) * env * 0.96
            }
            SfxKind::RuneWeave => {
                // Soft crystalline chime rising smoothly along pentatonic scale with buffer length 1..16
                let env = (u * 38.0).min(1.0) * (-u * 7.2).exp();
                let base_f = 523.25 * pitch;
                phase += TAU * base_f * dt;
                phase2 += TAU * (base_f * 2.0) * dt;
                let shimmer = (t * TAU * base_f * 3.0).sin() * 0.12 * (-u * 10.0).exp();
                (phase.sin() * 0.52 + phase2.sin() * 0.24 + shimmer) * env * 0.44
            }
            SfxKind::RunePop => {
                // Short descending crystalline reverse-chime
                let env = (u * 30.0).min(1.0) * (-u * 6.4).exp();
                let freq = (780.0 * (1.0 - 0.38 * u)) * pitch;
                phase += TAU * freq * dt;
                phase2 += TAU * (freq * 1.5) * dt;
                (phase.sin() * 0.48 + phase2.sin() * 0.20 + noise * 0.06) * env * 0.46
            }
            SfxKind::SpellClear => {
                // v4.6.0 Distinct crystalline crack transient + rapid downward energy collapse
                let env = (u * 48.0).min(1.0) * (-u * 5.2).exp();
                let crack_env = (-u * 28.0).exp();
                let hp = noise - lp;
                lp += (noise - lp) * 0.24;
                let f = (1180.0 * (-u * 3.8).exp() + 190.0) * pitch;
                phase += TAU * f * dt;
                phase2 += TAU * (f * 1.414) * dt;
                let crack = (hp * 0.65 + (t * TAU * 2350.0 * pitch).sin() * 0.35) * crack_env;
                let collapse = (phase.sin() * 0.34 + phase2.sin() * 0.20 + hp * 0.28) * env;
                (crack * 0.65 + collapse * 0.72) * 0.62
            }
            SfxKind::Briar => {
                // Organic vine rustle + thorny snap
                let env = (u * 26.0).min(1.0) * (-u * 4.4).exp();
                let hp = noise - lp;
                lp += (noise - lp) * 0.18;
                let f = (195.0 + 140.0 * (-u * 6.0).exp()) * pitch;
                phase += TAU * f * dt;
                let snap = (t * TAU * 860.0 * pitch).sin() * (-u * 14.0).exp() * 0.28;
                (hp * 0.46 + phase.sin() * 0.34 + snap) * env * 0.72
            }
            SfxKind::SoulLink => {
                // Ethereal dual-harmonic resonance chord
                let env = (u * 18.0).min(1.0) * (-u * 3.4).exp();
                let f1 = 330.0 * pitch;
                let f2 = 495.0 * pitch;
                phase += TAU * f1 * dt;
                phase2 += TAU * f2 * dt;
                let vib = 1.0 + 0.08 * (t * TAU * 7.0).sin();
                (phase.sin() * 0.42 + phase2.sin() * 0.34 * vib) * env * 0.74
            }
            SfxKind::NullField => {
                // Anti-magic vacuum drop + silvery silence shimmer
                let env = (u * 22.0).min(1.0) * (-u * 3.2).exp();
                let f = (420.0 * (-u * 3.6).exp() + 68.0) * pitch;
                phase += TAU * f * dt;
                phase2 += TAU * (1120.0 * pitch) * dt;
                (phase.sin() * 0.55 + phase2.sin() * 0.16 * (-u * 5.0).exp()) * env * 0.80
            }
            SfxKind::Catalyst => {
                // Sharp crystalline snap into thermobaric shockwave punch
                let env = (u * 55.0).min(1.0) * (-u * 4.0).exp();
                let sub = (280.0 * (-u * 6.0).exp() + 58.0) * pitch;
                phase += TAU * sub * dt;
                phase2 += TAU * (1040.0 * (1.0 - 0.5 * u) * pitch) * dt;
                lp += (noise - lp) * 0.25;
                (phase.sin() * 0.58 + phase2.sin() * 0.26 * (-u * 9.0).exp() + lp * 0.32) * env * 0.92
            }
            SfxKind::TeslaArc => {
                // High-voltage Tesla coil crackle & whip
                let env = (u * 60.0).min(1.0) * (-u * 5.2).exp();
                let f = (780.0 + 520.0 * (u * 28.0).sin()) * pitch;
                phase += TAU * f * dt;
                let buzz = (phase * 1.9 + noise * 0.95).sin() * 0.45;
                (buzz + noise * 0.25) * env * 0.84
            }
            SfxKind::StormCloud => {
                // Deep thunder roll + electric rain sizzle
                let env = (u * 14.0).min(1.0) * (-u * 2.5).exp();
                let f = (96.0 * (-u * 2.4).exp() + 44.0) * pitch;
                phase += TAU * f * dt;
                lp += (noise - lp) * 0.10;
                (phase.sin() * 0.50 + lp * 0.58) * env * 0.88
            }
            SfxKind::CastRelease => {
                // v4.6.0 Tactile arcane release punch + airy whoosh (scales deeper for 6+ runes / T3-T4)
                let env = (u * 60.0).min(1.0) * (-u * 7.0).exp();
                let sub_f = (210.0 * (-u * 8.5).exp() + 62.0) * pitch;
                phase += TAU * sub_f * dt;
                let hp = noise - lp;
                lp += (noise - lp) * 0.30;
                let chime = (t * TAU * 640.0 * pitch).sin() * (-u * 12.0).exp() * 0.22;
                (phase.sin() * 0.62 + hp * 0.28 + chime) * env * 0.74
            }
        };

        // Slowmo lowpass softening + tanh soft clipping for distortion-free polyphony
        lp2 += (raw - lp2) * slowmo_alpha;
        let sample = if pitch < 0.96 { lp2 } else { raw };
        let clipped = (sample * 1.1).tanh().clamp(-1.0, 1.0);
        out.push(if clipped.is_finite() { clipped } else { 0.0 });
    }
    out
}

pub struct AudioEngine {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    sinks: Vec<Sink>,
    last_played: [Instant; SfxKind::COUNT],
    pub muted: bool,
    pub volume: f32,
}

impl AudioEngine {
    /// Initializes GUI audio safely. Never panics if no audio device is present.
    pub fn try_new() -> Self {
        let (stream, handle) = match OutputStream::try_default() {
            Ok((s, h)) => (Some(s), Some(h)),
            Err(_) => (None, None),
        };
        let past = Instant::now() - Duration::from_secs(10);
        Self {
            _stream: stream,
            handle,
            sinks: Vec::with_capacity(MAX_VOICES),
            last_played: [past; SfxKind::COUNT],
            muted: false,
            volume: 0.60,
        }
    }

    pub fn play(&mut self, kind: SfxKind, slowmo_scale: f32) {
        self.play_scaled(kind, slowmo_scale, 1.0);
    }

    pub fn play_scaled(&mut self, kind: SfxKind, pitch_scale: f32, gain: f32) {
        if self.muted || self.volume <= 0.001 {
            return;
        }
        let Some(ref handle) = self.handle else {
            return;
        };
        let now = Instant::now();
        let idx = kind as usize;
        let throttle = match kind {
            SfxKind::RuneWeave | SfxKind::RunePop => 26,
            _ => THROTTLE_MS,
        };
        if now.duration_since(self.last_played[idx]) < Duration::from_millis(throttle) {
            return;
        }
        self.sinks.retain(|s| !s.empty());
        if self.sinks.len() >= MAX_VOICES {
            return;
        }
        if let Ok(sink) = Sink::try_new(handle) {
            let samples = synthesize_sfx(kind, pitch_scale);
            sink.set_volume((self.volume * gain).clamp(0.0, 1.0));
            sink.append(SamplesBuffer::new(1, SAMPLE_RATE, samples));
            self.sinks.push(sink);
            self.last_played[idx] = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_procedural_audio_synth_buffers_finite_and_headless_safe() {
        for &kind in &SfxKind::ALL {
            for &pitch in &[0.55_f32, 1.0_f32, 2.0_f32] {
                let buf = synthesize_sfx(kind, pitch);
                assert!(!buf.is_empty(), "Empty DSP buffer for {:?}", kind);
                for &s in &buf {
                    assert!(s.is_finite(), "Non-finite sample in {:?}", kind);
                    assert!(s >= -1.0 && s <= 1.0, "Sample out of [-1, 1] in {:?}: {}", kind, s);
                }
            }
        }
        // Safe headless initialization (never panics even if no audio device exists)
        let mut engine = AudioEngine::try_new();
        engine.muted = true;
        engine.play(SfxKind::Ko, 1.0);
    }
}
