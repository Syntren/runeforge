use rand::Rng;
use serde::{Deserialize, Serialize};

pub const SPELL_EMBED_DIM: usize = 16;
pub const MAX_SPELL_RUNES: usize = 16;
pub const MIN_SPELL_RUNES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuneCategory {
    Delivery,
    Trigger,
    Modifier,
    Elemental,
    Arcane,
    Manipulation,
}

/// Complete specification of all 45 sequential runes across 6 categories (v3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Rune {
    // 1. Delivery (8)
    SelfCast = 0,
    Touch = 1,
    Bolt = 2,
    Beam = 3,
    Orb = 4,
    Zone = 5,
    Orbit = 6,
    RuneTrap = 7,

    // 2. Triggers (5)
    OnHit = 8,
    OnExpire = 9,
    Delay = 10,
    Pulse = 11,
    Chain = 12,

    // 3. Modifiers (9)
    Amplify = 13,
    Aoe = 14,
    Split = 15,
    Accelerate = 16,
    Homing = 17,
    Bounce = 18,
    Pierce = 19,
    HeavyArc = 20,
    Duration = 21,

    // 4. Elemental & Force (10)
    Fire = 22,
    Water = 23,
    Ice = 24,
    Lightning = 25,
    Earth = 26,
    Wind = 27,
    GravityWell = 28,
    Acid = 29,
    Shatter = 30,
    ForcePush = 31,

    // 5. Arcane, Sustain & Utility (9) — Blink upgraded to dual-role Warp; v3.4 adds ManaFont!
    Heal = 32,
    Siphon = 33,
    Shield = 34,
    Reflect = 35,
    Cleanse = 36,
    Warp = 37,
    Swap = 38,
    ManaDrain = 39,

    // 6. Physical Elemental Manipulators (4)
    Gather = 40,
    Hurl = 41,
    Transmute = 42,
    Redirect = 43,

    // 5 (cont.). Arcane Overcharge & Ley-Line (appended at 44 to preserve indices 0..=43)
    ManaFont = 44,

    // 7. v3.5.0 Expansion (24 new physical runes: 45..=68)
    // Deliveries (+5)
    Meteor = 45,
    Tether = 46,
    Nova = 47,
    Boomerang = 48,
    Prism = 49,

    // Modifiers (+5)
    Sticky = 50,
    Proximity = 51,
    Phase = 52,
    Cluster = 53,
    Sacrifice = 54,

    // Trigger (+1)
    OnShieldBreak = 55,

    // Elemental & Matter (+5)
    Oil = 56,
    Smoke = 57,
    Magnet = 58,
    Quake = 59,
    FrostSpike = 60,

    // Arcane & Counterplay (+5)
    Dispel = 61,
    Stasis = 62,
    Jinx = 63,
    Decoy = 64,
    Anchor = 65,

    // Manipulation (+3)
    Levitator = 66,
    Pulverize = 67,
    Multiply = 68,

    // 8. v3.7.0 Mythic Expansion (15 new physical runes: 69..=83)
    // Delivery (+1 -> 14)
    Obelisk = 69,
    // Modifier (+1 -> 15)
    AstralEcho = 70,
    // Elemental & Force (+3 -> 18)
    BlackHole = 71,
    Maelstrom = 72,
    WorldSlash = 73,
    // Arcane & Sustain (+7 -> 21)
    Portal = 74,
    Rewind = 75,
    Mimic = 76,
    SpiritWalk = 77,
    Domain = 78,
    Devour = 79,
    ChronoHaste = 80,
    // Physical Manipulation (+3 -> 10)
    Golem = 81,
    Architect = 82,
    Solidify = 83,

    // 9. v4.0.0 World Runes & Reactions Expansion (4 new physical runes: 84..=87)
    // Elemental & Force (+1 -> 19)
    Briar = 84,
    // Arcane & Sustain (+3 -> 24)
    SoulLink = 85,
    NullField = 86,
    Catalyst = 87,
}

impl Rune {
    pub const COUNT: usize = 88;

    /// Returns true for the 15 v3.7.0 Mythic runes (indices 69..=83).
    #[inline]
    pub const fn is_mythic(self) -> bool {
        let id = self as u8;
        id >= 69 && id <= 83
    }

    pub const ALL: [Rune; 88] = [
        Rune::SelfCast,
        Rune::Touch,
        Rune::Bolt,
        Rune::Beam,
        Rune::Orb,
        Rune::Zone,
        Rune::Orbit,
        Rune::RuneTrap,
        Rune::OnHit,
        Rune::OnExpire,
        Rune::Delay,
        Rune::Pulse,
        Rune::Chain,
        Rune::Amplify,
        Rune::Aoe,
        Rune::Split,
        Rune::Accelerate,
        Rune::Homing,
        Rune::Bounce,
        Rune::Pierce,
        Rune::HeavyArc,
        Rune::Duration,
        Rune::Fire,
        Rune::Water,
        Rune::Ice,
        Rune::Lightning,
        Rune::Earth,
        Rune::Wind,
        Rune::GravityWell,
        Rune::Acid,
        Rune::Shatter,
        Rune::ForcePush,
        Rune::Heal,
        Rune::Siphon,
        Rune::Shield,
        Rune::Reflect,
        Rune::Cleanse,
        Rune::Warp,
        Rune::Swap,
        Rune::ManaDrain,
        Rune::Gather,
        Rune::Hurl,
        Rune::Transmute,
        Rune::Redirect,
        Rune::ManaFont,
        Rune::Meteor,
        Rune::Tether,
        Rune::Nova,
        Rune::Boomerang,
        Rune::Prism,
        Rune::Sticky,
        Rune::Proximity,
        Rune::Phase,
        Rune::Cluster,
        Rune::Sacrifice,
        Rune::OnShieldBreak,
        Rune::Oil,
        Rune::Smoke,
        Rune::Magnet,
        Rune::Quake,
        Rune::FrostSpike,
        Rune::Dispel,
        Rune::Stasis,
        Rune::Jinx,
        Rune::Decoy,
        Rune::Anchor,
        Rune::Levitator,
        Rune::Pulverize,
        Rune::Multiply,
        Rune::Obelisk,
        Rune::AstralEcho,
        Rune::BlackHole,
        Rune::Maelstrom,
        Rune::WorldSlash,
        Rune::Portal,
        Rune::Rewind,
        Rune::Mimic,
        Rune::SpiritWalk,
        Rune::Domain,
        Rune::Devour,
        Rune::ChronoHaste,
        Rune::Golem,
        Rune::Architect,
        Rune::Solidify,
        Rune::Briar,
        Rune::SoulLink,
        Rune::NullField,
        Rune::Catalyst,
    ];

    pub const DELIVERIES: [Rune; 14] = [
        Rune::SelfCast,
        Rune::Touch,
        Rune::Bolt,
        Rune::Beam,
        Rune::Orb,
        Rune::Zone,
        Rune::Orbit,
        Rune::RuneTrap,
        Rune::Meteor,
        Rune::Tether,
        Rune::Nova,
        Rune::Boomerang,
        Rune::Prism,
        Rune::Obelisk,
    ];

    pub const TRIGGERS: [Rune; 6] = [
        Rune::OnHit,
        Rune::OnExpire,
        Rune::Delay,
        Rune::Pulse,
        Rune::Chain,
        Rune::OnShieldBreak,
    ];

    pub const MODIFIERS: [Rune; 15] = [
        Rune::Amplify,
        Rune::Aoe,
        Rune::Split,
        Rune::Accelerate,
        Rune::Homing,
        Rune::Bounce,
        Rune::Pierce,
        Rune::HeavyArc,
        Rune::Duration,
        Rune::Sticky,
        Rune::Proximity,
        Rune::Phase,
        Rune::Cluster,
        Rune::Sacrifice,
        Rune::AstralEcho,
    ];

    pub const EFFECTS: [Rune; 43] = [
        Rune::Fire,
        Rune::Water,
        Rune::Ice,
        Rune::Lightning,
        Rune::Earth,
        Rune::Wind,
        Rune::GravityWell,
        Rune::Acid,
        Rune::Shatter,
        Rune::ForcePush,
        Rune::Oil,
        Rune::Smoke,
        Rune::Magnet,
        Rune::Quake,
        Rune::FrostSpike,
        Rune::Heal,
        Rune::Siphon,
        Rune::Shield,
        Rune::Reflect,
        Rune::Cleanse,
        Rune::Warp,
        Rune::Swap,
        Rune::ManaDrain,
        Rune::ManaFont,
        Rune::Dispel,
        Rune::Stasis,
        Rune::Jinx,
        Rune::Decoy,
        Rune::Anchor,
        Rune::BlackHole,
        Rune::Maelstrom,
        Rune::WorldSlash,
        Rune::Portal,
        Rune::Rewind,
        Rune::Mimic,
        Rune::SpiritWalk,
        Rune::Domain,
        Rune::Devour,
        Rune::ChronoHaste,
        Rune::Briar,
        Rune::SoulLink,
        Rune::NullField,
        Rune::Catalyst,
    ];

    pub const MANIPULATORS: [Rune; 10] = [
        Rune::Gather,
        Rune::Hurl,
        Rune::Transmute,
        Rune::Redirect,
        Rune::Levitator,
        Rune::Pulverize,
        Rune::Multiply,
        Rune::Golem,
        Rune::Architect,
        Rune::Solidify,
    ];

    #[inline]
    pub const fn category(self) -> RuneCategory {
        match self as u8 {
            0..=7 | 45..=49 | 69 => RuneCategory::Delivery,
            8..=12 | 55 => RuneCategory::Trigger,
            13..=21 | 50..=54 | 70 => RuneCategory::Modifier,
            22..=31 | 56..=60 | 71..=73 | 84 => RuneCategory::Elemental,
            32..=39 | 44 | 61..=65 | 74..=80 | 85..=87 => RuneCategory::Arcane,
            _ => RuneCategory::Manipulation,
        }
    }

    #[inline]
    pub const fn is_effect(self) -> bool {
        matches!(
            self.category(),
            RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation
        )
    }

    /// v4.3.0/v4.4.1 Per-Rune Rotational Cooldown applied ONLY on successful `CAST` (flat across 1x-4x Resonance).
    /// `SelfCast` and `Bolt` are always 0.0s (never deadlocked out of basic delivery), and `Heal` / `Shield`
    /// return 0.0s so their dedicated `heal_cd` (1.5-2.55s) and `shield_cd` (2.5-3.7s) are never overridden by 3.0s.
    #[inline]
    pub const fn cast_rotation_cd(self) -> f32 {
        match self {
            Rune::SelfCast | Rune::Bolt | Rune::Heal | Rune::Shield => 0.0,
            _ => match self.category() {
                RuneCategory::Delivery => 3.2,
                RuneCategory::Elemental | RuneCategory::Manipulation | RuneCategory::Arcane => 3.0,
                RuneCategory::Trigger | RuneCategory::Modifier => 2.2,
            },
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Rune::SelfCast => "Self",
            Rune::Touch => "Touch",
            Rune::Bolt => "Bolt",
            Rune::Beam => "Beam",
            Rune::Orb => "Orb",
            Rune::Zone => "Zone",
            Rune::Orbit => "Orbit",
            Rune::RuneTrap => "RuneTrap",
            Rune::OnHit => "OnHit",
            Rune::OnExpire => "OnExpire",
            Rune::Delay => "Delay",
            Rune::Pulse => "Pulse",
            Rune::Chain => "Chain",
            Rune::Amplify => "Amplify",
            Rune::Aoe => "AOE",
            Rune::Split => "Split",
            Rune::Accelerate => "Accelerate",
            Rune::Homing => "Homing",
            Rune::Bounce => "Bounce",
            Rune::Pierce => "Pierce",
            Rune::HeavyArc => "HeavyArc",
            Rune::Duration => "Duration",
            Rune::Fire => "Fire",
            Rune::Water => "Water",
            Rune::Ice => "Ice",
            Rune::Lightning => "Lightning",
            Rune::Earth => "Earth",
            Rune::Wind => "Wind",
            Rune::GravityWell => "GravityWell",
            Rune::Acid => "Acid",
            Rune::Shatter => "Shatter",
            Rune::ForcePush => "ForcePush",
            Rune::Heal => "Heal",
            Rune::Siphon => "Siphon",
            Rune::Shield => "Shield",
            Rune::Reflect => "Reflect",
            Rune::Cleanse => "Cleanse",
            Rune::Warp => "Warp",
            Rune::Swap => "Swap",
            Rune::ManaDrain => "ManaDrain",
            Rune::Gather => "Gather",
            Rune::Hurl => "Hurl",
            Rune::Transmute => "Transmute",
            Rune::Redirect => "Redirect",
            Rune::ManaFont => "ManaFont",
            Rune::Meteor => "Meteor",
            Rune::Tether => "Tether",
            Rune::Nova => "Nova",
            Rune::Boomerang => "Boomerang",
            Rune::Prism => "Prism",
            Rune::Sticky => "Sticky",
            Rune::Proximity => "Proximity",
            Rune::Phase => "Phase",
            Rune::Cluster => "Cluster",
            Rune::Sacrifice => "Sacrifice",
            Rune::OnShieldBreak => "OnShieldBreak",
            Rune::Oil => "Oil",
            Rune::Smoke => "Smoke",
            Rune::Magnet => "Magnet",
            Rune::Quake => "Quake",
            Rune::FrostSpike => "FrostSpike",
            Rune::Dispel => "Dispel",
            Rune::Stasis => "Stasis",
            Rune::Jinx => "Jinx",
            Rune::Decoy => "Decoy",
            Rune::Anchor => "Anchor",
            Rune::Levitator => "Levitator",
            Rune::Pulverize => "Pulverize",
            Rune::Multiply => "Multiply",
            Rune::Obelisk => "Obelisk",
            Rune::AstralEcho => "AstralEcho",
            Rune::BlackHole => "BlackHole",
            Rune::Maelstrom => "Maelstrom",
            Rune::WorldSlash => "WorldSlash",
            Rune::Portal => "Portal",
            Rune::Rewind => "Rewind",
            Rune::Mimic => "Mimic",
            Rune::SpiritWalk => "SpiritWalk",
            Rune::Domain => "Domain",
            Rune::Devour => "Devour",
            Rune::ChronoHaste => "ChronoHaste",
            Rune::Golem => "Golem",
            Rune::Architect => "Architect",
            Rune::Solidify => "Solidify",
            Rune::Briar => "Briar",
            Rune::SoulLink => "SoulLink",
            Rune::NullField => "NullField",
            Rune::Catalyst => "Catalyst",
        }
    }

    pub const fn base_mana(self) -> f32 {
        match self {
            Rune::SelfCast => 4.0,
            Rune::Touch => 7.0,
            Rune::Bolt => 8.0,
            Rune::Beam => 18.0,
            Rune::Orb => 12.0,
            Rune::Zone => 15.0,
            Rune::Orbit => 13.0,
            Rune::RuneTrap => 11.0,
            Rune::Meteor => 15.0,
            Rune::Tether => 11.0,
            Rune::Nova => 13.0,
            Rune::Boomerang => 10.0,
            Rune::Prism => 12.0,
            Rune::OnHit => 5.0,
            Rune::OnExpire => 4.0,
            Rune::Delay => 3.0,
            Rune::Pulse => 10.0,
            Rune::Chain => 9.0,
            Rune::OnShieldBreak => 4.0,
            Rune::Amplify => 0.0,
            Rune::Aoe => 7.0,
            Rune::Split => 11.0,
            Rune::Accelerate => 5.0,
            Rune::Homing => 8.0,
            Rune::Bounce => 5.0,
            Rune::Pierce => 7.0,
            Rune::HeavyArc => 4.0,
            Rune::Duration => 7.0,
            Rune::Sticky => 6.0,
            Rune::Proximity => 6.0,
            Rune::Phase => 9.0,
            Rune::Cluster => 10.0,
            Rune::Sacrifice => 0.0,
            Rune::Fire => 10.0,
            Rune::Water => 9.0,
            Rune::Ice => 11.0,
            Rune::Lightning => 14.0,
            Rune::Earth => 12.0,
            Rune::Wind => 8.0,
            Rune::GravityWell => 18.0,
            Rune::Acid => 11.0,
            Rune::Shatter => 13.0,
            Rune::ForcePush => 9.0,
            Rune::Oil => 9.0,
            Rune::Smoke => 8.0,
            Rune::Magnet => 11.0,
            Rune::Quake => 13.0,
            Rune::FrostSpike => 11.0,
            Rune::Heal => 12.0,
            Rune::Siphon => 14.0,
            Rune::Shield => 14.0,
            Rune::Reflect => 13.0,
            Rune::Cleanse => 10.0,
            Rune::Warp => 12.0,
            Rune::Swap => 16.0,
            Rune::ManaDrain => 12.0,
            Rune::ManaFont => 6.0,
            Rune::Dispel => 12.0,
            Rune::Stasis => 16.0,
            Rune::Jinx => 9.0,
            Rune::Decoy => 13.0,
            Rune::Anchor => 11.0,
            Rune::Gather => 5.0,
            Rune::Hurl => 6.0,
            Rune::Transmute => 7.0,
            Rune::Redirect => 6.0,
            Rune::Levitator => 12.0,
            Rune::Pulverize => 10.0,
            Rune::Multiply => 13.0,
            Rune::Obelisk => 16.0,
            Rune::AstralEcho => 11.0,
            Rune::BlackHole => 24.0,
            Rune::Maelstrom => 18.0,
            Rune::WorldSlash => 18.0,
            Rune::Portal => 15.0,
            Rune::Rewind => 18.0,
            Rune::Mimic => 14.0,
            Rune::SpiritWalk => 15.0,
            Rune::Domain => 22.0,
            Rune::Devour => 14.0,
            Rune::ChronoHaste => 17.0,
            Rune::Golem => 18.0,
            Rune::Architect => 10.0,
            Rune::Solidify => 11.0,
            Rune::Briar => 12.0,
            Rune::SoulLink => 14.0,
            Rune::NullField => 16.0,
            Rune::Catalyst => 11.0,
        }
    }

    pub const fn base_cooldown(self) -> f32 {
        match self {
            Rune::SelfCast => 0.30,
            Rune::Touch => 0.35,
            Rune::Bolt => 0.30,
            Rune::Beam => 0.70,
            Rune::Orb => 0.60,
            Rune::Zone => 1.00,
            Rune::Orbit => 0.90,
            Rune::RuneTrap => 0.85,
            Rune::Meteor => 0.85,
            Rune::Tether => 0.70,
            Rune::Nova => 0.75,
            Rune::Boomerang => 0.50,
            Rune::Prism => 0.80,
            Rune::Pulse => 0.45,
            Rune::Chain => 0.35,
            Rune::GravityWell => 1.35,
            Rune::Heal => 1.25,
            Rune::Shield => 1.20,
            Rune::Reflect => 2.60,
            Rune::ManaFont => 0.35,
            Rune::Warp | Rune::Swap => 1.15,
            Rune::Quake => 0.65,
            Rune::FrostSpike => 0.40,
            Rune::Magnet => 0.45,
            Rune::Dispel => 0.60,
            Rune::Stasis => 0.90,
            Rune::Jinx => 0.45,
            Rune::Decoy => 0.75,
            Rune::Anchor => 0.55,
            Rune::Levitator => 0.50,
            Rune::Pulverize => 0.35,
            Rune::Multiply => 0.60,
            Rune::Obelisk => 0.90,
            Rune::AstralEcho => 0.55,
            Rune::BlackHole => 1.20,
            Rune::Maelstrom => 0.95,
            Rune::WorldSlash => 0.85,
            Rune::Portal => 0.75,
            Rune::Rewind => 0.90,
            Rune::Mimic => 0.75,
            Rune::SpiritWalk => 0.80,
            Rune::Domain => 1.30,
            Rune::Devour => 0.70,
            Rune::ChronoHaste => 0.85,
            Rune::Golem => 1.00,
            Rune::Architect => 0.40,
            Rune::Solidify => 0.45,
            Rune::Briar => 0.45,
            Rune::SoulLink => 0.85,
            Rune::NullField => 1.00,
            Rune::Catalyst => 0.40,
            Rune::Gather | Rune::Hurl | Rune::Transmute | Rune::Redirect => 0.18,
            _ => 0.12,
        }
    }

    pub const fn color(self) -> [f32; 3] {
        match self {
            Rune::Fire => [1.0, 0.46, 0.12],
            Rune::Water => [0.22, 0.65, 1.0],
            Rune::Ice => [0.58, 0.92, 1.0],
            Rune::Lightning => [0.95, 0.95, 0.35],
            Rune::Earth => [0.68, 0.52, 0.34],
            Rune::Wind => [0.76, 0.98, 0.88],
            Rune::GravityWell => [0.58, 0.24, 0.98],
            Rune::Acid => [0.42, 0.96, 0.22],
            Rune::Shatter => [0.95, 0.72, 0.48],
            Rune::ForcePush => [0.85, 0.88, 1.0],
            Rune::Oil => [0.24, 0.20, 0.32],
            Rune::Smoke => [0.62, 0.66, 0.74],
            Rune::Magnet => [0.52, 0.78, 1.0],
            Rune::Quake => [0.82, 0.58, 0.32],
            Rune::FrostSpike => [0.60, 0.94, 1.0],
            Rune::Heal => [0.30, 0.98, 0.55],
            Rune::Siphon => [0.88, 0.18, 0.42],
            Rune::Shield => [0.35, 0.78, 0.98],
            Rune::Reflect => [0.92, 0.96, 1.0],
            Rune::Cleanse => [0.98, 0.96, 0.70],
            Rune::Warp => [0.56, 0.44, 1.0],
            Rune::Swap => [0.90, 0.36, 0.96],
            Rune::ManaDrain => [0.28, 0.46, 0.98],
            Rune::ManaFont => [0.45, 0.92, 1.0],
            Rune::Dispel => [0.98, 0.92, 0.55],
            Rune::Stasis => [0.46, 0.85, 0.98],
            Rune::Jinx => [0.88, 0.30, 0.92],
            Rune::Decoy => [0.58, 0.78, 0.98],
            Rune::Anchor => [0.38, 0.96, 0.82],
            Rune::Gather => [0.38, 0.92, 0.86],
            Rune::Hurl => [1.0, 0.78, 0.28],
            Rune::Transmute => [0.82, 0.58, 1.0],
            Rune::Redirect => [0.50, 0.96, 0.68],
            Rune::Levitator => [0.76, 0.62, 1.0],
            Rune::Pulverize => [0.94, 0.66, 0.42],
            Rune::Multiply => [0.42, 0.98, 0.72],
            Rune::Meteor => [1.0, 0.55, 0.18],
            Rune::Tether => [0.42, 0.88, 1.0],
            Rune::Nova => [0.95, 0.65, 1.0],
            Rune::Boomerang => [0.55, 0.96, 0.68],
            Rune::Prism => [0.82, 0.96, 1.0],
            Rune::Sacrifice => [0.92, 0.14, 0.24],
            Rune::Sticky => [0.65, 0.95, 0.25],
            Rune::Proximity => [1.0, 0.82, 0.30],
            Rune::Phase => [0.68, 0.58, 1.0],
            Rune::Cluster => [1.0, 0.52, 0.32],
            Rune::OnShieldBreak => [0.45, 0.92, 1.0],
            Rune::Obelisk => [0.48, 0.86, 1.0],
            Rune::AstralEcho => [0.96, 0.82, 0.36],
            Rune::BlackHole => [0.42, 0.12, 0.88],
            Rune::Maelstrom => [0.36, 0.92, 0.82],
            Rune::WorldSlash => [0.92, 0.68, 1.0],
            Rune::Portal => [0.24, 0.88, 1.0],
            Rune::Rewind => [1.0, 0.84, 0.28],
            Rune::Mimic => [0.88, 0.42, 0.96],
            Rune::SpiritWalk => [0.68, 0.94, 1.0],
            Rune::Domain => [0.62, 0.44, 1.0],
            Rune::Devour => [0.78, 0.22, 0.68],
            Rune::ChronoHaste => [1.0, 0.88, 0.34],
            Rune::Golem => [0.76, 0.60, 0.40],
            Rune::Architect => [0.74, 0.78, 0.86],
            Rune::Solidify => [0.64, 0.84, 0.94],
            Rune::Briar => [0.24, 0.78, 0.32],
            Rune::SoulLink => [0.92, 0.24, 0.56],
            Rune::NullField => [0.76, 0.62, 1.00],
            Rune::Catalyst => [1.00, 0.64, 0.22],
            _ => [0.75, 0.75, 0.85],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeaveType {
    BlueFireJet,
    MagmaBoulder,
    CryoWall,
    StormArc,
    OrbitalSingularity,
    PrismaticDome,
}

impl WeaveType {
    pub const fn name(self) -> &'static str {
        match self {
            WeaveType::BlueFireJet => "Blue Fire Jet",
            WeaveType::MagmaBoulder => "Magma Boulder",
            WeaveType::CryoWall => "Cryo Wall",
            WeaveType::StormArc => "Storm Arc",
            WeaveType::OrbitalSingularity => "Orbital Singularity",
            WeaveType::PrismaticDome => "Prismatic Dome",
        }
    }
}

/// Checks if two elemental/arcane runes form an Elemental Fusion resonance.
pub fn detect_weave(a: Rune, b: Rune) -> Option<WeaveType> {
    match (a, b) {
        (Rune::Fire, Rune::Wind) | (Rune::Wind, Rune::Fire) => Some(WeaveType::BlueFireJet),
        (Rune::Earth, Rune::Fire) | (Rune::Fire, Rune::Earth) => Some(WeaveType::MagmaBoulder),
        (Rune::Water, Rune::Ice) | (Rune::Ice, Rune::Water) => Some(WeaveType::CryoWall),
        (Rune::Water, Rune::Lightning) | (Rune::Lightning, Rune::Water) => Some(WeaveType::StormArc),
        (Rune::GravityWell, Rune::Earth)
        | (Rune::Earth, Rune::GravityWell)
        | (Rune::GravityWell, Rune::Bolt)
        | (Rune::Bolt, Rune::GravityWell)
        | (Rune::GravityWell, Rune::ForcePush)
        | (Rune::ForcePush, Rune::GravityWell) => Some(WeaveType::OrbitalSingularity),
        (Rune::Shield, Rune::Reflect) | (Rune::Reflect, Rune::Shield) => {
            Some(WeaveType::PrismaticDome)
        }
        _ => None,
    }
}

/// v3.0 Single-Spell Elemental Fusion detector: scans all rune pairs within a single cast!
pub fn detect_spell_fusion(runes: &[Rune]) -> Option<WeaveType> {
    for i in 0..runes.len() {
        for j in (i + 1)..runes.len() {
            if let Some(w) = detect_weave(runes[i], runes[j]) {
                return Some(w);
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    TooShort,
    TooLong,
    MustStartWithDelivery,
    MissingEffectInSegment,
    UnexpectedDeliveryAfterEffect,
    DanglingTrigger,
    TooManyTriggers,
}

#[inline]
const fn default_tier_one() -> u8 {
    1
}

/// Maximum consecutive Resonance tier (`1x..=4x`) for all 84 runes (v3.9.0).
pub const MAX_RESONANCE_TIER: u8 = 4;

/// Unified diminishing Resonance power multiplier (`1x: 1.00x | 2x: 1.75x | 3x: 2.35x | 4x: 2.85x`).
#[inline]
pub const fn resonance_power_mult(tier: u8) -> f32 {
    match tier {
        0 | 1 => 1.00,
        2 => 1.75,
        3 => 2.35,
        _ => 2.85,
    }
}

/// Unified Resonance scale/radius multiplier (`1x: 1.00x | 2x: 1.18x | 3x: 1.36x | 4x: 1.55x`).
#[inline]
pub const fn resonance_scale_mult(tier: u8) -> f32 {
    match tier {
        0 | 1 => 1.00,
        2 => 1.18,
        3 => 1.36,
        _ => 1.55,
    }
}

/// Human-readable Resonance tier label (`1 = Base`, `2 = Empowered`, `3 = Awakened`, `4 = Ascended`).
#[inline]
pub const fn resonance_tier_name(tier: u8) -> &'static str {
    match tier {
        0 | 1 => "Base",
        2 => "Empowered",
        3 => "Awakened",
        _ => "Ascended",
    }
}

/// Collapses consecutive identical runes into `(Rune, tier)` runs (capped at `MAX_RESONANCE_TIER = 4`).
pub fn collapse_consecutive_runes(runes: &[Rune]) -> Vec<(Rune, u8)> {
    let mut out: Vec<(Rune, u8)> = Vec::with_capacity(runes.len());
    for &r in runes {
        if let Some((last_r, tier)) = out.last_mut() {
            if *last_r == r && *tier < MAX_RESONANCE_TIER {
                *tier += 1;
                continue;
            }
        }
        out.push((r, 1));
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpellSegment {
    pub trigger: Option<Rune>,
    #[serde(default = "default_tier_one")]
    pub trigger_tier: u8,
    pub delivery: Option<Rune>,
    #[serde(default = "default_tier_one")]
    pub delivery_tier: u8,
    pub amplify_count: u8,
    pub aoe_count: u8,
    pub split_count: u8,
    pub accelerate_count: u8,
    pub homing: bool,
    #[serde(default)]
    pub homing_tier: u8,
    pub bounce_count: u8,
    pub pierce_count: u8,
    pub heavy_arc: bool,
    #[serde(default)]
    pub heavy_arc_tier: u8,
    pub duration_count: u8,
    #[serde(default)]
    pub warp_origin: bool,
    #[serde(default)]
    pub warp_origin_tier: u8,
    #[serde(default)]
    pub sticky: bool,
    #[serde(default)]
    pub sticky_tier: u8,
    #[serde(default)]
    pub proximity: bool,
    #[serde(default)]
    pub proximity_tier: u8,
    #[serde(default)]
    pub phase: bool,
    #[serde(default)]
    pub phase_tier: u8,
    #[serde(default)]
    pub cluster: bool,
    #[serde(default)]
    pub cluster_tier: u8,
    #[serde(default)]
    pub sacrifice: bool,
    #[serde(default)]
    pub sacrifice_tier: u8,
    #[serde(default)]
    pub astral_echo: bool,
    #[serde(default)]
    pub astral_echo_tier: u8,
    #[serde(default)]
    pub seg_idx: u8,
    #[serde(default)]
    pub spell_len: u8,
    pub effects: Vec<Rune>,
    #[serde(default)]
    pub effect_tiers: Vec<u8>,
}

impl SpellSegment {
    #[inline]
    pub fn effect_tier(&self, idx: usize) -> u8 {
        self.effect_tiers
            .get(idx)
            .copied()
            .unwrap_or(1)
            .clamp(1, MAX_RESONANCE_TIER)
    }

    #[inline]
    pub fn tier_of_effect(&self, r: Rune) -> u8 {
        let mut best = 0u8;
        for (i, &ef) in self.effects.iter().enumerate() {
            if ef == r {
                best = best.max(self.effect_tier(i));
            }
        }
        best
    }

    #[inline]
    pub fn has_any_modifier(&self) -> bool {
        self.amplify_count > 0
            || self.aoe_count > 0
            || self.split_count > 0
            || self.accelerate_count > 0
            || self.homing
            || self.bounce_count > 0
            || self.pierce_count > 0
            || self.heavy_arc
            || self.duration_count > 0
            || self.warp_origin
            || self.sticky
            || self.proximity
            || self.phase
            || self.cluster
            || self.sacrifice
            || self.astral_echo
    }

    #[inline]
    pub fn max_tier(&self) -> u8 {
        let mut mt = self.delivery_tier.max(if self.trigger.is_some() { self.trigger_tier } else { 1 });
        for t in [
            self.amplify_count,
            self.aoe_count,
            self.split_count,
            self.accelerate_count,
            self.homing_tier,
            self.bounce_count,
            self.pierce_count,
            self.heavy_arc_tier,
            self.duration_count,
            self.warp_origin_tier,
            self.sticky_tier,
            self.proximity_tier,
            self.phase_tier,
            self.cluster_tier,
            self.sacrifice_tier,
            self.astral_echo_tier,
        ] {
            mt = mt.max(t);
        }
        for (i, _) in self.effects.iter().enumerate() {
            mt = mt.max(self.effect_tier(i));
        }
        mt.clamp(1, MAX_RESONANCE_TIER)
    }

    #[inline]
    pub fn sacrifice_hp_pct(&self) -> f32 {
        let t = if self.sacrifice_tier > 0 {
            self.sacrifice_tier
        } else if self.sacrifice {
            1
        } else {
            0
        };
        sacrifice_hp_pct_for_tier(t)
    }

    #[inline]
    pub fn sacrifice_hp_cost_for(&self, max_hp: f32) -> f32 {
        self.sacrifice_hp_pct() * max_hp
    }

    #[inline]
    pub fn sacrifice_hp_cost(&self) -> f32 {
        self.sacrifice_hp_cost_for(crate::sim::MAGE_MAX_HP)
    }

    pub fn power_mult(&self) -> f32 {
        let amp_mult = if self.amplify_count == 0 {
            1.0
        } else {
            1.0 + 0.55 * resonance_power_mult(self.amplify_count)
        };
        let sac_t = if self.sacrifice_tier > 0 {
            self.sacrifice_tier
        } else if self.sacrifice {
            1
        } else {
            0
        };
        let sac_mult = match sac_t {
            0 => 1.0,
            1 => 1.28,
            2 => 1.45,
            3 => 1.62,
            _ => 1.80,
        };
        amp_mult * sac_mult
    }

    pub fn aoe_mult(&self) -> f32 {
        let base = match self.aoe_count {
            0 => 1.0,
            1 => 1.60,
            2 => 2.00,
            3 => 2.40,
            _ => 2.80,
        };
        let amp_rad = match self.amplify_count {
            3 => 1.08,
            4.. => 1.15,
            _ => 1.0,
        };
        base * amp_rad
    }

    pub fn speed_mult(&self) -> f32 {
        let base = match self.accelerate_count {
            0 => 1.0,
            1 => 1.30,
            2 => 1.45,
            3 => 1.80,
            _ => 2.20,
        };
        let amp_spd = match self.amplify_count {
            3 => 1.06,
            4.. => 1.12,
            _ => 1.0,
        };
        base * amp_spd
    }

    pub fn duration_mult(&self) -> f32 {
        match self.duration_count {
            0 => 1.0,
            1 => 1.25,
            2 => 1.45,
            3 => 1.85,
            _ => 2.25,
        }
    }

    pub fn is_blue_fire(&self) -> bool {
        self.tier_of_effect(Rune::Fire) >= 3
            || (self.effects.contains(&Rune::Fire)
                && (self.amplify_count > 0 || self.effects.contains(&Rune::Wind)))
    }

    /// Anti-oneshot diminishing damage multiplier for chained multi-segment spells (v3.4.1).
    /// Statuses, AOE, knockback, and terrain destruction retain full strength.
    #[inline]
    pub fn segment_damage_mult(&self) -> f32 {
        match self.seg_idx {
            0 => 1.00,
            1 => 0.75,
            2 => 0.55,
            _ => 0.40,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSpell {
    pub runes: Vec<Rune>,
    pub segments: Vec<SpellSegment>,
    pub mana_cost: f32,
    pub cooldown: f32,
    pub recoil: f32,
    pub primary_effect: Rune,
    pub primary_delivery: Rune,
    #[serde(default = "default_tier_one")]
    pub max_resonance_tier: u8,
    pub embedding: [f32; SPELL_EMBED_DIM],
}

/// Shared segment-aware mana accumulator used by `compile_spell`,
/// `estimate_partial_mana`, and `valid_rune_mask`.
/// Starting from the 3rd segment (`seg_idx >= 2`), base rune mana is scaled by `0.85×`
/// so deep 10–16 rune trigger combos are castable under ManaFont Overcharge without spam.
/// Segment-depth mana multiplier: keeps short 2-4 rune casts (segments 0 & 1) at 1.0x
/// while scaling deep 3rd/4th/5th+ trigger segments so 16-rune Mythic formulas stay castable.
#[inline]
pub const fn segment_mana_mult(seg_idx: usize) -> f32 {
    match seg_idx {
        0 | 1 => 1.0,
        2 => 0.78,
        3 => 0.65,
        _ => 0.55,
    }
}

#[inline]
pub const fn sacrifice_hp_pct_for_tier(tier: u8) -> f32 {
    match tier {
        0 => 0.0,
        1 => 0.09,
        2 => 0.14,
        3 => 0.18,
        _ => 0.22,
    }
}

#[inline]
const fn sacrifice_discount_for_tier(tier: u8) -> f32 {
    match tier {
        0 => 0.0,
        1 => 0.32,
        2 => 0.42,
        3 => 0.50,
        _ => 0.58,
    }
}

/// Estimates total Sacrifice HP cost across all segments of `runes` (plus optional `extra` rune),
/// scaled proportionally to `max_hp` (v4.2.0).
#[inline]
pub fn estimate_sacrifice_hp_cost(runes: &[Rune], extra: Option<Rune>, max_hp: f32) -> f32 {
    let mut total_pct = 0.0_f32;
    let mut seg_sac_tier = 0u8;
    let mut prev_rune: Option<Rune> = None;
    let mut seg_has_effect = false;
    let mut has_warp_mod = false;
    let mut step = |r: Rune| {
        let is_consec = prev_rune == Some(r);
        match r.category() {
            RuneCategory::Trigger => {
                if !(is_consec && !seg_has_effect && !has_warp_mod && seg_sac_tier == 0) {
                    if seg_sac_tier > 0 {
                        total_pct += sacrifice_hp_pct_for_tier(seg_sac_tier);
                        seg_sac_tier = 0;
                    }
                    seg_has_effect = false;
                    has_warp_mod = false;
                }
            }
            RuneCategory::Modifier => {
                if r == Rune::Sacrifice {
                    seg_sac_tier = (seg_sac_tier + 1).min(MAX_RESONANCE_TIER);
                }
            }
            RuneCategory::Delivery => {}
            RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation => {
                if r == Rune::Warp && !seg_has_effect {
                    has_warp_mod = true;
                } else {
                    has_warp_mod = false;
                    seg_has_effect = true;
                }
            }
        }
        prev_rune = Some(r);
    };
    for &r in runes {
        step(r);
    }
    if let Some(r) = extra {
        step(r);
    }
    if seg_sac_tier > 0 {
        total_pct += sacrifice_hp_pct_for_tier(seg_sac_tier);
    }
    total_pct * max_hp
}

#[inline]
pub fn estimate_mana_with_extra(runes: &[Rune], extra: Option<Rune>) -> f32 {
    if runes.is_empty() && extra.is_none() {
        return 0.0;
    }
    let mut base_mana = 0.0_f32;
    let mut amps = 0u8;
    let mut warp_mod_count = 0i32;
    let mut seg_idx = 0usize;
    let mut seg_has_effect = false;
    let mut has_warp_mod = false;
    let mut seg_raw_mana = 0.0_f32;
    let mut seg_sacrifice_tier = 0u8;
    let mut prev_rune: Option<Rune> = None;

    let step = |r: Rune,
                base_mana: &mut f32,
                amps: &mut u8,
                warp_mod_count: &mut i32,
                seg_idx: &mut usize,
                seg_has_effect: &mut bool,
                has_warp_mod: &mut bool,
                seg_raw_mana: &mut f32,
                seg_sacrifice_tier: &mut u8,
                prev_rune: &mut Option<Rune>| {
        let is_consec = *prev_rune == Some(r);
        match r.category() {
            RuneCategory::Trigger => {
                if !is_consec {
                    if *seg_sacrifice_tier > 0 {
                        *base_mana -= sacrifice_discount_for_tier(*seg_sacrifice_tier) * *seg_raw_mana;
                    }
                    *seg_raw_mana = 0.0;
                    *seg_sacrifice_tier = 0;
                    *has_warp_mod = false;
                    *seg_idx += 1;
                    *seg_has_effect = false;
                }
                let mult = segment_mana_mult(*seg_idx);
                let cost = r.base_mana() * mult;
                *base_mana += cost;
                *seg_raw_mana += cost;
            }
            RuneCategory::Modifier => {
                let mult = segment_mana_mult(*seg_idx);
                if r == Rune::Amplify {
                    *amps = (*amps + 1).min(MAX_RESONANCE_TIER);
                } else if r == Rune::Sacrifice {
                    *seg_sacrifice_tier = (*seg_sacrifice_tier + 1).min(MAX_RESONANCE_TIER);
                } else {
                    let cost = r.base_mana() * mult;
                    *base_mana += cost;
                    *seg_raw_mana += cost;
                }
            }
            RuneCategory::Delivery => {
                let mult = segment_mana_mult(*seg_idx);
                let cost = r.base_mana() * mult;
                *base_mana += cost;
                *seg_raw_mana += cost;
            }
            RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation => {
                if r == Rune::Warp && !*seg_has_effect {
                    *has_warp_mod = true;
                } else {
                    if *has_warp_mod {
                        *warp_mod_count += 1;
                        *has_warp_mod = false;
                    }
                    *seg_has_effect = true;
                }
                let mult = segment_mana_mult(*seg_idx);
                let cost = r.base_mana() * mult;
                *base_mana += cost;
                *seg_raw_mana += cost;
            }
        }
        *prev_rune = Some(r);
    };

    for &r in runes {
        step(
            r,
            &mut base_mana,
            &mut amps,
            &mut warp_mod_count,
            &mut seg_idx,
            &mut seg_has_effect,
            &mut has_warp_mod,
            &mut seg_raw_mana,
            &mut seg_sacrifice_tier,
            &mut prev_rune,
        );
    }
    if let Some(r) = extra {
        step(
            r,
            &mut base_mana,
            &mut amps,
            &mut warp_mod_count,
            &mut seg_idx,
            &mut seg_has_effect,
            &mut has_warp_mod,
            &mut seg_raw_mana,
            &mut seg_sacrifice_tier,
            &mut prev_rune,
        );
    }
    if seg_sacrifice_tier > 0 {
        base_mana -= sacrifice_discount_for_tier(seg_sacrifice_tier) * seg_raw_mana;
    }

    let warp_mult = if warp_mod_count > 0 {
        1.35_f32.powi(warp_mod_count)
    } else {
        1.0
    };
    let amp_mult = if amps == 0 {
        1.0
    } else {
        1.0 + 0.60 * resonance_power_mult(amps)
    };
    (base_mana * amp_mult * warp_mult).clamp(0.0, 240.0)
}

fn new_empty_segment(trigger: Option<Rune>, delivery: Option<Rune>, seg_idx: u8) -> SpellSegment {
    SpellSegment {
        trigger,
        trigger_tier: 1,
        delivery,
        delivery_tier: 1,
        amplify_count: 0,
        aoe_count: 0,
        split_count: 0,
        accelerate_count: 0,
        homing: false,
        homing_tier: 0,
        bounce_count: 0,
        pierce_count: 0,
        heavy_arc: false,
        heavy_arc_tier: 0,
        duration_count: 0,
        warp_origin: false,
        warp_origin_tier: 0,
        sticky: false,
        sticky_tier: 0,
        proximity: false,
        proximity_tier: 0,
        phase: false,
        phase_tier: 0,
        cluster: false,
        cluster_tier: 0,
        sacrifice: false,
        sacrifice_tier: 0,
        astral_echo: false,
        astral_echo_tier: 0,
        seg_idx,
        spell_len: 0,
        effects: Vec::new(),
        effect_tiers: Vec::new(),
    }
}

/// Parses and compiles a 2..=16 rune sequence according to the strict RuneForge grammar:
/// `[Delivery{1..4}] -> [Modifiers*{1..4}] -> [Effect+{1..4}] -> ([Trigger{1..4}] -> [Delivery?{1..4} -> Modifiers*{1..4} -> Effect+{1..4}])*`
pub fn compile_spell(runes: &[Rune]) -> Result<CompiledSpell, GrammarError> {
    if runes.len() < MIN_SPELL_RUNES {
        return Err(GrammarError::TooShort);
    }
    if runes.len() > MAX_SPELL_RUNES {
        return Err(GrammarError::TooLong);
    }
    if runes[0].category() != RuneCategory::Delivery {
        return Err(GrammarError::MustStartWithDelivery);
    }

    let mut segments: Vec<SpellSegment> = Vec::new();
    let mut cur = new_empty_segment(None, Some(runes[0]), 0);
    let mut has_warp_mod = false;
    let mut warp_mod_tier: u8 = 0;
    let mut prev_rune = runes[0];

    for &r in &runes[1..] {
        let is_consec = prev_rune == r;
        match r.category() {
            RuneCategory::Delivery => {
                if !cur.effects.is_empty() || has_warp_mod {
                    return Err(GrammarError::UnexpectedDeliveryAfterEffect);
                }
                if is_consec && cur.delivery == Some(r) {
                    cur.delivery_tier = (cur.delivery_tier + 1).min(MAX_RESONANCE_TIER);
                } else {
                    cur.delivery = Some(r);
                    cur.delivery_tier = 1;
                }
            }
            RuneCategory::Modifier => match r {
                Rune::Amplify => cur.amplify_count = (cur.amplify_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Aoe => cur.aoe_count = (cur.aoe_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Split => cur.split_count = (cur.split_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Accelerate => cur.accelerate_count = (cur.accelerate_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Homing => {
                    cur.homing = true;
                    cur.homing_tier = (cur.homing_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Bounce => cur.bounce_count = (cur.bounce_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Pierce => cur.pierce_count = (cur.pierce_count + 1).min(MAX_RESONANCE_TIER),
                Rune::HeavyArc => {
                    cur.heavy_arc = true;
                    cur.heavy_arc_tier = (cur.heavy_arc_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Duration => cur.duration_count = (cur.duration_count + 1).min(MAX_RESONANCE_TIER),
                Rune::Sticky => {
                    cur.sticky = true;
                    cur.sticky_tier = (cur.sticky_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Proximity => {
                    cur.proximity = true;
                    cur.proximity_tier = (cur.proximity_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Phase => {
                    cur.phase = true;
                    cur.phase_tier = (cur.phase_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Cluster => {
                    cur.cluster = true;
                    cur.cluster_tier = (cur.cluster_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::Sacrifice => {
                    cur.sacrifice = true;
                    cur.sacrifice_tier = (cur.sacrifice_tier + 1).min(MAX_RESONANCE_TIER);
                }
                Rune::AstralEcho => {
                    cur.astral_echo = true;
                    cur.astral_echo_tier = (cur.astral_echo_tier + 1).min(MAX_RESONANCE_TIER);
                }
                _ => {}
            },
            RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation => {
                if r == Rune::Warp && cur.effects.is_empty() {
                    has_warp_mod = true;
                    warp_mod_tier = (warp_mod_tier + 1).min(MAX_RESONANCE_TIER);
                } else {
                    if has_warp_mod {
                        cur.warp_origin = true;
                        cur.warp_origin_tier = warp_mod_tier.max(1);
                        has_warp_mod = false;
                        warp_mod_tier = 0;
                    }
                    if is_consec && cur.effects.last() == Some(&r) {
                        if let Some(last_t) = cur.effect_tiers.last_mut() {
                            *last_t = (*last_t + 1).min(MAX_RESONANCE_TIER);
                        }
                    } else {
                        cur.effects.push(r);
                        cur.effect_tiers.push(1);
                    }
                }
            }
            RuneCategory::Trigger => {
                if is_consec
                    && cur.trigger == Some(r)
                    && cur.delivery.is_none()
                    && cur.effects.is_empty()
                    && !has_warp_mod
                    && !cur.has_any_modifier()
                {
                    cur.trigger_tier = (cur.trigger_tier + 1).min(MAX_RESONANCE_TIER);
                } else {
                    if has_warp_mod {
                        cur.effects.push(Rune::Warp);
                        cur.effect_tiers.push(warp_mod_tier.max(1));
                        has_warp_mod = false;
                        warp_mod_tier = 0;
                    }
                    if cur.effects.is_empty() {
                        return Err(GrammarError::MissingEffectInSegment);
                    }
                    segments.push(cur);
                    if segments.len() > 5 {
                        return Err(GrammarError::TooManyTriggers);
                    }
                    cur = new_empty_segment(Some(r), None, segments.len() as u8);
                }
            }
        }
        prev_rune = r;
    }

    if has_warp_mod {
        cur.effects.push(Rune::Warp);
        cur.effect_tiers.push(warp_mod_tier.max(1));
    }
    if cur.effects.is_empty() {
        return Err(if cur.trigger.is_some() {
            GrammarError::DanglingTrigger
        } else {
            GrammarError::MissingEffectInSegment
        });
    }
    segments.push(cur);

    let mut total_cd = 0.0_f32;
    for &r in runes {
        total_cd += r.base_cooldown();
    }
    let mana_cost = estimate_mana_with_extra(runes, None).clamp(6.0, 240.0);
    let cooldown = total_cd.clamp(0.25, 3.8);
    let primary_effect = segments[0].effects[0];
    let primary_delivery = segments[0].delivery.unwrap_or(Rune::SelfCast);
    let max_resonance_tier = segments
        .iter()
        .map(|s| s.max_tier())
        .max()
        .unwrap_or(1)
        .clamp(1, MAX_RESONANCE_TIER);

    let mut recoil = match primary_delivery {
        Rune::SelfCast => 0.0,
        Rune::Beam => 140.0,
        Rune::Bolt => 85.0,
        Rune::Orb => 110.0,
        Rune::Touch => 50.0,
        _ => 35.0,
    };
    if segments[0].is_blue_fire() {
        recoil += 240.0;
    }
    if primary_effect == Rune::ForcePush || primary_effect == Rune::Wind {
        recoil += 140.0;
    }
    if primary_effect == Rune::Earth {
        recoil += 90.0;
    }
    recoil *= segments[0].power_mult().min(2.2);

    let total_len = runes.len() as u8;
    for seg in &mut segments {
        seg.spell_len = total_len;
    }

    let embedding = compute_embedding(runes, &segments, mana_cost, cooldown);

    Ok(CompiledSpell {
        runes: runes.to_vec(),
        segments,
        mana_cost,
        cooldown,
        recoil,
        primary_effect,
        primary_delivery,
        max_resonance_tier,
        embedding,
    })
}

fn compute_embedding(
    runes: &[Rune],
    segments: &[SpellSegment],
    mana_cost: f32,
    cooldown: f32,
) -> [f32; SPELL_EMBED_DIM] {
    let mut e = [0.0_f32; SPELL_EMBED_DIM];
    // [0..4] Delivery class
    match runes[0] {
        Rune::SelfCast => e[0] = 1.0,
        Rune::Bolt | Rune::Orb | Rune::Touch | Rune::Boomerang | Rune::Tether => e[1] = 1.0,
        Rune::Beam | Rune::Prism => e[2] = 1.0,
        Rune::Zone | Rune::Orbit | Rune::RuneTrap | Rune::Meteor | Rune::Nova | Rune::Obelisk => e[3] = 1.0,
        _ => {}
    }
    // [4..10] Elemental signatures
    for seg in segments {
        for &ef in &seg.effects {
            match ef {
                Rune::Fire | Rune::Oil => e[4] += 1.0,
                Rune::Water | Rune::Ice | Rune::FrostSpike => e[5] += 1.0,
                Rune::Lightning | Rune::Magnet => e[6] += 1.0,
                Rune::Earth | Rune::Shatter | Rune::Quake | Rune::WorldSlash | Rune::Briar => e[7] += 1.0,
                Rune::Wind | Rune::ForcePush | Rune::GravityWell | Rune::Levitator | Rune::BlackHole | Rune::Maelstrom => e[8] += 1.0,
                Rune::Acid | Rune::ManaDrain | Rune::Jinx | Rune::Dispel | Rune::Mimic | Rune::Domain | Rune::SoulLink | Rune::Catalyst => e[9] += 1.0,
                Rune::Heal | Rune::Siphon | Rune::Cleanse | Rune::ManaFont | Rune::Smoke | Rune::Rewind | Rune::Devour => e[10] += 1.0,
                Rune::Shield | Rune::Reflect | Rune::Stasis | Rune::Decoy | Rune::SpiritWalk | Rune::ChronoHaste | Rune::NullField => e[11] += 1.0,
                Rune::Warp | Rune::Swap | Rune::Anchor | Rune::Portal => e[12] += 1.0,
                Rune::Gather | Rune::Hurl | Rune::Transmute | Rune::Redirect | Rune::Pulverize | Rune::Multiply | Rune::Golem | Rune::Architect | Rune::Solidify => e[11] += 0.5,
                _ => {}
            }
        }
    }
    e[13] = (mana_cost / 100.0).clamp(0.0, 1.5);
    e[14] = (cooldown / 3.0).clamp(0.0, 1.5);
    e[15] = (runes.len() as f32) / (MAX_SPELL_RUNES as f32);
    e
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpellFormula {
    pub runes: Vec<Rune>,
}

impl SpellFormula {
    pub fn new(runes: Vec<Rune>) -> Self {
        Self { runes }
    }

    pub fn compile(&self) -> Result<CompiledSpell, GrammarError> {
        compile_spell(&self.runes)
    }

    pub fn display_formula(&self) -> String {
        self.runes
            .iter()
            .map(|r| r.name())
            .collect::<Vec<_>>()
            .join(" -> ")
    }
}

/// 4-slot Grimoire split into Main Hand (slots 0..2) and Off Hand (slots 2..4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grimoire {
    pub name: String,
    pub slots: [SpellFormula; 4],
}

impl Default for Grimoire {
    fn default() -> Self {
        Self::pyro_weaver()
    }
}

impl Grimoire {
    pub fn pyro_weaver() -> Self {
        Self {
            name: "Pyro-Wind Weaver".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Fire, Rune::OnHit, Rune::Shatter]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Earth]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Wind]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Shield]),
            ],
        }
    }

    pub fn storm_caller() -> Self {
        Self {
            name: "Storm Caller".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Water, Rune::Aoe]),
                SpellFormula::new(vec![Rune::Beam, Rune::Lightning]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Lightning, Rune::Chain]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Reflect]),
            ],
        }
    }

    pub fn cryo_alchemist() -> Self {
        Self {
            name: "Cryo Alchemist".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Ice, Rune::Split]),
                SpellFormula::new(vec![Rune::Zone, Rune::Acid, Rune::Duration]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Water]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Heal]),
            ],
        }
    }

    pub fn gravity_tactician() -> Self {
        Self {
            name: "Gravity Tactician".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Orb, Rune::GravityWell]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Siphon, Rune::Homing]),
                SpellFormula::new(vec![Rune::Bolt, Rune::ForcePush]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Cleanse]),
            ],
        }
    }

    pub fn presets() -> Vec<Self> {
        vec![
            Self::pyro_weaver(),
            Self::storm_caller(),
            Self::cryo_alchemist(),
            Self::gravity_tactician(),
        ]
    }

    pub fn compile_all(&self) -> [CompiledSpell; 4] {
        [
            self.slots[0]
                .compile()
                .unwrap_or_else(|_| compile_spell(&[Rune::Bolt, Rune::Fire]).unwrap()),
            self.slots[1]
                .compile()
                .unwrap_or_else(|_| compile_spell(&[Rune::Bolt, Rune::Earth]).unwrap()),
            self.slots[2]
                .compile()
                .unwrap_or_else(|_| compile_spell(&[Rune::Bolt, Rune::Wind]).unwrap()),
            self.slots[3]
                .compile()
                .unwrap_or_else(|_| compile_spell(&[Rune::SelfCast, Rune::Shield]).unwrap()),
        ]
    }

    /// Returns all available Dual-Cast Weaving synergies between Main Hand (0..2) and Off Hand (2..4).
    pub fn weave_synergies(&self) -> Vec<(usize, usize, WeaveType)> {
        let compiled = self.compile_all();
        let mut out = Vec::new();
        for m in 0..2 {
            for o in 2..4 {
                if let Some(w) = detect_weave(compiled[m].primary_effect, compiled[o].primary_effect)
                {
                    out.push((m, o, w));
                } else if let Some(w) =
                    detect_weave(compiled[m].primary_effect, compiled[o].primary_delivery)
                {
                    out.push((m, o, w));
                }
            }
        }
        out
    }

    /// Generates a guaranteed-valid random spell respecting the curriculum max_len (2..=8).
    /// Completely free random valid Grimoire from all 40 runes (no hardcoded classes or archetypes!).
    pub fn random_free<R: Rng>(rng: &mut R, max_len: usize) -> Self {
        let slots = [
            Self::random_free_spell(rng, max_len),
            Self::random_free_spell(rng, max_len),
            Self::random_free_spell(rng, max_len),
            Self::random_free_spell(rng, max_len),
        ];
        let mut g = Self {
            name: String::new(),
            slots,
        };
        g.name = g.dynamic_style_tag();
        g
    }

    /// Generates a completely free valid spell from all 40 runes respecting curriculum `max_len` (2..=8).
    pub fn random_free_spell<R: Rng>(rng: &mut R, max_len: usize) -> SpellFormula {
        let max_len = max_len.clamp(MIN_SPELL_RUNES, MAX_SPELL_RUNES);
        let mut runes = Vec::with_capacity(max_len);
        // Any of the 8 Delivery runes with equal probability
        runes.push(Rune::DELIVERIES[rng.gen_range(0..Rune::DELIVERIES.len())]);
        // Optional modifier(s) if length allows
        if max_len >= 3 && rng.gen_bool(0.42) {
            runes.push(Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]);
        }
        // Any of the 18 Effect runes (Elemental + Arcane/Sustain/Utility) with equal opportunity
        runes.push(Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]);
        // Optional second effect in same segment
        if runes.len() < max_len && rng.gen_bool(0.22) {
            runes.push(Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]);
        }
        // Optional trigger chain if curriculum permits
        if max_len >= 5 && runes.len() + 2 <= max_len && rng.gen_bool(0.38) {
            runes.push(Rune::TRIGGERS[rng.gen_range(0..Rune::TRIGGERS.len())]);
            if runes.len() + 2 <= max_len && rng.gen_bool(0.30) {
                runes.push(Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]);
            }
            runes.push(Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]);
        }
        SpellFormula::new(runes)
    }

    /// Computes a post-hoc descriptive style tag purely from the actual runes present in the Grimoire.
    pub fn dynamic_style_tag(&self) -> String {
        let mut counts: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        for slot in &self.slots {
            for &r in &slot.runes {
                if r.is_effect() {
                    *counts.entry(r.name()).or_insert(0) += 1;
                }
            }
        }
        let mut pairs: Vec<(&'static str, usize)> = counts.into_iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        match pairs.len() {
            0 => "Runic".to_string(),
            1 => pairs[0].0.to_string(),
            _ => format!("{}/{}", pairs[0].0, pairs[1].0),
        }
    }

    pub fn random_valid_spell<R: Rng>(rng: &mut R, max_len: usize, defensive: bool) -> SpellFormula {
        let max_len = max_len.clamp(MIN_SPELL_RUNES, MAX_SPELL_RUNES);
        let mut runes = Vec::with_capacity(max_len);

        if defensive {
            runes.push(Rune::SelfCast);
            if max_len >= 3 && rng.gen_bool(0.35) {
                runes.push(Rune::Duration);
            }
            let def_pool = [
                Rune::Shield,
                Rune::Reflect,
                Rune::Heal,
                Rune::Cleanse,
                Rune::ForcePush,
                Rune::Wind,
                Rune::Warp,
            ];
            runes.push(def_pool[rng.gen_range(0..def_pool.len())]);
            return SpellFormula::new(runes);
        }

        let off_deliveries = [
            Rune::Bolt,
            Rune::Beam,
            Rune::Orb,
            Rune::Zone,
            Rune::Touch,
            Rune::Orbit,
            Rune::RuneTrap,
        ];
        runes.push(off_deliveries[rng.gen_range(0..off_deliveries.len())]);

        if max_len >= 3 && rng.gen_bool(0.45) {
            runes.push(Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]);
        }
        runes.push(Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]);

        // Optional chained segment if curriculum allows >= 5 runes
        if max_len >= 5 && runes.len() + 2 <= max_len && rng.gen_bool(0.4) {
            runes.push(Rune::TRIGGERS[rng.gen_range(0..Rune::TRIGGERS.len())]);
            if runes.len() + 2 <= max_len && rng.gen_bool(0.35) {
                runes.push(Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]);
            }
            runes.push(Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]);
        }

        SpellFormula::new(runes)
    }

    /// Free Grimoire mutator across all 40 runes: replace, insert, delete, swap hands, or synthesize new spell.
    pub fn mutate<R: Rng>(&self, rng: &mut R, max_len: usize) -> Self {
        let max_len = max_len.clamp(MIN_SPELL_RUNES, MAX_SPELL_RUNES);
        let mut child = self.clone();
        let op = rng.gen_range(0..5);
        let slot = rng.gen_range(0..4);

        match op {
            0 => {
                // Swap a Main Hand slot with an Off Hand slot to explore new Dual-Cast Weaving pairs
                let a = rng.gen_range(0..2);
                let b = rng.gen_range(2..4);
                child.slots.swap(a, b);
            }
            1 => {
                // Replace any single rune with another valid rune in its category (or any delivery)
                let mut cand = child.slots[slot].runes.clone();
                if !cand.is_empty() {
                    let idx = rng.gen_range(0..cand.len());
                    cand[idx] = match cand[idx].category() {
                        RuneCategory::Delivery => Rune::DELIVERIES[rng.gen_range(0..Rune::DELIVERIES.len())],
                        RuneCategory::Modifier => Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())],
                        RuneCategory::Trigger => Rune::TRIGGERS[rng.gen_range(0..Rune::TRIGGERS.len())],
                        RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation => {
                            Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]
                        }
                    };
                    if compile_spell(&cand).is_ok() {
                        child.slots[slot] = SpellFormula::new(cand);
                    }
                }
            }
            2 if child.slots[slot].runes.len() < max_len => {
                // Insert a modifier or effect rune at a valid position
                let mut cand = child.slots[slot].runes.clone();
                let insert_pos = rng.gen_range(1..=cand.len());
                let new_r = if rng.gen_bool(0.5) {
                    Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]
                } else {
                    Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]
                };
                cand.insert(insert_pos, new_r);
                if compile_spell(&cand).is_ok() {
                    child.slots[slot] = SpellFormula::new(cand);
                }
            }
            3 if child.slots[slot].runes.len() > MIN_SPELL_RUNES => {
                // Delete a non-delivery rune if grammar remains valid
                let mut cand = child.slots[slot].runes.clone();
                let rem_pos = rng.gen_range(1..cand.len());
                cand.remove(rem_pos);
                if compile_spell(&cand).is_ok() {
                    child.slots[slot] = SpellFormula::new(cand);
                }
            }
            _ => {
                child.slots[slot] = Self::random_free_spell(rng, max_len);
            }
        }
        child.name = child.dynamic_style_tag();
        child
    }

    /// Crossover between two parent Grimoires.
    pub fn crossover<R: Rng>(a: &Self, b: &Self, rng: &mut R) -> Self {
        let mut child = a.clone();
        for i in 0..4 {
            if rng.gen_bool(0.5) {
                child.slots[i] = b.slots[i].clone();
            }
        }
        child.name = format!("Evolved-{:04}", rng.gen_range(1000..9999));
        child
    }
}


pub const MAGE_NAME_POOL: &[&str] = &[
    "Vaelor", "Nyxis", "Kaelen", "Sorin", "Thalira", "Zephros", "Mordai", "Aurelia",
    "Cinderis", "Lyra", "Orin", "Sylvara", "Draven", "Isolde", "Fenris", "Elara",
    "Malakor", "Vespera", "Torin", "Seraphine", "Riven", "Calista", "Alaric", "Morrigan",
    "Zephyra", "Cassian", "Nyra", "Garrick", "Elowen", "Valen", "Thalia", "Korin",
    "Ignatius", "Sable", "Rowan", "Astrid", "Balthazar", "Freya", "Lucian", "Sylas",
];

#[derive(Debug, Clone, Default)]
pub struct UniqueNameGen {
    next_idx: usize,
    lineage_counts: std::collections::HashMap<String, u32>,
}

impl UniqueNameGen {
    pub fn next_unique(&mut self) -> String {
        let base = MAGE_NAME_POOL[self.next_idx % MAGE_NAME_POOL.len()];
        let cycle = self.next_idx / MAGE_NAME_POOL.len();
        self.next_idx += 1;
        if cycle == 0 {
            base.to_string()
        } else {
            format!("{base} {}", roman_numeral((cycle + 1) as u32))
        }
    }

    pub fn next_descendant(&mut self, parent_name: &str) -> String {
        let base = parent_name.split_whitespace().next().unwrap_or("Adept");
        let entry = self.lineage_counts.entry(base.to_string()).or_insert(1);
        *entry += 1;
        format!("{base} {}", roman_numeral(*entry))
    }
}

fn roman_numeral(n: u32) -> String {
    match n {
        1 => "I".into(),
        2 => "II".into(),
        3 => "III".into(),
        4 => "IV".into(),
        5 => "V".into(),
        6 => "VI".into(),
        7 => "VII".into(),
        8 => "VIII".into(),
        9 => "IX".into(),
        10 => "X".into(),
        _ => format!("{n}"),
    }
}

pub fn unique_mage_color(index: usize) -> [f32; 3] {
    // Golden-angle hue spacing for vibrant, distinct robe/aura colors
    let hue = ((index as f32) * 137.508) % 360.0;
    let s = 0.78_f32;
    let l = 0.58_f32;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((hue / 60.0) % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (r, g, b) = match (hue as u32) / 60 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}


pub const RUNE_ACTION_COUNT: usize = 92; // 0=Idle, 1=CAST, 2=CLEAR, 3..91 = 88 Runes, 91=POP
pub const RUNE_ACTION_POP: u8 = 91;

/// Diminishing stack multiplier for 1x..=4x runes (alias of `resonance_power_mult`, v3.9.0).
#[inline]
pub const fn stack_power_mult(stack: usize) -> f32 {
    resonance_power_mult(stack as u8)
}

/// Returns true iff `Rune::Heal` is present and is the ONLY Effect/Manipulation rune in the spell.
#[inline]
pub fn is_pure_heal_spell(runes: &[Rune]) -> bool {
    let mut has_heal = false;
    for &r in runes {
        if r == Rune::Heal {
            has_heal = true;
        } else if matches!(
            r.category(),
            RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation
        ) {
            return false;
        }
    }
    has_heal
}
pub const RUNE_CHANNEL_TICKS: u8 = 4;    // ~0.067s per rune at 60 Hz

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveRuneBuffer {
    pub runes: Vec<Rune>,
    pub channel_cd: u8,
    pub global_cd: f32,
    #[serde(skip)]
    pub stale_timer: f32,
    #[serde(skip)]
    pub queued_recipe: Vec<Rune>,
    #[serde(skip)]
    pub queued_cast_when_done: bool,
}

impl LiveRuneBuffer {
    pub fn clear(&mut self) {
        self.runes.clear();
        self.stale_timer = 0.0;
        self.queued_recipe.clear();
        self.queued_cast_when_done = false;
    }

    pub fn tick(&mut self, dt: f32) {
        if self.channel_cd > 0 {
            self.channel_cd -= 1;
        }
        self.global_cd = (self.global_cd - dt).max(0.0);
        if !self.runes.is_empty() {
            self.stale_timer += dt;
            if self.stale_timer >= 4.0 {
                // Soft auto-dissipation of stuck uncast buffer after 4.0s
                self.clear();
            }
        } else {
            self.stale_timer = 0.0;
        }
    }

    pub fn push_rune(&mut self, r: Rune, max_len: usize) -> bool {
        let cap = max_len.clamp(MIN_SPELL_RUNES, MAX_SPELL_RUNES);
        if self.channel_cd > 0 || self.runes.len() >= cap {
            return false;
        }
        self.runes.push(r);
        self.channel_cd = RUNE_CHANNEL_TICKS;
        self.stale_timer = 0.0;
        true
    }

    pub fn display_live(&self) -> String {
        if self.runes.is_empty() {
            "(empty)".to_string()
        } else {
            self.runes
                .iter()
                .map(|r| format!("[{}]", r.name()))
                .collect::<Vec<_>>()
                .join(" -> ")
        }
    }

    pub fn estimated_mana(&self) -> f32 {
        estimate_partial_mana(&self.runes)
    }

    /// Compact 8-float live telegraph vector visible to enemies before CAST:
    /// [len_norm, ready_to_cast, has_beam, has_proj, has_fire_elec, has_water_ice, has_earth_grav, has_def_sustain]
    pub fn telegraph_vec(&self) -> [f32; 8] {
        let mut t = [0.0_f32; 8];
        if self.runes.is_empty() {
            return t;
        }
        t[0] = (self.runes.len() as f32) / (MAX_SPELL_RUNES as f32);
        t[1] = if compile_spell(&self.runes).is_ok() && self.global_cd <= 0.0 {
            1.0
        } else {
            0.0
        };
        for &r in &self.runes {
            match r {
                Rune::Beam | Rune::Prism => t[2] = 1.0,
                Rune::Bolt | Rune::Orb | Rune::Zone | Rune::RuneTrap | Rune::Meteor | Rune::Boomerang | Rune::Nova | Rune::Tether | Rune::Obelisk => t[3] = 1.0,
                Rune::Fire | Rune::Lightning | Rune::Acid | Rune::ManaDrain | Rune::Oil | Rune::Jinx | Rune::Dispel | Rune::WorldSlash | Rune::Mimic | Rune::Domain | Rune::SoulLink | Rune::Catalyst => t[4] = 1.0,
                Rune::Water | Rune::Ice | Rune::FrostSpike | Rune::Stasis => t[5] = 1.0,
                Rune::Earth | Rune::Shatter | Rune::GravityWell | Rune::Wind | Rune::ForcePush | Rune::Gather | Rune::Hurl | Rune::Transmute | Rune::Redirect | Rune::Magnet | Rune::Quake | Rune::Levitator | Rune::Pulverize | Rune::Multiply | Rune::BlackHole | Rune::Maelstrom | Rune::Golem | Rune::Architect | Rune::Solidify | Rune::Briar => t[6] = 1.0,
                Rune::Shield | Rune::Reflect | Rune::Heal | Rune::Siphon | Rune::Cleanse | Rune::Warp | Rune::Swap | Rune::ManaFont | Rune::Smoke | Rune::Decoy | Rune::Anchor | Rune::Portal | Rune::Rewind | Rune::SpiritWalk | Rune::Devour | Rune::ChronoHaste | Rune::NullField => t[7] = 1.0,
                _ => {}
            }
        }
        t
    }
}

/// Fast partial mana estimator for step-wise grammar masking.
#[inline]
pub fn estimate_partial_mana(runes: &[Rune]) -> f32 {
    estimate_mana_with_extra(runes, None)
}

/// Exact step-wise grammar mask for Real-Time 69-Rune Weaving (`[bool; 72]`):
/// `0 = Idle`, `1 = CAST`, `2 = CLEAR`, `3..72 = Rune::ALL[0..69]`.
pub fn valid_rune_mask(
    buf: &LiveRuneBuffer,
    current_mana: f32,
    max_mana: f32,
    silenced: bool,
    max_len: usize,
) -> [bool; RUNE_ACTION_COUNT] {
    let mut mask = [false; RUNE_ACTION_COUNT];
    mask[0] = true; // Idle always allowed
    if !buf.runes.is_empty() {
        mask[2] = true; // CLEAR allowed whenever buffer is non-empty
        mask[RUNE_ACTION_POP as usize] = true; // POP allowed whenever buffer is non-empty (refined in compute_live_action_mask)
    }
    if silenced {
        return mask;
    }

    let max_len = max_len.clamp(MIN_SPELL_RUNES, MAX_SPELL_RUNES);
    let cur_len = buf.runes.len();

    // Empty buffer: only Delivery runes allowed when channel_cd == 0
    if cur_len == 0 {
        if buf.channel_cd == 0 {
            for &r in &Rune::DELIVERIES {
                if r.base_mana() <= max_mana {
                    mask[3 + (r as usize)] = true;
                }
            }
        }
        return mask;
    }

    let mut seg_has_delivery = true;
    let mut seg_has_effect = false;
    let mut seg_has_non_warp_effect = false;
    let mut seg_has_warp = false;
    let mut seg_effect_count = 0usize;
    let mut seg_manip_count = 0usize;
    let mut seg_used_bits: u128 = 0;
    let mut seg_mod_count = 0usize;
    let mut trigger_count = 0usize;
    let mut total_shield_count = 0usize;
    let mut total_heal_count = 0usize;
    let mut last_rune = buf.runes[0];
    let mut consecutive_run_len = 1usize;

    let rune_bit = |r: Rune| -> u128 { 1u128 << (r as u32) };

    for &r in &buf.runes[1..] {
        let is_consec = last_rune == r;
        if is_consec {
            consecutive_run_len += 1;
        } else {
            last_rune = r;
            consecutive_run_len = 1;
        }
        match r.category() {
            RuneCategory::Delivery => seg_has_delivery = true,
            RuneCategory::Elemental | RuneCategory::Arcane => {
                seg_has_effect = true;
                if r == Rune::Shield {
                    total_shield_count += 1;
                    seg_has_non_warp_effect = true;
                    if !is_consec && (seg_used_bits & rune_bit(Rune::Shield)) == 0 {
                        seg_effect_count += 1;
                    }
                } else if r == Rune::Heal {
                    total_heal_count += 1;
                    seg_has_non_warp_effect = true;
                    if !is_consec && (seg_used_bits & rune_bit(Rune::Heal)) == 0 {
                        seg_effect_count += 1;
                    }
                } else if r == Rune::Warp {
                    seg_has_warp = true;
                    if seg_has_non_warp_effect && !is_consec {
                        seg_effect_count += 1;
                    }
                } else {
                    seg_has_non_warp_effect = true;
                    if !is_consec {
                        seg_effect_count += 1;
                    }
                }
                seg_used_bits |= rune_bit(r);
            }
            RuneCategory::Manipulation => {
                seg_has_effect = true;
                seg_has_non_warp_effect = true;
                if !is_consec {
                    seg_manip_count += 1;
                }
                seg_used_bits |= rune_bit(r);
            }
            RuneCategory::Trigger => {
                if !is_consec {
                    trigger_count += 1;
                    seg_has_delivery = false;
                    seg_has_effect = false;
                    seg_has_non_warp_effect = false;
                    seg_has_warp = false;
                    seg_effect_count = 0;
                    seg_manip_count = 0;
                    seg_used_bits = 0;
                    seg_mod_count = 0;
                }
            }
            RuneCategory::Modifier => {
                if !is_consec {
                    seg_mod_count += 1;
                }
                seg_used_bits |= rune_bit(r);
            }
        }
    }

    let cur_cost = estimate_partial_mana(&buf.runes).clamp(6.0, 240.0);

    if seg_has_effect && buf.global_cd <= 0.0 && current_mana >= cur_cost {
        mask[1] = true;
    }

    let block_more_runes = seg_has_effect && cur_cost > current_mana + 35.0;

    if !block_more_runes && buf.channel_cd == 0 && cur_len < max_len {
        let remaining_after = max_len - cur_len - 1;
        let mana_cap = max_mana * 0.95;

        for (i, &r) in Rune::ALL.iter().enumerate() {
            let is_consec = last_rune == r;
            let allowed_cat = if is_consec {
                if consecutive_run_len >= MAX_RESONANCE_TIER as usize {
                    false
                } else {
                    match r.category() {
                        RuneCategory::Delivery => !seg_has_effect && remaining_after >= 1,
                        RuneCategory::Trigger => {
                            !seg_has_delivery
                                && !seg_has_effect
                                && seg_mod_count == 0
                                && remaining_after >= 1
                        }
                        RuneCategory::Modifier => seg_has_effect || remaining_after >= 1,
                        RuneCategory::Elemental | RuneCategory::Arcane => {
                            if r == Rune::Shield {
                                seg_manip_count == 0 && total_shield_count < 4
                            } else if r == Rune::Heal {
                                seg_manip_count == 0 && total_heal_count < 4
                            } else {
                                seg_manip_count == 0
                            }
                        }
                        RuneCategory::Manipulation => seg_effect_count == 0,
                    }
                }
            } else {
                match r.category() {
                    RuneCategory::Delivery => {
                        !seg_has_delivery && !seg_has_effect && remaining_after >= 1
                    }
                    RuneCategory::Modifier => {
                        seg_mod_count < 2
                            && (seg_used_bits & rune_bit(r)) == 0
                            && (seg_has_effect || remaining_after >= 1)
                    }
                    RuneCategory::Elemental | RuneCategory::Arcane => {
                        if r == Rune::Warp {
                            !seg_has_warp && seg_effect_count < 2
                        } else if r == Rune::Shield {
                            seg_manip_count == 0
                                && total_shield_count < 4
                                && (seg_used_bits & rune_bit(Rune::Shield)) == 0
                                && seg_effect_count < 2
                        } else if r == Rune::Heal {
                            seg_manip_count == 0
                                && total_heal_count < 4
                                && (seg_used_bits & rune_bit(Rune::Heal)) == 0
                                && seg_effect_count < 2
                        } else {
                            seg_manip_count == 0
                                && seg_effect_count < 2
                                && (seg_used_bits & rune_bit(r)) == 0
                        }
                    }
                    RuneCategory::Manipulation => {
                        seg_manip_count < 3
                            && seg_effect_count == 0
                            && (seg_used_bits & rune_bit(r)) == 0
                    }
                    RuneCategory::Trigger => {
                        // Forbid starting a new Trigger on the last 2 slots (len >= max_len - 2) since Trigger -> Effect needs >= 2 slots
                        seg_has_effect && trigger_count < 5 && remaining_after >= 2
                    }
                }
            };
            if !allowed_cat {
                continue;
            }
            // On the final slot (len == max_len - 1), only allow runes that leave the compiled spell valid for CAST
            if remaining_after == 0 {
                let mut tmp = [Rune::SelfCast; MAX_SPELL_RUNES];
                tmp[..cur_len].copy_from_slice(&buf.runes);
                tmp[cur_len] = r;
                if compile_spell(&tmp[..cur_len + 1]).is_err() {
                    continue;
                }
            }
            let new_mana = estimate_mana_with_extra(&buf.runes, Some(r));
            if new_mana <= mana_cap {
                mask[3 + i] = true;
            }
        }
    }

    mask
}


impl Rune {
    /// Concise T2 -> T4 Resonance evolution summary for the GUI Grimoire tab (0% headless overhead).
    pub const fn resonance_desc(self) -> &'static str {
        match self {
            // 1. Delivery (14)
            Rune::SelfCast => "T2: +15% aura/radius & push | T3: clears 1 close projectile (<42px) | T4: 0.15s cast barrier + 1.25x aura",
            Rune::Touch => "T2: 1.3x melee reach | T3: piercing shock-cone | T4: 1.65x wave destroying enemy projectiles in cone",
            Rune::Bolt => "T2: 1.2x fast dart | T3: rail lance (+1 pierce, low gravity) | T4: hyper-lance with impact shockwave",
            Rune::Beam => "T2: wider +25% Beam Clash | T3: burns/cuts surface terrain | T4: Astral Hyperbeam (1.6x width, clash dominance, end blast)",
            Rune::Orb => "T2: larger sphere pulling particles | T3: plasma orb pulsing sparks | T4: Star Core with enemy gravity & expire blast",
            Rune::Zone => "T2: larger & longer | T3: -20% tick interval + Dispel resist | T4: Fortress Zone with double cast pulse",
            Rune::Orbit => "T2: 2 orbiting spheres | T3: 3 fast spheres | T4: 4 interceptor spheres (each blocks 1 small projectile)",
            Rune::RuneTrap => "T2: wider trigger & fast arm | T3: stealth mine + stronger blast | T4: Cataclysm Seal (double blast +0.25s)",
            Rune::Meteor => "T2: 2 spread meteors | T3: 3 meteors, wider crater | T4: Meteor Shower (4 cascading meteors, heavy core finale)",
            Rune::Tether => "T2: longer, stronger pull | T3: +35% Fire/Lightning conduction | T4: Astral Harpoon (yanks target + snap micro-stun)",
            Rune::Nova => "T2: wider wave & knockback | T3: blows away light projectiles | T4: Double Super-Nova (second imploding ring +0.20s)",
            Rune::Boomerang => "T2: wider arc & longer hover | T3: +35% return dmg & Gather | T4: Cyclone Boomerang (spark ring + pierces 1 thin wall)",
            Rune::Prism => "T2: +20% refracted power | T3: splits into 4 aimed rays | T4: Crystal Prism (longer life + 5-ray refraction)",
            Rune::Obelisk => "T2: 95 HP, 0.85s fire | T3: 125 HP, 0.72s, spawn shield-flash | T4: Citadel Obelisk (155 HP, 0.60s, explodes on death)",
            // 2. Triggers (6)
            Rune::OnHit => "T2: +25% next segment power | T3: triggers on shield/golem (+40%) | T4: Resonant Strike (+55% power + local splash)",
            Rune::OnExpire => "T2: +25% expire blast | T3: +45% power & +25% radius | T4: Final Detonation (+65% power + knockback flash)",
            Rune::Delay => "T2: +25% charged blast | T3: +45% + pull pulse 0.15s prior | T4: Chrono-Bomb (+70% power & wider radius)",
            Rune::Pulse => "T2: +1 extra pulse | T3: +2 pulses with expanding radius | T4: Pulsar (+3 accelerated pulses)",
            Rune::Chain => "T2: up to 3 hops, +25% range | T3: 4 hops, less falloff | T4: Storm Chain (5 hops incl. golems/obelisks/metal)",
            Rune::OnShieldBreak => "T2: +35% shield dmg + bonus | T3: 0.6s shield lockout on break | T4: Bastion Breaker (1.8x shield dmg + shockwave)",
            // 3. Modifiers (15)
            Rune::Amplify => "T2-T4: Resonance power curve (1.96x/2.29x/2.57x) + T3/T4 radius & speed boost",
            Rune::Aoe => "T2-T4: expanded blast radius (2.00x/2.40x/2.80x) + T4 outer shock-ripple",
            Rune::Split => "T2: 3 projectiles | T3: 4 projectiles | T4: 5 focused fan projectiles",
            Rune::Accelerate => "T2: 1.45x speed | T3: 1.80x + kinetic knockback | T4: 2.20x hyper-boost + sonic boom",
            Rune::Homing => "T2: tighter turn rate | T3: longer lock & wider angle | T4: Absolute Guidance (evades small cover)",
            Rune::Bounce => "T2: +2 bounces (+10%/hit) | T3: +4 bounces (+15%/hit) | T4: Ricochet Storm (+6 bounces, enemy auto-lead)",
            Rune::Pierce => "T2: pierces 2 targets | T3: pierces 3 + ignores debris drag | T4: Piercing Lance (4 targets + thin terrain)",
            Rune::HeavyArc => "T2: heavier mass & crater | T3: stronger knockback & chunks | T4: Siege Shell (seismic landing shock)",
            Rune::Duration => "T2-T4: extended lifetime (1.45x/1.85x/2.25x, Shield anti-turtle cap preserved)",
            Rune::Sticky => "T2: stronger hold + micro-slow | T3: longer stick + blast bonus | T4: Parasite Seal (pulses once before blast)",
            Rune::Proximity => "T2: 75px sensor, faster arm | T3: 95px + dash toward target | T4: 115px + focused directional blast",
            Rune::Phase => "T2: 0.88x wall dmg | T3: 1.00x full wall dmg | T4: Phantom Pierce (1.12x dmg after passing solid wall)",
            Rune::Cluster => "T2: 5 bomblets | T3: 6 wider bomblets | T4: 8 double-bouncing bomblets",
            Rune::Sacrifice => "T2: 14% max HP/-42% MP/+45% pwr | T3: 18% max HP/-50% MP/+62% pwr | T4: Blood Pact (22% max HP/-58% MP/+80% pwr + haste)",
            Rune::AstralEcho => "T2: 0.85s echo (+20% pwr) | T3: 1.0x full power + aim adjust | T4: Twin Astral Echo (0.65s & 1.15s)",
            // 4. Elemental & Force (18)
            Rune::Fire => "T2: intense Burn | T3: Blue Fire (fast melt/ignite) | T4: White-Violet Starfire Plasma (flash steam & melt)",
            Rune::Water => "T2: stronger jet & volume | T3: High-Pressure Geyser (extinguishes lava/acid) | T4: Abyssal Flood (heavy Wet & void wash)",
            Rune::Ice => "T2: stronger slow & freeze | T3: Diamond Frost (crystal shards) | T4: Absolute Zero (mass freeze + shard burst)",
            Rune::Lightning => "T2: faster bolt, wider conduct | T3: High-Voltage Arc (hops target/metal) | T4: Crimson-Gold Ball Lightning (hovering zaps)",
            Rune::Earth => "T2: denser stone & chunk | T3: Ironstone Monolith (high HP/force) | T4: Obsidian Colossus (massive fortified chunk)",
            Rune::Wind => "T2: stronger gust | T3: Storm Gale (deflects projectiles/chunks) | T4: Hurricane Vortex (sweeps foes to void)",
            Rune::GravityWell => "T2: wider pull & force | T3: pulls debris & enemy projectiles | T4: Singularity Well (implosion burst on expire)",
            Rune::Acid => "T2: faster corrosion & burn | T3: Neon Acid (eats cover/obelisks/golems) | T4: Corrosive Flood (dissolves platforms)",
            Rune::Shatter => "T2: stronger chunk/ice break | T3: turns broken blocks into aimed shards | T4: Shatter Cataclysm (mass brittle shatter)",
            Rune::ForcePush => "T2: stronger push & arc | T3: reflects projectiles/chunks at 1.35x | T4: Tectonic Push (high Wall Slam / Void KO)",
            Rune::Oil => "T2: larger sticky slick | T3: Napalm Pitch (high OIL BLAST dmg) | T4: Black Deluge (wide chain-ignition)",
            Rune::Smoke => "T2: denser wider veil | T3: wind-resistant + caster haste inside | T4: Shadow Mist (hides arcs & slows enemies)",
            Rune::Magnet => "T2: stronger metal/bolt pull | T3: hijacks enemy metal chunks | T4: Electromagnetic Storm (sparks on impact)",
            Rune::Quake => "T2: longer stronger tremor | T3: launches chunks & breaks ice bridges | T4: Earth Rift (double quake, deep rupture)",
            Rune::FrostSpike => "T2: taller tougher spikes | T3: 3 cascading spikes along aim | T4: Ice Bastille (5 spikes shattering into shards)",
            Rune::BlackHole => "T2: wider devour vortex | T3: stronger Supernova end-blast | T4: Event Horizon (gold-violet max devour singularity)",
            Rune::Maelstrom => "T2: faster wider funnel | T3: sucks small projectiles into vortex | T4: Primal Cyclone (giant elemental tornado)",
            Rune::WorldSlash => "T2: 480px wider cut | T3: -15% telegraph, deep collapse | T4: Dimension Slash (540px crimson-gold cross/wide rift)",
            // 5. Arcane & Sustain (21)
            Rune::Heal => "T2: 1.75x heal | T3: 2.35x + Wet/Burn/Acid cleanse | T4: 2.85x Ascended restoration + cleanse",
            Rune::Siphon => "T2: +15% lifesteal & radius | T3: +30% lifesteal | T4: +45% lifesteal & wide crimson drain",
            Rune::Shield => "T2: 1.75x sapphire aegis | T3: 2.35x amethyst ward | T4: 2.85x Imperial Bastion (gold-violet + 50% fluid KB damp)",
            Rune::Reflect => "T2: longer window, +20% speed | T3: +35% power + auto-aim | T4: Absolute Mirror (360° aura, +50% power)",
            Rune::Cleanse => "T2: 1.2s debuff immunity | T3: +12 MP per debuff cleansed | T4: Astral Cleanse (2.0s immunity + radial push)",
            Rune::Warp => "T2: Phase Blink (longer, 0.20s i-frames) | T3: Rift Dash (damaging line) | T4: Astral Singularity (dual shockwave, clears shots)",
            Rune::Swap => "T2: longer range + 0.20s enemy slow | T3: caster landing mini-shield | T4: Spatial Inversion (arcane blast at old spot)",
            Rune::ManaDrain => "T2: 1.5x mana steal | T3: 2.0x + 1.5s regen slow | T4: 2.5x mana siphon + 1.5s regen suppression",
            Rune::ManaFont => "T2: 175 MP Overcharge | T3: 190 MP +1.5s duration | T4: Font of Eternity (205 MP, rapid regen, gold halo)",
            Rune::Dispel => "T2: wider radius, strong vs Zones/Obelisks | T3: strips Overcharge/Haste (+15 MP) | T4: Total Dispel (shatters T4 Shield & Domain)",
            Rune::Stasis => "T2: larger time dome | T3: 6x slow on projectiles/chunks | T4: Chrono-Singularity (8x freeze + caster exit haste)",
            Rune::Jinx => "T2: 0.95s weave lock | T3: burns 15 MP on interrupt | T4: Curse of Silence (1.25s lock + steals 20 MP)",
            Rune::Decoy => "T2: smarter longer clone | T3: blinding smoke+spark burst on death | T4: Phantom Twin (2 hits + counter-pulse)",
            Rune::Anchor => "T2: longer mark + 0.25s i-frames | T3: +20 HP & +15 MP on recall | T4: Anchor of Fate (arrival shockwave + cleanse)",
            Rune::Portal => "T2: Flux Gate (wider, 1.35x speed) | T3: Supercharged Rift (+25% pwr, 1.55x, pull) | T4: Dimensional Nexus (splits shots x2)",
            Rune::Rewind => "T2: 75% HP restore / 2.4s push | T3: self-rewind cleanses debuffs | T4: Time Loop (85% HP + 30% spent mana)",
            Rune::Mimic => "T2: -45% MP, +15% power | T3: -55% MP, +30% power | T4: Archmage Mirror (+45% power & +1 Resonance tier)",
            Rune::SpiritWalk => "T2: 2.1s phase & faster | T3: stronger exit shockwave & crater | T4: Phantom Lord (2.5s, fluid immunity, explosive exit)",
            Rune::Domain => "T2: 390px, stronger elem | T3: longer + owner haste/regen | T4: Supreme Domain (440px, +20% own spell power inside)",
            Rune::Devour => "T2: 140° cone, more MP/HP | T3: devours chunks & fluids | T4: Insatiable Abyss (200° vortex + scaled counter-pulse)",
            Rune::ChronoHaste => "T2: 1.65x move, 2.2x CD | T3: 1.75x move + mana regen | T4: Time Leap (1.85x move, 2.6x CD, gold afterimages)",
            // 6. Physical Manipulation (10)
            Rune::Gather => "T2: wider pull radius | T3: faster dense core collapse | T4: Elemental Convergence (pulls small projectiles)",
            Rune::Hurl => "T2: faster throw & bigger chunk | T3: hurls up to 2 chunks | T4: Titanic Throw (fortified monolith + sparks)",
            Rune::Transmute => "T2: wider conversion radius | T3: sharper ice / conductive metal | T4: Grand Alchemy (mass hostile fluid conversion)",
            Rune::Redirect => "T2: wider hijack, +20% speed | T3: redirects chunks (+30% pwr) | T4: Absolute Control (snaps whole group to cursor)",
            Rune::Levitator => "T2: wider stronger lift | T3: lifts enemies (anti-ground) | T4: Zero-G Vortex (lifts then slams down)",
            Rune::Pulverize => "T2: 24 Debris / denser chunk | T3: aimed cone of shards | T4: Atomic Shatter (turns walls/chunks into shard storm)",
            Rune::Multiply => "T2: 2.3x clone (cap +110) | T3: 2.7x (+140, boost) | T4: Elemental Avalanche (3.0x, cap +170)",
            Rune::Golem => "T2: 135 HP, stronger ram | T3: 175 HP, blocks heavy shots | T4: Titanic Golem (220 HP, gold runes, ram shockwave)",
            Rune::Architect => "T2: wider tougher wall/bridge | T3: reinforced metal/ice HP | T4: Architect Citadel (multi-layer fortified arch)",
            Rune::Solidify => "T2: wider crystallization | T3: created chunks launch at foe | T4: Crystallize Being (mass fluid->chunk launch)",
            // 7. v4.0.0 World Runes & Reactions (4)
            Rune::Briar => "T2: sturdy vine bridge/barrier intercepting light shots + Root 1.0s | T3: creeping thorn tendrils dealing bleed | T4: Ancient Bramble fortress erupting in blue hellfire when ignited",
            Rune::SoulLink => "T2: 45% dmg transfer, 5.5s, 420px | T3: 55% + mirrors Burn/Slow/Acid debuffs | T4: Karmic Chain linking up to 3 targets (60% transfer, 6.5s)",
            Rune::NullField => "T2: erases light enemy shots & dampens enemy Zones | T3: 0.3x enemy mana regen + blocks new Shields | T4: Absolute Null severing enemy Beams & disabling Obelisks",
            Rune::Catalyst => "T2: detonates ALL active statuses (+35% power, 110px) | T3: chain detonation spreading element to neighbors (140px) | T4: Resonant Cataclysm double wave (+0.18s) & shield shred (170px)",
        }
    }
}

/// Static encyclopedia metadata for the GUI Grimoire tab (0% headless overhead).
#[derive(Debug, Clone, Copy)]
pub struct RuneMeta {
    pub cooldown: &'static str,
    pub description: &'static str,
    pub synergy: &'static str,
}

impl Rune {
    pub const fn meta(self) -> RuneMeta {
        match self {
            // 1. Delivery (13)
            Rune::SelfCast => RuneMeta {
                cooldown: "-",
                description: "Targets the caster directly for instant self-buffs, sustain, or point-blank manipulations.",
                synergy: "Core opener for Shield, Heal, Reflect, Cleanse, ManaFont, Warp & Gather.",
            },
            Rune::Touch => RuneMeta {
                cooldown: "-",
                description: "Short-range melee strike (84 px) with 1.45x power bonus and high impact force.",
                synergy: "Pairs with Siphon, ForcePush, Shatter, or Stasis in close quarters.",
            },
            Rune::Bolt => RuneMeta {
                cooldown: "-",
                description: "Fast directional projectile (720 px/s) carrying attached elemental and arcane effects.",
                synergy: "Universal delivery; combines cleanly with Homing, Pierce, Split, or Sticky.",
            },
            Rune::Beam => RuneMeta {
                cooldown: "-",
                description: "Telegraphed (0.12s) energy ray active for 0.22s; clashes physically with enemy Beams or refracts off Prisms.",
                synergy: "Devastating with Lightning vs Wet targets or bounced through Prism.",
            },
            Rune::Orb => RuneMeta {
                cooldown: "-",
                description: "Slow heavy sphere (280 px/s, large radius) ideal for area control and multi-hit trails.",
                synergy: "Strong with Pulse, GravityWell, Acid, or Oil to carpet platforms.",
            },
            Rune::Zone => RuneMeta {
                cooldown: "-",
                description: "Persistent ground/air field at cursor that pulses effects repeatedly over time.",
                synergy: "Deploys ManaFont Ley-Lines, Heal fields in 2v2, or Acid/Fire traps.",
            },
            Rune::Orbit => RuneMeta {
                cooldown: "-",
                description: "Spawns rotating arcane satellites around the caster that strike nearby foes.",
                synergy: "Defensive screen with Ice, Lightning, or Shield-breaking payloads.",
            },
            Rune::RuneTrap => RuneMeta {
                cooldown: "-",
                description: "Arms an anchored mine that detonates when an enemy enters its trigger radius.",
                synergy: "Deadly with Proximity, Shatter, Oil + Fire, or Quake.",
            },
            Rune::Meteor => RuneMeta {
                cooldown: "-",
                description: "Calls a heavy falling sky projectile over walls directly onto the cursor.",
                synergy: "Bypasses cover; synergizes with Aoe, Cluster, Fire, or Earth.",
            },
            Rune::Tether => RuneMeta {
                cooldown: "-",
                description: "Fires an elastic harpoon linking caster/target that conducts Fire and Lightning.",
                synergy: "Locks mobile foes and amplifies Lightning/Fire conduction damage.",
            },
            Rune::Nova => RuneMeta {
                cooldown: "-",
                description: "360-degree expanding shockwave pushing particles, chunks, and nearby mages.",
                synergy: "Instant peel with ForcePush, FrostSpike, or 2v2 AoE Heal.",
            },
            Rune::Boomerang => RuneMeta {
                cooldown: "-",
                description: "Curved returning projectile that hovers at apex and can Gather matter on return.",
                synergy: "Hits around corners; great with Ice, Pierce, or Gather.",
            },
            Rune::Prism => RuneMeta {
                cooldown: "-",
                description: "Places a crystal node (up to 2) that splits incoming Beams into 3 refracted rays.",
                synergy: "Enables around-cover Beam + Lightning ricochet geometry.",
            },

            // 2. Triggers (6)
            Rune::OnHit => RuneMeta {
                cooldown: "-",
                description: "Chains a follow-up spell segment immediately when the parent delivery hits.",
                synergy: "Classic combo builder: Bolt -> Water -> OnHit -> Lightning.",
            },
            Rune::OnExpire => RuneMeta {
                cooldown: "-",
                description: "Triggers a follow-up segment when a projectile, zone, or orb expires.",
                synergy: "Turns missed shots or expiring Zones into secondary AoE bursts.",
            },
            Rune::Delay => RuneMeta {
                cooldown: "-",
                description: "Holds the next spell segment for a timed detonation fuse.",
                synergy: "Pairs with Sticky + Fire/Shatter for delayed walking bombs.",
            },
            Rune::Pulse => RuneMeta {
                cooldown: "-",
                description: "Emits periodic sub-casts along a projectile's flight path or zone lifetime.",
                synergy: "Creates trailing walls of Fire, Oil, Smoke, or Ice.",
            },
            Rune::Chain => RuneMeta {
                cooldown: "-",
                description: "Arcs the next segment from the struck target to another nearby enemy.",
                synergy: "High value in 2v2 and 4-Mage FFA with Lightning or Acid.",
            },
            Rune::OnShieldBreak => RuneMeta {
                cooldown: "-",
                description: "Fires a bonus punishing segment when breaking an enemy Shield, Barrier, or Reflect.",
                synergy: "Hard counter to defensive turtling; pair with Dispel or Acid.",
            },

            // 3. Modifiers (14)
            Rune::Amplify => RuneMeta {
                cooldown: "-",
                description: "Boosts segment power, damage, and healing/shield cap at higher mana cost.",
                synergy: "Raises Self Shield cap to 130 HP and empowers ManaFont Overcharge.",
            },
            Rune::Aoe => RuneMeta {
                cooldown: "-",
                description: "Expands blast radius and crater carving size of the attached segment.",
                synergy: "Core for Meteor, Shatter, Quake, and multi-target Dispel.",
            },
            Rune::Split => RuneMeta {
                cooldown: "-",
                description: "Splits a delivery into a 3-way fan spread for wider coverage.",
                synergy: "Dominates close-to-mid range with Bolt, Beam, or Homing.",
            },
            Rune::Accelerate => RuneMeta {
                cooldown: "-",
                description: "Greatly increases projectile speed for harder-to-dodge snipes.",
                synergy: "Ideal for Bolt + Lightning, Jinx interrupts, and long-range pokes.",
            },
            Rune::Homing => RuneMeta {
                cooldown: "-",
                description: "Curves projectiles mid-flight toward the nearest enemy mage.",
                synergy: "Reliable pressure with Bolt + Siphon, Fire, or Acid.",
            },
            Rune::Bounce => RuneMeta {
                cooldown: "-",
                description: "Ricochets projectiles off solid terrain instead of detonating on first wall.",
                synergy: "Reaches enemies behind Spire columns and Vault ceilings.",
            },
            Rune::Pierce => RuneMeta {
                cooldown: "-",
                description: "Allows projectiles to pass through targets and hit multiple mages in line.",
                synergy: "Shines in 2v2/FFA corridors and against Decoy illusions.",
            },
            Rune::HeavyArc => RuneMeta {
                cooldown: "-",
                description: "Adds strong gravity arc and extra impact weight to lob over obstacles.",
                synergy: "Pairs with Earth, Lava/Oil payloads, and Cluster.",
            },
            Rune::Duration => RuneMeta {
                cooldown: "-",
                description: "Extends lifetime of Zones, Shields (up to 4.4s), and persistent fields.",
                synergy: "Amplifies Self -> Shield, Self -> Heal, and Zone -> ManaFont.",
            },
            Rune::Sticky => RuneMeta {
                cooldown: "-",
                description: "Adheres the projectile to an enemy mage or TerrainChunk before detonation.",
                synergy: "Signature combo: Bolt -> Sticky -> Fire -> Delay -> Shatter.",
            },
            Rune::Proximity => RuneMeta {
                cooldown: "-",
                description: "Detonates projectiles automatically when passing within 55 px of a foe.",
                synergy: "Turns near-misses into guaranteed AoE hits.",
            },
            Rune::Phase => RuneMeta {
                cooldown: "-",
                description: "Phases Bolts/Beams straight through solid walls at 0.75x damage.",
                synergy: "Punishes mages hiding behind thick stone cover.",
            },
            Rune::Cluster => RuneMeta {
                cooldown: "-",
                description: "Splits on impact into 4 falling sub-munitions carpeting the area.",
                synergy: "Massive terrain destruction with Fire, Acid, or Earth.",
            },
            Rune::Sacrifice => RuneMeta {
                cooldown: "-",
                description: "Pays 9% max HP (14%/18%/22% at T2-T4, ignores Shield, anti-suicide guard at +12% max HP) for -32%/-42%/-50%/-58% mana & +28%/+45%/+62%/+80% power.",
                synergy: "Honest HP-scaled burst enabler for long combos; T4 Blood Pact adds a brief haste surge.",
            },

            // 4. Elemental & Force (15)
            Rune::Fire => RuneMeta {
                cooldown: "-",
                description: "Deals burn damage, raises local temperature, ignites Wood and Oil puddles.",
                synergy: "Fire + Wind weaves BlueFire; Fire + Oil triggers chain OIL BLAST!",
            },
            Rune::Water => RuneMeta {
                cooldown: "-",
                description: "Pours continuous fluid applying Wet, extinguishing Fire, and cooling Lava into Stone.",
                synergy: "Wet targets take critical Lightning damage; Water + Ice freezes terrain.",
            },
            Rune::Ice => RuneMeta {
                cooldown: "-",
                description: "Chills and freezes Wet foes, builds slippery Ice platforms, spawns IceShards.",
                synergy: "Combos with Water for hard Freeze and Transmute -> Hurl IceShards.",
            },
            Rune::Lightning => RuneMeta {
                cooldown: "-",
                description: "High-speed electric burst conducting through Metal, Water, and Tether links.",
                synergy: "Crits Wet targets; conducts through Metal chunks and Magnet fields.",
            },
            Rune::Earth => RuneMeta {
                cooldown: "-",
                description: "Spawns physical Stone/Magma TerrainChunks and solidifies terrain walls.",
                synergy: "Earth + Fire forms Magma boulders; fuels Gather/Hurl/Pulverize.",
            },
            Rune::Wind => RuneMeta {
                cooldown: "-",
                description: "Injects directional wind currents pushing particles, smoke, and airborne mages.",
                synergy: "Wind + Fire weaves BlueFire; deflects slow Orbs and clouds.",
            },
            Rune::GravityWell => RuneMeta {
                cooldown: "-",
                description: "Pulls mages, projectiles, fluids, and chunks into a crushing vortex.",
                synergy: "Sets up guaranteed Meteor, Quake, or Lava/Acid puddle traps.",
            },
            Rune::Acid => RuneMeta {
                cooldown: "-",
                description: "Corrodes Stone/Metal terrain, applies Corroded DoT, deals 1.4x damage to Shields.",
                synergy: "Primary anti-Shield and terrain-melting counter.",
            },
            Rune::Shatter => RuneMeta {
                cooldown: "-",
                description: "Violently carves craters and fractures terrain into falling TerrainChunks.",
                synergy: "Triggers STRUCTURE COLLAPSED! and drops foes into lava/void.",
            },
            Rune::ForcePush => RuneMeta {
                cooldown: "-",
                description: "Delivers violent knockback to mages and deflects enemy projectiles.",
                synergy: "Slams foes into walls (WALL SLAM!) or off Shattered Sky Islands.",
            },
            Rune::Oil => RuneMeta {
                cooldown: "-",
                description: "Pours heavy viscous oil slowing movement 0.48x & jumps 0.60x.",
                synergy: "Ignites from Fire, Lightning, or Sparks into massive OIL BLAST!",
            },
            Rune::Smoke => RuneMeta {
                cooldown: "-",
                description: "Releases buoyant stealth smoke occluding enemy LOS and LocalGrid Ch7.",
                synergy: "Breaks enemy lock-on and covers Heal, Warp, or ManaFont casts.",
            },
            Rune::Magnet => RuneMeta {
                cooldown: "-",
                description: "Creates an electromagnetic pull attracting Metal chunks and Lightning arcs.",
                synergy: "Redirects Metal debris and amplifies Lightning strikes.",
            },
            Rune::Quake => RuneMeta {
                cooldown: "-",
                description: "Sends a ground-hugging seismic shockwave (up to 340 px) launching grounded foes.",
                synergy: "Dominates flat arenas and shatters lower supports.",
            },
            Rune::FrostSpike => RuneMeta {
                cooldown: "-",
                description: "Erupts destructible jagged Ice/Stone spikes upward from terrain.",
                synergy: "Blocks incoming Bolts while piercing and chilling enemies.",
            },

            // 5. Arcane, Sustain & Utility (14)
            Rune::Heal => RuneMeta {
                cooldown: "1.5s–2.55s",
                description: "Restores real HP (49.3 Self / 40.6 AoE, 12 MP) and stacks 1x–4x (1.00x / 1.75x / 2.35x / 2.85x); 3x–4x also cleanses Wet/Burn/Acid.",
                synergy: "Stack Self -> Heal x2–x4 for big recovery (+0.35s CD/stack); Zone/AoE -> Heal restores 2v2 allies.",
            },
            Rune::Siphon => RuneMeta {
                cooldown: "-",
                description: "Drains enemy HP and converts 45% of dealt segment damage into self-healing.",
                synergy: "Offensive sustain; pairs with Bolt -> Homing or Touch.",
            },
            Rune::Shield => RuneMeta {
                cooldown: "2.5s–3.7s",
                description: "Physical barrier (55 HP base) stacking 1x–4x (1.00x / 1.75x / 2.35x / 2.85x, +12% dur/stack); absorbs Wall Slam, TerrainChunks, fluids & Water+Lightning, blocks Wet/Oiled/Acid, and cuts fluid knockback 35%–50%.",
                synergy: "Zone/Bolt deploys Barrier Dome; countered by Acid (1.4x), Dispel, OnShieldBreak, Sacrifice & Void KO.",
            },
            Rune::Reflect => RuneMeta {
                cooldown: "2.5s",
                description: "Temporarily mirrors incoming enemy projectiles and Beams straight back at the caster.",
                synergy: "Punishes predictable Bolt/Beam spam; pair with SelfCast.",
            },
            Rune::Cleanse => RuneMeta {
                cooldown: "4.5s",
                description: "Purges Burning, Wet, Frozen, Corroded, Silenced, Oiled, Jinx + 1.5s immunity.",
                synergy: "Masked without active debuffs to prevent wasted casts.",
            },
            Rune::Warp => RuneMeta {
                cooldown: "-",
                description: "Self teleports safely toward cursor; Bolt/Zone warps spell origin directly to cursor.",
                synergy: "Escapes hazards/lava or drops spells behind enemy cover.",
            },
            Rune::Swap => RuneMeta {
                cooldown: "-",
                description: "Instantly exchanges arena positions with the struck enemy mage.",
                synergy: "Drops foes straight into Lava, Acid, or over the Sky Islands void.",
            },
            Rune::ManaDrain => RuneMeta {
                cooldown: "-",
                description: "Siphons mana from the enemy mage and transfers it to the caster.",
                synergy: "Starves high-cost 10-16 rune combo weavers.",
            },
            Rune::ManaFont => RuneMeta {
                cooldown: "8.5s",
                description: "Self triggers Overcharge (+Max MP & +22 MP/s); Zone deploys a contested Ley-Line.",
                synergy: "Enables massive 10-16 rune combos; vulnerable to Dispel.",
            },
            Rune::Dispel => RuneMeta {
                cooldown: "4.5s",
                description: "Strips enemy Shield, BarrierDome, ManaFont, Overcharge, Stasis, Prism, and Decoy.",
                synergy: "Hard counter to defensive setups and Ley-Line camping.",
            },
            Rune::Stasis => RuneMeta {
                cooldown: "6.0s",
                description: "Deploys a chrono dome slowing projectiles, physics, and mages inside by 4x.",
                synergy: "Freezes incoming lethal bursts and traps enemies in place.",
            },
            Rune::Jinx => RuneMeta {
                cooldown: "4.0s",
                description: "Forces an enemy CLEAR and locks their rune weaving for 0.70s.",
                synergy: "Interrupts deep 6-16 rune enemy spell charges.",
            },
            Rune::Decoy => RuneMeta {
                cooldown: "6.5s",
                description: "Spawns an arcane illusion mimicking the caster in enemy vision until struck.",
                synergy: "Baits enemy Beams, Homing Bolts, and high-cost bursts.",
            },
            Rune::Anchor => RuneMeta {
                cooldown: "6.0s",
                description: "Drops a spatial recall mark; recasting recalls caster with 0.15s i-frames.",
                synergy: "Enables aggressive dives with guaranteed safe extraction.",
            },

            // 6. Physical Elemental Manipulators (7)
            Rune::Gather => RuneMeta {
                cooldown: "-",
                description: "Pulls nearby fluid particles and TerrainChunks into an orbiting payload.",
                synergy: "Core opener for Gather -> Transmute -> Hurl combos.",
            },
            Rune::Hurl => RuneMeta {
                cooldown: "-",
                description: "Launches gathered chunks/particles (or rips a fresh chunk) at high velocity.",
                synergy: "Low-mana (~20 MP) heavy physical finisher when low on mana.",
            },
            Rune::Transmute => RuneMeta {
                cooldown: "-",
                description: "Converts nearby matter (Water -> IceShards, Stone -> Magma, Oil -> Fire).",
                synergy: "Grandmaster combo: Water -> Gather -> Transmute -> Hurl.",
            },
            Rune::Redirect => RuneMeta {
                cooldown: "-",
                description: "Bends trajectories of incoming projectiles and flying chunks toward cursor.",
                synergy: "Turns enemy artillery back against them without Shield CD.",
            },
            Rune::Levitator => RuneMeta {
                cooldown: "3.5s",
                description: "Creates an anti-gravity field lifting mages, chunks, and fluids skyward.",
                synergy: "Sets up airborne wall slams and disrupts grounded Quakes.",
            },
            Rune::Pulverize => RuneMeta {
                cooldown: "-",
                description: "Shatters TerrainChunks into 18 Debris shards or compresses >=15 particles into a chunk.",
                synergy: "Feeds Hurl when no solid chunks are nearby.",
            },
            Rune::Multiply => RuneMeta {
                cooldown: "4.5s",
                description: "Doubles nearby elemental particles (up to +80 cap) for overwhelming floods.",
                synergy: "Floods arenas with Oil, Acid, Water, or Lava.",
            },
            // 7. v3.7.0 Mythic Runes (15)
            Rune::Obelisk => RuneMeta {
                cooldown: "8.0s",
                description: "Summons a floating destructible Obelisk (65 HP, 6.0s, max 1) that auto-fires stored effects every 1.0s (up to 5 shots) at the nearest visible foe.",
                synergy: "Turret pressure with Ice, Lightning, or Acid; countered by Smoke stealth or Dispel.",
            },
            Rune::AstralEcho => RuneMeta {
                cooldown: "5.5s",
                description: "Leaves a spectral echo at cast point that replays this spell segment 1.1s later toward your live cursor (non-recursive, max 1).",
                synergy: "Creates crossfire pincers with Bolt, WorldSlash, or Meteor.",
            },
            Rune::BlackHole => RuneMeta {
                cooldown: "9.0s",
                description: "Drifts toward cursor (2.5s), pulling mages while devouring solid terrain, chunks, fluids, and enemy projectiles into absorbed_mass (cap 100) before a Supernova blast.",
                synergy: "Combos with GravityWell, Shatter, or TerrainChunk storms for massive Supernova blasts.",
            },
            Rune::Maelstrom => RuneMeta {
                cooldown: "8.0s",
                description: "Launches a roaming tornado (4.2s) lifting mages, chunks, and fluids while mutating from absorbed Fire/Oil, Water/Lightning, or Acid.",
                synergy: "Feed with Fire/Oil for a Flame Cyclone, Water/Lightning for Storm Arcs, or Acid.",
            },
            Rune::WorldSlash => RuneMeta {
                cooldown: "6.5s",
                description: "Telegraphs a 420 px dimensional rift (0.35s) then snaps shut, slicing a 10 px cut through solid terrain (triggering collapses), BarrierDomes, and projectiles.",
                synergy: "Cuts supports to trigger STRUCTURE COLLAPSED!; counterable via Warp, SpiritWalk, or Rewind.",
            },
            Rune::Portal => RuneMeta {
                cooldown: "7.0s",
                description: "Opens linked entry/exit portals (6.5s, 0.25s entity CD) that teleport projectiles, Beams, chunks, fluids, and mages while preserving momentum.",
                synergy: "Flanks cover with Beam/Bolt or redirects enemy artillery and lava floods.",
            },
            Rune::Rewind => RuneMeta {
                cooldown: "8.5s",
                description: "Self rewinds caster 2.5s back restoring 65% of lost HP (+knockback pulse); Bolt/Zone/Touch rewinds enemy 2.0s back without healing.",
                synergy: "Clutch sustain escape or yanking fleeing foes back into hazards.",
            },
            Rune::Mimic => RuneMeta {
                cooldown: "6.5s",
                description: "Replays the last enemy-cast spell (2-16 runes, -35% mana) toward your cursor; masked until an enemy casts a valid spell.",
                synergy: "Turns enemy high-cost 10-16 rune Mythic combos right back at them.",
            },
            Rune::SpiritWalk => RuneMeta {
                cooldown: "7.5s",
                description: "Phases caster into astral form (1.8s): fly through solid terrain (except Bedrock) ignoring projectiles/Beams/fluids, then burst out with a shockwave.",
                synergy: "Hard counter to WorldSlash, BlackHole, and trapped corners.",
            },
            Rune::Domain => RuneMeta {
                cooldown: "14.0s",
                description: "Expands a 340 px physics Domain (5.0s): Wind=0.35x grav/1.65x proj, Ice=0.08x friction/1.6x Wall Slam, Fire=Steam/BlueFire, Lightning=sky bolts, Base=+18% mana & anti-Smoke.",
                synergy: "Combine with Wind, Ice, Fire, or Lightning in the same cast to rewrite arena physics.",
            },
            Rune::Devour => RuneMeta {
                cooldown: "7.0s",
                description: "Opens a 110-deg arcane funnel (1.1s) consuming enemy projectiles, Beams, chunks, and fluids for up to +50 MP, +35 HP, and a charged counter-blast.",
                synergy: "Punishes Beam/Split/Cluster spam while refilling mana and HP.",
            },
            Rune::ChronoHaste => RuneMeta {
                cooldown: "9.0s",
                description: "Accelerates movement (1.55x), all cooldown recovery (2.0x), and halves rune weaving delay (2x) for 3.5s.",
                synergy: "Enables lightning-fast 12-16 rune chains and rapid defensive resets.",
            },
            Rune::Golem => RuneMeta {
                cooldown: "9.0s",
                description: "Assembles an autonomous Stone/Ice/Metal Golem (95 HP, 10s, max 1) from nearby terrain that blocks enemy shots and rams foes (22 dmg).",
                synergy: "Living mobile shield and vanguard; shatters into elemental debris on death.",
            },
            Rune::Architect => RuneMeta {
                cooldown: "4.0s",
                description: "Constructs a solid 140x14 px beam/bridge/wall in TerrainGrid (Ice with Ice, Metal with Magnet/Lightning, else Stone).",
                synergy: "Creates instant cover, bridges over Sky Islands void, or Wall Slam backboards.",
            },
            Rune::Solidify => RuneMeta {
                cooldown: "5.5s",
                description: "Hardens up to 24 fluid particles and enemy projectiles within 160 px into real falling Ice/Magma/Stone TerrainChunks.",
                synergy: "Neutralizes incoming volleys and floods while feeding Hurl and Golem.",
            },
            Rune::Briar => RuneMeta {
                cooldown: "2.5s",
                description: "Grows living thorny Material::Briar vines across terrain or gaps, rooting enemies (0.7s–1.5s) and dealing thorn ticks.",
                synergy: "Ignites in a chain wildfire from Fire, Lava, or Lightning (BRIAR IGNITED!), or detonates via Catalyst.",
            },
            Rune::SoulLink => RuneMeta {
                cooldown: "5.0s",
                description: "Tethers enemies with a crimson soul thread (2–3 foes in team/FFA/3v1, or karmic link in 1v1), transferring 35%–60% damage non-recursively.",
                synergy: "Devastating in 2v2/FFA/3v1 focus fire; T3+ mirrors Burn, Slow, and Acid across linked foes.",
            },
            Rune::NullField => RuneMeta {
                cooldown: "5.5s",
                description: "Raises a silver-violet anti-magic dome (110–175 px) that dampens/erases enemy shots, suppresses regen/shields, and at T4 severs enemy Beams & Obelisks.",
                synergy: "Hard counter to Beam spam, Obelisk turrets, and Zone/Trap setups.",
            },
            Rune::Catalyst => RuneMeta {
                cooldown: "-",
                description: "Low base damage (6–8 HP) on clean foes, but detonates Wet, Burn/Oil, Acid, Slow/Ice, and Root/Briar into explosive elemental reactions.",
                synergy: "Premier combo finisher after Water, Fire/Oil, Acid, Ice, or Briar setups.",
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;


    #[test]
    fn test_live_grammar_mask_always_compiles() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
        let mut compiled_count = 0usize;
        for _ in 0..1000 {
            let mut buf = LiveRuneBuffer::default();
            let max_len = rng.gen_range(2..=MAX_SPELL_RUNES);
            for _step in 0..40 {
                buf.channel_cd = 0;
                buf.global_cd = 0.0;
                let mask = valid_rune_mask(&buf, 150.0, 150.0, false, max_len);
                let allowed: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter(|&(i, &ok)| ok && i != 0 && i != 2 && i != RUNE_ACTION_POP as usize)
                    .map(|(i, _)| i)
                    .collect();
                if allowed.is_empty() {
                    break;
                }
                let pick = allowed[rng.gen_range(0..allowed.len())];
                if pick == 1 {
                    let res = compile_spell(&buf.runes);
                    assert!(res.is_ok(), "Masked CAST must ALWAYS compile: {:?}", buf.runes);
                    assert!(res.unwrap().mana_cost <= 150.0);
                    compiled_count += 1;
                    break;
                } else {
                    buf.push_rune(Rune::ALL[pick - 3], max_len);
                }
            }
        }
        assert!(compiled_count >= 900, "Expected >=900 valid compiled spells, got {compiled_count}");
    }

    #[test]
    fn test_grammar_mask_no_modifier_spam_or_dangling_tail() {
        // 1. v3.9.0: Consecutive Resonance up to 4x allowed; 5th consecutive & non-consecutive duplicate blocked
        let mut buf = LiveRuneBuffer::default();
        buf.runes = vec![Rune::Bolt, Rune::Bounce];
        let mask = valid_rune_mask(&buf, 150.0, 150.0, false, 8);
        assert!(mask[3 + Rune::Bounce as usize], "Consecutive 2x Bounce Resonance must be allowed");
        assert!(mask[3 + Rune::Split as usize], "Different second modifier must still be allowed");
        buf.runes = vec![Rune::Bolt, Rune::Bounce, Rune::Split];
        let mask_nonconsec = valid_rune_mask(&buf, 150.0, 150.0, false, 8);
        assert!(!mask_nonconsec[3 + Rune::Bounce as usize], "Non-consecutive duplicate Bounce must be masked out");
        buf.runes = vec![Rune::Bolt, Rune::Bounce, Rune::Bounce, Rune::Bounce, Rune::Bounce];
        let mask_5x = valid_rune_mask(&buf, 150.0, 150.0, false, 8);
        assert!(!mask_5x[3 + Rune::Bounce as usize], "5th consecutive Bounce must be masked out");
        assert!(!mask[1], "CAST must be forbidden before an Effect is chosen");

        // 2. Max 2 modifiers per segment -> 3rd modifier forbidden, Effects allowed
        buf.runes = vec![Rune::Bolt, Rune::Bounce, Rune::Split];
        let mask2 = valid_rune_mask(&buf, 150.0, 150.0, false, 8);
        for m in Rune::MODIFIERS {
            if m != Rune::Split {
                assert!(!mask2[3 + m as usize], "3rd modifier {:?} in same segment must be forbidden", m);
            }
        }
        assert!(mask2[3 + Rune::Fire as usize], "Effect must be allowed after 2 modifiers");
        assert!(!mask2[1], "CAST must still be forbidden without Effect");

        // 3. No dangling Trigger at max_len - 1 (remaining_after == 0)
        buf.runes = vec![Rune::Bolt, Rune::Fire];
        let mask_end = valid_rune_mask(&buf, 150.0, 150.0, false, 3);
        for tr in Rune::TRIGGERS {
            assert!(!mask_end[3 + tr as usize], "Trigger {:?} must be forbidden when 0 slots remain after it", tr);
        }
        assert!(mask_end[1], "CAST must be allowed on complete segment");

        // 4. No dangling Delivery after Trigger when only 1 slot remains (remaining_after == 0 after Delivery)
        buf.runes = vec![Rune::Bolt, Rune::Fire, Rune::OnExpire];
        let mask_trig = valid_rune_mask(&buf, 150.0, 150.0, false, 4);
        assert!(!mask_trig[1], "CAST must be forbidden on dangling Trigger");
        for d in Rune::DELIVERIES {
            assert!(!mask_trig[3 + d as usize], "Delivery {:?} must be forbidden with no slot left for Effect", d);
        }
        for m in Rune::MODIFIERS {
            assert!(!mask_trig[3 + m as usize], "Modifier {:?} must be forbidden with no slot left for Effect", m);
        }
        assert!(mask_trig[3 + Rune::Lightning as usize], "Direct Effect after Trigger must be allowed in final slot");

        // 5. After Trigger in a new segment, modifier counter resets so Bounce is allowed again
        buf.runes = vec![Rune::Bolt, Rune::Bounce, Rune::Fire, Rune::OnHit];
        let mask_new_seg = valid_rune_mask(&buf, 150.0, 150.0, false, 8);
        assert!(mask_new_seg[3 + Rune::Bounce as usize], "Modifier set resets in new segment after Trigger");
        assert!(!mask_new_seg[1], "CAST must be forbidden on unfinished segment after Trigger");
    }

    #[test]
    fn test_grammar_mask_no_effect_spam_and_exact_max_len() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2222);
        let max_len = 6usize;
        for _ in 0..2000 {
            let mut buf = LiveRuneBuffer::default();
            for _step in 0..24 {
                buf.channel_cd = 0;
                buf.global_cd = 0.0;
                let mask = valid_rune_mask(&buf, 150.0, 150.0, false, max_len);
                let allowed: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter(|&(i, &ok)| ok && i != 0 && i != 2 && i != RUNE_ACTION_POP as usize)
                    .map(|(i, _)| i)
                    .collect();
                if allowed.is_empty() {
                    break;
                }
                let pick = allowed[rng.gen_range(0..allowed.len())];
                if pick == 1 {
                    assert!(buf.runes.len() <= max_len, "Buffer exceeded max_len {max_len}: {:?}", buf.runes);
                    assert!(compile_spell(&buf.runes).is_ok());
                    break;
                } else {
                    assert!(buf.push_rune(Rune::ALL[pick - 3], max_len));
                    assert!(buf.runes.len() <= max_len, "Buffer exceeded max_len {max_len}: {:?}", buf.runes);
                }
            }
            // Verify ZERO duplicate effects (except stackable 1x-4x Shield/Heal) and <= 2 distinct non-manip effects (or <= 3 manipulators) per segment
            let mut seg_effs: Vec<Rune> = Vec::new();
            let mut non_manip = 0usize;
            let mut manips = 0usize;
            let mut shield_total = 0usize;
            let mut heal_total = 0usize;
            for &r in &buf.runes {
                if r.category() == RuneCategory::Trigger {
                    seg_effs.clear();
                    non_manip = 0;
                    manips = 0;
                } else if r.is_effect() {
                    let is_stackable = r == Rune::Shield || r == Rune::Heal;
                    if r == Rune::Shield {
                        shield_total += 1;
                        assert!(shield_total <= 4, "More than 4 Shield stacks in spell: {:?}", buf.runes);
                    } else if r == Rune::Heal {
                        heal_total += 1;
                        assert!(heal_total <= 4, "More than 4 Heal stacks in spell: {:?}", buf.runes);
                    }
                    let already_in_seg = seg_effs.contains(&r);
                    // v3.9.0: consecutive Resonance up to 4x is valid; only non-consecutive duplicates are forbidden
                    let is_consecutive = seg_effs.last() == Some(&r);
                    if !is_stackable && !is_consecutive {
                        assert!(!already_in_seg, "Non-consecutive duplicate effect {:?} in same segment: {:?}", r, buf.runes);
                    }
                    if !already_in_seg {
                        seg_effs.push(r);
                        if r.category() == RuneCategory::Manipulation {
                            manips += 1;
                            assert!(manips <= 3, "More than 3 manipulators in same segment: {:?}", buf.runes);
                        } else if r != Rune::Warp {
                            non_manip += 1;
                            assert!(non_manip <= 2, "More than 2 effects in same segment: {:?}", buf.runes);
                        }
                    }
                }
            }
        }
        // Verify stale buffer auto-dissipates after 4.0s
        let mut stuck = LiveRuneBuffer::default();
        stuck.push_rune(Rune::Bolt, 6);
        for _ in 0..245 {
            stuck.tick(1.0 / 60.0);
        }
        assert!(stuck.runes.is_empty(), "Stuck uncast buffer must auto-dissipate after 4.0s");
    }

    #[test]
    fn all_40_runes_have_valid_categories() {
        assert_eq!(Rune::ALL.len(), 88);
        assert_eq!(Rune::COUNT, 88);
        assert_eq!(Rune::DELIVERIES.len(), 14);
        assert_eq!(Rune::TRIGGERS.len(), 6);
        assert_eq!(Rune::MODIFIERS.len(), 15);
        assert_eq!(Rune::EFFECTS.len(), 43);
        assert_eq!(Rune::MANIPULATORS.len(), 10);
        let delivery = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Delivery)
            .count();
        let triggers = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Trigger)
            .count();
        let modifiers = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Modifier)
            .count();
        let elemental = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Elemental)
            .count();
        let arcane = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Arcane)
            .count();
        let manip = Rune::ALL
            .iter()
            .filter(|r| r.category() == RuneCategory::Manipulation)
            .count();
        assert_eq!((delivery, triggers, modifiers, elemental, arcane, manip), (14, 6, 15, 19, 24, 10));
    }

    #[test]
    fn grammar_compiler_validates_chains_and_rejects_invalid() {
        let valid = compile_spell(&[
            Rune::Bolt,
            Rune::Amplify,
            Rune::Fire,
            Rune::OnHit,
            Rune::Aoe,
            Rune::Shatter,
        ])
        .expect("Valid chained spell must compile");
        assert_eq!(valid.segments.len(), 2);
        assert!(valid.segments[0].is_blue_fire());
        assert!(valid.mana_cost > 35.0);

        assert_eq!(
            compile_spell(&[Rune::Fire, Rune::Bolt]).unwrap_err(),
            GrammarError::MustStartWithDelivery
        );
        assert_eq!(
            compile_spell(&[Rune::Bolt, Rune::Fire, Rune::OnHit]).unwrap_err(),
            GrammarError::DanglingTrigger
        );
        assert_eq!(
            compile_spell(&[Rune::Bolt]).unwrap_err(),
            GrammarError::TooShort
        );
    }

    #[test]
    fn weave_detection_and_grimoire_mutation_stay_valid() {
        assert_eq!(detect_weave(Rune::Fire, Rune::Wind), Some(WeaveType::BlueFireJet));
        assert_eq!(detect_weave(Rune::Earth, Rune::Fire), Some(WeaveType::MagmaBoulder));
        assert_eq!(detect_weave(Rune::Water, Rune::Ice), Some(WeaveType::CryoWall));
        assert_eq!(detect_weave(Rune::Water, Rune::Lightning), Some(WeaveType::StormArc));
        assert_eq!(detect_weave(Rune::Shield, Rune::Reflect), Some(WeaveType::PrismaticDome));
        assert_eq!(detect_spell_fusion(&[Rune::Bolt, Rune::Fire, Rune::Wind]), Some(WeaveType::BlueFireJet));

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let mut g = Grimoire::pyro_weaver();
        assert!(!g.weave_synergies().is_empty());
        for _ in 0..40 {
            g = g.mutate(&mut rng, 6);
            for s in &g.slots {
                assert!(s.compile().is_ok(), "Mutated spell invalid: {:?}", s.runes);
            }
        }
    }

    #[test]
    fn test_grimoire_metadata_covers_all_84_runes() {
        assert_eq!(Rune::ALL.len(), 88);
        for &r in &Rune::ALL {
            let m = r.meta();
            assert!(!m.description.trim().is_empty(), "Empty description for {:?}", r);
            assert!(!m.synergy.trim().is_empty(), "Empty synergy for {:?}", r);
            assert!(!m.cooldown.trim().is_empty(), "Empty cooldown for {:?}", r);
            assert!(r.base_mana() >= 0.0 && r.base_mana().is_finite());
        }
    }
}
