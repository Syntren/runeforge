use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuneCategory {
    Delivery,
    Trigger,
    Modifier,
    Elemental,
    Arcane,
}

/// Complete specification of all 40 sequential runes across 5 categories.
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

    // 5. Arcane, Sustain & Utility (8)
    Heal = 32,
    Siphon = 33,
    Shield = 34,
    Reflect = 35,
    Cleanse = 36,
    Blink = 37,
    Swap = 38,
    ManaDrain = 39,
}

impl Rune {
    pub const COUNT: usize = 40;

    pub const ALL: [Rune; 40] = [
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
        Rune::Blink,
        Rune::Swap,
        Rune::ManaDrain,
    ];

    #[inline]
    pub const fn category(self) -> RuneCategory {
        match self as u8 {
            0..=7 => RuneCategory::Delivery,
            8..=12 => RuneCategory::Trigger,
            13..=21 => RuneCategory::Modifier,
            22..=31 => RuneCategory::Elemental,
            _ => RuneCategory::Arcane,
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
            Rune::Blink => "Blink",
            Rune::Swap => "Swap",
            Rune::ManaDrain => "ManaDrain",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OffHandMode {
    Converge,
    Guard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeaveType {
    BlueFireJet,
    MagmaBoulder,
    CryoWall,
    StormArc,
    OrbitalSingularity,
    PrismaticDome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpellFormula {
    pub runes: Vec<Rune>,
}

impl SpellFormula {
    pub fn new(runes: Vec<Rune>) -> Self {
        Self { runes }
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
        Self {
            name: "Starter Pyromancer".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Fire]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Earth]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Wind]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Shield]),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_40_runes_have_valid_categories() {
        assert_eq!(Rune::ALL.len(), 40);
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
        assert_eq!((delivery, triggers, modifiers, elemental, arcane), (8, 5, 9, 10, 8));
    }
}
