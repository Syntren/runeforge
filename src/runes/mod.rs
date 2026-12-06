use rand::Rng;
use serde::{Deserialize, Serialize};

pub const SPELL_EMBED_DIM: usize = 16;
pub const MAX_SPELL_RUNES: usize = 8;
pub const MIN_SPELL_RUNES: usize = 2;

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

    pub const DELIVERIES: [Rune; 8] = [
        Rune::SelfCast,
        Rune::Touch,
        Rune::Bolt,
        Rune::Beam,
        Rune::Orb,
        Rune::Zone,
        Rune::Orbit,
        Rune::RuneTrap,
    ];

    pub const TRIGGERS: [Rune; 5] = [
        Rune::OnHit,
        Rune::OnExpire,
        Rune::Delay,
        Rune::Pulse,
        Rune::Chain,
    ];

    pub const MODIFIERS: [Rune; 9] = [
        Rune::Amplify,
        Rune::Aoe,
        Rune::Split,
        Rune::Accelerate,
        Rune::Homing,
        Rune::Bounce,
        Rune::Pierce,
        Rune::HeavyArc,
        Rune::Duration,
    ];

    pub const EFFECTS: [Rune; 18] = [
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

    #[inline]
    pub const fn is_effect(self) -> bool {
        matches!(self.category(), RuneCategory::Elemental | RuneCategory::Arcane)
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

    pub const fn base_mana(self) -> f32 {
        match self {
            Rune::SelfCast => 4.0,
            Rune::Touch => 7.0,
            Rune::Bolt => 8.0,
            Rune::Beam => 14.0,
            Rune::Orb => 12.0,
            Rune::Zone => 15.0,
            Rune::Orbit => 13.0,
            Rune::RuneTrap => 11.0,
            Rune::OnHit => 5.0,
            Rune::OnExpire => 4.0,
            Rune::Delay => 3.0,
            Rune::Pulse => 10.0,
            Rune::Chain => 9.0,
            Rune::Amplify => 0.0, // handled as +60% multiplier
            Rune::Aoe => 7.0,
            Rune::Split => 11.0,
            Rune::Accelerate => 5.0,
            Rune::Homing => 8.0,
            Rune::Bounce => 5.0,
            Rune::Pierce => 7.0,
            Rune::HeavyArc => 4.0,
            Rune::Duration => 7.0,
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
            Rune::Heal => 16.0,
            Rune::Siphon => 14.0,
            Rune::Shield => 14.0,
            Rune::Reflect => 13.0,
            Rune::Cleanse => 10.0,
            Rune::Blink => 15.0,
            Rune::Swap => 16.0,
            Rune::ManaDrain => 12.0,
        }
    }

    pub const fn base_cooldown(self) -> f32 {
        match self {
            Rune::SelfCast => 0.35,
            Rune::Touch => 0.40,
            Rune::Bolt => 0.35,
            Rune::Beam => 0.75,
            Rune::Orb => 0.65,
            Rune::Zone => 1.10,
            Rune::Orbit => 1.00,
            Rune::RuneTrap => 0.90,
            Rune::Pulse => 0.45,
            Rune::Chain => 0.35,
            Rune::GravityWell => 1.40,
            Rune::Heal => 1.30,
            Rune::Shield => 1.20,
            Rune::Reflect => 1.15,
            Rune::Blink | Rune::Swap => 1.25,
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
            Rune::Heal => [0.30, 0.98, 0.55],
            Rune::Siphon => [0.88, 0.18, 0.42],
            Rune::Shield => [0.35, 0.78, 0.98],
            Rune::Reflect => [0.92, 0.96, 1.0],
            Rune::Cleanse => [0.98, 0.96, 0.70],
            Rune::Blink => [0.46, 0.42, 1.0],
            Rune::Swap => [0.90, 0.36, 0.96],
            Rune::ManaDrain => [0.28, 0.46, 0.98],
            _ => [0.75, 0.75, 0.85],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OffHandMode {
    Converge,
    Guard,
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

/// Checks if two elemental/arcane runes form a Dual-Cast Weaving resonance.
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpellSegment {
    pub trigger: Option<Rune>,
    pub delivery: Option<Rune>,
    pub amplify_count: u8,
    pub aoe_count: u8,
    pub split_count: u8,
    pub accelerate_count: u8,
    pub homing: bool,
    pub bounce_count: u8,
    pub pierce_count: u8,
    pub heavy_arc: bool,
    pub duration_count: u8,
    pub effects: Vec<Rune>,
}

impl SpellSegment {
    pub fn power_mult(&self) -> f32 {
        1.55_f32.powi(self.amplify_count as i32)
    }

    pub fn aoe_mult(&self) -> f32 {
        1.60_f32.powi(self.aoe_count as i32)
    }

    pub fn speed_mult(&self) -> f32 {
        1.70_f32.powi(self.accelerate_count as i32)
    }

    pub fn duration_mult(&self) -> f32 {
        1.80_f32.powi(self.duration_count as i32)
    }

    pub fn is_blue_fire(&self) -> bool {
        self.effects.contains(&Rune::Fire)
            && (self.amplify_count > 0 || self.effects.contains(&Rune::Wind))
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
    pub embedding: [f32; SPELL_EMBED_DIM],
}

/// Parses and compiles a 2..=8 rune sequence according to the strict RuneForge grammar:
/// `[Delivery] -> [Modifiers*] -> [Effect+] -> ([Trigger] -> [Delivery? -> Modifiers* -> Effect+])*`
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
    let mut cur = SpellSegment {
        trigger: None,
        delivery: Some(runes[0]),
        amplify_count: 0,
        aoe_count: 0,
        split_count: 0,
        accelerate_count: 0,
        homing: false,
        bounce_count: 0,
        pierce_count: 0,
        heavy_arc: false,
        duration_count: 0,
        effects: Vec::new(),
    };
    let mut seen_effect = false;
    let mut trigger_count = 0usize;

    for &r in &runes[1..] {
        match r.category() {
            RuneCategory::Delivery => {
                if cur.delivery.is_some() || seen_effect {
                    return Err(GrammarError::UnexpectedDeliveryAfterEffect);
                }
                cur.delivery = Some(r);
            }
            RuneCategory::Modifier => {
                match r {
                    Rune::Amplify => cur.amplify_count += 1,
                    Rune::Aoe => cur.aoe_count += 1,
                    Rune::Split => cur.split_count += 1,
                    Rune::Accelerate => cur.accelerate_count += 1,
                    Rune::Homing => cur.homing = true,
                    Rune::Bounce => cur.bounce_count += 1,
                    Rune::Pierce => cur.pierce_count += 1,
                    Rune::HeavyArc => cur.heavy_arc = true,
                    Rune::Duration => cur.duration_count += 1,
                    _ => {}
                }
            }
            RuneCategory::Elemental | RuneCategory::Arcane => {
                cur.effects.push(r);
                seen_effect = true;
            }
            RuneCategory::Trigger => {
                if !seen_effect {
                    return Err(GrammarError::MissingEffectInSegment);
                }
                trigger_count += 1;
                if trigger_count > 3 {
                    return Err(GrammarError::TooManyTriggers);
                }
                segments.push(cur);
                cur = SpellSegment {
                    trigger: Some(r),
                    delivery: None,
                    amplify_count: 0,
                    aoe_count: 0,
                    split_count: 0,
                    accelerate_count: 0,
                    homing: false,
                    bounce_count: 0,
                    pierce_count: 0,
                    heavy_arc: false,
                    duration_count: 0,
                    effects: Vec::new(),
                };
                seen_effect = false;
            }
        }
    }

    if !seen_effect {
        return Err(if cur.trigger.is_some() {
            GrammarError::DanglingTrigger
        } else {
            GrammarError::MissingEffectInSegment
        });
    }
    segments.push(cur);

    // Transparent mana, cooldown, and recoil formulas
    let mut mana = 0.0_f32;
    let mut cd = 0.0_f32;
    let mut amp_total = 0i32;
    for &r in runes {
        if r == Rune::Amplify {
            amp_total += 1;
        } else {
            mana += r.base_mana();
        }
        cd += r.base_cooldown();
    }
    mana *= 1.60_f32.powi(amp_total);
    let mana_cost = mana.clamp(6.0, 120.0);
    let cooldown = cd.clamp(0.28, 4.5);

    let primary_delivery = runes[0];
    let primary_effect = segments[0].effects[0];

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

    let embedding = compute_embedding(runes, &segments, mana_cost, cooldown);

    Ok(CompiledSpell {
        runes: runes.to_vec(),
        segments,
        mana_cost,
        cooldown,
        recoil,
        primary_effect,
        primary_delivery,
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
        Rune::Bolt | Rune::Orb | Rune::Touch => e[1] = 1.0,
        Rune::Beam => e[2] = 1.0,
        Rune::Zone | Rune::Orbit | Rune::RuneTrap => e[3] = 1.0,
        _ => {}
    }
    // [4..10] Elemental signatures
    for seg in segments {
        for &ef in &seg.effects {
            match ef {
                Rune::Fire => e[4] += 1.0,
                Rune::Water | Rune::Ice => e[5] += 1.0,
                Rune::Lightning => e[6] += 1.0,
                Rune::Earth | Rune::Shatter => e[7] += 1.0,
                Rune::Wind | Rune::ForcePush | Rune::GravityWell => e[8] += 1.0,
                Rune::Acid | Rune::ManaDrain => e[9] += 1.0,
                Rune::Heal | Rune::Siphon | Rune::Cleanse => e[10] += 1.0,
                Rune::Shield | Rune::Reflect => e[11] += 1.0,
                Rune::Blink | Rune::Swap => e[12] += 1.0,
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
                Rune::Blink,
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

    /// Semantic Grimoire mutator: preserves grammar validity and Main/Off hand role balance.
    pub fn mutate<R: Rng>(&self, rng: &mut R, max_len: usize) -> Self {
        let mut child = self.clone();
        let slot = rng.gen_range(0..4);
        let defensive = slot == 3 && rng.gen_bool(0.75);

        if rng.gen_bool(0.45) {
            // Mutate a single rune inside the slot while keeping grammar valid
            let mut candidate = child.slots[slot].runes.clone();
            if !candidate.is_empty() {
                let idx = rng.gen_range(0..candidate.len());
                let replacement = match candidate[idx].category() {
                    RuneCategory::Delivery => {
                        if defensive {
                            Rune::SelfCast
                        } else {
                            Rune::DELIVERIES[rng.gen_range(1..Rune::DELIVERIES.len())]
                        }
                    }
                    RuneCategory::Modifier => {
                        Rune::MODIFIERS[rng.gen_range(0..Rune::MODIFIERS.len())]
                    }
                    RuneCategory::Trigger => {
                        Rune::TRIGGERS[rng.gen_range(0..Rune::TRIGGERS.len())]
                    }
                    RuneCategory::Elemental | RuneCategory::Arcane => {
                        Rune::EFFECTS[rng.gen_range(0..Rune::EFFECTS.len())]
                    }
                };
                candidate[idx] = replacement;
                if compile_spell(&candidate).is_ok() {
                    child.slots[slot] = SpellFormula::new(candidate);
                    return child;
                }
            }
        }
        child.slots[slot] = Self::random_valid_spell(rng, max_len, defensive);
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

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
}
