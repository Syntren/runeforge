use crate::runes::{Rune, SPELL_EMBED_DIM};
use crate::sim::{
    ArenaMode, MageInput, SimState, CURSOR_MAX_RADIUS, MAGE_MAX_MANA,
    SUDDEN_DEATH_START, WORLD_H, WORLD_W,
};
use serde::{Deserialize, Serialize};

pub const OBS_DIM: usize = 148;
pub const OBS_MAGE_BASE: usize = 18;
pub const OBS_MAGE_STRIDE: usize = 10;
pub const OBS_MAGE_LOS_OFFSET: usize = 9;
pub const OBS_RAYS_BASE: usize = 48;
pub const OBS_RAY_MAX_DIST: f32 = 336.0;

pub const ARCHETYPE_REWARD_CAP_PER_ROUND: f32 = 1.80;
pub const ARCHETYPE_EVENT_REWARD: f32 = 0.30;

/// Four deterministic League agent specializations bound to slots `0..3` (v4.2.0, 100% v49-compatible).
/// Zero runes are forbidden to any agent: all 4 agents may weave all 88 runes, while earning
/// a soft, combat-verified mastery bonus (capped at <= +1.80/round, strictly 0.0 for air casts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AgentArchetype {
    ElementalCatalyst = 0, // Slot 0 — Vaelor
    ArcaneControl = 1,     // Slot 1 — Nyxis
    ArchitectPhysics = 2,  // Slot 2 — Kaelen
    ArchmageCombo = 3,     // Slot 3 — Sorin
}

impl AgentArchetype {
    pub const ALL: [AgentArchetype; 4] = [
        AgentArchetype::ElementalCatalyst,
        AgentArchetype::ArcaneControl,
        AgentArchetype::ArchitectPhysics,
        AgentArchetype::ArchmageCombo,
    ];

    #[inline]
    pub const fn from_slot(slot: usize) -> Self {
        match slot % 4 {
            0 => AgentArchetype::ElementalCatalyst,
            1 => AgentArchetype::ArcaneControl,
            2 => AgentArchetype::ArchitectPhysics,
            _ => AgentArchetype::ArchmageCombo,
        }
    }

    #[inline]
    pub fn from_mage_name(name: &str) -> Option<Self> {
        if name.starts_with("Vaelor") {
            Some(AgentArchetype::ElementalCatalyst)
        } else if name.starts_with("Nyxis") {
            Some(AgentArchetype::ArcaneControl)
        } else if name.starts_with("Kaelen") {
            Some(AgentArchetype::ArchitectPhysics)
        } else if name.starts_with("Sorin") {
            Some(AgentArchetype::ArchmageCombo)
        } else {
            None
        }
    }

    #[inline]
    pub const fn badge_short(self) -> &'static str {
        match self {
            AgentArchetype::ElementalCatalyst => "Catalyst",
            AgentArchetype::ArcaneControl => "Arcane",
            AgentArchetype::ArchitectPhysics => "Architect",
            AgentArchetype::ArchmageCombo => "Combo",
        }
    }

    #[inline]
    pub const fn agent_badge(self) -> &'static str {
        match self {
            AgentArchetype::ElementalCatalyst => "Vaelor · Catalyst",
            AgentArchetype::ArcaneControl => "Nyxis · Arcane",
            AgentArchetype::ArchitectPhysics => "Kaelen · Architect",
            AgentArchetype::ArchmageCombo => "Sorin · Combo",
        }
    }

    #[inline]
    pub const fn badge_rgb(self) -> [u8; 3] {
        match self {
            AgentArchetype::ElementalCatalyst => [246, 186, 86],  // amber-cyan accent
            AgentArchetype::ArcaneControl => [198, 174, 248],     // violet-silver
            AgentArchetype::ArchitectPhysics => [88, 214, 148],   // emerald-stone
            AgentArchetype::ArchmageCombo => [245, 118, 96],      // gold-crimson
        }
    }

    /// Exhaustive 88/88 rune partition across the 4 League specializations (zero runes omitted).
    #[inline]
    pub const fn for_rune(rune: Rune) -> Self {
        match rune {
            // Slot 0 — Vaelor (ElementalCatalyst, 16 runes)
            Rune::Fire
            | Rune::Water
            | Rune::Ice
            | Rune::Lightning
            | Rune::Acid
            | Rune::Oil
            | Rune::Smoke
            | Rune::Briar
            | Rune::Catalyst
            | Rune::Amplify
            | Rune::Aoe
            | Rune::Duration
            | Rune::Multiply
            | Rune::Transmute
            | Rune::Beam
            | Rune::Nova => AgentArchetype::ElementalCatalyst,

            // Slot 1 — Nyxis (ArcaneControl, 22 runes)
            Rune::Dispel
            | Rune::NullField
            | Rune::SoulLink
            | Rune::Reflect
            | Rune::Devour
            | Rune::Jinx
            | Rune::Stasis
            | Rune::Rewind
            | Rune::Portal
            | Rune::Warp
            | Rune::Anchor
            | Rune::Swap
            | Rune::SpiritWalk
            | Rune::Cleanse
            | Rune::ChronoHaste
            | Rune::ManaDrain
            | Rune::Siphon
            | Rune::Shield
            | Rune::Heal
            | Rune::Mimic
            | Rune::SelfCast
            | Rune::Touch => AgentArchetype::ArcaneControl,

            // Slot 2 — Kaelen (ArchitectPhysics, 24 runes)
            Rune::Golem
            | Rune::Obelisk
            | Rune::Architect
            | Rune::Solidify
            | Rune::Prism
            | Rune::Decoy
            | Rune::Domain
            | Rune::Earth
            | Rune::Quake
            | Rune::FrostSpike
            | Rune::Shatter
            | Rune::Pulverize
            | Rune::Levitator
            | Rune::Magnet
            | Rune::Wind
            | Rune::ForcePush
            | Rune::GravityWell
            | Rune::BlackHole
            | Rune::Maelstrom
            | Rune::WorldSlash
            | Rune::Gather
            | Rune::Hurl
            | Rune::Redirect
            | Rune::Zone => AgentArchetype::ArchitectPhysics,

            // Slot 3 — Sorin (ArchmageCombo, 26 runes)
            Rune::ManaFont
            | Rune::OnHit
            | Rune::OnExpire
            | Rune::Delay
            | Rune::Pulse
            | Rune::Chain
            | Rune::OnShieldBreak
            | Rune::AstralEcho
            | Rune::Meteor
            | Rune::Boomerang
            | Rune::Tether
            | Rune::RuneTrap
            | Rune::Orbit
            | Rune::Bolt
            | Rune::Orb
            | Rune::Split
            | Rune::Accelerate
            | Rune::Homing
            | Rune::Bounce
            | Rune::Pierce
            | Rune::HeavyArc
            | Rune::Sticky
            | Rune::Proximity
            | Rune::Phase
            | Rune::Cluster
            | Rune::Sacrifice => AgentArchetype::ArchmageCombo,
        }
    }

    #[inline]
    pub const fn matches_rune(self, rune: Rune) -> bool {
        (Self::for_rune(rune) as u8) == (self as u8)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SingleHandAction {
    pub aim_dx: f32,
    pub aim_dy: f32,
    pub move_dir: u8,     // 0=Left, 1=Idle, 2=Right
    pub jump: u8,         // 0=None, 1=Jump
    pub rune_act: u8,     // 0=Idle, 1=CAST, 2=CLEAR, 3..47=Rune (or legacy slot)
    pub is_live_rune_act: bool,
}

pub type DualHandAction = SingleHandAction;

impl Default for SingleHandAction {
    fn default() -> Self {
        Self {
            aim_dx: 0.0,
            aim_dy: 0.0,
            move_dir: 1,
            jump: 0,
            rune_act: 0,
            is_live_rune_act: false,
        }
    }
}

impl SingleHandAction {
    pub fn to_mage_input(self, mage_x: f32, mage_y: f32) -> MageInput {
        let mut dx = self.aim_dx.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
        let mut dy = self.aim_dy.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist > CURSOR_MAX_RADIUS {
            let s = CURSOR_MAX_RADIUS / dist;
            dx *= s;
            dy *= s;
        }
        MageInput {
            move_dir: (self.move_dir as i8) - 1,
            jump: self.jump > 0,
            aim_target_x: (mage_x + dx).clamp(24.0, WORLD_W - 24.0),
            aim_target_y: (mage_y + dy).clamp(24.0, WORLD_H - 24.0),
            hand_cast: if self.is_live_rune_act { 0 } else { self.rune_act },
            rune_action: if self.is_live_rune_act { self.rune_act } else { 0 },
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ActionMask {
    pub main_hand: [bool; 3],
    pub off_hand: [bool; 3],
}

impl Default for ActionMask {
    fn default() -> Self {
        Self {
            main_hand: [true, true, true],
            off_hand: [true, true, true],
        }
    }
}

/// Computes strict Action Masking for Main Hand (slots 0..2) and Off Hand (slots 2..4).
pub fn compute_action_mask(sim: &SimState, mage_id: usize) -> ActionMask {
    let mut mask = ActionMask {
        main_hand: [true, false, false],
        off_hand: [true, false, false],
    };
    let Some(m) = sim.mages.get(mage_id) else {
        return mask;
    };
    if !m.alive || m.statuses.silenced > 0.0 || m.statuses.frozen > 0.0 {
        return mask;
    }
    for s in 0..2 {
        if m.cooldowns[s] <= 0.0 && m.mana >= m.cached_mana_costs[s] {
            mask.main_hand[s + 1] = true;
        }
    }
    for s in 0..2 {
        if m.cooldowns[s + 2] <= 0.0 && m.mana >= m.cached_mana_costs[s + 2] {
            mask.off_hand[s + 1] = true;
        }
    }
    mask
}

/// Builds the 148-float observation vector directly into `out` (zero-allocation friendly).
pub fn build_observation_into(sim: &SimState, mage_id: usize, out: &mut [f32; OBS_DIM]) {
    out.fill(0.0);
    let Some(me) = sim.mages.get(mage_id) else {
        return;
    };

    // [0..18] Self state
    out[0] = (me.x / WORLD_W) * 2.0 - 1.0;
    out[1] = (me.y / WORLD_H) * 2.0 - 1.0;
    out[2] = (me.vx / 500.0).clamp(-2.0, 2.0);
    out[3] = (me.vy / 600.0).clamp(-2.0, 2.0);
    out[4] = me.aim_angle.cos();
    out[5] = me.aim_angle.sin();
    out[6] = (me.aim_dist / 400.0).clamp(0.0, 2.0);
    out[7] = me.hp / me.max_hp();
    out[8] = me.mana / MAGE_MAX_MANA;
    out[9] = if me.grounded { 1.0 } else { 0.0 };
    out[10] = if me.on_ice { 1.0 } else { 0.0 };
    out[11] = me.jumps_left as f32 * 0.5;
    out[12] = (me.statuses.burning / 4.0).min(1.0);
    out[13] = (me.statuses.wet / 4.0).min(1.0);
    out[14] = (me.statuses.frozen / 2.0).min(1.0);
    out[15] = (me.statuses.corroded / 4.0).min(1.0);
    out[16] = (me.statuses.shield_hp / 100.0).min(1.5);
    out[17] = ((SUDDEN_DEATH_START - sim.time) / SUDDEN_DEATH_START).clamp(-1.0, 1.0);

    // [18..48] Up to 3 nearest other mages (10 floats each)
    let mut others: [(f32, usize); 4] = [(f32::MAX, 0); 4];
    let mut oc = 0usize;
    for m in &sim.mages {
        if m.id == mage_id || !m.alive {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        if oc < 4 {
            others[oc] = (d2, m.id);
            oc += 1;
        }
    }
    others[..oc].sort_by(|a, b| a.0.total_cmp(&b.0));
    for (slot, &(_, oid)) in others[..oc.min(3)].iter().enumerate() {
        let o = &sim.mages[oid];
        let base = 18 + slot * 10;
        out[base] = ((o.x - me.x) / 1000.0).clamp(-2.0, 2.0);
        out[base + 1] = ((o.y - me.y) / 800.0).clamp(-2.0, 2.0);
        out[base + 2] = (o.vx / 500.0).clamp(-2.0, 2.0);
        out[base + 3] = (o.vy / 600.0).clamp(-2.0, 2.0);
        out[base + 4] = o.hp / o.max_hp();
        out[base + 5] = o.mana / MAGE_MAX_MANA;
        out[base + 6] = if sim.mode.is_team_mode() && o.team == me.team {
            1.0
        } else {
            -1.0
        };
        out[base + 7] = if o.statuses.wet > 0.0 { 1.0 } else { 0.0 };
        out[base + 8] = if o.statuses.shield_hp > 0.0 { 1.0 } else { 0.0 };
        out[base + 9] = if sim.terrain.has_line_of_sight(me.x, me.y, o.x, o.y) { 1.0 } else { 0.0 };
    }

    // [48..64] Tactical arena vision: 8 exact DDA radial terrain rays + nearest projectile + gravity well + wind
    for r in 0..8 {
        let ang = (r as f32) * std::f32::consts::FRAC_PI_4;
        let ex = me.x + ang.cos() * OBS_RAY_MAX_DIST;
        let ey = me.y + ang.sin() * OBS_RAY_MAX_DIST;
        let dist_norm = match sim.terrain.raycast_dda(me.x, me.y, ex, ey) {
            Some(hit_d) => (hit_d / OBS_RAY_MAX_DIST).clamp(0.0, 1.0),
            None => 1.0,
        };
        out[OBS_RAYS_BASE + r] = dist_norm;
    }

    // Nearest enemy projectile
    let mut best_p_d2 = 600.0 * 600.0;
    for p in &sim.projectiles {
        if p.owner == mage_id {
            continue;
        }
        let d2 = (p.x - me.x).powi(2) + (p.y - me.y).powi(2);
        if d2 < best_p_d2 {
            best_p_d2 = d2;
            out[56] = (p.x - me.x) / 600.0;
            out[57] = (p.y - me.y) / 600.0;
            out[58] = (p.vx / 800.0).clamp(-2.0, 2.0);
            out[59] = (p.vy / 800.0).clamp(-2.0, 2.0);
        }
    }
    // Nearest gravity well
    let mut best_g_d2 = 600.0 * 600.0;
    for g in &sim.gravity_wells {
        let d2 = (g.x - me.x).powi(2) + (g.y - me.y).powi(2);
        if d2 < best_g_d2 {
            best_g_d2 = d2;
            out[60] = (g.x - me.x) / 600.0;
            out[61] = (g.y - me.y) / 600.0;
        }
    }
    let (wx, wy) = sim.fields.sample_wind(me.x, me.y);
    out[62] = (wx / 500.0).clamp(-2.0, 2.0);
    out[63] = (wy / 500.0).clamp(-2.0, 2.0);

    // [64..128] 4 Grimoire spell embeddings (zero-alloc cached!)
    for s in 0..4 {
        let base = 64 + s * SPELL_EMBED_DIM;
        out[base..base + SPELL_EMBED_DIM].copy_from_slice(&me.cached_embeds[s]);
    }

    // [128..148] Cooldowns, mana readiness, and cached Dual-Cast Weaving compatibility!
    for s in 0..4 {
        out[128 + s] = if me.cooldowns[s] <= 0.0 { 1.0 } else { 0.0 };
        out[132 + s] = if me.mana >= me.cached_mana_costs[s] { 1.0 } else { 0.0 };
        out[136 + s] = (me.cooldowns[s] / 3.0).min(1.0);
    }
    out[140..144].fill(0.0);
    out[144] = me.hand_glow;
    out[145] = 0.0;
    out[146] = if me.statuses.silenced > 0.0 { 1.0 } else { 0.0 };
    out[147] = if me.statuses.reflect_timer > 0.0 { 1.0 } else { 0.0 };
}

pub fn build_observation(sim: &SimState, mage_id: usize) -> [f32; OBS_DIM] {
    let mut out = [0.0; OBS_DIM];
    build_observation_into(sim, mage_id, &mut out);
    out
}

/// Snapshot of combat counters to compute delta rewards cleanly without reward hacking.
#[derive(Debug, Clone, Copy, Default)]
pub struct RewardSnapshot {
    pub damage_dealt: f32,
    pub damage_taken: f32,
    pub healed_hp_total: f32,
    pub ally_healed_hp_total: f32,
    pub crystals_shattered: u32,
    pub kills: u32,
    pub reflects: u32,
    pub weaves: u32,
    pub manip_hits: u32,
    pub hp: f32,
    pub alive: bool,
    pub nearest_enemy_dist: f32,
    pub aim_alignment: f32,
    pub has_los: bool,
    pub clear_cd: f32,
    pub total_pops: u32,
    pub pops_since_cast: u8,
    pub non_deadlock_clears: u16,
    pub arch_events: [u32; 4],
    pub buf_over_max_mana: bool,
    pub is_boss3v1: bool,
    pub is_boss_solo: bool,
    pub void_ko_remaining_hp: f32,
    pub void_self_suicide: bool,
    pub ringout_kills: u32,
}

impl RewardSnapshot {
    pub fn from_sim(sim: &SimState, mage_id: usize) -> Self {
        let m = &sim.mages[mage_id];
        let mut best_d2 = f32::MAX;
        let mut target: Option<(f32, f32)> = None;
        for o in &sim.mages {
            if !o.alive || o.id == mage_id || (sim.mode.is_team_mode() && o.team == m.team) {
                continue;
            }
            let d2 = (o.x - m.x).powi(2) + (o.y - m.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                target = Some((o.x, o.y));
            }
        }
        let (nearest_enemy_dist, aim_alignment, has_los) = if let Some((tx, ty)) = target {
            let d = best_d2.sqrt().max(1.0);
            let ux = (tx - m.x) / d;
            let uy = (ty - m.y) / d;
            let align = ux * m.aim_angle.cos() + uy * m.aim_angle.sin();
            let los = sim.terrain.has_line_of_sight(m.x, m.y, tx, ty)
                && !crate::rl::spatial::is_smoke_occluded(&sim.fields, m.x, m.y, tx, ty);
            (d, align, los)
        } else {
            (1000.0, 0.0, false)
        };
        Self {
            damage_dealt: m.damage_dealt,
            damage_taken: m.damage_taken,
            healed_hp_total: m.healed_hp_total,
            ally_healed_hp_total: m.ally_healed_hp_total,
            crystals_shattered: m.crystals_shattered,
            kills: m.kills,
            reflects: m.reflects,
            weaves: m.weaves,
            manip_hits: m.manip_hits,
            hp: m.hp,
            alive: m.alive,
            nearest_enemy_dist,
            aim_alignment,
            has_los,
            clear_cd: m.statuses.clear_cd,
            total_pops: m.total_pops,
            pops_since_cast: m.pops_since_cast,
            non_deadlock_clears: m.non_deadlock_clears,
            arch_events: m.arch_events,
            buf_over_max_mana: !m.rune_buf.runes.is_empty() && m.rune_buf.estimated_mana() > m.max_mana(),
            is_boss3v1: sim.mode == ArenaMode::Boss3v1,
            is_boss_solo: sim.mode == ArenaMode::Boss3v1 && m.team == 0,
            void_ko_remaining_hp: m.void_ko_remaining_hp,
            void_self_suicide: m.void_self_suicide,
            ringout_kills: m.ringout_kills,
        }
    }
}

/// Honest, well-scaled combat reward (NO cast-spam or spell-length hacking,
/// strong damage/kill/victory gradients from update 1).
pub fn compute_step_reward(
    prev: &RewardSnapshot,
    curr: &RewardSnapshot,
    round_over: bool,
    won: bool,
    draw: bool,
) -> f32 {
    let mut r = 0.0_f32;
    let d_dealt = (curr.damage_dealt - prev.damage_dealt).max(0.0);
    let d_taken = (curr.damage_taken - prev.damage_taken).max(0.0);
    let d_healed = (curr.healed_hp_total - prev.healed_hp_total).max(0.0);
    let d_ally_healed = (curr.ally_healed_hp_total - prev.ally_healed_hp_total).max(0.0);
    let d_kills = curr.kills.saturating_sub(prev.kills);
    let d_crystals = curr.crystals_shattered.saturating_sub(prev.crystals_shattered);
    let d_reflects = curr.reflects.saturating_sub(prev.reflects);
    let d_weaves = curr.weaves.saturating_sub(prev.weaves);
    let d_manip = curr.manip_hits.saturating_sub(prev.manip_hits);
    let d_ringouts = curr.ringout_kills.saturating_sub(prev.ringout_kills);

    // Primary combat outcomes scaled for v3.7.4 1.7x HP (425 HP): ~32.3 full-KO dmg reward, kill = +5.0, win = +5.0
    r += d_dealt * 0.076;
    r -= d_taken * 0.025;
    let kill_bonus = if curr.is_boss_solo { 6.5 } else { 5.0 };
    r += (d_kills as f32) * kill_bonus;
    r += (d_ringouts as f32) * 2.5;
    r += (d_reflects as f32) * 0.35;
    r += (d_weaves as f32) * 0.025;
    r += (d_manip as f32) * 0.05;
    r += (d_crystals as f32) * 0.60;

    // Non-exploitable reward for real HP restoration (0.016 < 0.025 damage penalty -> self-damage farming is net-negative)
    if prev.alive && curr.alive {
        r += d_healed * 0.016;
        r += d_ally_healed * 0.018;
    }

    // Mild engagement & aiming signal so early updates have non-zero gradients before first kill
    if prev.alive && curr.alive {
        // Anti-stalling time pressure + anti-CLEAR-spam penalty
        r -= 0.0035;
        if curr.clear_cd > prev.clear_cd + 0.25 {
            // Deadlock amnesty: 0.0 penalty if buffer became uncastable after Overcharge expired
            if !prev.buf_over_max_mana {
                // Base -0.35 contract preserved; progressive anti-frenzy on 3rd-4th (-0.35 extra) and 5th+ (-0.50 extra)
                r -= 0.35;
                if curr.non_deadlock_clears >= 5 {
                    r -= 0.50;
                } else if curr.non_deadlock_clears >= 3 {
                    r -= 0.35;
                }
            }
        }
        if curr.total_pops > prev.total_pops {
            // v4.2.0 Anti-POP-frenzy: -0.12 for 1st-2nd non-deadlock POP per cast, -0.22 for 3rd+,
            // with full 0.0 amnesty when trimming an Overcharge-deadlocked buffer!
            if !prev.buf_over_max_mana {
                if curr.pops_since_cast >= 3 {
                    r -= 0.22;
                } else {
                    r -= 0.12;
                }
            }
        }
        if curr.has_los && curr.aim_alignment > 0.92 {
            r += 0.004;
        } else if curr.has_los && curr.aim_alignment > 0.85 {
            r += 0.002;
        }
        // Closing huge distance (> 550px) toward enemy
        if prev.nearest_enemy_dist > 550.0 && curr.nearest_enemy_dist < prev.nearest_enemy_dist {
            r += ((prev.nearest_enemy_dist - curr.nearest_enemy_dist) * 0.0005).min(0.004);
        }
    }

    if prev.alive && !curr.alive {
        r -= 2.5;
        // v4.0.0 Void-Suicide Fix: always charge remaining HP lost to the void at 0.025/HP,
        // and apply a harsh -4.5 self-suicide penalty if the mage fell without enemy knockback (>2.5s).
        if curr.void_ko_remaining_hp > 0.0 {
            r -= curr.void_ko_remaining_hp * 0.025;
            if curr.void_self_suicide {
                r -= 4.5;
            }
        }
    }
    if round_over {
        if won {
            let win_mult = if curr.is_boss3v1 {
                if curr.is_boss_solo { 1.35 } else { 0.75 }
            } else {
                1.0
            };
            r += 5.0 * win_mult;
        } else if draw {
            r -= if curr.damage_dealt < 40.0 { 2.5 } else { 1.5 };
        } else {
            r -= 2.0;
        }
    }
    r
}

/// Soft, combat-verified specialization mastery reward (v4.2.0):
/// Strictly 0.0 for air casts, mirror-invariant (Left <-> Right), hard-capped at `<= +1.80` per round.
#[inline]
pub fn compute_archetype_mastery_reward(
    prev: &RewardSnapshot,
    curr: &RewardSnapshot,
    archetype: AgentArchetype,
    round_accum: &mut f32,
) -> f32 {
    let slot = archetype as usize;
    let delta = curr.arch_events[slot].saturating_sub(prev.arch_events[slot]);
    if delta == 0 || *round_accum >= ARCHETYPE_REWARD_CAP_PER_ROUND {
        return 0.0;
    }
    let raw = (delta as f32) * ARCHETYPE_EVENT_REWARD;
    let rem = (ARCHETYPE_REWARD_CAP_PER_ROUND - *round_accum).max(0.0);
    let grant = raw.min(rem);
    *round_accum += grant;
    grant
}

pub const PRIV_CRITIC_DIM: usize = 18;

/// Privileged ground-truth combat state visible ONLY to the Asymmetric Critic during training/BC
/// (zero inference/GUI reliance; mirrors cleanly under `mirror_priv_critic`).
pub fn compute_critic_privileged_features(sim: &SimState, mage_id: usize) -> [f32; PRIV_CRITIC_DIM] {
    let mut out = [0.0_f32; PRIV_CRITIC_DIM];
    let Some(me) = sim.mages.get(mage_id) else {
        return out;
    };
    out[0] = (me.statuses.shield_cd / 8.0).clamp(0.0, 1.5);
    out[1] = (me.statuses.reflect_cd / 8.0).clamp(0.0, 1.5);
    out[2] = (me.statuses.cleanse_cd / 8.0).clamp(0.0, 1.5);
    out[3] = (me.statuses.clear_cd / 2.0).clamp(0.0, 1.5);

    let mut best_d2 = f32::MAX;
    let mut opp: Option<&crate::sim::MageState> = None;
    let mut ally_hp = 0.0_f32;
    let mut opp_hp = 0.0_f32;
    for m in &sim.mages {
        if !m.alive {
            continue;
        }
        if m.id == mage_id || (sim.mode.is_team_mode() && m.team == me.team) {
            ally_hp += m.hp;
        } else {
            opp_hp += m.hp;
            let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                opp = Some(m);
            }
        }
    }
    if let Some(e) = opp {
        out[4] = (e.hp / e.max_hp()).clamp(0.0, 1.5);
        out[5] = (e.mana / MAGE_MAX_MANA).clamp(0.0, 2.5);
        out[6] = (e.statuses.shield_hp / 80.0).clamp(0.0, 1.5);
        out[7] = (e.statuses.shield_cd / 8.0).clamp(0.0, 1.5);
        out[8] = (e.statuses.reflect_cd / 8.0).clamp(0.0, 1.5);
        out[9] = (e.statuses.reflect_timer / 2.0).clamp(0.0, 1.5);
        out[10] = ((e.x - me.x) / WORLD_W).clamp(-1.0, 1.0);
        out[11] = ((e.y - me.y) / WORLD_H).clamp(-1.0, 1.0);
        out[12] = ((e.vx - me.vx) / 500.0).clamp(-2.0, 2.0);
        out[13] = ((e.vy - me.vy) / 500.0).clamp(-2.0, 2.0);
    }
    out[14] = ((ally_hp - opp_hp) / (me.max_hp() * 2.0)).clamp(-1.5, 1.5);
    let threats = sim
        .projectiles
        .iter()
        .filter(|p| p.owner != mage_id)
        .count()
        + sim
            .boulders
            .iter()
            .filter(|b| b.owner != mage_id && (b.vx * b.vx + b.vy * b.vy) > 9000.0)
            .count();
    out[15] = (threats as f32 / 8.0).clamp(0.0, 2.0);
    out[16] = (me.max_mana() / MAGE_MAX_MANA).clamp(0.0, 2.5);
    out[17] = (me.statuses.overcharge_timer / 8.0).clamp(0.0, 1.5);
    out
}

#[inline]
pub fn mirror_priv_critic(mut p: [f32; PRIV_CRITIC_DIM]) -> [f32; PRIV_CRITIC_DIM] {
    p[10] = -p[10];
    p[12] = -p[12];
    p
}
