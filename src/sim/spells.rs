use crate::runes::{
    detect_spell_fusion, CompiledSpell, Rune, SpellSegment, WeaveType,
};
use crate::sim::entities::{GravityWell, TerrainChunk, BORDER_MARGIN, CURSOR_MAX_RADIUS, MAGE_RADIUS};
use crate::sim::fields::{ElementalFields, FIELD_W};
use crate::sim::fields::ParticleKind;
use crate::sim::terrain::{Material, CELL_SIZE, WORLD_H, WORLD_W};
use crate::sim::{SimState, FIXED_DT};


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectileKind {
    Bolt,
    Orb,
    Orbit,
    RuneTrap,
    Boomerang,
    Meteor,
    Tether,
}

#[derive(Debug, Clone)]
pub struct Projectile {
    pub kind: ProjectileKind,
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub mass: f32,
    pub life: f32,
    pub max_life: f32,
    pub pulse_timer: f32,
    pub orbit_angle: f32,
    pub armed: bool,
    pub bounces_left: u8,
    pub pierce_left: u8,
    pub homing: bool,
    pub heavy_arc: bool,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub color: [f32; 3],
    pub power_bonus: f32,
    pub cast_seq: u32,
    pub target_x: f32,
    pub target_y: f32,
    pub phase_state: u8,
    pub state_timer: f32,
    pub stuck_mage: Option<usize>,
    pub stuck_off_x: f32,
    pub stuck_off_y: f32,
    pub is_cluster_child: bool,
    pub boomerang_hit_mask: u8,
    pub meteor_drop_y: f32,
    pub stuck_chunk_idx: Option<usize>,
    pub portal_tp_cd: f32,
    pub tier: u8,
    pub orbit_blocks_left: u8,
    pub trap_second_pulse: bool,
    pub sticky_pulsed: bool,
    pub passed_solid_wall: bool,
    pub portal_split_done: bool,
}

#[derive(Debug, Clone)]
pub struct BeamEvent {
    pub owner: usize,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub power: f32,
    pub color: [f32; 3],
    pub life: f32,
    pub max_life: f32,
    pub clashed: bool,
    pub tier: u8,
}

pub const BEAM_TELEGRAPH_TIME: f32 = 0.12; // 7 ticks at 60 Hz
pub const BEAM_ACTIVE_TIME: f32 = 0.22;    // 13 ticks at 60 Hz

#[derive(Debug, Clone)]
pub struct ActiveBeam {
    pub owner: usize,
    pub x0: f32,
    pub y0: f32,
    pub dx: f32,
    pub dy: f32,
    pub x1: f32,
    pub y1: f32,
    pub telegraph_left: f32,
    pub active_left: f32,
    pub power_bonus: f32,
    pub base_power: f32,
    pub color: [f32; 3],
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub cast_seq: u32,
    pub reflects_left: u8,
    pub hit_mages_mask: u8,
    pub hit_world_done: bool,
    pub clashed: bool,
    pub annihilated: bool,
    pub clash_x: f32,
    pub clash_y: f32,
    pub tier: u8,
}

impl ActiveBeam {
    #[inline]
    pub fn is_telegraph(&self) -> bool {
        self.telegraph_left > 0.005
    }
}

/// Computes physical Beam power (`base_dmg * power_mult * power_bonus`) used for Beam Clash resolution.
pub fn segment_beam_power(seg: &SpellSegment, power_bonus: f32) -> f32 {
    let mut base_dmg = 0.0_f32;
    for (idx, &e) in seg.effects.iter().enumerate() {
        let t_mult = crate::runes::resonance_power_mult(seg.effect_tier(idx));
        base_dmg += match e {
            Rune::WorldSlash => 26.0,
            Rune::BlackHole => 24.0,
            Rune::Lightning | Rune::Shatter | Rune::Maelstrom => 22.0,
            Rune::Fire | Rune::Earth | Rune::Quake => 20.0,
            Rune::Acid | Rune::FrostSpike => 18.0,
            Rune::Ice => 16.0,
            Rune::ForcePush | Rune::Wind => 14.0,
            Rune::Water => 12.0,
            Rune::Oil | Rune::Smoke => 10.0,
            _ => 18.0,
        } * t_mult;
    }
    if base_dmg <= 0.0 {
        base_dmg = 18.0;
    }
    let beam_clash_mult = match seg.delivery_tier {
        0 | 1 => 1.00,
        2 => 1.25,
        3 => 1.50,
        _ => 1.80,
    };
    base_dmg * seg.power_mult() * power_bonus * beam_clash_mult
}

#[derive(Debug, Clone)]
pub struct SpellZone {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub tick_timer: f32,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub color: [f32; 3],
    pub cast_seq: u32,
    pub is_leyline: bool,
    pub is_barrier: bool,
    pub barrier_hp: f32,
    pub barrier_max_hp: f32,
    pub tier: u8,
    pub dispel_resist: bool,
}

#[derive(Debug, Clone)]
pub struct DelayedSegment {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub dir_x: f32,
    pub dir_y: f32,
    pub delay: f32,
    pub repeats_left: u8,
    pub repeat_interval: f32,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub cast_seq: u32,
    pub attached_mage: Option<usize>,
    pub attached_chunk_idx: Option<usize>,
    pub off_x: f32,
    pub off_y: f32,
    pub tier: u8,
    pub pull_done: bool,
    pub power_bonus: f32,
}

#[derive(Debug, Clone)]
pub struct TetherLink {
    pub owner: usize,
    pub target_mage: Option<usize>,
    pub target_chunk_idx: Option<usize>,
    pub wall_x: f32,
    pub wall_y: f32,
    pub has_wall: bool,
    pub max_dist: f32,
    pub life: f32,
    pub max_life: f32,
    pub color: [f32; 3],
    pub fire_conduct: f32,
    pub lightning_conduct: f32,
    pub tick_cd: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct PrismNode {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub life: f32,
    pub max_life: f32,
    pub refract_cd: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct NovaWave {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub cur_r: f32,
    pub max_r: f32,
    pub life: f32,
    pub max_life: f32,
    pub hit_mask: u8,
    pub chunk_hit_done: bool,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub color: [f32; 3],
    pub power_bonus: f32,
    pub cast_seq: u32,
    pub tier: u8,
    pub is_secondary: bool,
}

#[derive(Debug, Clone)]
pub struct QuakeWave {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub dir: f32,
    pub remaining: f32,
    pub step_acc: f32,
    pub hit_mask: u8,
    pub power: f32,
    pub segment: SpellSegment,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct StasisField {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct LevitatorZone {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct AnchorMark {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub life: f32,
    pub max_life: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct DecoyIllusion {
    pub owner: usize,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub facing: f32,
    pub hp: f32,
    pub life: f32,
    pub max_life: f32,
    pub max_mana: f32,
    pub grounded: bool,
    pub color: [f32; 3],
    pub tier: u8,
    pub hits_left: u8,
}

#[derive(Debug, Clone)]
pub struct MagnetPoint {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub life: f32,
    pub max_life: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct ObeliskEntity {
    pub owner: usize,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub life: f32,
    pub max_life: f32,
    pub fire_timer: f32,
    pub shots_left: u8,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub color: [f32; 3],
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct AstralEchoEntity {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub delay: f32,
    pub max_delay: f32,
    pub segment: SpellSegment,
    pub tail_segments: Vec<SpellSegment>,
    pub color: [f32; 3],
    pub cast_seq: u32,
    pub tier: u8,
    pub power_mult: f32,
}

#[derive(Debug, Clone)]
pub struct BlackHoleEntity {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub target_x: f32,
    pub target_y: f32,
    pub radius: f32,
    pub pull_radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub absorbed_mass: f32,
    pub eat_tick: u8,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct MaelstromEntity {
    pub owner: usize,
    pub x: f32,
    pub y: f32,
    pub dir: f32,
    pub radius: f32,
    pub height: f32,
    pub life: f32,
    pub max_life: f32,
    pub element: u8, // 0=Wind, 1=Fire, 2=Storm, 3=Acid
    pub tick_cd: f32,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct WorldSlashEntity {
    pub owner: usize,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub telegraph: f32,
    pub max_telegraph: f32,
    pub triggered: bool,
    pub fade: f32,
    pub power: f32,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct PortalPair {
    pub owner: usize,
    pub ax: f32,
    pub ay: f32,
    pub bx: f32,
    pub by: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct DomainField {
    pub owner: usize,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub elem: u8, // 0=Arcane, 1=Wind, 2=Ice, 3=Fire, 4=Lightning
    pub bolt_timer: f32,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct GolemEntity {
    pub owner: usize,
    pub team: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub life: f32,
    pub max_life: f32,
    pub material: Material,
    pub grounded: bool,
    pub attack_cd: f32,
    pub cast_seq: u32,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct MandalaEvent {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub color_a: [f32; 3],
    pub color_b: [f32; 3],
    pub dual_weave: bool,
    pub life: f32,
    pub max_life: f32,
    pub primary_rune: Rune,
    pub tier: u8,
}

#[derive(Debug, Clone)]
pub struct ClashFlash {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub color: [f32; 3],
    pub life: f32,
}

#[derive(Debug, Clone)]
pub struct CombatEvent {
    pub time: f32,
    pub text: String,
    pub color: [f32; 3],
}

impl SimState {

    /// Applies a real-time v3.0 single-hand rune action (`0=Idle, 1=CAST, 2=CLEAR, 3..47=Rune`).
    pub fn apply_live_rune_action(
        &mut self,
        mage_id: usize,
        action: u8,
        max_len: usize,
    ) -> bool {
        if mage_id >= self.mages.len() || action == 0 {
            return false;
        }
        if !self.mages[mage_id].alive {
            return false;
        }
        if action == 2 {
            if self.mages[mage_id].statuses.clear_cd > 0.0 || self.mages[mage_id].statuses.jinx_timer > 0.0 {
                return false;
            }
            let was_len = self.mages[mage_id].rune_buf.runes.len();
            let over_max_mana = was_len > 0
                && self.mages[mage_id].rune_buf.estimated_mana() > self.mages[mage_id].max_mana();
            let (mx, my) = (self.mages[mage_id].x, self.mages[mage_id].y);
            self.mages[mage_id].rune_buf.clear();
            self.mages[mage_id].rune_buf.channel_cd = 0;
            self.mages[mage_id].statuses.clear_cd = 0.55;
            self.mages[mage_id].max_buf_len_since_cast = 0;
            self.mages[mage_id].pops_since_cast = 0;
            if !over_max_mana {
                self.mages[mage_id].non_deadlock_clears =
                    self.mages[mage_id].non_deadlock_clears.saturating_add(1);
            }
            if was_len > 0 && self.record_visual_events {
                self.push_vfx(crate::sim::VisualEvent::SpellClear {
                    mage_id,
                    x: mx,
                    y: my,
                    count: was_len as u8,
                    life: 0.34,
                    max_life: 0.34,
                });
                if was_len >= 2 {
                    self.clash_flashes.push(ClashFlash {
                        x: mx,
                        y: my - 12.0,
                        radius: 20.0,
                        color: [0.65, 0.72, 0.95],
                        life: 0.16,
                    });
                    self.push_popup(mx, my - 40.0, "CANCEL", [0.72, 0.78, 0.96], 0.92);
                }
            }
            return true;
        }
        if action == crate::runes::RUNE_ACTION_POP {
            let m = &mut self.mages[mage_id];
            if m.rune_buf.runes.is_empty() || m.statuses.jinx_timer > 0.0 {
                return false;
            }
            let est_cost = m.rune_buf.estimated_mana();
            let over_max_mana = est_cost > m.max_mana();
            if !over_max_mana && (m.pop_cd > 0.0 || m.pops_since_cast >= 4) {
                return false;
            }
            let Some(popped) = m.rune_buf.runes.pop() else {
                return false;
            };
            m.rune_buf.stale_timer = 0.0;
            m.pop_cd = if over_max_mana { 0.0 } else { 0.40 };
            if !over_max_mana {
                m.pops_since_cast = m.pops_since_cast.saturating_add(1);
            }
            m.total_pops = m.total_pops.saturating_add(1);
            let (mx, my, buf_after) = (m.x, m.y, m.rune_buf.runes.len() as u8);
            if self.record_visual_events {
                self.push_vfx(crate::sim::VisualEvent::RunePop {
                    mage_id,
                    x: mx,
                    y: my,
                    rune: popped,
                    buf_len_after: buf_after,
                    color: popped.color(),
                    life: 0.30,
                    max_life: 0.30,
                });
            }
            return true;
        }
        if self.mages[mage_id].statuses.silenced > 0.0
            || self.mages[mage_id].statuses.frozen > 0.0
            || self.mages[mage_id].statuses.jinx_timer > 0.0
        {
            return false;
        }
        if action >= 3 && (action as usize) < 3 + Rune::COUNT {
            let rune = Rune::ALL[(action - 3) as usize];
            if self.round_banned_mask[rune as usize] {
                return false;
            }
            if !matches!(rune, Rune::SelfCast | Rune::Bolt | Rune::Heal | Rune::Shield)
                && self.mages[mage_id].rune_cooldowns[rune as usize] > 0.0
            {
                return false;
            }
            if rune == Rune::Sacrifice {
                let m = &self.mages[mage_id];
                let max_hp = m.max_hp();
                let next_sac_cost = crate::runes::estimate_sacrifice_hp_cost(
                    &m.rune_buf.runes,
                    Some(Rune::Sacrifice),
                    max_hp,
                );
                if m.hp <= next_sac_cost + max_hp * 0.12 {
                    return false;
                }
            }
            if rune == Rune::Heal {
                let m = &self.mages[mage_id];
                let has_wounded_ally = self.mode.is_team_mode()
                    && self
                        .mages
                        .iter()
                        .any(|o| o.alive && o.id != mage_id && o.team == m.team && o.hp < o.max_hp() - 10.0);
                if m.heal_cd > 0.0 || (m.hp >= m.max_hp() - 10.0 && !has_wounded_ally) {
                    return false;
                }
            }
            let pushed = self.mages[mage_id].rune_buf.push_rune(rune, max_len);
            if pushed {
                let m = &mut self.mages[mage_id];
                m.hand_glow = 0.65;
                let new_len = m.rune_buf.runes.len() as u8;
                if new_len > m.max_buf_len_since_cast {
                    m.max_buf_len_since_cast = new_len;
                }
                let mut consec_tier = 0u8;
                for &br in m.rune_buf.runes.iter().rev() {
                    if br == rune {
                        consec_tier = (consec_tier + 1).min(crate::runes::MAX_RESONANCE_TIER);
                    } else {
                        break;
                    }
                }
                let consec_tier = consec_tier.max(1);
                let (mx, my) = (m.x, m.y);
                if self.record_visual_events {
                    let vfx_life = 0.28 + 0.05 * (consec_tier - 1) as f32;
                    self.push_vfx(crate::sim::VisualEvent::RuneWeave {
                        mage_id,
                        x: mx,
                        y: my,
                        rune,
                        buf_len: new_len,
                        tier: consec_tier,
                        color: rune.color(),
                        life: vfx_life,
                        max_life: vfx_life,
                    });
                }
            }
            return pushed;
        }
        let (mut compiled, formula_str, origin_x, origin_y, dir_x, dir_y, target_x, target_y) = {
            let m = &self.mages[mage_id];
            if m.rune_buf.runes.is_empty() || m.rune_buf.global_cd > 0.0 {
                return false;
            }
            let Ok(comp) = crate::runes::compile_spell(&m.rune_buf.runes) else {
                return false;
            };
            if m.mana < comp.mana_cost {
                return false;
            }
            for &r in &comp.runes {
                if self.round_banned_mask[r as usize] {
                    return false;
                }
                if !matches!(r, Rune::SelfCast | Rune::Bolt | Rune::Heal | Rune::Shield) && m.rune_cooldowns[r as usize] > 0.0 {
                    return false;
                }
            }
            if comp.runes.contains(&Rune::Sacrifice) {
                let max_hp = m.max_hp();
                let sac_hp_total: f32 = comp.segments.iter().map(|s| s.sacrifice_hp_cost_for(max_hp)).sum();
                if m.hp <= sac_hp_total + max_hp * 0.12 {
                    return false;
                }
            }
            if comp.runes.contains(&Rune::Reflect)
                && (m.statuses.reflect_timer > 0.0 || m.statuses.reflect_cd > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Shield) && (m.statuses.shield_cd > 0.0 || m.statuses.shield_hp > 10.0) {
                return false;
            }
            if crate::runes::is_pure_heal_spell(&comp.runes) {
                let has_wounded_ally = self.mode.is_team_mode()
                    && self
                        .mages
                        .iter()
                        .any(|o| o.alive && o.id != mage_id && o.team == m.team && o.hp < o.max_hp() - 10.0);
                if m.heal_cd > 0.0 || (m.hp >= m.max_hp() - 10.0 && !has_wounded_ally) {
                    return false;
                }
            }
            if comp.runes.contains(&Rune::Cleanse) && (m.statuses.cleanse_cd > 0.0 || !m.statuses.has_any_debuff()) {
                return false;
            }
            if comp.runes.contains(&Rune::ManaFont)
                && (m.statuses.mana_font_cd > 0.0 || m.statuses.overcharge_timer > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Dispel) && m.statuses.dispel_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Stasis) && m.statuses.stasis_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Jinx) && m.statuses.jinx_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Decoy) && m.statuses.decoy_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Anchor) && m.statuses.anchor_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Levitator) && m.statuses.levitator_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Multiply) && m.statuses.multiply_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Obelisk)
                && (m.statuses.obelisk_cd > 0.0 || self.obelisks.iter().any(|o| o.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::AstralEcho)
                && (m.statuses.astral_echo_cd > 0.0 || self.astral_echoes.iter().any(|e| e.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::BlackHole)
                && (m.statuses.black_hole_cd > 0.0 || self.black_holes.iter().any(|b| b.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::Maelstrom)
                && (m.statuses.maelstrom_cd > 0.0 || self.maelstroms.iter().any(|ms| ms.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::WorldSlash) && m.statuses.world_slash_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Portal)
                && (m.statuses.portal_cd > 0.0 || self.portals.iter().any(|p| p.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::Rewind) && m.statuses.rewind_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Mimic)
                && (m.statuses.mimic_cd > 0.0 || !self.has_enemy_mimic_spell(mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::SpiritWalk)
                && (m.statuses.spirit_walk_cd > 0.0 || m.statuses.spirit_walk_timer > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Domain)
                && (m.statuses.domain_cd > 0.0 || self.domains.iter().any(|d| d.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::Devour)
                && (m.statuses.devour_cd > 0.0 || m.statuses.devour_timer > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::ChronoHaste)
                && (m.statuses.chrono_haste_cd > 0.0 || m.statuses.chrono_haste_timer > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Golem)
                && (m.statuses.golem_cd > 0.0 || self.golems.iter().any(|g| g.owner == mage_id))
            {
                return false;
            }
            if comp.runes.contains(&Rune::Architect) && m.statuses.architect_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Solidify) && m.statuses.solidify_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::Briar) && m.statuses.briar_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::SoulLink) && m.statuses.soul_link_cd > 0.0 {
                return false;
            }
            if comp.runes.contains(&Rune::NullField)
                && (m.statuses.null_field_cd > 0.0 || self.null_fields.iter().any(|nf| nf.owner == mage_id))
            {
                return false;
            }
            let mut dx = m.aim_x - m.x;
            let mut dy = m.aim_y - m.y;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            dx /= len;
            dy /= len;
            let fstr = m
                .rune_buf
                .runes
                .iter()
                .map(|r| r.name())
                .collect::<Vec<_>>()
                .join(" -> ");
            (comp, fstr, m.x, m.y, dx, dy, m.aim_x, m.aim_y)
        };

        for &r in &compiled.runes {
            self.rune_usage_counts[r as usize] += 1;
        }
        self.total_live_spell_len += compiled.runes.len() as u64;
        self.total_live_casts += 1;

        let is_offensive = compiled.primary_delivery != Rune::SelfCast
            || compiled.runes.iter().any(|r| {
                matches!(
                    r,
                    Rune::Fire
                        | Rune::Water
                        | Rune::Ice
                        | Rune::Lightning
                        | Rune::Earth
                        | Rune::Wind
                        | Rune::GravityWell
                        | Rune::Acid
                        | Rune::Shatter
                        | Rune::ForcePush
                        | Rune::Siphon
                        | Rune::Swap
                        | Rune::ManaDrain
                        | Rune::Hurl
                        | Rune::Redirect
                        | Rune::Oil
                        | Rune::Magnet
                        | Rune::Quake
                        | Rune::FrostSpike
                        | Rune::Dispel
                        | Rune::Jinx
                        | Rune::Levitator
                        | Rune::Pulverize
                        | Rune::Nova
                        | Rune::Meteor
                        | Rune::Boomerang
                        | Rune::Tether
                        | Rune::Obelisk
                        | Rune::BlackHole
                        | Rune::Maelstrom
                        | Rune::WorldSlash
                        | Rune::Mimic
                        | Rune::Domain
                        | Rune::Golem
                )
            });

        let (fusion_triggered, cast_seq) = {
            let m = &mut self.mages[mage_id];
            m.mana -= compiled.mana_cost;
            let max_hp = m.max_hp();
            let sac_hp_total: f32 = compiled.segments.iter().map(|s| s.sacrifice_hp_cost_for(max_hp)).sum();
            if sac_hp_total > 0.0 {
                let before_hp = m.hp;
                m.hp = (m.hp - sac_hp_total).max(1.0);
                m.damage_taken += (before_hp - m.hp).max(0.0);
                if compiled.segments.iter().any(|s| s.sacrifice_tier >= 4) {
                    m.statuses.sacrifice_haste = m.statuses.sacrifice_haste.max(1.6);
                }
            }
            m.vx -= dir_x * compiled.recoil * 0.45;
            m.vy -= dir_y * compiled.recoil * 0.45;
            let cseq = if is_offensive {
                m.offensive_casts += 1;
                m.offensive_casts
            } else {
                0
            };

            // v4.3.0 Per-Rune Rotational Cooldown applied ONLY on successful CAST (max with existing so longer special CDs never shrink)
            for &r in &compiled.runes {
                let rot_cd = r.cast_rotation_cd();
                if rot_cd > 0.0 {
                    let slot = r as usize;
                    m.rune_cooldowns[slot] = m.rune_cooldowns[slot].max(rot_cd);
                }
            }
            let has_reflect = compiled.runes.contains(&Rune::Reflect);
            let has_shield = compiled.runes.contains(&Rune::Shield);
            let mut gcd = (compiled.cooldown * 0.65).clamp(0.18, 3.0);
            if has_reflect {
                gcd = gcd.max(2.5);
                m.statuses.reflect_cd = 2.5;
            }
            if has_shield {
                let shield_stack = compiled
                    .runes
                    .iter()
                    .filter(|&&r| r == Rune::Shield)
                    .count()
                    .clamp(1, 4);
                gcd = gcd.max(2.0);
                m.statuses.shield_cd = 2.5 + 0.4 * (shield_stack - 1) as f32;
            }
            if compiled.runes.contains(&Rune::Cleanse) {
                m.statuses.cleanse_cd = 4.5;
            }
            if compiled.runes.contains(&Rune::Heal) {
                if m.heal_cd <= 0.0 {
                    let heal_stack = compiled
                        .runes
                        .iter()
                        .filter(|&&r| r == Rune::Heal)
                        .count()
                        .clamp(1, 4);
                    m.heal_cd = 1.5 + 0.35 * (heal_stack - 1) as f32;
                    m.heal_casts = m.heal_casts.saturating_add(1);
                } else {
                    // Mixed spell cast while Heal is on CD: strip Heal from executing segments so other effects still fire
                    for seg in &mut compiled.segments {
                        seg.effects.retain(|&e| e != Rune::Heal);
                    }
                }
            }
            if compiled.runes.contains(&Rune::ManaFont) {
                m.statuses.mana_font_cd = 8.5;
            }
            if compiled.runes.contains(&Rune::Dispel) {
                m.statuses.dispel_cd = 4.5;
            }
            if compiled.runes.contains(&Rune::Stasis) {
                m.statuses.stasis_cd = 6.0;
            }
            if compiled.runes.contains(&Rune::Jinx) {
                m.statuses.jinx_cd = 4.0;
            }
            if compiled.runes.contains(&Rune::Decoy) {
                m.statuses.decoy_cd = 6.5;
            }
            if compiled.runes.contains(&Rune::Levitator) {
                m.statuses.levitator_cd = 3.5;
            }
            if compiled.runes.contains(&Rune::Multiply) {
                m.statuses.multiply_cd = 4.5;
            }
            if compiled.runes.contains(&Rune::Obelisk) {
                m.statuses.obelisk_cd = 8.0;
            }
            if compiled.runes.contains(&Rune::AstralEcho) {
                m.statuses.astral_echo_cd = 5.5;
            }
            if compiled.runes.contains(&Rune::BlackHole) {
                m.statuses.black_hole_cd = 9.0;
            }
            if compiled.runes.contains(&Rune::Maelstrom) {
                m.statuses.maelstrom_cd = 8.0;
            }
            if compiled.runes.contains(&Rune::WorldSlash) {
                m.statuses.world_slash_cd = 6.5;
            }
            if compiled.runes.contains(&Rune::Portal) {
                m.statuses.portal_cd = 7.0;
            }
            if compiled.runes.contains(&Rune::Rewind) {
                m.statuses.rewind_cd = 8.5;
            }
            if compiled.runes.contains(&Rune::Mimic) {
                m.statuses.mimic_cd = 6.5;
            }
            if compiled.runes.contains(&Rune::SpiritWalk) {
                m.statuses.spirit_walk_cd = 7.5;
            }
            if compiled.runes.contains(&Rune::Domain) {
                m.statuses.domain_cd = 14.0;
            }
            if compiled.runes.contains(&Rune::Devour) {
                m.statuses.devour_cd = 7.0;
            }
            if compiled.runes.contains(&Rune::ChronoHaste) {
                m.statuses.chrono_haste_cd = 9.0;
            }
            if compiled.runes.contains(&Rune::Golem) {
                m.statuses.golem_cd = 9.0;
            }
            if compiled.runes.contains(&Rune::Architect) {
                m.statuses.architect_cd = 4.0;
            }
            if compiled.runes.contains(&Rune::Solidify) {
                m.statuses.solidify_cd = 5.5;
            }
            if compiled.runes.contains(&Rune::Briar) {
                m.statuses.briar_cd = 2.5;
            }
            if compiled.runes.contains(&Rune::SoulLink) {
                m.statuses.soul_link_cd = 5.0;
            }
            if compiled.runes.contains(&Rune::NullField) {
                m.statuses.null_field_cd = 5.5;
            }
            m.rune_buf.clear();
            m.rune_buf.global_cd = gcd;
            m.hand_glow = 1.0;
            m.max_buf_len_since_cast = 0;
            m.pops_since_cast = 0;

            if m.cast_history.len() >= 4 {
                m.cast_history.remove(0);
            }
            m.cast_history.push(formula_str);
            m.cast_history_embeds.rotate_left(1);
            m.cast_history_embeds[3] = compiled.embedding;
            m.style_counters.record_cast(&compiled);

            let fusion = detect_spell_fusion(&compiled.runes);
            if fusion.is_some() {
                m.weaves += 1;
            }
            (fusion, cseq)
        };

        if mage_id < 4 && !compiled.runes.contains(&Rune::Mimic) {
            self.last_cast_by_mage[mage_id] = (self.tick.max(1), compiled.runes.clone(), compiled.mana_cost);
        }
        if self.record_visual_events && compiled.runes.len() >= self.round_best_combo_len {
            self.round_best_combo_len = compiled.runes.len();
            self.round_best_combo_runes = compiled.runes.clone();
            self.round_best_combo_mage = self.mages[mage_id].name.clone();
        }
        self.active_cast_seq = cast_seq;
        self.emit_fusion_and_execute(
            mage_id,
            &compiled,
            fusion_triggered,
            origin_x,
            origin_y,
            dir_x,
            dir_y,
            target_x,
            target_y,
        );
        self.active_cast_seq = 0;
        true
    }

    pub fn cast_spell(&mut self, mage_id: usize, slot_idx: usize) -> bool {
        if slot_idx >= 4 || mage_id >= self.mages.len() {
            return false;
        }
        let (compiled, origin_x, origin_y, dir_x, dir_y, target_x, target_y) = {
            let m = &self.mages[mage_id];
            if !m.alive || m.statuses.silenced > 0.0 || m.statuses.frozen > 0.0 {
                return false;
            }
            if m.cooldowns[slot_idx] > 0.0 {
                return false;
            }
            let Ok(comp) = m.grimoire.slots[slot_idx].compile() else {
                return false;
            };
            if m.mana < comp.mana_cost {
                return false;
            }
            if comp.runes.contains(&Rune::ManaFont)
                && (m.statuses.mana_font_cd > 0.0 || m.statuses.overcharge_timer > 0.0)
            {
                return false;
            }
            let mut dx = m.aim_x - m.x;
            let mut dy = m.aim_y - m.y;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            dx /= len;
            dy /= len;
            (comp, m.x, m.y, dx, dy, m.aim_x, m.aim_y)
        };

        let fusion_triggered = {
            let m = &mut self.mages[mage_id];
            m.mana -= compiled.mana_cost;
            m.cooldowns[slot_idx] = compiled.cooldown;
            if compiled.runes.contains(&Rune::ManaFont) {
                m.statuses.mana_font_cd = 8.5;
            }
            m.vx -= dir_x * compiled.recoil * 0.45;
            m.vy -= dir_y * compiled.recoil * 0.45;
            m.hand_glow = 1.0;
            let fusion = detect_spell_fusion(&compiled.runes);
            if fusion.is_some() {
                m.weaves += 1;
            }
            fusion
        };

        self.emit_fusion_and_execute(
            mage_id,
            &compiled,
            fusion_triggered,
            origin_x,
            origin_y,
            dir_x,
            dir_y,
            target_x,
            target_y,
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fusion_and_execute(
        &mut self,
        mage_id: usize,
        compiled: &CompiledSpell,
        fusion_triggered: Option<WeaveType>,
        origin_x: f32,
        origin_y: f32,
        dir_x: f32,
        dir_y: f32,
        target_x: f32,
        target_y: f32,
    ) {
        let col_a = compiled.primary_effect.color();
        if self.record_visual_events {
            let cast_life = 0.34 + 0.045 * (compiled.max_resonance_tier.clamp(1, 4) as f32)
                + if compiled.runes.len() >= 8 { 0.08 } else { 0.0 };
            self.push_vfx(crate::sim::VisualEvent::SpellCast {
                mage_id,
                x: origin_x,
                y: origin_y,
                dir_x,
                dir_y,
                rune_count: compiled.runes.len().min(16) as u8,
                max_tier: compiled.max_resonance_tier.clamp(1, 4),
                primary_rune: compiled.primary_effect,
                color: col_a,
                life: cast_life,
                max_life: cast_life,
            });
        }
        if let Some(wt) = fusion_triggered {
            let col_b = match wt {
                WeaveType::BlueFireJet => [0.20, 0.72, 1.0],
                WeaveType::MagmaBoulder => [1.0, 0.35, 0.08],
                WeaveType::CryoWall => [0.55, 0.96, 1.0],
                WeaveType::StormArc => [0.95, 0.95, 0.35],
                WeaveType::OrbitalSingularity => [0.68, 0.30, 1.0],
                WeaveType::PrismaticDome => [0.92, 0.96, 1.0],
            };
            self.mandalas.push(MandalaEvent {
                x: origin_x + dir_x * 22.0,
                y: origin_y + dir_y * 22.0,
                radius: 44.0,
                color_a: col_a,
                color_b: col_b,
                dual_weave: true,
                life: 0.45,
                max_life: 0.45,
                primary_rune: compiled.primary_effect,
                tier: compiled.max_resonance_tier,
            });
            self.execute_weave(mage_id, wt, origin_x, origin_y, dir_x, dir_y, target_x, target_y);
            self.weave_counts[(wt as usize).min(5)] += 1;
            if self.record_visual_events {
                self.push_event(
                    format!("{} FUSION: {}!", self.mages[mage_id].name, wt.name()),
                    col_b,
                );
                self.push_popup(origin_x, origin_y - 52.0, format!("{}!", wt.name().to_uppercase()), col_b, 1.32);
            }
            self.add_shake(6.0);
        } else {
            self.mandalas.push(MandalaEvent {
                x: origin_x + dir_x * 18.0,
                y: origin_y + dir_y * 18.0,
                radius: 26.0,
                color_a: col_a,
                color_b: col_a,
                dual_weave: false,
                life: 0.25,
                max_life: 0.25,
                primary_rune: compiled.primary_effect,
                tier: compiled.max_resonance_tier,
            });
        }

        let power_bonus = if fusion_triggered.is_some() { 1.15 } else { 1.0 };
        self.execute_compiled_spell(
            mage_id,
            compiled,
            origin_x,
            origin_y,
            dir_x,
            dir_y,
            target_x,
            target_y,
            power_bonus,
        );
    }

    #[allow(dead_code)]
    fn nearest_threat_projectile(&self, mage_id: usize, radius: f32) -> Option<(f32, f32)> {
        let m = self.mages.get(mage_id)?;
        let mut best_d2 = radius * radius;
        let mut best = None;
        for p in &self.projectiles {
            if p.owner == mage_id {
                continue;
            }
            let dx = p.x - m.x;
            let dy = p.y - m.y;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some((p.x, p.y));
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_weave(
        &mut self,
        owner: usize,
        wt: WeaveType,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        tx: f32,
        ty: f32,
    ) {
        match wt {
            WeaveType::BlueFireJet => {
                // High-temp Blue Fire jet + strong reactive recoil for flight!
                if let Some(m) = self.mages.get_mut(owner) {
                    m.vx -= dx * 260.0;
                    m.vy -= dy * 260.0;
                }
                self.fields
                    .add_wind_impulse(ox + dx * 60.0, oy + dy * 60.0, 120.0, dx * 520.0, dy * 520.0, 120.0);
                for k in 0..18 {
                    let spread = ((k as f32) - 8.5) * 0.03;
                    let ca = spread.cos();
                    let sa = spread.sin();
                    let vx = (dx * ca - dy * sa) * 560.0;
                    let vy = (dx * sa + dy * ca) * 560.0;
                    self.fields.spawn_particle(
                        ox + dx * 24.0,
                        oy + dy * 24.0,
                        vx,
                        vy,
                        0.85,
                        ParticleKind::BlueFire,
                        owner as i8,
                    );
                }
            }
            WeaveType::MagmaBoulder => {
                self.boulders.push(TerrainChunk {
x: ox + dx * 32.0,
                    y: oy + dy * 32.0,
                    vx: dx * 580.0,
                    vy: dy * 580.0 - 90.0,
                    radius: 22.0,
                    mass: 2.2,
                    angle: 0.0,
                    ang_vel: 5.0,
                    hp: 95.0,
                    life: 5.0,
                    owner,
                    is_magma: true,
                    is_ice: false,
            half_w: 20.0, half_h: 16.0, material: Material::Stone, max_hp: 100.0, on_ground_time: 0.0, is_hurled: false,
            portal_tp_cd: 0.0, tier: 2,
        });
            }
            WeaveType::CryoWall => {
                // Instant frozen ice wall / barrier at target
                self.terrain.fill_circle(tx, ty, 30.0, Material::Ice);
                for k in 0..10 {
                    let ang = (k as f32) * std::f32::consts::TAU / 10.0;
                    self.fields.spawn_particle(
                        tx,
                        ty,
                        ang.cos() * 240.0,
                        ang.sin() * 240.0,
                        1.2,
                        ParticleKind::IceShard,
                        owner as i8,
                    );
                }
            }
            WeaveType::StormArc => {
                // Leaves dense wet trail (6.0s) + immediate chained lightning strike!
                for step in 1..=10 {
                    let px = ox + dx * (step as f32 * 32.0);
                    let py = oy + dy * (step as f32 * 32.0);
                    self.fields
                        .spawn_particle(px, py, dx * 80.0, dy * 80.0, 6.0, ParticleKind::Water, owner as i8);
                }
                self.trigger_lightning_strike(ox + dx * 180.0, oy + dy * 180.0, 32.0, Some(owner));
            }
            WeaveType::OrbitalSingularity => {
                self.gravity_wells.push(GravityWell {
                    x: tx,
                    y: ty,
                    radius: 260.0,
                    strength: 185.0,
                    life: 3.2,
                    max_life: 3.2,
                    owner,
                    tier: 2,
                });
            }
            WeaveType::PrismaticDome => {
                if let Some(m) = self.mages.get_mut(owner) {
                    m.statuses.shield_hp = (m.statuses.shield_hp + 55.0).min(95.0);
                    m.statuses.shield_timer = m.statuses.shield_timer.max(3.0);
                    m.statuses.reflect_timer = m.statuses.reflect_timer.max(1.1);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_compiled_spell(
        &mut self,
        owner: usize,
        compiled: &CompiledSpell,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        tx: f32,
        ty: f32,
        power_bonus: f32,
    ) {
        let seg = compiled.segments[0].clone();
        let tail = compiled.segments[1..].to_vec();
        self.execute_segment(owner, seg, tail, ox, oy, dx, dy, tx, ty, power_bonus);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_segment(
        &mut self,
        owner: usize,
        seg: SpellSegment,
        tail: Vec<SpellSegment>,
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        tx: f32,
        ty: f32,
        power_bonus: f32,
    ) {
        // Domain T4 Supreme Domain: +20% own spell power inside own T4 domain
        let dom_boost = if let Some(m) = self.mages.get(owner) {
            let inside_t4_dom = self.domains.iter().any(|d| {
                d.owner == owner && d.tier >= 4 && {
                    let ddx = m.x - d.x;
                    let ddy = m.y - d.y;
                    ddx * ddx + ddy * ddy <= d.radius * d.radius
                }
            });
            if inside_t4_dom { 1.20 } else { 1.0 }
        } else {
            1.0
        };
        let power_bonus = power_bonus * dom_boost;
        let seg_tier = seg.max_tier();
        let d_tier = seg.delivery_tier.clamp(1, crate::runes::MAX_RESONANCE_TIER);
        let d_scale = crate::runes::resonance_scale_mult(d_tier);

        let (ox, oy) = if seg.warp_origin {
            let (wx, wy) = self.find_safe_blink_pos(ox, oy, tx, ty);
            self.mandalas.push(MandalaEvent {
                x: wx,
                y: wy,
                radius: 30.0 * crate::runes::resonance_scale_mult(seg.warp_origin_tier.max(1)),
                color_a: [0.56, 0.44, 1.0],
                color_b: [0.90, 0.72, 1.0],
                dual_weave: true,
                life: 0.30,
                max_life: 0.30,
                primary_rune: Rune::Warp,
                tier: seg.warp_origin_tier.max(1),
            });
            (wx, wy)
        } else {
            (ox, oy)
        };
        if seg.astral_echo {
            // Strict anti-recursion: echo_seg.astral_echo = false
            let ae_t = seg.astral_echo_tier.max(1);
            let mut echo_seg = seg.clone();
            echo_seg.astral_echo = false;
            echo_seg.astral_echo_tier = 0;
            let echo_color = echo_seg.effects.first().copied().unwrap_or(Rune::AstralEcho).color();
            self.astral_echoes.retain(|e| e.owner != owner);
            let (delay1, p_mult) = match ae_t {
                1 => (1.10, 0.85),
                2 => (0.85, 1.02),
                3 => (0.85, 1.00),
                _ => (0.65, 0.90),
            };
            self.astral_echoes.push(AstralEchoEntity {
                owner,
                x: ox,
                y: oy,
                delay: delay1,
                max_delay: delay1,
                segment: echo_seg.clone(),
                tail_segments: tail.clone(),
                color: echo_color,
                cast_seq: self.active_cast_seq,
                tier: ae_t,
                power_mult: p_mult,
            });
            if ae_t >= 4 {
                // T4 Twin Astral Echo: second echo at 1.15s (still with astral_echo=false recursion lock)
                self.astral_echoes.push(AstralEchoEntity {
                    owner,
                    x: ox,
                    y: oy,
                    delay: 1.15,
                    max_delay: 1.15,
                    segment: echo_seg,
                    tail_segments: Vec::new(),
                    color: [1.0, 0.88, 0.45],
                    cast_seq: self.active_cast_seq,
                    tier: ae_t,
                    power_mult: 0.80,
                });
            }
            if let Some(m) = self.mages.get_mut(owner) {
                m.statuses.astral_echo_cd = m.statuses.astral_echo_cd.max(5.5);
            }
            self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                x: ox, y: oy, radius: 32.0 * crate::runes::resonance_scale_mult(ae_t), color: [0.96, 0.82, 0.36], life: 0.28, max_life: 0.28,
            });
        }
        let delivery = seg.delivery.unwrap_or(Rune::Bolt);
        let fan_count: usize = match seg.split_count {
            0 => 1,
            1 | 2 => 3,
            3 => 4,
            _ => 5,
        };
        let fan_power = match seg.split_count {
            0 => power_bonus,
            1 => power_bonus * 0.55,
            2 => power_bonus * 0.62,
            3 => power_bonus * 0.54,
            _ => power_bonus * 0.48,
        };
        if seg.accelerate_count >= 4 {
            // T4 Accelerate sonic boom burst on launch
            self.fields.spawn_burst(ox + dx * 20.0, oy + dy * 20.0, 10, ParticleKind::Spark, 220.0);
        }
        let color = seg
            .effects
            .first()
            .copied()
            .unwrap_or(Rune::Fire)
            .color();

        match delivery {
            Rune::SelfCast => {
                let self_pwr = fan_power * match d_tier {
                    1 => 1.0,
                    2 => 1.15,
                    3 => 1.22,
                    _ => 1.25,
                };
                if d_tier >= 2 {
                    // T2+: light radial push away from self
                    for m in &mut self.mages {
                        if m.alive && m.id != owner {
                            let rdx = m.x - ox;
                            let rdy = m.y - oy;
                            let d2 = rdx * rdx + rdy * rdy;
                            if d2 < 95.0 * 95.0 {
                                let d = d2.sqrt().max(1.0);
                                m.vx += (rdx / d) * 140.0;
                                m.vy += (rdy / d) * 100.0 - 40.0;
                            }
                        }
                    }
                }
                if d_tier >= 3 {
                    // T3+: clears 1 close enemy projectile (< 42 px)
                    if let Some(pos) = self.projectiles.iter().position(|p| {
                        p.owner != owner && (p.x - ox).hypot(p.y - oy) < 42.0
                    }) {
                        self.projectiles.swap_remove(pos);
                    }
                }
                if d_tier >= 4 {
                    // T4: 0.15s mini absorption barrier on cast
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.cast_barrier_timer = m.statuses.cast_barrier_timer.max(0.15);
                    }
                }
                let hit_def = self.apply_segment_effects(owner, &seg, ox, oy, dx, dy, Some(owner), self_pwr);
                self.dispatch_tail_triggers_full(owner, &tail, ox, oy, dx, dy, false, hit_def, if seg.sticky { Some(owner) } else { None }, self_pwr);
            }
            Rune::Touch => {
                let reach = 84.0 * match d_tier {
                    1 => 1.0,
                    2 => 1.30,
                    3 => 1.45,
                    _ => 1.65,
                };
                let touch_pwr = fan_power * match d_tier {
                    1 => 1.45,
                    2 => 1.60,
                    3 => 1.80,
                    _ => 2.00,
                };
                let hx = ox + dx * reach;
                let hy = oy + dy * reach;
                if d_tier >= 4 {
                    // T4: close-range wave destroys enemy projectiles in cone
                    self.projectiles.retain(|p| {
                        if p.owner == owner {
                            return true;
                        }
                        let pdx = p.x - ox;
                        let pdy = p.y - oy;
                        let dist = pdx.hypot(pdy);
                        let dot = if dist > 1.0 { (pdx * dx + pdy * dy) / dist } else { 1.0 };
                        !(dist <= reach + 24.0 && dot >= 0.35)
                    });
                }
                let hit_def = self.apply_segment_effects(owner, &seg, hx, hy, dx, dy, None, touch_pwr);
                if d_tier >= 3 {
                    // T3+: piercing shock-cone further forward
                    let hx2 = ox + dx * (reach * 0.55);
                    let hy2 = oy + dy * (reach * 0.55);
                    self.fields.spawn_burst(hx2, hy2, 8, ParticleKind::Spark, 190.0);
                }
                self.dispatch_tail_triggers_full(owner, &tail, hx, hy, dx, dy, false, hit_def, None, fan_power);
            }
            Rune::Beam => {
                for k in 0..fan_count {
                    let ang_off = if fan_count > 1 {
                        ((k as f32) - (fan_count as f32 - 1.0) * 0.5) * 0.14
                    } else {
                        0.0
                    };
                    let bdx = dx * ang_off.cos() - dy * ang_off.sin();
                    let bdy = dx * ang_off.sin() + dy * ang_off.cos();
                    self.spawn_active_beam(
                        owner,
                        &seg,
                        &tail,
                        ox,
                        oy,
                        bdx,
                        bdy,
                        fan_power,
                        color,
                        3,
                        BEAM_TELEGRAPH_TIME,
                    );
                }
            }
            Rune::Bolt | Rune::Orb | Rune::RuneTrap | Rune::Boomerang | Rune::Tether => {
                let kind = match delivery {
                    Rune::Orb => ProjectileKind::Orb,
                    Rune::RuneTrap => ProjectileKind::RuneTrap,
                    Rune::Boomerang => ProjectileKind::Boomerang,
                    Rune::Tether => ProjectileKind::Tether,
                    _ => ProjectileKind::Bolt,
                };
                let speed_scale = if seg.phase { 0.78 } else { 1.0 };
                let bolt_tier_spd = if kind == ProjectileKind::Bolt {
                    match d_tier {
                        1 => 1.0,
                        2 => 1.20,
                        3 => 1.30,
                        _ => 1.42,
                    }
                } else {
                    1.0
                };
                let base_speed = match kind {
                    ProjectileKind::Bolt => 720.0 * bolt_tier_spd,
                    ProjectileKind::Orb => 280.0,
                    ProjectileKind::RuneTrap => 340.0,
                    ProjectileKind::Boomerang => 680.0 * if d_tier >= 2 { 1.12 } else { 1.0 },
                    ProjectileKind::Tether => 880.0 * if d_tier >= 2 { 1.15 } else { 1.0 },
                    _ => 0.0,
                } * seg.speed_mult() * speed_scale;
                let radius = match kind {
                    ProjectileKind::Orb => 15.0 * d_scale,
                    ProjectileKind::RuneTrap => 11.0 * (1.0 + 0.10 * (d_tier - 1) as f32),
                    ProjectileKind::Boomerang => 12.0 * (1.0 + 0.08 * (d_tier - 1) as f32),
                    ProjectileKind::Tether => 9.0,
                    _ => 8.0 * (1.0 + 0.08 * (d_tier - 1) as f32),
                } * seg.aoe_mult().sqrt();
                let life = match kind {
                    ProjectileKind::Orb => 3.5,
                    ProjectileKind::RuneTrap => 10.0,
                    ProjectileKind::Boomerang => 2.6 * if d_tier >= 2 { 1.22 } else { 1.0 },
                    ProjectileKind::Tether => 0.65 * if d_tier >= 2 { 1.25 } else { 1.0 },
                    _ => 2.2,
                } * seg.duration_mult();

                let proj_count = if kind == ProjectileKind::Tether { 1 } else { fan_count };
                let clamped_tx = tx.clamp(ox - 540.0, ox + 540.0).clamp(24.0, WORLD_W - 24.0);
                let clamped_ty = ty.clamp(oy - 540.0, oy + 540.0).clamp(24.0, WORLD_H - 24.0);
                let bounces = match seg.bounce_count {
                    0 => 0,
                    1 => 3,
                    2 => 5,
                    3 => 7,
                    _ => 9,
                };
                let pierces = match seg.pierce_count {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    _ => 4,
                } + if kind == ProjectileKind::Bolt && d_tier >= 3 { 1 } else { 0 };
                let base_mass = if seg.effects.contains(&Rune::Earth) { 3.0 } else { 1.0 }
                    * match seg.heavy_arc_tier {
                        0 => 1.0,
                        1 => 1.2,
                        2 => 1.5,
                        3 => 1.85,
                        _ => 2.2,
                    };

                for k in 0..proj_count {
                    if self.projectiles.len() >= 64 {
                        break;
                    }
                    let ang_off = if proj_count > 1 {
                        ((k as f32) - (proj_count as f32 - 1.0) * 0.5) * 0.14
                    } else {
                        0.0
                    };
                    let pdx = dx * ang_off.cos() - dy * ang_off.sin();
                    let pdy = dx * ang_off.sin() + dy * ang_off.cos();
                    self.projectiles.push(Projectile {
                        kind,
                        owner,
                        x: ox + pdx * 26.0,
                        y: oy + pdy * 26.0,
                        vx: pdx * base_speed,
                        vy: pdy * base_speed,
                        radius,
                        mass: base_mass,
                        life,
                        max_life: life,
                        pulse_timer: if kind == ProjectileKind::Boomerang {
                            if d_tier >= 2 { 0.28 } else { 0.18 }
                        } else {
                            0.35
                        },
                        orbit_angle: 0.0,
                        armed: kind != ProjectileKind::RuneTrap,
                        bounces_left: bounces,
                        pierce_left: pierces,
                        homing: seg.homing,
                        heavy_arc: seg.heavy_arc,
                        segment: seg.clone(),
                        tail_segments: tail.clone(),
                        color,
                        power_bonus: if kind == ProjectileKind::Tether { power_bonus } else { fan_power },
                        cast_seq: self.active_cast_seq,
                        target_x: clamped_tx,
                        target_y: clamped_ty,
                        phase_state: 0,
                        state_timer: if kind == ProjectileKind::Boomerang {
                            if d_tier >= 2 { 0.28 } else { 0.18 }
                        } else {
                            0.0
                        },
                        stuck_mage: None,
                        stuck_off_x: 0.0,
                        stuck_off_y: 0.0,
                        is_cluster_child: false,
                        boomerang_hit_mask: 0,
                        meteor_drop_y: 0.0,
                        stuck_chunk_idx: None,
                        portal_tp_cd: 0.0,
                        tier: seg_tier,
                        orbit_blocks_left: 0,
                        trap_second_pulse: kind == ProjectileKind::RuneTrap && d_tier >= 4,
                        sticky_pulsed: false,
                        passed_solid_wall: false,
                        portal_split_done: false,
                    });
                }
            }
            Rune::Meteor => {
                let count: usize = match d_tier {
                    1 => if seg.split_count > 0 { 5 } else if seg.amplify_count > 0 || seg.aoe_count > 0 { 3 } else { 2 },
                    2 => if seg.split_count > 0 { 4 } else { 2 },
                    3 => if seg.split_count > 0 { 5 } else { 3 },
                    _ => if seg.split_count > 0 { 6 } else { 4 },
                };
                let m_pwr = if seg.split_count > 0 { power_bonus * 0.52 } else { power_bonus * 0.72 };
                let speed = 540.0 * seg.speed_mult() * if seg.phase { 0.78 } else { 1.0 };
                let base_x = tx.clamp(40.0, WORLD_W - 40.0);
                for k in 0..count {
                    if self.projectiles.len() >= 64 {
                        break;
                    }
                    let is_finale = d_tier >= 4 && k + 1 == count;
                    let spread_f = (k as f32) - (count as f32 - 1.0) * 0.5;
                    let mx = (base_x + spread_f * 38.0).clamp(24.0, WORLD_W - 24.0);
                    let my = 20.0 + (k as f32) * 18.0;
                    self.projectiles.push(Projectile {
                        kind: ProjectileKind::Meteor,
                        owner,
                        x: mx,
                        y: my,
                        vx: 0.0,
                        vy: speed,
                        radius: 13.0 * seg.aoe_mult().sqrt() * if is_finale { 1.38 } else if d_tier >= 3 { 1.15 } else { 1.0 },
                        mass: if is_finale { 4.2 } else { 2.5 },
                        life: 3.2 * seg.duration_mult(),
                        max_life: 3.2 * seg.duration_mult(),
                        pulse_timer: 0.35,
                        orbit_angle: 0.0,
                        armed: true,
                        bounces_left: seg.bounce_count * 2,
                        pierce_left: seg.pierce_count * 2,
                        homing: seg.homing,
                        heavy_arc: true,
                        segment: seg.clone(),
                        tail_segments: if k == 0 { tail.clone() } else { Vec::new() },
                        color,
                        power_bonus: m_pwr * if is_finale { 1.35 } else { 1.0 },
                        cast_seq: self.active_cast_seq,
                        target_x: mx,
                        target_y: ty,
                        phase_state: 0,
                        state_timer: 0.0,
                        stuck_mage: None,
                        stuck_off_x: 0.0,
                        stuck_off_y: 0.0,
                        is_cluster_child: false,
                        boomerang_hit_mask: 0,
                        meteor_drop_y: (ty - 220.0).clamp(96.0, 260.0),
                        stuck_chunk_idx: None,
                        portal_tp_cd: 0.0,
                        tier: seg_tier,
                        orbit_blocks_left: 0,
                        trap_second_pulse: false,
                        sticky_pulsed: false,
                        passed_solid_wall: false,
                        portal_split_done: false,
                    });
                }
            }
            Rune::Nova => {
                let max_r = ((190.0 + (seg.aoe_count as f32).min(2.0) * 80.0) * d_scale).min(360.0);
                let nova_seg = seg.clone();
                let nova_tail = tail.clone();
                self.nova_waves.push(NovaWave {
                    owner,
                    x: ox,
                    y: oy,
                    cur_r: 30.0,
                    max_r,
                    life: 0.24,
                    max_life: 0.24,
                    hit_mask: 0,
                    chunk_hit_done: false,
                    segment: seg,
                    tail_segments: tail,
                    color,
                    power_bonus: fan_power * if d_tier >= 2 { 1.15 } else { 1.0 },
                    cast_seq: self.active_cast_seq,
                    tier: seg_tier,
                    is_secondary: false,
                });
                if d_tier >= 4 {
                    // T4 Double Super-Nova: secondary imploding ring 0.20s later
                    let mut sec_seg = nova_seg;
                    sec_seg.delivery = Some(Rune::SelfCast);
                    sec_seg.delivery_tier = 1;
                    self.delayed.push(DelayedSegment {
                        owner,
                        x: ox,
                        y: oy,
                        dir_x: dx,
                        dir_y: dy,
                        delay: 0.20,
                        repeats_left: 1,
                        repeat_interval: 0.0,
                        segment: sec_seg,
                        tail_segments: nova_tail,
                        cast_seq: self.active_cast_seq,
                        attached_mage: None,
                        attached_chunk_idx: None,
                        off_x: 0.0,
                        off_y: 0.0,
                        tier: 4,
                        pull_done: false,
                        power_bonus: fan_power * 0.70,
                    });
                }
            }
            Rune::Obelisk => {
                let max_y = (self.terrain.playable_max_y() - 28.0).max(80.0);
                let (px, py) = self.find_safe_blink_pos(ox, oy, tx, ty.min(max_y));
                let team = self.mages.get(owner).map(|m| m.team).unwrap_or(0);
                self.obelisks.retain(|o| o.owner != owner);
                let mut ob_seg = seg.clone();
                ob_seg.delivery = Some(Rune::Bolt);
                ob_seg.astral_echo = false;
                ob_seg.astral_echo_tier = 0;
                let (ob_hp, ob_shots) = match d_tier {
                    1 => (65.0, 5),
                    2 => (95.0, 6),
                    3 => (125.0, 7),
                    _ => (155.0, 8),
                };
                let life = (6.0 + 0.7 * (d_tier - 1) as f32) * seg.duration_mult().min(1.5);
                self.obelisks.push(ObeliskEntity {
                    owner,
                    team,
                    x: px,
                    y: py,
                    radius: 18.0 * (1.0 + 0.08 * (d_tier - 1) as f32),
                    hp: ob_hp,
                    max_hp: ob_hp,
                    life,
                    max_life: life,
                    fire_timer: 0.22,
                    shots_left: ob_shots,
                    segment: ob_seg,
                    tail_segments: tail,
                    color,
                    cast_seq: self.active_cast_seq,
                    tier: d_tier,
                });
                if d_tier >= 3 {
                    // T3+: light shield-flash on spawn
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.shield_hp = m.statuses.shield_hp.max(25.0);
                        m.statuses.shield_timer = m.statuses.shield_timer.max(1.2);
                    }
                    self.fields.spawn_burst(px, py, 10, ParticleKind::Spark, 150.0);
                }
                if let Some(m) = self.mages.get_mut(owner) {
                    m.statuses.obelisk_cd = m.statuses.obelisk_cd.max(8.0);
                }
                self.push_popup(px, py - 34.0, if d_tier >= 4 { "CITADEL OBELISK!" } else { "OBELISK!" }, [0.48, 0.86, 1.0], 1.12);
            }
            Rune::Prism => {
                let (px, py) = self.find_safe_blink_pos(ox, oy, tx, ty);
                let mut owned = self.prisms.iter().filter(|p| p.owner == owner).count();
                while owned >= 2 {
                    if let Some(pos) = self.prisms.iter().position(|p| p.owner == owner) {
                        self.prisms.swap_remove(pos);
                        owned -= 1;
                    } else {
                        break;
                    }
                }
                let life = 8.0 * seg.duration_mult() * if d_tier >= 4 { 1.40 } else if d_tier >= 2 { 1.15 } else { 1.0 };
                let p_hp = 45.0 * crate::runes::resonance_scale_mult(d_tier);
                self.prisms.push(PrismNode {
                    owner,
                    x: px,
                    y: py,
                    hp: p_hp,
                    max_hp: p_hp,
                    life,
                    max_life: life,
                    refract_cd: 0.0,
                    tier: d_tier,
                });
                let hit_def = self.apply_segment_effects(owner, &seg, px, py, dx, dy, None, fan_power * 0.65);
                self.dispatch_tail_triggers_full(owner, &tail, px, py, dx, dy, false, hit_def, None, fan_power);
            }
            Rune::Orbit => {
                let base_cnt: usize = match d_tier {
                    1 => 2,
                    2 => 2,
                    3 => 3,
                    _ => 4,
                };
                let count = base_cnt + if seg.split_count > 0 { 2 } else { 0 };
                let life = 4.8 * seg.duration_mult() * if d_tier >= 2 { 1.12 } else { 1.0 };
                for k in 0..count {
                    if self.projectiles.len() >= 64 {
                        break;
                    }
                    let ang = (k as f32) * std::f32::consts::TAU / (count as f32);
                    self.projectiles.push(Projectile {
                        kind: ProjectileKind::Orbit,
                        owner,
                        x: ox + ang.cos() * 72.0,
                        y: oy + ang.sin() * 72.0,
                        vx: 0.0,
                        vy: 0.0,
                        radius: 10.0 * (1.0 + 0.12 * (d_tier - 1) as f32),
                        mass: 1.5,
                        life,
                        max_life: life,
                        pulse_timer: 0.4,
                        orbit_angle: ang,
                        armed: true,
                        bounces_left: 0,
                        pierce_left: 0,
                        homing: false,
                        heavy_arc: false,
                        segment: seg.clone(),
                        tail_segments: tail.clone(),
                        color,
                        power_bonus: fan_power,
                        cast_seq: self.active_cast_seq,
                        target_x: tx,
                        target_y: ty,
                        phase_state: 0,
                        state_timer: 0.0,
                        stuck_mage: None,
                        stuck_off_x: 0.0,
                        stuck_off_y: 0.0,
                        is_cluster_child: false,
                        boomerang_hit_mask: 0,
                        meteor_drop_y: 0.0,
                        stuck_chunk_idx: None,
                        portal_tp_cd: 0.0,
                        tier: seg_tier,
                        orbit_blocks_left: if d_tier >= 4 { 1 } else { 0 },
                        trap_second_pulse: false,
                        sticky_pulsed: false,
                        passed_solid_wall: false,
                        portal_split_done: false,
                    });
                }
            }
            Rune::Zone => {
                let is_leyline = seg.effects.contains(&Rune::ManaFont);
                let is_barrier = seg.effects.contains(&Rune::Shield);
                let barrier_stack = (seg.tier_of_effect(Rune::Shield) as usize).clamp(1, 4);
                let barrier_sm = crate::runes::stack_power_mult(barrier_stack);
                let zone_dur_bonus = match d_tier {
                    1 => 1.0,
                    2 => 1.20,
                    3 => 1.32,
                    _ => 1.45,
                };
                let life = if is_leyline {
                    (5.5 * (1.0 + 0.30 * seg.duration_count as f32) * zone_dur_bonus).min(10.0)
                } else if is_barrier {
                    (3.8 * seg.duration_mult().min(1.35) * (1.0 + 0.12 * (barrier_stack - 1) as f32)).min(5.2)
                } else {
                    3.5 * seg.duration_mult() * zone_dur_bonus
                };
                let radius = if is_leyline {
                    90.0 * seg.aoe_mult() * d_scale
                } else {
                    72.0 * seg.aoe_mult() * d_scale
                };
                let barrier_hp = if is_barrier {
                    110.0 * barrier_sm * seg.power_mult()
                } else {
                    0.0
                };
                let z_color = if is_barrier {
                    [0.35, 0.88, 1.0]
                } else if is_leyline {
                    [0.45, 0.92, 1.0]
                } else {
                    color
                };
                let zx = tx.clamp(40.0, WORLD_W - 40.0);
                let zy = ty.clamp(40.0, WORLD_H - 40.0);
                self.zones.push(SpellZone {
                    owner,
                    x: zx,
                    y: zy,
                    radius,
                    life,
                    max_life: life,
                    tick_timer: 0.05,
                    segment: seg.clone(),
                    tail_segments: tail,
                    color: z_color,
                    cast_seq: self.active_cast_seq,
                    is_leyline,
                    is_barrier,
                    barrier_hp,
                    barrier_max_hp: barrier_hp,
                    tier: seg_tier,
                    dispel_resist: d_tier >= 3,
                });
                if d_tier >= 4 && !is_barrier && !is_leyline {
                    // T4 Fortress Zone: double activation pulse on cast
                    self.apply_segment_effects(owner, &seg, zx, zy, dx, dy, None, fan_power * 0.55);
                }
                if is_barrier {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.shield_cd = m.statuses.shield_cd.max(2.5 + 0.4 * (barrier_stack - 1) as f32);
                    }
                    self.push_popup(zx, zy - 44.0, "BARRIER DOME!", [0.42, 0.90, 1.0], 1.12);
                } else {
                    if seg.effects.contains(&Rune::Stasis) {
                        let st_t = seg.tier_of_effect(Rune::Stasis).max(1);
                        let s_life = 3.0 * seg.duration_mult() * (1.0 + 0.12 * (st_t - 1) as f32);
                        self.stasis_fields.push(StasisField {
                            owner,
                            x: zx,
                            y: zy,
                            radius: 120.0 * seg.aoe_mult() * crate::runes::resonance_scale_mult(st_t),
                            life: s_life,
                            max_life: s_life,
                            tier: st_t,
                        });
                    }
                    if seg.effects.contains(&Rune::Levitator) {
                        let lv_t = seg.tier_of_effect(Rune::Levitator).max(1);
                        let l_life = 2.6 * seg.duration_mult();
                        self.levitators.push(LevitatorZone {
                            owner,
                            x: zx,
                            y: zy,
                            radius: 170.0 * seg.aoe_mult() * crate::runes::resonance_scale_mult(lv_t),
                            life: l_life,
                            max_life: l_life,
                            tier: lv_t,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn raycast_beam_terrain(
        &self,
        x0: f32,
        y0: f32,
        dx: f32,
        dy: f32,
        max_len: f32,
        phase: bool,
    ) -> (f32, f32) {
        let step_sz = 6.0_f32;
        let steps = (max_len / step_sz).max(1.0) as usize;
        let mut ex = x0 + dx * max_len;
        let mut ey = y0 + dy * max_len;
        for s in 1..=steps {
            let px = x0 + dx * (s as f32 * step_sz);
            let py = y0 + dy * (s as f32 * step_sz);
            if px < 0.0 || px >= WORLD_W || py < 0.0 || py >= WORLD_H {
                ex = px.clamp(0.0, WORLD_W - 1.0);
                ey = py.clamp(0.0, WORLD_H - 1.0);
                break;
            }
            if !phase && self.terrain.is_solid_world(px, py) {
                ex = px;
                ey = py;
                break;
            }
        }
        (ex, ey)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_active_beam(
        &self,
        owner: usize,
        seg: &SpellSegment,
        tail: &[SpellSegment],
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        power_bonus: f32,
        color: [f32; 3],
        reflects_left: u8,
        telegraph_time: f32,
    ) -> ActiveBeam {
        let d_len = (dx * dx + dy * dy).sqrt().max(1e-4);
        let ndx = dx / d_len;
        let ndy = dy / d_len;
        let x0 = ox + ndx * 18.0;
        let y0 = oy + ndy * 18.0;
        let (x1, y1) = self.raycast_beam_terrain(x0, y0, ndx, ndy, 860.0, seg.phase);
        ActiveBeam {
            owner,
            x0,
            y0,
            dx: ndx,
            dy: ndy,
            x1,
            y1,
            telegraph_left: telegraph_time,
            active_left: BEAM_ACTIVE_TIME,
            power_bonus,
            base_power: segment_beam_power(seg, power_bonus),
            color,
            segment: seg.clone(),
            tail_segments: tail.to_vec(),
            cast_seq: self.active_cast_seq,
            reflects_left,
            hit_mages_mask: 0,
            hit_world_done: false,
            clashed: false,
            annihilated: false,
            clash_x: x1,
            clash_y: y1,
            tier: seg.max_tier(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_active_beam(
        &mut self,
        owner: usize,
        seg: &SpellSegment,
        tail: &[SpellSegment],
        ox: f32,
        oy: f32,
        dx: f32,
        dy: f32,
        power_bonus: f32,
        color: [f32; 3],
        reflects_left: u8,
        telegraph_time: f32,
    ) {
        let beam = self.make_active_beam(
            owner,
            seg,
            tail,
            ox,
            oy,
            dx,
            dy,
            power_bonus,
            color,
            reflects_left,
            telegraph_time,
        );
        self.active_beams.push(beam);
    }

    /// Steps all ActiveBeams: 0.12s telegraph aiming phase -> 0.22s active firing phase,
    /// physical Beam Clash (mutual annihilation <=20% diff + payload detonation, or overpower
    /// with residual `(p_strong - p_weak) * 0.65`), and max-1-hit-per-mage enforcement.
    /// Zero-alloc fast path when `self.active_beams` is empty.
    fn step_active_beams(&mut self) {
        if self.active_beams.is_empty() {
            return;
        }

        // Phase A: Advance telegraph & active timers, update geometry against terrain
        let n = self.active_beams.len();
        for i in 0..n {
            if self.active_beams[i].telegraph_left > 0.005 {
                self.active_beams[i].telegraph_left =
                    (self.active_beams[i].telegraph_left - FIXED_DT).max(0.0);
                let owner = self.active_beams[i].owner;
                let (dx, dy, phase) = (
                    self.active_beams[i].dx,
                    self.active_beams[i].dy,
                    self.active_beams[i].segment.phase,
                );
                if let Some(m) = self.mages.get(owner) {
                    if m.alive {
                        let x0 = m.x + dx * 18.0;
                        let y0 = m.y + dy * 18.0;
                        let (x1, y1) = self.raycast_beam_terrain(x0, y0, dx, dy, 860.0, phase);
                        self.active_beams[i].x0 = x0;
                        self.active_beams[i].y0 = y0;
                        self.active_beams[i].x1 = x1;
                        self.active_beams[i].y1 = y1;
                    } else {
                        self.active_beams[i].active_left = 0.0;
                        continue;
                    }
                } else {
                    self.active_beams[i].active_left = 0.0;
                    continue;
                }
                if self.active_beams[i].telegraph_left > 0.005 {
                    continue;
                }
            }

            if self.active_beams[i].active_left <= 0.0 {
                continue;
            }
            self.active_beams[i].active_left -= FIXED_DT;

            if self.active_beams[i].annihilated {
                let (cx, cy) = (self.active_beams[i].clash_x, self.active_beams[i].clash_y);
                self.active_beams[i].x1 = cx;
                self.active_beams[i].y1 = cy;
            } else {
                let (x0, y0, dx, dy, phase) = (
                    self.active_beams[i].x0,
                    self.active_beams[i].y0,
                    self.active_beams[i].dx,
                    self.active_beams[i].dy,
                    self.active_beams[i].segment.phase,
                );
                let (mut x1, mut y1) = self.raycast_beam_terrain(x0, y0, dx, dy, 860.0, phase);
                let owner_b = self.active_beams[i].owner;
                let (nf_tier, nf_clip) = self.check_beam_vs_null_fields(owner_b, x0, y0, x1, y1);
                if let Some((cx, cy)) = nf_clip {
                    x1 = cx;
                    y1 = cy;
                    self.active_beams[i].annihilated = true;
                    self.active_beams[i].clash_x = cx;
                    self.active_beams[i].clash_y = cy;
                } else if nf_tier >= 1 {
                    self.active_beams[i].base_power = self.active_beams[i].base_power.min(0.65);
                }
                self.active_beams[i].x1 = x1;
                self.active_beams[i].y1 = y1;
            }
        }

        // Phase B: Physical Beam Clash between active enemy beams BEFORE target damage!
        let mut clash_payloads: Vec<(usize, SpellSegment, f32, f32, f32, f32, f32)> = Vec::new();
        let n_b = self.active_beams.len();
        for i in 0..n_b {
            if i >= self.active_beams.len() {
                break;
            }
            if self.active_beams[i].is_telegraph()
                || self.active_beams[i].active_left <= 0.0
                || self.active_beams[i].clashed
            {
                continue;
            }
            for j in (i + 1)..n_b {
                if j >= self.active_beams.len() || i >= self.active_beams.len() {
                    break;
                }
                if self.active_beams[j].is_telegraph()
                    || self.active_beams[j].active_left <= 0.0
                    || self.active_beams[j].clashed
                    || self.active_beams[i].clashed
                {
                    continue;
                }
                let o1 = self.active_beams[i].owner;
                let o2 = self.active_beams[j].owner;
                if o1 == o2 {
                    continue;
                }
                if self.mode.is_team_mode() {
                    let t1 = self.mages.get(o1).map(|m| m.team).unwrap_or(0);
                    let t2 = self.mages.get(o2).map(|m| m.team).unwrap_or(1);
                    if t1 == t2 {
                        continue;
                    }
                }
                let (ax0, ay0, ax1, ay1) = (
                    self.active_beams[i].x0,
                    self.active_beams[i].y0,
                    self.active_beams[i].x1,
                    self.active_beams[i].y1,
                );
                let (bx0, by0, bx1, by1) = (
                    self.active_beams[j].x0,
                    self.active_beams[j].y0,
                    self.active_beams[j].x1,
                    self.active_beams[j].y1,
                );
                if let Some((cx, cy)) =
                    beam_segment_clash_point(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1)
                {
                    let p1 = self.active_beams[i].base_power;
                    let p2 = self.active_beams[j].base_power;
                    let p_max = p1.max(p2).max(1e-4);

                    if (p1 - p2).abs() <= p_max * 0.20 {
                        // Mutual annihilation: both beams cut off at (cx, cy), no hits behind!
                        for &idx in &[i, j] {
                            if let Some(b) = self.active_beams.get_mut(idx) {
                                b.clashed = true;
                                b.annihilated = true;
                                b.clash_x = cx;
                                b.clash_y = cy;
                                b.x1 = cx;
                                b.y1 = cy;
                                b.hit_world_done = true;
                            }
                        }
                        clash_payloads.push((
                            o1,
                            self.active_beams[i].segment.clone(),
                            cx,
                            cy,
                            self.active_beams[i].dx,
                            self.active_beams[i].dy,
                            self.active_beams[i].power_bonus * 0.50,
                        ));
                        clash_payloads.push((
                            o2,
                            self.active_beams[j].segment.clone(),
                            cx,
                            cy,
                            self.active_beams[j].dx,
                            self.active_beams[j].dy,
                            self.active_beams[j].power_bonus * 0.50,
                        ));
                    } else {
                        // Overpower: weaker beam stops at (cx, cy); stronger passes with (p_strong - p_weak) * 0.65
                        let (strong_idx, weak_idx, p_strong, p_weak) = if p1 > p2 {
                            (i, j, p1, p2)
                        } else {
                            (j, i, p2, p1)
                        };
                        self.active_beams[weak_idx].clashed = true;
                        self.active_beams[weak_idx].annihilated = true;
                        self.active_beams[weak_idx].clash_x = cx;
                        self.active_beams[weak_idx].clash_y = cy;
                        self.active_beams[weak_idx].x1 = cx;
                        self.active_beams[weak_idx].y1 = cy;
                        self.active_beams[weak_idx].hit_world_done = true;

                        let residual = ((p_strong - p_weak) * 0.65).max(1.0);
                        let ratio = (residual / p_strong.max(1e-4)).clamp(0.05, 0.65);
                        self.active_beams[strong_idx].clashed = true;
                        self.active_beams[strong_idx].power_bonus *= ratio;
                        self.active_beams[strong_idx].base_power = residual;

                        clash_payloads.push((
                            self.active_beams[weak_idx].owner,
                            self.active_beams[weak_idx].segment.clone(),
                            cx,
                            cy,
                            self.active_beams[weak_idx].dx,
                            self.active_beams[weak_idx].dy,
                            self.active_beams[weak_idx].power_bonus * 0.45,
                        ));
                    }

                    // Shockwave + sparks + GUI flash/popup
                    self.fields.add_wind_impulse(cx, cy, 140.0, 0.0, 0.0, 260.0);
                    for k in 0..12 {
                        let a = (k as f32) * std::f32::consts::TAU / 12.0;
                        self.fields.spawn_particle(
                            cx,
                            cy,
                            a.cos() * 290.0,
                            a.sin() * 290.0,
                            0.45,
                            ParticleKind::Spark,
                            -1,
                        );
                    }
                    self.beam_clashes += 1;
                    if self.record_visual_events {
                        self.clash_flashes.push(ClashFlash {
                            x: cx,
                            y: cy,
                            radius: 52.0,
                            color: [1.0, 0.96, 0.72],
                            life: 0.38,
                        });
                        self.push_event("BEAM CLASH!".to_string(), [1.0, 0.92, 0.45]);
                        self.push_popup(cx, cy - 26.0, "BEAM CLASH!", [1.0, 0.94, 0.42], 1.45);
                        self.add_shake(12.0);
                    }
                }
            }
        }
        for (owner, seg, cx, cy, dx, dy, pb) in clash_payloads {
            let _ = self.apply_segment_effects(owner, &seg, cx, cy, dx, dy, None, pb);
        }

        // Phase C: Resolve active beam interactions (targets hit at most once per cast)
        let mut spawned_children: Vec<ActiveBeam> = Vec::new();
        let n_c = self.active_beams.len();
        for i in 0..n_c {
            if i >= self.active_beams.len() {
                break;
            }
            if self.active_beams[i].is_telegraph()
                || self.active_beams[i].active_left <= 0.0
                || self.active_beams[i].annihilated
            {
                continue;
            }
            let owner = self.active_beams[i].owner;
            let x0 = self.active_beams[i].x0;
            let y0 = self.active_beams[i].y0;
            let dx = self.active_beams[i].dx;
            let dy = self.active_beams[i].dy;
            let mut ex = self.active_beams[i].x1;
            let mut ey = self.active_beams[i].y1;
            let power_bonus = self.active_beams[i].power_bonus;
            let color = self.active_beams[i].color;
            let reflects_left = self.active_beams[i].reflects_left;
            let hit_world_done = self.active_beams[i].hit_world_done;
            let pierce = self.active_beams[i].segment.pierce_count > 0;
            let sticky = self.active_beams[i].segment.sticky;
            let seg_len = ((ex - x0).powi(2) + (ey - y0).powi(2)).sqrt();
            let step_sz = 6.0_f32;
            let steps = (seg_len / step_sz).max(1.0) as usize;

            let has_barriers = self
                .zones
                .iter()
                .any(|z| z.is_barrier && z.barrier_hp > 0.0 && z.owner != owner);
            let has_prisms = !self.prisms.is_empty();
            let has_decoys = !self.decoys.is_empty();
            let has_portals = !self.portals.is_empty();
            let has_golems = !self.golems.is_empty();
            let has_obelisks = !self.obelisks.is_empty();

            let mut hit_mages_this_tick: Vec<(usize, f32, f32)> = Vec::new();
            let mut reflected_by: Option<usize> = None;
            let mut hit_barrier_idx: Option<usize> = None;
            let mut hit_prism_idx: Option<usize> = None;
            let mut hit_decoy_idx: Option<usize> = None;
            let mut hit_crystal = false;
            let mut hit_golem_idx: Option<usize> = None;
            let mut hit_obelisk_idx: Option<usize> = None;
            let mut devoured_by: Option<usize> = None;
            let mut hit_portal_exit: Option<(f32, f32)> = None;
            let mut stopped = false;

            for s in 1..=steps {
                let dist = (s as f32 * step_sz).min(seg_len);
                let px = x0 + dx * dist;
                let py = y0 + dy * dist;

                if has_prisms && reflects_left > 0 && !hit_world_done {
                    for (pri, pr) in self.prisms.iter().enumerate() {
                        if pr.refract_cd > 0.0 {
                            continue;
                        }
                        if (px - pr.x).powi(2) + (py - pr.y).powi(2) <= 22.0 * 22.0 {
                            ex = pr.x;
                            ey = pr.y;
                            hit_prism_idx = Some(pri);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                if has_barriers {
                    for (zi, z) in self.zones.iter().enumerate() {
                        if !z.is_barrier || z.barrier_hp <= 0.0 || z.owner == owner {
                            continue;
                        }
                        if (px - z.x).powi(2) + (py - z.y).powi(2) <= z.radius * z.radius {
                            ex = px;
                            ey = py;
                            hit_barrier_idx = Some(zi);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                if has_decoys {
                    for (di, dc) in self.decoys.iter().enumerate() {
                        if dc.owner == owner || dc.hp <= 0.0 {
                            continue;
                        }
                        if (dc.x - px).powi(2) + (dc.y - py).powi(2) <= (MAGE_RADIUS + 8.0).powi(2) {
                            ex = px;
                            ey = py;
                            hit_decoy_idx = Some(di);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                if has_portals && reflects_left > 0 && !hit_world_done {
                    for pp in &self.portals {
                        let da2 = (px - pp.ax).powi(2) + (py - pp.ay).powi(2);
                        let db2 = (px - pp.bx).powi(2) + (py - pp.by).powi(2);
                        let pr2 = pp.radius * pp.radius;
                        if da2 <= pr2 {
                            ex = pp.ax;
                            ey = pp.ay;
                            hit_portal_exit = Some((
                                pp.bx + dx * (pp.radius + 10.0),
                                pp.by + dy * (pp.radius + 10.0),
                            ));
                            stopped = true;
                            break;
                        } else if db2 <= pr2 {
                            ex = pp.bx;
                            ey = pp.by;
                            hit_portal_exit = Some((
                                pp.ax + dx * (pp.radius + 10.0),
                                pp.ay + dy * (pp.radius + 10.0),
                            ));
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                if has_golems {
                    for (gi, g) in self.golems.iter().enumerate() {
                        if g.owner == owner || g.hp <= 0.0 {
                            continue;
                        }
                        if (g.x - px).powi(2) + (g.y - py).powi(2) <= (g.radius + 6.0).powi(2) {
                            ex = px;
                            ey = py;
                            hit_golem_idx = Some(gi);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                if has_obelisks {
                    for (oi, ob) in self.obelisks.iter().enumerate() {
                        if ob.owner == owner || ob.hp <= 0.0 {
                            continue;
                        }
                        if (ob.x - px).powi(2) + (ob.y - py).powi(2) <= (ob.radius + 6.0).powi(2) {
                            ex = px;
                            ey = py;
                            hit_obelisk_idx = Some(oi);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }
                for m in &self.mages {
                    if !m.alive || m.id == owner || m.statuses.spirit_walk_timer > 0.0 {
                        continue;
                    }
                    let d2 = (m.x - px).powi(2) + (m.y - py).powi(2);
                    if m.statuses.devour_timer > 0.0 && d2 <= 68.0 * 68.0 {
                        let fx = px - m.x;
                        let fy = py - m.y;
                        let fd = (fx * fx + fy * fy).sqrt().max(1e-4);
                        let ax = m.aim_angle.cos();
                        let ay = m.aim_angle.sin();
                        if (fx / fd) * ax + (fy / fd) * ay >= 0.5736 {
                            ex = px;
                            ey = py;
                            devoured_by = Some(m.id);
                            stopped = true;
                            break;
                        }
                    }
                    if d2 <= (MAGE_RADIUS + 8.0).powi(2) {
                        if m.statuses.reflect_timer > 0.0 {
                            ex = px;
                            ey = py;
                            reflected_by = Some(m.id);
                            stopped = true;
                            break;
                        }
                        let bit = 1u8 << (m.id.min(7));
                        if (self.active_beams[i].hit_mages_mask & bit) == 0
                            && !hit_mages_this_tick.iter().any(|(id, _, _)| *id == m.id)
                        {
                            hit_mages_this_tick.push((m.id, px, py));
                        }
                        if !pierce {
                            ex = px;
                            ey = py;
                            stopped = true;
                            break;
                        }
                    }
                }
                if stopped {
                    break;
                }
                if let Some(ref cr) = self.arcane_crystal {
                    if cr.active {
                        if (cr.x - px).powi(2) + (cr.y - py).powi(2) <= (cr.radius + 10.0).powi(2) {
                            ex = px;
                            ey = py;
                            hit_crystal = true;
                            break;
                        }
                    }
                }
            }

            self.active_beams[i].x1 = ex;
            self.active_beams[i].y1 = ey;

            let my_power = self.active_beams[i].segment.power_mult() * power_bonus;

            // Beam vs enemy Projectile mid-air clash along (x0, y0) -> (ex, ey)
            let mut beam_proj_remove: Vec<usize> = Vec::new();
            for (pi, p) in self.projectiles.iter_mut().enumerate() {
                if p.owner == owner {
                    continue;
                }
                let abx = ex - x0;
                let aby = ey - y0;
                let ab2 = (abx * abx + aby * aby).max(1.0);
                let t = (((p.x - x0) * abx + (p.y - y0) * aby) / ab2).clamp(0.0, 1.0);
                let cx = x0 + abx * t;
                let cy = y0 + aby * t;
                let d2 = (p.x - cx).powi(2) + (p.y - cy).powi(2);
                if d2 <= (p.radius + 20.0).powi(2) {
                    let pe = p.segment.effects.first().copied().unwrap_or(Rune::Fire);
                    if pe == Rune::Water {
                        beam_proj_remove.push(pi);
                        for k in 0..10 {
                            let a = (k as f32) * std::f32::consts::TAU / 10.0;
                            self.fields.spawn_particle(
                                cx,
                                cy,
                                a.cos() * 120.0,
                                a.sin() * 120.0 - 70.0,
                                2.0,
                                ParticleKind::Steam,
                                -1,
                            );
                        }
                        self.spell_clashes += 1;
                    } else if matches!(pe, Rune::Fire | Rune::Acid) {
                        beam_proj_remove.push(pi);
                        if self.record_visual_events {
                            self.clash_flashes.push(ClashFlash {
                                x: cx,
                                y: cy,
                                radius: 34.0,
                                color: p.color,
                                life: 0.25,
                            });
                        }
                        self.spell_clashes += 1;
                    } else {
                        p.vx += dx * 280.0;
                        p.vy += dy * 280.0 - 90.0;
                        self.spell_clashes += 1;
                    }
                }
            }
            for pi in beam_proj_remove.into_iter().rev() {
                if pi < self.projectiles.len() {
                    self.projectiles.swap_remove(pi);
                }
            }

            if let Some(did) = devoured_by {
                if !hit_world_done {
                    let abs_dmg = (22.0 * my_power).clamp(8.0, 45.0);
                    if let Some(m) = self.mages.get_mut(did) {
                        let mp_add = (abs_dmg * 0.8)
                            .min((50.0 - m.statuses.devour_mana_gained).max(0.0));
                        m.statuses.devour_mana_gained += mp_add;
                        m.mana = (m.mana + mp_add).min(m.max_mana());
                        let hp_add = (abs_dmg * 0.5)
                            .min((35.0 - m.statuses.devour_hp_gained).max(0.0));
                        m.statuses.devour_hp_gained += hp_add;
                        m.statuses.devour_stored_dmg += abs_dmg;
                        if hp_add > 0.0 {
                            let _ = self.apply_heal(did, hp_add);
                        }
                    }
                    self.active_beams[i].annihilated = true;
                    self.active_beams[i].clash_x = ex;
                    self.active_beams[i].clash_y = ey;
                    self.active_beams[i].hit_world_done = true;
                }
                continue;
            }

            if let Some((px_out, py_out)) = hit_portal_exit {
                let seg = self.active_beams[i].segment.clone();
                let tail = self.active_beams[i].tail_segments.clone();
                self.active_beams[i].hit_world_done = true;
                spawned_children.push(self.make_active_beam(
                    owner,
                    &seg,
                    &tail,
                    px_out,
                    py_out,
                    dx,
                    dy,
                    power_bonus,
                    color,
                    reflects_left - 1,
                    0.0,
                ));
                continue;
            }

            if let Some(pri) = hit_prism_idx {
                let (pr_x, pr_y, pr_tier, damaged) = if let Some(pr) = self.prisms.get_mut(pri) {
                    pr.refract_cd = 0.14;
                    let enemy_beam = pr.owner != owner;
                    if enemy_beam {
                        pr.hp -= (18.0 * my_power).clamp(8.0, 30.0);
                    }
                    (pr.x, pr.y, pr.tier.max(1), pr.hp <= 0.0)
                } else {
                    (ex, ey, 1, false)
                };
                if damaged && pri < self.prisms.len() {
                    self.prisms.swap_remove(pri);
                }
                for k in 0..8 {
                    let a = (k as f32) * std::f32::consts::TAU / 8.0;
                    self.fields.spawn_particle(
                        pr_x,
                        pr_y,
                        a.cos() * 140.0,
                        a.sin() * 140.0,
                        0.42,
                        ParticleKind::Spark,
                        owner as i8,
                    );
                }
                self.active_beams[i].hit_world_done = true;
                if reflects_left > 0 {
                    let owner_team = self.mages.get(owner).map(|m| m.team).unwrap_or(0);
                    let mut best_dir = (dx, -dy);
                    let mut best_d2 = 1200.0 * 1200.0;
                    for m in &self.mages {
                        if !m.alive
                            || m.id == owner
                            || (self.mode.is_team_mode()
                                && m.team == owner_team)
                        {
                            continue;
                        }
                        let tx = m.x - pr_x;
                        let ty = m.y - pr_y;
                        let d2 = tx * tx + ty * ty;
                        if d2 > 4.0 && d2 < best_d2 {
                            best_d2 = d2;
                            let d = d2.sqrt();
                            best_dir = (tx / d, ty / d);
                        }
                    }
                    let seg = self.active_beams[i].segment.clone();
                    let tail = self.active_beams[i].tail_segments.clone();
                    let ray_cnt: usize = match pr_tier { 1 => 3, 2 => 3, 3 => 4, _ => 5 };
                    let pr_pwr_mult = match pr_tier { 1 => 0.65, 2 => 0.78, 3 => 0.75, _ => 0.72 };
                    for ri in 0..ray_cnt {
                        let frac = if ray_cnt > 1 { (ri as f32) / ((ray_cnt - 1) as f32) * 2.0 - 1.0 } else { 0.0 };
                        let ang = (frac * 32.0_f32).to_radians();
                        let ca = ang.cos();
                        let sa = ang.sin();
                        let rx = best_dir.0 * ca - best_dir.1 * sa;
                        let ry = best_dir.0 * sa + best_dir.1 * ca;
                        spawned_children.push(self.make_active_beam(
                            owner,
                            &seg,
                            &tail,
                            pr_x + rx * 14.0,
                            pr_y + ry * 14.0,
                            rx,
                            ry,
                            power_bonus * pr_pwr_mult,
                            color,
                            reflects_left - 1,
                            0.0,
                        ));
                    }
                }
                continue;
            }

            if let Some(di) = hit_decoy_idx {
                self.shatter_decoy(di);
                self.active_beams[i].hit_world_done = true;
                continue;
            }

            if let Some(ref_id) = reflected_by {
                if !hit_world_done {
                    if let Some(m) = self.mages.get_mut(ref_id) {
                        m.reflects += 1;
                    }
                    if self.record_visual_events {
                        let rname = self
                            .mages
                            .get(ref_id)
                            .map(|m| m.name.clone())
                            .unwrap_or_else(|| format!("M{}", ref_id + 1));
                        self.push_event(format!("{rname} REFLECTED BEAM!"), [0.9, 0.96, 1.0]);
                    }
                    let seg = self.active_beams[i].segment.clone();
                    let tail = self.active_beams[i].tail_segments.clone();
                    self.active_beams[i].hit_world_done = true;
                    self.dispatch_tail_triggers_full(
                        owner, &tail, ex, ey, dx, dy, false, true, None, power_bonus,
                    );
                    if reflects_left > 0 {
                        spawned_children.push(self.make_active_beam(
                            ref_id,
                            &seg,
                            &[],
                            ex,
                            ey,
                            -dx,
                            -dy,
                            power_bonus * 1.1,
                            color,
                            reflects_left - 1,
                            0.0,
                        ));
                    }
                }
                continue;
            }

            if let Some(zi) = hit_barrier_idx {
                if !hit_world_done {
                    if let Some(z) = self.zones.get_mut(zi) {
                        let b_dmg = (26.0 * my_power * 0.85).clamp(14.0, 65.0);
                        z.barrier_hp = (z.barrier_hp - b_dmg).max(0.0);
                    }
                    if self.record_visual_events {
                        self.clash_flashes.push(ClashFlash {
                            x: ex,
                            y: ey,
                            radius: 30.0,
                            color: [0.42, 0.90, 1.0],
                            life: 0.22,
                        });
                    }
                    let tail = self.active_beams[i].tail_segments.clone();
                    self.active_beams[i].hit_world_done = true;
                    self.dispatch_tail_triggers_full(
                        owner, &tail, ex, ey, dx, dy, false, true, None, power_bonus,
                    );
                }
                continue;
            }

            if hit_crystal && !hit_world_done {
                self.damage_arcane_crystal(Some(owner), 24.0 * my_power);
                if let Some(b) = self.active_beams.get_mut(i) {
                    b.hit_world_done = true;
                }
            }
            if let Some(gi) = hit_golem_idx {
                if !hit_world_done {
                    if let Some(g) = self.golems.get_mut(gi) {
                        g.hp -= (24.0 * my_power).clamp(10.0, 55.0);
                    }
                    if let Some(b) = self.active_beams.get_mut(i) {
                        b.hit_world_done = true;
                    }
                }
            }
            if let Some(oi) = hit_obelisk_idx {
                if !hit_world_done {
                    if let Some(ob) = self.obelisks.get_mut(oi) {
                        ob.hp -= (24.0 * my_power).clamp(10.0, 55.0);
                    }
                    if let Some(b) = self.active_beams.get_mut(i) {
                        b.hit_world_done = true;
                    }
                }
            }

            // Apply damage to newly hit mages (strictly max 1 hit per mage per cast!)
            if !hit_mages_this_tick.is_empty() {
                let Some((seg, tail)) = self
                    .active_beams
                    .get(i)
                    .map(|b| (b.segment.clone(), b.tail_segments.clone()))
                else {
                    continue;
                };
                for (mid, hx, hy) in hit_mages_this_tick {
                    if let Some(b) = self.active_beams.get_mut(i) {
                        b.hit_mages_mask |= 1u8 << (mid.min(7));
                    }
                    let hit_def = self.apply_segment_effects(
                        owner,
                        &seg,
                        hx,
                        hy,
                        dx,
                        dy,
                        Some(mid),
                        power_bonus * 0.85,
                    );
                    let trigger_tail = if let Some(b) = self.active_beams.get_mut(i) {
                        if !b.hit_world_done {
                            b.hit_world_done = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if trigger_tail {
                        let sticky_m = if sticky { Some(mid) } else { None };
                        self.dispatch_tail_triggers_full(
                            owner, &tail, hx, hy, dx, dy, false, hit_def, sticky_m, power_bonus,
                        );
                    }
                }
            } else if self.active_beams.get(i).map(|b| !b.hit_world_done).unwrap_or(false) {
                // World/terrain endpoint detonation once when beam activates
                let (seg, tail) = {
                    let b = &mut self.active_beams[i];
                    b.hit_world_done = true;
                    (b.segment.clone(), b.tail_segments.clone())
                };
                let hit_def = self.apply_segment_effects(
                    owner,
                    &seg,
                    ex,
                    ey,
                    dx,
                    dy,
                    None,
                    power_bonus * 0.85,
                );
                self.dispatch_tail_triggers_full(
                    owner, &tail, ex, ey, dx, dy, false, hit_def, None, power_bonus,
                );
            }
        }

        if !spawned_children.is_empty() {
            self.active_beams.extend(spawned_children);
        }
        self.active_beams.retain(|b| b.active_left > 0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_tail_triggers(
        &mut self,
        owner: usize,
        tail: &[SpellSegment],
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        on_expire: bool,
        power_bonus: f32,
    ) {
        self.dispatch_tail_triggers_full(owner, tail, x, y, dx, dy, on_expire, false, None, power_bonus);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_tail_triggers_full(
        &mut self,
        owner: usize,
        tail: &[SpellSegment],
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        on_expire: bool,
        on_shield_break: bool,
        sticky_mage: Option<usize>,
        power_bonus: f32,
    ) {
        if tail.is_empty() {
            return;
        }
        let mut next = tail[0].clone();
        let rest = tail[1..].to_vec();
        let tr_tier = next.trigger_tier.clamp(1, crate::runes::MAX_RESONANCE_TIER);
        match next.trigger {
            Some(Rune::OnShieldBreak) if on_shield_break => {
                let sb_mult = match tr_tier {
                    1 => 1.0,
                    2 => 1.35,
                    3 => 1.55,
                    _ => 1.80,
                };
                if tr_tier >= 3 {
                    // T3+: 0.6s shield lockout on broken targets nearby
                    for m in &mut self.mages {
                        if m.alive && m.id != owner && (m.x - x).hypot(m.y - y) < 120.0 {
                            m.statuses.shield_lockout = m.statuses.shield_lockout.max(0.6);
                        }
                    }
                }
                if tr_tier >= 4 {
                    // T4 Bastion Breaker: shockwave on shield break
                    self.fields.spawn_burst(x, y, 16, ParticleKind::Spark, 240.0);
                    for m in &mut self.mages {
                        if m.alive && m.id != owner {
                            let rdx = m.x - x;
                            let rdy = m.y - y;
                            let d = rdx.hypot(rdy).max(1.0);
                            if d < 160.0 {
                                m.vx += (rdx / d) * 280.0;
                                m.vy += (rdy / d) * 220.0 - 80.0;
                            }
                        }
                    }
                }
                self.execute_segment(owner, next, rest, x, y, dx, dy, x + dx * 60.0, y + dy * 60.0, power_bonus * sb_mult);
            }
            Some(Rune::OnHit) if !on_expire => {
                let oh_mult = match tr_tier {
                    1 => 1.00,
                    2 => 1.25,
                    3 => 1.40,
                    _ => 1.55,
                };
                if tr_tier >= 4 {
                    self.fields.spawn_burst(x, y, 10, ParticleKind::Spark, 160.0);
                }
                self.execute_segment(owner, next, rest, x, y, dx, dy, x + dx * 60.0, y + dy * 60.0, power_bonus * oh_mult);
            }
            Some(Rune::OnExpire) => {
                let oe_mult = match tr_tier {
                    1 => 1.00,
                    2 => 1.25,
                    3 => 1.45,
                    _ => 1.65,
                };
                if tr_tier >= 3 && next.aoe_count < 4 {
                    next.aoe_count = (next.aoe_count + 1).min(4);
                }
                if on_expire {
                    if tr_tier >= 4 {
                        for m in &mut self.mages {
                            if m.alive && m.id != owner {
                                let rdx = m.x - x;
                                let rdy = m.y - y;
                                let d = rdx.hypot(rdy).max(1.0);
                                if d < 140.0 {
                                    m.vx += (rdx / d) * 220.0;
                                    m.vy += (rdy / d) * 180.0 - 60.0;
                                }
                            }
                        }
                    }
                    self.execute_segment(owner, next, rest, x, y, dx, dy, x + dx * 60.0, y + dy * 60.0, power_bonus * oe_mult);
                } else {
                    let (off_x, off_y) = if let Some(mid) = sticky_mage {
                        self.mages.get(mid).map(|m| (x - m.x, y - m.y)).unwrap_or((0.0, 0.0))
                    } else {
                        (0.0, 0.0)
                    };
                    self.delayed.push(DelayedSegment {
                        owner,
                        x,
                        y,
                        dir_x: dx,
                        dir_y: dy,
                        delay: 0.25,
                        repeats_left: 1,
                        repeat_interval: 0.0,
                        segment: next,
                        tail_segments: rest,
                        cast_seq: self.active_cast_seq,
                        attached_mage: sticky_mage,
                        attached_chunk_idx: None,
                        off_x,
                        off_y,
                        tier: tr_tier,
                        pull_done: false,
                        power_bonus: power_bonus * oe_mult,
                    });
                }
            }
            Some(Rune::Delay) => {
                let dl_mult = match tr_tier {
                    1 => 1.00,
                    2 => 1.25,
                    3 => 1.45,
                    _ => 1.70,
                };
                if tr_tier >= 4 && next.aoe_count < 4 {
                    next.aoe_count = (next.aoe_count + 1).min(4);
                }
                let (off_x, off_y) = if let Some(mid) = sticky_mage {
                    self.mages.get(mid).map(|m| (x - m.x, y - m.y)).unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                self.delayed.push(DelayedSegment {
                    owner,
                    x,
                    y,
                    dir_x: dx,
                    dir_y: dy,
                    delay: 0.60,
                    repeats_left: 1,
                    repeat_interval: 0.0,
                    segment: next,
                    tail_segments: rest,
                    cast_seq: self.active_cast_seq,
                    attached_mage: sticky_mage,
                    attached_chunk_idx: None,
                    off_x,
                    off_y,
                    tier: tr_tier,
                    pull_done: false,
                    power_bonus: power_bonus * dl_mult,
                });
            }
            Some(Rune::Pulse) => {
                let (reps, interval) = match tr_tier {
                    1 => (3u8, 0.35),
                    2 => (4u8, 0.33),
                    3 => (5u8, 0.31),
                    _ => (6u8, 0.26),
                };
                let (off_x, off_y) = if let Some(mid) = sticky_mage {
                    self.mages.get(mid).map(|m| (x - m.x, y - m.y)).unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                self.delayed.push(DelayedSegment {
                    owner,
                    x,
                    y,
                    dir_x: dx,
                    dir_y: dy,
                    delay: 0.05,
                    repeats_left: reps,
                    repeat_interval: interval,
                    segment: next,
                    tail_segments: rest,
                    cast_seq: self.active_cast_seq,
                    attached_mage: sticky_mage,
                    attached_chunk_idx: None,
                    off_x,
                    off_y,
                    tier: tr_tier,
                    pull_done: false,
                    power_bonus,
                });
            }
            Some(Rune::Chain) => {
                let max_hops: usize = match tr_tier {
                    1 => 2,
                    2 => 3,
                    3 => 4,
                    _ => 5,
                };
                let hop_range = match tr_tier {
                    1 => 280.0,
                    2 => 350.0,
                    3 => 375.0,
                    _ => 410.0,
                };
                let hop_pwr = match tr_tier {
                    1 => 0.75,
                    2 => 0.78,
                    3 => 0.85,
                    _ => 0.90,
                };
                let r2_max = hop_range * hop_range;
                let mut targets: Vec<(f32, Option<usize>, f32, f32)> = self
                    .mages
                    .iter()
                    .filter(|m| m.alive && m.id != owner)
                    .map(|m| ((m.x - x).powi(2) + (m.y - y).powi(2), Some(m.id), m.x, m.y))
                    .filter(|(d2, _, _, _)| *d2 <= r2_max)
                    .collect();
                if tr_tier >= 4 {
                    // T4 Storm Chain: also hops across enemy golems, obelisks, and metal chunks (cycle-safe)
                    for g in &self.golems {
                        if g.owner != owner {
                            let d2 = (g.x - x).powi(2) + (g.y - y).powi(2);
                            if d2 <= r2_max {
                                targets.push((d2, None, g.x, g.y));
                            }
                        }
                    }
                    for o in &self.obelisks {
                        if o.owner != owner {
                            let d2 = (o.x - x).powi(2) + (o.y - y).powi(2);
                            if d2 <= r2_max {
                                targets.push((d2, None, o.x, o.y));
                            }
                        }
                    }
                }
                targets.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut prev = (x, y);
                for (_, tid_opt, tx, ty) in targets.into_iter().take(max_hops) {
                    self.fields.lightning_arcs.push(crate::sim::LightningArc {
                        x0: prev.0,
                        y0: prev.1,
                        x1: tx,
                        y1: ty,
                        life: 0.22,
                        intensity: 0.9 + 0.15 * (tr_tier - 1) as f32,
                    });
                    let hd = self.apply_segment_effects(owner, &next, tx, ty, dx, dy, tid_opt, power_bonus * hop_pwr);
                    let sm = if next.sticky { tid_opt } else { None };
                    if !rest.is_empty() && rest[0].trigger != Some(Rune::Chain) {
                        self.dispatch_tail_triggers_full(owner, &rest, tx, ty, dx, dy, false, hd, sm, power_bonus * hop_pwr);
                    }
                    prev = (tx, ty);
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// v3.8.2: Immediately freeze Water particles -> Material::Ice and cool Lava particles -> Material::Stone in radius.
    fn freeze_and_cool_fluids_in_radius(&mut self, x: f32, y: f32, rad: f32) {
        let r2 = rad * rad;
        for fpi in 0..self.fields.px.len() {
            if self.fields.plife[fpi] <= 0.0 {
                continue;
            }
            let px = self.fields.px[fpi];
            let py = self.fields.py[fpi];
            if (px - x).powi(2) + (py - y).powi(2) > r2 {
                continue;
            }
            match self.fields.pkind[fpi] {
                ParticleKind::Water => {
                    let gx0 = (px / CELL_SIZE) as usize;
                    let gy0 = (py / CELL_SIZE) as usize;
                    for dy_i in 0..2 {
                        for dx_i in 0..2 {
                            let gx = gx0 + dx_i;
                            let gy = gy0 + dy_i;
                            if gx < crate::sim::GRID_W && gy < crate::sim::GRID_H && self.terrain.get(gx, gy) == Material::Empty {
                                self.terrain.set(gx, gy, Material::Ice);
                            }
                        }
                    }
                    self.fields.plife[fpi] = 0.0;
                }
                ParticleKind::Lava => {
                    let gx0 = (px / CELL_SIZE) as usize;
                    let gy0 = (py / CELL_SIZE) as usize;
                    for dy_i in 0..2 {
                        for dx_i in 0..2 {
                            let gx = gx0 + dx_i;
                            let gy = gy0 + dy_i;
                            if gx < crate::sim::GRID_W && gy < crate::sim::GRID_H && self.terrain.get(gx, gy) == Material::Empty {
                                self.terrain.set(gx, gy, Material::Stone);
                            }
                        }
                    }
                    self.fields.pkind[fpi] = ParticleKind::Steam;
                    self.fields.pvy[fpi] = -130.0;
                    self.fields.plife[fpi] = 1.5;
                }
                _ => {}
            }
        }
    }

    /// v3.8.2: Immediately evaporate Water particles into Steam in radius & optionally dry caster.
    fn evaporate_water_in_radius(&mut self, x: f32, y: f32, rad: f32, clear_owner_wet: Option<usize>) {
        let r2 = rad * rad;
        for fpi in 0..self.fields.px.len() {
            if self.fields.plife[fpi] <= 0.0 || self.fields.pkind[fpi] != ParticleKind::Water {
                continue;
            }
            let px = self.fields.px[fpi];
            let py = self.fields.py[fpi];
            if (px - x).powi(2) + (py - y).powi(2) <= r2 {
                self.fields.pkind[fpi] = ParticleKind::Steam;
                self.fields.pvy[fpi] = -115.0;
                self.fields.plife[fpi] = 1.6;
                let (fx, fy) = crate::sim::ElementalFields::field_coords(px, py);
                let fidx = fy * crate::sim::FIELD_W + fx;
                self.fields.steam[fidx] = (self.fields.steam[fidx] + 0.6).min(3.0);
            }
        }
        if let Some(oid) = clear_owner_wet {
            if let Some(m) = self.mages.get_mut(oid) {
                if (m.x - x).powi(2) + (m.y - y).powi(2) <= (rad * 1.25).powi(2) {
                    m.statuses.wet = 0.0;
                }
            }
        }
    }

    /// v3.8.2: Push hazardous liquid particles (Water, Lava, Acid) away along (dx, dy).
    fn push_fluids_in_radius(&mut self, x: f32, y: f32, rad: f32, dx: f32, dy: f32, impulse: f32) {
        let r2 = rad * rad;
        for fpi in 0..self.fields.px.len() {
            if self.fields.plife[fpi] <= 0.0 {
                continue;
            }
            if !matches!(
                self.fields.pkind[fpi],
                ParticleKind::Water | ParticleKind::Lava | ParticleKind::Acid | ParticleKind::Oil
            ) {
                continue;
            }
            let px = self.fields.px[fpi];
            let py = self.fields.py[fpi];
            if (px - x).powi(2) + (py - y).powi(2) <= r2 {
                self.fields.pvx[fpi] += dx * impulse;
                self.fields.pvy[fpi] += dy * impulse * 0.78 - 95.0;
            }
        }
    }

    /// v3.8.2: Deflect enemy flying TerrainChunks back toward (dx, dy) and switch their owner!
    fn deflect_enemy_chunks_in_radius(&mut self, owner: usize, x: f32, y: f32, rad: f32, dx: f32, dy: f32, min_spd: f32) {
        let r2 = rad * rad;
        for b in &mut self.boulders {
            if b.owner == owner {
                continue;
            }
            if (b.x - x).powi(2) + (b.y - y).powi(2) <= r2 {
                let spd = (b.vx * b.vx + b.vy * b.vy).sqrt().max(min_spd) * 1.15;
                b.owner = owner;
                b.is_hurled = true;
                b.on_ground_time = 0.0;
                b.vx = dx * spd;
                b.vy = dy * spd - 90.0;
            }
        }
    }

    pub fn apply_segment_effects(
        &mut self,
        owner: usize,
        seg: &SpellSegment,
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        direct_target: Option<usize>,
        power_bonus: f32,
    ) -> bool {
        self.apply_segment_effects_inner(owner, seg, x, y, dx, dy, direct_target, power_bonus, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_segment_effects_inner(
        &mut self,
        owner: usize,
        seg: &SpellSegment,
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        direct_target: Option<usize>,
        power_bonus: f32,
        allow_leyline_spawn: bool,
    ) -> bool {
        let pwr = seg.power_mult() * power_bonus;
        let (dir_x, dir_y) = (dx, dy);
        let phase_dmg = if seg.phase {
            match seg.phase_tier {
                0 | 1 => 0.75,
                2 => 0.88,
                3 => 1.00,
                _ => 1.12,
            }
        } else {
            1.0
        };
        let dmg_pwr = pwr * seg.segment_damage_mult() * phase_dmg;
        let rad = 56.0 * seg.aoe_mult() * if seg.heavy_arc { 1.30 } else { 1.0 };
        let dur = seg.duration_mult();
        let is_blue = seg.is_blue_fire();
        let has_siphon = seg.effects.contains(&Rune::Siphon);
        let mut total_elem_dmg = 0.0_f32;
        let mut hit_defense = false;
        if self.record_visual_events {
            let near_solid = self.terrain.is_solid_world(x, y)
                || self.terrain.is_solid_world(x, y + 12.0)
                || self.terrain.is_solid_world(x, y - 12.0)
                || self.terrain.is_solid_world(x + 12.0, y)
                || self.terrain.is_solid_world(x - 12.0, y);
            if near_solid {
                let decal_kind = if seg.effects.iter().any(|r| matches!(r, Rune::Fire | Rune::Meteor | Rune::Nova))
                    || seg.delivery == Some(Rune::Meteor)
                {
                    Some(0u8)
                } else if seg.effects.iter().any(|r| matches!(r, Rune::Ice | Rune::FrostSpike)) {
                    Some(1u8)
                } else if seg.effects.iter().any(|r| matches!(r, Rune::Acid)) {
                    Some(2u8)
                } else if seg.delivery == Some(Rune::Beam)
                    || seg.effects.iter().any(|r| matches!(r, Rune::WorldSlash | Rune::Lightning))
                {
                    Some(3u8)
                } else {
                    None
                };
                if let Some(dk) = decal_kind {
                    self.push_vfx(crate::sim::VisualEvent::TerrainImpact {
                        x,
                        y,
                        radius: (rad * 0.58).clamp(18.0, 56.0),
                        kind: dk,
                        life: 0.05,
                    });
                }
            }
        }
        // Check if any direct/AOE enemy target has active Shield / Reflect before damage reduces it!
        {
            let pre_targets = self.targets_in_radius(x, y, rad, owner, direct_target);
            for tid in pre_targets {
                if let Some(m) = self.mages.get(tid) {
                    if m.statuses.shield_hp > 0.0 || m.statuses.reflect_timer > 0.0 {
                        hit_defense = true;
                        break;
                    }
                }
            }
        }
        // Destroy any enemy DecoyIllusion caught in the effect blast!
        if !self.decoys.is_empty() {
            let dr2 = (rad + MAGE_RADIUS).powi(2);
            let mut di = 0;
            while di < self.decoys.len() {
                let d = &self.decoys[di];
                if d.owner != owner && ((d.x - x).powi(2) + (d.y - y).powi(2)) <= dr2 {
                    self.shatter_decoy(di);
                } else {
                    di += 1;
                }
            }
        }
        let mut debris = Vec::new();
        let mut heal_applied = false;
        let mut shield_applied = false;

        for (ef_idx, &ef) in seg.effects.iter().enumerate() {
            let ef_tier = seg.effect_tier(ef_idx);
            let ef_pwr = crate::runes::resonance_power_mult(ef_tier);
            let ef_scl = crate::runes::resonance_scale_mult(ef_tier);
            let e_rad = rad * ef_scl;
            let e_dmg = dmg_pwr * ef_pwr;
            match ef {
                Rune::Fire => {
                    let blue_fire = is_blue || ef_tier >= 3;
                    self.ignite_briar_near(x, y, e_rad, Some(owner));
                    let starfire = ef_tier >= 4;
                    let kind = if blue_fire { ParticleKind::BlueFire } else { ParticleKind::Fire };
                    let temp = if starfire { 1600.0 } else if blue_fire { 1100.0 } else if ef_tier == 2 { 720.0 } else { 480.0 };
                    let p_cnt = if starfire { 34 } else if blue_fire { 28 } else { 24 };
                    let p_life = if starfire { 2.0 } else if blue_fire { 1.7 } else { 1.4 };
                    self.fields.add_heat(x, y, e_rad, temp);
                    self.terrain.apply_heat(x, y, e_rad * if starfire { 0.92 } else { 0.72 }, blue_fire);
                    let evap_r = (e_rad * if starfire { 1.85 } else { 1.45 }).max(85.0);
                    self.evaporate_water_in_radius(x, y, evap_r, Some(owner));
                    for k in 0..p_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (p_cnt as f32);
                        let spd = 95.0 + (k % 3) as f32 * 45.0;
                        self.fields.spawn_particle(
                            x, y, a.cos() * spd + dx * 90.0, a.sin() * spd + dy * 90.0,
                            p_life, kind, owner as i8,
                        );
                    }
                    if starfire {
                        self.fields.spawn_burst(x, y, 14, ParticleKind::Spark, 220.0);
                    }
                    let base_f = if blue_fire { 34.0 } else { 26.0 };
                    let dmg = base_f * e_dmg;
                    let burn_dur = 3.5 * dur * if ef_tier >= 2 { 1.25 } else { 1.0 };
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.burning = m.statuses.burning.max(burn_dur);
                                m.statuses.wet = 0.0;
                            }
                        }
                    }
                }
                Rune::Water => {
                    let wr2 = (e_rad * 1.45).max(85.0).powi(2);
                    for fpi in 0..self.fields.px.len() {
                        if self.fields.plife[fpi] <= 0.0 {
                            continue;
                        }
                        let px = self.fields.px[fpi];
                        let py = self.fields.py[fpi];
                        if (px - x).powi(2) + (py - y).powi(2) > wr2 {
                            continue;
                        }
                        match self.fields.pkind[fpi] {
                            ParticleKind::Lava => {
                                let gx0 = (px / CELL_SIZE) as usize;
                                let gy0 = (py / CELL_SIZE) as usize;
                                for dy_i in 0..2 {
                                    for dx_i in 0..2 {
                                        let gx = gx0 + dx_i;
                                        let gy = gy0 + dy_i;
                                        if gx < crate::sim::GRID_W && gy < crate::sim::GRID_H && self.terrain.get(gx, gy) == Material::Empty {
                                            self.terrain.set(gx, gy, Material::Stone);
                                        }
                                    }
                                }
                                self.fields.pkind[fpi] = ParticleKind::Steam;
                                self.fields.pvy[fpi] = -135.0;
                                self.fields.plife[fpi] = 1.6;
                            }
                            ParticleKind::Acid => {
                                self.fields.pkind[fpi] = ParticleKind::Steam;
                                self.fields.pvy[fpi] = -85.0;
                                self.fields.plife[fpi] = 1.2;
                            }
                            ParticleKind::Fire | ParticleKind::BlueFire if ef_tier >= 3 => {
                                self.fields.pkind[fpi] = ParticleKind::Steam;
                                self.fields.pvy[fpi] = -140.0;
                                self.fields.plife[fpi] = 1.8;
                            }
                            _ => {}
                        }
                    }
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.burning = 0.0;
                            m.statuses.corroded = 0.0;
                        }
                    }
                    let w_cnt: usize = match ef_tier { 1 => 42, 2 => 54, 3 => 64, _ => 76 };
                    for k in 0..w_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (w_cnt as f32);
                        let spd = (65.0 + (k % 5) as f32 * 30.0) * ef_scl;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 95.0,
                            a.sin() * spd + dy * 75.0,
                            13.0,
                            ParticleKind::Water,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 16.0 * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = m.shield_fluid_kb_mult() * if ef_tier >= 4 { 1.45 } else if ef_tier >= 2 { 1.20 } else { 1.0 };
                            m.vx += dx * 220.0 * pwr * ef_scl * kb;
                            m.vy += dy * 140.0 * pwr * ef_scl * kb - 60.0 * kb;
                            m.last_knockback_time = self.time;
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.wet = m.statuses.wet.max((5.0 + if ef_tier >= 4 { 2.5 } else { 0.0 }) * dur);
                                m.statuses.burning = 0.0;
                            }
                        }
                    }
                }
                Rune::Ice => {
                    self.fields.add_heat(x, y, e_rad, -65.0 * ef_pwr);
                    self.freeze_and_cool_fluids_in_radius(x, y, (e_rad * 1.45).max(85.0));
                    let shard_n: usize = match ef_tier { 1 => 18, 2 => 26, 3 => 34, _ => 44 };
                    for k in 0..shard_n {
                        let a = (k as f32) * std::f32::consts::TAU / (shard_n as f32);
                        let spd = (110.0 + (k % 3) as f32 * 45.0) * ef_scl;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 60.0,
                            a.sin() * spd + dy * 60.0,
                            1.8 * if ef_tier >= 3 { 1.35 } else { 1.0 },
                            ParticleKind::IceShard,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        let is_frozen = self.mages.get(tid).map(|m| m.statuses.frozen > 0.0).unwrap_or(false);
                        // Brittle Shatter: 1.5x (1.85x at T4 Diamond Frost) against already Frozen target!
                        let base_ice = if is_frozen { if ef_tier >= 4 { 44.0 } else { 36.0 } } else { 24.0 };
                        total_elem_dmg += self.apply_damage(tid, Some(owner), base_ice * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                if m.statuses.wet > 0.0 || ef_tier >= 4 || (ef_tier >= 3 && m.statuses.chilled > 0.0) {
                                    m.statuses.frozen = m.statuses.frozen.max((1.8 + if ef_tier >= 4 { 0.5 } else { 0.0 }) * dur);
                                    m.statuses.wet = 0.0;
                                } else {
                                    m.statuses.chilled = m.statuses.chilled.max((3.2 + if ef_tier >= 2 { 1.2 } else { 0.0 }) * dur);
                                }
                            }
                        }
                    }
                }
                Rune::Lightning => {
                    let arc_range = (e_rad + 140.0) * ef_scl;
                    let metal_arcs: Vec<(f32, f32, usize)> = self.boulders.iter()
                        .filter(|b| b.material == Material::Metal && (b.x - x).powi(2) + (b.y - y).powi(2) <= arc_range * arc_range)
                        .flat_map(|b| {
                            self.mages.iter().filter(move |m| m.alive && m.id != owner && (m.x - b.x).powi(2) + (m.y - b.y).powi(2) <= (180.0 * ef_scl).powi(2))
                                .map(move |m| (b.x, b.y, m.id))
                        }).collect();
                    for (mx, my, tid) in metal_arcs {
                        let Some((tx, ty)) = self.mages.get(tid).map(|m| (m.x, m.y)) else {
                            continue;
                        };
                        self.fields.lightning_arcs.push(crate::sim::LightningArc { x0: mx, y0: my, x1: tx, y1: ty, life: 0.22 + 0.05 * (ef_tier as f32), intensity: 1.0 + 0.25 * ((ef_tier - 1) as f32) });
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 16.0 * e_dmg);
                    }
                    self.trigger_lightning_strike(x, y, 30.0 * e_dmg, Some(owner));
                    if ef_tier >= 3 {
                        // T3/T4 chain arc to nearest enemy within 240*ef_scl px + T4 Storm God secondary sky strike
                        if let Some((tid, tx, ty)) = self.mages.iter()
                            .filter(|m| m.alive && m.id != owner && (m.x - x).powi(2) + (m.y - y).powi(2) <= (240.0 * ef_scl).powi(2))
                            .map(|m| (m.id, m.x, m.y))
                            .next()
                        {
                            self.fields.lightning_arcs.push(crate::sim::LightningArc { x0: x, y0: y, x1: tx, y1: ty, life: 0.28, intensity: 1.35 });
                            total_elem_dmg += self.apply_damage(tid, Some(owner), (if ef_tier >= 4 { 18.0 } else { 11.0 }) * e_dmg);
                            if ef_tier >= 4 {
                                self.fields.lightning_arcs.push(crate::sim::LightningArc { x0: tx, y0: (ty - 240.0).max(12.0), x1: tx, y1: ty, life: 0.34, intensity: 1.65 });
                                if let Some(tm) = self.mages.get_mut(tid) {
                                    if tm.statuses.cleanse_immunity <= 0.0 && tm.statuses.shield_hp <= 0.0 {
                                        tm.statuses.jinx_timer = tm.statuses.jinx_timer.max(0.35);
                                    }
                                }
                            }
                        }
                    }
                }
                Rune::Earth => {
                    if seg.delivery == Some(Rune::SelfCast) {
                        // NEVER trap caster! Airborne -> stone platform under feet; Grounded -> protective wall ahead!
                        if let Some(m) = self.mages.get(owner) {
                            let (mx, my, grounded) = (m.x, m.y, m.grounded);
                            if !grounded {
                                let gx0 = ((mx - 28.0).max(8.0) / CELL_SIZE) as usize;
                                let gx1 = ((mx + 28.0).min(WORLD_W - 8.0) / CELL_SIZE) as usize;
                                let gy0 = ((my + MAGE_RADIUS + 4.0).min(WORLD_H - 16.0) / CELL_SIZE) as usize;
                                let gy1 = (gy0 + 4).min(crate::sim::GRID_H);
                                self.terrain.fill_rect(gx0, gy0, gx1, gy1, Material::Stone);
                            } else {
                                let wx = (mx + dx * 52.0).clamp(24.0, WORLD_W - 24.0);
                                let wy = (my + dy * 20.0 - 12.0).clamp(24.0, WORLD_H - 24.0);
                                let gx0 = ((wx - 10.0) / CELL_SIZE) as usize;
                                let gx1 = ((wx + 10.0) / CELL_SIZE) as usize;
                                let gy0 = ((wy - 30.0).max(8.0) / CELL_SIZE) as usize;
                                let gy1 = ((wy + 26.0).min(WORLD_H - 8.0) / CELL_SIZE) as usize;
                                self.terrain.fill_rect(gx0, gy0, gx1, gy1, Material::Stone);
                            }
                        }
                    } else if seg.delivery == Some(Rune::Zone) {
                        self.terrain.fill_circle(x, y, 26.0 * seg.aoe_mult() * ef_scl, Material::Stone);
                    } else {
                        let b_count = if ef_tier >= 3 { 2 } else { 1 };
                        for bi_k in 0..b_count {
                            if self.boulders.len() >= crate::sim::MAX_CHUNKS {
                                break;
                            }
                            let spread: f32 = if b_count == 2 { if bi_k == 0 { -0.10 } else { 0.10 } } else { 0.0 };
                            let ca = spread.cos();
                            let sa = spread.sin();
                            let bdx = dx * ca - dy * sa;
                            let bdy = dx * sa + dy * ca;
                            let bhp = 75.0 * pwr * ef_pwr;
                            self.boulders.push(TerrainChunk {
                                x,
                                y,
                                vx: bdx * 440.0 * seg.speed_mult(),
                                vy: bdy * 440.0 * seg.speed_mult() - 80.0,
                                radius: 17.0 * seg.aoe_mult().sqrt() * ef_scl,
                                mass: 2.0 * pwr * ef_scl,
                                angle: 0.0,
                                ang_vel: 4.5,
                                hp: bhp,
                                life: 4.5 * if ef_tier >= 2 { 1.25 } else { 1.0 },
                                owner,
                                is_magma: ef_tier >= 4,
                                is_ice: false,
                                half_w: 20.0 * ef_scl,
                                half_h: 16.0 * ef_scl,
                                material: if ef_tier >= 3 { Material::Metal } else { Material::Stone },
                                max_hp: bhp.max(100.0),
                                on_ground_time: 0.0,
                                is_hurled: ef_tier >= 2,
                                portal_tp_cd: 0.0,
                                tier: ef_tier,
                            });
                        }
                    }
                }
                Rune::Wind => {
                    self.fields
                        .add_wind_impulse(x, y, e_rad * 2.5, dx * 900.0 * pwr * ef_scl, dy * 900.0 * pwr * ef_scl, 180.0 * pwr * ef_pwr);
                    self.push_fluids_in_radius(x, y, (e_rad * 2.2).max(125.0), dx, dy, 620.0 * pwr * ef_scl);
                    self.deflect_enemy_chunks_in_radius(owner, x, y, (e_rad * 2.3).max(140.0), dx, dy, 520.0 * pwr * ef_scl);
                    // Strong deflection of enemy projectiles (T3+ reflects ownership!)
                    for p in &mut self.projectiles {
                        if p.owner == owner {
                            continue;
                        }
                        let d2 = (p.x - x).powi(2) + (p.y - y).powi(2);
                        if d2 < (e_rad * 2.5).powi(2) {
                            p.vx += dx * 680.0 * pwr * ef_scl;
                            p.vy += dy * 680.0 * pwr * ef_scl;
                            if ef_tier >= 3 {
                                p.owner = owner;
                            }
                        }
                    }
                    for tid in self.targets_in_radius(x, y, e_rad * 1.75, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 8.0 * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = if m.statuses.shield_hp > 0.0 { if ef_tier >= 4 { 0.55 } else { 0.35 } } else { 1.0 };
                            m.vx += dx * 480.0 * pwr * ef_scl * kb;
                            m.vy += dy * 480.0 * pwr * ef_scl * kb - (160.0 * ef_scl) * kb;
                            m.last_knockback_time = self.time;
                            m.last_hit_by = Some(owner);
                        }
                    }
                }
                Rune::GravityWell => {
                    let gw_life = (3.0 + 0.5 * ((ef_tier - 1) as f32)) * dur;
                    self.gravity_wells.push(GravityWell {
                        x,
                        y,
                        radius: 215.0 * seg.aoe_mult() * ef_scl,
                        strength: 165.0 * pwr * ef_pwr,
                        life: gw_life,
                        max_life: gw_life,
                        owner,
                        tier: ef_tier,
                    });
                }
                Rune::Acid => {
                    self.terrain.corrode_area(x, y, e_rad * if ef_tier >= 3 { 1.15 } else { 0.85 });
                    let a_cnt: usize = match ef_tier { 1 => 34, 2 => 44, 3 => 54, _ => 66 };
                    for k in 0..a_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (a_cnt as f32);
                        let spd = (70.0 + (k % 4) as f32 * 34.0) * ef_scl;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 70.0,
                            a.sin() * spd + dy * 70.0,
                            10.0 * if ef_tier >= 3 { 1.3 } else { 1.0 },
                            ParticleKind::Acid,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        if let Some(m) = self.mages.get_mut(tid) {
                            let sh_melt = 50.0 * pwr * ef_pwr;
                            m.statuses.shield_hp = (m.statuses.shield_hp - sh_melt).max(0.0);
                            if m.statuses.shield_hp <= 0.0 {
                                m.statuses.shield_timer = 0.0;
                                m.shield_tier = 0;
                            }
                        }
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 22.0 * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && (m.statuses.shield_hp <= 0.0 || ef_tier >= 4) {
                                m.statuses.corroded = m.statuses.corroded.max((5.0 + if ef_tier >= 3 { 2.0 } else { 0.0 }) * dur);
                            }
                        }
                    }
                }
                Rune::Shatter => {
                    let sh_r2 = (e_rad * 1.55).max(95.0).powi(2);
                    let mut ice_shattered = self.terrain.material_at_world(x, y) == Material::Ice;
                    self.trigger_stalactite_near(x, y, e_rad * 1.45, Some(owner));
                    let mut bi = 0usize;
                    while bi < self.boulders.len() {
                        if self.boulders[bi].owner != owner
                            && (self.boulders[bi].x - x).powi(2) + (self.boulders[bi].y - y).powi(2) <= sh_r2
                        {
                            let bx = self.boulders[bi].x;
                            let by = self.boulders[bi].y;
                            if self.boulders[bi].is_ice {
                                ice_shattered = true;
                            }
                            self.remove_boulder_swap(bi);
                            for k in 0..10 {
                                let a = (k as f32) * std::f32::consts::TAU / 10.0;
                                self.fields.spawn_particle(
                                    bx, by, a.cos() * 220.0, a.sin() * 220.0 - 60.0,
                                    1.2, ParticleKind::Debris, owner as i8,
                                );
                            }
                            continue;
                        }
                        bi += 1;
                    }
                    let crater_dmg = (85.0 * pwr * ef_pwr * if seg.heavy_arc { 1.25 } else { 1.0 }).min(250.0) as u8;
                    let destroyed = self.terrain.carve_crater(x, y, e_rad, crater_dmg, &mut debris);
                    if ice_shattered || debris.iter().any(|d| d.mat == Material::Ice) {
                        self.spawn_cryo_shrapnel(x, y, dx, dy, owner, 5);
                    }
                    self.fields.add_wind_impulse(x, y, e_rad * 1.6, 0.0, 0.0, 240.0 * pwr * ef_pwr);
                    let shrapnel_n = (if destroyed > 0 { 18 } else { 14 }) + ((ef_tier - 1) as usize) * 5;
                    for k in 0..shrapnel_n {
                        let a = (k as f32) * std::f32::consts::TAU / (shrapnel_n as f32);
                        let spd = 180.0 + (k % 3) as f32 * 70.0;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd,
                            a.sin() * spd - 65.0,
                            1.4,
                            ParticleKind::Debris,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        let shrapnel_bonus = if destroyed > 0 { 8.0 * ef_scl } else { 0.0 };
                        let frozen_bonus = if ef_tier >= 3 && self.mages.get(tid).map(|m| m.statuses.frozen > 0.0 || m.statuses.shield_hp > 0.0).unwrap_or(false) { 12.0 } else { 0.0 };
                        total_elem_dmg += self.apply_damage(tid, Some(owner), (28.0 + shrapnel_bonus + frozen_bonus) * e_dmg);
                    }
                }
                Rune::ForcePush => {
                    self.push_fluids_in_radius(x, y, (e_rad * 1.85).max(125.0), dx, dy, 680.0 * pwr * ef_scl);
                    self.deflect_enemy_chunks_in_radius(owner, x, y, (e_rad * 2.1).max(140.0), dx, dy, 560.0 * pwr * ef_scl);
                    if direct_target == Some(owner) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.vx -= dx * 480.0 * pwr * ef_scl;
                            m.vy -= dy * 480.0 * pwr * ef_scl + 200.0 * ef_scl;
                        }
                    } else {
                        for tid in self.targets_in_radius(x, y, e_rad * 1.55, owner, direct_target) {
                            total_elem_dmg += self.apply_damage(tid, Some(owner), 18.0 * e_dmg);
                            if let Some(m) = self.mages.get_mut(tid) {
                                let kb = if m.statuses.shield_hp > 0.0 { if ef_tier >= 4 { 0.55 } else { 0.35 } } else { 1.0 };
                                m.vx += dx * 620.0 * pwr * ef_scl * kb;
                                m.vy += dy * 620.0 * pwr * ef_scl * kb - 180.0 * ef_scl * kb;
                                m.last_knockback_time = self.time;
                                m.last_hit_by = Some(owner);
                                m.last_enemy_hit_time = self.time;
                                m.last_enemy_hit_by = owner as i32;
                            }
                        }
                        for p in &mut self.projectiles {
                            if p.owner == owner {
                                continue;
                            }
                            if (p.x - x).powi(2) + (p.y - y).powi(2) < (e_rad * 1.85).powi(2) {
                                p.vx += dx * 580.0 * pwr * ef_scl;
                                p.vy += dy * 580.0 * pwr * ef_scl;
                                if ef_tier >= 3 {
                                    p.owner = owner;
                                }
                            }
                        }
                    }
                }
                Rune::Heal => {
                    if heal_applied {
                        continue;
                    }
                    heal_applied = true;
                    let stack = (ef_tier as usize).clamp(1, 4);
                    let sm = crate::runes::stack_power_mult(stack);
                    let purify = stack >= 3;
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        let gained = self.apply_heal(owner, 49.3 * sm * pwr);
                        if purify {
                            if let Some(m) = self.mages.get_mut(owner) {
                                m.statuses.wet = 0.0;
                                m.statuses.burning = 0.0;
                                m.statuses.corroded = 0.0;
                            }
                        }
                        if self.record_visual_events {
                            if let Some((mx, my)) = self.mages.get(owner).map(|m| (m.x, m.y)) {
                                let life = 0.44 + 0.07 * (stack as f32);
                                self.push_vfx(crate::sim::VisualEvent::HealBurst {
                                    x: mx,
                                    y: my,
                                    tier: stack as u8,
                                    life,
                                    max_life: life,
                                });
                                if gained >= 1.0 {
                                    self.push_vfx(crate::sim::VisualEvent::CombatNumber {
                                        mage_id: owner,
                                        x: mx,
                                        y: my - 36.0,
                                        amount: gained,
                                        kind: 1,
                                        big: stack >= 3,
                                        life: 0.05,
                                    });
                                }
                            }
                        }
                    } else {
                        let owner_team = self.mages.get(owner).map(|m| m.team).unwrap_or(0);
                        let allies: Vec<usize> = self
                            .mages
                            .iter()
                            .filter(|m| {
                                m.alive
                                    && m.team == owner_team
                                    && (m.x - x).powi(2) + (m.y - y).powi(2) <= rad * rad
                            })
                            .map(|m| m.id)
                            .collect();
                        let mut ally_healed_sum = 0.0_f32;
                        for aid in allies {
                            let gained = self.apply_heal(aid, 40.6 * sm * pwr);
                            if purify {
                                if let Some(m) = self.mages.get_mut(aid) {
                                    m.statuses.wet = 0.0;
                                    m.statuses.burning = 0.0;
                                    m.statuses.corroded = 0.0;
                                }
                            }
                            if self.record_visual_events {
                                if let Some((mx, my)) = self.mages.get(aid).map(|m| (m.x, m.y)) {
                                    let life = 0.44 + 0.07 * (stack as f32);
                                    self.push_vfx(crate::sim::VisualEvent::HealBurst {
                                        x: mx,
                                        y: my,
                                        tier: stack as u8,
                                        life,
                                        max_life: life,
                                    });
                                    if gained >= 1.0 {
                                        self.push_vfx(crate::sim::VisualEvent::CombatNumber {
                                            mage_id: aid,
                                            x: mx,
                                            y: my - 36.0,
                                            amount: gained,
                                            kind: 1,
                                            big: stack >= 3,
                                            life: 0.05,
                                        });
                                    }
                                }
                            }
                            if self.mode.is_team_mode() && aid != owner && gained > 0.0 {
                                ally_healed_sum += gained;
                            }
                        }
                        if ally_healed_sum > 0.0 {
                            if let Some(caster) = self.mages.get_mut(owner) {
                                caster.ally_healed_hp_total += ally_healed_sum;
                            }
                        }
                    }
                    if let Some(caster) = self.mages.get_mut(owner) {
                        caster.heal_cd = caster.heal_cd.max(1.5 + 0.35 * (stack - 1) as f32);
                    }
                }
                Rune::Siphon => {
                    let leach = match ef_tier {
                        1 => 0.45,
                        2 => 0.60,
                        3 => 0.75,
                        _ => 0.90,
                    };
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        let dealt = self.apply_damage(tid, Some(owner), 18.0 * e_dmg);
                        if dealt > 0.0 {
                            self.apply_heal(owner, dealt * leach);
                        }
                    }
                }
                Rune::Shield => {
                    if shield_applied {
                        continue;
                    }
                    shield_applied = true;
                    // v4.0.0 NullField T3+ blocks raising a new Shield inside enemy anti-magic dome
                    if self.enemy_null_field_tier(owner, x, y) >= 3 {
                        continue;
                    }
                    let stack = (ef_tier as usize).clamp(1, 4);
                    let sm = crate::runes::stack_power_mult(stack);
                    let stack_cd = 2.5 + 0.4 * (stack - 1) as f32;
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            let base_cap = if seg.amplify_count > 0 { 130.0 } else { 105.0 };
                            let gain = 55.0 * sm * pwr;
                            let cap = (base_cap * sm).max(gain);
                            let base_dur = if seg.duration_count > 0 { 4.4 } else { 3.4 };
                            let dur_sec = (base_dur * (1.0 + 0.12 * (stack - 1) as f32)).min(5.2);
                            m.statuses.shield_hp = (m.statuses.shield_hp + gain).min(cap);
                            m.statuses.shield_timer = m.statuses.shield_timer.max(dur_sec);
                            m.shield_tier = m.shield_tier.max(stack as u8);
                            m.statuses.shield_cd = m.statuses.shield_cd.max(stack_cd);
                        }
                    } else if allow_leyline_spawn && seg.delivery != Some(Rune::Zone) {
                        let life = (3.8 * dur.min(1.35) * (1.0 + 0.12 * (stack - 1) as f32)).min(5.2);
                        let barrier_hp = 110.0 * sm * pwr;
                        let bx = x.clamp(40.0, WORLD_W - 40.0);
                        let by = y.clamp(40.0, WORLD_H - 40.0);
                        self.zones.push(SpellZone {
                            owner,
                            x: bx,
                            y: by,
                            radius: 72.0 * seg.aoe_mult(),
                            life,
                            max_life: life,
                            tick_timer: 0.45,
                            segment: seg.clone(),
                            tail_segments: Vec::new(),
                            color: [0.35, 0.88, 1.0],
                            cast_seq: self.active_cast_seq,
                            is_leyline: false,
                            is_barrier: true,
                            barrier_hp,
                            barrier_max_hp: barrier_hp,
                            tier: ef_tier,
                            dispel_resist: ef_tier >= 3,
                        });
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.shield_cd = m.statuses.shield_cd.max(stack_cd);
                        }
                        self.push_popup(bx, by - 44.0, "BARRIER DOME!", [0.42, 0.90, 1.0], 1.12);
                    }
                }
                Rune::Reflect => {
                    let r_dur = (0.75 + 0.22 * (ef_tier - 1) as f32) * dur;
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.reflect_timer = m.statuses.reflect_timer.max(r_dur);
                        m.statuses.reflect_tier = m.statuses.reflect_tier.max(ef_tier);
                    }
                    let spd = 560.0 * (1.0 + 0.20 * (ef_tier - 1) as f32);
                    self.deflect_enemy_chunks_in_radius(owner, x, y, 105.0 * ef_scl, dx, dy, spd);
                }
                Rune::Cleanse => {
                    let mut removed_cnt = 0u32;
                    let (cx_c, cy_c) = if let Some(m) = self.mages.get_mut(owner) {
                        for active in [
                            m.statuses.burning > 0.0,
                            m.statuses.wet > 0.0,
                            m.statuses.chilled > 0.0,
                            m.statuses.frozen > 0.0,
                            m.statuses.corroded > 0.0,
                            m.statuses.oiled > 0.0,
                            m.statuses.jinx_timer > 0.0,
                            m.statuses.magnetized_timer > 0.0,
                        ] {
                            if active {
                                removed_cnt += 1;
                            }
                        }
                        m.statuses.cleanse();
                        if ef_tier >= 4 {
                            m.statuses.cleanse_immunity = m.statuses.cleanse_immunity.max(2.0);
                        } else if ef_tier >= 2 {
                            m.statuses.cleanse_immunity = m.statuses.cleanse_immunity.max(1.2);
                        }
                        if ef_tier >= 3 && removed_cnt > 0 {
                            let cap = m.max_mana();
                            m.mana = (m.mana + 12.0 * removed_cnt as f32).min(cap);
                        }
                        (m.x, m.y)
                    } else {
                        (x, y)
                    };
                    if ef_tier >= 4 {
                        // T4 Astral Cleanse: soft radial push around caster
                        for om in &mut self.mages {
                            if om.alive && om.id != owner {
                                let rdx = om.x - cx_c;
                                let rdy = om.y - cy_c;
                                let d = rdx.hypot(rdy).max(1.0);
                                if d < 145.0 {
                                    om.vx += (rdx / d) * 260.0;
                                    om.vy += (rdy / d) * 180.0 - 70.0;
                                }
                            }
                        }
                    }
                }
                Rune::Warp => {
                    if let Some(m) = self.mages.get(owner) {
                        let (ox, oy, ax, ay) = (m.x, m.y, m.aim_x, m.aim_y);
                        let (raw_tx, raw_ty) = if seg.delivery == Some(Rune::SelfCast) || seg.delivery.is_none() {
                            (ax, ay)
                        } else {
                            (x, y)
                        };
                        let safe_max_y = self.safe_mage_max_y();
                        let max_warp_r = CURSOR_MAX_RADIUS * match ef_tier {
                            1 => 1.00,
                            2 => 1.18,
                            3 => 1.28,
                            _ => 1.40,
                        };
                        let mut ddx = raw_tx - ox;
                        let mut ddy = raw_ty - oy;
                        let rdist = (ddx * ddx + ddy * ddy).sqrt();
                        if rdist > max_warp_r {
                            let s = max_warp_r / rdist;
                            ddx *= s;
                            ddy *= s;
                        }
                        let target_x = (ox + ddx).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                        let target_y = (oy + ddy).clamp(BORDER_MARGIN, safe_max_y);
                        let (bx, by) = self.find_safe_blink_pos(ox, oy, target_x, target_y);
                        let (col_a, col_b, popup_txt) = match ef_tier {
                            1 => ([0.56, 0.44, 1.0], [0.95, 0.85, 1.0], "WARP!"),
                            2 => ([0.42, 0.68, 1.0], [0.85, 0.96, 1.0], "PHASE BLINK!"),
                            3 => ([0.26, 0.94, 0.78], [0.78, 0.42, 1.0], "RIFT DASH!"),
                            _ => ([1.0, 0.96, 0.82], [1.0, 0.82, 0.30], "ASTRAL SINGULARITY!"),
                        };
                        self.mandalas.push(MandalaEvent {
                            x: ox, y: oy, radius: 28.0 * ef_scl,
                            color_a: col_a, color_b: col_b,
                            dual_weave: ef_tier >= 3, life: 0.25, max_life: 0.25,
                            primary_rune: Rune::Warp, tier: ef_tier,
                        });
                        self.mandalas.push(MandalaEvent {
                            x: bx, y: by, radius: 34.0 * ef_scl,
                            color_a: col_a, color_b: col_b,
                            dual_weave: true, life: 0.30, max_life: 0.30,
                            primary_rune: Rune::Warp, tier: ef_tier,
                        });
                        let (facing, m_col) = self.mages.get(owner)
                            .map(|mm| (if mm.aim_angle.cos() >= 0.0 { 1.0 } else { -1.0 }, mm.color))
                            .unwrap_or((1.0, [0.6, 0.5, 1.0]));
                        if (bx - ox).hypot(by - oy) >= 24.0 {
                            self.push_vfx(crate::sim::VisualEvent::WarpAfterimage {
                                x: ox,
                                y: oy,
                                to_x: bx,
                                to_y: by,
                                facing,
                                color: if ef_tier >= 4 { col_b } else { m_col },
                                life: 0.40,
                                max_life: 0.40,
                            });
                        }
                        self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                            x: ox, y: oy, radius: 44.0 * ef_scl, color: col_a, life: 0.32, max_life: 0.32,
                        });
                        self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                            x: bx, y: by, radius: 52.0 * ef_scl, color: col_b, life: 0.36, max_life: 0.36,
                        });
                        self.push_popup(bx, by - 42.0, popup_txt, col_b, 1.15);
                        if ef_tier >= 2 {
                            // T2+ Phase Blink: light push away on arrival
                            for om in &mut self.mages {
                                if om.alive && om.id != owner {
                                    let pdx = om.x - bx;
                                    let pdy = om.y - by;
                                    let d = pdx.hypot(pdy).max(1.0);
                                    if d < 95.0 {
                                        om.vx += (pdx / d) * 180.0;
                                        om.vy += (pdy / d) * 130.0 - 40.0;
                                    }
                                }
                            }
                        }
                        if ef_tier >= 3 {
                            // T3+ Rift Dash: cutting energy line between start & arrival damaging enemies along path
                            let seg_dx = bx - ox;
                            let seg_dy = by - oy;
                            let seg_len2 = (seg_dx * seg_dx + seg_dy * seg_dy).max(1.0);
                            let mut rift_hits = Vec::new();
                            for om in &self.mages {
                                if !om.alive || om.id == owner {
                                    continue;
                                }
                                let t = (((om.x - ox) * seg_dx + (om.y - oy) * seg_dy) / seg_len2).clamp(0.0, 1.0);
                                let cx = ox + seg_dx * t;
                                let cy = oy + seg_dy * t;
                                if (om.x - cx).hypot(om.y - cy) <= MAGE_RADIUS + 26.0 {
                                    rift_hits.push(om.id);
                                }
                            }
                            let rift_dmg = (if ef_tier >= 4 { 28.0 } else { 20.0 }) * dmg_pwr;
                            for tid in rift_hits {
                                total_elem_dmg += self.apply_damage(tid, Some(owner), rift_dmg);
                            }
                            self.fields.lightning_arcs.push(crate::sim::LightningArc {
                                x0: ox, y0: oy, x1: bx, y1: by,
                                life: 0.28, intensity: if ef_tier >= 4 { 1.4 } else { 1.0 },
                            });
                        }
                        if ef_tier >= 4 {
                            // T4 Astral Singularity Warp: departure & arrival shockwaves destroying small enemy projectiles near exit
                            self.projectiles.retain(|p| {
                                p.owner == owner || (p.x - bx).hypot(p.y - by) > 95.0
                            });
                            for &(sx, sy) in &[(ox, oy), (bx, by)] {
                                self.fields.spawn_burst(sx, sy, 14, ParticleKind::Spark, 210.0);
                                for om in &mut self.mages {
                                    if om.alive && om.id != owner {
                                        let pdx = om.x - sx;
                                        let pdy = om.y - sy;
                                        let d = pdx.hypot(pdy).max(1.0);
                                        if d < 130.0 {
                                            om.vx += (pdx / d) * 260.0;
                                            om.vy += (pdy / d) * 200.0 - 70.0;
                                        }
                                    }
                                }
                            }
                        }
                        let iframe = if ef_tier >= 2 { 0.20 } else { 0.15 };
                        if let Some(m_mut) = self.mages.get_mut(owner) {
                            m_mut.x = bx.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                            m_mut.y = by.clamp(BORDER_MARGIN, safe_max_y);
                            m_mut.vy = m_mut.vy.min(0.0);
                            m_mut.statuses.dodge_timer = m_mut.statuses.dodge_timer.max(iframe);
                            let warp_dist = ((m_mut.x - ox).powi(2) + (m_mut.y - oy).powi(2)).sqrt();
                            m_mut.last_warp_time = self.time;
                            m_mut.last_warp_dist = warp_dist;
                            if warp_dist >= 24.0 {
                                m_mut.stuck_timer = 0.0;
                            }
                        }
                    }
                }
                Rune::Swap => {
                    let swap_tid = direct_target.filter(|&t| t != owner).or_else(|| {
                        // AOE fallback: find nearest alive enemy within rad * 1.15!
                        let r2 = (rad * 1.15 + MAGE_RADIUS).powi(2);
                        self.mages
                            .iter()
                            .filter(|m| m.alive && m.id != owner)
                            .filter_map(|m| {
                                let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
                                (d2 <= r2).then_some((d2, m.id))
                            })
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                            .map(|(_, id)| id)
                    });
                    if let Some(tid) = swap_tid {
                        if tid < self.mages.len() && owner < self.mages.len() {
                            let (ax, ay) = (self.mages[owner].x, self.mages[owner].y);
                            let (bx, by) = (self.mages[tid].x, self.mages[tid].y);
                            let safe_max_y = self.safe_mage_max_y();
                            self.mages[owner].x = bx.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                            self.mages[owner].y = by.clamp(BORDER_MARGIN, safe_max_y);
                            self.mages[tid].x = ax.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                            self.mages[tid].y = ay.clamp(BORDER_MARGIN, safe_max_y);
                            if ef_tier >= 2 {
                                self.mages[tid].statuses.chilled = self.mages[tid].statuses.chilled.max(0.45);
                            }
                            if ef_tier >= 3 {
                                self.mages[owner].statuses.shield_hp = self.mages[owner].statuses.shield_hp.max(30.0);
                                self.mages[owner].statuses.shield_timer = self.mages[owner].statuses.shield_timer.max(1.2);
                            }
                            if ef_tier >= 4 {
                                total_elem_dmg += self.apply_damage(tid, Some(owner), 22.0 * dmg_pwr);
                                self.fields.spawn_burst(ax, ay, 14, ParticleKind::Spark, 190.0);
                            }
                        }
                    }
                }
                Rune::ManaDrain => {
                    let md_mult = match ef_tier {
                        1 => 1.0,
                        2 => 1.5,
                        3 => 2.0,
                        _ => 2.5,
                    };
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        let drained = if let Some(t) = self.mages.get_mut(tid) {
                            let amt = (38.0 * pwr * md_mult).min(t.mana);
                            t.mana -= amt;
                            if t.statuses.cleanse_immunity <= 0.0 {
                                t.statuses.silenced = t.statuses.silenced.max(1.2 * dur);
                                if ef_tier >= 3 {
                                    t.statuses.mana_regen_slow = t.statuses.mana_regen_slow.max(1.5);
                                }
                            }
                            amt
                        } else {
                            0.0
                        };
                        let (tx, ty) = self.mages.get(tid).map(|m| (m.x, m.y)).unwrap_or((x, y));
                        if let Some(c) = self.mages.get_mut(owner) {
                            let max_mp = c.max_mana();
                            c.mana = (c.mana + drained * 0.6).min(max_mp);
                            let (cx, cy) = (c.x, c.y);
                            for k in 0..6 {
                                let t = (k as f32 + 0.5) / 6.0;
                                self.fields.spawn_particle(
                                    tx + (cx - tx) * t,
                                    ty + (cy - ty) * t,
                                    (cx - tx) * 1.5,
                                    (cy - ty) * 1.5,
                                    0.45,
                                    ParticleKind::Spark,
                                    owner as i8,
                                );
                            }
                        }
                    }
                }
                Rune::ManaFont => {
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        let oc_dur = ((6.0 + if ef_tier >= 3 { 1.5 } else { 0.0 }) * (1.0 + 0.30 * seg.duration_count as f32)).min(11.5);
                        let base_mb = match ef_tier {
                            1 => 60.0,
                            2 => 75.0,
                            3 => 90.0,
                            _ => 105.0,
                        };
                        let max_bonus = if seg.amplify_count > 0 { base_mb + 25.0 } else { base_mb };
                        let mut mx = x;
                        let mut my = y;
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.overcharge_timer = m.statuses.overcharge_timer.max(oc_dur);
                            m.statuses.overcharge_max_bonus = m.statuses.overcharge_max_bonus.max(max_bonus);
                            m.statuses.mana_font_cd = m.statuses.mana_font_cd.max(8.5);
                            let cap = m.max_mana();
                            m.mana = (m.mana + 22.0).min(cap);
                            mx = m.x;
                            my = m.y;
                        }
                        self.push_popup(mx, my - 44.0, "OVERCHARGE!", [0.45, 0.92, 1.0], 1.12);
                        for k in 0..10 {
                            let a = (k as f32) * std::f32::consts::TAU / 10.0;
                            self.fields.spawn_particle(
                                mx + a.cos() * 14.0,
                                my + a.sin() * 14.0,
                                a.cos() * 65.0,
                                a.sin() * 65.0 - 30.0,
                                0.55,
                                ParticleKind::Spark,
                                owner as i8,
                            );
                        }
                    } else if allow_leyline_spawn && seg.delivery != Some(Rune::Zone) {
                        let life = (5.5 * (1.0 + 0.30 * seg.duration_count as f32)).min(10.0);
                        let lx = x.clamp(40.0, WORLD_W - 40.0);
                        let ly = y.clamp(40.0, WORLD_H - 40.0);
                        self.zones.push(SpellZone {
                            owner,
                            x: lx,
                            y: ly,
                            radius: 90.0 * seg.aoe_mult(),
                            life,
                            max_life: life,
                            tick_timer: 0.25,
                            segment: seg.clone(),
                            tail_segments: Vec::new(),
                            color: [0.45, 0.92, 1.0],
                            cast_seq: self.active_cast_seq,
                            is_leyline: true,
                            is_barrier: false,
                            barrier_hp: 0.0,
                            barrier_max_hp: 0.0,
                            tier: ef_tier,
                            dispel_resist: ef_tier >= 3,
                        });
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.mana_font_cd = m.statuses.mana_font_cd.max(8.5);
                        }
                        self.push_popup(lx, ly - 46.0, "LEY-LINE!", [0.45, 0.92, 1.0], 1.10);
                    }
                }
                Rune::Gather => {
                    let g_rad = (if seg.aoe_count > 0 { 320.0 } else { 220.0 }) * ef_scl;
                    let g_rad2 = g_rad * g_rad;
                    let (cx, cy) = if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                        self.mages.get(owner).map(|m| (m.x, m.y)).unwrap_or((x, y))
                    } else {
                        (x, y)
                    };
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 0, x0: cx, y0: cy, x1: cx, y1: cy, radius: g_rad * 0.72,
                        color: [0.36, 0.92, 1.0], life: 0.32, max_life: 0.32,
                    });
                    let mut gathered = 0usize;
                    for pi in 0..self.fields.px.len() {
                        if !matches!(
                            self.fields.pkind[pi],
                            ParticleKind::Water | ParticleKind::Acid | ParticleKind::Lava | ParticleKind::Oil
                            | ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::IceShard | ParticleKind::Debris
                        ) {
                            continue;
                        }
                        let pdx = cx - self.fields.px[pi];
                        let pdy = cy - self.fields.py[pi];
                        let d2 = pdx * pdx + pdy * pdy;
                        if d2 <= g_rad2 {
                            let d = d2.sqrt().max(1.0);
                            self.fields.pvx[pi] = (pdx / d) * 290.0 - (pdy / d) * 120.0;
                            self.fields.pvy[pi] = (pdy / d) * 290.0 + (pdx / d) * 120.0 - 40.0;
                            self.fields.plife[pi] = (self.fields.plife[pi] + 5.0).min(18.0);
                            self.fields.powner[pi] = owner as i8;
                            gathered += 1;
                        }
                    }
                    let mut chunks_lifted = 0usize;
                    let max_lift = 3 + ((ef_tier - 1) as usize) * 2;
                    for b in &mut self.boulders {
                        if chunks_lifted >= max_lift {
                            break;
                        }
                        let bdx = cx - b.x;
                        let bdy = (cy - 36.0) - b.y;
                        let d2 = bdx * bdx + bdy * bdy;
                        if d2 <= g_rad2 {
                            let d = d2.sqrt().max(1.0);
                            b.vx = (bdx / d) * 280.0;
                            b.vy = (bdy / d) * 280.0 - 110.0;
                            b.owner = owner;
                            b.on_ground_time = 0.0;
                            b.life = b.life.max(6.0);
                            chunks_lifted += 1;
                            gathered += 3;
                        }
                    }
                    if gathered < 4 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                        let mut rip_deb = Vec::new();
                        let rip_y = (cy + 36.0).min(WORLD_H - 40.0);
                        let rip_mat = self.terrain.get_world(cx, rip_y);
                        let destroyed = self.terrain.carve_crater(cx, rip_y, 34.0, 75, &mut rip_deb);
                        if destroyed > 0 {
                            let mat = if rip_mat.is_solid() && rip_mat != Material::Bedrock {
                                rip_mat
                            } else {
                                Material::Stone
                            };
                            self.boulders.push(crate::sim::TerrainChunk {
                                x: cx,
                                y: cy - 28.0,
                                vx: 0.0,
                                vy: -140.0,
                                half_w: 18.0,
                                half_h: 13.0,
                                radius: 17.0,
                                mass: 2.1,
                                material: mat,
                                angle: 0.0,
                                ang_vel: 3.2,
                                hp: 85.0,
                                max_hp: 85.0,
                                life: 7.0,
                                on_ground_time: 0.0,
                                owner,
                                is_magma: false,
                                is_ice: mat == Material::Ice,
                                is_hurled: false,
                                portal_tp_cd: 0.0,
                                tier: ef_tier,
                            });
                            for k in 0..8 {
                                let a = (k as f32) * std::f32::consts::TAU / 8.0;
                                self.fields.spawn_particle(
                                    cx + a.cos() * 20.0, cy + a.sin() * 20.0,
                                    -a.cos() * 140.0, -a.sin() * 140.0 - 50.0,
                                    5.0, ParticleKind::Debris, owner as i8,
                                );
                            }
                        }
                    }
                }
                Rune::Hurl => {
                    let h_rad2 = (240.0 * seg.aoe_mult() * ef_scl).powi(2);
                    let (cx, cy, aim_x, aim_y) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let base = if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                                (m.x, m.y)
                            } else {
                                (x, y)
                            };
                            (base.0, base.1, m.aim_x, m.aim_y)
                        })
                        .unwrap_or((x, y, x + dx * 240.0, y + dy * 240.0));
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 1, x0: cx, y0: cy, x1: aim_x, y1: aim_y, radius: 92.0,
                        color: [1.0, 0.76, 0.28], life: 0.28, max_life: 0.28,
                    });
                    let h_spd = (940.0 * seg.speed_mult() * (1.0 + 0.12 * ((ef_tier - 1) as f32))).clamp(820.0, 1380.0);
                    for pi in 0..self.fields.px.len() {
                        if !matches!(
                            self.fields.pkind[pi],
                            ParticleKind::Water | ParticleKind::Acid | ParticleKind::Lava | ParticleKind::Oil
                            | ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::IceShard | ParticleKind::Debris
                        ) {
                            continue;
                        }
                        let px = self.fields.px[pi];
                        let py = self.fields.py[pi];
                        if (px - cx).powi(2) + (py - cy).powi(2) <= h_rad2 {
                            let tdx = aim_x - px;
                            let tdy = aim_y - py;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            self.fields.pvx[pi] = (tdx / td) * h_spd;
                            self.fields.pvy[pi] = (tdy / td) * h_spd;
                            self.fields.powner[pi] = owner as i8;
                            self.fields.plife[pi] = self.fields.plife[pi].max(4.0);
                        }
                    }
                    for b in &mut self.boulders {
                        if (b.x - cx).powi(2) + (b.y - cy).powi(2) <= h_rad2 {
                            let tdx = aim_x - b.x;
                            let tdy = aim_y - b.y;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            let b_spd = 860.0 * (1.0 + 0.14 * ((ef_tier - 1) as f32));
                            b.vx = (tdx / td) * b_spd;
                            b.vy = (tdy / td) * b_spd - 40.0;
                            b.tier = b.tier.max(ef_tier);
                            b.owner = owner;
                            b.is_hurled = true;
                            b.on_ground_time = 0.0;
                            b.life = b.life.max(5.5);
                        }
                    }
                }
                Rune::Transmute => {
                    let t_rad = 180.0 * seg.aoe_mult() * ef_scl;
                    let t_rad2 = t_rad * t_rad;
                    let (cx, cy) = if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                        self.mages.get(owner).map(|m| (m.x, m.y)).unwrap_or((x, y))
                    } else {
                        (x, y)
                    };
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 2, x0: cx, y0: cy, x1: cx, y1: cy, radius: t_rad,
                        color: [0.76, 0.38, 1.0], life: 0.34, max_life: 0.34,
                    });
                    let (fx, fy) = ElementalFields::field_coords(cx, cy);
                    let fidx = fy * FIELD_W + fx;
                    let fire_nearby = seg.effects.contains(&Rune::Fire)
                        || self.fields.fire_density[fidx] > 0
                        || self.fields.lava_density[fidx] > 0;
                    let mut debris_to_chunk = 0usize;
                    let mut chunk_pos = (cx, cy);
                    for pi in 0..self.fields.px.len() {
                        let px = self.fields.px[pi];
                        let py = self.fields.py[pi];
                        if (px - cx).powi(2) + (py - cy).powi(2) > t_rad2 {
                            continue;
                        }
                        match self.fields.pkind[pi] {
                            ParticleKind::Water => {
                                if fire_nearby {
                                    self.fields.pkind[pi] = ParticleKind::Steam;
                                    self.fields.pvy[pi] = -180.0;
                                    self.fields.plife[pi] = 2.8;
                                } else {
                                    self.fields.pkind[pi] = ParticleKind::IceShard;
                                    self.fields.plife[pi] = 3.2;
                                }
                                self.fields.powner[pi] = owner as i8;
                            }
                            ParticleKind::IceShard => {
                                self.fields.pkind[pi] = ParticleKind::Water;
                                self.fields.plife[pi] = 12.0;
                                self.fields.powner[pi] = owner as i8;
                            }
                            ParticleKind::Fire => {
                                self.fields.pkind[pi] = ParticleKind::BlueFire;
                                self.fields.plife[pi] = 2.6;
                                self.fields.powner[pi] = owner as i8;
                            }
                            ParticleKind::Debris => {
                                if fire_nearby {
                                    self.fields.pkind[pi] = ParticleKind::Lava;
                                    self.fields.plife[pi] = 11.0;
                                } else {
                                    debris_to_chunk += 1;
                                    chunk_pos = (px, py);
                                    self.fields.plife[pi] = 0.0;
                                }
                                self.fields.powner[pi] = owner as i8;
                            }
                            ParticleKind::Acid => {
                                self.fields.pvx[pi] += (px - cx) * 1.4;
                                self.fields.pvy[pi] -= 110.0;
                                self.fields.plife[pi] = 10.0;
                                self.fields.powner[pi] = owner as i8;
                            }
                            ParticleKind::Oil => {
                                if fire_nearby {
                                    self.fields.pkind[pi] = ParticleKind::Fire;
                                    self.fields.pvy[pi] = -165.0;
                                    self.fields.plife[pi] = 1.4;
                                } else {
                                    self.fields.pkind[pi] = ParticleKind::Acid;
                                    self.fields.plife[pi] = 10.0;
                                }
                                self.fields.powner[pi] = owner as i8;
                            }
                            _ => {}
                        }
                    }
                    for b in &mut self.boulders {
                        if (b.x - cx).powi(2) + (b.y - cy).powi(2) <= t_rad2 {
                            if b.material == Material::Ice || b.is_ice {
                                b.hp = 0.0;
                                for k in 0..16 {
                                    let a = (k as f32) * std::f32::consts::TAU / 16.0;
                                    self.fields.spawn_particle(
                                        b.x, b.y, a.cos() * 140.0, a.sin() * 120.0,
                                        12.0, ParticleKind::Water, owner as i8,
                                    );
                                }
                            } else if fire_nearby && matches!(b.material, Material::Stone | Material::Soil) {
                                b.is_magma = true;
                                b.owner = owner;
                            }
                        }
                    }
                    if debris_to_chunk >= 3 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                        self.boulders.push(crate::sim::TerrainChunk {
                            x: chunk_pos.0,
                            y: chunk_pos.1,
                            vx: dx * 280.0,
                            vy: dy * 280.0 - 60.0,
                            half_w: 19.0,
                            half_h: 14.0,
                            radius: 19.0,
                            mass: 2.3,
                            material: Material::Stone,
                            angle: 0.0,
                            ang_vel: 3.5,
                            hp: 85.0,
                            max_hp: 85.0,
                            life: 6.5,
                            on_ground_time: 0.0,
                            owner,
                            is_magma: fire_nearby,
                            is_ice: false,
                            is_hurled: true,
                            portal_tp_cd: 0.0,
                            tier: ef_tier,
                        });
                    }
                }
                Rune::Redirect => {
                    let r_rad2 = (250.0 * seg.aoe_mult() * ef_scl).powi(2);
                    let redir_mult = match ef_tier { 1 => 1.20, 2 => 1.35, 3 => 1.50, _ => 1.70 };
                    let (cx, cy, aim_x, aim_y) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let base = if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                                (m.x, m.y)
                            } else {
                                (x, y)
                            };
                            (base.0, base.1, m.aim_x, m.aim_y)
                        })
                        .unwrap_or((x, y, x + dx * 250.0, y + dy * 250.0));
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 3, x0: cx, y0: cy, x1: aim_x, y1: aim_y, radius: 120.0,
                        color: [0.32, 0.96, 0.84], life: 0.30, max_life: 0.30,
                    });
                    for p in &mut self.projectiles {
                        if (p.x - cx).powi(2) + (p.y - cy).powi(2) <= r_rad2 {
                            let spd = ((p.vx * p.vx + p.vy * p.vy).sqrt().max(440.0)) * redir_mult;
                            let tdx = aim_x - p.x;
                            let tdy = aim_y - p.y;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            p.vx = (tdx / td) * spd;
                            p.vy = (tdy / td) * spd;
                            p.owner = owner;
                            p.tier = p.tier.max(ef_tier);
                        }
                    }
                    for b in &mut self.boulders {
                        if (b.x - cx).powi(2) + (b.y - cy).powi(2) <= r_rad2 {
                            let spd = ((b.vx * b.vx + b.vy * b.vy).sqrt().max(520.0)) * 1.20;
                            let tdx = aim_x - b.x;
                            let tdy = aim_y - b.y;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            b.vx = (tdx / td) * spd;
                            b.vy = (tdy / td) * spd;
                            b.owner = owner;
                            b.is_hurled = true;
                        }
                    }
                    for pi in 0..self.fields.px.len() {
                        let px = self.fields.px[pi];
                        let py = self.fields.py[pi];
                        if (px - cx).powi(2) + (py - cy).powi(2) <= r_rad2 {
                            let spd = ((self.fields.pvx[pi].powi(2) + self.fields.pvy[pi].powi(2)).sqrt().max(540.0)) * 1.20;
                            let tdx = aim_x - px;
                            let tdy = aim_y - py;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            self.fields.pvx[pi] = (tdx / td) * spd;
                            self.fields.pvy[pi] = (tdy / td) * spd;
                            self.fields.powner[pi] = owner as i8;
                        }
                    }
                }
                Rune::Oil => {
                    let o_cnt: usize = match ef_tier { 1 => 38, 2 => 50, 3 => 62, _ => 74 };
                    for k in 0..o_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (o_cnt as f32);
                        let spd = (60.0 + (k % 5) as f32 * 28.0) * ef_scl;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 80.0,
                            a.sin() * spd + dy * 65.0,
                            14.0 * dur,
                            ParticleKind::Oil,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.oiled = m.statuses.oiled.max(4.5 * dur);
                            }
                        }
                    }
                }
                Rune::Smoke => {
                    let s_cnt: usize = match ef_tier { 1 => 36, 2 => 48, 3 => 60, _ => 72 };
                    for k in 0..s_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (s_cnt as f32);
                        let spd = (45.0 + (k % 4) as f32 * 26.0) * ef_scl;
                        self.fields.spawn_particle(
                            x + a.cos() * 14.0,
                            y + a.sin() * 14.0,
                            a.cos() * spd + dx * 40.0,
                            a.sin() * spd * 0.65 - 24.0,
                            5.5 * dur,
                            ParticleKind::Smoke,
                            owner as i8,
                        );
                    }
                }
                Rune::Magnet => {
                    let targets = self.targets_in_radius(x, y, e_rad * 1.15, owner, direct_target);
                    let life = (3.5 + 0.6 * ((ef_tier - 1) as f32)) * dur;
                    if let Some(&tid) = targets.first() {
                        let (mx, my) = if let Some(t) = self.mages.get_mut(tid) {
                            t.statuses.magnetized_timer = t.statuses.magnetized_timer.max(life);
                            (t.x, t.y)
                        } else {
                            (x, y)
                        };
                        self.magnets.push(MagnetPoint {
                            owner,
                            x: mx,
                            y: my,
                            life,
                            max_life: life,
                            tier: ef_tier,
                        });
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 10.0 * e_dmg);
                        self.push_popup(mx, my - 42.0, "MAGNETIZED!", [0.52, 0.78, 1.0], 1.12);
                    } else {
                        self.magnets.push(MagnetPoint {
                            owner,
                            x,
                            y,
                            life,
                            max_life: life,
                            tier: ef_tier,
                        });
                    }
                    // Immediately yank nearby metal chunks within 260 px!
                    let (mx, my) = (x, y);
                    for b in &mut self.boulders {
                        if b.material == Material::Metal {
                            let mdx = mx - b.x;
                            let mdy = my - b.y;
                            let d2 = mdx * mdx + mdy * mdy;
                            if d2 > 4.0 && d2 <= 260.0 * 260.0 {
                                let d = d2.sqrt();
                                b.vx += (mdx / d) * 320.0;
                                b.vy += (mdy / d) * 320.0 - 40.0;
                                b.on_ground_time = 0.0;
                                b.owner = owner;
                            }
                        }
                    }
                }
                Rune::Quake => {
                    let surf_y = self.find_surface_y_near(x, y).unwrap_or(y.clamp(40.0, WORLD_H - 40.0));
                    let max_travel = (340.0 * seg.aoe_mult().min(1.4) * ef_scl).clamp(300.0, 680.0);
                    for dir_s in [-1.0_f32, 1.0_f32] {
                        self.quake_waves.push(QuakeWave {
                            owner,
                            x,
                            y: surf_y,
                            dir: dir_s,
                            remaining: max_travel,
                            step_acc: 0.0,
                            hit_mask: 0,
                            power: e_dmg,
                            segment: seg.clone(),
                            cast_seq: self.active_cast_seq,
                            tier: ef_tier,
                        });
                    }
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 5, x0: x, y0: surf_y, x1: x, y1: surf_y, radius: max_travel,
                        color: [0.85, 0.62, 0.34], life: 0.35, max_life: 0.35,
                    });
                    self.add_shake(7.5);
                }
                Rune::FrostSpike => {
                    self.fields.add_heat(x, y, rad.max(85.0), -65.0);
                    self.freeze_and_cool_fluids_in_radius(x, y, (rad * 1.45).max(90.0));
                    let mat = if seg.effects.contains(&Rune::Earth) {
                        Material::Stone
                    } else {
                        Material::Ice
                    };
                    let surf_y = self.find_surface_y_near(x, y).unwrap_or(y.clamp(80.0, WORLD_H - 24.0));
                    let spike_cnt = (if seg.aoe_count > 0 || seg.split_count > 0 { 4 } else { 3 }) + (ef_tier - 1) as usize;
                    for k in 0..spike_cnt {
                        let off = ((k as f32) - (spike_cnt as f32 - 1.0) * 0.5) * 26.0;
                        let sx = (x + off).clamp(24.0, WORLD_W - 24.0);
                        // Build physical tapered crystal/rock spire rising ~44 px above surf_y!
                        for step_h in 0..11 {
                            let sy_w = surf_y - (step_h as f32) * CELL_SIZE;
                            if sy_w < 24.0 {
                                break;
                            }
                            let half_cells = if step_h < 3 { 2isize } else if step_h < 7 { 1isize } else { 0isize };
                            let cgx = (sx / CELL_SIZE) as isize;
                            let cgy = (sy_w / CELL_SIZE) as usize;
                            for dx_c in -half_cells..=half_cells {
                                let gx = (cgx + dx_c).clamp(0, crate::sim::GRID_W as isize - 1) as usize;
                                if cgy < crate::sim::GRID_H && self.terrain.get(gx, cgy) == Material::Empty {
                                    self.terrain.set(gx, cgy, mat);
                                }
                            }
                        }
                        if mat == Material::Ice {
                            self.fields.spawn_particle(
                                sx, surf_y - 24.0, off * 1.8, -140.0, 1.4, ParticleKind::IceShard, owner as i8,
                            );
                        }
                    }
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 6, x0: x, y0: surf_y, x1: x, y1: surf_y - 44.0, radius: spike_cnt as f32 * 16.0,
                        color: if mat == Material::Ice { [0.58, 0.94, 1.0] } else { [0.76, 0.62, 0.44] },
                        life: 0.36, max_life: 0.36,
                    });
                    // Direct emergence hit against nearby enemies
                    let mut spike_hits = Vec::new();
                    for m in &self.mages {
                        if !m.alive || m.id == owner {
                            continue;
                        }
                        if (m.x - x).abs() <= 54.0 + MAGE_RADIUS && m.y >= surf_y - 68.0 && m.y <= surf_y + 24.0 {
                            spike_hits.push(m.id);
                        }
                    }
                    for tid in spike_hits {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 26.0 * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                            m.vy = -260.0 * kb;
                            m.last_knockback_time = self.time;
                            if mat == Material::Ice && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.chilled = m.statuses.chilled.max(2.5 * dur);
                            }
                        }
                    }
                }
                Rune::Dispel => {
                    let dr = 120.0 * seg.aoe_mult() * ef_scl;
                    let dr2 = dr * dr;
                    self.zones.retain_mut(|z| {
                        if z.owner == owner || (z.x - x).powi(2) + (z.y - y).powi(2) > (dr + z.radius * 0.5).powi(2) {
                            return true;
                        }
                        if ef_tier == 1 && z.dispel_resist {
                            z.dispel_resist = false;
                            z.life *= 0.40;
                            return z.life > 0.05;
                        }
                        false
                    });
                    self.gravity_wells.retain(|g| g.owner == owner || (g.x - x).powi(2) + (g.y - y).powi(2) > dr2);
                    self.stasis_fields.retain(|s| s.owner == owner || (s.x - x).powi(2) + (s.y - y).powi(2) > dr2);
                    self.prisms.retain(|p| p.owner == owner || (p.x - x).powi(2) + (p.y - y).powi(2) > dr2);
                    self.decoys.retain(|d| d.owner == owner || (d.x - x).powi(2) + (d.y - y).powi(2) > dr2);
                    self.levitators.retain(|l| l.owner == owner || (l.x - x).powi(2) + (l.y - y).powi(2) > dr2);
                    self.obelisks.retain(|o| o.owner == owner || (o.x - x).powi(2) + (o.y - y).powi(2) > dr2);
                    self.astral_echoes.retain(|e| e.owner == owner || (e.x - x).powi(2) + (e.y - y).powi(2) > dr2);
                    self.portals.retain(|p| p.owner == owner || ((p.ax - x).powi(2) + (p.ay - y).powi(2) > dr2 && (p.bx - x).powi(2) + (p.by - y).powi(2) > dr2));
                    self.domains.retain(|d| d.owner == owner || (d.x - x).powi(2) + (d.y - y).powi(2) > (dr + d.radius * 0.5).powi(2));
                    self.black_holes.retain(|b| b.owner == owner || (b.x - x).powi(2) + (b.y - y).powi(2) > dr2);
                    self.maelstroms.retain(|ms| ms.owner == owner || (ms.x - x).powi(2) + (ms.y - y).powi(2) > dr2);
                    for g in &mut self.golems {
                        if g.owner != owner && (g.x - x).powi(2) + (g.y - y).powi(2) <= dr2 {
                            g.hp = (g.hp - 55.0 * pwr).max(0.0);
                        }
                    }
                    self.projectiles.retain(|p| {
                        p.owner == owner
                            || !matches!(p.kind, ProjectileKind::RuneTrap | ProjectileKind::Orbit | ProjectileKind::Tether)
                            || (p.x - x).powi(2) + (p.y - y).powi(2) > dr2
                    });
                    self.tethers.retain(|t| {
                        if t.owner == owner {
                            return true;
                        }
                        let ax = self.mages.get(t.owner).map(|m| m.x).unwrap_or(t.wall_x);
                        let ay = self.mages.get(t.owner).map(|m| m.y).unwrap_or(t.wall_y);
                        (ax - x).powi(2) + (ay - y).powi(2) > dr2
                    });
                    for tid in self.targets_in_radius(x, y, dr, owner, direct_target) {
                        let mut had_buff = false;
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.shield_hp > 0.0 || m.statuses.reflect_timer > 0.0 || m.statuses.overcharge_timer > 0.0 {
                                hit_defense = true;
                                had_buff = true;
                            }
                            m.statuses.shield_hp = (m.statuses.shield_hp - 70.0 * pwr * ef_pwr).max(0.0);
                            if m.statuses.shield_hp <= 0.0 {
                                m.statuses.shield_timer = 0.0;
                                m.shield_tier = 0;
                                if ef_tier >= 3 {
                                    m.statuses.shield_lockout = m.statuses.shield_lockout.max(2.0);
                                }
                            }
                            m.statuses.overcharge_timer = 0.0;
                            m.statuses.overcharge_max_bonus = 0.0;
                            if ef_tier >= 2 {
                                m.statuses.reflect_timer = 0.0;
                                m.statuses.chrono_haste_timer = 0.0;
                            }
                            if ef_tier >= 4 {
                                m.statuses.spirit_walk_timer = 0.0;
                                m.statuses.devour_timer = 0.0;
                                m.statuses.cleanse_immunity = 0.0;
                            }
                        }
                        if ef_tier >= 4 && had_buff {
                            total_elem_dmg += self.apply_damage(tid, Some(owner), 18.0 * pwr);
                        }
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.dispel_cd = m.statuses.dispel_cd.max(4.5);
                    }
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 7, x0: x, y0: y, x1: x, y1: y, radius: dr,
                        color: [0.98, 0.92, 0.55], life: 0.30, max_life: 0.30,
                    });
                    self.push_popup(x, y - 34.0, "DISPEL!", [0.98, 0.92, 0.55], 1.12);
                }
                Rune::Stasis => {
                    if allow_leyline_spawn && seg.delivery != Some(Rune::Zone) {
                        let life = 3.0 * dur;
                        self.stasis_fields.push(StasisField {
                            owner,
                            x: x.clamp(40.0, WORLD_W - 40.0),
                            y: y.clamp(40.0, WORLD_H - 40.0),
                            radius: 120.0 * seg.aoe_mult() * ef_scl,
                            life: life * (1.0 + 0.15 * ((ef_tier - 1) as f32)),
                            max_life: life * (1.0 + 0.15 * ((ef_tier - 1) as f32)),
                            tier: ef_tier,
                        });
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.stasis_cd = m.statuses.stasis_cd.max(6.0);
                    }
                }
                Rune::Jinx => {
                    for tid in self.targets_in_radius(x, y, e_rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 6.0 * e_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            m.rune_buf.clear();
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.jinx_timer = m.statuses.jinx_timer.max((0.70 + 0.25 * ((ef_tier - 1) as f32)) * dur);
                                if ef_tier >= 3 {
                                    m.statuses.mana_regen_slow = m.statuses.mana_regen_slow.max(2.5 * dur);
                                }
                                if ef_tier >= 4 {
                                    m.mana = (m.mana - 22.0).max(0.0);
                                }
                            }
                        }
                        self.push_popup(x, y - 40.0, "JINX!", [0.88, 0.30, 0.92], 1.12);
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.jinx_cd = m.statuses.jinx_cd.max(4.0);
                    }
                }
                Rune::Decoy => {
                    self.decoys.retain(|d| d.owner != owner);
                    if let Some(m) = self.mages.get(owner) {
                        let away = if m.vx.abs() > 20.0 {
                            -m.vx.signum()
                        } else {
                            let adx = m.aim_x - m.x;
                            if adx >= 0.0 { -1.0 } else { 1.0 }
                        };
                        let life = 3.0 * dur;
                        self.decoys.push(DecoyIllusion {
                            owner,
                            team: m.team,
                            x: m.x,
                            y: m.y,
                            vx: away * 260.0,
                            vy: -90.0,
                            facing: away,
                            hp: ef_tier as f32,
                            life: life * (1.0 + 0.20 * ((ef_tier - 1) as f32)),
                            max_life: life * (1.0 + 0.20 * ((ef_tier - 1) as f32)),
                            max_mana: m.max_mana(),
                            grounded: m.grounded,
                            color: m.color,
                            tier: ef_tier,
                            hits_left: if ef_tier >= 4 { 3 } else if ef_tier >= 2 { 2 } else { 1 },
                        });
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.decoy_cd = m.statuses.decoy_cd.max(6.5);
                    }
                }
                Rune::Anchor => {
                    if let Some(pos) = self.anchors.iter().position(|a| a.owner == owner) {
                        let mark = self.anchors.swap_remove(pos);
                        if let Some(m) = self.mages.get_mut(owner) {
                            let ox = m.x;
                            let oy = m.y;
                            let facing = if m.aim_angle.cos() >= 0.0 { 1.0 } else { -1.0 };
                            let col = m.color;
                            let safe_max_y = self.terrain.playable_max_y().max(BORDER_MARGIN + 16.0);
                            m.x = mark.x.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                            m.y = mark.y.clamp(BORDER_MARGIN, safe_max_y);
                            m.vx = 0.0;
                            m.vy = m.vy.min(0.0);
                            let a_tier = mark.tier.max(ef_tier);
                            m.statuses.dodge_timer = m.statuses.dodge_timer.max(0.15 + 0.08 * ((a_tier - 1) as f32));
                            if a_tier >= 3 {
                                m.hp = (m.hp + 20.0 * ((a_tier - 2) as f32)).min(m.max_hp());
                            }
                            m.statuses.anchor_cd = m.statuses.anchor_cd.max(6.0);
                            if (mark.x - ox).hypot(mark.y - oy) >= 24.0 {
                                self.push_vfx(crate::sim::VisualEvent::WarpAfterimage {
                                    x: ox,
                                    y: oy,
                                    to_x: mark.x,
                                    to_y: mark.y,
                                    facing,
                                    color: col,
                                    life: 0.40,
                                    max_life: 0.40,
                                });
                            }
                            self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                                x: mark.x, y: mark.y, radius: 48.0, color: [0.38, 0.96, 0.82], life: 0.34, max_life: 0.34,
                            });
                            self.push_popup(mark.x, mark.y - 42.0, "ANCHOR!", [0.38, 0.96, 0.82], 1.15);
                        }
                    } else if let Some(m) = self.mages.get(owner) {
                        let life = 6.5 * dur;
                        self.anchors.push(AnchorMark {
                            owner,
                            x: m.x,
                            y: m.y,
                            life: life * (1.0 + 0.25 * ((ef_tier - 1) as f32)),
                            max_life: life * (1.0 + 0.25 * ((ef_tier - 1) as f32)),
                            tier: ef_tier,
                        });
                        self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                            x: m.x, y: m.y, radius: 34.0, color: [0.38, 0.96, 0.82], life: 0.28, max_life: 0.28,
                        });
                    }
                }
                Rune::Levitator => {
                    if allow_leyline_spawn && seg.delivery != Some(Rune::Zone) {
                        let (cx, cy) = self
                            .mages
                            .get(owner)
                            .map(|m| {
                                if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                                    (m.aim_x, m.aim_y)
                                } else {
                                    (x, y)
                                }
                            })
                            .unwrap_or((x, y));
                        let life = 2.6 * dur;
                        self.levitators.push(LevitatorZone {
                            owner,
                            x: cx.clamp(40.0, WORLD_W - 40.0),
                            y: cy.clamp(40.0, WORLD_H - 40.0),
                            radius: 170.0 * seg.aoe_mult() * ef_scl,
                            life: life * (1.0 + 0.20 * ((ef_tier - 1) as f32)),
                            max_life: life * (1.0 + 0.20 * ((ef_tier - 1) as f32)),
                            tier: ef_tier,
                        });
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.levitator_cd = m.statuses.levitator_cd.max(3.5);
                    }
                }
                Rune::Pulverize => {
                    let p_rad = 160.0 * seg.aoe_mult() * ef_scl;
                    let p_rad2 = p_rad * p_rad;
                    let (cx, cy, aim_x, aim_y) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let base = if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                                (m.x, m.y)
                            } else {
                                (x, y)
                            };
                            (base.0, base.1, m.aim_x, m.aim_y)
                        })
                        .unwrap_or((x, y, x + dx * 200.0, y + dy * 200.0));
                    // 1) Try shattering nearest enemy TerrainChunk (falling back to any chunk) within p_rad into 18 high-speed Debris!
                    let mut best_bi = None;
                    let mut best_d2 = p_rad2;
                    for (bi, b) in self.boulders.iter().enumerate() {
                        if b.owner == owner {
                            continue;
                        }
                        let d2 = (b.x - cx).powi(2) + (b.y - cy).powi(2);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            best_bi = Some(bi);
                        }
                    }
                    if best_bi.is_none() {
                        for (bi, b) in self.boulders.iter().enumerate() {
                            let d2 = (b.x - cx).powi(2) + (b.y - cy).powi(2);
                            if d2 <= best_d2 {
                                best_d2 = d2;
                                best_bi = Some(bi);
                            }
                        }
                    }
                    if let Some(bi) = best_bi {
                        let bx = self.boulders[bi].x;
                        let by = self.boulders[bi].y;
                        self.remove_boulder_swap(bi);
                        let tdx = aim_x - bx;
                        let tdy = aim_y - by;
                        let base_ang = tdy.atan2(tdx);
                        for k in 0..18 {
                            let off = ((k as f32) - 8.5) * 0.042;
                            let ang = base_ang + off;
                            let spd = 640.0 + (k % 3) as f32 * 85.0;
                            self.fields.spawn_particle(
                                bx,
                                by,
                                ang.cos() * spd,
                                ang.sin() * spd,
                                2.4,
                                ParticleKind::Debris,
                                owner as i8,
                            );
                        }
                        self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                            kind: 8, x0: bx, y0: by, x1: aim_x, y1: aim_y, radius: 75.0,
                            color: [0.94, 0.66, 0.42], life: 0.28, max_life: 0.28,
                        });
                    } else if self.boulders.len() < crate::sim::MAX_CHUNKS {
                        // 2) Compress >= 15 fluid/debris particles into a solid thrown TerrainChunk!
                        let mut matches = Vec::new();
                        let mut counts = [0u32; 5]; // [Water, IceShard, Acid, Lava, Debris/Oil]
                        let mut sum_x = 0.0_f32;
                        let mut sum_y = 0.0_f32;
                        for pi in 0..self.fields.px.len() {
                            let k = self.fields.pkind[pi];
                            let slot = match k {
                                ParticleKind::Water => 0,
                                ParticleKind::IceShard => 1,
                                ParticleKind::Acid => 2,
                                ParticleKind::Lava => 3,
                                ParticleKind::Debris | ParticleKind::Oil => 4,
                                _ => continue,
                            };
                            let px = self.fields.px[pi];
                            let py = self.fields.py[pi];
                            if (px - cx).powi(2) + (py - cy).powi(2) <= p_rad2 {
                                counts[slot] += 1;
                                sum_x += px;
                                sum_y += py;
                                if matches.len() < 36 {
                                    matches.push(pi);
                                }
                            }
                        }
                        let total_m: u32 = counts.iter().sum();
                        if total_m >= 15 {
                            let cx_m = sum_x / (total_m as f32);
                            let cy_m = sum_y / (total_m as f32);
                            for &ri in matches.iter().rev() {
                                self.fields.swap_remove_particle_pub(ri);
                            }
                            let dom = counts.iter().enumerate().max_by_key(|&(_, c)| c).map(|(i, _)| i).unwrap_or(4);
                            let (mat, is_magma, is_ice) = match dom {
                                0 | 1 => (Material::Ice, false, true),
                                2 => (Material::CorrodedStone, false, false),
                                3 => (Material::Stone, true, false),
                                _ => (Material::Stone, false, false),
                            };
                            let tdx = aim_x - cx_m;
                            let tdy = aim_y - cy_m;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            let spd = 620.0 * seg.speed_mult();
                            self.boulders.push(TerrainChunk {
                                x: cx_m,
                                y: cy_m,
                                vx: (tdx / td) * spd,
                                vy: (tdy / td) * spd - 60.0,
                                half_w: 19.0,
                                half_h: 15.0,
                                radius: 19.0,
                                mass: 2.2 * pwr,
                                material: mat,
                                angle: 0.0,
                                ang_vel: 4.5,
                                hp: 90.0 * pwr,
                                max_hp: 90.0 * pwr,
                                life: 6.0,
                                on_ground_time: 0.0,
                                owner,
                                is_magma,
                                is_ice,
                                is_hurled: true,
                                portal_tp_cd: 0.0,
                                tier: ef_tier,
                            });
                            self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                                kind: 8, x0: cx_m, y0: cy_m, x1: aim_x, y1: aim_y, radius: 64.0,
                                color: [0.65, 0.90, 1.0], life: 0.28, max_life: 0.28,
                            });
                        }
                    }
                }
                Rune::Multiply => {
                    let m_rad2 = (150.0 * seg.aoe_mult()).powi(2);
                    let (cx, cy) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            if seg.delivery == Some(Rune::SelfCast) && !seg.warp_origin {
                                (m.x, m.y)
                            } else {
                                (x, y)
                            }
                        })
                        .unwrap_or((x, y));
                    let orig_len = self.fields.px.len();
                    let mut spawned = 0usize;
                    for pi in 0..orig_len {
                        if spawned >= 80 {
                            break;
                        }
                        let kind = self.fields.pkind[pi];
                        if !matches!(
                            kind,
                            ParticleKind::Water
                                | ParticleKind::Acid
                                | ParticleKind::Lava
                                | ParticleKind::Oil
                                | ParticleKind::Fire
                                | ParticleKind::BlueFire
                                | ParticleKind::Smoke
                        ) {
                            continue;
                        }
                        let px = self.fields.px[pi];
                        let py = self.fields.py[pi];
                        if (px - cx).powi(2) + (py - cy).powi(2) <= m_rad2 {
                            let ang = (spawned as f32) * 2.399_963_2; // golden angle
                            let jx = ang.cos() * 7.0;
                            let jy = ang.sin() * 7.0;
                            self.fields.spawn_particle(
                                (px + jx).clamp(4.0, WORLD_W - 4.0),
                                (py + jy).clamp(4.0, WORLD_H - 4.0),
                                self.fields.pvx[pi] + ang.cos() * 38.0,
                                self.fields.pvy[pi] + ang.sin() * 38.0 - 15.0,
                                self.fields.plife[pi].max(1.5),
                                kind,
                                owner as i8,
                            );
                            spawned += 1;
                        }
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.multiply_cd = m.statuses.multiply_cd.max(4.5);
                    }
                    self.push_vfx(crate::sim::VisualEvent::ManipVfx {
                        kind: 9, x0: cx, y0: cy, x1: cx, y1: cy, radius: 150.0,
                        color: [0.42, 0.98, 0.72], life: 0.30, max_life: 0.30,
                    });
                }
                Rune::BlackHole => {
                    let (tx_bh, ty_bh) = self
                        .mages
                        .get(owner)
                        .map(|m| (m.aim_x, m.aim_y))
                        .unwrap_or((x + dir_x * 200.0, y + dir_y * 200.0));
                    self.black_holes.retain(|b| b.owner != owner);
                    let life = 2.5 * dur.min(1.4);
                    let sx = x.clamp(48.0, WORLD_W - 48.0);
                    let sy = y.clamp(48.0, self.terrain.playable_max_y() - 32.0);
                    let vx = (tx_bh - sx) / life.max(0.5);
                    let vy = (ty_bh - sy) / life.max(0.5);
                    self.black_holes.push(BlackHoleEntity {
                        owner,
                        x: sx,
                        y: sy,
                        vx: vx.clamp(-180.0, 180.0),
                        vy: vy.clamp(-180.0, 180.0),
                        target_x: tx_bh.clamp(48.0, WORLD_W - 48.0),
                        target_y: ty_bh.clamp(48.0, self.terrain.playable_max_y() - 32.0),
                        radius: 28.0 * ef_scl,
                        pull_radius: 230.0 * seg.aoe_mult().min(1.5) * ef_scl,
                        life,
                        max_life: life,
                        absorbed_mass: 0.0,
                        eat_tick: 0,
                        cast_seq: self.active_cast_seq,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.black_hole_cd = m.statuses.black_hole_cd.max(9.0);
                    }
                    self.push_popup(sx, sy - 40.0, "BLACK HOLE!", [0.58, 0.22, 1.0], 1.25);
                }
                Rune::Maelstrom => {
                    let m_dir = if dir_x.abs() > 0.05 { dir_x.signum() } else { 1.0 };
                    let surf_y = self
                        .find_surface_y_near(x, y)
                        .unwrap_or_else(|| y.min(self.terrain.playable_max_y() - 16.0));
                    self.maelstroms.retain(|ms| ms.owner != owner);
                    let life = 4.2 * dur.min(1.4);
                    let init_elem = if seg.effects.contains(&Rune::Fire) || seg.effects.contains(&Rune::Oil) {
                        1
                    } else if seg.effects.contains(&Rune::Water) || seg.effects.contains(&Rune::Lightning) {
                        2
                    } else if seg.effects.contains(&Rune::Acid) {
                        3
                    } else {
                        0
                    };
                    self.maelstroms.push(MaelstromEntity {
                        owner,
                        x: x.clamp(48.0, WORLD_W - 48.0),
                        y: surf_y,
                        dir: m_dir,
                        radius: 58.0 * seg.aoe_mult().min(1.4) * ef_scl,
                        height: 170.0 * (1.0 + 0.12 * (ef_tier - 1) as f32),
                        life,
                        max_life: life,
                        element: init_elem,
                        tick_cd: 0.25,
                        cast_seq: self.active_cast_seq,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.maelstrom_cd = m.statuses.maelstrom_cd.max(8.0);
                    }
                    self.push_popup(x, surf_y - 44.0, "MAELSTROM!", [0.36, 0.92, 0.82], 1.18);
                }
                Rune::WorldSlash => {
                    let (ox_ws, oy_ws, dx_ws, dy_ws) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let ddx = m.aim_x - m.x;
                            let ddy = m.aim_y - m.y;
                            let l = (ddx * ddx + ddy * ddy).sqrt().max(1.0);
                            (m.x, m.y, ddx / l, ddy / l)
                        })
                        .unwrap_or((x, y, dir_x, dir_y));
                    let len = match ef_tier {
                        1 => 420.0_f32,
                        2 => 480.0_f32,
                        3 => 510.0_f32,
                        _ => 540.0_f32,
                    };
                    let tele = if ef_tier >= 3 { 0.30 } else { 0.35 };
                    let x1 = (ox_ws + dx_ws * len).clamp(16.0, WORLD_W - 16.0);
                    let y1 = (oy_ws + dy_ws * len).clamp(16.0, WORLD_H - 16.0);
                    self.world_slashes.push(WorldSlashEntity {
                        owner,
                        x0: ox_ws,
                        y0: oy_ws,
                        x1,
                        y1,
                        telegraph: tele,
                        max_telegraph: tele,
                        triggered: false,
                        fade: 0.28,
                        power: e_dmg,
                        cast_seq: self.active_cast_seq,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.world_slash_cd = m.statuses.world_slash_cd.max(6.5);
                    }
                    self.push_popup(ox_ws, oy_ws - 44.0, "WORLD SLASH!", [0.92, 0.68, 1.0], 1.25);
                }
                Rune::Portal => {
                    let max_y = (self.terrain.playable_max_y() - 28.0).max(80.0);
                    let (ax, ay, bx, by) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let a_x = (m.x + dir_x * 48.0).clamp(40.0, WORLD_W - 40.0);
                            let a_y = (m.y + dir_y * 24.0).clamp(40.0, max_y);
                            let b_x = m.aim_x.clamp(40.0, WORLD_W - 40.0);
                            let b_y = m.aim_y.clamp(40.0, max_y);
                            (a_x, a_y, b_x, b_y)
                        })
                        .unwrap_or((x, y.min(max_y), (x + dir_x * 200.0).clamp(40.0, WORLD_W - 40.0), y.min(max_y)));
                    self.portals.retain(|p| p.owner != owner);
                    let life = 6.5 * dur.min(1.4) * (1.0 + 0.15 * (ef_tier - 1) as f32);
                    let p_rad = 26.0 * (1.0 + 0.12 * (ef_tier - 1) as f32);
                    self.portals.push(PortalPair {
                        owner,
                        ax,
                        ay,
                        bx,
                        by,
                        radius: p_rad,
                        life,
                        max_life: life,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.portal_cd = m.statuses.portal_cd.max(7.0);
                    }
                    self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                        x: ax, y: ay, radius: 34.0, color: [0.24, 0.88, 1.0], life: 0.30, max_life: 0.30,
                    });
                    self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                        x: bx, y: by, radius: 34.0, color: [1.0, 0.56, 0.18], life: 0.30, max_life: 0.30,
                    });
                    self.push_popup(bx, by - 36.0, "PORTAL!", [0.24, 0.88, 1.0], 1.12);
                }
                Rune::Rewind => {
                    if seg.delivery == Some(Rune::SelfCast) && direct_target == Some(owner) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            let old_x = m.x;
                            let old_y = m.y;
                            let sample = m.rewind_sample_ago(149); // 2.5s ago
                            let max_y = (self.terrain.playable_max_y() - 24.0).max(80.0);
                            let nx = sample.x.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                            let ny = sample.y.clamp(BORDER_MARGIN, max_y);
                            let lost_hp = (sample.hp - m.hp).max(0.0);
                            let hp_frac = match ef_tier {
                                1 => 0.65,
                                2 => 0.75,
                                3 => 0.80,
                                _ => 0.85,
                            };
                            let heal_amt = lost_hp * hp_frac;
                            let spent_mp = (sample.mana - m.mana).max(0.0);
                            m.x = nx;
                            m.y = ny;
                            m.vx = 0.0;
                            m.vy = 0.0;
                            if ef_tier >= 3 {
                                m.statuses.cleanse();
                            }
                            if ef_tier >= 4 && spent_mp > 0.0 {
                                let cap = m.max_mana();
                                m.mana = (m.mana + spent_mp * 0.30).min(cap);
                            }
                            m.statuses.rewind_cd = m.statuses.rewind_cd.max(8.5);
                            if heal_amt > 0.0 {
                                self.apply_heal(owner, heal_amt);
                            }
                            // Temporal knockback pulse at vanish point
                            for om in &mut self.mages {
                                if !om.alive || om.id == owner {
                                    continue;
                                }
                                let dx = om.x - old_x;
                                let dy = om.y - old_y;
                                let d2 = dx * dx + dy * dy;
                                if d2 <= 150.0 * 150.0 {
                                    let d = d2.sqrt().max(1.0);
                                    om.vx += (dx / d) * 380.0;
                                    om.vy += (dy / d) * 220.0 - 120.0;
                                    om.last_hit_by = Some(owner);
                                    om.last_knockback_time = self.time;
                                }
                            }
                            self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                                x: old_x, y: old_y, radius: 44.0, color: [1.0, 0.84, 0.28], life: 0.30, max_life: 0.30,
                            });
                            self.push_popup(nx, ny - 42.0, "REWIND!", [1.0, 0.84, 0.28], 1.18);
                        }
                    } else {
                        // Offensive Rewind (Bolt / Zone / Touch): yank enemy back 2.0s without healing them!
                        let max_y = (self.terrain.playable_max_y() - 24.0).max(80.0);
                        for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                            if let Some(tm) = self.mages.get_mut(tid) {
                                let sample = tm.rewind_sample_ago(120); // 2.0s ago
                                tm.x = sample.x.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                                tm.y = sample.y.clamp(BORDER_MARGIN, max_y);
                                tm.vx *= 0.2;
                                tm.vy = 0.0;
                                let (rx, ry) = (tm.x, tm.y);
                                self.push_popup(rx, ry - 42.0, "TIME YANK!", [1.0, 0.84, 0.28], 1.15);
                            }
                        }
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.rewind_cd = m.statuses.rewind_cd.max(8.5);
                        }
                    }
                }
                Rune::Mimic => {
                    if let Some((copied_runes, orig_cost)) = self.latest_enemy_mimic_spell(owner).map(|(r, c)| (r.to_vec(), c)) {
                        if let Ok(mut copied) = crate::runes::compile_spell(&copied_runes) {
                            let (cost_mult, mim_pwr) = match ef_tier {
                                1 => (0.65, 1.00),
                                2 => (0.55, 1.15),
                                3 => (0.45, 1.30),
                                _ => (0.40, 1.45),
                            };
                            if ef_tier >= 4 {
                                // T4 Archmage Mirror: +1 resonance tier on copied segments
                                for cseg in &mut copied.segments {
                                    cseg.delivery_tier = (cseg.delivery_tier + 1).min(crate::runes::MAX_RESONANCE_TIER);
                                    for t in &mut cseg.effect_tiers {
                                        *t = (*t + 1).min(crate::runes::MAX_RESONANCE_TIER);
                                    }
                                }
                                copied.max_resonance_tier = (copied.max_resonance_tier + 1).min(crate::runes::MAX_RESONANCE_TIER);
                            }
                            let (mx, my, dx_m, dy_m, ax_m, ay_m) = self
                                .mages
                                .get_mut(owner)
                                .map(|m| {
                                    let extra_cost = (orig_cost * cost_mult - 14.0).max(0.0);
                                    m.mana = (m.mana - extra_cost).max(0.0);
                                    m.statuses.mimic_cd = m.statuses.mimic_cd.max(6.5);
                                    let ddx = m.aim_x - m.x;
                                    let ddy = m.aim_y - m.y;
                                    let l = (ddx * ddx + ddy * ddy).sqrt().max(1.0);
                                    (m.x, m.y, ddx / l, ddy / l, m.aim_x, m.aim_y)
                                })
                                .unwrap_or((x, y, dir_x, dir_y, x + dir_x * 160.0, y + dir_y * 160.0));
                            self.execute_compiled_spell(owner, &copied, mx, my, dx_m, dy_m, ax_m, ay_m, mim_pwr);
                            self.push_popup(mx, my - 44.0, if ef_tier >= 4 { "ARCHMAGE MIRROR!" } else { "MIMIC!" }, [0.88, 0.42, 0.96], 1.18);
                        }
                    }
                }
                Rune::SpiritWalk => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        let base_sw = match ef_tier {
                            1 => 1.8,
                            2 => 2.1,
                            3 => 2.3,
                            _ => 2.5,
                        };
                        m.statuses.spirit_walk_timer = base_sw * dur.min(1.35);
                        m.statuses.spirit_walk_tier = ef_tier;
                        m.statuses.spirit_walk_cd = m.statuses.spirit_walk_cd.max(7.5);
                        let (mx, my) = (m.x, m.y);
                        self.push_popup(mx, my - 42.0, "SPIRIT WALK!", [0.68, 0.94, 1.0], 1.15);
                    }
                }
                Rune::Domain => {
                    let dom_elem = if seg.effects.contains(&Rune::Wind) {
                        1
                    } else if seg.effects.contains(&Rune::Ice) {
                        2
                    } else if seg.effects.contains(&Rune::Fire) {
                        3
                    } else if seg.effects.contains(&Rune::Lightning) {
                        4
                    } else {
                        0
                    };
                    let team = self.mages.get(owner).map(|m| m.team).unwrap_or(0);
                    let (dx_c, dy_c) = self
                        .mages
                        .get(owner)
                        .map(|m| (m.x, m.y))
                        .unwrap_or((x, y));
                    self.domains.retain(|d| d.owner != owner);
                    let life = (5.0 + if ef_tier >= 3 { 1.2 } else { 0.0 }) * dur.min(1.4);
                    let dom_rad = match ef_tier {
                        1 => 340.0,
                        2 => 390.0,
                        3 => 415.0,
                        _ => 440.0,
                    };
                    self.domains.push(DomainField {
                        owner,
                        team,
                        x: dx_c,
                        y: dy_c,
                        radius: dom_rad,
                        life,
                        max_life: life,
                        elem: dom_elem,
                        bolt_timer: 0.9,
                        cast_seq: self.active_cast_seq,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.domain_cd = m.statuses.domain_cd.max(14.0);
                    }
                    let label = match dom_elem {
                        1 => "WIND DOMAIN!",
                        2 => "ICE DOMAIN!",
                        3 => "FIRE DOMAIN!",
                        4 => "STORM DOMAIN!",
                        _ => "ARCANE DOMAIN!",
                    };
                    self.push_popup(dx_c, dy_c - 50.0, label, [0.62, 0.44, 1.0], 1.28);
                }
                Rune::Devour => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.devour_timer = (1.1 + 0.15 * (ef_tier - 1) as f32) * dur.min(1.35);
                        m.statuses.devour_tier = ef_tier;
                        m.statuses.devour_stored_dmg = 0.0;
                        m.statuses.devour_mana_gained = 0.0;
                        m.statuses.devour_hp_gained = 0.0;
                        m.statuses.devour_cd = m.statuses.devour_cd.max(7.0);
                        let (mx, my) = (m.x, m.y);
                        self.push_popup(mx, my - 42.0, "DEVOUR!", [0.78, 0.22, 0.68], 1.15);
                    }
                }
                Rune::ChronoHaste => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.chrono_haste_timer = 3.5 * dur.min(1.35);
                        m.statuses.chrono_haste_tier = ef_tier;
                        m.statuses.chrono_haste_cd = m.statuses.chrono_haste_cd.max(9.0);
                        let (mx, my) = (m.x, m.y);
                        self.push_popup(mx, my - 42.0, if ef_tier >= 4 { "TIME LEAP!" } else { "CHRONO HASTE!" }, [1.0, 0.88, 0.34], 1.18);
                    }
                }
                Rune::Golem => {
                    let (gx, gy, team) = self
                        .mages
                        .get(owner)
                        .map(|m| (m.aim_x, m.aim_y, m.team))
                        .unwrap_or((x, y, 0));
                    let max_y = (self.terrain.playable_max_y() - 28.0).max(80.0);
                    let sx = gx.clamp(48.0, WORLD_W - 48.0);
                    let sy = gy.clamp(48.0, max_y);
                    // Detect material from nearest TerrainChunk or TerrainGrid cell
                    let mut mat = Material::Stone;
                    if let Some(bi) = self.boulders.iter().position(|b| (b.x - sx).powi(2) + (b.y - sy).powi(2) <= 140.0 * 140.0) {
                        let bm = self.boulders[bi].material;
                        if matches!(bm, Material::Ice | Material::Metal | Material::Stone) {
                            mat = bm;
                        }
                        self.remove_boulder_swap(bi);
                    } else {
                        'scan: for r_step in [0.0_f32, 24.0, 48.0, 72.0] {
                            for dy_s in [0.0_f32, r_step, -r_step] {
                                for dx_s in [0.0_f32, r_step, -r_step] {
                                    let m_at = self.terrain.material_at_world(sx + dx_s, sy + dy_s);
                                    if matches!(m_at, Material::Ice | Material::Metal | Material::Stone) {
                                        mat = m_at;
                                        break 'scan;
                                    }
                                }
                            }
                        }
                    }
                    let (safe_x, safe_y) = self.find_safe_blink_pos(x, y, sx, sy);
                    self.golems.retain(|g| g.owner != owner);
                    let life = 10.0 * dur.min(1.4);
                    let (g_hp, g_rad) = match ef_tier {
                        1 => (95.0, 20.0),
                        2 => (135.0, 22.0),
                        3 => (175.0, 24.0),
                        _ => (220.0, 26.0),
                    };
                    self.golems.push(GolemEntity {
                        owner,
                        team,
                        x: safe_x,
                        y: safe_y,
                        vx: 0.0,
                        vy: 0.0,
                        radius: g_rad,
                        hp: g_hp,
                        max_hp: g_hp,
                        life: life * (1.0 + 0.12 * (ef_tier - 1) as f32),
                        max_life: life * (1.0 + 0.12 * (ef_tier - 1) as f32),
                        material: mat,
                        grounded: false,
                        attack_cd: 0.2,
                        cast_seq: self.active_cast_seq,
                        tier: ef_tier,
                    });
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.golem_cd = m.statuses.golem_cd.max(9.0);
                    }
                    self.push_popup(safe_x, safe_y - 38.0, "GOLEM!", [0.76, 0.60, 0.40], 1.15);
                }
                Rune::Architect => {
                    let (cx_a, cy_a, adx, ady) = self
                        .mages
                        .get(owner)
                        .map(|m| {
                            let ddx = m.aim_x - m.x;
                            let ddy = m.aim_y - m.y;
                            let l = (ddx * ddx + ddy * ddy).sqrt().max(1.0);
                            (m.aim_x, m.aim_y, ddx / l, ddy / l)
                        })
                        .unwrap_or((x, y, dir_x, dir_y));
                    let mat = if seg.effects.contains(&Rune::Ice) {
                        Material::Ice
                    } else if seg.effects.contains(&Rune::Magnet) || seg.effects.contains(&Rune::Lightning) {
                        Material::Metal
                    } else {
                        Material::Stone
                    };
                    let mut avoid = [(0.0_f32, 0.0_f32, 0.0_f32); 4];
                    let mut avoid_n = 0usize;
                    for m in &self.mages {
                        if m.alive && avoid_n < 4 {
                            avoid[avoid_n] = (m.x, m.y, MAGE_RADIUS + 10.0);
                            avoid_n += 1;
                        }
                    }
                    let placed = self.terrain.build_oriented_rect(
                        cx_a,
                        cy_a,
                        adx,
                        ady,
                        140.0 * ef_scl,
                        14.0 + 2.5 * ((ef_tier - 1) as f32),
                        mat,
                        &avoid[..avoid_n],
                    );
                    if placed > 0 {
                        self.push_popup(cx_a, cy_a - 32.0, "ARCHITECT!", [0.74, 0.78, 0.86], 1.05);
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.architect_cd = m.statuses.architect_cd.max(4.0);
                    }
                }
                Rune::Solidify => {
                    let (cx_s, cy_s) = self
                        .mages
                        .get(owner)
                        .map(|m| (m.aim_x, m.aim_y))
                        .unwrap_or((x, y));
                    let s_rad = 160.0 * seg.aoe_mult().min(1.4) * ef_scl;
                    let s_rad2 = s_rad * s_rad;
                    let mut converted = 0usize;
                    // 1. Convert enemy projectiles inside radius into falling Stone TerrainChunks
                    let mut pi = 0usize;
                    while pi < self.projectiles.len() && converted < 24 {
                        if self.projectiles[pi].owner != owner
                            && (self.projectiles[pi].x - cx_s).powi(2) + (self.projectiles[pi].y - cy_s).powi(2) <= s_rad2
                        {
                            let pr = self.projectiles.swap_remove(pi);
                            if self.boulders.len() < crate::sim::MAX_CHUNKS {
                                self.boulders.push(TerrainChunk {
                                    x: pr.x,
                                    y: pr.y,
                                    vx: pr.vx * 0.25,
                                    vy: pr.vy * 0.25 + 60.0,
                                    half_w: 11.0,
                                    half_h: 11.0,
                                    radius: 12.0,
                                    mass: 1.8,
                                    material: Material::Stone,
                                    angle: 0.0,
                                    ang_vel: 3.0,
                                    hp: 45.0,
                                    max_hp: 45.0,
                                    life: 7.0,
                                    on_ground_time: 0.0,
                                    owner,
                                    is_magma: false,
                                    is_ice: false,
                                    is_hurled: true,
                                    portal_tp_cd: 0.0,
                                    tier: ef_tier,
                                });
                            }
                            converted += 1;
                        } else {
                            pi += 1;
                        }
                    }
                    // 2. Convert non-solid fluid/gas particles inside radius (batch of 3 -> 1 chunk, up to 24 objects)
                    let mut water_acc = (0.0_f32, 0.0_f32, 0usize);
                    let mut lava_acc = (0.0_f32, 0.0_f32, 0usize);
                    let mut other_acc = (0.0_f32, 0.0_f32, 0usize);
                    let mut fpi = 0usize;
                    while fpi < self.fields.px.len() && converted < 24 {
                        let px = self.fields.px[fpi];
                        let py = self.fields.py[fpi];
                        let pk = self.fields.pkind[fpi];
                        if matches!(pk, ParticleKind::Water | ParticleKind::Lava | ParticleKind::Oil | ParticleKind::Acid | ParticleKind::Smoke)
                            && (px - cx_s).powi(2) + (py - cy_s).powi(2) <= s_rad2
                        {
                            self.fields.plife[fpi] = 0.0;
                            converted += 1;
                            match pk {
                                ParticleKind::Water => {
                                    water_acc.0 += px;
                                    water_acc.1 += py;
                                    water_acc.2 += 1;
                                    if water_acc.2 >= 3 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                                        self.boulders.push(TerrainChunk {
                                            x: water_acc.0 / 3.0, y: water_acc.1 / 3.0, vx: 0.0, vy: 80.0,
                                            half_w: 12.0, half_h: 10.0, radius: 12.0, mass: 1.5,
                                            material: Material::Ice, angle: 0.0, ang_vel: 2.0,
                                            hp: 40.0, max_hp: 40.0, life: 7.0, on_ground_time: 0.0,
                                            owner, is_magma: false, is_ice: true, is_hurled: true, portal_tp_cd: 0.0, tier: ef_tier,
                                        });
                                        water_acc = (0.0, 0.0, 0);
                                    }
                                }
                                ParticleKind::Lava => {
                                    lava_acc.0 += px;
                                    lava_acc.1 += py;
                                    lava_acc.2 += 1;
                                    if lava_acc.2 >= 3 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                                        self.boulders.push(TerrainChunk {
                                            x: lava_acc.0 / 3.0, y: lava_acc.1 / 3.0, vx: 0.0, vy: 90.0,
                                            half_w: 13.0, half_h: 11.0, radius: 13.0, mass: 2.4,
                                            material: Material::Stone, angle: 0.0, ang_vel: 2.5,
                                            hp: 55.0, max_hp: 55.0, life: 7.0, on_ground_time: 0.0,
                                            owner, is_magma: true, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: ef_tier,
                                        });
                                        lava_acc = (0.0, 0.0, 0);
                                    }
                                }
                                _ => {
                                    other_acc.0 += px;
                                    other_acc.1 += py;
                                    other_acc.2 += 1;
                                    if other_acc.2 >= 3 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                                        self.boulders.push(TerrainChunk {
                                            x: other_acc.0 / 3.0, y: other_acc.1 / 3.0, vx: 0.0, vy: 85.0,
                                            half_w: 11.0, half_h: 10.0, radius: 11.0, mass: 1.8,
                                            material: Material::Stone, angle: 0.0, ang_vel: 2.0,
                                            hp: 45.0, max_hp: 45.0, life: 7.0, on_ground_time: 0.0,
                                            owner, is_magma: false, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: ef_tier,
                                        });
                                        other_acc = (0.0, 0.0, 0);
                                    }
                                }
                            }
                        }
                        fpi += 1;
                    }
                    // Flush any leftover partial batch so even 1-2 particles solidify into a chunk
                    for (acc, mat, is_mag, is_ic) in [
                        (water_acc, Material::Ice, false, true),
                        (lava_acc, Material::Stone, true, false),
                        (other_acc, Material::Stone, false, false),
                    ] {
                        if acc.2 > 0 && self.boulders.len() < crate::sim::MAX_CHUNKS {
                            self.boulders.push(TerrainChunk {
                                x: acc.0 / acc.2 as f32, y: acc.1 / acc.2 as f32, vx: 0.0, vy: 85.0,
                                half_w: 11.0, half_h: 10.0, radius: 11.0, mass: 1.6,
                                material: mat, angle: 0.0, ang_vel: 2.0,
                                hp: 42.0, max_hp: 42.0, life: 7.0, on_ground_time: 0.0,
                                owner, is_magma: is_mag, is_ice: is_ic, is_hurled: true, portal_tp_cd: 0.0, tier: ef_tier,
                            });
                        }
                    }
                    if converted > 0 {
                        self.push_popup(cx_s, cy_s - 34.0, "SOLIDIFY!", [0.64, 0.84, 0.94], 1.12);
                    }
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.solidify_cd = m.statuses.solidify_cd.max(5.5);
                    }
                }
                Rune::Briar => {
                    self.cast_briar(owner, x, y, dx, dy, ef_tier, pwr);
                }
                Rune::SoulLink => {
                    self.cast_soul_link(owner, x, y, ef_tier);
                }
                Rune::NullField => {
                    self.cast_null_field(owner, x, y, ef_tier);
                }
                Rune::Catalyst => {
                    self.cast_catalyst(owner, x, y, ef_tier, pwr, false);
                }
                _ => {}
            }
        }

        // v4.0.0 Interactive Biomes & Bridge-Destruction Ring-Out attribution
        let has_impact_eff = seg.effects.iter().any(|r| {
            matches!(
                r,
                Rune::Fire | Rune::Lightning | Rune::Earth | Rune::Shatter | Rune::Quake | Rune::ForcePush | Rune::Ice | Rune::Acid | Rune::WorldSlash | Rune::Catalyst | Rune::Briar
            )
        });
        if has_impact_eff {
            self.trigger_stalactite_near(x, y, rad, Some(owner));
            self.damage_relay_pylon_near(x, y, rad, 24.0 * pwr, Some(owner));
            if seg.heavy_arc && self.terrain.material_at_world(x, y) == Material::Ice {
                self.spawn_cryo_shrapnel(x, y, dx, dy, owner, 4);
            }
            self.credit_bridge_destruction(x, y, rad, owner);
        }
        // T3+ SoulLink debuff mirroring for Burn / Slow / Acid applied in this segment
        if !self.soul_links.is_empty() {
            let has_burn = seg.effects.contains(&Rune::Fire);
            let has_slow = seg.effects.contains(&Rune::Ice) || seg.effects.contains(&Rune::FrostSpike);
            let has_acid = seg.effects.contains(&Rune::Acid);
            if has_burn || has_slow || has_acid {
                for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                    if has_burn { self.mirror_soul_link_debuff(tid, 0, 2.5); }
                    if has_slow { self.mirror_soul_link_debuff(tid, 1, 2.2); }
                    if has_acid { self.mirror_soul_link_debuff(tid, 2, 2.5); }
                }
            }
        }

        // AoE / direct explosions also damage the central ArcaneCrystal
        if let Some(ref cr) = self.arcane_crystal {
            if cr.active {
                let cdx = cr.x - x;
                let cdy = cr.y - y;
                let reach = rad + cr.radius;
                if cdx * cdx + cdy * cdy <= reach * reach {
                    let has_dmg_eff = seg.effects.iter().any(|r| {
                        matches!(
                            r,
                            Rune::Fire | Rune::Lightning | Rune::Ice | Rune::Earth | Rune::Acid
                                | Rune::Shatter | Rune::Quake | Rune::FrostSpike | Rune::Siphon | Rune::ForcePush
                        )
                    });
                    if has_dmg_eff {
                        self.damage_arcane_crystal(Some(owner), 18.0 * dmg_pwr);
                    }
                }
            }
        }
        // Siphon also converts 45% of accompanying elemental damage in the same segment!
        if has_siphon && total_elem_dmg > 0.0 {
            self.apply_heal(owner, total_elem_dmg * 0.45);
        }
        hit_defense
    }

    /// Finds a safe open-air teleport destination from (ox, oy) toward (tx, ty) (v3.8.3):
    /// 1. Ray-steps from (ox, oy) to (tx, ty) ignoring immediate floor/wall graze in the first 16px.
    ///    If ray-stepping advances >= 24px into clear air, returns the furthest clear point before any wall.
    /// 2. If blocked immediately (pit, corner, overhang, or thin wall right in front of the mage), checks
    ///    (tx, ty) directly to blink out of pits / through thin walls, then performs an upward-biased
    ///    spiral search around (tx, ty) and finally an upward escape spiral from (ox, oy) with full mage AABB clearance.
    pub fn find_safe_blink_pos(&self, ox: f32, oy: f32, tx: f32, ty: f32) -> (f32, f32) {
        let max_y = self.safe_mage_max_y();
        let ox_c = ox.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
        let oy_c = oy.clamp(BORDER_MARGIN, max_y);
        let mut dx = tx - ox_c;
        let mut dy = ty - oy_c;
        let raw_dist = (dx * dx + dy * dy).sqrt();
        if raw_dist > CURSOR_MAX_RADIUS {
            let sc = CURSOR_MAX_RADIUS / raw_dist;
            dx *= sc;
            dy *= sc;
        }
        let tx = (ox_c + dx).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
        let ty = (oy_c + dy).clamp(BORDER_MARGIN, max_y);
        let dx = tx - ox_c;
        let dy = ty - oy_c;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1.0 {
            return (ox_c, oy_c);
        }

        let ray_half = MAGE_RADIUS * 0.78;
        let safe_half = MAGE_RADIUS * 0.85;
        let steps = (dist / 8.0).ceil() as usize;
        let mut last_ok = (ox_c, oy_c);
        let mut hit_wall_early = false;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let px = (ox_c + dx * t).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
            let py = (oy_c + dy * t).clamp(BORDER_MARGIN, max_y);
            if self.terrain.is_aabb_clear(px, py, ray_half, ray_half) {
                last_ok = (px, py);
            } else if (s as f32) * 8.0 <= 16.0 {
                // Allow escaping immediate floor/corner graze at origin
                continue;
            } else {
                hit_wall_early = true;
                break;
            }
        }
        let ray_moved = ((last_ok.0 - ox_c).powi(2) + (last_ok.1 - oy_c).powi(2)).sqrt();
        if ray_moved >= 24.0 && self.terrain.is_aabb_clear(last_ok.0, last_ok.1, ray_half, ray_half) {
            return last_ok;
        }

        // Blocked immediately (trapped in pit, corner, overhang, or thin wall right in front):
        // 1) If target (tx, ty) itself is clear open air, blink straight there!
        if dist >= 24.0 && self.terrain.is_aabb_clear(tx, ty, safe_half, safe_half) {
            return (tx, ty);
        }

        // 2) Spiral search around (tx, ty) prioritizing upward clearance & proximity to target
        let mut best: Option<(f32, f32, f32)> = None; // (score, x, y)
        let dir_x = dx / dist;
        let dir_y = dy / dist;
        for &r in &[18.0_f32, 36.0, 56.0, 80.0, 110.0, 145.0, 185.0, 230.0] {
            for k in 0..16 {
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * (std::f32::consts::TAU / 16.0);
                let cx = (tx + ang.cos() * r).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                let cy = (ty + ang.sin() * r).clamp(BORDER_MARGIN, max_y);
                let d_orig = ((cx - ox_c).powi(2) + (cy - oy_c).powi(2)).sqrt();
                if d_orig < 24.0 || d_orig > CURSOR_MAX_RADIUS {
                    continue;
                }
                if self.terrain.is_aabb_clear(cx, cy, safe_half, safe_half) {
                    // Lower score is better: close to target, strongly prefer upward (cy <= ty)
                    let up_bias = if cy <= ty { 0.0 } else { (cy - ty) * 0.65 };
                    let score = r + up_bias;
                    if best.map_or(true, |(bs, _, _)| score < bs) {
                        best = Some((score, cx, cy));
                    }
                }
            }
            if let Some((_, bx, by)) = best {
                return (bx, by);
            }
        }

        // 3) Upward escape spiral from (ox_c, oy_c) biased toward (tx, ty) so a trapped mage never fizzles in place
        let _ = hit_wall_early;
        for &r in &[48.0_f32, 80.0, 120.0, 165.0, 215.0, 270.0] {
            let mut esc_best: Option<(f32, f32, f32)> = None;
            for k in 0..16 {
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * (std::f32::consts::TAU / 16.0);
                let ux = ang.cos();
                let uy = ang.sin();
                if uy > 0.25 {
                    continue; // prefer upward / lateral escape out of pits
                }
                let cx = (ox_c + ux * r).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                let cy = (oy_c + uy * r).clamp(BORDER_MARGIN, max_y);
                let d_orig = ((cx - ox_c).powi(2) + (cy - oy_c).powi(2)).sqrt();
                if d_orig < 24.0 {
                    continue;
                }
                if self.terrain.is_aabb_clear(cx, cy, safe_half, safe_half) {
                    let align = ux * dir_x + uy * dir_y;
                    let score = r - align * 45.0 + uy * 25.0;
                    if esc_best.map_or(true, |(bs, _, _)| score < bs) {
                        esc_best = Some((score, cx, cy));
                    }
                }
            }
            if let Some((_, bx, by)) = esc_best {
                return (bx, by);
            }
        }

        last_ok
    }

    fn targets_in_radius(
        &self,
        x: f32,
        y: f32,
        rad: f32,
        owner: usize,
        direct_target: Option<usize>,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(dt) = direct_target {
            if dt != owner && self.mages.get(dt).map(|m| m.alive).unwrap_or(false) {
                out.push(dt);
            }
        }
        let owner_team = self.mages.get(owner).map(|m| m.team).unwrap_or(0);
        let r2 = (rad + MAGE_RADIUS).powi(2);
        for m in &self.mages {
            if !m.alive || m.id == owner || (self.mode.is_team_mode() && m.team == owner_team) {
                continue;
            }
            let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
            if d2 <= r2 && !out.contains(&m.id) {
                out.push(m.id);
            }
        }
        out
    }

    /// Steps all active projectiles, zones, delayed triggers, beams, mandalas, and Mid-Air Spell Clashing!
    pub fn step_spells(&mut self) {
        // 0. Step ActiveBeams (0.12s telegraph -> 0.22s active + physical Beam Clash)
        self.step_active_beams();

        // 1. Decay visual beams, mandalas, clash flashes
        if !self.beams.is_empty() {
            self.beams.retain_mut(|b| {
                b.life -= FIXED_DT;
                b.life > 0.0
            });
        }
        if !self.mandalas.is_empty() {
            self.mandalas.retain_mut(|m| {
                m.life -= FIXED_DT;
                m.life > 0.0
            });
        }
        if !self.clash_flashes.is_empty() {
            self.clash_flashes.retain_mut(|f| {
                f.life -= FIXED_DT;
                f.life > 0.0
            });
        }

        // 2. Step delayed & pulse triggers (including Sticky attachment tracking!)
        if !self.delayed.is_empty() {
            let mut ready_delayed = Vec::new();
            let mut i = 0;
            while i < self.delayed.len() {
                if let Some(mid) = self.delayed[i].attached_mage {
                    if let Some(m) = self.mages.get(mid) {
                        if m.alive {
                            self.delayed[i].x = m.x + self.delayed[i].off_x;
                            self.delayed[i].y = m.y + self.delayed[i].off_y;
                        }
                    }
                } else if let Some(bi) = self.delayed[i].attached_chunk_idx {
                    if let Some(b) = self.boulders.get(bi) {
                        self.delayed[i].x = b.x + self.delayed[i].off_x;
                        self.delayed[i].y = b.y + self.delayed[i].off_y;
                    }
                }
                self.delayed[i].delay -= FIXED_DT;
                if self.delayed[i].delay <= 0.0 {
                    let d = self.delayed[i].clone();
                    ready_delayed.push(d);
                    if self.delayed[i].repeats_left > 1 {
                        self.delayed[i].repeats_left -= 1;
                        self.delayed[i].delay = self.delayed[i].repeat_interval;
                        i += 1;
                    } else {
                        self.delayed.swap_remove(i);
                    }
                } else {
                    i += 1;
                }
            }
            for d in ready_delayed {
                self.active_cast_seq = d.cast_seq;
                self.execute_segment(
                    d.owner,
                    d.segment,
                    d.tail_segments,
                    d.x,
                    d.y,
                    d.dir_x,
                    d.dir_y,
                    d.x + d.dir_x * 60.0,
                    d.y + d.dir_y * 60.0,
                    1.0,
                );
                self.active_cast_seq = 0;
            }
        }

        // 3. Step stationary Zones
        if !self.zones.is_empty() {
            let mut zone_ticks = Vec::new();
            let mut zone_expires = Vec::new();
            let mut zi = 0;
            while zi < self.zones.len() {
                self.zones[zi].life -= FIXED_DT;
                self.zones[zi].tick_timer -= FIXED_DT;
                if self.zones[zi].tick_timer <= 0.0 {
                    self.zones[zi].tick_timer = 0.45;
                    if !self.zones[zi].is_barrier
                        || self.zones[zi].segment.effects.iter().any(|&e| e != Rune::Shield)
                    {
                        zone_ticks.push(self.zones[zi].clone());
                    }
                }
                let barrier_broken = self.zones[zi].is_barrier && self.zones[zi].barrier_hp <= 0.0;
                if self.zones[zi].life <= 0.0 || barrier_broken {
                    let z = self.zones.swap_remove(zi);
                    if barrier_broken && self.record_visual_events {
                        self.clash_flashes.push(ClashFlash {
                            x: z.x,
                            y: z.y,
                            radius: z.radius * 0.85,
                            color: [0.42, 0.90, 1.0],
                            life: 0.28,
                        });
                    }
                    zone_expires.push(z);
                } else {
                    zi += 1;
                }
            }
            for z in zone_ticks {
                let nf_t = self.enemy_null_field_tier(z.owner, z.x, z.y);
                let z_pwr = if nf_t >= 2 { 0.20 } else { 0.45 };
                self.active_cast_seq = z.cast_seq;
                self.apply_segment_effects_inner(z.owner, &z.segment, z.x, z.y, 0.0, -1.0, None, z_pwr, false);
                self.active_cast_seq = 0;
            }
            for z in zone_expires {
                self.active_cast_seq = z.cast_seq;
                self.dispatch_tail_triggers(z.owner, &z.tail_segments, z.x, z.y, 0.0, -1.0, true, 1.0);
                self.active_cast_seq = 0;
            }
        }

        if self.projectiles.is_empty() {
            return;
        }

        // 4. Mid-Air Projectile-vs-Projectile Clashing!
        self.resolve_mid_air_clashes();

        // 5. Step projectiles (with Stasis 0.25x time scale, Boomerang arc, Tether harpoon, Sticky attach, Proximity fuse, Phase wall pierce, Cluster sub-munitions, Decoy lure)
        if self.projectiles.is_empty() {
            return;
        }
        let mut impacts: Vec<(Projectile, Option<usize>, bool, bool)> = Vec::new();
        let mut deferred_wall_effects: Vec<(u32, usize, SpellSegment, f32, f32, f32, f32, f32)> =
            Vec::new();
        let mut deferred_orb_pulses: Vec<(u32, usize, SpellSegment, f32, f32, f32)> = Vec::new();
        let mut deferred_reflect_tails: Vec<(u32, usize, Vec<SpellSegment>, f32, f32, f32, f32, f32)> =
            Vec::new();
        let mut pi = 0;
        while pi < self.projectiles.len() {
            let mut p = self.projectiles[pi].clone();
            // v4.0.0 NullField projectile dampening / T2+ light-shot erasure & Briar T2+ light-shot interception
            let nf_t = self.enemy_null_field_tier(p.owner, p.x, p.y);
            if nf_t >= 2 && p.radius <= 11.0 {
                self.projectiles.swap_remove(pi);
                continue;
            }
            if nf_t >= 1 {
                p.vx *= 0.96;
                p.vy *= 0.96;
                p.power_bonus = p.power_bonus.min(0.65);
            }
            if p.radius <= 11.0 && !self.briar_patches.is_empty() {
                let p_owner = p.owner;
                let p_team = self.mages.get(p_owner).map(|m| m.team);
                let is_team = self.mode.is_team_mode();
                let blocked_by_briar = self.briar_patches.iter().any(|bp| {
                    bp.tier >= 2
                        && bp.owner != p_owner
                        && !(is_team && self.mages.get(bp.owner).map(|m| m.team) == p_team)
                        && (p.x - bp.x).powi(2) + (p.y - bp.y).powi(2) <= bp.radius * bp.radius
                });
                if blocked_by_briar {
                    if p.segment.effects.contains(&Rune::Fire) || p.segment.effects.contains(&Rune::Lightning) {
                        self.ignite_briar_near(p.x, p.y, 48.0, Some(p_owner));
                    }
                    self.projectiles.swap_remove(pi);
                    continue;
                }
            }
            let dt_p = FIXED_DT * self.stasis_scale(p.x, p.y);
            p.life -= dt_p;
            if p.life <= 0.0 || p.x < -40.0 || p.x > WORLD_W + 40.0 || p.y < -40.0 || p.y > WORLD_H + 60.0 {
                let was_stuck_mage = p.stuck_mage;
                let was_stuck = p.stuck_mage.is_some() || p.stuck_chunk_idx.is_some();
                let expired = self.projectiles.swap_remove(pi);
                impacts.push((expired, was_stuck_mage, !was_stuck, false));
                continue;
            }

            // Sticky attached projectile riding an enemy mage or TerrainChunk until detonation
            if let Some(tid) = p.stuck_mage {
                if let Some(m) = self.mages.get(tid) {
                    if m.alive {
                        p.x = m.x + p.stuck_off_x;
                        p.y = m.y + p.stuck_off_y;
                        p.vx = 0.0;
                        p.vy = 0.0;
                        self.projectiles[pi] = p;
                        pi += 1;
                        continue;
                    }
                }
                let expired = self.projectiles.swap_remove(pi);
                impacts.push((expired, Some(tid), false, false));
                continue;
            } else if let Some(bi) = p.stuck_chunk_idx {
                if let Some(b) = self.boulders.get(bi) {
                    p.x = b.x + p.stuck_off_x;
                    p.y = b.y + p.stuck_off_y;
                    p.vx = 0.0;
                    p.vy = 0.0;
                    self.projectiles[pi] = p;
                    pi += 1;
                    continue;
                }
                p.stuck_chunk_idx = None;
            }

            // Orbit satellites circle owner
            if p.kind == ProjectileKind::Orbit {
                if let Some(m) = self.mages.get(p.owner) {
                    if !m.alive {
                        self.projectiles.swap_remove(pi);
                        continue;
                    }
                    p.orbit_angle += 4.4 * dt_p;
                    p.x = m.x + p.orbit_angle.cos() * 72.0;
                    p.y = m.y + p.orbit_angle.sin() * 72.0;
                }
            } else if p.kind == ProjectileKind::Boomerang {
                let speed = 680.0 * p.segment.speed_mult() * if p.segment.phase { 0.78 } else { 1.0 };
                match p.phase_state {
                    0 => {
                        let tdx = p.target_x - p.x;
                        let tdy = p.target_y - p.y;
                        let dist2 = tdx * tdx + tdy * tdy;
                        if dist2 <= 32.0 * 32.0 || p.life <= p.max_life * 0.58 {
                            p.phase_state = 1;
                            p.state_timer = 0.18;
                            p.vx = 0.0;
                            p.vy = 0.0;
                        } else {
                            let d = dist2.sqrt().max(1.0);
                            p.vx = (tdx / d) * speed;
                            p.vy = (tdy / d) * speed;
                        }
                    }
                    1 => {
                        p.state_timer -= dt_p;
                        p.vx = 0.0;
                        p.vy = 0.0;
                        if p.state_timer <= 0.0 {
                            p.phase_state = 2;
                            p.boomerang_hit_mask = 0; // reset so return swing hits enemies again (front + back)!
                        }
                    }
                    _ => {
                        let (cx, cy, alive) = self
                            .mages
                            .get(p.owner)
                            .map(|m| (m.x, m.y, m.alive))
                            .unwrap_or((p.x, p.y, false));
                        if !alive {
                            self.projectiles.swap_remove(pi);
                            continue;
                        }
                        let rdx = cx - p.x;
                        let rdy = cy - p.y;
                        let rdist = (rdx * rdx + rdy * rdy).sqrt();
                        if rdist <= 30.0 {
                            let _ = self.projectiles.swap_remove(pi);
                            continue;
                        }
                        let dir_x = rdx / rdist;
                        let dir_y = rdy / rdist;
                        // Smooth symmetric curved arc: gentle upward lift on return that settles back to caster
                        let curve = (rdist / 420.0).clamp(0.0, 0.20);
                        let arc_sign = if cx <= p.target_x { 1.0 } else { -1.0 };
                        let vx_dir = dir_x - dir_y * curve * arc_sign;
                        let vy_dir = dir_y + dir_x * curve * arc_sign;
                        let vn = (vx_dir * vx_dir + vy_dir * vy_dir).sqrt().max(1e-4);
                        p.vx = (vx_dir / vn) * speed;
                        p.vy = (vy_dir / vn) * speed;

                        // Gather synergy on return arc: sweep particles back along with the boomerang!
                        if p.segment.effects.contains(&Rune::Gather) {
                            let gr2 = 110.0 * 110.0;
                            for fpi in 0..self.fields.px.len() {
                                let pdx = p.x - self.fields.px[fpi];
                                let pdy = p.y - self.fields.py[fpi];
                                let pd2 = pdx * pdx + pdy * pdy;
                                if pd2 <= gr2 && pd2 > 1.0 {
                                    let pd = pd2.sqrt();
                                    self.fields.pvx[fpi] = p.vx * 0.7 + (pdx / pd) * 180.0;
                                    self.fields.pvy[fpi] = p.vy * 0.7 + (pdy / pd) * 180.0;
                                    self.fields.powner[fpi] = p.owner as i8;
                                }
                            }
                        }
                    }
                }
                let nx = p.x + p.vx * dt_p;
                let ny = p.y + p.vy * dt_p;
                if !p.segment.phase && self.terrain.is_solid_world(nx, ny) {
                    if p.phase_state == 0 {
                        p.phase_state = 1;
                        p.state_timer = 0.18;
                        p.vx = 0.0;
                        p.vy = 0.0;
                    } else {
                        p.x = nx.clamp(8.0, WORLD_W - 8.0);
                        p.y = ny.clamp(8.0, WORLD_H - 8.0);
                    }
                } else {
                    p.x = nx;
                    p.y = ny;
                }
            } else {
                // Stronger wind field deflection (curves projectile arcs!)
                let (wx, wy) = self.fields.sample_wind(p.x, p.y);
                p.vx += (wx * 1.15 / p.mass.max(0.5)) * dt_p;
                p.vy += (wy * 1.15 / p.mass.max(0.5)) * dt_p;

                // Gravity wells capture enemy projectiles into spiral orbit!
                for gw in &self.gravity_wells {
                    let dx = gw.x - p.x;
                    let dy = gw.y - p.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < gw.radius * gw.radius {
                        let d = d2.sqrt().max(1.0);
                        let f = (gw.strength * 3400.0) / (d2 + 400.0);
                        p.vx += ((dx / d) * f - (dy / d) * f * 0.45) * dt_p;
                        p.vy += ((dy / d) * f + (dx / d) * f * 0.45) * dt_p;
                    }
                }

                p.portal_tp_cd = (p.portal_tp_cd - FIXED_DT).max(0.0);
                let p_in_wind_dom = self.domain_at(p.x, p.y).map(|d| d.2) == Some(1);
                // Gravity (HeavyArc artillery vs Meteor vs Tether vs Orb vs normal)
                let mut grav = if p.kind == ProjectileKind::Meteor {
                    260.0
                } else if p.kind == ProjectileKind::Tether {
                    90.0
                } else if p.heavy_arc {
                    820.0
                } else if p.kind == ProjectileKind::Orb {
                    30.0
                } else {
                    180.0 / p.segment.speed_mult()
                };
                if p_in_wind_dom {
                    grav *= 0.35;
                    // Wind Domain boosts projectile speed smoothly up to 1.65x
                    let cur_spd = (p.vx * p.vx + p.vy * p.vy).sqrt();
                    if cur_spd > 40.0 && cur_spd < 1180.0 {
                        let boost = 1.0 + 2.2 * dt_p;
                        p.vx *= boost;
                        p.vy *= boost;
                    }
                }
                if p.kind != ProjectileKind::RuneTrap || !p.armed {
                    p.vy += grav * dt_p;
                }

                // Homing steering (also lured by enemy DecoyIllusion!)
                if p.homing {
                    let mut best_d2 = 520.0 * 520.0;
                    let mut target = None;
                    for m in &self.mages {
                        if !m.alive || m.id == p.owner {
                            continue;
                        }
                        let d2 = (m.x - p.x).powi(2) + (m.y - p.y).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            target = Some((m.x, m.y));
                        }
                    }
                    for dc in &self.decoys {
                        if dc.owner == p.owner || dc.hp <= 0.0 {
                            continue;
                        }
                        let d2 = (dc.x - p.x).powi(2) + (dc.y - p.y).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            target = Some((dc.x, dc.y));
                        }
                    }
                    if let Some((tx, ty)) = target {
                        let speed = (p.vx * p.vx + p.vy * p.vy).sqrt().max(120.0);
                        let dx = tx - p.x;
                        let dy = ty - p.y;
                        let d = (dx * dx + dy * dy).sqrt().max(1.0);
                        p.vx += ((dx / d) * speed - p.vx) * 4.5 * dt_p;
                        p.vy += ((dy / d) * speed - p.vy) * 4.5 * dt_p;
                    }
                }

                let nx = p.x + p.vx * dt_p;
                let ny = p.y + p.vy * dt_p;

                if p.kind == ProjectileKind::RuneTrap && !p.armed && p.vx == 0.0 && p.vy == 0.0 {
                    p.pulse_timer -= dt_p;
                    if p.pulse_timer <= 0.0 {
                        p.armed = true;
                    }
                }
                let meteor_sky_pass = p.kind == ProjectileKind::Meteor && ny < p.meteor_drop_y;
                if !p.segment.phase && !meteor_sky_pass && self.terrain.is_solid_world(nx, ny) {
                    if p.kind == ProjectileKind::Tether {
                        let has_warp = p.segment.warp_origin || p.segment.effects.contains(&Rune::Warp);
                        self.projectiles.swap_remove(pi);
                        if has_warp {
                            self.attach_tether(&p, None, None, Some((nx, ny)));
                        }
                        impacts.push((p, None, false, false));
                        continue;
                    } else if p.kind == ProjectileKind::RuneTrap && !p.armed {
                        p.vx = 0.0;
                        p.vy = 0.0;
                        p.pulse_timer = 0.35; // 0.35s arm delay after sticking
                    } else if p.bounces_left > 0 {
                        p.bounces_left -= 1;
                        // Partial 0.45x impact on wall bounce for Shatter/Acid/Fire/Earth!
                        let has_wall_eff = p.segment.effects.iter().any(|e| {
                            matches!(e, Rune::Shatter | Rune::Acid | Rune::Fire | Rune::Earth)
                        });
                        if has_wall_eff {
                            let spd = (p.vx * p.vx + p.vy * p.vy).sqrt().max(1.0);
                            deferred_wall_effects.push((
                                p.cast_seq,
                                p.owner,
                                p.segment.clone(),
                                nx,
                                ny,
                                p.vx / spd,
                                p.vy / spd,
                                p.power_bonus * 0.45,
                            ));
                        }
                        if self.terrain.is_solid_world(nx, p.y) {
                            p.vx = -p.vx * 0.88;
                        } else {
                            p.vy = -p.vy * 0.85;
                        }
                        p.vy = p.vy.clamp(-480.0, 480.0);
                    } else {
                        self.projectiles.swap_remove(pi);
                        impacts.push((p, None, false, false));
                        continue;
                    }
                } else {
                    p.x = nx;
                    p.y = ny;
                }
                // Invisible arena side walls & ceiling for projectiles (except descending Meteors)
                if p.x <= BORDER_MARGIN {
                    p.x = BORDER_MARGIN;
                    if p.vx < 0.0 {
                        if p.bounces_left > 0 {
                            p.bounces_left -= 1;
                            p.vx = -p.vx * 0.85;
                        } else {
                            p.vx = -p.vx * 0.35;
                        }
                    }
                } else if p.x >= WORLD_W - BORDER_MARGIN {
                    p.x = WORLD_W - BORDER_MARGIN;
                    if p.vx > 0.0 {
                        if p.bounces_left > 0 {
                            p.bounces_left -= 1;
                            p.vx = -p.vx * 0.85;
                        } else {
                            p.vx = -p.vx * 0.35;
                        }
                    }
                }
                if !meteor_sky_pass && p.y <= BORDER_MARGIN {
                    p.y = BORDER_MARGIN;
                    if p.vy < 0.0 {
                        if p.bounces_left > 0 {
                            p.bounces_left -= 1;
                            p.vy = (-p.vy * 0.85).max(0.0);
                        } else {
                            p.vy = 0.0;
                        }
                    }
                }
            }

            // Orb periodic pulse (deferred until after projectile loop so Dispel/Solidify cannot shrink self.projectiles mid-iteration!)
            if p.kind == ProjectileKind::Orb {
                p.pulse_timer -= dt_p;
                if p.pulse_timer <= 0.0 {
                    p.pulse_timer = 0.45;
                    deferred_orb_pulses.push((
                        p.cast_seq,
                        p.owner,
                        p.segment.clone(),
                        p.x,
                        p.y,
                        p.power_bonus * 0.4,
                    ));
                }
            }

            // Check Tether harpoon vs TerrainChunk!
            if p.kind == ProjectileKind::Tether {
                let mut attached_bi = None;
                for (bi, b) in self.boulders.iter().enumerate() {
                    let r = p.radius + b.radius + 4.0;
                    if (p.x - b.x).powi(2) + (p.y - b.y).powi(2) <= r * r {
                        attached_bi = Some(bi);
                        break;
                    }
                }
                if let Some(bi) = attached_bi {
                    self.projectiles.swap_remove(pi);
                    self.attach_tether(&p, None, Some(bi), None);
                    impacts.push((p, None, false, false));
                    continue;
                }
            }

            // Enemy BarrierDome interception (physically stops enemy projectiles & absorbs damage!)
            let mut blocked_by_barrier = false;
            for z in &mut self.zones {
                if !z.is_barrier || z.barrier_hp <= 0.0 || z.owner == p.owner {
                    continue;
                }
                let bdx = p.x - z.x;
                let bdy = p.y - z.y;
                let br = z.radius + p.radius;
                if bdx * bdx + bdy * bdy <= br * br {
                    let est_dmg = (24.0 * p.segment.power_mult() * p.power_bonus).clamp(12.0, 65.0);
                    z.barrier_hp = (z.barrier_hp - est_dmg).max(0.0);
                    blocked_by_barrier = true;
                    break;
                }
            }
            if blocked_by_barrier {
                for k in 0..6 {
                    let a = (k as f32) * std::f32::consts::TAU / 6.0;
                    self.fields.spawn_particle(
                        p.x,
                        p.y,
                        a.cos() * 160.0 - p.vx * 0.2,
                        a.sin() * 160.0 - p.vy * 0.2,
                        0.38,
                        ParticleKind::Spark,
                        -1,
                    );
                }
                if self.record_visual_events {
                    self.clash_flashes.push(ClashFlash {
                        x: p.x,
                        y: p.y,
                        radius: 26.0,
                        color: [0.42, 0.90, 1.0],
                        life: 0.22,
                    });
                }
                self.projectiles.swap_remove(pi);
                impacts.push((p, None, false, true));
                continue;
            }

            // Proximity Fuse modifier: auto-detonate within <= 55 px of an enemy mage!
            if p.segment.proximity
                && p.armed
                && !matches!(p.kind, ProjectileKind::Boomerang | ProjectileKind::Tether)
            {
                let mut prox_hit = None;
                let prox_r2 = 55.0_f32 * 55.0_f32;
                for m in &self.mages {
                    if !m.alive || m.id == p.owner {
                        continue;
                    }
                    let d2 = (m.x - p.x).powi(2) + (m.y - p.y).powi(2);
                    if d2 <= prox_r2 {
                        prox_hit = Some(m.id);
                        break;
                    }
                }
                if let Some(tid) = prox_hit {
                    self.projectiles.swap_remove(pi);
                    impacts.push((p, Some(tid), false, false));
                    continue;
                }
            }

            // Check hitting enemy DecoyIllusion (lures RuneTraps & breaks decoys!)
            if !self.decoys.is_empty() && p.armed {
                let trig_r = if p.kind == ProjectileKind::RuneTrap { 68.0 } else { p.radius + MAGE_RADIUS };
                let trig_r2 = trig_r * trig_r;
                let mut decoy_hit = None;
                for (di, dc) in self.decoys.iter().enumerate() {
                    if dc.owner == p.owner || dc.hp <= 0.0 {
                        continue;
                    }
                    if (dc.x - p.x).powi(2) + (dc.y - p.y).powi(2) <= trig_r2 {
                        decoy_hit = Some(di);
                        break;
                    }
                }
                if let Some(di) = decoy_hit {
                    self.shatter_decoy(di);
                    if p.kind != ProjectileKind::Boomerang && p.pierce_left == 0 {
                        self.projectiles.swap_remove(pi);
                        impacts.push((p, None, false, false));
                        continue;
                    }
                }
            }

            // Mage hit / Reflect check
            if let Some(ref cr) = self.arcane_crystal {
                if cr.active {
                    let cdx = p.x - cr.x;
                    let cdy = p.y - cr.y;
                    let crr = cr.radius + p.radius + 4.0;
                    if cdx * cdx + cdy * cdy <= crr * crr {
                        let dmg = 20.0 * p.segment.power_mult() * p.power_bonus;
                        self.damage_arcane_crystal(Some(p.owner), dmg);
                        if pi < self.projectiles.len() {
                            self.projectiles.swap_remove(pi);
                        }
                        impacts.push((p, None, false, false));
                        continue;
                    }
                }
            }
            let mut hit_mage = None;
            let mut reflected_by = None;
            let trigger_rad = if p.kind == ProjectileKind::RuneTrap {
                if p.armed { 68.0 } else { 0.0 }
            } else {
                p.radius + MAGE_RADIUS
            };
            if !self.golems.is_empty() && p.armed {
                let mut g_hit = None;
                for (gi, g) in self.golems.iter().enumerate() {
                    if g.owner == p.owner || g.hp <= 0.0 {
                        continue;
                    }
                    let rr = g.radius + p.radius;
                    if (g.x - p.x).powi(2) + (g.y - p.y).powi(2) <= rr * rr {
                        g_hit = Some(gi);
                        break;
                    }
                }
                if let Some(gi) = g_hit {
                    let dmg = (20.0 * p.segment.power_mult() * p.power_bonus).clamp(8.0, 48.0);
                    if let Some(g) = self.golems.get_mut(gi) {
                        g.hp -= dmg;
                    }
                    if pi < self.projectiles.len() {
                        self.projectiles.swap_remove(pi);
                    }
                    impacts.push((p, None, false, false));
                    continue;
                }
            }
            if !self.obelisks.is_empty() && p.armed {
                let mut o_hit = None;
                for (oi, ob) in self.obelisks.iter().enumerate() {
                    if ob.owner == p.owner || ob.hp <= 0.0 {
                        continue;
                    }
                    let rr = ob.radius + p.radius;
                    if (ob.x - p.x).powi(2) + (ob.y - p.y).powi(2) <= rr * rr {
                        o_hit = Some(oi);
                        break;
                    }
                }
                if let Some(oi) = o_hit {
                    let dmg = (20.0 * p.segment.power_mult() * p.power_bonus).clamp(8.0, 48.0);
                    if let Some(ob) = self.obelisks.get_mut(oi) {
                        ob.hp -= dmg;
                    }
                    if pi < self.projectiles.len() {
                        self.projectiles.swap_remove(pi);
                    }
                    impacts.push((p, None, false, false));
                    continue;
                }
            }
            for m in &self.mages {
                if !m.alive || m.id == p.owner || m.statuses.spirit_walk_timer > 0.0 {
                    continue;
                }
                if p.kind == ProjectileKind::Boomerang && (p.boomerang_hit_mask & (1u8 << (m.id.min(7) as u8))) != 0 {
                    continue;
                }
                let d2 = (m.x - p.x).powi(2) + (m.y - p.y).powi(2);
                if d2 <= trigger_rad * trigger_rad {
                    if m.statuses.reflect_timer > 0.0 {
                        reflected_by = Some(m.id);
                    } else {
                        hit_mage = Some(m.id);
                    }
                    break;
                }
            }

            if let Some(ref_id) = reflected_by {
                // Defer OnShieldBreak trigger until after projectile loop so it cannot mutate self.projectiles mid-iteration!
                if !p.tail_segments.is_empty()
                    && p.tail_segments[0].trigger == Some(Rune::OnShieldBreak)
                {
                    let spd = (p.vx * p.vx + p.vy * p.vy).sqrt().max(1.0);
                    deferred_reflect_tails.push((
                        p.cast_seq,
                        p.owner,
                        p.tail_segments.clone(),
                        p.x,
                        p.y,
                        p.vx / spd,
                        p.vy / spd,
                        p.power_bonus,
                    ));
                }
                // Exact mirror reflection with owner flip!
                p.owner = ref_id;
                p.cast_seq = 0;
                p.vx = -p.vx * 1.15;
                p.vy = -p.vy * 1.15;
                p.life = p.max_life;
                if let Some(m) = self.mages.get_mut(ref_id) {
                    m.reflects += 1;
                }
                if self.record_visual_events {
                    self.clash_flashes.push(ClashFlash {
                        x: p.x,
                        y: p.y,
                        radius: 28.0,
                        color: [0.92, 0.96, 1.0],
                        life: 0.25,
                    });
                    let rname = self
                        .mages
                        .get(ref_id)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| format!("M{}", ref_id + 1));
                    self.push_event(format!("{rname} REFLECTED!"), [0.9, 0.96, 1.0]);
                }
                if let Some(slot) = self.projectiles.get_mut(pi) {
                    *slot = p;
                }
                pi += 1;
                continue;
            }

            if let Some(tid) = hit_mage {
                if p.kind == ProjectileKind::Tether {
                    if pi < self.projectiles.len() {
                        self.projectiles.swap_remove(pi);
                    }
                    self.attach_tether(&p, Some(tid), None, None);
                    impacts.push((p, Some(tid), false, false));
                    continue;
                }
                if p.kind == ProjectileKind::Boomerang {
                    p.boomerang_hit_mask |= 1u8 << (tid.min(7) as u8);
                    if let Some(slot) = self.projectiles.get_mut(pi) {
                        *slot = p.clone();
                    }
                    impacts.push((p, Some(tid), false, false));
                    pi += 1;
                    continue;
                }
                if p.segment.sticky && p.stuck_mage.is_none() {
                    if let Some(tm) = self.mages.get(tid) {
                        p.stuck_mage = Some(tid);
                        p.stuck_off_x = (p.x - tm.x).clamp(-14.0, 14.0);
                        p.stuck_off_y = (p.y - tm.y).clamp(-14.0, 14.0);
                    }
                    if !p.tail_segments.is_empty()
                        && matches!(
                            p.tail_segments[0].trigger,
                            Some(Rune::Delay | Rune::OnExpire | Rune::Pulse)
                        )
                    {
                        if pi < self.projectiles.len() {
                            self.projectiles.swap_remove(pi);
                        }
                        impacts.push((p, Some(tid), false, false));
                        continue;
                    } else {
                        // Stick projectile onto mage for 0.55s walking bomb before detonate!
                        p.life = p.life.min(0.55);
                        p.segment.sticky = false;
                        if let Some(slot) = self.projectiles.get_mut(pi) {
                            *slot = p;
                        }
                        pi += 1;
                        continue;
                    }
                }
                if p.pierce_left > 0 {
                    p.pierce_left -= 1;
                    if let Some(slot) = self.projectiles.get_mut(pi) {
                        *slot = p.clone();
                    }
                    impacts.push((p, Some(tid), false, false));
                    pi += 1;
                } else {
                    if pi < self.projectiles.len() {
                        self.projectiles.swap_remove(pi);
                    }
                    impacts.push((p, Some(tid), false, false));
                }
                continue;
            }

            if let Some(slot) = self.projectiles.get_mut(pi) {
                *slot = p;
            }
            pi += 1;
        }

        for (cast_seq, owner, seg, wx, wy, dx, dy, pwr) in deferred_wall_effects {
            self.active_cast_seq = cast_seq;
            self.apply_segment_effects(owner, &seg, wx, wy, dx, dy, None, pwr);
            self.active_cast_seq = 0;
        }
        for (cast_seq, owner, seg, ox, oy, pwr) in deferred_orb_pulses {
            self.active_cast_seq = cast_seq;
            self.apply_segment_effects_inner(owner, &seg, ox, oy, 0.0, 0.0, None, pwr, false);
            self.active_cast_seq = 0;
        }
        for (cast_seq, owner, tail, rx, ry, dx, dy, pwr) in deferred_reflect_tails {
            self.active_cast_seq = cast_seq;
            self.dispatch_tail_triggers_full(owner, &tail, rx, ry, dx, dy, false, true, None, pwr);
            self.active_cast_seq = 0;
        }

        for (p, target, expired, barrier_hit) in impacts {
            let speed = (p.vx * p.vx + p.vy * p.vy).sqrt().max(1.0);
            let dx = p.vx / speed;
            let dy = p.vy / speed;
            let mut bonus = if p.heavy_arc && p.vy > 140.0 {
                p.power_bonus * 1.45
            } else {
                p.power_bonus
            };
            if p.kind == ProjectileKind::RuneTrap && p.armed {
                bonus *= 1.25; // +25% ambush bonus
            }
            if p.segment.cluster && !p.is_cluster_child {
                self.spawn_cluster_submunitions(&p);
            }
            let mut hit_def = barrier_hit;
            if !expired && !barrier_hit {
                self.active_cast_seq = p.cast_seq;
                hit_def |= self.apply_segment_effects(p.owner, &p.segment, p.x, p.y, dx, dy, target, bonus);
            }
            self.active_cast_seq = p.cast_seq;
            let sticky_m = if p.segment.sticky { target } else { None };
            self.dispatch_tail_triggers_full(
                p.owner,
                &p.tail_segments,
                p.x,
                p.y,
                dx,
                dy,
                expired,
                hit_def,
                sticky_m,
                bonus,
            );
            self.active_cast_seq = 0;
        }
    }

    fn resolve_mid_air_clashes(&mut self) {
        let n = self.projectiles.len();
        if n == 0 || (n < 2 && self.boulders.is_empty()) {
            return;
        }
        let mut stack_rm = [false; 64];
        let mut heap_rm = Vec::new();
        let to_remove: &mut [bool] = if n <= 64 {
            &mut stack_rm[..n]
        } else {
            heap_rm.resize(n, false);
            &mut heap_rm[..n]
        };
        for i in 0..n {
            if to_remove[i] {
                continue;
            }
            for j in (i + 1)..n {
                if to_remove[j] || self.projectiles[i].owner == self.projectiles[j].owner {
                    continue;
                }
                let a = &self.projectiles[i];
                let b = &self.projectiles[j];
                let r = a.radius + b.radius + 6.0;
                let dx = a.x - b.x;
                let dy = a.y - b.y;
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let ea = a.segment.effects.first().copied().unwrap_or(Rune::Fire);
                let eb = b.segment.effects.first().copied().unwrap_or(Rune::Fire);
                let mx = (a.x + b.x) * 0.5;
                let my = (a.y + b.y) * 0.5;

                // Fire vs Water -> Steam cloud!
                if (ea == Rune::Fire && eb == Rune::Water) || (ea == Rune::Water && eb == Rune::Fire)
                {
                    to_remove[i] = true;
                    to_remove[j] = true;
                    for k in 0..10 {
                        let ang = (k as f32) * std::f32::consts::TAU / 10.0;
                        self.fields.spawn_particle(
                            mx,
                            my,
                            ang.cos() * 120.0,
                            ang.sin() * 120.0 - 80.0,
                            2.0,
                            ParticleKind::Steam,
                            -1,
                        );
                    }
                    self.spell_clashes += 1;
                }
                // Ice vs Water -> Freezes into falling ice shards!
                else if (ea == Rune::Ice && eb == Rune::Water)
                    || (ea == Rune::Water && eb == Rune::Ice)
                {
                    to_remove[i] = true;
                    to_remove[j] = true;
                    for k in 0..8 {
                        let ang = (k as f32) * std::f32::consts::TAU / 8.0;
                        self.fields.spawn_particle(
                            mx,
                            my,
                            ang.cos() * 150.0,
                            ang.sin() * 150.0,
                            1.5,
                            ParticleKind::IceShard,
                            -1,
                        );
                    }
                    let gx = (mx / CELL_SIZE) as usize;
                    let gy = (my / CELL_SIZE) as usize;
                    self.terrain.set(gx, gy, Material::Ice);
                    self.spell_clashes += 1;
                }
                // Heavy Earth crushes light Bolt
                else if a.mass > b.mass * 1.5 {
                    to_remove[j] = true;
                    self.spell_clashes += 1;
                } else if b.mass > a.mass * 1.5 {
                    to_remove[i] = true;
                    self.spell_clashes += 1;
                } else {
                    // Equal clash annihilation + sparks
                    to_remove[i] = true;
                    to_remove[j] = true;
                    self.spell_clashes += 1;
                }
                if self.record_visual_events {
                    self.clash_flashes.push(ClashFlash {
                        x: mx,
                        y: my,
                        radius: 30.0,
                        color: [1.0, 0.92, 0.72],
                        life: 0.25,
                    });
                }
            }
        }
        // Boulder vs Projectile mid-air clashing!
        let mut bi = 0;
        while bi < self.boulders.len() {
            let mut destroyed_b = false;
            for pi in 0..n {
                if to_remove[pi] || self.projectiles[pi].owner == self.boulders[bi].owner {
                    continue;
                }
                if self.projectiles[pi].kind == ProjectileKind::Tether
                    || self.projectiles[pi].stuck_chunk_idx.is_some()
                    || self.projectiles[pi].stuck_mage.is_some()
                {
                    continue;
                }
                let p = &self.projectiles[pi];
                let b = &self.boulders[bi];
                let r = p.radius + b.radius + 4.0;
                let dx = p.x - b.x;
                let dy = p.y - b.y;
                if dx * dx + dy * dy <= r * r {
                    if p.segment.sticky && p.stuck_chunk_idx.is_none() && p.stuck_mage.is_none() {
                        let off_x = (p.x - b.x).clamp(-16.0, 16.0);
                        let off_y = (p.y - b.y).clamp(-16.0, 16.0);
                        self.projectiles[pi].stuck_chunk_idx = Some(bi);
                        self.projectiles[pi].stuck_off_x = off_x;
                        self.projectiles[pi].stuck_off_y = off_y;
                        self.projectiles[pi].life = self.projectiles[pi].life.min(0.60);
                        continue;
                    }
                    to_remove[pi] = true;
                    self.spell_clashes += 1;
                    let is_heavy_break = p.segment.effects.contains(&Rune::Shatter)
                        || p.segment.amplify_count > 0;
                    if is_heavy_break {
                        destroyed_b = true;
                        for k in 0..12 {
                            let a = (k as f32) * std::f32::consts::TAU / 12.0;
                            self.fields.spawn_particle(b.x, b.y, a.cos() * 220.0, a.sin() * 220.0, 1.3, ParticleKind::Debris, b.owner as i8);
                        }
                    } else {
                        self.boulders[bi].hp -= 18.0;
                        if self.boulders[bi].hp <= 0.0 {
                            destroyed_b = true;
                        }
                    }
                    if self.record_visual_events {
                        self.clash_flashes.push(ClashFlash {
                            x: p.x,
                            y: p.y,
                            radius: 26.0,
                            color: [0.95, 0.85, 0.65],
                            life: 0.22,
                        });
                    }
                    if destroyed_b {
                        break;
                    }
                }
            }
            if destroyed_b {
                self.remove_boulder_swap(bi);
            } else {
                bi += 1;
            }
        }

        for idx in (0..n).rev() {
            if to_remove[idx] && idx < self.projectiles.len() {
                self.projectiles.swap_remove(idx);
            }
        }
    }

    pub fn push_event(&mut self, text: String, color: [f32; 3]) {
        if !self.record_visual_events {
            return;
        }
        if self.combat_log.len() >= 40 {
            self.combat_log.remove(0);
        }
        self.combat_log.push(CombatEvent {
            time: self.time,
            text,
            color,
        });
    }

    pub fn find_surface_y_near(&self, x: f32, y: f32) -> Option<f32> {
        let px = x.clamp(8.0, WORLD_W - 8.0);
        let sy0 = y.clamp(24.0, WORLD_H - 24.0);
        // If inside solid terrain, step upward to find top surface
        if self.terrain.is_solid_world(px, sy0) {
            for step in 1..16 {
                let test_y = sy0 - (step as f32) * 8.0;
                if test_y < 16.0 {
                    break;
                }
                if !self.terrain.is_solid_world(px, test_y) {
                    return Some(test_y + 4.0);
                }
            }
        }
        // Scan downward to find top of nearest platform/floor
        for step in 0..24 {
            let test_y = sy0 + (step as f32) * 8.0;
            if test_y >= WORLD_H - 8.0 {
                break;
            }
            if self.terrain.is_solid_world(px, test_y) {
                return Some((test_y - 4.0).max(20.0));
            }
        }
        None
    }

    pub fn shatter_decoy(&mut self, idx: usize) {
        if idx >= self.decoys.len() {
            return;
        }
        let d = self.decoys.swap_remove(idx);
        for k in 0..10 {
            let a = (k as f32) * std::f32::consts::TAU / 10.0;
            self.fields.spawn_particle(
                d.x, d.y, a.cos() * 120.0, a.sin() * 110.0 - 20.0, 2.2, ParticleKind::Smoke, d.owner as i8,
            );
            self.fields.spawn_particle(
                d.x, d.y, a.cos() * 180.0, a.sin() * 180.0, 0.42, ParticleKind::Spark, d.owner as i8,
            );
        }
        if self.record_visual_events {
            self.clash_flashes.push(ClashFlash {
                x: d.x,
                y: d.y,
                radius: 34.0,
                color: [0.58, 0.80, 1.0],
                life: 0.25,
            });
            self.push_popup(d.x, d.y - 34.0, "ILLUSION!", [0.58, 0.82, 1.0], 1.05);
        }
    }

    #[inline]
    pub fn tether_end_a(&self, t: &TetherLink) -> (f32, f32) {
        if let Some(m) = self.mages.get(t.owner) {
            if t.has_wall && (t.target_mage.is_some() || t.target_chunk_idx.is_some()) {
                return (t.wall_x, t.wall_y);
            }
            (m.x, m.y)
        } else {
            (t.wall_x, t.wall_y)
        }
    }

    #[inline]
    pub fn tether_end_b(&self, t: &TetherLink) -> (f32, f32) {
        if let Some(tid) = t.target_mage {
            if let Some(m) = self.mages.get(tid) {
                return (m.x, m.y);
            }
        }
        if let Some(bi) = t.target_chunk_idx {
            if let Some(b) = self.boulders.get(bi) {
                return (b.x, b.y);
            }
        }
        (t.wall_x, t.wall_y)
    }

    fn attach_tether(
        &mut self,
        p: &Projectile,
        target_mage: Option<usize>,
        target_chunk_idx: Option<usize>,
        wall_hit: Option<(f32, f32)>,
    ) {
        // Max 1 active Tether per caster
        self.tethers.retain(|t| t.owner != p.owner);
        let dur = p.segment.duration_mult();
        let life = 3.5 * dur;
        let has_fire = p.segment.effects.contains(&Rune::Fire);
        let has_light = p.segment.effects.contains(&Rune::Lightning);
        let has_warp = p.segment.warp_origin || p.segment.effects.contains(&Rune::Warp);

        let (wx, wy, use_wall, tm, tc) = if let Some((hx, hy)) = wall_hit {
            // Check if an enemy mage is very near the wall point when Warp-pinning
            let near_enemy = self
                .mages
                .iter()
                .filter(|m| m.alive && m.id != p.owner)
                .map(|m| ((m.x - hx).powi(2) + (m.y - hy).powi(2), m.id))
                .filter(|(d2, _)| *d2 <= 105.0 * 105.0)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, id)| id);
            (hx, hy, true, near_enemy, None)
        } else if has_warp {
            (p.x, p.y, true, target_mage, target_chunk_idx)
        } else {
            (p.x, p.y, false, target_mage, target_chunk_idx)
        };

        self.tethers.push(TetherLink {
            owner: p.owner,
            target_mage: tm,
            target_chunk_idx: tc,
            wall_x: wx,
            wall_y: wy,
            has_wall: use_wall,
            max_dist: if wall_hit.is_some() && tm.is_none() { 130.0 } else { 170.0 },
            life,
            max_life: life,
            color: p.color,
            fire_conduct: if has_fire { life } else { 0.0 },
            lightning_conduct: if has_light { life } else { 0.0 },
            tick_cd: 0.0,
            tier: p.tier.max(1),
        });
    }

    fn spawn_cluster_submunitions(&mut self, p: &Projectile) {
        let mut child_seg = p.segment.clone();
        child_seg.cluster = false;
        child_seg.split_count = 0;
        let c_tier = p.segment.cluster_tier.max(1);
        let c_cnt: usize = match c_tier { 1 => 4, 2 => 5, 3 => 6, _ => 8 };
        for k in 0..c_cnt {
            let frac = if c_cnt > 1 { (k as f32) / ((c_cnt - 1) as f32) * 2.0 - 1.0 } else { 0.0 };
            let vx_k = frac * 195.0;
            let vy_k = -295.0 + frac.abs() * 80.0;
            self.projectiles.push(Projectile {
                kind: ProjectileKind::Bolt,
                owner: p.owner,
                x: (p.x + vx_k * 0.04).clamp(12.0, WORLD_W - 12.0),
                y: (p.y - 8.0).clamp(12.0, WORLD_H - 12.0),
                vx: vx_k,
                vy: vy_k,
                radius: 5.5,
                mass: 0.7,
                life: 1.4,
                max_life: 1.4,
                pulse_timer: 0.3,
                orbit_angle: 0.0,
                armed: true,
                bounces_left: 0,
                pierce_left: 0,
                homing: false,
                heavy_arc: true,
                segment: child_seg.clone(),
                tail_segments: Vec::new(),
                color: p.color,
                power_bonus: p.power_bonus * 0.38,
                cast_seq: p.cast_seq,
                target_x: p.target_x,
                target_y: p.target_y,
                phase_state: 0,
                state_timer: 0.0,
                stuck_mage: None,
                stuck_off_x: 0.0,
                stuck_off_y: 0.0,
                is_cluster_child: true,
                boomerang_hit_mask: 0,
                meteor_drop_y: 0.0,
                stuck_chunk_idx: None,
                portal_tp_cd: 0.0,
                tier: p.tier.max(c_tier),
                orbit_blocks_left: 0,
                trap_second_pulse: false,
                sticky_pulsed: false,
                passed_solid_wall: false,
                portal_split_done: false,
            });
        }
    }

    pub fn step_v35_entities(&mut self) {
        // 1. Decay timers on Stasis, Levitator, Anchor, Magnet, Prism
        if !self.stasis_fields.is_empty() {
            self.stasis_fields.retain_mut(|s| {
                s.life -= FIXED_DT;
                s.life > 0.0
            });
        }
        if !self.levitators.is_empty() {
            self.levitators.retain_mut(|l| {
                l.life -= FIXED_DT;
                l.life > 0.0
            });
        }
        if !self.anchors.is_empty() {
            self.anchors.retain_mut(|a| {
                a.life -= FIXED_DT;
                a.life > 0.0
            });
        }
        if !self.magnets.is_empty() {
            // Sync MagnetPoint on magnetized mages
            for m in &self.mages {
                if m.alive && m.statuses.magnetized_timer > 0.0 {
                    // nearest magnet belonging to anyone keeps updating position if close?
                }
            }
            self.magnets.retain_mut(|mp| {
                mp.life -= FIXED_DT;
                mp.life > 0.0
            });
        }
        if !self.prisms.is_empty() {
            self.prisms.retain_mut(|pr| {
                pr.life -= FIXED_DT;
                pr.refract_cd = (pr.refract_cd - FIXED_DT).max(0.0);
                pr.life > 0.0 && pr.hp > 0.0
            });
        }

        // 2. Step expanding Nova shockwave rings
        if !self.nova_waves.is_empty() {
            let mut n_idx = 0;
            while n_idx < self.nova_waves.len() {
                let mut nw = self.nova_waves[n_idx].clone();
                let dt_n = FIXED_DT * self.stasis_scale(nw.x, nw.y);
                nw.life -= dt_n;
                let t = (1.0 - (nw.life / nw.max_life.max(1e-4))).clamp(0.0, 1.0);
                nw.cur_r = 30.0 + (nw.max_r - 30.0) * t;
                let r2 = (nw.cur_r + MAGE_RADIUS).powi(2);

                if !nw.chunk_hit_done {
                    nw.chunk_hit_done = true;
                    for b in &mut self.boulders {
                        let dx = b.x - nw.x;
                        let dy = b.y - nw.y;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= nw.max_r * nw.max_r {
                            let d = d2.sqrt().max(1.0);
                            b.vx += (dx / d) * 480.0;
                            b.vy += (dy / d) * 320.0 - 150.0;
                            b.owner = nw.owner;
                            b.is_hurled = true;
                            b.on_ground_time = 0.0;
                        }
                    }
                    // Radial blast blows puddles & wind outward
                    self.fields.add_wind_impulse(nw.x, nw.y, nw.max_r, 0.0, -90.0, 460.0);
                    let nr2 = nw.max_r * nw.max_r;
                    for fpi in 0..self.fields.px.len() {
                        let dx = self.fields.px[fpi] - nw.x;
                        let dy = self.fields.py[fpi] - nw.y;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= nr2 && d2 > 1.0 {
                            let d = d2.sqrt();
                            self.fields.pvx[fpi] += (dx / d) * 360.0;
                            self.fields.pvy[fpi] += (dy / d) * 260.0 - 110.0;
                            self.fields.powner[fpi] = nw.owner as i8;
                        }
                    }
                }

                let mut hit_targets = Vec::new();
                for m in &self.mages {
                    if !m.alive || m.id == nw.owner {
                        continue;
                    }
                    let bit = 1u8 << (m.id.min(7) as u8);
                    if (nw.hit_mask & bit) != 0 {
                        continue;
                    }
                    let dx = m.x - nw.x;
                    let dy = m.y - nw.y;
                    if dx * dx + dy * dy <= r2 {
                        nw.hit_mask |= bit;
                        hit_targets.push((m.id, dx, dy));
                    }
                }

                for (tid, dx, dy) in hit_targets {
                    let d = (dx * dx + dy * dy).sqrt().max(1.0);
                    let ndx = dx / d;
                    let ndy = dy / d;
                    if let Some(m) = self.mages.get_mut(tid) {
                        let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                        m.vx += ndx * 460.0 * kb;
                        m.vy += ndy * 280.0 * kb - 160.0 * kb;
                        m.last_knockback_time = self.time;
                        m.last_hit_by = Some(nw.owner);
                    }
                    let Some((tx, ty)) = self.mages.get(tid).map(|m| (m.x, m.y)) else {
                        continue;
                    };
                    self.active_cast_seq = nw.cast_seq;
                    let hit_def = self.apply_segment_effects(
                        nw.owner,
                        &nw.segment,
                        tx,
                        ty,
                        ndx,
                        ndy,
                        Some(tid),
                        nw.power_bonus,
                    );
                    let tail = nw.tail_segments.clone();
                    let sm = if nw.segment.sticky { Some(tid) } else { None };
                    let (tx2, ty2) = self.mages.get(tid).map(|m| (m.x, m.y)).unwrap_or((tx, ty));
                    self.dispatch_tail_triggers_full(
                        nw.owner,
                        &tail,
                        tx2,
                        ty2,
                        ndx,
                        ndy,
                        false,
                        hit_def,
                        sm,
                        nw.power_bonus,
                    );
                    self.active_cast_seq = 0;
                }

                if nw.life <= 0.0 {
                    let finished = self.nova_waves.swap_remove(n_idx);
                    self.active_cast_seq = finished.cast_seq;
                    // Apply area effect at rim (e.g. Oil/Smoke/Fire/FrostSpike) even if no mage was inside
                    self.apply_segment_effects(
                        finished.owner,
                        &finished.segment,
                        finished.x,
                        finished.y,
                        1.0,
                        0.0,
                        None,
                        finished.power_bonus * 0.55,
                    );
                    self.dispatch_tail_triggers_full(
                        finished.owner,
                        &finished.tail_segments,
                        finished.x,
                        finished.y,
                        1.0,
                        0.0,
                        true,
                        false,
                        None,
                        finished.power_bonus,
                    );
                    self.active_cast_seq = 0;
                } else {
                    self.nova_waves[n_idx] = nw;
                    n_idx += 1;
                }
            }
        }

        // 3. Step Quake ground-crawling shockwaves
        if !self.quake_waves.is_empty() {
            let mut q_idx = 0;
            let mut q_debris = Vec::new();
            while q_idx < self.quake_waves.len() {
                let mut q = self.quake_waves[q_idx].clone();
                let adv = 1200.0 * FIXED_DT;
                let step = adv.min(q.remaining);
                q.remaining -= step;
                let nx = q.x + q.dir * step;
                if nx < 12.0 || nx >= WORLD_W - 12.0 {
                    self.quake_waves.swap_remove(q_idx);
                    continue;
                }
                // Surface-following height scan (+/- 28 px vertically)
                let mut found_y = None;
                for off in [-24.0_f32, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0] {
                    let cy = q.y + off;
                    if cy > 20.0
                        && cy < WORLD_H - 16.0
                        && !self.terrain.is_solid_world(nx, cy - 8.0)
                        && self.terrain.is_solid_world(nx, cy + 8.0)
                    {
                        found_y = Some(cy);
                        break;
                    }
                }
                let Some(ny) = found_y else {
                    self.quake_waves.swap_remove(q_idx);
                    continue;
                };
                q.x = nx;
                q.y = ny;
                q.step_acc += step;
                if q.step_acc >= 22.0 {
                    q.step_acc = 0.0;
                    let mat_under = self.terrain.get_world(q.x, q.y + 10.0);
                    if matches!(mat_under, Material::Stone | Material::Soil | Material::Wood | Material::CorrodedStone) {
                        self.terrain.carve_crater(q.x, q.y + 12.0, 18.0, 62, &mut q_debris);
                    }
                    self.fields.spawn_particle(
                        q.x,
                        q.y - 4.0,
                        q.dir * 80.0,
                        -195.0,
                        1.1,
                        ParticleKind::Debris,
                        q.owner as i8,
                    );
                }

                // Launch grounded mages upward (`vy -= 340`) & deal quake hit to enemies
                let mut q_hits = Vec::new();
                for m in &mut self.mages {
                    if !m.alive || !m.grounded {
                        continue;
                    }
                    if (m.x - q.x).abs() <= MAGE_RADIUS + 20.0 && (m.y + MAGE_RADIUS - q.y).abs() <= 34.0 {
                        let bit = 1u8 << (m.id.min(7) as u8);
                        if (q.hit_mask & bit) == 0 {
                            q.hit_mask |= bit;
                            m.vy -= 340.0;
                            m.grounded = false;
                            if m.id != q.owner {
                                m.last_hit_by = Some(q.owner);
                                m.last_knockback_time = self.time;
                                q_hits.push(m.id);
                            }
                        }
                    }
                }
                for tid in q_hits {
                    self.active_cast_seq = q.cast_seq;
                    self.apply_damage(tid, Some(q.owner), 18.0 * q.power);
                    self.active_cast_seq = 0;
                }

                if q.remaining <= 0.5 {
                    self.quake_waves.swap_remove(q_idx);
                } else {
                    self.quake_waves[q_idx] = q;
                    q_idx += 1;
                }
            }
        }

        // 4. Step DecoyIllusion clones
        if !self.decoys.is_empty() {
            let mut di = 0;
            while di < self.decoys.len() {
                let mut dc = self.decoys[di].clone();
                dc.life -= FIXED_DT;
                if dc.life <= 0.0 || dc.hp <= 0.0 || dc.y > WORLD_H + 50.0 {
                    self.shatter_decoy(di);
                    continue;
                }
                dc.vy += 880.0 * FIXED_DT;
                let nx = (dc.x + dc.vx * FIXED_DT).clamp(MAGE_RADIUS, WORLD_W - MAGE_RADIUS);
                if self.terrain.is_solid_world(nx + dc.facing * MAGE_RADIUS, dc.y) {
                    if dc.grounded && !self.terrain.is_solid_world(nx + dc.facing * MAGE_RADIUS, dc.y - 26.0) {
                        dc.vy = -340.0;
                        dc.grounded = false;
                    } else {
                        dc.vx = -dc.vx;
                        dc.facing = -dc.facing;
                    }
                } else {
                    dc.x = nx;
                }
                let ny = dc.y + dc.vy * FIXED_DT;
                if dc.vy >= 0.0 && self.terrain.is_solid_world(dc.x, ny + MAGE_RADIUS) {
                    let gy = ((ny + MAGE_RADIUS) / CELL_SIZE).floor();
                    dc.y = gy * CELL_SIZE - MAGE_RADIUS - 0.1;
                    dc.vy = 0.0;
                    dc.grounded = true;
                } else if dc.vy < 0.0 && self.terrain.is_solid_world(dc.x, ny - MAGE_RADIUS) {
                    dc.vy = 0.0;
                } else {
                    dc.y = ny;
                    dc.grounded = false;
                }
                self.decoys[di] = dc;
                di += 1;
            }
        }

        // 5. Step TetherLinks (elastic pull + Fire & Lightning conduction along wire!)
        if !self.tethers.is_empty() {
            let mut ti = 0;
            while ti < self.tethers.len() {
                let mut t = self.tethers[ti].clone();
                t.life -= FIXED_DT;
                t.fire_conduct = (t.fire_conduct - FIXED_DT).max(0.0);
                t.lightning_conduct = (t.lightning_conduct - FIXED_DT).max(0.0);
                t.tick_cd -= FIXED_DT;

                let owner_alive = self.mages.get(t.owner).map(|m| m.alive).unwrap_or(false);
                let target_alive = if let Some(tid) = t.target_mage {
                    self.mages.get(tid).map(|m| m.alive).unwrap_or(false)
                } else if let Some(bi) = t.target_chunk_idx {
                    bi < self.boulders.len()
                } else {
                    t.has_wall
                };

                if t.life <= 0.0 || !owner_alive || !target_alive {
                    self.tethers.swap_remove(ti);
                    continue;
                }

                let (ax, ay) = self.tether_end_a(&t);
                let (bx, by) = self.tether_end_b(&t);
                let dx = bx - ax;
                let dy = by - ay;
                let dist = (dx * dx + dy * dy).sqrt().max(1.0);
                if dist > t.max_dist {
                    let ux = dx / dist;
                    let uy = dy / dist;
                    let excess = (dist - t.max_dist).min(240.0);
                    let pull = 28.0 * excess * FIXED_DT;
                    if let Some(tid) = t.target_mage {
                        if t.has_wall {
                            if let Some(m) = self.mages.get_mut(tid) {
                                m.vx -= ux * pull * 1.35;
                                m.vy -= uy * pull * 1.35;
                                m.last_hit_by = Some(t.owner);
                                m.last_knockback_time = self.time;
                            }
                        } else {
                            if let Some(m) = self.mages.get_mut(tid) {
                                m.vx -= ux * pull;
                                m.vy -= uy * pull;
                                m.last_hit_by = Some(t.owner);
                                m.last_knockback_time = self.time;
                            }
                            if let Some(om) = self.mages.get_mut(t.owner) {
                                om.vx += ux * pull * 0.45;
                                om.vy += uy * pull * 0.45;
                            }
                        }
                    } else if let Some(bi) = t.target_chunk_idx {
                        if let Some(b) = self.boulders.get_mut(bi) {
                            b.vx -= ux * pull * 1.45;
                            b.vy -= uy * pull * 1.45 - 6.0;
                            b.owner = t.owner;
                            b.on_ground_time = 0.0;
                            b.is_hurled = true;
                        }
                    } else if t.has_wall {
                        if let Some(om) = self.mages.get_mut(t.owner) {
                            om.vx += ux * pull * 1.3;
                            om.vy += uy * pull * 1.3 - 8.0;
                        }
                    }
                }

                // Detect Fire/Lightning near either endpoint -> conduct down the entire wire!
                let (fa_x, fa_y) = ElementalFields::field_coords(ax, ay);
                let (fb_x, fb_y) = ElementalFields::field_coords(bx, by);
                let fa = fa_y * FIELD_W + fa_x;
                let fb = fb_y * FIELD_W + fb_x;
                if self.fields.fire_density[fa] > 0
                    || self.fields.blue_fire_density[fa] > 0
                    || self.fields.lava_density[fa] > 0
                    || self.fields.fire_density[fb] > 0
                    || self.fields.blue_fire_density[fb] > 0
                    || self.fields.lava_density[fb] > 0
                {
                    t.fire_conduct = t.fire_conduct.max(0.60);
                }

                if t.tick_cd <= 0.0 && (t.fire_conduct > 0.0 || t.lightning_conduct > 0.0) {
                    t.tick_cd = 0.20;
                    if t.lightning_conduct > 0.0 {
                        self.fields.lightning_arcs.push(crate::sim::LightningArc {
                            x0: ax, y0: ay, x1: bx, y1: by, life: 0.18, intensity: 0.95,
                        });
                        if let Some(tid) = t.target_mage {
                            self.apply_damage(tid, Some(t.owner), 4.5);
                        }
                    }
                    if t.fire_conduct > 0.0 {
                        for k in 1..=3 {
                            let s = k as f32 / 4.0;
                            self.fields.spawn_particle(
                                ax + dx * s, ay + dy * s, 0.0, -55.0, 0.55, ParticleKind::Fire, t.owner as i8,
                            );
                        }
                        if let Some(tid) = t.target_mage {
                            self.apply_damage(tid, Some(t.owner), 3.0);
                            if let Some(m) = self.mages.get_mut(tid) {
                                if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                    m.statuses.burning = m.statuses.burning.max(2.0);
                                }
                            }
                        }
                    }
                }

                self.tethers[ti] = t;
                ti += 1;
            }
        }
    }

    /// Steps all v3.7.0 Mythic entities: Obelisk, AstralEcho, BlackHole, Maelstrom,
    /// WorldSlash, Portal, Domain, Golem, plus active SpiritWalk & Devour timers.
    pub fn step_v37_entities(&mut self) {
        // 1. SpiritWalk & Devour active timers on mages
        let mut spirit_exits: Vec<(usize, f32, f32)> = Vec::new();
        let mut devour_pulses: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
        for idx in 0..self.mages.len() {
            if !self.mages[idx].alive {
                continue;
            }
            if self.mages[idx].statuses.spirit_walk_timer > 0.0 {
                self.mages[idx].statuses.spirit_walk_timer =
                    (self.mages[idx].statuses.spirit_walk_timer - FIXED_DT).max(0.0);
                if self.mages[idx].statuses.spirit_walk_timer <= 0.0 {
                    spirit_exits.push((idx, self.mages[idx].x, self.mages[idx].y));
                }
            }
            if self.mages[idx].statuses.devour_timer > 0.0 {
                let mx = self.mages[idx].x;
                let my = self.mages[idx].y;
                let ax = self.mages[idx].aim_angle.cos();
                let ay = self.mages[idx].aim_angle.sin();
                let mut gained_dmg = 0.0_f32;
                // Consume enemy projectiles in 68px 110-deg cone
                let mut pi = 0usize;
                while pi < self.projectiles.len() {
                    if self.projectiles[pi].owner != idx {
                        let fx = self.projectiles[pi].x - mx;
                        let fy = self.projectiles[pi].y - my;
                        let d2 = fx * fx + fy * fy;
                        if d2 <= 68.0 * 68.0 {
                            let d = d2.sqrt().max(1e-4);
                            if (fx / d) * ax + (fy / d) * ay >= 0.5736 {
                                let p = self.projectiles.swap_remove(pi);
                                gained_dmg += (16.0 * p.segment.power_mult()).clamp(8.0, 32.0);
                                continue;
                            }
                        }
                    }
                    pi += 1;
                }
                // Consume TerrainChunks in cone (88px so fast hurled chunks cannot tunnel)
                let mut bi = 0usize;
                while bi < self.boulders.len() {
                    if self.boulders[bi].owner != idx {
                        let fx = self.boulders[bi].x - mx;
                        let fy = self.boulders[bi].y - my;
                        let d2 = fx * fx + fy * fy;
                        if d2 <= 88.0 * 88.0 {
                            let d = d2.sqrt().max(1e-4);
                            if (fx / d) * ax + (fy / d) * ay >= 0.5736 {
                                let b = self.boulders[bi].clone();
                                self.remove_boulder_swap(bi);
                                gained_dmg += (10.0 * b.mass).clamp(6.0, 26.0);
                                continue;
                            }
                        }
                    }
                    bi += 1;
                }
                // Consume / rapidly drain enemy Zones in cone
                let mut zi = 0usize;
                while zi < self.zones.len() {
                    if self.zones[zi].owner != idx {
                        let fx = self.zones[zi].x - mx;
                        let fy = self.zones[zi].y - my;
                        let d2 = fx * fx + fy * fy;
                        if d2 <= (88.0 + self.zones[zi].radius * 0.5).powi(2) {
                            let d = d2.sqrt().max(1e-4);
                            if (fx / d) * ax + (fy / d) * ay >= 0.45 || d2 <= (self.zones[zi].radius + 24.0).powi(2) {
                                self.zones[zi].life -= FIXED_DT * 10.0;
                                gained_dmg += 2.5;
                                if self.zones[zi].life <= 0.0 {
                                    self.zones.swap_remove(zi);
                                    continue;
                                }
                            }
                        }
                    }
                    zi += 1;
                }
                // Consume fluid particles in cone
                for fpi in 0..self.fields.px.len() {
                    if self.fields.plife[fpi] <= 0.0 || self.fields.powner[fpi] == idx as i8 {
                        continue;
                    }
                    let fx = self.fields.px[fpi] - mx;
                    let fy = self.fields.py[fpi] - my;
                    let d2 = fx * fx + fy * fy;
                    if d2 <= 68.0 * 68.0 {
                        let d = d2.sqrt().max(1e-4);
                        if (fx / d) * ax + (fy / d) * ay >= 0.5736 {
                            self.fields.plife[fpi] = 0.0;
                            gained_dmg += 1.2;
                        }
                    }
                }
                if gained_dmg > 0.0 {
                    let m = &mut self.mages[idx];
                    let mp_add = (gained_dmg * 0.85).min((50.0 - m.statuses.devour_mana_gained).max(0.0));
                    m.statuses.devour_mana_gained += mp_add;
                    m.mana = (m.mana + mp_add).min(m.max_mana());
                    let hp_add = (gained_dmg * 0.55).min((35.0 - m.statuses.devour_hp_gained).max(0.0));
                    m.statuses.devour_hp_gained += hp_add;
                    m.statuses.devour_stored_dmg += gained_dmg;
                    if hp_add > 0.0 {
                        self.apply_heal(idx, hp_add);
                    }
                }
                self.mages[idx].statuses.devour_timer =
                    (self.mages[idx].statuses.devour_timer - FIXED_DT).max(0.0);
                if self.mages[idx].statuses.devour_timer <= 0.0 {
                    let stored = self.mages[idx].statuses.devour_stored_dmg;
                    self.mages[idx].statuses.devour_stored_dmg = 0.0;
                    if stored > 0.0 {
                        devour_pulses.push((idx, mx, my, ax, ay, stored));
                    }
                }
            }
        }
        let mut sw_debris = Vec::new();
        let sw_max_y = self.safe_mage_max_y();
        for (owner, raw_sx, raw_sy) in spirit_exits {
            let sx = raw_sx.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
            let sy_clamped = raw_sy.max(BORDER_MARGIN);
            let sy = if self.terrain.material_at_world(sx, sy_clamped) == Material::Bedrock
                || self.terrain.material_at_world(sx, sy_clamped + MAGE_RADIUS) == Material::Bedrock
            {
                sy_clamped.min(sw_max_y)
            } else {
                sy_clamped
            };
            if let Some(m) = self.mages.get_mut(owner) {
                m.x = sx;
                m.y = sy;
                if m.x <= BORDER_MARGIN && m.vx < 0.0 {
                    m.vx = (-m.vx * 0.35).min(380.0);
                } else if m.x >= WORLD_W - BORDER_MARGIN && m.vx > 0.0 {
                    m.vx = (-m.vx * 0.35).max(-380.0);
                }
                if m.y <= BORDER_MARGIN && m.vy < 0.0 {
                    m.vy = 0.0;
                }
            }
            if self.terrain.is_solid_world(sx, sy) {
                self.terrain.carve_crater(sx, sy, 34.0, 250, &mut sw_debris);
            }
            let mut hits = Vec::new();
            for m in &mut self.mages {
                if !m.alive || m.id == owner {
                    continue;
                }
                let dx = m.x - sx;
                let dy = m.y - sy;
                let d2 = dx * dx + dy * dy;
                if d2 <= 120.0 * 120.0 {
                    let d = d2.sqrt().max(1.0);
                    m.vx += (dx / d) * 340.0;
                    m.vy += (dy / d) * 200.0 - 110.0;
                    m.last_hit_by = Some(owner);
                    m.last_knockback_time = self.time;
                    hits.push(m.id);
                }
            }
            for tid in hits {
                self.apply_damage(tid, Some(owner), 12.0);
            }
            self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                x: sx, y: sy, radius: 52.0, color: [0.68, 0.94, 1.0], life: 0.28, max_life: 0.28,
            });
        }
        for (owner, mx, my, ax, ay, stored) in devour_pulses {
            let pulse_dmg = (stored * 0.65).clamp(12.0, 55.0);
            let px = mx + ax * 85.0;
            let py = my + ay * 85.0;
            let mut hits = Vec::new();
            for m in &mut self.mages {
                if !m.alive || m.id == owner {
                    continue;
                }
                let dx = m.x - px;
                let dy = m.y - py;
                if dx * dx + dy * dy <= 115.0 * 115.0 {
                    m.vx += ax * 360.0;
                    m.vy += ay * 220.0 - 100.0;
                    m.last_hit_by = Some(owner);
                    m.last_knockback_time = self.time;
                    hits.push(m.id);
                }
            }
            for tid in hits {
                self.apply_damage(tid, Some(owner), pulse_dmg);
            }
            self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                x: px, y: py, radius: 64.0, color: [0.88, 0.30, 0.82], life: 0.28, max_life: 0.28,
            });
            self.push_popup(px, py - 32.0, "DEVOUR BLAST!", [0.88, 0.30, 0.82], 1.15);
        }

        // 2. Obelisk auto-turrets
        if !self.obelisks.is_empty() {
            let mut oi = 0usize;
            while oi < self.obelisks.len() {
                self.obelisks[oi].life -= FIXED_DT;
                self.obelisks[oi].fire_timer -= FIXED_DT;
                if self.obelisks[oi].life <= 0.0
                    || self.obelisks[oi].hp <= 0.0
                    || self.obelisks[oi].shots_left == 0
                {
                    let dead_ob = self.obelisks.swap_remove(oi);
                    if dead_ob.tier >= 4 {
                        self.active_cast_seq = dead_ob.cast_seq;
                        self.apply_segment_effects(dead_ob.owner, &dead_ob.segment, dead_ob.x, dead_ob.y, 0.0, -1.0, None, 0.85);
                        self.active_cast_seq = 0;
                    }
                    continue;
                }
                if self.obelisks[oi].fire_timer <= 0.0 {
                    let ob = self.obelisks[oi].clone();
                    let mut best_target: Option<(f32, f32)> = None;
                    let mut best_d2 = 900.0 * 900.0;
                    for m in &self.mages {
                        if !m.alive || m.id == ob.owner {
                            continue;
                        }
                        if self.mode.is_team_mode() && m.team == ob.team {
                            continue;
                        }
                        let occluded = crate::rl::spatial::is_smoke_occluded(&self.fields, ob.x, ob.y, m.x, m.y)
                            && !self.has_arcane_domain_reveal(ob.team, m.x, m.y);
                        if occluded {
                            continue;
                        }
                        let d2 = (m.x - ob.x).powi(2) + (m.y - ob.y).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_target = Some((m.x, m.y));
                        }
                    }
                    if let Some((tx, ty)) = best_target {
                        let dx = tx - ob.x;
                        let dy = ty - ob.y;
                        let l = (dx * dx + dy * dy).sqrt().max(1.0);
                        let ndx = dx / l;
                        let ndy = dy / l;
                        self.obelisks[oi].shots_left -= 1;
                        self.obelisks[oi].fire_timer = match ob.tier { 1 => 1.0, 2 => 0.85, 3 => 0.72, _ => 0.60 };
                        self.active_cast_seq = ob.cast_seq;
                        self.execute_segment(
                            ob.owner,
                            ob.segment,
                            ob.tail_segments,
                            ob.x,
                            ob.y,
                            ndx,
                            ndy,
                            tx,
                            ty,
                            0.78,
                        );
                        self.active_cast_seq = 0;
                    } else {
                        self.obelisks[oi].fire_timer = 0.20;
                    }
                }
                oi += 1;
            }
        }

        // 3. AstralEcho delayed replays
        if !self.astral_echoes.is_empty() {
            let mut ei = 0usize;
            while ei < self.astral_echoes.len() {
                self.astral_echoes[ei].delay -= FIXED_DT;
                if self.astral_echoes[ei].delay <= 0.0 {
                    let echo = self.astral_echoes.swap_remove(ei);
                    if let Some(m) = self.mages.get(echo.owner) {
                        if m.alive {
                            let (tx, ty) = (m.aim_x, m.aim_y);
                            let dx = tx - echo.x;
                            let dy = ty - echo.y;
                            let l = (dx * dx + dy * dy).sqrt().max(1.0);
                            self.active_cast_seq = echo.cast_seq;
                            self.execute_segment(
                                echo.owner,
                                echo.segment,
                                echo.tail_segments,
                                echo.x,
                                echo.y,
                                dx / l,
                                dy / l,
                                tx,
                                ty,
                                echo.power_mult.max(0.85),
                            );
                            self.active_cast_seq = 0;
                            self.push_popup(echo.x, echo.y - 34.0, "ECHO!", [0.96, 0.82, 0.36], 1.05);
                        }
                    }
                } else {
                    ei += 1;
                }
            }
        }

        // 4. BlackHole entities (gravity pull + devour terrain/chunks/fluids/projectiles -> Supernova!)
        if !self.black_holes.is_empty() {
            let mut bhi = 0usize;
            let mut bh_debris = Vec::new();
            while bhi < self.black_holes.len() {
                let mut bh = self.black_holes[bhi].clone();
                bh.life -= FIXED_DT;
                bh.x = (bh.x + bh.vx * FIXED_DT).clamp(40.0, WORLD_W - 40.0);
                bh.y = (bh.y + bh.vy * FIXED_DT).clamp(40.0, self.terrain.playable_max_y() - 24.0);
                bh.eat_tick = bh.eat_tick.wrapping_add(1);
                let pull_r2 = bh.pull_radius * bh.pull_radius;
                let eat_r = bh.radius + 10.0;
                let eat_r2 = eat_r * eat_r;

                // Pull mages inward
                for m in &mut self.mages {
                    if !m.alive || m.id == bh.owner || m.statuses.spirit_walk_timer > 0.0 {
                        continue;
                    }
                    let dx = bh.x - m.x;
                    let dy = bh.y - m.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 > 4.0 && d2 <= pull_r2 {
                        let d = d2.sqrt();
                        let pull = 620.0 * (1.0 - d / bh.pull_radius).max(0.25);
                        m.vx += (dx / d) * pull * FIXED_DT;
                        m.vy += (dy / d) * pull * FIXED_DT;
                        m.last_hit_by = Some(bh.owner);
                        m.last_knockback_time = self.time;
                    }
                }
                // Literally eat solid TerrainGrid (except Bedrock) every 3 ticks
                if bh.eat_tick % 3 == 0 {
                    let eaten = self.terrain.carve_crater(bh.x, bh.y, eat_r, 250, &mut bh_debris);
                    if eaten > 0 {
                        bh.absorbed_mass = (bh.absorbed_mass + eaten as f32 * 0.35).min(100.0);
                    }
                }
                // Pull & absorb TerrainChunks
                let mut bi = 0usize;
                while bi < self.boulders.len() {
                    let dx = bh.x - self.boulders[bi].x;
                    let dy = bh.y - self.boulders[bi].y;
                    let d2 = dx * dx + dy * dy;
                    let ar = bh.radius + self.boulders[bi].radius;
                    if d2 <= ar * ar {
                        let m_add = (self.boulders[bi].mass * 5.0).min(20.0);
                        bh.absorbed_mass = (bh.absorbed_mass + m_add).min(100.0);
                        self.remove_boulder_swap(bi);
                        continue;
                    } else if d2 <= pull_r2 {
                        let d = d2.sqrt().max(1.0);
                        self.boulders[bi].vx += (dx / d) * 760.0 * FIXED_DT;
                        self.boulders[bi].vy += (dy / d) * 760.0 * FIXED_DT;
                    }
                    bi += 1;
                }
                // Pull & absorb enemy projectiles
                let mut pi = 0usize;
                while pi < self.projectiles.len() {
                    if self.projectiles[pi].owner != bh.owner {
                        let dx = bh.x - self.projectiles[pi].x;
                        let dy = bh.y - self.projectiles[pi].y;
                        let d2 = dx * dx + dy * dy;
                        let ar = bh.radius + self.projectiles[pi].radius + 10.0;
                        if d2 <= ar * ar {
                            bh.absorbed_mass = (bh.absorbed_mass + 6.0).min(100.0);
                            self.projectiles.swap_remove(pi);
                            continue;
                        } else if d2 <= pull_r2 {
                            let d = d2.sqrt().max(1.0);
                            self.projectiles[pi].vx += (dx / d) * 850.0 * FIXED_DT;
                            self.projectiles[pi].vy += (dy / d) * 850.0 * FIXED_DT;
                        }
                    }
                    pi += 1;
                }
                // Pull & absorb fluid particles
                for fpi in 0..self.fields.px.len() {
                    if self.fields.plife[fpi] <= 0.0 {
                        continue;
                    }
                    let dx = bh.x - self.fields.px[fpi];
                    let dy = bh.y - self.fields.py[fpi];
                    let d2 = dx * dx + dy * dy;
                    if d2 <= eat_r2 {
                        self.fields.plife[fpi] = 0.0;
                        bh.absorbed_mass = (bh.absorbed_mass + 0.25).min(100.0);
                    } else if d2 <= pull_r2 {
                        let d = d2.sqrt().max(1.0);
                        self.fields.pvx[fpi] += (dx / d) * 520.0 * FIXED_DT;
                        self.fields.pvy[fpi] += (dy / d) * 520.0 * FIXED_DT;
                    }
                }

                // Drain / devour enemy Zones & damage enemy Obelisks inside BlackHole
                let mut zi = 0usize;
                while zi < self.zones.len() {
                    if self.zones[zi].owner != bh.owner {
                        let zd2 = (bh.x - self.zones[zi].x).powi(2) + (bh.y - self.zones[zi].y).powi(2);
                        let eat_zr = eat_r + self.zones[zi].radius * 0.5;
                        if zd2 <= eat_zr * eat_zr {
                            bh.absorbed_mass = (bh.absorbed_mass + 8.0).min(100.0);
                            self.zones.swap_remove(zi);
                            continue;
                        } else if zd2 <= pull_r2 {
                            self.zones[zi].life -= FIXED_DT * 4.5;
                        }
                    }
                    zi += 1;
                }
                for ob in &mut self.obelisks {
                    if ob.owner != bh.owner {
                        let od2 = (bh.x - ob.x).powi(2) + (bh.y - ob.y).powi(2);
                        if od2 <= pull_r2 {
                            ob.hp -= 35.0 * FIXED_DT;
                        }
                    }
                }

                if bh.life <= 0.0 {
                    // Supernova detonation! (also evaporates Water into Steam & dries mages)
                    self.black_holes.swap_remove(bhi);
                    let nova_r = 120.0 + bh.absorbed_mass * 1.4;
                    self.evaporate_water_in_radius(bh.x, bh.y, nova_r, None);
                    for m in &mut self.mages {
                        if m.alive && (m.x - bh.x).powi(2) + (m.y - bh.y).powi(2) <= nova_r * nova_r {
                            m.statuses.wet = 0.0;
                        }
                    }
                    let nova_dmg = 24.0 + bh.absorbed_mass * 0.65;
                    let mut hits = Vec::new();
                    for m in &mut self.mages {
                        if !m.alive || m.id == bh.owner || m.statuses.spirit_walk_timer > 0.0 {
                            continue;
                        }
                        let dx = m.x - bh.x;
                        let dy = m.y - bh.y;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= nova_r * nova_r {
                            let d = d2.sqrt().max(1.0);
                            let fall = (1.0 - 0.55 * (d / nova_r)).clamp(0.45, 1.0);
                            m.vx += (dx / d) * (420.0 + bh.absorbed_mass * 2.5) * fall;
                            m.vy += (dy / d) * (320.0 + bh.absorbed_mass * 2.0) * fall - 140.0;
                            m.last_hit_by = Some(bh.owner);
                            m.last_knockback_time = self.time;
                            hits.push((m.id, nova_dmg * fall));
                        }
                    }
                    self.active_cast_seq = bh.cast_seq;
                    for (tid, dmg) in hits {
                        self.apply_damage(tid, Some(bh.owner), dmg);
                    }
                    self.active_cast_seq = 0;
                    for k in 0..16 {
                        let a = (k as f32) * std::f32::consts::TAU / 16.0;
                        self.fields.spawn_particle(
                            bh.x, bh.y, a.cos() * 340.0, a.sin() * 340.0 - 60.0,
                            1.1, if k % 2 == 0 { ParticleKind::Debris } else { ParticleKind::Spark },
                            bh.owner as i8,
                        );
                    }
                    self.push_popup(bh.x, bh.y - 40.0, "SUPERNOVA!", [0.82, 0.45, 1.0], 1.38);
                    self.add_shake(14.0);
                } else {
                    self.black_holes[bhi] = bh;
                    bhi += 1;
                }
            }
        }

        // 5. Maelstrom roaming tornadoes with dynamic elemental mutation
        if !self.maelstroms.is_empty() {
            let mut mi = 0usize;
            while mi < self.maelstroms.len() {
                let mut ms = self.maelstroms[mi].clone();
                ms.life -= FIXED_DT;
                ms.tick_cd -= FIXED_DT;
                if ms.life <= 0.0 {
                    self.maelstroms.swap_remove(mi);
                    continue;
                }
                let nx = ms.x + ms.dir * 135.0 * FIXED_DT;
                if nx < 48.0 || nx > WORLD_W - 48.0 || self.terrain.is_solid_world(nx + ms.dir * 20.0, ms.y - 24.0) {
                    ms.dir = -ms.dir;
                } else {
                    ms.x = nx;
                    if let Some(sy) = self.find_surface_y_near(ms.x, ms.y) {
                        ms.y = sy;
                    }
                }
                // Suck particles upward & mutate element!
                for fpi in 0..self.fields.px.len() {
                    if self.fields.plife[fpi] <= 0.0 {
                        continue;
                    }
                    let px = self.fields.px[fpi];
                    let py = self.fields.py[fpi];
                    if (px - ms.x).abs() <= ms.radius && py <= ms.y + 12.0 && py >= ms.y - ms.height {
                        self.fields.pvx[fpi] += (ms.x - px) * 5.0 * FIXED_DT;
                        self.fields.pvy[fpi] -= 680.0 * FIXED_DT;
                        match self.fields.pkind[fpi] {
                            ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::Oil | ParticleKind::Lava => {
                                ms.element = 1;
                            }
                            ParticleKind::Water => {
                                if ms.element == 0 { ms.element = 2; }
                            }
                            ParticleKind::Acid => {
                                ms.element = 3;
                            }
                            _ => {}
                        }
                    }
                }
                // Lift TerrainChunks
                for b in &mut self.boulders {
                    if (b.x - ms.x).abs() <= ms.radius + b.radius && b.y <= ms.y + 12.0 && b.y >= ms.y - ms.height {
                        b.vx += (ms.x - b.x) * 4.0 * FIXED_DT;
                        b.vy -= 720.0 * FIXED_DT;
                        b.on_ground_time = 0.0;
                    }
                }
                // Lift mages
                let mut m_hits = Vec::new();
                for m in &mut self.mages {
                    if !m.alive || m.id == ms.owner || m.statuses.spirit_walk_timer > 0.0 {
                        continue;
                    }
                    if (m.x - ms.x).abs() <= ms.radius + MAGE_RADIUS && m.y <= ms.y + 16.0 && m.y >= ms.y - ms.height {
                        m.vx += (ms.x - m.x) * 3.5 * FIXED_DT;
                        m.vy -= 620.0 * FIXED_DT;
                        m.grounded = false;
                        m.last_hit_by = Some(ms.owner);
                        m.last_knockback_time = self.time;
                        if ms.tick_cd <= 0.0 {
                            m_hits.push(m.id);
                        }
                    }
                }
                if ms.tick_cd <= 0.0 {
                    ms.tick_cd = 0.35;
                    self.active_cast_seq = ms.cast_seq;
                    for tid in m_hits {
                        match ms.element {
                            1 => {
                                self.apply_damage(tid, Some(ms.owner), 8.5);
                                if let Some(m) = self.mages.get_mut(tid) {
                                    if m.statuses.shield_hp <= 0.0 && m.statuses.cleanse_immunity <= 0.0 {
                                        m.statuses.burning = m.statuses.burning.max(3.0);
                                    }
                                }
                            }
                            2 => {
                                self.apply_damage(tid, Some(ms.owner), 10.5);
                            }
                            3 => {
                                self.apply_damage(tid, Some(ms.owner), 9.0);
                                if let Some(m) = self.mages.get_mut(tid) {
                                    if m.statuses.shield_hp <= 0.0 && m.statuses.cleanse_immunity <= 0.0 {
                                        m.statuses.corroded = m.statuses.corroded.max(3.0);
                                    }
                                }
                            }
                            _ => {
                                self.apply_damage(tid, Some(ms.owner), 4.5);
                            }
                        }
                    }
                    if ms.element == 2 {
                        // Storm Maelstrom arcs lightning to nearest enemy within 180px
                        let mut arc_t = None;
                        for m in &self.mages {
                            if m.alive && m.id != ms.owner && (m.x - ms.x).powi(2) + (m.y - (ms.y - 70.0)).powi(2) <= 180.0 * 180.0 {
                                arc_t = Some((m.id, m.x, m.y));
                                break;
                            }
                        }
                        if let Some((tid, tx, ty)) = arc_t {
                            self.fields.lightning_arcs.push(crate::sim::LightningArc {
                                x0: ms.x, y0: ms.y - 70.0, x1: tx, y1: ty, life: 0.22, intensity: 1.0,
                            });
                            self.apply_damage(tid, Some(ms.owner), 9.0);
                        }
                    } else if ms.element == 1 {
                        self.fields.spawn_particle(ms.x, ms.y - 50.0, ms.dir * 60.0, -140.0, 0.7, ParticleKind::Fire, ms.owner as i8);
                    } else if ms.element == 3 {
                        self.fields.spawn_particle(ms.x, ms.y - 50.0, ms.dir * 60.0, -120.0, 0.8, ParticleKind::Acid, ms.owner as i8);
                    }
                    self.active_cast_seq = 0;
                }
                self.maelstroms[mi] = ms;
                mi += 1;
            }
        }

        // 6. WorldSlash telegraph -> dimensional cut!
        if !self.world_slashes.is_empty() {
            let mut wi = 0usize;
            while wi < self.world_slashes.len() {
                if !self.world_slashes[wi].triggered {
                    self.world_slashes[wi].telegraph -= FIXED_DT;
                    if self.world_slashes[wi].telegraph <= 0.0 {
                        self.world_slashes[wi].triggered = true;
                        let ws = self.world_slashes[wi].clone();
                        // Slice 10px corridor through solid TerrainGrid (ignoring Bedrock -> triggers Structural Collapse!)
                        self.terrain.carve_line(ws.x0, ws.y0, ws.x1, ws.y1, 5.0);
                        if self.record_visual_events {
                            for frac in [0.25_f32, 0.50, 0.75] {
                                let sx = ws.x0 + (ws.x1 - ws.x0) * frac;
                                let sy = ws.y0 + (ws.y1 - ws.y0) * frac;
                                self.push_vfx(crate::sim::VisualEvent::TerrainImpact {
                                    x: sx,
                                    y: sy,
                                    radius: 30.0,
                                    kind: 3,
                                    life: 0.05,
                                });
                            }
                        }
                        // Slice enemy BarrierDomes & enemy projectiles along the line
                        let seg_dist2 = |px: f32, py: f32| -> f32 {
                            let vx = ws.x1 - ws.x0;
                            let vy = ws.y1 - ws.y0;
                            let l2 = (vx * vx + vy * vy).max(1.0);
                            let t = (((px - ws.x0) * vx + (py - ws.y0) * vy) / l2).clamp(0.0, 1.0);
                            let cx = ws.x0 + vx * t;
                            let cy = ws.y0 + vy * t;
                            (px - cx).powi(2) + (py - cy).powi(2)
                        };
                        self.zones.retain(|z| {
                            !(z.owner != ws.owner && seg_dist2(z.x, z.y) <= (z.radius + 14.0).powi(2))
                        });
                        self.projectiles.retain(|p| {
                            !(p.owner != ws.owner && seg_dist2(p.x, p.y) <= (p.radius + 14.0).powi(2))
                        });
                        let mut bi_ws = 0usize;
                        while bi_ws < self.boulders.len() {
                            if self.boulders[bi_ws].owner != ws.owner
                                && seg_dist2(self.boulders[bi_ws].x, self.boulders[bi_ws].y)
                                    <= (self.boulders[bi_ws].radius + 18.0).powi(2)
                            {
                                let bx = self.boulders[bi_ws].x;
                                let by = self.boulders[bi_ws].y;
                                self.remove_boulder_swap(bi_ws);
                                for k in 0..8 {
                                    let a = (k as f32) * std::f32::consts::TAU / 8.0;
                                    self.fields.spawn_particle(
                                        bx, by, a.cos() * 210.0, a.sin() * 210.0 - 50.0,
                                        1.0, ParticleKind::Debris, ws.owner as i8,
                                    );
                                }
                                continue;
                            }
                            bi_ws += 1;
                        }
                        for g in &mut self.golems {
                            if g.owner != ws.owner && seg_dist2(g.x, g.y) <= (g.radius + 14.0).powi(2) {
                                g.hp -= 38.0 * ws.power;
                            }
                        }
                        for ob in &mut self.obelisks {
                            if ob.owner != ws.owner && seg_dist2(ob.x, ob.y) <= (ob.radius + 14.0).powi(2) {
                                ob.hp -= 65.0 * ws.power;
                            }
                        }
                        if let Some(ref cr) = self.arcane_crystal {
                            if cr.active && seg_dist2(cr.x, cr.y) <= (cr.radius + 14.0).powi(2) {
                                self.damage_arcane_crystal(Some(ws.owner), 36.0 * ws.power);
                            }
                        }
                        let mut hits = Vec::new();
                        for m in &self.mages {
                            if !m.alive || m.id == ws.owner || m.statuses.spirit_walk_timer > 0.0 {
                                continue;
                            }
                            if seg_dist2(m.x, m.y) <= (MAGE_RADIUS + 16.0).powi(2) {
                                hits.push(m.id);
                            }
                        }
                        self.active_cast_seq = ws.cast_seq;
                        for tid in hits {
                            self.apply_damage(tid, Some(ws.owner), 34.0 * ws.power);
                        }
                        self.active_cast_seq = 0;
                        self.add_shake(11.0);
                    }
                    wi += 1;
                } else {
                    self.world_slashes[wi].fade -= FIXED_DT;
                    if self.world_slashes[wi].fade <= 0.0 {
                        self.world_slashes.swap_remove(wi);
                    } else {
                        wi += 1;
                    }
                }
            }
        }

        // 7. PortalPairs (bidirectional momentum-preserving teleport with 0.25s per-entity CD)
        if !self.portals.is_empty() {
            let mut pi = 0usize;
            while pi < self.portals.len() {
                self.portals[pi].life -= FIXED_DT;
                if self.portals[pi].life <= 0.0 {
                    self.portals.swap_remove(pi);
                    continue;
                }
                let pp = self.portals[pi].clone();
                let r2 = pp.radius * pp.radius;
                let p_max_y = self.safe_mage_max_y();
                // Teleport mages (strictly clamped inside invisible arena bounds)
                for m in &mut self.mages {
                    if !m.alive || m.statuses.portal_tp_cd > 0.0 {
                        continue;
                    }
                    let da2 = (m.x - pp.ax).powi(2) + (m.y - pp.ay).powi(2);
                    let db2 = (m.x - pp.bx).powi(2) + (m.y - pp.by).powi(2);
                    if da2 <= r2 {
                        m.x = pp.bx.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                        m.y = pp.by.clamp(BORDER_MARGIN, p_max_y);
                        m.statuses.portal_tp_cd = 0.25;
                    } else if db2 <= r2 {
                        m.x = pp.ax.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                        m.y = pp.ay.clamp(BORDER_MARGIN, p_max_y);
                        m.statuses.portal_tp_cd = 0.25;
                    }
                }
                // Teleport projectiles (T2+ boosts speed/power, T4 splits once with portal_split_done lock!)
                let mut portal_splits: Vec<Projectile> = Vec::new();
                let p_spd_mult = match pp.tier { 1 => 1.0, 2 => 1.18, 3 => 1.28, _ => 1.35 };
                let p_pwr_mult = match pp.tier { 1 => 1.0, 2 => 1.12, 3 => 1.20, _ => 1.25 };
                for p in &mut self.projectiles {
                    if p.portal_tp_cd > 0.0 || matches!(p.kind, ProjectileKind::Orbit | ProjectileKind::RuneTrap) {
                        continue;
                    }
                    let da2 = (p.x - pp.ax).powi(2) + (p.y - pp.ay).powi(2);
                    let db2 = (p.x - pp.bx).powi(2) + (p.y - pp.by).powi(2);
                    let exited = if da2 <= r2 {
                        p.x = pp.bx;
                        p.y = pp.by;
                        true
                    } else if db2 <= r2 {
                        p.x = pp.ax;
                        p.y = pp.ay;
                        true
                    } else {
                        false
                    };
                    if exited {
                        p.portal_tp_cd = 0.25;
                        p.vx *= p_spd_mult;
                        p.vy *= p_spd_mult;
                        p.power_bonus = (p.power_bonus * p_pwr_mult).min(3.5);
                        if pp.tier >= 4 && !p.portal_split_done && portal_splits.len() < 4 {
                            p.portal_split_done = true;
                            let mut dup = p.clone();
                            let ang = 0.14_f32;
                            let (ca, sa) = (ang.cos(), ang.sin());
                            let nvx = dup.vx * ca - dup.vy * sa;
                            let nvy = dup.vx * sa + dup.vy * ca;
                            dup.vx = nvx;
                            dup.vy = nvy;
                            dup.power_bonus *= 0.65;
                            dup.portal_split_done = true;
                            portal_splits.push(dup);
                        }
                    }
                }
                for ps in portal_splits {
                    if self.projectiles.len() < 128 {
                        self.projectiles.push(ps);
                    }
                }
                // Teleport TerrainChunks
                for b in &mut self.boulders {
                    if b.portal_tp_cd > 0.0 {
                        continue;
                    }
                    let da2 = (b.x - pp.ax).powi(2) + (b.y - pp.ay).powi(2);
                    let db2 = (b.x - pp.bx).powi(2) + (b.y - pp.by).powi(2);
                    if da2 <= r2 {
                        b.x = pp.bx;
                        b.y = pp.by;
                        b.portal_tp_cd = 0.25;
                    } else if db2 <= r2 {
                        b.x = pp.ax;
                        b.y = pp.ay;
                        b.portal_tp_cd = 0.25;
                    }
                }
                // Teleport fluid particles (Water/Lava/Acid/Oil), offsetting outside exit radius to avoid ping-pong
                for fpi in 0..self.fields.px.len() {
                    if self.fields.plife[fpi] <= 0.0 {
                        continue;
                    }
                    if !matches!(
                        self.fields.pkind[fpi],
                        ParticleKind::Water | ParticleKind::Lava | ParticleKind::Acid | ParticleKind::Oil
                    ) {
                        continue;
                    }
                    let fx = self.fields.px[fpi];
                    let fy = self.fields.py[fpi];
                    let da2 = (fx - pp.ax).powi(2) + (fy - pp.ay).powi(2);
                    let db2 = (fx - pp.bx).powi(2) + (fy - pp.by).powi(2);
                    if da2 <= r2 || db2 <= r2 {
                        let (ex, ey) = if da2 <= r2 { (pp.bx, pp.by) } else { (pp.ax, pp.ay) };
                        let vx = self.fields.pvx[fpi];
                        let vy = self.fields.pvy[fpi];
                        let spd = (vx * vx + vy * vy).sqrt();
                        let (ox, oy) = if spd > 10.0 {
                            (vx / spd * (pp.radius + 12.0), vy / spd * (pp.radius + 12.0))
                        } else {
                            (0.0, pp.radius + 12.0)
                        };
                        self.fields.px[fpi] = (ex + ox).clamp(12.0, WORLD_W - 12.0);
                        self.fields.py[fpi] = (ey + oy).clamp(12.0, WORLD_H - 12.0);
                    }
                }
                pi += 1;
            }
        }

        // 8. DomainField elemental laws (Fire boiling/BlueFire, Lightning sky bolts)
        if !self.domains.is_empty() {
            let mut di = 0usize;
            while di < self.domains.len() {
                self.domains[di].life -= FIXED_DT;
                if self.domains[di].life <= 0.0 {
                    self.domains.swap_remove(di);
                    continue;
                }
                let dom = self.domains[di].clone();
                let r2 = dom.radius * dom.radius;
                if dom.elem == 3 {
                    // Fire Domain: Water -> Steam, Fire -> BlueFire
                    for fpi in 0..self.fields.px.len() {
                        if self.fields.plife[fpi] <= 0.0 {
                            continue;
                        }
                        if (self.fields.px[fpi] - dom.x).powi(2) + (self.fields.py[fpi] - dom.y).powi(2) <= r2 {
                            match self.fields.pkind[fpi] {
                                ParticleKind::Water => {
                                    self.fields.pkind[fpi] = ParticleKind::Steam;
                                    self.fields.pvy[fpi] -= 90.0;
                                }
                                ParticleKind::Fire => {
                                    self.fields.pkind[fpi] = ParticleKind::BlueFire;
                                }
                                _ => {}
                            }
                        }
                    }
                } else if dom.elem == 4 {
                    self.domains[di].bolt_timer -= FIXED_DT;
                    if self.domains[di].bolt_timer <= 0.0 {
                        self.domains[di].bolt_timer = 0.9;
                        // Strike highest enemy mage or highest metallic chunk inside domain
                        let mut best_pt: Option<(f32, f32)> = None;
                        let mut best_y = WORLD_H + 100.0;
                        for m in &self.mages {
                            if !m.alive || m.id == dom.owner {
                                continue;
                            }
                            if self.mode.is_team_mode() && m.team == dom.team {
                                continue;
                            }
                            if (m.x - dom.x).powi(2) + (m.y - dom.y).powi(2) <= r2 && m.y < best_y {
                                best_y = m.y;
                                best_pt = Some((m.x, m.y));
                            }
                        }
                        if best_pt.is_none() {
                            for b in &self.boulders {
                                if b.material == Material::Metal
                                    && (b.x - dom.x).powi(2) + (b.y - dom.y).powi(2) <= r2
                                    && b.y < best_y
                                {
                                    best_y = b.y;
                                    best_pt = Some((b.x, b.y));
                                }
                            }
                        }
                        if let Some((bx, by)) = best_pt {
                            self.fields.lightning_arcs.push(crate::sim::LightningArc {
                                x0: bx, y0: (by - 280.0).max(10.0), x1: bx, y1: by, life: 0.25, intensity: 1.0,
                            });
                            self.active_cast_seq = dom.cast_seq;
                            self.trigger_lightning_strike(bx, by, 16.0, Some(dom.owner));
                            self.active_cast_seq = 0;
                        }
                    }
                }
                di += 1;
            }
        }

        // 9. Golem autonomous constructs
        if !self.golems.is_empty() {
            let mut gi = 0usize;
            while gi < self.golems.len() {
                let mut g = self.golems[gi].clone();
                g.life -= FIXED_DT;
                g.attack_cd = (g.attack_cd - FIXED_DT).max(0.0);
                if g.life <= 0.0 || g.hp <= 0.0 || g.y > WORLD_H + 24.0 {
                    // Shatter into elemental debris on death
                    let pk = match g.material {
                        Material::Ice => ParticleKind::IceShard,
                        Material::Metal => ParticleKind::Spark,
                        _ => ParticleKind::Debris,
                    };
                    for k in 0..12 {
                        let a = (k as f32) * std::f32::consts::TAU / 12.0;
                        self.fields.spawn_particle(
                            g.x, g.y, a.cos() * 210.0, a.sin() * 180.0 - 80.0,
                            1.2, pk, g.owner as i8,
                        );
                    }
                    self.golems.swap_remove(gi);
                    continue;
                }
                // Find nearest enemy mage
                let mut target: Option<(usize, f32, f32)> = None;
                let mut best_d2 = 1600.0 * 1600.0;
                for m in &self.mages {
                    if !m.alive || m.id == g.owner {
                        continue;
                    }
                    if self.mode.is_team_mode() && m.team == g.team {
                        continue;
                    }
                    let d2 = (m.x - g.x).powi(2) + (m.y - g.y).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        target = Some((m.id, m.x, m.y));
                    }
                }
                if let Some((tid, tx, ty)) = target {
                    let dx = tx - g.x;
                    let dir = if dx.abs() > 8.0 { dx.signum() } else { 0.0 };
                    g.vx += (dir * 230.0 - g.vx) * (6.0 * FIXED_DT).min(1.0);
                    if g.grounded && (ty < g.y - 48.0 || self.terrain.is_solid_world(g.x + dir * (g.radius + 10.0), g.y)) {
                        g.vy = -440.0;
                        g.grounded = false;
                    }
                    // Ram enemy on contact
                    if g.attack_cd <= 0.0 && best_d2 <= (g.radius + MAGE_RADIUS + 6.0).powi(2) {
                        g.attack_cd = 0.90;
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = if m.statuses.shield_hp > 0.0 { 0.4 } else { 1.0 };
                            m.vx += dir * 420.0 * kb;
                            m.vy -= 180.0 * kb;
                            m.last_hit_by = Some(g.owner);
                            m.last_knockback_time = self.time;
                        }
                        self.active_cast_seq = g.cast_seq;
                        self.apply_damage(tid, Some(g.owner), 22.0);
                        self.active_cast_seq = 0;
                    }
                } else {
                    g.vx *= 0.88;
                }
                g.vy += 860.0 * FIXED_DT;
                let g_min_x = BORDER_MARGIN.max(g.radius);
                let g_max_x = WORLD_W - g_min_x;
                let raw_nx = g.x + g.vx * FIXED_DT;
                if raw_nx <= g_min_x {
                    g.x = g_min_x;
                    if g.vx < 0.0 {
                        g.vx = -g.vx * 0.35;
                    }
                } else if raw_nx >= g_max_x {
                    g.x = g_max_x;
                    if g.vx > 0.0 {
                        g.vx = -g.vx * 0.35;
                    }
                } else if !self.terrain.is_solid_world(raw_nx + g.vx.signum() * g.radius, g.y) {
                    g.x = raw_nx;
                } else {
                    g.vx = 0.0;
                }
                let g_min_y = BORDER_MARGIN.max(g.radius);
                let raw_ny = g.y + g.vy * FIXED_DT;
                if raw_ny <= g_min_y {
                    g.y = g_min_y;
                    g.vy = g.vy.max(0.0);
                    g.grounded = false;
                } else if g.vy >= 0.0 && self.terrain.is_solid_world(g.x, raw_ny + g.radius) {
                    let gy = ((raw_ny + g.radius) / CELL_SIZE).floor();
                    g.y = (gy * CELL_SIZE - g.radius - 0.1).max(g_min_y);
                    g.vy = 0.0;
                    g.grounded = true;
                } else if g.vy < 0.0 && self.terrain.is_solid_world(g.x, raw_ny - g.radius) {
                    g.vy = 0.0;
                } else {
                    g.y = raw_ny;
                    g.grounded = false;
                }
                self.golems[gi] = g;
                gi += 1;
            }
        }
    }
}

fn segment_intersection(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    x4: f32,
    y4: f32,
) -> Option<(f32, f32)> {
    let denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if denom.abs() < 1e-4 {
        return None;
    }
    let t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom;
    let u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    } else {
        None
    }
}

/// Detects 2D Beam Clash intersection between two beam segments:
/// handles both crossing segments (`segment_intersection`) AND near-collinear head-on opposing beams.
fn beam_segment_clash_point(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    x4: f32,
    y4: f32,
) -> Option<(f32, f32)> {
    if let Some(pt) = segment_intersection(x1, y1, x2, y2, x3, y3, x4, y4) {
        return Some(pt);
    }
    let vx1 = x2 - x1;
    let vy1 = y2 - y1;
    let len1 = (vx1 * vx1 + vy1 * vy1).sqrt();
    let vx2 = x4 - x3;
    let vy2 = y4 - y3;
    let len2 = (vx2 * vx2 + vy2 * vy2).sqrt();
    if len1 < 1.0 || len2 < 1.0 {
        return None;
    }
    let dx1 = vx1 / len1;
    let dy1 = vy1 / len1;
    let dx2 = vx2 / len2;
    let dy2 = vy2 / len2;
    // Head-on opposing beams within 24px lateral tolerance
    if dx1 * dx2 + dy1 * dy2 < -0.85 {
        let rx = x3 - x1;
        let ry = y3 - y1;
        let perp = (rx * dy1 - ry * dx1).abs();
        if perp <= 24.0 {
            let t_a = rx * dx1 + ry * dy1;
            let t_b = (x4 - x1) * dx1 + (y4 - y1) * dy1;
            let lo = 0.0_f32.max(t_a.min(t_b));
            let hi = len1.min(t_a.max(t_b));
            if lo <= hi {
                let mid = (lo + hi) * 0.5;
                return Some((x1 + dx1 * mid, y1 + dy1 * mid));
            }
        }
    }
    None
}
