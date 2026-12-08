use crate::runes::{
    detect_weave, CompiledSpell, OffHandMode, Rune, SpellSegment, WeaveType,
};
use crate::sim::entities::{Boulder, GravityWell, MAGE_RADIUS};
use crate::sim::fields::ParticleKind;
use crate::sim::terrain::{Material, CELL_SIZE, WORLD_H, WORLD_W};
use crate::sim::{SimState, FIXED_DT};

pub const WEAVE_WINDOW_SECS: f32 = 0.15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectileKind {
    Bolt,
    Orb,
    Orbit,
    RuneTrap,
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

    /// Applies a real-time v2.0 rune action (`0=Idle, 1=CAST, 2=CLEAR, 3..43=Rune`) to Main or Off hand.
    pub fn apply_live_rune_action(
        &mut self,
        mage_id: usize,
        is_off_hand: bool,
        action: u8,
        off_mode: OffHandMode,
        max_len: usize,
    ) -> bool {
        if mage_id >= self.mages.len() || action == 0 {
            return false;
        }
        if !self.mages[mage_id].alive {
            return false;
        }
        if action == 2 {
            // CLEAR buffer
            if is_off_hand {
                self.mages[mage_id].off_buf.clear();
            } else {
                self.mages[mage_id].main_buf.clear();
            }
            return true;
        }
        if self.mages[mage_id].statuses.silenced > 0.0 || self.mages[mage_id].statuses.frozen > 0.0 {
            return false;
        }
        if action >= 3 && (action as usize) < crate::runes::RUNE_ACTION_COUNT {
            let rune = Rune::ALL[(action - 3) as usize];
            let pushed = if is_off_hand {
                self.mages[mage_id].off_buf.push_rune(rune, max_len)
            } else {
                self.mages[mage_id].main_buf.push_rune(rune, max_len)
            };
            if pushed {
                if is_off_hand {
                    self.mages[mage_id].off_hand_glow = 0.65;
                } else {
                    self.mages[mage_id].main_hand_glow = 0.65;
                }
            }
            return pushed;
        }
        // action == 1 => CAST live buffer!
        let (compiled, formula_str, origin_x, origin_y, aim_dx, aim_dy, aim_x, aim_y) = {
            let m = &self.mages[mage_id];
            let buf = if is_off_hand { &m.off_buf } else { &m.main_buf };
            if buf.runes.is_empty() || buf.global_cd > 0.0 {
                return false;
            }
            let Ok(comp) = crate::runes::compile_spell(&buf.runes) else {
                return false;
            };
            if m.mana < comp.mana_cost {
                return false;
            }
            if comp.runes.contains(&Rune::Reflect)
                && (m.statuses.reflect_timer > 0.0 || m.statuses.reflect_cd > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Shield) && m.statuses.shield_cd > 0.0 {
                return false;
            }
            let mut dx = m.aim_x - m.x;
            let mut dy = m.aim_y - m.y;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            dx /= len;
            dy /= len;
            let fstr = buf
                .runes
                .iter()
                .map(|r| r.name())
                .collect::<Vec<_>>()
                .join(" -> ");
            (comp, fstr, m.x, m.y, dx, dy, m.aim_x, m.aim_y)
        };

        // Track global rune telemetry for v2.0 analytics
        for &r in &compiled.runes {
            self.rune_usage_counts[r as usize] += 1;
        }
        self.total_live_spell_len += compiled.runes.len() as u64;
        self.total_live_casts += 1;

        // Guard mode local smart orientation for Off Hand
        let (mut dir_x, mut dir_y, mut target_x, mut target_y) = (aim_dx, aim_dy, aim_x, aim_y);
        if is_off_hand && off_mode == OffHandMode::Guard {
            let ef = compiled.primary_effect;
            if matches!(ef, Rune::Reflect | Rune::Shield | Rune::Earth) {
                if let Some((px, py)) = self.nearest_threat_projectile(mage_id, 280.0) {
                    let dx = px - origin_x;
                    let dy = py - origin_y;
                    let d = (dx * dx + dy * dy).sqrt().max(1.0);
                    dir_x = dx / d;
                    dir_y = dy / d;
                    target_x = px;
                    target_y = py;
                }
            } else if matches!(ef, Rune::Wind | Rune::ForcePush | Rune::Fire) {
                let m = &self.mages[mage_id];
                if m.vx.abs() > 20.0 || m.vy.abs() > 20.0 {
                    let vlen = (m.vx * m.vx + m.vy * m.vy).sqrt().max(1.0);
                    dir_x = -m.vx / vlen;
                    dir_y = -m.vy / vlen;
                } else {
                    dir_x = 0.0;
                    dir_y = 1.0;
                }
                target_x = origin_x + dir_x * 120.0;
                target_y = origin_y + dir_y * 120.0;
            } else if matches!(ef, Rune::Heal | Rune::Cleanse) {
                target_x = origin_x;
                target_y = origin_y;
            }
        }

        // Deduct mana, clear buffer, record history & check Dual-Cast Weaving!
        let weave_triggered = {
            let m = &mut self.mages[mage_id];
            m.mana -= compiled.mana_cost;
            m.off_hand_mode = off_mode;
            m.vx -= dir_x * compiled.recoil * 0.45;
            m.vy -= dir_y * compiled.recoil * 0.45;

            let has_reflect = compiled.runes.contains(&Rune::Reflect);
            let has_shield = compiled.runes.contains(&Rune::Shield);
            let mut gcd = (compiled.cooldown * 0.65).clamp(0.18, 3.0);
            if has_reflect {
                gcd = gcd.max(2.5);
                m.statuses.reflect_cd = 2.5;
            }
            if has_shield {
                gcd = gcd.max(2.0);
                m.statuses.shield_cd = 2.0;
            }
            if is_off_hand {
                m.off_buf.clear();
                m.off_buf.global_cd = gcd;
                m.off_hand_glow = 1.0;
            } else {
                m.main_buf.clear();
                m.main_buf.global_cd = gcd;
                m.main_hand_glow = 1.0;
            }

            // Record into cast history (last 4 spells) & live opponent behavioral profile!
            if m.cast_history.len() >= 4 {
                m.cast_history.remove(0);
            }
            m.cast_history.push(formula_str);
            m.cast_history_embeds.rotate_left(1);
            m.cast_history_embeds[3] = compiled.embedding;
            m.style_counters.record_cast(&compiled);

            let now = self.time;
            let mut weave = None;
            if is_off_hand {
                if off_mode == OffHandMode::Converge
                    && (now - m.last_main_cast_time) <= WEAVE_WINDOW_SECS
                {
                    if let Some(prev_elem) = m.last_main_elem {
                        weave = detect_weave(prev_elem, compiled.primary_effect)
                            .or_else(|| detect_weave(prev_elem, compiled.primary_delivery));
                    }
                }
                m.last_off_cast_time = now;
                m.last_off_elem = Some(compiled.primary_effect);
            } else {
                if m.off_hand_mode == OffHandMode::Converge
                    && (now - m.last_off_cast_time) <= WEAVE_WINDOW_SECS
                {
                    if let Some(prev_elem) = m.last_off_elem {
                        weave = detect_weave(prev_elem, compiled.primary_effect)
                            .or_else(|| detect_weave(prev_elem, compiled.primary_delivery));
                    }
                }
                m.last_main_cast_time = now;
                m.last_main_elem = Some(compiled.primary_effect);
            }
            if weave.is_some() {
                m.weaves += 1;
            }
            weave
        };

        let col_a = compiled.primary_effect.color();
        if let Some(wt) = weave_triggered {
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
            });
            self.execute_weave(mage_id, wt, origin_x, origin_y, dir_x, dir_y, target_x, target_y);
            self.push_event(
                format!("{} DUAL-WEAVE: {}!", self.mages[mage_id].name, wt.name()),
                col_b,
            );
            self.weave_counts[(wt as usize).min(5)] += 1;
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
            });
        }

        let power_bonus = if weave_triggered.is_some() { 1.15 } else { 1.0 };
        self.execute_compiled_spell(
            mage_id,
            &compiled,
            origin_x,
            origin_y,
            dir_x,
            dir_y,
            target_x,
            target_y,
            power_bonus,
        );
        true
    }

    /// Casts a spell from `slot_idx` (0..2 = Main Hand, 2..4 = Off Hand) with full Dual-Hand Casting & Weaving.
    pub fn cast_spell(&mut self, mage_id: usize, slot_idx: usize, off_mode: OffHandMode) -> bool {
        if slot_idx >= 4 || mage_id >= self.mages.len() {
            return false;
        }
        let is_off_hand = slot_idx >= 2;

        // Validate mage state & compile spell
        let (compiled, origin_x, origin_y, aim_dx, aim_dy, aim_x, aim_y) = {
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
            let mut dx = m.aim_x - m.x;
            let mut dy = m.aim_y - m.y;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            dx /= len;
            dy /= len;
            (comp, m.x, m.y, dx, dy, m.aim_x, m.aim_y)
        };

        // Determine effective cast direction for Off Hand Guard mode
        let (mut dir_x, mut dir_y, mut target_x, mut target_y) = (aim_dx, aim_dy, aim_x, aim_y);
        if is_off_hand && off_mode == OffHandMode::Guard {
            let ef = compiled.primary_effect;
            if matches!(ef, Rune::Reflect | Rune::Shield | Rune::Earth) {
                // Orient directly toward nearest incoming enemy projectile!
                if let Some((px, py)) = self.nearest_threat_projectile(mage_id, 280.0) {
                    let dx = px - origin_x;
                    let dy = py - origin_y;
                    let d = (dx * dx + dy * dy).sqrt().max(1.0);
                    dir_x = dx / d;
                    dir_y = dy / d;
                    target_x = px;
                    target_y = py;
                }
            } else if matches!(ef, Rune::Wind | Rune::ForcePush | Rune::Fire) {
                // Reactive propulsion opposite to movement velocity without disturbing Main Hand aim
                let m = &self.mages[mage_id];
                if m.vx.abs() > 20.0 || m.vy.abs() > 20.0 {
                    let vlen = (m.vx * m.vx + m.vy * m.vy).sqrt().max(1.0);
                    dir_x = -m.vx / vlen;
                    dir_y = -m.vy / vlen;
                } else {
                    dir_x = 0.0;
                    dir_y = 1.0; // downward boost
                }
                target_x = origin_x + dir_x * 120.0;
                target_y = origin_y + dir_y * 120.0;
            } else if matches!(ef, Rune::Heal | Rune::Cleanse) {
                target_x = origin_x;
                target_y = origin_y;
            }
        }

        // Deduct mana, set cooldown, apply conservation-of-momentum recoil
        let weave_triggered = {
            let m = &mut self.mages[mage_id];
            m.mana -= compiled.mana_cost;
            m.cooldowns[slot_idx] = compiled.cooldown;
            m.off_hand_mode = off_mode;
            m.vx -= dir_x * compiled.recoil * 0.45;
            m.vy -= dir_y * compiled.recoil * 0.45;

            let now = self.time;
            let mut weave = None;
            if is_off_hand {
                m.off_hand_glow = 1.0;
                if off_mode == OffHandMode::Converge && (now - m.last_main_cast_time) <= WEAVE_WINDOW_SECS {
                    if let Some(prev_elem) = m.last_main_elem {
                        weave = detect_weave(prev_elem, compiled.primary_effect)
                            .or_else(|| detect_weave(prev_elem, compiled.primary_delivery));
                    }
                }
                m.last_off_cast_time = now;
                m.last_off_elem = Some(compiled.primary_effect);
            } else {
                m.main_hand_glow = 1.0;
                if m.off_hand_mode == OffHandMode::Converge
                    && (now - m.last_off_cast_time) <= WEAVE_WINDOW_SECS
                {
                    if let Some(prev_elem) = m.last_off_elem {
                        weave = detect_weave(prev_elem, compiled.primary_effect)
                            .or_else(|| detect_weave(prev_elem, compiled.primary_delivery));
                    }
                }
                m.last_main_cast_time = now;
                m.last_main_elem = Some(compiled.primary_effect);
            }
            if weave.is_some() {
                m.weaves += 1;
            }
            weave
        };

        let col_a = compiled.primary_effect.color();
        if let Some(wt) = weave_triggered {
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
            });
            self.execute_weave(mage_id, wt, origin_x, origin_y, dir_x, dir_y, target_x, target_y);
            self.push_event(
                format!("{} DUAL-WEAVE: {}!", self.mages[mage_id].name, wt.name()),
                col_b,
            );
            self.weave_counts[(wt as usize).min(5)] += 1;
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
            });
        }

        let power_bonus = if weave_triggered.is_some() { 1.15 } else { 1.0 };
        self.execute_compiled_spell(
            mage_id,
            &compiled,
            origin_x,
            origin_y,
            dir_x,
            dir_y,
            target_x,
            target_y,
            power_bonus,
        );
        true
    }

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
                self.boulders.push(Boulder {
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
        let delivery = seg.delivery.unwrap_or(Rune::Bolt);
        let fan_count = if seg.split_count > 0 { 3 } else { 1 };
        let fan_power = if seg.split_count > 0 {
            power_bonus * 0.55
        } else {
            power_bonus
        };
        let color = seg
            .effects
            .first()
            .copied()
            .unwrap_or(Rune::Fire)
            .color();

        match delivery {
            Rune::SelfCast => {
                self.apply_segment_effects(owner, &seg, ox, oy, dx, dy, Some(owner), fan_power);
                self.dispatch_tail_triggers(owner, &tail, ox, oy, dx, dy, false, fan_power);
            }
            Rune::Touch => {
                let hx = ox + dx * 84.0;
                let hy = oy + dy * 84.0;
                self.apply_segment_effects(owner, &seg, hx, hy, dx, dy, None, fan_power * 1.45);
                self.dispatch_tail_triggers(owner, &tail, hx, hy, dx, dy, false, fan_power);
            }
            Rune::Beam => {
                for k in 0..fan_count {
                    let ang_off = if fan_count == 3 {
                        (k as f32 - 1.0) * 0.16
                    } else {
                        0.0
                    };
                    let bdx = dx * ang_off.cos() - dy * ang_off.sin();
                    let bdy = dx * ang_off.sin() + dy * ang_off.cos();
                    self.fire_beam(owner, &seg, &tail, ox, oy, bdx, bdy, fan_power, color, 3);
                }
            }
            Rune::Bolt | Rune::Orb | Rune::RuneTrap => {
                let kind = match delivery {
                    Rune::Orb => ProjectileKind::Orb,
                    Rune::RuneTrap => ProjectileKind::RuneTrap,
                    _ => ProjectileKind::Bolt,
                };
                let base_speed = match kind {
                    ProjectileKind::Bolt => 720.0,
                    ProjectileKind::Orb => 280.0,
                    ProjectileKind::RuneTrap => 340.0,
                    ProjectileKind::Orbit => 0.0,
                } * seg.speed_mult();
                let radius = match kind {
                    ProjectileKind::Orb => 15.0,
                    ProjectileKind::RuneTrap => 11.0,
                    _ => 8.0,
                } * seg.aoe_mult().sqrt();
                let life = match kind {
                    ProjectileKind::Orb => 3.5,
                    ProjectileKind::RuneTrap => 10.0,
                    _ => 2.2,
                } * seg.duration_mult();

                for k in 0..fan_count {
                    let ang_off = if fan_count == 3 {
                        (k as f32 - 1.0) * 0.18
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
                        mass: if seg.effects.contains(&Rune::Earth) {
                            3.0
                        } else {
                            1.0
                        },
                        life,
                        max_life: life,
                        pulse_timer: 0.35,
                        orbit_angle: 0.0,
                        armed: kind != ProjectileKind::RuneTrap,
                        bounces_left: seg.bounce_count * 3,
                        pierce_left: seg.pierce_count * 2,
                        homing: seg.homing,
                        heavy_arc: seg.heavy_arc,
                        segment: seg.clone(),
                        tail_segments: tail.clone(),
                        color,
                        power_bonus: fan_power,
                    });
                }
            }
            Rune::Orbit => {
                let count = if seg.split_count > 0 { 5 } else { 3 };
                let life = 4.8 * seg.duration_mult();
                for k in 0..count {
                    let ang = (k as f32) * std::f32::consts::TAU / (count as f32);
                    self.projectiles.push(Projectile {
                        kind: ProjectileKind::Orbit,
                        owner,
                        x: ox + ang.cos() * 72.0,
                        y: oy + ang.sin() * 72.0,
                        vx: 0.0,
                        vy: 0.0,
                        radius: 10.0,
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
                    });
                }
            }
            Rune::Zone => {
                let life = 3.5 * seg.duration_mult();
                self.zones.push(SpellZone {
                    owner,
                    x: tx.clamp(40.0, WORLD_W - 40.0),
                    y: ty.clamp(40.0, WORLD_H - 40.0),
                    radius: 72.0 * seg.aoe_mult(),
                    life,
                    max_life: life,
                    tick_timer: 0.05,
                    segment: seg,
                    tail_segments: tail,
                    color,
                });
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fire_beam(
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
    ) {
        let max_len = 860.0_f32;
        let step_sz = 6.0_f32;
        let mut ex = ox + dx * max_len;
        let mut ey = oy + dy * max_len;
        let mut hit_mage: Option<usize> = None;
        let mut reflected_by: Option<usize> = None;

        let steps = (max_len / step_sz) as usize;
        for s in 3..steps {
            let px = ox + dx * (s as f32 * step_sz);
            let py = oy + dy * (s as f32 * step_sz);
            if px < 0.0 || px >= WORLD_W || py < 0.0 || py >= WORLD_H {
                ex = px;
                ey = py;
                break;
            }
            if self.terrain.is_solid_world(px, py) {
                ex = px;
                ey = py;
                break;
            }
            for m in &self.mages {
                if !m.alive || m.id == owner {
                    continue;
                }
                let mdx = m.x - px;
                let mdy = m.y - py;
                if mdx * mdx + mdy * mdy <= (MAGE_RADIUS + 8.0).powi(2) {
                    ex = px;
                    ey = py;
                    if m.statuses.reflect_timer > 0.0 {
                        reflected_by = Some(m.id);
                    } else {
                        hit_mage = Some(m.id);
                    }
                    break;
                }
            }
            if hit_mage.is_some() || reflected_by.is_some() {
                break;
            }
        }

        // Check Mid-Air Beam Clash against any active enemy beam!
        let my_power = seg.power_mult() * power_bonus;
        let mut clashed = false;
        for other in &mut self.beams {
            if other.owner == owner || other.life <= 0.0 {
                continue;
            }
            if let Some((ix, iy)) = segment_intersection(ox, oy, ex, ey, other.x0, other.y0, other.x1, other.y1) {
                clashed = true;
                other.clashed = true;
                if my_power <= other.power * 1.15 {
                    ex = ix;
                    ey = iy;
                }
                if other.power <= my_power * 1.15 {
                    other.x1 = ix;
                    other.y1 = iy;
                }
                self.clash_flashes.push(ClashFlash {
                    x: ix,
                    y: iy,
                    radius: 42.0,
                    color: [1.0, 0.96, 0.72],
                    life: 0.35,
                });
                self.fields.add_wind_impulse(ix, iy, 120.0, 0.0, 0.0, 240.0);
                for k in 0..10 {
                    let a = (k as f32) * std::f32::consts::TAU / 10.0;
                    self.fields.spawn_particle(
                        ix,
                        iy,
                        a.cos() * 280.0,
                        a.sin() * 280.0,
                        0.45,
                        ParticleKind::Spark,
                        -1,
                    );
                }
                self.beam_clashes += 1;
                self.push_event("BEAM CLASH!".to_string(), [1.0, 0.92, 0.45]);
                break;
            }
        }

        self.beams.push(BeamEvent {
            owner,
            x0: ox + dx * 18.0,
            y0: oy + dy * 18.0,
            x1: ex,
            y1: ey,
            power: my_power,
            color,
            life: 0.22,
            max_life: 0.22,
            clashed,
        });

        if let Some(ref_id) = reflected_by {
            if let Some(m) = self.mages.get_mut(ref_id) {
                m.reflects += 1;
            }
            let rname = self
                .mages
                .get(ref_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| format!("M{}", ref_id + 1));
            self.push_event(
                format!("{rname} REFLECTED BEAM!"),
                [0.9, 0.96, 1.0],
            );
            // Mirror beam back toward original caster (bounded to prevent Reflect<->Reflect infinite ping-pong!)
            if reflects_left > 0 {
                self.fire_beam(ref_id, seg, &[], ex, ey, -dx, -dy, power_bonus * 1.1, color, reflects_left - 1);
            }
            return;
        }

        // Check Beam vs enemy Projectile mid-air clash!
        let mut beam_proj_remove: Vec<usize> = Vec::new();
        for (pi, p) in self.projectiles.iter_mut().enumerate() {
            if p.owner == owner {
                continue;
            }
            let abx = ex - ox;
            let aby = ey - oy;
            let ab2 = (abx * abx + aby * aby).max(1.0);
            let t = (((p.x - ox) * abx + (p.y - oy) * aby) / ab2).clamp(0.0, 1.0);
            let cx = ox + abx * t;
            let cy = oy + aby * t;
            let d2 = (p.x - cx).powi(2) + (p.y - cy).powi(2);
            if d2 <= (p.radius + 20.0).powi(2) {
                let pe = p.segment.effects.first().copied().unwrap_or(Rune::Fire);
                if pe == Rune::Water {
                    beam_proj_remove.push(pi);
                    for k in 0..10 {
                        let a = (k as f32) * std::f32::consts::TAU / 10.0;
                        self.fields.spawn_particle(cx, cy, a.cos() * 120.0, a.sin() * 120.0 - 70.0, 2.0, ParticleKind::Steam, -1);
                    }
                    self.spell_clashes += 1;
                } else if matches!(pe, Rune::Fire | Rune::Acid) {
                    beam_proj_remove.push(pi);
                    self.clash_flashes.push(ClashFlash { x: cx, y: cy, radius: 34.0, color: p.color, life: 0.25 });
                    self.spell_clashes += 1;
                } else {
                    p.vx += dx * 280.0;
                    p.vy += dy * 280.0 - 90.0;
                    self.spell_clashes += 1;
                }
            }
        }
        for pi in beam_proj_remove.into_iter().rev() {
            self.projectiles.swap_remove(pi);
        }

        if !clashed {
            self.apply_segment_effects(owner, seg, ex, ey, dx, dy, hit_mage, power_bonus);
            self.dispatch_tail_triggers(owner, tail, ex, ey, dx, dy, false, power_bonus);
        }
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
        if tail.is_empty() {
            return;
        }
        let next = tail[0].clone();
        let rest = tail[1..].to_vec();
        match next.trigger {
            Some(Rune::OnHit) if !on_expire => {
                self.execute_segment(owner, next, rest, x, y, dx, dy, x + dx * 60.0, y + dy * 60.0, power_bonus);
            }
            Some(Rune::OnExpire) => {
                if on_expire {
                    self.execute_segment(owner, next, rest, x, y, dx, dy, x + dx * 60.0, y + dy * 60.0, power_bonus);
                } else {
                    // For Beam/Touch/SelfCast or final impact: schedule 0.25s expiration detonation!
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
                    });
                }
            }
            Some(Rune::Delay) => {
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
                });
            }
            Some(Rune::Pulse) => {
                self.delayed.push(DelayedSegment {
                    owner,
                    x,
                    y,
                    dir_x: dx,
                    dir_y: dy,
                    delay: 0.05,
                    repeats_left: 3,
                    repeat_interval: 0.35,
                    segment: next,
                    tail_segments: rest,
                });
            }
            Some(Rune::Chain) => {
                // Jump up to 3 nearest enemies within 260 units
                let mut targets: Vec<(f32, usize, f32, f32)> = self
                    .mages
                    .iter()
                    .filter(|m| m.alive && m.id != owner)
                    .map(|m| {
                        let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
                        (d2, m.id, m.x, m.y)
                    })
                    .filter(|(d2, _, _, _)| *d2 <= 280.0 * 280.0)
                    .collect();
                targets.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut prev = (x, y);
                for (_, tid, tx, ty) in targets.into_iter().take(3) {
                    self.fields.lightning_arcs.push(crate::sim::LightningArc {
                        x0: prev.0,
                        y0: prev.1,
                        x1: tx,
                        y1: ty,
                        life: 0.2,
                        intensity: 0.9,
                    });
                    self.apply_segment_effects(owner, &next, tx, ty, dx, dy, Some(tid), power_bonus * 0.75);
                    prev = (tx, ty);
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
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
    ) {
        let pwr = seg.power_mult() * power_bonus;
        let rad = 56.0 * seg.aoe_mult() * if seg.heavy_arc { 1.30 } else { 1.0 };
        let dur = seg.duration_mult();
        let is_blue = seg.is_blue_fire();
        let has_siphon = seg.effects.contains(&Rune::Siphon);
        let mut total_elem_dmg = 0.0_f32;
        let mut debris = Vec::new();

        for &ef in &seg.effects {
            match ef {
                Rune::Fire => {
                    let kind = if is_blue {
                        ParticleKind::BlueFire
                    } else {
                        ParticleKind::Fire
                    };
                    let temp = if is_blue { 1100.0 } else { 480.0 };
                    let p_cnt = if is_blue { 28 } else { 24 };
                    let p_life = if is_blue { 1.7 } else { 1.4 };
                    self.fields.add_heat(x, y, rad, temp);
                    self.terrain.apply_heat(x, y, rad * 0.72, is_blue);
                    for k in 0..p_cnt {
                        let a = (k as f32) * std::f32::consts::TAU / (p_cnt as f32);
                        let spd = 95.0 + (k % 3) as f32 * 45.0;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 90.0,
                            a.sin() * spd + dy * 90.0,
                            p_life,
                            kind,
                            owner as i8,
                        );
                    }
                    let dmg = (if is_blue { 40.0 } else { 26.0 }) * pwr;
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 {
                                m.statuses.burning = m.statuses.burning.max(3.5 * dur);
                                m.statuses.wet = 0.0;
                            }
                        }
                    }
                }
                Rune::Water => {
                    for k in 0..26 {
                        let a = (k as f32) * std::f32::consts::TAU / 26.0;
                        let spd = 75.0 + (k % 4) as f32 * 35.0;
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
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 16.0 * pwr);
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                            m.vx += dx * 220.0 * pwr * kb;
                            m.vy += dy * 140.0 * pwr * kb - 60.0 * kb;
                            m.last_knockback_time = self.time;
                            if m.statuses.cleanse_immunity <= 0.0 {
                                m.statuses.wet = m.statuses.wet.max(5.0 * dur);
                                m.statuses.burning = 0.0;
                            }
                        }
                    }
                }
                Rune::Ice => {
                    self.fields.add_heat(x, y, rad, -55.0);
                    for k in 0..18 {
                        let a = (k as f32) * std::f32::consts::TAU / 18.0;
                        let spd = 110.0 + (k % 3) as f32 * 45.0;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 60.0,
                            a.sin() * spd + dy * 60.0,
                            1.8,
                            ParticleKind::IceShard,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        let is_frozen = self.mages.get(tid).map(|m| m.statuses.frozen > 0.0).unwrap_or(false);
                        // Brittle Shatter: 1.5x damage against already Frozen target!
                        let ice_dmg = (if is_frozen { 36.0 } else { 24.0 }) * pwr;
                        total_elem_dmg += self.apply_damage(tid, Some(owner), ice_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 {
                                if m.statuses.wet > 0.0 {
                                    m.statuses.frozen = m.statuses.frozen.max(1.8 * dur);
                                    m.statuses.wet = 0.0;
                                } else {
                                    m.statuses.chilled = m.statuses.chilled.max(3.2 * dur);
                                }
                            }
                        }
                    }
                }
                Rune::Lightning => {
                    self.trigger_lightning_strike(x, y, 30.0 * pwr, Some(owner));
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
                        self.terrain.fill_circle(x, y, 26.0 * seg.aoe_mult(), Material::Stone);
                    } else {
                        self.boulders.push(Boulder {
                            x,
                            y,
                            vx: dx * 440.0 * seg.speed_mult(),
                            vy: dy * 440.0 * seg.speed_mult() - 80.0,
                            radius: 17.0 * seg.aoe_mult().sqrt(),
                            mass: 2.0 * pwr,
                            angle: 0.0,
                            ang_vel: 4.5,
                            hp: 75.0 * pwr,
                            life: 4.5,
                            owner,
                            is_magma: false,
                            is_ice: false,
                        });
                    }
                }
                Rune::Wind => {
                    self.fields
                        .add_wind_impulse(x, y, rad * 2.5, dx * 900.0 * pwr, dy * 900.0 * pwr, 180.0 * pwr);
                    // Strong deflection of enemy projectiles!
                    for p in &mut self.projectiles {
                        if p.owner == owner {
                            continue;
                        }
                        let d2 = (p.x - x).powi(2) + (p.y - y).powi(2);
                        if d2 < (rad * 2.5).powi(2) {
                            p.vx += dx * 680.0 * pwr;
                            p.vy += dy * 680.0 * pwr;
                        }
                    }
                    for tid in self.targets_in_radius(x, y, rad * 1.75, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 8.0 * pwr);
                        if let Some(m) = self.mages.get_mut(tid) {
                            // Shield only dampens knockback to 0.35x instead of zeroing it!
                            let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                            m.vx += dx * 480.0 * pwr * kb;
                            m.vy += dy * 480.0 * pwr * kb - 160.0 * kb;
                            m.last_knockback_time = self.time;
                            m.last_hit_by = Some(owner);
                        }
                    }
                }
                Rune::GravityWell => {
                    self.gravity_wells.push(GravityWell {
                        x,
                        y,
                        radius: 215.0 * seg.aoe_mult(),
                        strength: 165.0 * pwr,
                        life: 3.0 * dur,
                        max_life: 3.0 * dur,
                        owner,
                    });
                }
                Rune::Acid => {
                    self.terrain.corrode_area(x, y, rad * 0.85);
                    for k in 0..22 {
                        let a = (k as f32) * std::f32::consts::TAU / 22.0;
                        let spd = 80.0 + (k % 3) as f32 * 38.0;
                        self.fields.spawn_particle(
                            x,
                            y,
                            a.cos() * spd + dx * 70.0,
                            a.sin() * spd + dy * 70.0,
                            10.0,
                            ParticleKind::Acid,
                            owner as i8,
                        );
                    }
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 22.0 * pwr);
                        if let Some(m) = self.mages.get_mut(tid) {
                            m.statuses.shield_hp = (m.statuses.shield_hp - 50.0 * pwr).max(0.0);
                            if m.statuses.cleanse_immunity <= 0.0 {
                                m.statuses.corroded = m.statuses.corroded.max(5.0 * dur);
                            }
                        }
                    }
                }
                Rune::Shatter => {
                    let crater_dmg = (85.0 * pwr * if seg.heavy_arc { 1.25 } else { 1.0 }).min(240.0) as u8;
                    let destroyed = self.terrain.carve_crater(x, y, rad, crater_dmg, &mut debris);
                    self.fields.add_wind_impulse(x, y, rad * 1.6, 0.0, 0.0, 240.0 * pwr);
                    // Spawn real physical stone shrapnel Debris from crater!
                    let shrapnel_n = if destroyed > 0 { 18 } else { 14 };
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
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        let shrapnel_bonus = if destroyed > 0 { 8.0 } else { 0.0 };
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 28.0 * pwr + shrapnel_bonus);
                    }
                }
                Rune::ForcePush => {
                    if direct_target == Some(owner) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.vx -= dx * 480.0 * pwr;
                            m.vy -= dy * 480.0 * pwr + 200.0;
                        }
                    } else {
                        for tid in self.targets_in_radius(x, y, rad * 1.55, owner, direct_target) {
                            total_elem_dmg += self.apply_damage(tid, Some(owner), 18.0 * pwr);
                            if let Some(m) = self.mages.get_mut(tid) {
                                // Shield dampens knockback to 0.35x instead of blocking it!
                                let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                                m.vx += dx * 620.0 * pwr * kb;
                                m.vy += dy * 620.0 * pwr * kb - 180.0 * kb;
                                m.last_knockback_time = self.time;
                                m.last_hit_by = Some(owner);
                            }
                        }
                        for p in &mut self.projectiles {
                            if p.owner == owner {
                                continue;
                            }
                            if (p.x - x).powi(2) + (p.y - y).powi(2) < (rad * 1.85).powi(2) {
                                p.vx += dx * 580.0 * pwr;
                                p.vy += dy * 580.0 * pwr;
                            }
                        }
                    }
                }
                Rune::Heal => {
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        self.apply_heal(owner, 34.0 * pwr);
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
                        for aid in allies {
                            self.apply_heal(aid, 28.0 * pwr);
                        }
                    }
                }
                Rune::Siphon => {
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        let dealt = self.apply_damage(tid, Some(owner), 18.0 * pwr);
                        if dealt > 0.0 {
                            self.apply_heal(owner, dealt * 0.45);
                        }
                    }
                }
                Rune::Shield => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.shield_hp = (m.statuses.shield_hp + 40.0 * pwr).min(85.0);
                        m.statuses.shield_timer = m.statuses.shield_timer.max(2.8 * dur);
                        m.statuses.shield_cd = m.statuses.shield_cd.max(2.0);
                    }
                }
                Rune::Reflect => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.reflect_timer = m.statuses.reflect_timer.max(0.75 * dur);
                    }
                }
                Rune::Cleanse => {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.cleanse();
                    }
                }
                Rune::Blink => {
                    if let Some(m) = self.mages.get(owner) {
                        let (ox, oy) = (m.x, m.y);
                        let (target_x, target_y) = if seg.delivery == Some(Rune::SelfCast) {
                            let dist = if seg.amplify_count > 0 { 380.0 } else { 260.0 };
                            (ox + dx * dist, oy + dy * dist)
                        } else {
                            (x, y)
                        };
                        let (bx, by) = self.find_safe_blink_pos(ox, oy, target_x, target_y);
                        if let Some(m_mut) = self.mages.get_mut(owner) {
                            m_mut.x = bx;
                            m_mut.y = by;
                            m_mut.vy = m_mut.vy.min(0.0);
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
                            self.mages[owner].x = bx;
                            self.mages[owner].y = by;
                            self.mages[tid].x = ax;
                            self.mages[tid].y = ay;
                        }
                    }
                }
                Rune::ManaDrain => {
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        let drained = if let Some(t) = self.mages.get_mut(tid) {
                            let amt = (38.0 * pwr).min(t.mana);
                            t.mana -= amt;
                            if t.statuses.cleanse_immunity <= 0.0 {
                                t.statuses.silenced = t.statuses.silenced.max(1.2 * dur);
                            }
                            amt
                        } else {
                            0.0
                        };
                        if let Some(c) = self.mages.get_mut(owner) {
                            c.mana = (c.mana + drained * 0.6).min(crate::sim::MAGE_MAX_MANA);
                        }
                    }
                }
                _ => {}
            }
        }

        // Siphon also converts 45% of accompanying elemental damage in the same segment!
        if has_siphon && total_elem_dmg > 0.0 {
            self.apply_heal(owner, total_elem_dmg * 0.45);
        }
    }

    /// Ray-steps from (ox, oy) to (tx, ty) and returns the last clear air position before any solid wall.
    pub fn find_safe_blink_pos(&self, ox: f32, oy: f32, tx: f32, ty: f32) -> (f32, f32) {
        let tx = tx.clamp(MAGE_RADIUS + 8.0, WORLD_W - MAGE_RADIUS - 8.0);
        let ty = ty.clamp(MAGE_RADIUS + 8.0, WORLD_H - MAGE_RADIUS - 8.0);
        let dx = tx - ox;
        let dy = ty - oy;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1.0 {
            return (ox, oy);
        }
        let steps = (dist / 8.0).ceil() as usize;
        let mut last_ok = (ox, oy);
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let px = (ox + dx * t).clamp(MAGE_RADIUS + 8.0, WORLD_W - MAGE_RADIUS - 8.0);
            let py = (oy + dy * t).clamp(MAGE_RADIUS + 8.0, WORLD_H - MAGE_RADIUS - 8.0);
            if self.terrain.is_aabb_clear(px, py, MAGE_RADIUS * 0.75, MAGE_RADIUS * 0.75) {
                last_ok = (px, py);
            } else {
                break;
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
            if !m.alive || m.id == owner || (self.mode == crate::sim::ArenaMode::Team2v2 && m.team == owner_team) {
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
        // 1. Decay visual beams, mandalas, clash flashes
        self.beams.retain_mut(|b| {
            b.life -= FIXED_DT;
            b.life > 0.0
        });
        self.mandalas.retain_mut(|m| {
            m.life -= FIXED_DT;
            m.life > 0.0
        });
        self.clash_flashes.retain_mut(|f| {
            f.life -= FIXED_DT;
            f.life > 0.0
        });

        // 2. Step delayed & pulse triggers
        let mut ready_delayed = Vec::new();
        let mut i = 0;
        while i < self.delayed.len() {
            self.delayed[i].delay -= FIXED_DT;
            if self.delayed[i].delay <= 0.0 {
                let d = self.delayed[i].clone();
                ready_delayed.push(d.clone());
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
        }

        // 3. Step stationary Zones
        let mut zone_ticks = Vec::new();
        let mut zone_expires = Vec::new();
        let mut zi = 0;
        while zi < self.zones.len() {
            self.zones[zi].life -= FIXED_DT;
            self.zones[zi].tick_timer -= FIXED_DT;
            if self.zones[zi].tick_timer <= 0.0 {
                self.zones[zi].tick_timer = 0.45;
                zone_ticks.push(self.zones[zi].clone());
            }
            if self.zones[zi].life <= 0.0 {
                let z = self.zones.swap_remove(zi);
                zone_expires.push(z);
            } else {
                zi += 1;
            }
        }
        for z in zone_ticks {
            self.apply_segment_effects(z.owner, &z.segment, z.x, z.y, 0.0, -1.0, None, 0.45);
        }
        for z in zone_expires {
            self.dispatch_tail_triggers(z.owner, &z.tail_segments, z.x, z.y, 0.0, -1.0, true, 1.0);
        }

        // 4. Mid-Air Projectile-vs-Projectile Clashing!
        self.resolve_mid_air_clashes();

        // 5. Step projectiles (with GravityWell capture, Wind drift, Homing, Bounce, Pierce, Reflect)
        let mut impacts: Vec<(Projectile, Option<usize>, bool)> = Vec::new();
        let mut pi = 0;
        while pi < self.projectiles.len() {
            let mut p = self.projectiles[pi].clone();
            p.life -= FIXED_DT;
            if p.life <= 0.0 || p.x < -40.0 || p.x > WORLD_W + 40.0 || p.y < -40.0 || p.y > WORLD_H + 40.0 {
                let expired = self.projectiles.swap_remove(pi);
                impacts.push((expired, None, true));
                continue;
            }

            // Orbit satellites circle owner
            if p.kind == ProjectileKind::Orbit {
                if let Some(m) = self.mages.get(p.owner) {
                    if !m.alive {
                        self.projectiles.swap_remove(pi);
                        continue;
                    }
                    p.orbit_angle += 4.4 * FIXED_DT;
                    p.x = m.x + p.orbit_angle.cos() * 72.0;
                    p.y = m.y + p.orbit_angle.sin() * 72.0;
                }
            } else {
                // Stronger wind field deflection (curves projectile arcs!)
                let (wx, wy) = self.fields.sample_wind(p.x, p.y);
                p.vx += (wx * 1.15 / p.mass.max(0.5)) * FIXED_DT;
                p.vy += (wy * 1.15 / p.mass.max(0.5)) * FIXED_DT;

                // Gravity wells capture enemy projectiles into spiral orbit!
                for gw in &self.gravity_wells {
                    let dx = gw.x - p.x;
                    let dy = gw.y - p.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < gw.radius * gw.radius {
                        let d = d2.sqrt().max(1.0);
                        let f = (gw.strength * 3400.0) / (d2 + 400.0);
                        p.vx += ((dx / d) * f - (dy / d) * f * 0.45) * FIXED_DT;
                        p.vy += ((dy / d) * f + (dx / d) * f * 0.45) * FIXED_DT;
                    }
                }

                // Gravity (HeavyArc artillery vs normal)
                let grav = if p.heavy_arc {
                    820.0
                } else if p.kind == ProjectileKind::Orb {
                    30.0
                } else {
                    180.0 / p.segment.speed_mult()
                };
                if p.kind != ProjectileKind::RuneTrap || !p.armed {
                    p.vy += grav * FIXED_DT;
                }

                // Homing steering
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
                    if let Some((tx, ty)) = target {
                        let speed = (p.vx * p.vx + p.vy * p.vy).sqrt().max(120.0);
                        let dx = tx - p.x;
                        let dy = ty - p.y;
                        let d = (dx * dx + dy * dy).sqrt().max(1.0);
                        p.vx += ((dx / d) * speed - p.vx) * 4.5 * FIXED_DT;
                        p.vy += ((dy / d) * speed - p.vy) * 4.5 * FIXED_DT;
                    }
                }

                let nx = p.x + p.vx * FIXED_DT;
                let ny = p.y + p.vy * FIXED_DT;

                if p.kind == ProjectileKind::RuneTrap && !p.armed && p.vx == 0.0 && p.vy == 0.0 {
                    p.pulse_timer -= FIXED_DT;
                    if p.pulse_timer <= 0.0 {
                        p.armed = true;
                    }
                }
                if self.terrain.is_solid_world(nx, ny) {
                    if p.kind == ProjectileKind::RuneTrap && !p.armed {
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
                            self.apply_segment_effects(
                                p.owner,
                                &p.segment,
                                nx,
                                ny,
                                p.vx / spd,
                                p.vy / spd,
                                None,
                                p.power_bonus * 0.45,
                            );
                        }
                        if self.terrain.is_solid_world(nx, p.y) {
                            p.vx = -p.vx * 0.88;
                        } else {
                            p.vy = -p.vy * 0.85;
                        }
                        p.vy = p.vy.clamp(-480.0, 480.0);
                    } else {
                        let hit_p = self.projectiles.swap_remove(pi);
                        impacts.push((hit_p, None, false));
                        continue;
                    }
                } else {
                    p.x = nx;
                    p.y = ny;
                }
            }

            // Orb periodic pulse
            if p.kind == ProjectileKind::Orb {
                p.pulse_timer -= FIXED_DT;
                if p.pulse_timer <= 0.0 {
                    p.pulse_timer = 0.45;
                    self.apply_segment_effects(p.owner, &p.segment, p.x, p.y, 0.0, 0.0, None, p.power_bonus * 0.4);
                }
            }

            // Mage hit / Reflect check
            let mut hit_mage = None;
            let mut reflected_by = None;
            let trigger_rad = if p.kind == ProjectileKind::RuneTrap {
                if p.armed { 68.0 } else { 0.0 }
            } else {
                p.radius + MAGE_RADIUS
            };
            for m in &self.mages {
                if !m.alive || m.id == p.owner {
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
                // Exact mirror reflection with owner flip!
                p.owner = ref_id;
                p.vx = -p.vx * 1.15;
                p.vy = -p.vy * 1.15;
                p.life = p.max_life;
                if let Some(m) = self.mages.get_mut(ref_id) {
                    m.reflects += 1;
                }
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
                self.projectiles[pi] = p;
                pi += 1;
                continue;
            }

            if let Some(tid) = hit_mage {
                if p.pierce_left > 0 {
                    p.pierce_left -= 1;
                    self.projectiles[pi] = p.clone();
                    impacts.push((p, Some(tid), false));
                    pi += 1;
                } else {
                    let hit_p = self.projectiles.swap_remove(pi);
                    impacts.push((hit_p, Some(tid), false));
                }
                continue;
            }

            self.projectiles[pi] = p;
            pi += 1;
        }

        for (p, target, expired) in impacts {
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
            if !expired {
                self.apply_segment_effects(p.owner, &p.segment, p.x, p.y, dx, dy, target, bonus);
            }
            self.dispatch_tail_triggers(p.owner, &p.tail_segments, p.x, p.y, dx, dy, expired, bonus);
        }
    }

    fn resolve_mid_air_clashes(&mut self) {
        let n = self.projectiles.len();
        if n < 2 {
            return;
        }
        let mut to_remove = vec![false; n];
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
                self.clash_flashes.push(ClashFlash {
                    x: mx,
                    y: my,
                    radius: 30.0,
                    color: [1.0, 0.92, 0.72],
                    life: 0.25,
                });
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
                let p = &self.projectiles[pi];
                let b = &self.boulders[bi];
                let r = p.radius + b.radius + 4.0;
                let dx = p.x - b.x;
                let dy = p.y - b.y;
                if dx * dx + dy * dy <= r * r {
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
                    self.clash_flashes.push(ClashFlash {
                        x: p.x,
                        y: p.y,
                        radius: 26.0,
                        color: [0.95, 0.85, 0.65],
                        life: 0.22,
                    });
                    if destroyed_b {
                        break;
                    }
                }
            }
            if destroyed_b {
                self.boulders.swap_remove(bi);
            } else {
                bi += 1;
            }
        }

        for idx in (0..n).rev() {
            if to_remove[idx] {
                self.projectiles.swap_remove(idx);
            }
        }
    }

    pub fn push_event(&mut self, text: String, color: [f32; 3]) {
        if self.combat_log.len() >= 40 {
            self.combat_log.remove(0);
        }
        self.combat_log.push(CombatEvent {
            time: self.time,
            text,
            color,
        });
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
