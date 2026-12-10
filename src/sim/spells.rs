use crate::runes::{
    detect_spell_fusion, CompiledSpell, Rune, SpellSegment, WeaveType,
};
use crate::sim::entities::{GravityWell, TerrainChunk, MAGE_RADIUS};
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
    pub cast_seq: u32,
    pub is_leyline: bool,
    pub is_barrier: bool,
    pub barrier_hp: f32,
    pub barrier_max_hp: f32,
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
            if self.mages[mage_id].statuses.clear_cd > 0.0 {
                return false;
            }
            let was_len = self.mages[mage_id].rune_buf.runes.len();
            let (mx, my) = (self.mages[mage_id].x, self.mages[mage_id].y);
            self.mages[mage_id].rune_buf.clear();
            self.mages[mage_id].rune_buf.channel_cd = 0;
            self.mages[mage_id].statuses.clear_cd = 0.55;
            if was_len >= 2 && self.record_visual_events {
                self.clash_flashes.push(ClashFlash {
                    x: mx,
                    y: my - 12.0,
                    radius: 20.0,
                    color: [0.65, 0.72, 0.95],
                    life: 0.16,
                });
                self.push_popup(mx, my - 40.0, "CANCEL", [0.72, 0.78, 0.96], 0.92);
            }
            return true;
        }
        if self.mages[mage_id].statuses.silenced > 0.0 || self.mages[mage_id].statuses.frozen > 0.0 {
            return false;
        }
        if action >= 3 && (action as usize) < crate::runes::RUNE_ACTION_COUNT {
            let rune = Rune::ALL[(action - 3) as usize];
            let pushed = self.mages[mage_id].rune_buf.push_rune(rune, max_len);
            if pushed {
                self.mages[mage_id].hand_glow = 0.65;
            }
            return pushed;
        }
        let (compiled, formula_str, origin_x, origin_y, dir_x, dir_y, target_x, target_y) = {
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
            if comp.runes.contains(&Rune::Reflect)
                && (m.statuses.reflect_timer > 0.0 || m.statuses.reflect_cd > 0.0)
            {
                return false;
            }
            if comp.runes.contains(&Rune::Shield) && (m.statuses.shield_cd > 0.0 || m.statuses.shield_hp > 10.0) {
                return false;
            }
            if comp.runes.contains(&Rune::Cleanse) && (m.statuses.cleanse_cd > 0.0 || !m.statuses.has_any_debuff()) {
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
                )
            });

        let (fusion_triggered, cast_seq) = {
            let m = &mut self.mages[mage_id];
            m.mana -= compiled.mana_cost;
            m.vx -= dir_x * compiled.recoil * 0.45;
            m.vy -= dir_y * compiled.recoil * 0.45;
            let cseq = if is_offensive {
                m.offensive_casts += 1;
                m.offensive_casts
            } else {
                0
            };

            let has_reflect = compiled.runes.contains(&Rune::Reflect);
            let has_shield = compiled.runes.contains(&Rune::Shield);
            let mut gcd = (compiled.cooldown * 0.65).clamp(0.18, 3.0);
            if has_reflect {
                gcd = gcd.max(2.5);
                m.statuses.reflect_cd = 2.5;
            }
            if has_shield {
                gcd = gcd.max(2.0);
                m.statuses.shield_cd = 5.2;
            }
            if compiled.runes.contains(&Rune::Cleanse) {
                m.statuses.cleanse_cd = 4.5;
            }
            if compiled.runes.contains(&Rune::ManaFont) {
                m.statuses.mana_font_cd = 8.5;
            }
            m.rune_buf.clear();
            m.rune_buf.global_cd = gcd;
            m.hand_glow = 1.0;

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
        let (ox, oy) = if seg.warp_origin {
            let (wx, wy) = self.find_safe_blink_pos(ox, oy, tx, ty);
            self.mandalas.push(MandalaEvent {
                x: wx,
                y: wy,
                radius: 30.0,
                color_a: [0.56, 0.44, 1.0],
                color_b: [0.90, 0.72, 1.0],
                dual_weave: true,
                life: 0.30,
                max_life: 0.30,
                primary_rune: Rune::Warp,
            });
            (wx, wy)
        } else {
            (ox, oy)
        };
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
                        cast_seq: self.active_cast_seq,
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
                        cast_seq: self.active_cast_seq,
                    });
                }
            }
            Rune::Zone => {
                let is_leyline = seg.effects.contains(&Rune::ManaFont);
                let is_barrier = seg.effects.contains(&Rune::Shield);
                let life = if is_leyline {
                    (5.5 * (1.0 + 0.30 * seg.duration_count as f32)).min(10.0)
                } else if is_barrier {
                    3.8 * seg.duration_mult().min(1.35)
                } else {
                    3.5 * seg.duration_mult()
                };
                let radius = if is_leyline {
                    90.0 * seg.aoe_mult()
                } else {
                    72.0 * seg.aoe_mult()
                };
                let barrier_hp = if is_barrier {
                    110.0 * seg.power_mult()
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
                    segment: seg,
                    tail_segments: tail,
                    color: z_color,
                    cast_seq: self.active_cast_seq,
                    is_leyline,
                    is_barrier,
                    barrier_hp,
                    barrier_max_hp: barrier_hp,
                });
                if is_barrier {
                    if let Some(m) = self.mages.get_mut(owner) {
                        m.statuses.shield_cd = m.statuses.shield_cd.max(5.2);
                    }
                    self.push_popup(zx, zy - 44.0, "BARRIER DOME!", [0.42, 0.90, 1.0], 1.12);
                }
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
        let mut hit_barrier_idx: Option<usize> = None;
        let has_barriers = self.zones.iter().any(|z| z.is_barrier && z.barrier_hp > 0.0 && z.owner != owner);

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
            if has_barriers {
                for (zi, z) in self.zones.iter().enumerate() {
                    if !z.is_barrier || z.barrier_hp <= 0.0 || z.owner == owner {
                        continue;
                    }
                    let bdx = px - z.x;
                    let bdy = py - z.y;
                    if bdx * bdx + bdy * bdy <= z.radius * z.radius {
                        ex = px;
                        ey = py;
                        hit_barrier_idx = Some(zi);
                        break;
                    }
                }
                if hit_barrier_idx.is_some() {
                    break;
                }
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
                if self.record_visual_events {
                    self.clash_flashes.push(ClashFlash {
                        x: ix,
                        y: iy,
                        radius: 42.0,
                        color: [1.0, 0.96, 0.72],
                        life: 0.35,
                    });
                }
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
                self.push_popup(ix, iy - 26.0, "BEAM CLASH!", [1.0, 0.94, 0.42], 1.35);
                self.add_shake(11.0);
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
            if self.record_visual_events {
                let rname = self
                    .mages
                    .get(ref_id)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| format!("M{}", ref_id + 1));
                self.push_event(
                    format!("{rname} REFLECTED BEAM!"),
                    [0.9, 0.96, 1.0],
                );
            }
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
                    if self.record_visual_events {
                        self.clash_flashes.push(ClashFlash { x: cx, y: cy, radius: 34.0, color: p.color, life: 0.25 });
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
            self.projectiles.swap_remove(pi);
        }

        if let Some(zi) = hit_barrier_idx {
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
            return;
        }

        if !clashed {
            // Instant hitscan Beam gets 0.85x base damage multiplier so projectiles/manipulators stay competitive.
            self.apply_segment_effects(owner, seg, ex, ey, dx, dy, hit_mage, power_bonus * 0.85);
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
                        cast_seq: self.active_cast_seq,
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
                    cast_seq: self.active_cast_seq,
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
                    cast_seq: self.active_cast_seq,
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
        self.apply_segment_effects_inner(owner, seg, x, y, dx, dy, direct_target, power_bonus, true);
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
    ) {
        let pwr = seg.power_mult() * power_bonus;
        let dmg_pwr = pwr * seg.segment_damage_mult();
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
                    let dmg = (if is_blue { 40.0 } else { 26.0 }) * dmg_pwr;
                    for tid in self.targets_in_radius(x, y, rad, owner, direct_target) {
                        total_elem_dmg += self.apply_damage(tid, Some(owner), dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                                m.statuses.burning = m.statuses.burning.max(3.5 * dur);
                                m.statuses.wet = 0.0;
                            }
                        }
                    }
                }
                Rune::Water => {
                    for k in 0..42 {
                        let a = (k as f32) * std::f32::consts::TAU / 42.0;
                        let spd = 65.0 + (k % 5) as f32 * 30.0;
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
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 16.0 * dmg_pwr);
                        if let Some(m) = self.mages.get_mut(tid) {
                            let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                            m.vx += dx * 220.0 * pwr * kb;
                            m.vy += dy * 140.0 * pwr * kb - 60.0 * kb;
                            m.last_knockback_time = self.time;
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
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
                        let ice_dmg = (if is_frozen { 36.0 } else { 24.0 }) * dmg_pwr;
                        total_elem_dmg += self.apply_damage(tid, Some(owner), ice_dmg);
                        if let Some(m) = self.mages.get_mut(tid) {
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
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
                    let metal_arcs: Vec<(f32, f32, usize)> = self.boulders.iter()
                        .filter(|b| b.material == Material::Metal && (b.x - x).powi(2) + (b.y - y).powi(2) <= (rad + 140.0).powi(2))
                        .flat_map(|b| {
                            self.mages.iter().filter(move |m| m.alive && m.id != owner && (m.x - b.x).powi(2) + (m.y - b.y).powi(2) <= 180.0 * 180.0)
                                .map(move |m| (b.x, b.y, m.id))
                        }).collect();
                    for (mx, my, tid) in metal_arcs {
                        let (tx, ty) = (self.mages[tid].x, self.mages[tid].y);
                        self.fields.lightning_arcs.push(crate::sim::LightningArc { x0: mx, y0: my, x1: tx, y1: ty, life: 0.22, intensity: 1.0 });
                        self.apply_damage(tid, Some(owner), 16.0 * dmg_pwr);
                    }
                    self.trigger_lightning_strike(x, y, 30.0 * dmg_pwr, Some(owner));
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
                        self.boulders.push(TerrainChunk {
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
            half_w: 20.0, half_h: 16.0, material: Material::Stone, max_hp: 100.0, on_ground_time: 0.0, is_hurled: false,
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
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 8.0 * dmg_pwr);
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
                    for k in 0..34 {
                        let a = (k as f32) * std::f32::consts::TAU / 34.0;
                        let spd = 70.0 + (k % 4) as f32 * 34.0;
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
                        total_elem_dmg += self.apply_damage(tid, Some(owner), 22.0 * dmg_pwr);
                        if let Some(m) = self.mages.get_mut(tid) {
                            m.statuses.shield_hp = (m.statuses.shield_hp - 50.0 * pwr).max(0.0);
                            if m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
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
                        total_elem_dmg += self.apply_damage(tid, Some(owner), (28.0 + shrapnel_bonus) * dmg_pwr);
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
                            total_elem_dmg += self.apply_damage(tid, Some(owner), 18.0 * dmg_pwr);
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
                        let dealt = self.apply_damage(tid, Some(owner), 18.0 * dmg_pwr);
                        if dealt > 0.0 {
                            self.apply_heal(owner, dealt * 0.45);
                        }
                    }
                }
                Rune::Shield => {
                    if direct_target == Some(owner) || seg.delivery == Some(Rune::SelfCast) {
                        if let Some(m) = self.mages.get_mut(owner) {
                            let cap = if seg.amplify_count > 0 { 130.0 } else { 105.0 };
                            let gain = 55.0 * pwr;
                            let dur_sec = if seg.duration_count > 0 { 4.4 } else { 3.4 };
                            m.statuses.shield_hp = (m.statuses.shield_hp + gain).min(cap);
                            m.statuses.shield_timer = m.statuses.shield_timer.max(dur_sec);
                            m.statuses.shield_cd = m.statuses.shield_cd.max(5.2);
                        }
                    } else if allow_leyline_spawn && seg.delivery != Some(Rune::Zone) {
                        let life = 3.8 * dur.min(1.35);
                        let barrier_hp = 110.0 * pwr;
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
                        });
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.shield_cd = m.statuses.shield_cd.max(5.2);
                        }
                        self.push_popup(bx, by - 44.0, "BARRIER DOME!", [0.42, 0.90, 1.0], 1.12);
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
                Rune::Warp => {
                    if let Some(m) = self.mages.get(owner) {
                        let (ox, oy, ax, ay) = (m.x, m.y, m.aim_x, m.aim_y);
                        let (target_x, target_y) = if seg.delivery == Some(Rune::SelfCast) {
                            (ax, ay)
                        } else {
                            (x, y)
                        };
                        let (bx, by) = self.find_safe_blink_pos(ox, oy, target_x, target_y);
                        self.mandalas.push(MandalaEvent {
                            x: ox, y: oy, radius: 28.0,
                            color_a: [0.56, 0.44, 1.0], color_b: [0.95, 0.85, 1.0],
                            dual_weave: false, life: 0.25, max_life: 0.25,
                            primary_rune: Rune::Warp,
                        });
                        self.mandalas.push(MandalaEvent {
                            x: bx, y: by, radius: 34.0,
                            color_a: [0.56, 0.44, 1.0], color_b: [0.95, 0.85, 1.0],
                            dual_weave: true, life: 0.30, max_life: 0.30,
                            primary_rune: Rune::Warp,
                        });
                        let (facing, m_col) = self.mages.get(owner)
                            .map(|mm| (if mm.aim_angle.cos() >= 0.0 { 1.0 } else { -1.0 }, mm.color))
                            .unwrap_or((1.0, [0.6, 0.5, 1.0]));
                        self.push_vfx(crate::sim::VisualEvent::WarpAfterimage {
                            x: ox, y: oy, facing, color: m_col, life: 0.26, max_life: 0.26,
                        });
                        self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                            x: ox, y: oy, radius: 44.0, color: [0.62, 0.35, 1.0], life: 0.32, max_life: 0.32,
                        });
                        self.push_vfx(crate::sim::VisualEvent::PortalFlash {
                            x: bx, y: by, radius: 52.0, color: [0.35, 0.92, 1.0], life: 0.36, max_life: 0.36,
                        });
                        self.push_popup(bx, by - 42.0, "WARP!", [0.76, 0.52, 1.0], 1.15);
                        if let Some(m_mut) = self.mages.get_mut(owner) {
                            m_mut.x = bx;
                            m_mut.y = by;
                            m_mut.vy = m_mut.vy.min(0.0);
                            m_mut.statuses.dodge_timer = m_mut.statuses.dodge_timer.max(0.15);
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
                        let oc_dur = (6.0 * (1.0 + 0.30 * seg.duration_count as f32)).min(10.0);
                        let max_bonus = if seg.amplify_count > 0 { 85.0 } else { 60.0 };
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
                        });
                        if let Some(m) = self.mages.get_mut(owner) {
                            m.statuses.mana_font_cd = m.statuses.mana_font_cd.max(8.5);
                        }
                        self.push_popup(lx, ly - 46.0, "LEY-LINE!", [0.45, 0.92, 1.0], 1.10);
                    }
                }
                Rune::Gather => {
                    let g_rad = if seg.aoe_count > 0 { 320.0 } else { 220.0 };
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
                    for b in &mut self.boulders {
                        if chunks_lifted >= 3 {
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
                    let h_rad2 = (240.0 * seg.aoe_mult()).powi(2);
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
                    let h_spd = (940.0 * seg.speed_mult()).clamp(820.0, 1080.0);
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
                            b.vx = (tdx / td) * 860.0;
                            b.vy = (tdy / td) * 860.0 - 40.0;
                            b.owner = owner;
                            b.is_hurled = true;
                            b.on_ground_time = 0.0;
                            b.life = b.life.max(5.5);
                        }
                    }
                }
                Rune::Transmute => {
                    let t_rad = 180.0 * seg.aoe_mult();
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
                        });
                    }
                }
                Rune::Redirect => {
                    let r_rad2 = (250.0 * seg.aoe_mult()).powi(2);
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
                            let spd = ((p.vx * p.vx + p.vy * p.vy).sqrt().max(440.0)) * 1.20;
                            let tdx = aim_x - p.x;
                            let tdy = aim_y - p.y;
                            let td = (tdx * tdx + tdy * tdy).sqrt().max(1.0);
                            p.vx = (tdx / td) * spd;
                            p.vy = (tdy / td) * spd;
                            p.owner = owner;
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

        // 2. Step delayed & pulse triggers
        if !self.delayed.is_empty() {
            let mut ready_delayed = Vec::new();
            let mut i = 0;
            while i < self.delayed.len() {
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
                self.active_cast_seq = z.cast_seq;
                self.apply_segment_effects_inner(z.owner, &z.segment, z.x, z.y, 0.0, -1.0, None, 0.45, false);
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

        // 5. Step projectiles (with GravityWell capture, Wind drift, Homing, Bounce, Pierce, Reflect)
        if self.projectiles.is_empty() {
            return;
        }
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
                            self.active_cast_seq = p.cast_seq;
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
                            self.active_cast_seq = 0;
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
                    self.active_cast_seq = p.cast_seq;
                    self.apply_segment_effects_inner(p.owner, &p.segment, p.x, p.y, 0.0, 0.0, None, p.power_bonus * 0.4, false);
                    self.active_cast_seq = 0;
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
                continue;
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
                self.active_cast_seq = p.cast_seq;
                self.apply_segment_effects(p.owner, &p.segment, p.x, p.y, dx, dy, target, bonus);
            }
            self.active_cast_seq = p.cast_seq;
            self.dispatch_tail_triggers(p.owner, &p.tail_segments, p.x, p.y, dx, dy, expired, bonus);
            self.active_cast_seq = 0;
        }
    }

    fn resolve_mid_air_clashes(&mut self) {
        let n = self.projectiles.len();
        if n < 2 {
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
