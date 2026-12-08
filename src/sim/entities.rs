use crate::runes::{detect_weave, CompiledSpell, Grimoire, LiveRuneBuffer, OffHandMode, Rune, SPELL_EMBED_DIM};
use serde::{Deserialize, Serialize};

pub const MAGE_MAX_HP: f32 = 250.0;
pub const MAGE_MAX_MANA: f32 = 150.0;
pub const MANA_REGEN_GROUND: f32 = 22.0;
pub const MANA_REGEN_AIR: f32 = 9.0;
pub const MAGE_RADIUS: f32 = 18.0;
pub const CURSOR_MAX_ANGULAR_SPEED: f32 = 7.5; // rad/s physical cursor inertia

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatusEffects {
    pub burning: f32,
    pub wet: f32,
    pub chilled: f32,
    pub frozen: f32,
    pub corroded: f32,
    pub silenced: f32,
    pub cleanse_immunity: f32,
    pub shield_hp: f32,
    pub shield_timer: f32,
    #[serde(default)]
    pub shield_cd: f32,
    pub reflect_timer: f32,
    #[serde(default)]
    pub reflect_cd: f32,
}

impl StatusEffects {
    pub fn tick(&mut self, dt: f32) {
        self.burning = (self.burning - dt).max(0.0);
        self.wet = (self.wet - dt).max(0.0);
        self.chilled = (self.chilled - dt).max(0.0);
        self.frozen = (self.frozen - dt).max(0.0);
        self.corroded = (self.corroded - dt).max(0.0);
        self.silenced = (self.silenced - dt).max(0.0);
        self.cleanse_immunity = (self.cleanse_immunity - dt).max(0.0);
        self.shield_timer = (self.shield_timer - dt).max(0.0);
        if self.shield_timer <= 0.0 {
            self.shield_hp = 0.0;
        }
        self.shield_cd = (self.shield_cd - dt).max(0.0);
        self.reflect_timer = (self.reflect_timer - dt).max(0.0);
        self.reflect_cd = (self.reflect_cd - dt).max(0.0);
    }

    pub fn cleanse(&mut self) {
        self.burning = 0.0;
        self.wet = 0.0;
        self.chilled = 0.0;
        self.frozen = 0.0;
        self.corroded = 0.0;
        self.silenced = 0.0;
        self.cleanse_immunity = 1.5;
    }
}


/// Live behavioral profile of a mage observed during the current match/series (ZERO hardcoded classes!).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpponentStyleCounters {
    pub total_casts: u32,
    pub offensive_casts: u32,
    pub defensive_casts: u32,
    pub mobility_casts: u32,
    pub heal_casts: u32,
    pub reflect_shield_casts: u32,
    pub elem_counts: [u32; 5], // [Fire/Elec, Water/Ice, Earth/Shatter, Wind/Grav/Force, Acid/Arcane]
    pub airborne_ticks: u32,
    pub total_ticks: u32,
    pub avg_combat_dist: f32,
}

impl OpponentStyleCounters {
    pub fn record_cast(&mut self, comp: &CompiledSpell) {
        self.total_casts += 1;
        for seg in &comp.segments {
            for &ef in &seg.effects {
                match ef {
                    Rune::Fire | Rune::Lightning => {
                        self.offensive_casts += 1;
                        self.elem_counts[0] += 1;
                    }
                    Rune::Water | Rune::Ice => {
                        self.offensive_casts += 1;
                        self.elem_counts[1] += 1;
                    }
                    Rune::Earth | Rune::Shatter => {
                        self.offensive_casts += 1;
                        self.elem_counts[2] += 1;
                    }
                    Rune::Wind | Rune::GravityWell | Rune::ForcePush => {
                        self.mobility_casts += 1;
                        self.elem_counts[3] += 1;
                    }
                    Rune::Acid | Rune::ManaDrain => {
                        self.offensive_casts += 1;
                        self.elem_counts[4] += 1;
                    }
                    Rune::Heal | Rune::Siphon | Rune::Cleanse => {
                        self.heal_casts += 1;
                    }
                    Rune::Shield | Rune::Reflect => {
                        self.defensive_casts += 1;
                        self.reflect_shield_casts += 1;
                    }
                    Rune::Blink | Rune::Swap => {
                        self.mobility_casts += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn to_feature_vec(&self) -> [f32; 10] {
        let tc = (self.total_casts.max(1)) as f32;
        let tt = (self.total_ticks.max(1)) as f32;
        [
            self.offensive_casts as f32 / tc,
            self.defensive_casts as f32 / tc,
            self.mobility_casts as f32 / tc,
            self.heal_casts as f32 / tc,
            self.elem_counts[0] as f32 / tc,
            self.elem_counts[1] as f32 / tc,
            self.elem_counts[2] as f32 / tc,
            self.elem_counts[3] as f32 / tc,
            self.airborne_ticks as f32 / tt,
            (self.avg_combat_dist / 1000.0).clamp(0.0, 2.0),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct MageState {
    pub id: usize,
    pub name: String,
    pub controller_label: String,
    pub team: u8,
    pub alive: bool,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub aim_x: f32,
    pub aim_y: f32,
    pub aim_angle: f32,
    pub aim_dist: f32,
    pub hp: f32,
    pub mana: f32,
    pub grounded: bool,
    pub on_ice: bool,
    pub jumps_left: u8,
    pub statuses: StatusEffects,
    pub off_hand_mode: OffHandMode,
    pub grimoire: Grimoire,
    pub cached_embeds: [[f32; SPELL_EMBED_DIM]; 4],
    pub cached_mana_costs: [f32; 4],
    pub cached_weave_compat: [f32; 4],
    pub cooldowns: [f32; 4],
    pub main_buf: LiveRuneBuffer,
    pub off_buf: LiveRuneBuffer,
    pub cast_history: Vec<String>,
    pub cast_history_embeds: [[f32; SPELL_EMBED_DIM]; 4],
    pub style_counters: OpponentStyleCounters,
    pub main_hand_glow: f32,
    pub off_hand_glow: f32,
    pub last_main_cast_time: f32,
    pub last_off_cast_time: f32,
    pub last_main_elem: Option<Rune>,
    pub last_off_elem: Option<Rune>,
    pub color: [f32; 3],
    pub cape: [[f32; 2]; 6],
    pub cape_prev: [[f32; 2]; 6],
    // Combat telemetry for honest PPO reward & analytics
    pub damage_dealt: f32,
    pub damage_taken: f32,
    pub kills: u32,
    pub reflects: u32,
    pub weaves: u32,
    pub last_hit_by: Option<usize>,
    pub last_knockback_time: f32,
    pub stuck_timer: f32,
    pub last_x: f32,
    pub unstuck_dir: i8,
}

impl MageState {
    pub fn new(id: usize, team: u8, x: f32, y: f32, color: [f32; 3]) -> Self {
        let mut cape = [[x, y]; 6];
        for (i, node) in cape.iter_mut().enumerate() {
            node[0] = x - (i as f32) * 5.0;
            node[1] = y + (i as f32) * 5.0;
        }
        let mut m = Self {
            id,
            name: format!("Mage-{}", id + 1),
            controller_label: "[NN · Untrained]".to_string(),
            team,
            alive: true,
            x,
            y,
            vx: 0.0,
            vy: 0.0,
            aim_x: x + 160.0,
            aim_y: y,
            aim_angle: 0.0,
            aim_dist: 160.0,
            hp: MAGE_MAX_HP,
            mana: MAGE_MAX_MANA,
            grounded: false,
            on_ice: false,
            jumps_left: 2,
            statuses: StatusEffects::default(),
            off_hand_mode: OffHandMode::Converge,
            grimoire: Grimoire::default(),
            cached_embeds: [[0.0; SPELL_EMBED_DIM]; 4],
            cached_mana_costs: [15.0; 4],
            cached_weave_compat: [0.0; 4],
            cooldowns: [0.0; 4],
            main_buf: LiveRuneBuffer::default(),
            off_buf: LiveRuneBuffer::default(),
            cast_history: Vec::with_capacity(4),
            cast_history_embeds: [[0.0; SPELL_EMBED_DIM]; 4],
            style_counters: OpponentStyleCounters::default(),
            main_hand_glow: 0.0,
            off_hand_glow: 0.0,
            last_main_cast_time: -10.0,
            last_off_cast_time: -10.0,
            last_main_elem: None,
            last_off_elem: None,
            color,
            cape,
            cape_prev: cape,
            damage_dealt: 0.0,
            damage_taken: 0.0,
            kills: 0,
            reflects: 0,
            weaves: 0,
            last_hit_by: None,
            last_knockback_time: -10.0,
            stuck_timer: 0.0,
            last_x: x,
            unstuck_dir: 0,
        };
        m.refresh_grimoire_cache();
        m
    }

    pub fn set_grimoire(&mut self, grimoire: Grimoire) {
        self.grimoire = grimoire;
        self.refresh_grimoire_cache();
    }

    pub fn refresh_grimoire_cache(&mut self) {
        let compiled = self.grimoire.compile_all();
        for s in 0..4 {
            self.cached_embeds[s] = compiled[s].embedding;
            self.cached_mana_costs[s] = compiled[s].mana_cost;
        }
        let mut widx = 0;
        for m_slot in 0..2 {
            for o_slot in 2..4 {
                self.cached_weave_compat[widx] = if detect_weave(
                    compiled[m_slot].primary_effect,
                    compiled[o_slot].primary_effect,
                )
                .is_some()
                {
                    1.0
                } else {
                    0.0
                };
                widx += 1;
            }
        }
    }

    /// Updates cursor position with physical angular inertia (no instant 180-deg teleport in 1 tick).
    pub fn steer_cursor_toward(&mut self, target_x: f32, target_y: f32, dt: f32) {
        let dx = target_x - self.x;
        let dy = target_y - self.y;
        let desired_dist = (dx * dx + dy * dy).sqrt().clamp(40.0, 520.0);
        let desired_angle = dy.atan2(dx);

        let mut diff = desired_angle - self.aim_angle;
        while diff > std::f32::consts::PI {
            diff -= std::f32::consts::TAU;
        }
        while diff < -std::f32::consts::PI {
            diff += std::f32::consts::TAU;
        }
        let max_step = CURSOR_MAX_ANGULAR_SPEED * dt;
        self.aim_angle += diff.clamp(-max_step, max_step);
        self.aim_dist += (desired_dist - self.aim_dist) * (10.0 * dt).min(1.0);
        self.aim_x = self.x + self.aim_angle.cos() * self.aim_dist;
        self.aim_y = self.y + self.aim_angle.sin() * self.aim_dist;
    }

    /// Updates Verlet cloth cape nodes following the mage's body & wind.
    pub fn step_cape(&mut self, wind_x: f32, wind_y: f32, dt: f32) {
        self.cape[0] = [self.x, self.y - 6.0];
        self.cape_prev[0] = self.cape[0];
        for i in 1..self.cape.len() {
            let cur = self.cape[i];
            let prev = self.cape_prev[i];
            let vx = (cur[0] - prev[0]) * 0.92 + wind_x * 0.012 * dt;
            let vy = (cur[1] - prev[1]) * 0.92 + (420.0 + wind_y * 0.5) * dt * dt;
            self.cape_prev[i] = cur;
            self.cape[i] = [cur[0] + vx, cur[1] + vy];
        }
        let seg_len = 7.5_f32;
        for _ in 0..3 {
            for i in 1..self.cape.len() {
                let p0 = self.cape[i - 1];
                let p1 = self.cape[i];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let dist = (dx * dx + dy * dy).sqrt().max(0.001);
                let diff = (dist - seg_len) / dist;
                self.cape[i][0] -= dx * diff;
                self.cape[i][1] -= dy * diff;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Boulder {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub mass: f32,
    pub angle: f32,
    pub ang_vel: f32,
    pub hp: f32,
    pub life: f32,
    pub owner: usize,
    pub is_magma: bool,
    pub is_ice: bool,
}

#[derive(Debug, Clone)]
pub struct GravityWell {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub strength: f32,
    pub life: f32,
    pub max_life: f32,
    pub owner: usize,
}
