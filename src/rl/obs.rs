use crate::runes::{detect_weave, OffHandMode, SPELL_EMBED_DIM};
use crate::sim::{
    ArenaMode, MageInput, SimState, MAGE_MAX_HP, MAGE_MAX_MANA, SUDDEN_DEATH_START, WORLD_H,
    WORLD_W,
};
use serde::{Deserialize, Serialize};

pub const OBS_DIM: usize = 148;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DualHandAction {
    pub aim_dx: f32,
    pub aim_dy: f32,
    pub move_dir: u8,          // 0=Left, 1=Idle, 2=Right
    pub jump: u8,              // 0=None, 1=Jump
    pub main_hand: u8,         // 0=Idle, 1=Slot0, 2=Slot1
    pub off_hand: u8,          // 0=Idle, 1=Slot2, 2=Slot3
    pub off_hand_mode: OffHandMode,
}

impl Default for DualHandAction {
    fn default() -> Self {
        Self {
            aim_dx: 0.0,
            aim_dy: 0.0,
            move_dir: 1,
            jump: 0,
            main_hand: 0,
            off_hand: 0,
            off_hand_mode: OffHandMode::Converge,
        }
    }
}

impl DualHandAction {
    pub fn to_mage_input(self, mage_x: f32, mage_y: f32) -> MageInput {
        MageInput {
            move_dir: (self.move_dir as i8) - 1,
            jump: self.jump > 0,
            aim_target_x: (mage_x + self.aim_dx * 320.0).clamp(0.0, WORLD_W),
            aim_target_y: (mage_y + self.aim_dy * 320.0).clamp(0.0, WORLD_H),
            main_hand_cast: self.main_hand,
            off_hand_cast: self.off_hand,
            off_hand_mode: self.off_hand_mode,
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
    let compiled = m.grimoire.compile_all();
    for s in 0..2 {
        if m.cooldowns[s] <= 0.0 && m.mana >= compiled[s].mana_cost {
            mask.main_hand[s + 1] = true;
        }
    }
    for s in 0..2 {
        if m.cooldowns[s + 2] <= 0.0 && m.mana >= compiled[s + 2].mana_cost {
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
    out[7] = me.hp / MAGE_MAX_HP;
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
        out[base + 4] = o.hp / MAGE_MAX_HP;
        out[base + 5] = o.mana / MAGE_MAX_MANA;
        out[base + 6] = if sim.mode == ArenaMode::Team2v2 && o.team == me.team {
            1.0
        } else {
            -1.0
        };
        out[base + 7] = if o.statuses.wet > 0.0 { 1.0 } else { 0.0 };
        out[base + 8] = if o.statuses.shield_hp > 0.0 { 1.0 } else { 0.0 };
        out[base + 9] = if o.statuses.reflect_timer > 0.0 { 1.0 } else { 0.0 };
    }

    // [48..64] Tactical arena vision: 8 radial terrain rays + nearest enemy projectile + gravity well + local wind
    for r in 0..8 {
        let ang = (r as f32) * std::f32::consts::FRAC_PI_4;
        let dx = ang.cos();
        let dy = ang.sin();
        let mut dist = 1.0_f32;
        for step in 1..=12 {
            let d = (step as f32) * 28.0;
            let px = me.x + dx * d;
            let py = me.y + dy * d;
            if px <= 4.0 || px >= WORLD_W - 4.0 || py >= WORLD_H - 4.0 || sim.terrain.is_solid_world(px, py)
            {
                dist = (step as f32) / 12.0;
                break;
            }
        }
        out[48 + r] = dist;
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

    // [64..128] 4 Grimoire spell embeddings (4 x 16 = 64 floats)
    let compiled = me.grimoire.compile_all();
    for s in 0..4 {
        let base = 64 + s * SPELL_EMBED_DIM;
        out[base..base + SPELL_EMBED_DIM].copy_from_slice(&compiled[s].embedding);
    }

    // [128..148] Cooldowns, mana readiness, and Dual-Cast Weaving compatibility matrix!
    for s in 0..4 {
        out[128 + s] = if me.cooldowns[s] <= 0.0 { 1.0 } else { 0.0 };
        out[132 + s] = if me.mana >= compiled[s].mana_cost { 1.0 } else { 0.0 };
        out[136 + s] = (me.cooldowns[s] / 3.0).min(1.0);
    }
    // 4 pairwise weave compatibility flags: (M0,O0), (M0,O1), (M1,O0), (M1,O1)
    let mut widx = 0;
    for m_slot in 0..2 {
        for o_slot in 2..4 {
            let compat = detect_weave(
                compiled[m_slot].primary_effect,
                compiled[o_slot].primary_effect,
            )
            .is_some();
            out[140 + widx] = if compat { 1.0 } else { 0.0 };
            widx += 1;
        }
    }
    out[144] = me.main_hand_glow;
    out[145] = me.off_hand_glow;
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
    pub kills: u32,
    pub reflects: u32,
    pub weaves: u32,
    pub hp: f32,
    pub alive: bool,
}

impl RewardSnapshot {
    pub fn from_sim(sim: &SimState, mage_id: usize) -> Self {
        let m = &sim.mages[mage_id];
        Self {
            damage_dealt: m.damage_dealt,
            damage_taken: m.damage_taken,
            kills: m.kills,
            reflects: m.reflects,
            weaves: m.weaves,
            hp: m.hp,
            alive: m.alive,
        }
    }
}

/// Honest combat-outcome reward (NO passive cast-spam or spell-length shaping).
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
    let d_kills = curr.kills.saturating_sub(prev.kills);
    let d_reflects = curr.reflects.saturating_sub(prev.reflects);

    r += d_dealt * 0.015;
    r -= d_taken * 0.012;
    r += (d_kills as f32) * 2.0;
    r += (d_reflects as f32) * 0.45;

    // Effective clutch heal only when genuinely low HP (no self-damage farming)
    if prev.alive && curr.alive && prev.hp < MAGE_MAX_HP * 0.45 && curr.hp > prev.hp + 1.0 && d_taken == 0.0 {
        r += (curr.hp - prev.hp) * 0.006;
    }

    if prev.alive && !curr.alive {
        r -= 1.8;
    }
    if round_over {
        if won {
            r += 3.0;
        } else if draw {
            r -= 0.8;
        } else {
            r -= 1.5;
        }
    }
    r
}
