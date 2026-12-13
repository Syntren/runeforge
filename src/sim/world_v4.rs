use crate::sim::entities::{Boulder, MAGE_RADIUS, MAX_CHUNKS};
use crate::sim::fields::{LightningArc, ParticleKind, MAX_PARTICLES};
use crate::sim::terrain::{Biome, Material, CELL_SIZE, GRID_H, GRID_W, WORLD_H, WORLD_W};
use crate::sim::{ClashFlash, SimState};

/// Living thorny vine patch spawned by `Rune::Briar` (`T1..=T4`).
#[derive(Debug, Clone)]
pub struct BriarPatch {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub owner: usize,
    pub tier: u8,
    pub burning_timer: f32,
    pub tick_timer: f32,
    pub blue_hellfire: bool,
}

/// Karmic soul tether spawned by `Rune::SoulLink` (`T1..=T4`).
/// Links 2 (or up to 3 at T4) enemies in 2v2/FFA/3v1, or caster <-> enemy in 1v1.
#[derive(Debug, Clone)]
pub struct SoulLinkEntity {
    pub owner: usize,
    pub targets: [usize; 3],
    pub target_count: u8,
    pub share_frac: f32,
    pub life: f32,
    pub max_life: f32,
    pub max_range: f32,
    pub tier: u8,
    pub mirror_debuffs: bool,
}

/// Physical anti-magic dome spawned by `Rune::NullField` (`T1..=T4`).
#[derive(Debug, Clone)]
pub struct NullFieldEntity {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub owner: usize,
    pub tier: u8,
}

/// Delayed second detonation wave for `Catalyst` T4 (`Resonant Cataclysm`, +0.18s).
#[derive(Debug, Clone)]
pub struct CatalystWave {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub owner: usize,
    pub power: f32,
    pub delay: f32,
}

/// Hanging glacial stalactite on Frozen Glacier Citadel (strict Left <-> Right symmetry).
#[derive(Debug, Clone)]
pub struct IceStalactite {
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub intact: bool,
}

/// Conductive Tesla Coil node on Obsidian Prism Sanctum vertical Metal columns.
#[derive(Debug, Clone)]
pub struct TeslaCoil {
    pub x: f32,
    pub y: f32,
    pub pair_idx: usize,
    pub charge_timer: f32,
    pub arc_cd: f32,
    pub owner: i32,
}

/// Periodic symmetric biome vent: `kind == 0` = Magma Geyser (ObsidianMagmaRift),
/// `kind == 1` = Tidal Water Jet (SunkenFloodedTemple).
#[derive(Debug, Clone)]
pub struct BiomeVent {
    pub x: f32,
    pub y: f32,
    pub kind: u8,
    pub period: f32,
    pub telegraph_dur: f32,
    pub erupt_dur: f32,
    pub phase: f32,
}

impl BiomeVent {
    #[inline]
    pub fn is_telegraphing(&self) -> bool {
        let t = self.phase % self.period;
        t >= (self.period - self.telegraph_dur - self.erupt_dur) && t < (self.period - self.erupt_dur)
    }

    #[inline]
    pub fn is_erupting(&self) -> bool {
        let t = self.phase % self.period;
        t >= (self.period - self.erupt_dur)
    }
}

/// Symmetric load-bearing bridge support strut on Grand Mage Spire.
#[derive(Debug, Clone)]
pub struct SupportBeam {
    pub x: f32,
    pub y: f32,
    pub bridge_gx0: usize,
    pub bridge_gx1: usize,
    pub bridge_gy0: usize,
    pub bridge_gy1: usize,
    pub intact: bool,
}

/// Symmetric vertical wind updraft column on Shattered Sky Islands.
#[derive(Debug, Clone)]
pub struct AirUpdraft {
    pub x: f32,
    pub y_top: f32,
    pub y_bot: f32,
    pub half_w: f32,
    pub strength: f32,
}

/// Symmetric fragile Arcane Relay Pylon on Alchemical Vault (+22 MP once per round on break).
#[derive(Debug, Clone)]
pub struct RelayPylon {
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub intact: bool,
}

/// Electrified Storm Cloud formed by `Steam + Lightning` (`STORM CLOUD!`, 2.5s).
#[derive(Debug, Clone)]
pub struct StormCloud {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub zap_timer: f32,
    pub owner: usize,
}

impl SimState {
    /// Initializes deterministic, strictly Left <-> Right symmetric interactive biome objects for all 7 maps.
    pub fn init_biome_interactives(&mut self) {
        self.stalactites.clear();
        self.tesla_coils.clear();
        self.biome_vents.clear();
        self.support_beams.clear();
        self.updrafts.clear();
        self.relay_pylons.clear();
        self.storm_clouds.clear();

        match self.biome {
            Biome::FrozenGlacierCitadel => {
                // 4 symmetric glacial stalactites hanging under the upper ice arches (exact x <-> 3200 - x)
                for &x in &[760.0_f32, 1240.0, 1960.0, 2440.0] {
                    self.stalactites.push(IceStalactite {
                        x,
                        y: 786.0,
                        hp: 20.0,
                        intact: true,
                    });
                }
            }
            Biome::ObsidianPrismSanctum => {
                // 2 symmetric pairs of Tesla Coils on the vertical Metal prism columns
                // Outer pair: cols at gx 210..224 (x=868) & 576..590 (x=2332)
                self.tesla_coils.push(TeslaCoil { x: 868.0, y: 860.0, pair_idx: 1, charge_timer: 0.0, arc_cd: 0.0, owner: -1 });
                self.tesla_coils.push(TeslaCoil { x: 2332.0, y: 860.0, pair_idx: 0, charge_timer: 0.0, arc_cd: 0.0, owner: -1 });
                // Inner pair: cols at gx 325..339 (x=1328) & 461..475 (x=1872)
                self.tesla_coils.push(TeslaCoil { x: 1328.0, y: 920.0, pair_idx: 3, charge_timer: 0.0, arc_cd: 0.0, owner: -1 });
                self.tesla_coils.push(TeslaCoil { x: 1872.0, y: 920.0, pair_idx: 2, charge_timer: 0.0, arc_cd: 0.0, owner: -1 });
            }
            Biome::ObsidianMagmaRift => {
                // Symmetric Magma Geysers erupting every 13s with 1.2s telegraph
                for &x in &[1040.0_f32, 2160.0] {
                    self.biome_vents.push(BiomeVent {
                        x,
                        y: 1430.0,
                        kind: 0,
                        period: 13.0,
                        telegraph_dur: 1.2,
                        erupt_dur: 2.0,
                        phase: 5.0,
                    });
                }
            }
            Biome::GrandMageSpire => {
                // Symmetric load-bearing wooden struts under side bridges (gx 244..256 & 544..556)
                self.support_beams.push(SupportBeam {
                    x: 1000.0,
                    y: 1188.0,
                    bridge_gx0: 210,
                    bridge_gx1: 310,
                    bridge_gy0: 250,
                    bridge_gy1: 264,
                    intact: true,
                });
                self.support_beams.push(SupportBeam {
                    x: 2200.0,
                    y: 1188.0,
                    bridge_gx0: 490,
                    bridge_gx1: 590,
                    bridge_gy0: 250,
                    bridge_gy1: 264,
                    intact: true,
                });
            }
            Biome::ShatteredSkyIslands => {
                // Symmetric vertical air updrafts near abyss edges (outer & inner gaps)
                for &(x, hw) in &[(260.0_f32, 68.0), (1080.0, 64.0), (2120.0, 64.0), (2940.0, 68.0)] {
                    self.updrafts.push(AirUpdraft {
                        x,
                        y_top: 420.0,
                        y_bot: 1540.0,
                        half_w: hw,
                        strength: 520.0,
                    });
                }
            }
            Biome::SunkenFloodedTemple => {
                // Symmetric Tidal Water Jets from floor drainage grates
                for &x in &[1120.0_f32, 2080.0] {
                    self.biome_vents.push(BiomeVent {
                        x,
                        y: 1390.0,
                        kind: 1,
                        period: 11.0,
                        telegraph_dur: 1.0,
                        erupt_dur: 2.0,
                        phase: 4.0,
                    });
                }
            }
            Biome::AlchemicalVault => {
                // Symmetric Arcane Relay Pylons (+22 MP once per round on destruction)
                for &x in &[880.0_f32, 2320.0] {
                    self.relay_pylons.push(RelayPylon {
                        x,
                        y: 1020.0,
                        hp: 45.0,
                        max_hp: 45.0,
                        intact: true,
                    });
                }
            }
        }
    }

    /// Marks enemy attribution for Ring-Out / Void-KO tracking (`last_enemy_hit_time` / `last_enemy_hit_by`).
    #[inline]
    pub fn mark_enemy_hit(&mut self, target_id: usize, attacker_id: usize) {
        if target_id == attacker_id {
            return;
        }
        let is_team_ally = self.mode.is_team_mode()
            && self.mages.get(target_id).map(|m| m.team)
                == self.mages.get(attacker_id).map(|m| m.team);
        if is_team_ally {
            return;
        }
        let now = self.time;
        if let Some(t) = self.mages.get_mut(target_id) {
            t.last_enemy_hit_time = now;
            t.last_enemy_hit_by = attacker_id as i32;
            t.last_hit_by = Some(attacker_id);
        }
    }

    /// Attributes bridge/floor destruction directly underneath an enemy mage for honest Ring-Out credit.
    pub fn credit_bridge_destruction(&mut self, wx: f32, wy: f32, radius: f32, attacker_id: usize) {
        let now = self.time;
        let att_team = self.mages.get(attacker_id).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let rx = (radius + 64.0).max(90.0);
        for m in &mut self.mages {
            if !m.alive || m.id == attacker_id {
                continue;
            }
            if is_team && Some(m.team) == att_team {
                continue;
            }
            if (m.x - wx).abs() <= rx && wy >= m.y - 12.0 && wy <= m.y + MAGE_RADIUS + radius + 56.0 {
                m.last_enemy_hit_time = now;
                m.last_enemy_hit_by = attacker_id as i32;
                m.last_hit_by = Some(attacker_id);
            }
        }
    }

    /// Returns the highest tier (`1..=4`) of any enemy `NullField` containing `(x, y)`, or `0` if none.
    #[inline]
    pub fn enemy_null_field_tier(&self, actor_id: usize, x: f32, y: f32) -> u8 {
        if self.null_fields.is_empty() {
            return 0;
        }
        let actor_team = self.mages.get(actor_id).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let mut best = 0u8;
        for nf in &self.null_fields {
            if nf.owner == actor_id {
                continue;
            }
            if is_team && self.mages.get(nf.owner).map(|m| m.team) == actor_team {
                continue;
            }
            let dx = x - nf.x;
            let dy = y - nf.y;
            if dx * dx + dy * dy <= nf.radius * nf.radius {
                best = best.max(nf.tier);
            }
        }
        best
    }

    /// Checks whether a ray `(x0, y0) -> (x1, y1)` enters an enemy `NullField` and returns
    /// `(best_tier, clipped_end_opt)` where `clipped_end_opt` is set when T4 severs the beam.
    pub fn check_beam_vs_null_fields(
        &self,
        owner: usize,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    ) -> (u8, Option<(f32, f32)>) {
        if self.null_fields.is_empty() {
            return (0, None);
        }
        let owner_team = self.mages.get(owner).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-4 {
            return (0, None);
        }
        let mut best_tier = 0u8;
        let mut best_t = 2.0_f32;
        for nf in &self.null_fields {
            if nf.owner == owner {
                continue;
            }
            if is_team && self.mages.get(nf.owner).map(|m| m.team) == owner_team {
                continue;
            }
            // Ray-circle intersection
            let fx = x0 - nf.x;
            let fy = y0 - nf.y;
            let b = 2.0 * (fx * dx + fy * dy);
            let c = fx * fx + fy * fy - nf.radius * nf.radius;
            let disc = b * b - 4.0 * len2 * c;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let t1 = (-b - sq) / (2.0 * len2);
                let t2 = (-b + sq) / (2.0 * len2);
                if (t1 >= 0.0 && t1 <= 1.0) || (t2 >= 0.0 && t2 <= 1.0) || (t1 < 0.0 && t2 > 1.0) {
                    best_tier = best_tier.max(nf.tier);
                    if nf.tier >= 4 {
                        let t_hit = t1.clamp(0.0, 1.0);
                        if t_hit < best_t {
                            best_t = t_hit;
                        }
                    }
                }
            }
        }
        let clipped = if best_tier >= 4 && best_t <= 1.0 {
            Some((x0 + dx * best_t, y0 + dy * best_t))
        } else {
            None
        };
        (best_tier, clipped)
    }

    /// Mirrors elemental debuffs (`0=Burn, 1=Chilled/Slow, 2=Corroded/Acid`) across active T3+ SoulLinks.
    pub fn mirror_soul_link_debuff(&mut self, target_id: usize, kind: u8, duration: f32) {
        if self.soul_links.is_empty() || duration <= 0.0 {
            return;
        }
        let mut linked: [Option<usize>; 4] = [None; 4];
        let mut count = 0usize;
        for sl in &self.soul_links {
            if !sl.mirror_debuffs {
                continue;
            }
            let n = (sl.target_count as usize).min(3);
            let mut contains = false;
            for i in 0..n {
                if sl.targets[i] == target_id {
                    contains = true;
                    break;
                }
            }
            if contains {
                for i in 0..n {
                    let other = sl.targets[i];
                    if other != target_id && other != sl.owner && count < 4 {
                        linked[count] = Some(other);
                        count += 1;
                    }
                }
            }
        }
        for i in 0..count {
            if let Some(oid) = linked[i] {
                if let Some(m) = self.mages.get_mut(oid) {
                    if m.alive && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                        match kind {
                            0 => m.statuses.burning = m.statuses.burning.max(duration * 0.75),
                            1 => m.statuses.chilled = m.statuses.chilled.max(duration * 0.75),
                            _ => m.statuses.corroded = m.statuses.corroded.max(duration * 0.75),
                        }
                    }
                }
            }
        }
    }

    /// Drops any intact Ice Stalactites within `radius` of `(x, y)` into heavy falling Ice TerrainChunks.
    pub fn trigger_stalactite_near(&mut self, x: f32, y: f32, radius: f32, owner: Option<usize>) {
        if self.stalactites.is_empty() {
            return;
        }
        let r2 = (radius + 36.0) * (radius + 36.0);
        let mut dropped = Vec::new();
        for st in &mut self.stalactites {
            if !st.intact {
                continue;
            }
            let dx = st.x - x;
            let dy = st.y - y;
            if dx * dx + dy * dy <= r2 {
                st.intact = false;
                dropped.push((st.x, st.y));
            }
        }
        let own_id = owner.unwrap_or(usize::MAX);
        for (sx, sy) in dropped {
            if self.boulders.len() >= MAX_CHUNKS {
                self.boulders.remove(0);
            }
            self.boulders.push(Boulder {
                x: sx,
                y: sy + 18.0,
                vx: 0.0,
                vy: 190.0,
                half_w: 14.0,
                half_h: 28.0,
                radius: 22.0,
                mass: 4.2,
                material: Material::Ice,
                angle: 0.0,
                ang_vel: 0.0,
                hp: 60.0,
                max_hp: 60.0,
                life: 6.5,
                on_ground_time: 0.0,
                owner: own_id,
                is_magma: false,
                is_ice: true,
                is_hurled: true,
                portal_tp_cd: 0.0,
                tier: 2,
            });
            if self.record_visual_events {
                self.push_popup(sx, sy - 16.0, "STALACTITE DROP!", [0.62, 0.94, 1.0], 1.24);
                self.push_event("STALACTITE DROP!".to_string(), [0.62, 0.94, 1.0]);
                self.add_shake(4.5);
            }
        }
    }

    /// Charges any Tesla Coil within `radius` of `(x, y)` (and its symmetric twin) for 2.5s.
    pub fn charge_tesla_coil_near(&mut self, x: f32, y: f32, radius: f32, owner: usize) -> bool {
        if self.tesla_coils.is_empty() {
            return false;
        }
        let r2 = (radius + 48.0) * (radius + 48.0);
        let mut charged_pair: Option<(usize, usize)> = None;
        for i in 0..self.tesla_coils.len() {
            let dx = self.tesla_coils[i].x - x;
            let dy = self.tesla_coils[i].y - y;
            if dx * dx + dy * dy <= r2 {
                let p = self.tesla_coils[i].pair_idx;
                charged_pair = Some((i, p));
                break;
            }
        }
        if let Some((a, b)) = charged_pair {
            let was_idle = self.tesla_coils[a].charge_timer <= 0.0;
            self.tesla_coils[a].charge_timer = 2.5;
            self.tesla_coils[a].owner = owner as i32;
            if b < self.tesla_coils.len() {
                self.tesla_coils[b].charge_timer = 2.5;
                self.tesla_coils[b].owner = owner as i32;
            }
            if was_idle && self.record_visual_events {
                let mx = (self.tesla_coils[a].x + self.tesla_coils[b].x) * 0.5;
                let my = (self.tesla_coils[a].y + self.tesla_coils[b].y) * 0.5;
                self.push_popup(mx, my - 28.0, "TESLA ARC!", [0.55, 0.92, 1.0], 1.28);
                self.push_event("TESLA ARC CHARGED!".to_string(), [0.55, 0.92, 1.0]);
            }
            true
        } else {
            false
        }
    }

    /// Damages any intact Arcane Relay Pylon within `radius` of `(x, y)`; grants `+22 MP` once on break.
    pub fn damage_relay_pylon_near(&mut self, x: f32, y: f32, radius: f32, dmg: f32, owner: Option<usize>) {
        if self.relay_pylons.is_empty() || dmg <= 0.0 {
            return;
        }
        let r2 = (radius + 26.0) * (radius + 26.0);
        let mut broken = Vec::new();
        for py in &mut self.relay_pylons {
            if !py.intact {
                continue;
            }
            let dx = py.x - x;
            let dy = py.y - y;
            if dx * dx + dy * dy <= r2 {
                py.hp -= dmg;
                if py.hp <= 0.0 {
                    py.hp = 0.0;
                    py.intact = false;
                    broken.push((py.x, py.y));
                }
            }
        }
        for (px, py) in broken {
            if let Some(oid) = owner {
                if let Some(m) = self.mages.get_mut(oid) {
                    if m.alive {
                        m.mana = (m.mana + 22.0).min(m.max_mana());
                    }
                }
            }
            for k in 0..10 {
                let ang = (k as f32) * std::f32::consts::TAU / 10.0;
                self.fields.spawn_particle(
                    px,
                    py,
                    ang.cos() * 210.0,
                    ang.sin() * 210.0 - 40.0,
                    0.55,
                    ParticleKind::Spark,
                    owner.map(|o| o as i8).unwrap_or(-1),
                );
            }
            if self.record_visual_events {
                self.clash_flashes.push(ClashFlash {
                    x: px,
                    y: py,
                    radius: 56.0,
                    color: [0.46, 0.94, 1.0],
                    life: 0.34,
                });
                self.push_popup(px, py - 32.0, "PYLON +22 MP!", [0.46, 0.94, 1.0], 1.24);
                self.push_event("ARCANE PYLON SHATTERED (+22 MP)!".to_string(), [0.46, 0.94, 1.0]);
            }
        }
    }

    /// Ignites any `BriarPatch`es or `Material::Briar` cells near `(x, y)` in a chain wildfire (`BRIAR IGNITED!`).
    pub fn ignite_briar_near(&mut self, x: f32, y: f32, radius: f32, owner: Option<usize>) -> bool {
        let mut ignited_any = false;
        let r_check = radius + 48.0;
        let mut newly_lit: Vec<(f32, f32, bool)> = Vec::new();
        for bp in &mut self.briar_patches {
            if bp.burning_timer > 0.0 {
                continue;
            }
            let dx = bp.x - x;
            let dy = bp.y - y;
            let lim = bp.radius + r_check;
            if dx * dx + dy * dy <= lim * lim {
                bp.burning_timer = if bp.tier >= 4 { 3.5 } else { 2.8 };
                bp.blue_hellfire = bp.tier >= 4;
                if let Some(oid) = owner {
                    bp.owner = oid;
                }
                newly_lit.push((bp.x, bp.y, bp.blue_hellfire));
                ignited_any = true;
            }
        }
        // Chain spread to adjacent BriarPatches (single BFS pass, no unbounded recursion)
        let mut head = 0usize;
        while head < newly_lit.len() {
            let (lx, ly, _) = newly_lit[head];
            head += 1;
            for bp in &mut self.briar_patches {
                if bp.burning_timer > 0.0 {
                    continue;
                }
                let dx = bp.x - lx;
                let dy = bp.y - ly;
                if dx * dx + dy * dy <= 165.0 * 165.0 {
                    bp.burning_timer = if bp.tier >= 4 { 3.5 } else { 2.8 };
                    bp.blue_hellfire = bp.tier >= 4;
                    newly_lit.push((bp.x, bp.y, bp.blue_hellfire));
                }
            }
        }
        // Also ignite loose Material::Briar terrain cells even if patch expired
        let burned_cells = self.terrain.burn_briar_in_radius(x, y, radius.max(36.0));
        if burned_cells > 0 {
            ignited_any = true;
            let pkind = ParticleKind::Fire;
            let own_i8 = owner.map(|o| o as i8).unwrap_or(-1);
            for k in 0..burned_cells.min(12) {
                let ang = (k as f32) * 0.9;
                self.fields.spawn_particle(
                    x + ang.cos() * 14.0,
                    y + ang.sin() * 10.0,
                    ang.cos() * 65.0,
                    -95.0 - (k as f32) * 8.0,
                    0.85,
                    pkind,
                    own_i8,
                );
            }
        }
        if !newly_lit.is_empty() && self.record_visual_events {
            let (px, py, is_blue) = newly_lit[0];
            let col = if is_blue { [0.35, 0.78, 1.0] } else { [1.0, 0.54, 0.16] };
            let txt = if is_blue { "HELLFIRE BRIAR!" } else { "BRIAR IGNITED!" };
            self.push_popup(px, py - 34.0, txt, col, 1.26);
            self.push_event(txt.to_string(), col);
        }
        ignited_any
    }

    /// Spawns a `StormCloud` (`STORM CLOUD!`, 2.5s) if `Lightning` hits dense `Steam` (`>= 4` particles within 125 px).
    pub fn try_spawn_storm_cloud(&mut self, x: f32, y: f32, owner: usize) -> bool {
        let mut steam_cnt = 0usize;
        let r2 = 125.0 * 125.0;
        for i in 0..self.fields.px.len() {
            if self.fields.pkind[i] == ParticleKind::Steam {
                let dx = self.fields.px[i] - x;
                let dy = self.fields.py[i] - y;
                if dx * dx + dy * dy <= r2 {
                    steam_cnt += 1;
                    if steam_cnt >= 4 {
                        break;
                    }
                }
            }
        }
        if steam_cnt < 4 {
            return false;
        }
        // Refresh existing nearby StormCloud or spawn a new one (cap 4)
        for sc in &mut self.storm_clouds {
            let dx = sc.x - x;
            let dy = sc.y - y;
            if dx * dx + dy * dy <= 110.0 * 110.0 {
                sc.life = 2.5;
                sc.max_life = 2.5;
                sc.owner = owner;
                return true;
            }
        }
        if self.storm_clouds.len() >= 4 {
            self.storm_clouds.remove(0);
        }
        self.storm_clouds.push(StormCloud {
            x,
            y: (y - 18.0).clamp(60.0, WORLD_H - 120.0),
            radius: 95.0,
            life: 2.5,
            max_life: 2.5,
            zap_timer: 0.25,
            owner,
        });
        if self.record_visual_events {
            self.push_popup(x, y - 42.0, "STORM CLOUD!", [0.58, 0.88, 1.0], 1.32);
            self.push_event("STORM CLOUD FORMED!".to_string(), [0.58, 0.88, 1.0]);
        }
        true
    }

    /// Launches 4–6 sharp cryo-shrapnel `IceShard` particles along `(dx, dy)` when Ice/FrostSpike is shattered.
    pub fn spawn_cryo_shrapnel(&mut self, x: f32, y: f32, dx: f32, dy: f32, owner: usize, count: usize) {
        let base_ang = dy.atan2(dx);
        let n = count.clamp(4, 6);
        let own_i8 = owner as i8;
        for k in 0..n {
            let t = if n > 1 { (k as f32) / ((n - 1) as f32) - 0.5 } else { 0.0 };
            let ang = base_ang + t * 0.72;
            let spd = 520.0 + ((k % 3) as f32) * 55.0;
            self.fields.spawn_particle(
                x + ang.cos() * 10.0,
                y + ang.sin() * 10.0,
                ang.cos() * spd,
                ang.sin() * spd,
                0.75,
                ParticleKind::IceShard,
                own_i8,
            );
        }
        // Direct chip damage to enemies in the shrapnel cone
        let own_team = self.mages.get(owner).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let mut hits = Vec::new();
        for m in &self.mages {
            if !m.alive || m.id == owner {
                continue;
            }
            if is_team && Some(m.team) == own_team {
                continue;
            }
            let mx = m.x - x;
            let my = m.y - y;
            let dist = (mx * mx + my * my).sqrt();
            if dist > 1.0 && dist <= 155.0 {
                let dot = (mx / dist) * base_ang.cos() + (my / dist) * base_ang.sin();
                if dot >= 0.45 {
                    hits.push(m.id);
                }
            }
        }
        for tid in hits {
            self.apply_damage(tid, Some(owner), 14.0);
            if let Some(m) = self.mages.get_mut(tid) {
                if m.alive && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                    m.statuses.chilled = m.statuses.chilled.max(1.2);
                }
            }
        }
    }

    /// Executes `Rune::Briar` (`T1..=T4`): grows organic `Material::Briar` vines/bridge & applies `Root`.
    pub fn cast_briar(&mut self, owner: usize, x: f32, y: f32, dx: f32, dy: f32, tier: u8, power: f32) {
        let len = (dx * dx + dy * dy).sqrt().max(1e-4);
        let ux = dx / len;
        let uy = dy / len;
        let (rad, root_dur, life, span) = match tier {
            1 => (48.0_f32, 0.70_f32, 6.5_f32, 56.0_f32),
            2 => (62.0, 1.00, 7.5, 128.0),
            3 => (78.0, 1.25, 8.5, 148.0),
            _ => (96.0, 1.50, 9.5, 168.0),
        };
        // Carve/grow organic Material::Briar cells along aim/terrain (bridges gaps at T2+)
        let steps = ((span / CELL_SIZE) as i32).max(8);
        let half_thick = match tier {
            1 => 2i32,
            2 => 3,
            3 => 3,
            _ => 4,
        };
        let cx0 = (x - ux * span * 0.35).clamp(24.0, WORLD_W - 24.0);
        let cy0 = (y - uy * span * 0.25).clamp(24.0, WORLD_H - 48.0);
        // For T2+, grow a horizontal-biased vine bridge if aiming roughly sideways, else follow aim
        let (gx_dir, gy_dir) = if tier >= 2 && uy.abs() < 0.45 {
            (if ux >= 0.0 { 1.0 } else { -1.0 }, 0.0)
        } else {
            (ux, uy)
        };
        for s in 0..steps {
            let px = cx0 + gx_dir * (s as f32) * CELL_SIZE;
            let py = cy0 + gy_dir * (s as f32) * CELL_SIZE;
            let gx = (px / CELL_SIZE) as i32;
            let gy = (py / CELL_SIZE) as i32;
            for oy in -half_thick..=half_thick {
                for ox in -1..=1 {
                    let tx = gx + ox;
                    let ty = gy + oy;
                    if tx >= 4 && tx < (GRID_W as i32 - 4) && ty >= 4 && ty < (GRID_H as i32 - 4) {
                        let txu = tx as usize;
                        let tyu = ty as usize;
                        if self.terrain.get(txu, tyu) == Material::Empty {
                            // Never trap a mage inside solid terrain
                            let wx = (txu as f32 + 0.5) * CELL_SIZE;
                            let wy = (tyu as f32 + 0.5) * CELL_SIZE;
                            let overlaps_mage = self.mages.iter().any(|m| {
                                m.alive && (m.x - wx).powi(2) + (m.y - wy).powi(2) < (MAGE_RADIUS + 8.0).powi(2)
                            });
                            if !overlaps_mage {
                                self.terrain.set(txu, tyu, Material::Briar);
                            }
                        }
                    }
                }
            }
        }
        // T4 Ancient Bramble: adds twin arched thorn pillars for fortress cover
        if tier >= 4 {
            for &side in &[-44.0_f32, 44.0] {
                let bx = (x + side).clamp(32.0, WORLD_W - 32.0);
                for h in 0..14 {
                    let by = (y - (h as f32) * CELL_SIZE).clamp(32.0, WORLD_H - 48.0);
                    let gx = (bx / CELL_SIZE) as usize;
                    let gy = (by / CELL_SIZE) as usize;
                    if gx + 2 < GRID_W && gy < GRID_H {
                        for ox in 0..3 {
                            if self.terrain.get(gx + ox, gy) == Material::Empty {
                                let wx = ((gx + ox) as f32 + 0.5) * CELL_SIZE;
                                let overlaps = self.mages.iter().any(|m| {
                                    m.alive && (m.x - wx).powi(2) + (m.y - by).powi(2) < (MAGE_RADIUS + 8.0).powi(2)
                                });
                                if !overlaps {
                                    self.terrain.set(gx + ox, gy, Material::Briar);
                                }
                            }
                        }
                    }
                }
            }
        }

        if self.briar_patches.len() >= 8 {
            self.briar_patches.remove(0);
        }
        self.briar_patches.push(BriarPatch {
            x,
            y,
            radius: rad,
            life,
            max_life: life,
            owner,
            tier,
            burning_timer: 0.0,
            tick_timer: 0.25,
            blue_hellfire: false,
        });

        // Apply Root + immediate thorn hit to enemies inside radius
        let own_team = self.mages.get(owner).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let mut targets = Vec::new();
        for m in &self.mages {
            if !m.alive || m.id == owner {
                continue;
            }
            if is_team && Some(m.team) == own_team {
                continue;
            }
            let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
            if d2 <= (rad + MAGE_RADIUS).powi(2) {
                targets.push(m.id);
            }
        }
        let thorn_dmg = (10.0 + (tier as f32) * 3.5) * power.clamp(0.7, 2.2);
        for tid in targets {
            self.apply_damage(tid, Some(owner), thorn_dmg);
            if let Some(m) = self.mages.get_mut(tid) {
                if m.alive && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                    m.statuses.rooted = m.statuses.rooted.max(root_dur);
                    m.statuses.rooted_by = owner as i32;
                }
            }
        }
        if let Some(m) = self.mages.get_mut(owner) {
            m.statuses.briar_cd = m.statuses.briar_cd.max(2.5);
        }
        if self.record_visual_events {
            let lbl = if tier >= 4 { "ANCIENT BRAMBLE!" } else { "BRIAR!" };
            self.push_popup(x, y - 34.0, lbl, [0.28, 0.88, 0.36], 1.15);
        }
    }

    /// Executes `Rune::SoulLink` (`T1..=T4`): tethers 2–3 enemies (or caster <-> enemy in 1v1).
    pub fn cast_soul_link(&mut self, owner: usize, x: f32, y: f32, tier: u8) {
        let (share_frac, life, max_range, max_targets) = match tier {
            1 => (0.35_f32, 5.0_f32, 340.0_f32, 2usize),
            2 => (0.45, 5.5, 420.0, 2),
            3 => (0.55, 5.8, 460.0, 2),
            _ => (0.60, 6.5, 520.0, 3),
        };
        let own_team = self.mages.get(owner).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let mut enemies: Vec<(f32, usize)> = Vec::new();
        for m in &self.mages {
            if !m.alive || m.id == owner {
                continue;
            }
            if is_team && Some(m.team) == own_team {
                continue;
            }
            let d = ((m.x - x).powi(2) + (m.y - y).powi(2)).sqrt();
            if d <= max_range {
                enemies.push((d, m.id));
            }
        }
        enemies.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut targets = [0usize; 3];
        let mut target_count = 0u8;
        if enemies.len() >= 2 {
            // 2v2, FFA, 3v1: prioritize linking the closest enemies together!
            for &(_, eid) in enemies.iter().take(max_targets) {
                targets[target_count as usize] = eid;
                target_count += 1;
            }
        } else if enemies.len() == 1 {
            // 1v1 (or last enemy alive): karmic link between caster and enemy!
            targets[0] = owner;
            targets[1] = enemies[0].1;
            target_count = 2;
        } else {
            return;
        }

        // Replace existing SoulLink by this owner
        self.soul_links.retain(|sl| sl.owner != owner);
        self.soul_links.push(SoulLinkEntity {
            owner,
            targets,
            target_count,
            share_frac,
            life,
            max_life: life,
            max_range: max_range * 1.35,
            tier,
            mirror_debuffs: tier >= 3,
        });
        if let Some(m) = self.mages.get_mut(owner) {
            m.statuses.soul_link_cd = m.statuses.soul_link_cd.max(5.0);
        }
        if self.record_visual_events {
            let lbl = if tier >= 4 { "KARMIC CHAIN!" } else { "SOUL LINK!" };
            self.push_popup(x, y - 38.0, lbl, [0.95, 0.28, 0.62], 1.22);
        }
    }

    /// Executes `Rune::NullField` (`T1..=T4`): raises anti-magic dome with 5.5s anti-turtle CD.
    pub fn cast_null_field(&mut self, owner: usize, x: f32, y: f32, tier: u8) {
        let (radius, life) = match tier {
            1 => (110.0_f32, 3.5_f32),
            2 => (132.0, 4.2),
            3 => (152.0, 4.8),
            _ => (175.0, 5.5),
        };
        // Max 1 active NullField per mage
        self.null_fields.retain(|nf| nf.owner != owner);
        self.null_fields.push(NullFieldEntity {
            x,
            y,
            radius,
            life,
            max_life: life,
            owner,
            tier,
        });
        if let Some(m) = self.mages.get_mut(owner) {
            m.statuses.null_field_cd = m.statuses.null_field_cd.max(5.5);
        }
        if self.record_visual_events {
            let lbl = if tier >= 4 { "ABSOLUTE NULL!" } else { "NULL FIELD!" };
            self.push_popup(x, y - 40.0, lbl, [0.78, 0.64, 1.0], 1.24);
        }
    }

    /// Executes `Rune::Catalyst` (`T1..=T4`): minimal base damage (6–8 HP) on clean target,
    /// instantly detonating Wet/Water, Burn/Fire/Oil, Acid, Slow/Ice, and Root/Briar!
    pub fn cast_catalyst(
        &mut self,
        owner: usize,
        x: f32,
        y: f32,
        tier: u8,
        power: f32,
        is_echo_wave: bool,
    ) {
        let rad = match tier {
            1 => 80.0_f32,
            2 => 110.0,
            3 => 140.0,
            _ => 170.0,
        };
        let react_mult = match tier {
            1 => 1.00_f32,
            2 => 1.35,
            3 => 1.45,
            _ => 1.60,
        } * power.clamp(0.7, 2.0);
        let own_team = self.mages.get(owner).map(|m| m.team);
        let is_team = self.mode.is_team_mode();
        let max_reactions = if tier >= 2 { 5usize } else { 1usize };

        // Check environmental fluids & briar/ice around impact
        let mut env_water = false;
        let mut env_fire_oil = false;
        let mut env_acid = false;
        let mut env_briar = false;
        let mut env_ice = false;
        let r2 = rad * rad;
        for i in 0..self.fields.px.len() {
            let dx = self.fields.px[i] - x;
            let dy = self.fields.py[i] - y;
            if dx * dx + dy * dy <= r2 {
                match self.fields.pkind[i] {
                    ParticleKind::Water => env_water = true,
                    ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::Oil => env_fire_oil = true,
                    ParticleKind::Acid => env_acid = true,
                    ParticleKind::IceShard => env_ice = true,
                    _ => {}
                }
            }
        }
        if self.briar_patches.iter().any(|bp| {
            let d2 = (bp.x - x).powi(2) + (bp.y - y).powi(2);
            d2 <= (bp.radius + rad).powi(2)
        }) || self.terrain.material_at_world(x, y) == Material::Briar
        {
            env_briar = true;
        }
        if self.terrain.material_at_world(x, y) == Material::Ice {
            env_ice = true;
        }

        let mut victims: Vec<usize> = Vec::new();
        for m in &self.mages {
            if !m.alive || m.id == owner {
                continue;
            }
            if is_team && Some(m.team) == own_team {
                continue;
            }
            let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
            if d2 <= (rad + MAGE_RADIUS).powi(2) {
                victims.push(m.id);
            }
        }

        let mut triggered_any = false;
        let mut spread_elem: Option<u8> = None; // 0=Wet, 1=Burn, 2=Acid, 3=Slow, 4=Root

        for &tid in &victims {
            let (has_wet, has_burn, has_acid, has_slow, has_root, mx, my) = {
                let m = &self.mages[tid];
                (
                    m.statuses.wet > 0.0 || env_water,
                    m.statuses.burning > 0.0 || m.statuses.oiled > 0.0 || env_fire_oil,
                    m.statuses.corroded > 0.0 || env_acid,
                    m.statuses.chilled > 0.0 || m.statuses.frozen > 0.0 || env_ice,
                    m.statuses.rooted > 0.0 || env_briar,
                    m.x,
                    m.y,
                )
            };

            let mut reactions = 0usize;
            let mut total_det_dmg = 0.0_f32;
            let mut kb_scale = 0.0_f32;

            // 1. Burn / Fire / Oil -> Thermobaric Blast
            if has_burn && reactions < max_reactions {
                reactions += 1;
                total_det_dmg += 28.0 * react_mult;
                kb_scale += 340.0;
                self.terrain.fill_circle(mx, my, 24.0 + (tier as f32) * 5.0, Material::Empty);
                self.credit_bridge_destruction(mx, my, 32.0, owner);
                if let Some(m) = self.mages.get_mut(tid) {
                    m.statuses.burning = 0.0;
                    m.statuses.oiled = 0.0;
                }
                spread_elem = spread_elem.or(Some(1));
                triggered_any = true;
            }
            // 2. Wet / Water -> Hydro-Blast
            if has_wet && reactions < max_reactions {
                reactions += 1;
                total_det_dmg += 22.0 * react_mult;
                kb_scale += 420.0;
                if let Some(m) = self.mages.get_mut(tid) {
                    m.statuses.wet = 0.0;
                }
                spread_elem = spread_elem.or(Some(0));
                triggered_any = true;
            }
            // 3. Acid -> Corrosive Decay (shield shred + acid splash)
            if has_acid && reactions < max_reactions {
                reactions += 1;
                total_det_dmg += 24.0 * react_mult;
                if let Some(m) = self.mages.get_mut(tid) {
                    if m.statuses.shield_hp > 0.0 {
                        let shred = (45.0 * react_mult).min(m.statuses.shield_hp);
                        m.statuses.shield_hp -= shred;
                    }
                    m.statuses.corroded = 0.0;
                }
                // Shred enemy BarrierDomes inside radius
                for z in &mut self.zones {
                    if z.is_barrier && z.owner != owner {
                        let d2 = (z.x - x).powi(2) + (z.y - y).powi(2);
                        if d2 <= (z.radius + rad).powi(2) {
                            z.barrier_hp = (z.barrier_hp - 55.0 * react_mult).max(0.0);
                        }
                    }
                }
                for k in 0..6 {
                    let ang = (k as f32) * std::f32::consts::TAU / 6.0;
                    self.fields.spawn_particle(
                        mx, my, ang.cos() * 220.0, ang.sin() * 220.0 - 60.0, 1.4, ParticleKind::Acid, owner as i8,
                    );
                }
                spread_elem = spread_elem.or(Some(2));
                triggered_any = true;
            }
            // 4. Slow / Frozen / Ice -> Cryo-Shrapnel
            if has_slow && reactions < max_reactions {
                reactions += 1;
                total_det_dmg += 24.0 * react_mult;
                if let Some(m) = self.mages.get_mut(tid) {
                    m.statuses.chilled = 0.0;
                    m.statuses.frozen = 0.0;
                }
                let vx = mx - x;
                let vy = my - y;
                self.spawn_cryo_shrapnel(mx, my, if vx.abs() + vy.abs() > 1.0 { vx } else { 1.0 }, vy, owner, 5);
                spread_elem = spread_elem.or(Some(3));
                triggered_any = true;
            }
            // 5. Root / Briar -> Thorn Burst
            if has_root && reactions < max_reactions {
                reactions += 1;
                total_det_dmg += 25.0 * react_mult;
                if let Some(m) = self.mages.get_mut(tid) {
                    m.statuses.rooted = 0.0;
                    m.statuses.rooted_by = -1;
                }
                self.terrain.burn_briar_in_radius(mx, my, 48.0);
                for k in 0..8 {
                    let ang = (k as f32) * std::f32::consts::TAU / 8.0;
                    self.fields.spawn_particle(
                        mx, my, ang.cos() * 340.0, ang.sin() * 340.0, 0.45, ParticleKind::Debris, owner as i8,
                    );
                }
                spread_elem = spread_elem.or(Some(4));
                triggered_any = true;
            }

            if reactions == 0 {
                // Clean target: minimal base damage (6..8 HP)
                let base_clean = 6.0 + (tier.min(3) as f32) * 0.65;
                self.apply_damage(tid, Some(owner), base_clean);
            } else {
                // T4 shield shred bonus
                if tier >= 4 {
                    if let Some(m) = self.mages.get_mut(tid) {
                        if m.statuses.shield_hp > 0.0 {
                            m.statuses.shield_hp = (m.statuses.shield_hp - 32.0).max(0.0);
                        }
                    }
                }
                let det_d = self.apply_damage(tid, Some(owner), total_det_dmg);
                if det_d > 0.0 && tid != owner {
                    self.record_arch_event(owner, 0, 1);
                }
                if kb_scale > 0.0 {
                    let dx = mx - x;
                    let dy = my - y;
                    let d = (dx * dx + dy * dy).sqrt().max(1.0);
                    let kb_m = self.mages[tid].shield_fluid_kb_mult();
                    self.mages[tid].vx += (dx / d) * kb_scale * kb_m;
                    self.mages[tid].vy += ((dy / d) * kb_scale - 140.0) * kb_m;
                    self.mages[tid].last_knockback_time = self.time;
                    self.mark_enemy_hit(tid, owner);
                }
            }
        }

        // T3+ Chain Detonation: spread detonated element to neighboring enemies (non-recursive!)
        if !is_echo_wave && tier >= 3 {
            if let Some(se) = spread_elem {
                let spread_r2 = (rad + 110.0) * (rad + 110.0);
                for m in &mut self.mages {
                    if !m.alive || m.id == owner || victims.contains(&m.id) {
                        continue;
                    }
                    if is_team && Some(m.team) == own_team {
                        continue;
                    }
                    let d2 = (m.x - x).powi(2) + (m.y - y).powi(2);
                    if d2 <= spread_r2 && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                        match se {
                            0 => m.statuses.wet = m.statuses.wet.max(2.5),
                            1 => m.statuses.burning = m.statuses.burning.max(2.5),
                            2 => m.statuses.corroded = m.statuses.corroded.max(2.5),
                            3 => m.statuses.chilled = m.statuses.chilled.max(2.0),
                            _ => {
                                m.statuses.rooted = m.statuses.rooted.max(0.9);
                                m.statuses.rooted_by = owner as i32;
                            }
                        }
                    }
                }
            }
        }

        // T4 Resonant Cataclysm: schedule single delayed second wave (+0.18s, is_echo_wave=true -> zero recursion!)
        if !is_echo_wave && tier >= 4 && self.catalyst_waves.len() < 8 {
            self.catalyst_waves.push(CatalystWave {
                x,
                y,
                radius: rad,
                owner,
                power: power * 0.72,
                delay: 0.18,
            });
        }

        if triggered_any && self.record_visual_events {
            self.clash_flashes.push(ClashFlash {
                x,
                y,
                radius: rad * 0.85,
                color: [1.0, 0.68, 0.24],
                life: 0.34,
            });
            self.push_popup(x, y - 40.0, "CATALYST BLAST!", [1.0, 0.74, 0.24], 1.32);
            self.push_event("CATALYST BLAST!".to_string(), [1.0, 0.74, 0.24]);
            self.add_shake(6.0);
        }
    }

    /// Steps all v4.0.0 world interactives, deep reactions, and new rune entities each fixed tick.
    pub fn step_v4_world_and_runes(&mut self, dt: f32) {
        // 1. Drain Acid + Metal toxic corrosion fumes
        if !self.fields.acid_metal_fumes.is_empty() {
            let n_fumes = self.fields.acid_metal_fumes.len();
            for idx in 0..n_fumes {
                let (fx, fy, owner) = self.fields.acid_metal_fumes[idx];
                let att = if owner >= 0 { Some(owner as usize) } else { None };
                let mut hits = Vec::new();
                for m in &self.mages {
                    if !m.alive {
                        continue;
                    }
                    if (m.x - fx).powi(2) + (m.y - fy).powi(2) <= 58.0 * 58.0 {
                        hits.push(m.id);
                    }
                }
                for tid in hits {
                    self.apply_damage(tid, att, 3.2);
                    if let Some(m) = self.mages.get_mut(tid) {
                        if m.alive && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                            m.statuses.corroded = m.statuses.corroded.max(1.5);
                        }
                    }
                }
            }
            self.fields.acid_metal_fumes.clear();
        }

        // 2. Drain Briar ignitions from Fire/Lava particles
        if !self.fields.briar_ignitions.is_empty() {
            let n_ig = self.fields.briar_ignitions.len();
            let mut pts = [(0.0_f32, 0.0_f32, -1i8); 12];
            let cnt = n_ig.min(12);
            for i in 0..cnt {
                pts[i] = self.fields.briar_ignitions[i];
            }
            self.fields.briar_ignitions.clear();
            for i in 0..cnt {
                let (bx, by, own) = pts[i];
                let att = if own >= 0 { Some(own as usize) } else { None };
                self.ignite_briar_near(bx, by, 42.0, att);
            }
        }

        // 3. Step BriarPatches (thorn ticks, burning wildfire, expiration)
        let mut bi = 0;
        while bi < self.briar_patches.len() {
            self.briar_patches[bi].life -= dt;
            self.briar_patches[bi].tick_timer -= dt;
            let burning = self.briar_patches[bi].burning_timer > 0.0;
            if burning {
                self.briar_patches[bi].burning_timer -= dt;
                if self.briar_patches[bi].burning_timer <= 0.0 {
                    let (bx, by, br) = (
                        self.briar_patches[bi].x,
                        self.briar_patches[bi].y,
                        self.briar_patches[bi].radius,
                    );
                    self.terrain.burn_briar_in_radius(bx, by, br + 24.0);
                    self.briar_patches.swap_remove(bi);
                    continue;
                }
            } else {
                // Check ambient heat at briar center
                let (fx, fy) = crate::sim::fields::ElementalFields::field_coords(
                    self.briar_patches[bi].x,
                    self.briar_patches[bi].y,
                );
                if self.fields.temp[fy * crate::sim::fields::FIELD_W + fx] > 320.0 {
                    let (bx, by) = (self.briar_patches[bi].x, self.briar_patches[bi].y);
                    self.ignite_briar_near(bx, by, 24.0, None);
                }
            }
            if self.briar_patches[bi].life <= 0.0 {
                self.briar_patches.swap_remove(bi);
                continue;
            }
            if self.briar_patches[bi].tick_timer <= 0.0 {
                self.briar_patches[bi].tick_timer = if burning { 0.25 } else { 0.45 };
                let bp = self.briar_patches[bi].clone();
                if burning {
                    let pkind = if bp.blue_hellfire { ParticleKind::BlueFire } else { ParticleKind::Fire };
                    for k in 0..3 {
                        let ox = ((k as f32) - 1.0) * bp.radius * 0.45;
                        self.fields.spawn_particle(
                            bp.x + ox,
                            bp.y - 6.0,
                            ox * 0.5,
                            -120.0 - (k as f32) * 18.0,
                            0.75,
                            pkind,
                            bp.owner as i8,
                        );
                    }
                }
                let own_team = self.mages.get(bp.owner).map(|m| m.team);
                let is_team = self.mode.is_team_mode();
                let mut hits = Vec::new();
                for m in &self.mages {
                    if !m.alive || m.id == bp.owner {
                        continue;
                    }
                    if is_team && Some(m.team) == own_team {
                        continue;
                    }
                    let d2 = (m.x - bp.x).powi(2) + (m.y - bp.y).powi(2);
                    if d2 <= (bp.radius + MAGE_RADIUS).powi(2) {
                        hits.push(m.id);
                    }
                }
                for tid in hits {
                    let tick_dmg = if burning {
                        if bp.blue_hellfire { 11.0 } else { 7.5 }
                    } else if bp.tier >= 3 {
                        4.8
                    } else {
                        2.5
                    };
                    let bd = self.apply_damage(tid, Some(bp.owner), tick_dmg);
                    if bd > 0.0 && tid != bp.owner {
                        self.record_arch_event(bp.owner, 0, 1);
                    }
                    if let Some(m) = self.mages.get_mut(tid) {
                        if m.alive && m.statuses.cleanse_immunity <= 0.0 && m.statuses.shield_hp <= 0.0 {
                            if burning {
                                m.statuses.burning = m.statuses.burning.max(2.2);
                            } else {
                                m.statuses.rooted = m.statuses.rooted.max(0.45);
                                m.statuses.rooted_by = bp.owner as i32;
                            }
                        }
                    }
                }
            }
            bi += 1;
        }

        // 4. Step SoulLinks (expire or break if out of range / dead)
        self.soul_links.retain_mut(|sl| {
            sl.life -= dt;
            if sl.life <= 0.0 {
                return false;
            }
            let n = (sl.target_count as usize).min(3);
            let mut alive_cnt = 0usize;
            for i in 0..n {
                if self.mages.get(sl.targets[i]).map(|m| m.alive).unwrap_or(false) {
                    alive_cnt += 1;
                }
            }
            if alive_cnt < 2 {
                return false;
            }
            // Check pairwise distance for 2-target link
            if n == 2 {
                let a = &self.mages[sl.targets[0]];
                let b = &self.mages[sl.targets[1]];
                let d2 = (a.x - b.x).powi(2) + (a.y - b.y).powi(2);
                if d2 > (sl.max_range * 1.45).powi(2) {
                    return false;
                }
            }
            true
        });

        // 5. Step NullFields (expire + T4 disable enemy Obelisks inside)
        self.null_fields.retain_mut(|nf| {
            nf.life -= dt;
            nf.life > 0.0
        });
        if !self.null_fields.is_empty() && !self.obelisks.is_empty() {
            for ob in &mut self.obelisks {
                let ob_owner = ob.owner;
                let ob_x = ob.x;
                let ob_y = ob.y;
                let ob_team = self.mages.get(ob_owner).map(|m| m.team);
                let is_team = self.mode.is_team_mode();
                let silenced_by_t4 = self.null_fields.iter().any(|nf| {
                    nf.tier >= 4
                        && nf.owner != ob_owner
                        && !(is_team && self.mages.get(nf.owner).map(|m| m.team) == ob_team)
                        && (ob_x - nf.x).powi(2) + (ob_y - nf.y).powi(2) <= nf.radius * nf.radius
                });
                if silenced_by_t4 {
                    ob.fire_timer = ob.fire_timer.max(0.25);
                }
            }
        }

        // 6. Step Catalyst delayed T4 echo waves
        let mut ready_waves = Vec::new();
        self.catalyst_waves.retain_mut(|cw| {
            cw.delay -= dt;
            if cw.delay <= 0.0 {
                ready_waves.push(cw.clone());
                false
            } else {
                true
            }
        });
        for cw in ready_waves {
            self.cast_catalyst(cw.owner, cw.x, cw.y, 4, cw.power, true);
        }

        // 7. Step Biome Interactives:
        // 7a. Tesla Coils (Obsidian Prism Sanctum)
        if !self.tesla_coils.is_empty() {
            let mut arcs_to_fire: Vec<(f32, f32, f32, f32, Option<usize>)> = Vec::new();
            for i in 0..self.tesla_coils.len() {
                if self.tesla_coils[i].charge_timer > 0.0 {
                    self.tesla_coils[i].charge_timer = (self.tesla_coils[i].charge_timer - dt).max(0.0);
                    self.tesla_coils[i].arc_cd -= dt;
                    let p = self.tesla_coils[i].pair_idx;
                    if i < p && p < self.tesla_coils.len() && self.tesla_coils[i].arc_cd <= 0.0 {
                        self.tesla_coils[i].arc_cd = 0.45;
                        let att = if self.tesla_coils[i].owner >= 0 {
                            Some(self.tesla_coils[i].owner as usize)
                        } else {
                            None
                        };
                        arcs_to_fire.push((
                            self.tesla_coils[i].x,
                            self.tesla_coils[i].y,
                            self.tesla_coils[p].x,
                            self.tesla_coils[p].y,
                            att,
                        ));
                    }
                }
            }
            for (x0, y0, x1, y1, att) in arcs_to_fire {
                self.fields.lightning_arcs.push(LightningArc {
                    x0,
                    y0,
                    x1,
                    y1,
                    life: 0.24,
                    intensity: 1.35,
                });
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len2 = (dx * dx + dy * dy).max(1.0);
                let mut hits = Vec::new();
                for m in &self.mages {
                    if !m.alive {
                        continue;
                    }
                    let t = (((m.x - x0) * dx + (m.y - y0) * dy) / len2).clamp(0.0, 1.0);
                    let px = x0 + dx * t;
                    let py = y0 + dy * t;
                    if (m.x - px).powi(2) + (m.y - py).powi(2) <= (MAGE_RADIUS + 26.0).powi(2) {
                        hits.push(m.id);
                    }
                }
                for tid in hits {
                    let mult = if self.mages[tid].statuses.wet > 0.0 { 1.45 } else { 1.0 };
                    let td = self.apply_damage(tid, att, 14.0 * mult);
                    if td > 0.0 {
                        if let Some(a_id) = att {
                            if a_id != tid {
                                self.record_arch_event(a_id, 2, 1);
                            }
                        }
                    }
                }
            }
        }

        // 7b. Biome Vents (Magma Geysers on ObsidianMagmaRift & Tidal Jets on SunkenFloodedTemple)
        if !self.biome_vents.is_empty() {
            for vi in 0..self.biome_vents.len() {
                self.biome_vents[vi].phase += dt;
                let erupting = self.biome_vents[vi].is_erupting();
                let telegraphing = self.biome_vents[vi].is_telegraphing();
                let (vx, vy, kind) = (
                    self.biome_vents[vi].x,
                    self.biome_vents[vi].y,
                    self.biome_vents[vi].kind,
                );
                if telegraphing && self.tick % 6 == 0 && self.fields.particle_count() + 4 < MAX_PARTICLES {
                    let pk = if kind == 0 { ParticleKind::Ember } else { ParticleKind::Water };
                    self.fields.spawn_particle(vx, vy - 10.0, 0.0, -140.0, 0.45, pk, -1);
                } else if erupting {
                    // Upward hot air or water column
                    self.fields.add_wind_impulse(vx, vy - 120.0, 85.0, 0.0, if kind == 0 { -460.0 } else { -360.0 }, 1.2);
                    if kind == 0 {
                        self.fields.add_heat(vx, vy - 90.0, 80.0, 260.0);
                    }
                    if self.tick % 2 == 0 && self.fields.particle_count() + 6 < MAX_PARTICLES {
                        let pk = if kind == 0 { ParticleKind::Lava } else { ParticleKind::Water };
                        for k in -1..=1 {
                            self.fields.spawn_particle(
                                vx + (k as f32) * 14.0,
                                vy - 12.0,
                                (k as f32) * 32.0,
                                -480.0 - ((self.tick % 5) as f32) * 25.0,
                                1.65,
                                pk,
                                -1,
                            );
                        }
                    }
                }
            }
        }

        // 7c. Support Beams on Grand Mage Spire (check if struts were severed -> trigger bridge collapse!)
        if !self.support_beams.is_empty() && self.tick % 4 == 0 {
            let mut collapsed_any = false;
            for sb in &mut self.support_beams {
                if !sb.intact {
                    continue;
                }
                let gx = (sb.x / CELL_SIZE) as usize;
                let gy = (sb.y / CELL_SIZE) as usize;
                let mut solid_cnt = 0usize;
                for dy in 0..8 {
                    for dx in 0..4 {
                        if self.terrain.get(gx.saturating_sub(2) + dx, gy.saturating_sub(4) + dy) != Material::Empty {
                            solid_cnt += 1;
                        }
                    }
                }
                if solid_cnt <= 6 {
                    sb.intact = false;
                    // Sever bridge deck ends so BFS structural collapse drops the whole bridge span!
                    let mut carved_any = false;
                    for gy_b in sb.bridge_gy0..sb.bridge_gy1 {
                        for dx in 0..4 {
                            let lx = sb.bridge_gx0 + dx;
                            if self.terrain.get(lx, gy_b) != Material::Empty {
                                self.terrain.set(lx, gy_b, Material::Empty);
                                carved_any = true;
                            }
                            let rx = sb.bridge_gx1.saturating_sub(dx + 1);
                            if self.terrain.get(rx, gy_b) != Material::Empty {
                                self.terrain.set(rx, gy_b, Material::Empty);
                                carved_any = true;
                            }
                        }
                    }
                    if carved_any {
                        self.terrain.structure_dirty = true;
                        collapsed_any = true;
                    }
                }
            }
            if collapsed_any && self.record_visual_events {
                self.push_event("BRIDGE SUPPORT COLLAPSED!".to_string(), [0.92, 0.72, 0.42]);
                self.add_shake(5.5);
            }
        }

        // 7d. Air Updrafts on Shattered Sky Islands (write to ElementalFields Wind + lift mages & curve projectiles)
        if !self.updrafts.is_empty() {
            for ud in &self.updrafts {
                // Stamp upward wind into ElementalFields so LocalGrid Ch6 Wind sees it automatically
                if self.tick % 2 == 0 {
                    let mut wy = ud.y_top + 60.0;
                    while wy < ud.y_bot {
                        self.fields.add_wind_impulse(ud.x, wy, ud.half_w, 0.0, -ud.strength, 0.4);
                        wy += 140.0;
                    }
                }
                for m in &mut self.mages {
                    if !m.alive {
                        continue;
                    }
                    if (m.x - ud.x).abs() <= ud.half_w && m.y >= ud.y_top && m.y <= ud.y_bot {
                        m.vy -= ud.strength * 1.45 * dt;
                        m.vy = m.vy.max(-440.0);
                    }
                }
                for p in &mut self.projectiles {
                    if (p.x - ud.x).abs() <= ud.half_w && p.y >= ud.y_top && p.y <= ud.y_bot {
                        p.vy -= ud.strength * 0.95 * dt;
                    }
                }
            }
        }

        // 8. Step StormClouds (Steam + Lightning reaction: zaps downward every 0.55s!)
        let mut sc_i = 0;
        while sc_i < self.storm_clouds.len() {
            self.storm_clouds[sc_i].life -= dt;
            self.storm_clouds[sc_i].zap_timer -= dt;
            if self.storm_clouds[sc_i].life <= 0.0 {
                self.storm_clouds.swap_remove(sc_i);
                continue;
            }
            if self.storm_clouds[sc_i].zap_timer <= 0.0 {
                self.storm_clouds[sc_i].zap_timer = 0.55;
                let sc = self.storm_clouds[sc_i].clone();
                let own_team = self.mages.get(sc.owner).map(|m| m.team);
                let is_team = self.mode.is_team_mode();
                // Find target mage below cloud
                let mut best_target: Option<(usize, f32, f32)> = None;
                let mut best_d2 = (sc.radius + 90.0).powi(2);
                for m in &self.mages {
                    if !m.alive || m.id == sc.owner {
                        continue;
                    }
                    if is_team && Some(m.team) == own_team {
                        continue;
                    }
                    if m.y >= sc.y - 20.0 && m.y <= sc.y + 320.0 && (m.x - sc.x).abs() <= sc.radius + 55.0 {
                        let d2 = (m.x - sc.x).powi(2) + (m.y - sc.y).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_target = Some((m.id, m.x, m.y));
                        }
                    }
                }
                if let Some((tid, tx, ty)) = best_target {
                    let mult = if self.mages[tid].statuses.wet > 0.0 { 1.4 } else { 1.0 };
                    let sd = self.apply_damage(tid, Some(sc.owner), 13.0 * mult);
                    if sd > 0.0 && tid != sc.owner {
                        self.record_arch_event(sc.owner, 0, 1);
                    }
                    self.fields.lightning_arcs.push(LightningArc {
                        x0: sc.x,
                        y0: sc.y,
                        x1: tx,
                        y1: ty,
                        life: 0.20,
                        intensity: 1.25,
                    });
                } else {
                    // Strike downward into terrain/metal
                    let hit_y = (sc.y + 180.0).min(WORLD_H - 40.0);
                    self.fields.lightning_arcs.push(LightningArc {
                        x0: sc.x,
                        y0: sc.y,
                        x1: sc.x,
                        y1: hit_y,
                        life: 0.18,
                        intensity: 0.95,
                    });
                    self.charge_tesla_coil_near(sc.x, hit_y, 75.0, sc.owner);
                }
            }
            sc_i += 1;
        }
    }
}
