use serde::{Deserialize, Serialize};

pub const WORLD_W: f32 = 3200.0;
pub const WORLD_H: f32 = 1600.0;
pub const GRID_W: usize = 800;
pub const GRID_H: usize = 400;
pub const CELL_SIZE: f32 = 4.0;

pub const CHUNK_SIZE: usize = 16;
pub const CHUNKS_X: usize = GRID_W / CHUNK_SIZE; // 50
pub const CHUNKS_Y: usize = GRID_H / CHUNK_SIZE; // 25
pub const DIRTY_WORDS: usize = (CHUNKS_X * CHUNKS_Y + 63) / 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Material {
    Empty = 0,
    Soil = 1,
    Stone = 2,
    Bedrock = 3,
    Ice = 4,
    Metal = 5,
    Wood = 6,
    CorrodedStone = 7,
    Briar = 8,
}

impl Material {
    #[inline]
    pub const fn is_solid(self) -> bool {
        !matches!(self, Material::Empty)
    }

    #[inline]
    pub const fn is_conductive(self) -> bool {
        matches!(self, Material::Metal)
    }

    #[inline]
    pub const fn base_hp(self) -> u8 {
        match self {
            Material::Empty => 0,
            Material::Soil => 25,
            Material::Stone => 65,
            Material::Bedrock => 255,
            Material::Ice => 30,
            Material::Metal => 95,
            Material::Wood => 28,
            Material::CorrodedStone => 18,
            Material::Briar => 24,
        }
    }

    #[inline]
    pub const fn friction(self) -> f32 {
        match self {
            Material::Ice => 0.14,
            Material::Metal => 0.72,
            Material::Briar => 0.92,
            _ => 0.88,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Biome {
    GrandMageSpire,
    ObsidianMagmaRift,
    SunkenFloodedTemple,
    ShatteredSkyIslands,
    AlchemicalVault,
    FrozenGlacierCitadel,
    ObsidianPrismSanctum,
}

impl Biome {
    pub const ALL: [Biome; 7] = [
        Biome::GrandMageSpire,
        Biome::ObsidianMagmaRift,
        Biome::SunkenFloodedTemple,
        Biome::ShatteredSkyIslands,
        Biome::AlchemicalVault,
        Biome::FrozenGlacierCitadel,
        Biome::ObsidianPrismSanctum,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Biome::GrandMageSpire => "Grand Mage Spire",
            Biome::ObsidianMagmaRift => "Obsidian Magma Rift",
            Biome::SunkenFloodedTemple => "Sunken Flooded Temple",
            Biome::ShatteredSkyIslands => "Shattered Sky Islands",
            Biome::AlchemicalVault => "Alchemical Vault",
            Biome::FrozenGlacierCitadel => "Frozen Glacier Citadel",
            Biome::ObsidianPrismSanctum => "Obsidian Prism Sanctum",
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Biome::GrandMageSpire => 0,
            Biome::ObsidianMagmaRift => 1,
            Biome::SunkenFloodedTemple => 2,
            Biome::ShatteredSkyIslands => 3,
            Biome::AlchemicalVault => 4,
            Biome::FrozenGlacierCitadel => 5,
            Biome::ObsidianPrismSanctum => 6,
        }
    }
}

pub const MACRO_W: usize = GRID_W / 4; // 200
pub const MACRO_H: usize = GRID_H / 4; // 100

#[derive(Debug, Clone)]
pub struct DebrisSpawn {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub mat: Material,
}

#[derive(Debug, Clone)]
pub struct CollapsedChunk {
    pub x: f32,
    pub y: f32,
    pub half_w: f32,
    pub half_h: f32,
    pub radius: f32,
    pub mass: f32,
    pub material: Material,
    pub is_ice: bool,
    pub macro_cells: usize,
}

#[derive(Debug, Clone)]
pub struct TerrainGrid {
    pub cells: Vec<Material>,
    pub hp: Vec<u8>,
    pub dirty_mask: [u64; DIRTY_WORDS],
    pub visual_dirty: bool,
    pub structure_dirty: bool,
    pub global_solid: [f32; 128],
    pub global_metal: [f32; 128],
    pub global_metal_briar: [f32; 128],
    pub global_cache_dirty: bool,
    pub playable_max_y: f32,
    pub col_max_solid_gy: [i16; GRID_W],
    collapse_solid: Vec<u8>,
    collapse_stamp: Vec<u32>,
    collapse_cur_stamp: u32,
    collapse_queue: Vec<u32>,
}

impl TerrainGrid {
    pub fn new() -> Self {
        let mn = MACRO_W * MACRO_H;
        Self {
            cells: vec![Material::Empty; GRID_W * GRID_H],
            hp: vec![0; GRID_W * GRID_H],
            dirty_mask: [u64::MAX; DIRTY_WORDS],
            visual_dirty: true,
            structure_dirty: false,
            global_solid: [0.0; 128],
            global_metal: [0.0; 128],
            global_metal_briar: [0.0; 128],
            global_cache_dirty: true,
            playable_max_y: WORLD_H - 96.0,
            col_max_solid_gy: [-1; GRID_W],
            collapse_solid: vec![0; mn],
            collapse_stamp: vec![0; mn],
            collapse_cur_stamp: 1,
            collapse_queue: Vec::with_capacity(4096),
        }
    }

    /// Recomputes the 16x8 coarse GlobalGrid terrain/metal cache only when terrain was modified.
    pub fn refresh_global_cache(&mut self) {
        if !self.global_cache_dirty {
            return;
        }
        const GW: usize = 16;
        const GH: usize = 8;
        const CELL_STEP_X: usize = GRID_W / GW; // 50
        const CELL_STEP_Y: usize = GRID_H / GH; // 50
        for gy in 0..GH {
            let ty0 = gy * CELL_STEP_Y;
            for gx in 0..GW {
                let tx0 = gx * CELL_STEP_X;
                let mut solid = 0.0_f32;
                let mut metal = 0.0_f32;
                let mut metal_briar = 0.0_f32;
                for sy in [12usize, 37] {
                    let row = (ty0 + sy).min(GRID_H - 1) * GRID_W;
                    for sx in [12usize, 37] {
                        let mat = self.cells[row + (tx0 + sx).min(GRID_W - 1)];
                        if mat != Material::Empty {
                            solid += 0.25;
                            if mat == Material::Metal {
                                metal += 0.25;
                                metal_briar += 0.25;
                            } else if mat == Material::Briar {
                                metal_briar += 0.25;
                            }
                        }
                    }
                }
                let idx = gy * GW + gx;
                self.global_solid[idx] = solid;
                self.global_metal[idx] = metal;
                self.global_metal_briar[idx] = metal_briar;
            }
        }
        self.global_cache_dirty = false;
    }

    /// Exact maximum playable cursor Y (16 px above the continuous solid Bedrock floor, or WORLD_H - 120 on Shattered Sky Islands).
    #[inline]
    pub fn playable_max_y(&self) -> f32 {
        self.playable_max_y
    }

    #[inline]
    fn recompute_col_max_solid_gy(&mut self, gx: usize) {
        let mut found = -1_i16;
        for gy in (0..GRID_H).rev() {
            if self.cells[gy * GRID_W + gx] != Material::Empty {
                found = gy as i16;
                break;
            }
        }
        self.col_max_solid_gy[gx] = found;
    }

    #[inline]
    fn resync_cols_if_cleared(&mut self, gx0: usize, gx1: usize) {
        for gx in gx0..=gx1.min(GRID_W - 1) {
            let mx = self.col_max_solid_gy[gx];
            if mx >= 0 && self.cells[mx as usize * GRID_W + gx] == Material::Empty {
                self.recompute_col_max_solid_gy(gx);
            }
        }
    }

    pub fn recompute_all_col_max_solid_gy(&mut self) {
        self.col_max_solid_gy.fill(-1);
        for gy in 0..GRID_H {
            let row = &self.cells[gy * GRID_W..(gy + 1) * GRID_W];
            for (gx, &mat) in row.iter().enumerate() {
                if mat != Material::Empty {
                    self.col_max_solid_gy[gx] = gy as i16;
                }
            }
        }
    }

    /// Returns true iff the vertical column at world coordinate `wx` (within arena bounds)
    /// contains zero solid terrain cells from `wy` all the way down to `WORLD_H` (open abyss).
    #[inline]
    pub fn has_abyss_below(&self, wx: f32, wy: f32) -> bool {
        if wx < 0.0 || wx >= WORLD_W {
            return false;
        }
        let gx = ((wx / CELL_SIZE) as usize).min(GRID_W - 1);
        let start_gy = ((wy.max(0.0) / CELL_SIZE) as usize).min(GRID_H);
        let mgy = self.col_max_solid_gy[gx];
        if mgy < 0 {
            return true;
        }
        if self.cells[mgy as usize * GRID_W + gx] != Material::Empty {
            return mgy < start_gy as i16;
        }
        // Fallback exact scan if external code mutated `self.cells` directly without TerrainGrid methods.
        for gy in start_gy..GRID_H {
            if self.cells[gy * GRID_W + gx] != Material::Empty {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn idx(gx: usize, gy: usize) -> usize {
        gy * GRID_W + gx
    }

    #[inline]
    pub fn in_bounds(gx: isize, gy: isize) -> bool {
        gx >= 0 && gy >= 0 && (gx as usize) < GRID_W && (gy as usize) < GRID_H
    }

    #[inline]
    pub fn get(&self, gx: usize, gy: usize) -> Material {
        if gx < GRID_W && gy < GRID_H {
            self.cells[gy * GRID_W + gx]
        } else {
            Material::Empty
        }
    }

    #[inline(always)]
    pub fn get_world(&self, wx: f32, wy: f32) -> Material {
        let gx = (wx * 0.25) as isize;
        let gy = (wy * 0.25) as isize;
        if gx < 0 || gy < 0 || gx >= GRID_W as isize || gy >= GRID_H as isize {
            return Material::Empty;
        }
        self.cells[gy as usize * GRID_W + gx as usize]
    }

    #[inline(always)]
    pub fn is_solid_world(&self, wx: f32, wy: f32) -> bool {
        if wx < 0.0 || wy < 0.0 || wx >= WORLD_W || wy >= WORLD_H {
            return false;
        }
        let gx = (wx * 0.25) as usize;
        let gy = (wy * 0.25) as usize;
        self.cells[gy * GRID_W + gx] != Material::Empty
    }

    #[inline]
    pub fn material_at_world(&self, wx: f32, wy: f32) -> Material {
        let gx = (wx / CELL_SIZE).floor() as isize;
        let gy = (wy / CELL_SIZE).floor() as isize;
        if !Self::in_bounds(gx, gy) {
            return Material::Empty;
        }
        self.cells[gy as usize * GRID_W + gx as usize]
    }

    #[inline]
    pub fn set(&mut self, gx: usize, gy: usize, mat: Material) {
        if gx < GRID_W && gy < GRID_H {
            let i = gy * GRID_W + gx;
            let old = self.cells[i];
            self.cells[i] = mat;
            self.hp[i] = mat.base_hp();
            if mat != Material::Empty {
                if (gy as i16) > self.col_max_solid_gy[gx] {
                    self.col_max_solid_gy[gx] = gy as i16;
                }
            } else if old != Material::Empty && (gy as i16) == self.col_max_solid_gy[gx] {
                self.recompute_col_max_solid_gy(gx);
            }
            self.mark_dirty(gx, gy);
        }
    }

    #[inline]
    pub fn mark_dirty(&mut self, gx: usize, gy: usize) {
        let cx = gx / CHUNK_SIZE;
        let cy = gy / CHUNK_SIZE;
        if cx < CHUNKS_X && cy < CHUNKS_Y {
            let cidx = cy * CHUNKS_X + cx;
            self.dirty_mask[cidx >> 6] |= 1u64 << (cidx & 63);
            self.visual_dirty = true;
            self.global_cache_dirty = true;
        }
    }


    /// Checks that no solid terrain cell overlaps the world-space rectangle [cx-hw..cx+hw, cy-hh..cy+hh].
    pub fn is_aabb_clear(&self, cx: f32, cy: f32, half_w: f32, half_h: f32) -> bool {
        if cx - half_w < CELL_SIZE || cx + half_w >= WORLD_W - CELL_SIZE
            || cy - half_h < CELL_SIZE || cy + half_h >= WORLD_H - CELL_SIZE
        {
            return false;
        }
        let gx0 = ((cx - half_w) * 0.25).floor() as usize;
        let gx1 = (((cx + half_w) * 0.25).floor() as usize).min(GRID_W - 1);
        let gy0 = ((cy - half_h) * 0.25).floor() as usize;
        let gy1 = (((cy + half_h) * 0.25).floor() as usize).min(GRID_H - 1);
        for gy in gy0..=gy1 {
            let row = gy * GRID_W;
            for gx in gx0..=gx1 {
                if self.cells[row + gx] != Material::Empty {
                    return false;
                }
            }
        }
        true
    }

    /// Finds a guaranteed safe spawn position strictly above solid ground with >= 2x mage clearance.
    pub fn find_safe_spawn(&self, preferred_x: f32, preferred_y: f32, radius: f32) -> (f32, f32) {
        let pref_gx = ((preferred_x * 0.25) as isize).clamp(16, (GRID_W - 16) as isize);
        let pref_gy = ((preferred_y * 0.25) as isize).clamp(16, (GRID_H - 16) as isize);
        let clear_hw = radius * 1.45; // >= 2.9x radius horizontal room to move left/right
        let clear_hh = radius - 1.0;

        // Search outward in X from preferred column
        for dx_step in 0..220isize {
            for sign in [0isize, -1, 1] {
                if dx_step == 0 && sign != 0 {
                    continue;
                }
                if dx_step > 0 && sign == 0 {
                    continue;
                }
                let gx = pref_gx + sign * dx_step * 2;
                if gx < 14 || gx >= (GRID_W - 14) as isize {
                    continue;
                }
                let wx = gx as f32 * CELL_SIZE + 2.0;

                // Scan for a solid floor cell closest to preferred_y
                let mut best_y: Option<(f32, f32)> = None;
                for gy in 24..(GRID_H - 10) {
                    if self.cells[gy * GRID_W + gx as usize] != Material::Empty
                        && self.cells[(gy - 1) * GRID_W + gx as usize] == Material::Empty
                    {
                        let floor_y = gy as f32 * CELL_SIZE;
                        let cy = floor_y - radius - 0.5;
                        // Require clear AABB for mage + headroom above for jumping
                        if self.is_aabb_clear(wx, cy - 1.0, clear_hw, clear_hh)
                            && self.is_aabb_clear(wx, cy - radius * 1.4, radius, radius * 0.8)
                        {
                            let dist = (gy as f32 - pref_gy as f32).abs();
                            if best_y.map(|(bd, _)| dist < bd).unwrap_or(true) {
                                best_y = Some((dist, cy));
                            }
                        }
                    }
                }
                if let Some((_, cy)) = best_y {
                    return (wx, cy);
                }
            }
        }
        (preferred_x.clamp(200.0, WORLD_W - 200.0), 400.0)
    }

    /// Exact Amanatides-Woo DDA grid raycast from (x0, y0) to (x1, y1).
    /// Returns `Some(hit_distance)` if solid terrain is hit before (x1, y1), or `None` if clear.
    pub fn raycast_dda(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> Option<f32> {
        let dx = x1 - x0;
        let dy = y1 - y0;
        if dy == 0.0 {
            let adx = dx.abs();
            if adx < 1e-4 {
                return None;
            }
            let gx = (x0 * 0.25).floor() as isize;
            let gy = (y0 * 0.25).floor() as isize;
            let end_gx = (x1 * 0.25).floor() as isize;
            if dx > 0.0 {
                let max_steps = (end_gx - gx).min(1200);
                if max_steps <= 0 {
                    return None;
                }
                let first_gx = gx + 1;
                if (gy as usize) >= GRID_H || first_gx < 0 || first_gx >= GRID_W as isize {
                    let t0 = first_gx as f32 * CELL_SIZE - x0;
                    return if t0 < adx { Some(t0) } else { None };
                }
                let row = gy as usize * GRID_W;
                let first_u = first_gx as usize;
                let in_steps = (max_steps as usize).min(GRID_W - first_u);
                if let Some(rel) = self.cells[row + first_u..row + first_u + in_steps]
                    .iter()
                    .position(|&m| m != Material::Empty)
                {
                    let t = (first_u + rel) as f32 * CELL_SIZE - x0;
                    return if t < adx { Some(t) } else { None };
                }
                if (max_steps as usize) > in_steps {
                    let t = GRID_W as f32 * CELL_SIZE - x0;
                    return if t < adx { Some(t) } else { None };
                }
                return None;
            } else {
                let max_steps = (gx - end_gx).min(1200);
                if max_steps <= 0 {
                    return None;
                }
                let first_gx = gx - 1;
                if (gy as usize) >= GRID_H || first_gx < 0 || first_gx >= GRID_W as isize {
                    let t0 = x0 - (first_gx + 1) as f32 * CELL_SIZE;
                    return if t0 < adx { Some(t0) } else { None };
                }
                let row = gy as usize * GRID_W;
                let first_u = first_gx as usize;
                let in_steps = (max_steps as usize).min(first_u + 1);
                let start_u = first_u + 1 - in_steps;
                if let Some(rel) = self.cells[row + start_u..=row + first_u]
                    .iter()
                    .rposition(|&m| m != Material::Empty)
                {
                    let hit_gx = start_u + rel;
                    let t = x0 - (hit_gx + 1) as f32 * CELL_SIZE;
                    return if t < adx { Some(t) } else { None };
                }
                if (max_steps as usize) > in_steps {
                    let t = x0;
                    return if t < adx { Some(t) } else { None };
                }
                return None;
            }
        }
        if dx == 0.0 {
            let ady = dy.abs();
            if ady < 1e-4 {
                return None;
            }
            let gx = (x0 * 0.25).floor() as isize;
            let gy = (y0 * 0.25).floor() as isize;
            let end_gy = (y1 * 0.25).floor() as isize;
            if dy > 0.0 {
                let max_steps = (end_gy - gy).min(1200);
                if max_steps <= 0 {
                    return None;
                }
                let first_gy = gy + 1;
                if (gx as usize) >= GRID_W || first_gy < 0 || first_gy >= GRID_H as isize {
                    let t0 = first_gy as f32 * CELL_SIZE - y0;
                    return if t0 < ady { Some(t0) } else { None };
                }
                let gx_u = gx as usize;
                let first_u = first_gy as usize;
                let in_steps = (max_steps as usize).min(GRID_H - first_u);
                let mut idx = first_u * GRID_W + gx_u;
                for s in 0..in_steps {
                    if self.cells[idx] != Material::Empty {
                        let t = (first_u + s) as f32 * CELL_SIZE - y0;
                        return if t < ady { Some(t) } else { None };
                    }
                    idx += GRID_W;
                }
                if (max_steps as usize) > in_steps {
                    let t = GRID_H as f32 * CELL_SIZE - y0;
                    return if t < ady { Some(t) } else { None };
                }
                return None;
            } else {
                let max_steps = (gy - end_gy).min(1200);
                if max_steps <= 0 {
                    return None;
                }
                let first_gy = gy - 1;
                if (gx as usize) >= GRID_W || first_gy < 0 || first_gy >= GRID_H as isize {
                    let t0 = y0 - (first_gy + 1) as f32 * CELL_SIZE;
                    return if t0 < ady { Some(t0) } else { None };
                }
                let gx_u = gx as usize;
                let first_u = first_gy as usize;
                let in_steps = (max_steps as usize).min(first_u + 1);
                let mut idx = first_u * GRID_W + gx_u;
                for s in 0..in_steps {
                    if self.cells[idx] != Material::Empty {
                        let hit_gy = first_u - s;
                        let t = y0 - (hit_gy + 1) as f32 * CELL_SIZE;
                        return if t < ady { Some(t) } else { None };
                    }
                    idx = idx.wrapping_sub(GRID_W);
                }
                if (max_steps as usize) > in_steps {
                    let t = y0;
                    return if t < ady { Some(t) } else { None };
                }
                return None;
            }
        }

        let total_dist = (dx * dx + dy * dy).sqrt();
        if total_dist < 1e-4 {
            return None;
        }
        let dir_x = dx / total_dist;
        let dir_y = dy / total_dist;

        let mut gx = (x0 * 0.25).floor() as isize;
        let mut gy = (y0 * 0.25).floor() as isize;
        let end_gx = (x1 * 0.25).floor() as isize;
        let end_gy = (y1 * 0.25).floor() as isize;

        let step_x: isize = if dir_x >= 0.0 { 1 } else { -1 };
        let step_y: isize = if dir_y >= 0.0 { 1 } else { -1 };

        let t_delta_x = if dir_x.abs() > 1e-6 { CELL_SIZE / dir_x.abs() } else { f32::INFINITY };
        let t_delta_y = if dir_y.abs() > 1e-6 { CELL_SIZE / dir_y.abs() } else { f32::INFINITY };

        let next_bx = if step_x > 0 { (gx + 1) as f32 * CELL_SIZE } else { gx as f32 * CELL_SIZE };
        let next_by = if step_y > 0 { (gy + 1) as f32 * CELL_SIZE } else { gy as f32 * CELL_SIZE };
        let mut t_max_x = if dir_x.abs() > 1e-6 { (next_bx - x0) / dir_x } else { f32::INFINITY };
        let mut t_max_y = if dir_y.abs() > 1e-6 { (next_by - y0) / dir_y } else { f32::INFINITY };

        let mut t: f32;
        for _ in 0..1200 {
            if gx == end_gx && gy == end_gy {
                return None;
            }
            if t_max_x < t_max_y {
                t = t_max_x;
                t_max_x += t_delta_x;
                gx += step_x;
            } else {
                t = t_max_y;
                t_max_y += t_delta_y;
                gy += step_y;
            }
            if t >= total_dist {
                return None;
            }
            if (gx as usize) >= GRID_W || (gy as usize) >= GRID_H {
                return Some(t);
            }
            if self.cells[gy as usize * GRID_W + gx as usize] != Material::Empty {
                return Some(t);
            }
        }
        None
    }

    #[inline]
    pub fn has_line_of_sight(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
        self.raycast_dda(x0, y0, x1, y1).is_none()
    }

    pub fn fill_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, mat: Material) {
        let x1 = x1.min(GRID_W);
        let y1 = y1.min(GRID_H);
        for gy in y0..y1 {
            for gx in x0..x1 {
                self.set(gx, gy, mat);
            }
        }
    }

    pub fn fill_circle(&mut self, cx: f32, cy: f32, radius_world: f32, mat: Material) {
        let gcx = (cx / CELL_SIZE) as isize;
        let gcy = (cy / CELL_SIZE) as isize;
        let r = (radius_world / CELL_SIZE).ceil() as isize;
        let r2 = (radius_world / CELL_SIZE) * (radius_world / CELL_SIZE);
        for dy in -r..=r {
            for dx in -r..=r {
                if (dx * dx + dy * dy) as f32 <= r2 {
                    let gx = gcx + dx;
                    let gy = gcy + dy;
                    if Self::in_bounds(gx, gy) {
                        let cur = self.cells[gy as usize * GRID_W + gx as usize];
                        if cur != Material::Bedrock {
                            self.set(gx as usize, gy as usize, mat);
                        }
                    }
                }
            }
        }
    }

    /// Carves a circular crater, returning destroyed cell count and optional debris spawns.
    pub fn carve_crater(
        &mut self,
        cx: f32,
        cy: f32,
        radius_world: f32,
        damage: u8,
        debris_out: &mut Vec<DebrisSpawn>,
    ) -> usize {
        let gcx = (cx / CELL_SIZE) as isize;
        let gcy = (cy / CELL_SIZE) as isize;
        let r = (radius_world / CELL_SIZE).ceil() as isize;
        let r_f = (radius_world / CELL_SIZE).max(1.0);
        let mut destroyed = 0usize;

        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 > r_f * r_f {
                    continue;
                }
                let gx = gcx + dx;
                let gy = gcy + dy;
                if !Self::in_bounds(gx, gy) {
                    continue;
                }
                let idx = gy as usize * GRID_W + gx as usize;
                let mat = self.cells[idx];
                if mat == Material::Empty || mat == Material::Bedrock {
                    continue;
                }
                let falloff = 1.0 - (d2.sqrt() / r_f) * 0.5;
                let dmg = ((damage as f32) * falloff).max(1.0) as u8;
                if self.hp[idx] <= dmg {
                    self.cells[idx] = Material::Empty;
                    self.hp[idx] = 0;
                    self.mark_dirty(gx as usize, gy as usize);
                    destroyed += 1;
                    if destroyed % 11 == 0 && debris_out.len() < 48 {
                        let wx = gx as f32 * CELL_SIZE + 2.0;
                        let wy = gy as f32 * CELL_SIZE + 2.0;
                        let dist = d2.sqrt().max(1.0);
                        debris_out.push(DebrisSpawn {
                            x: wx,
                            y: wy,
                            vx: (dx as f32 / dist) * 180.0,
                            vy: (dy as f32 / dist) * 180.0 - 90.0,
                            mat,
                        });
                    }
                } else {
                    self.hp[idx] -= dmg;
                }
            }
        }
        if destroyed > 0 {
            self.structure_dirty = true;
            let gx0 = (gcx - r).max(0) as usize;
            let gx1 = (gcx + r).min(GRID_W as isize - 1) as usize;
            if gx0 <= gx1 {
                self.resync_cols_if_cleared(gx0, gx1);
            }
        }
        destroyed
    }

    /// Slices a clean corridor of width `2 * half_width_world` along `(x0, y0) -> (x1, y1)`,
    /// ignoring `Material::Bedrock` and marking `structure_dirty = true` to trigger Structural Collapse.
    pub fn carve_line(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        half_width_world: f32,
    ) -> usize {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        let steps = (len / (CELL_SIZE * 0.75)).ceil() as usize;
        let r_cells = (half_width_world / CELL_SIZE).ceil().max(1.0) as isize;
        let r2 = (half_width_world / CELL_SIZE).max(0.75).powi(2);
        let mut destroyed = 0usize;
        let mut min_gx = GRID_W;
        let mut max_gx = 0usize;
        for s in 0..=steps {
            let t = s as f32 / (steps.max(1) as f32);
            let wx = x0 + dx * t;
            let wy = y0 + dy * t;
            let gcx = (wx / CELL_SIZE) as isize;
            let gcy = (wy / CELL_SIZE) as isize;
            for oy in -r_cells..=r_cells {
                for ox in -r_cells..=r_cells {
                    if (ox * ox + oy * oy) as f32 > r2 {
                        continue;
                    }
                    let gx = gcx + ox;
                    let gy = gcy + oy;
                    if !Self::in_bounds(gx, gy) {
                        continue;
                    }
                    let idx = gy as usize * GRID_W + gx as usize;
                    let mat = self.cells[idx];
                    if mat != Material::Empty && mat != Material::Bedrock {
                        let gxu = gx as usize;
                        self.cells[idx] = Material::Empty;
                        self.hp[idx] = 0;
                        min_gx = min_gx.min(gxu);
                        max_gx = max_gx.max(gxu);
                        self.mark_dirty(gxu, gy as usize);
                        destroyed += 1;
                    }
                }
            }
        }
        if destroyed > 0 {
            self.structure_dirty = true;
            self.resync_cols_if_cleared(min_gx, max_gx);
        }
        destroyed
    }

    /// Builds a solid oriented beam/bridge/wall (`length x thickness`) centered at `(cx, cy)`
    /// along `(dir_x, dir_y)`, skipping `Material::Bedrock` and any `(ax, ay, ar)` avoid circles.
    pub fn build_oriented_rect(
        &mut self,
        cx: f32,
        cy: f32,
        dir_x: f32,
        dir_y: f32,
        length: f32,
        thickness: f32,
        mat: Material,
        avoid_points: &[(f32, f32, f32)],
    ) -> usize {
        let len_n = (dir_x * dir_x + dir_y * dir_y).sqrt().max(1e-4);
        let ux = dir_x / len_n;
        let uy = dir_y / len_n;
        let px = -uy;
        let py = ux;
        let half_l = length * 0.5;
        let half_t = thickness * 0.5;
        let pad = half_l.max(half_t) + CELL_SIZE * 2.0;
        let gx0 = (((cx - pad) / CELL_SIZE).floor() as isize).clamp(0, GRID_W as isize - 1);
        let gx1 = (((cx + pad) / CELL_SIZE).ceil() as isize).clamp(0, GRID_W as isize - 1);
        let gy0 = (((cy - pad) / CELL_SIZE).floor() as isize).clamp(0, GRID_H as isize - 1);
        let gy1 = (((cy + pad) / CELL_SIZE).ceil() as isize).clamp(0, GRID_H as isize - 1);
        let mut placed = 0usize;
        for gy in gy0..=gy1 {
            let wy = gy as f32 * CELL_SIZE + CELL_SIZE * 0.5;
            for gx in gx0..=gx1 {
                let wx = gx as f32 * CELL_SIZE + CELL_SIZE * 0.5;
                let rx = wx - cx;
                let ry = wy - cy;
                let proj_l = rx * ux + ry * uy;
                let proj_t = rx * px + ry * py;
                if proj_l.abs() > half_l || proj_t.abs() > half_t {
                    continue;
                }
                let mut blocked = false;
                for &(ax, ay, ar) in avoid_points {
                    let dx = wx - ax;
                    let dy = wy - ay;
                    if dx * dx + dy * dy <= ar * ar {
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    continue;
                }
                let idx = gy as usize * GRID_W + gx as usize;
                if self.cells[idx] != Material::Bedrock {
                    self.set(gx as usize, gy as usize, mat);
                    placed += 1;
                }
            }
        }
        if placed > 0 {
            self.structure_dirty = true;
        }
        placed
    }

    /// Corrodes Stone/Ice into CorrodedStone and eats through already-corroded stone, soil, or wood.
    pub fn corrode_area(&mut self, cx: f32, cy: f32, radius_world: f32) -> usize {
        let gcx = (cx / CELL_SIZE) as isize;
        let gcy = (cy / CELL_SIZE) as isize;
        let r = (radius_world / CELL_SIZE).ceil() as isize;
        let r2 = (radius_world / CELL_SIZE) * (radius_world / CELL_SIZE);
        let mut affected = 0;

        for dy in -r..=r {
            for dx in -r..=r {
                if (dx * dx + dy * dy) as f32 > r2 {
                    continue;
                }
                let gx = gcx + dx;
                let gy = gcy + dy;
                if !Self::in_bounds(gx, gy) {
                    continue;
                }
                let idx = gy as usize * GRID_W + gx as usize;
                match self.cells[idx] {
                    Material::Stone | Material::Ice => {
                        self.cells[idx] = Material::CorrodedStone;
                        self.hp[idx] = Material::CorrodedStone.base_hp();
                        self.mark_dirty(gx as usize, gy as usize);
                        affected += 1;
                    }
                    Material::CorrodedStone | Material::Soil | Material::Wood => {
                        if self.hp[idx] <= 10 {
                            self.cells[idx] = Material::Empty;
                            self.hp[idx] = 0;
                            self.structure_dirty = true;
                        } else {
                            self.hp[idx] -= 10;
                        }
                        self.mark_dirty(gx as usize, gy as usize);
                        affected += 1;
                    }
                    Material::Metal => {
                        if self.hp[idx] <= 4 {
                            self.cells[idx] = Material::Empty;
                            self.hp[idx] = 0;
                            self.structure_dirty = true;
                        } else {
                            self.hp[idx] -= 4;
                        }
                        self.mark_dirty(gx as usize, gy as usize);
                        affected += 1;
                    }
                    _ => {}
                }
            }
        }
        if affected > 0 {
            let gx0 = (gcx - r).max(0) as usize;
            let gx1 = (gcx + r).min(GRID_W as isize - 1) as usize;
            if gx0 <= gx1 {
                self.resync_cols_if_cleared(gx0, gx1);
            }
        }
        affected
    }

    /// Melts ice cells and ignites/destroys wood cells within radius.
    pub fn apply_heat(&mut self, cx: f32, cy: f32, radius_world: f32, intense_blue_fire: bool) -> (usize, usize) {
        let gcx = (cx / CELL_SIZE) as isize;
        let gcy = (cy / CELL_SIZE) as isize;
        let r = (radius_world / CELL_SIZE).ceil() as isize;
        let r2 = (radius_world / CELL_SIZE) * (radius_world / CELL_SIZE);
        let mut melted_ice = 0;
        let mut burned_wood = 0;

        for dy in -r..=r {
            for dx in -r..=r {
                if (dx * dx + dy * dy) as f32 > r2 {
                    continue;
                }
                let gx = gcx + dx;
                let gy = gcy + dy;
                if !Self::in_bounds(gx, gy) {
                    continue;
                }
                let idx = gy as usize * GRID_W + gx as usize;
                match self.cells[idx] {
                    Material::Ice => {
                        self.cells[idx] = Material::Empty;
                        self.hp[idx] = 0;
                        self.mark_dirty(gx as usize, gy as usize);
                        melted_ice += 1;
                    }
                    Material::Wood => {
                        let dmg = if intense_blue_fire { 28 } else { 10 };
                        if self.hp[idx] <= dmg {
                            self.cells[idx] = Material::Empty;
                            self.hp[idx] = 0;
                            burned_wood += 1;
                        } else {
                            self.hp[idx] -= dmg;
                        }
                        self.mark_dirty(gx as usize, gy as usize);
                    }
                    Material::Stone | Material::CorrodedStone if intense_blue_fire => {
                        if self.hp[idx] <= 12 {
                            self.cells[idx] = Material::Empty;
                            self.hp[idx] = 0;
                            self.structure_dirty = true;
                            self.mark_dirty(gx as usize, gy as usize);
                        } else {
                            self.hp[idx] -= 12;
                        }
                    }
                    Material::Metal if intense_blue_fire => {
                        if self.hp[idx] <= 6 {
                            self.cells[idx] = Material::Empty;
                            self.hp[idx] = 0;
                            self.structure_dirty = true;
                            self.mark_dirty(gx as usize, gy as usize);
                        } else {
                            self.hp[idx] -= 6;
                        }
                    }
                    _ => {}
                }
            }
        }
        if melted_ice > 0 || burned_wood > 0 {
            self.structure_dirty = true;
        }
        let gx0 = (gcx - r).max(0) as usize;
        let gx1 = (gcx + r).min(GRID_W as isize - 1) as usize;
        if gx0 <= gx1 {
            self.resync_cols_if_cleared(gx0, gx1);
        }
        (melted_ice, burned_wood)
    }

    /// Zero-alloc Structural Collapse BFS on 200x100 (4x4) macro grid.
    /// Runs ONLY when `structure_dirty == true` (0.00 ms on intact maps).
    /// Any floating solid island disconnected from Bedrock / map edges collapses into falling chunks!
    pub fn collapse_unsupported(&mut self) -> Vec<CollapsedChunk> {
        if !self.structure_dirty {
            return Vec::new();
        }
        self.structure_dirty = false;

        let mn = MACRO_W * MACRO_H;
        if self.collapse_solid.len() != mn {
            self.collapse_solid.resize(mn, 0);
            self.collapse_stamp.resize(mn, 0);
        }
        self.collapse_cur_stamp = self.collapse_cur_stamp.wrapping_add(2);
        if self.collapse_cur_stamp >= u32::MAX - 4 {
            self.collapse_stamp.fill(0);
            self.collapse_cur_stamp = 2;
        }
        let anchor_stamp = self.collapse_cur_stamp;
        let island_stamp = self.collapse_cur_stamp + 1;
        self.collapse_queue.clear();

        // Pass 1: Build 200x100 macro solidity & seed anchors (Bedrock or bottom/side borders)
        for my in 0..MACRO_H {
            let gy0 = my * 4;
            let row_m = my * MACRO_W;
            let is_edge_y = my + 1 == MACRO_H;
            for mx in 0..MACRO_W {
                let gx0 = mx * 4;
                let mut kind = 0u8;
                'cell_scan: for dy in 0..4 {
                    let row = (gy0 + dy) * GRID_W + gx0;
                    for dx in 0..4 {
                        let m = self.cells[row + dx];
                        if m == Material::Bedrock {
                            kind = 2;
                            break 'cell_scan;
                        } else if m != Material::Empty {
                            kind = 1;
                        }
                    }
                }
                if kind == 1 && (is_edge_y || mx == 0 || mx + 1 == MACRO_W) {
                    kind = 2;
                }
                let midx = row_m + mx;
                self.collapse_solid[midx] = kind;
                if kind == 2 {
                    self.collapse_stamp[midx] = anchor_stamp;
                    self.collapse_queue.push(midx as u32);
                }
            }
        }

        // Pass 2: 4-connected BFS from all anchors
        let mut head = 0usize;
        while head < self.collapse_queue.len() {
            let cur = self.collapse_queue[head] as usize;
            head += 1;
            let mx = cur % MACRO_W;
            let my = cur / MACRO_W;
            let neighbors = [
                (mx > 0).then(|| cur - 1),
                (mx + 1 < MACRO_W).then(|| cur + 1),
                (my > 0).then(|| cur - MACRO_W),
                (my + 1 < MACRO_H).then(|| cur + MACRO_W),
            ];
            for nb_opt in neighbors {
                if let Some(nb) = nb_opt {
                    if self.collapse_solid[nb] != 0 && self.collapse_stamp[nb] != anchor_stamp {
                        self.collapse_stamp[nb] = anchor_stamp;
                        self.collapse_queue.push(nb as u32);
                    }
                }
            }
        }

        // Pass 3: Collect unsupported floating islands and collapse them into falling chunks!
        let mut collapsed = Vec::new();
        let mut island_nodes: Vec<usize> = Vec::new();
        for start in 0..mn {
            if self.collapse_solid[start] != 1
                || self.collapse_stamp[start] == anchor_stamp
                || self.collapse_stamp[start] == island_stamp
            {
                continue;
            }
            island_nodes.clear();
            self.collapse_queue.clear();
            self.collapse_stamp[start] = island_stamp;
            self.collapse_queue.push(start as u32);
            let mut qh = 0usize;
            let mut sum_x = 0.0_f32;
            let mut sum_y = 0.0_f32;
            let mut min_mx = MACRO_W;
            let mut max_mx = 0usize;
            let mut ice_cnt = 0usize;
            let mut mat_counts = [0usize; 9];
            let mut min_my = MACRO_H;
            let mut max_my = 0usize;

            while qh < self.collapse_queue.len() {
                let cur = self.collapse_queue[qh] as usize;
                qh += 1;
                island_nodes.push(cur);
                let mx = cur % MACRO_W;
                let my = cur / MACRO_W;
                min_mx = min_mx.min(mx);
                max_mx = max_mx.max(mx);
                min_my = min_my.min(my);
                max_my = max_my.max(my);
                sum_x += (mx as f32 + 0.5) * (CELL_SIZE * 4.0);
                sum_y += (my as f32 + 0.5) * (CELL_SIZE * 4.0);

                // Erase underlying 4x4 fine cells
                let gx0 = mx * 4;
                let gy0 = my * 4;
                for dy in 0..4 {
                    let row = (gy0 + dy) * GRID_W + gx0;
                    for dx in 0..4 {
                        let mat = self.cells[row + dx];
                        if mat != Material::Empty {
                            mat_counts[mat as usize] += 1;
                        }
                        if mat == Material::Ice {
                            ice_cnt += 1;
                        }
                        if mat != Material::Empty && mat != Material::Bedrock {
                            self.cells[row + dx] = Material::Empty;
                            self.hp[row + dx] = 0;
                        }
                    }
                }
                self.mark_dirty(gx0, gy0);
                self.resync_cols_if_cleared(gx0, gx0 + 3);

                let neighbors = [
                    (mx > 0).then(|| cur - 1),
                    (mx + 1 < MACRO_W).then(|| cur + 1),
                    (my > 0).then(|| cur - MACRO_W),
                    (my + 1 < MACRO_H).then(|| cur + MACRO_W),
                ];
                for nb_opt in neighbors {
                    if let Some(nb) = nb_opt {
                        if self.collapse_solid[nb] == 1
                            && self.collapse_stamp[nb] != anchor_stamp
                            && self.collapse_stamp[nb] != island_stamp
                        {
                            self.collapse_stamp[nb] = island_stamp;
                            self.collapse_queue.push(nb as u32);
                        }
                    }
                }
            }

            let count = island_nodes.len();
            if count == 0 {
                continue;
            }
            let cx = sum_x / count as f32;
            let cy = sum_y / count as f32;
            let dom_id = (1..9usize).max_by_key(|&k| mat_counts[k]).unwrap_or(2);
            let dom_mat = match dom_id {
                1 => Material::Soil,
                2 => Material::Stone,
                3 => Material::Bedrock,
                4 => Material::Ice,
                5 => Material::Metal,
                6 => Material::Wood,
                7 => Material::CorrodedStone,
                8 => Material::Briar,
                _ => Material::Stone,
            };
            let is_ice = dom_mat == Material::Ice || ice_cnt > count * 4;
            let span_w = ((max_mx.saturating_sub(min_mx) + 1) as f32) * (CELL_SIZE * 4.0);
            let span_h = ((max_my.saturating_sub(min_my) + 1) as f32) * (CELL_SIZE * 4.0);

            if count <= 12 {
                let hw = (span_w * 0.45).clamp(10.0, 24.0);
                let hh = (span_h * 0.45).clamp(7.0, 18.0);
                collapsed.push(CollapsedChunk {
                    x: cx,
                    y: cy,
                    half_w: hw,
                    half_h: hh,
                    radius: ((hw * hw + hh * hh).sqrt() * 0.78).clamp(12.0, 24.0),
                    mass: (1.5 + count as f32 * 0.18).clamp(1.6, 3.8),
                    material: dom_mat,
                    is_ice,
                    macro_cells: count,
                });
            } else {
                // Large platform fractures into 2..=5 realistic polygonal chunks preserving material & aspect!
                let pieces = if count > 50 { 5 } else if count > 26 { 4 } else { 2 };
                let x_lo = (min_mx as f32 + 0.5) * (CELL_SIZE * 4.0);
                let x_hi = (max_mx as f32 + 0.5) * (CELL_SIZE * 4.0);
                let piece_hw = ((span_w / pieces as f32) * 0.46).clamp(12.0, 26.0);
                let piece_hh = (span_h * 0.42).clamp(8.0, 18.0);
                for p in 0..pieces {
                    let t = (p as f32 + 0.5) / pieces as f32;
                    let px = x_lo + (x_hi - x_lo) * t;
                    let rad = ((piece_hw * piece_hw + piece_hh * piece_hh).sqrt() * 0.78).clamp(15.0, 28.0);
                    collapsed.push(CollapsedChunk {
                        x: px,
                        y: cy,
                        half_w: piece_hw,
                        half_h: piece_hh,
                        radius: rad,
                        mass: (2.2 + (count as f32 / pieces as f32) * 0.08).clamp(2.2, 4.6),
                        material: dom_mat,
                        is_ice,
                        macro_cells: count / pieces,
                    });
                }
            }
        }
        if !collapsed.is_empty() {
            self.visual_dirty = true;
            self.global_cache_dirty = true;
        }
        collapsed
    }

    /// Simple cellular gravity for loose soil & unstable corroded fragments in dirty chunks.
    pub fn step_cellular(&mut self) {
        let total_chunks = CHUNKS_X * CHUNKS_Y;
        for w in (0..DIRTY_WORDS).rev() {
            let mut bits = self.dirty_mask[w];
            if bits == 0 {
                continue;
            }
            while bits != 0 {
                let bit = 63 - bits.leading_zeros() as usize;
                bits &= !(1u64 << bit);
                let cidx = (w << 6) + bit;
                if cidx >= total_chunks {
                    self.dirty_mask[w] &= !(1u64 << bit);
                    continue;
                }
                let cy = cidx / CHUNKS_X;
                let cx = cidx % CHUNKS_X;
                let mut moved_any = false;
                let x0 = cx * CHUNK_SIZE;
                let x1 = (x0 + CHUNK_SIZE).min(GRID_W);
                let y0 = cy * CHUNK_SIZE;
                let y1 = (y0 + CHUNK_SIZE).min(GRID_H - 1);

                for gy in (y0..y1).rev() {
                    let row = gy * GRID_W;
                    let row_below = (gy + 1) * GRID_W;
                    for gx in x0..x1 {
                        let idx = row + gx;
                        let mat = self.cells[idx];
                        if mat == Material::Soil || mat == Material::CorrodedStone {
                            let below = row_below + gx;
                            if self.cells[below] == Material::Empty {
                                self.cells[below] = mat;
                                self.hp[below] = self.hp[idx];
                                self.cells[idx] = Material::Empty;
                                self.hp[idx] = 0;
                                if (gy + 1) as i16 > self.col_max_solid_gy[gx] {
                                    self.col_max_solid_gy[gx] = (gy + 1) as i16;
                                }
                                moved_any = true;
                                if cy + 1 < CHUNKS_Y {
                                    let nc = (cy + 1) * CHUNKS_X + cx;
                                    self.dirty_mask[nc >> 6] |= 1u64 << (nc & 63);
                                }
                            }
                        }
                    }
                }
                if moved_any {
                    self.visual_dirty = true;
                    self.global_cache_dirty = true;
                } else {
                    self.dirty_mask[w] &= !(1u64 << bit);
                }
            }
        }
        if self.global_cache_dirty {
            self.refresh_global_cache();
        }
    }

    pub fn build_biome(&mut self, biome: Biome) -> Vec<(f32, f32)> {
        self.cells.fill(Material::Empty);
        self.hp.fill(0);
        self.dirty_mask.fill(u64::MAX);
        self.visual_dirty = true;

        let spawns = match biome {
            Biome::GrandMageSpire => {
                // Main stepped stone foundation with abyssal flanks
                self.fill_rect(80, 340, 720, 360, Material::Stone);
                self.fill_rect(100, 360, 700, 378, Material::Bedrock);
                self.fill_rect(80, 330, 720, 340, Material::Soil);
                // Side twin towers
                self.fill_rect(130, 210, 170, 330, Material::Stone);
                self.fill_rect(630, 210, 670, 330, Material::Stone);
                // Multi-tier stone & wooden bridges
                self.fill_rect(170, 250, 330, 264, Material::Stone);
                self.fill_rect(470, 250, 630, 264, Material::Stone);
                self.fill_rect(330, 252, 470, 260, Material::Wood);
                // Symmetric load-bearing wooden support struts under side bridges (v4.0.0)
                self.fill_rect(244, 264, 256, 330, Material::Wood);
                self.fill_rect(544, 264, 556, 330, Material::Wood);
                // Central high spire: destructible Stone column (16 cells = 64px) supporting upper platform
                self.fill_rect(350, 155, 450, 172, Material::Stone);
                self.fill_rect(392, 172, 408, 252, Material::Stone);
                vec![
                    (980.0, 960.0),
                    (2220.0, 960.0),
                    (1200.0, 1280.0),
                    (2000.0, 1280.0),
                ]
            }
            Biome::ObsidianMagmaRift => {
                // Deep magma rift basin at bottom (lava particles spawned in SimState)
                self.fill_rect(30, 365, 770, 385, Material::Bedrock);
                // Left & right obsidian cliffs
                self.fill_rect(40, 240, 210, 365, Material::Stone);
                self.fill_rect(590, 240, 760, 365, Material::Stone);
                // Destructible volcanic arches over magma
                self.fill_rect(210, 275, 360, 294, Material::Stone);
                self.fill_rect(440, 275, 590, 294, Material::Stone);
                self.fill_rect(340, 195, 460, 214, Material::Stone);
                // Small stepping pillars
                self.fill_rect(385, 294, 415, 365, Material::Stone);
                vec![
                    (500.0, 900.0),
                    (2700.0, 900.0),
                    (1150.0, 1040.0),
                    (2050.0, 1040.0),
                ]
            }
            Biome::SunkenFloodedTemple => {
                // Flooded basin walls & floor
                self.fill_rect(40, 355, 760, 380, Material::Bedrock);
                self.fill_rect(40, 260, 130, 355, Material::Stone);
                self.fill_rect(670, 260, 760, 355, Material::Stone);
                // Thinner conductive metal columns rising out of the water (12-14 cells wide)
                self.fill_rect(226, 195, 238, 355, Material::Metal);
                self.fill_rect(393, 175, 407, 355, Material::Metal);
                self.fill_rect(562, 195, 574, 355, Material::Metal);
                // Temple decks
                self.fill_rect(170, 245, 300, 260, Material::Stone);
                self.fill_rect(500, 245, 630, 260, Material::Stone);
                self.fill_rect(325, 165, 475, 180, Material::Stone);
                vec![
                    (360.0, 980.0),
                    (2840.0, 980.0),
                    (940.0, 920.0),
                    (2260.0, 920.0),
                ]
            }
            Biome::ShatteredSkyIslands => {
                // Suspended islands with Bedrock sky-anchors underneath so BFS never collapses them
                self.fill_rect(90, 285, 240, 308, Material::Stone);
                self.fill_rect(115, 304, 215, 310, Material::Bedrock);
                self.fill_rect(90, 278, 240, 285, Material::Soil);
                self.fill_rect(560, 285, 710, 308, Material::Stone);
                self.fill_rect(585, 304, 685, 310, Material::Bedrock);
                self.fill_rect(560, 278, 710, 285, Material::Soil);

                self.fill_rect(300, 315, 500, 338, Material::Stone);
                self.fill_rect(320, 338, 480, 348, Material::Bedrock);

                self.fill_rect(190, 180, 330, 198, Material::Ice);
                self.fill_rect(235, 194, 285, 199, Material::Bedrock);
                self.fill_rect(470, 180, 610, 198, Material::Ice);
                self.fill_rect(515, 194, 565, 199, Material::Bedrock);
                self.fill_rect(345, 115, 455, 132, Material::Stone);
                self.fill_rect(375, 128, 425, 134, Material::Bedrock);
                vec![
                    (660.0, 1050.0),
                    (2540.0, 1050.0),
                    (1040.0, 660.0),
                    (2160.0, 660.0),
                ]
            }
            Biome::AlchemicalVault => {
                // Enclosed vaulted chamber great for Bounce & Acid
                self.fill_rect(45, 350, 755, 378, Material::Bedrock);
                self.fill_rect(45, 90, 70, 350, Material::Stone);
                self.fill_rect(730, 90, 755, 350, Material::Stone);
                self.fill_rect(70, 90, 730, 110, Material::Stone);
                // Internal decks & acid vat dividers
                self.fill_rect(120, 265, 320, 280, Material::Stone);
                self.fill_rect(480, 265, 680, 280, Material::Stone);
                self.fill_rect(320, 268, 480, 277, Material::Wood);
                self.fill_rect(250, 180, 550, 195, Material::Stone);
                // Acid vat walls on floor
                self.fill_rect(310, 315, 325, 350, Material::Metal);
                self.fill_rect(475, 315, 490, 350, Material::Metal);
                vec![
                    (820.0, 1000.0),
                    (2380.0, 1000.0),
                    (1260.0, 660.0),
                    (1940.0, 660.0),
                ]
            }
            Biome::FrozenGlacierCitadel => {
                // Symmetric glacial citadel suspended over an open abyss:
                // Central bedrock island + two side bedrock bastions linked by meltable Ice bridges & upper arches.
                self.fill_rect(350, 320, 450, 336, Material::Stone);
                self.fill_rect(365, 336, 435, 348, Material::Bedrock);

                // Left & right bedrock-anchored glacier bastions (open abyss on outer flanks [0..90), [710..800))
                self.fill_rect(90, 290, 210, 310, Material::Stone);
                self.fill_rect(115, 310, 185, 322, Material::Bedrock);
                self.fill_rect(90, 282, 210, 290, Material::Ice);

                self.fill_rect(590, 290, 710, 310, Material::Stone);
                self.fill_rect(615, 310, 685, 322, Material::Bedrock);
                self.fill_rect(590, 282, 710, 290, Material::Ice);

                // Lower meltable Ice bridges over open abyss (no bedrock below!)
                self.fill_rect(210, 294, 350, 310, Material::Ice);
                self.fill_rect(450, 294, 590, 310, Material::Ice);

                // Supporting Stone columns rising to upper glacial decks & high Ice arch
                self.fill_rect(142, 195, 158, 282, Material::Stone);
                self.fill_rect(642, 195, 658, 282, Material::Stone);
                self.fill_rect(110, 180, 270, 195, Material::Ice);
                self.fill_rect(530, 180, 690, 195, Material::Ice);
                self.fill_rect(270, 182, 530, 195, Material::Ice);

                vec![
                    (600.0, 1060.0),
                    (2600.0, 1060.0),
                    (760.0, 660.0),
                    (2440.0, 660.0),
                ]
            }
            Biome::ObsidianPrismSanctum => {
                // Symmetric obsidian-metal hall with vertical conductive Metal columns, suspended decks, and side abyss slits.
                self.fill_rect(55, 348, 745, 362, Material::Stone);
                self.fill_rect(65, 362, 735, 380, Material::Bedrock);

                // Outer obsidian walls with lower side slits ([290..348] open to flanks) & bedrock ceiling anchors
                self.fill_rect(65, 100, 80, 118, Material::Bedrock);
                self.fill_rect(720, 100, 735, 118, Material::Bedrock);
                self.fill_rect(65, 118, 85, 290, Material::Stone);
                self.fill_rect(715, 118, 735, 290, Material::Stone);
                // Vaulted ceiling with reflective Metal inlay
                self.fill_rect(80, 100, 720, 118, Material::Stone);
                self.fill_rect(260, 118, 540, 126, Material::Metal);

                // Vertical conductive Metal prism columns (symmetric pairs)
                self.fill_rect(210, 190, 224, 348, Material::Metal);
                self.fill_rect(576, 190, 590, 348, Material::Metal);
                self.fill_rect(325, 198, 339, 348, Material::Metal);
                self.fill_rect(461, 198, 475, 348, Material::Metal);

                // Suspended stone/metal side decks
                self.fill_rect(120, 255, 280, 268, Material::Stone);
                self.fill_rect(155, 268, 245, 274, Material::Metal);
                self.fill_rect(520, 255, 680, 268, Material::Stone);
                self.fill_rect(555, 268, 645, 274, Material::Metal);

                // Central high metal-stone prism bridge & lower sanctum altar
                self.fill_rect(310, 185, 490, 198, Material::Metal);
                self.fill_rect(340, 178, 460, 185, Material::Stone);
                self.fill_rect(365, 285, 435, 298, Material::Metal);
                self.fill_rect(392, 298, 408, 348, Material::Stone);

                vec![
                    (760.0, 960.0),
                    (2440.0, 960.0),
                    (1120.0, 1320.0),
                    (2080.0, 1320.0),
                ]
            }
        };
        self.playable_max_y = if matches!(biome, Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel) {
            WORLD_H - 120.0
        } else {
            let mut floor_gy: Option<usize> = None;
            for gy in 200..GRID_H {
                let row = gy * GRID_W;
                let mut bedrock_cnt = 0usize;
                for gx in 100..700 {
                    if self.cells[row + gx] == Material::Bedrock {
                        bedrock_cnt += 1;
                    }
                }
                if bedrock_cnt >= 200 {
                    floor_gy = Some(gy);
                    break;
                }
            }
            match floor_gy {
                Some(gy) => (gy as f32) * CELL_SIZE - 16.0,
                None => WORLD_H - 120.0,
            }
        };
        self.structure_dirty = false;
        self.global_cache_dirty = true;
        self.refresh_global_cache();
        self.recompute_all_col_max_solid_gy();
        spawns
    }

    /// Accelerated corrosion specifically when Acid contacts Material::Metal (v4.0.0).
    /// Returns true if any Metal cell was corroded.
    pub fn corrode_metal_area(&mut self, wx: f32, wy: f32, radius: f32) -> bool {
        let cx = (wx / CELL_SIZE) as i32;
        let cy = (wy / CELL_SIZE) as i32;
        let r = (radius / CELL_SIZE).ceil() as i32;
        let r2 = r * r;
        let mut hit_metal = false;
        for dy in -r..=r {
            let gy = cy + dy;
            if gy < 0 || gy >= GRID_H as i32 { continue; }
            let row = (gy as usize) * GRID_W;
            for dx in -r..=r {
                if dx * dx + dy * dy > r2 { continue; }
                let gx = cx + dx;
                if gx < 0 || gx >= GRID_W as i32 { continue; }
                let idx = row + (gx as usize);
                if self.cells[idx] == Material::Metal {
                    hit_metal = true;
                    let dmg = 26u8;
                    if self.hp[idx] <= dmg {
                        self.cells[idx] = Material::CorrodedStone;
                        self.hp[idx] = Material::CorrodedStone.base_hp();
                    } else {
                        self.hp[idx] -= dmg;
                    }
                    self.mark_dirty(gx as usize, gy as usize);
                }
            }
        }
        if hit_metal {
            self.visual_dirty = true;
            self.structure_dirty = true;
            self.global_cache_dirty = true;
        }
        hit_metal
    }

    /// Burns/clears Material::Briar cells within world radius and returns how many cells burned.
    pub fn burn_briar_in_radius(&mut self, wx: f32, wy: f32, radius: f32) -> usize {
        let cx = (wx / CELL_SIZE) as i32;
        let cy = (wy / CELL_SIZE) as i32;
        let r = (radius / CELL_SIZE).ceil() as i32;
        let r2 = r * r;
        let mut burned = 0usize;
        for dy in -r..=r {
            let gy = cy + dy;
            if gy < 0 || gy >= GRID_H as i32 { continue; }
            let row = (gy as usize) * GRID_W;
            for dx in -r..=r {
                if dx * dx + dy * dy > r2 { continue; }
                let gx = cx + dx;
                if gx < 0 || gx >= GRID_W as i32 { continue; }
                let idx = row + (gx as usize);
                if self.cells[idx] == Material::Briar {
                    self.cells[idx] = Material::Empty;
                    self.hp[idx] = 0;
                    self.mark_dirty(gx as usize, gy as usize);
                    burned += 1;
                }
            }
        }
        if burned > 0 {
            self.visual_dirty = true;
            self.structure_dirty = true;
            self.global_cache_dirty = true;
            let gx0 = (cx - r).max(0) as usize;
            let gx1 = (cx + r).min(GRID_W as i32 - 1) as usize;
            if gx0 <= gx1 {
                self.resync_cols_if_cleared(gx0, gx1);
            }
        }
        burned
    }
}

impl Default for TerrainGrid {
    fn default() -> Self {
        Self::new()
    }
}
