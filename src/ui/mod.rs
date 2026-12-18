use crate::rl::{
    build_spatial_observation_into, format_sim_time, format_sim_time_long, local_idx,
    CheckpointKind, CheckpointMeta, CurriculumOverride, FighterController,
    LeagueManager, LiveTournament, ModelSnapshot, SenseiTier, SpatialObservation, TrainMode,
    LOCAL_H, LOCAL_W, OPP_BASE, PROJ_BASE,
};
use std::path::PathBuf;
use crate::runes::{Rune, RuneCategory, WeaveType};
use crate::sim::{
    ArenaMode, Biome, Material, ParticleKind, SimState, TimeOfDay, VisualEvent, Weather, GRID_H,
    GRID_W, WORLD_H, WORLD_W,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimSpeed {
    Pause,
    Quarter,
    Half,
    Normal,
    Double,
    FiveX,
    TurboTrain,
}

impl SimSpeed {
    pub const fn label(self) -> &'static str {
        match self {
            SimSpeed::Pause => "Pause",
            SimSpeed::Quarter => "0.25x",
            SimSpeed::Half => "0.5x",
            SimSpeed::Normal => "1x",
            SimSpeed::Double => "2x",
            SimSpeed::FiveX => "5x",
            SimSpeed::TurboTrain => "TURBO TRAIN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTab {
    Arena,
    LeagueTournament,
    Grimoire,
    Models,
    Analytics,
}

#[derive(Debug, Clone)]
pub struct ComboRecord {
    pub author: String,
    pub author_color: [f32; 3],
    pub formula_key: String,
    pub runes: Vec<Rune>,
    pub max_damage: f32,
    pub uses: u32,
}

#[derive(Clone, Debug)]
pub struct FloatingNumber {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub text: String,
    pub color: [f32; 3],
    pub scale: f32,
    pub life: f32,
    pub max_life: f32,
}

pub struct UiState {
    pub tab: UiTab,
    pub speed: SimSpeed,
    pub step_one_frame_req: bool,
    pub round_summary_dismissed: bool,
    pub turbo_live_preview: bool,
    pub turbo_steps_per_sec: f64,
    pub auto_camera: bool,
    pub reset_cam_req: bool,
    pub follow_mage: Option<usize>,
    pub minimap_jump: Option<(f32, f32)>,
    pub reset_requested: bool,
    pub selected_biome: Biome,
    pub selected_mode: ArenaMode,
    pub draft_mode: bool,
    pub run_training_gen: bool,
    pub run_sensei_warmup: bool,
    pub quick_sensei_tier: SenseiTier,
    pub selected_drill: Option<(crate::sim::DrillKind, u8)>,
    pub boss3v1_sensei_is_boss: bool,
    pub continue_train_req: bool,
    pub start_fresh_train_req: bool,
    pub diversify_clones_req: bool,
    pub status_msg: String,
    pub p1_pending_rune_act: Option<u8>,
    pub p1_rune_cat_tab: usize,
    // Models & Train (v2.0.1)
    pub loaded_models: Vec<ModelSnapshot>,
    pub checkpoint_metas: Vec<CheckpointMeta>,
    pub fighter_controllers: [FighterController; 4],
    pub save_model_name: String,
    pub save_model_desc: String,
    pub save_agent_idx: usize,
    pub manual_load_path: String,
    pub reset_optimizer_on_load: bool,
    pub auto_save_enabled: bool,
    pub auto_save_every: u64,
    pub resume_banner_meta: Option<CheckpointMeta>,
    pub toast_msg: String,
    pub toast_timer: f32,
    pub refresh_models_req: bool,
    pub save_snapshot_req: bool,
    pub save_league_req: bool,
    pub load_dialog_req: bool,
    pub load_manual_req: bool,
    pub resume_checkpoint_req: Option<PathBuf>,
    pub assign_checkpoint_req: Option<(PathBuf, usize)>,
    pub delete_checkpoint_req: Option<PathBuf>,
    pub rename_target_path: Option<PathBuf>,
    pub rename_input: String,
    pub rename_confirm_req: Option<(PathBuf, String)>,
    pub eval_checkpoint_req: Option<PathBuf>,
    pub last_eval_summary: String,
    // Live Sequential Tournament
    pub tournament: Option<LiveTournament>,
    pub start_live_tournament_req: bool,
    pub skip_tournament_match_req: bool,
    pub next_tournament_match_req: bool,
    pub sim_rest_tournament_req: bool,
    pub tournament_bo3: bool,
    pub tournament_rotate_all_biomes: bool,
    pub tourney_score_a: u8,
    pub tourney_score_b: u8,
    pub tourney_round: u8,
    pub show_ai_vision: bool,
    pub fx_shake_enabled: bool,
    pub cinema_fx_enabled: bool,
    pub lights_enabled: bool,
    pub combat_numbers: Vec<FloatingNumber>,
    pub sfx_muted: bool,
    pub sfx_volume: f32,
    pub grimoire_cat_filter: Option<RuneCategory>,
    pub grimoire_search: String,
    pub session_agent_rune_counts: [[u32; Rune::COUNT]; 4],
    pub hall_of_combos: Vec<ComboRecord>,
    pub theme_applied: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            tab: UiTab::Arena,
            speed: SimSpeed::Normal,
            step_one_frame_req: false,
            round_summary_dismissed: false,
            turbo_live_preview: true,
            turbo_steps_per_sec: 0.0,
            auto_camera: true,
            reset_cam_req: false,
            follow_mage: None,
            minimap_jump: None,
            reset_requested: false,
            selected_biome: Biome::GrandMageSpire,
            selected_mode: ArenaMode::Duel1v1, // Default startup mode: 1v1 Duel!
            draft_mode: false,
            run_training_gen: false,
            run_sensei_warmup: false,
            quick_sensei_tier: SenseiTier::T10Sovereign,
            selected_drill: None,
            boss3v1_sensei_is_boss: false,
            continue_train_req: false,
            start_fresh_train_req: false,
            diversify_clones_req: false,
            status_msg: String::new(),
            p1_pending_rune_act: None,
            p1_rune_cat_tab: 0,
            loaded_models: Vec::new(),
            checkpoint_metas: Vec::new(),
            fighter_controllers: [
                FighterController::SenseiScript,
                FighterController::SenseiScript,
                FighterController::NeuralNet(2),
                FighterController::NeuralNet(3),
            ],
            save_model_name: String::new(),
            save_model_desc: "Live 88-rune mage".to_string(),
            save_agent_idx: 0,
            manual_load_path: String::new(),
            reset_optimizer_on_load: false,
            auto_save_enabled: true,
            auto_save_every: 10,
            resume_banner_meta: None,
            toast_msg: String::new(),
            toast_timer: 0.0,
            refresh_models_req: true,
            save_snapshot_req: false,
            save_league_req: false,
            load_dialog_req: false,
            load_manual_req: false,
            resume_checkpoint_req: None,
            assign_checkpoint_req: None,
            delete_checkpoint_req: None,
            rename_target_path: None,
            rename_input: String::new(),
            rename_confirm_req: None,
            eval_checkpoint_req: None,
            last_eval_summary: String::new(),
            tournament: None,
            start_live_tournament_req: false,
            skip_tournament_match_req: false,
            next_tournament_match_req: false,
            sim_rest_tournament_req: false,
            tournament_bo3: true,
            tournament_rotate_all_biomes: true,
            tourney_score_a: 0,
            tourney_score_b: 0,
            tourney_round: 1,
            show_ai_vision: false,
            fx_shake_enabled: true,
            cinema_fx_enabled: true,
            lights_enabled: true,
            combat_numbers: Vec::with_capacity(48),
            sfx_muted: false,
            sfx_volume: 0.60,
            grimoire_cat_filter: None,
            grimoire_search: String::new(),
            session_agent_rune_counts: [[0; Rune::COUNT]; 4],
            hall_of_combos: Vec::new(),
            theme_applied: false,
        }
    }
}

fn mode_name(m: ArenaMode) -> &'static str {
    match m {
        ArenaMode::Duel1v1 => "1v1 Duel",
        ArenaMode::Ffa4 => "4-Mage FFA",
        ArenaMode::Team2v2 => "2v2 Team",
        ArenaMode::Tournament => "Tournament Bracket",
        ArenaMode::Sandbox => "Sandbox",
        ArenaMode::SenseiDojo => "Sensei Dojo",
        ArenaMode::PlayP1 => "Play P1",
        ArenaMode::Boss3v1 => "3v1 Boss",
    }
}


fn apply_dark_arcane_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    let bg_deep = egui::Color32::from_rgb(14, 16, 24);      // #0E1018
    let bg_panel = egui::Color32::from_rgb(21, 24, 36);     // #151824
    let bg_widget = egui::Color32::from_rgb(28, 32, 48);
    let bg_hover = egui::Color32::from_rgb(40, 44, 68);
    let accent = egui::Color32::from_rgb(124, 92, 255);     // #7C5CFF
    let border_soft = egui::Color32::from_rgba_unmultiplied(124, 92, 255, 68);

    visuals.panel_fill = bg_panel;
    visuals.window_fill = bg_deep;
    visuals.extreme_bg_color = bg_deep;
    visuals.faint_bg_color = bg_widget;
    visuals.window_rounding = egui::Rounding::same(6.0);
    visuals.window_stroke = egui::Stroke::new(1.0_f32, border_soft);
    visuals.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(124, 92, 255, 95);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, accent);

    visuals.widgets.noninteractive.bg_fill = bg_panel;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(124, 92, 255, 42));
    visuals.widgets.noninteractive.rounding = egui::Rounding::same(4.0);
    visuals.widgets.inactive.bg_fill = bg_widget;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(124, 92, 255, 48));
    visuals.widgets.inactive.rounding = egui::Rounding::same(4.0);
    visuals.widgets.hovered.bg_fill = bg_hover;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, accent);
    visuals.widgets.hovered.rounding = egui::Rounding::same(4.0);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(56, 48, 102);
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.2_f32, accent);
    visuals.widgets.active.rounding = egui::Rounding::same(4.0);
    ctx.set_visuals(visuals);
}

fn rune_cat_border(cat: RuneCategory) -> egui::Color32 {
    match cat {
        RuneCategory::Delivery => egui::Color32::from_rgb(90, 175, 255),
        RuneCategory::Trigger => egui::Color32::from_rgb(240, 180, 75),
        RuneCategory::Modifier => egui::Color32::from_rgb(175, 130, 255),
        RuneCategory::Elemental => egui::Color32::from_rgb(255, 125, 70),
        RuneCategory::Arcane => egui::Color32::from_rgb(115, 240, 180),
        RuneCategory::Manipulation => egui::Color32::from_rgb(75, 235, 245),
    }
}

fn beveled_oct_points(rect: egui::Rect, chamfer: f32) -> Vec<egui::Pos2> {
    let c = chamfer.min(rect.width() * 0.25).min(rect.height() * 0.42);
    vec![
        egui::pos2(rect.left() + c, rect.top()),
        egui::pos2(rect.right() - c, rect.top()),
        egui::pos2(rect.right(), rect.top() + c),
        egui::pos2(rect.right(), rect.bottom() - c),
        egui::pos2(rect.right() - c, rect.bottom()),
        egui::pos2(rect.left() + c, rect.bottom()),
        egui::pos2(rect.left(), rect.bottom() - c),
        egui::pos2(rect.left(), rect.top() + c),
    ]
}

fn draw_runic_glyph(
    painter: &egui::Painter,
    center: egui::Pos2,
    r: Rune,
    color: egui::Color32,
    mythic: bool,
) {
    let cx = center.x;
    let cy = center.y;
    let h = 5.4_f32;
    let glow_col = egui::Color32::from_rgba_unmultiplied(
        color.r(),
        color.g(),
        color.b(),
        if mythic { 96 } else { 62 },
    );
    let core_col = if mythic {
        egui::Color32::from_rgb(
            color.r().saturating_add(36),
            color.g().saturating_add(32),
            color.b().saturating_add(24),
        )
    } else {
        color
    };

    for pass in 0..2 {
        let stroke = if pass == 0 {
            egui::Stroke::new(if mythic { 2.7_f32 } else { 2.2_f32 }, glow_col)
        } else {
            egui::Stroke::new(if mythic { 1.3_f32 } else { 1.15_f32 }, core_col)
        };
        let seg = |x0: f32, y0: f32, x1: f32, y1: f32| {
            painter.line_segment([egui::pos2(cx + x0, cy + y0), egui::pos2(cx + x1, cy + y1)], stroke);
        };

        match r {
            Rune::Fire => {
                // Upward carved flame rune + inner spark stave
                seg(0.0, -h, h * 0.72, h * 0.35);
                seg(h * 0.72, h * 0.35, 0.0, h * 0.92);
                seg(0.0, h * 0.92, -h * 0.72, h * 0.35);
                seg(-h * 0.72, h * 0.35, 0.0, -h);
                seg(0.0, -h * 0.25, 0.0, h * 0.65);
            }
            Rune::Ice | Rune::FrostSpike => {
                // 6-ray crystalline snowflake rune
                seg(0.0, -h, 0.0, h);
                seg(-h * 0.86, -h * 0.5, h * 0.86, h * 0.5);
                seg(-h * 0.86, h * 0.5, h * 0.86, -h * 0.5);
            }
            Rune::Lightning => {
                // Sharp zigzag thunderbolt rune
                seg(h * 0.35, -h, -h * 0.45, -h * 0.05);
                seg(-h * 0.45, -h * 0.05, h * 0.42, h * 0.05);
                seg(h * 0.42, h * 0.05, -h * 0.38, h);
            }
            Rune::Water | Rune::Maelstrom => {
                // Double wave / vortex rune
                seg(-h * 0.85, -h * 0.25, -h * 0.28, -h * 0.68);
                seg(-h * 0.28, -h * 0.68, h * 0.28, -h * 0.05);
                seg(h * 0.28, -h * 0.05, h * 0.85, -h * 0.45);
                seg(-h * 0.85, h * 0.45, -h * 0.28, h * 0.05);
                seg(-h * 0.28, h * 0.05, h * 0.28, h * 0.68);
                seg(h * 0.28, h * 0.68, h * 0.85, h * 0.25);
            }
            Rune::Oil | Rune::Acid | Rune::Smoke => {
                // Alchemical droplet + inner ring
                seg(0.0, -h, h * 0.72, h * 0.25);
                seg(0.0, -h, -h * 0.72, h * 0.25);
                painter.circle_stroke(egui::pos2(cx, cy + h * 0.28), h * 0.55, stroke);
            }
            Rune::BlackHole | Rune::GravityWell => {
                // Singularity concentric ring + event horizon slash
                painter.circle_stroke(center, h * 0.78, stroke);
                painter.circle_stroke(center, h * 0.30, stroke);
                seg(-h * 0.92, h * 0.55, h * 0.92, -h * 0.55);
            }
            Rune::WorldSlash => {
                // Dimensional diagonal cleave + twin crescent ticks
                seg(-h * 0.92, h * 0.88, h * 0.92, -h * 0.88);
                seg(-h * 0.65, -h * 0.15, -h * 0.12, -h * 0.68);
                seg(h * 0.12, h * 0.68, h * 0.65, h * 0.15);
            }
            Rune::Earth | Rune::Quake | Rune::Shatter => {
                // Carved mountain chevron + bedrock base
                seg(-h * 0.88, h * 0.72, 0.0, -h * 0.82);
                seg(0.0, -h * 0.82, h * 0.88, h * 0.72);
                seg(-h * 0.88, h * 0.72, h * 0.88, h * 0.72);
                seg(0.0, -h * 0.15, 0.0, h * 0.72);
            }
            Rune::Wind | Rune::ForcePush => {
                // Sweeping gale staves + directional tip
                seg(-h * 0.88, -h * 0.38, h * 0.75, -h * 0.38);
                seg(-h * 0.62, h * 0.12, h * 0.88, h * 0.12);
                seg(-h * 0.85, h * 0.62, h * 0.45, h * 0.62);
                seg(h * 0.42, -h * 0.72, h * 0.78, -h * 0.38);
            }
            Rune::Portal | Rune::Warp | Rune::Swap => {
                // Twin portal gate rings + vertical rift
                painter.circle_stroke(egui::pos2(cx - h * 0.34, cy), h * 0.52, stroke);
                painter.circle_stroke(egui::pos2(cx + h * 0.34, cy), h * 0.52, stroke);
                seg(0.0, -h * 0.82, 0.0, h * 0.82);
            }
            Rune::Rewind | Rune::ChronoHaste | Rune::Stasis => {
                // Geometric temporal hourglass
                seg(-h * 0.72, -h * 0.88, h * 0.72, -h * 0.88);
                seg(-h * 0.72, h * 0.88, h * 0.72, h * 0.88);
                seg(-h * 0.68, -h * 0.88, h * 0.68, h * 0.88);
                seg(h * 0.68, -h * 0.88, -h * 0.68, h * 0.88);
            }
            Rune::Domain | Rune::Obelisk | Rune::Golem => {
                // Arcane hex / monolith sigil
                let pts = [
                    egui::pos2(cx, cy - h * 0.92),
                    egui::pos2(cx + h * 0.80, cy - h * 0.45),
                    egui::pos2(cx + h * 0.80, cy + h * 0.45),
                    egui::pos2(cx, cy + h * 0.92),
                    egui::pos2(cx - h * 0.80, cy + h * 0.45),
                    egui::pos2(cx - h * 0.80, cy - h * 0.45),
                ];
                painter.add(egui::Shape::closed_line(pts.to_vec(), stroke));
                seg(0.0, -h * 0.52, 0.0, h * 0.52);
            }
            _ => match r.category() {
                RuneCategory::Delivery => {
                    // Spear / arrow rune
                    seg(0.0, -h * 0.92, 0.0, h * 0.92);
                    seg(0.0, -h * 0.92, -h * 0.68, -h * 0.15);
                    seg(0.0, -h * 0.92, h * 0.68, -h * 0.15);
                    seg(-h * 0.42, h * 0.58, h * 0.42, h * 0.58);
                }
                RuneCategory::Trigger => {
                    // Linked hourglass / chain diamond
                    seg(0.0, -h * 0.92, h * 0.65, -h * 0.28);
                    seg(h * 0.65, -h * 0.28, -h * 0.65, h * 0.28);
                    seg(-h * 0.65, h * 0.28, 0.0, h * 0.92);
                    seg(0.0, h * 0.92, h * 0.65, h * 0.28);
                    seg(-h * 0.65, -h * 0.28, 0.0, -h * 0.92);
                }
                RuneCategory::Modifier => {
                    // Faceted crystal prism
                    let pts = [
                        egui::pos2(cx, cy - h * 0.94),
                        egui::pos2(cx + h * 0.74, cy),
                        egui::pos2(cx, cy + h * 0.94),
                        egui::pos2(cx - h * 0.74, cy),
                    ];
                    painter.add(egui::Shape::closed_line(pts.to_vec(), stroke));
                    seg(0.0, -h * 0.94, 0.0, h * 0.94);
                }
                RuneCategory::Elemental => {
                    // Elemental diamond + central stave
                    let pts = [
                        egui::pos2(cx, cy - h * 0.88),
                        egui::pos2(cx + h * 0.82, cy),
                        egui::pos2(cx, cy + h * 0.88),
                        egui::pos2(cx - h * 0.82, cy),
                    ];
                    painter.add(egui::Shape::closed_line(pts.to_vec(), stroke));
                    seg(-h * 0.42, 0.0, h * 0.42, 0.0);
                }
                RuneCategory::Arcane => {
                    // Arcane eye / 4-point star
                    painter.circle_stroke(center, h * 0.72, stroke);
                    seg(0.0, -h * 0.95, 0.0, h * 0.95);
                    seg(-h * 0.95, 0.0, h * 0.95, 0.0);
                }
                RuneCategory::Manipulation => {
                    // Geometric cube / spiral sigil
                    let pts = [
                        egui::pos2(cx, cy - h * 0.88),
                        egui::pos2(cx + h * 0.78, cy - h * 0.42),
                        egui::pos2(cx + h * 0.78, cy + h * 0.44),
                        egui::pos2(cx, cy + h * 0.90),
                        egui::pos2(cx - h * 0.78, cy + h * 0.44),
                        egui::pos2(cx - h * 0.78, cy - h * 0.42),
                    ];
                    painter.add(egui::Shape::closed_line(pts.to_vec(), stroke));
                    seg(0.0, 0.0, 0.0, h * 0.90);
                    seg(0.0, 0.0, -h * 0.78, -h * 0.42);
                    seg(0.0, 0.0, h * 0.78, -h * 0.42);
                }
            },
        }
    }
}

fn resonance_tier_accent(tier: u8) -> egui::Color32 {
    match tier {
        2 => egui::Color32::from_rgb(80, 185, 255),   // Sapphire (Empowered ×2)
        3 => egui::Color32::from_rgb(198, 108, 255),  // Amethyst (Awakened ×3)
        4.. => egui::Color32::from_rgb(255, 212, 78), // Ascended Gold (×4)
        _ => egui::Color32::from_rgb(160, 160, 180),
    }
}

fn measure_runic_chip_width(ui: &egui::Ui, r: Rune, tier: u8) -> f32 {
    let font_id = egui::FontId::proportional(10.5);
    let text_w = ui.fonts(|f| f.layout_no_wrap(r.name().to_owned(), font_id, egui::Color32::WHITE).size().x);
    let badge_w = if tier >= 2 { 19.0 } else { 0.0 };
    6.0 + 13.0 + 4.5 + text_w + badge_w + 7.5
}

fn draw_runic_chip(ui: &mut egui::Ui, r: Rune, tier: u8, is_latest: bool, pulse_t: f32) -> egui::Response {
    let tier = tier.clamp(1, crate::runes::MAX_RESONANCE_TIER);
    let mythic = r.is_mythic();
    let rc = r.color();
    let rune_col = egui::Color32::from_rgb(
        (rc[0] * 255.0) as u8,
        (rc[1] * 255.0) as u8,
        (rc[2] * 255.0) as u8,
    );
    let cat_col = rune_cat_border(r.category());
    let font_id = egui::FontId::proportional(10.5);
    let text_col = if tier >= 4 {
        egui::Color32::from_rgb(255, 244, 200)
    } else if mythic {
        egui::Color32::from_rgb(252, 236, 192)
    } else {
        rune_col
    };
    let galley = ui.fonts(|f| f.layout_no_wrap(r.name().to_owned(), font_id, text_col));
    let badge_w = if tier >= 2 { 19.0 } else { 0.0 };
    let chip_w = (6.0 + 13.0 + 4.5 + galley.size().x + badge_w + 7.5).ceil();
    let chip_h = 21.0_f32;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(chip_w, chip_h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let hovered = resp.hovered();
        let pulse = if is_latest {
            0.5 + 0.5 * (pulse_t * 6.5).sin()
        } else {
            0.0
        };

        let outer_accent = if tier >= 2 {
            resonance_tier_accent(tier)
        } else if mythic {
            egui::Color32::from_rgb(176, 96, 255)
        } else {
            cat_col
        };
        let inner_accent = if tier >= 2 {
            resonance_tier_accent(tier)
        } else if mythic {
            egui::Color32::from_rgb(246, 202, 92)
        } else {
            egui::Color32::from_rgba_unmultiplied(
                ((cat_col.r() as u16 + rune_col.r() as u16) / 2) as u8,
                ((cat_col.g() as u16 + rune_col.g() as u16) / 2) as u8,
                ((cat_col.b() as u16 + rune_col.b() as u16) / 2) as u8,
                215,
            )
        };

        // 1. Soft outer neon aura (intensified on latest woven rune or hover)
        let halo_alpha = (if mythic { 92.0 } else { 58.0 }
            + if is_latest { 78.0 * pulse } else { 0.0 }
            + if hovered { 45.0 } else { 0.0 })
            .min(220.0) as u8;
        let halo_col = egui::Color32::from_rgba_unmultiplied(
            outer_accent.r(),
            outer_accent.g(),
            outer_accent.b(),
            halo_alpha,
        );
        let halo_pts = beveled_oct_points(rect.expand(if is_latest { 1.4 } else { 0.9 }), 4.6);
        painter.add(egui::Shape::closed_line(
            halo_pts,
            egui::Stroke::new(if is_latest { 2.4_f32 } else { 1.9_f32 }, halo_col),
        ));

        // 2. Dark obsidian-purple beveled rune tablet body
        let fill_col = match (mythic, hovered) {
            (true, true) => egui::Color32::from_rgb(42, 28, 68),
            (true, false) => egui::Color32::from_rgb(28, 19, 48),
            (false, true) => egui::Color32::from_rgb(31, 26, 52),
            (false, false) => egui::Color32::from_rgb(20, 17, 35),
        };
        let body_pts = beveled_oct_points(rect, 4.0);
        painter.add(egui::Shape::convex_polygon(
            body_pts.clone(),
            fill_col,
            egui::Stroke::new(if mythic { 1.2_f32 } else { 1.0_f32 }, outer_accent),
        ));

        // 3. Crisp inner engraved line (gold for Mythic, category/element for standard)
        let inner_pts = beveled_oct_points(rect.shrink(1.8), 2.8);
        painter.add(egui::Shape::closed_line(
            inner_pts,
            egui::Stroke::new(if mythic { 0.95_f32 } else { 0.75_f32 }, inner_accent),
        ));

        // 4. Subtle carved corner dots
        let dot_col = egui::Color32::from_rgba_unmultiplied(
            inner_accent.r(),
            inner_accent.g(),
            inner_accent.b(),
            if mythic { 210 } else { 145 },
        );
        for pt in [
            egui::pos2(rect.left() + 3.2, rect.top() + 3.2),
            egui::pos2(rect.right() - 3.2, rect.top() + 3.2),
            egui::pos2(rect.left() + 3.2, rect.bottom() - 3.2),
            egui::pos2(rect.right() - 3.2, rect.bottom() - 3.2),
        ] {
            painter.circle_filled(pt, 0.85, dot_col);
        }

        // 5. Procedural 13x13 vector runic glyph on the left
        let glyph_center = egui::pos2(rect.left() + 6.0 + 6.5, rect.center().y);
        draw_runic_glyph(painter, glyph_center, r, if mythic { inner_accent } else { rune_col }, mythic);

        // 6. Rune name label
        let text_pos = egui::pos2(
            rect.left() + 6.0 + 13.0 + 4.5,
            rect.center().y - galley.size().y * 0.5,
        );
        let name_end_x = text_pos.x + galley.size().x;
        painter.galley(text_pos, galley, text_col);

        // 7. Resonance tier badge (×2 / ×3 / ×4)
        if tier >= 2 {
            let badge_col = resonance_tier_accent(tier);
            let badge_str = format!("×{}", tier);
            let b_galley = ui.fonts(|f| {
                f.layout_no_wrap(badge_str, egui::FontId::proportional(9.5), egui::Color32::from_rgb(18, 14, 28))
            });
            let brect = egui::Rect::from_center_size(
                egui::pos2(name_end_x + 11.0, rect.center().y),
                egui::vec2(16.0, 13.5),
            );
            painter.rect_filled(brect, 3.0, badge_col);
            painter.galley(
                egui::pos2(brect.center().x - b_galley.size().x * 0.5, brect.center().y - b_galley.size().y * 0.5),
                b_galley,
                egui::Color32::from_rgb(18, 14, 28),
            );
        }
    }

    let meta = r.meta();
    let (cat_lbl, _) = rune_cat_badge(r.category());
    let mythic_tag = if mythic { " · MYTHIC" } else { "" };
    let res_tag = if tier >= 2 {
        format!(" · {} ×{}", crate::runes::resonance_tier_name(tier), tier)
    } else {
        String::new()
    };
    let cd_part = if meta.cooldown != "-" {
        format!(" · CD {}", meta.cooldown)
    } else {
        String::new()
    };
    resp.on_hover_text(format!(
        "{} [{}]{}{} · MP {:.0}{}\n{}\nSynergy: {}\nResonance: {}",
        r.name(),
        cat_lbl,
        mythic_tag,
        res_tag,
        r.base_mana() * (tier as f32),
        cd_part,
        meta.description,
        meta.synergy,
        r.resonance_desc()
    ))
}

fn draw_runic_chain(
    ui: &mut egui::Ui,
    runes: &[Rune],
    max_width: f32,
    highlight_last: bool,
    show_connectors: bool,
) {
    if runes.is_empty() {
        return;
    }
    let pulse_t = ui.ctx().input(|i| i.time) as f32;
    let avail_w = max_width.max(80.0);
    let gap_x = 3.0_f32;
    let conn_w = if show_connectors { 7.0_f32 } else { 0.0 };

    // Collapse consecutive identical runes into Resonance chips (×2 / ×3 / ×4)!
    let collapsed = crate::runes::collapse_consecutive_runes(runes);
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut cur_row: Vec<usize> = Vec::new();
    let mut cur_w = 0.0_f32;
    for (idx, &(r, tier)) in collapsed.iter().enumerate() {
        let cw = measure_runic_chip_width(ui, r, tier);
        let extra = if cur_row.is_empty() {
            cw
        } else {
            gap_x + conn_w + (if show_connectors { gap_x } else { 0.0 }) + cw
        };
        if !cur_row.is_empty() && cur_w + extra > avail_w {
            rows.push(cur_row);
            cur_row = vec![idx];
            cur_w = cw;
        } else {
            cur_row.push(idx);
            cur_w += extra;
        }
    }
    if !cur_row.is_empty() {
        rows.push(cur_row);
    }

    let last_idx = collapsed.len().saturating_sub(1);
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        for row in rows {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap_x;
                for (pos, &idx) in row.iter().enumerate() {
                    if show_connectors && pos > 0 {
                        let (crect, _) = ui.allocate_exact_size(egui::vec2(conn_w, 21.0), egui::Sense::hover());
                        let p = ui.painter();
                        let cc = crect.center();
                        let col = egui::Color32::from_rgba_unmultiplied(168, 148, 224, 170);
                        p.line_segment(
                            [egui::pos2(cc.x - 1.8, cc.y - 2.8), egui::pos2(cc.x + 1.8, cc.y)],
                            egui::Stroke::new(1.1_f32, col),
                        );
                        p.line_segment(
                            [egui::pos2(cc.x + 1.8, cc.y), egui::pos2(cc.x - 1.8, cc.y + 2.8)],
                            egui::Stroke::new(1.1_f32, col),
                        );
                    }
                    let is_latest = highlight_last && idx == last_idx;
                    let (r, tier) = collapsed[idx];
                    draw_runic_chip(ui, r, tier, is_latest, pulse_t);
                }
            });
        }
    });
}

fn draw_floating_combat_popups(
    ctx: &egui::Context,
    sim: &SimState,
    combat_numbers: &[FloatingNumber],
    cam_rect_world: [f32; 4],
) {
    if sim.visual_events.is_empty() && combat_numbers.is_empty() {
        return;
    }
    let screen_rect = ctx.screen_rect();
    if screen_rect.width() <= 1.0 || screen_rect.height() <= 1.0 {
        return;
    }
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("combat_popups"),
    ));
    let [cx0, cy0, cw, ch] = cam_rect_world;
    if cw <= 1.0 || ch <= 1.0 {
        return;
    }
    for ev in &sim.visual_events {
        if let VisualEvent::Popup { text, x, y, color, scale, life, max_life } = ev {
            let nx = (*x - cx0) / cw;
            let ny = (*y - cy0) / ch;
            if !(-0.05..=1.05).contains(&nx) || !(-0.05..=1.05).contains(&ny) {
                continue;
            }
            let sx = screen_rect.left() + nx * screen_rect.width();
            let sy = screen_rect.top() + ny * screen_rect.height();
            let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
            let alpha = (frac * 1.4).clamp(0.0, 1.0);
            let a_u8 = (alpha * 255.0) as u8;
            let font = egui::FontId::proportional((15.0 * scale).clamp(12.0, 24.0));
            let col = egui::Color32::from_rgba_unmultiplied(
                (color[0] * 255.0) as u8,
                (color[1] * 255.0) as u8,
                (color[2] * 255.0) as u8,
                a_u8,
            );
            let shadow = egui::Color32::from_rgba_unmultiplied(8, 10, 16, (alpha * 210.0) as u8);
            painter.text(
                egui::pos2(sx + 1.5, sy + 1.5),
                egui::Align2::CENTER_CENTER,
                text,
                font.clone(),
                shadow,
            );
            painter.text(
                egui::pos2(sx, sy),
                egui::Align2::CENTER_CENTER,
                text,
                font,
                col,
            );
        }
    }
    // v4.6.0 Readable floating damage / heal / shield numbers (capped at 48, anti-overlap + 0.20s DoT aggregation)
    for num in combat_numbers {
        let nx = (num.x - cx0) / cw;
        let ny = (num.y - cy0) / ch;
        if !(-0.05..=1.05).contains(&nx) || !(-0.05..=1.05).contains(&ny) {
            continue;
        }
        let sx = screen_rect.left() + nx * screen_rect.width();
        let sy = screen_rect.top() + ny * screen_rect.height();
        let frac = (num.life / num.max_life.max(0.01)).clamp(0.0, 1.0);
        let pop = if frac > 0.82 { 1.0 + (frac - 0.82) * 1.4 } else { 1.0 };
        let alpha = (frac * 1.65).clamp(0.0, 1.0);
        let a_u8 = (alpha * 255.0) as u8;
        let font = egui::FontId::proportional((15.5 * num.scale * pop).clamp(13.0, 26.0));
        let col = egui::Color32::from_rgba_unmultiplied(
            (num.color[0] * 255.0) as u8,
            (num.color[1] * 255.0) as u8,
            (num.color[2] * 255.0) as u8,
            a_u8,
        );
        let shadow = egui::Color32::from_rgba_unmultiplied(6, 8, 14, (alpha * 225.0) as u8);
        painter.text(
            egui::pos2(sx + 1.5, sy + 1.5),
            egui::Align2::CENTER_CENTER,
            &num.text,
            font.clone(),
            shadow,
        );
        painter.text(
            egui::pos2(sx, sy),
            egui::Align2::CENTER_CENTER,
            &num.text,
            font,
            col,
        );
    }
}


fn draw_sensei_world_labels(ctx: &egui::Context, sim: &SimState, cam_rect_world: [f32; 4]) {
    let screen_rect = ctx.screen_rect();
    if screen_rect.width() <= 1.0 || screen_rect.height() <= 1.0 {
        return;
    }
    let [cx0, cy0, cw, ch] = cam_rect_world;
    if cw <= 1.0 || ch <= 1.0 {
        return;
    }
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("sensei_world_labels"),
    ));
    for m in &sim.mages {
        if !m.alive {
            continue;
        }
        if sim.mode == ArenaMode::Boss3v1 && m.team == 0 {
            let nx = ((m.x + 42.0) - cx0) / cw;
            let ny = ((m.y - 47.0) - cy0) / ch;
            if (-0.05..=1.05).contains(&nx) && (-0.05..=1.05).contains(&ny) {
                let sx = screen_rect.left() + nx * screen_rect.width();
                let sy = screen_rect.top() + ny * screen_rect.height();
                let font = egui::FontId::proportional(12.5);
                let shadow = egui::Color32::from_rgba_unmultiplied(16, 4, 4, 235);
                let boss_col = egui::Color32::from_rgb(255, 208, 86);
                let pill = egui::Rect::from_center_size(egui::pos2(sx, sy), egui::vec2(30.0, 15.0));
                painter.rect_filled(pill, 4.0, egui::Color32::from_rgba_unmultiplied(120, 22, 28, 220));
                painter.rect_stroke(pill, 4.0, egui::Stroke::new(1.0_f32, boss_col));
                painter.text(egui::pos2(sx + 0.8, sy + 0.8), egui::Align2::CENTER_CENTER, "1v3", font.clone(), shadow);
                painter.text(egui::pos2(sx, sy), egui::Align2::CENTER_CENTER, "1v3", font, boss_col);
            }
        }
        if !m.is_sensei {
            continue;
        }
        let nx = (m.x - cx0) / cw;
        let ny = ((m.y - 66.0) - cy0) / ch;
        if !(-0.05..=1.05).contains(&nx) || !(-0.05..=1.05).contains(&ny) {
            continue;
        }
        let sx = screen_rect.left() + nx * screen_rect.width();
        let sy = screen_rect.top() + ny * screen_rect.height();
        let label = format!("SENSEI T{}", m.sensei_tier.clamp(1, 10));
        let font = egui::FontId::proportional(13.5);
        let gold = if m.sensei_tier >= 10 {
            egui::Color32::from_rgb(255, 244, 175)
        } else {
            egui::Color32::from_rgb(255, 214, 78)
        };
        let shadow = egui::Color32::from_rgba_unmultiplied(10, 8, 4, 225);
        painter.text(egui::pos2(sx + 1.2, sy + 1.2), egui::Align2::CENTER_CENTER, &label, font.clone(), shadow);
        painter.text(egui::pos2(sx, sy), egui::Align2::CENTER_CENTER, &label, font, gold);
    }
}

pub fn draw_ui(
    ctx: &egui::Context,
    sim: &mut SimState,
    league: &mut LeagueManager,
    ui_state: &mut UiState,
    cam_rect_world: [f32; 4], // [x0, y0, w, h]
    fps: f32,
) {
    if !ui_state.theme_applied {
        apply_dark_arcane_theme(ctx);
        ui_state.theme_applied = true;
    }
    if ui_state.tab == UiTab::Arena {
        draw_floating_combat_popups(ctx, sim, &ui_state.combat_numbers, cam_rect_world);
        draw_sensei_world_labels(ctx, sim, cam_rect_world);
    }

    // 1. Clean 2-Row Top Control Bar (zero clipping on 1280x720, 1366x768 & 1920x1080)
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        // ROW 1: Navigation tabs + always-visible Save/Load buttons + Active Trainer Badge
        ui.horizontal_wrapped(|ui| {
            ui.strong(egui::RichText::new("RuneForge v4.7.2").color(egui::Color32::from_rgb(235, 224, 255)));
            ui.separator();

            for (tab, label) in [
                (UiTab::Arena, "Arena"),
                (UiTab::LeagueTournament, "Tournament"),
                (UiTab::Grimoire, "Grimoire"),
                (UiTab::Analytics, "Analytics"),
                (UiTab::Models, "Models & Train"),
            ] {
                let selected = ui_state.tab == tab;
                let text = if tab == UiTab::Models {
                    egui::RichText::new(label).strong()
                } else {
                    egui::RichText::new(label)
                };
                if ui.selectable_label(selected, text).clicked() {
                    ui_state.tab = tab;
                }
            }

            ui.separator();
            if ui
                .button(egui::RichText::new("Save Model").color(egui::Color32::from_rgb(130, 235, 160)))
                .on_hover_text("Quick-save active top model & open Models & Train")
                .clicked()
            {
                ui_state.save_snapshot_req = true;
            }
            if ui
                .button(egui::RichText::new("Load Model").color(egui::Color32::from_rgb(135, 205, 255)))
                .on_hover_text("Open Models & Train to load or resume training")
                .clicked()
            {
                ui_state.tab = UiTab::Models;
                ui_state.refresh_models_req = true;
            }

            ui.separator();
            let active_badge = format!(
                "Active: {} · Gen {} · {:.1}k steps · Sim: {} · Tier T{} · MaxRunes {}",
                league.active_checkpoint_name,
                league.generation,
                league.total_env_steps as f64 / 1000.0,
                format_sim_time(league.total_sim_ticks),
                league.sensei_tier,
                league.curriculum_max_runes()
            );
            let badge_col = if league.generation == 0 && !league.sensei_pretrained {
                egui::Color32::from_rgb(240, 185, 90)
            } else {
                egui::Color32::from_rgb(100, 235, 150)
            };
            ui.colored_label(badge_col, active_badge);
        });

        ui.add_space(2.0);

        // ROW 2: Match controls, Time/Weather, Speeds, TURBO TRAIN, Sensei Warmup, Camera
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("mode_combo")
                .width(108.0)
                .selected_text(mode_name(ui_state.selected_mode))
                .show_ui(ui, |ui| {
                    for m in [
                        ArenaMode::Duel1v1,
                        ArenaMode::Team2v2,
                        ArenaMode::Ffa4,
                        ArenaMode::Boss3v1,
                        ArenaMode::PlayP1,
                        ArenaMode::Sandbox,
                        ArenaMode::Tournament,
                        ArenaMode::SenseiDojo,
                    ] {
                        if ui
                            .selectable_value(&mut ui_state.selected_mode, m, mode_name(m))
                            .clicked()
                        {
                            match m {
                                ArenaMode::PlayP1 | ArenaMode::Sandbox => {
                                    ui_state.fighter_controllers[0] = FighterController::HumanP1;
                                    ui_state.fighter_controllers[1] = FighterController::NeuralNet(1);
                                    ui_state.fighter_controllers[2] = FighterController::NeuralNet(2);
                                    ui_state.fighter_controllers[3] = FighterController::NeuralNet(3);
                                }
                                ArenaMode::Ffa4 | ArenaMode::Team2v2 => {
                                    ui_state.fighter_controllers = [
                                        FighterController::NeuralNet(0),
                                        FighterController::NeuralNet(1),
                                        FighterController::NeuralNet(2),
                                        FighterController::NeuralNet(3),
                                    ];
                                }
                                ArenaMode::Boss3v1 => {
                                    let top_idx = league.top_agent_index();
                                    let mut others = Vec::with_capacity(3);
                                    for ai in 0..league.agents.len() {
                                        if ai != top_idx {
                                            others.push(ai);
                                        }
                                    }
                                    ui_state.fighter_controllers = [
                                        FighterController::NeuralNet(top_idx),
                                        FighterController::NeuralNet(*others.get(0).unwrap_or(&0)),
                                        FighterController::NeuralNet(*others.get(1).unwrap_or(&1)),
                                        FighterController::NeuralNet(*others.get(2).unwrap_or(&2)),
                                    ];
                                }
                                ArenaMode::SenseiDojo => {
                                    let top_idx = league.top_agent_index();
                                    ui_state.fighter_controllers[0] = FighterController::NeuralNet(top_idx);
                                    ui_state.fighter_controllers[1] = FighterController::SenseiTier(ui_state.quick_sensei_tier);
                                }
                                _ => {}
                            }
                            ui_state.reset_requested = true;
                        }
                    }
                });

            // v4.3.0 Compact Arena-Draft toggle + active pool badge (GUI-only, 0% headless overhead)
            let draft_btn_txt = if ui_state.draft_mode {
                egui::RichText::new("Draft")
                    .strong()
                    .color(egui::Color32::from_rgb(255, 212, 110))
            } else {
                egui::RichText::new("Draft")
                    .color(egui::Color32::from_rgb(175, 185, 210))
            };
            if ui
                .selectable_label(ui_state.draft_mode, draft_btn_txt)
                .on_hover_text("Arena-Draft: symmetric random ~60% rune bans (32-36/88 legal runes per round)")
                .clicked()
            {
                ui_state.draft_mode = !ui_state.draft_mode;
                ui_state.reset_requested = true;
            }
            if sim.draft_mode {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 206, 98),
                    egui::RichText::new(format!("DRAFT {}/{}", sim.draft_active_count, Rune::COUNT)).strong(),
                );
            }
            ui.separator();

            // Quick mode buttons: 1v1 | 2v2 | FFA | 3v1
            for (lbl, qm) in [
                ("1v1", ArenaMode::Duel1v1),
                ("2v2", ArenaMode::Team2v2),
                ("FFA", ArenaMode::Ffa4),
                ("3v1", ArenaMode::Boss3v1),
            ] {
                let active = ui_state.selected_mode == qm;
                let txt = if qm == ArenaMode::Boss3v1 {
                    egui::RichText::new(lbl).strong().color(if active {
                        egui::Color32::from_rgb(255, 214, 92)
                    } else {
                        egui::Color32::from_rgb(240, 128, 108)
                    })
                } else {
                    egui::RichText::new(lbl)
                };
                if ui.selectable_label(active, txt).clicked() && !active {
                    ui_state.selected_mode = qm;
                    match qm {
                        ArenaMode::Ffa4 | ArenaMode::Team2v2 => {
                            ui_state.fighter_controllers = [
                                FighterController::NeuralNet(0),
                                FighterController::NeuralNet(1),
                                FighterController::NeuralNet(2),
                                FighterController::NeuralNet(3),
                            ];
                        }
                        ArenaMode::Boss3v1 => {
                            let top_idx = league.top_agent_index();
                            let mut others = Vec::with_capacity(3);
                            for ai in 0..league.agents.len() {
                                if ai != top_idx {
                                    others.push(ai);
                                }
                            }
                            ui_state.fighter_controllers = [
                                FighterController::NeuralNet(top_idx),
                                FighterController::NeuralNet(*others.get(0).unwrap_or(&0)),
                                FighterController::NeuralNet(*others.get(1).unwrap_or(&1)),
                                FighterController::NeuralNet(*others.get(2).unwrap_or(&2)),
                            ];
                        }
                        _ => {}
                    }
                    ui_state.reset_requested = true;
                }
            }

            egui::ComboBox::from_id_salt("biome_combo")
                .width(136.0)
                .selected_text(ui_state.selected_biome.name())
                .show_ui(ui, |ui| {
                    for b in Biome::ALL {
                        if ui
                            .selectable_value(&mut ui_state.selected_biome, b, b.name())
                            .clicked()
                        {
                            ui_state.reset_requested = true;
                        }
                    }
                });

            let tod_label = match sim.time_of_day {
                TimeOfDay::Day => "Day",
                TimeOfDay::Dusk => "Dusk",
                TimeOfDay::Night => "Night",
            };
            if ui.button(tod_label).on_hover_text("Cycle Time of Day").clicked() {
                sim.time_of_day = match sim.time_of_day {
                    TimeOfDay::Day => TimeOfDay::Dusk,
                    TimeOfDay::Dusk => TimeOfDay::Night,
                    TimeOfDay::Night => TimeOfDay::Day,
                };
            }
            let w_label = match sim.weather {
                Weather::Clear => "Clear",
                Weather::Rain => "Rain",
                Weather::Windstorm => "Wind",
                Weather::Ashfall => "Ash",
            };
            if ui.button(w_label).on_hover_text("Cycle Weather").clicked() {
                sim.weather = match sim.weather {
                    Weather::Clear => Weather::Rain,
                    Weather::Rain => Weather::Windstorm,
                    Weather::Windstorm => Weather::Ashfall,
                    Weather::Ashfall => Weather::Clear,
                };
            }

            ui.separator();
            for speed in [
                SimSpeed::Pause,
                SimSpeed::Quarter,
                SimSpeed::Half,
                SimSpeed::Normal,
                SimSpeed::Double,
                SimSpeed::FiveX,
            ] {
                if ui
                    .selectable_label(ui_state.speed == speed, speed.label())
                    .clicked()
                {
                    ui_state.speed = speed;
                }
                if speed == SimSpeed::Pause {
                    let paused_now = ui_state.speed == SimSpeed::Pause;
                    let step_lbl = egui::RichText::new("+1f").color(if paused_now {
                        egui::Color32::from_rgb(130, 240, 255)
                    } else {
                        egui::Color32::from_gray(135)
                    });
                    if ui
                        .add_enabled(paused_now, egui::Button::new(step_lbl).small())
                        .on_hover_text("Advance simulation by 1 tick (1/60s) on Pause [Hotkey: .]")
                        .clicked()
                    {
                        ui_state.step_one_frame_req = true;
                    }
                }
            }

            let turbo_on = ui_state.speed == SimSpeed::TurboTrain;
            let turbo_text = if turbo_on {
                egui::RichText::new(format!(
                    "TURBO TRAIN ({:.0} st/s · {} upd)",
                    ui_state.turbo_steps_per_sec, league.ppo_updates
                ))
                .strong()
                .color(egui::Color32::from_rgb(255, 215, 80))
            } else {
                egui::RichText::new("TURBO TRAIN")
                    .strong()
                    .color(egui::Color32::from_rgb(120, 230, 255))
            };
            if ui.selectable_label(turbo_on, turbo_text).clicked() {
                ui_state.speed = if turbo_on {
                    SimSpeed::Normal
                } else {
                    SimSpeed::TurboTrain
                };
            }

            let drill_label = match ui_state.selected_drill {
                None => "Drill: Off".to_string(),
                Some((k, t)) => format!("Drill: {} T{}", k.short_name(), t),
            };
            egui::ComboBox::from_id_salt("top_drill_combo")
                .width(126.0)
                .selected_text(egui::RichText::new(drill_label).color(egui::Color32::from_rgb(135, 235, 255)))
                .show_ui(ui, |ui| {
                    if ui.selectable_label(ui_state.selected_drill.is_none(), "Off (Normal Arena)").clicked() {
                        ui_state.selected_drill = None;
                        ui_state.reset_requested = true;
                    }
                    for kind in crate::sim::DrillKind::ALL {
                        for tier in 1..=3u8 {
                            let sel = ui_state.selected_drill == Some((kind, tier));
                            if ui.selectable_label(sel, format!("{} T{}", kind.short_name(), tier)).clicked() {
                                ui_state.selected_drill = Some((kind, tier));
                                ui_state.selected_mode = ArenaMode::Duel1v1;
                                let top_idx = league.top_agent_index();
                                ui_state.fighter_controllers[0] = FighterController::NeuralNet(top_idx);
                                ui_state.fighter_controllers[1] = FighterController::SenseiTier(SenseiTier::T5Elementalist);
                                ui_state.reset_requested = true;
                            }
                        }
                    }
                });

            if ui.button("Sensei Warmup").clicked() {
                ui_state.run_sensei_warmup = true;
            }
            egui::ComboBox::from_id_salt("top_sensei_tier_combo")
                .width(126.0)
                .selected_text(
                    egui::RichText::new(format!("vs {}", ui_state.quick_sensei_tier.short_label()))
                        .color(egui::Color32::from_rgb(255, 218, 95)),
                )
                .show_ui(ui, |ui| {
                    for tier in SenseiTier::ALL {
                        let lbl = egui::RichText::new(tier.name()).color(if tier.as_u8() >= 10 {
                            egui::Color32::from_rgb(255, 240, 165)
                        } else {
                            egui::Color32::from_rgb(245, 206, 92)
                        });
                        if ui.selectable_label(ui_state.quick_sensei_tier == tier, lbl).clicked() {
                            ui_state.quick_sensei_tier = tier;
                            let top_idx = league.top_agent_index();
                            if ui_state.selected_mode == ArenaMode::Boss3v1 {
                                if ui_state.boss3v1_sensei_is_boss {
                                    ui_state.fighter_controllers = [
                                        FighterController::SenseiTier(tier),
                                        FighterController::NeuralNet(0),
                                        FighterController::NeuralNet(1),
                                        FighterController::NeuralNet(2),
                                    ];
                                } else {
                                    ui_state.fighter_controllers = [
                                        FighterController::NeuralNet(top_idx),
                                        FighterController::SenseiTier(tier),
                                        FighterController::SenseiTier(tier),
                                        FighterController::SenseiTier(tier),
                                    ];
                                }
                            } else {
                                ui_state.selected_mode = ArenaMode::SenseiDojo;
                                ui_state.fighter_controllers[0] = FighterController::NeuralNet(top_idx);
                                ui_state.fighter_controllers[1] = FighterController::SenseiTier(tier);
                            }
                            ui_state.reset_requested = true;
                        }
                    }
                });
            if ui_state.selected_mode == ArenaMode::Boss3v1 {
                let role_lbl = if ui_state.boss3v1_sensei_is_boss {
                    "Boss: Sensei"
                } else {
                    "Boss: NN"
                };
                if ui
                    .button(
                        egui::RichText::new(role_lbl)
                            .color(egui::Color32::from_rgb(255, 206, 98)),
                    )
                    .on_hover_text("Toggle 3v1 Sensei sparring: 1 NN vs 3x Sensei or 3 NN vs 1x Sensei (Boss)")
                    .clicked()
                {
                    ui_state.boss3v1_sensei_is_boss = !ui_state.boss3v1_sensei_is_boss;
                    let tier = ui_state.quick_sensei_tier;
                    let top_idx = league.top_agent_index();
                    if ui_state.boss3v1_sensei_is_boss {
                        ui_state.fighter_controllers = [
                            FighterController::SenseiTier(tier),
                            FighterController::NeuralNet(0),
                            FighterController::NeuralNet(1),
                            FighterController::NeuralNet(2),
                        ];
                    } else {
                        ui_state.fighter_controllers = [
                            FighterController::NeuralNet(top_idx),
                            FighterController::SenseiTier(tier),
                            FighterController::SenseiTier(tier),
                            FighterController::SenseiTier(tier),
                        ];
                    }
                    ui_state.reset_requested = true;
                }
            }

            ui.separator();
            ui.checkbox(&mut ui_state.auto_camera, "Auto-Cam");
            if ui.button("Reset Cam").clicked() {
                ui_state.reset_cam_req = true;
            }
            ui.checkbox(&mut ui_state.show_ai_vision, "Vision(V)");
            ui.checkbox(&mut ui_state.fx_shake_enabled, "FX Shake");
            ui.checkbox(&mut ui_state.cinema_fx_enabled, "Cinema FX")
                .on_hover_text("Micro slow-motion on KO, Wall Slam, Shield Break, Collapse & Crystal Shatter (1x/2x)");
            ui.checkbox(&mut ui_state.lights_enabled, "Lights")
                .on_hover_text("Toggle 2D dynamic magical lighting on terrain and mages (up to 32 active lights)");
            ui.separator();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().slider_width = 64.0;
                let sfx_lbl = if ui_state.sfx_muted { "Mute" } else { "SFX" };
                if ui
                    .add_sized(
                        [38.0, 18.0],
                        egui::SelectableLabel::new(!ui_state.sfx_muted, sfx_lbl),
                    )
                    .on_hover_text("Toggle procedural combat sound effects")
                    .clicked()
                {
                    ui_state.sfx_muted = !ui_state.sfx_muted;
                }
                let mut vol_pct = (ui_state.sfx_volume * 100.0).round();
                if ui
                    .add(
                        egui::Slider::new(&mut vol_pct, 0.0..=100.0)
                            .show_value(false)
                            .suffix("%"),
                    )
                    .on_hover_text(format!("SFX Volume: {:.0}%", vol_pct))
                    .changed()
                {
                    ui_state.sfx_volume = (vol_pct / 100.0).clamp(0.0, 1.0);
                    if ui_state.sfx_volume > 0.01 {
                        ui_state.sfx_muted = false;
                    }
                }
            });
            ui.separator();
            if ui.button("Reset").on_hover_text("Reset Match").clicked() {
                ui_state.reset_requested = true;
            }
            ui.small(format!("{:.0} FPS", fps));
        });
    });

    // Startup Resume Last Session Banner (if models/autosave_league.rfv2 exists)
    if let Some(meta) = ui_state.resume_banner_meta.clone() {
        egui::TopBottomPanel::top("resume_session_banner").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    egui::Color32::GOLD,
                    format!(
                        "Autosave found: Gen {} · {:.1}k steps · Top Elo {:.0} (saved {})",
                        meta.generation,
                        meta.total_env_steps as f64 / 1000.0,
                        meta.elo,
                        meta.saved_at
                    ),
                );
                if ui
                    .button(
                        egui::RichText::new(format!("Resume Last Session (Gen {})", meta.generation))
                            .strong()
                            .color(egui::Color32::LIGHT_GREEN),
                    )
                    .clicked()
                {
                    if let Some(p) = meta.file_path.clone() {
                        ui_state.resume_checkpoint_req = Some(p);
                    }
                    ui_state.resume_banner_meta = None;
                }
                if ui.button("Start Fresh").clicked() {
                    ui_state.resume_banner_meta = None;
                }
            });
        });
    }

    // Legacy Clone Warning Banner (e.g. old checkpoints with Kaelen 526 / 543 / 547)
    if league.clones_detected_warning {
        egui::TopBottomPanel::top("clone_warning_banner").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 195, 75),
                    "Legacy cloned checkpoint detected — restored unique names (Vaelor / Nyxis / Kaelen / Sorin). Click to diversify weights before further training:",
                );
                if ui
                    .button(
                        egui::RichText::new("Diversify Clones")
                            .strong()
                            .color(egui::Color32::from_rgb(120, 245, 165)),
                    )
                    .clicked()
                {
                    ui_state.diversify_clones_req = true;
                }
            });
        });
    }

    // Prominent Toast Notification Banner
        if !sim.round_over {
        ui_state.round_summary_dismissed = false;
    } else if !ui_state.round_summary_dismissed && ui_state.tab == UiTab::Arena {
        egui::Area::new(egui::Id::new("round_summary_card"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(-120.0, 54.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                let frame = egui::Frame::none()
                    .fill(egui::Color32::from_rgba_unmultiplied(12, 15, 28, 224))
                    .stroke(egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(125, 165, 255)))
                    .rounding(egui::Rounding::same(10.0))
                    .inner_margin(egui::Margin::symmetric(14.0, 10.0));
                let resp = frame.show(ui, |ui| {
                    ui.set_max_width(430.0);
                    let winner_str = if sim.mode == ArenaMode::Boss3v1 {
                        match sim.winner_team {
                            Some(0) => {
                                if let Some(solo) = sim.mages.iter().find(|m| m.team == 0) {
                                    format!("SOLO CLUTCH VICTORY! — {} ({})", solo.name, solo.controller_label)
                                } else {
                                    "SOLO CLUTCH VICTORY!".to_string()
                                }
                            }
                            Some(1) => "HUNTERS VICTORY — Team 3".to_string(),
                            _ => "ROUND DRAW (3v1)".to_string(),
                        }
                    } else if let Some(wt) = sim.winner_team {
                        if let Some(wm) = sim.mages.iter().find(|m| m.team == wt && m.alive)
                            .or_else(|| sim.mages.iter().find(|m| m.team == wt))
                        {
                            format!("WINNER: {} ({})", wm.name, wm.controller_label)
                        } else {
                            format!("WINNER: Team {}", wt + 1)
                        }
                    } else {
                        "ROUND DRAW".to_string()
                    };
                    let mvp = sim
                        .mages
                        .iter()
                        .max_by(|a, b| a.damage_dealt.total_cmp(&b.damage_dealt));
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(winner_str)
                                .strong()
                                .size(14.5)
                                .color(egui::Color32::from_rgb(255, 218, 105)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("x").clicked() {
                                ui_state.round_summary_dismissed = true;
                            }
                            ui.small(
                                egui::RichText::new(format!("{:.1}s · {}", sim.time, sim.biome.name()))
                                    .color(egui::Color32::from_gray(180)),
                            );
                        });
                    });
                    if let Some(mvp_m) = mvp {
                        ui.horizontal(|ui| {
                            ui.small(
                                egui::RichText::new(format!(
                                    "MVP: {} ({:.0} dmg · {} KO)",
                                    mvp_m.name, mvp_m.damage_dealt, mvp_m.kills
                                ))
                                .color(egui::Color32::from_rgb(155, 225, 255)),
                            );

                        });
                    }
                    if !sim.round_best_combo_runes.is_empty() {
                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.small(
                                egui::RichText::new(format!(
                                    "Top Combo ({}, {} runes):",
                                    sim.round_best_combo_mage,
                                    sim.round_best_combo_runes.len()
                                ))
                                .color(egui::Color32::from_rgb(200, 185, 255)),
                            );
                            for &r in sim.round_best_combo_runes.iter().take(12) {
                                draw_runic_chip(ui, r, 1, false, 0.0);
                            }
                        });
                    }
                    ui.add_space(4.0);
                    let total_heals: u32 = sim.mages.iter().map(|m| m.heal_casts).sum();
                    let total_pops: u32 = sim.mages.iter().map(|m| m.total_pops).sum();
                    ui.horizontal_wrapped(|ui| {
                        ui.small(
                            egui::RichText::new(format!(
                                "Beam Clashes: {}  ·  Heals: {}  ·  POPs: {}  ·  Void KOs: {}",
                                sim.beam_clashes, total_heals, total_pops, sim.void_kos
                            ))
                            .color(egui::Color32::from_rgb(185, 205, 235)),
                        );
                    });
                });
                if resp.response.interact(egui::Sense::click()).clicked() {
                    ui_state.round_summary_dismissed = true;
                }
            });
    }

if ui_state.toast_timer > 0.0 && !ui_state.toast_msg.is_empty() {
        egui::TopBottomPanel::top("toast_banner").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.colored_label(egui::Color32::from_rgb(110, 245, 165), &ui_state.toast_msg);
                if ui.small_button("x").clicked() {
                    ui_state.toast_timer = 0.0;
                }
            });
        });
    }

    // Live Tournament Top Banner when active in Arena tab
    if ui_state.tab == UiTab::Arena {
        if let Some(tourney) = &ui_state.tournament {
            if tourney.active || tourney.champion_id.is_some() {
                egui::TopBottomPanel::top("tournament_banner").show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(champ_id) = tourney.champion_id {
                            let cname = &league.agents[champ_id].name;
                            ui.colored_label(
                                egui::Color32::GOLD,
                                format!("TOURNAMENT CHAMPION: {cname}!"),
                            );
                            if ui.button("View Podium").clicked() {
                                ui_state.tab = UiTab::LeagueTournament;
                            }
                        } else if let Some(tm) = tourney.matches.get(tourney.current_match) {
                            let a = &league.agents[tm.a_id];
                            let b = &league.agents[tm.b_id];
                            ui.colored_label(
                                egui::Color32::GOLD,
                                format!(
                                    "LIVE TOURNAMENT ({}) — {}: {} {} - {} {} (Round {} · Map: {})",
                                    if ui_state.tournament_bo3 { "Bo3" } else { "Bo1" },
                                    tm.round_name, a.name, ui_state.tourney_score_a, ui_state.tourney_score_b, b.name, ui_state.tourney_round, tm.biome.name()
                                ),
                            );
                            if let Some(wid) = tm.winner_id {
                                ui.colored_label(
                                    egui::Color32::LIGHT_GREEN,
                                    format!(
                                        "WINNER: {}! Next match in {:.1}s",
                                        league.agents[wid].name, tourney.pause_timer
                                    ),
                                );
                                if ui.button("Next Match").clicked() {
                                    ui_state.next_tournament_match_req = true;
                                }
                            } else {
                                if ui.button("Skip Match (Fast Sim)").clicked() {
                                    ui_state.skip_tournament_match_req = true;
                                }
                                if ui.button("Sim Rest").clicked() {
                                    ui_state.sim_rest_tournament_req = true;
                                }
                            }
                        }
                    });
                });
            }
        }
    }

    match ui_state.tab {
        UiTab::Arena => draw_arena_overlay(ctx, sim, league, ui_state, cam_rect_world),
        UiTab::LeagueTournament => draw_league_tab(ctx, league, ui_state),
        UiTab::Grimoire => draw_grimoire_tab(ctx, league, ui_state),
        UiTab::Models => draw_models_tab(ctx, league, ui_state),
        UiTab::Analytics => draw_analytics_tab(ctx, league),
    }
}

fn fighter_short_label(
    ctrl: &FighterController,
    league: &LeagueManager,
    loaded: &[ModelSnapshot],
) -> String {
    match ctrl {
        FighterController::NeuralNet(idx) => {
            if let Some(a) = league.agents.get(*idx) {
                format!("{} (Elo {:.0})", a.name, a.elo)
            } else {
                format!("Agent {}", idx + 1)
            }
        }
        FighterController::LoadedModel(idx) => {
            if let Some(m) = loaded.get(*idx) {
                format!("* {} (Elo {:.0})", m.name, m.elo)
            } else {
                "Loaded Model".to_string()
            }
        }
        FighterController::SenseiScript => SenseiTier::T5Elementalist.name().to_string(),
        FighterController::SenseiTier(t) => t.name().to_string(),
        FighterController::HumanP1 => "Human [Play P1]".to_string(),
    }
}

fn draw_fighter_picker_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    slot: usize,
    width: f32,
    league: &LeagueManager,
    ui_state: &mut UiState,
) {
    let cur_label = fighter_short_label(
        &ui_state.fighter_controllers[slot],
        league,
        &ui_state.loaded_models,
    );
    let mut changed = false;
    egui::ComboBox::from_id_salt(id_salt)
        .width(width)
        .selected_text(cur_label)
        .show_ui(ui, |ui| {
            for (ai, ag) in league.agents.iter().enumerate() {
                let col = egui::Color32::from_rgb(
                    (ag.color[0] * 255.0) as u8,
                    (ag.color[1] * 255.0) as u8,
                    (ag.color[2] * 255.0) as u8,
                );
                let txt = egui::RichText::new(format!("{} (Elo {:.0})", ag.name, ag.elo)).color(col);
                if ui
                    .selectable_label(
                        ui_state.fighter_controllers[slot] == FighterController::NeuralNet(ai),
                        txt,
                    )
                    .clicked()
                {
                    ui_state.fighter_controllers[slot] = FighterController::NeuralNet(ai);
                    changed = true;
                }
            }
            if !ui_state.loaded_models.is_empty() {
                ui.separator();
                for (mi, md) in ui_state.loaded_models.iter().enumerate() {
                    let lbl = format!("* {} (Elo {:.0})", md.name, md.elo);
                    if ui
                        .selectable_label(
                            ui_state.fighter_controllers[slot] == FighterController::LoadedModel(mi),
                            egui::RichText::new(lbl).color(egui::Color32::from_rgb(255, 210, 115)),
                        )
                        .clicked()
                    {
                        ui_state.fighter_controllers[slot] = FighterController::LoadedModel(mi);
                        changed = true;
                    }
                }
            }
            ui.separator();
            for tier in SenseiTier::ALL {
                if ui
                    .selectable_label(
                        ui_state.fighter_controllers[slot] == FighterController::SenseiTier(tier),
                        tier.name(),
                    )
                    .clicked()
                {
                    ui_state.fighter_controllers[slot] = FighterController::SenseiTier(tier);
                    changed = true;
                }
            }
            if slot == 0
                && ui
                    .selectable_label(
                        ui_state.fighter_controllers[slot] == FighterController::HumanP1,
                        "Human [Play P1]",
                    )
                    .clicked()
            {
                ui_state.fighter_controllers[slot] = FighterController::HumanP1;
                if ui_state.selected_mode != ArenaMode::Boss3v1 && ui_state.selected_mode != ArenaMode::Sandbox {
                    ui_state.selected_mode = ArenaMode::PlayP1;
                }
                changed = true;
            }
        });
    if changed {
        ui_state.reset_requested = true;
    }
}

fn draw_arena_overlay(
    ctx: &egui::Context,
    sim: &SimState,
    league: &LeagueManager,
    ui_state: &mut UiState,
    cam_rect_world: [f32; 4],
) {
    // Inline Matchup Picker Bar right at the top of Arena tab (elementa-rl style)
    let is_tourney_active = ui_state.tournament.as_ref().map(|t| t.active).unwrap_or(false);
    if !is_tourney_active {
        egui::TopBottomPanel::top("arena_matchup_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                match ui_state.selected_mode {
                    ArenaMode::Boss3v1 => {
                        ui.small(
                            egui::RichText::new("SOLO (1v3):")
                                .strong()
                                .color(egui::Color32::from_rgb(255, 198, 86)),
                        );
                        draw_fighter_picker_combo(ui, "inline_boss_0", 0, 128.0, league, ui_state);
                        ui.strong("VS");
                        for slot in 1..4 {
                            ui.small(format!("H{slot}:"));
                            draw_fighter_picker_combo(
                                ui,
                                &format!("inline_boss_{slot}"),
                                slot,
                                118.0,
                                league,
                                ui_state,
                            );
                        }
                        if ui
                            .button(egui::RichText::new("Play P1 (1v3)").color(egui::Color32::from_rgb(255, 200, 105)))
                            .on_hover_text("Play as the Solo mage 1v3 against three AI hunters")
                            .clicked()
                        {
                            ui_state.fighter_controllers[0] = FighterController::HumanP1;
                            ui_state.reset_requested = true;
                        }
                        if ui
                            .button(egui::RichText::new("Fight!").strong().color(egui::Color32::from_rgb(130, 240, 165)))
                            .clicked()
                        {
                            ui_state.reset_requested = true;
                        }
                    }
                    ArenaMode::Team2v2 | ArenaMode::Ffa4 => {
                        for slot in 0..4 {
                            ui.small(format!("F{}:", slot + 1));
                            draw_fighter_picker_combo(
                                ui,
                                &format!("inline_f_{slot}"),
                                slot,
                                132.0,
                                league,
                                ui_state,
                            );
                            if ui_state.selected_mode == ArenaMode::Team2v2 && slot == 1 {
                                ui.strong("VS");
                            }
                        }
                        if ui.button("Fight!").clicked() {
                            ui_state.reset_requested = true;
                        }
                    }
                    _ => {
                        ui.small("Fighter 1:");
                        draw_fighter_picker_combo(ui, "inline_f_0", 0, 158.0, league, ui_state);
                        ui.strong("VS");
                        ui.small("Fighter 2:");
                        draw_fighter_picker_combo(ui, "inline_f_1", 1, 158.0, league, ui_state);
                        if ui.button("Swap").clicked() {
                            ui_state.fighter_controllers.swap(0, 1);
                            ui_state.reset_requested = true;
                        }
                        if ui
                            .button(egui::RichText::new("Fight!").strong().color(egui::Color32::from_rgb(130, 240, 165)))
                            .clicked()
                        {
                            ui_state.reset_requested = true;
                        }
                    }
                }
            });
        });
    }

    let show_live_bar = ui_state.selected_mode == ArenaMode::PlayP1
        || ui_state.selected_mode == ArenaMode::Sandbox
        || ui_state.fighter_controllers[0] == FighterController::HumanP1;

    // Compact Live 69-Rune Single-Hand Weaving Bar for Play P1 & Sandbox (category tabs + 2-row scroll palette)
    if show_live_bar && !sim.mages.is_empty() {
        let p1 = &sim.mages[0];
        let mask = crate::rl::compute_live_action_mask(sim, 0).rune;
        egui::TopBottomPanel::bottom("live_weave_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong(
                    egui::RichText::new("Live 88-Rune Weaving (LMB=CAST · Backspace/X=POP · RMB/R=CLEAR)")
                        .color(egui::Color32::from_rgb(255, 200, 110)),
                );
                if ui.small_button("CAST (LMB)").clicked() {
                    ui_state.p1_pending_rune_act = Some(1);
                }
                if ui
                    .add_enabled(!p1.rune_buf.runes.is_empty(), egui::Button::new("POP (Bksp/X)").small())
                    .on_hover_text("Unweave the last rune (0 MP, 0.25s CD)")
                    .clicked()
                {
                    ui_state.p1_pending_rune_act = Some(crate::runes::RUNE_ACTION_POP);
                }
                if ui.small_button("CLEAR (RMB / R)").clicked() {
                    ui_state.p1_pending_rune_act = Some(2);
                }
                ui.separator();
                let tabs = ["All", "Delivery", "Modifiers", "Triggers", "Elemental", "Arcane", "Manip"];
                for (ti, &tname) in tabs.iter().enumerate() {
                    if ui.selectable_label(ui_state.p1_rune_cat_tab == ti, tname).clicked() {
                        ui_state.p1_rune_cat_tab = ti;
                    }
                }
                ui.separator();
                ui.small(
                    egui::RichText::new(format!("Buffer: {}", p1.rune_buf.display_live()))
                        .color(egui::Color32::from_rgb(130, 235, 255)),
                );
            });
            egui::ScrollArea::vertical()
                .id_salt("p1_rune_palette_scroll")
                .max_height(46.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(3.0, 2.0);
                        for (i, &r) in Rune::ALL.iter().enumerate() {
                            let cat_match = match ui_state.p1_rune_cat_tab {
                                1 => r.category() == RuneCategory::Delivery,
                                2 => r.category() == RuneCategory::Modifier,
                                3 => r.category() == RuneCategory::Trigger,
                                4 => r.category() == RuneCategory::Elemental,
                                5 => r.category() == RuneCategory::Arcane,
                                6 => r.category() == RuneCategory::Manipulation,
                                _ => true,
                            };
                            if !cat_match {
                                continue;
                            }
                            let is_banned = sim.round_banned_mask[i];
                            let cd_rem = p1.effective_rune_cd(r);
                            let allowed = mask[3 + i] && !is_banned;
                            let c = r.color();
                            let (label_txt, col, fill_col, border_col) = if is_banned {
                                (
                                    format!("✕ {}", r.name()),
                                    egui::Color32::from_rgb(105, 72, 76),
                                    egui::Color32::from_rgb(26, 16, 20),
                                    egui::Color32::from_rgb(76, 42, 48),
                                )
                            } else if cd_rem > 0.05 {
                                (
                                    format!("{} {:.1}s", r.name(), cd_rem),
                                    egui::Color32::from_rgb(138, 152, 178),
                                    egui::Color32::from_rgb(18, 22, 34),
                                    egui::Color32::from_rgb(64, 78, 108),
                                )
                            } else if allowed {
                                (
                                    r.name().to_string(),
                                    egui::Color32::from_rgb(
                                        (c[0] * 255.0) as u8,
                                        (c[1] * 255.0) as u8,
                                        (c[2] * 255.0) as u8,
                                    ),
                                    egui::Color32::from_rgb(20, 23, 35),
                                    rune_cat_border(r.category()),
                                )
                            } else {
                                (
                                    r.name().to_string(),
                                    egui::Color32::from_gray(85),
                                    egui::Color32::from_rgb(20, 23, 35),
                                    egui::Color32::from_gray(45),
                                )
                            };
                            let btn = egui::Button::new(egui::RichText::new(label_txt).size(11.0).color(col))
                                .fill(fill_col)
                                .stroke(egui::Stroke::new(1.0_f32, border_col))
                                .rounding(egui::Rounding::same(4.0))
                                .min_size(egui::vec2(0.0, 19.0));
                            let resp = ui.add_enabled(allowed, btn);
                            if is_banned {
                                resp.on_disabled_hover_text("Banned in Arena-Draft this round");
                            } else if cd_rem > 0.05 {
                                resp.on_disabled_hover_text(format!("On rotational/spell cooldown ({:.1}s)", cd_rem));
                            } else if resp.clicked() {
                                ui_state.p1_pending_rune_act = Some((i as u8) + 3);
                            }
                        }
                    });
                });
        });
    }

    egui::SidePanel::right("live_grimoires")
        .exact_width(310.0)
        .resizable(false)
        .show(ctx, |ui| {
            ui.set_max_width(ui.available_width());
            if show_live_bar {
                ui.small("P1: A/D Move · W/Space Jump · LMB Cast · Bksp/X Pop · RMB/R Clear");
                ui.separator();
            }

            ui.horizontal(|ui| {
                ui.strong(format!("Live Mages ({})", sim.mages.len()));
                if ui_state.follow_mage.is_some() && ui.small_button("Unfollow").clicked() {
                    ui_state.follow_mage = None;
                }
            });

            // Dynamic height ensures all 4 mages + Combat Events + Minimap fit cleanly on 1920x1080!
            let mages_max_h = (ui.available_height() - 320.0).clamp(240.0, 560.0);
            egui::ScrollArea::vertical()
                .id_salt("mages_scroll")
                .max_height(mages_max_h)
                .show(ui, |ui| {
                    ui.set_max_width(ui.available_width());
                    for m in &sim.mages {
                        let col = egui::Color32::from_rgb(
                            (m.color[0] * 255.0) as u8,
                            (m.color[1] * 255.0) as u8,
                            (m.color[2] * 255.0) as u8,
                        );
                        let is_followed = ui_state.follow_mage == Some(m.id);
                        let is_boss_solo = sim.mode == ArenaMode::Boss3v1 && m.team == 0;
                        let is_boss_hunter = sim.mode == ArenaMode::Boss3v1 && m.team == 1;
                        let card_stroke = if is_boss_solo {
                            egui::Stroke::new(
                                if is_followed { 2.4_f32 } else { 1.9_f32 },
                                egui::Color32::from_rgb(238, 108, 68),
                            )
                        } else if m.is_sensei {
                            egui::Stroke::new(
                                if is_followed { 2.2_f32 } else { 1.7_f32 },
                                if m.sensei_tier >= 10 {
                                    egui::Color32::from_rgb(255, 234, 138)
                                } else {
                                    egui::Color32::from_rgb(235, 192, 68)
                                },
                            )
                        } else if is_followed {
                            egui::Stroke::new(1.5_f32, egui::Color32::GOLD)
                        } else {
                            ui.style().visuals.widgets.noninteractive.bg_stroke
                        };
                        let mut frame = egui::Frame::group(ui.style())
                            .inner_margin(egui::Margin::symmetric(6.0, 4.0))
                            .stroke(card_stroke);
                        if is_boss_solo {
                            frame = frame.fill(egui::Color32::from_rgba_unmultiplied(46, 18, 22, 230));
                        } else if m.is_sensei {
                            frame = frame.fill(egui::Color32::from_rgba_unmultiplied(36, 30, 16, 224));
                        }
                        frame.show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.horizontal(|ui| {
                                let mage_label = format!("{}{}", m.name, if m.alive { "" } else { " (KO)" });
                                let label_col = if m.is_sensei {
                                    egui::Color32::from_rgb(255, 242, 192)
                                } else {
                                    col
                                };
                                if ui
                                    .selectable_label(
                                        is_followed,
                                        egui::RichText::new(mage_label)
                                            .color(label_col)
                                            .strong(),
                                    )
                                    .clicked()
                                {
                                    ui_state.follow_mage =
                                        if is_followed { None } else { Some(m.id) };
                                    if ui_state.follow_mage.is_some() {
                                        ui_state.auto_camera = false;
                                    }
                                }
                                let badge_color = if m.is_sensei {
                                    if m.sensei_tier >= 10 {
                                        egui::Color32::from_rgb(255, 238, 155)
                                    } else {
                                        egui::Color32::from_rgb(245, 205, 84)
                                    }
                                } else {
                                    egui::Color32::from_rgb(165, 205, 235)
                                };
                                if is_boss_solo {
                                    ui.small(
                                        egui::RichText::new("[SOLO 1v3]")
                                            .color(egui::Color32::from_rgb(255, 206, 86))
                                            .strong(),
                                    );
                                } else if is_boss_hunter {
                                    ui.small(
                                        egui::RichText::new("[TEAM 3]")
                                            .color(egui::Color32::from_rgb(120, 210, 245))
                                            .strong(),
                                    );
                                }
                                ui.small(
                                    egui::RichText::new(&m.controller_label)
                                        .color(badge_color)
                                        .strong(),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let focus_txt = if is_followed { "◎ Focused" } else { "◎ Focus" };
                                    if ui
                                        .selectable_label(
                                            is_followed,
                                            egui::RichText::new(focus_txt).size(10.5).color(if is_followed {
                                                egui::Color32::GOLD
                                            } else {
                                                egui::Color32::from_rgb(155, 195, 230)
                                            }),
                                        )
                                        .on_hover_text("Lock camera & highlight this mage's spells/aim (Esc or Reset Cam to unlock)")
                                        .clicked()
                                    {
                                        ui_state.follow_mage = if is_followed { None } else { Some(m.id) };
                                        ui_state.auto_camera = ui_state.follow_mage.is_none();
                                    }
                                });
                            });

                            // Compact HP + Mana bars side by side
                            let hp_frac = (m.hp / m.max_hp()).clamp(0.0, 1.0);
                            let hp_col = if hp_frac > 0.6 {
                                egui::Color32::from_rgb(52, 195, 88)
                            } else if hp_frac > 0.3 {
                                egui::Color32::from_rgb(230, 190, 48)
                            } else {
                                egui::Color32::from_rgb(225, 62, 58)
                            };
                            let max_mp = m.max_mana();
                            let mana_frac = (m.mana / max_mp).clamp(0.0, 1.0);
                            let overcharged = m.statuses.overcharge_timer > 0.0 || m.statuses.leyline_max_bonus > 0.0;
                            let mana_col = if overcharged {
                                egui::Color32::from_rgb(95, 225, 255)
                            } else {
                                egui::Color32::from_rgb(42, 148, 238)
                            };
                            let mana_txt = if overcharged {
                                format!("MP {:.0}/{:.0}", m.mana, max_mp)
                            } else {
                                format!("MP {:.0}", m.mana)
                            };
                            ui.columns(2, |cols| {
                                cols[0].add(
                                    egui::ProgressBar::new(hp_frac)
                                        .desired_height(14.0)
                                        .fill(hp_col)
                                        .text(format!("HP {:.0}", m.hp)),
                                );
                                cols[1].add(
                                    egui::ProgressBar::new(mana_frac)
                                        .desired_height(14.0)
                                        .fill(mana_col)
                                        .text(mana_txt),
                                );
                            });

                            if m.statuses.shield_hp > 0.5 {
                                let sh_frac = (m.statuses.shield_hp / 130.0).clamp(0.0, 1.0);
                                ui.add(
                                    egui::ProgressBar::new(sh_frac)
                                        .desired_height(12.0)
                                        .fill(egui::Color32::from_rgb(245, 224, 130))
                                        .text(format!("Shield {:.0}", m.statuses.shield_hp)),
                                );
                            }

                            // Dark Arcane Carved Runic Tablets (exact row-wrap layout, zero vertical squishing)
                            if m.rune_buf.runes.is_empty() {
                                ui.small(
                                    egui::RichText::new("Weave: (idle)")
                                        .color(egui::Color32::from_rgb(115, 120, 140)),
                                );
                            } else {
                                let chain_w = (ui.available_width() - 2.0).max(180.0);
                                draw_runic_chain(ui, &m.rune_buf.runes, chain_w, true, true);
                            }
                            for (ci, spell) in m.cast_history.iter().rev().take(2).enumerate() {
                                let c = if ci == 0 {
                                    egui::Color32::from_rgb(175, 182, 202)
                                } else {
                                    egui::Color32::from_rgb(120, 126, 145)
                                };
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!(
                                            "{} {}",
                                            if ci == 0 { "›" } else { "·" },
                                            spell
                                        ))
                                        .small()
                                        .color(c),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(spell);
                            }
                        });
                    }
                });

            ui.separator();
            ui.strong("Combat Events (Newest First)");
            egui::ScrollArea::vertical()
                .id_salt("events_scroll")
                .max_height(125.0)
                .show(ui, |ui| {
                    if sim.combat_log.is_empty() {
                        ui.small(
                            egui::RichText::new("Waiting for spells & impacts...")
                                .color(egui::Color32::GRAY),
                        );
                    }
                    ui.set_max_width(ui.available_width());
                    for ev in sim.combat_log.iter().rev().take(40) {
                        let c = egui::Color32::from_rgb(
                            (ev.color[0] * 255.0) as u8,
                            (ev.color[1] * 255.0) as u8,
                            (ev.color[2] * 255.0) as u8,
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!("[{:.1}s] {}", ev.time, ev.text))
                                    .small()
                                    .color(c),
                            )
                            .wrap(),
                        );
                    }
                });

            ui.separator();
            ui.strong("Arena Minimap (Click to Pan)");
            let map_w = ui.available_width().clamp(200.0, 300.0);
            let map_h = map_w * 0.5;
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(map_w, map_h), egui::Sense::click_and_drag());
            if resp.clicked() || resp.dragged() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let wx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * WORLD_W;
                    let wy = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) * WORLD_H;
                    ui_state.minimap_jump = Some((wx, wy));
                    ui_state.auto_camera = false;
                    ui_state.follow_mage = None;
                }
            }
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(16, 20, 32));

            // Draw real downsampled terrain silhouette on minimap (every 8th cell)
            let cell_w = rect.width() / (GRID_W as f32 / 8.0);
            let cell_h = rect.height() / (GRID_H as f32 / 8.0);
            for gy in (0..GRID_H).step_by(8) {
                let py = rect.top() + (gy as f32 / GRID_H as f32) * rect.height();
                let row = gy * GRID_W;
                for gx in (0..GRID_W).step_by(8) {
                    let mat = sim.terrain.cells[row + gx];
                    if mat == Material::Empty {
                        continue;
                    }
                    let px = rect.left() + (gx as f32 / GRID_W as f32) * rect.width();
                    let mc = match mat {
                        Material::Soil => egui::Color32::from_rgb(115, 84, 58),
                        Material::Stone => egui::Color32::from_rgb(108, 114, 128),
                        Material::Bedrock => egui::Color32::from_rgb(48, 52, 66),
                        Material::Ice => egui::Color32::from_rgb(135, 210, 245),
                        Material::Metal => egui::Color32::from_rgb(175, 185, 200),
                        Material::Wood => egui::Color32::from_rgb(135, 88, 45),
                        Material::CorrodedStone => egui::Color32::from_rgb(88, 138, 68),
                        Material::Briar => egui::Color32::from_rgb(46, 132, 54),
                        Material::Empty => continue,
                    };
                    painter.rect_filled(
                        egui::Rect::from_min_size(egui::pos2(px, py), egui::vec2(cell_w + 0.5, cell_h + 0.5)),
                        0.0,
                        mc,
                    );
                }
            }

            // Fluid hints on minimap (sampled)
            for i in (0..sim.fields.particle_count()).step_by(6) {
                let fc = match sim.fields.pkind[i] {
                    ParticleKind::Water => egui::Color32::from_rgb(45, 145, 245),
                    ParticleKind::Lava => egui::Color32::from_rgb(245, 90, 25),
                    ParticleKind::Acid => egui::Color32::from_rgb(100, 235, 55),
                    ParticleKind::Oil => egui::Color32::from_rgb(75, 45, 95),
                    ParticleKind::Smoke => egui::Color32::from_rgb(120, 125, 138),
                    _ => continue,
                };
                let px = rect.left() + (sim.fields.px[i] / WORLD_W) * rect.width();
                let py = rect.top() + (sim.fields.py[i] / WORLD_H) * rect.height();
                painter.circle_filled(egui::pos2(px, py), 1.6, fc);
            }

            // Camera viewport rectangle
            let cx0 = rect.left() + (cam_rect_world[0] / WORLD_W) * rect.width();
            let cy0 = rect.top() + (cam_rect_world[1] / WORLD_H) * rect.height();
            let cw = (cam_rect_world[2] / WORLD_W) * rect.width();
            let ch = (cam_rect_world[3] / WORLD_H) * rect.height();
            painter.rect_stroke(
                egui::Rect::from_min_size(egui::pos2(cx0, cy0), egui::vec2(cw, ch)),
                1.0,
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 170)),
            );

            // Mages + aim direction lines
            for m in &sim.mages {
                if !m.alive {
                    continue;
                }
                let px = rect.left() + (m.x / WORLD_W) * rect.width();
                let py = rect.top() + (m.y / WORLD_H) * rect.height();
                let ax = px + m.aim_angle.cos() * 10.0;
                let ay = py + m.aim_angle.sin() * 10.0;
                let c = egui::Color32::from_rgb(
                    (m.color[0] * 255.0) as u8,
                    (m.color[1] * 255.0) as u8,
                    (m.color[2] * 255.0) as u8,
                );
                painter.line_segment([egui::pos2(px, py), egui::pos2(ax, ay)], egui::Stroke::new(1.5_f32, c));
                painter.circle_filled(egui::pos2(px, py), 4.5, c);
            }
            let _ = league;
        });

    if ui_state.show_ai_vision && !sim.mages.is_empty() {
        let mid = ui_state.follow_mage.unwrap_or(0).min(sim.mages.len() - 1);
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(sim, mid, false, ui_state.tourney_score_a, ui_state.tourney_score_b, &mut obs);
        let mage_name = sim.mages[mid].name.clone();
        egui::Window::new(format!("AI Vision Inspector (V) — {mage_name}"))
            .default_width(280.0)
            .show(ctx, |ui| {
                let los = obs.scalar[OPP_BASE + 15] > 0.5;
                let opp_tel_len = (obs.scalar[OPP_BASE + 16] * crate::runes::MAX_SPELL_RUNES as f32).round() as i32;
                ui.horizontal(|ui| {
                    ui.colored_label(
                        if los { egui::Color32::LIGHT_GREEN } else { egui::Color32::LIGHT_RED },
                        if los { "Enemy LOS: CLEAR" } else { "Enemy LOS: BLOCKED" },
                    );
                    ui.label(format!("| Opp Weaving: {opp_tel_len} runes"));
                });
                ui.small("LocalGrid 16x12 (8ch): Gray=Wall | Blue=Water | Orange=Fire | Green=Acid/Lava | Yellow=Proj/Zone/Beam | Red=Enemy | Cyan=Cursor");
                let visible_proj = (0..8).filter(|&k| obs.scalar[PROJ_BASE + k * 8 + 4] > 0.0).count();
                ui.small(format!("Explicit Tracked Projectiles: {visible_proj}/8"));
                let (rect, _) = ui.allocate_exact_size(egui::vec2(256.0, 192.0), egui::Sense::hover());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(14, 16, 24));
                let cw = rect.width() / LOCAL_W as f32;
                let ch = rect.height() / LOCAL_H as f32;
                for ly in 0..LOCAL_H {
                    for lx in 0..LOCAL_W {
                        let c0 = obs.local_grid[local_idx(0, ly, lx)];
                        let c1 = obs.local_grid[local_idx(1, ly, lx)];
                        let c2 = obs.local_grid[local_idx(2, ly, lx)];
                        let c3 = obs.local_grid[local_idx(3, ly, lx)];
                        let c4 = obs.local_grid[local_idx(4, ly, lx)];
                        let c5 = obs.local_grid[local_idx(5, ly, lx)];
                        let c7 = obs.local_grid[local_idx(7, ly, lx)];
                        let c8 = obs.local_grid[local_idx(8, ly, lx)];
                        let col = if (lx == 7 || lx == 8) && (ly == 5 || ly == 6) {
                            egui::Color32::WHITE
                        } else if c7 > 0.5 {
                            egui::Color32::from_rgb(75, 240, 255)
                        } else if c5 < -0.5 {
                            egui::Color32::from_rgb(245, 65, 65)
                        } else if c5 > 0.5 {
                            egui::Color32::from_rgb(65, 245, 110)
                        } else if c4 > 0.15 {
                            egui::Color32::YELLOW
                        } else if c3 > 0.1 {
                            egui::Color32::from_rgb(110, 235, 85)
                        } else if c2 > 0.1 {
                            egui::Color32::from_rgb(255, 120, 35)
                        } else if c8 > 0.1 {
                            egui::Color32::from_rgb(55, 165, 255)
                        } else if c1 > 0.1 {
                            egui::Color32::from_rgb(135, 155, 180)
                        } else if c0 > 0.1 {
                            let v = (80.0 + c0 * 110.0) as u8;
                            egui::Color32::from_rgb(v, v, v + 10)
                        } else {
                            continue;
                        };
                        let r = egui::Rect::from_min_size(
                            egui::pos2(rect.left() + lx as f32 * cw, rect.top() + ly as f32 * ch),
                            egui::vec2(cw - 1.0, ch - 1.0),
                        );
                        painter.rect_filled(r, 1.0, col);
                    }
                }
            });
    }
}

fn draw_league_tab(ctx: &egui::Context, league: &mut LeagueManager, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading(format!(
            "League & Live Tournament — {} (Curriculum max {} runes)",
            league.status_label(),
            league.curriculum_max_runes()
        ));
        ui.horizontal(|ui| {
            if ui.button("Run 1 Parallel Training Gen").clicked() {
                ui_state.run_training_gen = true;
            }
            if ui.button("Run Sensei Warmup").clicked() {
                ui_state.run_sensei_warmup = true;
            }
            if ui.button("PBT Evolve Step").clicked() {
                league.pbt_evolve_step();
            }
            ui.separator();
            ui.checkbox(&mut ui_state.tournament_bo3, "Bo3 Format");
            if ui.selectable_label(ui_state.tournament_rotate_all_biomes, "All Maps").clicked() {
                ui_state.tournament_rotate_all_biomes = true;
            }
            if ui.selectable_label(!ui_state.tournament_rotate_all_biomes, "Lock Map").clicked() {
                ui_state.tournament_rotate_all_biomes = false;
            }
            if ui.button("Start Live Tournament (4 Mages)").clicked() {
                ui_state.start_live_tournament_req = true;
            }
            if ui_state.tournament.as_ref().map(|t| t.active).unwrap_or(false) {
                if ui.button("Watch Live").clicked() {
                    ui_state.tab = UiTab::Arena;
                }
                if ui.button("Skip Current Match").clicked() {
                    ui_state.skip_tournament_match_req = true;
                }
                if ui.button("Sim Rest of Tournament").clicked() {
                    ui_state.sim_rest_tournament_req = true;
                }
            }
        });

        ui.separator();
        ui.columns(2, |cols| {
            cols[0].strong("Elo Leaderboard (Free-Evolved Unique Mages)");
            let mut sorted: Vec<usize> = (0..league.agents.len()).collect();
            sorted.sort_by(|&a, &b| league.agents[b].elo.total_cmp(&league.agents[a].elo));
            egui::ScrollArea::vertical().show(&mut cols[0], |ui| {
                egui::Grid::new("elo_grid").striped(true).show(ui, |ui| {
                    ui.strong("Rank");
                    ui.strong("Mage");
                    ui.strong("Elo");
                    ui.strong("W/M");
                    ui.strong("Weaves");
                    ui.end_row();
                    for (rank, &aid) in sorted.iter().enumerate() {
                        let a = &league.agents[aid];
                        let col = egui::Color32::from_rgb(
                            (a.color[0] * 255.0) as u8,
                            (a.color[1] * 255.0) as u8,
                            (a.color[2] * 255.0) as u8,
                        );
                        ui.label(format!("#{}", rank + 1));
                        ui.colored_label(col, &a.name);
                        ui.label(format!("{:.0}", a.elo));
                        ui.label(format!("{}/{}", a.wins, a.matches));
                        ui.label(format!("{}", a.total_weaves));
                        ui.end_row();
                    }
                });
            });

            cols[1].strong("Live Tournament Bracket (4-Mage SF -> 3rd Place -> Grand Final)");
            if let Some(tourney) = &ui_state.tournament {
                egui::ScrollArea::vertical().show(&mut cols[1], |ui| {
                    for (idx, tm) in tourney.matches.iter().enumerate() {
                        let a = &league.agents[tm.a_id];
                        let b = &league.agents[tm.b_id];
                        let is_cur = tourney.active && idx == tourney.current_match;
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                let title = if is_cur {
                                    format!(">> {} (LIVE)", tm.round_name)
                                } else {
                                    tm.round_name.clone()
                                };
                                ui.colored_label(
                                    if is_cur { egui::Color32::GOLD } else { egui::Color32::WHITE },
                                    title,
                                );
                                ui.colored_label(
                                    egui::Color32::from_rgb(165, 215, 255),
                                    format!("· {}", tm.biome.name()),
                                );
                            });
                            let col_a = egui::Color32::from_rgb(
                                (a.color[0] * 255.0) as u8,
                                (a.color[1] * 255.0) as u8,
                                (a.color[2] * 255.0) as u8,
                            );
                            let col_b = egui::Color32::from_rgb(
                                (b.color[0] * 255.0) as u8,
                                (b.color[1] * 255.0) as u8,
                                (b.color[2] * 255.0) as u8,
                            );
                            ui.horizontal(|ui| {
                                ui.colored_label(col_a, format!("{} ({:.0})", a.name, a.elo));
                                ui.label("vs");
                                ui.colored_label(col_b, format!("{} ({:.0})", b.name, b.elo));
                            });
                            if let Some(wid) = tm.winner_id {
                                ui.colored_label(
                                    egui::Color32::LIGHT_GREEN,
                                    format!(
                                        "Winner: {} | Dmg: {:.0} vs {:.0} | Weaves: {} vs {}",
                                        league.agents[wid].name,
                                        tm.damage_a,
                                        tm.damage_b,
                                        tm.weaves_a,
                                        tm.weaves_b
                                    ),
                                );
                            }
                        });
                    }

                    // Champion Podium!
                    if let Some(c1) = tourney.champion_id {
                        ui.separator();
                        ui.heading("Champion Podium");
                        for (place, opt_id, col) in [
                            ("1st Place (Champion)", Some(c1), egui::Color32::GOLD),
                            ("2nd Place (Runner-Up)", tourney.runner_up_id, egui::Color32::LIGHT_GRAY),
                            ("3rd Place", tourney.third_place_id, egui::Color32::from_rgb(205, 130, 70)),
                        ] {
                            if let Some(id) = opt_id {
                                let ag = &league.agents[id];
                                ui.group(|ui| {
                                    ui.colored_label(col, format!("{place}: {} (Elo {:.0})", ag.name, ag.elo));
                                    for s in 0..4 {
                                        ui.small(format!("S{}: {}", s + 1, ag.grimoire.slots[s].display_formula()));
                                    }
                                });
                            }
                        }
                    }
                });
            } else {
                cols[1].label("Click 'Start Live Tournament (4 Mages)' to watch Semifinals and Grand Final match-by-match on the live arena!");
            }
        });
    });
}

fn draw_models_tab(ctx: &egui::Context, league: &mut LeagueManager, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Models & Train");
            ui.separator();
            if ui
                .button(
                    egui::RichText::new("Continue Training")
                        .strong()
                        .color(egui::Color32::from_rgb(110, 245, 160)),
                )
                .on_hover_text("Resume current/latest league and start TURBO TRAIN with auto-save")
                .clicked()
            {
                ui_state.continue_train_req = true;
            }
            if ui
                .button(
                    egui::RichText::new("Start Fresh (4 New Mages)")
                        .strong()
                        .color(egui::Color32::from_rgb(130, 210, 255)),
                )
                .on_hover_text("Start 4 fresh independent agents (Vaelor, Nyxis, Kaelen, Sorin) with BC warmup + TURBO TRAIN")
                .clicked()
            {
                ui_state.start_fresh_train_req = true;
            }
            if league.clones_detected_warning {
                if ui
                    .button(
                        egui::RichText::new("Diversify Clones")
                            .strong()
                            .color(egui::Color32::GOLD),
                    )
                    .clicked()
                {
                    ui_state.diversify_clones_req = true;
                }
            }
        });
        ui.separator();
        ui.columns(2, |cols| {
            // LEFT COLUMN: Save / Auto-Save + Fine-Tune Controls + Live Training Curves + Fighter Assignment
            egui::ScrollArea::vertical()
                .id_salt("models_left_scroll")
                .show(&mut cols[0], |ui| {
                    // 1. Save Active Model / Full League + Auto-Save
                    ui.group(|ui| {
                        ui.strong("1. Save Checkpoints (models/*.rfv2)");
                        ui.horizontal(|ui| {
                            ui.label("Name (auto .rfv2):");
                            ui.add(
                                egui::TextEdit::singleline(&mut ui_state.save_model_name)
                                    .hint_text("e.g. pro1 (blank = auto gen/elo)"),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Note:");
                            ui.text_edit_singleline(&mut ui_state.save_model_desc);
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Agent:");
                            egui::ComboBox::from_id_salt("save_agent_combo")
                                .width(150.0)
                                .selected_text(
                                    league
                                        .agents
                                        .get(ui_state.save_agent_idx)
                                        .map(|a| format!("{} ({:.0})", a.name, a.elo))
                                        .unwrap_or_else(|| "Top Agent".to_string()),
                                )
                                .show_ui(ui, |ui| {
                                    for (i, a) in league.agents.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut ui_state.save_agent_idx,
                                            i,
                                            format!("{} (Elo {:.0})", a.name, a.elo),
                                        );
                                    }
                                });
                            if ui
                                .button(
                                    egui::RichText::new("Save Active Model As...")
                                        .color(egui::Color32::LIGHT_GREEN),
                                )
                                .clicked()
                            {
                                ui_state.save_snapshot_req = true;
                            }
                            if ui
                                .button(
                                    egui::RichText::new("Save Full League As...")
                                        .color(egui::Color32::from_rgb(130, 210, 255)),
                                )
                                .clicked()
                            {
                                ui_state.save_league_req = true;
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut ui_state.auto_save_enabled, "Auto-Save every");
                            ui.add(
                                egui::DragValue::new(&mut ui_state.auto_save_every)
                                    .range(1..=200)
                                    .suffix(" updates"),
                            );
                            ui.small("(also on clean exit -> models/autosave_latest.rfv2)");
                        });
                    });

                    ui.add_space(6.0);

                    // 2. Live Training & Fine-Tuning Hyperparameters
                    ui.group(|ui| {
                        ui.strong("2. Training & Fine-Tuning Controls");
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Mode:");
                            for tm in [TrainMode::All, TrainMode::Bo3_1v1, TrainMode::Ffa4, TrainMode::Boss3v1, TrainMode::VsSensei, TrainMode::Drills] {
                                ui.selectable_value(&mut league.train_mode, tm, tm.label());
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Max Runes:");
                            for co in [
                                CurriculumOverride::Auto,
                                CurriculumOverride::Fixed(4),
                                CurriculumOverride::Fixed(8),
                                CurriculumOverride::Fixed(12),
                                CurriculumOverride::Fixed(16),
                            ] {
                                ui.selectable_value(&mut league.curriculum_override, co, co.label());
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Learning Rate:");
                            if ui
                                .add(
                                    egui::Slider::new(&mut league.global_lr, 1e-5..=2e-3)
                                        .logarithmic(true)
                                        .max_decimals(5),
                                )
                                .changed()
                            {
                                league.apply_global_hyperparams();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Entropy Coef:");
                            if ui
                                .add(
                                    egui::Slider::new(&mut league.global_entropy_coef, 0.0..=0.06)
                                        .max_decimals(4),
                                )
                                .changed()
                            {
                                league.apply_global_hyperparams();
                            }
                        });
                        ui.checkbox(
                            &mut ui_state.reset_optimizer_on_load,
                            "Reset optimizer (fine-tune) when loading checkpoint into Trainer",
                        );
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("Run 1 PPO Update").clicked() {
                                ui_state.run_training_gen = true;
                            }
                            if ui.button("Sensei Warmup").clicked() {
                                ui_state.run_sensei_warmup = true;
                            }
                            let turbo = ui_state.speed == SimSpeed::TurboTrain;
                            if ui
                                .button(if turbo { "Stop TURBO TRAIN" } else { "Start TURBO TRAIN" })
                                .clicked()
                            {
                                ui_state.speed = if turbo {
                                    SimSpeed::Normal
                                } else {
                                    SimSpeed::TurboTrain
                                };
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // 3. Live Training Curves (Reward, Policy Loss, Winrate vs Sensei, Mean Spell Length)
                    ui.group(|ui| {
                        ui.strong(format!(
                            "3. Live Training Metrics ({} updates | Sensei WR: {:.0}%)",
                            league.ppo_updates,
                            league.last_sensei_winrate * 100.0
                        ));
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width().max(260.0), 120.0),
                            egui::Sense::hover(),
                        );
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(16, 20, 30));
                        let hist = &league.train_history;
                        if hist.len() >= 2 {
                            let n = (hist.len() - 1) as f32;
                            let draw_series = |vals: Vec<f32>, col: egui::Color32| {
                                let lo = vals.iter().copied().fold(f32::MAX, f32::min);
                                let hi = vals.iter().copied().fold(f32::MIN, f32::max);
                                let span = (hi - lo).max(1e-4);
                                let pts: Vec<egui::Pos2> = vals
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &v)| {
                                        let x = rect.left() + (i as f32 / n) * rect.width();
                                        let y = rect.bottom()
                                            - ((v - lo) / span).clamp(0.0, 1.0) * (rect.height() - 10.0)
                                            - 5.0;
                                        egui::pos2(x, y)
                                    })
                                    .collect();
                                painter.add(egui::Shape::line(pts, egui::Stroke::new(1.8_f32, col)));
                            };
                            draw_series(
                                hist.iter().map(|p| p.mean_reward).collect(),
                                egui::Color32::from_rgb(100, 240, 140),
                            );
                            draw_series(
                                hist.iter().map(|p| p.policy_loss).collect(),
                                egui::Color32::from_rgb(255, 130, 110),
                            );
                            draw_series(
                                hist.iter().map(|p| p.winrate_vs_sensei).collect(),
                                egui::Color32::GOLD,
                            );
                            draw_series(
                                hist.iter().map(|p| p.mean_spell_len).collect(),
                                egui::Color32::from_rgb(110, 210, 255),
                            );
                        } else {
                            painter.text(
                                rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "Press TURBO TRAIN or Run 1 PPO Update to plot live metrics",
                                egui::FontId::proportional(12.0),
                                egui::Color32::GRAY,
                            );
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(egui::Color32::from_rgb(100, 240, 140), "Reward");
                            ui.colored_label(egui::Color32::from_rgb(255, 130, 110), "PLoss");
                            ui.colored_label(egui::Color32::GOLD, "SenseiWR");
                            ui.colored_label(egui::Color32::from_rgb(110, 210, 255), "AvgSpellLen");
                        });
                    });

                    ui.add_space(6.0);

                    // 4. Arena Fighter Slot Controllers (without overwriting Trainer)
                    ui.group(|ui| {
                        ui.strong("4. Arena Fighter Slots (Model vs Model / vs Sensei / Play P1)");
                        for slot in 0..4 {
                            let current_label = ui_state.fighter_controllers[slot]
                                .badge(league, &ui_state.loaded_models);
                            ui.horizontal(|ui| {
                                ui.label(format!("Fighter {}:", slot + 1));
                                egui::ComboBox::from_id_salt(format!("fighter_ctrl_{slot}"))
                                    .selected_text(current_label)
                                    .show_ui(ui, |ui| {
                                        for tier in SenseiTier::ALL {
                                            if ui
                                                .selectable_label(
                                                    ui_state.fighter_controllers[slot]
                                                        == FighterController::SenseiTier(tier),
                                                    tier.name(),
                                                )
                                                .clicked()
                                            {
                                                ui_state.fighter_controllers[slot] =
                                                    FighterController::SenseiTier(tier);
                                            }
                                        }
                                        if slot == 0
                                            && ui
                                                .selectable_label(
                                                    ui_state.fighter_controllers[slot]
                                                        == FighterController::HumanP1,
                                                    "Human P1 (Keyboard + Mouse)",
                                                )
                                                .clicked()
                                        {
                                            ui_state.fighter_controllers[slot] =
                                                FighterController::HumanP1;
                                            ui_state.selected_mode = ArenaMode::PlayP1;
                                        }
                                        ui.separator();
                                        for (ai, ag) in league.agents.iter().enumerate() {
                                            let lbl = format!(
                                                "Trainer NN: {} (Gen {}, Elo {:.0})",
                                                ag.name, ag.generation, ag.elo
                                            );
                                            if ui
                                                .selectable_label(
                                                    ui_state.fighter_controllers[slot]
                                                        == FighterController::NeuralNet(ai),
                                                    lbl,
                                                )
                                                .clicked()
                                            {
                                                ui_state.fighter_controllers[slot] =
                                                    FighterController::NeuralNet(ai);
                                            }
                                        }
                                        if !ui_state.loaded_models.is_empty() {
                                            ui.separator();
                                            for (mi, md) in ui_state.loaded_models.iter().enumerate() {
                                                let lbl = format!(
                                                    "Loaded: {} (Gen {}, Elo {:.0})",
                                                    md.name, md.generation, md.elo
                                                );
                                                if ui
                                                    .selectable_label(
                                                        ui_state.fighter_controllers[slot]
                                                            == FighterController::LoadedModel(mi),
                                                        lbl,
                                                    )
                                                    .clicked()
                                                {
                                                    ui_state.fighter_controllers[slot] =
                                                        FighterController::LoadedModel(mi);
                                                }
                                            }
                                        }
                                    });
                            });
                        }
                        if ui.button("Apply Fighters & Watch Arena").clicked() {
                            ui_state.reset_requested = true;
                            ui_state.tab = UiTab::Arena;
                        }
                    });
                });

            // RIGHT COLUMN: Checkpoints in models/ with Load & Resume Training, Assign F1..F4, Import, Rename, Delete
            cols[1].horizontal_wrapped(|ui| {
                ui.strong(format!("Checkpoints in models/ ({})", ui_state.checkpoint_metas.len()));
                if ui.button("Refresh").clicked() {
                    ui_state.refresh_models_req = true;
                }
                if ui.button("Import File...").clicked() {
                    ui_state.load_dialog_req = true;
                }
            });
            cols[1].horizontal(|ui| {
                ui.label("Path:");
                ui.text_edit_singleline(&mut ui_state.manual_load_path);
                if ui.button("Load & Resume Path").clicked() {
                    ui_state.load_manual_req = true;
                }
            });
            if !ui_state.last_eval_summary.is_empty() {
                cols[1].colored_label(egui::Color32::GOLD, &ui_state.last_eval_summary);
            }
            cols[1].separator();

            egui::ScrollArea::vertical()
                .id_salt("models_right_scroll")
                .show(&mut cols[1], |ui| {
                    if ui_state.checkpoint_metas.is_empty() {
                        ui.label("No .rfv2 checkpoints in models/ yet. Click 'Save Active Model As...' or run TURBO TRAIN.");
                    }
                    let metas = ui_state.checkpoint_metas.clone();
                    for meta in metas {
                        let Some(path) = meta.file_path.clone() else {
                            continue;
                        };
                        let fname = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("checkpoint.rfv2")
                            .to_string();
                        ui.group(|ui| {
                            ui.horizontal_wrapped(|ui| {
                                let is_auto = fname.starts_with("autosave_") || fname.starts_with("best_champion");
                                let origin_tag = if is_auto { "[AUTO]" } else { "[MANUAL]" };
                                let origin_col = if is_auto { egui::Color32::from_rgb(180, 180, 200) } else { egui::Color32::from_rgb(120, 240, 170) };
                                ui.colored_label(origin_col, origin_tag);
                                let kind_col = match meta.kind {
                                    CheckpointKind::FullLeague => egui::Color32::from_rgb(130, 210, 255),
                                    CheckpointKind::SingleModel => egui::Color32::from_rgb(255, 200, 110),
                                };
                                ui.colored_label(kind_col, format!("[{}]", meta.kind.badge()));
                                ui.strong(&meta.name);
                                ui.small(format!("({})", fname));
                            });
                            ui.small(format!(
                                "Gen {} · {:.1}k steps · Sim {} · {} upd · Elo {:.0} · MaxRunes {} · {:.0} KB · {}",
                                meta.generation,
                                meta.total_env_steps as f64 / 1000.0,
                                format_sim_time(meta.total_sim_ticks),
                                meta.ppo_updates,
                                meta.elo,
                                meta.curriculum_max_runes,
                                meta.file_size_bytes as f64 / 1024.0,
                                meta.saved_at
                            ));
                            if !meta.description.is_empty() {
                                ui.small(format!("Note: {}", meta.description));
                            }

                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(
                                        egui::RichText::new("Load & Resume Training")
                                            .strong()
                                            .color(egui::Color32::from_rgb(110, 245, 160)),
                                    )
                                    .clicked()
                                {
                                    ui_state.resume_checkpoint_req = Some(path.clone());
                                }
                                for slot in 0..4 {
                                    if ui
                                        .small_button(format!("F{}", slot + 1))
                                        .on_hover_text(format!("Assign to Fighter {} (no trainer overwrite)", slot + 1))
                                        .clicked()
                                    {
                                        ui_state.assign_checkpoint_req = Some((path.clone(), slot));
                                    }
                                }
                                if ui.small_button("Rename").clicked() {
                                    ui_state.rename_target_path = Some(path.clone());
                                    ui_state.rename_input = path
                                        .file_stem()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("model")
                                        .to_string();
                                }
                                if ui
                                    .small_button(
                                        egui::RichText::new("Run 30-Match Eval").color(egui::Color32::GOLD),
                                    )
                                    .clicked()
                                {
                                    ui_state.eval_checkpoint_req = Some(path.clone());
                                }
                                if ui
                                    .small_button(
                                        egui::RichText::new("Delete").color(egui::Color32::from_rgb(255, 120, 110)),
                                    )
                                    .clicked()
                                {
                                    ui_state.delete_checkpoint_req = Some(path.clone());
                                }
                            });

                            if ui_state.rename_target_path.as_ref() == Some(&path) {
                                ui.horizontal(|ui| {
                                    ui.label("New filename:");
                                    ui.text_edit_singleline(&mut ui_state.rename_input);
                                    if ui.small_button("OK").clicked() {
                                        let new_name = ui_state.rename_input.trim().to_string();
                                        if !new_name.is_empty() {
                                            ui_state.rename_confirm_req = Some((path.clone(), new_name));
                                        }
                                        ui_state.rename_target_path = None;
                                    }
                                    if ui.small_button("Cancel").clicked() {
                                        ui_state.rename_target_path = None;
                                    }
                                });
                            }
                        });
                        ui.add_space(4.0);
                    }
                });
        });
    });
}

fn draw_analytics_tab(ctx: &egui::Context, league: &LeagueManager) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Meta-Analytics, Elo Progression & Elemental Fusion Leaderboard");
        ui.label(format!(
            "Last PPO Update — Policy Loss: {:.4} | Value Loss: {:.4} | Entropy: {:.4} | Grad Norm: {:.4}",
            league.last_ppo_stats.policy_loss,
            league.last_ppo_stats.value_loss,
            league.last_ppo_stats.entropy,
            league.last_ppo_stats.grad_norm
        ));

        ui.separator();
        ui.strong("Elo Progression (Top Elo = Gold, Avg Elo = Cyan)");
        let (rect, _) = ui.allocate_exact_size(egui::vec2(620.0, 180.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 22, 34));
        if league.elo_history.len() >= 2 {
            let max_g = league.elo_history.last().unwrap().0.max(1) as f32;
            let min_e = 850.0_f32;
            let max_e = league
                .elo_history
                .iter()
                .map(|x| x.1)
                .fold(1200.0_f32, f32::max);
            let span_e = (max_e - min_e).max(50.0);

            let map_pt = |g: u32, e: f32| {
                let x = rect.left() + (g as f32 / max_g) * rect.width();
                let y = rect.bottom() - ((e - min_e) / span_e).clamp(0.0, 1.0) * rect.height();
                egui::pos2(x, y)
            };
            for w in league.elo_history.windows(2) {
                painter.line_segment(
                    [map_pt(w[0].0, w[0].1), map_pt(w[1].0, w[1].1)],
                    egui::Stroke::new(2.0_f32, egui::Color32::GOLD),
                );
                painter.line_segment(
                    [map_pt(w[0].0, w[0].2), map_pt(w[1].0, w[1].2)],
                    egui::Stroke::new(1.5_f32, egui::Color32::LIGHT_BLUE),
                );
            }
        }

        ui.separator();
        ui.strong("Single-Spell Elemental Fusion Hit Parade");
        let weaves = [
            WeaveType::BlueFireJet,
            WeaveType::MagmaBoulder,
            WeaveType::CryoWall,
            WeaveType::StormArc,
            WeaveType::OrbitalSingularity,
            WeaveType::PrismaticDome,
        ];
        let max_w = league.weave_totals.iter().copied().max().unwrap_or(1).max(1) as f32;
        let avg_len = if league.total_live_casts > 0 {
            league.total_live_spell_len as f64 / league.total_live_casts as f64
        } else {
            0.0
        };
        let r1_wr = if league.bo3_r1_games > 0 {
            100.0 * league.bo3_r1_wins as f64 / league.bo3_r1_games as f64
        } else {
            0.0
        };
        let ad_wr = if league.bo3_adapt_games > 0 {
            100.0 * league.bo3_adapt_wins as f64 / league.bo3_adapt_games as f64
        } else {
            0.0
        };
        ui.separator();
        ui.horizontal(|ui| {
            ui.strong(format!("Avg Woven Spell Length: {:.2} runes ({} casts)", avg_len, league.total_live_casts));
            ui.separator();
            ui.strong(format!("Bo3 Adaptation — R1 WR: {:.1}% | R2-3 WR: {:.1}%", r1_wr, ad_wr));
            ui.separator();
            ui.strong(format!("Simulated Time: {}", format_sim_time_long(league.total_sim_ticks)));
        });

        // Top 10 most-used runes across all 40 runes
        let mut r_pairs: Vec<(Rune, u32)> = Rune::ALL
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, league.rune_usage_totals[i]))
            .collect();
        r_pairs.sort_by(|a, b| b.1.cmp(&a.1));
        ui.horizontal_wrapped(|ui| {
            ui.strong("Top Runes:");
            for (r, cnt) in r_pairs.into_iter().take(10) {
                ui.small(format!("{}({})", r.name(), cnt));
            }
        });

        for (i, wt) in weaves.iter().enumerate() {
            let cnt = league.weave_totals[i];
            ui.horizontal(|ui| {
                ui.label(format!("{:<20}", wt.name()));
                ui.add(
                    egui::ProgressBar::new(cnt as f32 / max_w)
                        .desired_width(340.0)
                        .text(format!("{cnt} casts")),
                );
            });
        }
    });
}


fn rune_cat_badge(cat: RuneCategory) -> (&'static str, egui::Color32) {
    match cat {
        RuneCategory::Delivery => ("Delivery", egui::Color32::from_rgb(90, 175, 255)),
        RuneCategory::Trigger => ("Trigger", egui::Color32::from_rgb(240, 185, 70)),
        RuneCategory::Modifier => ("Modifier", egui::Color32::from_rgb(185, 130, 255)),
        RuneCategory::Elemental => ("Elemental", egui::Color32::from_rgb(255, 118, 78)),
        RuneCategory::Arcane => ("Arcane", egui::Color32::from_rgb(80, 235, 175)),
        RuneCategory::Manipulation => ("Manip", egui::Color32::from_rgb(235, 120, 200)),
    }
}

fn draw_grimoire_tab(ctx: &egui::Context, league: &LeagueManager, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Grimoire — 88-Rune Encyclopedia & Hall of Deadly Combos");
            ui.separator();
            ui.label("Search:");
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.grimoire_search)
                    .desired_width(160.0)
                    .hint_text("Fire, Heal, Prism..."),
            );
            if !ui_state.grimoire_search.is_empty() && ui.small_button("Clear").clicked() {
                ui_state.grimoire_search.clear();
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui.selectable_label(ui_state.grimoire_cat_filter.is_none(), "All (88)").clicked() {
                ui_state.grimoire_cat_filter = None;
            }
            for (cat, label) in [
                (RuneCategory::Delivery, "Delivery (14)"),
                (RuneCategory::Trigger, "Triggers (6)"),
                (RuneCategory::Modifier, "Modifiers (15)"),
                (RuneCategory::Elemental, "Elemental (19)"),
                (RuneCategory::Arcane, "Arcane (24)"),
                (RuneCategory::Manipulation, "Manipulation (10)"),
            ] {
                let sel = ui_state.grimoire_cat_filter == Some(cat);
                if ui.selectable_label(sel, label).clicked() {
                    ui_state.grimoire_cat_filter = Some(cat);
                }
            }
        });
        ui.separator();

        let total_rune_uses: u64 = league.rune_usage_totals.iter().map(|&c| c as u64).sum();
        let query = ui_state.grimoire_search.trim().to_lowercase();

        let avail_w = ui.available_width();
        let right_w = (avail_w * 0.34).clamp(280.0, 440.0);
        let left_w = (avail_w - right_w - 16.0).max(340.0);

        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(left_w);
                egui::ScrollArea::vertical()
                    .id_salt("grimoire_runes_scroll")
                    .show(ui, |ui| {
                        for &r in &Rune::ALL {
                            if let Some(cf) = ui_state.grimoire_cat_filter {
                                if r.category() != cf {
                                    continue;
                                }
                            }
                            let meta = r.meta();
                            if !query.is_empty()
                                && !r.name().to_lowercase().contains(&query)
                                && !meta.description.to_lowercase().contains(&query)
                                && !meta.synergy.to_lowercase().contains(&query)
                                && !r.resonance_desc().to_lowercase().contains(&query)
                            {
                                continue;
                            }
                            let (cat_lbl, cat_col) = rune_cat_badge(r.category());
                            let rcol = r.color();
                            let rc32 = egui::Color32::from_rgb(
                                (rcol[0] * 255.0) as u8,
                                (rcol[1] * 255.0) as u8,
                                (rcol[2] * 255.0) as u8,
                            );
                            let uses = league.rune_usage_totals[r as usize] as u64;
                            let pct = if total_rune_uses > 0 {
                                (uses as f64) * 100.0 / (total_rune_uses as f64)
                            } else {
                                0.0
                            };

                            let mut best_ag: Option<(usize, u32)> = None;
                            for aid in 0..4.min(league.agents.len()) {
                                let c = ui_state.session_agent_rune_counts[aid][r as usize];
                                if c > 0 && best_ag.map(|(_, bc)| c > bc).unwrap_or(true) {
                                    best_ag = Some((aid, c));
                                }
                            }

                            ui.group(|ui| {
                                ui.set_width(left_w - 18.0);
                                ui.horizontal_wrapped(|ui| {
                                    let _ = rc32;
                                    draw_runic_chip(ui, r, 1, false, 0.0);
                                    ui.colored_label(cat_col, format!("[{cat_lbl}]"));
                                    ui.small(format!("MP: {:.0}", r.base_mana()));
                                    if meta.cooldown != "-" {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 205, 110),
                                            format!("CD: {}", meta.cooldown),
                                        );
                                    }
                                    ui.separator();
                                    ui.small(format!("Ckpt: {} ({:.1}%)", uses, pct));
                                    if let Some((aid, cnt)) = best_ag {
                                        let ag = &league.agents[aid];
                                        let acol = egui::Color32::from_rgb(
                                            (ag.color[0] * 255.0) as u8,
                                            (ag.color[1] * 255.0) as u8,
                                            (ag.color[2] * 255.0) as u8,
                                        );
                                        ui.colored_label(acol, format!("Top: {} ({})", ag.name, cnt));
                                    }
                                });
                                ui.label(meta.description);
                                ui.colored_label(
                                    egui::Color32::from_rgb(165, 210, 235),
                                    format!("Synergy: {}", meta.synergy),
                                );
                                ui.colored_label(
                                    egui::Color32::from_rgb(255, 215, 115),
                                    format!("Resonance (×2→×4): {}", r.resonance_desc()),
                                );
                            });
                        }
                    });
            });

            ui.separator();

            ui.vertical(|ui| {
                ui.set_width(right_w);
                ui.strong(
                    egui::RichText::new("Hall of Deadly Combos (Top 10)")
                        .color(egui::Color32::GOLD),
                );
                ui.small("Tracked live during Arena & Tournament battles (0% headless overhead).");
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("hall_of_combos_scroll")
                    .show(ui, |ui| {
                        if ui_state.hall_of_combos.is_empty() {
                            ui.label("Watch live Arena or Tournament matches to populate your agents' deadliest cast combos!");
                        } else {
                            for (rank, rec) in ui_state.hall_of_combos.iter().take(10).enumerate() {
                                let acol = egui::Color32::from_rgb(
                                    (rec.author_color[0] * 255.0) as u8,
                                    (rec.author_color[1] * 255.0) as u8,
                                    (rec.author_color[2] * 255.0) as u8,
                                );
                                ui.group(|ui| {
                                    ui.set_width(right_w - 18.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.strong(format!("#{}", rank + 1));
                                        ui.colored_label(acol, &rec.author);
                                        ui.separator();
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 130, 110),
                                            format!("Max Dmg: {:.0}", rec.max_damage),
                                        );
                                        ui.small(format!("· {}x", rec.uses));
                                    });
                                    draw_runic_chain(ui, &rec.runes, (right_w - 34.0).max(160.0), false, true);
                                });
                            }
                        }
                    });
            });
        });
    });
}
