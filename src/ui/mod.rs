use crate::rl::{
    build_spatial_observation_into, local_idx, CheckpointKind, CheckpointMeta, CurriculumOverride,
    FighterController, LeagueManager, LiveTournament, ModelSnapshot, SpatialObservation, TrainMode,
    LOCAL_H, LOCAL_W, OPP_BASE,
};
use std::path::PathBuf;
use crate::runes::{Grimoire, OffHandMode, Rune, RuneCategory, WeaveType};
use crate::sim::{
    ArenaMode, Biome, Material, ParticleKind, SimState, TimeOfDay, Weather, GRID_H, GRID_W,
    MAGE_MAX_HP, MAGE_MAX_MANA, WORLD_H, WORLD_W,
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
    GrimoireForge,
    LeagueTournament,
    Models,
    Analytics,
}

pub struct UiState {
    pub tab: UiTab,
    pub speed: SimSpeed,
    pub turbo_live_preview: bool,
    pub turbo_steps_per_sec: f64,
    pub auto_camera: bool,
    pub reset_cam_req: bool,
    pub follow_mage: Option<usize>,
    pub minimap_jump: Option<(f32, f32)>,
    pub reset_requested: bool,
    pub selected_biome: Biome,
    pub selected_mode: ArenaMode,
    pub forge_grimoire: Grimoire,
    pub forge_active_slot: usize,
    pub apply_p1_grimoire: Option<ArenaMode>,
    pub run_training_gen: bool,
    pub run_sensei_warmup: bool,
    pub status_msg: String,
    pub p1_off_mode: OffHandMode,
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
    pub tourney_score_a: u8,
    pub tourney_score_b: u8,
    pub tourney_round: u8,
    pub show_ai_vision: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            tab: UiTab::Arena,
            speed: SimSpeed::Normal,
            turbo_live_preview: true,
            turbo_steps_per_sec: 0.0,
            auto_camera: true,
            reset_cam_req: false,
            follow_mage: None,
            minimap_jump: None,
            reset_requested: false,
            selected_biome: Biome::GrandMageSpire,
            selected_mode: ArenaMode::Duel1v1, // Default startup mode: 1v1 Duel!
            forge_grimoire: Grimoire::pyro_weaver(),
            forge_active_slot: 0,
            apply_p1_grimoire: None,
            run_training_gen: false,
            run_sensei_warmup: false,
            status_msg: String::new(),
            p1_off_mode: OffHandMode::Converge,
            loaded_models: Vec::new(),
            checkpoint_metas: Vec::new(),
            fighter_controllers: [
                FighterController::SenseiScript,
                FighterController::SenseiScript,
                FighterController::NeuralNet(2),
                FighterController::NeuralNet(3),
            ],
            save_model_name: "my_mage_v1".to_string(),
            save_model_desc: "Live 40-rune mage".to_string(),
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
            tourney_score_a: 0,
            tourney_score_b: 0,
            tourney_round: 1,
            show_ai_vision: false,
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
    // 1. Clean 2-Row Top Control Bar (zero clipping on 1280x720, 1366x768 & 1920x1080)
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        // ROW 1: Navigation tabs + always-visible Save/Load buttons + Active Trainer Badge
        ui.horizontal_wrapped(|ui| {
            ui.strong("RuneForge v2.2.0");
            ui.separator();

            for (tab, label) in [
                (UiTab::Arena, "Arena"),
                (UiTab::GrimoireForge, "Grimoire Forge"),
                (UiTab::LeagueTournament, "Tournament"),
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
                "Active: {} · Gen {} · {:.1}k steps · MaxRunes {}",
                league.active_checkpoint_name,
                league.generation,
                league.total_env_steps as f64 / 1000.0,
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
                        ArenaMode::PlayP1,
                        ArenaMode::Sandbox,
                        ArenaMode::Tournament,
                        ArenaMode::SenseiDojo,
                    ] {
                        if ui
                            .selectable_value(&mut ui_state.selected_mode, m, mode_name(m))
                            .clicked()
                        {
                            if m == ArenaMode::PlayP1 {
                                ui_state.fighter_controllers[0] = FighterController::HumanP1;
                            }
                            ui_state.reset_requested = true;
                        }
                    }
                });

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

            if ui.button("Sensei Warmup").clicked() {
                ui_state.run_sensei_warmup = true;
            }

            ui.separator();
            ui.checkbox(&mut ui_state.auto_camera, "Auto-Cam");
            if ui.button("Reset Cam").clicked() {
                ui_state.reset_cam_req = true;
            }
            ui.checkbox(&mut ui_state.show_ai_vision, "Vision(V)");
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

    // Prominent Toast Notification Banner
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
                                    "LIVE TOURNAMENT ({}) — {}: {} {} - {} {} (Round {})",
                                    if ui_state.tournament_bo3 { "Bo3" } else { "Bo1" },
                                    tm.round_name, a.name, ui_state.tourney_score_a, ui_state.tourney_score_b, b.name, ui_state.tourney_round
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
        UiTab::GrimoireForge => draw_grimoire_forge(ctx, ui_state),
        UiTab::LeagueTournament => draw_league_tab(ctx, league, ui_state),
        UiTab::Models => draw_models_tab(ctx, league, ui_state),
        UiTab::Analytics => draw_analytics_tab(ctx, league),
    }
}

fn draw_arena_overlay(
    ctx: &egui::Context,
    sim: &SimState,
    league: &LeagueManager,
    ui_state: &mut UiState,
    cam_rect_world: [f32; 4],
) {
    egui::SidePanel::right("live_grimoires")
        .default_width(315.0)
        .show(ctx, |ui| {
            if ui_state.selected_mode == ArenaMode::PlayP1 {
                let mode_str = match ui_state.p1_off_mode {
                    OffHandMode::Converge => "CONVERGE (Dual-Weave)",
                    OffHandMode::Guard => "GUARD (Local Defense/Dash)",
                };
                ui.group(|ui| {
                    ui.strong("Play P1 Controls");
                    ui.small("A/D Move | W/Space Jump | Mouse Aim");
                    ui.small("Main: LMB (S1) / Q (S2) | Off: RMB (S3) / E (S4)");
                    ui.colored_label(
                        egui::Color32::LIGHT_BLUE,
                        format!("Shift Off-Hand Mode: {mode_str}"),
                    );
                });
                ui.separator();
            }

            ui.horizontal(|ui| {
                ui.heading("Live Mages");
                if ui_state.follow_mage.is_some() && ui.small_button("Unfollow").clicked() {
                    ui_state.follow_mage = None;
                }
            });

            // ScrollArea ensures M4 never clips in 4-Mage FFA / 2v2!
            egui::ScrollArea::vertical()
                .id_salt("mages_scroll")
                .max_height(350.0)
                .show(ui, |ui| {
                    for m in &sim.mages {
                        let col = egui::Color32::from_rgb(
                            (m.color[0] * 255.0) as u8,
                            (m.color[1] * 255.0) as u8,
                            (m.color[2] * 255.0) as u8,
                        );
                        let is_followed = ui_state.follow_mage == Some(m.id);
                        let frame = egui::Frame::group(ui.style()).stroke(if is_followed {
                            egui::Stroke::new(1.5_f32, egui::Color32::GOLD)
                        } else {
                            ui.style().visuals.widgets.noninteractive.bg_stroke
                        });
                        frame.show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(
                                        is_followed,
                                        egui::RichText::new(format!(
                                            "{} {}",
                                            m.name,
                                            if m.alive { "" } else { "(KO)" }
                                        ))
                                        .color(col)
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
                                ui.small(
                                    egui::RichText::new(&m.controller_label)
                                        .color(egui::Color32::LIGHT_GRAY),
                                );
                            });

                            // HP Bar: Green > 60%, Yellow 30..60%, Red < 30%
                            let hp_frac = (m.hp / MAGE_MAX_HP).clamp(0.0, 1.0);
                            let hp_col = if hp_frac > 0.6 {
                                egui::Color32::from_rgb(52, 195, 88)
                            } else if hp_frac > 0.3 {
                                egui::Color32::from_rgb(230, 190, 48)
                            } else {
                                egui::Color32::from_rgb(225, 62, 58)
                            };
                            ui.add(
                                egui::ProgressBar::new(hp_frac)
                                    .fill(hp_col)
                                    .text(format!("HP {:.0}/{:.0}", m.hp, MAGE_MAX_HP)),
                            );

                            // Mana Bar: Rich Blue/Cyan
                            let mana_frac = (m.mana / MAGE_MAX_MANA).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(mana_frac)
                                    .fill(egui::Color32::from_rgb(42, 148, 238))
                                    .text(format!(
                                        "Mana {:.0} {}",
                                        m.mana,
                                        if m.grounded { "(+22/s)" } else { "(+9/s)" }
                                    )),
                            );

                            // Shield Overlay Bar when active (Gold/White)
                            if m.statuses.shield_hp > 0.5 {
                                let sh_frac = (m.statuses.shield_hp / 130.0).clamp(0.0, 1.0);
                                ui.add(
                                    egui::ProgressBar::new(sh_frac)
                                        .fill(egui::Color32::from_rgb(245, 224, 130))
                                        .text(format!("Shield {:.0}", m.statuses.shield_hp)),
                                );
                            }

                            // Live 40-Rune Weaving Buffers (Main & Off Hands) + Last 3 Cast Spells
                            ui.small(
                                egui::RichText::new(format!("R-Live: {}", m.main_buf.display_live()))
                                    .color(egui::Color32::from_rgb(255, 200, 110)),
                            );
                            ui.small(
                                egui::RichText::new(format!("L-Live: {}", m.off_buf.display_live()))
                                    .color(egui::Color32::from_rgb(115, 215, 255)),
                            );
                            if !m.cast_history.is_empty() {
                                let recent: Vec<&str> = m.cast_history.iter().rev().take(3).map(|s| s.as_str()).collect();
                                ui.small(
                                    egui::RichText::new(format!("Recent: {}", recent.join(" | ")))
                                        .color(egui::Color32::from_rgb(165, 170, 185)),
                                );
                            }
                        });
                    }
                });

            ui.separator();
            ui.strong("Combat Events (Newest First)");
            egui::ScrollArea::vertical()
                .id_salt("events_scroll")
                .max_height(130.0)
                .show(ui, |ui| {
                    for ev in sim.combat_log.iter().rev().take(25) {
                        let c = egui::Color32::from_rgb(
                            (ev.color[0] * 255.0) as u8,
                            (ev.color[1] * 255.0) as u8,
                            (ev.color[2] * 255.0) as u8,
                        );
                        ui.colored_label(c, format!("[{:.1}s] {}", ev.time, ev.text));
                    }
                });

            ui.separator();
            ui.strong("Arena Minimap (Click to Pan)");
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(290.0, 145.0), egui::Sense::click_and_drag());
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
                let opp_tel_len = (obs.scalar[OPP_BASE + 16] * 8.0).round() as i32;
                ui.horizontal(|ui| {
                    ui.colored_label(
                        if los { egui::Color32::LIGHT_GREEN } else { egui::Color32::LIGHT_RED },
                        if los { "Enemy LOS: CLEAR" } else { "Enemy LOS: BLOCKED" },
                    );
                    ui.label(format!("| Opp Weaving: {opp_tel_len} runes"));
                });
                ui.small("LocalGrid 15x11: Gray=Wall | Blue=Water/Metal | Orange=Hazard | Yellow=Proj | Red=Enemy");
                let (rect, _) = ui.allocate_exact_size(egui::vec2(240.0, 176.0), egui::Sense::hover());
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
                        let c5 = obs.local_grid[local_idx(5, ly, lx)];
                        let col = if lx == 7 && ly == 5 {
                            egui::Color32::WHITE
                        } else if c5 < -0.5 {
                            egui::Color32::from_rgb(245, 65, 65)
                        } else if c5 > 0.5 {
                            egui::Color32::from_rgb(65, 245, 110)
                        } else if c3 > 0.2 {
                            egui::Color32::YELLOW
                        } else if c2 > 0.1 {
                            egui::Color32::from_rgb(255, 120, 35)
                        } else if c1 > 0.1 {
                            egui::Color32::from_rgb(55, 165, 255)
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

fn draw_grimoire_forge(ctx: &egui::Context, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Grimoire Forge — Free Dual-Hand 40-Rune Spellcrafter");
        ui.horizontal(|ui| {
            if ui.button("Randomize Free Grimoire").clicked() {
                let mut rng = rand::thread_rng();
                ui_state.forge_grimoire = Grimoire::random_free(&mut rng, 5);
            }
            ui.separator();
            if ui.button("Test in Sandbox").clicked() {
                ui_state.apply_p1_grimoire = Some(ArenaMode::Sandbox);
                ui_state.tab = UiTab::Arena;
            }
            if ui.button("Fight Top AI (Play P1)").clicked() {
                ui_state.apply_p1_grimoire = Some(ArenaMode::PlayP1);
                ui_state.tab = UiTab::Arena;
            }
        });

        ui.separator();
        ui.columns(2, |cols| {
            cols[0].strong("Main Hand (Slots 1–2) & Off Hand (Slots 3–4)");
            for s in 0..4 {
                let hand_label = if s < 2 {
                    format!("Main Hand — Slot {}", s + 1)
                } else {
                    format!("Off Hand — Slot {}", s + 1)
                };
                let selected = ui_state.forge_active_slot == s;
                cols[0].group(|ui| {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(selected, &hand_label).clicked() {
                            ui_state.forge_active_slot = s;
                        }
                        if ui.small_button("Pop").clicked() {
                            ui_state.forge_grimoire.slots[s].runes.pop();
                        }
                        if ui.small_button("Clear").clicked() {
                            ui_state.forge_grimoire.slots[s].runes.clear();
                        }
                    });
                    ui.label(ui_state.forge_grimoire.slots[s].display_formula());
                    match ui_state.forge_grimoire.slots[s].compile() {
                        Ok(comp) => {
                            ui.colored_label(
                                egui::Color32::LIGHT_GREEN,
                                format!(
                                    "Valid | Mana: {:.1} | CD: {:.2}s | Recoil: {:.0}",
                                    comp.mana_cost, comp.cooldown, comp.recoil
                                ),
                            );
                        }
                        Err(err) => {
                            ui.colored_label(
                                egui::Color32::LIGHT_RED,
                                format!("Grammar Error: {err:?}"),
                            );
                        }
                    }
                });
            }

            cols[0].separator();
            cols[0].strong("Detected Dual-Cast Weaving Resonances:");
            let weaves = ui_state.forge_grimoire.weave_synergies();
            if weaves.is_empty() {
                cols[0].label("Pair compatible elements across Main & Off hands (Fire+Wind, Earth+Fire, Water+Ice, Water+Lightning, GravityWell+Earth, Shield+Reflect).");
            } else {
                for (ms, os, wt) in weaves {
                    cols[0].colored_label(
                        egui::Color32::GOLD,
                        format!("Slot {} + Slot {} => {} (+15% Resonance)", ms + 1, os + 1, wt.name()),
                    );
                }
            }

            cols[1].strong(format!(
                "40-Rune Palette (Appending to Slot {})",
                ui_state.forge_active_slot + 1
            ));
            let categories = [
                (RuneCategory::Delivery, "1. Delivery (8)"),
                (RuneCategory::Trigger, "2. Triggers (5)"),
                (RuneCategory::Modifier, "3. Modifiers (9)"),
                (RuneCategory::Elemental, "4. Elemental & Force (10)"),
                (RuneCategory::Arcane, "5. Arcane, Sustain & Utility (8)"),
            ];
            egui::ScrollArea::vertical().show(&mut cols[1], |ui| {
                for (cat, title) in categories {
                    ui.strong(title);
                    ui.horizontal_wrapped(|ui| {
                        for r in Rune::ALL.iter().copied().filter(|r| r.category() == cat) {
                            let c = r.color();
                            let col = egui::Color32::from_rgb(
                                (c[0] * 255.0) as u8,
                                (c[1] * 255.0) as u8,
                                (c[2] * 255.0) as u8,
                            );
                            if ui.button(egui::RichText::new(r.name()).color(col)).clicked() {
                                let slot = &mut ui_state.forge_grimoire.slots[ui_state.forge_active_slot];
                                if slot.runes.len() < 8 {
                                    slot.runes.push(r);
                                }
                            }
                        }
                    });
                    ui.add_space(6.0);
                }
            });
        });
    });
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
                    ui.strong("Style Tag");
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
                        ui.small(a.grimoire.dynamic_style_tag());
                        ui.label(format!("{:.0}", a.elo));
                        ui.label(format!("{}/{}", a.wins, a.matches));
                        ui.label(format!("{}", a.total_weaves));
                        ui.end_row();
                    }
                });
            });

            cols[1].strong("Live Tournament Bracket (4-Mage SF -> Grand Final)");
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
                            });
                            ui.label(format!(
                                "{} ({:.0})  vs  {} ({:.0})",
                                a.name, a.elo, b.name, b.elo
                            ));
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
                cols[1].label("Click 'Start Live Tournament (8 Mages)' to watch Quarterfinals, Semifinals, and Grand Final match-by-match on the live arena!");
            }
        });
    });
}

fn draw_models_tab(ctx: &egui::Context, league: &mut LeagueManager, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Models & Train — Save, Resume Training & Fine-Tune Controls");
        ui.columns(2, |cols| {
            // LEFT COLUMN: Save / Auto-Save + Fine-Tune Controls + Live Training Curves + Fighter Assignment
            egui::ScrollArea::vertical()
                .id_salt("models_left_scroll")
                .show(&mut cols[0], |ui| {
                    // 1. Save Active Model / Full League + Auto-Save
                    ui.group(|ui| {
                        ui.strong("1. Save Checkpoints (models/*.rfv2)");
                        ui.horizontal(|ui| {
                            ui.label("Name:");
                            ui.text_edit_singleline(&mut ui_state.save_model_name);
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
                            for tm in [TrainMode::All, TrainMode::Bo3_1v1, TrainMode::Ffa4, TrainMode::VsSensei] {
                                ui.selectable_value(&mut league.train_mode, tm, tm.label());
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Max Runes:");
                            for co in [
                                CurriculumOverride::Auto,
                                CurriculumOverride::Fixed(3),
                                CurriculumOverride::Fixed(5),
                                CurriculumOverride::Fixed(8),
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
                                        if ui
                                            .selectable_label(
                                                ui_state.fighter_controllers[slot]
                                                    == FighterController::SenseiScript,
                                                "Sensei Script (Live 40-Rune)",
                                            )
                                            .clicked()
                                        {
                                            ui_state.fighter_controllers[slot] =
                                                FighterController::SenseiScript;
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
                                "Gen {} · {:.1}k steps · {} upd · Elo {:.0} · MaxRunes {} · {:.0} KB · {}",
                                meta.generation,
                                meta.total_env_steps as f64 / 1000.0,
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
        ui.heading("Meta-Analytics, Elo Progression & Dual-Cast Weaving Leaderboard");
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
        ui.strong("Dual-Cast Weaving Hit Parade");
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
