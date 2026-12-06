use crate::rl::{build_spatial_observation_into, local_idx, FighterController, LeagueManager, LiveTournament, ModelSnapshot, SpatialObservation, LOCAL_H, LOCAL_W, OPP_BASE};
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
    // Models & Controllers
    pub loaded_models: Vec<ModelSnapshot>,
    pub fighter_controllers: [FighterController; 4],
    pub save_model_name: String,
    pub save_agent_idx: usize,
    pub manual_load_path: String,
    pub refresh_models_req: bool,
    pub save_snapshot_req: bool,
    pub load_dialog_req: bool,
    pub load_manual_req: bool,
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
            fighter_controllers: [
                FighterController::SenseiScript,
                FighterController::SenseiScript,
                FighterController::NeuralNet(2),
                FighterController::NeuralNet(3),
            ],
            save_model_name: "champion_v1".to_string(),
            save_agent_idx: 0,
            manual_load_path: String::new(),
            refresh_models_req: true,
            save_snapshot_req: false,
            load_dialog_req: false,
            load_manual_req: false,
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
    // 1. Top Control Bar
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("RuneForge v2.0");
            ui.separator();

            for (tab, label) in [
                (UiTab::Arena, "Arena"),
                (UiTab::GrimoireForge, "Grimoire Forge"),
                (UiTab::LeagueTournament, "League & Tournament"),
                (UiTab::Models, "Models"),
                (UiTab::Analytics, "Analytics"),
            ] {
                if ui.selectable_label(ui_state.tab == tab, label).clicked() {
                    ui_state.tab = tab;
                }
            }

            ui.separator();
            for speed in [
                SimSpeed::Pause,
                SimSpeed::Quarter,
                SimSpeed::Half,
                SimSpeed::Normal,
                SimSpeed::Double,
                SimSpeed::FiveX,
                SimSpeed::TurboTrain,
            ] {
                if ui
                    .selectable_label(ui_state.speed == speed, speed.label())
                    .clicked()
                {
                    ui_state.speed = speed;
                }
            }
            if ui_state.speed == SimSpeed::TurboTrain {
                ui.checkbox(&mut ui_state.turbo_live_preview, "Preview");
                ui.label(format!("{:.0} steps/s", ui_state.turbo_steps_per_sec));
            }

            ui.separator();
            egui::ComboBox::from_id_salt("mode_combo")
                .selected_text(mode_name(ui_state.selected_mode))
                .show_ui(ui, |ui| {
                    for m in [
                        ArenaMode::Duel1v1,
                        ArenaMode::Ffa4,
                        ArenaMode::Team2v2,
                        ArenaMode::Tournament,
                        ArenaMode::Sandbox,
                        ArenaMode::SenseiDojo,
                        ArenaMode::PlayP1,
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
            if ui.button(format!("Time: {tod_label}")).clicked() {
                sim.time_of_day = match sim.time_of_day {
                    TimeOfDay::Day => TimeOfDay::Dusk,
                    TimeOfDay::Dusk => TimeOfDay::Night,
                    TimeOfDay::Night => TimeOfDay::Day,
                };
            }
            let w_label = match sim.weather {
                Weather::Clear => "Clear",
                Weather::Rain => "Rain",
                Weather::Windstorm => "Windstorm",
                Weather::Ashfall => "Ashfall",
            };
            if ui.button(format!("Weather: {w_label}")).clicked() {
                sim.weather = match sim.weather {
                    Weather::Clear => Weather::Rain,
                    Weather::Rain => Weather::Windstorm,
                    Weather::Windstorm => Weather::Ashfall,
                    Weather::Ashfall => Weather::Clear,
                };
            }

            ui.separator();
            ui.checkbox(&mut ui_state.auto_camera, "Auto-Cam");
            ui.checkbox(&mut ui_state.show_ai_vision, "AI Vision (V)");
            if ui.button("Reset Cam (C)").clicked() {
                ui_state.reset_cam_req = true;
            }
            if ui.button("Reset Match").clicked() {
                ui_state.reset_requested = true;
            }

            ui.separator();
            // Clear Training Status Badge + Sensei Warmup Button
            let status_color = if league.generation == 0 && !league.sensei_pretrained {
                egui::Color32::from_rgb(240, 175, 80)
            } else {
                egui::Color32::from_rgb(95, 230, 140)
            };
            ui.colored_label(status_color, league.status_label());
            if ui.button("Run Sensei Warmup").clicked() {
                ui_state.run_sensei_warmup = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(format!("{:.1}s | {:.0} FPS", sim.time, fps));
            });
        });
    });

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
            if ui.button("Start Live Tournament (8 Mages)").clicked() {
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

            cols[1].strong("Live Tournament Bracket (QF -> SF -> Grand Final)");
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

fn draw_models_tab(ctx: &egui::Context, league: &LeagueManager, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Models & Checkpoints Manager + Honest Fighter Assignment");
        ui.horizontal(|ui| {
            if ui.button("Refresh models/").clicked() {
                ui_state.refresh_models_req = true;
            }
            if ui.button("Load External Model... (File Dialog)").clicked() {
                ui_state.load_dialog_req = true;
            }
            ui.label("or path:");
            ui.text_edit_singleline(&mut ui_state.manual_load_path);
            if ui.button("Load Path").clicked() {
                ui_state.load_manual_req = true;
            }
        });

        ui.horizontal(|ui| {
            ui.label("Save Agent:");
            egui::ComboBox::from_id_salt("save_agent_combo")
                .selected_text(
                    league
                        .agents
                        .get(ui_state.save_agent_idx)
                        .map(|a| a.name.as_str())
                        .unwrap_or("Agent 0"),
                )
                .show_ui(ui, |ui| {
                    for (i, a) in league.agents.iter().enumerate() {
                        ui.selectable_value(&mut ui_state.save_agent_idx, i, format!("{} (Elo {:.0})", a.name, a.elo));
                    }
                });
            ui.label("Snapshot Name:");
            ui.text_edit_singleline(&mut ui_state.save_model_name);
            if ui.button("Save Snapshot As...").clicked() {
                ui_state.save_snapshot_req = true;
            }
            if !ui_state.status_msg.is_empty() {
                ui.colored_label(egui::Color32::LIGHT_GREEN, &ui_state.status_msg);
            }
        });

        ui.separator();
        ui.columns(2, |cols| {
            // Left: Fighter Slot Assignment (Model A vs Model B, Model vs Sensei, Play P1 vs Model)
            cols[0].strong("Arena Fighter Controllers (No Hidden Fallbacks!)");
            for slot in 0..4 {
                let current_label = ui_state.fighter_controllers[slot]
                    .badge(league, &ui_state.loaded_models);
                cols[0].horizontal(|ui| {
                    ui.label(format!("Fighter {}:", slot + 1));
                    egui::ComboBox::from_id_salt(format!("fighter_ctrl_{slot}"))
                        .selected_text(current_label)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    ui_state.fighter_controllers[slot] == FighterController::SenseiScript,
                                    "Sensei Script (LOS-aware)",
                                )
                                .clicked()
                            {
                                ui_state.fighter_controllers[slot] = FighterController::SenseiScript;
                            }
                            if slot == 0
                                && ui
                                    .selectable_label(
                                        ui_state.fighter_controllers[slot] == FighterController::HumanP1,
                                        "Human P1 (Keyboard + Mouse)",
                                    )
                                    .clicked()
                            {
                                ui_state.fighter_controllers[slot] = FighterController::HumanP1;
                                ui_state.selected_mode = ArenaMode::PlayP1;
                            }
                            ui.separator();
                            for (ai, ag) in league.agents.iter().enumerate() {
                                let lbl = format!("League NN: {} (Gen {}, Elo {:.0})", ag.name, ag.generation, ag.elo);
                                if ui
                                    .selectable_label(
                                        ui_state.fighter_controllers[slot] == FighterController::NeuralNet(ai),
                                        lbl,
                                    )
                                    .clicked()
                                {
                                    ui_state.fighter_controllers[slot] = FighterController::NeuralNet(ai);
                                }
                            }
                            if !ui_state.loaded_models.is_empty() {
                                ui.separator();
                                for (mi, md) in ui_state.loaded_models.iter().enumerate() {
                                    let lbl = format!("Model: {} (Gen {}, Elo {:.0})", md.name, md.generation, md.elo);
                                    if ui
                                        .selectable_label(
                                            ui_state.fighter_controllers[slot] == FighterController::LoadedModel(mi),
                                            lbl,
                                        )
                                        .clicked()
                                    {
                                        ui_state.fighter_controllers[slot] = FighterController::LoadedModel(mi);
                                    }
                                }
                            }
                        });
                });
            }
            if cols[0].button("Apply Fighters & Start Match").clicked() {
                ui_state.reset_requested = true;
                ui_state.tab = UiTab::Arena;
            }

            // Right: Saved Models List
            cols[1].strong(format!("Saved Models in models/ ({})", ui_state.loaded_models.len()));
            egui::ScrollArea::vertical().show(&mut cols[1], |ui| {
                if ui_state.loaded_models.is_empty() {
                    ui.label("No .rfmodel.json files in models/ yet. Save a snapshot or click 'Load External Model...'.");
                }
                for md in &ui_state.loaded_models {
                    ui.group(|ui| {
                        ui.strong(format!("{} (Elo {:.0})", md.name, md.elo));
                        ui.small(format!(
                            "Gen {} | {} steps | Saved: {} | Sensei: {}",
                            md.generation, md.total_steps, md.saved_at, md.sensei_pretrained
                        ));
                        ui.small(format!(
                            "S1: {} | S3: {}",
                            md.grimoire.slots[0].display_formula(),
                            md.grimoire.slots[2].display_formula()
                        ));
                    });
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
