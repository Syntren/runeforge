use crate::rl::LeagueManager;
use crate::runes::{Grimoire, OffHandMode, Rune, RuneCategory, WeaveType};
use crate::sim::{
    ArenaMode, Biome, SimState, TimeOfDay, Weather, MAGE_MAX_HP, MAGE_MAX_MANA, WORLD_H, WORLD_W,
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
    Analytics,
}

pub struct UiState {
    pub tab: UiTab,
    pub speed: SimSpeed,
    pub turbo_live_preview: bool,
    pub turbo_steps_per_sec: f64,
    pub auto_camera: bool,
    pub reset_requested: bool,
    pub selected_biome: Biome,
    pub selected_mode: ArenaMode,
    pub forge_grimoire: Grimoire,
    pub forge_active_slot: usize,
    pub apply_p1_grimoire: Option<ArenaMode>,
    pub run_training_gen: bool,
    pub save_ckpt_req: bool,
    pub load_ckpt_req: bool,
    pub status_msg: String,
    pub p1_off_mode: OffHandMode,
    pub tournament_winner: Option<String>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            tab: UiTab::Arena,
            speed: SimSpeed::Normal,
            turbo_live_preview: true,
            turbo_steps_per_sec: 0.0,
            auto_camera: true,
            reset_requested: false,
            selected_biome: Biome::GrandMageSpire,
            selected_mode: ArenaMode::Ffa4,
            forge_grimoire: Grimoire::pyro_weaver(),
            forge_active_slot: 0,
            apply_p1_grimoire: None,
            run_training_gen: false,
            save_ckpt_req: false,
            load_ckpt_req: false,
            status_msg: String::new(),
            p1_off_mode: OffHandMode::Converge,
            tournament_winner: None,
        }
    }
}

fn mode_name(m: ArenaMode) -> &'static str {
    match m {
        ArenaMode::Ffa4 => "4-Mage FFA",
        ArenaMode::Team2v2 => "2v2 Team",
        ArenaMode::Duel1v1 => "1v1 Duel",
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
    fps: f32,
) {
    // 1. Top Control Bar
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("RuneForge");
            ui.separator();

            for (tab, label) in [
                (UiTab::Arena, "Arena"),
                (UiTab::GrimoireForge, "Grimoire Forge"),
                (UiTab::LeagueTournament, "League & Tournament"),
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
                        ArenaMode::Ffa4,
                        ArenaMode::Team2v2,
                        ArenaMode::Duel1v1,
                        ArenaMode::Tournament,
                        ArenaMode::Sandbox,
                        ArenaMode::SenseiDojo,
                        ArenaMode::PlayP1,
                    ] {
                        if ui
                            .selectable_value(&mut ui_state.selected_mode, m, mode_name(m))
                            .clicked()
                        {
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

            ui.checkbox(&mut ui_state.auto_camera, "Auto-Cam");
            if ui.button("Reset").clicked() {
                ui_state.reset_requested = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(format!(
                    "Gen {} | {:.1}s | {:.0} FPS",
                    league.generation, sim.time, fps
                ));
            });
        });
    });

    match ui_state.tab {
        UiTab::Arena => draw_arena_overlay(ctx, sim, ui_state),
        UiTab::GrimoireForge => draw_grimoire_forge(ctx, ui_state),
        UiTab::LeagueTournament => draw_league_tab(ctx, league, ui_state),
        UiTab::Analytics => draw_analytics_tab(ctx, league),
    }
}

fn draw_arena_overlay(ctx: &egui::Context, sim: &SimState, ui_state: &UiState) {
    // Live Grimoires & Event Feed side panel
    egui::SidePanel::right("live_grimoires")
        .default_width(295.0)
        .show(ctx, |ui| {
            if ui_state.selected_mode == ArenaMode::PlayP1 {
                let mode_str = match ui_state.p1_off_mode {
                    OffHandMode::Converge => "CONVERGE (Dual-Weave)",
                    OffHandMode::Guard => "GUARD (Local Defense/Dash)",
                };
                ui.group(|ui| {
                    ui.strong("Play P1 Controls");
                    ui.small("A/D Move | W/Space Jump | Mouse Aim");
                    ui.small("Main Hand: LMB (S1) / Q (S2)");
                    ui.small("Off Hand: RMB (S3) / E (S4) | LMB+RMB = Weave");
                    ui.colored_label(
                        egui::Color32::LIGHT_BLUE,
                        format!("Shift Off-Hand Mode: {mode_str}"),
                    );
                });
                ui.separator();
            }

            ui.heading("Live Mages & Grimoires");
            egui::ScrollArea::vertical()
                .max_height(380.0)
                .show(ui, |ui| {
                    for m in &sim.mages {
                        let col = egui::Color32::from_rgb(
                            (m.color[0] * 255.0) as u8,
                            (m.color[1] * 255.0) as u8,
                            (m.color[2] * 255.0) as u8,
                        );
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    col,
                                    format!(
                                        "M{} [{}] {}",
                                        m.id + 1,
                                        m.grimoire.name,
                                        if m.alive { "" } else { "(KO)" }
                                    ),
                                );
                            });
                            ui.add(
                                egui::ProgressBar::new((m.hp / MAGE_MAX_HP).clamp(0.0, 1.0))
                                    .text(format!("HP {:.0}/{:.0}", m.hp, MAGE_MAX_HP)),
                            );
                            ui.add(
                                egui::ProgressBar::new((m.mana / MAGE_MAX_MANA).clamp(0.0, 1.0))
                                    .text(format!(
                                        "Mana {:.0} {}",
                                        m.mana,
                                        if m.grounded { "(+22/s)" } else { "(+9/s)" }
                                    )),
                            );
                            for s in 0..4 {
                                let hand = if s < 2 { "R" } else { "L" };
                                let cd = m.cooldowns[s];
                                let cd_s = if cd > 0.05 {
                                    format!(" [{cd:.1}s]")
                                } else {
                                    " [RDY]".to_string()
                                };
                                ui.small(format!(
                                    "{hand}{}: {}{cd_s}",
                                    s + 1,
                                    m.grimoire.slots[s].display_formula()
                                ));
                            }
                        });
                    }
                });

            ui.separator();
            ui.strong("Combat Events");
            egui::ScrollArea::vertical()
                .max_height(150.0)
                .show(ui, |ui| {
                    for ev in sim.combat_log.iter().rev().take(12) {
                        let c = egui::Color32::from_rgb(
                            (ev.color[0] * 255.0) as u8,
                            (ev.color[1] * 255.0) as u8,
                            (ev.color[2] * 255.0) as u8,
                        );
                        ui.colored_label(c, format!("[{:.1}s] {}", ev.time, ev.text));
                    }
                });

            ui.separator();
            ui.strong("Arena Minimap (3200 x 1600)");
            let (rect, _) = ui.allocate_exact_size(egui::vec2(270.0, 135.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(16, 20, 32));
            for m in &sim.mages {
                if !m.alive {
                    continue;
                }
                let px = rect.left() + (m.x / WORLD_W) * rect.width();
                let py = rect.top() + (m.y / WORLD_H) * rect.height();
                let c = egui::Color32::from_rgb(
                    (m.color[0] * 255.0) as u8,
                    (m.color[1] * 255.0) as u8,
                    (m.color[2] * 255.0) as u8,
                );
                painter.circle_filled(egui::pos2(px, py), 4.5, c);
            }
            for p in &sim.projectiles {
                let px = rect.left() + (p.x / WORLD_W) * rect.width();
                let py = rect.top() + (p.y / WORLD_H) * rect.height();
                painter.circle_filled(egui::pos2(px, py), 2.0, egui::Color32::YELLOW);
            }
        });
}

fn draw_grimoire_forge(ctx: &egui::Context, ui_state: &mut UiState) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Grimoire Forge — Dual-Hand 40-Rune Spellcrafter");
        ui.horizontal(|ui| {
            ui.label("Preset:");
            for preset in Grimoire::presets() {
                if ui.button(&preset.name).clicked() {
                    ui_state.forge_grimoire = preset;
                }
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
            // Left column: Main Hand (1-2) & Off Hand (3-4)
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

            // Dual-Cast Weaving synergy hints
            cols[0].separator();
            cols[0].strong("Detected Dual-Cast Weaving Resonances:");
            let weaves = ui_state.forge_grimoire.weave_synergies();
            if weaves.is_empty() {
                cols[0].label("None yet — pair Fire+Wind, Earth+Fire, Water+Ice, Water+Lightning, GravityWell+Earth, or Shield+Reflect across Main & Off hands!");
            } else {
                for (ms, os, wt) in weaves {
                    cols[0].colored_label(
                        egui::Color32::GOLD,
                        format!("Slot {} + Slot {} => {} (+15% Resonance)", ms + 1, os + 1, wt.name()),
                    );
                }
            }

            // Right column: All 40 Runes palette by category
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
                            if ui
                                .button(egui::RichText::new(r.name()).color(col))
                                .clicked()
                            {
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
            "4-Mage League, PBT Evolution & Tournament (Gen {}, Steps: {}, Curriculum max {} runes)",
            league.generation,
            league.total_env_steps,
            league.curriculum_max_runes()
        ));
        ui.horizontal(|ui| {
            if ui.button("Run 1 Parallel Training Gen").clicked() {
                ui_state.run_training_gen = true;
            }
            if ui.button("Run PBT Evolve Step").clicked() {
                league.pbt_evolve_step();
            }
            if ui.button("Save Champion Checkpoint").clicked() {
                ui_state.save_ckpt_req = true;
            }
            if ui.button("Load Champion Checkpoint").clicked() {
                ui_state.load_ckpt_req = true;
            }
            if !ui_state.status_msg.is_empty() {
                ui.colored_label(egui::Color32::LIGHT_GREEN, &ui_state.status_msg);
            }
        });

        ui.separator();
        ui.columns(2, |cols| {
            cols[0].strong("Elo Leaderboard");
            let mut sorted: Vec<usize> = (0..league.agents.len()).collect();
            sorted.sort_by(|&a, &b| league.agents[b].elo.total_cmp(&league.agents[a].elo));
            egui::Grid::new("elo_grid").striped(true).show(&mut cols[0], |ui| {
                ui.strong("Rank");
                ui.strong("Agent");
                ui.strong("Elo");
                ui.strong("W/M");
                ui.strong("Weaves");
                ui.end_row();
                for (rank, &aid) in sorted.iter().enumerate() {
                    let a = &league.agents[aid];
                    ui.label(format!("#{}", rank + 1));
                    ui.label(&a.name);
                    ui.label(format!("{:.0}", a.elo));
                    ui.label(format!("{}/{}", a.wins, a.matches));
                    ui.label(format!("{}", a.total_weaves));
                    ui.end_row();
                }
            });

            cols[1].strong("Tournament Bracket (Top 4)");
            if sorted.len() >= 4 {
                let a = &league.agents[sorted[0]];
                let b = &league.agents[sorted[1]];
                let c = &league.agents[sorted[2]];
                let d = &league.agents[sorted[3]];
                cols[1].group(|ui| {
                    ui.label(format!("Semifinal 1: {} ({:.0}) vs {} ({:.0})", a.name, a.elo, d.name, d.elo));
                    ui.label(format!("Semifinal 2: {} ({:.0}) vs {} ({:.0})", b.name, b.elo, c.name, c.elo));
                    if ui.button("Simulate Bracket").clicked() {
                        let w1 = if a.elo >= d.elo { a.name.clone() } else { d.name.clone() };
                        let w2 = if b.elo >= c.elo { b.name.clone() } else { c.name.clone() };
                        ui_state.tournament_winner = Some(format!("Champion: {w1} (def. {w2})"));
                    }
                    if let Some(w) = &ui_state.tournament_winner {
                        ui.colored_label(egui::Color32::GOLD, w);
                    }
                });
            }

            cols[1].separator();
            cols[1].strong("Hall of Fame Archive");
            for entry in league.hall_of_fame.iter().rev().take(8) {
                cols[1].small(format!(
                    "Gen {} — {} (Elo {:.0}) | {}",
                    entry.generation,
                    entry.name,
                    entry.elo,
                    entry.grimoire.slots[0].display_formula()
                ));
            }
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
