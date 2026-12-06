use crate::sim::{ArenaMode, Biome, SimState, TimeOfDay, Weather};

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

pub struct UiState {
    pub speed: SimSpeed,
    pub auto_camera: bool,
    pub reset_requested: bool,
    pub selected_biome: Biome,
    pub selected_mode: ArenaMode,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            speed: SimSpeed::Normal,
            auto_camera: true,
            reset_requested: false,
            selected_biome: Biome::GrandMageSpire,
            selected_mode: ArenaMode::Ffa4,
        }
    }
}

pub fn draw_ui(ctx: &egui::Context, sim: &mut SimState, ui_state: &mut UiState, fps: f32) {
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("RuneForge");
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

            ui.separator();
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

            ui.separator();
            ui.checkbox(&mut ui_state.auto_camera, "Auto-Cam");
            if ui.button("Reset").clicked() {
                ui_state.reset_requested = true;
            }

            ui.separator();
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

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(format!(
                    "Tick: {} | Time: {:.1}s | FPS: {:.0}",
                    sim.tick, sim.time, fps
                ));
            });
        });
    });
}
