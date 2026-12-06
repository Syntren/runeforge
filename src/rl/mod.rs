use crate::runes::OffHandMode;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DualHandAction {
    pub aim_dx: f32,
    pub aim_dy: f32,
    pub move_dir: u8,      // 0=Left, 1=Idle, 2=Right
    pub jump: u8,          // 0=None, 1=Jump
    pub main_hand: u8,     // 0=Idle, 1=Slot1, 2=Slot2
    pub off_hand: u8,      // 0=Idle, 1=Slot3, 2=Slot4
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

#[derive(Debug, Clone, Copy)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlConfig {
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub lr: f32,
    pub entropy_coef: f32,
    pub hidden_dim: usize,
}

impl Default for RlConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            lr: 3e-4,
            entropy_coef: 0.015,
            hidden_dim: 128,
        }
    }
}
