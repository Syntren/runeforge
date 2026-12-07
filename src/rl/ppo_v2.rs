use crate::rl::obs::DualHandAction;
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer, PpoStats, RlConfig};
use crate::rl::spatial::{
    pool_spatial_features, LiveActionMask, SpatialObservation, SCALAR_OBS_DIM, SPATIAL_POOL_DIM,
};
use crate::runes::{OffHandMode, RUNE_ACTION_COUNT};
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const CHECKPOINT_VERSION_V2: u32 = 2;
pub const SPATIAL_EMBED_DIM: usize = 64;
pub const FUSED_IN_DIM: usize = SCALAR_OBS_DIM + SPATIAL_EMBED_DIM; // 256
pub const MLP_DIM_V2: usize = 192;
pub const GRU_DIM_V2: usize = 160;

/// Best-of-3 series tracker: persists GRU hidden state across rounds against the SAME opponent!
#[derive(Debug, Clone)]
pub struct Bo3SeriesState {
    pub opponent_id: usize,
    pub my_wins: u8,
    pub opp_wins: u8,
    pub round_num: u8,
    pub round_boundary_flag: bool,
    pub h_state: [f32; GRU_DIM_V2],
}

impl Bo3SeriesState {
    pub fn new(opponent_id: usize) -> Self {
        Self {
            opponent_id,
            my_wins: 0,
            opp_wins: 0,
            round_num: 1,
            round_boundary_flag: false,
            h_state: [0.0; GRU_DIM_V2],
        }
    }

    /// Transitions to next round against the SAME opponent — preserves GRU hidden state!
    pub fn on_round_end(&mut self, i_won: bool) {
        if i_won {
            self.my_wins += 1;
        } else {
            self.opp_wins += 1;
        }
        self.round_num += 1;
        self.round_boundary_flag = true;
    }

    pub fn is_series_over(&self) -> bool {
        self.my_wins >= 2 || self.opp_wins >= 2 || self.round_num > 3
    }

    /// Starts a fresh series against a new opponent — resets GRU hidden state to zero!
    pub fn reset_for_new_opponent(&mut self, new_opp_id: usize) {
        self.opponent_id = new_opp_id;
        self.my_wins = 0;
        self.opp_wins = 0;
        self.round_num = 1;
        self.round_boundary_flag = false;
        self.h_state = [0.0; GRU_DIM_V2];
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GruCellV2 {
    pub w_z: LinearLayer, // MLP_DIM_V2 -> GRU_DIM_V2
    pub u_z: LinearLayer, // GRU_DIM_V2 -> GRU_DIM_V2
    pub w_r: LinearLayer,
    pub u_r: LinearLayer,
    pub w_n: LinearLayer,
    pub u_n: LinearLayer,
}

impl GruCellV2 {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        Self {
            w_z: LinearLayer::new(MLP_DIM_V2, GRU_DIM_V2, 0.8, rng),
            u_z: LinearLayer::new(GRU_DIM_V2, GRU_DIM_V2, 0.8, rng),
            w_r: LinearLayer::new(MLP_DIM_V2, GRU_DIM_V2, 0.8, rng),
            u_r: LinearLayer::new(GRU_DIM_V2, GRU_DIM_V2, 0.8, rng),
            w_n: LinearLayer::new(MLP_DIM_V2, GRU_DIM_V2, 0.8, rng),
            u_n: LinearLayer::new(GRU_DIM_V2, GRU_DIM_V2, 0.8, rng),
        }
    }

    pub fn forward(&self, x: &[f32; MLP_DIM_V2], h_prev: &[f32; GRU_DIM_V2]) -> GruCacheV2 {
        let mut wz_x = [0.0; GRU_DIM_V2];
        let mut uz_h = [0.0; GRU_DIM_V2];
        let mut wr_x = [0.0; GRU_DIM_V2];
        let mut ur_h = [0.0; GRU_DIM_V2];
        let mut wn_x = [0.0; GRU_DIM_V2];
        let mut un_rh = [0.0; GRU_DIM_V2];

        self.w_z.forward(x, &mut wz_x);
        self.u_z.forward(h_prev, &mut uz_h);
        self.w_r.forward(x, &mut wr_x);
        self.u_r.forward(h_prev, &mut ur_h);
        self.w_n.forward(x, &mut wn_x);

        let mut z = [0.0; GRU_DIM_V2];
        let mut r = [0.0; GRU_DIM_V2];
        let mut rh = [0.0; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            z[i] = sigmoid(wz_x[i] + uz_h[i]);
            r[i] = sigmoid(wr_x[i] + ur_h[i]);
            rh[i] = r[i] * h_prev[i];
        }
        self.u_n.forward(&rh, &mut un_rh);

        let mut n = [0.0; GRU_DIM_V2];
        let mut h = [0.0; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            n[i] = fast_tanh(wn_x[i] + un_rh[i]);
            h[i] = (1.0 - z[i]) * n[i] + z[i] * h_prev[i];
        }
        GruCacheV2 { z, r, n, rh, h }
    }
    pub fn forward_batch4(
        &self,
        xs: &[[f32; MLP_DIM_V2]; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
    ) -> [[f32; GRU_DIM_V2]; 4] {
        let mut wz_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut uz_h = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut wr_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut ur_h = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut wn_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut un_rh = [[0.0_f32; GRU_DIM_V2]; 4];

        self.w_z.forward_batch4(xs, &mut wz_x);
        self.u_z.forward_batch4(h_prevs, &mut uz_h);
        self.w_r.forward_batch4(xs, &mut wr_x);
        self.u_r.forward_batch4(h_prevs, &mut ur_h);
        self.w_n.forward_batch4(xs, &mut wn_x);

        let mut z = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut rh = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                z[b][i] = sigmoid(wz_x[b][i] + uz_h[b][i]);
                let r = sigmoid(wr_x[b][i] + ur_h[b][i]);
                rh[b][i] = r * h_prevs[b][i];
            }
        }
        self.u_n.forward_batch4(&rh, &mut un_rh);

        let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                let n = fast_tanh(wn_x[b][i] + un_rh[b][i]);
                h[b][i] = (1.0 - z[b][i]) * n + z[b][i] * h_prevs[b][i];
            }
        }
        h
    }
    pub fn forward_batch4_cached(
        &self,
        xs: &[[f32; MLP_DIM_V2]; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
    ) -> [GruCacheV2; 4] {
        let mut wz_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut uz_h = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut wr_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut ur_h = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut wn_x = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut un_rh = [[0.0_f32; GRU_DIM_V2]; 4];

        self.w_z.forward_batch4(xs, &mut wz_x);
        self.u_z.forward_batch4(h_prevs, &mut uz_h);
        self.w_r.forward_batch4(xs, &mut wr_x);
        self.u_r.forward_batch4(h_prevs, &mut ur_h);
        self.w_n.forward_batch4(xs, &mut wn_x);

        let mut z = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut r = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut rh = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                z[b][i] = sigmoid(wz_x[b][i] + uz_h[b][i]);
                r[b][i] = sigmoid(wr_x[b][i] + ur_h[b][i]);
                rh[b][i] = r[b][i] * h_prevs[b][i];
            }
        }
        self.u_n.forward_batch4(&rh, &mut un_rh);

        let mut n = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                n[b][i] = fast_tanh(wn_x[b][i] + un_rh[b][i]);
                h[b][i] = (1.0 - z[b][i]) * n[b][i] + z[b][i] * h_prevs[b][i];
            }
        }
        std::array::from_fn(|b| GruCacheV2 {
            z: z[b],
            r: r[b],
            n: n[b],
            rh: rh[b],
            h: h[b],
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GruCacheV2 {
    pub z: [f32; GRU_DIM_V2],
    pub r: [f32; GRU_DIM_V2],
    pub n: [f32; GRU_DIM_V2],
    pub rh: [f32; GRU_DIM_V2],
    pub h: [f32; GRU_DIM_V2],
}

/// v2.0 Neural Architecture:
/// SpatialEncoder(152->64) + Scalar(192) -> MLP(256->192) -> GRU(160) ->
/// Aim(2D) + Move(3) + Jump(2) + OffHandMode(2) + MainRune(43, masked) + OffRune(43, masked) + Value(1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGRUActorCritic {
    pub version: u32,
    pub spatial_fc: LinearLayer,     // 152 -> 64
    pub fc_fused: LinearLayer,       // 256 -> 192
    pub gru: GruCellV2,              // 192 -> 160
    pub head_aim: LinearLayer,       // 160 -> 2
    pub aim_log_std: [f32; 2],
    pub head_move: LinearLayer,      // 160 -> 3
    pub head_jump: LinearLayer,      // 160 -> 2
    pub head_mode: LinearLayer,      // 160 -> 2
    pub head_main_rune: LinearLayer, // 160 -> 43 (grammar-masked!)
    pub head_off_rune: LinearLayer,  // 160 -> 43 (grammar-masked!)
    pub head_value: LinearLayer,     // 160 -> 1
    #[serde(skip)]
    pub adam_m: Vec<f32>,
    #[serde(skip)]
    pub adam_v: Vec<f32>,
    #[serde(skip)]
    pub adam_t: u32,
}

#[derive(Debug, Clone)]
pub struct ForwardOutV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub spatial_emb: [f32; SPATIAL_EMBED_DIM],
    pub fused_in: [f32; FUSED_IN_DIM],
    pub mlp_out: [f32; MLP_DIM_V2],
    pub gru_cache: GruCacheV2,
    pub aim_mean: [f32; 2],
    pub logits_move: [f32; 3],
    pub logits_jump: [f32; 2],
    pub logits_mode: [f32; 2],
    pub logits_main_rune: [f32; RUNE_ACTION_COUNT],
    pub logits_off_rune: [f32; RUNE_ACTION_COUNT],
    pub value: f32,
}


#[derive(Debug, Clone)]
pub struct BcSampleV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub scalar: [f32; SCALAR_OBS_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub mask: LiveActionMask,
    pub target_action: DualHandAction,
    pub target_return: f32,
}

#[derive(Debug, Clone)]
pub struct TransitionV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub scalar: [f32; SCALAR_OBS_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub mask: LiveActionMask,
    pub action: DualHandAction,
    pub log_prob: f32,
    pub value: f32,
    pub reward: f32,
    pub done: bool,
}

impl SpatialGRUActorCritic {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut net = Self {
            version: CHECKPOINT_VERSION_V2,
            spatial_fc: LinearLayer::new(SPATIAL_POOL_DIM, SPATIAL_EMBED_DIM, 1.0, rng),
            fc_fused: LinearLayer::new(FUSED_IN_DIM, MLP_DIM_V2, 1.1, rng),
            gru: GruCellV2::new(rng),
            head_aim: LinearLayer::new(GRU_DIM_V2, 2, 0.1, rng),
            aim_log_std: [-0.35, -0.35],
            head_move: LinearLayer::new(GRU_DIM_V2, 3, 0.1, rng),
            head_jump: LinearLayer::new(GRU_DIM_V2, 2, 0.1, rng),
            head_mode: LinearLayer::new(GRU_DIM_V2, 2, 0.1, rng),
            head_main_rune: LinearLayer::new(GRU_DIM_V2, RUNE_ACTION_COUNT, 0.08, rng),
            head_off_rune: LinearLayer::new(GRU_DIM_V2, RUNE_ACTION_COUNT, 0.08, rng),
            head_value: LinearLayer::new(GRU_DIM_V2, 1, 0.4, rng),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        };
        let pc = net.param_count();
        net.adam_m = vec![0.0; pc];
        net.adam_v = vec![0.0; pc];
        net
    }

    pub fn param_count(&self) -> usize {
        let lin = |l: &LinearLayer| l.w.len() + l.b.len();
        lin(&self.spatial_fc)
            + lin(&self.fc_fused)
            + lin(&self.gru.w_z)
            + lin(&self.gru.u_z)
            + lin(&self.gru.w_r)
            + lin(&self.gru.u_r)
            + lin(&self.gru.w_n)
            + lin(&self.gru.u_n)
            + lin(&self.head_aim)
            + 2
            + lin(&self.head_move)
            + lin(&self.head_jump)
            + lin(&self.head_mode)
            + lin(&self.head_main_rune)
            + lin(&self.head_off_rune)
            + lin(&self.head_value)
    }

    pub fn forward_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> ForwardOutV2 {
        let mut spatial_emb = [0.0; SPATIAL_EMBED_DIM];
        self.spatial_fc.forward(spatial_pool, &mut spatial_emb);
        for v in &mut spatial_emb {
            *v = fast_tanh(*v);
        }

        let mut fused_in = [0.0; FUSED_IN_DIM];
        fused_in[..SCALAR_OBS_DIM].copy_from_slice(scalar);
        fused_in[SCALAR_OBS_DIM..].copy_from_slice(&spatial_emb);

        let mut mlp_out = [0.0; MLP_DIM_V2];
        self.fc_fused.forward(&fused_in, &mut mlp_out);
        for v in &mut mlp_out {
            *v = fast_tanh(*v);
        }

        let gru_cache = self.gru.forward(&mlp_out, h_prev);
        let h = &gru_cache.h;

        let mut aim_raw = [0.0; 2];
        let mut logits_move = [0.0; 3];
        let mut logits_jump = [0.0; 2];
        let mut logits_mode = [0.0; 2];
        let mut logits_main_rune = [0.0; RUNE_ACTION_COUNT];
        let mut logits_off_rune = [0.0; RUNE_ACTION_COUNT];
        let mut val = [0.0; 1];

        self.head_aim.forward(h, &mut aim_raw);
        self.head_move.forward(h, &mut logits_move);
        self.head_jump.forward(h, &mut logits_jump);
        self.head_mode.forward(h, &mut logits_mode);
        self.head_main_rune.forward(h, &mut logits_main_rune);
        self.head_off_rune.forward(h, &mut logits_off_rune);
        self.head_value.forward(h, &mut val);

        ForwardOutV2 {
            spatial_pool: *spatial_pool,
            spatial_emb,
            fused_in,
            mlp_out,
            gru_cache,
            aim_mean: [fast_tanh(aim_raw[0]), fast_tanh(aim_raw[1])],
            logits_move,
            logits_jump,
            logits_mode,
            logits_main_rune,
            logits_off_rune,
            value: val[0],
        }
    }

    pub fn forward(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_from_pooled(&pooled, &obs.scalar, h_prev)
    }

    pub fn sample_action<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (DualHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM]) {
        let out = self.forward(obs, h_prev);

        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
        let (n0, n1) = box_muller(rng);
        let aim_dx = (out.aim_mean[0] + n0 * std0).clamp(-1.0, 1.0);
        let aim_dy = (out.aim_mean[1] + n1 * std1).clamp(-1.0, 1.0);

        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_mode = softmax2(out.logits_mode);
        let p_main = softmax_masked_43(&out.logits_main_rune, &mask.main_rune);
        let p_off = softmax_masked_43(&out.logits_off_rune, &mask.off_rune);

        let move_dir = sample_cat(&p_move, rng) as u8;
        let jump = sample_cat(&p_jump, rng) as u8;
        let mode_idx = sample_cat(&p_mode, rng);
        let main_hand = sample_cat(&p_main, rng) as u8;
        let off_hand = sample_cat(&p_off, rng) as u8;
        let off_hand_mode = if mode_idx == 0 {
            OffHandMode::Converge
        } else {
            OffHandMode::Guard
        };

        let lp = gaussian_log_prob(aim_dx, out.aim_mean[0], std0)
            + gaussian_log_prob(aim_dy, out.aim_mean[1], std1)
            + p_move[move_dir as usize].max(1e-8).ln()
            + p_jump[jump as usize].max(1e-8).ln()
            + p_mode[mode_idx].max(1e-8).ln()
            + p_main[main_hand as usize].max(1e-8).ln()
            + p_off[off_hand as usize].max(1e-8).ln();

        let act = DualHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            main_hand,
            off_hand,
            is_live_rune_act: true,
            off_hand_mode,
        };
        (act, lp, out.value, out.gru_cache.h, out.spatial_pool)
    }

    /// 4-way batched SIMD inference for 4 simultaneous mages sharing this policy.
    /// Streams every weight matrix ONCE from cache across all 4 mages!
    pub fn sample_action_batch4<R: Rng>(
        &self,
        obs: &[SpatialObservation; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
        masks: &[LiveActionMask; 4],
        rng: &mut R,
    ) -> ([DualHandAction; 4], [f32; 4], [f32; 4], [[f32; GRU_DIM_V2]; 4]) {
        let mut pools = [[0.0_f32; SPATIAL_POOL_DIM]; 4];
        for b in 0..4 {
            pool_spatial_features(&obs[b], &mut pools[b]);
        }
        let mut spatial_embs = [[0.0_f32; SPATIAL_EMBED_DIM]; 4];
        self.spatial_fc.forward_batch4(&pools, &mut spatial_embs);
        for b in 0..4 {
            for v in &mut spatial_embs[b] {
                *v = fast_tanh(*v);
            }
        }

        let mut fused_ins = [[0.0_f32; FUSED_IN_DIM]; 4];
        for b in 0..4 {
            fused_ins[b][..SCALAR_OBS_DIM].copy_from_slice(&obs[b].scalar);
            fused_ins[b][SCALAR_OBS_DIM..].copy_from_slice(&spatial_embs[b]);
        }

        let mut mlp_outs = [[0.0_f32; MLP_DIM_V2]; 4];
        self.fc_fused.forward_batch4(&fused_ins, &mut mlp_outs);
        for b in 0..4 {
            for v in &mut mlp_outs[b] {
                *v = fast_tanh(*v);
            }
        }

        let hs = self.gru.forward_batch4(&mlp_outs, h_prevs);

        let mut aim_raw = [[0.0_f32; 2]; 4];
        let mut logits_move = [[0.0_f32; 3]; 4];
        let mut logits_jump = [[0.0_f32; 2]; 4];
        let mut logits_mode = [[0.0_f32; 2]; 4];
        let mut logits_main_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut logits_off_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut vals = [[0.0_f32; 1]; 4];

        self.head_aim.forward_batch4(&hs, &mut aim_raw);
        self.head_move.forward_batch4(&hs, &mut logits_move);
        self.head_jump.forward_batch4(&hs, &mut logits_jump);
        self.head_mode.forward_batch4(&hs, &mut logits_mode);
        self.head_main_rune.forward_batch4(&hs, &mut logits_main_rune);
        self.head_off_rune.forward_batch4(&hs, &mut logits_off_rune);
        self.head_value.forward_batch4(&hs, &mut vals);

        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();

        let mut acts = [DualHandAction::default(); 4];
        let mut lps = [0.0_f32; 4];
        let mut vs = [0.0_f32; 4];

        for b in 0..4 {
            let m0 = fast_tanh(aim_raw[b][0]);
            let m1 = fast_tanh(aim_raw[b][1]);
            let (n0, n1) = box_muller(rng);
            let aim_dx = (m0 + n0 * std0).clamp(-1.0, 1.0);
            let aim_dy = (m1 + n1 * std1).clamp(-1.0, 1.0);

            let p_move = softmax3(logits_move[b], &[true, true, true]);
            let p_jump = softmax2(logits_jump[b]);
            let p_mode = softmax2(logits_mode[b]);
            let p_main = softmax_masked_43(&logits_main_rune[b], &masks[b].main_rune);
            let p_off = softmax_masked_43(&logits_off_rune[b], &masks[b].off_rune);

            let move_dir = sample_cat(&p_move, rng) as u8;
            let jump = sample_cat(&p_jump, rng) as u8;
            let mode_idx = sample_cat(&p_mode, rng);
            let main_hand = sample_cat(&p_main, rng) as u8;
            let off_hand = sample_cat(&p_off, rng) as u8;
            let off_hand_mode = if mode_idx == 0 {
                OffHandMode::Converge
            } else {
                OffHandMode::Guard
            };

            lps[b] = gaussian_log_prob(aim_dx, m0, std0)
                + gaussian_log_prob(aim_dy, m1, std1)
                + p_move[move_dir as usize].max(1e-8).ln()
                + p_jump[jump as usize].max(1e-8).ln()
                + p_mode[mode_idx].max(1e-8).ln()
                + p_main[main_hand as usize].max(1e-8).ln()
                + p_off[off_hand as usize].max(1e-8).ln();
            vs[b] = vals[b][0];
            acts[b] = DualHandAction {
                aim_dx,
                aim_dy,
                move_dir,
                jump,
                main_hand,
                off_hand,
                is_live_rune_act: true,
                off_hand_mode,
            };
        }

        (acts, lps, vs, hs)
    }


    /// Supervised Behavioral Cloning (Imitation Learning) from Sighted Sensei v2:
    /// Cross-Entropy across all 5 discrete heads (including grammar-masked 43-way rune heads)
    /// + MSE for continuous 2D aim + MSE for discounted return value bootstrapping!
    /// Returns `(mean_loss, main_rune_accuracy)`.
    pub fn bc_supervised_update<R: Rng>(
        &mut self,
        samples: &[BcSampleV2],
        lr: f32,
        epochs: usize,
        batch_size: usize,
        rng: &mut R,
    ) -> (f32, f32) {
        let n = samples.len();
        if n < 8 {
            return (0.0, 0.0);
        }
        let pc = self.param_count();
        if self.adam_m.len() != pc {
            self.adam_m = vec![0.0; pc];
            self.adam_v = vec![0.0; pc];
        }

        use rand::seq::SliceRandom;
        let mut indices: Vec<usize> = (0..n).collect();
        let bs = batch_size.max(32).min(n);
        let mut last_loss = 0.0_f32;
        let mut last_acc = 0.0_f32;

        for _ in 0..epochs.max(1) {
            indices.shuffle(rng);
            let mut ep_loss = 0.0_f32;
            let mut ep_correct = 0usize;
            let mut ep_count = 0usize;

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let count = (end - start) as f32;
                let slice = &indices[start..end];

                let (grads, mb_loss, mb_correct) = slice
                    .par_chunks(32)
                    .fold(
                        || (vec![0.0_f32; pc], 0.0_f32, 0usize),
                        |(mut local_grads, mut l_loss, mut l_corr), chunk| {
                            for &idx in chunk {
                                let (sl, corr) = self.accumulate_bc_grad(
                                    &samples[idx],
                                    count,
                                    &mut local_grads,
                                );
                                l_loss += sl;
                                l_corr += corr;
                            }
                            (local_grads, l_loss, l_corr)
                        },
                    )
                    .reduce(
                        || (vec![0.0_f32; pc], 0.0_f32, 0usize),
                        |(mut ga, la, ca), (gb, lb, cb)| {
                            for (a, b) in ga.iter_mut().zip(gb.iter()) {
                                *a += *b;
                            }
                            (ga, la + lb, ca + cb)
                        },
                    );

                let gnorm = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_scale = if gnorm > 1.5 && gnorm > 0.0 {
                    1.5 / gnorm
                } else {
                    1.0
                };
                self.adamw_step(&grads, clip_scale, lr, 1e-4);

                ep_loss += mb_loss;
                ep_correct += mb_correct;
                ep_count += end - start;
                start = end;
            }
            last_loss = ep_loss / ep_count.max(1) as f32;
            last_acc = ep_correct as f32 / ep_count.max(1) as f32;
        }
        (last_loss, last_acc)
    }

    fn accumulate_bc_grad(
        &self,
        s: &BcSampleV2,
        count: f32,
        grads: &mut [f32],
    ) -> (f32, usize) {
        let out = self.forward_from_pooled(&s.spatial_pool, &s.scalar, &s.h_prev);

        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_mode = softmax2(out.logits_mode);
        let p_main = softmax_masked_43(&out.logits_main_rune, &s.mask.main_rune);
        let p_off = softmax_masked_43(&out.logits_off_rune, &s.mask.off_rune);

        let t_move = (s.target_action.move_dir as usize).min(2);
        let t_jump = (s.target_action.jump as usize).min(1);
        let t_mode = usize::from(s.target_action.off_hand_mode == OffHandMode::Guard);
        let t_main = (s.target_action.main_hand as usize).min(RUNE_ACTION_COUNT - 1);
        let t_off = (s.target_action.off_hand as usize).min(RUNE_ACTION_COUNT - 1);

        // Cross-entropy losses
        let ce_loss = -p_move[t_move].max(1e-8).ln()
            - p_jump[t_jump].max(1e-8).ln()
            - p_mode[t_mode].max(1e-8).ln()
            - 1.5 * p_main[t_main].max(1e-8).ln()
            - 1.5 * p_off[t_off].max(1e-8).ln();
        // Aim MSE loss
        let aim_e0 = out.aim_mean[0] - s.target_action.aim_dx.clamp(-1.0, 1.0);
        let aim_e1 = out.aim_mean[1] - s.target_action.aim_dy.clamp(-1.0, 1.0);
        let aim_loss = 2.0 * (aim_e0 * aim_e0 + aim_e1 * aim_e1);
        // Value bootstrap MSE loss
        let val_err = (out.value - s.target_return).clamp(-5.0, 5.0);
        let val_loss = 0.25 * val_err * val_err;

        let inv_c = 1.0 / count;
        let d_aim_raw = [
            4.0 * aim_e0 * (1.0 - out.aim_mean[0] * out.aim_mean[0]) * inv_c,
            4.0 * aim_e1 * (1.0 - out.aim_mean[1] * out.aim_mean[1]) * inv_c,
        ];
        let mut d_move = [0.0_f32; 3];
        for i in 0..3 {
            d_move[i] = (p_move[i] - if i == t_move { 1.0 } else { 0.0 }) * inv_c;
        }
        let mut d_jump = [0.0_f32; 2];
        for i in 0..2 {
            d_jump[i] = (p_jump[i] - if i == t_jump { 1.0 } else { 0.0 }) * inv_c;
        }
        let mut d_mode = [0.0_f32; 2];
        for i in 0..2 {
            d_mode[i] = (p_mode[i] - if i == t_mode { 1.0 } else { 0.0 }) * inv_c;
        }
        let mut d_main = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            if s.mask.main_rune[i] {
                d_main[i] = 1.5 * (p_main[i] - if i == t_main { 1.0 } else { 0.0 }) * inv_c;
            }
        }
        let mut d_off = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            if s.mask.off_rune[i] {
                d_off[i] = 1.5 * (p_off[i] - if i == t_off { 1.0 } else { 0.0 }) * inv_c;
            }
        }
        let d_val = 0.5 * val_err * inv_c;

        let off_sp = 0;
        let off_fc = off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let off_wz = off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let off_uz = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let off_wr = off_uz + self.gru.u_z.w.len() + self.gru.u_z.b.len();
        let off_ur = off_wr + self.gru.w_r.w.len() + self.gru.w_r.b.len();
        let off_wn = off_ur + self.gru.u_r.w.len() + self.gru.u_r.b.len();
        let off_un = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();
        let mut cursor = off_un + self.gru.u_n.w.len() + self.gru.u_n.b.len();

        let mut d_h = [0.0_f32; GRU_DIM_V2];
        macro_rules! bp_head_bc {
            ($layer:expr, $dy:expr) => {{
                let wl = $layer.w.len();
                let bl = $layer.b.len();
                let (gw, gb) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                $layer.backward(&out.gru_cache.h, &$dy, &mut d_h, gw, gb);
                cursor += wl + bl;
            }};
        }

        bp_head_bc!(self.head_aim, d_aim_raw);
        cursor += 2; // aim_log_std untouched during BC
        bp_head_bc!(self.head_move, d_move);
        bp_head_bc!(self.head_jump, d_jump);
        bp_head_bc!(self.head_mode, d_mode);
        bp_head_bc!(self.head_main_rune, d_main);
        bp_head_bc!(self.head_off_rune, d_off);
        bp_head_bc!(self.head_value, [d_val]);
        let _ = cursor;

        let gc = &out.gru_cache;
        let mut d_n_pre = [0.0_f32; GRU_DIM_V2];
        let mut d_z_pre = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            let dh = d_h[i];
            d_n_pre[i] = dh * (1.0 - gc.z[i]) * (1.0 - gc.n[i] * gc.n[i]);
            d_z_pre[i] = dh * (s.h_prev[i] - gc.n[i]) * gc.z[i] * (1.0 - gc.z[i]);
        }

        let mut d_mlp = [0.0_f32; MLP_DIM_V2];
        let mut d_rh = [0.0_f32; GRU_DIM_V2];
        let mut d_h_dummy = [0.0_f32; GRU_DIM_V2];

        {
            let wl = self.gru.w_n.w.len();
            let bl = self.gru.w_n.b.len();
            let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
            self.gru.w_n.backward(&out.mlp_out, &d_n_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_n.w.len();
            let bl = self.gru.u_n.b.len();
            let (gw, gb) = grads[off_un..off_un + wl + bl].split_at_mut(wl);
            self.gru.u_n.backward(&gc.rh, &d_n_pre, &mut d_rh, gw, gb);
        }
        let mut d_r_pre = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            d_r_pre[i] = d_rh[i] * s.h_prev[i] * gc.r[i] * (1.0 - gc.r[i]);
        }
        {
            let wl = self.gru.w_r.w.len();
            let bl = self.gru.w_r.b.len();
            let (gw, gb) = grads[off_wr..off_wr + wl + bl].split_at_mut(wl);
            self.gru.w_r.backward(&out.mlp_out, &d_r_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_r.w.len();
            let bl = self.gru.u_r.b.len();
            let (gw, gb) = grads[off_ur..off_ur + wl + bl].split_at_mut(wl);
            self.gru.u_r.backward(&s.h_prev, &d_r_pre, &mut d_h_dummy, gw, gb);
        }
        {
            let wl = self.gru.w_z.w.len();
            let bl = self.gru.w_z.b.len();
            let (gw, gb) = grads[off_wz..off_wz + wl + bl].split_at_mut(wl);
            self.gru.w_z.backward(&out.mlp_out, &d_z_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_z.w.len();
            let bl = self.gru.u_z.b.len();
            let (gw, gb) = grads[off_uz..off_uz + wl + bl].split_at_mut(wl);
            self.gru.u_z.backward(&s.h_prev, &d_z_pre, &mut d_h_dummy, gw, gb);
        }

        let mut d_mlp_pre = [0.0_f32; MLP_DIM_V2];
        for i in 0..MLP_DIM_V2 {
            d_mlp_pre[i] = d_mlp[i] * (1.0 - out.mlp_out[i] * out.mlp_out[i]);
        }
        let mut d_fused = [0.0_f32; FUSED_IN_DIM];
        {
            let wl = self.fc_fused.w.len();
            let bl = self.fc_fused.b.len();
            let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
            self.fc_fused.backward(&out.fused_in, &d_mlp_pre, &mut d_fused, gw, gb);
        }
        let mut d_sp_pre = [0.0_f32; SPATIAL_EMBED_DIM];
        for i in 0..SPATIAL_EMBED_DIM {
            let e = out.spatial_emb[i];
            d_sp_pre[i] = d_fused[SCALAR_OBS_DIM + i] * (1.0 - e * e);
        }
        let mut d_sp_in_dummy = [0.0_f32; SPATIAL_POOL_DIM];
        {
            let wl = self.spatial_fc.w.len();
            let bl = self.spatial_fc.b.len();
            let (gw, gb) = grads[off_sp..off_sp + wl + bl].split_at_mut(wl);
            self.spatial_fc
                .backward(&out.spatial_pool, &d_sp_pre, &mut d_sp_in_dummy, gw, gb);
        }

        // Top-1 accuracy on main hand rune head
        let pred_main = p_main
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let correct = usize::from(pred_main == t_main);
        (ce_loss + aim_loss + val_loss, correct)
    }

    pub fn ppo_update(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        let n = batch.len();
        if n == 0 {
            return PpoStats::default();
        }
        let pc = self.param_count();
        if self.adam_m.len() != pc {
            self.adam_m = vec![0.0; pc];
            self.adam_v = vec![0.0; pc];
        }

        // GAE
        let mut advantages = vec![0.0_f32; n];
        let mut returns = vec![0.0_f32; n];
        let mut gae = 0.0_f32;
        for t in (0..n).rev() {
            let next_val = if t + 1 < n && !batch[t].done {
                batch[t + 1].value
            } else {
                0.0
            };
            let not_done = if batch[t].done { 0.0 } else { 1.0 };
            let delta = batch[t].reward + cfg.gamma * next_val * not_done - batch[t].value;
            gae = delta + cfg.gamma * cfg.gae_lambda * not_done * gae;
            advantages[t] = gae;
            returns[t] = gae + batch[t].value;
        }
        let mean_adv = advantages.iter().sum::<f32>() / (n as f32);
        let var_adv = advantages
            .iter()
            .map(|a| (a - mean_adv).powi(2))
            .sum::<f32>()
            / (n as f32);
        let std_adv = var_adv.sqrt().max(1e-6);
        for a in &mut advantages {
            *a = (*a - mean_adv) / std_adv;
        }

        let mut total_ploss = 0.0_f32;
        let mut total_vloss = 0.0_f32;
        let mut total_ent = 0.0_f32;
        let mut total_gnorm = 0.0_f32;
        let mut updates = 0usize;

        let mb = cfg.minibatch_size.max(1).min(n);
        let indices: Vec<usize> = (0..n).collect();

        for _epoch in 0..cfg.epochs {
            let mut start = 0;
            while start < n {
                let end = (start + mb).min(n);
                let count = (end - start) as f32;
                let slice = &indices[start..end];

                let (grads, mb_ploss, mb_vloss, mb_ent) = slice
                    .par_chunks(64)
                    .fold(
                        || (vec![0.0_f32; pc], 0.0_f32, 0.0_f32, 0.0_f32),
                        |(mut local_grads, mut l_ploss, mut l_vloss, mut l_ent), chunk| {
                            let mut ci = 0;
                            while ci + 4 <= chunk.len() {
                                let i0 = chunk[ci];
                                let i1 = chunk[ci + 1];
                                let i2 = chunk[ci + 2];
                                let i3 = chunk[ci + 3];
                                let (pl, vl, en) = self.accumulate_sample_grad_batch4(
                                    [&batch[i0], &batch[i1], &batch[i2], &batch[i3]],
                                    [advantages[i0], advantages[i1], advantages[i2], advantages[i3]],
                                    [returns[i0], returns[i1], returns[i2], returns[i3]],
                                    count,
                                    cfg,
                                    &mut local_grads,
                                );
                                l_ploss += pl;
                                l_vloss += vl;
                                l_ent += en;
                                ci += 4;
                            }
                            while ci < chunk.len() {
                                let idx = chunk[ci];
                                let (pl, vl, en) = self.accumulate_sample_grad(
                                    &batch[idx],
                                    advantages[idx],
                                    returns[idx],
                                    count,
                                    cfg,
                                    &mut local_grads,
                                );
                                l_ploss += pl;
                                l_vloss += vl;
                                l_ent += en;
                                ci += 1;
                            }
                            (local_grads, l_ploss, l_vloss, l_ent)
                        },
                    )
                    .reduce(
                        || (vec![0.0_f32; pc], 0.0_f32, 0.0_f32, 0.0_f32),
                        |(mut ga, pa, va, ea), (gb, pb, vb, eb)| {
                            for (a, b) in ga.iter_mut().zip(gb.iter()) {
                                *a += *b;
                            }
                            (ga, pa + pb, va + vb, ea + eb)
                        },
                    );

                let gnorm = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_scale = if gnorm > cfg.max_grad_norm && gnorm > 0.0 {
                    cfg.max_grad_norm / gnorm
                } else {
                    1.0
                };
                self.adamw_step(&grads, clip_scale, cfg.lr, cfg.weight_decay);

                total_ploss += mb_ploss / count;
                total_vloss += mb_vloss / count;
                total_ent += mb_ent / count;
                total_gnorm += gnorm;
                updates += 1;
                start = end;
            }
        }

        let u = updates.max(1) as f32;
        PpoStats {
            policy_loss: total_ploss / u,
            value_loss: total_vloss / u,
            entropy: total_ent / u,
            grad_norm: total_gnorm / u,
        }
    }


    fn accumulate_sample_grad_batch4(
        &self,
        trs: [&TransitionV2; 4],
        advs: [f32; 4],
        rets: [f32; 4],
        count: f32,
        cfg: &RlConfig,
        grads: &mut [f32],
    ) -> (f32, f32, f32) {
        let pools = [
            trs[0].spatial_pool,
            trs[1].spatial_pool,
            trs[2].spatial_pool,
            trs[3].spatial_pool,
        ];
        let mut spatial_embs = [[0.0_f32; SPATIAL_EMBED_DIM]; 4];
        self.spatial_fc.forward_batch4(&pools, &mut spatial_embs);
        for b in 0..4 {
            for v in &mut spatial_embs[b] {
                *v = fast_tanh(*v);
            }
        }

        let mut fused_ins = [[0.0_f32; FUSED_IN_DIM]; 4];
        for b in 0..4 {
            fused_ins[b][..SCALAR_OBS_DIM].copy_from_slice(&trs[b].scalar);
            fused_ins[b][SCALAR_OBS_DIM..].copy_from_slice(&spatial_embs[b]);
        }

        let mut mlp_outs = [[0.0_f32; MLP_DIM_V2]; 4];
        self.fc_fused.forward_batch4(&fused_ins, &mut mlp_outs);
        for b in 0..4 {
            for v in &mut mlp_outs[b] {
                *v = fast_tanh(*v);
            }
        }

        let h_prevs = [trs[0].h_prev, trs[1].h_prev, trs[2].h_prev, trs[3].h_prev];
        let gcs = self.gru.forward_batch4_cached(&mlp_outs, &h_prevs);
        let hs = [gcs[0].h, gcs[1].h, gcs[2].h, gcs[3].h];

        let mut aim_raw = [[0.0_f32; 2]; 4];
        let mut logits_move = [[0.0_f32; 3]; 4];
        let mut logits_jump = [[0.0_f32; 2]; 4];
        let mut logits_mode = [[0.0_f32; 2]; 4];
        let mut logits_main_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut logits_off_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut vals = [[0.0_f32; 1]; 4];

        self.head_aim.forward_batch4(&hs, &mut aim_raw);
        self.head_move.forward_batch4(&hs, &mut logits_move);
        self.head_jump.forward_batch4(&hs, &mut logits_jump);
        self.head_mode.forward_batch4(&hs, &mut logits_mode);
        self.head_main_rune.forward_batch4(&hs, &mut logits_main_rune);
        self.head_off_rune.forward_batch4(&hs, &mut logits_off_rune);
        self.head_value.forward_batch4(&hs, &mut vals);

        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
        let ent_w = -cfg.entropy_coef / count;

        let mut d_aim_raw = [[0.0_f32; 2]; 4];
        let mut d_move = [[0.0_f32; 3]; 4];
        let mut d_jump = [[0.0_f32; 2]; 4];
        let mut d_mode = [[0.0_f32; 2]; 4];
        let mut d_main = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut d_off = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut d_vals = [[0.0_f32; 1]; 4];
        let mut d_log_std0 = 0.0_f32;
        let mut d_log_std1 = 0.0_f32;
        let mut sum_pl = 0.0_f32;
        let mut sum_vl = 0.0_f32;
        let mut sum_en = 0.0_f32;

        for b in 0..4 {
            let tr = trs[b];
            let adv = advs[b];
            let ret = rets[b];
            let m0 = fast_tanh(aim_raw[b][0]);
            let m1 = fast_tanh(aim_raw[b][1]);
            let p_move = softmax3(logits_move[b], &[true, true, true]);
            let p_jump = softmax2(logits_jump[b]);
            let p_mode = softmax2(logits_mode[b]);
            let p_main = softmax_masked_43(&logits_main_rune[b], &tr.mask.main_rune);
            let p_off = softmax_masked_43(&logits_off_rune[b], &tr.mask.off_rune);
            let mode_idx = usize::from(tr.action.off_hand_mode == OffHandMode::Guard);

            let new_lp = gaussian_log_prob(tr.action.aim_dx, m0, std0)
                + gaussian_log_prob(tr.action.aim_dy, m1, std1)
                + p_move[tr.action.move_dir as usize].max(1e-8).ln()
                + p_jump[tr.action.jump as usize].max(1e-8).ln()
                + p_mode[mode_idx].max(1e-8).ln()
                + p_main[tr.action.main_hand as usize].max(1e-8).ln()
                + p_off[tr.action.off_hand as usize].max(1e-8).ln();

            let ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0).exp();
            let surr1 = ratio * adv;
            let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
            let clipped = (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
                || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps);
            sum_pl += -surr1.min(surr2);
            let d_lp = if clipped { 0.0 } else { -ratio * adv / count };

            let val = vals[b][0];
            let v_clipped =
                tr.value + (val - tr.value).clamp(-cfg.value_clip_eps, cfg.value_clip_eps);
            sum_vl += 0.5 * (val - ret).powi(2).max((v_clipped - ret).powi(2));
            d_vals[b][0] = cfg.value_coef * (val - ret).clamp(-5.0, 5.0) / count;

            sum_en += entropy_slice(&p_move)
                + entropy_slice(&p_jump)
                + entropy_slice(&p_mode)
                + entropy_slice(&p_main)
                + entropy_slice(&p_off);

            let err0 = (tr.action.aim_dx - m0) / (std0 * std0);
            let err1 = (tr.action.aim_dy - m1) / (std1 * std1);
            d_aim_raw[b] = [
                d_lp * err0 * (1.0 - m0 * m0),
                d_lp * err1 * (1.0 - m1 * m1),
            ];
            d_log_std0 += d_lp * ((tr.action.aim_dx - m0).powi(2) / (std0 * std0) - 1.0);
            d_log_std1 += d_lp * ((tr.action.aim_dy - m1).powi(2) / (std1 * std1) - 1.0);

            cat_logit_grad_slice(&p_move, tr.action.move_dir as usize, d_lp, ent_w, &mut d_move[b]);
            cat_logit_grad_slice(&p_jump, tr.action.jump as usize, d_lp, ent_w, &mut d_jump[b]);
            cat_logit_grad_slice(&p_mode, mode_idx, d_lp, ent_w, &mut d_mode[b]);
            cat_logit_grad_slice(&p_main, tr.action.main_hand as usize, d_lp, ent_w, &mut d_main[b]);
            cat_logit_grad_slice(&p_off, tr.action.off_hand as usize, d_lp, ent_w, &mut d_off[b]);
        }

        let off_sp = 0;
        let off_fc = off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let off_wz = off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let off_uz = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let off_wr = off_uz + self.gru.u_z.w.len() + self.gru.u_z.b.len();
        let off_ur = off_wr + self.gru.w_r.w.len() + self.gru.w_r.b.len();
        let off_wn = off_ur + self.gru.u_r.w.len() + self.gru.u_r.b.len();
        let off_un = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();
        let mut cursor = off_un + self.gru.u_n.w.len() + self.gru.u_n.b.len();

        let mut d_hs = [[0.0_f32; GRU_DIM_V2]; 4];
        macro_rules! bp_head4 {
            ($layer:expr, $dy:expr) => {{
                let wl = $layer.w.len();
                let bl = $layer.b.len();
                let (gw, gb) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                $layer.backward_batch4(&hs, &$dy, &mut d_hs, gw, gb);
                cursor += wl + bl;
            }};
        }

        bp_head4!(self.head_aim, d_aim_raw);
        grads[cursor] += d_log_std0;
        grads[cursor + 1] += d_log_std1;
        cursor += 2;
        bp_head4!(self.head_move, d_move);
        bp_head4!(self.head_jump, d_jump);
        bp_head4!(self.head_mode, d_mode);
        bp_head4!(self.head_main_rune, d_main);
        bp_head4!(self.head_off_rune, d_off);
        bp_head4!(self.head_value, d_vals);
        let _ = cursor;

        let mut d_n_pre = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut d_z_pre = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            let gc = &gcs[b];
            for i in 0..GRU_DIM_V2 {
                let dh = d_hs[b][i];
                d_n_pre[b][i] = dh * (1.0 - gc.z[i]) * (1.0 - gc.n[i] * gc.n[i]);
                d_z_pre[b][i] = dh * (h_prevs[b][i] - gc.n[i]) * gc.z[i] * (1.0 - gc.z[i]);
            }
        }

        let mut d_mlps = [[0.0_f32; MLP_DIM_V2]; 4];
        let mut d_rhs = [[0.0_f32; GRU_DIM_V2]; 4];
        let rhs = [gcs[0].rh, gcs[1].rh, gcs[2].rh, gcs[3].rh];

        {
            let wl = self.gru.w_n.w.len();
            let bl = self.gru.w_n.b.len();
            let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
            self.gru.w_n.backward_batch4(&mlp_outs, &d_n_pre, &mut d_mlps, gw, gb);
        }
        {
            let wl = self.gru.u_n.w.len();
            let bl = self.gru.u_n.b.len();
            let (gw, gb) = grads[off_un..off_un + wl + bl].split_at_mut(wl);
            self.gru.u_n.backward_batch4(&rhs, &d_n_pre, &mut d_rhs, gw, gb);
        }
        let mut d_r_pre = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            let gc = &gcs[b];
            for i in 0..GRU_DIM_V2 {
                d_r_pre[b][i] = d_rhs[b][i] * h_prevs[b][i] * gc.r[i] * (1.0 - gc.r[i]);
            }
        }
        {
            let wl = self.gru.w_r.w.len();
            let bl = self.gru.w_r.b.len();
            let (gw, gb) = grads[off_wr..off_wr + wl + bl].split_at_mut(wl);
            self.gru.w_r.backward_batch4(&mlp_outs, &d_r_pre, &mut d_mlps, gw, gb);
        }
        {
            let wl = self.gru.u_r.w.len();
            let bl = self.gru.u_r.b.len();
            let (gw, gb) = grads[off_ur..off_ur + wl + bl].split_at_mut(wl);
            self.gru.u_r.backward_batch4_no_dx(&h_prevs, &d_r_pre, gw, gb);
        }
        {
            let wl = self.gru.w_z.w.len();
            let bl = self.gru.w_z.b.len();
            let (gw, gb) = grads[off_wz..off_wz + wl + bl].split_at_mut(wl);
            self.gru.w_z.backward_batch4(&mlp_outs, &d_z_pre, &mut d_mlps, gw, gb);
        }
        {
            let wl = self.gru.u_z.w.len();
            let bl = self.gru.u_z.b.len();
            let (gw, gb) = grads[off_uz..off_uz + wl + bl].split_at_mut(wl);
            self.gru.u_z.backward_batch4_no_dx(&h_prevs, &d_z_pre, gw, gb);
        }

        let mut d_mlp_pre = [[0.0_f32; MLP_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..MLP_DIM_V2 {
                d_mlp_pre[b][i] = d_mlps[b][i] * (1.0 - mlp_outs[b][i] * mlp_outs[b][i]);
            }
        }
        let mut d_fused = [[0.0_f32; FUSED_IN_DIM]; 4];
        {
            let wl = self.fc_fused.w.len();
            let bl = self.fc_fused.b.len();
            let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
            self.fc_fused.backward_batch4(&fused_ins, &d_mlp_pre, &mut d_fused, gw, gb);
        }
        let mut d_sp_pre = [[0.0_f32; SPATIAL_EMBED_DIM]; 4];
        for b in 0..4 {
            for i in 0..SPATIAL_EMBED_DIM {
                let e = spatial_embs[b][i];
                d_sp_pre[b][i] = d_fused[b][SCALAR_OBS_DIM + i] * (1.0 - e * e);
            }
        }
        {
            let wl = self.spatial_fc.w.len();
            let bl = self.spatial_fc.b.len();
            let (gw, gb) = grads[off_sp..off_sp + wl + bl].split_at_mut(wl);
            self.spatial_fc.backward_batch4_no_dx(&pools, &d_sp_pre, gw, gb);
        }

        (sum_pl, sum_vl, sum_en)
    }

    fn accumulate_sample_grad(
        &self,
        tr: &TransitionV2,
        adv: f32,
        ret: f32,
        count: f32,
        cfg: &RlConfig,
        grads: &mut [f32],
    ) -> (f32, f32, f32) {
        let out = self.forward_from_pooled(&tr.spatial_pool, &tr.scalar, &tr.h_prev);

        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_mode = softmax2(out.logits_mode);
        let p_main = softmax_masked_43(&out.logits_main_rune, &tr.mask.main_rune);
        let p_off = softmax_masked_43(&out.logits_off_rune, &tr.mask.off_rune);
        let mode_idx = usize::from(tr.action.off_hand_mode == OffHandMode::Guard);

        let new_lp = gaussian_log_prob(tr.action.aim_dx, out.aim_mean[0], std0)
            + gaussian_log_prob(tr.action.aim_dy, out.aim_mean[1], std1)
            + p_move[tr.action.move_dir as usize].max(1e-8).ln()
            + p_jump[tr.action.jump as usize].max(1e-8).ln()
            + p_mode[mode_idx].max(1e-8).ln()
            + p_main[tr.action.main_hand as usize].max(1e-8).ln()
            + p_off[tr.action.off_hand as usize].max(1e-8).ln();

        let ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0).exp();
        let surr1 = ratio * adv;
        let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
        let clipped = (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
            || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps);
        let ploss = -surr1.min(surr2);
        let d_lp = if clipped { 0.0 } else { -ratio * adv / count };

        let v_clipped =
            tr.value + (out.value - tr.value).clamp(-cfg.value_clip_eps, cfg.value_clip_eps);
        let vloss = 0.5 * (out.value - ret).powi(2).max((v_clipped - ret).powi(2));
        let d_val = cfg.value_coef * (out.value - ret).clamp(-5.0, 5.0) / count;

        let ent = entropy_slice(&p_move)
            + entropy_slice(&p_jump)
            + entropy_slice(&p_mode)
            + entropy_slice(&p_main)
            + entropy_slice(&p_off);
        let ent_w = -cfg.entropy_coef / count;

        let err0 = (tr.action.aim_dx - out.aim_mean[0]) / (std0 * std0);
        let err1 = (tr.action.aim_dy - out.aim_mean[1]) / (std1 * std1);
        let d_aim_raw = [
            d_lp * err0 * (1.0 - out.aim_mean[0] * out.aim_mean[0]),
            d_lp * err1 * (1.0 - out.aim_mean[1] * out.aim_mean[1]),
        ];
        let d_log_std0 = d_lp * ((tr.action.aim_dx - out.aim_mean[0]).powi(2) / (std0 * std0) - 1.0);
        let d_log_std1 = d_lp * ((tr.action.aim_dy - out.aim_mean[1]).powi(2) / (std1 * std1) - 1.0);

        let mut d_move = [0.0; 3];
        let mut d_jump = [0.0; 2];
        let mut d_mode = [0.0; 2];
        let mut d_main = [0.0; RUNE_ACTION_COUNT];
        let mut d_off = [0.0; RUNE_ACTION_COUNT];
        cat_logit_grad_slice(&p_move, tr.action.move_dir as usize, d_lp, ent_w, &mut d_move);
        cat_logit_grad_slice(&p_jump, tr.action.jump as usize, d_lp, ent_w, &mut d_jump);
        cat_logit_grad_slice(&p_mode, mode_idx, d_lp, ent_w, &mut d_mode);
        cat_logit_grad_slice(&p_main, tr.action.main_hand as usize, d_lp, ent_w, &mut d_main);
        cat_logit_grad_slice(&p_off, tr.action.off_hand as usize, d_lp, ent_w, &mut d_off);

        let off_sp = 0;
        let off_fc = off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let off_wz = off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let off_uz = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let off_wr = off_uz + self.gru.u_z.w.len() + self.gru.u_z.b.len();
        let off_ur = off_wr + self.gru.w_r.w.len() + self.gru.w_r.b.len();
        let off_wn = off_ur + self.gru.u_r.w.len() + self.gru.u_r.b.len();
        let off_un = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();
        let mut cursor = off_un + self.gru.u_n.w.len() + self.gru.u_n.b.len();

        let mut d_h = [0.0_f32; GRU_DIM_V2];
        macro_rules! bp_head {
            ($layer:expr, $dy:expr) => {{
                let wl = $layer.w.len();
                let bl = $layer.b.len();
                let (gw, gb) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                $layer.backward(&out.gru_cache.h, &$dy, &mut d_h, gw, gb);
                cursor += wl + bl;
            }};
        }

        bp_head!(self.head_aim, d_aim_raw);
        grads[cursor] += d_log_std0;
        grads[cursor + 1] += d_log_std1;
        cursor += 2;
        bp_head!(self.head_move, d_move);
        bp_head!(self.head_jump, d_jump);
        bp_head!(self.head_mode, d_mode);
        bp_head!(self.head_main_rune, d_main);
        bp_head!(self.head_off_rune, d_off);
        bp_head!(self.head_value, [d_val]);
        let _ = cursor;

        // Backprop through GRU(160) -> MLP(192)
        let gc = &out.gru_cache;
        let mut d_n_pre = [0.0_f32; GRU_DIM_V2];
        let mut d_z_pre = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            let dh = d_h[i];
            d_n_pre[i] = dh * (1.0 - gc.z[i]) * (1.0 - gc.n[i] * gc.n[i]);
            d_z_pre[i] = dh * (tr.h_prev[i] - gc.n[i]) * gc.z[i] * (1.0 - gc.z[i]);
        }

        let mut d_mlp = [0.0_f32; MLP_DIM_V2];
        let mut d_rh = [0.0_f32; GRU_DIM_V2];
        let mut d_h_dummy = [0.0_f32; GRU_DIM_V2];

        {
            let wl = self.gru.w_n.w.len();
            let bl = self.gru.w_n.b.len();
            let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
            self.gru.w_n.backward(&out.mlp_out, &d_n_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_n.w.len();
            let bl = self.gru.u_n.b.len();
            let (gw, gb) = grads[off_un..off_un + wl + bl].split_at_mut(wl);
            self.gru.u_n.backward(&gc.rh, &d_n_pre, &mut d_rh, gw, gb);
        }
        let mut d_r_pre = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            d_r_pre[i] = d_rh[i] * tr.h_prev[i] * gc.r[i] * (1.0 - gc.r[i]);
        }
        {
            let wl = self.gru.w_r.w.len();
            let bl = self.gru.w_r.b.len();
            let (gw, gb) = grads[off_wr..off_wr + wl + bl].split_at_mut(wl);
            self.gru.w_r.backward(&out.mlp_out, &d_r_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_r.w.len();
            let bl = self.gru.u_r.b.len();
            let (gw, gb) = grads[off_ur..off_ur + wl + bl].split_at_mut(wl);
            self.gru.u_r.backward(&tr.h_prev, &d_r_pre, &mut d_h_dummy, gw, gb);
        }
        {
            let wl = self.gru.w_z.w.len();
            let bl = self.gru.w_z.b.len();
            let (gw, gb) = grads[off_wz..off_wz + wl + bl].split_at_mut(wl);
            self.gru.w_z.backward(&out.mlp_out, &d_z_pre, &mut d_mlp, gw, gb);
        }
        {
            let wl = self.gru.u_z.w.len();
            let bl = self.gru.u_z.b.len();
            let (gw, gb) = grads[off_uz..off_uz + wl + bl].split_at_mut(wl);
            self.gru.u_z.backward(&tr.h_prev, &d_z_pre, &mut d_h_dummy, gw, gb);
        }

        // Backprop through fc_fused (256 -> 192) -> SpatialEncoder (152 -> 64)
        let mut d_mlp_pre = [0.0_f32; MLP_DIM_V2];
        for i in 0..MLP_DIM_V2 {
            d_mlp_pre[i] = d_mlp[i] * (1.0 - out.mlp_out[i] * out.mlp_out[i]);
        }
        let mut d_fused = [0.0_f32; FUSED_IN_DIM];
        {
            let wl = self.fc_fused.w.len();
            let bl = self.fc_fused.b.len();
            let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
            self.fc_fused.backward(&out.fused_in, &d_mlp_pre, &mut d_fused, gw, gb);
        }
        let mut d_sp_pre = [0.0_f32; SPATIAL_EMBED_DIM];
        for i in 0..SPATIAL_EMBED_DIM {
            let e = out.spatial_emb[i];
            d_sp_pre[i] = d_fused[SCALAR_OBS_DIM + i] * (1.0 - e * e);
        }
        let mut d_sp_in_dummy = [0.0_f32; SPATIAL_POOL_DIM];
        {
            let wl = self.spatial_fc.w.len();
            let bl = self.spatial_fc.b.len();
            let (gw, gb) = grads[off_sp..off_sp + wl + bl].split_at_mut(wl);
            self.spatial_fc
                .backward(&out.spatial_pool, &d_sp_pre, &mut d_sp_in_dummy, gw, gb);
        }

        (ploss, vloss, ent)
    }

    fn adamw_step(&mut self, grads: &[f32], clip_scale: f32, lr: f32, wd: f32) {
        self.adam_t = self.adam_t.saturating_add(1);
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0 - b1.powi(self.adam_t as i32);
        let bc2 = 1.0 - b2.powi(self.adam_t as i32);
        let mut idx = 0usize;

        let mut apply_slice = |params: &mut [f32], apply_wd: bool| {
            for p in params.iter_mut() {
                let g = grads[idx] * clip_scale;
                if g.is_finite() {
                    let m = b1 * self.adam_m[idx] + (1.0 - b1) * g;
                    let v = b2 * self.adam_v[idx] + (1.0 - b2) * g * g;
                    self.adam_m[idx] = m;
                    self.adam_v[idx] = v;
                    let m_hat = m / bc1;
                    let v_hat = v / bc2;
                    if apply_wd {
                        *p *= 1.0 - lr * wd;
                    }
                    *p -= lr * m_hat / (v_hat.sqrt() + eps);
                }
                idx += 1;
            }
        };

        macro_rules! step_lin {
            ($l:expr) => {
                apply_slice(&mut $l.w, true);
                apply_slice(&mut $l.b, false);
            };
        }

        step_lin!(self.spatial_fc);
        step_lin!(self.fc_fused);
        step_lin!(self.gru.w_z);
        step_lin!(self.gru.u_z);
        step_lin!(self.gru.w_r);
        step_lin!(self.gru.u_r);
        step_lin!(self.gru.w_n);
        step_lin!(self.gru.u_n);
        step_lin!(self.head_aim);
        apply_slice(&mut self.aim_log_std, false);
        self.aim_log_std[0] = self.aim_log_std[0].clamp(-2.5, 0.5);
        self.aim_log_std[1] = self.aim_log_std[1].clamp(-2.5, 0.5);
        step_lin!(self.head_move);
        step_lin!(self.head_jump);
        step_lin!(self.head_mode);
        step_lin!(self.head_main_rune);
        step_lin!(self.head_off_rune);
        step_lin!(self.head_value);
    }

    pub fn save_v2<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string(self).map_err(|e| format!("serialize v2: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("write v2: {e}"))
    }

    pub fn load_v2<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = std::fs::read_to_string(path).map_err(|e| format!("read v2: {e}"))?;
        let mut net: Self = serde_json::from_str(&data).map_err(|e| format!("parse v2: {e}"))?;
        if net.version != CHECKPOINT_VERSION_V2 {
            return Err(format!(
                "Incompatible checkpoint version {} (expected v2)",
                net.version
            ));
        }
        let pc = net.param_count();
        net.adam_m = vec![0.0; pc];
        net.adam_v = vec![0.0; pc];
        Ok(net)
    }
}

/// Strict `-1e9` masked softmax over 43 rune actions: masked actions ALWAYS have exact probability `0.0`!
#[inline]
pub fn softmax_masked_43(
    logits: &[f32; RUNE_ACTION_COUNT],
    mask: &[bool; RUNE_ACTION_COUNT],
) -> [f32; RUNE_ACTION_COUNT] {
    let mut max_v = -1e9_f32;
    for i in 0..RUNE_ACTION_COUNT {
        if mask[i] && logits[i] > max_v {
            max_v = logits[i];
        }
    }
    let mut probs = [0.0_f32; RUNE_ACTION_COUNT];
    let mut sum = 0.0_f32;
    for i in 0..RUNE_ACTION_COUNT {
        if mask[i] {
            let e = (logits[i] - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum <= 0.0 {
        probs[0] = 1.0;
        return probs;
    }
    let inv = 1.0 / sum;
    for i in 0..RUNE_ACTION_COUNT {
        if mask[i] {
            probs[i] *= inv;
        }
    }
    probs
}

#[inline]
fn gaussian_log_prob(x: f32, mean: f32, std: f32) -> f32 {
    let diff = (x - mean) / std;
    -0.5 * diff * diff - std.ln() - 0.9189385
}

#[inline]
fn entropy_slice(probs: &[f32]) -> f32 {
    let mut h = 0.0_f32;
    for &p in probs {
        if p > 1e-8 {
            h -= p * p.ln();
        }
    }
    h
}

#[inline]
fn cat_logit_grad_slice(probs: &[f32], chosen: usize, d_lp: f32, ent_w: f32, out: &mut [f32]) {
    let ent = entropy_slice(probs);
    for i in 0..probs.len() {
        let p = probs[i];
        let one_hot = if i == chosen { 1.0 } else { 0.0 };
        let d_ent = if p > 1e-8 { -p * (p.ln() + ent) } else { 0.0 };
        out[i] = d_lp * (one_hot - p) + ent_w * d_ent;
    }
}

#[inline]
fn sample_cat<R: Rng>(probs: &[f32], rng: &mut R) -> usize {
    let u: f32 = rng.gen();
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    0
}

#[inline]
fn box_muller<R: Rng>(rng: &mut R) -> (f32, f32) {
    let u1 = rng.gen_range(1e-6_f32..1.0_f32);
    let u2 = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    let r = (-2.0 * u1.ln()).sqrt();
    (r * u2.cos(), r * u2.sin())
}
