use crate::rl::obs::DualHandAction;
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer, PpoStats, RlConfig};
use crate::rl::spatial::{
    pool_spatial_features, LiveActionMask, SpatialObservation, SCALAR_OBS_DIM, SPATIAL_POOL_DIM,
};
use crate::runes::{OffHandMode, RUNE_ACTION_COUNT};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const CHECKPOINT_VERSION_V2: u32 = 3; // v2.2 minGRU(128) + RMSNorm + SiLU
pub const SPATIAL_EMBED_DIM: usize = 48;
pub const FUSED_IN_DIM: usize = SCALAR_OBS_DIM + SPATIAL_EMBED_DIM; // 240
pub const MLP_DIM_V2: usize = 128;
pub const GRU_DIM_V2: usize = 128;

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
pub fn symlog(x: f32) -> f32 {
    x.signum() * (1.0 + x.abs()).ln()
}

#[inline]
pub fn symexp(x: f32) -> f32 {
    x.signum() * (x.abs().clamp(0.0, 12.0).exp() - 1.0)
}

/// Best-of-3 series tracker: persists minGRU hidden state across rounds against the SAME opponent!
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

    pub fn reset_for_new_opponent(&mut self, new_opp_id: usize) {
        self.opponent_id = new_opp_id;
        self.my_wins = 0;
        self.opp_wins = 0;
        self.round_num = 1;
        self.round_boundary_flag = false;
        self.h_state = [0.0; GRU_DIM_V2];
    }
}

/// Minimal Gated Recurrent Unit (`minGRU`, Feng et al., ICLR 2025, arXiv:2410.01201):
/// Removes `h_{t-1}` matrix dependencies from the gates -> only 2 weight matrices (`w_z`, `w_n`)
/// instead of 6! 3x faster forward/backward AND enables zero-matmul Truncated BPTT across time!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinGruCell {
    pub w_z: LinearLayer, // MLP_DIM_V2 -> GRU_DIM_V2 (update gate)
    pub w_n: LinearLayer, // MLP_DIM_V2 -> GRU_DIM_V2 (candidate state)
}

impl MinGruCell {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        Self {
            w_z: LinearLayer::new(MLP_DIM_V2, GRU_DIM_V2, 0.9, rng),
            w_n: LinearLayer::new(MLP_DIM_V2, GRU_DIM_V2, 1.0, rng),
        }
    }

    #[inline]
    pub fn forward(&self, x: &[f32; MLP_DIM_V2], h_prev: &[f32; GRU_DIM_V2]) -> MinGruCache {
        let mut wz = [0.0_f32; GRU_DIM_V2];
        let mut wn = [0.0_f32; GRU_DIM_V2];
        self.w_z.forward(x, &mut wz);
        self.w_n.forward(x, &mut wn);
        let mut z = [0.0_f32; GRU_DIM_V2];
        let mut n = [0.0_f32; GRU_DIM_V2];
        let mut h = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            let zv = sigmoid(wz[i]);
            let nv = fast_tanh(wn[i]);
            z[i] = zv;
            n[i] = nv;
            h[i] = (1.0 - zv) * h_prev[i] + zv * nv;
        }
        MinGruCache { z, n, h }
    }

    #[inline]
    pub fn forward_batch4(
        &self,
        xs: &[[f32; MLP_DIM_V2]; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
    ) -> [[f32; GRU_DIM_V2]; 4] {
        let mut wz = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut wn = [[0.0_f32; GRU_DIM_V2]; 4];
        self.w_z.forward_batch4(xs, &mut wz);
        self.w_n.forward_batch4(xs, &mut wn);
        let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                let zv = sigmoid(wz[b][i]);
                let nv = fast_tanh(wn[b][i]);
                h[b][i] = (1.0 - zv) * h_prevs[b][i] + zv * nv;
            }
        }
        h
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MinGruCache {
    pub z: [f32; GRU_DIM_V2],
    pub n: [f32; GRU_DIM_V2],
    pub h: [f32; GRU_DIM_V2],
}

/// v2.2 High-Speed Compact SOTA Architecture (~84K params, 2.9x smaller & faster than v2.0):
/// SpatialEncoder(152->48, SiLU) + Scalar(192) -> MLP(240->128, RMSNorm + SiLU) -> minGRU(128, Truncated BPTT) ->
/// Aim(2D) + Move(3) + Jump(2) + OffHandMode(2) + MainRune(43, masked) + OffRune(43, masked) + Symlog Value(1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGRUActorCritic {
    pub version: u32,
    pub spatial_fc: LinearLayer,     // 152 -> 48
    pub fc_fused: LinearLayer,       // 240 -> 128
    pub gru: MinGruCell,             // 128 -> 128 (2 matrices!)
    pub head_aim: LinearLayer,       // 128 -> 2
    pub aim_log_std: [f32; 2],
    pub head_move: LinearLayer,      // 128 -> 3
    pub head_jump: LinearLayer,      // 128 -> 2
    pub head_mode: LinearLayer,      // 128 -> 2
    pub head_main_rune: LinearLayer, // 128 -> 43
    pub head_off_rune: LinearLayer,  // 128 -> 43
    pub head_value: LinearLayer,     // 128 -> 1 (Symlog space!)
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
    pub gru_cache: MinGruCache,
    pub aim_mean: [f32; 2],
    pub logits_move: [f32; 3],
    pub logits_jump: [f32; 2],
    pub logits_mode: [f32; 2],
    pub logits_main_rune: [f32; RUNE_ACTION_COUNT],
    pub logits_off_rune: [f32; RUNE_ACTION_COUNT],
    pub value: f32, // decoded real value via symexp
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

#[inline]
fn rms_norm_in_place(v: &mut [f32]) -> f32 {
    let n = v.len() as f32;
    let ms = v.iter().map(|x| x * x).sum::<f32>() / n;
    let inv_rms = 1.0 / (ms + 1e-5).sqrt();
    for x in v.iter_mut() {
        *x *= inv_rms;
    }
    inv_rms
}

impl SpatialGRUActorCritic {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut net = Self {
            version: CHECKPOINT_VERSION_V2,
            spatial_fc: LinearLayer::new(SPATIAL_POOL_DIM, SPATIAL_EMBED_DIM, 1.414, rng),
            fc_fused: LinearLayer::new(FUSED_IN_DIM, MLP_DIM_V2, 1.414, rng),
            gru: MinGruCell::new(rng),
            head_aim: LinearLayer::new(GRU_DIM_V2, 2, 0.08, rng),
            aim_log_std: [-0.85, -0.85],
            head_move: LinearLayer::new(GRU_DIM_V2, 3, 0.08, rng),
            head_jump: LinearLayer::new(GRU_DIM_V2, 2, 0.08, rng),
            head_mode: LinearLayer::new(GRU_DIM_V2, 2, 0.08, rng),
            head_main_rune: LinearLayer::new(GRU_DIM_V2, RUNE_ACTION_COUNT, 0.05, rng),
            head_off_rune: LinearLayer::new(GRU_DIM_V2, RUNE_ACTION_COUNT, 0.05, rng),
            head_value: LinearLayer::new(GRU_DIM_V2, 1, 0.5, rng),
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
            + lin(&self.gru.w_n)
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
            *v = silu(*v);
        }

        let mut fused_in = [0.0; FUSED_IN_DIM];
        fused_in[..SCALAR_OBS_DIM].copy_from_slice(scalar);
        fused_in[SCALAR_OBS_DIM..].copy_from_slice(&spatial_emb);

        let mut mlp_out = [0.0; MLP_DIM_V2];
        self.fc_fused.forward(&fused_in, &mut mlp_out);
        rms_norm_in_place(&mut mlp_out);
        for v in &mut mlp_out {
            *v = silu(*v);
        }

        let gru_cache = self.gru.forward(&mlp_out, h_prev);
        let mut feat = [0.0_f32; GRU_DIM_V2];
        for i in 0..GRU_DIM_V2 {
            feat[i] = mlp_out[i] + gru_cache.h[i];
        }
        let h = &feat;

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
            value: symexp(val[0]),
        }
    }

    pub fn forward(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_from_pooled(&pooled, &obs.scalar, h_prev)
    }


    /// Evaluation policy: exact mean aim (zero aim jitter!) + low-temperature (T=0.65) masked discrete sampling
    /// so the agent never gets stuck in deterministic wall-staring loops while preserving sharp combat precision.
    pub fn act_eval<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (DualHandAction, [f32; GRU_DIM_V2]) {
        let out = self.forward(obs, h_prev);
        let inv_t = 1.0 / 0.65_f32;
        let p_move = softmax3(
            [out.logits_move[0] * inv_t, out.logits_move[1] * inv_t, out.logits_move[2] * inv_t],
            &[true, true, true],
        );
        let p_jump = softmax2([out.logits_jump[0] * inv_t, out.logits_jump[1] * inv_t]);
        let p_mode = softmax2([out.logits_mode[0] * inv_t, out.logits_mode[1] * inv_t]);
        let mut lm = [0.0_f32; RUNE_ACTION_COUNT];
        let mut lo = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            lm[i] = out.logits_main_rune[i] * inv_t;
            lo[i] = out.logits_off_rune[i] * inv_t;
        }
        let p_main = softmax_masked_43(&lm, &mask.main_rune);
        let p_off = softmax_masked_43(&lo, &mask.off_rune);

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
        let act = DualHandAction {
            aim_dx: out.aim_mean[0].clamp(-1.0, 1.0),
            aim_dy: out.aim_mean[1].clamp(-1.0, 1.0),
            move_dir,
            jump,
            main_hand,
            off_hand,
            is_live_rune_act: true,
            off_hand_mode,
        };
        (act, out.gru_cache.h)
    }

    pub fn sample_action<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (DualHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM]) {
        let out = self.forward(obs, h_prev);

        let std0 = self.aim_log_std[0].clamp(-2.2, 0.2).exp();
        let std1 = self.aim_log_std[1].clamp(-2.2, 0.2).exp();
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
                *v = silu(*v);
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
            rms_norm_in_place(&mut mlp_outs[b]);
            for v in &mut mlp_outs[b] {
                *v = silu(*v);
            }
        }

        let hs = self.gru.forward_batch4(&mlp_outs, h_prevs);
        let mut feats = [[0.0_f32; GRU_DIM_V2]; 4];
        for b in 0..4 {
            for i in 0..GRU_DIM_V2 {
                feats[b][i] = mlp_outs[b][i] + hs[b][i];
            }
        }

        let mut aim_raw = [[0.0_f32; 2]; 4];
        let mut logits_move = [[0.0_f32; 3]; 4];
        let mut logits_jump = [[0.0_f32; 2]; 4];
        let mut logits_mode = [[0.0_f32; 2]; 4];
        let mut logits_main_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut logits_off_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];
        let mut vals = [[0.0_f32; 1]; 4];

        self.head_aim.forward_batch4(&feats, &mut aim_raw);
        self.head_move.forward_batch4(&feats, &mut logits_move);
        self.head_jump.forward_batch4(&feats, &mut logits_jump);
        self.head_mode.forward_batch4(&feats, &mut logits_mode);
        self.head_main_rune.forward_batch4(&feats, &mut logits_main_rune);
        self.head_off_rune.forward_batch4(&feats, &mut logits_off_rune);
        self.head_value.forward_batch4(&feats, &mut vals);

        let std0 = self.aim_log_std[0].clamp(-2.2, 0.2).exp();
        let std1 = self.aim_log_std[1].clamp(-2.2, 0.2).exp();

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
            vs[b] = symexp(vals[b][0]);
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

    /// Fast `faer` BLAS-level GEMM Supervised Behavioral Cloning update (Cross-Entropy + Aim MSE + Symlog Value MSE).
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

        let mut indices: Vec<usize> = (0..n).collect();
        let mb = batch_size.max(32).min(n);
        let mut grads = vec![0.0_f32; pc];

        let mut pools = vec![0.0_f32; mb * SPATIAL_POOL_DIM];
        let mut sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut sp_emb = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut mlp_rms = vec![0.0_f32; mb];
        let mut mlp_out = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut h_prev = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wz = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wn = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut z_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut n_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut h_out = vec![0.0_f32; mb * GRU_DIM_V2];

        let mut aim_raw = vec![0.0_f32; mb * 2];
        let mut l_move = vec![0.0_f32; mb * 3];
        let mut l_jump = vec![0.0_f32; mb * 2];
        let mut l_mode = vec![0.0_f32; mb * 2];
        let mut l_main = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut l_off = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut val_raw = vec![0.0_f32; mb];

        let mut d_aim = vec![0.0_f32; mb * 2];
        let mut d_move = vec![0.0_f32; mb * 3];
        let mut d_jump = vec![0.0_f32; mb * 2];
        let mut d_mode = vec![0.0_f32; mb * 2];
        let mut d_main = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_off = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_val = vec![0.0_f32; mb];

        let mut d_h = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_n_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_z_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_mlp = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut d_sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];

        let off_sp = 0;
        let off_fc = off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let off_wz = off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let off_wn = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let off_heads = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();

        let mut last_loss = 0.0_f32;
        let mut last_acc = 0.0_f32;

        for _ in 0..epochs.max(1) {
            indices.shuffle(rng);
            let mut ep_loss = 0.0_f32;
            let mut ep_correct = 0usize;
            let mut ep_count = 0usize;

            let mut start = 0;
            while start < n {
                let end = (start + mb).min(n);
                let m = end - start;
                let inv_c = 1.0 / m as f32;
                grads.fill(0.0);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                        .copy_from_slice(&smp.spatial_pool);
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&smp.h_prev);
                }

                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, &self.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut fused[s * FUSED_IN_DIM..(s + 1) * FUSED_IN_DIM];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&samples[indices[start + s]].scalar);
                    dst[SCALAR_OBS_DIM..].copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                }
                gemm_fwd_bias(&fused, m, FUSED_IN_DIM, &self.fc_fused.w, &self.fc_fused.b, MLP_DIM_V2, &mut mlp_pre);
                for s in 0..m {
                    let row = &mut mlp_pre[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    mlp_rms[s] = rms_norm_in_place(row);
                    let out_r = &mut mlp_out[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    for i in 0..MLP_DIM_V2 {
                        out_r[i] = silu(row[i]);
                    }
                }

                // minGRU forward (2 matmuls!)
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_z.w, &self.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_n.w, &self.gru.w_n.b, GRU_DIM_V2, &mut wn);
                for i in 0..m * GRU_DIM_V2 {
                    let zv = sigmoid(wz[i]);
                    let nv = fast_tanh(wn[i]);
                    z_buf[i] = zv;
                    n_buf[i] = nv;
                    h_out[i] = mlp_out[i] + (1.0 - zv) * h_prev[i] + zv * nv;
                }

                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_aim.w, &self.head_aim.b, 2, &mut aim_raw);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_move.w, &self.head_move.b, 3, &mut l_move);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_jump.w, &self.head_jump.b, 2, &mut l_jump);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_mode.w, &self.head_mode.b, 2, &mut l_mode);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_main_rune.w, &self.head_main_rune.b, RUNE_ACTION_COUNT, &mut l_main);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_off_rune.w, &self.head_off_rune.b, RUNE_ACTION_COUNT, &mut l_off);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_value.w, &self.head_value.b, 1, &mut val_raw);

                d_main[..m * RUNE_ACTION_COUNT].fill(0.0);
                d_off[..m * RUNE_ACTION_COUNT].fill(0.0);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    let m0 = fast_tanh(aim_raw[s * 2]);
                    let m1 = fast_tanh(aim_raw[s * 2 + 1]);
                    let p_move = softmax3([l_move[s * 3], l_move[s * 3 + 1], l_move[s * 3 + 2]], &[true, true, true]);
                    let p_jump = softmax2([l_jump[s * 2], l_jump[s * 2 + 1]]);
                    let p_mode = softmax2([l_mode[s * 2], l_mode[s * 2 + 1]]);
                    let lm_arr: &[f32; RUNE_ACTION_COUNT] = l_main[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let lo_arr: &[f32; RUNE_ACTION_COUNT] = l_off[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let p_main = softmax_masked_43(lm_arr, &smp.mask.main_rune);
                    let p_off = softmax_masked_43(lo_arr, &smp.mask.off_rune);

                    let t_move = (smp.target_action.move_dir as usize).min(2);
                    let t_jump = (smp.target_action.jump as usize).min(1);
                    let t_mode = usize::from(smp.target_action.off_hand_mode == OffHandMode::Guard);
                    let t_main = (smp.target_action.main_hand as usize).min(RUNE_ACTION_COUNT - 1);
                    let t_off = (smp.target_action.off_hand as usize).min(RUNE_ACTION_COUNT - 1);

                    let ce = -p_move[t_move].max(1e-8).ln()
                        - p_jump[t_jump].max(1e-8).ln()
                        - p_mode[t_mode].max(1e-8).ln()
                        - 1.6 * p_main[t_main].max(1e-8).ln()
                        - 1.6 * p_off[t_off].max(1e-8).ln();
                    let ae0 = m0 - smp.target_action.aim_dx.clamp(-1.0, 1.0);
                    let ae1 = m1 - smp.target_action.aim_dy.clamp(-1.0, 1.0);
                    let target_v_sym = symlog(smp.target_return);
                    let verr = (val_raw[s] - target_v_sym).clamp(-4.0, 4.0);
                    ep_loss += ce + 5.0 * (ae0 * ae0 + ae1 * ae1) + 0.25 * verr * verr;

                    let pred_main = p_main.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
                    if pred_main == t_main {
                        ep_correct += 1;
                    }

                    d_aim[s * 2] = 10.0 * ae0 * (1.0 - m0 * m0) * inv_c;
                    d_aim[s * 2 + 1] = 10.0 * ae1 * (1.0 - m1 * m1) * inv_c;
                    let jump_w = if t_jump == 1 { 5.0 } else { 1.0 };
                    let main_w = if t_main == 1 { 4.5 } else if t_main > 0 { 3.5 } else { 1.0 };
                    let off_w = if t_off == 1 { 3.5 } else if t_off > 0 { 2.5 } else { 1.0 };
                    for i in 0..3 { d_move[s * 3 + i] = 1.5 * (p_move[i] - f32::from(i == t_move)) * inv_c; }
                    for i in 0..2 { d_jump[s * 2 + i] = jump_w * (p_jump[i] - f32::from(i == t_jump)) * inv_c; }
                    for i in 0..2 { d_mode[s * 2 + i] = (p_mode[i] - f32::from(i == t_mode)) * inv_c; }
                    for i in 0..RUNE_ACTION_COUNT {
                        if smp.mask.main_rune[i] {
                            d_main[s * RUNE_ACTION_COUNT + i] = main_w * (p_main[i] - f32::from(i == t_main)) * inv_c;
                        }
                        if smp.mask.off_rune[i] {
                            d_off[s * RUNE_ACTION_COUNT + i] = off_w * (p_off[i] - f32::from(i == t_off)) * inv_c;
                        }
                    }
                    d_val[s] = 0.5 * verr * inv_c;
                }

                // Batched backward
                d_h[..m * GRU_DIM_V2].fill(0.0);
                let mut cursor = off_heads;
                macro_rules! bp_h {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&h_out, &$dy, m, GRU_DIM_V2, &$layer.w, $od, Some(&mut d_h), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_h!(self.head_aim, d_aim, 2);
                cursor += 2;
                bp_h!(self.head_move, d_move, 3);
                bp_h!(self.head_jump, d_jump, 2);
                bp_h!(self.head_mode, d_mode, 2);
                bp_h!(self.head_main_rune, d_main, RUNE_ACTION_COUNT);
                bp_h!(self.head_off_rune, d_off, RUNE_ACTION_COUNT);
                bp_h!(self.head_value, d_val, 1);
                let _ = cursor;

                for i in 0..m * GRU_DIM_V2 {
                    let dh = d_h[i];
                    let zv = z_buf[i];
                    let nv = n_buf[i];
                    d_n_pre[i] = dh * zv * (1.0 - nv * nv);
                    d_z_pre[i] = dh * (nv - h_prev[i]) * zv * (1.0 - zv);
                }
                d_mlp[..m * MLP_DIM_V2].copy_from_slice(&d_h[..m * GRU_DIM_V2]);
                {
                    let wl = self.gru.w_n.w.len();
                    let bl = self.gru.w_n.b.len();
                    let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.gru.w_z.w.len();
                    let bl = self.gru.w_z.b.len();
                    let (gw, gb) = grads[off_wz..off_wz + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_z_pre, m, MLP_DIM_V2, &self.gru.w_z.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }

                for s in 0..m {
                    let inv_rms = mlp_rms[s];
                    let off = s * MLP_DIM_V2;
                    for i in 0..MLP_DIM_V2 {
                        d_mlp_pre[off + i] = d_mlp[off + i] * silu_grad(mlp_pre[off + i]) * inv_rms;
                    }
                }
                d_fused[..m * FUSED_IN_DIM].fill(0.0);
                {
                    let wl = self.fc_fused.w.len();
                    let bl = self.fc_fused.b.len();
                    let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&fused, &d_mlp_pre, m, FUSED_IN_DIM, &self.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                for s in 0..m {
                    for i in 0..SPATIAL_EMBED_DIM {
                        d_sp_pre[s * SPATIAL_EMBED_DIM + i] =
                            d_fused[s * FUSED_IN_DIM + SCALAR_OBS_DIM + i] * silu_grad(sp_pre[s * SPATIAL_EMBED_DIM + i]);
                    }
                }
                {
                    let wl = self.spatial_fc.w.len();
                    let bl = self.spatial_fc.b.len();
                    let (gw, gb) = grads[off_sp..off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }

                let gnorm = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_scale = if gnorm > 1.5 && gnorm > 0.0 { 1.5 / gnorm } else { 1.0 };
                self.adamw_step(&grads, clip_scale, lr, 1e-4);

                ep_count += m;
                start = end;
            }
            last_loss = ep_loss / ep_count.max(1) as f32;
            last_acc = ep_correct as f32 / ep_count.max(1) as f32;
        }
        (last_loss, last_acc)
    }

    /// Full-minibatch `faer` BLAS-level GEMM PPO update with:
    /// - minGRU Truncated BPTT across sequential steps (zero extra matmul!)
    /// - Symlog value targets (DreamerV3)
    /// - Separate higher entropy weight on 43-way RuneHeads (1.6x) to unlock all 40 runes
    /// - Approximate KL early stopping (`target_kl = 0.04`)
    pub fn ppo_update_faer(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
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

        let mb = cfg.minibatch_size.max(32).min(n);
        let mut grads = vec![0.0_f32; pc];

        let mut pools = vec![0.0_f32; mb * SPATIAL_POOL_DIM];
        let mut sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut sp_emb = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut mlp_rms = vec![0.0_f32; mb];
        let mut mlp_out = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut h_prev = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wz = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wn = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut z_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut n_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut h_out = vec![0.0_f32; mb * GRU_DIM_V2];

        let mut aim_raw = vec![0.0_f32; mb * 2];
        let mut l_move = vec![0.0_f32; mb * 3];
        let mut l_jump = vec![0.0_f32; mb * 2];
        let mut l_mode = vec![0.0_f32; mb * 2];
        let mut l_main = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut l_off = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut val_raw = vec![0.0_f32; mb];

        let mut d_aim = vec![0.0_f32; mb * 2];
        let mut d_move = vec![0.0_f32; mb * 3];
        let mut d_jump = vec![0.0_f32; mb * 2];
        let mut d_mode = vec![0.0_f32; mb * 2];
        let mut d_main = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_off = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_val = vec![0.0_f32; mb];

        let mut d_h = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_n_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_z_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_mlp = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut d_sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];

        let off_sp = 0;
        let off_fc = off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let off_wz = off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let off_wn = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let off_heads = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();

        let mut total_ploss = 0.0_f32;
        let mut total_vloss = 0.0_f32;
        let mut total_ent = 0.0_f32;
        let mut total_gnorm = 0.0_f32;
        let mut updates = 0usize;

        'epochs: for _epoch in 0..cfg.epochs {
            let mut epoch_kl_sum = 0.0_f32;
            let mut epoch_kl_cnt = 0usize;
            let mut start = 0;
            while start < n {
                let end = (start + mb).min(n);
                let m = end - start;
                let count = m as f32;
                grads.fill(0.0);

                for s in 0..m {
                    let tr = &batch[start + s];
                    pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                        .copy_from_slice(&tr.spatial_pool);
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&tr.h_prev);
                }

                // 1. Batched Forward via faer GEMM
                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, &self.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut fused[s * FUSED_IN_DIM..(s + 1) * FUSED_IN_DIM];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&batch[start + s].scalar);
                    dst[SCALAR_OBS_DIM..].copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                }
                gemm_fwd_bias(&fused, m, FUSED_IN_DIM, &self.fc_fused.w, &self.fc_fused.b, MLP_DIM_V2, &mut mlp_pre);
                for s in 0..m {
                    let row = &mut mlp_pre[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    mlp_rms[s] = rms_norm_in_place(row);
                    let out_r = &mut mlp_out[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    for i in 0..MLP_DIM_V2 {
                        out_r[i] = silu(row[i]);
                    }
                }

                // minGRU forward (2 matmuls!) + sequential recurrence + Residual Skip-Connection (feat = mlp_out + h_t)
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_z.w, &self.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_n.w, &self.gru.w_n.b, GRU_DIM_V2, &mut wn);
                let mut h_state_prev = [0.0_f32; GRU_DIM_V2];
                for s in 0..m {
                    let off = s * GRU_DIM_V2;
                    let use_prev_out = s > 0 && !batch[start + s - 1].done;
                    if use_prev_out {
                        h_prev[off..off + GRU_DIM_V2].copy_from_slice(&h_state_prev);
                    }
                    for i in 0..GRU_DIM_V2 {
                        let zv = sigmoid(wz[off + i]);
                        let nv = fast_tanh(wn[off + i]);
                        let h_new = (1.0 - zv) * h_prev[off + i] + zv * nv;
                        z_buf[off + i] = zv;
                        n_buf[off + i] = nv;
                        h_state_prev[i] = h_new;
                        h_out[off + i] = mlp_out[off + i] + h_new;
                    }
                }

                // Heads forward
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_aim.w, &self.head_aim.b, 2, &mut aim_raw);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_move.w, &self.head_move.b, 3, &mut l_move);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_jump.w, &self.head_jump.b, 2, &mut l_jump);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_mode.w, &self.head_mode.b, 2, &mut l_mode);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_main_rune.w, &self.head_main_rune.b, RUNE_ACTION_COUNT, &mut l_main);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_off_rune.w, &self.head_off_rune.b, RUNE_ACTION_COUNT, &mut l_off);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_value.w, &self.head_value.b, 1, &mut val_raw);

                // 2. PPO Losses & Output Gradients
                let std0 = self.aim_log_std[0].clamp(-2.2, 0.2).exp();
                let std1 = self.aim_log_std[1].clamp(-2.2, 0.2).exp();
                let ent_w_move = -cfg.entropy_coef / count;
                let ent_w_rune = -(cfg.entropy_coef * 1.6) / count; // Higher entropy on 43-rune heads!
                let mut d_log_std0 = 0.0_f32;
                let mut d_log_std1 = 0.0_f32;
                let mut mb_ploss = 0.0_f32;
                let mut mb_vloss = 0.0_f32;
                let mut mb_ent = 0.0_f32;

                for s in 0..m {
                    let tr = &batch[start + s];
                    let adv = advantages[start + s];
                    let ret_sym = symlog(returns[start + s]);
                    let old_v_sym = symlog(tr.value);
                    let m0 = fast_tanh(aim_raw[s * 2]);
                    let m1 = fast_tanh(aim_raw[s * 2 + 1]);
                    let p_move = softmax3([l_move[s * 3], l_move[s * 3 + 1], l_move[s * 3 + 2]], &[true, true, true]);
                    let p_jump = softmax2([l_jump[s * 2], l_jump[s * 2 + 1]]);
                    let p_mode = softmax2([l_mode[s * 2], l_mode[s * 2 + 1]]);
                    let lm_arr: &[f32; RUNE_ACTION_COUNT] = l_main[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let lo_arr: &[f32; RUNE_ACTION_COUNT] = l_off[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let p_main = softmax_masked_43(lm_arr, &tr.mask.main_rune);
                    let p_off = softmax_masked_43(lo_arr, &tr.mask.off_rune);
                    let mode_idx = usize::from(tr.action.off_hand_mode == OffHandMode::Guard);

                    let new_lp = gaussian_log_prob(tr.action.aim_dx, m0, std0)
                        + gaussian_log_prob(tr.action.aim_dy, m1, std1)
                        + p_move[tr.action.move_dir as usize].max(1e-8).ln()
                        + p_jump[tr.action.jump as usize].max(1e-8).ln()
                        + p_mode[mode_idx].max(1e-8).ln()
                        + p_main[tr.action.main_hand as usize].max(1e-8).ln()
                        + p_off[tr.action.off_hand as usize].max(1e-8).ln();

                    let log_ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0);
                    let ratio = log_ratio.exp();
                    // Schulman k3 approx_kl estimator
                    epoch_kl_sum += (ratio - 1.0) - log_ratio;
                    epoch_kl_cnt += 1;

                    let surr1 = ratio * adv;
                    let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
                    let clipped = (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
                        || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps);
                    mb_ploss += -surr1.min(surr2);
                    let d_lp = if clipped { 0.0 } else { -ratio * adv / count };

                    // Symlog value loss (DreamerV3)
                    let val_s = val_raw[s];
                    let v_clipped = old_v_sym + (val_s - old_v_sym).clamp(-cfg.value_clip_eps, cfg.value_clip_eps);
                    mb_vloss += 0.5 * (val_s - ret_sym).powi(2).max((v_clipped - ret_sym).powi(2));
                    d_val[s] = cfg.value_coef * (val_s - ret_sym).clamp(-4.0, 4.0) / count;

                    mb_ent += entropy_slice(&p_move)
                        + entropy_slice(&p_jump)
                        + entropy_slice(&p_mode)
                        + entropy_slice(&p_main)
                        + entropy_slice(&p_off);

                    let err0 = (tr.action.aim_dx - m0) / (std0 * std0);
                    let err1 = (tr.action.aim_dy - m1) / (std1 * std1);
                    d_aim[s * 2] = d_lp * err0 * (1.0 - m0 * m0);
                    d_aim[s * 2 + 1] = d_lp * err1 * (1.0 - m1 * m1);
                    d_log_std0 += d_lp * ((tr.action.aim_dx - m0).powi(2) / (std0 * std0) - 1.0);
                    d_log_std1 += d_lp * ((tr.action.aim_dy - m1).powi(2) / (std1 * std1) - 1.0);

                    cat_logit_grad_slice(&p_move, tr.action.move_dir as usize, d_lp, ent_w_move, &mut d_move[s * 3..(s + 1) * 3]);
                    cat_logit_grad_slice(&p_jump, tr.action.jump as usize, d_lp, ent_w_move, &mut d_jump[s * 2..(s + 1) * 2]);
                    cat_logit_grad_slice(&p_mode, mode_idx, d_lp, ent_w_move, &mut d_mode[s * 2..(s + 1) * 2]);
                    cat_logit_grad_slice(&p_main, tr.action.main_hand as usize, d_lp, ent_w_rune, &mut d_main[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]);
                    cat_logit_grad_slice(&p_off, tr.action.off_hand as usize, d_lp, ent_w_rune, &mut d_off[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]);
                }

                // 3. Batched Backward via faer GEMM
                d_h[..m * GRU_DIM_V2].fill(0.0);
                let mut cursor = off_heads;
                macro_rules! bp_head_faer {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&h_out, &$dy, m, GRU_DIM_V2, &$layer.w, $od, Some(&mut d_h), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_head_faer!(self.head_aim, d_aim, 2);
                grads[cursor] += d_log_std0;
                grads[cursor + 1] += d_log_std1;
                cursor += 2;
                bp_head_faer!(self.head_move, d_move, 3);
                bp_head_faer!(self.head_jump, d_jump, 2);
                bp_head_faer!(self.head_mode, d_mode, 2);
                bp_head_faer!(self.head_main_rune, d_main, RUNE_ACTION_COUNT);
                bp_head_faer!(self.head_off_rune, d_off, RUNE_ACTION_COUNT);
                bp_head_faer!(self.head_value, d_val, 1);
                let _ = cursor;

                // True Truncated BPTT through minGRU (up to 16-step horizon, zero extra matmuls!)
                let mut dh_carry = [0.0_f32; GRU_DIM_V2];
                let mut bptt_len = 0usize;
                for s in (0..m).rev() {
                    let off = s * GRU_DIM_V2;
                    if batch[start + s].done || bptt_len >= 16 {
                        dh_carry = [0.0_f32; GRU_DIM_V2];
                        bptt_len = 0;
                    }
                    for i in 0..GRU_DIM_V2 {
                        let dh = d_h[off + i] + dh_carry[i];
                        let zv = z_buf[off + i];
                        let nv = n_buf[off + i];
                        d_n_pre[off + i] = dh * zv * (1.0 - nv * nv);
                        d_z_pre[off + i] = dh * (nv - h_prev[off + i]) * zv * (1.0 - zv);
                        dh_carry[i] = dh * (1.0 - zv);
                    }
                    bptt_len += 1;
                }

                d_mlp[..m * MLP_DIM_V2].copy_from_slice(&d_h[..m * GRU_DIM_V2]);
                {
                    let wl = self.gru.w_n.w.len();
                    let bl = self.gru.w_n.b.len();
                    let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.gru.w_z.w.len();
                    let bl = self.gru.w_z.b.len();
                    let (gw, gb) = grads[off_wz..off_wz + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_z_pre, m, MLP_DIM_V2, &self.gru.w_z.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }

                for s in 0..m {
                    let inv_rms = mlp_rms[s];
                    let off = s * MLP_DIM_V2;
                    for i in 0..MLP_DIM_V2 {
                        d_mlp_pre[off + i] = d_mlp[off + i] * silu_grad(mlp_pre[off + i]) * inv_rms;
                    }
                }
                d_fused[..m * FUSED_IN_DIM].fill(0.0);
                {
                    let wl = self.fc_fused.w.len();
                    let bl = self.fc_fused.b.len();
                    let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&fused, &d_mlp_pre, m, FUSED_IN_DIM, &self.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                for s in 0..m {
                    for i in 0..SPATIAL_EMBED_DIM {
                        d_sp_pre[s * SPATIAL_EMBED_DIM + i] =
                            d_fused[s * FUSED_IN_DIM + SCALAR_OBS_DIM + i] * silu_grad(sp_pre[s * SPATIAL_EMBED_DIM + i]);
                    }
                }
                {
                    let wl = self.spatial_fc.w.len();
                    let bl = self.spatial_fc.b.len();
                    let (gw, gb) = grads[off_sp..off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }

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

            // CleanRL KL early-stopping (`target_kl = 0.04`)
            if epoch_kl_cnt > 0 && (epoch_kl_sum / epoch_kl_cnt as f32) > 0.04 {
                break 'epochs;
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

    pub fn ppo_update(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        self.ppo_update_faer(batch, cfg)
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
        step_lin!(self.gru.w_n);
        step_lin!(self.head_aim);
        apply_slice(&mut self.aim_log_std, false);
        self.aim_log_std[0] = self.aim_log_std[0].clamp(-2.2, 0.2);
        self.aim_log_std[1] = self.aim_log_std[1].clamp(-2.2, 0.2);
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
                "Incompatible checkpoint version {} (expected {})",
                net.version, CHECKPOINT_VERSION_V2
            ));
        }
        let pc = net.param_count();
        net.adam_m = vec![0.0; pc];
        net.adam_v = vec![0.0; pc];
        Ok(net)
    }
}

#[inline]
fn gemm_fwd_bias(
    x: &[f32],
    m: usize,
    in_d: usize,
    w: &[f32],
    b: &[f32],
    out_d: usize,
    y: &mut [f32],
) {
    let xm = MatRef::from_row_major_slice(&x[..m * in_d], m, in_d);
    let wm = MatRef::from_row_major_slice(&w[..out_d * in_d], out_d, in_d);
    let ym = MatMut::from_row_major_slice_mut(&mut y[..m * out_d], m, out_d);
    matmul(ym, Accum::Replace, xm, wm.transpose(), 1.0_f32, Par::Seq);
    for s in 0..m {
        let row = &mut y[s * out_d..(s + 1) * out_d];
        for o in 0..out_d {
            row[o] += b[o];
        }
    }
}

#[inline]
fn gemm_bwd(
    x: &[f32],
    dy: &[f32],
    m: usize,
    in_d: usize,
    w: &[f32],
    out_d: usize,
    dx_opt: Option<&mut [f32]>,
    gw: &mut [f32],
    gb: &mut [f32],
) {
    let xm = MatRef::from_row_major_slice(&x[..m * in_d], m, in_d);
    let dym = MatRef::from_row_major_slice(&dy[..m * out_d], m, out_d);
    let gwm = MatMut::from_row_major_slice_mut(&mut gw[..out_d * in_d], out_d, in_d);
    matmul(gwm, Accum::Add, dym.transpose(), xm, 1.0_f32, Par::Seq);
    for s in 0..m {
        let row = &dy[s * out_d..(s + 1) * out_d];
        for o in 0..out_d {
            gb[o] += row[o];
        }
    }
    if let Some(dx) = dx_opt {
        let wm = MatRef::from_row_major_slice(&w[..out_d * in_d], out_d, in_d);
        let dxm = MatMut::from_row_major_slice_mut(&mut dx[..m * in_d], m, in_d);
        matmul(dxm, Accum::Add, dym, wm, 1.0_f32, Par::Seq);
    }
}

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
