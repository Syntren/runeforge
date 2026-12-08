use crate::rl::checkpoint::AdamStateData;
use crate::rl::obs::{SingleHandAction, PRIV_CRITIC_DIM};
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer, PpoStats, RlConfig};
use crate::rl::spatial::{
    decode_discrete_polar_aim, encode_discrete_polar_aim_target, pool_spatial_features,
    LiveActionMask, SpatialObservation, N_DIST_BINS, N_EGO_ANG_BINS, N_REL_ANG_BINS,
    RUNE_BUF_SLOTS, RUNE_VOCAB_SIZE, SCALAR_OBS_DIM, SPATIAL_POOL_DIM,
};
use crate::runes::RUNE_ACTION_COUNT;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const CHECKPOINT_VERSION_V2: u32 = 40; // v3.3.0 Exp 5: Decoupled Actor/Critic + HL-Gauss + Discrete Polar Aim + RuneBufSeq
pub const SPATIAL_EMBED_DIM: usize = 48;
pub const BUF_TOKEN_DIM: usize = 8;
pub const BUF_EMBED_DIM: usize = RUNE_BUF_SLOTS * BUF_TOKEN_DIM; // 64
pub const FUSED_IN_DIM: usize = SCALAR_OBS_DIM + SPATIAL_EMBED_DIM + BUF_EMBED_DIM; // 384
pub const CRITIC_FUSED_IN_DIM: usize = FUSED_IN_DIM + PRIV_CRITIC_DIM; // 400
pub const MLP_DIM_V2: usize = 128;
pub const GRU_DIM_V2: usize = 128;
pub const AIM_HIDDEN_DIM: usize = 64;

#[inline]
fn init_buf_emb<R: Rng>(rng: &mut R) -> Vec<f32> {
    let n = RUNE_VOCAB_SIZE * BUF_TOKEN_DIM;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(rng.gen_range(-0.15..0.15));
    }
    v
}

#[inline]
fn encode_buf_tokens(emb: &[f32], ids: &[u8; RUNE_BUF_SLOTS], out: &mut [f32]) {
    for (slot, &id) in ids.iter().enumerate() {
        let tok = (id as usize).min(RUNE_VOCAB_SIZE - 1);
        let src = &emb[tok * BUF_TOKEN_DIM..(tok + 1) * BUF_TOKEN_DIM];
        out[slot * BUF_TOKEN_DIM..(slot + 1) * BUF_TOKEN_DIM].copy_from_slice(src);
    }
}

#[inline]
fn bwd_buf_tokens(d_buf: &[f32], ids: &[u8; RUNE_BUF_SLOTS], grad_emb: &mut [f32]) {
    for (slot, &id) in ids.iter().enumerate() {
        let tok = (id as usize).min(RUNE_VOCAB_SIZE - 1);
        let src = &d_buf[slot * BUF_TOKEN_DIM..(slot + 1) * BUF_TOKEN_DIM];
        let dst = &mut grad_emb[tok * BUF_TOKEN_DIM..(tok + 1) * BUF_TOKEN_DIM];
        for k in 0..BUF_TOKEN_DIM {
            dst[k] += src[k];
        }
    }
}

pub const N_VALUE_BINS: usize = 31;
pub const VALUE_BIN_MIN: f32 = -4.2;
pub const VALUE_BIN_MAX: f32 = 4.2;
pub const VALUE_BIN_WIDTH: f32 = (VALUE_BIN_MAX - VALUE_BIN_MIN) / (N_VALUE_BINS as f32);
pub const HL_GAUSS_SIGMA: f32 = 0.75 * VALUE_BIN_WIDTH;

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

#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn norm_cdf(z: f32) -> f32 {
    0.5 * (1.0 + erf_approx(z * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn value_bin_center(k: usize) -> f32 {
    VALUE_BIN_MIN + ((k as f32) + 0.5) * VALUE_BIN_WIDTH
}

#[inline]
pub fn hl_gauss_target(ret_real: f32, out: &mut [f32; N_VALUE_BINS]) {
    let y = symlog(ret_real).clamp(VALUE_BIN_MIN + 0.5 * VALUE_BIN_WIDTH, VALUE_BIN_MAX - 0.5 * VALUE_BIN_WIDTH);
    let inv_sig = 1.0 / HL_GAUSS_SIGMA;
    let mut prev_cdf = 0.0_f32;
    let mut sum = 0.0_f32;
    for k in 0..N_VALUE_BINS {
        let next_cdf = if k + 1 == N_VALUE_BINS {
            1.0
        } else {
            let edge = VALUE_BIN_MIN + ((k + 1) as f32) * VALUE_BIN_WIDTH;
            norm_cdf((edge - y) * inv_sig)
        };
        let pk = (next_cdf - prev_cdf).max(0.0);
        out[k] = pk;
        sum += pk;
        prev_cdf = next_cdf;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in out.iter_mut() {
            *v *= inv;
        }
    } else {
        out[N_VALUE_BINS / 2] = 1.0;
    }
}

#[inline]
pub fn softmax_fixed<const N: usize>(logits: &[f32]) -> [f32; N] {
    let mut max_v = -1e9_f32;
    for k in 0..N {
        if logits[k] > max_v {
            max_v = logits[k];
        }
    }
    let mut probs = [0.0_f32; N];
    let mut sum = 0.0_f32;
    for k in 0..N {
        let e = (logits[k] - max_v).exp();
        probs[k] = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 / (N as f32) };
    for k in 0..N {
        probs[k] *= inv;
    }
    probs
}

#[inline]
pub fn softmax_value_bins(logits: &[f32]) -> [f32; N_VALUE_BINS] {
    softmax_fixed::<N_VALUE_BINS>(logits)
}

#[inline]
fn argmax_slice(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[inline]
pub fn hl_gauss_expected_value(probs: &[f32; N_VALUE_BINS]) -> f32 {
    let mut v_sym = 0.0_f32;
    for k in 0..N_VALUE_BINS {
        v_sym += probs[k] * value_bin_center(k);
    }
    symexp(v_sym)
}

#[inline]
fn hl_gauss_kl_and_grad(ret_real: f32, logits: &[f32], grad_scale: f32, d_logits: &mut [f32]) -> f32 {
    let mut q = [0.0_f32; N_VALUE_BINS];
    hl_gauss_target(ret_real, &mut q);
    let p = softmax_value_bins(logits);
    let mut kl = 0.0_f32;
    for k in 0..N_VALUE_BINS {
        let qk = q[k];
        let pk = p[k].max(1e-8);
        if qk > 1e-8 {
            kl += qk * (qk.ln() - pk.ln());
        }
        d_logits[k] = grad_scale * (p[k] - qk);
    }
    kl.max(0.0)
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

/// Separate Critic trunk (SpatialFC -> Fused MLP -> minGRU -> Symlog Value)
/// so Value Loss gradients never destabilize Actor aim or rune features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticNet {
    pub spatial_fc: LinearLayer,
    pub fc_fused: LinearLayer,
    pub gru: MinGruCell,
    pub head_value: LinearLayer,
    pub buf_emb: Vec<f32>, // 45 * 8
    #[serde(skip)]
    pub adam_m: Vec<f32>,
    #[serde(skip)]
    pub adam_v: Vec<f32>,
    #[serde(skip)]
    pub adam_t: u32,
}

impl CriticNet {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut c = Self {
            spatial_fc: LinearLayer::new(SPATIAL_POOL_DIM, SPATIAL_EMBED_DIM, 1.414, rng),
            fc_fused: LinearLayer::new(CRITIC_FUSED_IN_DIM, MLP_DIM_V2, 1.414, rng),
            gru: MinGruCell::new(rng),
            head_value: LinearLayer::new(GRU_DIM_V2, N_VALUE_BINS, 0.05, rng),
            buf_emb: init_buf_emb(rng),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        };
        let pc = c.param_count();
        c.adam_m = vec![0.0; pc];
        c.adam_v = vec![0.0; pc];
        c
    }

    pub fn param_count(&self) -> usize {
        let lin = |l: &LinearLayer| l.w.len() + l.b.len();
        lin(&self.spatial_fc)
            + lin(&self.fc_fused)
            + lin(&self.gru.w_z)
            + lin(&self.gru.w_n)
            + lin(&self.head_value)
            + self.buf_emb.len()
    }

    #[inline]
    pub fn forward_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
        priv_critic: &[f32; PRIV_CRITIC_DIM],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> (f32, [f32; GRU_DIM_V2]) {
        let mut spatial_emb = [0.0; SPATIAL_EMBED_DIM];
        self.spatial_fc.forward(spatial_pool, &mut spatial_emb);
        for v in &mut spatial_emb {
            *v = silu(*v);
        }
        let mut fused_in = [0.0; CRITIC_FUSED_IN_DIM];
        fused_in[..SCALAR_OBS_DIM].copy_from_slice(scalar);
        fused_in[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM].copy_from_slice(&spatial_emb);
        encode_buf_tokens(
            &self.buf_emb,
            rune_buf_ids,
            &mut fused_in[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
        );
        fused_in[FUSED_IN_DIM..].copy_from_slice(priv_critic);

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
        let mut val_logits = [0.0; N_VALUE_BINS];
        self.head_value.forward(&feat, &mut val_logits);
        let probs = softmax_value_bins(&val_logits);
        (hl_gauss_expected_value(&probs), gru_cache.h)
    }

    #[inline]
    pub fn forward_batch4(
        &self,
        pools: &[[f32; SPATIAL_POOL_DIM]; 4],
        obs: &[SpatialObservation; 4],
        privs: &[[f32; PRIV_CRITIC_DIM]; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
    ) -> ([f32; 4], [[f32; GRU_DIM_V2]; 4]) {
        let mut spatial_embs = [[0.0_f32; SPATIAL_EMBED_DIM]; 4];
        self.spatial_fc.forward_batch4(pools, &mut spatial_embs);
        for b in 0..4 {
            for v in &mut spatial_embs[b] {
                *v = silu(*v);
            }
        }
        let mut fused_ins = [[0.0_f32; CRITIC_FUSED_IN_DIM]; 4];
        for b in 0..4 {
            fused_ins[b][..SCALAR_OBS_DIM].copy_from_slice(&obs[b].scalar);
            fused_ins[b][SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                .copy_from_slice(&spatial_embs[b]);
            encode_buf_tokens(
                &self.buf_emb,
                &obs[b].rune_buf_ids,
                &mut fused_ins[b][SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
            );
            fused_ins[b][FUSED_IN_DIM..].copy_from_slice(&privs[b]);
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
        let mut vals = [[0.0_f32; N_VALUE_BINS]; 4];
        self.head_value.forward_batch4(&feats, &mut vals);
        (
            [
                hl_gauss_expected_value(&softmax_value_bins(&vals[0])),
                hl_gauss_expected_value(&softmax_value_bins(&vals[1])),
                hl_gauss_expected_value(&softmax_value_bins(&vals[2])),
                hl_gauss_expected_value(&softmax_value_bins(&vals[3])),
            ],
            hs,
        )
    }

    fn adamw_step(&mut self, grads: &[f32], clip_scale: f32, lr: f32, wd: f32) {
        let pc = self.param_count();
        if self.adam_m.len() != pc {
            self.adam_m = vec![0.0; pc];
            self.adam_v = vec![0.0; pc];
        }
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
        step_lin!(self.head_value);
        apply_slice(&mut self.buf_emb, true);
    }
}

/// Decoupled Actor-Critic network (v3.3 Exp 5): separate Actor & Critic minGRU trunks,
/// positional Rune-Buffer Sequence Encoder (`8 × 8`), autoregressive Discrete Polar Aim,
/// and HL-Gauss Asymmetric Privileged Critic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGRUActorCritic {
    pub version: u32,
    pub spatial_fc: LinearLayer,      // 624 -> 48
    pub fc_fused: LinearLayer,        // 384 -> 128
    pub gru: MinGruCell,              // 128 -> 128
    pub head_move: LinearLayer,       // 128 -> 3
    pub head_jump: LinearLayer,       // 128 -> 2
    pub head_rune: LinearLayer,       // 128 -> 47
    pub aim_ctx: LinearLayer,         // 128 -> 64
    pub aim_rune_emb: Vec<f32>,       // 47 * 64
    pub head_aim_mode: LinearLayer,   // 64 -> 2 (0=EnemyRelPolar, 1=FreeEgo)
    pub head_aim_ang: LinearLayer,    // 64 -> 21 (non-uniform Δθ around enemy)
    pub head_aim_ego_ang: LinearLayer,// 64 -> 16 (uniform 360° Free-Ego)
    pub head_aim_dist: LinearLayer,   // 64 -> 5 (radial multiplier/fraction)
    pub buf_emb: Vec<f32>,            // 45 * 8 (exact sequential rune buffer encoder)
    pub critic: CriticNet,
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
    pub aim_ctx_pre: [f32; AIM_HIDDEN_DIM],
    pub aim_mode_logits: [f32; 2],
    pub aim_mean: [f32; 2],
    pub logits_move: [f32; 3],
    pub logits_jump: [f32; 2],
    pub logits_rune: [f32; RUNE_ACTION_COUNT],
    pub value: f32, // decoded real expected value via HL-Gauss + symexp
}

#[derive(Debug, Clone)]
pub struct SampledStepV2 {
    pub action: SingleHandAction,
    pub log_prob: f32,
    pub value: f32,
    pub h_actor: [f32; GRU_DIM_V2],
    pub h_critic: [f32; GRU_DIM_V2],
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub aim_active: bool,
    pub aim_mode: u8,
    pub aim_ang_bin: u8,
    pub aim_dist_bin: u8,
}

#[derive(Debug, Clone)]
pub struct BcSampleV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub scalar: [f32; SCALAR_OBS_DIM],
    pub rune_buf_ids: [u8; RUNE_BUF_SLOTS],
    pub priv_critic: [f32; PRIV_CRITIC_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub mask: LiveActionMask,
    pub target_action: SingleHandAction,
    pub target_return: f32,
}

/// Returns true iff `rune_act == 1 (CAST)` and the buffered spell actually uses 2D cursor/aim direction.
/// Pure `Self` buffs (`Self -> Shield/Heal/Cleanse/Reflect`) and non-cast actions (`Wait`, `RunePush`, `CLEAR`)
/// return `false` so aim parameters receive exact zero gradient on non-directional steps.
#[inline]
pub fn is_directional_cast(rune_act: u8, buf_runes: &[crate::runes::Rune]) -> bool {
    if rune_act != 1 || buf_runes.is_empty() {
        return false;
    }
    if buf_runes[0] != crate::runes::Rune::SelfCast {
        return true;
    }
    buf_runes.iter().any(|r| {
        matches!(
            r,
            crate::runes::Rune::Warp
                | crate::runes::Rune::Hurl
                | crate::runes::Rune::Gather
                | crate::runes::Rune::Redirect
                | crate::runes::Rune::ForcePush
        )
    })
}

#[derive(Debug, Clone)]
pub struct TransitionV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub scalar: [f32; SCALAR_OBS_DIM],
    pub rune_buf_ids: [u8; RUNE_BUF_SLOTS],
    pub priv_critic: [f32; PRIV_CRITIC_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub h_prev_critic: [f32; GRU_DIM_V2],
    pub mask: LiveActionMask,
    pub action: SingleHandAction,
    pub log_prob: f32,
    pub value: f32,
    pub reward: f32,
    pub done: bool,
    pub terminated: bool,
    pub truncated: bool,
    pub bootstrap_value: f32,
    pub aim_active: bool,
    pub aim_mode: u8,
    pub aim_ang_bin: u8,
    pub aim_dist_bin: u8,
    pub advantage: f32,
    pub ret: f32,
    pub precomputed_gae: bool,
}

/// Computes exact GAE(gamma, lambda) over a single contiguous `(env, slot)` trajectory segment:
/// - `terminated == true`: true episode terminal -> `next_val = 0.0`, resets GAE carry.
/// - `truncated == true && !terminated`: rollout horizon cutoff -> bootstraps `next_val = tr.bootstrap_value`, resets GAE carry.
/// - intermediate step: `next_val = transitions[t + 1].value`, carries GAE backwards.
pub fn compute_gae_segment(transitions: &mut [TransitionV2], gamma: f32, gae_lambda: f32) {
    let n = transitions.len();
    if n == 0 {
        return;
    }
    let mut gae = 0.0_f32;
    for t in (0..n).rev() {
        let is_term = transitions[t].terminated || (transitions[t].done && !transitions[t].truncated);
        let is_trunc = transitions[t].truncated && !is_term;
        let boundary = is_term || is_trunc;
        let next_val = if is_term {
            0.0
        } else if is_trunc {
            transitions[t].bootstrap_value
        } else if t + 1 < n {
            transitions[t + 1].value
        } else {
            transitions[t].bootstrap_value
        };
        let cont = if boundary { 0.0 } else { 1.0 };
        let delta = transitions[t].reward + gamma * next_val - transitions[t].value;
        gae = delta + gamma * gae_lambda * cont * gae;
        transitions[t].advantage = gae;
        transitions[t].ret = gae + transitions[t].value;
        transitions[t].precomputed_gae = true;
    }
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
        let emb_len = RUNE_ACTION_COUNT * AIM_HIDDEN_DIM;
        let mut aim_rune_emb = Vec::with_capacity(emb_len);
        for _ in 0..emb_len {
            aim_rune_emb.push(rng.gen_range(-0.08..0.08));
        }
        let mut net = Self {
            version: CHECKPOINT_VERSION_V2,
            spatial_fc: LinearLayer::new(SPATIAL_POOL_DIM, SPATIAL_EMBED_DIM, 1.414, rng),
            fc_fused: LinearLayer::new(FUSED_IN_DIM, MLP_DIM_V2, 1.414, rng),
            gru: MinGruCell::new(rng),
            head_move: LinearLayer::new(GRU_DIM_V2, 3, 0.08, rng),
            head_jump: LinearLayer::new(GRU_DIM_V2, 2, 0.08, rng),
            head_rune: LinearLayer::new(GRU_DIM_V2, RUNE_ACTION_COUNT, 0.05, rng),
            aim_ctx: LinearLayer::new(GRU_DIM_V2, AIM_HIDDEN_DIM, 1.0, rng),
            aim_rune_emb,
            head_aim_mode: LinearLayer::new(AIM_HIDDEN_DIM, 2, 0.25, rng),
            head_aim_ang: LinearLayer::new(AIM_HIDDEN_DIM, N_REL_ANG_BINS, 0.05, rng),
            head_aim_ego_ang: LinearLayer::new(AIM_HIDDEN_DIM, N_EGO_ANG_BINS, 0.05, rng),
            head_aim_dist: LinearLayer::new(AIM_HIDDEN_DIM, N_DIST_BINS, 0.05, rng),
            buf_emb: init_buf_emb(rng),
            critic: CriticNet::new(rng),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        };
        let apc = net.actor_param_count();
        net.adam_m = vec![0.0; apc];
        net.adam_v = vec![0.0; apc];
        net
    }

    pub fn actor_param_count(&self) -> usize {
        let lin = |l: &LinearLayer| l.w.len() + l.b.len();
        lin(&self.spatial_fc)
            + lin(&self.fc_fused)
            + lin(&self.gru.w_z)
            + lin(&self.gru.w_n)
            + lin(&self.head_move)
            + lin(&self.head_jump)
            + lin(&self.head_rune)
            + lin(&self.aim_ctx)
            + self.aim_rune_emb.len()
            + lin(&self.head_aim_mode)
            + lin(&self.head_aim_ang)
            + lin(&self.head_aim_ego_ang)
            + lin(&self.head_aim_dist)
            + self.buf_emb.len()
    }

    pub fn param_count(&self) -> usize {
        self.actor_param_count() + self.critic.param_count()
    }

    pub fn reset_adam(&mut self) {
        let apc = self.actor_param_count();
        if self.adam_m.len() != apc {
            self.adam_m = vec![0.0; apc];
            self.adam_v = vec![0.0; apc];
        } else {
            self.adam_m.fill(0.0);
            self.adam_v.fill(0.0);
        }
        self.adam_t = 0;

        let cpc = self.critic.param_count();
        if self.critic.adam_m.len() != cpc {
            self.critic.adam_m = vec![0.0; cpc];
            self.critic.adam_v = vec![0.0; cpc];
        } else {
            self.critic.adam_m.fill(0.0);
            self.critic.adam_v.fill(0.0);
        }
        self.critic.adam_t = 0;
    }

    pub fn pack_adam_state(&self) -> AdamStateData {
        let mut m = Vec::with_capacity(self.param_count());
        let mut v = Vec::with_capacity(self.param_count());
        m.extend_from_slice(&self.adam_m);
        m.extend_from_slice(&self.critic.adam_m);
        v.extend_from_slice(&self.adam_v);
        v.extend_from_slice(&self.critic.adam_v);
        AdamStateData {
            m,
            v,
            t: self.adam_t,
            critic_t: self.critic.adam_t,
        }
    }

    pub fn unpack_adam_state(&mut self, adam: AdamStateData, reset: bool) {
        let apc = self.actor_param_count();
        let cpc = self.critic.param_count();
        let pc = apc + cpc;
        if !reset && adam.m.len() == pc && adam.v.len() == pc {
            self.adam_m = adam.m[..apc].to_vec();
            self.adam_v = adam.v[..apc].to_vec();
            self.adam_t = adam.t;
            self.critic.adam_m = adam.m[apc..].to_vec();
            self.critic.adam_v = adam.v[apc..].to_vec();
            self.critic.adam_t = if adam.critic_t > 0 { adam.critic_t } else { adam.t };
        } else {
            self.reset_adam();
        }
    }

    #[inline]
    pub fn eval_aim_conditioned(
        &self,
        aim_ctx_pre: &[f32; AIM_HIDDEN_DIM],
        rune_act: u8,
    ) -> ([f32; 2], [f32; N_REL_ANG_BINS], [f32; N_EGO_ANG_BINS], [f32; N_DIST_BINS]) {
        let ra = (rune_act as usize).min(RUNE_ACTION_COUNT - 1);
        let emb = &self.aim_rune_emb[ra * AIM_HIDDEN_DIM..(ra + 1) * AIM_HIDDEN_DIM];
        let mut hid = [0.0_f32; AIM_HIDDEN_DIM];
        for k in 0..AIM_HIDDEN_DIM {
            hid[k] = silu(aim_ctx_pre[k] + emb[k]);
        }
        let mut mode_logits = [0.0_f32; 2];
        let mut rel_logits = [0.0_f32; N_REL_ANG_BINS];
        let mut ego_logits = [0.0_f32; N_EGO_ANG_BINS];
        let mut dist_logits = [0.0_f32; N_DIST_BINS];
        self.head_aim_mode.forward(&hid, &mut mode_logits);
        self.head_aim_ang.forward(&hid, &mut rel_logits);
        self.head_aim_ego_ang.forward(&hid, &mut ego_logits);
        self.head_aim_dist.forward(&hid, &mut dist_logits);
        (mode_logits, rel_logits, ego_logits, dist_logits)
    }

    #[inline]
    fn sample_discrete_aim<R: Rng>(
        &self,
        scalar: &[f32; SCALAR_OBS_DIM],
        aim_ctx_pre: &[f32; AIM_HIDDEN_DIM],
        rune_act: u8,
        rng: &mut R,
    ) -> (u8, u8, u8, f32, f32, f32) {
        let (mode_l, rel_l, ego_l, dist_l) = self.eval_aim_conditioned(aim_ctx_pre, rune_act);
        let p_mode = softmax2(mode_l);
        let p_rel = softmax_fixed::<N_REL_ANG_BINS>(&rel_l);
        let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(&ego_l);
        let p_dist = softmax_fixed::<N_DIST_BINS>(&dist_l);

        let aim_mode = sample_cat(&p_mode, rng) as u8;
        let ang_bin = if aim_mode == 0 {
            sample_cat(&p_rel, rng) as u8
        } else {
            sample_cat(&p_ego, rng) as u8
        };
        let dist_bin = sample_cat(&p_dist, rng) as u8;
        let aim_lp = p_mode[aim_mode as usize].max(1e-8).ln()
            + if aim_mode == 0 {
                p_rel[ang_bin as usize].max(1e-8).ln()
            } else {
                p_ego[ang_bin as usize].max(1e-8).ln()
            }
            + p_dist[dist_bin as usize].max(1e-8).ln();
        let (aim_dx, aim_dy) = decode_discrete_polar_aim(scalar, aim_mode, ang_bin, dist_bin);
        (aim_mode, ang_bin, dist_bin, aim_lp, aim_dx, aim_dy)
    }

    pub fn forward_actor_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> ForwardOutV2 {
        let mut spatial_emb = [0.0; SPATIAL_EMBED_DIM];
        self.spatial_fc.forward(spatial_pool, &mut spatial_emb);
        for v in &mut spatial_emb {
            *v = silu(*v);
        }

        let mut fused_in = [0.0; FUSED_IN_DIM];
        fused_in[..SCALAR_OBS_DIM].copy_from_slice(scalar);
        fused_in[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM].copy_from_slice(&spatial_emb);
        encode_buf_tokens(
            &self.buf_emb,
            rune_buf_ids,
            &mut fused_in[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
        );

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

        let mut aim_ctx_pre = [0.0_f32; AIM_HIDDEN_DIM];
        let mut logits_move = [0.0; 3];
        let mut logits_jump = [0.0; 2];
        let mut logits_rune = [0.0; RUNE_ACTION_COUNT];

        self.aim_ctx.forward(h, &mut aim_ctx_pre);
        self.head_move.forward(h, &mut logits_move);
        self.head_jump.forward(h, &mut logits_jump);
        self.head_rune.forward(h, &mut logits_rune);
        let (aim_mode_logits, rel_l, ego_l, dist_l) = self.eval_aim_conditioned(&aim_ctx_pre, 0);
        let g_mode = u8::from(aim_mode_logits[1] > aim_mode_logits[0]);
        let g_ang = if g_mode == 0 {
            argmax_slice(&rel_l) as u8
        } else {
            argmax_slice(&ego_l) as u8
        };
        let g_dist = argmax_slice(&dist_l) as u8;
        let (ax, ay) = decode_discrete_polar_aim(scalar, g_mode, g_ang, g_dist);

        ForwardOutV2 {
            spatial_pool: *spatial_pool,
            spatial_emb,
            fused_in,
            mlp_out,
            gru_cache,
            aim_ctx_pre,
            aim_mode_logits,
            aim_mean: [ax, ay],
            logits_move,
            logits_jump,
            logits_rune,
            value: 0.0,
        }
    }

    pub fn forward_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> ForwardOutV2 {
        let mut out = self.forward_actor_from_pooled(spatial_pool, scalar, rune_buf_ids, h_prev);
        let zeros_priv = [0.0_f32; PRIV_CRITIC_DIM];
        let (val, _) =
            self.critic
                .forward_from_pooled(spatial_pool, scalar, rune_buf_ids, &zeros_priv, h_prev);
        out.value = val;
        out
    }

    pub fn forward(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, h_prev)
    }

    pub fn forward_actor(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_actor_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, h_prev)
    }

    /// Fast critic-only value evaluation with privileged Asymmetric Critic features for exact bootstrapping.
    pub fn critic_value_priv(
        &self,
        obs: &SpatialObservation,
        priv_critic: &[f32; PRIV_CRITIC_DIM],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> f32 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.critic
            .forward_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, priv_critic, h_prev)
            .0
    }

    /// Fast critic-only value evaluation for exact truncation bootstrapping (`V(s_T, h_T)`).
    pub fn critic_value(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> f32 {
        self.critic_value_priv(obs, &[0.0_f32; PRIV_CRITIC_DIM], h_prev)
    }

    /// Evaluation policy: autoregressive `rune_act`-conditioned greedy discrete polar aim (zero aim jitter!)
    /// + sharp low-temperature (T=0.30) masked discrete sampling.
    pub fn act_eval<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, [f32; GRU_DIM_V2]) {
        let out = self.forward_actor(obs, h_prev);
        let inv_t = 1.0 / 0.30_f32;
        let p_move = softmax3(
            [out.logits_move[0] * inv_t, out.logits_move[1] * inv_t, out.logits_move[2] * inv_t],
            &[true, true, true],
        );
        let p_jump = softmax2([out.logits_jump[0] * inv_t, out.logits_jump[1] * inv_t]);
        let mut lr_scaled = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            lr_scaled[i] = out.logits_rune[i] * inv_t;
        }
        let p_rune = softmax_masked_47(&lr_scaled, &mask.rune);

        let move_dir = sample_cat(&p_move, rng) as u8;
        let jump = sample_cat(&p_jump, rng) as u8;
        let rune_act = sample_cat(&p_rune, rng) as u8;
        let (mode_l, rel_l, ego_l, dist_l) = self.eval_aim_conditioned(&out.aim_ctx_pre, rune_act);
        let aim_mode = u8::from(mode_l[1] > mode_l[0]);
        let ang_bin = if aim_mode == 0 {
            argmax_slice(&rel_l) as u8
        } else {
            argmax_slice(&ego_l) as u8
        };
        let dist_bin = argmax_slice(&dist_l) as u8;
        let (aim_dx, aim_dy) = decode_discrete_polar_aim(&obs.scalar, aim_mode, ang_bin, dist_bin);
        let act = SingleHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            rune_act,
            is_live_rune_act: true,
        };
        (act, out.gru_cache.h)
    }

    pub fn sample_action<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM]) {
        let out = self.forward(obs, h_prev);

        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_rune = softmax_masked_47(&out.logits_rune, &mask.rune);

        let move_dir = sample_cat(&p_move, rng) as u8;
        let jump = sample_cat(&p_jump, rng) as u8;
        let rune_act = sample_cat(&p_rune, rng) as u8;

        let (_m, _a, _d, aim_lp, aim_dx, aim_dy) =
            self.sample_discrete_aim(&obs.scalar, &out.aim_ctx_pre, rune_act, rng);
        let lp = aim_lp
            + p_move[move_dir as usize].max(1e-8).ln()
            + p_jump[jump as usize].max(1e-8).ln()
            + p_rune[rune_act as usize].max(1e-8).ln();

        let act = SingleHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            rune_act,
            is_live_rune_act: true,
        };
        (act, lp, out.value, out.gru_cache.h, out.spatial_pool)
    }

    /// Samples an action with independent Actor and Asymmetric Critic (`priv_critic` + `h_prev_critic`),
    /// autoregressive `rune_act`-conditioned Factored Discrete Polar Aim,
    /// including aim log-prob ONLY when `is_directional_cast(rune_act, buf_runes)` is true.
    pub fn sample_action_decoupled_priv<R: Rng>(
        &self,
        obs: &SpatialObservation,
        priv_critic: &[f32; PRIV_CRITIC_DIM],
        h_prev_actor: &[f32; GRU_DIM_V2],
        h_prev_critic: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> SampledStepV2 {
        let out = self.forward_actor(obs, h_prev_actor);
        let (val, h_critic_next) =
            self.critic
                .forward_from_pooled(&out.spatial_pool, &obs.scalar, &obs.rune_buf_ids, priv_critic, h_prev_critic);

        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_rune = softmax_masked_47(&out.logits_rune, &mask.rune);

        let move_dir = sample_cat(&p_move, rng) as u8;
        let jump = sample_cat(&p_jump, rng) as u8;
        let rune_act = sample_cat(&p_rune, rng) as u8;

        let (aim_mode, ang_bin, dist_bin, aim_lp, aim_dx, aim_dy) =
            self.sample_discrete_aim(&obs.scalar, &out.aim_ctx_pre, rune_act, rng);

        let aim_active = is_directional_cast(rune_act, buf_runes);
        let mut lp = p_move[move_dir as usize].max(1e-8).ln()
            + p_jump[jump as usize].max(1e-8).ln()
            + p_rune[rune_act as usize].max(1e-8).ln();
        if aim_active {
            lp += aim_lp;
        }

        SampledStepV2 {
            action: SingleHandAction {
                aim_dx,
                aim_dy,
                move_dir,
                jump,
                rune_act,
                is_live_rune_act: true,
            },
            log_prob: lp,
            value: val,
            h_actor: out.gru_cache.h,
            h_critic: h_critic_next,
            spatial_pool: out.spatial_pool,
            aim_active,
            aim_mode,
            aim_ang_bin: ang_bin,
            aim_dist_bin: dist_bin,
        }
    }

    pub fn sample_action_decoupled<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev_actor: &[f32; GRU_DIM_V2],
        h_prev_critic: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> SampledStepV2 {
        self.sample_action_decoupled_priv(
            obs,
            &[0.0_f32; PRIV_CRITIC_DIM],
            h_prev_actor,
            h_prev_critic,
            mask,
            buf_runes,
            rng,
        )
    }

    /// Samples an action and includes Hybrid Polar aim log-prob ONLY when `is_directional_cast(rune_act, buf_runes)` is true.
    pub fn sample_action_with_aim_mask<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> (SingleHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM], bool) {
        let s = self.sample_action_decoupled(obs, h_prev, h_prev, mask, buf_runes, rng);
        (s.action, s.log_prob, s.value, s.h_actor, s.spatial_pool, s.aim_active)
    }

    pub fn sample_action_batch4<R: Rng>(
        &self,
        obs: &[SpatialObservation; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
        masks: &[LiveActionMask; 4],
        rng: &mut R,
    ) -> ([SingleHandAction; 4], [f32; 4], [f32; 4], [[f32; GRU_DIM_V2]; 4]) {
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
            fused_ins[b][SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                .copy_from_slice(&spatial_embs[b]);
            encode_buf_tokens(
                &self.buf_emb,
                &obs[b].rune_buf_ids,
                &mut fused_ins[b][SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
            );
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

        let mut aim_ctx_pres = [[0.0_f32; AIM_HIDDEN_DIM]; 4];
        let mut logits_move = [[0.0_f32; 3]; 4];
        let mut logits_jump = [[0.0_f32; 2]; 4];
        let mut logits_rune = [[0.0_f32; RUNE_ACTION_COUNT]; 4];

        self.aim_ctx.forward_batch4(&feats, &mut aim_ctx_pres);
        self.head_move.forward_batch4(&feats, &mut logits_move);
        self.head_jump.forward_batch4(&feats, &mut logits_jump);
        self.head_rune.forward_batch4(&feats, &mut logits_rune);
        let (vs, _) = self.critic.forward_batch4(&pools, obs, &[[0.0_f32; PRIV_CRITIC_DIM]; 4], h_prevs);

        let mut acts = [SingleHandAction::default(); 4];
        let mut lps = [0.0_f32; 4];

        for b in 0..4 {
            let p_move = softmax3(logits_move[b], &[true, true, true]);
            let p_jump = softmax2(logits_jump[b]);
            let p_rune = softmax_masked_47(&logits_rune[b], &masks[b].rune);

            let move_dir = sample_cat(&p_move, rng) as u8;
            let jump = sample_cat(&p_jump, rng) as u8;
            let rune_act = sample_cat(&p_rune, rng) as u8;

            let (_m, _a, _d, aim_lp, aim_dx, aim_dy) =
                self.sample_discrete_aim(&obs[b].scalar, &aim_ctx_pres[b], rune_act, rng);

            lps[b] = aim_lp
                + p_move[move_dir as usize].max(1e-8).ln()
                + p_jump[jump as usize].max(1e-8).ln()
                + p_rune[rune_act as usize].max(1e-8).ln();
            acts[b] = SingleHandAction {
                aim_dx,
                aim_dy,
                move_dir,
                jump,
                rune_act,
                is_live_rune_act: true,
            };
        }

        (acts, lps, vs, hs)
    }

    /// Fast `faer` BLAS-level GEMM Supervised Behavioral Cloning update:
    /// independently trains Actor (Cross-Entropy + Aim MSE) and Critic (Symlog Value MSE).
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
        let apc = self.actor_param_count();
        let cpc = self.critic.param_count();
        if self.adam_m.len() != apc {
            self.adam_m = vec![0.0; apc];
            self.adam_v = vec![0.0; apc];
        }
        if self.critic.adam_m.len() != cpc {
            self.critic.adam_m = vec![0.0; cpc];
            self.critic.adam_v = vec![0.0; cpc];
        }

        let mut indices: Vec<usize> = (0..n).collect();
        let mb = batch_size.max(32).min(n);
        let mut grads_a = vec![0.0_f32; apc];
        let mut grads_c = vec![0.0_f32; cpc];

        let mut pools = vec![0.0_f32; mb * SPATIAL_POOL_DIM];
        let mut sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut sp_emb = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut c_fused = vec![0.0_f32; mb * CRITIC_FUSED_IN_DIM];
        let mut mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut mlp_rms = vec![0.0_f32; mb];
        let mut mlp_out = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut h_prev = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wz = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wn = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut z_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut n_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut h_out = vec![0.0_f32; mb * GRU_DIM_V2];

        let mut aim_ctx_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut aim_hid_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut aim_hid = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut l_aim_mode = vec![0.0_f32; mb * 2];
        let mut l_rel_ang = vec![0.0_f32; mb * N_REL_ANG_BINS];
        let mut l_ego_ang = vec![0.0_f32; mb * N_EGO_ANG_BINS];
        let mut l_dist = vec![0.0_f32; mb * N_DIST_BINS];
        let mut l_move = vec![0.0_f32; mb * 3];
        let mut l_jump = vec![0.0_f32; mb * 2];
        let mut l_rune = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut val_raw = vec![0.0_f32; mb * N_VALUE_BINS];

        let mut d_aim_mode = vec![0.0_f32; mb * 2];
        let mut d_rel_ang = vec![0.0_f32; mb * N_REL_ANG_BINS];
        let mut d_ego_ang = vec![0.0_f32; mb * N_EGO_ANG_BINS];
        let mut d_dist = vec![0.0_f32; mb * N_DIST_BINS];
        let mut d_aim_hid = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut d_aim_ctx_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut d_move = vec![0.0_f32; mb * 3];
        let mut d_jump = vec![0.0_f32; mb * 2];
        let mut d_rune = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_val = vec![0.0_f32; mb * N_VALUE_BINS];

        let mut d_h = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_n_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_z_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_mlp = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_fused = vec![0.0_f32; mb * CRITIC_FUSED_IN_DIM];
        let mut d_sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];

        let a_off_sp = 0;
        let a_off_fc = a_off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let a_off_wz = a_off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let a_off_wn = a_off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let a_off_heads = a_off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();

        let c_off_sp = 0;
        let c_off_fc = c_off_sp + self.critic.spatial_fc.w.len() + self.critic.spatial_fc.b.len();
        let c_off_wz = c_off_fc + self.critic.fc_fused.w.len() + self.critic.fc_fused.b.len();
        let c_off_wn = c_off_wz + self.critic.gru.w_z.w.len() + self.critic.gru.w_z.b.len();
        let c_off_hv = c_off_wn + self.critic.gru.w_n.w.len() + self.critic.gru.w_n.b.len();
        let c_off_buf_emb = c_off_hv + self.critic.head_value.w.len() + self.critic.head_value.b.len();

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
                grads_a.fill(0.0);
                grads_c.fill(0.0);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                        .copy_from_slice(&smp.spatial_pool);
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&smp.h_prev);
                }

                // --- Actor Forward + Backward ---
                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, &self.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut fused[s * FUSED_IN_DIM..(s + 1) * FUSED_IN_DIM];
                    let smp = &samples[indices[start + s]];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&smp.scalar);
                    dst[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                        .copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                    encode_buf_tokens(
                        &self.buf_emb,
                        &smp.rune_buf_ids,
                        &mut dst[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
                    );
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
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_z.w, &self.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_n.w, &self.gru.w_n.b, GRU_DIM_V2, &mut wn);
                for i in 0..m * GRU_DIM_V2 {
                    let zv = sigmoid(wz[i]);
                    let nv = fast_tanh(wn[i]);
                    z_buf[i] = zv;
                    n_buf[i] = nv;
                    h_out[i] = mlp_out[i] + (1.0 - zv) * h_prev[i] + zv * nv;
                }

                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_move.w, &self.head_move.b, 3, &mut l_move);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_jump.w, &self.head_jump.b, 2, &mut l_jump);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_rune.w, &self.head_rune.b, RUNE_ACTION_COUNT, &mut l_rune);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.aim_ctx.w, &self.aim_ctx.b, AIM_HIDDEN_DIM, &mut aim_ctx_pre);
                for s in 0..m {
                    let ra = (samples[indices[start + s]].target_action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);
                    let off = s * AIM_HIDDEN_DIM;
                    let emb = &self.aim_rune_emb[ra * AIM_HIDDEN_DIM..(ra + 1) * AIM_HIDDEN_DIM];
                    for k in 0..AIM_HIDDEN_DIM {
                        let pre = aim_ctx_pre[off + k] + emb[k];
                        aim_hid_pre[off + k] = pre;
                        aim_hid[off + k] = silu(pre);
                    }
                }
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_mode.w, &self.head_aim_mode.b, 2, &mut l_aim_mode);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_ang.w, &self.head_aim_ang.b, N_REL_ANG_BINS, &mut l_rel_ang);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_ego_ang.w, &self.head_aim_ego_ang.b, N_EGO_ANG_BINS, &mut l_ego_ang);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_dist.w, &self.head_aim_dist.b, N_DIST_BINS, &mut l_dist);

                d_rune[..m * RUNE_ACTION_COUNT].fill(0.0);
                d_rel_ang[..m * N_REL_ANG_BINS].fill(0.0);
                d_ego_ang[..m * N_EGO_ANG_BINS].fill(0.0);
                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    let (t_mode, t_ang, t_dist) = encode_discrete_polar_aim_target(
                        &smp.scalar,
                        smp.target_action.aim_dx,
                        smp.target_action.aim_dy,
                    );
                    let p_aim_mode = softmax2([l_aim_mode[s * 2], l_aim_mode[s * 2 + 1]]);
                    let p_rel = softmax_fixed::<N_REL_ANG_BINS>(&l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS]);
                    let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(&l_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS]);
                    let p_dist = softmax_fixed::<N_DIST_BINS>(&l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS]);
                    let p_move = softmax3([l_move[s * 3], l_move[s * 3 + 1], l_move[s * 3 + 2]], &[true, true, true]);
                    let p_jump = softmax2([l_jump[s * 2], l_jump[s * 2 + 1]]);
                    let lr_arr: &[f32; RUNE_ACTION_COUNT] = l_rune[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let p_rune = softmax_masked_47(lr_arr, &smp.mask.rune);

                    let t_move = (smp.target_action.move_dir as usize).min(2);
                    let t_jump = (smp.target_action.jump as usize).min(1);
                    let t_rune = (smp.target_action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);

                    let ang_ce = if t_mode == 0 {
                        -p_rel[t_ang as usize].max(1e-8).ln()
                    } else {
                        -p_ego[t_ang as usize].max(1e-8).ln()
                    };
                    let ce = -p_move[t_move].max(1e-8).ln()
                        - p_jump[t_jump].max(1e-8).ln()
                        - 2.0 * p_rune[t_rune].max(1e-8).ln()
                        - p_aim_mode[t_mode as usize].max(1e-8).ln()
                        + 2.0 * ang_ce
                        - p_dist[t_dist as usize].max(1e-8).ln();
                    ep_loss += ce;

                    let pred_rune = p_rune.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
                    if pred_rune == t_rune {
                        ep_correct += 1;
                    }

                    let ang_w = if t_rune == 1 { 4.5 } else { 2.0 };
                    let dist_w = if t_rune == 1 { 2.5 } else { 1.0 };
                    let mode_w = if t_rune == 1 { 3.0 } else { 1.0 };
                    for i in 0..2 {
                        d_aim_mode[s * 2 + i] = mode_w * (p_aim_mode[i] - f32::from(i == t_mode as usize)) * inv_c;
                    }
                    if t_mode == 0 {
                        for i in 0..N_REL_ANG_BINS {
                            d_rel_ang[s * N_REL_ANG_BINS + i] = ang_w * (p_rel[i] - f32::from(i == t_ang as usize)) * inv_c;
                        }
                    } else {
                        for i in 0..N_EGO_ANG_BINS {
                            d_ego_ang[s * N_EGO_ANG_BINS + i] = ang_w * (p_ego[i] - f32::from(i == t_ang as usize)) * inv_c;
                        }
                    }
                    for i in 0..N_DIST_BINS {
                        d_dist[s * N_DIST_BINS + i] = dist_w * (p_dist[i] - f32::from(i == t_dist as usize)) * inv_c;
                    }
                    let jump_w = if t_jump == 1 { 5.0 } else { 1.0 };
                    let rune_w = if t_rune == 1 { 4.5 } else if t_rune > 0 { 3.5 } else { 1.0 };
                    for i in 0..3 { d_move[s * 3 + i] = 1.5 * (p_move[i] - f32::from(i == t_move)) * inv_c; }
                    for i in 0..2 { d_jump[s * 2 + i] = jump_w * (p_jump[i] - f32::from(i == t_jump)) * inv_c; }
                    for i in 0..RUNE_ACTION_COUNT {
                        if smp.mask.rune[i] {
                            d_rune[s * RUNE_ACTION_COUNT + i] = rune_w * (p_rune[i] - f32::from(i == t_rune)) * inv_c;
                        }
                    }
                }

                d_h[..m * GRU_DIM_V2].fill(0.0);
                let mut cursor = a_off_heads;
                macro_rules! bp_ha {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads_a[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&h_out, &$dy, m, GRU_DIM_V2, &$layer.w, $od, Some(&mut d_h), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_ha!(self.head_move, d_move, 3);
                bp_ha!(self.head_jump, d_jump, 2);
                bp_ha!(self.head_rune, d_rune, RUNE_ACTION_COUNT);
                let off_aim_ctx = cursor;
                cursor += self.aim_ctx.w.len() + self.aim_ctx.b.len();
                let off_aim_emb = cursor;
                cursor += self.aim_rune_emb.len();
                d_aim_hid[..m * AIM_HIDDEN_DIM].fill(0.0);
                macro_rules! bp_aim_sub {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads_a[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&aim_hid, &$dy, m, AIM_HIDDEN_DIM, &$layer.w, $od, Some(&mut d_aim_hid), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_aim_sub!(self.head_aim_mode, d_aim_mode, 2);
                bp_aim_sub!(self.head_aim_ang, d_rel_ang, N_REL_ANG_BINS);
                bp_aim_sub!(self.head_aim_ego_ang, d_ego_ang, N_EGO_ANG_BINS);
                bp_aim_sub!(self.head_aim_dist, d_dist, N_DIST_BINS);
                let a_off_buf_emb = cursor;
                for s in 0..m {
                    let ra = (samples[indices[start + s]].target_action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);
                    let off = s * AIM_HIDDEN_DIM;
                    let emb_off = ra * AIM_HIDDEN_DIM;
                    for k in 0..AIM_HIDDEN_DIM {
                        let g = d_aim_hid[off + k] * silu_grad(aim_hid_pre[off + k]);
                        d_aim_ctx_pre[off + k] = g;
                        grads_a[off_aim_emb + emb_off + k] += g;
                    }
                }
                {
                    let wl = self.aim_ctx.w.len();
                    let bl = self.aim_ctx.b.len();
                    let (gw, gb) = grads_a[off_aim_ctx..off_aim_ctx + wl + bl].split_at_mut(wl);
                    gemm_bwd(&h_out, &d_aim_ctx_pre, m, GRU_DIM_V2, &self.aim_ctx.w, AIM_HIDDEN_DIM, Some(&mut d_h), gw, gb);
                }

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
                    let (gw, gb) = grads_a[a_off_wn..a_off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.gru.w_z.w.len();
                    let bl = self.gru.w_z.b.len();
                    let (gw, gb) = grads_a[a_off_wz..a_off_wz + wl + bl].split_at_mut(wl);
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
                    let (gw, gb) = grads_a[a_off_fc..a_off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&fused, &d_mlp_pre, m, FUSED_IN_DIM, &self.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                {
                    let buf_grad = &mut grads_a[a_off_buf_emb..a_off_buf_emb + RUNE_VOCAB_SIZE * BUF_TOKEN_DIM];
                    for s in 0..m {
                        let d_row = &d_fused[s * FUSED_IN_DIM + SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..(s + 1) * FUSED_IN_DIM];
                        bwd_buf_tokens(d_row, &samples[indices[start + s]].rune_buf_ids, buf_grad);
                    }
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
                    let (gw, gb) = grads_a[a_off_sp..a_off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }
                let gnorm_a = grads_a.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_a = if gnorm_a > 1.5 && gnorm_a > 0.0 { 1.5 / gnorm_a } else { 1.0 };
                self.adamw_step(&grads_a, clip_a, lr, 1e-4);

                // --- Critic Forward + Backward (independent trunk & HL-Gauss optimizer) ---
                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.critic.spatial_fc.w, &self.critic.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut c_fused[s * CRITIC_FUSED_IN_DIM..(s + 1) * CRITIC_FUSED_IN_DIM];
                    let smp = &samples[indices[start + s]];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&smp.scalar);
                    dst[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                        .copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                    encode_buf_tokens(
                        &self.critic.buf_emb,
                        &smp.rune_buf_ids,
                        &mut dst[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
                    );
                    dst[FUSED_IN_DIM..].copy_from_slice(&smp.priv_critic);
                }
                gemm_fwd_bias(&c_fused, m, CRITIC_FUSED_IN_DIM, &self.critic.fc_fused.w, &self.critic.fc_fused.b, MLP_DIM_V2, &mut mlp_pre);
                for s in 0..m {
                    let row = &mut mlp_pre[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    mlp_rms[s] = rms_norm_in_place(row);
                    let out_r = &mut mlp_out[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    for i in 0..MLP_DIM_V2 {
                        out_r[i] = silu(row[i]);
                    }
                }
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.critic.gru.w_z.w, &self.critic.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.critic.gru.w_n.w, &self.critic.gru.w_n.b, GRU_DIM_V2, &mut wn);
                for i in 0..m * GRU_DIM_V2 {
                    let zv = sigmoid(wz[i]);
                    let nv = fast_tanh(wn[i]);
                    z_buf[i] = zv;
                    n_buf[i] = nv;
                    h_out[i] = mlp_out[i] + (1.0 - zv) * h_prev[i] + zv * nv;
                }
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.critic.head_value.w, &self.critic.head_value.b, N_VALUE_BINS, &mut val_raw);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    let v_slice = &val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    let dv_slice = &mut d_val[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    ep_loss += 0.5 * hl_gauss_kl_and_grad(smp.target_return, v_slice, 0.5 * inv_c, dv_slice);
                }

                d_h[..m * GRU_DIM_V2].fill(0.0);
                {
                    let wl = self.critic.head_value.w.len();
                    let bl = self.critic.head_value.b.len();
                    let (gw, gb) = grads_c[c_off_hv..c_off_hv + wl + bl].split_at_mut(wl);
                    gemm_bwd(&h_out, &d_val, m, GRU_DIM_V2, &self.critic.head_value.w, N_VALUE_BINS, Some(&mut d_h), gw, gb);
                }
                for i in 0..m * GRU_DIM_V2 {
                    let dh = d_h[i];
                    let zv = z_buf[i];
                    let nv = n_buf[i];
                    d_n_pre[i] = dh * zv * (1.0 - nv * nv);
                    d_z_pre[i] = dh * (nv - h_prev[i]) * zv * (1.0 - zv);
                }
                d_mlp[..m * MLP_DIM_V2].copy_from_slice(&d_h[..m * GRU_DIM_V2]);
                {
                    let wl = self.critic.gru.w_n.w.len();
                    let bl = self.critic.gru.w_n.b.len();
                    let (gw, gb) = grads_c[c_off_wn..c_off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.critic.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.critic.gru.w_z.w.len();
                    let bl = self.critic.gru.w_z.b.len();
                    let (gw, gb) = grads_c[c_off_wz..c_off_wz + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_z_pre, m, MLP_DIM_V2, &self.critic.gru.w_z.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                for s in 0..m {
                    let inv_rms = mlp_rms[s];
                    let off = s * MLP_DIM_V2;
                    for i in 0..MLP_DIM_V2 {
                        d_mlp_pre[off + i] = d_mlp[off + i] * silu_grad(mlp_pre[off + i]) * inv_rms;
                    }
                }
                d_fused[..m * CRITIC_FUSED_IN_DIM].fill(0.0);
                {
                    let wl = self.critic.fc_fused.w.len();
                    let bl = self.critic.fc_fused.b.len();
                    let (gw, gb) = grads_c[c_off_fc..c_off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&c_fused, &d_mlp_pre, m, CRITIC_FUSED_IN_DIM, &self.critic.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                {
                    let c_buf_grad = &mut grads_c[c_off_buf_emb..c_off_buf_emb + RUNE_VOCAB_SIZE * BUF_TOKEN_DIM];
                    for s in 0..m {
                        let d_row = &d_fused[s * CRITIC_FUSED_IN_DIM + SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..s * CRITIC_FUSED_IN_DIM + FUSED_IN_DIM];
                        bwd_buf_tokens(d_row, &samples[indices[start + s]].rune_buf_ids, c_buf_grad);
                    }
                }
                for s in 0..m {
                    for i in 0..SPATIAL_EMBED_DIM {
                        d_sp_pre[s * SPATIAL_EMBED_DIM + i] =
                            d_fused[s * CRITIC_FUSED_IN_DIM + SCALAR_OBS_DIM + i] * silu_grad(sp_pre[s * SPATIAL_EMBED_DIM + i]);
                    }
                }
                {
                    let wl = self.critic.spatial_fc.w.len();
                    let bl = self.critic.spatial_fc.b.len();
                    let (gw, gb) = grads_c[c_off_sp..c_off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.critic.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }
                let gnorm_c = grads_c.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_c = if gnorm_c > 1.5 && gnorm_c > 0.0 { 1.5 / gnorm_c } else { 1.0 };
                self.critic.adamw_step(&grads_c, clip_c, lr * 1.5, 1e-4);

                ep_count += m;
                start = end;
            }
            last_loss = ep_loss / ep_count.max(1) as f32;
            last_acc = ep_correct as f32 / ep_count.max(1) as f32;
        }
        (last_loss, last_acc)
    }

    /// Full-minibatch `faer` BLAS-level GEMM PPO update with:
    /// - Decoupled Actor & Critic trunks + independent gradient norms & AdamW moments
    /// - minGRU Truncated BPTT across sequential steps (zero extra matmul!)
    /// - True PPO clipped Symlog value loss (DreamerV3 + CleanRL)
    /// - Sparse-mask scaled entropy on 47-way RuneHead (prevents CLEAR inflation)
    /// - Approximate KL early stopping (`target_kl = 0.04`)
    pub fn ppo_update_faer(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        let n = batch.len();
        if n == 0 {
            return PpoStats::default();
        }
        let apc = self.actor_param_count();
        let cpc = self.critic.param_count();
        if self.adam_m.len() != apc {
            self.adam_m = vec![0.0; apc];
            self.adam_v = vec![0.0; apc];
        }
        if self.critic.adam_m.len() != cpc {
            self.critic.adam_m = vec![0.0; cpc];
            self.critic.adam_v = vec![0.0; cpc];
        }

        // GAE: use exact per-(env, slot) precomputed GAE when available, else compute respecting terminated vs truncated
        let mut advantages = vec![0.0_f32; n];
        let mut returns = vec![0.0_f32; n];
        if batch.iter().all(|tr| tr.precomputed_gae) {
            for t in 0..n {
                advantages[t] = batch[t].advantage;
                returns[t] = batch[t].ret;
            }
        } else {
            let mut gae = 0.0_f32;
            for t in (0..n).rev() {
                let is_term = batch[t].terminated || (batch[t].done && !batch[t].truncated);
                let is_trunc = batch[t].truncated && !is_term;
                let boundary = is_term || is_trunc;
                let next_val = if is_term {
                    0.0
                } else if is_trunc {
                    batch[t].bootstrap_value
                } else if t + 1 < n {
                    batch[t + 1].value
                } else {
                    batch[t].bootstrap_value
                };
                let cont = if boundary { 0.0 } else { 1.0 };
                let delta = batch[t].reward + cfg.gamma * next_val - batch[t].value;
                gae = delta + cfg.gamma * cfg.gae_lambda * cont * gae;
                advantages[t] = gae;
                returns[t] = gae + batch[t].value;
            }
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
        let mut grads_a = vec![0.0_f32; apc];
        let mut grads_c = vec![0.0_f32; cpc];

        let mut pools = vec![0.0_f32; mb * SPATIAL_POOL_DIM];
        let mut sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut sp_emb = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];
        let mut fused = vec![0.0_f32; mb * FUSED_IN_DIM];
        let mut c_fused = vec![0.0_f32; mb * CRITIC_FUSED_IN_DIM];
        let mut mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut mlp_rms = vec![0.0_f32; mb];
        let mut mlp_out = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut h_prev = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wz = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut wn = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut z_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut n_buf = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut h_out = vec![0.0_f32; mb * GRU_DIM_V2];

        let mut aim_ctx_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut aim_hid_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut aim_hid = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut l_aim_mode = vec![0.0_f32; mb * 2];
        let mut l_rel_ang = vec![0.0_f32; mb * N_REL_ANG_BINS];
        let mut l_ego_ang = vec![0.0_f32; mb * N_EGO_ANG_BINS];
        let mut l_dist = vec![0.0_f32; mb * N_DIST_BINS];
        let mut l_move = vec![0.0_f32; mb * 3];
        let mut l_jump = vec![0.0_f32; mb * 2];
        let mut l_rune = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut val_raw = vec![0.0_f32; mb * N_VALUE_BINS];

        let mut d_aim_mode = vec![0.0_f32; mb * 2];
        let mut d_rel_ang = vec![0.0_f32; mb * N_REL_ANG_BINS];
        let mut d_ego_ang = vec![0.0_f32; mb * N_EGO_ANG_BINS];
        let mut d_dist = vec![0.0_f32; mb * N_DIST_BINS];
        let mut d_aim_hid = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut d_aim_ctx_pre = vec![0.0_f32; mb * AIM_HIDDEN_DIM];
        let mut d_move = vec![0.0_f32; mb * 3];
        let mut d_jump = vec![0.0_f32; mb * 2];
        let mut d_rune = vec![0.0_f32; mb * RUNE_ACTION_COUNT];
        let mut d_val = vec![0.0_f32; mb * N_VALUE_BINS];

        let mut d_h = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_n_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_z_pre = vec![0.0_f32; mb * GRU_DIM_V2];
        let mut d_mlp = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_mlp_pre = vec![0.0_f32; mb * MLP_DIM_V2];
        let mut d_fused = vec![0.0_f32; mb * CRITIC_FUSED_IN_DIM];
        let mut d_sp_pre = vec![0.0_f32; mb * SPATIAL_EMBED_DIM];

        let a_off_sp = 0;
        let a_off_fc = a_off_sp + self.spatial_fc.w.len() + self.spatial_fc.b.len();
        let a_off_wz = a_off_fc + self.fc_fused.w.len() + self.fc_fused.b.len();
        let a_off_wn = a_off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
        let a_off_heads = a_off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();

        let c_off_sp = 0;
        let c_off_fc = c_off_sp + self.critic.spatial_fc.w.len() + self.critic.spatial_fc.b.len();
        let c_off_wz = c_off_fc + self.critic.fc_fused.w.len() + self.critic.fc_fused.b.len();
        let c_off_wn = c_off_wz + self.critic.gru.w_z.w.len() + self.critic.gru.w_z.b.len();
        let c_off_hv = c_off_wn + self.critic.gru.w_n.w.len() + self.critic.gru.w_n.b.len();
        let c_off_buf_emb = c_off_hv + self.critic.head_value.w.len() + self.critic.head_value.b.len();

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
                grads_a.fill(0.0);
                grads_c.fill(0.0);

                for s in 0..m {
                    let tr = &batch[start + s];
                    pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                        .copy_from_slice(&tr.spatial_pool);
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&tr.h_prev);
                }

                // === 1. ACTOR FORWARD + BACKWARD (100% isolated from Critic gradients!) ===
                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, &self.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut fused[s * FUSED_IN_DIM..(s + 1) * FUSED_IN_DIM];
                    let tr = &batch[start + s];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&tr.scalar);
                    dst[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                        .copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                    encode_buf_tokens(
                        &self.buf_emb,
                        &tr.rune_buf_ids,
                        &mut dst[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
                    );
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
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_z.w, &self.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.gru.w_n.w, &self.gru.w_n.b, GRU_DIM_V2, &mut wn);
                let mut h_state_prev = [0.0_f32; GRU_DIM_V2];
                for s in 0..m {
                    let off = s * GRU_DIM_V2;
                    let prev_tr = if s > 0 { Some(&batch[start + s - 1]) } else { None };
                    let use_prev_out = prev_tr
                        .map(|p| !(p.done || p.terminated || p.truncated))
                        .unwrap_or(false);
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

                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_move.w, &self.head_move.b, 3, &mut l_move);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_jump.w, &self.head_jump.b, 2, &mut l_jump);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.head_rune.w, &self.head_rune.b, RUNE_ACTION_COUNT, &mut l_rune);
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.aim_ctx.w, &self.aim_ctx.b, AIM_HIDDEN_DIM, &mut aim_ctx_pre);
                for s in 0..m {
                    let ra = (batch[start + s].action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);
                    let off = s * AIM_HIDDEN_DIM;
                    let emb = &self.aim_rune_emb[ra * AIM_HIDDEN_DIM..(ra + 1) * AIM_HIDDEN_DIM];
                    for k in 0..AIM_HIDDEN_DIM {
                        let pre = aim_ctx_pre[off + k] + emb[k];
                        aim_hid_pre[off + k] = pre;
                        aim_hid[off + k] = silu(pre);
                    }
                }
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_mode.w, &self.head_aim_mode.b, 2, &mut l_aim_mode);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_ang.w, &self.head_aim_ang.b, N_REL_ANG_BINS, &mut l_rel_ang);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_ego_ang.w, &self.head_aim_ego_ang.b, N_EGO_ANG_BINS, &mut l_ego_ang);
                gemm_fwd_bias(&aim_hid, m, AIM_HIDDEN_DIM, &self.head_aim_dist.w, &self.head_aim_dist.b, N_DIST_BINS, &mut l_dist);

                d_rel_ang[..m * N_REL_ANG_BINS].fill(0.0);
                d_ego_ang[..m * N_EGO_ANG_BINS].fill(0.0);
                d_dist[..m * N_DIST_BINS].fill(0.0);
                d_aim_mode[..m * 2].fill(0.0);

                let ent_w_move = -cfg.entropy_coef / count;
                let inv_ln_rune = 1.0 / (RUNE_ACTION_COUNT as f32).ln();
                let aim_active_cnt = (0..m).filter(|&s| batch[start + s].aim_active).count();
                let aim_scale = if aim_active_cnt > 0 {
                    (count / (aim_active_cnt as f32)).min(12.0)
                } else {
                    1.0
                };
                let mut mb_ploss = 0.0_f32;
                let mut mb_ent = 0.0_f32;

                for s in 0..m {
                    let tr = &batch[start + s];
                    let adv = advantages[start + s];
                    let p_mode = softmax2([l_aim_mode[s * 2], l_aim_mode[s * 2 + 1]]);
                    let p_rel = softmax_fixed::<N_REL_ANG_BINS>(&l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS]);
                    let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(&l_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS]);
                    let p_dist = softmax_fixed::<N_DIST_BINS>(&l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS]);
                    let p_move = softmax3([l_move[s * 3], l_move[s * 3 + 1], l_move[s * 3 + 2]], &[true, true, true]);
                    let p_jump = softmax2([l_jump[s * 2], l_jump[s * 2 + 1]]);
                    let lr_arr: &[f32; RUNE_ACTION_COUNT] = l_rune[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT].try_into().unwrap();
                    let p_rune = softmax_masked_47(lr_arr, &tr.mask.rune);

                    let mut new_lp = p_move[tr.action.move_dir as usize].max(1e-8).ln()
                        + p_jump[tr.action.jump as usize].max(1e-8).ln()
                        + p_rune[tr.action.rune_act as usize].max(1e-8).ln();
                    if tr.aim_active {
                        new_lp += p_mode[(tr.aim_mode as usize).min(1)].max(1e-8).ln()
                            + if tr.aim_mode == 0 {
                                p_rel[(tr.aim_ang_bin as usize).min(N_REL_ANG_BINS - 1)].max(1e-8).ln()
                            } else {
                                p_ego[(tr.aim_ang_bin as usize).min(N_EGO_ANG_BINS - 1)].max(1e-8).ln()
                            }
                            + p_dist[(tr.aim_dist_bin as usize).min(N_DIST_BINS - 1)].max(1e-8).ln();
                    }

                    let log_ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0);
                    let ratio = log_ratio.exp();
                    epoch_kl_sum += (ratio - 1.0) - log_ratio;
                    epoch_kl_cnt += 1;

                    let surr1 = ratio * adv;
                    let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
                    let clipped = (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
                        || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps);
                    mb_ploss += -surr1.min(surr2);
                    let d_lp = if clipped { 0.0 } else { -ratio * adv / count };

                    mb_ent += entropy_slice(&p_move)
                        + entropy_slice(&p_jump)
                        + entropy_slice(&p_rune);

                    if tr.aim_active {
                        let d_lp_aim = d_lp * aim_scale;
                        let ent_w_aim = -0.20 * cfg.entropy_coef * aim_scale / count;
                        cat_logit_grad_slice(&p_mode, (tr.aim_mode as usize).min(1), d_lp_aim, ent_w_aim, &mut d_aim_mode[s * 2..(s + 1) * 2]);
                        cat_logit_grad_slice(
                            &p_dist,
                            (tr.aim_dist_bin as usize).min(N_DIST_BINS - 1),
                            d_lp_aim,
                            ent_w_aim,
                            &mut d_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS],
                        );
                        if tr.aim_mode == 0 {
                            cat_logit_grad_slice(
                                &p_rel,
                                (tr.aim_ang_bin as usize).min(N_REL_ANG_BINS - 1),
                                d_lp_aim,
                                ent_w_aim,
                                &mut d_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS],
                            );
                        } else {
                            cat_logit_grad_slice(
                                &p_ego,
                                (tr.aim_ang_bin as usize).min(N_EGO_ANG_BINS - 1),
                                d_lp_aim,
                                ent_w_aim,
                                &mut d_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS],
                            );
                        }
                    }

                    // Sparse-mask entropy scaling: don't force CLEAR on [Idle, CLEAR] or <=3 action states!
                    let n_valid_rune = tr.mask.rune.iter().filter(|&&b| b).count();
                    let ent_w_rune_s = if n_valid_rune <= 3 {
                        0.0
                    } else {
                        -(cfg.entropy_coef * (n_valid_rune as f32).ln() * inv_ln_rune) / count
                    };

                    cat_logit_grad_slice(&p_move, tr.action.move_dir as usize, d_lp, ent_w_move, &mut d_move[s * 3..(s + 1) * 3]);
                    cat_logit_grad_slice(&p_jump, tr.action.jump as usize, d_lp, ent_w_move, &mut d_jump[s * 2..(s + 1) * 2]);
                    cat_logit_grad_slice(&p_rune, tr.action.rune_act as usize, d_lp, ent_w_rune_s, &mut d_rune[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]);
                }

                d_h[..m * GRU_DIM_V2].fill(0.0);
                let mut cursor = a_off_heads;
                macro_rules! bp_head_a {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads_a[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&h_out, &$dy, m, GRU_DIM_V2, &$layer.w, $od, Some(&mut d_h), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_head_a!(self.head_move, d_move, 3);
                bp_head_a!(self.head_jump, d_jump, 2);
                bp_head_a!(self.head_rune, d_rune, RUNE_ACTION_COUNT);
                let off_aim_ctx = cursor;
                cursor += self.aim_ctx.w.len() + self.aim_ctx.b.len();
                let off_aim_emb = cursor;
                cursor += self.aim_rune_emb.len();
                d_aim_hid[..m * AIM_HIDDEN_DIM].fill(0.0);
                macro_rules! bp_aim_head {
                    ($layer:expr, $dy:expr, $od:expr) => {{
                        let wl = $layer.w.len();
                        let bl = $layer.b.len();
                        let (gw, gb) = grads_a[cursor..cursor + wl + bl].split_at_mut(wl);
                        gemm_bwd(&aim_hid, &$dy, m, AIM_HIDDEN_DIM, &$layer.w, $od, Some(&mut d_aim_hid), gw, gb);
                        cursor += wl + bl;
                    }};
                }
                bp_aim_head!(self.head_aim_mode, d_aim_mode, 2);
                bp_aim_head!(self.head_aim_ang, d_rel_ang, N_REL_ANG_BINS);
                bp_aim_head!(self.head_aim_ego_ang, d_ego_ang, N_EGO_ANG_BINS);
                bp_aim_head!(self.head_aim_dist, d_dist, N_DIST_BINS);
                let a_off_buf_emb = cursor;
                for s in 0..m {
                    let off = s * AIM_HIDDEN_DIM;
                    if !batch[start + s].aim_active {
                        d_aim_ctx_pre[off..off + AIM_HIDDEN_DIM].fill(0.0);
                        continue;
                    }
                    let ra = (batch[start + s].action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);
                    let emb_off = ra * AIM_HIDDEN_DIM;
                    for k in 0..AIM_HIDDEN_DIM {
                        let g = d_aim_hid[off + k] * silu_grad(aim_hid_pre[off + k]);
                        d_aim_ctx_pre[off + k] = g;
                        grads_a[off_aim_emb + emb_off + k] += g;
                    }
                }
                {
                    let wl = self.aim_ctx.w.len();
                    let bl = self.aim_ctx.b.len();
                    let (gw, gb) = grads_a[off_aim_ctx..off_aim_ctx + wl + bl].split_at_mut(wl);
                    gemm_bwd(&h_out, &d_aim_ctx_pre, m, GRU_DIM_V2, &self.aim_ctx.w, AIM_HIDDEN_DIM, Some(&mut d_h), gw, gb);
                }

                let mut dh_carry = [0.0_f32; GRU_DIM_V2];
                let mut bptt_len = 0usize;
                for s in (0..m).rev() {
                    let off = s * GRU_DIM_V2;
                    let btr = &batch[start + s];
                    if btr.done || btr.terminated || btr.truncated || bptt_len >= 16 {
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
                    let (gw, gb) = grads_a[a_off_wn..a_off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.gru.w_z.w.len();
                    let bl = self.gru.w_z.b.len();
                    let (gw, gb) = grads_a[a_off_wz..a_off_wz + wl + bl].split_at_mut(wl);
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
                    let (gw, gb) = grads_a[a_off_fc..a_off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&fused, &d_mlp_pre, m, FUSED_IN_DIM, &self.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                {
                    let buf_grad = &mut grads_a[a_off_buf_emb..a_off_buf_emb + RUNE_VOCAB_SIZE * BUF_TOKEN_DIM];
                    for s in 0..m {
                        let d_row = &d_fused[s * FUSED_IN_DIM + SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..(s + 1) * FUSED_IN_DIM];
                        bwd_buf_tokens(d_row, &batch[start + s].rune_buf_ids, buf_grad);
                    }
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
                    let (gw, gb) = grads_a[a_off_sp..a_off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }

                let gnorm_a = grads_a.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_a = if gnorm_a > cfg.max_grad_norm && gnorm_a > 0.0 {
                    cfg.max_grad_norm / gnorm_a
                } else {
                    1.0
                };
                self.adamw_step(&grads_a, clip_a, cfg.lr, cfg.weight_decay);

                // === 2. CRITIC FORWARD + BACKWARD (HL-Gauss Asymmetric Critic, independent optimizer!) ===
                for s in 0..m {
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&batch[start + s].h_prev_critic);
                }
                gemm_fwd_bias(&pools, m, SPATIAL_POOL_DIM, &self.critic.spatial_fc.w, &self.critic.spatial_fc.b, SPATIAL_EMBED_DIM, &mut sp_pre);
                for i in 0..m * SPATIAL_EMBED_DIM {
                    sp_emb[i] = silu(sp_pre[i]);
                }
                for s in 0..m {
                    let dst = &mut c_fused[s * CRITIC_FUSED_IN_DIM..(s + 1) * CRITIC_FUSED_IN_DIM];
                    let tr = &batch[start + s];
                    dst[..SCALAR_OBS_DIM].copy_from_slice(&tr.scalar);
                    dst[SCALAR_OBS_DIM..SCALAR_OBS_DIM + SPATIAL_EMBED_DIM]
                        .copy_from_slice(&sp_emb[s * SPATIAL_EMBED_DIM..(s + 1) * SPATIAL_EMBED_DIM]);
                    encode_buf_tokens(
                        &self.critic.buf_emb,
                        &tr.rune_buf_ids,
                        &mut dst[SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..FUSED_IN_DIM],
                    );
                    dst[FUSED_IN_DIM..].copy_from_slice(&tr.priv_critic);
                }
                gemm_fwd_bias(&c_fused, m, CRITIC_FUSED_IN_DIM, &self.critic.fc_fused.w, &self.critic.fc_fused.b, MLP_DIM_V2, &mut mlp_pre);
                for s in 0..m {
                    let row = &mut mlp_pre[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    mlp_rms[s] = rms_norm_in_place(row);
                    let out_r = &mut mlp_out[s * MLP_DIM_V2..(s + 1) * MLP_DIM_V2];
                    for i in 0..MLP_DIM_V2 {
                        out_r[i] = silu(row[i]);
                    }
                }
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.critic.gru.w_z.w, &self.critic.gru.w_z.b, GRU_DIM_V2, &mut wz);
                gemm_fwd_bias(&mlp_out, m, MLP_DIM_V2, &self.critic.gru.w_n.w, &self.critic.gru.w_n.b, GRU_DIM_V2, &mut wn);
                let mut ch_state_prev = [0.0_f32; GRU_DIM_V2];
                for s in 0..m {
                    let off = s * GRU_DIM_V2;
                    let prev_tr = if s > 0 { Some(&batch[start + s - 1]) } else { None };
                    let use_prev_out = prev_tr
                        .map(|p| !(p.done || p.terminated || p.truncated))
                        .unwrap_or(false);
                    if use_prev_out {
                        h_prev[off..off + GRU_DIM_V2].copy_from_slice(&ch_state_prev);
                    }
                    for i in 0..GRU_DIM_V2 {
                        let zv = sigmoid(wz[off + i]);
                        let nv = fast_tanh(wn[off + i]);
                        let h_new = (1.0 - zv) * h_prev[off + i] + zv * nv;
                        z_buf[off + i] = zv;
                        n_buf[off + i] = nv;
                        ch_state_prev[i] = h_new;
                        h_out[off + i] = mlp_out[off + i] + h_new;
                    }
                }
                gemm_fwd_bias(&h_out, m, GRU_DIM_V2, &self.critic.head_value.w, &self.critic.head_value.b, N_VALUE_BINS, &mut val_raw);

                let mut mb_vloss = 0.0_f32;
                for s in 0..m {
                    let v_slice = &val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    let dv_slice = &mut d_val[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    mb_vloss += hl_gauss_kl_and_grad(returns[start + s], v_slice, cfg.value_coef / count, dv_slice);
                }

                d_h[..m * GRU_DIM_V2].fill(0.0);
                {
                    let wl = self.critic.head_value.w.len();
                    let bl = self.critic.head_value.b.len();
                    let (gw, gb) = grads_c[c_off_hv..c_off_hv + wl + bl].split_at_mut(wl);
                    gemm_bwd(&h_out, &d_val, m, GRU_DIM_V2, &self.critic.head_value.w, N_VALUE_BINS, Some(&mut d_h), gw, gb);
                }
                let mut cdh_carry = [0.0_f32; GRU_DIM_V2];
                let mut cbptt_len = 0usize;
                for s in (0..m).rev() {
                    let off = s * GRU_DIM_V2;
                    let btr = &batch[start + s];
                    if btr.done || btr.terminated || btr.truncated || cbptt_len >= 16 {
                        cdh_carry = [0.0_f32; GRU_DIM_V2];
                        cbptt_len = 0;
                    }
                    for i in 0..GRU_DIM_V2 {
                        let dh = d_h[off + i] + cdh_carry[i];
                        let zv = z_buf[off + i];
                        let nv = n_buf[off + i];
                        d_n_pre[off + i] = dh * zv * (1.0 - nv * nv);
                        d_z_pre[off + i] = dh * (nv - h_prev[off + i]) * zv * (1.0 - zv);
                        cdh_carry[i] = dh * (1.0 - zv);
                    }
                    cbptt_len += 1;
                }
                d_mlp[..m * MLP_DIM_V2].copy_from_slice(&d_h[..m * GRU_DIM_V2]);
                {
                    let wl = self.critic.gru.w_n.w.len();
                    let bl = self.critic.gru.w_n.b.len();
                    let (gw, gb) = grads_c[c_off_wn..c_off_wn + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_n_pre, m, MLP_DIM_V2, &self.critic.gru.w_n.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                {
                    let wl = self.critic.gru.w_z.w.len();
                    let bl = self.critic.gru.w_z.b.len();
                    let (gw, gb) = grads_c[c_off_wz..c_off_wz + wl + bl].split_at_mut(wl);
                    gemm_bwd(&mlp_out, &d_z_pre, m, MLP_DIM_V2, &self.critic.gru.w_z.w, GRU_DIM_V2, Some(&mut d_mlp), gw, gb);
                }
                for s in 0..m {
                    let inv_rms = mlp_rms[s];
                    let off = s * MLP_DIM_V2;
                    for i in 0..MLP_DIM_V2 {
                        d_mlp_pre[off + i] = d_mlp[off + i] * silu_grad(mlp_pre[off + i]) * inv_rms;
                    }
                }
                d_fused[..m * CRITIC_FUSED_IN_DIM].fill(0.0);
                {
                    let wl = self.critic.fc_fused.w.len();
                    let bl = self.critic.fc_fused.b.len();
                    let (gw, gb) = grads_c[c_off_fc..c_off_fc + wl + bl].split_at_mut(wl);
                    gemm_bwd(&c_fused, &d_mlp_pre, m, CRITIC_FUSED_IN_DIM, &self.critic.fc_fused.w, MLP_DIM_V2, Some(&mut d_fused), gw, gb);
                }
                {
                    let c_buf_grad = &mut grads_c[c_off_buf_emb..c_off_buf_emb + RUNE_VOCAB_SIZE * BUF_TOKEN_DIM];
                    for s in 0..m {
                        let d_row = &d_fused[s * CRITIC_FUSED_IN_DIM + SCALAR_OBS_DIM + SPATIAL_EMBED_DIM..s * CRITIC_FUSED_IN_DIM + FUSED_IN_DIM];
                        bwd_buf_tokens(d_row, &batch[start + s].rune_buf_ids, c_buf_grad);
                    }
                }
                for s in 0..m {
                    for i in 0..SPATIAL_EMBED_DIM {
                        d_sp_pre[s * SPATIAL_EMBED_DIM + i] =
                            d_fused[s * CRITIC_FUSED_IN_DIM + SCALAR_OBS_DIM + i] * silu_grad(sp_pre[s * SPATIAL_EMBED_DIM + i]);
                    }
                }
                {
                    let wl = self.critic.spatial_fc.w.len();
                    let bl = self.critic.spatial_fc.b.len();
                    let (gw, gb) = grads_c[c_off_sp..c_off_sp + wl + bl].split_at_mut(wl);
                    gemm_bwd(&pools, &d_sp_pre, m, SPATIAL_POOL_DIM, &self.critic.spatial_fc.w, SPATIAL_EMBED_DIM, None, gw, gb);
                }
                let gnorm_c = grads_c.iter().map(|g| g * g).sum::<f32>().sqrt();
                let clip_c = if gnorm_c > cfg.max_grad_norm && gnorm_c > 0.0 {
                    cfg.max_grad_norm / gnorm_c
                } else {
                    1.0
                };
                self.critic.adamw_step(&grads_c, clip_c, cfg.lr * 1.5, cfg.weight_decay);

                total_ploss += mb_ploss / count;
                total_vloss += mb_vloss / count;
                total_ent += mb_ent / count;
                total_gnorm += gnorm_a;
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
        step_lin!(self.head_move);
        step_lin!(self.head_jump);
        step_lin!(self.head_rune);
        step_lin!(self.aim_ctx);
        apply_slice(&mut self.aim_rune_emb, true);
        step_lin!(self.head_aim_mode);
        step_lin!(self.head_aim_ang);
        step_lin!(self.head_aim_ego_ang);
        step_lin!(self.head_aim_dist);
        apply_slice(&mut self.buf_emb, true);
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
        net.reset_adam();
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
pub fn softmax_masked_47(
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

pub use softmax_masked_47 as softmax_masked_43;
