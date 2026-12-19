use crate::rl::checkpoint::AdamStateData;
use crate::rl::obs::{SingleHandAction, PRIV_CRITIC_DIM};
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer, PpoStats, RlConfig};
use crate::rl::spatial::{
    decode_discrete_polar_aim, encode_discrete_polar_aim_target, pool_spatial_features,
    LiveActionMask, SpatialObservation, CORE_SCALAR_DIM, FIELD_ENT_BASE, FIELD_ENT_STRIDE,
    GLOBAL_CH, LOCAL_CH, MAX_OBS_FIELD_ENT, MAX_OBS_OPP, MAX_OBS_PROJ, N_DIST_BINS,
    N_EGO_ANG_BINS, N_REL_ANG_BINS, OPP_BASE, OPP_STRIDE, PROJ_BASE, PROJ_STRIDE, RUNE_BUF_SLOTS,
    RUNE_STATE_DIM, RUNE_VOCAB_SIZE, SCALAR_OBS_DIM, SPATIAL_POOL_DIM,
};
use crate::runes::RUNE_ACTION_COUNT;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::path::Path;
use wide::{f32x8, CmpEq};

pub const CHECKPOINT_VERSION_V2: u32 = 51; // v4.5.0: Omniscient Vision (14x12x16 Local, 8x8x16 Global, 32-entity Attention, full self/opp telemetry)
pub const AUX_DIM: usize = 9; // Exp 7: [Δopp_x, Δopp_y, next_opp_vx, next_opp_vy, net_step_dmg, next_self_vx, next_self_vy, next_abyss_danger, Δself_hp]
pub const LOCAL_POOL_H: usize = 6;
pub const LOCAL_POOL_W: usize = 8;
pub const LOCAL_POOL_POS: usize = LOCAL_POOL_H * LOCAL_POOL_W; // 48
pub const GLOBAL_POOL_H: usize = 4;
pub const GLOBAL_POOL_W: usize = 8;
pub const GLOBAL_POOL_POS: usize = GLOBAL_POOL_H * GLOBAL_POOL_W; // 32

pub const LOCAL_CONV_OUT: usize = 16; // 2x2 stride-2 over [9, 6, 8] -> 5 * 16 = 80 (Top/Bot/Left/Right Max + GlobalAvg)
pub const GLOBAL_CONV_OUT: usize = 8; // 2x2 stride-2 over [6, 4, 8] -> 5 * 8 = 40
pub const SPATIAL_CONV_DIM: usize = 5 * LOCAL_CONV_OUT + 5 * GLOBAL_CONV_OUT; // 120

pub const PROJ_ENC_DIM: usize = 16; // DeepSets Max+Mean -> 32
pub const FIELD_ENC_DIM: usize = 12; // DeepSets Max+Mean -> 24
pub const OPP_ENC_DIM: usize = 24; // DeepSets Max+Mean -> 48
pub const ENTITY_POOL_DIM: usize = 2 * (PROJ_ENC_DIM + FIELD_ENC_DIM + OPP_ENC_DIM); // 104

pub const TARGET0_RAW_DIM: usize = OPP_STRIDE; // scalar[OPP_BASE..OPP_BASE+OPP_STRIDE] (48)
pub const BUF_TOKEN_DIM: usize = 8;
pub const BUF_TAIL_SLOTS: usize = 4;
pub const BUF_TAIL_DIM: usize = BUF_TAIL_SLOTS * BUF_TOKEN_DIM; // 32
pub const BUF_POOL_DIM: usize = 16;
pub const BUF_CONV_KERNEL: usize = 3; // Exp 6: 1D causal depthwise conv over active buffer slots
pub const BUF_EMBED_DIM: usize = BUF_TAIL_DIM + 2 * BUF_POOL_DIM; // 64 (32 tail + 16 MaxPool + 16 MeanPool)
pub const RUNE_STATE_ENC_DIM: usize = 32; // Exp 1: 88-rune rotational CD + Draft ban projection
pub const ATTN_HEADS: usize = 4;
pub const ATTN_HEAD_DIM: usize = 8;
pub const ATTN_DIM: usize = ATTN_HEADS * ATTN_HEAD_DIM; // 32 (4-head relational cross-entity attention over 21 entities)
pub const MAX_ATTN_ENT: usize = MAX_OBS_PROJ + MAX_OBS_FIELD_ENT + MAX_OBS_OPP; // 32
pub const FUSED_IN_DIM: usize =
    CORE_SCALAR_DIM + TARGET0_RAW_DIM + SPATIAL_CONV_DIM + ENTITY_POOL_DIM + BUF_EMBED_DIM + RUNE_STATE_ENC_DIM + ATTN_DIM; // 468
pub const CRITIC_FUSED_IN_DIM: usize = FUSED_IN_DIM + PRIV_CRITIC_DIM; // 406

pub const MLP_DIM_V2: usize = 128;
pub const SWIGLU_DIM_V2: usize = 192;
pub const ACTOR_GRU_DIM: usize = 128;
pub const ACTOR_GRU_LAYERS: usize = 2;
pub const GRU_DIM_V2: usize = ACTOR_GRU_DIM * ACTOR_GRU_LAYERS; // 256 packed [h1(128), h2(128)]
pub const CRITIC_DIM_V2: usize = 128;
pub const CRITIC_RES_DIM: usize = 192; // Exp 8: SimBa Pre-RMSNorm Residual FFN hidden width
pub const AIM_HIDDEN_DIM: usize = 64;
pub const TBPTT_HORIZON: usize = 32;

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
fn fast_tanh_x8(x: f32x8) -> f32x8 {
    let x = x.max(f32x8::splat(-4.95)).min(f32x8::splat(4.95));
    let x2 = x * x;
    let num = x * x2.mul_add(
        x2.mul_add(x2 + f32x8::splat(378.0), f32x8::splat(17325.0)),
        f32x8::splat(135135.0),
    );
    let den = f32x8::splat(135135.0)
        + x2 * x2.mul_add(
            x2.mul_add(f32x8::splat(28.0), f32x8::splat(3150.0)),
            f32x8::splat(62370.0),
        );
    (num / den).max(f32x8::splat(-1.0)).min(f32x8::splat(1.0))
}

#[inline]
fn sigmoid_x8(x: f32x8) -> f32x8 {
    let half = f32x8::splat(0.5);
    half + half * fast_tanh_x8(half * x)
}

#[inline]
fn mul_silu_grad_slice(dy: &[f32], pre: &[f32], dst: &mut [f32]) {
    let n = dy.len().min(pre.len()).min(dst.len());
    let simd = n & !7;
    let one = f32x8::ONE;
    let mut i = 0;
    while i < simd {
        let vg = f32x8::new(pre[i..i + 8].try_into().unwrap());
        let vd = f32x8::new(dy[i..i + 8].try_into().unwrap());
        let vs = sigmoid_x8(vg);
        let vsgrad = vs * (one + vg * (one - vs));
        dst[i..i + 8].copy_from_slice(&(vd * vsgrad).to_array());
        i += 8;
    }
    while i < n {
        dst[i] = dy[i] * silu_grad(pre[i]);
        i += 1;
    }
}

#[inline]
fn swiglu_fwd_slice(gate_pre: &[f32], up: &[f32], dst: &mut [f32]) {
    let n = gate_pre.len().min(up.len()).min(dst.len());
    let simd = n & !7;
    let mut i = 0;
    while i < simd {
        let vg = f32x8::new(gate_pre[i..i + 8].try_into().unwrap());
        let vu = f32x8::new(up[i..i + 8].try_into().unwrap());
        let vy = vg * sigmoid_x8(vg) * vu;
        dst[i..i + 8].copy_from_slice(&vy.to_array());
        i += 8;
    }
    while i < n {
        dst[i] = silu(gate_pre[i]) * up[i];
        i += 1;
    }
}

#[inline]
fn swiglu_bwd_slice(
    d_hid: &[f32],
    gate_pre: &[f32],
    up: &[f32],
    d_gate: &mut [f32],
    d_up: &mut [f32],
) {
    let n = d_hid.len();
    let simd = n & !7;
    let one = f32x8::ONE;
    let mut i = 0;
    while i < simd {
        let vg = f32x8::new(gate_pre[i..i + 8].try_into().unwrap());
        let vu = f32x8::new(up[i..i + 8].try_into().unwrap());
        let vd = f32x8::new(d_hid[i..i + 8].try_into().unwrap());
        let vs = sigmoid_x8(vg);
        let vsil = vg * vs;
        let vsgrad = vs * (one + vg * (one - vs));
        d_gate[i..i + 8].copy_from_slice(&(vd * vu * vsgrad).to_array());
        d_up[i..i + 8].copy_from_slice(&(vd * vsil).to_array());
        i += 8;
    }
    while i < n {
        let g = gate_pre[i];
        let s = sigmoid(g);
        let dh = d_hid[i];
        d_gate[i] = dh * up[i] * (s * (1.0 + g * (1.0 - s)));
        d_up[i] = dh * (g * s);
        i += 1;
    }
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
    let y = symlog(ret_real).clamp(
        VALUE_BIN_MIN + 0.5 * VALUE_BIN_WIDTH,
        VALUE_BIN_MAX - 0.5 * VALUE_BIN_WIDTH,
    );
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

#[inline]
fn rms_norm_copy(src: &[f32], dst: &mut [f32]) -> f32 {
    let len = src.len();
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let simd16 = len & !15;
    let mut i = 0;
    while i < simd16 {
        let a = f32x8::new(src[i..i + 8].try_into().unwrap());
        let b = f32x8::new(src[i + 8..i + 16].try_into().unwrap());
        acc0 = a.mul_add(a, acc0);
        acc1 = b.mul_add(b, acc1);
        i += 16;
    }
    let mut ss = (acc0 + acc1).reduce_add();
    while i < len {
        let x = src[i];
        ss += x * x;
        i += 1;
    }
    let ms = ss / (len as f32);
    let inv_rms = 1.0 / (ms + 1e-5).sqrt();
    let v_inv = f32x8::splat(inv_rms);
    let simd8 = len & !7;
    i = 0;
    while i < simd8 {
        let a = f32x8::new(src[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(a * v_inv).to_array());
        i += 8;
    }
    while i < len {
        dst[i] = src[i] * inv_rms;
        i += 1;
    }
    inv_rms
}

#[inline]
fn rms_norm_silu_copy(src: &[f32], norm_dst: &mut [f32], act_dst: &mut [f32]) -> (f32, f32) {
    let len = src.len();
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let simd16 = len & !15;
    let mut i = 0;
    while i < simd16 {
        let a = f32x8::new(src[i..i + 8].try_into().unwrap());
        let b = f32x8::new(src[i + 8..i + 16].try_into().unwrap());
        acc0 = a.mul_add(a, acc0);
        acc1 = b.mul_add(b, acc1);
        i += 16;
    }
    let mut ss = (acc0 + acc1).reduce_add();
    while i < len {
        let x = src[i];
        ss += x * x;
        i += 1;
    }
    let inv_rms = 1.0 / (ss / (len as f32) + 1e-5).sqrt();
    let v_inv = f32x8::splat(inv_rms);
    let mut act_ss0 = f32x8::ZERO;
    let mut act_ss1 = f32x8::ZERO;
    i = 0;
    while i < simd16 {
        let a0 = f32x8::new(src[i..i + 8].try_into().unwrap()) * v_inv;
        let a1 = f32x8::new(src[i + 8..i + 16].try_into().unwrap()) * v_inv;
        let s0 = a0 * sigmoid_x8(a0);
        let s1 = a1 * sigmoid_x8(a1);
        norm_dst[i..i + 8].copy_from_slice(&a0.to_array());
        norm_dst[i + 8..i + 16].copy_from_slice(&a1.to_array());
        act_dst[i..i + 8].copy_from_slice(&s0.to_array());
        act_dst[i + 8..i + 16].copy_from_slice(&s1.to_array());
        act_ss0 = s0.mul_add(s0, act_ss0);
        act_ss1 = s1.mul_add(s1, act_ss1);
        i += 16;
    }
    let mut act_ss = (act_ss0 + act_ss1).reduce_add();
    while i < len {
        let yn = src[i] * inv_rms;
        norm_dst[i] = yn;
        let act = silu(yn);
        act_dst[i] = act;
        act_ss += act * act;
        i += 1;
    }
    (inv_rms, act_ss)
}

#[inline]
fn scale_with_ss_copy(src: &[f32], ss: f32, dst: &mut [f32]) -> f32 {
    let len = src.len();
    let inv_rms = 1.0 / (ss / (len as f32) + 1e-5).sqrt();
    let v_inv = f32x8::splat(inv_rms);
    let simd8 = len & !7;
    let mut i = 0;
    while i < simd8 {
        let a = f32x8::new(src[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(a * v_inv).to_array());
        i += 8;
    }
    while i < len {
        dst[i] = src[i] * inv_rms;
        i += 1;
    }
    inv_rms
}

#[inline]
fn rms_norm_dot(y: &[f32], dy: &[f32]) -> f32 {
    let len = y.len();
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let simd16 = len & !15;
    let mut k = 0;
    while k < simd16 {
        let vy0 = f32x8::new(y[k..k + 8].try_into().unwrap());
        let vy1 = f32x8::new(y[k + 8..k + 16].try_into().unwrap());
        let vd0 = f32x8::new(dy[k..k + 8].try_into().unwrap());
        let vd1 = f32x8::new(dy[k + 8..k + 16].try_into().unwrap());
        acc0 = vd0.mul_add(vy0, acc0);
        acc1 = vd1.mul_add(vy1, acc1);
        k += 16;
    }
    let mut dot = (acc0 + acc1).reduce_add();
    while k < len {
        dot += dy[k] * y[k];
        k += 1;
    }
    dot
}

#[inline]
fn rms_norm_bwd_replace(y: &[f32], inv_rms: f32, dy: &[f32], dx: &mut [f32]) {
    let len = y.len();
    let scale = rms_norm_dot(y, dy) / (len as f32);
    let v_inv = f32x8::splat(inv_rms);
    let v_neg_scale = f32x8::splat(-scale);
    let simd8 = len & !7;
    let mut i = 0;
    while i < simd8 {
        let vy = f32x8::new(y[i..i + 8].try_into().unwrap());
        let vd = f32x8::new(dy[i..i + 8].try_into().unwrap());
        let upd = v_inv * vy.mul_add(v_neg_scale, vd);
        dx[i..i + 8].copy_from_slice(&upd.to_array());
        i += 8;
    }
    while i < len {
        dx[i] = inv_rms * (dy[i] - y[i] * scale);
        i += 1;
    }
}

#[inline]
fn rms_norm_bwd_res(y: &[f32], inv_rms: f32, dy: &[f32], res: &[f32], dx: &mut [f32]) {
    let len = y.len();
    let scale = rms_norm_dot(y, dy) / (len as f32);
    let v_inv = f32x8::splat(inv_rms);
    let v_neg_scale = f32x8::splat(-scale);
    let simd8 = len & !7;
    let mut i = 0;
    while i < simd8 {
        let vy = f32x8::new(y[i..i + 8].try_into().unwrap());
        let vd = f32x8::new(dy[i..i + 8].try_into().unwrap());
        let vr = f32x8::new(res[i..i + 8].try_into().unwrap());
        let upd = v_inv.mul_add(vy.mul_add(v_neg_scale, vd), vr);
        dx[i..i + 8].copy_from_slice(&upd.to_array());
        i += 8;
    }
    while i < len {
        dx[i] = res[i] + inv_rms * (dy[i] - y[i] * scale);
        i += 1;
    }
}

#[inline]
fn init_buf_vec<R: Rng>(n: usize, rng: &mut R) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(rng.gen_range(-0.15..0.15));
    }
    v
}

/// Compact 64-dim encoding of up to 16 buffered runes:
/// - `out[0..32]`  = right-aligned embeddings of the last 4 non-empty slots (`4 × 8`), zero-tok padded on left
/// - `out[32..48]` = MaxPool over active slots `(buf_pool_emb[tok] + buf_pos_emb[slot])`
/// - `out[48..64]` = MeanPool over active slots `(buf_pool_emb[tok] + buf_pos_emb[slot])`
pub const BUF_RES_TIERS: usize = 4; // 1x..4x consecutive Rune Resonance tiers

/// Computes per-slot consecutive resonance tier index in `0..4` (`0` = 1x, `3` = 4x) for active slots.
#[inline]
fn compute_buf_resonance_tiers(ids: &[u8; RUNE_BUF_SLOTS], active: &[u8], n_act: usize) -> [u8; RUNE_BUF_SLOTS] {
    let mut tiers = [0u8; RUNE_BUF_SLOTS];
    let mut run_len = 0usize;
    let mut prev_id = 0u8;
    for &slot_u8 in &active[..n_act] {
        let slot = slot_u8 as usize;
        let id = ids[slot];
        if id == prev_id {
            run_len = (run_len + 1).min(BUF_RES_TIERS);
        } else {
            run_len = 1;
            prev_id = id;
        }
        tiers[slot] = (run_len - 1) as u8;
    }
    tiers
}

#[inline]
fn encode_buf_tokens(
    buf_emb: &[f32],
    buf_pool_emb: &[f32],
    buf_pos_emb: &[f32],
    buf_res_emb: &[f32],
    buf_pool_res_emb: &[f32],
    buf_conv_w: &[f32],
    buf_conv_b: &[f32],
    ids: &[u8; RUNE_BUF_SLOTS],
    argmax_out: &mut [u8],
    out: &mut [f32],
) {
    let mut active = [0u8; RUNE_BUF_SLOTS];
    let mut n_act = 0usize;
    for (slot, &id) in ids.iter().enumerate() {
        if id != 0 {
            active[n_act] = slot as u8;
            n_act += 1;
        }
    }
    let tiers = compute_buf_resonance_tiers(ids, &active, n_act);

    let tail_start = n_act.saturating_sub(BUF_TAIL_SLOTS);
    let pad = BUF_TAIL_SLOTS.saturating_sub(n_act);
    for k in 0..BUF_TAIL_SLOTS {
        if k < pad {
            let src = &buf_emb[0..BUF_TOKEN_DIM];
            out[k * BUF_TOKEN_DIM..(k + 1) * BUF_TOKEN_DIM].copy_from_slice(src);
        } else {
            let slot = active[tail_start + (k - pad)] as usize;
            let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
            let tier = (tiers[slot] as usize).min(BUF_RES_TIERS - 1);
            let src = &buf_emb[tok * BUF_TOKEN_DIM..(tok + 1) * BUF_TOKEN_DIM];
            let rsrc = &buf_res_emb[tier * BUF_TOKEN_DIM..(tier + 1) * BUF_TOKEN_DIM];
            let dst = &mut out[k * BUF_TOKEN_DIM..(k + 1) * BUF_TOKEN_DIM];
            for i in 0..BUF_TOKEN_DIM {
                dst[i] = src[i] + rsrc[i];
            }
        }
    }

    let (max_dst, mean_dst) = out[BUF_TAIL_DIM..BUF_EMBED_DIM].split_at_mut(BUF_POOL_DIM);
    if n_act == 0 {
        max_dst.fill(0.0);
        mean_dst.fill(0.0);
        argmax_out[..BUF_POOL_DIM].fill(u8::MAX);
        return;
    }

    let mut e_seq = [0.0_f32; RUNE_BUF_SLOTS * BUF_POOL_DIM];
    for t in 0..n_act {
        let slot = active[t] as usize;
        let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
        let tier = (tiers[slot] as usize).min(BUF_RES_TIERS - 1);
        let te = &buf_pool_emb[tok * BUF_POOL_DIM..(tok + 1) * BUF_POOL_DIM];
        let pe = &buf_pos_emb[slot * BUF_POOL_DIM..(slot + 1) * BUF_POOL_DIM];
        let re = &buf_pool_res_emb[tier * BUF_POOL_DIM..(tier + 1) * BUF_POOL_DIM];
        let dst = &mut e_seq[t * BUF_POOL_DIM..(t + 1) * BUF_POOL_DIM];
        for c in 0..BUF_POOL_DIM {
            dst[c] = te[c] + pe[c] + re[c];
        }
    }

    let w0 = &buf_conv_w[0..BUF_POOL_DIM];
    let w1 = &buf_conv_w[BUF_POOL_DIM..2 * BUF_POOL_DIM];
    let w2 = &buf_conv_w[2 * BUF_POOL_DIM..3 * BUF_POOL_DIM];

    max_dst.fill(f32::NEG_INFINITY);
    mean_dst.fill(0.0);
    argmax_out[..BUF_POOL_DIM].fill(u8::MAX);
    for t in 0..n_act {
        let e_cur = &e_seq[t * BUF_POOL_DIM..(t + 1) * BUF_POOL_DIM];
        for c in 0..BUF_POOL_DIM {
            let mut z = buf_conv_b[c] + w2[c] * e_cur[c];
            if t >= 1 {
                z += w1[c] * e_seq[(t - 1) * BUF_POOL_DIM + c];
            }
            if t >= 2 {
                z += w0[c] * e_seq[(t - 2) * BUF_POOL_DIM + c];
            }
            let y = e_cur[c] + silu(z);
            mean_dst[c] += y;
            if y > max_dst[c] {
                max_dst[c] = y;
                argmax_out[c] = t as u8;
            }
        }
    }
    let inv_n = 1.0 / (n_act as f32);
    for c in 0..BUF_POOL_DIM {
        mean_dst[c] *= inv_n;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn bwd_buf_tokens(
    d_buf: &[f32],
    ids: &[u8; RUNE_BUF_SLOTS],
    argmax_in: &[u8],
    buf_pool_emb: &[f32],
    buf_pos_emb: &[f32],
    buf_pool_res_emb: &[f32],
    buf_conv_w: &[f32],
    buf_conv_b: &[f32],
    grad_emb: &mut [f32],
    grad_pool_emb: &mut [f32],
    grad_pos_emb: &mut [f32],
    grad_res_emb: &mut [f32],
    grad_pool_res_emb: &mut [f32],
    grad_conv_w: &mut [f32],
    grad_conv_b: &mut [f32],
) {
    let mut active = [0u8; RUNE_BUF_SLOTS];
    let mut n_act = 0usize;
    for (slot, &id) in ids.iter().enumerate() {
        if id != 0 {
            active[n_act] = slot as u8;
            n_act += 1;
        }
    }
    let tiers = compute_buf_resonance_tiers(ids, &active, n_act);

    let tail_start = n_act.saturating_sub(BUF_TAIL_SLOTS);
    let pad = BUF_TAIL_SLOTS.saturating_sub(n_act);
    for k in 0..BUF_TAIL_SLOTS {
        let src = &d_buf[k * BUF_TOKEN_DIM..(k + 1) * BUF_TOKEN_DIM];
        if k < pad {
            let dst = &mut grad_emb[0..BUF_TOKEN_DIM];
            for i in 0..BUF_TOKEN_DIM {
                dst[i] += src[i];
            }
        } else {
            let slot = active[tail_start + (k - pad)] as usize;
            let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
            let tier = (tiers[slot] as usize).min(BUF_RES_TIERS - 1);
            let dst = &mut grad_emb[tok * BUF_TOKEN_DIM..(tok + 1) * BUF_TOKEN_DIM];
            let rdst = &mut grad_res_emb[tier * BUF_TOKEN_DIM..(tier + 1) * BUF_TOKEN_DIM];
            for i in 0..BUF_TOKEN_DIM {
                dst[i] += src[i];
                rdst[i] += src[i];
            }
        }
    }

    if n_act == 0 {
        return;
    }

    let mut e_seq = [0.0_f32; RUNE_BUF_SLOTS * BUF_POOL_DIM];
    for t in 0..n_act {
        let slot = active[t] as usize;
        let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
        let tier = (tiers[slot] as usize).min(BUF_RES_TIERS - 1);
        let te = &buf_pool_emb[tok * BUF_POOL_DIM..(tok + 1) * BUF_POOL_DIM];
        let pe = &buf_pos_emb[slot * BUF_POOL_DIM..(slot + 1) * BUF_POOL_DIM];
        let re = &buf_pool_res_emb[tier * BUF_POOL_DIM..(tier + 1) * BUF_POOL_DIM];
        let dst = &mut e_seq[t * BUF_POOL_DIM..(t + 1) * BUF_POOL_DIM];
        for c in 0..BUF_POOL_DIM {
            dst[c] = te[c] + pe[c] + re[c];
        }
    }

    let w0 = &buf_conv_w[0..BUF_POOL_DIM];
    let w1 = &buf_conv_w[BUF_POOL_DIM..2 * BUF_POOL_DIM];
    let w2 = &buf_conv_w[2 * BUF_POOL_DIM..3 * BUF_POOL_DIM];
    let d_max = &d_buf[BUF_TAIL_DIM..BUF_TAIL_DIM + BUF_POOL_DIM];
    let d_mean = &d_buf[BUF_TAIL_DIM + BUF_POOL_DIM..BUF_EMBED_DIM];
    let inv_n = 1.0 / (n_act as f32);

    let mut d_e = [0.0_f32; RUNE_BUF_SLOTS * BUF_POOL_DIM];
    for t in 0..n_act {
        let e_cur = &e_seq[t * BUF_POOL_DIM..(t + 1) * BUF_POOL_DIM];
        for c in 0..BUF_POOL_DIM {
            let mut dy = d_mean[c] * inv_n;
            if argmax_in[c] as usize == t {
                dy += d_max[c];
            }
            if dy == 0.0 {
                continue;
            }
            let mut z = buf_conv_b[c] + w2[c] * e_cur[c];
            if t >= 1 {
                z += w1[c] * e_seq[(t - 1) * BUF_POOL_DIM + c];
            }
            if t >= 2 {
                z += w0[c] * e_seq[(t - 2) * BUF_POOL_DIM + c];
            }
            let dz = dy * silu_grad(z);
            grad_conv_b[c] += dz;
            grad_conv_w[2 * BUF_POOL_DIM + c] += dz * e_cur[c];
            d_e[t * BUF_POOL_DIM + c] += dy + dz * w2[c];
            if t >= 1 {
                grad_conv_w[BUF_POOL_DIM + c] += dz * e_seq[(t - 1) * BUF_POOL_DIM + c];
                d_e[(t - 1) * BUF_POOL_DIM + c] += dz * w1[c];
            }
            if t >= 2 {
                grad_conv_w[c] += dz * e_seq[(t - 2) * BUF_POOL_DIM + c];
                d_e[(t - 2) * BUF_POOL_DIM + c] += dz * w0[c];
            }
        }
    }

    for t in 0..n_act {
        let slot = active[t] as usize;
        let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
        let tier = (tiers[slot] as usize).min(BUF_RES_TIERS - 1);
        let gp = &mut grad_pool_emb[tok * BUF_POOL_DIM..(tok + 1) * BUF_POOL_DIM];
        let gpos = &mut grad_pos_emb[slot * BUF_POOL_DIM..(slot + 1) * BUF_POOL_DIM];
        let gres = &mut grad_pool_res_emb[tier * BUF_POOL_DIM..(tier + 1) * BUF_POOL_DIM];
        let de_t = &d_e[t * BUF_POOL_DIM..(t + 1) * BUF_POOL_DIM];
        for c in 0..BUF_POOL_DIM {
            let g = de_t[c];
            gp[c] += g;
            gpos[c] += g;
            gres[c] += g;
        }
    }
}

#[derive(Default)]
struct ConvWorkspace {
    patches: Vec<f32>,
    conv_pre: Vec<f32>,
    argmax: Vec<u16>,
    d_conv_act: Vec<f32>,
    d_conv_pre: Vec<f32>,
}

impl ConvWorkspace {
    /// Cache-friendly non-overlapping `2x2` stride-2 2D spatial patch convolution with
    /// symmetric Top/Bot/Left/Right MaxPool + Global AvgPool (`5 * out_ch` outputs).
    fn conv2x2_dir_pool_fwd(
        &mut self,
        pools: &[f32],
        grid_offset: usize,
        ch: usize,
        h: usize,
        w: usize,
        out_ch: usize,
        m: usize,
        layer: &LinearLayer,
        out_pool: &mut [f32],
    ) {
        let pos_cnt = h * w;
        let th = h / 2;
        let tw = w / 2;
        let tile_cnt = th * tw;
        let k_dim = ch * 4;
        let patch_rows = m * tile_cnt;
        ensure_len_f32(&mut self.patches, patch_rows * k_dim);
        ensure_len_f32(&mut self.conv_pre, patch_rows * out_ch);
        let arg_len = m * 4 * out_ch;
        if self.argmax.len() < arg_len {
            self.argmax.resize(arg_len, 0);
        }

        for s in 0..m {
            let g_base = s * SPATIAL_POOL_DIM + grid_offset;
            for ty in 0..th {
                let y0 = ty * 2;
                for tx in 0..tw {
                    let x0 = tx * 2;
                    let row_off = (s * tile_cnt + ty * tw + tx) * k_dim;
                    for c in 0..ch {
                        let ch_base = g_base + c * pos_cnt;
                        let dst = &mut self.patches[row_off + c * 4..row_off + (c + 1) * 4];
                        dst[0] = pools[ch_base + y0 * w + x0];
                        dst[1] = pools[ch_base + y0 * w + x0 + 1];
                        dst[2] = pools[ch_base + (y0 + 1) * w + x0];
                        dst[3] = pools[ch_base + (y0 + 1) * w + x0 + 1];
                    }
                }
            }
        }

        gemm_fwd_bias(
            &self.patches,
            patch_rows,
            k_dim,
            &layer.w,
            &layer.b,
            out_ch,
            &mut self.conv_pre,
        );

        let out_stride = 5 * out_ch;
        let inv_tiles = 1.0 / (tile_cnt as f32);
        let top_limit = (th + 1) / 2;
        let bot_start = th / 2;
        let left_limit = tw / 2;

        let simd_ch = out_ch & !7;
        for s in 0..m {
            let ob = s * out_stride;
            out_pool[ob..ob + 4 * out_ch].fill(f32::NEG_INFINITY);
            out_pool[ob + 4 * out_ch..ob + out_stride].fill(0.0);
            let mb = ob + 4 * out_ch;
            let mut act_row = [0.0_f32; 32];
            debug_assert!(out_ch <= 32);
            for ty in 0..th {
                let in_top = ty < top_limit;
                let in_bot = ty >= bot_start;
                for tx in 0..tw {
                    let t_idx = ty * tw + tx;
                    let cb = (s * tile_cnt + t_idx) * out_ch;
                    let mut o = 0;
                    while o < simd_ch {
                        let vx = f32x8::new(self.conv_pre[cb + o..cb + o + 8].try_into().unwrap());
                        let va = vx * sigmoid_x8(vx);
                        act_row[o..o + 8].copy_from_slice(&va.to_array());
                        let vm = f32x8::new(out_pool[mb + o..mb + o + 8].try_into().unwrap());
                        out_pool[mb + o..mb + o + 8].copy_from_slice(&(vm + va).to_array());
                        o += 8;
                    }
                    while o < out_ch {
                        let a = silu(self.conv_pre[cb + o]);
                        act_row[o] = a;
                        out_pool[mb + o] += a;
                        o += 1;
                    }
                    let in_regs = [in_top, in_bot, tx < left_limit, tx >= left_limit];
                    for (reg, &active) in in_regs.iter().enumerate() {
                        if active {
                            let qb = ob + reg * out_ch;
                            let ab = s * 4 * out_ch + reg * out_ch;
                            for o in 0..out_ch {
                                let a = act_row[o];
                                if a > out_pool[qb + o] {
                                    out_pool[qb + o] = a;
                                    self.argmax[ab + o] = t_idx as u16;
                                }
                            }
                        }
                    }
                }
            }
            for o in 0..out_ch {
                out_pool[mb + o] *= inv_tiles;
            }
        }
    }

    fn conv2x2_dir_pool_bwd(
        &mut self,
        ch: usize,
        h: usize,
        w: usize,
        out_ch: usize,
        m: usize,
        layer: &LinearLayer,
        d_out: &[f32],
        grad_w_and_b: &mut [f32],
    ) {
        let tile_cnt = (h / 2) * (w / 2);
        let k_dim = ch * 4;
        let patch_rows = m * tile_cnt;
        ensure_len_f32(&mut self.d_conv_act, patch_rows * out_ch);
        ensure_len_f32(&mut self.d_conv_pre, patch_rows * out_ch);

        let out_stride = 5 * out_ch;
        let inv_tiles = 1.0 / (tile_cnt as f32);
        for s in 0..m {
            let ob = s * out_stride;
            let mb = ob + 4 * out_ch;
            for t in 0..tile_cnt {
                let cb = (s * tile_cnt + t) * out_ch;
                for o in 0..out_ch {
                    self.d_conv_act[cb + o] = d_out[mb + o] * inv_tiles;
                }
            }
            for reg in 0..4 {
                let qb = ob + reg * out_ch;
                let ab = s * 4 * out_ch + reg * out_ch;
                for o in 0..out_ch {
                    let t_max = self.argmax[ab + o] as usize;
                    self.d_conv_act[(s * tile_cnt + t_max) * out_ch + o] += d_out[qb + o];
                }
            }
        }

        let total = patch_rows * out_ch;
        mul_silu_grad_slice(&self.d_conv_act[..total], &self.conv_pre[..total], &mut self.d_conv_pre[..total]);
        let wl = layer.w.len();
        let (gw, gb) = grad_w_and_b[..wl + layer.b.len()].split_at_mut(wl);
        gemm_bwd(
            &self.patches,
            &self.d_conv_pre,
            patch_rows,
            k_dim,
            &layer.w,
            out_ch,
            None,
            gw,
            gb,
        );
    }
}

#[derive(Default)]
struct EntityWorkspace {
    ent_in: Vec<f32>,
    ent_pre: Vec<f32>,
    ent_act: Vec<f32>,
    sample_idx: Vec<u32>,
    counts: Vec<u16>,
    argmax: Vec<u32>,
    n_act: usize,
    d_ent_act: Vec<f32>,
    d_ent_pre: Vec<f32>,
}

impl EntityWorkspace {
    fn forward(
        &mut self,
        scalars: &[f32],
        base: usize,
        max_k: usize,
        stride: usize,
        presence_col: usize,
        presence_thresh: f32,
        out_dim: usize,
        m: usize,
        layer: &LinearLayer,
        out_pool: &mut [f32],
    ) {
        self.ent_in.clear();
        self.sample_idx.clear();
        if self.counts.len() < m {
            self.counts.resize(m, 0);
        }
        self.counts[..m].fill(0);

        for s in 0..m {
            let s_row = &scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM];
            for k in 0..max_k {
                let b = base + k * stride;
                if s_row[b + presence_col].abs() > presence_thresh {
                    self.ent_in.extend_from_slice(&s_row[b..b + stride]);
                    self.sample_idx.push(s as u32);
                    self.counts[s] += 1;
                }
            }
        }
        let n_act = self.sample_idx.len();
        self.n_act = n_act;
        out_pool[..m * 2 * out_dim].fill(0.0);
        if n_act == 0 {
            return;
        }

        ensure_len_f32(&mut self.ent_pre, n_act * out_dim);
        ensure_len_f32(&mut self.ent_act, n_act * out_dim);
        let arg_len = m * out_dim;
        if self.argmax.len() < arg_len {
            self.argmax.resize(arg_len, 0);
        }
        gemm_fwd_bias(
            &self.ent_in,
            n_act,
            stride,
            &layer.w,
            &layer.b,
            out_dim,
            &mut self.ent_pre,
        );

        for s in 0..m {
            if self.counts[s] > 0 {
                let mb = s * 2 * out_dim;
                out_pool[mb..mb + out_dim].fill(f32::NEG_INFINITY);
            }
        }
        let simd_e = out_dim & !7;
        let mut act = [0.0_f32; 32];
        debug_assert!(out_dim <= 32);
        for i in 0..n_act {
            let s = self.sample_idx[i] as usize;
            let mb = s * 2 * out_dim;
            let sb = mb + out_dim;
            let eb = i * out_dim;
            let mut e = 0;
            while e < simd_e {
                let vx = f32x8::new(self.ent_pre[eb + e..eb + e + 8].try_into().unwrap());
                let va = vx * sigmoid_x8(vx);
                act[e..e + 8].copy_from_slice(&va.to_array());
                e += 8;
            }
            while e < out_dim {
                act[e] = silu(self.ent_pre[eb + e]);
                e += 1;
            }
            self.ent_act[eb..eb + out_dim].copy_from_slice(&act[..out_dim]);
            for e in 0..out_dim {
                let a = act[e];
                out_pool[sb + e] += a;
                if a > out_pool[mb + e] {
                    out_pool[mb + e] = a;
                    self.argmax[s * out_dim + e] = i as u32;
                }
            }
        }
        for s in 0..m {
            let c = self.counts[s];
            if c > 0 {
                let inv_c = 1.0 / (c as f32);
                let sb = s * 2 * out_dim + out_dim;
                for e in 0..out_dim {
                    out_pool[sb + e] *= inv_c;
                }
            }
        }
    }

    fn backward(
        &mut self,
        stride: usize,
        out_dim: usize,
        m: usize,
        layer: &LinearLayer,
        d_out: &[f32],
        d_ent_act_extra: Option<&[f32]>,
        grad_w_and_b: &mut [f32],
    ) {
        let n_act = self.n_act;
        if n_act == 0 {
            grad_w_and_b.fill(0.0);
            return;
        }
        ensure_len_f32(&mut self.d_ent_act, n_act * out_dim);
        ensure_len_f32(&mut self.d_ent_pre, n_act * out_dim);
        if let Some(extra) = d_ent_act_extra {
            self.d_ent_act[..n_act * out_dim].copy_from_slice(&extra[..n_act * out_dim]);
        } else {
            self.d_ent_act[..n_act * out_dim].fill(0.0);
        }

        for s in 0..m {
            if self.counts[s] > 0 {
                let mb = s * 2 * out_dim;
                for e in 0..out_dim {
                    let arg = self.argmax[s * out_dim + e] as usize;
                    self.d_ent_act[arg * out_dim + e] += d_out[mb + e];
                }
            }
        }
        for i in 0..n_act {
            let s = self.sample_idx[i] as usize;
            let inv_c = 1.0 / (self.counts[s] as f32);
            let sb = s * 2 * out_dim + out_dim;
            let eb = i * out_dim;
            for e in 0..out_dim {
                let da = self.d_ent_act[eb + e] + d_out[sb + e] * inv_c;
                self.d_ent_pre[eb + e] = da * silu_grad(self.ent_pre[eb + e]);
            }
        }
        let wl = layer.w.len();
        let (gw, gb) = grad_w_and_b[..wl + layer.b.len()].split_at_mut(wl);
        gemm_bwd(
            &self.ent_in,
            &self.d_ent_pre,
            n_act,
            stride,
            &layer.w,
            out_dim,
            None,
            gw,
            gb,
        );
    }
}

#[derive(Default)]
struct EncWorkspace {
    local_ws: ConvWorkspace,
    global_ws: ConvWorkspace,
    proj_ws: EntityWorkspace,
    field_ws: EntityWorkspace,
    opp_ws: EntityWorkspace,
    local_out: Vec<f32>,
    global_out: Vec<f32>,
    proj_out: Vec<f32>,
    field_out: Vec<f32>,
    opp_out: Vec<f32>,
    rune_state_pre: Vec<f32>,
    rune_state_out: Vec<f32>,
    attn_q_in: Vec<f32>,
    attn_q: Vec<f32>,
    proj_kv: Vec<f32>,
    field_kv: Vec<f32>,
    opp_kv: Vec<f32>,
    attn_alpha: Vec<f32>,
    attn_out: Vec<f32>,
    d_attn_out: Vec<f32>,
    d_attn_q: Vec<f32>,
    d_proj_kv: Vec<f32>,
    d_field_kv: Vec<f32>,
    d_opp_kv: Vec<f32>,
    d_proj_act_attn: Vec<f32>,
    d_field_act_attn: Vec<f32>,
    d_opp_act_attn: Vec<f32>,
    buf_pool_argmax: Vec<u8>,
    d_local: Vec<f32>,
    d_global: Vec<f32>,
    d_proj: Vec<f32>,
    d_field: Vec<f32>,
    d_opp: Vec<f32>,
    d_rune_state: Vec<f32>,
    d_rune_state_pre: Vec<f32>,
}

struct EncOffsets {
    local_conv: usize,
    global_conv: usize,
    proj_enc: usize,
    field_enc: usize,
    opp_enc: usize,
    buf_emb: usize,
    buf_pool_emb: usize,
    buf_pos_emb: usize,
    buf_res_emb: usize,
    buf_pool_res_emb: usize,
    buf_conv_w: usize,
    buf_conv_b: usize,
    rune_state_enc: usize,
    attn_q: usize,
    proj_kv: usize,
    field_kv: usize,
    opp_kv: usize,
    end: usize,
}

impl EncOffsets {
    fn new(enc: &StructuredEncoder, start: usize) -> Self {
        let mut c = start;
        let local_conv = c;
        c += enc.local_conv.w.len() + enc.local_conv.b.len();
        let global_conv = c;
        c += enc.global_conv.w.len() + enc.global_conv.b.len();
        let proj_enc = c;
        c += enc.proj_enc.w.len() + enc.proj_enc.b.len();
        let field_enc = c;
        c += enc.field_enc.w.len() + enc.field_enc.b.len();
        let opp_enc = c;
        c += enc.opp_enc.w.len() + enc.opp_enc.b.len();
        let buf_emb = c;
        c += enc.buf_emb.len();
        let buf_pool_emb = c;
        c += enc.buf_pool_emb.len();
        let buf_pos_emb = c;
        c += enc.buf_pos_emb.len();
        let buf_res_emb = c;
        c += enc.buf_res_emb.len();
        let buf_pool_res_emb = c;
        c += enc.buf_pool_res_emb.len();
        let buf_conv_w = c;
        c += enc.buf_conv_w.len();
        let buf_conv_b = c;
        c += enc.buf_conv_b.len();
        let rune_state_enc = c;
        c += enc.rune_state_enc.w.len() + enc.rune_state_enc.b.len();
        let attn_q = c;
        c += enc.attn_q.w.len() + enc.attn_q.b.len();
        let proj_kv = c;
        c += enc.proj_kv.w.len() + enc.proj_kv.b.len();
        let field_kv = c;
        c += enc.field_kv.w.len() + enc.field_kv.b.len();
        let opp_kv = c;
        c += enc.opp_kv.w.len() + enc.opp_kv.b.len();
        Self {
            local_conv,
            global_conv,
            proj_enc,
            field_enc,
            opp_enc,
            buf_emb,
            buf_pool_emb,
            buf_pos_emb,
            buf_res_emb,
            buf_pool_res_emb,
            buf_conv_w,
            buf_conv_b,
            rune_state_enc,
            attn_q,
            proj_kv,
            field_kv,
            opp_kv,
            end: c,
        }
    }
}

/// Shared structured Spatial Conv + DeepSets Entity + Compact 16-Slot Ordered Rune-Buffer encoder.
/// Eliminates flat 624->48 spatial collapse and permutation variance across Actor and Critic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredEncoder {
    pub local_conv: LinearLayer,  // 9*4 = 36 -> 16
    pub global_conv: LinearLayer, // 6*4 = 24 -> 8
    pub proj_enc: LinearLayer,    // 8 -> 16
    pub field_enc: LinearLayer,   // 7 -> 12
    pub opp_enc: LinearLayer,     // 40 -> 24
    pub buf_emb: Vec<f32>,        // 46 * 8 = 368 (last-4 non-empty tail embeddings)
    pub buf_pool_emb: Vec<f32>,   // 46 * 16 = 736 (global slot token embeddings for 16-slot Max+Mean pool)
    pub buf_pos_emb: Vec<f32>,    // 16 * 16 = 256 (positional enrichment across slots 0..16)
    pub buf_res_emb: Vec<f32>,      // 4 * 8 = 32 (1x..4x consecutive resonance tier emb for tail)
    pub buf_pool_res_emb: Vec<f32>, // 4 * 16 = 64 (1x..4x consecutive resonance tier emb for 16-slot pool)
    pub buf_conv_w: Vec<f32>,       // 3 * 16 = 48 (Exp 6: 1D causal depthwise conv kernel)
    pub buf_conv_b: Vec<f32>,       // 16 (Exp 6: 1D causal depthwise conv bias)
    pub rune_state_enc: LinearLayer, // 88 -> 32 (rotational CD + Arena-Draft ban state)
    pub attn_q: LinearLayer,         // 76 -> 32 (Self-Query from mage state + abyss sensors)
    pub proj_kv: LinearLayer,        // 16 -> 64 (K[32] || V[32] for active projectiles)
    pub field_kv: LinearLayer,       // 12 -> 64 (K[32] || V[32] for active field entities)
    pub opp_kv: LinearLayer,         // 24 -> 64 (K[32] || V[32] for active opponents)
}

impl StructuredEncoder {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        Self {
            local_conv: LinearLayer::new(LOCAL_CH * 4, LOCAL_CONV_OUT, 1.414, rng),
            global_conv: LinearLayer::new(GLOBAL_CH * 4, GLOBAL_CONV_OUT, 1.414, rng),
            proj_enc: LinearLayer::new(PROJ_STRIDE, PROJ_ENC_DIM, 1.414, rng),
            field_enc: LinearLayer::new(FIELD_ENT_STRIDE, FIELD_ENC_DIM, 1.414, rng),
            opp_enc: LinearLayer::new(OPP_STRIDE, OPP_ENC_DIM, 1.414, rng),
            buf_emb: init_buf_vec(RUNE_VOCAB_SIZE * BUF_TOKEN_DIM, rng),
            buf_pool_emb: init_buf_vec(RUNE_VOCAB_SIZE * BUF_POOL_DIM, rng),
            buf_pos_emb: init_buf_vec(RUNE_BUF_SLOTS * BUF_POOL_DIM, rng),
            buf_res_emb: vec![0.0_f32; BUF_RES_TIERS * BUF_TOKEN_DIM],
            buf_pool_res_emb: vec![0.0_f32; BUF_RES_TIERS * BUF_POOL_DIM],
            buf_conv_w: init_buf_vec(BUF_CONV_KERNEL * BUF_POOL_DIM, rng),
            buf_conv_b: vec![0.0_f32; BUF_POOL_DIM],
            rune_state_enc: LinearLayer::new(RUNE_STATE_DIM, RUNE_STATE_ENC_DIM, 1.0, rng),
            attn_q: LinearLayer::new(CORE_SCALAR_DIM, ATTN_DIM, 1.0, rng),
            proj_kv: LinearLayer::new(PROJ_ENC_DIM, 2 * ATTN_DIM, 1.0, rng),
            field_kv: LinearLayer::new(FIELD_ENC_DIM, 2 * ATTN_DIM, 1.0, rng),
            opp_kv: LinearLayer::new(OPP_ENC_DIM, 2 * ATTN_DIM, 1.0, rng),
        }
    }

    pub fn param_count(&self) -> usize {
        EncOffsets::new(self, 0).end
    }

    fn forward_batch(
        &self,
        pools: &[f32],
        scalars: &[f32],
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        privs_opt: Option<&[[f32; PRIV_CRITIC_DIM]]>,
        m: usize,
        ws: &mut EncWorkspace,
        out_fused: &mut [f32],
    ) {
        const L_DIM: usize = 5 * LOCAL_CONV_OUT; // 80
        const G_DIM: usize = 5 * GLOBAL_CONV_OUT; // 40
        const P_DIM: usize = 2 * PROJ_ENC_DIM; // 32
        const F_DIM: usize = 2 * FIELD_ENC_DIM; // 24
        const O_DIM: usize = 2 * OPP_ENC_DIM; // 48
        const G_OFF: usize = LOCAL_CH * LOCAL_POOL_POS; // 432

        ensure_len_f32(&mut ws.local_out, m * L_DIM);
        ensure_len_f32(&mut ws.global_out, m * G_DIM);
        ensure_len_f32(&mut ws.proj_out, m * P_DIM);
        ensure_len_f32(&mut ws.field_out, m * F_DIM);
        ensure_len_f32(&mut ws.opp_out, m * O_DIM);
        ensure_len_f32(&mut ws.rune_state_pre, m * RUNE_STATE_ENC_DIM);
        ensure_len_f32(&mut ws.rune_state_out, m * RUNE_STATE_ENC_DIM);
        let bpa_len = m * BUF_POOL_DIM;
        if ws.buf_pool_argmax.len() < bpa_len {
            ws.buf_pool_argmax.resize(bpa_len, u8::MAX);
        }

        ws.local_ws.conv2x2_dir_pool_fwd(
            pools,
            0,
            LOCAL_CH,
            LOCAL_POOL_H,
            LOCAL_POOL_W,
            LOCAL_CONV_OUT,
            m,
            &self.local_conv,
            &mut ws.local_out,
        );
        ws.global_ws.conv2x2_dir_pool_fwd(
            pools,
            G_OFF,
            GLOBAL_CH,
            GLOBAL_POOL_H,
            GLOBAL_POOL_W,
            GLOBAL_CONV_OUT,
            m,
            &self.global_conv,
            &mut ws.global_out,
        );
        ws.proj_ws.forward(
            scalars,
            PROJ_BASE,
            MAX_OBS_PROJ,
            PROJ_STRIDE,
            5,
            0.5,
            PROJ_ENC_DIM,
            m,
            &self.proj_enc,
            &mut ws.proj_out,
        );
        ws.field_ws.forward(
            scalars,
            FIELD_ENT_BASE,
            MAX_OBS_FIELD_ENT,
            FIELD_ENT_STRIDE,
            5,
            0.05,
            FIELD_ENC_DIM,
            m,
            &self.field_enc,
            &mut ws.field_out,
        );
        ws.opp_ws.forward(
            scalars,
            OPP_BASE,
            3,
            OPP_STRIDE,
            9,
            0.5,
            OPP_ENC_DIM,
            m,
            &self.opp_enc,
            &mut ws.opp_out,
        );
        gemm_fwd_bias(
            rune_states,
            m,
            RUNE_STATE_DIM,
            &self.rune_state_enc.w,
            &self.rune_state_enc.b,
            RUNE_STATE_ENC_DIM,
            &mut ws.rune_state_pre,
        );
        {
            let rn = m * RUNE_STATE_ENC_DIM;
            let simd = rn & !7;
            let mut i = 0;
            while i < simd {
                let vx = f32x8::new(ws.rune_state_pre[i..i + 8].try_into().unwrap());
                ws.rune_state_out[i..i + 8].copy_from_slice(&(vx * sigmoid_x8(vx)).to_array());
                i += 8;
            }
            while i < rn {
                ws.rune_state_out[i] = silu(ws.rune_state_pre[i]);
                i += 1;
            }
        }

        // 4-Head Relational Cross-Entity Attention over all active entities (proj + field + opp <= 21)
        ensure_len_f32(&mut ws.attn_q_in, m * CORE_SCALAR_DIM);
        for s in 0..m {
            let sc = &scalars[s * SCALAR_OBS_DIM..s * SCALAR_OBS_DIM + CORE_SCALAR_DIM];
            ws.attn_q_in[s * CORE_SCALAR_DIM..(s + 1) * CORE_SCALAR_DIM].copy_from_slice(sc);
        }
        ensure_len_f32(&mut ws.attn_q, m * ATTN_DIM);
        gemm_fwd_bias(
            &ws.attn_q_in,
            m,
            CORE_SCALAR_DIM,
            &self.attn_q.w,
            &self.attn_q.b,
            ATTN_DIM,
            &mut ws.attn_q,
        );
        let n_p = ws.proj_ws.n_act;
        let n_f = ws.field_ws.n_act;
        let n_o = ws.opp_ws.n_act;
        if n_p > 0 {
            ensure_len_f32(&mut ws.proj_kv, n_p * 2 * ATTN_DIM);
            gemm_fwd_bias(
                &ws.proj_ws.ent_act,
                n_p,
                PROJ_ENC_DIM,
                &self.proj_kv.w,
                &self.proj_kv.b,
                2 * ATTN_DIM,
                &mut ws.proj_kv,
            );
        }
        if n_f > 0 {
            ensure_len_f32(&mut ws.field_kv, n_f * 2 * ATTN_DIM);
            gemm_fwd_bias(
                &ws.field_ws.ent_act,
                n_f,
                FIELD_ENC_DIM,
                &self.field_kv.w,
                &self.field_kv.b,
                2 * ATTN_DIM,
                &mut ws.field_kv,
            );
        }
        if n_o > 0 {
            ensure_len_f32(&mut ws.opp_kv, n_o * 2 * ATTN_DIM);
            gemm_fwd_bias(
                &ws.opp_ws.ent_act,
                n_o,
                OPP_ENC_DIM,
                &self.opp_kv.w,
                &self.opp_kv.b,
                2 * ATTN_DIM,
                &mut ws.opp_kv,
            );
        }
        ensure_len_f32(&mut ws.attn_alpha, m * ATTN_HEADS * MAX_ATTN_ENT);
        ensure_len_f32(&mut ws.attn_out, m * ATTN_DIM);
        ws.attn_out[..m * ATTN_DIM].fill(0.0);
        let scale = 1.0_f32 / (ATTN_HEAD_DIM as f32).sqrt();
        let mut p_cur = 0usize;
        let mut f_cur = 0usize;
        let mut o_cur = 0usize;
        for s in 0..m {
            let pc = ws.proj_ws.counts[s] as usize;
            let fc = ws.field_ws.counts[s] as usize;
            let oc = ws.opp_ws.counts[s] as usize;
            let total_e = pc + fc + oc;
            if total_e > 0 {
                let q_base = s * ATTN_DIM;
                let out_base = s * ATTN_DIM;
                let a_sample_base = s * ATTN_HEADS * MAX_ATTN_ENT;
                let mut scores = [0.0_f32; MAX_ATTN_ENT];
                for h in 0..ATTN_HEADS {
                    let hd = h * ATTN_HEAD_DIM;
                    let qh = &ws.attn_q[q_base + hd..q_base + hd + ATTN_HEAD_DIM];
                    let mut max_sc = f32::NEG_INFINITY;
                    let mut e_idx = 0usize;
                    for i in 0..pc {
                        let kb = (p_cur + i) * 2 * ATTN_DIM + hd;
                        let mut dot = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM { dot += qh[d] * ws.proj_kv[kb + d]; }
                        let sc_v = dot * scale;
                        scores[e_idx] = sc_v;
                        if sc_v > max_sc { max_sc = sc_v; }
                        e_idx += 1;
                    }
                    for i in 0..fc {
                        let kb = (f_cur + i) * 2 * ATTN_DIM + hd;
                        let mut dot = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM { dot += qh[d] * ws.field_kv[kb + d]; }
                        let sc_v = dot * scale;
                        scores[e_idx] = sc_v;
                        if sc_v > max_sc { max_sc = sc_v; }
                        e_idx += 1;
                    }
                    for i in 0..oc {
                        let kb = (o_cur + i) * 2 * ATTN_DIM + hd;
                        let mut dot = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM { dot += qh[d] * ws.opp_kv[kb + d]; }
                        let sc_v = dot * scale;
                        scores[e_idx] = sc_v;
                        if sc_v > max_sc { max_sc = sc_v; }
                        e_idx += 1;
                    }
                    let ah_base = a_sample_base + h * MAX_ATTN_ENT;
                    let mut sum_exp = 0.0_f32;
                    for e in 0..total_e {
                        let ex = (scores[e] - max_sc).exp();
                        ws.attn_alpha[ah_base + e] = ex;
                        sum_exp += ex;
                    }
                    let inv_sum = 1.0 / sum_exp.max(1e-12);
                    for e in 0..total_e {
                        ws.attn_alpha[ah_base + e] *= inv_sum;
                    }
                    let out_h = &mut ws.attn_out[out_base + hd..out_base + hd + ATTN_HEAD_DIM];
                    let mut e_idx = 0usize;
                    for i in 0..pc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (p_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM { out_h[d] += al * ws.proj_kv[vb + d]; }
                        e_idx += 1;
                    }
                    for i in 0..fc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (f_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM { out_h[d] += al * ws.field_kv[vb + d]; }
                        e_idx += 1;
                    }
                    for i in 0..oc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (o_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM { out_h[d] += al * ws.opp_kv[vb + d]; }
                        e_idx += 1;
                    }
                }
            }
            p_cur += pc;
            f_cur += fc;
            o_cur += oc;
        }

        let stride = if privs_opt.is_some() {
            CRITIC_FUSED_IN_DIM
        } else {
            FUSED_IN_DIM
        };
        for s in 0..m {
            let dst = &mut out_fused[s * stride..(s + 1) * stride];
            let sc = &scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM];
            let mut off = 0usize;
            dst[off..off + CORE_SCALAR_DIM].copy_from_slice(&sc[..CORE_SCALAR_DIM]);
            off += CORE_SCALAR_DIM;
            dst[off..off + TARGET0_RAW_DIM]
                .copy_from_slice(&sc[OPP_BASE..OPP_BASE + TARGET0_RAW_DIM]);
            off += TARGET0_RAW_DIM;
            dst[off..off + L_DIM].copy_from_slice(&ws.local_out[s * L_DIM..(s + 1) * L_DIM]);
            off += L_DIM;
            dst[off..off + G_DIM].copy_from_slice(&ws.global_out[s * G_DIM..(s + 1) * G_DIM]);
            off += G_DIM;
            dst[off..off + P_DIM].copy_from_slice(&ws.proj_out[s * P_DIM..(s + 1) * P_DIM]);
            off += P_DIM;
            dst[off..off + F_DIM].copy_from_slice(&ws.field_out[s * F_DIM..(s + 1) * F_DIM]);
            off += F_DIM;
            dst[off..off + O_DIM].copy_from_slice(&ws.opp_out[s * O_DIM..(s + 1) * O_DIM]);
            off += O_DIM;
            encode_buf_tokens(
                &self.buf_emb,
                &self.buf_pool_emb,
                &self.buf_pos_emb,
                &self.buf_res_emb,
                &self.buf_pool_res_emb,
                &self.buf_conv_w,
                &self.buf_conv_b,
                &rune_bufs[s],
                &mut ws.buf_pool_argmax[s * BUF_POOL_DIM..(s + 1) * BUF_POOL_DIM],
                &mut dst[off..off + BUF_EMBED_DIM],
            );
            off += BUF_EMBED_DIM;
            dst[off..off + RUNE_STATE_ENC_DIM]
                .copy_from_slice(&ws.rune_state_out[s * RUNE_STATE_ENC_DIM..(s + 1) * RUNE_STATE_ENC_DIM]);
            off += RUNE_STATE_ENC_DIM;
            dst[off..off + ATTN_DIM]
                .copy_from_slice(&ws.attn_out[s * ATTN_DIM..(s + 1) * ATTN_DIM]);
            off += ATTN_DIM;
            debug_assert_eq!(off, FUSED_IN_DIM);
            if let Some(privs) = privs_opt {
                dst[FUSED_IN_DIM..CRITIC_FUSED_IN_DIM].copy_from_slice(&privs[s]);
            }
        }
    }

    fn backward_batch(
        &self,
        d_fused: &[f32],
        stride: usize,
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        m: usize,
        ws: &mut EncWorkspace,
        offs: &EncOffsets,
        grads: &mut [f32],
    ) {
        const L_DIM: usize = 5 * LOCAL_CONV_OUT;
        const G_DIM: usize = 5 * GLOBAL_CONV_OUT;
        const P_DIM: usize = 2 * PROJ_ENC_DIM;
        const F_DIM: usize = 2 * FIELD_ENC_DIM;
        const O_DIM: usize = 2 * OPP_ENC_DIM;

        ensure_len_f32(&mut ws.d_local, m * L_DIM);
        ensure_len_f32(&mut ws.d_global, m * G_DIM);
        ensure_len_f32(&mut ws.d_proj, m * P_DIM);
        ensure_len_f32(&mut ws.d_field, m * F_DIM);
        ensure_len_f32(&mut ws.d_opp, m * O_DIM);
        ensure_len_f32(&mut ws.d_rune_state, m * RUNE_STATE_ENC_DIM);
        ensure_len_f32(&mut ws.d_rune_state_pre, m * RUNE_STATE_ENC_DIM);
        ensure_len_f32(&mut ws.d_attn_out, m * ATTN_DIM);

        let buf_emb_len = self.buf_emb.len();
        let buf_pool_len = self.buf_pool_emb.len();
        let buf_pos_len = self.buf_pos_emb.len();
        let buf_res_len = self.buf_res_emb.len();
        let buf_pool_res_len = self.buf_pool_res_emb.len();
        let buf_conv_w_len = self.buf_conv_w.len();
        let (buf_grad_slice, rest1) = grads[offs.buf_emb..offs.rune_state_enc].split_at_mut(buf_emb_len);
        let (buf_pool_grad, rest2) = rest1.split_at_mut(buf_pool_len);
        let (buf_pos_grad, rest3) = rest2.split_at_mut(buf_pos_len);
        let (buf_res_grad, rest4) = rest3.split_at_mut(buf_res_len);
        let (buf_pool_res_grad, rest5) = rest4.split_at_mut(buf_pool_res_len);
        let (buf_conv_w_grad, buf_conv_b_grad) = rest5.split_at_mut(buf_conv_w_len);
        let _ = (
            offs.buf_pool_emb,
            offs.buf_pos_emb,
            offs.buf_res_emb,
            offs.buf_pool_res_emb,
            offs.buf_conv_w,
            offs.buf_conv_b,
        );
        for s in 0..m {
            let src = &d_fused[s * stride..(s + 1) * stride];
            let mut off = CORE_SCALAR_DIM + TARGET0_RAW_DIM;
            ws.d_local[s * L_DIM..(s + 1) * L_DIM].copy_from_slice(&src[off..off + L_DIM]);
            off += L_DIM;
            ws.d_global[s * G_DIM..(s + 1) * G_DIM].copy_from_slice(&src[off..off + G_DIM]);
            off += G_DIM;
            ws.d_proj[s * P_DIM..(s + 1) * P_DIM].copy_from_slice(&src[off..off + P_DIM]);
            off += P_DIM;
            ws.d_field[s * F_DIM..(s + 1) * F_DIM].copy_from_slice(&src[off..off + F_DIM]);
            off += F_DIM;
            ws.d_opp[s * O_DIM..(s + 1) * O_DIM].copy_from_slice(&src[off..off + O_DIM]);
            off += O_DIM;
            bwd_buf_tokens(
                &src[off..off + BUF_EMBED_DIM],
                &rune_bufs[s],
                &ws.buf_pool_argmax[s * BUF_POOL_DIM..(s + 1) * BUF_POOL_DIM],
                &self.buf_pool_emb,
                &self.buf_pos_emb,
                &self.buf_pool_res_emb,
                &self.buf_conv_w,
                &self.buf_conv_b,
                buf_grad_slice,
                buf_pool_grad,
                buf_pos_grad,
                buf_res_grad,
                buf_pool_res_grad,
                buf_conv_w_grad,
                buf_conv_b_grad,
            );
            off += BUF_EMBED_DIM;
            ws.d_rune_state[s * RUNE_STATE_ENC_DIM..(s + 1) * RUNE_STATE_ENC_DIM]
                .copy_from_slice(&src[off..off + RUNE_STATE_ENC_DIM]);
            off += RUNE_STATE_ENC_DIM;
            ws.d_attn_out[s * ATTN_DIM..(s + 1) * ATTN_DIM]
                .copy_from_slice(&src[off..off + ATTN_DIM]);
        }
        mul_silu_grad_slice(
            &ws.d_rune_state[..m * RUNE_STATE_ENC_DIM],
            &ws.rune_state_pre[..m * RUNE_STATE_ENC_DIM],
            &mut ws.d_rune_state_pre[..m * RUNE_STATE_ENC_DIM],
        );
        {
            let wl = self.rune_state_enc.w.len();
            let (gw, gb) = grads[offs.rune_state_enc..offs.attn_q].split_at_mut(wl);
            gemm_bwd_accum(
                rune_states,
                &ws.d_rune_state_pre,
                m,
                RUNE_STATE_DIM,
                &self.rune_state_enc.w,
                RUNE_STATE_ENC_DIM,
                None,
                gw,
                gb,
            );
        }

        ws.local_ws.conv2x2_dir_pool_bwd(
            LOCAL_CH,
            LOCAL_POOL_H,
            LOCAL_POOL_W,
            LOCAL_CONV_OUT,
            m,
            &self.local_conv,
            &ws.d_local,
            &mut grads[offs.local_conv..offs.global_conv],
        );
        ws.global_ws.conv2x2_dir_pool_bwd(
            GLOBAL_CH,
            GLOBAL_POOL_H,
            GLOBAL_POOL_W,
            GLOBAL_CONV_OUT,
            m,
            &self.global_conv,
            &ws.d_global,
            &mut grads[offs.global_conv..offs.proj_enc],
        );
        // Backward through 4-Head Cross-Entity Attention
        let n_p = ws.proj_ws.n_act;
        let n_f = ws.field_ws.n_act;
        let n_o = ws.opp_ws.n_act;
        ensure_len_f32(&mut ws.d_attn_q, m * ATTN_DIM);
        ws.d_attn_q[..m * ATTN_DIM].fill(0.0);
        if n_p > 0 {
            ensure_len_f32(&mut ws.d_proj_kv, n_p * 2 * ATTN_DIM);
            ws.d_proj_kv[..n_p * 2 * ATTN_DIM].fill(0.0);
            ensure_len_f32(&mut ws.d_proj_act_attn, n_p * PROJ_ENC_DIM);
        }
        if n_f > 0 {
            ensure_len_f32(&mut ws.d_field_kv, n_f * 2 * ATTN_DIM);
            ws.d_field_kv[..n_f * 2 * ATTN_DIM].fill(0.0);
            ensure_len_f32(&mut ws.d_field_act_attn, n_f * FIELD_ENC_DIM);
        }
        if n_o > 0 {
            ensure_len_f32(&mut ws.d_opp_kv, n_o * 2 * ATTN_DIM);
            ws.d_opp_kv[..n_o * 2 * ATTN_DIM].fill(0.0);
            ensure_len_f32(&mut ws.d_opp_act_attn, n_o * OPP_ENC_DIM);
        }
        let scale = 1.0_f32 / (ATTN_HEAD_DIM as f32).sqrt();
        let mut p_cur = 0usize;
        let mut f_cur = 0usize;
        let mut o_cur = 0usize;
        for s in 0..m {
            let pc = ws.proj_ws.counts[s] as usize;
            let fc = ws.field_ws.counts[s] as usize;
            let oc = ws.opp_ws.counts[s] as usize;
            let total_e = pc + fc + oc;
            if total_e > 0 {
                let q_base = s * ATTN_DIM;
                let a_sample_base = s * ATTN_HEADS * MAX_ATTN_ENT;
                let mut d_al = [0.0_f32; MAX_ATTN_ENT];
                for h in 0..ATTN_HEADS {
                    let hd = h * ATTN_HEAD_DIM;
                    let ah_base = a_sample_base + h * MAX_ATTN_ENT;
                    let dout_h = &ws.d_attn_out[q_base + hd..q_base + hd + ATTN_HEAD_DIM];
                    let mut dot_ad = 0.0_f32;
                    let mut e_idx = 0usize;
                    for i in 0..pc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (p_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        let mut da = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM {
                            da += dout_h[d] * ws.proj_kv[vb + d];
                            ws.d_proj_kv[vb + d] += al * dout_h[d];
                        }
                        d_al[e_idx] = da;
                        dot_ad += al * da;
                        e_idx += 1;
                    }
                    for i in 0..fc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (f_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        let mut da = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM {
                            da += dout_h[d] * ws.field_kv[vb + d];
                            ws.d_field_kv[vb + d] += al * dout_h[d];
                        }
                        d_al[e_idx] = da;
                        dot_ad += al * da;
                        e_idx += 1;
                    }
                    for i in 0..oc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let vb = (o_cur + i) * 2 * ATTN_DIM + ATTN_DIM + hd;
                        let mut da = 0.0_f32;
                        for d in 0..ATTN_HEAD_DIM {
                            da += dout_h[d] * ws.opp_kv[vb + d];
                            ws.d_opp_kv[vb + d] += al * dout_h[d];
                        }
                        d_al[e_idx] = da;
                        dot_ad += al * da;
                        e_idx += 1;
                    }
                    let mut e_idx = 0usize;
                    for i in 0..pc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let ds = al * (d_al[e_idx] - dot_ad) * scale;
                        let kb = (p_cur + i) * 2 * ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM {
                            ws.d_attn_q[q_base + hd + d] += ds * ws.proj_kv[kb + d];
                            ws.d_proj_kv[kb + d] += ds * ws.attn_q[q_base + hd + d];
                        }
                        e_idx += 1;
                    }
                    for i in 0..fc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let ds = al * (d_al[e_idx] - dot_ad) * scale;
                        let kb = (f_cur + i) * 2 * ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM {
                            ws.d_attn_q[q_base + hd + d] += ds * ws.field_kv[kb + d];
                            ws.d_field_kv[kb + d] += ds * ws.attn_q[q_base + hd + d];
                        }
                        e_idx += 1;
                    }
                    for i in 0..oc {
                        let al = ws.attn_alpha[ah_base + e_idx];
                        let ds = al * (d_al[e_idx] - dot_ad) * scale;
                        let kb = (o_cur + i) * 2 * ATTN_DIM + hd;
                        for d in 0..ATTN_HEAD_DIM {
                            ws.d_attn_q[q_base + hd + d] += ds * ws.opp_kv[kb + d];
                            ws.d_opp_kv[kb + d] += ds * ws.attn_q[q_base + hd + d];
                        }
                        e_idx += 1;
                    }
                }
            }
            p_cur += pc;
            f_cur += fc;
            o_cur += oc;
        }
        {
            let wl = self.attn_q.w.len();
            let (gw, gb) = grads[offs.attn_q..offs.proj_kv].split_at_mut(wl);
            gemm_bwd_accum(
                &ws.attn_q_in,
                &ws.d_attn_q,
                m,
                CORE_SCALAR_DIM,
                &self.attn_q.w,
                ATTN_DIM,
                None,
                gw,
                gb,
            );
        }
        if n_p > 0 {
            let wl = self.proj_kv.w.len();
            let (gw, gb) = grads[offs.proj_kv..offs.field_kv].split_at_mut(wl);
            gemm_bwd_accum(
                &ws.proj_ws.ent_act,
                &ws.d_proj_kv,
                n_p,
                PROJ_ENC_DIM,
                &self.proj_kv.w,
                2 * ATTN_DIM,
                Some((&mut ws.d_proj_act_attn, Accum::Replace)),
                gw,
                gb,
            );
        }
        if n_f > 0 {
            let wl = self.field_kv.w.len();
            let (gw, gb) = grads[offs.field_kv..offs.opp_kv].split_at_mut(wl);
            gemm_bwd_accum(
                &ws.field_ws.ent_act,
                &ws.d_field_kv,
                n_f,
                FIELD_ENC_DIM,
                &self.field_kv.w,
                2 * ATTN_DIM,
                Some((&mut ws.d_field_act_attn, Accum::Replace)),
                gw,
                gb,
            );
        }
        if n_o > 0 {
            let wl = self.opp_kv.w.len();
            let (gw, gb) = grads[offs.opp_kv..offs.end].split_at_mut(wl);
            gemm_bwd_accum(
                &ws.opp_ws.ent_act,
                &ws.d_opp_kv,
                n_o,
                OPP_ENC_DIM,
                &self.opp_kv.w,
                2 * ATTN_DIM,
                Some((&mut ws.d_opp_act_attn, Accum::Replace)),
                gw,
                gb,
            );
        }

        ws.proj_ws.backward(
            PROJ_STRIDE,
            PROJ_ENC_DIM,
            m,
            &self.proj_enc,
            &ws.d_proj,
            if n_p > 0 { Some(&ws.d_proj_act_attn) } else { None },
            &mut grads[offs.proj_enc..offs.field_enc],
        );
        ws.field_ws.backward(
            FIELD_ENT_STRIDE,
            FIELD_ENC_DIM,
            m,
            &self.field_enc,
            &ws.d_field,
            if n_f > 0 { Some(&ws.d_field_act_attn) } else { None },
            &mut grads[offs.field_enc..offs.opp_enc],
        );
        ws.opp_ws.backward(
            OPP_STRIDE,
            OPP_ENC_DIM,
            m,
            &self.opp_enc,
            &ws.d_opp,
            if n_o > 0 { Some(&ws.d_opp_act_attn) } else { None },
            &mut grads[offs.opp_enc..offs.buf_emb],
        );
    }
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
/// Removes `h_{t-1}` matrix dependencies from the gates -> 2 weight matrices (`w_z`, `w_n`),
/// enabling batched GEMM forward and fast truncated BPTT across stacked layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinGruCell {
    pub w_z: LinearLayer, // dim -> dim
    pub w_n: LinearLayer, // dim -> dim
}

impl MinGruCell {
    pub fn new_dim<R: Rng>(dim: usize, rng: &mut R) -> Self {
        Self {
            w_z: LinearLayer::new(dim, dim, 0.9, rng),
            w_n: LinearLayer::new(dim, dim, 1.0, rng),
        }
    }

    pub fn new<R: Rng>(rng: &mut R) -> Self {
        Self::new_dim(ACTOR_GRU_DIM, rng)
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.w_z.w.len() + self.w_z.b.len() + self.w_n.w.len() + self.w_n.b.len()
    }
}

struct MinGruBatchWorkspace {
    wz: Vec<f32>,
    wn: Vec<f32>,
    h_prev: Vec<f32>,
    z_buf: Vec<f32>,
    n_buf: Vec<f32>,
    d_n_pre: Vec<f32>,
    d_z_pre: Vec<f32>,
    dh_carry: Vec<f32>,
}

impl Default for MinGruBatchWorkspace {
    fn default() -> Self {
        Self {
            wz: Vec::new(),
            wn: Vec::new(),
            h_prev: Vec::new(),
            z_buf: Vec::new(),
            n_buf: Vec::new(),
            d_n_pre: Vec::new(),
            d_z_pre: Vec::new(),
            dh_carry: Vec::new(),
        }
    }
}

#[inline]
fn ensure_len_f32(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
    }
}

impl MinGruBatchWorkspace {
    fn forward_residual(
        &mut self,
        cell: &MinGruCell,
        dim: usize,
        x_in: &[f32],
        x_res: &[f32],
        init_h_prev: &[f32],
        seq_cont: Option<&[bool]>,
        m: usize,
        out_h_new: &mut [f32],
        out_res_stream: &mut [f32],
    ) {
        ensure_len_f32(&mut self.wz, m * dim);
        ensure_len_f32(&mut self.wn, m * dim);
        ensure_len_f32(&mut self.h_prev, m * dim);
        ensure_len_f32(&mut self.z_buf, m * dim);
        ensure_len_f32(&mut self.n_buf, m * dim);

        gemm_fwd_bias(x_in, m, dim, &cell.w_z.w, &cell.w_z.b, dim, &mut self.wz);
        gemm_fwd_bias(x_in, m, dim, &cell.w_n.w, &cell.w_n.b, dim, &mut self.wn);

        let one = f32x8::ONE;
        let simd = dim & !7;
        for s in 0..m {
            let off = s * dim;
            let carry = seq_cont.map(|c| c[s]).unwrap_or(false) && s > 0;
            if carry {
                let prev_off = (s - 1) * dim;
                self.h_prev[off..off + dim].copy_from_slice(&out_h_new[prev_off..prev_off + dim]);
            } else {
                self.h_prev[off..off + dim].copy_from_slice(&init_h_prev[off..off + dim]);
            }
            let mut i = 0;
            while i < simd {
                let vz = sigmoid_x8(f32x8::new(self.wz[off + i..off + i + 8].try_into().unwrap()));
                let vn = fast_tanh_x8(f32x8::new(self.wn[off + i..off + i + 8].try_into().unwrap()));
                let vhp = f32x8::new(self.h_prev[off + i..off + i + 8].try_into().unwrap());
                let vxr = f32x8::new(x_res[off + i..off + i + 8].try_into().unwrap());
                let vhn = (one - vz).mul_add(vhp, vz * vn);
                self.z_buf[off + i..off + i + 8].copy_from_slice(&vz.to_array());
                self.n_buf[off + i..off + i + 8].copy_from_slice(&vn.to_array());
                out_h_new[off + i..off + i + 8].copy_from_slice(&vhn.to_array());
                out_res_stream[off + i..off + i + 8].copy_from_slice(&(vxr + vhn).to_array());
                i += 8;
            }
            while i < dim {
                let zv = sigmoid(self.wz[off + i]);
                let nv = fast_tanh(self.wn[off + i]);
                let hn = (1.0 - zv) * self.h_prev[off + i] + zv * nv;
                self.z_buf[off + i] = zv;
                self.n_buf[off + i] = nv;
                out_h_new[off + i] = hn;
                out_res_stream[off + i] = x_res[off + i] + hn;
                i += 1;
            }
        }
    }

    fn backward_residual(
        &mut self,
        cell: &MinGruCell,
        dim: usize,
        x_in: &[f32],
        d_res_stream: &[f32],
        bptt_reset: Option<&[bool]>,
        m: usize,
        d_x_in: &mut [f32],
        gw_z: &mut [f32],
        gb_z: &mut [f32],
        gw_n: &mut [f32],
        gb_n: &mut [f32],
    ) {
        ensure_len_f32(&mut self.d_n_pre, m * dim);
        ensure_len_f32(&mut self.d_z_pre, m * dim);
        self.dh_carry.resize(dim, 0.0);
        self.dh_carry.fill(0.0);
        let dh_carry = &mut self.dh_carry[..dim];
        let mut bptt_len = 0usize;
        let one = f32x8::ONE;
        let simd = dim & !7;

        for s in (0..m).rev() {
            let off = s * dim;
            let reset = bptt_reset.map(|r| r[s]).unwrap_or(true) || bptt_len >= TBPTT_HORIZON;
            if reset {
                dh_carry.fill(0.0);
                bptt_len = 0;
            }
            let mut i = 0;
            while i < simd {
                let vdr = f32x8::new(d_res_stream[off + i..off + i + 8].try_into().unwrap());
                let vdc = f32x8::new(dh_carry[i..i + 8].try_into().unwrap());
                let vdh = vdr + vdc;
                let vz = f32x8::new(self.z_buf[off + i..off + i + 8].try_into().unwrap());
                let vn = f32x8::new(self.n_buf[off + i..off + i + 8].try_into().unwrap());
                let vhp = f32x8::new(self.h_prev[off + i..off + i + 8].try_into().unwrap());
                let one_m_z = one - vz;
                let vdn = vdh * vz * (one - vn * vn);
                let vdz = vdh * (vn - vhp) * vz * one_m_z;
                let vdc_n = vdh * one_m_z;
                self.d_n_pre[off + i..off + i + 8].copy_from_slice(&vdn.to_array());
                self.d_z_pre[off + i..off + i + 8].copy_from_slice(&vdz.to_array());
                dh_carry[i..i + 8].copy_from_slice(&vdc_n.to_array());
                i += 8;
            }
            while i < dim {
                let dh = d_res_stream[off + i] + dh_carry[i];
                let zv = self.z_buf[off + i];
                let nv = self.n_buf[off + i];
                self.d_n_pre[off + i] = dh * zv * (1.0 - nv * nv);
                self.d_z_pre[off + i] = dh * (nv - self.h_prev[off + i]) * zv * (1.0 - zv);
                dh_carry[i] = dh * (1.0 - zv);
                i += 1;
            }
            bptt_len += 1;
        }
        gemm_bwd_accum(
            x_in,
            &self.d_n_pre,
            m,
            dim,
            &cell.w_n.w,
            dim,
            Some((d_x_in, Accum::Replace)),
            gw_n,
            gb_n,
        );
        gemm_bwd_accum(
            x_in,
            &self.d_z_pre,
            m,
            dim,
            &cell.w_z.w,
            dim,
            Some((d_x_in, Accum::Add)),
            gw_z,
            gb_z,
        );
    }
}

/// Separate Critic trunk (StructuredEncoder -> Fused MLP -> minGRU(128) -> HL-Gauss Value(31))
/// so Value Loss gradients never destabilize Actor aim or rune features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticNet {
    pub enc: StructuredEncoder,
    pub fc_fused: LinearLayer,   // CRITIC_FUSED_IN_DIM -> 128
    pub gru: MinGruCell,         // 128 -> 128
    pub res_fc1: LinearLayer,    // 128 -> 192 (Exp 8: SimBa Pre-RMSNorm Residual FFN)
    pub res_fc2: LinearLayer,    // 192 -> 128
    pub head_value: LinearLayer, // 128 -> 31
    #[serde(skip)]
    pub adam_m: Vec<f32>,
    #[serde(skip)]
    pub adam_v: Vec<f32>,
    #[serde(skip)]
    pub adam_t: u32,
}

struct CriticOffsets {
    enc: EncOffsets,
    fc_fused: usize,
    gru_wz: usize,
    gru_wn: usize,
    res_fc1: usize,
    res_fc2: usize,
    head_value: usize,
    total: usize,
}

impl CriticOffsets {
    fn new(c: &CriticNet) -> Self {
        let enc = EncOffsets::new(&c.enc, 0);
        let mut p = enc.end;
        let fc_fused = p;
        p += c.fc_fused.w.len() + c.fc_fused.b.len();
        let gru_wz = p;
        p += c.gru.w_z.w.len() + c.gru.w_z.b.len();
        let gru_wn = p;
        p += c.gru.w_n.w.len() + c.gru.w_n.b.len();
        let res_fc1 = p;
        p += c.res_fc1.w.len() + c.res_fc1.b.len();
        let res_fc2 = p;
        p += c.res_fc2.w.len() + c.res_fc2.b.len();
        let head_value = p;
        p += c.head_value.w.len() + c.head_value.b.len();
        Self {
            enc,
            fc_fused,
            gru_wz,
            gru_wn,
            res_fc1,
            res_fc2,
            head_value,
            total: p,
        }
    }
}

#[derive(Default)]
struct CriticWorkspace {
    enc_ws: EncWorkspace,
    gru_ws: MinGruBatchWorkspace,
    fused: Vec<f32>,
    mlp_pre: Vec<f32>,
    mlp_norm: Vec<f32>,
    mlp_rms: Vec<f32>,
    mlp_out: Vec<f32>,
    h_prev: Vec<f32>,
    h_new: Vec<f32>,
    feat_gru: Vec<f32>,
    res_norm: Vec<f32>,
    res_rms: Vec<f32>,
    res_h_pre: Vec<f32>,
    res_h: Vec<f32>,
    res_delta: Vec<f32>,
    feat: Vec<f32>,
    val_raw: Vec<f32>,
    d_val: Vec<f32>,
    d_feat: Vec<f32>,
    d_res_h: Vec<f32>,
    d_res_h_pre: Vec<f32>,
    d_res_norm: Vec<f32>,
    d_feat_gru: Vec<f32>,
    d_mlp: Vec<f32>,
    d_mlp_norm: Vec<f32>,
    d_mlp_pre: Vec<f32>,
    d_fused: Vec<f32>,
}

impl CriticWorkspace {
    fn forward_batch(
        &mut self,
        critic: &CriticNet,
        pools: &[f32],
        scalars: &[f32],
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        privs: &[[f32; PRIV_CRITIC_DIM]],
        h_prevs: &[f32], // [m * CRITIC_DIM_V2]
        seq_cont: Option<&[bool]>,
        m: usize,
    ) {
        ensure_len_f32(&mut self.fused, m * CRITIC_FUSED_IN_DIM);
        ensure_len_f32(&mut self.mlp_pre, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.mlp_norm, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.mlp_rms, m);
        ensure_len_f32(&mut self.mlp_out, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.h_prev, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.h_new, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.feat_gru, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.res_norm, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.res_rms, m);
        ensure_len_f32(&mut self.res_h_pre, m * CRITIC_RES_DIM);
        ensure_len_f32(&mut self.res_h, m * CRITIC_RES_DIM);
        ensure_len_f32(&mut self.res_delta, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.feat, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.val_raw, m * N_VALUE_BINS);

        critic.enc.forward_batch(
            pools,
            scalars,
            rune_bufs,
            rune_states,
            Some(privs),
            m,
            &mut self.enc_ws,
            &mut self.fused,
        );
        gemm_fwd_bias(
            &self.fused,
            m,
            CRITIC_FUSED_IN_DIM,
            &critic.fc_fused.w,
            &critic.fc_fused.b,
            CRITIC_DIM_V2,
            &mut self.mlp_pre,
        );
        for s in 0..m {
            let off = s * CRITIC_DIM_V2;
            let (inv_r, _) = rms_norm_silu_copy(
                &self.mlp_pre[off..off + CRITIC_DIM_V2],
                &mut self.mlp_norm[off..off + CRITIC_DIM_V2],
                &mut self.mlp_out[off..off + CRITIC_DIM_V2],
            );
            self.mlp_rms[s] = inv_r;
        }
        self.h_prev[..m * CRITIC_DIM_V2].copy_from_slice(&h_prevs[..m * CRITIC_DIM_V2]);
        self.gru_ws.forward_residual(
            &critic.gru,
            CRITIC_DIM_V2,
            &self.mlp_out,
            &self.mlp_out,
            &self.h_prev,
            seq_cont,
            m,
            &mut self.h_new,
            &mut self.feat_gru,
        );
        for s in 0..m {
            let off = s * CRITIC_DIM_V2;
            self.res_rms[s] = rms_norm_copy(
                &self.feat_gru[off..off + CRITIC_DIM_V2],
                &mut self.res_norm[off..off + CRITIC_DIM_V2],
            );
        }
        gemm_fwd_bias(
            &self.res_norm,
            m,
            CRITIC_DIM_V2,
            &critic.res_fc1.w,
            &critic.res_fc1.b,
            CRITIC_RES_DIM,
            &mut self.res_h_pre,
        );
        for i in 0..m * CRITIC_RES_DIM {
            self.res_h[i] = silu(self.res_h_pre[i]);
        }
        gemm_fwd_bias(
            &self.res_h,
            m,
            CRITIC_RES_DIM,
            &critic.res_fc2.w,
            &critic.res_fc2.b,
            CRITIC_DIM_V2,
            &mut self.res_delta,
        );
        for i in 0..m * CRITIC_DIM_V2 {
            self.feat[i] = self.feat_gru[i] + self.res_delta[i];
        }
        gemm_fwd_bias(
            &self.feat,
            m,
            CRITIC_DIM_V2,
            &critic.head_value.w,
            &critic.head_value.b,
            N_VALUE_BINS,
            &mut self.val_raw,
        );
    }

    fn backward_batch(
        &mut self,
        critic: &CriticNet,
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        bptt_reset: Option<&[bool]>,
        m: usize,
        offs: &CriticOffsets,
        grads: &mut [f32],
    ) {
        ensure_len_f32(&mut self.d_feat, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_res_h, m * CRITIC_RES_DIM);
        ensure_len_f32(&mut self.d_res_h_pre, m * CRITIC_RES_DIM);
        ensure_len_f32(&mut self.d_res_norm, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_feat_gru, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_mlp, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_mlp_norm, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_mlp_pre, m * CRITIC_DIM_V2);
        ensure_len_f32(&mut self.d_fused, m * CRITIC_FUSED_IN_DIM);

        {
            let wl = critic.head_value.w.len();
            let (gw, gb) = grads[offs.head_value..offs.total].split_at_mut(wl);
            gemm_bwd_accum(
                &self.feat,
                &self.d_val,
                m,
                CRITIC_DIM_V2,
                &critic.head_value.w,
                N_VALUE_BINS,
                Some((&mut self.d_feat, Accum::Replace)),
                gw,
                gb,
            );
        }
        {
            let wl = critic.res_fc2.w.len();
            let (gw, gb) = grads[offs.res_fc2..offs.head_value].split_at_mut(wl);
            gemm_bwd_accum(
                &self.res_h,
                &self.d_feat,
                m,
                CRITIC_RES_DIM,
                &critic.res_fc2.w,
                CRITIC_DIM_V2,
                Some((&mut self.d_res_h, Accum::Replace)),
                gw,
                gb,
            );
        }
        mul_silu_grad_slice(
            &self.d_res_h[..m * CRITIC_RES_DIM],
            &self.res_h_pre[..m * CRITIC_RES_DIM],
            &mut self.d_res_h_pre[..m * CRITIC_RES_DIM],
        );
        {
            let wl = critic.res_fc1.w.len();
            let (gw, gb) = grads[offs.res_fc1..offs.res_fc2].split_at_mut(wl);
            gemm_bwd_accum(
                &self.res_norm,
                &self.d_res_h_pre,
                m,
                CRITIC_DIM_V2,
                &critic.res_fc1.w,
                CRITIC_RES_DIM,
                Some((&mut self.d_res_norm, Accum::Replace)),
                gw,
                gb,
            );
        }
        for s in 0..m {
            let off = s * CRITIC_DIM_V2;
            rms_norm_bwd_res(
                &self.res_norm[off..off + CRITIC_DIM_V2],
                self.res_rms[s],
                &self.d_res_norm[off..off + CRITIC_DIM_V2],
                &self.d_feat[off..off + CRITIC_DIM_V2],
                &mut self.d_feat_gru[off..off + CRITIC_DIM_V2],
            );
        }
        {
            let (slice_wz, slice_wn) = grads[offs.gru_wz..offs.res_fc1]
                .split_at_mut(offs.gru_wn - offs.gru_wz);
            let (gw_z, gb_z) = slice_wz.split_at_mut(critic.gru.w_z.w.len());
            let (gw_n, gb_n) = slice_wn.split_at_mut(critic.gru.w_n.w.len());
            self.gru_ws.backward_residual(
                &critic.gru,
                CRITIC_DIM_V2,
                &self.mlp_out,
                &self.d_feat_gru,
                bptt_reset,
                m,
                &mut self.d_mlp,
                gw_z,
                gb_z,
                gw_n,
                gb_n,
            );
        }
        {
            let n = m * CRITIC_DIM_V2;
            let simd = n & !7;
            let one = f32x8::ONE;
            let mut i = 0;
            while i < simd {
                let vdm = f32x8::new(self.d_mlp[i..i + 8].try_into().unwrap())
                    + f32x8::new(self.d_feat_gru[i..i + 8].try_into().unwrap());
                let vmn = f32x8::new(self.mlp_norm[i..i + 8].try_into().unwrap());
                let vs = sigmoid_x8(vmn);
                let vsgrad = vs * (one + vmn * (one - vs));
                self.d_mlp_norm[i..i + 8].copy_from_slice(&(vdm * vsgrad).to_array());
                i += 8;
            }
            while i < n {
                let dm = self.d_mlp[i] + self.d_feat_gru[i];
                self.d_mlp_norm[i] = dm * silu_grad(self.mlp_norm[i]);
                i += 1;
            }
        }
        for s in 0..m {
            let off = s * CRITIC_DIM_V2;
            rms_norm_bwd_replace(
                &self.mlp_norm[off..off + CRITIC_DIM_V2],
                self.mlp_rms[s],
                &self.d_mlp_norm[off..off + CRITIC_DIM_V2],
                &mut self.d_mlp_pre[off..off + CRITIC_DIM_V2],
            );
        }
        {
            let wl = critic.fc_fused.w.len();
            let (gw, gb) = grads[offs.fc_fused..offs.gru_wz].split_at_mut(wl);
            gemm_bwd_accum(
                &self.fused,
                &self.d_mlp_pre,
                m,
                CRITIC_FUSED_IN_DIM,
                &critic.fc_fused.w,
                CRITIC_DIM_V2,
                Some((&mut self.d_fused, Accum::Replace)),
                gw,
                gb,
            );
        }
        critic.enc.backward_batch(
            &self.d_fused,
            CRITIC_FUSED_IN_DIM,
            rune_bufs,
            rune_states,
            m,
            &mut self.enc_ws,
            &offs.enc,
            grads,
        );
    }
}

impl CriticNet {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut c = Self {
            enc: StructuredEncoder::new(rng),
            fc_fused: LinearLayer::new(CRITIC_FUSED_IN_DIM, CRITIC_DIM_V2, 1.414, rng),
            gru: MinGruCell::new_dim(CRITIC_DIM_V2, rng),
            res_fc1: LinearLayer::new(CRITIC_DIM_V2, CRITIC_RES_DIM, 1.0, rng),
            res_fc2: LinearLayer::new(CRITIC_RES_DIM, CRITIC_DIM_V2, 0.20, rng),
            head_value: LinearLayer::new(CRITIC_DIM_V2, N_VALUE_BINS, 0.05, rng),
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
        CriticOffsets::new(self).total
    }

    fn adamw_step(&mut self, grads: &[f32], clip_scale: f32, lr: f32, wd: f32) {
        self.adam_t = self.adam_t.saturating_add(1);
        adamw_apply(
            &mut self.adam_m,
            &mut self.adam_v,
            self.adam_t,
            grads,
            clip_scale,
            lr,
            wd,
            &mut [
                (&mut self.enc.local_conv.w, true),
                (&mut self.enc.local_conv.b, false),
                (&mut self.enc.global_conv.w, true),
                (&mut self.enc.global_conv.b, false),
                (&mut self.enc.proj_enc.w, true),
                (&mut self.enc.proj_enc.b, false),
                (&mut self.enc.field_enc.w, true),
                (&mut self.enc.field_enc.b, false),
                (&mut self.enc.opp_enc.w, true),
                (&mut self.enc.opp_enc.b, false),
                (&mut self.enc.buf_emb, true),
                (&mut self.enc.buf_pool_emb, true),
                (&mut self.enc.buf_pos_emb, true),
                (&mut self.enc.buf_res_emb, true),
                (&mut self.enc.buf_pool_res_emb, true),
                (&mut self.enc.buf_conv_w, true),
                (&mut self.enc.buf_conv_b, false),
                (&mut self.enc.rune_state_enc.w, true),
                (&mut self.enc.rune_state_enc.b, false),
                (&mut self.enc.attn_q.w, true),
                (&mut self.enc.attn_q.b, false),
                (&mut self.enc.proj_kv.w, true),
                (&mut self.enc.proj_kv.b, false),
                (&mut self.enc.field_kv.w, true),
                (&mut self.enc.field_kv.b, false),
                (&mut self.enc.opp_kv.w, true),
                (&mut self.enc.opp_kv.b, false),
                (&mut self.fc_fused.w, true),
                (&mut self.fc_fused.b, false),
                (&mut self.gru.w_z.w, true),
                (&mut self.gru.w_z.b, false),
                (&mut self.gru.w_n.w, true),
                (&mut self.gru.w_n.b, false),
                (&mut self.res_fc1.w, true),
                (&mut self.res_fc1.b, false),
                (&mut self.res_fc2.w, true),
                (&mut self.res_fc2.b, false),
                (&mut self.head_value.w, true),
                (&mut self.head_value.b, false),
            ],
        );
    }
}

/// Frozen Actor-only snapshot saved at the end of Behavioral Cloning for decaying KL-to-BC regularization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BcActorAnchor {
    pub enc: StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: MinGruCell,
    pub gru2: MinGruCell,
    pub head_move: LinearLayer,
    pub head_jump: LinearLayer,
    pub head_rune: LinearLayer,
    pub aim_ctx: LinearLayer,
    pub aim_rune_emb: Vec<f32>,
    pub head_aim_mode: LinearLayer,
    pub head_aim_ang: LinearLayer,
    pub head_aim_ego_ang: LinearLayer,
    pub head_aim_dist: LinearLayer,
}

#[derive(Clone, Copy)]
struct ActorTrunkRef<'a> {
    enc: &'a StructuredEncoder,
    fc_fused: &'a LinearLayer,
    swi_gate: &'a LinearLayer,
    swi_up: &'a LinearLayer,
    swi_down: &'a LinearLayer,
    gru1: &'a MinGruCell,
    gru2: &'a MinGruCell,
    head_move: &'a LinearLayer,
    head_jump: &'a LinearLayer,
    head_rune: &'a LinearLayer,
    aim_ctx: &'a LinearLayer,
    aim_rune_emb: &'a [f32],
    head_aim_mode: &'a LinearLayer,
    head_aim_ang: &'a LinearLayer,
    head_aim_ego_ang: &'a LinearLayer,
    head_aim_dist: &'a LinearLayer,
}

impl BcActorAnchor {
    fn from_actor(a: &SpatialGRUActorCritic) -> Self {
        Self {
            enc: a.enc.clone(),
            fc_fused: a.fc_fused.clone(),
            swi_gate: a.swi_gate.clone(),
            swi_up: a.swi_up.clone(),
            swi_down: a.swi_down.clone(),
            gru1: a.gru1.clone(),
            gru2: a.gru2.clone(),
            head_move: a.head_move.clone(),
            head_jump: a.head_jump.clone(),
            head_rune: a.head_rune.clone(),
            aim_ctx: a.aim_ctx.clone(),
            aim_rune_emb: a.aim_rune_emb.clone(),
            head_aim_mode: a.head_aim_mode.clone(),
            head_aim_ang: a.head_aim_ang.clone(),
            head_aim_ego_ang: a.head_aim_ego_ang.clone(),
            head_aim_dist: a.head_aim_dist.clone(),
        }
    }

    #[inline]
    fn as_trunk_ref(&self) -> ActorTrunkRef<'_> {
        ActorTrunkRef {
            enc: &self.enc,
            fc_fused: &self.fc_fused,
            swi_gate: &self.swi_gate,
            swi_up: &self.swi_up,
            swi_down: &self.swi_down,
            gru1: &self.gru1,
            gru2: &self.gru2,
            head_move: &self.head_move,
            head_jump: &self.head_jump,
            head_rune: &self.head_rune,
            aim_ctx: &self.aim_ctx,
            aim_rune_emb: &self.aim_rune_emb,
            head_aim_mode: &self.head_aim_mode,
            head_aim_ang: &self.head_aim_ang,
            head_aim_ego_ang: &self.head_aim_ego_ang,
            head_aim_dist: &self.head_aim_dist,
        }
    }
}

/// Decoupled Actor-Critic v4.2 (Exp 7):
/// Structured `2x2` 2D Conv + Permutation-Invariant DeepSets Entity Encoders + Ordered RuneBufSeq
/// -> Pre/Post-RMSNorm `SwiGLU` ResBlock -> 2-Layer Stacked Residual `minGRU` (`T-BPTT=32`)
/// -> Autoregressive Discrete Polar Aim + HL-Gauss Asymmetric Privileged Critic + Decaying KL-to-BC Prior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGRUActorCritic {
    pub version: u32,
    pub enc: StructuredEncoder,
    pub fc_fused: LinearLayer,         // 388 -> 128
    pub swi_gate: LinearLayer,         // 128 -> 192
    pub swi_up: LinearLayer,           // 128 -> 192
    pub swi_down: LinearLayer,         // 192 -> 128
    pub gru1: MinGruCell,              // 128 -> 128
    pub gru2: MinGruCell,              // 128 -> 128
    pub head_move: LinearLayer,        // 128 -> 3
    pub head_jump: LinearLayer,        // 128 -> 2
    pub head_rune: LinearLayer,        // 128 -> 47
    pub aim_ctx: LinearLayer,          // 128 -> 64
    pub aim_rune_emb: Vec<f32>,        // 47 * 64
    pub head_aim_mode: LinearLayer,    // 64 -> 2
    pub head_aim_ang: LinearLayer,     // 64 -> 21
    pub head_aim_ego_ang: LinearLayer, // 64 -> 16
    pub head_aim_dist: LinearLayer,    // 64 -> 5
    pub head_aux: LinearLayer,         // 128 -> 5 (self-supervised dynamics/impact predictor)
    pub critic: CriticNet,
    #[serde(default)]
    pub kl_anchor: Option<Box<BcActorAnchor>>,
    #[serde(default)]
    pub ppo_step_count: u64,
    #[serde(skip)]
    pub adam_m: Vec<f32>,
    #[serde(skip)]
    pub adam_v: Vec<f32>,
    #[serde(skip)]
    pub adam_t: u32,
}

struct ActorOffsets {
    enc: EncOffsets,
    fc_fused: usize,
    swi_gate: usize,
    swi_up: usize,
    swi_down: usize,
    gru1_wz: usize,
    gru1_wn: usize,
    gru2_wz: usize,
    gru2_wn: usize,
    head_move: usize,
    head_jump: usize,
    head_rune: usize,
    aim_ctx: usize,
    aim_rune_emb: usize,
    head_aim_mode: usize,
    head_aim_ang: usize,
    head_aim_ego_ang: usize,
    head_aim_dist: usize,
    head_aux: usize,
    total: usize,
}

impl ActorOffsets {
    fn new(a: &SpatialGRUActorCritic) -> Self {
        let enc = EncOffsets::new(&a.enc, 0);
        let mut p = enc.end;
        let fc_fused = p;
        p += a.fc_fused.w.len() + a.fc_fused.b.len();
        let swi_gate = p;
        p += a.swi_gate.w.len() + a.swi_gate.b.len();
        let swi_up = p;
        p += a.swi_up.w.len() + a.swi_up.b.len();
        let swi_down = p;
        p += a.swi_down.w.len() + a.swi_down.b.len();
        let gru1_wz = p;
        p += a.gru1.w_z.w.len() + a.gru1.w_z.b.len();
        let gru1_wn = p;
        p += a.gru1.w_n.w.len() + a.gru1.w_n.b.len();
        let gru2_wz = p;
        p += a.gru2.w_z.w.len() + a.gru2.w_z.b.len();
        let gru2_wn = p;
        p += a.gru2.w_n.w.len() + a.gru2.w_n.b.len();
        let head_move = p;
        p += a.head_move.w.len() + a.head_move.b.len();
        let head_jump = p;
        p += a.head_jump.w.len() + a.head_jump.b.len();
        let head_rune = p;
        p += a.head_rune.w.len() + a.head_rune.b.len();
        let aim_ctx = p;
        p += a.aim_ctx.w.len() + a.aim_ctx.b.len();
        let aim_rune_emb = p;
        p += a.aim_rune_emb.len();
        let head_aim_mode = p;
        p += a.head_aim_mode.w.len() + a.head_aim_mode.b.len();
        let head_aim_ang = p;
        p += a.head_aim_ang.w.len() + a.head_aim_ang.b.len();
        let head_aim_ego_ang = p;
        p += a.head_aim_ego_ang.w.len() + a.head_aim_ego_ang.b.len();
        let head_aim_dist = p;
        p += a.head_aim_dist.w.len() + a.head_aim_dist.b.len();
        let head_aux = p;
        p += a.head_aux.w.len() + a.head_aux.b.len();
        Self {
            enc,
            fc_fused,
            swi_gate,
            swi_up,
            swi_down,
            gru1_wz,
            gru1_wn,
            gru2_wz,
            gru2_wn,
            head_move,
            head_jump,
            head_rune,
            aim_ctx,
            aim_rune_emb,
            head_aim_mode,
            head_aim_ang,
            head_aim_ego_ang,
            head_aim_dist,
            head_aux,
            total: p,
        }
    }
}

#[derive(Default)]
struct ActorWorkspace {
    enc_ws: EncWorkspace,
    gru1_ws: MinGruBatchWorkspace,
    gru2_ws: MinGruBatchWorkspace,
    fused: Vec<f32>,
    x0_pre: Vec<f32>,
    x0_norm: Vec<f32>,
    rms_x0: Vec<f32>,
    x0: Vec<f32>,
    xn0: Vec<f32>,
    rms0: Vec<f32>,
    swi_g_pre: Vec<f32>,
    swi_u: Vec<f32>,
    swi_hid: Vec<f32>,
    swi_delta: Vec<f32>,
    x1: Vec<f32>,
    in1: Vec<f32>,
    rms1: Vec<f32>,
    h1_prev_in: Vec<f32>,
    h1_new: Vec<f32>,
    r1: Vec<f32>,
    in2: Vec<f32>,
    rms2: Vec<f32>,
    h2_prev_in: Vec<f32>,
    h2_new: Vec<f32>,
    r2: Vec<f32>,
    rms_feat: Vec<f32>,
    feat: Vec<f32>,

    aim_ctx_pre: Vec<f32>,
    aim_hid_pre: Vec<f32>,
    aim_hid: Vec<f32>,
    l_aim_mode: Vec<f32>,
    l_rel_ang: Vec<f32>,
    l_ego_ang: Vec<f32>,
    l_dist: Vec<f32>,
    l_move: Vec<f32>,
    l_jump: Vec<f32>,
    l_rune: Vec<f32>,
    l_aux: Vec<f32>,

    d_aim_mode: Vec<f32>,
    d_rel_ang: Vec<f32>,
    d_ego_ang: Vec<f32>,
    d_dist: Vec<f32>,
    d_aim_hid: Vec<f32>,
    d_aim_ctx_pre: Vec<f32>,
    d_move: Vec<f32>,
    d_jump: Vec<f32>,
    d_rune: Vec<f32>,
    d_aux: Vec<f32>,
    d_feat: Vec<f32>,
    d_r2: Vec<f32>,
    d_in2: Vec<f32>,
    d_r1: Vec<f32>,
    d_in1: Vec<f32>,
    d_x1: Vec<f32>,
    d_swi_hid: Vec<f32>,
    d_swi_g: Vec<f32>,
    d_swi_u: Vec<f32>,
    d_xn0: Vec<f32>,
    d_x0: Vec<f32>,
    d_x0_norm: Vec<f32>,
    d_x0_pre: Vec<f32>,
    d_fused: Vec<f32>,
}

#[derive(Default)]
struct RolloutBatchScratch {
    pools: Vec<f32>,
    scalars: Vec<f32>,
    rune_bufs: Vec<[u8; RUNE_BUF_SLOTS]>,
    rune_states: Vec<f32>,
    h_act: Vec<f32>,
    h_crit: Vec<f32>,
    actor_ws: ActorWorkspace,
    critic_ws: CriticWorkspace,
}

#[derive(Default)]
struct PpoScratch {
    advantages: Vec<f32>,
    returns: Vec<f32>,
    grads_a: Vec<f32>,
    grads_c: Vec<f32>,
    pools: Vec<f32>,
    scalars: Vec<f32>,
    rune_bufs: Vec<[u8; RUNE_BUF_SLOTS]>,
    rune_states: Vec<f32>,
    privs: Vec<[f32; PRIV_CRITIC_DIM]>,
    h_prev: Vec<f32>,
    h_prev_c: Vec<f32>,
    seq_cont: Vec<bool>,
    bptt_reset: Vec<bool>,
    a_ws: ActorWorkspace,
    c_ws: CriticWorkspace,
    anc_p_rune: Vec<f32>,
    anc_p_mode: Vec<f32>,
    anc_p_rel: Vec<f32>,
    anc_p_ego: Vec<f32>,
    anc_p_dist: Vec<f32>,
}

thread_local! {
    static INFER_SCRATCH: RefCell<RolloutBatchScratch> = RefCell::new(RolloutBatchScratch::default());
    static PPO_SCRATCH: RefCell<PpoScratch> = RefCell::new(PpoScratch::default());
}

impl ActorWorkspace {
    fn forward_trunk(
        &mut self,
        actor: ActorTrunkRef<'_>,
        pools: &[f32],
        scalars: &[f32],
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        h_prevs_packed: &[f32], // [m * GRU_DIM_V2] -> slice [h1(160), h2(160)] per sample
        seq_cont: Option<&[bool]>,
        m: usize,
    ) {
        ensure_len_f32(&mut self.fused, m * FUSED_IN_DIM);
        ensure_len_f32(&mut self.x0_pre, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.x0_norm, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.rms_x0, m);
        ensure_len_f32(&mut self.x0, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.xn0, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.rms0, m);
        ensure_len_f32(&mut self.swi_g_pre, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.swi_u, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.swi_hid, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.swi_delta, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.x1, m * MLP_DIM_V2);

        ensure_len_f32(&mut self.in1, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.rms1, m);
        ensure_len_f32(&mut self.h1_prev_in, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.h1_new, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.r1, m * ACTOR_GRU_DIM);

        ensure_len_f32(&mut self.in2, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.rms2, m);
        ensure_len_f32(&mut self.h2_prev_in, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.h2_new, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.r2, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.rms_feat, m);
        ensure_len_f32(&mut self.feat, m * ACTOR_GRU_DIM);

        ensure_len_f32(&mut self.aim_ctx_pre, m * AIM_HIDDEN_DIM);
        ensure_len_f32(&mut self.l_move, m * 3);
        ensure_len_f32(&mut self.l_jump, m * 2);
        ensure_len_f32(&mut self.l_rune, m * RUNE_ACTION_COUNT);

        actor.enc.forward_batch(
            pools,
            scalars,
            rune_bufs,
            rune_states,
            None,
            m,
            &mut self.enc_ws,
            &mut self.fused,
        );
        gemm_fwd_bias(
            &self.fused,
            m,
            FUSED_IN_DIM,
            &actor.fc_fused.w,
            &actor.fc_fused.b,
            MLP_DIM_V2,
            &mut self.x0_pre,
        );
        for s in 0..m {
            let off = s * MLP_DIM_V2;
            let (inv_x0, ss_x0) = rms_norm_silu_copy(
                &self.x0_pre[off..off + MLP_DIM_V2],
                &mut self.x0_norm[off..off + MLP_DIM_V2],
                &mut self.x0[off..off + MLP_DIM_V2],
            );
            self.rms_x0[s] = inv_x0;
            self.rms0[s] = scale_with_ss_copy(
                &self.x0[off..off + MLP_DIM_V2],
                ss_x0,
                &mut self.xn0[off..off + MLP_DIM_V2],
            );
        }
        gemm_fwd_bias(
            &self.xn0,
            m,
            MLP_DIM_V2,
            &actor.swi_gate.w,
            &actor.swi_gate.b,
            SWIGLU_DIM_V2,
            &mut self.swi_g_pre,
        );
        gemm_fwd_bias(
            &self.xn0,
            m,
            MLP_DIM_V2,
            &actor.swi_up.w,
            &actor.swi_up.b,
            SWIGLU_DIM_V2,
            &mut self.swi_u,
        );
        swiglu_fwd_slice(
            &self.swi_g_pre[..m * SWIGLU_DIM_V2],
            &self.swi_u[..m * SWIGLU_DIM_V2],
            &mut self.swi_hid[..m * SWIGLU_DIM_V2],
        );
        gemm_fwd_bias(
            &self.swi_hid,
            m,
            SWIGLU_DIM_V2,
            &actor.swi_down.w,
            &actor.swi_down.b,
            MLP_DIM_V2,
            &mut self.swi_delta,
        );
        {
            let n = m * MLP_DIM_V2;
            let simd = n & !7;
            let mut i = 0;
            while i < simd {
                let vx = f32x8::new(self.x0[i..i + 8].try_into().unwrap())
                    + f32x8::new(self.swi_delta[i..i + 8].try_into().unwrap());
                self.x1[i..i + 8].copy_from_slice(&vx.to_array());
                i += 8;
            }
            while i < n {
                self.x1[i] = self.x0[i] + self.swi_delta[i];
                i += 1;
            }
        }

        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            let p_off = s * GRU_DIM_V2;
            self.rms1[s] = rms_norm_copy(
                &self.x1[off..off + ACTOR_GRU_DIM],
                &mut self.in1[off..off + ACTOR_GRU_DIM],
            );
            self.h1_prev_in[off..off + ACTOR_GRU_DIM]
                .copy_from_slice(&h_prevs_packed[p_off..p_off + ACTOR_GRU_DIM]);
            self.h2_prev_in[off..off + ACTOR_GRU_DIM]
                .copy_from_slice(&h_prevs_packed[p_off + ACTOR_GRU_DIM..p_off + GRU_DIM_V2]);
        }
        self.gru1_ws.forward_residual(
            &actor.gru1,
            ACTOR_GRU_DIM,
            &self.in1,
            &self.x1,
            &self.h1_prev_in,
            seq_cont,
            m,
            &mut self.h1_new,
            &mut self.r1,
        );
        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            self.rms2[s] = rms_norm_copy(
                &self.r1[off..off + ACTOR_GRU_DIM],
                &mut self.in2[off..off + ACTOR_GRU_DIM],
            );
        }
        self.gru2_ws.forward_residual(
            &actor.gru2,
            ACTOR_GRU_DIM,
            &self.in2,
            &self.r1,
            &self.h2_prev_in,
            seq_cont,
            m,
            &mut self.h2_new,
            &mut self.r2,
        );
        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            self.rms_feat[s] = rms_norm_copy(
                &self.r2[off..off + ACTOR_GRU_DIM],
                &mut self.feat[off..off + ACTOR_GRU_DIM],
            );
        }

        gemm_fwd_bias(
            &self.feat,
            m,
            ACTOR_GRU_DIM,
            &actor.head_move.w,
            &actor.head_move.b,
            3,
            &mut self.l_move,
        );
        gemm_fwd_bias(
            &self.feat,
            m,
            ACTOR_GRU_DIM,
            &actor.head_jump.w,
            &actor.head_jump.b,
            2,
            &mut self.l_jump,
        );
        gemm_fwd_bias(
            &self.feat,
            m,
            ACTOR_GRU_DIM,
            &actor.head_rune.w,
            &actor.head_rune.b,
            RUNE_ACTION_COUNT,
            &mut self.l_rune,
        );
        gemm_fwd_bias(
            &self.feat,
            m,
            ACTOR_GRU_DIM,
            &actor.aim_ctx.w,
            &actor.aim_ctx.b,
            AIM_HIDDEN_DIM,
            &mut self.aim_ctx_pre,
        );
    }

    fn forward_aim_heads(
        &mut self,
        actor: ActorTrunkRef<'_>,
        rune_acts: impl Fn(usize) -> u8,
        m: usize,
    ) {
        ensure_len_f32(&mut self.aim_hid_pre, m * AIM_HIDDEN_DIM);
        ensure_len_f32(&mut self.aim_hid, m * AIM_HIDDEN_DIM);
        ensure_len_f32(&mut self.l_aim_mode, m * 2);
        ensure_len_f32(&mut self.l_rel_ang, m * N_REL_ANG_BINS);
        ensure_len_f32(&mut self.l_ego_ang, m * N_EGO_ANG_BINS);
        ensure_len_f32(&mut self.l_dist, m * N_DIST_BINS);

        for s in 0..m {
            let ra = (rune_acts(s) as usize).min(RUNE_ACTION_COUNT - 1);
            let off = s * AIM_HIDDEN_DIM;
            let emb = &actor.aim_rune_emb[ra * AIM_HIDDEN_DIM..(ra + 1) * AIM_HIDDEN_DIM];
            let simd8 = AIM_HIDDEN_DIM & !7;
            let mut k = 0;
            while k < simd8 {
                let pre = f32x8::new(self.aim_ctx_pre[off + k..off + k + 8].try_into().unwrap())
                    + f32x8::new(emb[k..k + 8].try_into().unwrap());
                let act = pre * sigmoid_x8(pre);
                self.aim_hid_pre[off + k..off + k + 8].copy_from_slice(&pre.to_array());
                self.aim_hid[off + k..off + k + 8].copy_from_slice(&act.to_array());
                k += 8;
            }
            while k < AIM_HIDDEN_DIM {
                let pre = self.aim_ctx_pre[off + k] + emb[k];
                self.aim_hid_pre[off + k] = pre;
                self.aim_hid[off + k] = silu(pre);
                k += 1;
            }
        }
        gemm_fwd_bias(
            &self.aim_hid,
            m,
            AIM_HIDDEN_DIM,
            &actor.head_aim_mode.w,
            &actor.head_aim_mode.b,
            2,
            &mut self.l_aim_mode,
        );
        gemm_fwd_bias(
            &self.aim_hid,
            m,
            AIM_HIDDEN_DIM,
            &actor.head_aim_ang.w,
            &actor.head_aim_ang.b,
            N_REL_ANG_BINS,
            &mut self.l_rel_ang,
        );
        gemm_fwd_bias(
            &self.aim_hid,
            m,
            AIM_HIDDEN_DIM,
            &actor.head_aim_ego_ang.w,
            &actor.head_aim_ego_ang.b,
            N_EGO_ANG_BINS,
            &mut self.l_ego_ang,
        );
        gemm_fwd_bias(
            &self.aim_hid,
            m,
            AIM_HIDDEN_DIM,
            &actor.head_aim_dist.w,
            &actor.head_aim_dist.b,
            N_DIST_BINS,
            &mut self.l_dist,
        );
    }

    fn backward_trunk(
        &mut self,
        actor: &SpatialGRUActorCritic,
        rune_bufs: &[[u8; RUNE_BUF_SLOTS]],
        rune_states: &[f32],
        aim_rune_acts: impl Fn(usize) -> u8,
        aim_active_fn: impl Fn(usize) -> bool,
        bptt_reset: Option<&[bool]>,
        use_aux: bool,
        m: usize,
        offs: &ActorOffsets,
        grads: &mut [f32],
    ) {
        ensure_len_f32(&mut self.d_aim_hid, m * AIM_HIDDEN_DIM);
        ensure_len_f32(&mut self.d_aim_ctx_pre, m * AIM_HIDDEN_DIM);
        ensure_len_f32(&mut self.d_feat, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_r2, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_in2, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_r1, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_in1, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_x1, m * ACTOR_GRU_DIM);
        ensure_len_f32(&mut self.d_swi_hid, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.d_swi_g, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.d_swi_u, m * SWIGLU_DIM_V2);
        ensure_len_f32(&mut self.d_xn0, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.d_x0, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.d_x0_norm, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.d_x0_pre, m * MLP_DIM_V2);
        ensure_len_f32(&mut self.d_fused, m * FUSED_IN_DIM);

        {
            let wl = actor.head_aim_mode.w.len();
            let (gw, gb) = grads[offs.head_aim_mode..offs.head_aim_ang].split_at_mut(wl);
            gemm_bwd_accum(&self.aim_hid, &self.d_aim_mode, m, AIM_HIDDEN_DIM, &actor.head_aim_mode.w, 2, Some((&mut self.d_aim_hid, Accum::Replace)), gw, gb);
        }
        {
            let wl = actor.head_aim_ang.w.len();
            let (gw, gb) = grads[offs.head_aim_ang..offs.head_aim_ego_ang].split_at_mut(wl);
            gemm_bwd(&self.aim_hid, &self.d_rel_ang, m, AIM_HIDDEN_DIM, &actor.head_aim_ang.w, N_REL_ANG_BINS, Some(&mut self.d_aim_hid), gw, gb);
        }
        {
            let wl = actor.head_aim_ego_ang.w.len();
            let (gw, gb) = grads[offs.head_aim_ego_ang..offs.head_aim_dist].split_at_mut(wl);
            gemm_bwd(&self.aim_hid, &self.d_ego_ang, m, AIM_HIDDEN_DIM, &actor.head_aim_ego_ang.w, N_EGO_ANG_BINS, Some(&mut self.d_aim_hid), gw, gb);
        }
        {
            let wl = actor.head_aim_dist.w.len();
            let (gw, gb) = grads[offs.head_aim_dist..offs.head_aux].split_at_mut(wl);
            gemm_bwd(&self.aim_hid, &self.d_dist, m, AIM_HIDDEN_DIM, &actor.head_aim_dist.w, N_DIST_BINS, Some(&mut self.d_aim_hid), gw, gb);
        }
        let one = f32x8::ONE;
        let simd_aim = AIM_HIDDEN_DIM & !7;
        for s in 0..m {
            let off = s * AIM_HIDDEN_DIM;
            if !aim_active_fn(s) {
                self.d_aim_ctx_pre[off..off + AIM_HIDDEN_DIM].fill(0.0);
                continue;
            }
            let ra = (aim_rune_acts(s) as usize).min(RUNE_ACTION_COUNT - 1);
            let emb_off = offs.aim_rune_emb + ra * AIM_HIDDEN_DIM;
            let mut k = 0;
            while k < simd_aim {
                let vp = f32x8::new(self.aim_hid_pre[off + k..off + k + 8].try_into().unwrap());
                let vd = f32x8::new(self.d_aim_hid[off + k..off + k + 8].try_into().unwrap());
                let vs = sigmoid_x8(vp);
                let vg = vd * (vs * (one + vp * (one - vs)));
                let ve = f32x8::new(grads[emb_off + k..emb_off + k + 8].try_into().unwrap());
                self.d_aim_ctx_pre[off + k..off + k + 8].copy_from_slice(&vg.to_array());
                grads[emb_off + k..emb_off + k + 8].copy_from_slice(&(ve + vg).to_array());
                k += 8;
            }
            while k < AIM_HIDDEN_DIM {
                let g = self.d_aim_hid[off + k] * silu_grad(self.aim_hid_pre[off + k]);
                self.d_aim_ctx_pre[off + k] = g;
                grads[emb_off + k] += g;
                k += 1;
            }
        }

        {
            let wl = actor.head_move.w.len();
            let (gw, gb) = grads[offs.head_move..offs.head_jump].split_at_mut(wl);
            gemm_bwd_accum(&self.feat, &self.d_move, m, ACTOR_GRU_DIM, &actor.head_move.w, 3, Some((&mut self.d_feat, Accum::Replace)), gw, gb);
        }
        {
            let wl = actor.head_jump.w.len();
            let (gw, gb) = grads[offs.head_jump..offs.head_rune].split_at_mut(wl);
            gemm_bwd(&self.feat, &self.d_jump, m, ACTOR_GRU_DIM, &actor.head_jump.w, 2, Some(&mut self.d_feat), gw, gb);
        }
        {
            let wl = actor.head_rune.w.len();
            let (gw, gb) = grads[offs.head_rune..offs.aim_ctx].split_at_mut(wl);
            gemm_bwd(&self.feat, &self.d_rune, m, ACTOR_GRU_DIM, &actor.head_rune.w, RUNE_ACTION_COUNT, Some(&mut self.d_feat), gw, gb);
        }
        {
            let wl = actor.aim_ctx.w.len();
            let (gw, gb) = grads[offs.aim_ctx..offs.aim_rune_emb].split_at_mut(wl);
            gemm_bwd(&self.feat, &self.d_aim_ctx_pre, m, ACTOR_GRU_DIM, &actor.aim_ctx.w, AIM_HIDDEN_DIM, Some(&mut self.d_feat), gw, gb);
        }
        if use_aux {
            let wl = actor.head_aux.w.len();
            let (gw, gb) = grads[offs.head_aux..offs.total].split_at_mut(wl);
            gemm_bwd(&self.feat, &self.d_aux, m, ACTOR_GRU_DIM, &actor.head_aux.w, AUX_DIM, Some(&mut self.d_feat), gw, gb);
        } else {
            grads[offs.head_aux..offs.total].fill(0.0);
        }

        // Final Head RMSNorm (feat = rms_norm(r2)) -> d_r2
        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            rms_norm_bwd_replace(
                &self.feat[off..off + ACTOR_GRU_DIM],
                self.rms_feat[s],
                &self.d_feat[off..off + ACTOR_GRU_DIM],
                &mut self.d_r2[off..off + ACTOR_GRU_DIM],
            );
        }

        // Layer 2 stacked minGRU + Pre-RMSNorm residual backward
        {
            let (swz, swn) = grads[offs.gru2_wz..offs.head_move].split_at_mut(offs.gru2_wn - offs.gru2_wz);
            let (gw_z, gb_z) = swz.split_at_mut(actor.gru2.w_z.w.len());
            let (gw_n, gb_n) = swn.split_at_mut(actor.gru2.w_n.w.len());
            self.gru2_ws.backward_residual(
                &actor.gru2,
                ACTOR_GRU_DIM,
                &self.in2,
                &self.d_r2,
                bptt_reset,
                m,
                &mut self.d_in2,
                gw_z,
                gb_z,
                gw_n,
                gb_n,
            );
        }
        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            rms_norm_bwd_res(
                &self.in2[off..off + ACTOR_GRU_DIM],
                self.rms2[s],
                &self.d_in2[off..off + ACTOR_GRU_DIM],
                &self.d_r2[off..off + ACTOR_GRU_DIM],
                &mut self.d_r1[off..off + ACTOR_GRU_DIM],
            );
        }

        // Layer 1 stacked minGRU + Pre-RMSNorm residual backward
        {
            let (swz, swn) = grads[offs.gru1_wz..offs.gru2_wz].split_at_mut(offs.gru1_wn - offs.gru1_wz);
            let (gw_z, gb_z) = swz.split_at_mut(actor.gru1.w_z.w.len());
            let (gw_n, gb_n) = swn.split_at_mut(actor.gru1.w_n.w.len());
            self.gru1_ws.backward_residual(
                &actor.gru1,
                ACTOR_GRU_DIM,
                &self.in1,
                &self.d_r1,
                bptt_reset,
                m,
                &mut self.d_in1,
                gw_z,
                gb_z,
                gw_n,
                gb_n,
            );
        }
        for s in 0..m {
            let off = s * ACTOR_GRU_DIM;
            rms_norm_bwd_res(
                &self.in1[off..off + ACTOR_GRU_DIM],
                self.rms1[s],
                &self.d_in1[off..off + ACTOR_GRU_DIM],
                &self.d_r1[off..off + ACTOR_GRU_DIM],
                &mut self.d_x1[off..off + ACTOR_GRU_DIM],
            );
        }

        // SwiGLU ResBlock + Pre-RMSNorm backward
        {
            let wl = actor.swi_down.w.len();
            let (gw, gb) = grads[offs.swi_down..offs.gru1_wz].split_at_mut(wl);
            gemm_bwd_accum(
                &self.swi_hid,
                &self.d_x1,
                m,
                SWIGLU_DIM_V2,
                &actor.swi_down.w,
                MLP_DIM_V2,
                Some((&mut self.d_swi_hid, Accum::Replace)),
                gw,
                gb,
            );
        }
        {
            let n_swi = m * SWIGLU_DIM_V2;
            swiglu_bwd_slice(
                &self.d_swi_hid[..n_swi],
                &self.swi_g_pre[..n_swi],
                &self.swi_u[..n_swi],
                &mut self.d_swi_g[..n_swi],
                &mut self.d_swi_u[..n_swi],
            );
        }
        {
            let wl = actor.swi_gate.w.len();
            let (gw, gb) = grads[offs.swi_gate..offs.swi_up].split_at_mut(wl);
            gemm_bwd_accum(
                &self.xn0,
                &self.d_swi_g,
                m,
                MLP_DIM_V2,
                &actor.swi_gate.w,
                SWIGLU_DIM_V2,
                Some((&mut self.d_xn0, Accum::Replace)),
                gw,
                gb,
            );
        }
        {
            let wl = actor.swi_up.w.len();
            let (gw, gb) = grads[offs.swi_up..offs.swi_down].split_at_mut(wl);
            gemm_bwd(
                &self.xn0,
                &self.d_swi_u,
                m,
                MLP_DIM_V2,
                &actor.swi_up.w,
                SWIGLU_DIM_V2,
                Some(&mut self.d_xn0),
                gw,
                gb,
            );
        }
        for s in 0..m {
            let off = s * MLP_DIM_V2;
            rms_norm_bwd_res(
                &self.xn0[off..off + MLP_DIM_V2],
                self.rms0[s],
                &self.d_xn0[off..off + MLP_DIM_V2],
                &self.d_x1[off..off + MLP_DIM_V2],
                &mut self.d_x0[off..off + MLP_DIM_V2],
            );
        }

        // fc_fused (x0 = silu(rms_norm(x0_pre))) + StructuredEncoder backward
        {
            let n = m * MLP_DIM_V2;
            mul_silu_grad_slice(
                &self.d_x0[..n],
                &self.x0_norm[..n],
                &mut self.d_x0_norm[..n],
            );
        }
        for s in 0..m {
            let off = s * MLP_DIM_V2;
            rms_norm_bwd_replace(
                &self.x0_norm[off..off + MLP_DIM_V2],
                self.rms_x0[s],
                &self.d_x0_norm[off..off + MLP_DIM_V2],
                &mut self.d_x0_pre[off..off + MLP_DIM_V2],
            );
        }
        {
            let wl = actor.fc_fused.w.len();
            let (gw, gb) = grads[offs.fc_fused..offs.swi_gate].split_at_mut(wl);
            gemm_bwd_accum(
                &self.fused,
                &self.d_x0_pre,
                m,
                FUSED_IN_DIM,
                &actor.fc_fused.w,
                MLP_DIM_V2,
                Some((&mut self.d_fused, Accum::Replace)),
                gw,
                gb,
            );
        }
        actor.enc.backward_batch(
            &self.d_fused,
            FUSED_IN_DIM,
            rune_bufs,
            rune_states,
            m,
            &mut self.enc_ws,
            &offs.enc,
            grads,
        );
    }
}

#[derive(Debug, Clone)]
pub struct ForwardOutV2 {
    pub spatial_pool: [f32; SPATIAL_POOL_DIM],
    pub aim_ctx_pre: [f32; AIM_HIDDEN_DIM],
    pub aim_mode_logits: [f32; 2],
    pub aim_mean: [f32; 2],
    pub logits_move: [f32; 3],
    pub logits_jump: [f32; 2],
    pub logits_rune: [f32; RUNE_ACTION_COUNT],
    pub value: f32,
    pub h_actor: [f32; GRU_DIM_V2],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GuidedHint {
    pub rune_act: Option<u8>,
    pub move_dir: Option<u8>,
    pub jump: Option<u8>,
    pub aim_target: Option<(f32, f32)>,
}

#[derive(Debug, Clone)]
pub struct SampledStepV2 {
    pub action: SingleHandAction,
    pub log_prob: f32,
    pub value: f32,
    pub h_actor: [f32; GRU_DIM_V2],
    pub h_critic: [f32; CRITIC_DIM_V2],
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
    pub rune_state: [f32; RUNE_STATE_DIM],
    pub priv_critic: [f32; PRIV_CRITIC_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub mask: LiveActionMask,
    pub target_action: SingleHandAction,
    pub target_return: f32,
}

/// Returns true iff `rune_act == 1 (CAST)` and the buffered spell actually uses 2D cursor/aim direction.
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
    pub rune_state: [f32; RUNE_STATE_DIM],
    pub priv_critic: [f32; PRIV_CRITIC_DIM],
    pub h_prev: [f32; GRU_DIM_V2],
    pub h_prev_critic: [f32; CRITIC_DIM_V2],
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
    pub step_dmg_signal: f32,
}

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

impl SpatialGRUActorCritic {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let emb_len = RUNE_ACTION_COUNT * AIM_HIDDEN_DIM;
        let mut aim_rune_emb = Vec::with_capacity(emb_len);
        for _ in 0..emb_len {
            aim_rune_emb.push(rng.gen_range(-0.08..0.08));
        }
        let mut net = Self {
            version: CHECKPOINT_VERSION_V2,
            enc: StructuredEncoder::new(rng),
            fc_fused: LinearLayer::new(FUSED_IN_DIM, MLP_DIM_V2, 1.414, rng),
            swi_gate: LinearLayer::new(MLP_DIM_V2, SWIGLU_DIM_V2, 1.0, rng),
            swi_up: LinearLayer::new(MLP_DIM_V2, SWIGLU_DIM_V2, 1.0, rng),
            swi_down: LinearLayer::new(SWIGLU_DIM_V2, MLP_DIM_V2, 0.20, rng),
            gru1: MinGruCell::new_dim(ACTOR_GRU_DIM, rng),
            gru2: MinGruCell::new_dim(ACTOR_GRU_DIM, rng),
            head_move: LinearLayer::new(ACTOR_GRU_DIM, 3, 0.08, rng),
            head_jump: LinearLayer::new(ACTOR_GRU_DIM, 2, 0.08, rng),
            head_rune: LinearLayer::new(ACTOR_GRU_DIM, RUNE_ACTION_COUNT, 0.05, rng),
            aim_ctx: LinearLayer::new(ACTOR_GRU_DIM, AIM_HIDDEN_DIM, 1.0, rng),
            aim_rune_emb,
            head_aim_mode: LinearLayer::new(AIM_HIDDEN_DIM, 2, 0.25, rng),
            head_aim_ang: LinearLayer::new(AIM_HIDDEN_DIM, N_REL_ANG_BINS, 0.05, rng),
            head_aim_ego_ang: LinearLayer::new(AIM_HIDDEN_DIM, N_EGO_ANG_BINS, 0.05, rng),
            head_aim_dist: LinearLayer::new(AIM_HIDDEN_DIM, N_DIST_BINS, 0.05, rng),
            head_aux: LinearLayer::new(ACTOR_GRU_DIM, AUX_DIM, 0.05, rng),
            critic: CriticNet::new(rng),
            kl_anchor: None,
            ppo_step_count: 0,
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        };
        let apc = net.actor_param_count();
        net.adam_m = vec![0.0; apc];
        net.adam_v = vec![0.0; apc];
        net
    }

    #[inline]
    fn as_trunk_ref(&self) -> ActorTrunkRef<'_> {
        ActorTrunkRef {
            enc: &self.enc,
            fc_fused: &self.fc_fused,
            swi_gate: &self.swi_gate,
            swi_up: &self.swi_up,
            swi_down: &self.swi_down,
            gru1: &self.gru1,
            gru2: &self.gru2,
            head_move: &self.head_move,
            head_jump: &self.head_jump,
            head_rune: &self.head_rune,
            aim_ctx: &self.aim_ctx,
            aim_rune_emb: &self.aim_rune_emb,
            head_aim_mode: &self.head_aim_mode,
            head_aim_ang: &self.head_aim_ang,
            head_aim_ego_ang: &self.head_aim_ego_ang,
            head_aim_dist: &self.head_aim_dist,
        }
    }

    /// Captures a frozen Actor snapshot as the KL regularization anchor after Behavioral Cloning.
    pub fn capture_bc_anchor(&mut self) {
        self.kl_anchor = Some(Box::new(BcActorAnchor::from_actor(self)));
        self.ppo_step_count = 0;
    }

    pub fn actor_param_count(&self) -> usize {
        ActorOffsets::new(self).total
    }

    pub fn param_count(&self) -> usize {
        self.actor_param_count() + self.critic.param_count()
    }

    pub fn reset_adam(&mut self) {
        let apc = self.actor_param_count();
        self.adam_m.resize(apc, 0.0);
        self.adam_m.fill(0.0);
        self.adam_v.resize(apc, 0.0);
        self.adam_v.fill(0.0);
        self.adam_t = 0;

        let cpc = self.critic.param_count();
        self.critic.adam_m.resize(cpc, 0.0);
        self.critic.adam_m.fill(0.0);
        self.critic.adam_v.resize(cpc, 0.0);
        self.critic.adam_v.fill(0.0);
        self.critic.adam_t = 0;
    }

    pub fn pack_adam_state(&self) -> AdamStateData {
        let mut m = Vec::with_capacity(self.adam_m.len() + self.critic.adam_m.len());
        m.extend_from_slice(&self.adam_m);
        m.extend_from_slice(&self.critic.adam_m);
        let mut v = Vec::with_capacity(self.adam_v.len() + self.critic.adam_v.len());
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
        if reset || adam.m.len() != apc + cpc || adam.v.len() != apc + cpc {
            self.reset_adam();
        } else {
            self.adam_m = adam.m[..apc].to_vec();
            self.adam_v = adam.v[..apc].to_vec();
            self.adam_t = adam.t;
            self.critic.adam_m = adam.m[apc..].to_vec();
            self.critic.adam_v = adam.v[apc..].to_vec();
            self.critic.adam_t = if adam.critic_t > 0 { adam.critic_t } else { adam.t };
        }
    }

    #[inline]
    fn eval_aim_hid(&self, aim_ctx_pre: &[f32; AIM_HIDDEN_DIM], rune_act: u8) -> [f32; AIM_HIDDEN_DIM] {
        let ra = (rune_act as usize).min(RUNE_ACTION_COUNT - 1);
        let emb = &self.aim_rune_emb[ra * AIM_HIDDEN_DIM..(ra + 1) * AIM_HIDDEN_DIM];
        let mut hid = [0.0_f32; AIM_HIDDEN_DIM];
        let simd = AIM_HIDDEN_DIM & !7;
        let mut k = 0;
        while k < simd {
            let pre = f32x8::new(aim_ctx_pre[k..k + 8].try_into().unwrap())
                + f32x8::new(emb[k..k + 8].try_into().unwrap());
            let act = pre * sigmoid_x8(pre);
            hid[k..k + 8].copy_from_slice(&act.to_array());
            k += 8;
        }
        while k < AIM_HIDDEN_DIM {
            hid[k] = silu(aim_ctx_pre[k] + emb[k]);
            k += 1;
        }
        hid
    }

    #[inline]
    pub fn eval_aim_conditioned(
        &self,
        aim_ctx_pre: &[f32; AIM_HIDDEN_DIM],
        rune_act: u8,
    ) -> ([f32; 2], [f32; N_REL_ANG_BINS], [f32; N_EGO_ANG_BINS], [f32; N_DIST_BINS]) {
        let hid = self.eval_aim_hid(aim_ctx_pre, rune_act);
        let mut mode_logits = [0.0_f32; 2];
        let mut rel_logits = [0.0_f32; N_REL_ANG_BINS];
        let mut ego_logits = [0.0_f32; N_EGO_ANG_BINS];
        let mut dist_logits = [0.0_f32; N_DIST_BINS];
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_mode.w, &self.head_aim_mode.b, 2, &mut mode_logits);
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_ang.w, &self.head_aim_ang.b, N_REL_ANG_BINS, &mut rel_logits);
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_ego_ang.w, &self.head_aim_ego_ang.b, N_EGO_ANG_BINS, &mut ego_logits);
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_dist.w, &self.head_aim_dist.b, N_DIST_BINS, &mut dist_logits);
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
        let hid = self.eval_aim_hid(aim_ctx_pre, rune_act);
        let mut mode_l = [0.0_f32; 2];
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_mode.w, &self.head_aim_mode.b, 2, &mut mode_l);
        let p_mode = softmax2(mode_l);
        let aim_mode = sample_cat(&p_mode, rng) as u8;

        let mut dist_l = [0.0_f32; N_DIST_BINS];
        gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_dist.w, &self.head_aim_dist.b, N_DIST_BINS, &mut dist_l);
        let p_dist = softmax_fixed::<N_DIST_BINS>(&dist_l);

        let (ang_bin, ang_prob) = if aim_mode == 0 {
            let mut rel_l = [0.0_f32; N_REL_ANG_BINS];
            gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_ang.w, &self.head_aim_ang.b, N_REL_ANG_BINS, &mut rel_l);
            let p_rel = softmax_fixed::<N_REL_ANG_BINS>(&rel_l);
            let b = sample_cat(&p_rel, rng) as u8;
            (b, p_rel[b as usize])
        } else {
            let mut ego_l = [0.0_f32; N_EGO_ANG_BINS];
            gemm_fwd_1row(&hid, AIM_HIDDEN_DIM, &self.head_aim_ego_ang.w, &self.head_aim_ego_ang.b, N_EGO_ANG_BINS, &mut ego_l);
            let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(&ego_l);
            let b = sample_cat(&p_ego, rng) as u8;
            (b, p_ego[b as usize])
        };
        let dist_bin = sample_cat(&p_dist, rng) as u8;
        let aim_lp = p_mode[aim_mode as usize].max(1e-8).ln()
            + ang_prob.max(1e-8).ln()
            + p_dist[dist_bin as usize].max(1e-8).ln();
        let (aim_dx, aim_dy) = decode_discrete_polar_aim(scalar, aim_mode, ang_bin, dist_bin);
        (aim_mode, ang_bin, dist_bin, aim_lp, aim_dx, aim_dy)
    }

    pub fn forward_actor_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
        rune_state: &[f32; RUNE_STATE_DIM],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> ForwardOutV2 {
        INFER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let ws = &mut sc.actor_ws;
            ws.forward_trunk(
                self.as_trunk_ref(),
                spatial_pool,
                scalar,
                std::slice::from_ref(rune_buf_ids),
                rune_state,
                h_prev,
                None,
                1,
            );
            let mut aim_ctx_pre = [0.0_f32; AIM_HIDDEN_DIM];
            aim_ctx_pre.copy_from_slice(&ws.aim_ctx_pre[..AIM_HIDDEN_DIM]);
            let mut logits_move = [0.0_f32; 3];
            logits_move.copy_from_slice(&ws.l_move[..3]);
            let mut logits_jump = [0.0_f32; 2];
            logits_jump.copy_from_slice(&ws.l_jump[..2]);
            let mut logits_rune = [0.0_f32; RUNE_ACTION_COUNT];
            logits_rune.copy_from_slice(&ws.l_rune[..RUNE_ACTION_COUNT]);
            let mut h_actor = [0.0_f32; GRU_DIM_V2];
            h_actor[..ACTOR_GRU_DIM].copy_from_slice(&ws.h1_new[..ACTOR_GRU_DIM]);
            h_actor[ACTOR_GRU_DIM..GRU_DIM_V2].copy_from_slice(&ws.h2_new[..ACTOR_GRU_DIM]);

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
                aim_ctx_pre,
                aim_mode_logits,
                aim_mean: [ax, ay],
                logits_move,
                logits_jump,
                logits_rune,
                value: 0.0,
                h_actor,
            }
        })
    }

    pub fn forward_from_pooled(
        &self,
        spatial_pool: &[f32; SPATIAL_POOL_DIM],
        scalar: &[f32; SCALAR_OBS_DIM],
        rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
        rune_state: &[f32; RUNE_STATE_DIM],
        h_prev: &[f32; GRU_DIM_V2],
    ) -> ForwardOutV2 {
        let mut out = self.forward_actor_from_pooled(spatial_pool, scalar, rune_buf_ids, rune_state, h_prev);
        let privs = [[0.0_f32; PRIV_CRITIC_DIM]];
        let h_c = [0.0_f32; CRITIC_DIM_V2];
        out.value = INFER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.critic_ws.forward_batch(
                &self.critic,
                spatial_pool,
                scalar,
                std::slice::from_ref(rune_buf_ids),
                rune_state,
                &privs,
                &h_c,
                None,
                1,
            );
            let probs = softmax_value_bins(&sc.critic_ws.val_raw[..N_VALUE_BINS]);
            hl_gauss_expected_value(&probs)
        });
        out
    }

    pub fn forward(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, &obs.rune_state, h_prev)
    }

    pub fn forward_actor(&self, obs: &SpatialObservation, h_prev: &[f32; GRU_DIM_V2]) -> ForwardOutV2 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        self.forward_actor_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, &obs.rune_state, h_prev)
    }

    pub fn critic_value_priv(
        &self,
        obs: &SpatialObservation,
        priv_critic: &[f32; PRIV_CRITIC_DIM],
        h_prev: &[f32; CRITIC_DIM_V2],
    ) -> f32 {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        INFER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let privs = [*priv_critic];
            sc.critic_ws.forward_batch(
                &self.critic,
                &pooled,
                &obs.scalar,
                std::slice::from_ref(&obs.rune_buf_ids),
                &obs.rune_state,
                &privs,
                h_prev,
                None,
                1,
            );
            let probs = softmax_value_bins(&sc.critic_ws.val_raw[..N_VALUE_BINS]);
            hl_gauss_expected_value(&probs)
        })
    }

    pub fn critic_value(&self, obs: &SpatialObservation, h_prev: &[f32; CRITIC_DIM_V2]) -> f32 {
        self.critic_value_priv(obs, &[0.0_f32; PRIV_CRITIC_DIM], h_prev)
    }

    pub fn act_eval<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, [f32; GRU_DIM_V2]) {
        let out = self.forward_actor(obs, h_prev);
        let inv_t_mov = 1.0 / 0.45;
        let p_move = softmax3(
            [out.logits_move[0] * inv_t_mov, out.logits_move[1] * inv_t_mov, out.logits_move[2] * inv_t_mov],
            &[true, true, true],
        );
        let p_jump = softmax2([out.logits_jump[0] * inv_t_mov, out.logits_jump[1] * inv_t_mov]);
        let inv_t_ctrl = 1.0 / 0.54;
        let inv_t_rune = 1.0 / 0.64;
        let over_max_mana = obs.scalar[crate::rl::spatial::SELF_V38_BASE] > 1e-4;
        let pop_idx = crate::runes::RUNE_ACTION_POP as usize;
        let mut adj_logits = out.logits_rune;
        // v4.2.0: Healthy CLEAR & POP logit damping outside mana deadlock (full amnesty in deadlock!)
        if !over_max_mana {
            adj_logits[2] -= 1.25;
            adj_logits[pop_idx] -= 1.10;
        }
        let mut max_rl = -1e9_f32;
        for i in 0..RUNE_ACTION_COUNT {
            if mask.rune[i] && adj_logits[i] > max_rl {
                max_rl = adj_logits[i];
            }
        }
        let inv_t_clear = if over_max_mana { inv_t_ctrl } else { 1.0 / 0.12 };
        let inv_t_pop = if over_max_mana { inv_t_ctrl } else { 1.0 / 0.25 };
        let mut lr_scaled = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            let gap = adj_logits[i] - max_rl;
            let inv_t_i = if i == 0 || i == 1 {
                inv_t_ctrl
            } else if i == 2 {
                inv_t_clear
            } else if i == pop_idx {
                inv_t_pop
            } else {
                inv_t_rune
            };
            lr_scaled[i] = gap * inv_t_i;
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
        (act, out.h_actor)
    }

    pub fn sample_action<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM]) {
        let mut pooled = [0.0; SPATIAL_POOL_DIM];
        pool_spatial_features(obs, &mut pooled);
        let out = self.forward_actor_from_pooled(&pooled, &obs.scalar, &obs.rune_buf_ids, &obs.rune_state, h_prev);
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
        (act, lp, 0.0, out.h_actor, pooled)
    }

    fn sample_actions_batch_core<R: Rng>(
        &self,
        obs: &[&SpatialObservation],
        priv_critics: &[[f32; PRIV_CRITIC_DIM]],
        h_actor_prevs: &[[f32; GRU_DIM_V2]],
        h_critic_prevs: &[[f32; CRITIC_DIM_V2]],
        masks: &[LiveActionMask],
        buf_runes: &[&[crate::runes::Rune]],
        guided: Option<&[GuidedHint]>,
        rng: &mut R,
        mut emit: impl FnMut(usize, SampleStepEmit<'_>),
    ) {
        let m = obs.len();
        if m == 0 {
            return;
        }
        INFER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let RolloutBatchScratch {
                pools,
                scalars,
                rune_bufs,
                rune_states,
                h_act,
                h_crit,
                actor_ws,
                critic_ws,
                ..
            } = &mut *sc;

            ensure_len_f32(pools, m * SPATIAL_POOL_DIM);
            ensure_len_f32(scalars, m * SCALAR_OBS_DIM);
            if rune_bufs.len() < m {
                rune_bufs.resize(m, [0; RUNE_BUF_SLOTS]);
            }
            ensure_len_f32(rune_states, m * RUNE_STATE_DIM);
            ensure_len_f32(h_act, m * GRU_DIM_V2);
            ensure_len_f32(h_crit, m * CRITIC_DIM_V2);

            for s in 0..m {
                let pool_dst: &mut [f32; SPATIAL_POOL_DIM] =
                    (&mut pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM])
                        .try_into()
                        .unwrap();
                pool_spatial_features(obs[s], pool_dst);
                scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM]
                    .copy_from_slice(&obs[s].scalar);
                rune_bufs[s] = obs[s].rune_buf_ids;
                rune_states[s * RUNE_STATE_DIM..(s + 1) * RUNE_STATE_DIM].copy_from_slice(&obs[s].rune_state);
                h_act[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&h_actor_prevs[s]);
                h_crit[s * CRITIC_DIM_V2..(s + 1) * CRITIC_DIM_V2]
                    .copy_from_slice(&h_critic_prevs[s]);
            }

            actor_ws.forward_trunk(self.as_trunk_ref(), pools, scalars, rune_bufs, rune_states, h_act, None, m);
            critic_ws.forward_batch(
                &self.critic,
                pools,
                scalars,
                rune_bufs,
                rune_states,
                priv_critics,
                h_crit,
                None,
                m,
            );

            for s in 0..m {
                let p_move = softmax3(
                    [actor_ws.l_move[s * 3], actor_ws.l_move[s * 3 + 1], actor_ws.l_move[s * 3 + 2]],
                    &[true, true, true],
                );
                let p_jump = softmax2([actor_ws.l_jump[s * 2], actor_ws.l_jump[s * 2 + 1]]);
                let lr_arr: &[f32; RUNE_ACTION_COUNT] = actor_ws.l_rune
                    [s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]
                    .try_into()
                    .unwrap();
                let p_rune = softmax_masked_47(lr_arr, &masks[s].rune);

                let hint = guided.and_then(|g| g.get(s).copied()).unwrap_or_default();
                let move_dir = hint
                    .move_dir
                    .map(|v| v.min(2))
                    .unwrap_or_else(|| sample_cat(&p_move, rng) as u8);
                let jump = hint
                    .jump
                    .map(|v| v.min(1))
                    .unwrap_or_else(|| sample_cat(&p_jump, rng) as u8);
                let rune_act = match hint.rune_act {
                    Some(ra) if (ra as usize) < RUNE_ACTION_COUNT && masks[s].rune[ra as usize] => ra,
                    _ => sample_cat(&p_rune, rng) as u8,
                };
                let aim_active = is_directional_cast(rune_act, buf_runes[s]);

                let ctx_pre: &[f32; AIM_HIDDEN_DIM] = actor_ws.aim_ctx_pre
                    [s * AIM_HIDDEN_DIM..(s + 1) * AIM_HIDDEN_DIM]
                    .try_into()
                    .unwrap();
                let (aim_mode, aim_ang_bin, aim_dist_bin, aim_lp, aim_dx, aim_dy) =
                    if let (true, Some((tx, ty))) = (aim_active, hint.aim_target) {
                        let (tm, ta, td) = encode_discrete_polar_aim_target(&obs[s].scalar, tx, ty);
                        let (ml, rl, el, dl) = self.eval_aim_conditioned(ctx_pre, rune_act);
                        let pm = softmax2(ml);
                        let pd = softmax_fixed::<N_DIST_BINS>(&dl);
                        let ang_p = if tm == 0 {
                            softmax_fixed::<N_REL_ANG_BINS>(&rl)[(ta as usize).min(N_REL_ANG_BINS - 1)]
                        } else {
                            softmax_fixed::<N_EGO_ANG_BINS>(&el)[(ta as usize).min(N_EGO_ANG_BINS - 1)]
                        };
                        let alp = pm[(tm as usize).min(1)].max(1e-8).ln()
                            + ang_p.max(1e-8).ln()
                            + pd[(td as usize).min(N_DIST_BINS - 1)].max(1e-8).ln();
                        let (adx, ady) = decode_discrete_polar_aim(&obs[s].scalar, tm, ta, td);
                        (tm, ta, td, alp, adx, ady)
                    } else {
                        self.sample_discrete_aim(&obs[s].scalar, ctx_pre, rune_act, rng)
                    };

                let mut lp = p_move[move_dir as usize].max(1e-8).ln()
                    + p_jump[jump as usize].max(1e-8).ln()
                    + p_rune[rune_act as usize].max(1e-8).ln();
                if aim_active {
                    lp += aim_lp;
                }

                let val_probs = softmax_value_bins(
                    &critic_ws.val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS],
                );
                let val = hl_gauss_expected_value(&val_probs);

                let mut next_ha = [0.0_f32; GRU_DIM_V2];
                next_ha[..ACTOR_GRU_DIM].copy_from_slice(
                    &actor_ws.h1_new[s * ACTOR_GRU_DIM..(s + 1) * ACTOR_GRU_DIM],
                );
                next_ha[ACTOR_GRU_DIM..GRU_DIM_V2].copy_from_slice(
                    &actor_ws.h2_new[s * ACTOR_GRU_DIM..(s + 1) * ACTOR_GRU_DIM],
                );
                let mut next_hc = [0.0_f32; CRITIC_DIM_V2];
                next_hc.copy_from_slice(
                    &critic_ws.h_new[s * CRITIC_DIM_V2..(s + 1) * CRITIC_DIM_V2],
                );

                emit(
                    s,
                    SampleStepEmit {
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
                        h_actor: next_ha,
                        h_critic: next_hc,
                        spatial_pool: &pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM],
                        aim_mode,
                        aim_ang_bin,
                        aim_dist_bin,
                        aim_active,
                    },
                );
            }
        });
    }

    /// True batched `faer` GEMM inference for `B` observations belonging to the SAME policy!
    /// Eliminates `B=1` matrix-vector cache thrashing during multi-arena RL rollouts.
    pub fn sample_actions_batch_priv<R: Rng>(
        &self,
        obs: &[&SpatialObservation],
        priv_critics: &[[f32; PRIV_CRITIC_DIM]],
        h_actor_prevs: &[[f32; GRU_DIM_V2]],
        h_critic_prevs: &[[f32; CRITIC_DIM_V2]],
        masks: &[LiveActionMask],
        buf_runes: &[&[crate::runes::Rune]],
        rng: &mut R,
        out_steps: &mut Vec<SampledStepV2>,
    ) {
        out_steps.clear();
        self.sample_actions_batch_core(
            obs,
            priv_critics,
            h_actor_prevs,
            h_critic_prevs,
            masks,
            buf_runes,
            None,
            rng,
            |_, e| {
                let mut sp = [0.0_f32; SPATIAL_POOL_DIM];
                sp.copy_from_slice(e.spatial_pool);
                out_steps.push(SampledStepV2 {
                    action: e.action,
                    log_prob: e.log_prob,
                    value: e.value,
                    h_actor: e.h_actor,
                    h_critic: e.h_critic,
                    spatial_pool: sp,
                    aim_active: e.aim_active,
                    aim_mode: e.aim_mode,
                    aim_ang_bin: e.aim_ang_bin,
                    aim_dist_bin: e.aim_dist_bin,
                });
            },
        );
    }

    pub fn sample_actions_batch_priv_guided<R: Rng>(
        &self,
        obs: &[&SpatialObservation],
        priv_critics: &[[f32; PRIV_CRITIC_DIM]],
        h_actor_prevs: &[[f32; GRU_DIM_V2]],
        h_critic_prevs: &[[f32; CRITIC_DIM_V2]],
        masks: &[LiveActionMask],
        buf_runes: &[&[crate::runes::Rune]],
        guided: &[GuidedHint],
        rng: &mut R,
        out_steps: &mut Vec<SampledStepV2>,
    ) {
        out_steps.clear();
        self.sample_actions_batch_core(
            obs,
            priv_critics,
            h_actor_prevs,
            h_critic_prevs,
            masks,
            buf_runes,
            Some(guided),
            rng,
            |_, e| {
                let mut sp = [0.0_f32; SPATIAL_POOL_DIM];
                sp.copy_from_slice(e.spatial_pool);
                out_steps.push(SampledStepV2 {
                    action: e.action,
                    log_prob: e.log_prob,
                    value: e.value,
                    h_actor: e.h_actor,
                    h_critic: e.h_critic,
                    spatial_pool: sp,
                    aim_active: e.aim_active,
                    aim_mode: e.aim_mode,
                    aim_ang_bin: e.aim_ang_bin,
                    aim_dist_bin: e.aim_dist_bin,
                });
            },
        );
    }

    pub fn sample_action_decoupled_priv<R: Rng>(
        &self,
        obs: &SpatialObservation,
        priv_critic: &[f32; PRIV_CRITIC_DIM],
        h_actor_prev: &[f32; GRU_DIM_V2],
        h_critic_prev: &[f32; CRITIC_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> SampledStepV2 {
        let mut out = Vec::with_capacity(1);
        self.sample_actions_batch_priv(
            &[obs],
            &[*priv_critic],
            &[*h_actor_prev],
            &[*h_critic_prev],
            &[*mask],
            &[buf_runes],
            rng,
            &mut out,
        );
        out.pop().unwrap()
    }

    pub fn sample_action_decoupled<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_actor_prev: &[f32; GRU_DIM_V2],
        h_critic_prev: &[f32; CRITIC_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> SampledStepV2 {
        self.sample_action_decoupled_priv(
            obs,
            &[0.0_f32; PRIV_CRITIC_DIM],
            h_actor_prev,
            h_critic_prev,
            mask,
            buf_runes,
            rng,
        )
    }

    pub fn sample_action_with_aim_mask<R: Rng>(
        &self,
        obs: &SpatialObservation,
        h_prev: &[f32; GRU_DIM_V2],
        mask: &LiveActionMask,
        buf_runes: &[crate::runes::Rune],
        rng: &mut R,
    ) -> (SingleHandAction, f32, f32, [f32; GRU_DIM_V2], [f32; SPATIAL_POOL_DIM], bool) {
        let s = self.sample_action_decoupled(
            obs,
            h_prev,
            &[0.0_f32; CRITIC_DIM_V2],
            mask,
            buf_runes,
            rng,
        );
        (s.action, s.log_prob, s.value, s.h_actor, s.spatial_pool, s.aim_active)
    }

    pub fn sample_action_batch4<R: Rng>(
        &self,
        obs: &[SpatialObservation; 4],
        h_prevs: &[[f32; GRU_DIM_V2]; 4],
        masks: &[LiveActionMask; 4],
        rng: &mut R,
    ) -> ([SingleHandAction; 4], [f32; 4], [f32; 4], [[f32; GRU_DIM_V2]; 4]) {
        let obs_refs = [&obs[0], &obs[1], &obs[2], &obs[3]];
        let privs = [[0.0_f32; PRIV_CRITIC_DIM]; 4];
        let h_crits = [[0.0_f32; CRITIC_DIM_V2]; 4];
        let empty_buf: [&[crate::runes::Rune]; 4] = [&[]; 4];
        let mut acts = [SingleHandAction::default(); 4];
        let mut lps = [0.0_f32; 4];
        let mut vs = [0.0_f32; 4];
        let mut hs = [[0.0_f32; GRU_DIM_V2]; 4];
        self.sample_actions_batch_core(
            &obs_refs,
            &privs,
            h_prevs,
            &h_crits,
            masks,
            &empty_buf,
            None,
            rng,
            |b, e| {
                acts[b] = e.action;
                lps[b] = e.log_prob;
                vs[b] = e.value;
                hs[b] = e.h_actor;
            },
        );
        (acts, lps, vs, hs)
    }

    /// Fast `faer` BLAS-level GEMM Supervised Behavioral Cloning update.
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
        let a_offs = ActorOffsets::new(self);
        let c_offs = CriticOffsets::new(&self.critic);
        self.adam_m.resize(a_offs.total, 0.0);
        self.adam_v.resize(a_offs.total, 0.0);
        self.critic.adam_m.resize(c_offs.total, 0.0);
        self.critic.adam_v.resize(c_offs.total, 0.0);

        let mut indices: Vec<usize> = (0..n).collect();
        let mb = batch_size.max(32).min(n);
        let mut grads_a = vec![0.0_f32; a_offs.total];
        let mut grads_c = vec![0.0_f32; c_offs.total];

        let mut pools = vec![0.0_f32; mb * SPATIAL_POOL_DIM];
        let mut scalars = vec![0.0_f32; mb * SCALAR_OBS_DIM];
        let mut rune_bufs = vec![[0u8; RUNE_BUF_SLOTS]; mb];
        let mut rune_states = vec![0.0_f32; mb * RUNE_STATE_DIM];
        let mut privs = vec![[0.0_f32; PRIV_CRITIC_DIM]; mb];
        let mut h_prev = vec![0.0_f32; mb * GRU_DIM_V2];
        let h_prev_c = vec![0.0_f32; mb * CRITIC_DIM_V2];

        let mut a_ws = ActorWorkspace::default();
        let mut c_ws = CriticWorkspace::default();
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
                zero_actor_accum_grads(&mut grads_a, &a_offs);
                zero_critic_accum_grads(&mut grads_c, &c_offs);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                        .copy_from_slice(&smp.spatial_pool);
                    scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM]
                        .copy_from_slice(&smp.scalar);
                    rune_bufs[s] = smp.rune_buf_ids;
                    rune_states[s * RUNE_STATE_DIM..(s + 1) * RUNE_STATE_DIM].copy_from_slice(&smp.rune_state);
                    privs[s] = smp.priv_critic;
                    h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&smp.h_prev);
                }

                // Actor forward + backward
                a_ws.forward_trunk(self.as_trunk_ref(), &pools, &scalars, &rune_bufs, &rune_states, &h_prev, None, m);
                a_ws.forward_aim_heads(
                    self.as_trunk_ref(),
                    |s| samples[indices[start + s]].target_action.rune_act,
                    m,
                );
                a_ws.d_aim_mode.resize(m * 2, 0.0);
                ensure_len_f32(&mut a_ws.d_rel_ang, m * N_REL_ANG_BINS);
                ensure_len_f32(&mut a_ws.d_ego_ang, m * N_EGO_ANG_BINS);
                a_ws.d_dist.resize(m * N_DIST_BINS, 0.0);
                a_ws.d_move.resize(m * 3, 0.0);
                a_ws.d_jump.resize(m * 2, 0.0);
                ensure_len_f32(&mut a_ws.d_rune, m * RUNE_ACTION_COUNT);

                a_ws.d_rune[..m * RUNE_ACTION_COUNT].fill(0.0);
                a_ws.d_rel_ang[..m * N_REL_ANG_BINS].fill(0.0);
                a_ws.d_ego_ang[..m * N_EGO_ANG_BINS].fill(0.0);

                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    let (t_mode, t_ang, t_dist) = encode_discrete_polar_aim_target(
                        &smp.scalar,
                        smp.target_action.aim_dx,
                        smp.target_action.aim_dy,
                    );
                    let p_aim_mode = softmax2([a_ws.l_aim_mode[s * 2], a_ws.l_aim_mode[s * 2 + 1]]);
                    let p_rel = softmax_fixed::<N_REL_ANG_BINS>(
                        &a_ws.l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS],
                    );
                    let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(
                        &a_ws.l_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS],
                    );
                    let p_dist = softmax_fixed::<N_DIST_BINS>(
                        &a_ws.l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS],
                    );
                    let p_move = softmax3(
                        [a_ws.l_move[s * 3], a_ws.l_move[s * 3 + 1], a_ws.l_move[s * 3 + 2]],
                        &[true, true, true],
                    );
                    let p_jump = softmax2([a_ws.l_jump[s * 2], a_ws.l_jump[s * 2 + 1]]);
                    let lr_arr: &[f32; RUNE_ACTION_COUNT] = a_ws.l_rune
                        [s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]
                        .try_into()
                        .unwrap();
                    let p_rune = softmax_masked_47(lr_arr, &smp.mask.rune);

                    let t_move = (smp.target_action.move_dir as usize).min(2);
                    let t_jump = (smp.target_action.jump as usize).min(1);
                    let t_rune = (smp.target_action.rune_act as usize).min(RUNE_ACTION_COUNT - 1);

                    let ang_ce = if t_mode == 0 {
                        -p_rel[t_ang as usize].max(1e-8).ln()
                    } else {
                        -p_ego[t_ang as usize].max(1e-8).ln()
                    };
                    ep_loss += -p_move[t_move].max(1e-8).ln()
                        - p_jump[t_jump].max(1e-8).ln()
                        - 2.0 * p_rune[t_rune].max(1e-8).ln()
                        - p_aim_mode[t_mode as usize].max(1e-8).ln()
                        + 2.0 * ang_ce
                        - p_dist[t_dist as usize].max(1e-8).ln();

                    if argmax_slice(&p_rune) == t_rune {
                        ep_correct += 1;
                    }

                    let ang_w = if t_rune == 1 { 4.5 } else { 2.0 };
                    let dist_w = if t_rune == 1 { 2.5 } else { 1.0 };
                    let mode_w = if t_rune == 1 { 3.0 } else { 1.0 };
                    for i in 0..2 {
                        a_ws.d_aim_mode[s * 2 + i] =
                            mode_w * (p_aim_mode[i] - f32::from(i == t_mode as usize)) * inv_c;
                    }
                    if t_mode == 0 {
                        for i in 0..N_REL_ANG_BINS {
                            a_ws.d_rel_ang[s * N_REL_ANG_BINS + i] =
                                ang_w * (p_rel[i] - f32::from(i == t_ang as usize)) * inv_c;
                        }
                    } else {
                        for i in 0..N_EGO_ANG_BINS {
                            a_ws.d_ego_ang[s * N_EGO_ANG_BINS + i] =
                                ang_w * (p_ego[i] - f32::from(i == t_ang as usize)) * inv_c;
                        }
                    }
                    for i in 0..N_DIST_BINS {
                        a_ws.d_dist[s * N_DIST_BINS + i] =
                            dist_w * (p_dist[i] - f32::from(i == t_dist as usize)) * inv_c;
                    }
                    let jump_w = if t_jump == 1 { 5.0 } else { 1.0 };
                    let rune_w = if t_rune == 1 {
                        4.5
                    } else if t_rune == 2 {
                        0.30
                    } else if t_rune > 0 {
                        3.5
                    } else {
                        1.0
                    };
                    for i in 0..3 {
                        a_ws.d_move[s * 3 + i] = 1.5 * (p_move[i] - f32::from(i == t_move)) * inv_c;
                    }
                    for i in 0..2 {
                        a_ws.d_jump[s * 2 + i] = jump_w * (p_jump[i] - f32::from(i == t_jump)) * inv_c;
                    }
                    for i in 0..RUNE_ACTION_COUNT {
                        if smp.mask.rune[i] {
                            a_ws.d_rune[s * RUNE_ACTION_COUNT + i] =
                                rune_w * (p_rune[i] - f32::from(i == t_rune)) * inv_c;
                        }
                    }
                }

                a_ws.backward_trunk(
                    self,
                    &rune_bufs[..m],
                    &rune_states,
                    |s| samples[indices[start + s]].target_action.rune_act,
                    |_| true,
                    None,
                    false,
                    m,
                    &a_offs,
                    &mut grads_a,
                );
                let gnorm_a = l2_norm_f32(&grads_a);
                let clip_a = if gnorm_a > 3.0 && gnorm_a > 0.0 {
                    3.0 / gnorm_a
                } else {
                    1.0
                };
                self.adamw_step(&grads_a, clip_a, lr, 1e-4);

                // Critic forward + backward
                c_ws.forward_batch(
                    &self.critic,
                    &pools,
                    &scalars,
                    &rune_bufs,
                    &rune_states,
                    &privs[..m],
                    &h_prev_c[..m * CRITIC_DIM_V2],
                    None,
                    m,
                );
                c_ws.d_val.resize(m * N_VALUE_BINS, 0.0);
                for s in 0..m {
                    let smp = &samples[indices[start + s]];
                    let v_slice = &c_ws.val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    let dv_slice = &mut c_ws.d_val[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                    ep_loss += 0.5
                        * hl_gauss_kl_and_grad(smp.target_return, v_slice, 0.5 * inv_c, dv_slice);
                }
                c_ws.backward_batch(
                    &self.critic,
                    &rune_bufs[..m],
                    &rune_states,
                    None,
                    m,
                    &c_offs,
                    &mut grads_c,
                );
                let gnorm_c = l2_norm_f32(&grads_c);
                let clip_c = if gnorm_c > 1.5 && gnorm_c > 0.0 {
                    1.5 / gnorm_c
                } else {
                    1.0
                };
                self.critic.adamw_step(&grads_c, clip_c, lr * 1.5, 1e-4);

                ep_count += m;
                start = end;
            }
            last_loss = ep_loss / ep_count.max(1) as f32;
            last_acc = ep_correct as f32 / ep_count.max(1) as f32;
        }
        self.capture_bc_anchor();
        (last_loss, last_acc)
    }

    /// Full-minibatch `faer` BLAS-level GEMM PPO update with `T-BPTT = 32` across 2-layer `minGRU`.
    /// v4.7.3 minGRU-Safe Online Mirror Augmentation state recomputer.
    /// Recomputes exact mirrored `h_prev`, `h_prev_critic`, `log_prob`, and `value` sequentially from `h = 0`
    /// on full episode-start mirrored segments so `minGRU` hidden channels are never corrupted by unmirrored `h_init`
    /// and PPO Epoch-0 importance ratio is exactly 1.0.
    pub(crate) fn recompute_mirrored_segments(&self, batch: &mut [TransitionV2]) {
        let mut h_a = [0.0_f32; GRU_DIM_V2];
        let mut h_c = [0.0_f32; CRITIC_DIM_V2];
        for tr in batch.iter_mut() {
            tr.h_prev = h_a;
            tr.h_prev_critic = h_c;
            let fwd = self.forward_actor_from_pooled(
                &tr.spatial_pool,
                &tr.scalar,
                &tr.rune_buf_ids,
                &tr.rune_state,
                &h_a,
            );
            let p_move = softmax3(fwd.logits_move, &[true; 3]);
            let p_jump = softmax2(fwd.logits_jump);
            let p_rune = softmax_masked_47(&fwd.logits_rune, &tr.mask.rune);
            let mut lp = p_move[(tr.action.move_dir as usize).min(2)].max(1e-8).ln()
                + p_jump[(tr.action.jump as usize).min(1)].max(1e-8).ln()
                + p_rune[(tr.action.rune_act as usize).min(RUNE_ACTION_COUNT - 1)]
                    .max(1e-8)
                    .ln();
            if tr.aim_active {
                let (ml, rl, el, dl) = self.eval_aim_conditioned(&fwd.aim_ctx_pre, tr.action.rune_act);
                let pm = softmax2(ml);
                let pd = softmax_fixed::<N_DIST_BINS>(&dl);
                let ang_p = if tr.aim_mode == 0 {
                    softmax_fixed::<N_REL_ANG_BINS>(&rl)[(tr.aim_ang_bin as usize).min(N_REL_ANG_BINS - 1)]
                } else {
                    softmax_fixed::<N_EGO_ANG_BINS>(&el)[(tr.aim_ang_bin as usize).min(N_EGO_ANG_BINS - 1)]
                };
                lp += pm[(tr.aim_mode as usize).min(1)].max(1e-8).ln()
                    + ang_p.max(1e-8).ln()
                    + pd[(tr.aim_dist_bin as usize).min(N_DIST_BINS - 1)].max(1e-8).ln();
            }
            tr.log_prob = lp;
            let (val, next_hc) = INFER_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let privs = [tr.priv_critic];
                sc.critic_ws.forward_batch(
                    &self.critic,
                    &tr.spatial_pool,
                    &tr.scalar,
                    std::slice::from_ref(&tr.rune_buf_ids),
                    &tr.rune_state,
                    &privs,
                    &h_c,
                    None,
                    1,
                );
                let probs = softmax_value_bins(&sc.critic_ws.val_raw[..N_VALUE_BINS]);
                let mut nhc = [0.0_f32; CRITIC_DIM_V2];
                nhc.copy_from_slice(&sc.critic_ws.h_new[..CRITIC_DIM_V2]);
                (hl_gauss_expected_value(&probs), nhc)
            });
            tr.value = val;
            if tr.done || tr.truncated {
                h_a = [0.0_f32; GRU_DIM_V2];
                h_c = [0.0_f32; CRITIC_DIM_V2];
            } else {
                h_a = fwd.h_actor;
                h_c = next_hc;
            }
        }
    }

    pub fn ppo_update_faer(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        self.ppo_update_faer_impl(batch, cfg, false)
    }

    pub fn ppo_update_faer_hierarchical(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        self.ppo_update_faer_impl(batch, cfg, true)
    }

    fn ppo_update_faer_impl(
        &mut self,
        batch: &[TransitionV2],
        cfg: &RlConfig,
        hierarchical_rune_entropy: bool,
    ) -> PpoStats {
        let n = batch.len();
        if n == 0 {
            return PpoStats::default();
        }
        let a_offs = ActorOffsets::new(self);
        let c_offs = CriticOffsets::new(&self.critic);
        self.adam_m.resize(a_offs.total, 0.0);
        self.adam_v.resize(a_offs.total, 0.0);
        self.critic.adam_m.resize(c_offs.total, 0.0);
        self.critic.adam_v.resize(c_offs.total, 0.0);

        let mut upd_stats = PpoStats::default();
        PPO_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let PpoScratch {
                advantages,
                returns,
                grads_a,
                grads_c,
                pools,
                scalars,
                rune_bufs,
                rune_states,
                privs,
                h_prev,
                h_prev_c,
                seq_cont,
                bptt_reset,
                a_ws,
                c_ws,
                anc_p_rune,
                anc_p_mode,
                anc_p_rel,
                anc_p_ego,
                anc_p_dist,
            } = &mut *sc;

            ensure_len_f32(advantages, n);
            ensure_len_f32(returns, n);
            let adv_s = &mut advantages[..n];
            let ret_s = &mut returns[..n];
            if batch.iter().all(|tr| tr.precomputed_gae) {
                for t in 0..n {
                    adv_s[t] = batch[t].advantage;
                    ret_s[t] = batch[t].ret;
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
                    adv_s[t] = gae;
                    ret_s[t] = gae + batch[t].value;
                }
            }
            let mean_adv = adv_s.iter().sum::<f32>() / (n as f32);
            let var_adv = adv_s
                .iter()
                .map(|a| (a - mean_adv).powi(2))
                .sum::<f32>()
                / (n as f32);
            let std_adv = var_adv.sqrt().max(1e-6);
            for a in adv_s.iter_mut() {
                *a = (*a - mean_adv) / std_adv;
            }

            let mb = cfg.minibatch_size.max(32).min(n);
            grads_a.resize(a_offs.total, 0.0);
            grads_c.resize(c_offs.total, 0.0);

            ensure_len_f32(pools, mb * SPATIAL_POOL_DIM);
            ensure_len_f32(scalars, mb * SCALAR_OBS_DIM);
            ensure_len_f32(rune_states, mb * RUNE_STATE_DIM);
            rune_bufs.resize(mb, [0; RUNE_BUF_SLOTS]);
            privs.resize(mb, [0.0_f32; PRIV_CRITIC_DIM]);
            ensure_len_f32(h_prev, mb * GRU_DIM_V2);
            ensure_len_f32(h_prev_c, mb * CRITIC_DIM_V2);
            seq_cont.resize(mb, false);
            bptt_reset.resize(mb, false);

            self.ppo_step_count = self.ppo_step_count.saturating_add(1);
            let kl_w = if self.kl_anchor.is_some() && self.ppo_step_count <= 360 {
                0.022 * (1.0 - ((self.ppo_step_count - 1) as f32) / 360.0)
            } else {
                0.0
            };
            if self.ppo_step_count > 360 && self.kl_anchor.is_some() {
                self.kl_anchor = None;
            }
            let has_kl_anchor = kl_w > 1e-6 && self.kl_anchor.is_some();
            if has_kl_anchor {
                if let Some(ref anchor) = self.kl_anchor {
                    ensure_len_f32(anc_p_rune, n * RUNE_ACTION_COUNT);
                    ensure_len_f32(anc_p_mode, n * 2);
                    ensure_len_f32(anc_p_rel, n * N_REL_ANG_BINS);
                    ensure_len_f32(anc_p_ego, n * N_EGO_ANG_BINS);
                    ensure_len_f32(anc_p_dist, n * N_DIST_BINS);
                    let mut start = 0;
                    while start < n {
                        let end = (start + mb).min(n);
                        let m = end - start;
                        for s in 0..m {
                            let tr = &batch[start + s];
                            pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                                .copy_from_slice(&tr.spatial_pool);
                            scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM]
                                .copy_from_slice(&tr.scalar);
                            rune_bufs[s] = tr.rune_buf_ids;
                        rune_states[s * RUNE_STATE_DIM..(s + 1) * RUNE_STATE_DIM].copy_from_slice(&tr.rune_state);
                            rune_states[s * RUNE_STATE_DIM..(s + 1) * RUNE_STATE_DIM].copy_from_slice(&tr.rune_state);
                            h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&tr.h_prev);
                            seq_cont[s] = if s > 0 {
                                let p = &batch[start + s - 1];
                                !(p.done || p.terminated || p.truncated)
                            } else {
                                false
                            };
                        }
                        let tr_ref = anchor.as_trunk_ref();
                        a_ws.forward_trunk(tr_ref, pools, scalars, rune_bufs, rune_states, h_prev, Some(&seq_cont[..m]), m);
                        a_ws.forward_aim_heads(tr_ref, |s| batch[start + s].action.rune_act, m);
                        for s in 0..m {
                            let idx = start + s;
                            let tr = &batch[idx];
                            let lr_arr: &[f32; RUNE_ACTION_COUNT] = a_ws.l_rune
                                [s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]
                                .try_into()
                                .unwrap();
                            let pm = softmax_masked_47(lr_arr, &tr.mask.rune);
                            anc_p_rune[idx * RUNE_ACTION_COUNT..(idx + 1) * RUNE_ACTION_COUNT]
                                .copy_from_slice(&pm);
                            let p_m = softmax2([a_ws.l_aim_mode[s * 2], a_ws.l_aim_mode[s * 2 + 1]]);
                            anc_p_mode[idx * 2..idx * 2 + 2].copy_from_slice(&p_m);
                            let p_r = softmax_fixed::<N_REL_ANG_BINS>(
                                &a_ws.l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS],
                            );
                            anc_p_rel[idx * N_REL_ANG_BINS..(idx + 1) * N_REL_ANG_BINS]
                                .copy_from_slice(&p_r);
                            let p_e = softmax_fixed::<N_EGO_ANG_BINS>(
                                &a_ws.l_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS],
                            );
                            anc_p_ego[idx * N_EGO_ANG_BINS..(idx + 1) * N_EGO_ANG_BINS]
                                .copy_from_slice(&p_e);
                            let p_d = softmax_fixed::<N_DIST_BINS>(
                                &a_ws.l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS],
                            );
                            anc_p_dist[idx * N_DIST_BINS..(idx + 1) * N_DIST_BINS].copy_from_slice(&p_d);
                        }
                        start = end;
                    }
                }
            }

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
                    zero_actor_accum_grads(&mut grads_a[..a_offs.total], &a_offs);
                    zero_critic_accum_grads(&mut grads_c[..c_offs.total], &c_offs);

                    for s in 0..m {
                        let tr = &batch[start + s];
                        pools[s * SPATIAL_POOL_DIM..(s + 1) * SPATIAL_POOL_DIM]
                            .copy_from_slice(&tr.spatial_pool);
                        scalars[s * SCALAR_OBS_DIM..(s + 1) * SCALAR_OBS_DIM]
                            .copy_from_slice(&tr.scalar);
                        rune_bufs[s] = tr.rune_buf_ids;
                        privs[s] = tr.priv_critic;
                        h_prev[s * GRU_DIM_V2..(s + 1) * GRU_DIM_V2].copy_from_slice(&tr.h_prev);
                        h_prev_c[s * CRITIC_DIM_V2..(s + 1) * CRITIC_DIM_V2]
                            .copy_from_slice(&tr.h_prev_critic);
                        seq_cont[s] = if s > 0 {
                            let p = &batch[start + s - 1];
                            !(p.done || p.terminated || p.truncated)
                        } else {
                            false
                        };
                        bptt_reset[s] = tr.done || tr.terminated || tr.truncated;
                    }

                    let actor_ref = self.as_trunk_ref();
                    a_ws.forward_trunk(
                        actor_ref,
                        pools,
                        scalars,
                        rune_bufs,
                        rune_states,
                        h_prev,
                        Some(&seq_cont[..m]),
                        m,
                    );
                    a_ws.forward_aim_heads(actor_ref, |s| batch[start + s].action.rune_act, m);
                    ensure_len_f32(&mut a_ws.l_aux, m * AUX_DIM);
                    gemm_fwd_bias(
                        &a_ws.feat,
                        m,
                        ACTOR_GRU_DIM,
                        &self.head_aux.w,
                        &self.head_aux.b,
                        AUX_DIM,
                        &mut a_ws.l_aux,
                    );

                    ensure_len_f32(&mut a_ws.d_aim_mode, m * 2);
                    ensure_len_f32(&mut a_ws.d_rel_ang, m * N_REL_ANG_BINS);
                    ensure_len_f32(&mut a_ws.d_ego_ang, m * N_EGO_ANG_BINS);
                    ensure_len_f32(&mut a_ws.d_dist, m * N_DIST_BINS);
                    ensure_len_f32(&mut a_ws.d_move, m * 3);
                    ensure_len_f32(&mut a_ws.d_jump, m * 2);
                    ensure_len_f32(&mut a_ws.d_rune, m * RUNE_ACTION_COUNT);
                    ensure_len_f32(&mut a_ws.d_aux, m * AUX_DIM);

                    a_ws.d_aim_mode[..m * 2].fill(0.0);
                    a_ws.d_rel_ang[..m * N_REL_ANG_BINS].fill(0.0);
                    a_ws.d_ego_ang[..m * N_EGO_ANG_BINS].fill(0.0);
                    a_ws.d_dist[..m * N_DIST_BINS].fill(0.0);
                    a_ws.d_move[..m * 3].fill(0.0);
                    a_ws.d_jump[..m * 2].fill(0.0);
                    a_ws.d_rune[..m * RUNE_ACTION_COUNT].fill(0.0);
                    a_ws.d_aux[..m * AUX_DIM].fill(0.0);

                    let mut aux_valid_cnt = 0usize;
                    for s in 0..m {
                        let idx = start + s;
                        let tr = &batch[idx];
                        if !(tr.done || tr.terminated || tr.truncated)
                            && idx + 1 < n
                            && tr.scalar[OPP_BASE + 9].abs() > 0.5
                            && batch[idx + 1].scalar[OPP_BASE + 9].abs() > 0.5
                        {
                            aux_valid_cnt += 1;
                        }
                    }
                    let aux_w = if aux_valid_cnt > 0 {
                        0.08 / (aux_valid_cnt as f32)
                    } else {
                        0.0
                    };
                    if aux_w > 0.0 {
                        for s in 0..m {
                            let idx = start + s;
                            let tr = &batch[idx];
                            if !(tr.done || tr.terminated || tr.truncated)
                                && idx + 1 < n
                                && tr.scalar[OPP_BASE + 9].abs() > 0.5
                                && batch[idx + 1].scalar[OPP_BASE + 9].abs() > 0.5
                            {
                                let nxt = &batch[idx + 1];
                                let tgt = [
                                    ((nxt.scalar[OPP_BASE] - tr.scalar[OPP_BASE]) * 10.0).clamp(-1.5, 1.5),
                                    ((nxt.scalar[OPP_BASE + 1] - tr.scalar[OPP_BASE + 1]) * 10.0).clamp(-1.5, 1.5),
                                    nxt.scalar[OPP_BASE + 2],
                                    nxt.scalar[OPP_BASE + 3],
                                    tr.step_dmg_signal,
                                    nxt.scalar[2],
                                    nxt.scalar[3],
                                    0.5 * (nxt.scalar[74] + nxt.scalar[75]),
                                    ((nxt.scalar[7] - tr.scalar[7]) * 5.0).clamp(-1.5, 1.5),
                                ];
                                let pred = &a_ws.l_aux[s * AUX_DIM..(s + 1) * AUX_DIM];
                                for k in 0..AUX_DIM {
                                    a_ws.d_aux[s * AUX_DIM + k] = (pred[k] - tgt[k]).clamp(-1.0, 1.0) * aux_w;
                                }
                            }
                        }
                    }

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
                        let adv = adv_s[start + s];
                        let p_mode = softmax2([a_ws.l_aim_mode[s * 2], a_ws.l_aim_mode[s * 2 + 1]]);
                        let p_rel = softmax_fixed::<N_REL_ANG_BINS>(
                            &a_ws.l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS],
                        );
                        let p_ego = softmax_fixed::<N_EGO_ANG_BINS>(
                            &a_ws.l_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS],
                        );
                        let p_dist = softmax_fixed::<N_DIST_BINS>(
                            &a_ws.l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS],
                        );
                        let p_move = softmax3(
                            [a_ws.l_move[s * 3], a_ws.l_move[s * 3 + 1], a_ws.l_move[s * 3 + 2]],
                            &[true, true, true],
                        );
                        let p_jump = softmax2([a_ws.l_jump[s * 2], a_ws.l_jump[s * 2 + 1]]);
                        let lr_arr: &[f32; RUNE_ACTION_COUNT] = a_ws.l_rune
                            [s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]
                            .try_into()
                            .unwrap();
                        let p_rune = softmax_masked_47(lr_arr, &tr.mask.rune);

                        let mut new_lp = p_move[tr.action.move_dir as usize].max(1e-8).ln()
                            + p_jump[tr.action.jump as usize].max(1e-8).ln()
                            + p_rune[tr.action.rune_act as usize].max(1e-8).ln();
                        if tr.aim_active {
                            new_lp += p_mode[(tr.aim_mode as usize).min(1)].max(1e-8).ln()
                                + if tr.aim_mode == 0 {
                                    p_rel[(tr.aim_ang_bin as usize).min(N_REL_ANG_BINS - 1)]
                                        .max(1e-8)
                                        .ln()
                                } else {
                                    p_ego[(tr.aim_ang_bin as usize).min(N_EGO_ANG_BINS - 1)]
                                        .max(1e-8)
                                        .ln()
                                }
                                + p_dist[(tr.aim_dist_bin as usize).min(N_DIST_BINS - 1)]
                                    .max(1e-8)
                                    .ln();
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
                            cat_logit_grad_slice(
                                &p_mode,
                                (tr.aim_mode as usize).min(1),
                                d_lp_aim,
                                ent_w_aim,
                                &mut a_ws.d_aim_mode[s * 2..(s + 1) * 2],
                            );
                            cat_logit_grad_slice(
                                &p_dist,
                                (tr.aim_dist_bin as usize).min(N_DIST_BINS - 1),
                                d_lp_aim,
                                ent_w_aim,
                                &mut a_ws.d_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS],
                            );
                            if tr.aim_mode == 0 {
                                cat_logit_grad_slice(
                                    &p_rel,
                                    (tr.aim_ang_bin as usize).min(N_REL_ANG_BINS - 1),
                                    d_lp_aim,
                                    ent_w_aim,
                                    &mut a_ws.d_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS],
                                );
                            } else {
                                cat_logit_grad_slice(
                                    &p_ego,
                                    (tr.aim_ang_bin as usize).min(N_EGO_ANG_BINS - 1),
                                    d_lp_aim,
                                    ent_w_aim,
                                    &mut a_ws.d_ego_ang[s * N_EGO_ANG_BINS..(s + 1) * N_EGO_ANG_BINS],
                                );
                            }
                        }

                        let n_valid_rune = tr.mask.rune.iter().filter(|&&b| b).count();
                        let ent_w_rune_s = if n_valid_rune <= 3 {
                            0.0
                        } else {
                            -(cfg.entropy_coef * (n_valid_rune as f32).ln() * inv_ln_rune) / count
                        };
                        let ent_w_ctrl = -cfg.entropy_coef / count;

                        cat_logit_grad_slice(
                            &p_move,
                            tr.action.move_dir as usize,
                            d_lp,
                            ent_w_move,
                            &mut a_ws.d_move[s * 3..(s + 1) * 3],
                        );
                        cat_logit_grad_slice(
                            &p_jump,
                            tr.action.jump as usize,
                            d_lp,
                            ent_w_move,
                            &mut a_ws.d_jump[s * 2..(s + 1) * 2],
                        );
                        let dr = &mut a_ws.d_rune[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT];
                        cat_logit_grad_slice(&p_rune, tr.action.rune_act as usize, d_lp, 0.0, dr);
                        if hierarchical_rune_entropy {
                            add_hierarchical_control_entropy_grad(&p_rune, &tr.mask.rune, ent_w_ctrl, dr);
                        } else if ent_w_rune_s != 0.0 {
                            add_conditional_entropy_grad(&p_rune, &tr.mask.rune, 0, Some(2), ent_w_rune_s, dr);
                        }
                        let n_valid_w = (3..3 + crate::runes::Rune::COUNT).filter(|&i| tr.mask.rune[i]).count();
                        if n_valid_w >= 4 {
                            let ent_w_weave = -(0.0415 * (n_valid_w as f32).ln() * inv_ln_rune) / count;
                            add_conditional_entropy_grad(&p_rune, &tr.mask.rune, 3, None, ent_w_weave, dr);
                        }

                        if has_kl_anchor {
                            let idx = start + s;
                            let q_rune = &anc_p_rune[idx * RUNE_ACTION_COUNT..(idx + 1) * RUNE_ACTION_COUNT];
                            let kl_r = kl_w / count;
                            for i in 0..RUNE_ACTION_COUNT {
                                if tr.mask.rune[i] && i != 2 {
                                    a_ws.d_rune[s * RUNE_ACTION_COUNT + i] += kl_r * (p_rune[i] - q_rune[i]);
                                }
                            }
                            if tr.aim_active {
                                let kl_a = (kl_w * aim_scale.min(4.0)) / count;
                                let q_mode = &anc_p_mode[idx * 2..(idx + 1) * 2];
                                for i in 0..2 {
                                    a_ws.d_aim_mode[s * 2 + i] += kl_a * (p_mode[i] - q_mode[i]);
                                }
                                let q_dist = &anc_p_dist[idx * N_DIST_BINS..(idx + 1) * N_DIST_BINS];
                                for i in 0..N_DIST_BINS {
                                    a_ws.d_dist[s * N_DIST_BINS + i] += kl_a * (p_dist[i] - q_dist[i]);
                                }
                                if tr.aim_mode == 0 {
                                    let q_rel = &anc_p_rel[idx * N_REL_ANG_BINS..(idx + 1) * N_REL_ANG_BINS];
                                    for i in 0..N_REL_ANG_BINS {
                                        a_ws.d_rel_ang[s * N_REL_ANG_BINS + i] += kl_a * (p_rel[i] - q_rel[i]);
                                    }
                                } else {
                                    let q_ego = &anc_p_ego[idx * N_EGO_ANG_BINS..(idx + 1) * N_EGO_ANG_BINS];
                                    for i in 0..N_EGO_ANG_BINS {
                                        a_ws.d_ego_ang[s * N_EGO_ANG_BINS + i] += kl_a * (p_ego[i] - q_ego[i]);
                                    }
                                }
                            }
                        }
                    }

                    a_ws.backward_trunk(
                        self,
                        &rune_bufs[..m],
                        rune_states,
                        |s| batch[start + s].action.rune_act,
                        |s| batch[start + s].aim_active,
                        Some(&bptt_reset[..m]),
                        true,
                        m,
                        &a_offs,
                        &mut grads_a[..a_offs.total],
                    );
                    let gnorm_a = l2_norm_f32(&grads_a[..a_offs.total]);
                    let clip_a = if gnorm_a > cfg.max_grad_norm && gnorm_a > 0.0 {
                        cfg.max_grad_norm / gnorm_a
                    } else {
                        1.0
                    };
                    self.adamw_step(&grads_a[..a_offs.total], clip_a, cfg.lr, cfg.weight_decay);

                    c_ws.forward_batch(
                        &self.critic,
                        pools,
                        scalars,
                        rune_bufs,
                        rune_states,
                        &privs[..m],
                        h_prev_c,
                        Some(&seq_cont[..m]),
                        m,
                    );
                    ensure_len_f32(&mut c_ws.d_val, m * N_VALUE_BINS);
                    let mut mb_vloss = 0.0_f32;
                    for s in 0..m {
                        let v_slice = &c_ws.val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                        let dv_slice = &mut c_ws.d_val[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS];
                        mb_vloss += hl_gauss_kl_and_grad(
                            ret_s[start + s],
                            v_slice,
                            cfg.value_coef / count,
                            dv_slice,
                        );
                    }
                    c_ws.backward_batch(
                        &self.critic,
                        &rune_bufs[..m],
                        rune_states,
                        Some(&bptt_reset[..m]),
                        m,
                        &c_offs,
                        &mut grads_c[..c_offs.total],
                    );
                    let gnorm_c = l2_norm_f32(&grads_c[..c_offs.total]);
                    let clip_c = if gnorm_c > cfg.max_grad_norm && gnorm_c > 0.0 {
                        cfg.max_grad_norm / gnorm_c
                    } else {
                        1.0
                    };
                    self.critic
                        .adamw_step(&grads_c[..c_offs.total], clip_c, cfg.lr * 1.5, cfg.weight_decay);

                    total_ploss += mb_ploss / count;
                    total_vloss += mb_vloss / count;
                    total_ent += mb_ent / count;
                    total_gnorm += gnorm_a;
                    updates += 1;
                    start = end;
                }

                if epoch_kl_cnt > 0 && (epoch_kl_sum / epoch_kl_cnt as f32) > 0.04 {
                    break 'epochs;
                }
            }

            let u = updates.max(1) as f32;
            upd_stats = PpoStats {
                policy_loss: total_ploss / u,
                value_loss: total_vloss / u,
                entropy: total_ent / u,
                grad_norm: total_gnorm / u,
            };
        });
        upd_stats
    }

    pub fn ppo_update(&mut self, batch: &[TransitionV2], cfg: &RlConfig) -> PpoStats {
        self.ppo_update_faer(batch, cfg)
    }

    fn adamw_step(&mut self, grads: &[f32], clip_scale: f32, lr: f32, wd: f32) {
        self.adam_t = self.adam_t.saturating_add(1);
        adamw_apply(
            &mut self.adam_m,
            &mut self.adam_v,
            self.adam_t,
            grads,
            clip_scale,
            lr,
            wd,
            &mut [
                (&mut self.enc.local_conv.w, true),
                (&mut self.enc.local_conv.b, false),
                (&mut self.enc.global_conv.w, true),
                (&mut self.enc.global_conv.b, false),
                (&mut self.enc.proj_enc.w, true),
                (&mut self.enc.proj_enc.b, false),
                (&mut self.enc.field_enc.w, true),
                (&mut self.enc.field_enc.b, false),
                (&mut self.enc.opp_enc.w, true),
                (&mut self.enc.opp_enc.b, false),
                (&mut self.enc.buf_emb, true),
                (&mut self.enc.buf_pool_emb, true),
                (&mut self.enc.buf_pos_emb, true),
                (&mut self.enc.buf_res_emb, true),
                (&mut self.enc.buf_pool_res_emb, true),
                (&mut self.enc.buf_conv_w, true),
                (&mut self.enc.buf_conv_b, false),
                (&mut self.enc.rune_state_enc.w, true),
                (&mut self.enc.rune_state_enc.b, false),
                (&mut self.enc.attn_q.w, true),
                (&mut self.enc.attn_q.b, false),
                (&mut self.enc.proj_kv.w, true),
                (&mut self.enc.proj_kv.b, false),
                (&mut self.enc.field_kv.w, true),
                (&mut self.enc.field_kv.b, false),
                (&mut self.enc.opp_kv.w, true),
                (&mut self.enc.opp_kv.b, false),
                (&mut self.fc_fused.w, true),
                (&mut self.fc_fused.b, false),
                (&mut self.swi_gate.w, true),
                (&mut self.swi_gate.b, false),
                (&mut self.swi_up.w, true),
                (&mut self.swi_up.b, false),
                (&mut self.swi_down.w, true),
                (&mut self.swi_down.b, false),
                (&mut self.gru1.w_z.w, true),
                (&mut self.gru1.w_z.b, false),
                (&mut self.gru1.w_n.w, true),
                (&mut self.gru1.w_n.b, false),
                (&mut self.gru2.w_z.w, true),
                (&mut self.gru2.w_z.b, false),
                (&mut self.gru2.w_n.w, true),
                (&mut self.gru2.w_n.b, false),
                (&mut self.head_move.w, true),
                (&mut self.head_move.b, false),
                (&mut self.head_jump.w, true),
                (&mut self.head_jump.b, false),
                (&mut self.head_rune.w, true),
                (&mut self.head_rune.b, false),
                (&mut self.aim_ctx.w, true),
                (&mut self.aim_ctx.b, false),
                (&mut self.aim_rune_emb, true),
                (&mut self.head_aim_mode.w, true),
                (&mut self.head_aim_mode.b, false),
                (&mut self.head_aim_ang.w, true),
                (&mut self.head_aim_ang.b, false),
                (&mut self.head_aim_ego_ang.w, true),
                (&mut self.head_aim_ego_ang.b, false),
                (&mut self.head_aim_dist.w, true),
                (&mut self.head_aim_dist.b, false),
                (&mut self.head_aux.w, true),
                (&mut self.head_aux.b, false),
            ],
        );
    }

    pub fn save_v2<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string(self).map_err(|e| format!("serialize v2: {e}"))?;
        crate::rl::checkpoint::atomic_write_bytes(path, json.as_bytes())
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
fn l2_norm_f32(s: &[f32]) -> f32 {
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let mut chunks = s.chunks_exact(16);
    for c in &mut chunks {
        let a = f32x8::new([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let b = f32x8::new([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        acc0 = a.mul_add(a, acc0);
        acc1 = b.mul_add(b, acc1);
    }
    let mut total = (acc0 + acc1).reduce_add();
    let mut rem8 = chunks.remainder().chunks_exact(8);
    for c in &mut rem8 {
        let a = f32x8::new([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        total += (a * a).reduce_add();
    }
    for &x in rem8.remainder() {
        total += x * x;
    }
    total.sqrt()
}

#[inline]
fn adamw_apply(
    adam_m: &mut [f32],
    adam_v: &mut [f32],
    adam_t: u32,
    grads: &[f32],
    clip_scale: f32,
    lr: f32,
    wd: f32,
    slices: &mut [(&mut [f32], bool)],
) {
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let one_m_b1 = 1.0_f32 - b1;
    let one_m_b2 = 1.0_f32 - b2;
    let eps = 1e-8_f32;
    let inv_bc1 = 1.0_f32 / (1.0 - b1.powi(adam_t as i32));
    let inv_bc2 = 1.0_f32 / (1.0 - b2.powi(adam_t as i32));

    let v_b1 = f32x8::splat(b1);
    let v_1mb1 = f32x8::splat(one_m_b1);
    let v_b2 = f32x8::splat(b2);
    let v_1mb2 = f32x8::splat(one_m_b2);
    let v_clip = f32x8::splat(clip_scale);
    let v_inv_bc1 = f32x8::splat(inv_bc1);
    let v_inv_bc2 = f32x8::splat(inv_bc2);
    let v_lr = f32x8::splat(lr);
    let v_eps = f32x8::splat(eps);
    let v_zero = f32x8::ZERO;

    let mut idx = 0usize;
    for (params, apply_wd) in slices.iter_mut() {
        let len = params.len();
        let m_slice = &mut adam_m[idx..idx + len];
        let v_slice = &mut adam_v[idx..idx + len];
        let g_slice = &grads[idx..idx + len];
        let decay = if *apply_wd { 1.0 - lr * wd } else { 1.0 };
        let v_decay = f32x8::splat(decay);

        let simd_len = len & !15;
        let mut i = 0usize;
        while i < simd_len {
            let p0 = f32x8::new(params[i..i + 8].try_into().unwrap());
            let p1 = f32x8::new(params[i + 8..i + 16].try_into().unwrap());
            let m0 = f32x8::new(m_slice[i..i + 8].try_into().unwrap());
            let m1 = f32x8::new(m_slice[i + 8..i + 16].try_into().unwrap());
            let v0 = f32x8::new(v_slice[i..i + 8].try_into().unwrap());
            let v1 = f32x8::new(v_slice[i + 8..i + 16].try_into().unwrap());
            let g0 = f32x8::new(g_slice[i..i + 8].try_into().unwrap()) * v_clip;
            let g1 = f32x8::new(g_slice[i + 8..i + 16].try_into().unwrap()) * v_clip;

            let fin0 = (g0 - g0).cmp_eq(v_zero);
            let fin1 = (g1 - g1).cmp_eq(v_zero);

            let m0_n = v_b1.mul_add(m0, v_1mb1 * g0);
            let m1_n = v_b1.mul_add(m1, v_1mb1 * g1);
            let v0_n = v_b2.mul_add(v0, v_1mb2 * (g0 * g0));
            let v1_n = v_b2.mul_add(v1, v_1mb2 * (g1 * g1));

            let p0_upd = p0 * v_decay - v_lr * (m0_n * v_inv_bc1) / ((v0_n * v_inv_bc2).sqrt() + v_eps);
            let p1_upd = p1 * v_decay - v_lr * (m1_n * v_inv_bc1) / ((v1_n * v_inv_bc2).sqrt() + v_eps);

            m_slice[i..i + 8].copy_from_slice(&fin0.blend(m0_n, m0).to_array());
            m_slice[i + 8..i + 16].copy_from_slice(&fin1.blend(m1_n, m1).to_array());
            v_slice[i..i + 8].copy_from_slice(&fin0.blend(v0_n, v0).to_array());
            v_slice[i + 8..i + 16].copy_from_slice(&fin1.blend(v1_n, v1).to_array());
            params[i..i + 8].copy_from_slice(&fin0.blend(p0_upd, p0).to_array());
            params[i + 8..i + 16].copy_from_slice(&fin1.blend(p1_upd, p1).to_array());
            i += 16;
        }
        while i < len {
            let g = g_slice[i] * clip_scale;
            if g.is_finite() {
                let m = b1 * m_slice[i] + one_m_b1 * g;
                let v = b2 * v_slice[i] + one_m_b2 * g * g;
                m_slice[i] = m;
                v_slice[i] = v;
                let m_hat = m * inv_bc1;
                let v_hat = v * inv_bc2;
                params[i] = params[i] * decay - lr * m_hat / (v_hat.sqrt() + eps);
            }
            i += 1;
        }
        idx += len;
    }
    debug_assert_eq!(idx, grads.len());
}

struct SampleStepEmit<'a> {
    action: SingleHandAction,
    log_prob: f32,
    value: f32,
    h_actor: [f32; GRU_DIM_V2],
    h_critic: [f32; CRITIC_DIM_V2],
    spatial_pool: &'a [f32],
    aim_mode: u8,
    aim_ang_bin: u8,
    aim_dist_bin: u8,
    aim_active: bool,
}

#[inline]
fn gemm_fwd_1row(x: &[f32], in_d: usize, w: &[f32], b: &[f32], out_d: usize, y: &mut [f32]) {
    let simd = in_d & !7;
    let mut o = 0;
    while o + 4 <= out_d {
        let w0 = &w[o * in_d..(o + 1) * in_d];
        let w1 = &w[(o + 1) * in_d..(o + 2) * in_d];
        let w2 = &w[(o + 2) * in_d..(o + 3) * in_d];
        let w3 = &w[(o + 3) * in_d..(o + 4) * in_d];
        let mut a0 = f32x8::ZERO;
        let mut a1 = f32x8::ZERO;
        let mut a2 = f32x8::ZERO;
        let mut a3 = f32x8::ZERO;
        let mut i = 0;
        while i < simd {
            let vx = f32x8::new(x[i..i + 8].try_into().unwrap());
            a0 = f32x8::new(w0[i..i + 8].try_into().unwrap()).mul_add(vx, a0);
            a1 = f32x8::new(w1[i..i + 8].try_into().unwrap()).mul_add(vx, a1);
            a2 = f32x8::new(w2[i..i + 8].try_into().unwrap()).mul_add(vx, a2);
            a3 = f32x8::new(w3[i..i + 8].try_into().unwrap()).mul_add(vx, a3);
            i += 8;
        }
        let mut s0 = b[o] + a0.reduce_add();
        let mut s1 = b[o + 1] + a1.reduce_add();
        let mut s2 = b[o + 2] + a2.reduce_add();
        let mut s3 = b[o + 3] + a3.reduce_add();
        while i < in_d {
            let xi = x[i];
            s0 += w0[i] * xi;
            s1 += w1[i] * xi;
            s2 += w2[i] * xi;
            s3 += w3[i] * xi;
            i += 1;
        }
        y[o] = s0;
        y[o + 1] = s1;
        y[o + 2] = s2;
        y[o + 3] = s3;
        o += 4;
    }
    while o < out_d {
        let wo = &w[o * in_d..(o + 1) * in_d];
        let mut a = f32x8::ZERO;
        let mut i = 0;
        while i < simd {
            a = f32x8::new(wo[i..i + 8].try_into().unwrap())
                .mul_add(f32x8::new(x[i..i + 8].try_into().unwrap()), a);
            i += 8;
        }
        let mut s = b[o] + a.reduce_add();
        while i < in_d {
            s += wo[i] * x[i];
            i += 1;
        }
        y[o] = s;
        o += 1;
    }
}

#[inline]
fn gemm_fwd_2rows(
    x0: &[f32],
    x1: &[f32],
    in_d: usize,
    w: &[f32],
    b: &[f32],
    out_d: usize,
    y0: &mut [f32],
    y1: &mut [f32],
) {
    let simd = in_d & !7;
    let mut o = 0;
    while o + 4 <= out_d {
        let w0 = &w[o * in_d..(o + 1) * in_d];
        let w1 = &w[(o + 1) * in_d..(o + 2) * in_d];
        let w2 = &w[(o + 2) * in_d..(o + 3) * in_d];
        let w3 = &w[(o + 3) * in_d..(o + 4) * in_d];
        let (mut a00, mut a01, mut a10, mut a11) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let (mut a20, mut a21, mut a30, mut a31) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let mut i = 0;
        while i < simd {
            let vx0 = f32x8::new(x0[i..i + 8].try_into().unwrap());
            let vx1 = f32x8::new(x1[i..i + 8].try_into().unwrap());
            let vw0 = f32x8::new(w0[i..i + 8].try_into().unwrap());
            let vw1 = f32x8::new(w1[i..i + 8].try_into().unwrap());
            let vw2 = f32x8::new(w2[i..i + 8].try_into().unwrap());
            let vw3 = f32x8::new(w3[i..i + 8].try_into().unwrap());
            a00 = vw0.mul_add(vx0, a00);
            a01 = vw0.mul_add(vx1, a01);
            a10 = vw1.mul_add(vx0, a10);
            a11 = vw1.mul_add(vx1, a11);
            a20 = vw2.mul_add(vx0, a20);
            a21 = vw2.mul_add(vx1, a21);
            a30 = vw3.mul_add(vx0, a30);
            a31 = vw3.mul_add(vx1, a31);
            i += 8;
        }
        let (mut s00, mut s01) = (b[o] + a00.reduce_add(), b[o] + a01.reduce_add());
        let (mut s10, mut s11) = (b[o + 1] + a10.reduce_add(), b[o + 1] + a11.reduce_add());
        let (mut s20, mut s21) = (b[o + 2] + a20.reduce_add(), b[o + 2] + a21.reduce_add());
        let (mut s30, mut s31) = (b[o + 3] + a30.reduce_add(), b[o + 3] + a31.reduce_add());
        while i < in_d {
            let (xi0, xi1) = (x0[i], x1[i]);
            s00 += w0[i] * xi0; s01 += w0[i] * xi1;
            s10 += w1[i] * xi0; s11 += w1[i] * xi1;
            s20 += w2[i] * xi0; s21 += w2[i] * xi1;
            s30 += w3[i] * xi0; s31 += w3[i] * xi1;
            i += 1;
        }
        y0[o] = s00; y1[o] = s01;
        y0[o + 1] = s10; y1[o + 1] = s11;
        y0[o + 2] = s20; y1[o + 2] = s21;
        y0[o + 3] = s30; y1[o + 3] = s31;
        o += 4;
    }
    while o < out_d {
        let wo = &w[o * in_d..(o + 1) * in_d];
        let (mut a0, mut a1) = (f32x8::ZERO, f32x8::ZERO);
        let mut i = 0;
        while i < simd {
            let vw = f32x8::new(wo[i..i + 8].try_into().unwrap());
            a0 = vw.mul_add(f32x8::new(x0[i..i + 8].try_into().unwrap()), a0);
            a1 = vw.mul_add(f32x8::new(x1[i..i + 8].try_into().unwrap()), a1);
            i += 8;
        }
        let (mut s0, mut s1) = (b[o] + a0.reduce_add(), b[o] + a1.reduce_add());
        while i < in_d {
            s0 += wo[i] * x0[i];
            s1 += wo[i] * x1[i];
            i += 1;
        }
        y0[o] = s0;
        y1[o] = s1;
        o += 1;
    }
}

#[inline]
fn gemm_fwd_4rows(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    in_d: usize,
    w: &[f32],
    b: &[f32],
    out_d: usize,
    y: &mut [f32],
) {
    let simd = in_d & !7;
    let (y0, r1) = y.split_at_mut(out_d);
    let (y1, r2) = r1.split_at_mut(out_d);
    let (y2, y3) = r2.split_at_mut(out_d);
    let mut o = 0;
    while o + 2 <= out_d {
        let w0 = &w[o * in_d..(o + 1) * in_d];
        let w1 = &w[(o + 1) * in_d..(o + 2) * in_d];
        let (mut a00, mut a01, mut a02, mut a03) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let (mut a10, mut a11, mut a12, mut a13) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let mut i = 0;
        while i < simd {
            let vw0 = f32x8::new(w0[i..i + 8].try_into().unwrap());
            let vw1 = f32x8::new(w1[i..i + 8].try_into().unwrap());
            let vx0 = f32x8::new(x0[i..i + 8].try_into().unwrap());
            let vx1 = f32x8::new(x1[i..i + 8].try_into().unwrap());
            let vx2 = f32x8::new(x2[i..i + 8].try_into().unwrap());
            let vx3 = f32x8::new(x3[i..i + 8].try_into().unwrap());
            a00 = vw0.mul_add(vx0, a00);
            a01 = vw0.mul_add(vx1, a01);
            a02 = vw0.mul_add(vx2, a02);
            a03 = vw0.mul_add(vx3, a03);
            a10 = vw1.mul_add(vx0, a10);
            a11 = vw1.mul_add(vx1, a11);
            a12 = vw1.mul_add(vx2, a12);
            a13 = vw1.mul_add(vx3, a13);
            i += 8;
        }
        let b0 = b[o];
        let b1 = b[o + 1];
        let (mut s00, mut s01, mut s02, mut s03) = (b0 + a00.reduce_add(), b0 + a01.reduce_add(), b0 + a02.reduce_add(), b0 + a03.reduce_add());
        let (mut s10, mut s11, mut s12, mut s13) = (b1 + a10.reduce_add(), b1 + a11.reduce_add(), b1 + a12.reduce_add(), b1 + a13.reduce_add());
        while i < in_d {
            let (cw0, cw1) = (w0[i], w1[i]);
            s00 += cw0 * x0[i]; s01 += cw0 * x1[i]; s02 += cw0 * x2[i]; s03 += cw0 * x3[i];
            s10 += cw1 * x0[i]; s11 += cw1 * x1[i]; s12 += cw1 * x2[i]; s13 += cw1 * x3[i];
            i += 1;
        }
        y0[o] = s00; y1[o] = s01; y2[o] = s02; y3[o] = s03;
        y0[o + 1] = s10; y1[o + 1] = s11; y2[o + 1] = s12; y3[o + 1] = s13;
        o += 2;
    }
    while o < out_d {
        let wo = &w[o * in_d..(o + 1) * in_d];
        let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let mut i = 0;
        while i < simd {
            let vw = f32x8::new(wo[i..i + 8].try_into().unwrap());
            a0 = vw.mul_add(f32x8::new(x0[i..i + 8].try_into().unwrap()), a0);
            a1 = vw.mul_add(f32x8::new(x1[i..i + 8].try_into().unwrap()), a1);
            a2 = vw.mul_add(f32x8::new(x2[i..i + 8].try_into().unwrap()), a2);
            a3 = vw.mul_add(f32x8::new(x3[i..i + 8].try_into().unwrap()), a3);
            i += 8;
        }
        let bo = b[o];
        let (mut s0, mut s1, mut s2, mut s3) = (bo + a0.reduce_add(), bo + a1.reduce_add(), bo + a2.reduce_add(), bo + a3.reduce_add());
        while i < in_d {
            let cw = wo[i];
            s0 += cw * x0[i]; s1 += cw * x1[i]; s2 += cw * x2[i]; s3 += cw * x3[i];
            i += 1;
        }
        y0[o] = s0; y1[o] = s1; y2[o] = s2; y3[o] = s3;
        o += 1;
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
    if m <= 16 {
        let mut s = 0usize;
        while s + 4 <= m {
            gemm_fwd_4rows(
                &x[s * in_d..(s + 1) * in_d],
                &x[(s + 1) * in_d..(s + 2) * in_d],
                &x[(s + 2) * in_d..(s + 3) * in_d],
                &x[(s + 3) * in_d..(s + 4) * in_d],
                in_d,
                w,
                b,
                out_d,
                &mut y[s * out_d..(s + 4) * out_d],
            );
            s += 4;
        }
        if s + 2 <= m {
            let (y0, y1) = y[s * out_d..(s + 2) * out_d].split_at_mut(out_d);
            gemm_fwd_2rows(
                &x[s * in_d..(s + 1) * in_d],
                &x[(s + 1) * in_d..(s + 2) * in_d],
                in_d,
                w,
                b,
                out_d,
                y0,
                y1,
            );
            s += 2;
        }
        if s < m {
            gemm_fwd_1row(
                &x[s * in_d..(s + 1) * in_d],
                in_d,
                w,
                b,
                out_d,
                &mut y[s * out_d..(s + 1) * out_d],
            );
        }
        return;
    }
    let xm = MatRef::from_row_major_slice(&x[..m * in_d], m, in_d);
    let wm = MatRef::from_row_major_slice(&w[..out_d * in_d], out_d, in_d);
    let ym = MatMut::from_row_major_slice_mut(&mut y[..m * out_d], m, out_d);
    matmul(ym, Accum::Replace, xm, wm.transpose(), 1.0_f32, Par::Seq);
    let simd = out_d & !7;
    for s in 0..m {
        let row = &mut y[s * out_d..(s + 1) * out_d];
        let mut o = 0;
        while o < simd {
            let vr = f32x8::new(row[o..o + 8].try_into().unwrap());
            let vb = f32x8::new(b[o..o + 8].try_into().unwrap());
            row[o..o + 8].copy_from_slice(&(vr + vb).to_array());
            o += 8;
        }
        while o < out_d {
            row[o] += b[o];
            o += 1;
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
    gemm_bwd_accum(
        x,
        dy,
        m,
        in_d,
        w,
        out_d,
        dx_opt.map(|dx| (dx, Accum::Add)),
        gw,
        gb,
    );
}

#[inline]
fn zero_actor_accum_grads(grads: &mut [f32], offs: &ActorOffsets) {
    grads[offs.enc.buf_emb..offs.enc.end].fill(0.0);
    grads[offs.aim_rune_emb..offs.head_aim_mode].fill(0.0);
}

#[inline]
fn zero_critic_accum_grads(grads: &mut [f32], offs: &CriticOffsets) {
    grads[offs.enc.buf_emb..offs.enc.end].fill(0.0);
}

#[inline]
fn gemm_bwd_accum(
    x: &[f32],
    dy: &[f32],
    m: usize,
    in_d: usize,
    w: &[f32],
    out_d: usize,
    dx_opt: Option<(&mut [f32], Accum)>,
    gw: &mut [f32],
    gb: &mut [f32],
) {
    let xm = MatRef::from_row_major_slice(&x[..m * in_d], m, in_d);
    let dym = MatRef::from_row_major_slice(&dy[..m * out_d], m, out_d);
    let gwm = MatMut::from_row_major_slice_mut(&mut gw[..out_d * in_d], out_d, in_d);
    matmul(gwm, Accum::Replace, dym.transpose(), xm, 1.0_f32, Par::Seq);
    gb.fill(0.0);
    let simd = out_d & !7;
    for s in 0..m {
        let row = &dy[s * out_d..(s + 1) * out_d];
        let mut o = 0;
        while o < simd {
            let vg = f32x8::new(gb[o..o + 8].try_into().unwrap());
            let vr = f32x8::new(row[o..o + 8].try_into().unwrap());
            gb[o..o + 8].copy_from_slice(&(vg + vr).to_array());
            o += 8;
        }
        while o < out_d {
            gb[o] += row[o];
            o += 1;
        }
    }
    if let Some((dx, accum)) = dx_opt {
        let wm = MatRef::from_row_major_slice(&w[..out_d * in_d], out_d, in_d);
        let dxm = MatMut::from_row_major_slice_mut(&mut dx[..m * in_d], m, in_d);
        matmul(dxm, accum, dym, wm, 1.0_f32, Par::Seq);
    }
}

pub fn softmax_masked_48(logits: &[f32; RUNE_ACTION_COUNT], mask: &[bool; RUNE_ACTION_COUNT]) -> [f32; RUNE_ACTION_COUNT] {
    let mut max_v = -1e9_f32;
    let mut any = false;
    for i in 0..RUNE_ACTION_COUNT {
        if mask[i] && logits[i] > max_v {
            max_v = logits[i];
            any = true;
        }
    }
    if !any {
        let mut p = [0.0; RUNE_ACTION_COUNT];
        p[0] = 1.0;
        return p;
    }
    let mut probs = [0.0; RUNE_ACTION_COUNT];
    let mut sum = 0.0_f32;
    for i in 0..RUNE_ACTION_COUNT {
        if mask[i] {
            let e = (logits[i] - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for p in &mut probs {
        *p *= inv;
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
    let n = probs.len();
    let c = chosen.min(n - 1);
    let mut sum_p_logp = 0.0_f32;
    for i in 0..n {
        if probs[i] > 1e-8 {
            sum_p_logp += probs[i] * probs[i].ln();
        }
    }
    for i in 0..n {
        let g_pg = d_lp * (f32::from(i == c) - probs[i]);
        let g_ent = if ent_w != 0.0 && probs[i] > 1e-8 {
            -ent_w * probs[i] * (probs[i].ln() - sum_p_logp)
        } else {
            0.0
        };
        out[i] += g_pg + g_ent;
    }
}

/// v4.7.3 Binary `{CAST (1), WEAVE_GROUP ([3..91))}` Control Entropy.
/// Active ONLY when both `CAST` (`mask[1]`) and at least one weave rune are valid:
/// - Eliminates the `P(WEAVE) * ln(88)` flat-entropy bias that suppressed `CAST`.
/// - Excludes `WAIT (0)`, `CLEAR (2)`, and `POP (91)` so low-mana uncastable states (`mask[1] == false`)
///   receive ZERO entropy push toward weaving (preventing the 16-rune mana-chase spiral!).
#[inline]
pub(crate) fn add_hierarchical_control_entropy_grad(
    probs: &[f32; RUNE_ACTION_COUNT],
    mask: &[bool; RUNE_ACTION_COUNT],
    ent_w: f32,
    out: &mut [f32],
) {
    if ent_w == 0.0 || !mask[1] {
        return;
    }
    let end = (3 + crate::runes::Rune::COUNT).min(RUNE_ACTION_COUNT);
    let g_cast = probs[1];
    let mut g_weave = 0.0_f32;
    let mut has_weave = false;
    for i in 3..end {
        if mask[i] {
            has_weave = true;
            g_weave += probs[i];
        }
    }
    if !has_weave {
        return;
    }
    let sum = g_cast + g_weave;
    if sum <= 1e-6 {
        return;
    }
    let inv_s = 1.0 / sum;
    let q_cast = g_cast * inv_s;
    let q_weave = g_weave * inv_s;
    let mut sum_q_logq = 0.0_f32;
    if q_cast > 1e-8 {
        sum_q_logq += q_cast * q_cast.ln();
    }
    if q_weave > 1e-8 {
        sum_q_logq += q_weave * q_weave.ln();
    }
    if q_cast > 1e-8 {
        out[1] += -ent_w * q_cast * (q_cast.ln() - sum_q_logq);
    }
    if q_weave > 1e-8 {
        let weave_scale = -ent_w * (q_weave.ln() - sum_q_logq) * inv_s;
        for i in 3..end {
            if mask[i] && probs[i] > 1e-8 {
                out[i] += weave_scale * probs[i];
            }
        }
    }
}

/// Adds conditional entropy gradient `-ent_w * ∂H(q)/∂z` restricted to masked slots in `[start..91) \ skip`.
#[inline]
fn add_conditional_entropy_grad(
    probs: &[f32; RUNE_ACTION_COUNT],
    mask: &[bool; RUNE_ACTION_COUNT],
    start: usize,
    skip: Option<usize>,
    ent_w: f32,
    out: &mut [f32],
) {
    let end = (3 + crate::runes::Rune::COUNT).min(RUNE_ACTION_COUNT);
    let mut q = [0.0_f32; RUNE_ACTION_COUNT];
    let mut sum = 0.0_f32;
    for i in start..end {
        if skip != Some(i) && mask[i] {
            q[i] = probs[i];
            sum += probs[i];
        }
    }
    if sum <= 1e-6 {
        return;
    }
    let inv_s = 1.0 / sum;
    let mut sum_q_logq = 0.0_f32;
    for i in start..end {
        q[i] *= inv_s;
        if q[i] > 1e-8 {
            sum_q_logq += q[i] * q[i].ln();
        }
    }
    for i in start..end {
        if skip != Some(i) && q[i] > 1e-8 {
            out[i] += -ent_w * q[i] * (q[i].ln() - sum_q_logq);
        }
    }
}

#[inline]
fn sample_cat<R: Rng>(probs: &[f32], rng: &mut R) -> usize {
    let mut u: f32 = rng.gen();
    for (i, &p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

pub use softmax_masked_48 as softmax_masked_47;
pub use softmax_masked_48 as softmax_masked_43;

#[cfg(test)]
pub fn debug_golden_forward_probe(
    pol: &SpatialGRUActorCritic,
    pool: &[f32; SPATIAL_POOL_DIM],
    scalar: &[f32; SCALAR_OBS_DIM],
    rune_buf_ids: &[u8; RUNE_BUF_SLOTS],
    priv_critic: &[f32; PRIV_CRITIC_DIM],
    h_actor: &[f32; GRU_DIM_V2],
    h_critic: &[f32; CRITIC_DIM_V2],
    aim_rune_act: u8,
) -> (
    ForwardOutV2,
    [f32; N_REL_ANG_BINS],
    [f32; N_EGO_ANG_BINS],
    [f32; N_DIST_BINS],
    [f32; AUX_DIM],
    [f32; N_VALUE_BINS],
    f32,
) {
    let mut a_ws = ActorWorkspace::default();
    let zero_rs = [0.0_f32; RUNE_STATE_DIM];
    a_ws.forward_trunk(
        pol.as_trunk_ref(),
        pool,
        scalar,
        std::slice::from_ref(rune_buf_ids),
        &zero_rs,
        h_actor,
        None,
        1,
    );
    let mut aim_ctx_pre = [0.0_f32; AIM_HIDDEN_DIM];
    aim_ctx_pre.copy_from_slice(&a_ws.aim_ctx_pre[..AIM_HIDDEN_DIM]);
    let mut logits_move = [0.0_f32; 3];
    logits_move.copy_from_slice(&a_ws.l_move[..3]);
    let mut logits_jump = [0.0_f32; 2];
    logits_jump.copy_from_slice(&a_ws.l_jump[..2]);
    let mut logits_rune = [0.0_f32; RUNE_ACTION_COUNT];
    logits_rune.copy_from_slice(&a_ws.l_rune[..RUNE_ACTION_COUNT]);
    let mut h_next = [0.0_f32; GRU_DIM_V2];
    h_next[..ACTOR_GRU_DIM].copy_from_slice(&a_ws.h1_new[..ACTOR_GRU_DIM]);
    h_next[ACTOR_GRU_DIM..GRU_DIM_V2].copy_from_slice(&a_ws.h2_new[..ACTOR_GRU_DIM]);

    let (aim_mode_logits, rel_l, ego_l, dist_l) = pol.eval_aim_conditioned(&aim_ctx_pre, aim_rune_act);
    let mut aux_out = [0.0_f32; AUX_DIM];
    gemm_fwd_bias(
        &a_ws.feat,
        1,
        ACTOR_GRU_DIM,
        &pol.head_aux.w,
        &pol.head_aux.b,
        AUX_DIM,
        &mut aux_out,
    );

    let mut c_ws = CriticWorkspace::default();
    c_ws.forward_batch(
        &pol.critic,
        pool,
        scalar,
        std::slice::from_ref(rune_buf_ids),
        &zero_rs,
        std::slice::from_ref(priv_critic),
        h_critic,
        None,
        1,
    );
    let mut val_bins = [0.0_f32; N_VALUE_BINS];
    val_bins.copy_from_slice(&c_ws.val_raw[..N_VALUE_BINS]);
    let val = hl_gauss_expected_value(&softmax_value_bins(&val_bins));

    let fwd = ForwardOutV2 {
        spatial_pool: *pool,
        aim_ctx_pre,
        aim_mode_logits,
        aim_mean: [0.0, 0.0],
        logits_move,
        logits_jump,
        logits_rune,
        value: val,
        h_actor: h_next,
    };
    (fwd, rel_l, ego_l, dist_l, aux_out, val_bins, val)
}

#[cfg(test)]
pub fn debug_verify_finite_diff_gradients() -> Result<(), String> {
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9001);
    let mut net = SpatialGRUActorCritic::new(&mut rng);
    let m = 4usize;

    let mut pools = vec![0.0_f32; m * SPATIAL_POOL_DIM];
    let mut scalars = vec![0.0_f32; m * SCALAR_OBS_DIM];
    let mut rune_bufs = vec![[0u8; RUNE_BUF_SLOTS]; m];
    let mut rune_states = vec![0.0_f32; m * RUNE_STATE_DIM];
    let mut privs = vec![[0.0_f32; PRIV_CRITIC_DIM]; m];
    for s in 0..m {
        for i in 0..SPATIAL_POOL_DIM {
            pools[s * SPATIAL_POOL_DIM + i] = ((s * 17 + i) % 11) as f32 * 0.07;
        }
        for i in 0..CORE_SCALAR_DIM {
            scalars[s * SCALAR_OBS_DIM + i] = ((i % 9) as f32 - 4.0) * 0.1;
        }
        for r in 0..RUNE_STATE_DIM {
            rune_states[s * RUNE_STATE_DIM + r] = if (r + s) % 5 == 0 { -1.0 } else if (r + s) % 3 == 0 { 0.65 } else { 0.0 };
        }
        // Populate 2 projectiles, 1 field entity, 2 opponents (validating DeepSets masking + seq)
        scalars[s * SCALAR_OBS_DIM + PROJ_BASE + 5] = 1.0;
        scalars[s * SCALAR_OBS_DIM + PROJ_BASE + 0] = 0.25;
        scalars[s * SCALAR_OBS_DIM + PROJ_BASE + PROJ_STRIDE + 5] = -1.0;
        scalars[s * SCALAR_OBS_DIM + PROJ_BASE + PROJ_STRIDE + 1] = -0.3;
        scalars[s * SCALAR_OBS_DIM + FIELD_ENT_BASE + 6] = 1.0;
        scalars[s * SCALAR_OBS_DIM + FIELD_ENT_BASE + 5] = 0.5;
        scalars[s * SCALAR_OBS_DIM + OPP_BASE + 9] = -1.0;
        scalars[s * SCALAR_OBS_DIM + OPP_BASE + 0] = 0.35;
        scalars[s * SCALAR_OBS_DIM + OPP_BASE + OPP_STRIDE + 9] = 1.0;
        scalars[s * SCALAR_OBS_DIM + OPP_BASE + OPP_STRIDE + 2] = -0.4;
        rune_bufs[s] = [
            1,
            1, // 2x resonance!
            9,
            14,
            25,
            25, // 2x resonance in tail!
            45, // ManaFont (token id = 44 + 1 = 45) in slot 6, testing >4-slot pooling + tail!
            if s % 2 == 0 { 0 } else { (s as u8) + 3 },
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        privs[s][0] = 0.2 * (s as f32 + 1.0);
    }
    let h_prev_a = vec![0.05_f32; m * GRU_DIM_V2];
    let h_prev_c = vec![-0.04_f32; m * CRITIC_DIM_V2];
    let seq_cont = [false, true, true, true];
    let bptt_reset = [false, false, false, true];
    let tgt_runes = [1u8, 5u8, 1u8, 0u8];
    let returns = [1.5_f32, -2.0, 0.5, 4.0];

    let a_offs = ActorOffsets::new(&net);
    let c_offs = CriticOffsets::new(&net.critic);
    let mut a_ws = ActorWorkspace::default();
    let mut c_ws = CriticWorkspace::default();

    let eval_losses = |pol: &SpatialGRUActorCritic,
                       aw: &mut ActorWorkspace,
                       cw: &mut CriticWorkspace,
                       compute_grad: bool,
                       ga: &mut [f32],
                       gc: &mut [f32]|
     -> (f64, f64) {
        aw.forward_trunk(pol.as_trunk_ref(), &pools, &scalars, &rune_bufs, &rune_states, &h_prev_a, Some(&seq_cont), m);
        aw.forward_aim_heads(pol.as_trunk_ref(), |s| tgt_runes[s], m);
        aw.l_aux.resize(m * AUX_DIM, 0.0);
        gemm_fwd_bias(&aw.feat, m, ACTOR_GRU_DIM, &pol.head_aux.w, &pol.head_aux.b, AUX_DIM, &mut aw.l_aux);
        let mut a_loss = 0.0_f64;
        if compute_grad {
            aw.d_aim_mode.resize(m * 2, 0.0);
            aw.d_rel_ang.resize(m * N_REL_ANG_BINS, 0.0);
            aw.d_ego_ang.resize(m * N_EGO_ANG_BINS, 0.0);
            aw.d_dist.resize(m * N_DIST_BINS, 0.0);
            aw.d_move.resize(m * 3, 0.0);
            aw.d_jump.resize(m * 2, 0.0);
            aw.d_rune.resize(m * RUNE_ACTION_COUNT, 0.0);
            aw.d_aux.resize(m * AUX_DIM, 0.0);
            aw.d_aim_mode.fill(0.0);
            aw.d_rel_ang.fill(0.0);
            aw.d_ego_ang.fill(0.0);
            aw.d_dist.fill(0.0);
            aw.d_move.fill(0.0);
            aw.d_jump.fill(0.0);
            aw.d_rune.fill(0.0);
            aw.d_aux.fill(0.0);
        }
        let aux_tgt = [0.1_f32, -0.2, 0.3, -0.1, 0.4, -0.15, 0.25, 0.5, -0.3];
        for s in 0..m {
            let lm = softmax2([aw.l_aim_mode[s * 2], aw.l_aim_mode[s * 2 + 1]]);
            let lr = softmax_fixed::<N_REL_ANG_BINS>(&aw.l_rel_ang[s * N_REL_ANG_BINS..(s + 1) * N_REL_ANG_BINS]);
            let ld = softmax_fixed::<N_DIST_BINS>(&aw.l_dist[s * N_DIST_BINS..(s + 1) * N_DIST_BINS]);
            let lmv = softmax3([aw.l_move[s * 3], aw.l_move[s * 3 + 1], aw.l_move[s * 3 + 2]], &[true, true, true]);
            let ljp = softmax2([aw.l_jump[s * 2], aw.l_jump[s * 2 + 1]]);
            let lru = softmax_fixed::<RUNE_ACTION_COUNT>(&aw.l_rune[s * RUNE_ACTION_COUNT..(s + 1) * RUNE_ACTION_COUNT]);

            a_loss += -(lm[0].max(1e-8) as f64).ln()
                - (lr[9].max(1e-8) as f64).ln()
                - (ld[2].max(1e-8) as f64).ln()
                - (lmv[1].max(1e-8) as f64).ln()
                - (ljp[0].max(1e-8) as f64).ln()
                - (lru[tgt_runes[s] as usize].max(1e-8) as f64).ln();
            for k in 0..AUX_DIM {
                let err = aw.l_aux[s * AUX_DIM + k] - aux_tgt[k];
                a_loss += 0.5 * (err as f64) * (err as f64);
                if compute_grad {
                    aw.d_aux[s * AUX_DIM + k] = err;
                }
            }
            if compute_grad {
                for i in 0..2 { aw.d_aim_mode[s * 2 + i] = lm[i] - f32::from(i == 0); }
                for i in 0..N_REL_ANG_BINS { aw.d_rel_ang[s * N_REL_ANG_BINS + i] = lr[i] - f32::from(i == 9); }
                for i in 0..N_DIST_BINS { aw.d_dist[s * N_DIST_BINS + i] = ld[i] - f32::from(i == 2); }
                for i in 0..3 { aw.d_move[s * 3 + i] = lmv[i] - f32::from(i == 1); }
                for i in 0..2 { aw.d_jump[s * 2 + i] = ljp[i] - f32::from(i == 0); }
                for i in 0..RUNE_ACTION_COUNT { aw.d_rune[s * RUNE_ACTION_COUNT + i] = lru[i] - f32::from(i == tgt_runes[s] as usize); }
            }
        }
        if compute_grad {
            ga.fill(0.0);
            aw.backward_trunk(pol, &rune_bufs, &rune_states, |s| tgt_runes[s], |_| true, Some(&bptt_reset), true, m, &a_offs, ga);
        }

        cw.forward_batch(&pol.critic, &pools, &scalars, &rune_bufs, &rune_states, &privs, &h_prev_c, Some(&seq_cont), m);
        cw.d_val.resize(m * N_VALUE_BINS, 0.0);
        let mut c_loss = 0.0_f64;
        for s in 0..m {
            c_loss += hl_gauss_kl_and_grad(
                returns[s],
                &cw.val_raw[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS],
                1.0,
                &mut cw.d_val[s * N_VALUE_BINS..(s + 1) * N_VALUE_BINS],
            ) as f64;
        }
        if compute_grad {
            gc.fill(0.0);
            cw.backward_batch(&pol.critic, &rune_bufs, &rune_states, Some(&bptt_reset), m, &c_offs, gc);
        }
        (a_loss, c_loss)
    };

    let mut ga = vec![0.0_f32; a_offs.total];
    let mut gc = vec![0.0_f32; c_offs.total];
    eval_losses(&net, &mut a_ws, &mut c_ws, true, &mut ga, &mut gc);

    let eps = 1e-3_f32;
    let mut da = Vec::new();
    let mut dc = Vec::new();
    let mut errs = Vec::new();
    macro_rules! fd_field {
        ($name:expr, $analytic:expr, $place:expr, $is_crit:expr) => {{
            let orig = $place;
            $place = orig + eps;
            let (ap, cp) = eval_losses(&net, &mut a_ws, &mut c_ws, false, &mut da, &mut dc);
            $place = orig - eps;
            let (am, cm) = eval_losses(&net, &mut a_ws, &mut c_ws, false, &mut da, &mut dc);
            $place = orig;
            let h = 2.0 * (eps as f64);
            let fd = (if $is_crit { (cp - cm) / h } else { (ap - am) / h }) as f32;
            let an = $analytic;
            let diff = (an - fd).abs();
            let rel = diff / an.abs().max(fd.abs()).max(1e-3);
            if diff > 5e-3 && rel > 3e-2 {
                errs.push(format!("FD mismatch {}: analytic={an:.6} vs fd={fd:.6}", $name));
            }
        }};
    }

    fd_field!("aim_rune_emb[1,3]", ga[a_offs.aim_rune_emb + 1 * AIM_HIDDEN_DIM + 3], net.aim_rune_emb[1 * AIM_HIDDEN_DIM + 3], false);
    fd_field!("enc.local_conv.w[7]", ga[a_offs.enc.local_conv + 7], net.enc.local_conv.w[7], false);
    fd_field!("enc.global_conv.w[5]", ga[a_offs.enc.global_conv + 5], net.enc.global_conv.w[5], false);
    fd_field!("enc.proj_enc.w[13]", ga[a_offs.enc.proj_enc + 13], net.enc.proj_enc.w[13], false);
    fd_field!("enc.field_enc.w[12]", ga[a_offs.enc.field_enc + 12], net.enc.field_enc.w[12], false);
    fd_field!("enc.opp_enc.w[49]", ga[a_offs.enc.opp_enc + 49], net.enc.opp_enc.w[49], false);
    fd_field!("enc.buf_emb[25*8+3]", ga[a_offs.enc.buf_emb + 25 * BUF_TOKEN_DIM + 3], net.enc.buf_emb[25 * BUF_TOKEN_DIM + 3], false);
    fd_field!("enc.buf_pool_emb[45*16+2]", ga[a_offs.enc.buf_pool_emb + 45 * BUF_POOL_DIM + 2], net.enc.buf_pool_emb[45 * BUF_POOL_DIM + 2], false);
    fd_field!("enc.buf_pos_emb[6*16+2]", ga[a_offs.enc.buf_pos_emb + 6 * BUF_POOL_DIM + 2], net.enc.buf_pos_emb[6 * BUF_POOL_DIM + 2], false);
    fd_field!("enc.buf_res_emb[1*8+3]", ga[a_offs.enc.buf_res_emb + 1 * BUF_TOKEN_DIM + 3], net.enc.buf_res_emb[1 * BUF_TOKEN_DIM + 3], false);
    fd_field!("enc.buf_pool_res_emb[1*16+2]", ga[a_offs.enc.buf_pool_res_emb + 1 * BUF_POOL_DIM + 2], net.enc.buf_pool_res_emb[1 * BUF_POOL_DIM + 2], false);
    fd_field!("enc.buf_conv_w[1*16+2]", ga[a_offs.enc.buf_conv_w + 1 * BUF_POOL_DIM + 2], net.enc.buf_conv_w[1 * BUF_POOL_DIM + 2], false);
    fd_field!("enc.buf_conv_b[2]", ga[a_offs.enc.buf_conv_b + 2], net.enc.buf_conv_b[2], false);
    fd_field!("enc.rune_state_enc.w[17]", ga[a_offs.enc.rune_state_enc + 17], net.enc.rune_state_enc.w[17], false);
    fd_field!("enc.attn_q.w[19]", ga[a_offs.enc.attn_q + 19], net.enc.attn_q.w[19], false);
    fd_field!("enc.proj_kv.w[11]", ga[a_offs.enc.proj_kv + 11], net.enc.proj_kv.w[11], false);
    fd_field!("enc.field_kv.w[9]", ga[a_offs.enc.field_kv + 9], net.enc.field_kv.w[9], false);
    fd_field!("enc.opp_kv.w[15]", ga[a_offs.enc.opp_kv + 15], net.enc.opp_kv.w[15], false);
    fd_field!("fc_fused.w[25]", ga[a_offs.fc_fused + 25], net.fc_fused.w[25], false);
    fd_field!("swi_gate.w[11]", ga[a_offs.swi_gate + 11], net.swi_gate.w[11], false);
    fd_field!("swi_up.w[11]", ga[a_offs.swi_up + 11], net.swi_up.w[11], false);
    fd_field!("swi_down.w[11]", ga[a_offs.swi_down + 11], net.swi_down.w[11], false);
    fd_field!("gru1.w_z.w[9]", ga[a_offs.gru1_wz + 9], net.gru1.w_z.w[9], false);
    fd_field!("gru1.w_n.w[9]", ga[a_offs.gru1_wn + 9], net.gru1.w_n.w[9], false);
    fd_field!("gru2.w_z.w[9]", ga[a_offs.gru2_wz + 9], net.gru2.w_z.w[9], false);
    fd_field!("gru2.w_n.w[9]", ga[a_offs.gru2_wn + 9], net.gru2.w_n.w[9], false);
    fd_field!("aim_ctx.w[3]", ga[a_offs.aim_ctx + 3], net.aim_ctx.w[3], false);
    fd_field!("head_aim_ang.w[4]", ga[a_offs.head_aim_ang + 4], net.head_aim_ang.w[4], false);
    fd_field!("head_rune.w[3]", ga[a_offs.head_rune + 3], net.head_rune.w[3], false);
    fd_field!("head_aux.w[3]", ga[a_offs.head_aux + 3], net.head_aux.w[3], false);
    fd_field!("head_aux.w[8]", ga[a_offs.head_aux + 8], net.head_aux.w[8], false);

    fd_field!("critic.local_conv.w[7]", gc[c_offs.enc.local_conv + 7], net.critic.enc.local_conv.w[7], true);
    fd_field!("critic.proj_enc.w[13]", gc[c_offs.enc.proj_enc + 13], net.critic.enc.proj_enc.w[13], true);
    fd_field!("critic.rune_state_enc.w[17]", gc[c_offs.enc.rune_state_enc + 17], net.critic.enc.rune_state_enc.w[17], true);
    fd_field!("critic.attn_q.w[19]", gc[c_offs.enc.attn_q + 19], net.critic.enc.attn_q.w[19], true);
    fd_field!("critic.proj_kv.w[11]", gc[c_offs.enc.proj_kv + 11], net.critic.enc.proj_kv.w[11], true);
    fd_field!("critic.fc_fused.w[20]", gc[c_offs.fc_fused + 20], net.critic.fc_fused.w[20], true);
    fd_field!("critic.gru.w_z.w[9]", gc[c_offs.gru_wz + 9], net.critic.gru.w_z.w[9], true);
    fd_field!("critic.gru.w_n.w[9]", gc[c_offs.gru_wn + 9], net.critic.gru.w_n.w[9], true);
    fd_field!("critic.res_fc1.w[11]", gc[c_offs.res_fc1 + 11], net.critic.res_fc1.w[11], true);
    fd_field!("critic.res_fc2.w[13]", gc[c_offs.res_fc2 + 13], net.critic.res_fc2.w[13], true);
    fd_field!("critic.head_value.w[5]", gc[c_offs.head_value + 5], net.critic.head_value.w[5], true);
    if !errs.is_empty() {
        return Err(errs.join(" | "));
    }
    Ok(())
}


pub const OLD_V44_RUNE_COUNT: usize = 45;
pub const OLD_V44_VOCAB_SIZE: usize = OLD_V44_RUNE_COUNT + 1; // 46
pub const OLD_V44_ACTION_COUNT: usize = OLD_V44_RUNE_COUNT + 3; // 48

#[inline]
fn det_gauss_noise(rng: &mut rand_xoshiro::Xoshiro256PlusPlus, std: f32) -> f32 {
    let u1: f32 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
    let u2: f32 = rng.gen::<f32>();
    let z0 = (-2.0_f32 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
    z0 * std
}

fn expand_rune_embedding_table_v44_to_v45(
    old_table: &[f32],
    old_rows: usize,
    new_rows: usize,
    dim: usize,
    rune_row_offset: usize,
    std: f32,
    seed_id: u64,
    table_salt: u64,
) -> Result<Vec<f32>, String> {
    if old_table.len() != old_rows * dim {
        return Err(format!(
            "v44 embedding table size mismatch: expected {} ({}x{}), got {}",
            old_rows * dim,
            old_rows,
            dim,
            old_table.len()
        ));
    }
    let mut new_table = vec![0.0_f32; new_rows * dim];
    // 1:1 bit-exact copy of all existing v44 rows (0..old_rows)
    new_table[..old_rows * dim].copy_from_slice(old_table);

    for r_idx in OLD_V44_RUNE_COUNT..crate::runes::Rune::COUNT {
        let new_rune = crate::runes::Rune::ALL[r_idx];
        let cat = new_rune.category();
        let mut mean = vec![0.0_f32; dim];
        let mut cnt = 0usize;
        for old_r in 0..OLD_V44_RUNE_COUNT {
            if crate::runes::Rune::ALL[old_r].category() == cat {
                let row = rune_row_offset + old_r;
                let src = &old_table[row * dim..(row + 1) * dim];
                for d in 0..dim {
                    mean[d] += src[d];
                }
                cnt += 1;
            }
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            for m in &mut mean {
                *m *= inv;
            }
        }
        let seed = seed_id
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((r_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (table_salt.wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ 0x5634_3435_5634_3501;
        let mut rng = <rand_xoshiro::Xoshiro256PlusPlus as rand::SeedableRng>::seed_from_u64(seed);
        let dst_row = rune_row_offset + r_idx;
        let dst = &mut new_table[dst_row * dim..(dst_row + 1) * dim];
        for d in 0..dim {
            dst[d] = mean[d] + det_gauss_noise(&mut rng, std);
        }
    }
    Ok(new_table)
}

fn migrate_structured_encoder_v44_to_v45(
    enc: &mut StructuredEncoder,
    agent_seed: u64,
    enc_salt: u64,
) -> Result<(), String> {
    enc.buf_emb = expand_rune_embedding_table_v44_to_v45(
        &enc.buf_emb,
        OLD_V44_VOCAB_SIZE,
        RUNE_VOCAB_SIZE,
        BUF_TOKEN_DIM,
        1, // token 0 = Empty, tokens 1..=69 = Rune[0..69]
        0.02,
        agent_seed,
        enc_salt * 10 + 1,
    )?;
    enc.buf_pool_emb = expand_rune_embedding_table_v44_to_v45(
        &enc.buf_pool_emb,
        OLD_V44_VOCAB_SIZE,
        RUNE_VOCAB_SIZE,
        BUF_POOL_DIM,
        1,
        0.02,
        agent_seed,
        enc_salt * 10 + 2,
    )?;
    Ok(())
}

impl SpatialGRUActorCritic {
    /// Evaluates the 5-dim self-supervised auxiliary head directly from `h_actor`.
    pub fn eval_head_aux(&self, h_actor: &[f32; GRU_DIM_V2]) -> [f32; AUX_DIM] {
        let h2 = &h_actor[ACTOR_GRU_DIM..];
        let mut out = [0.0_f32; AUX_DIM];
        gemm_fwd_1row(
            h2,
            ACTOR_GRU_DIM,
            &self.head_aux.w,
            &self.head_aux.b,
            AUX_DIM,
            &mut out,
        );
        out
    }
}

/// Seamless weight migration of a `SpatialGRUActorCritic` from `v44` (45 runes, vocab 46, act 48)
/// to `v45` (69 runes, vocab 70, act 72).
///
/// All unchanged layers (`SpatialConv`, `DeepSets`, `fc_fused`, `SwiGLU`, `2x minGRU(128)`,
/// `CriticNet` trunk/value, `head_move`, `head_jump`, `head_aux`, `aim_ctx`, polar aim heads)
/// are preserved 1:1 bit-exact. Expanded rune embeddings (`buf_emb`, `buf_pool_emb`, `aim_rune_emb`)
/// are initialized to the mean of same-`RuneCategory` v44 runes + deterministic noise (`std = 0.02`),
/// `head_rune` new rows get zero-mean deterministic noise (`std = 0.03`) and bias `mean(old_rune_bias) - 0.65`,
/// `kl_anchor` is cleared (`None`), and `AdamW` moments are reset to zero.
pub fn migrate_policy_v44_to_v45(
    policy: &mut SpatialGRUActorCritic,
    agent_seed: u64,
) -> Result<(usize, usize), String> {
    if policy.version != 44 {
        return Err(format!(
            "Expected v44 policy for migration, found version {}",
            policy.version
        ));
    }
    if policy.head_rune.in_dim != ACTOR_GRU_DIM || policy.head_rune.out_dim != OLD_V44_ACTION_COUNT {
        return Err(format!(
            "Unexpected v44 head_rune shape {}x{} (expected {}x{})",
            policy.head_rune.out_dim,
            policy.head_rune.in_dim,
            OLD_V44_ACTION_COUNT,
            ACTOR_GRU_DIM
        ));
    }
    if policy.head_rune.w.len() != OLD_V44_ACTION_COUNT * ACTOR_GRU_DIM
        || policy.head_rune.b.len() != OLD_V44_ACTION_COUNT
    {
        return Err("Corrupted v44 head_rune weights/biases length".to_string());
    }
    let old_params = policy.param_count();

    // 1. Expand RuneBufSeq embeddings in both Actor & Critic encoders (0..46 exact, 46..70 category mean + std=0.02)
    migrate_structured_encoder_v44_to_v45(&mut policy.enc, agent_seed, 1)?;
    migrate_structured_encoder_v44_to_v45(&mut policy.critic.enc, agent_seed, 2)?;

    // 2. Expand aim_rune_emb (0..48 exact, 48..72 category mean + std=0.02)
    policy.aim_rune_emb = expand_rune_embedding_table_v44_to_v45(
        &policy.aim_rune_emb,
        OLD_V44_ACTION_COUNT,
        RUNE_ACTION_COUNT,
        AIM_HIDDEN_DIM,
        3, // actions 0=Idle, 1=CAST, 2=CLEAR, 3..=71 = Rune[0..69]
        0.02,
        agent_seed,
        31,
    )?;

    // 3. Expand head_rune (128 -> 48 into 128 -> 72)
    let mut new_w = vec![0.0_f32; RUNE_ACTION_COUNT * ACTOR_GRU_DIM];
    new_w[..OLD_V44_ACTION_COUNT * ACTOR_GRU_DIM].copy_from_slice(&policy.head_rune.w);
    let mut new_b = vec![0.0_f32; RUNE_ACTION_COUNT];
    new_b[..OLD_V44_ACTION_COUNT].copy_from_slice(&policy.head_rune.b);

    let old_rune_bias_mean =
        policy.head_rune.b[3..OLD_V44_ACTION_COUNT].iter().sum::<f32>() / (OLD_V44_RUNE_COUNT as f32);
    let new_rune_bias = old_rune_bias_mean - 0.65;

    for r_idx in OLD_V44_RUNE_COUNT..crate::runes::Rune::COUNT {
        let act = 3 + r_idx;
        let seed = agent_seed
            .wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ ((r_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0x4845_4144_5255_4E45;
        let mut rng = <rand_xoshiro::Xoshiro256PlusPlus as rand::SeedableRng>::seed_from_u64(seed);
        let row = &mut new_w[act * ACTOR_GRU_DIM..(act + 1) * ACTOR_GRU_DIM];
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            let g = det_gauss_noise(&mut rng, 0.03);
            *v = g;
            sum += g;
        }
        let mean = sum / (ACTOR_GRU_DIM as f32);
        for v in row.iter_mut() {
            *v -= mean;
        }
        new_b[act] = new_rune_bias;
    }

    policy.head_rune.out_dim = RUNE_ACTION_COUNT;
    policy.head_rune.w = new_w;
    policy.head_rune.b = new_b;

    // 4. Clear stale v44 kl_anchor, bump version to v45, and reset AdamW moments
    policy.kl_anchor = None;
    policy.version = CHECKPOINT_VERSION_V2;
    policy.reset_adam();

    let new_params = policy.param_count();
    Ok((old_params, new_params))
}

pub const OLD_V45_RUNE_COUNT: usize = 69;
pub const OLD_V45_VOCAB_SIZE: usize = 70;
pub const OLD_V45_ACTION_COUNT: usize = 72;
pub const OLD_V45_FIELD_ENT_STRIDE: usize = 7;
pub const OLD_V45_CORE_SCALAR_DIM: usize = 60;
pub const OLD_V45_FUSED_IN_DIM: usize = 388;
pub const OLD_V45_CRITIC_FUSED_IN_DIM: usize = 406;

fn expand_rune_embedding_table_v45_to_v46(
    old_table: &[f32],
    old_rows: usize,
    new_rows: usize,
    dim: usize,
    rune_row_offset: usize,
    std: f32,
    seed_id: u64,
    table_salt: u64,
) -> Result<Vec<f32>, String> {
    if old_table.len() != old_rows * dim {
        return Err(format!(
            "v45 embedding table size mismatch: expected {} ({}x{}), got {}",
            old_rows * dim,
            old_rows,
            dim,
            old_table.len()
        ));
    }
    let mut new_table = vec![0.0_f32; new_rows * dim];
    new_table[..old_rows * dim].copy_from_slice(old_table);

    for r_idx in OLD_V45_RUNE_COUNT..crate::runes::Rune::COUNT {
        let new_rune = crate::runes::Rune::ALL[r_idx];
        let cat = new_rune.category();
        let mut mean = vec![0.0_f32; dim];
        let mut cnt = 0usize;
        for old_r in 0..OLD_V45_RUNE_COUNT {
            if crate::runes::Rune::ALL[old_r].category() == cat {
                let row = rune_row_offset + old_r;
                let src = &old_table[row * dim..(row + 1) * dim];
                for d in 0..dim {
                    mean[d] += src[d];
                }
                cnt += 1;
            }
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            for m in &mut mean {
                *m *= inv;
            }
        }
        let seed = seed_id
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((r_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (table_salt.wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ 0x5634_3536_5634_3601;
        let mut rng = <rand_xoshiro::Xoshiro256PlusPlus as rand::SeedableRng>::seed_from_u64(seed);
        let dst_row = rune_row_offset + r_idx;
        let dst = &mut new_table[dst_row * dim..(dst_row + 1) * dim];
        for d in 0..dim {
            dst[d] = mean[d] + det_gauss_noise(&mut rng, std);
        }
    }
    Ok(new_table)
}

fn expand_linear_in_cols_zero_pad(
    layer: &mut LinearLayer,
    old_in: usize,
    new_in: usize,
    insert_at: usize,
    label: &str,
) -> Result<(), String> {
    if layer.in_dim != old_in || layer.w.len() != layer.out_dim * old_in {
        return Err(format!(
            "Unexpected v45 {label} shape {}x{} (expected {}x{})",
            layer.out_dim, layer.in_dim, layer.out_dim, old_in
        ));
    }
    let pad = new_in - old_in;
    let out_dim = layer.out_dim;
    let mut new_w = vec![0.0_f32; out_dim * new_in];
    for o in 0..out_dim {
        let old_row = &layer.w[o * old_in..(o + 1) * old_in];
        let new_row = &mut new_w[o * new_in..(o + 1) * new_in];
        new_row[..insert_at].copy_from_slice(&old_row[..insert_at]);
        // new_row[insert_at..insert_at + pad] stays 0.0 (bit-exact old logits at t=0!)
        new_row[insert_at + pad..].copy_from_slice(&old_row[insert_at..]);
    }
    layer.in_dim = new_in;
    layer.w = new_w;
    Ok(())
}

fn migrate_structured_encoder_v45_to_v46(
    enc: &mut StructuredEncoder,
    agent_seed: u64,
    enc_salt: u64,
) -> Result<(), String> {
    // Expand field_enc: 7 -> 10 (zero-init cols 7..10 for bit-exact old logits)
    expand_linear_in_cols_zero_pad(
        &mut enc.field_enc,
        OLD_V45_FIELD_ENT_STRIDE,
        FIELD_ENT_STRIDE,
        OLD_V45_FIELD_ENT_STRIDE,
        "field_enc",
    )?;
    // Expand buf_emb & buf_pool_emb: 70 -> 85
    enc.buf_emb = expand_rune_embedding_table_v45_to_v46(
        &enc.buf_emb,
        OLD_V45_VOCAB_SIZE,
        RUNE_VOCAB_SIZE,
        BUF_TOKEN_DIM,
        1,
        0.02,
        agent_seed,
        enc_salt * 10 + 1,
    )?;
    enc.buf_pool_emb = expand_rune_embedding_table_v45_to_v46(
        &enc.buf_pool_emb,
        OLD_V45_VOCAB_SIZE,
        RUNE_VOCAB_SIZE,
        BUF_POOL_DIM,
        1,
        0.02,
        agent_seed,
        enc_salt * 10 + 2,
    )?;
    Ok(())
}

/// Seamless weight migration of a `SpatialGRUActorCritic` from `v45` (69 runes, FieldEnc 4x7, CORE_SCALAR 60)
/// to `v46` (84 runes, FieldEnc 10x10, CORE_SCALAR 72).
///
/// Zero-initializes newly added input columns in `field_enc` (cols 7..10), Actor `fc_fused` (cols 60..72),
/// and Critic `fc_fused` (cols 60..72) so all existing v45 action logits (`0..72`) and value predictions
/// are preserved **bit-exact** at `t = 0`. New rune embeddings (`69..84`) use category-mean + deterministic
/// noise (`std = 0.02`); new `head_rune` rows use zero-mean deterministic noise (`std = 0.03`) with
/// bias `mean(b[3..72]) - 0.65`. `kl_anchor` is cleared and AdamW moments are reset.
pub fn migrate_policy_v45_to_v46(
    policy: &mut SpatialGRUActorCritic,
    agent_seed: u64,
) -> Result<(usize, usize), String> {
    if policy.version != 45 {
        return Err(format!(
            "Expected v45 policy for migration, found version {}",
            policy.version
        ));
    }
    if policy.head_rune.in_dim != ACTOR_GRU_DIM || policy.head_rune.out_dim != OLD_V45_ACTION_COUNT {
        return Err(format!(
            "Unexpected v45 head_rune shape {}x{} (expected {}x{})",
            policy.head_rune.out_dim,
            policy.head_rune.in_dim,
            OLD_V45_ACTION_COUNT,
            ACTOR_GRU_DIM
        ));
    }
    if policy.head_rune.w.len() != OLD_V45_ACTION_COUNT * ACTOR_GRU_DIM
        || policy.head_rune.b.len() != OLD_V45_ACTION_COUNT
    {
        return Err("Corrupted v45 head_rune weights/biases length".to_string());
    }
    let old_params = policy.param_count();

    // 1. Expand Actor & Critic StructuredEncoder (field_enc 7->10 zero-pad, buf_emb & buf_pool_emb 70->85)
    migrate_structured_encoder_v45_to_v46(&mut policy.enc, agent_seed, 1)?;
    migrate_structured_encoder_v45_to_v46(&mut policy.critic.enc, agent_seed, 2)?;

    // 2. Expand Actor fc_fused (388->400) & Critic fc_fused (406->418) inserting 12 zero-init cols at [60..72]
    expand_linear_in_cols_zero_pad(
        &mut policy.fc_fused,
        OLD_V45_FUSED_IN_DIM,
        FUSED_IN_DIM,
        OLD_V45_CORE_SCALAR_DIM,
        "actor.fc_fused",
    )?;
    expand_linear_in_cols_zero_pad(
        &mut policy.critic.fc_fused,
        OLD_V45_CRITIC_FUSED_IN_DIM,
        CRITIC_FUSED_IN_DIM,
        OLD_V45_CORE_SCALAR_DIM,
        "critic.fc_fused",
    )?;

    // 3. Expand aim_rune_emb (72 -> 87)
    policy.aim_rune_emb = expand_rune_embedding_table_v45_to_v46(
        &policy.aim_rune_emb,
        OLD_V45_ACTION_COUNT,
        RUNE_ACTION_COUNT,
        AIM_HIDDEN_DIM,
        3,
        0.02,
        agent_seed,
        41,
    )?;

    // 4. Expand head_rune (128 -> 72 into 128 -> 87)
    let mut new_w = vec![0.0_f32; RUNE_ACTION_COUNT * ACTOR_GRU_DIM];
    new_w[..OLD_V45_ACTION_COUNT * ACTOR_GRU_DIM].copy_from_slice(&policy.head_rune.w);
    let mut new_b = vec![0.0_f32; RUNE_ACTION_COUNT];
    new_b[..OLD_V45_ACTION_COUNT].copy_from_slice(&policy.head_rune.b);

    let old_rune_bias_mean =
        policy.head_rune.b[3..OLD_V45_ACTION_COUNT].iter().sum::<f32>() / (OLD_V45_RUNE_COUNT as f32);
    let new_rune_bias = old_rune_bias_mean - 0.65;

    for r_idx in OLD_V45_RUNE_COUNT..crate::runes::Rune::COUNT {
        let act = 3 + r_idx;
        let seed = agent_seed
            .wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ ((r_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0x4845_4144_5634_3645;
        let mut rng = <rand_xoshiro::Xoshiro256PlusPlus as rand::SeedableRng>::seed_from_u64(seed);
        let row = &mut new_w[act * ACTOR_GRU_DIM..(act + 1) * ACTOR_GRU_DIM];
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            let g = det_gauss_noise(&mut rng, 0.03);
            *v = g;
            sum += g;
        }
        let mean = sum / (ACTOR_GRU_DIM as f32);
        for v in row.iter_mut() {
            *v -= mean;
        }
        new_b[act] = new_rune_bias;
    }

    policy.head_rune.out_dim = RUNE_ACTION_COUNT;
    policy.head_rune.w = new_w;
    policy.head_rune.b = new_b;

    // 5. Clear stale v45 kl_anchor, bump version to v46, and reset AdamW moments
    policy.kl_anchor = None;
    policy.version = CHECKPOINT_VERSION_V2;
    policy.reset_adam();

    let new_params = policy.param_count();
    Ok((old_params, new_params))
}


pub const OLD_V46_ACTION_COUNT: usize = 87;
pub const OLD_V46_CORE_SCALAR_DIM: usize = 72;
pub const OLD_V46_FUSED_IN_DIM: usize = 400;
pub const OLD_V46_CRITIC_FUSED_IN_DIM: usize = 418;

fn expand_vec_cols_zero_pad(
    src: &[f32],
    out_dim: usize,
    old_in: usize,
    new_in: usize,
    insert_at: usize,
) -> Vec<f32> {
    let pad = new_in - old_in;
    let mut dst = vec![0.0_f32; out_dim * new_in];
    for o in 0..out_dim {
        let old_row = &src[o * old_in..(o + 1) * old_in];
        let new_row = &mut dst[o * new_in..(o + 1) * new_in];
        new_row[..insert_at].copy_from_slice(&old_row[..insert_at]);
        new_row[insert_at + pad..].copy_from_slice(&old_row[insert_at..]);
    }
    dst
}

fn migrate_actor_adam_vec_v46_to_v47(
    old_vec: &[f32],
    old_offs: &ActorOffsets,
    fc_out: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(old_vec.len() + fc_out * 4 + ACTOR_GRU_DIM + 1 + AIM_HIDDEN_DIM);
    // 1. StructuredEncoder (unchanged in v47)
    out.extend_from_slice(&old_vec[..old_offs.fc_fused]);
    // 2. fc_fused.w: out_dim x 400 -> out_dim x 404 (insert 4 zeros at col 72)
    let fc_w_end = old_offs.fc_fused + fc_out * OLD_V46_FUSED_IN_DIM;
    out.extend_from_slice(&expand_vec_cols_zero_pad(
        &old_vec[old_offs.fc_fused..fc_w_end],
        fc_out,
        OLD_V46_FUSED_IN_DIM,
        FUSED_IN_DIM,
        OLD_V46_CORE_SCALAR_DIM,
    ));
    // 3. fc_fused.b through head_jump.b (unchanged)
    out.extend_from_slice(&old_vec[fc_w_end..old_offs.head_rune]);
    // 4. head_rune.w: 87x128 -> RUNE_ACTION_COUNT x 128
    let extra_acts = RUNE_ACTION_COUNT - OLD_V46_ACTION_COUNT;
    let hr_w_end = old_offs.head_rune + OLD_V46_ACTION_COUNT * ACTOR_GRU_DIM;
    out.extend_from_slice(&old_vec[old_offs.head_rune..hr_w_end]);
    out.resize(out.len() + extra_acts * ACTOR_GRU_DIM, 0.0);
    // 5. head_rune.b: 87 -> RUNE_ACTION_COUNT
    let hr_b_end = hr_w_end + OLD_V46_ACTION_COUNT;
    out.extend_from_slice(&old_vec[hr_w_end..hr_b_end]);
    out.resize(out.len() + extra_acts, 0.0);
    // 6. aim_ctx.w & aim_ctx.b (unchanged)
    out.extend_from_slice(&old_vec[hr_b_end..old_offs.aim_rune_emb]);
    // 7. aim_rune_emb: 87x64 -> RUNE_ACTION_COUNT x 64
    let emb_end = old_offs.aim_rune_emb + OLD_V46_ACTION_COUNT * AIM_HIDDEN_DIM;
    out.extend_from_slice(&old_vec[old_offs.aim_rune_emb..emb_end]);
    out.resize(out.len() + extra_acts * AIM_HIDDEN_DIM, 0.0);
    // 8. head_aim_mode .. head_aux (unchanged)
    out.extend_from_slice(&old_vec[emb_end..old_offs.total]);
    out
}

fn migrate_critic_adam_vec_v46_to_v47(
    old_vec: &[f32],
    old_offs: &CriticOffsets,
    fc_out: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(old_vec.len() + fc_out * 4);
    // 1. Critic StructuredEncoder (unchanged)
    out.extend_from_slice(&old_vec[..old_offs.fc_fused]);
    // 2. Critic fc_fused.w: out_dim x 418 -> out_dim x 422 (insert 4 zeros at col 72)
    let fc_w_end = old_offs.fc_fused + fc_out * OLD_V46_CRITIC_FUSED_IN_DIM;
    out.extend_from_slice(&expand_vec_cols_zero_pad(
        &old_vec[old_offs.fc_fused..fc_w_end],
        fc_out,
        OLD_V46_CRITIC_FUSED_IN_DIM,
        CRITIC_FUSED_IN_DIM,
        OLD_V46_CORE_SCALAR_DIM,
    ));
    // 3. fc_fused.b .. head_value.b (unchanged)
    out.extend_from_slice(&old_vec[fc_w_end..old_offs.total]);
    out
}

/// Bit-exact weight & AdamW migration of a `SpatialGRUActorCritic` from `v46` (87 actions, CORE_SCALAR 72)
/// to `v47` (88 actions with `87 = POP`, CORE_SCALAR 76 with +4 POP/Abyss sensors).
///
/// - Inserts 4 zero-initialized columns at index `72..76` in Actor `fc_fused` (`400 -> 404`) and Critic
///   `fc_fused` (`418 -> 422`), preserving `TARGET0_RAW`, `SpatialConv`, `EntityPool`, `RuneBufSeq`, and
///   `PRIV_CRITIC` bit-exact.
/// - Appends `head_rune` row `87 (POP)` with all-zero weights and cautious `bias = -1.8`, plus zero-initialized
///   `aim_rune_emb[87]`, so all existing logits `0..87` and values are preserved **bit-exact** at `t = 0`.
/// - Preserves existing `AdamW` moments (`m`, `v`, `t`, `critic_t`) if provided with matching v46 lengths,
///   zero-padding only the newly inserted columns/rows.
pub fn migrate_policy_v46_to_v47(
    policy: &mut SpatialGRUActorCritic,
    adam_in: Option<AdamStateData>,
) -> Result<(usize, usize), String> {
    if policy.version != 46 {
        return Err(format!(
            "Expected v46 policy for migration, found version {}",
            policy.version
        ));
    }
    if policy.head_rune.in_dim != ACTOR_GRU_DIM || policy.head_rune.out_dim != OLD_V46_ACTION_COUNT {
        return Err(format!(
            "Unexpected v46 head_rune shape {}x{} (expected {}x{})",
            policy.head_rune.out_dim,
            policy.head_rune.in_dim,
            OLD_V46_ACTION_COUNT,
            ACTOR_GRU_DIM
        ));
    }
    if policy.head_rune.w.len() != OLD_V46_ACTION_COUNT * ACTOR_GRU_DIM
        || policy.head_rune.b.len() != OLD_V46_ACTION_COUNT
    {
        return Err("Corrupted v46 head_rune weights/biases length".to_string());
    }
    if policy.aim_rune_emb.len() != OLD_V46_ACTION_COUNT * AIM_HIDDEN_DIM {
        return Err(format!(
            "Unexpected v46 aim_rune_emb len {} (expected {})",
            policy.aim_rune_emb.len(),
            OLD_V46_ACTION_COUNT * AIM_HIDDEN_DIM
        ));
    }

    // Capture exact v46 parameter offsets BEFORE mutating shapes so we can migrate AdamW moments 1-to-1
    let old_a_offs = ActorOffsets::new(policy);
    let old_c_offs = CriticOffsets::new(&policy.critic);
    let old_actor_fc_out = policy.fc_fused.out_dim;
    let old_critic_fc_out = policy.critic.fc_fused.out_dim;
    let old_params = old_a_offs.total + old_c_offs.total;

    // 1. Expand Actor fc_fused (400 -> 404) & Critic fc_fused (418 -> 422), inserting 4 zero cols at [72..76]
    expand_linear_in_cols_zero_pad(
        &mut policy.fc_fused,
        OLD_V46_FUSED_IN_DIM,
        FUSED_IN_DIM,
        OLD_V46_CORE_SCALAR_DIM,
        "actor.fc_fused",
    )?;
    expand_linear_in_cols_zero_pad(
        &mut policy.critic.fc_fused,
        OLD_V46_CRITIC_FUSED_IN_DIM,
        CRITIC_FUSED_IN_DIM,
        OLD_V46_CORE_SCALAR_DIM,
        "critic.fc_fused",
    )?;

    // 2. Expand aim_rune_emb (87 -> 88): zero-init row 87 (POP)
    let mut new_emb = vec![0.0_f32; RUNE_ACTION_COUNT * AIM_HIDDEN_DIM];
    new_emb[..OLD_V46_ACTION_COUNT * AIM_HIDDEN_DIM].copy_from_slice(&policy.aim_rune_emb);
    policy.aim_rune_emb = new_emb;

    // 3. Expand head_rune (87 -> 88): zero-init weights & cautious bias = -1.8 for row 87 (POP)
    let mut new_w = vec![0.0_f32; RUNE_ACTION_COUNT * ACTOR_GRU_DIM];
    new_w[..OLD_V46_ACTION_COUNT * ACTOR_GRU_DIM].copy_from_slice(&policy.head_rune.w);
    let mut new_b = vec![0.0_f32; RUNE_ACTION_COUNT];
    new_b[..OLD_V46_ACTION_COUNT].copy_from_slice(&policy.head_rune.b);
    new_b[crate::runes::RUNE_ACTION_POP as usize] = -1.8_f32;
    policy.head_rune.out_dim = RUNE_ACTION_COUNT;
    policy.head_rune.w = new_w;
    policy.head_rune.b = new_b;

    // 4. Clear stale v46 kl_anchor and bump version to v47
    policy.kl_anchor = None;
    policy.version = CHECKPOINT_VERSION_V2;

    // 5. Preserve AdamW state if matching v46 lengths, zero-padding only newly added slots
    if let Some(adam) = adam_in {
        if adam.m.len() == old_params && adam.v.len() == old_params {
            let new_am = migrate_actor_adam_vec_v46_to_v47(&adam.m[..old_a_offs.total], &old_a_offs, old_actor_fc_out);
            let new_av = migrate_actor_adam_vec_v46_to_v47(&adam.v[..old_a_offs.total], &old_a_offs, old_actor_fc_out);
            let new_cm = migrate_critic_adam_vec_v46_to_v47(&adam.m[old_a_offs.total..], &old_c_offs, old_critic_fc_out);
            let new_cv = migrate_critic_adam_vec_v46_to_v47(&adam.v[old_a_offs.total..], &old_c_offs, old_critic_fc_out);
            let mut m = Vec::with_capacity(new_am.len() + new_cm.len());
            m.extend_from_slice(&new_am);
            m.extend_from_slice(&new_cm);
            let mut v = Vec::with_capacity(new_av.len() + new_cv.len());
            v.extend_from_slice(&new_av);
            v.extend_from_slice(&new_cv);
            policy.unpack_adam_state(
                AdamStateData {
                    m,
                    v,
                    t: adam.t,
                    critic_t: adam.critic_t,
                },
                false,
            );
        } else {
            policy.reset_adam();
        }
    } else {
        policy.reset_adam();
    }

    let new_params = policy.param_count();
    Ok((old_params, new_params))
}


/// Legacy v48 (v4.0.0) serde-compatible structs for bit-exact `--arena` sparring against v4.0.0 checkpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct V48StructuredEncoder {
    pub local_conv: LinearLayer,
    pub global_conv: LinearLayer,
    pub proj_enc: LinearLayer,
    pub field_enc: LinearLayer,
    pub opp_enc: LinearLayer,
    pub buf_emb: Vec<f32>,
    pub buf_pool_emb: Vec<f32>,
    pub buf_pos_emb: Vec<f32>,
}

impl From<V48StructuredEncoder> for StructuredEncoder {
    fn from(v: V48StructuredEncoder) -> Self {
        Self {
            local_conv: v.local_conv,
            global_conv: v.global_conv,
            proj_enc: v.proj_enc,
            field_enc: v.field_enc,
            opp_enc: v.opp_enc,
            buf_emb: v.buf_emb,
            buf_pool_emb: v.buf_pool_emb,
            buf_pos_emb: v.buf_pos_emb,
            buf_res_emb: vec![0.0_f32; BUF_RES_TIERS * BUF_TOKEN_DIM],
            buf_pool_res_emb: vec![0.0_f32; BUF_RES_TIERS * BUF_POOL_DIM],
            buf_conv_w: vec![0.0_f32; BUF_CONV_KERNEL * BUF_POOL_DIM],
            buf_conv_b: vec![0.0_f32; BUF_POOL_DIM],
            rune_state_enc: LinearLayer {
                in_dim: RUNE_STATE_DIM,
                out_dim: RUNE_STATE_ENC_DIM,
                w: vec![0.0_f32; RUNE_STATE_DIM * RUNE_STATE_ENC_DIM],
                b: vec![0.0_f32; RUNE_STATE_ENC_DIM],
            },
            attn_q: LinearLayer {
                in_dim: CORE_SCALAR_DIM,
                out_dim: ATTN_DIM,
                w: vec![0.0_f32; CORE_SCALAR_DIM * ATTN_DIM],
                b: vec![0.0_f32; ATTN_DIM],
            },
            proj_kv: LinearLayer {
                in_dim: PROJ_ENC_DIM,
                out_dim: 2 * ATTN_DIM,
                w: vec![0.0_f32; PROJ_ENC_DIM * 2 * ATTN_DIM],
                b: vec![0.0_f32; 2 * ATTN_DIM],
            },
            field_kv: LinearLayer {
                in_dim: FIELD_ENC_DIM,
                out_dim: 2 * ATTN_DIM,
                w: vec![0.0_f32; FIELD_ENC_DIM * 2 * ATTN_DIM],
                b: vec![0.0_f32; 2 * ATTN_DIM],
            },
            opp_kv: LinearLayer {
                in_dim: OPP_ENC_DIM,
                out_dim: 2 * ATTN_DIM,
                w: vec![0.0_f32; OPP_ENC_DIM * 2 * ATTN_DIM],
                b: vec![0.0_f32; 2 * ATTN_DIM],
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct V48CriticNet {
    pub enc: V48StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub gru: MinGruCell,
    pub head_value: LinearLayer,
}

impl From<V48CriticNet> for CriticNet {
    fn from(v: V48CriticNet) -> Self {
        Self {
            enc: v.enc.into(),
            fc_fused: v.fc_fused,
            gru: v.gru,
            res_fc1: LinearLayer {
                in_dim: CRITIC_DIM_V2,
                out_dim: CRITIC_RES_DIM,
                w: vec![0.0_f32; CRITIC_DIM_V2 * CRITIC_RES_DIM],
                b: vec![0.0_f32; CRITIC_RES_DIM],
            },
            res_fc2: LinearLayer {
                in_dim: CRITIC_RES_DIM,
                out_dim: CRITIC_DIM_V2,
                w: vec![0.0_f32; CRITIC_RES_DIM * CRITIC_DIM_V2],
                b: vec![0.0_f32; CRITIC_DIM_V2],
            },
            head_value: v.head_value,
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct V48BcActorAnchor {
    pub enc: V48StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: MinGruCell,
    pub gru2: MinGruCell,
    pub head_move: LinearLayer,
    pub head_jump: LinearLayer,
    pub head_rune: LinearLayer,
    pub aim_ctx: LinearLayer,
    pub aim_rune_emb: Vec<f32>,
    pub head_aim_mode: LinearLayer,
    pub head_aim_ang: LinearLayer,
    pub head_aim_ego_ang: LinearLayer,
    pub head_aim_dist: LinearLayer,
}

impl From<V48BcActorAnchor> for BcActorAnchor {
    fn from(v: V48BcActorAnchor) -> Self {
        Self {
            enc: v.enc.into(),
            fc_fused: v.fc_fused,
            swi_gate: v.swi_gate,
            swi_up: v.swi_up,
            swi_down: v.swi_down,
            gru1: v.gru1,
            gru2: v.gru2,
            head_move: v.head_move,
            head_jump: v.head_jump,
            head_rune: v.head_rune,
            aim_ctx: v.aim_ctx,
            aim_rune_emb: v.aim_rune_emb,
            head_aim_mode: v.head_aim_mode,
            head_aim_ang: v.head_aim_ang,
            head_aim_ego_ang: v.head_aim_ego_ang,
            head_aim_dist: v.head_aim_dist,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct V48SpatialGRUActorCritic {
    pub version: u32,
    pub enc: V48StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: MinGruCell,
    pub gru2: MinGruCell,
    pub head_move: LinearLayer,
    pub head_jump: LinearLayer,
    pub head_rune: LinearLayer,
    pub aim_ctx: LinearLayer,
    pub aim_rune_emb: Vec<f32>,
    pub head_aim_mode: LinearLayer,
    pub head_aim_ang: LinearLayer,
    pub head_aim_ego_ang: LinearLayer,
    pub head_aim_dist: LinearLayer,
    pub head_aux: LinearLayer,
    pub critic: V48CriticNet,
    pub kl_anchor: Option<Box<V48BcActorAnchor>>,
    pub ppo_step_count: u64,
}

impl From<V48SpatialGRUActorCritic> for SpatialGRUActorCritic {
    fn from(v: V48SpatialGRUActorCritic) -> Self {
        Self {
            version: v.version,
            enc: v.enc.into(),
            fc_fused: v.fc_fused,
            swi_gate: v.swi_gate,
            swi_up: v.swi_up,
            swi_down: v.swi_down,
            gru1: v.gru1,
            gru2: v.gru2,
            head_move: v.head_move,
            head_jump: v.head_jump,
            head_rune: v.head_rune,
            aim_ctx: v.aim_ctx,
            aim_rune_emb: v.aim_rune_emb,
            head_aim_mode: v.head_aim_mode,
            head_aim_ang: v.head_aim_ang,
            head_aim_ego_ang: v.head_aim_ego_ang,
            head_aim_dist: v.head_aim_dist,
            head_aux: v.head_aux,
            critic: v.critic.into(),
            kl_anchor: v.kl_anchor.map(|b| Box::new((*b).into())),
            ppo_step_count: v.ppo_step_count,
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        }
    }
}



