//! Frozen v49 (RuneForge v4.1.0–v4.3.0) checkpoint decoder and bit-exact inference evaluator
//! for cross-version `--arena` PvP sparring (`v50` vs `v49` / `v48`).

use crate::rl::obs::SingleHandAction;
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer};
use crate::rl::ppo_v2::{silu, softmax_fixed, softmax_masked_47};
use crate::rl::spatial::{
    LiveActionMask, N_DIST_BINS, N_EGO_ANG_BINS, N_REL_ANG_BINS, RUNE_BUF_SLOTS, RUNE_VOCAB_SIZE,
};
use crate::rl::v50_compat::{
    build_v50_spatial_observation_into, decode_v50_discrete_polar_aim, pool_v50_spatial_features,
    V50SpatialObservation, V50_FIELD_ENT_BASE, V50_FIELD_ENT_STRIDE, V50_GLOBAL_CH, V50_LOCAL_CH,
    V50_MAX_OBS_FIELD_ENT, V50_MAX_OBS_PROJ, V50_OPP_BASE, V50_OPP_STRIDE, V50_PROJ_BASE,
    V50_PROJ_STRIDE, V50_SELF_V38_BASE, V50_SPATIAL_POOL_DIM,
};
use crate::sim::SimState;
use crate::runes::RUNE_ACTION_COUNT;
use rand::Rng;
use serde::Deserialize;

pub const V49_LOCAL_POOL_H: usize = 6;
pub const V49_LOCAL_POOL_W: usize = 8;
pub const V49_LOCAL_POOL_POS: usize = V49_LOCAL_POOL_H * V49_LOCAL_POOL_W; // 48
pub const V49_GLOBAL_POOL_H: usize = 4;
pub const V49_GLOBAL_POOL_W: usize = 8;
pub const V49_LOCAL_CONV_OUT: usize = 16;
pub const V49_GLOBAL_CONV_OUT: usize = 8;
pub const V49_PROJ_ENC_DIM: usize = 16;
pub const V49_FIELD_ENC_DIM: usize = 12;
pub const V49_OPP_ENC_DIM: usize = 24;
pub const V49_CORE_SCALAR_DIM: usize = 76;
pub const V49_TARGET0_RAW_DIM: usize = 40;
pub const V49_BUF_TOKEN_DIM: usize = 8;
pub const V49_BUF_TAIL_SLOTS: usize = 4;
pub const V49_BUF_TAIL_DIM: usize = V49_BUF_TAIL_SLOTS * V49_BUF_TOKEN_DIM; // 32
pub const V49_BUF_POOL_DIM: usize = 16;
pub const V49_BUF_EMBED_DIM: usize = V49_BUF_TAIL_DIM + 2 * V49_BUF_POOL_DIM; // 64
pub const V49_BUF_RES_TIERS: usize = 4;
pub const V49_FUSED_IN_DIM: usize = 404;
pub const V49_MLP_DIM: usize = 128;
pub const V49_SWIGLU_DIM: usize = 192;
pub const V49_ACTOR_GRU_DIM: usize = 128;
pub const V49_GRU_DIM: usize = 256;
pub const V49_AIM_HIDDEN_DIM: usize = 64;

#[derive(Debug, Clone, Deserialize)]
pub struct V49MinGruCell {
    pub w_z: LinearLayer,
    pub w_n: LinearLayer,
}

#[derive(Debug, Clone, Deserialize)]
pub struct V49StructuredEncoder {
    pub local_conv: LinearLayer,
    pub global_conv: LinearLayer,
    pub proj_enc: LinearLayer,
    pub field_enc: LinearLayer,
    pub opp_enc: LinearLayer,
    pub buf_emb: Vec<f32>,
    pub buf_pool_emb: Vec<f32>,
    pub buf_pos_emb: Vec<f32>,
    pub buf_res_emb: Vec<f32>,
    pub buf_pool_res_emb: Vec<f32>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V49CriticNet {
    pub enc: V49StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub gru: V49MinGruCell,
    pub head_value: LinearLayer,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V49BcActorAnchor {
    pub enc: V49StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: V49MinGruCell,
    pub gru2: V49MinGruCell,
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

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V49SpatialGRUActorCritic {
    pub version: u32,
    pub enc: V49StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: V49MinGruCell,
    pub gru2: V49MinGruCell,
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
    pub critic: V49CriticNet,
    pub kl_anchor: Option<Box<V49BcActorAnchor>>,
    pub ppo_step_count: u64,
}

#[inline]
fn linear_1row(x: &[f32], layer: &LinearLayer, y: &mut [f32]) {
    let in_d = layer.in_dim;
    let out_d = layer.out_dim;
    for o in 0..out_d {
        let w = &layer.w[o * in_d..(o + 1) * in_d];
        let mut s = layer.b[o];
        for i in 0..in_d {
            s += w[i] * x[i];
        }
        y[o] = s;
    }
}

#[inline]
fn rms_norm_1row(src: &[f32], dst: &mut [f32]) {
    let mut ss = 0.0_f32;
    for &x in src {
        ss += x * x;
    }
    let inv = 1.0 / (ss / (src.len() as f32) + 1e-5).sqrt();
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        *d = x * inv;
    }
}

fn conv2x2_dir_pool_1row(
    pools: &[f32],
    grid_offset: usize,
    ch: usize,
    h: usize,
    w: usize,
    out_ch: usize,
    layer: &LinearLayer,
    out: &mut [f32],
) {
    let pos_cnt = h * w;
    let th = h / 2;
    let tw = w / 2;
    let tile_cnt = th * tw;
    let k_dim = ch * 4;
    let mut patch = [0.0_f32; 64];
    let mut pre = [0.0_f32; 32];
    out[..4 * out_ch].fill(f32::NEG_INFINITY);
    out[4 * out_ch..5 * out_ch].fill(0.0);
    let top_limit = (th + 1) / 2;
    let bot_start = th / 2;
    let left_limit = tw / 2;

    for ty in 0..th {
        let y0 = ty * 2;
        let in_top = ty < top_limit;
        let in_bot = ty >= bot_start;
        for tx in 0..tw {
            let x0 = tx * 2;
            for c in 0..ch {
                let cb = grid_offset + c * pos_cnt;
                patch[c * 4] = pools[cb + y0 * w + x0];
                patch[c * 4 + 1] = pools[cb + y0 * w + x0 + 1];
                patch[c * 4 + 2] = pools[cb + (y0 + 1) * w + x0];
                patch[c * 4 + 3] = pools[cb + (y0 + 1) * w + x0 + 1];
            }
            linear_1row(&patch[..k_dim], layer, &mut pre[..out_ch]);
            let in_regs = [in_top, in_bot, tx < left_limit, tx >= left_limit];
            for o in 0..out_ch {
                let a = silu(pre[o]);
                out[4 * out_ch + o] += a;
                for (reg, &active) in in_regs.iter().enumerate() {
                    if active && a > out[reg * out_ch + o] {
                        out[reg * out_ch + o] = a;
                    }
                }
            }
        }
    }
    let inv_t = 1.0 / (tile_cnt as f32);
    for o in 0..out_ch {
        out[4 * out_ch + o] *= inv_t;
    }
}

fn entity_pool_1row(
    scalar: &[f32],
    base: usize,
    max_slots: usize,
    stride: usize,
    active_col: usize,
    active_thresh: f32,
    out_dim: usize,
    layer: &LinearLayer,
    out: &mut [f32],
) {
    out[..2 * out_dim].fill(0.0);
    let mut pre = [0.0_f32; 32];
    let mut cnt = 0usize;
    for slot in 0..max_slots {
        let off = base + slot * stride;
        if scalar[off + active_col].abs() > active_thresh {
            if cnt == 0 {
                out[..out_dim].fill(f32::NEG_INFINITY);
            }
            cnt += 1;
            linear_1row(&scalar[off..off + stride], layer, &mut pre[..out_dim]);
            for e in 0..out_dim {
                let a = silu(pre[e]);
                out[out_dim + e] += a;
                if a > out[e] {
                    out[e] = a;
                }
            }
        }
    }
    if cnt > 0 {
        let inv = 1.0 / (cnt as f32);
        for e in 0..out_dim {
            out[out_dim + e] *= inv;
        }
    }
}

fn encode_buf_v49(enc: &V49StructuredEncoder, ids: &[u8; RUNE_BUF_SLOTS], out: &mut [f32]) {
    let mut active = [0u8; RUNE_BUF_SLOTS];
    let mut n_act = 0usize;
    for (slot, &id) in ids.iter().enumerate() {
        if id != 0 {
            active[n_act] = slot as u8;
            n_act += 1;
        }
    }
    let mut tiers = [0u8; RUNE_BUF_SLOTS];
    let mut run_len = 0usize;
    let mut prev_id = 0u8;
    for &slot_u8 in &active[..n_act] {
        let slot = slot_u8 as usize;
        let id = ids[slot];
        if id == prev_id {
            run_len = (run_len + 1).min(V49_BUF_RES_TIERS);
        } else {
            run_len = 1;
            prev_id = id;
        }
        tiers[slot] = (run_len - 1) as u8;
    }

    let tail_start = n_act.saturating_sub(V49_BUF_TAIL_SLOTS);
    let pad = V49_BUF_TAIL_SLOTS.saturating_sub(n_act);
    for k in 0..V49_BUF_TAIL_SLOTS {
        let dst = &mut out[k * V49_BUF_TOKEN_DIM..(k + 1) * V49_BUF_TOKEN_DIM];
        if k < pad {
            dst.copy_from_slice(&enc.buf_emb[..V49_BUF_TOKEN_DIM]);
        } else {
            let slot = active[tail_start + (k - pad)] as usize;
            let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
            let tier = (tiers[slot] as usize).min(V49_BUF_RES_TIERS - 1);
            let src = &enc.buf_emb[tok * V49_BUF_TOKEN_DIM..(tok + 1) * V49_BUF_TOKEN_DIM];
            let rsrc = &enc.buf_res_emb[tier * V49_BUF_TOKEN_DIM..(tier + 1) * V49_BUF_TOKEN_DIM];
            for i in 0..V49_BUF_TOKEN_DIM {
                dst[i] = src[i] + rsrc[i];
            }
        }
    }

    let (max_dst, mean_dst) = out[V49_BUF_TAIL_DIM..V49_BUF_EMBED_DIM].split_at_mut(V49_BUF_POOL_DIM);
    if n_act == 0 {
        max_dst.fill(0.0);
        mean_dst.fill(0.0);
        return;
    }
    max_dst.fill(f32::NEG_INFINITY);
    mean_dst.fill(0.0);
    for &slot_u8 in &active[..n_act] {
        let slot = slot_u8 as usize;
        let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
        let tier = (tiers[slot] as usize).min(V49_BUF_RES_TIERS - 1);
        let te = &enc.buf_pool_emb[tok * V49_BUF_POOL_DIM..(tok + 1) * V49_BUF_POOL_DIM];
        let pe = &enc.buf_pos_emb[slot * V49_BUF_POOL_DIM..(slot + 1) * V49_BUF_POOL_DIM];
        let re = &enc.buf_pool_res_emb[tier * V49_BUF_POOL_DIM..(tier + 1) * V49_BUF_POOL_DIM];
        for c in 0..V49_BUF_POOL_DIM {
            let v = te[c] + pe[c] + re[c];
            mean_dst[c] += v;
            if v > max_dst[c] {
                max_dst[c] = v;
            }
        }
    }
    let inv_n = 1.0 / (n_act as f32);
    for c in 0..V49_BUF_POOL_DIM {
        mean_dst[c] *= inv_n;
    }
}

#[inline]
fn sample_cat_v49<R: Rng>(probs: &[f32], rng: &mut R) -> usize {
    let mut u: f32 = rng.gen();
    for (i, &p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[inline]
fn argmax_v49(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

impl V49SpatialGRUActorCritic {
    pub fn act_eval_from_sim<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        let mut obs = V50SpatialObservation::default();
        build_v50_spatial_observation_into(sim, mage_id, false, 0, 0, &mut obs);
        self.act_eval(&obs, h_prev, mask, rng)
    }

    pub fn act_eval<R: Rng>(
        &self,
        obs: &V50SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        let mut pool = [0.0_f32; V50_SPATIAL_POOL_DIM];
        pool_v50_spatial_features(obs, &mut pool);

        let mut fused = [0.0_f32; V49_FUSED_IN_DIM];
        let mut off = 0usize;
        fused[off..off + V49_CORE_SCALAR_DIM].copy_from_slice(&obs.scalar[..V49_CORE_SCALAR_DIM]);
        off += V49_CORE_SCALAR_DIM;
        fused[off..off + V49_TARGET0_RAW_DIM]
            .copy_from_slice(&obs.scalar[V50_OPP_BASE..V50_OPP_BASE + V49_TARGET0_RAW_DIM]);
        off += V49_TARGET0_RAW_DIM;

        let l_dim = 5 * V49_LOCAL_CONV_OUT;
        conv2x2_dir_pool_1row(
            &pool,
            0,
            V50_LOCAL_CH,
            V49_LOCAL_POOL_H,
            V49_LOCAL_POOL_W,
            V49_LOCAL_CONV_OUT,
            &self.enc.local_conv,
            &mut fused[off..off + l_dim],
        );
        off += l_dim;

        let g_dim = 5 * V49_GLOBAL_CONV_OUT;
        conv2x2_dir_pool_1row(
            &pool,
            V50_LOCAL_CH * V49_LOCAL_POOL_POS,
            V50_GLOBAL_CH,
            V49_GLOBAL_POOL_H,
            V49_GLOBAL_POOL_W,
            V49_GLOBAL_CONV_OUT,
            &self.enc.global_conv,
            &mut fused[off..off + g_dim],
        );
        off += g_dim;

        let p_dim = 2 * V49_PROJ_ENC_DIM;
        entity_pool_1row(
            &obs.scalar,
            V50_PROJ_BASE,
            V50_MAX_OBS_PROJ,
            V50_PROJ_STRIDE,
            5,
            0.5,
            V49_PROJ_ENC_DIM,
            &self.enc.proj_enc,
            &mut fused[off..off + p_dim],
        );
        off += p_dim;

        let f_dim = 2 * V49_FIELD_ENC_DIM;
        entity_pool_1row(
            &obs.scalar,
            V50_FIELD_ENT_BASE,
            V50_MAX_OBS_FIELD_ENT,
            V50_FIELD_ENT_STRIDE,
            5,
            0.05,
            V49_FIELD_ENC_DIM,
            &self.enc.field_enc,
            &mut fused[off..off + f_dim],
        );
        off += f_dim;

        let o_dim = 2 * V49_OPP_ENC_DIM;
        entity_pool_1row(
            &obs.scalar,
            V50_OPP_BASE,
            3,
            V50_OPP_STRIDE,
            9,
            0.5,
            V49_OPP_ENC_DIM,
            &self.enc.opp_enc,
            &mut fused[off..off + o_dim],
        );
        off += o_dim;

        encode_buf_v49(&self.enc, &obs.rune_buf_ids, &mut fused[off..off + V49_BUF_EMBED_DIM]);

        let mut x0_pre = [0.0_f32; V49_MLP_DIM];
        linear_1row(&fused, &self.fc_fused, &mut x0_pre);
        let mut x0_norm = [0.0_f32; V49_MLP_DIM];
        rms_norm_1row(&x0_pre, &mut x0_norm);
        let mut x0 = [0.0_f32; V49_MLP_DIM];
        for i in 0..V49_MLP_DIM {
            x0[i] = silu(x0_norm[i]);
        }
        let mut xn0 = [0.0_f32; V49_MLP_DIM];
        rms_norm_1row(&x0, &mut xn0);

        let mut swi_g = [0.0_f32; V49_SWIGLU_DIM];
        let mut swi_u = [0.0_f32; V49_SWIGLU_DIM];
        linear_1row(&xn0, &self.swi_gate, &mut swi_g);
        linear_1row(&xn0, &self.swi_up, &mut swi_u);
        let mut swi_hid = [0.0_f32; V49_SWIGLU_DIM];
        for i in 0..V49_SWIGLU_DIM {
            swi_hid[i] = silu(swi_g[i]) * swi_u[i];
        }
        let mut swi_delta = [0.0_f32; V49_MLP_DIM];
        linear_1row(&swi_hid, &self.swi_down, &mut swi_delta);
        let mut x1 = [0.0_f32; V49_MLP_DIM];
        for i in 0..V49_MLP_DIM {
            x1[i] = x0[i] + swi_delta[i];
        }

        let mut in1 = [0.0_f32; V49_ACTOR_GRU_DIM];
        rms_norm_1row(&x1, &mut in1);
        let mut wz1 = [0.0_f32; V49_ACTOR_GRU_DIM];
        let mut wn1 = [0.0_f32; V49_ACTOR_GRU_DIM];
        linear_1row(&in1, &self.gru1.w_z, &mut wz1);
        linear_1row(&in1, &self.gru1.w_n, &mut wn1);
        let mut h_out = vec![0.0_f32; V49_GRU_DIM];
        let mut r1 = [0.0_f32; V49_ACTOR_GRU_DIM];
        for i in 0..V49_ACTOR_GRU_DIM {
            let hp = if i < h_prev.len() { h_prev[i] } else { 0.0 };
            let z = sigmoid(wz1[i]);
            let n = fast_tanh(wn1[i]);
            let hn = (1.0 - z) * hp + z * n;
            h_out[i] = hn;
            r1[i] = x1[i] + hn;
        }

        let mut in2 = [0.0_f32; V49_ACTOR_GRU_DIM];
        rms_norm_1row(&r1, &mut in2);
        let mut wz2 = [0.0_f32; V49_ACTOR_GRU_DIM];
        let mut wn2 = [0.0_f32; V49_ACTOR_GRU_DIM];
        linear_1row(&in2, &self.gru2.w_z, &mut wz2);
        linear_1row(&in2, &self.gru2.w_n, &mut wn2);
        let mut r2 = [0.0_f32; V49_ACTOR_GRU_DIM];
        for i in 0..V49_ACTOR_GRU_DIM {
            let hp = if V49_ACTOR_GRU_DIM + i < h_prev.len() {
                h_prev[V49_ACTOR_GRU_DIM + i]
            } else {
                0.0
            };
            let z = sigmoid(wz2[i]);
            let n = fast_tanh(wn2[i]);
            let hn = (1.0 - z) * hp + z * n;
            h_out[V49_ACTOR_GRU_DIM + i] = hn;
            r2[i] = r1[i] + hn;
        }

        let mut feat = [0.0_f32; V49_ACTOR_GRU_DIM];
        rms_norm_1row(&r2, &mut feat);

        let mut l_move = [0.0_f32; 3];
        let mut l_jump = [0.0_f32; 2];
        let mut l_rune = [0.0_f32; RUNE_ACTION_COUNT];
        let mut aim_ctx_pre = [0.0_f32; V49_AIM_HIDDEN_DIM];
        linear_1row(&feat, &self.head_move, &mut l_move);
        linear_1row(&feat, &self.head_jump, &mut l_jump);
        linear_1row(&feat, &self.head_rune, &mut l_rune);
        linear_1row(&feat, &self.aim_ctx, &mut aim_ctx_pre);

        let inv_t_mov = 1.0 / 0.45;
        let p_move = softmax3(
            [l_move[0] * inv_t_mov, l_move[1] * inv_t_mov, l_move[2] * inv_t_mov],
            &[true, true, true],
        );
        let p_jump = softmax2([l_jump[0] * inv_t_mov, l_jump[1] * inv_t_mov]);
        let inv_t_ctrl = 1.0 / 0.54;
        let inv_t_rune = 1.0 / 0.64;
        let over_max_mana = obs.scalar[V50_SELF_V38_BASE] > 1e-4;
        let pop_idx = crate::runes::RUNE_ACTION_POP as usize;
        let mut adj_logits = l_rune;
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

        let move_dir = sample_cat_v49(&p_move, rng) as u8;
        let jump = sample_cat_v49(&p_jump, rng) as u8;
        let rune_act = sample_cat_v49(&p_rune, rng) as u8;

        let ra = (rune_act as usize).min(RUNE_ACTION_COUNT - 1);
        let emb = &self.aim_rune_emb[ra * V49_AIM_HIDDEN_DIM..(ra + 1) * V49_AIM_HIDDEN_DIM];
        let mut aim_hid = [0.0_f32; V49_AIM_HIDDEN_DIM];
        for k in 0..V49_AIM_HIDDEN_DIM {
            aim_hid[k] = silu(aim_ctx_pre[k] + emb[k]);
        }
        let mut mode_l = [0.0_f32; 2];
        let mut rel_l = [0.0_f32; N_REL_ANG_BINS];
        let mut ego_l = [0.0_f32; N_EGO_ANG_BINS];
        let mut dist_l = [0.0_f32; N_DIST_BINS];
        linear_1row(&aim_hid, &self.head_aim_mode, &mut mode_l);
        linear_1row(&aim_hid, &self.head_aim_ang, &mut rel_l);
        linear_1row(&aim_hid, &self.head_aim_ego_ang, &mut ego_l);
        linear_1row(&aim_hid, &self.head_aim_dist, &mut dist_l);

        let aim_mode = u8::from(mode_l[1] > mode_l[0]);
        let ang_bin = if aim_mode == 0 {
            argmax_v49(&softmax_fixed::<N_REL_ANG_BINS>(&rel_l)) as u8
        } else {
            argmax_v49(&softmax_fixed::<N_EGO_ANG_BINS>(&ego_l)) as u8
        };
        let dist_bin = argmax_v49(&softmax_fixed::<N_DIST_BINS>(&dist_l)) as u8;
        let (aim_dx, aim_dy) = decode_v50_discrete_polar_aim(&obs.scalar, aim_mode, ang_bin, dist_bin);

        let act = SingleHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            rune_act,
            is_live_rune_act: true,
        };
        (act, h_out)
    }
}
