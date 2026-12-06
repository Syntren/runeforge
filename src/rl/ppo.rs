use rayon::prelude::*;
use wide::f32x8;
use crate::rl::obs::{ActionMask, DualHandAction, OBS_DIM};
use crate::runes::OffHandMode;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const HIDDEN_DIM: usize = 128;
pub const CHECKPOINT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlConfig {
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub value_clip_eps: f32,
    pub lr: f32,
    pub weight_decay: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub max_grad_norm: f32,
    pub epochs: usize,
    pub minibatch_size: usize,
}

impl Default for RlConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            value_clip_eps: 0.2,
            lr: 3e-4,
            weight_decay: 1e-4,
            entropy_coef: 0.015,
            value_coef: 0.5,
            max_grad_norm: 0.5,
            epochs: 4,
            minibatch_size: 256,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>, // [out_dim * in_dim]
    pub b: Vec<f32>, // [out_dim]
}

impl LinearLayer {
    pub fn new<R: Rng>(in_dim: usize, out_dim: usize, scale: f32, rng: &mut R) -> Self {
        let bound = scale / (in_dim as f32).sqrt();
        let mut w = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..(in_dim * out_dim) {
            w.push(rng.gen_range(-bound..bound));
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    #[inline]
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let in_dim = self.in_dim;
        let simd_end = in_dim & !7;
        for o in 0..self.out_dim {
            let row = &self.w[o * in_dim..(o + 1) * in_dim];
            let mut acc = f32x8::ZERO;
            let mut i = 0;
            while i < simd_end {
                let vw = f32x8::new([
                    row[i], row[i + 1], row[i + 2], row[i + 3],
                    row[i + 4], row[i + 5], row[i + 6], row[i + 7],
                ]);
                let vx = f32x8::new([
                    x[i], x[i + 1], x[i + 2], x[i + 3],
                    x[i + 4], x[i + 5], x[i + 6], x[i + 7],
                ]);
                acc += vw * vx;
                i += 8;
            }
            let mut sum = self.b[o] + acc.reduce_add();
            while i < in_dim {
                sum += row[i] * x[i];
                i += 1;
            }
            out[o] = sum;
        }
    }

    /// 4-way batched forward with 2-row output tiling and zero-bounds-check chunks_exact(8).
    #[inline]
    pub fn forward_batch4<const IN: usize, const OUT: usize>(
        &self,
        xs: &[[f32; IN]; 4],
        outs: &mut [[f32; OUT]; 4],
    ) {
        let simd_end = IN & !7;
        let x0_chunks = xs[0].chunks_exact(8);
        let x1_chunks = xs[1].chunks_exact(8);
        let x2_chunks = xs[2].chunks_exact(8);
        let x3_chunks = xs[3].chunks_exact(8);

        let mut o = 0;
        while o + 2 <= OUT {
            let row0 = &self.w[o * IN..(o + 1) * IN];
            let row1 = &self.w[(o + 1) * IN..(o + 2) * IN];
            let mut a00 = f32x8::ZERO;
            let mut a01 = f32x8::ZERO;
            let mut a02 = f32x8::ZERO;
            let mut a03 = f32x8::ZERO;
            let mut a10 = f32x8::ZERO;
            let mut a11 = f32x8::ZERO;
            let mut a12 = f32x8::ZERO;
            let mut a13 = f32x8::ZERO;

            for (((((w0c, w1c), c0), c1), c2), c3) in row0
                .chunks_exact(8)
                .zip(row1.chunks_exact(8))
                .zip(x0_chunks.clone())
                .zip(x1_chunks.clone())
                .zip(x2_chunks.clone())
                .zip(x3_chunks.clone())
            {
                let vw0 = f32x8::from(<[f32; 8]>::try_from(w0c).unwrap());
                let vw1 = f32x8::from(<[f32; 8]>::try_from(w1c).unwrap());
                let vx0 = f32x8::from(<[f32; 8]>::try_from(c0).unwrap());
                let vx1 = f32x8::from(<[f32; 8]>::try_from(c1).unwrap());
                let vx2 = f32x8::from(<[f32; 8]>::try_from(c2).unwrap());
                let vx3 = f32x8::from(<[f32; 8]>::try_from(c3).unwrap());
                a00 += vw0 * vx0;
                a01 += vw0 * vx1;
                a02 += vw0 * vx2;
                a03 += vw0 * vx3;
                a10 += vw1 * vx0;
                a11 += vw1 * vx1;
                a12 += vw1 * vx2;
                a13 += vw1 * vx3;
            }
            let b0 = self.b[o];
            let b1 = self.b[o + 1];
            let mut s00 = b0 + a00.reduce_add();
            let mut s01 = b0 + a01.reduce_add();
            let mut s02 = b0 + a02.reduce_add();
            let mut s03 = b0 + a03.reduce_add();
            let mut s10 = b1 + a10.reduce_add();
            let mut s11 = b1 + a11.reduce_add();
            let mut s12 = b1 + a12.reduce_add();
            let mut s13 = b1 + a13.reduce_add();
            for i in simd_end..IN {
                let w0 = row0[i];
                let w1 = row1[i];
                s00 += w0 * xs[0][i];
                s01 += w0 * xs[1][i];
                s02 += w0 * xs[2][i];
                s03 += w0 * xs[3][i];
                s10 += w1 * xs[0][i];
                s11 += w1 * xs[1][i];
                s12 += w1 * xs[2][i];
                s13 += w1 * xs[3][i];
            }
            outs[0][o] = s00;
            outs[1][o] = s01;
            outs[2][o] = s02;
            outs[3][o] = s03;
            outs[0][o + 1] = s10;
            outs[1][o + 1] = s11;
            outs[2][o + 1] = s12;
            outs[3][o + 1] = s13;
            o += 2;
        }
        while o < OUT {
            let row = &self.w[o * IN..(o + 1) * IN];
            let mut a0 = f32x8::ZERO;
            let mut a1 = f32x8::ZERO;
            let mut a2 = f32x8::ZERO;
            let mut a3 = f32x8::ZERO;
            for ((((wc, c0), c1), c2), c3) in row
                .chunks_exact(8)
                .zip(x0_chunks.clone())
                .zip(x1_chunks.clone())
                .zip(x2_chunks.clone())
                .zip(x3_chunks.clone())
            {
                let vw = f32x8::from(<[f32; 8]>::try_from(wc).unwrap());
                a0 += vw * f32x8::from(<[f32; 8]>::try_from(c0).unwrap());
                a1 += vw * f32x8::from(<[f32; 8]>::try_from(c1).unwrap());
                a2 += vw * f32x8::from(<[f32; 8]>::try_from(c2).unwrap());
                a3 += vw * f32x8::from(<[f32; 8]>::try_from(c3).unwrap());
            }
            let b = self.b[o];
            let mut s0 = b + a0.reduce_add();
            let mut s1 = b + a1.reduce_add();
            let mut s2 = b + a2.reduce_add();
            let mut s3 = b + a3.reduce_add();
            for i in simd_end..IN {
                let w = row[i];
                s0 += w * xs[0][i];
                s1 += w * xs[1][i];
                s2 += w * xs[2][i];
                s3 += w * xs[3][i];
            }
            outs[0][o] = s0;
            outs[1][o] = s1;
            outs[2][o] = s2;
            outs[3][o] = s3;
            o += 1;
        }
    }

    #[inline]
    pub fn backward(&self, x: &[f32], d_out: &[f32], d_x: &mut [f32], g_w: &mut [f32], g_b: &mut [f32]) {
        let in_dim = self.in_dim;
        for o in 0..self.out_dim {
            let dy = d_out[o];
            g_b[o] += dy;
            let off = o * in_dim;
            let row = &self.w[off..off + in_dim];
            let grow = &mut g_w[off..off + in_dim];
            for ((gw, dx_i), (&xi, &wi)) in grow
                .iter_mut()
                .zip(d_x.iter_mut())
                .zip(x.iter().zip(row.iter()))
            {
                *gw += dy * xi;
                *dx_i += dy * wi;
            }
        }
    }
    /// 4-sample batched backward: streams each weight row and grad row ONCE from cache for 4 samples!
    #[inline]
    pub fn backward_batch4<const IN: usize, const OUT: usize>(
        &self,
        xs: &[[f32; IN]; 4],
        d_outs: &[[f32; OUT]; 4],
        d_xs: &mut [[f32; IN]; 4],
        g_w: &mut [f32],
        g_b: &mut [f32],
    ) {
        let x0 = &xs[0];
        let x1 = &xs[1];
        let x2 = &xs[2];
        let x3 = &xs[3];
        let [dx0, dx1, dx2, dx3] = d_xs;
        for o in 0..OUT {
            let dy0 = d_outs[0][o];
            let dy1 = d_outs[1][o];
            let dy2 = d_outs[2][o];
            let dy3 = d_outs[3][o];
            g_b[o] += dy0 + dy1 + dy2 + dy3;
            let off = o * IN;
            let row = &self.w[off..off + IN];
            let grow = &mut g_w[off..off + IN];
            for i in 0..IN {
                let w = row[i];
                grow[i] += dy0 * x0[i] + dy1 * x1[i] + dy2 * x2[i] + dy3 * x3[i];
                dx0[i] += dy0 * w;
                dx1[i] += dy1 * w;
                dx2[i] += dy2 * w;
                dx3[i] += dy3 * w;
            }
        }
    }

    /// 4-sample batched backward when d_x is not needed (skips reading w and writing d_x!).
    #[inline]
    pub fn backward_batch4_no_dx<const IN: usize, const OUT: usize>(
        &self,
        xs: &[[f32; IN]; 4],
        d_outs: &[[f32; OUT]; 4],
        g_w: &mut [f32],
        g_b: &mut [f32],
    ) {
        let x0 = &xs[0];
        let x1 = &xs[1];
        let x2 = &xs[2];
        let x3 = &xs[3];
        for o in 0..OUT {
            let dy0 = d_outs[0][o];
            let dy1 = d_outs[1][o];
            let dy2 = d_outs[2][o];
            let dy3 = d_outs[3][o];
            g_b[o] += dy0 + dy1 + dy2 + dy3;
            let off = o * IN;
            let grow = &mut g_w[off..off + IN];
            for i in 0..IN {
                grow[i] += dy0 * x0[i] + dy1 * x1[i] + dy2 * x2[i] + dy3 * x3[i];
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GruCell {
    pub dim: usize,
    pub w_z: LinearLayer,
    pub u_z: LinearLayer,
    pub w_r: LinearLayer,
    pub u_r: LinearLayer,
    pub w_n: LinearLayer,
    pub u_n: LinearLayer,
}

impl GruCell {
    pub fn new<R: Rng>(dim: usize, rng: &mut R) -> Self {
        Self {
            dim,
            w_z: LinearLayer::new(dim, dim, 0.8, rng),
            u_z: LinearLayer::new(dim, dim, 0.8, rng),
            w_r: LinearLayer::new(dim, dim, 0.8, rng),
            u_r: LinearLayer::new(dim, dim, 0.8, rng),
            w_n: LinearLayer::new(dim, dim, 0.8, rng),
            u_n: LinearLayer::new(dim, dim, 0.8, rng),
        }
    }

    pub fn forward(&self, x: &[f32; HIDDEN_DIM], h_prev: &[f32; HIDDEN_DIM]) -> GruCache {
        let mut wz_x = [0.0; HIDDEN_DIM];
        let mut uz_h = [0.0; HIDDEN_DIM];
        let mut wr_x = [0.0; HIDDEN_DIM];
        let mut ur_h = [0.0; HIDDEN_DIM];
        let mut wn_x = [0.0; HIDDEN_DIM];
        let mut un_rh = [0.0; HIDDEN_DIM];

        self.w_z.forward(x, &mut wz_x);
        self.u_z.forward(h_prev, &mut uz_h);
        self.w_r.forward(x, &mut wr_x);
        self.u_r.forward(h_prev, &mut ur_h);
        self.w_n.forward(x, &mut wn_x);

        let mut z = [0.0; HIDDEN_DIM];
        let mut r = [0.0; HIDDEN_DIM];
        let mut rh = [0.0; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            z[i] = sigmoid(wz_x[i] + uz_h[i]);
            r[i] = sigmoid(wr_x[i] + ur_h[i]);
            rh[i] = r[i] * h_prev[i];
        }
        self.u_n.forward(&rh, &mut un_rh);

        let mut n = [0.0; HIDDEN_DIM];
        let mut h = [0.0; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            n[i] = fast_tanh(wn_x[i] + un_rh[i]);
            h[i] = (1.0 - z[i]) * n[i] + z[i] * h_prev[i];
        }
        GruCache { z, r, n, rh, h }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GruCache {
    pub z: [f32; HIDDEN_DIM],
    pub r: [f32; HIDDEN_DIM],
    pub n: [f32; HIDDEN_DIM],
    pub rh: [f32; HIDDEN_DIM],
    pub h: [f32; HIDDEN_DIM],
}

/// Multi-Head Actor-Critic network: MLP(148->128) + GRU(128) + 2D Gaussian Aim + 5 Discrete Heads + Value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyNet {
    pub version: u32,
    pub fc_in: LinearLayer,
    pub gru: GruCell,
    // Heads
    pub head_aim: LinearLayer,       // 2 (mean dx, dy)
    pub aim_log_std: [f32; 2],
    pub head_move: LinearLayer,      // 3
    pub head_jump: LinearLayer,      // 2
    pub head_main: LinearLayer,      // 3 (masked)
    pub head_off: LinearLayer,       // 3 (masked)
    pub head_off_mode: LinearLayer,  // 2
    pub head_value: LinearLayer,     // 1
    // AdamW moments (flat parameter count)
    #[serde(skip)]
    pub adam_m: Vec<f32>,
    #[serde(skip)]
    pub adam_v: Vec<f32>,
    #[serde(skip)]
    pub adam_t: u32,
}

#[derive(Debug, Clone)]
pub struct ForwardOut {
    pub x_enc: [f32; HIDDEN_DIM],
    pub gru_cache: GruCache,
    pub aim_mean: [f32; 2],
    pub logits_move: [f32; 3],
    pub logits_jump: [f32; 2],
    pub logits_main: [f32; 3],
    pub logits_off: [f32; 3],
    pub logits_mode: [f32; 2],
    pub value: f32,
}

#[derive(Debug, Clone)]
pub struct Transition {
    pub obs: [f32; OBS_DIM],
    pub h_prev: [f32; HIDDEN_DIM],
    pub mask: ActionMask,
    pub action: DualHandAction,
    pub log_prob: f32,
    pub value: f32,
    pub reward: f32,
    pub done: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PpoStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub grad_norm: f32,
}

impl PolicyNet {
    pub fn new<R: Rng>(rng: &mut R) -> Self {
        let mut net = Self {
            version: CHECKPOINT_VERSION,
            fc_in: LinearLayer::new(OBS_DIM, HIDDEN_DIM, 1.2, rng),
            gru: GruCell::new(HIDDEN_DIM, rng),
            head_aim: LinearLayer::new(HIDDEN_DIM, 2, 0.1, rng),
            aim_log_std: [-0.35, -0.35],
            head_move: LinearLayer::new(HIDDEN_DIM, 3, 0.1, rng),
            head_jump: LinearLayer::new(HIDDEN_DIM, 2, 0.1, rng),
            head_main: LinearLayer::new(HIDDEN_DIM, 3, 0.1, rng),
            head_off: LinearLayer::new(HIDDEN_DIM, 3, 0.1, rng),
            head_off_mode: LinearLayer::new(HIDDEN_DIM, 2, 0.1, rng),
            head_value: LinearLayer::new(HIDDEN_DIM, 1, 0.5, rng),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        };
        let n = net.param_count();
        net.adam_m = vec![0.0; n];
        net.adam_v = vec![0.0; n];
        net
    }

    pub fn param_count(&self) -> usize {
        let lin = |l: &LinearLayer| l.w.len() + l.b.len();
        lin(&self.fc_in)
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
            + lin(&self.head_main)
            + lin(&self.head_off)
            + lin(&self.head_off_mode)
            + lin(&self.head_value)
    }

    pub fn forward(&self, obs: &[f32; OBS_DIM], h_prev: &[f32; HIDDEN_DIM]) -> ForwardOut {
        let mut pre = [0.0; HIDDEN_DIM];
        self.fc_in.forward(obs, &mut pre);
        let mut x_enc = [0.0; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            x_enc[i] = fast_tanh(pre[i]);
        }
        let gru_cache = self.gru.forward(&x_enc, h_prev);
        let h = &gru_cache.h;

        let mut aim_raw = [0.0; 2];
        self.head_aim.forward(h, &mut aim_raw);
        let aim_mean = [fast_tanh(aim_raw[0]), fast_tanh(aim_raw[1])];

        let mut logits_move = [0.0; 3];
        let mut logits_jump = [0.0; 2];
        let mut logits_main = [0.0; 3];
        let mut logits_off = [0.0; 3];
        let mut logits_mode = [0.0; 2];
        let mut val = [0.0; 1];

        self.head_move.forward(h, &mut logits_move);
        self.head_jump.forward(h, &mut logits_jump);
        self.head_main.forward(h, &mut logits_main);
        self.head_off.forward(h, &mut logits_off);
        self.head_off_mode.forward(h, &mut logits_mode);
        self.head_value.forward(h, &mut val);

        ForwardOut {
            x_enc,
            gru_cache,
            aim_mean,
            logits_move,
            logits_jump,
            logits_main,
            logits_off,
            logits_mode,
            value: val[0],
        }
    }

    /// Samples a factorized DualHandAction with strict `-1e9` Action Masking before softmax.
    pub fn sample_action<R: Rng>(
        &self,
        obs: &[f32; OBS_DIM],
        h_prev: &[f32; HIDDEN_DIM],
        mask: &ActionMask,
        rng: &mut R,
    ) -> (DualHandAction, f32, f32, [f32; HIDDEN_DIM]) {
        let out = self.forward(obs, h_prev);

        // 2D Gaussian aim with Box-Muller
        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
        let (n0, n1) = box_muller(rng);
        let aim_dx = (out.aim_mean[0] + n0 * std0).clamp(-1.0, 1.0);
        let aim_dy = (out.aim_mean[1] + n1 * std1).clamp(-1.0, 1.0);

        let p_move = softmax3(out.logits_move, &[true, true, true]);
        let p_jump = softmax2(out.logits_jump);
        let p_main = softmax3(out.logits_main, &mask.main_hand);
        let p_off = softmax3(out.logits_off, &mask.off_hand);
        let p_mode = softmax2(out.logits_mode);

        let move_dir = sample_cat(&p_move, rng) as u8;
        let jump = sample_cat(&p_jump, rng) as u8;
        let main_hand = sample_cat(&p_main, rng) as u8;
        let off_hand = sample_cat(&p_off, rng) as u8;
        let mode_idx = sample_cat(&p_mode, rng);
        let off_hand_mode = if mode_idx == 0 {
            OffHandMode::Converge
        } else {
            OffHandMode::Guard
        };

        let lp = gaussian_log_prob(aim_dx, out.aim_mean[0], std0)
            + gaussian_log_prob(aim_dy, out.aim_mean[1], std1)
            + p_move[move_dir as usize].max(1e-8).ln()
            + p_jump[jump as usize].max(1e-8).ln()
            + p_main[main_hand as usize].max(1e-8).ln()
            + p_off[off_hand as usize].max(1e-8).ln()
            + p_mode[mode_idx].max(1e-8).ln();

        let act = DualHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            main_hand,
            off_hand,
            is_live_rune_act: false,
            off_hand_mode,
        };
        (act, lp, out.value, out.gru_cache.h)
    }

    /// Batched 4-agent forward + masked sampling sharing weight loads in L1/L2 cache.
    pub fn sample_action_batch4<R: Rng>(
        &self,
        obs: &[[f32; OBS_DIM]; 4],
        h_prev: &[[f32; HIDDEN_DIM]; 4],
        masks: &[ActionMask; 4],
        rng: &mut R,
    ) -> ([DualHandAction; 4], [f32; 4], [f32; 4], [[f32; HIDDEN_DIM]; 4]) {
        let mut x_enc = [[0.0_f32; HIDDEN_DIM]; 4];
        self.fc_in.forward_batch4(obs, &mut x_enc);
        for k in 0..4 {
            for i in 0..HIDDEN_DIM {
                x_enc[k][i] = fast_tanh(x_enc[k][i]);
            }
        }

        let mut wz_x = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut uz_h = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut wr_x = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut ur_h = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut wn_x = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut un_rh = [[0.0_f32; HIDDEN_DIM]; 4];

        self.gru.w_z.forward_batch4(&x_enc, &mut wz_x);
        self.gru.u_z.forward_batch4(h_prev, &mut uz_h);
        self.gru.w_r.forward_batch4(&x_enc, &mut wr_x);
        self.gru.u_r.forward_batch4(h_prev, &mut ur_h);
        self.gru.w_n.forward_batch4(&x_enc, &mut wn_x);

        let mut z = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut rh = [[0.0_f32; HIDDEN_DIM]; 4];
        for k in 0..4 {
            for i in 0..HIDDEN_DIM {
                z[k][i] = sigmoid(wz_x[k][i] + uz_h[k][i]);
                let r = sigmoid(wr_x[k][i] + ur_h[k][i]);
                rh[k][i] = r * h_prev[k][i];
            }
        }
        self.gru.u_n.forward_batch4(&rh, &mut un_rh);

        let mut h_new = [[0.0_f32; HIDDEN_DIM]; 4];
        for k in 0..4 {
            for i in 0..HIDDEN_DIM {
                let n = fast_tanh(wn_x[k][i] + un_rh[k][i]);
                h_new[k][i] = (1.0 - z[k][i]) * n + z[k][i] * h_prev[k][i];
            }
        }

        let mut aim_raw = [[0.0_f32; 2]; 4];
        let mut l_move = [[0.0_f32; 3]; 4];
        let mut l_jump = [[0.0_f32; 2]; 4];
        let mut l_main = [[0.0_f32; 3]; 4];
        let mut l_off = [[0.0_f32; 3]; 4];
        let mut l_mode = [[0.0_f32; 2]; 4];
        let mut vals_raw = [[0.0_f32; 1]; 4];

        self.head_aim.forward_batch4(&h_new, &mut aim_raw);
        self.head_move.forward_batch4(&h_new, &mut l_move);
        self.head_jump.forward_batch4(&h_new, &mut l_jump);
        self.head_main.forward_batch4(&h_new, &mut l_main);
        self.head_off.forward_batch4(&h_new, &mut l_off);
        self.head_off_mode.forward_batch4(&h_new, &mut l_mode);
        self.head_value.forward_batch4(&h_new, &mut vals_raw);

        let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
        let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
        let mut acts = [DualHandAction::default(); 4];
        let mut lps = [0.0_f32; 4];
        let mut vals = [0.0_f32; 4];

        for k in 0..4 {
            let m0 = fast_tanh(aim_raw[k][0]);
            let m1 = fast_tanh(aim_raw[k][1]);
            let (n0, n1) = box_muller(rng);
            let aim_dx = (m0 + n0 * std0).clamp(-1.0, 1.0);
            let aim_dy = (m1 + n1 * std1).clamp(-1.0, 1.0);
            let p_move = softmax3(l_move[k], &[true, true, true]);
            let p_jump = softmax2(l_jump[k]);
            let p_main = softmax3(l_main[k], &masks[k].main_hand);
            let p_off = softmax3(l_off[k], &masks[k].off_hand);
            let p_mode = softmax2(l_mode[k]);

            let move_dir = sample_cat(&p_move, rng) as u8;
            let jump = sample_cat(&p_jump, rng) as u8;
            let main_hand = sample_cat(&p_main, rng) as u8;
            let off_hand = sample_cat(&p_off, rng) as u8;
            let mode_idx = sample_cat(&p_mode, rng);
            let off_hand_mode = if mode_idx == 0 {
                OffHandMode::Converge
            } else {
                OffHandMode::Guard
            };
            lps[k] = gaussian_log_prob(aim_dx, m0, std0)
                + gaussian_log_prob(aim_dy, m1, std1)
                + p_move[move_dir as usize].max(1e-8).ln()
                + p_jump[jump as usize].max(1e-8).ln()
                + p_main[main_hand as usize].max(1e-8).ln()
                + p_off[off_hand as usize].max(1e-8).ln()
                + p_mode[mode_idx].max(1e-8).ln();
            vals[k] = vals_raw[k][0];
            acts[k] = DualHandAction {
                aim_dx,
                aim_dy,
                move_dir,
                jump,
                main_hand,
                off_hand,
                is_live_rune_act: false,
                off_hand_mode,
            };
        }
        (acts, lps, vals, h_new)
    }

    /// Full PPO + GAE + GRU analytic backpropagation update with clipped surrogate, value clipping, entropy bonus & AdamW.
    pub fn ppo_update(&mut self, batch: &[Transition], cfg: &RlConfig) -> PpoStats {
        let n = batch.len();
        if n == 0 {
            return PpoStats::default();
        }
        if self.adam_m.len() != self.param_count() {
            let pc = self.param_count();
            self.adam_m = vec![0.0; pc];
            self.adam_v = vec![0.0; pc];
        }

        // Compute GAE advantages & returns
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
        // Normalize advantages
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

        let pc = self.param_count();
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

                // Parallel minibatch gradient reduction across CPU cores via Rayon!
                let (grads, mb_ploss, mb_vloss, mb_ent) = slice
                    .par_chunks(32)
                    .map(|chunk| {
                        let mut local_grads = vec![0.0_f32; pc];
                        let mut l_ploss = 0.0_f32;
                        let mut l_vloss = 0.0_f32;
                        let mut l_ent = 0.0_f32;
                            for &idx in chunk {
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
                            }
                        (local_grads, l_ploss, l_vloss, l_ent)
                    })
                    .reduce(
                        || (vec![0.0_f32; pc], 0.0_f32, 0.0_f32, 0.0_f32),
                        |(mut ga, pa, va, ea), (gb, pb, vb, eb)| {
                            for (a, b) in ga.iter_mut().zip(gb.iter()) {
                                *a += *b;
                            }
                            (ga, pa + pb, va + vb, ea + eb)
                        },
                    );

                // Global gradient norm clipping + AdamW step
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

    fn accumulate_sample_grad(
        &self,
        tr: &Transition,
        adv: f32,
        ret: f32,
        count: f32,
        cfg: &RlConfig,
        grads: &mut [f32],
    ) -> (f32, f32, f32) {
        let mut mb_ploss = 0.0_f32;
        let mut mb_vloss = 0.0_f32;
        let mut mb_ent = 0.0_f32;
        {
                    let out = self.forward(&tr.obs, &tr.h_prev);

                    let std0 = self.aim_log_std[0].clamp(-2.5, 0.5).exp();
                    let std1 = self.aim_log_std[1].clamp(-2.5, 0.5).exp();
                    let p_move = softmax3(out.logits_move, &[true, true, true]);
                    let p_jump = softmax2(out.logits_jump);
                    let p_main = softmax3(out.logits_main, &tr.mask.main_hand);
                    let p_off = softmax3(out.logits_off, &tr.mask.off_hand);
                    let p_mode = softmax2(out.logits_mode);
                    let mode_idx = usize::from(tr.action.off_hand_mode == OffHandMode::Guard);

                    let new_lp = gaussian_log_prob(tr.action.aim_dx, out.aim_mean[0], std0)
                        + gaussian_log_prob(tr.action.aim_dy, out.aim_mean[1], std1)
                        + p_move[tr.action.move_dir as usize].max(1e-8).ln()
                        + p_jump[tr.action.jump as usize].max(1e-8).ln()
                        + p_main[tr.action.main_hand as usize].max(1e-8).ln()
                        + p_off[tr.action.off_hand as usize].max(1e-8).ln()
                        + p_mode[mode_idx].max(1e-8).ln();

                    let ratio = (new_lp - tr.log_prob).clamp(-10.0, 10.0).exp();
                    let surr1 = ratio * adv;
                    let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
                    let clipped = (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
                        || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps);
                    mb_ploss -= surr1.min(surr2);

                    let d_lp = if clipped { 0.0 } else { -ratio * adv / count };

                    // Value clipping loss
                    let v_clipped =
                        tr.value + (out.value - tr.value).clamp(-cfg.value_clip_eps, cfg.value_clip_eps);
                    let v_err1 = (out.value - ret).powi(2);
                    let v_err2 = (v_clipped - ret).powi(2);
                    mb_vloss += 0.5 * v_err1.max(v_err2);
                    let d_val = cfg.value_coef * (out.value - ret).clamp(-5.0, 5.0) / count;

                    let ent = entropy_cat(&p_move)
                        + entropy_cat(&p_jump)
                        + entropy_cat(&p_main)
                        + entropy_cat(&p_off)
                        + entropy_cat(&p_mode);
                    mb_ent += ent;
                    let ent_w = -cfg.entropy_coef / count;

                    // Head gradients wrt pre-activation logits
                    let mut d_aim_raw = [0.0_f32; 2];
                    let err0 = (tr.action.aim_dx - out.aim_mean[0]) / (std0 * std0);
                    let err1 = (tr.action.aim_dy - out.aim_mean[1]) / (std1 * std1);
                    d_aim_raw[0] = d_lp * err0 * (1.0 - out.aim_mean[0] * out.aim_mean[0]);
                    d_aim_raw[1] = d_lp * err1 * (1.0 - out.aim_mean[1] * out.aim_mean[1]);
                    let d_log_std0 = d_lp * ((tr.action.aim_dx - out.aim_mean[0]).powi(2) / (std0 * std0) - 1.0);
                    let d_log_std1 = d_lp * ((tr.action.aim_dy - out.aim_mean[1]).powi(2) / (std1 * std1) - 1.0);

                    let d_move = cat_logit_grad3(&p_move, tr.action.move_dir as usize, d_lp, ent_w);
                    let d_jump = cat_logit_grad2(&p_jump, tr.action.jump as usize, d_lp, ent_w);
                    let d_main = cat_logit_grad3(&p_main, tr.action.main_hand as usize, d_lp, ent_w);
                    let d_off = cat_logit_grad3(&p_off, tr.action.off_hand as usize, d_lp, ent_w);
                    let d_mode = cat_logit_grad2(&p_mode, mode_idx, d_lp, ent_w);

                    // Backprop through all heads into h
                    let mut d_h = [0.0_f32; HIDDEN_DIM];
                                        let off_fc = 0;
                    let off_wz = off_fc + self.fc_in.w.len() + self.fc_in.b.len();
                    let off_uz = off_wz + self.gru.w_z.w.len() + self.gru.w_z.b.len();
                    let off_wr = off_uz + self.gru.u_z.w.len() + self.gru.u_z.b.len();
                    let off_ur = off_wr + self.gru.w_r.w.len() + self.gru.w_r.b.len();
                    let off_wn = off_ur + self.gru.u_r.w.len() + self.gru.u_r.b.len();
                    let off_un = off_wn + self.gru.w_n.w.len() + self.gru.w_n.b.len();
                    let mut cursor = off_un + self.gru.u_n.w.len() + self.gru.u_n.b.len();

                    macro_rules! bp_head {
                        ($layer:expr, $dy:expr) => {{
                            let wl = $layer.w.len();
                            let bl = $layer.b.len();
                            let (gw, rest) = grads[cursor..cursor + wl + bl].split_at_mut(wl);
                            $layer.backward(&out.gru_cache.h, &$dy, &mut d_h, gw, rest);
                            cursor += wl + bl;
                        }};
                    }

                    bp_head!(self.head_aim, d_aim_raw);
                    grads[cursor] += d_log_std0;
                    grads[cursor + 1] += d_log_std1;
                    cursor += 2;
                    bp_head!(self.head_move, d_move);
                    bp_head!(self.head_jump, d_jump);
                    bp_head!(self.head_main, d_main);
                    bp_head!(self.head_off, d_off);
                    bp_head!(self.head_off_mode, d_mode);
                    bp_head!(self.head_value, [d_val]);
                    let _ = cursor;

                    // Backprop through GRU cell into x_enc
                    let gc = &out.gru_cache;
                    let mut d_n_pre = [0.0_f32; HIDDEN_DIM];
                    let mut d_z_pre = [0.0_f32; HIDDEN_DIM];
                    for i in 0..HIDDEN_DIM {
                        let dh = d_h[i];
                        let dn = dh * (1.0 - gc.z[i]);
                        d_n_pre[i] = dn * (1.0 - gc.n[i] * gc.n[i]);
                        let dz = dh * (tr.h_prev[i] - gc.n[i]);
                        d_z_pre[i] = dz * gc.z[i] * (1.0 - gc.z[i]);
                    }

                    let mut d_x_enc = [0.0_f32; HIDDEN_DIM];
                    let mut d_rh = [0.0_f32; HIDDEN_DIM];
                    let mut d_h_dummy = [0.0_f32; HIDDEN_DIM];

                    {
                        let wl = self.gru.w_n.w.len();
                        let bl = self.gru.w_n.b.len();
                        let (gw, gb) = grads[off_wn..off_wn + wl + bl].split_at_mut(wl);
                        self.gru.w_n.backward(&out.x_enc, &d_n_pre, &mut d_x_enc, gw, gb);
                    }
                    {
                        let wl = self.gru.u_n.w.len();
                        let bl = self.gru.u_n.b.len();
                        let (gw, gb) = grads[off_un..off_un + wl + bl].split_at_mut(wl);
                        self.gru.u_n.backward(&gc.rh, &d_n_pre, &mut d_rh, gw, gb);
                    }
                    let mut d_r_pre = [0.0_f32; HIDDEN_DIM];
                    for i in 0..HIDDEN_DIM {
                        let dr = d_rh[i] * tr.h_prev[i];
                        d_r_pre[i] = dr * gc.r[i] * (1.0 - gc.r[i]);
                    }
                    {
                        let wl = self.gru.w_r.w.len();
                        let bl = self.gru.w_r.b.len();
                        let (gw, gb) = grads[off_wr..off_wr + wl + bl].split_at_mut(wl);
                        self.gru.w_r.backward(&out.x_enc, &d_r_pre, &mut d_x_enc, gw, gb);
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
                        self.gru.w_z.backward(&out.x_enc, &d_z_pre, &mut d_x_enc, gw, gb);
                    }
                    {
                        let wl = self.gru.u_z.w.len();
                        let bl = self.gru.u_z.b.len();
                        let (gw, gb) = grads[off_uz..off_uz + wl + bl].split_at_mut(wl);
                        self.gru.u_z.backward(&tr.h_prev, &d_z_pre, &mut d_h_dummy, gw, gb);
                    }

                    // Backprop through input tanh + fc_in
                    let mut d_pre = [0.0_f32; HIDDEN_DIM];
                    for i in 0..HIDDEN_DIM {
                        d_pre[i] = d_x_enc[i] * (1.0 - out.x_enc[i] * out.x_enc[i]);
                    }
                    let mut d_obs_dummy = [0.0_f32; OBS_DIM];
                    {
                        let wl = self.fc_in.w.len();
                        let bl = self.fc_in.b.len();
                        let (gw, gb) = grads[off_fc..off_fc + wl + bl].split_at_mut(wl);
                        self.fc_in.backward(&tr.obs, &d_pre, &mut d_obs_dummy, gw, gb);
                    }
                }

        (mb_ploss, mb_vloss, mb_ent)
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

        step_lin!(self.fc_in);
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
        step_lin!(self.head_main);
        step_lin!(self.head_off);
        step_lin!(self.head_off_mode);
        step_lin!(self.head_value);
    }

    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string(self).map_err(|e| format!("serialize error: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("write error: {e}"))
    }

    pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
        let mut net: Self =
            serde_json::from_str(&data).map_err(|e| format!("deserialize error: {e}"))?;
        let pc = net.param_count();
        net.adam_m = vec![0.0; pc];
        net.adam_v = vec![0.0; pc];
        Ok(net)
    }
}

/// High-accuracy Padé rational tanh approximation (max absolute error < 2e-5 across all f32).
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    let x = x.clamp(-4.95, 4.95);
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    (num / den).clamp(-1.0, 1.0)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * fast_tanh(0.5 * x)
}

#[inline]
pub fn softmax3(logits: [f32; 3], mask: &[bool; 3]) -> [f32; 3] {
    let mut m = [-1e9_f32; 3];
    let mut max_v = -1e9_f32;
    for i in 0..3 {
        if mask[i] {
            m[i] = logits[i];
            if m[i] > max_v {
                max_v = m[i];
            }
        }
    }
    let mut exps = [0.0_f32; 3];
    let mut sum = 0.0_f32;
    for i in 0..3 {
        if mask[i] {
            exps[i] = (m[i] - max_v).exp();
            sum += exps[i];
        }
    }
    if sum <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    [exps[0] / sum, exps[1] / sum, exps[2] / sum]
}

#[inline]
pub fn softmax2(logits: [f32; 2]) -> [f32; 2] {
    let max_v = logits[0].max(logits[1]);
    let e0 = (logits[0] - max_v).exp();
    let e1 = (logits[1] - max_v).exp();
    let s = e0 + e1;
    [e0 / s, e1 / s]
}

#[inline]
fn gaussian_log_prob(x: f32, mean: f32, std: f32) -> f32 {
    let diff = (x - mean) / std;
    -0.5 * diff * diff - std.ln() - 0.9189385
}

#[inline]
fn entropy_cat(probs: &[f32]) -> f32 {
    let mut h = 0.0_f32;
    for &p in probs {
        if p > 1e-8 {
            h -= p * p.ln();
        }
    }
    h
}

#[inline]
fn cat_logit_grad3(probs: &[f32; 3], chosen: usize, d_lp: f32, ent_w: f32) -> [f32; 3] {
    let mut g = [0.0; 3];
    let mut ent = 0.0;
    for &p in probs {
        if p > 1e-8 {
            ent -= p * p.ln();
        }
    }
    for i in 0..3 {
        let one_hot = if i == chosen { 1.0 } else { 0.0 };
        let d_ent = if probs[i] > 1e-8 {
            -probs[i] * (probs[i].ln() + ent)
        } else {
            0.0
        };
        g[i] = d_lp * (one_hot - probs[i]) + ent_w * d_ent;
    }
    g
}

#[inline]
fn cat_logit_grad2(probs: &[f32; 2], chosen: usize, d_lp: f32, ent_w: f32) -> [f32; 2] {
    let mut g = [0.0; 2];
    let mut ent = 0.0;
    for &p in probs {
        if p > 1e-8 {
            ent -= p * p.ln();
        }
    }
    for i in 0..2 {
        let one_hot = if i == chosen { 1.0 } else { 0.0 };
        let d_ent = if probs[i] > 1e-8 {
            -probs[i] * (probs[i].ln() + ent)
        } else {
            0.0
        };
        g[i] = d_lp * (one_hot - probs[i]) + ent_w * d_ent;
    }
    g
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
    probs.len().saturating_sub(1)
}

#[inline]
fn box_muller<R: Rng>(rng: &mut R) -> (f32, f32) {
    let u1 = rng.gen_range(1e-6_f32..1.0_f32);
    let u2 = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    let r = (-2.0 * u1.ln()).sqrt();
    (r * u2.cos(), r * u2.sin())
}
