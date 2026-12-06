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
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.b[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
    }

    #[inline]
    pub fn backward(&self, x: &[f32], d_out: &[f32], d_x: &mut [f32], g_w: &mut [f32], g_b: &mut [f32]) {
        for o in 0..self.out_dim {
            let dy = d_out[o];
            g_b[o] += dy;
            let off = o * self.in_dim;
            let row = &self.w[off..off + self.in_dim];
            let grow = &mut g_w[off..off + self.in_dim];
            for i in 0..self.in_dim {
                grow[i] += dy * x[i];
                d_x[i] += dy * row[i];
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
            n[i] = (wn_x[i] + un_rh[i]).tanh();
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
            x_enc[i] = pre[i].tanh();
        }
        let gru_cache = self.gru.forward(&x_enc, h_prev);
        let h = &gru_cache.h;

        let mut aim_raw = [0.0; 2];
        self.head_aim.forward(h, &mut aim_raw);
        let aim_mean = [aim_raw[0].tanh(), aim_raw[1].tanh()];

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
            off_hand_mode,
        };
        (act, lp, out.value, out.gru_cache.h)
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
        let mut grads = vec![0.0_f32; pc];
        let mut total_ploss = 0.0_f32;
        let mut total_vloss = 0.0_f32;
        let mut total_ent = 0.0_f32;
        let mut total_gnorm = 0.0_f32;
        let mut updates = 0usize;

        let mb = cfg.minibatch_size.max(1).min(n);

        for _epoch in 0..cfg.epochs {
            let mut start = 0;
            while start < n {
                let end = (start + mb).min(n);
                let count = (end - start) as f32;
                grads.fill(0.0);

                let mut mb_ploss = 0.0_f32;
                let mut mb_vloss = 0.0_f32;
                let mut mb_ent = 0.0_f32;

                for idx in start..end {
                    let tr = &batch[idx];
                    let adv = advantages[idx];
                    let ret = returns[idx];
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

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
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
