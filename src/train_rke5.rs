//! RKE5 trainer: unit-scale float training of the architecture in `rke5.rs`,
//! exported through `rke5::quantize` (FT x255 i16, hidden x127, out/PSQT x16129).
//!
//! CPU-only and sparse where it matters: FT/PSQT gradients and Adam state are
//! only touched for feature rows seen in a batch (per-row Adam step counts).
//! Loss is Stockfish's sf loss (lambda blend of SF win-prob and game result),
//! reusing `train::sf_loss_grad`. Single-threaded and seed-deterministic, so a
//! retrain with the same seed/data reproduces the same export.
//!
//! Run: `rookchess trainrke5 <tsv...> --out net.bin [--epochs 2] [--batch 4096]
//!       [--lr 1e-4] [--lambda 0.9] [--wd 1e-4] [--seed 7] [--limit N] [--val N]`
//! TSV rows are `fen<TAB>cp-white<TAB>result-white`, same as `train`.

use crate::rke5::{self, H, INPUTS, L1IN, L2, L3, OB};
use crate::train::sf_loss_grad;
use chess::{Board, Color};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

const K: f32 = 400.0 / std::f32::consts::LN_10;

// Above two lines: z (unit logit) -> centipawns is z * K.

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        // [0, 1)
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self, std: f32) -> f32 {
        // Box-Muller, one variate per call (cheap enough at init time).
        let u1 = self.next_f32().max(1e-12);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos() * std
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Clone)]
struct Row {
    fw: [u16; 32],
    nw: u8,
    fb: [u16; 32],
    nb: u8,
    bucket: u8,
    cp: i16,
    res: f32,
    stm_white: bool,
}

fn row_from(board: &Board, cp: i16, res: f32) -> Row {
    let f = rke5::features(board);
    Row {
        fw: f.stm,
        nw: f.nstm,
        fb: f.otm,
        nb: f.notm,
        bucket: rke5::out_bucket(board) as u8,
        cp,
        res,
        stm_white: board.side_to_move() == Color::White,
    }
}

struct Model {
    ft: Vec<f32>,      // INPUTS * H
    ft_bias: Vec<f32>, // H
    l1: Vec<f32>,      // L2 * L1IN
    l1_bias: Vec<f32>, // L2
    l2: Vec<f32>,      // L2 * 2 * L3, [n][screlu|clipped][m]
    l2_bias: Vec<f32>, // L3
    out_w: Vec<f32>,   // OB * L3
    out_bias: Vec<f32>,// OB
    psq: Vec<f32>,     // INPUTS * OB
}

impl Model {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed.max(1));
        let mut gen = |n: usize, std: f32, r: &mut Rng| -> Vec<f32> {
            (0..n).map(|_| r.normal(std)).collect()
        };
        let ft = gen(INPUTS * H, 0.05, &mut r);
        // Centered init: ft_bias 0.5 puts clamped FT activations mostly in
        // (0,1) (acc std ~0.27 around 0.5), pairwise inputs ~0.25 mean.
        // Zero biases here caused a dead-ReLU collapse (h1 == 0 everywhere,
        // head gradients vanish, only PSQT learns). Scales target ~0.3
        // pre-activation std per layer with biases at 0.25.
        let l1 = gen(L1IN * L2, 0.05, &mut r);
        let l2 = gen(L2 * 2 * L3, 0.20, &mut r);
        let out_w = gen(OB * L3, 0.20, &mut r);
        let psq = gen(INPUTS * OB, 0.05, &mut r);
        Self {
            ft,
            ft_bias: vec![0.5; H],
            l1,
            l1_bias: vec![0.25; L2],
            l2,
            l2_bias: vec![0.25; L3],
            out_w,
            out_bias: vec![0.0; OB],
            psq,
        }
    }
}

struct Cache {
    acc_w: [f32; H],
    acc_b: [f32; H],
    pairwise: [f32; L1IN],
    h1_pre: [f32; L2],
    h1: [f32; L2],
    h2_pre: [f32; L3],
    h2: [f32; L3],
    z: f32,
}

fn forward(m: &Model, row: &Row) -> Cache {
    let mut acc_w = [0f32; H];
    let mut acc_b = [0f32; H];
    for i in 0..H {
        acc_w[i] = m.ft_bias[i];
        acc_b[i] = m.ft_bias[i];
    }
    for t in 0..row.nw as usize {
        let f = row.fw[t] as usize;
        let w = &m.ft[f * H..f * H + H];
        for i in 0..H {
            acc_w[i] += w[i];
        }
    }
    for t in 0..row.nb as usize {
        let f = row.fb[t] as usize;
        let w = &m.ft[f * H..f * H + H];
        for i in 0..H {
            acc_b[i] += w[i];
        }
    }
    let (us, them) = if row.stm_white { (&acc_w, &acc_b) } else { (&acc_b, &acc_w) };
    let mut pairwise = [0f32; L1IN];
    for k in 0..H / 2 {
        pairwise[k] = us[k].clamp(0.0, 1.0) * us[k + H / 2].clamp(0.0, 1.0);
        pairwise[H / 2 + k] = them[k].clamp(0.0, 1.0) * them[k + H / 2].clamp(0.0, 1.0);
    }
    let mut h1_pre = [0f32; L2];
    let mut h1 = [0f32; L2];
    for n in 0..L2 {
        let mut s = m.l1_bias[n];
        let w = &m.l1[n * L1IN..n * L1IN + L1IN];
        for i in 0..L1IN {
            s += pairwise[i] * w[i];
        }
        h1_pre[n] = s;
        h1[n] = s.clamp(0.0, 1.0);
    }
    let mut h2_pre = [0f32; L3];
    let mut h2 = [0f32; L3];
    for mm in 0..L3 {
        let mut s = m.l2_bias[mm];
        for n in 0..L2 {
            let v = h1[n];
            s += v * v * m.l2[(n * 2) * L3 + mm];
            s += v * m.l2[(n * 2 + 1) * L3 + mm];
        }
        h2_pre[mm] = s;
        h2[mm] = s.clamp(0.0, 1.0);
    }
    let b = row.bucket as usize;
    let mut z = m.out_bias[b];
    for mm in 0..L3 {
        z += h2[mm] * m.out_w[b * L3 + mm];
    }
    let (mut psq_w, mut psq_b) = (0f32, 0f32);
    for t in 0..row.nw as usize {
        psq_w += m.psq[row.fw[t] as usize * OB + b];
    }
    for t in 0..row.nb as usize {
        psq_b += m.psq[row.fb[t] as usize * OB + b];
    }
    z += if row.stm_white { (psq_w - psq_b) * 0.5 } else { (psq_b - psq_w) * 0.5 };
    Cache { acc_w, acc_b, pairwise, h1_pre, h1, h2_pre, h2, z }
}

struct Grads {
    ft: Vec<f32>,
    psq: Vec<f32>,
    ft_bias: [f32; H],
    l1: Vec<f32>,
    l1_bias: [f32; L2],
    l2: Vec<f32>,
    l2_bias: [f32; L3],
    out_w: Vec<f32>,
    out_bias: [f32; OB],
    ft_mark: Vec<bool>,
    psq_mark: Vec<bool>,
    ft_touched: Vec<u32>,
    psq_touched: Vec<u32>,
}

impl Grads {
    fn new() -> Self {
        Self {
            ft: vec![0.0; INPUTS * H],
            psq: vec![0.0; INPUTS * OB],
            ft_bias: [0.0; H],
            l1: vec![0.0; L1IN * L2],
            l1_bias: [0.0; L2],
            l2: vec![0.0; L2 * 2 * L3],
            l2_bias: [0.0; L3],
            out_w: vec![0.0; OB * L3],
            out_bias: [0.0; OB],
            ft_mark: vec![false; INPUTS],
            psq_mark: vec![false; INPUTS],
            ft_touched: Vec::new(),
            psq_touched: Vec::new(),
        }
    }
    fn touch_ft(&mut self, f: usize) {
        if !self.ft_mark[f] {
            self.ft_mark[f] = true;
            self.ft_touched.push(f as u32);
        }
    }
    fn touch_psq(&mut self, f: usize) {
        if !self.psq_mark[f] {
            self.psq_mark[f] = true;
            self.psq_touched.push(f as u32);
        }
    }
    fn clear(&mut self) {
        for &f in &self.ft_touched {
            let f = f as usize;
            self.ft[f * H..f * H + H].fill(0.0);
            self.ft_mark[f] = false;
        }
        for &f in &self.psq_touched {
            let f = f as usize;
            self.psq[f * OB..f * OB + OB].fill(0.0);
            self.psq_mark[f] = false;
        }
        self.ft_touched.clear();
        self.psq_touched.clear();
        self.ft_bias.fill(0.0);
        self.l1.fill(0.0);
        self.l1_bias.fill(0.0);
        self.l2.fill(0.0);
        self.l2_bias.fill(0.0);
        self.out_w.fill(0.0);
        self.out_bias.fill(0.0);
    }
}

/// Accumulate one row's gradient (summed, not averaged) into `g`.
/// Returns (loss, pred_cp_stm).
fn backward(m: &Model, row: &Row, lam: f32, g: &mut Grads) -> (f32, f32) {
    let c = forward(m, row);
    let cp_stm = if row.stm_white { row.cp as f32 } else { -(row.cp as f32) };
    let res_stm = if row.stm_white { row.res } else { 1.0 - row.res };
    let (loss, dz) = sf_loss_grad(c.z, cp_stm, res_stm, lam);
    let b = row.bucket as usize;

    for mm in 0..L3 {
        g.out_w[b * L3 + mm] += dz * c.h2[mm];
    }
    g.out_bias[b] += dz;
    // PSQT: us features +0.5*dz at this bucket, them features -0.5*dz.
    let (us_feats, us_n, them_feats, them_n) = if row.stm_white {
        (&row.fw, row.nw, &row.fb, row.nb)
    } else {
        (&row.fb, row.nb, &row.fw, row.nw)
    };
    for t in 0..us_n as usize {
        let f = us_feats[t] as usize;
        g.touch_psq(f);
        g.psq[f * OB + b] += dz * 0.5;
    }
    for t in 0..them_n as usize {
        let f = them_feats[t] as usize;
        g.touch_psq(f);
        g.psq[f * OB + b] -= dz * 0.5;
    }

    let mut gh2 = [0f32; L3];
    for mm in 0..L3 {
        if c.h2_pre[mm] > 0.0 && c.h2_pre[mm] < 1.0 {
            gh2[mm] = dz * m.out_w[b * L3 + mm];
        }
    }
    for mm in 0..L3 {
        g.l2_bias[mm] += gh2[mm];
        for n in 0..L2 {
            if gh2[mm] != 0.0 {
                g.l2[(n * 2) * L3 + mm] += gh2[mm] * c.h1[n] * c.h1[n];
                g.l2[(n * 2 + 1) * L3 + mm] += gh2[mm] * c.h1[n];
            }
        }
    }
    let mut gh1 = [0f32; L2];
    for n in 0..L2 {
        if c.h1_pre[n] > 0.0 && c.h1_pre[n] < 1.0 {
            let mut s = 0f32;
            for mm in 0..L3 {
                s += gh2[mm] * (2.0 * c.h1[n] * m.l2[(n * 2) * L3 + mm] + m.l2[(n * 2 + 1) * L3 + mm]);
            }
            gh1[n] = s;
        }
    }
    let mut gpair = [0f32; L1IN];
    for n in 0..L2 {
        if gh1[n] == 0.0 {
            continue;
        }
        g.l1_bias[n] += gh1[n];
        let w = &m.l1[n * L1IN..n * L1IN + L1IN];
        let gw = &mut g.l1[n * L1IN..n * L1IN + L1IN];
        for i in 0..L1IN {
            gw[i] += gh1[n] * c.pairwise[i];
            gpair[i] += gh1[n] * w[i];
        }
    }

    // Pairwise -> per-perspective accumulator gradients.
    let mut gacc_w = [0f32; H];
    let mut gacc_b = [0f32; H];
    let (acc_us, acc_them, g_us, g_them) = if row.stm_white {
        (&c.acc_w, &c.acc_b, &mut gacc_w, &mut gacc_b)
    } else {
        (&c.acc_b, &c.acc_w, &mut gacc_b, &mut gacc_w)
    };
    for k in 0..H / 2 {
        let (a, bb) = (acc_us[k].clamp(0.0, 1.0), acc_us[k + H / 2].clamp(0.0, 1.0));
        if acc_us[k] > 0.0 && acc_us[k] < 1.0 {
            g_us[k] += gpair[k] * bb;
        }
        if acc_us[k + H / 2] > 0.0 && acc_us[k + H / 2] < 1.0 {
            g_us[k + H / 2] += gpair[k] * a;
        }
        let (a, bb) = (acc_them[k].clamp(0.0, 1.0), acc_them[k + H / 2].clamp(0.0, 1.0));
        if acc_them[k] > 0.0 && acc_them[k] < 1.0 {
            g_them[k] += gpair[H / 2 + k] * bb;
        }
        if acc_them[k + H / 2] > 0.0 && acc_them[k + H / 2] < 1.0 {
            g_them[k + H / 2] += gpair[H / 2 + k] * a;
        }
    }
    for i in 0..H {
        g.ft_bias[i] += gacc_w[i] + gacc_b[i];
    }
    for t in 0..row.nw as usize {
        let f = row.fw[t] as usize;
        g.touch_ft(f);
        let gw = &mut g.ft[f * H..f * H + H];
        for i in 0..H {
            gw[i] += gacc_w[i];
        }
    }
    for t in 0..row.nb as usize {
        let f = row.fb[t] as usize;
        g.touch_ft(f);
        let gw = &mut g.ft[f * H..f * H + H];
        for i in 0..H {
            gw[i] += gacc_b[i];
        }
    }
    (loss, c.z * K)
}

fn adam_slice(p: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32], t: u32, lr: f32, wd: f32, inv_batch: f32) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    for i in 0..p.len() {
        let gc = grad[i] * inv_batch + wd * p[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gc;
        v[i] = b2 * v[i] + (1.0 - b2) * gc * gc;
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= lr * mh / (vh.sqrt() + 1e-8);
    }
}

struct Adam {
    m_ft: Vec<f32>,
    v_ft: Vec<f32>,
    m_psq: Vec<f32>,
    v_psq: Vec<f32>,
    ft_steps: Vec<u32>,
    psq_steps: Vec<u32>,
    // dense small params
    m_ft_bias: Vec<f32>, v_ft_bias: Vec<f32>,
    m_l1: Vec<f32>, v_l1: Vec<f32>,
    m_l1_bias: Vec<f32>, v_l1_bias: Vec<f32>,
    m_l2: Vec<f32>, v_l2: Vec<f32>,
    m_l2_bias: Vec<f32>, v_l2_bias: Vec<f32>,
    m_out: Vec<f32>, v_out: Vec<f32>,
    m_out_bias: Vec<f32>, v_out_bias: Vec<f32>,
    step: u32,
}

impl Adam {
    fn new() -> Self {
        let z = |n: usize| vec![0.0; n];
        Self {
            m_ft: z(INPUTS * H), v_ft: z(INPUTS * H),
            m_psq: z(INPUTS * OB), v_psq: z(INPUTS * OB),
            ft_steps: vec![0; INPUTS],
            psq_steps: vec![0; INPUTS],
            m_ft_bias: z(H), v_ft_bias: z(H),
            m_l1: z(L1IN * L2), v_l1: z(L1IN * L2),
            m_l1_bias: z(L2), v_l1_bias: z(L2),
            m_l2: z(L2 * 2 * L3), v_l2: z(L2 * 2 * L3),
            m_l2_bias: z(L3), v_l2_bias: z(L3),
            m_out: z(OB * L3), v_out: z(OB * L3),
            m_out_bias: z(OB), v_out_bias: z(OB),
            step: 0,
        }
    }
    fn apply(&mut self, mo: &mut Model, g: &Grads, lr: f32, wd: f32, batch: usize) {
        self.step += 1;
        let inv = 1.0 / batch.max(1) as f32;
        let t = self.step;
        adam_slice(&mut mo.ft_bias, &g.ft_bias, &mut self.m_ft_bias, &mut self.v_ft_bias, t, lr, wd, inv);
        adam_slice(&mut mo.l1, &g.l1, &mut self.m_l1, &mut self.v_l1, t, lr, wd, inv);
        adam_slice(&mut mo.l1_bias, &g.l1_bias, &mut self.m_l1_bias, &mut self.v_l1_bias, t, lr, wd, inv);
        adam_slice(&mut mo.l2, &g.l2, &mut self.m_l2, &mut self.v_l2, t, lr, wd, inv);
        adam_slice(&mut mo.l2_bias, &g.l2_bias, &mut self.m_l2_bias, &mut self.v_l2_bias, t, lr, wd, inv);
        adam_slice(&mut mo.out_w, &g.out_w, &mut self.m_out, &mut self.v_out, t, lr, wd, inv);
        adam_slice(&mut mo.out_bias, &g.out_bias, &mut self.m_out_bias, &mut self.v_out_bias, t, lr, wd, inv);
        for &f in &g.ft_touched {
            let f = f as usize;
            self.ft_steps[f] += 1;
            let tt = self.ft_steps[f];
            let (p, mm, vv) = (
                &mut mo.ft[f * H..f * H + H],
                &mut self.m_ft[f * H..f * H + H],
                &mut self.v_ft[f * H..f * H + H],
            );
            // borrow split via raw slices on disjoint fields is fine above;
            // grad slice borrowed from g (immutable) while p is mutable on mo.
            adam_slice(p, &g.ft[f * H..f * H + H], mm, vv, tt, lr, wd, inv);
        }
        for &f in &g.psq_touched {
            let f = f as usize;
            self.psq_steps[f] += 1;
            let tt = self.psq_steps[f];
            let (p, mm, vv) = (
                &mut mo.psq[f * OB..f * OB + OB],
                &mut self.m_psq[f * OB..f * OB + OB],
                &mut self.v_psq[f * OB..f * OB + OB],
            );
            adam_slice(p, &g.psq[f * OB..f * OB + OB], mm, vv, tt, lr, wd, inv);
        }
    }
}

fn evaluate(m: &Model, rows: &[Row], lam: f32) -> (f32, f32, f32, f32) {
    let (mut loss, mut mae, mut sign, mut sign15, mut n15) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for row in rows {
        let c = forward(m, row);
        let cp_stm = if row.stm_white { row.cp as f32 } else { -(row.cp as f32) };
        let res_stm = if row.stm_white { row.res } else { 1.0 - row.res };
        let (l, _) = sf_loss_grad(c.z, cp_stm, res_stm, lam);
        loss += l;
        let pred = c.z * K;
        mae += (pred - cp_stm).abs();
        if (pred > 0.0) == (cp_stm > 0.0) {
            sign += 1.0;
        }
        if cp_stm.abs() >= 15.0 {
            n15 += 1.0;
            if (pred > 0.0) == (cp_stm > 0.0) {
                sign15 += 1.0;
            }
        }
    }
    let n = rows.len().max(1) as f32;
    (loss / n, mae / n, sign / n, sign15 / n15.max(1.0))
}

/// Streaming TSV reader over multiple files, one epoch per pass. Files are
/// interleaved in blocks (512 lines each) so mixed corpora do not arrive as
/// sequential single-source phases.
struct EpochReader {
    readers: Vec<Option<BufReader<File>>>,
    done: Vec<bool>,
    paths: Vec<PathBuf>,
    cur: usize,
    turn_left: usize,
    lines_read: usize,
}

impl EpochReader {
    fn new(files: Vec<PathBuf>) -> Self {
        let n = files.len();
        Self { readers: (0..n).map(|_| None).collect(), done: vec![false; n], paths: files, cur: 0, turn_left: 512, lines_read: 0 }
    }
    fn advance(&mut self) -> bool {
        for _ in 0..self.paths.len() {
            self.cur = (self.cur + 1) % self.paths.len();
            self.turn_left = 512;
            if self.readers[self.cur].is_some() {
                return true;
            }
            if !self.done[self.cur] {
                if let Ok(f) = File::open(&self.paths[self.cur]) {
                    self.readers[self.cur] = Some(BufReader::with_capacity(1 << 20, f));
                    return true;
                }
                self.done[self.cur] = true;
            }
        }
        false
    }
    fn next_row(&mut self) -> Option<Row> {
        loop {
            if self.readers[self.cur].is_none() {
                if !self.advance() {
                    // Open the first file if nothing is open yet.
                    let f = File::open(&self.paths[self.cur]).ok()?;
                    self.readers[self.cur] = Some(BufReader::with_capacity(1 << 20, f));
                }
            }
            let mut line = String::new();
            let n = self.readers[self.cur].as_mut()?.read_line(&mut line).ok()?;
            if n == 0 {
                self.readers[self.cur] = None;
                self.done[self.cur] = true;
                if !self.advance() {
                    return None;
                }
                continue;
            }
            self.turn_left -= 1;
            if self.turn_left == 0 {
                self.advance();
            }
            self.lines_read += 1;
            let mut it = line.trim_end_matches(['\n', '\r']).split('\t');
            let fen = it.next()?;
            let cp: i16 = it.next()?.trim().parse().ok()?;
            let res: f32 = it.next()?.trim().parse().ok()?;
            if !(0.0..=1.0).contains(&res) {
                continue;
            }
            let board = Board::from_str(fen).ok()?;
            return Some(row_from(&board, cp, res));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loss_only(m: &Model, row: &Row, lam: f32) -> f32 {
        let c = forward(m, row);
        let cp_stm = if row.stm_white { row.cp as f32 } else { -(row.cp as f32) };
        let res_stm = if row.stm_white { row.res } else { 1.0 - row.res };
        sf_loss_grad(c.z, cp_stm, res_stm, lam).0
    }

    #[test]
    fn backward_matches_finite_differences() {
        let mut model = Model::new(7);
        let board = Board::from_str("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1").unwrap();
        let row = row_from(&board, -120, 0.5);
        let lam = 0.9f32;
        let mut g = Grads::new();
        let (loss0, _) = backward(&model, &row, lam, &mut g);
        assert!((loss0 - loss_only(&model, &row, lam)).abs() < 1e-6);

        // Deterministic pseudo-random direction over every parameter group.
        let mut r = Rng(0xdead_beef);
        let mut next_dir = |r: &mut Rng| r.next_f32() * 2.0 - 1.0;
        let b = row.bucket as usize;
        let f0 = row.fw[0] as usize;
        let f1 = row.fb[1] as usize;

        let (d_ft_bias, d_l1, d_l1_bias, d_l2, d_l2_bias, d_out, d_psq) = (
            (0..H).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..L1IN * L2).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..L2).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..L2 * 2 * L3).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..L3).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..L3).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
            (0..OB).map(|_| next_dir(&mut r)).collect::<Vec<f32>>(),
        );
        let d_ft0: Vec<f32> = (0..H).map(|_| next_dir(&mut r)).collect();
        let d_ft1: Vec<f32> = (0..H).map(|_| next_dir(&mut r)).collect();
        let d_out_bias = next_dir(&mut r);

        // Analytic directional derivative from accumulated grads.
        let mut analytic = d_out_bias * g.out_bias[b];
        for i in 0..H {
            analytic += d_ft_bias[i] * g.ft_bias[i];
            analytic += d_ft0[i] * g.ft[f0 * H + i];
            analytic += d_ft1[i] * g.ft[f1 * H + i];
        }
        for i in 0..L1IN * L2 {
            analytic += d_l1[i] * g.l1[i];
        }
        for i in 0..L2 {
            analytic += d_l1_bias[i] * g.l1_bias[i];
        }
        for i in 0..L2 * 2 * L3 {
            analytic += d_l2[i] * g.l2[i];
        }
        for i in 0..L3 {
            analytic += d_l2_bias[i] * g.l2_bias[i];
            analytic += d_out[i] * g.out_w[b * L3 + i];
        }
        analytic += d_psq[b] * (g.psq[f0 * OB + b] + g.psq[f1 * OB + b]);

        // Numeric directional derivative (central difference).
        let eps = 0.002f32;
        let apply = |m: &mut Model, s: f32| {
            for i in 0..H {
                m.ft_bias[i] += s * d_ft_bias[i];
                m.ft[f0 * H + i] += s * d_ft0[i];
                m.ft[f1 * H + i] += s * d_ft1[i];
            }
            for i in 0..L1IN * L2 {
                m.l1[i] += s * d_l1[i];
            }
            for i in 0..L2 {
                m.l1_bias[i] += s * d_l1_bias[i];
            }
            for i in 0..L2 * 2 * L3 {
                m.l2[i] += s * d_l2[i];
            }
            for i in 0..L3 {
                m.l2_bias[i] += s * d_l2_bias[i];
                m.out_w[b * L3 + i] += s * d_out[i];
            }
            m.out_bias[b] += s * d_out_bias;
            m.psq[f0 * OB + b] += s * d_psq[b];
            m.psq[f1 * OB + b] += s * d_psq[b];
        };
        apply(&mut model, eps);
        let lp = loss_only(&model, &row, lam);
        apply(&mut model, -2.0 * eps);
        let lm = loss_only(&model, &row, lam);
        apply(&mut model, eps);
        let numeric = (lp - lm) / (2.0 * eps);

        let tol = 0.15 * analytic.abs().max(numeric.abs()) + 1e-5;
        assert!(
            (analytic - numeric).abs() <= tol,
            "directional deriv mismatch: analytic {analytic} vs numeric {numeric} (tol {tol})"
        );
    }
}

pub fn train(args: &[String]) {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut out = PathBuf::from("rke5.bin");
    let mut epochs = 2usize;
    let mut batch = 4096usize;
    let mut lr0 = 1e-4f32;
    let mut lam = 0.9f32;
    let mut wd = 1e-4f32;
    let mut seed = 7u64;
    let mut limit = 0usize;
    let mut val_cap = 20000usize;
    let mut log_every = 100u64;
    let mut init_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut flag = |name: &str, i: &mut usize| -> Option<String> {
            if let Some(v) = a.strip_prefix(&format!("{name}=")) {
                Some(v.to_string())
            } else if a == name {
                *i += 1;
                args.get(*i).cloned()
            } else {
                None
            }
        };
        if let Some(v) = flag("--out", &mut i) {
            out = PathBuf::from(v);
        } else if let Some(v) = flag("--epochs", &mut i) {
            epochs = v.parse().unwrap_or(epochs);
        } else if let Some(v) = flag("--batch", &mut i) {
            batch = v.parse().unwrap_or(batch);
        } else if let Some(v) = flag("--lr", &mut i) {
            lr0 = v.parse().unwrap_or(lr0);
        } else if let Some(v) = flag("--lambda", &mut i) {
            lam = v.parse().unwrap_or(lam);
        } else if let Some(v) = flag("--wd", &mut i) {
            wd = v.parse().unwrap_or(wd);
        } else if let Some(v) = flag("--seed", &mut i) {
            seed = v.parse().unwrap_or(seed);
        } else if let Some(v) = flag("--limit", &mut i) {
            limit = v.parse().unwrap_or(limit);
        } else if let Some(v) = flag("--val", &mut i) {
            val_cap = v.parse().unwrap_or(val_cap);
        } else if let Some(v) = flag("--init", &mut i) {
            init_path = Some(PathBuf::from(v));
        } else if let Some(v) = flag("--log-every", &mut i) {
            log_every = v.parse().unwrap_or(log_every);
        } else if a.starts_with("--") {
            eprintln!("trainrke5: unknown flag {a}");
        } else {
            files.push(PathBuf::from(a));
        }
        i += 1;
    }
    if files.is_empty() {
        eprintln!("usage: rookchess trainrke5 <tsv...> --out <net.bin> [--epochs N] [--batch N] [--lr X] [--lambda X] [--limit N]");
        return;
    }

    let mut model = Model::new(seed);
    if let Some(path) = &init_path {
        let net = rke5::Network::load(path).unwrap_or_else(|e| panic!("--init {}: {e}", path.display()));
        let (ft, ft_bias, l1, l1_bias, l2, l2_bias, out_w, out_bias, psq) = net.dequantize();
        model.ft = ft;
        model.ft_bias = ft_bias;
        model.l1 = l1;
        model.l1_bias = l1_bias;
        model.l2 = l2;
        model.l2_bias = l2_bias;
        model.out_w = out_w;
        model.out_bias = out_bias;
        model.psq = psq;
        println!("warm-started from {}", path.display());
    }
    let mut grads = Grads::new();
    let mut adam = Adam::new();
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let mut val_rows: Vec<Row> = Vec::new();
    let t0 = Instant::now();
    let mut total_seen: u64 = 0;
    let mut steps: u64 = 0;
    let mut loss_acc = 0f32;
    let mut loss_n = 0f32;

    for epoch in 0..epochs {
        // With --limit the step count is known up front, so train_batch applies
        // a per-step cosine decay; without it, decay per epoch instead.
        let total_steps: u64 = if limit > 0 {
            epochs as u64 * (limit / batch.max(1)).max(1) as u64
        } else {
            0
        };
        let prog = epoch as f32 / epochs.max(1) as f32;
        let epoch_lr = if limit > 0 {
            lr0
        } else {
            lr0 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };
        let mut reader = EpochReader::new(files.clone());
        let mut buf: Vec<Row> = Vec::with_capacity(batch * 4);
        let mut seen_epoch: usize = 0;
        let mut counter: u64 = 0;
        loop {
            let Some(row) = reader.next_row() else { break };
            counter += 1;
            if limit > 0 && seen_epoch >= limit {
                break;
            }
            if epoch == 0 && val_cap > 0 && val_rows.len() < val_cap && counter % 97 == 0 {
                val_rows.push(row);
                continue;
            }
            seen_epoch += 1;
            buf.push(row);
            if buf.len() >= batch * 4 {
                for w in buf.chunks_mut(batch * 4) {
                    for j in (1..w.len()).rev() {
                        let k = rng.below(j + 1);
                        w.swap(j, k);
                    }
                }
                let mut off = 0;
                while off + batch <= buf.len() {
                    let chunk: Vec<Row> = buf[off..off + batch].to_vec();
                    train_batch(&mut model, &mut grads, &mut adam, &chunk, lam, wd, epoch_lr, total_steps, steps, &mut loss_acc, &mut loss_n, &mut steps, log_every, t0, &mut total_seen);
                    off += batch;
                }
                buf.drain(..off);
            }
        }
        // remainder
        for w in buf.chunks_mut(batch) {
            for j in (1..w.len()).rev() {
                let k = rng.below(j + 1);
                w.swap(j, k);
            }
        }
        let mut off = 0;
        while off + batch <= buf.len() {
            let chunk: Vec<Row> = buf[off..off + batch].to_vec();
            train_batch(&mut model, &mut grads, &mut adam, &chunk, lam, wd, epoch_lr, total_steps, steps, &mut loss_acc, &mut loss_n, &mut steps, log_every, t0, &mut total_seen);
            off += batch;
        }
        if off < buf.len() {
            let chunk: Vec<Row> = buf[off..].to_vec();
            train_batch(&mut model, &mut grads, &mut adam, &chunk, lam, wd, epoch_lr, total_steps, steps, &mut loss_acc, &mut loss_n, &mut steps, log_every, t0, &mut total_seen);
        }
        println!("epoch {epoch} done: {seen_epoch} rows, {} steps, {:.0} pos/s",
                 adam.step, total_seen as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        if !val_rows.is_empty() {
            let (vl, vm, vs, vs15) = evaluate(&model, &val_rows, lam);
            println!("  val ({} rows) loss {vl:.5} mae {vm:.1}cp sign {vs:.4} sign15 {vs15:.4}", val_rows.len());
        }
    }

    let net = rke5::quantize(
        &model.ft, &model.ft_bias, &model.l1, &model.l1_bias, &model.l2, &model.l2_bias,
        &model.out_w, &model.out_bias, &model.psq,
    )
    .unwrap_or_else(|e| panic!("quantize failed: {e}"));
    net.save(&out).unwrap_or_else(|e| panic!("save {} failed: {e}", out.display()));
    println!("exported {} ({:.1}m elapsed, {} steps)", out.display(), t0.elapsed().as_secs_f64() / 60.0, steps);
}

#[allow(clippy::too_many_arguments)]
fn train_batch(
    model: &mut Model,
    grads: &mut Grads,
    adam: &mut Adam,
    chunk: &[Row],
    lam: f32,
    wd: f32,
    epoch_lr: f32,
    total_steps: u64,
    _steps_before: u64,
    loss_acc: &mut f32,
    loss_n: &mut f32,
    steps: &mut u64,
    log_every: u64,
    t0: Instant,
    total_seen: &mut u64,
) {
    grads.clear();
    for row in chunk {
        let (loss, _) = backward(model, row, lam, grads);
        *loss_acc += loss;
        *loss_n += 1.0;
    }
    // Warmup: linear over the first 200 global steps. With a known total
    // step count (the --limit case) also apply cosine decay per step.
    let step_no = adam.step as f32;
    let warm = if step_no < 200.0 { (step_no + 1.0) / 200.0 } else { 1.0 };
    let decay = if total_steps > 0 {
        let t = (adam.step as f64 / total_steps as f64).min(1.0);
        (0.05f64 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())) as f32
    } else {
        1.0
    };
    let lr = epoch_lr * decay * warm;
    adam.apply(model, grads, lr, wd, chunk.len());
    *steps += 1;
    *total_seen += chunk.len() as u64;
    if log_every > 0 && *steps % log_every == 0 {
        let el = t0.elapsed().as_secs_f64();
        println!("step {} loss {:.5} lr {:.2e} {:.0} pos/s elapsed {:.1}m",
                 steps, *loss_acc / loss_n.max(1.0), lr, *total_seen as f64 / el.max(1e-9), el / 60.0);
        *loss_acc = 0.0;
        *loss_n = 0.0;
    }
}
