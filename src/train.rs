//! Trains the NNUE on a TSV of `fen`, Stockfish centipawns (white's view), and
//! the game result (1 white win, 0.5 draw, 0 black win).
//!
//! The target is a blend of the Stockfish win probability and the game result,
//! from the side to move. Run with `cargo run --profile train -- train positions.tsv`.
//!
//! What the trainer does beyond a plain dense fit:
//! * **Factorized inputs.** Every HalfKA row `(king bucket, piece, square)` also
//!   receives a shared `(piece, square)` row during training. Rare king buckets
//!   then inherit what the common ones learned. The two are summed when the net
//!   is exported, so inference is unchanged.
//! * **Game-disjoint validation.** Rows from one game are adjacent in the file
//!   and nearly identical, so the held-out set is chosen per game, not per row.
//! * **Sparse updates.** Only feature rows seen in a batch are merged and stepped.
//! * **Output buckets.** The final layer has one weight set per piece-count bucket.

use crate::nnue::{self, Feat, Network, FACT, H, INPUTS, L2, OB};
use chess::{Board, Color};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;
use std::thread;
use std::time::Instant;

const USAGE: &str = "\
rookchess train <positions.tsv> [more.tsv ...] [options]
  --out nnue.bin     weights written whenever validation loss improves
  --epochs 8
  --lr 0.001         peak learning rate (200-step warmup, cosine decay to 5%)
  --batch 4096
  --lambda 0.9       fraction of the target that comes from the Stockfish eval
  --wd 0.0001        AdamW weight decay
  --limit 0          read only this many rows from each source (0 = all)
  --keep-frac 1.0    keep only this fraction of rows (per-row hash)
  --target-mat 0.12  keep every material position; this sets its epoch share
  --target-draw 0.35 downsample draws to at most this epoch share
  --anchor-reps 1    repeat the first source this many times in each epoch
  --val-tol 0.003    max relative loss increase before a source is regressed
  --threads N
  --seed 1
  --no-factor        train without the shared (piece, square) features
rookchess evalnet <positions.tsv> <nnue.bin> [--lambda 0.9] [--limit 0]
  scores a saved net on the same game-disjoint validation split
Multiple files are merged by sampling: material positions (decisive, at least three
pawns imbalanced) are all kept, draws and balanced positions are downsampled to the
targets. Validation is game-disjoint within each source and reported per source.
The first source is the anchor: a net must not regress it, and it gets half the
weight when ranking checkpoints.";

struct Rng(u64);

impl Rng {
    fn next_u(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u() >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
    fn randn(&mut self) -> f32 {
        let mut s = -6.0;
        for _ in 0..12 { s += self.unit(); }
        s
    }
    fn shuffle<T>(&mut self, a: &mut [T]) {
        for i in (1..a.len()).rev() {
            let j = (self.next_u() >> 33) as usize % (i + 1);
            a.swap(i, j);
        }
    }
}

#[derive(Clone)]
struct Sample {
    fen: String,
    cp: i16,
    result: u8,
}

impl Sample {
    fn result_f(&self) -> f32 {
        match self.result { 0 => 0.0, 1 => 0.5, _ => 1.0 }
    }
}

struct Model {
    factor: bool,
    ft: Vec<f32>,
    shared: Vec<f32>,
    ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,      // OB * L2, bucket-major
    l2_bias: Vec<f32>, // OB
    m_ft: Vec<f32>,
    v_ft: Vec<f32>,
    m_shared: Vec<f32>,
    v_shared: Vec<f32>,
    m_ft_bias: Vec<f32>,
    v_ft_bias: Vec<f32>,
    m_l1: Vec<f32>,
    v_l1: Vec<f32>,
    m_l1_bias: Vec<f32>,
    v_l1_bias: Vec<f32>,
    m_l2: Vec<f32>,
    v_l2: Vec<f32>,
    m_l2_bias: Vec<f32>,
    v_l2_bias: Vec<f32>,
}

impl Model {
    fn new(seed: u64, factor: bool) -> Self {
        let mut rng = Rng(seed);
        let ft_std = (1.0f32 / 30.0).sqrt();
        // With the factorizer the shared rows carry the initial signal and the
        // per-bucket rows start at zero; without it the rows are initialised as before.
        let mut ft = vec![0f32; INPUTS * H];
        let mut shared = vec![0f32; FACT * H];
        if factor {
            for w in &mut shared { *w = rng.randn() * ft_std; }
        } else {
            for w in &mut ft { *w = rng.randn() * ft_std; }
        }
        let mut l1 = vec![0f32; 2 * H * L2];
        let l1_std = (2.0f32 / (2 * H) as f32).sqrt();
        for w in &mut l1 { *w = rng.randn() * l1_std; }
        let mut l2 = vec![0f32; OB * L2];
        let l2_std = (2.0f32 / L2 as f32).sqrt() * 0.1;
        for w in &mut l2 { *w = rng.randn() * l2_std; }
        let zeros = |n| vec![0f32; n];
        Self {
            factor,
            m_ft: zeros(ft.len()),
            v_ft: zeros(ft.len()),
            ft,
            m_shared: zeros(shared.len()),
            v_shared: zeros(shared.len()),
            shared,
            ft_bias: vec![0.1; H],
            m_ft_bias: zeros(H),
            v_ft_bias: zeros(H),
            m_l1: zeros(l1.len()),
            v_l1: zeros(l1.len()),
            l1,
            l1_bias: zeros(L2),
            m_l1_bias: zeros(L2),
            v_l1_bias: zeros(L2),
            m_l2: zeros(l2.len()),
            v_l2: zeros(l2.len()),
            l2,
            l2_bias: zeros(OB),
            m_l2_bias: zeros(OB),
            v_l2_bias: zeros(OB),
        }
    }

    /// Feature table as inference will see it: per-bucket rows plus the shared rows.
    fn folded_ft(&self) -> Vec<f32> {
        let mut out = self.ft.clone();
        if self.factor {
            for f in 0..INPUTS {
                let s = &self.shared[(f % FACT) * H..(f % FACT) * H + H];
                let row = &mut out[f * H..f * H + H];
                for k in 0..H { row[k] += s[k]; }
            }
        }
        out
    }

    fn quantize(&self) -> Network {
        let folded = self.folded_ft();
        let mx = folded.iter().fold(0f32, |m, w| m.max(w.abs()));
        if mx * nnue::QA as f32 > 30_000.0 {
            eprintln!("warning: a feature weight is large enough to clip when stored ({mx:.3})");
        }
        let mx1 = self.l1.iter().fold(0f32, |m, w| m.max(w.abs()));
        if mx1 * nnue::QB as f32 > 30_000.0 {
            eprintln!("warning: a hidden-layer weight is large enough to clip when stored ({mx1:.3})");
        }
        nnue::quantize(&folded, &self.ft_bias, &self.l1, &self.l1_bias, &self.l2, &self.l2_bias)
    }

    fn adam(&mut self, g: &Grad, lr: f32, step: u32, wd: f32) {
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);
        // Only rows that appeared in the batch are stepped (sparse Adam).
        for &f in &g.touched {
            let r = f as usize * H..f as usize * H + H;
            adam_slice(&mut self.ft[r.clone()], &mut self.m_ft[r.clone()], &mut self.v_ft[r.clone()], &g.ft[r], lr, bc1, bc2, wd);
        }
        if self.factor {
            adam_slice(&mut self.shared, &mut self.m_shared, &mut self.v_shared, &g.shared, lr, bc1, bc2, wd);
        }
        adam_slice(&mut self.ft_bias, &mut self.m_ft_bias, &mut self.v_ft_bias, &g.ft_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1, &mut self.m_l1, &mut self.v_l1, &g.l1, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1_bias, &mut self.m_l1_bias, &mut self.v_l1_bias, &g.l1_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l2, &mut self.m_l2, &mut self.v_l2, &g.l2, lr, bc1, bc2, wd);
        adam_slice(&mut self.l2_bias, &mut self.m_l2_bias, &mut self.v_l2_bias, &g.l2_bias, lr, bc1, bc2, wd);
    }
}

fn adam_slice(p: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], lr: f32, bc1: f32, bc2: f32, wd: f32) {
    for i in 0..p.len() {
        if g[i] == 0.0 && m[i] == 0.0 { continue; }
        m[i] = 0.9 * m[i] + 0.1 * g[i];
        v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * p[i]);
    }
}

struct Grad {
    ft: Vec<f32>,
    mark: Vec<bool>,
    touched: Vec<u32>,
    shared: Vec<f32>,
    ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: Vec<f32>,
    loss: f32,
    n: u32,
}

impl Grad {
    fn new() -> Self {
        Self {
            ft: vec![0f32; INPUTS * H],
            mark: vec![false; INPUTS],
            touched: Vec::new(),
            shared: vec![0f32; FACT * H],
            ft_bias: vec![0f32; H],
            l1: vec![0f32; 2 * H * L2],
            l1_bias: vec![0f32; L2],
            l2: vec![0f32; OB * L2],
            l2_bias: vec![0f32; OB],
            loss: 0.0,
            n: 0,
        }
    }
    #[inline]
    fn touch(&mut self, f: usize) {
        if !self.mark[f] {
            self.mark[f] = true;
            self.touched.push(f as u32);
        }
    }
    fn zero(&mut self) {
        for &f in &self.touched {
            self.ft[f as usize * H..f as usize * H + H].fill(0.0);
            self.mark[f as usize] = false;
        }
        self.touched.clear();
        self.shared.fill(0.0);
        self.ft_bias.fill(0.0);
        self.l1.fill(0.0);
        self.l1_bias.fill(0.0);
        self.l2.fill(0.0);
        self.l2_bias.fill(0.0);
        self.loss = 0.0;
        self.n = 0;
    }
    fn add(&mut self, o: &Grad) {
        for &f in &o.touched {
            self.touch(f as usize);
            let r = f as usize * H..f as usize * H + H;
            for (a, b) in self.ft[r.clone()].iter_mut().zip(&o.ft[r]) { *a += *b; }
        }
        for (a, b) in self.shared.iter_mut().zip(&o.shared) { *a += *b; }
        for (a, b) in self.ft_bias.iter_mut().zip(&o.ft_bias) { *a += *b; }
        for (a, b) in self.l1.iter_mut().zip(&o.l1) { *a += *b; }
        for (a, b) in self.l1_bias.iter_mut().zip(&o.l1_bias) { *a += *b; }
        for (a, b) in self.l2.iter_mut().zip(&o.l2) { *a += *b; }
        for (a, b) in self.l2_bias.iter_mut().zip(&o.l2_bias) { *a += *b; }
        self.loss += o.loss;
        self.n += o.n;
    }
    fn scale_params(&mut self, inv: f32) {
        for &f in &self.touched {
            for x in &mut self.ft[f as usize * H..f as usize * H + H] { *x *= inv; }
        }
        for x in &mut self.shared { *x *= inv; }
        for x in &mut self.ft_bias { *x *= inv; }
        for x in &mut self.l1 { *x *= inv; }
        for x in &mut self.l1_bias { *x *= inv; }
        for x in &mut self.l2 { *x *= inv; }
        for x in &mut self.l2_bias { *x *= inv; }
    }
}

fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn crelu(x: f32) -> f32 { x.clamp(0.0, 1.0) }

#[inline]
fn add_row(model: &Model, acc: &mut [f32; H], feat: usize) {
    let row = &model.ft[feat * H..feat * H + H];
    for k in 0..H { acc[k] += row[k]; }
    if model.factor {
        let s = &model.shared[(feat % FACT) * H..(feat % FACT) * H + H];
        for k in 0..H { acc[k] += s[k]; }
    }
}

/// Everything the backward pass needs from one forward pass.
struct Fwd {
    feat: Feat,
    acc_w: [f32; H],
    acc_b: [f32; H],
    h: [f32; 2 * H],
    a2: [f32; L2],
    h2: [f32; L2],
    z: f32,
    bucket: usize,
    stm_white: bool,
}

fn forward(model: &Model, board: &Board) -> Fwd {
    let feat = nnue::features(board);
    let mut acc_w = [0f32; H];
    let mut acc_b = [0f32; H];
    acc_w.copy_from_slice(&model.ft_bias);
    acc_b.copy_from_slice(&model.ft_bias);
    for t in 0..feat.nw as usize { add_row(model, &mut acc_w, feat.white[t] as usize); }
    for t in 0..feat.nb as usize { add_row(model, &mut acc_b, feat.black[t] as usize); }
    let stm_white = board.side_to_move() == Color::White;
    let (us, them) = if stm_white { (&acc_w, &acc_b) } else { (&acc_b, &acc_w) };

    let mut h = [0f32; 2 * H];
    for k in 0..H {
        h[k] = crelu(us[k]);
        h[H + k] = crelu(them[k]);
    }
    let mut a2 = [0f32; L2];
    a2.copy_from_slice(&model.l1_bias);
    for j in 0..(2 * H) {
        if h[j] == 0.0 { continue; }
        let row = &model.l1[j * L2..(j + 1) * L2];
        for n in 0..L2 { a2[n] += h[j] * row[n]; }
    }
    let mut h2 = [0f32; L2];
    for n in 0..L2 { h2[n] = crelu(a2[n]); }
    let bucket = nnue::out_bucket(board);
    let w2 = &model.l2[bucket * L2..(bucket + 1) * L2];
    let mut z = model.l2_bias[bucket];
    for n in 0..L2 { z += h2[n] * w2[n]; }
    Fwd { feat, acc_w, acc_b, h, a2, h2, z, bucket, stm_white }
}

/// Blended training target from the side to move's point of view.
fn target(cp: i16, result: f32, lambda: f32, stm_white: bool) -> f32 {
    let cp_stm = if stm_white { cp as f32 } else { -(cp as f32) };
    let res_stm = if stm_white { result } else { 1.0 - result };
    lambda * nnue::win_from_cp(cp_stm) + (1.0 - lambda) * res_stm
}

fn xent(p: f32, y: f32) -> f32 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln())
}

fn splat(g: &mut Grad, factor: bool, idx: &[u16], n: u8, d: &[f32; H]) {
    if d.iter().all(|x| *x == 0.0) { return; }
    for k in 0..H { g.ft_bias[k] += d[k]; }
    for t in 0..n as usize {
        let f = idx[t] as usize;
        g.touch(f);
        let row = &mut g.ft[f * H..f * H + H];
        for k in 0..H { row[k] += d[k]; }
        if factor {
            let s = &mut g.shared[(f % FACT) * H..(f % FACT) * H + H];
            for k in 0..H { s[k] += d[k]; }
        }
    }
}

/// One sample of cross-entropy against the blended target. Gradients are summed,
/// not averaged; the caller divides by the batch size.
fn backward(model: &Model, board: &Board, cp: i16, result: f32, lambda: f32, g: &mut Grad) {
    let f = forward(model, board);
    let (us, them) = if f.stm_white { (&f.acc_w, &f.acc_b) } else { (&f.acc_b, &f.acc_w) };
    let y = target(cp, result, lambda, f.stm_white);
    let p = sigmoid(f.z);
    let dz = p - y;
    g.loss += xent(p, y);
    g.n += 1;

    let w2 = &model.l2[f.bucket * L2..(f.bucket + 1) * L2];
    for n in 0..L2 {
        g.l2[f.bucket * L2 + n] += dz * f.h2[n];
    }
    g.l2_bias[f.bucket] += dz;

    let mut d_a2 = [0f32; L2];
    for n in 0..L2 {
        let live = f.a2[n] > 0.0 && f.a2[n] < 1.0;
        d_a2[n] = if live { dz * w2[n] } else { 0.0 };
        g.l1_bias[n] += d_a2[n];
    }
    let mut d_h = [0f32; 2 * H];
    for j in 0..(2 * H) {
        let hj = f.h[j];
        let row = &model.l1[j * L2..(j + 1) * L2];
        let grow = &mut g.l1[j * L2..(j + 1) * L2];
        for n in 0..L2 {
            d_h[j] += row[n] * d_a2[n];
            if hj != 0.0 { grow[n] += d_a2[n] * hj; }
        }
    }

    let mut d_white = [0f32; H];
    let mut d_black = [0f32; H];
    for k in 0..H {
        let dus = if us[k] > 0.0 && us[k] < 1.0 { d_h[k] } else { 0.0 };
        let dth = if them[k] > 0.0 && them[k] < 1.0 { d_h[H + k] } else { 0.0 };
        if f.stm_white {
            d_white[k] = dus;
            d_black[k] = dth;
        } else {
            d_black[k] = dus;
            d_white[k] = dth;
        }
    }
    splat(g, model.factor, &f.feat.white, f.feat.nw, &d_white);
    splat(g, model.factor, &f.feat.black, f.feat.nb, &d_black);
}

fn parse_result(s: &str) -> Option<u8> {
    match s.trim() {
        "0" | "0.0" => Some(0),
        "0.5" => Some(1),
        "1" | "1.0" => Some(2),
        _ => None,
    }
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Material balance in pawn units from White's point of view, read straight from
/// the FEN board field so counting rows does not build a `Board`.
fn material_white(fen: &str) -> i32 {
    let mut s = 0i32;
    for ch in fen.bytes() {
        if ch == b' ' { break; }
        let v = match ch.to_ascii_lowercase() {
            b'p' => 1,
            b'n' | b'b' => 3,
            b'r' => 5,
            b'q' => 9,
            _ => 0,
        };
        if v != 0 {
            if ch.is_ascii_uppercase() { s += v } else { s -= v }
        }
    }
    s
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cat { Material, Draw, Normal }

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct CatCounts { mat: u64, draw: u64, norm: u64 }

impl CatCounts {
    fn bump(&mut self, c: Cat) {
        match c {
            Cat::Material => self.mat += 1,
            Cat::Draw => self.draw += 1,
            Cat::Normal => self.norm += 1,
        }
    }
    fn total(&self) -> u64 { self.mat + self.draw + self.norm }
}

/// A drawn game is `Draw`; otherwise `Material` when the board is at least three
/// pawns imbalanced, else `Normal`. Keeping the groups disjoint is what lets the
/// draw cap and the material floor both be enforced.
fn category(fen: &str, result: u8) -> Cat {
    if result == 1 {
        Cat::Draw
    } else if material_white(fen).abs() >= 3 {
        Cat::Material
    } else {
        Cat::Normal
    }
}

/// First pass: count rows per category so the sampler can be planned before any
/// sample strings are held in memory.
fn count_categories(path: &Path, limit: usize) -> CatCounts {
    let f = File::open(path).unwrap_or_else(|e| die(&format!("cannot open {}: {e}", path.display())));
    let mut counts = CatCounts::default();
    let mut seen = 0usize;
    for line in BufReader::with_capacity(1 << 20, f).lines() {
        let Ok(line) = line else { break };
        if limit != 0 && seen >= limit { break; }
        seen += 1;
        let line = line.trim_end_matches(['\r', ' ']);
        if line.is_empty() { continue; }
        let mut parts = line.split('\t');
        let (Some(fen), Some(cp_s), Some(result)) = (parts.next(), parts.next(), parts.next()) else { continue };
        if cp_s.trim().parse::<f32>().is_err() || !fen.contains('/') { continue; }
        let Some(result) = parse_result(result) else { continue };
        counts.bump(category(fen, result));
    }
    counts
}

#[derive(Clone, Copy)]
struct Sampling { p_mat: f64, p_draw: f64, p_norm: f64 }

impl Sampling {
    fn keep_all() -> Self { Self { p_mat: 1.0, p_draw: 1.0, p_norm: 1.0 } }
    fn prob(&self, c: Cat) -> f64 {
        match c { Cat::Material => self.p_mat, Cat::Draw => self.p_draw, Cat::Normal => self.p_norm }
    }
}

/// Keep every material position (rare and the signal the net must learn) and
/// downsample draws and balanced positions so material is `target_mat` of an
/// epoch and draws at most `target_draw`. Returns keep probabilities.
fn plan_sampling(total: CatCounts, target_mat: f64, target_draw: f64, keep_frac: f64) -> Sampling {
    let (m, d, n) = (total.mat as f64, total.draw as f64, total.norm as f64);
    if m <= 0.0 {
        return Sampling { p_mat: keep_frac, p_draw: keep_frac, p_norm: keep_frac };
    }
    // Keeping all material fixes the epoch size at m / target_mat.
    let epoch = m / target_mat.max(1e-6);
    let draw_keep = (target_draw * epoch).min(d).max(0.0);
    let p_draw = if d > 0.0 { draw_keep / d } else { 0.0 };
    let norm_keep = (epoch - m - draw_keep).max(0.0).min(n);
    let p_norm = if n > 0.0 { norm_keep / n } else { 0.0 };
    Sampling {
        p_mat: keep_frac,
        p_draw: (p_draw * keep_frac).min(keep_frac),
        p_norm: (p_norm * keep_frac).min(keep_frac),
    }
}

fn source_name(path: &str) -> String {
    Path::new(path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string())
}

/// Second pass: stream every source, apply the sampling probabilities, and split
/// whole games into a game-disjoint validation set per source. A drop in the move
/// number or a change of result starts a new game.
fn load_mixed(sources: &[String], limit: usize, sampling: &Sampling, anchor_reps: usize)
    -> (Vec<Sample>, Vec<(String, Vec<Sample>)>, CatCounts, usize)
{
    let mut train = Vec::new();
    let mut val_sets = Vec::new();
    let mut kept = CatCounts::default();
    let mut skipped = 0usize;
    for (si, path) in sources.iter().enumerate() {
        let f = File::open(path).unwrap_or_else(|e| die(&format!("cannot open {path}: {e}")));
        let salt = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(si as u64 + 1);
        let mut val = Vec::new();
        let mut seen = 0usize;
        let (mut game, mut prev_move, mut prev_result) = (0u64, 0u32, 255u8);
        for line in BufReader::with_capacity(1 << 20, f).lines() {
            let Ok(line) = line else { break };
            let line = line.trim_end_matches(['\r', ' ']);
            if line.is_empty() { continue; }
            if limit != 0 && seen >= limit { break; }
            seen += 1;
            let mut parts = line.split('\t');
            let (Some(fen), Some(cp_s), Some(result)) = (parts.next(), parts.next(), parts.next()) else { skipped += 1; continue };
            let Some(cp) = cp_s.trim().parse::<f32>().ok() else { skipped += 1; continue };
            let Some(result) = parse_result(result) else { skipped += 1; continue };
            if !fen.contains('/') { skipped += 1; continue; }
            let mv = fen.rsplit(' ').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(0);
            if mv < prev_move || result != prev_result { game += 1; }
            prev_move = mv;
            prev_result = result;
            let cat = category(fen, result);
            let p = sampling.prob(cat);
            if p < 1.0 {
                let h = mix64(game.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seen as u64 ^ salt);
                let u = (h >> 11) as f64 / (1u64 << 53) as f64;
                if u >= p { skipped += 1; continue; }
            }
            let sample = Sample {
                fen: fen.to_string(),
                cp: cp.round().clamp(-1500.0, 1500.0) as i16,
                result,
            };
            let reps = if si == 0 { anchor_reps.max(1) } else { 1 };
            if mix64(game ^ salt ^ 0xC0FF_EE00) % 20 == 0 {
                // Validation keeps one copy even when the anchor is repeated.
                val.push(sample);
                kept.bump(cat);
            } else {
                for _ in 0..reps {
                    kept.bump(cat);
                    train.push(sample.clone());
                }
            }
        }
        val_sets.push((source_name(path), val));
    }
    (train, val_sets, kept, skipped)
}

struct Score {
    mae: f64,
    sign: f64,
    loss: f64,
}

/// Mean absolute centipawn error, sign agreement (positions at least 15cp from
/// equal), and the same cross-entropy the trainer minimises.
fn validate(net: &Network, data: &[Sample], lambda: f32) -> Score {
    let (mut err, mut n, mut sign_hit, mut sign_n, mut loss) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for s in data {
        let Ok(b) = Board::from_str(&s.fen) else { continue };
        let pred = net.cp_white(&net.refresh(&b), b.side_to_move(), nnue::out_bucket(&b));
        err += (pred - s.cp as i32).abs() as f64;
        n += 1.0;
        if s.cp.abs() >= 15 {
            sign_n += 1.0;
            if pred.signum() == (s.cp as i32).signum() { sign_hit += 1.0; }
        }
        let white = b.side_to_move() == Color::White;
        let pred_stm = if white { pred } else { -pred } as f32;
        loss += xent(nnue::win_from_cp(pred_stm), target(s.cp, s.result_f(), lambda, white)) as f64;
    }
    if n == 0.0 { return Score { mae: f64::MAX, sign: 0.0, loss: f64::MAX }; }
    Score { mae: err / n, sign: if sign_n == 0.0 { 0.0 } else { sign_hit / sign_n }, loss: loss / n }
}

/// A candidate may not lose more than `tol` (relative) on any source compared
/// with the best accepted net for that source. This is what stops a gain on one
/// data set from cancelling a regression on another, which is exactly how the
/// oversized mixed net looked good on average and still played worse.
fn pareto_ok(losses: &[Option<f64>], best: &[f64], tol: f64) -> bool {
    losses.iter().zip(best).all(|(loss, best)| match loss {
        Some(loss) => *best == f64::MAX || *loss <= *best * (1.0 + tol),
        None => true,
    })
}

/// Rank accepted nets by putting half the weight on the anchor (the first
/// source, normally the engine's own self-play) and half on the mean of the
/// other sources. A source without held-out rows is ignored.
fn selection_score(losses: &[Option<f64>], anchor: usize) -> f64 {
    let anchor = if losses.get(anchor).map_or(false, |l| l.is_some()) {
        anchor
    } else {
        match losses.iter().position(|l| l.is_some()) {
            Some(i) => i,
            None => return f64::MAX,
        }
    };
    let a = losses[anchor].unwrap();
    let (mut sum, mut n) = (0.0, 0usize);
    for (i, loss) in losses.iter().enumerate() {
        if i != anchor {
            if let Some(loss) = loss {
                sum += *loss;
                n += 1;
            }
        }
    }
    if n == 0 { a } else { 0.5 * a + 0.5 * sum / n as f64 }
}

/// Material probes: realistic 31-piece positions with castling rights cleared, so
/// removing a rook is still a legal FEN. `expect`/`min_abs` are the shipped H=128
/// net's values; a net that has not learned material lands far below them.
struct Probe { name: &'static str, fen: &'static str, expect: i32, min_abs: i32 }

const PROBES: &[Probe] = &[
    Probe { name: "Q+",  fen: "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", expect: 620,  min_abs: 340 },
    Probe { name: "Q-",  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w - - 0 1", expect: -610, min_abs: 340 },
    Probe { name: "R+",  fen: "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", expect: 470,  min_abs: 260 },
    Probe { name: "R-",  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w - - 0 1", expect: -400, min_abs: 220 },
    Probe { name: "B+",  fen: "rn1qkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", expect: 490,  min_abs: 260 },
    Probe { name: "B-",  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RN1QKBNR w - - 0 1", expect: -410, min_abs: 220 },
    Probe { name: "N+",  fen: "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", expect: 400,  min_abs: 210 },
    Probe { name: "N-",  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w - - 0 1", expect: -320, min_abs: 170 },
    Probe { name: "P3+", fen: "rnbqkbnr/pp3ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", expect: 350,  min_abs: 150 },
    Probe { name: "P3-", fen: "rnbqkbnr/pppppppp/8/8/8/8/PPP2PPP/RNBQKBNR w - - 0 1", expect: -150, min_abs: 70 },
];

/// Evaluate the probes and report the worst deviation from the shipped net's
/// values plus how many are too weak or the wrong sign.
fn probe_report(net: &Network) -> (i32, usize) {
    let mut worst = 0i32;
    let mut weak = 0usize;
    let mut line = String::from("  probe:");
    for p in PROBES {
        let Ok(b) = Board::from_str(p.fen) else { continue };
        let pred = net.cp_white(&net.refresh(&b), b.side_to_move(), nnue::out_bucket(&b));
        worst = worst.max((pred - p.expect).abs());
        if pred.signum() != p.expect.signum() || pred.abs() < p.min_abs { weak += 1; }
        line.push_str(&format!(" {} {:+}", p.name, pred));
    }
    eprintln!("{line}   worst dev {worst}cp, {weak} weak");
    (worst, weak)
}

struct Opt {
    paths: Vec<String>,
    out: String,
    epochs: usize,
    lr: f32,
    batch: usize,
    lambda: f32,
    wd: f32,
    limit: usize,
    threads: usize,
    seed: u64,
    factor: bool,
    keep_frac: f64,
    target_mat: f64,
    target_draw: f64,
    anchor_reps: usize,
    val_tol: f64,
}

fn die(msg: &str) -> ! {
    eprintln!("train: {msg}");
    std::process::exit(1);
}

fn flag<T: std::str::FromStr>(args: &[String], i: &mut usize, name: &str) -> T {
    *i += 1;
    let Some(v) = args.get(*i) else { die(&format!("{name} needs a value")) };
    v.parse().unwrap_or_else(|_| die(&format!("{name} has a bad value")))
}

fn parse_args(args: &[String]) -> Opt {
    let mut opt = Opt {
        paths: Vec::new(),
        out: "nnue.bin".into(),
        epochs: 8,
        lr: 1e-3,
        batch: 4096,
        lambda: 0.9,
        wd: 1e-4,
        limit: 0,
        threads: thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8),
        seed: 1,
        factor: true,
        keep_frac: 1.0,
        target_mat: 0.12,
        target_draw: 0.35,
        anchor_reps: 1,
        val_tol: 0.003,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { eprintln!("{USAGE}"); std::process::exit(0); }
            "--out" => opt.out = flag(args, &mut i, "--out"),
            "--epochs" => opt.epochs = flag(args, &mut i, "--epochs"),
            "--lr" => opt.lr = flag(args, &mut i, "--lr"),
            "--batch" => opt.batch = flag(args, &mut i, "--batch"),
            "--lambda" => opt.lambda = flag(args, &mut i, "--lambda"),
            "--wd" => opt.wd = flag(args, &mut i, "--wd"),
            "--limit" => opt.limit = flag(args, &mut i, "--limit"),
            "--threads" => opt.threads = flag(args, &mut i, "--threads"),
            "--seed" => opt.seed = flag(args, &mut i, "--seed"),
            "--keep-frac" => opt.keep_frac = flag(args, &mut i, "--keep-frac"),
            "--target-mat" => opt.target_mat = flag(args, &mut i, "--target-mat"),
            "--target-draw" => opt.target_draw = flag(args, &mut i, "--target-draw"),
            "--anchor-reps" => opt.anchor_reps = flag(args, &mut i, "--anchor-reps"),
            "--val-tol" => opt.val_tol = flag(args, &mut i, "--val-tol"),
            "--no-factor" => opt.factor = false,
            s if s.starts_with('-') => die(&format!("unknown option {s}")),
            s => opt.paths.push(s.to_string()),
        }
        i += 1;
    }
    if opt.paths.is_empty() { eprintln!("{USAGE}"); die("missing positions file"); }
    if opt.epochs == 0 || opt.batch == 0 || opt.threads == 0 { die("epochs, batch and threads must be at least 1"); }
    if !(0.0..=1.0).contains(&opt.lambda) { die("lambda must be between 0 and 1"); }
    if !(0.0..=1.0).contains(&opt.keep_frac) || opt.keep_frac <= 0.0 { die("keep-frac must be in (0, 1]"); }
    if opt.target_mat <= 0.0 || opt.target_mat > 1.0 { die("target-mat must be in (0, 1]"); }
    if !(0.0..=1.0).contains(&opt.target_draw) { die("target-draw must be between 0 and 1"); }
    if opt.target_mat + opt.target_draw > 0.98 { die("target-mat + target-draw leaves no room for normal positions"); }
    if !(1..=8).contains(&opt.anchor_reps) { die("anchor-reps must be between 1 and 8"); }
    if !(0.0..=0.1).contains(&opt.val_tol) { die("val-tol must be between 0 and 0.1"); }
    opt
}

fn consume_batch(model: &mut Model, grads: &mut [Grad], samples: &[Sample], lambda: f32, lr: f32, step: u32, wd: f32) -> f32 {
    for g in grads.iter_mut() { g.zero(); }
    let nthreads = grads.len().min(samples.len()).max(1);
    let chunk = (samples.len() + nthreads - 1) / nthreads;
    thread::scope(|scope| {
        for (g, slice) in grads.iter_mut().zip(samples.chunks(chunk)) {
            let model = &*model;
            scope.spawn(move || {
                for s in slice {
                    let Ok(board) = Board::from_str(&s.fen) else { continue };
                    backward(model, &board, s.cp, s.result_f(), lambda, g);
                }
            });
        }
    });
    let (g0, rest) = grads.split_first_mut().unwrap();
    for g in rest { g0.add(g); }
    if g0.n == 0 { return 0.0; }
    let loss = g0.loss / g0.n as f32;
    g0.scale_params(1.0 / g0.n as f32);
    model.adam(g0, lr, step, wd);
    loss
}

/// Linear warmup, then cosine decay to 5% of the peak.
fn lr_at(peak: f32, step: u32, total: u32) -> f32 {
    const WARM: u32 = 200;
    if step <= WARM { return peak * step.max(1) as f32 / WARM as f32; }
    let t = ((step - WARM) as f32 / (total.saturating_sub(WARM)).max(1) as f32).min(1.0);
    peak * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos()))
}

pub fn train(args: &[String]) {
    if args.is_empty() { eprintln!("{USAGE}"); die("missing positions file"); }
    if cfg!(debug_assertions) {
        eprintln!("warning: this is a debug build. Training will be very slow; use --profile train or --release.");
    }
    let opt = parse_args(args);
    eprintln!(
        "HalfKA NNUE  inputs {INPUTS}  hidden {H}  l2 {L2}  out buckets {OB}  factorizer {}  lambda {}  threads {}",
        if opt.factor { "on" } else { "off" }, opt.lambda, opt.threads
    );
    let t0 = Instant::now();
    // Pass 1: count categories so material can be kept and draws capped.
    // Weight the counts by how often each source will be repeated, otherwise a
    // repeated anchor also repeats its material bias and breaks the target mix.
    let mut weighted = CatCounts::default();
    for (i, path) in opt.paths.iter().enumerate() {
        let c = count_categories(Path::new(path), opt.limit);
        let reps = if i == 0 { opt.anchor_reps } else { 1 } as u64;
        weighted.mat += c.mat * reps;
        weighted.draw += c.draw * reps;
        weighted.norm += c.norm * reps;
        let n = c.total().max(1) as f64;
        eprintln!(
            "source {:<24} {:>10} rows  material {:>5.1}%  draw {:>5.1}%  normal {:>5.1}%",
            source_name(path), c.total(),
            100.0 * c.mat as f64 / n, 100.0 * c.draw as f64 / n, 100.0 * c.norm as f64 / n
        );
    }
    let sampling = plan_sampling(weighted, opt.target_mat, opt.target_draw, opt.keep_frac);
    eprintln!(
        "sampling keep: material {:.1}%  draw {:.1}%  normal {:.1}%  (targets mat {:.1}% draw {:.1}%)",
        100.0 * sampling.p_mat, 100.0 * sampling.p_draw, 100.0 * sampling.p_norm,
        100.0 * opt.target_mat, 100.0 * opt.target_draw
    );
    // Pass 2: stream, sample, and split whole games into validation per source.
    let (mut train, val_sets, kept, skipped) = load_mixed(&opt.paths, opt.limit, &sampling, opt.anchor_reps);
    let kn = kept.total().max(1) as f64;
    eprintln!(
        "loaded {} train, {} val, {} skipped in {:.1}s  epoch mix: material {:.1}% draw {:.1}% normal {:.1}%",
        train.len(), val_sets.iter().map(|(_, v)| v.len()).sum::<usize>(), skipped,
        t0.elapsed().as_secs_f32(), 100.0 * kept.mat as f64 / kn,
        100.0 * kept.draw as f64 / kn, 100.0 * kept.norm as f64 / kn
    );
    if train.is_empty() { die("no usable rows"); }
    let mut model = Model::new(opt.seed, opt.factor);
    let mut grads: Vec<Grad> = (0..opt.threads).map(|_| Grad::new()).collect();
    let mut rng = Rng(opt.seed ^ 0xA5A5_A5A5_1234_5678);
    // Best accepted loss for each source, plus a fallback for the case where no
    // net learns material within the available epochs.
    let mut best_src = vec![f64::MAX; val_sets.len()];
    let mut best_good = f64::MAX;
    let mut best_fallback = f64::MAX;
    let mut saved_good = false;
    let mut step = 0u32;
    let steps_per_epoch = ((train.len() + opt.batch - 1) / opt.batch) as u32;
    let total_steps = steps_per_epoch * opt.epochs as u32;
    for epoch in 1..=opt.epochs {
        rng.shuffle(&mut train);
        let epoch_t = Instant::now();
        let mut loss_sum = 0.0;
        let mut loss_n = 0usize;
        let mut done = 0usize;
        let mut lr = opt.lr;
        while done < train.len() {
            let end = (done + opt.batch).min(train.len());
            step += 1;
            lr = lr_at(opt.lr, step, total_steps);
            let loss = consume_batch(&mut model, &mut grads, &train[done..end], opt.lambda, lr, step, opt.wd);
            loss_sum += loss;
            loss_n += 1;
            done = end;
            if loss_n % 50 == 0 || done == train.len() {
                let rate = done as f32 / epoch_t.elapsed().as_secs_f32().max(0.001);
                eprintln!(
                    "epoch {epoch}/{}  {done}/{}  loss {:.4}  {:.0} pos/s  lr {lr:.5}",
                    opt.epochs, train.len(), loss_sum / loss_n as f32, rate
                );
            }
        }
        let net = model.quantize();
        let (_, weak) = probe_report(&net);

        // Validation is game-disjoint within each source. Report both sources
        // separately so a mixed average cannot hide a regression on one source.
        let mut src_losses: Vec<Option<f64>> = vec![None; val_sets.len()];
        let mut vloss = 0.0f64;
        let mut vmae = 0.0f64;
        let mut vsign = 0.0f64;
        let mut vrows = 0usize;
        for (i, (name, vs)) in val_sets.iter().enumerate() {
            // Score the whole held-out set. The old first-50k slice depended on
            // file order, so a net could look better only because the earliest
            // held-out games happened to be easier.
            let n = vs.len();
            if n == 0 {
                eprintln!("  val[{}]  no held-out rows", name);
                continue;
            }
            let sc = validate(&net, &vs[..n], opt.lambda);
            eprintln!(
                "  val[{:<22}] loss {:.4}  mae {:.1} cp  sign {:.1}%  ({} rows)",
                name, sc.loss, sc.mae, sc.sign * 100.0, n
            );
            src_losses[i] = Some(sc.loss);
            vloss += sc.loss * n as f64;
            vmae += sc.mae * n as f64;
            vsign += sc.sign * n as f64;
            vrows += n;
        }
        if vrows == 0 {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("epoch {epoch} wrote {} (no validation split)", opt.out);
            continue;
        }
        let sc = Score {
            loss: vloss / vrows as f64,
            mae: vmae / vrows as f64,
            sign: vsign / vrows as f64,
        };
        let sel = selection_score(&src_losses, 0);
        let probe_ok = weak == 0;
        let no_regression = pareto_ok(&src_losses, &best_src, opt.val_tol);
        eprintln!(
            "epoch {epoch}  train loss {:.4}  val loss {:.4}  mae {:.1} cp  sign {:.1}%  ({} held-out rows, lr {lr:.5})  probe weak {weak}  score {sel:.4}",
            loss_sum / loss_n.max(1) as f32, sc.loss, sc.mae, sc.sign * 100.0, vrows
        );
        // A net is promoted only when it learns material and does not regress
        // any source. Probe-failing nets are kept as a fallback only until the
        // first net that passes both gates appears.
        if probe_ok && no_regression {
            if !saved_good || sel < best_good {
                net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
                best_good = sel;
                saved_good = true;
                for (i, loss) in src_losses.iter().enumerate() {
                    if let Some(loss) = loss {
                        best_src[i] = best_src[i].min(*loss);
                    }
                }
                eprintln!(
                    "wrote {}  (probe ok, no source regressed, score {best_good:.4}, mae {:.1} cp)",
                    opt.out, sc.mae
                );
            }
        } else if !saved_good && sel < best_fallback {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            best_fallback = sel;
            let why = if !probe_ok {
                format!("probes weak {weak}")
            } else {
                "a source regressed".to_string()
            };
            eprintln!("wrote {}  (fallback: {why}, score {sel:.4})", opt.out);
        }
    }
    if saved_good {
        eprintln!("done in {:.1} min. best multi-source score {best_good:.4}. weights in {}", t0.elapsed().as_secs_f32() / 60.0, opt.out);
    } else {
        eprintln!(
            "warning: no net passed the material probes; kept best fallback (score {best_fallback:.4}) in {}",
            opt.out
        );
    }
}

/// `evalnet <positions.tsv> <nnue.bin>`: validation metrics for a saved net.
pub fn evalnet(args: &[String]) {
    let mut path = None;
    let mut net_path = None;
    let (mut lambda, mut limit) = (0.9f32, 0usize);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lambda" => lambda = flag(args, &mut i, "--lambda"),
            "--limit" => limit = flag(args, &mut i, "--limit"),
            s if s.starts_with('-') => die(&format!("unknown option {s}")),
            s if path.is_none() => path = Some(s.to_string()),
            s if net_path.is_none() => net_path = Some(s.to_string()),
            _ => die("expected <positions.tsv> <nnue.bin>"),
        }
        i += 1;
    }
    let (Some(path), Some(net_path)) = (path, net_path) else { eprintln!("{USAGE}"); die("expected <positions.tsv> <nnue.bin>") };
    let net = Network::load(Path::new(&net_path)).unwrap_or_else(|e| die(&e));
    probe_report(&net);
    let (_, val_sets, _, _) = load_mixed(&[path.clone()], limit, &Sampling::keep_all(), 1);
    let val: Vec<Sample> = val_sets.into_iter().flat_map(|(_, v)| v).collect();
    let n = val.len();
    let sc = validate(&net, &val[..n], lambda);
    println!("{} held-out positions: val loss {:.4}  mae {:.1} cp  sign {:.1}%", n, sc.loss, sc.mae, sc.sign * 100.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::MoveGen;

    #[test]
    fn one_position_loss_drops() {
        for factor in [true, false] {
            let mut model = Model::new(7, factor);
            let board = Board::default();
            let mut g = Grad::new();
            backward(&model, &board, 400, 1.0, 1.0, &mut g);
            let loss0 = g.loss;
            for step in 1..=40u32 {
                g.zero();
                backward(&model, &board, 400, 1.0, 1.0, &mut g);
                g.scale_params(1.0);
                model.adam(&g, 0.05, step, 0.0);
            }
            g.zero();
            backward(&model, &board, 400, 1.0, 1.0, &mut g);
            assert!(g.loss < loss0 * 0.5, "factor {factor}: loss {} did not fall from {loss0}", g.loss);
        }
    }

    /// Positions reached by a short deterministic walk from a few starting points.
    fn sample_boards() -> Vec<Board> {
        let mut out = Vec::new();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1",
        ] {
            let mut b = Board::from_str(fen).unwrap();
            out.push(b);
            for ply in 0..14 {
                let moves: Vec<_> = MoveGen::new_legal(&b).collect();
                if moves.is_empty() { break; }
                b = b.make_move_new(moves[(ply * 7 + 3) % moves.len()]);
                out.push(b);
            }
        }
        out
    }

    /// The float network the trainer optimises and the integer network the engine
    /// run must agree, factorizer and output buckets included. Weights are snapped
    /// to the integer grid first, so what remains is only the rounding of the hidden
    /// layer (a few cp); a wiring mistake would show up as tens of cp.
    #[test]
    fn float_model_matches_quantized_net() {
        let snap = |v: &mut Vec<f32>, scale: f32| for x in v.iter_mut() { *x = (*x * scale).round() / scale; };
        let mut model = Model::new(3, true);
        let mut rng = Rng(99);
        for w in &mut model.ft { *w = rng.randn() * 0.05; }
        for w in &mut model.l2 { *w *= 4.0; }
        for b in &mut model.l2_bias { *b = rng.randn() * 0.3; }
        for b in &mut model.l1_bias { *b = rng.randn() * 0.2; }
        snap(&mut model.ft, nnue::QA as f32);
        snap(&mut model.shared, nnue::QA as f32);
        snap(&mut model.ft_bias, nnue::QA as f32);
        snap(&mut model.l1, nnue::QB as f32);
        snap(&mut model.l1_bias, nnue::QB as f32);
        snap(&mut model.l2, nnue::L2_SCALE as f32);
        snap(&mut model.l2_bias, (nnue::QB * nnue::L2_SCALE) as f32);
        let net = model.quantize();
        let mut worst = 0;
        let mut spread = 0;
        for b in sample_boards() {
            let z = forward(&model, &b).z;
            let stm_cp = (nnue::cp_from_logit(z).round() as i32).clamp(-nnue::CP_CLAMP, nnue::CP_CLAMP);
            let want = if b.side_to_move() == Color::White { stm_cp } else { -stm_cp };
            let got = net.cp_white(&net.refresh(&b), b.side_to_move(), nnue::out_bucket(&b));
            worst = worst.max((want - got).abs());
            spread = spread.max(want.abs());
        }
        assert!(spread >= 30, "test net is too flat to mean anything ({spread}cp)");
        assert!(worst <= 8, "float and quantized evals differ by {worst}cp");
        eprintln!("float vs quantized: worst {worst}cp over {} positions, eval spread {spread}cp", sample_boards().len());
    }

    #[test]
    fn grad_zero_leaves_nothing_behind() {
        let model = Model::new(5, true);
        let mut g = Grad::new();
        for b in sample_boards().iter().take(8) {
            backward(&model, b, 120, 0.5, 0.9, &mut g);
        }
        assert!(!g.touched.is_empty());
        g.zero();
        assert!(g.ft.iter().all(|x| *x == 0.0));
        assert!(g.mark.iter().all(|m| !*m));
    }

    #[test]
    fn material_balance_reads_the_board_field() {
        assert_eq!(material_white("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), 0);
        assert_eq!(material_white("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"), 9);
        assert_eq!(material_white("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w - - 0 1"), -9);
        assert_eq!(material_white("rnbqkbnr/pp3ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"), 3);
        assert_eq!(material_white("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1"), 1);
    }

    #[test]
    fn category_prefers_draw_then_material() {
        // A draw stays a draw even when the board is imbalanced (insufficient
        // mating material), because the draw cap must be enforceable.
        assert!(matches!(category("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 1), Cat::Draw));
        // A decisive balanced game is normal, one pawn or two pawns is too.
        assert!(matches!(category("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 0), Cat::Normal));
        assert!(matches!(category("rnbqkbnr/pppppppp/8/8/8/8/PPP1PPPP/RNBQKBNR w - - 0 1", 2), Cat::Normal));
        // Three pawns or a piece is material.
        assert!(matches!(category("rnbqkbnr/pp3ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 0), Cat::Material));
        assert!(matches!(category("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 2), Cat::Material));
    }

    #[test]
    fn sampling_plan_hits_the_requested_mix() {
        let total = CatCounts { mat: 1_000, draw: 10_000, norm: 20_000 };
        let s = plan_sampling(total, 0.12, 0.35, 1.0);
        // Keeping all material makes an epoch 1000/0.12 rows.
        assert!((s.p_mat - 1.0).abs() < 1e-12);
        assert!((s.p_draw - 0.35 * (1000.0 / 0.12) / 10_000.0).abs() < 1e-12);
        assert!((s.p_norm - (1000.0 / 0.12 - 1000.0 - 0.35 * (1000.0 / 0.12)) / 20_000.0).abs() < 1e-12);
        let kept = [
            s.p_mat * total.mat as f64,
            s.p_draw * total.draw as f64,
            s.p_norm * total.norm as f64,
        ];
        let all: f64 = kept.iter().sum();
        assert!((kept[0] / all - 0.12).abs() < 1e-9, "material share {:.4}", kept[0] / all);
        assert!((kept[1] / all - 0.35).abs() < 1e-9, "draw share {:.4}", kept[1] / all);
        assert!((kept[2] / all - 0.53).abs() < 1e-9, "normal share {:.4}", kept[2] / all);
    }

    #[test]
    fn sampling_handles_missing_categories() {
        let only_normal = plan_sampling(CatCounts { mat: 0, draw: 0, norm: 50 }, 0.12, 0.35, 0.5);
        assert!((only_normal.p_norm - 0.5).abs() < 1e-12);
        // Draws alone are capped, and a missing normal pool simply leaves the
        // epoch smaller instead of inventing rows.
        let no_normal = plan_sampling(CatCounts { mat: 100, draw: 10_000, norm: 0 }, 0.12, 0.35, 1.0);
        assert!((no_normal.p_draw - (0.35 * 100.0 / 0.12 / 10_000.0)).abs() < 1e-12);
        assert_eq!(no_normal.p_norm, 0.0);
    }

    #[test]
    fn streamed_sampling_approximates_the_plan() {
        let dir = std::env::temp_dir().join(format!("rook_sample_test_{}.tsv", std::process::id()));
        let normal = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {}";
        let material = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 {}";
        let mut text = String::new();
        let mut push_game = |fen: &str, result: &str, rows: usize| {
            for mv in 1..=rows {
                text.push_str(&format!("{}\t0\t{}\n", fen.replace("{}", &mv.to_string()), result));
            }
        };
        for _ in 0..500 { push_game(material, "1.0", 2); }
        for _ in 0..5_000 { push_game(normal, "0.5", 2); }
        for _ in 0..10_000 { push_game(normal, "0.0", 2); }
        std::fs::write(&dir, text).unwrap();
        let total = count_categories(&dir, 0);
        let plan = plan_sampling(total, 0.12, 0.35, 1.0);
        let (train, val, kept, _) = load_mixed(&[dir.to_string_lossy().into_owned()], 0, &plan, 1);
        let _ = std::fs::remove_file(&dir);
        assert_eq!(total, CatCounts { mat: 1_000, draw: 10_000, norm: 20_000 });
        assert_eq!(train.len() + val.iter().map(|(_, v)| v.len()).sum::<usize>(), kept.total() as usize);
        let n = kept.total() as f64;
        let share = |c: u64| c as f64 / n;
        assert!((share(kept.mat) - 0.12).abs() < 0.02, "material {:.3}", share(kept.mat));
        assert!((share(kept.draw) - 0.35).abs() < 0.02, "draw {:.3}", share(kept.draw));
        assert!((share(kept.norm) - 0.53).abs() < 0.02, "normal {:.3}", share(kept.norm));
        // Validation is whole games, so every held-out source is a multiple of
        // the two rows per game in this fixture.
        assert!(val.iter().all(|(_, v)| v.is_empty() || v.len() % 2 == 0));
    }

    #[test]
    fn anchor_repetition_weights_training_but_not_validation() {
        let dir = std::env::temp_dir().join(format!("rook_anchor_test_{}.tsv", std::process::id()));
        let mut text = String::new();
        for g in 0..200 {
            for r in 1..=2 {
                text.push_str(&format!(
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {r}\t0\t0.5\n"
                ));
            }
        }
        std::fs::write(&dir, text).unwrap();
        let path = dir.to_string_lossy().into_owned();
        let (t1, v1, _, _) = load_mixed(&[path.clone()], 0, &Sampling::keep_all(), 1);
        let (t3, v3, _, _) = load_mixed(&[path], 0, &Sampling::keep_all(), 3);
        let _ = std::fs::remove_file(&dir);
        assert_eq!(v1.iter().map(|(_, v)| v.len()).sum::<usize>(), v3.iter().map(|(_, v)| v.len()).sum::<usize>());
        assert_eq!(t3.len(), t1.len() * 3);
    }

    #[test]
    fn pareto_gate_rejects_a_regression_on_any_source() {
        let best = [0.50, 0.60];
        assert!(pareto_ok(&[Some(0.501), Some(0.601)], &best, 0.003));
        assert!(!pareto_ok(&[Some(0.501), Some(0.602)], &best, 0.003));
        // A source without held-out rows cannot veto a candidate.
        assert!(pareto_ok(&[None, Some(0.60)], &best, 0.003));
        // The first net has no history yet.
        assert!(pareto_ok(&[Some(0.9), Some(0.9)], &[f64::MAX, f64::MAX], 0.003));
    }

    #[test]
    fn selection_weights_the_anchor_source() {
        assert!((selection_score(&[Some(0.4), Some(0.6)], 0) - 0.50).abs() < 1e-12);
        assert!((selection_score(&[Some(0.4), Some(0.6), Some(0.8)], 0) - 0.55).abs() < 1e-12);
        // If the anchor has no validation rows, the first available source anchors.
        assert!((selection_score(&[None, Some(0.6), Some(0.4)], 0) - 0.50).abs() < 1e-12);
        assert_eq!(selection_score(&[None, None], 0), f64::MAX);
    }

    #[test]
    fn probes_are_legal_positions_with_the_expected_sign() {
        for p in PROBES {
            let b = Board::from_str(p.fen).unwrap_or_else(|e| panic!("{}: {e}", p.name));
            assert_eq!(b.side_to_move(), Color::White, "{}", p.name);
            assert_ne!(p.expect, 0, "{}", p.name);
            assert!(p.min_abs > 0 && p.min_abs <= p.expect.abs(), "{}", p.name);
        }
    }

    #[test]
    fn game_split_keeps_games_whole() {
        let dir = std::env::temp_dir().join("rook_split_test.tsv");
        let mut text = String::new();
        // 200 games of 5 rows each; the fen text carries the game number in the move field.
        for g in 0..200 {
            for r in 0..5 {
                let res = ["0.0", "0.5", "1.0"][g % 3];
                text.push_str(&format!("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {}\t{}\t{}\r\n", r + 1, g, res));
            }
        }
        std::fs::write(&dir, text).unwrap();
        let (train, val_sets, _, _) = load_mixed(&[dir.to_string_lossy().into_owned()], 0, &Sampling::keep_all(), 1);
        let val: Vec<Sample> = val_sets.into_iter().flat_map(|(_, v)| v).collect();
        let _ = std::fs::remove_file(&dir);
        assert_eq!(train.len() + val.len(), 1000);
        assert!(!val.is_empty() && val.len() % 5 == 0, "validation holds whole games ({} rows)", val.len());
        let val_games: std::collections::HashSet<i16> = val.iter().map(|s| s.cp).collect();
        assert!(train.iter().all(|s| !val_games.contains(&s.cp)), "a game appears on both sides");
    }
}
