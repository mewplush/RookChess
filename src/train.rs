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
rookchess train <positions.tsv> [options]
  --out nnue.bin     weights written whenever validation loss improves
  --epochs 8
  --lr 0.001         peak learning rate (200-step warmup, cosine decay to 5%)
  --batch 4096
  --lambda 0.9       fraction of the target that comes from the Stockfish eval
  --wd 0.0001        AdamW weight decay
  --limit 0          read only this many rows (0 = all)
  --threads N
  --seed 1
  --no-factor        train without the shared (piece, square) features
rookchess evalnet <positions.tsv> <nnue.bin> [--lambda 0.9] [--limit 0]
  scores a saved net on the same game-disjoint validation split";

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

/// Rows of one game are adjacent and the move number keeps rising, so a drop in
/// the move number or a change of result starts a new game. One game in twenty
/// is held out whole, which keeps near-duplicate positions out of validation.
fn load_samples(path: &Path, limit: usize) -> (Vec<Sample>, Vec<Sample>, usize) {
    let f = File::open(path).unwrap_or_else(|e| die(&format!("cannot open {}: {e}", path.display())));
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut skipped = 0usize;
    let mut seen = 0usize;
    let (mut game, mut prev_move, mut prev_result) = (0u64, 0u32, 255u8);
    for line in BufReader::with_capacity(1 << 20, f).lines() {
        let Ok(line) = line else { break };
        let line = line.trim_end_matches(['\r', ' ']);
        if line.is_empty() { continue; }
        if limit != 0 && seen >= limit { break; }
        seen += 1;
        let mut parts = line.split('\t');
        let Some(fen) = parts.next() else { skipped += 1; continue };
        let Some(cp_s) = parts.next() else { skipped += 1; continue };
        let Some(cp) = cp_s.trim().parse::<f32>().ok() else { skipped += 1; continue };
        let Some(result) = parts.next().and_then(parse_result) else { skipped += 1; continue };
        if !fen.contains('/') { skipped += 1; continue; }
        let mv = fen.rsplit(' ').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(0);
        if mv < prev_move || result != prev_result { game += 1; }
        prev_move = mv;
        prev_result = result;
        let sample = Sample {
            fen: fen.to_string(),
            cp: cp.round().clamp(-1500.0, 1500.0) as i16,
            result,
        };
        if mix64(game ^ 0xC0FF_EE00) % 20 == 0 { val.push(sample); } else { train.push(sample); }
    }
    (train, val, skipped)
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

struct Opt {
    path: String,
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
        path: String::new(),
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
            "--no-factor" => opt.factor = false,
            s if s.starts_with('-') => die(&format!("unknown option {s}")),
            s if opt.path.is_empty() => opt.path = s.to_string(),
            _ => die("only one positions file is accepted"),
        }
        i += 1;
    }
    if opt.path.is_empty() { eprintln!("{USAGE}"); die("missing positions file"); }
    if opt.epochs == 0 || opt.batch == 0 || opt.threads == 0 { die("epochs, batch and threads must be at least 1"); }
    if !(0.0..=1.0).contains(&opt.lambda) { die("lambda must be between 0 and 1"); }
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
    let (mut train, val, skipped) = load_samples(Path::new(&opt.path), opt.limit);
    eprintln!(
        "loaded {} training and {} validation positions ({} skipped) in {:.1}s",
        train.len(), val.len(), skipped, t0.elapsed().as_secs_f32()
    );
    if train.is_empty() { die("no usable rows"); }
    let val_n = val.len().min(20_000);
    let mut model = Model::new(opt.seed, opt.factor);
    let mut grads: Vec<Grad> = (0..opt.threads).map(|_| Grad::new()).collect();
    let mut rng = Rng(opt.seed ^ 0xA5A5_A5A5_1234_5678);
    let mut best = f64::MAX;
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
        if val_n == 0 {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("epoch {epoch} wrote {} (no validation split)", opt.out);
            continue;
        }
        let sc = validate(&net, &val[..val_n], opt.lambda);
        eprintln!(
            "epoch {epoch}  train loss {:.4}  val loss {:.4}  mae {:.1} cp  sign {:.1}%  ({} held-out positions, lr {lr:.5})",
            loss_sum / loss_n.max(1) as f32, sc.loss, sc.mae, sc.sign * 100.0, val_n
        );
        if sc.loss < best {
            best = sc.loss;
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("wrote {}  (best val loss {best:.4}, mae {:.1} cp)", opt.out, sc.mae);
        }
    }
    eprintln!("done in {:.1} min. best validation loss {best:.4}. weights in {}", t0.elapsed().as_secs_f32() / 60.0, opt.out);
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
    let (_, val, _) = load_samples(Path::new(&path), limit);
    let n = val.len().min(20_000);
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
        let (train, val, _) = load_samples(&dir, 0);
        let _ = std::fs::remove_file(&dir);
        assert_eq!(train.len() + val.len(), 1000);
        assert!(!val.is_empty() && val.len() % 5 == 0, "validation holds whole games ({} rows)", val.len());
        let val_games: std::collections::HashSet<i16> = val.iter().map(|s| s.cp).collect();
        assert!(train.iter().all(|s| !val_games.contains(&s.cp)), "a game appears on both sides");
    }
}
