//! Trains the NNUE on a TSV of `fen`, Stockfish centipawns (white's view), and
//! the game result (1 white win, 0.5 draw, 0 black win).
//!
//! The target is a blend of the Stockfish win probability and the game result,
//! from the side to move. Run with `cargo run --profile train -- train positions.tsv`.

use crate::nnue::{self, Network, H, INPUTS, L2};
use chess::{Board, Color};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;
use std::thread;
use std::time::Instant;

const USAGE: &str = "\
rookchess train <positions.tsv> [options]
  --out nnue.bin     weights written whenever validation improves
  --epochs 8
  --lr 0.001
  --batch 4096
  --lambda 0.9       fraction of the loss that comes from the Stockfish eval
  --wd 0.0001        AdamW weight decay
  --limit 0          read only this many rows (0 = all)
  --threads N
  --seed 1";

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
    ft: Vec<f32>,
    ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: f32,
    m_ft: Vec<f32>,
    v_ft: Vec<f32>,
    m_ft_bias: Vec<f32>,
    v_ft_bias: Vec<f32>,
    m_l1: Vec<f32>,
    v_l1: Vec<f32>,
    m_l1_bias: Vec<f32>,
    v_l1_bias: Vec<f32>,
    m_l2: Vec<f32>,
    v_l2: Vec<f32>,
    m_l2_bias: f32,
    v_l2_bias: f32,
}

impl Model {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut ft = vec![0f32; INPUTS * H];
        let ft_std = (1.0f32 / 30.0).sqrt();
        for w in &mut ft { *w = rng.randn() * ft_std; }
        let mut l1 = vec![0f32; 2 * H * L2];
        let l1_std = (2.0f32 / (2 * H) as f32).sqrt();
        for w in &mut l1 { *w = rng.randn() * l1_std; }
        let mut l2 = vec![0f32; L2];
        let l2_std = (2.0f32 / L2 as f32).sqrt() * 0.1;
        for w in &mut l2 { *w = rng.randn() * l2_std; }
        let zeros = |n| vec![0f32; n];
        Self {
            m_ft: zeros(ft.len()),
            v_ft: zeros(ft.len()),
            ft,
            ft_bias: vec![0.1; H],
            m_ft_bias: zeros(H),
            v_ft_bias: zeros(H),
            m_l1: zeros(l1.len()),
            v_l1: zeros(l1.len()),
            l1,
            l1_bias: zeros(L2),
            m_l1_bias: zeros(L2),
            v_l1_bias: zeros(L2),
            m_l2: zeros(L2),
            v_l2: zeros(L2),
            l2,
            l2_bias: 0.0,
            m_l2_bias: 0.0,
            v_l2_bias: 0.0,
        }
    }

    fn quantize(&self) -> Network {
        let mx = self.ft.iter().fold(0f32, |m, w| m.max(w.abs()));
        if mx * nnue::QA as f32 > 30_000.0 {
            eprintln!("warning: a feature weight is large enough to clip when stored ({mx:.3})");
        }
        nnue::quantize(&self.ft, &self.ft_bias, &self.l1, &self.l1_bias, &self.l2, self.l2_bias)
    }

    fn adam(&mut self, g: &Grad, lr: f32, step: u32, wd: f32) {
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);
        adam_slice(&mut self.ft, &mut self.m_ft, &mut self.v_ft, &g.ft, lr, bc1, bc2, wd);
        adam_slice(&mut self.ft_bias, &mut self.m_ft_bias, &mut self.v_ft_bias, &g.ft_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1, &mut self.m_l1, &mut self.v_l1, &g.l1, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1_bias, &mut self.m_l1_bias, &mut self.v_l1_bias, &g.l1_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l2, &mut self.m_l2, &mut self.v_l2, &g.l2, lr, bc1, bc2, wd);
        let mut b = [self.l2_bias];
        let mut mb = [self.m_l2_bias];
        let mut vb = [self.v_l2_bias];
        adam_slice(&mut b, &mut mb, &mut vb, &[g.l2_bias], lr, bc1, bc2, wd);
        self.l2_bias = b[0];
        self.m_l2_bias = mb[0];
        self.v_l2_bias = vb[0];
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
    ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: f32,
    loss: f32,
    n: u32,
}

impl Grad {
    fn new() -> Self {
        Self {
            ft: vec![0f32; INPUTS * H],
            ft_bias: vec![0f32; H],
            l1: vec![0f32; 2 * H * L2],
            l1_bias: vec![0f32; L2],
            l2: vec![0f32; L2],
            l2_bias: 0.0,
            loss: 0.0,
            n: 0,
        }
    }
    fn zero(&mut self) {
        self.ft.fill(0.0);
        self.ft_bias.fill(0.0);
        self.l1.fill(0.0);
        self.l1_bias.fill(0.0);
        self.l2.fill(0.0);
        self.l2_bias = 0.0;
        self.loss = 0.0;
        self.n = 0;
    }
    fn add(&mut self, o: &Grad) {
        for (a, b) in self.ft.iter_mut().zip(&o.ft) { *a += *b; }
        for (a, b) in self.ft_bias.iter_mut().zip(&o.ft_bias) { *a += *b; }
        for (a, b) in self.l1.iter_mut().zip(&o.l1) { *a += *b; }
        for (a, b) in self.l1_bias.iter_mut().zip(&o.l1_bias) { *a += *b; }
        for (a, b) in self.l2.iter_mut().zip(&o.l2) { *a += *b; }
        self.l2_bias += o.l2_bias;
        self.loss += o.loss;
        self.n += o.n;
    }
    fn scale_params(&mut self, inv: f32) {
        for x in &mut self.ft { *x *= inv; }
        for x in &mut self.ft_bias { *x *= inv; }
        for x in &mut self.l1 { *x *= inv; }
        for x in &mut self.l1_bias { *x *= inv; }
        for x in &mut self.l2 { *x *= inv; }
        self.l2_bias *= inv;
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

fn splat(ft: &mut [f32], bias: &mut [f32], idx: &[u16], n: u8, d: &[f32; H]) {
    if d.iter().all(|x| *x == 0.0) { return; }
    for k in 0..H { bias[k] += d[k]; }
    for t in 0..n as usize {
        let row = &mut ft[idx[t] as usize * H..idx[t] as usize * H + H];
        for k in 0..H { row[k] += d[k]; }
    }
}

/// One sample of cross-entropy against the blended target. Gradients are summed,
/// not averaged; the caller divides by the batch size.
fn backward(model: &Model, board: &Board, cp: i16, result: f32, lambda: f32, g: &mut Grad) {
    let feat = nnue::features(board);
    let mut acc_w = [0f32; H];
    let mut acc_b = [0f32; H];
    acc_w.copy_from_slice(&model.ft_bias);
    acc_b.copy_from_slice(&model.ft_bias);
    for t in 0..feat.nw as usize {
        let row = &model.ft[feat.white[t] as usize * H..feat.white[t] as usize * H + H];
        for k in 0..H { acc_w[k] += row[k]; }
    }
    for t in 0..feat.nb as usize {
        let row = &model.ft[feat.black[t] as usize * H..feat.black[t] as usize * H + H];
        for k in 0..H { acc_b[k] += row[k]; }
    }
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
    let mut z = model.l2_bias;
    for n in 0..L2 { z += h2[n] * model.l2[n]; }

    let cp_stm = if stm_white { cp as f32 } else { -(cp as f32) };
    let res_stm = if stm_white { result } else { 1.0 - result };
    let y = lambda * nnue::win_from_cp(cp_stm) + (1.0 - lambda) * res_stm;
    let p = sigmoid(z);
    let dz = p - y;
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    g.loss += -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln());
    g.n += 1;

    for n in 0..L2 {
        g.l2[n] += dz * h2[n];
    }
    g.l2_bias += dz;

    let mut d_a2 = [0f32; L2];
    for n in 0..L2 {
        let live = a2[n] > 0.0 && a2[n] < 1.0;
        d_a2[n] = if live { dz * model.l2[n] } else { 0.0 };
        g.l1_bias[n] += d_a2[n];
    }
    let mut d_h = [0f32; 2 * H];
    for j in 0..(2 * H) {
        let hj = h[j];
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
        if stm_white {
            d_white[k] = dus;
            d_black[k] = dth;
        } else {
            d_black[k] = dus;
            d_white[k] = dth;
        }
    }
    splat(&mut g.ft, &mut g.ft_bias, &feat.white, feat.nw, &d_white);
    splat(&mut g.ft, &mut g.ft_bias, &feat.black, feat.nb, &d_black);
}

fn parse_result(s: &str) -> Option<u8> {
    match s.trim() {
        "0" | "0.0" => Some(0),
        "0.5" => Some(1),
        "1" | "1.0" => Some(2),
        _ => None,
    }
}

fn load_samples(path: &Path, limit: usize) -> (Vec<Sample>, Vec<Sample>, usize) {
    let f = File::open(path).unwrap_or_else(|e| die(&format!("cannot open {}: {e}", path.display())));
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut skipped = 0usize;
    let mut seen = 0usize;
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
        let sample = Sample {
            fen: fen.to_string(),
            cp: cp.round().clamp(-1500.0, 1500.0) as i16,
            result,
        };
        if seen % 20 == 0 { val.push(sample); } else { train.push(sample); }
    }
    (train, val, skipped)
}

/// Mean absolute centipawn error and sign agreement (positions at least 15cp from equal).
fn validate(net: &Network, data: &[Sample]) -> (f64, f64) {
    let mut err = 0.0;
    let mut n = 0.0;
    let mut sign_hit = 0.0;
    let mut sign_n = 0.0;
    for s in data {
        let Ok(b) = Board::from_str(&s.fen) else { continue };
        let pred = net.cp_white(&net.refresh(&b), b.side_to_move());
        err += (pred - s.cp as i32).abs() as f64;
        n += 1.0;
        if s.cp.abs() >= 15 {
            sign_n += 1.0;
            if pred.signum() == (s.cp as i32).signum() { sign_hit += 1.0; }
        }
    }
    if n == 0.0 { return (f64::MAX, 0.0); }
    (err / n, if sign_n == 0.0 { 0.0 } else { sign_hit / sign_n })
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

pub fn train(args: &[String]) {
    if args.is_empty() { eprintln!("{USAGE}"); die("missing positions file"); }
    if cfg!(debug_assertions) {
        eprintln!("warning: this is a debug build. Training will be very slow; use --profile train or --release.");
    }
    let opt = parse_args(args);
    eprintln!(
        "HalfKA NNUE  inputs {INPUTS}  hidden {H}  l2 {L2}  lambda {}  threads {}",
        opt.lambda, opt.threads
    );
    let t0 = Instant::now();
    let (mut train, val, skipped) = load_samples(Path::new(&opt.path), opt.limit);
    eprintln!(
        "loaded {} training and {} validation positions ({} skipped) in {:.1}s",
        train.len(), val.len(), skipped, t0.elapsed().as_secs_f32()
    );
    if train.is_empty() { die("no usable rows"); }
    let val_n = val.len().min(12_000);
    let mut model = Model::new(opt.seed);
    let mut grads: Vec<Grad> = (0..opt.threads).map(|_| Grad::new()).collect();
    let mut rng = Rng(opt.seed ^ 0xA5A5_A5A5_1234_5678);
    let mut best = f64::MAX;
    let mut step = 0u32;
    for epoch in 1..=opt.epochs {
        rng.shuffle(&mut train);
        let lr = opt.lr * (1.0 - 0.9 * (epoch - 1) as f32 / opt.epochs as f32);
        let epoch_t = Instant::now();
        let mut loss_sum = 0.0;
        let mut loss_n = 0usize;
        let mut done = 0usize;
        while done < train.len() {
            let end = (done + opt.batch).min(train.len());
            step += 1;
            let loss = consume_batch(&mut model, &mut grads, &train[done..end], opt.lambda, lr, step, opt.wd);
            loss_sum += loss;
            loss_n += 1;
            done = end;
            if loss_n % 25 == 0 || done == train.len() {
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
        let (mae, sign) = validate(&net, &val[..val_n]);
        eprintln!(
            "epoch {epoch}  val mae {mae:.1} cp  sign {:.1}%  over {} positions",
            sign * 100.0, val_n
        );
        if mae < best {
            best = mae;
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("wrote {}  (best mae {best:.1} cp)", opt.out);
        }
    }
    eprintln!("done in {:.1} min. best validation mae {best:.1} cp. weights in {}", t0.elapsed().as_secs_f32() / 60.0, opt.out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_position_loss_drops() {
        let mut model = Model::new(7);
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
        assert!(g.loss < loss0 * 0.5, "loss {} did not fall from {loss0}", g.loss);
    }
}
