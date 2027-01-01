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
//! * **Streaming.** Training rows are never held in memory. Each epoch re-reads the
//!   files through a bounded shuffle buffer, on a reader thread that runs ahead of
//!   the trainer. Only a capped validation sample and that buffer stay resident.
//! * **Output buckets.** The final layer has one weight set per piece-count bucket.
//! * **Cross-training with a fixed mix.** Several position files can be mixed in
//!   one run. Each file has its own game-hash `keep` fraction and a `draw_keep`
//!   fraction that thins the drawn-game rows of its training half. A category
//!   sampler then keeps every decisive-material row and downsamples draws and
//!   balanced rows to `--target-draw` / `--target-mat`, so a draw-heavy file cannot
//!   drown a file with decisive material.
//! * **Anchor-aware selection.** Validation is scored per file. A checkpoint is
//!   saved only when no source regresses beyond `--val-tol`, and it is ranked with
//!   half the weight on the first (anchor) source and half on the mean of the rest.
//!   This stops a gain on one data set from cancelling a regression on another.
//!   A small material probe is printed every epoch and gates promotion.

use crate::nnue::{self, Feat, Network, FACT, H, INPUTS, L1IN, L2, L3, OB};
use chess::{Board, Color};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

/// Batches the reader thread may run ahead of the trainer (a few MB).
const PREFETCH_BATCHES: usize = 8;

const USAGE: &str = "\
rookchess train <positions.tsv>[@keep[@draw_keep]] [more files ...] [options]
  files              any number of TSVs, mixed into one training set. Optional suffixes:
                       @keep       fraction of that file's games kept (default --keep-frac)
                       @draw_keep  fraction of its drawn-game training rows kept (default 1)
                     e.g. oldposv8.tsv positions.tsv@0.4@0.3
  --out nnue.bin     weights written when a checkpoint passes the gates and ranks best
  --init nnue.bin    warm-start from a saved net instead of random weights
  --keep-frac 1.0    default `keep` for files without an explicit @keep
  --target-mat 0.12  keep every material row; this sets its share of an epoch
  --target-draw 0.35 downsample draws to at most this epoch share
  --val-tol 0.003    max relative loss increase before a source is regressed
  --val-cap 50000    held-out positions scored per file each epoch (0 = all)
  --epochs 8
  --lr 0.001         peak learning rate (200-step warmup, cosine decay to 5%)
  --batch 4096
  --shuffle-buffer 262144  rows held for shuffling; the only per-row memory a run keeps
  --lambda 0.9       fraction of the target that comes from the Stockfish eval
  --wd 0.0001        AdamW weight decay
  --loss xent        objective: 'xent' (cross-entropy) or 'sf' (Stockfish nnue-pytorch loss)
  --force-save       write the final epoch even if it misses the promotion gate (for A/B runs)
  --limit 0          read only this many rows from each file (0 = all)
  --threads N
  --seed 1
  --no-factor        train without the shared (piece, square) features
  --clip-cp 1500     clip |eval| targets to this many cp (training rows only)
  --drop-cp 0        drop training rows with |eval| above this (0 = off)
  --drop-check       drop training rows where the side to move is in check
  --freeze-old-half N  hold old H-dim positions fixed (expansion warm-start; 128 for 256->384)
  --freeze-head        also freeze l1_bias/l2/l2_bias/l3/l3_bias entirely (pure residual learning)
rookchess evalnet <positions.tsv> <nnue.bin> [--lambda 0.9] [--limit 0] [--val-cap 50000]
  scores a saved net on the same game-disjoint validation split and prints the material probe";

struct Rng(u64);

impl Rng {
    fn next_u(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u() >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
    /// Uniform in 0..n from the high bits. This generator's low bits repeat with a
    /// short period (the low 16 bits cycle every 65536 draws), so never use `next_u() % n`.
    fn below(&mut self, n: u64) -> u64 {
        (((self.next_u() >> 11) as u128 * n as u128) >> 53) as u64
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
    /// Index of the file this row came from (0 for the first file).
    #[allow(dead_code)]
    src: u8,
}

impl Sample {
    fn result_f(&self) -> f32 {
        match self.result { 0 => 0.0, 1 => 0.5, _ => 1.0 }
    }
}

/// Snapshot of weights to hold fixed during training (expansion warm-start:
/// old H-dim positions are restored after every Adam step, so only the new
/// units learn). See --freeze-old-half.
struct Frozen {
    ft: Vec<f32>,
    shared: Vec<f32>,
    ft_bias: Vec<f32>,
    threat_ft: Vec<f32>,
    threat_ft_bias: Vec<f32>,
    l1: Vec<f32>,
    psq: Vec<f32>,
    psq_s: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: Vec<f32>,
    l3: Vec<f32>,
    l3_bias: Vec<f32>,
    old_half: usize,
    freeze_head: bool,
}

struct Model {
    factor: bool,
    ft: Vec<f32>,
    shared: Vec<f32>,
    ft_bias: Vec<f32>,
    /// Threat feature transformer (SFNNv10): THREAT_DIM x H, no shared factor.
    threat_ft: Vec<f32>,
    threat_ft_bias: Vec<f32>,
    m_threat_ft: Vec<f32>,
    v_threat_ft: Vec<f32>,
    m_threat_ft_bias: Vec<f32>,
    v_threat_ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,      // OB * L2, bucket-major
    l2_bias: Vec<f32>, // OB
    l3: Vec<f32>,      // L2 * L3, [input][output]
    l3_bias: Vec<f32>,
    psq: Vec<f32>,     // INPUTS * OB
    psq_s: Vec<f32>,   // FACT, shared by every king bucket and output bucket
    m_psq_s: Vec<f32>,
    v_psq_s: Vec<f32>,
    m_l3: Vec<f32>,
    v_l3: Vec<f32>,
    m_l3_bias: Vec<f32>,
    v_l3_bias: Vec<f32>,
    m_psq: Vec<f32>,
    v_psq: Vec<f32>,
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
    frozen: Option<Frozen>,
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
        let mut l1 = vec![0f32; L1IN * L2];
        let l1_std = (2.0f32 / (L1IN) as f32).sqrt();
        for w in &mut l1 { *w = rng.randn() * l1_std; }
        let mut l3 = vec![0f32; L2 * L3];
        let l3_std = (2.0f32 / L2 as f32).sqrt();
        for w in &mut l3 { *w = rng.randn() * l3_std; }
        let mut l2 = vec![0f32; OB * L3];
        let l2_std = (2.0f32 / L3 as f32).sqrt() * 0.1;
        for w in &mut l2 { *w = rng.randn() * l2_std; }
        let mut psq_s = vec![0f32; FACT];
        let val = [100f32, 320.0, 330.0, 500.0, 900.0];
        for i in 0..FACT {
            let k = i >> 6;
            let z = |v: f32| v * std::f32::consts::LN_10 / 400.0;
            if k < 5 { psq_s[i] = z(val[k]); } else if k < 10 { psq_s[i] = -z(val[k - 5]); }
        }
        let zeros = |n| vec![0f32; n];
        let mut threat_ft = vec![0f32; nnue::THREAT_DIM * H];
        for w in &mut threat_ft { *w = rng.randn() * ft_std; }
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
            m_threat_ft: zeros(threat_ft.len()),
            v_threat_ft: zeros(threat_ft.len()),
            threat_ft_bias: vec![0.0; H],
            m_threat_ft_bias: zeros(H),
            v_threat_ft_bias: zeros(H),
            threat_ft,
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
            m_l3: zeros(l3.len()),
            v_l3: zeros(l3.len()),
            l3,
            l3_bias: zeros(L3),
            m_l3_bias: zeros(L3),
            v_l3_bias: zeros(L3),
            psq: zeros(INPUTS * OB),
            m_psq_s: zeros(FACT),
            v_psq_s: zeros(FACT),
            psq_s,
            m_psq: zeros(INPUTS * OB),
            v_psq: zeros(INPUTS * OB),
            frozen: None,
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
        let mut psq = self.psq.clone();
        for f in 0..INPUTS {
            let sh = self.psq_s[f % FACT];
            for b in 0..OB { psq[f * OB + b] += sh; }
        }
        nnue::quantize(&folded, &self.ft_bias, &self.l1, &self.l1_bias, &self.l3, &self.l3_bias, &self.l2, &self.l2_bias, &psq, &self.threat_ft, &self.threat_ft_bias)
    }

    fn freeze_old(&mut self, old_half: usize, freeze_head: bool) {
        self.frozen = Some(Frozen {
            ft: self.ft.clone(),
            shared: self.shared.clone(),
            ft_bias: self.ft_bias.clone(),
            threat_ft: self.threat_ft.clone(),
            threat_ft_bias: self.threat_ft_bias.clone(),
            l1: self.l1.clone(),
            psq: self.psq.clone(),
            psq_s: self.psq_s.clone(),
            l1_bias: self.l1_bias.clone(),
            l2: self.l2.clone(),
            l2_bias: self.l2_bias.clone(),
            l3: self.l3.clone(),
            l3_bias: self.l3_bias.clone(),
            old_half,
            freeze_head,
        });
    }

    #[inline]
    fn is_old(k: usize, old_half: usize) -> bool {
        k < old_half || (k >= H / 2 && k < H / 2 + old_half)
    }

    fn step(&mut self, gs: &mut [Grad], lr: f32, step: u32, wd: f32, nt: usize) -> f32 {
        let n: u32 = gs.iter().map(|g| g.n).sum();
        if n == 0 { return 0.0; }
        let inv = 1.0 / n as f32;
        let loss = gs.iter().map(|g| g.loss).sum::<f32>() * inv;
        let (g0, rest) = gs.split_first_mut().unwrap();
        for g in rest.iter() { g0.add_small(g); }
        g0.scale_small(inv);
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);
        let fz_small = self.frozen.as_ref().map(|fz| {
            (
                fz.ft_bias.clone(), fz.l1.clone(), fz.psq_s.clone(),
                fz.l1_bias.clone(), fz.l2.clone(), fz.l2_bias.clone(), fz.l3.clone(), fz.l3_bias.clone(),
            )
        });
        adam_slice(&mut self.ft_bias, &mut self.m_ft_bias, &mut self.v_ft_bias, &g0.ft_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.threat_ft_bias, &mut self.m_threat_ft_bias, &mut self.v_threat_ft_bias, &g0.threat_ft_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1, &mut self.m_l1, &mut self.v_l1, &g0.l1, lr, bc1, bc2, wd);
        adam_slice(&mut self.l1_bias, &mut self.m_l1_bias, &mut self.v_l1_bias, &g0.l1_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l2, &mut self.m_l2, &mut self.v_l2, &g0.l2, lr, bc1, bc2, wd);
        adam_slice(&mut self.l2_bias, &mut self.m_l2_bias, &mut self.v_l2_bias, &g0.l2_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.l3, &mut self.m_l3, &mut self.v_l3, &g0.l3, lr, bc1, bc2, wd);
        adam_slice(&mut self.l3_bias, &mut self.m_l3_bias, &mut self.v_l3_bias, &g0.l3_bias, lr, bc1, bc2, wd);
        adam_slice(&mut self.psq_s, &mut self.m_psq_s, &mut self.v_psq_s, &g0.psq_s, lr, bc1, bc2, wd);
        if let (Some(fz), Some((fb, l1s, psqs, l1b, l2s, l2bs, l3s, l3bs))) = (&self.frozen, &fz_small) {
            for k in 0..H {
                if Self::is_old(k, fz.old_half) { self.ft_bias[k] = fb[k]; }
            }
            for r in 0..H {
                if Self::is_old(r, fz.old_half) {
                    self.l1[r * L2..(r + 1) * L2].copy_from_slice(&l1s[r * L2..(r + 1) * L2]);
                }
            }
            self.psq_s.copy_from_slice(psqs);
            if fz.freeze_head {
                self.l1_bias.copy_from_slice(l1b);
                self.l2.copy_from_slice(l2s);
                self.l2_bias.copy_from_slice(l2bs);
                self.l3.copy_from_slice(l3s);
                self.l3_bias.copy_from_slice(l3bs);
            }
        }
        let gs: &[Grad] = &*gs;

        // Big tables: merge the per-thread gradients and step Adam in parallel blocks.
        const RB: usize = 64;
        const DB: usize = 8192;
        let nt = nt.max(1);
        let mut hit = vec![false; INPUTS];
        for g in gs { for &f in &g.touched { hit[f as usize] = true; } }
        let mut jobs: Vec<Vec<Job>> = (0..nt).map(|_| Vec::new()).collect();
        let mut j = 0usize;
        for (i, ((p, m), v)) in self.ft.chunks_mut(RB * H).zip(self.m_ft.chunks_mut(RB * H)).zip(self.v_ft.chunks_mut(RB * H)).enumerate() {
            if !hit[i * RB..((i + 1) * RB).min(INPUTS)].iter().any(|&x| x) { continue; }
            jobs[j % nt].push(Job { kind: 0, off: i * RB * H, p, m, v });
            j += 1;
        }
        if self.factor {
            for (i, ((p, m), v)) in self.shared.chunks_mut(DB).zip(self.m_shared.chunks_mut(DB)).zip(self.v_shared.chunks_mut(DB)).enumerate() {
                jobs[j % nt].push(Job { kind: 1, off: i * DB, p, m, v });
                j += 1;
            }
        }
        for (i, ((p, m), v)) in self.psq.chunks_mut(DB).zip(self.m_psq.chunks_mut(DB)).zip(self.v_psq.chunks_mut(DB)).enumerate() {
            jobs[j % nt].push(Job { kind: 2, off: i * DB, p, m, v });
            j += 1;
        }
        let mut hit_threat = vec![false; nnue::THREAT_DIM];
        for g in gs { for &f in &g.threat_touched { hit_threat[f as usize] = true; } }
        for (i, ((p, m), v)) in self.threat_ft.chunks_mut(RB * H).zip(self.m_threat_ft.chunks_mut(RB * H)).zip(self.v_threat_ft.chunks_mut(RB * H)).enumerate() {
            if !hit_threat[i * RB..((i + 1) * RB).min(nnue::THREAT_DIM)].iter().any(|&x| x) { continue; }
            jobs[j % nt].push(Job { kind: 3, off: i * RB * H, p, m, v });
            j += 1;
        }
        let hit_threat = &hit_threat;
        let hit = &hit;
        let fz_ft = self.frozen.as_ref().map(|fz| fz.ft.as_slice());
        let fz_shared = self.frozen.as_ref().map(|fz| fz.shared.as_slice());
        let fz_psq = self.frozen.as_ref().map(|fz| fz.psq.as_slice());
        let fz_old = self.frozen.as_ref().map(|fz| fz.old_half).unwrap_or(0);
        thread::scope(|scope| {
            for list in jobs {
                scope.spawn(move || {
                    let mut tmp = [0f32; H];
                    for Job { kind, off, p, m, v } in list {
                        if kind == 0 {
                            for r in 0..p.len() / H {
                                let f = off / H + r;
                                if !hit[f] { continue; }
                                tmp.fill(0.0);
                                for g in gs {
                                    let src = &g.ft[f * H..f * H + H];
                                    for k in 0..H { tmp[k] += src[k]; }
                                }
                                for x in tmp.iter_mut() { *x *= inv; }
                                let rr = r * H..r * H + H;
                                adam_slice(&mut p[rr.clone()], &mut m[rr.clone()], &mut v[rr], &tmp, lr, bc1, bc2, wd);
                                if let Some(snap) = fz_ft {
                                    for k in 0..H {
                                        if Self::is_old(k, fz_old) { p[r * H + k] = snap[(off / H + r) * H + k]; }
                                    }
                                }
                            }
                        } else if kind == 3 {
                            for r in 0..p.len() / H {
                                let f = off / H + r;
                                if !hit_threat[f] { continue; }
                                tmp.fill(0.0);
                                for g in gs {
                                    let src = &g.threat_ft[f * H..f * H + H];
                                    for k in 0..H { tmp[k] += src[k]; }
                                }
                                for x in tmp.iter_mut() { *x *= inv; }
                                let rr = r * H..r * H + H;
                                adam_slice(&mut p[rr.clone()], &mut m[rr.clone()], &mut v[rr], &tmp, lr, bc1, bc2, wd);
                            }
                        } else {
                            let len = p.len();
                            let mut sum = vec![0f32; len];
                            for g in gs {
                                let src = if kind == 1 { &g.shared[off..off + len] } else { &g.psq[off..off + len] };
                                for i in 0..len { sum[i] += src[i]; }
                            }
                            for x in sum.iter_mut() { *x *= inv; }
                            adam_slice(p, m, v, &sum, lr, bc1, bc2, wd);
                            if kind == 1 {
                                if let Some(snap) = fz_shared {
                                    for i in 0..len {
                                        if Self::is_old((off + i) % H, fz_old) { p[i] = snap[off + i]; }
                                    }
                                }
                            } else if let Some(snap) = fz_psq {
                                p.copy_from_slice(&snap[off..off + len]);
                            }
                        }
                    }
                });
            }
        });
        if let Some(fz) = &self.frozen {
            self.threat_ft.copy_from_slice(&fz.threat_ft);
            self.threat_ft_bias.copy_from_slice(&fz.threat_ft_bias);
        }
        loss
    }
}

struct Job<'a> {
    kind: u8,
    off: usize,
    p: &'a mut [f32],
    m: &'a mut [f32],
    v: &'a mut [f32],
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
    threat_ft: Vec<f32>,
    threat_mark: Vec<bool>,
    threat_touched: Vec<u32>,
    threat_ft_bias: Vec<f32>,
    shared: Vec<f32>,
    ft_bias: Vec<f32>,
    l1: Vec<f32>,
    l1_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: Vec<f32>,
    l3: Vec<f32>,
    l3_bias: Vec<f32>,
    psq: Vec<f32>,
    psq_s: Vec<f32>,
    loss: f32,
    n: u32,
}

impl Grad {
    fn new() -> Self {
        Self {
            ft: vec![0f32; INPUTS * H],
            mark: vec![false; INPUTS],
            touched: Vec::new(),
            threat_ft: vec![0f32; nnue::THREAT_DIM * H],
            threat_mark: vec![false; nnue::THREAT_DIM],
            threat_touched: Vec::new(),
            threat_ft_bias: vec![0f32; H],
            shared: vec![0f32; FACT * H],
            ft_bias: vec![0f32; H],
            l1: vec![0f32; L1IN * L2],
            l1_bias: vec![0f32; L2],
            l2: vec![0f32; OB * L3],
            l2_bias: vec![0f32; OB],
            l3: vec![0f32; L2 * L3],
            l3_bias: vec![0f32; L3],
            psq: vec![0f32; INPUTS * OB],
            psq_s: vec![0f32; FACT],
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
    fn touch_threat(&mut self, f: usize) {
        if !self.threat_mark[f] {
            self.threat_mark[f] = true;
            self.threat_touched.push(f as u32);
        }
    }
    fn zero(&mut self) {
        for &f in &self.touched {
            self.ft[f as usize * H..f as usize * H + H].fill(0.0);
            self.mark[f as usize] = false;
        }
        self.touched.clear();
        for &f in &self.threat_touched {
            self.threat_ft[f as usize * H..f as usize * H + H].fill(0.0);
            self.threat_mark[f as usize] = false;
        }
        self.threat_touched.clear();
        self.threat_ft_bias.fill(0.0);
        self.shared.fill(0.0);
        self.ft_bias.fill(0.0);
        self.l1.fill(0.0);
        self.l1_bias.fill(0.0);
        self.l2.fill(0.0);
        self.l2_bias.fill(0.0);
        self.l3.fill(0.0);
        self.l3_bias.fill(0.0);
        self.psq.fill(0.0);
        self.psq_s.fill(0.0);
        self.loss = 0.0;
        self.n = 0;
    }
    fn add_small(&mut self, o: &Grad) {
        for (a, b) in self.threat_ft_bias.iter_mut().zip(&o.threat_ft_bias) { *a += *b; }
        for (a, b) in self.ft_bias.iter_mut().zip(&o.ft_bias) { *a += *b; }
        for (a, b) in self.l1.iter_mut().zip(&o.l1) { *a += *b; }
        for (a, b) in self.l1_bias.iter_mut().zip(&o.l1_bias) { *a += *b; }
        for (a, b) in self.l2.iter_mut().zip(&o.l2) { *a += *b; }
        for (a, b) in self.l2_bias.iter_mut().zip(&o.l2_bias) { *a += *b; }
        for (a, b) in self.l3.iter_mut().zip(&o.l3) { *a += *b; }
        for (a, b) in self.l3_bias.iter_mut().zip(&o.l3_bias) { *a += *b; }
        for (a, b) in self.psq_s.iter_mut().zip(&o.psq_s) { *a += *b; }
    }
    fn scale_small(&mut self, inv: f32) {
        for v in [&mut self.threat_ft_bias, &mut self.ft_bias, &mut self.l1, &mut self.l1_bias, &mut self.l2, &mut self.l2_bias, &mut self.l3, &mut self.l3_bias, &mut self.psq_s] {
            for x in v.iter_mut() { *x *= inv; }
        }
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
    h: [f32; L1IN],
    a2: [f32; L2],
    h2: [f32; L2],
    a3: [f32; L3],
    h3: [f32; L3],
    z: f32,
    bucket: usize,
    stm_white: bool,
}

fn forward(model: &Model, board: &Board) -> Fwd {
    let feat = nnue::features(board);
    let mut acc_w = [0f32; H];
    let mut acc_b = [0f32; H];
    let mut acc_tw = [0f32; H];
    let mut acc_tb = [0f32; H];
    acc_w.copy_from_slice(&model.ft_bias);
    acc_b.copy_from_slice(&model.ft_bias);
    acc_tw.copy_from_slice(&model.threat_ft_bias);
    acc_tb.copy_from_slice(&model.threat_ft_bias);
    for t in 0..feat.nw as usize { add_row(model, &mut acc_w, feat.white[t] as usize); }
    for t in 0..feat.nb as usize { add_row(model, &mut acc_b, feat.black[t] as usize); }
    for t in 0..feat.threat.nw as usize {
        let row = &model.threat_ft[feat.threat.white[t] as usize * H..feat.threat.white[t] as usize * H + H];
        for k in 0..H { acc_tw[k] += row[k]; }
    }
    for t in 0..feat.threat.nb as usize {
        let row = &model.threat_ft[feat.threat.black[t] as usize * H..feat.threat.black[t] as usize * H + H];
        for k in 0..H { acc_tb[k] += row[k]; }
    }
    // Total accumulators (piece-square + threat) feed the pair activations.
    for k in 0..H { acc_w[k] += acc_tw[k]; acc_b[k] += acc_tb[k]; }
    let stm_white = board.side_to_move() == Color::White;
    let (us, them) = if stm_white { (&acc_w, &acc_b) } else { (&acc_b, &acc_w) };

    let mut h = [0f32; L1IN];
    for k in 0..H / 2 {
        h[k] = crelu(us[k]) * crelu(us[k + H / 2]);
        h[H / 2 + k] = crelu(them[k]) * crelu(them[k + H / 2]);
    }
    let mut a2 = [0f32; L2];
    a2.copy_from_slice(&model.l1_bias);
    for j in 0..(L1IN) {
        if h[j] == 0.0 { continue; }
        let row = &model.l1[j * L2..(j + 1) * L2];
        for n in 0..L2 { a2[n] += h[j] * row[n]; }
    }
    let mut h2 = [0f32; L2];
    for n in 0..L2 { h2[n] = crelu(a2[n]); }
    let mut a3 = [0f32; L3];
    a3.copy_from_slice(&model.l3_bias);
    for n in 0..L2 {
        if h2[n] == 0.0 { continue; }
        for m in 0..L3 { a3[m] += h2[n] * model.l3[n * L3 + m]; }
    }
    let mut h3 = [0f32; L3];
    for m in 0..L3 { h3[m] = crelu(a3[m]); }
    let bucket = nnue::out_bucket(board);
    let w2 = &model.l2[bucket * L3..(bucket + 1) * L3];
    let mut z = model.l2_bias[bucket];
    for m in 0..L3 { z += h3[m] * w2[m]; }
    let (fu, nu, fth, nth) = if stm_white { (&feat.white, feat.nw, &feat.black, feat.nb) } else { (&feat.black, feat.nb, &feat.white, feat.nw) };
    let mut ps = 0.0f32;
    for t in 0..nu as usize { ps += model.psq[fu[t] as usize * OB + bucket] + model.psq_s[fu[t] as usize % FACT]; }
    for t in 0..nth as usize { ps -= model.psq[fth[t] as usize * OB + bucket] + model.psq_s[fth[t] as usize % FACT]; }
    z += 0.5 * ps;
    Fwd { feat, acc_w, acc_b, h, a2, h2, a3, h3, z, bucket, stm_white }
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

/// Which objective the trainer minimises.
///
/// `Xent` is the original cross-entropy against a blended win-probability
/// target. `Sf` is Stockfish's nnue-pytorch loss: a symmetric win-probability
/// mapping of both the network output and the search eval, blended by lambda,
/// scored with a weighted power-law (MSE-like) error. Training with `--loss sf`
/// lets us compare the two objectives on the same net, data and schedule.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LossMode { Xent, Sf }

impl LossMode {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "xent" | "ce" => Some(LossMode::Xent),
            "sf" | "stockfish" => Some(LossMode::Sf),
            _ => None,
        }
    }
}

// Stockfish nnue-pytorch `LossParams` defaults (model/config.py). Scores are in
// centipawns from the side to move's point of view.
const SF_IN_OFFSET: f32 = 285.2706341467852;
const SF_IN_SCALING: f32 = 295.6539508488627;
const SF_OUT_OFFSET: f32 = 289.1258344152218;
const SF_OUT_SCALING: f32 = 379.98724077106635;
const SF_POW_EXP: f32 = 2.4340402395048404;
const SF_QP_ASYMMETRY: f32 = 0.22866886710086187;
const SF_W1: f32 = 0.0;
const SF_W2: f32 = 0.5;

/// Stockfish's symmetric win-probability of a centipawn score.
fn sf_win_prob(cp: f32, offset: f32, scaling: f32) -> f32 {
    let a = (cp - offset) / scaling;
    let b = (-cp - offset) / scaling;
    0.5 * (1.0 + sigmoid(a) - sigmoid(b))
}

/// Stockfish loss and its gradient with respect to the raw logit `z`
/// (`scorenet = z * 400 / ln 10`). Returns `(loss, dz)` so `backward` can feed
/// `dz` into the same layer backprop it already uses.
pub(crate) fn sf_loss_grad(z: f32, cp_stm: f32, res_stm: f32, lambda: f32) -> (f32, f32) {
    let k = 400.0 / std::f32::consts::LN_10;
    let scorenet = z * k;
    let qf = sf_win_prob(scorenet, SF_IN_OFFSET, SF_IN_SCALING);
    let pf = sf_win_prob(cp_stm, SF_OUT_OFFSET, SF_OUT_SCALING);
    // Our samples always carry a game result (never search-tree pseudo-results),
    // so `t` is just the outcome.
    let pt = pf * lambda + res_stm * (1.0 - lambda);
    let e = pt - qf;
    let ae = e.abs().max(1e-6);
    let mut loss = ae.powf(SF_POW_EXP);
    // Penalise over-estimates (qf > pt) a little more, as Stockfish does.
    let asym = (qf > pt) as u8 as f32 * SF_QP_ASYMMETRY + 1.0;
    loss *= asym;
    // w1 defaults to 0, so the sample weight is exactly 1; keep the term so the
    // code stays faithful if the defaults ever change.
    let weight = 1.0 + (2f32.powf(SF_W1) - 1.0) * (((pf - 0.5).powi(2) * pf * (1.0 - pf)).powf(SF_W2));
    loss *= weight;
    // dL/dqf = asym * weight * p * |e|^(p-1) * sign(qf - pt)
    let dl_dqf = asym * weight * SF_POW_EXP * ae.powf(SF_POW_EXP - 1.0) * (qf - pt).signum();
    // dqf/dscorenet = 0.5 * (sigmoid'(q) + sigmoid'(qm)) / in_scaling
    let (q, qm) = ((scorenet - SF_IN_OFFSET) / SF_IN_SCALING, (-scorenet - SF_IN_OFFSET) / SF_IN_SCALING);
    let dqf = 0.5 * (sigmoid(q) * (1.0 - sigmoid(q)) + sigmoid(qm) * (1.0 - sigmoid(qm))) / SF_IN_SCALING;
    (loss, dl_dqf * dqf * k)
}

fn splat_threat(g: &mut Grad, idx: &[u16], n: u8, d: &[f32; H]) {
    if d.iter().all(|x| *x == 0.0) { return; }
    for k in 0..H { g.threat_ft_bias[k] += d[k]; }
    for t in 0..n as usize {
        let f = idx[t] as usize;
        g.touch_threat(f);
        let row = &mut g.threat_ft[f * H..f * H + H];
        for k in 0..H { row[k] += d[k]; }
    }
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

/// One sample of the chosen objective. Gradients are summed, not averaged; the
/// caller divides by the batch size.
fn backward(model: &Model, board: &Board, cp: i16, result: f32, lambda: f32, mode: LossMode, g: &mut Grad) {
    let f = forward(model, board);
    let (us, them) = if f.stm_white { (&f.acc_w, &f.acc_b) } else { (&f.acc_b, &f.acc_w) };
    let dz = match mode {
        LossMode::Xent => {
            let y = target(cp, result, lambda, f.stm_white);
            let p = sigmoid(f.z);
            g.loss += xent(p, y);
            p - y
        }
        LossMode::Sf => {
            let cp_stm = if f.stm_white { cp as f32 } else { -(cp as f32) };
            let res_stm = if f.stm_white { result } else { 1.0 - result };
            let (loss, dz) = sf_loss_grad(f.z, cp_stm, res_stm, lambda);
            g.loss += loss;
            dz
        }
    };
    g.n += 1;

    let w2 = &model.l2[f.bucket * L3..(f.bucket + 1) * L3];
    let mut d_a3 = [0f32; L3];
    for m in 0..L3 {
        g.l2[f.bucket * L3 + m] += dz * f.h3[m];
        d_a3[m] = if f.a3[m] > 0.0 && f.a3[m] < 1.0 { dz * w2[m] } else { 0.0 };
        g.l3_bias[m] += d_a3[m];
    }
    g.l2_bias[f.bucket] += dz;
    let mut d_a2 = [0f32; L2];
    for n in 0..L2 {
        let mut d_h2 = 0.0f32;
        for m in 0..L3 {
            g.l3[n * L3 + m] += d_a3[m] * f.h2[n];
            d_h2 += model.l3[n * L3 + m] * d_a3[m];
        }
        d_a2[n] = if f.a2[n] > 0.0 && f.a2[n] < 1.0 { d_h2 } else { 0.0 };
        g.l1_bias[n] += d_a2[n];
    }
    {
        let (fu, nu, fth, nth) = if f.stm_white { (&f.feat.white, f.feat.nw, &f.feat.black, f.feat.nb) } else { (&f.feat.black, f.feat.nb, &f.feat.white, f.feat.nw) };
        for t in 0..nu as usize { g.psq[fu[t] as usize * OB + f.bucket] += 0.5 * dz; g.psq_s[fu[t] as usize % FACT] += 0.5 * dz; }
        for t in 0..nth as usize { g.psq[fth[t] as usize * OB + f.bucket] -= 0.5 * dz; g.psq_s[fth[t] as usize % FACT] -= 0.5 * dz; }
    }
    let mut d_h = [0f32; L1IN];
    for j in 0..(L1IN) {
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
    let live = |x: f32| x > 0.0 && x < 1.0;
    for k in 0..H / 2 {
        let m = k + H / 2;
        let (ua, ub) = (crelu(us[k]), crelu(us[m]));
        let (ta, tb) = (crelu(them[k]), crelu(them[m]));
        let dua = if live(us[k]) { d_h[k] * ub } else { 0.0 };
        let dub = if live(us[m]) { d_h[k] * ua } else { 0.0 };
        let dta = if live(them[k]) { d_h[H / 2 + k] * tb } else { 0.0 };
        let dtb = if live(them[m]) { d_h[H / 2 + k] * ta } else { 0.0 };
        if f.stm_white {
            d_white[k] = dua; d_white[m] = dub;
            d_black[k] = dta; d_black[m] = dtb;
        } else {
            d_black[k] = dua; d_black[m] = dub;
            d_white[k] = dta; d_white[m] = dtb;
        }
    }
    splat(g, model.factor, &f.feat.white, f.feat.nw, &d_white);
    splat(g, model.factor, &f.feat.black, f.feat.nb, &d_black);
    splat_threat(g, &f.feat.threat.white, f.feat.threat.nw, &d_white);
    splat_threat(g, &f.feat.threat.black, f.feat.threat.nb, &d_black);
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
/// the FEN board field so counting a row never builds a `Board`.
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

/// A drawn game is `Draw`; otherwise `Material` when the board is at least three
/// pawns imbalanced, else `Normal`. The groups are disjoint so the draw cap and
/// the material floor can both be enforced.
fn category(fen: &str, result: u8) -> Cat {
    if result == 1 {
        Cat::Draw
    } else if material_white(fen).abs() >= 3 {
        Cat::Material
    } else {
        Cat::Normal
    }
}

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

/// Label hygiene (K4): set from CLI in train(); defaults reproduce the
/// historical behaviour exactly (clip at the long-standing 1500).
static CLIP_CP: AtomicI32 = AtomicI32::new(1500);
static DROP_CP: AtomicI32 = AtomicI32::new(0);
static DROP_CHECK: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
struct Sampling { p_mat: f64, p_draw: f64, p_norm: f64 }

impl Sampling {
    fn keep_all() -> Self { Self { p_mat: 1.0, p_draw: 1.0, p_norm: 1.0 } }
    fn prob(&self, c: Cat) -> f64 {
        match c {
            Cat::Material => self.p_mat,
            Cat::Draw => self.p_draw,
            Cat::Normal => self.p_norm,
        }
    }
}

/// Keep every material position (rare and the signal the net must learn) and
/// downsample draws and balanced positions so material is `target_mat` of an
/// epoch and draws at most `target_draw`. Counts are taken after the per-source
/// game thinning, so the result is the mix that is actually trained on.
fn plan_sampling(total: CatCounts, target_mat: f64, target_draw: f64) -> Sampling {
    let (m, d, n) = (total.mat as f64, total.draw as f64, total.norm as f64);
    if m <= 0.0 {
        return Sampling::keep_all();
    }
    // Keeping all material fixes the epoch size at m / target_mat.
    let epoch = m / target_mat.max(1e-6);
    let draw_keep = (target_draw * epoch).min(d).max(0.0);
    let p_draw = if d > 0.0 { draw_keep / d } else { 0.0 };
    let norm_keep = (epoch - m - draw_keep).max(0.0).min(n);
    let p_norm = if n > 0.0 { norm_keep / n } else { 0.0 };
    Sampling { p_mat: 1.0, p_draw, p_norm }
}

/// A candidate may not lose more than `tol` (relative) on any source compared
/// with the best accepted net for that source. This stops a gain on one data
/// set from cancelling a regression on another.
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

/// One input file on the command line: `path[@keep[@draw_keep]]`.
struct Source {
    path: String,
    keep: f64,
    draw_keep: f64,
}

fn parse_source(spec: &str, default_keep: f64) -> Source {
    let mut it = spec.split('@');
    let path = it.next().unwrap_or("").to_string();
    let frac = |v: Option<&str>, default: f64, what: &str| -> f64 {
        match v {
            None | Some("") => default,
            Some(t) => match t.parse::<f64>() {
                Ok(x) if (0.0..=1.0).contains(&x) => x,
                _ => die(&format!("{what} in '{spec}' must be a number from 0 to 1")),
            },
        }
    };
    let keep = frac(it.next(), default_keep, "keep fraction");
    let draw_keep = frac(it.next(), 1.0, "draw keep fraction");
    if path.is_empty() { die(&format!("empty file name in '{spec}'")); }
    if it.next().is_some() { die(&format!("too many @ parts in '{spec}'")); }
    Source { path, keep, draw_keep }
}

/// Deterministic coin: true with probability `frac`, decided by hashing `h`.
fn keep_hash(h: u64, frac: f64) -> bool {
    frac >= 1.0 || ((mix64(h) % 10_000) as f64) < frac * 10_000.0
}

/// What was kept from one file, for the mix report.
#[derive(Default, Clone, Copy)]
struct MixStats {
    train: usize,
    val: usize,
    draws: usize,
    big: usize,
    cats: CatCounts,
}

/// Reads one TSV a row at a time and applies the same game split on every pass,
/// so the held-out games never move between training and validation. Only the
/// current line is held, so memory does not depend on the size of the file.
///
/// Rows of one game are adjacent and the move number keeps rising, so a drop in
/// the move number or a change of result starts a new game. One game in twenty
/// is held out whole, which keeps near-duplicate positions out of validation.
///
/// `keep` drops whole games (by hash of the game number), so a kept game stays
/// whole and the validation split is unaffected in kind. `draw_keep` thins only
/// the drawn-game rows of the training half; validation keeps its true mix. The
/// category/draw thinning is salted by `epoch`, so each epoch trains on a fresh
/// sample while the game split (and therefore validation) stays fixed.
/// `src` salts every hash so two files never share a split pattern, while file 0
/// splits exactly as a single-file run always did.
struct RowReader {
    rd: Box<dyn BufRead + Send>,
    // Decompressor child for .zst sources; killed/reaped on drop. None for plain TSV.
    child: Option<Child>,
    line: String,
    limit: usize,
    src: u8,
    keep: f64,
    draw_keep: f64,
    sampling: Sampling,
    epoch: u64,
    seen: usize,
    game: u64,
    prev_move: u32,
    prev_result: u8,
    skipped: usize,
    stats: MixStats,
}

/// What `RowReader::advance` found; the FEN itself is still in the reader's line
/// buffer, so a row that is only counted costs no allocation.
struct Row {
    is_val: bool,
    cp: i16,
    result: u8,
    fen_len: usize,
}

/// Streams a .zst file to stdout chunk by chunk (the trainer's stdin side).
/// BrokenPipe simply means the trainer stopped early (--limit); exit quietly.
const ZSTD_CAT_PY: &str = r##"
import os, sys
try:
    import zstandard
except ImportError:
    sys.stderr.write("zstandard module missing: pip install zstandard\n")
    raise SystemExit(4)
src = open(sys.argv[1], "rb")
dec = zstandard.ZstdDecompressor().stream_reader(src)
try:
    while True:
        chunk = dec.read(1 << 20)
        if not chunk:
            break
        view = memoryview(chunk)
        while view:
            view = view[os.write(1, view):]
except BrokenPipeError:
    pass
"##;

impl Drop for RowReader {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl RowReader {
    fn open(path: &Path, limit: usize, src: u8, keep: f64, draw_keep: f64, sampling: Sampling, epoch: u64) -> Self {
        // .zst sources stream through a python zstandard decompressor child so
        // the full corpus fits on disk compressed (~4-5x smaller than TSV).
        // Set ROOK_ZSTD_PYTHON to the interpreter if "python" is not on PATH.
        let (rd, child): (Box<dyn BufRead + Send>, Option<Child>) =
            if path.extension().and_then(|e| e.to_str()) == Some("zst") {
                let python = std::env::var("ROOK_ZSTD_PYTHON").unwrap_or_else(|_| "python".to_string());
                let mut child = Command::new(&python)
                    .args(["-c", ZSTD_CAT_PY, &path.to_string_lossy()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit())
                    .spawn()
                    .unwrap_or_else(|e| die(&format!("cannot start zstd decompressor ({python}) for {}: {e}; set ROOK_ZSTD_PYTHON", path.display())));
                let stdout = child.stdout.take().expect("decompressor stdout");
                (Box::new(BufReader::with_capacity(1 << 20, stdout)), Some(child))
            } else {
                let f = File::open(path).unwrap_or_else(|e| die(&format!("cannot open {}: {e}", path.display())));
                (Box::new(BufReader::with_capacity(1 << 20, f)), None)
            };
        Self {
            rd,
            child,
            line: String::with_capacity(256),
            limit, src, keep, draw_keep, sampling, epoch,
            seen: 0, game: 0, prev_move: 0, prev_result: 255,
            skipped: 0, stats: MixStats::default(),
        }
    }

    /// Salt for the training-row (category/draw) thinning. It is derived from the
    /// epoch so each epoch draws a different subset instead of replaying the same
    /// one forever. The game-level `keep` and the `is_val` split stay unsalted, so
    /// the validation games remain disjoint from training.
    #[inline]
    fn epoch_salt(&self) -> u64 {
        mix64(self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Next kept row, or None at the end of the file or at `limit` rows.
    fn advance(&mut self) -> Option<Row> {
        loop {
            self.line.clear();
            match self.rd.read_line(&mut self.line) {
                Ok(0) => return None,
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => { self.skipped += 1; continue; }
                Err(_) => return None,
            }
            let line = self.line.trim_end_matches(['\r', '\n', ' ']);
            if line.is_empty() { continue; }
            if self.limit != 0 && self.seen >= self.limit { return None; }
            self.seen += 1;
            let mut parts = line.split('\t');
            let Some(fen) = parts.next() else { self.skipped += 1; continue };
            let Some(cp_s) = parts.next() else { self.skipped += 1; continue };
            let Ok(cp) = cp_s.trim().parse::<f32>() else { self.skipped += 1; continue };
            let Some(result) = parts.next().and_then(parse_result) else { self.skipped += 1; continue };
            if !fen.contains('/') { self.skipped += 1; continue; }
            let mv = fen.rsplit(' ').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(0);
            if mv < self.prev_move || result != self.prev_result { self.game += 1; }
            self.prev_move = mv;
            self.prev_result = result;
            if !keep_hash(self.game ^ 0x6B33_7A11 ^ ((self.src as u64) << 40), self.keep) { continue; }
            let is_val = mix64(self.game ^ 0xC0FF_EE00 ^ ((self.src as u64) << 48)) % 20 == 0;
            let cat = category(fen, result);
            if !is_val {
                if result == 1
                    && !keep_hash((self.seen as u64) ^ 0xD2A3_9C57 ^ ((self.src as u64) << 40) ^ self.epoch_salt(), self.draw_keep)
                {
                    continue;
                }
                // Category mix: keep every decisive-material row, cap draws and
                // balanced rows. Only the training half is thinned; validation
                // keeps each source's true mix. The epoch salt resamples this every
                // epoch; the game split above does not, so validation stays fixed.
                if !keep_hash((self.seen as u64) ^ 0x0CA7_5EED ^ ((self.src as u64) << 40) ^ self.epoch_salt(), self.sampling.prob(cat)) {
                    continue;
                }
            }
            if !is_val {
                let drop_cp = DROP_CP.load(Ordering::Relaxed);
                if drop_cp > 0 && cp.abs() > drop_cp as f32 { self.skipped += 1; continue; }
                if DROP_CHECK.load(Ordering::Relaxed)
                    && Board::from_str(fen).map(|bd| *bd.checkers() != chess::BitBoard(0)).unwrap_or(false)
                {
                    self.skipped += 1;
                    continue;
                }
            }
            let clip = CLIP_CP.load(Ordering::Relaxed) as f32;
            let cp = cp.round().clamp(-clip, clip) as i16;
            if result == 1 { self.stats.draws += 1; }
            if cp.abs() >= 300 { self.stats.big += 1; }
            if is_val {
                self.stats.val += 1;
            } else {
                self.stats.train += 1;
                self.stats.cats.bump(cat);
            }
            return Some(Row { is_val, cp, result, fen_len: fen.len() });
        }
    }

    /// The owned sample for the row `advance` just returned.
    fn sample(&self, row: &Row) -> Sample {
        Sample { fen: self.line[..row.fen_len].to_string(), cp: row.cp, result: row.result, src: self.src }
    }
}

/// One pass over a source: counts what is kept and holds a bounded, uniformly
/// sampled validation set (`val_cap` rows, 0 = all). Training rows are never stored.
fn scan_source(path: &Path, limit: usize, src: u8, keep: f64, draw_keep: f64, val_cap: usize, sampling: Sampling, rng: &mut Rng)
    -> (Vec<Sample>, usize, MixStats) {
    let mut rd = RowReader::open(path, limit, src, keep, draw_keep, sampling, 0);
    let mut val: Vec<Sample> = Vec::new();
    let mut val_seen = 0usize;
    while let Some(row) = rd.advance() {
        if !row.is_val { continue; }
        val_seen += 1;
        if val_cap == 0 || val.len() < val_cap {
            val.push(rd.sample(&row));
        } else {
            let j = rng.below(val_seen as u64) as usize;
            if j < val_cap { val[j] = rd.sample(&row); }
        }
    }
    (val, rd.skipped, rd.stats)
}

/// Whole-file loader, kept for the tests only: nothing outside them should hold a file in memory.
#[cfg(test)]
fn load_samples(path: &Path, limit: usize) -> (Vec<Sample>, Vec<Sample>, usize) {
    let mut rd = RowReader::open(path, limit, 0, 1.0, 1.0, Sampling::keep_all(), 0);
    let (mut train, mut val) = (Vec::new(), Vec::new());
    while let Some(row) = rd.advance() {
        if row.is_val { val.push(rd.sample(&row)); } else { train.push(rd.sample(&row)); }
    }
    (train, val, rd.skipped)
}

/// Stream one epoch and hand over full batches (the last one may be short).
///
/// All files are read side by side, each picked with probability proportional to
/// the training rows it has left (`counts`, from the first pass), so any stretch of
/// the epoch is a fair mix of the files rather than file one and then file two.
/// A bounded buffer then shuffles rows within a window of recent rows.
/// Memory is O(buffer + batch), independent of the TSV size.
fn stream_epoch<F>(
    sources: &[Source], counts: &[usize], limit: usize, batch_size: usize, buffer_size: usize,
    sampling: Sampling, epoch: u64, rng: &mut Rng, mut on_batch: F
) where F: FnMut(Vec<Sample>) {
    let cap = buffer_size.max(batch_size);
    let mut readers: Vec<RowReader> = sources
        .iter()
        .enumerate()
        .map(|(i, s)| RowReader::open(Path::new(&s.path), limit, i as u8, s.keep, s.draw_keep, sampling, epoch))
        .collect();
    let mut left: Vec<u64> = counts.iter().map(|&c| c as u64).collect();
    let mut alive = vec![true; readers.len()];
    let mut buf: Vec<Sample> = Vec::with_capacity(cap);
    let mut batch: Vec<Sample> = Vec::with_capacity(batch_size);
    loop {
        let total: u64 = (0..readers.len()).filter(|&i| alive[i]).map(|i| left[i].max(1)).sum();
        if total == 0 { break; }
        let mut pick = rng.below(total);
        let mut s = 0usize;
        for i in 0..readers.len() {
            if !alive[i] { continue; }
            let w = left[i].max(1);
            if pick < w { s = i; break; }
            pick -= w;
        }
        let Some(row) = readers[s].advance() else { alive[s] = false; continue };
        if row.is_val { continue; }
        left[s] = left[s].saturating_sub(1);
        let sample = readers[s].sample(&row);
        if buf.len() < cap {
            buf.push(sample);
        } else {
            let j = rng.below(buf.len() as u64) as usize;
            batch.push(std::mem::replace(&mut buf[j], sample));
            if batch.len() == batch_size {
                on_batch(std::mem::replace(&mut batch, Vec::with_capacity(batch_size)));
            }
        }
    }
    rng.shuffle(&mut buf);
    for sample in buf {
        batch.push(sample);
        if batch.len() == batch_size {
            on_batch(std::mem::replace(&mut batch, Vec::with_capacity(batch_size)));
        }
    }
    if !batch.is_empty() { on_batch(batch); }
}

/// Piece values the net assigns (cp, both wings averaged); expect about 300, 500, 900, 300.
/// Also returns the worst deviation from a typical value and how many cases are too
/// weak or the wrong sign. Only a net that passes all four gates may be promoted.
fn material_probe(net: &Network) -> (String, i32, usize) {
    // Start position with the listed (row, file) squares emptied; row 0 is rank 8.
    fn fen(drop: &[(usize, usize)]) -> String {
        let mut g: Vec<Vec<char>> = ["rnbqkbnr", "pppppppp", "........", "........", "........", "........", "PPPPPPPP", "RNBQKBNR"]
            .iter().map(|r| r.chars().collect()).collect();
        for &(r, f) in drop { g[r][f] = '.'; }
        let rows: Vec<String> = g.iter().map(|r| {
            let (mut s, mut e) = (String::new(), 0);
            for &c in r {
                if c == '.' { e += 1; } else { if e > 0 { s.push_str(&e.to_string()); e = 0; } s.push(c); }
            }
            if e > 0 { s.push_str(&e.to_string()); }
            s
        }).collect();
        format!("{} w - - 0 1", rows.join("/"))
    }
    let eval = |f: &str| -> Option<i32> {
        let b = Board::from_str(f).ok()?;
        Some(net.cp_white(&net.refresh(&b), b.side_to_move(), nnue::out_bucket(&b)))
    };
    // Value of a piece = (Black loses it - White loses it) / 2, averaged over both wings:
    // cancels the tempo bias and the symmetry of any single square.
    let value = |sets: &[Vec<(usize, usize)>]| -> Option<i32> {
        let mut tot = 0;
        for set in sets {
            let mirrored: Vec<(usize, usize)> = set.iter().map(|&(r, f)| (7 - r, f)).collect();
            tot += (eval(&fen(set))? - eval(&fen(&mirrored))?) / 2;
        }
        Some(tot / sets.len() as i32)
    };
    let cases: Vec<(&str, Vec<Vec<(usize, usize)>>, i32, i32)> = vec![
        ("N", vec![vec![(0, 1)], vec![(0, 6)]], 300, 180),
        ("R", vec![vec![(0, 0)], vec![(0, 7)]], 500, 300),
        ("Q", vec![vec![(0, 3)]], 900, 600),
        ("3P", vec![vec![(1, 5), (1, 6), (1, 7)], vec![(1, 0), (1, 1), (1, 2)]], 300, 150),
    ];
    let mut out = vec![format!("start {:+}", eval(&fen(&[])).unwrap_or(0))];
    let (mut worst, mut weak) = (0i32, 0usize);
    for (name, sets, expect, min_abs) in &cases {
        match value(sets) {
            Some(v) => {
                worst = worst.max((v - expect).abs());
                if v <= 0 || v.abs() < *min_abs { weak += 1; }
                out.push(format!("{name} {v:+}"));
            }
            None => { weak += 1; out.push(format!("{name} ?")); }
        }
    }
    (out.join("  "), worst, weak)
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
        let y = target(s.cp, s.result_f(), lambda, white);
        loss += (xent(nnue::win_from_cp(pred_stm), y) - xent(y, y)) as f64;
    }
    if n == 0.0 { return Score { mae: f64::MAX, sign: 0.0, loss: f64::MAX }; }
    Score { mae: err / n, sign: if sign_n == 0.0 { 0.0 } else { sign_hit / sign_n }, loss: loss / n }
}

struct Opt {
    specs: Vec<String>,
    keep_frac: f64,
    target_mat: f64,
    target_draw: f64,
    val_tol: f64,
    val_cap: usize,
    out: String,
    init: Option<String>,
    epochs: usize,
    lr: f32,
    batch: usize,
    shuffle_buffer: usize,
    lambda: f32,
    lambda_start: Option<f32>,
    lambda_end: Option<f32>,
    wd: f32,
    limit: usize,
    threads: usize,
    seed: u64,
    factor: bool,
    loss: LossMode,
    force_save: bool,
    clip_cp: i32,
    drop_cp: i32,
    drop_check: bool,
    freeze_old_half: usize,
    freeze_head: bool,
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
        specs: Vec::new(),
        keep_frac: 1.0,
        target_mat: 0.12,
        target_draw: 0.35,
        val_tol: 0.05,
        val_cap: 50_000,
        out: "nnue.bin".into(),
        init: None,
        epochs: 8,
        lr: 1e-3,
        batch: 4096,
        shuffle_buffer: 262_144,
        lambda: 0.9,
        lambda_start: None,
        lambda_end: None,
        wd: 1e-4,
        limit: 0,
        threads: thread::available_parallelism().map(|n| n.get().saturating_sub(1)).unwrap_or(3).clamp(1, 64),
        seed: 1,
        factor: true,
        loss: LossMode::Xent,
        force_save: false,
        clip_cp: 1500,
        drop_cp: 0,
        drop_check: false,
        freeze_old_half: 0,
        freeze_head: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { eprintln!("{USAGE}"); std::process::exit(0); }
            "--out" => opt.out = flag(args, &mut i, "--out"),
            "--init" => opt.init = Some(flag(args, &mut i, "--init")),
            "--epochs" => opt.epochs = flag(args, &mut i, "--epochs"),
            "--lr" => opt.lr = flag(args, &mut i, "--lr"),
            "--batch" => opt.batch = flag(args, &mut i, "--batch"),
            "--shuffle-buffer" => opt.shuffle_buffer = flag(args, &mut i, "--shuffle-buffer"),
            "--lambda" => opt.lambda = flag(args, &mut i, "--lambda"),
            "--lambda-start" => opt.lambda_start = Some(flag(args, &mut i, "--lambda-start")),
            "--lambda-end" => opt.lambda_end = Some(flag(args, &mut i, "--lambda-end")),
            "--wd" => opt.wd = flag(args, &mut i, "--wd"),
            "--limit" => opt.limit = flag(args, &mut i, "--limit"),
            "--keep-frac" => opt.keep_frac = flag(args, &mut i, "--keep-frac"),
            "--target-mat" => opt.target_mat = flag(args, &mut i, "--target-mat"),
            "--target-draw" => opt.target_draw = flag(args, &mut i, "--target-draw"),
            "--val-tol" => opt.val_tol = flag(args, &mut i, "--val-tol"),
            "--val-cap" => opt.val_cap = flag(args, &mut i, "--val-cap"),
            "--threads" => opt.threads = flag(args, &mut i, "--threads"),
            "--seed" => opt.seed = flag(args, &mut i, "--seed"),
            "--loss" => {
                let v: String = flag(args, &mut i, "--loss");
                opt.loss = LossMode::parse(&v)
                    .unwrap_or_else(|| die(&format!("--loss must be 'xent' or 'sf', not '{v}'")));
            }
            "--force-save" => opt.force_save = true,
            "--no-factor" => opt.factor = false,
            "--clip-cp" => opt.clip_cp = flag(args, &mut i, "--clip-cp"),
            "--drop-cp" => opt.drop_cp = flag(args, &mut i, "--drop-cp"),
            "--drop-check" => opt.drop_check = true,
            "--freeze-old-half" => opt.freeze_old_half = flag(args, &mut i, "--freeze-old-half"),
            "--freeze-head" => opt.freeze_head = true,
            s if s.starts_with('-') => die(&format!("unknown option {s}")),
            s => opt.specs.push(s.to_string()),
        }
        i += 1;
    }
    if opt.specs.is_empty() { eprintln!("{USAGE}"); die("missing positions file"); }
    if !(0.0..=1.0).contains(&opt.keep_frac) { die("keep-frac must be between 0 and 1"); }
    if opt.target_mat <= 0.0 || opt.target_mat > 1.0 { die("target-mat must be in (0, 1]"); }
    if !(0.0..=1.0).contains(&opt.target_draw) { die("target-draw must be between 0 and 1"); }
    if opt.target_mat + opt.target_draw > 0.98 { die("target-mat + target-draw leaves no room for normal positions"); }
    if !(0.0..=0.1).contains(&opt.val_tol) { die("val-tol must be between 0 and 0.1"); }
    if !(100..=1500).contains(&opt.clip_cp) { die("clip-cp must be between 100 and 1500"); }
    if !(0..=3000).contains(&opt.drop_cp) { die("drop-cp must be between 0 and 3000"); }
    if opt.freeze_old_half * 2 > H { die("freeze-old-half must be <= H/2"); }
    if opt.epochs == 0 || opt.batch == 0 || opt.threads == 0 || opt.shuffle_buffer == 0 { die("epochs, batch, shuffle-buffer and threads must be at least 1"); }
    if !(0.0..=1.0).contains(&opt.lambda) { die("lambda must be between 0 and 1"); }
    if let Some(v) = opt.lambda_start { if !(0.0..=1.0).contains(&v) { die("lambda-start must be between 0 and 1"); } }
    if let Some(v) = opt.lambda_end { if !(0.0..=1.0).contains(&v) { die("lambda-end must be between 0 and 1"); } }
    opt
}

/// Effective lambda at a training step: linear schedule from lambda_start
/// to lambda_end over the whole run when both are set, else constant lambda.
fn lambda_at(lambda: f32, start: Option<f32>, end: Option<f32>, step: u32, total: u32) -> f32 {
    match (start, end) {
        (Some(s), Some(e)) => {
            let f = (step as f32 / total.max(1) as f32).min(1.0);
            s + (e - s) * f
        }
        _ => lambda,
    }
}

fn consume_batch(model: &mut Model, grads: &mut [Grad], samples: &[Sample], lambda: f32, mode: LossMode, lr: f32, step: u32, wd: f32) -> f32 {
    if samples.is_empty() { return 0.0; }
    let nt = grads.len().min(samples.len()).max(1);
    let chunk = (samples.len() + nt - 1) / nt;
    let used = samples.chunks(chunk).len();
    thread::scope(|scope| {
        for (g, slice) in grads.iter_mut().zip(samples.chunks(chunk)) {
            let model = &*model;
            scope.spawn(move || {
                g.zero();
                for s in slice {
                    let Ok(board) = Board::from_str(&s.fen) else { continue };
                    backward(model, &board, s.cp, s.result_f(), lambda, mode, g);
                }
            });
        }
    });
    model.step(&mut grads[..used], lr, step, wd, nt)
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
    eprintln!("started parsing...");
    let opt = parse_args(args);
    CLIP_CP.store(opt.clip_cp, Ordering::Relaxed);
    DROP_CP.store(opt.drop_cp, Ordering::Relaxed);
    DROP_CHECK.store(opt.drop_check, Ordering::Relaxed);
    eprintln!("label hygiene: clip_cp {} drop_cp {} drop_check {}", opt.clip_cp, opt.drop_cp, opt.drop_check);
    eprintln!(
        "HalfKA NNUE  inputs {INPUTS}  hidden {H}  l2 {L2}  out buckets {OB}  factorizer {}  lambda {}  loss {}  threads {}  batch {}  shuffle-buffer {}",
        if opt.factor { "on" } else { "off" }, opt.lambda,
        match opt.loss { LossMode::Xent => "xent", LossMode::Sf => "sf" },
        opt.threads, opt.batch, opt.shuffle_buffer
    );
    let t0 = Instant::now();
    let sources: Vec<Source> = opt.specs.iter().map(|sp| parse_source(sp, opt.keep_frac)).collect();
    if sources.len() > 255 { die("at most 255 positions files"); }

    // Pass 1: count training rows and keep only a bounded validation sample per file.
    // Training FEN strings are deliberately NOT kept in memory. Files are scanned
    // side by side, one thread each, and no row is allocated unless it is kept.
    let (scan_limit, val_cap, seed) = (opt.limit, opt.val_cap, opt.seed);
    let scans: Vec<(Vec<Sample>, usize, MixStats, f32)> = thread::scope(|scope| {
        let handles: Vec<_> = sources.iter().enumerate().map(|(i, src)| {
            scope.spawn(move || {
                let st = Instant::now();
                let mut rng = Rng(seed ^ 0x7135_9A2B_4C6D_8E01 ^ ((i as u64) << 32));
                let (val, sk, ms) = scan_source(Path::new(&src.path), scan_limit, i as u8, src.keep, src.draw_keep, val_cap, Sampling::keep_all(), &mut rng);
                (val, sk, ms, st.elapsed().as_secs_f32())
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| die("a scan thread panicked"))).collect()
    });
    let mut val_sets: Vec<(String, Vec<Sample>)> = Vec::new();
    let mut per_source: Vec<MixStats> = Vec::new();
    let mut totals = CatCounts::default();
    let mut skipped = 0usize;
    for (i, (src, (val, sk, ms, secs))) in sources.iter().zip(scans).enumerate() {
        let total = (ms.train + ms.val).max(1) as f32;
        eprintln!(
            "source {} {}  keep {:.2}  draw-keep {:.2}  kept {} train + {} val ({} sampled)  material {:.1}%  draw {:.1}%  |cp|>=300 {:.1}%  ({} skipped, {:.1}s)",
            i + 1, src.path, src.keep, src.draw_keep, ms.train, ms.val, val.len(),
            100.0 * ms.cats.mat as f32 / total, 100.0 * ms.draws as f32 / total,
            100.0 * ms.big as f32 / total, sk, secs
        );
        totals.mat += ms.cats.mat as u64;
        totals.draw += ms.cats.draw as u64;
        totals.norm += ms.cats.norm as u64;
        skipped += sk;
        val_sets.push((src.path.clone(), val));
        per_source.push(ms);
    }
    let sampling = plan_sampling(totals, opt.target_mat, opt.target_draw);
    let kept = |c: &MixStats| {
        c.cats.mat as f64 * sampling.p_mat
            + c.cats.draw as f64 * sampling.p_draw
            + c.cats.norm as f64 * sampling.p_norm
    };
    let kept_total = per_source.iter().map(kept).sum::<f64>().max(1.0);
    let kept_mat: f64 = per_source.iter().map(|c| c.cats.mat as f64 * sampling.p_mat).sum();
    let kept_draw: f64 = per_source.iter().map(|c| c.cats.draw as f64 * sampling.p_draw).sum();
    let kept_norm: f64 = per_source.iter().map(|c| c.cats.norm as f64 * sampling.p_norm).sum();
    eprintln!(
        "category keep: material {:.1}%  draw {:.1}%  normal {:.1}%  (targets mat {:.0}% draw {:.0}%)  epoch ~{:.1}M rows",
        100.0 * kept_mat / kept_total, 100.0 * kept_draw / kept_total, 100.0 * kept_norm / kept_total,
        100.0 * opt.target_mat, 100.0 * opt.target_draw, kept_total / 1e6
    );
    let counts: Vec<usize> = per_source.iter().map(|c| kept(c).round() as usize).collect();
    let train_count: usize = counts.iter().sum();
    let val_total: usize = val_sets.iter().map(|e| e.1.len()).sum();
    eprintln!(
        "indexed {} training and {} validation positions ({} retained for validation, {} skipped) in {:.1}s",
        train_count, val_total, val_total, skipped, t0.elapsed().as_secs_f32()
    );
    if train_count == 0 { die("no usable training rows"); }

    let mut model = Model::new(opt.seed, opt.factor);
    if let Some(init) = &opt.init {
        let net = Network::load(Path::new(init))
            .unwrap_or_else(|e| die(&format!("cannot warm-start from {init}: {e}")));
        let w = net.export_floats();
        // The saved net stores the folded feature and PSQ tables, so train with
        // the shared decomposition off and keep the folded tables as they are.
        model.factor = false;
        model.shared.fill(0.0);
        model.psq_s.fill(0.0);
        model.ft = w.ft;
        model.ft_bias = w.ft_bias;
        model.threat_ft = w.threat_ft;
        model.threat_ft_bias = w.threat_ft_bias;
        model.l1 = w.l1;
        model.l1_bias = w.l1_bias;
        model.l3 = w.l3;
        model.l3_bias = w.l3_bias;
        model.l2 = w.l2;
        model.l2_bias = w.l2_bias;
        model.psq = w.psq;
        eprintln!("warm start from {init} (shared factorizer off, folded tables loaded)");
    }
    if opt.freeze_old_half > 0 {
        model.freeze_old(opt.freeze_old_half, opt.freeze_head);
        eprintln!("freeze-old active: old_half={} freeze_head={} (old positions restored every step)", opt.freeze_old_half, opt.freeze_head);
    }
    let mut grads: Vec<Grad> = (0..opt.threads).map(|_| Grad::new()).collect();

    // Seed the Pareto gate with the starting net so a warm-start run can never
    // promote a checkpoint that regresses *any* source relative to where it
    // began. Without this, `best_src` starts at MAX and the first epoch passes
    // the gate no matter what it does -- which is how a low-LR fine-tune once
    // "improved" its training corpus while getting worse everywhere else.
    let mut best_src = vec![f64::MAX; val_sets.len()];
    let (mut best_good, mut saved_good) = (f64::MAX, false);
    let mut best_fallback = f64::MAX;
    if opt.init.is_some() {
        let start = model.quantize();
        let mut start_losses: Vec<Option<f64>> = Vec::with_capacity(val_sets.len());
        for (name, set) in &val_sets {
            if set.is_empty() {
                start_losses.push(None);
                continue;
            }
            let sc = validate(&start, set, opt.lambda_end.unwrap_or(opt.lambda));
            eprintln!("baseline [{name}]  val loss {:.4}  mae {:.1} cp  sign {:.1}%", sc.loss, sc.mae, sc.sign * 100.0);
            if sc.loss.is_finite() {
                start_losses.push(Some(sc.loss));
            } else {
                start_losses.push(None);
            }
        }
        for (i, loss) in start_losses.iter().enumerate() {
            if let Some(loss) = loss {
                best_src[i] = *loss;
            }
        }
        best_good = selection_score(&start_losses, 0);
        best_fallback = best_good;
        eprintln!("baseline selection score {best_good:.4} (a checkpoint must beat this to be written)");
    }
    let mut step = 0u32;
    let ckpt_steps: u32 = std::env::var("ROOK_CKPT_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50_000);
    let steps_per_epoch = ((train_count + opt.batch - 1) / opt.batch) as u32;
    let total_steps = steps_per_epoch.saturating_mul(opt.epochs as u32);
    for epoch in 1..=opt.epochs {
        let epoch_t = Instant::now();
        let mut loss_sum = 0.0f64;
        let mut loss_n = 0usize;
        let mut done = 0usize;
        let mut lr = opt.lr;
        // A reader thread parses, thins and shuffles the next batches while this
        // thread trains on the current one.
        let (tx, rx) = mpsc::sync_channel::<Vec<Sample>>(PREFETCH_BATCHES);
        let mut rng = Rng(opt.seed ^ 0xA5A5_A5A5_1234_5678 ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        thread::scope(|scope| {
            let (sources, counts) = (&sources, &counts);
            let (limit, batch_size, buffer) = (opt.limit, opt.batch, opt.shuffle_buffer);
            scope.spawn(move || {
                stream_epoch(sources, counts, limit, batch_size, buffer, sampling, epoch as u64, &mut rng, |batch| {
                    let _ = tx.send(batch);
                });
            });
            for batch in rx {
                step += 1;
                lr = lr_at(opt.lr, step, total_steps);
                let eff_lambda = lambda_at(opt.lambda, opt.lambda_start, opt.lambda_end, step, total_steps);
                let loss = consume_batch(&mut model, &mut grads, &batch, eff_lambda, opt.loss, lr, step, opt.wd);
                loss_sum += loss as f64;
                loss_n += 1;
                done += batch.len();
                if loss_n % 50 == 0 || done >= train_count {
                    let rate = done as f32 / epoch_t.elapsed().as_secs_f32().max(0.001);
                    eprintln!(
                        "epoch {epoch}/{}  {done}/{}  loss {:.4}  {:.0} pos/s  lr {lr:.5}",
                        opt.epochs, train_count, loss_sum / loss_n.max(1) as f64, rate
                    );
                }
                // Periodic unvalidated checkpoint ("<out>.last") so a long run
                // can be paused/killed and resumed with --init without losing
                // a whole epoch. ROOK_CKPT_STEPS=0 disables; default 50000
                // steps (~200M rows at batch 4096, roughly hourly).
                if ckpt_steps > 0 && step % ckpt_steps == 0 {
                    let last_path = format!("{}.last", opt.out);
                    model.quantize().save(Path::new(&last_path))
                        .unwrap_or_else(|e| die(&format!("checkpoint save failed: {e}")));
                    eprintln!("epoch {epoch} step {step} checkpoint {last_path} (resume with --init {last_path})");
                }
            }
        });
        let net = model.quantize();
        if val_total == 0 {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("epoch {epoch} wrote {} (no validation split)", opt.out);
            continue;
        }
        let mut src_losses: Vec<Option<f64>> = Vec::with_capacity(val_sets.len());
        let (mut loss_sum_v, mut mae_sum_v, mut sign_sum_v, mut used) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (name, set) in &val_sets {
            if set.is_empty() {
                src_losses.push(None);
                continue;
            }
            let sc = validate(&net, set, opt.lambda_end.unwrap_or(opt.lambda));
            eprintln!(
                "epoch {epoch}  [{name}]  val loss {:.4}  mae {:.1} cp  sign {:.1}%  ({} held-out positions)",
                sc.loss, sc.mae, sc.sign * 100.0, set.len()
            );
            src_losses.push(Some(sc.loss));
            loss_sum_v += sc.loss;
            mae_sum_v += sc.mae;
            sign_sum_v += sc.sign;
            used += 1.0;
        }
        if used == 0.0 {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            eprintln!("epoch {epoch} wrote {} (no validation split)", opt.out);
            continue;
        }
        let (vloss, vmae) = (loss_sum_v / used, mae_sum_v / used);
        let (probe_line, worst, weak) = material_probe(&net);
        let sel = selection_score(&src_losses, 0);
        let probe_ok = weak == 0;
        let no_regression = pareto_ok(&src_losses, &best_src, opt.val_tol);
        eprintln!(
            "epoch {epoch}  train loss {:.4}  mean val loss {vloss:.4}  mean mae {vmae:.1} cp  sign {:.1}%  (lr {lr:.5})  score {sel:.4}",
            loss_sum / loss_n.max(1) as f64, sign_sum_v / used * 100.0
        );
        eprintln!("epoch {epoch}  material probe: {probe_line}   worst dev {worst}cp, {weak} weak");
        // `--force-save` writes the final epoch no matter what the gate thinks.
        // Experiments that change the objective (e.g. `--loss sf`) are judged by
        // matches, not by the cross-entropy ruler the gate uses, so the gate can
        // otherwise discard the very net we want to play with.
        if opt.force_save {
            net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
            best_good = sel;
            saved_good = true;
            eprintln!("wrote {}  (forced save, score {sel:.4}, mae {vmae:.1} cp)", opt.out);
        } else if probe_ok && no_regression {
            // A net is promoted only when it learns material and does not regress
            // any source. Probe-failing nets are kept as a fallback only until the
            // first net that passes both gates appears.
            if sel < best_good {
                net.save(Path::new(&opt.out)).unwrap_or_else(|e| die(&format!("save failed: {e}")));
                best_good = sel;
                saved_good = true;
                for (i, loss) in src_losses.iter().enumerate() {
                    if let Some(loss) = loss {
                        best_src[i] = best_src[i].min(*loss);
                    }
                }
                eprintln!(
                    "wrote {}  (probe ok, no source regressed, score {best_good:.4}, mae {vmae:.1} cp)",
                    opt.out
                );
            }
        } else if opt.init.is_none() && !saved_good && sel < best_fallback {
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
        eprintln!(
            "done in {:.1} min. best multi-source score {best_good:.4}. weights in {}",
            t0.elapsed().as_secs_f32() / 60.0, opt.out
        );
    } else if opt.init.is_some() && best_fallback.is_finite() {
        eprintln!(
            "no checkpoint beat the warm-start baseline (score {best_fallback:.4}); {init} left untouched",
            init = opt.init.as_deref().unwrap_or("the starting net")
        );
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
    let (mut lambda, mut limit, mut val_cap) = (0.9f32, 0usize, 50_000usize);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lambda" => lambda = flag(args, &mut i, "--lambda"),
            "--limit" => limit = flag(args, &mut i, "--limit"),
            "--val-cap" => val_cap = flag(args, &mut i, "--val-cap"),
            s if s.starts_with('-') => die(&format!("unknown option {s}")),
            s if path.is_none() => path = Some(s.to_string()),
            s if net_path.is_none() => net_path = Some(s.to_string()),
            _ => die("expected <positions.tsv> <nnue.bin>"),
        }
        i += 1;
    }
    let (Some(path), Some(net_path)) = (path, net_path) else { eprintln!("{USAGE}"); die("expected <positions.tsv> <nnue.bin>") };
    let net = Network::load(Path::new(&net_path)).unwrap_or_else(|e| die(&e));
    // Streams the file; only a capped, uniformly sampled validation set is kept (same
    // draw as the first file of a default-seed `train` run), never the training rows.
    let mut rng = Rng(1 ^ 0x7135_9A2B_4C6D_8E01);
    let (val, _, _) = scan_source(Path::new(&path), limit, 0, 1.0, 1.0, val_cap, Sampling::keep_all(), &mut rng);
    let n = val.len();
    let sc = validate(&net, &val, lambda);
    println!("{} held-out positions: val loss {:.4}  mae {:.1} cp  sign {:.1}%", n, sc.loss, sc.mae, sc.sign * 100.0);
    let (probe_line, worst, weak) = material_probe(&net);
    println!("material probe: {probe_line}   worst dev {worst}cp, {weak} weak");
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::MoveGen;

    #[test]
    fn category_prefers_draw_then_material() {
        // A draw stays a draw even when the board is imbalanced, because the draw
        // cap must be enforceable independently of the material floor.
        assert!(matches!(category("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 1), Cat::Draw));
        // A decisive balanced game is normal, one or two pawns too.
        assert!(matches!(category("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 0), Cat::Normal));
        assert!(matches!(category("rnbqkbnr/pppppppp/8/8/8/8/PPP1PPPP/RNBQKBNR w - - 0 1", 2), Cat::Normal));
        // Three pawns or a piece is material.
        assert!(matches!(category("rnbqkbnr/pp3ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 0), Cat::Material));
        assert!(matches!(category("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", 2), Cat::Material));
    }

    #[test]
    fn sampling_plan_hits_the_requested_mix() {
        let total = CatCounts { mat: 1_000, draw: 10_000, norm: 20_000 };
        let s = plan_sampling(total, 0.12, 0.35);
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
        let only_normal = plan_sampling(CatCounts { mat: 0, draw: 0, norm: 50 }, 0.12, 0.35);
        assert!((only_normal.p_norm - 1.0).abs() < 1e-12);
        // Draws alone are capped, and a missing normal pool simply leaves the
        // epoch smaller instead of inventing rows.
        let no_normal = plan_sampling(CatCounts { mat: 100, draw: 10_000, norm: 0 }, 0.12, 0.35);
        assert!((no_normal.p_draw - (0.35 * 100.0 / 0.12 / 10_000.0)).abs() < 1e-12);
        assert_eq!(no_normal.p_norm, 0.0);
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
    fn one_position_loss_drops() {
        for factor in [true, false] {
            let mut model = Model::new(7, factor);
            let board = Board::default();
            let mut grads = [Grad::new()];
            backward(&model, &board, 400, 1.0, 1.0, LossMode::Xent, &mut grads[0]);
            let loss0 = grads[0].loss;
            for step in 1..=40u32 {
                grads[0].zero();
                backward(&model, &board, 400, 1.0, 1.0, LossMode::Xent, &mut grads[0]);
                model.step(&mut grads, 0.05, step, 0.0, 1);
            }
            grads[0].zero();
            backward(&model, &board, 400, 1.0, 1.0, LossMode::Xent, &mut grads[0]);
            let loss = grads[0].loss;
            assert!(loss < loss0 * 0.5, "factor {factor}: loss {loss} did not fall from {loss0}");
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
        for b in &mut model.l3_bias { *b = rng.randn() * 0.2; }
        for w in &mut model.psq { *w = rng.randn() * 0.02; }
        snap(&mut model.ft, nnue::QA as f32);
        snap(&mut model.shared, nnue::QA as f32);
        snap(&mut model.ft_bias, nnue::QA as f32);
        snap(&mut model.l1, nnue::QB as f32);
        snap(&mut model.l1_bias, nnue::QB as f32);
        snap(&mut model.l3, nnue::QB as f32);
        snap(&mut model.l3_bias, nnue::QB as f32);
        snap(&mut model.psq, nnue::PSQ_SCALE as f32);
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
        assert!(worst <= 12, "float and quantized evals differ by {worst}cp");
        eprintln!("float vs quantized: worst {worst}cp over {} positions, eval spread {spread}cp", sample_boards().len());
    }

    /// `--init` turns a saved net back into float weights; re-quantizing that model
    /// must reproduce the very same integer net, or a warm start would drift.
    #[test]
    fn exported_net_round_trips_through_quantization() {
        let mut model = Model::new(11, true);
        let mut rng = Rng(123);
        for w in &mut model.ft { *w = rng.randn() * 0.05; }
        for w in &mut model.shared { *w = rng.randn() * 0.05; }
        for w in &mut model.l2 { *w *= 4.0; }
        for b in &mut model.l2_bias { *b = rng.randn() * 0.3; }
        for w in &mut model.psq { *w = rng.randn() * 0.02; }
        let net = model.quantize();
        let w = net.export_floats();

        let mut back = Model::new(11, true);
        back.factor = false;
        back.shared.fill(0.0);
        back.psq_s.fill(0.0);
        back.ft = w.ft;
        back.ft_bias = w.ft_bias;
        back.l1 = w.l1;
        back.l1_bias = w.l1_bias;
        back.l3 = w.l3;
        back.l3_bias = w.l3_bias;
        back.l2 = w.l2;
        back.l2_bias = w.l2_bias;
        back.psq = w.psq;
        let net2 = back.quantize();

        for b in sample_boards() {
            let a = net.cp_white(&net.refresh(&b), b.side_to_move(), nnue::out_bucket(&b));
            let c = net2.cp_white(&net2.refresh(&b), b.side_to_move(), nnue::out_bucket(&b));
            assert_eq!(a, c, "export/quantize round trip changed the eval");
        }
    }

    #[test]
    fn grad_zero_leaves_nothing_behind() {
        let model = Model::new(5, true);
        let mut g = Grad::new();
        for b in sample_boards().iter().take(8) {
            backward(&model, b, 120, 0.5, 0.9, LossMode::Xent, &mut g);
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

    /// Two files mixed in one epoch: every training row comes out exactly once, the
    /// files are interleaved, and the shuffle buffer reorders rows. (The old buffer
    /// held each row for exactly its own length, so rows left in file order.)
    #[test]
    fn streamed_epoch_mixes_files_and_keeps_every_row() {
        let tmp = std::env::temp_dir();
        let mut paths = Vec::new();
        for (k, name) in ["rook_stream_a.tsv", "rook_stream_b.tsv"].iter().enumerate() {
            let p = tmp.join(name);
            let mut text = String::new();
            for g in 0..400 {
                for r in 0..5 {
                    let res = ["0.0", "0.5", "1.0"][(g + k) % 3];
                    text.push_str(&format!("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {}\t{}\t{}\n", r + 1, g, res));
                }
            }
            std::fs::write(&p, text).unwrap();
            paths.push(p);
        }
        let sources: Vec<Source> = paths
            .iter()
            .map(|p| Source { path: p.to_string_lossy().into_owned(), keep: 1.0, draw_keep: 1.0 })
            .collect();
        let mut counts = Vec::new();
        for (i, s) in sources.iter().enumerate() {
            let (_, _, ms) = scan_source(Path::new(&s.path), 0, i as u8, s.keep, s.draw_keep, 100, Sampling::keep_all(), &mut Rng(1));
            counts.push(ms.train);
        }
        let mut order: Vec<(u8, i16)> = Vec::new();
        let mut rng = Rng(7);
        stream_epoch(&sources, &counts, 0, 64, 256, Sampling::keep_all(), 0, &mut rng, |batch| {
            assert!(batch.len() <= 64);
            order.extend(batch.iter().map(|s| (s.src, s.cp)));
        });
        for p in &paths { let _ = std::fs::remove_file(p); }
        assert_eq!(order.len(), counts.iter().sum::<usize>(), "every training row exactly once");
        // The tail flush is shuffled separately, so judge only the steady-state head.
        let head = &order[..1500];
        assert!(head.iter().any(|r| r.0 == 0) && head.iter().any(|r| r.0 == 1), "files were not interleaved");
        let a: Vec<i16> = head.iter().filter(|r| r.0 == 0).map(|r| r.1).collect();
        assert!(a.windows(2).any(|w| w[1] < w[0]), "rows came out in file order");
    }

    /// The category/draw thinning must draw a fresh training subset each epoch,
    /// while the held-out games stay exactly where they were.
    #[test]
    fn epochs_resample_training_rows_but_not_validation() {
        let p = std::env::temp_dir().join("rook_epoch_resample.tsv");
        let mut text = String::new();
        for g in 0..400 {
            for r in 0..5 {
                let id = g * 5 + r;
                text.push_str(&format!(
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {}\t{}\t0.0\n",
                    r + 1, id
                ));
            }
        }
        std::fs::write(&p, text).unwrap();
        let sampling = Sampling { p_mat: 0.4, p_draw: 0.4, p_norm: 0.4 };
        let read = |epoch: u64| {
            let mut rd = RowReader::open(&p, 0, 0, 1.0, 0.5, sampling, epoch);
            let (mut train, mut val) = (Vec::new(), Vec::new());
            while let Some(row) = rd.advance() {
                let cp = rd.sample(&row).cp;
                if row.is_val { val.push(cp) } else { train.push(cp) }
            }
            (train, val)
        };
        let (train0, val0) = read(0);
        let (train1, val1) = read(1);
        let _ = std::fs::remove_file(&p);
        assert!(!train0.is_empty() && !train1.is_empty(), "an epoch kept no training rows");
        assert_eq!(val0, val1, "the validation split changed between epochs");
        assert_ne!(train0, train1, "training thinning replayed the same subset every epoch");
    }

    /// Finite-difference check of the hand-written backward pass. Every parameter
    /// group is perturbed by a small central difference and compared with the
    /// analytic gradient. A wrong sign, a missing term or a broken multi-thread
    /// reduce shows up here long before it costs a whole training run.
    #[test]
    fn analytic_gradient_matches_finite_difference() {
        for mode in [LossMode::Xent, LossMode::Sf] {
        for factor in [true, false] {
            let mut model = Model::new(21, factor);
            // Put every pre-activation in the middle of the CReLU window so a
            // finite step never crosses the 0/1 kinks, while every layer still
            // carries a non-zero gradient back to the feature table.
            model.ft_bias.fill(0.5);
            model.l1_bias.fill(0.5);
            model.l3_bias.fill(0.5);
            for w in &mut model.ft { *w *= 0.1; }
            for w in &mut model.shared { *w *= 0.1; }
            for w in &mut model.l1 { *w *= 0.1; }
            for w in &mut model.l3 { *w *= 0.2; }
            // The material table is a large additive term; leave only the net path
            // so the sigmoid stays out of saturation and the check is meaningful.
            model.psq.fill(0.0);
            model.psq_s.fill(0.0);

            let board = Board::from_str(
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            ).unwrap();
            let (cp, result, lambda) = (85i16, 0.5f32, 0.9f32);
            let loss_of = |m: &Model| {
                let f = forward(m, &board);
                match mode {
                    LossMode::Xent => {
                        let y = target(cp, result, lambda, f.stm_white);
                        xent(sigmoid(f.z), y)
                    }
                    LossMode::Sf => {
                        let cp_stm = if f.stm_white { cp as f32 } else { -(cp as f32) };
                        let res_stm = if f.stm_white { result } else { 1.0 - result };
                        // Match backward's asymmetric loss so the numeric slope agrees.
                        sf_loss_grad(f.z, cp_stm, res_stm, lambda).0
                    }
                }
            };
            let mut g = Grad::new();
            backward(&model, &board, cp, result, lambda, mode, &mut g);

            let eps = 1e-2f32;
            macro_rules! fd {
                ($field:ident, $idx:expr) => {{
                    let old = model.$field[$idx];
                    model.$field[$idx] = old + eps;
                    let up = loss_of(&model);
                    model.$field[$idx] = old - eps;
                    let dn = loss_of(&model);
                    model.$field[$idx] = old;
                    (up - dn) / (2.0 * eps)
                }};
            }
            let mut checked = 0usize;
            let mut check = |name: &str, numeric: f32, analytic: f32| {
                let tol = 2e-3 + 1e-2 * analytic.abs();
                assert!(
                    (numeric - analytic).abs() <= tol,
                    "factor {factor} {name}: numeric {numeric:.6} analytic {analytic:.6}"
                );
                checked += 1;
            };
            let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].abs().partial_cmp(&v[b].abs()).unwrap()).unwrap();

            // Feature table, using one touched feature and its strongest channel.
            let f = g.touched[0] as usize;
            let k = argmax(&g.ft[f * H..f * H + H]);
            assert!(g.ft[f * H + k].abs() > 0.0, "factor {factor}: feature gradient is dead");
            check("ft", fd!(ft, f * H + k), g.ft[f * H + k]);
            check("ft_bias", fd!(ft_bias, k), g.ft_bias[k]);
            if factor {
                let sf = f % FACT;
                check("shared", fd!(shared, sf * H + k), g.shared[sf * H + k]);
            }
            // Hidden layers.
            let j = argmax(&g.l1) / L2;
            let n = argmax(&g.l1) % L2;
            check("l1", fd!(l1, j * L2 + n), g.l1[j * L2 + n]);
            let nb = argmax(&g.l1_bias);
            check("l1_bias", fd!(l1_bias, nb), g.l1_bias[nb]);
            let n3 = argmax(&g.l3) / L3;
            let m3 = argmax(&g.l3) % L3;
            check("l3", fd!(l3, n3 * L3 + m3), g.l3[n3 * L3 + m3]);
            let mb = argmax(&g.l3_bias);
            check("l3_bias", fd!(l3_bias, mb), g.l3_bias[mb]);
            // Output bucket for this position.
            let bucket = nnue::out_bucket(&board);
            let m = argmax(&g.l2[bucket * L3..(bucket + 1) * L3]);
            check("l2", fd!(l2, bucket * L3 + m), g.l2[bucket * L3 + m]);
            check("l2_bias", fd!(l2_bias, bucket), g.l2_bias[bucket]);
            // Material tables.
            let pi = argmax(&g.psq);
            check("psq", fd!(psq, pi), g.psq[pi]);
            let si = argmax(&g.psq_s);
            check("psq_s", fd!(psq_s, si), g.psq_s[si]);

            assert_eq!(checked, if factor { 11 } else { 10 }, "factor {factor}: not every group was checked");
        }
        }
    }
}