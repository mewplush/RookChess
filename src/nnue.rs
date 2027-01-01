//! HalfKA NNUE.
//!
//! Each side's king is the origin of that side's features. Inputs are the other
//! pieces (friendly pawn through queen, enemy pawn through king) on the board
//! after flipping the view so that side's king sits on files a–d. The two
//! 128-wide accumulators are concatenated, clipped, and passed through a 32-wide
//! hidden layer, and the output weights are picked by piece count (`OB` sets).
//! The net is trained to match a Stockfish win probability, and
//! the first layer is updated incrementally as moves are made.
//!
//! `nnue.bin` is loaded from the working directory, from the directory of the
//! executable, or from `ROOK_NNUE`. If it is missing, the classical eval is used.
//!
//! ## RKE5 Architecture (Tier A)
//! Dual-perspective HalfKA variant based on SF19's architecture:
//! - Accumulator width H = 512 per side (1024 total, concatenated)
//! - L2 = 32, L3 = 32 (64-node concat head)
//! - 11 king buckets (SF19 uses 10; we keep 11 for 64-file variant)
//! - Features: HalfKA + K32H3 PSQT + layer stacks
//!
//! Current architecture (RKNUE9) remains default for backward compatibility.

use chess::{Board, ChessMove, Color, File as ChessFile, Piece, Rank, Square};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::features::threat;
use crate::rke5::{Acc as Rk5Acc, Network as Rk5Network};

/// Current architecture: RKNUE9 (H=256, L2=32, L3=16, 11 buckets).
pub const H: usize = 256;
pub const L1IN: usize = H;
pub const L2: usize = 32;
/// Second hidden layer (shared across output buckets).
pub const L3: usize = 16;
pub const PS: usize = 11;
/// Output weight sets, chosen by how many pieces are on the board.
pub const OB: usize = 8;
pub const BUCKETS: usize = 32;
pub const INPUTS: usize = BUCKETS * PS * 64;
/// Bucket-independent (piece, square) features shared by every king bucket in training.
pub const FACT: usize = PS * 64;
/// Threat feature dimensions (SFNNv10 FullThreats, Reckless parameterization)
pub const THREAT_DIM: usize = 66864;
/// Max simultaneously active threat features kept per perspective
pub const THREAT_MAX_ACTIVE: usize = 256;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const L2_SCALE: i32 = 1024;
/// Scale of PSQT values: same units as the final pre-sigmoid numerator.
pub const PSQ_SCALE: i32 = QB * L2_SCALE;
pub const CP_CLAMP: i32 = 1500;

const MAGIC: [u8; 8] = *b"RKNUE4\0\0";
/// RKNUE5: RKNUE4 layout plus threat transformer section after the PSQT.
const MAGIC2: [u8; 8] = *b"RKNUE5\0\0";

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Acc {
    white: [i16; H],
    black: [i16; H],
    /// Threat accumulators (SFNNv10)
    threat_white: [i16; H],
    threat_black: [i16; H],
    /// Active threat indices per perspective (for incremental diffs)
    tw: [u16; THREAT_MAX_ACTIVE],
    tb: [u16; THREAT_MAX_ACTIVE],
    tnw: u8,
    tnb: u8,
    /// Per-feature material-style scores (one per output bucket), PSQ_SCALE units.
    psq_w: [i32; OB],
    psq_b: [i32; OB],
}

impl Acc {
    pub const Zero_RKE5: Self = unsafe { std::mem::zeroed() };
    pub const ZERO: Self = Self {
        white: [0; H],
        black: [0; H],
        threat_white: [0; H],
        threat_black: [0; H],
        tw: [0; THREAT_MAX_ACTIVE],
        tb: [0; THREAT_MAX_ACTIVE],
        tnw: 0,
        tnb: 0,
        psq_w: [0; OB],
        psq_b: [0; OB],
    };
}

#[derive(Clone, Copy)]
pub(crate) struct Feat {
    pub white: [u16; 32],
    pub black: [u16; 32],
    pub nw: u8,
    pub nb: u8,
    pub threat: threat::ThreatFeat,
}

#[derive(Clone, Copy)]
pub(crate) struct King {
    pub(crate) bucket: usize,
    pub(crate) mirror: bool,
}

struct Edits {
    sub: [(Piece, Color, u8); 4],
    add: [(Piece, Color, u8); 4],
    ns: u8,
    na: u8,
}

impl Edits {
    fn new() -> Self {
        Self {
            sub: [(Piece::Pawn, Color::White, 0); 4],
            add: [(Piece::Pawn, Color::White, 0); 4],
            ns: 0,
            na: 0,
        }
    }
    fn push_sub(&mut self, p: Piece, c: Color, sq: u8) {
        self.sub[self.ns as usize] = (p, c, sq);
        self.ns += 1;
    }
    fn push_add(&mut self, p: Piece, c: Color, sq: u8) {
        self.add[self.na as usize] = (p, c, sq);
        self.na += 1;
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| is_x86_feature_detected!("avx2"))
}

pub struct Network {
    ft_bias: [i16; H],
    ft: Box<[i16]>,
    /// Threat feature transformer (SFNNv10): THREAT_DIM x H
    threat_ft_bias: [i16; H],
    threat_ft: Box<[i16]>,
    l1_bias: [i32; L2],
    l1p: Box<[i16]>, // l1 regrouped in input pairs for the AVX2 path
    l1: Box<[i16]>,
    l3_bias: [i32; L3],
    l3: Box<[i16]>, // L2 x L3, [input][output]
    l2_bias: [i32; OB],
    l2: [[i32; L3]; OB], // output weights per bucket
    psqt: Box<[i32]>, // INPUTS x OB
}

/// A saved net in the trainer's float units (see `Network::export_floats`).
pub(crate) struct Export {
    pub ft_bias: Vec<f32>,
    pub ft: Vec<f32>,
    pub threat_ft_bias: Vec<f32>,
    pub threat_ft: Vec<f32>,
    pub l1_bias: Vec<f32>,
    pub l1: Vec<f32>,
    pub l3_bias: Vec<f32>,
    pub l3: Vec<f32>,
    pub l2_bias: Vec<f32>,
    pub l2: Vec<f32>,
    pub psq: Vec<f32>,
}

/// Regroups `l1` as [input pair][output][2] so one `madd` handles two inputs for eight outputs.
fn interleave_l1(l1: &[i16]) -> Box<[i16]> {
    let mut out = vec![0i16; l1.len()];
    for jp in 0..L1IN / 2 {
        for n in 0..L2 {
            for t in 0..2 {
                out[(jp * L2 + n) * 2 + t] = l1[(2 * jp + t) * L2 + n];
            }
        }
    }
    out.into_boxed_slice()
}

/// Output-weight set for a position: 2..=5 pieces -> 0, 6..=9 -> 1, ... 30..=32 -> 7.
#[inline]
pub fn out_bucket(board: &Board) -> usize {
    ((board.combined().popcnt() as usize).saturating_sub(2) / 4).min(OB - 1)
}

fn king_info(board: &Board, perspective: Color) -> King {
    let sq = board.king_square(perspective).to_index();
    let oriented = if perspective == Color::White { sq } else { sq ^ 56 };
    let mirror = (oriented & 7) >= 4;
    let folded = if mirror { oriented ^ 7 } else { oriented };
    King { bucket: (folded >> 3) * 4 + (folded & 7), mirror }
}

/// Feature index of `piece` of `color` on `sq`, from `perspective`.
/// The friendly king is the bucket, so it is not itself a feature.
pub(crate) fn feature(k: King, perspective: Color, piece: Piece, color: Color, sq: usize) -> Option<usize> {
    let idx = if color == perspective {
        if piece == Piece::King { return None; }
        piece.to_index()
    } else if piece == Piece::King {
        10
    } else {
        5 + piece.to_index()
    };
    let mut mapped = if perspective == Color::White { sq } else { sq ^ 56 };
    if k.mirror { mapped ^= 7; }
    Some(((k.bucket * PS + idx) << 6) | mapped)
}

#[inline]
fn sq_of(idx: u8) -> Square {
    Square::make_square(Rank::from_index((idx / 8) as usize), ChessFile::from_index((idx % 8) as usize))
}

pub(crate) fn features(board: &Board) -> Feat {
    let kw = king_info(board, Color::White);
    let kb = king_info(board, Color::Black);
    let mut f = Feat { white: [0; 32], black: [0; 32], nw: 0, nb: 0, threat: threat::ThreatFeat::default() };
    for sqb in *board.combined() {
        let sq = sqb.to_index();
        let pc = board.piece_on(sqb).unwrap();
        let c = board.color_on(sqb).unwrap();
        if let Some(i) = feature(kw, Color::White, pc, c, sq) {
            if (f.nw as usize) < f.white.len() {
                f.white[f.nw as usize] = i as u16;
                f.nw += 1;
            }
        }
        if let Some(i) = feature(kb, Color::Black, pc, c, sq) {
            if (f.nb as usize) < f.black.len() {
                f.black[f.nb as usize] = i as u16;
                f.nb += 1;
            }
        }
    }
    f.threat.nw = threat::compute_threats(board, Color::White, &mut f.threat.white);
    f.threat.nb = threat::compute_threats(board, Color::Black, &mut f.threat.black);
    f
}

fn castle_rook(src: Square, dst: Square) -> Option<(u8, u8)> {
    let sf = src.get_file().to_index();
    let df = dst.get_file().to_index();
    if sf.abs_diff(df) != 2 { return None; }
    let rank = src.get_rank().to_index();
    let (ff, tf) = if df > sf { (7, 5) } else { (0, 3) };
    Some(((rank * 8 + ff) as u8, (rank * 8 + tf) as u8))
}

fn edits(before: &Board, mv: ChessMove) -> Edits {
    let src = mv.get_source();
    let dst = mv.get_dest();
    let color = before.color_on(src).unwrap();
    let piece = before.piece_on(src).unwrap();
    let mut e = Edits::new();
    e.push_sub(piece, color, src.to_index() as u8);
    e.push_add(mv.get_promotion().unwrap_or(piece), color, dst.to_index() as u8);
    if let Some(victim) = before.piece_on(dst) {
        e.push_sub(victim, before.color_on(dst).unwrap(), dst.to_index() as u8);
    } else if piece == Piece::Pawn && src.get_file() != dst.get_file() {
        let cap = src.get_rank().to_index() * 8 + dst.get_file().to_index();
        e.push_sub(Piece::Pawn, !color, cap as u8);
    }
    if piece == Piece::King {
        if let Some((from, to)) = castle_rook(src, dst) {
            e.push_sub(Piece::Rook, color, from);
            e.push_add(Piece::Rook, color, to);
        }
    }
    e
}

/// Pairwise product of two clipped accumulator lanes, rescaled to 0..=QA (rounded).
#[inline(always)]
fn pair(a: i16, b: i16) -> i16 {
    let p = a.clamp(0, QA as i16) as u32 * b.clamp(0, QA as i16) as u32;
    (((p + 127) * 257) >> 16) as i16
}

#[inline]
fn rdiv(x: i32, d: i32) -> i32 {
    if x >= 0 { (x + d / 2) / d } else { (x - d / 2) / d }
}

fn cp_from_z_num(num: i64) -> i32 {
    let z = num as f64 / (QB as f64 * L2_SCALE as f64);
    (z * 400.0 / std::f64::consts::LN_10).round() as i32
}

/// Win probability implied by a white-or-STM centipawn score (Stockfish's mapping).
pub fn win_from_cp(cp: f32) -> f32 {
    1.0 / (1.0 + 10f32.powf(-cp / 400.0))
}

/// Inverse of [`win_from_cp`] for a logit `z = ln(p / (1-p))`.
pub fn cp_from_logit(z: f32) -> f32 {
    z * 400.0 / std::f32::consts::LN_10
}

fn q_i16(x: f32, scale: f32) -> i16 {
    let v = (x * scale).round();
    v.clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

fn q_i32(x: f32) -> i32 {
    let v = x.round();
    if v >= i32::MAX as f32 { i32::MAX } else if v <= i32::MIN as f32 { i32::MIN } else { v as i32 }
}

/// `l3` is `L2 * L3` ([input][output]), `l2` is `OB * L3` (bucket-major), `psq` is `INPUTS * OB`.
pub(crate) fn quantize(ft: &[f32], ft_bias: &[f32], l1: &[f32], l1_bias: &[f32], l3: &[f32], l3_bias: &[f32], l2: &[f32], l2_bias: &[f32], psq: &[f32], threat_ft: &[f32], threat_ft_bias: &[f32]) -> Network {
    assert_eq!(ft.len(), INPUTS * H);
    assert_eq!(ft_bias.len(), H);
    assert_eq!(threat_ft.len(), THREAT_DIM * H);
    assert_eq!(threat_ft_bias.len(), H);
    assert_eq!(l1.len(), L1IN * L2);
    assert_eq!(l1_bias.len(), L2);
    assert_eq!(l3.len(), L2 * L3);
    assert_eq!(l3_bias.len(), L3);
    assert_eq!(l2.len(), OB * L3);
    assert_eq!(l2_bias.len(), OB);
    assert_eq!(psq.len(), INPUTS * OB);
    let mut ft_q = vec![0i16; ft.len()];
    for (o, w) in ft_q.iter_mut().zip(ft) { *o = q_i16(*w, QA as f32); }
    let mut bias = [0i16; H];
    for i in 0..H { bias[i] = q_i16(ft_bias[i], QA as f32); }
    let mut l1_q = vec![0i16; l1.len()];
    for (o, w) in l1_q.iter_mut().zip(l1) { *o = q_i16(*w, QB as f32); }
    let mut l1b = [0i32; L2];
    for i in 0..L2 { l1b[i] = q_i32(l1_bias[i] * QB as f32); }
    let mut l3_q = vec![0i16; l3.len()];
    for (o, w) in l3_q.iter_mut().zip(l3) { *o = q_i16(*w, QB as f32); }
    let mut l3b = [0i32; L3];
    for i in 0..L3 { l3b[i] = q_i32(l3_bias[i] * QB as f32); }
    let mut l2w = [[0i32; L3]; OB];
    let mut l2b = [0i32; OB];
    for b in 0..OB {
        for i in 0..L3 { l2w[b][i] = q_i32(l2[b * L3 + i] * L2_SCALE as f32); }
        l2b[b] = q_i32(l2_bias[b] * QB as f32 * L2_SCALE as f32);
    }
    let psqt: Vec<i32> = psq.iter().map(|w| q_i32(*w * PSQ_SCALE as f32)).collect();
    let mut threat_ft_q = vec![0i16; threat_ft.len()];
    for (o, w) in threat_ft_q.iter_mut().zip(threat_ft) { *o = q_i16(*w, QA as f32); }
    let mut threat_bias = [0i16; H];
    for i in 0..H { threat_bias[i] = q_i16(threat_ft_bias[i], QA as f32); }
    Network {
        ft_bias: bias,
        ft: ft_q.into_boxed_slice(),
        threat_ft_bias: threat_bias,
        threat_ft: threat_ft_q.into_boxed_slice(),
        l1_bias: l1b,
        l1p: interleave_l1(&l1_q),
        l1: l1_q.into_boxed_slice(),
        l3_bias: l3b,
        l3: l3_q.into_boxed_slice(),
        l2_bias: l2b,
        l2: l2w,
        psqt: psqt.into_boxed_slice(),
    }
}

impl Network {
    #[inline(always)]
    fn add_feat(&self, acc: &mut [i16; H], psq: &mut [i32; OB], feat: usize, sign: i32) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 support was just verified at run time.
            unsafe { self.add_feat_avx2(acc, psq, feat, sign) }
            return;
        }
        let w = &self.ft[feat * H..feat * H + H];
        let p = &self.psqt[feat * OB..feat * OB + OB];
        if sign > 0 {
            for i in 0..H { acc[i] = acc[i].wrapping_add(w[i]); }
            for i in 0..OB { psq[i] += p[i]; }
        } else {
            for i in 0..H { acc[i] = acc[i].wrapping_sub(w[i]); }
            for i in 0..OB { psq[i] -= p[i]; }
        }
    }

    /// Explicit AVX2 feature add/sub (the auto-vectorized scalar loop in
    /// add_feat is the hot path of every search node; H is a multiple of
    /// 16 for all supported widths 256/384/512).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_feat_avx2(&self, acc: &mut [i16; H], psq: &mut [i32; OB], feat: usize, sign: i32) {
        use std::arch::x86_64::*;
        debug_assert!(H % 16 == 0);
        let w = &self.ft[feat * H..feat * H + H];
        let p = &self.psqt[feat * OB..feat * OB + OB];
        if sign > 0 {
            for i in (0..H).step_by(16) {
                let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                let b = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
                _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi16(a, b));
            }
            for i in 0..OB { psq[i] += p[i]; }
        } else {
            for i in (0..H).step_by(16) {
                let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                let b = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
                _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, _mm256_sub_epi16(a, b));
            }
            for i in 0..OB { psq[i] -= p[i]; }
        }
    }

    /// Add/subtract a threat feature row (SFNNv10). Threat rows have no PSQT.
    #[inline(always)]
    fn add_threat_feat(&self, acc: &mut [i16; H], feat: usize, sign: i32) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            unsafe { self.add_threat_feat_avx2(acc, feat, sign) }
            return;
        }
        let w = &self.threat_ft[feat * H..feat * H + H];
        if sign > 0 {
            for i in 0..H { acc[i] = acc[i].wrapping_add(w[i]); }
        } else {
            for i in 0..H { acc[i] = acc[i].wrapping_sub(w[i]); }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_threat_feat_avx2(&self, acc: &mut [i16; H], feat: usize, sign: i32) {
        use std::arch::x86_64::*;
        debug_assert!(H % 16 == 0);
        let w = &self.threat_ft[feat * H..feat * H + H];
        if sign > 0 {
            for i in (0..H).step_by(16) {
                let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                let b = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
                _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi16(a, b));
            }
        } else {
            for i in (0..H).step_by(16) {
                let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                let b = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
                _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, _mm256_sub_epi16(a, b));
            }
        }
    }

    #[inline(always)]
    fn gather(&self, idx: &[u16], n: u8, threat_idx: &[u16], threat_n: u8) -> ([i16; H], [i32; OB], [i16; H]) {
        let mut acc = self.ft_bias;
        let mut threat_acc = self.threat_ft_bias;
        let mut psq = [0i32; OB];
        for k in 0..n as usize {
            self.add_feat(&mut acc, &mut psq, idx[k] as usize, 1);
        }
        for k in 0..threat_n as usize {
            self.add_threat_feat(&mut threat_acc, threat_idx[k] as usize, 1);
        }
        (acc, psq, threat_acc)
    }

    fn gather_threat(&self, threat_idx: &[u16], threat_n: u8) -> [i16; H] {
        let mut threat_acc = self.threat_ft_bias;
        for k in 0..threat_n as usize {
            self.add_threat_feat(&mut threat_acc, threat_idx[k] as usize, 1);
        }
        threat_acc
    }

    pub fn refresh(&self, board: &Board) -> Acc {
        let f = features(board);
        let (white, psq_w, threat_white) = self.gather(&f.white, f.nw, &f.threat.white, f.threat.nw);
        let (black, psq_b, threat_black) = self.gather(&f.black, f.nb, &f.threat.black, f.threat.nb);
        Acc {
            white, black, threat_white, threat_black,
            tw: f.threat.white, tb: f.threat.black, tnw: f.threat.nw, tnb: f.threat.nb,
            psq_w, psq_b,
        }
    }

    /// Move `mv` was just played from `before` to `after`. A king step rebuilds
    /// that side; every other change adds and removes a handful of features.
    pub fn update(&self, prev: &Acc, before: &Board, after: &Board, mv: ChessMove) -> Acc {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 support was just verified at run time.
            return unsafe { self.update_avx2(prev, before, after, mv) };
        }
        self.update_impl(prev, before, after, mv)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn update_avx2(&self, prev: &Acc, before: &Board, after: &Board, mv: ChessMove) -> Acc {
        self.update_impl(prev, before, after, mv)
    }

    #[inline(always)]
    fn update_impl(&self, prev: &Acc, before: &Board, after: &Board, mv: ChessMove) -> Acc {
        let e = edits(before, mv);
        let src = mv.get_source();
        let dst = mv.get_dest();
        let mover = before.color_on(src).unwrap();
        let piece = before.piece_on(src).unwrap();
        let mut out = *prev;

        // Squares whose occupancy/piece changed (threat diff candidates).
        let mut changed: Vec<u8> = vec![src.to_index() as u8, dst.to_index() as u8];
        if before.piece_on(dst).is_some() {
            // capture square is dst (already in changed)
        } else if piece == Piece::Pawn && src.get_file() != dst.get_file() {
            let cap = src.get_rank().to_index() * 8 + dst.get_file().to_index();
            changed.push(cap as u8);
        }
        if piece == Piece::King {
            if let Some((rf, rt)) = castle_rook(src, dst) {
                changed.push(rf);
                changed.push(rt);
            }
        }

        for persp in [Color::White, Color::Black] {
            let king_move = piece == Piece::King && mover == persp;
            let (slot, tslot, pq, tlist, tn) = if persp == Color::White {
                (&mut out.white, &mut out.threat_white, &mut out.psq_w, &mut out.tw, &mut out.tnw)
            } else {
                (&mut out.black, &mut out.threat_black, &mut out.psq_b, &mut out.tb, &mut out.tnb)
            };
            if king_move {
                let f = features(after);
                let (w, pq2, th) = if persp == Color::White {
                    self.gather(&f.white, f.nw, &f.threat.white, f.threat.nw)
                } else {
                    self.gather(&f.black, f.nb, &f.threat.black, f.threat.nb)
                };
                *slot = w;
                *pq = pq2;
                *tslot = th;
                if persp == Color::White {
                    *tlist = f.threat.white;
                    *tn = f.threat.nw;
                } else {
                    *tlist = f.threat.black;
                    *tn = f.threat.nb;
                }
            } else {
                let k = king_info(before, persp);
                for i in 0..e.ns as usize {
                    let (pc, c, sq) = e.sub[i];
                    if let Some(feat) = feature(k, persp, pc, c, sq as usize) {
                        self.add_feat(slot, pq, feat, -1);
                    }
                }
                for i in 0..e.na as usize {
                    let (pc, c, sq) = e.add[i];
                    if let Some(feat) = feature(k, persp, pc, c, sq as usize) {
                        self.add_feat(slot, pq, feat, 1);
                    }
                }
            }
        }

        // Threat maintenance for perspectives not already refreshed above.
        for persp in [Color::White, Color::Black] {
            if piece == Piece::King && mover == persp {
                continue;
            }
            self.threat_diff(&mut out, before, after, persp, &changed);
        }
        out
    }

    fn threat_rebuild(&self, tacc: &mut [i16; H], list: &mut [u16; THREAT_MAX_ACTIVE], n: &mut u8, board: &Board, persp: Color) {
        for k in 0..*n as usize {
            self.add_threat_feat(tacc, list[k] as usize, -1);
        }
        let mut tmp = [0u16; THREAT_MAX_ACTIVE];
        let cnt = threat::compute_threats(board, persp, &mut tmp);
        for k in 0..cnt as usize {
            self.add_threat_feat(tacc, tmp[k] as usize, 1);
        }
        list.copy_from_slice(&tmp);
        *n = cnt;
    }

    fn threat_diff(&self, out: &mut Acc, before: &Board, after: &Board, persp: Color, changed: &[u8]) {
        let (tacc, list, tn) = if persp == Color::White {
            (&mut out.threat_white, &mut out.tw, &mut out.tnw)
        } else {
            (&mut out.threat_black, &mut out.tb, &mut out.tnb)
        };
        if king_info(before, persp).mirror != king_info(after, persp).mirror {
            self.threat_rebuild(tacc, list, tn, after, persp);
            return;
        }

        // Candidate attacker from-squares: changed squares plus every piece
        // attacking a changed square on either board.
        let mut cand: Vec<u8> = changed.to_vec();
        for board in [before, after] {
            for &csq in changed {
                for from in threat::attackers_to(board, sq_of(csq)) {
                    if !cand.contains(&from) {
                        cand.push(from);
                    }
                }
            }
        }

        let mut before_set: Vec<u16> = Vec::new();
        let mut after_set: Vec<u16> = Vec::new();
        for &fs in &cand {
            let sq = sq_of(fs);
            if let Some(p) = before.piece_on(sq) {
                let c = before.color_on(sq).unwrap();
                threat::attacker_threats(before, persp, p, c, sq, &mut before_set);
            }
            if let Some(p) = after.piece_on(sq) {
                let c = after.color_on(sq).unwrap();
                threat::attacker_threats(after, persp, p, c, sq, &mut after_set);
            }
        }
        before_set.sort_unstable();
        before_set.dedup();
        after_set.sort_unstable();
        after_set.dedup();

        let mut removed: Vec<u16> = Vec::new();
        let mut added: Vec<u16> = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < before_set.len() && j < after_set.len() {
            match before_set[i].cmp(&after_set[j]) {
                std::cmp::Ordering::Less => { removed.push(before_set[i]); i += 1; }
                std::cmp::Ordering::Greater => { added.push(after_set[j]); j += 1; }
                std::cmp::Ordering::Equal => { i += 1; j += 1; }
            }
        }
        removed.extend_from_slice(&before_set[i..]);
        added.extend_from_slice(&after_set[j..]);

        let retained = list[..*tn as usize].iter().filter(|x| removed.binary_search(x).is_err()).count();
        if retained + added.len() > THREAT_MAX_ACTIVE {
            self.threat_rebuild(tacc, list, tn, after, persp);
            return;
        }
        for &idx in &removed {
            self.add_threat_feat(tacc, idx as usize, -1);
        }
        for &idx in &added {
            self.add_threat_feat(tacc, idx as usize, 1);
        }
        let mut new_list = [0u16; THREAT_MAX_ACTIVE];
        let mut nn = 0usize;
        for &idx in &list[..*tn as usize] {
            if removed.binary_search(&idx).is_err() {
                new_list[nn] = idx;
                nn += 1;
            }
        }
        for &idx in &added {
            new_list[nn] = idx;
            nn += 1;
        }
        list.copy_from_slice(&new_list);
        *tn = nn as u8;
    }

    #[inline(always)]
    fn accum_l1(&self, sum: &mut [i32; L2], acc: &[i16; H], threat_acc: &[i16; H], offset: usize) {
        for k in 0..H / 2 {
            let x = pair(acc[k].wrapping_add(threat_acc[k]), acc[k + H / 2].wrapping_add(threat_acc[k + H / 2])) as i32;
            if x == 0 { continue; }
            let row = &self.l1[(offset + k) * L2..(offset + k + 1) * L2];
            for n in 0..L2 {
                sum[n] += x * row[n] as i32;
            }
        }
    }

    /// Centipawns from white's point of view.
    pub fn cp_white(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 support was just verified at run time.
            return unsafe { self.cp_white_avx2(acc, stm, bucket) };
        }
        self.cp_white_impl(acc, stm, bucket)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn l1_avx2(&self, us: &[i16; H], us_t: &[i16; H], them: &[i16; H], them_t: &[i16; H]) -> [i32; L2] {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let hi = _mm256_set1_epi16(QA as i16);
        let rnd = _mm256_set1_epi16(127);
        let m = _mm256_set1_epi16(257);
        let mut x = [0i16; L1IN];
        for (half, (src, tsrc)) in [(us, us_t), (them, them_t)].into_iter().enumerate() {
            for c in 0..H / 32 {
                let a = _mm256_add_epi16(
                    _mm256_loadu_si256(src.as_ptr().add(c * 16) as *const __m256i),
                    _mm256_loadu_si256(tsrc.as_ptr().add(c * 16) as *const __m256i),
                );
                let b = _mm256_add_epi16(
                    _mm256_loadu_si256(src.as_ptr().add(H / 2 + c * 16) as *const __m256i),
                    _mm256_loadu_si256(tsrc.as_ptr().add(H / 2 + c * 16) as *const __m256i),
                );
                let a = _mm256_min_epi16(_mm256_max_epi16(a, zero), hi);
                let b = _mm256_min_epi16(_mm256_max_epi16(b, zero), hi);
                let p = _mm256_add_epi16(_mm256_mullo_epi16(a, b), rnd);
                let v = _mm256_mulhi_epu16(p, m);
                _mm256_storeu_si256(x.as_mut_ptr().add(half * H / 2 + c * 16) as *mut __m256i, v);
            }
        }
        let mut s = [_mm256_setzero_si256(); L2 / 8];
        let w = self.l1p.as_ptr();
        let xp = x.as_ptr() as *const i32;
        for jp in 0..L1IN / 2 {
            let xv = _mm256_set1_epi32(xp.add(jp).read_unaligned());
            let base = w.add(jp * L2 * 2);
            for g in 0..L2 / 8 {
                let wv = _mm256_loadu_si256(base.add(g * 16) as *const __m256i);
                s[g] = _mm256_add_epi32(s[g], _mm256_madd_epi16(xv, wv));
            }
        }
        let mut out = [0i32; L2];
        for g in 0..L2 / 8 {
            _mm256_storeu_si256(out.as_mut_ptr().add(g * 8) as *mut __m256i, s[g]);
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn cp_white_avx2(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let (us, them, us_t, them_t) = if stm == Color::White {
            (&acc.white, &acc.black, &acc.threat_white, &acc.threat_black)
        } else {
            (&acc.black, &acc.white, &acc.threat_black, &acc.threat_white)
        };
        let sum = self.l1_avx2(us, us_t, them, them_t);
        self.finish_l2(sum, stm, bucket, self.psq_diff(acc, stm, bucket))
    }

    #[inline(always)]
    fn psq_diff(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let (u, t) = if stm == Color::White { (acc.psq_w[bucket], acc.psq_b[bucket]) } else { (acc.psq_b[bucket], acc.psq_w[bucket]) };
        rdiv(u - t, 2)
    }

    #[inline(always)]
    fn finish_l2(&self, sum: [i32; L2], stm: Color, bucket: usize, pd: i32) -> i32 {
        let mut h2 = [0i32; L2];
        for n in 0..L2 {
            h2[n] = rdiv(sum[n], QA).saturating_add(self.l1_bias[n]).clamp(0, QB);
        }
        let w2 = &self.l2[bucket];
        let mut num = self.l2_bias[bucket] as i64 + pd as i64;
        for m in 0..L3 {
            let mut s = 0i32;
            for n in 0..L2 { s += h2[n] * self.l3[n * L3 + m] as i32; }
            let h3 = rdiv(s, QB).saturating_add(self.l3_bias[m]).clamp(0, QB);
            num += h3 as i64 * w2[m] as i64;
        }
        let stm_cp = cp_from_z_num(num).clamp(-CP_CLAMP, CP_CLAMP);
        if stm == Color::White { stm_cp } else { -stm_cp }
    }

    #[inline(always)]
    fn cp_white_impl(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let (us, them, us_t, them_t) = if stm == Color::White {
            (&acc.white, &acc.black, &acc.threat_white, &acc.threat_black)
        } else {
            (&acc.black, &acc.white, &acc.threat_black, &acc.threat_white)
        };
        let mut sum = [0i32; L2];
        self.accum_l1(&mut sum, us, us_t, 0);
        self.accum_l1(&mut sum, them, them_t, H / 2);
        self.finish_l2(sum, stm, bucket, self.psq_diff(acc, stm, bucket))
    }

    /// Float weights in the trainer's units, so a run can warm-start from a saved
    /// net. `psq` is already folded with the shared PSQ table, matching what
    /// `save`/`load` store, so a warm start trains with the shared table off.
    pub(crate) fn export_floats(&self) -> Export {
        let qa = QA as f32;
        let qb = QB as f32;
        Export {
            ft_bias: self.ft_bias.iter().map(|&v| v as f32 / qa).collect(),
            ft: self.ft.iter().map(|&v| v as f32 / qa).collect(),
            threat_ft_bias: self.threat_ft_bias.iter().map(|&v| v as f32 / qa).collect(),
            threat_ft: self.threat_ft.iter().map(|&v| v as f32 / qa).collect(),
            l1_bias: self.l1_bias.iter().map(|&v| v as f32 / qb).collect(),
            l1: self.l1.iter().map(|&v| v as f32 / qb).collect(),
            l3_bias: self.l3_bias.iter().map(|&v| v as f32 / qb).collect(),
            l3: self.l3.iter().map(|&v| v as f32 / qb).collect(),
            l2_bias: self.l2_bias.iter().map(|&v| v as f32 / (qb * L2_SCALE as f32)).collect(),
            l2: self.l2.iter().flatten().map(|&v| v as f32 / L2_SCALE as f32).collect(),
            psq: self.psqt.iter().map(|&v| v as f32 / PSQ_SCALE as f32).collect(),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = io::BufWriter::new(File::create(path)?);
        w.write_all(&MAGIC2)?;
        for v in [INPUTS as u32, H as u32, L2 as u32, OB as u32, QA as u32, QB as u32, L2_SCALE as u32, L3 as u32] {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.ft_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.ft.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.l1_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.l1.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.l3_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.l3.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.l2_bias { w.write_all(&v.to_le_bytes())?; }
        for row in self.l2 { for v in row { w.write_all(&v.to_le_bytes())?; } }
        for v in self.psqt.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.threat_ft_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.threat_ft.iter() { w.write_all(&v.to_le_bytes())?; }
        w.flush()
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut r = io::BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        let has_threat = if magic == MAGIC {
            false
        } else if magic == MAGIC2 {
            true
        } else {
            return Err("unrecognised nnue file".into());
        };
        let mut hdr = [0u32; 8];
        for v in &mut hdr {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            *v = u32::from_le_bytes(b);
        }
        if hdr[0] != INPUTS as u32 || hdr[1] != H as u32 || hdr[2] != L2 as u32 || hdr[3] != OB as u32 || hdr[7] != L3 as u32 {
            return Err(format!("architecture mismatch in {}", path.display()));
        }
        if hdr[4] != QA as u32 || hdr[5] != QB as u32 || hdr[6] != L2_SCALE as u32 {
            return Err("quantization mismatch".into());
        }
        let ft_bias = read_i16s::<H>(&mut r)?;
        let ft = read_i16_vec(&mut r, INPUTS * H)?.into_boxed_slice();
        let l1_bias = read_i32s::<L2>(&mut r)?;
        let l1 = read_i16_vec(&mut r, L1IN * L2)?.into_boxed_slice();
        let l3_bias = read_i32s::<L3>(&mut r)?;
        let l3 = read_i16_vec(&mut r, L2 * L3)?.into_boxed_slice();
        let l2_bias = read_i32s::<OB>(&mut r)?;
        let mut l2 = [[0i32; L3]; OB];
        for row in &mut l2 { *row = read_i32s::<L3>(&mut r)?; }
        let mut psqt = vec![0i32; INPUTS * OB];
        for v in &mut psqt { *v = read_i32(&mut r)?; }
        // Threat section (RKNUE5 only; RKNUE4 nets load with zero threat rows,
        // which leaves their evaluations unchanged).
        let (threat_ft_bias, threat_ft) = if has_threat {
            let b = read_i16s::<H>(&mut r)?;
            let f = read_i16_vec(&mut r, THREAT_DIM * H)?.into_boxed_slice();
            (b, f)
        } else {
            ([0i16; H], vec![0i16; THREAT_DIM * H].into_boxed_slice())
        };
        Ok(Network { ft_bias, ft, threat_ft_bias, threat_ft, l1_bias, l1p: interleave_l1(&l1), l1, l3_bias, l3, l2_bias, l2, psqt: psqt.into_boxed_slice() })
    }
}

fn read_i32(r: &mut impl Read) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}

fn read_i16_vec(r: &mut impl Read, n: usize) -> Result<Vec<i16>, String> {
    let mut buf = vec![0u8; n * 2];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

fn read_i16s<const N: usize>(r: &mut impl Read) -> Result<[i16; N], String> {
    let v = read_i16_vec(r, N)?;
    let mut a = [0i16; N];
    a.copy_from_slice(&v);
    Ok(a)
}

fn read_i32s<const N: usize>(r: &mut impl Read) -> Result<[i32; N], String> {
    let mut a = [0i32; N];
    for v in &mut a { *v = read_i32(r)?; }
    Ok(a)
}

/// Loaded NNUE variant: RKNUE4 (current) or RKE5 (Tier A).
pub enum Net {
    Rk4(Network),
    Rk5(Rk5Network),
}

impl Net {
    pub fn refresh(&self, board: &Board) -> NetAcc {
        match self {
            Net::Rk4(n) => NetAcc::Rk4(n.refresh(board)),
            Net::Rk5(n) => NetAcc::Rk5(n.refresh(board)),
        }
    }

    pub fn update(&self, prev: &NetAcc, before: &Board, after: &Board, mv: ChessMove) -> NetAcc {
        match (self, prev) {
            (Net::Rk4(n), NetAcc::Rk4(a)) => NetAcc::Rk4(n.update(a, before, after, mv)),
            (Net::Rk5(n), NetAcc::Rk5(a)) => NetAcc::Rk5(n.update(a, before, after, mv)),
            _ => unreachable!("net/acc variant mismatch"),
        }
    }

    pub fn cp_white(&self, acc: &NetAcc, stm: Color, bucket: usize) -> i32 {
        match (self, acc) {
            (Net::Rk4(n), NetAcc::Rk4(a)) => n.cp_white(a, stm, bucket),
            (Net::Rk5(n), NetAcc::Rk5(a)) => n.cp_white(a, stm, bucket),
            _ => unreachable!("net/acc variant mismatch"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum NetAcc {
    Rk4(Acc),
    Rk5(Rk5Acc),
}

impl NetAcc {
    pub const ZERO: Self = NetAcc::Rk4(Acc::ZERO);
}

fn load_default() -> Option<Net> {
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("ROOK_NNUE") { paths.push(PathBuf::from(p)); }
    paths.push(PathBuf::from("nnue.bin"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() { paths.push(dir.join("nnue.bin")); }
    }
    let mut tried = false;
    for p in &paths {
        if !p.exists() { continue; }
        tried = true;
        // Newer format first, then the current RKNUE4 net.
        match Rk5Network::load(p) {
            Ok(n) => {
                eprintln!("NNUE loaded {} (RKE5)", p.display());
                return Some(Net::Rk5(n));
            }
            Err(_) => {}
        }
        match Network::load(p) {
            Ok(n) => {
                eprintln!("NNUE loaded {} (RKNUE4)", p.display());
                return Some(Net::Rk4(n));
            }
            Err(e) => eprintln!("NNUE failed to load {}: {e}", p.display()),
        }
    }
    if !tried {
        eprintln!("NNUE weights not found (nnue.bin). Using the classical eval.");
    }
    None
}

static NET: OnceLock<Option<Net>> = OnceLock::new();

pub fn loaded() -> Option<&'static Net> {
    NET.get_or_init(load_default).as_ref()
}

/// White-point-of-view centipawns, refreshing the accumulator from scratch.
pub fn try_eval_white(board: &Board) -> Option<i32> {
    let net = loaded()?;
    Some(net.cp_white(&net.refresh(board), board.side_to_move(), out_bucket(board)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::MoveGen;
    use std::str::FromStr;

    fn assert_acc(got: &Acc, exp: &Acc, what: &str) {
        assert!(got.psq_w == exp.psq_w && got.psq_b == exp.psq_b, "{what}: psqt update differs from refresh");
        if got.tnw != exp.tnw || got.tnb != exp.tnb {
            let gs: std::collections::HashSet<u16> = got.tw[..got.tnw as usize].iter().copied().collect();
            let es: std::collections::HashSet<u16> = exp.tw[..exp.tnw as usize].iter().copied().collect();
            let gsb: std::collections::HashSet<u16> = got.tb[..got.tnb as usize].iter().copied().collect();
            let esb: std::collections::HashSet<u16> = exp.tb[..exp.tnb as usize].iter().copied().collect();
            eprintln!("THREAT DIFF {what}: white got-only={:?} exp-only={:?} | black got-only={:?} exp-only={:?}",
                gs.difference(&es).collect::<Vec<_>>(), es.difference(&gs).collect::<Vec<_>>(),
                gsb.difference(&esb).collect::<Vec<_>>(), esb.difference(&gsb).collect::<Vec<_>>());
        }
        assert_eq!(got.tnw, exp.tnw, "{what}: threat white count");
        assert_eq!(got.tnb, exp.tnb, "{what}: threat black count");
        let mut gw: Vec<u16> = got.tw[..got.tnw as usize].to_vec();
        let mut ew: Vec<u16> = exp.tw[..exp.tnw as usize].to_vec();
        gw.sort_unstable();
        ew.sort_unstable();
        assert_eq!(gw, ew, "{what}: threat white list");
        let mut gb: Vec<u16> = got.tb[..got.tnb as usize].to_vec();
        let mut eb: Vec<u16> = exp.tb[..exp.tnb as usize].to_vec();
        gb.sort_unstable();
        eb.sort_unstable();
        assert_eq!(gb, eb, "{what}: threat black list");
        for (name, g, e) in [("white", &got.white, &exp.white), ("black", &got.black, &exp.black), ("threat_white", &got.threat_white, &exp.threat_white), ("threat_black", &got.threat_black, &exp.threat_black)] {
            for i in 0..H {
                if g[i] != e[i] {
                    panic!("{what}: {name} accumulator [{i}] update {} refresh {}", g[i], e[i]);
                }
            }
        }
    }

    fn patterned() -> Network {
        let mut ft = vec![0i16; INPUTS * H];
        for f in 0..INPUTS {
            for i in 0..H {
                ft[f * H + i] = ((f + i * 13) % 11) as i16 - 5;
            }
        }
        let mut bias = [0i16; H];
        for i in 0..H { bias[i] = (i as i16 % 5) - 2; }
        Network {
            ft_bias: bias,
            ft: ft.into_boxed_slice(),
            threat_ft_bias: [1; H],
            threat_ft: (0..THREAT_DIM * H).map(|i| ((i * 7) % 13) as i16 - 6).collect::<Vec<_>>().into_boxed_slice(),
            l1_bias: [0; L2],
            l1p: vec![0i16; L1IN * L2].into_boxed_slice(),
            l1: vec![0i16; L1IN * L2].into_boxed_slice(),
            l3_bias: [0; L3],
            l3: vec![0i16; L2 * L3].into_boxed_slice(),
            l2_bias: [0; OB],
            l2: [[0; L3]; OB],
            psqt: (0..INPUTS * OB).map(|i| ((i * 7) % 13) as i32 - 6).collect::<Vec<_>>().into_boxed_slice(),
        }
    }

    fn check_line(net: &Network, mut board: Board, n: usize) {
        let mut acc = net.refresh(&board);
        for ply in 0..n {
            let Some(m) = MoveGen::new_legal(&board).next() else { break };
            let after = board.make_move_new(m);
            acc = net.update(&acc, &board, &after, m);
            assert_acc(&acc, &net.refresh(&after), &format!("ply {ply} {m}"));
            board = after;
        }
    }

    fn check_move(net: &Network, fen: &str, mv: &str) {
        let board = Board::from_str(fen).unwrap_or_else(|_| panic!("fen {fen}"));
        let m = ChessMove::from_str(mv).unwrap();
        assert!(MoveGen::new_legal(&board).any(|x| x == m), "{mv} not legal");
        let after = board.make_move_new(m);
        let got = net.update(&net.refresh(&board), &board, &after, m);
        assert_acc(&got, &net.refresh(&after), mv);
        check_line(net, after, 4);
    }

    #[test]
    fn start_position_is_symmetric() {
        let f = features(&Board::default());
        assert_eq!(f.nw, 31, "every piece except the friendly king");
        assert_eq!(f.nb, 31);
        let mut w = f.white[..31].to_vec();
        let mut b = f.black[..31].to_vec();
        w.sort_unstable();
        b.sort_unstable();
        assert_eq!(w, b, "the starting position is the same from both sides");
        assert!(w.windows(2).all(|c| c[0] != c[1]), "duplicate feature");
        assert!(w.iter().all(|i| (*i as usize) < INPUTS));
    }

    #[test]
    fn incremental_matches_refresh() {
        let net = patterned();
        check_line(&net, Board::default(), 24);
        for (fen, mv) in [
            ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "e4d5"),
            ("rnbqkbnr/ppp2ppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e5d6"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
            ("8/P7/8/8/8/8/8/K6k w - - 0 1", "a7a8q"),
            ("8/P7/8/8/8/8/8/K6k w - - 0 1", "a7a8n"),
            ("k7/8/8/8/8/8/p7/7K b - - 0 1", "a2a1q"),
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2"),
            ("4k3/8/8/8/3K4/8/8/8 w - - 0 1", "d4e4"),
        ] {
            check_move(&net, fen, mv);
        }
    }

    #[test]
    fn quantization_matches_the_logit_scale() {
        let ft = vec![0f32; INPUTS * H];
        let ft_bias = vec![0f32; H];
        let l1 = vec![0f32; L1IN * L2];
        let l1_bias = vec![0f32; L2];
        let l3 = vec![0f32; L2 * L3];
        let l3b = vec![0f32; L3];
        let psq = vec![0f32; INPUTS * OB];
        let l2 = vec![0f32; OB * L3];
        let board = Board::default();
        let bk = out_bucket(&board);
        assert_eq!(bk, OB - 1, "32 pieces use the last output set");
        let threat_ft = vec![0f32; THREAT_DIM * H];
        let threat_bias = vec![0f32; H];
        let zero = quantize(&ft, &ft_bias, &l1, &l1_bias, &l3, &l3b, &l2, &[0.0; OB], &psq, &threat_ft, &threat_bias);
        assert_eq!(zero.cp_white(&zero.refresh(&board), Color::White, bk), 0);

        // Only the active bucket's bias counts.
        let z100 = 100.0 * std::f32::consts::LN_10 / 400.0;
        let mut biases = [0.0f32; OB];
        biases[bk] = z100;
        biases[0] = 5.0;
        let net = quantize(&ft, &ft_bias, &l1, &l1_bias, &l3, &l3b, &l2, &biases, &psq, &threat_ft, &threat_bias);
        let acc = net.refresh(&board);
        let cp = net.cp_white(&acc, Color::White, bk);
        assert!((cp - 100).abs() <= 1, "output bias should be +100cp, got {cp}");
        assert_eq!(net.cp_white(&acc, Color::Black, bk), -cp);

        // One active input through clipped ReLU, the 32-wide layer, and the output.
        let mut bias = ft_bias.clone();
        bias[0] = 128.0 / 255.0;
        bias[H / 2] = 1.0;
        let mut w1 = l1.clone();
        w1[0] = 1.0;
        let mut w3 = l3.clone();
        w3[0] = 1.0;
        let mut w2 = l2.clone();
        w2[bk * L3] = 1.0;
        let chain = quantize(&ft, &bias, &w1, &l1_bias, &w3, &l3b, &w2, &[0.0; OB], &psq, &threat_ft, &threat_bias);
        let got = chain.cp_white(&chain.refresh(&board), Color::White, bk);
        assert!((got - 87).abs() <= 1, "hidden chain off by more than 1cp ({got})");
    }

    #[test]
    fn output_bucket_by_piece_count() {
        let b = |fen: &str| out_bucket(&Board::from_str(fen).unwrap());
        assert_eq!(b("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 0);
        assert_eq!(b("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"), 0);
        assert_eq!(b("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), OB - 1);
    }

    #[test]
    fn save_load_round_trip() {
        let net = patterned();
        let path = std::env::temp_dir().join("rook_nnue_roundtrip.bin");
        net.save(&path).unwrap();
        let back = Network::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(net.ft_bias, back.ft_bias);
        assert_eq!(&net.ft[..], &back.ft[..]);
        assert_eq!(net.l2_bias, back.l2_bias);
        assert_eq!(net.l2, back.l2);
    }

    #[test]
    fn logit_inverts_the_win_mapping() {
        for cp in [-800.0, -30.0, 0.0, 120.0, 400.0] {
            let z = cp * std::f32::consts::LN_10 / 400.0;
            assert!((cp_from_logit(z) - cp).abs() < 1e-3);
            let w = win_from_cp(cp);
            let logit = (w / (1.0 - w)).ln();
            assert!((logit - z).abs() < 1e-3, "cp {cp}");
        }
    }
}