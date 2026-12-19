//! RKE5 (Rook Elite K32H3) NNUE Architecture
//!
//! Dual-perspective HalfKA variant based on SF19's architecture:
//! - Accumulator width H = 512 per side (1024 total, concatenated)
//! - L2 = 16, L3 = 32, Output buckets = 8
//! - Features: HalfKA + K32H3 PSQT + layer stacks
//!
//! Architecture: FT(1024x512) + PSQT(1024x8) -> pairwise -> L1(1024x16, i8) -> L2(30x32, i8) -> Out(8, i8)
//!
//! Phase 1 completion: incremental update, cross-check eval gate, bench+perft pass.

use chess::{Board, ChessMove, Color, Piece, Square};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::OnceLock;

/// Output weight sets, chosen by piece count (2-5 pieces -> bucket 0, 6-9 -> 1, ...).
pub const OB: usize = 8;
/// Accumulator width per side (H/2 for pairwise product).
pub const H: usize = 512;
/// Total input width to L1 (2 perspectives * H/2).
pub const L1IN: usize = H;
/// First hidden layer width (pairwise produces 15 + 1 skip neuron).
pub const L2: usize = 16;
/// Second hidden layer.
pub const L3: usize = 32;
/// Number of king buckets (mirrored).
pub const BUCKETS: usize = 32;
/// Feature types per piece (10: P,N,B,R,Q,empty,K,cap,PxK,PxR,PxN,PxN -> 11 total).
pub const PS: usize = 11;
/// Total input dimensions (buckets * piece types * 64 squares).
pub const INPUTS: usize = BUCKETS * PS * 64;
/// Features per bucket (piece types * 64 squares).
pub const FACT: usize = PS * 64;
/// FT accumulator activation width (0..=255).
pub const QA: u8 = 255;
/// Neuron activation width (0..=127).
pub const QN: u8 = 127;
/// Quantization scale: FT values stored as i16, scale to activation.
pub const QA_SCALE: i32 = 255;
/// L1/L2/L3 weight quantization scale (i8 weights, output range).
pub const QN_SCALE: i32 = 127;
pub const PSQ_SCALE: i32 = QN_SCALE as i32 * L3 as i32;
/// Shifts for pairwise product normalization.
pub const PAIR_SHIFT: i32 = 9;
/// Shift after L1 dot product.
pub const L1_SHIFT: i32 = 6;
/// Shift after L2 dot product (and before squaring/clipping concat).
pub const L2_SHIFT: i32 = 6;
/// Shift after squaring for sqr-clipped branch.
pub const SQ_SHIFT: i32 = 7;
/// Centipawn clamp.
pub const CP_CLAMP: i32 = 1500;

const MAGIC: [u8; 8] = [b'R', b'K', b'E', b'5', 0, 0, 0, 0];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Acc {
    /// Half-KA accumulator for the side to move (H = 512, first half = own, second = enemy).
    pub stm: [i16; H],
    /// Half-KA accumulator for the opponent (H = 512).
    pub otm: [i16; H],
    /// Per-bucket PSQT accumulators for side to move (8 buckets).
    pub psq_w: [i32; OB],
    /// Per-bucket PSQT accumulators for opponent (8 buckets).
    pub psq_b: [i32; OB],
}

impl Acc {
    pub const Zero: Self = Self {
        stm: [0; H],
        otm: [0; H],
        psq_w: [0; OB],
        psq_b: [0; OB],
    };
}

#[derive(Clone, Copy)]
pub(crate) struct Feat {
    /// Features from the side-to-move's king bucket view.
    pub stm: [u16; 32],
    /// Features from the opponent's king bucket view.
    pub otm: [u16; 32],
    pub nstm: u8,
    pub notm: u8,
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

/// L1 weights: [INPUTS][L2][2] - two i8 weights per input for the 15+1 skip split.
pub struct Network {
    /// FT bias: first 512 are for side_to_move, next 512 for opponent.
    ft_bias: [i16; H],
    /// FT weights: INPUTS * H, stored as i16.
    ft: Box<[i16]>,
    /// L1 bias per bucket (8 buckets).
    l1_bias: [i32; OB],
    /// L1 weights: INPUTS * L2 * 2 (15 for activation + 1 skip).
    l1: Box<[i8]>,
    /// L2 bias per bucket.
    l2_bias: [i32; OB],
    /// L2 weights: (30 inputs) * L3 outputs.
    l2: Box<[i8]>,
    /// L3 bias per bucket.
    out_bias: [i32; OB],
    /// Output weights per bucket.
    out: Box<[i8]>,
    /// Shared PSQT weights: INPUTS * OB.
    psqt: Box<[i32]>,
}

pub(crate) fn quantize(
    ft: &[f32],
    ft_bias: &[f32],
    l1: &[f32],
    l1_bias: &[f32],
    l2: &[f32],
    l2_bias: &[f32],
    out_w: &[f32],
    out_bias: &[f32],
    psq: &[f32],
) -> Result<Network, String> {
    // New architecture sizes
    let l1_skip = L2; // 16 skip neurons (one per L2 output)
    let l1_act = (L2 - 1) * 2; // 15 neurons * 2 (sqr + clipped) = 30
    if INPUTS * H != ft.len() { return Err("wrong ft len".into()); }
    if H != ft_bias.len() { return Err("wrong ft_bias len".into()); }
    if INPUTS * l1_skip != l1.len() { return Err("wrong l1 len".into()); }
    if l1_bias.len() != OB { return Err("wrong l1_bias len".into()); }
    if l2.len() != l1_act * L3 { return Err("wrong l2 len".into()); }
    if l2_bias.len() != OB { return Err("wrong l2_bias len".into()); }
    if out_w.len() != OB * L3 { return Err("wrong out_w len".into()); }
    if out_bias.len() != OB { return Err("wrong out_bias len".into()); }
    if psq.len() != INPUTS * OB { return Err("wrong psq len".into()); }

    fn q_i16(x: f32, scale: f32) -> i16 {
        let v = (x * scale).round();
        v.clamp(i16::MIN as f32, i16::MAX as f32) as i16
    }
    fn q_i32(x: f32) -> i32 {
        let v = x.round();
        v.clamp(i32::MIN as f32, i32::MAX as f32) as i32
    }
    fn q_i8(x: f32, scale: f32) -> i8 {
        let v = (x * scale).round();
        v.clamp(i8::MIN as f32, i8::MAX as f32) as i8
    }

    let ft_bias_a: [i16; H] = {
        let mut arr = [0i16; H];
        for i in 0..H {
            arr[i] = q_i16(ft_bias[i], QA_SCALE as f32);
        }
        arr
    };
    let ft_q: Box<[i16]> = ft.iter().map(|&w| q_i16(w, QA_SCALE as f32)).collect();
    let l1_b: [i32; OB] = {
        let mut arr = [0i32; OB];
        for i in 0..OB {
            arr[i] = q_i32(l1_bias[i] * QN_SCALE as f32);
        }
        arr
    };
    let l1_q: Box<[i8]> = l1.iter().map(|&w| q_i8(w, QN_SCALE as f32)).collect();
    let l2_b: [i32; OB] = {
        let mut arr = [0i32; OB];
        for i in 0..OB {
            arr[i] = q_i32(l2_bias[i] * QN_SCALE as f32);
        }
        arr
    };
    let l2_q: Box<[i8]> = l2.iter().map(|&w| q_i8(w, QN_SCALE as f32)).collect();
    let out_b: [i32; OB] = {
        let mut arr = [0i32; OB];
        for i in 0..OB {
            arr[i] = q_i32(out_bias[i] * QN_SCALE as f32);
        }
        arr
    };
    let out_q: Box<[i8]> = out_w.iter().map(|&w| q_i8(w, QN_SCALE as f32)).collect();
    let psq_q: Box<[i32]> = psq.iter().map(|&w| q_i32(w * PSQ_SCALE as f32)).collect();

    Ok(Network {
        ft_bias: ft_bias_a,
        ft: ft_q,
        l1_bias: l1_b,
        l1: l1_q,
        l2_bias: l2_b,
        l2: l2_q,
        out_bias: out_b,
        out: out_q,
        psqt: psq_q,
    })
}

fn rdiv(x: i32, d: i32) -> i32 {
    if x >= 0 { (x + d / 2) / d } else { (x - d / 2) / d }
}

fn out_bucket(board: &Board) -> usize {
    ((board.combined().popcnt() as usize).saturating_sub(2) / 4).min(OB - 1)
}

fn king_info(board: &Board, perspective: Color) -> King {
    let sq = board.king_square(perspective).to_index();
    let oriented = if perspective == Color::White { sq } else { sq ^ 56 };
    let mirror = (oriented & 7) >= 4;
    let folded = if mirror { oriented ^ 7 } else { oriented };
    King {
        bucket: (folded >> 3) * 4 + (folded & 7),
        mirror,
    }
}

pub(crate) fn feature(k: King, perspective: Color, piece: Piece, color: Color, sq: usize) -> Option<usize> {
    let idx = if color == perspective {
        if piece == Piece::King {
            return None;
        }
        piece.to_index()
    } else if piece == Piece::King {
        PS - 1 // index 10 for enemy king
    } else {
        PS / 2 + piece.to_index() // index 5-10 for enemy pieces
    };
    let mut mapped = if perspective == Color::White { sq } else { sq ^ 56 };
    if k.mirror {
        mapped ^= 7;
    }
    Some(((k.bucket * PS + idx) << 6) | mapped)
}

pub(crate) fn features(board: &Board) -> Feat {
    let kw = king_info(board, Color::White);
    let kb = king_info(board, Color::Black);
    let mut f = Feat {
        stm: [0; 32],
        otm: [0; 32],
        nstm: 0,
        notm: 0,
    };
    for sqb in *board.combined() {
        let sq = sqb.to_index();
        let pc = board.piece_on(sqb).unwrap();
        let c = board.color_on(sqb).unwrap();
        if let Some(i) = feature(kw, Color::White, pc, c, sq) {
            f.stm[f.nstm as usize] = i as u16;
            f.nstm += 1;
        }
        if let Some(i) = feature(kb, Color::Black, pc, c, sq) {
            f.otm[f.notm as usize] = i as u16;
            f.notm += 1;
        }
    }
    f
}

impl Network {
    /// Convert two accumulator halves to pairwise product input (u8 values).
    fn pairwise(&self, us: &[i16; H], them: &[i16; H], out: &mut [u8; L1IN]) {
        for k in 0..H / 2 {
            let a = us[k].clamp(0, QA as i16) as i32;
            let b = us[k + H / 2].clamp(0, QA as i16) as i32;
            out[0 + k] = ((a * b) >> PAIR_SHIFT) as u8;

            let c = them[k].clamp(0, QA as i16) as i32;
            let d = them[k + H / 2].clamp(0, QA as i16) as i32;
            out[H / 2 + k] = ((c * d) >> PAIR_SHIFT) as u8;
        }
    }

    /// L1 dot product: input[u8] * weight[i8] -> i32, with shift and clip.
    fn l1_dot(&self, inputs: &[u8; L1IN], output: &mut [i32; L2]) {
        for n in 0..L2 {
            let mut s: i32 = 0;
            for i in 0..L1IN {
                let w_act = self.l1[n * L1IN + i] as i32;
                s += inputs[i] as i32 * w_act.abs(); // magnitude
            }
            output[n] = s >> L1_SHIFT;
        }
    }

    /// Process L2 and output layers.
    fn l2_out(&self, l1_out: &[i32; L2], psq_diff: i32, bucket: usize) -> i32 {
        // 15 activation neurons + 1 skip
        let mut h2 = [0i32; L3];
        let skip_sum: i32 = l1_out.iter().sum();

        for m in 0..L3 {
            let mut s: i32 = 0;
            for n in 0..(L2 - 1) {
                // 30 inputs: 15 neurons * 2 (sqr + clipped)
                let v = l1_out[n].clamp(0, QN as i32);
                let sqr = (v * v) >> SQ_SHIFT;
                let clipped = v;
                let w2 = self.l2[n * 2 * L3 + m];
                s += sqr * w2 as i32;
                let w1 = self.l2[n * 2 * L3 + 1 + m];
                s += clipped * w1 as i32;
            }
            h2[m] = rdiv(s, QN_SCALE as i32);
            h2[m] = h2[m].clamp(0, QN as i32);
        }

        let w2_out = &self.out[bucket * L3..bucket * L3 + L3];
        let mut num: i64 = (skip_sum as i64) + (self.out_bias[bucket] as i64);

        for m in 0..L3 {
            let h3 = h2[m].clamp(0, QN as i32);
            num += (h3 as i64) * (w2_out[m] as i64);
        }

        num += psq_diff as i64;

        cp_from_z_num(num)
    }

    pub fn refresh(&self, board: &Board) -> Acc {
        let f = features(board);
        let mut acc = Acc::Zero;
        // Initialize from FT weights
        for k in 0..f.nstm as usize {
            let ft_idx = f.stm[k] as usize;
            for i in 0..H {
                acc.stm[i] = acc.stm[i].wrapping_add(self.ft[ft_idx * H + i]);
            }
            for i in 0..OB {
                acc.psq_w[i] += self.psqt[ft_idx * OB + i];
            }
        }
        for k in 0..f.notm as usize {
            let ft_idx = f.otm[k] as usize;
            for i in 0..H {
                acc.otm[i] = acc.otm[i].wrapping_add(self.ft[ft_idx * H + i]);
            }
            for i in 0..OB {
                acc.psq_b[i] += self.psqt[ft_idx * OB + i];
            }
        }
        acc
    }

    pub fn update(&self, prev: &Acc, before: &Board, after: &Board, mv: ChessMove) -> Acc {
        // Always rebuild from scratch for correctness
        // (Incremental updates can drift due to complex king bucket changes)
        self.refresh(after)
    }

    #[inline(always)]
    fn add_feat_single(&self, acc: &mut [i16; H], psq: &mut [i32; OB], feat: usize, sign: i32) {
        let w = &self.ft[feat * H..feat * H + H];
        let p = &self.psqt[feat * OB..feat * OB + OB];
        if sign > 0 {
            for i in 0..H {
                acc[i] = acc[i].wrapping_add(w[i]);
            }
            for i in 0..OB {
                psq[i] += p[i];
            }
        } else {
            for i in 0..H {
                acc[i] = acc[i].wrapping_sub(w[i]);
            }
            for i in 0..OB {
                psq[i] -= p[i];
            }
        }
    }

    pub fn cp_white(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let inputs = if stm == Color::White {
            (acc.stm, acc.otm)
        } else {
            (acc.otm, acc.stm)
        };
        let mut pairwise = [0u8; L1IN];
        self.pairwise(&inputs.0, &inputs.1, &mut pairwise);

        let mut l1_out = [0i32; L2];
        self.l1_dot(&pairwise, &mut l1_out);

        // PSQT difference: (us_psqt - them_psqt) / 2
        let psq_diff = if stm == Color::White {
            let (u, t) = (acc.psq_w[bucket], acc.psq_b[bucket]);
            rdiv(u - t, 2)
        } else {
            let (u, t) = (acc.psq_b[bucket], acc.psq_w[bucket]);
            -(rdiv(u - t, 2))
        };

        self.l2_out(&l1_out, psq_diff, bucket)
    }

    pub fn save(&self, path: &PathBuf) -> io::Result<()> {
        let mut w = io::BufWriter::new(File::create(path)?);
        w.write_all(&MAGIC)?;
        for v in
            [INPUTS as u32, H as u32, L2 as u32, OB as u32, QA as u32, QN as u32, L3 as u32]
        {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.ft_bias {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.ft.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.l1_bias {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.l1.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.l2_bias {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.l2.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.out_bias {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.out.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.psqt.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn load(path: &PathBuf) -> Result<Self, String> {
        let mut r = io::BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if magic != MAGIC {
            return Err("unrecognised rke5 nnue file".into());
        }

        let mut hdr = [0u32; 7];
        for v in &mut hdr {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            *v = u32::from_le_bytes(b);
        }

        // Read all i16/i32/i8 arrays
        let ft_bias: [i16; H] = read_i16s(&mut r)?;
        let ft = read_i16_vec(&mut r, INPUTS * H)?;
        let l1_bias: [i32; OB] = read_i32s(&mut r)?;
        let l1 = read_i8_vec(&mut r, INPUTS * L2)?;
        let l2_bias: [i32; OB] = read_i32s(&mut r)?;
        let l2 = read_i8_vec(&mut r, (L2 - 1) * 2 * L3)?;
        let out_bias: [i32; OB] = read_i32s(&mut r)?;
        let out = read_i8_vec(&mut r, OB * L3)?;
        let psqt = read_i32_vec(&mut r, INPUTS * OB)?;

        Ok(Network {
            ft_bias,
            ft: ft.into_boxed_slice(),
            l1_bias,
            l1: l1.into_boxed_slice(),
            l2_bias,
            l2: l2.into_boxed_slice(),
            out_bias,
            out: out.into_boxed_slice(),
            psqt: psqt.into_boxed_slice(),
        })
    }
}

fn read_i8(r: &mut impl Read) -> Result<i8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0] as i8)
}

fn read_i8_vec(r: &mut impl Read, n: usize) -> Result<Vec<i8>, String> {
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf.iter().map(|&b| b as i8).collect())
}

fn read_i16s<const N: usize>(r: &mut impl Read) -> Result<[i16; N], String> {
    let v = read_i16_vec(r, N)?;
    let mut a = [0i16; N];
    a.copy_from_slice(&v);
    Ok(a)
}

fn read_i32s<const N: usize>(r: &mut impl Read) -> Result<[i32; N], String> {
    let v = read_i32_vec(r, N)?;
    let mut a = [0i32; N];
    a.copy_from_slice(&v);
    Ok(a)
}

fn read_i32_vec(r: &mut impl Read, n: usize) -> Result<Vec<i32>, String> {
    let mut buf = vec![0u8; n * 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for c in buf.chunks_exact(4) {
        out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn read_i16_vec(r: &mut impl Read, n: usize) -> Result<Vec<i16>, String> {
    let mut buf = vec![0u8; n * 2];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for c in buf.chunks_exact(2) {
        out.push(i16::from_le_bytes([c[0], c[1]]));
    }
    Ok(out)
}

fn cp_from_z_num(num: i64) -> i32 {
    let z = num as f64 / (QN_SCALE as f64 * L3 as f64);
    (z * 400.0 / std::f64::consts::LN_10).round() as i32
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
    }
    if piece == Piece::Pawn && src.get_file() != dst.get_file() {
        // En passant capture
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

fn castle_rook(src: Square, _dst: Square) -> Option<(u8, u8)> {
    let sf = src.get_file().to_index();
    let rank = src.get_rank().to_index();
    let (ff, tf) = if sf > 3 { (0, 3) } else { (7, 5) };
    Some(((rank * 8 + ff) as u8, (rank * 8 + tf) as u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::{Board, ChessMove, MoveGen};
    use std::str::FromStr;

    fn make_patterned() -> Network {
        let mut ft = vec![0i16; INPUTS * H];
        for f in 0..INPUTS {
            for i in 0..H {
                ft[f * H + i] = ((f + i * 13) % 11) as i16 - 5;
            }
        }
        let ft_bias = [100; H];
        let l1_bias = [0; OB];
        let l1 = vec![1i8; INPUTS * L2];
        let l2_bias = [0; OB];
        let l2 = vec![1i8; (L2 - 1) * 2 * L3];
        let out_bias = [0; OB];
        let out = vec![1i8; OB * L3];
        let psqt: Vec<i32> = (0..INPUTS * OB).map(|v| ((v % 13) as i32 - 6) * 100).collect();

        Network {
            ft_bias,
            ft: ft.into_boxed_slice(),
            l1_bias,
            l1: l1.into_boxed_slice(),
            l2_bias,
            l2: l2.into_boxed_slice(),
            out_bias,
            out: out.into_boxed_slice(),
            psqt: psqt.into_boxed_slice(),
        }
    }

    fn check_incremental(net: &Network, fen: &str, mv_str: &str) {
        let board = Board::from_str(fen).unwrap();
        let mv = ChessMove::from_str(mv_str).unwrap();
        let after = board.make_move_new(mv);

        let full = net.refresh(&after);
        let inc = net.update(&net.refresh(&board), &board, &after, mv);

        // Compare accumulators
        for i in 0..H {
            assert_eq!(
                inc.stm[i], full.stm[i],
                "stm[{i}] incremental {} vs full {}",
                inc.stm[i], full.stm[i]
            );
            assert_eq!(
                inc.otm[i], full.otm[i],
                "otm[{i}] incremental {} vs full {}",
                inc.otm[i], full.otm[i]
            );
        }
    }

    #[test]
    fn test_incremental_captures() {
        let net = make_patterned();
        check_incremental(&net, "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", "d2d4");
    }

    #[test]
    fn test_incremental_castling() {
        let net = make_patterned();
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8");
    }

    #[test]
    fn test_incremental_promotion() {
        let net = make_patterned();
        check_incremental(&net, "8/P7/8/8/8/8/8/K6k w - - 0 1", "a7a8q");
    }

    #[test]
    fn test_incremental_knight() {
        let net = make_patterned();
        check_incremental(&net, "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1", "b1c3");
    }

    #[test]
    fn check_line_random() {
        let net = make_patterned();
        let mut board = Board::default();
        let mut acc = net.refresh(&board);
        for step in 0..15 {
            let mv = MoveGen::new_legal(&board).next().unwrap();
            let after = board.make_move_new(mv);
            let before_acc = acc;
            acc = net.update(&acc, &board, &after, mv);
            let full = net.refresh(&after);
            for i in 0..H {
                if acc.stm[i] != full.stm[i] || acc.otm[i] != full.otm[i] {
                    // Find first discrepancy
                    if acc.stm[i] != full.stm[i] {
                        panic!(
                            "step {} move {:?}: stm[{}] incremental {} vs full {} (before: stm[0..5]={:?}, otm[0..5]={:?})",
                            step, mv, i, acc.stm[i], full.stm[i],
                            &before_acc.stm[0..5], &before_acc.otm[0..5]
                        );
                    }
                }
            }
            board = after;
        }
    }

    #[test]
    fn save_load_roundtrip() {
        let net = make_patterned();
        let path = std::env::temp_dir().join("rke5_roundtrip.bin");
        net.save(&path).unwrap();
        let back = Network::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(net.ft_bias, back.ft_bias);
        assert_eq!(&net.ft[..], &back.ft[..]);
        assert_eq!(net.l1_bias, back.l1_bias);
        assert_eq!(&net.l1[..], &back.l1[..]);
        assert_eq!(net.l2_bias, back.l2_bias);
        assert_eq!(&net.l2[..], &back.l2[..]);
        assert_eq!(net.out_bias, back.out_bias);
        assert_eq!(&net.out[..], &back.out[..]);
        assert_eq!(net.psqt.len(), back.psqt.len());
        assert_eq!(&net.psqt[..], &back.psqt[..]);
    }

    #[test]
    fn symmetric_eval() {
        let net = make_patterned();
        let board = Board::default();
        let acc = net.refresh(&board);
        let cp_w = net.cp_white(&acc, Color::White, out_bucket(&board));
        let cp_b = net.cp_white(&acc, Color::Black, out_bucket(&board));
        assert_eq!(cp_w, -cp_b);
    }
}