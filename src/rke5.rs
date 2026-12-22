//! RKE5 (Rook Elite K32H3) NNUE architecture and inference.
//!
//! Dual-perspective HalfKA with a pairwise feature transformer and a
//! SCReLU+ClippedReLU head:
//!
//!   FT (22528 x 512, i16) -> pairwise (512 u8) -> L1 (512 x 16, i8)
//!     -> concat SCReLU+ClippedReLU (32) -> L2 (32 x 32, i8)
//!     -> output (32 x 1 per bucket, i8) + PSQT (22528 x 8, i32)
//!
//! Scales (float -> int): FT x255 (i16), hidden weights/biases x127 (i8/i32),
//! output/PSQT x16129 (i32). The integer head mirrors the float reference in
//! `eval_f32`; both are kept in sync by the quantize round-trip test.
//!
//! Accumulators are per colour perspective (white/black), updated incrementally:
//! a king move rebuilds that perspective, everything else applies move edits.
//! The side to move is handled in `cp_white` by swapping the perspectives.

use chess::{Board, ChessMove, Color, Piece, Square};
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;

/// Output weight sets, chosen by piece count (2-5 pieces -> bucket 0, ...).
pub const OB: usize = 8;
/// Accumulator width per perspective.
pub const H: usize = 512;
/// Pairwise inputs per perspective (H/2), total L1 inputs (2 perspectives).
pub const L1IN: usize = H;
/// First hidden layer width (L1 neurons).
pub const L2: usize = 16;
/// Second hidden layer width (also the output width).
pub const L3: usize = 32;
/// Number of king buckets (mirrored, 32).
pub const BUCKETS: usize = 32;
/// Feature types per perspective (10 piece types + enemy king).
pub const PS: usize = 11;
/// Total input dimensions (buckets * piece types * 64 squares).
pub const INPUTS: usize = BUCKETS * PS * 64;
/// FT accumulator activation range (0..=255).
pub const QA: u8 = 255;
/// Neuron activation range (0..=127).
pub const QN: u8 = 127;
/// FT quantization scale.
pub const QA_SCALE: i32 = 255;
/// Hidden weight/bias quantization scale.
pub const QN_SCALE: i32 = 127;
/// Output/PSQT quantization scale (127*127).
pub const PSQ_SCALE: i32 = QN_SCALE * QN_SCALE;
/// Pairwise product shift (a*b >> 9, 0..=127).
pub const PAIR_SHIFT: i32 = 9;
/// L1 dot shift (divide by ~127).
pub const L1_SHIFT: i32 = 7;
/// L2 dot shift (divide by ~127).
pub const L2_SHIFT: i32 = 7;
/// SCReLU square shift (v*v >> 7, 0..=126 for v <= 127).
pub const SQ_SHIFT: i32 = 7;
/// Centipawn clamp.
pub const CP_CLAMP: i32 = 1500;

const MAGIC: [u8; 8] = *b"RKE5\x01\0\0\0";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Acc {
    /// White-perspective accumulator (H = 512).
    pub stm: [i16; H],
    /// Black-perspective accumulator (H = 512).
    pub otm: [i16; H],
    /// Per-bucket PSQT accumulators for the white perspective (8 buckets).
    pub psq_w: [i32; OB],
    /// Per-bucket PSQT accumulators for the black perspective (8 buckets).
    pub psq_b: [i32; OB],
}

impl Acc {
    pub const ZERO: Self = Self {
        stm: [0; H],
        otm: [0; H],
        psq_w: [0; OB],
        psq_b: [0; OB],
    };
}

#[derive(Clone, Copy)]
pub(crate) struct Feat {
    /// Features from the white king bucket view.
    pub stm: [u16; 32],
    /// Features from the black king bucket view.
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
    sub: [(Piece, Color, u8); 6],
    add: [(Piece, Color, u8); 6],
    ns: u8,
    na: u8,
}

impl Edits {
    fn new() -> Self {
        Self {
            sub: [(Piece::Pawn, Color::White, 0); 6],
            add: [(Piece::Pawn, Color::White, 0); 6],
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

/// L1 weights, neuron-major: [L2][L1IN].
pub struct Network {
    /// FT bias (shared by both perspectives), H values.
    ft_bias: [i16; H],
    /// FT weights: INPUTS * H, i16.
    ft: Box<[i16]>,
    /// L1 bias per neuron (shared across buckets), L2 values.
    l1_bias: [i32; L2],
    /// L1 weights: L1IN * L2, i8, neuron-major.
    l1: Box<[i8]>,
    /// L2 bias per neuron (shared across buckets), L3 values.
    l2_bias: [i32; OB * L3],
    /// L2 weights: OB * L2 * 2 * L3, i8; layout [bucket][n][screlu|clipped][m] (RE1).
    l2: Box<[i8]>,
    /// Output bias per bucket, OB values, PSQ_SCALE scale.
    out_bias: [i32; OB],
    /// Output weights per bucket, OB * L3, i8.
    out: Box<[i8]>,
    /// PSQT weights: INPUTS * OB, i32, PSQ_SCALE scale.
    psqt: Box<[i32]>,
}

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

/// Quantize unit-scale float weights into the int format.
///
/// Layouts (all row-major, matching `eval_f32` and the saved file):
/// - `ft`: [INPUTS][H]
/// - `l1`: [L2][L1IN]
/// - `l2`: [L2][2][L3] (index (n*2+L)*L3+m, L=0 SCReLU, 1 clipped)
/// - `out_w`: [OB][L3]
/// - `psq`: [INPUTS][OB]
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
    let expect = |len: usize, want: usize, what: &str| -> Result<(), String> {
        if len != want { Err(format!("wrong {what} len: got {len}, want {want}")) } else { Ok(()) }
    };
    expect(ft.len(), INPUTS * H, "ft")?;
    expect(ft_bias.len(), H, "ft_bias")?;
    expect(l1.len(), L1IN * L2, "l1")?;
    expect(l1_bias.len(), L2, "l1_bias")?;
    expect(l2.len(), OB * L2 * 2 * L3, "l2")?;
    expect(l2_bias.len(), OB * L3, "l2_bias")?;
    expect(out_w.len(), OB * L3, "out_w")?;
    expect(out_bias.len(), OB, "out_bias")?;
    expect(psq.len(), INPUTS * OB, "psq")?;

    let ft_bias_a: [i16; H] = std::array::from_fn(|i| q_i16(ft_bias[i], QA_SCALE as f32));
    let ft_q: Box<[i16]> = ft.iter().map(|&w| q_i16(w, QA_SCALE as f32)).collect();
    let l1_b: [i32; L2] = std::array::from_fn(|i| q_i32(l1_bias[i] * QN_SCALE as f32));
    let l1_q: Box<[i8]> = l1.iter().map(|&w| q_i8(w, QN_SCALE as f32)).collect();
    let l2_b: [i32; OB * L3] = std::array::from_fn(|i| q_i32(l2_bias[i] * QN_SCALE as f32));
    let l2_q: Box<[i8]> = l2.iter().map(|&w| q_i8(w, QN_SCALE as f32)).collect();
    let out_b: [i32; OB] = std::array::from_fn(|i| q_i32(out_bias[i] * PSQ_SCALE as f32));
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

impl Network {
    /// Dequantize to unit-scale floats, in `quantize` argument order:
    /// (ft, ft_bias, l1, l1_bias, l2, l2_bias, out_w, out_bias, psq).
    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = |v: &[i16], s: f32| v.iter().map(|&x| x as f32 / s).collect::<Vec<f32>>();
        let d8 = |v: &[i8], s: f32| v.iter().map(|&x| x as f32 / s).collect::<Vec<f32>>();
        let d32 = |v: &[i32], s: f32| v.iter().map(|&x| x as f32 / s).collect::<Vec<f32>>();
        (
            d(&self.ft, QA_SCALE as f32),
            d(&self.ft_bias, QA_SCALE as f32),
            d8(&self.l1, QN_SCALE as f32),
            d32(&self.l1_bias, QN_SCALE as f32),
            d8(&self.l2, QN_SCALE as f32),
            d32(&self.l2_bias, QN_SCALE as f32),
            d8(&self.out, QN_SCALE as f32),
            d32(&self.out_bias, PSQ_SCALE as f32),
            d32(&self.psqt, PSQ_SCALE as f32),
        )
    }
}

pub fn out_bucket(board: &Board) -> usize {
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
        PS / 2 + piece.to_index() // index 5-9 for enemy pieces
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
    fn gather_persp(&self, feats: &[u16; 32], n: u8) -> ([i16; H], [i32; OB]) {
        let mut acc = self.ft_bias;
        let mut psq = [0i32; OB];
        for k in 0..n as usize {
            let f = feats[k] as usize;
            let w = &self.ft[f * H..f * H + H];
            let p = &self.psqt[f * OB..f * OB + OB];
            for i in 0..H {
                acc[i] = acc[i].wrapping_add(w[i]);
            }
            for j in 0..OB {
                psq[j] += p[j];
            }
        }
        (acc, psq)
    }

    /// Convert one perspective's accumulator to pairwise inputs (0..=127).
    fn pairwise_persp(us: &[i16; H], out: &mut [u8; H / 2]) {
        for k in 0..H / 2 {
            let a = us[k].clamp(0, QA as i16) as i32;
            let b = us[k + H / 2].clamp(0, QA as i16) as i32;
            out[k] = ((a * b) >> PAIR_SHIFT) as u8;
        }
    }

    /// L1 dot product with bias; result in the 0..=127 scale.
    fn l1_dot(&self, inputs: &[u8; L1IN], output: &mut [i32; L2]) {
        for n in 0..L2 {
            let mut s: i32 = 0;
            let row = &self.l1[n * L1IN..(n + 1) * L1IN];
            for i in 0..L1IN {
                s += inputs[i] as i32 * row[i] as i32;
            }
            output[n] = (s >> L1_SHIFT) + self.l1_bias[n];
        }
    }

    /// L2 + output layers. `l1_out` is the clipped 0..=127 L1 activation.
    fn l2_out(&self, l1_out: &[i32; L2], psq_diff: i32, bucket: usize) -> i32 {
        let mut h2 = [0i32; L3];
        for m in 0..L3 {
            let mut s: i32 = 0;
            for n in 0..L2 {
                let v = l1_out[n].clamp(0, QN as i32);
                let sc = (v * v) >> SQ_SHIFT;
                let base = ((bucket * L2 + n) * 2) * L3 + m;
                s += self.l2[base] as i32 * sc;
                s += self.l2[base + L3] as i32 * v;
            }
            // Bias is quantized at QN scale, so it is added after the shift
            // (like l1_bias), not before it.
            h2[m] = ((s >> L2_SHIFT) + self.l2_bias[bucket * L3 + m]).clamp(0, QN as i32);
        }

        let mut num: i64 = self.out_bias[bucket] as i64;
        for m in 0..L3 {
            num += (h2[m] as i64) * (self.out[bucket * L3 + m] as i64);
        }
        num += psq_diff as i64;
        cp_from_z_num(num)
    }

    pub fn refresh(&self, board: &Board) -> Acc {
        let f = features(board);
        let (white, psq_w) = self.gather_persp(&f.stm, f.nstm);
        let (black, psq_b) = self.gather_persp(&f.otm, f.notm);
        Acc { stm: white, otm: black, psq_w, psq_b }
    }

    /// Move `mv` was just played from `before` to `after`. A king move rebuilds
    /// that perspective; every other change adds and removes a handful of features.
    pub fn update(&self, prev: &Acc, before: &Board, after: &Board, mv: ChessMove) -> Acc {
        let e = edits(before, mv);
        let src = mv.get_source();
        let mover = before.color_on(src).unwrap();
        let piece = before.piece_on(src).unwrap();
        let mut out = *prev;
        for persp in [Color::White, Color::Black] {
            let (slot, pq) = if persp == Color::White {
                (&mut out.stm, &mut out.psq_w)
            } else {
                (&mut out.otm, &mut out.psq_b)
            };
            if piece == Piece::King && mover == persp {
                let f = features(after);
                let (acc, psq) = if persp == Color::White {
                    self.gather_persp(&f.stm, f.nstm)
                } else {
                    self.gather_persp(&f.otm, f.notm)
                };
                *slot = acc;
                *pq = psq;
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
        out
    }

    #[inline(always)]
    fn add_feat(&self, acc: &mut [i16; H], psq: &mut [i32; OB], feat: usize, sign: i32) {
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

    #[inline(always)]
    fn pairwise(&self, us: &[i16; H], them: &[i16; H], out: &mut [u8; L1IN]) {
        let mut a = [0u8; H / 2];
        let mut b = [0u8; H / 2];
        Self::pairwise_persp(us, &mut a);
        Self::pairwise_persp(them, &mut b);
        out[..H / 2].copy_from_slice(&a);
        out[H / 2..].copy_from_slice(&b);
    }

    /// Centipawns from white's point of view.
    pub fn cp_white(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let (us, them) = if stm == Color::White {
            (&acc.stm, &acc.otm)
        } else {
            (&acc.otm, &acc.stm)
        };
        let mut pairwise = [0u8; L1IN];
        self.pairwise(us, them, &mut pairwise);

        let mut l1_out = [0i32; L2];
        self.l1_dot(&pairwise, &mut l1_out);

        let psq_diff = if stm == Color::White {
            rdiv(acc.psq_w[bucket] - acc.psq_b[bucket], 2)
        } else {
            rdiv(acc.psq_b[bucket] - acc.psq_w[bucket], 2)
        };

        let stm_cp = self.l2_out(&l1_out, psq_diff, bucket);
        // `cp_white` is white's point of view: negate the side-to-move score
        // when Black is to move (the head outputs the side-to-move perspective).
        if stm == Color::White { stm_cp } else { -stm_cp }
    }

    pub fn save(&self, path: &PathBuf) -> io::Result<()> {
        let mut w = io::BufWriter::new(File::create(path)?);
        w.write_all(&MAGIC)?;
        for v in [INPUTS as u32, H as u32, L2 as u32, OB as u32, QA as u32, QN as u32, L3 as u32] {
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
        if hdr[0] != INPUTS as u32
            || hdr[1] != H as u32
            || hdr[2] != L2 as u32
            || hdr[3] != OB as u32
            || hdr[4] != QA as u32
            || hdr[5] != QN as u32
            || hdr[6] != L3 as u32
        {
            return Err("rke5 header mismatch".into());
        }

        let ft_bias: [i16; H] = read_i16s(&mut r)?;
        let ft = read_i16_vec(&mut r, INPUTS * H)?;
        let l1_bias: [i32; L2] = read_i32s(&mut r)?;
        let l1 = read_i8_vec(&mut r, L1IN * L2)?;
        let l2_bias: [i32; OB * L3] = read_i32s(&mut r)?;
        let l2 = read_i8_vec(&mut r, OB * L2 * 2 * L3)?;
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

/// Sorted white/black-perspective feature lists plus output bucket and side
/// to move, for tooling cross-checks against the Python feature extractor.
pub fn debug_features(board: &Board) -> (Vec<u16>, Vec<u16>, usize, bool) {
    let f = features(board);
    let mut w = f.stm[..f.nstm as usize].to_vec();
    let mut b = f.otm[..f.notm as usize].to_vec();
    w.sort_unstable();
    b.sort_unstable();
    (w, b, out_bucket(board), board.side_to_move() == Color::White)
}

/// Raw white-point-of-view centipawns for each FEN line in `path` (one FEN
/// per line, blank lines skipped). Used by the trainer cross-check so the
/// exported int net can be compared with a float reference without the search
/// or eval taper in the way.
pub fn eval_white_fens(net: &Network, path: &Path) -> io::Result<Vec<i32>> {
    let f = File::open(path)?;
    let mut r = io::BufReader::new(f);
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 { break; }
        let fen = line.trim();
        if fen.is_empty() { continue; }
        let Ok(b) = Board::from_str(fen) else { continue };
        let acc = net.refresh(&b);
        out.push(net.cp_white(&acc, b.side_to_move(), out_bucket(&b)));
    }
    Ok(out)
}

fn rdiv(x: i32, d: i32) -> i32 {
    if x >= 0 { (x + d / 2) / d } else { (x - d / 2) / d }
}

fn cp_from_z_num(num: i64) -> i32 {
    let z = num as f64 / PSQ_SCALE as f64;
    let cp = (z * 400.0 / std::f64::consts::LN_10).round();
    cp.clamp(-(CP_CLAMP as f64), CP_CLAMP as f64) as i32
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
        // En passant capture.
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

fn castle_rook(src: Square, dst: Square) -> Option<(u8, u8)> {
    let sf = src.get_file().to_index();
    let df = dst.get_file().to_index();
    if sf.abs_diff(df) != 2 {
        return None;
    }
    let rank = src.get_rank().to_index();
    let (ff, tf) = if df > sf { (7, 5) } else { (0, 3) };
    Some(((rank * 8 + ff) as u8, (rank * 8 + tf) as u8))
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

/// Float reference in side-to-move perspective, unit scale: activations
/// 0..=1, FT weights unit, hidden weights unit, output/PSQT in cp-ish units.
/// Mirrors the integer math exactly (pairwise a*b, L1/L2 divisions by 127,
/// output /16129 * 400/ln10).
pub fn eval_stm_f32(
    ft: &[f32],
    ft_bias: &[f32],
    l1: &[f32],
    l1_bias: &[f32],
    l2: &[f32],
    l2_bias: &[f32],
    out_w: &[f32],
    out_bias: &[f32],
    psq: &[f32],
    board: &Board,
    stm: Color,
    bucket: usize,
) -> f32 {
    let f = features(board);
    let mut w_acc = [0f32; H];
    let mut b_acc = [0f32; H];
    let mut w_psq = [0f32; OB];
    let mut b_psq = [0f32; OB];
    for i in 0..H {
        w_acc[i] = ft_bias[i];
        b_acc[i] = ft_bias[i];
    }
    for k in 0..f.nstm as usize {
        let feat = f.stm[k] as usize;
        let row = &ft[feat * H..feat * H + H];
        let p = &psq[feat * OB..feat * OB + OB];
        for i in 0..H {
            w_acc[i] += row[i];
        }
        for j in 0..OB {
            w_psq[j] += p[j];
        }
    }
    for k in 0..f.notm as usize {
        let feat = f.otm[k] as usize;
        let row = &ft[feat * H..feat * H + H];
        let p = &psq[feat * OB..feat * OB + OB];
        for i in 0..H {
            b_acc[i] += row[i];
        }
        for j in 0..OB {
            b_psq[j] += p[j];
        }
    }

    let (us, them, us_psq, them_psq) = if stm == Color::White {
        (&w_acc, &b_acc, &w_psq, &b_psq)
    } else {
        (&b_acc, &w_acc, &b_psq, &w_psq)
    };

    let mut pairwise = [0f32; L1IN];
    for k in 0..H / 2 {
        let a = us[k].clamp(0.0, 1.0);
        let b = us[k + H / 2].clamp(0.0, 1.0);
        pairwise[k] = a * b;
        let c = them[k].clamp(0.0, 1.0);
        let d = them[k + H / 2].clamp(0.0, 1.0);
        pairwise[H / 2 + k] = c * d;
    }

    let mut h1 = [0f32; L2];
    for n in 0..L2 {
        let mut s = l1_bias[n];
        for i in 0..L1IN {
            s += pairwise[i] * l1[n * L1IN + i];
        }
        h1[n] = s.clamp(0.0, 1.0);
    }

    let mut h2 = [0f32; L3];
    for m in 0..L3 {
        let mut s = l2_bias[bucket * L3 + m];
        for n in 0..L2 {
            let v = h1[n];
            s += v * v * l2[((bucket * L2 + n) * 2) * L3 + m];
            s += v * l2[((bucket * L2 + n) * 2 + 1) * L3 + m];
        }
        h2[m] = s.clamp(0.0, 1.0);
    }

    let mut num = out_bias[bucket];
    for m in 0..L3 {
        num += h2[m] * out_w[bucket * L3 + m];
    }
    let psq_diff = (us_psq[bucket] - them_psq[bucket]) / 2.0;
    num += psq_diff;

    let cp = num * 400.0 / (std::f64::consts::LN_10 as f32);
    cp.clamp(-CP_CLAMP as f32, CP_CLAMP as f32)
}

/// White-point-of-view float reference: negates the side-to-move score when
/// Black is to move, matching `Network::cp_white`.
pub fn eval_f32(
    ft: &[f32],
    ft_bias: &[f32],
    l1: &[f32],
    l1_bias: &[f32],
    l2: &[f32],
    l2_bias: &[f32],
    out_w: &[f32],
    out_bias: &[f32],
    psq: &[f32],
    board: &Board,
    stm: Color,
    bucket: usize,
) -> f32 {
    let cp = eval_stm_f32(ft, ft_bias, l1, l1_bias, l2, l2_bias, out_w, out_bias, psq, board, stm, bucket);
    if stm == Color::White { cp } else { -cp }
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
        let ft_bias: [i16; H] = std::array::from_fn(|i| (i as i16 % 7) - 3);
        let l1_bias: [i32; L2] = std::array::from_fn(|i| (i as i32 % 5) - 2);
        let l1: Vec<i8> = (0..L1IN * L2).map(|i| ((i % 7) as i8) - 3).collect();
        let l2_bias: [i32; OB * L3] = std::array::from_fn(|i| (i as i32 % 3) - 1);
        let l2: Vec<i8> = (0..OB * L2 * 2 * L3).map(|i| ((i % 5) as i8) - 2).collect();
        let out_bias: [i32; OB] = std::array::from_fn(|i| (i as i32 - 3) * 1000);
        let out: Vec<i8> = (0..OB * L3).map(|i| ((i % 9) as i8) - 4).collect();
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

        for i in 0..H {
            assert_eq!(inc.stm[i], full.stm[i], "stm[{i}] incremental {} vs full {} ({mv})", inc.stm[i], full.stm[i]);
            assert_eq!(inc.otm[i], full.otm[i], "otm[{i}] incremental {} vs full {} ({mv})", inc.otm[i], full.otm[i]);
        }
        assert_eq!(inc.psq_w, full.psq_w, "psq_w ({mv})");
        assert_eq!(inc.psq_b, full.psq_b, "psq_b ({mv})");
    }

#[test]
    fn test_incremental_captures() {
        let net = make_patterned();
        check_incremental(&net, "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", "d2d4");
        check_incremental(&net, "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "d4d5");
        check_incremental(&net, "rnbqkbnr/ppp1pppp/8/3p4/3PP3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e4d5");
        check_incremental(&net, "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", "e4e5");
    }

    #[test]
    fn test_incremental_castling() {
        let net = make_patterned();
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8");
    }

    #[test]
    fn test_incremental_promotion() {
        let net = make_patterned();
        check_incremental(&net, "8/P7/8/8/8/8/8/K6k w - - 0 1", "a7a8q");
        check_incremental(&net, "8/P7/8/8/8/8/8/K6k w - - 0 1", "a7a8n");
        check_incremental(&net, "1n2k3/P7/8/8/8/8/8/6K1 w - - 0 1", "a7a8q");
    }

    #[test]
    fn test_incremental_en_passant() {
        let net = make_patterned();
        check_incremental(&net, "8/8/8/3pP3/8/8/8/K6k w - d6 0 1", "e5d6");
        check_incremental(&net, "8/8/8/8/3Pp3/8/8/K6k b - d3 0 1", "e4d3");
    }

    #[test]
    fn test_incremental_king_move() {
        let net = make_patterned();
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1e2");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8e7");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "a1b1");
        check_incremental(&net, "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "h8g8");
    }

    #[test]
    fn check_line_random() {
        let net = make_patterned();
        let mut board = Board::default();
        let mut acc = net.refresh(&board);
        for step in 0..30 {
            let Some(mv) = MoveGen::new_legal(&board).next() else { break };
            let after = board.make_move_new(mv);
            let before_acc = acc;
            acc = net.update(&acc, &board, &after, mv);
            let full = net.refresh(&after);
            if acc.stm != full.stm || acc.otm != full.otm || acc.psq_w != full.psq_w || acc.psq_b != full.psq_b {
                let mut diff = String::new();
                for i in 0..H {
                    if acc.stm[i] != full.stm[i] {
                        diff.push_str(&format!("stm[{i}] {} != {} ", acc.stm[i], full.stm[i]));
                    }
                    if acc.otm[i] != full.otm[i] {
                        diff.push_str(&format!("otm[{i}] {} != {} ", acc.otm[i], full.otm[i]));
                    }
                }
                if acc.psq_w != full.psq_w {
                    diff.push_str(&format!("psq_w {:?} != {:?} ", acc.psq_w, full.psq_w));
                }
                if acc.psq_b != full.psq_b {
                    diff.push_str(&format!("psq_b {:?} != {:?} ", acc.psq_b, full.psq_b));
                }
                panic!("step {step} move {mv}: {diff} (before: stm[0..5]={:?}, otm[0..5]={:?})",
                       &before_acc.stm[..5], &before_acc.otm[..5]);
            }
            board = after;
        }
    }

    #[test]
    fn gen_random_smoke_net() {
        // Deterministic tiny random net used for engine smoke tests (bench/perft/
        // eval sanity). Writes to the temp dir; the path is printed.
        struct Lcg(u64);
        impl Lcg {
            fn next(&mut self) -> f32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
            }
        }
        let mut r = Lcg(0x1234_5678_9abc_def0);
        let ft: Vec<f32> = (0..INPUTS * H).map(|_| r.next() * 0.05).collect();
        let ft_bias: Vec<f32> = (0..H).map(|_| r.next() * 0.5).collect();
        let l1: Vec<f32> = (0..L1IN * L2).map(|_| r.next() * 0.2).collect();
        let l1_bias: Vec<f32> = (0..L2).map(|_| r.next() * 0.2).collect();
        let l2: Vec<f32> = (0..OB * L2 * 2 * L3).map(|_| r.next() * 0.2).collect();
        let l2_bias: Vec<f32> = (0..OB * L3).map(|_| r.next() * 0.2).collect();
        let out_w: Vec<f32> = (0..OB * L3).map(|_| r.next() * 0.5).collect();
        let out_bias: Vec<f32> = (0..OB).map(|_| r.next() * 100.0).collect();
        let psq: Vec<f32> = (0..INPUTS * OB).map(|_| r.next() * 100.0).collect();

        let net = quantize(&ft, &ft_bias, &l1, &l1_bias, &l2, &l2_bias, &out_w, &out_bias, &psq).unwrap();
        let path = std::env::temp_dir().join("rke5_random.bin");
        net.save(&path).unwrap();
        eprintln!("wrote smoke net {}", path.display());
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
        assert_eq!(&net.psqt[..], &back.psqt[..]);
    }

    #[test]
    fn quantize_matches_float_reference() {
        // Deterministic pseudo-random weights (NOT modular patterns: a pattern
        // with period dividing L3 can alias an off-by-one-layer index bug into
        // invisibility). Magnitudes keep the float eval off the +/-1500 clamp.
        struct Lcg(u64);
        impl Lcg {
            fn next(&mut self) -> f32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            }
        }
        let mut r = Lcg(0x9e37_79b9_7f4a_7c15);
        let mut gen = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| r.next() * scale).collect() };
        let ft: Vec<f32> = gen(INPUTS * H, 0.10);
        let ft_bias: Vec<f32> = gen(H, 0.8);
        let l1: Vec<f32> = gen(L1IN * L2, 0.4);
        let l1_bias: Vec<f32> = gen(L2, 0.6);
        let l2: Vec<f32> = gen(OB * L2 * 2 * L3, 0.4);
        let l2_bias: Vec<f32> = gen(OB * L3, 0.5);
        let out_w: Vec<f32> = gen(OB * L3, 1.0);
        let out_bias: Vec<f32> = gen(OB, 100.0);
        let psq: Vec<f32> = gen(INPUTS * OB, 200.0);

        let net = quantize(&ft, &ft_bias, &l1, &l1_bias, &l2, &l2_bias, &out_w, &out_bias, &psq).unwrap();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/8/8/8/8/8/8/K6k w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        ];
        for fen in fens {
            let board = Board::from_str(fen).unwrap();
            let bucket = out_bucket(&board);
            let acc = net.refresh(&board);
            for stm in [Color::White, Color::Black] {
                let got = net.cp_white(&acc, stm, bucket) as f32;
                let want = eval_f32(&ft, &ft_bias, &l1, &l1_bias, &l2, &l2_bias, &out_w, &out_bias, &psq, &board, stm, bucket);
                let stm_name = if stm == Color::White { "white" } else { "black" };
                assert!((got - want).abs() <= 25.0, "{fen} stm {stm_name}: int {got} vs float {want}");
            }
        }
    }

    #[test]
    fn cp_white_black_negates_stm_pov() {
        // PSQT is zero so the head is the only term; a strong output bias keeps
        // the value away from the +/-1500 clamp and makes a missing negation
        // obviously wrong instead of hidden by clamping.
        let ft: Vec<f32> = (0..INPUTS * H).map(|i| (((i % 17) as f32) / 17.0 - 0.5) * 0.2).collect();
        let ft_bias: Vec<f32> = (0..H).map(|i| ((i % 5) as f32) / 5.0 - 0.4).collect();
        let l1: Vec<f32> = (0..L1IN * L2).map(|i| (((i % 11) as f32) / 11.0 - 0.5) * 0.5).collect();
        let l1_bias: Vec<f32> = (0..L2).map(|i| ((i % 3) as f32) / 3.0 - 0.3).collect();
        let l2: Vec<f32> = (0..OB * L2 * 2 * L3).map(|i| (((i % 13) as f32) / 13.0 - 0.5) * 0.5).collect();
        let l2_bias: Vec<f32> = (0..OB * L3).map(|i| ((i % 2) as f32) / 2.0 - 0.25).collect();
        let out_w: Vec<f32> = (0..OB * L3).map(|i| (((i % 7) as f32) / 7.0 - 0.5) * 1.0).collect();
        let out_bias: Vec<f32> = (0..OB).map(|i| (i as f32 - 3.0) * 500.0).collect();
        let psq: Vec<f32> = vec![0.0; INPUTS * OB];

        let net = quantize(&ft, &ft_bias, &l1, &l1_bias, &l2, &l2_bias, &out_w, &out_bias, &psq).unwrap();
        let board = Board::from_str("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let bucket = out_bucket(&board);
        let acc = net.refresh(&board);
        for stm in [Color::White, Color::Black] {
            let got = net.cp_white(&acc, stm, bucket) as f32;
            let stm_pov = eval_stm_f32(&ft, &ft_bias, &l1, &l1_bias, &l2, &l2_bias, &out_w, &out_bias, &psq, &board, stm, bucket);
            let want = if stm == Color::White { stm_pov } else { -stm_pov };
            assert!((got - want).abs() <= 25.0, "stm {stm:?}: int {got} vs stm-POV reference {want}");
        }
    }
}