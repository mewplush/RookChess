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

use chess::{Board, ChessMove, Color, Piece, Square};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const H: usize = 128;
pub const L2: usize = 32;
pub const PS: usize = 11;
/// Output weight sets, chosen by how many pieces are on the board.
pub const OB: usize = 8;
pub const BUCKETS: usize = 32;
pub const INPUTS: usize = BUCKETS * PS * 64;
/// Bucket-independent (piece, square) features shared by every king bucket in training.
pub const FACT: usize = PS * 64;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const L2_SCALE: i32 = 1024;
pub const CP_CLAMP: i32 = 1500;

const MAGIC: [u8; 8] = *b"RKNUE2\0\0";

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Acc {
    white: [i16; H],
    black: [i16; H],
}

impl Acc {
    pub const ZERO: Self = Self { white: [0; H], black: [0; H] };
}

#[derive(Clone, Copy)]
pub(crate) struct Feat {
    pub white: [u16; 32],
    pub black: [u16; 32],
    pub nw: u8,
    pub nb: u8,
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
    l1_bias: [i32; L2],
    l1p: Box<[i16]>, // l1 regrouped in input pairs for the AVX2 path
    l1: Box<[i16]>,
    l2_bias: [i32; OB],
    l2: [[i32; L2]; OB],
}

/// Regroups `l1` as [input pair][output][2] so one `madd` handles two inputs for eight outputs.
fn interleave_l1(l1: &[i16]) -> Box<[i16]> {
    let mut out = vec![0i16; l1.len()];
    for jp in 0..H {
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

pub(crate) fn features(board: &Board) -> Feat {
    let kw = king_info(board, Color::White);
    let kb = king_info(board, Color::Black);
    let mut f = Feat { white: [0; 32], black: [0; 32], nw: 0, nb: 0 };
    for sqb in *board.combined() {
        let sq = sqb.to_index();
        let pc = board.piece_on(sqb).unwrap();
        let c = board.color_on(sqb).unwrap();
        if let Some(i) = feature(kw, Color::White, pc, c, sq) {
            f.white[f.nw as usize] = i as u16;
            f.nw += 1;
        }
        if let Some(i) = feature(kb, Color::Black, pc, c, sq) {
            f.black[f.nb as usize] = i as u16;
            f.nb += 1;
        }
    }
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
#[allow(dead_code)] // used by the trainer's checks and tests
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

/// `l2` is `OB * L2` floats (bucket-major) and `l2_bias` has `OB` entries.
pub(crate) fn quantize(ft: &[f32], ft_bias: &[f32], l1: &[f32], l1_bias: &[f32], l2: &[f32], l2_bias: &[f32]) -> Network {
    assert_eq!(ft.len(), INPUTS * H);
    assert_eq!(ft_bias.len(), H);
    assert_eq!(l1.len(), 2 * H * L2);
    assert_eq!(l1_bias.len(), L2);
    assert_eq!(l2.len(), OB * L2);
    assert_eq!(l2_bias.len(), OB);
    let mut ft_q = vec![0i16; ft.len()];
    for (o, w) in ft_q.iter_mut().zip(ft) { *o = q_i16(*w, QA as f32); }
    let mut bias = [0i16; H];
    for i in 0..H { bias[i] = q_i16(ft_bias[i], QA as f32); }
    let mut l1_q = vec![0i16; l1.len()];
    for (o, w) in l1_q.iter_mut().zip(l1) { *o = q_i16(*w, QB as f32); }
    let mut l1b = [0i32; L2];
    for i in 0..L2 { l1b[i] = q_i32(l1_bias[i] * QB as f32); }
    let mut l2w = [[0i32; L2]; OB];
    let mut l2b = [0i32; OB];
    for b in 0..OB {
        for i in 0..L2 { l2w[b][i] = q_i32(l2[b * L2 + i] * L2_SCALE as f32); }
        l2b[b] = q_i32(l2_bias[b] * QB as f32 * L2_SCALE as f32);
    }
    Network {
        ft_bias: bias,
        ft: ft_q.into_boxed_slice(),
        l1_bias: l1b,
        l1p: interleave_l1(&l1_q),
        l1: l1_q.into_boxed_slice(),
        l2_bias: l2b,
        l2: l2w,
    }
}

impl Network {
    #[inline(always)]
    fn add_feat(&self, acc: &mut [i16; H], feat: usize, sign: i32) {
        let w = &self.ft[feat * H..feat * H + H];
        if sign > 0 {
            for i in 0..H { acc[i] = acc[i].wrapping_add(w[i]); }
        } else {
            for i in 0..H { acc[i] = acc[i].wrapping_sub(w[i]); }
        }
    }

    #[inline(always)]
    fn gather(&self, idx: &[u16], n: u8) -> [i16; H] {
        let mut acc = self.ft_bias;
        for k in 0..n as usize {
            self.add_feat(&mut acc, idx[k] as usize, 1);
        }
        acc
    }

    pub fn refresh(&self, board: &Board) -> Acc {
        let f = features(board);
        Acc { white: self.gather(&f.white, f.nw), black: self.gather(&f.black, f.nb) }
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
        let mover = before.color_on(src).unwrap();
        let piece = before.piece_on(src).unwrap();
        let mut out = *prev;
        for persp in [Color::White, Color::Black] {
            let slot = if persp == Color::White { &mut out.white } else { &mut out.black };
            if piece == Piece::King && mover == persp {
                let f = features(after);
                *slot = if persp == Color::White { self.gather(&f.white, f.nw) } else { self.gather(&f.black, f.nb) };
            } else {
                let k = king_info(before, persp);
                for i in 0..e.ns as usize {
                    let (pc, c, sq) = e.sub[i];
                    if let Some(feat) = feature(k, persp, pc, c, sq as usize) {
                        self.add_feat(slot, feat, -1);
                    }
                }
                for i in 0..e.na as usize {
                    let (pc, c, sq) = e.add[i];
                    if let Some(feat) = feature(k, persp, pc, c, sq as usize) {
                        self.add_feat(slot, feat, 1);
                    }
                }
            }
        }
        out
    }

    #[inline(always)]
    fn accum_l1(&self, sum: &mut [i32; L2], acc: &[i16; H], offset: usize) {
        for k in 0..H {
            let x = acc[k].clamp(0, QA as i16) as i32;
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
    unsafe fn l1_avx2(&self, us: &[i16; H], them: &[i16; H]) -> [i32; L2] {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let hi = _mm256_set1_epi16(QA as i16);
        let mut x = [0i16; 2 * H];
        for (half, src) in [us, them].into_iter().enumerate() {
            for c in 0..H / 16 {
                let v = _mm256_loadu_si256(src.as_ptr().add(c * 16) as *const __m256i);
                let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), hi);
                _mm256_storeu_si256(x.as_mut_ptr().add(half * H + c * 16) as *mut __m256i, v);
            }
        }
        let mut s = [_mm256_setzero_si256(); L2 / 8];
        let w = self.l1p.as_ptr();
        let xp = x.as_ptr() as *const i32;
        for jp in 0..H {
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
        let (us, them) = if stm == Color::White { (&acc.white, &acc.black) } else { (&acc.black, &acc.white) };
        let sum = self.l1_avx2(us, them);
        self.finish_l2(sum, stm, bucket)
    }

    #[inline(always)]
    fn finish_l2(&self, sum: [i32; L2], stm: Color, bucket: usize) -> i32 {
        let w2 = &self.l2[bucket];
        let mut num = self.l2_bias[bucket] as i64;
        for n in 0..L2 {
            let h2 = rdiv(sum[n], QA).saturating_add(self.l1_bias[n]).clamp(0, QB);
            num += h2 as i64 * w2[n] as i64;
        }
        let stm_cp = cp_from_z_num(num).clamp(-CP_CLAMP, CP_CLAMP);
        if stm == Color::White { stm_cp } else { -stm_cp }
    }

    #[inline(always)]
    fn cp_white_impl(&self, acc: &Acc, stm: Color, bucket: usize) -> i32 {
        let (us, them) = if stm == Color::White { (&acc.white, &acc.black) } else { (&acc.black, &acc.white) };
        let mut sum = [0i32; L2];
        self.accum_l1(&mut sum, us, 0);
        self.accum_l1(&mut sum, them, H);
        self.finish_l2(sum, stm, bucket)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = io::BufWriter::new(File::create(path)?);
        w.write_all(&MAGIC)?;
        for v in [INPUTS as u32, H as u32, L2 as u32, OB as u32, QA as u32, QB as u32, L2_SCALE as u32] {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in self.ft_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.ft.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.l1_bias { w.write_all(&v.to_le_bytes())?; }
        for v in self.l1.iter() { w.write_all(&v.to_le_bytes())?; }
        for v in self.l2_bias { w.write_all(&v.to_le_bytes())?; }
        for row in self.l2 { for v in row { w.write_all(&v.to_le_bytes())?; } }
        w.flush()
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut r = io::BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if magic != MAGIC { return Err("unrecognised nnue file".into()); }
        let mut hdr = [0u32; 7];
        for v in &mut hdr {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            *v = u32::from_le_bytes(b);
        }
        if hdr[0] != INPUTS as u32 || hdr[1] != H as u32 || hdr[2] != L2 as u32 || hdr[3] != OB as u32 {
            return Err(format!("architecture mismatch in {}", path.display()));
        }
        if hdr[4] != QA as u32 || hdr[5] != QB as u32 || hdr[6] != L2_SCALE as u32 {
            return Err("quantization mismatch".into());
        }
        let ft_bias = read_i16s::<H>(&mut r)?;
        let ft = read_i16_vec(&mut r, INPUTS * H)?.into_boxed_slice();
        let l1_bias = read_i32s::<L2>(&mut r)?;
        let l1 = read_i16_vec(&mut r, 2 * H * L2)?.into_boxed_slice();
        let l2_bias = read_i32s::<OB>(&mut r)?;
        let mut l2 = [[0i32; L2]; OB];
        for row in &mut l2 { *row = read_i32s::<L2>(&mut r)?; }
        Ok(Network { ft_bias, ft, l1_bias, l1p: interleave_l1(&l1), l1, l2_bias, l2 })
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

fn load_default() -> Option<Network> {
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
        match Network::load(p) {
            Ok(n) => {
                eprintln!("NNUE loaded {}", p.display());
                return Some(n);
            }
            Err(e) => eprintln!("NNUE failed to load {}: {e}", p.display()),
        }
    }
    if !tried {
        eprintln!("NNUE weights not found (nnue.bin). Using the classical eval.");
    }
    None
}

static NET: OnceLock<Option<Network>> = OnceLock::new();

pub fn loaded() -> Option<&'static Network> {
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
        for (name, g, e) in [("white", &got.white, &exp.white), ("black", &got.black, &exp.black)] {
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
            l1_bias: [0; L2],
            l1p: vec![0i16; 2 * H * L2].into_boxed_slice(),
            l1: vec![0i16; 2 * H * L2].into_boxed_slice(),
            l2_bias: [0; OB],
            l2: [[0; L2]; OB],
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
        let l1 = vec![0f32; 2 * H * L2];
        let l1_bias = vec![0f32; L2];
        let l2 = vec![0f32; OB * L2];
        let board = Board::default();
        let bk = out_bucket(&board);
        assert_eq!(bk, OB - 1, "32 pieces use the last output set");
        let zero = quantize(&ft, &ft_bias, &l1, &l1_bias, &l2, &[0.0; OB]);
        assert_eq!(zero.cp_white(&zero.refresh(&board), Color::White, bk), 0);

        // Only the active bucket's bias counts.
        let z100 = 100.0 * std::f32::consts::LN_10 / 400.0;
        let mut biases = [0.0f32; OB];
        biases[bk] = z100;
        biases[0] = 5.0;
        let net = quantize(&ft, &ft_bias, &l1, &l1_bias, &l2, &biases);
        let acc = net.refresh(&board);
        let cp = net.cp_white(&acc, Color::White, bk);
        assert!((cp - 100).abs() <= 1, "output bias should be +100cp, got {cp}");
        assert_eq!(net.cp_white(&acc, Color::Black, bk), -cp);

        // One active input through clipped ReLU, the 32-wide layer, and the output.
        let mut bias = ft_bias.clone();
        bias[0] = 128.0 / 255.0;
        let mut w1 = l1.clone();
        w1[0] = 1.0;
        let mut w2 = l2.clone();
        w2[bk * L2] = 1.0;
        let chain = quantize(&ft, &bias, &w1, &l1_bias, &w2, &[0.0; OB]);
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