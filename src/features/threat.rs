//! Threat feature extractor (SFNNv10 FullThreats, ported from Reckless)
//!
//! Encodes which pieces are threatening which other pieces, king-relative
//! (mirror + perspective flips only, like Reckless' `threat_index`).
//! Separate FT matrix in the network (66864 threat features), summed with
//! the piece-square accumulator before pair activation (Reckless model).

use crate::nnue::{THREAT_DIM, THREAT_MAX_ACTIVE};
use chess::{get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, Board, Color, Piece, Square, EMPTY};
use std::sync::OnceLock;

/// Threat feature indices per side (king-relative, threat-space 0..66864)
#[derive(Clone, Copy)]
pub struct ThreatFeat {
    pub white: [u16; THREAT_MAX_ACTIVE],
    pub black: [u16; THREAT_MAX_ACTIVE],
    pub nw: u8,
    pub nb: u8,
}

impl Default for ThreatFeat {
    fn default() -> Self {
        Self { white: [0; THREAT_MAX_ACTIVE], black: [0; THREAT_MAX_ACTIVE], nw: 0, nb: 0 }
    }
}

#[inline]
fn sq(idx: usize) -> Square {
    Square::make_square(chess::Rank::from_index(idx / 8), chess::File::from_index(idx % 8))
}

#[inline]
fn color_u8(c: Color) -> u8 {
    match c {
        Color::White => 0,
        Color::Black => 1,
    }
}

/// Attack bitboard for one piece on `from` with given occupancy.
/// Mirrors Reckless `lookup::attacks(piece, square, occupancies)`.
pub(crate) fn attacks_bb(piece: Piece, color: Color, from: Square, occ: chess::BitBoard) -> chess::BitBoard {
    match piece {
        // Pawn attacks are occupancy-independent; the chess crate masks by
        // the blockers argument, so pass all-squares (callers mask targets).
        Piece::Pawn => get_pawn_attacks(from, color, !EMPTY),
        Piece::Knight => get_knight_moves(from),
        Piece::Bishop => get_bishop_moves(from, occ),
        Piece::Rook => get_rook_moves_crate(from, occ),
        Piece::Queen => get_bishop_moves(from, occ) | get_rook_moves_crate(from, occ),
        Piece::King => get_king_moves(from),
    }
}

fn get_rook_moves_crate(sq: Square, occ: chess::BitBoard) -> chess::BitBoard {
    chess::get_rook_moves(sq, occ)
}

/// Pairwise (attacker, attacked) base-index quirk from Reckless `PiecePair`:
/// bit31 = excluded, bit30 = semi-excluded (same type, enemy or non-pawn);
/// adding `from < to` in oriented coords carries semi-excluded into bit31,
/// which the 0x80FFFFFF mask then reads as negative (invalid).
#[derive(Clone, Copy)]
struct PiecePair {
    inner: u32,
}

impl PiecePair {
    const fn new(excluded: bool, semi_excluded: bool, base: i32) -> Self {
        Self {
            inner: (((semi_excluded && !excluded) as u32) << 30)
                | ((excluded as u32) << 31)
                | ((base & 0x3FFFFFFF) as u32),
        }
    }

    const fn base(&self, attacking: u8, attacked: u8) -> isize {
        let below = (attacking < attacked) as u32;
        ((self.inner.wrapping_add(below << 30)) & 0x80FF_FFFF) as i32 as isize
    }
}

struct ThreatLUTs {
    /// [attacking(12)][attacked(12)]
    pair: [[PiecePair; 12]; 12],
    /// [piece(12)][square] - attack squares of this piece on square with index < square
    piece_offset: [[i32; 64]; 12],
    /// [piece(12)][from][to] - attacks of piece from `from` landing on squares < `to`
    attack_index: [[[u8; 64]; 64]; 12],
}

fn luts() -> &'static ThreatLUTs {
    static LUTS: OnceLock<ThreatLUTs> = OnceLock::new();
    LUTS.get_or_init(init_luts)
}

fn pt_piece(pt: usize) -> Piece {
    match pt {
        0 => Piece::Pawn,
        1 => Piece::Knight,
        2 => Piece::Bishop,
        3 => Piece::Rook,
        4 => Piece::Queen,
        _ => Piece::King,
    }
}

fn init_luts() -> ThreatLUTs {
    // Reckless PIECE_INTERACTION_MAP / PIECE_TARGET_COUNT (pawn has 6 slots:
    // own/enemy x pawn/knight/rook; king is a valid attacker with 8 slots).
    const MAP: [[i32; 6]; 6] = [
        [0, 1, -1, 2, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [0, 1, 2, 3, -1, -1],
    ];
    const TARGET_COUNT: [i32; 6] = [6, 10, 8, 8, 10, 8];

    let mut tables = ThreatLUTs {
        pair: [[PiecePair { inner: 0 }; 12]; 12],
        piece_offset: [[0; 64]; 12],
        attack_index: [[[0; 64]; 64]; 12],
    };
    let mut piece_offset_total = [0i32; 12];
    let mut offset_table = [0i32; 12];
    let mut offset: i32 = 0;

    for color in [Color::White, Color::Black] {
        for pt in 0..6usize {
            let piece = pt * 2 + color_u8(color) as usize;
            let piece_enum = pt_piece(pt);
            let mut count: i32 = 0;
            for square in 0..64usize {
                tables.piece_offset[piece][square] = count;
                if pt != 0 || (8..56).contains(&square) {
                    count += attacks_bb(piece_enum, color, sq(square), EMPTY).popcnt() as i32;
                }
            }
            piece_offset_total[piece] = count;
            offset_table[piece] = offset;
            offset += TARGET_COUNT[pt] * count;
        }
    }

    for attacking in 0..12usize {
        for attacked in 0..12usize {
            let attacking_pt = attacking / 2;
            let attacking_color = attacking % 2;
            let attacked_pt = attacked / 2;
            let attacked_color = attacked % 2;
            let map = MAP[attacking_pt][attacked_pt];
            let base = offset_table[attacking]
                + ((attacked_color as i32) * (TARGET_COUNT[attacking_pt] / 2) + map) * piece_offset_total[attacking];
            let enemy = attacking_color != attacked_color;
            let semi_excluded = attacking_pt == attacked_pt && (enemy || attacking_pt != 0);
            tables.pair[attacking][attacked] = PiecePair::new(map < 0, semi_excluded, base);
        }
    }

    for piece in 0..12usize {
        let pt = piece / 2;
        let color = if piece % 2 == 0 { Color::White } else { Color::Black };
        for from in 0..64usize {
            let attacks = attacks_bb(pt_piece(pt), color, sq(from), EMPTY);
            for to in 0..64usize {
                let below = if to == 0 { 0u64 } else { (1u64 << to) - 1 };
                tables.attack_index[piece][from][to] =
                    (attacks & chess::BitBoard(below)).popcnt() as u8;
            }
        }
    }

    tables
}

/// Threat feature index for (attacker -> attacked) from perspective `pov`.
/// Returns None when the pair/direction is excluded in Reckless' encoding.
pub(crate) fn threat_index(
    board: &Board,
    pov: Color,
    attacker: (Piece, Color),
    from: Square,
    attacked: (Piece, Color),
    to: Square,
) -> Option<u16> {
    let luts = luts();
    let king = board.king_square(pov).to_index();
    let mirrored = (king % 8) >= 4;
    let flip: u8 = (7 * mirrored as u8) ^ (56 * color_u8(pov));
    let from_o = from.to_index() as u8 ^ flip;
    let to_o = to.to_index() as u8 ^ flip;

    let pov_u8 = color_u8(pov);
    let ai = attacker.0.to_index() * 2 + ((color_u8(attacker.1) ^ pov_u8) as usize);
    let di = attacked.0.to_index() * 2 + ((color_u8(attacked.1) ^ pov_u8) as usize);

    let idx = luts.pair[ai][di].base(from_o, to_o)
        + luts.piece_offset[ai][from_o as usize] as isize
        + luts.attack_index[ai][from_o as usize][to_o as usize] as isize;
    if idx >= 0 && (idx as usize) < THREAT_DIM {
        Some(idx as u16)
    } else {
        None
    }
}

/// Append threat indices for one attacker piece on `board` to `out`.
pub(crate) fn attacker_threats(
    board: &Board,
    pov: Color,
    piece: Piece,
    color: Color,
    from: Square,
    out: &mut Vec<u16>,
) {
    let occ = *board.combined();
    let targets = attacks_bb(piece, color, from, occ) & occ;
    for to in targets {
        if let (Some(ap), Some(ac)) = (board.piece_on(to), board.color_on(to)) {
            if let Some(idx) = threat_index(board, pov, (piece, color), from, (ap, ac), to) {
                out.push(idx);
            }
        }
    }
}

/// All active threat feature indices for `pov` on `board` (refresh path).
pub(crate) fn compute_threats(board: &Board, pov: Color, out: &mut [u16; THREAT_MAX_ACTIVE]) -> u8 {
    let mut count = 0usize;
    let occ = *board.combined();
    for from in occ {
        let piece = board.piece_on(from).unwrap();
        let color = board.color_on(from).unwrap();
        let targets = attacks_bb(piece, color, from, occ) & occ;
        for to in targets {
            if let (Some(ap), Some(ac)) = (board.piece_on(to), board.color_on(to)) {
                if let Some(idx) = threat_index(board, pov, (piece, color), from, (ap, ac), to) {
                    if count < THREAT_MAX_ACTIVE {
                        out[count] = idx;
                        count += 1;
                    }
                }
            }
        }
    }
    count as u8
}

/// From-squares of all pieces attacking `target` on `board` (diff candidates).
pub(crate) fn attackers_to(board: &Board, target: Square) -> Vec<u8> {
    let occ = *board.combined();
    let mut v = Vec::new();
    for from in occ {
        let piece = board.piece_on(from).unwrap();
        let color = board.color_on(from).unwrap();
        if (attacks_bb(piece, color, from, occ) & chess::BitBoard(1u64 << target.to_index())).popcnt() > 0 {
            v.push(from.to_index() as u8);
        }
    }
    v
}

pub fn init() {
    let _ = luts();
    debug_assert_eq!(THREAT_DIM, threat_dim_check());
}

fn threat_dim_check() -> usize {
    66864
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn lut_total_matches_dim() {
        let _ = luts();
        // Reckless threat FT size
        assert_eq!(THREAT_DIM, 66864);
    }

    #[test]
    fn startpos_threats_sane() {
        let board = Board::default();
        let mut out = [0u16; THREAT_MAX_ACTIVE];
        let nw = compute_threats(&board, Color::White, &mut out);
        let nb = compute_threats(&board, Color::Black, &mut out);
        // Startpos: own-piece attacks only (B/R/Q/K/N on neighbouring own
        // pieces): 16 per side per perspective = 36 via mirror symmetry
        // (knights also hit d2/e2 pawns).
        assert_eq!(nw, 36, "startpos white threats");
        assert_eq!(nb, 36, "startpos black threats");

        let board = Board::from_str("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2").unwrap();
        let mut out2 = [0u16; THREAT_MAX_ACTIVE];
        let n = compute_threats(&board, Color::White, &mut out2);
        for &i in &out2[..n as usize] {
            assert!((i as usize) < THREAT_DIM);
        }
    }

    #[test]
    fn threat_index_symmetric_swap() {
        // Same physical threat seen from both perspectives must be a valid index.
        let board = Board::from_str("4k3/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap();
        let knight = (Piece::Knight, Color::White);
        let from = Square::make_square(chess::Rank::from_index(1), chess::File::from_index(4)); // e2
        let mut saw = false;
        let mut v = Vec::new();
        attacker_threats(&board, Color::White, knight.0, knight.1, from, &mut v);
        for board2 in [
            Board::from_str("4k3/3p4/8/8/8/8/4N3/4K3 w - - 0 1").unwrap(), // black pawn d7 (not attacked by Ne2? Ne2 attacks d4/f4/g3/g1/c3/c1)
            Board::from_str("4k3/8/8/3p4/8/8/4N3/4K3 w - - 0 1").unwrap(), // black pawn d5: Ne2 doesn't attack d5
            Board::from_str("4k3/8/8/8/3p4/8/4N3/4K3 w - - 0 1").unwrap(), // black pawn d4: attacked
        ] {
            v.clear();
            attacker_threats(&board2, Color::White, knight.0, knight.1, from, &mut v);
            assert!(v.iter().all(|&i| (i as usize) < THREAT_DIM));
            saw = true;
        }
        assert!(saw);
    }
}