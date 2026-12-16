use crate::values::*;
use chess::*;

pub const MATE: i32 = 100_000;
const PASSED_MG: [i32; 8] = [0, 3, 8, 14, 24, 40, 70, 0];
const PASSED_EG: [i32; 8] = [0, 5, 10, 20, 35, 60, 100, 0];

#[inline] fn rel(sq: Square, c: Color) -> usize { let i = sq.to_index(); if c == Color::White { i ^ 56 } else { i } }
#[inline] fn file(s: Square) -> i32 { s.get_file().to_index() as i32 }
#[inline] fn rank(s: Square) -> i32 { s.get_rank().to_index() as i32 }
#[inline] fn sq_at(f: i32, r: i32) -> Square { Square::make_square(Rank::from_index(r as usize), File::from_index(f as usize)) }
#[inline] fn side(b: &Board, p: Piece, c: Color) -> BitBoard { *b.pieces(p) & *b.color_combined(c) }
#[inline] fn is_white(c: Color) -> bool { c == Color::White }

fn pawn_files(b: &Board, c: Color) -> [bool; 8] {
    let mut f = [false; 8];
    for s in side(b, Piece::Pawn, c) { f[file(s) as usize] = true; }
    f
}

fn attackers(b: &Board, c: Color, sq: Square) -> BitBoard {
    let occ = *b.combined();
    let q = *b.pieces(Piece::Queen);
    let a = (get_pawn_attacks(sq, !c, !EMPTY) & *b.pieces(Piece::Pawn))
        | (get_knight_moves(sq) & *b.pieces(Piece::Knight))
        | (get_bishop_moves(sq, occ) & (*b.pieces(Piece::Bishop) | q))
        | (get_rook_moves(sq, occ) & (*b.pieces(Piece::Rook) | q))
        | (get_king_moves(sq) & *b.pieces(Piece::King));
    a & *b.color_combined(c)
}

fn pawn_structure(b: &Board, c: Color) -> (i32, i32) {
    let own = side(b, Piece::Pawn, c);
    let enemy = side(b, Piece::Pawn, !c);
    if own == EMPTY { return (0, 0); }
    let mut counts = [0i32; 8];
    for s in own { counts[file(s) as usize] += 1; }
    let mut base = 0;
    for f in 0..8usize {
        let n = counts[f];
        if n > 1 { base -= 13 * (n - 1); }
        if n > 0 && (f == 0 || counts[f - 1] == 0) && (f == 7 || counts[f + 1] == 0) { base -= 12 * n; }
    }
    let (mut mg, mut eg) = (base, base);
    for s in own {
        let (f, r) = (file(s), rank(s));
        let rr = (if is_white(c) { r } else { 7 - r }) as usize;
        let blocked = enemy.into_iter().any(|e| {
            (file(e) - f).abs() <= 1 && if is_white(c) { rank(e) > r } else { rank(e) < r }
        });
        if !blocked { mg += PASSED_MG[rr]; eg += PASSED_EG[rr]; }
    }
    (mg, eg)
}

fn mobility(b: &Board, c: Color) -> i32 {
    let occ = *b.combined();
    let own = *b.color_combined(c);
    let mut sc = 0;
    for (p, w) in [(Piece::Knight, 4), (Piece::Bishop, 3), (Piece::Rook, 2), (Piece::Queen, 1)] {
        for s in side(b, p, c) {
            let a = match p {
                Piece::Knight => get_knight_moves(s),
                Piece::Bishop => get_bishop_moves(s, occ),
                Piece::Rook => get_rook_moves(s, occ),
                _ => get_bishop_moves(s, occ) | get_rook_moves(s, occ),
            };
            sc += w * (a & !own).popcnt() as i32;
        }
    }
    sc
}

fn development(b: &Board, c: Color) -> i32 {
    let (kn, bi, home) = if is_white(c) {
        ([Square::B1, Square::G1], [Square::C1, Square::F1], Square::E1)
    } else {
        ([Square::B8, Square::G8], [Square::C8, Square::F8], Square::E8)
    };
    let mut und = 0;
    for s in kn { if b.piece_on(s) == Some(Piece::Knight) && b.color_on(s) == Some(c) { und += 1; } }
    for s in bi { if b.piece_on(s) == Some(Piece::Bishop) && b.color_on(s) == Some(c) { und += 1; } }
    let mut sc = -und * 12;
    let minors = (side(b, Piece::Knight, c) | side(b, Piece::Bishop, c)).popcnt() as i32;
    let developed = (minors - und).max(0);
    let cr = b.castle_rights(c);
    if developed >= 2 && b.king_square(c) == home && (cr.has_kingside() || cr.has_queenside()) { sc -= 10; }
    sc
}

fn outposts(b: &Board, c: Color) -> i32 {
    let own_p = side(b, Piece::Pawn, c);
    let enemy_p = side(b, Piece::Pawn, !c);
    let mut pawn_att = EMPTY;
    for p in own_p { pawn_att = pawn_att | get_pawn_attacks(p, c, !EMPTY); }
    let mut sc = 0;
    for (pt, base) in [(Piece::Knight, 14), (Piece::Bishop, 7)] {
        for s in side(b, pt, c) {
            let (f, r) = (file(s), rank(s));
            let rr = if is_white(c) { r } else { 7 - r };
            if !(3..=5).contains(&rr) || !(1..=6).contains(&f) { continue; }
            let challengeable = enemy_p.into_iter().any(|e| {
                (file(e) - f).abs() == 1 && if is_white(c) { rank(e) > r } else { rank(e) < r }
            });
            if challengeable { continue; }
            sc += base;
            if pawn_att & BitBoard::from_square(s) != EMPTY { sc += 6; }
        }
    }
    sc
}

fn king_safety(b: &Board, c: Color) -> i32 {
    let ks = b.king_square(c);
    let (kf, kr) = (file(ks), rank(ks));
    let white = is_white(c);
    let (home, fwd) = if white { (0, 1) } else { (7, -1) };
    let enemy = !c;
    let own_p = side(b, Piece::Pawn, c);
    let en_p = side(b, Piece::Pawn, enemy);
    let (own_f, en_f) = (pawn_files(b, c), pawn_files(b, enemy));
    let (r1, r2) = (kr + fwd, kr + 2 * fwd);
    let mut shelter = 0;
    for f in (kf - 1).max(0)..=(kf + 1).min(7) {
        let has = |r: i32| (0..8).contains(&r) && own_p & BitBoard::from_square(sq_at(f, r)) != EMPTY;
        if has(r1) { shelter += 5 } else if has(r2) { shelter += 2 }
        if !own_f[f as usize] { shelter -= if en_f[f as usize] { 4 } else { 8 }; }
    }
    if kr == home && (kf == 2 || kf == 6) { shelter += 18; }

    let mut zone = get_king_moves(ks);
    let zr = kr + 2 * fwd;
    if (0..8).contains(&zr) {
        for f in (kf - 1).max(0)..=(kf + 1).min(7) { zone = zone | BitBoard::from_square(sq_at(f, zr)); }
    }
    let (mut att_sq, mut undef, mut atk) = (0, 0, EMPTY);
    for t in zone {
        let a = attackers(b, enemy, t);
        if a == EMPTY { continue; }
        att_sq += 1;
        if attackers(b, c, t) == EMPTY { undef += 1; }
        atk = atk | a;
    }
    let mut units = 0;
    for s in atk {
        units += match b.piece_on(s) {
            Some(Piece::Pawn) => 1,
            Some(Piece::Knight) | Some(Piece::Bishop) => 2,
            Some(Piece::Rook) => 3,
            Some(Piece::Queen) => 5,
            _ => 0,
        };
    }
    let danger = (units * 8 + att_sq * 2 + undef * 4 - 12).max(0);
    let penalty = 160.min(danger * danger / 16);

    let mut storm = 0;
    for p in en_p {
        if (file(p) - kf).abs() > 2 { continue; }
        let d = if white { rank(p) - kr } else { kr - rank(p) };
        if (1..=4).contains(&d) { storm += (5 - d) * 2; }
    }
    shelter - penalty - storm
}

fn rook_files(b: &Board, c: Color) -> i32 {
    let (own_f, en_f) = (pawn_files(b, c), pawn_files(b, !c));
    let enemy_home = if is_white(c) { 7 } else { 0 };
    let mut sc = 0;
    for s in side(b, Piece::Rook, c) {
        let f = file(s) as usize;
        let rr = if is_white(c) { rank(s) } else { 7 - rank(s) };
        if !own_f[f] { sc += if !en_f[f] { 18 } else { 10 }; }
        if rr == 6 {
            sc += 12;
            if rank(b.king_square(!c)) == enemy_home { sc += 6; }
        }
    }
    sc
}

/// White's point of view. The NNUE is used when `nnue.bin` has been loaded.
pub fn eval_core(b: &Board) -> i32 {
    crate::nnue::try_eval_white(b).unwrap_or_else(|| hce(b))
}

/// Hand-crafted eval, white's point of view.
pub fn hce(b: &Board) -> i32 {
    let (mut bmg, mut beg, mut phase, mut npm, mut pawns) = (0, 0, 0, 0, 0);
    for sq in *b.combined() {
        let (p, c) = (b.piece_on(sq).unwrap(), b.color_on(sq).unwrap());
        let i = p.to_index();
        let sg = if is_white(c) { 1 } else { -1 };
        let r = rel(sq, c);
        bmg += sg * (VALUES[i] + PST_MG[i][r]);
        beg += sg * (VALUES[i] + PST_EG[i][r]);
        phase += PHASE_W[i];
        match i { 0 => pawns += 1, 5 => {}, _ => npm += VALUES[i] }
    }
    let ph = phase.min(MAX_PHASE);
    let (a, z) = (ph, MAX_PHASE - ph);
    let bl = |mg: i32, eg: i32| (mg * a + eg * z).div_euclid(MAX_PHASE);

    let (mut bp, mut pm, mut pe, mut rk, mut mob) = (0, 0, 0, 0, 0);
    let (mut dev, mut ks, mut om, mut oe) = (0, 0, 0, 0);
    for c in ALL_COLORS {
        let s = if is_white(c) { 1 } else { -1 };
        if side(b, Piece::Bishop, c).popcnt() >= 2 { bp += s * 28; }
        let (m1, e1) = pawn_structure(b, c);
        pm += s * m1; pe += s * e1;
        rk += s * rook_files(b, c);
        mob += s * mobility(b, c);
        dev += s * development(b, c);
        ks += s * king_safety(b, c);
        let o = outposts(b, c);
        om += s * o; oe += s * (o / 2);
    }
    let blended = bl(bmg, beg) + bp + bl(pm, pe) + rk + mob + bl(dev, 0) + bl(ks, 0) + bl(om, oe);

    let scale = (521 * pawns + npm) as i64;
    let mut raw = blended as i64;
    raw += scale * raw / 90_649;
    raw as i32 // White's point of view; depends only on the position
}

/// Halfmove-clock damping, then the side to move's point of view.
/// The classical eval's +10 tempo is applied by the caller, not here: a net
/// trained on search scores already prices the side to move.
pub fn finish(b: &Board, core: i32, hm: u32) -> i32 {
    let div = crate::search::params::rule50_div().max(1) as i64;
    let mut raw = core as i64;
    raw -= raw * (hm.min(150) as i64) / div;
    let raw = raw as i32;
    if b.side_to_move() == Color::White { raw } else { -raw }
}

pub fn evaluate(b: &Board, hm: u32) -> i32 {
    let nnue = crate::nnue::loaded().is_some();
    let mut s = finish(b, eval_core(b), hm);
    if !nnue { s += 10; }
    s
}
