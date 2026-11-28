use crate::eval::{finish, hce, MATE};
use crate::nnue;
use crate::values::VALUES;
use chess::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const INF: i32 = 1_000_000;
const MAX_PLY: usize = 128;
const TT_BITS: usize = 22; // 4M entries (~100 MB)
const ASPIRATION: i32 = 35;

#[derive(Clone, Copy, PartialEq)]
enum Bound { Exact, Lower, Upper }

#[derive(Clone, Copy)]
struct Tt { key: u64, depth: i8, score: i32, bound: Bound, mv: Option<ChessMove> }

struct Timeout;
type R = Result<i32, Timeout>;

#[derive(Clone, Copy)]
pub struct Pos { pub b: Board, pub hm: u32 }

fn is_capture(b: &Board, m: ChessMove) -> bool {
    b.piece_on(m.get_dest()).is_some()
        || (b.piece_on(m.get_source()) == Some(Piece::Pawn)
            && m.get_source().get_file() != m.get_dest().get_file())
}

impl Pos {
    pub fn child(&self, m: ChessMove) -> Pos {
        let reset = self.b.piece_on(m.get_source()) == Some(Piece::Pawn) || is_capture(&self.b, m);
        Pos { b: self.b.make_move_new(m), hm: if reset { 0 } else { self.hm + 1 } }
    }
}

fn insufficient(b: &Board) -> bool {
    if (*b.pieces(Piece::Pawn) | *b.pieces(Piece::Rook) | *b.pieces(Piece::Queen)) != EMPTY { return false; }
    let bi = *b.pieces(Piece::Bishop);
    let n = b.pieces(Piece::Knight).popcnt();
    if n + bi.popcnt() <= 1 { return true; }
    if n == 0 {
        let dark = bi.0 & 0xAA55_AA55_AA55_AA55;
        return dark == 0 || dark == bi.0;
    }
    false
}

fn to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE - MAX_PLY as i32 { s + ply as i32 } else if s < -MATE + MAX_PLY as i32 { s - ply as i32 } else { s }
}
fn from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE - MAX_PLY as i32 { s - ply as i32 } else if s < -MATE + MAX_PLY as i32 { s + ply as i32 } else { s }
}

pub struct Searcher {
    tt: Vec<Option<Tt>>,
    killers: [[Option<ChessMove>; 2]; MAX_PLY],
    history: Vec<i32>,
    hist: Vec<u64>,
    pub nodes: u64,
    pub completed_depth: i32,
    deadline: Option<Instant>,
    iter_move: Option<ChessMove>,
    stop: Arc<AtomicBool>,
    limit: Option<Duration>,
    start: Option<Instant>,
    ecache: Vec<(u64, i32)>, // zobrist -> cached eval core
    use_nnue: bool,
    acc: Vec<nnue::Acc>,
}

impl Searcher {
    pub fn new(stop: Arc<AtomicBool>) -> Self {
        Searcher {
            tt: vec![None; 1 << TT_BITS],
            killers: [[None; 2]; MAX_PLY],
            history: vec![0; 2 * 64 * 64],
            hist: Vec::new(),
            nodes: 0,
            completed_depth: 0,
            deadline: None,
            iter_move: None,
            stop,
            limit: None,
            start: None,
            ecache: vec![(0, 0); 1 << 18],
            use_nnue: nnue::loaded().is_some(),
            acc: vec![nnue::Acc::ZERO; MAX_PLY],
        }
    }

    /// Static eval with a small hash cache. With a net loaded, `acc[ply]` is the
    /// incrementally updated feature accumulator for this node.
    fn eval(&mut self, b: &Board, hm: u32, ply: usize) -> i32 {
        let mut s = finish(b, self.core(b, ply), hm);
        if !self.use_nnue { s += 10; }
        s
    }

    fn core(&mut self, b: &Board, ply: usize) -> i32 {
        let h = b.get_hash();
        let i = (h as usize) & ((1 << 18) - 1);
        let (k, v) = self.ecache[i];
        if k == h { return v; }
        let c = if self.use_nnue {
            nnue::loaded().unwrap().cp_white(&self.acc[ply], b.side_to_move(), nnue::out_bucket(b))
        } else {
            hce(b)
        };
        self.ecache[i] = (h, c);
        c
    }

    fn note_move(&mut self, ply: usize, before: &Board, after: &Board, mv: ChessMove) {
        if !self.use_nnue { return; }
        let cur = self.acc[ply];
        self.acc[ply + 1] = nnue::loaded().unwrap().update(&cur, before, after, mv);
    }

    fn note_null(&mut self, ply: usize) {
        if !self.use_nnue { return; }
        self.acc[ply + 1] = self.acc[ply];
    }

    fn key(p: &Pos) -> u64 {
        p.b.get_hash() ^ (p.hm.min(150) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
    fn probe(&self, k: u64) -> Option<Tt> {
        self.tt[(k as usize) & ((1 << TT_BITS) - 1)].filter(|e| e.key == k)
    }
    fn store(&mut self, k: u64, depth: i32, score: i32, bound: Bound, mv: Option<ChessMove>, ply: usize) {
        let slot = (k as usize) & ((1 << TT_BITS) - 1);
        if let Some(o) = self.tt[slot] {
            if o.key == k && o.depth as i32 > depth && (o.bound == Bound::Exact || bound != Bound::Exact) { return; }
        }
        self.tt[slot] = Some(Tt { key: k, depth: depth as i8, score: to_tt(score, ply), bound, mv });
    }
    fn check_time(&self) -> Result<(), Timeout> {
        if self.stop.load(Ordering::Relaxed) { return Err(Timeout); }
        match self.deadline { Some(d) if Instant::now() >= d => Err(Timeout), _ => Ok(()) }
    }
    pub fn clear(&mut self) {
        self.tt.iter_mut().for_each(|x| *x = None);
    }
    fn visit(&mut self) -> Result<(), Timeout> {
        self.nodes += 1;
        if self.nodes & 1023 == 0 { self.check_time()?; }
        Ok(())
    }
    fn drawn(&self, p: &Pos) -> bool {
        if p.hm >= 100 || insufficient(&p.b) { return true; }
        let h = p.b.get_hash();
        let n = self.hist.len() as i64;
        let lo = (n - 1 - p.hm as i64).max(0);
        let (mut i, mut cnt) = (n - 3, 1);
        while i >= lo {
            if self.hist[i as usize] == h { cnt += 1; if cnt >= 3 { return true; } }
            i -= 2;
        }
        false
    }

    fn hidx(c: Color, m: ChessMove) -> usize {
        c.to_index() * 4096 + m.get_source().to_index() * 64 + m.get_dest().to_index()
    }
    fn score_move(&self, p: &Pos, m: ChessMove, tt: Option<ChessMove>, ply: usize) -> i32 {
        if Some(m) == tt { return 2_000_000; }
        let mut s = 0;
        if let Some(pr) = m.get_promotion() { s += 1_000_000 + VALUES[pr.to_index()]; }
        if is_capture(&p.b, m) {
            let v = p.b.piece_on(m.get_dest()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
            let a = p.b.piece_on(m.get_source()).map_or(VALUES[0], |x| VALUES[x.to_index()]);
            return s + 800_000 + 10 * v - a;
        }
        if ply < MAX_PLY {
            if Some(m) == self.killers[ply][0] { return s + 700_000; }
            if Some(m) == self.killers[ply][1] { return s + 690_000; }
        }
        s + self.history[Self::hidx(p.b.side_to_move(), m)]
    }
    fn order(&self, p: &Pos, caps_only: bool, tt: Option<ChessMove>, ply: usize) -> Vec<ChessMove> {
        let mut v: Vec<(i32, ChessMove)> = MoveGen::new_legal(&p.b)
            .filter(|m| !caps_only || is_capture(&p.b, *m) || m.get_promotion().is_some())
            .map(|m| (self.score_move(p, m, tt, ply), m))
            .collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }
    /// Captures, en passant and promotions only, generated directly (no full legal list).
    fn order_caps(&self, p: &Pos) -> Vec<ChessMove> {
        let mut gen = MoveGen::new_legal(&p.b);
        gen.set_iterator_mask(*p.b.color_combined(!p.b.side_to_move()));
        let mut v: Vec<(i32, ChessMove)> = Vec::with_capacity(16);
        for m in &mut gen { v.push((self.score_move(p, m, None, MAX_PLY), m)); }
        gen.set_iterator_mask(!EMPTY);
        for m in &mut gen {
            if m.get_promotion().is_some() || is_capture(&p.b, m) {
                v.push((self.score_move(p, m, None, MAX_PLY), m));
            }
        }
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }
    fn record_cutoff(&mut self, p: &Pos, m: ChessMove, depth: i32, ply: usize) {
        if is_capture(&p.b, m) || m.get_promotion().is_some() { return; }
        if ply < MAX_PLY && Some(m) != self.killers[ply][0] {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(m);
        }
        let h = &mut self.history[Self::hidx(p.b.side_to_move(), m)];
        *h = (*h + depth * depth).min(1_000_000);
    }

    fn quiesce(&mut self, p: &Pos, mut alpha: i32, beta: i32, ply: usize) -> R {
        self.visit()?;
        if ply >= MAX_PLY - 1 { return Ok(self.eval(&p.b, p.hm, ply)); }
        let in_check = *p.b.checkers() != EMPTY;
        let moves;
        if in_check {
            moves = self.order(p, false, None, ply);
            if moves.is_empty() { return Ok(-MATE + ply as i32); }
            if self.drawn(p) { return Ok(0); }
        } else {
            if self.drawn(p) { return Ok(0); }
            let stand = self.eval(&p.b, p.hm, ply);
            if stand >= beta { return Ok(stand); }
            alpha = alpha.max(stand);
            moves = self.order_caps(p);
        }
        for m in moves {
            let c = p.child(m);
            self.note_move(ply, &p.b, &c.b, m);
            self.hist.push(c.b.get_hash());
            let r = self.quiesce(&c, -beta, -alpha, ply + 1);
            self.hist.pop();
            let s = -r?;
            if s >= beta { return Ok(s); }
            alpha = alpha.max(s);
        }
        Ok(alpha)
    }

    fn negamax(&mut self, p: &Pos, depth: i32, mut alpha: i32, beta: i32, ply: usize, nul: bool) -> R {
        self.visit()?;
        if ply >= MAX_PLY - 1 { return Ok(self.eval(&p.b, p.hm, ply)); }
        let in_check = *p.b.checkers() != EMPTY;
        let depth = if in_check { depth + 1 } else { depth }; // check extension
        if depth <= 0 { return self.quiesce(p, alpha, beta, ply); }
        if ply > 0 && !in_check && self.drawn(p) { return Ok(0); }

        let (a0, b0) = (alpha, beta);
        let key = Self::key(p);
        let ent = self.probe(key);
        let tt_mv = ent.and_then(|e| e.mv);
        if ply > 0 {
            if let Some(e) = ent {
                if e.depth as i32 >= depth {
                    let s = from_tt(e.score, ply);
                    match e.bound {
                        Bound::Exact => return Ok(s),
                        Bound::Lower if s >= beta => return Ok(s),
                        Bound::Upper if s <= alpha => return Ok(s),
                        _ => {}
                    }
                }
            }
        }
        // Pruning on non-PV, non-check nodes (as in Stockfish).
        if ply > 0 && beta - alpha == 1 && !in_check && beta.abs() < MATE - MAX_PLY as i32 {
            let stat = self.eval(&p.b, p.hm, ply);
            // Reverse futility pruning: static eval is far above beta.
            if depth <= 3 && stat - 120 * depth >= beta { return Ok(stat); }
            // Null-move pruning: if passing still beats beta, this node is too good.
            let stm = p.b.side_to_move();
            let non_pawn = *p.b.color_combined(stm) & !(*p.b.pieces(Piece::Pawn) | *p.b.pieces(Piece::King));
            if nul && depth >= 3 && stat >= beta && non_pawn != EMPTY {
                if let Some(nb) = p.b.null_move() {
                    let np = Pos { b: nb, hm: p.hm + 1 };
                    self.note_null(ply);
                    let red = if depth >= 6 { 3 } else { 2 };
                    self.hist.push(nb.get_hash());
                    let r = self.negamax(&np, depth - 1 - red, -beta, -beta + 1, ply + 1, false);
                    self.hist.pop();
                    let sc = -r?;
                    if sc >= beta { return Ok(if sc >= MATE - MAX_PLY as i32 { beta } else { sc }); }
                }
            }
        }

        let moves = self.order(p, false, tt_mv, ply);
        if moves.is_empty() { return Ok(if in_check { -MATE + ply as i32 } else { 0 }); }
        if ply > 0 && in_check && self.drawn(p) { return Ok(0); }

        let (mut best, mut best_mv) = (-INF, None);
        for (i, &m) in moves.iter().enumerate() {
            if ply == 0 { self.check_time()?; }
            let c = p.child(m);
            self.note_move(ply, &p.b, &c.b, m);
            self.hist.push(c.b.get_hash());
            // Late-move reductions: late quiet moves are searched shallower first.
            let quiet = !is_capture(&p.b, m) && m.get_promotion().is_none();
            let gives_check = *c.b.checkers() != EMPTY;
            let red = if i >= 3 && depth >= 3 && !in_check && quiet && !gives_check {
                1 + (i >= 8 && depth >= 6) as i32
            } else { 0 };
            let r = if i == 0 {
                self.negamax(&c, depth - 1, -beta, -alpha, ply + 1, true)
            } else {
                let mut res = self.negamax(&c, depth - 1 - red, -alpha - 1, -alpha, ply + 1, true);
                if red > 0 {
                    if let Ok(s) = res {
                        if -s > alpha { res = self.negamax(&c, depth - 1, -alpha - 1, -alpha, ply + 1, true); }
                    }
                }
                match res {
                    Ok(s) if -s > alpha && -s < beta => self.negamax(&c, depth - 1, -beta, -alpha, ply + 1, true),
                    o => o,
                }
            };
            self.hist.pop();
            let s = -r?;
            if s > best { best = s; best_mv = Some(m); if ply == 0 { self.iter_move = Some(m); } }
            if s > alpha { alpha = s; }
            if alpha >= beta { self.record_cutoff(p, m, depth, ply); break; }
        }
        let bound = if best <= a0 { Bound::Upper } else if best >= b0 { Bound::Lower } else { Bound::Exact };
        self.store(key, depth, best, bound, best_mv, ply);
        Ok(best)
    }

    /// Returns (score from side-to-move's view, best move).
    /// `game_hist` = zobrist hashes of previous game positions (may be empty).
    pub fn search(&mut self, b: Board, hm: u32, game_hist: &[u64], max_depth: i32,
                  time_limit: Option<Duration>) -> (i32, Option<ChessMove>) {
        let p = Pos { b, hm };
        let legal: Vec<ChessMove> = MoveGen::new_legal(&b).collect();
        if legal.is_empty() { return (if *b.checkers() != EMPTY { -MATE } else { 0 }, None); }

        self.hist = game_hist.to_vec();
        if self.hist.last() != Some(&b.get_hash()) { self.hist.push(b.get_hash()); }
        self.nodes = 0;
        self.completed_depth = 0;
        self.killers = [[None; 2]; MAX_PLY];
        self.history.iter_mut().for_each(|x| *x = 0);
        self.deadline = time_limit.map(|t| Instant::now() + t);
        self.limit = time_limit;
        self.start = Some(Instant::now());

        if self.use_nnue {
            self.acc[0] = nnue::loaded().unwrap().refresh(&b);
        }
        let mut best_move = Some(legal[0]);
        let mut best_score = self.eval(&b, hm, 0);
        let mut prev = best_score;

        for d in 1..=max_depth {
            if self.check_time().is_err() { break; }
            if d > 1 {
                if let (Some(l), Some(st)) = (self.limit, self.start) {
                    if st.elapsed() * 5 > l * 2 { break; } // next depth unlikely to finish
                }
            }
            let (mut alpha, mut beta) = if d == 1 { (-INF, INF) } else {
                ((prev - ASPIRATION).max(-INF), (prev + ASPIRATION).min(INF))
            };
            self.iter_move = None;
            let mut res = self.negamax(&p, d, alpha, beta, 0, true);
            if let Ok(s) = res {
                if s <= alpha || s >= beta {
                    alpha = -INF; beta = INF;
                    self.iter_move = None;
                    res = self.negamax(&p, d, alpha, beta, 0, true);
                }
            }
            match res {
                Ok(s) => {
                    if let Some(m) = self.iter_move {
                        best_score = s; prev = s; best_move = Some(m); self.completed_depth = d;
                        let ms = self.start.map_or(1, |t| t.elapsed().as_millis()).max(1);
                        println!("info depth {} score {} nodes {} nps {} time {} pv {}",
                                 d, uci_score(s), self.nodes, self.nodes as u128 * 1000 / ms, ms, m);
                    }
                }
                Err(Timeout) => break,
            }
        }
        self.deadline = None;
        (best_score, best_move)
    }
}

fn uci_score(s: i32) -> String {
    if s.abs() > MATE - MAX_PLY as i32 {
        let n = (MATE - s.abs() + 1) / 2;
        format!("mate {}", if s > 0 { n } else { -n })
    } else {
        format!("cp {}", s)
    }
}
