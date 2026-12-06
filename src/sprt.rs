//! `rookchess sprt`: plays a match between two UCI engines and stops as soon as an SPRT decides.
//!
//! * Games are played in pairs: the same opening twice, colours swapped (one worker plays both).
//! * The test uses the pentanomial of pair results with the usual normal-approximation LLR.
//! * H0: new is `elo0` stronger than base.  H1: new is `elo1` stronger.  Bounds from alpha/beta.
//!
//! Example:
//!   rookchess sprt --base baseline.exe --openings book.pgn --tc 8+0.08 --concurrency 3
//!
//! Exit code: 0 = H1 accepted, 1 = H0 accepted, 2 = no decision (or error).

use chess::{Board, BoardStatus, ChessMove, Color, MoveGen, Piece};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const USAGE: &str = "usage: rookchess sprt --base <engine> [--new <engine>] [options]
  --new PATH          engine under test (default: this executable)
  --base PATH         reference engine (required)
  --new-opt N=V       UCI option for the new engine (repeatable), e.g. --new-opt \"Move Overhead=10\"
  --base-opt N=V      same for the base engine
  --tc B+I            time control in seconds, base+increment (default 8+0.08)
  --movetime MS       fixed time per move instead of --tc
  --openings FILE     .pgn, or .epd/.fen/.txt with one position per line
  --plies N           plies taken from each PGN game (default 8)
  --pairs N           maximum number of game pairs (default 2000)
  --concurrency N     games in parallel (default 1)
  --elo0 X --elo1 Y   hypotheses (default 0 and 5)
  --alpha A --beta B  error rates (default 0.05 and 0.05)
  --hash MB           Hash for both engines (default 16)
  --threads N         Threads for both engines (default 1)
  --book              leave OwnBook on (default: switched off for both)
  --no-adjudicate     play every game to the end
  --grace MS          clock tolerance before a time loss (default 50)
  --report N          progress line every N pairs (default 5)
  --seed N            opening shuffle seed
  --log FILE          write every game (result, reason, moves) to a file";

#[derive(Clone)]
struct Cfg {
    new_path: String,
    base_path: String,
    new_opts: Vec<(String, String)>,
    base_opts: Vec<(String, String)>,
    base_ms: u64,
    inc_ms: u64,
    movetime: Option<u64>,
    max_pairs: usize,
    concurrency: usize,
    plies: usize,
    openings: Option<String>,
    elo0: f64,
    elo1: f64,
    alpha: f64,
    beta: f64,
    hash: u32,
    threads: u32,
    grace_ms: u64,
    adjudicate: bool,
    own_book: bool,
    report: usize,
    seed: u64,
    log: Option<String>,
}

fn num<T: FromStr>(v: &str, flag: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{flag}: bad value '{v}'"))
}

fn split_opt(v: &str) -> Result<(String, String), String> {
    v.split_once('=')
        .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
        .ok_or_else(|| format!("option '{v}' must look like Name=Value"))
}

fn parse_tc(s: &str) -> Result<(u64, u64), String> {
    let (b, i) = s.split_once('+').unwrap_or((s, "0"));
    let b: f64 = num(b, "--tc")?;
    let i: f64 = num(i, "--tc")?;
    Ok(((b * 1000.0) as u64, (i * 1000.0) as u64))
}

fn parse(args: &[String]) -> Result<Cfg, String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?.to_string_lossy().into_owned();
    let mut c = Cfg {
        new_path: me, base_path: String::new(), new_opts: vec![], base_opts: vec![],
        base_ms: 8000, inc_ms: 80, movetime: None, max_pairs: 2000, concurrency: 1, plies: 8,
        openings: None, elo0: 0.0, elo1: 5.0, alpha: 0.05, beta: 0.05, hash: 16, threads: 1,
        grace_ms: 50, adjudicate: true, own_book: false, report: 5, seed: 0x9E37_79B9_7F4A_7C15, log: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--no-adjudicate" => { c.adjudicate = false; i += 1; continue; }
            "--book" => { c.own_book = true; i += 1; continue; }
            _ => {}
        }
        let v = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?.as_str();
        match flag {
            "--new" => c.new_path = v.to_string(),
            "--base" => c.base_path = v.to_string(),
            "--new-opt" => c.new_opts.push(split_opt(v)?),
            "--base-opt" => c.base_opts.push(split_opt(v)?),
            "--tc" => { let (b, inc) = parse_tc(v)?; c.base_ms = b; c.inc_ms = inc; }
            "--movetime" => c.movetime = Some(num(v, flag)?),
            "--openings" => c.openings = Some(v.to_string()),
            "--plies" => c.plies = num::<usize>(v, flag)?.max(1),
            "--pairs" => c.max_pairs = num::<usize>(v, flag)?.max(1),
            "--concurrency" => c.concurrency = num::<usize>(v, flag)?.max(1),
            "--elo0" => c.elo0 = num(v, flag)?,
            "--elo1" => c.elo1 = num(v, flag)?,
            "--alpha" => c.alpha = num(v, flag)?,
            "--beta" => c.beta = num(v, flag)?,
            "--hash" => c.hash = num(v, flag)?,
            "--threads" => c.threads = num(v, flag)?,
            "--grace" => c.grace_ms = num(v, flag)?,
            "--report" => c.report = num::<usize>(v, flag)?.max(1),
            "--seed" => c.seed = num(v, flag)?,
            "--log" => c.log = Some(v.to_string()),
            _ => return Err(format!("unknown option {flag}")),
        }
        i += 2;
    }
    if c.base_path.is_empty() { return Err("--base is required".into()); }
    if c.elo1 <= c.elo0 { return Err("--elo1 must be larger than --elo0".into()); }
    Ok(c)
}

fn engine_opts(c: &Cfg, extra: &[(String, String)]) -> Vec<(String, String)> {
    let mut v = vec![("Hash".to_string(), c.hash.to_string()), ("Threads".to_string(), c.threads.to_string())];
    if !c.own_book { v.push(("OwnBook".to_string(), "false".to_string())); }
    v.extend(extra.iter().cloned());
    v
}

// ---------------------------------------------------------------- UCI engine process

struct Engine {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    path: String,
    broken: bool,
}

enum Think {
    Move { mv: String, score: Option<i32>, ms: u64 },
    Timeout,
    Dead,
}

fn parse_score(l: &str) -> Option<i32> {
    let t: Vec<&str> = l.split_whitespace().collect();
    let i = t.iter().position(|x| *x == "score")?;
    let v: i32 = t.get(i + 2)?.parse().ok()?;
    match *t.get(i + 1)? {
        "cp" => Some(v),
        "mate" => Some(if v > 0 { 10000 - v } else { -10000 - v }),
        _ => None,
    }
}

impl Engine {
    fn start(path: &str, opts: &[(String, String)]) -> Result<Engine, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start {path}: {e}"))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for l in BufReader::new(stdout).lines() {
                match l {
                    Ok(l) => { if tx.send(l).is_err() { break; } }
                    Err(_) => break,
                }
            }
        });
        let mut e = Engine { child, stdin, rx, path: path.to_string(), broken: false };
        e.send("uci")?;
        e.wait("uciok", 20_000)?;
        for (k, v) in opts { e.send(&format!("setoption name {k} value {v}"))?; }
        e.ready()?;
        Ok(e)
    }

    fn send(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.stdin, "{s}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("{}: {e}", self.path))
    }

    fn wait(&mut self, prefix: &str, ms: u64) -> Result<(), String> {
        let end = Instant::now() + Duration::from_millis(ms);
        loop {
            let left = end.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(l) => { if l.starts_with(prefix) { return Ok(()); } }
                Err(RecvTimeoutError::Timeout) => return Err(format!("{}: timed out waiting for {prefix}", self.path)),
                Err(_) => return Err(format!("{}: engine exited", self.path)),
            }
        }
    }

    fn ready(&mut self) -> Result<(), String> {
        self.send("isready")?;
        self.wait("readyok", 30_000)
    }

    fn new_game(&mut self) -> Result<(), String> {
        self.send("ucinewgame")?;
        self.ready()
    }

    fn think(&mut self, pos: &str, go: &str, limit_ms: u64) -> Think {
        if self.send(pos).is_err() || self.send(go).is_err() {
            self.broken = true;
            return Think::Dead;
        }
        let start = Instant::now();
        let limit = Duration::from_millis(limit_ms);
        let mut score = None;
        loop {
            let left = limit.saturating_sub(start.elapsed());
            match self.rx.recv_timeout(left) {
                Ok(l) => {
                    if l.starts_with("bestmove") {
                        let mv = l.split_whitespace().nth(1).unwrap_or("").to_string();
                        return Think::Move { mv, score, ms: start.elapsed().as_millis() as u64 };
                    }
                    if l.starts_with("info") {
                        if let Some(s) = parse_score(&l) { score = Some(s); }
                    }
                }
                Err(RecvTimeoutError::Timeout) => { self.broken = true; return Think::Timeout; }
                Err(_) => { self.broken = true; return Think::Dead; }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------- one game

#[derive(Clone, Copy, PartialEq)]
enum Res { NewWin, Draw, BaseWin }

struct GameOut {
    res: Res,
    reason: String,
    line: String,
}

fn points(r: Res) -> usize {
    match r { Res::NewWin => 2, Res::Draw => 1, Res::BaseWin => 0 }
}

fn insufficient(b: &Board) -> bool {
    let n = b.combined().popcnt();
    if n <= 2 { return true; }
    let heavy = b.pieces(Piece::Pawn).popcnt() + b.pieces(Piece::Rook).popcnt() + b.pieces(Piece::Queen).popcnt();
    n == 3 && heavy == 0
}

fn finish(res: Res, why: &str, new_white: bool, fen: &str, played: &[String]) -> GameOut {
    let r = match res { Res::NewWin => "new wins", Res::Draw => "draw", Res::BaseWin => "base wins" };
    GameOut {
        res,
        reason: why.to_string(),
        line: format!("{} | {} | {} | {} | {}", if new_white { "new=white" } else { "new=black" }, r, why, fen, played.join(" ")),
    }
}

fn play_game(cfg: &Cfg, new: &mut Engine, base: &mut Engine, new_white: bool, start: &Board, hm0: u32) -> GameOut {
    let fen = start.to_string();
    if new.new_game().is_err() { new.broken = true; return finish(Res::BaseWin, "new engine unresponsive", new_white, &fen, &[]); }
    if base.new_game().is_err() { base.broken = true; return finish(Res::NewWin, "base engine unresponsive", new_white, &fen, &[]); }

    let mut board = *start;
    let mut hm = hm0;
    let mut hashes = vec![board.get_hash()];
    let mut played: Vec<String> = Vec::new();
    let mut new_pov: Vec<Option<i32>> = Vec::new();
    let (mut wclock, mut bclock) = (cfg.base_ms as i64, cfg.base_ms as i64);

    loop {
        match board.status() {
            BoardStatus::Checkmate => {
                let new_is_mated = (board.side_to_move() == Color::White) == new_white;
                return finish(if new_is_mated { Res::BaseWin } else { Res::NewWin }, "checkmate", new_white, &fen, &played);
            }
            BoardStatus::Stalemate => return finish(Res::Draw, "stalemate", new_white, &fen, &played),
            BoardStatus::Ongoing => {}
        }
        if hm >= 100 { return finish(Res::Draw, "fifty-move rule", new_white, &fen, &played); }
        let h = board.get_hash();
        if hashes.iter().filter(|x| **x == h).count() >= 3 { return finish(Res::Draw, "repetition", new_white, &fen, &played); }
        if insufficient(&board) { return finish(Res::Draw, "insufficient material", new_white, &fen, &played); }
        if played.len() >= 400 { return finish(Res::Draw, "move limit", new_white, &fen, &played); }
        if cfg.adjudicate {
            let n = new_pov.len();
            if n >= 4 {
                let last: Vec<i32> = new_pov[n - 4..].iter().flatten().copied().collect();
                if last.len() == 4 {
                    if last.iter().all(|s| *s >= 1000) { return finish(Res::NewWin, "adjudicated win", new_white, &fen, &played); }
                    if last.iter().all(|s| *s <= -1000) { return finish(Res::BaseWin, "adjudicated win", new_white, &fen, &played); }
                }
            }
            if n >= 80 {
                let last: Vec<i32> = new_pov[n - 10..].iter().flatten().copied().collect();
                if last.len() == 10 && last.iter().all(|s| s.abs() <= 8) {
                    return finish(Res::Draw, "adjudicated draw", new_white, &fen, &played);
                }
            }
        }

        let white_moves = board.side_to_move() == Color::White;
        let new_moves = white_moves == new_white;
        let mover_loses = if new_moves { Res::BaseWin } else { Res::NewWin };
        let who = if new_moves { "new" } else { "base" };

        let pos = if played.is_empty() {
            format!("position fen {fen}")
        } else {
            format!("position fen {fen} moves {}", played.join(" "))
        };
        let (go, limit) = match cfg.movetime {
            Some(mt) => (format!("go movetime {mt}"), mt + cfg.grace_ms + 1000),
            None => {
                let mine = if white_moves { wclock } else { bclock };
                (
                    format!("go wtime {} btime {} winc {} binc {}", wclock.max(1), bclock.max(1), cfg.inc_ms, cfg.inc_ms),
                    mine.max(0) as u64 + cfg.grace_ms + 1000,
                )
            }
        };

        let eng: &mut Engine = if new_moves { &mut *new } else { &mut *base };
        match eng.think(&pos, &go, limit) {
            Think::Move { mv, score, ms } => {
                if cfg.movetime.is_none() {
                    let clock = if white_moves { &mut wclock } else { &mut bclock };
                    if ms as i64 > *clock + cfg.grace_ms as i64 {
                        return finish(mover_loses, &format!("{who} loses on time"), new_white, &fen, &played);
                    }
                    *clock += cfg.inc_ms as i64 - ms as i64;
                }
                let m = match ChessMove::from_str(&mv) {
                    Ok(m) => m,
                    Err(_) => return finish(mover_loses, &format!("{who} illegal move"), new_white, &fen, &played),
                };
                if !MoveGen::new_legal(&board).any(|x| x == m) {
                    return finish(mover_loses, &format!("{who} illegal move"), new_white, &fen, &played);
                }
                let irreversible = board.piece_on(m.get_source()) == Some(Piece::Pawn) || board.piece_on(m.get_dest()).is_some();
                board = board.make_move_new(m);
                if irreversible { hm = 0; hashes.clear(); } else { hm += 1; }
                hashes.push(board.get_hash());
                played.push(mv);
                new_pov.push(score.map(|s| if new_moves { s } else { -s }));
            }
            Think::Timeout => return finish(mover_loses, &format!("{who} loses on time"), new_white, &fen, &played),
            Think::Dead => return finish(mover_loses, &format!("{who} crashed"), new_white, &fen, &played),
        }
    }
}

// ---------------------------------------------------------------- statistics

fn expected(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

/// Mean and per-pair variance of the pair score (0, 0.25, 0.5, 0.75, 1); `reg` avoids empty cells.
fn pair_stats(p: &[u32; 5], reg: bool) -> (f64, f64, f64) {
    let c: Vec<f64> = p.iter().map(|&x| if reg && x == 0 { 1e-3 } else { x as f64 }).collect();
    let total: f64 = c.iter().sum();
    if total <= 0.0 { return (0.0, 0.5, 0.0); }
    let xs = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mu: f64 = c.iter().zip(xs.iter()).map(|(n, x)| n / total * x).sum();
    let var: f64 = c.iter().zip(xs.iter()).map(|(n, x)| n / total * (x - mu) * (x - mu)).sum();
    (p.iter().map(|&x| x as f64).sum(), mu, var)
}

fn llr(p: &[u32; 5], elo0: f64, elo1: f64) -> f64 {
    let (n, mu, var) = pair_stats(p, true);
    if n < 2.0 || var <= 0.0 { return 0.0; }
    let (s0, s1) = (expected(elo0), expected(elo1));
    n * (s1 - s0) * (2.0 * mu - s0 - s1) / (2.0 * var)
}

fn elo_estimate(p: &[u32; 5]) -> Option<(f64, f64)> {
    let (n, mu, var) = pair_stats(p, false);
    if n < 2.0 || mu <= 0.0 || mu >= 1.0 { return None; }
    let elo = -400.0 * (1.0 / mu - 1.0).log10();
    let slope = 400.0 / std::f64::consts::LN_10 / (mu * (1.0 - mu));
    Some((elo, 1.96 * (var / n).sqrt() * slope))
}

fn bounds(c: &Cfg) -> (f64, f64) {
    ((c.beta / (1.0 - c.alpha)).ln(), ((1.0 - c.beta) / c.alpha).ln())
}

fn elo_text(p: &[u32; 5]) -> String {
    match elo_estimate(p) {
        Some((e, err)) => format!("{e:+.1} +/- {err:.1}"),
        None => "n/a".to_string(),
    }
}

// ---------------------------------------------------------------- shared state and workers

struct Tally {
    pent: [u32; 5],
    wdl: [u32; 3],
    why: HashMap<String, u32>,
}

struct Shared {
    t: Mutex<Tally>,
    next: AtomicUsize,
    stop: AtomicBool,
    verdict: Mutex<Option<bool>>,
    log: Mutex<Option<std::fs::File>>,
}

fn record(cfg: &Cfg, sh: &Shared, a: &GameOut, b: &GameOut) {
    let mut t = sh.t.lock().unwrap();
    if sh.stop.load(Ordering::SeqCst) { return; } // decision already made: ignore late pairs
    for g in [a, b] {
        match g.res {
            Res::NewWin => t.wdl[0] += 1,
            Res::Draw => t.wdl[1] += 1,
            Res::BaseWin => t.wdl[2] += 1,
        }
        *t.why.entry(g.reason.clone()).or_insert(0) += 1;
    }
    t.pent[points(a.res) + points(b.res)] += 1;
    if let Some(f) = sh.log.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{}", a.line);
        let _ = writeln!(f, "{}", b.line);
    }
    let n: u32 = t.pent.iter().sum();
    let l = llr(&t.pent, cfg.elo0, cfg.elo1);
    let (lo, hi) = bounds(cfg);
    if (n as usize) % cfg.report == 0 {
        println!(
            "pairs {n} | games {} | {}-{}-{} (W-L-D) | Elo {} | LLR {l:.2} [{lo:.2}, {hi:.2}]",
            n * 2, t.wdl[0], t.wdl[2], t.wdl[1], elo_text(&t.pent)
        );
    }
    if l >= hi {
        *sh.verdict.lock().unwrap() = Some(true);
        sh.stop.store(true, Ordering::SeqCst);
    } else if l <= lo {
        *sh.verdict.lock().unwrap() = Some(false);
        sh.stop.store(true, Ordering::SeqCst);
    }
}

fn worker(cfg: Arc<Cfg>, sh: Arc<Shared>, ops: Arc<Vec<(Board, u32)>>, order: Arc<Vec<usize>>) {
    let fail = |e: String| { eprintln!("{e}"); sh.stop.store(true, Ordering::SeqCst); };
    let mut new_e = match Engine::start(&cfg.new_path, &cfg.new_opts) { Ok(e) => e, Err(e) => return fail(e) };
    let mut base_e = match Engine::start(&cfg.base_path, &cfg.base_opts) { Ok(e) => e, Err(e) => return fail(e) };
    loop {
        if sh.stop.load(Ordering::SeqCst) { break; }
        let idx = sh.next.fetch_add(1, Ordering::SeqCst);
        if idx >= cfg.max_pairs { break; }
        let (start, hm) = ops[order[idx % order.len()]];
        let g1 = play_game(&cfg, &mut new_e, &mut base_e, true, &start, hm);
        if sh.stop.load(Ordering::SeqCst) { break; }
        let g2 = play_game(&cfg, &mut new_e, &mut base_e, false, &start, hm);
        if new_e.broken {
            match Engine::start(&cfg.new_path, &cfg.new_opts) { Ok(e) => new_e = e, Err(e) => return fail(e) }
        }
        if base_e.broken {
            match Engine::start(&cfg.base_path, &cfg.base_opts) { Ok(e) => base_e = e, Err(e) => return fail(e) }
        }
        record(&cfg, &sh, &g1, &g2);
    }
}

// ---------------------------------------------------------------- openings

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn random_openings(n: usize, plies: usize, seed: u64) -> Vec<(Board, u32)> {
    let mut rng = seed | 1;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = Board::default();
        for _ in 0..plies {
            let mv: Vec<ChessMove> = MoveGen::new_legal(&b).collect();
            if mv.is_empty() { break; }
            b = b.make_move_new(mv[(xorshift(&mut rng) % mv.len() as u64) as usize]);
        }
        if b.status() == BoardStatus::Ongoing { v.push((b, 0)); }
    }
    v
}

fn load_openings(path: &str, plies: usize) -> Result<Vec<(Board, u32)>, String> {
    let mut v: Vec<(Board, u32)> = Vec::new();
    let is_pgn = Path::new(path).extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("pgn"));
    if is_pgn {
        for line in crate::book::pgn_openings(Path::new(path), plies)? {
            let mut b = Board::default();
            for m in line { b = b.make_move_new(m); }
            if b.status() == BoardStatus::Ongoing { v.push((b, 0)); }
        }
    } else {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        for l in text.lines() {
            let l = l.trim();
            if l.is_empty() || l.starts_with('#') { continue; }
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 4 { continue; }
            let hm = f.get(4).and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
            let full = f.get(5).and_then(|x| x.parse::<u32>().ok()).unwrap_or(1);
            let fen = format!("{} {} {} {} {hm} {full}", f[0], f[1], f[2], f[3]);
            if let Ok(b) = Board::from_str(&fen) {
                if b.status() == BoardStatus::Ongoing { v.push((b, hm)); }
            }
        }
    }
    if v.is_empty() { return Err(format!("no usable openings in {path}")); }
    Ok(v)
}

// ---------------------------------------------------------------- entry point

pub fn run(args: &[String]) -> i32 {
    let mut cfg = match parse(args) {
        Ok(c) => c,
        Err(e) => { eprintln!("sprt: {e}\n{USAGE}"); return 2; }
    };
    cfg.new_opts = engine_opts(&cfg, &cfg.new_opts.clone());
    cfg.base_opts = engine_opts(&cfg, &cfg.base_opts.clone());

    let mut rng = cfg.seed | 1;
    let (ops, shuffled) = match &cfg.openings {
        Some(p) => match load_openings(p, cfg.plies) {
            Ok(v) => (v, true),
            Err(e) => { eprintln!("sprt: {e}"); return 2; }
        },
        None => {
            eprintln!("sprt: no --openings given, using random 6-ply openings (a book or EPD set is better)");
            (random_openings(cfg.max_pairs, 6, cfg.seed), false)
        }
    };
    if ops.is_empty() { eprintln!("sprt: no openings"); return 2; }
    let mut order: Vec<usize> = (0..ops.len()).collect();
    if shuffled {
        for i in (1..order.len()).rev() {
            let j = (xorshift(&mut rng) % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
    }

    let (lo, hi) = bounds(&cfg);
    let tc = match cfg.movetime {
        Some(ms) => format!("{ms} ms/move"),
        None => format!("{}+{} s", cfg.base_ms as f64 / 1000.0, cfg.inc_ms as f64 / 1000.0),
    };
    println!("SPRT  new: {}\n      base: {}", cfg.new_path, cfg.base_path);
    println!("tc {tc} | {} openings | up to {} pairs | concurrency {}", ops.len(), cfg.max_pairs, cfg.concurrency);
    println!("H0: Elo {:+} | H1: Elo {:+} | alpha {} beta {} | LLR bounds [{lo:.2}, {hi:.2}]", cfg.elo0, cfg.elo1, cfg.alpha, cfg.beta);

    let log = cfg.log.as_ref().and_then(|p| std::fs::File::create(p).ok());
    let sh = Arc::new(Shared {
        t: Mutex::new(Tally { pent: [0; 5], wdl: [0; 3], why: HashMap::new() }),
        next: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
        verdict: Mutex::new(None),
        log: Mutex::new(log),
    });
    let started = Instant::now();
    let (cfg, ops, order) = (Arc::new(cfg), Arc::new(ops), Arc::new(order));
    let handles: Vec<_> = (0..cfg.concurrency)
        .map(|_| {
            let (c, s, o, r) = (cfg.clone(), sh.clone(), ops.clone(), order.clone());
            thread::spawn(move || worker(c, s, o, r))
        })
        .collect();
    for h in handles { let _ = h.join(); }

    let t = sh.t.lock().unwrap();
    let pairs: u32 = t.pent.iter().sum();
    let l = llr(&t.pent, cfg.elo0, cfg.elo1);
    let score = if pairs > 0 { (t.wdl[0] as f64 + 0.5 * t.wdl[1] as f64) / (pairs * 2) as f64 } else { 0.0 };
    println!("\nScore of new vs base: {} - {} - {}  [{score:.3}]  ({} games, {:.0}s)",
             t.wdl[0], t.wdl[2], t.wdl[1], pairs * 2, started.elapsed().as_secs_f64());
    println!("Pairs (LL, LD, DD/WL, WD, WW): {:?}", t.pent);
    println!("Elo difference: {} | LLR {l:.2} [{lo:.2}, {hi:.2}]", elo_text(&t.pent));
    let mut why: Vec<(&String, &u32)> = t.why.iter().collect();
    why.sort_by(|a, b| b.1.cmp(a.1));
    println!("Game endings: {}", why.iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>().join(", "));
    let v = *sh.verdict.lock().unwrap();
    match v {
        Some(true) => { println!("SPRT: H1 accepted (new is stronger by about {:+} Elo or more)", cfg.elo1); 0 }
        Some(false) => { println!("SPRT: H0 accepted (no gain of {:+} Elo shown)", cfg.elo1); 1 }
        None => { println!("SPRT: no decision after {pairs} pairs"); 2 }
    }
}