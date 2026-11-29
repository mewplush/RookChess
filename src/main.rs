mod eval;
mod nnue;
mod search;
mod train;
mod values;

use chess::{Board, ChessMove, Color, MoveGen};
use search::{Pos, Searcher};
use std::io::{self, BufRead};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct Game {
    pos: Pos,
    hist: Vec<u64>, // zobrist hashes of every position so far (for repetitions)
}

fn startpos() -> Game {
    let b = Board::default();
    Game { pos: Pos { b, hm: 0 }, hist: vec![b.get_hash()] }
}

/// Parses: `startpos [moves ...]` or `fen <6 fields> [moves ...]`
fn set_position(args: &[&str]) -> Option<Game> {
    let (board, hm, next) = match args.first() {
        Some(&"startpos") => (Board::default(), 0u32, 1),
        Some(&"fen") => {
            let end = args.iter().position(|&t| t == "moves").unwrap_or(args.len());
            let parts = &args[1..end];
            let b = Board::from_str(&parts.join(" ")).ok()?;
            let hm = parts.get(4).and_then(|x| x.parse().ok()).unwrap_or(0);
            (b, hm, end)
        }
        _ => return None,
    };
    let mut pos = Pos { b: board, hm };
    let mut hist = vec![board.get_hash()];
    if args.get(next) == Some(&"moves") {
        for t in &args[next + 1..] {
            let m = ChessMove::from_str(t).ok()?;
            if !MoveGen::new_legal(&pos.b).any(|x| x == m) { return None; }
            pos = pos.child(m);
            hist.push(pos.b.get_hash());
        }
    }
    Some(Game { pos, hist })
}

/// Returns (max depth, soft time target, hard time limit) from the tokens after `go`.
fn parse_go(t: &[&str], white: bool, overhead: u64) -> (i32, Option<Duration>, Option<Duration>) {
    let (mut depth, mut movetime, mut mtg) = (None, None, None);
    let (mut wt, mut bt, mut wi, mut bi) = (None, None, 0u64, 0u64);
    for i in 0..t.len() {
        let v = t.get(i + 1).and_then(|x| x.parse::<u64>().ok());
        match t[i] {
            "depth" => depth = v,
            "movetime" => movetime = v,
            "wtime" => wt = v,
            "btime" => bt = v,
            "winc" => wi = v.unwrap_or(0),
            "binc" => bi = v.unwrap_or(0),
            "movestogo" => mtg = v,
            _ => {}
        }
    }
    // `soft` = target per move (None: use everything up to `hard`), `hard` = absolute limit.
    let (mut soft, mut hard) = if let Some(ms) = movetime {
        (None, Some(ms.saturating_sub(overhead).max(1)))
    } else {
        let (time, inc) = if white { (wt, wi) } else { (bt, bi) };
        match time {
            Some(tm) => {
                let moves = mtg.unwrap_or(30).max(1);
                let soft = (tm / moves + inc * 3 / 4).min(tm * 3 / 10).saturating_sub(overhead).max(1);
                let hard = (soft * 3).min(tm * 6 / 10).saturating_sub(overhead).max(soft);
                (Some(soft), Some(hard))
            }
            None => (None, None),
        }
    };
    // No depth, no clock and no `infinite`: don't think forever.
    if hard.is_none() && depth.is_none() && !t.contains(&"infinite") { soft = None; hard = Some(5000); }
    (depth.unwrap_or(64).min(64) as i32, soft.map(Duration::from_millis), hard.map(Duration::from_millis))
}

const BENCH_FENS: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
];

/// `bench [depth]`: fixed-depth search of a few positions, prints total nodes/time/nps.
fn run_bench(searcher: &Arc<Mutex<Searcher>>, depth: i32) {
    let s = searcher.clone();
    thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let mut s = s.lock().unwrap();
            let (mut nodes, t0) = (0u64, Instant::now());
            for fen in BENCH_FENS {
                let b = Board::from_str(fen).expect("bad bench FEN");
                s.clear();
                s.search(b, 0, &[], depth, None, None);
                nodes += s.total_nodes();
            }
            let ms = t0.elapsed().as_millis().max(1);
            println!("bench depth {} nodes {} time {} ms nps {}", depth, nodes, ms, nodes as u128 * 1000 / ms);
        })
        .expect("failed to start bench thread")
        .join()
        .ok();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => { train::train(&args[1..]); return; }
        Some("evalnet") => { train::evalnet(&args[1..]); return; }
        _ => {}
    }

    let stop = Arc::new(AtomicBool::new(false));
    let searcher = Arc::new(Mutex::new(Searcher::new(stop.clone())));
    let mut game = startpos();
    let mut overhead: u64 = 30;

    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                let nnue_on = nnue::loaded().is_some();
                println!("id name {}", if nnue_on { "RookChess-Rust v8-nnue" } else { "RookChess-Rust v8-hce" });
                println!("id author MewPlush");
                println!("info string {}", if nnue_on { "eval nnue" } else { "eval classical" });
                println!("option name Hash type spin default 128 min 1 max 8192");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("setoption") => {
                // setoption name <Name> value <N>
                let ni = t.iter().position(|x| x.eq_ignore_ascii_case("name"));
                let vi = t.iter().position(|x| x.eq_ignore_ascii_case("value"));
                if let (Some(ni), Some(vi)) = (ni, vi) {
                    if ni < vi {
                        let name = t[ni + 1..vi].join(" ").to_lowercase();
                        let val = t.get(vi + 1).and_then(|x| x.parse::<usize>().ok());
                        match (name.as_str(), val) {
                            ("hash", Some(mb)) => searcher.lock().unwrap().resize_tt(mb.min(8192)),
                            ("threads", Some(n)) => searcher.lock().unwrap().set_threads(n),
                            ("move overhead", Some(ms)) => overhead = ms.min(5000) as u64,
                            _ => {}
                        }
                    }
                }
            }
            Some("eval") => {
                let kind = if nnue::loaded().is_some() { "nnue" } else { "classical" };
                println!("eval {} ({kind}, side to move)", eval::evaluate(&game.pos.b, game.pos.hm));
            }
            Some("ucinewgame") => {
                searcher.lock().unwrap().clear();
                game = startpos();
            }
            Some("position") => {
                if let Some(g) = set_position(&t[1..]) { game = g; }
            }
            Some("go") => {
                let white = game.pos.b.side_to_move() == Color::White;
                let (depth, soft, hard) = parse_go(&t[1..], white, overhead);
                println!("info string v7 search soft {:?} hard {:?} max depth {}", soft, hard, depth);
                let (pos, hist) = (game.pos, game.hist.clone());
                let s = searcher.clone();
                stop.store(false, Ordering::Relaxed);
                // Big stack: the search is recursive.
                thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn(move || {
                        let mut s = s.lock().unwrap();
                        let (_, mv) = s.search(pos.b, pos.hm, &hist, depth, soft, hard);
                        println!("bestmove {}", mv.map_or("0000".to_string(), |m| m.to_string()));
                    })
                    .expect("failed to start search thread");
            }
            Some("bench") => {
                let depth = t.get(1).and_then(|d| d.parse().ok()).unwrap_or(8);
                run_bench(&searcher, depth);
            }
            Some("stop") => stop.store(true, Ordering::Relaxed),
            Some("quit") => {
                stop.store(true, Ordering::Relaxed);
                break;
            }
            _ => {} // setoption, debug, etc. are ignored
        }
    }
}