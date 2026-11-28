mod eval;
mod search;
mod values;

use chess::{Board, ChessMove, Color, MoveGen};
use search::{Pos, Searcher};
use std::io::{self, BufRead};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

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

/// Returns (max depth, time limit) from the tokens after `go`.
fn parse_go(t: &[&str], white: bool) -> (i32, Option<Duration>) {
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
    let ms = if let Some(ms) = movetime {
        // Safety margin: Cute Chess forfeits on even a few ms of overshoot.
        Some(ms.saturating_sub((ms / 10).max(100)).max(1))
    } else {
        let (time, inc) = if white { (wt, wi) } else { (bt, bi) };
        time.map(|tm| {
            let moves = mtg.unwrap_or(30).max(1);
            let budget = (tm / moves + inc * 3 / 4).min(tm * 7 / 10);
            budget.saturating_sub(100).max(1) // keep a margin for lag
        })
    };
    // No depth, no clock and no `infinite`: don't think forever.
    let ms = if ms.is_none() && depth.is_none() && !t.contains(&"infinite") { Some(5000) } else { ms };
    (depth.unwrap_or(64).min(64) as i32, ms.map(Duration::from_millis))
}

fn main() {
    let stop = Arc::new(AtomicBool::new(false));
    let searcher = Arc::new(Mutex::new(Searcher::new(stop.clone())));
    let mut game = startpos();

    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                println!("id name RookChess-Rust v4-margin10");
                println!("id author RookChess");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("eval") => println!("eval {} (side to move)", eval::evaluate(&game.pos.b, game.pos.hm)),
            Some("ucinewgame") => {
                searcher.lock().unwrap().clear();
                game = startpos();
            }
            Some("position") => {
                if let Some(g) = set_position(&t[1..]) { game = g; }
            }
            Some("go") => {
                let white = game.pos.b.side_to_move() == Color::White;
                let (depth, limit) = parse_go(&t[1..], white);
                println!("info string v4 search budget {:?} max depth {}", limit, depth);
                let (pos, hist) = (game.pos, game.hist.clone());
                let s = searcher.clone();
                stop.store(false, Ordering::Relaxed);
                // Big stack: the search is recursive.
                thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn(move || {
                        let mut s = s.lock().unwrap();
                        let (_, mv) = s.search(pos.b, pos.hm, &hist, depth, limit);
                        println!("bestmove {}", mv.map_or("0000".to_string(), |m| m.to_string()));
                    })
                    .expect("failed to start search thread");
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
