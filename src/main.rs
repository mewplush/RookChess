mod eval;
mod search;
mod values;

use chess::Board;
use std::{env, str::FromStr};

fn main() {
    let a: Vec<String> = env::args().collect();
    let fen = a.get(1).map(String::as_str)
        .unwrap_or("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    let depth: i32 = a.get(2).and_then(|d| d.parse().ok()).unwrap_or(4);
    let board = Board::from_str(fen).expect("bad FEN");
    let mut s = search::Searcher::new();
    let t = std::time::Instant::now();
    let (score, mv) = s.search(board, 0, &[], depth, None);
    println!("bestmove {} score {} depth {} nodes {} time {:?}",
             mv.map(|m| m.to_string()).unwrap_or("none".into()),
             score, s.completed_depth, s.nodes, t.elapsed());
}
