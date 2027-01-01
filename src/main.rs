mod book;
mod eval;
mod features;
mod nnue;
mod rke5;
mod search;
mod sprt;
mod train_rke5;
mod tb;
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
    Game { pos: Pos::new(b, 0), hist: vec![b.get_hash()] }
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
    let mut pos = Pos::new(board, hm);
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
fn parse_go(t: &[&str], white: bool, overhead: u64) -> (i32, Option<Duration>, Option<Duration>, u64) {
    let (mut depth, mut movetime, mut mtg, mut nodes) = (None, None, None, None);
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
            "nodes" => nodes = v,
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
                // Reserve the per-move lag once from the clock, then split what is left.
                // (Subtracting it from each move's slice made the search ~1 ms at low time.)
                let avail = tm.saturating_sub(overhead);
                // Sudden death (inc==0) uses Stockfish's default mtg=50: the
                // 30-move default drained 600+0 games before move 190.
                let moves = mtg.unwrap_or(if inc == 0 { 50 } else { 30 }).max(1);
                let soft = (avail / moves + inc * 3 / 4).min(avail * 3 / 10).max(1);
                let hard = (soft * 3).min(avail * 35 / 100).max(soft);
                (Some(soft), Some(hard))
            }
            None => (None, None),
        }
    };
    // No depth, no clock, no nodes and no `infinite`: don't think forever.
    if hard.is_none() && depth.is_none() && nodes.is_none() && !t.contains(&"infinite") { soft = None; hard = Some(5000); }
    (depth.unwrap_or(64).min(64) as i32, soft.map(Duration::from_millis), hard.map(Duration::from_millis), nodes.unwrap_or(0))
}

const BENCH_FENS: [&str; 54] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2b1k1nr/1p2bppp/1qn1p3/4P3/1pBP4/4BN2/5PPP/1N1Q1RK1 b k - 2 14",
    "2rq1rk1/pp3ppp/2b1p3/4P3/1n1Pp3/2N1P3/PP4PP/R1BQ1RK1 w - - 2 16",
    "r2qkb1r/1p1nnpp1/p3p2p/4P3/3BN3/3p1N2/PP3PPP/R2Q1RK1 b kq - 2 14",
    "5rk1/ppp1nppp/5q2/3p1b2/3P4/N1P2PP1/PP2QKBP/4R3 b - - 2 20",
    "rn2k2r/pp3ppp/2p1p3/q2n4/3P2P1/2P2Q1P/P1PB4/1K1R1B1R b kq - 4 13",
    "r1bqkb1r/pp2pppp/2np1n2/8/2B1P3/2N2N2/PP3PPP/R1BQK2R w KQkq - 2 7",
    "r1b1k2r/5ppp/p1n1p3/1p1pq1P1/2n4Q/2NB4/PPP3P1/1K1R2NR b kq - 3 18",
    "4k2r/1b2qppp/p1p1p3/1p1nP3/4N3/P4QP1/BPP5/3K1R2 b k - 2 20",
    "r4rk1/1pp2ppp/4bnn1/pP2p3/Pq6/1N1PPN1P/4BPP1/R1Q2RK1 w - - 0 18",
    "r2q1rk1/pb1n1ppp/1p2p1n1/2pP4/4P3/2N1BPP1/PP4BP/2RQ1RK1 b - - 0 14",
    "1n3rk1/pp4p1/1bp4p/4Pp2/1P3B2/2P2N1P/1P3PP1/3R2K1 w - - 2 23",
    "2kr4/pp4p1/7p/3rbp2/3N4/2PKP3/PP1B2P1/R6Q b - - 1 20",
    "8/pkp5/2p5/2P2Kp1/1P3p2/PR3P1p/6r1/8 w - - 0 37",
    "r2r4/2p2pk1/1p2q1p1/2n1p3/2P1P3/4Q2P/5PP1/2R1R1K1 b - - 2 25",
    "7k/pp5p/3r4/3B1p2/1P1P2rP/6P1/P4K2/8 w - - 1 32",
    "Q7/2b2ppk/2p4p/1p1p3b/2nP4/4PNPP/N3BP1K/1q6 w - - 3 27",
    "r3k2r/pppq1p2/n2b4/3P4/3P4/4PQ2/P1P3B1/R1B2RK1 w kq - 1 19",
    "8/5kpp/5p2/R1p5/BpP2P2/6P1/r6P/6K1 b - - 0 31",
    "3R4/r6r/p1p2pkp/B1p3p1/2P3P1/4NN1b/P4P1P/4R1K1 b - - 0 30",
    "5rk1/pp2p2p/3pb3/6r1/2P1P3/1P6/P3B2P/1R4RK b - - 4 27",
    "2r2r1k/p5pB/1p2p3/2qp4/5Pn1/4P2R/PP4PP/RQ4K1 b - - 6 20",
    "4rrk1/N4ppp/p3pn2/2Pp4/NP6/8/P4PPP/2R1R1K1 b - - 0 26",
    "3k4/1r5r/R7/1p2p3/1P2P2p/P2P3P/5P1P/2R2K2 b - - 0 33",
    "r7/pp2b3/2p1bknB/4pp2/2Pp4/3P1B2/PP2KPP1/7R w - - 0 27",
    "6r1/1p3k2/p1b1p3/3pPp2/1P2n1p1/P2R2P1/6NP/2R3K1 b - - 17 48",
    "1r5k/p4p1p/b1r1pp2/2Np4/P1nR3P/1N4P1/5PK1/2R5 w - - 5 34",
    "6k1/p1R1b1p1/1p2pp1p/7q/3PbPN1/4B2P/PP4PK/8 b - - 3 27",
    "r4rk1/1p4pp/1q2pn2/8/Q7/Pn4PP/1P1B2B1/R3R2K w - - 1 22",
    "2k1r3/1p6/1Bp2p2/4p1p1/7p/2P2R2/PK6/8 b - - 1 32",
    "8/1p6/p2pR3/3r1k2/1P3p2/8/P1K5/8 w - - 2 41",
    "8/8/3k2p1/1p4P1/p2K3p/PqP4P/3R4/8 w - - 2 56",
    "4r1k1/8/p7/6Kp/1p4p1/1P4P1/P1P4P/2R5 b - - 1 33",
    "8/8/8/7p/5ppN/5P2/4k1K1/8 b - - 2 53",
    "8/5p1p/3k2p1/2N5/1P6/P7/5PPP/2n1K3 b - - 4 34",
    "8/4k3/3p4/2r4P/2N1P1P1/5K2/8/8 w - - 5 43",
    "8/5p2/8/3kb3/6P1/4BK1p/8/8 b - - 1 49",
    "8/6pk/7p/1PQp4/8/4P2P/5qPK/8 b - - 2 46",
    "8/4bp2/3p1kp1/1R5p/P3P3/2P2P2/6KP/8 b - - 0 49",
    "8/5kp1/R3r2p/8/8/7P/6P1/5K2 w - - 1 46",
    "2k3r1/p1p5/5p2/7B/1R5P/P1PP4/1P5K/8 b - - 0 34",
    "8/8/4k3/8/2p5/2P5/3K4/3R4 w - - 0 1",
    "8/5pk1/6p1/8/3R4/6P1/5PK1/4r3 w - - 0 1",
    "4k3/8/8/8/8/8/PPP5/R3K3 w Q - 0 1",
    "8/8/1k6/2b5/2pP4/8/5K2/8 b - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/2k5/8/2K1P3/8/8/8/8 w - - 0 1",
    "r3k2r/pp3ppp/2n1bn2/3p4/3P4/2N1BN2/PP3PPP/R3K2R w KQkq - 0 1",
    "2r3k1/pp3pp1/4p2p/3pP3/3P4/P1R3P1/1P3P1P/6K1 w - - 0 1",
];

/// Endgame-heavy positions for `tbbench`; the deeper ones only reach the tables after trades.
const TB_BENCH_FENS: [&str; 8] = [
    "8/5pk1/6p1/8/3R4/6P1/5PK1/4r3 w - - 0 1",
    "8/pp3k2/2p2p2/8/8/2P2P2/PP3K2/8 w - - 0 1",
    "4k3/8/8/8/8/8/PPP5/R3K3 w - - 0 1",
    "8/8/4k3/8/2p5/2P5/3K4/3R4 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/2k5/8/2K1P3/8/8/8/8 w - - 0 1",
    "8/8/1k6/2b5/2pP4/8/5K2/8 b - - 0 1",
    "2r3k1/pp3pp1/4p2p/3pP3/3P4/P1R3P1/1P3P1P/6K1 w - - 0 1",
];

/// `tbbench [depth]`: the same endgames searched with the tables unloaded and loaded.
fn tb_bench(searcher: &Arc<Mutex<Searcher>>, depth: i32) {
    if tb::max_pieces() == 0 { println!("tbbench: no tablebases loaded (use SyzygyPath)"); return; }
    let path = tb::current_path();
    let s = searcher.clone();
    thread::Builder::new().stack_size(64 << 20).spawn(move || {
        let mut s = s.lock().unwrap();
        s.quiet = true;
        println!("tbbench depth {depth}, tables up to {} pieces", tb::max_pieces());
        println!("{:>2} {:>3} | {:>10} {:>7} {:>6} {:>6} | {:>10} {:>7} {:>6} {:>6} {:>8} {:>6}",
                 "#", "men", "off nodes", "ms", "score", "move", "on nodes", "ms", "score", "move", "probes", "hits");
        let (mut t_off, mut t_on, mut n_off, mut n_on, mut differ) = (0u128, 0u128, 0u64, 0u64, 0);
        for (i, fen) in TB_BENCH_FENS.iter().enumerate() {
            let b = Board::from_str(fen).expect("bad tbbench FEN");
            let mut run = |on: bool| {
                let _ = tb::set_path(if on { &path } else { "" });
                tb::reset_stats();
                s.clear();
                let t0 = Instant::now();
                let (sc, mv) = s.search(b, 0, &[], depth, None, None);
                (s.total_nodes(), t0.elapsed().as_millis().max(1), sc, mv.map_or("-".into(), |m| m.to_string()), tb::stats())
            };
            let off = run(false);
            let on = run(true);
            if off.3 != on.3 { differ += 1; }
            t_off += off.1; t_on += on.1; n_off += off.0; n_on += on.0;
            println!("{:>2} {:>3} | {:>10} {:>7} {:>6} {:>6} | {:>10} {:>7} {:>6} {:>6} {:>8} {:>6}",
                     i + 1, b.combined().popcnt(), off.0, off.1, off.2, off.3, on.0, on.1, on.2, on.3, on.4 .0, on.4 .1);
        }
        let _ = tb::set_path(&path);
        s.quiet = false;
        println!("total: tables off {n_off} nodes {t_off} ms; tables on {n_on} nodes {t_on} ms; different best move in {differ} of {}", TB_BENCH_FENS.len());
        println!("(scores of +-30000 are tablebase results; a different move is expected where the tables know better)");
    }).expect("failed to start tbbench thread").join().ok();
}

/// Number of leaf nodes reachable in `depth` plies.
fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 { return 1; }
    if depth == 1 { return MoveGen::new_legal(b).count() as u64; }
    MoveGen::new_legal(b).map(|m| perft(&b.make_move_new(m), depth - 1)).sum()
}

/// Root move breakdown, in the order `perft` visits them.
fn perft_detail(b: &Board, depth: u32) {
    let mut total = 0u64;
    let (mut caps, mut eps, mut castles, mut promos, mut checks, mut mates) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for m in MoveGen::new_legal(b) {
        let c = b.make_move_new(m);
        let n = perft(&c, depth.saturating_sub(1));
        total += n;
        if b.piece_on(m.get_dest()).is_some() { caps += n; }
        if b.piece_on(m.get_source()) == Some(chess::Piece::Pawn)
            && m.get_source().get_file() != m.get_dest().get_file()
            && b.piece_on(m.get_dest()).is_none() { eps += n; }
        if b.piece_on(m.get_source()) == Some(chess::Piece::King) {
            let (sf, df) = (m.get_source().get_file().to_index(), m.get_dest().get_file().to_index());
            if sf.abs_diff(df) == 2 { castles += n; }
        }
        if m.get_promotion().is_some() { promos += n; }
        if *c.checkers() != chess::EMPTY {
            checks += n;
            if MoveGen::new_legal(&c).next().is_none() { mates += n; }
        }
    }
    println!("perft depth {depth}: nodes {total}");
    println!("  captures {caps}  ep {eps}  castles {castles}  promotions {promos}  checks {checks}  mates {mates}");
}

/// `bench [depth]`: fixed-depth search of a few positions. Prints the total
/// node count and a signature (node counts plus best moves) so refactors can be
/// verified node-for-node. Single-threaded and depth-limited, so deterministic.
fn run_bench(searcher: &Arc<Mutex<Searcher>>, depth: i32) {
    let s = searcher.clone();
    thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let mut s = s.lock().unwrap();
            let threads = s.threads();
            s.set_threads(1);
            s.quiet = true;
            let (mut nodes, t0) = (0u64, Instant::now());
            let mut sig = 0xcbf2_9ce4_8422_2325u64;
            for fen in BENCH_FENS {
                let b = Board::from_str(fen).expect("bad bench FEN");
                s.clear();
                let (_, mv) = s.search(b, 0, &[], depth, None, None);
                let n = s.total_nodes();
                nodes += n;
                let mv_bits = mv.map_or(0u64, |m| {
                    (m.get_source().to_index() as u64) << 6 | m.get_dest().to_index() as u64 | 0x1000
                });
                for v in [n, mv_bits] {
                    sig ^= v;
                    sig = sig.wrapping_mul(0x100_0000_01b3);
                }
            }
            let ms = t0.elapsed().as_millis().max(1);
            s.quiet = false;
            s.set_threads(threads);
            println!("bench depth {} nodes {} signature {:016x} time {} ms nps {}",
                     depth, nodes, sig, ms, nodes as u128 * 1000 / ms);
        })
        .expect("failed to start bench thread")
        .join()
        .ok();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("makebook") => { book::makebook_cli(&args[1..]); return; }
        // `rookchess sprt --base <old engine> --openings <file> ...` plays a match and runs an SPRT.
        Some("sprt") => { std::process::exit(sprt::run(&args[1..])); }
        Some("train") => { train::train(&args[1..]); return; }
        Some("trainrke5") => { train_rke5::train(&args[1..]); return; }
        Some("evalnet") => { train::evalnet(&args[1..]); return; }
        // `rke5feats <fenfile>`: sorted feature lists per FEN, for cross-checking
        // the Python feature extractor against src/rke5.rs.
        Some("rke5feats") => {
            use std::io::Write;
            use std::str::FromStr;
            let path = args.get(1).cloned().unwrap_or_else(|| "-".to_string());
            let mut out = std::io::BufWriter::new(std::io::stdout());
            let emit = |out: &mut std::io::BufWriter<std::io::Stdout>, fen: &str| {
                let Ok(b) = chess::Board::from_str(fen) else { return };
                let (w, bk, bucket, sw) = rke5::debug_features(&b);
                let _ = write!(out, "{} {} {} ", bucket, if sw { 1 } else { 0 }, w.len());
                for x in w { let _ = write!(out, "{x} "); }
                let _ = write!(out, "{} ", bk.len());
                for x in bk { let _ = write!(out, "{x} "); }
                let _ = writeln!(out);
            };
            if path == "-" {
                use std::io::BufRead;
                let stdin = std::io::stdin();
                let lock = stdin.lock();
                for line in lock.lines() {
                    let Ok(line) = line else { break };
                    let fen = line.trim();
                    if fen.is_empty() { continue; }
                    let _ = emit(&mut out, fen);
                }
            } else {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                for line in text.lines() {
                    let fen = line.trim();
                    if fen.is_empty() { continue; }
                    let _ = emit(&mut out, fen);
                }
            }
            let _ = out.flush();
            return;
        }
        // `rke5eval <net> <fenfile>`: raw white-POV evals of an RKE5 net, one
        // per line, for trainer/float cross-checks (no search, no taper).
        Some("rke5eval") => {
            use std::io::Write;
            let net_path = args.get(1).cloned().unwrap_or_else(|| "nnue.bin".to_string());
            let fen_path = args.get(2).cloned().unwrap_or_else(|| "-".to_string());
            let net = rke5::Network::load(&std::path::PathBuf::from(&net_path))
                .unwrap_or_else(|e| { eprintln!("rke5eval: cannot load {net_path}: {e}"); std::process::exit(1) });
            if fen_path == "-" {
                use std::io::{BufRead, Write as _};
                let stdin = std::io::stdin();
                let mut lock = stdin.lock();
                let mut line = String::new();
                loop {
                    line.clear();
                    if lock.read_line(&mut line).unwrap_or(0) == 0 { break; }
                    let fen = line.trim();
                    if fen.is_empty() { continue; }
                    let Ok(b) = chess::Board::from_str(fen) else { continue };
                    let acc = net.refresh(&b);
                    let cp = net.cp_white(&acc, b.side_to_move(), rke5::out_bucket(&b));
                    let _ = writeln!(std::io::stdout(), "{cp}");
                }
            } else {
                match rke5::eval_white_fens(&net, &std::path::PathBuf::from(&fen_path)) {
                    Ok(v) => {
                        let mut out = std::io::BufWriter::new(std::io::stdout());
                        for cp in v { let _ = writeln!(out, "{cp}"); }
                    }
                    Err(e) => { eprintln!("rke5eval: {e}"); std::process::exit(1); }
                }
            }
            return;
        }
        // `rookchess perft <depth> [fen]`
        Some("perft") => {
            let depth = args.get(1).and_then(|x| x.parse().ok()).unwrap_or(4);
            let fen = if args.len() > 2 { args[2..].join(" ") } else { "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string() };
            let Ok(b) = Board::from_str(&fen) else { eprintln!("perft: bad FEN"); return };
            if depth == 0 { println!("perft depth 0: nodes 1"); }
            else { perft_detail(&b, depth); }
            return;
        }
        // `rookchess tbtest <syzygy folder> [positions]` and `rookchess tbbench <folder> [depth]`
        Some(cmd @ ("tbtest" | "tbbench")) => {
            let Some(path) = args.get(1) else { eprintln!("usage: rookchess {cmd} <syzygy folder> [n]"); return };
            match tb::set_path(path) { Ok(m) => println!("{m}"), Err(e) => { println!("Syzygy: could not load tables ({e})"); return } }
            if cmd == "tbtest" {
                let n = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(300);
                std::process::exit(if tb::selftest(n) { 0 } else { 1 });
            }
            let depth = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(14);
            tb_bench(&Arc::new(Mutex::new(Searcher::new(Arc::new(AtomicBool::new(false))))), depth);
            return;
        }
        _ => {}
    }

    let stop = Arc::new(AtomicBool::new(false));
    let searcher = Arc::new(Mutex::new(Searcher::new(stop.clone())));
    let mut game = startpos();
    let mut overhead: u64 = 100;
    let mut ponder_opt = false;
    // Shown with the first `go`, not at setoption: GUIs and lichess-bot warn about output there.
    let mut tb_note: Option<String> = tb::auto_load();
    // Same for the opening book (book.bin / book.pgn / books/ next to the executable).
    let mut book_note: Option<String> = book::auto_load();
    let ctl = searcher.lock().unwrap().ctl.clone();

    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                let nnue_on = nnue::loaded().is_some();
                println!("id name {}", if nnue_on { "RookChess-RKNUE9" } else { "RookChess-RKNUE9-hce" });
                println!("id author RookChess");
                println!("info string {}", if nnue_on { "eval nnue" } else { "eval classical" });
                println!("option name Hash type spin default 128 min 1 max 8192");
                println!("option name Threads type spin default 4 min 1 max 64");
                println!("option name Move Overhead type spin default 100 min 0 max 5000");
                println!("option name Ponder type check default false");
                println!("option name SyzygyPath type string default <empty>");
                println!("option name OwnBook type check default true");
                println!("option name BookFile type string default <empty>");
                println!("option name BookDepth type spin default 20 min 0 max 200");
                println!("option name BookMinWeight type spin default 1 min 0 max 65535");
                println!("option name BookBestMove type check default false");
                println!("option name BookPgnPlies type spin default 24 min 1 max 200");
                println!("option name Params type string default <empty>");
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
                        if name == "syzygypath" {
                            let path = t[vi + 1..].join(" ");
                            tb_note = Some(match tb::set_path(&path) {
                                Ok(msg) => msg,
                                Err(e) => format!("Syzygy: could not load tables ({e})"),
                            });
                        }
                        if name == "ponder" {
                            ponder_opt = t.get(vi + 1).map_or(false, |v| v.eq_ignore_ascii_case("true"));
                        }
                        // Opening book: BookFile takes one or more .bin/.pgn files or folders.
                        let flag = t.get(vi + 1).map_or(false, |v| v.eq_ignore_ascii_case("true"));
                        if name == "params" {
                            // SPSA knobs: "name=value,name=value". Unknown names are ignored.
                            for item in t[vi + 1..].join(" ").split(',') {
                                if let Some((k, v)) = item.split_once('=') {
                                    if let Ok(v) = v.trim().parse::<f64>() {
                                        search::params::set(k.trim(), v);
                                    }
                                }
                            }
                        }
                        match name.as_str() {
                            "bookfile" => {
                                let path = t[vi + 1..].join(" ");
                                book_note = Some(match book::set_path(&path) {
                                    Ok(msg) => msg,
                                    Err(e) => format!("Book: could not load ({e})"),
                                });
                            }
                            "ownbook" => book::set_enabled(flag),
                            "bookbestmove" => book::set_best_only(flag),
                            "bookdepth" => if let Some(n) = val { book::set_max_ply(n) },
                            "bookminweight" => if let Some(n) = val { book::set_min_weight(n) },
                            "bookpgnplies" => if let Some(n) = val {
                                if let Some(msg) = book::set_pgn_plies(n) { book_note = Some(msg); }
                            },
                            _ => {}
                        }
                        match (name.as_str(), val) {
                            ("hash", Some(mb)) => searcher.lock().unwrap().resize_tt(mb.min(8192)),
                            ("threads", Some(n)) => searcher.lock().unwrap().set_threads(n),
                            ("move overhead", Some(ms)) => overhead = ms.min(5000) as u64,
                            _ => {}
                        }
                    }
                }
            }
            Some("params") => {
                for name in search::params::names() {
                    if let Some(v) = search::params::get(name) {
                        println!("info string param {name} {v}");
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
                let (depth, soft, hard, nodes_limit) = parse_go(&t[1..], white, overhead);
                if let Some(n) = tb_note.take() { println!("info string {n}"); }
                if let Some(n) = book_note.take() { println!("info string {n}"); }
                // Opening book: answer instantly, skipping the search (not for analysis/ponder).
                let book_ply = game.hist.len() - 1;
                if !t.contains(&"ponder") && !t.contains(&"infinite") && !t.contains(&"depth")
                    && book_ply < book::max_ply()
                {
                    if let Some(m) = book::probe(&game.pos.b) {
                        println!("info string book move {m}");
                        println!("bestmove {m}");
                        continue;
                    }
                }
                println!("info string v9 search soft {:?} hard {:?} max depth {}", soft, hard, depth);
                let (pos, hist) = (game.pos, game.hist.clone());
                let s = searcher.clone();
                let ponder = t.contains(&"ponder");
                ctl.hit_ns.store(0, Ordering::SeqCst);
                ctl.nodes_limit.store(nodes_limit, Ordering::SeqCst);
                ctl.soft_ms.store(if ponder { soft.map_or(0, |d| d.as_millis() as u64) } else { 0 }, Ordering::SeqCst);
                // A ponderhit can land mid-iteration; cap that overrun at one normal slice (the ponder time was free).
                let cap = match (soft, hard) { (Some(s), Some(h)) => h.min(s), (_, h) => h.unwrap_or_default() };
                ctl.hard_ms.store(if ponder { cap.as_millis() as u64 } else { 0 }, Ordering::SeqCst);
                ctl.pondering.store(ponder, Ordering::SeqCst);
                let (soft, hard) = if ponder { (None, None) } else { (soft, hard) };
                let (ctl2, stop2) = (ctl.clone(), stop.clone());
                stop.store(false, Ordering::Relaxed);
                // Big stack: the search is recursive.
                thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn(move || {
                        let mut s = s.lock().unwrap();
                        let (_, mv) = s.search(pos.b, pos.hm, &hist, depth, soft, hard);
                        // While pondering, UCI forbids answering until `ponderhit` or `stop`.
                        while ctl2.pondering.load(Ordering::SeqCst) && !stop2.load(Ordering::Relaxed) {
                            thread::sleep(Duration::from_millis(1));
                        }
                        let pm = if ponder_opt { mv.and_then(|m| s.ponder_move(&pos.b, m)) } else { None };
                        match (mv, pm) {
                            (Some(m), Some(p)) => println!("bestmove {m} ponder {p}"),
                            (Some(m), None) => println!("bestmove {m}"),
                            _ => println!("bestmove 0000"),
                        }
                    })
                    .expect("failed to start search thread");
            }
            Some("bench") => {
                let depth = t.get(1).and_then(|d| d.parse().ok()).unwrap_or(8);
                run_bench(&searcher, depth);
            }
            Some("perft") => {
                let depth = t.get(1).and_then(|d| d.parse().ok()).unwrap_or(4);
                if depth == 0 { println!("perft depth 0: nodes 1"); }
                else { perft_detail(&game.pos.b, depth); }
            }
            Some("tbtest") => { tb::selftest(t.get(1).and_then(|v| v.parse().ok()).unwrap_or(300)); }
            Some("tbbench") => tb_bench(&searcher, t.get(1).and_then(|v| v.parse().ok()).unwrap_or(14)),
            Some("tbinfo") => println!("info string Syzygy: {}", if tb::max_pieces() > 0 { format!("loaded, up to {} pieces", tb::max_pieces()) } else { "not loaded".into() }),
            Some("ponderhit") => {
                ctl.hit_ns.store(search::now_ns(), Ordering::SeqCst);
                ctl.pondering.store(false, Ordering::SeqCst);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn p(fen: &str, d: u32) -> u64 {
        perft(&Board::from_str(fen).unwrap(), d)
    }

    #[test]
    fn perft_startpos() {
        let f = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        assert_eq!(p(f, 1), 20);
        assert_eq!(p(f, 2), 400);
        assert_eq!(p(f, 3), 8_902);
        assert_eq!(p(f, 4), 197_281);
    }

    #[test]
    fn perft_kiwipete() {
        let f = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        assert_eq!(p(f, 1), 48);
        assert_eq!(p(f, 2), 2_039);
        assert_eq!(p(f, 3), 97_862);
    }

    #[test]
    fn perft_classic_suite() {
        // Positions 3-6 of the standard perft suite.
        let p3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
        assert_eq!((p(p3, 1), p(p3, 2), p(p3, 3), p(p3, 4)), (14, 191, 2_812, 43_238));
        let p4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
        assert_eq!((p(p4, 1), p(p4, 2), p(p4, 3)), (6, 264, 9_467));
        let p5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
        assert_eq!((p(p5, 1), p(p5, 2), p(p5, 3)), (44, 1_486, 62_379));
        let p6 = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
        assert_eq!((p(p6, 1), p(p6, 2), p(p6, 3)), (46, 2_079, 89_890));
    }
}
