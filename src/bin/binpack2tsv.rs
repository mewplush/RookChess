// binpack2tsv: Stockfish .binpack -> rookchess training TSV (fen <TAB> cp_white <TAB> result_white).
// Put this file in src/bin/ and add  sfbinpack = "0.6.5"  under [dependencies] in Cargo.toml.
// Run: cargo run --release --bin binpack2tsv -- in.binpack positions.tsv --keep 0.01
//
// Keeps quiet positions only (not in check, best move not a capture or promotion), converts the
// score and the result from the side to move's view to White's view, and rewrites the move
// counters from the game ply so the trainer can find game boundaries (rows stay in game order).
use chess::{Board, ChessMove, Color, Piece};
use sfbinpack::CompressedTrainingDataEntryReader;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::str::FromStr;

fn die(m: &str) -> ! {
    eprintln!("binpack2tsv: {m}\nusage: binpack2tsv <in.binpack> <out.tsv> [--keep 0.01] [--max-rows 0] [--max-cp 1500] [--min-ply 8]");
    std::process::exit(1)
}

fn val<T: std::str::FromStr>(a: &[String], i: &mut usize, name: &str) -> T {
    *i += 1;
    a.get(*i).and_then(|v| v.parse().ok()).unwrap_or_else(|| die(&format!("{name} needs a valid value")))
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut inp, mut out) = (None::<String>, None::<String>);
    let (mut keep, mut max_rows, mut max_cp, mut min_ply) = (0.01f64, 0u64, 1500i32, 8u32);
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--keep" => keep = val(&a, &mut i, "--keep"),
            "--max-rows" => max_rows = val(&a, &mut i, "--max-rows"),
            "--max-cp" => max_cp = val(&a, &mut i, "--max-cp"),
            "--min-ply" => min_ply = val(&a, &mut i, "--min-ply"),
            s if s.starts_with("--") => die(&format!("unknown option {s}")),
            s if inp.is_none() => inp = Some(s.to_string()),
            s if out.is_none() => out = Some(s.to_string()),
            _ => die("too many arguments"),
        }
        i += 1;
    }
    let (Some(inp), Some(out)) = (inp, out) else { die("need an input and an output file") };

    let file = File::open(&inp).unwrap_or_else(|e| die(&format!("cannot open {inp}: {e}")));
    let mut reader = CompressedTrainingDataEntryReader::new(file).unwrap_or_else(|_| die("not a readable .binpack (did you unzip the .zst first?)"));
    let mut w = BufWriter::new(File::create(&out).unwrap_or_else(|e| die(&format!("cannot create {out}: {e}"))));

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let (mut seen, mut wrote) = (0u64, 0u64);
    while reader.has_next() {
        let e = reader.next();
        seen += 1;
        if seen % 20_000_000 == 0 {
            eprintln!("read {seen}  wrote {wrote}");
        }
        if (e.ply as u32) < min_ply || (e.score as i32).abs() > max_cp {
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if ((rng >> 11) as f64 / (1u64 << 53) as f64) >= keep {
            continue;
        }
        let fen = e.pos.fen().unwrap();
        let Ok(board) = Board::from_str(&fen) else { continue };
        if board.checkers().popcnt() > 0 {
            continue;
        }
        let Ok(mv) = ChessMove::from_str(&e.mv.as_uci()) else { continue };
        let (src, dest) = (mv.get_source(), mv.get_dest());
        let en_passant = board.piece_on(src) == Some(Piece::Pawn) && src.get_file() != dest.get_file() && board.piece_on(dest).is_none();
        if mv.get_promotion().is_some() || board.color_on(dest) == Some(!board.side_to_move()) || en_passant {
            continue;
        }
        let white = board.side_to_move() == Color::White;
        let cp = if white { e.score as i32 } else { -(e.score as i32) };
        let res = if white { e.result as i32 } else { -(e.result as i32) };
        let res = match res { 1 => "1.0", -1 => "0.0", _ => "0.5" };
        let fen4: Vec<&str> = fen.split(' ').take(4).collect();
        let _ = writeln!(w, "{} 0 {}\t{}\t{}", fen4.join(" "), e.ply as u32 / 2 + 1, cp, res);
        wrote += 1;
        if max_rows != 0 && wrote >= max_rows {
            break;
        }
    }
    let _ = w.flush();
    eprintln!("done. read {seen} positions, wrote {wrote} rows to {out}");
}