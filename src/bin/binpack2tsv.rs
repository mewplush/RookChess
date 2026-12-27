// binpack2tsv: Stockfish .binpack -> rookchess training TSV (fen <TAB> cp_white <TAB> result_white).
//
// Keeps quiet positions only (not in check, best move not a capture or promotion), converts the
// score and the result from the side to move's view to White's view, and rewrites the move
// counters from the game ply so the trainer can find game boundaries (rows stay in game order).
// Works directly on binpack entries (no FEN string formatting / re-parsing): ~100x faster than
// the string round-trip version.
use chess::{Color as ChColor};
use sfbinpack::chess::color::Color as SfColor;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::CompressedTrainingDataEntryReader;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};

fn die(m: &str) -> ! {
    eprintln!("binpack2tsv: {m}\nusage: binpack2tsv <in.binpack> <out.tsv> [--keep 0.01] [--max-rows 0] [--max-cp 1500] [--min-ply 8] [--buffer 33554432]");
    std::process::exit(1)
}

fn val<T: std::str::FromStr>(a: &[String], i: &mut usize, name: &str) -> T {
    *i += 1;
    a.get(*i).and_then(|v| v.parse().ok()).unwrap_or_else(|| die(&format!("{name} needs a valid value")))
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut inp, mut out) = (None::<String>, None::<String>);
    let (mut keep, mut max_rows, mut max_cp, mut min_ply, mut buf_sz) =
        (0.01f64, 0u64, 1500i32, 8u32, 32usize << 20);
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--keep" => keep = val(&a, &mut i, "--keep"),
            "--max-rows" => max_rows = val(&a, &mut i, "--max-rows"),
            "--max-cp" => max_cp = val(&a, &mut i, "--max-cp"),
            "--min-ply" => min_ply = val(&a, &mut i, "--min-ply"),
            "--buffer" => buf_sz = val(&a, &mut i, "--buffer"),
            s if s.starts_with("--") => die(&format!("unknown option {s}")),
            s if inp.is_none() => inp = Some(s.to_string()),
            s if out.is_none() => out = Some(s.to_string()),
            _ => die("too many arguments"),
        }
        i += 1;
    }
    let (Some(inp), Some(out)) = (inp, out) else { die("need an input and an output file") };

    let file = File::open(&inp).unwrap_or_else(|e| die(&format!("cannot open {inp}: {e}")));
    let mut reader = CompressedTrainingDataEntryReader::new(file)
        .unwrap_or_else(|_| die("not a readable .binpack (did you unzip the .zst first?)"));
    let mut w = BufWriter::with_capacity(buf_sz, File::create(&out).unwrap_or_else(|e| die(&format!("cannot create {out}: {e}"))));

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let (mut seen, mut wrote) = (0u64, 0u64);
    let t0 = std::time::Instant::now();
    let mut line = String::with_capacity(128);

    while reader.has_next() {
        let e = reader.next();
        seen += 1;
        if seen % 20_000_000 == 0 {
            eprintln!("read {seen}  wrote {wrote}  {:.0}/s", seen as f64 / t0.elapsed().as_secs_f64());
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
        // Quiet-position filters on the native entry: not in check, best
        // move is a quiet non-promotion move.
        let pos = &e.pos;
        let stm = pos.side_to_move();
        let opp = match stm { SfColor::White => SfColor::Black, SfColor::Black => SfColor::White };
        if pos.is_attacked(pos.king_sq(stm), opp) {
            continue;
        }
        // Quiet filter: normal moves only, and destination unoccupied
        // (no capture). Castle-to-rook encoding lands on own rook, so it
        // is excluded by the occupancy test too.
        if e.mv.mtype() != MoveType::Normal || pos.occupied().is_set(e.mv.to().index()) {
            continue;
        }
        let fen = match pos.fen() {
            Ok(f) => f,
            Err(_) => continue,
        };
        let white = stm == SfColor::White;
        let cp = if white { e.score as i32 } else { -(e.score as i32) };
        let res_i = if white { e.result } else { -e.result };
        let res = match res_i { 1 => "1.0", -1 => "0.0", _ => "0.5" };
        line.clear();
        // First 4 FEN fields (placement, stm, castling, ep), then rewrite
        // halfmove=0 and fullmove from ply so game boundaries are exact.
        let mut fields = fen.split(' ');
        let placement = fields.next().unwrap_or("");
        let _ = write!(line, "{placement} {} {} {} 0 {}\t{cp}\t{res}\n",
            if white { "w" } else { "b" },
            fields.nth(1).unwrap_or("-"),
            fields.next().unwrap_or("-"),
            e.ply as u32 / 2 + 1);
        let _ = w.write_all(line.as_bytes());
        wrote += 1;
        if max_rows != 0 && wrote >= max_rows {
            break;
        }
    }
    let _ = w.flush();
    eprintln!("done. read {seen} positions, wrote {wrote} rows to {out} in {:.1}s", t0.elapsed().as_secs_f64());
}

#[allow(dead_code)]
fn _unused(_: ChColor) {}
