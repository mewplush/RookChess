// binpack2tsv: Stockfish .binpack -> rookchess training TSV (fen <TAB> cp_white <TAB> result_white).
//
// Keeps quiet positions only (not in check, best move not a capture or promotion), converts the
// score and the result from the side to move's view to White's view, and rewrites the move
// counters from the game ply so the trainer can find game boundaries (rows stay in game order).
// Parallel: reader thread streams raw chunks, N workers parse/filter/format, one writer emits
// in chunk order. Single-threaded decompression measured ~100k pos/s; 4 workers ~350-400k.
use sfbinpack::chess::color::Color as SfColor;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::{parse_chunk, read_chunk_into, TrainingDataEntry};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Instant;

fn die(m: &str) -> ! {
    eprintln!("binpack2tsv: {m}\nusage: binpack2tsv <in.binpack> <out.tsv> [--keep 0.01] [--max-rows 0] [--max-cp 1500] [--min-ply 8] [--threads 4] [--buffer 33554432]");
    std::process::exit(1)
}

fn val<T: std::str::FromStr>(a: &[String], i: &mut usize, name: &str) -> T {
    *i += 1;
    a.get(*i).and_then(|v| v.parse().ok()).unwrap_or_else(|| die(&format!("{name} needs a valid value")))
}

struct Cfg {
    keep: f64,
    max_cp: i32,
    min_ply: u32,
}

fn format_chunk(entries: Vec<TrainingDataEntry>, cfg: &Cfg, seed: u64) -> String {
    let mut rng = seed;
    let mut out = String::with_capacity(entries.len() / 8);
    for e in &entries {
        if (e.ply as u32) < cfg.min_ply || (e.score as i32).abs() > cfg.max_cp {
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if ((rng >> 11) as f64 / (1u64 << 53) as f64) >= cfg.keep {
            continue;
        }
        let pos = &e.pos;
        let stm = pos.side_to_move();
        let opp = match stm {
            SfColor::White => SfColor::Black,
            SfColor::Black => SfColor::White,
        };
        if pos.is_attacked(pos.king_sq(stm), opp) {
            continue;
        }
        if e.mv.mtype() != MoveType::Normal || pos.occupied().is_set(e.mv.to().index()) {
            continue;
        }
        let Ok(fen) = pos.fen() else { continue };
        let white = stm == SfColor::White;
        let cp = if white { e.score as i32 } else { -(e.score as i32) };
        let res_i = if white { e.result } else { -e.result };
        let res = match res_i { 1 => "1.0", -1 => "0.0", _ => "0.5" };
        let mut it = fen.split(' ');
        let placement = it.next().unwrap_or("");
        let castling = it.nth(1).unwrap_or("-");
        let ep = it.next().unwrap_or("-");
        let _ = write!(
            out,
            "{placement} {} {castling} {ep} 0 {}\t{cp}\t{res}\n",
            if white { "w" } else { "b" },
            e.ply as u32 / 2 + 1
        );
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut inp, mut out) = (None::<String>, None::<String>);
    let (mut keep, mut max_rows, mut max_cp, mut min_ply, mut threads, mut buf_sz) =
        (0.01f64, 0u64, 1500i32, 8u32, 4usize, 32usize << 20);
    let chunk_bytes = std::env::var("BINPACK_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--keep" => keep = val(&a, &mut i, "--keep"),
            "--max-rows" => max_rows = val(&a, &mut i, "--max-rows"),
            "--max-cp" => max_cp = val(&a, &mut i, "--max-cp"),
            "--min-ply" => min_ply = val(&a, &mut i, "--min-ply"),
            "--threads" => threads = val(&a, &mut i, "--threads"),
            "--buffer" => buf_sz = val(&a, &mut i, "--buffer"),
            s if s.starts_with("--") => die(&format!("unknown option {s}")),
            s if inp.is_none() => inp = Some(s.to_string()),
            s if out.is_none() => out = Some(s.to_string()),
            _ => die("too many arguments"),
        }
        i += 1;
    }
    let (Some(inp), Some(out)) = (inp, out) else { die("need an input and an output file") };
    threads = threads.max(1);
    let cfg = std::sync::Arc::new(Cfg { keep, max_cp, min_ply });

    // Per-worker input channels (reader round-robins): no contended lock on
    // the hot path. Deep output queue so an out-of-order straggler chunk
    // cannot stall the pool.
    let mut raw_txs = Vec::new();
    let mut raw_rxs = Vec::new();
    for _ in 0..threads {
        let (tx, rx) = mpsc::sync_channel::<(u64, Vec<u8>)>(64);
        raw_txs.push(tx);
        raw_rxs.push(rx);
    }
    let (out_tx, out_rx) = mpsc::sync_channel::<(u64, String)>(threads * 64);
    let t0 = Instant::now();

    // Reader thread: stream raw chunks with seq numbers, round-robin.
    // A read error must NOT exit the process here: workers may still hold
    // queued chunks that the writer has not emitted yet, and process::exit
    // would silently discard them. Record the error position and stop;
    // main decides completeness from how many bytes follow the bad chunk.
    let read_failed = std::sync::Arc::new(AtomicBool::new(false));
    let read_fail_pos = std::sync::Arc::new(AtomicU64::new(0));
    let input_len = std::fs::metadata(&inp).map(|m| m.len()).unwrap_or(0);
    let reader_failed = read_failed.clone();
    let reader_fail_pos = read_fail_pos.clone();
    let reader_handle = std::thread::spawn(move || {
        let mut file = File::open(&inp).unwrap_or_else(|e| die(&format!("cannot open {inp}: {e}")));
        let mut buf: Vec<u8> = Vec::new();
        let mut seq = 0u64;
        loop {
            buf.clear();
            let chunk_start = file.stream_position().unwrap_or(0);
            match read_chunk_into(&mut file, &mut buf) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    eprintln!("binpack2tsv: read error at chunk {seq} offset {chunk_start}: {e}");
                    reader_fail_pos.store(chunk_start, Ordering::SeqCst);
                    reader_failed.store(true, Ordering::SeqCst);
                    break;
                }
            }
            let tx = &raw_txs[(seq as usize) % raw_txs.len()];
            if tx.send((seq, std::mem::take(&mut buf))).is_err() {
                break;
            }
            seq += 1;
        }
        let _ = file.seek(SeekFrom::Start(0));
    });

    // Workers: each owns one input channel.
    let mut workers = Vec::new();
    for rx in raw_rxs {
        let tx = out_tx.clone();
        let cfg = cfg.clone();
        workers.push(std::thread::spawn(move || {
            while let Ok((seq, bytes)) = rx.recv() {
                let entries = parse_chunk(&bytes);
                let text = format_chunk(entries, &cfg, 0x9E37_79B9_7F4A_7C15u64 ^ (seq.wrapping_mul(0x2545F4914F6CDD1D)));
                if tx.send((seq, text)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(out_tx);

    // Writer: emit in order, stop at max_rows.
    // Output "-" streams TSV rows to stdout (binary-safe pipe target, e.g. a
    // compressor); progress/done messages go to stderr and stay out of the pipe.
    let mut w: BufWriter<Box<dyn Write + Send>> = BufWriter::with_capacity(buf_sz, if out == "-" {
        Box::new(std::io::stdout())
    } else {
        Box::new(File::create(&out).unwrap_or_else(|e| die(&format!("cannot create {out}: {e}"))))
    });
    let mut pending: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut next_seq = 0u64;
    let mut wrote = 0u64;
    let mut done = false;
    let mut next_report = 2_000_000u64;
    while let Ok((seq, text)) = out_rx.recv() {
        pending.insert(seq, text);
        while let Some(text) = pending.remove(&next_seq) {
            next_seq += 1;
            if max_rows != 0 {
                let room = max_rows - wrote;
                let mut count = 0usize;
                let mut cut = text.len();
                for (idx, ch) in text.char_indices() {
                    if ch == '\n' {
                        count += 1;
                        if count as u64 >= room {
                            cut = idx + 1;
                            break;
                        }
                    }
                }
                let _ = w.write_all(text[..cut].as_bytes());
                wrote += (count as u64).min(room);
                if wrote >= max_rows {
                    done = true;
                    break;
                }
            } else {
                wrote += text.matches('\n').count() as u64;
                let _ = w.write_all(text.as_bytes());
            }
            if wrote % 5_000_000 < 7_000_000 && wrote > 0 {
                // sparse progress (checked on chunk boundaries)
            }
        }
        if done {
            break;
        }
        if wrote >= next_report {
            eprintln!("wrote {wrote}  {:.0}/s", wrote as f64 / t0.elapsed().as_secs_f64());
            next_report += 2_000_000;
        }
    }
    let _ = w.flush();
    if done {
        // Early max_rows exit: workers/reader may be blocked on full
        // channels whose receivers are still alive in this scope. Shut
        // the process down explicitly instead of joining a deadlock;
        // the output file is already flushed and complete.
        eprintln!("done. wrote {wrote} rows to {out} in {:.1}s ({:.0} rows/s); early exit (max-rows)", t0.elapsed().as_secs_f64(), wrote as f64 / t0.elapsed().as_secs_f64());
        std::process::exit(0);
    }
    for h in workers {
        let _ = h.join();
    }
    let _ = reader_handle.join();
    drop(w);
    if read_failed.load(Ordering::SeqCst) {
        let fail_pos = read_fail_pos.load(Ordering::SeqCst);
        let trailing = input_len.saturating_sub(fail_pos);
        // Trailing junk shorter than one chunk header (or a lone bad header
        // with nothing after it) sits after the last real chunk: every real
        // chunk has been queued, drained and written above, so the output
        // is complete. Anything longer means real data follows a corrupt
        // chunk boundary and the TSV is truncated - exit 2 so callers keep
        // the binpack and do not trust this output.
        if trailing <= 8 {
            eprintln!("done. wrote {wrote} rows to {out} in {:.1}s ({:.0} rows/s); warning: {trailing} trailing byte(s) after last chunk ignored", t0.elapsed().as_secs_f64(), wrote as f64 / t0.elapsed().as_secs_f64());
            return;
        }
        eprintln!("INCOMPLETE. wrote {wrote} rows to {out} in {:.1}s ({:.0} rows/s); read error at offset {fail_pos}, {trailing} bytes unread", t0.elapsed().as_secs_f64(), wrote as f64 / t0.elapsed().as_secs_f64());
        std::process::exit(2);
    }
    eprintln!("done. wrote {wrote} rows to {out} in {:.1}s ({:.0} rows/s)", t0.elapsed().as_secs_f64(), wrote as f64 / t0.elapsed().as_secs_f64());
}
