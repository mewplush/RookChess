//! Opening books: Polyglot (`.bin`) and PGN files, probed before the search starts.
//!
//! * `.bin`  -> standard Polyglot book (16-byte big-endian entries, sorted by key).
//! * `.pgn`  -> converted to an in-memory book on load: every move played in the first
//!              `BookPgnPlies` plies of every game counts as one "vote" for that move.
//! * Several files (separated like PATH) or a folder can be given; they are merged.
//!
//! With no book loaded `probe` returns `None` after one lock read, so the search pays nothing.
//! Offline conversion: `rookchess makebook <out.bin> <in.pgn|in.bin>... [--plies N] [--min N]`.

use chess::{Board, ChessMove, File, MoveGen, Piece, Rank, Square};
use shakmaty::san::San;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{fen::Fen, CastlingMode, Chess, EnPassantMode, Move, Position, Role};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

#[derive(Clone, Copy)]
struct Entry { key: u64, mv: u16, weight: u32 }

type Votes = HashMap<(u64, u16), u32>;

static BOOK: RwLock<Vec<Entry>> = RwLock::new(Vec::new());
static PATH: Mutex<String> = Mutex::new(String::new());
static ENABLED: AtomicBool = AtomicBool::new(true);
static BEST_ONLY: AtomicBool = AtomicBool::new(false);
static MAX_PLY: AtomicUsize = AtomicUsize::new(20);
static PGN_PLIES: AtomicUsize = AtomicUsize::new(24);
static MIN_WEIGHT: AtomicU32 = AtomicU32::new(1);
static RNG: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------- options

/// `OwnBook`: use the book at all.
pub fn set_enabled(on: bool) { ENABLED.store(on, Ordering::Relaxed); }
/// `BookBestMove`: always play the highest-weight move instead of a weighted-random one.
pub fn set_best_only(on: bool) { BEST_ONLY.store(on, Ordering::Relaxed); }
/// `BookDepth`: the book is only used while fewer than this many plies have been played.
pub fn set_max_ply(n: usize) { MAX_PLY.store(n, Ordering::Relaxed); }
pub fn max_ply() -> usize { MAX_PLY.load(Ordering::Relaxed) }
/// `BookMinWeight`: ignore book moves lighter than this (Polyglot weight / PGN game count).
pub fn set_min_weight(n: usize) { MIN_WEIGHT.store(n.min(u32::MAX as usize) as u32, Ordering::Relaxed); }
/// `BookPgnPlies`: how many plies of each PGN game go into the book. Reloads the current book.
pub fn set_pgn_plies(n: usize) -> Option<String> {
    PGN_PLIES.store(n.max(1), Ordering::Relaxed);
    let path = PATH.lock().unwrap().clone();
    if path.is_empty() { return None; }
    Some(match set_path(&path) { Ok(m) => m, Err(e) => format!("Book: could not reload ({e})") })
}
/// Number of (position, move) pairs in the loaded book.
pub fn size() -> usize { BOOK.read().map_or(0, |b| b.len()) }

// ---------------------------------------------------------------- hashing / move coding

fn key_of(pos: &Chess) -> u64 {
    let h: Zobrist64 = pos.zobrist_hash(EnPassantMode::PseudoLegal);
    u64::from(h)
}

fn key_of_board(b: &Board) -> Option<u64> {
    let fen: Fen = b.to_string().parse().ok()?;
    let pos: Chess = fen.into_position(CastlingMode::Standard).ok()?;
    Some(key_of(&pos))
}

/// Polyglot move: bits 0-5 to-square, 6-11 from-square, 12-14 promotion; castling = king takes own rook.
fn encode(m: &Move) -> Option<u16> {
    let (from, to, promo) = match m {
        Move::Castle { king, rook } => (*king, *rook, 0u16),
        Move::EnPassant { from, to } => (*from, *to, 0u16),
        Move::Normal { from, to, promotion, .. } => (*from, *to, match promotion {
            Some(Role::Knight) => 1u16,
            Some(Role::Bishop) => 2,
            Some(Role::Rook) => 3,
            Some(Role::Queen) => 4,
            _ => 0,
        }),
        _ => return None,
    };
    Some((to as u16) | ((from as u16) << 6) | (promo << 12))
}

fn decode(board: &Board, mv: u16) -> Option<ChessMove> {
    let sq = |i: u16| Square::make_square(Rank::from_index(((i >> 3) & 7) as usize), File::from_index((i & 7) as usize));
    let from = sq((mv >> 6) & 63);
    let mut to = sq(mv & 63);
    let promo = match (mv >> 12) & 7 {
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        4 => Some(Piece::Queen),
        _ => None,
    };
    // Polyglot writes castling as "king takes rook"; the engine uses king-moves-two.
    if board.piece_on(from) == Some(Piece::King) {
        if from == Square::E1 && to == Square::H1 { to = Square::G1; }
        else if from == Square::E1 && to == Square::A1 { to = Square::C1; }
        else if from == Square::E8 && to == Square::H8 { to = Square::G8; }
        else if from == Square::E8 && to == Square::A8 { to = Square::C8; }
    }
    let m = ChessMove::new(from, to, promo);
    if MoveGen::new_legal(board).any(|x| x == m) { Some(m) } else { None }
}

fn rand() -> u64 {
    let mut x = RNG.load(Ordering::Relaxed);
    if x == 0 {
        x = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64) | 1;
    }
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    RNG.store(x, Ordering::Relaxed);
    x
}

// ---------------------------------------------------------------- probing

/// A book move for this position, or `None` (no book, disabled, or position not in it).
pub fn probe(board: &Board) -> Option<ChessMove> {
    if !ENABLED.load(Ordering::Relaxed) { return None; }
    let book = BOOK.read().ok()?;
    if book.is_empty() { return None; }
    let key = key_of_board(board)?;
    let start = book.partition_point(|e| e.key < key);
    let min_w = MIN_WEIGHT.load(Ordering::Relaxed);
    let mut cands: Vec<(ChessMove, u64)> = Vec::new();
    for e in book[start..].iter().take_while(|e| e.key == key) {
        if e.weight < min_w { continue; }
        if let Some(m) = decode(board, e.mv) { cands.push((m, e.weight as u64)); }
    }
    if cands.is_empty() { return None; }
    if BEST_ONLY.load(Ordering::Relaxed) {
        return cands.iter().max_by_key(|c| c.1).map(|c| c.0);
    }
    let total: u64 = cands.iter().map(|c| c.1).sum();
    let mut r = rand() % total.max(1);
    for (m, w) in &cands {
        if r < *w { return Some(*m); }
        r -= *w;
    }
    cands.last().map(|c| c.0)
}

// ---------------------------------------------------------------- loading

fn is_book_file(p: &Path) -> bool {
    p.is_file() && p.extension().and_then(|e| e.to_str()).map_or(false, |e| {
        e.eq_ignore_ascii_case("bin") || e.eq_ignore_ascii_case("pgn")
    })
}

fn add_bin(p: &Path, votes: &mut Votes) -> Result<(), String> {
    let data = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if data.len() % 16 != 0 {
        return Err(format!("{}: not a Polyglot book (size is not a multiple of 16)", p.display()));
    }
    for c in data.chunks_exact(16) {
        let key = u64::from_be_bytes(c[0..8].try_into().unwrap());
        let mv = u16::from_be_bytes(c[8..10].try_into().unwrap());
        let w = u16::from_be_bytes(c[10..12].try_into().unwrap()) as u32;
        let slot = votes.entry((key, mv)).or_insert(0);
        *slot = slot.saturating_add(w);
    }
    Ok(())
}

/// Removes comments, variations, headers and NAGs, leaving only move text and results.
fn clean_pgn(src: &str) -> String {
    let b = src.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let (mut i, mut depth) = (0usize, 0usize);
    while i < b.len() {
        let c = b[i];
        if depth > 0 {
            if c == b'(' { depth += 1; } else if c == b')' { depth -= 1; }
            i += 1;
            continue;
        }
        match c {
            b'{' => { while i < b.len() && b[i] != b'}' { i += 1; } i += 1; out.push(b' '); }
            b';' | b'[' | b'%' if c != b'%' || i == 0 || b[i - 1] == b'\n' => {
                while i < b.len() && b[i] != b'\n' { i += 1; }
            }
            b'(' => { depth = 1; i += 1; }
            b'$' => { i += 1; while i < b.len() && b[i].is_ascii_digit() { i += 1; } out.push(b' '); }
            _ => { out.push(c); i += 1; }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Adds the first `plies` plies of every game in a PGN file. Returns the number of games read.
fn add_pgn(p: &Path, plies: usize, votes: &mut Votes) -> Result<usize, String> {
    let raw = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let text = clean_pgn(&String::from_utf8_lossy(&raw));
    let (mut pos, mut ply, mut skipping, mut games) = (Chess::default(), 0usize, false, 0usize);
    for tok in text.split_whitespace() {
        if matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
            pos = Chess::default(); ply = 0; skipping = false; games += 1;
            continue;
        }
        if skipping || ply >= plies { continue; }
        let owned: String;
        let mut t: &str = tok;
        if t.starts_with("0-0") { owned = t.replace('0', "O"); t = &owned; }
        if t.as_bytes()[0].is_ascii_digit() {
            match t.rfind('.') { Some(i) => t = &t[i + 1..], None => continue } // "12." / "12...e5"
        }
        let t = t.trim_end_matches(|c| c == '!' || c == '?');
        if t.is_empty() || t == "--" || t == "e.p." { continue; }
        let m = match San::from_ascii(t.as_bytes()).ok().and_then(|s| s.to_move(&pos).ok()) {
            Some(m) => m,
            None => { skipping = true; continue; } // bad/unsupported game: drop the rest of it
        };
        let Some(enc) = encode(&m) else { skipping = true; continue };
        let slot = votes.entry((key_of(&pos), enc)).or_insert(0);
        *slot = slot.saturating_add(1);
        pos.play_unchecked(m);
        ply += 1;
    }
    Ok(games)
}

fn is_pgn(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("pgn"))
}

fn collect(files: &[PathBuf], plies: usize) -> Result<(Votes, usize), String> {
    let (mut votes, mut games) = (Votes::new(), 0usize);
    for f in files {
        if is_pgn(f) { games += add_pgn(f, plies, &mut votes)?; } else { add_bin(f, &mut votes)?; }
    }
    Ok((votes, games))
}

fn sorted(votes: Votes) -> Vec<Entry> {
    let mut v: Vec<Entry> = votes.into_iter().map(|((key, mv), weight)| Entry { key, mv, weight }).collect();
    v.sort_by(|a, b| a.key.cmp(&b.key).then(b.weight.cmp(&a.weight)).then(a.mv.cmp(&b.mv)));
    v
}

fn load_files(files: &[PathBuf]) -> Result<String, String> {
    let (votes, games) = collect(files, PGN_PLIES.load(Ordering::Relaxed))?;
    let book = sorted(votes);
    let msg = format!("Book: {} moves loaded from {} file(s){}", book.len(), files.len(),
                      if games > 0 { format!(" ({games} PGN games)") } else { String::new() });
    *BOOK.write().unwrap() = book;
    *PATH.lock().unwrap() = std::env::join_paths(files).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(msg)
}

/// Loads the book(s) named by `path`: one or more files (separated like PATH) and/or folders
/// holding `.bin`/`.pgn` files, all merged. An empty path (or `<empty>`) unloads.
pub fn set_path(path: &str) -> Result<String, String> {
    let path = path.trim().trim_matches('"');
    if path.is_empty() || path == "<empty>" {
        *BOOK.write().unwrap() = Vec::new();
        PATH.lock().unwrap().clear();
        return Ok("Book: unloaded".into());
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for p in std::env::split_paths(path) {
        if p.as_os_str().is_empty() { continue; }
        if p.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(&p).map_err(|e| format!("{}: {e}", p.display()))?
                .flatten().map(|e| e.path()).filter(|x| is_book_file(x)).collect();
            v.sort();
            files.extend(v);
        } else if p.is_file() {
            files.push(p);
        } else {
            return Err(format!("file not found: {}", p.display()));
        }
    }
    if files.is_empty() { return Err(format!("no .bin/.pgn files in {path}")); }
    load_files(&files)
}

/// Looks next to the executable for `book.bin`, `book.pgn` and every book in a `books` folder.
pub fn auto_load() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut files: Vec<PathBuf> = ["book.bin", "book.pgn"].iter().map(|n| dir.join(n)).filter(|p| p.is_file()).collect();
    if let Ok(rd) = std::fs::read_dir(dir.join("books")) {
        let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| is_book_file(p)).collect();
        v.sort();
        files.extend(v);
    }
    if files.is_empty() { return None; }
    load_files(&files).ok()
}

// ---------------------------------------------------------------- openings for `sprt`

fn move_text(tok: &str) -> Option<String> {
    let mut t = tok.to_string();
    if t.starts_with("0-0") { t = t.replace('0', "O"); }
    if t.as_bytes()[0].is_ascii_digit() {
        match t.rfind('.') {
            Some(i) => { let s = t[i + 1..].to_string(); t = s; }
            None => return None,
        }
    }
    let t = t.trim_end_matches(|c| c == '!' || c == '?').to_string();
    if t.is_empty() || t == "--" || t == "e.p." { None } else { Some(t) }
}

fn push_opening(out: &mut Vec<Vec<ChessMove>>, seen: &mut std::collections::HashSet<String>, line: &mut Vec<ChessMove>) {
    if line.is_empty() { return; }
    let key = line.iter().map(|m| m.to_string()).collect::<Vec<_>>().join(" ");
    if seen.insert(key) { out.push(std::mem::take(line)); } else { line.clear(); }
}

/// The first `plies` plies of every game in a PGN file as legal engine moves (duplicates removed).
/// Used by `rookchess sprt` as an opening set.
pub fn pgn_openings(path: &Path, plies: usize) -> Result<Vec<Vec<ChessMove>>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = clean_pgn(&String::from_utf8_lossy(&raw));
    let mut out: Vec<Vec<ChessMove>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let (mut pos, mut board, mut line, mut skipping) = (Chess::default(), Board::default(), Vec::<ChessMove>::new(), false);
    for tok in text.split_whitespace() {
        if matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
            push_opening(&mut out, &mut seen, &mut line);
            pos = Chess::default(); board = Board::default(); skipping = false;
            continue;
        }
        if skipping || line.len() >= plies { continue; }
        let Some(t) = move_text(tok) else { continue };
        let sm = match San::from_ascii(t.as_bytes()).ok().and_then(|s| s.to_move(&pos).ok()) {
            Some(m) => m,
            None => { skipping = true; continue; }
        };
        let Some(enc) = encode(&sm) else { skipping = true; continue };
        let Some(cm) = decode(&board, enc) else { skipping = true; continue };
        board = board.make_move_new(cm);
        pos.play_unchecked(sm);
        line.push(cm);
    }
    push_opening(&mut out, &mut seen, &mut line);
    Ok(out)
}

// ---------------------------------------------------------------- offline builder

/// Builds a Polyglot `.bin` from PGN (and/or other `.bin`) files.
pub fn make_book(inputs: &[PathBuf], out: &Path, plies: usize, min_games: u32) -> Result<String, String> {
    let (votes, games) = collect(inputs, plies)?;
    let entries: Vec<Entry> = sorted(votes).into_iter().filter(|e| e.weight >= min_games).collect();
    let mut buf: Vec<u8> = Vec::with_capacity(entries.len() * 16);
    for e in &entries {
        buf.extend_from_slice(&e.key.to_be_bytes());
        buf.extend_from_slice(&e.mv.to_be_bytes());
        buf.extend_from_slice(&(e.weight.min(65535) as u16).to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
    }
    let mut f = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    f.write_all(&buf).map_err(|e| e.to_string())?;
    Ok(format!("wrote {} ({} moves, from {} PGN games, first {plies} plies, min {min_games} games per move)",
               out.display(), entries.len(), games))
}

/// `makebook <out.bin> <in.pgn|in.bin>... [--plies N] [--min N]`
pub fn makebook_cli(args: &[String]) {
    let (mut plies, mut min) = (24usize, 2u32);
    let mut files: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--plies" => { plies = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(plies); i += 2; }
            "--min" => { min = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(min); i += 2; }
            a => { files.push(PathBuf::from(a)); i += 1; }
        }
    }
    if files.len() < 2 {
        eprintln!("usage: rookchess makebook <out.bin> <in.pgn|in.bin>... [--plies N] [--min N]");
        return;
    }
    let out = files.remove(0);
    match make_book(&files, &out, plies, min) {
        Ok(m) => println!("{m}"),
        Err(e) => eprintln!("makebook: {e}"),
    }
}