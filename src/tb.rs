//! Syzygy endgame tablebases (WDL and DTZ), probed through `shakmaty-syzygy`.
//!
//! Tables are loaded by the `SyzygyPath` UCI option. With none loaded every entry
//! point returns `None` after one atomic load, so the search pays nothing.

use chess::{Board, ChessMove};
use shakmaty::{fen::Fen, CastlingMode, Chess};
use shakmaty_syzygy::{Tablebase, Wdl};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

static TB: RwLock<Option<Arc<Tablebase<Chess>>>> = RwLock::new(None);
static MAX_PIECES: AtomicUsize = AtomicUsize::new(0);
static PATH: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
static PROBES: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);

/// (probes asked of the tables, probes they answered) since the last reset.
pub fn stats() -> (u64, u64) { (PROBES.load(Ordering::Relaxed), HITS.load(Ordering::Relaxed)) }
pub fn reset_stats() { PROBES.store(0, Ordering::Relaxed); HITS.store(0, Ordering::Relaxed); }
/// The path last given to `set_path`, so a benchmark can unload and reload tables.
pub fn current_path() -> String { PATH.lock().unwrap().clone() }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome { Win, Draw, Loss }

fn has_tables(dir: &Path) -> bool {
    std::fs::read_dir(dir).map_or(false, |rd| {
        rd.flatten().any(|e| {
            let n = e.file_name().to_string_lossy().to_lowercase();
            n.ends_with(".rtbw") || n.ends_with(".rtbz")
        })
    })
}

/// `dir` itself and every folder below it (up to `depth` levels) that holds table files.
fn table_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if has_tables(dir) { out.push(dir.to_path_buf()); }
    if depth == 0 { return; }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.file_type().map_or(false, |t| t.is_dir()) { table_dirs(&e.path(), depth - 1, out); }
        }
    }
}

/// Loads every table found in the folders of `path` (separated like PATH on this OS)
/// and in their subfolders, so pointing at a parent such as `syzygy` works even when
/// the files sit in `3-4-5`, `6-WDL`, and so on. An empty path unloads.
/// Returns a one-line status.
pub fn set_path(path: &str) -> Result<String, String> {
    let path = path.trim().trim_matches('"');
    if !path.is_empty() { *PATH.lock().unwrap() = path.to_string(); }
    if path.is_empty() || path == "<empty>" {
        *TB.write().unwrap() = None;
        MAX_PIECES.store(0, Ordering::Relaxed);
        return Ok("Syzygy: unloaded".into());
    }
    let mut dirs = Vec::new();
    for dir in std::env::split_paths(path) {
        if dir.as_os_str().is_empty() { continue; }
        if !dir.is_dir() { return Err(format!("folder not found: {}", dir.display())); }
        table_dirs(&dir, 3, &mut dirs);
    }
    if dirs.is_empty() {
        *TB.write().unwrap() = None;
        MAX_PIECES.store(0, Ordering::Relaxed);
        return Ok(format!("Syzygy: no .rtbw/.rtbz files under {path} (searched 3 levels down)"));
    }
    let mut tb = Tablebase::new();
    let mut files = 0;
    for d in &dirs {
        files += tb.add_directory(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let max = tb.max_pieces();
    *TB.write().unwrap() = if files == 0 { None } else { Some(Arc::new(tb)) };
    MAX_PIECES.store(if files == 0 { 0 } else { max }, Ordering::Relaxed);
    Ok(if files == 0 {
        format!("Syzygy: found {} folder(s) but no usable table files", dirs.len())
    } else {
        format!("Syzygy: {files} table files in {} folder(s), up to {max} pieces", dirs.len())
    })
}

/// With no `SyzygyPath` set, looks next to the executable (and in a `syzygy` folder
/// there) so tables dropped beside the engine are used without any setup.
pub fn auto_load() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut found = Vec::new();
    table_dirs(dir, 2, &mut found);
    if found.is_empty() { return None; }
    set_path(&std::env::join_paths(&found).ok()?.to_string_lossy()).ok()
}

/// Largest piece count covered by the loaded tables (0 when none).
#[inline]
pub fn max_pieces() -> usize { MAX_PIECES.load(Ordering::Relaxed) }

#[inline]
fn covers(board: &Board) -> bool {
    let m = max_pieces();
    m > 0 && board.combined().popcnt() as usize <= m
}

fn position(board: &Board, hm: u32) -> Option<Chess> {
    let fen = board.to_string();
    let head: Vec<&str> = fen.split(' ').take(4).collect();
    let fen: Fen = format!("{} {hm} 1", head.join(" ")).parse().ok()?;
    fen.into_position(CastlingMode::Standard).ok()
}

fn outcome(w: Wdl) -> Outcome {
    // Cursed wins and blessed losses are draws under the 50-move rule.
    match w { Wdl::Win => Outcome::Win, Wdl::Loss => Outcome::Loss, _ => Outcome::Draw }
}

/// Result for the side to move, valid right after a capture or pawn move
/// (halfmove clock 0), which is the only place the search probes.
pub fn probe_wdl(board: &Board) -> Option<Outcome> {
    if !covers(board) { return None; }
    let tb = TB.read().unwrap().clone()?;
    let pos = position(board, 0)?;
    PROBES.fetch_add(1, Ordering::Relaxed);
    let r = tb.probe_wdl_after_zeroing(&pos).ok().map(outcome);
    if r.is_some() { HITS.fetch_add(1, Ordering::Relaxed); }
    r
}

/// Signed DTZ distance in plies for the side to move (positive = win),
/// rounded or precise. Used only to render a sane mate distance for
/// tablebase wins/losses instead of a raw centipawn score.
pub fn probe_dtz(board: &Board, hm: u32) -> Option<i32> {
    if !covers(board) { return None; }
    let tb = TB.read().unwrap().clone()?;
    let pos = position(board, hm)?;
    use shakmaty_syzygy::MaybeRounded;
    match tb.probe_dtz(&pos) {
        Ok(MaybeRounded::Rounded(d)) => Some(d.0),
        Ok(MaybeRounded::Precise(d)) => Some(d.0),
        Err(_) => None,
    }
}

/// Best move at the root and what it achieves, honouring the 50-move counter.
pub fn root_move(board: &Board, hm: u32) -> Option<(ChessMove, Outcome)> {
    if !covers(board) { return None; }
    let tb = TB.read().unwrap().clone()?;
    let pos = position(board, hm)?;
    let (mv, _) = tb.best_move(&pos).ok()??;
    let after = tb.probe_wdl_after_zeroing(&pos).ok().map(outcome);
    let m = ChessMove::from_str(&mv.to_uci(CastlingMode::Standard).to_string()).ok()?;
    Some((m, after.unwrap_or(Outcome::Draw)))
}

// ------------------------------------------------------------------ self test

const MATERIALS: &[&str] = &[
    "KQvK", "KRvK", "KBvK", "KNvK", "KPvK", "KQvKR", "KQvKP", "KQvKB", "KQvKN", "KRvKP", "KRvKB",
    "KRvKN", "KRvKR", "KBNvK", "KRPvK", "KPPvK", "KQPvK", "KBPvK", "KNPvK", "KBBvK", "KNNvK",
    "KRBvK", "KRNvK", "KQBvK", "KQRvK", "KRPvKP", "KPvKP", "KQvKRP", "KRPvKR", "KBPvKP", "KNPvKP",
];

fn next(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// A random legal position with the given material, e.g. "KRPvK".
fn random_board(material: &str, rng: &mut u64) -> Option<Board> {
    let (w, b) = material.split_once('v')?;
    let mut sq: [Option<char>; 64] = [None; 64];
    for (side, pieces) in [(true, w), (false, b)] {
        for ch in pieces.chars() {
            let c = if side { ch } else { ch.to_ascii_lowercase() };
            for _ in 0..200 {
                let i = (next(rng) % 64) as usize;
                let rank = i / 8;
                if sq[i].is_none() && !(ch == 'P' && !(1..=6).contains(&rank)) { sq[i] = Some(c); break; }
            }
        }
    }
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match sq[rank * 8 + file] {
                Some(c) => { if empty > 0 { fen.push_str(&empty.to_string()); empty = 0; } fen.push(c); }
                None => empty += 1,
            }
        }
        if empty > 0 { fen.push_str(&empty.to_string()); }
        if rank > 0 { fen.push('/'); }
    }
    fen.push_str(if next(rng) % 2 == 0 { " w - - 0 1" } else { " b - - 0 1" });
    let board = Board::from_str(&fen).ok()?;
    if board.status() != chess::BoardStatus::Ongoing { return None; }
    position(&board, 0)?; // rejects anything shakmaty considers illegal
    Some(board)
}

enum Played { Done(Outcome), Left }

/// Plays the table's best move for both sides until the game ends, returning the
/// result from the starting side's point of view.
fn play_out(start: Board, root_ns: &mut (u128, u64)) -> Played {
    let stm0 = start.side_to_move();
    let (mut b, mut hm) = (start, 0u32);
    for _ in 0..300 {
        match b.status() {
            chess::BoardStatus::Checkmate => {
                return Played::Done(if b.side_to_move() == stm0 { Outcome::Loss } else { Outcome::Win });
            }
            chess::BoardStatus::Stalemate => return Played::Done(Outcome::Draw),
            chess::BoardStatus::Ongoing => {}
        }
        if hm >= 100 { return Played::Done(Outcome::Draw); } // fifty-move rule
        let t = std::time::Instant::now();
        let mv = root_move(&b, hm);
        root_ns.0 += t.elapsed().as_nanos();
        root_ns.1 += 1;
        let Some((m, _)) = mv else { return Played::Left };
        let zeroing = b.piece_on(m.get_dest()).is_some() || b.piece_on(m.get_source()) == Some(chess::Piece::Pawn);
        b = b.make_move_new(m);
        hm = if zeroing { 0 } else { hm + 1 };
    }
    Played::Done(Outcome::Draw)
}

/// `tbtest [n]`: checks the tables, the FEN/move conversion and the 50-move handling
/// together. For random positions it asks the tables who wins, then lets the tables
/// play both sides and requires the game to end exactly as predicted.
pub fn selftest(n: usize) -> bool {
    if max_pieces() == 0 {
        println!("tbtest: no tablebases loaded (use SyzygyPath)");
        return false;
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut mats: Vec<&str> = MATERIALS.iter().copied().filter(|m| m.len() - 1 <= max_pieces()).collect();
    let mut rows: std::collections::BTreeMap<&str, [u32; 4]> = Default::default(); // tested, ok, bad, left
    let (mut probe_ns, mut probe_n, mut root_ns) = (0u128, 0u64, (0u128, 0u64));
    let (mut tested, mut attempts, mut shown) = (0usize, 0usize, 0);
    while tested < n && attempts < n * 60 && !mats.is_empty() {
        attempts += 1;
        let mat = mats[attempts % mats.len()];
        let Some(b) = random_board(mat, &mut rng) else { continue };
        let t = std::time::Instant::now();
        let expected = probe_wdl(&b);
        probe_ns += t.elapsed().as_nanos();
        probe_n += 1;
        let Some(expected) = expected else {
            mats.retain(|m| *m != mat); // no table for this material on disk
            continue;
        };
        let row = rows.entry(mat).or_insert([0; 4]);
        row[0] += 1;
        tested += 1;
        match play_out(b, &mut root_ns) {
            Played::Left => row[3] += 1,
            Played::Done(got) if got == expected => row[1] += 1,
            Played::Done(got) => {
                row[2] += 1;
                if shown < 5 {
                    shown += 1;
                    println!("MISMATCH {mat}: {b}  table says {expected:?}, playing it out gave {got:?}");
                }
            }
        }
    }
    println!("{:<8} {:>7} {:>6} {:>6} {:>6}", "material", "tested", "ok", "wrong", "left");
    let mut tot = [0u32; 4];
    for (m, r) in &rows {
        println!("{m:<8} {:>7} {:>6} {:>6} {:>6}", r[0], r[1], r[2], r[3]);
        for i in 0..4 { tot[i] += r[i]; }
    }
    println!("{:<8} {:>7} {:>6} {:>6} {:>6}", "total", tot[0], tot[1], tot[2], tot[3]);
    if probe_n > 0 { println!("WDL probe: {:.1} us each (incl. FEN conversion)", probe_ns as f64 / probe_n as f64 / 1000.0); }
    if root_ns.1 > 0 { println!("root move: {:.1} us each", root_ns.0 as f64 / root_ns.1 as f64 / 1000.0); }
    println!("(\"left\" = play-out reached material with no table on disk; not counted as wrong)");
    let pass = tot[0] > 0 && tot[2] == 0;
    println!("tbtest: {}", if pass { "PASSED" } else if tot[0] == 0 { "NO POSITIONS TESTED (are the tables for these materials present?)" } else { "FAILED" });
    pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::MoveGen;

    /// Runs only when ROOK_TB_TEST_DIR points at a folder with the 3-4 piece tables.
    fn dir() -> Option<String> { std::env::var("ROOK_TB_TEST_DIR").ok() }

    #[test]
    fn without_tables_nothing_is_probed() {
        if dir().is_some() { return; }
        let b = Board::from_str("8/8/8/4k3/8/8/4K3/4R3 w - - 0 1").unwrap();
        assert_eq!(max_pieces(), 0);
        assert!(probe_wdl(&b).is_none() && root_move(&b, 0).is_none());
    }

    #[test]
    fn known_positions_and_conversion() {
        let Some(d) = dir() else { return };
        assert!(set_path(&d).unwrap().contains("table files"));
        assert!(max_pieces() >= 4);
        let rook = Board::from_str("8/8/8/4k3/8/8/4K3/4R3 w - - 0 1").unwrap();
        assert_eq!(probe_wdl(&rook), Some(Outcome::Win));
        let rook_black = Board::from_str("8/8/8/4k3/8/8/4K3/4R3 b - - 0 1").unwrap();
        assert_eq!(probe_wdl(&rook_black), Some(Outcome::Loss));
        let bare = Board::from_str("8/8/8/4k3/8/8/4K3/8 w - - 0 1").unwrap();
        assert_eq!(probe_wdl(&bare), Some(Outcome::Draw), "bare kings are a draw");
        let kbk = Board::from_str("8/8/8/4k3/8/8/4K3/4B3 w - - 0 1").unwrap();
        assert_eq!(probe_wdl(&kbk), Some(Outcome::Draw));
        let (m, o) = root_move(&rook, 0).unwrap();
        assert_eq!(o, Outcome::Win);
        assert!(MoveGen::new_legal(&rook).any(|x| x == m), "root move must be legal");
        let pieces5 = Board::default();
        assert!(probe_wdl(&pieces5).is_none(), "too many pieces");
        // A parent folder is enough, and a quoted path works.
        let parent = std::path::Path::new(&d).parent().unwrap().to_string_lossy().to_string();
        assert!(set_path(&format!("\"{parent}\"")).unwrap().contains("table files"));
        assert_eq!(probe_wdl(&rook), Some(Outcome::Win));
        assert!(set_path("/no/such/folder").is_err());
        set_path("").unwrap();
        assert!(probe_wdl(&rook).is_none());
    }
}