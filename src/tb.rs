//! Syzygy endgame tablebases (WDL and DTZ), probed through `shakmaty-syzygy`.
//!
//! Tables are loaded by the `SyzygyPath` UCI option. With none loaded every entry
//! point returns `None` after one atomic load, so the search pays nothing.

use chess::{Board, ChessMove};
use shakmaty::{fen::Fen, CastlingMode, Chess};
use shakmaty_syzygy::{Tablebase, Wdl};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

static TB: RwLock<Option<Arc<Tablebase<Chess>>>> = RwLock::new(None);
static MAX_PIECES: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome { Win, Draw, Loss }

/// Loads every table found in the directories of `path` (separated like PATH on this
/// OS). An empty path unloads. Returns the number of table files found.
pub fn set_path(path: &str) -> Result<usize, String> {
    let path = path.trim();
    if path.is_empty() || path == "<empty>" {
        *TB.write().unwrap() = None;
        MAX_PIECES.store(0, Ordering::Relaxed);
        return Ok(0);
    }
    let mut tb = Tablebase::new();
    let mut files = 0;
    for dir in std::env::split_paths(path) {
        if dir.as_os_str().is_empty() { continue; }
        files += tb.add_directory(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let max = tb.max_pieces();
    *TB.write().unwrap() = if files == 0 { None } else { Some(Arc::new(tb)) };
    MAX_PIECES.store(if files == 0 { 0 } else { max }, Ordering::Relaxed);
    Ok(files)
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
    tb.probe_wdl_after_zeroing(&pos).ok().map(outcome)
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
        assert!(set_path(&d).unwrap() >= 10);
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
        set_path("").unwrap();
        assert!(probe_wdl(&rook).is_none());
    }
}