"""Static chess evaluation and evaluation-bar helpers.

Static scores are centipawns from White's point of view.  The bar utilities
also accept search scores from the side-to-move perspective when explicitly
requested.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Optional

import chess

MATE = 100_000
MATE_SCORE = MATE
DEFAULT_MATE_WINDOW = 512
DEFAULT_SCALE_CP = 400.0
DEFAULT_MAX_CP = 2_000

VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Piece-square tables are written from White's perspective, rank 8 first.
# They follow the simplified evaluation tables supplied for this project.
PST = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    chess.KNIGHT: [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ],
    chess.BISHOP: [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    chess.ROOK: [
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0,
    ],
    chess.QUEEN: [
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20,
    ],
}

KING_MID = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
KING_END = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]

FULL_MATERIAL = 2 * (
    2 * VALUES[chess.KNIGHT]
    + 2 * VALUES[chess.BISHOP]
    + 2 * VALUES[chess.ROOK]
    + VALUES[chess.QUEEN]
)


def evaluate(board: chess.Board) -> int:
    """Return a static centipawn evaluation from White's perspective.

    This is the function required by the Pygame application's
    ``score_position()`` method.  It includes material, piece-square tables,
    and a tapered midgame/endgame king table.
    """
    if board.is_checkmate():
        return -MATE if board.turn == chess.WHITE else MATE

    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    pieces = board.piece_map()
    non_pawn_material = sum(
        VALUES[piece.piece_type]
        for piece in pieces.values()
        if piece.piece_type not in (chess.PAWN, chess.KING)
    )
    phase = min(1.0, non_pawn_material / FULL_MATERIAL)

    score = 0.0
    for square, piece in pieces.items():
        # White's tables are authored with rank 8 first, so flip White's
        # square vertically. Black can use the square index directly.
        index = square ^ 56 if piece.color == chess.WHITE else square

        if piece.piece_type == chess.KING:
            value = KING_MID[index] * phase + KING_END[index] * (1.0 - phase)
        else:
            value = VALUES[piece.piece_type] + PST[piece.piece_type][index]

        score += value if piece.color == chess.WHITE else -value

    return int(round(score))


# ---------------------------------------------------------------------------
# Evaluation-bar helpers
# ---------------------------------------------------------------------------

Perspective = Literal["white", "side_to_move"]


@dataclass(frozen=True, slots=True)
class EvalBarData:
    """Display-ready evaluation information, always normalized to White."""

    white_score: int
    white_fraction: float
    black_fraction: float
    label: str
    is_mate: bool

    @property
    def white_percent(self) -> float:
        return self.white_fraction * 100.0

    @property
    def black_percent(self) -> float:
        return self.black_fraction * 100.0


def score_from_white_perspective(
    score: int | float,
    *,
    turn: Optional[chess.Color] = None,
    perspective: Perspective = "white",
) -> int:
    """Convert a score to White's perspective."""
    value = int(round(score))

    if perspective == "white":
        return value
    if perspective != "side_to_move":
        raise ValueError("perspective must be 'white' or 'side_to_move'")
    if turn is None:
        raise ValueError("turn is required for side-to-move scores")

    return value if turn == chess.WHITE else -value


def is_mate_score(
    score: int | float,
    *,
    mate_score: int = MATE_SCORE,
    mate_window: int = DEFAULT_MATE_WINDOW,
) -> bool:
    """Return whether a score is in the engine's reserved mate-score range."""
    if mate_window < 1 or mate_window >= mate_score:
        raise ValueError("mate_window must be between 1 and mate_score - 1")
    return abs(score) >= mate_score - mate_window


def _mate_label(white_score: int, *, mate_score: int) -> str:
    plies_to_mate = max(0, mate_score - abs(white_score))
    if plies_to_mate == 0:
        return "1-0" if white_score > 0 else "0-1"
    moves_to_mate = max(1, (plies_to_mate + 1) // 2)
    sign = "+" if white_score > 0 else "-"
    return f"{sign}M{moves_to_mate}"


def format_eval(
    score: int | float,
    *,
    turn: Optional[chess.Color] = None,
    perspective: Perspective = "white",
    mate_score: int = MATE_SCORE,
    mate_window: int = DEFAULT_MATE_WINDOW,
    decimals: int = 2,
) -> str:
    """Format a White-perspective centipawn score or mate score as pawns."""
    if decimals < 0 or decimals > 6:
        raise ValueError("decimals must be between 0 and 6")

    white_score = score_from_white_perspective(
        score, turn=turn, perspective=perspective
    )

    if is_mate_score(
        white_score, mate_score=mate_score, mate_window=mate_window
    ):
        return _mate_label(white_score, mate_score=mate_score)

    if abs(white_score) < 5:
        return f"{0:.{decimals}f}"
    return f"{white_score / 100:+.{decimals}f}"


def eval_fraction(
    score: int | float,
    *,
    turn: Optional[chess.Color] = None,
    perspective: Perspective = "white",
    scale_cp: float = DEFAULT_SCALE_CP,
    max_cp: int = DEFAULT_MAX_CP,
    mate_score: int = MATE_SCORE,
    mate_window: int = DEFAULT_MATE_WINDOW,
) -> float:
    """Return White's share of the evaluation bar in the range 0.0..1.0.

    This is a visual evaluation scale, not a calibrated win probability.
    """
    if scale_cp <= 0 or not math.isfinite(scale_cp):
        raise ValueError("scale_cp must be a finite positive number")
    if max_cp <= 0:
        raise ValueError("max_cp must be positive")

    white_score = score_from_white_perspective(
        score, turn=turn, perspective=perspective
    )

    if is_mate_score(
        white_score, mate_score=mate_score, mate_window=mate_window
    ):
        return 1.0 if white_score > 0 else 0.0

    cp = max(-max_cp, min(max_cp, white_score))
    exponent = -cp * math.log(10.0) / scale_cp
    if exponent >= 0:
        exp_value = math.exp(-exponent)
        return exp_value / (1.0 + exp_value)

    exp_value = math.exp(exponent)
    return 1.0 / (1.0 + exp_value)


def build_eval_bar(
    score: int | float,
    *,
    turn: Optional[chess.Color] = None,
    perspective: Perspective = "white",
    scale_cp: float = DEFAULT_SCALE_CP,
    max_cp: int = DEFAULT_MAX_CP,
    mate_score: int = MATE_SCORE,
    mate_window: int = DEFAULT_MATE_WINDOW,
    decimals: int = 2,
) -> EvalBarData:
    """Build display-ready bar fractions and a formatted evaluation label."""
    white_score = score_from_white_perspective(
        score, turn=turn, perspective=perspective
    )
    white_fraction = eval_fraction(
        white_score,
        scale_cp=scale_cp,
        max_cp=max_cp,
        mate_score=mate_score,
        mate_window=mate_window,
    )
    mate = is_mate_score(
        white_score, mate_score=mate_score, mate_window=mate_window
    )

    return EvalBarData(
        white_score=white_score,
        white_fraction=white_fraction,
        black_fraction=1.0 - white_fraction,
        label=format_eval(
            white_score,
            mate_score=mate_score,
            mate_window=mate_window,
            decimals=decimals,
        ),
        is_mate=mate,
    )
