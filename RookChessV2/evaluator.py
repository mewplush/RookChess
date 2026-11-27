"""Evaluation and alpha-beta search for RookChessV2.

Public compatibility:
    Evaluator.fromBoard(board, ply=0) -> score from White's perspective
    Evaluator.checkMoves(board, depth=None, time_limit=None)
        -> (score, best_move), score from the side-to-move perspective

Requires python-chess. This is a deliberately readable Python searcher, not a
replacement for a high-performance native engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import chess
import chess.polyglot

from RookChessV2.values import (
    MAX_PHASE,
    PHASE_WEIGHTS,
    PST_EG,
    PST_MG,
    VALUES,
)


@dataclass(frozen=True, slots=True)
class EvalBarData:
    """Display-ready evaluation-bar data, normalized to White's perspective.

    The fractions are shares of the visual evaluation bar, not calibrated
    probabilities of winning.  ``white_score`` is measured in centipawns.
    """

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


@dataclass(slots=True)
class TTEntry:
    depth: int
    score: int
    bound: int
    best_move: Optional[chess.Move]


class SearchTimeout(Exception):
    """Raised internally when a requested search time limit is reached."""


class Evaluator:
    DEPTH = 4
    MATE_SCORE = 100_000
    INF = 1_000_000
    MAX_PLY = 128
    TT_CAPACITY = 250_000
    ASPIRATION_WINDOW = 35

    # Transposition-table bound types.
    EXACT = 0
    LOWER = 1
    UPPER = 2

    # Small bonuses in centipawns.
    BISHOP_PAIR_BONUS = 28
    DOUBLED_PAWN_PENALTY = 13
    ISOLATED_PAWN_PENALTY = 12
    ROOK_OPEN_FILE_BONUS = 18
    ROOK_SEMI_OPEN_FILE_BONUS = 10
    TEMPO_BONUS = 10

    # Passed pawns are strategically useful in the middlegame, but become
    # much more decisive as material disappears. Keep separate phase weights.
    PASSED_PAWN_BONUS_MG = (0, 3, 8, 14, 24, 40, 70, 0)
    PASSED_PAWN_BONUS_EG = (0, 5, 10, 20, 35, 60, 100, 0)
    PASSED_PAWN_BONUS = PASSED_PAWN_BONUS_EG  # backward-compatible alias

    # New middlegame terms. These are deliberately modest starting weights;
    # they should be tuned by self-play, not treated as universal constants.
    UNDEVELOPED_MINOR_PENALTY = 12
    UNCASTLED_KING_PENALTY = 10
    CASTLED_KING_BONUS = 18
    OUTPOST_BONUS = 14
    OUTPOST_PAWN_SUPPORT_BONUS = 6
    ROOK_SEVENTH_RANK_BONUS = 12
    KING_SHELTER_FIRST_RANK = 5
    KING_SHELTER_SECOND_RANK = 2
    KING_OPEN_FILE_PENALTY = 8
    KING_SEMI_OPEN_FILE_PENALTY = 4
    KING_DANGER_CAP = 160

    _STARTING_MINOR_SQUARES = {
        chess.WHITE: {
            chess.KNIGHT: (chess.B1, chess.G1),
            chess.BISHOP: (chess.C1, chess.F1),
        },
        chess.BLACK: {
            chess.KNIGHT: (chess.B8, chess.G8),
            chess.BISHOP: (chess.C8, chess.F8),
        },
    }

    _KING_ATTACKER_WEIGHTS = {
        chess.PAWN: 1,
        chess.KNIGHT: 2,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 5,
        chess.KING: 0,
    }

    def __init__(self, tt_capacity: Optional[int] = None):
        self.tt_capacity = tt_capacity or self.TT_CAPACITY
        self._tt: dict[tuple[int, int], TTEntry] = {}
        self._killers: list[list[Optional[chess.Move]]] = [
            [None, None] for _ in range(self.MAX_PLY)
        ]
        self._history: dict[tuple[bool, int, int], int] = {}

        self.nodes = 0
        self.completed_depth = 0
        self.best_move: Optional[chess.Move] = None
        self._deadline: Optional[float] = None

    # ------------------------------------------------------------------
    # Static evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _relative_square(square: chess.Square, color: chess.Color) -> chess.Square:
        return chess.square_mirror(square) if color == chess.WHITE else square

    def _game_phase(self, board: chess.Board) -> int:
        phase = 0
        for piece_type, weight in PHASE_WEIGHTS.items():
            phase += len(board.pieces(piece_type, chess.WHITE)) * weight
            phase += len(board.pieces(piece_type, chess.BLACK)) * weight
        return min(MAX_PHASE, phase)

    def _pawn_structure_score(
        self, board: chess.Board, color: chess.Color, *, endgame: bool = False
    ) -> int:
        """Return pawn-structure score from one side's perspective."""
        own_pawns = list(board.pieces(chess.PAWN, color))
        enemy_pawns = list(board.pieces(chess.PAWN, not color))
        if not own_pawns:
            return 0

        file_counts = [0] * 8
        own_files = set()
        for square in own_pawns:
            file_index = chess.square_file(square)
            file_counts[file_index] += 1
            own_files.add(file_index)

        score = 0

        # Doubled pawns and isolated pawns.
        for file_index, count in enumerate(file_counts):
            if count > 1:
                score -= self.DOUBLED_PAWN_PENALTY * (count - 1)

            if count and (file_index == 0 or file_index - 1 not in own_files) \
                    and (file_index == 7 or file_index + 1 not in own_files):
                score -= self.ISOLATED_PAWN_PENALTY * count

        # Passed pawns: no enemy pawn ahead on the same or adjacent file.
        for square in own_pawns:
            file_index = chess.square_file(square)
            rank_index = chess.square_rank(square)
            relative_rank = rank_index if color == chess.WHITE else 7 - rank_index
            passed = True

            for enemy_square in enemy_pawns:
                enemy_file = chess.square_file(enemy_square)
                if abs(enemy_file - file_index) > 1:
                    continue

                enemy_rank = chess.square_rank(enemy_square)
                if color == chess.WHITE and enemy_rank > rank_index:
                    passed = False
                    break
                if color == chess.BLACK and enemy_rank < rank_index:
                    passed = False
                    break

            if passed:
                table = self.PASSED_PAWN_BONUS_EG if endgame else self.PASSED_PAWN_BONUS_MG
                score += table[relative_rank]

        return score

    def _mobility_score(self, board: chess.Board, color: chess.Color) -> int:
        """A lightweight mobility term; friendly-occupied destinations are excluded."""
        weights = {
            chess.KNIGHT: 4,
            chess.BISHOP: 3,
            chess.ROOK: 2,
            chess.QUEEN: 1,
        }
        own_occupancy = board.occupied_co[color]
        score = 0

        for piece_type, weight in weights.items():
            for square in board.pieces(piece_type, color):
                available = 0
                for target in board.attacks(square):
                    if not (own_occupancy & chess.BB_SQUARES[target]):
                        available += 1
                score += available * weight

        return score

    def _development_score(self, board: chess.Board, color: chess.Color) -> int:
        """Return a small middlegame score for minor-piece development.

        A minor piece still sitting on its original square carries a modest
        development debt. This is intentionally not a blanket bonus for every
        moved piece: the PST and mobility terms decide whether its new square
        is actually useful.
        """
        undeveloped = 0
        for piece_type, home_squares in self._STARTING_MINOR_SQUARES[color].items():
            for square in home_squares:
                piece = board.piece_at(square)
                if piece is not None and piece.color == color and piece.piece_type == piece_type:
                    undeveloped += 1

        score = -undeveloped * self.UNDEVELOPED_MINOR_PENALTY

        # Once at least two minor pieces have been developed, a king that is
        # still on e1/e8 with castling rights has a small incentive to finish
        # king safety. This is not applied after castling rights disappear.
        home_king = chess.E1 if color == chess.WHITE else chess.E8
        remaining_minor_pieces = (
            len(board.pieces(chess.KNIGHT, color))
            + len(board.pieces(chess.BISHOP, color))
        )
        developed = max(0, remaining_minor_pieces - undeveloped)
        has_castling_rights = (
            board.has_kingside_castling_rights(color)
            or board.has_queenside_castling_rights(color)
        )
        if (
            developed >= 2
            and board.king(color) == home_king
            and has_castling_rights
        ):
            score -= self.UNCASTLED_KING_PENALTY

        return score

    def _outpost_score(self, board: chess.Board, color: chess.Color) -> int:
        """Reward stable minor-piece outposts in advanced central territory."""
        own_pawns = list(board.pieces(chess.PAWN, color))
        enemy_pawns = list(board.pieces(chess.PAWN, not color))
        score = 0

        for piece_type, base_bonus in (
            (chess.KNIGHT, self.OUTPOST_BONUS),
            (chess.BISHOP, self.OUTPOST_BONUS // 2),
        ):
            for square in board.pieces(piece_type, color):
                file_index = chess.square_file(square)
                rank_index = chess.square_rank(square)
                relative_rank = rank_index if color == chess.WHITE else 7 - rank_index
                if not 3 <= relative_rank <= 5 or not 1 <= file_index <= 6:
                    continue

                # A real outpost cannot be driven away by an enemy pawn.
                challengeable = False
                for enemy_square in enemy_pawns:
                    enemy_file = chess.square_file(enemy_square)
                    enemy_rank = chess.square_rank(enemy_square)
                    if abs(enemy_file - file_index) == 1:
                        if color == chess.WHITE and enemy_rank > rank_index:
                            challengeable = True
                            break
                        if color == chess.BLACK and enemy_rank < rank_index:
                            challengeable = True
                            break
                if challengeable:
                    continue

                supported = any(square in board.attacks(pawn) for pawn in own_pawns)
                score += base_bonus
                if supported:
                    score += self.OUTPOST_PAWN_SUPPORT_BONUS

        return score

    def _king_safety_score(self, board: chess.Board, color: chess.Color) -> int:
        """Estimate king shelter and attacking pressure in the middlegame.

        This is a lightweight handcrafted approximation, not Stockfish's
        king-danger implementation. It counts unique attacking pieces and
        attacked/undefended squares in a king zone, then applies a nonlinear
        danger penalty so multiple attackers are more serious than one.
        """
        king_square = board.king(color)
        if king_square is None:
            return 0

        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)
        home_rank = 0 if color == chess.WHITE else 7
        forward = 1 if color == chess.WHITE else -1
        enemy = not color

        # Pawn shelter immediately in front of the king, with a smaller
        # contribution from the next rank if the first shield pawn is absent.
        shelter = 0
        shield_files = range(max(0, king_file - 1), min(7, king_file + 1) + 1)
        own_pawn_files = {chess.square_file(sq) for sq in board.pieces(chess.PAWN, color)}
        enemy_pawn_files = {chess.square_file(sq) for sq in board.pieces(chess.PAWN, enemy)}

        first_rank = king_rank + forward
        second_rank = king_rank + 2 * forward
        for file_index in shield_files:
            first_piece = None
            second_piece = None
            if 0 <= first_rank < 8:
                first_piece = board.piece_at(chess.square(file_index, first_rank))
            if 0 <= second_rank < 8:
                second_piece = board.piece_at(chess.square(file_index, second_rank))

            if first_piece is not None and first_piece.color == color and first_piece.piece_type == chess.PAWN:
                shelter += self.KING_SHELTER_FIRST_RANK
            elif second_piece is not None and second_piece.color == color and second_piece.piece_type == chess.PAWN:
                shelter += self.KING_SHELTER_SECOND_RANK

            # An open or semi-open file adjacent to the king gives heavy pieces
            # a route toward it. Do not punish files outside the board.
            if file_index not in own_pawn_files:
                shelter -= (
                    self.KING_SEMI_OPEN_FILE_PENALTY
                    if file_index in enemy_pawn_files
                    else self.KING_OPEN_FILE_PENALTY
                )

        # A king safely tucked on c/g-file on its home rank usually indicates
        # castling (or an equivalent safe king placement).
        if king_rank == home_rank and king_file in (2, 6):
            shelter += self.CASTLED_KING_BONUS

        # King zone: adjacent squares plus a shallow forward extension.
        king_zone = int(board.attacks(king_square))
        for file_index in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
            rank_index = king_rank + forward * 2
            if 0 <= rank_index < 8:
                king_zone |= chess.BB_SQUARES[chess.square(file_index, rank_index)]

        attacked_squares = 0
        undefended_squares = 0
        attacking_pieces: dict[chess.Square, int] = {}

        for target in chess.SquareSet(king_zone):
            enemy_attackers = board.attackers(enemy, target)
            if not enemy_attackers:
                continue

            attacked_squares += 1
            if not board.attackers(color, target):
                undefended_squares += 1

            for attacker_square in enemy_attackers:
                attacker = board.piece_at(attacker_square)
                if attacker is not None:
                    attacking_pieces[attacker_square] = attacker.piece_type

        attacker_units = sum(
            self._KING_ATTACKER_WEIGHTS.get(piece_type, 0)
            for piece_type in attacking_pieces.values()
        )

        # Nonlinear danger: several attackers and weak squares compound.
        danger = (
            attacker_units * 8
            + attacked_squares * 2
            + undefended_squares * 4
            - 12
        )
        danger_penalty = min(
            self.KING_DANGER_CAP,
            max(0, danger) * max(0, danger) // 16,
        )

        # Nearby advanced enemy pawns can open files and drive away the king's
        # shelter. This is deliberately a small term to avoid overreacting to
        # harmless pawn advances.
        pawn_storm = 0
        for pawn_square in board.pieces(chess.PAWN, enemy):
            pawn_file = chess.square_file(pawn_square)
            pawn_rank = chess.square_rank(pawn_square)
            if abs(pawn_file - king_file) > 2:
                continue
            distance = (pawn_rank - king_rank) if color == chess.WHITE else (king_rank - pawn_rank)
            if 1 <= distance <= 4:
                pawn_storm += (5 - distance) * 2

        return shelter - danger_penalty - pawn_storm

    def _rook_file_score(self, board: chess.Board, color: chess.Color) -> int:
        own_pawn_files = {
            chess.square_file(sq) for sq in board.pieces(chess.PAWN, color)
        }
        enemy_pawn_files = {
            chess.square_file(sq) for sq in board.pieces(chess.PAWN, not color)
        }

        score = 0
        enemy_home_rank = 7 if color == chess.WHITE else 0
        for square in board.pieces(chess.ROOK, color):
            file_index = chess.square_file(square)
            relative_rank = chess.square_rank(square) if color == chess.WHITE else 7 - chess.square_rank(square)
            if file_index not in own_pawn_files:
                if file_index not in enemy_pawn_files:
                    score += self.ROOK_OPEN_FILE_BONUS
                else:
                    score += self.ROOK_SEMI_OPEN_FILE_BONUS

            # A rook on the seventh rank (second rank for Black) is often
            # active, especially when the enemy king is still on its back rank.
            if relative_rank == 6:
                score += self.ROOK_SEVENTH_RANK_BONUS
                enemy_king = board.king(not color)
                if enemy_king is not None and chess.square_rank(enemy_king) == enemy_home_rank:
                    score += self.ROOK_SEVENTH_RANK_BONUS // 2
        return score

    def _evaluation_components(self, board: chess.Board) -> dict:
        """Build a White-perspective evaluation breakdown for diagnostics."""
        phase = self._game_phase(board)
        base_mg = 0
        base_eg = 0

        for square, piece in board.piece_map().items():
            sign = 1 if piece.color == chess.WHITE else -1
            relative_square = self._relative_square(square, piece.color)
            material = VALUES[piece.piece_type]
            base_mg += sign * (material + PST_MG[piece.piece_type][relative_square])
            base_eg += sign * (material + PST_EG[piece.piece_type][relative_square])

        mg_terms = {
            "bishop_pair": 0,
            "pawn_structure": 0,
            "rook_activity": 0,
            "mobility": 0,
            "development": 0,
            "king_safety": 0,
            "outposts": 0,
        }
        eg_terms = {
            "bishop_pair": 0,
            "pawn_structure": 0,
            "rook_activity": 0,
            "mobility": 0,
            "development": 0,
            "king_safety": 0,
            "outposts": 0,
        }

        for color in (chess.WHITE, chess.BLACK):
            sign = 1 if color == chess.WHITE else -1
            if len(board.pieces(chess.BISHOP, color)) >= 2:
                mg_terms["bishop_pair"] += sign * self.BISHOP_PAIR_BONUS
                eg_terms["bishop_pair"] += sign * self.BISHOP_PAIR_BONUS

            pawn_score_mg = self._pawn_structure_score(board, color, endgame=False)
            pawn_score_eg = self._pawn_structure_score(board, color, endgame=True)
            rook_score = self._rook_file_score(board, color)
            mobility_score = self._mobility_score(board, color)
            outpost_score = self._outpost_score(board, color)

            mg_terms["pawn_structure"] += sign * pawn_score_mg
            eg_terms["pawn_structure"] += sign * pawn_score_eg
            mg_terms["rook_activity"] += sign * rook_score
            eg_terms["rook_activity"] += sign * rook_score
            mg_terms["mobility"] += sign * mobility_score
            eg_terms["mobility"] += sign * mobility_score
            mg_terms["development"] += sign * self._development_score(board, color)
            mg_terms["king_safety"] += sign * self._king_safety_score(board, color)
            mg_terms["outposts"] += sign * outpost_score
            eg_terms["outposts"] += sign * (outpost_score // 2)

        scale_mg = phase
        scale_eg = MAX_PHASE - phase
        blended_base = (base_mg * scale_mg + base_eg * scale_eg) // MAX_PHASE

        blended_terms = {}
        for name in mg_terms:
            blended_terms[name] = (
                mg_terms[name] * scale_mg + eg_terms[name] * scale_eg
            ) // MAX_PHASE

        # Follow two small ideas visible in Stockfish's current evaluator:
        # scale the raw positional score by remaining material and damp it as
        # the 50-move counter approaches a claim. Keep tempo outside this scale.
        raw_score = blended_base + sum(blended_terms.values())
        pawn_count = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
        non_pawn_material = sum(
            VALUES[piece.piece_type]
            for piece in board.piece_map().values()
            if piece.piece_type not in (chess.PAWN, chess.KING)
        )
        material_scale = 521 * pawn_count + non_pawn_material
        raw_score += int(material_scale * raw_score / 90_649)
        raw_score -= int(raw_score * min(board.halfmove_clock, 150) / 189)

        tempo = self.TEMPO_BONUS if board.turn == chess.WHITE else -self.TEMPO_BONUS
        total = raw_score + tempo

        return {
            "phase": phase,
            "max_phase": MAX_PHASE,
            "base_middlegame": base_mg,
            "base_endgame": base_eg,
            "base": blended_base,
            "terms": blended_terms,
            "raw_before_scaling": blended_base + sum(blended_terms.values()),
            "material_scale": material_scale,
            "halfmove_clock": board.halfmove_clock,
            "scaled_position": raw_score,
            "tempo": tempo,
            "total": int(total),
        }

    def fromBoard(self, board: chess.Board, ply: int = 0) -> int:
        """Returns a static score from White's perspective, in centipawns."""
        if board.is_checkmate():
            mate = self.MATE_SCORE - ply
            return -mate if board.turn == chess.WHITE else mate

        if self._is_draw(board):
            return 0

        return self._evaluation_components(board)["total"]

    def explain(self, board: chess.Board, ply: int = 0) -> dict:
        """Return per-term evaluation diagnostics, always from White's view.

        This is intended for tuning and debugging, not for the search hot path.
        """
        if board.is_checkmate():
            mate = self.MATE_SCORE - ply
            total = -mate if board.turn == chess.WHITE else mate
            return {"terminal": "checkmate", "total": total}
        if self._is_draw(board):
            return {"terminal": "draw", "total": 0}
        return self._evaluation_components(board)

    # ------------------------------------------------------------------
    # Terminal positions and draw handling
    # ------------------------------------------------------------------

    @staticmethod
    def _is_draw(board: chess.Board) -> bool:
        """Recognizes drawn positions already established in the current position.

        Claiming a draw by announcing a future move is intentionally not
        modelled here. Fivefold repetition and the 75-move rule are automatic.
        Threefold repetition and the 50-move rule are treated as claimable draws
        once the current position already satisfies them.
        """
        return (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or board.is_fivefold_repetition()
            or board.is_fifty_moves()
            or board.is_repetition(3)
        )

    def _terminal_score(self, board: chess.Board, ply: int) -> Optional[int]:
        # Checkmate takes precedence over move-count draw checks.
        if board.is_checkmate():
            return -self.MATE_SCORE + ply
        if self._is_draw(board):
            return 0
        return None

    # ------------------------------------------------------------------
    # Move ordering
    # ------------------------------------------------------------------

    def _move_order_score(
        self,
        board: chess.Board,
        move: chess.Move,
        tt_move: Optional[chess.Move],
        ply: int,
    ) -> int:
        if tt_move is not None and move == tt_move:
            return 2_000_000

        score = 0
        if move.promotion:
            score += 1_000_000 + VALUES.get(move.promotion, 0)

        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square)
            if victim is None:  # En passant.
                victim = chess.PAWN
            attacker = board.piece_type_at(move.from_square) or chess.PAWN
            score += 800_000 + 10 * VALUES[victim] - VALUES[attacker]
            return score

        if ply < self.MAX_PLY:
            killers = self._killers[ply]
            if move == killers[0]:
                return score + 700_000
            if move == killers[1]:
                return score + 690_000

        history_key = (board.turn, move.from_square, move.to_square)
        score += self._history.get(history_key, 0)
        return score

    def _orderedMoves(
        self,
        board: chess.Board,
        captures_only: bool = False,
        *,
        tt_move: Optional[chess.Move] = None,
        ply: int = 0,
    ) -> list[chess.Move]:
        """Orders legal moves. Promotions are included in captures-only mode."""
        if captures_only:
            moves = [
                move for move in board.legal_moves
                if board.is_capture(move) or move.promotion
            ]
        else:
            moves = list(board.legal_moves)

        moves.sort(
            key=lambda move: self._move_order_score(board, move, tt_move, ply),
            reverse=True,
        )
        return moves

    @staticmethod
    def _isQuiet(board: chess.Board, move: chess.Move) -> bool:
        return not (board.is_capture(move) or move.promotion)

    def _record_quiet_cutoff(
        self,
        board: chess.Board,
        move: chess.Move,
        depth: int,
        ply: int,
    ) -> None:
        if not self._isQuiet(board, move):
            return

        if ply < self.MAX_PLY:
            killers = self._killers[ply]
            if move != killers[0]:
                killers[1] = killers[0]
                killers[0] = move

        key = (board.turn, move.from_square, move.to_square)
        self._history[key] = min(1_000_000, self._history.get(key, 0) + depth * depth)

    # ------------------------------------------------------------------
    # Transposition table
    # ------------------------------------------------------------------

    @staticmethod
    def _position_key(board: chess.Board) -> tuple[int, int]:
        # Polyglot hash includes pieces, side to move, castling rights and EP.
        # Halfmove clock is added because it affects 50/75-move draw outcomes.
        return chess.polyglot.zobrist_hash(board), min(board.halfmove_clock, 150)

    def _score_to_tt(self, score: int, ply: int) -> int:
        if score > self.MATE_SCORE - self.MAX_PLY:
            return score + ply
        if score < -self.MATE_SCORE + self.MAX_PLY:
            return score - ply
        return score

    def _score_from_tt(self, score: int, ply: int) -> int:
        if score > self.MATE_SCORE - self.MAX_PLY:
            return score - ply
        if score < -self.MATE_SCORE + self.MAX_PLY:
            return score + ply
        return score

    def _store_tt(
        self,
        key: tuple[int, int],
        depth: int,
        score: int,
        bound: int,
        best_move: Optional[chess.Move],
        ply: int,
    ) -> None:
        old = self._tt.get(key)
        if old is not None and old.depth > depth:
            # Preserve a deeper result; allow a shallower exact entry to
            # replace only a non-exact old entry.
            if old.bound == self.EXACT or bound != self.EXACT:
                return

        if old is None and len(self._tt) >= self.tt_capacity:
            # Simple, predictable memory bound. A more advanced engine would
            # use a fixed-size clustered table with depth/age replacement.
            self._tt.clear()

        self._tt[key] = TTEntry(
            depth=depth,
            score=self._score_to_tt(score, ply),
            bound=bound,
            best_move=best_move,
        )

    def clear_transposition_table(self) -> None:
        self._tt.clear()

    # Backward-compatible camelCase helper.
    def clearTranspositionTable(self) -> None:
        self.clear_transposition_table()

    # ------------------------------------------------------------------
    # Time control
    # ------------------------------------------------------------------

    def _check_time(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise SearchTimeout

    def _visit_node(self) -> None:
        self.nodes += 1
        # Avoid calling the system clock at every node.
        if (self.nodes & 1023) == 0:
            self._check_time()

    # ------------------------------------------------------------------
    # Quiescence search
    # ------------------------------------------------------------------

    def _quiesce(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self._visit_node()

        terminal = self._terminal_score(board, ply)
        if terminal is not None:
            return terminal

        # Emergency recursion limit. This is only a guard against pathological
        # checking sequences; normal searches should finish far before it.
        if ply >= self.MAX_PLY - 1:
            return self._evaluate_side_to_move(board, ply)

        in_check = board.is_check()

        if not in_check:
            stand_pat = self._evaluate_side_to_move(board, ply)
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            moves = self._orderedMoves(board, captures_only=True, ply=ply)
        else:
            # No stand-pat is legal while in check. Search every legal evasion,
            # including quiet king moves and interpositions.
            moves = self._orderedMoves(board, captures_only=False, ply=ply)

        for move in moves:
            board.push(move)
            try:
                score = -self._quiesce(board, -beta, -alpha, ply + 1)
            finally:
                board.pop()

            if score >= beta:
                return score
            alpha = max(alpha, score)

        return alpha

    def _evaluate_side_to_move(self, board: chess.Board, ply: int) -> int:
        white_score = self.fromBoard(board, ply)
        return white_score if board.turn == chess.WHITE else -white_score

    # ------------------------------------------------------------------
    # Principal-variation search (PVS) / negamax alpha-beta
    # ------------------------------------------------------------------

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self._visit_node()

        terminal = self._terminal_score(board, ply)
        if terminal is not None:
            return terminal

        if ply >= self.MAX_PLY - 1:
            return self._evaluate_side_to_move(board, ply)

        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply)

        alpha_original = alpha
        beta_original = beta
        key = self._position_key(board)
        entry = self._tt.get(key)
        tt_move = entry.best_move if entry is not None else None

        if entry is not None and entry.depth >= depth:
            tt_score = self._score_from_tt(entry.score, ply)
            if entry.bound == self.EXACT:
                return tt_score
            if entry.bound == self.LOWER and tt_score >= beta:
                return tt_score
            if entry.bound == self.UPPER and tt_score <= alpha:
                return tt_score

        in_check = board.is_check()
        moves = self._orderedMoves(board, tt_move=tt_move, ply=ply)
        if not moves:
            return -self.MATE_SCORE + ply if in_check else 0

        best_score = -self.INF
        best_move = None

        for index, move in enumerate(moves):
            board.push(move)
            try:
                if index == 0:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, ply + 1
                    )
                else:
                    # PVS: first test a later move with a null window. Re-search
                    # at full width only when it appears to improve alpha.
                    score = -self._negamax(
                        board, depth - 1, -alpha - 1, -alpha, ply + 1
                    )
                    if alpha < score < beta:
                        score = -self._negamax(
                            board, depth - 1, -beta, -alpha, ply + 1
                        )
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self._record_quiet_cutoff(board, move, depth, ply)
                break

        if best_score <= alpha_original:
            bound = self.UPPER
        elif best_score >= beta_original:
            bound = self.LOWER
        else:
            bound = self.EXACT

        self._store_tt(key, depth, best_score, bound, best_move, ply)
        return best_score

    def _search_root(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
    ) -> tuple[int, Optional[chess.Move]]:
        key = self._position_key(board)
        entry = self._tt.get(key)
        tt_move = entry.best_move if entry is not None else None
        moves = self._orderedMoves(board, tt_move=tt_move, ply=0)

        if not moves:
            return ( -self.MATE_SCORE if board.is_check() else 0, None )

        alpha_original = alpha
        beta_original = beta
        best_score = -self.INF
        best_move = None

        for index, move in enumerate(moves):
            self._check_time()
            board.push(move)
            try:
                if index == 0:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, 1
                    )
                else:
                    score = -self._negamax(
                        board, depth - 1, -alpha - 1, -alpha, 1
                    )
                    if alpha < score < beta:
                        score = -self._negamax(
                            board, depth - 1, -beta, -alpha, 1
                        )
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self._record_quiet_cutoff(board, move, depth, 0)
                break

        if best_score <= alpha_original:
            bound = self.UPPER
        elif best_score >= beta_original:
            bound = self.LOWER
        else:
            bound = self.EXACT

        self._store_tt(key, depth, best_score, bound, best_move, 0)
        return best_score, best_move

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------

    def checkMoves(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> tuple[int, Optional[chess.Move]]:
        """Searches for a move using iterative deepening.

        Args:
            board: Position to search. It is never modified after this method.
            depth: Maximum depth in plies. Defaults to ``Evaluator.DEPTH``.
            time_limit: Optional wall-clock limit in seconds.

        Returns:
            (score, move), where score is in centipawns from the current
            side-to-move's perspective. A mate score is close to +/-100000.
            If the position is terminal, move is None.
        """
        max_depth = depth or self.DEPTH
        if max_depth < 1:
            raise ValueError("depth must be at least 1")

        terminal = self._terminal_score(board, 0)
        if terminal is not None:
            self.best_move = None
            self.completed_depth = 0
            self.nodes = 0
            return terminal, None

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            self.best_move = None
            self.completed_depth = 0
            self.nodes = 0
            return (-self.MATE_SCORE if board.is_check() else 0), None

        self.nodes = 0
        self.completed_depth = 0
        self.best_move = legal_moves[0]
        self._killers = [[None, None] for _ in range(self.MAX_PLY)]
        self._history.clear()
        self._deadline = (
            time.monotonic() + max(0.0, time_limit)
            if time_limit is not None else None
        )

        best_score = self._evaluate_side_to_move(board, 0)
        previous_score = best_score

        try:
            for current_depth in range(1, max_depth + 1):
                self._check_time()

                if current_depth == 1:
                    alpha, beta = -self.INF, self.INF
                else:
                    window = self.ASPIRATION_WINDOW
                    alpha = max(-self.INF, previous_score - window)
                    beta = min(self.INF, previous_score + window)

                score, move = self._search_root(
                    board, current_depth, alpha, beta
                )

                # Aspiration-window fail-low/high: retry with a full window.
                if score <= alpha or score >= beta:
                    score, move = self._search_root(
                        board, current_depth, -self.INF, self.INF
                    )

                if move is not None:
                    best_score = score
                    previous_score = score
                    self.best_move = move
                    self.completed_depth = current_depth

        except SearchTimeout:
            # Keep the result from the last fully completed iteration.
            pass
        finally:
            self._deadline = None

        return best_score, self.best_move

    # Modern snake_case alias while preserving the original method name.
    def check_moves(
        self,
        board: chess.Board,
        depth: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> tuple[int, Optional[chess.Move]]:
        return self.checkMoves(board, depth=depth, time_limit=time_limit)
