import random
import chess
from RookChessV2.values import VALUES, PST


class Evaluator:
    DEPTH = 3
    MATE_SCORE = 100_000
    PRUNE_MARGIN = 300  # skip quiet moves that drop eval by more than ~3 pawns

    def fromBoard(self, board: chess.Board, ply: int = 0) -> int:
        """Static eval from White's perspective."""
        if board.is_checkmate():
            mate = self.MATE_SCORE - ply
            return -mate if board.turn == chess.WHITE else mate

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        score = 0
        for square, piece in board.piece_map().items():
            value = VALUES[piece.piece_type]
            table = PST.get(piece.piece_type)
            if table:
                # White reads the table flipped vertically, Black reads it directly
                value += table[chess.square_mirror(square)] if piece.color == chess.WHITE else table[square]
            score += value if piece.color == chess.WHITE else -value

        act = 0 

        for piece_type in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.QUEEN,
            chess.ROOK,
            chess.PAWN
        ):
            multiplier = 2
            for square in board.pieces(piece_type, chess.WHITE):
                act += len(board.attacks(square)) * multiplier
            
            for square in board.pieces(piece_type, chess.BLACK):
                act -= len(board.attacks(square)) * multiplier

        score += act

        return score

    def _orderedMoves(self, board: chess.Board, captures_only: bool = False):
        def key(m):
            if not board.is_capture(m):
                return 0
            victim = board.piece_type_at(m.to_square) or chess.PAWN  # en passant
            attacker = board.piece_type_at(m.from_square)
            return 10 * VALUES[victim] - VALUES[attacker] + 1  # MVV-LVA
        moves = [m for m in board.legal_moves if board.is_capture(m)] if captures_only \
            else list(board.legal_moves)
        return sorted(moves, key=key, reverse=True)

    def _quiesce(self, board, alpha, beta, ply):
        """Keep searching captures until the position is quiet."""
        sign = 1 if board.turn == chess.WHITE else -1
        stand_pat = sign * self.fromBoard(board, ply)
        if stand_pat >= beta:
            return stand_pat
        alpha = max(alpha, stand_pat)

        for move in self._orderedMoves(board, captures_only=True):
            board.push(move)
            score = -self._quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def _isQuiet(self, board, move):
        return not (board.is_capture(move) or board.gives_check(move) or move.promotion)

    def _staticDrop(self, board, move, base, sign, ply):
        """True if a quiet move makes the static eval too much worse for the mover."""
        board.push(move)
        after = sign * self.fromBoard(board, ply + 1)
        board.pop()
        return after < base - self.PRUNE_MARGIN

    def _negamax(self, board, depth, alpha, beta, ply):
        if board.is_repetition(2) or board.is_seventyfive_moves():
            return 0
        if board.is_game_over():
            sign = 1 if board.turn == chess.WHITE else -1
            return sign * self.fromBoard(board, ply)
        if depth == 0:
            return self._quiesce(board, alpha, beta, ply)

        sign = 1 if board.turn == chess.WHITE else -1
        base = sign * self.fromBoard(board, ply)
        in_check = board.is_check()

        best = float("-inf")
        for move in self._orderedMoves(board):
            if (not in_check and self._isQuiet(board, move)
                    and self._staticDrop(board, move, base, sign, ply)):
                continue  # pruned: never searched deeper

            board.push(move)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            best = max(best, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        # Every move was pruned: fall back to the static eval
        return base if best == float("-inf") else best

    def checkMoves(self, board: chess.Board, depth: int | None = None):
        depth = depth or self.DEPTH
        sign = 1 if board.turn == chess.WHITE else -1
        base = sign * self.fromBoard(board)
        in_check = board.is_check()

        best_score = float("-inf")
        candidates = []
        pruned = []

        for move in self._orderedMoves(board):
            if (not in_check and self._isQuiet(board, move)
                    and self._staticDrop(board, move, base, sign, 0)):
                pruned.append(move)
                continue

            board.push(move)
            score = -self._negamax(board, depth - 1, float("-inf"), -(best_score - 1), 1)
            board.pop()

            if score > best_score:
                best_score, candidates = score, [move]
            elif score == best_score:
                candidates.append(move)

        # Safety net: if everything got pruned, search the pruned moves normally
        if not candidates:
            for move in pruned:
                board.push(move)
                score = -self._negamax(board, depth - 1, float("-inf"), -(best_score - 1), 1)
                board.pop()
                if score > best_score:
                    best_score, candidates = score, [move]
                elif score == best_score:
                    candidates.append(move)

        return best_score, (random.choice(candidates) if candidates else None)