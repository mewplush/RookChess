import random
import chess

from RookChessV1.values import *


class Evaluator:
    DEPTH = 4
    MATE_SCORE = 100_000
    PRUNE_MARGIN = 250

    PASSED_PAWN_BONUS = [0, 5, 10, 20, 35, 60, 100, 0]   # by rank, white's view
    DOUBLED_PAWN_PENALTY = 10
    ISOLATED_PAWN_PENALTY = 15

    def __init__(self):
        # Search heuristics for faster alpha-beta pruning
        self.killers = [[None, None] for _ in range(128)]
        self.history = {}

    # ------------------------------------------------------------------ #
    #                          Eval helpers                              #
    # ------------------------------------------------------------------ #

    def _phase(self, board) -> float:
        """1.0 = opening/middlegame, 0.0 = pure endgame."""
        npm = 0
        for pt, w in ((chess.KNIGHT, 1), (chess.BISHOP, 1),
                      (chess.ROOK, 2), (chess.QUEEN, 4)):
            npm += w * (len(board.pieces(pt, chess.WHITE)) +
                        len(board.pieces(pt, chess.BLACK)))
        return npm / 24.0

    def _isPassed(self, board, square, color) -> bool:
        f = chess.square_file(square)
        r = chess.square_rank(square)

        if color == chess.WHITE:
            ahead = ~((1 << (r * 8 + 8)) - 1)      # ranks above
        else:
            ahead = (1 << (r * 8)) - 1              # ranks below

        files = chess.BB_FILES[f]
        if f > 0:
            files |= chess.BB_FILES[f - 1]
        if f < 7:
            files |= chess.BB_FILES[f + 1]

        enemy_pawns = int(board.pieces(chess.PAWN, not color))
        return not (enemy_pawns & ahead & files)

    # ------------------------------------------------------------------ #
    #                          Static eval                               #
    # ------------------------------------------------------------------ #

    def fromBoard(self, board: chess.Board, ply: int = 0) -> int:
        """Static eval from White's perspective."""
        if board.is_checkmate():
            mate = self.MATE_SCORE - ply
            return -mate if board.turn == chess.WHITE else mate

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        phase = self._phase(board)
        score = 0

        white_pawns   = board.pieces(chess.PAWN,   chess.WHITE)
        black_pawns   = board.pieces(chess.PAWN,   chess.BLACK)
        white_bishops = len(board.pieces(chess.BISHOP, chess.WHITE))
        black_bishops = len(board.pieces(chess.BISHOP, chess.BLACK))

        # ---- Material + piece-square tables ----
        for square, piece in board.piece_map().items():
            pt    = piece.piece_type
            color = piece.color
            value = VALUES[pt]

            tsq = chess.square_mirror(square) if color == chess.WHITE else square

            if pt == chess.KING:
                mg = PST[chess.KING][tsq]
                eg = KING_EG[tsq]
                value += int(mg * phase + eg * (1.0 - phase))
            elif pt == chess.ROOK:
                value += PST[chess.ROOK][tsq]
            elif pt == chess.QUEEN:
                value += PST[chess.QUEEN][tsq]
            else:
                table = PST.get(pt)
                if table:
                    value += table[tsq]
            score += value if color == chess.WHITE else -value

        # ---- Bishop pair ----
        if white_bishops >= 2:
            score += BISHOP_PAIR
        if black_bishops >= 2:
            score -= BISHOP_PAIR

        # ---- Rook on open / semi-open file ----
        for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
            own_pawns = board.pieces(chess.PAWN, color)
            opp_pawns = board.pieces(chess.PAWN, not color)
            for sq in board.pieces(chess.ROOK, color):
                file_bb = chess.BB_FILES[chess.square_file(sq)]
                if not (opp_pawns & file_bb):
                    score += sign * (ROOK_OPEN_FILE if not (own_pawns & file_bb)
                                    else ROOK_SEMI_OPEN)

        # ---- Pawn structure ----
        for pawns, color, sign in ((white_pawns, chess.WHITE,  1),
                                    (black_pawns, chess.BLACK, -1)):
            pawns_int = int(pawns)

            for f in range(8):
                cnt = (pawns_int & chess.BB_FILES[f]).bit_count()
                if cnt > 1:
                    score -= sign * DOUBLED_PAWN_PENALTY * (cnt - 1)

            for sq in pawns:
                f = chess.square_file(sq)
                adj = 0
                if f > 0:
                    adj |= chess.BB_FILES[f - 1]
                if f < 7:
                    adj |= chess.BB_FILES[f + 1]

                if not (pawns_int & adj):
                    score -= sign * ISOLATED_PAWN_PENALTY

                if self._isPassed(board, sq, color):
                    r = chess.square_rank(sq)
                    rel = r if color == chess.WHITE else 7 - r
                    score += sign * PASSED_PAWN_BONUS[rel]

        # ---- Mobility (exclude own occupancy) ----
        for pt, weight in MOBILITY_WEIGHTS.items():
            for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
                own = board.occupied_co[color]
                for sq in board.pieces(pt, color):
                    # FIXED: Cast SquareSet to int before bitwise AND
                    mob = (int(board.attacks(sq)) & ~own).bit_count()
                    score += sign * mob * weight

        score += TEMPO if board.turn == chess.WHITE else -TEMPO
        return score

    # ------------------------------------------------------------------ #
    #                          Move ordering                             #
    # ------------------------------------------------------------------ #

    def _orderedMoves(self, board: chess.Board, captures_only: bool = False, ply: int = 0):
        def key(m):
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                attacker = board.piece_type_at(m.from_square)
                return 1_000_000 + 10 * VALUES[victim] - VALUES[attacker]

            if m.promotion:
                return 900_000 + VALUES[m.promotion]

            # Killer moves
            if ply < 128:
                if m == self.killers[ply][0]:
                    return 800_000
                if m == self.killers[ply][1]:
                    return 790_000

            # History heuristic
            hist_key = (board.turn, m.from_square, m.to_square)
            hist_score = self.history.get(hist_key, 0)

            # PST delta
            pt = board.piece_type_at(m.from_square)
            if pt is not None and pt in PST:
                table = PST[pt]
                tsq = (chess.square_mirror(m.to_square)
                       if board.turn == chess.WHITE else m.to_square)
                fsq = (chess.square_mirror(m.from_square)
                       if board.turn == chess.WHITE else m.from_square)
                return hist_score + (table[tsq] - table[fsq])
            return hist_score

        if captures_only:
            moves = [m for m in board.legal_moves
                     if board.is_capture(m) or m.promotion]
        else:
            moves = list(board.legal_moves)

        moves.sort(key=key, reverse=True)
        return moves

    # ------------------------------------------------------------------ #
    #                          Quiescence                                #
    # ------------------------------------------------------------------ #

    def _quiesce(self, board, alpha, beta, ply):
        # FIXED: Catch checkmates/stalemates immediately so we don't return garbage scores
        if board.is_game_over():
            sign = 1 if board.turn == chess.WHITE else -1
            return sign * self.fromBoard(board, ply)

        in_check = board.is_check()
        sign = 1 if board.turn == chess.WHITE else -1
        
        if not in_check:
            stand_pat = sign * self.fromBoard(board, ply)
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            moves = self._orderedMoves(board, captures_only=True, ply=ply)
        else:
            # If in check, search all evasions
            moves = self._orderedMoves(board, captures_only=False, ply=ply)

        for move in moves:
            # Delta pruning (only when not in check)
            if not in_check and not move.promotion:
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                if stand_pat + VALUES[victim] + 200 < alpha:
                    continue

            board.push(move)
            score = -self._quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    # ------------------------------------------------------------------ #
    #                          Search                                    #
    # ------------------------------------------------------------------ #

    def _isQuiet(self, board, move):
        return not (board.is_capture(move) or board.gives_check(move)
                    or move.promotion)

    def _staticDrop(self, board, move, base, sign, ply):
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
        
        in_check = board.is_check()
        
        # Check extension
        if in_check:
            depth += 1

        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply)

        # --- NULL MOVE PRUNING ---
        # FIXED: Replaced has_non_pawn_material with pure bitwise check
        has_pieces = (board.occupied_co[board.turn] & ~board.pawns & ~board.kings) != 0
        if not in_check and depth >= 3 and has_pieces:
            board.push(chess.Move.null())
            score = -self._negamax(board, depth - 3, -beta, -beta + 1, ply + 1)
            board.pop()
            if score >= beta:
                return score

        sign = 1 if board.turn == chess.WHITE else -1
        base = sign * self.fromBoard(board, ply)

        best = float("-inf")
        moves = self._orderedMoves(board, ply=ply)
        
        for i, move in enumerate(moves):
            is_quiet = self._isQuiet(board, move)

            # Futility pruning at depth 1
            if depth == 1 and not in_check and is_quiet and ply > 0:
                if self._staticDrop(board, move, base, sign, ply):
                    continue

            # --- LATE MOVE REDUCTIONS (LMR) ---
            reduction = 0
            if depth >= 3 and i >= 4 and not in_check and is_quiet:
                reduction = 1 + (depth // 6)

            board.push(move)
            score = -self._negamax(board, depth - 1 - reduction, -beta, -alpha, ply + 1)
            
            # Re-search at full depth if reduced search beats alpha
            if reduction > 0 and score > alpha and score < beta:
                score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            
            board.pop()

            if score > best:
                best = score
                
            if score > alpha:
                alpha = score
                
            if alpha >= beta:
                if is_quiet:
                    if ply < 128:
                        if self.killers[ply][0] != move:
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = move
                    hist_key = (board.turn, move.from_square, move.to_square)
                    self.history[hist_key] = self.history.get(hist_key, 0) + depth * depth
                break

        return base if best == float("-inf") else best

    def checkMoves(self, board: chess.Board, depth: int | None = None):
        depth = depth or self.DEPTH
        self.killers = [[None, None] for _ in range(128)]
        self.history.clear()
        
        best_score = float("-inf")
        candidates = []

        for move in self._orderedMoves(board):
            board.push(move)
            score = -self._negamax(board, depth - 1, float("-inf"), -(best_score - 1), 1)
            board.pop()

            if score > best_score:
                best_score, candidates = score, [move]
            elif score == best_score:
                candidates.append(move)

        return best_score, (random.choice(candidates) if candidates else None)