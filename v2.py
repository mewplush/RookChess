import random

import chess
from RookChessV2 import evaluator


class RookEngine:
    def __init__(self, name="RandomBot"):
        self.ev = evaluator.Evaluator()
        self.name = name

    def choose_move(self, board: chess.Board) -> chess.Move:
       _, move = self.ev.checkMoves(board, self.ev.DEPTH)
       return move