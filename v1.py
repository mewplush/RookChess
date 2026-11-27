import random

import chess, RookChessV1
from RookChessV1 import evaluator


class RandomEngine:
    def __init__(self, name="RandomBot"):
        self.ev = evaluator.Evaluator()
        self.name = name

    def choose_move(self, board: chess.Board) -> chess.Move:
       _, move = self.ev.checkMoves(board, self.ev.DEPTH)
       return move