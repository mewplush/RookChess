import chess

from engine import RandomEngine


def play_game(white, black, verbose=True):
    board = chess.Board()
    players = {chess.WHITE: white, chess.BLACK: black}

    while not board.is_game_over(claim_draw=True):
        color = board.turn
        engine = players[color]
        move = engine.choose_move(board)
        san = board.san(move)
        number = board.fullmove_number
        board.push(move)

        if verbose:
            prefix = f"{number}." if color == chess.WHITE else f"{number}..."
            print(f"{prefix} {san} ({engine.name})")

    return board


if __name__ == "__main__":
    white = RandomEngine("Bot 1")
    black = RandomEngine("Bot 2")

    board = play_game(white, black)

    outcome = board.outcome(claim_draw=True)
    print()
    print(board)
    print()
    print(f"Result: {board.result(claim_draw=True)} ({outcome.termination.name})")