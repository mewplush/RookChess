import io
import queue
import threading

import chess
import chess.svg
import pygame

import v1, v2
import evalbar

from sounds import Sounds

BOT = v1.RandomEngine

SQ = 80
BOARD = SQ * 8
BAR = 24                     # evaluation bar width
PANEL = 300
WIDTH, HEIGHT = BOARD + BAR + PANEL, BOARD
PX = BOARD + BAR + 24        # left edge of panel content
INNER = PANEL - 48           # width of panel content
MOVE_ROWS = 10

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)
PANEL_BG = (38, 36, 33)
TEXT = (232, 232, 232)
MUTED = (150, 148, 144)
ACCENT = (129, 182, 76)
BUTTON = (62, 60, 56)
BUTTON_HOVER = (84, 82, 77)
BAR_WHITE = (236, 236, 236)
BAR_BLACK = (28, 27, 25)

MODES = ["Bot vs Bot", "You vs Bot", "Bot vs You"]
PROMOTIONS = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
PIECE_SCALE = 1.6  # fraction of the square the full 45x45 SVG canvas fills


def fallback_piece(piece, font):
    image = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
    fill, ink = ((245, 245, 245), (30, 30, 30)) if piece.color else ((40, 40, 40), (245, 245, 245))
    center = (SQ // 2, SQ // 2)
    pygame.draw.circle(image, fill, center, SQ // 2 - 10)
    pygame.draw.circle(image, ink, center, SQ // 2 - 10, 3)
    label = font.render(piece.symbol().upper(), True, ink)
    image.blit(label, label.get_rect(center=center))
    return image


def load_piece(piece, font):
    try:
        svg = chess.svg.piece(piece, size=SQ)
        image = pygame.image.load(io.BytesIO(svg.encode()), "piece.svg").convert_alpha()
        big = int(SQ * PIECE_SCALE)
        image = pygame.transform.smoothscale(image, (big, big))
        image = image.subsurface(image.get_bounding_rect()).copy()
        if max(image.get_size()) > SQ - 6:  # prevent clipping
            k = (SQ - 6) / max(image.get_size())
            image = pygame.transform.smoothscale(
                image, (int(image.get_width() * k), int(image.get_height() * k)))
        out = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
        out.blit(image, image.get_rect(center=(SQ // 2, SQ // 2)))
        if pygame.mask.from_surface(out).count() < 100:
            raise ValueError("blank svg")
        return out
    except Exception:
        return fallback_piece(piece, font)


def load_pieces(font):
    images = {}
    for color in (chess.WHITE, chess.BLACK):
        for piece_type in chess.PIECE_TYPES:
            piece = chess.Piece(piece_type, color)
            images[piece.symbol()] = load_piece(piece, font)
    return images


class App:
    def __init__(self):
        pygame.init()
        self.sounds = Sounds()
        pygame.display.set_caption("Chess")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.small = pygame.font.SysFont("arial", 13)
        self.coord = pygame.font.SysFont("arial", 13, bold=True)
        self.font = pygame.font.SysFont("arial", 15)
        self.bold = pygame.font.SysFont("arial", 16, bold=True)
        self.title = pygame.font.SysFont("arial", 28, bold=True)

        self.images = load_pieces(pygame.font.SysFont("arial", 36, bold=True))
        self.tints = {
            "last": self.make_tint((205, 210, 106, 120)),
            "select": self.make_tint((20, 85, 30, 110)),
            "check": self.make_tint((220, 50, 50, 160)),
        }
        self.dot = self.make_marker(ring=False)
        self.ring = self.make_marker(ring=True)

        self.delay = 700
        self.mode = 0

        # Engine searches run off the Pygame thread. The worker owns all calls
        # to choose_move(); the UI thread only receives completed results.
        self._worker_condition = threading.Condition()
        self._pending_search = None       # At most one queued (latest) search.
        self._worker_shutdown = False
        self._worker_thread = threading.Thread(
            target=self._engine_worker,
            name="rookchess-engine",
            daemon=True,
        )
        self._worker_thread.start()

        self._results = queue.Queue()
        self._next_request_id = 0
        self._game_version = 0
        self._thinking_request = None
        self._ready_bot_move = None
        self.engine_error = None
        self.running = True

        w = (INNER - 10) // 2
        self.buttons = {
            "pause": pygame.Rect(PX, 452, w, 38),
            "new": pygame.Rect(PX + w + 10, 452, w, 38),
            "flip": pygame.Rect(PX, 498, w, 38),
            "mode": pygame.Rect(PX + w + 10, 498, w, 38),
        }
        self.actions = {
            "pause": self.toggle_pause,
            "new": self.new_game,
            "flip": self.flip,
            "mode": self.next_mode,
        }
        self.keys = {
            pygame.K_SPACE: self.toggle_pause,
            pygame.K_n: self.new_game,
            pygame.K_f: self.flip,
            pygame.K_m: self.next_mode,
            pygame.K_u: self.undo,
            pygame.K_EQUALS: self.faster,
            pygame.K_PLUS: self.faster,
            pygame.K_KP_PLUS: self.faster,
            pygame.K_MINUS: self.slower,
            pygame.K_KP_MINUS: self.slower,
            pygame.K_s: self.sounds.toggle,
        }
        self.new_game()
        self.bar_pos = 0.5

    @staticmethod
    def make_tint(color):
        surface = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
        surface.fill(color)
        return surface

    @staticmethod
    def make_marker(ring):
        surface = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
        center = (SQ // 2, SQ // 2)
        if ring:
            pygame.draw.circle(surface, (20, 20, 20, 50), center, SQ // 2 - 2, 7)
        else:
            pygame.draw.circle(surface, (20, 20, 20, 50), center, 12)
        return surface

    # ---- game state -------------------------------------------------------

    def new_game(self):
        self._invalidate_engine_work()
        white, black = {
            0: (BOT("IDontKnowHowToPlayChess"), v2.RookEngine("RookEngine")),
            1: (None, BOT("Bot")),
            2: (BOT("Bot"), None),
        }[self.mode]
        self.players = {chess.WHITE: white, chess.BLACK: black}
        self.board = chess.Board()
        self.san = []
        self.evals = [0]          # centipawns after each ply (index 0 = start)
        self.last_move = None
        self.selected = None
        self.targets = set()
        self.promotion = None
        self.outcome = None
        # Start the history graph from the real position evaluation, not 0.
        # evalbar.evaluate() delegates to the same evaluator used by RookChess.
        self.evals[0] = self.score_position()
        self.paused = False
        self.flipped = self.mode == 2
        self.last_move_time = pygame.time.get_ticks()

    def toggle_pause(self):
        self.paused = not self.paused

    def flip(self):
        self.flipped = not self.flipped

    def next_mode(self):
        self.mode = (self.mode + 1) % len(MODES)
        self.new_game()

    def faster(self):
        self.delay = max(50, self.delay - 100)

    def slower(self):
        self.delay = min(2000, self.delay + 100)

    def human_to_move(self):
        return self.players[self.board.turn] is None

    def undo(self):
        """Take back the last move (or the last full round vs. a bot)."""
        if not self.board.move_stack:
            return
        self._invalidate_engine_work()
        self.pop_ply()
        if self.mode != 0:
            while self.board.move_stack and not self.human_to_move():
                self.pop_ply()
        self.last_move = self.board.peek() if self.board.move_stack else None
        self.outcome = self.board.outcome(claim_draw=True)
        self.selected = None
        self.targets = set()
        self.promotion = None
        self.last_move_time = pygame.time.get_ticks()

    def pop_ply(self):
        self.board.pop()
        self.san.pop()
        self.evals.pop()

    def current_eval(self):
        return self.evals[-1]

    def score_position(self):
        """Centipawn score; honours claimed draws (repetition, 50-move rule)."""
        if self.outcome and self.outcome.winner is None:
            return 0
        return evalbar.evaluate(self.board)

    # ---- geometry ---------------------------------------------------------

    def sq_to_xy(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col = 7 - f if self.flipped else f
        row = r if self.flipped else 7 - r
        return col * SQ, row * SQ

    def xy_to_sq(self, pos):
        col, row = pos[0] // SQ, pos[1] // SQ
        f = 7 - col if self.flipped else col
        r = row if self.flipped else 7 - row
        return chess.square(f, r)

    @staticmethod
    def promotion_rect():
        return pygame.Rect((BOARD - 4 * SQ) // 2, (BOARD - SQ) // 2, 4 * SQ, SQ)

    # ---- moves ------------------------------------------------------------

    def play(self, move):
        self._invalidate_engine_work()
        capture = self.board.is_capture(move)
        castle = self.board.is_castling(move)
        self.san.append(self.board.san(move))
        self.board.push(move)
        self.last_move = move
        self.selected = None
        self.targets = set()
        self.outcome = self.board.outcome(claim_draw=True)
        self.evals.append(self.score_position())
        self.last_move_time = pygame.time.get_ticks()

        if self.outcome:
            self.sounds.play("draw" if self.outcome.winner is None else "win")
        elif self.board.is_check():
            self.sounds.play("check")
        elif move.promotion:
            self.sounds.play("promote")
        elif capture:
            self.sounds.play("capture")
        elif castle:
            self.sounds.play("castle")
        else:
            self.sounds.play("move")

    def human_turn(self):
        return not self.outcome and self.human_to_move()

    # ---- input ------------------------------------------------------------

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            action = self.keys.get(event.key)
            if action:
                action()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.handle_click(event.pos)

    def handle_click(self, pos):
        if pos[0] >= BOARD:
            for name, rect in self.buttons.items():
                if rect.collidepoint(pos):
                    self.actions[name]()
                    break
        elif self.promotion:
            self.click_promotion(pos)
        elif self.human_turn():
            self.click_square(self.xy_to_sq(pos))

    def click_square(self, sq):
        if self.selected is not None:
            moves = [
                m for m in self.board.legal_moves
                if m.from_square == self.selected and m.to_square == sq
            ]
            if len(moves) == 1:
                self.play(moves[0])
                return
            if moves:
                self.promotion = (self.selected, sq)
                return

        piece = self.board.piece_at(sq)
        if piece and piece.color == self.board.turn:
            self.selected = sq
            self.targets = {m.to_square for m in self.board.legal_moves if m.from_square == sq}
        else:
            self.selected = None
            self.targets = set()

    def click_promotion(self, pos):
        rect = self.promotion_rect()
        if rect.collidepoint(pos):
            start, end = self.promotion
            piece_type = PROMOTIONS[(pos[0] - rect.x) // SQ]
            self.promotion = None
            self.play(chess.Move(start, end, promotion=piece_type))
        else:
            self.promotion = None

    # ---- update -----------------------------------------------------------

    def animate(self):
        target = evalbar.eval_fraction(self.current_eval())
        self.bar_pos += (target - self.bar_pos) * 0.15

    def _invalidate_engine_work(self):
        """Make results from the previous board position unusable.

        Python cannot safely kill a thread that is already inside choose_move().
        Instead, the worker is allowed to finish, its result is discarded, and
        the single pending slot is replaced by the newest requested position.
        """
        self._game_version += 1
        self._thinking_request = None
        self._ready_bot_move = None
        self.engine_error = None
        with self._worker_condition:
            self._pending_search = None
            self._worker_condition.notify()

    def _engine_worker(self):
        """Background worker. It never reads or writes Pygame/UI state."""
        while True:
            with self._worker_condition:
                while self._pending_search is None and not self._worker_shutdown:
                    self._worker_condition.wait()
                if self._worker_shutdown:
                    return
                task = self._pending_search
                self._pending_search = None

            request_id, game_version, engine, board_snapshot = task
            try:
                # The engine receives a private board copy, never self.board.
                move = engine.choose_move(board_snapshot)
                error = None
            except Exception as exc:
                move = None
                error = f"{type(exc).__name__}: {exc}"

            self._results.put((request_id, game_version, move, error))

    def _request_bot_move(self, engine):
        self._next_request_id += 1
        request_id = self._next_request_id
        game_version = self._game_version
        board_snapshot = self.board.copy(stack=True)

        self._thinking_request = request_id
        self.engine_error = None
        task = (request_id, game_version, engine, board_snapshot)
        with self._worker_condition:
            # Replacing this slot prevents a backlog of obsolete positions.
            self._pending_search = task
            self._worker_condition.notify()

    def _poll_engine_results(self):
        """Apply worker results only on the main/UI thread."""
        while True:
            try:
                request_id, game_version, move, error = self._results.get_nowait()
            except queue.Empty:
                break

            # A new game, undo, or move may have made this result stale.
            if request_id != self._thinking_request:
                continue
            self._thinking_request = None
            if game_version != self._game_version:
                continue

            if error:
                self.engine_error = f"{error}"
                self.last_move_time = pygame.time.get_ticks()
                continue

            if isinstance(move, str):
                try:
                    move = chess.Move.from_uci(move)
                except ValueError:
                    move = None

            if move is None or move not in self.board.legal_moves:
                self.engine_error = "Engine returned invalid move"
                self.last_move_time = pygame.time.get_ticks()
                continue

            # Keep the move pending while paused; apply it after Resume.
            self._ready_bot_move = (request_id, game_version, move)
            self.engine_error = None

    def update(self):
        self._poll_engine_results()

        if self.outcome or self.promotion:
            return

        if self.paused:
            return

        # A completed move is applied on the UI thread, never in the worker.
        if self._ready_bot_move is not None:
            request_id, game_version, move = self._ready_bot_move
            self._ready_bot_move = None
            if (game_version == self._game_version
                    and request_id == self._next_request_id
                    and not self.human_to_move()
                    and move in self.board.legal_moves):
                self.play(move)
            return

        engine = self.players[self.board.turn]
        if engine is None or self._thinking_request is not None:
            return

        if pygame.time.get_ticks() - self.last_move_time >= self.delay:
            self._request_bot_move(engine)

    def shutdown(self):
        """Ask the daemon worker to exit after its current search returns."""
        with self._worker_condition:
            self._worker_shutdown = True
            self._pending_search = None
            self._worker_condition.notify_all()

    # ---- drawing ----------------------------------------------------------

    def write(self, text, font, color, pos, right=False):
        surf = font.render(text, True, color)
        rect = surf.get_rect(topright=pos) if right else surf.get_rect(topleft=pos)
        self.screen.blit(surf, rect)

    def tint(self, name, sq):
        self.screen.blit(self.tints[name], self.sq_to_xy(sq))

    def player_name(self, color):
        engine = self.players[color]
        return engine.name if engine else "You"

    def status(self):
        if self.outcome:
            reason = self.outcome.termination.name.replace("_", " ").title()
            if self.outcome.winner is None:
                return "Draw", reason
            return ("White wins" if self.outcome.winner else "Black wins"), reason
        side = "White" if self.board.turn else "Black"
        if self.paused:
            detail = "Paused"
        elif self._thinking_request is not None:
            detail = "Thinking..."
        elif self._ready_bot_move is not None:
            detail = "Move ready"
        elif self.engine_error:
            detail = self.engine_error.removeprefix('AttributeError: ')
        else:
            detail = "Check" if self.board.is_check() else ""
        return f"{side} to move", detail

    def draw_board(self):
        for sq in chess.SQUARES:
            x, y = self.sq_to_xy(sq)
            f, r = chess.square_file(sq), chess.square_rank(sq)
            light = (f + r) % 2 == 1
            pygame.draw.rect(self.screen, LIGHT if light else DARK, (x, y, SQ, SQ))
            ink = DARK if light else LIGHT
            if x == 0:
                self.write(str(r + 1), self.coord, ink, (x + 4, y + 3))
            if y == BOARD - SQ:
                self.write(chess.FILE_NAMES[f], self.coord, ink, (x + SQ - 11, y + SQ - 18))

        if self.last_move:
            self.tint("last", self.last_move.from_square)
            self.tint("last", self.last_move.to_square)
        if self.selected is not None:
            self.tint("select", self.selected)
        if self.board.is_check():
            self.tint("check", self.board.king(self.board.turn))

        for sq in self.targets:
            marker = self.ring if self.board.piece_at(sq) else self.dot
            self.screen.blit(marker, self.sq_to_xy(sq))

        for sq, piece in self.board.piece_map().items():
            self.screen.blit(self.images[piece.symbol()], self.sq_to_xy(sq))

    def draw_promotion(self):
        dim = pygame.Surface((BOARD, BOARD), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 130))
        self.screen.blit(dim, (0, 0))
        rect = self.promotion_rect()
        pygame.draw.rect(self.screen, (20, 20, 20), rect.inflate(16, 16), border_radius=10)
        pygame.draw.rect(self.screen, (235, 235, 235), rect, border_radius=6)
        for i, piece_type in enumerate(PROMOTIONS):
            symbol = chess.Piece(piece_type, self.board.turn).symbol()
            self.screen.blit(self.images[symbol], (rect.x + i * SQ, rect.y))

    def draw_eval_bar(self):
        """Vertical bar: White's share is on the side White plays from."""
        pygame.draw.rect(self.screen, BAR_BLACK, (BOARD, 0, BAR, HEIGHT))
        white_h = round(HEIGHT * self.bar_pos)
        top = 0 if self.flipped else HEIGHT - white_h
        pygame.draw.rect(self.screen, BAR_WHITE, (BOARD, top, BAR, white_h))
        pygame.draw.line(self.screen, (120, 118, 114),
                         (BOARD, HEIGHT // 2), (BOARD + BAR - 1, HEIGHT // 2), 2)

    def draw_graph(self, rect):
        """Evaluation history over the game (up = better for White)."""
        pygame.draw.rect(self.screen, (28, 27, 25), rect, border_radius=6)
        mid = rect.centery
        pygame.draw.line(self.screen, (70, 68, 64), (rect.left + 4, mid), (rect.right - 5, mid))
        n = len(self.evals)
        if n < 2:
            return
        points = []
        for i, cp in enumerate(self.evals):
            x = rect.left + 4 + (rect.width - 8) * i / (n - 1)
            y = rect.bottom - 4 - (rect.height - 8) * evalbar.eval_fraction(cp)
            points.append((x, y))
        pygame.draw.lines(self.screen, ACCENT, False, points, 2)

    def draw_panel(self):
        pygame.draw.rect(self.screen, PANEL_BG, (BOARD + BAR, 0, PANEL, HEIGHT))
        x = PX

        self.write("Chess", self.title, TEXT, (x, 18))

        for i, color in enumerate((chess.WHITE, chess.BLACK)):
            y = 68 + i * 30
            center = (x + 8, y + 10)
            pygame.draw.circle(self.screen, (245, 245, 245) if color else (20, 20, 20), center, 8)
            pygame.draw.circle(self.screen, MUTED, center, 8, 1)
            active = color == self.board.turn and not self.outcome
            self.write(
                self.player_name(color),
                self.bold if active else self.font,
                TEXT if active else MUTED,
                (x + 26, y),
            )

        headline, detail = self.status()
        self.write(headline, self.bold, ACCENT, (x, 138))
        self.write(detail, self.font, MUTED, (x, 160))

        self.write("Moves", self.bold, MUTED, (x, 196))
        rows = [(i // 2 + 1, self.san[i:i + 2]) for i in range(0, len(self.san), 2)]
        for n, (number, pair) in enumerate(rows[-MOVE_ROWS:]):
            y = 222 + n * 22
            self.write(f"{number}.", self.font, MUTED, (x, y))
            self.write(pair[0], self.font, TEXT, (x + 40, y))
            if len(pair) > 1:
                self.write(pair[1], self.font, TEXT, (x + 130, y))

        labels = {
            "pause": "Resume" if self.paused else "Pause",
            "new": "New game",
            "flip": "Flip board",
            "mode": MODES[self.mode],
        }
        mouse = pygame.mouse.get_pos()
        for name, rect in self.buttons.items():
            color = BUTTON_HOVER if rect.collidepoint(mouse) else BUTTON
            pygame.draw.rect(self.screen, color, rect, border_radius=8)
            label = self.font.render(labels[name], True, TEXT)
            self.screen.blit(label, label.get_rect(center=rect.center))

        cp = self.current_eval()
        self.write("Evaluation", self.bold, MUTED, (x, 548))
        self.write(evalbar.format_eval(cp), self.bold, TEXT, (x + INNER, 548), right=True)
        self.draw_graph(pygame.Rect(x, 572, INNER, 30))

        self.write("Space pause   N new   F flip   M mode", self.small, MUTED, (x, 610))
        self.write("U undo   +/- speed   S sound", self.small, MUTED, (x, 625))

    def draw(self):
        self.draw_board()
        if self.promotion:
            self.draw_promotion()
        self.draw_eval_bar()
        self.draw_panel()
        pygame.display.flip()

    def run(self):
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.update()
                self.animate()
                self.draw()
                self.clock.tick(60)
        finally:
            self.shutdown()
            pygame.quit()


if __name__ == "__main__":
    App().run()