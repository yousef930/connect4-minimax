"""
Connect 4  -  Human vs Minimax AI
=================================
Run the graphical version :  python connect-4-game.py
Run the console version   :  python connect-4-game.py --console

The file is organised in 5 sections:
    1. Game Configuration
    2. Board Management
    3. Scoring Algorithms
    4. Minimax Algorithm
    5. Main Game Loop  (GUI + console)
"""
import math
import queue
import random
import sys
import threading
import time

# ---------------------------------------------------------
# 1. GAME CONFIGURATION AND CONSTANTS
# ---------------------------------------------------------
ROW_COUNT = 6
COLUMN_COUNT = 7

PLAYER_PIECE = 'X'
AI_PIECE = 'O'
EMPTY = '-'

WINDOW_LENGTH = 4

# Difficulty levels.
#   depth   : how many moves ahead the AI calculates.
#   mistake : chance (0-1) that the AI plays a random move (makes it beatable).
DIFFICULTY_LEVELS = {
    "Easy":   {"depth": 2, "mistake": 0.30},
    "Medium": {"depth": 4, "mistake": 0.05},
    "Hard":   {"depth": 6, "mistake": 0.0},
    "Expert": {"depth": 7, "mistake": 0.0},
}
DEFAULT_DIFFICULTY = "Medium"

# Heuristic weights (all used by the scoring section).
WIN_SCORE = 1_000_000          # Terminal win. Bigger than any heuristic value.
SCORE_THREE = 50               # 3 in a window + 1 empty
SCORE_TWO = 10                 # 2 in a window + 2 empty
SCORE_BLOCK_THREE = 80         # Opponent has 3 + 1 empty -> must be handled
SCORE_BLOCK_TWO = 8            # Opponent has 2 + 2 empty
SCORE_CENTER = 6               # Per piece in the center column

# GUI look & feel
CELL_SIZE = 88
BOARD_PAD = 16
COLORS = {
    "bg": "#0f172a",
    "panel": "#1e293b",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "board": "#2563eb",
    "board_dark": "#1d4ed8",
    "board_edge": "#1e3a8a",
    "hole": "#0b1220",
    "hole_hover": "#18253d",
    "player": "#ef4444",
    "player_dark": "#b91c1c",
    "ai": "#facc15",
    "ai_dark": "#a16207",
    "win": "#ffffff",
    "good": "#4ade80",
    "bad": "#f87171",
    "info": "#38bdf8",
}

# Columns are searched from the center outwards: it makes alpha-beta pruning
# far more effective and gives the AI a natural preference for the center.
COLUMN_ORDER = sorted(range(COLUMN_COUNT), key=lambda c: abs(c - COLUMN_COUNT // 2))

# ---------------------------------------------------------
# 2. BOARD MANAGEMENT FUNCTIONS
# ---------------------------------------------------------
# Row 0 is the BOTTOM row of the board (gravity pulls pieces to row 0).


def create_board():
    """Creates an empty ROW_COUNT x COLUMN_COUNT grid."""
    return [[EMPTY for _ in range(COLUMN_COUNT)] for _ in range(ROW_COUNT)]


def drop_piece(board, row, col, piece):
    """Places a piece at the given location."""
    board[row][col] = piece


def undo_piece(board, row, col):
    """Removes a piece (used by Minimax to take a move back without copying)."""
    board[row][col] = EMPTY


def is_valid_location(board, col):
    """True if the column exists and still has room (top row is empty)."""
    return 0 <= col < COLUMN_COUNT and board[ROW_COUNT - 1][col] == EMPTY


def get_next_open_row(board, col):
    """Lowest empty row in a column (simulates gravity). None if column is full."""
    for r in range(ROW_COUNT):
        if board[r][col] == EMPTY:
            return r
    return None


def get_valid_locations(board):
    """Playable columns, ordered center-first."""
    return [c for c in COLUMN_ORDER if is_valid_location(board, c)]


def opponent_of(piece):
    return AI_PIECE if piece == PLAYER_PIECE else PLAYER_PIECE


def print_board(board):
    """Prints the board to the console (row 0 at the bottom)."""
    print("\n  " + "   ".join(str(c + 1) for c in range(COLUMN_COUNT)))
    print("+" + "---+" * COLUMN_COUNT)
    for row in reversed(board):
        print("| " + " | ".join(" " if x == EMPTY else x for x in row) + " |")
        print("+" + "---+" * COLUMN_COUNT)


def _build_windows():
    """Pre-computes every group of 4 consecutive cells on the board."""
    windows = []
    for r in range(ROW_COUNT):
        for c in range(COLUMN_COUNT):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r = r + dr * (WINDOW_LENGTH - 1)
                end_c = c + dc * (WINDOW_LENGTH - 1)
                if 0 <= end_r < ROW_COUNT and 0 <= end_c < COLUMN_COUNT:
                    windows.append(tuple((r + dr * i, c + dc * i)
                                         for i in range(WINDOW_LENGTH)))
    return windows


ALL_WINDOWS = _build_windows()


def is_winning_drop(board, row, col, piece):
    """
    Fast win check: only looks at lines passing through the piece that was
    just placed at (row, col) instead of scanning the whole board.
    """
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            r, c = row + dr * sign, col + dc * sign
            while 0 <= r < ROW_COUNT and 0 <= c < COLUMN_COUNT and board[r][c] == piece:
                count += 1
                r += dr * sign
                c += dc * sign
        if count >= WINDOW_LENGTH:
            return True
    return False


def get_winning_cells(board, piece):
    """Returns the 4 (row, col) cells that form a win for `piece`, or None."""
    for window in ALL_WINDOWS:
        if all(board[r][c] == piece for r, c in window):
            return window
    return None


def winning_move(board, piece):
    """True if `piece` has 4 connected pieces anywhere on the board."""
    return get_winning_cells(board, piece) is not None


def is_board_full(board):
    return all(board[ROW_COUNT - 1][c] != EMPTY for c in range(COLUMN_COUNT))


def is_terminal_node(board):
    """Game has ended: somebody won or the board is full (draw)."""
    return (winning_move(board, PLAYER_PIECE) or winning_move(board, AI_PIECE)
            or is_board_full(board))


# ---------------------------------------------------------
# 3. SCORING ALGORITHMS (HEURISTICS)
# ---------------------------------------------------------


def evaluate_window(window, piece):
    """
    Scores one group of 4 cells from the point of view of `piece`.
    The score is symmetric: good for `piece` = positive, good for the
    opponent = negative, so the AI attacks AND defends with equal care.
    """
    opp_piece = opponent_of(piece)
    mine = window.count(piece)
    theirs = window.count(opp_piece)
    empty = window.count(EMPTY)

    if mine == 4:
        return WIN_SCORE
    if theirs == 4:
        return -WIN_SCORE
    if mine == 3 and empty == 1:
        return SCORE_THREE
    if mine == 2 and empty == 2:
        return SCORE_TWO
    if theirs == 3 and empty == 1:
        return -SCORE_BLOCK_THREE
    if theirs == 2 and empty == 2:
        return -SCORE_BLOCK_TWO
    return 0


def score_position(board, piece):
    """
    Heuristic value of the whole board for `piece`
    (positive = good for `piece`, negative = good for the opponent).
    """
    opp_piece = opponent_of(piece)

    # Center column control is the strongest strategic feature in Connect 4.
    center_col = COLUMN_COUNT // 2
    center_array = [row[center_col] for row in board]
    score = (center_array.count(piece) - center_array.count(opp_piece)) * SCORE_CENTER

    for window in ALL_WINDOWS:
        cells = [board[r][c] for r, c in window]
        score += evaluate_window(cells, piece)

    return score


# ---------------------------------------------------------
# 4. MINIMAX ALGORITHM (with Alpha-Beta pruning)
# ---------------------------------------------------------


def minimax(board, depth, alpha, beta, maximizingPlayer, last_move=None):
    """
    Minimax with alpha-beta pruning.
    Returns (best_column, score) from the AI's point of view.

    * The board is modified in place and restored (no deepcopy) -> much faster.
    * `last_move` = (row, col, piece) of the move that led here, used for a
      fast terminal check.
    * Faster wins / slower losses are preferred by adding `depth` to the score.
    """
    # --- Terminal checks -------------------------------------------------
    if last_move is not None:
        row, col, piece = last_move
        if is_winning_drop(board, row, col, piece):
            if piece == AI_PIECE:
                return None, WIN_SCORE + depth      # AI wins (sooner = better)
            return None, -WIN_SCORE - depth         # Player wins (later = better)

    valid_locations = get_valid_locations(board)
    if not valid_locations:
        return None, 0                              # Draw

    if depth == 0:
        return None, score_position(board, AI_PIECE)

    # --- Maximizing player (AI) -----------------------------------------
    if maximizingPlayer:
        value = -math.inf
        column = valid_locations[0]
        for col in valid_locations:
            row = get_next_open_row(board, col)
            drop_piece(board, row, col, AI_PIECE)
            new_score = minimax(board, depth - 1, alpha, beta, False,
                                (row, col, AI_PIECE))[1]
            undo_piece(board, row, col)

            if new_score > value:
                value = new_score
                column = col
            alpha = max(alpha, value)
            if alpha >= beta:
                break                               # Beta cut-off
        return column, value

    # --- Minimizing player (Human) --------------------------------------
    value = math.inf
    column = valid_locations[0]
    for col in valid_locations:
        row = get_next_open_row(board, col)
        drop_piece(board, row, col, PLAYER_PIECE)
        new_score = minimax(board, depth - 1, alpha, beta, True,
                            (row, col, PLAYER_PIECE))[1]
        undo_piece(board, row, col)

        if new_score < value:
            value = new_score
            column = col
        beta = min(beta, value)
        if alpha >= beta:
            break                                   # Alpha cut-off
    return column, value


def get_best_move(board, difficulty=DEFAULT_DIFFICULTY):
    """
    Entry point used by the game loops: picks the AI column for the chosen
    difficulty. Works on a private copy so it is safe to call from a thread.
    """
    level = DIFFICULTY_LEVELS[difficulty]
    work_board = [row[:] for row in board]
    valid = get_valid_locations(work_board)
    if not valid:
        return None

    if random.random() < level["mistake"]:
        return random.choice(valid)

    col, _ = minimax(work_board, level["depth"], -math.inf, math.inf, True)
    return col


# ---------------------------------------------------------
# 5. MAIN GAME LOOP
# ---------------------------------------------------------
# 5a. Console version
# ---------------------------------------------------------


def choose_difficulty_console():
    names = list(DIFFICULTY_LEVELS)
    print("Choose difficulty:")
    for i, name in enumerate(names, 1):
        print(f"  {i}) {name}")
    while True:
        answer = input(f"Your choice [default {DEFAULT_DIFFICULTY}]: ").strip()
        if answer == "":
            return DEFAULT_DIFFICULTY
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        print("Please enter one of the numbers above.")


def play_console():
    board = create_board()
    difficulty = choose_difficulty_console()
    turn = random.choice([PLAYER_PIECE, AI_PIECE])

    print("\n=== CONNECT 4 CONSOLE GAME ===")
    print(f"You are '{PLAYER_PIECE}', the AI is '{AI_PIECE}'. Type 'q' to quit.")
    print(f"{'You start!' if turn == PLAYER_PIECE else 'AI starts!'}")
    print_board(board)

    while True:
        if turn == PLAYER_PIECE:
            user_input = input(f"Your turn (column 1-{COLUMN_COUNT}): ").strip().lower()
            if user_input in ("q", "quit", "exit"):
                print("Bye!")
                return
            if not (user_input.isascii() and user_input.isdigit()):
                print("Please enter a valid number.")
                continue
            col = int(user_input) - 1
            if not 0 <= col < COLUMN_COUNT:
                print(f"Column must be between 1 and {COLUMN_COUNT}.")
                continue
            if not is_valid_location(board, col):
                print("That column is full. Pick another one.")
                continue
        else:
            print("AI is thinking...")
            col = get_best_move(board, difficulty)
            print(f"AI plays column {col + 1}")

        row = get_next_open_row(board, col)
        drop_piece(board, row, col, turn)
        print_board(board)

        if is_winning_drop(board, row, col, turn):
            print("CONGRATULATIONS! YOU WIN!" if turn == PLAYER_PIECE
                  else "GAME OVER. THE AI WINS!")
            break
        if is_board_full(board):
            print("It's a DRAW!")
            break
        turn = opponent_of(turn)

    print("Game Finished.")


# ---------------------------------------------------------
# 5b. Graphical version (tkinter - ships with Python)
# ---------------------------------------------------------


def play_gui():
    import tkinter as tk
    from tkinter import ttk

    try:  # Crisp rendering on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    C = COLORS
    CELL = CELL_SIZE
    RADIUS = CELL * 0.40
    BX0, BY0 = BOARD_PAD, CELL + BOARD_PAD          # top-left of the board
    CANVAS_W = COLUMN_COUNT * CELL + 2 * BOARD_PAD
    CANVAS_H = (ROW_COUNT + 1) * CELL + 2 * BOARD_PAD
    PIECE_COLORS = {
        PLAYER_PIECE: (C["player"], C["player_dark"]),
        AI_PIECE: (C["ai"], C["ai_dark"]),
    }

    def cell_center(row, col):
        x = BX0 + col * CELL + CELL / 2
        y = BY0 + (ROW_COUNT - 1 - row) * CELL + CELL / 2
        return x, y

    def hole_polygon(x0, y0, x1, y1, cx, cy, r, steps=40):
        """A square with a circular hole, as one polygon (joined by a zero-width slit)."""
        start = math.radians(225)
        pts = [x0, y0, x1, y0, x1, y1, x0, y1, x0, y0]
        for i in range(steps + 1):
            a = start - 2 * math.pi * i / steps
            pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
        pts += [x0, y0]
        return pts

    class Connect4App:
        def __init__(self, root):
            self.root = root
            root.title("Connect 4 - Minimax AI")
            root.configure(bg=C["bg"])
            root.resizable(False, False)

            self.scores = {"player": 0, "ai": 0, "draw": 0}
            self.next_starter = PLAYER_PIECE
            self.game_id = 0
            self.hover_col = COLUMN_COUNT // 2
            self.blink_job = None

            self.build_widgets()
            self.build_board_canvas()
            self.bind_events()
            self.new_game()

        # ---------------- UI construction ----------------
        def build_widgets(self):
            style = ttk.Style()
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass
            style.configure("TCombobox", fieldbackground=C["panel"], background=C["panel"],
                            foreground=C["text"], arrowcolor=C["text"], bordercolor=C["panel"])
            style.map("TCombobox", fieldbackground=[("readonly", C["panel"])],
                      foreground=[("readonly", C["text"])])
            self.root.option_add("*TCombobox*Listbox.background", C["panel"])
            self.root.option_add("*TCombobox*Listbox.foreground", C["text"])

            tk.Label(self.root, text="CONNECT 4", bg=C["bg"], fg=C["text"],
                     font=("Segoe UI", 24, "bold")).pack(pady=(14, 0))
            tk.Label(self.root, text="You (red)  vs  Minimax AI (yellow)", bg=C["bg"],
                     fg=C["muted"], font=("Segoe UI", 10)).pack()

            # Scoreboard
            board_frame = tk.Frame(self.root, bg=C["bg"])
            board_frame.pack(pady=10)
            self.score_labels = {}
            for key, title, color in (("player", "YOU", C["player"]),
                                      ("draw", "DRAWS", C["muted"]),
                                      ("ai", "AI", C["ai"])):
                card = tk.Frame(board_frame, bg=C["panel"], padx=22, pady=6)
                card.pack(side="left", padx=6)
                tk.Label(card, text=title, bg=C["panel"], fg=color,
                         font=("Segoe UI", 9, "bold")).pack()
                lbl = tk.Label(card, text="0", bg=C["panel"], fg=C["text"],
                               font=("Segoe UI", 18, "bold"))
                lbl.pack()
                self.score_labels[key] = lbl

            self.canvas = tk.Canvas(self.root, width=CANVAS_W, height=CANVAS_H,
                                    bg=C["bg"], highlightthickness=0)
            self.canvas.pack(padx=12)

            self.status = tk.Label(self.root, text="", bg=C["bg"], fg=C["text"],
                                   font=("Segoe UI", 15, "bold"))
            self.status.pack(pady=(6, 4))

            # Controls
            controls = tk.Frame(self.root, bg=C["bg"])
            controls.pack(pady=(4, 6))

            tk.Label(controls, text="Difficulty", bg=C["bg"], fg=C["muted"],
                     font=("Segoe UI", 9)).grid(row=0, column=0, padx=6)
            self.diff_var = tk.StringVar(value=DEFAULT_DIFFICULTY)
            diff_box = ttk.Combobox(controls, textvariable=self.diff_var, width=9,
                                    values=list(DIFFICULTY_LEVELS), state="readonly")
            diff_box.grid(row=1, column=0, padx=6)

            tk.Label(controls, text="Who starts", bg=C["bg"], fg=C["muted"],
                     font=("Segoe UI", 9)).grid(row=0, column=1, padx=6)
            self.start_var = tk.StringVar(value="You")
            start_box = ttk.Combobox(controls, textvariable=self.start_var, width=9,
                                     values=["You", "AI", "Alternate"], state="readonly")
            start_box.grid(row=1, column=1, padx=6)
            for box in (diff_box, start_box):
                box.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set())

            self.new_btn = self.make_button(controls, "New Game  (N)", self.new_game, C["board"])
            self.new_btn.grid(row=1, column=2, padx=8)
            self.undo_btn = self.make_button(controls, "Undo  (U)", self.undo, C["panel"])
            self.undo_btn.grid(row=1, column=3, padx=8)

            tk.Label(self.root, text="Click a column, press 1-7, or use \u2190 \u2192 + Enter",
                     bg=C["bg"], fg=C["muted"], font=("Segoe UI", 9)).pack(pady=(0, 12))

        def make_button(self, parent, text, command, color):
            btn = tk.Button(parent, text=text, command=command, bg=color, fg=C["text"],
                            activebackground=C["board_dark"], activeforeground=C["text"],
                            relief="flat", bd=0, padx=14, pady=5, cursor="hand2",
                            font=("Segoe UI", 10, "bold"))
            return btn

        def build_board_canvas(self):
            cv = self.canvas
            w = COLUMN_COUNT * CELL
            h = ROW_COUNT * CELL
            # Frame + dark backing (what you see through the holes)
            cv.create_rectangle(BX0 - 6, BY0 - 6, BX0 + w + 6, BY0 + h + 6,
                                fill=C["board_edge"], outline="")
            cv.create_rectangle(BX0, BY0, BX0 + w, BY0 + h, fill=C["hole"], outline="", tags="back")
            # Column highlight (visible through the holes)
            self.col_hl = cv.create_rectangle(0, BY0, 0, BY0 + h, fill=C["hole_hover"],
                                              outline="", state="hidden")
            # Board with real holes: pieces are drawn BELOW it, so they fall "inside"
            for r in range(ROW_COUNT):
                for c in range(COLUMN_COUNT):
                    cx, cy = cell_center(r, c)
                    x0, y0 = BX0 + c * CELL, BY0 + (ROW_COUNT - 1 - r) * CELL
                    cv.create_polygon(hole_polygon(x0, y0, x0 + CELL, y0 + CELL, cx, cy, RADIUS),
                                      fill=C["board"], outline="", tags="board")
                    cv.create_oval(cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS,
                                   outline=C["board_dark"], width=3, tags="board")

        def bind_events(self):
            r = self.root
            self.canvas.bind("<Motion>", self.on_motion)
            self.canvas.bind("<Leave>", lambda e: self.set_hover(None))
            self.canvas.bind("<Button-1>", self.on_click)
            r.bind("<Key>", self.on_key)

        # ---------------- Input handling ----------------
        def col_from_x(self, x):
            col = int((x - BX0) // CELL)
            return col if 0 <= col < COLUMN_COUNT else None

        def on_motion(self, event):
            self.set_hover(self.col_from_x(event.x))

        def on_click(self, event):
            col = self.col_from_x(event.x)
            if col is not None:
                self.human_move(col)

        def on_key(self, event):
            k = event.keysym
            if k.isdigit() and 1 <= int(k) <= COLUMN_COUNT:
                self.human_move(int(k) - 1)
            elif k == "Left":
                self.set_hover(max(0, (self.hover_col or 0) - 1))
            elif k == "Right":
                self.set_hover(min(COLUMN_COUNT - 1, (self.hover_col or 0) + 1))
            elif k in ("Return", "space", "Down"):
                if self.hover_col is not None:
                    self.human_move(self.hover_col)
            elif k.lower() == "n":
                self.new_game()
            elif k.lower() == "u":
                self.undo()

        # ---------------- Drawing helpers ----------------
        def set_status(self, text, color=None):
            self.status.config(text=text, fg=color or C["text"])

        def update_scores(self):
            for key, lbl in self.score_labels.items():
                lbl.config(text=str(self.scores[key]))

        def set_hover(self, col):
            if col is not None:
                self.hover_col = col
            self.canvas.delete("ghost")
            if col is None or not self.can_human_play():
                self.canvas.itemconfigure(self.col_hl, state="hidden")
                return
            x0 = BX0 + col * CELL
            self.canvas.coords(self.col_hl, x0, BY0, x0 + CELL, BY0 + ROW_COUNT * CELL)
            self.canvas.itemconfigure(self.col_hl, state="normal")
            fill = C["player"]
            cx = x0 + CELL / 2
            cy = CELL / 2 + BOARD_PAD / 2
            self.canvas.create_oval(cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS,
                                    fill=fill, outline="", stipple="gray50", tags="ghost")

        def draw_piece(self, row, col, piece, y_override=None):
            fill, dark = PIECE_COLORS[piece]
            cx, cy = cell_center(row, col)
            if y_override is not None:
                cy = y_override
            tag = f"p{row}_{col}"
            self.canvas.create_oval(cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS,
                                    fill=fill, outline=dark, width=3, tags=("piece", tag))
            inner = RADIUS * 0.62
            self.canvas.create_oval(cx - inner, cy - inner, cx + inner, cy + inner,
                                    outline=dark, width=2, tags=("piece", tag))
            self.canvas.tag_lower("piece", "board")
            return tag

        def mark_last_move(self):
            self.canvas.delete("marker")
            if not self.history:
                return
            row, col, piece = self.history[-1]
            cx, cy = cell_center(row, col)
            self.canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7,
                                    fill=PIECE_COLORS[piece][1], outline="", tags="marker")

        def redraw_all(self):
            self.canvas.delete("piece")
            self.canvas.delete("marker")
            self.canvas.delete("win")
            for row, col, piece in self.history:
                self.draw_piece(row, col, piece)
            self.mark_last_move()

        def animate_drop(self, row, col, piece, done):
            gid = self.game_id
            _, y_end = cell_center(row, col)
            y = CELL / 2
            tag = self.draw_piece(row, col, piece, y_override=y)
            state = {"y": y, "vy": 0.0, "bounced": False}
            gravity = 2.4

            def step():
                if gid != self.game_id:
                    return
                state["vy"] += gravity
                new_y = state["y"] + state["vy"]
                if new_y >= y_end:
                    new_y = y_end
                    if not state["bounced"] and state["vy"] > 8:
                        state["vy"] = -state["vy"] * 0.25
                        state["bounced"] = True
                    else:
                        self.canvas.move(tag, 0, new_y - state["y"])
                        done()
                        return
                self.canvas.move(tag, 0, new_y - state["y"])
                state["y"] = new_y
                self.root.after(14, step)

            step()

        def blink_win(self, cells, piece, on=True):
            self.canvas.delete("win")
            if on:
                for r, c in cells:
                    cx, cy = cell_center(r, c)
                    self.canvas.create_oval(cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS,
                                            outline=C["win"], width=6, tags="win")
            gid = self.game_id

            def toggle():
                if gid != self.game_id:
                    return
                self.blink_win(cells, piece, not on)
            self.blink_job = self.root.after(450, toggle)

        # ---------------- Game flow ----------------
        def can_human_play(self):
            return (not self.game_over and not self.busy and self.turn == PLAYER_PIECE)

        def new_game(self):
            self.game_id += 1
            if self.blink_job:
                self.root.after_cancel(self.blink_job)
                self.blink_job = None
            self.board = create_board()
            self.history = []
            self.game_over = False
            self.busy = False

            choice = self.start_var.get()
            if choice == "You":
                self.turn = PLAYER_PIECE
            elif choice == "AI":
                self.turn = AI_PIECE
            else:
                self.turn = self.next_starter
                self.next_starter = opponent_of(self.next_starter)

            self.redraw_all()
            self.canvas.delete("ghost")
            self.update_scores()
            self.undo_btn.config(state="disabled")
            if self.turn == AI_PIECE:
                self.start_ai()
            else:
                self.set_status("Your turn", C["player"])
                self.set_hover(self.hover_col)

        def human_move(self, col):
            if self.game_over or self.busy or self.turn != PLAYER_PIECE:
                return
            if not is_valid_location(self.board, col):
                self.root.bell()
                self.set_status("That column is full!", C["bad"])
                return
            self.play_move(col, PLAYER_PIECE)

        def play_move(self, col, piece):
            row = get_next_open_row(self.board, col)
            drop_piece(self.board, row, col, piece)
            self.history.append((row, col, piece))
            self.busy = True
            self.canvas.delete("ghost")
            self.canvas.delete("marker")
            self.canvas.itemconfigure(self.col_hl, state="hidden")
            self.undo_btn.config(state="disabled")
            gid = self.game_id

            def done():
                if gid == self.game_id:
                    self.after_move(row, col, piece)
            self.animate_drop(row, col, piece, done)

        def after_move(self, row, col, piece):
            self.busy = False
            self.mark_last_move()
            if is_winning_drop(self.board, row, col, piece):
                self.finish(piece, get_winning_cells(self.board, piece))
            elif is_board_full(self.board):
                self.finish(None, None)
            else:
                self.turn = opponent_of(piece)
                if self.turn == AI_PIECE:
                    self.start_ai()
                else:
                    self.set_status("Your turn", C["player"])
                    self.undo_btn.config(state="normal")
                    self.set_hover(self.hover_col)

        def finish(self, winner, cells):
            self.game_over = True
            self.canvas.itemconfigure(self.col_hl, state="hidden")
            self.canvas.delete("ghost")
            if winner == PLAYER_PIECE:
                self.scores["player"] += 1
                self.set_status("You win!  Press N for a new game", C["good"])
            elif winner == AI_PIECE:
                self.scores["ai"] += 1
                self.set_status("AI wins!  Press N for a new game", C["bad"])
            else:
                self.scores["draw"] += 1
                self.set_status("It's a draw!  Press N for a new game", C["info"])
            self.update_scores()
            self.undo_btn.config(state="disabled")
            if cells:
                self.blink_win(cells, winner)

        # ---------------- AI ----------------
        def start_ai(self):
            self.busy = True
            self.turn = AI_PIECE
            self.set_status("AI is thinking...", C["ai"])
            self.canvas.itemconfigure(self.col_hl, state="hidden")
            self.canvas.delete("ghost")
            gid = self.game_id
            level = self.diff_var.get()
            board_copy = [row[:] for row in self.board]
            result = queue.Queue()

            def work():
                started = time.time()
                try:
                    col = get_best_move(board_copy, level)
                except Exception:
                    col = random.choice(get_valid_locations(board_copy))
                time.sleep(max(0.0, 0.35 - (time.time() - started)))  # feels more natural
                result.put(col)

            threading.Thread(target=work, daemon=True).start()

            def poll():
                if gid != self.game_id:
                    return
                try:
                    col = result.get_nowait()
                except queue.Empty:
                    self.root.after(40, poll)
                    return
                self.busy = False
                self.play_move(col, AI_PIECE)
            poll()

        # ---------------- Undo ----------------
        def undo(self):
            if self.game_over or self.busy or self.turn != PLAYER_PIECE:
                return
            idx = max((i for i, m in enumerate(self.history) if m[2] == PLAYER_PIECE),
                      default=None)
            if idx is None:
                return
            self.history = self.history[:idx]
            self.board = create_board()
            for row, col, piece in self.history:
                drop_piece(self.board, row, col, piece)
            self.turn = PLAYER_PIECE
            self.redraw_all()
            if not any(m[2] == PLAYER_PIECE for m in self.history):
                self.undo_btn.config(state="disabled")
            self.set_status("Move undone - your turn", C["info"])
            self.set_hover(self.hover_col)

    root = tk.Tk()
    Connect4App(root)
    root.mainloop()


def main():
    if "--console" in sys.argv:
        play_console()
        return
    try:
        play_gui()
    except ImportError:
        print("tkinter is not available - starting the console version.")
        play_console()


if __name__ == "__main__":
    main()
