# Connect 4 (Python + Minimax AI)

Human vs AI Connect 4 with a **graphical UI (tkinter)** and an optional **console mode**.
The AI uses **Minimax with Alpha-Beta pruning** and a symmetric heuristic evaluation.
No external dependencies - only the Python 3 standard library.

## Run

```bash
python connect4.py            # graphical version
python connect4.py --console  # console version
```

## Features

- Animated falling pieces (with bounce), pieces fall *inside* a board with real holes
- Hover preview + column highlight, last-move marker, blinking winning line
- 4 difficulty levels (Easy / Medium / Hard / Expert), choose who starts
- Scoreboard (You / AI / Draws), Undo, New Game
- Controls: mouse click, keys `1-7`, `<-` `->` + Enter, `N` new game, `U` undo
- The AI thinks in a background thread, so the window never freezes

## Code structure (5 sections)

| Section | What it contains |
|---|---|
| 1. Game Configuration | Board size, pieces, difficulty levels, heuristic weights, colors |
| 2. Board Management | create/drop/undo piece, valid moves, fast win check, winning cells, draw detection |
| 3. Scoring Algorithms | `evaluate_window`, `score_position` (symmetric: attack, defense, center control) |
| 4. Minimax Algorithm | `minimax` with alpha-beta, `get_best_move` (difficulty handling) |
| 5. Main Game Loop | `play_gui()` (tkinter) and `play_console()` |

## What was fixed / improved

- **Draw was never detected** - the old loop crashed/hung when the board filled up. Fixed.
- **Minimax**: added alpha-beta pruning, in-place make/undo instead of `deepcopy`, center-first move ordering,
  and "win sooner / lose later" scoring. Same depth is now ~100x faster, so the AI can search deeper (up to 7).
- **Scoring**: the old heuristic only barely valued defense and had asymmetric win/loss constants
  (`1e14` vs `1e13`). Now evaluation is symmetric (mine minus opponent's) with tunable weights.
- **Board management**: win check only inspects lines through the last piece; added `undo_piece`,
  `is_board_full`, `get_winning_cells`; `get_next_open_row` returns `None` for full columns.
- **Game loop**: input validation (`q` to quit, 1-based columns), no double board printing, clean turn handling,
  and a full GUI loop with undo / replay / scoreboard.
