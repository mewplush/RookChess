# Match / SPRT harness

Two small Python tools used for every engine test in this repo.

- `sprt.py` — Wald SPRT wrapper. Runs batches of games and stops as soon as the
  result is statistically decided, instead of playing a fixed count.
- `rookmatch2.py` — the actual UCI match runner (colour-reversed opening pairs,
  worker pool, PGN/illegal-move/timeout handling).

Requires `python-chess`:

```powershell
pip install python-chess
```

## Quick start

Each engine must run in its own folder containing its matching `nnue.bin`.
Never point two different nets at one working directory.

```powershell
python tools/sprt.py `
  --a engines\new\rookchess.exe --cwd-a engines\new `
  --b engines\old\rookchess.exe --cwd-b engines\old `
  --movetime 20 --workers 4 --openings 36 --seed 7 --no-fens `
  --batch 40 --max 400
```

## What the output means

```
SPRT elo0=0.0 elo1=10.0 alpha=0.05 beta=0.05 bounds [-2.944,2.944] movetime=20
N= 320  W-D-L 126-130-64  score 59.7%  Elo +68.2  LLR +2.785  [-2.94,2.94]
=> H1 accepted: net A is better (>= 10.0 Elo)
```

- **Elo** is from engine A's point of view; positive means A is stronger.
- **LLR** is the log-likelihood ratio. It stops at `+2.944` (accept A is at
  least `elo1` better) or `-2.944` (accept A is not better than `elo0`).
- `--max` caps the games; reaching it without crossing a bound means "no
  decision" — the effect is real but too small to resolve at that game count.
- `score` treats a draw as half a point.

## Useful options

| Option | Meaning |
|---|---|
| `--movetime N` | fixed ms per move (added with `--workers`) |
| `--ms/--inc` | real clock instead of fixed move time |
| `--depth N` | fixed depth instead of time |
| `--workers N` | parallel games |
| `--openings N` | how many normal opening lines to use |
| `--openings` + `--no-fens` | normal opening lines only (no tactical FENs) |
| `--seed N` | reproducible opening order |
| `--batch N` | games per SPRT update |
| `--elo0/--elo1` | null and alternative hypotheses (Elo) |
| `--alpha/--beta` | error rates (default 0.05 / 0.05) |

## Notes

- Use `--no-fens` for strength tests: the built-in tactical FENs are for bug
  hunting, not Elo measurement.
- Keep `--workers` at or below physical cores; oversubscription makes
  fixed-movetime games noisy and can trigger timeouts.
- A single match is evidence, not proof. Treat `+20 Elo, no decision` as
  "promising, confirm with more games".
