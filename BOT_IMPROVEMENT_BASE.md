# RookChessBot - improvement base from lost games vs Stockfish

State as of 2026-12-17 09:00 UTC (06:00 local). Live bot: `RookChessBot`
(lichess), engine RKNUE9 (`F509CAF26A55EF0A` / `E3A333A0408D4F2A`), Threads 3,
Hash 512, Ponder, Move Overhead 200, gm2001 book, Syzygy.

## Method

- `tools/bot_games.py` - fetch bot games via lichess API -> `D:\nnue-data\bot_games\games_<UTC>.ndjson`.
- `tools/bot_analyze.py` - for each lost game, replay the PGN; at every bot-to-move
  position evaluate **RookChess champion** (1000 ms, Threads 3, Move Overhead 0)
  and **Stockfish 16** (depth 15), before and after the played move.
- Metrics, all from the bot's perspective:
  - `div = rc_before - sf_before` (>0: engine more optimistic than SF)
  - `sf_drop = sf_before - sf_after` (cp lost by the played move per SF)
  - `rc_drop = rc_before - rc_after` (cp the engine saw the move lose)
  - `missed = sf_drop >= 150 and rc_drop < 60`
- Positions where either engine already sees `|eval| >= 1000` are decisive and
  excluded from aggregates/top lists (`logs/bot_loss_report.md`).
- Cumulative master: `D:\nnue-data\bot_games\loss_analysis_all.jsonl`
  (1084 rows, 13 games; 969 contested). Raw report: `logs/bot_loss_report.md`.

## Bot record (first observation window)

- Started 03:05 local (06:05 UTC). 18 games in the first 2.5 h: **8W 6D 4L**
  (score 61%). All-time 499 games; ratings: blitz 2600, bullet 2634,
  rapid 2652, classical 2231.
- Tonight's 4 losses (all with Black):
  | game | TC | opponent (rating) | result | reading |
  |---|---|---|---|---|
  | 16eYe5zo | 600+0 | Alarm2001 (2751) | out of time, move 186 | level game (±80 cp all game), 0 blunders -> clock loss |
  | TYTsvWqP | 180+2 | chess_set_manager (2857) | mate, move 64 | gradual: SF +28 -> +114 (m21) -> +185 (m31) -> mate; engine within ~40 cp, 0 blunders |
  | vhbovsax | 180+1 | Sudo12345 (2520) | mate, move 74 | gradual: equal to m25, then SF -85 -> -500 over ~30 quiet moves; 0 blunders; clearest single slip 36...Kf7 (SF: 36...Bc5, ~65 cp) |
  | mrzXGXVj | 600+1 | IronRook_Bot (2941) | mate, move 88 | gradual: mean div -19; one late blunder at eval +680 (already lost, engine saw it) |

## Findings

1. **The engine's eval agrees closely with Stockfish 16.**
   - Tonight: 382 contested moves across 4 losses, mean div **-2.6 cp**,
     mean |div| 28 cp, median |div| 16 cp.
   - All 13 analysed losses: 969 contested moves, mean div +3.5 cp,
     mean |div| 38 cp, median 21 cp.
   - By phase (all): opening +5 (n=156), middlegame +14 (n=489),
     endgame -13 (n=324, 47 moves with div <= -100: engine more pessimistic
     than SF in endgames).
2. **Tactical blindness is not the leak.**
   - Tonight: 1 SF-blunder in 382 moves, and that was at eval +680 (already
     lost) - the engine saw it (`rc_drop` 511). 0 missed.
   - All-time: 7 SF-blunders in 969 moves; engine saw 6, missed 1
     (`pFcUQeps`, Dec 5, 23.Qc5, SF drop 296 cp, rc_drop 3).
3. **Loss taxonomy.** Three mechanisms, in order of frequency tonight:
   - **Gradual positional loss** (3/4): no single error; eval slides from
     equal to -150..-300 over 10-30 quiet moves while the engine tracks SF
     within ~30 cp; opponent (2520-2941) converts. This is raw playing
     strength/positional quality, or an opening/book edge conceded early.
     Tonight's older games had wider optimism drift (+31, +82 mean div);
     tonight's engine stays close to SF.
   - **Sudden-death time management** (1/4): `16eYe5zo` 600+0. `soft =
     avail/30 + 0.75*inc` decays exponentially when `inc == 0`; the bot spent
     9-18 s on moves 6-10, and with ~0.25 s/move fixed latency was left on
     2.6 s at move 176 and flagged at move 186 (opponent 0.74 s).
   - Historical losses (Dec 5-9): mostly vs 2727-2857 bots, small sample.
4. **Harness bug found**: `tools/rookmatch2.py --ms/--inc` never decremented
   the clock (static `go wtime` each move), so TM/flag behaviour could not be
   reproduced in the lab. Fixed 2026-12-17 (`178b5a9`): real per-move clocks,
   increment, flag detection, final clocks logged.

## Where to improve (ranked)

1. **Sudden-death TM fix (D25a, ready on branch `exp/d25a-sudden-death`,
   `8d8980a`).** When `inc == 0` use divisor 50 (Stockfish's default mtg)
   instead of 30; increment games and movetime path unchanged (so net SPRTs
   are unaffected). Screen with real clock play (30+0/60+0 old vs new: flags
   + final clock + score) when the bot pauses. Expected: removes flag losses
   in sudden-death rapid/blitz.
2. **Quiet positional / endgame strength** - the dominant leak (3/4 losses).
   Levers already queued:
   - **F35**: relabel the 3M gensfen positions with SF16@depth13 labels
     (paused at 834,266/3M, ~6.5 h left), then stacked test vs RKNUE9.
   - **D27** Correction History / ProbCut (CPW-standard search features).
   - **D28** book tuning: the old gm2001 book exits into slightly worse
     positions in some lines (Caro-Kann Advance -85 cp by move 25 tonight);
     a book-weight/depth sweep is invisible to net SPRTs but directly
     affects lichess rating.
3. **Endgame eval calibration** - endgame aggregate is the only persistently
   negative phase (mean -13, 15% of endgame moves engine-pessimistic >=100 cp
   vs SF). Check whether that is justified pessimism (lost endgames) or an
   eval-scale/specialization gap worth a dedicated test.
4. **Tactical misses** - 1 in 13 lost games; low priority.

## Artifacts

- `tools/bot_games.py`, `tools/bot_analyze.py`, `tools/bot_report.py`
- `logs/bot_loss_report.md` (regenerated each check)
- `D:\nnue-data\bot_games\loss_analysis_all.jsonl` (master rows)
- `D:\nnue-data\bot_games\games_*.ndjson` (snapshots)
- Observation log: `discoveries.txt` (`[2026-12-17 ...] BOT OBSERVATION CHECK n`)
