# RookChessBot - improvement base from lost games vs Stockfish

State as of 2026-12-17 10:00 UTC (07:00 local). Live bot: `RookChessBot`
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
  excluded from aggregates/top lists (`logs/bot_loss_report.md`; console
  counters in `bot_analyze.py` now use the same contested filter).
- Cumulative master: `D:\nnue-data\bot_games\loss_analysis_all.jsonl`
  (1290 rows, 16 games; 1148 contested). Raw report: `logs/bot_loss_report.md`.

## Bot record (first observation window)

- Started 03:05 local (06:05 UTC). First ~3.5 h: 25 games, **8W 10D 7L**
  (score 52%). All-time 506 games; ratings: blitz 2590, bullet 2630,
  rapid 2649, classical 2231.
- **All 7 losses were with Black** (as White: 4W 4D 0L; as Black: 4W 6D 7L).
  Black opponents averaged ~2635 vs ~2540 for White, so much of it is
  matchmaking, but the asymmetry is worth tracking.
- Losses tonight (all Black):
  | game | TC | opponent (rating) | result | reading |
  |---|---|---|---|---|
  | 16eYe5zo | 600+0 | Alarm2001 (2751) | out of time, m186 | level (±80 cp), 0 blunders -> clock loss |
  | TYTsvWqP | 180+2 | chess_set_manager (2857) | mate m64 | gradual: SF +28 -> +185 by m31 -> mate; engine within ~40 cp; 0 blunders |
  | vhbovsax | 180+1 | Sudo12345 (2520) | mate m74 | gradual: equal to m25, SF -85 -> -500 over 30 quiet moves; 0 blunders; clearest slip 36...Kf7 (SF 36...Bc5, ~65 cp) |
  | mrzXGXVj | 600+1 | IronRook_Bot (2941) | mate m88 | gradual, mean div -19; 1 late blunder at eval +680 (saw it) |
  | 2GI1uvV6 | 600+2 | justbot-v1 (2900) | mate m50 | engine eval **stuck at 0.00 for m22-28** while SF slid white +105 -> +247; confirmed replay: 0.00 @1s/3s/depth16, white +126 @depth18; no single blunder |
  | JsnYKmhk | 300+2 | Mako_Engine (2681) | mate m69 | gradual; engine +50..+90 optimistic through middlegame; 0 blunders |
  | zAuXn2ZP | 300+2 | RoboDoXadrez (2325) | mate m87 | gradual endgame drift: SF -50 around m55 -> -230 by m63 in a rook ending |

## Findings

1. **The engine's eval agrees closely with Stockfish 16 on average.**
   - Tonight (7 losses): 561 contested moves, mean div **+2.1 cp**,
     mean |div| 33 cp, median |div| 18 cp.
   - All 16 analysed losses: 1148 contested moves, mean div +4.8 cp,
     mean |div| 39 cp, median 21 cp.
   - By phase (tonight): opening +10.7 (n=84), middlegame +13.9 (n=241),
     endgame -13.0 (n=236). All-time: +6.5 / +16.4 / -15.5. The engine is
     mildly optimistic in the middlegame and pessimistic in endgames.
2. **Tactical blindness is not the leak.**
   - Tonight: 1 SF-blunder in 561 moves, at eval +680 (already lost; engine
     saw it, `rc_drop` 511). 0 missed blunders.
   - All-time: 7 SF-blunders in 1148 moves; engine saw 6, missed 1
     (`pFcUQeps`, Dec 5, 23.Qc5, SF drop 296 cp, rc_drop 3).
3. **Loss taxonomy (7 tonight).**
   - **Gradual positional loss / drift** (5/7): no single error; eval slides
     from equal to -150..-300 over 10-30 quiet moves while the engine roughly
     tracks SF (within ~30-40 cp). Carries no tactical signature; it is raw
     positional/endgame strength and opening/book ground conceded early
     (Caro-Kann Advance -85 by m25; QGD rook ending drift).
   - **Sharp-position optimism blind spot** (1/7, `2GI1uvV6`): engine
     evaluated a sharp position with an enemy queen deep in its camp as
     exactly 0.00 for 7 consecutive moves while SF said white +105..+247;
     the engine's own 1s/3s/depth-16 search confirms 0.00 (non-monotone:
     depth 18 jumps to white +126). This is a search/eval quality issue in
     sharp positions, not a single-move blunder.
   - **Sudden-death time management** (1/7, `16eYe5zo` 600+0): `soft =
     avail/30 + 0.75*inc` decays exponentially with `inc == 0`; 9-18 s spent
     on moves 6-10; with ~0.25 s/move latency only 2.6 s left at move 176;
     flagged at move 186 (opponent 0.74 s).
4. **Harness bug fixed**: `tools/rookmatch2.py --ms/--inc` never decremented
   the clock (static `go wtime` each move), so TM/flag behaviour could not be
   reproduced in the lab. Fixed 2026-12-17 (`178b5a9`): real per-move clocks,
   increment, flag detection, final clocks logged.

## Where to improve (ranked)

1. **Sudden-death TM fix (D25a, ready on branch `exp/d25a-sudden-death`,
   `8d8980a`).** When `inc == 0` use divisor 50 (Stockfish's default mtg)
   instead of 30; increment games and movetime path unchanged (net SPRTs
   unaffected). Screen with real clock play (30+0/60+0 old vs new: flags +
   final clock + score) when the bot pauses. Removes flag losses.
2. **Sharp-position + endgame quality (the remaining 6/7 losses).** This is
   raw strength:
   - **F35**: relabel the 3M gensfen positions with SF16@depth13 labels
     (paused at 834,266/3M, ~6.5 h left), then stacked test vs RKNUE9.
   - **D27** Correction History / ProbCut (CPW-standard search features).
   - Endgame eval calibration: endgame aggregate is the only persistently
     negative phase (mean -13..-15 cp, ~15% of endgame moves engine-pessimistic
     >=100 cp vs SF). Check whether that is justified or an eval-scale gap.
   - Sharp-position optimism (`2GI1uvV6`): candidate for deeper selective
     search / extensions or better NNUE data in tactical positions.
3. **Opening / Black-side review (D28 book tuning).** gm2001 is an old book;
   some Black lines exit slightly worse (Caro-Kann Advance -85 cp by m25).
   Book depth/weight sweep directly affects lichess rating; Black-side
   opening lines deserve a look given 7/7 losses with Black (small sample).
4. **Tactical misses** - 1 in 16 lost games; low priority.

## Artifacts

- `tools/bot_games.py`, `tools/bot_analyze.py`, `tools/bot_report.py`
- `logs/bot_loss_report.md` (regenerated each check)
- `D:\nnue-data\bot_games\loss_analysis_all.jsonl` (master rows)
- `D:\nnue-data\bot_games\games_*.ndjson` (snapshots)
- Observation log: `discoveries.txt` (`[2026-12-17 ...] BOT OBSERVATION CHECK n`)
