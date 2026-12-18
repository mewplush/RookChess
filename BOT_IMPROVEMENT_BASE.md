# RookChessBot - improvement base from lost games vs Stockfish

State as of 2026-12-17 12:00 UTC (09:00 local). Live bot: `RookChessBot`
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
  excluded from aggregates/top lists (`logs/bot_loss_report.md`; the console
  counters in `bot_analyze.py` use the same contested filter).
- Cumulative master: `D:\nnue-data\bot_games\loss_analysis_all.jsonl`
  (1497 rows, 19 games; 1329 contested). Raw report: `logs/bot_loss_report.md`.

## Bot record (first observation window)

- Started 03:05 local (06:05 UTC). First ~5.5 h: 38 games, **12W 16D 10L**
  (score 52.6%). All-time 519 games; ratings: blitz 2600, bullet 2628,
  rapid 2649, classical 2231.
- Losses tonight, by mechanism (10 total):
  - **Gradual positional / endgame drift (7):** TYTsvWqP (2857, blitz),
    vhbovsax (2520, blitz), mrzXGXVj (2941, rapid), JsnYKmhk (2681, blitz),
    zAuXn2ZP (2325, blitz), ZUxrfx1W (2884, bullet), TetACjWR (2927, blitz).
  - **Sharp-position optimism / false draw (2):** 2GI1uvV6 (2900, rapid),
    rhRARceC (2977, bullet).
  - **Sudden-death time management (1):** 16eYe5zo (2751, rapid 600+0).
- All 7 losses through 09:30 UTC were with Black; the 10:06/10:15 bullet
  losses (vs 2884/2977) were with White. Color pattern is not a finding yet.

## Key game readings

| game | TC | opponent | reading |
|---|---|---|---|
| 16eYe5zo | 600+0 | Alarm2001 2751 | level (±80 cp) for 186 moves, 0 blunders, flagged m186; soft=avail/30 decays with inc=0 |
| TYTsvWqP | 180+2 | chess_set_manager 2857 | SF +28 -> +185 by m31 -> mate; engine within ~40 cp; 0 blunders |
| vhbovsax | 180+1 | Sudo12345 2520 | equal to m25, SF -85 -> -500 over 30 quiet moves; 0 blunders; clearest slip 36...Kf7 (SF 36...Bc5, ~65 cp) |
| mrzXGXVj | 600+1 | IronRook_Bot 2941 | gradual, mean div -19; 1 late blunder at eval +680 (saw it) |
| **2GI1uvV6** | 600+2 | justbot-v1 2900 | **engine 0.00 for m22-28** while SF slid white +105 -> +247; replay: 0.00 @1s/3s/depth16 (T3), +126 @depth18; SF16 @depth 16/20/24 = white +160/+350/+390. False-draw / sharp-position blind spot |
| JsnYKmhk | 300+2 | Mako_Engine 2681 | gradual; engine +50..+90 optimistic through middlegame; 0 blunders |
| zAuXn2ZP | 300+2 | RoboDoXadrez 2325 | gradual endgame drift: SF -50 at m55 -> -230 by m63 (rook ending) |
| **rhRARceC** | 60+1 | RecklessEngine 2977 | engine 0 vs SF -98/-83 at m33/35, div grows to +281 at m49; 49.a4 collapses; bullet time pressure |
| ZUxrfx1W | 60+2 | ronitron 2884 | gradual endgame loss (SF -100 -> -300 by m53); 61.f6 in a dead-lost position (eval -530/-754) |
| TetACjWR | 180+1 | jpg-bot 2927 | gradual, mean div +36; engine -50..+70 while SF -217..-355 at m57-61; no single blunder |

## Findings

1. **The engine's eval agrees closely with Stockfish 16 on average.**
   - Tonight (10 losses): 742 contested moves, mean div +8.0 cp,
     mean |div| 37 cp, median 20.
   - All 19 analysed losses: 1329 contested moves, mean div +7.7 cp,
     mean |div| 40.5 cp, median 22. By phase: opening +6.6 (n=228),
     middlegame +21.7 (n=720), endgame -17.9 (n=381). The engine is mildly
     optimistic in the middlegame and pessimistic in endgames.
2. **Tactical blindness is not the main leak.**
   - 11 SF-blunders (>=150 cp) in 1329 contested moves; engine saw 8,
     missed 2. One "miss" is `pFcUQeps` 23.Qc5 (Dec 5, SF drop 296 cp,
     rc_drop 3, playable position). The other is `ZUxrfx1W` 61.f6 at eval
     -530/-754 (already lost; conversion artifact). So **one meaningful
     missed blunder in 19 games**.
3. **Two concrete engine weaknesses show up in the losses.**
   - **Sharp-position optimism / false draw.** In `2GI1uvV6` the engine
     returned exactly 0.00 for 7 consecutive moves while SF said white
     +105..+247; direct replay: 0.00 at 1 s/3 s/depth 16, +126 at depth 18
     (T3), and SF16 deepens to +350/+390 at depth 20/24. So the 0.00 is not
     a real forced draw. `rhRARceC` shows the same shape (engine 0 vs SF -98
     at m33, divergence +281 by m49, then collapse), and `TetACjWR` was
     +150..+200 optimistic through m57-61 right before the slide (engine
     -50..+70 vs SF -217..-355). This is search/eval quality in sharp
     positions with exposed kings - the top engine lever after the TM fix.
   - **Gradual positional / endgame drift (7/10).** No single error; eval
     slides from equal to -150..-300 over 10-30 quiet moves while the engine
     roughly tracks SF. Raw positional strength and opening/book ground
     conceded early (Caro-Kann Advance -85 by m25; QGD rook ending drift).
4. **Sudden-death TM** (`16eYe5zo`): `soft = avail/30 + 0.75*inc` decays
   exponentially with `inc == 0`; 9-18 s spent on moves 6-10; only 2.6 s left
   at move 176; flagged at move 186 (opponent 0.74 s).
5. **Harness bug fixed**: `tools/rookmatch2.py --ms/--inc` never decremented
   the clock (static `go wtime` each move), so TM/flag behaviour could not be
   reproduced in the lab. Fixed 2026-12-17 (`178b5a9`): real per-move clocks,
   increment, flag detection, final clocks logged.

## Where to improve (ranked)

1. **Port Stockfish's pruning/reduction suite (F38, user-directed 2026-12-18,
   next in queue).** Add almost all of SF16's search pruning/reduction
   techniques to RookChess, one at a time behind flags, SPRT each (never
   batch blind: lessons in `notes.txt` / `discoveries.txt`):
   reverse futility (static null move), razoring, null-move pruning,
   ProbCut, futility pruning (main search + qsearch), SEE pruning in the
   move loop (+ low-depth SEE razoring), late move reductions with
   history-adjusted reduction table, history/countermove-history move
   pruning, singular extensions / multi-cut, internal iterative reduction
   (IIR), qsearch delta pruning. Source of truth: Stockfish 16 (`sf_16`)
   `src/search.cpp` + `src/movepick.cpp` (source cloned 2026-12-18 to
   `tools/stockfish_src/`, sf_16 @68e1e9b, gitignored).
   **RKENG2 v1 landed 2026-12-18** (branch `exp/rkeng2-sf-pruning`):
   ProbCut + in-check small ProbCut, capture LMR, singular negative
   extensions (params: `probcut_margin/improving/check_margin`,
   `lmr_capture_div`, `probcut_on`). Depth-13 bench vs old engine, same
   net: 3.19x total time on startpos+sharp+6 gensfen (worst case
   17.0s -> 4.1s). **SPRT400@20ms seed7: -5.2 Elo CI[-31,+20], LLR -0.61
   = inconclusive, NO promotion** (LINEAGE rule: H1/CI-excl-0 + fresh
   seed + non-negative @100ms). Ablation bench indicted nobody:
   ProbCut saves ~28% nodes at zero MAE-vs-SF cost; capture LMR is
   speed-neutral here. Fresh-seed SPRT (seed99, up to 2000 @20ms)
   launched to resolve; if H1 there, still needs @100ms non-negative
   before staging `engines/RKENG2/` + bot-engines swap. **Depth-gap
   roadmap (researched in SF16 source 2026-12-18; nodes@depth13 gensfen
   SF ~18k vs RKENG2 ~140-430k = ~14x gap):** (1) Step-14 shallow-pruning
   faithful port (~120 Elo in SF): futility on *lmrDepth* for quiets AND
   captures (ours: raw-depth quiets only), continuation-history pruning
   in the loop, SEE capture pruning with discovered-attack exception,
   moveCount pruning via picker. (2) Step-16/17 full LMR framework
   (~117): PV/cut/TTPV node types, all r adjustments (ttPv, cutNode,
   prev moveCount, cutoffCnt, ttCapture), doDeeper/doShallower/doEvenDeeper
   re-searches (ours: plain fail-high re-search only). (3) Movepick
   histories bundle: main+continuation(0,1,3)+capture history in ordering
   AND statScore with SF weights (ours parked at 0 after K2/K3 but never
   as the joint SF bundle). (4) NMP verification search (Step 9, ~35).
   (5) Singular extensions full form (Step 15, ~94: double-ext limits,
   singularQuietLMR) + check extensions. (6) Qsearch pruning (futility,
   SEE>=1 gate, conthist pruning; ~18 combined). (7) Correction history
   eval tables (D27). (8) TT 3-slot clusters (ours: 1 slot/index).
   Screening metric per port: nodes-to-depth13 on a fixed gensfen sample
   + depth@1s (minutes, no SPRT noise); SPRT (cutechess pentanomial) only
   for survivors. Honest ceiling: +7 nominal depth at fixed time needs
   ~10^3-10^4x fewer nodes (impossible); target = close 14x nodes gap to
   ~3x (+1.5-2 depth) + Elo from speed at game TCs.
   Motivation (2026-12-18 bench, single thread, hash 64, depth 13,
   gensfen sample x6): SF16 needs 8k-29k nodes (~44 ms avg) where
   RookChess needs 200k-10.2M nodes (median ~1 s, worst 23.8 s) at
   similar nps (~400k both) - i.e. the gap is nodes-to-depth
   (selectivity), which is exactly this item. Acceptance per technique:
   (a) nodes-to-depth on the gensfen bench sample drops materially with
   no fixed-depth eval regression vs SF16, then (b) SPRT @20/100 ms.
2. **Sudden-death TM fix (D25a, ready on branch `exp/d25a-sudden-death`,
   `8d8980a`).** When `inc == 0` use divisor 50 (Stockfish's default mtg)
   instead of 30; increment games and movetime path unchanged (net SPRTs
   unaffected). Screen with real clock play (30+0/60+0 old vs new: flags +
   final clock + score) when the bot pauses. Removes flag losses.
3. **Sharp-position search/eval quality** - the clearest engine-level defect
   found (`2GI1uvV6`, `rhRARceC`, `TetACjWR`). Levers:
   - **F35 DONE 2026-12-18 07:27**: 3M gensfen positions relabelled with
     SF16@depth13 (`D:\nnue-data\gensfen_relabel_full.tsv`, 3,000,000 rows;
     vs old depth-8 labels MAE 534.3 cp, sign agreement 0.942, corr 0.937).
     Next: stacked test vs RKNUE9.
   - **D27** Correction History / ProbCut (CPW-standard search features;
     ProbCut also lands via F38).
   - Investigate the false 0.00: is it a repetition/`drawn()` artifact or an
     NNUE blind spot? A targeted fix may be cheap and high-value.
4. **Gradual positional / endgame strength (7/10 losses).** Same net/search
   levers as (3); plus endgame eval calibration (endgame aggregate is the
   only persistently negative phase: mean -18 cp, ~15% of endgame moves
   engine-pessimistic >=100 cp vs SF).
5. **Opening / Black-side review (D28 book tuning).** gm2001 is an old book;
   some Black lines exit slightly worse (Caro-Kann Advance -85 cp by m25).
   Book depth/weight sweep directly affects lichess rating.
6. **Tactical misses** - 1 meaningful miss in 18 lost games; low priority.

## Artifacts

- `tools/bot_games.py`, `tools/bot_analyze.py`, `tools/bot_report.py`
- `logs/bot_loss_report.md` (regenerated each check)
- `D:\nnue-data\bot_games\loss_analysis_all.jsonl` (master rows)
- `D:\nnue-data\bot_games\games_*.ndjson` (snapshots)
- Observation log: `discoveries.txt` (`[2026-12-17 ...] BOT OBSERVATION CHECK n`)
