# ♜ RookChess ♜

**A UCI chess engine in Rust with a HalfKA NNUE evaluation (and a soft spot for rooks).**

[![Lichess: RookChessBot](https://img.shields.io/badge/lichess-RookChessBot-black?logo=lichess)](https://lichess.org/@/RookChessBot) [![Rust](https://img.shields.io/badge/rust-2021-orange?logo=rust)](https://www.rust-lang.org/) [![Engine](https://img.shields.io/badge/engine-RKNUE9-7b2ff2)](#-results) [![GitHub stars](https://img.shields.io/github/stars/mewplush/RookChess?style=flat)](https://github.com/mewplush/RookChess/stargazers)

♙ ♘ ♗ ♖ ♕ ♔ ♚ ♛ ♜ ♝ ♞ ♟︎

**[♜ Challenge RookChessBot on Lichess](https://lichess.org/@/RookChessBot)**

[Features](#-features) · [Usage](#-usage) · [UCI options](#uci-options) · [Training](#-training--rooktoolchain) · [Results](#-results)

## ✨ Features

### ♟️ Move Generation

- Legal move generation via the **[chess](https://crates.io/crates/chess)** crate (bitboards, castling, en passant, promotions)
- **[Perft](https://www.chessprogramming.org/Perft)** built in (`perft <depth>`, with capture/ep/castle/promo/check/mate breakdowns) to keep movegen honest — startpos d4 = 197281, kiwipete d5 = 193690690

### 🧠 Search

A full modern alpha-beta engine. Highlights:

- **[Iterative deepening](https://www.chessprogramming.org/Iterative_Deepening)** with **[aspiration windows](https://www.chessprogramming.org/Aspiration_Windows)** (drop-back handling, falling-score detection)
- **[Quiescence search](https://www.chessprogramming.org/Quiescence_Search)** with futility pruning and SEE-gated pruning of losing captures
- **[Transposition table](https://www.chessprogramming.org/Transposition_Table)** shared across search threads, locked-slot probing, mate-score normalization, `ucinewgame` ageing
- **Lazy SMP** (`Threads` option): helper threads search the same root at offset depths and fill the shared table; only the main thread picks the move
- Pruning/reduction stack: **[null move pruning](https://www.chessprogramming.org/Null_Move_Pruning)**, **[reverse futility pruning](https://www.chessprogramming.org/Reverse_Futility_Pruning)**, **[razoring](https://www.chessprogramming.org/Razoring)**, futility pruning, **[late move pruning](https://www.chessprogramming.org/Futility_Pruning#MoveCountBasedPruning)**, **[ProbCut](https://www.chessprogramming.org/ProbCut)** (quiet and in-check variants), SEE-based pruning for quiet and capture moves
- **[Late move reductions](https://www.chessprogramming.org/Late_Move_Reductions)** tuned by history (quiet and capture LMR), **[internal iterative reductions](https://www.chessprogramming.org/Internal_Iterative_Reductions)**, **[singular extensions](https://www.chessprogramming.org/Singular_Extensions)** with multi-cut and reduced-verification negative extensions
- Move ordering: TT move, killers, countermoves, butterfly history, **continuation history** (×2 ply), capture history (+ SEE), with a staged picker (`pick` swaps the best remaining move to the front)
- Check extension, mate-distance pruning, repetition detection (game history + in-search), halfmove-clock (rule50) evaluation damping
- **SF19-class search deltas (RKNUE10 track, branch RKE6):** razoring linear 339*depth, NMP cutNode gate with priorNMPFailHigh learning, IIR !allNode depth>=6 single -1, ProbCut margin 242-66*improving/probCutDepth depth-(imp?5:3) with softened return, Step15 capture futility/SEE margins/quiet history blend, Singular triple extensions with ttMoveHistory scalar + correction margins, LMR rescaled/1024 with statScore blend/moveCount*70, QS futilityBase=316 + SEE pruning/blended stand-pat, correction history pervasive in futility/LMR/singular terms, hindsight reduction depth adjustments, cutoffCnt tracking, update_all_stats bonuses/maluses

> **Every search constant above is a live runtime knob** — see the `Params` UCI option. Yes, we SPSA our pruning margins. (History weights default to 0 — the continuations are wired, SPSA decides if they earn their keep. Correction history is implemented but **off by default**; see below.)

### ⚡ Evaluation

Two evaluators, one interface (`nnue::Net` dispatch by file magic):

#### Live net — RKNUE9 (`RKNUE4` file format)

- **HalfKA NNUE**: 32 king buckets (mirrored), 11 piece types per bucket → 22528 inputs
- 256-wide feature transformer per side, **Stockfish-style pairwise product** (`a·b >> 9`-style mixing of accumulator halves), small clipped head (32 → 16), **8 output buckets** selected by piece count, PSQT residual
- Quantization: FT ×255 (i16), hidden ×64 (i16 weights, i32 biases), output/PSQT × QB·L2_SCALE (i32)
- **Incremental accumulator updates** as moves are made/unmade along the search path (per-ply stack in the searcher); king moves rebuild that perspective
- Trained to match Stockfish win probabilities with the **SF loss** (λ = 0.9 blend of SF eval win-probability and game result), category sampling (material rows = 12% of every epoch, draws ≤ 35%), factorized shared `(piece, square)` rows folded at export
- Loaded from `nnue.bin` in the working directory, next to the executable, or from the `ROOK_NNUE` environment variable (`ROOK_NNUE` wins). Newer RKE5-format files are tried first, then RKNUE4

#### Next track — RKNUE10 (SFNNv10 Threat Inputs + SF19 Search, **in development on branch RKE6**)

- **FullThreats** (Reckless port): 66864-dim threat feature transformer (pawn 6 targets incl. pawn-pawn, king attacker 8 slots), separate threat FT matrix summed with PST accumulator before pairwise activation, delta-diff incremental updates with mirror-flip rebuild
- Backward-compatible: old RKNUE4 nets load with zero threat rows (evaluations unchanged); new saves use MAGIC2 "RKNUE5\0\0"
- Trainer: sparse threat_ft/Adam, warm-start from RKNUE9, quantized export
- **SF19 search deltas** (cherry-picked from Stockfish 19 master): razoring linear 339*depth, NMP cutNode gate with priorNMPFailHigh, IIR !allNode depth>=6, ProbCut margin 242-66*improving, Step15 capture futility/SEE/quiet hist, Singular triple extensions with ttMoveHistory+correction, LMR rescaled/1024, QS futilityBase=316, correction history pervasive
- TB mate display fix: probe_dtz + TB score re-encode to MATE band (fixes +299.9 cp bug)
- Status: implemented, builds, tests pass; awaiting full training launch (8 converted datasets + champion corpus, SPRT gates @20ms/@100ms vs RKNUE9)

#### Experimental — RKE5 (SF19-class, **not promoted**)

- Dual-perspective HalfKA: two 512-wide accumulators, pairwise FT → L1 (16 neurons, i8) → SCReLU+ClippedReLU concat → L2 (32, **per-output-bucket** since RE1), PSQT residual, 8 output buckets
- Same `Net` enum/search integration; magic-bumped file format (`RKE5\x01`)
- Status: implemented, cross-checked (int↔float ≤ ~20 cp, features identical Rust↔Python), trained 4 generations — **rejected at the SPRT gate** (−511 Elo vs RKNUE9 at `rke5_re1`). Kept in-tree for the PyTorch/nettest path; see `lab.txt` (ROOK ELITE / RE1–RE15 / PT1)

#### Classical fallback (HCE)

- Hand-crafted eval with tapered middlegame/endgame piece-square tables (`src/values.rs`), bishop pair, pawn structure, rook files, mobility, development, king safety, outposts, and a material-scaled `scale·raw/90649` term
- Used automatically when no network loads (the engine proudly calls itself `-hce`), and selectively even with a net: `hybrid_mat` switches positions with ≥ threshold material imbalance to HCE

#### Correction history (CH1, implemented, off by default)

- Pawn and non-pawn zobrist keys (incremental, incl. castling/en-passant/promotion), `[2][16384]` tables at ×1024 scale
- SF-style updates from exact-bound node completions only (`delta = err·1024·base·(1+depth)/(256+|err|)`, `×255/256` decay), applied in `eval()` outside the raw-eval cache
- Tuned knobs: `corrhist_on` (default 0), `corrhist_weight`, `corrhist_scale`, `corrhist_gate`. v1/v2 both SPRT'd to ≈null; kept for a future redesign + SPSA pass

### 📚 Opening Book & Tablebases

- Polyglot `.bin` and PGN opening books (the Lichess bot plays the gm2001 book), with weighted-random, uniform or best-move selection (`BookMinWeight`, `BookBestMove`, `BookDepth`, `BookPgnPlies`)
- Books auto-load from `book.bin`/`book.pgn`/`books/` next to the executable; `makebook` CLI builds them
- **[Syzygy](https://www.chessprogramming.org/Syzygy_Bases)** tablebase probing via [shakmaty-syzygy](https://crates.io/crates/shakmaty-syzygy): root moves, in-search WDL probes after captures/pawn moves, `tbtest` self-test, `tbbench` on/off comparison

### ⏱️ Time Management

- Soft/hard limits with iterative-deepening stability factors (stable score → less time, falling score → more), soft-target mid-iteration stop (`iter_good`)
- Sudden death (increment = 0) uses Stockfish's default divisor 50 instead of 30 — 600+0 games no longer starve by move 190 (`exp/d25a-sudden-death`, merged)
- Pondering (`go ponder` / `ponderhit`) via a shared control block

## 🚀 Usage

### Build

Requires Rust (edition 2021). On Windows you'll want the MSVC build tools like any Rust binary.

```
cargo build --release
```

The binary lands at `target/release/rookchess` (`rookchess.exe` on Windows).

> ⚠️ **The network is not in git** (it's a 12 MB binary). Either train your own (see [Training](#-training--rooktoolchain)) or drop a compatible `nnue.bin` next to the executable — or set `ROOK_NNUE` to its path. Without one you get the classical eval.

### Run

```
./rookchess            # starts the UCI protocol
```

Works with any UCI GUI (Cute Chess, Arena, En Croissant, …). For Lichess, use the official [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) bridge pointing at the binary; our bot account is [RookChessBot](https://lichess.org/@/RookChessBot) (currently rapid ~2700).

### UCI options

| Option | Type | Default | Range | Description |
| --- | --- | --- | --- | --- |
| `Hash` | spin | `128` | 1–8192 | Transposition table size in MB |
| `Threads` | spin | `4` | 1–64 | Search threads |
| `Move Overhead` | spin | `100` | 0–5000 | Time in ms reserved per move for communication delay |
| `Ponder` | check | `false` | | Allow pondering (`go ponder` / `ponderhit`) |
| `SyzygyPath` | string | `<empty>` | | Syzygy tablebase folders |
| `OwnBook` | check | `true` | | Use the built-in opening book |
| `BookFile` | string | `<empty>` | | Extra book file(s)/folder(s) (`.bin` polyglot or `.pgn`) |
| `BookDepth` | spin | `20` | 0–200 | Maximum book ply |
| `BookMinWeight` | spin | `1` | 0–65535 | Minimum book move weight |
| `BookBestMove` | check | `false` | | Always play the highest-weighted book move |
| `BookPgnPlies` | spin | `24` | 1–200 | Plies per PGN game when building a book |
| `Params` | string | `<empty>` | | SPSA search knobs as `name=value,...` (dump with the `params` command) |

Standard chess only (no Chess960/FRC). `go nodes N` is honored for fixed-node searches.

### The `Params` knobs (SPSA surface)

Every search constant is a clamped atomic, settable live via `setoption name Params value k=v,...` and dumpable with the `params` command:

- **Pruning**: `razor_depth/margin`, `rfp_depth/margin`, `nmp_min_depth/base_red/depth_div/eval_div/eval_max`, `iir_min_depth`, `lmp_base/depth/improving_div`, `futility_depth/base/slope`, `see_quiet_depth/margin`, `see_capture_depth/margin`, `qs_futility`
- **LMR**: `lmr_base`, `lmr_div` (SPSA-tuned 2.25 → **1.528**), `lmr_pv/improving/check`, `lmr_hist_div` (8192 → **10971**), `lmr_capture_div`
- **Singular**: `singular_min_depth/depth_margin/margin/multi_margin`
- **ProbCut (RKENG2)**: `probcut_on/margin/improving/check_margin` (margin 242→**240**, improving 66→**52**, check 413→**446**)
- **Aspiration/time**: `aspiration_delta/max/grow/grow_add`, `falling_margin`, `rule50_div`
- **History weights**: `conthist_w1/w2`, `caphist_w` (all default 0)
- **Eval mixing**: `hybrid_mat` (material-imbalance threshold for HCE-over-NNUE)
- **Correction history**: `corrhist_on/weight/scale/gate`

### Extra commands

UCI extras: `bench`, `eval`, `params` (dump every search knob), `perft <depth>`, `tbinfo`, `tbtest`, `tbbench`.

Command line (no UCI):

| Command | What it does |
| --- | --- |
| `train <sources...> [opts]` | Train/re-train the RKNUE4 net (see Training) |
| `trainrke5 <sources...> [opts]` | Train the experimental RKE5 net (`src/train_rke5.rs`) |
| `evalnet <tsv> <net>` | Validation metrics + material probe for a saved net |
| `rke5eval <net> <fenfile>` | Raw white-POV evals of an RKE5 net (trainer cross-checks) |
| `rke5feats <fenfile>` | Sorted RKE5 feature lists per FEN (Rust↔Python feature cross-check) |
| `perft <depth> [fen]` | Perft with breakdown |
| `makebook ...` | Build polyglot/PGN opening books |
| `sprt ...` | Play an SPRT match from the CLI |
| `tbtest` / `tbbench` | Syzygy self-test / on-vs-off bench |

Yes, the engine can train nets, play SPRT matches against itself and probe tablebases, all from the same binary.

## 🛠️ Training & RookToolchain

The trainer lives in the same binary (`src/train.rs`): multi-source TSV input (`fen ⇥ cp ⇥ result`), a category sampler that enforces material/draw shares per epoch, game-disjoint validation sets, factorized shared rows, sparse Adam updates, and the SF win-probability loss. Build it with the fast profile:

```
cargo build --profile train --bin rookchess
.\target\train\rookchess.exe train oldposv8.tsv lich2018_eval.tsv@1.0 `
    --init base256_true.bin --epochs 2 --lr 1e-4 --loss sf --lambda 0.9 `
    --seed 7 --out my_net.bin
```

> ⚠️ **Train with `--lr 1e-4`.** The trainer default (1e-3) fine-tunes *way* too hot from a trained init and quietly costs ~50 Elo. Ask us how we know. (We measured. Twice. It was the lr.)

Current champion recipe (RKNUE9): oldposv8 + lich2018 `[%eval]` 3.5M + chessmont_sf 1.19M + test80 8M, init `base256_true`, SF loss λ=0.9, lr 1e-4, 2 epochs, seed 7. A newer stack (RKNUE10: + deep_elite + gensfen_relabel) ties it in SPRT and serves as the next training anchor.

The RKE5 trainer (`trainrke5`) mirrors the RKNUE9 recipe in a second trainer (sparse FT Adam, category sampling, factorized shared FT + material-initialized shared PSQT, per-file `@limit` doses, seed-deterministic exports). See `lab.txt` for the full experiment log.

**RookToolchain** (`rooktoolchain.bat` / `tools/rooktoolchain.py`) automates the full pipeline we use:

```
rooktoolchain.bat pipeline 2018-05
```

1. **Download** a monthly Lichess dump from the open database — 5 parallel range segments (the server 429s above ~5 concurrent connections), SHA256-verified
2. **Extract** positions that carry Lichess `[%eval]` analysis (quiet positions only) — no local labelling needed
3. **Train** oldposv8 + all extracted months + SF-labelled chessmont games at the recipe above
4. **Stage + SPRT** the result against the current champion

Supporting tools in `tools/`: `sprt.py` (Wald SPRT match runner), `spsa.py` (parameter tuning), `screen.py` (SF16 agreement/MAE screen), `cross_check_rke5.py` (int↔float net cross-check), `watchdog.py` (runaway-process guard used for every long run), `rke5_data.py` / `train_rke5.py` (Python reference for RKE5). **Everything long runs under the watchdog.**

Training data comes from the [Lichess open database](https://database.lichess.org/) (CC0): real human games, labelled by Stockfish / Lichess analysis.

## 📊 Results

- **Lichess bot** ([RookChessBot](https://lichess.org/@/RookChessBot)): rapid ~2700, blitz ~2650, bullet ~2640 (late Dec 2026, still climbing)
- **SPSA tuning** (atomic knobs: LMR family + ProbCut): **+10.7 Elo pooled @1600 games @100ms** — adopted and baked as defaults
- **Sudden-death fix** (TM divisor 50 when inc=0): merged and deployed — the bot gained ~45 rapid Elo in its first days on the fixed build
- **RKE5 generations**: v1 −609 Elo, v3 −759, v4 (champion recipe) −527, RE1 (per-bucket head) −511 vs RKNUE9 — all rejected at the SPRT gate with named causes (bucket starvation, compressed material scale, untrained PSQT, noisy labels). The architecture is parked pending a GPU/PyTorch path (`lab.txt` PT1)
- **Correction history**: implemented twice, SPRT-null both times (~0 Elo @1600g pooled) — kept off pending a redesign
- The full experiment history (every SPRT verdict, diagnosis and dead end) lives in `lab.txt` + `discoveries.txt`

## 🙏 Resources

- [Lichess open database](https://database.lichess.org/) (CC0) — the games and evaluations everything is trained on
- [Stockfish](https://stockfishchess.org/) — labels for the SF-labelled corpora, and the loss/architecture reference
- [chess](https://crates.io/crates/chess) crate — move generation
- [shakmaty](https://crates.io/crates/shakmaty) / [shakmaty-syzygy](https://crates.io/crates/shakmaty-syzygy) — board representation and Syzygy probing
- [sfbinpack](https://crates.io/crates/sfbinpack) — converter input for Stockfish binpack test data
- [Chess Programming Wiki](https://www.chessprogramming.org/) — just the goats

## 📜 License

No license file yet — **please ask before reusing code or networks.** (We'll pick one eventually... the lichess-bot bridge and training data have their own terms, see their pages.)
