# ♜ RookChess ♜

**A UCI chess engine in Rust with a HalfKA NNUE evaluation — and a soft spot for rooks.**

[![Lichess: RookChessBot](https://img.shields.io/badge/lichess-RookChessBot-black?logo=lichess)](https://lichess.org/@/RookChessBot) [![Rust](https://img.shields.io/badge/rust-2021-orange?logo=rust)](https://www.rust-lang.org/) [![Engine](https://img.shields.io/badge/engine-RKNUE7-7b2ff2)](#-results) [![GitHub stars](https://img.shields.io/github/stars/mewplush/RookChess?style=flat)](https://github.com/mewplush/RookChess/stargazers)

♙ ♘ ♗ ♖ ♕ ♔ ♚ ♛ ♜ ♝ ♞ ♟︎

**[♜ Challenge RookChessBot on Lichess](https://lichess.org/@/RookChessBot)**

[Features](#-features) · [Usage](#-usage) · [UCI options](#uci-options) · [Training](#-training--rooktoolchain) · [Results](#-results)

## ✨ Features

### ♟️ Move Generation

- Legal move generation via the **[chess](https://crates.io/crates/chess)** crate (bitboards, castling, en passant, promotions)
- **[Perft](https://www.chessprogramming.org/Perft)** built in (`perft <depth>`) to keep movegen honest

### 🧠 Search

- **[Iterative deepening](https://www.chessprogramming.org/Iterative_Deepening)** **[alpha-beta](https://www.chessprogramming.org/Alpha-Beta)** with **[aspiration windows](https://www.chessprogramming.org/Aspiration_Windows)**
- **[Quiescence search](https://www.chessprogramming.org/Quiescence_Search)** with futility pruning
- **[Transposition table](https://www.chessprogramming.org/Transposition_Table)** shared across search threads (lazy SMP via the `Threads` option)
- **[Null move pruning](https://www.chessprogramming.org/Null_Move_Pruning)**, **[reverse futility pruning](https://www.chessprogramming.org/Reverse_Futility_Pruning)**, **[razoring](https://www.chessprogramming.org/Razoring)**, futility pruning and **[late move pruning](https://www.chessprogramming.org/Futility_Pruning#MoveCountBasedPruning)**
- **[Late move reductions](https://www.chessprogramming.org/Late_Move_Reductions)** tuned by history, **[internal iterative reductions](https://www.chessprogramming.org/Internal_Iterative_Reductions)**, SEE-based pruning for quiet and capture moves
- **[Singular extensions](https://www.chessprogramming.org/Singular_Extensions)** with multi-cut detected by a reduced singular search
- Pondering (`go ponder` / `ponderhit`), killers, countermoves and **[history](https://www.chessprogramming.org/History_Heuristic)** move ordering

> Every search constant above is a live runtime knob — see the `Params` UCI option. Yes, we SPSA our pruning margins.

### ⚡ Evaluation

- **HalfKA [NNUE](https://www.chessprogramming.org/NNUE)**: 32 king buckets, 256-wide accumulator per side with Stockfish-style pairwise product, small hidden layers (32 → 16), 8 output buckets selected by piece count
- Incremental accumulator updates as moves are made/unmade
- Trained to match Stockfish win probabilities (SF loss, λ = 0.9)
- No network found? The engine falls back to a classical hand-crafted evaluation (and proudly calls itself `-hce`)

The network is loaded from `nnue.bin` in the working directory, next to the executable, or from the `ROOK_NNUE` environment variable.

### 📚 Opening Book & Tablebases

- Polyglot `.bin` and PGN opening books (the Lichess bot plays the gm2001 book), with weighted-random, uniform or best-move selection
- **[Syzygy](https://www.chessprogramming.org/Syzygy_Bases)** tablebase probing via [shakmaty-syzygy](https://crates.io/crates/shakmaty-syzygy)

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

Works with any UCI GUI (Cute Chess, Arena, En Croissant, …). For Lichess, use the official [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) bridge pointing at the binary; our bot account is [RookChessBot](https://lichess.org/@/RookChessBot).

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

Standard chess only (no Chess960/FRC).

### Extra commands

UCI extras: `bench`, `eval`, `params` (dump every search knob), `perft <depth>`, `tbinfo`, `tbtest`, `tbbench`.

Command line (no UCI): `train <sources...>`, `evalnet <tsv> <net>`, `perft <depth>`, `makebook ...`, `sprt ...`. Yes, the engine can play strength-estimation matches against itself from the CLI.

## 🛠️ Training & RookToolchain

The trainer lives in the same binary (`src/train.rs`): multi-source TSV input (`fen ⇥ cp ⇥ result`), a category sampler that enforces material/draw shares per epoch, game-disjoint validation sets, and the SF win-probability loss. Build it with the fast profile:

```
cargo build --profile train --bin rookchess
.\target\train\rookchess.exe train oldposv8.tsv lich2018_eval.tsv@1.0 `
    --init base256_true.bin --epochs 2 --lr 1e-4 --loss sf --lambda 0.9 `
    --seed 7 --out my_net.bin
```

> ⚠️ **Train with `--lr 1e-4`.** The trainer default (1e-3) fine-tunes *way* too hot from a trained init and quietly costs ~50 Elo. Ask us how we know. (We measured. Twice. It was the lr.)

**RookToolchain** (`rooktoolchain.bat` / `tools/rooktoolchain.py`) automates the full pipeline we use:

```
rooktoolchain.bat pipeline 2018-05
```

1. **Download** a monthly Lichess dump from the open database — 5 parallel range segments (the server 429s above ~5 concurrent connections), SHA256-verified
2. **Extract** positions that carry Lichess `[%eval]` analysis (quiet positions only) — no local labelling needed
3. **Train** oldposv8 + all extracted months + SF-labelled chessmont games at the recipe above
4. **Stage + SPRT** the result against the current champion (`engines/RKNUE7`)

Training data comes from the [Lichess open database](https://database.lichess.org/) (CC0): real human games, labelled by Stockfish / Lichess analysis.

## 📈 Results

Measured with the built-in SPRT harness (20 ms/move, colour-reversed opening pairs), never just vibes:

| Match | Result |
| --- | --- |
| RKNUE6 vs base net | **+139.5 Elo** |
| RKNUE7 vs RKNUE6 @20 ms | **+37.4 Elo** (H1 accepted @560 games) |
| RKNUE7 vs RKNUE6 @100 ms | **+33.1 Elo** (@400 games) |

RKNUE7's net (`mix_lic2018_chess_lr4`) = oldposv8 + Jan-2018 `[%eval]` extraction + SF-labelled chessmont games, trained at lr=1e-4. The changelog of every net, match and rejected experiment is in `nets/MANIFEST.md` (locally maintained).

## 🙏 Resources

- [Lichess open database](https://database.lichess.org/) (CC0) — the games and evaluations everything is trained on
- [Stockfish](https://stockfishchess.org/) — labels for the SF-labelled corpora
- [chess](https://crates.io/crates/chess) crate — move generation
- [shakmaty](https://crates.io/crates/shakmaty) / [shakmaty-syzygy](https://crates.io/crates/shakmaty-syzygy) — board representation and Syzygy probing
- [sfbinpack](https://crates.io/crates/sfbinpack) — converter input for Stockfish binpack test data
- [Chess Programming Wiki](https://www.chessprogramming.org/) — the literature behind every bullet above

## 📜 License

No license file yet — **please ask before reusing code or networks.** (We'll pick one eventually; the lichess-bot bridge and training data have their own terms, see their pages.)

<sub>RookChess is an independent project, not affiliated with Lichess.</sub>
