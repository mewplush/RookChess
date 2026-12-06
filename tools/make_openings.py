#!/usr/bin/env python3
"""Build tools/openings_san.txt: a diverse pool of normal opening lines.

Source: lichess-org/chess-openings (CC0). The a-e.tsv files contain
`eco <TAB> name <TAB> pgn`. We keep one line per ECO code (closest to 10 plies),
deduplicate transpositions by position, and shuffle deterministically so that
`--openings N` samples across opening families instead of taking only A-codes.

Usage:
    python tools/make_openings.py
"""
import csv
import glob
import os
import random
import re

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "openings_src")
OUT = os.path.join(HERE, "openings_san.txt")
TARGET_PLIES = 10
MIN_PLIES, MAX_PLIES = 6, 12
SEED = 7


def parse(pgn):
    """Return (final board, SAN tokens) or None if the line is not legal."""
    tokens = re.sub(r"\d+\.+", " ", pgn).split()
    board = chess.Board()
    for san in tokens:
        try:
            board.push_san(san)
        except ValueError:
            return None
    return board, tokens


def main():
    per_eco = {}
    files = sorted(glob.glob(os.path.join(SRC, "*.tsv")))
    if not files:
        raise SystemExit(f"no source TSVs in {SRC}")
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                eco = (row.get("eco") or "").strip()
                pgn = (row.get("pgn") or "").strip()
                if not eco or not pgn:
                    continue
                parsed = parse(pgn)
                if parsed is None:
                    continue
                board, tokens = parsed
                plies = len(tokens)
                if not (MIN_PLIES <= plies <= MAX_PLIES):
                    continue
                san = " ".join(tokens)
                rank = (abs(plies - TARGET_PLIES), plies, san)
                per_eco.setdefault(eco, []).append((rank, san, board.epd()))

    chosen, positions = [], set()
    for eco in sorted(per_eco):
        for _, san, key in sorted(per_eco[eco]):
            if key in positions:
                continue
            positions.add(key)
            chosen.append(san)
            break

    random.Random(SEED).shuffle(chosen)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Normal opening lines from lichess-org/chess-openings (CC0).\n")
        fh.write(f"# {len(chosen)} lines, one per ECO code, {MIN_PLIES}-{MAX_PLIES} plies, seed {SEED}.\n")
        fh.write("# Consumed by tools/rookmatch2.py when no FEN book is supplied.\n")
        for san in chosen:
            fh.write(san + "\n")
    print(f"wrote {len(chosen)} openings to {OUT}")


if __name__ == "__main__":
    main()
