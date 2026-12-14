"""Pentanomial (paired-opening) Elo CI from per-game JSONL logs (K7).

Reads rookmatch2 per-game records (written via sprt.py --per-game-log):
{sseed, game, pair, opening, a_white, white_result, plies}. Games come in
colour-swapped pairs (same seed+pair), so pair scores are correlated and
the pair-level (pentanomial) variance is smaller than the per-game
trinomial variance. Reports both CIs from the same games.

Usage: penta.py [games.jsonl ...]   (default: latest 3 logs/*.games.jsonl,
each analysed separately)
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def score_to_elo(s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def elo_ci_trinomial(w, d, l, z=1.96):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 0.0
    s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0 - s) ** 2) / n
    se = math.sqrt(var / n)
    return score_to_elo(s), score_to_elo(s - z * se), score_to_elo(s + z * se)


def a_score(rec):
    wr = rec["white_result"]
    if wr == "1/2":
        return 0.5
    white_won = wr == "1-0"
    return 1.0 if white_won == bool(rec["a_white"]) else 0.0


def analyse(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    scores = [a_score(r) for r in recs]
    w = sum(1 for s in scores if s == 1.0)
    d = sum(1 for s in scores if s == 0.5)
    l = sum(1 for s in scores if s == 0.0)
    e_tri, lo_tri, hi_tri = elo_ci_trinomial(w, d, l)

    pairs = defaultdict(list)
    for r, s in zip(recs, scores):
        pairs[(r["seed"], r["pair"])].append(s)
    pair_x = [sum(v) / 2.0 for v in pairs.values() if len(v) == 2]
    cats = {0.0: 0, 0.5: 0, 1.0: 0, 1.5: 0, 2.0: 0}
    for v in pairs.values():
        if len(v) == 2:
            cats[round(sum(v), 1)] = cats.get(round(sum(v), 1), 0) + 1
    n_pairs = len(pair_x)
    if n_pairs >= 2:
        mean = sum(pair_x) / n_pairs
        var = sum((x - mean) ** 2 for x in pair_x) / (n_pairs - 1)
        se = math.sqrt(var / n_pairs)
        e_p = score_to_elo(mean)
        lo_p, hi_p = score_to_elo(mean - 1.96 * se), score_to_elo(mean + 1.96 * se)
        width_ratio = (hi_p - lo_p) / max(hi_tri - lo_tri, 1e-9)
        print(f"{Path(path).name}: games={len(recs)} pairs={n_pairs} W-D-L={w}-{d}-{l}")
        print(f"  trinomial: Elo {e_tri:+.1f} CI [{lo_tri:+.1f},{hi_tri:+.1f}] width {hi_tri-lo_tri:.1f}")
        print(f"  pentanomial: Elo {e_p:+.1f} CI [{lo_p:+.1f},{hi_p:+.1f}] width {hi_p-lo_p:.1f} "
              f"(ratio {width_ratio:.2f})")
        print(f"  pair categories LL/LD/1pt/WD/WW: {cats[0.0]}/{cats[0.5]}/{cats[1.0]}/{cats[1.5]}/{cats[2.0]}")
    else:
        print(f"{Path(path).name}: games={len(recs)} pairs={n_pairs} (need >=2 complete pairs); "
              f"trinomial Elo {e_tri:+.1f} CI [{lo_tri:+.1f},{hi_tri:+.1f}]")


def main():
    files = sys.argv[1:]
    if not files:
        cand = sorted(Path("logs").glob("*.games.jsonl"), key=lambda p: p.stat().st_mtime)
        files = [str(p) for p in cand[-3:]]
    if not files:
        print("no *.games.jsonl files found (run sprt.py with --per-game-log first)")
        return 1
    for f in files:
        analyse(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
