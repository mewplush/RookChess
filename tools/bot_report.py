"""Cumulative RookChessBot lost-game report (improvement base) from master JSONL.

Master: D:\\nnue-data\\bot_games\\loss_analysis_all.jsonl (one JSON row per bot
move analysed by tools/bot_analyze.py). Report: logs/bot_loss_report.md.

All differences are from the BOT's perspective:
  div      = rc_before - sf_before   (>0 = engine more optimistic than SF)
  sf_drop  = sf_before - sf_after    (SF: cp lost by the played move)
  rc_drop  = rc_before - rc_after    (engine: cp it saw the move lose)
  missed   = sf_drop >= 150 and rc_drop < 60

Positions where either engine already sees |eval| >= 1000 are "decisive" and
are excluded from divergence statistics and top lists (mate-distance clamping
would otherwise dominate them); they are counted and reported.

Usage: bot_report.py [--master PATH] [--out PATH]
"""
import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MASTER = Path(r"D:\nnue-data\bot_games\loss_analysis_all.jsonl")
OUT = ROOT / "logs" / "bot_loss_report.md"
DECISIVE = 1000


def fmt_ts(ms):
    if not ms:
        return "?"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")


def load_master(path=MASTER):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def contested(r):
    return abs(r["rc_before"]) < DECISIVE and abs(r["sf_before"]) < DECISIVE


def build(rows, out_path=OUT):
    out_path = Path(out_path)
    if not rows:
        out_path.write_text("# RookChessBot lost games - engine readings vs Stockfish\n\n(no analysed moves yet)\n", encoding="utf-8")
        return ""

    games = {}
    for r in rows:
        games.setdefault(r["game"], []).append(r)
    crows = [r for r in rows if contested(r)]
    ndec = len(rows) - len(crows)

    nets = sorted({r.get("net", "?") for r in rows})
    mvs = sorted({r.get("mv_ms") for r in rows if r.get("mv_ms") is not None})
    sfs = sorted({r.get("sf_d") for r in rows if r.get("sf_d") is not None})
    eng_bits = ", ".join(f"net {n}" for n in nets)
    if mvs:
        eng_bits += f" @{'/'.join(str(x) for x in mvs)} ms"
    if sfs:
        eng_bits += f" vs SF16 depth {'/'.join(str(x) for x in sfs)}"

    L = []
    L.append("# RookChessBot lost games - engine readings vs Stockfish")
    L.append("")
    L.append(f"- improvement-base master: `{len(rows)}` bot moves across `{len(games)}` lost games "
             f"(`{len(crows)}` contested; `{ndec}` decisive positions with |eval| >= {DECISIVE} excluded from stats)")
    L.append(f"- engine: RookChess champion ({eng_bits}); reference: Stockfish 16")
    L.append("- all numbers from the **bot's perspective**: `div = rc - sf` (>0 = engine more optimistic than SF); "
             "`sf_drop`/`rc_drop` = cp lost across the played move; "
             "`missed` = SF says the move lost >=150 cp while the engine's own eval saw <60 cp.")
    L.append("")

    # ---- per game ----
    L.append("## Per game")
    L.append("")
    L.append("| game | date UTC | speed | TC | color | moves | contested | mean div | opt>=100 | pess<=-100 | SF blunders | missed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    per = []
    for gid, rr in games.items():
        rr0 = rr[0]
        cr = [r for r in rr if contested(r)]
        divs = [r["div"] for r in cr]
        bl = [r for r in cr if r["sf_drop"] >= 150]
        per.append({
            "gid": gid, "ts": rr0.get("ts", 0), "speed": rr0.get("speed", "?"),
            "tc": rr0.get("tc", "?"), "color": rr0.get("color", "?"), "n": len(rr), "cn": len(cr),
            "mean": statistics.mean(divs) if divs else 0.0,
            "opt": sum(d >= 100 for d in divs), "pess": sum(d <= -100 for d in divs),
            "bl": len(bl), "missed": sum(r["missed"] for r in bl),
        })
    per.sort(key=lambda p: p["ts"], reverse=True)
    for p in per:
        L.append(f"| {p['gid']} | {fmt_ts(p['ts'])} | {p['speed']} | {p['tc']} | {p['color']} | {p['n']} | {p['cn']} | "
                 f"{p['mean']:+.0f} | {p['opt']} | {p['pess']} | {p['bl']} | {p['missed']} |")

    # ---- phase aggregates ----
    L.append("")
    L.append("## Aggregates by phase (contested positions)")
    L.append("")
    L.append("| phase | moves | mean div | median |div| | opt>=100 | pess<=-100 | SF blunders (>=150) | engine saw (>=100) | missed (<60) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ph in ("opening", "middlegame", "endgame"):
        rr = [r for r in crows if r["phase"] == ph]
        if not rr:
            continue
        bl = [r for r in rr if r["sf_drop"] >= 150]
        L.append(f"| {ph} | {len(rr)} | {statistics.mean(r['div'] for r in rr):+.0f} | "
                 f"{statistics.median(abs(r['div']) for r in rr):.0f} | "
                 f"{sum(r['div'] >= 100 for r in rr)} | {sum(r['div'] <= -100 for r in rr)} | "
                 f"{len(bl)} | {sum(r['rc_drop'] >= 100 for r in bl)} | {sum(r['missed'] for r in bl)} |")
    if crows:
        bl = [r for r in crows if r["sf_drop"] >= 150]
        L.append("")
        L.append(f"**Overall:** {len(crows)} contested bot moves across {len(games)} games; mean div "
                 f"{statistics.mean(r['div'] for r in crows):+.0f} cp (mean |div| {statistics.mean(abs(r['div']) for r in crows):.0f} cp); "
                 f"{len(bl)} SF-blunders (>=150 cp): engine saw {sum(r['rc_drop'] >= 100 for r in bl)}, "
                 f"missed {sum(r['missed'] for r in bl)}.")

    def rowline(r):
        return (f"| {r['game']} | {r['fullmove']}. {r['san']} | {r['phase']} | {r['div']:+.0f} | "
                f"{r['rc_before']:+d} | {r['sf_before']:+d} | {r['sf_drop']:+.0f} | {r['rc_drop']:+.0f} | "
                f"`{r['rc_top'] or '-'}` / `{r['sf_top'] or '-'}` | `{r['fen']}` |")

    L.append("")
    L.append("## Top blind spots - engine more optimistic than SF about the bot's position (contested)")
    L.append("")
    L.append("| game | move | phase | div | rc | sf | sf_drop | rc_drop | rc_top / sf_top | fen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(crows, key=lambda r: -r["div"])[:15]:
        L.append(rowline(r))

    L.append("")
    L.append("## Top missed blunders - SF says the played move lost >=150 cp, engine's own eval saw <60 cp")
    L.append("")
    L.append("| game | move | phase | div | rc | sf | sf_drop | rc_drop | rc_top / sf_top | fen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted((r for r in crows if r["missed"]), key=lambda r: -r["sf_drop"])[:15]:
        L.append(rowline(r))

    L.append("")
    L.append("## Biggest SF blunders (contested, for loss attribution)")
    L.append("")
    L.append("| game | move | phase | sf_drop | rc_drop | missed? | rc | sf | fen |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted((r for r in crows if r["sf_drop"] >= 150), key=lambda r: -r["sf_drop"])[:15]:
        L.append(f"| {r['game']} | {r['fullmove']}. {r['san']} | {r['phase']} | {r['sf_drop']:+.0f} | "
                 f"{r['rc_drop']:+.0f} | {'YES' if r['missed'] else 'no'} | {r['rc_before']:+d} | {r['sf_before']:+d} | `{r['fen']}` |")

    text = "\n".join(L) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=str(MASTER))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    rows = load_master(args.master)
    build(rows, args.out)
    print(f"report {args.out} from {len(rows)} rows / {len({r['game'] for r in rows})} games")


if __name__ == "__main__":
    main()
