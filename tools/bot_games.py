"""Fetch RookChessBot's lichess games (NDJSON snapshot) and summarize.

Token is read from RookLichess/lichess-bot/config.yml (never printed).
Snapshot saved to D:\\nnue-data\\bot_games\\games_<UTCstamp>.ndjson so
bot_analyze.py can work offline. Prints W/D/L from the bot's perspective.

Usage: bot_games.py [--max N] [--no-save] [--quiet]
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

CONFIG = Path(r"C:\Users\Pc-Ryzen3\OneDrive\Área de Trabalho\RookLichess\lichess-bot\config.yml")
OUTDIR = Path(r"D:\nnue-data\bot_games")
API = "https://lichess.org"


def read_token():
    txt = CONFIG.read_text(encoding="utf-8")
    m = re.search(r'^token:\s*"([^"]+)"', txt, re.M)
    if not m:
        raise SystemExit(f"token not found in {CONFIG}")
    return m.group(1)


def get(url, token, ndjson=False, timeout=60):
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/x-ndjson" if ndjson else "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def result_for_bot(g, botname):
    """Return 'W', 'D' or 'L' from the bot's perspective."""
    w = (g.get("players", {}).get("white", {}).get("user") or {}).get("name", "")
    b = (g.get("players", {}).get("black", {}).get("user") or {}).get("name", "")
    if w.lower() == botname.lower():
        color = "white"
    elif b.lower() == botname.lower():
        color = "black"
    else:
        return None
    win = g.get("winner")
    if win is None:
        return "D"
    return "W" if win == color else "L"


def summarize(games, botname, quiet=False, show_losses=15):
    w = d = l = 0
    by_speed = {}
    losses = []
    for g in games:
        res = result_for_bot(g, botname)
        if res is None or g.get("variant", "standard") != "standard":
            continue
        if g.get("status") in ("noStart", "aborted", "created"):
            continue
        w += res == "W"
        d += res == "D"
        l += res == "L"
        sp = g.get("speed", "?")
        c = by_speed.setdefault(sp, [0, 0, 0])
        c[0] += res == "W"
        c[1] += res == "D"
        c[2] += res == "L"
        if res == "L":
            opp_color = "black" if (g.get("players", {}).get("white", {}).get("user") or {}).get("name", "").lower() == botname.lower() else "white"
            opp = g.get("players", {}).get(opp_color, {})
            losses.append((g.get("createdAt", 0), g.get("id"), sp, g.get("clock"), opp.get("user", {}).get("name", "?"), opp.get("rating"), g.get("status"), len(g.get("moves", "").split()) if g.get("moves") else 0))
    print(f"games {w + d + l}  W-D-L {w}-{d}-{l}  score {100 * (w + 0.5 * d) / max(1, w + d + l):.1f}%")
    for sp, (sw, sd, sl) in sorted(by_speed.items()):
        print(f"  {sp:10s} {sw + sd + sl:4d}  W-D-L {sw}-{sd}-{sl}")
    if not quiet and losses:
        print(f"\nmost recent losses ({len(losses)} total):")
        for ts, gid, sp, clock, opp, rating, status, plies in sorted(losses, reverse=True)[:show_losses]:
            day = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%m-%d %H:%M") if ts else "?"
            tc = f"{clock.get('initial', '?')}+{clock.get('increment', '?')}" if clock else "?"
            print(f"  {day}  {gid}  {sp:8s} {tc:8s} vs {opp} ({rating})  {status}  plies={plies}")
    return w, d, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    token = read_token()
    acc = json.loads(get(f"{API}/api/account", token))
    botname = acc["username"]
    print(f"bot: {botname}  bullet/b/m/r {acc['perfs']['bullet']['rating']}/{acc['perfs']['blitz']['rating']}/{acc['perfs']['rapid']['rating']}/{acc['perfs']['classical']['rating']}  games {acc['count']['all']}")

    url = f"{API}/api/games/user/{urllib.parse.quote(botname)}?max={args.max}&moves=true&clocks=true&opening=true&pgnInJson=true&finished=true"
    raw = get(url, token, ndjson=True, timeout=120)
    games = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    games = [g for g in games if g.get("variant", "standard") == "standard"]
    summarize(games, botname, quiet=args.quiet)
    if not args.no_save:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = OUTDIR / f"games_{stamp}.ndjson"
        out.write_bytes(raw)
        print(f"saved {out} ({len(games)} standard games)")


if __name__ == "__main__":
    main()
