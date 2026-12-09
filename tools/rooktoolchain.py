#!/usr/bin/env python3
"""RookToolchain: download -> extract -> train -> SPRT, in one command.

Wraps the proven pipeline (the one that produced RKNUE7):

  1. month YYYY-MM   Download a lichess standard-rated monthly dump from
                     database.lichess.org as 5 parallel curl range segments
                     (the server 429s above ~5 concurrent connections),
                     concatenate and SHA256-verify against sha256sums.txt.
  2. extract <pgn>   Pull eval-labelled quiet positions out of the dump
                     with tools/chessmont2tsv.py (no local Stockfish labelling).
  3. trainmix        Train oldposv8 + every lich*_eval.tsv in the data dir
                     (+ chessmont_sf.tsv if present) at the bake_sf recipe:
                     init base256_true, SF loss, lambda 0.9, lr 1e-4, seed 7.
                     (lr 1e-4 matters: the trainer default 1e-3 loses ~50 Elo.)
  4. stage <net>     Copy release exe + net into engines/<name>/.
  5. sprt <engine>   SPRT vs the current champion (engines/RKNUE7) @20ms.
  6. pipeline YYYY-MM  month + extract + trainmix + stage + sprt, end to end.

Examples:
  rooktoolchain.bat pipeline 2018-05
  rooktoolchain.bat month 2018-05
  rooktoolchain.bat trainmix --out nets\\mix_may.bin
  rooktoolchain.bat sprt engines\\mix_may --max 1040
  python tools/rooktoolchain.py pipeline 2018-05 --dry-run
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.environ.get("ROOK_DATA_DIR", r"D:\nnue-data"))
DB_URL = "https://database.lichess.org/standard"
SUMS_URL = f"{DB_URL}/sha256sums.txt"
RELEASE_EXE = ROOT / "target" / "release" / "rookchess.exe"
CHAMPION = ROOT / "engines" / "RKNUE7"
OLD_POS = ROOT / "data" / "tsv" / "oldposv8.tsv"
BASE_NET = ROOT / "nets" / "base256_true.bin"
SEGMENTS = 5  # lichess database server 429s above ~5 concurrent connections


def run(cmd, log=None, cwd=ROOT, dry=False):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if dry:
        return 0
    fh = open(log, "ab") if log else None
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd),
                           stdout=fh or None, stderr=subprocess.STDOUT if fh else None)
    finally:
        if fh:
            fh.close()
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}): {cmd[0]} ...")
    return p.returncode


def curl_head_size(url):
    out = subprocess.run(["curl.exe", "-sI", "-L", url], capture_output=True, text=True)
    sizes = re.findall(r"(?i)content-length:\s*(\d+)", out.stdout)
    if not sizes:
        raise SystemExit(f"could not HEAD {url}")
    return int(sizes[-1])


def expected_sha(filename):
    sums = subprocess.run(["curl.exe", "-sL", SUMS_URL], capture_output=True, text=True).stdout
    for line in sums.splitlines():
        if line.strip().endswith(filename):
            return line.split()[0].strip().lower()
    raise SystemExit(f"no sha256sums.txt entry for {filename}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_range(url, start, end, dest):
    cmd = ["curl.exe", "-sL", "-r", f"{start}-{end}", "-o", str(dest), url]
    print(f"  segment {start}-{end} -> {dest.name}")
    subprocess.run(cmd, check=False)
    if not dest.exists() or dest.stat().st_size != end - start + 1:
        # One sequential retry (handles transient 429/drop).
        print(f"  retrying segment {start}-{end} sequentially")
        subprocess.run(cmd, check=False)
    return dest.exists() and dest.stat().st_size == end - start + 1


def month_name(yyyymm):
    if not re.fullmatch(r"\d{4}-\d{2}", yyyymm):
        raise SystemExit(f"invalid month {yyyymm!r}, expected YYYY-MM")
    return f"lichess_db_standard_rated_{yyyymm}.pgn.zst"


def eval_tsv_name(yyyymm):
    y, m = yyyymm.split("-")
    return f"lich{y}_{m}_eval.tsv"


def do_month(yyyymm, dry=False):
    fname = month_name(yyyymm)
    url = f"{DB_URL}/{fname}"
    dest = DATA / fname
    if dest.exists() and not dry:
        print(f"{dest} already present ({dest.stat().st_size:,} bytes), skipping download")
        return dest
    if dry:
        print(f"[dry-run] would download {url} -> {dest} in {SEGMENTS} parallel range segments")
        return dest
    DATA.mkdir(parents=True, exist_ok=True)
    total = curl_head_size(url)
    print(f"{fname}: {total:,} bytes")
    parts = DATA / f"parts_{yyyymm}"
    parts.mkdir(exist_ok=True)
    seg = (total + SEGMENTS - 1) // SEGMENTS
    jobs = []
    for i in range(SEGMENTS):
        start = i * seg
        end = min((i + 1) * seg - 1, total - 1)
        jobs.append((start, end, parts / f"part{i}"))
    with ThreadPoolExecutor(max_workers=SEGMENTS) as ex:
        results = list(ex.map(lambda j: download_range(url, *j), jobs))
    if not all(results):
        raise SystemExit(f"segment download failed; parts kept in {parts}")
    print("concatenating...")
    with open(dest, "wb") as out:
        for _, _, p in jobs:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 8 << 20)
    exp = expected_sha(fname)
    got = sha256(dest)
    print(f"sha256 expected {exp}\n       actual   {got}")
    if got != exp:
        raise SystemExit("CHECKSUM MISMATCH - parts and file kept for inspection")
    shutil.rmtree(parts)
    print("download complete and verified")
    return dest


def do_extract(pgn, out=None, dry=False):
    pgn = Path(pgn)
    if out is None:
        m = re.search(r"rated_(\d{4})-(\d{2})\.pgn\.zst$", pgn.name)
        out = DATA / (f"lich{m.group(1)}_{m.group(2)}_eval.tsv" if m else (pgn.stem + "_eval.tsv"))
    out = Path(out)
    if out.exists() and not dry:
        print(f"{out} already exists, skipping extraction")
        return out
    log = ROOT / "logs" / f"extract_{pgn.stem}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-u", HERE / "chessmont2tsv.py", pgn,
           "-o", out, "--workers", "4", "--min-elo", "1500",
           "--skip-plies", "8", "--every", "1", "--max-cp", "1500",
           "--max-positions", "3500000", "--batch", "2000", "--seed", "7"]
    run(cmd, log=log, dry=dry)
    return out


def auto_sources():
    srcs = [str(OLD_POS)]
    pat = re.compile(r"^lich\d{4}(_\d{2})?_eval\.tsv$")
    for p in sorted(DATA.glob("lich*_eval.tsv")):
        if pat.match(p.name):
            srcs.append(f"{p}@1.0")
    chess = DATA / "chessmont_sf.tsv"
    if chess.exists():
        srcs.append(f"{chess}@1.0")
    return srcs


def do_trainmix(out, sources=None, dry=False):
    if not RELEASE_EXE.exists() and not dry:
        raise SystemExit(f"release exe missing: {RELEASE_EXE} (build it first)")
    srcs = sources or auto_sources()
    log = ROOT / "logs" / f"train_{Path(out).stem}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [RELEASE_EXE, "train", *srcs,
           "--init", BASE_NET, "--epochs", "2", "--lr", "1e-4",
           "--batch", "4096", "--loss", "sf", "--lambda", "0.9",
           "--seed", "7", "--threads", "3", "--force-save",
           "--out", out]
    run(cmd, log=log, dry=dry)
    return Path(out)


def do_stage(net, folder=None, dry=False):
    net = Path(net)
    folder = Path(folder) if folder else ROOT / "engines" / net.stem
    print(f"staging {net.name} -> {folder} (exe {RELEASE_EXE.name})")
    if dry:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RELEASE_EXE, folder / "rookchess.exe")
    shutil.copy2(net, folder / "nnue.bin")
    return folder


def do_sprt(engine_dir, max_games=400, movetime=20, champ=CHAMPION, dry=False):
    a_exe = (Path(engine_dir) / "rookchess.exe").resolve()
    b_exe = (Path(champ) / "rookchess.exe").resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = ROOT / "logs" / f"sprt_{Path(engine_dir).name}_console.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, HERE / "sprt.py",
           "--a", a_exe, "--b", b_exe,
           "--cwd-a", str(Path(engine_dir)), "--cwd-b", str(champ),
           "--movetime", str(movetime), "--workers", "4",
           "--openings", "200", "--seed", "7", "--no-fens",
           "--batch", "40", "--max", str(max_games),
           "--tag", f"rooktoolchain_{stamp}"]
    # sprt.py resolves --cwd relative to the repo root; pass repo-relative if inside it.
    try:
        cmd[cmd.index("--cwd-a") + 1] = str(Path(engine_dir).resolve().relative_to(ROOT))
        cmd[cmd.index("--cwd-b") + 1] = str(Path(champ).resolve().relative_to(ROOT))
    except ValueError:
        pass
    run(cmd, log=log, dry=dry)
    if not dry and log.exists():
        print("".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-8:]))
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print commands, change nothing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("month", help="download + verify a monthly dump")
    p.add_argument("yyyymm")

    p = sub.add_parser("extract", help="extract eval-labelled positions from a .pgn.zst")
    p.add_argument("pgn")
    p.add_argument("-o", "--out", default=None)

    p = sub.add_parser("trainmix", help="train the standard multi-source mix at lr=1e-4")
    p.add_argument("--out", required=True)
    p.add_argument("--sources", nargs="+", default=None,
                   help="explicit sources file@weight (default: oldposv8 + all lich*_eval.tsv + chessmont_sf)")

    p = sub.add_parser("stage", help="copy release exe + net into engines/<name>/")
    p.add_argument("net")
    p.add_argument("folder", nargs="?", default=None)

    p = sub.add_parser("sprt", help="SPRT an engine folder vs the champion")
    p.add_argument("engine_dir")
    p.add_argument("--max", type=int, default=400)
    p.add_argument("--movetime", type=int, default=20)
    p.add_argument("--champ", default=str(CHAMPION))

    p = sub.add_parser("pipeline", help="month -> extract -> trainmix -> stage -> sprt")
    p.add_argument("yyyymm")
    p.add_argument("--max", type=int, default=1040, help="SPRT max games (early-stops on a bound)")

    args = ap.parse_args()
    dry = args.dry_run

    if args.cmd == "month":
        do_month(args.yyyymm, dry=dry)
    elif args.cmd == "extract":
        do_extract(args.pgn, args.out, dry=dry)
    elif args.cmd == "trainmix":
        do_trainmix(args.out, args.sources, dry=dry)
    elif args.cmd == "stage":
        do_stage(args.net, args.folder, dry=dry)
    elif args.cmd == "sprt":
        do_sprt(args.engine_dir, args.max, args.movetime, Path(args.champ), dry=dry)
    elif args.cmd == "pipeline":
        pgn = do_month(args.yyyymm, dry=dry)
        do_extract(pgn, dry=dry)
        out = ROOT / "nets" / f"mix_{args.yyyymm.replace('-', '')}_all.bin"
        do_trainmix(out, dry=dry)
        folder = do_stage(out, dry=dry)
        do_sprt(folder, max_games=args.max, dry=dry)
        print("pipeline done. If the SPRT accepted H1, promote manually (see nets/MANIFEST.md).")


if __name__ == "__main__":
    main()
