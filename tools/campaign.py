#!/usr/bin/env python3
"""Campaign driver: run lab.txt experiments sequentially, log to discoveries.txt.

Each experiment: train (champion recipe + its overrides) -> stage -> SPRT400
vs the current champion (engines/mix_3src_t80_lr4) -> if Elo > +5, extend
the same SPRT to 1040 games via --resume. Results are appended to
discoveries.txt as they happen; already-recorded experiments are skipped.

Usage:
  python tools/campaign.py --list             # show the batch, run nothing
  python tools/campaign.py --batch 1          # experiments 1-10
  python tools/campaign.py --batch 2          # next batch (see BATCHES below)
"""
import argparse
import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(r"D:\nnue-data")
EXE = ROOT / "target" / "release" / "rookchess.exe"
CHAMP = ROOT / "engines" / "mix_3src_t80_lr4"
DISC = ROOT / "discoveries.txt"

STACK = [
    str(ROOT / "data" / "tsv" / "oldposv8.tsv"),
    f"{DATA / 'lich2018_eval.tsv'}@1.0",
    f"{DATA / 'chessmont_sf.tsv'}@1.0",
    f"{DATA / 't80_real.tsv'}@1.0",
]


def exp(eid, name, overrides=None, sources=None, init=None):
    return {"id": eid, "name": name, "overrides": overrides or {},
            "sources": sources or STACK, "init": init}


BATCHES = {
    1: [
        exp("C22", "camp_c22_seed42", {"--seed": "42"}),
        exp("C12", "camp_c12_lambda095", {"--lambda": "0.95"}),
        exp("C13", "camp_c13_lambda08", {"--lambda": "0.8"}),
        exp("C14", "camp_c14_epochs3", {"--epochs": "3"}),
        exp("C15", "camp_c15_lr15", {"--lr": "1.5e-4"}),
        exp("C16", "camp_c16_batch2048", {"--batch": "2048"}),
        exp("C17", "camp_c17_batch8192", {"--batch": "8192"}),
        exp("C18", "camp_c18_wd0", {"--wd": "0"}),
        exp("C19", "camp_c19_wd3", {"--wd": "0.0003"}),
        exp("C20", "camp_c20_mat18", {"--target-mat": "0.18"}),
    ],
    2: [
        exp("C21", "camp_c21_draw25", {"--target-draw": "0.25"}),
        exp("C23", "camp_c23_cont_lr2e5", {"--epochs": "1", "--lr": "2e-5"},
            init=str(ROOT / "nets" / "mix_3src_t80_lr4.bin")),
        exp("A6", "camp_a6_evaldb01",
            sources=STACK + [f"{DATA / 'evaldb.tsv'}@0.1"]),
    ],
    3: [
        exp("A3", "camp_a3_t80full",
            sources=[STACK[0], STACK[1], STACK[2], f"{DATA / 't80_full.tsv'}@1.0"]),
        exp("A4", "camp_a4_deepelite",
            sources=STACK + [f"{DATA / 'deep_elite_sf.tsv'}@1.0"]),
        exp("A5", "camp_a5_selfplay_ft", {"--epochs": "1", "--lr": "2e-5"},
            sources=[f"{DATA / 'selfplay_sf.tsv'}@1.0"],
            init=str(ROOT / "nets" / "mix_3src_t80_lr4.bin")),
        exp("F34", "camp_f34_gensfen",
            sources=[STACK[0], STACK[1], f"{DATA / 'gensfen3m.tsv'}@1.0", STACK[3]]),
        exp("F37", "camp_f37_gensfen_ft", {"--epochs": "1", "--lr": "5e-5"},
            sources=[f"{DATA / 'gensfen3m.tsv'}@1.0"],
            init=str(ROOT / "nets" / "mix_3src_t80_lr4.bin")),
        exp("B8", "camp_b8_h384",
            sources=[STACK[0], STACK[1], STACK[2], f"{DATA / 't80_full.tsv'}@1.0"],
            init=str(ROOT / "nets" / "camp_b8_expanded384.bin")),
        exp("B7", "camp_b7_h512",
            sources=[STACK[0], STACK[1], STACK[2], f"{DATA / 't80_full.tsv'}@1.0"],
            init=str(ROOT / "nets" / "camp_b7_expanded512.bin")),
        exp("RT", "camp_retrain7"),
    ],
}


def set_flag(args, name, value):
    out, i = [], 0
    while i < len(args):
        if args[i] == name:
            i += 2
            continue
        out.append(args[i])
        i += 1
    out += [name, value]
    return out


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def log_disc(line):
    print(line, flush=True)
    with open(DISC, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def recorded(eid):
    # Only count a recorded experiment if it produced a net (sha= present);
    # TRAIN FAILED lines must not block a retry after data prep.
    if not DISC.exists():
        return False
    text = DISC.read_text(encoding="utf-8", errors="replace")
    return re.search(rf"^\[.*\]\s+{re.escape(eid)}\s.*sha=", text, re.M) is not None


def parse_result(text):
    m = re.search(r"Elo\(A\)\s+([+-]?[\d.]+)\s+95% CI \[([^\]]+)\]", text)
    s = re.search(r"SUMMARY\s+(.*)", text)
    return (m.group(1), m.group(2).strip(), s.group(1).strip()) if m else (None, None, None)


def run_sprt(name, folder, max_games, resume=None):
    a_exe = (ROOT / "engines" / name / "rookchess.exe").resolve()
    b_exe = (CHAMP / "rookchess.exe").resolve()
    cmd = [sys.executable, str(HERE / "sprt.py"),
           "--a", str(a_exe), "--b", str(b_exe),
           "--cwd-a", f"engines/{name}", "--cwd-b", "engines/mix_3src_t80_lr4",
           "--movetime", "20", "--workers", "4", "--openings", "200",
           "--seed", "7", "--no-fens", "--batch", "40", "--max", str(max_games),
           "--tag", f"campaign_{name}"]
    if resume:
        cmd += ["--resume", str(resume)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.stdout + p.stderr


def find_jsonl(tag):
    best = None
    for f in (ROOT / "logs").glob("sprt_*.jsonl"):
        try:
            if tag in f.read_text(encoding="utf-8", errors="replace"):
                if best is None or f.stat().st_mtime > best.stat().st_mtime:
                    best = f
        except OSError:
            pass
    return best


def run_experiment(e):
    eid, name = e["id"], e["name"]
    if recorded(eid):
        print(f"skip {eid} (already in discoveries.txt)", flush=True)
        return
    net = ROOT / "nets" / f"{name}.bin"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    try:
        if not net.exists():
            args = [str(EXE), "train", *e["sources"],
                    "--init", e["init"] or str(ROOT / "nets" / "base256_true.bin"),
                    "--batch", "4096", "--loss", "sf", "--lambda", "0.9",
                    "--seed", "7", "--threads", "3", "--force-save",
                    "--epochs", "2", "--lr", "1e-4", "--out", str(net)]
            for k, v in e["overrides"].items():
                args = set_flag(args, k, v)
            print(f"[{eid}] training {name}: {' '.join(args[2:5])} ...", flush=True)
            logf = open(ROOT / "logs" / f"train_{name}.log", "wb")
            p = subprocess.run(args, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
            logf.close()
            if p.returncode != 0:
                log_disc(f"[{stamp}] {eid} {name} TRAIN FAILED rc={p.returncode} see logs/train_{name}.log")
                return
        folder = ROOT / "engines" / name
        folder.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(EXE, folder / "rookchess.exe")
        shutil.copy2(net, folder / "nnue.bin")
        text = run_sprt(name, folder, 400)
        elo, ci, summ = parse_result(text)
        if elo is None:
            log_disc(f"[{stamp}] {eid} {name} sha={sha16(net)} SPRT400 PARSE-FAIL")
            return
        note = f"400: {elo} CI [{ci}]"
        if float(elo) > 5:
            js = find_jsonl(f"campaign_{name}")
            if js:
                text2 = run_sprt(name, folder, 1040, resume=js)
                elo2, ci2, summ2 = parse_result(text2)
                if elo2 is not None:
                    note += f" -> extended 1040: {elo2} CI [{ci2}] ({summ2})"
        log_disc(f"[{stamp}] {eid} {name} sha={sha16(net)} {note}")
    except Exception as exc:  # keep the campaign going
        log_disc(f"[{stamp}] {eid} {name} ERROR {type(exc).__name__}: {exc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None, help="run a single experiment by id (e.g. A4, F34)")
    args = ap.parse_args()
    if args.only:
        exps = [e for batch in BATCHES.values() for e in batch if e["id"] == args.only]
    else:
        exps = BATCHES.get(args.batch, [])
    if args.list or not exps:
        for e in exps:
            print(e["id"], e["name"], e["overrides"] or "(champion recipe)")
        return
    if not DISC.exists():
        DISC.write_text("RookChess campaign discoveries (lab.txt experiments, in order).\n"
                        "Format: [date time] ID name sha=... SPRT result / verdict.\n\n", encoding="utf-8")
    for e in exps:
        run_experiment(e)
    print("batch done", flush=True)


if __name__ == "__main__":
    main()
