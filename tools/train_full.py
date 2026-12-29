#!/usr/bin/env python3
"""Launch the full-data training run (8 converted .tsv.zst datasets, no row
cap, + champion corpus). data_pv/dfrc/farseer75 are excluded by user
decision 2026-12-29: storing all 11 (~733 GB zst est.) exceeds disk
capacity (~513 GB avail.); the 8 included datasets hold ~27.8B rows.

Recipe (proven champion): warm-start from RKNUE9, SF loss, lambda 0.9,
lr 1e-4, 2 epochs, seed 7, batch 4096, threads 3. Anchor source first
(positions.tsv = oldposv8). Multinet's .zst lives on D: (overflow
relocation); every source is size-checked against its pipeline marker
(lc0d against its recorded conversion result) before launch.

Run under the supervisor:
  python tools/jobrun.py --log logs/train_full.log --max-seconds 604800 \
      --stall-seconds 1800 -- python tools/train_full.py
Dry run (verify sources, print argv, do not train):
  python tools/train_full.py --dry-run

PAUSE/RESUME: pausing = killing the jobrun tree (say "pause"). The trainer
writes nets/rknue_full.bin.last every ROOK_CKPT_STEPS steps (default 50000,
~hourly) and nets/rknue_full.bin at each epoch end (--force-save). Resume:
  set ROOK_TRAIN_INIT=<repo>\\nets\\rknue_full.bin.last  (or the epoch .bin)
  set ROOK_TRAIN_EPOCHS=1   (remaining epochs; schedule restarts)
then rerun the jobrun command. Caveat: the scan pass repeats on every
launch (counts + validation split over all sources, ~hours at full size);
mid-epoch resume re-reads from the start with the new run's epoch salt.
"""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_TSV = r"F:\rookchess\data\tsv"
D_TSV = r"D:\rookchess\data\tsv"
CORPUS = r"F:\rookchess\corpus"

ZST_ORDER = [
    "full_t60t70.tsv.zst",
    "full_farseer74.tsv.zst",
    "full_farseer76.tsv.zst",
    "full_fishpack32.tsv.zst",
    "full_multinet.tsv.zst",
    "full_lc0.tsv.zst",
    "full_lc0b.tsv.zst",
    "full_lc0d.tsv.zst",
]
# lc0d was converted before markers existed; recorded size from its RESULT.
KNOWN_SIZES = {"full_lc0d.tsv.zst": 7770543829}

CORPUS_ORDER = [
    "chessmont_sf.tsv",
    "lich2018_eval.tsv",   # January [%eval] (champion constituent); NOT _02 (Feb screen held-out)
    "t80_full.tsv",
    "deep_elite_sf.tsv",
    "gensfen_relabel_full.tsv",
]


def resolve_zst(name):
    for base in (F_TSV, D_TSV):
        path = os.path.join(base, name)
        if os.path.exists(path):
            marker = path + ".done.json"
            want = None
            if os.path.exists(marker):
                want = json.load(open(marker, encoding="utf-8"))["zst_bytes"]
            elif name in KNOWN_SIZES:
                want = KNOWN_SIZES[name]
            have = os.path.getsize(path)
            if want is not None and have != want:
                raise SystemExit(f"train_full: SIZE MISMATCH {path}: have={have} want={want} (partial copy?)")
            return path
    raise SystemExit(f"train_full: missing dataset {name} (looked in {F_TSV} and {D_TSV})")


def main():
    dry = "--dry-run" in sys.argv
    sources = [os.path.join(CORPUS, "positions.tsv")]
    for name in ZST_ORDER:
        sources.append(resolve_zst(name))
    for name in CORPUS_ORDER:
        p = os.path.join(CORPUS, name)
        if not os.path.exists(p):
            raise SystemExit(f"train_full: missing corpus file {p}")
        sources.append(p)

    exe = os.path.join(REPO, "target", "train", "rookchess.exe")
    out = os.path.join(REPO, "nets", "rknue_full.bin")
    # Resume support: ROOK_TRAIN_INIT overrides the warm-start net (e.g.
    # nets/rknue_full.bin.last from a paused run, or the epoch-1 checkpoint
    # nets/rknue_full.bin), ROOK_TRAIN_EPOCHS overrides the epoch count.
    init = os.environ.get("ROOK_TRAIN_INIT") or os.path.join(REPO, "engines", "RKNUE9", "nnue.bin")
    epochs = os.environ.get("ROOK_TRAIN_EPOCHS") or "2"
    for p in (exe, init):
        if not os.path.exists(p):
            raise SystemExit(f"train_full: required file missing: {p}")

    # --force-save: write --out at every epoch end regardless of the gate, so
    # a paused run always has the last completed epoch on disk (the trainer
    # also writes <out>.last every ROOK_CKPT_STEPS steps for mid-epoch pause).
    argv = [exe, "train", *sources,
            "--init", init,
            "--loss", "sf",
            "--lambda", "0.9",
            "--lr", "1e-4",
            "--epochs", epochs,
            "--seed", "7",
            "--threads", "3",
            "--batch", "4096",
            "--force-save",
            "--out", out]
    print("train_full: sources:")
    for s in sources:
        print(f"  {s}  ({os.path.getsize(s) / 1e9:.2f} GB)")
    print("train_full: argv:", json.dumps(argv))
    if dry:
        print("train_full: DRY RUN ok, not training")
        return 0
    print("train_full: launching trainer (stdout/stderr inherited)", flush=True)
    return subprocess.run(argv).returncode


if __name__ == "__main__":
    raise SystemExit(main())
