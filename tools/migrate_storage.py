#!/usr/bin/env python3
"""Plan (dry-run) or execute migration of training corpora to the new drive.

Usage:
  python tools/migrate_storage.py            # dry-run report (default)
  python tools/migrate_storage.py --execute E:\\

Moves (copy-verify-delete) only files listed in MOVE below, verifies SHA256
per file, and refuses to delete the source until the copy checks out.
Idempotent: already-moved files are skipped.
"""
import argparse
import hashlib
import os
import shutil
import sys

# (relative path under D:\nnue-data, note)
MOVE = [
    ("t80_full.tsv", "test80 full conversion 2.35G"),
    ("positions.tsv", "noisy corpus archive 3.77G"),
    ("lich2018_eval.tsv", "champion mix ingredient"),
    ("lich2018_02_eval.tsv", "screen held-out source"),
    ("lich2018_03_eval.tsv", ""),
    ("lich2018_04_eval.tsv", ""),
    ("lich2018_05_eval.tsv", ""),
    ("lich2018_06_eval.tsv", ""),
    ("lich2018_eval_f.tsv", ""),
    ("evaldb.tsv", "SF20k analysis labels (distribution poison - archive)"),
    ("gensfen3m.tsv", "gensfen self-play stack ingredient"),
    ("gensfen_relabel_full.tsv", "SF13 relabelled gensfen"),
    ("deep_elite_sf.tsv", "RE7 ingredient"),
    ("deep_elite2_sf.tsv", ""),
    ("chessmont_sf.tsv", "champion mix ingredient"),
    ("puzzles_sf.tsv", ""),
    ("lichess_db_puzzle.csv.zst", ""),
]
SRC_ROOT = r"D:\nnue-data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", metavar="DRIVE", help="target drive root, e.g. E:\\")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dst_root = os.path.join(a.execute, "corpus") if a.execute else None
    total = 0
    for rel, note in MOVE:
        src = os.path.join(SRC_ROOT, rel)
        if not os.path.exists(src):
            print(f"SKIP  {rel} (not found)")
            continue
        size = os.path.getsize(src)
        total += size
        if a.execute:
            os.makedirs(dst_root, exist_ok=True)
            dst = os.path.join(dst_root, rel)
            if os.path.exists(dst) and sha256(dst) == sha256(src):
                os.remove(src)
                print(f"MOVED {rel} ({size/1e9:.2f} GB, already copied, source removed)")
                continue
            shutil.copy2(src, dst)
            if sha256(dst) != sha256(src):
                print(f"ERROR {rel}: hash mismatch after copy, source kept")
                sys.exit(1)
            os.remove(src)
            print(f"MOVED {rel} ({size/1e9:.2f} GB) {note}")
        else:
            print(f"PLAN  {rel} ({size/1e9:.2f} GB) {note}")
    print(f"total: {total/1e9:.2f} GB across {len(MOVE)} files")
    if not a.execute:
        print("dry-run only; pass --execute <DRIVE> when the 500GB drive is mounted")


if __name__ == "__main__":
    main()
