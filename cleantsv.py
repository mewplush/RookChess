import glob
import os
import sys
from multiprocessing import Pool


def sane(board):
    rows = board.split("/")
    if len(rows) != 8 or board.count("K") != 1 or board.count("k") != 1:
        return False
    edge = rows[0] + rows[7]
    if "P" in edge or "p" in edge:
        return False
    if board.count("P") > 8 or board.count("p") > 8:
        return False
    white = sum(board.count(c) for c in "KQRBNP")
    black = sum(board.count(c) for c in "kqrbnp")
    return white <= 16 and black <= 16


def clean(path):
    tmp = path + ".tmp"
    kept = dropped = 0
    with open(path, "r", newline="") as r, open(tmp, "w", newline="\n") as w:
        for line in r:
            fen = line.split("\t", 1)[0]
            if line.count("\t") >= 2 and sane(fen.split(" ", 1)[0]):
                w.write(line.rstrip("\r\n") + "\n")
                kept += 1
            else:
                dropped += 1
    os.replace(tmp, path)
    return path, kept, dropped


def main():
    files = []
    for pat in sys.argv[1:]:
        files.extend(sorted(glob.glob(pat)) or [pat])
    with Pool(min(4, len(files))) as pool:
        for path, kept, dropped in pool.imap_unordered(clean, files):
            print(f"{os.path.basename(path)}: kept {kept}, dropped {dropped}", flush=True)


if __name__ == "__main__":
    main()