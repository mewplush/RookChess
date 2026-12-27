#!/usr/bin/env python3
"""Resume-capable parallel downloader for official-stockfish master-binpacks.

Skips files already at full size, resumes partials via HTTP Range, retries
transient failures. mkdir F:\\data first.
"""
import os
import sys
import threading
import urllib.request

FILES = [
    ("T60T70wIsRightFarseer.binpack", 32981564118),
    ("data_pv-2_diff-100_nodes-5000.binpack", 31580023731),
    ("dfrc_n5000.binpack", 37483192507),
    ("farseerT74.binpack", 20144023865),
    ("farseerT75.binpack", 46983203020),
    ("farseerT76.binpack", 6141321549),
    ("fishpack32.binpack", 5579166857),
    ("multinet_pv-2_diff-100_nodes-5000.binpack", 27640096171),
]
BASE = "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/"
DST = r"F:\data"


def dl(name, want):
    dst = os.path.join(DST, name)
    url = BASE + name
    for attempt in range(6):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have >= want:
            print(f"done {name} ({have/1e9:.1f}GB)", flush=True)
            return
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "ab") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as e:
            print(f"retry {attempt} {name}: {e}", flush=True)
            continue
    print(f"FAILED {name} have={os.path.getsize(dst) if os.path.exists(dst) else 0} want={want}", flush=True)


def main():
    os.makedirs(DST, exist_ok=True)
    ts = [threading.Thread(target=dl, args=(n, s)) for n, s in FILES]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print("ALL_DONE")


if __name__ == "__main__":
    main()
