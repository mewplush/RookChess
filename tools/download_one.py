#!/usr/bin/env python3
"""Download one official-stockfish master-binpack with size verification.

The old tools/download_binpacks.py resumed with HTTP Range but appended
whatever the server returned without checking status 206 / Content-Range.
HF redirects to a CDN; if Range was dropped or ignored the whole file was
appended to the partial, corrupting 4 datasets (data_pv, dfrc, multinet,
T60T70 were larger than their HF sizes). This downloader:

* verifies HEAD Content-Length against the catalog size before downloading;
* resumes only when the response is a real 206 with matching Content-Range,
  otherwise truncates and restarts from byte 0;
* deletes and retries the whole file on any size mismatch;
* leaves the final filename in place only at the exact expected size.

Usage:
  python tools/download_one.py data_pv-2_diff-100_nodes-5000.binpack
  python tools/download_one.py --dir F:\\rookchess\\data dfrc_n5000.binpack
"""
import argparse
import os
import sys
import urllib.request

BASE = "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/"
CATALOG = {
    "T60T70wIsRightFarseer.binpack": 32981564118,
    "data_pv-2_diff-100_nodes-5000.binpack": 31580023731,
    "dfrc_n5000.binpack": 37483192507,
    "farseerT74.binpack": 20144023865,
    "farseerT75.binpack": 46983203020,
    "farseerT76.binpack": 6141321549,
    "fishpack32.binpack": 5579166857,
    "multinet_pv-2_diff-100_nodes-5000.binpack": 27640096171,
}


def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Length"])


def download(name, dest_dir, attempts=4):
    want = CATALOG[name]
    url = BASE + name
    remote = head_size(url)
    if remote != want:
        print(f"download_one: catalog/HEAD mismatch for {name}: catalog={want} HEAD={remote}", file=sys.stderr)
        return 2
    part = os.path.join(dest_dir, name + ".part")
    final = os.path.join(dest_dir, name)
    for attempt in range(attempts):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > want:
            print(f"download_one: {part} oversize ({have} > {want}), discarding", flush=True)
            os.remove(part)
            have = 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                if have:
                    cr = r.headers.get("Content-Range", "")
                    if r.status != 206 or not cr.startswith(f"bytes {have}-"):
                        print(f"download_one: server did not honor Range (status={r.status} Content-Range={cr!r}); restarting from 0", flush=True)
                        have = 0
                mode = "ab" if have else "wb"
                done = have
                next_report = done + (512 << 20)
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(8 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if done >= next_report:
                            print(f"download_one: {name} {done / 1e9:.1f}/{want / 1e9:.1f} GB", flush=True)
                            next_report += 512 << 20
        except Exception as e:  # noqa: BLE001
            print(f"download_one: attempt {attempt} failed ({type(e).__name__}: {e}); .part kept for verified resume", flush=True)
            continue
        got = os.path.getsize(part)
        if got == want:
            os.replace(part, final)
            print(f"download_one: DONE {name} ({got} bytes)", flush=True)
            return 0
        print(f"download_one: size mismatch after attempt {attempt}: got={got} want={want}; discarding .part", flush=True)
        os.remove(part)
    print(f"download_one: FAILED {name} after {attempts} attempts", file=sys.stderr)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(CATALOG))
    ap.add_argument("--dir", default=r"F:\rookchess\data")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    raise SystemExit(download(args.name, args.dir))


if __name__ == "__main__":
    main()
