#!/usr/bin/env python3
"""Convert one .binpack to a compressed TSV (.tsv.zst) in a single streaming pass.

Pipeline: binpack2tsv (stdout) -> zstd level 3 -> <out>.tsv.zst.
No uncompressed TSV ever touches disk, so peak space is the compressed size
(~1/4.6 of TSV). The converter's written-row count is cross-checked against
the lines actually counted in the stream, and the output file is deleted on
any mismatch or nonzero converter exit.

Run under the supervisor, e.g.:
  python tools/jobrun.py --log logs/convert_x.log --max-seconds 86400 \
      --stall-seconds 1800 -- python tools/convert_binpack_zst.py \
      F:\\rookchess\\data\\fishpack32.binpack F:\\rookchess\\data\\tsv\\full_fishpack32.tsv.zst

Exit codes: 0 ok; otherwise the converter's code (1 usage/read, 2 incomplete),
or 3 on row-count mismatch, 4 on compressor failure.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import zstandard


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--exe", default=None, help="binpack2tsv.exe path (default: <repo>/target/release/...)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=0, help="test cap (0 = unlimited)")
    args = ap.parse_args()

    exe = args.exe
    if exe is None:
        repo = Path(__file__).resolve().parent.parent
        exe = str(repo / "target" / "release" / "binpack2tsv.exe")
    if not os.path.exists(exe):
        print(f"convert_binpack_zst: converter not found: {exe}", file=sys.stderr)
        return 4

    cmd = [exe, args.inp, "-", "--keep", "1.0", "--threads", str(args.threads)]
    if args.max_rows:
        cmd += ["--max-rows", str(args.max_rows)]
    print(f"convert_binpack_zst: {' '.join(cmd)} -> {args.out} (zstd level {args.level})",
          file=sys.stderr, flush=True)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    err_lines = []

    def relay_stderr():
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                err_lines.append(line)
                print(f"[binpack2tsv] {line}", file=sys.stderr, flush=True)
        except Exception:
            pass

    t = threading.Thread(target=relay_stderr, daemon=True)
    t.start()

    rows = 0
    tsv_bytes = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".part")
    try:
        with open(tmp_path, "wb") as raw:
            comp = zstandard.ZstdCompressor(level=args.level)
            with comp.stream_writer(raw) as zw:
                while True:
                    chunk = proc.stdout.read(4 << 20)
                    if not chunk:
                        break
                    rows += chunk.count(b"\n")
                    tsv_bytes += len(chunk)
                    zw.write(chunk)
    except Exception as e:  # noqa: BLE001
        print(f"convert_binpack_zst: compressor failed: {e}", file=sys.stderr)
        proc.kill()
        tmp_path.unlink(missing_ok=True)
        return 4

    rc = proc.wait()
    t.join(timeout=10)

    wrote = None
    for line in err_lines:
        m = re.search(r"wrote (\d+) rows", line)
        if m:
            wrote = int(m.group(1))
    zst_bytes = tmp_path.stat().st_size if tmp_path.exists() else 0

    result = {
        "input": args.inp,
        "output": str(out_path),
        "converter_exit": rc,
        "converter_rows": wrote,
        "streamed_rows": rows,
        "tsv_bytes": tsv_bytes,
        "zst_bytes": zst_bytes,
        "ratio": round(tsv_bytes / zst_bytes, 2) if zst_bytes else None,
    }
    print("RESULT " + json.dumps(result), flush=True)

    if rc != 0:
        print(f"convert_binpack_zst: converter exited {rc}, discarding {tmp_path}", file=sys.stderr)
        tmp_path.unlink(missing_ok=True)
        return rc
    if wrote is not None and wrote != rows:
        print(f"convert_binpack_zst: row mismatch converter={wrote} streamed={rows}, discarding", file=sys.stderr)
        tmp_path.unlink(missing_ok=True)
        return 3
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
