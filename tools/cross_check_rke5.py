#!/usr/bin/env python3
"""Cross-check an exported RKE5 net: engine int eval vs a float reference.

Reads the quantized .bin, dequantizes it back to unit-scale floats, evaluates
each FEN with the same math as src/rke5.rs eval_stm_f32 (white POV), and
compares to `rookchess rke5eval <net> <fens>` (raw int white POV).

Usage:
  python3 tools/cross_check_rke5.py --net nets\rke5_test.bin --fens fens.txt \
      --engine target\release\rookchess --max-diff 60
Exit code 0 if max abs diff <= --max-diff.
"""
import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rke5_data import features_for_fen, PAD  # noqa: E402

PSQ_SCALE = 127 * 127


def read_net(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"RKE5\x01\x00\x00\x00", "bad magic"
    INPUTS, H, L2, OB, QA, QN, L3 = struct.unpack("<7I", data[8:36])
    off = 36

    def take(dt, n):
        nonlocal off
        buf = data[off:off + np.dtype(dt).itemsize * n]
        off += len(buf)
        return np.frombuffer(buf, dtype=dt)

    ft_bias = take("<i2", H).astype(np.float32) / 255.0
    ft = take("<i2", INPUTS * H).astype(np.float32).reshape(INPUTS, H) / 255.0
    l1_bias = take("<i4", L2).astype(np.float32) / 127.0
    l1 = take("<i1", L2 * H).astype(np.float32).reshape(L2, H) / 127.0
    l2_bias = take("<i4", OB * L3).astype(np.float32) / 127.0
    l2 = take("<i1", OB * L2 * 2 * L3).astype(np.float32).reshape(OB, L2, 2, L3) / 127.0
    out_bias = take("<i4", OB).astype(np.float32) / PSQ_SCALE
    out_w = take("<i1", OB * L3).astype(np.float32).reshape(OB, L3) / 127.0
    psq = take("<i4", INPUTS * OB).astype(np.float32).reshape(INPUTS, OB) / PSQ_SCALE
    assert off == len(data), f"trailing bytes: {len(data) - off}"
    return dict(H=H, L2=L2, L3=L3, OB=OB, ft_bias=ft_bias, ft=ft, l1_bias=l1_bias,
                l1=l1, l2_bias=l2_bias, l2=l2, out_bias=out_bias, out_w=out_w, psq=psq)


def eval_white(net, fen):
    import chess
    board = chess.Board(fen)
    iw, ib, bucket, stm_white = features_for_fen(fen)
    ft = net["ft"]
    acc_w = net["ft_bias"].copy()
    acc_b = net["ft_bias"].copy()
    for i in iw:
        if i != PAD:
            acc_w += ft[i]
    for i in ib:
        if i != PAD:
            acc_b += ft[i]
    pw = np.clip(acc_w, 0, 1)
    pb = np.clip(acc_b, 0, 1)
    ww = pw[: net["H"] // 2] * pw[net["H"] // 2:]
    wb = pb[: net["H"] // 2] * pb[net["H"] // 2:]
    pairwise = np.concatenate([ww, wb]) if stm_white else np.concatenate([wb, ww])
    l1 = net["l1"]
    h1 = np.clip(pairwise @ l1.T + net["l1_bias"], 0, 1)
    l2 = net["l2"]
    lb = l2[bucket]
    h2_pre = (h1 * h1) @ lb[:, 0, :] + h1 @ lb[:, 1, :] + net["l2_bias"][bucket * net["L3"]:(bucket + 1) * net["L3"]]
    h2 = np.clip(h2_pre, 0, 1)
    psq_w = sum(net["psq"][i, bucket] for i in iw if i != PAD)
    psq_b = sum(net["psq"][i, bucket] for i in ib if i != PAD)
    psq_diff = (psq_w - psq_b) / 2 if stm_white else (psq_b - psq_w) / 2
    z = (h2 * net["out_w"][bucket]).sum() + net["out_bias"][bucket] + psq_diff
    cp = z * 400.0 / np.log(10)
    return float(np.clip(cp, -1500, 1500)) if stm_white else float(np.clip(-cp, -1500, 1500))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--fens", required=True, help="file with one FEN per line (or TSV, FEN first column)")
    ap.add_argument("--engine", default="target\\release\\rookchess")
    ap.add_argument("--max-diff", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    fens = []
    with open(a.fens, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            fen = line.split("\t")[0].strip()
            if fen:
                fens.append(fen)
            if a.limit and len(fens) >= a.limit:
                break
    if not fens:
        print("no fens", file=sys.stderr)
        return 2
    tmp = Path(a.fens).with_suffix(".rke5_tmp.txt")
    tmp.write_text("\n".join(fens) + "\n", encoding="utf-8")
    try:
        out = subprocess.run([a.engine, "rke5eval", a.net, str(tmp)],
                             capture_output=True, text=True, check=True).stdout.split()
    finally:
        tmp.unlink(missing_ok=True)
    engine = [int(x) for x in out]
    if len(engine) != len(fens):
        print(f"engine returned {len(engine)} evals for {len(fens)} fens", file=sys.stderr)
        return 2
    net = read_net(a.net)
    diffs = []
    for fen, got in zip(fens, engine):
        want = eval_white(net, fen)
        diffs.append(abs(got - want))
    diffs_arr = np.array(diffs)
    print(f"positions {len(fens)}  max {diffs_arr.max():.1f}  mean {diffs_arr.mean():.2f}  "
          f"p99 {np.percentile(diffs_arr, 99):.1f}  >{a.max_diff}: {(diffs_arr > a.max_diff).sum()}")
    bad = np.where(diffs_arr > a.max_diff)[0]
    for i in bad[:10]:
        print(f"  DIFF {diffs_arr[i]:.1f} engine {engine[i]} float {eval_white(net, fens[i]):.1f}  {fens[i]}")
    return 0 if diffs_arr.max() <= a.max_diff else 1


if __name__ == "__main__":
    sys.exit(main())