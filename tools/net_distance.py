"""Per-tensor weight distance between rookchess nets (numpy).

Usage: net_distance.py [netA.bin netB.bin ...]  (default: champion vs base
and vs several camp_* variants). Prints per-tensor RMS diff, relative L2
||A-B||/||A||, and cosine similarity. Identical files -> all zeros.
"""
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["ft_bias", "ft", "l1_bias", "l1", "l3_bias", "l3", "l2_bias", "l2", "psqt"]


def load_tensors(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"RKNUE4\x00\x00", path
    inputs, h, l2, ob, qa, qb, l2s, l3 = struct.unpack_from("<8I", data, 8)
    spec = [("h", h), ("h", inputs * h), ("i", l2), ("h", h * l2), ("i", l3),
            ("h", l2 * l3), ("i", ob), ("i", ob * l3), ("i", inputs * ob)]
    off = 40
    out = {}
    for name, (kind, n) in zip(NAMES, spec):
        dt = np.int16 if kind == "h" else np.int32
        out[name] = np.frombuffer(data, dtype=dt, count=n, offset=off).astype(np.float64)
        off += (2 if kind == "h" else 4) * n
    assert off == len(data), (path, off, len(data))
    return out


def compare(pa, pb, cache):
    for p in (pa, pb):
        if p not in cache:
            cache[p] = load_tensors(p)
    A, B = cache[pa], cache[pb]
    print(f"\n{Path(pa).name}  vs  {Path(pb).name}")
    for name in NAMES:
        a, b = A[name], B[name]
        d = a - b
        rel = float(np.linalg.norm(d) / max(np.linalg.norm(a), 1e-12))
        cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        print(f"  {name:8s} rms_diff={float(np.sqrt(np.mean(d*d))):9.3f} relL2={rel:8.4f} cos={cos:.5f}")


def main():
    champ = str(ROOT / "nets/mix_3src_t80_lr4.bin")
    if len(sys.argv) > 2:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        others = ["base256_true", "camp_c22_seed42", "camp_c12_lambda095",
                  "camp_c15_lr15", "ft_evaldb_lr05", "camp_f37_gensfen_ft",
                  "camp_a4_deepelite"]
        pairs = [(champ, str(ROOT / f"nets/{n}.bin")) for n in others]
    cache = {}
    for pa, pb in pairs:
        compare(pa, pb, cache)


if __name__ == "__main__":
    main()
