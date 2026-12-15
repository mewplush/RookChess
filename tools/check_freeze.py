"""Verify freeze-old: old H-dim positions unchanged, new positions moved.

Usage: check_freeze.py <init.bin> <trained.bin> <old_half>
Compares ft rows (per-column old/new max|diff| in int16 units), ft_bias,
l1 rows, and psq (expect all-zero diff when frozen).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from net_distance import load_tensors  # noqa: E402


def main():
    a_path, b_path, old_half = sys.argv[1], sys.argv[2], int(sys.argv[3])
    A = load_tensors(a_path)
    B = load_tensors(b_path)
    H = len(A["ft_bias"])
    old_cols = list(range(old_half)) + list(range(H // 2, H // 2 + old_half))
    new_cols = [k for k in range(H) if k not in set(old_cols)]

    ftA = A["ft"].reshape(-1, H)
    ftB = B["ft"].reshape(-1, H)
    d = np.abs(ftA - ftB)
    print(f"ft old-cols max|diff|={d[:, old_cols].max():.1f} (expect 0)  "
          f"new-cols mean|diff|={d[:, new_cols].mean():.3f} (expect >0)")
    for name in ("ft_bias", "l1"):
        a, b = A[name], B[name]
        if name == "ft_bias":
            dd = np.abs(a - b)
            print(f"{name} old max|diff|={dd[old_cols].max():.1f} new mean|diff|={dd[new_cols].mean():.3f}")
        else:
            aa = a.reshape(H, -1)
            bb = b.reshape(H, -1)
            dd = np.abs(aa - bb)
            print(f"{name} old-rows max|diff|={dd[old_cols].max():.1f} new-rows mean|diff|={dd[new_cols].mean():.3f}")
    for name in ("psq", "psq_s", "l2", "l2_bias", "l3", "l1_bias", "l3_bias"):
        if name in A and name in B:
            dd = np.abs(A[name] - B[name])
            print(f"{name} max|diff|={dd.max():.1f} mean|diff|={dd.mean():.3f}")


if __name__ == "__main__":
    main()
