"""Uniform weight soup (model soup, K1): average N same-arch nets.

Usage: soup_net.py <out.bin> <net1.bin> <net2.bin> [net3.bin ...]
Averages in stored int space per tensor (per-tensor quantization scales
are constants, so this equals float averaging up to rounding), rounded.
All nets must share the same header.
"""
import struct
import sys

from interp_net import MAGIC, load_net


def main():
    if len(sys.argv) < 4:
        print("usage: soup_net.py <out.bin> <net1.bin> <net2.bin> [more...]")
        return 2
    outp = sys.argv[1]
    paths = sys.argv[2:]
    hdr0, tensors0 = load_net(paths[0])
    acc = [[float(v) for v in vals] for _, vals in tensors0]
    kinds = [k for k, _ in tensors0]
    for p in paths[1:]:
        hdr, tensors = load_net(p)
        assert hdr == hdr0, f"header mismatch: {p}"
        for j, ((k1, _), (k2, vals)) in enumerate(zip(tensors0, tensors)):
            assert k1 == k2
            acc[j] = [a + b for a, b in zip(acc[j], vals)]
    n = len(paths)
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *hdr0))
        for kind, vals in zip(kinds, acc):
            mixed = [round(v / n) for v in vals]
            f.write(struct.pack(f"<{len(mixed)}{kind}", *mixed))
    print(f"soup of {n} nets -> {outp}: {', '.join(paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
