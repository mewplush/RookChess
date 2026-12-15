"""Uniform output-scale a net by factor s (all buckets).

Multiplies l2_bias, l2, and psqt by s (the full output numerator), so
the final cp output scales by ~s (pre-clamp). Used for the K6/D24
global-scale test (measured slope ratio engine/SF = 1.099).

Usage: scale_net.py <in.bin> <out.bin> <factor>
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_net import MAGIC, load_net  # noqa: E402


def main():
    if len(sys.argv) < 4:
        print("usage: scale_net.py <in.bin> <out.bin> <factor>")
        return 2
    inp, outp, factor = sys.argv[1], sys.argv[2], float(sys.argv[3])
    hdr, tensors = load_net(inp)
    inputs, h, l2n, ob, qa, qb, l2s, l3 = hdr
    names = ["ft_bias", "ft", "l1_bias", "l1", "l3_bias", "l3", "l2_bias", "l2", "psqt"]
    t = {n: list(v) for n, (_, v) in zip(names, tensors)}
    t["l2_bias"] = [round(v * factor) for v in t["l2_bias"]]
    t["l2"] = [round(v * factor) for v in t["l2"]]
    t["psqt"] = [round(v * factor) for v in t["psqt"]]
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *hdr))
        for name in names:
            kind = tensors[names.index(name)][0]
            f.write(struct.pack(f"<{len(t[name])}{kind}", *t[name]))
    print(f"scaled {inp} x{factor} -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
