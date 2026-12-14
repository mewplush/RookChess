"""Linear interpolation between two same-architecture rookchess nets.

Usage: interp_net.py <a.bin> <b.bin> <w_b> <out.bin>
Output = round((1-w)*A + w*B) per tensor (int16/int32 file space; the
per-tensor quantization scales are constants, so this is also linear
interpolation in float space). Header must match between A and B.
Used for the T9 one-parameter family (alpha <-> SF-ward endpoint).
"""
import struct
import sys

MAGIC = b"RKNUE4\x00\x00"


def load_net(path):
    data = open(path, "rb").read()
    assert data[:8] == MAGIC, f"bad magic in {path}"
    hdr = list(struct.unpack_from("<8I", data, 8))
    inputs, h, l2, ob, qa, qb, l2s, l3 = hdr
    off = 40
    tensors = []  # (kind, values) kind 'h'=i16 'i'=i32

    def take(kind, n):
        nonlocal off
        fmt = f"<{n}h" if kind == "h" else f"<{n}i"
        v = list(struct.unpack_from(fmt, data, off))
        off += (2 if kind == "h" else 4) * n
        tensors.append((kind, v))

    take("h", h)                    # ft_bias
    take("h", inputs * h)           # ft
    take("i", l2)                   # l1_bias
    take("h", h * l2)               # l1
    take("i", l3)                   # l3_bias
    take("h", l2 * l3)              # l3
    take("i", ob)                   # l2_bias
    take("i", ob * l3)              # l2
    take("i", inputs * ob)          # psqt
    assert off == len(data), f"{path}: parsed {off} of {len(data)} bytes"
    return hdr, tensors


def main():
    if len(sys.argv) < 5:
        print("usage: interp_net.py <a.bin> <b.bin> <w_b> <out.bin>")
        return 2
    pa, pb, w_s, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    w = float(w_s)
    assert 0.0 <= w <= 1.0
    ha, ta = load_net(pa)
    hb, tb = load_net(pb)
    assert ha == hb, f"header mismatch: {ha} vs {hb}"
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *ha))
        for (ka, va), (kb, vb) in zip(ta, tb):
            assert ka == kb and len(va) == len(vb)
            mixed = [round((1.0 - w) * x + w * y) for x, y in zip(va, vb)]
            f.write(struct.pack(f"<{len(mixed)}{ka}", *mixed))
    print(f"interp w_b={w}: {pa} x {1-w:.2f} + {pb} x {w:.2f} -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
