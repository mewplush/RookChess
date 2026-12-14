"""Expand a rookchess NNUE net from H_old to H_new (pairwise-product layout).

Accumulator layout per side is [half1 (H/2) | half2 (H/2)]; the L1 input is
[us products (H/2) | them products (H/2)]. Expansion inserts zero slots:
  ft_bias/ft rows: [0..h_old) | zeros(h_new/2-h_old) | [h_old..H_old) | zeros(...)
  l1 rows:         same mapping over the H_old input rows
All other tensors (biases, l3, l2, psqt) are copied unchanged.

New L1 rows are ZERO, so the expanded net computes exactly the same
function as the original (verifiable: bench signature must match).
New FT columns are randomized small ints (default uniform [-16,16]):
with pairwise products, all-zero new units would have zero gradient and
stay dead forever; random FT + zero L1 rows breaks symmetry only through
training updates to the L1 rows first, then FT.

Usage: expand_net.py <in.bin> <out.bin> <H_new> [seed] [rand_amp]
"""
import random
import struct
import sys

MAGIC = b"RKNUE4\x00\x00"


def main():
    if len(sys.argv) < 4:
        print("usage: expand_net.py <in.bin> <out.bin> <H_new> [seed] [rand_amp]")
        return 2
    inp, outp = sys.argv[1], sys.argv[2]
    h_new = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    amp = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    rng = random.Random(seed)

    data = open(inp, "rb").read()
    assert data[:8] == MAGIC, "bad magic"
    hdr = list(struct.unpack_from("<8I", data, 8))
    inputs, h_old, l2, ob, qa, qb, l2s, l3 = hdr
    print(f"header: INPUTS={inputs} H={h_old} L2={l2} OB={ob} QA={qa} QB={qb} L2_SCALE={l2s} L3={l3}")
    assert h_new > h_old and h_new % 2 == 0, "bad H_new"
    if h_new % 32 != 0:
        print("WARNING: H_new not a multiple of 32 (AVX2 path assumes 32-wide chunks)")
    ho, hn = h_old // 2, h_new // 2  # half widths
    assert hn >= ho

    off = 8 + 32

    def take_i16(n):
        nonlocal off
        v = list(struct.unpack_from(f"<{n}h", data, off))
        off += 2 * n
        return v

    def take_i32(n):
        nonlocal off
        v = list(struct.unpack_from(f"<{n}i", data, off))
        off += 4 * n
        return v

    ft_bias = take_i16(h_old)
    ft = take_i16(inputs * h_old)
    l1_bias = take_i32(l2)
    l1 = take_i16(h_old * l2)  # L1IN == H rows of L2
    l3_bias = take_i32(l3)
    l3w = take_i16(l2 * l3)
    l2_bias = take_i32(ob)
    l2w = take_i32(ob * l3)
    psqt = take_i32(inputs * ob)
    assert off == len(data), f"size mismatch: parsed {off} of {len(data)}"

    def expand_vec(v, randomize):
        out = [0] * h_new
        out[:ho] = v[:ho]
        out[hn:hn + ho] = v[ho:h_old]
        if randomize:
            for i in list(range(ho, hn)) + list(range(hn + ho, h_new)):
                out[i] = rng.randint(-amp, amp)
        return out

    new_ft_bias = expand_vec(ft_bias, randomize=False)  # biases stay zero in new slots
    new_ft = []
    for r in range(inputs):
        new_ft.extend(expand_vec(ft[r * h_old:(r + 1) * h_old], randomize=True))
    # L1: expand at ROW level (each old row = L2 values), new rows zero.
    new_l1 = [0] * (h_new * l2)
    for src in range(h_old):
        dst = src if src < ho else src - ho + hn
        new_l1[dst * l2:(dst + 1) * l2] = l1[src * l2:(src + 1) * l2]

    hdr[1] = h_new
    with open(outp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *hdr))
        f.write(struct.pack(f"<{h_new}h", *new_ft_bias))
        f.write(struct.pack(f"<{inputs * h_new}h", *new_ft))
        f.write(struct.pack(f"<{l2}i", *l1_bias))
        f.write(struct.pack(f"<{h_new * l2}h", *new_l1))
        f.write(struct.pack(f"<{l3}i", *l3_bias))
        f.write(struct.pack(f"<{l2 * l3}h", *l3w))
        f.write(struct.pack(f"<{ob}i", *l2_bias))
        f.write(struct.pack(f"<{ob * l3}i", *l2w))
        f.write(struct.pack(f"<{inputs * ob}i", *psqt))
    import os
    print(f"expanded H {h_old} -> {h_new}: {inp} -> {outp} ({os.path.getsize(outp):,} bytes), seed={seed} amp={amp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
