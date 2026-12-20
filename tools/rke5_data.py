#!/usr/bin/env python3
"""RKE5 data prep: HalfKAv2_hm-style features, 32 king buckets, dual perspective.

Mirrors src/rke5.rs exactly (see feature/king_info there):
  bucket = (folded >> 3) * 4 + (folded & 3), folded = king square oriented to
  the perspective and file-folded (mirror).
  idx = (bucket * 11 + piece_idx) << 6 | mapped_square
  own pieces 0..4, enemy pieces 5..9, enemy king 10; own king is omitted.

Cache format (numpy .npy, memory-mappable):
  idx_w, idx_b : uint16 [N, 32]  (65535 = padding)
  bucket       : uint8  [N]      (0..7 output bucket)
  cp           : int16  [N]      (white POV)
  result       : float32 [N]     (white POV: 1 / 0.5 / 0)
  stm_white    : bool  [N]
"""
import os
import zlib
import numpy as np
import chess

PS = 11
BUCKETS = 32
INPUTS = BUCKETS * PS * 64
MAX_FEATS = 32
PAD = 65535
PIECE_IDX = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
    chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5,
}


def king_info(board, perspective):
    sq = board.king(perspective)
    if sq is None:
        return 0, False
    oriented = sq if perspective == chess.WHITE else sq ^ 56
    mirror = (oriented & 7) >= 4
    folded = oriented ^ 7 if mirror else oriented
    bucket = (folded >> 3) * 4 + (folded & 3)
    return bucket, mirror


def feature_idx(bucket, mirror, perspective, piece, color, sq):
    pt = piece.piece_type
    if color == perspective:
        if pt == chess.KING:
            return None
        idx = PIECE_IDX[pt]
    elif pt == chess.KING:
        idx = 10
    else:
        idx = 5 + PIECE_IDX[pt]
    mapped = sq if perspective == chess.WHITE else sq ^ 56
    if mirror:
        mapped ^= 7
    return (bucket * PS + idx) << 6 | mapped


def features_for_fen(fen):
    board = chess.Board(fen)
    kw, mw = king_info(board, chess.WHITE)
    kb, mb = king_info(board, chess.BLACK)
    iw = [PAD] * MAX_FEATS
    ib = [PAD] * MAX_FEATS
    nw = nb = 0
    for sq, piece in board.piece_map().items():
        color = board.color_at(sq)
        i = feature_idx(kw, mw, chess.WHITE, piece, color, sq)
        if i is not None:
            iw[nw] = i
            nw += 1
        i = feature_idx(kb, mb, chess.BLACK, piece, color, sq)
        if i is not None:
            ib[nb] = i
            nb += 1
    npieces = len(board.piece_map())
    bucket = max(0, min(7, (npieces - 2) // 4))
    return iw, ib, bucket, board.turn == chess.WHITE


def _grow(idx_w, idx_b, bucket, cp, result, stm_white, n):
    cap = max(n * 2, 1 << 20)
    idx_w2 = np.empty((cap, MAX_FEATS), dtype=np.uint16)
    idx_b2 = np.empty((cap, MAX_FEATS), dtype=np.uint16)
    idx_w2[:n] = idx_w[:n]
    idx_b2[:n] = idx_b[:n]
    bucket2 = np.empty((cap,), dtype=np.uint8)
    cp2 = np.empty((cap,), dtype=np.int16)
    result2 = np.empty((cap,), dtype=np.float32)
    stm2 = np.empty((cap,), dtype=bool)
    bucket2[:n] = bucket[:n]
    cp2[:n] = cp[:n]
    result2[:n] = result[:n]
    stm2[:n] = stm_white[:n]
    return idx_w2, idx_b2, bucket2, cp2, result2, stm2


def build(sources, out_path, dedup=True, verbose=True):
    """sources: list of (path, keep_frac, draw_keep_frac, row_limit)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    idx_w = np.full((1 << 20, MAX_FEATS), PAD, dtype=np.uint16)
    idx_b = np.full((1 << 20, MAX_FEATS), PAD, dtype=np.uint16)
    bucket = np.empty((1 << 20,), dtype=np.uint8)
    cp = np.empty((1 << 20,), dtype=np.int16)
    result = np.empty((1 << 20,), dtype=np.float32)
    stm_white = np.empty((1 << 20,), dtype=bool)
    n = 0
    total = 0
    seen = set() if dedup else None
    for path, keep, draw_keep, limit in sources:
        read = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                fen, cp_s, res_s = parts[0], parts[1], parts[2]
                try:
                    c = int(cp_s)
                    r = float(res_s)
                except ValueError:
                    continue
                if not (0.0 <= r <= 1.0):
                    continue
                read += 1
                total += 1
                if limit and read > limit:
                    break
                h = zlib.crc32(fen.encode("utf-8", "replace"))
                if keep < 1.0 and (h % 10000) >= keep * 10000:
                    continue
                if r == 0.5 and draw_keep < 1.0 and (h % 10000) >= draw_keep * 10000:
                    continue
                if dedup:
                    if h in seen:
                        continue
                    seen.add(h)
                try:
                    iw, ib, bk, sw = features_for_fen(fen)
                except Exception:
                    continue
                if n == idx_w.shape[0]:
                    idx_w, idx_b, bucket, cp, result, stm_white = _grow(
                        idx_w, idx_b, bucket, cp, result, stm_white, n)
                idx_w[n] = iw
                idx_b[n] = ib
                bucket[n] = bk
                cp[n] = c
                result[n] = r
                stm_white[n] = sw
                n += 1
                if verbose and n % 500000 == 0:
                    print(f"  {n} rows kept ({read} read in current file)", flush=True)
    idx_w = idx_w[:n]
    idx_b = idx_b[:n]
    bucket = bucket[:n]
    cp = cp[:n]
    result = result[:n]
    stm_white = stm_white[:n]
    np.savez(out_path, idx_w=idx_w, idx_b=idx_b, bucket=bucket, cp=cp,
             result=result, stm_white=stm_white)
    if verbose:
        print(f"wrote {out_path}: {n} rows (read {total})")
    return n


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True,
                   help="path[@keep[@draw_keep]][@limit] entries")
    p.add_argument("--out", required=True)
    p.add_argument("--no-dedup", action="store_true")
    a = p.parse_args()
    sources = []
    for spec in a.sources:
        bits = spec.split("@")
        path = bits[0]
        keep = float(bits[1]) if len(bits) > 1 else 1.0
        draw_keep = float(bits[2]) if len(bits) > 2 else 1.0
        limit = int(bits[3]) if len(bits) > 3 else 0
        sources.append((path, keep, draw_keep, limit))
    build(sources, a.out, dedup=not a.no_dedup)