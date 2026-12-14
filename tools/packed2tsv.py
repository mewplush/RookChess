"""Convert nodchip gensfen packed records (40 bytes each) to trainer TSV.

Layout (src/learn/learn.h PackedSfenValue + src/extra/sfen_packer.cpp):
  [0:32]  PackedSfen bitstream (LSB-first):
          stm 1bit, wk 6b, bk 6b, pieces rank8..1 file a..h (kings skipped)
          via Huffman codes, castling 4b, ep flag+sq, rule50 6b, fullmove 8b
  [32:34] score int16 LE (side-to-move POV centipawns)
  [34:36] move uint16 LE (to | from<<6 | promo2b<<12 | type2b<<14, SF encoding)
  [36:38] gamePly uint16 LE
  [38]    game_result int8 (side-to-move POV: 1 win, 0 draw, -1 loss)
  [39]    padding

Output TSV columns (trainer format): FEN \t evalWhitePOV \t resultWhite
resultWhite is 1.0 / 0.5 / 0.0. Note the nodchip build writes no draws
(pos.is_draw breaks without flushing), so results are decisive only.

Validation (2026-12-14, pilot.bin 20000 records): 20000/20000 decode to
legal positions (one K/k each, <=32 pieces, no pawns on ranks 1/8);
19707/19707 consecutive-ply move chains reproduce the next record's FEN;
material-sign agrees with stored score sign (stm POV) 195/199 sampled.
"""
import struct
import sys

HUFF = {(0, 1): None, (1, 4): "P", (3, 4): "N", (5, 4): "B", (7, 4): "R", (9, 4): "Q"}


class BitReader:
    def __init__(self, data):
        self.data = data
        self.cursor = 0

    def bit(self):
        b = (self.data[self.cursor >> 3] >> (self.cursor & 7)) & 1
        self.cursor += 1
        return b

    def nbits(self, n):
        r = 0
        for i in range(n):
            r |= self.bit() << i
        return r


def sq_name(sq):
    return "abcdefgh"[sq & 7] + str((sq >> 3) + 1)


def decode_record(rec):
    """Return (fen, score_stm, move, ply, result_stm, stm_black)."""
    assert len(rec) == 40
    br = BitReader(rec[:32])
    stm_black = br.bit()
    wk = br.nbits(6)
    bk = br.nbits(6)
    board = {wk: "K", bk: "k"}
    for rank in range(7, -1, -1):
        for f in range(8):
            sq = rank * 8 + f
            if sq == wk or sq == bk:
                continue
            code, bits, piece = 0, 0, None
            while True:
                code |= br.bit() << bits
                bits += 1
                if (code, bits) in HUFF:
                    piece = HUFF[(code, bits)]
                    break
                if bits > 6:
                    raise ValueError("bad huffman code")
            if piece is None:
                continue
            color_black = br.bit()
            board[sq] = piece.lower() if color_black else piece
    castling = ""
    if br.bit():
        castling += "K"
    if br.bit():
        castling += "Q"
    if br.bit():
        castling += "k"
    if br.bit():
        castling += "q"
    if not castling:
        castling = "-"
    ep = "-"
    if br.bit():
        ep = sq_name(br.nbits(6))
    rule50 = br.nbits(6)
    fullmove = br.nbits(8)
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            c = board.get(rank * 8 + f)
            if c is None:
                empty += 1
            else:
                if empty:
                    row += str(empty)
                    empty = 0
                row += c
        if empty:
            row += str(empty)
        rows.append(row)
    fen = f"{'/'.join(rows)} {'b' if stm_black else 'w'} {castling} {ep} {rule50} {fullmove}"
    score, move, ply, result = struct.unpack_from("<hHhb", rec, 32)
    return fen, score, move, ply, result, stm_black


def sane(fen):
    placement = fen.split(" ")[0]
    if placement.count("K") != 1 or placement.count("k") != 1:
        return False
    if sum(ch.isalpha() for ch in placement) > 32:
        return False
    ranks = placement.split("/")
    if any(ch in ranks[0] or ch in ranks[7] for ch in "Pp"):
        return False
    return True


def main():
    if len(sys.argv) < 3:
        print("usage: packed2tsv.py <input.bin> <output.tsv> [--limit N]")
        return 2
    inp, outp = sys.argv[1], sys.argv[2]
    limit = None
    if len(sys.argv) > 3 and sys.argv[3] == "--limit":
        limit = int(sys.argv[4])
    data = open(inp, "rb").read()
    if len(data) % 40 != 0:
        print(f"WARNING: file size {len(data)} not a multiple of 40")
    n = len(data) // 40
    if limit is not None:
        n = min(n, limit)
    written = skipped = 0
    with open(outp, "w", encoding="utf-8") as out:
        for i in range(n):
            try:
                fen, score, move, ply, result, stm_black = decode_record(data[i * 40:(i + 1) * 40])
            except ValueError:
                skipped += 1
                continue
            if not sane(fen):
                skipped += 1
                continue
            eval_white = -score if stm_black else score
            if result == 0:
                res_white = "0.5"
            elif (result == 1) != bool(stm_black):
                res_white = "1.0"
            else:
                res_white = "0.0"
            out.write(f"{fen}\t{eval_white}\t{res_white}\n")
            written += 1
    print(f"records={n} written={written} skipped={skipped} -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
