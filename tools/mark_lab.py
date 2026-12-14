import re
import sys
from pathlib import Path

LAB = Path(r"C:\Users\Pc-Ryzen3\OneDrive\Área de Trabalho\idontknowhowtoplaychess\lab.txt")

MARKS = {
    "A1": "[✓ DONE 2026-12-13: puzzles@0.3 stacked scored 0.0 @400 (CI -23..+23) - no gain.]",
    "A3": "[✓ DONE 2026-12-13: full 40M test80 stacked +0.9 @400 - inconclusive; data scale alone does not help at H256.]",
    "A4": "[✓ DONE 2026-12-14: deep_elite 1.2M SF16@20k stacked +1.0 @1040 (CI -14..+16) - inconclusive, not promoted.]",
    "A6": "[✓ DONE 2026-12-13: evaldb@0.1 +14.7 @1040 campaign / +3.9 @1680 reported segment - inconclusive; @0.03 dose -8.7 @400.]",
    "B7": "[◐ pre-lab H512 attempt failed (data-starved + speed tax); proper scaled retest NOT executed yet.]",
    "B8": "[◐ RUNNING 2026-12-14: H384 warm-expanded trained (8.2 min); SPRT 20ms + 100ms ladder in progress - verdict pending.]",
    "C12": "[✓ DONE 2026-12-13: +8.7 @400 (CI -15..+33) - inconclusive.]",
    "C13": "[✓ DONE 2026-12-13: +8.7 @400 (CI -17..+34) - inconclusive.]",
    "C14": "[✓ DONE 2026-12-13: -26.1 @400 (CI -51..-1) - epochs3 rejected.]",
    "C15": "[✓ DONE 2026-12-13: +13.9 @400 -> +6.0 @1040 (CI -9..+21) - inconclusive.]",
    "C16": "[✓ DONE 2026-12-13: +2.6 @400 - inconclusive; batch2048 neutral.]",
    "C17": "[✓ DONE 2026-12-13: -4.3 @400 - inconclusive; batch8192 neutral-negative.]",
    "C18": "[✓ DONE 2026-12-13: 0.0 @400 - wd0 identical outcome.]",
    "C19": "[✓ DONE 2026-12-13: +12.2 @400 -> +2.0 @1040 - inconclusive.]",
    "C20": "[✓ DONE 2026-12-13: -9.6 @400 - inconclusive; target-mat 0.18 no gain.]",
    "C21": "[✓ DONE 2026-12-13: +1.7 @400 - inconclusive; target-draw 0.25 neutral.]",
    "C22": "[✓ DONE 2026-12-13: seed42 rerun -13.0 @400 - noise floor / seed variance measured (ruler for all verdicts).]",
    "C23": "[✓ DONE 2026-12-13: gentle continuation lr2e-5 x1 -23.5 @400 - negative (CI -48..+1).]",
    "F33": "[✓ DONE 2026-12-13/14: pilot + packed-SFEN parser validated (20000/20000 legal, move chains exact); production rate 942 rec/s measured in F34.]",
    "F34": "[✓ DONE 2026-12-14: gensfen 3M stacked replacing chessmont +1.7 @400 - inconclusive/neutral.]",
    "F37": "[✓ DONE 2026-12-14: gensfen fine-tune lr5e-5 x1 -49.0 @400 (CI -75..-24) - REJECTED.]",
    "G2": "[✓ DONE 2026-12-13: CLOSED - loss constants match nnue-pytorch exactly, no renorm diff.]",
    "G2b": "[✓ DONE 2026-12-13: lambda schedule 1.0->0.7 -0.9 @400 - no gain.]",
    "H4": "[✓ DONE 2026-12-14: hybrid_mat=300 -49.6 @360, H0 accepted - REJECTED (SF trick does not transfer).]",
    "H5": "[✓ DONE 2026-12-14: audit complete - trainer/inference PSQT path matches, no bug found.]",
    "H7": "[✓ DONE 2026-12-14: SF-closeness does NOT predict strength (ft_evaldb closest yet -48 Elo; RKNUE7 < bake_sf agreement yet +37). See MAIN MISSION.]",
    "H8": "[✓ DONE/ADOPTED: LTC-confirmation discipline in use for promotions (RKNUE8 passed 20ms H1 + 100ms check).]",
    "I7": "[◐ PARTIAL: seed variance measured via C22 (-13 @400); best-of-N lottery itself NOT executed.]",
}

text = LAB.read_text(encoding="utf-8")
lines = text.splitlines()

# Legend after the champion intro paragraph (line with "~+195 vs base").
legend = ("STATUS MARKS (added 2026-12-14): ✓ = executed (verdict in brackets). "
          "◐ = partially run / running. Unmarked = not yet executed.")
for i, line in enumerate(lines):
    if "~+195 vs base" in line:
        lines.insert(i + 1, "")
        lines.insert(i + 2, legend)
        break
else:
    sys.exit("champion intro anchor not found")

out = []
marked = []
missing = []
for line in lines:
    out.append(line)
    m = re.match(r"^([A-Z]\d+[a-z]?)\.\s", line)
    if m and m.group(1) in MARKS:
        eid = m.group(1)
        if eid in marked:
            print(f"WARNING duplicate header for {eid}, skipping second")
            continue
        out.append("    " + MARKS[eid])
        marked.append(eid)

for eid in MARKS:
    if eid not in marked:
        missing.append(eid)
print(f"marked {len(marked)}: {', '.join(marked)}")
if missing:
    print(f"MISSING (not applied): {', '.join(missing)}")
    sys.exit(1)

LAB.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote {LAB} ({len(out)} lines)")
