"""Inventory lab.txt experiment items by status mark.

Prints DONE / PARTIAL / NOT DONE lists with counts.
Headers: lines like 'A1. ...' / 'K10. ...' / 'J. ...'; a mark is the
next non-blank line starting with spaces + '[✓' or '[◐'.
G1a/G1b sub-bullets handled specially.
"""
import re
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "lab.txt"
lines = LAB.read_text(encoding="utf-8").splitlines()

done, partial, todo = [], [], []
for i, line in enumerate(lines):
    m = re.match(r"^([A-K])(\d+[a-z]?)\.\s+(.*)", line)
    tag = None
    if m:
        tag = f"{m.group(1)}{m.group(2)}"
    elif re.match(r"^J\.\s+", line):
        tag = "J"
    if tag:
        status = "todo"
        for j in range(i + 1, min(i + 4, len(lines))):
            s = lines[j].strip()
            if not s:
                continue
            if s.startswith("[✓"):
                status = "done"
            elif s.startswith("[◐"):
                status = "partial"
            break
        (done if status == "done" else partial if status == "partial" else todo).append(tag)
    if "- G1a EXPERIMENT" in line or "- G1b EXPERIMENT" in line:
        tag = "G1a" if "G1a" in line else "G1b"
        nxt = lines[i + 2].strip() if i + 2 < len(lines) else ""
        # status line is two lines below the bullet start (wrapped bullet)
        found = ""
        for j in range(i + 1, min(i + 5, len(lines))):
            if "[✓" in lines[j] or "[◐" in lines[j] or "not executed" in lines[j]:
                found = lines[j]
                break
        if "[✓" in found:
            done.append(tag)
        elif "[◐" in found or "not executed" in found:
            partial.append(tag)
            if "not executed" in found and "G1b" in tag:
                partial.remove(tag)
                todo.append(tag)
        else:
            todo.append(tag)

print(f"DONE ({len(done)}): {', '.join(done)}")
print(f"PARTIAL ({len(partial)}): {', '.join(partial)}")
print(f"NOT DONE ({len(todo)}): {', '.join(todo)}")
print(f"TOTAL items: {len(done) + len(partial) + len(todo)}")
