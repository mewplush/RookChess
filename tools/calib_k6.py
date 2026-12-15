"""K6: fit eval->result calibration scale on held-out Feb positions.

Gets champion-candidate E static evals (UCI `eval`) for strided Feb-2018
rows (fen, lichess_eval_white, result_white), then logistic-fits
P(white wins | decisive) = sigmoid(a*eval_cp + b) separately for the
engine eval and for lichess's own eval. Scale k = 1/a (cp per logit):
k=1 in units where the fitted slope is 1/1000cp... reported as
centipawns-to-even-odds (cp at p=0.75 for symmetric sigmoid: x75 = ln(3)/a).
Also per material-bucket fits. Engine cp needs shrink/expand by factor
(k_engine / k_lichess) to match SF-scale calibration if they differ.
"""
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FEB = Path(r"D:\nnue-data\lich2018_02_eval.tsv")
ENGDIR = ROOT / "engines/camp_t9b_endpoint"


def engine_evals(fens):
    p = subprocess.Popen([str(ENGDIR / "rookchess.exe")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1, cwd=str(ENGDIR))
    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()
    send("uci")
    while True:
        if p.stdout.readline().startswith("uciok"):
            break
    out = []
    for fen in fens:
        stm_white = fen.split(" ")[1] == "w"
        send(f"position fen {fen}")
        send("eval")
        while True:
            line = p.stdout.readline()
            if line.startswith("eval "):
                cp_stm = int(line.split()[1])
                break
        out.append(cp_stm if stm_white else -cp_stm)
    send("quit")
    try:
        p.wait(timeout=10)
    except Exception:
        p.kill()
    return np.array(out, dtype=float)


def fit_logistic(x, y):
    """IRLS logistic regression y~sigmoid(a*x+b); x in cp (unscaled internally by /1000)."""
    xs = x / 1000.0
    X = np.column_stack([xs, np.ones_like(xs)])
    beta = np.array([1.0, 0.0])
    for _ in range(50):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        W = p * (1 - p) + 1e-9
        grad = X.T @ (y - p)
        H = (X.T * W) @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    a_per1000, b = beta
    a = a_per1000 / 1000.0
    # logloss at fit and at identity scale (a=1/1000*? identity = p=sigmoid(x/1000*logit_scale))
    return a, b


def logloss(x, y, a, b):
    z = np.clip(a * x + b, -30, 30)
    p = 1 / (1 + np.exp(-z))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    rows = []
    with open(FEB, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 100 != 0:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            rows.append(parts)
    print(f"sampled rows: {len(rows)}")
    fens = [r[0] for r in rows]
    lich = np.array([float(r[1]) for r in rows])
    result = np.array([float(r[2]) for r in rows])
    t0 = time.time()
    eng = engine_evals(fens)
    print(f"engine evals done in {time.time()-t0:.1f}s")

    decisive = (result == 0.0) | (result == 1.0)
    y = result[decisive]
    print(f"decisive games: {decisive.sum()} / {len(rows)}")

    for name, x_all in [("engineE", eng), ("lichess_eval", lich)]:
        x = np.clip(x_all[decisive], -2000, 2000)
        a, b = fit_logistic(x, y)
        # x75: cp offset from bias point where p=0.75
        x75 = (np.log(3) - b) / a if a != 0 else float("inf")
        ll_fit = logloss(x, y, a, b)
        # reference slope: 400cp = 1 Elo unit in logit terms
        a_ref = np.log(10) / 400
        ll_ref = logloss(x, y, a_ref, 0.0)
        print(f"{name}: a={a:.6f}/cp  x75={x75:.0f}cp  logloss fit={ll_fit:.4f} ref(a=ln10/400,b=0)={ll_ref:.4f}  "
              f"scale_vs_ref={a_ref/a:.2f}x")

    # per-bucket fits (engine eval)
    print("\nper-bucket engine fits (piece count groups):")
    eng_d = eng[decisive]
    fen_d = [f for f, d in zip(fens, decisive) if d]
    for lo, hi in [(2, 9), (10, 17), (18, 25), (26, 32)]:
        idx = [i for i, fn in enumerate(fen_d) if lo <= sum(c.isalpha() for c in fn.split(" ")[0]) <= hi]
        if len(idx) < 500:
            print(f"  pieces {lo}-{hi}: n={len(idx)} too small")
            continue
        x = np.clip(eng_d[idx], -2000, 2000)
        a, b = fit_logistic(x, y[idx])
        print(f"  pieces {lo}-{hi}: n={len(idx)} a={a:.6f} x75={(np.log(3)-b)/a:.0f}cp")


if __name__ == "__main__":
    main()
