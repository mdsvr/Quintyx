"""
calibration.py  —  Confidence vs realised outcome
=================================================
Pure numpy. Gives you:

  calibration_table  — per confidence bin: count, mean confidence, realised win rate
  fit_isotonic       — pool-adjacent-violators fit; returns knots {"x": [...], "y": [...]}
                       that drop straight into config.json → model.calibration
  expected_calibration_error — count-weighted |win rate - mean confidence|

Fit on in-sample data only, then judge the table on held-out data.
"""

import numpy as np


def calibration_table(conf, outcome, bins: int = 10) -> list:
    conf = np.asarray(conf, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    rows = []
    if conf.size == 0:
        return rows
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        rows.append({
            "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
            "count": int(m.sum()),
            "mean_confidence": float(conf[m].mean()),
            "win_rate": float(outcome[m].mean()),
        })
    return rows


def expected_calibration_error(conf, outcome, bins: int = 10) -> float:
    rows = calibration_table(conf, outcome, bins)
    total = sum(r["count"] for r in rows)
    if not total:
        return 0.0
    return float(sum(r["count"] * abs(r["win_rate"] - r["mean_confidence"]) for r in rows) / total)


def fit_isotonic(conf, outcome) -> dict:
    """Monotone non-decreasing fit of outcome on confidence (PAV). Returns knots."""
    conf = np.asarray(conf, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if conf.size == 0:
        return {"x": [], "y": []}
    order = np.argsort(conf, kind="stable")
    xs, ys = conf[order], outcome[order]

    # Blocks of [sum, weight, x_min, x_max]
    blocks = []
    for x, y in zip(xs, ys):
        blocks.append([y, 1.0, x, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, w, _, hi = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += w
            blocks[-1][3] = hi

    kx, ky = [], []
    for s, w, lo, hi in blocks:
        mean = s / w
        for x in ((lo, hi) if hi > lo else (lo,)):
            kx.append(float(x))
            ky.append(float(mean))
    return {"x": kx, "y": ky}
