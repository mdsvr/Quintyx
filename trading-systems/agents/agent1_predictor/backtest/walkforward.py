"""
walkforward.py  —  Walk-forward tuning with a sealed hold-out
=============================================================
Time is split per symbol into [ tuning region | hold-out ]. The hold-out is
the last `holdout_frac` of the bars and is touched exactly once, at the end.

Inside the tuning region an expanding-window walk-forward is run: for each
fold, parameters are chosen on the train part ONLY and then scored on the
following unseen test part. Reported out-of-sample numbers are the
concatenation of those test parts, compared against the untuned baseline on
the same bars.

A tuned set is recommended only if it beats the baseline on the hold-out in
both expectancy and Sharpe with enough trades.
"""

import copy
import itertools
import math
import random

import numpy as np

from backtest.calibration import calibration_table, expected_calibration_error, fit_isotonic
from backtest.engine import run_backtest
from backtest.metrics import summarize
from model_config import model_cfg, set_path, with_defaults


def pooled_eval(datasets: dict, config: dict, segments: dict) -> dict:
    """Run every symbol on its (start, end) segment and pool the results."""
    trades, rets, samples, n_bars, per_symbol = [], [], [], 0, {}
    for sym, data in datasets.items():
        s, e = segments[sym]
        res = run_backtest(data, config, s, e)
        per_symbol[sym] = res["metrics"]
        trades += res["trades"]
        rets.append(res["bar_returns"])
        samples += res["samples"]
        n_bars += e - s
    bpy = model_cfg(config)["backtest"]["bars_per_year"]
    r = np.concatenate(rets) if rets else np.zeros(0)
    return {"metrics": summarize(trades, r, bpy, n_bars), "per_symbol": per_symbol,
            "trades": trades, "samples": samples, "bar_returns": r}


def score(metrics: dict, min_trades: int) -> float:
    """t-stat-like objective: expectancy in R scaled by sqrt(trades)."""
    if metrics["trades"] < min_trades:
        return -math.inf
    return metrics["expectancy_r"] * math.sqrt(metrics["trades"])


def candidates(base: dict, grid: dict, max_evals: int, seed: int = 0) -> list:
    """Configs from the grid (random subset if it is bigger than max_evals)."""
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    rng = random.Random(seed)
    if len(combos) > max_evals:
        combos = rng.sample(combos, max_evals)
    out = []
    for combo in combos:
        cfg = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            set_path(cfg, k, v)
        out.append((dict(zip(keys, combo)), cfg))
    return out


def _segments(datasets: dict, lo: float, hi: float) -> dict:
    return {s: (int(len(d.df) * lo), int(len(d.df) * hi)) for s, d in datasets.items()}


def _best(datasets, cands, segments, min_trades):
    best, best_score = None, -math.inf
    for params, cfg in cands:
        sc = score(pooled_eval(datasets, cfg, segments)["metrics"], min_trades)
        if sc > best_score:
            best, best_score = (params, cfg), sc
    return best, best_score


def walk_forward(datasets: dict, base_config: dict, grid: dict, folds: int = 3,
                 holdout_frac: float = 0.2, min_trades: int = 20, max_evals: int = 30,
                 seed: int = 0) -> dict:
    base = with_defaults(base_config)
    cands = candidates(base, grid, max_evals, seed)
    edges = np.linspace(0.0, 1.0 - holdout_frac, folds + 2)

    fold_rows, oos_tuned, oos_base = [], {"trades": [], "rets": [], "bars": 0}, {"trades": [], "rets": [], "bars": 0}
    bpy = model_cfg(base)["backtest"]["bars_per_year"]
    for k in range(folds):
        train = _segments(datasets, 0.0, edges[k + 1])
        test = _segments(datasets, edges[k + 1], edges[k + 2])
        best, _ = _best(datasets, cands, train, min_trades)
        if best is None:
            fold_rows.append({"fold": k, "params": None})
            continue
        params, cfg = best
        t = pooled_eval(datasets, cfg, test)
        b = pooled_eval(datasets, base, test)
        fold_rows.append({"fold": k, "params": params, "tuned": t["metrics"], "baseline": b["metrics"]})
        for acc, res in ((oos_tuned, t), (oos_base, b)):
            acc["trades"] += res["trades"]
            acc["rets"].append(res["bar_returns"])
            acc["bars"] += len(res["bar_returns"])

    def agg(acc):
        r = np.concatenate(acc["rets"]) if acc["rets"] else np.zeros(0)
        return summarize(acc["trades"], r, bpy, acc["bars"])

    # ── Sealed hold-out: tune on everything before it, evaluate once ──────────
    tuning = _segments(datasets, 0.0, 1.0 - holdout_frac)
    holdout = _segments(datasets, 1.0 - holdout_frac, 1.0)
    best, _ = _best(datasets, cands, tuning, min_trades)
    result = {"folds": fold_rows, "walk_forward_oos": {"tuned": agg(oos_tuned), "baseline": agg(oos_base)},
              "grid_size": len(cands)}
    if best is None:
        result["holdout"] = None
        result["recommend"] = False
        return result

    params, cfg = best
    # Fit calibration on tuning-region outcomes only, judge it on the hold-out
    fit_samples = pooled_eval(datasets, cfg, tuning)["samples"]
    knots = fit_isotonic([s["confidence"] for s in fit_samples], [s["win"] for s in fit_samples])

    h_tuned = pooled_eval(datasets, cfg, holdout)
    h_base = pooled_eval(datasets, base, holdout)
    conf = [s["confidence"] for s in h_tuned["samples"]]
    win = [s["win"] for s in h_tuned["samples"]]
    cal_cfg = copy.deepcopy(cfg)
    cal_cfg["model"]["calibration"] = knots
    from fusion_engine.confidence import apply_calibration
    cal_conf = [apply_calibration(c, cal_cfg) for c in conf]

    mt, mb = h_tuned["metrics"], h_base["metrics"]
    result.update({
        "best_params": params,
        "holdout": {"tuned": mt, "baseline": mb, "per_symbol": h_tuned["per_symbol"]},
        "calibration": {
            "knots": knots,
            "table_raw": calibration_table(conf, win),
            "ece_raw": expected_calibration_error(conf, win),
            "table_calibrated": calibration_table(cal_conf, win),
            "ece_calibrated": expected_calibration_error(cal_conf, win),
        },
        "recommend": bool(mt["trades"] >= min_trades and mt["expectancy_r"] > mb["expectancy_r"]
                          and mt["sharpe"] > mb["sharpe"]),
        "tuned_config": cfg,
    })
    return result
