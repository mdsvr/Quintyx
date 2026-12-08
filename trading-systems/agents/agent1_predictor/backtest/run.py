"""
run.py  —  Backtest / tuning command line
=========================================
From the agent1_predictor folder:

  # Baseline: legacy unweighted direction vs the current weighted direction
  python -m backtest.run --symbols AAPL MSFT SPY --interval 1h --period 730d

  # Walk-forward tuning with a sealed hold-out (writes a candidate config, never config.json)
  python -m backtest.run --symbols AAPL MSFT SPY --interval 1h --period 730d --tune --out tuned.json

  # Local candles instead of yfinance
  python -m backtest.run --csv RELIANCE=data/reliance_15m.csv --interval 15m

bars_per_year is derived from --interval (1h = 1764, 15m = 6552); --bars-per-year overrides it.
All reported numbers are on bars the parameters were not chosen on: baseline
runs use fixed defaults, tuned runs report walk-forward out-of-sample and a
hold-out that tuning never saw.
"""

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.calibration import calibration_table, expected_calibration_error
from backtest.data import load_csv, load_history
from backtest.engine import PreparedData, check_no_lookahead, signal_attribution
from backtest.metrics import format_summary
from backtest.walkforward import pooled_eval, walk_forward
from model_config import load_config, set_path

# Bars per trading year by interval (US equity hours; override with --bars-per-year)
BARS_PER_YEAR = {"1d": 252, "1h": 7 * 252, "60m": 7 * 252, "30m": 13 * 252,
                 "15m": 26 * 252, "5m": 78 * 252}

DEFAULT_GRID = {
    "guardian.confidence_threshold": [0.5, 0.55, 0.6, 0.65, 0.7],
    "risk.stop_loss_atr_multiplier": [1.5, 2.0, 2.5],
    "risk.target_atr_multiplier": [3.0, 4.0, 5.0],
    "model.confidence.scale": [1.2, 1.5, 1.8],
    "model.signals.trend_mode": ["binary", "graded"],
    "model.mtf.enabled": [False, True],
}


def _print_table(title, rows):
    print(f"\n{title}")
    print(f"  {'bin':<9}{'n':>6}{'mean conf':>11}{'win rate':>10}")
    for r in rows:
        print(f"  {r['bin']:<9}{r['count']:>6}{r['mean_confidence']:>11.3f}{r['win_rate']:>10.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="*", default=[])
    ap.add_argument("--csv", nargs="*", default=[], help="NAME=path.csv pairs")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--period", default="730d")
    ap.add_argument("--config", default=None, help="config.json to use (default: the repo one)")
    ap.add_argument("--bars-per-year", type=float, default=None)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--min-trades", type=int, default=20)
    ap.add_argument("--max-evals", type=int, default=30)
    ap.add_argument("--out", default=None, help="write the tuned candidate config here")
    ap.add_argument("--refresh", action="store_true", help="re-download cached history")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    bpy = args.bars_per_year or BARS_PER_YEAR.get(args.interval)
    if bpy:
        set_path(config, "model.backtest.bars_per_year", bpy)

    datasets = {}
    for sym in args.symbols:
        datasets[sym] = PreparedData(load_history(sym, args.interval, args.period, args.refresh))
    for pair in args.csv:
        name, path = pair.split("=", 1)
        datasets[name] = PreparedData(load_csv(path))
    if not datasets:
        ap.error("give --symbols and/or --csv")

    for sym, d in datasets.items():
        check_no_lookahead(d.raw)
        print(f"[ok] {sym}: {len(d.df)} bars, no-lookahead check passed")

    full = {s: (0, len(d.df)) for s, d in datasets.items()}
    legacy = copy.deepcopy(config)
    set_path(legacy, "model.direction_mode", "legacy_sum")

    print("\n== Baseline (fixed parameters, nothing tuned) ==")
    res_legacy = pooled_eval(datasets, legacy, full)
    res_now = pooled_eval(datasets, config, full)
    print(format_summary("legacy unweighted direction", res_legacy["metrics"]))
    print(format_summary("regime-weighted direction", res_now["metrics"]))
    for sym, m in res_now["per_symbol"].items():
        print(format_summary(f"  {sym}", m))

    samples = res_now["samples"]
    _print_table("Confidence vs outcome (all directional bars, net of costs)",
                 calibration_table([s["confidence"] for s in samples], [s["win"] for s in samples]))
    print(f"  ECE = {expected_calibration_error([s['confidence'] for s in samples], [s['win'] for s in samples]):.3f}")

    print("\nPer-signal edge (mean forward bps when following the signal):")
    for k, v in signal_attribution(samples).items():
        print(f"  {k:<15} n={v['n']:<6} mean={v['mean_bps']:+.2f}bps hit={v['hit_rate']:.1%}")

    if not args.tune:
        return 0

    print("\n== Walk-forward tuning ==")
    out = walk_forward(datasets, config, DEFAULT_GRID, folds=args.folds, holdout_frac=args.holdout,
                       min_trades=args.min_trades, max_evals=args.max_evals)
    for f in out["folds"]:
        if f.get("params") is None:
            print(f"  fold {f['fold']}: no candidate reached the minimum trade count")
            continue
        print(f"  fold {f['fold']}: params={f['params']}")
        print("   ", format_summary("test tuned", f["tuned"]))
        print("   ", format_summary("test baseline", f["baseline"]))
    wf = out["walk_forward_oos"]
    print(format_summary("walk-forward OOS tuned", wf["tuned"]))
    print(format_summary("walk-forward OOS baseline", wf["baseline"]))

    if out.get("holdout"):
        h = out["holdout"]
        print(f"\n== Hold-out (never used for tuning) == best params: {out['best_params']}")
        print(format_summary("hold-out tuned", h["tuned"]))
        print(format_summary("hold-out baseline", h["baseline"]))
        cal = out["calibration"]
        _print_table(f"Hold-out calibration, raw (ECE {cal['ece_raw']:.3f})", cal["table_raw"])
        _print_table(f"Hold-out calibration, isotonic (ECE {cal['ece_calibrated']:.3f})", cal["table_calibrated"])
        print(f"\nRecommendation: {'ADOPT' if out['recommend'] else 'KEEP BASELINE'} "
              "(tuned must beat baseline on hold-out expectancy AND Sharpe)")
        if args.out and out["recommend"]:
            tuned = out["tuned_config"]
            tuned["model"]["calibration"] = cal["knots"]
            with open(args.out, "w") as fh:
                json.dump(tuned, fh, indent=2)
            print(f"Candidate config written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
