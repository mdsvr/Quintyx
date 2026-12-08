"""
metrics.py  —  Performance statistics
=====================================
Pure numpy; no market data or pandas needed.

  hit_rate     share of trades with a positive net return
  expectancy   mean net return per trade (fraction of price, and in R)
  sharpe       annualised, from per-bar portfolio returns
  max_drawdown worst peak-to-trough fall of the equity curve (negative number)
  exposure     share of bars spent in a position
"""

import numpy as np


def max_drawdown(bar_returns) -> float:
    r = np.asarray(bar_returns, dtype=float)
    if r.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float(np.min(equity / peak - 1.0))


def sharpe(bar_returns, bars_per_year: float) -> float:
    r = np.asarray(bar_returns, dtype=float)
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(r.mean() / sd * np.sqrt(bars_per_year))


def summarize(trades: list, bar_returns, bars_per_year: float, n_bars: int = None) -> dict:
    """
    Args:
        trades      : list of dicts with 'net_return' (fraction of price, after costs),
                      'r_multiple' and 'bars_held'
        bar_returns : per-bar portfolio returns (fractions of equity)
        n_bars      : bars evaluated (for exposure); defaults to len(bar_returns)
    """
    r = np.asarray(bar_returns, dtype=float)
    n_bars = n_bars if n_bars is not None else r.size
    n = len(trades)
    if n == 0:
        return {"trades": 0, "hit_rate": 0.0, "expectancy_pct": 0.0, "expectancy_r": 0.0,
                "sharpe": sharpe(r, bars_per_year), "max_drawdown": max_drawdown(r),
                "total_return": float(np.prod(1.0 + r) - 1.0) if r.size else 0.0,
                "exposure": 0.0}
    net = np.array([t["net_return"] for t in trades], dtype=float)
    rmult = np.array([t["r_multiple"] for t in trades], dtype=float)
    held = sum(t["bars_held"] for t in trades)
    return {
        "trades": n,
        "hit_rate": float((net > 0).mean()),
        "expectancy_pct": float(net.mean() * 100.0),
        "expectancy_r": float(rmult.mean()),
        "sharpe": sharpe(r, bars_per_year),
        "max_drawdown": max_drawdown(r),
        "total_return": float(np.prod(1.0 + r) - 1.0),
        "exposure": float(held / n_bars) if n_bars else 0.0,
    }


def format_summary(name: str, m: dict) -> str:
    return (f"{name:<28} trades={m['trades']:<4} hit={m['hit_rate']:.1%} "
            f"E={m['expectancy_r']:+.3f}R ({m['expectancy_pct']:+.3f}%) "
            f"sharpe={m['sharpe']:+.2f} maxDD={m['max_drawdown']:.1%} "
            f"ret={m['total_return']:+.1%} exposure={m['exposure']:.1%}")
