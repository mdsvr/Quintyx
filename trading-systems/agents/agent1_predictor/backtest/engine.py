"""
engine.py  —  Bar-by-bar backtester
===================================
Replays historical candles through decision.decide() — the same function
main.py runs live — one bar at a time.

No-lookahead rules:
  * The decision at bar i sees only rows <= i (indicators are causal and are
    sliced to a fixed window).
  * The order is filled at the OPEN of bar i+1, never at the close that
    produced the signal.
  * Trades are force-closed at the segment's last bar (end-1), so a train or
    tuning segment never scores outcomes with prices from the test/hold-out
    that follows it.
  * Stops/targets are checked against bar highs/lows from the fill bar on; if
    a bar touches both, the stop is assumed to hit first (pessimistic).
  * Higher-timeframe trend only uses higher bars that had completed by bar i.
  * check_no_lookahead() proves features at bar i are identical when computed
    on data truncated at i.

Costs: fee_bps per side on notional, slippage_bps per side against the trader
(also applied to stop exits; target exits are limit fills at the target).
One position at a time. Every bar with a direction also records a hypothetical
trade outcome (`samples`) so confidence can be calibrated on more than the few
bars that cleared the threshold.
"""

import numpy as np
import pandas as pd

from backtest.metrics import summarize
from decision import decide, htf_trend_series
from indicator_engine.feature_engine import compute_features
from model_config import model_cfg, with_defaults

MIN_WINDOW_ROWS = 60   # Hurst + ATR percentile need some history


class PreparedData:
    """Raw candles plus their causal indicator features."""

    def __init__(self, raw: pd.DataFrame):
        self.raw = raw
        self.df = compute_features(raw)
        self._htf = {}

    def htf_array(self, mtf: dict) -> np.ndarray:
        """Higher-timeframe trend aligned to each enriched bar's close time."""
        key = (mtf["rule"], mtf["ema_fast"], mtf["ema_slow"])
        if key not in self._htf:
            series = htf_trend_series(self.raw["close"], *key)
            base = self.raw.index.to_series().diff().median()
            close_times = self.df.index + base
            aligned = series.reindex(series.index.union(close_times)).ffill().reindex(close_times)
            self._htf[key] = aligned.fillna(0).to_numpy(dtype=int)
        return self._htf[key]


def check_no_lookahead(raw: pd.DataFrame, probes: int = 5, tol: float = 1e-9) -> bool:
    """
    Recompute features on data truncated at several bars and require the last
    row to match the full-data features. Raises AssertionError on a leak.
    """
    full = compute_features(raw)
    cols = [c for c in ("ema_50", "ema_200", "rsi", "macd", "macd_signal", "bb_upper",
                        "bb_lower", "atr", "obv_slope", "stoch_rsi") if c in full.columns]
    positions = np.linspace(len(full) // 2, len(full) - 1, probes).astype(int)
    for p in positions:
        ts = full.index[p]
        part = compute_features(raw.loc[:ts])
        a, b = part.iloc[-1][cols].astype(float), full.iloc[p][cols].astype(float)
        diff = (a - b).abs().max()
        assert diff <= tol, f"lookahead: features at {ts} differ by {diff}"
    return True


def simulate_trade(o, h, l, c, i, direction, stop_dist, target_dist, bt, limit=None):
    """
    Fill at open[i+1] and walk forward. Returns a trade dict or None.

    `limit` is the last bar index the trade may use (the segment's final bar);
    an open trade is closed there, so no outcome ever depends on bars beyond
    the segment it was opened in.
    """
    n = len(c) if limit is None else min(len(c), limit + 1)
    j = i + 1
    if j >= n or direction == 0 or stop_dist <= 0:
        return None
    slip, fee = bt["slippage_bps"] / 1e4, bt["fee_bps"] / 1e4
    fill = o[j] * (1 + direction * slip)
    stop = fill - direction * stop_dist
    target = fill + direction * target_dist
    last = min(n - 1, j + int(bt["max_hold_bars"]) - 1)

    exit_idx, exit_price, reason = last, c[last] * (1 - direction * slip), "time"
    for k in range(j, last + 1):
        hit_stop = l[k] <= stop if direction > 0 else h[k] >= stop
        hit_tgt = h[k] >= target if direction > 0 else l[k] <= target
        if hit_stop:
            # A gap through the stop fills at the open, not the stop
            raw_px = min(stop, o[k]) if direction > 0 else max(stop, o[k])
            exit_idx, exit_price, reason = k, raw_px * (1 - direction * slip), "stop"
            break
        if hit_tgt:
            exit_idx, exit_price, reason = k, target, "target"
            break

    gross = direction * (exit_price - fill) / fill
    net = gross - 2 * fee
    return {
        "entry_idx": j, "exit_idx": exit_idx, "direction": direction, "fill": fill,
        "exit_price": exit_price, "reason": reason,
        "net_return": net, "r_multiple": net * fill / stop_dist,
        "bars_held": exit_idx - j + 1,
    }


def run_backtest(data: PreparedData, config: dict, start: int = 0, end: int = None) -> dict:
    """
    Backtest bars [start, end) of data.df. Decisions near `start` may look back
    before it (that is history, not future). Returns trades, bar_returns,
    samples, metrics.
    """
    config = with_defaults(config)
    mcfg = model_cfg(config)
    bt = mcfg["backtest"]
    df = data.df
    end = len(df) if end is None else min(end, len(df))
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    htf = data.htf_array(mcfg["mtf"]) if mcfg["mtf"]["enabled"] else None
    win, horizon = int(bt["window_bars"]), int(bt["attribution_horizon_bars"])

    bar_returns = np.zeros(max(end - start, 0))
    trades, samples = [], []
    busy_until = -1

    for i in range(max(start, MIN_WINDOW_ROWS), end - 1):
        window = df.iloc[max(0, i + 1 - win): i + 1]
        d = decide(window, config, htf_trend=None if htf is None else int(htf[i]),
                   atr_window=int(bt["atr_window"]))

        # Hypothetical outcome of following the model's direction, gated or not
        sign = 1 if d["direction_score"] > 0 else -1 if d["direction_score"] < 0 else 0
        if sign and d["raw_confidence"] > 0:
            sim = simulate_trade(o, h, l, c, i, sign, d["stop_dist"], d["target_dist"], bt, limit=end - 1)
            if sim is not None:
                fwd = min(i + 1 + horizon, end - 1)
                samples.append({
                    "idx": i, "confidence": d["raw_confidence"], "win": int(sim["net_return"] > 0),
                    "net_return": sim["net_return"], "regime": d["regime"],
                    "signals": d["signals"], "fwd_return": (c[fwd] - o[i + 1]) / o[i + 1],
                })

        if i <= busy_until or d["action"] == "HOLD":
            continue
        action_dir = 1 if d["action"] == "BUY" else -1
        t = simulate_trade(o, h, l, c, i, action_dir, d["stop_dist"], d["target_dist"], bt, limit=end - 1)
        if t is None:
            continue
        t.update(confidence=d["confidence"], allocation=d["allocation"], regime=d["regime"])
        trades.append(t)
        busy_until = t["exit_idx"]

        # Mark-to-market the position bar by bar (portfolio fraction)
        frac, fee = d["allocation"] / 100.0, bt["fee_bps"] / 1e4
        prev = t["fill"]
        for k in range(t["entry_idx"], t["exit_idx"] + 1):
            px = t["exit_price"] if k == t["exit_idx"] else c[k]
            if start <= k < end:
                bar_returns[k - start] += frac * t["direction"] * (px - prev) / prev
            prev = px
        for k in (t["entry_idx"], t["exit_idx"]):
            if start <= k < end:
                bar_returns[k - start] -= frac * fee
        # Report returns on the portfolio, not the position
        t["portfolio_return"] = frac * t["net_return"]

    metrics = summarize(trades, bar_returns, bt["bars_per_year"], n_bars=max(end - start, 0))
    return {"trades": trades, "samples": samples, "bar_returns": bar_returns, "metrics": metrics}


def signal_attribution(samples: list) -> dict:
    """
    Per-signal edge: mean forward return (bps) when following that signal's
    sign, and hit rate, over bars where the signal was non-zero.
    """
    out = {}
    keys = sorted({k for s in samples for k in s["signals"]})
    for k in keys:
        pairs = [(np.sign(s["signals"][k]), s["fwd_return"]) for s in samples if s["signals"].get(k)]
        if not pairs:
            out[k] = {"n": 0, "mean_bps": 0.0, "hit_rate": 0.0}
            continue
        signed = np.array([sg * r for sg, r in pairs])
        out[k] = {"n": len(pairs), "mean_bps": float(signed.mean() * 1e4),
                  "hit_rate": float((signed > 0).mean())}
    return out
