"""
decision.py  —  The pure decision step
=======================================
Everything between "indicators are computed" and "a trade proposal exists":
regime → signals → confidence → direction → stop/target → Guardian.

main.py and the backtester both call decide(), so the backtest replays exactly
the logic that runs live. It does no I/O (no LLM, no orders, no network).

Inputs must be causal: the last row of `df` is the bar being decided on, and
nothing after it may be visible.
"""

import pandas as pd

from fusion_engine.confidence import apply_calibration, compute_confidence, weighted_direction
from fusion_engine.regime import classify_regime
from fusion_engine.strategy_engine import generate_signals
from guardian import run_guardian_checks
from model_config import model_cfg


def atr_percentile(df: pd.DataFrame, window: int = None) -> float:
    """Rank of the latest ATR within the last `window` rows (all rows if None)."""
    atr = df['atr'] if window is None else df['atr'].iloc[-window:]
    return float(atr.rank(pct=True).iloc[-1])


def htf_trend_series(close: pd.Series, rule: str, ema_fast: int, ema_slow: int) -> pd.Series:
    """
    Higher-timeframe trend (+1 / -1 / 0) indexed by the time each higher bar
    COMPLETES, so reindexing it onto base bars with forward-fill never leaks a
    bar that is still forming.
    """
    htf = close.resample(rule, label="left", closed="left").last().dropna()
    fast = htf.ewm(span=ema_fast, adjust=False).mean()
    slow = htf.ewm(span=ema_slow, adjust=False).mean()
    trend = (fast > slow).astype(int) - (fast < slow).astype(int)
    # Warm-up rows have no meaningful slow EMA yet
    trend.iloc[:ema_slow] = 0
    trend.index = trend.index + pd.tseries.frequencies.to_offset(rule)
    return trend


def current_htf_trend(close: pd.Series, mtf: dict) -> int:
    """Latest completed higher-timeframe trend as of the final base bar of `close`."""
    if len(close) < 3:
        return 0
    base = close.index.to_series().diff().median()
    series = htf_trend_series(close, mtf["rule"], mtf["ema_fast"], mtf["ema_slow"])
    known = series[series.index <= close.index[-1] + base]
    return int(known.iloc[-1]) if len(known) else 0


def size_allocation(base_alloc: float, atr_val: float, entry: float, sizing: dict) -> float:
    """Volatility-scaled allocation: shrink when ATR% of price exceeds the reference."""
    if sizing["mode"] != "atr" or entry <= 0 or atr_val <= 0:
        return base_alloc
    atr_pct = atr_val / entry * 100.0
    scale = max(sizing["min_scale"], min(1.0, sizing["ref_atr_pct"] / atr_pct))
    return round(base_alloc * scale, 4)


def decide(df: pd.DataFrame, config: dict, htf_trend: int = None, atr_window: int = None) -> dict:
    """
    Run the full decision on the latest row of an indicator-enriched DataFrame.

    Args:
        df         : output of compute_features(); last row = current bar
        config     : full config (risk / guardian / model sections)
        htf_trend  : +1/-1/0 higher-timeframe trend, or None to skip the filter
        atr_window : rows used for the ATR percentile (None = whole df, as live)

    Returns a dict with regime, hurst, signals, raw/calibrated confidence,
    direction_score, atr_percentile, action (after Guardian), allocation,
    entry_price, stop_loss, target, stop_dist, target_dist, atr,
    guardian_status, guardian_reason.
    """
    mcfg = model_cfg(config)
    risk, guard = config["risk"], config["guardian"]

    regime, hurst = classify_regime(df, config)
    signals = generate_signals(df, regime, config)
    atr_pct = atr_percentile(df, atr_window)
    raw_conf = compute_confidence(signals, regime, atr_pct, config)
    # Calibration is for reporting only. Trading is gated on RAW confidence, the
    # scale guardian.confidence_threshold was tuned on, so adding calibration
    # knots can never change which trades are taken.
    confidence = apply_calibration(raw_conf, config)
    direction_score = weighted_direction(signals, regime, config)

    last = df.iloc[-1]
    entry_price = float(last['close'])
    atr_val = float(last['atr'])
    stop_dist = risk["stop_loss_atr_multiplier"] * atr_val
    target_dist = risk["target_atr_multiplier"] * atr_val

    action, allocation = "HOLD", 0.0
    if raw_conf >= guard["confidence_threshold"]:
        action = "BUY" if direction_score > 0 else "SELL" if direction_score < 0 else "HOLD"
        if action != "HOLD":
            allocation = size_allocation(risk["allocation_pct"], atr_val, entry_price, mcfg["sizing"])

    # Multi-timeframe filter: never trade against the higher-timeframe trend
    if mcfg["mtf"]["enabled"] and htf_trend is not None and action != "HOLD":
        if (action == "BUY" and htf_trend < 0) or (action == "SELL" and htf_trend > 0):
            action, allocation = "HOLD", 0.0

    if action == "BUY":
        stop_loss, target = entry_price - stop_dist, entry_price + target_dist
    elif action == "SELL":
        stop_loss, target = entry_price + stop_dist, entry_price - target_dist
    else:
        stop_loss = target = entry_price

    status, reason, safe_alloc = run_guardian_checks(
        action=action, confidence=raw_conf, atr_percentile=atr_pct,
        allocation=allocation, entry_price=entry_price, stop_loss=stop_loss,
        atr_val=atr_val, target=target, risk_rules=risk, guardian_rules=guard,
    )
    if status == "REJECTED":
        action, allocation = "HOLD", 0.0
    else:
        allocation = safe_alloc

    return {
        "regime": regime, "hurst": hurst, "signals": signals,
        "raw_confidence": raw_conf, "confidence": confidence,
        "direction_score": direction_score, "atr_percentile": atr_pct,
        "action": action, "allocation": allocation,
        "entry_price": entry_price, "stop_loss": stop_loss, "target": target,
        "stop_dist": stop_dist, "target_dist": target_dist, "atr": atr_val,
        "guardian_status": status, "guardian_reason": reason,
    }
