"""
confidence.py  —  Trade Conviction Scorer
==========================================
Answers the question: "How SURE is the AI about this trade?"

The output is a number from 0.0 to 1.0 (shown as 0% to 100%).

  Below 0.55 (55%) → Agent says HOLD (not confident enough to act)
  Above 0.55 (55%) → Agent can consider BUY or SELL

SIGNAL WEIGHTS BY REGIME (defaults, overridable in config.json → model.weights):
  ┌───────────────┬────────┬──────────┬─────────────┬────────┬───────────┐
  │ Regime        │ Trend  │ Momentum │ Mean Rev    │ Volume │ Stoch RSI │
  ├───────────────┼────────┼──────────┼─────────────┼────────┼───────────┤
  │ trending      │ 0.40   │ 0.25     │ 0.10        │ 0.15   │ 0.10      │
  │ mean_reverting│ 0.15   │ 0.20     │ 0.35        │ 0.15   │ 0.15      │
  │ volatile      │ 0.10   │ 0.15     │ 0.35        │ 0.25   │ 0.15      │
  │ random        │ 0.20   │ 0.20     │ 0.20        │ 0.20   │ 0.20      │
  └───────────────┴────────┴──────────┴─────────────┴────────┴───────────┘

HOW IT WORKS — 8 factors combined:
  1. Weighted Signal Strength  — Regime-appropriate signal consensus
  2. Signal Magnitude          — How strong are the signals (not just direction)?
  3. Directional Consensus     — Are all signals pointing the same way?
  4. Dispersion Penalty        — Punish contradictory signals (weighted by regime)
  5. Regime Factor             — Trending gets boost; volatile/random get cuts
  6. Volatility Adjustment     — Extreme volatility penalised
  7. Trend Alignment Bonus     — Bonus when regime and trend signal align
  8. Sigmoid Clamp (scaled)    — scaling for full dynamic range

Direction is taken from the SAME weighted sum (see weighted_direction), so the
side of the trade and the conviction in it can never disagree.

Every constant comes from model_config (config.json → "model"); the module
level REGIME_WEIGHTS / DEFAULT_WEIGHTS are kept for backwards compatibility.
"""

import math

from model_config import DEFAULT_MODEL, SIGNAL_KEYS, model_cfg as _model_cfg

# Backwards-compatible views of the default weights
REGIME_WEIGHTS = DEFAULT_MODEL["weights"]
DEFAULT_WEIGHTS = {k: 0.20 for k in SIGNAL_KEYS}


def _weights_for(regime: str, mcfg: dict) -> dict:
    return mcfg["weights"].get(regime, DEFAULT_WEIGHTS)


def weighted_direction(signals: dict, regime: str, cfg: dict = None) -> float:
    """
    Signed regime-weighted signal sum — the quantity that drives confidence.

    > 0 means BUY, < 0 means SELL. With model.direction_mode == "legacy_sum" it
    falls back to the original unweighted sum so old behaviour can be replayed.
    """
    mcfg = _model_cfg(cfg)
    if not signals:
        return 0.0
    if mcfg["direction_mode"] == "legacy_sum":
        return float(sum(signals.values()))
    weights = _weights_for(regime, mcfg)
    return float(sum(signals.get(k, 0) * w for k, w in weights.items()))


def compute_confidence(signals: dict, regime: str, atr_percentile: float, cfg: dict = None) -> float:
    """
    Calculates a regime-weighted conviction score (0.0–1.0) for the proposed trade.

    Args:
        signals        (dict):  5 technical signals from strategy_engine.py
        regime         (str):   "trending" | "mean_reverting" | "volatile" | "random"
        atr_percentile (float): 0–1 where current volatility sits vs recent history
        cfg            (dict):  Optional full config (uses its "model" section)

    Returns:
        float: Confidence score rounded to 3 decimal places, range 0.0–1.0.
    """
    # ── Early exit if no signals at all ──────────────────────────────────────
    if not signals or not any(signals.values()):
        return 0.0

    mcfg = _model_cfg(cfg)
    c = mcfg["confidence"]
    weights = _weights_for(regime, mcfg)

    # ── Factor 1: Regime-Weighted Signal Strength ─────────────────────────────
    weighted_vals = [signals.get(key, 0) * weight for key, weight in weights.items()]
    weighted_sum = sum(weighted_vals)

    # ── Factor 2: Signal Magnitude ────────────────────────────────────────────
    max_possible = sum(abs(w) for w in weights.values())
    abs_weighted = sum(abs(v) for v in weighted_vals)
    signal_magnitude = abs_weighted / (max_possible + 1e-9)

    # ── Factor 3: Directional Consensus ──────────────────────────────────────
    consensus = abs(weighted_sum) / (abs_weighted + 1e-9)

    # ── Factor 4: Dispersion Penalty ─────────────────────────────────────────
    # Variance of the signals around their regime-weighted mean, so it agrees
    # with the weighted consensus instead of treating every signal equally.
    total_w = sum(weights.values()) or 1.0
    mean_val = sum(signals.get(k, 0) * w for k, w in weights.items()) / total_w
    variance = sum(w * (signals.get(k, 0) - mean_val) ** 2 for k, w in weights.items()) / total_w
    dispersion_penalty = 1 - min(variance * c["dispersion_scale"], c["dispersion_max_penalty"])

    # ── Factor 5: Regime Multiplier ───────────────────────────────────────────
    regime_factor = c["regime_factor"].get(regime, c["default_regime_factor"])

    # ── Factor 6: Volatility Adjustment ──────────────────────────────────────
    if atr_percentile > c["vol_extreme_pct"]:
        vol_factor = c["vol_extreme_factor"]
    elif atr_percentile > c["vol_high_pct"]:
        vol_factor = c["vol_high_factor"]
    elif atr_percentile < c["vol_dead_pct"]:
        vol_factor = c["vol_dead_factor"]
    else:
        vol_factor = 1.0

    # ── Factor 7: Trend Alignment Bonus ──────────────────────────────────────
    if regime == "trending" and signals.get("trend", 0) != 0:
        alignment_bonus = c["alignment_bonus"]
    else:
        alignment_bonus = 1.0

    # ── Factor 8: Raw Composite Score ─────────────────────────────────────────
    raw_conf = (
        consensus * signal_magnitude * dispersion_penalty
        * regime_factor * vol_factor * alignment_bonus
    ) * c["scale"]

    # ── Sigmoid Stabilization ────────────────────────────────────────────────
    stabilized = 1 / (1 + math.exp(-c["sigmoid_k"] * (raw_conf - c["sigmoid_mid"])))

    return round(min(stabilized, 1.0), 3)


def apply_calibration(confidence: float, cfg: dict = None) -> float:
    """
    Map raw confidence to a calibrated win probability using the isotonic knots
    stored in model.calibration (piecewise-linear). Identity when no knots exist.
    """
    cal = _model_cfg(cfg)["calibration"]
    xs, ys = cal.get("x") or [], cal.get("y") or []
    if not xs or len(xs) != len(ys):
        return confidence
    if confidence <= xs[0]:
        return round(float(ys[0]), 3)
    if confidence >= xs[-1]:
        return round(float(ys[-1]), 3)
    for i in range(1, len(xs)):
        if confidence <= xs[i]:
            span = xs[i] - xs[i - 1]
            t = (confidence - xs[i - 1]) / span if span else 0.0
            return round(float(ys[i - 1] + t * (ys[i] - ys[i - 1])), 3)
    return confidence
