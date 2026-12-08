"""
model_config.py  —  Tunable model constants
============================================
Every number that shapes a trading decision (signal weights, confidence
factors, regime thresholds, risk multiples, costs) lives here as a default and
can be overridden from the "model" section of config.json.

The defaults reproduce the hand-set constants the engine shipped with, so an
empty "model" section behaves exactly like the original system (except that
direction is now regime-weighted — see "direction_mode").

Used by: decision.py, fusion_engine/*, backtest/*
"""

import copy
import json
import os

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

SIGNAL_KEYS = ("trend", "momentum", "mean_reversion", "volume", "stoch_rsi")

DEFAULT_MODEL = {
    # "weighted": sign of the regime-weighted signal sum (same sum as confidence).
    # "legacy_sum": the original unweighted sum(signals) — kept for baselines.
    "direction_mode": "weighted",
    "weights": {
        "trending":       {"trend": 0.40, "momentum": 0.25, "mean_reversion": 0.10, "volume": 0.15, "stoch_rsi": 0.10},
        "mean_reverting": {"trend": 0.15, "momentum": 0.20, "mean_reversion": 0.35, "volume": 0.15, "stoch_rsi": 0.15},
        "volatile":       {"trend": 0.10, "momentum": 0.15, "mean_reversion": 0.35, "volume": 0.25, "stoch_rsi": 0.15},
        "random":         {"trend": 0.20, "momentum": 0.20, "mean_reversion": 0.20, "volume": 0.20, "stoch_rsi": 0.20},
    },
    "signals": {
        # "binary": ±1 only on perfect EMA alignment. "graded": scaled by EMA50/EMA200 gap.
        "trend_mode": "binary",
        "trend_gap_scale": 0.01,       # graded: gap (as fraction of EMA200) that earns full ±1
        "stoch_upper": 0.8,
        "stoch_lower": 0.2,
    },
    "confidence": {
        "regime_factor": {"trending": 1.10, "mean_reverting": 1.05, "volatile": 0.60, "random": 0.72},
        "default_regime_factor": 0.72,
        "vol_extreme_pct": 0.95, "vol_extreme_factor": 0.65,
        "vol_high_pct": 0.80,    "vol_high_factor": 0.85,
        "vol_dead_pct": 0.05,    "vol_dead_factor": 0.75,
        "alignment_bonus": 1.08,
        "dispersion_scale": 0.5,
        "dispersion_max_penalty": 0.8,
        "scale": 1.5,
        "sigmoid_k": 6.0,
        "sigmoid_mid": 0.5,
    },
    "regime": {
        "hurst_trending": 0.55,
        "hurst_mean_reverting": 0.45,
        "volatile_atr_mult": 2.0,
        "volatile_atr_window": 50,
    },
    # Isotonic map from raw confidence to realised win rate. Empty = identity.
    "calibration": {"x": [], "y": []},
    "mtf": {
        "enabled": False,              # block trades against the higher-timeframe trend
        "rule": "1h",                  # pandas resample rule for the higher timeframe
        "ema_fast": 10,
        "ema_slow": 30,
    },
    "sizing": {
        "mode": "fixed",               # "fixed" | "atr" (scale down when ATR% exceeds ref)
        "ref_atr_pct": 0.5,            # ATR as % of price at which the full allocation is used
        "min_scale": 0.25,
    },
    "backtest": {
        "fee_bps": 2.0,                # per side, on notional
        "slippage_bps": 3.0,           # per side, against the trader
        "max_hold_bars": 40,
        "window_bars": 200,            # indicator rows visible to each decision
        "atr_window": 200,             # ATR percentile look-back (bars)
        "attribution_horizon_bars": 10,  # forward horizon for per-signal attribution
        "bars_per_year": 6552,         # 26 x 15m bars x 252 days (override per interval)
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str = None) -> dict:
    """Load config.json and fill the "model" section with defaults."""
    with open(path or _CONFIG_PATH, "r") as f:
        raw = json.load(f)
    return with_defaults(raw)


def with_defaults(raw: dict) -> dict:
    """Return a copy of a raw config dict whose "model" section is complete."""
    cfg = copy.deepcopy(raw)
    cfg["model"] = _merge(DEFAULT_MODEL, raw.get("model", {}))
    return cfg


def model_cfg(cfg: dict = None) -> dict:
    """Extract a complete model section from a full config (or defaults if None)."""
    if cfg is None:
        return copy.deepcopy(DEFAULT_MODEL)
    return _merge(DEFAULT_MODEL, cfg.get("model", {}))


def set_path(cfg: dict, dotted: str, value) -> None:
    """Set cfg['a']['b'] from 'a.b' (used by the tuner)."""
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
