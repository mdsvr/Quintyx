"""
test_backtest.py  —  Tests for metrics, calibration, direction logic and the backtester
=======================================================================================
No network, no API keys. Run: python -m pytest test_backtest.py -v
"""
import copy
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest.calibration import calibration_table, expected_calibration_error, fit_isotonic
from backtest.engine import PreparedData, check_no_lookahead, run_backtest, simulate_trade
from backtest.metrics import max_drawdown, sharpe, summarize
from decision import decide, htf_trend_series, size_allocation
from fusion_engine.confidence import apply_calibration, compute_confidence, weighted_direction
from fusion_engine.strategy_engine import generate_signals
from model_config import load_config, model_cfg, set_path


def make_candles(rows=700, seed=11, drift=0.3):
    idx = pd.date_range("2026-01-01 09:00", periods=rows, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 1000 + np.cumsum(rng.normal(drift, 4, rows))
    return pd.DataFrame({
        "open": close + rng.normal(0, 1, rows),
        "high": close + np.abs(rng.normal(3, 1, rows)),
        "low": close - np.abs(rng.normal(3, 1, rows)),
        "close": close,
        "volume": rng.integers(1000, 5000, rows).astype(float),
    }, index=idx)


# ── Metrics ──────────────────────────────────────────────────────────────────

def test_max_drawdown_known_curve():
    # +10% then -20% then +5%: peak 1.1, trough 0.88 -> -20%
    assert abs(max_drawdown([0.10, -0.20, 0.05]) - (-0.20)) < 1e-9


def test_sharpe_zero_for_flat_returns_and_positive_for_edge():
    assert sharpe([0.0] * 10, 252) == 0.0
    assert sharpe([0.01, 0.02, 0.015, 0.012], 252) > 0


def test_summarize_hit_rate_expectancy_and_exposure():
    trades = [
        {"net_return": 0.02, "r_multiple": 2.0, "bars_held": 5},
        {"net_return": -0.01, "r_multiple": -1.0, "bars_held": 5},
    ]
    m = summarize(trades, np.zeros(100), 252, n_bars=100)
    assert m["trades"] == 2 and m["hit_rate"] == 0.5
    assert abs(m["expectancy_r"] - 0.5) < 1e-9
    assert abs(m["exposure"] - 0.10) < 1e-9


def test_summarize_no_trades_is_safe():
    assert summarize([], np.zeros(5), 252)["trades"] == 0


# ── Calibration ──────────────────────────────────────────────────────────────

def test_isotonic_is_monotone_and_fixes_inverted_data():
    conf = np.linspace(0.1, 0.9, 200)
    outcome = (conf < 0.5).astype(float)          # higher confidence -> LOWER win rate
    knots = fit_isotonic(conf, outcome)
    assert all(b >= a - 1e-12 for a, b in zip(knots["y"], knots["y"][1:]))
    # PAV pools the inverted relationship into one flat block at the base rate
    assert max(knots["y"]) - min(knots["y"]) < 1e-9


def test_isotonic_recovers_increasing_relationship():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 5000)
    outcome = (rng.uniform(0, 1, 5000) < conf).astype(float)
    knots = fit_isotonic(conf, outcome)
    cfg = {"model": {"calibration": knots}}
    assert abs(apply_calibration(0.8, cfg) - 0.8) < 0.1
    assert abs(apply_calibration(0.2, cfg) - 0.2) < 0.1


def test_calibration_table_and_ece():
    conf, outcome = [0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0]
    rows = calibration_table(conf, outcome, bins=10)
    assert sum(r["count"] for r in rows) == 4
    assert abs(expected_calibration_error(conf, outcome) - 0.1) < 1e-9


def test_apply_calibration_identity_without_knots():
    assert apply_calibration(0.63, None) == 0.63


# ── Direction logic ──────────────────────────────────────────────────────────

SPLIT = {"trend": 1, "momentum": 0.0, "mean_reversion": -1, "volume": 0, "stoch_rsi": -1}


def test_direction_uses_regime_weights():
    # Unweighted sum says SELL (-1). In a trending regime trend (0.40) outweighs
    # mean_reversion + stoch_rsi (0.10 + 0.10), so weighted direction is BUY.
    assert sum(SPLIT.values()) < 0
    assert weighted_direction(SPLIT, "trending") > 0
    # In a mean-reverting regime the contrarian signals dominate: SELL
    assert weighted_direction(SPLIT, "mean_reverting") < 0


def test_legacy_direction_mode_reproduces_unweighted_sum():
    cfg = {"model": {"direction_mode": "legacy_sum"}}
    assert weighted_direction(SPLIT, "trending", cfg) == sum(SPLIT.values())


def test_confidence_constants_come_from_config():
    sig = {"trend": 1, "momentum": 1.0, "mean_reversion": 1, "volume": 1, "stoch_rsi": 1}
    base = compute_confidence(sig, "random", 0.5)
    cfg = {"model": {"confidence": {"regime_factor": {"random": 0.3}}}}
    assert compute_confidence(sig, "random", 0.5, cfg) < base


# ── Signals ──────────────────────────────────────────────────────────────────

def _row(**kw):
    base = dict(close=110.0, ema_50=105.0, ema_200=100.0, rsi=50.0, macd=0.0, macd_signal=0.0,
                bb_upper=120.0, bb_lower=90.0, obv_slope=0.0, stoch_rsi=0.5)
    base.update(kw)
    return pd.DataFrame([base])


def test_graded_trend_scales_with_ema_gap():
    cfg = {"model": {"signals": {"trend_mode": "graded", "trend_gap_scale": 0.10}}}
    weak = generate_signals(_row(ema_50=101.0), cfg=cfg)["trend"]
    strong = generate_signals(_row(ema_50=108.0), cfg=cfg)["trend"]
    assert 0 < weak < strong <= 1
    assert generate_signals(_row())["trend"] == 1          # binary default unchanged


def test_nan_inputs_yield_neutral_signals():
    sig = generate_signals(_row(bb_upper=np.nan, obv_slope=np.nan, stoch_rsi=np.nan))
    assert sig["mean_reversion"] == 0 and sig["volume"] == 0 and sig["stoch_rsi"] == 0


# ── simulate_trade: fills, costs, stop/target ordering ───────────────────────

BT = {"fee_bps": 0.0, "slippage_bps": 0.0, "max_hold_bars": 10}


def _arrays(o, h, l, c):
    return [np.array(x, dtype=float) for x in (o, h, l, c)]


def test_entry_fills_at_next_bar_open_not_signal_close():
    o, h, l, c = _arrays([100, 105, 105, 105], [100, 106, 120, 106], [100, 104, 104, 104], [100, 105, 105, 105])
    t = simulate_trade(o, h, l, c, 0, 1, stop_dist=5, target_dist=10, bt=BT)
    assert t["fill"] == 105 and t["entry_idx"] == 1


def test_target_hit_long_and_short():
    o, h, l, c = _arrays([100, 100, 100], [100, 111, 100], [100, 99, 100], [100, 100, 100])
    assert simulate_trade(o, h, l, c, 0, 1, 5, 10, BT)["reason"] == "target"
    o, h, l, c = _arrays([100, 100, 100], [100, 101, 100], [100, 89, 100], [100, 100, 100])
    assert simulate_trade(o, h, l, c, 0, -1, 5, 10, BT)["reason"] == "target"


def test_stop_wins_when_bar_touches_both():
    o, h, l, c = _arrays([100, 100, 100], [100, 120, 100], [100, 90, 100], [100, 100, 100])
    t = simulate_trade(o, h, l, c, 0, 1, 5, 10, BT)
    assert t["reason"] == "stop" and t["net_return"] < 0


def test_costs_reduce_net_return():
    o, h, l, c = _arrays([100, 100, 100], [100, 111, 100], [100, 99, 100], [100, 100, 100])
    free = simulate_trade(o, h, l, c, 0, 1, 5, 10, BT)
    paid = simulate_trade(o, h, l, c, 0, 1, 5, 10, {**BT, "fee_bps": 5.0, "slippage_bps": 5.0})
    assert paid["net_return"] < free["net_return"]


def test_no_trade_without_a_next_bar():
    o, h, l, c = _arrays([100, 100], [100, 100], [100, 100], [100, 100])
    assert simulate_trade(o, h, l, c, 1, 1, 5, 10, BT) is None


# ── Engine end to end ────────────────────────────────────────────────────────

def test_features_have_no_lookahead():
    assert check_no_lookahead(make_candles(), probes=3)


def test_decide_returns_consistent_proposal():
    data = PreparedData(make_candles())
    d = decide(data.df.iloc[-200:], load_config())
    assert d["action"] in ("BUY", "SELL", "HOLD")
    assert 0.0 <= d["confidence"] <= 1.0
    if d["action"] == "BUY":
        assert d["stop_loss"] < d["entry_price"] < d["target"]
    if d["action"] == "SELL":
        assert d["target"] < d["entry_price"] < d["stop_loss"]


def test_backtest_is_deterministic_and_reports_metrics():
    data = PreparedData(make_candles())
    cfg = load_config()
    a, b = run_backtest(data, cfg), run_backtest(data, cfg)
    assert a["metrics"] == b["metrics"]
    for key in ("trades", "hit_rate", "expectancy_r", "sharpe", "max_drawdown", "exposure"):
        assert key in a["metrics"]
    assert all(s["confidence"] >= 0 for s in a["samples"])


def test_future_data_does_not_change_past_decisions():
    """Truncating the future must leave earlier trades untouched."""
    raw = make_candles(rows=700)
    cfg = load_config()
    full = run_backtest(PreparedData(raw), cfg)
    cut = len(PreparedData(raw).df) - 80
    part = run_backtest(PreparedData(raw.iloc[:-80]), cfg)
    early = [(t["entry_idx"], t["direction"]) for t in full["trades"] if t["exit_idx"] < cut - 1]
    early_part = [(t["entry_idx"], t["direction"]) for t in part["trades"] if t["exit_idx"] < cut - 1]
    assert early == early_part


def test_higher_costs_do_not_improve_results():
    data = PreparedData(make_candles())
    cheap, dear = load_config(), load_config()
    set_path(cheap, "model.backtest.fee_bps", 0.0)
    set_path(cheap, "model.backtest.slippage_bps", 0.0)
    set_path(dear, "model.backtest.fee_bps", 20.0)
    set_path(dear, "model.backtest.slippage_bps", 20.0)
    a, b = run_backtest(data, cheap), run_backtest(data, dear)
    assert b["metrics"]["total_return"] <= a["metrics"]["total_return"]


# ── Multi-timeframe filter and sizing ────────────────────────────────────────

def test_htf_trend_is_stamped_at_bar_completion():
    close = make_candles(rows=300, drift=0.5)["close"]
    s = htf_trend_series(close, "4h", 3, 8)
    # Each value is available only once its 4h bar has finished
    assert (s.index > close.index[0]).all()
    assert set(s.unique()) <= {-1, 0, 1}


def test_atr_sizing_shrinks_high_volatility_positions():
    sizing = {"mode": "atr", "ref_atr_pct": 0.5, "min_scale": 0.25}
    calm = size_allocation(2.0, atr_val=0.4, entry=100.0, sizing=sizing)    # 0.4% ATR
    wild = size_allocation(2.0, atr_val=2.0, entry=100.0, sizing=sizing)    # 2% ATR
    assert calm == 2.0 and 0.5 <= wild < calm
    assert size_allocation(2.0, 2.0, 100.0, {**sizing, "mode": "fixed"}) == 2.0


def test_config_has_no_contradictory_paper_flags():
    cfg = load_config()
    assert "paper_trade" not in cfg["execution"]
    assert cfg["execution"]["execution_mode"] == "paper"
    assert model_cfg(cfg)["direction_mode"] == "weighted"


# ── Segment sealing, calibration neutrality, explanation consistency ─────────

def test_simulate_trade_never_passes_segment_limit():
    o, h, l, c = _arrays([100] * 8, [101] * 8, [99] * 8, [100] * 8)   # never hits stop/target
    t = simulate_trade(o, h, l, c, 2, 1, 5, 10, BT, limit=4)
    assert t["exit_idx"] == 4 and t["reason"] == "time"
    # A price spike after the limit must not influence the outcome
    h2 = h.copy()
    h2[6] = 500
    assert simulate_trade(o, h2, l, c, 2, 1, 5, 10, BT, limit=4)["net_return"] == t["net_return"]


def test_trades_stay_inside_segment():
    data = PreparedData(make_candles())
    cfg = load_config()
    set_path(cfg, "guardian.confidence_threshold", 0.3)    # trade often
    end = len(data.df) // 2
    res = run_backtest(data, cfg, 0, end)
    assert res["trades"], "expected trades with a low threshold"
    assert all(t["exit_idx"] <= end - 1 for t in res["trades"])
    assert all(s["idx"] < end - 1 for s in res["samples"])


def test_calibration_knots_do_not_change_trades():
    data = PreparedData(make_candles())
    plain = load_config()
    set_path(plain, "guardian.confidence_threshold", 0.3)
    cal = copy.deepcopy(plain)
    set_path(cal, "model.calibration", {"x": [0.0, 1.0], "y": [0.1, 0.4]})
    a, b = run_backtest(data, plain), run_backtest(data, cal)
    assert [(t["entry_idx"], t["direction"]) for t in a["trades"]] == \
           [(t["entry_idx"], t["direction"]) for t in b["trades"]]


def test_explanation_follows_the_engine_action():
    from reasoning_engine.explanation_builder import build_explanation
    sig = {"trend": 1, "momentum": 0.0, "mean_reversion": -1, "volume": 0, "stoch_rsi": -1}
    for action in ("BUY", "SELL", "HOLD"):
        text = build_explanation(sig, "trending", 50, 0, 0, 0.5, 0.5, confidence=0.8, action=action)
        assert f"Action: {action}" in text or action == "HOLD" and "HOLD" in text
        if action == "BUY":
            assert "SELL" not in text
        if action == "SELL":
            assert "BUY" not in text


# ── Paper-only execution guard ───────────────────────────────────────────────

def _agent_with_url(monkeypatch, url):
    import execution_agent
    made = []
    monkeypatch.setattr(execution_agent, "REST", lambda **kw: made.append(kw) or object())
    monkeypatch.setattr(execution_agent.Config, "ALPACA_BASE_URL", url)
    return execution_agent.ExecutionAgent(allow_network=True), made


def test_paper_endpoint_gets_a_client(monkeypatch):
    agent, made = _agent_with_url(monkeypatch, "https://paper-api.alpaca.markets")
    assert agent.api is not None and len(made) == 1


def test_live_endpoint_is_refused(monkeypatch):
    agent, made = _agent_with_url(monkeypatch, "https://api.alpaca.markets")
    assert agent.api is None and not made


def test_urls_that_merely_contain_paper_are_refused(monkeypatch):
    for url in ("https://api.alpaca.markets/?paper", "https://paper.example.com",
                "https://paper-api.alpaca.markets.evil.com", "http://paper-api.alpaca.markets",
                "https://api.alpaca.markets/paper-api.alpaca.markets", "", None):
        agent, made = _agent_with_url(monkeypatch, url)
        assert agent.api is None and not made, url
