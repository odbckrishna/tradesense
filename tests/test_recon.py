"""Recon: strategy confluence, agreeing combinations and the analog forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradesense.backtest.recon import (
    bucket_table,
    build_recon,
    combo_table,
    confluence,
    forecast,
)

PIP = 0.0001
NAN = np.nan


def test_confluence_counts_votes() -> None:
    votes = np.array([[1, -1, 0], [1, 1, NAN], [NAN, NAN, NAN]], dtype=float)
    buys, sells, active, net = confluence(votes)
    assert buys.tolist() == [1, 2, 0]
    assert sells.tolist() == [1, 0, 0]
    assert active.tolist() == [3, 2, 0]
    assert net[0] == 0.0
    assert net[1] == 1.0
    assert np.isnan(net[2])


def test_bucket_table_reports_what_followed_each_band() -> None:
    net = np.array([0.8, 0.8, 0.8, 0.0, 0.0, -0.5, NAN])
    moves = np.array([5, 5, -5, 5, -5, -5, 5], dtype=float) * PIP
    table = {b.label: b for b in bucket_table(net, moves, PIP, PIP, np.ones(7, dtype=bool))}
    strong = table["Strong BUY"]
    assert strong.candles == 3
    assert strong.up_rate == pytest.approx(2 / 3, abs=1e-4)
    assert strong.hit_rate == pytest.approx(2 / 3, abs=1e-4)  # majority voted BUY
    assert strong.avg_move_pips == pytest.approx(5 / 3, abs=0.01)
    assert table["Neutral"].candles == 2
    assert table["Neutral"].hit_rate is None  # no majority to follow
    assert table["SELL"].down_rate == 1.0
    assert table["Strong SELL"].candles == 0


def test_agreeing_pairs_beat_their_members() -> None:
    rng = np.random.default_rng(4)
    n = 400
    truth = rng.choice([-1.0, 1.0], n)
    a = np.where(rng.random(n) < 0.7, truth, -truth)  # right 70% of the time
    b = np.where(rng.random(n) < 0.7, truth, -truth)
    c = rng.choice([-1.0, 1.0], n)  # noise
    a[-1] = b[-1] = 1.0
    votes = np.column_stack([a, b, c])
    moves = truth * 5 * PIP
    moves[-1] = NAN
    whole = np.ones(n, dtype=bool)
    whole[-1] = False
    train = np.zeros(n, dtype=bool)
    train[: n // 2] = True
    combos = combo_table(
        votes,
        ["a", "b", "c"],
        ["A", "B", "C"],
        moves,
        PIP,
        PIP,
        whole=whole,
        train=train,
        validation=whole & ~train,
        min_signals=10,
    )
    best = combos[0]
    assert best.strategies == ["a", "b"]
    assert best.display_names == ["A", "B"]
    assert best.validation is not None
    assert (best.validation.hit_rate or 0) > 0.75  # ~0.84 when two 70% voters agree
    assert best.active_now == "BUY"
    assert all(len(c.strategies) in (2, 3) for c in combos)


def _pattern_history(n: int = 120) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Vote pattern X = [1, 1, -1] is always followed by rises, Y = its mirror by falls."""
    x, y = np.array([1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0])
    votes = np.array([x if (t // 5) % 2 == 0 else y for t in range(n)])
    steps = np.where((np.arange(n) // 5) % 2 == 0, 2.0, -2.0) * PIP
    close = 1.1 + np.concatenate([[0.0], np.cumsum(steps[:-1])])
    votes[-1] = x
    index = pd.date_range("2026-10-01", periods=n, freq="5min", tz="UTC")
    return votes, close, index


def test_forecast_follows_the_most_similar_moments() -> None:
    votes, close, index = _pattern_history()
    result = forecast(
        votes,
        close,
        index,
        start=10,
        horizon=3,
        threshold=0.5 * PIP,
        pip=PIP,
        analogs=10,
        bar_seconds=300,
        horizon_minutes=15,
    )
    assert result is not None
    assert result.horizon_candles == 3
    assert result.analogs == 10
    assert result.similarity == pytest.approx(1.0)
    first = result.points[0]
    assert first.time == int(index[-1].timestamp())
    assert first.p50 == pytest.approx(close[-1])
    assert [p.time - first.time for p in result.points] == [0, 300, 600, 900]
    assert result.points[-1].p50 > close[-1]  # X is followed by rises
    assert all(p.p10 <= p.p25 <= p.p50 <= p.p75 <= p.p90 for p in result.points)
    assert (result.up_probability or 0) > 0.5


def test_forecast_when_every_strategy_is_sideways() -> None:
    votes, close, index = _pattern_history()
    votes[-1] = 0.0
    result = forecast(
        votes,
        close,
        index,
        start=10,
        horizon=2,
        threshold=0.0,
        pip=PIP,
        analogs=5,
        bar_seconds=300,
        horizon_minutes=10,
    )
    assert result is not None
    assert result.similarity is None
    assert len(result.points) == 3


def test_build_recon_summarises_the_latest_candle() -> None:
    votes, close, index = _pattern_history()
    candles = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=index
    )
    recon = build_recon(
        names=["s1", "s2", "s3"],
        displays=["One", "Two", "Three"],
        signals=[votes[:, k] for k in range(3)],
        candles=candles,
        start=10,
        horizon=3,
        horizon_minutes=15,
        threshold=0.5 * PIP,
        pip=PIP,
        bar_seconds=300,
        min_signals=10,
        analogs=10,
        combo_size=3,
        top_combos=5,
    )
    assert recon.strategies == 3
    assert (recon.now.buys, recon.now.sells, recon.now.active) == (2, 1, 3)
    assert recon.now.buying == ["One", "Two"]
    assert recon.now.selling == ["Three"]
    assert recon.now.net == pytest.approx(1 / 3, abs=1e-4)
    assert len(recon.series) == len(index) - 10
    assert recon.forecast is not None
    assert len(recon.buckets) == 7
    assert recon.confluence_stats.signals > 0
