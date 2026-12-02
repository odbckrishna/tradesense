"""Scorecard: per-indicator outcomes, the combined odds and history reuse."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_backtest import FakeSource, make_backtester
from tradesense.backtest.recon import vote_outcomes
from tradesense.backtest.scorecard import OutcomeOdds, average_odds, verdict
from tradesense.config import Settings

NAN = np.nan
PIP = 0.0001


def test_vote_outcomes_split_by_vote() -> None:
    votes = np.array([[1], [1], [-1], [0], [1]], dtype=float)
    moves = np.array([3, -3, -3, 0.5, NAN]) * PIP
    outcomes = vote_outcomes(votes, moves, PIP, np.ones(5, dtype=bool))
    after_buy = outcomes[0][1]
    assert after_buy == (0.5, 0.5, 2)  # the last BUY has no known outcome yet
    assert outcomes[0][-1] == (0.0, 1.0, 1)
    assert outcomes[0][0] == (0.0, 0.0, 1)  # 0.5 pip is inside the 1-pip spread


def test_verdict_leans_only_on_a_clear_margin() -> None:
    lean = verdict([OutcomeOdds.of(0.40, 0.20, 40), OutcomeOdds.of(0.30, 0.20, 40)], 15)
    assert lean is not None
    assert (lean.buy, lean.sell, lean.sideways) == (0.35, 0.2, 0.45)
    assert lean.lean == "BUY"
    assert lean.strength == "strong"
    assert lean.summary.startswith("BUY:")
    flat = verdict([OutcomeOdds.of(0.26, 0.24, 40)], 15)
    assert flat is not None
    assert flat.lean == "NONE"
    assert flat.summary.startswith("No clear lean")
    moderate = verdict([OutcomeOdds.of(0.22, 0.30, 40)], 15)
    assert moderate is not None
    assert (moderate.lean, moderate.strength) == ("SELL", "moderate")
    assert verdict([OutcomeOdds()], 15) is None
    assert average_odds([OutcomeOdds(), OutcomeOdds.of(0.2, 0.4, 9)]).n == 1


async def test_scorecard_builds_then_reuses_the_history(settings: Settings) -> None:
    source = FakeSource()
    backtester, jev = make_backtester(settings, source)
    events: list[dict] = []

    async def collect(event: dict) -> None:
        events.append(event)

    card = await backtester.scorecard("eur_usd", on_event=collect)
    assert card.instrument == "EUR_USD"
    assert card.history_rebuilt is True
    assert card.horizon_minutes == 15
    assert {e["type"] for e in events} == {"scorecard_progress"}
    assert jev.calls == []  # the scorecard never calls an LLM

    five = card.timeframes["5m"]
    assert five.error is None
    assert five.horizon_candles == 3
    assert five.voting == 3  # the document strategy has no vote
    assert five.buys + five.sells + five.sideways == five.voting
    assert 0 < len(five.candles) <= 150
    assert five.forecast is not None
    assert len(five.forecast.points) == 4
    assert five.forecast.points[0].time == five.as_of
    for odds in (five.pattern, five.indicators, five.combined):
        if odds.up is not None:
            assert 0 <= odds.up + odds.down <= 1  # type: ignore[operator]
    assert card.timeframes["15m"].horizon_candles == 1

    names = {i.name for i in card.indicators}
    assert names == {"supertrend", "rsi_extremes", "rsi_ema_combo"}
    for indicator in card.indicators:
        view = indicator.timeframes["5m"]
        if view.vote in ("BUY", "SELL"):
            assert view.edge is not None
        if view.vote == "SIDEWAYS":
            assert view.edge is None

    assert card.overall is not None
    total = card.overall.buy + card.overall.sell + card.overall.sideways
    assert total == pytest.approx(1.0, abs=1e-3)

    again = await backtester.scorecard("EUR_USD")
    assert again.history_rebuilt is False  # reused: only the live votes were read


async def test_backtest_leaves_history_for_the_scorecard(settings: Settings) -> None:
    backtester, _ = make_backtester(settings, FakeSource())
    await backtester.run("EUR_USD", llm_check=False, llm_rules=False)
    card = await backtester.scorecard("EUR_USD")
    assert card.history_rebuilt is False
    assert card.overall is not None
