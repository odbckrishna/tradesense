"""Scorecard: every indicator's vote now, what followed such votes, and the odds that
price is up, down or still inside the spread ``horizon_minutes`` from now.

Per timeframe two estimates are averaged:

* **Pattern match.** The past candles whose votes from *all* indicators looked most like
  the live votes, and where price went next (``recon.analog_forecast``).
* **Indicator average.** For each indicator, what followed its current vote (e.g. after
  Supertrend said BUY on 5m, price rose past the spread 38% of the time, fell 29%),
  averaged over the indicators with enough history.

The overall BUY / SELL / SIDEWAYS odds average the timeframes. Probabilities count only
moves bigger than the spread at that candle, so SIDEWAYS (inside the spread) is often
the largest share; the *lean* is BUY vs SELL.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, Field

from tradesense.backtest.models import ReconForecast
from tradesense.backtest.trace import TraceCandle

Vote = Literal["BUY", "SELL", "SIDEWAYS"]
LEAN_MARGIN = 0.05  # BUY vs SELL odds must differ by 5 points to call a lean
STRONG_MARGIN = 0.15


class OutcomeOdds(BaseModel):
    up: float | None = None  # higher than now by more than the spread
    down: float | None = None  # lower by more than the spread
    flat: float | None = None  # inside the spread
    n: int = 0  # the sample behind the odds (candles, analogs or indicators)

    @classmethod
    def of(cls, up: float | None, down: float | None, n: int) -> OutcomeOdds:
        if up is None or down is None:
            return cls(n=n)
        return cls(
            up=round(up, 4), down=round(down, 4), flat=round(max(0.0, 1 - up - down), 4), n=n
        )


class IndicatorView(BaseModel):
    vote: Vote | None = None  # None: not enough candles / error
    after: OutcomeOdds = Field(default_factory=OutcomeOdds)  # what followed this vote before
    edge: float | None = None  # odds of the voted direction minus the opposite (BUY / SELL)


class ScorecardIndicator(BaseModel):
    name: str
    display_name: str
    category: str
    origin: str
    timeframes: dict[str, IndicatorView] = Field(default_factory=dict)


class ScorecardTimeframe(BaseModel):
    timeframe: str
    as_of: int | None = None  # latest completed candle (epoch seconds)
    close: float | None = None
    horizon_candles: int = 0
    buys: int = 0
    sells: int = 0
    sideways: int = 0
    voting: int = 0
    pattern: OutcomeOdds = Field(default_factory=OutcomeOdds)  # n = similar moments
    similarity: float | None = None
    indicators: OutcomeOdds = Field(default_factory=OutcomeOdds)  # n = indicators averaged
    combined: OutcomeOdds = Field(default_factory=OutcomeOdds)
    forecast: ReconForecast | None = None
    candles: list[TraceCandle] = Field(default_factory=list)
    history_start: datetime | None = None
    history_end: datetime | None = None
    history_candles: int = 0
    error: str | None = None


class ScorecardVerdict(BaseModel):
    buy: float
    sell: float
    sideways: float
    lean: Literal["BUY", "SELL", "NONE"]
    strength: Literal["strong", "moderate", "none"]
    summary: str


class Scorecard(BaseModel):
    instrument: str
    generated_at: datetime
    duration_ms: int
    horizon_minutes: int
    history_rebuilt: bool  # False: reused the strategy history of a recent backtest
    overall: ScorecardVerdict | None = None
    timeframes: dict[str, ScorecardTimeframe] = Field(default_factory=dict)
    indicators: list[ScorecardIndicator] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def average_odds(items: Sequence[OutcomeOdds]) -> OutcomeOdds:
    usable = [o for o in items if o.up is not None and o.down is not None]
    if not usable:
        return OutcomeOdds()
    return OutcomeOdds.of(
        fmean(o.up for o in usable if o.up is not None),
        fmean(o.down for o in usable if o.down is not None),
        len(usable),
    )


def verdict(items: Sequence[OutcomeOdds], horizon_minutes: int) -> ScorecardVerdict | None:
    """Overall odds (the mean of ``items``) and which way, if any, they lean."""
    odds = average_odds(items)
    if odds.up is None or odds.down is None:
        return None
    buy, sell = odds.up, odds.down
    sideways = round(max(0.0, 1 - buy - sell), 4)
    margin = round(buy - sell, 4)  # rounded: 0.35 - 0.20 must count as 0.15
    lean: Literal["BUY", "SELL", "NONE"] = (
        "BUY" if margin >= LEAN_MARGIN else "SELL" if margin <= -LEAN_MARGIN else "NONE"
    )
    strength: Literal["strong", "moderate", "none"] = (
        "strong" if abs(margin) >= STRONG_MARGIN else "moderate" if lean != "NONE" else "none"
    )
    odds_text = (
        f"price rose past the spread within {horizon_minutes} minutes in {buy:.0%} of comparable "
        f"moments and fell in {sell:.0%}; {sideways:.0%} stayed inside the spread"
    )
    if lean == "NONE":
        summary = f"No clear lean: {odds_text}."
    else:
        label = lean if strength == "strong" else f"Lean {lean}"
        summary = f"{label}: {odds_text}."
    return ScorecardVerdict(
        buy=buy, sell=sell, sideways=sideways, lean=lean, strength=strength, summary=summary
    )
