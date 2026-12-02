"""Recon: a meta-indicator on top of every replayable strategy.

From the per-candle signals the backtest already replayed:

* **Confluence.** At each candle, how many strategies vote BUY and SELL. ``net`` =
  (BUY - SELL) / voting strategies, from -1 (all sell) to +1 (all buy).
* **Buckets.** What followed each confluence band over the next ``horizon`` candles
  (``horizon_minutes`` of trading), judged against the spread like the backtest.
* **Combinations.** Pairs and triples that signal only when all members agree, picked
  on the first half of the period and judged on the second (as the rule templates are).
* **Forecast.** The latest candle's vote pattern is compared with every past candle
  (cosine similarity); the most similar moments' next ``horizon`` candles give the
  10 / 25 / 50 / 75 / 90% lines drawn on the chart. No look-ahead: an analog's path
  ends before the latest candle.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from tradesense.backtest.models import (
    ComboScore,
    ConfluenceBucket,
    ConfluenceNow,
    ConfluencePoint,
    ForecastPoint,
    HitStats,
    ReconForecast,
    TimeframeRecon,
)
from tradesense.backtest.scoring import Threshold, score_signals

#: Confluence bands (net share of BUY minus SELL votes).
BANDS: tuple[tuple[str, float, float], ...] = (
    ("Strong SELL", -1.0, -0.6),
    ("SELL", -0.6, -0.3),
    ("Lean SELL", -0.3, -0.1),
    ("Neutral", -0.1, 0.1),
    ("Lean BUY", 0.1, 0.3),
    ("BUY", 0.3, 0.6),
    ("Strong BUY", 0.6, 1.0),
)
PERCENTILES = (10, 25, 50, 75, 90)
COMBO_FINALISTS = 40


def vote_matrix(signals: Sequence[np.ndarray]) -> np.ndarray:
    """Candles x strategies: +1 BUY, -1 SELL, 0 SIDEWAYS, NaN not ready."""
    return np.column_stack(signals) if signals else np.empty((0, 0))


def confluence(votes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """BUY votes, SELL votes, voting strategies and net confluence per candle."""
    buys = (votes > 0).sum(axis=1)
    sells = (votes < 0).sum(axis=1)
    active = (~np.isnan(votes)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.where(active > 0, (buys - sells) / np.maximum(active, 1), np.nan)
    return buys, sells, active, net


def _rate(count: int, n: int) -> float | None:
    return round(count / n, 4) if n else None


def _beats(moves: np.ndarray, threshold: Threshold, rows: np.ndarray, sign: float) -> np.ndarray:
    limit = threshold[rows] if isinstance(threshold, np.ndarray) else threshold
    return sign * moves[rows] > limit


def bucket_table(
    net: np.ndarray, moves: np.ndarray, threshold: Threshold, pip: float, select: np.ndarray
) -> list[ConfluenceBucket]:
    rows_ok = select & ~np.isnan(net) & ~np.isnan(moves)
    table = []
    for index, (label, low, high) in enumerate(BANDS):
        upper = net <= high if index == len(BANDS) - 1 else net < high
        rows = np.flatnonzero(rows_ok & (net >= low) & upper)
        n = len(rows)
        bucket = ConfluenceBucket(label=label, low=low, high=high, candles=n)
        if n:
            ups = int(_beats(moves, threshold, rows, 1.0).sum())
            downs = int(_beats(moves, threshold, rows, -1.0).sum())
            bucket.up_rate, bucket.down_rate = _rate(ups, n), _rate(downs, n)
            lean = np.sign(net[rows])
            if lean.any():
                directional = rows[lean != 0]
                hits = (lean[lean != 0] * moves[directional]) > (
                    threshold[directional] if isinstance(threshold, np.ndarray) else threshold
                )
                bucket.hit_rate = _rate(int(hits.sum()), len(directional))
            bucket.avg_move_pips = round(float(moves[rows].mean()) / pip, 2) if pip > 0 else None
        table.append(bucket)
    return table


def combo_table(
    votes: np.ndarray,
    names: Sequence[str],
    displays: Sequence[str],
    moves: np.ndarray,
    threshold: Threshold,
    pip: float,
    *,
    whole: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    min_signals: int,
    max_size: int = 3,
    top: int = 8,
) -> list[ComboScore]:
    """Best agreeing pairs / triples: shortlisted on ``train``, ranked on ``validation``."""
    directions = np.nan_to_num(votes)  # NaN (not ready) never agrees
    half_min = max(3, math.ceil(min_signals / 2))
    eligible = [
        k
        for k in range(directions.shape[1])
        if int((directions[whole, k] != 0).sum()) >= min_signals
    ]

    def combo_signal(members: tuple[int, ...]) -> np.ndarray:
        first = directions[:, members[0]]
        agree = first != 0
        for k in members[1:]:
            agree &= directions[:, k] == first
        return np.where(agree, first, 0.0)

    def score(sig: np.ndarray, mask: np.ndarray) -> HitStats:
        return score_signals(sig, moves, threshold=threshold, pip=pip, select=mask)

    shortlist: list[tuple[float, tuple[int, ...]]] = []
    for size in range(2, max_size + 1):
        for members in combinations(eligible, size):
            stats = score(combo_signal(members), train)
            if stats.signals >= half_min:
                shortlist.append((stats.score, members))
    shortlist.sort(key=lambda item: -item[0])

    scored: list[ComboScore] = []
    last = votes.shape[0] - 1
    for _, members in shortlist[:COMBO_FINALISTS]:
        sig = combo_signal(members)
        validation_stats = score(sig, validation)
        if validation_stats.signals < half_min:
            continue
        now = sig[last]
        scored.append(
            ComboScore(
                strategies=[names[k] for k in members],
                display_names=[displays[k] for k in members],
                stats=score(sig, whole),
                train=score(sig, train),
                validation=validation_stats,
                active_now="BUY" if now > 0 else "SELL" if now < 0 else None,
            )
        )
    scored.sort(key=lambda c: -(c.validation.score if c.validation else 0.0))
    return scored[:top]


def forecast(
    votes: np.ndarray,
    close: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    start: int,
    horizon: int,
    threshold: Threshold,
    pip: float,
    analogs: int,
    bar_seconds: int,
    horizon_minutes: int,
) -> ReconForecast | None:
    """Percentile paths of the past moments whose votes most resembled the latest."""
    if len(close) < 2:
        return None
    return analog_forecast(
        votes,
        close,
        now=votes[-1],
        anchor_close=float(close[-1]),
        anchor_time=int(times[-1].timestamp()),
        start=start,
        horizon=horizon,
        threshold=threshold,
        pip=pip,
        analogs=analogs,
        bar_seconds=bar_seconds,
        horizon_minutes=horizon_minutes,
    )


def analog_forecast(
    votes: np.ndarray,
    close: np.ndarray,
    *,
    now: np.ndarray,
    anchor_close: float,
    anchor_time: int,
    start: int,
    horizon: int,
    threshold: Threshold,
    pip: float,
    analogs: int,
    bar_seconds: int,
    horizon_minutes: int,
) -> ReconForecast | None:
    """Where price went after the history candles whose votes most resembled ``now``
    (a vote vector in the same strategy order), projected from ``anchor_close``."""
    n = len(close)
    candidates = np.arange(start, n - horizon)
    if not len(candidates):
        return None
    pattern = np.nan_to_num(votes)
    now = np.nan_to_num(now)
    past = pattern[candidates]
    if np.any(now):
        norms = np.linalg.norm(past, axis=1) * np.linalg.norm(now)
        similarity = np.where(norms > 0, (past @ now) / np.where(norms > 0, norms, 1.0), -1.0)
    else:  # every strategy SIDEWAYS: the quietest past moments are the closest
        similarity = -np.abs(past).sum(axis=1).astype(float)
    order = np.lexsort((-candidates, -similarity))  # most similar first, then most recent
    chosen = candidates[order[:analogs]]
    paths = np.stack([close[t + 1 : t + horizon + 1] - close[t] for t in chosen])
    bands = np.percentile(paths, PERCENTILES, axis=0)  # percentile x step
    final = paths[:, -1]
    limit = threshold[chosen] if isinstance(threshold, np.ndarray) else threshold
    anchor = anchor_close
    points = [
        ForecastPoint(time=anchor_time, p10=anchor, p25=anchor, p50=anchor, p75=anchor, p90=anchor)
    ]
    for step in range(horizon):
        p10, p25, p50, p75, p90 = (anchor + float(bands[i, step]) for i in range(len(PERCENTILES)))
        points.append(
            ForecastPoint(
                time=anchor_time + (step + 1) * bar_seconds,
                p10=p10,
                p25=p25,
                p50=p50,
                p75=p75,
                p90=p90,
            )
        )
    cosine = similarity[order[:analogs]] if np.any(now) else None

    def to_pips(value: float) -> float | None:
        return round(float(value) / pip, 2) if pip > 0 else None

    return ReconForecast(
        as_of=anchor_time,
        close=anchor,
        horizon_minutes=horizon_minutes,
        horizon_candles=horizon,
        analogs=len(chosen),
        similarity=round(float(cosine.mean()), 3) if cosine is not None else None,
        up_probability=_rate(int((final > limit).sum()), len(final)),
        down_probability=_rate(int((final < -limit).sum()), len(final)),
        median_move_pips=to_pips(bands[2, -1]),
        p10_move_pips=to_pips(bands[0, -1]),
        p90_move_pips=to_pips(bands[4, -1]),
        points=points,
    )


def vote_outcomes(
    votes: np.ndarray, moves: np.ndarray, threshold: Threshold, select: np.ndarray
) -> list[dict[int, tuple[float | None, float | None, int]]]:
    """Per strategy and vote (+1 / -1 / 0): how often price then rose / fell past the
    spread, and how many candles had that vote."""
    outcomes = []
    usable = select & ~np.isnan(moves)
    limit = threshold if isinstance(threshold, np.ndarray) else np.full(len(moves), threshold)
    for k in range(votes.shape[1]):
        column = votes[:, k]
        per_vote: dict[int, tuple[float | None, float | None, int]] = {}
        for vote in (1, -1, 0):
            rows = usable & (column == vote)
            n = int(rows.sum())
            up = int((moves[rows] > limit[rows]).sum())
            down = int((moves[rows] < -limit[rows]).sum())
            per_vote[vote] = (_rate(up, n), _rate(down, n), n)
        outcomes.append(per_vote)
    return outcomes


def build_recon(
    *,
    names: Sequence[str],
    displays: Sequence[str],
    signals: Sequence[np.ndarray],
    candles: pd.DataFrame,
    start: int,
    horizon: int,
    horizon_minutes: int,
    threshold: Threshold,
    pip: float,
    bar_seconds: int,
    min_signals: int,
    analogs: int,
    combo_size: int,
    top_combos: int,
) -> TimeframeRecon:
    n = len(candles)
    close = candles["close"].to_numpy(dtype=float)
    recon = TimeframeRecon(
        horizon_minutes=horizon_minutes, horizon_candles=horizon, strategies=len(names)
    )
    if not names or n - horizon <= start:
        recon.notes.append("Not enough strategies or candles for recon.")
        return recon
    votes = vote_matrix(signals)
    buys, sells, active, net = confluence(votes)
    moves = np.full(n, np.nan)
    moves[:-horizon] = close[horizon:] - close[:-horizon]
    whole = np.zeros(n, dtype=bool)
    whole[start : n - horizon] = True
    middle = start + (n - horizon - start) // 2
    train = np.zeros(n, dtype=bool)
    train[start:middle] = True
    validation = whole & ~train

    last = n - 1
    recon.now = ConfluenceNow(
        buys=int(buys[last]),
        sells=int(sells[last]),
        active=int(active[last]),
        net=None if np.isnan(net[last]) else round(float(net[last]), 4),
        buying=[displays[k] for k in range(len(names)) if votes[last, k] > 0],
        selling=[displays[k] for k in range(len(names)) if votes[last, k] < 0],
    )
    recon.buckets = bucket_table(net, moves, threshold, pip, whole)
    majority = np.where(np.isnan(net), np.nan, np.sign(net))
    recon.confluence_stats = score_signals(
        majority, moves, threshold=threshold, pip=pip, select=whole
    )
    recon.combos = combo_table(
        votes,
        names,
        displays,
        moves,
        threshold,
        pip,
        whole=whole,
        train=train,
        validation=validation,
        min_signals=min_signals,
        max_size=combo_size,
        top=top_combos,
    )
    if not recon.combos:
        recon.notes.append("No combination agreed often enough on both halves of the period.")
    recon.forecast = forecast(
        votes,
        close,
        candles.index,
        start=start,
        horizon=horizon,
        threshold=threshold,
        pip=pip,
        analogs=analogs,
        bar_seconds=bar_seconds,
        horizon_minutes=horizon_minutes,
    )
    recon.series = [
        ConfluencePoint(
            time=int(candles.index[t].timestamp()),
            buys=int(buys[t]),
            sells=int(sells[t]),
            active=int(active[t]),
            net=None if np.isnan(net[t]) else round(float(net[t]), 4),
        )
        for t in range(start, n)
    ]
    return recon
