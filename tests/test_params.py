from __future__ import annotations

from typing import Any

import pandas as pd

from tradesense.config import Settings, StrategyParamsConfig
from tradesense.strategies.base import FeatureBuilder, IndicatorStrategy, resolve_params
from tradesense.strategies.builtin.rsi_extremes import RsiExtremes
from tradesense.strategies.builtin.supertrend import Supertrend


def test_resolution_order_override_then_params_then_defaults() -> None:
    cfg = StrategyParamsConfig(
        params={"period": 10, "overbought": 75},
        overrides={"15m": {"period": 21}, "1m": {"oversold": 25}},
    )
    strategy = RsiExtremes()
    base = {"overbought": 75.0, "oversold": 30.0, "lookback": 5}
    assert resolve_params(strategy, cfg, "15m") == {**base, "period": 21}
    assert resolve_params(strategy, cfg, "1m") == {**base, "period": 10, "oversold": 25.0}
    assert resolve_params(strategy, cfg, "5m") == {**base, "period": 10}
    assert resolve_params(strategy, None, "5m") == RsiExtremes.default_params


def test_unknown_and_invalid_params_are_ignored() -> None:
    cfg = StrategyParamsConfig(params={"period": "ten", "speed": 3, "multiplier": 2})
    resolved = resolve_params(Supertrend(), cfg, "5m")
    assert resolved == {"period": 10, "multiplier": 2.0}
    assert isinstance(resolved["multiplier"], float)


class _TextParam(IndicatorStrategy):
    """A strategy with a text parameter (none of the built-ins has one)."""

    name = "text_param"
    display_name = "Text param"
    description = "test"
    category = "levels"
    default_params = {"period": "4h"}  # noqa: RUF012

    def evaluate(self, df: pd.DataFrame, params: dict[str, Any], fb: FeatureBuilder) -> None:
        fb.signal("SIDEWAYS", "test")


def test_string_params_are_coerced() -> None:
    cfg = StrategyParamsConfig(params={"period": "4h"}, overrides={"15m": {"period": "1D"}})
    assert resolve_params(_TextParam(), cfg, "15m")["period"] == "1D"
    assert resolve_params(_TextParam(), cfg, "1m")["period"] == "4h"


def test_repo_strategies_yml(settings: Settings) -> None:
    supertrend = settings.strategies.for_strategy("supertrend")
    assert resolve_params(Supertrend(), supertrend, "5m") == {"period": 10, "multiplier": 3.0}
    rsi = settings.strategies.for_strategy("rsi_extremes")
    assert resolve_params(RsiExtremes(), rsi, "1m")["overbought"] == 70.0
