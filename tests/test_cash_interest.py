"""Interest on idle cash: fixed rates, per-bar rate columns, and engine agreement."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from simple_backtest import Backtest, BacktestConfig, Strategy, VectorStrategy


def walk(n, seed=5):
    """Build a valid OHLC random walk on daily dates."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * 1.002,
            "Low": np.minimum(open_, close) * 0.998,
            "Close": close,
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


def config(**overrides):
    settings = {
        "initial_capital": 1000,
        "lookback_period": 1,
        "parallel_execution": False,
        "periods_per_year": 252,
    }
    return BacktestConfig.zero_commission(**{**settings, **overrides})


class Target(VectorStrategy):
    """Vector strategy that wants the same position on every row."""

    def __init__(self, target, name="Target"):
        super().__init__(name=name)
        self.target = target

    def signals(self, data):
        return pd.Series(self.target, index=data.index)


class Enter(Strategy):
    """Per-bar twin of Target: take the position once, then hold it."""

    def __init__(self, fraction, name="Enter"):
        super().__init__(name=name)
        self.fraction = fraction
        self.done = False

    def predict(self, data, trade_history):
        if self.done:
            return self.hold()
        self.done = True
        budget = abs(self.fraction) * self.get_cash()
        return self.buy_budget(budget) if self.fraction > 0 else self.short_budget(budget)

    def reset_state(self):
        super().reset_state()
        self.done = False


def final_value(data, settings, strategy):
    result = Backtest(data, settings).run([strategy]).get_strategy(strategy.get_name())
    return result.portfolio_values.iloc[-1]


def test_flat_strategy_compounds_a_fixed_rate_at_each_bar_close():
    # 10 trading bars at 0.1% per bar.
    assert final_value(walk(11), config(cash_rate=0.252), Target(0.0)) == pytest.approx(
        1000 * 1.001**10
    )


def test_rate_column_sets_each_bars_rate():
    data = walk(6)
    data["Rate"] = [0.0, 0.252, 0.0, 0.504, 0.252, 0.0]

    assert final_value(data, config(cash_rate="Rate"), Target(0.0)) == pytest.approx(
        1000 * 1.001 * 1.002 * 1.001
    )


def test_zero_rate_leaves_cash_unchanged():
    assert final_value(walk(11), config(), Target(0.0)) == 1000


@pytest.mark.parametrize("fraction", [0.5, -0.5])
def test_vector_and_per_bar_engines_agree_with_interest_and_borrow_fees(fraction):
    data = walk(300)
    data["Rate"] = np.linspace(0.0, 0.06, len(data))
    settings = config(cash_rate="Rate", short_borrow_rate=0.03, slippage_bps=5)

    results = Backtest(data, settings).run([Target(fraction), Enter(fraction)])
    vector, per_bar = results.get_strategy("Target"), results.get_strategy("Enter")

    np.testing.assert_allclose(vector.portfolio_values, per_bar.portfolio_values, rtol=1e-9)
    # Half the account stays in cash, so interest must have moved the result.
    no_interest = config(short_borrow_rate=0.03, slippage_bps=5)
    assert vector.portfolio_values.iloc[-1] > final_value(data, no_interest, Target(fraction))


def test_benchmark_earns_interest_only_on_leftover_cash():
    data = walk(50)
    with_rate = Backtest(data, config(cash_rate=0.05)).run([Target(0.0)]).benchmark
    without = Backtest(data, config()).run([Target(0.0)]).benchmark

    np.testing.assert_allclose(with_rate.portfolio_values, without.portfolio_values, rtol=1e-9)


def test_rate_column_must_exist_and_be_finite():
    data = walk(10)
    with pytest.raises(ValueError, match="not in the data"):
        Backtest(data, config(cash_rate="Rate"))

    data["Rate"] = [0.01] * 9 + [np.nan]
    with pytest.raises(ValueError, match="finite"):
        Backtest(data, config(cash_rate="Rate"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), ""])
def test_config_rejects_invalid_cash_rates(bad):
    with pytest.raises(ValidationError):
        config(cash_rate=bad)
