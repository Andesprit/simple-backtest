"""Small markets worked out by hand, then hundreds of random ones against a second engine.

Every number in the first half can be checked with a pocket calculator from the
comment above it. The second half compares the package with ``reference_engine``.
"""

import numpy as np
import pandas as pd
import pytest
from reference_engine import simulate

from simple_backtest import Backtest, BacktestConfig, GridSearchOptimizer, Strategy, VectorStrategy


def bars(*rows):
    return pd.DataFrame(
        rows,
        columns=["Open", "High", "Low", "Close"],
        index=pd.date_range("2024-01-01", periods=len(rows), freq="D"),
        dtype=float,
    )


class Wanted(VectorStrategy):
    """Hold a prepared position on every row."""

    def __init__(self, target, stop_loss=None):
        super().__init__(name="Wanted", stop_loss=stop_loss)
        self.target = target

    def signals(self, data):
        return pd.Series(np.asarray(self.target, dtype=float), index=data.index)


def run(data, target, stop_loss=None, **settings):
    settings = {
        "initial_capital": 10_000,
        "lookback_period": 1,
        "commission_type": "flat",
        "commission_value": 0.0,
        "parallel_execution": False,
        "periods_per_year": 100,
        **settings,
    }
    results = Backtest(data, BacktestConfig(**settings)).run([Wanted(target, stop_loss)])
    return results.get_strategy("Wanted")


def test_long_trade_with_fee_and_slippage():
    # Bar 1 opens at 100. 1% slippage makes the buy cost 101 a unit.
    # 1% commission: 10,000 = units * 101 * 1.01, so units = 98.0296049...
    # Bar 1 closes at 110: 98.0296049 * 110 = 10,783.2565
    # Bar 2 opens at 120. The sale gets 118.8 a unit and pays 1%:
    # 98.0296049 * 118.8 * 0.99 = 11,529.4579
    data = bars((100, 100, 100, 100), (100, 110, 100, 110), (120, 120, 120, 120))
    result = run(
        data, [1, 0, 0], commission_type="percentage", commission_value=0.01, slippage_bps=100
    )

    assert result.portfolio_values.tolist() == pytest.approx([10_000, 10_783.2565, 11_529.4579])


def test_short_trade_with_borrow_fee():
    # Short 10,000 of value at 100: 100 units, cash becomes 20,000.
    # Bar 1 closes at 100. Borrowing costs 10% a year over 100 bars: 0.1% of 10,000 = 10.
    # Bar 2 closes at 90: fee 0.1% of 9,000 = 9. Equity 20,000 - 19 - 9,000 = 10,981.
    # Bar 3 opens at 80: buy back for 8,000. Equity 11,981.
    data = bars((100,) * 4, (100,) * 4, (100, 100, 90, 90), (80,) * 4)
    result = run(data, [-1, -1, 0, 0], short_borrow_rate=0.10)

    assert result.portfolio_values.tolist() == pytest.approx([10_000, 9_990, 10_981, 11_981])
    assert result.cash_flows["borrow_fees"] == pytest.approx(19)


def test_stop_fills_at_the_stop_or_at_a_worse_open():
    # Buy 100 units at 100 with a 5% stop at 95.
    touched = bars((100,) * 4, (100,) * 4, (99, 100, 90, 98), (98,) * 4)
    gapped = bars((100,) * 4, (100,) * 4, (80, 98, 80, 98), (98,) * 4)

    assert run(touched, [1] * 4, stop_loss=0.05).portfolio_values.iloc[-1] == pytest.approx(9_500)
    assert run(gapped, [1] * 4, stop_loss=0.05).portfolio_values.iloc[-1] == pytest.approx(8_000)


def test_interest_is_paid_on_the_half_that_stays_in_cash():
    # Half the account buys 50 units at 100. 5,000 stays in cash at 1% a bar.
    # Bar 1: 5,050 + 5,000. Bar 2: 5,100.50 + 50 * 110 = 10,600.50.
    data = bars((100,) * 4, (100,) * 4, (100, 110, 100, 110))
    result = run(data, [0.5] * 3, cash_rate=1.0)

    assert result.portfolio_values.tolist() == pytest.approx([10_000, 10_050, 10_600.50])
    assert result.cash_flows["interest"] == pytest.approx(100.50)


def test_interest_earned_while_waiting_is_invested_too():
    # Flat for two bars at 1% a bar: 10,201. Bar 3 buys 102.01 units at 100, then the price is 110.
    data = bars((100,) * 4, (100,) * 4, (100,) * 4, (100, 110, 100, 110))
    result = run(data, [0, 0, 1, 1], cash_rate=1.0)

    assert result.trade_history[0]["shares"] == pytest.approx(102.01)
    assert result.portfolio_values.iloc[-1] == pytest.approx(11_221.10)


def test_a_signal_never_earns_the_bar_that_created_it():
    # The price doubles on bar 1. Wanting it at bar 1's close can only buy bar 2's open.
    data = bars((100,) * 4, (100, 200, 100, 200), (200,) * 4, (200,) * 4)

    assert run(data, [0, 1, 1, 1]).portfolio_values.iloc[-1] == pytest.approx(10_000)


def random_market(seed, n=160):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.025, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.01, n))
    frame = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n)),
            "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n)),
            "Close": close,
            "Rate": rng.uniform(0, 0.08, n),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )
    target = np.repeat(rng.choice([1, 0.5, 0, 0, -0.4, -1], n), rng.integers(1, 9, n))[:n]
    return rng, frame, target


def random_rules(rng):
    kind, value = [
        ("percentage", 0.002),
        ("flat", 7.5),
        ("tiered", [(2_000.0, 0.004), (8_000.0, 0.002), (float("inf"), 0.001)]),
    ][rng.integers(3)]
    return {
        "commission": (kind, value),
        "slippage_bps": float(rng.choice([0, 5, 40])),
        "spread_bps": float(rng.choice([0, 20])),
        "execution_price": str(rng.choice(["open", "close", "typical"])),
        "final_liquidation": bool(rng.integers(2)),
        "borrow_rate": float(rng.choice([0, 0.08])),
        "stop_loss": [None, 0.02, 0.06][rng.integers(3)],
        "periods_per_year": 365,
    }


def settings_for(rules, with_interest):
    kind, value = rules["commission"]
    return BacktestConfig(
        initial_capital=10_000,
        lookback_period=3,
        commission_type=kind,
        commission_value=value,
        slippage_bps=rules["slippage_bps"],
        spread_bps=rules["spread_bps"],
        execution_price=rules["execution_price"],
        final_liquidation=rules["final_liquidation"],
        short_borrow_rate=rules["borrow_rate"],
        periods_per_year=365,
        cash_rate="Rate" if with_interest else 0.0,
        risk_free_rate=0.02,
        parallel_execution=False,
    )


@pytest.mark.parametrize("seed", range(150))
def test_engine_matches_an_independent_engine_on_random_markets(seed):
    rng, frame, target = random_market(seed)
    rules = random_rules(rng)
    if seed % 2:
        rules["cash_rates"] = frame["Rate"].tolist()
    ohlc = list(frame[["Open", "High", "Low", "Close"]].itertuples(index=False, name=None))

    equity, fills, totals = simulate(ohlc, target, 3, len(frame) - 1, 10_000.0, rules)
    backtest = Backtest(frame, settings_for(rules, seed % 2))
    result = backtest.run([Wanted(target, rules["stop_loss"])]).get_strategy("Wanted")

    np.testing.assert_allclose(result.portfolio_values.iloc[1:], equity, rtol=1e-9)
    assert len(result.trade_history) == len(fills) > 0
    for trade, (bar, units, price, fee) in zip(result.trade_history, fills):
        assert trade["timestamp"] == frame.index[bar]
        assert trade["shares"] == pytest.approx(abs(units))
        assert trade["price"] == pytest.approx(price)
        assert trade["commission"] == pytest.approx(fee)
    assert result.cash_flows["interest"] == pytest.approx(totals["interest"], abs=1e-6)
    assert result.cash_flows["borrow_fees"] == pytest.approx(totals["borrow"], abs=1e-6)


@pytest.mark.parametrize("execution_price", ["open", "close"])
@pytest.mark.parametrize("final_liquidation", [False, True])
def test_benchmark_matches_the_independent_engine(execution_price, final_liquidation):
    _, frame, _ = random_market(7)
    rules = {
        "commission": ("flat", 7.5),
        "slippage_bps": 10,
        "execution_price": execution_price,
        "final_liquidation": final_liquidation,
        "borrow_rate": 0.0,
        "spread_bps": 0,
        "periods_per_year": 365,
        "cash_rates": frame["Rate"].tolist(),
    }
    ohlc = list(frame[["Open", "High", "Low", "Close"]].itertuples(index=False, name=None))
    equity, _, totals = simulate(ohlc, [1.0] * len(frame), 3, len(frame) - 1, 10_000.0, rules)

    benchmark = Backtest(frame, settings_for(rules, True)).run([Wanted([0] * len(frame))]).benchmark

    np.testing.assert_allclose(benchmark.portfolio_values.iloc[1:], equity, rtol=1e-9)
    assert benchmark.cash_flows["interest"] == pytest.approx(totals["interest"], abs=1e-6)


# Bugs found while checking the engine


class Idle(VectorStrategy):
    """Trade only when asked to."""

    def __init__(self, active=False):
        super().__init__()
        self.active = active

    def signals(self, data):
        return pd.Series(np.arange(len(data)) % 40 < 20, index=data.index) * float(self.active)


def test_earning_interest_without_trading_is_not_skill():
    _, frame, _ = random_market(3)
    settings = BacktestConfig(cash_rate=0.04, lookback_period=3, parallel_execution=False)

    idle = Backtest(frame, settings).run([Idle()]).get_strategy("Idle")
    ranked = GridSearchOptimizer(verbose=False).optimize(
        frame, settings, Idle, {"active": [False, True]}
    )

    assert idle.metrics["sharpe_ratio"] == 0  # was 1.7e13, from rounding noise
    assert abs(ranked["sharpe_ratio"]).max() < 10


def test_alpha_is_measured_above_the_risk_free_rate():
    # Holding only cash that earns the risk-free rate adds nothing, so alpha is zero.
    _, frame, _ = random_market(3)
    settings = BacktestConfig(
        cash_rate=0.04, risk_free_rate=0.04, lookback_period=3, parallel_execution=False
    )
    result = Backtest(frame, settings).run([Idle()]).get_strategy("Idle")

    assert result.metrics["alpha"] == pytest.approx(0, abs=0.1)  # was about 4


def test_a_strategy_that_edits_its_window_cannot_change_the_engine_prices():
    class Careless(Strategy):
        def predict(self, data, trade_history):
            prices = data["Close"].to_numpy(copy=False)
            if prices.flags.writeable:  # pandas 3 refuses the edit by itself
                prices[-1] = 1e6
            return self.hold()

    _, frame, _ = random_market(3)
    settings = BacktestConfig(lookback_period=3, parallel_execution=False)
    backtest = Backtest(frame, settings)
    before = backtest.run([Careless()]).benchmark.portfolio_values

    assert backtest.data["Close"].max() < 1000
    after = Backtest(frame, settings).run([Careless()]).benchmark.portfolio_values
    pd.testing.assert_series_equal(before, after)
