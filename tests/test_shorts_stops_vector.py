"""Short selling, stop-loss orders, and the vectorized fast path."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from simple_backtest import (
    Backtest,
    BacktestConfig,
    BuyAndHoldStrategy,
    GridSearchOptimizer,
    Portfolio,
    Strategy,
    VectorStrategy,
)
from simple_backtest.utils.validation import StrategyExecutionError

NOW = datetime(2024, 1, 1)


def make_bars(bars):
    """Build OHLC data from (open, high, low, close) tuples."""
    return pd.DataFrame(
        bars,
        columns=["Open", "High", "Low", "Close"],
        index=pd.date_range("2024-01-01", periods=len(bars), freq="D"),
        dtype=float,
    )


def flat(price):
    return (price, price, price, price)


def random_walk(n, seed=11):
    """Build a valid OHLC random walk with overnight gaps and intrabar ranges."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.005, n))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)),
            "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n)),
            "Close": close,
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


def config(**overrides):
    settings = {"initial_capital": 1000, "lookback_period": 1, "parallel_execution": False}
    return BacktestConfig.zero_commission(**{**settings, **overrides})


class Scripted(Strategy):
    """Return one prepared order per bar, then hold."""

    def __init__(self, actions, name="Scripted"):
        super().__init__(name=name)
        self.actions = actions
        self.calls = 0

    def predict(self, data, trade_history):
        action = self.actions[self.calls] if self.calls < len(self.actions) else "hold"
        self.calls += 1
        return action(self) if callable(action) else self.hold()

    def reset_state(self):
        super().reset_state()
        self.calls = 0


class Fixed(VectorStrategy):
    """Vector strategy that wants a prepared position on every data row."""

    def __init__(self, target, stop_loss=None, name="Fixed"):
        super().__init__(name=name, stop_loss=stop_loss)
        self.target = target

    def signals(self, data):
        return pd.Series(self.target, index=data.index)


def run_one(data, settings, strategy):
    return Backtest(data, settings).run([strategy]).get_strategy(strategy.get_name())


# Portfolio accounting


def test_short_and_cover_accounting():
    portfolio = Portfolio(10_000.0)

    portfolio.execute_short(10, 100.0, 1.0, NOW)

    assert portfolio.cash == 10_999.0
    assert portfolio.get_total_shares() == -10
    assert portfolio.get_portfolio_value(90.0) == 10_099.0

    cover = portfolio.execute_cover(10, 90.0, 1.0, NOW)

    assert cover["signal"] == "cover"
    assert cover["pnl"] == 98.0  # 10 * (100 - 90) minus both commissions
    assert portfolio.cash == 10_098.0
    assert portfolio.get_total_shares() == 0
    assert portfolio.positions == {}


def test_short_value_cannot_exceed_equity():
    portfolio = Portfolio(1000.0)

    with pytest.raises(ValueError, match="exceed account equity"):
        portfolio.execute_short(10, 100.0, 1.0, NOW)

    portfolio.execute_short(6, 100.0, 0.0, NOW)
    # Equity is still 1000 and 600 of it already backs the open short.
    assert portfolio.short_capacity(100.0) == 400.0
    with pytest.raises(ValueError, match="exceed account equity"):
        portfolio.execute_short(5, 100.0, 0.0, NOW)


def test_long_and_short_cannot_be_held_together():
    short = Portfolio(1000.0)
    short.execute_short(1, 100.0, 0.0, NOW)
    with pytest.raises(ValueError, match="while short"):
        short.execute_buy(1, 100.0, 0.0, NOW)
    with pytest.raises(ValueError, match="Insufficient shares"):
        short.execute_sell(1, 100.0, 0.0, NOW)

    long = Portfolio(1000.0)
    long.execute_buy(1, 100.0, 0.0, NOW)
    with pytest.raises(ValueError, match="while long"):
        long.execute_short(1, 100.0, 0.0, NOW)
    with pytest.raises(ValueError, match="Insufficient short shares"):
        long.execute_cover(1, 100.0, 0.0, NOW)


# Per-bar engine


def test_short_strategy_profits_when_price_falls():
    data = make_bars([flat(100), flat(100), (100, 100, 90, 90), flat(90), flat(90)])
    strategy = Scripted([lambda s: s.short(10), None, lambda s: s.cover_all()])

    result = run_one(data, config(), strategy)

    assert list(result.portfolio_values) == [1000, 1000, 1100, 1100, 1100]
    assert [t["signal"] for t in result.trade_history] == ["short", "cover"]
    assert result.trade_history[1]["pnl"] == 100
    assert result.metrics["total_trades"] == 2
    assert result.metrics["win_rate"] == 100
    assert result.metrics["exposure_time"] == 50


def test_engine_rejects_oversized_and_opposite_orders():
    data = make_bars([flat(100)] * 5)
    strategy = Scripted(
        [lambda s: s.short(11), lambda s: s.short(5), lambda s: s.buy(1), lambda s: s.sell(1)]
    )

    result = run_one(data, config(), strategy)

    assert [o["reason"] for o in result.order_outcomes] == [
        "insufficient_equity",
        None,
        "opposite_position",
        "insufficient_shares",
    ]
    assert result.trade_history[0]["total_shares"] == -5


def test_short_budget_sizes_at_execution_including_commission():
    data = make_bars([flat(100), flat(100), flat(100)])
    strategy = Scripted([lambda s: s.short_budget(500)])
    settings = BacktestConfig(
        initial_capital=1000,
        lookback_period=1,
        commission_type="percentage",
        commission_value=0.25,
    )

    trade = run_one(data, settings, strategy).trade_history[0]

    # 4 units: 400 of short value plus 100 commission uses the 500 budget.
    assert trade["shares"] == pytest.approx(4)
    assert trade["cash"] == pytest.approx(1300)


@pytest.mark.parametrize(
    ("next_bar", "exit_price"),
    [
        ((99, 100, 94, 96), 95.0),  # trades through the stop
        ((90, 91, 88, 89), 90.0),  # gaps below the stop: fills at the open
    ],
)
def test_long_stop_loss_exit_price(next_bar, exit_price):
    data = make_bars([flat(100), flat(100), next_bar, flat(80)])
    strategy = Scripted([lambda s: s.buy(10, stop_loss=0.05)])

    result = run_one(data, config(), strategy)

    entry, exit_ = result.trade_history
    assert entry["stop_price"] == 95.0
    assert (exit_["signal"], exit_["price"], exit_["stopped_out"]) == ("sell", exit_price, True)
    assert result.portfolio_values.iloc[-1] == 10 * exit_price
    assert result.order_outcomes[1]["stopped_out"] is True


@pytest.mark.parametrize(
    ("next_bar", "exit_price"),
    [((101, 106, 100, 104), 105.0), ((110, 112, 109, 111), 110.0)],
)
def test_short_stop_loss_exit_price(next_bar, exit_price):
    data = make_bars([flat(100), flat(100), next_bar, flat(120)])
    strategy = Scripted([lambda s: s.short(10, stop_loss=0.05)])

    result = run_one(data, config(), strategy)

    entry, exit_ = result.trade_history
    assert entry["stop_price"] == 105.0
    assert (exit_["signal"], exit_["price"]) == ("cover", exit_price)
    assert result.portfolio_values.iloc[-1] == 2000 - 10 * exit_price


def test_stop_can_fire_on_the_entry_bar_only_after_an_open_fill():
    data = make_bars([flat(100), (100, 100, 94, 98), flat(98)])

    at_open = run_one(data, config(), Scripted([lambda s: s.buy(10, stop_loss=0.05)]))
    at_close = run_one(
        data, config(execution_price="close"), Scripted([lambda s: s.buy(10, stop_loss=0.05)])
    )

    assert [t["price"] for t in at_open.trade_history] == [100, 95]
    # A close fill happens after the bar's low, so that low cannot stop it out.
    assert [t["signal"] for t in at_close.trade_history] == ["buy"]


def test_stop_exit_pays_slippage_and_commission():
    data = make_bars([flat(100), flat(100), (100, 100, 90, 92), flat(92)])
    strategy = Scripted([lambda s: s.buy(1, stop_loss=0.05)])
    settings = BacktestConfig(
        initial_capital=1000,
        lookback_period=1,
        commission_type="flat",
        commission_value=2.0,
        slippage_bps=100,
    )

    entry, exit_ = run_one(data, settings, strategy).trade_history

    assert entry["price"] == pytest.approx(101.0)
    assert entry["stop_price"] == pytest.approx(101.0 * 0.95)
    assert exit_["price"] == pytest.approx(101.0 * 0.95 * 0.99)
    assert exit_["commission"] == 2.0


def test_stop_is_cleared_when_the_strategy_closes_the_position():
    data = make_bars([flat(100), flat(100), flat(100), flat(100), (100, 100, 50, 50)])
    strategy = Scripted(
        [lambda s: s.buy(1, stop_loss=0.05), lambda s: s.sell_all(), lambda s: s.buy(1)]
    )

    result = run_one(data, config(), strategy)

    # The second buy has no stop, so the crash is held rather than sold.
    assert [t["signal"] for t in result.trade_history] == ["buy", "sell", "buy"]


def test_borrow_fee_is_charged_on_short_value_each_bar():
    data = make_bars([flat(100), flat(100), flat(100), flat(100)])
    strategy = Scripted([lambda s: s.short(10)])
    settings = config(short_borrow_rate=0.252, periods_per_year=252)

    result = run_one(data, settings, strategy)

    # 0.1% of the 1000 short value per bar.
    assert list(result.portfolio_values) == pytest.approx([1000, 999, 998, 997])


def test_final_liquidation_covers_a_short():
    data = make_bars([flat(100), flat(100), flat(90)])
    strategy = Scripted([lambda s: s.short(10)])

    result = run_one(data, config(final_liquidation=True), strategy)

    cover = result.trade_history[-1]
    assert (cover["signal"], cover["forced_liquidation"], cover["pnl"]) == ("cover", True, 100)


def test_short_loss_beyond_equity_is_reported_without_margin_call():
    data = make_bars([flat(100), flat(100), flat(300), flat(300)])
    strategy = Scripted([lambda s: s.short(10), None, lambda s: s.cover_all()])

    result = run_one(data, config(), strategy)

    assert list(result.portfolio_values) == [1000, 1000, -1000, -1000]
    assert result.trade_history[-1]["cash"] == -1000
    assert result.metrics["cagr"] == -100


@pytest.mark.parametrize(
    "prediction",
    [
        {"signal": "sell", "size": 1, "order_ids": None, "stop_loss": 0.05},
        {"signal": "buy", "size": 1, "stop_loss": 1.0},
        {"signal": "short", "size": 1, "stop_loss": 0},
        {"signal": "cover", "size": 0, "budget": 10},
    ],
)
def test_invalid_stop_and_budget_predictions_are_rejected(prediction):
    with pytest.raises(ValueError):
        Scripted([]).validate_prediction(prediction)


# Vectorized fast path


def test_vector_strategy_trades_on_the_bar_after_each_signal_change():
    data = make_bars(
        [flat(100), flat(100), (100, 110, 100, 110), (110, 121, 110, 121), (121, 121, 110, 110)]
        + [(110, 110, 100, 100)]
    )
    strategy = Fixed([1, 1, -1, -1, 0, 0])

    result = run_one(data, config(), strategy)

    # Long 10 from bar 1, flipped to short 10 at bar 3's open, covered at bar 5's open.
    assert list(result.portfolio_values) == pytest.approx([1000, 1000, 1100, 990, 1100, 1100])
    assert [t["signal"] for t in result.trade_history] == ["buy", "sell", "short", "cover"]
    assert [t["timestamp"] for t in result.trade_history] == [
        data.index[1],
        data.index[3],
        data.index[3],
        data.index[5],
    ]
    assert result.metrics["exposure_time"] == 80


def test_vector_stop_out_stays_flat_until_the_signal_changes():
    data = make_bars(
        [flat(100), flat(100), (100, 100, 94, 96), flat(96), flat(96), flat(96), flat(96)]
    )
    strategy = Fixed([1, 1, 1, 0, 1, 1, 1], stop_loss=0.05)

    result = run_one(data, config(), strategy)

    assert [(t["signal"], t["timestamp"]) for t in result.trade_history] == [
        ("buy", data.index[1]),
        ("sell", data.index[2]),
        ("buy", data.index[5]),
    ]
    assert result.trade_history[1]["stopped_out"] is True
    assert result.trade_history[1]["price"] == pytest.approx(95)


def test_vector_fraction_sizes_against_equity_and_missing_values_mean_flat():
    data = make_bars([flat(100)] * 4)
    strategy = Fixed([np.nan, 0.5, 0.5, 0.5])

    result = run_one(data, config(), strategy)

    (trade,) = result.trade_history
    assert trade["timestamp"] == data.index[2]
    assert trade["shares"] == pytest.approx(5)


class Mirror(Strategy):
    """Per-bar twin of a vector strategy that always passes through flat between positions."""

    def __init__(self, target, stop_loss):
        super().__init__(name="Mirror")
        self.target = target
        self.stop_loss = stop_loss
        self.last = 0.0

    def predict(self, data, trade_history):
        want = self.target[data.index[-1]]
        if want == self.last:
            return self.hold()
        self.last = want
        if self.has_position():
            return self.sell_all() if self.get_position() > 0 else self.cover_all()
        if want > 0:
            return self.buy_budget(want * self.get_cash(), stop_loss=self.stop_loss)
        return self.short_budget(-want * self.get_cash(), stop_loss=self.stop_loss)

    def reset_state(self):
        super().reset_state()
        self.last = 0.0


@pytest.mark.parametrize("execution_price", ["open", "close", "typical"])
@pytest.mark.parametrize("final_liquidation", [False, True])
def test_vector_engine_matches_per_bar_engine(execution_price, final_liquidation):
    rng = np.random.default_rng(3)
    n = 600
    data = random_walk(n)
    # Hold each position for a few bars and return to flat before the next one.
    states = []
    while len(states) < n:
        states += [rng.choice([1.0, -1.0, 0.5, -0.5])] * int(rng.integers(2, 12))
        states += [0.0] * int(rng.integers(1, 4))
    target = pd.Series(states[:n], index=data.index)
    settings = BacktestConfig(
        initial_capital=10_000,
        lookback_period=5,
        commission_type="percentage",
        commission_value=0.001,
        execution_price=execution_price,
        slippage_bps=5,
        spread_bps=10,
        short_borrow_rate=0.05,
        final_liquidation=final_liquidation,
        parallel_execution=False,
    )

    results = Backtest(data, settings).run([Fixed(target, stop_loss=0.03), Mirror(target, 0.03)])
    vector, per_bar = results.get_strategy("Fixed"), results.get_strategy("Mirror")

    np.testing.assert_allclose(vector.portfolio_values, per_bar.portfolio_values, rtol=1e-9)
    assert vector.portfolio_values.index.equals(per_bar.portfolio_values.index)
    for key in ("timestamp", "signal"):
        assert [t[key] for t in vector.trade_history] == [t[key] for t in per_bar.trade_history]
    for key in ("shares", "price", "commission", "cash"):
        np.testing.assert_allclose(
            [t[key] for t in vector.trade_history],
            [t[key] for t in per_bar.trade_history],
            rtol=1e-9,
            atol=1e-6,  # cash left after an all-in buy is float noise around zero
        )
    assert [t.get("stopped_out", False) for t in vector.trade_history] == [
        t.get("stopped_out", False) for t in per_bar.trade_history
    ]
    for name, value in vector.metrics.items():
        assert value == pytest.approx(per_bar.metrics[name], rel=1e-6, nan_ok=True), name
    # The scenario must exercise every feature it claims to compare.
    signals = [t["signal"] for t in vector.trade_history]
    assert {"buy", "sell", "short", "cover"} <= set(signals)
    stopped = {t["signal"] for t in vector.trade_history if t.get("stopped_out")}
    assert stopped == {"sell", "cover"}


class Crossover(VectorStrategy):
    """Long when the fast average is above the slow one, short when below."""

    def __init__(self, fast=5, slow=20, name=None):
        super().__init__(name=name or f"Cross_{fast}_{slow}")
        if fast >= slow:
            raise ValueError("fast must be less than slow")
        self.fast = fast
        self.slow = slow

    def signals(self, data):
        close = data["Close"]
        return np.sign(close.rolling(self.fast).mean() - close.rolling(self.slow).mean())


def test_vector_and_per_bar_strategies_run_together():
    data = random_walk(200)
    settings = BacktestConfig.default(lookback_period=20)
    strategies = [Crossover(5, 20), BuyAndHoldStrategy(shares=10), Crossover(3, 10)]

    results = Backtest(data, settings).run(strategies)

    assert results.list_strategies() == ["Cross_5_20", "BuyAndHold", "Cross_3_10"]
    assert len(results.compare(include_benchmark=False)) == 3
    crossover = results.get_strategy("Cross_5_20")
    assert {"short", "cover"} <= {t["signal"] for t in crossover.trade_history}
    assert crossover.portfolio_values.index.equals(
        results.get_strategy("BuyAndHold").portfolio_values.index
    )


def test_optimizers_accept_vector_strategies():
    ranked = GridSearchOptimizer(verbose=False).optimize(
        data=random_walk(200),
        config=BacktestConfig.default(lookback_period=20),
        strategy_class=Crossover,
        param_space={"fast": [3, 5, 30], "slow": [10, 20]},
        metric="total_return",
    )

    # fast=30 is not below either slow value, so two of six candidates are invalid.
    assert len(ranked) == 4
    assert ranked["total_return"].is_monotonic_decreasing


@pytest.mark.parametrize(
    "target",
    [[1, 1, 1], [0, 2, 0, 0], pd.Series([0.0] * 4, index=pd.RangeIndex(4))],
)
def test_vector_signals_must_match_the_data(target):
    class Raw(VectorStrategy):
        def signals(self, data):
            return target

    with pytest.raises(StrategyExecutionError):
        Backtest(make_bars([flat(100)] * 4), config()).run([Raw()])


def test_vector_signal_error_can_be_collected():
    class Broken(VectorStrategy):
        def signals(self, data):
            raise RuntimeError("no data")

    result = run_one(make_bars([flat(100)] * 4), config(error_policy="continue"), Broken())

    assert result.errors[0]["stage"] == "signals"
    assert result.trade_history == []


def test_vector_signals_cannot_change_the_engine_data():
    class Mutating(VectorStrategy):
        def signals(self, data):
            data["Close"] = 1.0
            return data["Close"] * 0

    backtest = Backtest(make_bars([flat(100)] * 4), config())
    backtest.run([Mutating()])

    assert list(backtest.data["Close"]) == [100.0] * 4


def test_vector_strategy_rejects_unsupported_settings():
    data = make_bars([flat(100)] * 4).assign(Volume=10.0)

    with pytest.raises(ValueError, match="max_volume_participation"):
        Backtest(data, config(max_volume_participation=0.5)).run([Fixed([0, 0, 0, 0])])
    with pytest.raises(ValueError, match="between 0 and 1"):
        Fixed([0], stop_loss=1.5)
    with pytest.raises(NotImplementedError):
        Fixed([0]).predict(data, [])
