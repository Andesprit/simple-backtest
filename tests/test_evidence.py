"""Checks that tell skill from luck, tuning, and reading the future."""

import numpy as np
import pandas as pd
import pytest

from simple_backtest import (
    Backtest,
    BacktestConfig,
    GridSearchOptimizer,
    MovingAverageStrategy,
    VectorStrategy,
    check_lookahead,
)
from simple_backtest.core import backtest as engine
from simple_backtest.metrics.overfitting import (
    NORMAL,
    allowed_tries,
    block_sums,
    deflated_sharpe,
    expected_best,
    overfitting_probability,
    timing_spread,
)
from simple_backtest.report.evidence import luck_test


def market(n=600, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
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


class Rule(VectorStrategy):
    def __init__(self, rule, required_history=20):
        super().__init__(name="Rule")
        self.rule, self.required_history = rule, required_history

    def signals(self, data):
        return self.rule(data)


HONEST = {
    "moving average": lambda d: (d["Close"] > d["Close"].rolling(20).mean()).astype(float),
    "exponential": lambda d: np.sign(
        d["Close"].ewm(span=9).mean() - d["Close"].ewm(span=30).mean()
    ),
    "breakout": lambda d: (d["Close"] >= d["High"].rolling(20).max().shift(1)).astype(float),
}
CHEATING = {
    "tomorrow's close": lambda d: (d["Close"].shift(-1) > d["Close"]).astype(float),
    "average of the whole history": lambda d: (d["Close"] > d["Close"].mean()).astype(float),
    "centered window": lambda d: (d["Close"] > d["Close"].rolling(21, center=True).mean()).astype(
        float
    ),
    "filled backwards": lambda d: (
        d["Close"].where(d.index.dayofweek == 4).bfill() > d["Close"]
    ).astype(float),
}


@pytest.mark.parametrize("rule", HONEST.values(), ids=HONEST)
def test_honest_strategies_pass(rule):
    check = check_lookahead(Rule(rule), market())
    assert check and check.cuts >= 8


@pytest.mark.parametrize("rule", CHEATING.values(), ids=CHEATING)
@pytest.mark.parametrize("seed", range(5))
def test_strategies_that_read_the_future_are_caught(rule, seed):
    check = check_lookahead(Rule(rule), market(seed=seed))
    assert check.passed is False
    assert check.first_change is not None


def test_a_strategy_that_needs_the_full_history_is_reported_as_unknown():
    prepared = np.zeros(600)
    check = check_lookahead(Rule(lambda d: pd.Series(prepared, index=d.index)), market())
    assert check.passed is None and not check
    assert "ValueError" in check.reason


def test_expected_best_of_many_useless_versions_matches_a_simulation():
    # The best of 100 standard normal draws averages about 2.51.
    draws = np.random.default_rng(0).normal(size=(20_000, 100)).max(axis=1).mean()
    assert expected_best(100) == pytest.approx(draws, abs=0.03)
    assert expected_best(1) == 0


def test_the_same_returns_convince_less_after_more_tries():
    returns = np.random.default_rng(1).normal(0.001, 0.01, 1500)
    chances = [deflated_sharpe(returns, tries) for tries in (1, 10, 1000)]
    assert chances == sorted(chances, reverse=True)

    limit = allowed_tries(returns)
    assert deflated_sharpe(returns, limit) >= 0.95 > deflated_sharpe(returns, limit + 1)
    assert allowed_tries(np.zeros(100)) == 0


def test_overfitting_is_a_coin_flip_on_noise_and_rare_with_real_skill():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, (1000, 200))
    skilled = noise.copy()
    skilled[:, 7] += 0.004
    hold = np.random.default_rng(1).normal(0, 0.01, len(noise))
    assert 0.3 < overfitting_probability(block_sums(noise, hold)) < 0.7
    assert overfitting_probability(block_sums(skilled, hold)) < 0.05
    assert overfitting_probability(block_sums(noise[:, :1], hold)) is None


class Cross(VectorStrategy):
    def __init__(self, fast=5, slow=20):
        super().__init__()
        self.fast, self.slow = fast, slow

    def signals(self, data):
        close = data["Close"]
        return (close.rolling(self.fast).mean() > close.rolling(self.slow).mean()).astype(float)


def test_versions_that_trade_alike_share_their_luck():
    rng = np.random.default_rng(3)
    hold = rng.normal(0.0004, 0.01, 2000)
    apart = (rng.random((2000, 40)) < 0.9) * hold[:, None]
    alike = (rng.random((2000, 1)) < 0.9) * hold[:, None] + rng.normal(0, 0.0005, (2000, 40))
    assert timing_spread(block_sums(apart, hold)) == pytest.approx(1, abs=0.1)
    assert timing_spread(block_sums(alike, hold)) < 0.4
    # Skill that differs between versions is not luck.
    skill = apart + np.linspace(0, 0.001, 40)
    assert timing_spread(block_sums(skill, hold)) == pytest.approx(1, abs=0.1)
    assert timing_spread(block_sums(apart[:, :1], hold)) is None


def test_every_search_reports_its_own_overfitting():
    config = BacktestConfig.default(lookback_period=60)
    vector = GridSearchOptimizer(verbose=False).optimize(
        market(), config, Cross, {"fast": [3, 5, 8], "slow": [20, 40, 60]}
    )
    per_bar = GridSearchOptimizer(verbose=False).optimize(
        market(),
        config,
        MovingAverageStrategy,
        {"short_window": [3, 5], "long_window": [20, 40], "shares": [10]},
    )
    for ranked in (vector, per_bar):
        summary = ranked.attrs["search"]["overfitting"]
        assert 0 <= summary["probability"] <= 1
        assert summary["sharpe_spread"] > 0
        assert 0 < summary["timing_spread"] <= 1


def test_worker_processes_give_the_same_results(monkeypatch):
    config = BacktestConfig.default(lookback_period=60, n_jobs=2)
    strategies = [MovingAverageStrategy(k, 40, 10) for k in (3, 5, 8)]
    inline = Backtest(market(), config).run(strategies)
    monkeypatch.setattr(engine, "WORKER_START_SECONDS", 0)
    spread = Backtest(market(), config).run(strategies)
    for name in inline.list_strategies():
        pd.testing.assert_series_equal(
            inline.get_strategy(name).portfolio_values, spread.get_strategy(name).portfolio_values
        )


def test_a_lucky_looking_score_says_how_many_tries_explain_it():
    weights = (np.random.default_rng(4).random(3000) < 0.5).astype(float)
    moves = np.random.default_rng(5).normal(0, 0.01, 3000) + 0.0009 * (weights - 0.5)
    prices = np.r_[100, 100 * np.cumprod(1 + moves)]
    found = luck_test(weights, prices, 12)
    enough = NORMAL.inv_cdf(0.95)
    assert 1 < found.survives < 1000
    assert found.score - expected_best(found.survives) >= enough
    assert found.score - expected_best(found.survives + 1) < enough
    counted = luck_test(weights, prices, 12, expected_best(found.survives + 1))
    assert counted.skill < 0.95 < found.skill
