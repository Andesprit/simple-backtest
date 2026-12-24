"""The shared walk through time must give the same numbers as one full run per candidate."""

import numpy as np
import pandas as pd
import pytest
from test_worked_examples import random_market, random_rules, settings_for

from simple_backtest import (
    Backtest,
    BacktestConfig,
    GridSearchOptimizer,
    RandomSearchOptimizer,
    VectorStrategy,
    WalkForwardOptimizer,
)
from simple_backtest.optimization.base import Optimizer


class Prepared(VectorStrategy):
    """Pick one of several prepared position series."""

    targets: np.ndarray

    def __init__(self, pick=0, stop_loss=None):
        super().__init__(stop_loss=stop_loss)
        self.pick = pick

    def signals(self, data):
        return pd.Series(self.targets[self.pick], index=data.index)


class Crossover(VectorStrategy):
    def __init__(self, fast=5, slow=20):
        super().__init__()
        if fast >= slow:
            raise ValueError("fast must be less than slow")
        self.fast, self.slow, self.required_history = fast, slow, slow

    def signals(self, data):
        close = data["Close"]
        return np.sign(close.rolling(self.fast).mean() - close.rolling(self.slow).mean())


@pytest.mark.parametrize("seed", range(60))
def test_grid_search_matches_full_runs(seed):
    rng, frame, _ = random_market(seed)
    Prepared.targets = np.array([random_market(1000 * seed + k)[2] for k in range(8)])
    Prepared.targets[0] = 0  # never trades
    Prepared.targets[1] = -1  # may lose more than the account holds
    rules = random_rules(rng)
    rules["commission"] = [("percentage", 0.002), ("flat", 7.5), ("flat", 6_000.0)][seed % 3]
    settings = settings_for(rules, seed % 2)
    space = {"pick": list(range(8)), "stop_loss": [None, 0.03]}

    ranked = GridSearchOptimizer(verbose=False).optimize(
        frame, settings, Prepared, space, metric="final_value"
    )

    assert len(ranked) == 16
    backtest = Backtest(frame, settings)
    for row in ranked.to_dict("records"):
        stop = None if pd.isna(row["stop_loss"]) else row["stop_loss"]
        expected = backtest.run([Prepared(row["pick"], stop)]).get_strategy("Prepared").metrics
        assert list(row)[2:] == list(expected)
        for name, value in expected.items():
            assert row[name] == pytest.approx(value, rel=1e-6, abs=1e-6, nan_ok=True), (name, row)


def test_the_shared_walk_is_used_and_tiered_fees_fall_back(monkeypatch):
    _, frame, _ = random_market(1)
    calls = []
    original = Backtest.run
    monkeypatch.setattr(
        Backtest, "run", lambda self, strategies: calls.append(1) or original(self, strategies)
    )
    space = {"fast": [3, 5], "slow": [10, 20]}
    config = BacktestConfig.default(lookback_period=20)
    tiered = BacktestConfig.default(
        lookback_period=20, commission_type="tiered", commission_value=[(float("inf"), 0.001)]
    )

    shared = GridSearchOptimizer(verbose=False).optimize(frame, config, Crossover, space)
    assert calls == []
    one_by_one = GridSearchOptimizer(verbose=False).optimize(frame, tiered, Crossover, space)
    assert len(calls) == 4
    pd.testing.assert_frame_equal(shared, one_by_one, check_dtype=False, rtol=1e-6)


def test_a_custom_backtest_step_still_sees_every_candidate():
    class Counting(GridSearchOptimizer):
        seen = 0

        def _run_backtest(self, *args, **kwargs):
            self.seen += 1
            return super()._run_backtest(*args, **kwargs)

    _, frame, _ = random_market(1)
    optimizer = Counting(verbose=False)
    optimizer.optimize(
        frame, BacktestConfig.default(lookback_period=20), Crossover, {"fast": [3, 5], "slow": [10]}
    )

    assert isinstance(optimizer, Optimizer)
    assert optimizer.seen == 2


def test_failures_random_search_and_walk_forward_use_the_same_path():
    _, frame, _ = random_market(2)
    config = BacktestConfig.default(lookback_period=20)
    space = {"fast": [3, 5, 12], "slow": [10, 20, 40]}

    grid = GridSearchOptimizer(verbose=False)
    ranked = grid.optimize(frame, config, Crossover, space)
    # slow=40 needs more history than the 20 rows supplied; 12 >= 10 is refused by the strategy.
    assert (len(ranked), len(grid.failures)) == (5, 4)
    assert {f["error_type"] for f in grid.failures} == {"ValueError", "InsufficientHistoryError"}

    sampled = RandomSearchOptimizer(n_iter=9, random_state=1, verbose=False).optimize(
        frame, config, Crossover, space
    )
    pd.testing.assert_frame_equal(
        ranked.sort_values(["fast", "slow"]).reset_index(drop=True),
        sampled.sort_values(["fast", "slow"]).reset_index(drop=True),
        check_like=True,
    )

    report = WalkForwardOptimizer(n_splits=2, verbose=False).optimize_report(
        frame, config, Crossover, space
    )
    assert len(report.folds) == 2


def test_worker_processes_give_the_same_search_as_one_process(monkeypatch):
    from simple_backtest import MovingAverageStrategy
    from simple_backtest.optimization import base

    monkeypatch.setattr(base, "WORKER_START_SECONDS", 0)
    _, frame, _ = random_market(3)
    space = {"short_window": [3, 5, 30], "long_window": [10, 20], "shares": [1]}
    found = []
    for parallel in (False, True):
        config = BacktestConfig.default(
            lookback_period=20, parallel_execution=parallel, n_jobs=2, cash_rate=0.03
        )
        optimizer = GridSearchOptimizer(verbose=False)
        found.append(optimizer.optimize(frame, config, MovingAverageStrategy, space))
        assert len(optimizer.failures) == 2  # 30 days is not shorter than 10 or 20
    pd.testing.assert_frame_equal(*found)
    one, many = (frame.attrs["search"]["overfitting"] for frame in found)
    assert one == many
