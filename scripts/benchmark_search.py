"""Time a parameter search over ten years of daily bars.

Reports processor time, the best of several rounds, so other programs disturb it less.
Point PYTHONPATH at another copy of the package to compare versions.
"""

import argparse
import time

import numpy as np
import pandas as pd

from simple_backtest import BacktestConfig, GridSearchOptimizer, MovingAverageStrategy

try:
    from simple_backtest import VectorStrategy
except ImportError:  # 0.5.0 and earlier
    VectorStrategy = None


def prices(rows: int = 2520) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.012, rows)))
    opened = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, rows))
    return pd.DataFrame(
        {
            "Open": opened,
            "High": np.maximum(opened, close) * 1.004,
            "Low": np.minimum(opened, close) * 0.996,
            "Close": close,
        },
        index=pd.bdate_range("2015-01-01", periods=rows),
    )


def best(strategy_class, space, rounds: int) -> tuple[float, int]:
    config = BacktestConfig(
        initial_capital=100_000, lookback_period=200, slippage_bps=5, parallel_execution=False
    )
    data, times, count = prices(), [], 0
    for _ in range(rounds):
        started = time.process_time()
        count = len(
            GridSearchOptimizer(verbose=False).optimize(data, config, strategy_class, space)
        )
        times.append(time.process_time() - started)
    return min(times), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    space = {"short_window": [5, 10], "long_window": [50, 200], "shares": [500]}
    seconds, count = best(MovingAverageStrategy, space, args.rounds)
    print(f"bar by bar    {seconds / count * 1000:8.3f} ms a test")

    if VectorStrategy is None:
        return

    class Crossover(VectorStrategy):
        def __init__(self, fast, slow, stop_loss=None):
            super().__init__(stop_loss=stop_loss)
            self.fast, self.slow = fast, slow

        def signals(self, data):
            close = data["Close"]
            fast, slow = close.rolling(self.fast).mean(), close.rolling(self.slow).mean()
            return (fast > slow).astype(float)

    slow = list(range(60, 200, 7))
    fast = list(range(2, 2 + max(1, args.tests // len(slow))))
    for label, stops in (("vector", [None]), ("vector + stop", [0.05])):
        space = {"fast": fast, "slow": slow, "stop_loss": stops}
        seconds, count = best(Crossover, space, args.rounds)
        print(
            f"{label:13s} {seconds / count * 1000:8.3f} ms a test, {count} tests in {seconds:.2f} s"
        )


if __name__ == "__main__":
    main()
