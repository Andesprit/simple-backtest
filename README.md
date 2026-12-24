# Simple Backtest

[![CI](https://github.com/Andesprit/simple-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/Andesprit/simple-backtest/actions/workflows/ci.yml)

Test a trading rule on past prices, in Python. You get one page that shows what would have
happened, compares it with buying and holding, and says when the result is probably luck.

[![Top of a report: the verdict "Not proven", the numbers beside buying and holding, and the account over time](https://raw.githubusercontent.com/Andesprit/simple-backtest/main/docs/report.png)](https://simple-backtest.andesprit.com/report.html)

This report is real library output on daily Bitcoin prices. [Open it](https://simple-backtest.andesprit.com/report.html).

## Start

```bash
pip install simple-backtest
python -m simple_backtest --open               # a report on invented prices
python -m simple_backtest prices.csv --open    # a moving-average rule on your prices
```

Python 3.10 or newer. The file is a CSV with a date column and Open, High, Low, Close, as most
data sellers export it. Commas in the numbers, time zones, missing days, and doubled days are
fine: it tells you what it changed. A price jump that looks like a stock split stops with a question.

## Your own rule

Return what you want to hold at the end of each bar: 1 is all in, 0 is out, -1 is short. The
library trades it on the next bar and pays the costs.

```python
from simple_backtest import Backtest, BacktestConfig, VectorStrategy, read_prices

class Trend(VectorStrategy):
    def signals(self, data):
        close = data["Close"]
        return (close > close.rolling(100).mean()).astype(float)

prices = read_prices("prices.csv")   # or any DataFrame with a date index
config = BacktestConfig(initial_capital=10_000, lookback_period=100, slippage_bps=5)
results = Backtest(prices, config).run([Trend()])

results.report("report.html")
```

The best thing the report can say is "Holds up so far." We
[tested that verdict](https://github.com/Andesprit/simple-backtest/blob/main/docs/VERDICT_STUDY.md) on
markets where the truth is known.

The report is one HTML file. It opens without internet, prints cleanly, and works on a phone.

## Many versions

```python
from simple_backtest import GridSearchOptimizer, VectorStrategy

class Cross(VectorStrategy):
    def __init__(self, fast=10, slow=50):
        super().__init__()
        self.fast, self.slow = fast, slow

    def signals(self, data):
        close = data["Close"]
        return (close.rolling(self.fast).mean() > close.rolling(self.slow).mean()).astype(float)

search = GridSearchOptimizer(verbose=False).optimize(
    prices, config, Cross, {"fast": list(range(2, 40)), "slow": list(range(40, 100, 2))}
)
best = Cross(int(search.fast[0]), int(search.slow[0]))
Backtest(prices, config).run([best]).report("best.html", search=search)
```

A search like this takes about a second or less; [PERF.md](https://github.com/Andesprit/simple-backtest/blob/main/PERF.md)
has the measurements. Give the search to the report. It counts every version you tried and
marks the winner down for it.

## A result you can check by hand

```python
import pandas as pd
from simple_backtest import Backtest, BacktestConfig, BuyAndHoldStrategy

data = pd.DataFrame(
    {
        "Open": [100.0, 100.0, 100.0, 100.0, 100.0],
        "High": [130.0, 130.0, 130.0, 130.0, 130.0],
        "Low": [90.0, 90.0, 90.0, 90.0, 90.0],
        "Close": [100.0, 110.0, 120.0, 115.0, 125.0],
    },
    index=pd.date_range("2024-01-01", periods=5),
)
config = BacktestConfig.zero_commission(
    initial_capital=1000, lookback_period=1, parallel_execution=False
)
strategy = BuyAndHoldStrategy(shares=1)
result = Backtest(data, config).run([strategy]).get_strategy("BuyAndHold")
print(f"Final value: ${result.metrics['final_value']:.2f}")
print(f"Total return: {result.metrics['total_return']:.2f}%")
```

```text
Final value: $1025.00
Total return: 2.50%
```

One share is bought at the second bar's open, for $100. The other $900 plus that share at the
last close of $125 makes $1,025.

## What it covers

- One instrument per test, long or short, paid with your own money. Stocks, ETFs, and spot crypto fit.
- Fees, spread, slippage, volume limits, stop-losses, interest on cash, and the cost of borrowing shorts.
- Rules written bar by bar or for the whole history at once.
- Grid search, random search, and walk-forward tests.

It does not cover futures, options, leverage, margin calls, taxes, or portfolios of several
instruments. It has no price data, connects to no broker, and places no orders. A good result
on past prices does not promise a future one.

## Documentation

- [Guide](https://github.com/Andesprit/simple-backtest/blob/main/docs/GUIDE.md): the report, strategies, shorts and stops, optimizers, costs, timing, metrics
- [Simulation scope](https://github.com/Andesprit/simple-backtest/blob/main/docs/SIMULATION_SCOPE.md): what the numbers mean and what they leave out
- [Reproducible research](https://github.com/Andesprit/simple-backtest/blob/main/docs/REPRODUCIBLE_RESEARCH.md): seeds, walk-forward reports, JSON exports
- [Ten notebooks](https://github.com/Andesprit/simple-backtest/tree/main/notebooks), from first steps to machine learning
- [Why your numbers changed](https://github.com/Andesprit/simple-backtest/blob/main/docs/WHY_NUMBERS_CHANGED.md), if you come from an older version
- [Changelog](https://github.com/Andesprit/simple-backtest/blob/main/CHANGELOG.md)

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy simple_backtest
uv run python scripts/smoke_notebooks.py       # needs --extra notebooks
uv run python scripts/benchmark_search.py      # speed
uv run python scripts/make_website_report.py   # the report on the website
```

Bugs and ideas: [issues](https://github.com/Andesprit/simple-backtest/issues). License: [MIT](https://github.com/Andesprit/simple-backtest/blob/main/LICENSE).
