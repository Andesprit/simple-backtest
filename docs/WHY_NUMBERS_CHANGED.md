# Why your numbers changed

The new version is not broken. Your trades and your money are counted with the same rules, or with
rules that were corrected. This page says which numbers move, why, and shows one example you can
run yourself. Find the version you had with `pip show simple-backtest`.

## From 0.5.0: only alpha, and only with a risk-free rate

Alpha says how much you earned beyond what the market gave you. It ignored `risk_free_rate`, so
money lying in cash looked like skill. Now it counts only what you earned above that rate.

| Example, risk-free rate 4% | 0.5.0 | Now |
| --- | ---: | ---: |
| Alpha of a moving-average rule | -0.15 | **-2.90** |
| Alpha of buying and holding a part | -0.48 | **-1.80** |
| Final value, Sharpe, beta, and the other 16 numbers | same | same |

By hand: the rule follows 30% of the market (beta 0.30), so 70% of its money should have earned
the 4% (3.92% as a sum of days). That is 0.70 x 3.92 = 2.75 of alpha it never made: -0.15 - 2.75 =
-2.90.

With a risk-free rate of 0, the default of `BacktestConfig()`, nothing changes.
`BacktestConfig.default()` uses 2%, so there it does. We compared 432 results of 0.5.0 with this
version, over three fill prices, three kinds of fees, three
strategies, and buying and holding. No other number moved.

## From 0.3.0, the last version on PyPI: more numbers move

These corrections came with 0.4.0 and 0.5.0, but many people will meet them only now.

| Same example | 0.3.0 | Now | Why |
| --- | ---: | ---: | --- |
| Time invested, moving average | 2.90% | **44.90%** | It counted days with a trade. Now it counts days with a position. |
| Time invested, buy and hold | 0.14% | **100.00%** | The same. |
| Trades, buy and hold | 2 | **1** | The last day no longer sells by itself. Set `final_liquidation=True` to sell. |
| Final value, buy and hold | 8,607.80 | **8,646.13** | No forced sale, no fee for it, and the last day is valued at its close. |
| Average win, moving average | 640.69 | **635.43** | The fee of the purchase now belongs to the trade. |
| Profit factor, moving average | 0.87 | **0.84** | The same. |
| Volatility, moving average | 8.34 | **8.48** | A year has as many days as your data has, 261 here, not always 252. |
| Sortino ratio, buy and hold | -0.74 | **-0.61** | It now uses the standard formula for downside risk. |
| Alpha, moving average | -0.12 | **-2.90** | See above. |
| Final value, moving average | 9,409.22 | 9,409.22 | The trades are the same. |

A Sortino ratio with no losing day is now empty (`NaN`) in place of a number. The
[changelog](../CHANGELOG.md) lists every change with the settings that bring an old behaviour back.

### What stops with an error, and the line that fixes it

We ran every example of the 0.3.0 page on PyPI and 37 other common calls with both versions.
The examples all run. These calls need a change:

| Before | Now | Change |
| --- | --- | --- |
| A strategy needs more history than `lookback_period` | It made no trade and said nothing. Now it stops. | `BacktestConfig.default(lookback_period=60)`, at least the longest window |
| The same in a search, as in the 0.3.0 example | Versions that need more history are left out, with a warning | The same line |
| Your `predict()` raises an error | It was swallowed. Now it stops and names the day. | Fix the error, or `BacktestConfig(error_policy="continue")` |
| `predict()` returns `{"signal": "hold"}` alone | It stops. | `return self.hold()` |
| `BacktestConfig(enable_caching=True)` | It stops: the setting is gone. | Delete `enable_caching` |
| `simple_backtest.utils.caching` | Gone, with no replacement. | Delete the import |
| `calculate_exposure_time(...)` | Gone. | `result.metrics["exposure_time"]` |
| `trade["positions"]` | Not recorded by default. | `BacktestConfig(record_position_snapshots=True)` |

These keep running and give something else:

| Before | Now |
| --- | --- |
| `metric="max_drawdown"` put the largest fall first | The smallest fall comes first. |
| Walk-forward gave one row for each version | One row for each of three test periods, with the winner of its training period |
| `portfolio_values` began on the first trading day | It begins one bar earlier, with the starting money. |
| Trading dates could round to the next bar outside | No trade falls outside the dates you give. |
| `execution_price="vwap"` | The same prices, with a warning. Write `"typical"`. |

## If you ran the unreleased code from GitHub with `cash_rate`

- A strategy that only earns interest had a Sharpe ratio made of rounding noise, sometimes in the
  trillions, and it could win a search. It is now 0.
- With `final_liquidation=True` the buy-and-hold comparison missed the interest of the last bar. In
  the example at 4% interest it ended at 8,001.85 and now ends at 8,003.07. Strategies already got it.
- A strategy that wrote into the data it received could change later prices for itself. It now gets
  a copy.

## Run it yourself

```python
import numpy as np
import pandas as pd
from simple_backtest import Backtest, BacktestConfig, BuyAndHoldStrategy, MovingAverageStrategy

rng = np.random.default_rng(1)
close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, 1500)))
opened = np.r_[100.0, close[:-1]]
prices = pd.DataFrame(
    {
        "Open": opened,
        "High": np.maximum(opened, close) * 1.002,
        "Low": np.minimum(opened, close) * 0.998,
        "Close": close,
    },
    index=pd.bdate_range("2019-01-01", periods=1500),
)
config = BacktestConfig(
    initial_capital=10_000, lookback_period=50, risk_free_rate=0.04, parallel_execution=False
)
run = Backtest(prices, config).run([MovingAverageStrategy(10, 50, 70), BuyAndHoldStrategy(70)])
for name in run.list_strategies():
    print(name)
    for key, value in run.get_strategy(name).metrics.items():
        print(f"  {key:22s} {value:12.2f}")
```
