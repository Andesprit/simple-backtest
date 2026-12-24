# Guide

Everything the library does, by topic. For the first steps, see the [README](../README.md).
The limits of the simulation are in [Simulation scope](SIMULATION_SCOPE.md).

## Your price file

```python
from simple_backtest import read_prices

prices = read_prices("prices.csv")
```

The file needs a date and Open, High, Low, Close, in any order and letter case; Volume is
optional. Files with commas, semicolons, or tabs work, and so do numbers like `1,234.56`, `1.234,56`,
and `$12.50`. What happens to real-life data:

| In the file | What the library does |
| --- | --- |
| Two rows for one day | Keeps the last one and says so. |
| Empty or unreadable rows | Leaves them out and says how many and where the first one is. |
| Missing days | Nothing trades on them. It names the longest hole. |
| Times with a time zone | Whole days keep their day. Other times become UTC. |
| Date and time in two columns | Puts them together. |
| Two instruments in one file | Stops and names them. |
| A jump like a stock split | Corrects it with an `Adj Close` column if there is one. If not, it stops and asks. |
| A price above the high or below the low | Stops and names the worst day. |

Answer the split question with `read_prices("prices.csv", splits={"2020-08-31": 4})` for four new
shares for each old one, or with `splits={}` when the move was real. On the command line use
`--split 2020-08-31=4` or `--no-split`.

## The report

```python
results = Backtest(data, config).run([strategy])
report = results.report("report.html", subject="Bitcoin", currency="$")
print(report.verdict)
```

The page is one HTML file with no outside links to load. In a notebook, `results.report()`
shows it inline. With several strategies it shows the best by Sharpe ratio, says that it was
picked, and lists the others; use `strategy="name"` to choose.

If the settings came from an optimizer, pass the search too. The page then counts every
version that was tried:

```python
search = GridSearchOptimizer().optimize(data, config, Crossover, {"fast": [5, 10, 20], "slow": [50, 100]})
best = Crossover(int(search.fast[0]), int(search.slow[0]))
Backtest(data, config).run([best]).report("report.html", search=search)
```

What each question means:

| Question | How it is answered |
| --- | --- |
| Did it see the future? | The end of the history is hidden up to 100 times. An earlier decision must not change. For per-bar strategies the engine itself never shows later bars. Three things cannot be tested that way: a column you prepared, prices the strategy brings with it (a notebook variable, a constructor argument, a file), and a model trained before the test. They fail when they fit the next price move too well, and are marked "not checked" otherwise. Columns the strategy does not use do not count. |
| Was it better than doing nothing? | Against buying once and holding, with the same money and costs. |
| Could luck do the same? | The same trades are moved to up to 2,000 other starting days. A pass needs 1% or fewer to do as well. The best of several versions had several chances to be lucky, so it must also beat the luckiest of them; versions that trade alike count for less. Without a search, the answer says how many versions you may have tried before luck explains the result. |
| Was it tuned to the past? | The Sharpe ratio is marked down for the number of versions tried (deflated Sharpe ratio). A search also gets the chance that its winner lands in the worse half on unseen data (probability of backtest overfitting). Without a search, a pass needs a result that survives 1,000 tries. |
| Are there enough trades? | 30 closed trades or more. |
| Does it live off a few trades? | The best 5% of trades are taken out. |
| Did it work all along? | Both halves of the history must make money. |
| Would higher costs kill it? | Costs are raised until the profit is gone. A pass needs at least three times your costs. |

One leak no program can find: a single number you chose after looking at these same prices, such
as a level or a window. Count it as a version you tried.

When the answer is "Not proven.", the page also says what would have to be true: how many more
years like these, how much lower the costs, or how much more growth. `report.needs` holds the
sentence. Each number is computed from the result alone and assumes that the coming years pay the
same; if the result was luck, they will not.

These limits are common rules of thumb, not proofs. The best verdict the page gives is
"Holds up so far." [How often is the verdict right?](VERDICT_STUDY.md) tests that verdict on
markets where the truth is known.

From the command line, `python -m simple_backtest prices.csv --window 100 --open` tests a
moving-average rule on your own file. Without a file it uses invented prices.

## Check for look-ahead

```python
from simple_backtest import check_lookahead

check = check_lookahead(strategy, data)
print(check.passed, check.first_change)
```

It works for `VectorStrategy`, where `signals()` receives the whole table. It finds decisions
that change when later prices are hidden. `passed` is `None` when nothing is proven, and `reason`
says why: for example, the strategy reads a price table of its own (`check.brought`). It cannot
find a column that was already wrong when you loaded it; the report looks for those in its own way.

## Supported Assets

Works with one OHLC(V) price series at a time. The accounting model supports
cash-funded spot instruments, held long or short but never both at once. Shorts
are fully collateralized: short value cannot exceed account equity when opened,
and an optional borrow fee is charged per bar. It does not model margin calls,
leverage, contract multipliers, funding, or FX conversion.

| Asset Type | Support | Notes |
|------------|---------|-------|
| 📈 **Stocks** | ✅ Supported | Long or short; fractional or whole shares |
| ₿ **Spot crypto** | ✅ Supported | Long or short fractional units; no funding mechanics |
| 📊 **ETFs** | ✅ Supported | Same accounting as stocks |
| 💱 **Forex** | ⚠️ Price signals only | No lots, leverage, rollover, or currency conversion |
| 🛢️ **Commodities** | ⚠️ Price signals only | No physical/contract mechanics |
| 📉 **Futures** | ❌ Accounting unsupported | No margin, multipliers, expiry, or roll logic |
| 📊 **Options** | ❌ No | Requires Greeks, strikes, expiration |

## Creating a Custom Strategy

Implement your own strategy by inheriting from `Strategy` and defining the `predict()` method:

```python
from simple_backtest import Strategy

class MyStrategy(Strategy):
    """Custom trading strategy."""

    # The engine and optimizers reject configurations with shorter lookbacks.
    required_history = 20

    def __init__(self, threshold=100, name=None):
        super().__init__(name=name or "MyStrategy")
        self.threshold = threshold

    def predict(self, data, trade_history):
        """Generate trading signal.

        Args:
            data: OHLCV DataFrame with lookback window
            trade_history: List of past trades

        Returns:
            Dict with keys: signal ("buy"/"hold"/"sell"), size, order_ids
        """
        current_price = data['Close'].iloc[-1]

        # Simple logic: buy below threshold, sell above
        if current_price < self.threshold and not self.has_position():
            return self.buy(10)  # Buy 10 shares
        elif current_price > self.threshold * 1.2 and self.has_position():
            return self.sell_all()  # Sell all positions
        else:
            return self.hold()  # Do nothing
```

**Strategy Helper Methods:**
- `self.has_position()` - Check if holding any long or short position
- `self.get_position()` - Get current share count (negative when short)
- `self.get_cash()` - Get available cash
- `self.get_portfolio_value()` - Get total portfolio value
- `self.buy(shares)` - Return buy signal
- `self.sell(shares)` - Return sell signal
- `self.sell_all()` - Sell all positions
- `self.buy_percent(percent)` - Buy shares worth % of portfolio
- `self.buy_cash(amount)` - Buy shares worth specific amount
- `self.buy_budget(amount)` - Spend at most this amount, including fees and slippage
- `self.short(shares)` - Return short-sale signal
- `self.cover(shares)` / `self.cover_all()` - Buy back shorted shares
- `self.short_budget(amount)` - Short at most this value, including fees and slippage

`buy()`, `buy_percent()`, `buy_cash()`, `buy_budget()`, `short()`, and
`short_budget()` accept `stop_loss=`, a fraction of the entry fill price.

## Configuration Presets

Quick configurations for common scenarios:

```python
from simple_backtest import BacktestConfig

# Zero commission (for testing)
config = BacktestConfig.zero_commission(initial_capital=10000)

# Dense bar-data preset (not a latency/order-book HFT simulator)
config = BacktestConfig.high_frequency(initial_capital=100000)

# Swing trading (longer lookback, typical retail commission)
config = BacktestConfig.swing_trading(initial_capital=10000)

# Low percentage commission preset (0.01%)
config = BacktestConfig.low_commission(initial_capital=10000)
```

## Comparing Multiple Strategies

```python
from simple_backtest import (
    Backtest,
    BacktestConfig,
    MovingAverageStrategy,
    BuyAndHoldStrategy,
    DCAStrategy
)

# Create strategies
strategies = [
    MovingAverageStrategy(short_window=10, long_window=30, shares=10),
    BuyAndHoldStrategy(shares=50),
    DCAStrategy(investment_amount=500, interval_days=30)
]

# Run backtest
config = BacktestConfig.default(initial_capital=10000)
backtest = Backtest(data, config)
results = backtest.run(strategies)

# Compare strategies
comparison = results.compare()
print(comparison)

# Get best strategy
best = results.best_strategy('sharpe_ratio')
print(f"Best: {best.name} (Sharpe: {best.metrics['sharpe_ratio']:.2f})")

# Visualize
results.plot_comparison().show()
```

## Short Selling and Stop-Loss Orders

```python
from simple_backtest import BacktestConfig, Strategy

class FadeTheRally(Strategy):
    required_history = 20

    def predict(self, data, trade_history):
        close = data["Close"]
        stretched = close.iloc[-1] > close.mean() * 1.05
        if stretched and not self.has_position():
            # Short 50% of equity; cover if price rises 3% above the fill.
            return self.short_budget(self.get_portfolio_value() * 0.5, stop_loss=0.03)
        if not stretched and self.get_position() < 0:
            return self.cover_all()
        return self.hold()

config = BacktestConfig.default(short_borrow_rate=0.02)  # 2% a year on short value
```

A short sale adds its proceeds to cash and the position is valued as a
liability, so equity falls when the price rises. A new short is rejected with
`insufficient_equity` when total short value would exceed account equity. Long
and short positions cannot be held together: buying while short, or shorting
while long, is rejected with `opposite_position`. There are no margin calls, so
a short held through a very large rise can leave equity negative.

A stop closes the whole position on the first bar that trades through the stop
price. It fills at the stop price, or at the bar's open when the bar gaps beyond
it, and then pays the configured spread, slippage, and commission. One stop
protects the net position: a later entry with `stop_loss=` replaces it, and an
entry without one leaves it unchanged. With `execution_price="open"` a stop can
fire on its own entry bar; with any other execution price the entry happens
after that bar's range. Stop exits are marked `stopped_out` in trade records
and order outcomes.

## Fast Path for Signal-Based Strategies

When a rule can be written as "the position I want on every bar", inherit from
`VectorStrategy` and return all positions in one call. The engine then only
visits bars where an order or a stop happens.

```python
import numpy as np
from simple_backtest import Backtest, BacktestConfig, VectorStrategy

class Crossover(VectorStrategy):
    def __init__(self, fast=10, slow=50, stop_loss=None, name=None):
        super().__init__(name=name or f"Cross_{fast}_{slow}", stop_loss=stop_loss)
        self.fast = fast
        self.slow = slow
        self.required_history = slow  # warm-up rows the indicators need

    def signals(self, data):
        close = data["Close"]
        # 1 = fully long, -1 = fully short, 0 = flat; fractions scale the position.
        return np.sign(close.rolling(self.fast).mean() - close.rolling(self.slow).mean())

strategies = [Crossover(fast, slow, stop_loss=0.05) for fast in (5, 10, 20) for slow in (50, 100)]
results = Backtest(data, BacktestConfig.default(lookback_period=100)).run(strategies)
print(results.compare())
```

A row's value is decided with that row's close and filled on the next bar.
Orders are created only when the value changes: the engine closes the current
position and opens the new one at the same bar price, so resizing a position
pays costs on all of it. After a stop the strategy stays flat until the value
changes again. Missing values count as flat. Set `required_history` to the
longest indicator window so `lookback_period` supplies enough warm-up rows,
which matters most in walk-forward folds. Fills, costs, stops, and metrics
use the same accounting as `Strategy`, and both kinds can share one `run()`
call and every optimizer.

The per-bar engine hides future bars from `predict()`. The fast path cannot do
that for `signals()`: compute each row from that row and earlier rows only.
`check_lookahead()` and the report test this for you.
`max_volume_participation` and `on_trade_executed()` are not available on the
fast path.

## Parameter Optimization

Find optimal strategy parameters using built-in optimizers:

```python
from simple_backtest import GridSearchOptimizer, BacktestConfig

# Define parameter space
param_space = {
    'short_window': [5, 10, 15, 20],
    'long_window': [30, 40, 50, 60],
    'shares': [10]
}

# Run optimization
optimizer = GridSearchOptimizer(verbose=True)
results = optimizer.optimize(
    data=data,
    config=BacktestConfig.default(lookback_period=60),
    strategy_class=MovingAverageStrategy,
    param_space=param_space,
    metric='sharpe_ratio'
)

# View top results
print(results.head(5))
```

Searches are fast without any setting. When every version is a `VectorStrategy` with
percentage or flat fees and no volume limit, the optimizer lays out all trades of a version at
once, without a loop over bars; the results equal separate runs. Anything else gets a full run
per version. Those runs are spread over worker processes when that saves time; turn it off with
`parallel_execution=False` or limit it with `n_jobs`.

**Available Optimizers:**
- `GridSearchOptimizer` - Exhaustive search (best for small spaces)
- `RandomSearchOptimizer` - Random sampling (faster for large spaces)
- `WalkForwardOptimizer` - Expanding training windows with chronological out-of-sample folds

Set each strategy's `required_history` to the minimum number of rows its
indicators need. Optimizers record parameter combinations that exceed
`lookback_period` as failed candidates instead of running invalid simulations.
Random search samples without replacement, up to `n_iter` unique combinations;
duplicate parameter values are removed and empty candidate lists are rejected.
Use an explicit `random_state` for reproducible candidate selection. Set
`BacktestConfig(random_seed=42)` and use `self.rng` in stochastic strategies.
`RandomSearchOptimizer(repeats=3, random_state=42)` runs three independently
seeded trials per candidate and includes `trial` and `simulation_seed` columns.
Repeated trials are ranked individually, so inspect their distribution before
choosing parameters. `optimizer.summary` reports attempted evaluations, unique
candidates, failures, and excluded undefined objectives.

`WalkForwardOptimizer.optimize()` still returns a chronological DataFrame.
Use `optimize_report()` for selected parameters, strategy and benchmark equity,
trades, and diagnostics for each fold. Every test fold starts with fresh initial
capital and empty positions; aggregate metrics summarize independent folds and
do not represent a continuous portfolio.

See the executable [research guide](REPRODUCIBLE_RESEARCH.md) for seeded
experiments, detailed walk-forward reports, and JSON exports.

## Custom Commission Models

Create custom commission structures:

```python
from simple_backtest import Commission

class TieredWithMinimum(Commission):
    """Tiered commission with minimum fee."""

    def __init__(self):
        super().__init__(name="TieredMin")

    def calculate(self, shares, price):
        trade_value = shares * price

        if trade_value < 1000:
            commission = max(trade_value * 0.002, 1.0)  # 0.2%, min $1
        elif trade_value < 10000:
            commission = trade_value * 0.001  # 0.1%
        else:
            commission = trade_value * 0.0005  # 0.05%

        return commission

# Pass custom behavior explicitly to Backtest
from simple_backtest import Backtest, BacktestConfig

config = BacktestConfig.default(
    commission_type="custom",
    commission_value=0.0,
)
backtest = Backtest(data, config, commission_calculator=TieredWithMinimum())
results = backtest.run([strategy])
```

Custom commission callbacks must be deterministic and side-effect free because
the engine evaluates them for benchmark affordability as well as strategy fills.
Budget sizing uses bisection and requires total cost (quantity times price plus
commission) to be nondecreasing with quantity. The built-in fee models satisfy
this requirement.

For a custom execution price, set `execution_price="custom"` and pass
`execution_price_extractor=` to `Backtest`. Strategy exceptions raise with
strategy/date/stage context by default; use `error_policy="continue"` only when
you intentionally want structured diagnostics in `StrategyResult.errors`.

## Execution and Timing Assumptions

Signals receive only rows strictly before the execution bar. Inside `predict()`,
portfolio valuation and the `buy_cash()` / `buy_percent()` sizing helpers use the
last available close. They never use the execution bar's price. These helpers
produce fixed share quantities: price gaps, fees, or slippage can make an order
unaffordable, in which case it is rejected. Trade callbacks receive completed fills. Orders fill at the
configured bar price (`open`, `close`, `typical`, or `custom`). The legacy
`vwap` option remains as a deprecated alias for the OHLC typical price
`(high + low + close) / 3`; one OHLCV bar is not enough to calculate true VWAP.

Use `buy_budget(amount)` to request a spending cap instead of a fixed quantity.
The engine sizes it at execution, including commission, spread, and slippage,
without exposing the execution price to `predict()`. Cash and volume limits can
reduce the fill. DCA uses budget orders, so its `investment_amount` now includes
fees and can invest the remaining cash without an avoidable rejection.

`StrategyResult.order_outcomes` records each non-hold attempt with its requested
shares or budget, filled shares, `filled` / `partial` / `rejected` status, and a
reason such as `insufficient_cash`, `insufficient_shares`, `insufficient_equity`,
`opposite_position`, `zero_volume`, `volume_limit`, or `zero_size`. Rejections are ordinary execution outcomes;
invalid predictions and callback failures follow `error_policy` and appear in
`errors` when continuing is enabled.

Execution realism is deterministic and opt-in:

```python
config = BacktestConfig.default(
    slippage_bps=5,                 # adverse to both buys and sells
    spread_bps=10,                  # half-spread applied in each direction
    max_volume_participation=0.05,  # at most 5% of the execution bar's volume
    final_liquidation=True,         # attempt to close on the final bar
)
```

When volume participation caps an order, only the capped quantity is filled and
the unfilled remainder is cancelled; the engine does not maintain resting
orders. `final_liquidation=False` is the default, so open positions remain
marked to the final close. Enabling it applies the same cost and volume rules to
both strategies and the benchmark.

Equity is marked at each bar's Close, independently of the chosen execution
price. `portfolio_values` starts with a cash-only baseline at the timestamp of
the last bar before trading. `returns` therefore includes the first trading
bar's costs and price movement. The baseline is excluded from exposure time.
Only bars inside the requested trading interval can execute orders.

Trade records contain cash and `total_shares` after each fill. Set
`record_position_snapshots=True` to also include the full `positions` dictionary
in each trade. This optional detail can require quadratic storage for strategies
that accumulate many lots; the default keeps records compact.

Annualized metrics infer observations per year from the data's timestamp span.
For short, irregular, or mixed-frequency data, set `periods_per_year`
explicitly. DCA intervals are measured from successful fills, not rejected or
zero-sized attempts.

## Logging Control

Control framework verbosity:

```python
from simple_backtest.utils import setup_logging, disable_logging, enable_debug_logging
import logging

# Default: WARNING level (minimal output)

# For verbose output during optimization
setup_logging(level=logging.INFO)

# For debugging issues
enable_debug_logging()

# To suppress all output
disable_logging()
```

## Performance Metrics

The framework calculates 20+ metrics automatically:

Sortino uses the root mean square shortfall below the periodic risk-free target,
including zero shortfalls for observations above target. With no downside its
denominator is zero and the ratio is `NaN`. Optimizer rankings and best/worst
selection exclude undefined (`NaN`) objectives; selection raises if all values
are undefined. Legitimate infinite metrics, such as profit factor with gains
and no losses, remain rankable.

### Returns
- Total Return (%)
- CAGR (Compound Annual Growth Rate)

### Risk Metrics
- Volatility (annualized standard deviation)
- Sharpe Ratio (risk-adjusted return)
- Sortino Ratio (downside risk-adjusted return)
- Calmar Ratio (return vs max drawdown)
- Max Drawdown (%)
- Max Drawdown Duration

### Trade Statistics
- Total Trades
- Win Rate (%)
- Profit Factor
- Trade Expectancy
- Average Win / Average Loss

### Benchmark Comparison
- Alpha (excess return vs benchmark)
- Beta (correlation with benchmark)
- Information Ratio
