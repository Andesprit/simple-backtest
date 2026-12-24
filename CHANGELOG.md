# Changelog

All notable user-facing changes are documented here.

## [0.6.0] - 2026-12-24

Results that differ from an older version are explained, with an example, in
[Why your numbers changed](docs/WHY_NUMBERS_CHANGED.md).

### Added

- "What would have to be true?": when the verdict is "Not proven.", the report, the command line,
  and `report.needs` say how many more years, how much lower costs, or how much more growth it
  would take, computed from the result.
- `read_prices("prices.csv")` reads price files as people get them: commas and currency signs
  in numbers, European numbers, time zones, doubled days, and empty rows. It warns about what
  it changed, names long holes, and stops with a question at a jump that looks like a stock split.
- `scripts/verdict_study.py` measures how often the report's headline is right on markets where
  the truth is known.
- `results.report("report.html")`: one HTML page with a verdict, the account against
  buying and holding, eight questions about trust, a ledger that adds up to the cent,
  the worst falls, every trade, and every assumption. It needs no internet.
- `python -m simple_backtest [prices.csv]` makes that report from the command line.
- `check_lookahead()` finds a `VectorStrategy` that uses later prices.
- Optimizer results carry the chance that the winner fails on unseen data in
  `attrs["search"]["overfitting"]`.
- Result metadata of cash: `cash_flows` holds interest and borrow fees.
- Short selling: `Strategy.short()`, `cover()`, `cover_all()`, and
  `short_budget()`, with matching `Portfolio.execute_short()` and
  `execute_cover()`. Shorts are fully collateralized by account equity and
  `BacktestConfig(short_borrow_rate=...)` charges an optional borrow fee.
- Interest on idle cash: `BacktestConfig(cash_rate=...)` credits positive cash
  at each bar close, from a fixed annual rate or the name of a data column
  holding each bar's annual rate (for example T-bill yields).
- Stop-loss orders: entry helpers accept `stop_loss=`, a fraction of the fill
  price. Stops fill at the stop price or at the open on a gap, and mark trades
  and order outcomes with `stopped_out`.
- `VectorStrategy`, a fast path for strategies that return their wanted position
  for every bar in one call. It supports shorts and stops, shares `run()` and
  the optimizers with per-bar strategies, and is tested for equal results
  against the per-bar engine.

### Fixed

- A pass on the luck question now says how many versions you may have tried before luck explains the
  result. The report cannot see tries you do not mention.
- The best of a few worthless strategies was too often told "Holds up so far.": in 30 rising years
  about 5 in 100, because the luck question did not count the tries. It now does, and it asks
  every strategy for 1% (was 5% without a search). The price: a clear real edge found by a search of
  1,000 is confirmed about 40 times in 100, not 67. Strategies compared in one run must survive
  1,000 tries, like a single one.
- The report said "Holds up so far." about a rule that read tomorrow's price from a table outside
  the strategy: a notebook variable, a constructor argument, a function, or its own memory of the
  first run. It now fails when the positions fit the next price move too well, and says "not
  checked" about every price table, data file, or trained model a rule brings with it.
- `check_lookahead()` hides the end of the history up to 100 times (was 16), so a leak on one day
  in forty no longer slips through. Slow strategies still get 16.
- The rolling charts counted 252 bars a year for all data, so hourly prices looked far calmer than
  they were. They now use the year and the risk-free rate of the run, like the other numbers.
- The report says how many orders were refused and why. A rule whose orders were all refused only
  got "It never traded."
- A file with two instruments mixed their prices. It now stops and names them.
- Reading a price file no longer prints a deprecation warning with pandas 3.
- Dates and times in separate columns, and the three header lines of yfinance files, are read.
- A 3-for-2 split is asked about too, and `Backtest` warns about a jump like a split in a table
  that did not come from `read_prices()`.
- `WalkForwardOptimizer(0.7, optimizer, False)`, the order of 0.3.0, works again; `n_splits` is
  given by name.
- A strategy that earned only cash interest got a huge Sharpe ratio from rounding noise
  and could win a search. It is now 0.
- The report called a strategy safe when a ready-made column held tomorrow's price. It now
  catches such a column, and says "not checked" about every other column you prepared.
- The report asks more before it says "Holds up so far.": without a search it must survive
  1,000 tries (was 100), and the winner of a search needs an 80% chance to beat cash (was 50%)
  to avoid "Probably luck."
- Minute data no longer warns about a gap every night.
- Alpha now uses the configured risk-free rate.
- A strategy that edits its data window can no longer change the engine's prices.
- The benchmark earns the last bar's interest after a final liquidation, like strategies do.

### Changed

- Searches over `VectorStrategy` classes lay out all trades at once, without a loop over bars.
  Results equal separate runs.
- Searches over bar-by-bar strategies use worker processes when `parallel_execution` is on and
  the work is longer than a second.
- Error messages about prices are one or two sentences, with one fix.
- The reference part of the README moved to `docs/GUIDE.md`.
- `has_position()` is true for short positions and `get_position()` is negative
  when short. Trade statistics count a `cover` as a closed trade.
- Order outcomes include `stopped_out` and the new rejection reasons
  `insufficient_equity` and `opposite_position`.
- The benchmark is valued in one vectorized step. Only bars that execute an
  order have their execution price validated.
- CAGR is -100% when final equity is zero or negative.

## [0.5.0] - 2026-09-22

### Fixed

- Sortino uses root mean square shortfall across all observations rather than
  the sample standard deviation of negative returns.
- Strategy portfolio helpers and sizing use the prior close, preventing execution
  prices from leaking into predictions. Fills still use the configured price.
- Equity uses each bar's close for both strategies and the benchmark.
- First-bar costs and returns are included in drawdown and risk calculations.
- Invalid predictions cannot execute under `error_policy="continue"`.
- Date bounds select only bars within the requested interval and reject empty intervals.
- Trade notifications copy only the new record instead of the complete history.
- The ML tutorial now supplies enough history to train, excludes the unknown final
  training label, and asserts that models are trained.

### Changed

- DCA invests a total budget including fees, sized at the execution price.
- Sortino is undefined (`NaN`) when downside deviation is zero. Rankings exclude
  undefined objectives, and best/worst selection rejects all-undefined inputs.
- Random searches sample unique candidates without replacement; both search
  implementations deduplicate parameter values and reject empty candidate lists.
- `portfolio_values` now includes starting cash at the last timestamp before
  trading. `returns` includes the first trading bar; exposure excludes the baseline.
- Trade records include `total_shares`. Full `positions` snapshots are now opt-in:
  set `BacktestConfig(record_position_snapshots=True)` or pass that keyword to
  `Portfolio` to retain the earlier trade-record detail.
- `buy_cash()` and `buy_percent()` produce quantities using the prior close.
  Execution gaps and costs may cause those fixed-quantity orders to be rejected.
- Releases must pass the complete reusable CI workflow, including notebook
  execution, and publish its validated distributions without rebuilding them.

### Added

- `Strategy.buy_budget()` and structured order outcomes for fills, partial fills,
  and normal rejections, separate from strategy execution errors.
- Explicit repeated random-search trials, local seeded strategy RNGs, and
  attempted/unique/successful/failed evaluation counts.
- Detailed walk-forward reports with per-fold equity, trades, selected parameters,
  benchmarks, and aggregate statistics under explicit reset-per-fold accounting.
- Experiment provenance and versioned JSON exports for backtest results,
  parameter searches, and walk-forward reports.
- Generated cash, quantity, FIFO cost, and equity conservation tests across
  fee models, volume constraints, partial sales, and liquidation policies.
- An offline README quick start checked against its documented output.
- Real execution of all six notebooks with deterministic synthetic data in CI.
- A repeatable accumulation benchmark and regression coverage for timing,
  valuation, boundaries, rejected predictions, and history copying.

### Migration notes

- DCA's `investment_amount` is now the total spending cap, including fees.
  Use `buy_budget()` for cash-capped orders; `buy_cash()` still fixes quantity
  using the prior close.
- Equity has one extra pre-trading cash observation. Align per-bar analytics
  with `returns`, which now includes the first trading bar.
- Enable `record_position_snapshots=True` if consuming `positions` in trades.
- Handle `NaN` Sortino values when there is no downside. Rankings omit undefined
  objectives; selecting from all-undefined values raises an error.
- Random searches no longer repeat candidates implicitly. Use `repeats=` for
  independent trials and `self.rng` with `random_seed` for reproducible strategies.
- Walk-forward folds reset cash and positions; their aggregate report describes
  independent tests, not a continuously funded portfolio.

## [0.4.0] - 2026-07-28

### Added

- Deterministic adverse slippage and spread simulation through `slippage_bps`
  and `spread_bps`; both default to zero.
- Optional per-order bar-volume caps through `max_volume_participation`.
- An engine-level `final_liquidation` policy applied consistently to strategies
  and the internal benchmark.
- Explicit `Strategy.required_history` validation so optimizers do not rank
  candidates that can never receive enough data.
- Hand-calculated accounting, timing, visualization, notebook, and installed
  wheel verification.

### Changed

- Built-in Buy and Hold and DCA strategies no longer force a final-bar sale.
  Set `final_liquidation=True` when realized end-of-test positions are required.
- Annualization is inferred from observed samples per calendar year. Set
  `periods_per_year` explicitly for short or irregular datasets.
- `execution_price="typical"` now names the OHLC typical-price calculation
  accurately.
- DCA contribution intervals advance only after a purchase actually fills.
- Reusing a seeded `RandomSearchOptimizer` now reproduces its samples.

### Fixed

- Reject the reserved strategy name `benchmark` instead of silently losing
  strategy results.
- Apply configured execution costs and participation constraints consistently
  to strategy and benchmark fills.
- Validate built distributions by importing and running them outside the source
  checkout.

### Deprecated

- `execution_price="vwap"` remains as an alias for `"typical"` through 0.4.x.
  A single OHLC(V) bar cannot provide true VWAP.

### Removed

- The previously exposed caching utility, removed during the reliability
  rewrite after 0.3.0, is not part of the 0.4.0 API.

### Migration notes

- Replace `execution_price="vwap"` with `"typical"`.
- If a built-in strategy must close at the end, set
  `BacktestConfig(..., final_liquidation=True)`.
- Ensure `lookback_period >= strategy.required_history`; for
  `MovingAverageStrategy`, this means at least `long_window`.
