# Simulation scope and release readiness

Simple Backtest is strictly a historical backtesting library. It does not
connect to brokers, route live orders, manage credentials, or autonomously
trade. Those capabilities are intentionally outside the project.

## What 0.6.0 is prepared to claim

- Deterministic, prior-bar strategy evaluation for one cash-funded instrument,
  held long or short.
- Fully collateralized short selling with an optional flat borrow fee, and
  stop-loss exits with an explicit gap rule.
- FIFO position accounting with entry and exit commission allocation.
- Explicit mark-to-market or final-liquidation policy.
- Optional deterministic spread, slippage, and static bar-volume constraints.
- Reproducible optimizers, chronological walk-forward evaluation, and
  consistently annualized metrics.
- Offline tests for numerical accounting, timing, plots, notebooks, packaging,
  and installed-wheel behavior.

These properties make the package suitable for reproducible research and
simulation under its documented assumptions. They do not make a strategy safe
or likely to perform in the future.

## What the simulation does not establish

- Input features are free of look-ahead, survivorship, selection, or corporate
  action bias. The engine hides the execution bar. The report can catch a column
  or outside prices that move with the next price, but it cannot audit how they were made.
- Results survive regime changes, multiple-testing bias, or live market
  microstructure.
- A static basis-point cost and volume cap reproduce queues, latency, partial
  fills across bars, exchange rejections, halts, or order types.
- Taxes, dividends, splits, borrow availability, margin calls, leverage,
  funding, FX conversion, contract multipliers, or multi-asset portfolio
  interactions are modeled.

## Decisions outside this library

Anyone considering real-money activity must independently choose and validate
broker/exchange integrations, position and loss limits, kill switches,
reconciliation, monitoring, incident response, audit trails, security controls,
market-data licensing, and applicable legal, tax, and regulatory obligations.
Simple Backtest neither supplies nor validates those systems.

## Equity and signal timing

`predict()` receives prior bars only. Portfolio helpers use the last visible
close, including the reference price for fixed-quantity sizing. Execution uses
the configured bar price, while reported equity uses that bar's close. Price
gaps and costs can cause a sized order to be rejected for insufficient cash.
An explicit `buy_budget()` instead sizes at execution with a total spending cap
including costs. DCA uses this budget behavior. Order outcomes make ordinary
cash, holdings, and volume rejections visible separately from programming errors.

The equity series includes a cash-only baseline at the last timestamp before
trading, followed by one close valuation per trading bar. This includes entry
costs in first-period returns and drawdowns. The baseline is excluded from
exposure time and is not a trading bar. Date limits constrain actual fills;
neither boundary is rounded to a bar outside the requested interval.

Trade records are compact by default. Full open-position snapshots require
`record_position_snapshots=True` and can use quadratic storage when many lots
accumulate. These snapshots are historical copies, not live portfolio references.

## Short selling, stops, and the fast path

Short value cannot exceed account equity when a short is opened. Nothing forces
a cover afterwards: there are no margin calls, so equity can fall below zero if
the price rises far enough. `short_borrow_rate` charges a flat annual rate on
closing short value at every bar; it does not model hard-to-borrow names,
recalls, or dividends owed on shorted shares.

A stop is checked against each bar's High and Low. It fills at the stop price,
or at the Open when the bar gaps beyond it, plus configured costs. OHLC bars do
not show the order of prices inside a bar, so the engine assumes an open fill
comes before the bar's range and every other fill price comes after it.

`VectorStrategy` receives the whole price table in one call. The engine delays
its signals by one bar. The engine itself does not notice look-ahead inside the
signal calculation, such as shifting data backwards or normalizing with full-sample
statistics; `check_lookahead()` and the report test for it by hiding later prices. Its fills use the same order and portfolio code as the per-bar
engine, and tests require both engines to produce equal results for the same
rule.

## The report's judgement

The one-page report asks whether a result could be luck, look-ahead, or tuning. Its limits
are rules of thumb. Passing every question means nothing was found on these prices, not
that the strategy works. The report counts only the versions it is told about. [How often is the
verdict right?](VERDICT_STUDY.md) shows how it behaves on markets with a known truth.

## Research reports

Walk-forward reports retain independent test folds, each starting with fresh
cash and positions. Aggregate statistics summarize those folds; they do not
simulate one continuous portfolio. Seeded strategies must use `self.rng` for
the engine's replay guarantee. External random sources need their own seeds.

Versioned JSON exports include configuration, strategy parameters, seeds,
annualization, timezone, and a normalized input-data fingerprint. They preserve
results for inspection, but do not package source data or executable callbacks.
See [Reproducible research](REPRODUCIBLE_RESEARCH.md) for a tested offline example
and the precise capture and fold-accounting rules.

The honest interpretation is narrow: the library estimates what a rule would
have done on the supplied historical data under the configured simulation
assumptions.
