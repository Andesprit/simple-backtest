"""Score many vector strategies on one market without a full run for each.

Between two fills nothing about an account changes except prices, interest, and borrow fees,
and those follow a formula. So every trade of a candidate is laid out at once, without a loop
over bars. Fills, stops, interest, borrow fees, and metrics follow the same rules as
``Backtest.run()``; the tests hold both to the same numbers.
"""

from math import inf

import numpy as np

from simple_backtest.core.backtest import Backtest
from simple_backtest.metrics.calculator import METRICS
from simple_backtest.metrics.paths import path_metrics

CELLS = 1_250_000  # bars times candidates held in memory together: 500 versions of ten years


def can_batch(backtest: Backtest) -> bool:
    """Return whether the short path can reproduce full runs under these settings."""
    config = backtest.config
    return (
        config.commission_type in ("percentage", "flat") and config.max_volume_participation is None
    )


class _Market:
    """Everything about prices and rates that all candidates share."""

    def __init__(self, backtest: Backtest):
        start, end = backtest._start_idx, backtest._end_idx
        self.backtest, self.start, self.count = backtest, start, end - start + 1
        self.opens, self.highs, self.lows, self.closes = (
            prices[start : end + 1] for prices in backtest._ohlc
        )
        # Cash of 1 becomes growth[t] by the fills of bar t. A short of one unit has by then
        # paid borrowed[t], counted in money of the first bar.
        self.growth = np.concatenate(
            ([1.0], np.cumprod(1 + backtest._cash_per_bar[start:][: self.count]))
        )
        borrow = backtest.config.short_borrow_rate / backtest.periods_per_year
        self.borrowed = np.concatenate(([0.0], np.cumsum(self.closes * borrow / self.growth[:-1])))
        self._prices = np.full(self.count, np.nan)

    def prices(self, bars: np.ndarray) -> np.ndarray:
        """Return the fill prices of these bars before spread and slippage."""
        for bar in np.unique(bars[np.isnan(self._prices[bars])]).tolist():
            self._prices[bar] = self.backtest._exec_price(self.start + bar)
        return self._prices[bars]


def _follow(
    market: _Market, wanted: np.ndarray, stop_loss: float | None
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]] | None:
    """Follow one candidate; return equity, exposure, and trade statistics.

    When positions open and close depends on prices alone, so all trades are laid out first and
    the money is run through them afterwards. Returns None when money does matter: an account
    that is empty or cannot pay a fee.
    """
    config, last = market.backtest.config, market.count - 1
    orders_first = config.execution_price == "open"
    fee = float(config.commission_value)  # type: ignore[arg-type]
    rate, flat = (fee, 0.0) if config.commission_type == "percentage" else (0.0, fee)
    adverse = (config.slippage_bps + config.spread_bps / 2) / 10_000
    growth, borrowed = market.growth, market.borrowed

    # A value wanted at the close of one bar is filled on the next; trading starts flat.
    changes = np.flatnonzero(np.diff(wanted, prepend=0.0))
    enters = wanted[changes] != 0
    # Without a later change a position is closed on the last bar, or never.
    never = last + 1
    ends = np.append(changes[1:], last if config.final_liquidation else never)
    opened, closed = changes[enters], ends[enters]
    want = wanted[opened]
    side, size = np.sign(want), np.abs(want)
    entry = market.prices(opened) * (1 + side * adverse)
    exits = closed < never
    reference = np.ones(len(opened))
    reference[exits] = market.prices(closed[exits])

    if stop_loss is not None and len(opened):
        # A fill at the open comes before the range of its bar; any other fill comes after it.
        first = opened if orders_first else opened + 1
        until = np.minimum(closed if orders_first else closed + 1, never)
        level = entry * (1 - side * stop_loss)
        lengths = np.maximum(until - first, 0)
        bars = np.repeat(first - np.cumsum(lengths) + lengths, lengths) + np.arange(lengths.sum())
        levels = np.repeat(level, lengths)
        low, high = market.lows[bars], market.highs[bars]
        touched = bars[np.where(np.repeat(side, lengths) > 0, low <= levels, high >= levels)]
        if len(touched):
            place = np.searchsorted(touched, first)
            bar = touched[np.minimum(place, len(touched) - 1)]
            hit = (place < len(touched)) & (bar < until)
            closed = np.where(hit, bar, closed)
            exits |= hit
            # A bar that opens beyond the stop fills at the open, not at the stop.
            gap = market.opens[bar]
            fill = np.where(side > 0, np.minimum(gap, level), np.maximum(gap, level))
            reference = np.where(hit, fill, reference)

    # Money at the close of a trade is a straight line of the money at its start.
    leaves = reference * (1 - side * adverse)
    short = side < 0
    earned = growth[closed] / growth[opened]
    fees = growth[closed] * (borrowed[closed] - borrowed[opened])
    per_value = np.where(
        short,
        earned * (1 - rate) - (fees + leaves * (1 + rate)) / entry,
        leaves / entry * (1 - rate),
    )
    idle = np.where(short, earned, earned * (1 - size))
    before = growth[opened] / growth[np.concatenate(([0], closed[:-1]))]
    slope = before * (idle + per_value * size / (1 + rate))
    offset = -flat * (per_value / (1 + rate) + np.where(short, earned, 0.0) + 1)
    money = float(config.initial_capital)
    after = [money]
    for gain, cost in zip(slope.tolist(), offset.tolist()):
        money = money * gain + cost
        after.append(money)
    settled = np.array(after)

    start = settled[:-1] * before
    value = (size * start - flat) / (1 + rate)
    units = side * value / entry
    left = np.where(short, start + value * (1 - rate) - flat, start * (1 - size))
    if (value <= 0).any() or (settled[:-1] <= 0).any() or (exits[-1:] & (settled[-1:] <= 0)).any():
        return None

    # Value every close at once: cash and position alternate, each repeated over its bars.
    states = 2 * len(opened) + 1
    firsts, held, cash = np.zeros(states, dtype=int), np.zeros(states), np.empty(states)
    firsts[1::2], firsts[2::2] = opened, closed
    held[1::2] = units
    cash[0::2], cash[1::2] = settled, left
    lengths = np.diff(firsts, append=last + 1)
    owed = np.maximum(-held, 0.0)
    opening = np.repeat(cash / growth[firsts] + owed * borrowed[firsts], lengths)
    position = np.repeat(held, lengths)
    equity = growth[1:] * (opening - np.repeat(owed, lengths) * borrowed[1:])
    equity += position * market.closes
    if equity.min() <= 0:
        return None

    pnl = units * (leaves - entry) - (value + np.abs(units) * leaves) * rate - 2 * flat
    pnl = pnl[exits]
    won, lost = pnl[pnl > 0], pnl[pnl < 0]
    counts = (len(opened) + len(pnl), len(won), len(lost), len(pnl), won.sum(), lost.sum())
    return equity, position != 0, counts


def simulate(
    backtest: Backtest, targets: list[np.ndarray], stop_loss: list[float | None]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Return equity and exposure per bar and candidate, and trade statistics per candidate.

    The last item lists the candidates that need a full run instead; their numbers are not set.

    :param targets: Wanted position for every data row, one array per candidate
    :param stop_loss: Stop distance per candidate
    """
    market = _Market(backtest)
    equity = np.ones((market.count, len(targets)), order="F")
    exposure = np.zeros(equity.shape, dtype=bool, order="F")
    trades, odd = np.zeros((6, len(targets))), []
    for k, (target, stop) in enumerate(zip(targets, stop_loss)):
        followed = _follow(market, target[backtest._start_idx - 1 : backtest._end_idx], stop)
        if followed is None:
            odd.append(k)
        else:
            equity[:, k], exposure[:, k], trades[:, k] = followed
    return equity, exposure, trades, odd


def batch_metrics(
    backtest: Backtest, equity: np.ndarray, exposure: np.ndarray, trades: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the metrics of ``calculate_metrics`` with one array entry per candidate."""
    config, per_year = backtest.config, backtest.periods_per_year
    capital = float(config.initial_capital)
    index = backtest.data.index[backtest._start_idx - 1 : backtest._end_idx + 1]
    assert backtest._benchmark_results is not None
    benchmark = backtest._benchmark_results["portfolio_values"]
    values = np.vstack([np.full((1, equity.shape[1]), capital), equity])
    path = path_metrics(
        values,
        benchmark.to_numpy(),
        exposure.mean(axis=0),
        capital,
        (index[-1] - index[0]).total_seconds() / (365.25 * 86400),
        config.risk_free_rate,
        per_year,
    )
    fills, wins, losses, closed, won, lost = trades
    with np.errstate(divide="ignore", invalid="ignore"):
        counted = {
            "total_trades": fills.astype(int),
            "win_rate": np.where(closed > 0, wins / closed * 100, 0.0),
            "avg_win": np.where(wins > 0, won / wins, 0.0),
            "avg_loss": np.where(losses > 0, lost / losses, 0.0),
            "profit_factor": np.where(losses > 0, won / -lost, np.where(wins > 0, inf, 0.0)),
            "expectancy": np.where(closed > 0, (won + lost) / closed, 0.0),
        }
    return {name: {**path, **counted}[name] for name in METRICS}
