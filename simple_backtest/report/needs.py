"""Say what would turn "Not proven." into a pass, computed from the result itself."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor, inf, log10, sqrt
from typing import Any

import numpy as np

from simple_backtest.core.results import StrategyResult
from simple_backtest.metrics.definitions import EXIT_SIGNALS
from simple_backtest.metrics.overfitting import NORMAL, expected_best, sharpe_error
from simple_backtest.report.evidence import (
    COSTS_SURVIVED,
    ENOUGH_TRADES,
    HONEST_TRIES,
    LUCKY_DAYS,
    Check,
    LuckTest,
    cost_curve,
    cost_tolerance,
    excess_returns,
    percent,
    ratio,
    traded_cost,
    versions_tried,
)

TOO_LONG = 100  # years; nobody waits longer


@dataclass(frozen=True)
class Need:
    """One thing that is missing: what there is, what it takes, and how far along it is."""

    label: str
    have: str
    need: str
    reach: float  # 0 is nothing yet, 1 is enough
    words: str


@dataclass(frozen=True)
class Needs:
    """The sentence and the rows of the picture."""

    sentence: str
    rows: tuple[Need, ...] = ()


def _growth_factor(now: float, wanted: float) -> float:
    """Return how many times longer the history must be; evidence grows with its square root."""
    return (wanted / now) ** 2 if now > 0 else inf


def _tuning_factor(
    excess: np.ndarray, search: dict[str, Any] | None, picked_from: int, periods: float
) -> tuple[float, float]:
    """Return how many times longer the history must be, and the yearly Sharpe ratio it takes now."""
    sharpe, error = sharpe_error(excess)
    if error == 0:
        return inf, inf
    sure = NORMAL.inv_cdf(0.95)
    spread = None if search is None else (search.get("overfitting") or {}).get("sharpe_spread")
    tries = versions_tried(search) if search else max(picked_from, HONEST_TRIES)
    if spread is None:  # luck shrinks with more data, like the error itself
        wanted = sure + expected_best(tries)
        return _growth_factor(sharpe / error, wanted), wanted * error * sqrt(periods)
    luck = spread / sqrt(periods) * expected_best(tries)
    return _growth_factor((sharpe - luck) / error, sure), (luck + sure * error) * sqrt(periods)


def find_needs(
    result: StrategyResult,
    hold: StrategyResult,
    backtest: Any,
    checks: Sequence[Check],
    luck: LuckTest | None,
    search: dict[str, Any] | None,
    picked_from: int,
    years: float,
) -> Needs:
    """Return what is missing. Years assume that the future pays exactly like this history."""
    marks = {check.key: check.mark for check in checks}
    missing = {key for key, mark in marks.items() if mark != "pass"}
    if "future" in missing:
        return Needs(
            "First the report must be able to rule out tomorrow's prices. Until then no number of "
            "years or trades can prove it."
        )
    if luck is None:
        return Needs(
            "It would have to change its position now and then. This one never does, so no number "
            "of years can show that its timing is good."
        )

    config, metrics = backtest.config, result.metrics
    closed = sum(trade["signal"] in EXIT_SIGNALS for trade in result.trade_history)
    rows: list[Need] = []

    # Time: the longest of what luck, tuning, and the number of trades ask for.
    factors = {}
    if "luck" in missing:
        now = NORMAL.inv_cdf(min(max(1 - luck.chance, 1e-9), 1 - 1e-9))
        factors["luck"] = _growth_factor(now, NORMAL.inv_cdf(1 - LUCKY_DAYS))
        if luck.head_start:
            after = _growth_factor(luck.score, luck.head_start + NORMAL.inv_cdf(0.95))
            factors["luck"] = max(factors["luck"], after)
    flop = ((search or {}).get("overfitting") or {}).get("probability")
    sharpe_needed = 0.0
    if "tuning" in missing:
        excess = excess_returns(result, backtest)
        factor, sharpe_needed = _tuning_factor(
            excess, search, picked_from, backtest.periods_per_year
        )
        factors["tuning"] = max(factor, 1.0)
    if "trades" in missing:
        factors["trades"] = ENOUGH_TRADES / closed if closed else inf
    longest = max(factors.values(), default=1.0)
    if longest > 1 and longest * years <= TOO_LONG:
        total = longest * years
        more = total - years
        extra = f"{ceil(more)} more year{'' if ceil(more) == 1 else 's'}"
        trades = ceil(closed * (longest - 1))
        rows.append(
            Need(
                "Years of prices",
                f"{years:.1f}",
                f"{years + ceil(more):.1f}",
                1 / longest,
                f"about {extra} like the last {years:.1f} (some {trades:,} more closed "
                f"trade{'' if trades == 1 else 's'})",
            )
        )
    elif longest > 1:
        # Time cannot do it, so say how strong the result itself would have to be.
        if factors.get("trades", 0) * years > TOO_LONG:
            rows.append(
                Need(
                    "Closed trades",
                    f"{closed:,}",
                    f"{ENOUGH_TRADES}",
                    closed / ENOUGH_TRADES,
                    f"{ENOUGH_TRADES} closed trades, not {closed} (at this pace that takes too long)",
                )
            )
        if factors.get("tuning", 0) * years > TOO_LONG:
            sharpe = metrics["sharpe_ratio"]
            rows.append(
                Need(
                    "Sharpe ratio, after counting the tries",
                    ratio(sharpe),
                    ratio(sharpe_needed),
                    sharpe / sharpe_needed if np.isfinite(sharpe_needed) else 0.0,
                    f"a Sharpe ratio of {ratio(sharpe_needed)} on these prices, not "
                    f"{ratio(sharpe)} (more years alone cannot settle it)",
                )
            )
        if factors.get("luck", 0) * years > TOO_LONG:
            wanted = float(np.quantile(luck.others, 1 - LUCKY_DAYS))
            if luck.head_start:
                logs = np.log1p(luck.others / 100)
                score = luck.head_start + NORMAL.inv_cdf(0.95)
                wanted = max(wanted, float(np.expm1(logs.mean() + score * logs.std())) * 100)
            rows.append(
                Need(
                    "Growth a year before costs, against luck",
                    percent(luck.actual),
                    percent(wanted),
                    luck.actual / wanted if wanted > 0 else 0.0,
                    f"timing good enough for {percent(wanted)} a year before costs, not "
                    f"{percent(luck.actual)} (more years alone cannot settle it)",
                )
            )

    if flop is not None and flop >= 0.2:
        rows.append(
            Need(
                "Winner still good on unseen prices",
                f"{1 - flop:.0%}",
                "over 80%",
                (1 - flop) / 0.8,
                "a winner that stays in the better half on unseen prices more than 80% of the "
                f"time, not {1 - flop:.0%}",
            )
        )

    # Money: beating holding, and room for higher costs.
    share = 1.0  # of today's costs that would still be fine
    curve = cost_curve(result, config)
    if "costs" in missing and (tolerance := cost_tolerance(result, config)) is not None:
        share = tolerance / COSTS_SURVIVED
    elif "costs" in missing:
        rows.append(
            Need(
                "Fees and slippage in the test",
                "none",
                "your real ones",
                0.0,
                "a test with your real fees and slippage; this one has none",
            )
        )
    if "holding" in missing:
        target = float(hold.portfolio_values.iloc[-1] / config.initial_capital)
        poorer = metrics["total_return"] <= hold.metrics["total_return"]
        if poorer and curve is not None and curve(0.0) > target:
            low, high = 0.0, 1.0
            for _ in range(40):
                middle = (low + high) / 2
                low, high = (middle, high) if curve(middle) > target else (low, middle)
            share = min(share, low)
        elif poorer:
            mine, other = metrics["cagr"], hold.metrics["cagr"]
            rows.append(
                Need(
                    "Growth a year, against holding",
                    percent(mine),
                    f"over {percent(other)}",
                    mine / other if other > 0 else 0.0,
                    f"growth of more than {percent(other)} a year, not {percent(mine)}, to beat "
                    "holding",
                )
            )
        if metrics["sharpe_ratio"] <= hold.metrics["sharpe_ratio"]:
            mine, other = metrics["sharpe_ratio"], hold.metrics["sharpe_ratio"]
            rows.append(
                Need(
                    "Sharpe ratio, against holding",
                    ratio(mine),
                    f"over {ratio(other)}",
                    mine / other if other > 0 else 0.0,
                    f"a Sharpe ratio above {ratio(other)}, not {ratio(mine)}, to pay for its risk "
                    "better than holding",
                )
            )
    if share < 1:
        now = traded_cost(result, config)
        digits = 1 - floor(log10(now * share))
        most = f"{floor(now * share * 10**digits) / 10**digits:g}%"  # rounded down, so it is enough
        rows.append(
            Need(
                "Cost of a trade",
                f"{now:.3g}%",
                f"at most {most}",
                share,
                f"fees and slippage of at most {most} a trade, not {now:.3g}%",
            )
        )

    for key, label, need, words in (
        (
            "winners",
            "Profit without its best trades",
            "above 0",
            "a profit without its best trades",
        ),
        ("halves", "Halves of the history that made money", "2", "a profit in both halves"),
    ):
        if key in missing:
            rows.append(Need(label, "a loss" if key == "winners" else "1", need, 0.5, words))

    rows.sort(key=lambda row: row.reach)
    first = ", and also ".join(row.words for row in rows[:2])
    also = f" ({len(rows) - 2} more below)" if len(rows) > 2 else ""
    return Needs(f"It would take {first}{also}.", tuple(rows))
