"""Turn one finished backtest into facts and doubts a reader can follow."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from simple_backtest.core.lookahead import check_lookahead
from simple_backtest.core.outside import brought_along
from simple_backtest.core.results import StrategyResult
from simple_backtest.metrics.definitions import EXIT_SIGNALS
from simple_backtest.metrics.overfitting import (
    NORMAL,
    allowed_tries,
    deflated_sharpe,
    expected_best,
)
from simple_backtest.strategy.vector import VectorStrategy

MAX_SHIFTS = 2000
# What a pass asks for.
HONEST_TRIES = 1000
LUCKY_DAYS = 0.01  # share of other starting days that may do as well
ENOUGH_TRADES = 30
COSTS_SURVIVED = 3


@dataclass(frozen=True)
class Check:
    """One question about the result. ``mark`` is pass, doubt, fail, or open (not known)."""

    key: str
    question: str
    mark: str
    answer: str


@dataclass(frozen=True)
class LuckTest:
    """The strategy's own trades, moved to every other starting day."""

    actual: float  # yearly growth in percent, before costs
    others: np.ndarray
    as_good: int
    chance: float
    score: float  # standard deviations above the average of the others
    head_start: float = 0.0  # what the best of all tries scores without any skill

    @property
    def skill(self) -> float:
        """Return the chance that the timing is better than luck, after counting the tries."""
        return NORMAL.cdf(self.score - self.head_start)

    @property
    def survives(self) -> int:
        """Return how many different versions may have been tried before luck explains this one."""
        tries = 1
        while tries < 1000 and self.score - expected_best(tries + 1) >= NORMAL.inv_cdf(0.95):
            tries += 1
        return tries


@dataclass(frozen=True)
class Ledger:
    """Every cause of the difference between the first and the last account value."""

    start: float
    market: float
    commission: float
    slippage: float
    borrow_fees: float
    interest: float
    end: float

    @property
    def gap(self) -> float:
        """Money the rows do not explain; zero apart from floating-point rounding."""
        costs = self.commission + self.slippage + self.borrow_fees
        return self.end - (self.start + self.market - costs + self.interest)


def _signed(trade: dict[str, Any]) -> float:
    return trade["shares"] * (1 if trade["signal"] in ("buy", "cover") else -1)


def _reference_price(trade: dict[str, Any], adverse: float) -> float:
    """Undo spread and slippage to recover the market price behind a fill."""
    return trade["price"] / (1 + adverse if _signed(trade) > 0 else 1 - adverse)


def adverse_fraction(config: Any) -> float:
    """Return the fraction every fill loses to spread and slippage."""
    return (config.slippage_bps + config.spread_bps / 2) / 10_000


def build_ledger(result: StrategyResult, config: Any, last_close: float) -> Ledger:
    """Recount the money from the fills alone, without looking at the equity curve."""
    adverse = adverse_fraction(config)
    market = slippage = commission = units = 0.0
    for trade in result.trade_history:
        moved, reference = _signed(trade), _reference_price(trade, adverse)
        market -= moved * reference
        slippage += abs(moved) * abs(trade["price"] - reference)
        commission += trade["commission"]
        units += moved
    return Ledger(
        start=config.initial_capital,
        market=market + units * last_close,
        commission=commission,
        slippage=slippage,
        borrow_fees=result.cash_flows["borrow_fees"],
        interest=result.cash_flows["interest"],
        end=float(result.portfolio_values.iloc[-1]),
    )


def position_weights(result: StrategyResult) -> np.ndarray:
    """Return the share of the account invested after each bar's fills, negative when short."""
    index = result.portfolio_values.index[1:]
    fills = pd.Series(
        [
            trade["total_shares"] * trade["price"] / trade["portfolio_value"]
            if trade["portfolio_value"] > 0
            else 0.0
            for trade in result.trade_history
        ],
        index=[trade["timestamp"] for trade in result.trade_history],
        dtype=float,
    )
    fills = fills[~fills.index.duplicated(keep="last")]
    return fills.reindex(index).ffill().fillna(0.0).to_numpy()


def percent(value: float, digits: int = 1, sign: bool = False) -> str:
    """Format a percentage with a real minus sign."""
    if not np.isfinite(value):
        return "n/a"
    lead = "−" if round(value, digits) < 0 else "+" if sign and round(value, digits) > 0 else ""
    return f"{lead}{abs(value):,.{digits}f}%"


def ratio(value: float) -> str:
    """Format a ratio with a real minus sign."""
    return f"{value:.2f}".replace("-", "−")


def luck_test(
    weights: np.ndarray, prices: np.ndarray, years: float, head_start: float = 0.0
) -> LuckTest | None:
    """Move the same positions to every other starting day and compare the growth.

    The history wraps around, so each version holds for exactly as long, as often, and in
    the same order as the real one. Only the timing changes, and costs stay the same, so
    costs are left out on both sides.

    :param weights: Share invested over each step
    :param prices: Prices at the start of each step plus the final one
    :param head_start: What the best of all tries scores without any skill
    :return: None when the strategy never changes its position, so there is no timing to test
    """
    if len(weights) < 20 or np.ptp(weights) < 1e-9 or years <= 0:
        return None
    steps = prices[1:] / prices[:-1] - 1
    count = len(weights)
    shifts = np.unique(np.linspace(1, count - 1, min(count - 1, MAX_SHIFTS)).astype(int))

    def growth(rows: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(1 + rows * steps, 1e-9)).sum(axis=1)

    actual = float(growth(weights[None, :])[0])
    twice = np.concatenate([weights, weights])
    others = np.concatenate(
        [
            growth(np.stack([twice[count - shift : 2 * count - shift] for shift in part]))
            for part in np.array_split(shifts, max(1, len(shifts) * count // 2_000_000))
        ]
    )
    as_good = int((others >= actual - 1e-12).sum())

    def yearly(log_growth: Any) -> Any:
        return np.expm1(np.minimum(log_growth / years, 50)) * 100

    return LuckTest(
        actual=float(yearly(actual)),
        others=yearly(others),
        as_good=as_good,
        chance=(1 + as_good) / (1 + len(others)),
        score=float((actual - others.mean()) / max(others.std(), 1e-12)),
        head_start=head_start,
    )


def excess_returns(result: StrategyResult, backtest: Any) -> np.ndarray:
    """Return the change of every bar above the risk-free rate."""
    risk_free = (1 + backtest.config.risk_free_rate) ** (1 / backtest.periods_per_year) - 1
    return result.returns.to_numpy(dtype=float) - risk_free


def _costs(result: StrategyResult, config: Any) -> list[tuple[float, float, float]]:
    """Return cost, traded value, and account value of every fill."""
    adverse = adverse_fraction(config)
    return [
        (
            t["commission"] + t["shares"] * abs(t["price"] - _reference_price(t, adverse)),
            t["shares"] * t["price"],
            t["portfolio_value"],
        )
        for t in result.trade_history
        if t["portfolio_value"] > 0
    ]


def traded_cost(result: StrategyResult, config: Any) -> float:
    """Return what an average fill cost, in percent of the money traded."""
    costs, traded, _ = np.array(_costs(result, config)).T
    return float(costs.sum() / traded.sum() * 100)


def cost_curve(result: StrategyResult, config: Any) -> Callable[[float], float] | None:
    """Return the growth of the account if every cost had been so many times as high."""
    shares = np.array([cost / account for cost, _, account in _costs(result, config)])
    if not shares.sum() > 0:
        return None
    growth = result.portfolio_values.iloc[-1] / config.initial_capital

    def final(multiple: float) -> float:
        left = np.maximum(1 - multiple * shares, 0) / np.maximum(1 - shares, 1e-9)
        return growth * float(np.prod(left))

    return final


def cost_tolerance(result: StrategyResult, config: Any) -> float | None:
    """Return how many times higher costs could be before the whole profit is gone."""
    final = cost_curve(result, config)
    if final is None or final(1) <= 1:
        return None

    low, high = 1.0, 2.0
    while final(high) > 1 and high < 1000:
        low, high = high, high * 2
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if final(middle) > 1 else (low, middle)
    return low


def _own_columns(result: StrategyResult, backtest: Any, strategy: Any) -> list[str]:
    """Return the columns the user added, if the strategy decides differently without them."""
    known = {"Open", "High", "Low", "Close", "Volume", backtest.config.cash_rate}
    added = [name for name in backtest.data.columns if name not in known]
    if not added:
        return []
    config = backtest.config.model_copy(update={"error_policy": "raise", "show_progress": False})
    try:
        without = type(backtest)(backtest.data.drop(columns=added), config).run([strategy])
        same = without.get_strategy(result.name).portfolio_values.equals(result.portfolio_values)
    except Exception:  # it cannot run without them, so it needs them
        same = False
    return [] if same else added


def _unchecked(columns: list[str]) -> str:
    names = ", ".join(columns[:3]) + (", and more" if len(columns) > 3 else "")
    return (
        f"Not checked. It reads values you prepared before the test ({names}), and we cannot see "
        "how they were made. Compute them inside the strategy and this page can check them."
    )


def _brought(names: Sequence[str]) -> str:
    listed = ", ".join(names[:3]) + (", and more" if len(names) > 3 else "")
    return (
        f"Not checked. It reads {listed}, which existed before the test, and we cannot see which "
        "days that knows. Use only the table the strategy receives."
    )


def _knows_tomorrow(data: pd.DataFrame, name: str) -> bool:
    """Return whether a column moves with the next bar's return more than an honest one can.

    A correlation of 0.35 with tomorrow would double the money many times a year. The column is
    tried as it is, as a change, and relative to the close, because each hides a different leak.
    """
    column = data[name]
    if not pd.api.types.is_numeric_dtype(column):
        column = pd.Series(pd.factorize(column, sort=True)[0], index=data.index)
    column, close = column.astype(float), data["Close"]
    ahead = close.shift(-1) / close - 1
    return any(_too_good(form, ahead) for form in (column, column.diff(), column / close))


def _too_good(values: pd.Series, ahead: pd.Series) -> bool:
    """Return whether values move with what comes after them more than an honest one can."""
    both = pd.DataFrame({"values": values, "ahead": ahead})
    both = both.replace([np.inf, -np.inf], np.nan).dropna().rank()
    if len(both) < 30 or both["values"].nunique() < 2:
        return False
    link = abs(both["values"].corr(both["ahead"]))
    return bool(link > 0.35 and link * np.sqrt(len(both)) > 6)


def fill_prices(backtest: Any) -> np.ndarray:
    """Return the price each bar trades at before costs, and the last close after them."""
    start, end = backtest._start_idx, backtest._end_idx
    closes = backtest._ohlc[3]
    fills = (
        closes[start : end + 1]
        if backtest.config.execution_price == "custom"
        else np.array([backtest._exec_price(i) for i in range(start, end + 1)])
    )
    return np.append(fills, closes[end])


def _trades_know_tomorrow(result: StrategyResult, prices: np.ndarray) -> bool:
    """Return whether the positions fit the moves right after them too well to be honest."""
    index = result.portfolio_values.index[1:]
    held = pd.Series(np.nan, index=index)
    for trade in result.trade_history:
        # A stop closes because the price moved, so the position before it is the decision.
        if not trade.get("stopped_out"):
            held[trade["timestamp"]] = trade["total_shares"]
        elif np.isnan(held[trade["timestamp"]]):
            held[trade["timestamp"]] = -_signed(trade)
    side = np.sign(held.ffill().fillna(0.0))
    return _too_good(side, pd.Series(prices[1:] / prices[:-1] - 1, index=index))


def _count(number: int, one: str, many: str | None = None) -> str:
    return f"{number:,} {one if number == 1 else many or one + 's'}"


def versions_tried(search: dict[str, Any]) -> int:
    """Return how many versions of the strategy produced a result."""
    return max(int(search.get("successful_evaluations", search["attempted_evaluations"])), 1)


def run_checks(
    result: StrategyResult,
    benchmark: StrategyResult,
    backtest: Any,
    strategy: Any,
    luck: LuckTest | None,
    search: dict[str, Any] | None,
    picked_from: int = 1,
) -> list[Check]:
    """Ask every question the page answers, in the order a careful reader would."""
    checks: list[Check] = []

    def add(key: str, question: str, mark: str, answer: str) -> None:
        checks.append(Check(key, question, mark, answer))

    config = backtest.config
    metrics, hold = result.metrics, benchmark.metrics
    excess = excess_returns(result, backtest)
    exits = [t for t in result.trade_history if t["signal"] in EXIT_SIGNALS]

    # 1. The future
    question = "Did it see the future?"
    own = _own_columns(result, backtest, strategy)
    leaks = [name for name in own if _knows_tomorrow(backtest.data, name)]
    brought = list(strategy._brought)
    if config.execution_price == "custom":
        brought += brought_along(backtest.price_extractor)
    if leaks:
        add(
            "future",
            question,
            "fail",
            f"Almost surely. Your column {leaks[0]} moves with the next bar's price far more than "
            "anything known in time can. Shift it by one row, or compute it in the strategy.",
        )
    elif isinstance(strategy, VectorStrategy):
        seen, reason = None, ""
        try:
            seen = check_lookahead(strategy, backtest.data)
        except Exception as error:  # a strategy that fails here already reported its own error
            reason = f"{type(error).__name__}: {error}"
        else:
            reason = seen.reason or ""
        if seen is not None:
            brought = [*seen.brought, *(name for name in brought if name not in seen.brought)]
        if brought and (seen is None or seen.passed is not False):
            add("future", question, "open", _brought(brought))
        elif seen is None or seen.passed is None:
            add(
                "future",
                question,
                "open",
                f"Not checked. The strategy cannot run on a shorter history ({reason}).",
            )
        elif seen.passed and own:
            add("future", question, "open", _unchecked(own))
        elif seen.passed:
            add(
                "future",
                question,
                "pass",
                f"We found no sign of it. We hid the end of the history {_count(seen.cuts, 'time')} "
                "and no earlier decision changed.",
            )
        else:
            add(
                "future",
                question,
                "fail",
                f"Yes. The decision of {seen.first_change:%d %b %Y} changes when later prices are "
                "hidden. The rest of this page cannot be trusted until that is fixed.",
            )
    elif brought:
        add("future", question, "open", _brought(brought))
    elif own:
        add("future", question, "open", _unchecked(own))
    else:
        add(
            "future",
            question,
            "pass",
            "We found no sign of it. The engine shows every decision only earlier bars, and the "
            "strategy brings no other prices with it.",
        )

    found = checks[-1]
    if found.mark != "fail" and _trades_know_tomorrow(result, fill_prices(backtest)):
        # Hiding the end proves a rule clean only as far as the prices themselves are right.
        known = found.mark == "pass"
        checks[-1] = Check(
            "future",
            question,
            "doubt" if known else "fail",
            f"{'It looks like it' if known else 'Almost surely'}. Its positions fit the very next "
            "price move far more often than real rules do. Look for a price, a column, or a file "
            "that is one row early.",
        )

    # 2. Holding
    more, safer = (
        metrics["total_return"] > hold["total_return"],
        metrics["sharpe_ratio"] > hold["sharpe_ratio"],
    )
    ratios = f"{ratio(metrics['sharpe_ratio'])} against {ratio(hold['sharpe_ratio'])}"
    answers = {
        (True, True): f"Yes. It earned more, and more for each unit of risk (Sharpe {ratios}).",
        (
            True,
            False,
        ): f"Only by taking more risk. It paid less for each unit of it (Sharpe {ratios}).",
        (False, True): f"Not in money. It earned less, with a smoother ride (Sharpe {ratios}).",
        (False, False): f"No. It earned less, and less for each unit of risk (Sharpe {ratios}).",
    }
    mark, answer = "pass" if more and safer else "doubt" if more or safer else "fail", ""
    if metrics["total_return"] <= 0 or metrics["sharpe_ratio"] <= 0:
        # Below zero a Sharpe ratio no longer ranks anything, so it is left out.
        poor = (
            "lost money"
            if metrics["total_return"] < 0
            else "made nothing"
            if metrics["total_return"] == 0
            else "paid less than cash"
        )
        mark = "doubt" if more else "fail"
        answer = (
            f"It did better than holding, but it still {poor}."
            if more
            else (f"No. It {poor}, and holding did at least as well.")
        )
    add("holding", "Was it better than doing nothing?", mark, answer or answers[(more, safer)])

    # 3. Timing
    question = "Could luck do the same?"
    if luck is None:
        add(
            "luck",
            question,
            "open",
            "Not tested. The position never changes, so there is no timing.",
        )
    else:
        share = luck.chance * 100
        portion = "less than 1%" if share < 1 else f"{share:.0f}%"
        tries = versions_tried(search) if search is not None else picked_from
        # The best of many tries starts ahead, so it has to be better than the luckiest of them.
        enough = luck.chance <= LUCKY_DAYS and (tries == 1 or luck.skill >= 0.95)
        add(
            "luck",
            question,
            "pass" if enough else "doubt" if luck.chance <= 0.2 else "fail",
            f"The same trades started on {len(luck.others):,} other days did as well or better "
            f"{_count(luck.as_good, 'time')} ({portion}). We ask for 1% or less."
            + (
                f" The best of {tries:,} also had {tries:,} chances to be lucky. Counting them, the "
                f"chance that the timing is better than luck is {luck.skill:.0%}. We ask for 95%."
                if tries > 1
                else f" If you picked it from more than {_count(luck.survives, 'version')}, luck is "
                "enough to explain it."
                if enough and luck.survives < HONEST_TRIES
                else ""
            ),
        )

    # 4. Number of tries
    question = "Was it tuned to the past?"
    if search is not None:
        tried = versions_tried(search)
        tuning = search.get("overfitting") or {}
        spread = tuning.get("sharpe_spread")
        chance = deflated_sharpe(
            excess, tried, None if spread is None else spread / np.sqrt(backtest.periods_per_year)
        )
        flop = tuning.get("probability")
        answer = (
            f"It is the pick of {_count(tried, 'version')}. Counting them all, the chance "
            f"that it truly beats cash is {chance:.0%}."
        )
        if flop is not None:
            answer += (
                f" When the winner is chosen on half of the history, it lands in the worse half of "
                f"the versions {flop:.0%} of the time on the rest."
            )
        bad = flop if flop is not None else 0.0
        mark = "pass" if chance >= 0.95 and bad < 0.2 else "doubt"
        if chance < 0.8 or bad >= 0.5:
            mark = "fail"
        add("tuning", question, mark, answer)
    else:
        limit = allowed_tries(excess)
        if picked_from > 1 and limit:
            chance = deflated_sharpe(excess, max(picked_from, HONEST_TRIES))
            add(
                "tuning",
                question,
                "pass" if chance >= 0.95 else "doubt" if chance >= 0.8 else "fail",
                f"It is the best of {picked_from} strategies in this run. If you tried "
                f"{max(picked_from, HONEST_TRIES):,} before you chose these, the chance that it "
                f"truly beats cash is {chance:.0%}.",
            )
        elif limit == 0:
            add(
                "tuning",
                question,
                "fail" if deflated_sharpe(excess, 1) < 0.8 else "doubt",
                "Even as a first and only try, a result like this is not clearly better than cash.",
            )
        else:
            count = "a million" if limit > 10**6 else f"{limit:,}"
            add(
                "tuning",
                question,
                "pass" if limit >= HONEST_TRIES else "doubt",
                f"Only you know. It is no longer clearly better than cash if you tried more than "
                f"{count} {'version' if limit == 1 else 'versions'} before this one.",
            )

    # 5. Sample size
    question = "Are there enough trades?"
    closed = len(exits)
    if closed >= ENOUGH_TRADES:
        add("trades", question, "pass", f"{closed:,} closed trades is a fair number to judge.")
    else:
        add(
            "trades",
            question,
            "doubt" if closed >= 10 else "fail",
            f"{_count(closed, 'closed trade').capitalize() if closed else 'No closed trades'}. "
            f"With fewer than {ENOUGH_TRADES}, a few lucky ones decide the result.",
        )

    # 6. A few winners
    if closed >= 10 and metrics["total_return"] > 0:
        gains = sorted(
            (
                np.log(t["portfolio_value"] / max(t["portfolio_value"] - t["pnl"], 1e-9))
                for t in exits
                if t["portfolio_value"] > 0
            ),
            reverse=True,
        )
        top = max(1, round(closed * 0.05))
        without = np.expm1(np.log1p(metrics["total_return"] / 100) - sum(gains[:top])) * 100
        name = "its best trade" if top == 1 else f"its best {top} trades"
        add(
            "winners",
            "Does it live off a few trades?",
            "pass" if without > 0 else "doubt",
            f"No. Without {name} it still gains {without:,.0f}%."
            if without > 0
            else f"Yes. Without {name} it would have lost {-without:,.0f}%.",
        )

    # 7. Both halves
    values = result.portfolio_values.to_numpy(dtype=float)
    middle = len(values) // 2
    if len(values) > 40 and values.min() > 0:
        first, second = values[middle] / values[0] - 1, values[-1] / values[middle] - 1
        both = first > 0 and second > 0
        add(
            "halves",
            "Did it work all along?",
            "pass" if both else "doubt",
            f"First half {percent(first * 100, 0, True)}, second half {percent(second * 100, 0, True)}"
            + ("." if both else ". It did not make money in both."),
        )

    # 8. Costs
    if metrics["total_return"] > 0 and result.trade_history:
        tolerance = cost_tolerance(result, config)
        question = "Would higher costs kill it?"
        if tolerance is None:
            add(
                "costs",
                question,
                "doubt",
                "No fees, spread, or slippage were set. Real trades always cost something.",
            )
        else:
            size = "more than 100" if tolerance > 100 else f"{tolerance:.1f}"
            add(
                "costs",
                question,
                "pass" if tolerance >= COSTS_SURVIVED else "doubt" if tolerance >= 1.5 else "fail",
                f"The profit is gone if fees and slippage are {size} times what you assumed.",
            )
    return checks


def refused_orders(result: StrategyResult) -> str:
    """Say how many orders were refused and why most of them were; empty when none was."""
    reasons = [o["reason"] for o in result.order_outcomes if o["status"] == "rejected"]
    if not reasons:
        return ""
    why = max(set(reasons), key=reasons.count)
    words = {
        "insufficient_cash": "there was not enough cash. buy_budget() sizes an order to the cash "
        "at hand, fees included",
        "insufficient_equity": "a short cannot be larger than the account",
        "insufficient_shares": "it tried to sell more than it held",
        "opposite_position": "it must close a long before a short, and a short before a long",
        "zero_volume": "nothing was traded on that bar",
        "zero_size": "the size was zero, for example because the cash was gone",
    }[why]
    count = _count(len(reasons), "order was", "orders were")
    return f"{count} refused{', mostly' if len(set(reasons)) > 1 else ''} because {words}."


def verdict(result: StrategyResult, checks: list[Check]) -> tuple[str, str]:
    """Return the headline and why. The best one is still a careful one."""
    marks = {check.key: check.mark for check in checks}
    if marks.get("future") == "fail":
        return "It saw the future.", "Fix the strategy before you read any number on this page."
    if not result.trade_history:
        return "It never traded.", refused_orders(result) or "The rule never asked for a trade."
    if result.metrics["total_return"] <= 0:
        return "It lost money.", 'The table "Where the money went" shows how.'
    if "fail" in (marks.get("luck"), marks.get("tuning")):
        return (
            "Probably luck.",
            "The profit is there, but chance or tuning explains it well enough.",
        )
    if marks.get("holding") == "fail":
        return "Holding was better.", "The strategy added work and risk, not reward."
    if any(mark != "pass" for mark in marks.values()):
        return "Not proven.", "Some checks passed, but not all of them."
    return "Holds up so far.", "It passed every check on past prices. The future can still differ."
