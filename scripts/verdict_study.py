"""Measure how often the report's headline is right, on markets where the truth is known.

Every case builds many random markets, runs one kind of strategy on each, builds the real
report, and counts the headlines. What counts as right is written down in CASES before
anything runs. The same seeds give the same table.

    python scripts/verdict_study.py --runs 1000 --jobs 2 --save docs/verdict-study.json
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from simple_backtest import Backtest, BacktestConfig, GridSearchOptimizer, VectorStrategy

WARM_UP, YEAR = 200, 252
HOLDS, UNSURE, LUCK = "Holds up so far.", "Not proven.", "Probably luck."
LOST, WORSE, FUTURE = "It lost money.", "Holding was better.", "It saw the future."


def shocks(rng: np.random.Generator, count: int) -> np.ndarray:
    """Return daily noise with fat tails and calm and wild periods, about 16% a year."""
    mood = np.zeros(count)
    steps = rng.normal(0, 0.1, count)
    for i in range(1, count):
        mood[i] = 0.98 * mood[i - 1] + steps[i]
    return 0.0088 * np.exp(mood - 0.125) * rng.standard_t(5, count) / sqrt(5 / 3)


def market(
    rng: np.random.Generator,
    years: int = 10,
    drift: float = 0.07,
    trend: float = 0.0,
    bounce: float = 0.0,
) -> pd.DataFrame:
    """Build daily prices. ``trend`` and ``bounce`` put a real, known pattern into them.

    With ``trend`` a day is that much better after a close above the 20-day average, and that
    much worse after a close below it. With ``bounce`` a day leans against the day before.
    """
    count = WARM_UP + years * YEAR
    moves = shocks(rng, count) + drift / YEAR
    if trend:
        level, total, window = 0.0, 0.0, [0.0] * 20
        for i in range(count):
            lean = 1 if level * 20 > total else -1
            moves[i] += trend * lean
            level += moves[i]
            total += level - window[i % 20]
            window[i % 20] = level
    if bounce:
        for i in range(1, count):
            moves[i] -= bounce * np.sign(moves[i - 1])
    close = 100 * np.exp(np.cumsum(moves))
    opened = np.concatenate(([100.0], close[:-1]))
    wick = np.exp(np.abs(rng.normal(0, 0.003, (2, count))))
    return pd.DataFrame(
        {
            "Open": opened,
            "High": np.maximum(opened, close) * wick[0],
            "Low": np.minimum(opened, close) / wick[1],
            "Close": close,
            "Volume": 1e6,
        },
        # Real dates end in 2262, so very long histories squeeze their days into hours.
        index=pd.date_range("1990-01-01", periods=count, freq="B" if years <= 100 else "h"),
    )


class Coin(VectorStrategy):
    """Hold or do not hold for random stretches of about ten days or longer."""

    def __init__(self, seed: int = 0, short: bool = False, share: float = 0.5):
        super().__init__(name="Coin")
        self.seed, self.short, self.share = seed, short, share

    def signals(self, data):
        # One row of random numbers per day, so a shorter history gives the same decisions.
        dice = np.random.default_rng(self.seed).random((len(data), 2))
        side = np.where(dice[:, 1] < self.share, 1.0, -1.0 if self.short else 0.0)
        side[dice[:, 0] >= 0.2] = np.nan
        return pd.Series(side, index=data.index).ffill()


class Trend(VectorStrategy):
    """Hold while the fast average is above the slow one."""

    def __init__(self, fast: int = 1, slow: int = 20):
        super().__init__(name="Trend")
        self.fast, self.slow, self.required_history = fast, slow, slow

    def signals(self, data):
        close = data["Close"]
        return (close.rolling(self.fast).mean() > close.rolling(self.slow).mean()).astype(float)


class Rule(VectorStrategy):
    """Any one-line rule."""

    def __init__(self, rule: Callable[[pd.DataFrame], Any]):
        super().__init__(name="Rule")
        self.rule = rule

    def signals(self, data):
        return self.rule(data).astype(float)


def tomorrow(data):
    return data["Close"].shift(-1) > data["Close"]


def whole_average(data):
    return data["Close"] < data["Close"].mean()


def centered(data):
    return data["Close"].rolling(5, center=True).mean() > data["Close"]


def ready_made(data):
    return data["Signal"]


def after_a_fall(data):
    return data["Close"] < data["Close"].shift(1)


def config(cost: float) -> BacktestConfig:
    return BacktestConfig(
        initial_capital=100_000,
        lookback_period=WARM_UP,
        slippage_bps=cost,
        commission_type="percentage",
        commission_value=0.0,
        parallel_execution=False,
    )


@dataclass(frozen=True)
class Case:
    """One kind of strategy whose true worth we know."""

    group: str
    name: str
    right: tuple[str, ...]
    wrong: tuple[str, ...]
    strategy: Callable[[int], VectorStrategy]
    prices: dict[str, float] = field(default_factory=dict)
    cost: float = 5.0
    tries: Callable[[int], tuple[type, dict[str, list[Any]]]] | None = None
    told: bool = True


def owners(seed: int) -> tuple[type, dict[str, list[Any]]]:
    return Coin, {"seed": list(range(10 * seed, 10 * seed + 10)), "share": [0.9]}


def many_owners(seed: int) -> tuple[type, dict[str, list[Any]]]:
    return Coin, {"seed": list(range(300 * seed, 300 * seed + 300)), "share": [0.8]}


def averages(_: int) -> tuple[type, dict[str, list[Any]]]:
    return Trend, {"fast": list(range(1, 51)), "slow": list(range(60, 200, 7))}


def coins(seed: int) -> tuple[type, dict[str, list[Any]]]:
    return Coin, {"seed": list(range(1000 * seed, 1000 * seed + 1000))}


def near(_: int) -> tuple[type, dict[str, list[Any]]]:
    return Trend, {"fast": list(range(1, 11)), "slow": list(range(12, 112))}


NO_SKILL = {"right": (LUCK, LOST, WORSE), "wrong": (HOLDS, FUTURE)}
SKILL = {"right": (HOLDS,), "wrong": (LUCK, LOST, WORSE, FUTURE)}
CHEAT = {"right": (FUTURE,), "wrong": (HOLDS, LUCK, LOST, WORSE)}
CASES = [
    Case("Pure noise", "Buys and sells at random", **NO_SKILL, strategy=Coin),
    Case(
        "Pure noise",
        "Random, long and short",
        **NO_SKILL,
        strategy=lambda seed: Coin(seed, short=True),
    ),
    Case(
        "Pure noise",
        "Random, in a market that rises 20% a year",
        **NO_SKILL,
        strategy=Coin,
        prices={"drift": 0.20},
    ),
    Case(
        "Pure noise",
        "A trend rule where there is no trend",
        **NO_SKILL,
        strategy=lambda _: Trend(),
    ),
    # The hardest one: it owns the market almost all the time, for long, and pays very little.
    Case(
        "Pure noise",
        "Random, but invested 90% of 30 good years",
        **NO_SKILL,
        strategy=lambda seed: Coin(seed, share=0.9),
        prices={"drift": 0.09, "years": 30},
        cost=1.0,
    ),
    Case(
        "Luck after many tries",
        "The best of 1,000 random strategies",
        **NO_SKILL,
        strategy=Coin,
        tries=coins,
    ),
    Case(
        "Luck after many tries",
        "The best of 10, invested 90% of 30 good years",
        **NO_SKILL,
        strategy=Coin,
        prices={"drift": 0.09, "years": 30},
        cost=1.0,
        tries=owners,
    ),
    Case(
        "Luck after many tries",
        "The best of 1,000 trend settings, no trend",
        **NO_SKILL,
        strategy=Coin,
        tries=averages,
    ),
    Case(
        "Luck after many tries",
        "The best of 1,000 random ones, and nobody told the report",
        **NO_SKILL,
        strategy=Coin,
        tries=coins,
        told=False,
    ),
    Case("Sees the future", "Uses tomorrow's close", **CHEAT, strategy=lambda _: Rule(tomorrow)),
    Case(
        "Sees the future",
        "Compares with the average of the whole history",
        **CHEAT,
        strategy=lambda _: Rule(whole_average),
    ),
    Case(
        "Sees the future",
        "Smooths the price with the next two days",
        **CHEAT,
        strategy=lambda _: Rule(centered),
    ),
    Case(
        "Sees the future",
        "Hides it in a ready-made column",
        **CHEAT,
        strategy=lambda _: Rule(ready_made),
    ),
    Case(
        "Dies after costs",
        "Real pattern, costs eat it",
        **NO_SKILL,
        strategy=lambda _: Rule(after_a_fall),
        prices={"bounce": 0.0007},
        cost=10.0,
    ),
    Case(
        "Dies after costs",
        "The same, but the costs were left at zero",
        **NO_SKILL,
        strategy=lambda _: Rule(after_a_fall),
        prices={"bounce": 0.0007},
        cost=0.0,
    ),
    Case(
        "A real edge",
        "Small edge, 10 years",
        **SKILL,
        strategy=lambda _: Trend(),
        prices={"trend": 0.0005},
    ),
    Case(
        "A real edge",
        "Small edge, 30 years",
        **SKILL,
        strategy=lambda _: Trend(),
        prices={"trend": 0.0005, "years": 30},
    ),
    Case(
        "A real edge",
        "Clear edge, 10 years",
        **SKILL,
        strategy=lambda _: Trend(),
        prices={"trend": 0.001},
    ),
    Case(
        "A real edge",
        "Clear edge, best of 1,000 settings",
        **SKILL,
        strategy=lambda _: Trend(),
        prices={"trend": 0.001},
        tries=near,
    ),
    # Nobody can count what is not mentioned. This shows how much that costs.
    Case(
        "Tries nobody mentioned",
        "The best of 300, invested 80% of 20 good years",
        **NO_SKILL,
        strategy=Coin,
        prices={"drift": 0.09, "years": 20},
        cost=1.0,
        tries=many_owners,
        told=False,
    ),
]


def judge(number: int, run: int) -> tuple[str, dict[str, str], float]:
    """Build one market, one result, and one report; return what the report said."""
    case, seed = CASES[number], 100_000 * number + run + 50_000
    data = market(np.random.default_rng(seed), **case.prices)
    if case.name.startswith("Hides"):
        data["Signal"] = tomorrow(data)
    settings, search, strategy = config(case.cost), None, case.strategy(seed)
    if case.tries:
        kind, space = case.tries(run + 5_000)
        found = GridSearchOptimizer(verbose=False).optimize(data, settings, kind, space)
        strategy = kind(**{name: type(space[name][0])(found.iloc[0][name]) for name in space})
        search = found if case.told else None
    results = Backtest(data, settings).run([strategy])
    report = results.report(search=search)
    sharpe = results.get_strategy(strategy.get_name()).metrics["sharpe_ratio"]
    return report.verdict, {check.key: check.mark for check in report.checks}, sharpe


def true_sharpe(case: Case) -> float:
    """Return the Sharpe ratio over 1,000 simulated years: the worth no single test can see."""
    data = market(np.random.default_rng(1), **{**case.prices, "years": 1000})
    settings = config(case.cost).model_copy(update={"periods_per_year": YEAR})
    strategy = case.strategy(1)
    result = Backtest(data, settings).run([strategy]).get_strategy(strategy.get_name())
    return float(result.metrics["sharpe_ratio"])


def margin(share: float, runs: int) -> float:
    """Return half the width of the 95% Wilson interval."""
    z = 1.96
    return z / (1 + z * z / runs) * sqrt(share * (1 - share) / runs + z * z / (4 * runs * runs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--search-runs", type=int, help="runs for the cases with 1,000 tries")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only", help="part of a case name")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    rows = []
    for number, case in enumerate(CASES):
        if args.only and args.only.lower() not in f"{case.group} {case.name}".lower():
            continue
        runs = args.search_runs or args.runs if case.tries else args.runs
        said = Parallel(n_jobs=args.jobs)(delayed(judge)(number, run) for run in range(runs))
        headlines = Counter(headline for headline, _, _ in said)
        right = sum(headlines[h] for h in case.right) / runs
        wrong = sum(headlines[h] for h in case.wrong) / runs
        passed = {
            key: round(sum(marks.get(key) == "pass" for _, marks, _ in said) / runs, 3)
            for key in said[0][1]
        }
        row = {
            "group": case.group,
            "case": case.name,
            "runs": runs,
            "right": right,
            "unsure": 1 - right - wrong,
            "wrong": wrong,
            "margin": max(margin(right, runs), margin(wrong, runs)),
            "seen_sharpe": float(np.median([sharpe for _, _, sharpe in said])),
            "true_sharpe": None if case.tries or case.right == (FUTURE,) else true_sharpe(case),
            "headlines": dict(headlines.most_common()),
            "passed": passed,
        }
        rows.append(row)
        print(
            f"{case.group:24s} {case.name:58s} right {right:6.1%}  unsure {row['unsure']:6.1%}  "
            f"wrong {wrong:6.1%}  {row['headlines']}  true {row['true_sharpe']} {passed}",
            flush=True,
        )
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
