"""What the page says would change "Not proven." must be true when we do it."""

import re

import numpy as np
import pandas as pd
import pytest

from simple_backtest import Backtest, BacktestConfig, VectorStrategy

DAYS = 1260


class Steps(VectorStrategy):
    """Hold on days drawn from a seed, so the market can pay for exactly those."""

    def __init__(self, seed, stay=6):
        super().__init__(name="Steps")
        self.seed, self.stay = seed, stay

    def signals(self, data):
        return pd.Series(np.resize(self.days(), len(data)), index=data.index).astype(float)

    def days(self):
        return np.repeat(
            np.random.default_rng(self.seed).random(DAYS // self.stay) < 0.5, self.stay
        )


def market(moves):
    close = 100 * np.exp(np.cumsum(moves))
    opened = np.r_[100, close[:-1]]
    return pd.DataFrame(
        {
            "Open": opened,
            "High": np.maximum(opened, close),
            "Low": np.minimum(opened, close),
            "Close": close,
        },
        index=pd.bdate_range("2000-01-03", periods=len(moves)),
    )


def history(edge, seed, stay=6):
    """Return moves and a rule where a held day pays ``edge`` more than another one."""
    rule = Steps(seed, stay)
    moves = np.random.default_rng(1000 + seed).normal(0, 0.01, DAYS)
    return moves + np.r_[0, np.where(rule.days()[:-1], edge, -edge)], rule


def judge(moves, rule, cost=2.0):
    config = BacktestConfig(
        lookback_period=1, slippage_bps=cost, commission_value=0.0, parallel_execution=False
    )
    report = Backtest(market(moves), config).run([rule]).report()
    return report, {check.key: check.mark for check in report.checks}


def number(pattern, text):
    return float(re.search(pattern, text)[1])


def test_the_years_it_asks_for_are_enough_and_not_too_many():
    asked = 0
    for seed in range(12):
        moves, rule = history(0.0009, seed)
        report, marks = judge(moves, rule)
        if report.verdict != "Not proven." or not re.search(r"about \d+ more year", report.needs):
            continue
        assert marks["holding"] == "pass"
        asked += 1
        have = DAYS / 261
        extra = number(r"about (\d+) more year", report.needs)
        copies = (have + extra) / have
        # The same history again and again is "years like the last ones", give or take 5% because
        # the day before the first trade counts only once.
        enough = np.tile(moves, int(np.ceil(copies * 1.05)))
        assert judge(enough, rule)[1]["tuning"] == "pass"
        if int(copies * 0.7) >= 2:
            short = np.tile(moves, int(copies * 0.7))
            assert judge(short, rule)[1]["tuning"] != "pass"
    assert asked >= 3


def test_the_cost_it_asks_for_is_enough():
    tried = 0
    for seed in range(12):
        moves, rule = history(0.003, seed, stay=2)
        report, marks = judge(moves, rule, cost=40.0)
        if marks.get("costs") not in ("doubt", "fail") or report.verdict != "Not proven.":
            continue
        tried += 1
        assert "not 0.4%" in report.needs
        wanted = number(r"at most ([\d.]+)% a trade", report.needs)
        after = judge(moves, rule, cost=wanted * 100)[1]
        assert after["costs"] == "pass" and after["holding"] == "pass"
    assert tried >= 3


def test_only_an_unproven_result_gets_the_question_and_the_future_comes_first():
    moves, rule = history(-0.002, 1)
    lost, _ = judge(moves, rule)
    assert lost.needs is None and "What would have to be true?" not in lost.html

    moves, rule = history(0.0009, 0)
    data = market(moves).assign(Mood=np.arange(DAYS) % 7)

    class Moody(Steps):
        def signals(self, data):
            return super().signals(data) * (data["Mood"] >= 0)

    report = Backtest(data, BacktestConfig(lookback_period=1)).run([Moody(0)]).report()
    if report.verdict == "Not proven.":
        assert "First the report must" in report.needs and 'class="needs"' not in report.html
    else:
        pytest.fail(report.verdict)


def test_a_result_that_time_cannot_settle_says_so():
    said = [judge(*history(0.0009, seed))[0].needs for seed in range(12)]
    assert any(text and "years alone cannot settle it" in text for text in said)
    assert not any(text and re.search(r"about \d{3}", text) for text in said)
