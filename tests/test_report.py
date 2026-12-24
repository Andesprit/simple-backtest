"""The one-line report: facts that add up, honest marks, and a file that stands alone."""

import json
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest
from test_evidence import Cross, Rule, market
from test_worked_examples import Wanted, random_market, random_rules, settings_for

from simple_backtest import (
    Backtest,
    BacktestConfig,
    BuyAndHoldStrategy,
    DCAStrategy,
    GridSearchOptimizer,
    MovingAverageStrategy,
    Strategy,
    VectorStrategy,
)
from simple_backtest.report.evidence import build_ledger, cost_tolerance, luck_test

CONFIG = BacktestConfig.default(lookback_period=60, slippage_bps=5)


class Balanced(HTMLParser):
    """Fail on a closing tag that does not match the last open one."""

    VOID = {"meta", "link", "br", "img"}

    def __init__(self):
        super().__init__()
        self.open_tags, self.text = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.open_tags.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass  # <path/> opens and closes itself

    def handle_endtag(self, tag):
        assert self.open_tags.pop() == tag

    def handle_data(self, data):
        if not {"style", "script"} & set(self.open_tags):
            self.text.append(data)


def read(html):
    parser = Balanced()
    parser.feed(html)
    assert parser.open_tags == []
    return " ".join(" ".join(parser.text).split())


def marks(report):
    return {check.key: check.mark for check in report.checks}


@pytest.mark.parametrize("seed", range(40))
def test_the_ledger_explains_every_cent(seed):
    rng, frame, target = random_market(seed)
    rules = random_rules(rng)
    result = Backtest(frame, settings_for(rules, seed % 2)).run(
        [Wanted(target, rules["stop_loss"])]
    )
    config = settings_for(rules, seed % 2)
    for part in (result.get_strategy("Wanted"), result.benchmark):
        ledger = build_ledger(part, config, frame["Close"].iloc[-1])
        assert abs(ledger.gap) < 1e-6
        assert ledger.commission > 0


def test_one_line_writes_one_file_that_needs_nothing_else(tmp_path):
    path = tmp_path / "report.html"
    report = Backtest(market(900), CONFIG).run([Cross(5, 40)]).report(path)

    html = path.read_text(encoding="utf-8")
    assert html == report.html
    assert len(html) < 500_000
    # Nothing is fetched: no scripts, styles, fonts, or images from anywhere else.
    assert not re.search(r"""(src|href)=["'](?!data:|#)""", html)
    assert "@import" not in html and not re.search(r"url\((?!data:)", html)

    text = read(html)
    for words in (
        "Before you believe it",
        "Where the money went",
        "It matches the account to the cent",
    ):
        assert words in text
    assert report.verdict in text
    series = json.loads(re.search(r'class="series">(.*?)</script>', html, re.S).group(1))
    assert len({len(values) for values in series.values()}) == 1


@pytest.mark.parametrize(
    "strategy",
    [
        BuyAndHoldStrategy(shares=10),
        DCAStrategy(investment_amount=500, interval_days=30),
        MovingAverageStrategy(5, 40, 50),
        Rule(lambda d: pd.Series(0.0, index=d.index)),
        Rule(lambda d: pd.Series(-1.0, index=d.index)),
        Rule(lambda d: np.sign(d["Close"].diff(3))),
    ],
    ids=["hold", "dca", "per bar", "idle", "short", "long and short"],
)
@pytest.mark.parametrize("rows", [64, 130, 700])
def test_every_kind_of_strategy_gets_a_page(strategy, rows):
    report = Backtest(market(rows, seed=rows), CONFIG).run([strategy]).report()
    text = read(report.html)
    assert not re.search(r"\b(nan|inf|None)\b", text), text
    assert report.verdict


def test_intraday_and_timezone_data_get_a_page():
    data = market(400)
    data.index = pd.date_range("2024-03-01 09:30", periods=400, freq="15min", tz="Europe/Madrid")
    text = read(Backtest(data, CONFIG).run([Cross(3, 20)]).report().html)
    assert "nan" not in text


def test_reading_the_future_overrides_everything():
    cheat = Rule(lambda d: (d["Close"].shift(-1) > d["Close"]).astype(float))
    report = Backtest(market(600), CONFIG).run([cheat]).report()
    assert report.verdict == "It saw the future."
    assert marks(report)["future"] == "fail"


def test_a_rule_tuned_on_noise_is_not_praised():
    data = market(1500, seed=4)
    search = GridSearchOptimizer(verbose=False).optimize(
        data, CONFIG, Cross, {"fast": list(range(2, 20)), "slow": list(range(20, 60, 2))}
    )
    best = Cross(int(search.fast[0]), int(search.slow[0]))
    report = Backtest(data, CONFIG).run([best]).report(search=search)
    text = read(report.html)
    assert report.verdict in ("Probably luck.", "Not proven.", "It lost money.")
    assert marks(report)["tuning"] in ("fail", "doubt")
    assert "Every version that was tried" in text and "360 versions were tested" in text


def test_praise_is_possible_but_careful():
    # A market with real, slow trends that a crossover can follow.
    rng = np.random.default_rng(5)
    trend = np.repeat(rng.permutation([0.003, -0.003] * 40), 60)
    close = 100 * np.exp(np.cumsum(trend + rng.normal(0, 0.01, len(trend))))
    data = market(len(trend))
    data = data.assign(Open=np.r_[close[0], close[:-1]], Close=close)
    data["High"], data["Low"] = (
        data[["Open", "Close"]].max(axis=1),
        data[["Open", "Close"]].min(axis=1),
    )
    report = Backtest(data, CONFIG).run([Cross(3, 20)]).report()
    assert report.verdict == "Holds up so far."
    assert set(marks(report).values()) == {"pass"}
    assert "more than more" not in report.html


def test_names_are_escaped():
    strategy = Cross()
    strategy._name = "<script>alert(1)</script>"
    html = Backtest(market(), CONFIG).run([strategy]).report(title="a <b> & c", subject="<i>").html
    assert "<script>alert" not in html and "a &lt;b&gt; &amp; c" in html and "<i>" not in html


def test_the_best_of_several_strategies_is_said_to_be_picked():
    results = Backtest(market(900, drift=0.001), CONFIG).run(
        [Cross(k, 40) for k in (3, 5, 8, 13)][:1]
    )
    assert "best of" not in read(results.report().html)

    names = []
    strategies = []
    for k in (3, 5, 8, 13):
        strategies.append(Cross(k, 40))
        strategies[-1]._name = f"Cross {k}"
        names.append(f"Cross {k}")
    results = Backtest(market(900, drift=0.003), CONFIG).run(strategies)
    assert results.report().checks != results.report(strategy=names[0]).checks


def test_a_useful_error_when_there_is_nothing_to_report(tmp_path):
    results = Backtest(market(), CONFIG).run([Cross()])
    with pytest.raises(ValueError, match="returned by an optimizer"):
        results.report(search=pd.DataFrame({"fast": [1]}))
    with pytest.raises(ValueError, match="Save the report first"):
        results.report().open()
    detached = type(results)(dict(results.items())).get_strategy("Cross")
    with pytest.raises(ValueError, match="not made by Backtest.run"):
        detached.report(tmp_path / "x.html")


def test_luck_test_by_hand():
    # Four days up 10%, then sixteen flat days. Invested for exactly the four good days.
    weights = np.array([1.0] * 4 + [0.0] * 16)
    prices = 100 * 1.1 ** np.array([0, 1, 2, 3] + [4] * 17)
    test = luck_test(weights, prices, years=1)
    assert test.actual == pytest.approx((1.1**4 - 1) * 100)
    assert (len(test.others), test.as_good) == (19, 0)
    assert test.chance == pytest.approx(1 / 20)
    # Starting one day late or early catches three of the four good days.
    assert np.sort(test.others)[-2:] == pytest.approx([(1.1**3 - 1) * 100] * 2)
    assert luck_test(np.ones(50), np.arange(1, 52), 1) is None


def test_cost_tolerance_by_hand():
    # One buy and one sell at 1% each, and 5% left. 1 - k * 1% twice, times 1.05 / 0.99^2 = 1
    # gives k = (1 - 0.99 / sqrt(1.05)) * 100 = 3.386.
    class Fake:
        portfolio_values = pd.Series([100.0, 105.0])
        trade_history = [
            {"signal": s, "shares": 1, "price": 100.0, "commission": 1.0, "portfolio_value": 100.0}
            for s in ("buy", "sell")
        ]

    config = BacktestConfig(initial_capital=100)
    assert cost_tolerance(Fake, config) == pytest.approx(3.386, abs=0.001)


def test_the_command_line_goes_from_nothing_to_a_page(tmp_path, capsys):
    from simple_backtest.__main__ import main

    page = tmp_path / "demo.html"
    assert main(["-o", str(page)]) == 0
    assert "invented" in capsys.readouterr().out
    assert "invented prices" in read(page.read_text(encoding="utf-8"))

    prices = tmp_path / "Gold.csv"
    market(300).rename(columns=str.lower).rename_axis("date").iloc[::-1].to_csv(prices)
    assert main([str(prices), "--window", "50", "-o", str(page)]) == 0
    assert "on Gold became" in read(page.read_text(encoding="utf-8"))

    prices.write_text("date,price\n2020-01-01,1\n")
    assert main([str(prices), "-o", str(page)]) == 1
    assert "no column named Open" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.csv")]) == 1


def test_a_losing_rule_is_never_told_it_took_more_risk():
    falling = market(130, seed=130)
    report = Backtest(falling, CONFIG).run([BuyAndHoldStrategy(shares=10)]).report()
    answer = next(check.answer for check in report.checks if check.key == "holding")
    assert answer == "It did better than holding, but it still lost money."


def test_a_few_months_are_not_stretched_into_a_yearly_rate():
    short = read(Backtest(market(130), CONFIG).run([Cross(5, 20)]).report().html)
    long = read(Backtest(market(900), CONFIG).run([Cross(5, 20)]).report().html)
    assert "in 70 days" in short and "Growth a year" not in short and "a year −" not in short
    assert "Growth a year" in long


def test_the_strategies_not_chosen_are_still_named():
    run = Backtest(market(300), CONFIG).run([Cross(5, 20), MovingAverageStrategy(5, 40, 50)])
    text = read(run.report().html)
    assert all(name in text for name in run.list_strategies())
    assert "The other strategies in this run" in text and text.count("(this page)") == 1
    alone = Backtest(market(300), CONFIG).run([Cross(5, 20)]).report().html
    assert "The other strategies" not in alone


def test_short_histories_use_hours_and_leave_out_the_year_table():
    data = market(300)
    data.index = pd.date_range("2024-01-02 09:30", periods=300, freq="5min")
    text = read(Backtest(data, CONFIG).run([Cross(5, 20)]).report().html)
    assert " 0 days" not in text and "minutes" in text and "Year by year" not in text


def test_the_money_is_never_shown_without_a_caution():
    html = Backtest(market(900), CONFIG).run([Cross(5, 40)]).report().html
    opening = html[html.index("<h1>") : html.index("</header>")]
    assert "This is a test on past prices, not advice." in opening


class ReadyMade(VectorStrategy):
    def signals(self, data):
        return (data["Signal"] > 0).astype(float)


class ReadyMadeByBar(Strategy):
    def predict(self, data, trade_history):
        wanted = data["Signal"].iloc[-1] > 0
        if wanted and not self.has_position():
            return self.buy_budget(self.get_cash())
        if not wanted and self.has_position():
            return self.sell_all()
        return self.hold()


SIGNALS = {
    "tomorrow's direction": lambda close: (close.shift(-1) > close).astype(float),
    "tomorrow's close against today's": lambda close: close.shift(-1) - close,
    "the return of the next five days": lambda close: close.shift(-5) / close - 1,
}


@pytest.mark.parametrize("kind", [ReadyMade, ReadyMadeByBar])
@pytest.mark.parametrize("signal", SIGNALS.values(), ids=SIGNALS)
def test_a_ready_made_column_that_knows_tomorrow_is_caught(kind, signal):
    frame = market()
    frame["Signal"] = signal(frame["Close"])
    report = Backtest(frame, CONFIG).run([kind()]).report()
    assert report.verdict == "It saw the future."
    assert "Signal" in report.checks[0].answer


@pytest.mark.parametrize("kind", [ReadyMade, ReadyMadeByBar])
def test_an_honest_ready_made_column_is_named_as_not_checked(kind):
    frame = market()
    frame["Signal"] = frame["Close"] - frame["Close"].rolling(10).mean()
    report = Backtest(frame, CONFIG).run([kind()]).report()
    assert report.checks[0].mark == "open"
    assert "(Signal)" in report.checks[0].answer
    assert report.verdict != "Holds up so far."


@pytest.mark.parametrize("strategy", [Cross(), MovingAverageStrategy(5, 20, 1)])
def test_a_column_the_strategy_does_not_use_changes_nothing(strategy):
    frame = market()
    plain = Backtest(frame, CONFIG).run([strategy]).report()
    frame["Adj Close"] = frame["Close"].shift(-1).ffill()
    assert Backtest(frame, CONFIG).run([strategy]).report().verdict == plain.verdict
    assert plain.checks[0].mark == "pass"


def test_refused_orders_are_never_silent():
    class TooMuch(MovingAverageStrategy):
        def predict(self, data, trade_history):
            return self.buy(10**6)

    never = Backtest(market(), CONFIG).run([TooMuch(5, 20, 10)]).report()
    assert never.verdict == "It never traded."
    assert "orders were refused because there was not enough cash. buy_budget()" in read(never.html)

    class Greedy(MovingAverageStrategy):
        def predict(self, data, trade_history):
            return self.buy_budget(1e9) if not self.has_position() else self.buy(10**6)

    assert "refused because" in read(
        Backtest(market(), CONFIG).run([Greedy(5, 20, 10)]).report().html
    )
