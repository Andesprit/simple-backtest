"""Rules that bring tomorrow with them, and honest rules that must not be accused."""

import numpy as np
import pandas as pd
import pytest

from simple_backtest import (
    Backtest,
    BacktestConfig,
    BuyAndHoldStrategy,
    DCAStrategy,
    MovingAverageStrategy,
    Strategy,
    VectorStrategy,
    check_lookahead,
)


def market(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_t(5, n) * 0.009 + 0.0002))
    opened = np.r_[100, close[:-1]]
    return pd.DataFrame(
        {
            "Open": opened,
            "High": np.maximum(opened, close) * 1.004,
            "Low": np.minimum(opened, close) * 0.996,
            "Close": close,
        },
        index=pd.bdate_range("2015-01-01", periods=n),
    )


PRICES = market()
CONFIG = BacktestConfig(lookback_period=30, slippage_bps=2, parallel_execution=False)


class Rule(VectorStrategy):
    def __init__(self, rule):
        super().__init__(name="Rule")
        self.rule = rule

    def signals(self, data):
        return self.rule(self, data).astype(float)


class EachBar(Strategy):
    def __init__(self, rule, **things):
        super().__init__(name="EachBar")
        self.rule = rule
        vars(self).update(things)

    def predict(self, data, trade_history):
        wanted = self.rule(self, data)
        if wanted and not self.has_position():
            return self.buy_budget(self.get_cash())
        return self.sell_all() if self.has_position() and not wanted else self.hold()


def helper(day):
    return PRICES["Close"].asof(day + pd.offsets.BDay(1))


def remembered(self, data):
    if not hasattr(self, "first"):
        self.first = data["Close"].shift(-1) > data["Close"]
    return self.first.reindex(data.index)


def closure(table):
    return lambda self, data: (table["Close"].shift(-1) > table["Close"]).reindex(data.index)


def rises(self, data):
    return self.table["Close"].asof(data.index[-1] + pd.offsets.BDay(1)) > data["Close"].iloc[-1]


CHEATS = {
    "a table in the notebook": Rule(
        lambda self, data: (PRICES["Close"].shift(-1) > PRICES["Close"]).reindex(data.index)
    ),
    "a table inside a function": Rule(closure(PRICES)),
    "the first call remembered": Rule(remembered),
    "a helper that knows the table": EachBar(
        lambda self, data: helper(data.index[-1]) > data["Close"].iloc[-1]
    ),
    "a table in the constructor": EachBar(rises, table=PRICES),
    "a list of numbers by position": EachBar(
        lambda self, data: self.later[self.seen(data)] > data["Close"].iloc[-1],
        later=PRICES["Close"].shift(-1).ffill().tolist(),
        seen=lambda data: len(pd.bdate_range("2015-01-01", data.index[-1])) - 1,
    ),
}


def ask(strategy, data=PRICES, config=CONFIG, **engine):
    report = Backtest(data, config, **engine).run([strategy]).report()
    return report.verdict, next(check for check in report.checks if check.key == "future")


@pytest.mark.parametrize("cheat", CHEATS.values(), ids=CHEATS)
def test_a_rule_that_carries_tomorrow_is_caught(cheat):
    verdict, future = ask(cheat)
    assert (verdict, future.mark) == ("It saw the future.", "fail")


def test_a_weak_leak_from_a_table_is_never_waved_through():
    smooth = PRICES["Close"].rolling(41, center=True).mean()
    slow = EachBar(lambda self, data: smooth.asof(data.index[-1]) > data["Close"].iloc[-1])
    verdict, future = ask(slow)
    assert future.mark == "open" and "smooth" in future.answer
    assert verdict != "Holds up so far."

    check = check_lookahead(
        Rule(lambda self, data: (smooth > PRICES["Close"]).reindex(data.index)), PRICES
    )
    assert check.passed is None and check.brought == ("smooth", "PRICES")


def test_a_file_a_trained_model_and_a_price_function_are_not_checked():
    class Model:
        def fit(self):
            self.coef_ = 1.0
            return self

    trained = EachBar(lambda self, data: self.model.coef_ > 0, model=Model().fit())
    assert "model" in ask(trained)[1].answer

    def from_disk(self, data):
        return pd.read_csv("prices.csv") if data is None else data["Close"].iloc[-1] > 100

    assert "read_csv()" in ask(EachBar(from_disk))[1].answer

    custom = CONFIG.model_copy(update={"execution_price": "custom"})
    honest = Rule(lambda self, data: data["Close"] > data["Close"].rolling(20).mean())
    cheap = lambda bar: PRICES["Low"].loc[bar.name :].iloc[:3].min()  # noqa: E731
    assert ask(honest, config=custom, execution_price_extractor=cheap)[1].mark == "open"
    middle = lambda bar: (bar["Open"] + bar["Close"]) / 2  # noqa: E731
    assert ask(honest, config=custom, execution_price_extractor=middle)[1].mark == "pass"


def test_a_leak_in_the_volume_is_not_waved_through():
    data = PRICES.assign(Volume=np.where(PRICES["Close"].shift(-1) > PRICES["Close"], 2e6, 1e6))
    verdict, future = ask(Rule(lambda self, data: data["Volume"] > 1.5e6), data)
    assert (verdict, future.mark) == ("Not proven.", "doubt")


def test_a_leak_on_one_day_in_forty_is_caught():
    def rule(self, data):
        close = data["Close"]
        honest = close > close.rolling(20).mean()
        return honest.where(np.arange(len(data)) % 40 != 0, close.shift(-1) > close)

    assert check_lookahead(Rule(rule), PRICES).passed is False


def own_history(self, data):
    self.closes.append(float(data["Close"].iloc[-1]))
    return self.closes[-1] > np.mean(self.closes[-20:])


def drawn_later(self, data):
    self.average = data["Close"].rolling(20).mean()
    return data["Close"] > self.average


HONEST = {
    "keeps its own history": lambda: EachBar(own_history, closes=[]),
    "has a long list of settings": lambda: EachBar(
        lambda self, data: data["Close"].iloc[-1] > data["Close"].iloc[-20:].mean(),
        windows=list(range(2, 200)),
    ),
    "keeps its average": lambda: Rule(drawn_later),
    "moving average": lambda: MovingAverageStrategy(5, 20, 10),
    "holding": lambda: BuyAndHoldStrategy(10),
    "monthly buys": lambda: DCAStrategy(100, 21),
    "a tight stop": lambda: StopEveryDay(),
}


class StopEveryDay(Strategy):
    """Buy again after every stop, so falling days are the ones that end without a position."""

    def predict(self, data, trade_history):
        if self.has_position():
            return self.hold()
        return self.buy_budget(self.get_cash(), stop_loss=0.003)


@pytest.mark.parametrize("make", HONEST.values(), ids=HONEST)
def test_honest_rules_are_not_accused(make):
    strategy = make()
    assert ask(strategy)[1].mark == "pass"


def test_a_rule_may_hold_settings_of_any_shape():
    odd = [1, (2, 3), [4, [5, 6]], {"a": np.array(7)}, np.array(8), None, "x", {1, 2}, object()]

    def rule(strategy, data):
        return data["Close"] > data["Close"].rolling(strategy.settings[0] + 9).mean()

    for settings in (odd, tuple(odd), dict(enumerate(odd))):
        strategy = Rule(rule)
        strategy.settings = settings
        result = Backtest(PRICES, CONFIG).run([strategy])
        assert "We found no sign" in result.report().checks[0].answer
