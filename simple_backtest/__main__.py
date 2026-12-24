"""Make a first report without writing code: ``python -m simple_backtest [prices.csv]``."""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from simple_backtest import Backtest, BacktestConfig, VectorStrategy
from simple_backtest.prices import SplitQuestion, load
from simple_backtest.utils.validation import BacktestError


class AboveAverage(VectorStrategy):
    """Hold while the close is above its average of the last ``window`` bars."""

    def __init__(self, window: int = 100):
        super().__init__(name=f"Above its {window}-bar average")
        self.window = self.required_history = window

    def signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        return (close > close.rolling(self.window).mean()).astype(float)


def invented_prices(days: int = 2000) -> pd.DataFrame:
    """Return a random walk; it never happened and says nothing about any market."""
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, days)))
    opened = np.r_[100.0, close[:-1]]
    spread = rng.uniform(0, 0.008, (2, days))
    return pd.DataFrame(
        {
            "Open": opened,
            "High": np.maximum(opened, close) * (1 + spread[0]),
            "Low": np.minimum(opened, close) * (1 - spread[1]),
            "Close": close,
        },
        index=pd.bdate_range("2017-01-02", periods=days),
    )


def split(text: str) -> tuple[str, float]:
    """Read one ``DATE=RATIO`` argument."""
    day, _, ratio = text.partition("=")
    return str(pd.Timestamp(day).date()), float(ratio)


def main(arguments: list[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m simple_backtest",
        description="Test one simple rule on your prices and write the report: "
        "hold while the close is above its average.",
    )
    parser.add_argument("prices", nargs="?", type=Path, help="CSV file (default: invented prices)")
    parser.add_argument("--window", type=int, default=100, help="bars in the average (default 100)")
    parser.add_argument(
        "--split",
        type=split,
        action="append",
        metavar="DATE=RATIO",
        help="correct a stock split, such as 2020-08-31=4 for 4-for-1",
    )
    parser.add_argument("--no-split", action="store_true", help="every price jump in it is real")
    parser.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    options = parser.parse_args(arguments)
    if options.window < 1:
        parser.error("--window must be at least 1")

    try:
        data = invented_prices()
        notes: list[str] = []
        if options.prices:
            splits = {} if options.no_split else dict(options.split) if options.split else None
            data, notes = load(options.prices, splits)
        for note in notes:
            print(f"Note: {note}")
        if len(data) <= options.window + 1:
            raise ValueError(
                f"it has {len(data):,} rows, and the average alone needs {options.window}. "
                f"Try a shorter one, such as --window {max(len(data) // 5, 1)}."
            )
        config = BacktestConfig(
            initial_capital=10_000, lookback_period=options.window, slippage_bps=5
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the notes above say it better
            results = Backtest(data, config).run([AboveAverage(options.window)])
    except IsADirectoryError:
        print(f"{options.prices} is a folder. Name the CSV file inside it.", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"There is no file {options.prices}", file=sys.stderr)
        return 1
    except SplitQuestion as question:
        print(
            f"{question.finding}\nIf it was a split, add --split {question.day}={question.ratio:g}. "
            "If the move was real, add --no-split.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, BacktestError) as error:
        print(f"Could not test this file: {error}", file=sys.stderr)
        return 1

    subject = options.prices.stem if options.prices else "invented prices"
    report = results.report(options.output, subject=subject)
    print(f"{report.verdict} {options.output.resolve()}")
    if report.needs:
        print(report.needs)
    if not options.prices:
        print("The prices are invented. Use your own: python -m simple_backtest prices.csv")
    if options.open:
        report.open()
    return 0


if __name__ == "__main__":
    sys.exit(main())
