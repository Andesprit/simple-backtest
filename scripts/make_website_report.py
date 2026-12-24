"""Make the report shown on the website, from real Bitcoin prices.

It writes the whole report, and its first part for the home page. The first part borrows the
fonts of the site, so it is a small file and the home page stays fast.

Daily candles come from Binance's public market-data service and are kept in
build/bitcoin. The dates are fixed, so every run gives the same page.

Run: uv run python scripts/make_website_report.py
"""

import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

from simple_backtest import Backtest, BacktestConfig, GridSearchOptimizer, VectorStrategy

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "bitcoin"
START, END = pd.Timestamp("2017-08-17"), pd.Timestamp("2026-11-30")
URL = (
    "https://data-api.binance.vision/api/v3/klines"
    "?symbol=BTCUSDT&interval=1d&startTime={}&endTime={}&limit=1000"
)


class Trend(VectorStrategy):
    """Hold while the fast average is above the slow one."""

    def __init__(self, fast: int = 20, slow: int = 100):
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        super().__init__(name=f"Trend {fast}/{slow}")
        self.fast, self.slow, self.required_history = fast, slow, slow

    def signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["Close"]
        fast, slow = close.rolling(self.fast).mean(), close.rolling(self.slow).mean()
        return (fast > slow).astype(float)


def bitcoin() -> pd.DataFrame:
    """Return daily candles, one saved file per year."""
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in range(START.year, END.year + 1):
        path = CACHE / f"{year}.json"
        if not path.exists():
            first = pd.Timestamp(year, 1, 1).value // 10**6
            last = pd.Timestamp(year + 1, 1, 1).value // 10**6 - 1
            with urllib.request.urlopen(URL.format(first, last), timeout=60) as reply:
                path.write_bytes(reply.read())
        rows += json.loads(path.read_text())
    frame = pd.DataFrame(
        [row[:6] for row in rows], columns=["time", "Open", "High", "Low", "Close", "Volume"]
    )
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("time"), unit="ms"), name=None)
    return frame.astype(float).loc[START:END]


def first_part(page: str) -> str:
    """Keep the report down to its questions, without its own fonts, script, and chart data."""
    head, _, rest = page.partition("@font-face")
    fonts, _, rest = rest.partition(":root")
    kept, _, _ = rest.partition('<div class="pair">')
    fonts = re.sub(
        r'url\(data:[^)]*\) format\("woff2"\)', "url(FONT) format('woff2')", "@font-face" + fonts
    )
    for name in ("jetbrains-mono-latin", "familjen-grotesk-latin"):
        fonts = fonts.replace("url(FONT)", f"url(fonts/{name}.woff2)", 1)
    kept = re.sub(r"<script.*?</script>", "", kept, flags=re.DOTALL)
    kept = kept.replace('class="explore" tabindex="0"', 'class="explore"')
    robots = '<meta name="robots" content="noindex">\n<title>'
    return f"{head}{fonts}:root{kept}</main></body></html>\n".replace("<title>", robots, 1)


def main() -> None:
    data = bitcoin()
    config = BacktestConfig(
        initial_capital=10_000,
        lookback_period=200,
        commission_value=0.001,
        slippage_bps=5,
        periods_per_year=365,
    )
    space = {"fast": list(range(2, 62, 2)), "slow": list(range(20, 202, 5))}
    started = time.perf_counter()
    search = GridSearchOptimizer(verbose=False).optimize(data, config, Trend, space)
    print(f"{len(search):,} versions in {time.perf_counter() - started:.2f} s")

    best = Trend(fast=int(search.fast[0]), slow=int(search.slow[0]))
    started = time.perf_counter()
    report = (
        Backtest(data, config)
        .run([best])
        .report(ROOT / "website" / "report.html", search=search, subject="Bitcoin")
    )
    (ROOT / "website" / "report-top.html").write_text(first_part(report.html), encoding="utf-8")
    print(f"{report} in {time.perf_counter() - started:.2f} s")
    for check in report.checks:
        print(f"  {check.mark:5s} {check.question} {check.answer}")


if __name__ == "__main__":
    main()
