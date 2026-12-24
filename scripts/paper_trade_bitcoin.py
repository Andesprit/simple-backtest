"""Paper-trade two bitcoin breakout strategies on live Binance daily candles.

1. "55/20": buy at a 55-day closing high, sell at a 20-day closing low.
2. "Blend": the money split in six equal parts, one per combination of a 40, 55
   or 70-day high with a 20 or 30-day low.

Every part also has an ATR trailing stop: sell when the close falls below the
22-day high minus 3 times the 22-day average true range, then buy back at the end
of the week if its breakout signal is still on. No leverage. Signals are decided
at a daily close (00:00 UTC) and filled at the next open with 0.1% commission
plus 5 bps slippage; idle cash earns the 3-month T-bill rate. This matches
notebooks/10_multi_asset_strategy_plan.ipynb.

Settings and the start day are frozen. Each run rebuilds the whole paper history
from START, so missed runs cost nothing. No orders are sent anywhere.

Run: uv run python scripts/paper_trade_bitcoin.py
Dry run from an earlier day: uv run python scripts/paper_trade_bitcoin.py --start 2026-01-01
"""

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from simple_backtest import Backtest, BacktestConfig, VectorStrategy

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2026-10-16")  # first paper day, UTC; never change once started
SINGLE = (55, 20)
BLEND = [(high, low) for high in (40, 55, 70) for low in (20, 30)]
ATR_DAYS, ATR_MULT = 22, 3.0
WARMUP = 120  # days of history before START, enough for a 70-day high and the ATR


def binance_daily(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Daily BTC/USDT candles opened in [start, end) from Binance's public market-data API."""
    url = (
        "https://data-api.binance.vision/api/v3/klines"
        "?symbol=BTCUSDT&interval=1d&startTime={}&endTime={}&limit=1000"
    )
    start_ms, end_ms = (int(t.tz_localize("UTC").timestamp() * 1000) for t in (start, end))
    rows = []
    while start_ms < end_ms:
        with urllib.request.urlopen(url.format(start_ms, end_ms - 1), timeout=30) as reply:
            batch = json.load(reply)
        if not batch:
            break
        rows += batch
        start_ms = batch[-1][0] + 86_400_000  # next day after the last candle
    columns = ["time", "Open", "High", "Low", "Close", "Volume"]
    candles = pd.DataFrame([row[:6] for row in rows], columns=columns)
    candles.index = pd.to_datetime(candles.pop("time"), unit="ms")
    candles.index.name = None
    return candles.astype(float)


def tbill_rate(index: pd.DatetimeIndex) -> pd.Series:
    """3-month T-bill yield from FRED (series DTB3), as a yearly rate on every candle."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    with urllib.request.urlopen(url, timeout=60) as reply:
        table = pd.read_csv(io.StringIO(reply.read().decode()))
    rate = pd.to_numeric(table.iloc[:, 1], errors="coerce") / 100
    rate.index = pd.to_datetime(table.iloc[:, 0])
    rate = rate.dropna()
    return rate.reindex(rate.index.union(index)).ffill().reindex(index).bfill()


def breakout(close: pd.Series, high_days: int, low_days: int) -> pd.Series:
    """Long from a close at the N-day high until a close at the M-day low."""
    enter, leave = close >= close.rolling(high_days).max(), close <= close.rolling(low_days).min()
    position = np.where(enter, 1.0, np.where(leave, 0.0, np.nan))
    return pd.Series(position, index=close.index).ffill().fillna(0.0)


def with_atr_stop(position: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Close below the 22-day high minus 3 ATR sells; buy back at the week's end if still long."""
    o, h, low, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    prev = np.r_[c[0], c[:-1]]
    true_range = np.maximum(h - low, np.maximum(abs(h - prev), abs(low - prev)))
    level = (
        pd.Series(h).rolling(ATR_DAYS).max()
        - ATR_MULT * pd.Series(true_range).rolling(ATR_DAYS).mean()
    ).to_numpy()
    week = df.index.to_series().dt.isocalendar().week.to_numpy()
    week_end = np.r_[week[1:] != week[:-1], True]
    base, out = position.to_numpy(), position.to_numpy().copy()
    stopped, held = False, 0.0
    for i in range(len(base)):
        if base[i] <= 0:
            stopped, held = False, 0.0
            continue
        if stopped:
            if week_end[i]:
                stopped, held = False, out[i]
            else:
                out[i] = 0.0
            continue
        if held > 0 and np.isfinite(level[i]) and c[i] < level[i]:
            out[i], stopped = 0.0, True
        held = out[i]
    return pd.Series(out, index=position.index)


class Sleeve(VectorStrategy):
    def __init__(self, position: pd.Series, name: str):
        super().__init__(name=name)
        self.position = position

    def signals(self, data):
        return self.position.reindex(data.index).fillna(0.0)


def main(start: pd.Timestamp = START, out: Path = ROOT / "build" / "paper_trading_bitcoin") -> None:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("D")
    data = binance_daily(start - pd.Timedelta(days=WARMUP), now)  # every closed daily candle
    if data.index[-1] < start:
        print(f"Paper trading starts with the {start.date()} UTC candle. No closed candles yet.")
        return
    data["TBill"] = tbill_rate(data.index)

    parts = {f"{h}/{lo}": with_atr_stop(breakout(data["Close"], h, lo), data) for h, lo in BLEND}
    config = BacktestConfig(
        initial_capital=10_000.0,
        lookback_period=WARMUP - 1,
        commission_type="percentage",
        commission_value=0.001,
        slippage_bps=5,
        parallel_execution=False,
        trading_start_date=start,
        cash_rate="TBill",
    )
    results = Backtest(data, config).run([Sleeve(p, name) for name, p in parts.items()])
    sleeves = pd.DataFrame({n: results.get_strategy(n)["portfolio_values"] for n in parts})
    equity = pd.DataFrame(
        {
            "buy_and_hold": results.benchmark["portfolio_values"],
            "55/20": sleeves["55/20"],
            "blend": sleeves.sum(axis=1) / len(parts),  # six sub-accounts of a sixth each
        }
    )
    trades = pd.concat(
        [pd.DataFrame(results.get_strategy(n)["trade_history"]).assign(part=n) for n in parts],
        ignore_index=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    equity.to_csv(out / "equity.csv")
    trades.to_csv(out / "trades.csv", index=False)

    change = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    drop = (equity / equity.cummax() - 1).min() * 100
    c = data["Close"]
    print(f"Paper trading since {start.date()}, last closed candle {data.index[-1].date()} (UTC)")
    for column, label in (
        ("55/20", "55/20"),
        ("blend", "Blend of 6"),
        ("buy_and_hold", "Buy-and-hold"),
    ):
        print(f"  {label:13s} {change[column]:+7.2f}%   worst drop {drop[column]:6.2f}%")
    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - c.shift()).abs(),
            (data["Low"] - c.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_stop = data["High"].iloc[-ATR_DAYS:].max() - ATR_MULT * true_range.iloc[-ATR_DAYS:].mean()
    print("\nPositions for the next open, and the next closes that would change them:")
    for h, lo in BLEND:
        name = f"{h}/{lo}"
        mark = "  <- the 55/20 strategy" if (h, lo) == SINGLE else ""
        if parts[name].iloc[-1] > 0:
            # The window drops its oldest close tomorrow, so compare with the last N - 1 closes
            rule = f"sell at a close <= {c.iloc[-(lo - 1) :].min():,.0f} or below the ATR stop near {atr_stop:,.0f}"
        else:
            rule = f"buy at a close >= {c.iloc[-(h - 1) :].max():,.0f}"
        print(f"  {name:6s} {'LONG' if parts[name].iloc[-1] > 0 else 'cash':4s}  {rule}{mark}")
    print(f"Blend invested: {sum(p.iloc[-1] > 0 for p in parts.values())} of 6 parts")
    print(f"\nWrote {out / 'equity.csv'} and {out / 'trades.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=pd.Timestamp, default=START, help="dry run only")
    main(parser.parse_args().start)
