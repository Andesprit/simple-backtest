"""Trade BTC on Kronos forecasts: uv run python scripts/kronos_strategy.py.

Kronos (github.com/shiyu-coder/Kronos) is a pretrained transformer that
forecasts candlesticks. This script asks Kronos-mini, at every bar close, for
several sampled paths of the next bars, using only the bars up to that close.
Forecasts go to data/kronos-SYMBOL-INTERVAL.csv, and a rerun resumes from the
last forecast, since a CPU run takes about an hour on daily bars.

Fixed rules then turn forecasts into long/flat positions. Fills, fees and
scoring match scripts/strategy_zoo.py, so results compare with zoo.csv.

Kronos is not on PyPI. Clone it and run with its dependencies:

    git clone https://github.com/shiyu-coder/Kronos ../Kronos
    uv run --with torch --with einops --with huggingface_hub --with safetensors \\
        python scripts/kronos_strategy.py --kronos ../Kronos
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from binance_klines import resample
from strategy_zoo import MIDDLE, START, latch, simulate, stats

# Kronos pretraining data runs to June 2024, Binance BTCUSDT included, so only
# bars from July 2024 on are unseen by the model.

UNSEEN = pd.Timestamp("2024-07-01", tz="UTC")
COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


def load_kronos(repo: Path, threads: int):
    """Load Kronos-mini and its tokenizer from a local clone of the Kronos repo."""
    sys.path.insert(0, str(repo))
    import torch
    from model import Kronos, KronosTokenizer
    from model.kronos import auto_regressive_inference, calc_time_stamps

    torch.set_num_threads(threads)
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k").eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-mini").eval()
    return torch, tokenizer, model, auto_regressive_inference, calc_time_stamps


def forecast(d: pd.DataFrame, out: Path, args: argparse.Namespace) -> pd.DataFrame:
    """Write one row per decision bar: mean forecast return and share of up paths per horizon."""
    torch, tokenizer, model, infer, stamps = load_kronos(args.kronos, args.threads)
    torch.manual_seed(args.seed)

    # Kronos expects a turnover column; Binance volume times mean price stands in for it.

    x_all = (
        d.rename(columns=str.lower)
        .assign(amount=lambda f: f["volume"] * f[["open", "high", "low", "close"]].mean(axis=1))[
            COLUMNS
        ]
        .to_numpy(np.float32)
    )
    step = d.index[1] - d.index[0]
    stamp_all = stamps(d.index.to_series()).to_numpy(np.float32)

    # A decision bar is the last bar the model sees; its forecast trades from the next open.

    first = max(args.context - 1, int(np.searchsorted(d.index, START)) - 1)
    todo = list(range(first, len(d)))
    done = pd.read_csv(out, index_col="Date", parse_dates=["Date"]) if out.exists() else None
    if done is not None:
        todo = [t for t in todo if d.index[t] not in done.index]
    print(f"{len(todo)} forecasts to run, {args.paths} paths each")

    h = args.horizon
    for start in range(0, len(todo), args.batch):
        chunk = todo[start : start + args.batch]
        windows = np.stack([x_all[t - args.context + 1 : t + 1] for t in chunk])

        # Normalise each window by its own mean and spread, as KronosPredictor does.

        mean, std = windows.mean(axis=1, keepdims=True), windows.std(axis=1, keepdims=True) + 1e-5
        x = np.clip((windows - mean) / std, -5, 5)
        x_stamp = np.stack([stamp_all[t - args.context + 1 : t + 1] for t in chunk])
        future = [d.index[t] + step * np.arange(1, h + 1) for t in chunk]
        y_stamp = np.stack([stamps(pd.Series(f)).to_numpy(np.float32) for f in future])

        # Repeat each window once per path so every sampled path comes back separately.

        rep = lambda a: torch.from_numpy(np.repeat(a, args.paths, axis=0))  # noqa: E731
        paths = infer(
            tokenizer,
            model,
            rep(x),
            rep(x_stamp),
            rep(y_stamp),
            2048,
            h,
            T=1.0,
            top_p=0.9,
            sample_count=1,
        )[:, -h:, :]
        paths = paths.reshape(len(chunk), args.paths, h, len(COLUMNS))
        close = paths[..., 3] * std[:, None, :, 3] + mean[:, None, :, 3]
        last = x_all[chunk, 3][:, None, None]
        change = close / last - 1
        rows = pd.DataFrame(
            {
                **{f"ret_{k + 1}": change[:, :, k].mean(axis=1) for k in range(h)},
                **{f"up_{k + 1}": (change[:, :, k] > 0).mean(axis=1) for k in range(h)},
            },
            index=d.index[chunk].rename("Date"),
        )
        rows.to_csv(out, mode="a", header=not out.exists())
        print(f"{start + len(chunk)}/{len(todo)} through {d.index[chunk[-1]].date()}", flush=True)
    return pd.read_csv(out, index_col="Date", parse_dates=["Date"]).sort_index()


def rules(f: pd.DataFrame, h: int) -> dict[str, pd.Series]:
    """Fixed long/flat rules on the forecasts, chosen before any backtest."""
    return {
        "Next bar up": (f["ret_1"] > 0).astype(float),
        f"{h} bars up": (f[f"ret_{h}"] > 0).astype(float),
        f"Paths agree ({h} bars, 60/40)": latch(f[f"up_{h}"] >= 0.6, f[f"up_{h}"] <= 0.4),
    }


def skill(f: pd.DataFrame, d: pd.DataFrame, h: int) -> pd.DataFrame:
    """How well the mean forecast called the realised close-to-close move, before and after UNSEEN."""
    rows = {}
    for era, mask in {"seen": f.index < UNSEEN, "unseen": f.index >= UNSEEN}.items():
        for k in (1, h):
            real = (d["Close"].shift(-k) / d["Close"] - 1).reindex(f.index)[mask].dropna()
            pred = f.loc[real.index, f"ret_{k}"]
            rows[f"{era}, {k} bars"] = {
                "hit": (np.sign(pred) == np.sign(real)).mean(),
                "always_up_hit": (real > 0).mean(),
                "rank_ic": pred.rank().corr(real.rank()),
                "n": len(real),
            }
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kronos", type=Path, default=Path("../Kronos"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1d", choices=["1d", "4h"])
    parser.add_argument("--end", default="2026-10-01", help="drop bars from this date on")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--paths", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fee", type=float, default=0.001)
    args = parser.parse_args()

    hourly = pd.read_csv(
        args.data / f"{args.symbol}-1h.csv", index_col="Date", parse_dates=["Date"]
    )
    d = resample(hourly[hourly.index < pd.Timestamp(args.end, tz="UTC")], args.interval)
    f = forecast(d, args.data / f"kronos-{args.symbol}-{args.interval}.csv", args)

    per_year = len(d) / ((d.index[-1] - d.index[0]).days / 365.25)
    windows = {
        "full": d.index >= START,
        "h1": (d.index >= START) & (d.index < MIDDLE),
        "h2": d.index >= MIDDLE,
        "unseen": d.index >= UNSEEN,
    }
    positions = {"Buy and hold": pd.Series(1.0, index=d.index)}
    positions |= {k: v.reindex(d.index).fillna(0.0) for k, v in rules(f, args.horizon).items()}
    rows = []
    for name, position in positions.items():
        position[d.index.to_series().shift(-1) < START] = 0.0
        returns, held = simulate(position, d, args.fee)
        rows.append(
            {
                "strategy": name,
                "interval": args.interval,
                **{
                    f"{w}_{k}": v
                    for w, mask in windows.items()
                    for k, v in stats(returns[mask], held[mask], per_year).items()
                },
            }
        )
    table = pd.DataFrame(rows).round(4)
    table.to_csv(args.data / f"kronos-results-{args.symbol}-{args.interval}.csv", index=False)
    cols = ["strategy", "full_ret", "full_sharpe", "full_max_dd", "full_trades", "full_exposure"]
    cols += ["h1_sharpe", "h2_sharpe", "unseen_ret", "unseen_sharpe", "unseen_max_dd"]
    print(table[cols].to_string(index=False))
    print(skill(f, d, args.horizon).round(3).to_string())


if __name__ == "__main__":
    main()
