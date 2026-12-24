"""Metrics of many equity paths at once, in numpy.

``calculate_metrics`` and the parameter search both use this for ordinary paths. Paths that
reach zero have undefined returns and stay with the slower reference code in ``definitions``.
"""

from math import nan

import numpy as np

from simple_backtest.metrics.definitions import ROUNDING_NOISE


def path_metrics(
    values: np.ndarray,
    benchmark: np.ndarray,
    exposed: np.ndarray,
    capital: float,
    years: float,
    risk_free_rate: float,
    periods_per_year: float,
) -> dict[str, np.ndarray]:
    """Return every metric that needs only the equity path, one array entry per path.

    :param values: Equity including the starting cash, one row per bar and one column per path
    :param benchmark: Benchmark equity for the same rows
    :param exposed: Share of trading bars with an open position, per path
    """
    bars, scale = len(values) - 1, np.sqrt(periods_per_year)
    risk_free = (1 + risk_free_rate) ** (1 / periods_per_year) - 1

    def spread_of(x: np.ndarray) -> np.ndarray:
        return x.std(axis=0, ddof=1) if bars > 1 else np.zeros(x.shape[1])

    with np.errstate(all="ignore"):
        returns = values[1:] / values[:-1] - 1
        mean, spread = returns.mean(axis=0), spread_of(returns)
        excess = mean - risk_free
        sharpe = np.where(spread < ROUNDING_NOISE, 0.0, excess / spread * scale)
        shortfall = np.minimum(returns - risk_free, 0)
        shortfall = np.sqrt(np.einsum("ij,ij->j", shortfall, shortfall) / bars)
        sortino = np.where(shortfall < ROUNDING_NOISE, nan, excess / shortfall * scale)
        # Interest on idle cash is not skill: a path without positions has no risk to reward.
        sharpe[exposed == 0], sortino[exposed == 0] = 0.0, nan

        peaks = np.maximum.accumulate(values, axis=0)
        falls = values / peaks - 1
        drawdown = -falls.min(axis=0) * 100
        clock = np.arange(len(values), dtype=np.int32)[:, None]
        last_peak = np.where(values < peaks, np.int32(0), clock)
        np.maximum.accumulate(last_peak, axis=0, out=last_peak)
        underwater = (clock - last_peak).max(axis=0)

        final = values[-1]
        growth = (np.maximum(final, 0) / capital) ** (1 / years) if years > 0 else 1.0
        cagr = np.where(final <= 0, -100.0, (growth - 1) * 100)

        hold = benchmark[1:] / benchmark[:-1] - 1
        hold_mean, hold_variance = hold.mean(), hold.var(ddof=1) if bars > 1 else 0.0
        if hold_variance > 0:
            covariance = np.einsum("i,ij->j", hold - hold_mean, returns) / (bars - 1)
            beta = covariance / hold_variance
            alpha = (excess - beta * (hold_mean - risk_free)) * periods_per_year * 100
        else:
            alpha, beta = np.zeros((2, len(mean)))
        active = returns - hold[:, None]
        active_spread = spread_of(active)
        information = np.where(
            active_spread < ROUNDING_NOISE, 0.0, active.mean(axis=0) / active_spread * scale
        )
        return {
            "total_return": (final - capital) / capital * 100,
            "cagr": cagr,
            "volatility": spread * scale * 100,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": np.where(drawdown == 0, 0.0, cagr / drawdown),
            "max_drawdown": drawdown,
            "max_drawdown_duration": underwater,
            "final_value": final,
            "peak_value": peaks[-1],
            "exposure_time": exposed * 100,
            "alpha": alpha,
            "beta": beta,
            "information_ratio": information,
        }
