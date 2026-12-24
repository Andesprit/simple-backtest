"""Comprehensive metrics calculator for backtest results."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from simple_backtest.metrics import definitions as defs
from simple_backtest.metrics.paths import path_metrics

METRICS = (
    "total_return",
    "cagr",
    "volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "max_drawdown_duration",
    "total_trades",
    "win_rate",
    "avg_win",
    "avg_loss",
    "profit_factor",
    "expectancy",
    "final_value",
    "peak_value",
    "exposure_time",
    "alpha",
    "beta",
    "information_ratio",
)


def calculate_metrics(
    trade_history: List[Dict[str, Any]],
    portfolio_values: pd.Series,
    benchmark_values: pd.Series,
    initial_capital: float,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    exposure: pd.Series | None = None,
) -> Dict[str, float]:
    """Calculate comprehensive performance metrics.

    Args:
        trade_history: List of trade dictionaries from Portfolio
        portfolio_values: Equity including the pre-trading initial-capital baseline
        benchmark_values: Benchmark equity including the same pre-trading baseline
        initial_capital: Starting capital
        risk_free_rate: Annual risk-free rate (e.g., 0.02 for 2%)

    Returns:
        Dictionary of metrics with the following keys:
        - Returns metrics: total_return, cagr
        - Risk metrics: volatility, sharpe_ratio, sortino_ratio, calmar_ratio,
                       max_drawdown, max_drawdown_duration
        - Trade statistics: total_trades, win_rate, avg_win, avg_loss,
                          profit_factor, expectancy
        - Portfolio metrics: final_value, peak_value, exposure_time
        - Benchmark comparison: alpha, beta, information_ratio

    Example:
        >>> metrics = calculate_metrics(
        ...     trade_history=[...],
        ...     portfolio_values=pd.Series([1000, 1050, 1100]),
        ...     benchmark_values=pd.Series([1000, 1020, 1040]),
        ...     initial_capital=1000.0,
        ...     risk_free_rate=0.02
        ... )
    """
    if len(portfolio_values) == 0:
        return _empty_metrics()

    path = _ordinary_path(
        portfolio_values,
        benchmark_values,
        exposure,
        initial_capital,
        risk_free_rate,
        periods_per_year,
    )
    if path is not None:
        metrics = {**path, **_trade_metrics(trade_history)}
        return {name: metrics[name] for name in METRICS}

    # Calculate returns
    strategy_returns = portfolio_values.pct_change().dropna()
    benchmark_returns = benchmark_values.pct_change().dropna()

    # Time period calculations
    final_value = portfolio_values.iloc[-1]
    peak_value = portfolio_values.max()

    # Calculate years for CAGR
    if isinstance(portfolio_values.index, pd.DatetimeIndex):
        elapsed_seconds = (portfolio_values.index[-1] - portfolio_values.index[0]).total_seconds()
        years = elapsed_seconds / (365.25 * 86400)
    else:
        years = max(0, len(portfolio_values) - 1) / periods_per_year

    # Returns metrics
    total_return = defs.calculate_total_return(initial_capital, final_value)
    cagr = defs.calculate_cagr(initial_capital, final_value, years)

    # Risk metrics
    volatility = defs.calculate_volatility(strategy_returns, periods_per_year)
    sharpe_ratio = defs.calculate_sharpe_ratio(strategy_returns, risk_free_rate, periods_per_year)
    sortino_ratio = defs.calculate_sortino_ratio(strategy_returns, risk_free_rate, periods_per_year)
    if exposure is not None and not exposure.any():
        # Interest on idle cash is not skill: a run without positions has no risk to reward.
        sharpe_ratio, sortino_ratio = 0.0, float("nan")

    # Drawdown metrics
    drawdown_metrics = defs.calculate_max_drawdown(portfolio_values)
    max_drawdown = drawdown_metrics["max_drawdown"]
    max_drawdown_duration = drawdown_metrics["max_drawdown_duration"]

    calmar_ratio = defs.calculate_calmar_ratio(cagr, max_drawdown)

    # Portfolio metrics
    exposure_time = (
        float(exposure.astype(bool).mean() * 100)
        if exposure is not None and not exposure.empty
        else 0.0
    )

    # Benchmark comparison
    alpha_beta = defs.calculate_alpha_beta(
        strategy_returns, benchmark_returns, periods_per_year, risk_free_rate
    )
    information_ratio = defs.calculate_information_ratio(
        strategy_returns, benchmark_returns, periods_per_year
    )

    metrics = {
        "total_return": total_return,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": max_drawdown_duration,
        "final_value": final_value,
        "peak_value": peak_value,
        "exposure_time": exposure_time,
        "alpha": alpha_beta["alpha"],
        "beta": alpha_beta["beta"],
        "information_ratio": information_ratio,
        **_trade_metrics(trade_history),
    }
    return {name: metrics[name] for name in METRICS}


def _trade_metrics(trade_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the statistics that need only the closed trades."""
    exits = [t for t in trade_history if t.get("signal") in defs.EXIT_SIGNALS]
    wins = [t["pnl"] for t in exits if t.get("pnl", 0) > 0]
    losses = [t["pnl"] for t in exits if t.get("pnl", 0) < 0]
    return {
        "total_trades": sum(
            t.get("signal") in ("buy", "sell", "short", "cover") for t in trade_history
        ),
        "win_rate": defs.calculate_win_rate(exits),
        "avg_win": sum(wins) / len(wins) if wins else 0.0,
        "avg_loss": sum(losses) / len(losses) if losses else 0.0,
        "profit_factor": defs.calculate_profit_factor(exits),
        "expectancy": defs.calculate_expectancy(exits),
    }


def _ordinary_path(
    portfolio_values: pd.Series,
    benchmark_values: pd.Series,
    exposure: pd.Series | None,
    capital: float,
    risk_free_rate: float,
    periods_per_year: float,
) -> Dict[str, Any] | None:
    """Compute the equity metrics in numpy, or None when a return would be undefined."""
    index = portfolio_values.index
    if (
        len(portfolio_values) < 3
        or not isinstance(index, pd.DatetimeIndex)
        or not (index is benchmark_values.index or index.equals(benchmark_values.index))
    ):
        return None
    values = portfolio_values.to_numpy(dtype=float)
    benchmark = benchmark_values.to_numpy(dtype=float)
    if not (values.min() > 0 and benchmark.min() > 0):  # also false for missing values
        return None
    exposed = 1.0 if exposure is None else float(exposure.to_numpy(dtype=bool).mean())
    path = path_metrics(
        values[:, None],
        benchmark,
        np.array([exposed]),
        capital,
        (index[-1] - index[0]).total_seconds() / (365.25 * 86400),
        risk_free_rate,
        periods_per_year,
    )
    if exposure is None:
        path["exposure_time"] = np.zeros(1)
    return {name: value[0].item() for name, value in path.items()}


def _empty_metrics() -> Dict[str, float]:
    """Return empty metrics dictionary with all keys set to 0.

    Returns:
        Dictionary with all metric keys set to 0.0
    """
    counts = ("max_drawdown_duration", "total_trades")
    return {name: 0 if name in counts else 0.0 for name in METRICS}


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dictionary as readable string.

    Args:
        metrics: Dictionary of metrics

    Returns:
        Formatted string representation

    Example:
        >>> print(format_metrics(metrics))
        Performance Metrics
        ===================
        Returns:
          Total Return: 15.50%
          CAGR: 12.30%
        ...
    """
    output = ["Performance Metrics", "=" * 50, ""]

    # Returns
    output.append("Returns:")
    output.append(f"  Total Return: {metrics['total_return']:.2f}%")
    output.append(f"  CAGR: {metrics['cagr']:.2f}%")
    output.append("")

    # Risk
    output.append("Risk Metrics:")
    output.append(f"  Volatility: {metrics['volatility']:.2f}%")
    output.append(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    output.append(f"  Sortino Ratio: {metrics['sortino_ratio']:.2f}")
    output.append(f"  Calmar Ratio: {metrics['calmar_ratio']:.2f}")
    output.append(f"  Max Drawdown: {metrics['max_drawdown']:.2f}%")
    output.append(f"  Max Drawdown Duration: {metrics['max_drawdown_duration']} periods")
    output.append("")

    # Trades
    output.append("Trade Statistics:")
    output.append(f"  Total Trades: {metrics['total_trades']}")
    output.append(f"  Win Rate: {metrics['win_rate']:.2f}%")
    output.append(f"  Average Win: ${metrics['avg_win']:.2f}")
    output.append(f"  Average Loss: ${metrics['avg_loss']:.2f}")
    output.append(f"  Profit Factor: {metrics['profit_factor']:.2f}")
    output.append(f"  Expectancy: ${metrics['expectancy']:.2f}")
    output.append("")

    # Portfolio
    output.append("Portfolio Metrics:")
    output.append(f"  Final Value: ${metrics['final_value']:.2f}")
    output.append(f"  Peak Value: ${metrics['peak_value']:.2f}")
    output.append(f"  Exposure Time: {metrics['exposure_time']:.2f}%")
    output.append("")

    # Benchmark
    output.append("Benchmark Comparison:")
    output.append(f"  Alpha: {metrics['alpha']:.2f}%")
    output.append(f"  Beta: {metrics['beta']:.2f}")
    output.append(f"  Information Ratio: {metrics['information_ratio']:.2f}")

    return "\n".join(output)
