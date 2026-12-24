"""Backtesting engine with parallelization support."""

import warnings
from copy import deepcopy
from datetime import datetime
from math import isfinite
from platform import python_version
from time import perf_counter
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from simple_backtest.config.settings import BacktestConfig
from simple_backtest.core.outside import brought_along
from simple_backtest.core.portfolio import Portfolio
from simple_backtest.core.results import BacktestResults
from simple_backtest.core.serialization import data_fingerprint, json_value
from simple_backtest.metrics.calculator import calculate_metrics
from simple_backtest.prices import find_split
from simple_backtest.strategy.base import Strategy
from simple_backtest.strategy.vector import VectorStrategy
from simple_backtest.utils.commission import create_custom_commission, get_commission_calculator
from simple_backtest.utils.execution import create_execution_price_extractor
from simple_backtest.utils.logger import get_logger
from simple_backtest.utils.validation import (
    StrategyExecutionError,
    validate_dataframe,
    validate_date_range,
    validate_strategies,
)

# Initialize logger
logger = get_logger(__name__)

# Work shorter than this finishes sooner without starting worker processes.
WORKER_START_SECONDS = 1.0


def _returns(values: pd.Series) -> pd.Series:
    """Return the change of every bar, leaving out undefined ones."""
    path = values.to_numpy(dtype=float)
    if len(path) > 1 and path.min() > 0:
        return pd.Series(path[1:] / path[:-1] - 1, index=values.index[1:])
    return values.pct_change().dropna()


class Backtest:
    """Backtesting engine with parallel strategy execution support."""

    def __init__(
        self,
        data: pd.DataFrame,
        config: BacktestConfig,
        commission_calculator: Callable[[float, float], float] | None = None,
        execution_price_extractor: Callable[[pd.Series], float] | None = None,
    ):
        """Initialize backtest engine.

        :param data: OHLCV DataFrame with DatetimeIndex
        :param config: Backtest configuration
        :param commission_calculator: Deterministic, side-effect-free custom commission
            function (uses config if None)
        """
        # Copy before normalization so validation never mutates caller-owned data.
        self.data = data.copy(deep=True)
        self.config = config.model_copy(deep=True)
        config = self.config
        validate_dataframe(
            self.data,
            strict=True,
            require_volume=config.max_volume_participation is not None,
        )
        if not self.data.attrs.get("splits_settled") and (split := find_split(self.data)):
            day, ratio = split
            size = f"{ratio:g}-for-1" if ratio > 1 else f"1-for-{1 / ratio:g}"
            warnings.warn(
                f"The price jumps on {day:%Y-%m-%d} like after a {size} stock split. If it was one, "
                "every result is wrong until the earlier prices are divided by "
                f"{ratio:g}. If the move was real, set data.attrs['splits_settled'] = True.",
                UserWarning,
                stacklevel=2,
            )

        # Validate config against data
        if isinstance(self.data.index, pd.DatetimeIndex):
            config.validate_against_data(
                data_start=self.data.index[0],
                data_end=self.data.index[-1],
                total_rows=len(self.data),
            )

        # Determine trading range
        self._setup_trading_range()

        # Validate date range
        validate_date_range(
            self.data,
            self.trading_start_date,
            self.trading_end_date,
            self.config.lookback_period,
        )
        self._start_idx = int(self.data.index.searchsorted(self.trading_start_date, side="left"))
        self._end_idx = int(self.data.index.searchsorted(self.trading_end_date, side="right")) - 1

        # Setup commission calculator
        if commission_calculator is None:
            self.commission_calculator = get_commission_calculator(config)
        else:
            self.commission_calculator = create_custom_commission(commission_calculator)

        fee = config.commission_value
        self._simple_fee = (
            None
            if commission_calculator is not None or isinstance(fee, list)
            else {"percentage": (float(fee), 0.0), "flat": (0.0, float(fee))}.get(
                config.commission_type
            )
        )

        # Setup execution price extractor
        self.price_extractor = create_execution_price_extractor(
            method=config.execution_price,
            custom_func=execution_price_extractor,
        )
        self.periods_per_year = config.periods_per_year or self._infer_periods_per_year()
        self._cash_per_bar = self._cash_rates() / self.periods_per_year
        self._benchmark_results: Dict[str, Any] | None = None
        self._ohlc = tuple(
            self.data[column].to_numpy(dtype=float) for column in ("Open", "High", "Low", "Close")
        )
        self._volumes = (
            self.data["Volume"].to_numpy(dtype=float)
            if config.max_volume_participation is not None
            else None
        )
        self._exec_prices: Dict[int, float] = {}
        from simple_backtest import __version__

        self._metadata = json_value(
            {
                "package_version": __version__,
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "python_version": python_version(),
                "config": self.config.model_dump(),
                "random_seed": config.random_seed,
                "data": {
                    "fingerprint": data_fingerprint(self.data),
                    "rows": len(self.data),
                    "start": self.data.index[0],
                    "end": self.data.index[-1],
                    "timezone": str(self.data.index.tz) if self.data.index.tz else None,
                },
                "periods_per_year": self.periods_per_year,
                "custom_commission": self._callable_name(commission_calculator),
                "custom_execution_price": self._callable_name(execution_price_extractor),
            }
        )

    @staticmethod
    def _callable_name(callback: Callable | None) -> str | None:
        if callback is None:
            return None
        module = getattr(callback, "__module__", type(callback).__module__)
        name = getattr(callback, "__qualname__", type(callback).__qualname__)
        return f"{module}.{name}"

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return input provenance; custom callbacks are identified, not serialized."""
        return deepcopy(self._metadata)

    def _setup_trading_range(self) -> None:
        """Set trading date range from config and data."""
        if self.config.trading_start_date is None:
            # Start after lookback period
            start_idx = self.config.lookback_period
            self.trading_start_date = self.data.index[start_idx]
        else:
            self.trading_start_date = self.config.trading_start_date

        if self.config.trading_end_date is None:
            self.trading_end_date = self.data.index[-1]
        else:
            self.trading_end_date = self.config.trading_end_date

        # Get trading data slice
        self.trading_data = self.data.loc[self.trading_start_date : self.trading_end_date]

    def _cash_rates(self) -> np.ndarray:
        """Annual cash interest rate for every bar, fixed or from a named data column."""
        rate = self.config.cash_rate
        if not isinstance(rate, str):
            return np.full(len(self.data), float(rate))
        if rate not in self.data.columns:
            raise ValueError(f"cash_rate column '{rate}' is not in the data")
        rates = pd.to_numeric(self.data[rate], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(rates).all():
            raise ValueError(f"cash_rate column '{rate}' must hold finite rates on every row")
        return rates

    def _infer_periods_per_year(self) -> int:
        """Infer annual periods from the observed samples over calendar time."""
        if len(self.data.index) < 2 or not isinstance(self.data.index, pd.DatetimeIndex):
            return 252

        elapsed_seconds = (self.data.index[-1] - self.data.index[0]).total_seconds()
        if elapsed_seconds <= 0:
            return 252

        elapsed_years = elapsed_seconds / (365.25 * 86400)
        periods = round((len(self.data.index) - 1) / elapsed_years)
        return max(1, periods)

    def _extract_price(self, i: int) -> float:
        """Extract and validate bar i's execution price at the engine boundary."""
        opens, highs, lows, closes = self._ohlc
        method = self.config.execution_price
        if method == "open":
            price = float(opens[i])
        elif method == "close":
            price = float(closes[i])
        elif method == "custom":
            price = float(self.price_extractor(self.data.iloc[i]))
        else:
            price = float((highs[i] + lows[i] + closes[i]) / 3)
        if not isfinite(price) or price <= 0:
            raise ValueError(f"Execution price must be finite and positive, got {price}")
        return price

    def _fill_price(self, reference_price: float, side: str) -> float:
        """Apply deterministic adverse spread and slippage to a reference price."""
        adverse_fraction = (self.config.slippage_bps + self.config.spread_bps / 2) / 10_000
        buying = side in ("buy", "cover")
        multiplier = 1 + adverse_fraction if buying else 1 - adverse_fraction
        price = reference_price * multiplier
        if not isfinite(price) or price <= 0:
            raise ValueError(f"Simulated {side} fill price must be positive, got {price}")
        return price

    def _cap_order_size(self, volume: float | None, requested_size: float) -> float:
        """Clamp an order to the configured fraction of bar volume."""
        if volume is None or self.config.max_volume_participation is None:
            return requested_size
        available_size = volume * self.config.max_volume_participation
        return min(requested_size, available_size)

    def _max_affordable_quantity(self, cash: float, price: float) -> float:
        """Find the largest quantity affordable under the commission function."""
        low, high = 0.0, cash / price
        if self._simple_fee is not None:
            # The answer is known up to rounding, so the search only has to settle the last digits.
            rate, flat = self._simple_fee
            guess = max((cash - flat) / (1 + rate) / price, 0.0)
            near, far = guess * (1 - 1e-12), guess * (1 + 1e-12)
            if (
                near * price + self.commission_calculator(near, price)
                <= cash
                < (far * price + self.commission_calculator(far, price))
            ):
                low, high = near, far
        for _ in range(80):
            candidate = (low + high) / 2
            if candidate in (low, high):
                break
            commission = self.commission_calculator(candidate, price)
            if candidate * price + commission <= cash:
                low = candidate
            else:
                high = candidate
        return low

    def _execute_order(
        self,
        portfolio: Portfolio,
        prediction: Dict[str, Any],
        volume: float | None,
        reference_price: float,
        timestamp: datetime,
        outcomes: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any] | None:
        """Execute a validated order and record normal fills/rejections separately from errors.

        ``volume`` is the bar's volume when a participation limit is configured, else None.
        """
        signal = prediction["signal"]
        if signal == "hold":
            return None
        budget = prediction.get("budget")
        requested_size = prediction["size"]
        outcome = {
            "timestamp": timestamp,
            "signal": signal,
            "requested_shares": requested_size if budget is None else None,
            "requested_budget": budget,
            "filled_shares": 0.0,
            "status": "rejected",
            "reason": None,
            "forced_liquidation": prediction.get("forced_liquidation", False),
            "stopped_out": prediction.get("stopped_out", False),
        }

        def reject(reason: str) -> None:
            outcome["reason"] = reason
            if outcomes is not None:
                outcomes.append(outcome)

        if (budget if budget is not None else requested_size) <= 0:
            reject("zero_size")
            return None
        if self._cap_order_size(volume, 1.0) <= 0:
            reject("zero_volume")
            return None

        held = portfolio.get_total_shares()
        if (signal == "buy" and held < 0) or (signal == "short" and held > 0):
            reject("opposite_position")
            return None

        fill_price = self._fill_price(reference_price, signal)
        # Cash funds a buy; equity not already backing a short funds a new short.
        available = portfolio.short_capacity(fill_price) if signal == "short" else portfolio.cash
        shortfall = "insufficient_equity" if signal == "short" else "insufficient_cash"
        if budget is not None:
            requested_size = self._max_affordable_quantity(min(budget, available), fill_price)
            if requested_size <= 0:
                reject(shortfall)
                return None
        size = self._cap_order_size(volume, requested_size)
        commission = self.commission_calculator(size, fill_price)
        if signal in ("buy", "short"):
            cost = size * fill_price + commission
            if cost > available or (budget is not None and cost > budget):
                reject(shortfall)
                return None
            execute = portfolio.execute_buy if signal == "buy" else portfolio.execute_short
            trade_info = execute(size, fill_price, commission, timestamp)
            stop_loss = prediction.get("stop_loss")
            if stop_loss is not None:
                trade_info["stop_price"] = fill_price * (
                    1 - stop_loss if signal == "buy" else 1 + stop_loss
                )
        elif (held if signal == "sell" else -held) < size:
            reject("insufficient_shares")
            return None
        elif signal == "sell":
            if portfolio.cash + size * fill_price < commission:
                reject("insufficient_cash")
                return None
            trade_info = portfolio.execute_sell(
                size, fill_price, commission, timestamp, order_ids=prediction.get("order_ids")
            )
        else:
            trade_info = portfolio.execute_cover(
                size, fill_price, commission, timestamp, order_ids=prediction.get("order_ids")
            )

        partial = size < requested_size
        reason = "volume_limit" if partial else None
        if budget is not None and budget > available:
            partial = True
            reason = reason or shortfall
        outcome.update(
            status="partial" if partial else "filled",
            reason=reason,
            filled_shares=size,
            price=fill_price,
            commission=commission,
            order_id=trade_info["order_id"],
        )
        if outcomes is not None:
            outcomes.append(outcome)
        if size < requested_size:
            trade_info["requested_shares"] = requested_size
        if budget is not None:
            trade_info["requested_budget"] = budget
        if prediction.get("forced_liquidation"):
            trade_info["forced_liquidation"] = True
        if prediction.get("stopped_out"):
            trade_info["stopped_out"] = True
        return trade_info

    @staticmethod
    def _closing_order(held: float, **flags: bool) -> Dict[str, Any]:
        """Return the order that closes a whole long or short position."""
        return {
            "signal": "sell" if held > 0 else "cover",
            "size": abs(held),
            "order_ids": None,
            **flags,
        }

    def _stop_order(
        self, held: float, stop: float, open_price: float, high: float, low: float
    ) -> tuple[Dict[str, Any], float] | None:
        """Return the closing order and its reference price if a bar trades through the stop."""
        # A bar that opens beyond the stop fills at the open, not at the stop.
        if held > 0 and low <= stop:
            reference = min(open_price, stop)
        elif held < 0 and high >= stop:
            reference = max(open_price, stop)
        else:
            return None
        return self._closing_order(held, stopped_out=True), reference

    @staticmethod
    def _next_stop(
        stop: float | None, trade_info: Dict[str, Any] | None, portfolio: Portfolio
    ) -> float | None:
        """Return the stop protecting whatever position is left after a fill attempt."""
        if portfolio.get_total_shares() == 0:
            return None
        return stop if trade_info is None else trade_info.get("stop_price", stop)

    def run(self, strategies: List[Strategy]) -> BacktestResults:
        """Run backtest for all strategies.

        :param strategies: List of strategies to backtest
        :return: BacktestResults object with methods for accessing and comparing results
        """
        # Validate strategies
        validate_strategies(strategies, self.config.lookback_period)

        benchmark_results = deepcopy(self._ensure_benchmark())
        benchmark_values = benchmark_results["portfolio_values"]

        # Reset strategies
        for strategy in strategies:
            self._reset(strategy)
            # Before the first bar a strategy can only hold what it did not get from the engine.
            # A vector strategy is searched again after a shorter history, see check_lookahead().
            strategy._brought = brought_along(
                strategy, trained_only=isinstance(strategy, VectorStrategy)
            )

        vector = [s for s in strategies if isinstance(s, VectorStrategy)]
        per_bar = [s for s in strategies if not isinstance(s, VectorStrategy)]

        try:
            # Vector strategies run inline: starting workers would cost more than it saves.
            outputs = {id(s): self._run_vector_strategy(s, benchmark_values) for s in vector}
            if self.config.parallel_execution and len(per_bar) > 1:
                # Workers take a while to start, so time one strategy before asking for them.
                started = perf_counter()
                strategy_results = [self._run_single_strategy(per_bar[0], benchmark_values)]
                remaining = (perf_counter() - started) * (len(per_bar) - 1)
                workers = self.config.n_jobs if remaining > WORKER_START_SECONDS else 1
                strategy_results += Parallel(n_jobs=workers)(
                    delayed(self._run_single_strategy)(strategy, benchmark_values)
                    for strategy in per_bar[1:]
                )
            else:
                strategy_results = []
                iterator = (
                    tqdm(per_bar, desc="Running strategies")
                    if self.config.show_progress
                    else per_bar
                )
                for strategy in iterator:
                    strategy_results.append(self._run_single_strategy(strategy, benchmark_values))
            outputs.update(zip(map(id, per_bar), strategy_results))
        finally:
            # Portfolio helpers are only valid while predict() is executing.
            for strategy in strategies:
                strategy._portfolio_state = None

        # Combine results
        results = {"benchmark": benchmark_results}
        for strategy in strategies:
            results[strategy.get_name()] = outputs[id(strategy)]

        combined = BacktestResults(results)
        for strategy in strategies:
            result = combined.get_strategy(strategy.get_name())
            result._run = (self, strategy, combined.benchmark)
        return combined

    def _ensure_benchmark(self) -> Dict[str, Any]:
        """Simulate buy-and-hold once per engine."""
        if self._benchmark_results is None:
            self._benchmark_results = self._run_benchmark()
        return self._benchmark_results

    def _reset(self, strategy: Strategy) -> None:
        """Give a strategy fresh state and the configured seed."""
        strategy._random_seed = self.config.random_seed
        strategy.reset_state()

    def _run_single_strategy(
        self,
        strategy: Strategy,
        benchmark_values: pd.Series,
    ) -> Dict[str, Any]:
        """Run backtest for single strategy.

        :param strategy: Strategy to backtest
        :return: Results dict with metrics, portfolio_values, trade_history, returns
        """
        # Create portfolio
        portfolio = Portfolio(
            self.config.initial_capital,
            record_position_snapshots=self.config.record_position_snapshots,
        )

        # Track portfolio values over time
        # Include the pre-trading cash baseline so first-bar costs enter every metric.
        portfolio_values = [self.config.initial_capital]
        exposure = []
        errors: List[Dict[str, Any]] = []
        outcomes: List[Dict[str, Any]] = []
        strategy_trade_history: List[Dict[str, Any]] = []
        stop: float | None = None
        # A fill at the open comes before the bar's range; any other fill comes after it.
        orders_first = self.config.execution_price == "open"
        borrow_per_bar = self.config.short_borrow_rate / self.periods_per_year
        opens, highs, lows, closes = self._ohlc
        borrow_fees = 0.0
        interest = 0.0
        # The strategy reads its own copy, so editing its window cannot change engine prices.
        window_of = self.data.copy().iloc
        lookback = self.config.lookback_period
        dates = self.data.index[self._start_idx : self._end_idx + 1].tolist()
        close_list, cash_rates = closes.tolist(), self._cash_per_bar.tolist()

        def notify_trade(
            trade_info: Dict[str, Any],
            current_date: datetime,
            current_price: float,
            is_last_day: bool,
        ) -> None:
            nonlocal stop
            stop = self._next_stop(stop, trade_info, portfolio)
            # Copy only the new record; earlier records already belong to the strategy.
            strategy_trade_history.append(deepcopy(trade_info))
            strategy._portfolio_state = {
                **portfolio.get_state_snapshot(include_positions=False),
                "portfolio_value": portfolio.get_portfolio_value(current_price),
                "current_price": current_price,
                "timestamp": current_date,
                "is_last_day": is_last_day,
            }
            try:
                strategy.on_trade_executed(deepcopy(trade_info))
            except Exception as error:
                self._handle_strategy_error(
                    strategy,
                    current_date,
                    "trade callback",
                    error,
                    errors,
                )

        def check_stop(
            i: int, current_date: datetime, current_price: float, is_last_day: bool
        ) -> None:
            if stop is None:
                return
            try:
                hit = self._stop_order(
                    portfolio.get_total_shares(),
                    stop,
                    float(opens[i]),
                    float(highs[i]),
                    float(lows[i]),
                )
                stopped = hit and self._execute_order(
                    portfolio, hit[0], self._volume(i), hit[1], current_date, outcomes
                )
            except Exception as error:
                self._handle_strategy_error(strategy, current_date, "stop loss", error, errors)
                return
            if stopped:
                notify_trade(stopped, current_date, current_price, is_last_day)

        # Get trading date range
        start_idx, end_idx = self._start_idx, self._end_idx

        # Progress bar (only for non-parallel execution)
        iterator = range(start_idx, end_idx + 1)
        if not self.config.parallel_execution and self.config.show_progress:
            iterator = tqdm(
                iterator,
                desc=f"Backtesting {strategy.get_name()}",
                leave=False,
            )

        # Main backtest loop
        for i in iterator:
            current_date = dates[i - start_idx]

            # Extract lookback window
            lookback_data = window_of[max(0, i - lookback) : i]

            current_price = self._exec_price(i)
            signal_price = close_list[i - 1]
            portfolio_value = portfolio.get_portfolio_value(signal_price)

            prediction: Dict[str, Any] | None = None
            if i >= lookback:
                try:
                    strategy._portfolio_state = {
                        **portfolio.get_state_snapshot(include_positions=False),
                        "portfolio_value": portfolio_value,
                        "current_price": signal_price,
                        "timestamp": current_date,
                        "is_last_day": i == end_idx,
                    }
                    prediction = strategy.predict(
                        lookback_data,
                        strategy_trade_history,
                    )
                    strategy.validate_prediction(prediction)
                except Exception as error:
                    prediction = None
                    self._handle_strategy_error(
                        strategy,
                        current_date,
                        "prediction",
                        error,
                        errors,
                    )

            if not orders_first:
                check_stop(i, current_date, current_price, i == end_idx)

            if prediction is not None:
                trade_info = None

                try:
                    trade_info = self._execute_order(
                        portfolio,
                        prediction,
                        self._volume(i),
                        current_price,
                        current_date,
                        outcomes,
                    )
                except Exception as error:
                    self._handle_strategy_error(
                        strategy,
                        current_date,
                        "execution",
                        error,
                        errors,
                    )

                if trade_info is not None:
                    notify_trade(trade_info, current_date, current_price, i == end_idx)

            held = portfolio.get_total_shares()
            if i == end_idx and self.config.final_liquidation and held != 0:
                try:
                    liquidation = self._execute_order(
                        portfolio,
                        self._closing_order(held, forced_liquidation=True),
                        self._volume(i),
                        current_price,
                        current_date,
                        outcomes,
                    )
                    if liquidation is not None:
                        notify_trade(liquidation, current_date, current_price, True)
                except Exception as error:
                    self._handle_strategy_error(
                        strategy,
                        current_date,
                        "final liquidation",
                        error,
                        errors,
                    )

            if orders_first:
                check_stop(i, current_date, current_price, i == end_idx)

            # Shorts pay the borrow fee on their closing market value.
            held = portfolio.get_total_shares()
            close_price = close_list[i]
            if held < 0:
                fee = -held * close_price * borrow_per_bar
                portfolio.cash -= fee
                borrow_fees += fee
            # Positive cash earns interest at the bar's close.
            if portfolio.cash > 0:
                earned = portfolio.cash * cash_rates[i]
                portfolio.cash += earned
                interest += earned

            # Metrics use end-of-period equity after every fill and commission.
            portfolio_values.append(portfolio.get_portfolio_value(close_price))
            exposure.append(held != 0)

        return self._summarize(
            strategy,
            portfolio,
            portfolio_values,
            exposure,
            benchmark_values,
            errors,
            outcomes,
            {"interest": interest, "borrow_fees": borrow_fees},
        )

    def _summarize(
        self,
        strategy: Strategy,
        portfolio: Portfolio,
        portfolio_values: Any,
        exposure: Any,
        benchmark_values: pd.Series,
        errors: List[Dict[str, Any]],
        outcomes: List[Dict[str, Any]],
        cash_flows: Dict[str, float],
    ) -> Dict[str, Any]:
        """Turn one simulated equity path into the result dict shared by both engines."""
        # Create portfolio values series
        portfolio_series = pd.Series(portfolio_values, index=benchmark_values.index)

        # Calculate returns
        returns = _returns(portfolio_series)

        # The portfolio is discarded after this run, so its records need no defensive copy.
        trade_history = portfolio.trade_history

        # Calculate metrics
        metrics = calculate_metrics(
            trade_history=trade_history,
            portfolio_values=portfolio_series,
            benchmark_values=benchmark_values,
            initial_capital=self.config.initial_capital,
            risk_free_rate=self.config.risk_free_rate,
            periods_per_year=self.periods_per_year,
            exposure=pd.Series(exposure, dtype=bool),
        )

        return {
            "metrics": metrics,
            "portfolio_values": portfolio_series,
            "trade_history": trade_history,
            "returns": returns,
            "errors": errors,
            "order_outcomes": outcomes,
            "cash_flows": cash_flows,
            "metadata": {
                **self._metadata,  # results copy it before anyone can change it
                "strategy": {
                    "class": f"{type(strategy).__module__}.{type(strategy).__qualname__}",
                    "name": strategy.get_name(),
                    "parameters": json_value(strategy.get_parameters()),
                },
            },
        }

    def _exec_price(self, i: int) -> float:
        """Return bar i's execution price, cached across vector strategies."""
        if i not in self._exec_prices:
            self._exec_prices[i] = self._extract_price(i)
        return self._exec_prices[i]

    def _volume(self, i: int) -> float | None:
        """Return bar i's volume when an order-size limit needs it."""
        return None if self._volumes is None else float(self._volumes[i])

    def _vector_target(self, strategy: VectorStrategy) -> np.ndarray:
        """Return validated wanted positions, one per data row; missing values mean flat."""
        raw = strategy.signals(self.data.copy())
        if isinstance(raw, pd.Series) and not raw.index.equals(self.data.index):
            raise ValueError("signals() must return a Series aligned with the data index")
        target = np.nan_to_num(np.asarray(raw, dtype=float), nan=0.0)
        if target.shape != (len(self.data),):
            raise ValueError(
                f"signals() must return one value per data row ({len(self.data)}), "
                f"got shape {target.shape}"
            )
        if np.abs(target).max() > 1:
            raise ValueError("signals() values must be between -1 and 1")
        return target

    def _prepare_vector(self, strategy: Strategy, errors: List[Dict[str, Any]]) -> np.ndarray:
        """Reset a vector strategy and return its positions; a tolerated failure means flat."""
        assert isinstance(strategy, VectorStrategy)
        self._reset(strategy)
        return self._wanted_positions(strategy, errors)

    def _wanted_positions(
        self, strategy: VectorStrategy, errors: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Return validated positions, applying the configured error policy."""
        try:
            return self._vector_target(strategy)
        except Exception as error:
            timestamp = self.data.index[self._start_idx]
            self._handle_strategy_error(strategy, timestamp, "signals", error, errors)
            return np.zeros(len(self.data))

    def _run_vector_strategy(
        self, strategy: VectorStrategy, benchmark_values: pd.Series
    ) -> Dict[str, Any]:
        """Simulate a precomputed position series, visiting only bars where something happens.

        Fills use the same order and portfolio code as the per-bar engine. Only the
        search for the next order or stop, and the valuation between them, is vectorized.
        """
        if self.config.max_volume_participation is not None:
            raise ValueError("VectorStrategy does not support max_volume_participation")

        start, end = self._start_idx, self._end_idx
        index = self.data.index
        opens, highs, lows, closes = self._ohlc
        portfolio = Portfolio(
            self.config.initial_capital,
            record_position_snapshots=self.config.record_position_snapshots,
        )
        errors: List[Dict[str, Any]] = []
        outcomes: List[Dict[str, Any]] = []
        equity = np.empty(end - start + 1)
        exposure = np.empty(end - start + 1, dtype=bool)
        orders_first = self.config.execution_price == "open"
        borrow_per_bar = self.config.short_borrow_rate / self.periods_per_year
        stop: float | None = None
        flows = {"interest": 0.0, "borrow_fees": 0.0}
        settled = start  # first bar whose close is not valued yet
        checked = start  # first bar whose range is not checked against the stop yet

        target = self._wanted_positions(strategy, errors)

        def settle(until: int) -> None:
            """Value the closes of bars before ``until`` with the position held over them."""
            nonlocal settled
            if until <= settled:
                return
            held = portfolio.get_total_shares()
            window = closes[settled:until]
            cash: Any = portfolio.cash
            fees = window * (-held * borrow_per_bar) if held < 0 and borrow_per_bar else None
            rates = self._cash_per_bar[settled:until] if portfolio.cash > 0 else None
            if rates is not None and not rates.any():
                rates = None
            if fees is not None or rates is not None:
                # Each bar pays its borrow fee, then compounds positive cash, as in the per-bar loop.
                growth = np.cumprod(1 + rates) if rates is not None else np.ones(len(window))
                paid = fees if fees is not None else np.zeros(len(window))
                before = np.concatenate(([1.0], growth[:-1]))
                cash = growth * (portfolio.cash - np.cumsum(paid / before))
                flows["borrow_fees"] += float(paid.sum())
                flows["interest"] += float(cash[-1]) - portfolio.cash + float(paid.sum())
                portfolio.cash = float(cash[-1])
            equity[settled - start : until - start] = cash + held * window
            exposure[settled - start : until - start] = held != 0
            settled = until

        def fill(i: int, order: Dict[str, Any], reference: float, stage: str) -> None:
            """Fill one order at bar i and keep the stop in step with the position."""
            nonlocal stop
            settle(i)
            try:
                trade_info = self._execute_order(
                    portfolio, order, None, reference, index[i], outcomes
                )
            except Exception as error:
                self._handle_strategy_error(strategy, index[i], stage, error, errors)
                return
            stop = self._next_stop(stop, trade_info, portfolio)

        def run_stops(last: int) -> None:
            """Fire the stop on the first unchecked bar up to ``last`` that trades through it."""
            nonlocal checked
            while stop is not None and checked <= last:
                held = portfolio.get_total_shares()
                hits = (
                    lows[checked : last + 1] <= stop
                    if held > 0
                    else highs[checked : last + 1] >= stop
                )
                if not hits.any():
                    break
                i = checked + int(hits.argmax())
                hit = self._stop_order(held, stop, float(opens[i]), float(highs[i]), float(lows[i]))
                assert hit is not None
                fill(i, hit[0], hit[1], "stop loss")
                checked = i + 1
            checked = max(checked, last + 1)

        # Bar i fills the position wanted at the close of bar i - 1; trading starts flat.
        wanted = target[start - 1 : end]
        for offset in np.flatnonzero(np.diff(wanted, prepend=0.0)):
            i = start + int(offset)
            run_stops(i - 1 if orders_first else i)
            price = self._exec_price(i)
            settle(i)  # interest earned while waiting is part of the money to invest
            held = portfolio.get_total_shares()
            if held != 0:
                fill(i, self._closing_order(held), price, "execution")
            want = float(wanted[offset])
            if want != 0 and portfolio.get_total_shares() == 0:
                entry = {
                    "signal": "buy" if want > 0 else "short",
                    "size": 0,
                    "budget": abs(want) * portfolio.cash,
                    "order_ids": None,
                    "stop_loss": strategy.stop_loss,
                }
                fill(i, entry, price, "execution")

        if self.config.final_liquidation:
            run_stops(end - 1 if orders_first else end)
            held = portfolio.get_total_shares()
            if held != 0:
                fill(
                    end,
                    self._closing_order(held, forced_liquidation=True),
                    self._exec_price(end),
                    "final liquidation",
                )
        run_stops(end)
        settle(end + 1)

        return self._summarize(
            strategy,
            portfolio,
            np.concatenate(([self.config.initial_capital], equity)),
            exposure,
            benchmark_values,
            errors,
            outcomes,
            flows,
        )

    def _handle_strategy_error(
        self,
        strategy: Strategy,
        timestamp: datetime,
        stage: str,
        error: Exception,
        errors: List[Dict[str, Any]],
    ) -> None:
        """Raise a contextual error or append a structured diagnostic."""
        wrapped = StrategyExecutionError(strategy.get_name(), timestamp, stage, error)
        if self.config.error_policy == "raise":
            raise wrapped from error

        errors.append(
            {
                "strategy": strategy.get_name(),
                "timestamp": timestamp,
                "stage": stage,
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )
        logger.warning(str(wrapped))

    def _run_benchmark(self) -> Dict[str, Any]:
        """Run buy-and-hold benchmark."""
        # Create portfolio
        portfolio = Portfolio(
            self.config.initial_capital,
            record_position_snapshots=self.config.record_position_snapshots,
        )

        start_idx, end_idx = self._start_idx, self._end_idx
        index = self.data.index
        closes = self._ohlc[3][start_idx : end_idx + 1]
        timestamps = index[start_idx - 1 : end_idx + 1]
        outcomes: List[Dict[str, Any]] = []

        # Buy and hold fills at most twice, so every bar is valued in one vectorized step.
        if not (start_idx == end_idx and self.config.final_liquidation):
            self._execute_order(
                portfolio,
                {"signal": "buy", "size": 0, "budget": portfolio.cash},
                self._volume(start_idx),
                self._exec_price(start_idx),
                index[start_idx],
                outcomes,
            )
        held = portfolio.get_total_shares()
        liquidate = self.config.final_liquidation and held > 0
        settled = len(closes) - liquidate  # a liquidated last bar earns interest on the proceeds
        cash = np.full(len(closes), portfolio.cash)
        if portfolio.cash > 0:
            growth = np.cumprod(1 + self._cash_per_bar[start_idx : end_idx + 1])
            cash[:settled] *= growth[:settled]
        interest = float(cash[settled - 1]) - portfolio.cash
        portfolio.cash = float(cash[settled - 1])
        equity = cash + held * closes
        exposure = np.full(len(closes), held > 0)
        if liquidate:
            self._execute_order(
                portfolio,
                self._closing_order(held, forced_liquidation=True),
                self._volume(end_idx),
                self._exec_price(end_idx),
                index[end_idx],
                outcomes,
            )
            if portfolio.cash > 0:
                earned = portfolio.cash * float(self._cash_per_bar[end_idx])
                portfolio.cash += earned
                interest += earned
            equity[-1] = portfolio.get_portfolio_value(float(closes[-1]))
            exposure[-1] = portfolio.get_total_shares() > 0

        # Create series
        portfolio_series = pd.Series(
            np.concatenate(([self.config.initial_capital], equity)), index=timestamps
        )
        returns = _returns(portfolio_series)

        # Benchmark metrics compare the benchmark with the same marked equity series.
        metrics = calculate_metrics(
            trade_history=portfolio.get_trade_history(),
            portfolio_values=portfolio_series,
            benchmark_values=portfolio_series,  # Compare to itself
            initial_capital=self.config.initial_capital,
            risk_free_rate=self.config.risk_free_rate,
            periods_per_year=self.periods_per_year,
            exposure=pd.Series(exposure, index=timestamps[1:], dtype=bool),
        )

        return {
            "metrics": metrics,
            "portfolio_values": portfolio_series,
            "trade_history": portfolio.get_trade_history(),
            "returns": returns,
            "errors": [],
            "order_outcomes": outcomes,
            "cash_flows": {"interest": interest, "borrow_fees": 0.0},
            "metadata": {
                **self._metadata,
                "strategy": {"name": "benchmark", "class": "buy_and_hold"},
            },
        }
