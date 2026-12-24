"""Base optimizer class for strategy parameter optimization."""

from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Type

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from simple_backtest.config.settings import BacktestConfig
from simple_backtest.core.backtest import WORKER_START_SECONDS, Backtest
from simple_backtest.core.batch import CELLS, batch_metrics, can_batch, simulate
from simple_backtest.core.serialization import json_value, write_json
from simple_backtest.metrics.objectives import rank_results
from simple_backtest.metrics.overfitting import (
    BLOCKS,
    block_sums,
    overfitting_probability,
    timing_spread,
)
from simple_backtest.strategy.base import Strategy
from simple_backtest.strategy.vector import VectorStrategy
from simple_backtest.utils.logger import get_logger
from simple_backtest.utils.validation import InsufficientHistoryError, validate_strategies

logger = get_logger(__name__)


def _score(backtest: Backtest, strategy: Strategy) -> tuple[dict[str, Any], np.ndarray]:
    """Run one candidate on its own; return its metrics and its block sums."""
    result = backtest.run([strategy]).get_strategy(strategy.get_name())
    returns = result.returns.to_numpy(dtype=float)[:, None]
    return result.metrics, block_sums(returns, _hold(backtest))


def _hold(backtest: Backtest) -> np.ndarray:
    """Return what buying and holding earned on every bar."""
    values = backtest._ensure_benchmark()["portfolio_values"].to_numpy(dtype=float)
    return values[1:] / values[:-1] - 1


class Optimizer(ABC):
    """Abstract base class for parameter optimization.

    Users can create custom optimizers by inheriting from this class
    and implementing the optimize() method.

    Example:
        class MyOptimizer(Optimizer):
            def optimize(self, data, config, strategy_class, param_space, metric):
                # Your optimization logic here
                return results_df
    """

    def __init__(self, name: str | None = None):
        """Initialize optimizer.

        :param name: Optimizer name (auto-generated if None)
        """
        self._name = name or self.__class__.__name__
        self.failures: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}
        self._blocks: List[np.ndarray] = []
        self._last_returns: np.ndarray | None = None

    def _prepare_search(self, param_space: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """Validate finite parameter lists and remove duplicate values in insertion order."""
        self.failures = []
        self.summary = {"attempted_evaluations": 0, "unique_candidates": 0}
        self._blocks = []
        cleaned = {}
        for name, values in param_space.items():
            if not isinstance(values, (list, tuple, range)) or not values:
                raise ValueError(f"Parameter '{name}' must have a non-empty sequence of candidates")
            unique: list[Any] = []
            for value in values:
                if value not in unique:
                    unique.append(value)
            cleaned[name] = unique
        # An empty mapping deliberately evaluates the strategy's defaults once.
        return cleaned

    def _finish_search(
        self, rows: list[dict[str, Any]], metric: str, metadata: dict[str, Any]
    ) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        ranked = rank_results(frame, metric)
        self.summary.update(
            successful_evaluations=len(frame),
            failed_evaluations=len(self.failures),
            undefined_objectives=len(frame) - len(ranked),
        )
        ranked.attrs["search"] = json_value(
            {
                **metadata,
                **self.summary,
                "objective": metric,
                "overfitting": self._overfitting(frame),
                "failures": self.failures.copy(),
            }
        )
        return ranked

    def _overfitting(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Judge the whole search: does winning on one half of the history help on the other?"""
        complete = bool(self._blocks) and sum(b.shape[2] for b in self._blocks) == len(frame)
        spread = frame["sharpe_ratio"].std() if "sharpe_ratio" in frame else None
        blocks = np.concatenate(self._blocks, axis=2) if complete else None
        return {
            "probability": None if blocks is None else overfitting_probability(blocks),
            "timing_spread": None if blocks is None else timing_spread(blocks),
            "blocks": BLOCKS,
            "sharpe_spread": None if spread is None or pd.isna(spread) else float(spread),
        }

    def _record_failure(self, parameters: Dict[str, Any], error: Exception) -> None:
        """Record an expected invalid parameter combination."""
        self.failures.append(
            {
                "parameters": parameters.copy(),
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )

    def _evaluate(
        self,
        backtest: Backtest,
        strategy_class: Type[Strategy],
        candidates: Iterable[Dict[str, Any]],
        warn: bool = False,
    ) -> list[dict[str, Any]]:
        """Test every candidate once and return its parameters and metrics, in order.

        Vector strategies share one short path. Every other strategy gets its own run, spread
        over worker processes when that saves time and ``parallel_execution`` is on.
        """
        rows: list[dict[str, Any]] = []
        waiting: list[tuple[dict[str, Any], VectorStrategy, np.ndarray]] = []
        single: list[tuple[dict[str, Any], Strategy]] = []
        # A subclass that replaces _run_backtest() must still see every candidate.
        shared_path = type(self)._run_backtest is Optimizer._run_backtest

        def flush() -> None:
            if not waiting:
                return
            benchmark = backtest._ensure_benchmark()["portfolio_values"]
            equity, exposure, trades, odd = simulate(
                backtest,
                [target for _, _, target in waiting],
                [strategy.stop_loss for _, strategy, _ in waiting],
            )
            exact = {k: backtest._run_vector_strategy(waiting[k][1], benchmark) for k in odd}
            for k, result in exact.items():
                equity[:, k] = result["portfolio_values"].to_numpy()[1:]
            start = np.full((1, equity.shape[1]), backtest.config.initial_capital)
            before = np.vstack([start, equity[:-1]])
            with np.errstate(divide="ignore", invalid="ignore"):
                self._blocks.append(block_sums(equity / before - 1, _hold(backtest)))
                metrics = batch_metrics(backtest, equity, exposure, trades)
            columns = [values.tolist() for values in metrics.values()]
            for k, ((row, _, _), values) in enumerate(zip(waiting, zip(*columns))):
                row.update(exact[k]["metrics"] if k in exact else zip(metrics, values))
            waiting.clear()

        for parameters in candidates:
            self.summary["attempted_evaluations"] += 1
            try:
                strategy = strategy_class(**parameters)
            except (TypeError, ValueError) as error:
                self._record_failure(parameters, error)
                if warn:
                    logger.warning(f"Invalid params {parameters}: {error}")
                continue
            row = dict(parameters)
            try:
                if not shared_path:
                    row.update(
                        self._run_backtest(
                            backtest.data, backtest.config, strategy, backtest=backtest
                        )
                    )
                    if self._last_returns is not None:
                        self._blocks.append(
                            block_sums(self._last_returns[:, None], _hold(backtest))
                        )
                        self._last_returns = None
                else:
                    validate_strategies([strategy], backtest.config.lookback_period)
                    if isinstance(strategy, VectorStrategy) and can_batch(backtest):
                        target = backtest._prepare_vector(strategy, [])
                        waiting.append((row, strategy, target))
                        if len(waiting) * len(target) >= CELLS:
                            flush()
                    else:
                        single.append((row, strategy))
            except InsufficientHistoryError as error:
                self._record_failure(parameters, error)
                if warn:
                    logger.warning(f"Invalid history for params {parameters}: {error}")
                continue
            rows.append(row)
        flush()

        if single:
            config = backtest.config
            backtest._ensure_benchmark()
            strategies = [strategy for _, strategy in single]
            # Workers take a while to start, so time one candidate before asking for them.
            started = perf_counter()
            scores = [_score(backtest, strategies[0])]
            remaining = (perf_counter() - started) * (len(single) - 1)
            many = config.parallel_execution and remaining > WORKER_START_SECONDS
            scores += Parallel(n_jobs=config.n_jobs if many else 1)(
                delayed(_score)(backtest, strategy)
                for strategy in tqdm(strategies[1:], desc="Running candidates", disable=not warn)
            )
            for (row, _), (metrics, blocks) in zip(single, scores):
                row.update(metrics)
                self._blocks.append(blocks)
        return rows

    @staticmethod
    def export_json(results: pd.DataFrame, path: str | Path) -> None:
        """Save ranked candidates and the provenance attached to their DataFrame."""
        write_json(path, {"schema_version": 1, "results": results, "metadata": results.attrs})

    @abstractmethod
    def optimize(
        self,
        data: pd.DataFrame,
        config: BacktestConfig,
        strategy_class: Type[Strategy],
        param_space: Dict[str, List[Any]],
        metric: str = "sharpe_ratio",
    ) -> pd.DataFrame:
        """Run optimization to find best parameters.

        :param data: OHLCV DataFrame with DatetimeIndex
        :param config: Backtest configuration
        :param strategy_class: Strategy class to optimize
        :param param_space: Dict of param_name: [values] to search
        :param metric: Metric to optimize (e.g., 'sharpe_ratio', 'total_return')
        :return: DataFrame of results sorted by metric (best first)
        """
        pass

    def get_name(self) -> str:
        """Get optimizer name."""
        return self._name

    def _run_backtest(
        self,
        data: pd.DataFrame,
        config: BacktestConfig,
        strategy: Strategy,
        backtest: Backtest | None = None,
    ) -> Dict[str, Any]:
        """Helper to run a single backtest and return metrics.

        :param data: OHLCV DataFrame
        :param config: Backtest configuration
        :param strategy: Strategy instance to test
        :return: Dict with parameters and metrics
        """
        bt = backtest or Backtest(data, config)
        results = bt.run([strategy])
        strategy_result = results.get_strategy(strategy.get_name())
        self._last_returns = strategy_result.returns.to_numpy(dtype=float)
        return strategy_result.metrics

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name='{self._name}')"
