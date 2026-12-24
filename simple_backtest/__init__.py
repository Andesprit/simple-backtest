"""A small, transparent framework for single-asset strategy backtests."""

__version__ = "0.6.0"

# Core imports
# Commission imports
from simple_backtest.commission import (
    Commission,
    FlatCommission,
    PercentageCommission,
    TieredCommission,
)
from simple_backtest.config.settings import BacktestConfig
from simple_backtest.core.backtest import Backtest
from simple_backtest.core.lookahead import LookaheadCheck, check_lookahead
from simple_backtest.core.portfolio import Portfolio
from simple_backtest.core.results import BacktestResults, StrategyResult

# Optimization imports
from simple_backtest.optimization import (
    GridSearchOptimizer,
    Optimizer,
    RandomSearchOptimizer,
    WalkForwardOptimizer,
)
from simple_backtest.optimization.results import WalkForwardFold, WalkForwardReport
from simple_backtest.prices import read_prices
from simple_backtest.strategy.base import Strategy
from simple_backtest.strategy.buy_and_hold import BuyAndHoldStrategy
from simple_backtest.strategy.dca import DCAStrategy
from simple_backtest.strategy.moving_average import MovingAverageStrategy
from simple_backtest.strategy.vector import VectorStrategy

__all__ = [
    # Core
    "BacktestConfig",
    "Backtest",
    "Portfolio",
    "Strategy",
    "VectorStrategy",
    "BacktestResults",
    "StrategyResult",
    "LookaheadCheck",
    "check_lookahead",
    "read_prices",
    # Built-in Strategies
    "BuyAndHoldStrategy",
    "DCAStrategy",
    "MovingAverageStrategy",
    # Optimization
    "Optimizer",
    "GridSearchOptimizer",
    "RandomSearchOptimizer",
    "WalkForwardOptimizer",
    "WalkForwardFold",
    "WalkForwardReport",
    # Commission
    "Commission",
    "PercentageCommission",
    "FlatCommission",
    "TieredCommission",
]
