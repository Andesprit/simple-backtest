"""Base Strategy class using Strategy and Template Method design patterns."""

from abc import ABC, abstractmethod
from copy import deepcopy
from inspect import signature
from math import isfinite
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class Strategy(ABC):
    """Abstract base class for trading strategies.

    Strategies trade one cash-funded instrument, long or short but never both
    at once. Quantities support fractional values. Shorts are fully
    collateralized; the engine does not model leverage, margin calls,
    derivatives contract multipliers, or currency conversion.

    Implement predict() to define strategy logic. State persists within a backtest
    but is reset between runs. Set ``required_history`` to the minimum number of
    prior rows needed by the strategy; incompatible backtest and optimization
    configurations are rejected before execution.

    Helper methods available in predict():
    - has_position(): Check if holding any units
    - get_position(): Get current units/quantity held
    - get_cash(): Get available cash
    - get_portfolio_value(): Get total portfolio value
    - buy(shares): Return buy signal (shares = units/quantity)
    - sell(shares): Return sell signal (shares = units/quantity)
    - sell_all(): Sell all positions (FIFO)
    - short(shares): Return short-sale signal
    - cover(shares): Return signal to buy back shorted units
    - cover_all(): Cover the whole short position (FIFO)
    - hold(): Return hold signal
    - buy_percent(percent): Buy units worth percent of portfolio
    - buy_cash(amount): Buy units worth specific cash amount
    - buy_budget(amount): Cap total spending including execution costs
    - short_budget(amount): Cap short value including execution costs

    Entry helpers accept ``stop_loss``, a fraction of the entry fill price. The
    engine closes the whole position when a later bar trades through that price,
    filling at the stop or at the open when the bar gaps beyond it.

    During predict(), valuations and sizing use the last supplied Close. Sizing
    with buy_cash/buy_percent produces fixed quantities; execution gaps or costs
    may make them unaffordable. buy_budget leaves quantity sizing to execution.
    trade_history is a strategy-owned copy, isolated from engine accounting.
    """

    required_history: int = 0

    def __init__(self, name: Optional[str] = None):
        """Initialize strategy.

        :param name: Strategy name (defaults to class name)
        """
        self._name = name or self.__class__.__name__
        self.required_history = type(self).required_history
        self._state_initialized = False
        self._portfolio_state: Dict[str, Any] | None = None  # Injected by backtest engine
        self._random_seed: int | None = None
        self._brought: List[str] = []  # Prices and models it held before the first bar
        self.rng = np.random.default_rng()

    def get_parameters(self) -> Dict[str, Any]:
        """Snapshot constructor attributes; override for parameters stored under other names."""
        parameters: Dict[str, Any] = {}
        for name, parameter in signature(type(self).__init__).parameters.items():
            if name == "self" or parameter.kind in (
                parameter.VAR_POSITIONAL,
                parameter.VAR_KEYWORD,
            ):
                continue
            if name == "name":
                parameters[name] = self.get_name()
            elif hasattr(self, name):
                parameters[name] = deepcopy(getattr(self, name))
            else:
                parameters[name] = {
                    "unavailable": "override get_parameters() to capture this value"
                }
        return parameters

    def get_name(self) -> str:
        """Return strategy name."""
        return self._name

    @abstractmethod
    def predict(self, data: pd.DataFrame, trade_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate trading signal.

        :param data: OHLCV DataFrame with lookback window
        :param trade_history: List of past trades (for backward compatibility)
        :return: Dict with "signal" ("buy"/"hold"/"sell"), "size", "order_ids"

        Note: Use helper methods (has_position(), buy(), sell_all(), etc.) instead of
        parsing trade_history manually.
        """
        raise NotImplementedError("Strategy must implement predict() method")

    # Portfolio state access methods

    def has_position(self) -> bool:
        """Check if currently holding any long or short position.

        :return: True if holding or short any shares, False otherwise
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return self._portfolio_state["total_shares"] != 0

    def get_position(self) -> float:
        """Get current total shares held.

        :return: Number of shares currently held (negative when short)
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return self._portfolio_state["total_shares"]

    def get_cash(self) -> float:
        """Get available cash.

        :return: Current cash balance
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return self._portfolio_state["cash"]

    def get_portfolio_value(self) -> float:
        """Get total portfolio value (cash + positions).

        :return: Total portfolio value
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return self._portfolio_state["portfolio_value"]

    # Signal helper methods

    @staticmethod
    def _with_stop(order: Dict[str, Any], stop_loss: Optional[float]) -> Dict[str, Any]:
        """Attach a protective stop to an entry order when one is requested."""
        if stop_loss is not None:
            order["stop_loss"] = stop_loss
        return order

    def buy(self, shares: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Helper to return buy signal.

        :param shares: Number of shares to buy
        :param stop_loss: Close the position this fraction below the fill price
        :return: Buy signal dict
        """
        return self._with_stop({"signal": "buy", "size": shares, "order_ids": None}, stop_loss)

    def short(self, shares: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Helper to return short-sale signal.

        :param shares: Number of shares to short
        :param stop_loss: Close the position this fraction above the fill price
        :return: Short signal dict
        """
        return self._with_stop({"signal": "short", "size": shares, "order_ids": None}, stop_loss)

    def cover(self, shares: float, order_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Helper to buy back shorted shares.

        :param shares: Number of shares to cover
        :param order_ids: Specific short order IDs to cover (FIFO if None)
        :return: Cover signal dict
        """
        return {"signal": "cover", "size": shares, "order_ids": order_ids}

    def cover_all(self) -> Dict[str, Any]:
        """Helper to cover the whole short position (FIFO).

        :return: Cover signal dict for all shorted shares
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return self.cover(-self._portfolio_state["total_shares"])

    def sell(self, shares: float, order_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Helper to return sell signal.

        :param shares: Number of shares to sell
        :param order_ids: Specific order IDs to sell from (FIFO if None)
        :return: Sell signal dict
        """
        return {"signal": "sell", "size": shares, "order_ids": order_ids}

    def sell_all(self) -> Dict[str, Any]:
        """Helper to sell all positions (FIFO).

        :return: Sell signal dict for all shares
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )
        return {"signal": "sell", "size": self._portfolio_state["total_shares"], "order_ids": None}

    def hold(self) -> Dict[str, Any]:
        """Helper to return hold signal (no action).

        :return: Hold signal dict
        """
        return {"signal": "hold", "size": 0, "order_ids": None}

    # Position sizing helpers

    def buy_percent(self, percent: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Buy shares worth percent of current portfolio value.

        :param percent: Percentage as decimal (e.g., 0.1 for 10%)
        :param stop_loss: Close the position this fraction below the fill price
        :return: Buy signal dict

        Example:
            return self.buy_percent(0.1)  # Invest 10% of portfolio
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )

        portfolio_value = self._portfolio_state["portfolio_value"]
        current_price = self._portfolio_state["current_price"]

        if current_price <= 0:
            return self.hold()

        shares = (portfolio_value * percent) / current_price
        return self.buy(shares, stop_loss)

    def buy_cash(self, amount: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Buy shares worth specific cash amount.

        :param amount: Cash amount to invest
        :param stop_loss: Close the position this fraction below the fill price
        :return: Buy signal dict

        Example:
            return self.buy_cash(5000)  # Invest $5000
        """
        if self._portfolio_state is None:
            raise RuntimeError(
                "Portfolio state not available. This method can only be called inside predict()."
            )

        current_price = self._portfolio_state["current_price"]

        if current_price <= 0:
            return self.hold()

        shares = amount / current_price
        return self.buy(shares, stop_loss)

    def buy_budget(self, amount: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Spend at most amount including fees; execution sizes the order without price leakage."""
        return self._with_stop(
            {"signal": "buy", "size": 0, "budget": amount, "order_ids": None}, stop_loss
        )

    def short_budget(self, amount: float, stop_loss: Optional[float] = None) -> Dict[str, Any]:
        """Short at most amount of value including fees; execution sizes the order."""
        return self._with_stop(
            {"signal": "short", "size": 0, "budget": amount, "order_ids": None}, stop_loss
        )

    def on_trade_executed(self, trade_info: Dict[str, Any]) -> None:
        """Hook called after trade execution.

        :param trade_info: Trade details (order_id, timestamp, signal, shares, price, etc.)
        """
        pass

    def reset_state(self) -> None:
        """Reset internal state before new backtest run."""
        self._state_initialized = False
        self._portfolio_state = None
        self.rng = np.random.default_rng(self._random_seed)

    def validate_prediction(self, prediction: Dict[str, Any]) -> None:
        """Validate prediction format.

        :param prediction: Dict returned by predict()
        """
        required_keys = {"signal", "size"}
        missing_keys = required_keys - set(prediction.keys())
        if missing_keys:
            raise ValueError(
                f"Strategy {self._name} prediction missing required keys: {missing_keys}"
            )

        signal = prediction.get("signal")
        valid_signals = {"buy", "hold", "sell", "short", "cover"}
        if signal not in valid_signals:
            raise ValueError(
                f"Strategy {self._name} returned invalid signal '{signal}'. "
                f"Must be one of: {valid_signals}"
            )

        size = prediction.get("size")
        if (
            not isinstance(size, (int, float))
            or isinstance(size, bool)
            or not isfinite(size)
            or size < 0
        ):
            raise ValueError(
                f"Strategy {self._name} returned invalid size '{size}'. "
                f"Must be a finite non-negative number."
            )

        if signal == "hold" and size != 0:
            raise ValueError(f"Strategy {self._name} returned hold with non-zero size; use size 0")

        if "budget" in prediction:
            budget = prediction["budget"]
            if signal not in ("buy", "short") or size != 0:
                raise ValueError("Budget orders must be buy or short signals with size 0")
            if (
                isinstance(budget, bool)
                or not isinstance(budget, (int, float))
                or not isfinite(budget)
                or budget < 0
            ):
                raise ValueError("budget must be a finite non-negative number")

        stop_loss = prediction.get("stop_loss")
        if stop_loss is not None:
            if signal not in ("buy", "short"):
                raise ValueError("stop_loss can only be attached to buy or short signals")
            if (
                isinstance(stop_loss, bool)
                or not isinstance(stop_loss, (int, float))
                or not isfinite(stop_loss)
                or stop_loss <= 0
                or (signal == "buy" and stop_loss >= 1)
            ):
                raise ValueError(
                    "stop_loss must be a positive fraction of the fill price (below 1 for buys)"
                )

        if signal == "sell":
            if "order_ids" not in prediction:
                raise ValueError(
                    f"Strategy {self._name} returned 'sell' signal but did not specify 'order_ids'. "
                    f"Must provide list of order_ids to close or None to close oldest positions."
                )

    def __repr__(self) -> str:
        """String representation of strategy."""
        return f"{self.__class__.__name__}(name='{self._name}')"
