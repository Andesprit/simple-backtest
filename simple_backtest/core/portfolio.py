"""Portfolio management for positions, cash, and trade history."""

from copy import deepcopy
from datetime import datetime
from math import isfinite
from typing import Any, Dict, List, Optional
from uuid import uuid4


class Portfolio:
    """Tracks cash, positions, and trade history with FIFO position management.

    This portfolio models one cash-funded instrument held either long or short,
    never both at once. ``shares`` is a generic fractional quantity. Shorts are
    fully collateralized: short value cannot exceed account equity when opened.
    Margin calls, leverage, contract multipliers, and currency conversion are
    not modeled.
    """

    def __init__(self, initial_capital: float, *, record_position_snapshots: bool = False):
        """Initialize portfolio.

        :param initial_capital: Starting cash (must be positive)
        :param record_position_snapshots: Include open-lot copies in trade records
        """
        if not isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError(f"initial_capital must be positive, got {initial_capital}")

        self.initial_capital = initial_capital
        self.record_position_snapshots = record_position_snapshots
        self.cash = initial_capital
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.trade_history: List[Dict[str, Any]] = []
        self._total_shares = 0.0

    def get_total_shares(self) -> float:
        """Return total units/quantity held across all positions (negative when short).

        Note: 'shares' here means generic units (stocks, lots, coins, contracts, etc.)
        """
        return self._total_shares

    def get_portfolio_value(self, current_price: float) -> float:
        """Calculate total portfolio value.

        :param current_price: Current market price per unit
        :return: Cash + position values
        """
        if not isfinite(current_price) or current_price < 0:
            raise ValueError(f"current_price must be finite and non-negative, got {current_price}")
        position_value = self.get_total_shares() * current_price
        return self.cash + position_value

    def can_afford(self, shares: float, price: float, commission: float) -> bool:
        """Check if sufficient cash for purchase.

        :param shares: Units/quantity to buy (fractional allowed)
        :param price: Price per unit
        :param commission: Commission cost
        :return: True if affordable
        """
        total_cost = (shares * price) + commission
        return self.cash >= total_cost

    def short_capacity(self, price: float) -> float:
        """Return the short value that can still be opened without exceeding equity.

        :param price: Price per unit
        :return: Account equity minus the value of shorts already held
        """
        return self.cash + 2 * min(self._total_shares, 0.0) * price

    def can_short(self, shares: float, price: float, commission: float) -> bool:
        """Check that a new short stays fully collateralized by account equity."""
        return shares * price + commission <= self.short_capacity(price)

    def execute_buy(
        self,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute buy order and update portfolio.

        :param shares: Units/quantity to buy (positive, fractional allowed)
        :param price: Price per unit (positive)
        :param commission: Commission cost (non-negative)
        :param timestamp: Execution time
        :param order_id: Order ID (auto-generated if None)
        :return: Trade info dict
        """
        self._validate_order_values(shares, price, commission)
        if self._total_shares < 0:
            raise ValueError("Cannot buy while short; cover the short position first")

        total_cost = (shares * price) + commission

        if not self.can_afford(shares, price, commission):
            raise ValueError(f"Insufficient cash. Need {total_cost:.2f}, have {self.cash:.2f}")

        return self._open_lot("buy", shares, price, commission, timestamp, order_id)

    def execute_short(
        self,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute short sale and hold the proceeds as cash.

        :param shares: Units/quantity to short (positive, fractional allowed)
        :param price: Price per unit (positive)
        :param commission: Commission cost (non-negative)
        :param timestamp: Execution time
        :param order_id: Order ID (auto-generated if None)
        :return: Trade info dict
        """
        self._validate_order_values(shares, price, commission)
        if self._total_shares > 0:
            raise ValueError("Cannot short while long; sell the long position first")

        if not self.can_short(shares, price, commission):
            raise ValueError(
                f"Short value would exceed account equity. "
                f"Capacity {self.short_capacity(price):.2f}, need {shares * price + commission:.2f}"
            )

        return self._open_lot("short", shares, price, commission, timestamp, order_id)

    def _open_lot(
        self,
        signal: str,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_id: Optional[str],
    ) -> Dict[str, Any]:
        """Record a validated buy or short lot and its cash movement."""
        direction = 1 if signal == "buy" else -1

        # Generate order ID if not provided
        if order_id is None:
            order_id = f"{signal.upper()}_{uuid4().hex[:8]}"
        elif order_id in self.positions:
            raise ValueError(f"Position with order_id '{order_id}' already exists")

        # A buy pays for the units; a short receives the sale proceeds.
        self.cash -= direction * shares * price + commission

        # Add position
        self.positions[order_id] = {
            "shares": shares,
            "entry_price": price,
            "entry_time": timestamp,
            "entry_commission": commission,
        }
        self._total_shares += direction * shares

        # Create trade record
        trade_info = {
            "order_id": order_id,
            "timestamp": timestamp,
            "signal": signal,
            "shares": shares,
            "price": price,
            "commission": commission,
            "portfolio_value": self.get_portfolio_value(price),
            "cash": self.cash,
            "total_shares": self.get_total_shares(),
            "pnl": None,
        }
        if self.record_position_snapshots:
            trade_info["positions"] = deepcopy(self.positions)

        self.trade_history.append(trade_info)
        return trade_info

    def execute_sell(
        self,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute sell order using FIFO or specified order IDs.

        :param shares: Units/quantity to sell (positive, fractional allowed)
        :param price: Price per unit (positive)
        :param commission: Commission cost (non-negative)
        :param timestamp: Execution time
        :param order_ids: Specific orders to sell from (FIFO if None)
        :return: Trade info dict with P&L
        """
        self._validate_order_values(shares, price, commission)

        total_shares_held = self.get_total_shares()
        if shares > total_shares_held:
            raise ValueError(
                f"Insufficient shares. Trying to sell {shares}, have {total_shares_held}"
            )

        if self.cash + shares * price < commission:
            raise ValueError("Insufficient cash and proceeds to pay sell commission")

        return self._close_lots("sell", shares, price, commission, timestamp, order_ids)

    def execute_cover(
        self,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Buy back shorted units using FIFO or specified order IDs.

        A cover is never refused for lack of cash: there are no margin calls, so
        a short that loses more than the account holds leaves cash negative.

        :param shares: Units/quantity to cover (positive, fractional allowed)
        :param price: Price per unit (positive)
        :param commission: Commission cost (non-negative)
        :param timestamp: Execution time
        :param order_ids: Specific short orders to cover (FIFO if None)
        :return: Trade info dict with P&L
        """
        self._validate_order_values(shares, price, commission)

        short_shares_held = max(-self._total_shares, 0.0)
        if shares > short_shares_held:
            raise ValueError(
                f"Insufficient short shares. Trying to cover {shares}, have {short_shares_held}"
            )

        return self._close_lots("cover", shares, price, commission, timestamp, order_ids)

    def _close_lots(
        self,
        signal: str,
        shares: float,
        price: float,
        commission: float,
        timestamp: datetime,
        order_ids: Optional[List[str]],
    ) -> Dict[str, Any]:
        """Close validated quantity from open lots; a sell closes longs, a cover closes shorts."""
        direction = 1 if signal == "sell" else -1

        # Determine which positions to sell from
        if order_ids is not None:
            if len(order_ids) != len(set(order_ids)):
                raise ValueError("order_ids contains duplicate order_ids")
            # Validate specified order_ids exist
            invalid_ids = set(order_ids) - set(self.positions.keys())
            if invalid_ids:
                raise ValueError(f"Invalid order_ids specified: {invalid_ids}")
            sell_order_ids = order_ids
            selected_shares = sum(self.positions[order_id]["shares"] for order_id in order_ids)
            if selected_shares < shares:
                raise ValueError(
                    f"Selected order_ids contain only {selected_shares:g} shares, "
                    f"cannot sell {shares:g}"
                )
        else:
            # Use FIFO: sort by entry_time
            sell_order_ids = sorted(
                self.positions.keys(), key=lambda oid: self.positions[oid]["entry_time"]
            )

        # Sell shares from positions
        shares_remaining = shares
        total_pnl = 0.0
        closed_order_ids = []
        fills = []

        for order_id in sell_order_ids:
            if shares_remaining <= 0:
                break

            position = self.positions[order_id]
            position_shares = position["shares"]
            entry_price = position["entry_price"]
            entry_commission = position.get("entry_commission", 0.0)

            # Calculate how much to sell from this position
            shares_to_sell = min(shares_remaining, position_shares)

            # Calculate P&L for this portion
            entry_commission_allocated = entry_commission * (shares_to_sell / position_shares)
            pnl = direction * shares_to_sell * (price - entry_price) - entry_commission_allocated
            total_pnl += pnl

            # Update position
            position["shares"] -= shares_to_sell
            position["entry_commission"] -= entry_commission_allocated
            shares_remaining -= shares_to_sell
            fills.append(
                {
                    "order_id": order_id,
                    "shares": shares_to_sell,
                    "entry_price": entry_price,
                    "entry_commission": entry_commission_allocated,
                    "pnl_before_exit_commission": pnl,
                }
            )

            # Remove position if fully closed
            if position["shares"] == 0:
                closed_order_ids.append(order_id)

        # Remove closed positions
        for order_id in closed_order_ids:
            del self.positions[order_id]

        self._total_shares -= direction * shares

        # A sell adds proceeds to cash; a cover pays to buy the units back.
        self.cash += direction * shares * price - commission

        # Adjust total P&L for commission
        total_pnl -= commission

        # Create trade record
        trade_info = {
            "order_id": f"{signal.upper()}_{uuid4().hex[:8]}",
            "timestamp": timestamp,
            "signal": signal,
            "shares": shares,
            "price": price,
            "commission": commission,
            "portfolio_value": self.get_portfolio_value(price),
            "cash": self.cash,
            "total_shares": self.get_total_shares(),
            "pnl": total_pnl,
            "fills": fills,
        }
        if self.record_position_snapshots:
            trade_info["positions"] = deepcopy(self.positions)

        self.trade_history.append(trade_info)
        return trade_info

    def get_trade_history(self) -> List[Dict[str, Any]]:
        """Return copy of trade history."""
        return deepcopy(self.trade_history)

    def reset(self) -> None:
        """Reset to initial state."""
        self.cash = self.initial_capital
        self.positions.clear()
        self.trade_history.clear()
        self._total_shares = 0.0

    def get_state_snapshot(self, *, include_positions: bool = True) -> Dict[str, Any]:
        """Return current state, optionally copying open lots."""
        state: Dict[str, Any] = {
            "cash": self.cash,
            "total_shares": self.get_total_shares(),
        }
        if include_positions:
            state["positions"] = deepcopy(self.positions)
        return state

    @staticmethod
    def _validate_order_values(shares: float, price: float, commission: float) -> None:
        """Validate numeric order inputs before any accounting mutation."""
        values = {"shares": shares, "price": price, "commission": commission}
        for name, value in values.items():
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number, got {value}")
        if shares <= 0:
            raise ValueError(f"shares must be positive, got {shares}")
        if price <= 0:
            raise ValueError(f"price must be positive, got {price}")
        if commission < 0:
            raise ValueError(f"commission must be non-negative, got {commission}")

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"Portfolio(cash={self.cash:.2f}, "
            f"positions={len(self.positions)}, "
            f"total_shares={self.get_total_shares():.2f})"
        )
