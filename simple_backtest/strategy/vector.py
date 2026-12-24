"""Strategy that states its wanted position for every bar in one call."""

from abc import abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd

from simple_backtest.strategy.base import Strategy


class VectorStrategy(Strategy):
    """Fast-path strategy: one ``signals()`` call instead of one ``predict()`` per bar.

    ``signals()`` returns one value per data row: 1 is fully long, -1 is fully
    short, 0 is flat, and fractions scale the position against account equity.
    Missing values count as flat. A row's value is decided with that row's close
    and filled on the next bar.

    The engine trades only when the value changes. A change closes the current
    position and opens the new one at the same bar price, so resizing pays costs
    on the whole position. ``stop_loss`` is a fraction of the entry fill price;
    after a stop the strategy stays flat until the value changes again.

    The engine cannot audit signals for look-ahead. Compute each row from that
    row and earlier rows only. Volume participation limits are not supported.
    Set ``required_history`` to the longest indicator window: trading starts
    after ``lookback_period`` rows, and walk-forward folds supply only that many
    warm-up rows.
    """

    def __init__(self, name: Optional[str] = None, stop_loss: Optional[float] = None):
        """Initialize strategy.

        :param name: Strategy name (defaults to class name)
        :param stop_loss: Close a position this fraction away from its fill price
        """
        super().__init__(name=name)
        if stop_loss is not None and not 0 < stop_loss < 1:
            raise ValueError(f"stop_loss must be between 0 and 1, got {stop_loss}")
        self.stop_loss = stop_loss

    @abstractmethod
    def signals(self, data: pd.DataFrame) -> pd.Series:
        """Return the wanted position for every row of ``data``.

        :param data: Full OHLCV DataFrame, including the rows before trading starts
        :return: Series aligned with ``data`` holding values between -1 and 1
        """
        raise NotImplementedError("VectorStrategy must implement signals() method")

    def predict(self, data: pd.DataFrame, trade_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Unused: the engine reads signals() for the whole series instead."""
        raise NotImplementedError("VectorStrategy runs through signals(), not predict()")
