"""Input validation with custom exceptions."""

import warnings
from datetime import datetime
from typing import List

import numpy as np
import pandas as pd

from simple_backtest.strategy.base import Strategy


class BacktestError(Exception):
    """Base exception for backtesting."""

    pass


class DataValidationError(BacktestError):
    """Data validation error."""

    pass


class DateRangeError(BacktestError):
    """Date range validation error."""

    pass


class StrategyError(BacktestError):
    """Strategy validation error."""

    pass


class InsufficientHistoryError(StrategyError):
    """A strategy requires more history than the engine will provide."""

    pass


class StrategyExecutionError(StrategyError, RuntimeError):
    """A strategy callback or order failed during a backtest."""

    def __init__(
        self,
        strategy_name: str,
        timestamp: datetime,
        stage: str,
        cause: Exception,
    ) -> None:
        self.strategy_name = strategy_name
        self.timestamp = timestamp
        self.stage = stage
        self.cause = cause
        super().__init__(f"Strategy '{strategy_name}' {stage} failed at {timestamp}: {cause}")

    def __reduce__(self):
        """Preserve contextual constructor arguments across worker processes."""
        serialized_cause = RuntimeError(f"{type(self.cause).__name__}: {self.cause}")
        return (
            type(self),
            (self.strategy_name, self.timestamp, self.stage, serialized_cause),
        )


def validate_dataframe(
    data: pd.DataFrame, strict: bool = True, require_volume: bool = False
) -> None:
    """Validate DataFrame structure for backtesting with actionable error messages.

    The engine accepts one OHLC(V) series at a time. Its accounting model is
    cash-funded, long or short; asset-specific mechanics are not inferred here.

    :param data: DataFrame to validate (OHLCV format)
    :param strict: If True, raise errors; if False, warn only
    :param require_volume: If True, Volume column is required; if False, it's optional
    """
    # Check if DataFrame
    if not isinstance(data, pd.DataFrame):
        raise DataValidationError(
            f"Prices must be a pandas DataFrame, got {type(data).__name__}. "
            "For a CSV file use simple_backtest.read_prices('prices.csv')."
        )

    if data.empty:
        raise DataValidationError("The price table has no rows.")

    # Handle MultiIndex columns (common with yfinance)
    if isinstance(data.columns, pd.MultiIndex):
        # Get unique values from all levels except the first (which should be OHLCV names)
        if data.columns.nlevels == 2:
            # Typical yfinance structure: (OHLCV, Ticker)
            level_1_values = data.columns.get_level_values(1).unique()

            if len(level_1_values) == 1:
                # Single ticker - flatten by dropping the second level
                data.columns = data.columns.droplevel(1)
            else:
                # Multiple tickers - user needs to select one
                raise DataValidationError(
                    f"The table holds several instruments: {list(level_1_values)}. A test takes "
                    f"one: data.xs('{level_1_values[0]}', level=1, axis=1)"
                )
        else:
            # Complex MultiIndex - provide generic error
            raise DataValidationError(
                f"The columns have {data.columns.nlevels} levels. Use single names: "
                "Open, High, Low, Close."
            )

    # Check required columns
    required_columns = ["Open", "High", "Low", "Close"]
    if require_volume:
        required_columns.append("Volume")

    missing_columns = [col for col in required_columns if col not in data.columns]

    if missing_columns:
        fix = {
            name: wanted
            for wanted in missing_columns
            for name in data.columns
            if str(name).strip().lower() == wanted.lower()
        }
        hint = f" Rename them: data.rename(columns={fix})" if fix else ""
        raise DataValidationError(
            f"Missing columns: {missing_columns}. The table has {list(data.columns)}.{hint}"
        )

    # Check for duplicate columns
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise DataValidationError(f"DataFrame has duplicate column names: {duplicates}")

    # Validate data types
    cols_to_validate = ["Open", "High", "Low", "Close"]
    if "Volume" in data.columns:
        cols_to_validate.append("Volume")

    for col in cols_to_validate:
        col_data = data[col]

        if not pd.api.types.is_numeric_dtype(col_data):
            raise DataValidationError(
                f"Column '{col}' must hold numbers, got {col_data.dtype}, such as "
                f"{col_data.iloc[0]!r}. simple_backtest.read_prices() reads a CSV file with "
                "commas or currency signs in its numbers."
            )

    if _is_clean(data, required_columns, cols_to_validate):
        _warn_about_gaps(data.index)
        return

    # Something is wrong; find out what, to say it clearly.
    missing_counts = data[required_columns].isnull().sum()
    if missing_counts.any():
        nan_columns = missing_counts[missing_counts > 0].index.tolist()

        if strict:
            raise DataValidationError(
                f"{int(data[required_columns].isnull().any(axis=1).sum())} of {len(data)} rows "
                f"have no price in {nan_columns}. Remove them: data.dropna(subset={nan_columns})"
            )
        else:
            warnings.warn(
                f"DataFrame contains missing values:\n{missing_counts[missing_counts > 0]}",
                UserWarning,
            )

    # Check for infinite values
    inf_counts = data[cols_to_validate].isin([float("inf"), float("-inf")]).sum()
    if inf_counts.any():
        raise DataValidationError(
            f"DataFrame contains infinite values:\n{inf_counts[inf_counts > 0]}"
        )

    # Verify date index
    if not isinstance(data.index, pd.DatetimeIndex):
        if strict:
            raise DataValidationError(
                f"The index must hold dates (DatetimeIndex), got {type(data.index).__name__}. "
                "Set it: data.index = pd.to_datetime(data['Date'])"
            )
        else:
            warnings.warn(
                f"DataFrame index should be DatetimeIndex, got {type(data.index)}. "
                "Date-based operations may not work correctly.",
                UserWarning,
            )

    # Check if index is sorted
    if isinstance(data.index, pd.DatetimeIndex):
        if not data.index.is_monotonic_increasing:
            if strict:
                raise DataValidationError(
                    "The dates are not in order. Sort them: data = data.sort_index()"
                )
            else:
                warnings.warn(
                    "DataFrame index (dates) is not sorted in ascending order. "
                    "This may cause unexpected behavior.",
                    UserWarning,
                )

    # Check for duplicate indices
    if data.index.duplicated().any():
        duplicate_count = data.index.duplicated().sum()
        if strict:
            raise DataValidationError(
                f"{duplicate_count} dates appear twice (duplicate index values), first "
                f"{data.index[data.index.duplicated()][0]}. "
                "Keep one of each: data[~data.index.duplicated(keep='last')]"
            )
        else:
            warnings.warn(
                f"DataFrame has {duplicate_count} duplicate index values. "
                "This may cause unexpected behavior.",
                UserWarning,
            )

    # Validate OHLC relationships
    invalid_ohlc = (
        (data["High"] < data["Low"])
        | (data["Open"] < data["Low"])
        | (data["Open"] > data["High"])
        | (data["Close"] < data["Low"])
        | (data["Close"] > data["High"])
    )

    if invalid_ohlc.any():
        invalid_count = invalid_ohlc.sum()
        if strict:
            raise DataValidationError(
                f"{invalid_count} rows have invalid OHLC prices: an open or close outside the low "
                f"and high, first on {data.index[invalid_ohlc][0]}."
            )
        else:
            warnings.warn(
                f"DataFrame has {invalid_count} rows with invalid OHLC relationships.",
                UserWarning,
            )

    price_columns = ["Open", "High", "Low", "Close"]
    nonpositive_prices = (data[price_columns] <= 0).any()
    if nonpositive_prices.any():
        raise DataValidationError(
            "Price columns must be strictly positive. Invalid columns: "
            f"{nonpositive_prices[nonpositive_prices].index.tolist()}"
        )

    # Prices and volume cannot be negative; zero volume is valid.
    negative_values = (data[cols_to_validate] < 0).any()
    if negative_values.any():
        raise DataValidationError(
            f"DataFrame contains negative values in columns: "
            f"{negative_values[negative_values].index.tolist()}"
        )

    _warn_about_gaps(data.index)


def _is_clean(data: pd.DataFrame, required: list[str], numeric: list[str]) -> bool:
    """Check every rule of ``validate_dataframe`` at once, without saying which one failed."""
    index = data.index
    if not (isinstance(index, pd.DatetimeIndex) and index.is_monotonic_increasing):
        return False
    opens, highs, lows, closes = (
        data[name].to_numpy(dtype=float, na_value=np.nan)
        for name in ("Open", "High", "Low", "Close")
    )
    if not (
        index.is_unique
        and lows.min() > 0  # false for missing values, like every comparison below
        and highs.max() < np.inf
        and (lows <= opens).all()
        and (lows <= closes).all()
        and (opens <= highs).all()
        and (closes <= highs).all()
    ):
        return False
    if "Volume" not in numeric:
        return True
    volume = data["Volume"].to_numpy(dtype=float, na_value=np.nan)
    missing = np.isnan(volume)
    if missing.any():
        if "Volume" in required:
            return False
        volume = volume[~missing]
    return not len(volume) or bool(volume.min() >= 0 and volume.max() < np.inf)


def _warn_about_gaps(index: pd.Index) -> None:
    """Warn about long holes in the dates; nights, weekends, and holidays are normal."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return
    steps = np.diff(index.to_numpy(dtype="datetime64[ns]")).astype("timedelta64[ns]")
    typical = np.median(steps.astype(np.int64))
    holes = int((steps.astype(np.int64) > max(typical * 5, pd.Timedelta(days=5).value)).sum())
    if holes:
        warnings.warn(
            f"Found {holes} large gaps in date index (more than 5 days and 5x the usual step). "
            f"This may indicate missing data.",
            UserWarning,
            stacklevel=4,
        )


def validate_date_range(
    data: pd.DataFrame,
    trading_start_date: datetime | None,
    trading_end_date: datetime | None,
    lookback_period: int,
) -> None:
    """Validate trading date range compatibility with data.

    :param data: DataFrame with DatetimeIndex
    :param trading_start_date: Trading start (None = auto)
    :param trading_end_date: Trading end (None = auto)
    :param lookback_period: Rows needed before trading
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise DateRangeError("DataFrame must have DatetimeIndex for date range validation")

    if data.empty:
        raise DateRangeError("Cannot validate date range on empty DataFrame")

    data_start = data.index[0]
    data_end = data.index[-1]
    total_rows = len(data)

    # Validate lookback period
    if lookback_period >= total_rows:
        raise DateRangeError(
            f"lookback_period ({lookback_period}) must be less than total data rows ({total_rows})"
        )

    # Determine effective trading dates
    if trading_start_date is None:
        # Need at least lookback_period rows before trading can start
        if total_rows <= lookback_period:
            raise DateRangeError(
                f"Need at least {lookback_period + 1} rows for lookback_period={lookback_period}"
            )
        effective_start = data.index[lookback_period]
    else:
        effective_start = trading_start_date

    if trading_end_date is None:
        effective_end = data_end
    else:
        effective_end = trading_end_date

    # Validate start date
    if effective_start < data_start:
        raise DateRangeError(
            f"Trading start date ({effective_start}) is before data start ({data_start})"
        )

    if effective_start > data_end:
        raise DateRangeError(
            f"Trading start date ({effective_start}) is after data end ({data_end})"
        )

    # Validate end date
    if effective_end > data_end:
        raise DateRangeError(f"Trading end date ({effective_end}) is after data end ({data_end})")

    if effective_end < data_start:
        raise DateRangeError(
            f"Trading end date ({effective_end}) is before data start ({data_start})"
        )

    # Validate start < end
    if effective_start >= effective_end:
        raise DateRangeError(
            f"Trading start date ({effective_start}) must be before "
            f"trading end date ({effective_end})"
        )

    # Ensure enough data for lookback before trading starts
    start_idx = data.index.searchsorted(effective_start, side="left")
    end_idx = data.index.searchsorted(effective_end, side="right")
    if start_idx >= end_idx:
        raise DateRangeError("Requested date interval contains no trading bars")
    if start_idx < lookback_period:
        raise DateRangeError(
            f"Not enough data before trading start date for lookback_period={lookback_period}. "
            f"Need at least {lookback_period} rows before {effective_start}, "
            f"but only have {start_idx} rows."
        )


def validate_strategies(strategies: List[Strategy], lookback_period: int | None = None) -> None:
    """Validate list of strategies.

    :param strategies: List of strategies to validate
    :param lookback_period: Maximum history rows supplied to each strategy
    """
    if not strategies:
        raise StrategyError("Must provide at least one strategy")

    for i, strategy in enumerate(strategies):
        # Check inherits from base Strategy
        if not isinstance(strategy, Strategy):
            raise StrategyError(
                f"Strategy at index {i} does not inherit from base Strategy class. "
                f"Got type: {type(strategy)}"
            )

        # Check has predict method
        if not hasattr(strategy, "predict") or not callable(getattr(strategy, "predict")):
            raise StrategyError(
                f"Strategy '{strategy.get_name()}' does not have callable predict() method"
            )

        # Check name is valid
        name = strategy.get_name()
        if not name or not isinstance(name, str):
            raise StrategyError(
                f"Strategy at index {i} has invalid name: {name}. Must be non-empty string."
            )
        if name == "benchmark":
            raise StrategyError("Strategy name 'benchmark' is reserved for the internal benchmark")

        required_history = strategy.required_history
        if (
            isinstance(required_history, bool)
            or not isinstance(required_history, int)
            or required_history < 0
        ):
            raise StrategyError(
                f"Strategy '{name}' required_history must be a non-negative integer"
            )
        if lookback_period is not None and required_history > lookback_period:
            raise InsufficientHistoryError(
                f"Strategy '{name}' requires {required_history} history rows, "
                f"but lookback_period is {lookback_period}"
            )

    # Check for duplicate names
    strategy_names = [s.get_name() for s in strategies]
    duplicate_names = [name for name in strategy_names if strategy_names.count(name) > 1]

    if duplicate_names:
        raise StrategyError(
            f"Duplicate strategy names found: {set(duplicate_names)}. "
            f"All strategies must have unique names."
        )
