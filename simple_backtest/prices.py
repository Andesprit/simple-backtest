"""Read a price file the way people really get them, and say what was changed."""

import csv
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from simple_backtest.utils.validation import DataValidationError

NAMES = {
    "Date": ("date", "datetime", "timestamp", "time", "day", "", "unnamed: 0"),
    "Open": ("open",),
    "High": ("high",),
    "Low": ("low",),
    "Close": ("close", "close/last", "last", "price"),
    "Volume": ("volume", "vol", "vol."),
    "Adj Close": ("adj close", "adj. close", "adjusted close", "adj_close"),
}
PRICES = ["Open", "High", "Low", "Close"]
INSTRUMENT = ("symbol", "ticker", "name", "instrument", "isin", "<ticker>")
# 9, 16, and 400 are also what is left when a 3, 4, or 20-for-1 split is given upside down.
SPLITS = (1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 25, 30, 40, 50, 100, 400)
OFFSET = r"\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})$"


class SplitQuestion(DataValidationError):
    """A price jump that is probably a stock split; only the user can know."""

    def __init__(self, finding: str, day: str, ratio: float):
        self.finding, self.day, self.ratio = finding, day, ratio
        super().__init__(
            f'{finding}\nIf it was a split, pass splits={{"{day}": {ratio:g}}}. '
            "If the move was real, pass splits={}."
        )


def _day(stamp: pd.Timestamp) -> str:
    return f"{stamp:%Y-%m-%d}" if stamp == stamp.normalize() else f"{stamp:%Y-%m-%d %H:%M}"


def _rows(count: int) -> str:
    return "1 row" if count == 1 else f"{count:,} rows"


def _numbers(text: pd.DataFrame) -> pd.DataFrame:
    """Turn written numbers into numbers: 1,234.56 and 1.234,56 and $12.50 and 3.4M."""
    clean = text.apply(lambda column: column.str.replace(r"[^\d.,\-+eEkKmMbB]", "", regex=True))
    filled = pd.Series(clean[[c for c in PRICES if c in clean]].to_numpy().ravel()).dropna()
    commas, points = filled.str.contains(",").any(), filled.str.contains(".", regex=False).any()
    if commas and points:
        both = filled[filled.str.contains(",") & filled.str.contains(".", regex=False)]
        sample = both.iloc[0] if len(both) else ","
        decimal_comma = sample.rfind(",") > sample.rfind(".")
    else:
        # Only commas: 1,234 is a thousand and more, 12,5 is twelve and a half.
        thousands = filled[filled.str.contains(",")].str.fullmatch(r"[+-]?\d{1,3}(,\d{3})+")
        decimal_comma = commas and not thousands.all()
    group, decimal = (".", ",") if decimal_comma else (",", ".")

    def convert(column: pd.Series) -> pd.Series:
        plain = column.str.replace(group, "", regex=False).str.replace(decimal, ".", regex=False)
        size = plain.str[-1:].str.lower().map({"k": 1e3, "m": 1e6, "b": 1e9}).fillna(1.0)
        return pd.to_numeric(plain.str.rstrip("kKmMbB"), errors="coerce").astype(float) * size

    return clean.apply(convert)


def _dates(text: pd.Series, name: str, notes: list[str]) -> pd.Series:
    """Read dates in the usual ways of writing them; unreadable ones stay missing."""
    text = text.str.strip()
    given = text.dropna()
    if given.str.fullmatch(r"\d{8}").all():
        return pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    if given.str.fullmatch(r"\d{9,19}(\.0+)?").all():
        numbers = pd.to_numeric(text)
        unit = {10: "s", 9: "s", 13: "ms", 12: "ms", 16: "us", 19: "ns"}.get(
            len(given.iloc[0].split(".")[0])
        )
        if unit:
            return pd.to_datetime(numbers, unit=unit)

    zoned = given.str.contains(r"\d" + OFFSET, regex=True) & given.str.contains(":")
    if zoned.any():
        wall = pd.to_datetime(
            text.str.replace(OFFSET, "", regex=True), format="mixed", errors="coerce"
        )
        if (wall.dropna() == wall.dropna().dt.normalize()).all():
            return wall  # whole days: keep the day of the exchange
        notes.append("The times have a time zone; they were converted to UTC.")
        return pd.to_datetime(text, utc=True, format="mixed", errors="coerce").dt.tz_localize(None)

    parts = given.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}")
    if parts.notna().all().all():
        first, second = parts[0].astype(int), parts[1].astype(int)
        choices = [
            pd.to_datetime(text, dayfirst=day, format="mixed", errors="coerce")
            for day in (False, True)
        ]
        if first.max() > 12 or second.max() > 12:
            return choices[int(first.max() > 12)]
        # The right reading keeps the order of the file and the days close together.
        fits = [
            (not (d.is_monotonic_increasing or d.is_monotonic_decreasing), d.max() - d.min())
            for d in choices
        ]
        chosen = int(fits[1] < fits[0])
        if fits[0] == fits[1]:
            notes.append(f"In {name} a date like {given.iloc[0]} was read as month, day, year.")
        return choices[chosen]
    return pd.to_datetime(text, format="mixed", errors="coerce")


def _one_instrument(table: pd.DataFrame, written: list[str], name: str) -> None:
    """Stop when the file mixes instruments; one row of each day would mix their prices."""
    for place, title in enumerate(written):
        if title.lower() in INSTRUMENT:
            kinds = table.iloc[:, place].dropna().unique()
            if len(kinds) > 1:
                raise DataValidationError(
                    f"{name} holds {len(kinds):,} instruments ({', '.join(map(str, kinds[:3]))}"
                    f"{', and more' if len(kinds) > 3 else ''}). A test takes one: keep the rows "
                    f"of one {title.strip('<>').lower()}."
                )


def _read_text(path: Path) -> pd.DataFrame:
    """Read the file as a table of text, in the usual encodings."""
    with path.open("rb") as file:
        if b"\0" in file.read(4096):
            raise DataValidationError(
                f"{path.name} is not a text file (CSV). In Excel: Save As, then CSV."
            )
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(
                path,
                sep=None,
                engine="python",
                dtype=str,
                skipinitialspace=True,
                skip_blank_lines=False,
                encoding=encoding,
            )
        except UnicodeDecodeError:
            continue
        except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError):
            break
    raise DataValidationError(
        f"{path.name} is not a table. It needs one line of column names and one line for each day."
    )


def find_split(frame: pd.DataFrame) -> tuple[pd.Timestamp, float] | None:
    """Return the first jump between two bars that looks like a stock split."""
    before, after = frame["Close"].to_numpy()[:-1], frame["Open"].to_numpy()[1:]
    for size in SPLITS:
        for ratio in (size, 1 / size):
            hits = np.flatnonzero(np.abs(before / after / ratio - 1) < 0.06)
            if len(hits):
                return frame.index[hits[0] + 1], ratio
    return None


def _describe_holes(index: pd.DatetimeIndex, notes: list[str]) -> None:
    days = index.normalize().unique()
    if len(days) < 30 or len(days) < len(index):
        return
    weekends = (days.day_of_week >= 5).mean() > 0.1
    expected = pd.date_range(days[0], days[-1], freq="D" if weekends else "B")
    missing = expected.difference(days)
    # A stock exchange closes on about ten weekdays a year.
    allowed = 0 if weekends else 14 * max((days[-1] - days[0]).days / 365.25, 1)
    steps = days[1:] - days[:-1]
    widest = int(steps.argmax())
    many = len(missing) > allowed or steps[widest] > pd.Timedelta(days=10)
    if many and len(missing) < len(expected) / 2:
        notes.append(
            f"{len(missing):,} {'days' if weekends else 'weekdays'} are missing; the longest hole "
            f"is {_day(days[widest])} to {_day(days[widest + 1])}. Nothing trades on those days."
        )


def load(
    path: str | Path, splits: Mapping[str, float] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Read a price file; return the prices and a list of what was changed or looks odd."""
    path = Path(path)
    notes: list[str] = []
    table = _read_text(path)
    written = [str(name).strip() for name in table.columns]
    header_lines = 1
    if len(table) > 2 and list(table.iloc[:2, 0]) == ["Ticker", "Date"]:
        # yfinance writes three lines of names: the prices, the tickers, and the word Date.
        tickers = table.iloc[0, 1:].unique()
        if len(tickers) > 1:
            raise DataValidationError(
                f"{path.name} holds {len(tickers)} instruments ({', '.join(tickers[:3])}). "
                "A test takes one: download one ticker at a time."
            )
        written[0], header_lines = "Date", 3
        table = table.iloc[2:].reset_index(drop=True)
    _one_instrument(table, written, path.name)
    found: dict[str, int] = {}
    for wanted, spellings in NAMES.items():
        for spelling in spellings:
            places = [i for i, name in enumerate(written) if name.lower().strip("<>") == spelling]
            if places:
                found[wanted] = places[0]
                break
    missing = [name for name in ["Date", *PRICES] if name not in found]
    if missing:
        raise DataValidationError(
            f"{path.name} has no column named {', '.join(missing)}. Its first line reads: "
            f"{', '.join(written)}. That line must name Date, Open, High, Low, and Close; "
            "rename or add what is missing."
        )
    if table.empty:
        raise DataValidationError(f"{path.name} has column names but no rows.")

    text = table.iloc[:, list(found.values())].astype("string")
    text.columns = list(found)
    days = text.pop("Date")
    clock = [
        place
        for place, name in enumerate(written)
        if name.lower().strip("<>") in ("time", "hour") and place != found["Date"]
    ]
    if clock and days.duplicated().any():
        times = table.iloc[:, clock[0]].astype("string").str.strip()
        times = times.str.replace(r"^(\d{2})(\d{2})(\d{2})?$", r"\1:\2", regex=True)
        if times.str.match(r"\d{1,2}:\d{2}").all():
            days = days.str.strip().str.replace(r"^(\d{4})(\d{2})(\d{2})$", r"\1-\2-\3", regex=True)
            days = days + " " + times
    dates = _dates(days, path.name, notes)
    frame = _numbers(text)
    unreadable = dates.isna() | frame[PRICES].isna().any(axis=1)
    if unreadable.all():
        row = table.iloc[0, list(found.values())]
        raise DataValidationError(
            f"No row of {path.name} has a date and four prices. The first row reads: "
            f"{', '.join(map(str, row))}."
        )
    if unreadable.any():
        line = int(np.flatnonzero(unreadable)[0]) + 1 + header_lines
        notes.append(
            f"{_rows(int(unreadable.sum()))} without a readable date or price "
            f"{'was' if unreadable.sum() == 1 else 'were'} left out, first on line {line}."
        )
    frame = frame[~unreadable]
    frame.index = pd.DatetimeIndex(dates[~unreadable].to_numpy(dtype="datetime64[ns]"))
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index(kind="stable")

    double = frame.index.duplicated(keep="last")
    if double.any():
        notes.append(
            f"{_rows(int(double.sum()))} had the same date as a later one, first on "
            f"{_day(frame.index[double][0])}. The last row of each date was kept."
        )
        frame = frame[~double]

    if (free := (frame[PRICES] <= 0).any(axis=1)).any():
        raise DataValidationError(
            f"{_rows(int(free.sum()))} {'has' if free.sum() == 1 else 'have'} a price of zero or "
            f"less, first on {_day(frame.index[free][0])}. Correct or remove "
            f"{'it' if free.sum() == 1 else 'them'}."
        )
    adjusted = frame.pop("Adj Close") if "Adj Close" in frame else None
    if splits is not None:
        for when, times in splits.items():
            if not times > 0:
                raise ValueError(f"The split on {when} must be above 0, got {times}")
            earlier = frame.index < pd.Timestamp(when)
            frame.loc[earlier, PRICES] /= times
            if "Volume" in frame:
                frame.loc[earlier, "Volume"] *= times
        if splits and (left := find_split(frame)):
            notes.append(
                f"With the splits you gave, the price still jumps like a split on {_day(left[0])}. "
                "Check the dates and the ratios."
            )
    elif split := find_split(frame):
        day, ratio = split
        factor = None if adjusted is None else adjusted / frame["Close"]
        whole = factor is not None and factor.notna().all() and (factor > 0).all()
        scaled = frame[PRICES].mul(factor, axis=0) if whole else None
        if scaled is not None and find_split(scaled) is None:
            frame[PRICES] = scaled
            notes.append(
                "The prices were corrected for stock splits and dividends with the column Adj Close."
            )
        else:
            place = frame.index.get_loc(day)
            size = f"{ratio:g}-for-1" if ratio > 1 else f"1-for-{1 / ratio:g}"
            raise SplitQuestion(
                f"The price goes from {frame['Close'].iloc[place - 1]:g} to "
                f"{frame['Open'].iloc[place]:g} on {_day(day)}. That looks like a {size} stock "
                f"split, and a test would read it as a real {'loss' if ratio > 1 else 'gain'}.",
                _day(day),
                ratio,
            )
    broken = (frame["High"] < frame[PRICES].max(axis=1)) | (
        frame["Low"] > frame[PRICES].min(axis=1)
    )
    if broken.any():
        # Rounding by the data seller moves an edge by a hair; anything more is a wrong row.
        edge = frame[PRICES]
        slack = pd.concat(
            [edge.max(axis=1) / frame["High"], frame["Low"] / edge.min(axis=1)], axis=1
        )
        if slack.max(axis=1).max() > 1.001:
            worst = frame.index[int(slack.max(axis=1).to_numpy().argmax())]
            raise DataValidationError(
                f"{_rows(int(broken.sum()))} "
                f"{'has' if broken.sum() == 1 else 'have'} a price above the high or below the low, "
                f"the worst on {_day(worst)}. Correct or remove {'it' if broken.sum() == 1 else 'them'}."
            )
        frame["High"], frame["Low"] = edge.max(axis=1), edge.min(axis=1)
    _describe_holes(frame.index, notes)
    columns = [name for name in [*PRICES, "Volume"] if name in frame]
    if "Volume" in columns and frame["Volume"].isna().all():
        columns.remove("Volume")
    frame = frame[columns]
    frame.attrs["splits_settled"] = True  # Backtest does not ask a second time
    return frame, notes


def read_prices(path: str | Path, splits: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Read a CSV file of prices into the table that ``Backtest`` expects.

    It needs a date and open, high, low, and close, in any letter case and order. Thousands
    separators, currency signs, time zones, doubled days, and empty rows are handled, and a
    warning says what was changed. A jump that looks like a stock split stops with a question,
    because reading it as a loss would make every number wrong.

    :param path: CSV file; commas, semicolons, and tabs all work
    :param splits: Splits to correct, such as ``{"2020-08-31": 4}`` for four new shares for
        each old one; ``{}`` accepts all prices as they are
    :return: Prices with a sorted date index
    """
    frame, notes = load(path, splits)
    for note in notes:
        warnings.warn(note, UserWarning, stacklevel=2)
    return frame
