"""Price files as people really get them: every oddity is handled or named, none is hidden."""

import warnings

import numpy as np
import pandas as pd
import pytest
from test_evidence import market

from simple_backtest import Backtest, BacktestConfig, read_prices
from simple_backtest.__main__ import main
from simple_backtest.prices import SplitQuestion, load
from simple_backtest.utils.validation import DataValidationError, validate_dataframe

HEAD = "Date,Open,High,Low,Close,Volume\n"


def stocks(count=400, start=1_000.0):
    frame = market(count, seed=3)
    frame *= start / 100
    frame.index = pd.bdate_range("2020-01-01", periods=count)
    return frame.round(2)


def write(tmp_path, text, name="prices.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def lines(frame, number="{:,.2f}", date="%Y-%m-%d", sep=",", quote='"'):
    rows = [sep.join(["Date", "Open", "High", "Low", "Close"])]
    for stamp, row in frame.iterrows():
        cells = [stamp.strftime(date), *(quote + number.format(v) + quote for v in row)]
        rows.append(sep.join(cells))
    return "\n".join(rows) + "\n"


def european(value):
    return f"{value:,.2f}".translate(str.maketrans(",.", ".,"))


def same(found, frame):
    pd.testing.assert_frame_equal(found, frame, check_freq=False, check_index_type=False)


def test_thousands_currency_signs_and_european_numbers_read_the_same(tmp_path):
    frame = stocks()
    same(load(write(tmp_path, lines(frame)))[0], frame)
    same(load(write(tmp_path, lines(frame, "${:,.2f}")))[0], frame)

    rows = ["Date;Open;High;Low;Close"]
    rows += [
        ";".join([f"{day:%d.%m.%Y}", *map(european, row)])
        for day, row in zip(frame.index, frame.to_numpy())
    ]
    same(load(write(tmp_path, "\n".join(rows)))[0], frame)

    whole = frame.round(0)
    same(load(write(tmp_path, lines(whole, "{:,.0f}")))[0], whole)


@pytest.mark.parametrize(
    "date", ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y%m%d", "%b %d, %Y", "%Y-%m-%d 00:00:00-05:00"]
)
def test_the_usual_ways_to_write_a_date(tmp_path, date):
    frame = stocks(60)
    text = lines(frame, "{:.2f}", date, sep=";", quote="")
    found, notes = load(write(tmp_path, text))
    same(found, frame)
    assert notes == []


def test_ambiguous_dates_follow_the_order_of_the_file(tmp_path):
    days = pd.date_range("2021-02-01", periods=12, freq="D")  # 01/02 to 12/02, never above 12
    frame = market(12).round(2).set_axis(days)
    found, notes = load(write(tmp_path, lines(frame, "{:.2f}", "%d/%m/%Y")))
    assert list(found.index) == list(days) and notes == []


def test_minute_times_with_a_zone_become_utc_even_when_the_clock_changes(tmp_path):
    times = pd.date_range("2024-11-03 04:00", periods=40, freq="15min", tz="UTC")
    frame = market(40).round(2)
    local = [stamp.isoformat() for stamp in times.tz_convert("America/New_York")]
    frame.index = pd.Index(local, name="Datetime")
    path = tmp_path / "minutes.csv"
    frame.to_csv(path)
    found, notes = load(path)
    assert list(found.index) == list(times.tz_localize(None))
    assert notes == ["The times have a time zone; they were converted to UTC."]


def test_doubled_days_empty_rows_and_missing_days_are_named(tmp_path):
    frame = stocks(300)
    rows = lines(frame, "{:.2f}", quote="").splitlines()
    rows[11:11] = [rows[10].rsplit(",", 1)[0] + "," + rows[10].split(",")[4]]  # day 10 again
    rows[51] = rows[51].split(",")[0] + ",null,null,null,null"
    del rows[100:140]
    found, notes = load(write(tmp_path, "\n".join(rows) + "\n"))
    assert len(found) == 300 - 1 - 40
    assert notes[0].startswith("1 row without a readable date or price was left out, first on line")
    assert "had the same date as a later one, first on 2020-01-14" in notes[1]
    assert "weekdays are missing; the longest hole is" in notes[2]
    with pytest.warns(UserWarning) as said:
        same(read_prices(tmp_path / "prices.csv"), found)
    assert [str(warning.message) for warning in said] == notes


def test_one_long_hole_is_named_and_holidays_are_not(tmp_path):
    frame = stocks(600)
    holidays = frame.drop(frame.index[25::30])
    assert load(write(tmp_path, lines(holidays)))[1] == []
    holed = frame.drop(frame.index[200:212])
    assert (
        "the longest hole is 2020-10-06 to 2020-10-23" in load(write(tmp_path, lines(holed)))[1][0]
    )


def split_market(ratio=4):
    frame = stocks(300)
    frame.iloc[:150] *= ratio
    return frame.round(4)


def test_a_stock_split_is_a_question_not_a_loss(tmp_path):
    frame = split_market()
    path = write(tmp_path, lines(frame, "{:.4f}", quote=""))
    day = f"{frame.index[150]:%Y-%m-%d}"
    with pytest.raises(SplitQuestion, match=rf"4-for-1 stock split(.|\n)*{day}"):
        read_prices(path)
    fixed = read_prices(path, splits={day: 4})
    np.testing.assert_allclose(fixed["Close"], stocks(300)["Close"], rtol=1e-6)
    same(read_prices(path, splits={}), frame)
    assert load(path, {day: 4})[1] == []
    for wrong in ({f"{frame.index[90]:%Y-%m-%d}": 4}, {day: 0.25}):
        assert "still jumps like a split" in load(path, wrong)[1][-1]


def test_the_adjusted_close_answers_the_split_question(tmp_path):
    frame = split_market()
    frame["Adj Close"] = stocks(300)["Close"]
    path = tmp_path / "yahoo.csv"
    frame.to_csv(path, index_label="Date")
    found, notes = load(path)
    np.testing.assert_allclose(found["Close"], stocks(300)["Close"], rtol=1e-6)
    assert "column Adj Close" in notes[0] and list(found) == ["Open", "High", "Low", "Close"]


def test_normal_markets_never_look_like_a_split(tmp_path):
    for seed in range(20):
        path = tmp_path / "wild.csv"
        market(1000, seed=seed).to_csv(path, index_label="Date")
        assert len(load(path)[0]) == 1000


@pytest.mark.parametrize(
    "text, words",
    [
        ("", "is not a table"),
        (
            "Date,Open\n2020-01-01,1\n",
            "no column named High, Low, Close. Its first line reads: Date, Open.",
        ),
        (HEAD, "no rows"),
        (HEAD + "soon,a,b,c,d,e\n", "The first row reads: soon, a, b, c, d, e."),
        (HEAD + "2020-01-01,10,11,9,10,1\n2020-01-02,10,9,8,9,1\n", "the worst on 2020-01-02"),
    ],
)
def test_a_file_that_cannot_work_gets_one_short_reason(tmp_path, text, words):
    with pytest.raises(DataValidationError) as error:
        read_prices(write(tmp_path, text))
    assert words in str(error.value) and len(str(error.value)) < 250


def test_every_message_about_a_table_is_short():
    good = stocks(30)
    bad = [
        [1, 2],
        good.iloc[:0],
        good.rename(columns=str.lower),
        good.astype({"Close": str}),
        good.where(good.index.to_series() != good.index[3]),
        good.reset_index(drop=True),
        good.iloc[::-1],
        pd.concat([good, good.iloc[-1:]]),
        good.assign(High=1.0),
    ]
    for table in bad:
        with pytest.raises(DataValidationError) as error:
            validate_dataframe(table)
        assert len(str(error.value)) < 330 and str(error.value).count("\n") == 0


def test_the_command_line_says_what_it_changed_and_what_to_do(tmp_path, capsys):
    page = ["-o", str(tmp_path / "page.html"), "--window", "50"]
    path = str(write(tmp_path, lines(split_market(), "{:,.4f}")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main([path, *page]) == 1
        said = capsys.readouterr().err
        assert "add --split 2020-07-29=4" in said and "--no-split" in said
        assert main([path, *page, "--split", "2020-07-29=4"]) == 0
        assert main([path, *page, "--no-split"]) == 0
        assert main([str(write(tmp_path, lines(stocks(60)))), *page[:2]]) == 1
        assert "Try a shorter one, such as --window 12." in capsys.readouterr().err
        assert main([str(tmp_path / "nothing.csv")]) == 1
        assert "There is no file" in capsys.readouterr().err


def daily(count=60, start=100.0):
    days = pd.bdate_range("2021-01-01", periods=count)
    return [
        (day, start + step, start + step + 2, start - 1, start + step + 1)
        for step, day in enumerate(days)
    ]


def test_two_instruments_in_one_file_stop_instead_of_mixing(tmp_path):
    file = tmp_path / "two.csv"
    rows = [
        f"{d:%Y-%m-%d},{name},{o},{h},{low},{c}" for name in "AB" for d, o, h, low, c in daily()
    ]
    file.write_text("date,symbol,open,high,low,close\n" + "\n".join(rows))
    with pytest.raises(DataValidationError, match="holds 2 instruments .A, B.*rows of one symbol"):
        read_prices(file)
    file.write_text("date,symbol,open,high,low,close\n" + "\n".join(rows[:60]))
    assert len(read_prices(file)) == 60


def test_a_yfinance_file_with_three_header_lines_is_read(tmp_path):
    file = tmp_path / "yf.csv"
    head = "Price,Close,High,Low,Open\nTicker,AAPL,AAPL,AAPL,{}\nDate,,,,\n"
    rows = "\n".join(f"{d:%Y-%m-%d},{c},{h},{low},{o}" for d, o, h, low, c in daily())
    file.write_text(head.format("AAPL") + rows)
    prices = read_prices(file)
    assert len(prices) == 60 and prices["Open"].iloc[1] == 101 and prices["Close"].iloc[1] == 102
    file.write_text(head.format("MSFT") + rows)
    with pytest.raises(DataValidationError, match="2 instruments"):
        read_prices(file)


def test_a_separate_time_column_is_part_of_the_date(tmp_path):
    file = tmp_path / "minutes.csv"
    file.write_text(
        "<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>\n"
        "20240102,09:30:00,10,11,9,10\n20240102,09:31:00,10,12,9,11\n20240103,09:30:00,11,12,9,12\n"
    )
    assert [f"{t:%d %H:%M}" for t in read_prices(file).index] == [
        "02 09:30",
        "02 09:31",
        "03 09:30",
    ]


def test_a_free_share_and_a_foreign_encoding_are_explained(tmp_path):
    file = tmp_path / "odd.csv"
    file.write_text("Date,Open,High,Low,Close\n2024-01-01,1,1,1,1\n2024-01-02,0,1,0,1\n")
    with pytest.raises(
        DataValidationError, match="1 row has a price of zero or less, first on 2024-01-02"
    ):
        read_prices(file)
    file.write_bytes("Día,Open,High,Low,Close\n2024-01-01,1,1,1,1\n".encode("cp1252"))
    with pytest.raises(DataValidationError, match="Día.*must name Date"):
        read_prices(file)
    file.write_bytes(b"PK\x03\x04\x00\x00")
    with pytest.raises(DataValidationError, match="Save As, then CSV"):
        read_prices(file)


def test_a_split_in_a_table_is_said_once_and_answered_once(tmp_path):
    prices = pd.DataFrame(
        [row[1:] for row in daily()], columns=["Open", "High", "Low", "Close"], dtype=float
    ).set_axis(pd.bdate_range("2021-01-01", periods=60))
    prices.iloc[30:] /= 1.5
    config = BacktestConfig(lookback_period=5)
    with pytest.warns(UserWarning, match="1.5-for-1 stock split"):
        Backtest(prices, config)
    file = tmp_path / "split.csv"
    prices.to_csv(file, index_label="Date")
    with pytest.raises(SplitQuestion, match="1.5-for-1"):
        read_prices(file)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Backtest(read_prices(file, splits={}), config)
