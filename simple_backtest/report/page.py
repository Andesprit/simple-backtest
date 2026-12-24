"""Write the report: one HTML file that opens anywhere, with nothing to download."""

import json
from base64 import b64encode
from collections.abc import Sequence
from functools import lru_cache
from html import escape
from importlib.resources import files
from typing import Any

import numpy as np
import pandas as pd

from simple_backtest.core.results import StrategyResult
from simple_backtest.metrics.definitions import EXIT_SIGNALS
from simple_backtest.metrics.overfitting import expected_best
from simple_backtest.report import charts
from simple_backtest.report.evidence import (
    Check,
    Ledger,
    LuckTest,
    adverse_fraction,
    build_ledger,
    fill_prices,
    luck_test,
    percent,
    position_weights,
    ratio,
    refused_orders,
    run_checks,
    verdict,
    versions_tried,
)
from simple_backtest.report.needs import Needs, find_needs

MAX_TRADES = 500
MARKS = {
    # Pen strokes: a tick, a question mark, a cross, and a dash.
    "pass": ("Passed", '<path d="M4 15.5c2 1.6 3.6 3.8 4.8 6.2C12 14 16.5 8 24 3.5"/>'),
    "doubt": (
        "In doubt",
        '<path d="M8 8.5c.6-3.4 3.4-5 6.4-4.7 3.4.3 5.5 2.8 4.9 5.7-.7 3.3-5 3.8-5.3 8.2"/>'
        '<path d="M13.7 23.2l.2.3"/>',
    ),
    "fail": (
        "Failed",
        '<path d="M5 5c5 5.2 10.5 11.5 17 18"/><path d="M22.5 4.5C16.5 10 10.5 16 5 23.5"/>',
    ),
    "open": ("Not known", '<path d="M5 14.5c5.5-1 11-1.2 17-.6"/>'),
}


def money(value: float, currency: str, cents: bool = False) -> str:
    """Format money with a real minus sign."""
    text = f"{abs(value):,.2f}" if cents or abs(value) < 100 else f"{abs(value):,.0f}"
    return f"{'−' if value < 0 else ''}{currency}{text}"


def short_money(value: float, currency: str) -> str:
    """Format an axis label: 20k, 1.5M."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= size:
            return f"{'−' if value < 0 else ''}{currency}{abs(value) / size:g}{unit}"
    return f"{'−' if value < 0 else ''}{currency}{abs(value):g}"


def day(stamp: pd.Timestamp) -> str:
    """Format a date for reading; add the clock only when it matters."""
    text = f"{stamp.day} {stamp:%b %Y}"
    return text if stamp == stamp.normalize() else f"{text} {stamp:%H:%M}"


def mark(kind: str) -> str:
    """Draw one pen mark."""
    word, strokes = MARKS[kind]
    return f'<svg class="mark" viewBox="0 0 28 28" role="img" aria-label="{word}">{strokes}</svg>'


@lru_cache(maxsize=1)
def _style() -> str:
    folder = files("simple_backtest.report") / "assets"
    fonts = "".join(
        f'@font-face{{font-family:"{name}";font-weight:{weights};font-display:block;'
        f"src:url(data:font/woff2;base64,"
        f'{b64encode((folder / source).read_bytes()).decode()}) format("woff2")}}'
        for name, weights, source in (
            ("JetBrains Mono", "400 800", "jetbrains-mono-latin.woff2"),
            ("Familjen Grotesk", "400 700", "familjen-grotesk-latin.woff2"),
        )
    )
    return fonts + (folder / "report.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _script() -> str:
    folder = files("simple_backtest.report") / "assets"
    return (folder / "report.js").read_text(encoding="utf-8")


def _falls(values: pd.Series) -> pd.Series:
    return values / values.cummax() - 1


def _account(result: StrategyResult, hold: StrategyResult, currency: str) -> str:
    """Draw the account against holding, with the falls below on the same days."""
    mine, other = result.portfolio_values, hold.portfolio_values
    index, xs = mine.index, charts.positions(mine.index)
    a, b = mine.to_numpy(dtype=float), other.to_numpy(dtype=float)
    low, high = min(a.min(), b.min()), max(a.max(), b.max())
    log = low > 0 and high / low > 6
    room = (high / low) ** 0.04 if log else (high - low) * 0.05
    scale = (
        charts.Scale(low / room, high * room, log=True)
        if log
        else charts.Scale(low - room, high + room)
    )
    rows = np.union1d(charts.thin(a), charts.thin(b))
    lines = (
        f'<path class="line-hold" d="{charts.path(xs[rows], scale(b[rows]))}"/>'
        f'<path class="line-mine" d="{charts.path(xs[rows], scale(a[rows]))}"/>'
    )
    fall_a, fall_b = _falls(mine).to_numpy(), _falls(other).to_numpy()
    worst = int(fall_a.argmin())
    note = ""
    if fall_a[worst] < -0.02:
        side = " left" if xs[worst] > 0.5 else ""
        note = (
            f'<div class="pen-note{side}" style="left:{xs[worst]:.2%};'
            f'bottom:{float(scale(a[worst])):.2%}">'
            '<svg viewBox="0 0 60 44" aria-hidden="true"><path d="M31 4C14 3 4 11 4 22c0 11 11 18 '
            '27 18 15 0 25-8 25-19C56 9 44 2 24 6"/></svg>'
            f"<span>{percent(fall_a[worst] * 100, 0)} from its peak</span></div>"
        )
    cursor = '<i class="cursor" hidden></i>'
    top = charts.frame(
        lines,
        label=f"Account value of {result.name} and of buying and holding over time",
        rows=charts.scale_rows(scale, lambda v: short_money(v, currency)),
        overlay=note + cursor,
        kind="tall",
    )
    deepest = min(fall_a.min(), fall_b.min(), -0.01)
    depth = charts.Scale(deepest * 1.05, 0)
    down = np.union1d(charts.thin(fall_a), charts.thin(fall_b))
    area = charts.path(xs[down], depth(fall_a[down]))
    falls = charts.frame(
        f'<path class="area-mine" d="{area}L{charts.WIDTH} 0L0 0Z"/>'
        f'<path class="line-hold" d="{charts.path(xs[down], depth(fall_b[down]))}"/>'
        f'<path class="line-mine thin" d="{area}"/>',
        label="How far each account was below its highest value so far",
        rows=[(float(depth(t)), percent(t * 100, 0)) for t in depth.ticks(3)],
        columns=charts.time_ticks(index),
        overlay=cursor,
        kind="short",
    )
    data: dict[str, list] = {
        "x": [round(float(x), 5) for x in xs[rows]],
        "day": [day(index[r]) for r in rows],
        "mine": [money(a[r], currency) for r in rows],
        "hold": [money(b[r], currency) for r in rows],
        "fall": [percent(fall_a[r] * 100) for r in rows],
    }
    last = len(rows) - 1
    scale_note = " Equal steps up are equal percentages." if log else ""
    return f"""
<section class="wide" id="account">
<h2>What happened to the money</h2>
<div class="explore" tabindex="0" role="group" aria-label="Account chart. Use the left and right arrow keys to read a day.">
<p class="readout" aria-live="off"><b data-read="day">{data["day"][last]}</b>
<span class="key-mine">{escape(result.name)} <b data-read="mine">{data["mine"][last]}</b></span>
<span class="key-hold">Holding <b data-read="hold">{data["hold"][last]}</b></span>
<span>Below its peak <b data-read="fall">{data["fall"][last]}</b></span></p>
{top}
<p class="chart-title">Distance below the highest value so far</p>
{falls}
<script type="application/json" class="series">{json.dumps(data, separators=(",", ":"))}</script>
</div>
<p class="caption">Both accounts start with the same money and pay the same fees and slippage.{scale_note}</p>
</section>"""


def _luck(test: LuckTest, yearly: bool) -> str:
    """Draw where the real result sits among the same trades on other days."""
    growth, rate = ("Yearly growth", " a year") if yearly else ("Growth", "")
    low = min(float(np.percentile(test.others, 0.5)), test.actual)
    high = max(float(np.percentile(test.others, 99.5)), test.actual)
    room = (high - low) * 0.04 or 1
    edges = np.linspace(low - room, high + room, 49)
    counts, _ = np.histogram(np.clip(test.others, edges[0], edges[-1]), edges)
    tallest, shapes = counts.max(), {"bar": "", "bar-better": ""}
    width = charts.WIDTH / len(counts)
    for i, count in enumerate(counts):
        if count:
            kind = "bar-better" if edges[i] >= test.actual else "bar"
            top = charts.HEIGHT * (1 - 0.86 * count / tallest)
            shapes[kind] += (
                f"M{i * width + 1:.1f} {charts.HEIGHT}V{top:.1f}H{(i + 1) * width - 1:.1f}"
                f"V{charts.HEIGHT}Z"
            )
    scale = charts.Scale(edges[0], edges[-1])
    at = float(scale(test.actual))
    side = " left" if at > 0.5 else ""
    drawing = "".join(f'<path class="{kind}" d="{shape}"/>' for kind, shape in shapes.items())
    ticks = [(float(scale(t)), percent(t, 0)) for t in scale.ticks(6)]
    chart = charts.frame(
        drawing,
        label=(
            f"{growth} of {len(test.others)} versions with other starting days. "
            f"{test.as_good} did as well as the real one or better."
        ),
        columns=[(x, text) for x, text in ticks if x < 0.97],
        overlay=(
            f'<div class="pen-line{side}" style="left:{at:.2%}">'
            f"<span>This strategy, {percent(test.actual, 0)}{rate}</span></div>"
        ),
        kind="medium no-side",
    )
    return f"""
<section id="luck">
<h2>The same trades on other days</h2>
<p>If the timing is skill, moving it should hurt. We kept every holding period and its order, and
started the sequence on {len(test.others):,} other days of the same history.
<b>{test.as_good:,}</b> of them grew as much or more.</p>
{chart}
<p class="caption">{growth} before costs, which are the same for every version.</p>
</section>"""


def _needs(needs: Needs) -> str:
    """Show how far along every missing piece is, each on its way to the same line."""
    rows = "".join(
        f"<li><h3>{escape(row.label)}</h3><p><b>{escape(row.have)}</b>"
        f"<span>needs {escape(row.need)}</span></p>"
        f'<div class="track" aria-hidden="true"><i style="width:{min(max(row.reach, 0), 1):.1%}"></i>'
        "</div></li>"
        for row in needs.rows
    )
    picture = f'<ul class="needs">{rows}</ul>' if rows else ""
    note = (
        '<p class="caption">The red line marks enough. Computed from this result, as if the coming years '
        "paid the same. If it was luck, they will not.</p>"
        if rows
        else ""
    )
    return f"""
<section id="needs">
<h2>What would have to be true?</h2>
<p class="lead">{escape(needs.sentence)}</p>
{picture}{note}
</section>"""


def _search(search: pd.DataFrame, facts: dict[str, Any], strategy: Any) -> str:
    """Draw every version that was tried and circle the chosen one."""
    objective, space = facts["objective"], facts["parameter_space"]
    varied = [name for name, values in space.items() if len(values) > 1 and name in search]
    if not len(search) or objective not in search or not varied:
        return ""
    chosen = search
    for name in varied:
        value = getattr(strategy, name, None)
        chosen = chosen[chosen[name] == value] if value is not None else chosen
    pick = (chosen if len(chosen) else search).iloc[0]
    label = objective.replace("_", " ").replace("sharpe", "Sharpe").replace("sortino", "Sortino")
    scores = search[objective]
    legend = (
        f"Best {ratio(scores.max())}, middle {ratio(scores.median())}, worst {ratio(scores.min())}."
    )
    circle = (
        '<svg class="pen-ring" viewBox="0 0 44 44" aria-hidden="true" style="left:{x:.2%};'
        'bottom:{y:.2%}"><path class="halo" d="M23 5C11 4 4 12 5 23c1 10 9 17 19 16 10-1 16-9 15-18C38 10 28 3 15 7"/>'
        '<path d="M23 5C11 4 4 12 5 23c1 10 9 17 19 16 10-1 16-9 15-18C38 10 28 3 15 7"/></svg>'
    )
    numeric = [n for n in varied if pd.api.types.is_numeric_dtype(search[n])]
    if len(numeric) >= 2:
        across, up = numeric[:2]
        grid = search.pivot_table(index=up, columns=across, values=objective, aggfunc="max")
        values = grid.to_numpy(dtype=float)
        finite = np.sort(values[np.isfinite(values)])
        shade = np.searchsorted(finite, values) / max(len(finite) - 1, 1)
        high, wide = values.shape
        cells = {level: "" for level in range(8)}
        w, h = charts.WIDTH / wide, charts.HEIGHT / high
        for r in range(high):
            for c in range(wide):
                if np.isfinite(values[r, c]):
                    cells[min(int(shade[r, c] * 8), 7)] += (
                        f"M{c * w:.1f} {(high - 1 - r) * h:.1f}h{w + 0.3:.2f}v{h + 0.3:.2f}h-{w + 0.3:.2f}Z"
                    )
        drawing = "".join(
            f'<path class="heat heat-{level}" d="{shape}"/>'
            for level, shape in cells.items()
            if shape
        )
        x = (list(grid.columns).index(pick[across]) + 0.5) / wide
        y = (list(grid.index).index(pick[up]) + 0.5) / high
        every = max(1, ceil_div(wide, 8)), max(1, ceil_div(high, 6))
        picture = charts.frame(
            drawing,
            label=f"{label} for every pair of {across} and {up}. The chosen pair is circled.",
            rows=[((r + 0.5) / high, f"{grid.index[r]:g}") for r in range(0, high, every[1])],
            columns=[((c + 0.5) / wide, f"{grid.columns[c]:g}") for c in range(0, wide, every[0])],
            overlay=circle.format(x=x, y=y),
            kind="medium heatmap",
        )
        extra = "" if len(varied) == 2 else " Other settings: the best value of each pair is shown."
        caption = (
            f"Across: {escape(across)}. Up: {escape(up)}. Darker is a better {label}. "
            f"A dark area is a good sign; one dark square alone is not. {legend}{extra}"
        )
    else:
        ordered = np.sort(search[objective].replace([np.inf, -np.inf], np.nan).dropna().to_numpy())
        scale = charts.Scale(float(ordered.min()), float(ordered.max()))
        xs = np.linspace(0, 1, len(ordered))
        place = int(np.searchsorted(ordered, min(pick[objective], ordered[-1])))
        picture = charts.frame(
            f'<path class="line-mine" d="{charts.path(xs, scale(ordered))}"/>',
            label=f"{label} of all versions, from worst to best. The chosen one is circled.",
            rows=charts.scale_rows(scale, lambda v: f"{v:g}"),
            overlay=circle.format(x=xs[place], y=float(scale(ordered[place]))),
            kind="medium",
        )
        caption = f"The {label} of every version, from worst to best. {legend}"
    names = ", ".join(f"{escape(n)} {_plain(pick[n])}" for n in varied)
    return f"""
<section id="tuning">
<h2>Every version that was tried</h2>
<p>{versions_tried(facts):,} versions were tested. The circled one was chosen: {names}.</p>
{picture}
<p class="caption">{caption}</p>
</section>"""


def _plain(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float, np.number)) else escape(str(value))


def ceil_div(a: int, b: int) -> int:
    """Divide and round up."""
    return -(-a // b)


def _ledger(mine: Ledger, hold: Ledger, currency: str, open_units: float) -> str:
    """List every cause of the final value, like a bill that adds up."""
    lines = [
        ("Started with", mine.start, hold.start, ""),
        ("Price moves while invested", mine.market, hold.market, "+"),
        ("Trading fees", -mine.commission, -hold.commission, "+"),
        ("Spread and slippage", -mine.slippage, -hold.slippage, "+"),
        ("Fees to borrow for shorts", -mine.borrow_fees, -hold.borrow_fees, "+"),
        ("Interest on idle cash", mine.interest, hold.interest, "+"),
    ]
    always = 4
    body = "".join(
        f'<tr><th scope="row">{name}</th>'
        + "".join(
            f"<td>{'+' if sign and round(value, 2) > 0 else ''}{money(value, currency, True)}</td>"
            for value in (a, b)
        )
        + "</tr>"
        for row, (name, a, b, sign) in enumerate(lines)
        if row < always or abs(a) >= 0.005 or abs(b) >= 0.005
    )
    exact = max(abs(mine.gap), abs(hold.gap)) < max(0.005, 1e-9 * abs(mine.end))
    proof = (
        "Counted again from the trade list alone. It matches the account to the cent."
        if exact
        else f"The rows miss the account by {money(mine.gap, currency, True)}. Please report this."
    )
    still = (
        " The last position was still open and is valued at the final close." if open_units else ""
    )
    return f"""
<section id="ledger" class="marked">{mark("pass" if exact else "fail")}
<h2>Where the money went</h2>
<div class="scroll"><table class="ledger">
<thead><tr><td></td><th scope="col">Strategy</th><th scope="col">Holding</th></tr></thead>
<tbody>{body}</tbody>
<tfoot><tr><th scope="row">Ended with</th><td>{money(mine.end, currency, True)}</td><td>{money(hold.end, currency, True)}</td></tr></tfoot>
</table></div>
<p class="caption">{proof}{still}</p>
</section>"""


def _tone(value: float, strongest: float) -> str:
    if not np.isfinite(value) or strongest <= 0:
        return ""
    level = min(int(abs(value) / strongest * 4) + 1, 4) if abs(value) >= 0.5 else 0
    return f"{'down' if value < 0 else 'up'}-{level}" if level else ""


def _calendar(result: StrategyResult, hold: StrategyResult) -> str:
    """Show every month, with the year beside holding."""

    def changes(values: pd.Series, rule: str) -> pd.Series:
        ends = values.groupby(values.index.tz_localize(None).to_period(rule)).last()
        return (ends / ends.shift(1).fillna(values.iloc[0]) - 1) * 100

    mine, other = result.portfolio_values, hold.portfolio_values
    if (mine <= 0).any():
        return ""
    months, years, holding = changes(mine, "M"), changes(mine, "Y"), changes(other, "Y")
    if len(months) < 2:
        return ""
    strongest = float(np.percentile(np.abs(months), 95))
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = []
    for year in years.index:
        cells = []
        for month, name in enumerate(names, 1):
            value = months.get(pd.Period(year=year.year, month=month, freq="M"))
            tone = "" if value is None else _tone(value, strongest)
            number = "" if value is None else percent(value, 0).replace("%", "")
            cells.append(f'<td role="cell" class="{tone}" data-name="{name}">{number}</td>')
        rows.append(
            f'<tr role="row"><th role="rowheader" scope="row">{year.year}</th>'
            f'<td role="cell" class="total" data-name="Strategy">{percent(years[year], 0, True)}</td>'
            f'<td role="cell" class="other" data-name="Holding">{percent(holding[year], 0, True)}</td>'
            f"{''.join(cells)}</tr>"
        )
    # Phones lay the table out as blocks, which would drop its meaning without the roles.
    heads = "".join(
        f'<th role="columnheader" scope="col">{n}</th>'
        for n in ("Year", "Strategy", "Holding", *names)
    )
    won = int((years > holding + 1e-9).sum())
    return f"""
<section class="wide" id="years">
<h2>Year by year</h2>
<table class="calendar" role="table" aria-label="Results by year and month">
<thead role="rowgroup"><tr role="row">{heads}</tr></thead>
<tbody role="rowgroup">{"".join(rows)}</tbody></table>
<p class="caption">Gains and losses in percent. It beat holding in {won} of {len(years)} calendar {"year" if len(years) == 1 else "years"}.</p>
</section>"""


def _others(result: StrategyResult, others: Sequence[StrategyResult], currency: str) -> str:
    """List every strategy of the run, so the ones not shown are not hidden."""
    ranked = sorted([result, *others], key=lambda r: r.metrics["sharpe_ratio"], reverse=True)
    chosen = ' class="chosen"'
    rows = "".join(
        f"<tr{chosen if r is result else ''}><td>{escape(r.name)}{' (this page)' if r is result else ''}</td>"
        f"<td>{money(r.metrics['final_value'], currency)}</td>"
        f"<td>{percent(-r.metrics['max_drawdown'])}</td><td>{ratio(r.metrics['sharpe_ratio'])}</td>"
        f"<td>{r.metrics['total_trades']:,}</td></tr>"
        for r in ranked
    )
    return f"""
<section class="wide" id="others">
<h2>The other strategies in this run</h2>
<div class="scroll" tabindex="0" role="region" aria-label="All strategies in this run"><table class="plain">
<thead><tr><th scope="col">Strategy</th><th scope="col">Ended with</th><th scope="col">Worst fall</th><th scope="col">Sharpe ratio</th><th scope="col">Buys and sells</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</section>"""


def _length(time: pd.Timedelta) -> str:
    """Say how long something lasted, in the largest unit that fits."""
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        count = int(time.total_seconds() // size)
        if count:
            return f"{count:,} {unit}{'' if count == 1 else 's'}"
    return "under a minute"


def _worst(result: StrategyResult, hold: StrategyResult) -> str:
    """List the deepest falls, how long they lasted, and what holding did meanwhile."""
    values = result.portfolio_values
    falls, other = _falls(values).to_numpy(), hold.portfolio_values.to_numpy(dtype=float)
    under = falls < 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], under.astype(int), [0]])))
    spells = sorted(
        ((first, last) for first, last in zip(edges[::2], edges[1::2])),
        key=lambda s: falls[s[0] : s[1]].min(),
    )[:5]
    if not spells:
        return ""
    rows = []
    for first, last in spells:
        low = first + int(falls[first:last].argmin())
        recovered = last < len(values)
        end = last if recovered else len(values) - 1
        length = values.index[end] - values.index[first - 1]
        rows.append(
            f"<tr><td>{percent(falls[low] * 100)}</td><td>{day(values.index[first - 1])}</td>"
            f"<td>{day(values.index[low])}</td>"
            f"<td>{day(values.index[end]) if recovered else 'Not yet'}</td>"
            f"<td>{_length(length)}</td>"
            f"<td>{percent((other[low] / other[first - 1] - 1) * 100, 1, True)}</td></tr>"
        )
    return f"""
<section class="wide" id="falls">
<h2>The worst falls</h2>
<p>Could you have kept going? This is what it felt like.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Deepest falls"><table class="plain">
<thead><tr><th scope="col">Fall</th><th scope="col">From</th><th scope="col">Lowest on</th><th scope="col">Recovered</th><th scope="col">Lasted</th><th scope="col">Holding, same fall</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
</section>"""


def _trades(result: StrategyResult, backtest: Any, currency: str) -> str:
    """Draw when money was invested, and list every closed trade."""
    index = result.portfolio_values.index
    closes = backtest.data["Close"].loc[index[0] : index[-1]].to_numpy(dtype=float)
    xs, weights = charts.positions(index), position_weights(result)
    log = closes.min() > 0 and closes.max() / closes.min() > 6
    room = (closes.max() / closes.min()) ** 0.04 if log else np.ptp(closes) * 0.05
    scale = (
        charts.Scale(closes.min() / room, closes.max() * room, log=True)
        if log
        else charts.Scale(closes.min() - room, closes.max() + room)
    )
    rows = charts.thin(closes)
    starts = xs[1:]
    drawing = (
        charts.bands(weights > 0, starts, "band-long")
        + charts.bands(weights < 0, starts, "band-short")
        + f'<path class="line-mine thin" d="{charts.path(xs[rows], scale(closes[rows]))}"/>'
    )
    chart = charts.frame(
        drawing,
        label="Price over time, shaded while the strategy was invested",
        rows=charts.scale_rows(scale, lambda v: short_money(v, "")),
        columns=charts.time_ticks(index),
        kind="medium",
    )
    opened = {t["order_id"]: t["timestamp"] for t in result.trade_history if t["pnl"] is None}
    exits = [t for t in result.trade_history if t["signal"] in EXIT_SIGNALS]
    lines = []
    for trade in exits[:MAX_TRADES]:
        lots = trade["fills"]
        entry = sum(f["shares"] * f["entry_price"] for f in lots) / trade["shares"]
        why = (
            "Stop"
            if trade.get("stopped_out")
            else "End of test"
            if trade.get("forced_liquidation")
            else "Signal"
        )
        lines.append(
            f"<tr><td>{day(opened[lots[0]['order_id']])}</td><td>{day(trade['timestamp'])}</td>"
            f"<td>{'Long' if trade['signal'] == 'sell' else 'Short'}</td>"
            f"<td>{trade['shares']:,.4g}</td><td>{entry:,.6g}</td><td>{trade['price']:,.6g}</td>"
            f"<td>{money(trade['pnl'], currency, True)}</td><td>{why}</td></tr>"
        )
    listing = ""
    if lines:
        shown = f"The first {MAX_TRADES} of {len(exits):,}" if len(exits) > MAX_TRADES else "All"
        listing = f"""
<details><summary>{shown} closed trades{"" if len(exits) > MAX_TRADES else f" ({len(exits):,})"}</summary>
<div class="scroll" tabindex="0" role="region" aria-label="Closed trades"><table class="plain">
<thead><tr><th scope="col">Opened</th><th scope="col">Closed</th><th scope="col">Side</th><th scope="col">Units</th><th scope="col">In at</th><th scope="col">Out at</th><th scope="col">Result</th><th scope="col">Why</th></tr></thead>
<tbody>{"".join(lines)}</tbody></table></div></details>"""
    shorts = " Red shading is a short position." if (weights < 0).any() else ""
    refused = f" {escape(refused_orders(result))}" if refused_orders(result) else ""
    return f"""
<section class="wide" id="trades">
<h2>When it was invested</h2>
{chart}
<p class="caption">The price, shaded while money was invested.{shorts}{refused}</p>
{listing}
</section>"""


def _method(result: StrategyResult, backtest: Any) -> str:
    """State every assumption behind the numbers."""
    config, facts = backtest.config, result.metadata
    when = {
        "open": "the open of the next bar",
        "close": "the close of the next bar",
        "custom": "a price you defined, on the next bar",
    }.get(config.execution_price, "the typical price of the next bar")
    fee = {
        "percentage": lambda: f"{config.commission_value * 100:g}% of every trade",
        "flat": lambda: f"{config.commission_value:g} for every trade",
        "tiered": lambda: "Tiered by trade size",
        "custom": lambda: "Your own function",
    }[config.commission_type]()
    parameters = ", ".join(
        f"{escape(str(k))} {_plain(v) if not isinstance(v, dict) else 'not captured'}"
        for k, v in facts.get("strategy", {}).get("parameters", {}).items()
        if k != "name" and v is not None
    )
    cash_rate = config.cash_rate

    def yearly(rate: float) -> str:
        return f"{rate * 100:g}% a year" if rate else "0%"

    lines = [
        ("Settings", parameters or "Not recorded"),
        ("Trades happen at", when),
        ("Fee", fee),
        (
            "Spread and slippage",
            f"{adverse_fraction(config) * 100:g}% against you on every trade",
        ),
        (
            "Interest on idle cash",
            f"The {escape(cash_rate)} column" if isinstance(cash_rate, str) else yearly(cash_rate),
        ),
        ("Fee to borrow for shorts", yearly(config.short_borrow_rate)),
        ("Risk-free rate", yearly(config.risk_free_rate)),
        (
            "Data",
            f"{facts['data']['rows']:,} bars, fingerprint {facts['data']['fingerprint'][:12]}",
        ),
        (
            "Made with",
            f"simple-backtest {facts['package_version']}, Python {facts['python_version']}",
        ),
    ]
    body = "".join(f"<div><dt>{name}</dt><dd>{text}</dd></div>" for name, text in lines)
    return f"""
<section id="method">
<h2>How this was tested</h2>
<dl>{body}</dl>
<p class="caption">Not included: taxes, dividends and splits unless the prices already carry them,
margin calls, and the effect of your own orders on the market.</p>
</section>"""


def build_page(
    result: StrategyResult,
    hold: StrategyResult,
    backtest: Any,
    strategy: Any,
    *,
    search: pd.DataFrame | None = None,
    picked_from: int = 1,
    others: Sequence[StrategyResult] = (),
    title: str | None = None,
    subject: str | None = None,
    currency: str = "$",
) -> tuple[str, str, list[Check], str | None]:
    """Return the page, its verdict, the checks behind it, and what a pass would take."""
    index = result.portfolio_values.index
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 86400)
    # A few months stretched into a yearly rate would promise too much.
    yearly = years >= 1
    span = f"{years:.1f} years" if yearly else f"{max(1, round(years * 365.25))} days"
    last = float(backtest._ohlc[3][backtest._end_idx])
    facts = None if search is None else search.attrs.get("search")
    if search is not None and facts:
        spread = (facts.get("overfitting") or {}).get("timing_spread")
        head_start = (1.0 if spread is None else spread) * expected_best(versions_tried(facts))
    else:
        head_start = expected_best(picked_from)
    luck = luck_test(position_weights(result), fill_prices(backtest), max(years, 1), head_start)
    checks = run_checks(result, hold, backtest, strategy, luck, facts, picked_from)
    headline, reason = verdict(result, checks)
    needs = (
        find_needs(result, hold, backtest, checks, luck, facts, picked_from, years)
        if headline == "Not proven."
        else None
    )
    name = title or result.name
    mine, other = result.metrics, hold.metrics
    first_day, last_day = index[1], index[-1]
    where = f" on {escape(subject)}" if subject else ""
    capital = backtest.config.initial_capital

    def row(label: str, key: str, text: Any) -> str:
        return f'<tr><th scope="row">{label}</th><td>{text(mine[key])}</td><td>{text(other[key])}</td></tr>'

    glance = (
        (
            row("Growth a year", "cagr", percent)
            if yearly
            else row("Growth", "total_return", percent)
        )
        + row("Worst fall", "max_drawdown", lambda v: percent(-v))
        + row("Sharpe ratio", "sharpe_ratio", ratio)
        + row("Time invested", "exposure_time", lambda v: percent(v, 0))
        + row("Buys and sells", "total_trades", lambda v: f"{v:,}")
    )
    questions = "".join(
        f'<li class="marked">{mark(c.mark)}<h3>{escape(c.question)}</h3><p>{escape(c.answer)}</p></li>'
        for c in checks
    )
    open_units = result.trade_history[-1]["total_shares"] if result.trade_history else 0
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="simple-backtest {backtest.metadata["package_version"]}">
<title>{escape(name)}: {headline.rstrip(".")}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M5 18c3 2 5 5 6 8C15 16 20 9 28 4' fill='none' stroke='%23a93220' stroke-width='4' stroke-linecap='round'/%3E%3C/svg%3E">
<style>{_style()}</style></head>
<body><main class="sheet">
<header>
<p class="slip"><b>{escape(name)}</b><span>{day(first_day)} to {day(last_day)}</span></p>
<div class="opening">
<div class="opening-words">
<h1>{headline}<svg class="stroke" viewBox="0 0 600 18" preserveAspectRatio="none" aria-hidden="true"><path d="M3 11C90 5 210 4 330 7c95 2 190 3 267-2"/></svg></h1>
<p class="lede">{money(capital, currency)}{where} became <b>{money(mine["final_value"], currency)}</b>
in {span}. Buying once and holding made it <b>{money(other["final_value"], currency)}</b>.</p>
<p class="reason">{reason} This is a test on past prices, not advice.</p>
</div>
<table class="glance"><thead><tr><td></td><th scope="col">Strategy</th><th scope="col">Holding</th></tr></thead><tbody>{glance}</tbody></table>
</div>
</header>
{_account(result, hold, currency)}
<section id="questions"><h2>Before you believe it</h2><ol class="questions">{questions}</ol></section>{_needs(needs) if needs else ""}
<div class="pair">{_luck(luck, yearly) if luck else ""}{_search(search, facts, strategy) if search is not None and facts else ""}</div>
{_others(result, others, currency) if others else ""}
{_ledger(build_ledger(result, backtest.config, last), build_ledger(hold, backtest.config, last), currency, open_units)}
{_calendar(result, hold)}
{_worst(result, hold)}
{_trades(result, backtest, currency)}
{_method(result, backtest)}
<footer><p>A simulation on past prices. It is not advice, and it does not promise any future result.</p></footer>
</main><script>{_script()}</script></body></html>
"""
    return page, headline, checks, needs.sentence if needs else None
