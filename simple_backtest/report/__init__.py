"""One page that tells what a backtest found and how far to trust it."""

import webbrowser
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from simple_backtest.core.results import StrategyResult
from simple_backtest.report.evidence import Check, Ledger, LuckTest

__all__ = ["Check", "Ledger", "LuckTest", "Report", "build_report"]


class Report:
    """A finished report page. Notebooks show it inline.

    Attributes:
        html: The whole page
        verdict: The headline, such as "Not proven."
        checks: The questions asked and their answers
        needs: What it would take to pass, in one sentence, when the verdict is "Not proven."
        path: Where the page was written, if it was
    """

    def __init__(self, html: str, verdict: str, checks: list[Check], needs: str | None = None):
        self.html = html
        self.verdict = verdict
        self.checks = checks
        self.needs = needs
        self.path: Path | None = None

    def save(self, path: str | Path) -> "Report":
        """Write the page to one HTML file."""
        self.path = Path(path)
        self.path.write_text(self.html, encoding="utf-8")
        return self

    def open(self) -> "Report":
        """Open the saved page in the browser."""
        if self.path is None:
            raise ValueError("Save the report first: report.save('report.html').open()")
        webbrowser.open(self.path.resolve().as_uri())
        return self

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{escape(self.html)}" title="Backtest report" '
            'style="width:100%;height:80vh;border:1px solid #ccc"></iframe>'
        )

    def __repr__(self) -> str:
        marks = [check.mark for check in self.checks]
        where = f", path='{self.path}'" if self.path else ""
        return (
            f"Report('{self.verdict}', {marks.count('pass')} of {len(marks)} checks passed{where})"
        )


def build_report(
    result: StrategyResult,
    path: str | Path | None = None,
    *,
    search: pd.DataFrame | None = None,
    title: str | None = None,
    subject: str | None = None,
    currency: str = "$",
    picked_from: int = 1,
    others: Sequence[StrategyResult] = (),
) -> Report:
    """Judge one result and write the page; see ``BacktestResults.report()``."""
    from simple_backtest.report.page import build_page

    run: Any = result._run
    if run is None:
        raise ValueError(
            "This result was not made by Backtest.run() in this session, so its prices are missing"
        )
    if search is not None and "search" not in search.attrs:
        raise ValueError("search must be the DataFrame returned by an optimizer's optimize()")
    backtest, strategy, benchmark = run
    page, headline, checks, needs = build_page(
        result,
        benchmark,
        backtest,
        strategy,
        search=search,
        picked_from=picked_from,
        others=others,
        title=title,
        subject=subject,
        currency=currency,
    )
    report = Report(page, headline, checks, needs)
    return report if path is None else report.save(path)
