"""Turn docs/verdict-study.json into the page on the website and the page in the docs.

python scripts/verdict_study.py --runs 1000 --search-runs 300 --save docs/verdict-study.json
python scripts/make_verdict_page.py
"""

import json
import re
from html import escape
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHAT = {
    "Pure noise": "The prices are random, or the decisions are. There is nothing to find.",
    "Luck after many tries": "We tried many useless versions and kept the best one.",
    "Sees the future": "The rule uses prices it could not have known on that day.",
    "Dies after costs": "The pattern in the prices is real. Trading it costs more than it brings.",
    "A real edge": "We put a real pattern into the prices and gave the rule that uses it.",
    "Tries nobody mentioned": (
        "We kept the best of many useless versions and did not tell the report. No program can count "
        "tries that it cannot see."
    ),
}
RIGHT = {
    "Pure noise": "Right means it said probably luck, lost money, or holding was better.",
    "Luck after many tries": "Right means it said probably luck, lost money, or holding was better.",
    "Sees the future": "Right means it said that the strategy saw the future.",
    "Dies after costs": "Right means it said probably luck, lost money, or holding was better.",
    "A real edge": "Right means it said that the result holds up so far.",
    "Tries nobody mentioned": "Right means it said probably luck, lost money, or holding was better.",
}
HIDDEN = "The best of 300, invested 80% of 20 good years"
CHANGES = [
    (
        "Tomorrow's price, hidden in a ready-made column, called good",
        "Hides it in a ready-made column",
        "wrong",
    ),
    (
        "The best of 1,000 random strategies called good, when nobody mentioned the search",
        "The best of 1,000 random ones, and nobody told the report",
        "wrong",
    ),
    (
        "The best of 1,000 random strategies called only “not proven”, not “probably luck”",
        "The best of 1,000 random strategies",
        "unsure",
    ),
    (
        "A clear real edge called good. This is the price of being careful",
        "Clear edge, 10 years",
        "right",
    ),
]


def percent(share: float) -> str:
    """Never round a mistake down to nothing, or a success up to certainty."""
    value = share * 100
    if 0 < value < 0.1:
        return "under 0.1%"
    if 99.9 < value < 100:
        return "99.9%"
    return f"{value:.1f}%".replace(".0%", "%")


def bar(row: dict) -> str:
    parts = "".join(
        f'<i class="{name}" style="flex:{row[name]:.4f}"></i>'
        for name in ("right", "unsure", "wrong")
        if row[name] > 0
    )
    return f'<div class="tally" aria-hidden="true">{parts}</div>'


def web(rows: list[dict], old: dict[str, dict], runs: int, share: float, hidden: float) -> str:
    sections = []
    for group, members in groupby(rows, key=lambda row: row["group"]):
        body = "".join(
            f'<tr><th scope="row">{escape(row["case"])}{bar(row)}</th>'
            + "".join(
                f'<td data-name="{label}">{percent(row[key])}</td>'
                for key, label in (("right", "Right"), ("unsure", "Not sure"), ("wrong", "Wrong"))
            )
            + "</tr>"
            for row in members
        )
        sections.append(
            f'<section class="case"><h2>{escape(group)}</h2>'
            f"<p>{WHAT[group]} {RIGHT[group]}</p>"
            '<table><thead><tr><th scope="col">Strategy</th><th scope="col">Right</th>'
            '<th scope="col">Not sure</th><th scope="col">Wrong</th></tr></thead>'
            f"<tbody>{body}</tbody></table></section>"
        )
    now = {row["case"]: row for row in rows}
    changes = "".join(
        f'<tr><th scope="row">{label}</th><td data-name="Before">{percent(old[case][key])}</td>'
        f'<td data-name="Now">{percent(now[case][key])}</td></tr>'
        for label, case, key in CHANGES
    )
    template = (ROOT / "scripts" / "verdict_page.html").read_text(encoding="utf-8")
    return (
        template.replace("{{tables}}", "\n".join(sections))
        .replace("{{changes}}", changes)
        .replace("{{runs}}", f"{runs:,}")
        .replace("{{share}}", percent(share))
        .replace("{{hidden}}", percent(hidden))
    )


def markdown(rows: list[dict]) -> str:
    lines = []
    for group, members in groupby(rows, key=lambda row: row["group"]):
        lines += [f"### {group}", "", f"{WHAT[group]} {RIGHT[group]}", ""]
        lines += [
            "| Strategy | Runs | Right | Not sure | Wrong |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {row['case']} | {row['runs']:,} | {percent(row['right'])} | "
            f"{percent(row['unsure'])} | {percent(row['wrong'])} |"
            for row in members
        ]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    rows = json.loads((ROOT / "docs" / "verdict-study.json").read_text(encoding="utf-8"))
    first = json.loads((ROOT / "docs" / "verdict-study-before.json").read_text(encoding="utf-8"))
    old = {row["case"]: row for row in first}
    useless = [row for row in rows if row["group"] != "A real edge"]
    runs = sum(row["runs"] for row in rows)
    # One number for all groups would hide the bad ones, so the page shows the worst group.
    praised = {
        row["case"]: row["headlines"].get("Holds up so far.", 0) / row["runs"] for row in useless
    }
    hidden = praised.pop(HIDDEN)
    worst = max(praised.values())
    (ROOT / "website" / "verdict.html").write_text(
        web(rows, old, runs, worst, hidden), encoding="utf-8"
    )
    home = ROOT / "website" / "index.html"
    text = home.read_text(encoding="utf-8")
    text = re.sub(
        r"<b>[^<]*</b> of the worthless ones were told",
        f"<b>{percent(worst)}</b> of the worthless ones were told",
        text,
    )
    text = re.sub(r"it can be \S+ in", f"it can be {percent(hidden)} in", text)
    home.write_text(text, encoding="utf-8")
    page = ROOT / "docs" / "VERDICT_STUDY.md"
    before, _, rest = page.read_text(encoding="utf-8").partition("<!-- tables -->")
    _, _, after = rest.partition("<!-- end of tables -->")
    page.write_text(
        f"{before}<!-- tables -->\n\n{markdown(rows)}\n<!-- end of tables -->{after}",
        encoding="utf-8",
    )
    print(f"{runs:,} runs; useless strategies called good, worst group: {percent(worst)}")


if __name__ == "__main__":
    main()
