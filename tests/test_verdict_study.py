"""The study behind the published table: its cases still behave, and the pages show its numbers."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_verdict_page  # noqa: E402
import verdict_study  # noqa: E402

QUICK = [n for n, case in enumerate(verdict_study.CASES) if not case.tries]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("number", QUICK, ids=lambda n: verdict_study.CASES[n].name)
def test_known_truths_get_the_expected_kind_of_verdict(number):
    case = verdict_study.CASES[number]
    said = [verdict_study.judge(number, run)[0] for run in range(4)]
    if case.group == "Sees the future":
        assert set(said) == {"It saw the future."}
    elif case.group == "A real edge":
        assert "It saw the future." not in said
    else:
        assert not set(said) & set(case.wrong)


def test_the_published_pages_show_the_saved_study():
    rows = json.loads((ROOT / "docs" / "verdict-study.json").read_text(encoding="utf-8"))
    assert [row["case"] for row in rows] == [case.name for case in verdict_study.CASES]
    site = (ROOT / "website" / "verdict.html").read_text(encoding="utf-8")
    page = (ROOT / "docs" / "VERDICT_STUDY.md").read_text(encoding="utf-8")
    assert make_verdict_page.markdown(rows) in page
    for row in rows:
        assert make_verdict_page.bar(row) in site
        assert row["right"] + row["unsure"] + row["wrong"] == pytest.approx(1)
