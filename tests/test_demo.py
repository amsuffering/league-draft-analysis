"""What a visitor can run without the data: the saved draft and the recomputed 2026 result."""
import subprocess
import sys
from pathlib import Path

import pytest

from draft_analysis.app import demo

ROOT = Path(__file__).resolve().parents[1]


def test_the_demo_has_an_answer_for_every_step():
    saved = demo.saved()
    assert set(saved["answers"]) == {demo.key(q) for q in demo.questions(saved["game"])}
    assert saved["catalog"]["demo"] == saved["game"]["row"]


def test_the_demo_needs_only_the_standard_library():
    code = "import sys, draft_analysis.app.demo; print([m for m in ('numpy', 'pandas', 'torch') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout.strip() == "[]"


def test_the_saved_forecasts_give_the_result_in_the_readme(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "draft_hunt"))
    import recheck

    g = recheck.load()
    s, year = recheck.scores(g), g.month >= "2026"
    assert year.sum() == 9832
    assert [s[m][year].mean() for m in ("previous", "tool", "forecast")] == pytest.approx([0.00823, 0.01146, 0.01174], abs=6e-6)
    assert [s[m][year].mean() for m in ("previous called", "tool called")] == pytest.approx([0.682, 0.681], abs=5e-4)
    assert (s.tool - s.previous)[year & (g.top == 1)].mean() == pytest.approx(0.0002, abs=5e-5)
