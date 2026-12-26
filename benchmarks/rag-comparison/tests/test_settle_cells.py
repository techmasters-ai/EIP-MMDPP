"""A sheet is opened in a spreadsheet: nothing in it may run as a formula."""
import csv

import pytest

from ragbench.settle import _cell, _write


@pytest.mark.parametrize(("text", "shown"), [
    ("=1+1", "'=1+1"), ("+44", "'+44"), ("-3 dB", "'-3 dB"), ("@SUM(A1)", "'@SUM(A1)"),
    ("\t=1+1", "'=1+1"), ("  =HYPERLINK(1)", "'=HYPERLINK(1)"), ("\x00=1", "'=1"),
    ("a\r=1+1", "a =1+1"), ("a\n=1+1", "a =1+1"), ("a\x85=1", "a =1"), ("＝1", "'＝1")])
def test_a_formula_becomes_text(text, shown, tmp_path):
    _write(tmp_path / "s.tsv", ["id", "stated"], [{"id": "s001", "stated": text}])
    with (tmp_path / "s.tsv").open(encoding="utf-8", newline="") as f:
        (row,) = csv.DictReader(f, delimiter="\t")
    assert row == {"id": "s001", "stated": shown}


def test_other_cells_stay_as_they_are():
    assert [_cell(x) for x in ("range | -3 dB", "…text", "", None, 3)] == [
        "range | -3 dB", "…text", "", None, 3]
