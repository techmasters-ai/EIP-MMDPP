"""The graph's document_datetime takes a timestamp; the model's date is free text."""

import pytest

from app.workers.pipeline import _document_datetime

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "stated,expected",
    [
        ("2025-07-14", "2025-07-14T00:00:00"),
        ("8/30/2018", "2018-08-30T00:00:00"),
        ("30.08.2018", "2018-08-30T00:00:00"),
        ("17 April 2020", "2020-04-17T00:00:00"),
        ("June 5, 2009", "2009-06-05T00:00:00"),
        (" October 9, 2007 ", "2007-10-09T00:00:00"),
        ("05/05/2011", "2011-05-05T00:00:00"),
        # Day and month cannot be told apart.
        ("11-07-2011", None),
        # Not one day: the raw text stays in the document's metadata.
        ("2022", None),
        ("July 2009 Updated April, 2012", None),
        ("January 2009 - August 2011", None),
        ("1957-present", None),
        ("Unknown", None),
        ("31/31/2011", None),
        ("", None),
        (None, None),
        (2018, None),
    ],
)
def test_only_an_unambiguous_day_becomes_a_timestamp(stated, expected):
    assert _document_datetime(stated) == expected
