# Copied from agentic-mmdp, commit 8084c5de (2026-12-25), packages/contracts/src/mmdp_contracts/
# benchmark.py; only the imports became the three constants below. Do not edit: the stored
# figures rest on it.
"""The evaluation harness's benchmark contract (sub-project 10 spec): questions with the facts a
correct answer states, the sources it rests on, and what it must not say."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

JUDGE_FACT_MAX_CHARS = 1000
QUESTION_MIN_CHARS, QUESTION_MAX_CHARS = 3, 4000
SearchMode = Literal["full", "graph_only"]

FACT_ID_PATTERN = r"^[a-z0-9_-]{1,32}$"
# An item id: it names the item's run files (`<id>-r<repeat>-a<attempt>.json`), so it is a
# plain file-name stem, never a path (final-head X1)
ITEM_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
# The capability tags an item may carry: the evaluation harness spec's (§4: table, chart,
# translation, cross_doc, schematic, graph_only, dataset) and doc-lane-v1's. A tag reaches
# summary.json (an item's tags and the `by_capability` keys), which holds no document content,
# so it is a word of this list and never free text (Codex checkpoint C A3). Add a word here
# for a new kind of question.
CAPABILITIES = (
    "banner", "cell", "chart", "chinese", "cross_doc", "dataset", "diagram", "docx", "equation",
    "figure", "foreign", "graph_only", "handwriting", "image", "office", "page", "photo",
    "picture", "pptx", "printed_page", "quarantine", "scanned", "schematic", "slide", "table",
    "text", "tiff", "translation", "xlsx")
Capability = Literal[CAPABILITIES]  # type: ignore[valid-type]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Location(_Strict):
    """Where in a source a fact lies. `page` is the physical page, slide or sheet ordinal (as
    Office locators use `page_physical`); `printed` is the label printed on the page."""

    page: int | None = Field(None, ge=1)
    printed: str | None = None
    figure: str | None = None
    row: str | None = None
    note: str | None = None


class ExpectedSource(_Strict):
    file_name: str = Field(min_length=1)
    location: Location | None = None


class NumberFact(_Strict):
    kind: Literal["number"]
    id: str = Field(pattern=FACT_ID_PATTERN)
    source: str | None = None
    value: float
    unit: str | None = None
    tolerance: float = Field(0.0, ge=0)


class StringFact(_Strict):
    kind: Literal["string"]
    id: str = Field(pattern=FACT_ID_PATTERN)
    source: str | None = None
    value: str


class SetFact(_Strict):
    kind: Literal["set"]
    id: str = Field(pattern=FACT_ID_PATTERN)
    source: str | None = None
    values: list[str] = Field(min_length=2)

    @model_validator(mode="after")
    def _unique(self) -> SetFact:
        if len(set(self.values)) != len(self.values):
            raise ValueError("set fact values must be unique")
        return self


class StatementFact(_Strict):
    kind: Literal["statement"]
    id: str = Field(pattern=FACT_ID_PATTERN)
    source: str | None = None
    text: str = Field(min_length=1, max_length=JUDGE_FACT_MAX_CHARS)


Fact = Annotated[NumberFact | StringFact | SetFact | StatementFact, Field(discriminator="kind")]


class ForbiddenNumber(_Strict):
    kind: Literal["number"]
    value: float
    unit: str | None = None
    tolerance: float = Field(0.0, ge=0)
    source: str | None = None


class ForbiddenString(_Strict):
    kind: Literal["string"]
    value: str
    source: str | None = None


class ForbiddenSource(_Strict):
    kind: Literal["source"]
    file_name: str


Forbidden = Annotated[ForbiddenNumber | ForbiddenString | ForbiddenSource,
                      Field(discriminator="kind")]


class Cite(_Strict):
    """One page of one document that gives an entry's value."""

    file_name: str = Field(min_length=1)
    page: int = Field(ge=1)


class KeyEntry(_Strict):
    """One parameter of the answer key, read from the page image. One entry per value: a
    value the documents give differently is one entry each, and the same value in several
    documents is one entry with several cites; `variant` and `mode` tell apart a value that holds
    for one version or mode of the system only."""

    id: str = Field(pattern=FACT_ID_PATTERN)
    parameter: str = Field(min_length=1)
    value: str = Field(min_length=1)
    unit: str | None = None
    also: str | None = None  # the same value as the page gives it in another unit
    variant: str | None = None
    mode: str | None = None
    cites: list[Cite] = Field(min_length=1)


# A values item asks for a few parameters, a list item for every one a system has.
VALUES_MAX_ENTRIES = 5
LIST_MIN_ENTRIES = 5
# What an item holds only when it is not a plain facts item; benchmark_fingerprint leaves each out
# at its default, so a benchmark of facts items keeps the fingerprint it had before they existed.
PARAMETER_FIELDS = {"answer": "facts", "system": None, "entries": [], "blank": []}


class BenchmarkItem(_Strict):
    id: str = Field(pattern=ITEM_ID_PATTERN)
    question: str = Field(min_length=QUESTION_MIN_CHARS, max_length=QUESTION_MAX_CHARS)
    capability: list[Capability] = Field(min_length=1)
    mode: SearchMode = "full"
    budget_profile: str | None = None
    expected_sources: list[ExpectedSource] = []
    facts: list[Fact] = []
    forbidden: list[Forbidden] = []
    required_limitations: list[str] = []
    expect_no_answer: bool = False
    # `facts`: graded on `facts`; `values` and `list`: graded on `entries` (parameter questions)
    answer: Literal["facts", "values", "list"] = "facts"
    system: str | None = None  # the system a values or list item asks about; none for facts
    entries: list[KeyEntry] = []
    # parameters whose row a page leaves blank; one may also be an entry's parameter, as one
    # document can leave blank a row that another fills
    blank: list[str] = []
    must_pass: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> BenchmarkItem:
        ids = [f.id for f in self.facts]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"fact ids must be unique: {dupes}")
        expected = {s.file_name for s in self.expected_sources}
        for entry in (*self.facts, *self.forbidden):
            source = getattr(entry, "source", None)
            if source is not None and source not in expected:
                raise ValueError(f"source {source!r} is not one of the item's expected_sources")
        if self.expect_no_answer and self.facts:
            raise ValueError("an expect_no_answer item has no facts")
        if self.expect_no_answer and self.answer != "facts":
            raise ValueError("an expect_no_answer item answers with facts only")
        if self.answer == "facts":
            if self.entries or self.blank or self.system is not None:
                raise ValueError("a facts item has no entries, blank or system")
            if not self.expect_no_answer and not self.facts:
                raise ValueError("an item that expects an answer needs at least one fact")
            return self
        if self.facts:
            raise ValueError(f"a {self.answer} item has entries, not facts")
        if self.system is None:
            raise ValueError(f"a {self.answer} item names its system")
        if "" in self.blank or len(set(self.blank)) != len(self.blank):
            raise ValueError("blank names are non-empty and unique")
        entry_ids = [e.id for e in self.entries]
        if len(set(entry_ids)) != len(entry_ids):
            dupes = sorted({i for i in entry_ids if entry_ids.count(i) > 1})
            raise ValueError(f"entry ids must be unique: {dupes}")
        for entry in self.entries:
            pages = [(c.file_name, c.page) for c in entry.cites]
            if len(set(pages)) != len(pages):
                raise ValueError(f"entry {entry.id!r} cites a page twice")
            for cite in entry.cites:
                if cite.file_name not in expected:
                    raise ValueError(
                        f"source {cite.file_name!r} is not one of the item's expected_sources")
        if self.answer == "list":
            if len(self.entries) < LIST_MIN_ENTRIES:
                raise ValueError(f"a list item needs at least {LIST_MIN_ENTRIES} entries")
        else:
            if not 1 <= len(self.entries) <= VALUES_MAX_ENTRIES:
                raise ValueError(f"a values item needs 1 to {VALUES_MAX_ENTRIES} entries")
        return self


class Benchmark(_Strict):
    benchmark_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    version: int = Field(ge=1)
    marking: list[str] = Field(min_length=1)
    items: list[BenchmarkItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Benchmark:
        ids = [i.id for i in self.items]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"item ids must be unique: {dupes}")
        return self
