"""Graph full-text search: relevance ranking, visible failures, index coverage.

Regression context (2026-12-11): Graph Explorer search returned no equipment
entities. The RADAR_SYSTEM / MISSILE_SYSTEM ``name`` full-text indexes had lost
every entry (0% coverage) while reporting valid, per-type query failures were
swallowed silently, and results were ranked by stored extraction_confidence so
structural nodes (SECTION "2") crowded entities out of the top-k.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = pytest.mark.unit


def _store(client):
    from app.services.arcadedb_graph import ArcadeDBGraphStore

    store = ArcadeDBGraphStore.__new__(ArcadeDBGraphStore)
    store._client = client
    store._database = "testdb"
    return store


def _rows_for(sql: str, by_type: dict[str, object]):
    for etype, rows in by_type.items():
        if f"FROM {etype} " in sql:
            if isinstance(rows, Exception):
                raise rows
            return rows
    return []


class TestFulltextTerms:
    def test_user_text_reduced_to_plain_lowercase_terms(self):
        from app.services.arcadedb_graph import _fulltext_terms

        # Lucene operators / syntax in user input must never reach the parser.
        assert _fulltext_terms('SA-2 (Guideline): "Fan" OR *') == "sa 2 guideline fan or"

    def test_keeps_non_latin_words(self):
        from app.services.arcadedb_graph import _fulltext_terms

        assert _fulltext_terms("С-75 Двина") == "с 75 двина"

    async def test_no_terms_returns_nothing_without_querying(self):
        client = MagicMock()
        client.query = AsyncMock(return_value=[])
        results = await _store(client).fulltext_search("--- ::", entity_types=["RADAR_SYSTEM"])
        assert results == []
        client.query.assert_not_called()


class TestFulltextSearchRanking:
    async def test_uses_search_fields_with_relevance_score(self):
        client = MagicMock()
        client.query = AsyncMock(return_value=[])
        await _store(client).fulltext_search("Fan Song", entity_types=["RADAR_SYSTEM"])

        sql, params = client.query.call_args.args[2], client.query.call_args.args[3]
        assert "SEARCH_FIELDS(['name'], :query)" in sql
        assert "$score" in sql
        assert params["query"] == "fan song"

    async def test_ranks_by_relevance_not_stored_confidence(self):
        by_type = {
            "SECTION": [
                {"@rid": "#9:1", "name": "2", "entity_type": "SECTION",
                 "extraction_confidence": 1.0, "_fulltext_score": 0.8},
            ],
            "RADAR_SYSTEM": [
                {"@rid": "#7:1", "name": "SA-2 search radar", "entity_type": "RADAR_SYSTEM",
                 "extraction_confidence": 0.4, "_fulltext_score": 2.6},
            ],
        }
        client = MagicMock()
        client.query = AsyncMock(side_effect=lambda db, lang, sql, params: _rows_for(sql, by_type))

        results = await _store(client).fulltext_search(
            "SA-2", entity_types=["SECTION", "RADAR_SYSTEM"], limit=1,
        )

        assert [r.name for r in results] == ["SA-2 search radar"]
        assert results[0].score == pytest.approx(2.6)
        assert results[0].score_type == "fulltext"
        # Relevance must not overwrite the vertex's ingestion confidence.
        assert results[0].extraction_confidence == pytest.approx(0.4)
        assert "_fulltext_score" not in results[0].properties

    async def test_failed_type_is_logged_and_others_still_returned(self, caplog):
        by_type = {
            "RADAR_SYSTEM": RuntimeError("index unavailable"),
            "MISSILE_SYSTEM": [
                {"@rid": "#8:1", "name": "Guideline", "entity_type": "MISSILE_SYSTEM",
                 "_fulltext_score": 1.5},
            ],
        }
        client = MagicMock()
        client.query = AsyncMock(side_effect=lambda db, lang, sql, params: _rows_for(sql, by_type))

        with caplog.at_level(logging.WARNING):
            results = await _store(client).fulltext_search(
                "Guideline", entity_types=["RADAR_SYSTEM", "MISSILE_SYSTEM"],
            )

        assert [r.name for r in results] == ["Guideline"]
        assert any(
            "RADAR_SYSTEM" in rec.getMessage() and "index unavailable" in rec.getMessage()
            for rec in caplog.records
        )

    def test_sync_variant_ranks_and_logs_the_same_way(self, caplog):
        by_type = {
            "SECTION": [{"@rid": "#9:1", "name": "2", "entity_type": "SECTION",
                         "extraction_confidence": 1.0, "_fulltext_score": 0.8}],
            "RADAR_SYSTEM": [{"@rid": "#7:1", "name": "SA-2 FC", "entity_type": "RADAR_SYSTEM",
                              "extraction_confidence": 0.4, "_fulltext_score": 2.6}],
            "MISSILE_SYSTEM": RuntimeError("boom"),
        }
        client = MagicMock()
        client.query_sync = MagicMock(side_effect=lambda db, lang, sql, params: _rows_for(sql, by_type))

        with caplog.at_level(logging.WARNING):
            results = _store(client).fulltext_search_sync(
                "SA-2", entity_types=["SECTION", "RADAR_SYSTEM", "MISSILE_SYSTEM"],
            )

        assert [r.name for r in results] == ["SA-2 FC", "2"]
        assert any("MISSILE_SYSTEM" in rec.getMessage() for rec in caplog.records)


class TestGraphQueryEndpointScore:
    async def test_result_score_is_relevance_when_available(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from app.api.v1.graph_store import query_graph
        from app.schemas.graph_store import GraphQueryRequest

        match = SimpleNamespace(
            node_id="#7:1", name="SA-2 FC", entity_type="RADAR_SYSTEM",
            extraction_confidence=0.4, score=4.95, score_type="fulltext", properties={},
        )
        gs = AsyncMock()
        gs.fulltext_search = AsyncMock(return_value=[match])
        gs.get_neighborhood = AsyncMock(return_value=[])
        gs.get_entity_evidence_chunks = AsyncMock(return_value=[])

        with patch("app.api.v1.graph_store.get_graph_store", return_value=gs):
            results = await query_graph(GraphQueryRequest(query="SA-2", top_k=5))

        assert results[0].score == pytest.approx(4.95)


class TestFulltextCoverageCheck:
    async def test_reports_types_whose_index_misses_records(self, caplog):
        from app.services.arcadedb_schema import check_fulltext_coverage

        async def query(db, lang, sql, params=None):
            if "SEARCH_INDEX('RADAR_SYSTEM[name]'" in sql:
                return []  # index lost its entries
            if "SEARCH_INDEX('FIGURE[name]'" in sql:
                return [{"rid": "#5:1"}]
            if "FROM RADAR_SYSTEM" in sql:
                return [{"rid": "#7:1", "name": "Parol"}, {"rid": "#7:2", "name": "Grail"}]
            if "FROM FIGURE" in sql:
                return [{"rid": "#5:1", "name": "Figure one"}]
            return []

        client = MagicMock()
        client.query = AsyncMock(side_effect=query)

        with caplog.at_level(logging.WARNING):
            gaps = await check_fulltext_coverage(client, "testdb", ["RADAR_SYSTEM", "FIGURE"])

        assert gaps == {"RADAR_SYSTEM": (0, 2)}
        warning = " ".join(rec.getMessage() for rec in caplog.records)
        assert "RADAR_SYSTEM" in warning and "REBUILD INDEX" in warning

    async def test_numeric_only_names_are_not_counted(self):
        from app.services.arcadedb_schema import check_fulltext_coverage

        async def query(db, lang, sql, params=None):
            if "SEARCH_INDEX" in sql:
                return []
            return [{"rid": "#9:1", "name": "2"}, {"rid": "#9:2", "name": "0.31"}]

        client = MagicMock()
        client.query = AsyncMock(side_effect=query)

        assert await check_fulltext_coverage(client, "testdb", ["SECTION"]) == {}

    async def test_never_raises(self, caplog):
        from app.services.arcadedb_schema import check_fulltext_coverage

        client = MagicMock()
        client.query = AsyncMock(side_effect=RuntimeError("arcadedb down"))

        with caplog.at_level(logging.WARNING):
            assert await check_fulltext_coverage(client, "testdb", ["RADAR_SYSTEM"]) == {}
        assert any("arcadedb down" in rec.getMessage() for rec in caplog.records)
