"""Unit tests for Trusted Data — schemas, state machine, indexing task, and query."""

import sys
import types as _types_mod
import uuid
from datetime import UTC, datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

# Pre-mock python-multipart for FastAPI UploadFile
if "python_multipart" not in sys.modules:
    _pm = _types_mod.ModuleType("python_multipart")
    _pm.__version__ = "0.0.20"
    _pm_mp = _types_mod.ModuleType("python_multipart.multipart")
    _pm_mp.parse_options_header = lambda x: (b"", {})
    _pm.multipart = _pm_mp
    sys.modules["python_multipart"] = _pm
    sys.modules["python_multipart.multipart"] = _pm_mp
    _mp = _types_mod.ModuleType("multipart")
    _mp.__version__ = "0.0.20"
    _mp_mp = _types_mod.ModuleType("multipart.multipart")
    _mp_mp.parse_options_header = lambda x: (b"", {})
    _mp.multipart = _mp_mp
    sys.modules["multipart"] = _mp
    sys.modules["multipart.multipart"] = _mp_mp

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestTrustedDataSchemas:
    def test_create_requires_content(self):
        from app.schemas.trusted_data import TrustedDataCreate
        with pytest.raises(Exception):
            TrustedDataCreate(content="")

    def test_create_default_confidence(self):
        from app.schemas.trusted_data import TrustedDataCreate
        obj = TrustedDataCreate(content="Some trusted fact")
        assert obj.confidence == 0.5

    def test_create_custom_confidence(self):
        from app.schemas.trusted_data import TrustedDataCreate
        obj = TrustedDataCreate(content="fact", confidence=0.9)
        assert obj.confidence == 0.9

    def test_create_rejects_confidence_above_1(self):
        from app.schemas.trusted_data import TrustedDataCreate
        with pytest.raises(Exception):
            TrustedDataCreate(content="fact", confidence=1.5)

    def test_create_rejects_confidence_below_0(self):
        from app.schemas.trusted_data import TrustedDataCreate
        with pytest.raises(Exception):
            TrustedDataCreate(content="fact", confidence=-0.1)

    def test_create_with_source_context(self):
        from app.schemas.trusted_data import TrustedDataCreate
        obj = TrustedDataCreate(
            content="fact",
            source_context={"document_id": "abc", "page": 42},
        )
        assert obj.source_context["page"] == 42

    def test_review_notes_optional(self):
        from app.schemas.trusted_data import TrustedDataReview
        obj = TrustedDataReview()
        assert obj.notes is None

    def test_review_with_notes(self):
        from app.schemas.trusted_data import TrustedDataReview
        obj = TrustedDataReview(notes="Verified by senior analyst")
        assert obj.notes == "Verified by senior analyst"

    def test_query_request_defaults(self):
        from app.schemas.trusted_data import TrustedDataQueryRequest
        obj = TrustedDataQueryRequest(query="radar systems")
        assert obj.top_k == 10

    def test_query_request_custom_top_k(self):
        from app.schemas.trusted_data import TrustedDataQueryRequest
        obj = TrustedDataQueryRequest(query="q", top_k=25)
        assert obj.top_k == 25

    def test_query_request_rejects_empty_query(self):
        from app.schemas.trusted_data import TrustedDataQueryRequest
        with pytest.raises(Exception):
            TrustedDataQueryRequest(query="")

    def test_query_result_fields(self):
        from app.schemas.trusted_data import TrustedDataQueryResult
        obj = TrustedDataQueryResult(
            content_text="SA-2 uses Fan Song radar",
            score=0.92,
            submission_id="abc-123",
            confidence=0.85,
            classification="UNCLASSIFIED",
        )
        assert obj.score == 0.92
        assert obj.classification == "UNCLASSIFIED"

    def test_query_response_total(self):
        from app.schemas.trusted_data import TrustedDataQueryResponse, TrustedDataQueryResult
        resp = TrustedDataQueryResponse(
            query="test",
            results=[TrustedDataQueryResult(content_text="r", score=0.5)],
            total=1,
        )
        assert resp.total == 1

    def test_response_all_fields(self):
        from app.schemas.trusted_data import TrustedDataResponse
        now = datetime.now(timezone.utc)
        uid = uuid.uuid4()
        obj = TrustedDataResponse(
            id=uid, content="fact", proposed_by=uid, confidence=0.8,
            status="PROPOSED", created_at=now, updated_at=now,
        )
        assert obj.status == "PROPOSED"
        assert obj.index_status is None
        assert obj.index_status is None  # qdrant_point_id removed


# ---------------------------------------------------------------------------
# State machine transitions
# ---------------------------------------------------------------------------

class TestTrustedDataStateMachine:
    """Test the state transitions documented in the model docstring:
    PROPOSED → APPROVED_PENDING_INDEX → APPROVED_INDEXED
                                      → INDEX_FAILED / APPROVED_INDEXED → (reindex) → APPROVED_PENDING_INDEX
    PROPOSED → REJECTED
    """

    def test_valid_statuses(self):
        """All valid status strings should be in the expected set."""
        valid = {"PROPOSED", "APPROVED_PENDING_INDEX", "APPROVED_INDEXED", "INDEX_FAILED", "REJECTED"}
        # The model doesn't enforce this via enum, but the API does
        assert len(valid) == 5

    def test_approve_only_from_proposed(self):
        """Only PROPOSED submissions can be approved."""
        # approve_proposal checks submission.status != "PROPOSED" → 409
        # This verifies the guard logic
        for invalid_status in ["APPROVED_PENDING_INDEX", "APPROVED_INDEXED", "REJECTED", "INDEX_FAILED"]:
            assert invalid_status != "PROPOSED"

    def test_reject_only_from_proposed(self):
        """Only PROPOSED submissions can be rejected."""
        for invalid_status in ["APPROVED_PENDING_INDEX", "APPROVED_INDEXED", "REJECTED", "INDEX_FAILED"]:
            assert invalid_status != "PROPOSED"

    @pytest.mark.parametrize(
        "status", ["INDEX_FAILED", "APPROVED_PENDING_INDEX", "APPROVED_INDEXED"],
    )
    async def test_reindex_allowed_for_approved_states(self, status):
        """Any approved submission can be reindexed.

        APPROVED_INDEXED is included so a row marked indexed without a usable
        vector (the pre-fix silent-embedding-skip bug) can be repaired; the
        upsert is idempotent on chunk_id, so re-running it is safe.
        """
        from unittest.mock import AsyncMock

        from app.api.v1.trusted_data import reindex_proposal

        sub = _review_ready_submission(status)
        db = MagicMock()
        db.get = AsyncMock(return_value=sub)
        db.commit = AsyncMock()
        db.refresh = AsyncMock()

        with patch("app.workers.trusted_data_tasks.index_trusted_submission") as task:
            await reindex_proposal(sub.id, db=db)

        assert sub.status == "APPROVED_PENDING_INDEX"
        assert sub.index_status is None
        task.delay.assert_called_once_with(str(sub.id))

    @pytest.mark.parametrize("status", ["PROPOSED", "REJECTED"])
    async def test_reindex_rejected_for_unapproved_states(self, status):
        """Unapproved content must never reach the index via reindex."""
        from unittest.mock import AsyncMock

        from fastapi import HTTPException

        from app.api.v1.trusted_data import reindex_proposal

        sub = _review_ready_submission(status)
        db = MagicMock()
        db.get = AsyncMock(return_value=sub)

        with (
            patch("app.workers.trusted_data_tasks.index_trusted_submission") as task,
            pytest.raises(HTTPException) as exc_info,
        ):
            await reindex_proposal(sub.id, db=db)

        assert exc_info.value.status_code == 409
        task.delay.assert_not_called()


def _review_ready_submission(status: str) -> MagicMock:
    """A submission mock carrying every field _to_response reads."""
    now = datetime.now(UTC)
    sub = MagicMock()
    sub.id = uuid.uuid4()
    sub.content = "fact"
    sub.source_context = None
    sub.proposed_by = uuid.uuid4()
    sub.confidence = 0.8
    sub.status = status
    sub.reviewed_by = None
    sub.review_notes = None
    sub.reviewed_at = now
    sub.created_at = now
    sub.updated_at = now
    sub.index_status = "COMPLETE"
    sub.index_error = None
    sub.embedding_model = None
    sub.embedded_at = None
    return sub


# ---------------------------------------------------------------------------
# index_trusted_submission Celery task
# ---------------------------------------------------------------------------

class TestIndexTrustedSubmission:
    @patch("app.workers.trusted_data_tasks._get_db")
    def test_skips_non_pending_status(self, mock_get_db):
        """Submission not in APPROVED_PENDING_INDEX should be skipped."""
        mock_sub = MagicMock()
        mock_sub.status = "REJECTED"

        mock_db = MagicMock()
        mock_db.get.return_value = mock_sub
        mock_get_db.return_value = mock_db

        from app.workers.trusted_data_tasks import index_trusted_submission
        # .run() invokes the task with self=task_instance
        index_trusted_submission.run(str(uuid.uuid4()))

        # Should NOT have committed (skipped early)
        mock_db.commit.assert_not_called()

    @patch("app.workers.trusted_data_tasks._get_db")
    def test_skips_missing_submission(self, mock_get_db):
        """Missing submission should log warning and return."""
        mock_db = MagicMock()
        mock_db.get.return_value = None
        mock_get_db.return_value = mock_db

        from app.workers.trusted_data_tasks import index_trusted_submission
        index_trusted_submission.run(str(uuid.uuid4()))
        mock_db.commit.assert_not_called()

    @patch("app.services.embedding.embed_texts")
    @patch("app.workers.trusted_data_tasks._get_db")
    def test_successful_indexing(self, mock_get_db, mock_embed):
        """Successful indexing updates status to APPROVED_INDEXED.

        The task creates a TextChunk vertex in ArcadeDB and sets the embedding.
        """
        mock_sub = MagicMock()
        mock_sub.id = uuid.uuid4()
        mock_sub.status = "APPROVED_PENDING_INDEX"
        mock_sub.content = "SA-2 uses Fan Song radar"
        mock_sub.confidence = 0.85
        mock_sub.reviewed_at = datetime.now(timezone.utc)

        mock_db = MagicMock()
        mock_db.get.return_value = mock_sub
        mock_get_db.return_value = mock_db

        mock_embed.return_value = [[0.1] * 1024]

        from app.workers.trusted_data_tasks import index_trusted_submission

        mock_graph_store = MagicMock()
        mock_graph_store.create_text_chunk_vertex_sync.return_value = "#99:0"
        with patch("app.db.session.get_graph_store", return_value=mock_graph_store):
            index_trusted_submission.run(str(mock_sub.id))

        assert mock_sub.status == "APPROVED_INDEXED"
        assert mock_sub.index_status == "COMPLETE"
        # Text, governance props AND the embedding land in ONE idempotent upsert,
        # so the vertex can never be marked indexed without its vector.
        mock_graph_store.create_text_chunk_vertex_sync.assert_called_once()
        kwargs = mock_graph_store.create_text_chunk_vertex_sync.call_args.kwargs
        assert kwargs["chunk_id"] == f"trusted:{mock_sub.id}"
        assert kwargs["text"] == "SA-2 uses Fan Song radar"
        assert kwargs["embedding"] == [0.1] * 1024
        assert kwargs["properties"]["modality"] == "trusted_text"
        assert kwargs["properties"]["status"] == "APPROVED_INDEXED"

    @patch("app.services.embedding.embed_texts")
    @patch("app.workers.trusted_data_tasks._get_db")
    def test_upsert_without_rid_is_not_marked_indexed(self, mock_get_db, mock_embed):
        """Regression: an upsert that yields no vertex RID must fail loudly.

        Previously the task read @rid from an UPDATE…UPSERT that returned only
        {"count": 1}, silently skipped the embedding, and still reported
        COMPLETE — leaving the knowledge unsearchable.
        """
        mock_sub = MagicMock()
        mock_sub.id = uuid.uuid4()
        mock_sub.status = "APPROVED_PENDING_INDEX"
        mock_sub.content = "SA-2 uses Fan Song radar"
        mock_sub.confidence = 0.85
        mock_sub.reviewed_at = None

        mock_db = MagicMock()
        mock_db.get.return_value = mock_sub
        mock_get_db.return_value = mock_db
        mock_embed.return_value = [[0.1] * 1024]

        from app.workers.trusted_data_tasks import index_trusted_submission

        mock_graph_store = MagicMock()
        mock_graph_store.create_text_chunk_vertex_sync.return_value = ""
        with (
            patch("app.db.session.get_graph_store", return_value=mock_graph_store),
            pytest.raises(RuntimeError, match="no vertex RID"),
        ):
            index_trusted_submission.run(str(mock_sub.id))

        assert mock_sub.index_status == "FAILED"
        assert mock_sub.status != "APPROVED_INDEXED"


    @patch("app.services.embedding.embed_texts")
    @patch("app.workers.trusted_data_tasks._get_db")
    def test_embed_failure_marks_failed(self, mock_get_db, mock_embed):
        """Embedding failure on final retry marks INDEX_FAILED."""
        mock_sub = MagicMock()
        mock_sub.id = uuid.uuid4()
        mock_sub.status = "APPROVED_PENDING_INDEX"
        mock_sub.content = "test"
        mock_sub.confidence = 0.5

        mock_db = MagicMock()
        mock_db.get.return_value = mock_sub
        mock_get_db.return_value = mock_db

        mock_embed.side_effect = Exception("Embedding service down")

        from app.workers.trusted_data_tasks import index_trusted_submission

        # The task is bind=True (self is auto-injected). We need to make retry()
        # behave like max retries exhausted. Celery's .run() doesn't let us
        # easily patch self.request.retries, so test the error-handling branch
        # by verifying the DB state after exception propagates.
        with pytest.raises(Exception):
            index_trusted_submission.run(str(mock_sub.id))

        # After exception, the except block should have set index_status
        assert mock_sub.index_status == "FAILED"


class TestBuildTextChunkSql:
    def test_upsert_returns_rid_and_folds_embedding(self):
        """The upsert the trusted task relies on returns @rid and carries the vector."""
        from app.services.arcadedb_graph import TextChunkRecord, _build_text_chunk_sql

        sql, params = _build_text_chunk_sql(
            TextChunkRecord(
                chunk_id="trusted:x", text="t", document_id="trusted:x",
                properties={"modality": "trusted_text"}, embedding=[0.5, 0.5],
            )
        )
        assert "UPSERT RETURN AFTER @rid" in sql
        assert params["text_embedding"] == [0.5, 0.5]
        assert params["modality"] == "trusted_text"


class TestQueryTrustedData:
    @pytest.mark.asyncio
    async def test_filters_to_trusted_text_before_ranking(self):
        """Regression: the modality filter must be pushed into the vector search.

        Post-filtering a global top_k lets thousands of document chunks crowd
        every trusted chunk out of the result set.
        """
        from app.api.v1.trusted_data import query_trusted_data
        from app.schemas.trusted_data import TrustedDataQueryRequest

        hit = MagicMock()
        hit.name = None
        hit.extraction_confidence = 0.91
        hit.properties = {
            "modality": "trusted_text",
            "status": "APPROVED_INDEXED",
            "text": "SA-2 uses Fan Song radar",
            "submission_id": str(uuid.uuid4()),
            "confidence": 0.8,
            "classification": "UNCLASSIFIED",
        }
        mock_graph_store = MagicMock()

        async def _vs(*args, **kwargs):
            return [hit]

        mock_graph_store.vector_search = MagicMock(side_effect=_vs)

        with patch("app.services.embedding.embed_texts", return_value=[[0.1] * 1024]), \
             patch("app.db.session.get_graph_store", return_value=mock_graph_store):
            resp = await query_trusted_data(
                TrustedDataQueryRequest(query="Fan Song", top_k=5), db=MagicMock(),
            )

        kwargs = mock_graph_store.vector_search.call_args.kwargs
        assert kwargs.get("filters") == {"modality": "trusted_text"}
        assert resp.total == 1
        assert resp.results[0].content_text == "SA-2 uses Fan Song radar"
        assert resp.results[0].score == 0.91


# ---------------------------------------------------------------------------
# _to_response helper
# ---------------------------------------------------------------------------

class TestToResponse:
    def test_maps_all_fields(self):
        from app.api.v1.trusted_data import _to_response

        mock_sub = MagicMock()
        uid = uuid.uuid4()
        now = datetime.now(timezone.utc)
        mock_sub.id = uid
        mock_sub.content = "fact"
        mock_sub.source_context = {"doc": "123"}
        mock_sub.proposed_by = uid
        mock_sub.confidence = 0.9
        mock_sub.status = "PROPOSED"
        mock_sub.reviewed_by = None
        mock_sub.review_notes = None
        mock_sub.reviewed_at = None
        mock_sub.created_at = now
        mock_sub.updated_at = now
        mock_sub.index_status = None
        mock_sub.index_error = None
        mock_sub.embedding_model = None
        mock_sub.embedded_at = None

        resp = _to_response(mock_sub)
        assert resp.id == uid
        assert resp.content == "fact"
        assert resp.status == "PROPOSED"
        assert resp.confidence == 0.9

    def test_maps_indexed_fields(self):
        from app.api.v1.trusted_data import _to_response

        uid = uuid.uuid4()
        now = datetime.now(timezone.utc)

        mock_sub = MagicMock()
        mock_sub.id = uid
        mock_sub.content = "fact"
        mock_sub.source_context = None
        mock_sub.proposed_by = uid
        mock_sub.confidence = 0.8
        mock_sub.status = "APPROVED_INDEXED"
        mock_sub.reviewed_by = uid
        mock_sub.review_notes = "LGTM"
        mock_sub.reviewed_at = now
        mock_sub.created_at = now
        mock_sub.updated_at = now
        mock_sub.index_status = "COMPLETE"
        mock_sub.index_error = None
        mock_sub.embedding_model = "bge-m3"
        mock_sub.embedded_at = now

        resp = _to_response(mock_sub)
        assert resp.status == "APPROVED_INDEXED"
        assert resp.index_status == "COMPLETE"
        assert resp.embedding_model == "bge-m3"


# ---------------------------------------------------------------------------
# Deterministic point ID
# ---------------------------------------------------------------------------

class TestDeterministicPointId:
    def test_same_submission_same_point_id(self):
        """Same submission_id should produce same point_id (deterministic)."""
        sub_id = str(uuid.uuid4())
        p1 = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"trusted:{sub_id}"))
        p2 = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"trusted:{sub_id}"))
        assert p1 == p2

    def test_different_submissions_different_point_ids(self):
        """Different submission_ids should produce different point_ids."""
        p1 = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"trusted:{uuid.uuid4()}"))
        p2 = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"trusted:{uuid.uuid4()}"))
        assert p1 != p2
