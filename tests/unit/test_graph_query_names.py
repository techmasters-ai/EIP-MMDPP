"""Type and relationship names go into ArcadeDB SQL as text, so only bare identifiers may.

A query profile's names come from its author; crafted ones changed the query (a type filter
``X'] OR 1 = 1 OR entity_type IN ['X`` let every type through)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.schemas.query_profiles import QueryProfileDefinition, QueryProfileStep
from app.services.arcadedb_graph import ArcadeDBGraphStore

pytestmark = pytest.mark.unit

BAD = ["X'] OR 1 = 1 OR entity_type IN ['X", "CUES') .out('", "A B", "1A", "A`", "", "CUES\n"]
STEP = {"direction": "out", "rel_types": ["CUES"]}


def _store():
    client = MagicMock()
    client.query = AsyncMock(return_value=[{"node_type": "RADAR_SYSTEM"}])
    client.query_sync = MagicMock(return_value=[])
    store = ArcadeDBGraphStore(client=client, database="testdb")
    store._resolve_rid = AsyncMock(return_value="#37:4")
    return store, client


@pytest.mark.parametrize("bad", BAD)
async def test_the_store_refuses_a_name_that_is_not_an_identifier(bad):
    store, client = _store()
    calls = [
        lambda: store.get_directed_traversal("#37:4", [{**STEP, "rel_types": [bad]}]),
        lambda: store.get_directed_traversal("#37:4", [STEP], ["RADAR_SYSTEM", bad]),
        lambda: store.get_neighborhood("#37:4", 1, [bad]),
        lambda: store.get_neighborhood_graph("#37:4", 1, [bad]),
        lambda: store.fulltext_search("fan song", [bad]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="not a valid type name"):
            await call()
    with pytest.raises(ValueError, match="not a valid type name"):
        store.fulltext_search_sync("fan song", [bad])
    assert all("SELECT @type" in c.args[2] for c in client.query.await_args_list)
    client.query_sync.assert_not_called()


async def test_ordinary_names_still_work():
    store, client = _store()
    await store.get_directed_traversal("#37:4", [STEP], ["RADAR_SYSTEM"])
    await store.get_neighborhood("#37:4", 1, ["VARIANT_OF", "CUES"])
    await store.fulltext_search("fan song", ["RADAR_SYSTEM"])
    sent = [c.args[2] for c in client.query.await_args_list]
    assert any("both('VARIANT_OF', 'CUES')" in s for s in sent)


@pytest.mark.parametrize("bad", ["X'] OR 1 = 1 OR entity_type IN ['X", "A B", "1A"])
def test_a_profile_with_such_a_name_is_refused(bad):
    with pytest.raises(ValidationError):
        QueryProfileStep(rel_types=[bad])
    for field in ("target_entity_types", "root_entity_types"):
        with pytest.raises(ValidationError):
            QueryProfileDefinition(id="a", label="a", traversals=[{"steps": [STEP]}],
                                   **{field: [bad]})
