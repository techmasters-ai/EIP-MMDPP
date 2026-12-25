"""The MATCH that query-profile traversals run (``get_directed_traversal``).

ArcadeDB evaluates ``while:`` at every vertex to decide whether to walk on, the start vertex
(depth 0) included. ``while: ($depth >= 1 AND ...)`` is false there, so the walk never left the
root and every traversal returned the root itself, which the caller then dropped."""

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.arcadedb_graph import ArcadeDBGraphStore

pytestmark = pytest.mark.unit


async def _match_sql(steps, target_entity_types=None) -> str:
    client = MagicMock()
    client.query = AsyncMock(return_value=[{"node_type": "RADAR_SYSTEM"}])
    store = ArcadeDBGraphStore(client=client, database="testdb")
    store._resolve_rid = AsyncMock(return_value="#37:4")
    await store.get_directed_traversal("#37:4", steps, target_entity_types)
    return client.query.await_args_list[-1].args[2]


def _alias(sql: str, name: str) -> str:
    return re.search(r"\{as: " + name + r"\b[^}]*\}", sql).group(0)


async def test_single_hop_has_no_depth_rule():
    sql = await _match_sql([{"direction": "out", "rel_types": ["ASSOCIATED_WITH"]}])
    assert ".out('ASSOCIATED_WITH') {as: step0}" in sql
    assert "while" not in sql and "$depth" not in sql


async def test_variable_depth_walks_from_the_root_and_filters_by_depth():
    sql = await _match_sql(
        [{"direction": "in", "rel_types": ["CUES"], "min_hops": 2, "max_hops": 3}])
    assert _alias(sql, "step0") == "{as: step0, while: ($depth < 3), where: ($depth >= 2)}"


async def test_the_type_filter_joins_the_depth_filter_in_one_where():
    sql = await _match_sql(
        [{"direction": "out", "rel_types": ["CUES"], "min_hops": 1, "max_hops": 2}],
        ["RADAR_SYSTEM", "MISSILE_SYSTEM"])
    alias = _alias(sql, "step0")
    assert alias.count("where:") == 1
    assert "$depth >= 1 AND entity_type IN ['RADAR_SYSTEM', 'MISSILE_SYSTEM']" in alias


async def test_only_the_last_step_carries_the_type_filter():
    sql = await _match_sql(
        [{"direction": "out", "rel_types": ["CUES"]}, {"direction": "in", "rel_types": ["CUES"]}],
        ["RADAR_SYSTEM"])
    assert "{as: step0}" in sql
    assert _alias(sql, "step1") == "{as: step1, where: (entity_type IN ['RADAR_SYSTEM'])}"
