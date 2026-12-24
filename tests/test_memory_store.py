"""Tests for memorg.memory.store.HierarchicalMemoryStore against a temporary SQLite file."""

import sqlite3
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from memorg.memory.core import MemoryItem, MemoryQuery, MemoryScope, MemoryType
from memorg.memory.store import HierarchicalMemoryStore
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import USearchVectorStore

_NOW = datetime(2026, 1, 2, 3, 4, 5)


@pytest.fixture
def store(tmp_path):
    storage = SQLiteStorageAdapter(str(tmp_path / "memorg.db"))
    return HierarchicalMemoryStore(storage, AsyncMock(), openai_client=None)


def _item(item_id, item_type, content="", parent_id=None, **kwargs):
    return MemoryItem(
        id=item_id,
        type=item_type,
        content=content,
        metadata=kwargs.pop("metadata", {}),
        created_at=_NOW,
        updated_at=_NOW,
        parent_id=parent_id,
        **kwargs,
    )


@pytest.mark.parametrize("item_type", list(MemoryType))
async def test_store_retrieve_round_trip(store, item_type):
    item = _item(
        "item-1", item_type, "some content", parent_id="parent-1",
        metadata={"title": "A title"}, tags=["a", "b"], importance_score=0.25,
    )
    assert await store.store(item) == "item-1"

    loaded = await store.retrieve("item-1")
    assert loaded.id == "item-1"
    assert loaded.type == item_type
    assert loaded.content == "some content"
    assert loaded.parent_id == "parent-1"
    assert loaded.tags == ["a", "b"]
    assert loaded.importance_score == 0.25
    assert loaded.metadata["title"] == "A title"
    assert loaded.created_at == _NOW


async def test_retrieve_missing_returns_none(store):
    assert await store.retrieve("missing") is None


async def test_exchange_with_embedding_is_added_to_vector_store(store):
    await store.store(_item("ex-1", MemoryType.EXCHANGE, "hi", parent_id="t-1", embedding=[0.1, 0.2]))
    store.vector_store.add_vector.assert_awaited_once_with(
        "ex-1", [0.1, 0.2],
        metadata={"text_content": "hi", "type": "exchange", "parent_id": "t-1"},
    )


async def test_update(store):
    await store.store(_item("t-1", MemoryType.TOPIC, "content", metadata={"title": "Old"}))

    assert await store.update("t-1", {"importance_score": 0.9, "tags": ["x"], "colour": "red"})

    loaded = await store.retrieve("t-1")
    assert loaded.importance_score == 0.9
    assert loaded.tags == ["x"]
    assert loaded.metadata == {"title": "Old", "colour": "red"}
    assert loaded.updated_at > _NOW


async def test_update_missing_returns_false(store):
    assert await store.update("missing", {"importance_score": 1.0}) is False


async def test_delete(store):
    await store.store(_item("d-1", MemoryType.DOCUMENT, "doc"))
    await store.store(_item("t-1", MemoryType.TOPIC, "topic"))

    assert await store.delete("t-1") is True
    assert await store.retrieve("t-1") is None
    assert await store.retrieve("d-1") is not None
    assert await store.delete("t-1") is False
    assert await store.delete("missing") is False


async def test_delete_removes_vector_and_stored_text(tmp_path):
    db_path = str(tmp_path / "memorg.db")
    vector_store = USearchVectorStore(db_path, vector_dim=4)
    real_store = HierarchicalMemoryStore(
        SQLiteStorageAdapter(db_path), vector_store, openai_client=None
    )
    embedding = [1.0, 0.0, 0.0, 0.0]
    await real_store.store(_item(
        "ex-1", MemoryType.EXCHANGE, "secret text", embedding=embedding,
    ))
    assert [r["id"] for r in await vector_store.search_nearest(embedding, 5)] == ["ex-1"]

    assert await real_store.delete("ex-1") is True

    assert await real_store.retrieve("ex-1") is None
    with sqlite3.connect(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM vector_metadata WHERE string_id = ?", ("ex-1",)
        ).fetchone()[0]
    assert count == 0
    assert await vector_store.search_nearest(embedding, 5) == []


async def test_parent_and_children(store):
    await store.store(_item("conv-1", MemoryType.CONVERSATION, "conversation"))
    await store.store(_item("topic-1", MemoryType.TOPIC, "first", parent_id="conv-1"))
    await store.store(_item("topic-2", MemoryType.TOPIC, "second", parent_id="conv-1"))
    await store.store(_item("note-1", MemoryType.CUSTOM, "note", parent_id="conv-1"))
    await store.store(_item("ex-1", MemoryType.EXCHANGE, "exchange", parent_id="topic-1"))

    children = await store.get_children("conv-1")
    assert sorted(child.id for child in children) == ["note-1", "topic-1", "topic-2"]

    topics = await store.get_children("conv-1", MemoryType.TOPIC)
    assert sorted(child.id for child in topics) == ["topic-1", "topic-2"]

    assert await store.get_children("ex-1") == []

    parent = await store.get_parent("ex-1")
    assert parent.id == "topic-1"
    assert (await store.get_parent(parent.id)).id == "conv-1"
    assert await store.get_parent("conv-1") is None


async def test_keyword_search_finds_content(store):
    await store.store(_item("t-1", MemoryType.TOPIC, "quarterly budget review"))
    await store.store(_item("t-2", MemoryType.TOPIC, "holiday plans"))

    results = await store.search(MemoryQuery(text="budget", scope=MemoryScope.GLOBAL))

    assert [(r.item.id, r.match_type) for r in results] == [("t-1", "keyword")]
