"""Erasure (forget_*) and retention: deleted data must be gone from every store.

Uses a real SQLite database and USearch index in a temporary directory and a
deterministic fake model provider, so no network or API key is needed.
"""

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from memorg import MemorgSystem, RetentionPolicy
from memorg.llm import LLMClient
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import USearchVectorStore

DIM = 16


class FakeProvider(LLMClient):
    async def embed(self, text, *, model):
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255.0 + 0.01 for b in digest[:DIM]]

    async def chat(self, messages, *, model, json_mode=False):
        return "[]" if json_mode else "summary"


@pytest.fixture
def system(tmp_path):
    db = str(tmp_path / "mem.db")
    return MemorgSystem(
        storage=SQLiteStorageAdapter(db),
        vector_store=USearchVectorStore(db, vector_dim=DIM),
        llm_client=FakeProvider(),
    )


async def _conversation(system, session_id, marker):
    conversation = await system.start_conversation(session_id)
    topic = await system.context_store.create_topic(conversation.id, f"topic {marker}")
    exchange = await system.add_exchange(topic.id, f"question {marker}", f"answer {marker}")
    note = await system.create_memory_item(f"note {marker}", "document", parent_id=topic.id)
    return conversation, topic, exchange, note


def _all_db_text(system):
    """Every row of every table in the database, as one string."""
    chunks = []
    with sqlite3.connect(system.context_store.storage.db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            for row in conn.execute(f'SELECT * FROM "{table}"'):
                chunks.append(repr(row))
    return "\n".join(chunks)


def _file_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def _vector_bytes(embedding):
    return np.array(embedding, dtype=np.float32).tobytes()


def _vector_rows(system, string_id):
    with sqlite3.connect(system.context_store.vector_store.db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM vector_metadata WHERE string_id = ?", (string_id,)
        ).fetchone()[0]


async def test_forget_conversation_removes_it_from_every_store(system):
    session = await system.create_session("alice", {})
    gone, gone_topic, gone_exchange, gone_note = await _conversation(system, session.id, "zebra-7781")
    kept, kept_topic, kept_exchange, kept_note = await _conversation(system, session.id, "otter-1203")
    vector_store = system.context_store.vector_store
    db_path = system.context_store.storage.db_path

    assert "zebra-7781" in _all_db_text(system)
    assert b"zebra-7781" in _file_bytes(db_path)
    assert _vector_bytes(gone_exchange.embedding) in _file_bytes(vector_store.index_path)

    report = await system.forget_conversation(gone.id)

    assert report.deleted["conversations"] == [gone.id]
    assert report.deleted["topics"] == [gone_topic.id]
    assert report.deleted["exchanges"] == [gone_exchange.id]
    assert report.deleted["custom_memory"] == [gone_note.id]
    assert report.vectors_removed == 1

    # SQLite: no row in any table (including FTS and embedded copies in the
    # session row) mentions the erased text, and the file itself does not
    # hold it in free pages.
    assert "zebra-7781" not in _all_db_text(system)
    assert b"zebra-7781" not in _file_bytes(db_path)
    for collection, row_id in [
        ("conversations", gone.id),
        ("topics", gone_topic.id),
        ("exchanges", gone_exchange.id),
        ("custom_memory", gone_note.id),
    ]:
        assert await system.context_store.storage.read(collection, row_id) is None
    session_row = await system.context_store.storage.read("sessions", session.id)
    assert [c["id"] for c in session_row["conversations"]] == [kept.id]

    # Vector store: metadata row gone, vector gone from the index file, and
    # search no longer returns it.
    assert _vector_rows(system, gone_exchange.id) == 0
    assert _vector_bytes(gone_exchange.embedding) not in _file_bytes(vector_store.index_path)
    hits = await vector_store.search_nearest(gone_exchange.embedding, 10)
    assert gone_exchange.id not in [h["id"] for h in hits]
    results = await system.search_context("zebra-7781")
    assert all("zebra-7781" not in str(r) for r in results)

    # The other conversation is untouched.
    assert "otter-1203" in _all_db_text(system)
    assert _vector_rows(system, kept_exchange.id) == 1
    assert await system.context_store.storage.read("custom_memory", kept_note.id) is not None


async def test_forget_user_removes_only_that_users_sessions(system):
    a1 = await system.create_session("alice", {})
    a2 = await system.create_session("alice", {})
    b = await system.create_session("bob", {})
    _, _, a1_ex, _ = await _conversation(system, a1.id, "heron-5521")
    _, _, a2_ex, _ = await _conversation(system, a2.id, "heron-5522")
    _, _, b_ex, _ = await _conversation(system, b.id, "badger-9090")

    report = await system.forget_user("alice")

    assert sorted(report.deleted["sessions"]) == sorted([a1.id, a2.id])
    assert report.vectors_removed == 2
    text = _all_db_text(system)
    assert "heron-552" not in text
    assert b"heron-552" not in _file_bytes(system.context_store.storage.db_path)
    assert _vector_rows(system, a1_ex.id) == 0 and _vector_rows(system, a2_ex.id) == 0
    assert "badger-9090" in text
    assert _vector_rows(system, b_ex.id) == 1
    assert await system.context_store.storage.query("sessions", {"user_id": "alice"}) == []


async def test_forget_session_and_unknown_ids(system):
    s = await system.create_session("carol", {})
    await _conversation(system, s.id, "lynx-4040")

    report = await system.forget_session(s.id)
    assert report.deleted["sessions"] == [s.id]
    assert "lynx-4040" not in _all_db_text(system)

    empty = await system.forget_session("no-such-session")
    assert empty.total == 0 and empty.vectors_removed == 0
    assert (await system.forget_user("nobody")).total == 0


async def test_apply_retention_erases_inactive_trees_only(system):
    old = await system.create_session("dave", {})
    await _conversation(system, old.id, "walrus-3131")
    recent = await system.create_session("erin", {})
    await _conversation(system, recent.id, "puffin-2424")

    # Everything was just written, so a 30-day policy evaluated 31 days from
    # now expires all of it, and one evaluated today expires nothing.
    policy = RetentionPolicy(max_age=timedelta(days=30))
    assert (await system.apply_retention(policy)).total == 0

    # Make the "erin" session look active in the future by touching it later.
    future = datetime.now(timezone.utc) + timedelta(days=31)
    row = await system.context_store.storage.read("sessions", recent.id)
    row["updated_at"] = future.isoformat()
    await system.context_store.storage.write("sessions", recent.id, row)

    report = await system.apply_retention(policy, now=future + timedelta(days=1))

    assert old.id in report.deleted["sessions"]
    assert recent.id not in report.deleted["sessions"]
    text = _all_db_text(system)
    assert "walrus-3131" not in text
    assert "puffin-2424" in text


async def test_apply_retention_uses_constructor_policy_and_requires_one(tmp_path):
    db = str(tmp_path / "p.db")
    system = MemorgSystem(
        storage=SQLiteStorageAdapter(db),
        vector_store=USearchVectorStore(db, vector_dim=DIM),
        llm_client=FakeProvider(),
        retention_policy=RetentionPolicy(max_age=timedelta(days=1)),
    )
    s = await system.create_session("fay", {})
    report = await system.apply_retention(now=datetime.now(timezone.utc) + timedelta(days=2))
    assert report.deleted["sessions"] == [s.id]

    system.retention_policy = None
    with pytest.raises(ValueError):
        await system.apply_retention()


def test_retention_policy_rejects_non_positive_age():
    with pytest.raises(ValueError):
        RetentionPolicy(max_age=timedelta(0))
