import json
import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import pytest

from memorg.mcp.server import MemorgMCP
from memorg.models import MatchType, SearchResult, SearchScope

def test_mcp_import():
    """Test that the MCP server can be imported."""
    try:
        from memorg.mcp.server import MemorgMCP
        assert MemorgMCP is not None
    except ImportError as e:
        pytest.fail(f"Failed to import MemorgMCP: {e}")

def test_mcp_initialization():
    """Test that the MCP server can be initialized."""
    try:
        from memorg.mcp.server import MemorgMCP
        mcp = MemorgMCP()
        assert mcp is not None
        assert mcp.mcp is not None
    except Exception as e:
        pytest.fail(f"Failed to initialize MemorgMCP: {e}")

# Tool behaviour, with a mocked MemorgSystem (no OpenAI or disk access).

_NOW = datetime(2026, 1, 2, 3, 4, 5)
_EXPECTED_TOOLS = {
    "create_session",
    "start_conversation",
    "add_exchange",
    "search_context",
    "get_memory_usage",
    "optimize_context",
}


@pytest.fixture
def server():
    server = MemorgMCP()
    server.system = AsyncMock()
    return server


async def _call(server, name, **arguments):
    """Call a tool through FastMCP and decode its JSON text result."""
    (content,) = await server.mcp.call_tool(name, arguments)
    return json.loads(content.text)


async def test_registers_the_six_tools(server):
    names = {tool.name for tool in await server.mcp.list_tools()}
    assert names == _EXPECTED_TOOLS


async def test_create_session(server):
    server.system.create_session.return_value = SimpleNamespace(
        id="s1", created_at=_NOW, user_id="u1", system_config={"max_tokens": 10}
    )
    result = await _call(server, "create_session", user_id="u1", config={"max_tokens": 10})
    server.system.create_session.assert_awaited_once_with("u1", {"max_tokens": 10})
    assert result == {
        "session_id": "s1",
        "created_at": _NOW.isoformat(),
        "user_id": "u1",
        "system_config": {"max_tokens": 10},
    }


async def test_start_conversation(server):
    server.system.start_conversation.return_value = SimpleNamespace(
        id="c1", created_at=_NOW, title="Title", summary="Summary"
    )
    result = await _call(server, "start_conversation", session_id="s1")
    server.system.start_conversation.assert_awaited_once_with("s1")
    assert result == {
        "conversation_id": "c1",
        "created_at": _NOW.isoformat(),
        "title": "Title",
        "summary": "Summary",
    }


async def test_add_exchange(server):
    server.system.add_exchange.return_value = SimpleNamespace(
        id="e1",
        created_at=_NOW,
        user_message=SimpleNamespace(raw_content="hi"),
        system_message=SimpleNamespace(raw_content="hello"),
        importance_score=0.5,
    )
    result = await _call(server, "add_exchange", topic_id="t1", user_message="hi", system_message="hello")
    server.system.add_exchange.assert_awaited_once_with("t1", "hi", "hello")
    assert result == {
        "exchange_id": "e1",
        "created_at": _NOW.isoformat(),
        "user_message": "hi",
        "system_message": "hello",
        "importance_score": 0.5,
    }


async def test_search_context(server):
    server.system.search_context.return_value = [
        SearchResult(entity=SimpleNamespace(content="some text"), score=0.9, match_type=MatchType.SEMANTIC),
        SearchResult(entity=SimpleNamespace(title="A topic"), score=0.4, match_type=MatchType.KEYWORD),
    ]
    result = await _call(server, "search_context", query="q", scope="TOPIC", max_results=5)
    server.system.search_context.assert_awaited_once_with("q", SearchScope.TOPIC, 5)
    assert result == {
        "query": "q",
        "results": [
            {
                "id": None,
                "entity_type": "unknown",
                "score": 0.9,
                "content": "some text",
                "type": "semantic",
            },
            {
                "id": None,
                "entity_type": "unknown",
                "score": 0.4,
                "content": "A topic",
                "type": "keyword",
            },
        ],
        "total_results": 2,
    }


async def test_search_context_returns_readable_text_for_dict_entities(server):
    """search_context entities are dicts; never str() the stored record."""
    server.system.search_context.return_value = [
        SearchResult(
            entity={
                "id": "e1",
                "user_message": {
                    "raw_content": "my cat is called Miso",
                    "embedding": [0.1, 0.2],
                },
                "system_message": {
                    "raw_content": "Miso is a lovely name",
                    "embedding": [0.1, 0.2],
                },
                "embedding": [0.1, 0.2],
            },
            score=0.9,
            match_type=MatchType.KEYWORD,
        ),
        SearchResult(
            entity={
                "id": "t1",
                "title": "Pets",
                "summary": "About the cat",
                "exchanges": [{"embedding": [0.1]}],
                "embedding": [0.1],
            },
            score=0.4,
            match_type=MatchType.KEYWORD,
        ),
    ]
    result = await _call(server, "search_context", query="cat")
    first, second = result["results"]
    assert first["id"] == "e1"
    assert first["entity_type"] == "exchange"
    assert "my cat is called Miso" in first["content"]
    assert "Miso is a lovely name" in first["content"]
    assert second["id"] == "t1"
    assert second["entity_type"] == "topic"
    assert "Pets" in second["content"]
    assert "embedding" not in json.dumps(result)


async def test_search_context_stored_exchange_has_no_embedding(tmp_path):
    from memorg.llm import LLMClient
    from memorg.main import MemorgSystem
    from memorg.storage.sqlite_storage import SQLiteStorageAdapter
    from memorg.vector_store.usearch_vector_store import USearchVectorStore

    class FakeProvider(LLMClient):
        async def embed(self, text, *, model):
            return [1.0] + [0.0] * 7

        async def chat(self, messages, *, model, json_mode=False):
            return "{}" if json_mode else "summary"

    db_path = str(tmp_path / "mcp-search.db")
    system = MemorgSystem(
        storage=SQLiteStorageAdapter(db_path),
        vector_store=USearchVectorStore(db_path, vector_dim=8),
        llm_client=FakeProvider(),
        embedding_dim=8,
    )
    server = MemorgMCP(db_path=db_path)
    server.system = system

    session = await _call(server, "create_session", user_id="u1", config={})
    conversation = await _call(
        server, "start_conversation", session_id=session["session_id"]
    )
    topic = await system.context_store.create_topic(
        conversation["conversation_id"], "Pets"
    )
    exchange = await _call(
        server,
        "add_exchange",
        topic_id=topic.id,
        user_message="my cat is called Miso",
        system_message="Miso is a lovely name",
    )

    result = await _call(server, "search_context", query="cat Miso")
    assert result["total_results"] >= 1
    contents = [item["content"] for item in result["results"]]
    assert any("my cat is called Miso" in content for content in contents)
    assert exchange["exchange_id"] in [item["id"] for item in result["results"]]
    assert "embedding" not in json.dumps(result)


async def test_search_context_unknown_scope_falls_back_to_all(server):
    server.system.search_context.return_value = []
    result = await _call(server, "search_context", query="q", scope="BOGUS")
    server.system.search_context.assert_awaited_once_with("q", SearchScope.ALL, 10)
    assert result == {"query": "q", "results": [], "total_results": 0}


async def test_get_memory_usage_fills_missing_keys_with_zero(server):
    server.system.get_memory_usage.return_value = {"total_tokens": 7, "vector_count": 2}
    result = await _call(server, "get_memory_usage")
    assert result == {
        "total_tokens": 7,
        "active_items": 0,
        "compressed_items": 0,
        "vector_count": 2,
        "index_size": 0,
    }


async def test_optimize_context(server):
    server.system.optimize_context.return_value = "short"
    result = await _call(server, "optimize_context", content="a longer text", max_tokens=3)
    server.system.optimize_context.assert_awaited_once_with("a longer text", [], 3)
    assert result == {
        "optimized_content": "short",
        "original_length": len("a longer text"),
        "optimized_length": len("short"),
    }


async def test_system_errors_propagate(server):
    server.system.start_conversation.side_effect = RuntimeError("storage down")
    with pytest.raises(Exception, match="storage down"):
        await server.mcp.call_tool("start_conversation", {"session_id": "s1"})


def test_run_sets_host_port_only_for_sse():
    server = MemorgMCP()
    default_host = server.mcp.settings.host
    default_port = server.mcp.settings.port
    server.mcp.run = MagicMock()

    server.run(transport="stdio", host="0.0.0.0", port=9999)
    assert server.mcp.settings.host == default_host
    assert server.mcp.settings.port == default_port
    server.mcp.run.assert_called_once_with(transport="stdio")

    server.mcp.run.reset_mock()
    server.run(transport="sse", host="0.0.0.0", port=4123)
    assert server.mcp.settings.host == "0.0.0.0"
    assert server.mcp.settings.port == 4123
    server.mcp.run.assert_called_once_with(transport="sse")


def test_cli_stdio_writes_only_to_stderr(monkeypatch, capsys, tmp_path):
    import memorg.mcp.cli as mcp_cli

    server_cls = MagicMock()
    basic_config = MagicMock()
    monkeypatch.setattr(mcp_cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(mcp_cli, "MemorgMCP", server_cls)
    monkeypatch.setattr(mcp_cli.logging, "basicConfig", basic_config)
    monkeypatch.setattr(
        sys, "argv", ["memorg-mcp", "--db-path", str(tmp_path / "cli.db")]
    )

    mcp_cli.main()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Starting Memorg MCP server (stdio)" in captured.err
    assert basic_config.call_args.kwargs["stream"] is sys.stderr
    assert basic_config.call_args.kwargs["force"] is True
    server_cls.return_value.run.assert_called_once_with(
        transport="stdio", host="127.0.0.1", port=3000
    )


async def test_memorg_mcp_stdio_subprocess_lists_exact_six_tools(tmp_path):
    db_file = tmp_path / "stdio-test.db"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "memorg.mcp.cli", "--transport", "stdio", "--db-path", str(db_file)],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            names = {tool.name for tool in result.tools}
            assert names == _EXPECTED_TOOLS
