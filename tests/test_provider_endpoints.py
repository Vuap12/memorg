"""Exercise both entry points with synthetic endpoints and local indexes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import openai
import pytest

import memorg.cli as cli
from memorg.llm import OpenAIClient
from memorg.mcp.server import MemorgMCP
from memorg.model_config import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_MODEL
from memorg.vector_store.usearch_vector_store import EmbeddingDimensionMismatch


@pytest.fixture
def providers(monkeypatch, tmp_path, mock_openai_client):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    for name in (
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "MEMORG_LLM_PROVIDER",
        "MEMORG_CHAT_MODEL", "MEMORG_EMBEDDING_MODEL", "MEMORG_EMBEDDING_DIM",
        "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("AsyncOpenAI", "AsyncAzureOpenAI"):
        monkeypatch.setattr(openai, name, Mock(return_value=mock_openai_client))
    return mock_openai_client


def azure(monkeypatch):
    monkeypatch.setenv("MEMORG_LLM_PROVIDER", "azure")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-azure")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "test-version")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-slot")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "embed-slot")


def test_default_openai_and_explicit_key(providers, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    app = cli.MemorgCLI("explicit")
    openai.AsyncOpenAI.assert_called_once_with(api_key="explicit", base_url=None)
    assert app.client is providers
    assert (app.system.chat_model, app.system.embedding_model) == (
        DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_MODEL
    )


async def test_azure_cli_uses_separate_deployments(providers, monkeypatch):
    azure(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("MEMORG_EMBEDDING_DIM", "3")
    monkeypatch.setattr(cli.MemorgCLI, "chat", AsyncMock())
    await cli.main()
    cli.MemorgCLI.chat.assert_awaited_once()
    openai.AsyncAzureOpenAI.assert_called_once_with(
        api_key="test-azure", azure_endpoint="https://example.invalid", api_version="test-version"
    )
    openai.AsyncOpenAI.assert_not_called()

    system = cli.MemorgCLI(None).system
    providers.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
    )
    await system.llm.embed("note", model=system.embedding_model)
    await system.llm.chat([], model=system.chat_model)
    assert providers.embeddings.create.await_args.kwargs["model"] == "embed-slot"
    assert providers.chat.completions.create.await_args.kwargs["model"] == "chat-slot"
    assert system.context_store.vector_store.index.ndim == 3


async def test_compatible_mcp_uses_configured_index(providers, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-compatible")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MEMORG_CHAT_MODEL", "chat-local")
    monkeypatch.setenv("MEMORG_EMBEDDING_MODEL", "embed-local")
    monkeypatch.setenv("MEMORG_EMBEDDING_DIM", "8")
    server = MemorgMCP()
    await server.initialize_system()
    openai.AsyncOpenAI.assert_called_once_with(
        api_key="test-compatible", base_url="http://localhost:11434/v1"
    )
    assert server.system.chat_model == "chat-local"
    assert server.system.embedding_model == "embed-local"
    assert server.system.context_store.vector_store.index.ndim == 8
    monkeypatch.setenv("MEMORG_EMBEDDING_DIM", "4")
    with pytest.raises(EmbeddingDimensionMismatch, match="8-dim"):
        await MemorgMCP().initialize_system()


async def test_injected_client_skips_env_provider(providers, monkeypatch):
    monkeypatch.setenv("MEMORG_LLM_PROVIDER", "invalid")
    client = OpenAIClient(providers)
    server = MemorgMCP(llm_client=client)
    await server.initialize_system()
    assert server.system.llm is client
    assert cli.MemorgCLI(None, llm_client=client).system.llm is client
    openai.AsyncAzureOpenAI.assert_not_called()
    openai.AsyncOpenAI.assert_not_called()


@pytest.mark.parametrize("name,value", [
    ("MEMORG_LLM_PROVIDER", "other"),
    ("MEMORG_EMBEDDING_DIM", "0"),
    ("MEMORG_EMBEDDING_DIM", "invalid"),
    ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", " "),
    ("AZURE_OPENAI_API_KEY", ""),
])
def test_bad_endpoint_config_precedes_storage(providers, monkeypatch, tmp_path, name, value):
    azure(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name) as exc:
        cli.MemorgCLI("unused")
    assert "test-azure" not in str(exc.value)
    assert not (tmp_path / "memorg.db").exists()
    openai.AsyncAzureOpenAI.assert_not_called()
    openai.AsyncOpenAI.assert_not_called()


async def test_cli_still_reports_missing_key(providers, capsys):
    await cli.main()
    assert "Please set OPENAI_API_KEY environment variable" in capsys.readouterr().out
    openai.AsyncOpenAI.assert_not_called()
