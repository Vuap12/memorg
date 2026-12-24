# Configuration

Memorg has very few required knobs: an OpenAI key and a database path. Everything else is wired in code when constructing `MemorgSystem` or its component strategies.

## Environment Variables

| Variable | Required | Read by | Notes |
|----------|----------|---------|-------|
| `OPENAI_API_KEY` | Yes | CLI, MCP server | The CLI loads `.env` via `python-dotenv`; exits with a message if missing. |
| `MEMORG_DB_PATH` | No | CLI, MCP server | Database path, default `memorg.db`. For `memorg-mcp` it is the default of `--db-path`; the flag wins. |
| `MEMORG_LOG_LEVEL` | No | CLI, MCP server | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` (any case), default `INFO`. An unknown value logs a warning and uses `INFO`. For `memorg-mcp` it is the default of `--log-level`; the flag wins. |

Both CLIs load `.env` from the working directory when they start (in `main()`, not when memorg is imported), so any variables defined there are picked up automatically.

```
# .env
OPENAI_API_KEY=sk-...
```

If you are embedding Memorg as a library, the OpenAI key is whatever you pass to `AsyncOpenAI(...)`. The library itself does not read environment variables.

## Database Paths

The two storage backends share a base path.

```python
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import USearchVectorStore

storage = SQLiteStorageAdapter("memorg.db")
vector_store = USearchVectorStore("memorg.db")
```

- `SQLiteStorageAdapter(db_path)` creates the SQLite file at `db_path` and initializes the four collections (`sessions`, `conversations`, `topics`, `exchanges`) plus FTS5 mirrors.
- `USearchVectorStore(db_path, vector_dim=1536)` uses the same SQLite file for vector metadata, and writes a sibling `.usearch` index alongside it (`memorg.usearch` for `memorg.db`).

In-memory mode is useful for tests:

```python
storage = SQLiteStorageAdapter(":memory:")
```

## Models

`MemorgSystem` takes the chat model, the embedding model and the embedding size as arguments. The defaults are the values memorg has always used.

| Argument | Default | Used for |
|----------|---------|----------|
| `chat_model` | `gpt-4o-mini` | summaries, entity extraction, token optimization, CLI replies, and choosing the tiktoken tokenizer |
| `embedding_model` | `text-embedding-ada-002` | embeddings for exchanges, memory items and search queries |
| `embedding_dim` | the vector store's `vector_dim` | checked against the vector store; must match the embedding model's output size |

```python
from openai import AsyncOpenAI
from memorg.main import MemorgSystem
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import USearchVectorStore

system = MemorgSystem(
    storage=SQLiteStorageAdapter("memorg.db"),
    vector_store=USearchVectorStore("memorg.db", vector_dim=1536),
    openai_client=AsyncOpenAI(),
    chat_model="gpt-4.1-mini",
    embedding_model="text-embedding-3-small",  # 1536 dimensions
    embedding_dim=1536,
)
```

If tiktoken does not know `chat_model`, memorg counts tokens with the `o200k_base` encoding.

An existing `.usearch` index keeps the dimension it was built with. Opening it with a different `vector_dim` raises `EmbeddingDimensionMismatch` (a `ValueError`) instead of mixing vector sizes; use a new `db_path` when you switch to an embedding model with another size. Passing an `embedding_dim` that differs from the vector store's `vector_dim` raises `ValueError` too.

## Session Configuration

Sessions carry an opaque `system_config` dict that the application can use to record per-session preferences. Memorg itself does not interpret these fields — they are stored as JSON alongside the session.

```python
session = await system.create_session("user123", {
    "max_tokens": 4096,
    "workflow": "chat",
    "preferences": {"language": "en"},
})
```

## Component Overrides

`MemorgSystem.__init__` wires defaults for the four cooperating components. To override them, instantiate the component yourself and use its protocol directly.

### Context Manager

```python
from memorg.context_manager import (
    ContextManager,
    RecencyWeightedStrategy,
    ExtractiveSummarization,
    WorkingMemory,
)

context_manager = ContextManager(
    prioritization_strategy=RecencyWeightedStrategy(),
    compression_strategy=ExtractiveSummarization(openai_client),
    working_memory=WorkingMemory(capacity=8192),  # default in MemorgSystem is 4096
)
```

### Retrieval System

```python
from memorg.retrieval import (
    RetrievalSystem,
    SimpleQueryProcessor,
    MultiFactorScorer,
)

retrieval = RetrievalSystem(
    query_processor=SimpleQueryProcessor(openai_client),
    relevance_scorer=MultiFactorScorer(),
)
```

### Window Optimizer

```python
from memorg.window_optimizer import (
    ContextWindowOptimizer,
    ProgressiveSummarization,
    TokenOptimizer,
)

window_optimizer = ContextWindowOptimizer(
    summarization_strategy=ProgressiveSummarization(openai_client),
    token_optimization_strategy=TokenOptimizer(openai_client=openai_client),
)
```

`MemorgSystem` constructs the above with default strategies; if you need custom ones, build your own `MemorgSystem` subclass or instantiate `ContextStore`, `ContextManager`, etc. directly.

## CLI Flags

The interactive CLI itself does not accept flags beyond standard Python interpreter behaviour — it reads `OPENAI_API_KEY` from the environment and writes to `MEMORG_DB_PATH`, or `memorg.db` in the current directory when that is unset.

The MCP server is fully configurable from the command line:

```bash
memorg-mcp \
  --host 127.0.0.1 \
  --port 3000 \
  --db-path ./data/memorg.db \
  --log-level DEBUG
```

See [memorg-mcp options](../reference/cli.md#memorg-mcp) for the full list.

## Logging

`MemorgSystem` configures Python's `logging` at import-time:

- Level: `INFO`
- Handlers: rotating to `memorg.log` in the working directory **and** stdout

Override before importing `memorg.main` to use your own configuration (for example, in a larger application that already configures logging).

The MCP server CLI also accepts `--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}`.

User ids and query text are not logged at `INFO` level. `DEBUG` logs may
contain user content (ids, queries and retrieved context), so treat debug
log files as personal data and do not enable `DEBUG` in production unless
you need it.
