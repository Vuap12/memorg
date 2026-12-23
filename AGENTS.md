# AGENTS.md

Guidance for coding agents working on memorg. Humans should read [CONTRIBUTING.md](CONTRIBUTING.md) too.

memorg is an external memory layer for LLM applications: it stores sessions, conversations, topics and exchanges in SQLite, indexes them in a USearch vector store, and retrieves and trims context to fit a token budget. It ships a Python API, a CLI (`memorg`) and an MCP server (`memorg-mcp`).

## Commands

The project uses [Poetry](https://python-poetry.org/) (see `pyproject.toml`). CI (`.github/workflows/ci.yml`) runs `poetry run pytest` on Python 3.11 and 3.12; run it locally before you push.

```bash
poetry install                 # install with dev dependencies
poetry run pytest -v           # tests (testpaths=tests, asyncio_mode=auto)
poetry build                   # build the wheel, as .github/workflows/publish.yml does
```

No linter or formatter is configured. Match the style of the file you are editing and avoid reformatting unrelated code.

## Layout

```
src/memorg/
  main.py              MemorgSystem, the main entry point
  models.py            data models (Session, Conversation, Topic, Exchange, Entity, ...)
  context_store.py     persistence of the context hierarchy
  context_manager.py   context building
  retrieval.py         search and retrieval
  window_optimizer.py  fitting context into a token budget
  memory/              generic memory layer (MemoryItem, HierarchicalMemoryStore, GenericMemoryManager)
  storage/             storage adapters (SQLite)
  vector_store/        vector store adapters (USearch)
  mcp/                 MCP server and its CLI (memorg-mcp)
  cli.py, cli_entry.py the memorg CLI
tests/                 pytest suite; tests/conftest.py provides a mocked OpenAI client
examples/              runnable examples
documentation/         MkDocs site
```

## Conventions

- Tests must not call the OpenAI API: use the `mock_openai_client` fixture from `tests/conftest.py`.
- Tests that need storage should use temporary directories, not files in the working tree.
- Library modules should only use `logging.getLogger(__name__)`; logging configuration belongs in the CLIs (see #3).

## What not to touch

- `README.md` and claims in it.
- The version in `pyproject.toml` and `.github/workflows/publish.yml`; releases are cut by the maintainer.

## Picking work

Open issues labelled [`agent-ready`](https://github.com/neul-labs/memorg/issues?q=is%3Aopen+label%3Aagent-ready) name the files involved and have "Done when" criteria. All work is tracked on the public roadmap board: https://github.com/orgs/neul-labs/projects/1. Comment on the issue to claim it, and link it from your PR.
