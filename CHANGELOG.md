# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows the [versioning policy](#versioning) below.

## [Unreleased]

### Added
- The CLI and MCP server now support Azure OpenAI and OpenAI-compatible
  endpoints with configurable model names and embedding dimensions (#25).
- Project docs: CONTRIBUTING, SECURITY, `AGENTS.md` and an expanded
  documentation site (`documentation/`, MkDocs), with a link to the
  public roadmap board from CONTRIBUTING.
- `memorg.llm.LLMClient`, a provider interface with `embed()` and
  `chat()`, and `OpenAIClient`, its OpenAI implementation. Pass any
  implementation as `MemorgSystem(..., llm_client=...)` (also
  `MemorgCLI(..., llm_client=...)` and `MemorgMCP(..., llm_client=...)`)
  to use a local model or another provider. Passing an `AsyncOpenAI`
  client as `openai_client` works as before (#35).
- Erasure and retention: `MemorgSystem.forget_conversation()`,
  `forget_session()` and `forget_user()` delete a record and everything
  under it from every store memorg writes (SQLite collections and their
  full-text indexes, copies embedded in parent rows, memory items
  parented to the deleted records, vector metadata and the USearch index
  file), then compact the database. `RetentionPolicy(max_age=...)` with
  `apply_retention()` erases record trees with no activity within
  `max_age`. New `USearchVectorStore.purge_vectors()` (hard delete) and
  `vacuum()` on the SQLite storage adapter and vector store (#37).

### Changed
- Importing `memorg` no longer configures logging, loads a `.env` file,
  or creates `memorg.log` in the working directory (#3, #8). This setup
  now happens in the entry points (`memorg`, `memorg-mcp`, and running
  `main.py` or `mcp/server.py` directly), and the `memorg` command still
  logs to the console and `memorg.log`. Applications that relied on the
  import-time setup must configure logging and load their environment
  themselves.
- `memorg.mcp.server.memorg_mcp` is now created on first access instead
  of at import time (#3, #8).

### Fixed
- Package now installs as `memorg` instead of a top-level `app`
  package, so `import memorg` works. The `memorg-mcp` command is now
  included in the published package. Sources are built from
  `src/memorg/` (#1).
- `memorg-mcp` failed to start because of a SyntaxError (escaped
  docstring quotes) in `mcp/cli.py` (#3, #8).
- `memorg.__version__` is now read from the installed package metadata,
  so `pyproject.toml` is the single source of truth. When running from
  a source checkout that is not installed, it falls back to `"0.0.0"`
  (#5, #9).

### Security
- `HierarchicalMemoryStore.delete()` now also removes the item's vector
  and the full text stored with it in the vector metadata (via
  `purge_vectors`, falling back to `delete_vector`), instead of leaving
  both in the SQLite file and the USearch index after the item itself
  was deleted (#48).

## [0.1.2] - 2025-08-22

### Fixed
- Poetry build failure and deprecation warnings.

## [0.1.1] - 2025-08-22

### Added
- GitHub Actions workflow for publishing releases.

## [0.1.0] - 2025-08-22

### Added
- Packaged as an installable Python library.
- Memory abstraction layer.
- MCP server built on FastMCP, exposing memory operations as tools.
- SQLite storage with FTS5 full-text search and a USearch vector index.

## Versioning

memorg follows [Semantic Versioning](https://semver.org/) with the usual
0.x caveats. The project is currently Alpha, so the public surface may
change between minor releases.

**Public surface** (covered by this policy):
- **Python API:** the names exported in `memorg.__all__` (`MemorgSystem`,
  `Session`, `Conversation`, `Topic`, `Exchange`, `Entity`,
  `ContextStore`, `ContextManager`, `RetrievalSystem`,
  `ContextWindowOptimizer`). Anything not exported there, including
  other submodules and anything prefixed with `_`, is internal and may
  change at any time.
- **CLI:** the `memorg` and `memorg-mcp` commands and their arguments
  and flags.
- **MCP tools:** tool names and their arguments, as registered in
  `src/memorg/mcp/server.py` (the source file is authoritative for the
  current list): `create_session`, `start_conversation`, `add_exchange`,
  `search_context`, `get_memory_usage` and `optimize_context`.
- **On-disk storage:** the SQLite schema (the `sessions`,
  `conversations`, `topics` and `exchanges` tables, their `_fts` FTS5
  companions and sync triggers), the JSON stored in each row's `data`
  column, and the USearch index file stored next to the database. The
  JSON is the serialized model objects, so adding, renaming or removing
  a field on a stored model (`Session`, `Conversation`, `Topic`,
  `Exchange`) can be a storage-format change and follows the
  storage-format rule below.

**While on 0.x:**
- MINOR releases (0.x.0) may include breaking changes to the public
  surface. Each one is listed under **Changed** or **Removed**.
- PATCH releases (0.x.y) contain backwards-compatible fixes only.

**From 1.0.0:** breaking changes require a MAJOR version bump.

**Storage-format rule:** any change that would make existing data
unreadable must ship with either an automatic migration or a documented
export/import path, described in the release notes. Storage-format
changes are never allowed in a PATCH release.

[Unreleased]: https://github.com/neul-labs/memorg/compare/0.1.2...HEAD
[0.1.2]: https://github.com/neul-labs/memorg/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/neul-labs/memorg/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/neul-labs/memorg/releases/tag/0.1.0