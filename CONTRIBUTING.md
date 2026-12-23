# Contributing

Thanks for your interest in contributing. This project is part of an active development portfolio; APIs and behavior may change between releases. Issues and PRs are welcome.

## Reporting issues

When opening an issue, please include:

- The version (or commit) you're on
- Your platform / language runtime version
- A minimal reproduction
- What you expected vs. what happened

If you have a fix or workaround, mention it — even partial information helps.

## Pull requests

1. **Fork** the repository and create a feature branch from `main`.
2. **Make focused changes**: keep each PR scoped to one logical change.
3. **Add tests** for new behavior or bug fixes when there's a reasonable place to put them.
4. **Run existing tests** locally and ensure they pass.
5. **Update the changelog**: add an entry under `## [Unreleased]` in `CHANGELOG.md` (see [Changelog](#changelog) below).
6. **Write a clear commit message** that explains *why* the change is needed, not just *what* changed.
7. **Open a PR** with a description that covers motivation, approach, and any tradeoffs.

Smaller, well-described PRs are merged faster than large multi-purpose ones.

## Code style

- Match the existing style in the file you're editing.
- If the repo has a formatter or linter configured (`rustfmt`, `black`, `prettier`, etc.), run it before pushing.
- Add type annotations where the language supports them.
- Avoid drive-by reformatting unrelated code in the same PR.

## Tests

- Add tests for new behavior when there's a reasonable place to put them.
- Update tests that the change breaks rather than deleting them; if behavior is genuinely deprecated, document why in the PR.

## Documentation

- Update the README or docs site (`documentation/`) when public behavior changes, and add a `CHANGELOG.md` entry if it's user-facing.
- New features that are reachable from the public API need at least a one-paragraph note.

## Changelog

We keep a [CHANGELOG](CHANGELOG.md) in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and follow the [versioning policy](CHANGELOG.md#versioning) described there.

- Every user-facing PR must add a line under `## [Unreleased]` in `CHANGELOG.md`, in the matching group: **Added**, **Changed**, **Deprecated**, **Removed**, **Fixed**, or **Security**.
- Write for users, not maintainers: describe what changed for them, not which files you touched. Reference the issue or PR number, e.g. `(#27)`.
- Docs-only changes, CI tweaks, and internal refactors with no user-visible effect can skip the entry.
- Changes to the public surface (Python API, CLI, MCP tool names, or the on-disk storage format) must be called out under **Changed** or **Removed**.
- Storage-format changes must include a migration or a documented export/import path in the same PR, because an incompatible change loses users' memory data.

## Releasing

1. Move the `## [Unreleased]` entries in `CHANGELOG.md` into a new `## [X.Y.Z] - YYYY-MM-DD` section and update the compare links at the bottom.
2. Bump the version in `pyproject.toml`, merge, then tag `vX.Y.Z` on `main` and push the tag (`git push origin vX.Y.Z`).
3. The release workflow creates a **draft** GitHub Release with that changelog section as its notes. It fails if the section is missing.
4. Check the draft and click **Publish release**; publishing starts the PyPI workflow.

## Areas that need help

- Documentation polish and missing examples
- Test coverage on edge cases
- Platform-specific bug reports
- Real-world usage notes

## Finding something to work on

Open work for this project is on the Neul Labs public roadmap board: https://github.com/orgs/neul-labs/projects/1 (filter by the `memorg` repository). Each item has a priority (P0 to P2) and a size (S is under two hours, M is about a day, L is several days).

- `good first issue`: small and self-contained, a good way to learn the codebase
- `help wanted`: the maintainers would welcome a contribution
- `agent-ready`: names the files involved and has "Done when" criteria, so it suits a coding agent

Browse the [good first issues](https://github.com/neul-labs/memorg/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22) and [help wanted](https://github.com/neul-labs/memorg/issues?q=is%3Aopen+is%3Aissue+label%3A%22help+wanted%22) lists. Each issue says where to look and has a "Done when" checklist.

**Claiming work:** comment "I'd like to take this" on the issue before you start, so nobody duplicates the work. The issue is yours for 7 days; if there is no PR or update by then, it is released and someone else may pick it up (just comment again if you need more time). One issue per PR, linked with `Fixes #N`. Small PRs are reviewed quickly.

Merged pull requests count towards your public contributor profile on [neul-labs/talent](https://github.com/neul-labs/talent). Ask questions in this repository's [Q&A discussions](https://github.com/neul-labs/memorg/discussions/categories/q-a).

If you'd like ongoing guidance while you contribute, see the [Open Source Mentorship Programme](https://github.com/orgs/neul-labs/discussions/1). The organization-wide [contributing guide](https://github.com/neul-labs/.github/blob/main/CONTRIBUTING.md) and [code of conduct](https://github.com/neul-labs/.github/blob/main/CODE_OF_CONDUCT.md) also apply.

## Code of conduct

- Be respectful and constructive.
- Focus on technical merit.
- Help others learn and improve.
- Don't tolerate harassment.

## Questions

Open an issue tagged `question` if you're unsure about:

- Whether a contribution is in scope
- How to set up the development environment
- Architecture or design decisions
- Whether a feature is planned

For anything else, ask in this repository's [Discussions](https://github.com/neul-labs/memorg/discussions). Security issues go through [private vulnerability reporting](https://github.com/neul-labs/memorg/security/advisories/new) (see [SECURITY.md](SECURITY.md)).
