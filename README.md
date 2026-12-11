<p align="center">
  <img src="assets/logo.png" width="220" alt="Memory Palace Mascot" />
</p>

<h1 align="center">Memory Palace</h1>

<p align="center"><em>Remember the right thing, not everything.</em></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/version-0.1.0-purple.svg" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/platforms-Claude%20%7C%20Antigravity%20%7C%20Codex%20%7C%20CLI-teal.svg" alt="Supported Platforms" />
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-unittest-green.svg" alt="CI" /></a>
</p>

**Memory Palace** (`palace` / `/palace`) is a bitemporal neurosymbolic memory engine for coding agents, research assistants, and local workflows. It segregates episodic, semantic, and procedural records into isolated rooms, retrieves the right context under a strict token budget, records non-destructive supersessions in Memory Court, and executes verifiable cascade erasure with cryptographic proof receipts.

## Why it matters and who benefits

- **Software engineers**: Resume multi-sprint projects without stale architecture preferences or leaked API keys polluting your prompt window.
- **Researchers and students**: Query what a lab notebook or codebase believed at an exact historical timestamp (`as-of`) and export canonical JSON-LD provenance graphs.
- **Privacy-conscious teams**: Enforce room-level `AccessScope` isolation and prove that erased user records and all derived claims are gone from SQLite, FTS5, and caches.
- **Zero-dependency core**: Runs on Python 3.11+ standard library with SQLite WAL + FTS5. Optional dense embeddings sit in extras.

## How it works

<p align="center">
  <img src="assets/overview.png" width="900" alt="Memory Palace Quick Overview" />
</p>

## See it run

<p align="center">
  <img src="assets/demo.gif" width="880" alt="Memory Palace Demo Walkthrough" />
</p>

Full terminal transcript: [assets/demo-transcript.txt](assets/demo-transcript.txt).

## Platform packages

| Host / Surface | Discovery / Entry | Capabilities |
| :--- | :--- | :--- |
| **Claude Code** | `.claude-plugin/marketplace.json`, `skills/palace/SKILL.md` | `/palace` skill + MCP stdio tools |
| **Antigravity** | `.agents/plugins/marketplace.json`, `plugin.json` | Native skill + MCP 2026 server |
| **ChatGPT / Codex** | `plugin.json`, `skills/memory-palace/SKILL.md` | MCP `palace mcp` + CLI wrapper |
| **Local CLI / Python** | `./palace`, `palace.cmd`, `pyproject.toml` | Full subcommands + HTML Dossier |

## Install

### Claude
```bash
claude plugin marketplace add https://github.com/himanshu5trpth/memory-palace
claude plugin install memory-palace@himanshu5trpth-memory-palace
```

### Antigravity
```bash
antigravity plugin install https://github.com/himanshu5trpth/memory-palace
```

### ChatGPT / Codex
```bash
codex --mcp "python3 -m memory_palace.cli mcp"
```

### Local pip or direct ZIP
```bash
git clone https://github.com/himanshu5trpth/memory-palace.git
cd memory-palace
pip install -e .
```
Or download the repository ZIP, extract it, and run `./palace --help` (POSIX) or `palace.cmd --help` (Windows).

## Quick start

```bash
# Check environment and SQLite FTS5 readiness
palace --no-color doctor

# Run the three-sprint project resumption demo (read-only dry run)
palace --dry-run demo

# Generate the dark-mode interactive HTML Bitemporal Memory Alcove Dossier
palace --dry-run --format html --output dossier.html demo
```

## Detailed workflow

<p align="center">
  <img src="assets/architecture.png" width="940" alt="Memory Palace Component Architecture" />
</p>

1. **Memory Rooms (`ingest`, `remember`)**: Incoming text is scanned by `PolicyGate` and `redact_secrets` (catching AWS keys, OpenAI/GitHub tokens, bearer tokens, passwords, and PEM blocks) before being hashed with SHA-256 source spans and written to an isolated `room`.
2. **Deja Vu, Time Travel, Context Diet (`recall`, `as-of`)**: Candidates are pre-filtered by `AccessScope` and bitemporal validity (`valid_from <= valid_at < valid_until` and `known_at <= query_known_at`), scored via hybrid SQLite FTS5 BM25 + local unigram/bigram cosine similarity + bounded k-hop hypergraph expansion, post-filtered by `AccessScope`, and packed via a 0/1 knapsack solver so `tokens_used <= token_budget`.
3. **Memory Court (`correct`)**: Appends a supersession link (`old_id -> new_id`) with a reason and timestamp. Active `recall` returns only current decisions while `as-of` and `inspect` preserve full audit history.
4. **Forget Me Not (`forget`)**: Computes the transitive closure of `derived_from_id` claims, deletes them from `memories`, `memories_fts`, `hyperedges`, `supersessions`, and the in-memory n-gram cache, and writes a SHA-256 `DeletionReceipt`.

## Commands and options

Global flags: `--help`, `--version`, `--config`, `--db`, `--room`, `--scope`, `--allow-write`, `--allow-erase`, `--output`, `--format {text,json,jsonld,markdown,html}`, `--verbose`, `--quiet`, `--dry-run`, `--no-color`.

Subcommands:
- `doctor`: Verify Python, SQLite version, and FTS5 support.
- `demo`: Run the deterministic 3-sprint project resumption fixture.
- `inspect`: Inspect rooms, counts, supersessions, and erasure receipts.
- `ingest <file>`: Chunk and store a workspace-contained file into a room.
- `remember`: Store an episodic, semantic, or procedural memory.
- `recall <query>`: Hybrid retrieval under `--budget` and `--valid-at`.
- `as-of <query> --valid-at <iso>`: Time-travel query.
- `correct`: Memory Court non-destructive supersession.
- `forget <id>`: Cascade erasure with SHA-256 deletion receipt.
- `verify`: Check FTS5 sync, supersession integrity, and erasure completeness.
- `export`: Export scoped graph as canonical JSON-LD.
- `mcp`: Start stdio MCP 2026 JSON-RPC 2.0 server.
- `install-host {claude,antigravity,codex}`: Print host configuration snippet.

## Testing

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT License (c) 2026 Himanshu Tripathi. See [LICENSE](LICENSE).
