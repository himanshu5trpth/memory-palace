---
name: palace
description: Store, time-travel, supersede, and verifiably erase agent memories across isolated bitemporal rooms using Memory Palace (`palace` / `/palace`).
---

# Memory Palace (`/palace`)

Remember the right thing, not everything.

## Capabilities
- **Memory Rooms (`remember`, `ingest`)**: Isolate `episodic`, `semantic`, and `procedural` memories by room and `AccessScope` with secret-pattern pre-redaction.
- **Deja Vu, Time Travel, Context Diet (`recall`, `as-of`)**: Hybrid SQLite FTS5 BM25 + local n-gram cosine + bounded k-hop hypergraph expansion packed under a strict token-budget knapsack.
- **Memory Court (`correct`)**: Append-only supersession chains so old decisions remain auditable without polluting current recall.
- **Forget Me Not (`forget`)**: Verifiable cascade erasure across episodes, derived claims, FTS5 indexes, and caches with a SHA-256 deletion coverage receipt.

## Quick Commands
- `palace doctor`
- `palace --dry-run demo`
- `palace --room apollo-api --allow-write remember --kind semantic --title "Auth" --content "Use OAuth2"`
- `palace --room apollo-api recall "OAuth2" --budget 300`
- `palace --room apollo-api as-of "API preference" --valid-at 2026-02-10T12:00:00Z`
- `palace --room apollo-api --allow-erase forget mem-123`
