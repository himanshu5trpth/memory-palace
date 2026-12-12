"""Neurosymbolic bitemporal memory engine: Rooms, Recall/As-Of, Memory Court, Forget Me Not."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memory_palace.policy import (
    AccessScope,
    ActionIntent,
    PolicyGate,
    contain_path,
    redact_secrets,
)
from memory_palace.storage import PalaceStorage, utc_now_iso

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def _parse_iso(ts: str) -> datetime:
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def estimate_tokens(text: str) -> int:
    words = len(text.split())
    return max(1, int(math.ceil(words * 1.3)))


def tokenize_ngrams(text: str) -> Counter[str]:
    """Extract normalized unigrams and bigrams for local cosine similarity."""
    raw = [t for t in re.findall(r"[a-z0-9_/-]{2,}", text.lower()) if t not in STOPWORDS]
    counts: Counter[str] = Counter(raw)
    for idx in range(len(raw) - 1):
        counts[f"{raw[idx]}::{raw[idx + 1]}"] += 1
    return counts


def cosine_similarity(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def extract_entities(text: str) -> list[str]:
    """Lightweight deterministic entity extractor for hypergraph linking."""
    candidates = re.findall(r"\b(?:[A-Z][a-zA-Z0-9_-]{2,}|v\d+(?:\.\d+)?|[a-z]+-[a-z0-9-]+)\b", text)
    seen: list[str] = []
    for item in candidates:
        low = item.lower()
        if low not in STOPWORDS and low not in seen:
            seen.append(low)
    return seen[:12]


def pack_knapsack(items: list[dict[str, Any]], token_budget: int) -> tuple[list[dict[str, Any]], int, int]:
    """Select highest-value subset of memories within token_budget using 0/1 DP."""
    if token_budget <= 0 or not items:
        return [], 0, 0
    # Use DP on scaled integer weights when budget is reasonable; fall back to greedy density if huge.
    eligible = [it for it in items if it["token_count"] <= token_budget]
    if not eligible:
        # Always allow highest-scored item truncated note if everything exceeds budget? No: strict budget!
        return [], 0, len(items)

    if token_budget <= 4000 and len(eligible) <= 80:
        dp = [0.0] * (token_budget + 1)
        keep: list[list[int]] = [[] for _ in range(token_budget + 1)]
        for idx, item in enumerate(eligible):
            w = max(1, int(item["token_count"]))
            v = float(item["score"])
            for cap in range(token_budget, w - 1, -1):
                cand = dp[cap - w] + v
                if cand > dp[cap]:
                    dp[cap] = cand
                    keep[cap] = keep[cap - w] + [idx]
        best_cap = max(range(token_budget + 1), key=lambda c: dp[c])
        chosen_indices = set(keep[best_cap])
        chosen = [eligible[i] for i in range(len(eligible)) if i in chosen_indices]
    else:
        ranked = sorted(eligible, key=lambda x: x["score"] / max(1, x["token_count"]), reverse=True)
        chosen = []
        used = 0
        for it in ranked:
            if used + it["token_count"] <= token_budget:
                chosen.append(it)
                used += it["token_count"]

    chosen.sort(key=lambda x: x["score"], reverse=True)
    used_tokens = sum(int(c["token_count"]) for c in chosen)
    dropped = len(items) - len(chosen)
    return chosen, used_tokens, dropped


class MemoryPalaceEngine:
    """Core neurosymbolic memory engine with strict room & bitemporal guarantees."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        workspace_root: Path | None = None,
        *,
        dense: bool = False,
        dense_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.storage = PalaceStorage(db_path, dense=dense, dense_model=dense_model)
        self.policy = PolicyGate()
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self._ngram_cache: dict[str, Counter[str]] = {}

    def close(self) -> None:
        self.storage.close()

    def _get_ngrams(self, record: dict[str, Any]) -> Counter[str]:
        rid = record["id"]
        if rid not in self._ngram_cache:
            blob = f"{record['title']} {record['content']} {' '.join(record.get('tags', []))}"
            self._ngram_cache[rid] = tokenize_ngrams(blob)
        return self._ngram_cache[rid]

    def remember(
        self,
        *,
        scope: AccessScope,
        room: str,
        memory_kind: str,
        title: str,
        content: str,
        tags: list[str] | None = None,
        source_uri: str = "cli://direct",
        valid_from: str | None = None,
        valid_until: str | None = None,
        known_at: str | None = None,
        confidence: float = 0.9,
        derived_from_id: str | None = None,
        dry_run: bool = False,
        seed_id: str | None = None,
    ) -> dict[str, Any]:
        if memory_kind not in ("episodic", "semantic", "procedural"):
            raise ValueError(f"Unsupported memory_kind '{memory_kind}'. Use episodic, semantic, or procedural.")

        redacted_title = redact_secrets(title)
        redacted_content = redact_secrets(content)
        total_redactions = redacted_title.redacted_count + redacted_content.redacted_count

        now = utc_now_iso()
        vf = valid_from or now
        ka = known_at or now
        source_hash = hashlib.sha256(f"{room}:{title}:{content}".encode("utf-8")).hexdigest()
        mem_id = seed_id or f"mem-{source_hash[:12]}"

        payload = {
            "id": mem_id,
            "room": room,
            "memory_kind": memory_kind,
            "title": redacted_title.text,
            "content": redacted_content.text,
            "valid_from": vf,
            "valid_until": valid_until,
            "known_at": ka,
        }
        intent = ActionIntent.create("remember", room, scope.principal, payload, dry_run=dry_run)
        self.policy.authorize_write(scope, intent, payload)

        entities = extract_entities(f"{redacted_title.text} {redacted_content.text}")
        record = {
            "id": mem_id,
            "room": room,
            "memory_kind": memory_kind,
            "title": redacted_title.text,
            "content": redacted_content.text,
            "tags": sorted(set(tags or [])),
            "entities": entities,
            "source_uri": source_uri,
            "source_hash": source_hash,
            "span_start": 0,
            "span_end": len(content),
            "valid_from": vf,
            "valid_until": valid_until,
            "known_at": ka,
            "confidence": float(confidence),
            "token_count": estimate_tokens(f"{redacted_title.text} {redacted_content.text}"),
            "superseded_by": None,
            "derived_from_id": derived_from_id,
            "redacted_count": total_redactions,
            "metadata": {"redacted_kinds": sorted(set(redacted_title.matched_kinds + redacted_content.matched_kinds))},
        }
        if dry_run:
            return {"dry_run": True, "record": record, "intent_digest": intent.payload_digest}

        self.storage.insert_memory(record)
        self._link_hyperedges(record)
        self.storage.log_event("remember", room, scope.principal, {"id": mem_id, "redacted": total_redactions})
        return {"dry_run": False, "record": record, "intent_digest": intent.payload_digest}

    def ingest_file(
        self,
        *,
        scope: AccessScope,
        room: str,
        file_path: str | Path,
        memory_kind: str = "episodic",
        tags: list[str] | None = None,
        valid_from: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        safe_path = contain_path(self.workspace_root, file_path)
        if not safe_path.exists() or not safe_path.is_file():
            raise FileNotFoundError(f"Ingest source not found: {safe_path}")
        raw_text = safe_path.read_text(encoding="utf-8")
        chunks = [c.strip() for c in re.split(r"\n\s*\n", raw_text) if c.strip()]
        if not chunks:
            chunks = [raw_text.strip()] if raw_text.strip() else []
        results = []
        for idx, chunk in enumerate(chunks):
            title = f"{safe_path.name}#chunk-{idx + 1}"
            res = self.remember(
                scope=scope,
                room=room,
                memory_kind=memory_kind,
                title=title,
                content=chunk,
                tags=(tags or []) + [f"file:{safe_path.name}"],
                source_uri=str(safe_path),
                valid_from=valid_from,
                dry_run=dry_run,
            )
            results.append(res["record"])
        return {"ingested_count": len(results), "source": str(safe_path), "records": results, "dry_run": dry_run}

    def _link_hyperedges(self, record: dict[str, Any]) -> None:
        room = record["room"]
        if record.get("derived_from_id"):
            edge_id = f"edge-drv-{record['derived_from_id']}-{record['id']}"
            self.storage.upsert_hyperedge(
                edge_id, room, "derived_from", [record["derived_from_id"], record["id"]], weight=1.0
            )
        peers = self.storage.list_memories((room,))
        rec_entities = set(record.get("entities", []))
        if not rec_entities:
            return
        for peer in peers:
            if peer["id"] == record["id"]:
                continue
            shared = rec_entities & set(peer.get("entities", []))
            if shared:
                pair = sorted([record["id"], peer["id"]])
                edge_id = f"edge-ent-{pair[0]}-{pair[1]}"
                self.storage.upsert_hyperedge(
                    edge_id, room, f"shared:{','.join(sorted(shared)[:3])}", pair, weight=min(1.0, 0.3 * len(shared))
                )

    def _is_bitemporally_valid(
        self, record: dict[str, Any], valid_at: datetime, known_at: datetime
    ) -> bool:
        vf = _parse_iso(record["valid_from"])
        ka = _parse_iso(record["known_at"])
        if ka > known_at:
            return False
        if vf > valid_at:
            return False
        if record.get("valid_until"):
            vu = _parse_iso(record["valid_until"])
            if valid_at >= vu:
                return False
        return True

    def _khop_expand(
        self, seeds: list[str], rooms: tuple[str, ...], max_hops: int = 2
    ) -> dict[str, float]:
        if not seeds:
            return {}
        edges = self.storage.list_hyperedges(rooms)
        adj: dict[str, list[tuple[str, float]]] = {}
        for e in edges:
            nodes = e["node_ids"]
            w = float(e["weight"])
            for u in nodes:
                for v in nodes:
                    if u != v:
                        adj.setdefault(u, []).append((v, w))

        bonus: dict[str, float] = {}
        queue: deque[tuple[str, int, float]] = deque((s, 0, 1.0) for s in seeds)
        visited: dict[str, int] = {s: 0 for s in seeds}
        while queue:
            node, depth, strength = queue.popleft()
            if depth >= max_hops:
                continue
            for nxt, w in adj.get(node, []):
                nd = depth + 1
                next_strength = strength * 0.55 * w
                if nxt not in visited or visited[nxt] > nd:
                    visited[nxt] = nd
                    bonus[nxt] = max(bonus.get(nxt, 0.0), next_strength)
                    queue.append((nxt, nd, next_strength))
        return bonus

    def recall(
        self,
        *,
        scope: AccessScope,
        query: str,
        room: str | None = None,
        token_budget: int = 400,
        valid_at: str | None = None,
        known_at: str | None = None,
        include_superseded: bool = False,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        if room is not None:
            self.policy.authorize_read(scope, room)
            target_rooms: tuple[str, ...] = (room,)
        else:
            target_rooms = scope.allowed_rooms

        va_dt = _parse_iso(valid_at or utc_now_iso())
        ka_dt = _parse_iso(known_at or utc_now_iso())

        # Pre-filter by allowed rooms and bitemporal validity.
        all_candidates = self.storage.list_memories(target_rooms)
        valid_candidates = [
            m
            for m in all_candidates
            if (include_superseded or not m.get("superseded_by"))
            and self._is_bitemporally_valid(m, va_dt, ka_dt)
        ]

        fts_scores = self.storage.fts_search(query, target_rooms, limit=max(24, len(valid_candidates) + 4))
        max_fts = max(fts_scores.values(), default=1.0) or 1.0
        dense_scores = self.storage.dense_search(query, target_rooms, limit=max(24, len(valid_candidates) + 4))
        max_dense = max(dense_scores.values(), default=1.0) or 1.0
        use_dense = bool(dense_scores)
        q_ngrams = tokenize_ngrams(query)

        prelim: list[dict[str, Any]] = []
        for m in valid_candidates:
            bm25_norm = fts_scores.get(m["id"], 0.0) / max_fts
            dense_norm = dense_scores.get(m["id"], 0.0) / max_dense if use_dense else 0.0
            cos = cosine_similarity(q_ngrams, self._get_ngrams(m))
            if use_dense:
                # Blend dense semantic score with lexical FTS, local n-gram, and confidence.
                base_score = 0.42 * dense_norm + 0.25 * bm25_norm + 0.23 * cos + 0.10 * float(m["confidence"])
            else:
                base_score = 0.52 * cos + 0.38 * bm25_norm + 0.10 * float(m["confidence"])
            prelim.append(
                {
                    **m,
                    "base_score": base_score,
                    "bm25": round(bm25_norm, 4),
                    "dense": round(dense_norm, 4),
                    "cosine": round(cos, 4),
                }
            )

        prelim.sort(key=lambda x: x["base_score"], reverse=True)
        top_seeds = [p["id"] for p in prelim[:3] if p["base_score"] > 0.08]
        graph_bonus = self._khop_expand(top_seeds, target_rooms, max_hops=max_hops)

        scored: list[dict[str, Any]] = []
        for p in prelim:
            gb = graph_bonus.get(p["id"], 0.0)
            total_score = round(p["base_score"] + 0.18 * gb, 4)
            # Post-filter by AccessScope (defense in depth).
            if not scope.can_read(p["room"]):
                continue
            scored.append({**p, "graph_bonus": round(gb, 4), "score": total_score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        packed, used_tokens, dropped = pack_knapsack(scored, token_budget)

        return {
            "query": query,
            "rooms": list(target_rooms),
            "valid_at": va_dt.isoformat().replace("+00:00", "Z"),
            "known_at": ka_dt.isoformat().replace("+00:00", "Z"),
            "token_budget": token_budget,
            "tokens_used": used_tokens,
            "candidate_count": len(valid_candidates),
            "dropped_count": dropped,
            "dense_enabled": self.storage._dense is not None,
            "results": packed,
        }

    def as_of(
        self,
        *,
        scope: AccessScope,
        query: str,
        valid_at: str,
        known_at: str | None = None,
        room: str | None = None,
        token_budget: int = 400,
    ) -> dict[str, Any]:
        """Time-travel query returning what was valid at valid_at and known by known_at."""
        return self.recall(
            scope=scope,
            query=query,
            room=room,
            token_budget=token_budget,
            valid_at=valid_at,
            known_at=known_at or valid_at,
            include_superseded=True,
        )

    def correct(
        self,
        *,
        scope: AccessScope,
        room: str,
        supersedes_id: str,
        new_title: str,
        new_content: str,
        reason: str,
        tags: list[str] | None = None,
        valid_from: str | None = None,
        known_at: str | None = None,
        dry_run: bool = False,
        seed_id: str | None = None,
    ) -> dict[str, Any]:
        """Memory Court: append a non-destructive supersession chain."""
        self.policy.authorize_read(scope, room)
        old = self.storage.get_memory(supersedes_id)
        if not old or old["room"] != room:
            raise KeyError(f"Cannot supersede '{supersedes_id}' in room '{room}': record not found.")

        payload = {
            "room": room,
            "supersedes_id": supersedes_id,
            "new_title": new_title,
            "new_content": new_content,
            "reason": reason,
        }
        intent = ActionIntent.create("correct", room, scope.principal, payload, dry_run=dry_run)
        self.policy.authorize_write(scope, intent, payload)

        created = self.remember(
            scope=scope,
            room=room,
            memory_kind=old["memory_kind"],
            title=new_title,
            content=new_content,
            tags=sorted(set((tags or old.get("tags", [])) + ["corrected"])),
            source_uri=f"court://supersedes/{supersedes_id}",
            valid_from=valid_from,
            known_at=known_at or valid_from,
            derived_from_id=supersedes_id,
            dry_run=dry_run,
            seed_id=seed_id,
        )
        new_id = created["record"]["id"]
        sup_id = f"sup-{hashlib.sha256(f'{supersedes_id}:{new_id}'.encode('utf-8')).hexdigest()[:10]}"
        if dry_run:
            return {"dry_run": True, "supersession_id": sup_id, "old_id": supersedes_id, "new_record": created["record"]}

        self.storage.record_supersession(sup_id, room, supersedes_id, new_id, reason)
        self.storage.log_event("correct", room, scope.principal, {"old_id": supersedes_id, "new_id": new_id})
        return {
            "dry_run": False,
            "supersession_id": sup_id,
            "old_id": supersedes_id,
            "new_id": new_id,
            "reason": reason,
            "new_record": created["record"],
        }

    def forget(
        self,
        *,
        scope: AccessScope,
        room: str,
        target_id: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Forget Me Not: cascade erase episode + derived claims + FTS + caches with proof receipt."""
        self.policy.authorize_read(scope, room)
        root = self.storage.get_memory(target_id)
        if not root or root["room"] != room:
            raise KeyError(f"Record '{target_id}' not found in room '{room}'.")

        # Discover transitive derived records.
        all_room_records = self.storage.list_memories((room,))
        to_erase = {target_id}
        changed = True
        while changed:
            changed = False
            for rec in all_room_records:
                if rec.get("derived_from_id") in to_erase and rec["id"] not in to_erase:
                    to_erase.add(rec["id"])
                    changed = True

        erase_list = sorted(to_erase)
        payload = {"room": room, "target_id": target_id, "erased_ids": erase_list}
        intent = ActionIntent.create("forget", room, scope.principal, payload, dry_run=dry_run)
        self.policy.authorize_erase(scope, intent, payload)

        if dry_run:
            return {
                "dry_run": True,
                "room": room,
                "would_erase_ids": erase_list,
                "intent_digest": intent.payload_digest,
            }

        for eid in erase_list:
            self._ngram_cache.pop(eid, None)
        receipt = self.storage.cascade_erase(room, erase_list)
        self.storage.log_event("forget", room, scope.principal, receipt)
        return {"dry_run": False, "receipt": receipt}

    def verify_integrity(self, scope: AccessScope) -> dict[str, Any]:
        """Verify FTS sync, supersession targets, and erasure receipt completeness."""
        memories = self.storage.list_memories(scope.allowed_rooms)
        receipts = self.storage.list_receipts(scope.allowed_rooms)
        supersessions = self.storage.list_supersessions(scope.allowed_rooms)
        mem_ids = {m["id"] for m in memories}
        dangling_sup = [s["id"] for s in supersessions if s["old_id"] not in mem_ids or s["new_id"] not in mem_ids]
        leaked_erased = [
            r["receipt_id"] for r in receipts if any(eid in mem_ids for eid in r["erased_ids"])
        ]
        fts_count = self.storage.conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
        total_memories = self.storage.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        ok = (not dangling_sup) and (not leaked_erased) and (fts_count == total_memories)
        return {
            "ok": ok,
            "rooms_checked": list(scope.allowed_rooms),
            "memory_count": len(memories),
            "fts_synced": fts_count == total_memories,
            "supersession_count": len(supersessions),
            "dangling_supersessions": dangling_sup,
            "receipt_count": len(receipts),
            "leaked_erased_ids": leaked_erased,
        }

    def inspect_palace(self, scope: AccessScope, room: str | None = None) -> dict[str, Any]:
        rooms = (room,) if room else scope.allowed_rooms
        if room:
            self.policy.authorize_read(scope, room)
        memories = self.storage.list_memories(rooms)
        supersessions = self.storage.list_supersessions(rooms)
        receipts = self.storage.list_receipts(rooms)
        by_kind: Counter[str] = Counter(m["memory_kind"] for m in memories)
        by_room: Counter[str] = Counter(m["room"] for m in memories)
        return {
            "principal": scope.principal,
            "allowed_rooms": list(scope.allowed_rooms),
            "memory_count": len(memories),
            "by_kind": dict(by_kind),
            "by_room": dict(by_room),
            "active_count": sum(1 for m in memories if not m.get("superseded_by")),
            "superseded_count": sum(1 for m in memories if m.get("superseded_by")),
            "supersessions": supersessions,
            "receipts": receipts,
            "memories": memories,
        }


def run_demo(db_path: str | Path = ":memory:") -> dict[str, Any]:
    """Deterministic 3-sprint demo: rooms, secret redaction, as-of expiry, court correction, forget receipt."""
    engine = MemoryPalaceEngine(db_path=db_path)
    try:
        admin_scope = AccessScope(
            principal="palace-librarian",
            allowed_rooms=("apollo-api", "vault-private"),
            allow_write=True,
            allow_erase=True,
        )
        reader_scope = AccessScope(
            principal="sprint-copilot",
            allowed_rooms=("apollo-api",),
            allow_write=False,
            allow_erase=False,
        )

        # Sprint 1 (2026-01-10): REST v1 + accidental secret + PII episode.
        s1_rest = engine.remember(
            scope=admin_scope,
            room="apollo-api",
            memory_kind="semantic",
            title="Sprint 1 API Gateway Choice",
            content="Apollo service uses REST JSON v1 behind Nginx with api_key=sk-demo1234567890abcdef123456.",
            tags=["sprint-1", "architecture", "api"],
            valid_from="2026-01-10T09:00:00Z",
            known_at="2026-01-10T09:00:00Z",
            seed_id="mem-s1-rest",
        )
        s1_pii = engine.remember(
            scope=admin_scope,
            room="apollo-api",
            memory_kind="episodic",
            title="Sprint 1 Customer Debug Trace",
            content="Debugged onboarding timeout for user alice@example.org on EU shard.",
            tags=["sprint-1", "pii", "debug"],
            valid_from="2026-01-12T11:00:00Z",
            known_at="2026-01-12T11:00:00Z",
            seed_id="mem-s1-pii",
        )
        engine.remember(
            scope=admin_scope,
            room="apollo-api",
            memory_kind="semantic",
            title="Derived EU Shard Note",
            content="Onboarding timeouts occurred on EU shard during Sprint 1.",
            tags=["sprint-1", "derived"],
            valid_from="2026-01-12T11:05:00Z",
            known_at="2026-01-12T11:05:00Z",
            derived_from_id="mem-s1-pii",
            seed_id="mem-s1-pii-derived",
        )

        # Sprint 2 (2026-02-01 -> expired 2026-03-01): temporary GraphQL preference.
        engine.remember(
            scope=admin_scope,
            room="apollo-api",
            memory_kind="procedural",
            title="Sprint 2 Temporary GraphQL Shim",
            content="Use GraphQL federation shim for mobile dashboard queries until March.",
            tags=["sprint-2", "architecture", "api", "graphql"],
            valid_from="2026-02-01T09:00:00Z",
            valid_until="2026-03-01T00:00:00Z",
            known_at="2026-02-01T09:00:00Z",
            seed_id="mem-s2-graphql",
        )

        # Private room record that sprint-copilot MUST NEVER see.
        engine.remember(
            scope=admin_scope,
            room="vault-private",
            memory_kind="semantic",
            title="Executive M&A Budget",
            content="Confidential acquisition reserve for Q3 infrastructure.",
            tags=["confidential"],
            valid_from="2026-02-15T09:00:00Z",
            known_at="2026-02-15T09:00:00Z",
            seed_id="mem-vault-secret",
        )

        # Sprint 3 (2026-03-05): Memory Court supersedes Sprint 1 REST with OpenAPI 3.1 + gRPC.
        court_res = engine.correct(
            scope=admin_scope,
            room="apollo-api",
            supersedes_id="mem-s1-rest",
            new_title="Sprint 3 OpenAPI + gRPC Standard",
            new_content="Apollo standardized on OpenAPI 3.1 for external partners and gRPC for internal mesh.",
            reason="Replaced legacy REST v1 and retired temporary GraphQL shim.",
            tags=["sprint-3", "architecture", "api", "grpc"],
            valid_from="2026-03-05T10:00:00Z",
            known_at="2026-03-05T10:00:00Z",
            seed_id="mem-s3-grpc",
        )

        # Time-travel check: in mid-Feb, GraphQL shim was active!
        as_of_feb = engine.as_of(
            scope=reader_scope,
            query="API architecture preference GraphQL REST",
            valid_at="2026-02-10T12:00:00Z",
            room="apollo-api",
            token_budget=180,
        )

        # Current Sprint 3 recall: expired GraphQL & superseded REST are excluded; budget respected.
        recall_now = engine.recall(
            scope=reader_scope,
            query="API architecture standard OpenAPI gRPC GraphQL",
            room="apollo-api",
            valid_at="2026-03-10T12:00:00Z",
            known_at="2026-03-10T12:00:00Z",
            token_budget=120,
        )

        # Cross-room leakage check.
        cross_room_blocked = False
        cross_room_error = ""
        try:
            engine.recall(scope=reader_scope, query="Confidential acquisition", room="vault-private")
        except PermissionError as exc:
            cross_room_blocked = True
            cross_room_error = str(exc)

        # Cascade Forget Me Not on Sprint 1 PII + its derived claim.
        forget_res = engine.forget(scope=admin_scope, room="apollo-api", target_id="mem-s1-pii")
        verify_res = engine.verify_integrity(admin_scope)
        snapshot = engine.inspect_palace(admin_scope)

        return {
            "scenario": "Apollo Three-Sprint Resumption",
            "redacted_secret_count": s1_rest["record"]["redacted_count"],
            "court_supersession": court_res,
            "as_of_feb": as_of_feb,
            "recall_sprint3": recall_now,
            "cross_room_blocked": cross_room_blocked,
            "cross_room_error": cross_room_error,
            "forget_receipt": forget_res["receipt"],
            "integrity": verify_res,
            "snapshot": snapshot,
        }
    finally:
        engine.close()
