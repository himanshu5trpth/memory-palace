"""SQLite WAL storage, FTS5 indexing, bitemporal schema, and canonical JSON-LD export."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memory_palace.dense import DenseBackend, dense_available

JSONLD_CONTEXT: dict[str, Any] = {
    "@vocab": "https://memory-palace.dev/vocab#",
    "schema": "https://schema.org/",
    "prov": "http://www.w3.org/ns/prov#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "MemoryRecord": "https://memory-palace.dev/vocab#MemoryRecord",
    "Supersession": "https://memory-palace.dev/vocab#Supersession",
    "DeletionReceipt": "https://memory-palace.dev/vocab#DeletionReceipt",
    "room": "https://memory-palace.dev/vocab#room",
    "memoryKind": "https://memory-palace.dev/vocab#memoryKind",
    "validFrom": {"@id": "https://memory-palace.dev/vocab#validFrom", "@type": "xsd:dateTime"},
    "validUntil": {"@id": "https://memory-palace.dev/vocab#validUntil", "@type": "xsd:dateTime"},
    "knownAt": {"@id": "https://memory-palace.dev/vocab#knownAt", "@type": "xsd:dateTime"},
    "sourceHash": "https://memory-palace.dev/vocab#sourceHash",
    "supersededBy": "https://memory-palace.dev/vocab#supersededBy",
    "erasedIds": "https://memory-palace.dev/vocab#erasedIds",
    "coverageDigest": "https://memory-palace.dev/vocab#coverageDigest",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class PalaceStorage:
    """SQLite WAL + FTS5 persistence layer for Memory Palace."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        dense: bool = False,
        dense_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.db_path = str(db_path)
        self.dense_enabled = bool(dense)
        self._dense: DenseBackend | None = None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if self.dense_enabled:
            if not dense_available():
                self.conn.close()
                raise RuntimeError(
                    "Dense embeddings requested but optional dependencies are not installed. "
                    "Install with: pip install 'memory-palace[dense]'"
                )
            self._dense = DenseBackend(model_name=dense_model)
            self._dense.load_sqlite_vec(self.conn)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        if self.db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                room TEXT NOT NULL,
                memory_kind TEXT NOT NULL CHECK(memory_kind IN ('episodic','semantic','procedural')),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                entities_json TEXT NOT NULL DEFAULT '[]',
                source_uri TEXT NOT NULL DEFAULT '',
                source_hash TEXT NOT NULL,
                span_start INTEGER NOT NULL DEFAULT 0,
                span_end INTEGER NOT NULL DEFAULT 0,
                valid_from TEXT NOT NULL,
                valid_until TEXT,
                known_at TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.85,
                token_count INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT,
                derived_from_id TEXT,
                redacted_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_memories_room_valid
                ON memories(room, valid_from, valid_until, known_at);

            CREATE INDEX IF NOT EXISTS idx_memories_derived
                ON memories(derived_from_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                id UNINDEXED,
                room UNINDEXED,
                title,
                content,
                tags,
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS hyperedges (
                edge_id TEXT PRIMARY KEY,
                room TEXT NOT NULL,
                relation TEXT NOT NULL,
                node_ids_json TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS supersessions (
                id TEXT PRIMARY KEY,
                room TEXT NOT NULL,
                old_id TEXT NOT NULL,
                new_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS erasure_receipts (
                receipt_id TEXT PRIMARY KEY,
                room TEXT NOT NULL,
                target_id TEXT NOT NULL,
                erased_ids_json TEXT NOT NULL,
                tables_cleared_json TEXT NOT NULL,
                pre_count INTEGER NOT NULL,
                post_count INTEGER NOT NULL,
                coverage_digest TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS event_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                room TEXT NOT NULL,
                actor TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                event_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        if self._dense is not None:
            self._dense.ensure_schema(self.conn)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def log_event(self, event_type: str, room: str, actor: str, payload: dict[str, Any]) -> str:
        created_at = utc_now_iso()
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        event_hash = hashlib.sha256(
            f"{event_type}:{room}:{actor}:{created_at}:{canonical}".encode("utf-8")
        ).hexdigest()
        self.conn.execute(
            """
            INSERT INTO event_log(event_type, room, actor, payload_json, event_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (event_type, room, actor, canonical, event_hash, created_at),
        )
        self.conn.commit()
        return event_hash

    def insert_memory(self, record: dict[str, Any]) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO memories(
                    id, room, memory_kind, title, content, tags_json, entities_json,
                    source_uri, source_hash, span_start, span_end,
                    valid_from, valid_until, known_at, confidence, token_count,
                    superseded_by, derived_from_id, redacted_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["room"],
                    record["memory_kind"],
                    record["title"],
                    record["content"],
                    json.dumps(record.get("tags", []), sort_keys=True),
                    json.dumps(record.get("entities", []), sort_keys=True),
                    record.get("source_uri", ""),
                    record["source_hash"],
                    int(record.get("span_start", 0)),
                    int(record.get("span_end", 0)),
                    record["valid_from"],
                    record.get("valid_until"),
                    record["known_at"],
                    float(record.get("confidence", 0.85)),
                    int(record.get("token_count", 1)),
                    record.get("superseded_by"),
                    record.get("derived_from_id"),
                    int(record.get("redacted_count", 0)),
                    json.dumps(record.get("metadata", {}), sort_keys=True),
                ),
            )
            self.conn.execute(
                """
                INSERT INTO memories_fts(id, room, title, content, tags)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["room"],
                    record["title"],
                    record["content"],
                    " ".join(record.get("tags", [])),
                ),
            )
            if self._dense is not None:
                self._dense.upsert(
                    self.conn,
                    record["id"],
                    record["room"],
                    f"{record['title']} {record['content']} {' '.join(record.get('tags', []))}",
                )

    def upsert_hyperedge(self, edge_id: str, room: str, relation: str, node_ids: list[str], weight: float = 1.0) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO hyperedges(edge_id, room, relation, node_ids_json, weight, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (edge_id, room, relation, json.dumps(sorted(set(node_ids))), float(weight), utc_now_iso()),
            )

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_memories(self, rooms: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        if rooms and "*" not in rooms:
            placeholders = ",".join("?" for _ in rooms)
            rows = self.conn.execute(
                f"SELECT * FROM memories WHERE room IN ({placeholders}) ORDER BY known_at ASC, id ASC",
                rooms,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM memories ORDER BY known_at ASC, id ASC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_hyperedges(self, rooms: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        if rooms and "*" not in rooms:
            placeholders = ",".join("?" for _ in rooms)
            rows = self.conn.execute(
                f"SELECT * FROM hyperedges WHERE room IN ({placeholders})",
                rooms,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM hyperedges").fetchall()
        return [
            {
                "edge_id": r["edge_id"],
                "room": r["room"],
                "relation": r["relation"],
                "node_ids": json.loads(r["node_ids_json"]),
                "weight": float(r["weight"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def fts_search(self, query_text: str, rooms: tuple[str, ...], limit: int = 24) -> dict[str, float]:
        tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in query_text).split() if len(t) > 1]
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens[:12])
        if "*" in rooms:
            rows = self.conn.execute(
                """
                SELECT id, bm25(memories_fts) AS rank
                FROM memories_fts
                WHERE memories_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        else:
            placeholders = ",".join("?" for _ in rooms)
            rows = self.conn.execute(
                f"""
                SELECT id, bm25(memories_fts) AS rank
                FROM memories_fts
                WHERE memories_fts MATCH ? AND room IN ({placeholders})
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, *rooms, limit),
            ).fetchall()
        # SQLite bm25() returns negative scores where more negative is better.
        return {str(r["id"]): max(0.0, -float(r["rank"])) for r in rows}

    def dense_search(self, query_text: str, rooms: tuple[str, ...], limit: int = 24) -> dict[str, float]:
        if self._dense is None:
            return {}
        return self._dense.search(self.conn, query_text, rooms, limit=limit)

    def dense_status(self) -> dict[str, Any]:
        available = dense_available()
        enabled = self._dense is not None
        status: dict[str, Any] = {
            "dense_available": available,
            "dense_enabled": enabled,
        }
        if enabled:
            status["dense_model"] = self._dense.model_name
            status["dense_dimension"] = self._dense.dimension
            try:
                count = self.conn.execute("SELECT COUNT(*) FROM memory_vec").fetchone()[0]
                status["dense_indexed_count"] = int(count)
            except Exception:
                status["dense_indexed_count"] = 0
        return status

    def record_supersession(self, sup_id: str, room: str, old_id: str, new_id: str, reason: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (new_id, old_id))
            self.conn.execute(
                """
                INSERT INTO supersessions(id, room, old_id, new_id, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sup_id, room, old_id, new_id, reason, utc_now_iso()),
            )

    def list_supersessions(self, rooms: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        if rooms and "*" not in rooms:
            placeholders = ",".join("?" for _ in rooms)
            rows = self.conn.execute(
                f"SELECT * FROM supersessions WHERE room IN ({placeholders}) ORDER BY created_at ASC",
                rooms,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM supersessions ORDER BY created_at ASC").fetchall()
        return [dict(r) for r in rows]

    def cascade_erase(self, room: str, target_ids: list[str]) -> dict[str, Any]:
        unique_ids = sorted(set(target_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        pre_count = self.conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE room = ? AND id IN ({placeholders})",
            (room, *unique_ids),
        ).fetchone()[0]

        tables_cleared = ["memories", "memories_fts", "hyperedges", "supersessions"]
        with self.conn:
            self.conn.execute(
                f"DELETE FROM memories_fts WHERE room = ? AND id IN ({placeholders})",
                (room, *unique_ids),
            )
            if self._dense is not None:
                self._dense.delete_ids(self.conn, unique_ids)
            self.conn.execute(
                f"DELETE FROM supersessions WHERE room = ? AND (old_id IN ({placeholders}) OR new_id IN ({placeholders}))",
                (room, *unique_ids, *unique_ids),
            )
            # Prune hyperedges referencing any erased ID.
            edges = self.conn.execute("SELECT edge_id, node_ids_json FROM hyperedges WHERE room = ?", (room,)).fetchall()
            for edge in edges:
                nodes = json.loads(edge["node_ids_json"])
                remaining = [n for n in nodes if n not in unique_ids]
                if len(remaining) < 2:
                    self.conn.execute("DELETE FROM hyperedges WHERE edge_id = ?", (edge["edge_id"],))
                elif len(remaining) != len(nodes):
                    self.conn.execute(
                        "UPDATE hyperedges SET node_ids_json = ? WHERE edge_id = ?",
                        (json.dumps(remaining), edge["edge_id"]),
                    )
            self.conn.execute(
                f"DELETE FROM memories WHERE room = ? AND id IN ({placeholders})",
                (room, *unique_ids),
            )

        post_count = self.conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE room = ? AND id IN ({placeholders})",
            (room, *unique_ids),
        ).fetchone()[0]
        fts_post = self.conn.execute(
            f"SELECT COUNT(*) FROM memories_fts WHERE room = ? AND id IN ({placeholders})",
            (room, *unique_ids),
        ).fetchone()[0]

        created_at = utc_now_iso()
        receipt_material = json.dumps(
            {
                "room": room,
                "erased_ids": unique_ids,
                "tables": tables_cleared,
                "pre_count": pre_count,
                "post_count": post_count + fts_post,
                "created_at": created_at,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        coverage_digest = hashlib.sha256(receipt_material.encode("utf-8")).hexdigest()
        receipt_id = f"rcpt-{coverage_digest[:12]}"
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO erasure_receipts(
                    receipt_id, room, target_id, erased_ids_json, tables_cleared_json,
                    pre_count, post_count, coverage_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    room,
                    unique_ids[0],
                    json.dumps(unique_ids),
                    json.dumps(tables_cleared),
                    int(pre_count),
                    int(post_count + fts_post),
                    coverage_digest,
                    created_at,
                ),
            )
        return {
            "receipt_id": receipt_id,
            "room": room,
            "erased_ids": unique_ids,
            "tables_cleared": tables_cleared,
            "pre_count": int(pre_count),
            "post_count": int(post_count + fts_post),
            "coverage_digest": coverage_digest,
            "created_at": created_at,
        }

    def list_receipts(self, rooms: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        if rooms and "*" not in rooms:
            placeholders = ",".join("?" for _ in rooms)
            rows = self.conn.execute(
                f"SELECT * FROM erasure_receipts WHERE room IN ({placeholders}) ORDER BY created_at ASC",
                rooms,
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM erasure_receipts ORDER BY created_at ASC").fetchall()
        return [
            {
                "receipt_id": r["receipt_id"],
                "room": r["room"],
                "target_id": r["target_id"],
                "erased_ids": json.loads(r["erased_ids_json"]),
                "tables_cleared": json.loads(r["tables_cleared_json"]),
                "pre_count": int(r["pre_count"]),
                "post_count": int(r["post_count"]),
                "coverage_digest": r["coverage_digest"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def export_jsonld(self, rooms: tuple[str, ...] | None = None) -> dict[str, Any]:
        memories = self.list_memories(rooms)
        supersessions = self.list_supersessions(rooms)
        receipts = self.list_receipts(rooms)
        graph: list[dict[str, Any]] = []
        for m in memories:
            graph.append(
                {
                    "@id": f"urn:palace:memory:{m['id']}",
                    "@type": "MemoryRecord",
                    "room": m["room"],
                    "memoryKind": m["memory_kind"],
                    "schema:name": m["title"],
                    "schema:text": m["content"],
                    "validFrom": m["valid_from"],
                    "validUntil": m["valid_until"],
                    "knownAt": m["known_at"],
                    "sourceHash": m["source_hash"],
                    "supersededBy": f"urn:palace:memory:{m['superseded_by']}" if m["superseded_by"] else None,
                }
            )
        for s in supersessions:
            graph.append(
                {
                    "@id": f"urn:palace:supersession:{s['id']}",
                    "@type": "Supersession",
                    "room": s["room"],
                    "oldId": f"urn:palace:memory:{s['old_id']}",
                    "newId": f"urn:palace:memory:{s['new_id']}",
                    "reason": s["reason"],
                    "knownAt": s["created_at"],
                }
            )
        for r in receipts:
            graph.append(
                {
                    "@id": f"urn:palace:receipt:{r['receipt_id']}",
                    "@type": "DeletionReceipt",
                    "room": r["room"],
                    "erasedIds": r["erased_ids"],
                    "coverageDigest": r["coverage_digest"],
                    "knownAt": r["created_at"],
                }
            )
        return {"@context": JSONLD_CONTEXT, "@graph": graph}

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "room": row["room"],
            "memory_kind": row["memory_kind"],
            "title": row["title"],
            "content": row["content"],
            "tags": json.loads(row["tags_json"]),
            "entities": json.loads(row["entities_json"]),
            "source_uri": row["source_uri"],
            "source_hash": row["source_hash"],
            "span_start": int(row["span_start"]),
            "span_end": int(row["span_end"]),
            "valid_from": row["valid_from"],
            "valid_until": row["valid_until"],
            "known_at": row["known_at"],
            "confidence": float(row["confidence"]),
            "token_count": int(row["token_count"]),
            "superseded_by": row["superseded_by"],
            "derived_from_id": row["derived_from_id"],
            "redacted_count": int(row["redacted_count"]),
            "metadata": json.loads(row["metadata_json"]),
        }
