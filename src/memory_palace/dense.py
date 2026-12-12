"""Optional dense embedding backend using sentence-transformers and sqlite-vec.

This module is imported unconditionally but only activates when both optional
dependencies are installed. All public helpers degrade to no-ops / None so the
core stdlib-only engine keeps working.
"""

from __future__ import annotations

from typing import Any

try:
    import sqlite_vec  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    sqlite_vec = None  # type: ignore[assignment]

try:
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore[assignment,misc]


DEFAULT_DENSE_MODEL = "all-MiniLM-L6-v2"


def dense_available() -> bool:
    return sqlite_vec is not None and SentenceTransformer is not None


class DenseBackend:
    """Lazily loads a sentence-transformers model and queries sqlite-vec."""

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL) -> None:
        if not dense_available():
            raise RuntimeError(
                "Dense backend requires optional dependencies: pip install 'memory-palace[dense]'"
            )
        self.model_name = model_name
        self._model: Any = None
        self._dimension: int | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # Probe dimension once; get_sentence_embedding_dimension is cheap when model loaded.
            dim = getattr(self.model, "get_sentence_embedding_dimension", None)
            if callable(dim):
                self._dimension = int(dim())
            else:
                vec = self.embed(["dimension probe"])[0]
                self._dimension = len(vec)
        return self._dimension

    def load_sqlite_vec(self, conn: Any) -> None:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

    def ensure_schema(self, conn: Any) -> None:
        dim = self.dimension
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_vec USING vec0(
                id TEXT PRIMARY KEY,
                room TEXT PARTITION KEY,
                embedding float[{dim}]
            )
            """
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def upsert(self, conn: Any, record_id: str, room: str, text: str) -> None:
        embedding = self.embed([text])[0]
        # sqlite-vec vec0 supports INSERT OR REPLACE on primary key.
        conn.execute("DELETE FROM memory_vec WHERE id = ?", (record_id,))
        conn.execute(
            "INSERT INTO memory_vec(id, room, embedding) VALUES (?, ?, ?)",
            (record_id, room, self._serialize(embedding)),
        )

    def delete_ids(self, conn: Any, ids: list[str]) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM memory_vec WHERE id IN ({placeholders})", ids)

    def search(
        self,
        conn: Any,
        query_text: str,
        rooms: tuple[str, ...],
        limit: int = 24,
    ) -> dict[str, float]:
        query_embedding = self.embed([query_text])[0]
        serialized = self._serialize(query_embedding)
        if "*" in rooms:
            rows = conn.execute(
                """
                SELECT id, distance
                FROM memory_vec
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance ASC
                """,
                (serialized, limit),
            ).fetchall()
        else:
            # vec0 supports partition key filtering; use room constraint.
            # For multiple rooms, query per room and merge (small room counts expected).
            merged: list[tuple[str, float]] = []
            per_room_k = max(limit, 1)
            for room in rooms:
                rows_r = conn.execute(
                    """
                    SELECT id, distance
                    FROM memory_vec
                    WHERE embedding MATCH ? AND k = ? AND room = ?
                    ORDER BY distance ASC
                    """,
                    (serialized, per_room_k, room),
                ).fetchall()
                merged.extend((str(r["id"]), float(r["distance"])) for r in rows_r)
            merged.sort(key=lambda x: x[1])
            rows = merged[:limit]
            # Normalize to dict; distance is cosine distance when normalized embeddings used.
            # Convert to similarity-like score: 1 - distance, clamped.
            return {
                rid: max(0.0, 1.0 - dist)
                for rid, dist in rows
            }

        return {
            str(r["id"]): max(0.0, 1.0 - float(r["distance"]))
            for r in rows
        }

    @staticmethod
    def _serialize(embedding: list[float]) -> bytes:
        # sqlite-vec accepts compact float32 buffer via struct.
        import struct

        return struct.pack(f"<{len(embedding)}f", *embedding)
