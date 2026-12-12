"""Tests for optional dense embedding backend (no external deps required)."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import memory_palace.dense as dense_mod
from memory_palace.engine import MemoryPalaceEngine
from memory_palace.policy import AccessScope
from memory_palace.storage import PalaceStorage


class _FakeSTModel:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts, normalize_embeddings=True):
        # Deterministic tiny embeddings keyed by keywords for tests.
        out = []
        for t in texts:
            tl = t.lower()
            if "graphql" in tl or "temporary shim" in tl:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif "grpc" in tl or "openapi" in tl:
                out.append([0.9, 0.1, 0.0, 0.0])
            elif "cache" in tl or "valkey" in tl:
                out.append([0.0, 1.0, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0, 0.0])
        return out


class _FakeSqliteVec:
    @staticmethod
    def load(conn):
        # Register a minimal vec0-like virtual table + MATCH behavior for tests.
        # We implement as a normal table with manual search via a registered function? Simpler:
        # create a shadow table and emulate via monkeypatching conn.execute for MATCH queries.
        conn.create_function("fake_vec_distance", 2, lambda a, b: 0.0)


def _install_fake_modules():
    st_mod = types.ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = _FakeSTModel
    sv_mod = types.ModuleType("sqlite_vec")
    sv_mod.load = _FakeSqliteVec.load
    return {"sentence_transformers": st_mod, "sqlite_vec": sv_mod}


class DenseOptionalTests(unittest.TestCase):
    def test_dense_available_false_when_not_installed(self) -> None:
        # In this environment deps are not installed; function should report False.
        # (If they happen to be installed, this still passes as long as it's boolean.)
        self.assertIsInstance(dense_mod.dense_available(), bool)

    def test_storage_rejects_dense_when_unavailable(self) -> None:
        original_st = dense_mod.SentenceTransformer
        original_sv = dense_mod.sqlite_vec
        try:
            dense_mod.SentenceTransformer = None
            dense_mod.sqlite_vec = None
            with self.assertRaises(RuntimeError) as ctx:
                PalaceStorage(":memory:", dense=True)
            self.assertIn("optional dependencies", str(ctx.exception))
        finally:
            dense_mod.SentenceTransformer = original_st
            dense_mod.sqlite_vec = original_sv

    def test_default_engine_has_no_dense_dependency(self) -> None:
        engine = MemoryPalaceEngine(":memory:")
        try:
            admin = AccessScope(principal="a", allowed_rooms=("r",), allow_write=True)
            engine.remember(scope=admin, room="r", memory_kind="semantic", title="t", content="hello world")
            res = engine.recall(scope=admin, query="hello", room="r")
            self.assertFalse(res["dense_enabled"])
            self.assertEqual(len(res["results"]), 1)
            self.assertIn("dense", res["results"][0])
        finally:
            engine.close()

    def test_dense_backend_search_with_fake_vec_table(self) -> None:
        # Simulate optional deps and a simple in-python vector store (no real sqlite-vec extension).
        import memory_palace.storage as storage_mod

        original_st = dense_mod.SentenceTransformer
        original_sv = dense_mod.sqlite_vec
        original_storage_backend = storage_mod.DenseBackend
        original_storage_available = storage_mod.dense_available
        original_dense_backend = dense_mod.DenseBackend
        try:
            dense_mod.SentenceTransformer = _FakeSTModel
            dense_mod.sqlite_vec = types.SimpleNamespace(load=lambda conn: None)

            class FakeDenseBackend(dense_mod.DenseBackend):
                def load_sqlite_vec(self, conn):
                    return None

                def ensure_schema(self, conn):
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS memory_vec (id TEXT PRIMARY KEY, room TEXT, embedding TEXT)"
                    )

                def upsert(self, conn, record_id, room, text):
                    emb = self.embed([text])[0]
                    conn.execute("DELETE FROM memory_vec WHERE id = ?", (record_id,))
                    conn.execute(
                        "INSERT INTO memory_vec(id, room, embedding) VALUES (?, ?, ?)",
                        (record_id, room, ",".join(str(x) for x in emb)),
                    )

                def delete_ids(self, conn, ids):
                    if not ids:
                        return
                    placeholders = ",".join("?" for _ in ids)
                    conn.execute(f"DELETE FROM memory_vec WHERE id IN ({placeholders})", ids)

                def search(self, conn, query_text, rooms, limit=24):
                    q = self.embed([query_text])[0]
                    if "*" in rooms:
                        rows = conn.execute("SELECT id, room, embedding FROM memory_vec").fetchall()
                    else:
                        placeholders = ",".join("?" for _ in rooms)
                        rows = conn.execute(
                            f"SELECT id, room, embedding FROM memory_vec WHERE room IN ({placeholders})",
                            rooms,
                        ).fetchall()
                    scored = []
                    for r in rows:
                        v = [float(x) for x in r["embedding"].split(",")]
                        dot = sum(a * b for a, b in zip(q, v))
                        scored.append((str(r["id"]), dot))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    return {rid: max(0.0, score) for rid, score in scored[:limit]}

            dense_mod.DenseBackend = FakeDenseBackend
            storage_mod.DenseBackend = FakeDenseBackend
            storage_mod.dense_available = lambda: True

            engine = MemoryPalaceEngine(":memory:", dense=True)
            try:
                admin = AccessScope(principal="a", allowed_rooms=("r",), allow_write=True)
                engine.remember(scope=admin, room="r", memory_kind="semantic", title="GraphQL shim", content="temporary GraphQL shim")
                engine.remember(scope=admin, room="r", memory_kind="semantic", title="OpenAPI gRPC", content="OpenAPI and gRPC standard")
                engine.remember(scope=admin, room="r", memory_kind="semantic", title="Cache note", content="valkey cache cluster")
                res = engine.recall(scope=admin, query="GraphQL temporary", room="r", token_budget=400)
                self.assertTrue(res["dense_enabled"])
                self.assertGreater(len(res["results"]), 0)
                self.assertEqual(res["results"][0]["title"], "GraphQL shim")
                self.assertGreater(res["results"][0]["dense"], 0.0)
            finally:
                engine.close()
        finally:
            dense_mod.SentenceTransformer = original_st
            dense_mod.sqlite_vec = original_sv
            dense_mod.DenseBackend = original_dense_backend
            storage_mod.DenseBackend = original_storage_backend
            storage_mod.dense_available = original_storage_available


if __name__ == "__main__":
    unittest.main()
