"""Tests for MemoryPalaceEngine: rooms, bitemporal as-of, knapsack, court, forget, demo."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_palace.engine import MemoryPalaceEngine, pack_knapsack, run_demo
from memory_palace.policy import AccessScope


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.admin = AccessScope(
            principal="admin",
            allowed_rooms=("work", "secret"),
            allow_write=True,
            allow_erase=True,
        )
        self.reader = AccessScope(
            principal="reader",
            allowed_rooms=("work",),
            allow_write=False,
            allow_erase=False,
        )

    def test_knapsack_strictly_respects_token_budget(self) -> None:
        items = [
            {"id": "a", "score": 0.9, "token_count": 60},
            {"id": "b", "score": 0.8, "token_count": 50},
            {"id": "c", "score": 0.7, "token_count": 40},
        ]
        chosen, used, dropped = pack_knapsack(items, token_budget=95)
        self.assertLessEqual(used, 95)
        self.assertEqual({c["id"] for c in chosen}, {"b", "c"})
        self.assertEqual(dropped, 1)

    def test_bitemporal_as_of_and_supersession(self) -> None:
        engine = MemoryPalaceEngine(":memory:")
        try:
            r1 = engine.remember(
                scope=self.admin,
                room="work",
                memory_kind="semantic",
                title="Old Cache",
                content="Use Redis v6 for session cache.",
                valid_from="2026-01-01T00:00:00Z",
                known_at="2026-01-01T00:00:00Z",
                seed_id="mem-old",
            )
            self.assertEqual(r1["record"]["id"], "mem-old")
            engine.remember(
                scope=self.admin,
                room="work",
                memory_kind="procedural",
                title="Temp Shim",
                content="Use temporary local cache shim.",
                valid_from="2026-02-01T00:00:00Z",
                valid_until="2026-02-20T00:00:00Z",
                known_at="2026-02-01T00:00:00Z",
                seed_id="mem-temp",
            )
            engine.correct(
                scope=self.admin,
                room="work",
                supersedes_id="mem-old",
                new_title="New Cache",
                new_content="Use Valkey cluster for session cache.",
                reason="Migrated off Redis v6",
                valid_from="2026-03-01T00:00:00Z",
                known_at="2026-03-01T00:00:00Z",
                seed_id="mem-new",
            )

            # Time travel to Feb 10: temp shim is valid, mem-new is not yet known/valid.
            feb = engine.as_of(
                scope=self.reader,
                query="session cache shim",
                valid_at="2026-02-10T00:00:00Z",
                room="work",
                token_budget=200,
            )
            feb_ids = {r["id"] for r in feb["results"]}
            self.assertIn("mem-temp", feb_ids)
            self.assertNotIn("mem-new", feb_ids)

            # Current recall: mem-old is superseded, mem-temp is expired, mem-new is active.
            now = engine.recall(
                scope=self.reader,
                query="session cache Valkey Redis shim",
                room="work",
                valid_at="2026-03-10T00:00:00Z",
                known_at="2026-03-10T00:00:00Z",
                token_budget=200,
            )
            now_ids = {r["id"] for r in now["results"]}
            self.assertEqual(now_ids, {"mem-new"})
        finally:
            engine.close()

    def test_cross_room_isolation_and_cascade_forget(self) -> None:
        engine = MemoryPalaceEngine(":memory:")
        try:
            engine.remember(
                scope=self.admin,
                room="secret",
                memory_kind="semantic",
                title="Vault Key",
                content="Secret vault details.",
                seed_id="mem-sec",
            )
            with self.assertRaises(PermissionError):
                engine.recall(scope=self.reader, query="Vault", room="secret")

            engine.remember(
                scope=self.admin,
                room="work",
                memory_kind="episodic",
                title="Root Episode",
                content="User email bob@example.org",
                seed_id="mem-root",
            )
            engine.remember(
                scope=self.admin,
                room="work",
                memory_kind="semantic",
                title="Derived Claim",
                content="Derived from root episode.",
                derived_from_id="mem-root",
                seed_id="mem-child",
            )
            f_res = engine.forget(scope=self.admin, room="work", target_id="mem-root")
            rcpt = f_res["receipt"]
            self.assertEqual(rcpt["erased_ids"], ["mem-child", "mem-root"])
            self.assertEqual(rcpt["post_count"], 0)
            self.assertTrue(engine.verify_integrity(self.admin)["ok"])
        finally:
            engine.close()

    def test_ingest_file_with_containment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            note = ws / "sprint.md"
            note.write_text("First paragraph about gRPC.\n\nSecond paragraph about tests.", encoding="utf-8")
            engine = MemoryPalaceEngine(":memory:", workspace_root=ws)
            try:
                res = engine.ingest_file(scope=self.admin, room="work", file_path="sprint.md")
                self.assertEqual(res["ingested_count"], 2)
            finally:
                engine.close()

    def test_demo_fixture_end_to_end(self) -> None:
        res = run_demo(":memory:")
        self.assertGreaterEqual(res["redacted_secret_count"], 1)
        self.assertTrue(res["cross_room_blocked"])
        self.assertTrue(res["integrity"]["ok"])
        self.assertEqual(res["forget_receipt"]["erased_ids"], ["mem-s1-pii", "mem-s1-pii-derived"])


if __name__ == "__main__":
    unittest.main()
