"""Tests for policy gates, secret redaction, path containment, and SQLite/JSON-LD storage."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_palace.policy import AccessScope, ActionIntent, PolicyGate, contain_path, redact_secrets
from memory_palace.storage import PalaceStorage


class PolicyAndStorageTests(unittest.TestCase):
    def test_secret_redaction_catches_keys_and_tokens(self) -> None:
        raw = "Deploy with api_key=sk-proj1234567890abcdef and AKIAIOSFODNN7EXAMPLE"
        res = redact_secrets(raw)
        self.assertGreaterEqual(res.redacted_count, 2)
        self.assertNotIn("sk-proj1234567890abcdef", res.text)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", res.text)

    def test_read_only_default_blocks_write_and_erase(self) -> None:
        gate = PolicyGate()
        ro_scope = AccessScope(principal="reader", allowed_rooms=("alpha",))
        payload = {"title": "t"}
        intent = ActionIntent.create("remember", "alpha", "reader", payload)
        with self.assertRaises(PermissionError):
            gate.authorize_write(ro_scope, intent, payload)
        with self.assertRaises(PermissionError):
            gate.authorize_erase(ro_scope, intent, payload)

    def test_action_intent_detects_tampering(self) -> None:
        gate = PolicyGate()
        scope = AccessScope(principal="writer", allowed_rooms=("alpha",), allow_write=True)
        payload = {"title": "original"}
        intent = ActionIntent.create("remember", "alpha", "writer", payload)
        with self.assertRaises(PermissionError):
            gate.authorize_write(scope, intent, {"title": "tampered"})

    def test_path_containment_blocks_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inside = contain_path(base, "notes/sprint.md")
            self.assertTrue(str(inside).startswith(str(base.resolve())))
            with self.assertRaises(PermissionError):
                contain_path(base, "../outside.txt")

    def test_jsonld_export_contains_context_and_graph(self) -> None:
        storage = PalaceStorage(":memory:")
        try:
            storage.insert_memory(
                {
                    "id": "mem-1",
                    "room": "alpha",
                    "memory_kind": "semantic",
                    "title": "Test",
                    "content": "Content",
                    "tags": ["t1"],
                    "entities": [],
                    "source_uri": "cli://test",
                    "source_hash": "abc",
                    "span_start": 0,
                    "span_end": 7,
                    "valid_from": "2026-01-01T00:00:00Z",
                    "valid_until": None,
                    "known_at": "2026-01-01T00:00:00Z",
                    "confidence": 0.9,
                    "token_count": 3,
                }
            )
            doc = storage.export_jsonld(("alpha",))
            self.assertIn("@context", doc)
            self.assertEqual(len(doc["@graph"]), 1)
            self.assertEqual(doc["@graph"][0]["@type"], "MemoryRecord")
        finally:
            storage.close()


if __name__ == "__main__":
    unittest.main()
