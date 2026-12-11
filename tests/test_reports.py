"""Tests for report rendering (text, markdown, json, jsonld, html)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_palace.engine import run_demo
from memory_palace.reports import render_output


class ReportsTests(unittest.TestCase):
    def test_all_render_formats(self) -> None:
        demo = run_demo(":memory:")
        text_out = render_output(demo, "text", no_color=True)
        self.assertIn("Memory Palace // Apollo Three-Sprint Resumption", text_out)

        md_out = render_output(demo, "markdown")
        self.assertIn("# Apollo Three-Sprint Resumption", md_out)

        json_out = render_output(demo, "json")
        self.assertEqual(json.loads(json_out)["redacted_secret_count"], 1)

        html_out = render_output(demo, "html")
        self.assertIn("Bitemporal Memory Alcove Dossier", html_out)
        self.assertIn("Forget Me Not", html_out)


if __name__ == "__main__":
    unittest.main()
