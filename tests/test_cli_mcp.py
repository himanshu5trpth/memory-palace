"""Tests for CLI subcommands, flags, and stdio MCP 2026 JSON-RPC 2.0 server."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_palace.cli import main
from memory_palace.mcp_server import PalaceMCPServer


class CliAndMcpTests(unittest.TestCase):
    def test_cli_doctor_and_dry_run_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--no-color", "--format", "json", "doctor"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["status"], "ok")
        self.assertTrue(doc["fts5_available"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["--dry-run", "--format", "json", "demo"])
        self.assertEqual(rc2, 0)
        demo_doc = json.loads(buf2.getvalue())
        self.assertTrue(demo_doc["cross_room_blocked"])

    def test_cli_install_host_variants(self) -> None:
        for host in ("claude", "antigravity", "codex"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--format", "json", "install-host", host])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["host"], host)

    def test_cli_output_html_dossier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "dossier.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--dry-run", "--format", "html", "--output", str(out_file), "demo"])
            self.assertEqual(rc, 0)
            content = out_file.read_text(encoding="utf-8")
            self.assertIn("Bitemporal Memory Alcove Dossier", content)

    def test_mcp_server_initialize_and_tools(self) -> None:
        server = PalaceMCPServer(":memory:")
        try:
            init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertIsNotNone(init_resp)
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "memory-palace")

            list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tools = [t["name"] for t in list_resp["result"]["tools"]]
            self.assertIn("palace_recall", tools)
            self.assertIn("palace_forget", tools)

            call_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "palace_remember",
                        "arguments": {
                            "room": "lab",
                            "memory_kind": "semantic",
                            "title": "Protocol",
                            "content": "Use JSON-LD",
                            "allow_write": True,
                        },
                    },
                }
            )
            self.assertFalse(call_resp["result"]["isError"])
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
