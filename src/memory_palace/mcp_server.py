"""Stdio MCP 2026 JSON-RPC 2.0 server for Memory Palace."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from memory_palace import __version__
from memory_palace.engine import MemoryPalaceEngine
from memory_palace.policy import AccessScope

MCP_PROTOCOL_VERSION = "2025-11-25"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "palace_remember",
        "description": "Store an episodic, semantic, or procedural memory into a scoped room with secret redaction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "default": "default"},
                "memory_kind": {"type": "string", "enum": ["episodic", "semantic", "procedural"]},
                "title": {"type": "string"},
                "content": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "valid_from": {"type": "string"},
                "valid_until": {"type": "string"},
                "allow_write": {"type": "boolean", "default": False},
            },
            "required": ["memory_kind", "title", "content"],
        },
    },
    {
        "name": "palace_recall",
        "description": "Retrieve bitemporally valid, scope-filtered memories under a strict token budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "room": {"type": "string"},
                "token_budget": {"type": "integer", "default": 400},
                "valid_at": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "palace_as_of",
        "description": "Time-travel query returning what was valid at valid_at and known by known_at.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "valid_at": {"type": "string"},
                "known_at": {"type": "string"},
                "room": {"type": "string"},
                "token_budget": {"type": "integer", "default": 400},
            },
            "required": ["query", "valid_at"],
        },
    },
    {
        "name": "palace_correct",
        "description": "Memory Court: append a non-destructive supersession chain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "default": "default"},
                "supersedes_id": {"type": "string"},
                "new_title": {"type": "string"},
                "new_content": {"type": "string"},
                "reason": {"type": "string"},
                "allow_write": {"type": "boolean", "default": False},
            },
            "required": ["supersedes_id", "new_title", "new_content", "reason"],
        },
    },
    {
        "name": "palace_forget",
        "description": "Forget Me Not: cascade erase a record and derived claims, returning a SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "default": "default"},
                "target_id": {"type": "string"},
                "allow_erase": {"type": "boolean", "default": False},
            },
            "required": ["target_id"],
        },
    },
    {
        "name": "palace_inspect",
        "description": "Inspect rooms, active/superseded counts, and cryptographic erasure receipts.",
        "inputSchema": {
            "type": "object",
            "properties": {"room": {"type": "string"}},
        },
    },
]


class PalaceMCPServer:
    """Line-delimited JSON-RPC 2.0 handler over stdio."""

    def __init__(self, db_path: str | Path = ".palace/memory.db") -> None:
        self.engine = MemoryPalaceEngine(db_path=db_path)

    def close(self) -> None:
        self.engine.close()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {"name": "memory-palace", "version": __version__},
                    "capabilities": {"tools": {"listChanged": False}},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                result = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2, default=str)}],
                        "isError": False,
                    },
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        room = args.get("room", "default")
        scope = AccessScope(
            principal="mcp-client",
            allowed_rooms=(room,) if room else ("default",),
            allow_write=bool(args.get("allow_write", False)),
            allow_erase=bool(args.get("allow_erase", False)),
        )
        if name == "palace_remember":
            return self.engine.remember(
                scope=scope,
                room=room,
                memory_kind=args["memory_kind"],
                title=args["title"],
                content=args["content"],
                tags=args.get("tags"),
                valid_from=args.get("valid_from"),
                valid_until=args.get("valid_until"),
            )
        if name == "palace_recall":
            return self.engine.recall(
                scope=scope,
                query=args["query"],
                room=args.get("room"),
                token_budget=int(args.get("token_budget", 400)),
                valid_at=args.get("valid_at"),
            )
        if name == "palace_as_of":
            return self.engine.as_of(
                scope=scope,
                query=args["query"],
                valid_at=args["valid_at"],
                known_at=args.get("known_at"),
                room=args.get("room"),
                token_budget=int(args.get("token_budget", 400)),
            )
        if name == "palace_correct":
            return self.engine.correct(
                scope=scope,
                room=room,
                supersedes_id=args["supersedes_id"],
                new_title=args["new_title"],
                new_content=args["new_content"],
                reason=args["reason"],
            )
        if name == "palace_forget":
            return self.engine.forget(scope=scope, room=room, target_id=args["target_id"])
        if name == "palace_inspect":
            return self.engine.inspect_palace(scope, room=args.get("room"))
        raise ValueError(f"Unknown MCP tool: {name}")


def serve_stdio(db_path: str | Path = ".palace/memory.db") -> int:
    server = PalaceMCPServer(db_path=db_path)
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = server.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        server.close()
    return 0
