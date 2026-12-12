"""Command-line interface for Memory Palace (`palace`)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from memory_palace import __version__
from memory_palace.engine import MemoryPalaceEngine, run_demo
from memory_palace.mcp_server import serve_stdio
from memory_palace.policy import AccessScope
from memory_palace.reports import render_output

HOST_SNIPPETS: dict[str, dict[str, Any]] = {
    "claude": {
        "target": ".claude/settings.json",
        "command": "claude plugin add https://github.com/himanshu5trpth/memory-palace",
        "mcpServers": {"memory-palace": {"command": "palace", "args": ["mcp"]}},
    },
    "antigravity": {
        "target": ".agents/plugins/marketplace.json",
        "command": "antigravity plugin install https://github.com/himanshu5trpth/memory-palace",
        "mcpServers": {"memory-palace": {"command": "palace", "args": ["mcp"]}},
    },
    "codex": {
        "target": "~/.codex/config.toml",
        "command": "codex --mcp 'palace mcp'",
        "mcpServers": {"memory-palace": {"command": "palace", "args": ["mcp"]}},
    },
}


def _load_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_scope(args: argparse.Namespace, cfg: dict[str, Any]) -> AccessScope:
    raw_rooms = args.scope or cfg.get("allowed_rooms") or args.room or "default"
    if isinstance(raw_rooms, str):
        rooms = tuple(r.strip() for r in raw_rooms.split(",") if r.strip())
    else:
        rooms = tuple(str(r) for r in raw_rooms)
    return AccessScope(
        principal=cfg.get("principal", "local-agent"),
        allowed_rooms=rooms or ("default",),
        allow_write=bool(getattr(args, "allow_write", False) or cfg.get("allow_write", False)),
        allow_erase=bool(getattr(args, "allow_erase", False) or cfg.get("allow_erase", False)),
    )


def _emit(payload: dict[str, Any], args: argparse.Namespace, jsonld_data: dict[str, Any] | None = None) -> None:
    if args.quiet and not args.output:
        return
    rendered = render_output(payload, args.format, no_color=args.no_color, jsonld_data=jsonld_data)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        if not args.quiet:
            print(f"Wrote {args.format} output to {out_path}")
    else:
        print(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="palace",
        description="Memory Palace: Remember the right thing, not everything.",
    )
    parser.add_argument("--version", action="version", version=f"palace {__version__}")
    parser.add_argument("--config", help="Path to JSON config file.")
    parser.add_argument("--db", default=".palace/memory.db", help="SQLite WAL database path.")
    parser.add_argument("--room", default="default", help="Target memory room.")
    parser.add_argument("--scope", help="Comma-separated allowed rooms for AccessScope.")
    parser.add_argument("--allow-write", action="store_true", help="Authorize mutating writes.")
    parser.add_argument("--allow-erase", action="store_true", help="Authorize cascade erasure.")
    parser.add_argument("--output", help="Write formatted output to file.")
    parser.add_argument(
        "--format",
        choices=["text", "json", "jsonld", "markdown", "html"],
        default="text",
        help="Output format.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print diagnostic details.")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout.")
    parser.add_argument("--dry-run", action="store_true", help="Preview mutations without writing.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Enable optional dense embeddings (requires memory-palace[dense]).",
    )
    parser.add_argument(
        "--dense-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model name when --dense is enabled.",
    )

    sub = parser.add_subparsers(dest="command")

    sub.add_parser("doctor", help="Check Python, SQLite FTS5, and workspace readiness.")
    sub.add_parser("demo", help="Run the 3-sprint bitemporal resumption demo.")
    sub.add_parser("inspect", help="Inspect rooms, counts, supersessions, and receipts.")
    sub.add_parser("verify", help="Verify FTS5 sync, supersessions, and erasure receipts.")
    sub.add_parser("export", help="Export scoped memory graph as JSON or JSON-LD.")
    sub.add_parser("mcp", help="Start stdio MCP 2026 JSON-RPC 2.0 server.")

    p_ingest = sub.add_parser("ingest", help="Ingest a local file into a scoped memory room.")
    p_ingest.add_argument("file", help="Path inside workspace to ingest.")
    p_ingest.add_argument("--kind", default="episodic", choices=["episodic", "semantic", "procedural"])
    p_ingest.add_argument("--tags", default="", help="Comma-separated tags.")
    p_ingest.add_argument("--valid-from", help="ISO-8601 start of validity.")

    p_rem = sub.add_parser("remember", help="Store a single episodic, semantic, or procedural memory.")
    p_rem.add_argument("--kind", default="semantic", choices=["episodic", "semantic", "procedural"])
    p_rem.add_argument("--title", required=True)
    p_rem.add_argument("--content", required=True)
    p_rem.add_argument("--tags", default="")
    p_rem.add_argument("--valid-from")
    p_rem.add_argument("--valid-until")

    p_rec = sub.add_parser("recall", help="Hybrid FTS5 + n-gram cosine + k-hop recall under token budget.")
    p_rec.add_argument("query", help="Search query.")
    p_rec.add_argument("--budget", type=int, default=400, help="Strict token budget.")
    p_rec.add_argument("--valid-at", help="ISO-8601 validity timestamp.")

    p_asof = sub.add_parser("as-of", help="Time-travel query at valid_at and known_at.")
    p_asof.add_argument("query", help="Search query.")
    p_asof.add_argument("--valid-at", required=True, help="ISO-8601 validity timestamp.")
    p_asof.add_argument("--known-at", help="ISO-8601 knowledge timestamp.")
    p_asof.add_argument("--budget", type=int, default=400)

    p_cor = sub.add_parser("correct", help="Memory Court: supersede an existing memory without overwrite.")
    p_cor.add_argument("--supersedes", required=True, help="ID of memory to supersede.")
    p_cor.add_argument("--title", required=True)
    p_cor.add_argument("--content", required=True)
    p_cor.add_argument("--reason", required=True)

    p_fgt = sub.add_parser("forget", help="Forget Me Not: cascade erase a record and derived claims.")
    p_fgt.add_argument("target_id", help="Memory ID to erase.")

    p_host = sub.add_parser("install-host", help="Print host installation manifest for claude, antigravity, or codex.")
    p_host.add_argument("host", choices=["claude", "antigravity", "codex"])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    try:
        cfg = _load_config(args.config)
        db_path = cfg.get("db", args.db)
        scope = _build_scope(args, cfg)

        if args.command == "doctor":
            conn = sqlite3.connect(":memory:")
            fts_ok = True
            dense_available = False
            dense_error = None
            dense_active = False
            dense_model = None
            try:
                try:
                    conn.execute("CREATE VIRTUAL TABLE _t USING fts5(x)")
                except sqlite3.OperationalError:
                    fts_ok = False
                try:
                    from memory_palace.dense import dense_available as _dense_available

                    dense_available = _dense_available()
                except Exception as exc:  # pragma: no cover - defensive
                    dense_error = str(exc)
                if args.dense and dense_available:
                    try:
                        from memory_palace.dense import DenseBackend

                        backend = DenseBackend(model_name=args.dense_model)
                        backend.load_sqlite_vec(conn)
                        backend.ensure_schema(conn)
                        dense_active = True
                        dense_model = backend.model_name
                    except Exception as exc:
                        dense_error = str(exc)
                elif args.dense and not dense_available:
                    dense_error = (
                        "Dense embeddings requested but optional dependencies are not installed. "
                        "Install with: pip install 'memory-palace[dense]'"
                    )
            finally:
                conn.close()
            payload = {
                "status": "ok" if fts_ok else "degraded",
                "version": __version__,
                "python": sys.version.split()[0],
                "sqlite_version": sqlite3.sqlite_version,
                "fts5_available": fts_ok,
                "dense_available": dense_available,
                "dense_enabled": dense_active,
                "dense_model": dense_model,
                "default_mode": "read-only (elephant librarian keeps keys holstered)",
            }
            if dense_error:
                payload["dense_error"] = dense_error
            _emit(payload, args)
            return 0 if fts_ok else 1

        if args.command == "demo":
            demo_db = ":memory:" if args.dry_run else db_path
            if demo_db != ":memory:" and Path(demo_db).exists():
                Path(demo_db).unlink()
            res = run_demo(db_path=demo_db)
            _emit(res, args)
            return 0

        if args.command == "install-host":
            _emit({"host": args.host, **HOST_SNIPPETS[args.host]}, args)
            return 0

        if args.command == "mcp":
            return serve_stdio(db_path=db_path)

        engine = MemoryPalaceEngine(
            db_path=db_path,
            dense=bool(getattr(args, "dense", False)),
            dense_model=getattr(args, "dense_model", "all-MiniLM-L6-v2"),
        )
        try:
            if args.command == "inspect":
                res = engine.inspect_palace(scope, room=args.room if "--room" in (argv or sys.argv) else None)
                _emit(res, args, jsonld_data=engine.storage.export_jsonld(scope.allowed_rooms))
                return 0

            if args.command == "verify":
                res = engine.verify_integrity(scope)
                _emit(res, args)
                return 0 if res["ok"] else 2

            if args.command == "export":
                jsonld = engine.storage.export_jsonld(scope.allowed_rooms)
                _emit(jsonld, args, jsonld_data=jsonld)
                return 0

            if args.command == "ingest":
                tags = [t.strip() for t in args.tags.split(",") if t.strip()]
                res = engine.ingest_file(
                    scope=scope,
                    room=args.room,
                    file_path=args.file,
                    memory_kind=args.kind,
                    tags=tags,
                    valid_from=args.valid_from,
                    dry_run=args.dry_run,
                )
                _emit(res, args)
                return 0

            if args.command == "remember":
                tags = [t.strip() for t in args.tags.split(",") if t.strip()]
                res = engine.remember(
                    scope=scope,
                    room=args.room,
                    memory_kind=args.kind,
                    title=args.title,
                    content=args.content,
                    tags=tags,
                    valid_from=args.valid_from,
                    valid_until=args.valid_until,
                    dry_run=args.dry_run,
                )
                _emit(res, args)
                return 0

            if args.command == "recall":
                res = engine.recall(
                    scope=scope,
                    query=args.query,
                    room=args.room if "--room" in (argv or sys.argv) else None,
                    token_budget=args.budget,
                    valid_at=args.valid_at,
                )
                _emit(res, args)
                return 0

            if args.command == "as-of":
                res = engine.as_of(
                    scope=scope,
                    query=args.query,
                    valid_at=args.valid_at,
                    known_at=args.known_at,
                    room=args.room if "--room" in (argv or sys.argv) else None,
                    token_budget=args.budget,
                )
                _emit(res, args)
                return 0

            if args.command == "correct":
                res = engine.correct(
                    scope=scope,
                    room=args.room,
                    supersedes_id=args.supersedes,
                    new_title=args.title,
                    new_content=args.content,
                    reason=args.reason,
                    dry_run=args.dry_run,
                )
                _emit(res, args)
                return 0

            if args.command == "forget":
                res = engine.forget(
                    scope=scope,
                    room=args.room,
                    target_id=args.target_id,
                    dry_run=args.dry_run,
                )
                _emit(res, args)
                return 0
        finally:
            engine.close()

    except (PermissionError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"palace error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
