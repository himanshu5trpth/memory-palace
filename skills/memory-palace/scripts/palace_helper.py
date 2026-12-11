"""Reusable helper for Memory Palace skill workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memory_palace.engine import MemoryPalaceEngine
from memory_palace.policy import AccessScope


def load_sprint_fixture(fixture_path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(fixture_path).read_text(encoding="utf-8"))


def quick_recall(db_path: str | Path, room: str, query: str, token_budget: int = 300) -> dict[str, Any]:
    engine = MemoryPalaceEngine(db_path=db_path)
    try:
        scope = AccessScope(principal="skill-helper", allowed_rooms=(room,))
        return engine.recall(scope=scope, query=query, room=room, token_budget=token_budget)
    finally:
        engine.close()
