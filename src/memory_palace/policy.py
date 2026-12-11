"""Access-scope isolation, secret redaction, path containment, and ActionIntent gates."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Patterns for secrets that must be redacted before any episode or claim is stored.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
    (
        "GENERIC_SECRET",
        re.compile(
            r"(?i)\b(?:api_key|apikey|secret|password|passwd|token|private_key)\s*[:=]\s*['\"]?([A-Za-z0-9._/+=-]{8,})['\"]?"
        ),
    ),
    (
        "PEM_BLOCK",
        re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+PRIVATE KEY-----"),
    ),
)


@dataclass(frozen=True)
class AccessScope:
    """Caller identity and room permissions enforced before and after retrieval."""

    principal: str = "local-agent"
    allowed_rooms: tuple[str, ...] = ("default",)
    allow_write: bool = False
    allow_erase: bool = False

    def can_read(self, room: str) -> bool:
        return "*" in self.allowed_rooms or room in self.allowed_rooms

    def can_write(self, room: str) -> bool:
        return self.allow_write and self.can_read(room)

    def can_erase(self, room: str) -> bool:
        return self.allow_erase and self.can_read(room)

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal": self.principal,
            "allowed_rooms": list(self.allowed_rooms),
            "allow_write": self.allow_write,
            "allow_erase": self.allow_erase,
        }


@dataclass(frozen=True)
class ActionIntent:
    """Digest-bound authorization token for mutating or destructive memory operations."""

    operation: str
    room: str
    principal: str
    payload_digest: str
    dry_run: bool = False

    @classmethod
    def create(
        cls,
        operation: str,
        room: str,
        principal: str,
        payload: dict[str, Any],
        dry_run: bool = False,
    ) -> "ActionIntent":
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(f"{operation}:{room}:{principal}:{canonical}".encode("utf-8")).hexdigest()
        return cls(
            operation=operation,
            room=room,
            principal=principal,
            payload_digest=digest,
            dry_run=dry_run,
        )

    def verify(self, payload: dict[str, Any]) -> bool:
        expected = self.create(
            operation=self.operation,
            room=self.room,
            principal=self.principal,
            payload=payload,
            dry_run=self.dry_run,
        )
        return expected.payload_digest == self.payload_digest


@dataclass
class RedactionResult:
    """Result of scanning and redacting secret patterns from raw text."""

    text: str
    redacted_count: int = 0
    matched_kinds: list[str] = field(default_factory=list)


def redact_secrets(text: str) -> RedactionResult:
    """Scrub secret patterns before persisting episodic or semantic records."""
    cleaned = text
    total = 0
    kinds: list[str] = []
    for label, pattern in SECRET_PATTERNS:
        matches = list(pattern.finditer(cleaned))
        if not matches:
            continue
        total += len(matches)
        if label not in kinds:
            kinds.append(label)
        if label == "GENERIC_SECRET":
            cleaned = pattern.sub(
                lambda m: m.group(0).replace(m.group(1), f"[REDACTED:{label}]"),
                cleaned,
            )
        else:
            cleaned = pattern.sub(f"[REDACTED:{label}]", cleaned)
    return RedactionResult(text=cleaned, redacted_count=total, matched_kinds=kinds)


def contain_path(base_dir: Path, target: str | Path) -> Path:
    """Resolve target path and ensure it stays strictly inside base_dir."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / target).resolve() if not Path(target).is_absolute() else Path(target).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise PermissionError(
            f"Path containment violation: '{candidate}' escapes workspace '{base_resolved}'."
        ) from exc
    return candidate


class PolicyGate:
    """Enforces read-only default, room isolation, and digest-bound ActionIntents."""

    def authorize_read(self, scope: AccessScope, room: str) -> None:
        if not scope.can_read(room):
            raise PermissionError(
                f"Access denied: principal '{scope.principal}' cannot read room '{room}'."
            )

    def authorize_write(self, scope: AccessScope, intent: ActionIntent, payload: dict[str, Any]) -> None:
        if not scope.can_read(intent.room):
            raise PermissionError(
                f"Access denied: principal '{scope.principal}' cannot access room '{intent.room}'."
            )
        if not scope.allow_write and not intent.dry_run:
            raise PermissionError(
                f"Write blocked: principal '{scope.principal}' is in read-only mode. Pass --allow-write or use --dry-run."
            )
        if not intent.verify(payload):
            raise PermissionError("ActionIntent digest mismatch: payload altered after intent creation.")

    def authorize_erase(self, scope: AccessScope, intent: ActionIntent, payload: dict[str, Any]) -> None:
        if not scope.can_read(intent.room):
            raise PermissionError(
                f"Access denied: principal '{scope.principal}' cannot access room '{intent.room}'."
            )
        if not scope.allow_erase and not intent.dry_run:
            raise PermissionError(
                f"Erasure blocked: principal '{scope.principal}' lacks erase permission. Pass --allow-erase or use --dry-run."
            )
        if not intent.verify(payload):
            raise PermissionError("ActionIntent digest mismatch: erasure payload altered.")
