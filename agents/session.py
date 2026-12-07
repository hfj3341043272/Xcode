#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory import get_project_id
from .storage import atomic_write_text
from .session_tree import SessionStore, SessionTreeError

SESSION_DIR = Path.home() / ".bear-code" / "sessions"
_SESSION_ID = re.compile(r"[a-f0-9]{8}|[a-f0-9]{32}")


def get_project_session_dir(workspace: Path | None = None) -> Path:
    root = (workspace or Path.cwd()).resolve()
    directory = root / ".bear" / "sessions"
    if not directory.resolve().is_relative_to(root):
        raise PermissionError("Session artifacts must stay inside the workspace.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_session_store() -> SessionStore:
    return SessionStore(SESSION_DIR / "sessions.sqlite3")


def save_session(session_id: str, data: dict[str, Any], *, turn_id: str | None = None,
                 status: str = "completed") -> None:
    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError("Invalid session ID.")
    if turn_id is not None:
        get_session_store().finish_turn(session_id, turn_id, data, status)
        return
    get_session_store().save_snapshot(session_id, data)


def save_folded_session_memory(
    session_id: str, record: dict[str, Any], *, workspace: Path | None = None,
    previous_messages: list[dict] | None = None,
) -> None:
    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError("Invalid session ID.")
    directory = get_project_session_dir(workspace)
    if previous_messages is not None:
        backup = directory / f"{session_id}.fold-{record['fold_number']}.json"
        atomic_write_text(backup, json.dumps(previous_messages, ensure_ascii=False, indent=2))
        record["previous_history_file"] = backup.name
    line = json.dumps(record, ensure_ascii=False)
    history = directory / f"{session_id}.folded-memory.jsonl"
    if history.is_symlink():
        raise PermissionError("Fold history must be a regular session file.")
    with history.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    atomic_write_text(
        directory / f"{session_id}.folded-memory.latest.json", json.dumps(record, ensure_ascii=False, indent=2)
    )


def load_session(session_id: str) -> dict[str, Any] | None:
    if not _SESSION_ID.fullmatch(session_id):
        return None
    store = get_session_store()
    if any(row["id"] == session_id for row in store.list_sessions()):
        return store.load(session_id)
    data = _load_legacy_session(session_id)
    if data is not None:
        data["metadata"].setdefault(
            "updatedAt", datetime.fromtimestamp((SESSION_DIR / f"{session_id}.json").stat().st_mtime, timezone.utc).isoformat(),
        )
        store.import_legacy(session_id, data)
        return store.load(session_id)
    return None


def _load_legacy_session(session_id: str) -> dict[str, Any] | None:
    path = SESSION_DIR / f"{session_id}.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) and isinstance(data.get("metadata"), dict) else None
    except (OSError, ValueError) as exc:
        logging.warning("Could not read session %s: %s", session_id, type(exc).__name__)
        return None


def list_sessions() -> list[dict[str, Any]]:
    results = get_session_store().list_sessions()
    stored_ids = {row["id"] for row in results}
    for path in SESSION_DIR.glob("*.json"):
        if not _SESSION_ID.fullmatch(path.stem) or path.stem in stored_ids:
            continue
        data = _load_legacy_session(path.stem)
        if data is None:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        metadata = dict(data["metadata"], id=path.stem)
        if "protocol" not in metadata:
            metadata["protocol"] = "openai" if data.get("openaiMessages") else "anthropic"
        metadata.setdefault("updatedAt", datetime.fromtimestamp(mtime, timezone.utc).isoformat())
        metadata["_mtime"] = mtime
        results.append(metadata)
    return results


def session_matches(metadata: dict, workspace: Path, protocol: str | None = None) -> bool:
    project_id = get_project_id(workspace)
    stored_project = metadata.get("projectId")
    cwd = metadata.get("cwd")
    try:
        same_project = (
            project_id == stored_project if project_id and stored_project
            else isinstance(cwd, str) and bool(cwd) and Path(cwd).resolve() == workspace.resolve()
        )
    except (OSError, RuntimeError, ValueError):
        return False
    return same_project and (protocol is None or metadata.get("protocol") == protocol)


def compatible_sessions(workspace: Path, *, protocol: str) -> list[dict]:
    return sorted(
        (row for row in list_sessions() if session_matches(row, workspace, protocol)),
        key=lambda row: str(row.get("updatedAt", "")), reverse=True,
    )


def resolve_session_id(reference: str, workspace: Path, *, protocol: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{4,32}", reference):
        raise SessionTreeError("Use a session ID from /sessions.")
    matches = [row["id"] for row in compatible_sessions(workspace, protocol=protocol)
               if row["id"].startswith(reference)]
    if len(matches) != 1:
        raise SessionTreeError("Session not found in this project/protocol, or ID is ambiguous.")
    return matches[0]


def get_latest_session_id(workspace: Path | None = None, *, protocol: str | None = None) -> str | None:
    root = (workspace or Path.cwd()).resolve()
    sessions = [metadata for metadata in list_sessions()
                if session_matches(metadata, root, protocol) and metadata.get("_canResume", True)]

    def updated_at(metadata: dict[str, Any]) -> tuple[float, float]:
        try:
            value = datetime.fromisoformat(str(metadata["updatedAt"]))
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return value.timestamp(), metadata.get("_mtime", 0)
        except (OSError, OverflowError, ValueError):
            return metadata.get("_mtime", 0), metadata.get("_mtime", 0)

    return max(sessions, key=updated_at)["id"] if sessions else None

