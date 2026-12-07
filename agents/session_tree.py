"""Transactional conversation checkpoints and independent session branches."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SessionTreeError(ValueError):
    """The requested history is missing, incompatible, or no longer current."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    metadata_json TEXT NOT NULL,
    head_turn_id TEXT,
    FOREIGN KEY (id, head_turn_id) REFERENCES turns(session_id, id)
        DEFERRABLE INITIALLY DEFERRED
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    parent_id TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'partial', 'interrupted', 'failed')),
    user_text TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]',
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, id),
    FOREIGN KEY (session_id, parent_id) REFERENCES turns(session_id, id)
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, created_at);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    def __init__(self, path: Path):
        self.path = path
        self.artifacts_dir = path.parent / "artifacts"

    @contextmanager
    def _connection(self, *, write: bool = False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise SessionTreeError("Session database must be a regular file.")
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _session(connection, session_id: str):
        row = connection.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise SessionTreeError("Session not found.")
        return row

    @staticmethod
    def _resolve_turn(connection, session_id: str, reference: str):
        if not re.fullmatch(r"[a-f0-9]{4,32}", reference):
            raise SessionTreeError("Use a turn ID from /tree (at least four hexadecimal characters).")
        rows = connection.execute(
            "SELECT * FROM turns WHERE session_id = ? AND id LIKE ?", (session_id, reference + "%"),
        ).fetchall()
        if len(rows) != 1:
            raise SessionTreeError("Turn not found or ID is ambiguous. Use a longer ID from /tree.")
        return rows[0]

    @staticmethod
    def _path(connection, session_id: str, turn_id: str) -> list:
        path, seen = [], set()
        while turn_id is not None:
            if turn_id in seen:
                raise SessionTreeError("Cycle detected in conversation history.")
            seen.add(turn_id)
            row = connection.execute(
                "SELECT * FROM turns WHERE session_id = ? AND id = ?", (session_id, turn_id),
            ).fetchone()
            if row is None:
                raise SessionTreeError("Conversation history has a missing or foreign parent.")
            path.append(row)
            turn_id = row["parent_id"]
        path.reverse()
        return path

    @staticmethod
    def _snapshot(row, session_row) -> dict:
        data = json.loads(row["snapshot_json"])
        data.setdefault("contextState", {}).setdefault("workspace", data.get("metadata", {}).get("cwd"))
        # A copied checkpoint belongs to its new session, even though its messages are identical.
        session_metadata = json.loads(session_row["metadata_json"])
        data["metadata"] = {**session_metadata, **data.get("metadata", {})}
        for key in ("id", "startTime", "resumedFrom", "forkedFromTurn"):
            if key in session_metadata:
                data["metadata"][key] = session_metadata[key]
        data["tree"] = {"sessionId": session_row["id"], "turnId": row["id"]}
        return data

    def begin_turn(self, session_id: str, parent_id: str | None, data: dict, user_text: str,
                   *, kind: str = "chat") -> str:
        turn_id = uuid.uuid4().hex
        with self._connection(write=True) as connection:
            connection.execute(
                "INSERT OR IGNORE INTO sessions(id, metadata_json) VALUES (?, ?)",
                (session_id, _json(dict(data["metadata"], id=session_id))),
            )
            session = self._session(connection, session_id)
            busy = connection.execute(
                "SELECT 1 FROM turns WHERE session_id = ? AND status = 'running'", (session_id,),
            ).fetchone()
            if session["head_turn_id"] != parent_id or busy:
                raise SessionTreeError("Session changed or has an unfinished turn. Restore or fork a completed turn.")
            connection.execute(
                "INSERT INTO turns(id, session_id, parent_id, kind, status, user_text, snapshot_json, created_at) "
                "VALUES (?, ?, ?, ?, 'running', ?, ?, ?)",
                (turn_id, session_id, parent_id, kind, user_text, _json(data), _now()),
            )
        return turn_id

    def append_message(self, session_id: str, turn_id: str, message: dict) -> None:
        with self._connection(write=True) as connection:
            row = connection.execute(
                "SELECT messages_json, status FROM turns WHERE session_id = ? AND id = ?",
                (session_id, turn_id),
            ).fetchone()
            if row is None or row["status"] != "running":
                raise SessionTreeError("Only the active turn can receive messages.")
            messages = json.loads(row["messages_json"])
            messages.append(message)
            connection.execute("UPDATE turns SET messages_json = ? WHERE id = ?", (_json(messages), turn_id))

    def finish_turn(self, session_id: str, turn_id: str, data: dict, status: str) -> None:
        if status not in {"completed", "partial", "interrupted", "failed"}:
            raise SessionTreeError("Invalid turn status.")
        snapshot = _json(data)
        with self._connection(write=True) as connection:
            session = self._session(connection, session_id)
            row = self._resolve_turn(connection, session_id, turn_id)
            if row["status"] != "running":
                if row["status"] == status and row["snapshot_json"] == snapshot:
                    return
                raise SessionTreeError("Completed turns are immutable.")
            if session["head_turn_id"] != row["parent_id"]:
                raise SessionTreeError("The session head changed while saving this turn.")
            connection.execute(
                "UPDATE turns SET status = ?, snapshot_json = ? WHERE id = ?", (status, snapshot, turn_id),
            )
            connection.execute(
                "UPDATE sessions SET head_turn_id = ?, metadata_json = ? WHERE id = ?",
                (turn_id, _json(dict(data["metadata"], id=session_id)), session_id),
            )

    def load(self, session_id: str, turn_id: str | None = None) -> dict | None:
        if not self.path.exists():
            return None
        with self._connection() as connection:
            session = self._session(connection, session_id)
            if turn_id is not None:
                selected = self._resolve_turn(connection, session_id, turn_id)
                path = self._path(connection, session_id, selected["id"])
                if selected["status"] != "completed":
                    raise SessionTreeError("Select a completed turn. Partial or interrupted turns remain visible in /history.")
            else:
                path = self._path(connection, session_id, session["head_turn_id"])
                path = [row for row in path if row["status"] == "completed"]
            return self._snapshot(path[-1], session) if path else None

    def list_sessions(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT sessions.*, EXISTS(SELECT 1 FROM turns WHERE turns.session_id = sessions.id "
                "AND turns.status = 'completed') AS can_resume FROM sessions"
            )
            return [dict(json.loads(row["metadata_json"]), id=row["id"], headTurnId=row["head_turn_id"],
                         _canResume=bool(row["can_resume"])) for row in rows]

    def list_turns(self, session_id: str) -> list[dict]:
        if not self.path.exists():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, parent_id, kind, status, user_text, created_at FROM turns "
                "WHERE session_id = ? ORDER BY created_at, rowid", (session_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def history(self, session_id: str, turn_id: str) -> list[dict]:
        with self._connection() as connection:
            selected = self._resolve_turn(connection, session_id, turn_id)
            return [dict(row, messages=json.loads(row["messages_json"]))
                    for row in self._path(connection, session_id, selected["id"])]

    def fork(self, source_id: str, turn_id: str, new_id: str, metadata: dict) -> dict:
        with self._connection(write=True) as connection:
            self._session(connection, source_id)
            selected = self._resolve_turn(connection, source_id, turn_id)
            if selected["status"] != "completed":
                raise SessionTreeError("Fork requires a completed turn.")
            path = self._path(connection, source_id, selected["id"])
            metadata = dict(metadata, id=new_id, resumedFrom=source_id, forkedFromTurn=selected["id"], updatedAt=_now())
            connection.execute("INSERT INTO sessions(id, metadata_json) VALUES (?, ?)", (new_id, _json(metadata)))
            parent_id = None
            for row in path:
                copied_id = uuid.uuid4().hex
                connection.execute(
                    "INSERT INTO turns(id, session_id, parent_id, kind, status, user_text, messages_json, snapshot_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (copied_id, new_id, parent_id, row["kind"], row["status"], row["user_text"],
                     row["messages_json"], row["snapshot_json"], row["created_at"]),
                )
                parent_id = copied_id
            connection.execute("UPDATE sessions SET head_turn_id = ? WHERE id = ?", (parent_id, new_id))
            copied = self._resolve_turn(connection, new_id, parent_id)
            return self._snapshot(copied, self._session(connection, new_id))

    def import_legacy(self, session_id: str, data: dict) -> None:
        """Import exactly what survives in a JSON snapshot, without inventing lost rounds."""
        self.save_snapshot(session_id, data, import_only=True)

    def save_snapshot(self, session_id: str, data: dict, *, import_only: bool = False) -> None:
        """Compatibility entry point for callers that save a complete session at once."""
        with self._connection(write=True) as connection:
            previous = connection.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if previous is not None and import_only:
                return
            if connection.execute(
                "SELECT 1 FROM turns WHERE session_id = ? AND status = 'running'", (session_id,),
            ).fetchone():
                raise SessionTreeError("Cannot replace context while a turn is running.")
            metadata = dict(data["metadata"], id=session_id)
            metadata.setdefault("protocol", "openai" if data.get("openaiMessages") else "anthropic")
            metadata.setdefault("updatedAt", _now())
            turn_id = uuid.uuid4().hex
            messages = data.get("openaiMessages") or data.get("anthropicMessages") or []
            connection.execute("INSERT OR IGNORE INTO sessions(id, metadata_json) VALUES (?, ?)", (session_id, _json(metadata)))
            connection.execute(
                "INSERT INTO turns(id, session_id, parent_id, kind, status, user_text, messages_json, snapshot_json, created_at) "
                "VALUES (?, ?, ?, ?, 'completed', ?, ?, ?, ?)",
                (turn_id, session_id, previous["head_turn_id"] if previous else None,
                 "import" if import_only else "checkpoint", "Imported JSON snapshot" if import_only else "Saved context snapshot",
                 _json(messages), _json(data), _now()),
            )
            connection.execute(
                "UPDATE sessions SET head_turn_id = ?, metadata_json = ? WHERE id = ?",
                (turn_id, _json(metadata), session_id),
            )
