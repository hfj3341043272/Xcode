"""Render and record a draft of a selected repository Review Skill."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .frontmatter import format_frontmatter, parse_frontmatter

USAGE_LOG = "usage.jsonl"
ONLINE_PROVENANCE_LOG = "online_provenance.jsonl"


def get_evolution_dir(project_root: Path) -> Path:
    workspace = project_root.resolve()
    directory = workspace / ".bear" / "skill-evolution"
    if directory.resolve() != directory:
        raise PermissionError("Skill state needs a regular directory inside the workspace.")
    return directory


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise PermissionError("The Skill log path must not be redirected.")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def record_skill_event(run_dir: Path, log: str, **event: Any) -> None:
    _append_jsonl(get_evolution_dir(run_dir) / log, {"time": _utc_now(), **event})


def _parse_int(value: str | None, default: int = 0) -> int:
    try:
        return int(str(value or "").strip())
    except ValueError:
        return default


def _bump_patch(version: str | None) -> str:
    raw = str(version or "0.1.0").strip()
    parts = raw.split(".")
    if len(parts) < 3 or not all(p.isdigit() for p in parts[:3]):
        return "0.1.1"
    parts[2] = str(int(parts[2]) + 1)
    return ".".join(parts[:3])


def _append_merge_guidance(body: str, guidance: str) -> str:
    notes_marker = "\n## Evolution Notes\n"
    current, heading, notes = body.partition(notes_marker)
    rules_marker = "\n## Additional guidance from merge\n"
    _, rules_heading, rules = current.rpartition(rules_marker)
    continue_list = rules_heading and not re.search(r"^#{1,2}\s", rules, re.MULTILINE)
    separator = "\n" if continue_list else "\n" + rules_marker + "\n"
    return current.rstrip() + separator + guidance.strip() + ("\n" + heading + notes if heading else "")


def merge_checklist(current: str, guidance: str) -> tuple[str, str]:
    parsed = parse_frontmatter(current)
    meta = dict(parsed.meta)
    meta["version"] = _bump_patch(meta.get("version"))
    meta["last-evolved"] = _utc_now()
    meta["evolution-count"] = _parse_int(meta.get("evolution-count")) + 1
    return format_frontmatter(meta, _append_merge_guidance(parsed.body, guidance).rstrip() + "\n"), meta["version"]
