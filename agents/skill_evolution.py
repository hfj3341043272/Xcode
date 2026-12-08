from __future__ import annotations

import json
import os
import re
import time
import hashlib
from pathlib import Path
from typing import Any

from .frontmatter import format_frontmatter, parse_frontmatter
from .storage import atomic_write_bytes, atomic_write_text


USAGE_LOG = "usage.jsonl"
ONLINE_PROVENANCE_LOG = "online_provenance.jsonl"
ONLINE_PROVENANCE_INDEX = "online_skill_provenance.json"
SKILL_USAGE_STATS = "skill_usage_stats.json"
HISTORY_DIR = "history"


def get_evolution_dir(project_root: Path | None = None) -> Path:
    workspace = (project_root or Path.cwd()).resolve()
    directory = workspace / ".bear" / "skill-evolution"
    if directory.resolve() != directory:
        raise PermissionError("Skill state needs a regular directory inside the workspace.")
    return directory


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise PermissionError("The Skill log path must not be redirected.")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise PermissionError("The Skill state path must not be redirected.")
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _safe_skill_slug(name: str) -> str:
    raw = str(name or "").strip()
    slug = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "-", raw)
    slug = re.sub(r"-{2,}", "-", slug).strip("-.")
    if slug:
        return slug[:120].rstrip("-.") or slug[:120]
    if raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        return f"skill-{digest}"
    return "unknown"


def _preview(value: object, limit: int = 500) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def _compact_messages(messages: list[dict[str, Any]], *, max_messages: int = 12, max_chars: int = 4000) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in list(messages or [])[-max_messages:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        out.append({"role": role, "content": _preview(content, max_chars)})
    return out


def record_skill_invocation(
    *,
    skill_name: str,
    source: str,
    context: str,
    args: object = "",
    project_root: Path | None = None,
) -> None:
    row = {
        "event": "invoke",
        "time": _utc_now(),
        "skill": skill_name,
        "source": source,
        "context": context,
        "args_preview": _preview(args),
    }
    _append_jsonl(get_evolution_dir(project_root) / USAGE_LOG, row)


def record_skill_feedback(
    *,
    skill_name: str,
    rating: str,
    note: str = "",
) -> None:
    row = {
        "event": "feedback",
        "time": _utc_now(),
        "skill": skill_name,
        "rating": str(rating or "").strip(),
        "note": _preview(note, 1200),
    }
    _append_jsonl(get_evolution_dir() / USAGE_LOG, row)


def record_online_skill_provenance(
    *,
    action: str,
    skill_name: str = "",
    result: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    retrieved_reference: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
    error: str = "",
    project_root: Path | None = None,
) -> None:
    row = {
        "event": "online_ingest",
        "time": _utc_now(),
        "action": str(action or "none").strip() or "none",
        "skill": str(skill_name or "").strip(),
        "ok": bool((result or {}).get("ok")) if result is not None else not bool(error),
        "result": result or {},
        "messages": _compact_messages(list(messages or [])),
        "retrieved_reference": retrieved_reference or {},
        "decision": decision or {},
        "error": _preview(error, 1200),
    }
    root = get_evolution_dir(project_root)
    _append_jsonl(root / ONLINE_PROVENANCE_LOG, row)
    _update_online_provenance_index(row, root=root)


def _update_online_provenance_index(row: dict[str, Any], *, root: Path) -> None:
    skill = str(row.get("skill") or "").strip()
    if not skill:
        return
    path = root / ONLINE_PROVENANCE_INDEX
    index = _read_json(path, {})
    item = index.setdefault(
        skill,
        {
            "skill": skill,
            "source_count": 0,
            "history_count": 0,
            "sources": [],
            "version_timeline": [],
            "usage": {},
        },
    )
    result = row.get("result") if isinstance(row.get("result"), dict) else {}
    item["current_version"] = result.get("version") or item.get("current_version", "")
    item["last_action"] = row.get("action")
    item["last_time"] = row.get("time")
    item["last_ok"] = row.get("ok")
    item["last_error"] = row.get("error", "")
    item["source_count"] = int(item.get("source_count", 0)) + 1
    source = {
        "time": row.get("time"),
        "action": row.get("action"),
        "ok": row.get("ok"),
        "messages": row.get("messages", []),
        "retrieved_reference": row.get("retrieved_reference", {}),
        "decision": row.get("decision", {}),
        "error": row.get("error", ""),
    }
    sources = list(item.get("sources") or [])
    sources.append(source)
    item["sources"] = sources[-20:]
    item["history_count"] = len(sources)
    if result.get("version"):
        timeline = list(item.get("version_timeline") or [])
        timeline.append({"time": row.get("time"), "version": result.get("version"), "action": row.get("action")})
        item["version_timeline"] = timeline[-50:]
    index[skill] = item
    _write_json(path, index)


def _parse_int(value: str | None, default: int = 0) -> int:
    try:
        return int(str(value or "").strip())
    except Exception:
        return default


def _bump_patch(version: str | None) -> str:
    raw = str(version or "0.1.0").strip()
    parts = raw.split(".")
    if len(parts) < 3 or not all(p.isdigit() for p in parts[:3]):
        return "0.1.1"
    parts[2] = str(int(parts[2]) + 1)
    return ".".join(parts[:3])


def _find_skill_file_by_name(base_dir: Path, skill_name: str) -> Path | None:
    if not base_dir.is_dir() or base_dir.resolve() != base_dir:
        return None
    wanted = str(skill_name or "").strip()
    for entry in sorted(base_dir.iterdir()):
        if not entry.is_dir() or entry.resolve() != entry:
            continue
        skill_file = entry / "SKILL.md"
        if not skill_file.is_file() or skill_file.is_symlink():
            continue
        try:
            parsed = parse_frontmatter(skill_file.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        name = parsed.meta.get("name") or entry.name
        if name == wanted:
            return skill_file
    return None


def resolve_skill_file(
    skill_name: str, *, target: str = "active", active_dir: str = "", project_root: Path | None = None,
) -> Path | None:
    target = (target or "active").strip().lower()
    if project_root is not None:
        if target != "project":
            raise ValueError("An explicit Skill workspace expects the project target.")
        return _find_skill_file_by_name(project_root.resolve() / ".bear" / "skills", skill_name)
    if target == "active" and active_dir:
        active = Path(active_dir)
        roots = {_skills_root("project"), _skills_root("user")}
        skill_file = active / "SKILL.md"
        if active.parent in roots and skill_file.is_file() and skill_file.resolve() == skill_file:
            return skill_file

    if target in ("project", "active"):
        found = _find_skill_file_by_name(_skills_root("project"), skill_name)
        if found:
            return found

    if target in ("user", "active"):
        found = _find_skill_file_by_name(_skills_root("user"), skill_name)
        if found:
            return found

    return None


def _skills_root(target: str) -> Path:
    target = (target or "project").strip().lower()
    if target == "user":
        return Path.home().resolve() / ".bear" / "skills"
    if target != "project":
        raise ValueError("Skill target must be project or user.")
    return Path.cwd().resolve() / ".bear" / "skills"


def _normalize_context(context: str | None) -> str:
    return "fork" if str(context or "").strip().lower() == "fork" else "inline"


def _normalize_allowed_tools(value: object) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("allowed-tools must contain tool names.")
        return [item.strip() for item in value]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    raise ValueError("allowed-tools must be a list or comma-separated text.")


def _skill_body(instructions: str, evidence: str = "") -> str:
    body = str(instructions or "").strip()
    if not body:
        body = (
            "# Goal\n\n"
            "Apply this reusable skill when the user's request matches the trigger.\n\n"
            "# Workflow\n\n"
            "1. Identify the user's concrete task and constraints.\n"
            "2. Follow the reusable rules captured in this skill.\n"
            "3. Produce the requested output directly.\n"
        )
    if not body.lstrip().startswith("#"):
        body = "# Skill Instructions\n\n" + body
    if evidence:
        body = body.rstrip() + "\n\n## Creation Evidence\n\n" + str(evidence).strip() + "\n"
    return body.rstrip() + "\n"


def create_skill_file(
    *,
    name: str,
    description: str,
    instructions: str,
    when_to_use: str = "",
    target: str = "project",
    context: str = "inline",
    user_invocable: bool = False,
    allowed_tools: object = None,
    evidence: str = "",
    actor: str = "agent",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    resolved_name = str(name or "").strip()
    if not resolved_name:
        return {"ok": False, "error": "skill name is required"}
    if not str(description or "").strip():
        return {"ok": False, "error": "description is required"}

    existing = resolve_skill_file(resolved_name, target="active")
    if existing:
        return {"ok": False, "error": f"Skill already exists: {resolved_name}", "file": str(existing)}

    try:
        root = _skills_root(target)
        tools = _normalize_allowed_tools(allowed_tools)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if root.resolve() != root:
        return {"ok": False, "error": "The Skill directory is redirected."}
    skill_dir = root / _safe_skill_slug(resolved_name)
    skill_file = skill_dir / "SKILL.md"
    if skill_file.exists():
        return {"ok": False, "error": f"Skill file already exists: {skill_file}"}

    meta = {
        "name": resolved_name,
        "description": re.sub(r"\s+", " ", str(description).strip()),
        "version": "0.1.0",
        "created-at": _utc_now(),
        "user-invocable": user_invocable,
        "context": _normalize_context(context),
    }
    if when_to_use:
        meta["when-to-use"] = re.sub(r"\s+", " ", str(when_to_use).strip())
    if tags:
        meta["tags"] = [re.sub(r"\s+", "-", str(tag).strip()) for tag in tags if str(tag).strip()]
    if tools is not None:
        meta["allowed-tools"] = tools

    text = format_frontmatter(meta, _skill_body(instructions, evidence))
    if len(text.encode("utf-8")) > 256 * 1024:
        return {"ok": False, "error": "Skill exceeds 256 KiB."}
    if skill_dir.resolve() != skill_dir:
        return {"ok": False, "error": "The Skill directory is redirected."}
    skill_dir.mkdir(parents=True, exist_ok=True)

    def verify_new() -> None:
        if skill_file.exists() or skill_file.resolve() != skill_file:
            raise FileExistsError("Skill appeared or moved before creation.")

    atomic_write_bytes(skill_file, text.encode("utf-8"), verify=verify_new, replace=False)

    event = {
        "event": "create",
        "time": _utc_now(),
        "actor": actor,
        "skill": resolved_name,
        "file": str(skill_file),
        "target": "user" if (target or "").strip().lower() == "user" else "project",
        "description": _preview(description, 1200),
        "when_to_use": _preview(when_to_use, 1200),
        "evidence": _preview(evidence, 1200),
    }
    _append_jsonl(get_evolution_dir() / USAGE_LOG, event)
    return {"ok": True, **event}


def _append_evolution_note(body: str, lesson: str, rationale: str = "") -> str:
    lesson = re.sub(r"\s+", " ", str(lesson or "").strip())
    rationale = re.sub(r"\s+", " ", str(rationale or "").strip())
    if not lesson:
        raise ValueError("lesson is required")

    bullet = f"- {_today()}: {lesson}"
    if rationale:
        bullet += f" Reason: {rationale}"

    body = str(body or "").rstrip()
    marker = "## Evolution Notes"
    if marker in body:
        if lesson in body:
            return body + "\n"
        return body + "\n" + bullet + "\n"
    return body + "\n\n" + marker + "\n\n" + bullet + "\n"


def _append_merge_guidance(body: str, guidance: str) -> str:
    notes_marker = "\n## Evolution Notes\n"
    current, heading, notes = body.partition(notes_marker)
    rules_marker = "\n## Additional guidance from merge\n"
    _, rules_heading, rules = current.rpartition(rules_marker)
    continue_list = rules_heading and not re.search(r"^#{1,2}\s", rules, re.MULTILINE)
    separator = "\n" if continue_list else "\n" + rules_marker + "\n"
    return current.rstrip() + separator + guidance.strip() + ("\n" + heading + notes if heading else "")


def evolve_skill_file(
    *,
    skill_name: str,
    lesson: str,
    rationale: str = "",
    target: str = "active",
    active_dir: str = "",
    actor: str = "agent",
    instructions: str = "",
    description: str = "",
    when_to_use: str = "",
    tags: list[str] | None = None,
    preserve_existing: bool = False,
    project_root: Path | None = None,
) -> dict[str, Any]:
    skill_file = resolve_skill_file(skill_name, target=target, active_dir=active_dir, project_root=project_root)
    if not skill_file:
        return {"ok": False, "error": f"Skill not found: {skill_name}"}

    if not str(lesson or "").strip():
        return {"ok": False, "error": "lesson is required"}
    previous_bytes = skill_file.read_bytes()
    raw = previous_bytes.decode("utf-8-sig")
    parsed = parse_frontmatter(raw)
    meta = dict(parsed.meta)
    resolved_name = meta.get("name") or skill_file.parent.name

    snapshot = {
        "time": _utc_now(),
        "event": "snapshot",
        "actor": actor,
        "skill": resolved_name,
        "file": str(skill_file),
        "version": meta.get("version", "0.1.0"),
        "lesson": _preview(lesson, 1200),
        "rationale": _preview(rationale, 1200),
        "content": raw,
    }
    evolution_root = get_evolution_dir(project_root)
    history_path = evolution_root / HISTORY_DIR / f"{_safe_skill_slug(str(resolved_name))}.jsonl"

    meta["name"] = resolved_name
    meta["version"] = _bump_patch(meta.get("version"))
    meta["last-evolved"] = _utc_now()
    meta["evolution-count"] = str(_parse_int(meta.get("evolution-count"), 0) + 1)
    if description.strip():
        meta["description"] = re.sub(r"\s+", " ", description.strip())
    if when_to_use.strip():
        meta["when-to-use"] = re.sub(r"\s+", " ", when_to_use.strip())
    if tags:
        existing_tags = meta.get("tags") or []
        if isinstance(existing_tags, str):
            existing_tags = existing_tags.split(",")
        if not isinstance(existing_tags, list):
            existing_tags = []
        merged_tags = [str(tag).strip() for tag in existing_tags if str(tag).strip()]
        for tag in tags:
            normalized = re.sub(r"\s+", "-", str(tag).strip())
            if normalized and normalized not in merged_tags:
                merged_tags.append(normalized)
        if merged_tags:
            meta["tags"] = merged_tags[:12]

    if instructions.strip() and preserve_existing and parsed.body.strip():
        new_body = _append_evolution_note(_append_merge_guidance(parsed.body, instructions), lesson, rationale)
    elif instructions.strip():
        new_body = _skill_body(instructions.strip())
        note = _append_evolution_note("", lesson, rationale).strip()
        if note:
            new_body = new_body.rstrip() + "\n\n" + note + "\n"
    else:
        new_body = _append_evolution_note(parsed.body, lesson, rationale)
    new_bytes = format_frontmatter(meta, new_body).encode("utf-8")
    if len(new_bytes) > 256 * 1024:
        return {"ok": False, "error": "Evolved Skill exceeds 256 KiB."}

    def verify_version() -> None:
        if skill_file.resolve() != skill_file or skill_file.read_bytes() != previous_bytes:
            raise ValueError("Skill changed since it was read. Reload it before evolving.")
        _append_jsonl(history_path, snapshot)

    atomic_write_bytes(skill_file, new_bytes, verify=verify_version)

    event = {
        "event": "evolve",
        "time": _utc_now(),
        "actor": actor,
        "skill": resolved_name,
        "file": str(skill_file),
        "version": meta["version"],
        "target": target,
        "lesson": _preview(lesson, 1200),
        "rationale": _preview(rationale, 1200),
        "history": str(history_path),
    }
    _append_jsonl(evolution_root / USAGE_LOG, event)
    return {"ok": True, **event}


def record_skill_usage_judgments(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    stats_path = get_evolution_dir() / SKILL_USAGE_STATS
    stats = _read_json(stats_path, {})
    archive_candidates: list[str] = []
    for judgment in judgments:
        skill = str(judgment.get("name") or judgment.get("skill") or "").strip()
        if not skill:
            continue
        item = stats.setdefault(
            skill,
            {
                "retrieved": 0,
                "relevant": 0,
                "used": 0,
                "last_retrieved": "",
                "last_used": "",
                "source": judgment.get("source", ""),
                "skill_dir": judgment.get("skill_dir", ""),
            },
        )
        item["retrieved"] = int(item.get("retrieved", 0)) + 1
        item["last_retrieved"] = _utc_now()
        item["source"] = judgment.get("source", item.get("source", ""))
        item["skill_dir"] = judgment.get("skill_dir", item.get("skill_dir", ""))
        if judgment.get("relevant"):
            item["relevant"] = int(item.get("relevant", 0)) + 1
        if judgment.get("used"):
            item["used"] = int(item.get("used", 0)) + 1
            item["last_used"] = _utc_now()
        item["last_reason"] = _preview(judgment.get("reason", ""), 500)
        item["last_score"] = judgment.get("score", 0)
        item["archive_candidate"] = _should_suggest_archive(item)
        if item["archive_candidate"]:
            archive_candidates.append(skill)
    _write_json(stats_path, stats)
    _sync_usage_into_provenance(stats)
    return {"ok": True, "judgments": len(judgments), "archive_candidates": archive_candidates}


def _should_suggest_archive(stats: dict[str, Any]) -> bool:
    min_retrieved = _parse_int(os.environ.get("BEAR_SKILL_USAGE_PRUNE_MIN_RETRIEVED"), 40)
    max_used = _parse_int(os.environ.get("BEAR_SKILL_USAGE_PRUNE_MAX_USED"), 0)
    return int(stats.get("retrieved", 0)) >= max(1, min_retrieved) and int(stats.get("used", 0)) <= max_used


def _sync_usage_into_provenance(stats: dict[str, Any]) -> None:
    path = get_evolution_dir() / ONLINE_PROVENANCE_INDEX
    index = _read_json(path, {})
    if not isinstance(index, dict):
        return
    changed = False
    for skill, usage in stats.items():
        if skill in index:
            index[skill]["usage"] = usage
            changed = True
    if changed:
        _write_json(path, index)


def load_skill_stats() -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    usage_path = get_evolution_dir() / USAGE_LOG
    if usage_path.is_file():
        for line in usage_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            skill = str(row.get("skill") or "").strip()
            if not skill:
                continue
            item = stats.setdefault(skill, {"created": 0, "invocations": 0, "feedback": 0, "evolutions": 0})
            event = row.get("event")
            if event == "create":
                item["created"] = int(item.get("created", 0)) + 1
                item["created_at"] = row.get("time")
                item["file"] = row.get("file")
            elif event == "invoke":
                item["invocations"] = int(item.get("invocations", 0)) + 1
                item["last_invoked"] = row.get("time")
            elif event == "feedback":
                item["feedback"] = int(item.get("feedback", 0)) + 1
                item["last_feedback"] = row.get("time")
            elif event == "evolve":
                item["evolutions"] = int(item.get("evolutions", 0)) + 1
                item["last_evolved"] = row.get("time")
                item["version"] = row.get("version")
                item["file"] = row.get("file")

    history_root = get_evolution_dir() / HISTORY_DIR
    if history_root.is_dir():
        for path in history_root.glob("*.jsonl"):
            count = len([line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()])
            skill = path.stem
            item = stats.setdefault(skill, {"created": 0, "invocations": 0, "feedback": 0, "evolutions": 0})
            item["snapshots"] = count
    usage_stats = _read_json(get_evolution_dir() / SKILL_USAGE_STATS, {})
    if isinstance(usage_stats, dict):
        for skill, usage in usage_stats.items():
            if not isinstance(usage, dict):
                continue
            item = stats.setdefault(str(skill), {"created": 0, "invocations": 0, "feedback": 0, "evolutions": 0})
            item["retrieved"] = usage.get("retrieved", 0)
            item["relevant"] = usage.get("relevant", 0)
            item["used"] = usage.get("used", 0)
            item["last_retrieved"] = usage.get("last_retrieved", "")
            item["last_used"] = usage.get("last_used", "")
            item["pruned"] = usage.get("pruned", False)
            item["archive_candidate"] = usage.get("archive_candidate", False)
    return stats


def format_skill_stats() -> str:
    stats = load_skill_stats()
    if not stats:
        return "No skill evolution events recorded yet."

    lines = ["Skill evolution stats:"]
    for name in sorted(stats):
        item = stats[name]
        parts = [
            f"created={item.get('created', 0)}",
            f"invoked={item.get('invocations', 0)}",
            f"feedback={item.get('feedback', 0)}",
            f"evolved={item.get('evolutions', 0)}",
            f"snapshots={item.get('snapshots', 0)}",
            f"retrieved={item.get('retrieved', 0)}",
            f"used={item.get('used', 0)}",
        ]
        if item.get("created_at"):
            parts.append(f"created_at={item['created_at']}")
        if item.get("version"):
            parts.append(f"version={item['version']}")
        if item.get("last_invoked"):
            parts.append(f"last_invoked={item['last_invoked']}")
        if item.get("last_used"):
            parts.append(f"last_used={item['last_used']}")
        if item.get("pruned"):
            parts.append("pruned=true")
        if item.get("archive_candidate"):
            parts.append("archive_candidate=true")
        lines.append(f"  {name}: " + ", ".join(parts))
    return "\n".join(lines)
