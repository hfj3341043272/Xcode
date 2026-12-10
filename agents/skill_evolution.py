"""Render and record a draft of a selected repository Review Skill."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from .frontmatter import format_frontmatter, parse_frontmatter

USAGE_LOG = "usage.jsonl"
ONLINE_PROVENANCE_LOG = "online_provenance.jsonl"
RULE_CATEGORIES = {
    "compatibility": "Compatibility and public interfaces",
    "shared_contract": "Shared helpers and protocols",
    "numeric_boundary": "Numerical precision and boundaries",
    "lifecycle": "Exceptions and resource lifecycle",
    "concurrency": "Asynchronous execution and concurrency",
    "data_consistency": "State, data and transaction consistency",
    "other": "Other proven checks",
}
_RULE_SECTION = "\n## Additional guidance from merge\n"
_BULLET = re.compile(r"^(\s*[-*+]\s+)(\S.*)$")
_RULE_MARKER = re.compile(r"\s*<!-- bear-rule:([0-9a-f]{12}) -->\s*$")
_SECRET = re.compile(
    r"(?i)((?:api[_ -]?key|access[_ -]?token|password|secret)\s*[:=]\s*)(?:\"[^\"]+\"|'[^']+'|[^\s,;]+)"
)


def redact_skill_text(text: str) -> str:
    text = _SECRET.sub(lambda match: match[1] + "[redacted]", text)
    return re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[redacted]", text)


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


def _rule_text(text: str) -> str:
    visible = _RULE_MARKER.sub("", text)
    return " ".join(re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", visible).split())


def _rule_key(text: str) -> str:
    return _rule_text(text).rstrip(".。").casefold()


def _rule_entry(text: str) -> dict:
    digest = hashlib.sha256(_rule_key(text).encode("utf-8")).hexdigest()
    marker = _RULE_MARKER.search(text)
    return {"id": marker[1] if marker else digest[:12], "text": _rule_text(text)}


def _rule_lines(body: str) -> list[tuple[int, str, dict]]:
    entries = []
    fence = ""
    for index, line in enumerate(body.splitlines()):
        tick = re.match(r"^\s*(\x60{3,}|~{3,})", line)
        if tick and (not fence or tick[1][0] == fence):
            fence = "" if fence else tick[1][0]
        elif not fence and (bullet := _BULLET.match(line)):
            entries.append((index, bullet[1], _rule_entry(bullet[2])))
    return entries


def checklist_rules(current: str) -> list[dict]:
    return [entry for _, _, entry in _rule_lines(parse_frontmatter(current).body)]


def _append_rules(body: str, additions: list[str], category: str) -> str:
    before, section, rules = body.partition(_RULE_SECTION)
    following = ""
    if section:
        if end := re.search(r"^##\s", rules, re.MULTILINE):
            rules, following = rules[:end.start()], rules[end.start():]
    else:
        before, notes_heading, notes = body.partition("\n## Evolution Notes\n")
        following = notes_heading + notes
    heading = f"### {RULE_CATEGORIES[category]}"
    lines = rules.splitlines()
    additions = [f"- {text}" for text in additions]
    if heading in lines:
        start = lines.index(heading) + 1
        end_index = next((index for index in range(start, len(lines)) if lines[index].startswith("### ")), len(lines))
        lines[end_index:end_index] = [*additions, ""]
    else:
        lines.extend(["", heading, "", *additions])
    suffix = "\n\n" + following.lstrip("\n") if following.strip() else ""
    return before.rstrip() + "\n" + _RULE_SECTION + "\n".join(lines).strip("\n") + suffix


def _opposite(text: str, existing: str) -> bool:
    def polarity(value: str) -> tuple[str, bool]:
        key = _rule_key(value)
        for prefix in ("do not ", "don't ", "never ", "不要", "不得", "禁止", "避免"):
            if key.startswith(prefix):
                return key[len(prefix):].lstrip(), True
        return key, False

    new_text, new_negated = polarity(text)
    old_text, old_negated = polarity(existing)
    return new_text == old_text and new_negated != old_negated


def revise_checklist(
    current: str, *, action: str, rules: list[str], target: str | None = None, category: str = "other",
    merge_from: list[str] | None = None,
) -> tuple[str, str, list[dict]]:
    if action not in {"add", "refine", "merge", "retire"} or category not in RULE_CATEGORIES:
        raise ValueError("Use a supported rule change and category.")
    parsed = parse_frontmatter(current)
    if any(not isinstance(text, str) or not _rule_text(text) or len(_rule_text(text)) > 1000 or "<!-- bear-rule:" in text
           or text.lstrip().startswith(("#", "\x60\x60\x60", "~~~")) for text in rules):
        raise ValueError("Each rule must be a short standalone Markdown checklist entry.")
    entries = _rule_lines(parsed.body)
    if action == "add":
        if target or not 1 <= len(rules) <= 3:
            raise ValueError("An addition must contain one to three rules and no target ID.")
        known = [entry["text"] for _, _, entry in entries]
        additions = []
        for text in map(_rule_text, map(redact_skill_text, rules)):
            if any(_opposite(text, old) for old in known):
                raise ValueError("The new check conflicts with an existing rule. Refine the existing rule by ID.")
            if _rule_key(text) not in {_rule_key(old) for old in known}:
                known.append(text)
                additions.append(text)
        if not additions:
            return current, str(parsed.meta.get("version") or "0.1.0"), []
        body = _append_rules(parsed.body, additions, category)
        changes = [{"action": action, "category": category, "after": _rule_entry(text)} for text in additions]
    else:
        matches = [(index, prefix, entry) for index, prefix, entry in entries if entry["id"] == target]
        if len(matches) != 1:
            raise ValueError("The target rule ID must identify exactly one checklist entry.")
        index, prefix, previous = matches[0]
        lines = parsed.body.splitlines()
        change = {"action": action, "before": previous}
        removed = set()
        if action == "merge":
            ids = set(merge_from or [])
            others = [(number, entry) for number, _, entry in entries if entry["id"] in ids]
            if not ids or target in ids or len(others) != len(ids) or {entry["id"] for _, entry in others} != ids:
                raise ValueError("Merge needs distinct existing rule IDs beside the target.")
            removed = {number for number, _ in others}
            change["merged"] = [entry for _, entry in others]
        elif merge_from:
            raise ValueError("Source rule IDs are used only for a merge.")
        if action == "retire":
            if rules:
                raise ValueError("Retiring a rule does not accept replacement text.")
            del lines[index]
        else:
            if len(rules) != 1:
                raise ValueError("Refinement requires one replacement rule.")
            text = _rule_text(redact_skill_text(rules[0]))
            others = [entry["text"] for number, _, entry in entries if number != index and number not in removed]
            if any(_rule_key(text) == _rule_key(old) or _opposite(text, old) for old in others):
                raise ValueError("The replacement duplicates or conflicts with another checklist rule.")
            if not removed and _rule_key(text) == _rule_key(previous["text"]):
                return current, str(parsed.meta.get("version") or "0.1.0"), []
            lines[index] = prefix + text + f" <!-- bear-rule:{previous['id']} -->"
            change["after"] = _rule_entry(lines[index])
        body = "\n".join(line for number, line in enumerate(lines) if number not in removed) if removed else "\n".join(lines)
        changes = [change]
    meta = dict(parsed.meta)
    meta["version"] = _bump_patch(meta.get("version"))
    meta["last-evolved"] = _utc_now()
    meta["evolution-count"] = _parse_int(meta.get("evolution-count")) + 1
    return format_frontmatter(meta, body.rstrip() + "\n"), meta["version"], changes
