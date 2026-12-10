"""Load only the checklist selected for this Review run."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

from .frontmatter import parse_frontmatter
from .skill_evolution import RULE_CATEGORIES, _RULE_MARKER, _RULE_SECTION, checklist_rules


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    description: str
    when_to_use: str | None
    allowed_tools: list[str] | None
    prompt_template: str
    skill_dir: str


def load_skill_file(file_path: Path, *, skill_dir: Path | None = None) -> SkillDefinition | None:
    skill_dir = (skill_dir or file_path.parent).resolve()
    try:
        # SKILL.md = frontmatter 配置 + markdown 正文。
        if file_path.stat().st_size > 256 * 1024:
            raise ValueError("Skill file exceeds 256 KiB.")
        raw = file_path.read_text(encoding="utf-8-sig")
        result = parse_frontmatter(raw)
        meta = result.meta

        # name 没写时用目录名；user-invocable 默认 true；context 默认 inline。
        name = meta.get("name") or Path(skill_dir).name or "unknown"
        description = meta.get("description", "")
        when_to_use = meta.get("when_to_use") or meta.get("when-to-use")
        if not isinstance(name, str) or not isinstance(description, str) or (
            when_to_use is not None and not isinstance(when_to_use, str)
        ):
            raise ValueError("Skill name, description and when-to-use must be strings.")
        allowed_tools = meta.get("allowed-tools")
        if isinstance(allowed_tools, str):
            allowed_tools = [part.strip() for part in allowed_tools.split(",") if part.strip()]
        if allowed_tools is not None and (
            not isinstance(allowed_tools, list) or any(not isinstance(item, str) or not item.strip() for item in allowed_tools)
        ):
            raise ValueError("allowed-tools must be a list of tool names.")

        return SkillDefinition(
            name=name,
            description=description,
            when_to_use=when_to_use,
            allowed_tools=allowed_tools,
            prompt_template=result.body,
            skill_dir=str(skill_dir),
        )

    except (OSError, ValueError) as exc:
        logging.warning("Could not load Skill %s: %s", file_path.parent.name, exc)
        return None


def resolve_skill_prompt(skill: SkillDefinition, args: object) -> str:
    return re.sub(
        r"\$ARGUMENTS|\$\{ARGUMENTS\}|\$\{CLAUDE_SKILL_DIR\}",
        lambda match: skill.skill_dir if match.group().endswith("SKILL_DIR}") else str(args if args is not None else ""),
        "\n".join(_RULE_MARKER.sub("", line) for line in skill.prompt_template.split("\n")),
    )


_REVIEW_SIGNALS = {
    "compatibility": ("compatib", "public api", "alias", "deprecated", "default", "兼容", "接口", "别名"),
    "shared_contract": ("protocol", "__next__", "__iter__", "iterator", "caller", "shared", "调用方", "迭代", "协议"),
    "numeric_boundary": ("round", "precision", "threshold", "overflow", "maxsize", "decimal", "精度", "舍入", "数值"),
    "lifecycle": ("except", "finally", "cleanup", "resource", "close(", "异常", "资源", "回收"),
    "concurrency": ("async", "await", "thread", "cancel", "lock(", "并发", "异步", "取消"),
    "data_consistency": ("transaction", "rollback", "commit(", "cache", "inventory", "事务", "库存", "一致"),
}


def route_review_skill(skill: SkillDefinition, focus: str, change_text: str) -> tuple[str, list[dict]]:
    core, section, specialized = skill.prompt_template.partition(_RULE_SECTION)
    core = core.split("\n## Evolution Notes\n", 1)[0].rstrip()
    if not section:
        return resolve_skill_prompt(replace(skill, prompt_template=core), focus), []

    evidence = (focus + "\n" + change_text).casefold()
    declared = (skill.when_to_use or "").casefold()
    scope = {category for category, terms in _REVIEW_SIGNALS.items() if any(term in declared for term in terms)}
    headings = {heading: key for key, heading in RULE_CATEGORIES.items()}
    if end := re.search(r"^##\s", specialized, re.MULTILINE):
        following = specialized[end.start():].split("## Evolution Notes", 1)[0]
        if following.strip():
            core += "\n\n" + following.strip()
        specialized = specialized[:end.start()]
    selected = []
    for part in re.split(r"^###[ \t]+", specialized, flags=re.MULTILINE):
        heading, _, body = part.partition("\n")
        category = headings.get(heading.strip(), "other")
        signals = [term for term in _REVIEW_SIGNALS.get(category, ()) if term in evidence]
        if category != "other" and (not signals or (scope and category not in scope)):
            continue
        for rule in checklist_rules(body if heading.strip() in headings else part):
            selected.append({**rule, "category": category, "signals": signals or ["core guidance"]})
    guidance = "\n".join(f"- [{rule['id']}] {rule['text']}" for rule in selected)
    if guidance:
        core += "\n\nReview rules matched to this task. Cite a rule ID only if it guided a finding.\n" + guidance
    return resolve_skill_prompt(replace(skill, prompt_template=core), focus), selected
