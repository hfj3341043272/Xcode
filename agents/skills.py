"""Load only the checklist selected for this Review run."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .frontmatter import parse_frontmatter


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
        skill.prompt_template,
    )
