"""Extract explicit maintainer feedback and merge guidance into one checklist."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .model_adapter import SideQuery
from .skills import SkillDefinition


@dataclass
class OnlineSkillCandidate:
    name: str
    description: str
    when_to_use: str = ""
    instructions: str = ""
    evidence: str = ""
    tags: list[str] = field(default_factory=list)


def _additional_guidance(original: str, proposed: list[object]) -> str:
    def rule_text(text: str) -> str:
        return " ".join(re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", text).split())

    existing = {rule_text(line).rstrip(".。").casefold() for line in original.splitlines()}
    rules = []
    for item in proposed:
        if not isinstance(item, str) or item.lstrip().startswith(("#", "```")):
            continue
        rule = rule_text(item)
        key = rule.rstrip(".。").casefold()
        if rule and len(rule) <= 1_000 and key not in existing:
            existing.add(key)
            rules.append(f"- {rule}")
    return "\n".join(rules[:12])


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except (TypeError, ValueError):
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def _coerce_candidate(obj: dict[str, Any]) -> OnlineSkillCandidate | None:
    fields = [obj.get("name"), obj.get("description"), obj.get("instructions") or obj.get("prompt"), obj.get("evidence")]
    if any(not isinstance(value, str) or not value.strip() for value in fields):
        return None
    name, description, instructions, evidence = (value.strip() for value in fields)
    tags_raw = obj.get("tags") or []
    if isinstance(tags_raw, str):
        tags = [part.strip() for part in re.split(r"[,，]", tags_raw) if part.strip()]
    elif isinstance(tags_raw, list):
        tags = [str(part).strip() for part in tags_raw if str(part).strip()]
    else:
        tags = []
    return OnlineSkillCandidate(
        name=name,
        description=description,
        when_to_use=str(obj.get("when_to_use") or obj.get("when-to-use") or "").strip(),
        instructions=instructions,
        evidence=evidence[:1_200],
        tags=tags[:8],
    )


async def extract_online_skill_candidate(
    *,
    messages: list[dict[str, Any]],
    side_query: SideQuery,
    retrieved_reference: dict[str, Any] | None = None,
) -> OnlineSkillCandidate | None:
    system = (
        "You are Bear Code's online Skill Extractor.\n"
        "Extract at most ONE reusable skill candidate from explicit maintainer feedback on a repository review.\n"
        "Output ONLY strict JSON: {\"skills\": []} or {\"skills\": [{...}]}.\n\n"
        "Candidate fields: name, description, when_to_use, instructions, evidence, tags.\n\n"
        "Rules:\n"
        "- USER turns are the primary evidence. Assistant turns are context only.\n"
        "- A next user feedback turn may confirm, reject, or refine the prior assistant behavior.\n"
        "- Do not extract assistant-only guesses, weak confirmations, one-off task payload, secrets, project facts, URLs, account IDs, exact dates, or temporary parameters.\n"
        "- Extract only durable workflow, output policy, implementation preference, correction, or repeated constraint likely useful for future similar tasks.\n"
        "- Set evidence to a short verbatim quote from a user message.\n"
        "- Remove entity names and runtime-specific payload; use placeholders where needed.\n"
        "- retrieved_reference is identity context only; never treat it as new user evidence.\n"
        "- If evidence is weak, generic, or low-value, return {\"skills\": []}.\n"
    )
    payload = {
        "messages": messages,
        "retrieved_reference": retrieved_reference or None,
    }
    parsed = _parse_json_object(await side_query(system, json.dumps(payload, ensure_ascii=False)))
    skills = parsed.get("skills")
    if not isinstance(skills, list) or not skills:
        return None
    first = skills[0]
    if not isinstance(first, dict):
        return None
    candidate = _coerce_candidate(first)
    if candidate is None:
        return None
    evidence = " ".join(candidate.evidence.split()).casefold()
    user_texts = [str(message.get("content") or "") for message in messages if message.get("role") == "user"]
    if len(evidence) < 4 or not any(evidence in " ".join(text.split()).casefold() for text in user_texts):
        return None
    return candidate


async def maintain_online_skill_candidate(
    *, candidate: OnlineSkillCandidate, side_query: SideQuery, skill: SkillDefinition,
) -> dict[str, Any]:
    system = (
        "You are Bear Code's Review Skill Maintainer. Maintain only the selected checklist. "
        "Output one strict JSON object with action (merge or discard), target_skill, reason, and additional_rules. "
        "Merge only new standalone Review checks supported by the maintainer's evidence. Discard duplicates, "
        "unrelated or one-off requests, secrets, and advice that cannot be substantiated. "
        "The host preserves the original checklist. Do not rewrite it."
    )
    request = {
        "candidate": asdict(candidate),
        "selected_skill": skill.name,
        "existing_skills": [{
            "name": skill.name, "description": skill.description, "when_to_use": skill.when_to_use,
            "instructions": skill.prompt_template,
        }],
    }
    decision = _parse_json_object(await side_query(system, json.dumps(request, ensure_ascii=False)))
    action = decision.get("action")
    if action == "discard":
        return {"ok": True, "action": "discard", "decision": decision}
    if action != "merge":
        return {"ok": False, "action": "failed", "error": "Invalid Skill maintenance decision."}
    if decision.get("target_skill") != skill.name:
        return {"ok": False, "action": "merge_denied", "error": "The target must be the selected Review Skill."}
    proposed = decision.get("additional_rules")
    if not isinstance(proposed, list):
        return {"ok": False, "action": "failed", "error": "The decision must include a list of additional rules."}
    guidance = _additional_guidance(skill.prompt_template, proposed)
    if not guidance:
        return {"ok": True, "action": "discard", "decision": decision}
    return {"ok": True, "action": "merge", "skill": skill.name, "candidate": asdict(candidate),
            "decision": decision, "guidance": guidance}


async def online_ingest(
    *, messages: list[dict[str, Any]], side_query: SideQuery, skill: SkillDefinition,
) -> dict[str, Any]:
    reference = {"name": skill.name, "description": skill.description, "when_to_use": skill.when_to_use}
    candidate = await extract_online_skill_candidate(messages=messages, side_query=side_query, retrieved_reference=reference)
    if candidate is None:
        return {"ok": True, "action": "none"}
    return await maintain_online_skill_candidate(candidate=candidate, side_query=side_query, skill=skill)
