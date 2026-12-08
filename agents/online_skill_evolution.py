from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable


SideQuery = Callable[[str, str], Awaitable[str]]
ConfirmWrite = Callable[[str], Awaitable[bool]]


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
        if rule and key not in existing:
            existing.add(key)
            rules.append(f"- {rule}")
    return "\n".join(rules)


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


def _normalize_identity(text: str) -> str:
    raw = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", " ", str(text or "").lower())
    return re.sub(r"\s+", " ", raw).strip()


def _candidate_search_text(candidate: OnlineSkillCandidate) -> str:
    return "\n".join(
        [
            candidate.name,
            candidate.description,
            candidate.when_to_use,
            candidate.instructions,
            " ".join(candidate.tags),
        ]
    )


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
    hint: str = "",
) -> OnlineSkillCandidate | None:
    system = (
        "You are Bear Code's online Skill Extractor.\n"
        "Extract at most ONE reusable skill candidate from a live conversation window.\n"
        "Output ONLY strict JSON: {\"skills\": []} or {\"skills\": [{...}]}.\n\n"
        "Candidate fields: name, description, when_to_use, instructions, evidence, tags.\n\n"
        "Rules:\n"
        "- USER turns are the primary evidence. Assistant turns are context only.\n"
        "- A next user feedback turn may confirm, reject, or refine the prior assistant behavior.\n"
        "- Do not extract assistant-only guesses, weak confirmations, one-off task payload, secrets, project facts, URLs, account IDs, exact dates, or temporary parameters.\n"
        "- Extract only durable workflow, output policy, implementation preference, correction, or repeated constraint likely useful for future similar tasks.\n"
        "- Set evidence to a short verbatim quote from a user message or user-provided hint.\n"
        "- Remove entity names and runtime-specific payload; use placeholders where needed.\n"
        "- retrieved_reference is identity context only; never treat it as new user evidence.\n"
        "- If evidence is weak, generic, or low-value, return {\"skills\": []}.\n"
    )
    payload = {
        "messages": messages,
        "hint": hint,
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
    if len(evidence) < 4 or not any(evidence in " ".join(text.split()).casefold() for text in [*user_texts, hint]):
        return None
    return candidate


async def maintain_online_skill_candidate(
    *,
    candidate: OnlineSkillCandidate,
    side_query: SideQuery,
    retrieved_reference: dict[str, Any] | None = None,
    confirm_write: ConfirmWrite | None = None,
    target: str = "project",
    project_root: Path | None = None,
    existing_skill: str | None = None,
) -> dict[str, Any]:
    from .skills import create_skill, discover_project_skills, discover_skills, evolve_skill, retrieve_relevant_skills

    if target not in {"project", "user"}:
        return {"ok": False, "action": "failed", "error": "Online Skill target must be project or user."}
    if project_root is not None and (target != "project" or not existing_skill):
        return {"ok": False, "action": "failed", "error": "Scoped evolution requires an existing project Skill."}
    available = discover_skills() if project_root is None else discover_project_skills(project_root)
    skills = [skill for skill in available if skill.source == target and (not existing_skill or skill.name == existing_skill)]
    eligible_names = {skill.name for skill in skills}
    if existing_skill and existing_skill not in eligible_names:
        return {"ok": False, "action": "failed", "error": "The selected Skill is missing from this workspace."}
    normalized = _normalize_identity(candidate.name)
    exact_target = next((skill.name for skill in skills if normalized and _normalize_identity(skill.name) == normalized), "")
    similar_hits = [
        item for item in retrieve_relevant_skills(_candidate_search_text(candidate), limit=8, min_score=0.03, project_root=project_root)
        if item["name"] in eligible_names
    ]
    reference = retrieved_reference if (retrieved_reference or {}).get("name") in eligible_names else None

    system = (
        "You are Bear Code's online Skill Set Manager.\n"
        "Decide whether a candidate should add a new skill, merge into an existing skill, or be discarded.\n"
        "Output ONLY strict JSON.\n\n"
        "Schema:\n"
        "{\"action\":\"add|merge|discard\",\"target_skill\":\"existing name for merge\","
        "\"reason\":\"short reason\",\"merged_description\":\"optional\","
        "\"merged_when_to_use\":\"optional\",\"additional_rules\":[\"new concrete instruction\"]}\n\n"
        "Rules:\n"
        "- Prefer merge over add when the same capability already exists.\n"
        "- Discard if the candidate duplicates an existing shared/project skill and adds no user-specific durable improvement.\n"
        "- For merge, list only new standalone rules that can guide a concrete check. The host retains the existing body.\n"
        "- Do not preserve one-off payload, secrets, transient project facts, URLs, exact dates, or assistant-only claims.\n"
    )
    if existing_skill:
        system += "- This task maintains only the selected Skill. Merge relevant new guidance into it and discard unrelated feedback.\n"
    payload = {
        "candidate": asdict(candidate),
        "selected_skill": existing_skill,
        "exact_identity_target": exact_target,
        "retrieved_reference": reference,
        "similar_skills": similar_hits,
        "existing_skills": [
            {
                "name": getattr(skill, "name", ""),
                "description": getattr(skill, "description", ""),
                "when_to_use": getattr(skill, "when_to_use", "") or "",
                "source": getattr(skill, "source", ""),
                "context": getattr(skill, "context", ""),
                "instructions": (getattr(skill, "prompt_template", "") or "")[:1_500],
            }
            for skill in skills[:12]
        ],
    }

    decision = _parse_json_object(await side_query(system, json.dumps(payload, ensure_ascii=False)))
    action = str(decision.get("action") or "").strip().lower()
    target_skill = str(decision.get("target_skill") or "").strip()

    if action not in {"add", "merge", "discard"}:
        return {"ok": False, "action": "failed", "error": "Invalid Skill maintenance decision."}

    if action == "discard":
        return {"ok": True, "action": "discard", "skill": "", "decision": decision}
    if action == "add" and (exact_target or existing_skill):
        return {"ok": True, "action": "discard", "skill": "", "decision": decision}
    if action == "merge" and target_skill not in eligible_names:
        return {"ok": False, "action": "merge_denied", "error": "The existing Skill is not in the selected scope."}

    instructions = candidate.instructions
    if action == "merge":
        active = next(skill for skill in skills if skill.name == target_skill)
        proposed = decision.get("additional_rules")
        if not isinstance(proposed, list):
            proposed = candidate.instructions.splitlines()
        instructions = _additional_guidance(getattr(active, "prompt_template", "") or "", proposed)
        if not instructions:
            return {"ok": True, "action": "discard", "skill": "", "decision": decision}

    write_summary = f"online skill evolution ({target}): {action} {target_skill or candidate.name}\n{instructions[:600]}"
    if confirm_write is None or not await confirm_write(write_summary):
        return {
            "ok": False,
            "action": f"{action}_denied",
            "skill": target_skill or candidate.name,
            "error": "permission denied",
            "decision": decision,
        }

    if action == "merge":
        result = evolve_skill(
            skill_name=target_skill,
            lesson=candidate.evidence or candidate.description,
            rationale=str(decision.get("reason") or "Online maintainer merge"),
            target=target,
            instructions=instructions,
            description=str(decision.get("merged_description") or ""),
            when_to_use=str(decision.get("merged_when_to_use") or candidate.when_to_use),
            tags=candidate.tags,
            preserve_existing=True,
            project_root=project_root,
        )
        return {"action": "merge", "candidate": asdict(candidate), "decision": decision, **result}

    result = create_skill(
        name=candidate.name,
        description=candidate.description,
        instructions=candidate.instructions,
        when_to_use=candidate.when_to_use,
        target=target,
        context="inline",
        user_invocable=False,
        evidence=candidate.evidence,
        actor="online",
        tags=candidate.tags,
    )
    return {"action": "add", "candidate": asdict(candidate), "decision": decision, **result}


async def online_ingest(
    *,
    messages: list[dict[str, Any]],
    side_query: SideQuery,
    retrieved_reference: dict[str, Any] | None = None,
    hint: str = "",
    confirm_write: ConfirmWrite | None = None,
    target: str = "project",
    project_root: Path | None = None,
    existing_skill: str | None = None,
) -> dict[str, Any]:
    from .skills import record_online_provenance

    try:
        candidate = await extract_online_skill_candidate(
            messages=messages,
            side_query=side_query,
            retrieved_reference=retrieved_reference,
            hint=hint,
        )
    except Exception as exc:
        result = {"ok": False, "action": "failed", "error": str(exc)}
        record_online_provenance(
            action="failed",
            result=result,
            retrieved_reference=retrieved_reference,
            error=str(exc),
            project_root=project_root,
        )
        return result

    if candidate is None:
        result = {"ok": True, "action": "none"}
        record_online_provenance(
            action="none",
            result=result,
            retrieved_reference=retrieved_reference,
            project_root=project_root,
        )
        return result

    try:
        result = await maintain_online_skill_candidate(
            candidate=candidate,
            side_query=side_query,
            retrieved_reference=retrieved_reference,
            confirm_write=confirm_write,
            target=target,
            project_root=project_root,
            existing_skill=existing_skill,
        )
    except Exception as exc:
        result = {"ok": False, "action": "failed", "skill": candidate.name, "error": str(exc)}

    record_online_provenance(
        action=str(result.get("action") or "none"),
        skill_name=str(result.get("skill") or candidate.name),
        result=result,
        messages=messages if result.get("ok") and result.get("action") in {"add", "merge"} else None,
        retrieved_reference=retrieved_reference,
        decision=result.get("decision") if isinstance(result.get("decision"), dict) else None,
        error="" if result.get("ok") else str(result.get("error") or ""),
        project_root=project_root,
    )
    return result


async def judge_retrieved_skill_usage(
    *,
    hits: list[dict[str, Any]],
    user_message: str,
    assistant_text: str,
    side_query: SideQuery | None = None,
) -> list[dict[str, Any]]:
    if not hits:
        return []
    if side_query is None:
        assistant_lower = assistant_text.lower()
        return [
            {
                "name": hit.get("name", ""),
                "source": hit.get("source", ""),
                "skill_dir": hit.get("skill_dir", ""),
                "retrieved": True,
                "relevant": False,
                "used": str(hit.get("name", "")).lower() in assistant_lower,
                "score": float(hit.get("score", 0.0)),
                "reason": "heuristic fallback",
            }
            for hit in hits
        ]

    system = (
        "Judge whether retrieved skills were relevant to the user request and actually used in the assistant reply.\n"
        "Output ONLY strict JSON: {\"judgments\":[{\"name\":\"...\",\"relevant\":true|false,\"used\":true|false,\"reason\":\"short\"}]}.\n"
        "A skill is used only if the reply follows its distinctive workflow or policy, not merely because it was retrieved."
    )
    payload = {"user_message": user_message, "assistant_reply": assistant_text, "retrieved_skills": hits}
    parsed = _parse_json_object(await side_query(system, json.dumps(payload, ensure_ascii=False)))
    raw_judgments = parsed.get("judgments") if isinstance(parsed.get("judgments"), list) else []
    by_name = {str(item.get("name") or ""): item for item in raw_judgments if isinstance(item, dict)}
    judgments: list[dict[str, Any]] = []
    for hit in hits:
        name = str(hit.get("name") or "")
        raw = by_name.get(name, {})
        if type(raw.get("relevant")) is not bool or type(raw.get("used")) is not bool:
            continue
        judgments.append(
            {
                "name": name,
                "source": hit.get("source", ""),
                "skill_dir": hit.get("skill_dir", ""),
                "retrieved": True,
                "relevant": raw["relevant"],
                "used": raw["used"],
                "score": float(hit.get("score", 0.0)),
                "reason": str(raw.get("reason") or ""),
            }
        )
    return judgments
