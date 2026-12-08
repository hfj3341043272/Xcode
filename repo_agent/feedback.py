from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
from pathlib import Path

from agents.online_skill_evolution import online_ingest
from agents.skill_evolution import ONLINE_PROVENANCE_LOG, merge_checklist, record_skill_event
from agents.skills import load_skill_file
from agents.storage import atomic_write_text

from .review import read_review
from .runtime import Model, Run, model_failure, provider_error


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _review_context(review_path: Path, finding_id: str | None, note: str) -> tuple[dict, str, dict | None]:
    if not note.strip() or len(note) > 4000:
        raise ValueError("Supply feedback of at most 4,000 characters.")
    report = read_review(review_path)
    finding = next((item for item in report["findings"] if item["id"] == finding_id), None)
    if finding_id and finding is None:
        raise ValueError(f"Finding {finding_id} does not exist in this review.")
    if not report.get("skill_sha256"):
        raise ValueError("Select a review that ran with a Skill checklist.")
    current = (review_path.parent / "review-skill.md").read_text(encoding="utf-8")
    if _digest(current) != report["skill_sha256"]:
        raise ValueError("The review checklist snapshot does not match the recorded hash.")
    return report, current, finding


def _save_candidate(run: Run, current: str, candidate: str, **details) -> None:
    if len(candidate) > 24_000:
        raise ValueError("The resulting checklist exceeds the Review limit of 24,000 characters.")
    atomic_write_text(run.path / "candidate-skill.md", candidate)
    delta = "".join(difflib.unified_diff(current.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                         fromfile="review-skill.md", tofile="candidate-skill.md"))
    atomic_write_text(run.path / "skill.diff", delta)
    run.write("candidate.json", {"base_sha256": _digest(current), "candidate_sha256": _digest(candidate),
                                 "source_review": run.details["review_run_id"], "finding_id": run.details["finding_id"], **details})
    run.finish("ready_for_review")


def propose(review_path: Path, finding_id: str | None, note: str, rule: str, output: Path) -> Path:
    report, current, _ = _review_context(review_path, finding_id, note)
    rule = " ".join(rule.split())
    if not rule or len(rule) > 1000:
        raise ValueError("Supply a reusable rule of at most 1,000 characters.")
    run = Run(output, "feedback", review_run_id=report["run_id"], finding_id=finding_id, note=note)
    bullets = {line[2:].strip().casefold() for line in current.splitlines() if line.startswith("- ")}
    if rule.casefold() in bullets:
        run.finish("duplicate")
        return run.path
    candidate, version = merge_checklist(current, f"- {rule}")
    _save_candidate(run, current, candidate, rule=rule, version=version)
    return run.path


async def evolve_feedback(review_path: Path, finding_id: str | None, note: str, model: Model, output: Path) -> tuple[Path, dict]:
    report, current, finding = _review_context(review_path, finding_id, note)
    run = Run(output, "feedback", review_run_id=report["run_id"], finding_id=finding_id, note=note, **model.describe())
    draft = run.path / "draft"
    skill_file = draft / ".bear" / "skills" / "code_review" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    atomic_write_text(skill_file, current)
    skill = load_skill_file(skill_file)
    if skill is None:
        run.finish("failed", reason="invalid_skill")
        return run.path, run.details
    messages = [
        {"role": "assistant", "content": json.dumps({"summary": report.get("summary", ""), "finding": finding}, ensure_ascii=False)},
        {"role": "user", "content": note},
    ]
    try:
        async with model.skill_query(draft, run) as side_query:
            result = await asyncio.wait_for(online_ingest(
                messages=messages, side_query=side_query, skill=skill,
            ), model.timeout)
    except asyncio.CancelledError:
        run.finish("interrupted")
        raise
    except asyncio.TimeoutError:
        run.finish("failed", reason="model_timeout")
        return run.path, run.details
    except Exception as exc:
        reason = model_failure(exc)
        run.finish("provider_error" if provider_error(reason) else "failed", reason=reason)
        return run.path, run.details
    record_skill_event(draft, ONLINE_PROVENANCE_LOG, event="online_ingest", skill=skill.name,
                       review_run_id=report["run_id"], finding_id=finding_id, action=result["action"], ok=result["ok"],
                       evidence=result.get("candidate", {}).get("evidence"))
    if result["ok"] and result["action"] == "merge":
        try:
            candidate, version = merge_checklist(current, result["guidance"])
            _save_candidate(run, current, candidate, skill=skill.name, version=version, action="merge")
            result["version"] = version
        except ValueError as exc:
            run.finish("failed", reason=str(exc))
    elif result["ok"]:
        run.finish("discarded", action=result["action"])
    else:
        reason = result.get("error") or result["action"]
        run.finish("provider_error" if provider_error(reason) else "failed", reason=reason)
    run.write("evolution.json", result)
    return run.path, run.details


def publish(candidate_dir: Path, skill: Path) -> str:
    candidate_file = candidate_dir / "candidate-skill.md"
    candidate = candidate_file.read_text(encoding="utf-8")
    metadata = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
    digest = _digest(candidate)
    if digest != metadata["candidate_sha256"]:
        raise ValueError("The proposed checklist has changed since the proposal was written.")
    if len(candidate) > 24_000 or load_skill_file(candidate_file) is None:
        raise ValueError("The candidate is not a valid Review checklist.")
    skill = skill.resolve(strict=True)
    lock = skill.with_name(skill.name + ".publish.lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        current = skill.read_text(encoding="utf-8")
        if _digest(current) != metadata["base_sha256"]:
            raise ValueError("The active checklist has changed. Create a new candidate from the current version.")
        backup = skill.with_name(f"{skill.stem}.{metadata['base_sha256'][:12]}.md")
        atomic_write_text(backup, current)
        atomic_write_text(skill, candidate)
        return digest
    finally:
        lock.unlink(missing_ok=True)
