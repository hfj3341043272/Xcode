from __future__ import annotations

import asyncio
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import difflib
import getpass
import hashlib
import json
import os
from pathlib import Path
import re

from agents.online_skill_evolution import online_ingest
from agents.permissions import protected_path
from agents.skill_evolution import ONLINE_PROVENANCE_LOG, USAGE_LOG, record_skill_event, redact_skill_text, revise_checklist
from agents.skills import load_skill_file
from agents.storage import atomic_write_text
from agents.tools import MAX_FILE_BYTES

from .benchmark import NON_TRAINING_SPLITS
from .evaluation import evaluated_review
from .review import changed_line_ranges, number_diff, read_review
from .runtime import Model, Run, model_failure, provider_error, write_json
from .skill_release import assess_skill_release
from .workspace import Repository, RepositoryError, relative_path


FEEDBACK_TYPES = ("missed_defect", "false_positive", "finding_correction", "reusable_guidance", "confirmed_finding")


@dataclass(frozen=True)
class FeedbackAnchor:
    path: str
    start_line: int
    end_line: int
    side: str = "new"

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", relative_path(self.path))
        if protected_path(self.path):
            raise ValueError("Choose a reviewable repository path for the feedback evidence.")
        if self.start_line < 1 or self.end_line < self.start_line or self.side not in {"old", "new"}:
            raise ValueError("Choose a positive, ordered line range on the old or new side.")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _code_evidence(report: dict, anchor: FeedbackAnchor) -> dict:
    if not all(report.get(key) for key in ("repo", "base", "head")):
        raise ValueError("The Review report must identify its repository and Git revisions.")
    repo = Repository(Path(report["repo"]))
    base = repo.commit(report.get("merge_base") or report["base"])
    head = repo.commit(report["head"])
    change = next((item for item in repo.changes(base, head)
                   if anchor.path == (item.old_path if anchor.side == "old" else item.new_path)), None)
    if change is None or any(protected_path(path) for path in (change.old_path, change.new_path) if path):
        raise ValueError("Feedback must overlap a reviewable changed line on the selected side.")
    diff = repo.diff(base, head, change.path, context=0, old_path=change.old_path)

    def excerpt(commit: str, path: str | None, line: int) -> str | None:
        if path is None:
            return None
        try:
            lines = repo.source_lines(commit, path, max_bytes=MAX_FILE_BYTES)
        except RepositoryError:
            return None
        start, end = max(1, line - 4), min(len(lines), line + 4)
        return "\n".join(f"{index} | {lines[index - 1][:240]}" for index in range(start, end + 1))

    for hunk in re.split(r"(?=^@@ )", diff, flags=re.MULTILINE):
        changed = next(changed_line_ranges(hunk, anchor.side), None)
        if changed is None or changed.start > anchor.end_line or changed[-1] < anchor.start_line:
            continue
        offset = max(anchor.start_line, changed.start) - changed.start
        evidence = {"diff": number_diff(hunk)[:4200]}
        for side, commit, path in (("old", base, change.old_path), ("new", head, change.new_path)):
            lines = next(changed_line_ranges(hunk, side), None)
            evidence[side] = excerpt(commit, path, min(lines.start + offset, lines[-1])) if lines else None
        return evidence
    if change.status == "renamed" and anchor.start_line == 1 and not list(changed_line_ranges(diff, anchor.side)):
        return {"diff": number_diff(diff)[:4200], "old": excerpt(base, change.old_path, 1),
                "new": excerpt(head, change.new_path, 1)}
    raise ValueError("Feedback must overlap a changed line on the selected side.")


def feedback_from_evaluation(
    directory: Path, case_id: str, group: str, feedback_type: str, finding_id: str | None,
    expected_index: int | None,
    attempt: int = 1,
) -> tuple[Path, FeedbackAnchor | None, dict]:
    path, case, score = evaluated_review(directory, case_id, group, attempt)
    anchor = None
    if feedback_type == "missed_defect":
        missed = score["unmatched_expected"]
        if expected_index is None and len(missed) == 1:
            expected_index = missed[0]
        if expected_index not in missed:
            raise ValueError(f"Choose a missed expected finding index from {missed}.")
        gold = case.expected[expected_index]
        anchor = FeedbackAnchor(gold.path, gold.start_line, gold.end_line, gold.side)
    elif expected_index is not None:
        raise ValueError("--expected-index is used for missed-defect feedback.")
    if feedback_type == "false_positive" and finding_id not in {item["finding"] for item in score["unmatched_findings"]}:
        raise ValueError("Choose an unmatched finding you have confirmed is a false positive.")
    provenance = {**score, "evaluation": str(directory.resolve()), "expected_index": expected_index}
    return path, anchor, provenance


def _execution_evidence(trace: Path, anchor: FeedbackAnchor | None, report: dict) -> dict:
    reads = deque(maxlen=8)
    related = deque(maxlen=8)
    tools: Counter[str] = Counter()
    phases = set()
    initial_diff_files = []
    fields = ("call_id", "tool", "kind", "path", "scope", "side", "start_line", "end_line", "offset", "end_offset",
              "delivery", "diff_complete", "shortened", "limited", "matches")
    if trace.is_file():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                if len(line) > 30_000:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") == "tool_result" and isinstance(event.get("tool"), str):
                    tools[event["tool"]] += 1
                elif event.get("event") == "tool_evidence":
                    item = {key: event[key] for key in fields if key in event}
                    if isinstance(item.get("matches"), list):
                        item["matches"] = item["matches"][:6]
                    reads.append(item)
                    if anchor and item.get("path") == anchor.path:
                        related.append(item)
                elif event.get("event") in {"analysis_timeout", "review_evidence_recheck_timeout"}:
                    phases.add(event["event"])
                elif event.get("event") == "review_diff_prepared" and isinstance(event.get("files"), list):
                    initial_diff_files = event["files"][:12]
    return {"status": report.get("status"), "reason": report.get("reason"), "tool_results": dict(tools),
            "timeouts": sorted(phases), "files_unchecked": report.get("files_unchecked", [])[:12],
            "initial_diff_files": initial_diff_files,
            "usage": report.get("usage"), "related_reads": list(related), "recent_reads": list(reads)}


def _review_context(
    review_path: Path, finding_id: str | None, note: str, feedback_type: str, anchor: FeedbackAnchor | None,
    observations: dict | None,
) -> tuple[dict, str, dict]:
    if not note.strip() or len(note) > 4000:
        raise ValueError("Supply feedback of at most 4,000 characters.")
    if feedback_type not in FEEDBACK_TYPES:
        raise ValueError("Select a supported feedback type.")
    report = read_review(review_path)
    if report.get("evaluation_split") in NON_TRAINING_SPLITS:
        raise ValueError("Independent validation cases are reserved for checking candidates.")
    finding = next((item for item in report["findings"] if item["id"] == finding_id), None)
    if finding_id and finding is None:
        raise ValueError(f"Finding {finding_id} does not exist in this review.")
    if not report.get("skill_sha256"):
        raise ValueError("Select a review that ran with a Skill checklist.")
    current = (review_path.parent / "review-skill.md").read_text(encoding="utf-8")
    if _digest(current) != report["skill_sha256"]:
        raise ValueError("The review checklist snapshot does not match the recorded hash.")
    if feedback_type in {"false_positive", "finding_correction", "confirmed_finding"}:
        if finding is None:
            raise ValueError(f"{feedback_type} requires an existing finding ID.")
        reported_anchor = FeedbackAnchor(finding["path"], finding["line"], finding["line"], finding["side"])
        if feedback_type != "finding_correction" and anchor is not None and anchor != reported_anchor:
            raise ValueError("Use the recorded finding location for a human verdict.")
        anchor = anchor or reported_anchor
    if feedback_type == "missed_defect" and anchor is None:
        raise ValueError("Give the changed file and line for a missed defect.")
    trace = review_path.resolve().with_name("trace.jsonl")
    case = {
        "version": 1, "type": feedback_type, "note": note, "finding": finding,
        "anchor": asdict(anchor) if anchor else None,
        "code_evidence": _code_evidence(report, anchor) if anchor else None,
        "execution": _execution_evidence(trace, anchor, report),
        "observations": observations or {},
        "source": {
            **{key: report.get(key) for key in ("run_id", "repo", "base", "head", "merge_base", "skill_sha256")},
            "report": str(review_path.resolve()), "report_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
            "trace": str(trace) if trace.is_file() else None,
        },
    }
    return report, current, case


def _write_feedback(run: Run, case: dict) -> None:
    finding = case["finding"]
    if finding and case["type"] in {"confirmed_finding", "false_positive"}:
        votes = {"review_run_id": case["source"]["run_id"], "skill_sha256": case["source"]["skill_sha256"],
                 "finding_id": finding["id"], "rule_ids": finding.get("rule_ids", []), "verdict": case["type"]}
        case["rule_feedback"] = votes
        record_skill_event(run.path, USAGE_LOG, event="human_finding_verdict", **votes)
    run.write("feedback.json", case)


def _save_candidate(run: Run, current: str, candidate: str, **details) -> None:
    if len(candidate) > 24_000:
        raise ValueError("The resulting checklist exceeds the Review limit of 24,000 characters.")
    atomic_write_text(run.path / "candidate-skill.md", candidate)
    delta = "".join(difflib.unified_diff(current.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                         fromfile="review-skill.md", tofile="candidate-skill.md"))
    atomic_write_text(run.path / "skill.diff", delta)
    case = (run.path / "feedback.json").read_text(encoding="utf-8")
    run.write("candidate.json", {"base_sha256": _digest(current), "candidate_sha256": _digest(candidate),
                                 "feedback_sha256": _digest(case),
                                 "source_review": run.details["review_run_id"], "finding_id": run.details["finding_id"], **details})
    run.finish("ready_for_review")


def _redact_context(value):
    if isinstance(value, dict):
        return {key: _redact_context(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_context(item) for item in value]
    return redact_skill_text(value) if isinstance(value, str) else value


def propose(
    review_path: Path, finding_id: str | None, note: str, rule: str | None, output: Path, *,
    feedback_type: str = "reusable_guidance", anchor: FeedbackAnchor | None = None,
    action: str = "add", target: str | None = None, category: str = "other",
    observations: dict | None = None,
    merge_from: list[str] | None = None,
) -> Path:
    report, current, case = _review_context(review_path, finding_id, note, feedback_type, anchor, observations)
    rules = [" ".join(rule.split())] if rule is not None else []
    if feedback_type == "confirmed_finding":
        if rules or action not in {"add", "discard"}:
            raise ValueError("A finding confirmation records a verdict without a Skill edit.")
        action = "discard"
    if action == "discard":
        candidate, version, changes = current, None, []
    else:
        candidate, version, changes = revise_checklist(current, action=action, rules=rules, target=target, category=category,
                                                      merge_from=merge_from)
    run = Run(output, "feedback", review_run_id=report["run_id"], finding_id=finding_id,
              feedback_type=feedback_type, note=note)
    _write_feedback(run, case)
    if not changes:
        status = "recorded" if feedback_type == "confirmed_finding" else ("discarded" if action == "discard" else "duplicate")
        run.finish(status, action=action)
        return run.path
    _save_candidate(run, current, candidate, version=version, action=action, changes=changes, reason=note)
    return run.path


async def evolve_feedback(
    review_path: Path, finding_id: str | None, note: str, model: Model, output: Path, *,
    feedback_type: str = "reusable_guidance", anchor: FeedbackAnchor | None = None,
    observations: dict | None = None,
) -> tuple[Path, dict]:
    report, current, case = _review_context(review_path, finding_id, note, feedback_type, anchor, observations)
    run = Run(output, "feedback", review_run_id=report["run_id"], finding_id=finding_id,
              feedback_type=feedback_type, note=note, **model.describe())
    _write_feedback(run, case)
    if feedback_type == "confirmed_finding":
        run.finish("recorded")
        return run.path, run.details
    draft = run.path / "draft"
    skill_file = draft / ".bear" / "skills" / "code_review" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    atomic_write_text(skill_file, current)
    skill = load_skill_file(skill_file)
    if skill is None:
        run.finish("failed", reason="invalid_skill")
        return run.path, run.details
    context = {key: case[key] for key in ("type", "finding", "anchor", "code_evidence", "execution", "observations")}
    context["summary"] = report.get("summary", "")
    messages = [
        {"role": "assistant", "content": json.dumps(_redact_context(context), ensure_ascii=False)},
        {"role": "user", "content": redact_skill_text(note)},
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
    if result["ok"] and result["action"] in {"add", "refine", "merge", "retire"}:
        try:
            candidate, version, changes = revise_checklist(current, **result["change"])
            if changes:
                _save_candidate(run, current, candidate, skill=skill.name, version=version, changes=changes,
                                action=result["action"], reason=result["decision"].get("reason") or note)
                result["version"] = version
            else:
                run.finish("duplicate", action=result["action"])
        except ValueError as exc:
            run.finish("failed", reason=str(exc))
    elif result["ok"]:
        run.finish("needs_review" if result["action"] == "conflict" else "discarded", action=result["action"],
                   reason=result.get("decision", {}).get("reason"))
    else:
        reason = result.get("error") or result["action"]
        run.finish("provider_error" if provider_error(reason) else "failed", reason=reason)
    run.write("evolution.json", result)
    return run.path, run.details


@contextmanager
def _skill_lock(skill: Path):
    lock = skill.with_name(skill.name + ".publish.lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        yield
    finally:
        lock.unlink(missing_ok=True)


def _install_skill(skill: Path, current: str, replacement: str) -> None:
    if current == replacement:
        return
    digest = _digest(current)
    backup = skill.with_name(f"{skill.stem}.{digest[:12]}.md")
    if backup.is_file():
        if _digest(backup.read_text(encoding="utf-8")) != digest:
            raise ValueError("The existing Skill backup differs from the active version.")
    else:
        atomic_write_text(backup, current, replace=False)
    atomic_write_text(skill, replacement)


def publish(
    candidate_dir: Path, skill: Path, *, development: Path | None = None, validation: Path | None = None,
    check_only: bool = False, holdout: Path | None = None,
) -> str:
    if development is None or validation is None:
        raise ValueError("Skill release requires development and independent validation evaluations.")
    candidate_file = candidate_dir / "candidate-skill.md"
    candidate = candidate_file.read_text(encoding="utf-8")
    metadata = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
    digest = _digest(candidate)
    if not isinstance(metadata, dict) or digest != metadata.get("candidate_sha256"):
        raise ValueError("The proposed checklist has changed since the proposal was written.")
    if len(candidate) > 24_000 or load_skill_file(candidate_file) is None:
        raise ValueError("The candidate is not a valid Review checklist.")
    if not metadata.get("feedback_sha256"):
        raise ValueError("Create a fresh candidate from the original Review to record its feedback evidence.")
    case_text = (candidate_dir / "feedback.json").read_text(encoding="utf-8")
    if _digest(case_text) != metadata["feedback_sha256"]:
        raise ValueError("The feedback record has changed since the proposal was written.")
    feedback = json.loads(case_text)
    if not isinstance(feedback, dict) or feedback.get("type") not in FEEDBACK_TYPES:
        raise ValueError("The candidate requires a valid feedback record.")
    skill = skill.resolve(strict=True)
    with _skill_lock(skill):
        current = skill.read_text(encoding="utf-8")
        if _digest(current) != metadata.get("base_sha256"):
            raise ValueError("The active checklist has changed. Create a new candidate from the current version.")
        assessment = assess_skill_release(development, validation, metadata, feedback, holdout=holdout)
        write_json(candidate_dir / "assessment.json", assessment)
        if not check_only:
            _install_skill(skill, current, candidate)
            write_json(candidate_dir / "publication.json", {"publisher": getpass.getuser(),
                       "time": datetime.now(timezone.utc).isoformat(), "previous_sha256": _digest(current),
                       "active_sha256": digest, "assessment": "assessment.json"})
    return digest


def rollback(skill: Path, version: str) -> str:
    if re.fullmatch(r"[0-9a-f]{12}(?:[0-9a-f]{52})?", version) is None:
        raise ValueError("Give the 12-character backup hash or the full Skill hash.")
    skill = skill.resolve(strict=True)
    backup = skill.with_name(f"{skill.stem}.{version[:12]}.md")
    with _skill_lock(skill):
        original = backup.read_text(encoding="utf-8")
        digest = _digest(original)
        if not digest.startswith(version) or load_skill_file(backup) is None:
            raise ValueError("The backup does not match the requested Skill version.")
        _install_skill(skill, skill.read_text(encoding="utf-8"), original)
    return digest
