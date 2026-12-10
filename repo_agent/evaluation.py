from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.agent import RequestBudget
from agents.storage import atomic_write_bytes

from .fix import TestPlan, check_tests, correct_baseline, fix
from .review import changed_line_ranges, read_review, review
from .runtime import Model, Run, provider_error
from .sandbox import PytestRunner
from .test_preparation import prepare_tests
from .workspace import Repository, RepositoryError, git


class ManifestRow(BaseModel):
    model_config = ConfigDict(extra="forbid")


TermGroup = Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]


class Expected(ManifestRow):
    path: str
    start_line: Annotated[int, Field(gt=0)]
    end_line: Annotated[int, Field(gt=0)]
    side: Literal["old", "new"] = "new"
    severity: Literal["high", "medium", "low"] | None = None
    any_terms: list[str] = Field(default_factory=list)
    required_term_groups: list[TermGroup] = Field(default_factory=list)
    trigger: str | None = None
    base_behavior: str | None = None
    head_behavior: str | None = None


class Reproduction(ManifestRow):
    source: Annotated[str, Field(min_length=1, max_length=4000)]
    base_output: str
    head_output: str


class ReviewCase(ManifestRow):
    id: str
    repo: Path
    base: str
    head: str
    source: str
    focus: str = "correctness and regressions"
    expected: list[Expected]
    reproduction: Reproduction | None = None


class FixCase(ManifestRow):
    id: str
    repo: Path
    commit: str
    base: str | None = None
    confirmed_contract: bool = False
    source: str
    issue: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    visible_test_patch: Path | None = None
    grade_fail_to_pass: tuple[str, ...] | None = None
    grade_pass_to_pass: tuple[str, ...] | None = None
    test_patch: Path | None = None
    reference_fix: str | None = None


class Manifest(ManifestRow):
    name: str
    kind: Literal["development", "formal"]
    split: Literal["development", "validation", "holdout"] | None = None
    reviews: list[ReviewCase] = Field(default_factory=list)
    fixes: list[FixCase] = Field(default_factory=list)


REVIEW_GROUPS = ("no_skill", "baseline", "evolved")


def _load_manifest(path: Path, case_ids: tuple[str, ...] = ()) -> Manifest:
    manifest = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    available = [case.id for case in [*manifest.reviews, *manifest.fixes]]
    if not available or len(available) != len(set(available)):
        raise ValueError("The evaluation manifest needs at least one case and unique case IDs.")
    for case in manifest.reviews:
        if any(gold.start_line > gold.end_line for gold in case.expected):
            raise ValueError(f"Invalid expected line range in {case.id}.")
    if case_ids:
        selected = set(case_ids)
        if unknown := selected.difference(available):
            raise ValueError(f"Unknown evaluation case IDs {', '.join(sorted(unknown))}.")
        manifest.reviews = [case for case in manifest.reviews if case.id in selected]
        manifest.fixes = [case for case in manifest.fixes if case.id in selected]
    return manifest


def _fix_inputs(case: FixCase, root: Path) -> tuple[TestPlan, TestPlan, bytes, bytes]:
    training = TestPlan(case.fail_to_pass, case.pass_to_pass)
    grading = TestPlan(case.grade_fail_to_pass or case.fail_to_pass, case.grade_pass_to_pass or case.pass_to_pass)
    visible = (root / case.visible_test_patch).read_bytes() if case.visible_test_patch else b""
    hidden = (root / case.test_patch).read_bytes() if case.test_patch else visible
    return training, grading, visible, hidden


def _runtime_signature() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for package in ("agents", "repo_agent"):
        for path in sorted((root / package).glob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_text(encoding="utf-8").encode("utf-8") + b"\0")
    digest.update((root / "requirements.txt").read_text(encoding="utf-8").encode("utf-8"))
    return digest.hexdigest()


async def validate_manifest(
    manifest_path: Path, *, output: Path, runner: PytestRunner | None,
    progress: Callable[[dict], None] | None = None, case_ids: tuple[str, ...] = (),
    probe_runner: PytestRunner | None = None,
) -> tuple[Path, dict]:
    manifest = _load_manifest(manifest_path, case_ids)
    if manifest.fixes and runner is None:
        raise ValueError("Fix validation requires --image or --local-tests.")
    root = manifest_path.resolve().parent
    run = Run(output, "eval_validation", dataset=manifest.name, kind=manifest.kind,
              environment=runner.describe() if runner else None,
              review_environment=probe_runner.describe() if probe_runner else None)
    rows = []

    def save() -> dict:
        report = {**run.details, "cases": rows}
        run.write("validation.json", report)
        return report

    try:
        for case in [*manifest.reviews, *manifest.fixes]:
            row = {"id": case.id, "source": case.source, "status": "invalid"}
            try:
                repo = Repository(root / case.repo)
                if isinstance(case, ReviewCase):
                    _validate_review(case, repo, row)
                    if case.reproduction:
                        if probe_runner is None:
                            row["reproduction"] = "pending"
                        else:
                            await _validate_reproduction(case.reproduction, repo, row, probe_runner)
                else:
                    assert runner is not None
                    await _validate_fix(case, root, repo, runner, run, row, len(rows) + 1)
            except (RepositoryError, ValueError, OSError) as exc:
                row["reason"] = str(exc)
            else:
                row["status"] = "valid"
            rows.append(row)
            save()
            if progress:
                progress(row)
    except asyncio.CancelledError:
        run.finish("interrupted")
        save()
        raise
    except Exception:
        run.finish("failed")
        save()
        raise
    valid = sum(row["status"] == "valid" for row in rows)
    run.finish("complete" if valid == len(rows) else "failed", valid=valid, total=len(rows))
    return run.path, save()


async def _validate_reproduction(case: Reproduction, repo: Repository, row: dict, runner: PytestRunner) -> None:
    observations = {}
    row["reproduction"] = observations
    for side, revision, expected in (("base", row["merge_base"], case.base_output), ("head", row["head"], case.head_output)):
        with repo.snapshot(revision, exclude_protected=True) as snapshot:
            result = await runner.run_probe(snapshot.path, case.source)
        observations[side] = {"expected": expected, **result}
        if result["outcome"] != "completed" or result["exit_code"] != 0 or result["shortened"] or result["output"].strip() != expected:
            raise ValueError(f"The pinned {side} reproduction differs from the expected observation.")


def _validate_review(case: ReviewCase, repo: Repository, row: dict) -> None:
    base, head = repo.commit(case.base), repo.commit(case.head)
    ancestor = repo.merge_base(base, head)
    paths = repo.changed_paths(ancestor, head)
    row.update(mode="review", base=base, head=head, merge_base=ancestor,
               changed_paths=paths, expected_findings=len(case.expected))
    if not paths:
        raise ValueError("Review contains no changed paths.")
    changes = repo.changes(ancestor, head)
    for gold in case.expected:
        change = next((item for item in changes
                       if gold.path == (item.old_path if gold.side == "old" else item.new_path)), None)
        if change is not None:
            diff = repo.diff(ancestor, head, change.path, context=0, old_path=change.old_path)
            lines = changed_line_ranges(diff, gold.side)
            if any(lines.start <= gold.end_line and gold.start_line < lines.stop for lines in lines):
                continue
            if change.status == "renamed" and gold.start_line == 1 and not list(changed_line_ranges(diff, gold.side)):
                continue
        raise ValueError(f"Expected finding {gold.path}:{gold.start_line}-{gold.end_line} misses the {gold.side} diff.")


async def _validate_fix(
    case: FixCase, root: Path, repo: Repository, runner: PytestRunner, run: Run, row: dict, index: int,
) -> None:
    commit = repo.commit(case.commit)
    reference = repo.commit(case.reference_fix) if case.reference_fix else None
    row.update(mode="fix", commit=commit, reference_fix=reference, checks={})
    reference_patch = b""
    if reference is not None:
        if repo.merge_base(commit, reference) != commit:
            raise ValueError("Reference must descend from the baseline commit.")
        reference_patch = git(repo.path, "diff", "--binary", "--full-index", "--no-ext-diff",
                              "--no-textconv", "--no-renames", commit, reference, "--")
        if not reference_patch:
            raise ValueError("Reference patch is empty.")

    training, grading, visible, held_out = _fix_inputs(case, root)
    plans = [("visible", training, visible)]
    if (grading, held_out) != (training, visible):
        plans.append(("grading", grading, held_out))
    for stage, plan, test_patch in plans:
        phase = f"{index:02}-{stage}"
        baseline = await check_tests(repo, commit, plan, runner, run, phase + "-baseline", test_patch=test_patch)
        check = row["checks"][stage] = {"baseline": baseline}
        if not correct_baseline(baseline):
            raise ValueError(f"The {stage} baseline does not reproduce the expected failing and passing tests.")
        if reference_patch:
            patched = await check_tests(repo, commit, plan, runner, run, phase + "-reference",
                                        patch=reference_patch, test_patch=test_patch)
            check["reference"] = patched
            if not all(item["outcome"] == "passed" for item in patched):
                raise ValueError(f"The {stage} tests did not all pass with the reference patch.")


def grade_review(report: dict, expected: list[Expected]) -> dict:
    findings = report["findings"]

    def mismatches(finding: dict, gold: Expected) -> list[str]:
        text = " ".join(
            [finding[key] for key in ("title", "evidence", "impact")]
            + list((finding.get("behavior") or {}).values())
        ).casefold()
        checks = {
            "path": finding["path"] == gold.path,
            "side": finding["side"] == gold.side,
            "line": gold.start_line <= finding["line"] <= gold.end_line,
            "keywords": not gold.any_terms or any(term.casefold() in text for term in gold.any_terms),
            "behavior_keywords": all(any(term.casefold() in text for term in group)
                                     for group in gold.required_term_groups),
            "severity": gold.severity is None or finding.get("severity") == gold.severity,
        }
        return [field for field, matched in checks.items() if not matched]

    differences = [[mismatches(finding, gold) for gold in expected] for finding in findings]
    overlaps = [[index for index, fields in enumerate(row) if not fields] for row in differences]
    assigned: dict[int, int] = {}

    def assign(finding_index: int, seen: set[int]) -> bool:
        for expected_index in overlaps[finding_index]:
            if expected_index in seen:
                continue
            seen.add(expected_index)
            if expected_index not in assigned or assign(assigned[expected_index], seen):
                assigned[expected_index] = finding_index
                return True
        return False

    for index in range(len(findings)):
        assign(index, set())
    matched_findings = set(assigned.values())
    unmatched = []
    for index, finding in enumerate(findings):
        if index in matched_findings:
            continue
        row = differences[index]
        closest = min(range(len(row)), key=lambda gold: ("path" in row[gold], len(row[gold])), default=None)
        reasons = ["no_expected_findings"] if closest is None else (row[closest] or ["already_matched"])
        unmatched.append({"finding": finding["id"], "closest_expected_index": closest, "reasons": reasons})
    true = len(assigned)
    return {
        "tp": true, "fp": len(findings) - true, "fn": len(expected) - true,
        "matches": [{"finding": findings[index]["id"], "expected_index": gold} for gold, index in sorted(assigned.items())],
        "unmatched_expected": [gold for gold in range(len(expected)) if gold not in assigned],
        "unmatched_findings": unmatched,
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _rule_summary(reviews: list[dict]) -> dict:
    usage = {}
    independent = {"confirmed", "rejected", "insufficient_evidence", "duplicate"}
    for row in reviews:
        current = set(row.get("rules_loaded", ()))
        for rule in current:
            counts = usage.setdefault(rule, {
                "loaded": 0, "linked": 0, "matched": 0, "unmatched": 0,
                "estimated_prompt_tokens": 0, "last_loaded_at": None,
                **dict.fromkeys(sorted(independent), 0),
            })
            counts["loaded"] += 1
            details = row.get("rule_loads", {}).get(rule, {})
            counts["estimated_prompt_tokens"] += details.get("estimated_prompt_tokens", 0)
            if loaded_at := details.get("loaded_at"):
                counts["last_loaded_at"] = max(counts["last_loaded_at"] or loaded_at, loaded_at)
        hits = {match["finding"] for match in row.get("matches", [])}
        unmatched = {item["finding"] for item in row.get("unmatched_findings", [])}
        links = {**row.get("finding_rules", {}), **row.get("unconfirmed_finding_rules", {})}
        for finding, rules in links.items():
            verdict = row.get("finding_verdicts", {}).get(finding)
            for rule in current.intersection(rules):
                counts = usage[rule]
                counts["linked"] += 1
                counts["matched"] += finding in hits
                counts["unmatched"] += finding in unmatched
                if verdict in independent:
                    counts[verdict] += 1
    for counts in usage.values():
        counts["precision_when_cited"] = _ratio(counts["matched"], counts["matched"] + counts["unmatched"])
    return usage


def summarize(rows: list[dict]) -> dict:
    summary = {"review": {}, "fix": {}}
    for group in dict.fromkeys(row["group"] for row in rows if row["mode"] == "review"):
        reviews = [row for row in rows if row["mode"] == "review" and row["group"] == group]
        graded = [row for row in reviews if row["status"] != "provider_error"]
        tp, fp, fn = (sum(row[key] for row in graded) for key in ("tp", "fp", "fn"))
        complete = sum(row["status"] == "complete" for row in reviews)
        completed = [row for row in reviews if row["status"] == "complete"]
        clean = [row for row in reviews if row["clean"] and row["status"] == "complete"]
        usage = [row["usage"] for row in reviews if row.get("usage") is not None]
        elapsed = [row["elapsed_seconds"] for row in reviews if row.get("elapsed_seconds") is not None]
        summary["review"][group] = {
            "tasks": len(reviews), "complete": complete, "complete_rate": _ratio(complete, len(reviews)),
            "partial": sum(row["status"] == "partial" for row in reviews),
            "failed": sum(row["status"] == "failed" for row in reviews),
            "provider_errors": len(reviews) - len(graded),
            "tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "end_to_end_recall": _ratio(sum(row["tp"] for row in completed),
                                        sum(row["tp"] + row["fn"] for row in reviews)),
            "diff_coverage": _ratio(sum(row.get("files_reviewed", 0) for row in reviews),
                                    sum(row.get("changed_files", 0) for row in reviews)),
            "clean_reviewed": len(clean), "clean_false_positive_rate": _ratio(sum(row["fp"] > 0 for row in clean), len(clean)),
            "usage_recorded": len(usage),
            "usage": {key: sum(item[key] for item in usage) if usage else None
                      for key in ("input_tokens", "output_tokens", "side_input_tokens", "side_output_tokens", "tool_batches")},
            "timed_tasks": len(elapsed), "elapsed_seconds": round(sum(elapsed), 3) if elapsed else None,
        }
        summary["review"][group]["rule_usage"] = _rule_summary(reviews)
        decisions = {
            status: sum(row.get("verification", []).count(status) for row in reviews)
            for status in ("confirmed", "rejected", "insufficient_evidence", "duplicate", "anchored")
        }
        judged = sum(count for status, count in decisions.items() if status != "anchored")
        summary["review"][group].update(
            independent_verification=decisions,
            evidence_confirmation_rate=_ratio(decisions["confirmed"], judged),
            duplicate_rate=_ratio(decisions["duplicate"], judged),
        )
    fixes = [row for row in rows if row["mode"] == "fix"]
    if fixes:
        prepared = [row for row in fixes if row.get("preparation_status")]
        summary["fix"] = {
            "resolved": sum(row["status"] == "resolved" for row in fixes), "tasks": len(fixes),
            "provider_errors": sum(row["status"] == "provider_error" for row in fixes),
            "fail_to_pass": {"passed": sum(row["f2p_passed"] for row in fixes), "total": sum(row["f2p_total"] for row in fixes)},
            "pass_to_pass": {"passed": sum(row["p2p_passed"] for row in fixes), "total": sum(row["p2p_total"] for row in fixes)},
            "automatic_preparation": {
                "attempted": len(prepared), "ready": sum(row["preparation_status"] == "ready" for row in prepared),
                "existing": sum(row.get("test_source") == "existing" for row in prepared),
                "generated": sum(row.get("test_source") == "generated" for row in prepared),
                "needs_confirmation": sum(row["preparation_status"] == "needs_confirmation" for row in prepared),
            },
            "elapsed_seconds": round(sum(row.get("elapsed_seconds") or 0 for row in fixes), 3),
            "tokens": sum(sum((row.get(phase) or {}).get(field, 0)
                              for field in ("input_tokens", "output_tokens", "side_input_tokens", "side_output_tokens"))
                          for row in fixes for phase in ("usage", "preparation_usage")),
        }
    return summary


async def evaluate(
    manifest_path: Path, *, model: Model, output: Path, runner: PytestRunner | None,
    baseline_skill: Path, evolved_skill: Path | None, progress: Callable[[dict], None] | None = None,
    checkpoint: Path | None = None, case_ids: tuple[str, ...] = (), review_groups: tuple[str, ...] | None = None,
    probe_runner: PytestRunner | None = None,
    verify_findings: bool = False,
    repeat: int = 1, total_tokens: int | None = None, total_requests: int | None = None, auto_tests: bool = False,
) -> tuple[Path, dict]:
    if repeat < 1 or any(limit is not None and limit < 1 for limit in (total_tokens, total_requests)):
        raise ValueError("Evaluation repeats and budget limits must be positive.")
    manifest = _load_manifest(manifest_path, case_ids)
    if manifest.fixes and runner is None:
        raise ValueError("Fix evaluation requires --image or --local-tests.")
    if manifest.fixes and auto_tests and not runner.image:
        raise ValueError("Automatic Fix evaluation requires a Docker image.")
    fixed_skills = []
    if manifest.reviews:
        if review_groups is None:
            review_groups = REVIEW_GROUPS if manifest.kind == "formal" or evolved_skill is not None else REVIEW_GROUPS[:2]
        if not review_groups or set(review_groups).difference(REVIEW_GROUPS):
            raise ValueError("Select Review groups from no_skill, baseline, and evolved.")
        if "evolved" in review_groups and evolved_skill is None:
            raise ValueError("The evolved Review group requires --evolved-skill.")
        skill_inputs = {"no_skill": None, "baseline": baseline_skill, "evolved": evolved_skill}
        for group in REVIEW_GROUPS:
            if group not in review_groups:
                continue
            skill = skill_inputs[group]
            text = skill.read_text(encoding="utf-8") if skill is not None else None
            if text is not None and len(text) > 24_000:
                raise ValueError(f"Review checklist {group} exceeds 24,000 characters.")
            fixed_skills.append((group, text))
    manifest_root = manifest_path.resolve().parent
    prepared_reviews = []
    for case in manifest.reviews:
        repo = Repository(manifest_root / case.repo)
        prepared_reviews.append((case, repo, repo.commit(case.base), repo.commit(case.head)))
    prepared_fixes = []
    for case in manifest.fixes:
        repo = Repository(manifest_root / case.repo)
        training, grading, visible_patch, test_patch = _fix_inputs(case, manifest_root)
        prepared_fixes.append((case, repo, repo.commit(case.commit), training, grading, visible_patch, test_patch))

    frozen_files = {f"{group}-skill.md": text.encode("utf-8") for group, text in fixed_skills if text is not None}
    fixed_fixes = []
    for index, (case, repo, commit, _, _, visible, grading) in enumerate(prepared_fixes, start=1):
        visible_name = f"fix-{index:02}-visible.patch" if visible else None
        grading_name = f"fix-{index:02}-grading.patch" if grading and grading != visible else None
        if visible_name:
            frozen_files[visible_name] = visible
        if grading_name:
            frozen_files[grading_name] = grading
        fixed_fixes.append({**case.model_dump(mode="json"), "repo": str(repo.path), "commit": commit,
                            "base": repo.commit(case.base) if case.base else None,
                            "visible_test_patch": visible_name, "test_patch": grading_name})
    frozen_manifest = {
        "name": manifest.name, "kind": manifest.kind,
        "split": manifest.split,
        "reviews": [
            {**case.model_dump(mode="json"), "repo": str(repo.path), "base": base, "head": head}
            for case, repo, base, head in prepared_reviews
        ],
        "fixes": fixed_fixes,
    }
    frozen_files["manifest.json"] = (json.dumps(frozen_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    settings = {
        "dataset": manifest.name, "kind": manifest.kind, "split": manifest.split,
        "environment": runner.describe() if runner else None,
        "review_environment": probe_runner.describe() if probe_runner else None,
        "independent_verifier": verify_findings,
        "auto_tests": auto_tests,
        "repeat": repeat, "total_tokens_limit": total_tokens, "total_requests_limit": total_requests,
        "planned_runs": repeat * (len(prepared_reviews) * len(fixed_skills) + len(prepared_fixes)),
        "selected_cases": list(case_ids),
        "review_groups": [group for group, _ in fixed_skills],
        "inputs_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in frozen_files.items()},
        "runtime_sha256": _runtime_signature(), **model.describe(),
    }
    attempt = {}
    rows: list[dict] = []
    pool = None
    if total_tokens is not None or total_requests is not None:
        pool = RequestBudget(total_tokens, total_requests)
        model = replace(model, request_budget=pool)
    if checkpoint is not None:
        previous = _read_checkpoint(checkpoint)
        if any(previous.get(key) != value for key, value in settings.items()):
            raise ValueError("Checkpoint settings, source, or frozen inputs differ. Start a fresh evaluation.")
        rows.extend(row for row in previous["cases"]
                    if row["status"] != "provider_error" and not provider_error(row.get("reason")))
        if pool:
            pool.tokens = previous["aggregate_usage"]["tokens"]
            pool.requests = previous["aggregate_usage"]["requests"]
        attempt = {"resumed_from": previous["run_id"], "reused_runs": len(rows)}
    reused = {(row["id"], row.get("group"), row.get("attempt", 1)) for row in rows}
    run = Run(output, "eval", **settings, **attempt)
    if checkpoint is not None:
        _copy_checkpoint_evidence(checkpoint, run.path, rows)
    for name, content in frozen_files.items():
        atomic_write_bytes(run.path / name, content)
    groups = [(group, run.path / f"{group}-skill.md" if text is not None else None) for group, text in fixed_skills]
    def save() -> dict:
        report = {**run.details, "summary": summarize(rows), "cases": rows}
        if pool:
            report["aggregate_usage"] = {"tokens": pool.tokens, "requests": pool.requests}
        run.write("evaluation.json", report)
        return report

    def budget_stop() -> bool:
        if pool is not None and (reason := pool.exceeded()):
            run.finish("partial", reason=reason, runs=len(rows))
            return True
        return False

    def record(row: dict) -> bool:
        rows.append(row)
        save()
        if progress:
            progress(row)
        if row.get("reason") in {"model_http_401", "model_http_402", "model_http_403"}:
            run.finish("partial", reason=row["reason"], runs=len(rows))
            return True
        return False

    try:
        save()
        for attempt_no, (case, repo, base, head), (group, skill) in product(range(1, repeat + 1), prepared_reviews, groups):
            if (case.id, group, attempt_no) in reused:
                continue
            if budget_stop():
                return run.path, save()
            try:
                artifact, report = await review(repo, base, head, focus=case.focus, skill=skill, model=model,
                                                output=run.path, evaluation_split=manifest.split, probe_runner=probe_runner,
                                                verify_findings=verify_findings)
            except RepositoryError as exc:
                artifact = None
                report = {"status": "failed", "findings": [], "reason": str(exc), "tokens": None}
            stop = record({
                "id": case.id, "source": case.source, "mode": "review", "group": group,
                "base": base, "head": head, "status": report["status"], "reason": report["reason"],
                "skill_sha256": report.get("skill_sha256"), "clean": not case.expected,
                "tokens": report["tokens"], "artifact": artifact.name if artifact else None,
                "attempt": attempt_no, "files_reviewed": len(report.get("files_reviewed", [])),
                "changed_files": len(report.get("changes", [])),
                "verification": [item["status"] for item in report.get("finding_verification", [])],
                "finding_verdicts": {item["finding"]: item["status"] for item in report.get("finding_verification", [])},
                "rules_loaded": [item["id"] for item in report.get("skill_rules", [])],
                "rule_loads": {item["id"]: {key: item[key] for key in ("loaded_at", "estimated_prompt_tokens")}
                               for item in report.get("skill_rules", [])},
                "finding_rules": {item["id"]: item.get("rule_ids", []) for item in report["findings"]},
                "unconfirmed_finding_rules": {item["id"]: item.get("rule_ids", [])
                                              for item in report.get("unconfirmed_findings", [])},
                "usage": report.get("usage"), "elapsed_seconds": report.get("elapsed_seconds"),
                **grade_review(report, case.expected),
            })
            if stop:
                return run.path, save()
        for attempt_no, (case, repo, commit, training, grading, visible_patch, test_patch) in product(range(1, repeat + 1), prepared_fixes):
            if (case.id, None, attempt_no) in reused:
                continue
            if budget_stop():
                return run.path, save()
            assert runner is not None
            preparation = None
            prepared = None
            if auto_tests:
                if (grading, test_patch) == (training, visible_patch):
                    raise ValueError(f"Automatic evaluation of {case.id} requires separate hidden acceptance tests.")
                preparation, prepared, training, visible_patch = await prepare_tests(
                    repo, case.base, commit, issue=case.issue, runner=runner, model=model, output=run.path,
                    expected_behavior=case.issue if case.confirmed_contract else None,
                )
            if training is None:
                artifact, report = preparation, {**prepared, "tokens": None, "patch_sha256": None}
            else:
                source = {"test_preparation": str(preparation / "test-plan.json")} if preparation else None
                artifact, report = await fix(repo, commit, issue=case.issue, plan=training, runner=runner, model=model,
                                             output=run.path, test_patch=visible_patch, source=source)
            row = {
                "id": case.id, "source": case.source, "mode": "fix", "commit": commit,
                "artifact": artifact.name, "status": "provider_error" if report["status"] == "provider_error" else "unresolved",
                "reason": report["reason"], "tokens": report["tokens"], "attempt": attempt_no,
                "f2p_total": len(grading.fail_to_pass), "p2p_total": len(grading.pass_to_pass), "f2p_passed": 0, "p2p_passed": 0,
                "test_preparation": preparation.name if preparation else None,
                "preparation_status": prepared["status"] if prepared else None,
                "test_source": (prepared.get("observations", {}).get(training.fail_to_pass[0], {}).get("source")
                                if prepared and training else None),
                "preparation_usage": prepared.get("usage") if prepared else None,
                "usage": report.get("usage"), "elapsed_seconds": report.get("elapsed_seconds", 0)
                + (prepared["elapsed_seconds"] if prepared and training else 0),
            }
            if report["patch_sha256"]:
                await _grade_fix(run, row, repo, commit, grading, runner, artifact, test_patch)
                if row["status"] == "resolved" and report["status"] != "complete":
                    row.update(status="unresolved", reason="visible_verification_incomplete")
            if record(row):
                return run.path, save()
    except asyncio.CancelledError:
        run.finish("interrupted")
        save()
        raise
    except Exception:
        run.finish("failed")
        save()
        raise
    run.finish("complete", runs=len(rows))
    return run.path, save()


def _read_checkpoint(directory: Path) -> dict:
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("mode") != "eval" or not isinstance(report.get("cases"), list):
        raise ValueError("Select an evaluation run directory containing evaluation.json.")
    return report


def compare_evaluations(baseline: Path, candidate: Path, output: Path) -> Path:
    left, right = (_read_checkpoint(path) for path in (baseline, candidate))
    settings = ("inputs_sha256", "model", "protocol", "endpoint_sha256", "thinking", "fold_memory_mode", "token_rates",
                "max_tokens", "max_cost", "max_tool_batches", "max_tool_calls", "timeout_seconds", "review_environment",
                "environment", "repeat", "review_groups", "total_tokens_limit", "total_requests_limit")
    differences = [key for key in settings if left.get(key) != right.get(key)]
    if differences:
        raise ValueError("Evaluation settings differ for " + ", ".join(differences) + ".")
    runs = [{(row["id"], row.get("group"), row.get("attempt", 1)): row for row in report["cases"]}
            for report in (left, right)]
    rows = []
    for key in dict.fromkeys([*runs[0], *runs[1]]):
        before = runs[0].get(key, {})
        after = runs[1].get(key, {})
        old_hits, new_hits = ({item["expected_index"] for item in row.get("matches", [])}
                              if row.get("status") == "complete" else set() for row in (before, after))
        rows.append({"id": key[0], "group": key[1], "attempt": key[2],
                     "baseline_status": before.get("status", "not_run"), "candidate_status": after.get("status", "not_run"),
                     "gained": sorted(new_hits - old_hits), "lost": sorted(old_hits - new_hits),
                     "baseline_fp": before.get("fp"), "candidate_fp": after.get("fp")})
    run = Run(output, "eval_comparison", baseline=left["run_id"], candidate=right["run_id"],
              baseline_auto_tests=left.get("auto_tests", False), candidate_auto_tests=right.get("auto_tests", False),
              baseline_runtime_sha256=left.get("runtime_sha256"), candidate_runtime_sha256=right.get("runtime_sha256"),
              same_review_verifier=left.get("independent_verifier") == right.get("independent_verifier"),
              baseline_verifier=left.get("independent_verifier"), candidate_verifier=right.get("independent_verifier"))
    run.finish("complete")
    run.write("comparison.json", {**run.details, "cases": rows, "baseline_summary": left["summary"],
                                  "candidate_summary": right["summary"]})
    return run.path


def review_artifact(directory: Path, name: object) -> Path:
    directory = directory.resolve()
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("The evaluation references an invalid Review artifact.")
    child = directory / name
    report = child / "review.json"
    if child.resolve().parent != directory or report.resolve() != report:
        raise ValueError("Review evidence must stay inside its evaluation directory.")
    return report


def evaluated_review(directory: Path, case_id: str, group: str, attempt: int = 1) -> tuple[Path, ReviewCase, dict]:
    directory = directory.resolve()
    evaluation = _read_checkpoint(directory)
    manifest_path = directory / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != evaluation.get("inputs_sha256", {}).get("manifest.json"):
        raise ValueError("The frozen manifest differs from the evaluation record.")
    manifest = _load_manifest(manifest_path)
    if manifest.split in {"validation", "holdout"}:
        raise ValueError("Independent validation cases are reserved for checking candidates.")
    case = next((item for item in manifest.reviews if item.id == case_id), None)
    rows = [row for row in evaluation["cases"] if row.get("mode") == "review"
            and row.get("id") == case_id and row.get("group") == group and row.get("attempt", 1) == attempt]
    if case is None or len(rows) != 1 or rows[0].get("status") != "complete":
        raise ValueError("Choose one completed Review case and Skill group from the evaluation.")
    row = rows[0]
    path = review_artifact(directory, row.get("artifact"))
    report = read_review(path)
    expected = {"run_id": row["artifact"], "status": "complete", "base": case.base, "head": case.head,
                "repo": str(case.repo), "skill_sha256": row.get("skill_sha256"), "evaluation_split": manifest.split}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("The Review artifact differs from the frozen evaluation case.")
    score = grade_review(report, case.expected)
    return path, case, {"run_id": evaluation["run_id"], "case": case_id, "group": group, "attempt": attempt, **score}


def _copy_checkpoint_evidence(source: Path, target: Path, rows: list[dict]) -> None:
    source = source.resolve()
    artifacts = {row[key] for row in rows for key in ("artifact", "test_preparation") if row.get(key)}
    for name in artifacts | {"tests"}:
        path = source / name
        if Path(name).name != name or path.parent != source or path.resolve() != path:
            raise ValueError("Invalid artifact path in the evaluation checkpoint.")
        if name in artifacts and not path.is_dir():
            raise ValueError(f"Missing evidence for checkpoint artifact {name}.")
        if path.is_dir():
            shutil.copytree(path, target / name, symlinks=True)


async def resume_evaluation(
    checkpoint: Path, *, output: Path, progress: Callable[[dict], None] | None = None,
) -> tuple[Path, dict]:
    previous = _read_checkpoint(checkpoint)
    if previous.get("runtime_version") != Model.RUNTIME_VERSION:
        raise ValueError("This checkpoint belongs to a different runtime version. Start a fresh evaluation with its frozen inputs.")
    environment = previous["environment"]
    runner = None
    if environment:
        runner = PytestRunner(local=environment["executor"] == "local", image=environment.get("image_id"),
                              timeout=environment["timeout_seconds"])
    review_environment = previous.get("review_environment")
    probe_runner = (PytestRunner(local=False, image=review_environment["image_id"], timeout=review_environment["timeout_seconds"])
                    if review_environment else None)
    model = Model.configured(name=previous["model"], protocol=previous["protocol"],
                             max_turns=previous["max_tool_batches"], timeout=previous["timeout_seconds"],
                             max_tokens=previous["max_tokens"], max_cost=previous["max_cost"],
                             max_tools=previous.get("max_tool_calls"),
                             fold_memory_mode=previous["fold_memory_mode"], thinking=previous["thinking"],
                             record_snapshots=previous.get("record_snapshots", False))
    evolved_skill = checkpoint / "evolved-skill.md"
    return await evaluate(checkpoint / "manifest.json", model=model, output=output, runner=runner, probe_runner=probe_runner,
                          verify_findings=previous.get("independent_verifier", False),
                          auto_tests=previous.get("auto_tests", False),
                          repeat=previous.get("repeat", 1), total_tokens=previous.get("total_tokens_limit"),
                          total_requests=previous.get("total_requests_limit"),
                          case_ids=tuple(previous.get("selected_cases", ())),
                          baseline_skill=checkpoint / "baseline-skill.md",
                          evolved_skill=evolved_skill if evolved_skill.is_file() else None,
                          progress=progress, checkpoint=checkpoint, review_groups=tuple(previous["review_groups"]))


async def _grade_fix(run: Run, row: dict, repo: Repository, commit: str, grading: TestPlan, runner: PytestRunner,
                     artifact: Path, test_patch: bytes) -> None:
    prefix = f"grade-{artifact.name}"
    try:
        baseline = await check_tests(repo, commit, grading, runner, run, prefix + "-baseline", test_patch=test_patch)
        row["grading_baseline"] = baseline
        if not correct_baseline(baseline):
            row.update(status="grading_error", reason="invalid_grading_baseline")
            return
        final = await check_tests(repo, commit, grading, runner, run, prefix + "-patched",
                                  patch=(artifact / "patch.diff").read_bytes(), test_patch=test_patch)
    except RepositoryError as exc:
        row.update(status="grading_error", reason=str(exc))
        return
    row.update(
        f2p_passed=sum(item["group"] == "FAIL_TO_PASS" and item["outcome"] == "passed" for item in final),
        p2p_passed=sum(item["group"] == "PASS_TO_PASS" and item["outcome"] == "passed" for item in final),
        grading_verification=final,
        reason=None if all(item["outcome"] == "passed" for item in final) else "grading_tests_failed",
    )
    if row["reason"] is None:
        row["status"] = "resolved"
