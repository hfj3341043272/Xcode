from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
from time import monotonic
from typing import Callable

from agents.agent import RequestBudget
from agents.model_response import PROVIDER_STOP_STATUSES
from agents.storage import atomic_write_bytes

from .benchmark import (
    NON_TRAINING_SPLITS, Expected, Manifest, ReviewCase, _fix_inputs, _load_manifest,
    benchmark_probe_runner, test_instances, validate_cases, validate_manifest,
)
from .evaluation_experiments import REVIEW_GROUPS, compare_evaluations, review_diagnostics, review_metrics
from .evaluation_report import write_summary
from .fix import TestPlan, check_tests, correct_baseline, fix
from .review import read_review, review
from .runtime import Model, Run, provider_error
from .sandbox import PytestRunner
from .workspace import Repository, RepositoryError


def _runtime_signature() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for package in ("agents", "repo_agent"):
        for path in sorted((root / package).glob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_text(encoding="utf-8").encode("utf-8") + b"\0")
    digest.update((root / "requirements.txt").read_text(encoding="utf-8").encode("utf-8"))
    return digest.hexdigest()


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
    assigned = _one_to_one(overlaps)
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


def _one_to_one(overlaps: list[list[int]]) -> dict[int, int]:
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

    for index in range(len(overlaps)):
        assign(index, set())
    return assigned


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(rows: list[dict], *, formal: bool = False, experiments: bool = False) -> dict:
    summary = {"review": {}, "fix": {}}
    for group in dict.fromkeys(row["group"] for row in rows if row["mode"] == "review"):
        reviews = [row for row in rows if row["mode"] == "review" and row["group"] == group]
        graded = reviews if formal else [row for row in reviews if row["status"] != "provider_error"]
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
            "provider_errors": sum(row["status"] == "provider_error" for row in reviews),
            "status_counts": dict(Counter(row["status"] for row in reviews)),
            "tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "findings": tp + fp, "known_defects": tp + fn,
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "end_to_end_recall": _ratio(sum(row["tp"] for row in completed),
                                        sum(row["tp"] + row["fn"] for row in reviews)),
            "diff_coverage": _ratio(sum(row.get("files_reviewed", 0) for row in reviews),
                                    sum(row.get("changed_files", 0) for row in reviews)),
            "clean_cases": sum(row["clean"] for row in reviews), "clean_reviewed": len(clean),
            "clean_with_findings": sum(row["fp"] > 0 for row in clean),
            "clean_false_positive_rate": _ratio(sum(row["fp"] > 0 for row in clean), len(clean)),
            "usage_recorded": len(usage),
            "usage": {key: sum(item[key] for item in usage) if usage else None
                      for key in ("input_tokens", "output_tokens", "side_input_tokens", "side_output_tokens", "tool_batches")},
            "timed_tasks": len(elapsed), "elapsed_seconds": round(sum(elapsed), 3) if elapsed else None,
        }
        if experiments:
            summary["review"][group].update(review_metrics(reviews))
    fixes = [row for row in rows if row["mode"] == "fix"]
    if fixes:
        summary["fix"] = {
            "resolved": sum(row["status"] == "resolved" for row in fixes), "tasks": len(fixes),
            "provider_errors": sum(row["status"] == "provider_error" for row in fixes),
            "status_counts": dict(Counter(row["status"] for row in fixes)),
            "resolution_rate": _ratio(sum(row["status"] == "resolved" for row in fixes), len(fixes)),
            "elapsed_seconds": round(sum(row.get("elapsed_seconds") or 0 for row in fixes), 3),
            "tokens": sum(sum((row.get(phase) or {}).get(field, 0)
                              for field in ("input_tokens", "output_tokens", "side_input_tokens", "side_output_tokens"))
                          for row in fixes for phase in ("usage", "preparation_usage")),
        }
        visible = "visible" if formal else ""
        for name, prefix in (("fail_to_pass", "f2p"), ("pass_to_pass", "p2p"), ("hidden", "hidden")):
            key = f"{visible}_{prefix}" if visible and name != "hidden" else prefix
            summary["fix"][name] = {field: sum(row.get(f"{key}_{field}") or 0 for row in fixes)
                                    for field in ("passed", "total")}
        if formal:
            summary["fix"]["unmeasured_tasks"] = sum(row.get("hidden_total") is None or row.get("visible_f2p_total") is None
                                                     for row in fixes)
        if any(row.get("preparation_status") for row in fixes):
            from .evaluation_experiments import automatic_metrics

            summary["fix"]["automatic_preparation"] = automatic_metrics(fixes)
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
    probe_runner = benchmark_probe_runner(manifest, runner, probe_runner)
    if manifest.benchmark and auto_tests:
        raise ValueError("The formal benchmark uses frozen tests. Use fix --auto-tests for an individual repair.")
    if manifest.fixes and auto_tests and not runner.image:
        raise ValueError("Automatic Fix evaluation requires a Docker image.")
    groups_selected = review_groups or ("baseline",)
    fixed_skills = []
    if manifest.reviews:
        if set(groups_selected).difference(REVIEW_GROUPS):
            raise ValueError("Select Review groups from no_skill, baseline, and evolved.")
        if "evolved" in groups_selected and evolved_skill is None:
            raise ValueError("The evolved Review group requires --evolved-skill.")
        skill_inputs = {"no_skill": None, "baseline": baseline_skill, "evolved": evolved_skill}
        for group in REVIEW_GROUPS:
            if group not in groups_selected:
                continue
            skill = skill_inputs[group]
            text = skill.read_text(encoding="utf-8") if skill is not None else None
            if text is not None and len(text) > 24_000:
                raise ValueError(f"Review checklist {group} exceeds 24,000 characters.")
            fixed_skills.append((group, text))
    manifest_root = manifest_path.resolve().parent
    prepared_reviews = []
    for case in manifest.reviews:
        path = (manifest_root / case.repo).resolve()
        if manifest.benchmark:
            prepared_reviews.append((case, path, case.base, case.head))
        else:
            repo = Repository(path)
            prepared_reviews.append((case, repo.path, repo.commit(case.base), repo.commit(case.head)))
    prepared_fixes = []
    for case in manifest.fixes:
        path = (manifest_root / case.repo).resolve()
        training, grading, visible_patch, test_patch = _fix_inputs(case, manifest_root)
        if manifest.benchmark:
            commit, base = case.commit, case.base
        else:
            repo = Repository(path)
            path, commit, base = repo.path, repo.commit(case.commit), repo.commit(case.base) if case.base else None
        prepared_fixes.append((case, path, commit, base, training, grading, visible_patch, test_patch))

    frozen_files = {f"{group}-skill.md": text.encode("utf-8") for group, text in fixed_skills if text is not None}
    fixed_fixes = []
    for index, (case, path, commit, base, _, _, visible, grading) in enumerate(prepared_fixes, start=1):
        visible_name = f"fix-{index:02}-visible.patch" if visible else None
        grading_name = f"fix-{index:02}-grading.patch" if grading and grading != visible else None
        if visible_name:
            frozen_files[visible_name] = visible
        if grading_name:
            frozen_files[grading_name] = grading
        fixed_fixes.append({**case.model_dump(mode="json"), "repo": str(path), "commit": commit, "base": base,
                            "visible_test_patch": visible_name, "test_patch": grading_name})
    frozen_manifest = {
        "name": manifest.name, "kind": manifest.kind,
        "split": manifest.split,
        "docker_image": manifest.docker_image,
        "reviews": [
            {**case.model_dump(mode="json"), "repo": str(path), "base": base, "head": head}
            for case, path, base, head in prepared_reviews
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
        retry_statuses = {"provider_error", "test_environment_error", "model_timeout"}
        rows.extend(row for row in previous["cases"] if row["status"] not in retry_statuses
                    and row.get("reason") != "model_timeout" and not provider_error(row.get("reason"))
                    and (row["status"] == "resolved" or not provider_error(row.get("agent_stop_reason"))))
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
    review_jobs = list(product(range(1, repeat + 1), prepared_reviews, groups))
    fix_jobs = list(product(range(1, repeat + 1), prepared_fixes))
    validated: dict[str, dict] = {}
    experiments = verify_findings or len(groups) > 1 or any(group != "baseline" for group, _ in groups) or repeat > 1

    def save() -> dict:
        finished = {(row["id"], row.get("group"), row["attempt"]) for row in rows}
        pending = [
            {"id": case.id, "mode": "review", "group": group, "attempt": attempt_no, "clean": not case.expected,
             "tp": 0, "fp": 0, "fn": len(case.expected), **_pending_status(validated.get(case.id))}
            for attempt_no, (case, *_), (group, _) in review_jobs if (case.id, group, attempt_no) not in finished
        ] + [
            {"id": case.id, "mode": "fix", "attempt": attempt_no, **_pending_status(validated.get(case.id)),
             **_fix_counts(validated.get(case.id))}
            for attempt_no, (case, *_) in fix_jobs if (case.id, None, attempt_no) not in finished
        ]
        report = {**run.details, "summary": summarize(rows + pending if manifest.benchmark else rows,
                                                       formal=manifest.benchmark, experiments=experiments),
                  "cases": rows, "pending_cases": pending}
        if pool:
            report["aggregate_usage"] = {"tokens": pool.tokens, "requests": pool.requests}
        run.write("evaluation.json", report)
        write_summary(run.path, report)
        return report

    def budget_stop() -> bool:
        if pool is not None and (reason := pool.exceeded()):
            run.finish("partial", reason=reason, runs=len(rows))
            return True
        return False

    def record(row: dict) -> bool:
        rows.append(row)
        run.event({"event": "evaluation_case", "case": row["id"], "status": row["status"],
                   "reason": row.get("reason"), "attempt": row["attempt"], "artifact": row.get("artifact")})
        save()
        if progress:
            progress(row)
        stops = {f"model_http_{code}" for code in PROVIDER_STOP_STATUSES}
        failure = next((row.get(key) for key in ("agent_stop_reason", "reason") if row.get(key) in stops), None)
        if failure:
            run.finish("partial", reason=failure, runs=len(rows))
            return True
        return False

    try:
        save()
        if manifest.benchmark:
            # Validate the exact frozen commits and test patches before the first model request.
            frozen = _load_manifest(run.path / "manifest.json")
            validation = await validate_cases(frozen, run.path, run, runner, probe_runner, progress)
            validated.update((row["id"], row) for row in validation["cases"])
            run.event({"event": "benchmark_validated", "valid": validation["valid"], "total": validation["total"]})
            if validation["status"] != "complete":
                run.finish("failed", reason="invalid_benchmark", runs=len(rows))
                return run.path, save()
        for attempt_no, (case, path, base, head), (group, skill) in review_jobs:
            if (case.id, group, attempt_no) in reused:
                continue
            if budget_stop():
                return run.path, save()
            try:
                artifact, report = await review(Repository(path), base, head, focus=case.focus, skill=skill, model=model,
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
                "review_sha256": hashlib.sha256((artifact / "review.json").read_bytes()).hexdigest() if artifact else None,
                "attempt": attempt_no, "files_reviewed": len(report.get("files_reviewed", [])),
                "changed_files": len(report.get("changes", [])),
                "usage": report.get("usage"), "elapsed_seconds": report.get("elapsed_seconds"),
                **grade_review(report, case.expected),
                **(review_diagnostics(report) if experiments else {}),
            })
            if stop:
                return run.path, save()
        for attempt_no, (case, path, commit, base, training, grading, visible_patch, test_patch) in fix_jobs:
            if (case.id, None, attempt_no) in reused:
                continue
            if budget_stop():
                return run.path, save()
            started_at = monotonic()
            assert runner is not None
            repo = Repository(path)
            preparation = None
            prepared = None
            if auto_tests:
                from .test_preparation import prepare_tests

                if (grading, test_patch) == (training, visible_patch):
                    raise ValueError(f"Automatic evaluation of {case.id} requires separate hidden acceptance tests.")
                preparation, prepared, training, visible_patch = await prepare_tests(
                    repo, base, commit, issue=case.issue, runner=runner, model=model, output=run.path,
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
                "patch_sha256": report["patch_sha256"], "agent_stop_reason": report.get("agent_stop_reason"),
                **(_fix_counts(validated[case.id]) if manifest.benchmark else
                   {"f2p_total": len(grading.fail_to_pass), "p2p_total": len(grading.pass_to_pass),
                    "f2p_passed": 0, "p2p_passed": 0}),
                "test_preparation": preparation.name if preparation else None,
                "preparation_status": prepared["status"] if prepared else None,
                "test_source": (prepared.get("observations", {}).get(training.fail_to_pass[0], {}).get("source")
                                if prepared and training else None),
                "preparation_usage": prepared.get("usage") if prepared else None,
                "usage": report.get("usage"),
            }
            _classify_fix_failure(row, report)
            if report["patch_sha256"] and manifest.benchmark:
                await _grade_benchmark_patch(run, row, repo, commit, runner, artifact / "patch.diff",
                                             (("visible", training, visible_patch), ("grading", grading, test_patch)),
                                             validated[case.id]["checks"])
                if row["status"] == "resolved" and report["status"] != "complete":
                    row.update(status="unresolved", reason="visible_verification_incomplete")
            elif report["patch_sha256"]:
                await _grade_fix(run, row, repo, commit, grading, runner, artifact, test_patch)
                if row["status"] == "resolved" and report["status"] != "complete":
                    row.update(status="unresolved", reason="visible_verification_incomplete")
            row["elapsed_seconds"] = round(monotonic() - started_at, 3)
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
    incomplete = manifest.benchmark and any(
        row["status"] not in {"complete", "resolved", "unresolved"} or row.get("reason") == "model_timeout"
        for row in rows
    )
    run.finish("partial" if incomplete else "complete", runs=len(rows))
    return run.path, save()


def _pending_status(validation: dict | None) -> dict:
    if validation and validation["status"] == "invalid":
        return {"status": validation.get("failure_kind", "invalid_dataset"), "reason": validation["reason"]}
    return {"status": "not_run"}


def _fix_counts(validation: dict | None) -> dict:
    counts = {}
    for stage, prefix in (("visible", "visible_"), ("grading", "")):
        observed = (validation or {}).get("checks", {}).get(stage, {}).get("instances")
        for group, name in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
            counts[f"{prefix}{name}_total"] = (sum(item["group"] == group for item in observed.values())
                                              if observed is not None else None)
            counts[f"{prefix}{name}_passed"] = 0
    counts["hidden_total"] = None if counts["f2p_total"] is None else counts["f2p_total"] + counts["p2p_total"]
    counts["hidden_passed"] = 0
    return counts


def _classify_fix_failure(row: dict, report: dict) -> None:
    for phase in ("baseline", "verification"):
        if any(item["outcome"] in {"error", "skipped", "timeout"} for item in report.get(phase, [])):
            row.update(status="test_environment_error", reason=f"{phase}_tests_not_executable")
            return
    if row["reason"] == "model_timeout":
        row["status"] = "model_timeout"


def _read_checkpoint(directory: Path) -> dict:
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("mode") != "eval" or not isinstance(report.get("cases"), list):
        raise ValueError("Select an evaluation run directory containing evaluation.json.")
    return report


def review_artifact(directory: Path, name: object, digest: str | None = None) -> Path:
    directory = directory.resolve()
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("The evaluation references an invalid Review artifact.")
    child = directory / name
    report = child / "review.json"
    if child.resolve().parent != directory or report.resolve() != report:
        raise ValueError("Review evidence must stay inside its evaluation directory.")
    if digest is not None and hashlib.sha256(report.read_bytes()).hexdigest() != digest:
        raise ValueError("Review artifact differs from its evaluation digest.")
    return report


def evaluated_review(directory: Path, case_id: str, group: str, attempt: int = 1) -> tuple[Path, ReviewCase, dict]:
    directory = directory.resolve()
    evaluation = _read_checkpoint(directory)
    manifest_path = directory / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != evaluation.get("inputs_sha256", {}).get("manifest.json"):
        raise ValueError("The frozen manifest differs from the evaluation record.")
    manifest = _load_manifest(manifest_path)
    if manifest.split in NON_TRAINING_SPLITS:
        raise ValueError("Independent validation cases are reserved for checking candidates.")
    case = next((item for item in manifest.reviews if item.id == case_id), None)
    rows = [row for row in evaluation["cases"] if row.get("mode") == "review"
            and row.get("id") == case_id and row.get("group") == group and row.get("attempt", 1) == attempt]
    if case is None or len(rows) != 1 or rows[0].get("status") != "complete":
        raise ValueError("Choose one completed Review case and Skill group from the evaluation.")
    row = rows[0]
    path = review_artifact(directory, row.get("artifact"), row.get("review_sha256"))
    report = read_review(path)
    expected = {"run_id": row["artifact"], "status": "complete", "base": case.base, "head": case.head,
                "repo": str(case.repo), "skill_sha256": row.get("skill_sha256"), "evaluation_split": manifest.split}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("The Review artifact differs from the frozen evaluation case.")
    score = grade_review(report, case.expected)
    return path, case, {"run_id": evaluation["run_id"], "case": case_id, "group": group, "attempt": attempt, **score}


def _copy_checkpoint_evidence(source: Path, target: Path, rows: list[dict]) -> None:
    source = source.resolve()
    for row in rows:
        if row.get("review_sha256"):
            review_artifact(source, row.get("artifact"), row["review_sha256"])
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
    expected = test_instances(baseline)
    observed = test_instances(final)
    row.update(
        f2p_total=sum(item["group"] == "FAIL_TO_PASS" for item in expected.values()),
        p2p_total=sum(item["group"] == "PASS_TO_PASS" for item in expected.values()),
        f2p_passed=sum(observed.get(key, {}).get("outcome") == "passed" for key, item in expected.items()
                       if item["group"] == "FAIL_TO_PASS"),
        p2p_passed=sum(observed.get(key, {}).get("outcome") == "passed" for key, item in expected.items()
                       if item["group"] == "PASS_TO_PASS"),
        grading_verification=final,
        reason=None if expected.keys() == observed.keys() and all(item["outcome"] == "passed" for item in final)
        else "grading_tests_failed",
    )
    if row["reason"] is None:
        row["status"] = "resolved"


async def _grade_benchmark_patch(
    run: Run, row: dict, repo: Repository, commit: str, runner: PytestRunner, patch_path: Path,
    suites: tuple[tuple[str, TestPlan, bytes], ...], checks: dict,
) -> None:
    protected = set().union(*(plan.protected() for _, plan, _ in suites))
    accepted = True
    row["independent_tests"] = {}
    try:
        patch = patch_path.read_bytes()
        if not patch or hashlib.sha256(patch).hexdigest() != row["patch_sha256"]:
            raise ValueError("The candidate patch is empty or differs from the Fix artifact.")
        for stage, plan, test_patch in suites:
            tests = await check_tests(repo, commit, plan, runner, run, f"grade-{patch_path.parent.name}-{stage}",
                                      patch=patch, test_patch=test_patch, protected=protected)
            row["independent_tests"][stage] = tests
            expected = checks[stage]["instances"]
            observed = test_instances(tests)
            passed = {key for key, item in expected.items()
                      if observed.get(key) == {"group": item["group"], "outcome": "passed"}}
            if stage == "visible":
                row["visible_f2p_passed"] = sum(expected[key]["group"] == "FAIL_TO_PASS" for key in passed)
                row["visible_p2p_passed"] = sum(expected[key]["group"] == "PASS_TO_PASS" for key in passed)
            else:
                row["f2p_passed"] = sum(expected[key]["group"] == "FAIL_TO_PASS" for key in passed)
                row["p2p_passed"] = sum(expected[key]["group"] == "PASS_TO_PASS" for key in passed)
                row["hidden_passed"] = len(passed)
            if any(item["outcome"] in {"error", "skipped", "timeout"} for item in tests):
                row.update(status="test_environment_error", reason=f"{stage}_tests_not_executable")
            accepted &= passed == expected.keys() == observed.keys()
    except (RepositoryError, ValueError, OSError) as exc:
        row.update(status="grading_error", reason=str(exc))
        return
    if accepted:
        row.update(status="resolved", reason=None)
    elif row["status"] != "test_environment_error":
        row.update(status="unresolved", reason="independent_tests_failed")
