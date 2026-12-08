from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import shutil
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.storage import atomic_write_bytes

from .fix import TestPlan, check_tests, correct_baseline, fix
from .review import changed_line_ranges, review
from .runtime import Model, Run, provider_error
from .sandbox import PytestRunner
from .workspace import Repository, RepositoryError, git


class ManifestRow(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expected(ManifestRow):
    path: str
    start_line: Annotated[int, Field(gt=0)]
    end_line: Annotated[int, Field(gt=0)]
    side: Literal["old", "new"] = "new"
    any_terms: list[str] = Field(default_factory=list)


class ReviewCase(ManifestRow):
    id: str
    repo: Path
    base: str
    head: str
    source: str
    focus: str = "correctness and regressions"
    expected: list[Expected]


class FixCase(ManifestRow):
    id: str
    repo: Path
    commit: str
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
) -> tuple[Path, dict]:
    manifest = _load_manifest(manifest_path, case_ids)
    if manifest.fixes and runner is None:
        raise ValueError("Fix validation requires --image or --local-tests.")
    root = manifest_path.resolve().parent
    run = Run(output, "eval_validation", dataset=manifest.name, kind=manifest.kind,
              environment=runner.describe() if runner else None)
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


def _validate_review(case: ReviewCase, repo: Repository, row: dict) -> None:
    base, head = repo.commit(case.base), repo.commit(case.head)
    ancestor = repo.merge_base(base, head)
    paths = repo.changed_paths(ancestor, head)
    row.update(mode="review", base=base, head=head, merge_base=ancestor,
               changed_paths=paths, expected_findings=len(case.expected))
    if not paths:
        raise ValueError("Review contains no changed paths.")
    for gold in case.expected:
        if gold.path in paths:
            diff = repo.diff(ancestor, head, gold.path, context=0)
            lines = changed_line_ranges(diff, gold.side)
            if any(lines.start <= gold.end_line and gold.start_line < lines.stop for lines in lines):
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

    def matches(finding: dict, gold: Expected) -> bool:
        text = " ".join(finding[key] for key in ("title", "evidence", "impact")).casefold()
        return (
            finding["path"] == gold.path and finding["side"] == gold.side
            and gold.start_line <= finding["line"] <= gold.end_line
            and (not gold.any_terms or any(term.casefold() in text for term in gold.any_terms))
        )

    overlaps = [[index for index, gold in enumerate(expected) if matches(finding, gold)] for finding in findings]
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
    true = len(assigned)
    return {
        "tp": true, "fp": len(findings) - true, "fn": len(expected) - true,
        "matches": [{"finding": findings[index]["id"], "expected_index": gold} for gold, index in sorted(assigned.items())],
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(rows: list[dict]) -> dict:
    summary = {"review": {}, "fix": {}}
    for group in dict.fromkeys(row["group"] for row in rows if row["mode"] == "review"):
        reviews = [row for row in rows if row["mode"] == "review" and row["group"] == group]
        graded = [row for row in reviews if row["status"] != "provider_error"]
        tp, fp, fn = (sum(row[key] for row in graded) for key in ("tp", "fp", "fn"))
        clean = [row for row in reviews if row["clean"] and row["status"] == "complete"]
        summary["review"][group] = {
            "tasks": len(reviews), "complete": sum(row["status"] == "complete" for row in reviews),
            "partial": sum(row["status"] == "partial" for row in reviews),
            "failed": sum(row["status"] == "failed" for row in reviews),
            "provider_errors": len(reviews) - len(graded),
            "tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "clean_reviewed": len(clean), "clean_false_positive_rate": _ratio(sum(row["fp"] > 0 for row in clean), len(clean)),
        }
    fixes = [row for row in rows if row["mode"] == "fix"]
    if fixes:
        summary["fix"] = {
            "resolved": sum(row["status"] == "resolved" for row in fixes), "tasks": len(fixes),
            "provider_errors": sum(row["status"] == "provider_error" for row in fixes),
            "fail_to_pass": {"passed": sum(row["f2p_passed"] for row in fixes), "total": sum(row["f2p_total"] for row in fixes)},
            "pass_to_pass": {"passed": sum(row["p2p_passed"] for row in fixes), "total": sum(row["p2p_total"] for row in fixes)},
        }
    return summary


async def evaluate(
    manifest_path: Path, *, model: Model, output: Path, runner: PytestRunner | None,
    baseline_skill: Path, evolved_skill: Path | None, progress: Callable[[dict], None] | None = None,
    checkpoint: Path | None = None, case_ids: tuple[str, ...] = (), review_groups: tuple[str, ...] | None = None,
) -> tuple[Path, dict]:
    manifest = _load_manifest(manifest_path, case_ids)
    if manifest.fixes and runner is None:
        raise ValueError("Fix evaluation requires --image or --local-tests.")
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
                            "visible_test_patch": visible_name, "test_patch": grading_name})
    frozen_manifest = {
        "name": manifest.name, "kind": manifest.kind,
        "reviews": [
            {**case.model_dump(mode="json"), "repo": str(repo.path), "base": base, "head": head}
            for case, repo, base, head in prepared_reviews
        ],
        "fixes": fixed_fixes,
    }
    frozen_files["manifest.json"] = (json.dumps(frozen_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    settings = {
        "dataset": manifest.name, "kind": manifest.kind, "environment": runner.describe() if runner else None,
        "planned_runs": len(prepared_reviews) * len(fixed_skills) + len(prepared_fixes),
        "review_groups": [group for group, _ in fixed_skills],
        "inputs_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in frozen_files.items()},
        "runtime_sha256": _runtime_signature(), **model.describe(),
    }
    attempt = {}
    rows: list[dict] = []
    if checkpoint is not None:
        previous = _read_checkpoint(checkpoint)
        if any(previous.get(key) != value for key, value in settings.items()):
            raise ValueError("Checkpoint settings, source, or frozen inputs differ. Start a fresh evaluation.")
        rows.extend(row for row in previous["cases"]
                    if row["status"] != "provider_error" and not provider_error(row.get("reason")))
        attempt = {"resumed_from": previous["run_id"], "reused_runs": len(rows)}
    reused = {(row["id"], row.get("group")) for row in rows}
    run = Run(output, "eval", **settings, **attempt)
    if checkpoint is not None:
        _copy_checkpoint_evidence(checkpoint, run.path, rows)
    for name, content in frozen_files.items():
        atomic_write_bytes(run.path / name, content)
    groups = [(group, run.path / f"{group}-skill.md" if text is not None else None) for group, text in fixed_skills]
    def save() -> dict:
        report = {**run.details, "summary": summarize(rows), "cases": rows}
        run.write("evaluation.json", report)
        return report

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
        for case, repo, base, head in prepared_reviews:
            for group, skill in groups:
                if (case.id, group) in reused:
                    continue
                try:
                    artifact, report = await review(repo, base, head, focus=case.focus, skill=skill, model=model, output=run.path)
                except RepositoryError as exc:
                    artifact = None
                    report = {"status": "failed", "findings": [], "reason": str(exc), "tokens": None}
                stop = record({
                    "id": case.id, "source": case.source, "mode": "review", "group": group,
                    "base": base, "head": head, "status": report["status"], "reason": report["reason"],
                    "skill_sha256": report.get("skill_sha256"), "clean": not case.expected,
                    "tokens": report["tokens"], "artifact": artifact.name if artifact else None,
                    **grade_review(report, case.expected),
                })
                if stop:
                    return run.path, save()
        for case, repo, commit, training, grading, visible_patch, test_patch in prepared_fixes:
            if (case.id, None) in reused:
                continue
            assert runner is not None
            artifact, report = await fix(repo, commit, issue=case.issue, plan=training, runner=runner, model=model,
                                         output=run.path, test_patch=visible_patch)
            row = {
                "id": case.id, "source": case.source, "mode": "fix", "commit": commit,
                "artifact": artifact.name, "status": "provider_error" if report["status"] == "provider_error" else "unresolved",
                "reason": report["reason"], "tokens": report["tokens"],
                "f2p_total": len(grading.fail_to_pass), "p2p_total": len(grading.pass_to_pass), "f2p_passed": 0, "p2p_passed": 0,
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


def _copy_checkpoint_evidence(source: Path, target: Path, rows: list[dict]) -> None:
    source = source.resolve()
    artifacts = {row["artifact"] for row in rows if row.get("artifact")}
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
    model = Model.configured(name=previous["model"], protocol=previous["protocol"],
                             max_turns=previous["max_tool_batches"], timeout=previous["timeout_seconds"],
                             max_tokens=previous["max_tokens"], max_cost=previous["max_cost"],
                             fold_memory_mode=previous["fold_memory_mode"], thinking=previous["thinking"])
    evolved_skill = checkpoint / "evolved-skill.md"
    return await evaluate(checkpoint / "manifest.json", model=model, output=output, runner=runner,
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
