"""Frozen benchmark inputs and validation against pinned upstream repositories."""
from __future__ import annotations

import asyncio
from pathlib import Path
import re
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .fix import TestPlan, check_tests, correct_baseline
from .review import changed_line_ranges
from .runtime import Run
from .sandbox import PytestRunner, test_file
from .workspace import Repository, RepositoryError


NON_TRAINING_SPLITS = {"validation", "holdout", "benchmark"}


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
    repository_url: str | None = None
    basis: str | None = None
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
    repository_url: str | None = None
    issue: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    visible_test_patch: Path | None = None
    grade_fail_to_pass: tuple[str, ...] | None = None
    grade_pass_to_pass: tuple[str, ...] | None = None
    test_patch: Path | None = None
    reference_fix: str | None = None
    failure_terms: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)


class Manifest(ManifestRow):
    name: str
    kind: Literal["development", "formal"]
    split: Literal["development", "validation", "holdout", "benchmark"] | None = None
    docker_image: str | None = None
    reviews: list[ReviewCase] = Field(default_factory=list)
    fixes: list[FixCase] = Field(default_factory=list)

    @property
    def benchmark(self) -> bool:
        return self.split == "benchmark"


def _load_manifest(path: Path, case_ids: tuple[str, ...] = ()) -> Manifest:
    manifest = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    available = [case.id for case in [*manifest.reviews, *manifest.fixes]]
    if not available or len(available) != len(set(available)):
        raise ValueError("The evaluation manifest needs at least one case and unique case IDs.")
    if manifest.benchmark and (manifest.kind != "formal" or not manifest.docker_image):
        raise ValueError("A benchmark manifest must declare kind=formal and its Docker build profile.")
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


def benchmark_probe_runner(manifest: Manifest, runner: PytestRunner | None,
                           probe_runner: PytestRunner | None) -> PytestRunner | None:
    if manifest.fixes:
        if runner is None:
            raise ValueError("Fix evaluation requires --image or --local-tests.")
        if manifest.benchmark and not runner.image:
            raise ValueError(f"The formal Fix benchmark requires Docker. Build and select --image {manifest.docker_image}.")
    if manifest.benchmark and manifest.reviews:
        probe_runner = probe_runner or runner
        if probe_runner is None or not probe_runner.image:
            raise ValueError(f"The formal Review benchmark requires Docker. Select --image {manifest.docker_image}.")
    return probe_runner


async def validate_manifest(
    manifest_path: Path, *, output: Path, runner: PytestRunner | None,
    progress: Callable[[dict], None] | None = None, case_ids: tuple[str, ...] = (),
    probe_runner: PytestRunner | None = None,
) -> tuple[Path, dict]:
    manifest = _load_manifest(manifest_path, case_ids)
    probe_runner = benchmark_probe_runner(manifest, runner, probe_runner)
    run = Run(output, "eval_validation", dataset=manifest.name, kind=manifest.kind,
              environment=runner.describe() if runner else None,
              review_environment=probe_runner.describe() if probe_runner else None,
              docker_profile=manifest.docker_image)
    try:
        report = await validate_cases(manifest, manifest_path.resolve().parent, run, runner, probe_runner, progress)
    except asyncio.CancelledError:
        run.finish("interrupted")
        raise
    except Exception:
        run.finish("failed")
        raise
    run.finish(report["status"], valid=report["valid"], total=report["total"])
    report = {**report, **run.details}
    run.write("validation.json", report)
    return run.path, report


async def validate_cases(
    manifest: Manifest, root: Path, run: Run, runner: PytestRunner | None, probe_runner: PytestRunner | None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    cases = [*manifest.reviews, *manifest.fixes]
    rows = []
    for index, case in enumerate(cases, start=1):
        is_review = isinstance(case, ReviewCase)
        row = {"id": case.id, "mode": "review" if is_review else "fix", "source": case.source,
               "repository_url": case.repository_url, "status": "invalid"}
        try:
            if manifest.benchmark:
                _validate_provenance(case)
            repo = Repository(root / case.repo)
            if is_review:
                _validate_review(case, repo, row)
                if case.reproduction:
                    if probe_runner is None:
                        row["reproduction"] = "pending"
                    else:
                        await _validate_reproduction(case.reproduction, repo, row, probe_runner)
            else:
                assert runner is not None
                await _validate_fix(case, root, repo, runner, run, row, index, official=manifest.benchmark)
        except (RepositoryError, ValueError, OSError) as exc:
            row["reason"] = str(exc)
        else:
            row["status"] = "valid"
        rows.append(row)
        valid = sum(item["status"] == "valid" for item in rows)
        status = "running" if index < len(cases) else "complete" if valid == len(cases) else "failed"
        report = {"status": status, "valid": valid, "total": len(cases), "cases": rows}
        run.write("validation.json", {**run.details, **report})
        if progress:
            progress(row)
    return report


def _validate_provenance(case: ReviewCase | FixCase) -> None:
    url = case.repository_url or ""
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", url) or not re.fullmatch(
        re.escape(url) + r"/(?:(?:issues|pull)/\d+|commit/[0-9a-f]{40})", case.source,
    ):
        raise ValueError("Provide a public GitHub repository and a pinned issue, PR, or commit URL.")
    if isinstance(case, ReviewCase):
        commits = (case.base, case.head)
        if not case.reproduction or not case.basis:
            raise ValueError("Provide a reproduction and the tested basis for each Review case.")
    else:
        commits = (case.commit, case.reference_fix)
        if not (case.failure_terms and case.grade_fail_to_pass and case.grade_pass_to_pass and case.test_patch):
            raise ValueError("Provide independent grading tests and recognizable baseline failure evidence.")
    if not all(ref and re.fullmatch(r"[0-9a-f]{40}", ref) for ref in commits):
        raise ValueError("Benchmark commits must be full pinned Git SHAs.")


async def _validate_reproduction(case: Reproduction, repo: Repository, row: dict, runner: PytestRunner) -> None:
    observations = {}
    row["reproduction"] = observations
    for side, revision, expected in (("base", row["merge_base"], case.base_output), ("head", row["head"], case.head_output)):
        with repo.snapshot(revision, exclude_protected=True) as snapshot:
            result = await runner.run_probe(snapshot.path, case.source)
        observations[side] = {"expected": expected, **result}
        if result["outcome"] in {"timeout", "error"}:
            row["failure_kind"] = "test_environment_error"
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
    *, official: bool,
) -> None:
    commit = repo.commit(case.commit)
    reference = repo.commit(case.reference_fix) if case.reference_fix else None
    row.update(mode="fix", commit=commit, reference_fix=reference, checks={})
    if reference is not None:
        if reference == commit or repo.merge_base(commit, reference) != commit:
            raise ValueError("Reference must descend from the baseline commit.")
    elif official:
        raise ValueError("A formal Fix requires the upstream reference commit.")

    training, grading, visible, held_out = _fix_inputs(case, root)
    if official:
        files = [{test_file(node, allow_module=True) for node in plan.fail_to_pass + plan.pass_to_pass}
                 for plan in (training, grading)]
        if not held_out or held_out == visible or files[0] & files[1]:
            raise ValueError("Hidden tests must use separate files and a separate patch.")
    plans = [("visible", training, visible)]
    if (grading, held_out) != (training, visible):
        plans.append(("grading", grading, held_out))
    for stage, plan, test_patch in plans:
        phase = f"validate-{index:02}-{stage}"
        baseline = await check_tests(repo, commit, plan, runner, run, phase + "-baseline", test_patch=test_patch)
        check = row["checks"][stage] = {"baseline": baseline}
        _check_executable(row, baseline)
        if not correct_baseline(baseline):
            raise ValueError(f"The {stage} baseline does not reproduce the expected failing and passing tests.")
        check["instances"] = test_instances(baseline, require_measured=official)
        if official:
            terms = [term.casefold() for term in case.failure_terms]
            for result in baseline:
                if result["group"] == "FAIL_TO_PASS" and (
                    not result.get("failures") or any(not any(term in message.casefold() for term in terms)
                                                      for message in result["failures"].values())
                ):
                    raise ValueError(f"The {stage} F2P failure misses the case-specific evidence. See {result['log']}.")
        if reference is not None:
            reference_results = await check_tests(repo, reference, plan, runner, run, phase + "-reference",
                                                  test_patch=test_patch)
            check["reference"] = reference_results
            _check_executable(row, reference_results)
            if not all(item["outcome"] == "passed" for item in reference_results):
                raise ValueError(f"The {stage} tests did not all pass at the upstream reference commit.")
            measured = test_instances(reference_results, require_measured=official)
            if measured.keys() != check["instances"].keys():
                raise ValueError(f"The {stage} tests collect different instances on the baseline and reference.")


def _check_executable(row: dict, tests: list[dict]) -> None:
    problem = next((item for item in tests if item["outcome"] in {"error", "timeout", "skipped"}), None)
    if problem:
        row["failure_kind"] = "test_environment_error"
        raise ValueError(f"Could not execute {problem['node']} ({problem['outcome']}). See {problem['log']}.")


def test_instances(results: list[dict], *, require_measured: bool = False) -> dict[str, dict]:
    instances = {}
    for result in results:
        measured = result.get("instances")
        if measured is None and not require_measured:  # Older or scripted runners report one outcome per named node.
            measured = {result["node"]: result["outcome"]}
        if not measured and require_measured:
            raise ValueError(f"No measured pytest instances for {result['node']} ({result['outcome']}).")
        for name, outcome in (measured or {}).items():
            key = f"{test_file(result['node'], allow_module=True)}::{name}"
            if key in instances:
                raise ValueError(f"The test selection executes {key} more than once.")
            instances[key] = {"group": result["group"], "outcome": outcome}
    return instances
