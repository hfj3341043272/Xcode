"""Check a Review Skill against frozen development and validation evidence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .evaluation import ReviewCase, _load_manifest, _read_checkpoint, _runtime_signature, grade_review, review_artifact
from .review import read_review


_GROUPS = ("baseline", "evolved")
_PROFILE_FIELDS = (
    "runtime_version", "runtime_sha256", "model", "protocol", "endpoint_sha256", "max_tool_batches",
    "timeout_seconds", "max_tokens", "max_cost", "max_tool_calls", "fold_memory_mode", "thinking", "token_rates", "review_environment",
    "independent_verifier",
)


@dataclass(frozen=True)
class Comparison:
    case: ReviewCase
    baseline: dict
    evolved: dict
    baseline_report: dict
    evolved_report: dict


def _frozen_file(directory: Path, result: dict, name: str) -> tuple[Path, str]:
    path = directory / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != result.get("inputs_sha256", {}).get(name):
        raise ValueError(f"The frozen input {name} differs from the evaluation record.")
    return path, digest


def _load_stage(directory: Path, hashes: dict[str, str], signature: str) -> tuple[dict, list[Comparison]]:
    directory = directory.resolve()
    result = _read_checkpoint(directory)
    if result.get("runtime_sha256") != signature:
        raise ValueError("Evaluate the candidate with the current runtime before release.")
    if not result.get("model") or not result.get("protocol"):
        raise ValueError("The evaluation must record its model and protocol.")
    if not set(_GROUPS).issubset(result.get("review_groups", ())):
        raise ValueError("The evaluation must include both baseline and evolved Review groups.")
    path, manifest_sha = _frozen_file(directory, result, "manifest.json")
    manifest = _load_manifest(path)
    if not manifest.reviews:
        raise ValueError("The evaluation must include Review cases.")
    if manifest.split in {"validation", "holdout"} and result.get("selected_cases"):
        raise ValueError("Release requires the complete validation and holdout datasets. Run without --case.")
    for group in _GROUPS:
        _, digest = _frozen_file(directory, result, f"{group}-skill.md")
        if digest != hashes[group]:
            raise ValueError(f"The evaluated {group} Skill does not match the release.")

    repeats = result.get("repeat", 1)
    if not isinstance(repeats, int) or not 1 <= repeats <= len(result["cases"]):
        raise ValueError("Invalid number of evaluation repeats.")
    rows = {}
    for row in result["cases"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid evaluation case record.")
        if row.get("mode") == "review" and row.get("group") in _GROUPS:
            key = (row.get("id"), row["group"], row.get("attempt", 1))
            if key in rows:
                raise ValueError(f"The evaluation repeats {key[0]} in {key[1]}.")
            rows[key] = row
    if set(rows) != {(case.id, group, attempt) for case in manifest.reviews for group in _GROUPS
                     for attempt in range(1, repeats + 1)}:
        raise ValueError("The evaluation is missing a baseline or evolved Review case.")

    def load_review(case: ReviewCase, group: str, attempt: int) -> tuple[dict, dict]:
        row = rows[case.id, group, attempt]
        if row.get("status") != "complete":
            raise ValueError(f"Review {case.id} in {group} did not complete.")
        artifact = row.get("artifact")
        report = read_review(review_artifact(directory, artifact, row.get("review_sha256")))
        expected = {
            "run_id": artifact, "status": "complete", "base": case.base, "head": case.head,
            "repo": str(case.repo), "skill_sha256": hashes[group], "evaluation_split": manifest.split,
            **{key: result.get(key) for key in _PROFILE_FIELDS if key != "runtime_sha256"},
        }
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Review evidence for {case.id} in {group} differs from the frozen run.")
        score = grade_review(report, case.expected)
        if any(row.get(key) != score[key] for key in ("tp", "fp", "fn", "matches")):
            raise ValueError(f"Review scores for {case.id} in {group} differ from its report.")
        return report, score

    comparisons = []
    for case in manifest.reviews:
        for attempt in range(1, repeats + 1):
            baseline_report, baseline = load_review(case, "baseline", attempt)
            evolved_report, evolved = load_review(case, "evolved", attempt)
            for field in ("merge_base", "explore"):
                if baseline_report.get(field) != evolved_report.get(field):
                    raise ValueError(f"Review settings differ between Skill groups for {case.id}.")
            comparisons.append(Comparison(case, baseline, evolved, baseline_report, evolved_report))
    return {
        "evaluation": str(directory), "run_id": result.get("run_id"), "dataset": manifest.name,
        "manifest_sha256": manifest_sha, "split": manifest.split,
        "profile": {**{key: result.get(key) for key in _PROFILE_FIELDS}, "repeat": repeats},
    }, comparisons


def _hits(score: dict) -> set[int]:
    return {record["expected_index"] for record in score["matches"]}


def _check_regressions(stage: str, comparisons: list[Comparison]) -> dict:
    for comparison in comparisons:
        if lost := _hits(comparison.baseline) - _hits(comparison.evolved):
            raise ValueError(f"{stage} case {comparison.case.id} lost baseline findings {sorted(lost)}.")
        if not comparison.case.expected and comparison.evolved["fp"] > comparison.baseline["fp"]:
            raise ValueError(f"{stage} clean case {comparison.case.id} gained an unmatched finding.")
    counts = {
        group: {metric: sum(getattr(case, group)[metric] for case in comparisons) for metric in ("tp", "fp", "fn")}
        for group in _GROUPS
    }
    old, new = counts["baseline"], counts["evolved"]
    old_total, new_total = old["tp"] + old["fp"], new["tp"] + new["fp"]
    if old["tp"] * new_total > new["tp"] * old_total or (not old_total and not new["tp"] and new["fp"]):
        raise ValueError(f"{stage} Review precision regressed.")
    return counts


def _at_anchor(anchor: dict, path: str, side: str, start: int, end: int) -> bool:
    return (path == anchor["path"] and side == anchor["side"]
            and start <= anchor["end_line"] and anchor["start_line"] <= end)


def _target_improved(feedback: dict, comparisons: list[Comparison]) -> bool:
    kind = feedback["type"]
    if kind not in {"missed_defect", "false_positive"}:
        return any(case.evolved["tp"] > case.baseline["tp"] or case.evolved["fp"] < case.baseline["fp"]
                   for case in comparisons)
    anchor, source = feedback["anchor"], feedback["source"]
    for comparison in comparisons:
        if (comparison.case.head != source["head"]
                or comparison.baseline_report.get("merge_base") != (source.get("merge_base") or source["base"])):
            continue
        if kind == "missed_defect":
            targets = {index for index, item in enumerate(comparison.case.expected)
                       if _at_anchor(anchor, item.path, item.side, item.start_line, item.end_line)}
            if targets & (_hits(comparison.evolved) - _hits(comparison.baseline)):
                return True
        else:
            def unmatched_at_anchor(report: dict, score: dict) -> int:
                unmatched = {item["finding"] for item in score["unmatched_findings"]}
                return sum(item["id"] in unmatched
                           and _at_anchor(anchor, item["path"], item["side"], item["line"], item["line"])
                           for item in report["findings"])

            if (comparison.evolved["fp"] < comparison.baseline["fp"]
                    and unmatched_at_anchor(comparison.evolved_report, comparison.evolved)
                    < unmatched_at_anchor(comparison.baseline_report, comparison.baseline)):
                return True
    return False


def assess_skill_release(development: Path, validation: Path, metadata: dict, feedback: dict, *,
                         holdout: Path | None = None) -> dict:
    hashes = {"baseline": metadata["base_sha256"], "evolved": metadata["candidate_sha256"]}
    signature = _runtime_signature()
    try:
        source = feedback["source"]
        if source["run_id"] != metadata["source_review"] or source["skill_sha256"] != hashes["baseline"]:
            raise ValueError("The feedback source differs from the candidate's base Review.")
        if not source["head"]:
            raise ValueError("The feedback must record its source Review commit.")
        dev, development_rows = _load_stage(development, hashes, signature)
        validation_stage, validation_rows = _load_stage(validation, hashes, signature)
        if dev["split"] not in {None, "development"} or validation_stage["split"] not in {None, "validation"}:
            raise ValueError("Use each labelled dataset in its declared development or validation role.")
        if dev["profile"] != validation_stage["profile"]:
            raise ValueError("Development and validation must use the same model and runtime settings.")
        learned_heads = {comparison.case.head for comparison in development_rows}
        learned_heads.add(source["head"])
        if learned_heads.intersection(comparison.case.head for comparison in validation_rows):
            raise ValueError("Independent validation overlaps a development or feedback commit.")
        if not (any(item.case.expected for item in validation_rows)
                and any(not item.case.expected for item in validation_rows)):
            raise ValueError("Independent validation needs a labelled defect and a clean case.")
        dev["scores"] = _check_regressions("Development", development_rows)
        validation_stage["scores"] = _check_regressions("Validation", validation_rows)
        if not _target_improved(feedback, development_rows):
            raise ValueError("The development evaluation did not improve the targeted feedback.")
        if validation_stage["split"] == "validation" and holdout is None:
            raise ValueError("Skill release requires a distinct final --holdout evaluation.")
        final = None
        if holdout is not None:
            final, held_rows = _load_stage(holdout, hashes, signature)
            if final["split"] != "holdout" or final["profile"] != dev["profile"]:
                raise ValueError("The final holdout must use its declared split and the same settings.")
            checked_heads = learned_heads | {item.case.head for item in validation_rows}
            if checked_heads.intersection(item.case.head for item in held_rows):
                raise ValueError("The holdout overlaps a development, feedback or validation commit.")
            if not (any(item.case.expected for item in held_rows) and any(not item.case.expected for item in held_rows)):
                raise ValueError("The holdout needs at least one labelled defect and one clean case.")
            final["scores"] = _check_regressions("Holdout", held_rows)
    except (KeyError, TypeError) as exc:
        raise ValueError("The evaluation or feedback record is missing required release evidence.") from exc
    return {
        "version": 1, "status": "eligible", "base_sha256": hashes["baseline"], "candidate_sha256": hashes["evolved"],
        "feedback_sha256": metadata["feedback_sha256"], "development": dev, "validation": validation_stage,
        "holdout": final,
    }
