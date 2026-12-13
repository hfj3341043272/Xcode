"""Optional comparisons, instrumentation, and generated-test experiments."""
from __future__ import annotations

from pathlib import Path

from .runtime import Run


REVIEW_GROUPS = ("no_skill", "baseline", "evolved")


def review_diagnostics(report: dict) -> dict:
    return {
        "verification": [item["status"] for item in report.get("finding_verification", [])],
        "finding_verdicts": {item["finding"]: item["status"] for item in report.get("finding_verification", [])},
        "rules_loaded": [item["id"] for item in report.get("skill_rules", [])],
        "rule_loads": {item["id"]: {key: item[key] for key in ("loaded_at", "estimated_prompt_tokens")}
                       for item in report.get("skill_rules", [])},
        "finding_rules": {item["id"]: item.get("rule_ids", []) for item in report["findings"]},
        "unconfirmed_finding_rules": {item["id"]: item.get("rule_ids", [])
                                      for item in report.get("unconfirmed_findings", [])},
    }


def review_metrics(reviews: list[dict]) -> dict:
    decisions = {status: sum(row.get("verification", []).count(status) for row in reviews)
                 for status in ("confirmed", "rejected", "insufficient_evidence", "duplicate", "anchored")}
    judged = sum(count for status, count in decisions.items() if status != "anchored")
    return {
        "rule_usage": _rule_summary(reviews), "independent_verification": decisions,
        "evidence_confirmation_rate": decisions["confirmed"] / judged if judged else None,
        "duplicate_rate": decisions["duplicate"] / judged if judged else None,
    }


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
        submitted = counts["matched"] + counts["unmatched"]
        counts["precision_when_cited"] = counts["matched"] / submitted if submitted else None
    return usage


def automatic_metrics(fixes: list[dict]) -> dict:
    prepared = [row for row in fixes if row.get("preparation_status")]
    return {
        "attempted": len(prepared), "ready": sum(row["preparation_status"] == "ready" for row in prepared),
        "existing": sum(row.get("test_source") == "existing" for row in prepared),
        "generated": sum(row.get("test_source") == "generated" for row in prepared),
        "needs_confirmation": sum(row["preparation_status"] == "needs_confirmation" for row in prepared),
    }


def compare_evaluations(baseline: Path, candidate: Path, output: Path) -> Path:
    from .evaluation import _read_checkpoint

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
