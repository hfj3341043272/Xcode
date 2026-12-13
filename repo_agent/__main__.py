from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
import json
from pathlib import Path
import sys

from agents.agent import RequestBudget
from agents.skill_evolution import RULE_CATEGORIES, checklist_rules

from .demo import build_demo
from .evaluation import REVIEW_GROUPS, compare_evaluations, evaluate, resume_evaluation, validate_manifest
from .feedback import FEEDBACK_TYPES, FeedbackAnchor, evolve_feedback, feedback_from_evaluation, propose, publish, rollback
from .fix import TestPlan, fix, fix_from_review
from .review import DEFAULT_SKILL, read_review, review
from .review_judge import judge_directory
from .runtime import Model
from .sandbox import PytestRunner
from .test_preparation import prepare_tests
from .workspace import Repository, RepositoryError


def _positive(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Enter a positive integer.") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return result


def _output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, default=Path(".task_outputs/repo-agent"))


def _model(parser: argparse.ArgumentParser) -> None:
    _output(parser)
    parser.add_argument("--model")
    parser.add_argument("--api-protocol", choices=("openai", "anthropic"))
    parser.add_argument("--max-turns", type=_positive, default=18)
    parser.add_argument("--max-tools", type=_positive, help="Limit executed tools per task")
    parser.add_argument("--timeout", type=_positive, default=180, help="Model task timeout in seconds")
    parser.add_argument("--max-tokens", type=_positive, help="Stop before another model call at this cumulative token budget")
    parser.add_argument("--max-cost", type=float, help="Stop at this estimated USD budget with token rates configured")
    parser.add_argument("--fold-memory-mode", choices=("single_json", "three_parallel"), default="single_json")
    parser.add_argument("--thinking", action="store_true", help="Request native thinking for a supported model")
    parser.add_argument("--record-snapshots", action="store_true", help="Save redacted model requests and responses locally")


def _testing(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    executor = parser.add_mutually_exclusive_group(required=required)
    executor.add_argument("--image", help="Prebuilt local Docker image with Python and pytest")
    executor.add_argument("--local-tests", action="store_true", help="Use the current Python for trusted repositories")
    parser.add_argument("--test-timeout", type=_positive, default=90)


def _eval_progress(row: dict) -> None:
    name = row["id"]
    if group := row.get("group"):
        name = f"{name} / {group}"
    print(f"{name}: {row['status']}", file=sys.stderr, flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m repo_agent", description="Review and repair local Git repositories.",
        epilog="Run without a command to open the interactive terminal menu.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    review_parser = commands.add_parser("review", help="Review the changes introduced by a commit or branch")
    _model(review_parser)
    review_parser.add_argument("--review-image", "--image", help="Local Docker image for base/head Python behavior checks")
    review_parser.add_argument("--verify-findings", action=argparse.BooleanOptionalAction, default=True,
                               help="Independently check candidate findings with one bounded model request")
    review_parser.add_argument("--repo", type=Path, default=Path.cwd())
    review_parser.add_argument("--base", required=True)
    review_parser.add_argument("--head", default="HEAD")
    review_parser.add_argument("--focus", default="")
    review_parser.add_argument("--no-explore", action="store_true", help="Use the main review loop alone")
    skill = review_parser.add_mutually_exclusive_group()
    skill.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    skill.add_argument("--no-skill", action="store_true")

    fix_parser = commands.add_parser("fix", help="Repair an issue or a finding and independently verify the patch")
    _model(fix_parser)
    _testing(fix_parser, required=True)
    target = fix_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--issue")
    target.add_argument("--review", type=Path)
    fix_parser.add_argument("--repo", type=Path)
    fix_parser.add_argument("--commit")
    fix_parser.add_argument("--finding")
    fix_parser.add_argument("--fail-to-pass", action="append", metavar="PYTEST_NODE")
    fix_parser.add_argument("--pass-to-pass", action="append", metavar="PYTEST_TARGET")
    fix_parser.add_argument("--auto-tests", action="store_true", help="Discover and freeze verified acceptance tests in Docker")
    fix_parser.add_argument("--base", help="Known-good revision for automatic test preparation")
    fix_parser.add_argument("--expected-behavior", help="Developer-confirmed contract for an issue without a known good revision")
    fix_parser.add_argument("--test-patch", type=Path, help="Caller-supplied tests applied only in verification copies")

    feedback = commands.add_parser("feedback", help="Record a candidate checklist rule from maintainer feedback")
    _output(feedback)
    source_review = feedback.add_mutually_exclusive_group(required=True)
    source_review.add_argument("--review", type=Path)
    source_review.add_argument("--evaluation", type=Path, help="Use a completed Review from an evaluation directory")
    feedback.add_argument("--case", help="Case ID in the source evaluation")
    feedback.add_argument("--group", choices=("baseline", "evolved"))
    feedback.add_argument("--expected-index", type=int, help="Zero-based missed finding index from the evaluation")
    feedback.add_argument("--attempt", type=_positive, default=1, help="Evaluation repeat to use as feedback")
    feedback.add_argument("--finding")
    feedback.add_argument("--type", dest="feedback_type", choices=FEEDBACK_TYPES, default="reusable_guidance")
    feedback.add_argument("--path", help="Repository-relative path for the feedback evidence")
    feedback.add_argument("--line", type=_positive, help="First changed line in the evidence")
    feedback.add_argument("--end-line", type=_positive)
    feedback.add_argument("--side", choices=("old", "new"))
    feedback.add_argument("--note", required=True)
    feedback.add_argument("--expected-behavior")
    feedback.add_argument("--observed-behavior")
    feedback.add_argument("--rule", help="Supply the final rule manually instead of extracting and merging it")
    change = feedback.add_mutually_exclusive_group()
    change.add_argument("--refine", metavar="RULE_ID", help="Replace a specific rule with --rule")
    change.add_argument("--merge", action="append", metavar="RULE_ID", help="Merge rules, retaining the first ID")
    change.add_argument("--retire", metavar="RULE_ID", help="Draft removal of a specific rule")
    change.add_argument("--discard", action="store_true", help="Record the feedback without a candidate")
    feedback.add_argument("--category", choices=tuple(RULE_CATEGORIES), default="other")
    feedback.add_argument("--model")
    feedback.add_argument("--api-protocol", choices=("openai", "anthropic"))
    feedback.add_argument("--timeout", type=_positive, default=120)
    inventory = commands.add_parser("skill-rules", help="List checklist entries and their rule IDs")
    inventory.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    publisher = commands.add_parser("publish", help="Check paired evaluation evidence and publish an approved Skill")
    publisher.add_argument("--candidate", type=Path, required=True)
    publisher.add_argument("--skill", type=Path, required=True)
    publisher.add_argument("--development", type=Path, required=True, help="Development evaluation run directory")
    publisher.add_argument("--validation", type=Path, required=True, help="Independent validation run directory")
    publisher.add_argument("--holdout", type=Path, help="Final independent holdout run directory")
    publisher.add_argument("--check", action="store_true", help="Check release eligibility without changing the active Skill")
    rollback_parser = commands.add_parser("rollback-skill", help="Restore a backed-up Review Skill version")
    rollback_parser.add_argument("--skill", type=Path, required=True)
    rollback_parser.add_argument("--to", required=True, metavar="HASH")

    benchmark = commands.add_parser("eval", help="Run a pinned case manifest and compute review and fix metrics")
    benchmark.add_argument("--review-image", help="Local Docker image for Review behavior checks")
    _model(benchmark)
    _testing(benchmark)
    benchmark.add_argument("--cases", type=Path, required=True)
    benchmark.add_argument("--case", dest="case_ids", action="append", default=[], help="Run only the given case ID (repeatable)")
    benchmark.add_argument("--validate-only", action="store_true", help="Verify Git pins and reproducible tests without a model")
    benchmark.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    benchmark.add_argument("--total-tokens", type=_positive, help="Stop new model calls at this metered token total")
    benchmark.add_argument("--total-requests", type=_positive, help="Maximum model requests across all cases and groups")
    experiments = benchmark.add_argument_group("Advanced experiments")
    experiments.add_argument("--review-group", choices=REVIEW_GROUPS, action="append",
                             help="Select a Review group (default: one baseline run)")
    experiments.add_argument("--evolved-skill", type=Path)
    experiments.add_argument("--verify-findings", action="store_true", help="Use the optional Review verifier")
    experiments.add_argument("--repeat", type=_positive, default=1, help="Repeat each selected case and group")
    experiments.add_argument("--auto-tests", action="store_true", help="Prepare acceptance tests in legacy experiments")

    resume = commands.add_parser("resume", help="Continue an evaluation with its frozen inputs")
    resume.add_argument("run", type=Path)
    _output(resume)
    compare = commands.add_parser("compare-evals", help="Compare frozen evaluations with matching model settings and inputs")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    _output(compare)

    judge = commands.add_parser("judge", help="Independently score findings in a saved evaluation or historical comparison")
    _output(judge)
    judge.add_argument("run", type=Path)
    judge.add_argument("--prepare-only", action="store_true", help="Rebuild Gold scores and collect evidence offline")
    judge.add_argument("--semantic-gold", action="store_true", help="Compare saved findings to Gold after blind judging, sharing the request budget")
    judge.add_argument("--model", help="Separate judge model")
    judge.add_argument("--api-protocol", choices=("openai", "anthropic"))
    judge.add_argument("--max-requests", type=_positive, default=20)
    judge.add_argument("--max-tokens", type=_positive, default=60_000)
    judge.add_argument("--timeout", type=_positive, default=60)

    demo = commands.add_parser("demo", help="Prepare a repeatable local Git example with review and fix cases")
    _output(demo)
    return parser


async def _run(
    args: argparse.Namespace, *, progress: Callable[[dict], None] | None = None,
) -> tuple[Path, dict]:
    if args.command == "resume":
        return await resume_evaluation(args.run, output=args.output, progress=progress)
    runner = None
    if args.command in {"fix", "eval"} and (args.local_tests or args.image):
        runner = PytestRunner(local=args.local_tests, image=args.image, timeout=args.test_timeout)
    review_image = getattr(args, "review_image", None)
    probe_runner = PytestRunner(local=False, image=review_image, timeout=15) if review_image else None
    if args.command == "eval" and args.validate_only:
        return await validate_manifest(args.cases, output=args.output, runner=runner, progress=progress,
                                       case_ids=tuple(args.case_ids), probe_runner=probe_runner)
    model = Model.configured(name=args.model, protocol=args.api_protocol, max_turns=args.max_turns, timeout=args.timeout,
                             max_tokens=args.max_tokens, max_cost=args.max_cost, fold_memory_mode=args.fold_memory_mode,
                             thinking=args.thinking, max_tools=args.max_tools, record_snapshots=args.record_snapshots)
    if args.command == "review":
        return await review(
            Repository(args.repo), args.base, args.head, focus=args.focus, skill=None if args.no_skill else args.skill,
            model=model, output=args.output, explore=not args.no_explore, probe_runner=probe_runner,
            verify_findings=args.verify_findings,
        )
    if args.command == "fix":
        assert runner is not None
        if args.review:
            if not args.finding or args.repo or args.commit:
                raise ValueError("With --review, give --finding. The report supplies the repository and commit.")
            repo, commit, issue, source = fix_from_review(args.review, args.finding)
        else:
            if args.finding:
                raise ValueError("--finding requires --review.")
            repo, commit, issue, source = Repository(args.repo or Path.cwd()), args.commit or "HEAD", args.issue, None
        if args.auto_tests:
            if args.fail_to_pass or args.pass_to_pass or args.test_patch:
                raise ValueError("Use either --auto-tests or manually supplied acceptance tests.")
            base = args.base
            if base is None and args.review:
                review_report = read_review(args.review)
                base = review_report.get("merge_base") or review_report.get("base")
            preparation, report, plan, test_patch = await prepare_tests(
                repo, base, commit, issue=issue, runner=runner, model=model, output=args.output, source=source,
                expected_behavior=args.expected_behavior,
            )
            if plan is None:
                return preparation, report
            source = {**(source or {}), "test_preparation": str(preparation / "test-plan.json")}
        else:
            plan = TestPlan(tuple(args.fail_to_pass or ()), tuple(args.pass_to_pass or ()))
            test_patch = args.test_patch.read_bytes() if args.test_patch else b""
        return await fix(
            repo, commit, issue=issue, plan=plan,
            runner=runner,
            model=model, output=args.output, source=source,
            test_patch=test_patch,
        )
    return await evaluate(args.cases, model=model, output=args.output, runner=runner,
                          baseline_skill=args.skill, evolved_skill=args.evolved_skill, progress=progress, probe_runner=probe_runner,
                          verify_findings=args.verify_findings,
                          repeat=args.repeat, total_tokens=args.total_tokens, total_requests=args.total_requests,
                          auto_tests=args.auto_tests,
                          case_ids=tuple(args.case_ids),
                          review_groups=tuple(args.review_group) if args.review_group else None)


def _print_task_result(args: argparse.Namespace, output: Path, report: dict) -> int:
    if report.get("kind") == "test-preparation":
        print(f"{report['status']}: {report.get('reason') or ''}\n{output / 'test-plan.json'}")
        return 1
    if args.command == "eval" and args.validate_only:
        print(f"eval validation: {report['valid']}/{report['total']} valid\n{output}")
    else:
        command = "eval" if args.command == "resume" else args.command
        if command == "eval" and report.get("split") != "benchmark":
            print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        elif command == "eval":
            print(output / "summary.md")
        print(f"{command}: {report['status']}\n{output}")
    return 0 if report["status"] == "complete" else 1


def _feedback(args: argparse.Namespace) -> int:
    anchor = None
    if any(value is not None for value in (args.path, args.line, args.end_line, args.side)):
        if args.path is None or args.line is None:
            raise ValueError("Supply --path and --line together for feedback evidence.")
        anchor = FeedbackAnchor(args.path, args.line, args.end_line or args.line, args.side or "new")
    observed: dict = {field: getattr(args, field) for field in ("expected_behavior", "observed_behavior") if getattr(args, field)}
    if any(len(text) > 1_500 for text in observed.values()):
        raise ValueError("Limit each behavior description to 1,500 characters.")
    review_path = args.review
    if args.evaluation:
        if not args.case:
            raise ValueError("--evaluation requires the Review --case ID.")
        review_path, evaluated_anchor, provenance = feedback_from_evaluation(
            args.evaluation, args.case, args.group or "baseline", args.feedback_type, args.finding, args.expected_index,
            args.attempt,
        )
        if anchor is not None and evaluated_anchor is not None and anchor != evaluated_anchor:
            raise ValueError("The feedback location differs from the selected evaluation finding.")
        anchor = evaluated_anchor or anchor
        observed["evaluation"] = provenance
    elif args.case is not None or args.group is not None or args.expected_index is not None:
        raise ValueError("Use --evaluation with --case, --group, or --expected-index.")

    if args.refine and args.rule is None:
        raise ValueError("--refine requires replacement text in --rule.")
    if args.merge and (len(args.merge) < 2 or len(set(args.merge)) != len(args.merge) or args.rule is None):
        raise ValueError("Give at least two distinct --merge IDs and replacement text in --rule.")
    if args.discard and args.rule is not None:
        raise ValueError("--discard records feedback without writing a rule.")
    if args.rule is not None or args.retire or args.discard or args.feedback_type == "confirmed_finding":
        action = "merge" if args.merge else "refine" if args.refine else "retire" if args.retire else "discard" if args.discard else "add"
        target = args.merge[0] if args.merge else args.refine or args.retire
        print(propose(review_path, args.finding, args.note, args.rule, args.output,
                      feedback_type=args.feedback_type, anchor=anchor, observations=observed,
                      action=action, target=target, category=args.category,
                      merge_from=args.merge[1:] if args.merge else None))
        return 0
    model = Model.configured(name=args.model, protocol=args.api_protocol, max_turns=2, timeout=args.timeout)
    out, report = asyncio.run(evolve_feedback(review_path, args.finding, args.note, model, args.output,
                                              feedback_type=args.feedback_type, anchor=anchor, observations=observed))
    print(out)
    reason = f" ({report['reason']})" if report.get("reason") else ""
    print(f"feedback: {report['status']}{reason}", file=sys.stderr)
    return 1 if report["status"] in {"failed", "provider_error"} else 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .terminal import run_terminal

        return run_terminal(parser, lambda args, progress: asyncio.run(_run(args, progress=progress)))
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            print(build_demo(args.output))
        elif args.command == "feedback":
            return _feedback(args)
        elif args.command == "skill-rules":
            for rule in checklist_rules(args.skill.read_text(encoding="utf-8")):
                print(f"{rule['id']}  {rule['text']}")
        elif args.command == "publish":
            version = publish(args.candidate, args.skill, development=args.development, validation=args.validation,
                              check_only=args.check, holdout=args.holdout)
            action = "Eligible" if args.check else "Published"
            print(f"{action} {args.skill}: {version}")
        elif args.command == "rollback-skill":
            print(f"Restored {args.skill}: {rollback(args.skill, args.to)}")
        elif args.command == "compare-evals":
            print(compare_evaluations(args.baseline, args.candidate, args.output) / "comparison.json")
        elif args.command == "judge":
            judge = None
            if not args.prepare_only:
                if not args.model:
                    raise ValueError("Choose a judge model with --model, or use --prepare-only.")
                judge = Model.configured(name=args.model, protocol=args.api_protocol, max_turns=1, timeout=args.timeout,
                                         request_budget=RequestBudget(args.max_tokens, args.max_requests))
            directory, report = asyncio.run(judge_directory(args.run, args.output, model=judge, max_requests=args.max_requests,
                                                             semantic_gold=args.semantic_gold))
            print(directory / "summary.md")
            return 1 if report["status"] == "partial" else 0
        else:
            output, report = asyncio.run(_run(args, progress=_eval_progress))
            return _print_task_result(args, output, report)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RepositoryError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
