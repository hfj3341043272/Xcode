from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from .demo import build_demo
from .evaluation import REVIEW_GROUPS, evaluate, resume_evaluation, validate_manifest
from .feedback import evolve_feedback, propose, publish
from .fix import TestPlan, fix, fix_from_review
from .review import DEFAULT_SKILL, review
from .runtime import Model
from .sandbox import PytestRunner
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
    parser.add_argument("--timeout", type=_positive, default=180, help="Model task timeout in seconds")
    parser.add_argument("--max-tokens", type=_positive, help="Stop before another model call at this cumulative token budget")
    parser.add_argument("--max-cost", type=float, help="Stop at this estimated USD budget with token rates configured")
    parser.add_argument("--fold-memory-mode", choices=("single_json", "three_parallel"), default="single_json")
    parser.add_argument("--thinking", action="store_true", help="Request native thinking for a supported model")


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


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m repo_agent", description="Review and repair local Git repositories.")
    commands = parser.add_subparsers(dest="command", required=True)
    review_parser = commands.add_parser("review", help="Review the changes introduced by a commit or branch")
    _model(review_parser)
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
    fix_parser.add_argument("--fail-to-pass", action="append", required=True, metavar="PYTEST_NODE")
    fix_parser.add_argument("--pass-to-pass", action="append", required=True, metavar="PYTEST_NODE")
    fix_parser.add_argument("--test-patch", type=Path, help="Caller-supplied tests applied only in verification copies")

    feedback = commands.add_parser("feedback", help="Record a candidate checklist rule from maintainer feedback")
    _output(feedback)
    feedback.add_argument("--review", type=Path, required=True)
    feedback.add_argument("--finding")
    feedback.add_argument("--note", required=True)
    feedback.add_argument("--rule", help="Supply the final rule manually instead of extracting and merging it")
    feedback.add_argument("--model")
    feedback.add_argument("--api-protocol", choices=("openai", "anthropic"))
    feedback.add_argument("--timeout", type=_positive, default=120)
    publisher = commands.add_parser("publish", help="Publish an approved candidate against its original checklist hash")
    publisher.add_argument("--candidate", type=Path, required=True)
    publisher.add_argument("--skill", type=Path, required=True)

    benchmark = commands.add_parser("eval", help="Run a pinned case manifest and compute review and fix metrics")
    _model(benchmark)
    _testing(benchmark)
    benchmark.add_argument("--cases", type=Path, required=True)
    benchmark.add_argument("--case", dest="case_ids", action="append", default=[], help="Run only the given case ID (repeatable)")
    benchmark.add_argument("--review-group", choices=REVIEW_GROUPS, action="append",
                           help="Run only this Review group (repeatable)")
    benchmark.add_argument("--validate-only", action="store_true", help="Check review anchors and test cases without a model")
    benchmark.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    benchmark.add_argument("--evolved-skill", type=Path)

    resume = commands.add_parser("resume", help="Continue an evaluation with its frozen inputs")
    resume.add_argument("run", type=Path)
    _output(resume)

    demo = commands.add_parser("demo", help="Prepare a repeatable local Git example with review and fix cases")
    _output(demo)
    return parser.parse_args()


async def _run(args: argparse.Namespace) -> int:
    if args.command == "resume":
        out, report = await resume_evaluation(args.run, output=args.output, progress=_eval_progress)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print(f"eval: {report['status']}\n{out}")
        return 0 if report["status"] == "complete" else 1
    runner = None
    if args.command in {"fix", "eval"} and (args.local_tests or args.image):
        runner = PytestRunner(local=args.local_tests, image=args.image, timeout=args.test_timeout)
    if args.command == "eval" and args.validate_only:
        out, report = await validate_manifest(args.cases, output=args.output, runner=runner, progress=_eval_progress,
                                              case_ids=tuple(args.case_ids))
        print(f"eval validation: {report['valid']}/{report['total']} valid\n{out}")
        return 0 if report["status"] == "complete" else 1
    model = Model.configured(name=args.model, protocol=args.api_protocol, max_turns=args.max_turns, timeout=args.timeout,
                             max_tokens=args.max_tokens, max_cost=args.max_cost, fold_memory_mode=args.fold_memory_mode,
                             thinking=args.thinking)
    if args.command == "review":
        out, report = await review(
            Repository(args.repo), args.base, args.head, focus=args.focus, skill=None if args.no_skill else args.skill,
            model=model, output=args.output, explore=not args.no_explore,
        )
    elif args.command == "fix":
        assert runner is not None
        if args.review:
            if not args.finding or args.repo or args.commit:
                raise ValueError("With --review, give --finding. The report supplies the repository and commit.")
            repo, commit, issue, source = fix_from_review(args.review, args.finding)
        else:
            if args.finding:
                raise ValueError("--finding requires --review.")
            repo, commit, issue, source = Repository(args.repo or Path.cwd()), args.commit or "HEAD", args.issue, None
        out, report = await fix(
            repo, commit, issue=issue, plan=TestPlan(tuple(args.fail_to_pass), tuple(args.pass_to_pass)),
            runner=runner,
            model=model, output=args.output, source=source,
            test_patch=args.test_patch.read_bytes() if args.test_patch else b"",
        )
    else:
        out, report = await evaluate(args.cases, model=model, output=args.output, runner=runner,
                                     baseline_skill=args.skill, evolved_skill=args.evolved_skill, progress=_eval_progress,
                                     case_ids=tuple(args.case_ids),
                                     review_groups=tuple(args.review_group) if args.review_group else None)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"{args.command}: {report['status']}\n{out}")
    return 0 if report["status"] == "complete" else 1


def main() -> int:
    args = _arguments()
    try:
        if args.command == "demo":
            print(build_demo(args.output))
        elif args.command == "feedback":
            if args.rule is not None:
                print(propose(args.review, args.finding, args.note, args.rule, args.output))
            else:
                model = Model.configured(name=args.model, protocol=args.api_protocol, max_turns=2, timeout=args.timeout)
                out, report = asyncio.run(evolve_feedback(args.review, args.finding, args.note, model, args.output))
                print(out)
                reason = f" ({report['reason']})" if report.get("reason") else ""
                print(f"feedback: {report['status']}{reason}", file=sys.stderr)
                return 1 if report["status"] in {"failed", "provider_error"} else 0
        elif args.command == "publish":
            print(f"Published {args.skill}: {publish(args.candidate, args.skill)}")
        else:
            return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    except (ValueError, RepositoryError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
