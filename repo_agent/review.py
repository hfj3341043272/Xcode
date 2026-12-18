from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, BeforeValidator, model_validator
from pydantic.json_schema import SkipJsonSchema

from agents.permissions import protected_path
from agents.model_adapter import SideQuery
from agents.skill_evolution import USAGE_LOG, record_skill_event
from agents.skills import load_skill_file, route_review_skill
from agents.storage import atomic_write_text
from agents.tool_registry import INLINE_TOOL_RESULT_BYTES, ToolContext, ToolResult, ToolSpec
from agents.tool_schemas import Positive, ReadFileArgs, ReviewDiffArgs, ToolArgs
from agents.tools import MAX_FILE_BYTES, file_registry, read_file

from .finding_verifier import verify
from .investigation import inspect_python, review_leads
from .observations import paired_outputs, selected_observation
from .runtime import Model, Run, model_failure, provider_error
from .sandbox import PytestRunner, test_file
from .workspace import Repository, RepositoryError, relative_path


DEFAULT_SKILL = Path(__file__).resolve().parents[1] / ".bear" / "skills" / "code_review" / "SKILL.md"
DIFF_CHARS = 10_000
PREVIEW_CONTEXT_LINES = 12
SUMMARY_CHARS = 1500
MAX_CITATION_REPAIRS = 3
MAX_COMPARISONS = 4
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_NUMBERED_CHANGE = re.compile(r"^([+-])(\d+) \|", re.MULTILINE)
ShortText = Annotated[str, Field(min_length=1, max_length=1500)]


async def _read_review_source(args: ReadFileArgs, context: ToolContext) -> ToolResult:
    if args.end_line is None:
        args = args.model_copy(update={"end_line": args.start_line + 79})
    return await read_file(args, context)


def _missing_vcs_version(root: Path) -> str | None:
    """Recognize a missing Hatch-generated module without executing repository build hooks."""
    try:
        import tomllib
    except ImportError:  # Older Python hosts can still run unmodified source probes.
        return None
    config = root / "pyproject.toml"
    try:
        if not config.is_file() or config.stat().st_size > 256 * 1024:
            return None
        hatch = tomllib.loads(config.read_text(encoding="utf-8"))["tool"]["hatch"]
        if hatch["version"]["source"] != "vcs":
            return None
        name = hatch["build"]["hooks"]["vcs"]["version-file"]
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return None
    if not isinstance(name, str) or not re.fullmatch(r"(?:[a-zA-Z_]\w*/)+_version\.py", name):
        return None
    target = root / name
    if (target.exists() or not (target.parent / "__init__.py").is_file()
            or target.resolve() != target or protected_path(name)):
        return None
    return name


def _prepare_probe_metadata(base: Path, head: Path) -> dict:
    # Only disposable, protected-file-filtered snapshots reach this function.
    name = _missing_vcs_version(base)
    if not name or _missing_vcs_version(head) != name:
        return {}
    version = "0.0.0+snapshot"
    for root in (base, head):
        with (root / name).open("x", encoding="utf-8") as file:
            file.write(f'__version__ = version = "{version}"\n')
    return {"generated_file": name, "synthetic_version": version,
            "limitation": "Both snapshots use the same placeholder. Do not infer version-dependent behavior."}


def _comparison_feedback(observations: dict) -> dict[str, str]:
    issues = {}
    import_failures = {}
    for side, result in observations.items():
        outcome = result["outcome"]
        output = result.get("output", "")
        if outcome == "timeout":
            issues[side] = "Probe timed out. Try one bounded input and avoid prompting after consuming stdin."
        elif result.get("shortened"):
            issues[side] = "The probe exceeded the output allowance. Print just the observable result."
        else:
            if outcome in {"error", "missing", "skipped"}:
                issues[side] = "The comparison could not run this check. Inspect the execution output and prerequisites."
            # Pytest prefixes exception lines with 'E' during collection.
            failure = re.search(r"(?m)^(?:E[ \t]+)?((?:ModuleNotFoundError|ImportError):[^\n]*)", output)
            if result.get("exit_code") and failure:
                import_failures[side] = failure.group(1).strip()
    if len(import_failures) == 2 and len(set(import_failures.values())) == 1:
        issues.update(dict.fromkeys(import_failures, "Both revisions hit the same import failure. Check dependencies or "
                                    "generated build metadata. Avoid tests with the same import. Use an independent "
                                    "entry point or inspect the relevant source."))
    if all(observations.get(side, {}).get("outcome") == "completed"
           and observations[side].get("exit_code") for side in ("base", "head")):
        for side in ("base", "head"):
            issues.setdefault(side, "Both probe processes failed. Catch exceptions per input and print "
                                    "the type and message. Isolate setup failures before comparing behavior.")
    return issues


class BehaviorEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    trigger: ShortText
    old_behavior: ShortText
    new_behavior: ShortText


def _parse_line(value: object) -> object:
    # Some providers serialize integer tool arguments as decimal strings.
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,8}", value):
        return int(value)
    return value


ReviewLine = Annotated[Positive, BeforeValidator(_parse_line)]


class SourceReference(ToolArgs):
    path: ShortText
    line: ReviewLine
    side: Literal["old", "new"] = "new"


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    path: ShortText
    line: ReviewLine
    side: Literal["old", "new"] = "new"
    severity: Literal["high", "medium", "low"]
    title: ShortText
    evidence: ShortText = Field(description=(
        "A concrete supported caller or input, what the old and new code do with it, and the changed line causing the difference."
    ))
    behavior: BehaviorEvidence | None = Field(None, description="The same input or caller and its old and new outcomes.")
    behavior_check: str | None = Field(None, pattern=r"^B[0-9]{3}$",
                                      description="ID returned by compare_behavior if that check supports this finding.")
    behavior_input: str | None = Field(None, min_length=1, max_length=160, description=(
        "For labeled probes copy the exact changed_rows input. Use behavior.trigger for the actual "
        "argument, and copy old_behavior and new_behavior verbatim from that row if providing behavior."
    ))
    related_source: list[SourceReference] = Field(default_factory=list, max_length=5,
                                                  description="Relevant sources read while investigating this finding.")
    suggestion: ShortText | None = None
    rule_ids: list[ShortText] = Field(default_factory=list, max_length=8)
    impact: ShortText


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    findings: list[Finding] = Field(max_length=30)
    summary: str = Field(min_length=1, description="Summarize the result in one short sentence.")


class _UnruledFinding(Finding):
    # Keep runtime checks even when no Skill rule can be cited.
    rule_ids: SkipJsonSchema[list[ShortText]] = Field(default_factory=list, max_length=8)


class _UnruledSubmission(Submission):
    findings: list[_UnruledFinding] = Field(max_length=30)


class CompareBehaviorArgs(ToolArgs):
    title: str | None = Field(None, max_length=160, description="Optional short label for this comparison.")
    source: str | None = Field(None, min_length=1, max_length=4000, description=(
        "A self-contained Python probe. Import the local project, try a bounded set of deterministic inputs, "
        "and print short labeled results or exception types, one per input. Keep output under 3000 characters."
    ))
    test_node: str | None = Field(None, description="An existing pytest node ID to run on both revisions.")

    @model_validator(mode="after")
    def check_input(self) -> CompareBehaviorArgs:
        if bool(self.source) == bool(self.test_node):
            raise ValueError("Provide one Python example or one pytest node ID.")
        if self.test_node:
            try:
                path = test_file(self.test_node)
            except RepositoryError as exc:
                raise ValueError(str(exc)) from exc
            if protected_path(path):
                raise ValueError("The test path is protected.")
        return self


def read_review(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "repository-review" or data.get("version") != 1:
        raise ValueError("Select a review.json generated by repo_agent review.")
    return data


def changed_line_ranges(diff: str, side: Literal["old", "new"]) -> Iterator[range]:
    start_index = 0 if side == "old" else 2
    for hunk in _HUNK.finditer(diff):
        start = int(hunk[start_index + 1])
        count = int(hunk[start_index + 2] or 1)
        if count:
            yield range(start, start + count)


def number_diff(diff: str) -> str:
    """Include the exact old and new anchor on each changed line of a unified diff."""
    old_line = new_line = None
    output = []
    for line in diff.split("\n"):
        if hunk := _HUNK.match(line):
            old_line, new_line = int(hunk[1]), int(hunk[3])
        elif old_line is not None and new_line is not None:
            if line.startswith("-"):
                line = f"-{old_line} |{line[1:]}"
                old_line += 1
            elif line.startswith("+"):
                line = f"+{new_line} |{line[1:]}"
                new_line += 1
            elif line.startswith(" "):
                old_line += 1
                new_line += 1
        output.append(line)
    return "\n".join(output)


def _file_kind(path: str) -> str:
    file = PurePosixPath(path.lower())
    if file.suffix in {".md", ".rst", ".txt", ".adoc"} or "docs" in file.parts[:-1]:
        return "documentation"
    if any(part in {"test", "tests", "spec", "specs"} for part in file.parts[:-1]) or file.name.startswith("test_"):
        return "test"
    if file.suffix in {".lock", ".map"} or file.name.endswith(".min.js") or any(
        part in {"dist", "generated", "vendor"} for part in file.parts[:-1]
    ):
        return "generated"
    if file.suffix in {".yaml", ".yml", ".toml", ".ini", ".cfg", ".json"}:
        return "configuration"
    return "implementation"


def _review_priority(path: str) -> int:
    return ("implementation", "configuration", "test", "documentation", "generated").index(_file_kind(path))


def _inline_page(start: int, end: int, payload: Callable[[int], dict]) -> tuple[int, str]:
    # Bound the serialized result, including JSON escaping and UTF-8, before advancing coverage.
    while True:
        text = json.dumps(payload(end), ensure_ascii=False)
        if len(text.encode("utf-8")) <= INLINE_TOOL_RESULT_BYTES:
            return end, text
        if end - start <= 1:
            raise ValueError("The result is too large to deliver as an inline page.")
        end = start + (end - start) // 2


class Review:
    def __init__(self, repo: Repository, base: str, head: str, probe_runner: PytestRunner | None = None, *,
                 verify_findings: bool = False):
        self.repo = repo
        self.base = base
        self.head = head
        self.verify_findings = verify_findings
        if probe_runner is not None and not probe_runner.image:
            raise ValueError("Review behavior checks require a Docker image.")
        self.probe_runner = probe_runner
        self.behavior_checks: dict[str, dict] = {}
        changed = repo.changes(base, head)
        self.changes = {change.path: change for change in changed if not any(
            protected_path(path) for path in (change.old_path, change.new_path) if path)}
        self.old_names = {change.old_path: change.path for change in self.changes.values() if change.status == "renamed"}
        self.paths = sorted(self.changes, key=_review_priority)
        self.excluded = len(changed) - len(self.changes)
        self.diff_progress: dict[tuple[str, int], int] = {}
        self.covered: set[str] = set()
        self.change_ranges: dict[str, dict] = {}
        self.diff_sources: dict[tuple[str, str], set[range]] = {}
        self.source_evidence: list[dict] = []
        self.verification: list[dict] = []
        self.unconfirmed: list[dict] = []
        self.loaded_rules: set[str] = set()
        self.rejections: list[str] = []
        self.latest_rejections: list[str] = []
        self.draft_findings: list[dict] = []
        self.incomplete_findings: list[dict] = []
        self.investigation_checks: list[str] = []
        self.submission: tuple[str, list[dict]] | None = None
        evidence_requirement = (
            " Each finding requires behavior with trigger, old_behavior and new_behavior, or a supporting behavior_check."
            if verify_findings else ""
        )
        self.tools = (
            ToolSpec("review_diff",
                     "Read the numbered old/new diff. Omit path to list changed files. "
                     "Raise context_lines for nearby source that explains the change. "
                     "Keep context_lines fixed while following next_offset. "
                     "Use path, source_line and side to inspect source, including unchanged files. "
                     "Set definition=true at a Python source_line for data_references (reads/writes/deletes); callers=true expands to caller and related class candidates.",
                     ReviewDiffArgs, self.get_diff),
            ToolSpec("submit_review",
                     "Submit the complete review in a separate batch after reading tool results. Copy exact line numbers from the numbered diff (plus is new, minus is old). "
                     "Use JSON integers for line numbers. Cite only fully displayed lines on the indicated side. "
                     "Submit an empty findings array if there is no verified regression." + evidence_requirement,
                     Submission, self.submit),
        )
        if probe_runner is not None:
            self.tools += (ToolSpec("compare_behavior",
                                   "Run the same small Python probe or existing pytest test in read-only base and head snapshots. "
                                   f"Use it to check a disputed runtime outcome. Up to {MAX_COMPARISONS} distinct examples per review, "
                                   "plus one recovery if a check could not run. Check remaining_comparisons before retrying.",
                                   CompareBehaviorArgs, self.compare_behavior),)

    def initial_diff(self) -> str:
        sections = []
        remaining = DIFF_CHARS
        for path in self.paths[:8]:
            contexts = (PREVIEW_CONTEXT_LINES, 3) if _review_priority(path) == 0 else (3,)
            for context_lines in contexts:
                diff = self._numbered_diff(path, context_lines)
                if diff and len(diff) + 1 <= remaining:
                    sections.append(diff)
                    remaining -= len(diff) + 1
                    self.diff_progress[path, context_lines] = len(diff)
                    self._mark_covered(path, diff)
                    break
        return "\n".join(sections)

    def _numbered_diff(self, path: str, context_lines: int) -> str:
        return number_diff(self._diff(path, context_lines))

    def _diff(self, path: str, context_lines: int) -> str:
        change = self.changes[path]
        rename = {"old_path": change.old_path} if change.status == "renamed" else {}
        return self.repo.diff(self.base, self.head, path, context=context_lines, **rename)

    def _mark_covered(self, path: str, diff: str) -> None:
        change = self.changes[path]
        for side, source_path in (("old", change.old_path), ("new", change.new_path)):
            if source_path is not None:
                self.diff_sources.setdefault((side, source_path), set()).update(changed_line_ranges(diff, side))
        if path in self.covered:
            return
        self.covered.add(path)
        ranges = {"+": [], "-": []}
        for match in _NUMBERED_CHANGE.finditer(diff):
            side, line = match[1], int(match[2])
            current = ranges[side]
            if current and current[-1][1] + 1 == line:
                current[-1][1] = line
            else:
                current.append([line, line])
        self.change_ranges[path] = {
            "old": ranges["-"][:100], "new": ranges["+"][:100],
            "ranges_limited": any(len(group) > 100 for group in ranges.values()),
        }

    async def get_diff(self, arguments: ReviewDiffArgs, context: ToolContext) -> ToolResult:
        offset = arguments.offset
        if arguments.path is None:
            def path_page(end: int) -> dict:
                paths = self.paths[offset:end]
                return {"paths": paths, "count": len(self.paths),
                        "changes": [{**asdict(self.changes[path]), "kind": _file_kind(path)} for path in paths],
                        "reviewed": [path for path in paths if path in self.covered],
                        "next_offset": end if end < len(self.paths) else None}

            _, text = _inline_page(offset, min(offset + 100, len(self.paths)), path_page)
            return ToolResult(text)
        try:
            path = relative_path(arguments.path)
        except RepositoryError as exc:
            return ToolResult(str(exc), ok=False)
        if arguments.source_line is not None:
            if protected_path(path):
                return ToolResult("The repository path is protected.", ok=False)
            change = self.changes.get(self.old_names.get(path, path))
            if change:
                path = change.old_path if arguments.side == "old" else change.new_path
                if path is None:
                    return ToolResult(f"This file does not exist on the {arguments.side} side.", ok=False)
            return self._source_window(path, arguments)
        path = self.old_names.get(path, path)
        if path not in self.paths:
            return ToolResult("Choose a changed file returned by review_diff.", ok=False)
        key = (path, arguments.context_lines)
        if offset > self.diff_progress.get(key, 0):
            return ToolResult(
                f"Use offset={self.diff_progress.get(key, 0)} with context_lines={arguments.context_lines}. "
                "Offset is a diff character cursor. To inspect a file line use source_line with offset=0.", ok=False)
        diff = self._numbered_diff(*key)

        def diff_page(end: int) -> dict:
            return {"path": path, "context_lines": arguments.context_lines, "diff": diff[offset:end],
                    "next_offset": end if end < len(diff) else None}

        end, text = _inline_page(offset, min(offset + DIFF_CHARS, len(diff)), diff_page)
        if end < len(diff):
            line_end = diff.rfind("\n", offset, end) + 1
            if line_end > offset:
                end = line_end
                text = json.dumps(diff_page(end), ensure_ascii=False)
        self.diff_progress[key] = max(end, self.diff_progress.get(key, 0))
        if end == len(diff):
            self._mark_covered(path, diff)
        return ToolResult(text, evidence={"kind": "diff_page", "path": path, "offset": offset, "end_offset": end,
                                          "context_lines": arguments.context_lines, "diff_complete": end == len(diff)})

    def _source_window(self, path: str, arguments: ReviewDiffArgs) -> ToolResult:
        commit = self.head if arguments.side == "new" else self.base
        line = arguments.source_line
        assert line is not None
        if arguments.definition or arguments.callers:
            try:
                symbol = inspect_python(self.repo, commit, path, line, references=arguments.callers)
            except (RepositoryError, SyntaxError, ValueError, RecursionError) as exc:
                return ToolResult(str(exc), ok=False)
            symbol["side"] = arguments.side
            evidence = {key: value for key, value in symbol.items() if key != "source"}
            return ToolResult(json.dumps(symbol, ensure_ascii=False), evidence={"kind": "python_definition", **evidence})
        try:
            lines = self.repo.source_lines(commit, path, max_bytes=MAX_FILE_BYTES)
        except RepositoryError as exc:
            return ToolResult(str(exc), ok=False)
        if line > len(lines):
            return ToolResult(f"Line {line} is outside {path} on the {arguments.side} side.", ok=False)
        start = max(1, line - arguments.context_lines)
        end = min(len(lines), line + arguments.context_lines)
        # Use the spare space from short lines instead of clipping every line to the mean.
        neighbors = [len(v) for n, v in enumerate(lines[start - 1:end], start) if n != line]
        width = 3000
        remaining = 3000
        for count, length in enumerate(sorted(neighbors)):
            width = remaining // (len(neighbors) - count)
            if length > width:
                break
            remaining -= length
        truncated = []
        source = []
        for number, value in enumerate(lines[start - 1:end], start):
            limit = 1000 if number == line else width
            suffix = " [line truncated]" if len(value) > limit else ""
            if suffix:
                truncated.append(number)
            source.append(f"{number:4} | {value[:limit]}{suffix}")
        # A source window provides evidence for a finding without counting as full diff coverage.
        page = {
            "path": path, "side": arguments.side, "start_line": start, "end_line": end,
        }
        return ToolResult(json.dumps({
            **page, "source": "\n".join(source),
        }, ensure_ascii=False), evidence={"kind": "source_window", **page,
                                          "shortened": bool(truncated), "truncated_lines": truncated})

    def evidence_pending(self) -> dict:
        unread = [path for path in self.paths if path not in self.covered]
        pending = {"unread_count": len(unread), "unread_files": unread[:8],
                   "rejected_findings": self.latest_rejections[:5]}
        if self.investigation_checks:
            pending["candidate_checks"] = self.investigation_checks
        return pending

    def observe(self, event: dict) -> None:
        if event.get("event") != "tool_evidence":
            return
        if event.get("kind") == "citation_repair":
            delivery = {key: event[key] for key in ("tool", "call_id", "delivery")}
            self.source_evidence.extend({**window, **delivery} for window in event["source_windows"])
        elif event.get("kind") in {"source_window", "python_definition", "search"}:
            self.source_evidence.append({key: value for key, value in event.items() if key != "event"})

    def _read_reference(self, reference: SourceReference) -> bool:
        if any(reference.line in span for span in self.diff_sources.get((reference.side, reference.path), ())):
            return True
        return any(
            event.get("side") == reference.side and event.get("path") == reference.path
            and event.get("start_line", 0) <= reference.line <= event.get("end_line", -1)
            and event.get("delivery") == "inline"
            and (not event.get("shortened") or
                 ("truncated_lines" in event and reference.line not in event["truncated_lines"]))
            for event in self.source_evidence
        )

    def _citation_repair(self, references: list[SourceReference], feedback: dict) -> ToolResult:
        excerpts = []
        windows = []
        text = json.dumps(feedback, ensure_ascii=False)
        for reference in references:
            result = self._source_window(reference.path, ReviewDiffArgs(
                path=reference.path, source_line=reference.line, side=reference.side, context_lines=1,
            ))
            if not result.ok or not result.evidence or result.evidence.get("shortened"):
                continue
            excerpt = json.loads(result.text)
            updated = json.dumps({**feedback, "source_excerpts": [*excerpts, excerpt]}, ensure_ascii=False)
            if len(updated.encode("utf-8", errors="replace")) > INLINE_TOOL_RESULT_BYTES:
                break
            excerpts.append(excerpt)
            windows.append(result.evidence)
            text = updated
        if windows:
            repaired_feedback = {
                **feedback,
                "message": (
                    "Missing cited lines have been attached in source_excerpts and recorded as read. "
                    "Verify them against your findings, fix any other rejected items, and re-submit directly "
                    "without re-reading those lines."
                ),
                "source_excerpts": excerpts,
            }
            candidate = json.dumps(repaired_feedback, ensure_ascii=False)
            if len(candidate.encode("utf-8", errors="replace")) <= INLINE_TOOL_RESULT_BYTES:
                text = candidate
        evidence = {"kind": "citation_repair", "source_windows": windows} if windows else None
        return ToolResult(text, ok=False, evidence=evidence)

    def _context_record(self) -> dict:
        pending = self.evidence_pending()
        callers = {
            (candidate["path"], item["side"], candidate["line"])
            for item in self.source_evidence for candidate in item.get("caller_candidates", [])
        }
        checked_callers = sum(self._read_reference(SourceReference(path=path, side=side, line=line))
                              for path, side, line in callers)
        delivered = [item for item in self.source_evidence if item.get("delivery") == "inline" and not item.get("shortened")]
        # Diff delivery is observable. Investigation quality cannot be inferred from it.
        investigated = bool(delivered or self.behavior_checks)
        return {**pending, "changed_files_covered": len(self.covered),
                "diff_coverage_complete": not pending["unread_count"],
                "additional_investigation_observed": investigated,
                "data_reference_candidates": sum(len(e.get("data_references", ())) for e in delivered),
                "symbols_inspected": len({(item["path"], item["side"], item["start_line"])
                                          for item in delivered if item["kind"] == "python_definition"}),
                "caller_candidates": len(callers), "callers_checked": checked_callers,
                "dependencies_checked": sorted({item["path"] for item in delivered if item.get("path")
                                                and self.old_names.get(item["path"], item["path"]) not in self.changes}),
                "evidence_available": self.source_evidence,
                "tests_checked": [record["test_node"] for record in self.behavior_checks.values() if record.get("test_node")],
                "missing_context": pending["rejected_findings"],
                "unresolved_questions": [item for item in self.verification if item["status"] == "insufficient_evidence"],
                "sufficient": self.submission is not None and (investigated or bool(self.verification)) and not any((
                    pending["unread_count"], pending["rejected_findings"],
                    any(item["status"] == "insufficient_evidence" for item in self.verification),
                ))}

    async def verify_submission(self, query: SideQuery) -> None:
        if self.submission is None or not self.submission[1]:
            return
        summary, findings = self.submission
        candidates = []
        pending = []
        diffs = {}
        for finding in findings:
            if not (finding.get("behavior") or finding.get("behavior_check")):
                pending.append({"finding": finding["id"], "status": "insufficient_evidence",
                                "reason": "The finding is missing a trigger and paired outcomes or a runnable comparison."})
                continue
            if len(candidates) >= 8:
                pending.append({"finding": finding["id"], "status": "insufficient_evidence",
                                "reason": "The finding verification batch limit was reached."})
                continue
            path = self.old_names.get(finding["path"], finding["path"])
            if path not in diffs:
                diffs[path] = self._numbered_diff(path, 3)
            diff = diffs[path]
            anchor = f"{'+' if finding['side'] == 'new' else '-'}{finding['line']} |"
            position = diff.find(anchor)
            excerpt = diff[max(0, position - 750):position + 950] if position >= 0 else diff[:1700]
            related = []
            for reference in finding.get("related_source", []):
                commit = self.base if reference["side"] == "old" else self.head
                try:
                    lines = self.repo.source_lines(commit, reference["path"], max_bytes=MAX_FILE_BYTES)
                except RepositoryError:
                    related.append({**reference, "source": None})
                    continue
                line = reference["line"]
                related.append({**reference, "source": "\n".join(lines[max(0, line - 3):line + 2])[:400]})
            check = self.behavior_checks.get(finding.get("behavior_check"))
            candidates.append({"finding": {**finding, "evidence": finding["evidence"][:800]},
                               "diff": excerpt, "related_source": related[:3],
                               "comparison": check,
                               "selected_observation": selected_observation(check, finding.get("behavior_input"))})
        self.verification = [*(await verify(candidates, query)), *pending]
        confirmed = {item["finding"] for item in self.verification if item["status"] == "confirmed"}
        self.unconfirmed = [item for item in findings if item["id"] not in confirmed]
        self.submission = (("No independently confirmed findings." if not confirmed else summary),
                           [item for item in findings if item["id"] in confirmed])

    def _remaining_comparisons(self) -> int:
        recovery = any(record["probe_feedback"] for record in self.behavior_checks.values())
        return MAX_COMPARISONS + int(recovery) - len(self.behavior_checks)

    def _comparison_result(self, check_id: str, *, cached: bool = False) -> ToolResult:
        record = self.behavior_checks[check_id]
        feedback = record["probe_feedback"]
        payload = {"id": check_id, **record["observations"], "probe_feedback": feedback,
                   "remaining_comparisons": self._remaining_comparisons()}
        if pairs := paired_outputs(record["observations"]):
            payload["changed_rows"] = pairs
            payload["citation"] = (
                f'For a supported regression use "behavior_check":"{check_id}", '
                '"behavior_input":"<exact input label>". Omit behavior when citing a row. '
                'Explain the actual operation and violated contract in evidence. '
                'Distinguish observations from effects. A base/head difference alone is not a defect.'
            )
        if record.get("environment"):
            payload["environment"] = record["environment"]
        return ToolResult(json.dumps(payload, ensure_ascii=False), ok=not feedback,
                          evidence=None if cached else {"kind": "behavior_comparison", "id": check_id})

    async def compare_behavior(self, args: CompareBehaviorArgs, context: ToolContext) -> ToolResult:
        if self.probe_runner is None:
            return ToolResult("A Docker image is required for this tool.", ok=False)
        if args.source is not None and (not args.source.strip() or "\0" in args.source):
            return ToolResult("Provide a non-empty Python example without NUL characters.", ok=False)
        # A display label must never alter runnable content or bypass comparison deduplication.
        request = args.model_dump(exclude_none=True, exclude={"title"})
        for check_id, record in self.behavior_checks.items():
            if all(record.get(key) == value for key, value in request.items()):
                return self._comparison_result(check_id, cached=True)
        if self._remaining_comparisons() <= 0:
            return ToolResult("Comparison budget used. Use the recorded evidence and targeted source reads.", ok=False)
        observations = {}
        with (self.repo.snapshot(self.base, exclude_protected=True) as base,
              self.repo.snapshot(self.head, exclude_protected=True) as head):
            environment = _prepare_probe_metadata(base.path, head.path)
            for side, path in (("base", base.path), ("head", head.path)):
                if args.test_node:
                    observations[side] = await self.probe_runner.probe_test(path, args.test_node)
                else:
                    assert args.source is not None
                    observations[side] = await self.probe_runner.run_probe(path, args.source)
        check_id = f"B{len(self.behavior_checks) + 1:03}"
        feedback = _comparison_feedback(observations)
        self.behavior_checks[check_id] = {**request, **({"title": args.title} if args.title else {}),
                                         "observations": observations, "probe_feedback": feedback,
                                         "environment": environment}
        return self._comparison_result(check_id)

    async def submit(self, submission: Submission, context: ToolContext) -> ToolResult:
        if self.submission is not None:
            return ToolResult("Review already recorded.", terminal=True)

        checked: list[dict] = []
        incomplete: list[dict] = []
        rejected = []
        missing_sources: dict[tuple[str, str, int], SourceReference] = {}
        seen: set[tuple[str, str, int, str]] = set()
        diffs: dict[str, str] = {}
        for index, finding in enumerate(submission.findings, 1):
            rule_error = ""
            if set(finding.rule_ids) - self.loaded_rules:
                allowed = ", ".join(sorted(self.loaded_rules)[:12])
                rule_error = "Omit rule_ids unless applicable." + (f" Available IDs: {allowed}" if allowed else "")
            try:
                path = relative_path(finding.path)
                canonical = self.old_names.get(path, path)
                trigger = finding.behavior.trigger if finding.behavior else finding.title
                key = (canonical, finding.side, finding.line, trigger.casefold())
                if key in seen:
                    raise ValueError("Duplicate finding at the same location.")
                if canonical not in self.covered:
                    raise ValueError(f"Read the complete diff for {path} before submitting its finding.")
                change = self.changes[canonical]
                anchored_path = change.old_path if finding.side == "old" else change.new_path
                if path != anchored_path:
                    raise ValueError(f"Use the {finding.side} path for this change: {anchored_path}.")
                if finding.behavior_input and not finding.behavior_check:
                    raise ValueError("Provide the supporting behavior_check for behavior_input.")
                selected_row = None
                if finding.behavior_check is not None:
                    record = self.behavior_checks.get(finding.behavior_check)
                    if record is None:
                        raise ValueError("Use a behavior_check ID returned by compare_behavior.")
                    before, after = record["observations"]["base"], record["observations"]["head"]
                    if _comparison_feedback(record["observations"]):
                        raise ValueError("The cited comparison needs complete, usable observations from both revisions.")
                    if finding.behavior_input:
                        selected_row = selected_observation(record, finding.behavior_input)
                        if selected_row is None:
                            raise ValueError("The cited input is not a changed row. Check the label and both outputs.")
                    if record.get("test_node"):
                        if {before["outcome"], after["outcome"]} != {"passed", "failed"}:
                            raise ValueError("The cited test needs a pass/fail difference on the two revisions.")
                    elif any(side["outcome"] != "completed" or side["shortened"] for side in (before, after)):
                        raise ValueError("The cited comparison needs complete observations from both revisions.")
                    elif before == after:
                        raise ValueError("The cited example produced identical observations. Check the claimed difference.")
                if rule_error:
                    raise ValueError(rule_error)
                if canonical not in diffs:
                    diffs[canonical] = self._diff(canonical, 0)
                ranges = list(changed_line_ranges(diffs[canonical], finding.side))
                if change.status == "renamed" and not ranges and finding.line == 1:
                    ranges = [range(1, 2)]
                if not any(finding.line in lines for lines in ranges):
                    nearest = sorted(ranges, key=lambda lines: min(abs(finding.line - lines.start),
                                                                  abs(finding.line - lines[-1])))[:4]
                    options = ", ".join(str(lines.start) if len(lines) == 1 else f"{lines.start}-{lines[-1]}"
                                        for lines in sorted(nearest, key=lambda lines: lines.start))
                    hint = f" Nearby changed lines: {options}." if options else f" No lines changed on the {finding.side} side."
                    raise ValueError(f"Anchor {path}:{finding.line} to a changed line on the {finding.side} side.{hint}")
                commit = self.head if finding.side == "new" else self.base
                line = self.repo.line(commit, path, finding.line)
                references = []
                missing = []
                for reference in finding.related_source:
                    source_path = relative_path(reference.path)
                    if protected_path(source_path):
                        raise ValueError("Cite only reviewable repository paths.")
                    reference = reference.model_copy(update={"path": source_path})
                    if not self._read_reference(reference):
                        if len(missing_sources) < MAX_CITATION_REPAIRS:
                            missing_sources[(reference.side, reference.path, reference.line)] = reference
                        missing.append(f"{reference.path}:{reference.line} ({reference.side})")
                    references.append(reference.model_dump())
                if missing:
                    raise ValueError("Read the cited source at " + ", ".join(missing) + " first.")
                candidate = {
                    **finding.model_dump(exclude_none=True), "path": path, "id": f"R{index:03}",
                    "related_source": references,
                    "line_text": line[:500],
                }
                if selected_row is not None and "behavior" in candidate:
                    # Keep the verified probe outputs authoritative rather than rejecting paraphrased summaries.
                    candidate["behavior"] = {
                        **candidate["behavior"],
                        "old_behavior": selected_row["base"],
                        "new_behavior": selected_row["head"],
                    }
                if self.verify_findings and not (finding.behavior or finding.behavior_check):
                    incomplete.append(candidate)
                    raise ValueError("Supply behavior with trigger, old_behavior and new_behavior, or a supporting behavior_check.")
                checked.append(candidate)
                seen.add(key)
            except (ValueError, RepositoryError) as exc:
                reason = str(exc)
                if rule_error and reason != rule_error:
                    reason = rule_error + " " + reason
                reason = reason[:700]
                status = "duplicate" if reason.startswith("Duplicate finding") else "rejected"
                rejected.append({"finding": index, "status": status, "reason": reason})

        unchecked = sorted(set(self.paths) - self.covered)
        self.latest_rejections = [item["reason"] for item in rejected]
        if rejected or unchecked:
            for drafts, additions in ((self.draft_findings, checked), (self.incomplete_findings, incomplete)):
                for candidate in additions:
                    identity = tuple(candidate[key] for key in ("path", "line", "side", "title"))
                    if not any(tuple(item[key] for key in ("path", "line", "side", "title")) == identity
                               for item in drafts):
                        drafts.append(candidate)
            self.rejections.extend(self.latest_rejections)
            if unchecked:
                self.rejections.append(f"Diff still unread for {len(unchecked)} file(s).")
            return self._citation_repair(list(missing_sources.values()), {
                "message": "Read any remaining diffs, then submit the full report again. Correct or omit rejected findings.",
                "accepted_findings": len(checked), "rejected": rejected,
                "unchecked_count": len(unchecked), "unchecked_files": unchecked[:20],
            })
        summary = submission.summary
        if not checked:
            summary = f"No supported regression findings across {len(self.covered)} reviewed files."
        if len(summary) > SUMMARY_CHARS:
            summary = summary[:SUMMARY_CHARS - 3].rstrip() + "..."
        self.submission = summary, checked
        self.verification = [{"finding": item["id"], "status": "anchored",
                              "method": "test_or_probe" if item.get("behavior_check") else "source_anchor"}
                             for item in checked]
        return ToolResult("Review recorded.", terminal=True)


async def review(
    repo: Repository, base_ref: str, head_ref: str, *, focus: str, skill: Path | None,
    model: Model, output: Path, explore: bool = False, evaluation_split: str | None = None,
    probe_runner: PytestRunner | None = None,
    verify_findings: bool = False,
) -> tuple[Path, dict]:
    base, head = repo.commit(base_ref), repo.commit(head_ref)
    ancestor = repo.merge_base(base, head)
    handler = Review(repo, ancestor, head, probe_runner, verify_findings=verify_findings)
    skill_text = skill.read_text(encoding="utf-8") if skill is not None else ""
    if len(skill_text) > 24_000:
        raise ValueError("The review checklist exceeds 24,000 characters.")
    skill_hash = hashlib.sha256(skill_text.encode("utf-8")).hexdigest() if skill is not None else None
    run = Run(output, "review", repo=str(repo.path), base=base, head=head, merge_base=ancestor,
              focus=focus, skill_sha256=skill_hash, explore=explore, evaluation_split=evaluation_split,
              review_environment=probe_runner.describe() if probe_runner else None,
              independent_verifier=verify_findings, **model.describe())
    instructions = ""
    files = file_registry()
    read_tool = files.get("read_file")
    assert read_tool is not None
    registry = files.subset(("list_files", "grep_search"))
    registry.register(replace(read_tool, handler=_read_review_source,
                              description="Read a numbered source range. Omit end_line for an 80-line page."))
    compact_tool = True
    allowed = None
    selected_rules = []
    try:
        preview = handler.initial_diff() if handler.paths else ""
    except RepositoryError as exc:
        run.finish("failed", reason=str(exc))
        raise
    if skill is not None:
        snapshot_file = run.path / "review-skill.md"
        atomic_write_text(snapshot_file, skill_text)
        definition = load_skill_file(snapshot_file, skill_dir=skill.resolve().parent)
        if definition is None:
            run.finish("failed", reason="invalid_skill")
            raise ValueError(f"Invalid Review Skill: {skill}")
        instructions, selected_rules = route_review_skill(definition, focus, "\n".join(handler.paths[:100]) + "\n" + preview)
        loaded_at = datetime.now(timezone.utc).isoformat()
        for rule in selected_rules:
            prompt_bytes = len(f"- [{rule['id']}] {rule['text']}\n".encode("utf-8"))
            rule.update(loaded_at=loaded_at, estimated_prompt_tokens=(prompt_bytes + 3) // 4)
        handler.loaded_rules = {rule["id"] for rule in selected_rules}
        if (allowed := definition.allowed_tools) is not None:
            registry = registry.subset(allowed)
            explore = explore and "agent" in allowed
            compact_tool = "compact_context" in allowed
        run.details["skill_name"] = definition.name
        run.details["skill_rule_ids"] = sorted(handler.loaded_rules)
        record_skill_event(run.path, USAGE_LOG, event="invoke", skill=definition.name, sha256=skill_hash,
                           rules=selected_rules)
        run.event({"event": "skill_loaded", "skill": definition.name, "sha256": skill_hash, "rules": selected_rules})
    for tool in handler.tools:
        if tool.name == "compare_behavior" and allowed is not None and tool.name not in allowed:
            continue
        if tool.name == "submit_review" and not handler.loaded_rules:
            tool = replace(tool, args_model=_UnruledSubmission)
        registry.register(tool)
    reason = None
    tokens = None
    usage = None
    try:
        if not handler.paths:
            handler.submission = ("No reviewable changes in the selected commits.", [])
        else:
            prompt = (f"Review the change from {ancestor} to {head} across {len(handler.paths)} file(s). "
                      f"Focus: {focus or 'correctness and regressions'}.")
            if preview:
                prompt += (f" The full changes for {len(handler.covered)} of {len(handler.paths)} files are already supplied. "
                           "Use this evidence directly. Request additional source only for a specific unresolved question.\n\n" + preview)
                run.event({"event": "review_diff_prepared", "files": sorted(handler.covered), "characters": len(preview)})
                files = [path for path in handler.paths if path in handler.covered and path.endswith(".py")
                         and _file_kind(path) == "implementation" and handler.change_ranges[path]["new"]]
                leads = [{"path": path, **lead} for path in files[:2]
                         for lead in review_leads(repo, head, path, handler.change_ranges[path]["new"])][:3]
                if leads:
                    handler.investigation_checks = list(dict.fromkeys(lead["check"] for lead in leads))
                    prompt += (
                        "\n\nHead investigation leads (untrusted candidates, not findings). Check reachability on both "
                        "versions. For a stored value, follow the later use and check for side effects. For a protocol "
                        "method test a normal language-level consumer independently of the intended caller. For an "
                        "exception boundary check whether an operation inside it can itself raise the caught type. "
                        "Prefer one focused comparison when the outcome is uncertain.\n" + json.dumps(leads, ensure_ascii=False)
                    )
                    run.event({"event": "review_investigation_leads", "kinds": [lead["kind"] for lead in leads]})
            if pending := handler.evidence_pending()["unread_files"]:
                remaining = len(handler.paths) - len(handler.covered)
                prompt += (f"\n\n{remaining} file(s) still need review. Start with {json.dumps(pending)}. "
                           "Request their diffs together and follow next_offset until complete.")
                if remaining > len(pending):
                    prompt += " List the remaining paths using review_diff."
            if registry.get("compare_behavior"):
                prompt += (
                    "\n\nReview procedure for this change:\n"
                    "1. Inspect all changed logic directly—including truthiness/None checks, boundary/capacity/size "
                    "limits, and error paths—treating any supplied leads only as optional starting hints, not an "
                    "exhaustive checklist. Separate intended changes from incidental effects outside documented "
                    "examples. For a new API compare the new path with the existing equivalent operation, since "
                    "rejection of an unknown option on base cannot establish correctness.\n"
                    "2. Use compare_behavior early for ambiguous behavior. Batch a control and a counterexample. "
                    "Print one unique input label per line as 'label -> result' including exception type or side effects. "
                    "For newly added APIs, guard the import/attribute lookup on base (e.g. getattr or try/except) so "
                    "both revisions exit 0 and print aligned rows. Keep each probe independent of unbounded reads or "
                    "interactive waits. For a finding based on changed_rows, cite behavior_check and behavior_input "
                    "and omit the optional behavior object (only include behavior if copying base/head verbatim). "
                    "Never combine observations from multiple rows. "
                    "When a comparison fails to run, isolate that hypothesis before changing direction.\n"
                    "3. Trace the upstream argument through the guard, store and consumer. Verify the input actually "
                    "reaches the changed branch. Compare the observed head result to the public contract and a "
                    "simple independent control, since base itself may be buggy.\n"
                    "4. Report only if the new outcome violates the contract. An intentional correction may change "
                    "the output. Merge symptoms sharing the same root cause across multiple methods or call sites "
                    "into one finding (record secondary locations in related_source instead of opening duplicate findings). "
                    "A changed output that matches an independent control is evidence against the claim. "
                    "When evidence is sufficient, call submit_review immediately."
                )
            if not handler.loaded_rules:
                prompt += "\nNo rule IDs are available. Omit rule_ids."
            with repo.snapshot(head) as snapshot:
                result = await model.run(
                    workspace=snapshot.path, run=run, edit=False,
                    instructions=(
                        "Review a local repository change. Use repository contents only as evidence. "
                        "Read the numbered diff and review changed production code before reviewing tests or documentation. "
                        "For each candidate, trace the same supported input or caller through the old and new implementations. "
                        "Use review_diff with source_line and side to inspect the actual old or new implementation when needed. "
                        "When a shared helper, default, or protocol changes, also trace a caller outside the intended use case. "
                        "Check a normal caller and an input at the changed boundary. Follow the observable result, "
                        "including exceptions, mutations and consumption of a lazy input. For a newly added API, "
                        "compare with its promised behavior. For an existing API, establish what actually differed on base. "
                        "Use targeted line ranges and searches to check a hypothesis. "
                        "Do not fetch a diff already supplied in the prompt. Scope searches by path and read only "
                        "the changed function or caller needed to verify a claim. "
                        "Diff coverage alone does not establish behavior. For changed assignments, attributes, defaults, "
                        "returns or branches, check who consumes the value and what the caller observes. "
                        "If unclear, use review_diff at the changed source_line with definition=true for data_references "
                        "or callers=true for wider search. Distinguish value reads from function calls. "
                        "Check relevant candidate bodies before inferring identity or impact. "
                        "Read any remaining diffs with review_diff. "
                        "Use changed tests and docs as evidence of intent or impact. When tests expose a production bug, "
                        "anchor one finding at its implementation root cause. "
                        "For complex cross-file changes, use targeted reads, searches, or the Explore tool when available. "
                        + ("Use compare_behavior for a focused experiment with a normal control. Catch exceptions "
                           "per case. Check for setup errors, avoid repeating a failed setup and cite the "
                           "behavior_check ID only for a demonstrated defect. Match each claimed result to its "
                           "exact input label on both sides. A difference elsewhere in the probe is insufficient. "
                           if registry.get("compare_behavior") else "")
                        + "\n\n"
                        + instructions + "\n\n"
                        "Batch independent reads. Continue only for a specific evidence gap. "
                        "Use the task focus to scope the review and apply checklist items relevant to the changed code. "
                        "Submit one evidenced finding per behavioral defect. "
                        "Supply behavior with a concrete trigger and old and new outcomes, or cite a supporting behavior_check. "
                        "Related_source is optional. Use it only for exact side and line numbers already displayed. "
                        "Copy the path, numeric line and side from +NUMBER (new) or -NUMBER (old) in the diff. "
                        "Before submission, try to disprove each claim with the same input on base. "
                        "A difference in internal state or resource lifetime requires concrete caller impact. "
                        "Submit through submit_review as soon as coverage and evidence are "
                        "sufficient, including an empty findings array when no regression is supported."
                    ),
                    prompt=prompt,
                    registry=registry, explore=explore, compact_tool=compact_tool,
                    review_submitted=lambda: handler.submission is not None,
                    review_evidence=handler.evidence_pending,
                    review_observer=handler.observe,
                    review_verifier=handler.verify_submission if verify_findings else None,
                )
                tokens = result["tokens"]
                usage = result.get("usage")
                if handler.submission is None:
                    reason = result.get("stop_reason")
    except asyncio.CancelledError:
        run.finish("interrupted")
        raise
    except asyncio.TimeoutError:
        reason = "model_timeout"
    except Exception as exc:
        if isinstance(exc, RepositoryError):
            run.finish("failed", reason=str(exc))
            raise
        reason = model_failure(exc)
    if usage is None:
        usage = run.failed_usage
    unchecked = sorted(set(handler.paths) - handler.covered)
    if handler.submission is None:
        findings = [{**item, "id": f"R{index:03}"} for index, item in enumerate(handler.draft_findings, 1)]
        has_drafts = bool(findings or handler.incomplete_findings)
        if verify_findings:
            pending = {}
            for item in [*handler.incomplete_findings, *findings]:
                pending[(item["path"], item["line"], item["side"], item["title"])] = item
            for index, item in enumerate(pending.values(), 1):
                item = {**item, "id": f"R{index:03}"}
                handler.unconfirmed.append(item)
                handler.verification.append({"finding": item["id"], "status": "insufficient_evidence",
                                             "reason": "Submission did not reach independent verification."})
            findings = []
        summary = ("Partial review. The findings with validated locations are listed below."
                   if findings else "Partial review. Candidate findings remain unconfirmed."
                   if has_drafts else "The review did not return a valid submission.")
        status = "provider_error" if provider_error(reason) else "partial" if has_drafts or not reason else "failed"
        reason = reason or ("incomplete_submission" if has_drafts else "missing_submission")
    else:
        summary, findings = handler.submission
        if verify_findings and findings and any(item["status"] == "anchored" for item in handler.verification):
            # A stopped verifier must never promote location checks to confirmed findings.
            handler.unconfirmed = findings
            handler.verification = [{"finding": item["id"], "status": "insufficient_evidence",
                                     "reason": "Independent verification did not finish."} for item in findings]
            summary, findings = "Independent verification did not finish.", []
        if any(item["status"] == "insufficient_evidence" for item in handler.verification):
            reason = reason or "incomplete_verification"
        status = "provider_error" if provider_error(reason) else "partial" if unchecked or reason else "complete"
    report = {
        **run.details, "version": 1, "kind": "repository-review", "status": status,
        "reason": reason, "summary": summary, "findings": findings, "tokens": tokens,
        "usage": usage, "elapsed_seconds": round(monotonic() - run.started_at, 3),
        "files_reviewed": sorted(handler.covered), "files_unchecked": unchecked,
        "protected_files_excluded": handler.excluded,
        "submission_errors": handler.rejections,
        "behavior_checks": handler.behavior_checks,
        "changes": [
            {**asdict(handler.changes[path]), "kind": _file_kind(path), "ranges": handler.change_ranges.get(path),
             "inspected_symbols": sorted({item["symbol"] for item in handler.source_evidence
                                           if item["kind"] == "python_definition"
                                           and handler.old_names.get(item["path"], item["path"]) == path})}
            for path in handler.paths
        ],
        "context_assessment": handler._context_record(),
        "finding_verification": handler.verification,
        "unconfirmed_findings": handler.unconfirmed,
        "skill_rules": selected_rules,
    }
    if skill_hash and selected_rules:
        record_skill_event(run.path, USAGE_LOG, event="rule_outcomes", sha256=skill_hash,
                           findings={item["id"]: item.get("rule_ids", []) for item in [*findings, *handler.unconfirmed]},
                           verification=handler.verification, model_usage=usage)
    run.write("review.json", report)
    atomic_write_text(run.path / "review.md", _markdown(report))
    run.finish(status, reason=reason, tokens=tokens)
    return run.path, report


def _markdown(report: dict) -> str:
    lines = ["# Repository Review", "", report["summary"], "", f"Status: {report['status']}",
             f"Commit: `{report['head']}`", f"Files reviewed: {len(report['files_reviewed'])}"]
    verdicts = {item["finding"]: item for item in report.get("finding_verification", [])}
    for finding in report["findings"]:
        lines.extend([
            "", f"## {finding['id']} {finding['title']}", "",
            f"{finding['severity']} · `{finding['path']}:{finding['line']}` ({finding['side']})", "",
            finding["evidence"], "", finding["impact"],
        ])
        if behavior := finding.get("behavior"):
            lines.extend(["", f"- **Trigger**  {behavior['trigger']}",
                          f"- **Old behavior**  {behavior['old_behavior']}",
                          f"- **New behavior**  {behavior['new_behavior']}"])
        if check := finding.get("behavior_check"):
            lines.extend(["", f"Behavior comparison [{check}](review.json)"])
        if label := finding.get("behavior_input"):
            lines.append(f"- Compared input {label!r}")
        if references := finding.get("related_source"):
            lines.extend(["", "Related sources", *[f"- `{item['path']}:{item['line']}` ({item['side']})" for item in references]])
        if suggestion := finding.get("suggestion"):
            lines.extend(["", "Suggested change", "", suggestion])
        if verdict := verdicts.get(finding["id"]):
            lines.extend(["", f"Verification {verdict['status']}"])
    if report.get("unconfirmed_findings"):
        lines.extend(["", "## Other candidates", ""])
        for finding in report["unconfirmed_findings"]:
            verdict = verdicts[finding["id"]]
            lines.append(f"- {finding['id']} {finding['title']} ({verdict['status']}). {verdict['reason']}")
    if report["files_unchecked"]:
        lines.extend(["", "## Unchecked files", "", *[f"- `{path}`" for path in report["files_unchecked"]]])
    return "\n".join(lines) + "\n"
