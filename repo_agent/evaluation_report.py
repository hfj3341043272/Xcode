"""Render evaluation evidence without changing the saved case results."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from agents.storage import atomic_write_text


def _link(directory: Path, target: Path, label: str) -> str:
    try:
        name = Path(os.path.relpath(target, directory)).as_posix()
    except ValueError:  # A Judge output may be on a separate Windows drive.
        name = target.as_posix()
    return f"[{label}]({quote(name, safe='/:')})"


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ") if value is not None else "—"


def _percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "未定义"


def write_summary(directory: Path, report: dict, *, judge: dict | None = None, source: Path | None = None) -> None:
    source = source or directory
    summary = report.get("summary", {})
    lines = ["# BearCode 评测汇总", "", f"数据集 `{report.get('dataset', '历史评测')}`，状态 `{report['status']}`。"]
    if report.get("reason"):
        lines.append(f"运行原因 `{_cell(report['reason'])}`。")
    lines.extend(["", "| 指标 | 结果 |", "| --- | --- |"])
    for group, values in summary.get("review", {}).items():
        independent = (judge or {}).get("groups", {}).get(group, {}).get("judge", {})
        suffix = f"（{_cell(group)}）" if len(summary["review"]) > 1 else ""
        completed, total = values["complete"], values["tasks"]
        findings = values.get("findings", values["tp"] + values["fp"])
        judge_pending = "待独立评分" if findings else "未定义"
        lines.extend([
            f"| Review 完成数 / 任务数{suffix} | {completed} / {total}（{_percent(values['complete_rate'])}） |",
            f"| Findings{suffix} | {findings} |",
            f"| Gold Recall{suffix} | {values['tp']} / {values['tp'] + values['fn']}（{_percent(values['recall'])}） |",
            f"| Judge Precision{suffix} | {_percent(independent['precision']) if independent else judge_pending} |",
            f"| Judge 覆盖率{suffix} | {_percent(independent.get('coverage')) if independent else judge_pending} |",
            f"| 已完成对照与其中报告 Findings 的案例{suffix} | {values['clean_reviewed']} / "
            f"{values.get('clean_cases', values['clean_reviewed'])} 完成，{values.get('clean_with_findings', '—')} 报告 Findings |",
        ])
        details = (judge or {}).get("groups", {}).get(group, {})
        if semantic := details.get("semantic_gold"):
            lines.extend([
                f"| 语义 Gold Precision / Recall / F1{suffix} | {_percent(semantic['precision'])} / "
                f"{_percent(semantic['recall'])} / {_percent(semantic['f1'])} |",
                f"| 语义匹配待复核对数{suffix} | {semantic['pending_pairs']} |",
            ])
        if diag := details.get("diagnostics"):
            lines.append(f"| 调查缺口案例 / 工具失败次数 / 提交失败案例 / 未判 Finding{suffix} | "
                         f"{diag['investigation_gaps']} / {diag['tool_errors']} / "
                         f"{diag['submission_failures']} / {diag['unjudged_findings']} |")
    if fix := summary.get("fix"):
        rate = fix.get("resolution_rate", fix["resolved"] / fix["tasks"] if fix["tasks"] else None)
        lines.append(f"| Fix 解决数 / 任务数 | {fix['resolved']} / {fix['tasks']}（{_percent(rate)}） |")
        for name, label in (("fail_to_pass", "FAIL_TO_PASS"), ("pass_to_pass", "PASS_TO_PASS"), ("hidden", "隐藏测试")):
            measure = fix.get(name, {})
            value = f"{measure['passed']} / {measure['total']}" if measure.get("total") else "未统计"
            lines.append(f"| {label} | {value} |")
        if fix.get("unmeasured_tasks"):
            lines.append(f"| 未获得基线测试实例数的 Fix 任务 | {fix['unmeasured_tasks']} |")
    reviewed = sum(sum(values.get("usage", {}).get(key) or 0 for key in (
        "input_tokens", "output_tokens", "side_input_tokens", "side_output_tokens",
    )) for values in summary.get("review", {}).values())
    tokens = report.get("aggregate_usage", {}).get("tokens", reviewed + summary.get("fix", {}).get("tokens", 0))
    lines.extend([
        f"| 模型 / API 协议 | {_cell(report.get('model'))} / {_cell(report.get('protocol'))} |",
        f"| Verifier | {'开启' if report.get('independent_verifier') else '关闭'} |",
        f"| 已记录 Token 用量 | {tokens} |",
        f"| 运行耗时（秒） | {_cell(report.get('elapsed_seconds'))} |",
    ])
    if judge:
        lines.extend([
            f"| 独立评分状态 | {_cell(judge['status'])} |",
            f"| 本次评分请求次数 | {judge['usage'].get('requests', 0)} |",
            f"| 本次评分 Token | {judge['usage'].get('input_tokens', 0) + judge['usage'].get('output_tokens', 0)} |",
        ])
    if judge and judge.get("judge"):
        judge_settings = judge["judge"]
        lines.extend([
            f"| Judge 模型 / API 协议 | {_cell(judge_settings.get('model'))} / {_cell(judge_settings.get('protocol'))} |",
            f"| Judge 与 Review 模型相同 | {_cell(judge.get('same_model_as_review'))} |",
        ])
    if limits := {key: report[key] for key in ("max_tokens", "max_tool_batches", "max_tool_calls", "timeout_seconds",
                                                    "total_tokens_limit", "total_requests_limit") if report.get(key) is not None}:
        lines.extend(["", "预算 " + "，".join(f"`{key}={value}`" for key, value in limits.items()) + "。"])
    if settings := report.get("inputs_sha256"):
        skills = [f"`{name}`（`{digest[:12]}`）" for name, digest in settings.items() if name.endswith("-skill.md")]
        if skills:
            lines.append("冻结 Skill " + "，".join(skills) + "。")
    if env := report.get("environment") or report.get("review_environment"):
        lines.append(f"执行环境 `{env.get('image_id') or env.get('executor')}`。")
    files = [(source / name, label) for name, label in (("evaluation.json", "逐题 JSON"), ("validation.json", "上游验证"),
             ("trace.jsonl", "运行 Trace")) if (source / name).is_file()]
    if judge:
        files.append((directory / "judge.json", "Judge 判定与理由"))
    if files:
        lines.extend(["", " · ".join(_link(directory, target, label) for target, label in files)])
    cases = report.get("cases", []) + report.get("pending_cases", [])
    if cases:
        lines.extend(["", "## 案例", "", "| 案例 | 类型 | 状态 | 原因 | 原始证据 |", "| --- | --- | --- | --- | --- |"])
        for row in cases:
            identifier = _cell(row["id"])
            if group := row.get("group"):
                identifier += f" / {_cell(group)}"
            if row.get("attempt", 1) > 1:
                identifier += f" / #{row['attempt']}"
            evidence = []
            if artifact := row.get("artifact"):
                child = source / artifact
                for name, label in (("review.json", "审查报告"), ("fix.json", "修复报告"), ("patch.diff", "Patch"),
                                    ("trace.jsonl", "Trace")):
                    if (child / name).is_file():
                        evidence.append(_link(directory, child / name, label))
            if row.get("independent_tests"):
                log = next((item.get("log") for tests in row["independent_tests"].values() for item in tests), None)
                if log:
                    evidence.append(_link(directory, (source / log).parent, "独立测试日志"))
            lines.append(f"| {identifier} | {row['mode']} | {_cell(row['status'])} | {_cell(row.get('reason'))} | "
                         f"{', '.join(evidence) or '—'} |")
    atomic_write_text(directory / "summary.md", "\n".join(lines) + "\n")
