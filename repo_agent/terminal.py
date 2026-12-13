"""Interactive terminal front end for the repository workflows."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from io import TextIOWrapper
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table
from rich.text import Text

from .demo import build_demo
from .evaluation import REVIEW_GROUPS, _load_manifest
from .workspace import RepositoryError


_GOLD = "#f6c177"
_TEAL = "cyan"
_MENU = {
    "1": ("review", "审查 Git 改动"),
    "2": ("fix", "修复缺陷并验证补丁"),
    "3": ("eval", "运行一道评测题"),
    "4": ("demo", "生成本地示例，不调用模型"),
    "0": ("exit", "退出"),
}
_TITLES = {"review": "代码审查", "fix": "缺陷修复", "eval": "单题评测"}
_STATUS = {"complete": "完成", "partial": "部分完成", "failed": "失败", "provider_error": "模型服务错误"}


def _show_menu(console: Console) -> None:
    menu = Table.grid(padding=(0, 2))
    menu.add_column(style=f"bold {_GOLD}", no_wrap=True)
    menu.add_column(style=_TEAL, no_wrap=True)
    menu.add_column()
    for key, (command, label) in _MENU.items():
        menu.add_row(key, f"/{command}", label)
    console.print(Panel(
        Group(Text(f"工作目录  {Path.cwd()}", style="dim"), "", menu),
        title=Text(" BearCode · 仓库审查与修复 ", style=f"bold {_GOLD}"),
        title_align="left", border_style=_TEAL, box=box.ROUNDED, padding=(1, 2),
        subtitle=Text(" /help 显示菜单 · Ctrl+C 取消任务 ", style="dim"),
    ))


def _required(console: Console, label: str) -> str:
    while not (value := Prompt.ask(label, console=console)):
        console.print("请输入内容。", style="yellow")
    return value


def _path(value: str) -> Path:
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return Path(value).expanduser()


def _review_environment(console: Console) -> list[str]:
    image = Prompt.ask("对比新旧行为的 Docker 镜像（可选，回车跳过）", default="", show_default=False, console=console)
    return [f"--review-image={image}"] if image else []


def _review_arguments(console: Console) -> list[str]:
    repo = _path(Prompt.ask("仓库路径", default=".", console=console))
    base = Prompt.ask("起始版本（分支名或提交）", default="HEAD~1", console=console)
    head = Prompt.ask("目标版本", default="HEAD", console=console)
    focus = Prompt.ask("关注点", default="正确性和兼容性回归", console=console)
    return ["review", f"--repo={repo}", f"--base={base}", f"--head={head}", f"--focus={focus}", *_review_environment(console)]


def _test_environment(console: Console) -> list[str]:
    engine = Prompt.ask("测试环境（docker 容器 / local 本机 Python）",
                        choices=["docker", "local"], default="docker", console=console)
    if engine == "local":
        return ["--local-tests"]
    image = Prompt.ask("Docker 镜像", default="bear-pytest", console=console)
    return [f"--image={image}"]


def _test_nodes(console: Console, label: str, option: str) -> list[str]:
    values = [f"--{option}={_required(console, label)}"]
    while node := Prompt.ask("追加测试，回车结束", default="", show_default=False, console=console):
        values.append(f"--{option}={node}")
    return values


def _fix_arguments(console: Console, last_review: Path | None) -> list[str]:
    source = Prompt.ask("修复来源（1 问题描述，2 Review 报告）",
                        choices=["1", "2"], default="1", console=console)
    if source == "2":
        report = (Prompt.ask("Review 报告路径", default=str(last_review), console=console)
                  if last_review else _required(console, "Review 报告路径"))
        finding = Prompt.ask("发现编号", default="R001", console=console)
        arguments = [f"--review={_path(report)}", f"--finding={finding}"]
    else:
        repo = _path(Prompt.ask("仓库路径", default=".", console=console))
        commit = Prompt.ask("目标版本", default="HEAD", console=console)
        issue = _required(console, "要修复的问题")
        arguments = [f"--repo={repo}", f"--commit={commit}", f"--issue={issue}"]
    console.print("请输入 pytest 节点，例如 tests/test_cli.py::test_exit。", style="dim")
    failed = _test_nodes(console, "应由失败变为通过的测试", "fail-to-pass")
    retained = _test_nodes(console, "应继续通过的回归测试", "pass-to-pass")
    return ["fix", *arguments, *failed, *retained, *_test_environment(console)]


def _eval_arguments(console: Console, demo_cases: Path | None) -> list[str]:
    cases = _path(Prompt.ask("案例清单", default=str(demo_cases), console=console)
                  if demo_cases else _required(console, "案例清单路径"))
    manifest = _load_manifest(cases)
    modes = {case.id: "Review" for case in manifest.reviews}
    modes.update((case.id, "Fix") for case in manifest.fixes)
    choices = Table.grid(padding=(0, 2))
    choices.add_column(style=_TEAL)
    choices.add_column(style="dim")
    for case_id, mode in modes.items():
        choices.add_row(Text(case_id), Text(mode))
    console.print(choices)
    case_id = Prompt.ask("选择案例 ID", choices=list(modes), show_choices=False, console=console)
    arguments = ["eval", f"--cases={cases}", f"--case={case_id}"]
    if manifest.benchmark:
        image = Prompt.ask("评测用 Docker 镜像", default=manifest.docker_image, console=console)
        arguments.append(f"--image={image}")
    elif modes[case_id] == "Review":
        group = Prompt.ask("Skill 组", choices=list(REVIEW_GROUPS), default="baseline", console=console)
        arguments.append(f"--review-group={group}")
        if group == "evolved":
            arguments.append(f"--evolved-skill={_path(_required(console, '演化 Skill 路径'))}")
        arguments.extend(_review_environment(console))
    else:
        arguments.extend(_test_environment(console))
    turns = IntPrompt.ask("工具批次上限", default=4 if modes[case_id] == "Review" else 8, console=console)
    return [*arguments, f"--max-turns={turns}"]


def _show_result(console: Console, command: str, output: Path, report: dict) -> None:
    status = report["status"]
    color = "green" if status == "complete" else "yellow" if status == "partial" else "red"
    details = [Text(f"状态  {_STATUS.get(status, status)}", style=color)]
    tokens = report.get("tokens")
    if command == "review":
        findings = report["findings"]
        details.append(Text(f"发现  {len(findings)} 条  ·  已审查 {len(report['files_reviewed'])} 个文件"))
        if unchecked := report["files_unchecked"]:
            details.append(Text(f"待审查文件  {len(unchecked)}", style="yellow"))
        for finding in findings[:5]:
            details.append(Text.assemble(
                (f"{finding['id']}  ", f"bold {_TEAL}"),
                finding["title"], (f"  {finding['path']}:{finding['line']}", "dim"),
            ))
        report_path = output / "review.md"
    elif command == "fix":
        if verification := report["verification"]:
            passed = sum(test["outcome"] == "passed" for test in verification)
            details.append(Text(f"验收测试  {passed}/{len(verification)} 通过"))
        if report["patch_sha256"]:
            details.append(Text(f"补丁  {output / 'patch.diff'}"))
        report_path = output / "fix.json"
    else:
        for case in report["cases"]:
            details.append(Text(f"{case['id']}  ·  {case['status']}"))
            if case["mode"] == "review":
                details.append(Text(f"命中 {case['tp']}  ·  误报 {case['fp']}  ·  漏报 {case['fn']}"))
            else:
                details.append(Text(f"留出验收  {case['f2p_passed'] + case['p2p_passed']}/"
                                    f"{case['f2p_total'] + case['p2p_total']} 通过"))
            tokens = case.get("tokens")
        report_path = output / "evaluation.json"
    if reason := report.get("reason"):
        details.append(Text(f"原因  {reason}", style="yellow"))
    if tokens:
        details.append(Text(f"主模型 Token  输入 {tokens['input']:,}  ·  输出 {tokens['output']:,}", style="dim"))
    details.append(Text(f"报告  {report_path}", style=f"bold {_TEAL}"))
    console.print(Panel(Group(*details), title=_TITLES[command], title_align="left",
                        border_style=color, box=box.ROUNDED, padding=(0, 2)))


def run_terminal(
    parser: ArgumentParser, run_task: Callable[[Namespace, Callable[[dict], None]], tuple[Path, dict]], *,
    console: Console | None = None,
) -> int:
    console = console or Console(highlight=False)
    if isinstance(console.file, TextIOWrapper):
        console.file.reconfigure(errors="replace")
    try:
        "❯".encode(console.encoding)
        arrow = "❯"
    except UnicodeEncodeError:
        arrow = ">"
    prompt = Text.assemble(("Bear", f"bold {_GOLD}"), ("Code", f"bold {_TEAL}"), (f" {arrow} ", "dim"))
    demo_cases = last_review = None
    _show_menu(console)

    def progress(row: dict) -> None:
        console.print(Text(f"{row['id']}  ·  {row['status']}", style="dim"))

    while True:
        try:
            choice = console.input(prompt).strip().casefold().removeprefix("/")
        except (EOFError, KeyboardInterrupt):
            console.print()
            return 0
        except UnicodeError:
            console.print("无法读取这行输入，请重新输入。", style="yellow")
            continue

        if not choice:
            continue
        command = _MENU[choice][0] if choice in _MENU else choice
        if command in {"exit", "quit", "q"}:
            return 0
        if command == "help":
            _show_menu(console)
            continue
        try:
            if command == "demo":
                demo_cases = build_demo(parser.parse_args(["demo"]).output)
                console.print(Text(f"示例已生成\n{demo_cases}\n输入 3 可选择其中一道题。", style=_TEAL))
                continue
            if command == "review":
                arguments = _review_arguments(console)
            elif command == "fix":
                arguments = _fix_arguments(console, last_review)
            elif command == "eval":
                arguments = _eval_arguments(console, demo_cases)
            else:
                console.print("输入菜单编号或命令。用 /help 查看菜单。", style="yellow")
                continue
            args = parser.parse_args(arguments)
            with console.status(f"正在执行{_TITLES[command]} · Ctrl+C 可取消", spinner="dots"):
                output, report = run_task(args, progress)
            _show_result(console, command, output, report)
            if command == "review" and report["findings"]:
                last_review = output / "review.json"
        except EOFError:
            return 0
        except KeyboardInterrupt:
            console.print("已取消当前任务。", style="yellow")
        except SystemExit:
            continue  # argparse reports invalid task arguments to stderr.
        except (ValueError, RepositoryError, OSError) as exc:
            console.print(Text(str(exc), style="red"))
