"""CLI entry point and interactive REPL — mirrors cli.ts."""

from __future__ import annotations

import argparse
import asyncio
import os
import queue
import signal
import sqlite3
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

# Keep package imports working when an IDE runs this file directly.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "agents"

from .agent import Agent
from .ui import (
    print_welcome,
    print_user_prompt,
    print_error,
    print_info,
    print_plan_for_approval,
    print_plan_approval_options,
    print_goodbye,
    print_interrupted,
    print_memory_entries,
    print_skill_entries,
    print_warning,
    print_session_list,
    print_session_tree,
    print_session_history,
)
from .session import compatible_sessions, get_session_store, load_session, get_latest_session_id, resolve_session_id
from .memory import list_memories, migrate_legacy_memories
from .skills import (
    create_skill,
    discover_skills,
    evolve_skill,
    execute_skill,
    get_skill_by_name,
    record_feedback,
    skill_stats,
)
from .online_skill_eval import format_online_skill_eval_async


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bear-code",
        description="Bear Code — a minimal coding agent",
        add_help=False,
    )
    parser.add_argument("prompt", nargs="*", help="One-shot prompt")
    permissions = parser.add_mutually_exclusive_group()
    permissions.add_argument("--yolo", "-y", action="store_true", help="Skip confirmations for permitted tools")
    permissions.add_argument("--plan", action="store_true", help="Plan mode: read-only")
    permissions.add_argument("--accept-edits", action="store_true", help="Auto-approve file edits")
    permissions.add_argument("--dont-ask", action="store_true", help="Auto-deny confirmations (for CI)")
    parser.add_argument("--thinking", action="store_true", help="Enable extended thinking")
    parser.add_argument("--model", "-m", default=None, help="Model to use")
    parser.add_argument("--api-base", default=None, help="Override the model API base URL")
    parser.add_argument("--api-protocol", choices=["openai", "anthropic"], help="Select the model API protocol")
    parser.add_argument("--workspace", type=Path, help="Directory that BearCode may work in")
    parser.add_argument("--trust-project", action="store_true", help="Allow this project's MCP and permission configuration")
    parser.add_argument("--migrate-memory-from", type=Path, help="Copy legacy memories from a former workspace path")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="SESSION_ID", help="Resume latest or selected session")
    parser.add_argument("--max-cost", type=float, default=None, help="Max USD spend")
    parser.add_argument("--max-turns", type=int, default=None, help="Max agentic turns")
    parser.add_argument("--no-folding", action="store_true", help="Disable full session folding")
    parser.add_argument("--fold-threshold", type=float, default=0.70, help="Auto-fold at this fraction of the context window")
    parser.add_argument("--help", "-h", action="store_true", help="Show help")
    return parser.parse_args()


def _resolve_permission_mode(args: argparse.Namespace) -> str:
    if args.yolo:
        return "bypassPermissions"
    if args.plan:
        return "plan"
    if args.accept_edits:
        return "acceptEdits"
    if args.dont_ask:
        return "dontAsk"
    return "default"


def _clean_env(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _load_env_file(*, trust_project: bool = False) -> None:
    install_env = Path(__file__).resolve().parents[1] / ".env"
    project_env = Path.cwd() / ".env"
    if trust_project and project_env != install_env:
        load_dotenv(project_env, override=False)
    load_dotenv(install_env, override=False)


def _is_anthropic_compatible_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    parsed = urlparse(base_url)
    path = (parsed.path or "").lower().rstrip("/")
    return parsed.hostname == "api.anthropic.com" or path.endswith("/anthropic") or "/anthropic/" in path


def _resolve_api_config(
    cli_api_base: str | None, cli_protocol: str | None = None,
) -> tuple[str | None, str | None, bool]:
    generic_api_key = _clean_env(os.environ.get("APIKEY")) or _clean_env(os.environ.get("MINI_CLAUDE_API_KEY"))
    openai_api_key = _clean_env(os.environ.get("OPENAI_API_KEY"))
    anthropic_api_key = _clean_env(os.environ.get("ANTHROPIC_API_KEY"))

    generic_api_base = _clean_env(os.environ.get("API")) or _clean_env(os.environ.get("MINI_CLAUDE_API_BASE"))
    openai_api_base = _clean_env(os.environ.get("OPENAI_BASE_URL"))
    anthropic_api_base = _clean_env(os.environ.get("ANTHROPIC_BASE_URL"))

    explicit_base = _clean_env(cli_api_base)
    environment_protocol = _clean_env(os.environ.get("API_PROTOCOL"))
    configured_protocol = environment_protocol
    if configured_protocol is None and generic_api_base:
        configured_protocol = "anthropic" if _is_anthropic_compatible_base_url(generic_api_base) else "openai"
    protocol = cli_protocol or environment_protocol
    if protocol is not None and protocol not in {"openai", "anthropic"}:
        raise ValueError("API_PROTOCOL must be openai or anthropic.")
    if protocol is None:
        if explicit_base:
            protocol = "anthropic" if _is_anthropic_compatible_base_url(explicit_base) else "openai"
        elif configured_protocol:
            protocol = configured_protocol
        elif (openai_api_key or openai_api_base) and (anthropic_api_key or anthropic_api_base):
            raise ValueError("Both API families are configured. Select one with --api-protocol or API_PROTOCOL.")
        elif openai_api_key or openai_api_base:
            protocol = "openai"
        else:
            protocol = "anthropic"
    if configured_protocol is not None and protocol != configured_protocol:
        generic_api_base, generic_api_key = None, None
    override_base = explicit_base or generic_api_base
    if protocol == "openai":
        return override_base or openai_api_base, generic_api_key or openai_api_key, True
    return override_base or anthropic_api_base, generic_api_key or anthropic_api_key, False


class _ConsoleInput:
    """Read stdin off the event loop, with one pending physical read at a time."""

    def __init__(self) -> None:
        self._requests = queue.SimpleQueue()
        self._loop = asyncio.get_running_loop()
        self._current: asyncio.Future | None = None
        threading.Thread(target=self._read_requests, daemon=True).start()

    def _read_requests(self) -> None:
        while (request := self._requests.get()) is not None:
            prompt, future = request
            if future.cancelled():
                continue
            try:
                line = input(prompt) if prompt else input()
            except (EOFError, KeyboardInterrupt, OSError):
                line = None
            try:
                self._loop.call_soon_threadsafe(self._deliver, future, line)
            except RuntimeError:
                return

    @staticmethod
    def _deliver(future: asyncio.Future, line: str | None) -> None:
        if future.done():
            return
        if line is None:
            future.set_exception(EOFError())
        else:
            future.set_result(line)

    async def read(self, prompt: str = "") -> str:
        future = self._loop.create_future()
        self._current = future
        self._requests.put((prompt, future))
        try:
            return await future
        finally:
            self._current = None

    def interrupt(self) -> bool:
        if self._current is None or self._current.done():
            return False
        self._deliver(self._current, None)
        return True

    def close(self) -> None:
        self._requests.put(None)


async def run_repl(agent: Agent) -> None:
    reader = _ConsoleInput()
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    previous_handler = signal.getsignal(signal.SIGINT)

    def interrupt() -> None:
        if agent.is_processing:
            agent.abort()
            print_interrupted()
        elif not reader.interrupt() and task is not None:
            task.cancel()

    signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(interrupt))
    try:
        await _run_repl_session(agent, reader)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        reader.close()
        try:
            await agent.drain_background_skill_tasks()
        finally:
            await agent.aclose()


async def _run_session_command(agent: Agent, text: str) -> bool:
    parts = text.split()
    if not parts:
        return False
    command = parts[0]
    if command not in {"/sessions", "/tree", "/history", "/restore", "/fork"}:
        return False
    try:
        if command == "/sessions":
            if len(parts) != 1:
                raise ValueError("Usage: /sessions")
            print_session_list(compatible_sessions(agent.workspace, protocol=agent.api_protocol))
        elif command == "/tree":
            if len(parts) > 2:
                raise ValueError("Usage: /tree [session-id]")
            session_id = agent.session_id
            if len(parts) == 2:
                session_id = resolve_session_id(parts[1], agent.workspace, protocol=agent.api_protocol)
                load_session(session_id)  # Import a legacy JSON only when it is selected.
            selected = agent.current_turn_id if session_id == agent.session_id else None
            print_session_tree(
                session_id, get_session_store().list_turns(session_id), selected,
                compatible_sessions(agent.workspace, protocol=agent.api_protocol),
            )
        elif command == "/history":
            if len(parts) > 3:
                raise ValueError("Usage: /history [turn-id] [session-id]")
            session_id = agent.session_id
            if len(parts) == 3:
                session_id = resolve_session_id(parts[2], agent.workspace, protocol=agent.api_protocol)
                load_session(session_id)
            turn_id = parts[1] if len(parts) >= 2 else agent.current_turn_id
            if turn_id is None:
                raise ValueError("No saved turns yet. Use /tree after a conversation.")
            print_session_history(get_session_store().history(session_id, turn_id))
        else:
            if len(parts) not in {2, 3}:
                raise ValueError(f"Usage: {command} <turn-id> [session-id]")
            session_id = agent.session_id
            if len(parts) == 3:
                session_id = resolve_session_id(parts[2], agent.workspace, protocol=agent.api_protocol)
                load_session(session_id)
            await agent.drain_background_skill_tasks()
            if command == "/restore":
                agent.restore_turn(parts[1], session_id=session_id)
            else:
                agent.fork_turn(parts[1], session_id=session_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print_error(str(exc))
    return True


async def _run_repl_session(agent: Agent, reader: _ConsoleInput) -> None:
    """Interactive REPL loop."""

    async def confirm_fn(message: str) -> bool:
        try:
            answer = await reader.read("  Allow? (y/n): ")
            return answer.strip().lower() in {"y", "yes"}
        except EOFError:
            return False

    agent.set_confirm_fn(confirm_fn)

    async def plan_approval_fn(plan_content: str) -> dict:
        print_plan_for_approval(plan_content)
        print_plan_approval_options()
        while True:
            try:
                choice = (await reader.read("  Enter choice (1-4): ")).strip()
            except EOFError:
                return {"choice": "keep-planning"}
            if choice == "1":
                return {"choice": "clear-and-execute"}
            elif choice == "2":
                return {"choice": "execute"}
            elif choice == "3":
                return {"choice": "manual-execute"}
            elif choice == "4":
                try:
                    feedback = (await reader.read("  Feedback (what to change): ")).strip()
                except EOFError:
                    feedback = ""
                return {"choice": "keep-planning", "feedback": feedback or None}
            else:
                print_warning("Invalid choice. Enter 1, 2, 3, or 4.")

    agent.set_plan_approval_fn(plan_approval_fn)

    print_welcome()

    while True:
        print_user_prompt()
        try:
            line = await reader.read()
        except (EOFError, KeyboardInterrupt):
            print_goodbye()
            break

        inp = line.strip()
        if not inp:
            continue
        if inp in ("exit", "quit"):
            print_goodbye()
            break

        # REPL commands
        if await _run_session_command(agent, inp):
            continue
        if agent.permission_mode == "plan" and inp.split(maxsplit=1)[0] in {
            "/skill-create", "/skill-evolve", "/skill-eval", "/skill-feedback", "/extract_now",
        }:
            print_warning("Exit plan mode before writing Skill state or running Skill evaluation.")
            continue
        if inp == "/clear":
            try:
                await agent.drain_background_skill_tasks()
                agent.clear_history()
            except (OSError, ValueError, sqlite3.Error) as exc:
                print_error(str(exc))
            continue
        if inp == "/plan":
            agent.toggle_plan_mode()
            continue
        if inp == "/cost":
            agent.show_cost()
            continue
        if inp == "/compact":
            try:
                await agent.drain_background_skill_tasks()
                await agent.compact()
            except Exception as e:
                print_error(str(e))
            continue
        if inp == "/memory":
            try:
                memories = list_memories()
            except (OSError, RuntimeError, ValueError) as exc:
                print_error(f"Could not read project memory: {exc}")
                continue
            if not memories:
                print_info("No memories saved yet.")
            else:
                print_memory_entries(memories)
            continue
        if inp == "/skills":
            skills = discover_skills()
            if not skills:
                print_info("No skills found. Add skills to .bear/skills/<name>/SKILL.md")
            else:
                print_skill_entries(skills)
            continue
        if inp == "/skill-stats":
            print_info(skill_stats())
            continue
        if inp == "/skill-eval":
            try:
                side_query = agent._build_side_query(max_tokens=2400)
                print_info(await format_online_skill_eval_async(side_query=side_query))
            except Exception as exc:
                print_error(f"Skill evaluation failed: {exc}")
            continue
        if inp == "/extract_now" or inp.startswith("/extract_now "):
            hint = inp[len("/extract_now") :].strip()
            result = await agent.extract_now(hint)
            if result.get("ok"):
                print_info(f"Online Skill extraction result: {result.get('action', 'none')}.")
            else:
                print_error(str(result.get("error") or result))
            continue
        if inp.startswith("/skill-feedback "):
            _, rest = inp.split(" ", 1)
            parts = rest.strip().split(" ", 2)
            if len(parts) < 2:
                print_error("Usage: /skill-feedback <skill-name> <rating> [note]")
                continue
            note = parts[2] if len(parts) > 2 else ""
            record_feedback(parts[0], parts[1], note)
            print_info(f"Recorded feedback for skill: {parts[0]}")
            continue
        if inp.startswith("/skill-evolve "):
            _, rest = inp.split(" ", 1)
            parts = rest.strip().split(" ", 1)
            if len(parts) < 2:
                print_error("Usage: /skill-evolve <skill-name> <durable lesson>")
                continue
            result = evolve_skill(parts[0], parts[1], rationale="Manual REPL evolution", target="active")
            if result.get("ok"):
                agent._refresh_runtime_system_prompt(rebuild_base=True)
                print_info(f"Evolved skill {result.get('skill')} to version {result.get('version')}")
            else:
                print_error(str(result.get("error") or result))
            continue
        if inp.startswith("/skill-create "):
            _, rest = inp.split(" ", 1)
            parts = [part.strip() for part in rest.split("|", 3)]
            if len(parts) < 4 or not all(parts[:4]):
                print_error("Usage: /skill-create <name> | <description> | <when-to-use> | <instructions>")
                continue
            result = create_skill(
                name=parts[0],
                description=parts[1],
                when_to_use=parts[2],
                instructions=parts[3],
                target="project",
                context="inline",
                user_invocable=False,
                evidence="Manual REPL skill creation",
            )
            if result.get("ok"):
                agent._refresh_runtime_system_prompt(rebuild_base=True)
                print_info(f"Created skill {result.get('skill')} at {result.get('file')}")
            else:
                print_error(str(result.get("error") or result))
            continue

        # Skill invocation: /<skill-name> [args]
        if inp.startswith("/"):
            space_idx = inp.find(" ")
            cmd_name = inp[1:space_idx] if space_idx > 0 else inp[1:]
            cmd_args = inp[space_idx + 1:] if space_idx > 0 else ""
            skill = get_skill_by_name(cmd_name)
            if skill and skill.user_invocable:
                print_info(f"Invoking skill: {skill.name}")
                try:
                    if skill.context == "fork":
                        await agent.chat(f'Use the skill tool to invoke "{skill.name}" with args: {cmd_args or "(none)"}')
                    else:
                        result = execute_skill(skill.name, cmd_args)
                        if not result:
                            print_error(f"Unknown skill: {skill.name}")
                            continue
                        await agent.chat(result["prompt"])
                except Exception as e:
                    if "abort" not in str(e).lower():
                        print_error(str(e))
                continue

        # Normal chat
        try:
            await agent.chat(inp)
        except Exception as e:
            if "abort" not in str(e).lower():
                print_error(str(e))


async def run_one_shot(agent: Agent, prompt: str) -> None:
    reader = _ConsoleInput() if sys.stdin.isatty() else None
    if reader is not None:
        async def confirm(message: str) -> bool:
            try:
                return (await reader.read("  Allow? (y/n): ")).strip().lower() in {"y", "yes"}
            except EOFError:
                return False

        agent.set_confirm_fn(confirm)
    if agent.permission_mode == "plan":
        async def plan_only_approval_fn(plan_content: str) -> dict:
            print_plan_for_approval(plan_content)
            return {"choice": "plan-only"}

        agent.set_plan_approval_fn(plan_only_approval_fn)

    try:
        await agent.chat(prompt)
        await agent.drain_background_skill_tasks()
    finally:
        if reader is not None:
            reader.close()
        await agent.aclose()


def main() -> None:
    """CLI 程序入口：准备运行配置，创建 Agent，并按参数选择一次性执行或交互模式。"""
    # 解析命令行参数，例如 --plan、--resume、--model，以及可选的一次性 prompt。
    args = parse_args()

    if args.help:
        # 自定义帮助文本，展示 Bear Code 支持的启动参数和 REPL 内置命令。
        print("""
Usage: bear-code [options] [prompt]

Options:
  --yolo, -y          Skip confirmations for permitted tools (bypassPermissions mode)
  --plan              Plan mode: read-only, describe changes without executing
  --accept-edits      Auto-approve file edits; confirm shell and MCP calls
  --dont-ask          Auto-deny anything needing confirmation (for CI)
  --thinking          Enable thinking when supported by the model
  --model, -m         Model to use (or set MODEL)
  --api-base URL      Override API base URL from CLI or .env
  --api-protocol      Select openai or anthropic (or set API_PROTOCOL)
  --workspace DIR     Select the project to work in
  --trust-project     Load this workspace's .env, MCP and permission configuration
  --migrate-memory-from DIR  Copy legacy memories from the old workspace path
  --resume [ID]       Fork the latest or selected compatible session
  --max-cost USD      Estimated cost limit; requires configured token prices
  --max-turns N       Stop after N agentic turns
  --no-folding        Disable full session folding
  --fold-threshold X  Auto-fold threshold (0 < X < 1, default: 0.70)
  --help, -h          Show this help

REPL commands:
  /clear              Start an empty session
  /sessions           List this project's compatible sessions
  /tree [SESSION]     Show saved turn IDs and the selected turn
  /history [TURN] [SESSION]  Read messages along the path to a turn
  /restore TURN [SESSION]  Restore context; the next input creates a branch
  /fork TURN [SESSION]     Create and switch to an independent branch
  /plan               Toggle plan mode (read-only <-> normal)
  /cost               Show token usage and cost
  /compact            Manually compact conversation
  /memory             List saved memories
  /skills             List available skills
  /skill-stats        Show skill usage and evolution stats
  /skill-eval         Evaluate online skill evolution quality
  /extract_now        Extract the current pending online skill window: /extract_now [hint]
  /skill-feedback     Record feedback: /skill-feedback <skill> <rating> [note]
  /skill-evolve       Evolve a skill: /skill-evolve <skill> <durable lesson>
  /skill-create       Create a skill: /skill-create <name> | <description> | <when-to-use> | <instructions>
  /<skill-name>       Invoke a skill (e.g. /commit "fix types")

Examples:
  python -m agents.main "Summarize this repository"
  python -m agents.main --plan "How would you refactor this?"
  python -m agents.main --max-turns 20 "Implement feature X"
  python -m agents.main --resume
  python -m agents.main
""")
        sys.exit(0)

    if args.workspace is not None:
        try:
            os.chdir(args.workspace)
        except OSError as exc:
            print_error(f"Could not open workspace: {exc}")
            sys.exit(1)
    if args.migrate_memory_from is not None:
        try:
            copied = migrate_legacy_memories(args.migrate_memory_from)
        except (OSError, ValueError) as exc:
            print_error(f"Could not copy legacy memories: {exc}")
            sys.exit(1)
        print_info(f"Copied {copied} legacy memory file(s).")
        return

    _load_env_file(trust_project=args.trust_project)
    permission_mode = _resolve_permission_mode(args)
    model = _clean_env(args.model) or _clean_env(os.environ.get("MODEL")) or _clean_env(os.environ.get("MINI_CLAUDE_MODEL"))
    try:
        resolved_api_base, resolved_api_key, resolved_use_openai = _resolve_api_config(args.api_base, args.api_protocol)
    except ValueError as exc:
        print_error(str(exc))
        sys.exit(1)

    # 没有可用 API key 时无法调用模型，直接提示配置方式并退出。
    if not resolved_api_key:
        print_error(
            "API key is required.\n"
            "  Set APIKEY (+ optional API) in .env for generic config,\n"
            "  or use ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL,\n"
            "  or use OPENAI_API_KEY / OPENAI_BASE_URL."
        )
        sys.exit(1)

    if not model:
        print_error("Model name is required. Set MODEL or use --model.")
        sys.exit(1)

    protocol = "openai" if resolved_use_openai else "anthropic"
    try:
        agent = Agent(
            permission_mode=permission_mode,
            model=model,
            thinking=args.thinking,
            max_cost_usd=args.max_cost,
            max_turns=args.max_turns,
            api_protocol=protocol,
            api_base=resolved_api_base if resolved_use_openai else None,
            anthropic_base_url=resolved_api_base if not resolved_use_openai else None,
            api_key=resolved_api_key,
            enable_folding=not args.no_folding,
            auto_compact_threshold=args.fold_threshold,
            trust_project=args.trust_project,
        )
    except (OSError, ValueError) as exc:
        print_error(str(exc))
        sys.exit(1)

    if args.resume:
        try:
            session_id = (
                get_latest_session_id(agent.workspace, protocol=protocol) if args.resume == "latest"
                else resolve_session_id(args.resume, agent.workspace, protocol=protocol)
            )
            session = load_session(session_id) if session_id else None
            if session:
                agent.restore_session(session)
            else:
                print_info("No completed compatible session found for this workspace.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            print_error(str(exc))
            sys.exit(1)

    # 如果命令行后面带了普通文本参数，就拼成一次性 prompt；否则进入交互式 REPL。
    prompt = " ".join(args.prompt) if args.prompt else None

    try:
        if prompt:
            asyncio.run(run_one_shot(agent, prompt))
        else:
            asyncio.run(run_repl(agent))
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(130)
    except Exception as exc:
        print_error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
