from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from .runtime import write_json
from .workspace import Repository, git


def build_demo(output: Path) -> Path:
    root = output.resolve() / f"exit-demo-{uuid4().hex[:12]}"
    path = root / "example repo"
    path.mkdir(parents=True)
    git(path, "init", "--template=", "--initial-branch=main")
    git(path, "config", "user.name", "BearCode demo")
    git(path, "config", "user.email", "demo@example.invalid")
    (path / "tests").mkdir()
    (path / "tests" / "test_commands.py").write_text(
        'from commands import should_exit\n\n'
        'def test_accepts_exit():\n    assert should_exit("exit")\n\n'
        'def test_accepts_quit():\n    assert should_exit("quit")\n', encoding="utf-8", newline="\n",
    )
    (path / "README.md").write_text("# Command demo\n\nThe commands `exit` and `quit` must remain compatible.\n", encoding="utf-8")
    commands = path / "commands.py"

    def commit(tokens: str, message: str) -> str:
        commands.write_text(f"def should_exit(text):\n    return text.strip() in {tokens}\n", encoding="utf-8", newline="\n")
        git(path, "add", "--all")
        git(path, "commit", "-qm", message)
        return Repository(path).commit("HEAD")

    base = commit('{"exit", "quit"}', "Support the existing exit commands")
    broken = commit('{"quit", "/quit"}', "Add a slash command")
    git(path, "checkout", "--detach", base)
    clean = commit('{"exit", "quit", "/quit"}', "Add a compatible slash command")

    tests = [
        "from commands import should_exit", "", "def test_exit_with_whitespace():", '    assert should_exit("  exit  ")',
        "", "def test_keeps_slash_command():", '    assert should_exit("/quit")',
    ]
    test_patch = (
        "diff --git a/tests/test_extra.py b/tests/test_extra.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/tests/test_extra.py\n"
        f"@@ -0,0 +1,{len(tests)} @@\n" + "".join("+" + line + "\n" for line in tests)
    )
    (root / "held-out.patch").write_text(test_patch, encoding="utf-8", newline="\n")
    manifest = root / "cases.json"
    write_json(manifest, {
        "name": "BearCode exit command example", "kind": "development",
        "reviews": [
            {"id": "missing-exit", "repo": path.name, "base": base, "head": broken,
             "source": "Local practice fixture", "focus": "Review behavior and backward compatibility for existing commands.",
             "expected": [{"path": "commands.py", "start_line": 2, "end_line": 2, "any_terms": ["exit"]}]},
            {"id": "preserved-exit", "repo": path.name, "base": base, "head": clean,
             "source": "Local practice fixture", "focus": "Review behavior and backward compatibility for existing commands.",
             "expected": []},
        ],
        "fixes": [
            {"id": "restore-exit", "repo": path.name, "commit": broken, "base": base, "source": "Local practice fixture",
             "issue": "The existing `exit` command stopped working. Restore backwards compatibility and keep `quit` and `/quit`.",
             "fail_to_pass": ["tests/test_commands.py::test_accepts_exit"],
             "pass_to_pass": ["tests/test_commands.py::test_accepts_quit"],
             "grade_fail_to_pass": ["tests/test_extra.py::test_exit_with_whitespace"],
             "grade_pass_to_pass": ["tests/test_extra.py::test_keeps_slash_command"], "test_patch": "held-out.patch"},
        ],
    })
    return manifest
