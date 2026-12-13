from __future__ import annotations

from contextlib import redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from repo_agent.__main__ import main
from repo_agent.demo import build_demo


class TerminalTests(unittest.TestCase):
    def test_gbk_terminal_uses_an_encodable_prompt(self):
        with TextIOWrapper(BytesIO(), encoding="gbk") as output:
            with patch("builtins.input", return_value="0"), redirect_stdout(output):
                self.assertEqual(main([]), 0)
            output.flush()
            self.assertIn("BearCode >", output.buffer.getvalue().decode("gbk"))

    def test_review_report_can_be_used_for_fix_in_the_same_terminal(self):
        review_dir = Path("runs/review")
        fix_dir = Path("runs/fix")
        review = {
            "status": "complete", "files_reviewed": ["commands.py"], "files_unchecked": [],
            "findings": [{"id": "R001", "path": "commands.py", "line": 2, "title": "旧命令失效"}],
        }
        fix = {"status": "complete", "verification": [{"outcome": "passed"}], "patch_sha256": "example"}
        steps = [
            "1", "sample repository", "", "", "检查旧命令", "bear-pytest",
            "/fix", "2", "", "", "tests/test_cli.py::test_old", "", "tests/test_cli.py::test_new", "", "local",
            "exit",
        ]
        output = StringIO()
        runner = AsyncMock(side_effect=[(review_dir, review), (fix_dir, fix)])
        with patch("repo_agent.__main__._run", runner), patch("builtins.input", side_effect=steps), redirect_stdout(output):
            self.assertEqual(main([]), 0)

        first, second = (call.args[0] for call in runner.await_args_list)
        self.assertEqual((first.command, first.repo, first.base, first.focus),
                         ("review", Path("sample repository"), "HEAD~1", "检查旧命令"))
        self.assertEqual(first.review_image, "bear-pytest")
        self.assertEqual((second.command, second.review, second.finding),
                         ("fix", review_dir / "review.json", "R001"))
        self.assertEqual(second.fail_to_pass, ["tests/test_cli.py::test_old"])
        self.assertEqual(second.pass_to_pass, ["tests/test_cli.py::test_new"])
        self.assertTrue(second.local_tests)
        self.assertIn("旧命令失效", output.getvalue())
        self.assertIn("patch.diff", output.getvalue())

    def test_demo_only_prepares_files_and_evaluation_selects_one_case(self):
        report = {"status": "complete", "cases": [
            {"id": "missing-exit", "mode": "review", "status": "complete", "tp": 1, "fp": 0, "fn": 0}
        ]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_demo(root)
            output = StringIO()
            runner = AsyncMock(return_value=(root / "eval", report))
            steps = ["/demo", "3", "", "missing-exit", "", "", "", "0"]
            with (
                patch("repo_agent.terminal.build_demo", return_value=manifest),
                patch("repo_agent.__main__._run", runner),
                patch("builtins.input", side_effect=steps),
                redirect_stdout(output),
            ):
                self.assertEqual(main([]), 0)
            runner.assert_awaited_once()
            args = runner.await_args.args[0]
            self.assertEqual((args.command, args.cases, args.case_ids, args.review_group, args.max_turns),
                             ("eval", manifest, ["missing-exit"], ["baseline"], 4))
            self.assertIn("示例已生成", output.getvalue())
            self.assertIn("命中 1", output.getvalue())
