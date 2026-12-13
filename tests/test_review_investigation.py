from contextlib import asynccontextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agents.model_adapter import AnthropicAdapter
from repo_agent.runtime import Run, _redact_snapshot
from repo_agent.review_judge import _Scorer, _verdicts, _decode_score, SYSTEM
from repo_agent.investigation import inspect_python, review_leads
from repo_agent.workspace import Repository, git
from repo_agent.review import Review, paired_outputs
from agents.tool_schemas import ReviewDiffArgs
from repo_agent.review_judge import judge_directory, semantic_score
from repo_agent.runtime import write_json
from test_formal_evaluation import _benchmark_fixture


class Sources:
    def __init__(self, source):
        self.files = {"src.py": source}

    def source_lines(self, commit, path, **kwargs):
        return self.files[path].replace("consume", commit).splitlines()

    def python_paths_containing(self, commit, name):
        return (path for path, code in self.files.items() if name in code)


class DataUses(unittest.TestCase):
    def test_leads_follow_assignment_until_rebound_in_same_scope(self):
        source = """class Parent:
    def run(self):
        action = self.handler
        if action:
            action()
        action = other
        action()
class Child(Parent):
    def configure(self, callback):
        self.handler = callback
"""
        leads = review_leads(Sources(source), "new", "src.py", [[10, 10]])
        self.assertEqual(leads[0]["read"]["scope"], "Parent.run")
        self.assertEqual([x["line"] for x in leads[0]["uses"]], [4, 5])
        self.assertFalse(review_leads(Sources(source), "new", "src.py", [[6, 6]]))

    def test_protocol_and_exception_candidates_are_scoped_to_changes(self):
        repo = Sources("class Reader:\n    def __iter__(self):\n        try:\n            yield next(self.data)\n"
                       "        except ValueError:\n            return")
        leads = review_leads(repo, "new", "src.py", [[4, 4]])
        self.assertEqual({x["kind"] for x in leads}, {"protocol", "exception_boundary"})
        self.assertEqual(review_leads(repo, "new", "src.py", [[1, 1]]), [])
        self.assertEqual(review_leads(Sources("bad syntax"), "new", "src.py", [[1, 1]]), [])

    def test_probe_rows_use_exact_labels_and_drop_ambiguous_values(self):
        def result(text):
            return dict(outcome="completed", output=text, exit_code=0, shortened=False)
        observations = {"base": result("a -> 1\nb -> 2\nc -> 3\nc -> 4\nd -> 5"),
                        "head": result("c -> 4\nb -> 22\na -> 1\ne -> 55")}
        self.assertEqual(paired_outputs(observations), [{"input":"b","base":"2","head":"22"}])
        observations["base"]["shortened"] = True
        self.assertFalse(paired_outputs(observations))

    def test_invalid_input_is_diagnostic_only(self):
        block = {"name": "submit_review", "id": "test", "input": {}}
        call = AnthropicAdapter._tool_call(block, ['{"password":"example", "findings":'])
        self.assertIsNone(call.arguments)
        self.assertTrue(call.parse_error)
        self.assertNotIn("example", _redact_snapshot(call.invalid_input, ""))
        self.assertEqual(block["input"], {})

    def test_git_sides_ignore_working_copy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            git(root, "init", "--template=")
            git(root, "config", "user.name", "Test")
            git(root, "config", "user.email", "test@example.invalid")
            path = root / "state.py"
            for name in ("before", "after", "uncommitted"):
                path.write_text(f"class State:\n    def set(self, value): self.data = value\n"
                                f"    def {name}(self): return self.data\n", encoding="utf-8")
                if name != "uncommitted":
                    git(root, "add", ".")
                    git(root, "commit", "-qm", name)
            repo = Repository(root)
            review = Review(repo, repo.commit("HEAD~1"), repo.commit("HEAD"))
            for side, method in (("old", "before"), ("new", "after")):
                args = ReviewDiffArgs(path=path.name, side=side, source_line=2, definition=True)
                result = json.loads(review._source_window(path.name, args).text)
                self.assertEqual(result["side"], side)
                self.assertEqual(result["data_references"][0]["scope"], "State." + method)

    def test_revision_and_receivers(self):
        repo = Sources("""class Child(Parent):
    def set(self, value):
        self.item = value
    def consume(self, other):
        print(other.item)
        return self.item
    def clear(self):
        del self.item
class Unrelated:
    def read(self):
        return self.item
""")
        repo.files["parent.py"] = "class Parent:\n    def load(self): return self.item"
        for commit in ("old", "new"):
            info = inspect_python(repo, commit, "src.py", 3, references=True)
            refs = [x for x in info["data_references"] if x["symbol"] == "self.item"]
            self.assertEqual(refs[0]["scope"], "Child." + commit)
            self.assertEqual(refs[0]["line"], 6)
            self.assertEqual({x["access"] for x in refs}, {"read", "write", "delete"})
            self.assertTrue(all(x["candidate"] for x in refs))
            self.assertEqual({x["scope"] for x in refs}, {"Child.set", "Child.clear", "Child."+commit, "Parent.load"})
            self.assertTrue(any(x["path"] == "parent.py" for x in refs))

    def test_local_scope_limits_and_augassign(self):
        source = "def f():\n    count = 0\n    count += 1\n    return count\ndef g():\n    return count"
        refs = inspect_python(Sources(source), "new", "src.py", 2, references=False)["data_references"]
        self.assertEqual({r["scope"] for r in refs}, {"f"})
        uses = inspect_python(Sources("def f():\n    obj = make()\n    return obj.method()"),
                              "new", "src.py", 2, references=False)["data_references"]
        self.assertTrue(any(u["symbol"] == "obj" and u["line"] == 3 for u in uses))
        self.assertEqual({r["access"] for r in refs if r["line"] == 3}, {"read", "write"})
        info = inspect_python(Sources(source.replace("    return count\ndef", ("    use(count) #" + "x"*400 + "\n")*40 + "def")),
                              "new", "src.py", 2, references=False)
        self.assertTrue(info["data_references_limited"])
        self.assertLessEqual(len(info["data_references"]), 12)
        self.assertLessEqual(max(len(r["source"]) for r in info["data_references"]), 160)


class FakeJudge:
    key, timeout = "sk-private-secret-12345", 2

    def __init__(self, replies):
        self.replies, self.inputs = iter(replies), []

    def describe(self):
        return {"model": "offline"}

    @asynccontextmanager
    async def skill_query(self, workspace, run):
        async def query(system, payload):
            self.inputs.append((system, payload))
            return next(self.replies)
        yield query


class Scoring(unittest.IsolatedAsyncioTestCase):
    async def test_only_a_single_complete_fence_can_be_unwrapped(self):
        doc = '{"verdicts":[{"finding_id":"r","verdict":"incorrect","introduced_by_change":false,"reason":"no change"}]}'
        wrapped = "```json\n" + doc + "\n```"
        for invalid in ("comment\n" + wrapped, wrapped + wrapped, wrapped + "\ncomment", doc + doc):
            with self.assertRaises(ValueError):
                _decode_score(invalid)
        with TemporaryDirectory() as tmp:
            model = FakeJudge([wrapped])
            run = Run(Path(tmp), "review_judge")
            answer = await _Scorer(run, model, 2).ask("input", {}, SYSTEM,
                                                       lambda data: _verdicts(data, {"r"}, {"r": 0}), {"r"})
            self.assertEqual(answer["r"]["verdict"], "incorrect")
            self.assertEqual(len(model.inputs), 1)
            self.assertEqual(json.loads((run.path/"input-response-1.json").read_text())["raw"], wrapped)

    async def test_one_format_retry_obeys_budget(self):
        valid = json.dumps({"verdicts": [dict(finding_id="r", verdict="correct",
                                               introduced_by_change=True, reason="trigger confirmed")]})
        with TemporaryDirectory() as tmp:
            for limit in (1, 2):
                run = Run(Path(tmp), "review_judge")
                model = FakeJudge(['{"verdicts":[{}]}', valid])
                scorer = _Scorer(run, model, limit)
                answer = await scorer.ask("input", {}, SYSTEM,
                                           lambda data: _verdicts(data, {"r"}, {"r": 0}), {"r"})
                self.assertEqual(len(model.inputs), limit)
                self.assertEqual("r" in answer, limit == 2)
                self.assertIn("ValidationError", (run.path/"input-response-1.json").read_text())

    def test_matching(self):
        def pair(fid, gold, label="same"):
            return dict(finding_id=fid, expected_index=gold, relation=label, reason="explanation")
        score = semantic_score(["a","b","c","d"], 2, [pair("a",0), pair("a",1), pair("b",0),
                               pair("c",0), pair("d",1,"different")])
        self.assertEqual((score["tp"],score["fp"],score["fn"]), (2,2,0))
        self.assertEqual(len({m["finding"] for m in score["matches"]}), 2)
        self.assertEqual({m["finding"] for m in score["matches"]}, {"a","b"})

    async def test_invalid_judge_and_semantic_isolation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, data = _benchmark_fixture(root)
            case = next(c for c in data["reviews"] if c["expected"])
            expected = case["expected"][0]
            expected.update(trigger="GOLD_ONLY", base_behavior="accept", head_behavior="reject")
            directory = manifest.parent
            write_json(directory / "manifest.json", data)
            write_json(directory / "evaluation.json", dict(status="complete", mode="eval", split="benchmark",
                       cases=[dict(id=case["id"], mode="review", group="baseline", status="complete", artifact="r")]))
            (directory/"r").mkdir()
            write_json(directory/"r"/"review.json", dict(kind="repository-review", version=1, status="complete",
                       repo=str(directory/case["repo"]), base=case["base"], head=case["head"],
                       findings=[dict(id="R001",path="commands.py",line=2,side="new",title="exit",
                                      evidence="exit",impact="exit")]))
            for label in ("different", "uncertain"):
                judge = FakeJudge(["malformed " + FakeJudge.key, '{"verdicts":[{}]}',
                                   json.dumps({"pairs":[dict(finding_id="R001",expected_index=0,
                                              relation=label,reason="different trigger")]})])
                out, report = await judge_directory(directory, root, model=judge, semantic_gold=True)
                self.assertEqual(len(judge.inputs), 3)
                self.assertNotIn("GOLD_ONLY",str(judge.inputs[:2]))
                self.assertIn("GOLD_ONLY",str(judge.inputs[2]))
                row = report["cases"][0]
                self.assertTrue(row["judgments"][0]["unjudged"])
                self.assertEqual(row["gold"]["tp"],1)
                self.assertEqual(row["semantic_gold"]["tp"],0)
                self.assertEqual(bool(row["semantic_gold"]["pending"]), label=="uncertain")
                if label == "uncertain":
                    self.assertIsNone(row["semantic_gold"]["fp"])
                    self.assertIsNone(report["groups"]["baseline"]["semantic_gold"]["recall"])
                logs = "".join(p.read_text(encoding="utf-8") for p in out.glob("*.json*"))
                self.assertNotIn(FakeJudge.key, logs)
                for marker in ("JSONDecodeError","ValidationError","malformed"):
                    self.assertIn(marker, logs)
