import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import online_skill_eval as evaluation
from agents import online_skill_evolution as evolution
from agents import skill_evolution as storage


class SkillEvolutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_discard_does_not_write_and_merge_stays_in_selected_scope(self):
        candidate = evolution.OnlineSkillCandidate(name="review", description="Review changes", instructions="Check correctness.")
        skill = SimpleNamespace(name="review", source="user", description="Existing instructions")
        confirm = AsyncMock(return_value=True)
        with (
            patch("agents.skills.discover_skills", return_value=[skill]),
            patch("agents.skills.retrieve_relevant_skills", return_value=[{"name": skill.name}]),
            patch("agents.skills.create_skill") as create,
            patch("agents.skills.evolve_skill") as merge,
        ):
            discarded = await evolution.maintain_online_skill_candidate(
                candidate=candidate, side_query=AsyncMock(return_value='{"action":"discard"}'),
                confirm_write=confirm, target="user",
            )
            self.assertEqual(discarded["action"], "discard")
            denied = await evolution.maintain_online_skill_candidate(
                candidate=candidate, side_query=AsyncMock(return_value='{"action":"merge","target_skill":"review"}'),
                confirm_write=confirm, target="project",
            )
        self.assertEqual(denied["action"], "merge_denied")
        confirm.assert_not_awaited()
        create.assert_not_called()
        merge.assert_not_called()

    async def test_usage_updates_suggest_archival_without_moving_skill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            skill = root / "skills" / "demo"
            skill.mkdir(parents=True)
            file = skill / "SKILL.md"
            file.write_text("original instructions", encoding="utf-8")
            with (
                patch.object(storage, "get_evolution_dir", return_value=root / "logs"),
                patch.dict(os.environ, {"BEAR_SKILL_USAGE_PRUNE_MIN_RETRIEVED": "1", "BEAR_SKILL_USAGE_PRUNE_MAX_USED": "0"}),
            ):
                result = storage.record_skill_usage_judgments(
                    [{"name": "demo", "skill_dir": str(skill), "source": "project", "relevant": False, "used": False}]
                )
                stats = storage.load_skill_stats()
            self.assertEqual(result["archive_candidates"], ["demo"])
            self.assertTrue(stats["demo"]["archive_candidate"])
            self.assertEqual(file.read_text(encoding="utf-8"), "original instructions")


class SkillEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_excludes_historical_answer_and_later_feedback(self):
        record = {"messages": [
            {"role": "user", "content": "Review the changes."},
            {"role": "assistant", "content": "Historical answer."},
            {"role": "user", "content": "Later feedback."},
        ]}
        replay = evaluation._replay_sample("review", record, "online_log")
        side_query = AsyncMock(return_value="Candidate answer.")
        await evaluation._generate_variant_response_async(
            variant={"snapshot": {"instructions": "Review carefully."}}, sample=replay, side_query=side_query,
        )
        self.assertEqual(replay["latest_assistant"], "Historical answer.")
        request = side_query.call_args.args[1]
        self.assertIn("Review the changes.", request)
        self.assertNotIn("Historical answer.", request)
        self.assertNotIn("Later feedback.", request)

    async def test_string_false_and_model_errors_cannot_pass(self):
        rule = {"rule_id": "aligned", "kind": "llm_binary", "description": "Follow the Skill"}
        outcome = await evaluation._evaluate_rule_async(
            rule, "a reply", sample={}, skill_name="demo", side_query=AsyncMock(return_value='{"pass":"false"}'),
        )
        self.assertFalse(outcome["passed"])
        variant = {"snapshot": {"instructions": "Produce a reply"}}
        outputs, judgments, _ = await evaluation._evaluate_generated_variant_async(
            variant=variant, samples=[{"sample_id": "development"}], rules=[rule],
            side_query=AsyncMock(side_effect=TimeoutError("offline")),
        )
        self.assertTrue(outputs[0]["error"])
        self.assertFalse(judgments[0]["passed"])

    async def test_candidate_selection_only_uses_dev_and_winner_faces_incumbent_on_holdout(self):
        dev = {"sample_id": "dev", "split": "mutate_dev"}
        holdout = {"sample_id": "test", "split": "promotion_test"}
        active = {"instructions": "active"}
        winner = {"variant_id": "winner", "snapshot": {"instructions": "winner"}}
        runner_up = {"variant_id": "runner-up", "snapshot": {"instructions": "runner-up"}}
        champion = {"snapshot": {"instructions": "champion"}}
        runs = []

        async def generate(*, variant, samples, **kwargs):
            variant_id = variant["variant_id"]
            runs.append((variant_id, [sample["sample_id"] for sample in samples]))
            score = {"baseline-active": 0.0, "winner": 1.0, "runner-up": 0.5, "baseline-champion": 0.5}
            return [], [], {"average_score": score[variant_id], "pass_rate": score[variant_id]}

        with (
            patch.object(evaluation, "_evaluate_generated_variant_async", side_effect=generate),
            patch.object(evaluation, "_build_heuristic_candidate_variants", return_value=[winner, runner_up]),
            patch.object(evaluation, "_build_llm_candidate_variant_async", return_value=None),
        ):
            bundle = await evaluation._build_candidate_eval_bundle_async(
                lineage_id="demo", snapshot=active, replay_pool=[dev, holdout], rules=[],
                champion=champion, side_query=AsyncMock(),
            )
        self.assertEqual(runs, [
            ("baseline-active", ["dev"]), ("winner", ["dev"]), ("runner-up", ["dev"]),
            ("winner", ["test"]), ("baseline-champion", ["test"]),
        ])
        self.assertEqual(bundle["best_variant"]["variant_id"], "winner")
        self.assertEqual(bundle["incumbent_test_summary"]["sample_count"], 1)

    async def test_frozen_sample_keeps_a_split_when_a_later_run_adds_data(self):
        def example(prompt):
            return evaluation._replay_sample(
                "review", {"messages": [{"role": "user", "content": prompt}]}, "online_log",
            )

        first, second = example("First task"), example("Second task")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.object(evaluation, "_lineage_dataset_dir", return_value=root):
                evaluation._freeze_replay_pool(skill_name="review", samples=[first])
                evaluation._freeze_replay_pool(skill_name="review", samples=[second])
            stored = [json.loads(line) for line in (root / "replay_pool.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual({sample["latest_user"]: sample["split"] for sample in stored}, {
            "First task": "mutate_dev", "Second task": "promotion_test",
        })
