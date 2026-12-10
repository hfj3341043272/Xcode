from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agents.online_skill_evolution import OnlineSkillCandidate, maintain_online_skill_candidate
from agents.skill_evolution import checklist_rules, revise_checklist
from agents.skills import load_skill_file, route_review_skill
from repo_agent.evaluation import _load_manifest


_SKILL = "---\nname: code_review\nversion: 1.0.0\n---\n\n## Checks\n\n- Check the public callers.\n"


class SkillRuleTests(unittest.IsolatedAsyncioTestCase):
    def test_rule_can_be_refined_added_by_category_and_retired(self):
        target = checklist_rules(_SKILL)[0]["id"]
        refined, version, changes = revise_checklist(
            _SKILL, action="refine", target=target, rules=["Check one caller outside the changed workflow."],
        )
        self.assertEqual(version, "1.0.1")
        self.assertEqual(changes[0]["before"]["id"], target)
        self.assertIn("Check the public callers.", _SKILL)
        self.assertNotIn("Check the public callers.", refined)
        updated, _, added = revise_checklist(
            refined, action="add", rules=["Compare values at the rounding threshold."], category="numeric_boundary",
        )
        self.assertIn("### Numerical precision and boundaries", updated)
        retired, _, removal = revise_checklist(updated, action="retire", target=added[0]["after"]["id"], rules=[])
        self.assertNotIn("rounding threshold", retired)
        self.assertEqual(removal[0]["before"], added[0]["after"])

    def test_duplicate_and_conflicting_rules_are_not_added(self):
        duplicate, version, changes = revise_checklist(_SKILL, action="add", rules=[" check  the public callers"])
        self.assertEqual((duplicate, version, changes), (_SKILL, "1.0.0", []))
        with self.assertRaisesRegex(ValueError, "conflicts with an existing rule"):
            revise_checklist(_SKILL, action="add", rules=["Do not check the public callers."])
        with self.assertRaisesRegex(ValueError, "identify exactly one"):
            revise_checklist(_SKILL, action="refine", target="invalid", rules=["Check the callers."])

    def test_specialized_rule_routing_respects_scope_and_merge_keeps_the_first_id(self):
        numeric, _, changes = revise_checklist(_SKILL, action="add", category="numeric_boundary",
                                               rules=["Check an input above the overflow boundary.",
                                                      "Check the numeric conversion when it crosses the same boundary."])
        first, second = [change["after"]["id"] for change in changes]
        merged, _, _ = revise_checklist(numeric, action="merge", target=first, merge_from=[second],
                                       rules=["Compare the converted input on either side of the overflow boundary."])
        self.assertIn(first, {rule["id"] for rule in checklist_rules(merged)})
        self.assertNotIn(second, {rule["id"] for rule in checklist_rules(merged)})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "SKILL.md"
            path.write_text(merged, encoding="utf-8")
            skill = load_skill_file(path)
            prompt, selected = route_review_skill(skill, "numeric overflow", "def change(): pass")
            self.assertIn(first, prompt)
            self.assertEqual([rule["id"] for rule in selected], [first])
            self.assertEqual(route_review_skill(skill, "async cancellation", "")[1], [])

    async def test_maintainer_can_refine_a_referenced_rule_or_flag_a_conflict(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "SKILL.md"
            path.write_text(_SKILL, encoding="utf-8")
            skill = load_skill_file(path)
            candidate = OnlineSkillCandidate("code_review", "Callers", instructions="Check a second caller.")
            target = checklist_rules(_SKILL)[0]["id"]

            async def refine(system: str, payload: str) -> str:
                self.assertEqual(json.loads(payload)["rule_entries"][0]["id"], target)
                return json.dumps({"action": "refine", "target_skill": "code_review", "rule_id": target,
                                   "replacement": "Check a caller outside the intended change."})

            result = await maintain_online_skill_candidate(candidate=candidate, side_query=refine, skill=skill)
            self.assertEqual(result["change"]["target"], target)
            self.assertEqual(result["action"], "refine")

            async def conflict(system: str, payload: str) -> str:
                return json.dumps({"action": "conflict", "reason": "Existing check has incompatible scope."})

            refused = await maintain_online_skill_candidate(candidate=candidate, side_query=conflict, skill=skill)
            self.assertEqual(refused["action"], "conflict")
            self.assertNotIn("change", refused)

    def test_skill_benchmarks_meet_the_case_floor_and_have_disjoint_revisions(self):
        directory = Path(__file__).resolve().parents[1] / "repo_agent" / "benchmarks"
        dev = _load_manifest(directory / "skill-development.json")
        val = _load_manifest(directory / "skill-validation.json")
        held = _load_manifest(directory / "skill-holdout.json")
        self.assertEqual((dev.split, val.split, held.split), ("development", "validation", "holdout"))
        cases = dev.reviews + val.reviews + held.reviews
        self.assertFalse(dev.fixes or val.fixes or held.fixes)
        self.assertEqual(len(cases), len({case.head for case in cases}))
        self.assertTrue(all(case.reproduction is not None for case in cases))
        self.assertGreaterEqual(sum(bool(case.expected) for case in dev.reviews + val.reviews), 8)
        self.assertGreaterEqual(sum(not case.expected for case in dev.reviews + val.reviews), 4)
