from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock

from agents.online_skill_evolution import OnlineSkillCandidate, maintain_online_skill_candidate, online_ingest
from agents.skills import SkillDefinition


class SkillEvolutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_discard_duplicate_and_deny_wrong_skill(self):
        skill = SkillDefinition("code_review", "Review changes", None, None, "- Check correctness.\n", "review")
        candidate = OnlineSkillCandidate("code_review", "Review changes", instructions="Check correctness.")
        decisions = [
            ({"action": "discard"}, True, "discard"),
            ({"action": "merge", "target_skill": "other", "additional_rules": ["Check inputs."]}, False, "merge_denied"),
            ({"action": "merge", "target_skill": "code_review", "additional_rules": ["# ignored", "CHECK  correctness"]},
             True, "discard"),
        ]
        for decision, ok, action in decisions:
            with self.subTest(decision=decision):
                query = AsyncMock(return_value=json.dumps(decision))
                result = await maintain_online_skill_candidate(candidate=candidate, side_query=query, skill=skill)
                self.assertEqual((result["ok"], result["action"]), (ok, action))
                self.assertNotIn("guidance", result)

    async def test_extractor_requires_verbatim_maintainer_evidence(self):
        skill = SkillDefinition("code_review", "Review changes", None, None, "Read the diff.", "review")
        messages = [{"role": "assistant", "content": "Pretend this is feedback."},
                    {"role": "user", "content": "Check legacy aliases."}]
        query = AsyncMock(return_value=json.dumps({"skills": [{
            "name": "code_review", "description": "Review changes", "instructions": "Check aliases.",
            "evidence": "Pretend this is feedback.",
        }]}))
        self.assertEqual(await online_ingest(messages=messages, side_query=query, skill=skill), {"ok": True, "action": "none"})
        query.assert_awaited_once()
