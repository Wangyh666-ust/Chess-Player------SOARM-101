"""Check the policy callback protocol without running an expert or physics."""

import unittest
from types import SimpleNamespace

from manipulation.rollout import RolloutEnv, run_policy
from simulation.evaluation.physical import score_transfer
from manipulation.tests.test_simulation import evidence_fixture, CRITERIA


class FakeEnv:
    def reset(self):
        self.done = False
        self.reason = None
        self.count = 0
        return {"state": [0]}

    def step(self, action):
        self.count += 1
        self.done = self.count == 3
        self.reason = "time_limit" if self.done else None
        return {"state": [self.count]}, self.done, {}

    def score(self):
        return {"stop_reason": self.reason, "steps": self.count}


class RolloutTests(unittest.TestCase):
    def test_policy_receives_updated_observations_and_timeout(self):
        seen = []

        def policy(observation):
            seen.append(observation["state"][0])
            return {}

        report = run_policy(FakeEnv(), policy)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(report["stop_reason"], "time_limit")

    def test_policy_can_stop_without_a_fabricated_action(self):
        report = run_policy(FakeEnv(), lambda observation: None)
        self.assertEqual(report, {"stop_reason": "policy_stop", "steps": 0})

    def test_execution_fault_survives_raw_evidence_export(self):
        env = FakeEnv()

        def invalid_action(observation):
            raise ValueError("invalid action")

        with self.assertRaisesRegex(ValueError, "invalid action"):
            run_policy(env, invalid_action)

        self.assertTrue(env.done)
        self.assertEqual(env.reason, "execution_error")
        evidence = evidence_fixture()
        env.world = SimpleNamespace(case={
            "target_key": evidence["task"]["piece_id"],
        }, dt=evidence["dt_s"])
        env.context = dict(
            source_square=evidence["task"]["source_square"],
            destination_square=evidence["task"]["destination_square"],
            source_xyz_m=evidence["source_xyz"], destination_xyz_m=evidence["destination_xyz"],
        )
        env.home_q, env.rows = evidence["home_q"], evidence["rows"]
        saved = RolloutEnv.evidence(env)
        self.assertEqual(saved["execution_error"], "ValueError: invalid action")
        self.assertIsNone(score_transfer(saved, CRITERIA)["complete_transfer_success"])
