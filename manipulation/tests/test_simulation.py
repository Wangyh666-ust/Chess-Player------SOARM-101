"""Offline scorer boundary tests; fixtures are not physical performance trials."""

import json
import math
from pathlib import Path
import unittest
from types import SimpleNamespace

from manipulation.collect_demos import DemoRecorder

from simulation.evaluation.physical import score_transfer

CRITERIA = json.loads(
    (Path(__file__).parents[2] / "simulation/evaluation/criteria.json").read_text()
)


def evidence_fixture():
    """Construct an explicit lift, supported release, settle and home sequence."""

    rows = []
    phases = (
        ["home"] * 4
        + ["lift"] * 2
        + ["support"] * 2
        + ["open"]
        + ["settle_board"] * 6
        + ["ready"]
    )

    for index, phase in enumerate(phases):
        position = [0.0, 0.0, 0.01]

        if phase == "lift":
            position[2] = 0.03
        elif phase not in ("home", "lift"):
            position[0] = 0.025

        rows.append(
            {
                "step": index + 1,
                "time_s": (index + 1) * 0.1,
                "phase": phase,
                "pieces": {
                    "pawn": {"pos": position, "quat": [0.0, 0.0, 0.0, 1.0]},
                    "rook": {"pos": [0.1, 0.0, 0.01], "quat": [0.0, 0.0, 0.0, 1.0]},
                },
                "state": [0.0] * 6,
                "support_N": 0.0 if phase == "lift" else 0.02,
                "forbidden_contact_N": 0.0,
                "jaw_forces_N": [0.02, 0.02],
                "jaw_gaps_m": [0.0, 0.0],
                "tcp_z_m": 0.1,
                "robot_target_gap_m": 0.01,
            }
        )

    return {
        "rows": rows,
        "task": {"piece_id": "pawn", "source_square": "e2", "destination_square": "e3"},
        "dt_s": 0.1,
        "home_q": [0.0] * 5,
        "source_xyz": [0.0, 0.0, 0.01],
        "destination_xyz": [0.025, 0.0, 0.01],
        "execution_error": None,
        "reset_events": [],
    }


class PhysicalTests(unittest.TestCase):
    def test_complete_and_placement_without_return(self):
        evidence = evidence_fixture()

        self.assertTrue(score_transfer(evidence, CRITERIA)["complete_transfer_success"])

        evidence["rows"].pop()

        result = score_transfer(evidence, CRITERIA)

        self.assertTrue(result["placement_success"])
        self.assertFalse(result["complete_transfer_success"])

    def test_unrounded_position_boundary(self):
        for error, expected in ((0.002999, True), (0.003, True), (0.003043153, False)):
            with self.subTest(error=error):
                evidence = evidence_fixture()

                # Use an orthogonal component to avoid adding/subtracting .025.
                for row in evidence["rows"]:
                    if row["phase"] in ("settle_board", "ready"):
                        row["pieces"]["pawn"]["pos"][1] = error

                self.assertEqual(
                    score_transfer(evidence, CRITERIA)["placement_success"], expected
                )

    def test_tilt_home_and_clearance_bounds(self):
        for field, value, expected in (
            ("tilt", 9.99, True),
            ("tilt", 10.01, False),
            ("home", 2.0, True),
            ("home", 2.01, False),
            ("clearance", 0.0005, True),
            ("clearance", 0.00049, False),
        ):
            with self.subTest(field=field, value=value):
                evidence = evidence_fixture()
                last = evidence["rows"][-1]

                if field == "tilt":
                    angle = math.radians(value) / 2
                    last["pieces"]["pawn"]["quat"] = [
                        math.sin(angle),
                        0.0,
                        0.0,
                        math.cos(angle),
                    ]
                elif field == "home":
                    last["state"][0] = math.radians(value)
                else:
                    last["robot_target_gap_m"] = value

                self.assertEqual(
                    score_transfer(evidence, CRITERIA)["complete_transfer_success"],
                    expected,
                )

    def test_drop_collision_and_neighbour_motion(self):
        for mutation in ("drop", "collision", "neighbour"):
            with self.subTest(mutation=mutation):
                evidence = evidence_fixture()
                row = evidence["rows"][5]

                if mutation == "drop":
                    row["support_N"] = 0.02
                elif mutation == "collision":
                    row["forbidden_contact_N"] = 0.011
                else:
                    row["pieces"]["rook"]["pos"][1] = 0.003

                self.assertFalse(
                    score_transfer(evidence, CRITERIA)["complete_transfer_success"]
                )

    def test_missing_nonfinite_wrong_target_and_reset_are_inconclusive(self):
        for mutation in ("gap", "nan", "target", "reset", "error"):
            with self.subTest(mutation=mutation):
                evidence = evidence_fixture()

                if mutation == "gap":
                    del evidence["rows"][5]
                elif mutation == "nan":
                    evidence["rows"][5]["state"][0] = float("nan")
                elif mutation == "target":
                    evidence["task"]["piece_id"] = "missing"
                elif mutation == "reset":
                    evidence["reset_events"] = ["reset"]
                else:
                    evidence["execution_error"] = "timeout"

                result = score_transfer(evidence, CRITERIA)

                self.assertIsNone(result["complete_transfer_success"])

    def test_short_settle_and_unsupported_open_fail(self):
        evidence = evidence_fixture()
        evidence["rows"][7]["support_N"] = 0.0

        self.assertFalse(score_transfer(evidence, CRITERIA)["placement_success"])

        evidence = evidence_fixture()
        evidence["rows"][-2]["phase"] = "exit"

        self.assertFalse(score_transfer(evidence, CRITERIA)["placement_success"])


class RecorderTests(unittest.TestCase):
    def test_unrecorded_phase_has_explicit_missing_images_and_is_ineligible(self):
        recorder = DemoRecorder.__new__(DemoRecorder)
        world = SimpleNamespace(time=0.1, steps=24, dt=1 / 240)
        recorder.runner = SimpleNamespace(actual=world, start_time=0., start_steps=0)
        recorder.record_images = True
        recorder.cameras = {"every_n_ticks": 8, "record_phases": ["close"]}
        recorder.frames = {}
        recorder.samples, recorder.evidence_rows = [], []
        recorder.env = SimpleNamespace(observe=lambda: [0.] * 6,
                                       evaluation_state=lambda obs: {})
        recorder.before_tick("reposition")
        recorder.after_tick({}, "reposition", "position", [0.] * 5, 0., None)
        row = recorder.samples[0]
        self.assertFalse(row["eligible"])
        self.assertEqual(row["frames"], {"fixed": None, "wrist": None})

    def test_pre_action_state_and_hold_intent(self):
        recorder = DemoRecorder.__new__(DemoRecorder)
        world = SimpleNamespace(time=0.1, steps=1)
        recorder.runner = SimpleNamespace(actual=world, start_time=0.0, start_steps=0)
        recorder.record_images = False
        recorder.cameras = {"every_n_ticks": 24}
        recorder.frames = {view: {"frame": 0} for view in ("fixed", "wrist")}
        recorder.samples = []
        recorder.evidence_rows = []
        measured = [0.0] * 6
        recorder.env = SimpleNamespace(
            observe=lambda: list(measured), evaluation_state=lambda obs: {}
        )

        recorder.before_tick()

        measured[0] = 1.0
        world.time = 0.2
        decision = {"target_velocity_rad_s": -0.1, "motor_effort_cap_Nm": 0.05}

        recorder.after_tick({}, "lift", "hold", [2.0] * 5, 0.3, decision)

        sample = recorder.samples[0]

        self.assertEqual(sample["state"][0], 0.0)
        self.assertEqual(sample["action"][0], 2.0)
        self.assertEqual(sample["time_s"], 0.1)
        self.assertTrue(sample["eligible"])
        self.assertEqual(sample["gripper_intent"], "hold")
        self.assertEqual(len(sample["action"]), 5)
        self.assertEqual(sample["applied_gripper_control"]["decision"], decision)
        self.assertEqual(recorder.evidence_rows[0]["time_s"], 0.2)


if __name__ == "__main__":
    unittest.main()
