"""Run with python -m manipulation.controller.tests.replay_square_transfer from the repository root."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from manipulation.calibration import arm_ticks_to_degrees
from manipulation.controller import supervised_transfer as controller
from manipulation.controller.pick_and_place import pick_and_place
from manipulation.controller.visual_controller import WristIK
from robot_calibration.records import read_json


class ReplaySquareTransfer(TestCase):
    def test_reference_and_low_start_with_neighbor(self):
        archives = Path('runs/robot-calibration')
        reference = archives / 'd4-b5-passive-r55'
        with tempfile.TemporaryDirectory() as tmp:
            for source, target, capture in [('d4', 'b5', reference), ('d5', 'b6', reference),
                                            ('d5', 'b6', archives / 'b5-placement-passive-r37')]:
                with self.subTest(source=source, target=target, capture=capture.name):
                    out = Path(tmp) / f'{source}-{target}-{capture.name}'
                    position = {source: 'N'} if target == 'b5' else {source: 'N', 'a8': 'k'}
                    self.assertEqual(pick_and_place(source, target, position=position, yaw_deg=90,
                                                    replay_from=capture, output=out), 0)
                    start = read_json(out / 'approach/request.json')
                    observation = read_json(out / 'observe-start/plan.json')
                    self.assertEqual(observation['start'], read_json(capture / 'pose.json')['final'])
                    self.assertEqual(start['start'], observation['goals'][-1])
                    previous_end = None
                    for phase, _ in controller.PHASES:
                        plan = read_json(out / phase / 'plan.json')
                        self.assertTrue(plan['clearance']['clear'])
                        self.assertEqual(plan['start'], read_json(out / phase / 'request.json')['start'])
                        if phase in ('carry', 'lower', 'open', 'withdraw'):
                            self.assertEqual(plan['start'], previous_end)
                        previous_end = plan['goals'][-1]
                    # Check release and withdrawal from this plan's landing pose.
                    # A different valid lower endpoint changes all subsequent ticks.
                    open_plan = read_json(out / 'open/plan.json')
                    fk = SimpleNamespace(ik=WristIK(start['profile']), arm=SimpleNamespace(
                        normalized_positions=lambda raw: arm_ticks_to_degrees(start['calibration'], raw)))
                    self.assertTrue(controller.in_release_window(fk, open_plan['start'], open_plan['release_window']))
                    low, high = open_plan['opening_window']
                    self.assertLessEqual(low, previous_end['gripper'])
                    self.assertLessEqual(previous_end['gripper'], high)
                    self.assertNotEqual(previous_end, open_plan['goals'][-1])
                    window = read_json(out / 'carry/plan.json')['placement_window']
                    # Strip the b5-only feedback trim to recover the carry aim.
                    lead = np.subtract(window['hover_xy'], window['xy'])
                    if target == 'b5':
                        lead[0] += controller.B5_KNIGHT_FILE_BIAS_M
                    place = controller.KNIGHT_PLACE
                    self.assertAlmostEqual(np.linalg.norm(lead),
                                           np.hypot(place['hover_lead_outward_mm'], place['hover_lead_counterclockwise_mm']) / 1000)
                    self.assertGreater(lead[1], 0.)
                    self.assertEqual(read_json(out / 'lower/plan.json')['placement_window']['hover_xy'], window['hover_xy'])
                    self.assertEqual(open_plan['release_window']['xy'], window['xy'])
                    if target == 'b6':
                        self.assertEqual(start['trial']['neighbors'], [['a8', 'king']])
                        travel = read_json(out / 'approach-sized/plan.json')['empty_travel']
                        self.check_empty_crossing(travel, read_json(out / 'descend/request.json')['start'])

    def test_r13_lowering_prefix_and_r14_loaded_carry_entry(self):
        from manipulation.controller.supervised_transfer_plan import plan
        from robot_calibration.records import JOINTS

        archive = Path('runs/robot-calibration')
        request = read_json(archive / 'd4-b5-powered-r13/approach/request.json')
        # The current square-transfer screen projected these pickup and hover
        # endpoints from the R13 start. An intermediate tap dipped to -0.356 mm.
        lower = plan(request | dict(trial=request['trial'] | {'square_transfer': True}, phase='lower',
            start=dict(zip(JOINTS, (1800, 1979, 2259, 2770, 1782, 2088), strict=True)),
            clamped_at=dict(zip(JOINTS, (1940, 1795, 2457, 2775, 1902, 2088), strict=True))))
        self.assertTrue(lower['clearance']['clear'])
        self.assertGreaterEqual(lower['clearance']['minima']['held_board']['gap_mm'],
                                1000 * controller.B5_RELEASE_MIN_HEIGHT_M)

        # The R14 encoder and motor-goal readbacks at its loaded carry stop.
        request = read_json(archive / 'd4-b5-powered-r14/carry/request.json')
        start = dict(zip(JOINTS, (1806, 1940, 2312, 2741, 1904, 2090), strict=True))
        held = dict(zip(JOINTS, (1800, 1936, 2309, 2738, 1904, 2083), strict=True))
        carry = plan(request | dict(trial=request['trial'] | {'square_transfer': True}, start=start, held=held))
        self.assertEqual(carry['travel_held_start'], held)
        self.assertTrue(any(controller.descent_box_covers(anchor, cert, start, held) for anchor, cert in zip(
            [start, carry['goals'][0]], carry['transit_clearance_rows'][:2], strict=True)))

    def check_empty_crossing(self, plan, descent_start):
        measured = plan['start'].copy()
        jogger = SimpleNamespace(raw=dict, goal=measured.copy(), elbow_tracking_ticks=8,
                                 shoulder_lift_tracking_ticks=8, emit=lambda *args, **kw: True)

        def ideal_tap(ctrl, goal, actual):
            self.assertTrue(ctrl.path_contains(actual, ctrl.goal, goal))
            ctrl.goal = goal.copy()
            measured.update(goal)

        with patch.object(controller, 'send_raw', side_effect=ideal_tap):
            end, _ = controller.transit_steps(jogger, plan, measured, lambda: (measured.copy(), None))
        self.assertEqual(end, descent_start)


if __name__ == '__main__':
    main()
