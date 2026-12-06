"""Pickup hover feedback must yield promptly and keep the powered hold into descent."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import supervised_transfer as transfer
from robot_calibration.records import JOINTS


class PickupHoverTrim(TestCase):
    def exercise(self, scenario):
        actual = dict.fromkeys(JOINTS, 100)
        ctrl = Mock(raw=dict, goal=actual.copy(), limits={})
        ctrl.arm.operator.event.return_value = None
        ctrl.arm.recovery.bounds = dict.fromkeys(JOINTS, (0, 200))
        ctrl.arm.recovery.drift_ticks = 2
        ctrl.arm.normalized_positions.side_effect = dict
        ctrl.emit.return_value = True

        def pose(raw):
            wrist = np.eye(4)
            wrist[2, 3] = (raw['shoulder_lift'] - 100)*.001
            return wrist

        ctrl.ik.pose.side_effect = pose
        cert = dict(path_rows_m=[[.010, *([.001]*6)]], travel_row_count=1)
        if scenario == 'no clearance':
            cert['path_rows_m'][0][0] = 0.
        spec = dict(anchor=actual.copy(), certificate=cert, board_from_base=np.eye(4),
                    target_board_m=[0., 0., .001 if scenario == 'already close' else
                                    .006 if scenario == 'fourth tap' else .004],
                    tip=[0., 0., 0., 1.])
        writes = []
        def send(_, target, raw):
            if scenario == 'expired':
                raise transfer.placement_guards.ExpiredTapFeedback()
            self.assertTrue(ctrl.path_contains(raw, ctrl.goal, target))
            self.assertEqual(target['shoulder_lift'], 103 + len(writes))
            writes.append(target.copy())
            ctrl.goal = target.copy()
            if scenario == 'moves' or (scenario == 'fourth tap' and len(writes) == 4):
                actual.update(target)

        class DescentPlanned(Exception):
            pass

        def plan(query, directory, cycle, *, descent_planner=None):
            if query['phase'] == 'descend':
                self.assertIsInstance(descent_planner, transfer.DescentPlanner)
                self.assertEqual(query['start'], actual)
                self.assertEqual(cycle()[0], actual)  # corrected hold stays legal while planning
                raise DescentPlanned
            return dict(opening_window=[99, 101], empty_travel={}, pickup_hover=spec,
                        clearance=dict(minima=dict(arm_board=dict(gap_mm=10.))))

        def transit(_, route, measured, cycle, **kwargs):
            return measured, (measured.copy(), cert, ctrl.goal.copy())

        with (patch.object(transfer, 'SQUARE_PHASES', [('approach',''),('descend','')]),
              patch.object(transfer, 'plan_phase', side_effect=plan),
              patch.object(transfer, 'transit_steps', side_effect=transit),
              patch.object(transfer, 'send_raw', side_effect=send) as dispatch,
              patch.object(transfer.time, 'sleep'), self.assertRaises(DescentPlanned)):
            transfer.run(ctrl, Mock(), Path('.'), dict(square_transfer=True, game_total=1), [],
                         {'calibration': {}}, {}, actual.copy, aligned_pickup=True, act_close=Mock(), act_place=Mock())
        log, = [call.kwargs for call in ctrl.emit.call_args_list if call.args[0] == 'pickup_hover_trim']
        self.assertEqual(log['taps'], len(writes))
        self.assertEqual(log['raw'], actual)
        return len(writes), dispatch.call_count, actual['shoulder_lift']

    def test_measured_hold_and_optional_exit_paths(self):
        for scenario, expected in [('moves', (1,1,103)), ('stalls', (5,5,100)),
                                   ('fourth tap', (4,4,106)), ('already close', (0,0,100)),
                                   ('no clearance', (0,0,100)), ('expired', (0,transfer.PICKUP_HOVER_TRIM_TAPS,100))]:
            with self.subTest(scenario=scenario):
                self.assertEqual(self.exercise(scenario), expected)
