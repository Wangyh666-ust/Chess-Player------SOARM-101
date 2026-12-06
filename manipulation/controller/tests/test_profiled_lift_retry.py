"""Exercise retry eligibility and pass/fail propagation at the registered screen."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from manipulation.controller import trial1_clearance as clearance
from manipulation.controller.pick_and_place import move_trial, screen_from_encoders
from robot_calibration.records import JOINTS, read_json, write_json


CAPTURE = Path('runs/robot-calibration/profile-preflight-rerun-rARkP8uH/bishop-d3-live/capture')


class ProfiledLiftRetry(TestCase):
    def setUp(self):
        if (CAPTURE / 'passive-snapshot.json').is_file():
            self.capture = CAPTURE
            self.snapshot = read_json(CAPTURE / 'passive-snapshot.json')
            return

        # The retry tests exercise simulated outcomes and phase dispatch. Supply
        # their registration boundary locally when the measured archive is absent.
        self.capture = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = dict(hardware={'calibration': {}}, profile={}, limits={}, final_raw=dict.fromkeys(JOINTS, 0))
        write_json(self.capture / 'registration.json',
                   dict(observations=[dict(q=[0, 0, 0], residuals_m=[]) for _ in range(14)]))
        geometry = SimpleNamespace(cal={}, profile={}, robot=None)
        self.enterContext(patch.object(clearance.planner, 'calibration', return_value=(geometry, None)))
        self.enterContext(patch.object(clearance, 'transfer_start_setup', return_value={'automatic_start_ready': True}))

    def test_only_unlatched_full_rook_lift_is_retried_once(self):
        capture, snapshot = self.capture, self.snapshot
        failure = dict(outcome='failed', plans={}, failure_phase='lift',
                       reason=clearance.planner.RETAINED_LIFT_FAILURE,
                       latched_close_goal_ticks=None, grip_retained=False)
        for symbol, pickup, profiled, change, retry in (
            ('R', False, True, {}, True),
            ('R', False, True, {'latched_close_goal_ticks': 2124}, False),
            ('R', False, True, {'failure_phase': 'carry'}, False),
            ('R', False, True, {'reason': 'Waypoint missed'}, False),
            ('R', False, True, {'outcome': 'blocked'}, False),
            ('R', False, True, {'outcome': 'passed'}, False),
            ('R', True, True, {}, False),
            ('R', False, False, {}, False),
            ('Q', False, True, {}, False),
        ):
            with self.subTest(symbol=symbol, pickup=pickup, profiled=profiled, change=change):
                trial = move_trial('e4', 'f4', {'e4':symbol}, 0, (0, 0))
                trial.update(bench_pickup_only=pickup, profiled_square_transfer=profiled)
                with patch.object(clearance.planner, 'run_simulation',
                                  side_effect=[failure | change, failure]) as simulate:
                    result = clearance.screen_registered_setup(trial, capture, Path('simulation'), snapshot)
                self.assertEqual(simulate.call_count, 2 if retry else 1)
                self.assertEqual(result['simulation_passed'], change.get('outcome') == 'passed')
                paths = [str(call.args[0][0] / 'summary.json') for call in simulate.call_args_list]
                self.assertEqual(result['simulation_attempts'], paths)
                self.assertEqual(result['simulation'], paths[-1])
                if retry:
                    first, second = simulate.call_args_list
                    self.assertNotEqual(paths[0], paths[1])
                    self.assertEqual(first.args[0][1:], second.args[0][1:])
                    self.assertTrue(second.kwargs['latched_test_lift'])

    def test_each_piece_tries_existing_heights_and_propagates_only_a_pass(self):
        capture, snapshot = self.capture, self.snapshot
        failure = dict(outcome='failed', plans={}, failure_phase='carry',
                       reason=clearance.planner.CARRY_RETENTION_FAILURE, grip_retained=False,
                       latched_close_goal_ticks=2124, carry_height_mm=43)
        missed = failure | dict(failure_phase='settle', reason=clearance.planner.LANDING_FAILURE, carry_height_mm=60)
        for symbol in 'RQBPKN':
            for passes in (True, False):
                with self.subTest(symbol=symbol, passes=passes):
                    trial = move_trial('e4', 'f4', {'e4':symbol}, 90, (0,0))
                    last = failure | dict(carry_height_mm=75)
                    success = last | dict(outcome='passed', grip_retained=True, failure_phase=None, reason=None)
                    results = [failure, missed, success] if passes else [
                        failure, missed, last, last | dict(carry_height_mm=92)]
                    with patch.object(clearance.planner, 'run_simulation', side_effect=results) as simulate:
                        result = clearance.screen_registered_setup(trial, capture, Path('simulation'), snapshot)
                    heights = [call.kwargs['carry_height'] for call in simulate.call_args_list[1:]]
                    self.assertEqual(heights, [.060,.075] if passes else [.060,.075,.092])
                    self.assertEqual(result['screened_carry_height_mm'], 75 if passes else None)
                    self.assertEqual(len(result['simulation_attempts']), len(results))

    def test_registered_height_reaches_phase_requests_and_only_a_completed_trial(self):
        capture, snapshot = self.capture, self.snapshot
        markers = read_json(capture / 'registration.json')['observations']
        trial = move_trial('e4', 'f4', {'e4': 'R'}, 0, (0, 0))
        def plan(request, path, poll):
            self.assertEqual(request['trial']['screened_carry_height_mm'], 60)
            if refuse and request['phase'] == 'carry':
                raise ValueError('blocked carry')
            return dict(start=request['start'], goals=[request['start']])

        for refuse in (False, True):
            with (self.subTest(refuse=refuse), TemporaryDirectory() as work,
                  patch('manipulation.controller.visual_controller.run_clearance_check',
                        return_value={'screened_carry_height_mm': 60}),
                  patch('manipulation.controller.supervised_transfer.plan_phase', side_effect=plan)):
                args = (trial, snapshot['final_raw'], markers, snapshot['hardware'], snapshot['profile'],
                        snapshot['limits'], Path(work), lambda: None)
                if refuse:
                    with self.assertRaisesRegex(ValueError, 'blocked carry'):
                        screen_from_encoders(*args)
                    self.assertNotIn('screened_carry_height_mm', trial)
                else:
                    screen_from_encoders(*args)
                    self.assertEqual(trial['screened_carry_height_mm'], 60)

    @skipUnless((CAPTURE / 'passive-snapshot.json').is_file(), 'requires the registered bishop capture and fitted bench model')
    def test_registered_grasp_and_release_targets(self):
        from manipulation.controller.supervised_transfer_plan import setup_model

        capture, snapshot = self.capture, self.snapshot
        for symbol, pickup, release in [('Q', 21.5, 21.463), ('R', 14.5, 16.707),
                                       ('B', 12.51, 12.349), ('K', 14.845, 14.398),
                                       ('P', 9.18, 9.458)]:
            with self.subTest(symbol=symbol):
                model = setup_model(dict(trial=move_trial('e4', 'f4', {'e4': symbol}, 0, (0, 0)),
                                         calibration=snapshot['hardware']['calibration'], profile=snapshot['profile'],
                                         start=snapshot['final_raw'], limits=snapshot['limits'],
                                         registration=read_json(capture / 'registration.json')['observations']))
                try:
                    self.assertAlmostEqual(model.height * 1000, pickup)
                    self.assertAlmostEqual(model.release_tip_height * 1000, release)
                finally:
                    clearance.planner.pb.disconnect(model.world.client)
