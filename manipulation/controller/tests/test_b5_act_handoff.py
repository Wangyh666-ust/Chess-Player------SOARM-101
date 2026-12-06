"""Verify ownership of b5 centering, descent and release without robot devices."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import supervised_transfer as ctl
from robot_calibration.records import JOINTS


class B5Handoff(TestCase):
    def test_centering_dispatch_inherits_the_entire_proved_elbow_interval(self):
        joint = 'elbow_flex'
        actual = dict.fromkeys(JOINTS, 0) | {joint: 2184}
        held = actual | {joint: 2181}
        # The outer box splits at 2180.5. Subdividing [2178, 2184] in quarters
        # would split at 2179.5 and 2181 instead, straddling both certificates.
        regions = [(actual, {'certified_span': [actual | {joint: a}, actual | {joint: b}]})
                   for a, b in ((2177, 2180.5), (2180.5, 2184))]
        def geometry(_, raw, spec, *, hover=False):
            return .0045, .0045, .008 + (raw[joint] - 2177) * .0001, True
        with (patch.object(ctl, 'placement_regions', return_value=regions),
              patch.object(ctl, 'held_board_pose'), patch.object(ctl, 'knight_heading_deg', return_value=0.),
              patch.object(ctl, 'placement_geometry', side_effect=geometry)):
            goal, proof = ctl.b5_tap(None, {}, {'placement_window': {}}, actual, held)
        self.assertEqual(goal, held | {joint: 2178})
        self.assertFalse(ctl.placement_span_covered([(a, c, goal) for a, c in regions], goal, actual))
        self.assertTrue(ctl.placement_span_covered(proof, goal, actual))
        self.assertFalse(ctl.placement_span_covered(proof, goal, actual | {joint: 2185}))

    def exercise(self, *, descent='hold', release='open', can_center=True, drift_once=False,
                 measured_opening=101, hover_height=.0045, opening_lag=0, centered_offset=.0009, heading=0., release_head=None, initial_offset=.006, square_transfer=False,
                 descent_heights=(.001,), refresh_after_center=False, latched_height=None, drift_before_open=False,
                 stop_after_votes=None, opening_miss=None, stop_on_release_wait=False):
        actual = dict.fromkeys(JOINTS, 100)
        held = actual.copy()
        now = 0.
        phase = ''
        commands = []
        policy = []
        controller = SimpleNamespace(raw=dict, goal=held, limits={}, feedback=Mock(), emit=lambda *a, **k: True,
                                     arm=SimpleNamespace(operator=SimpleNamespace(terminal=Mock(), event=lambda _: None if square_transfer else 'next'),
                                                         recovery=SimpleNamespace(drift_ticks=2)),
                                     elbow_tracking_ticks=8, shoulder_lift_tracking_ticks=8)

        first_session = None
        open_starts = []
        clearance_queries = []
        if stop_on_release_wait:
            def emit(event, **data):
                if event == 'automatic_release_wait':
                    controller.arm.operator.event = lambda _: 'stop'
                return True
            controller.emit = emit
        def plan(request, directory, cycle, *, planner_session):
            nonlocal phase, first_session
            phase = request['phase']
            self.assertIsInstance(planner_session, ctl.PhasePlanner)
            if first_session is None:
                first_session = planner_session
            self.assertIs(planner_session, first_session)
            result = dict(start=actual.copy(), placement_window={}, release_window={}, opening_window=[101, 102],
                          transit_clearance_rows=[[]], clearance={'minima': {'arm_board': {'gap_mm': 4.}}})
            if opening_miss and directory.name.startswith('lower-feedback-'):
                clearance_queries.append(request)
                result.update(held_start=held.copy(), goals=[])
                return result
            if phase == 'open' and opening_miss:
                open_starts.append(request['start'].copy())
                if len(open_starts) == 1 or opening_miss == 'wait' and len(open_starts) == 2:
                    if opening_miss == 'planning':
                        controller.raw_measured = actual.copy()
                        actual['wrist_roll'] += 1
                        def feedback():
                            if controller.path_contains and not controller.path_contains(actual, held):
                                raise ctl.placement_guards.CheckedPathDeparture(actual, held)
                            controller.raw_measured = actual.copy()
                        controller.feedback.side_effect = feedback
                        cycle()
                        self.fail('Discard the stale release plan')
                    else:
                        # First landing plan misses the sampled pose at ACT release.
                        row = [0., *(int(j == 'wrist_roll') for j in JOINTS)]
                        result.update(start=actual | {'wrist_roll': actual['wrist_roll'] - 1},
                                      transit_clearance_rows=[[row]])
                        if len(open_starts) == 2:
                            polls = 0
                            def settle():
                                nonlocal polls
                                polls += 1
                                if polls == 4:
                                    actual['wrist_roll'] += 1
                            controller.feedback.side_effect = settle
            if phase == 'open' and opening_lag:
                self.assertEqual(request['held'], held)
                row = [1.5, *(int(j == 'wrist_roll') for j in JOINTS)]
                midpoint = (held['wrist_roll'] + actual['wrist_roll']) / 2
                result.update(transit_clearance_rows=[[row]], landing_rows=[[row]],
                              landing_centers=[actual | {'wrist_roll': midpoint}], held_start=held.copy())
            return result

        def geometry(_, raw, spec, *, hover=False):
            height = (hover_height, *descent_heights)[raw['shoulder_lift'] - 100]
            if latched_height is not None and raw['wrist_roll'] == 100 and raw['shoulder_lift'] > 100:
                height = latched_height
            offset = initial_offset if raw['shoulder_pan'] == 100 else centered_offset
            return height, height, offset, True

        def actor(poll):
            nonlocal drift_once
            if stop_after_votes is not None and len(policy) >= stop_after_votes:
                raise InterruptedError('Operator stop')
            if phase == 'lower' and drift_once:
                drift_once = False
                actual['shoulder_pan'] = 100
            poll()
            policy.append((phase, actual['shoulder_pan'], actual['shoulder_lift']))
            above_endpoint = actual['shoulder_lift'] < 100 + len(descent_heights)
            return dict(intent=descent if phase == 'lower' and above_endpoint else release, arm_model_rad=[0.]*5, state=[0.]*5,
                        observation_ticks=actual.copy(), observation_time=now, logits=[0., -1., 1.])

        def tap(_, profile, result, raw, goal, action=None, *, settle_down=False):
            if action is None and not can_center:
                return None
            if action is not None and raw['shoulder_lift'] == 100 + len(descent_heights):
                return None
            axis = 'shoulder_pan' if action is None else 'shoulder_lift'
            target = goal | {axis: raw[axis] + 1}
            if opening_miss == 'planning':
                cert = {'path_rows_m': [[0., *(int(j == 'wrist_roll') for j in JOINTS)]]}
                return target, [(raw.copy(), cert, target)]
            return target, [(raw.copy(), [], target)]

        def send(_, target, raw, *, decision_current=None):
            nonlocal refresh_after_center
            if refresh_after_center and commands == ['center']:
                # The last tap is still held. Its measured wrist settles while
                # screening the first lowering tap. The unsent decision is discarded.
                refresh_after_center = False
                actual['wrist_roll'] += 1
                raise ctl.RecheckTap(actual.copy())
            commands.append('center' if target['shoulder_lift'] == 100 else 'descend')
            self.assertEqual(target['gripper'], 100)
            held.update(target)
            actual.update(target)
            if commands[-1] == 'descend':
                actual['wrist_roll'] += opening_lag

        def transit(_, result, raw, cycle, **kwargs):
            nonlocal drift_before_open
            self.assertEqual(phase, 'open')
            current = kwargs['first_open_current']
            if drift_before_open:
                drift_before_open = False
                actual['wrist_roll'] += 2
                self.assertFalse(current(actual))
                raise ctl.RecheckTap(actual.copy())
            self.assertTrue(current(raw))
            commands.append('open')
            return actual | {'gripper': measured_opening}, None

        def sleep(interval):
            nonlocal now
            now += interval

        with (patch.object(ctl, 'SQUARE_PHASES' if square_transfer else 'PHASES', [('lower', ''), ('open', '')]),
              patch.object(ctl, 'plan_phase', side_effect=plan), patch.object(ctl, 'b5_tap', side_effect=tap),
              patch.object(ctl, 'send_raw', side_effect=send), patch.object(ctl, 'transit_steps', side_effect=transit),
              patch.object(ctl, 'placement_geometry', side_effect=geometry),
              patch.object(ctl, 'held_board_pose', return_value=np.array([[np.sin(np.radians(heading))],
                                                                         [np.cos(np.radians(heading))]])),
              patch('manipulation.calibration.arm_from_model', return_value=dict(shoulder_lift=0., wrist_flex=0.)),
              patch.object(ctl, 'time', monotonic=lambda: now, sleep=sleep)):
            trial = dict(game_total=1, destination='b6' if square_transfer else 'b5', square_transfer=square_transfer)
            code = ctl.run(controller, Mock(), Path('.'), trial, [],
                           {'calibration': {}}, {}, lambda: actual.copy(), aligned_pickup=True,
                           act_close=Mock(), act_place=actor, d4_b5_move=True, release_head=release_head)
        if opening_miss:
            self.assertEqual(len(open_starts), 3 if opening_miss == 'wait' else 2)
            self.assertEqual(len(clearance_queries), int(opening_miss == 'planning'))
        return code, commands, policy

    def test_lowering_hands_over_to_a_fresh_opening_plan(self):
        for miss in ('planning', 'release', 'wait'):
            with self.subTest(miss=miss):
                code, commands, _ = self.exercise(square_transfer=True, opening_miss=miss)
                self.assertEqual((code, commands), (0, ['center', 'descend', 'open']))

    def test_planner_centers_then_act_descends_then_opens(self):
        self.assertEqual(self.exercise(), (0, ['center', 'descend', 'open'], [('lower', 101, 100), ('lower', 101, 101), ('open', 101, 101)]))

    def test_square_move_centers_lowers_and_opens_without_operator_input(self):
        self.assertEqual(self.exercise(square_transfer=True),
                         (0, ['center', 'descend', 'open'], [('lower', 101, 100), ('lower', 101, 101), ('open', 101, 101)]))

    def test_fresh_pose_during_lowering_discards_unsent_decision(self):
        code, commands, policy = self.exercise(refresh_after_center=True)
        self.assertEqual((code, commands), (0, ['center', 'descend', 'open']))
        self.assertEqual(policy[:2], [('lower', 101, 100)] * 2)

    def test_entering_5mm_on_hold_continues_descent(self):
        code, commands, policy = self.exercise(hover_height=.00576, descent_heights=(.00460, .003))
        self.assertEqual((code, commands), (0, ['center', 'descend', 'descend', 'open']))
        self.assertEqual(policy, [('lower', 101, 100), ('lower', 101, 101), ('lower', 101, 102), ('open', 101, 102)])

    def test_square_move_continues_checked_lowering_after_96_taps(self):
        heights = tuple(np.linspace(.0044, .001, 97))
        code, commands, _ = self.exercise(square_transfer=True, descent_heights=heights)
        self.assertEqual((code, commands), (0, ['center'] + ['descend'] * 97 + ['open']))

    def test_square_release_can_rescreen_thirteen_adjustments_before_opening(self):
        head = Mock(digest='test')
        head.score.side_effect = [-1., 1.] + [-1.] * 13 + [1.]
        def screened_adjustment(_, profile, result, raw, held, action):
            self.assertEqual(action['intent'], 'hold')
            return (held | {'wrist_flex': held['wrist_flex'] + 1}, (raw.copy(), []))
        with patch.object(ctl, 'release_hold_tap', side_effect=screened_adjustment) as adjust:
            code, commands, _ = self.exercise(square_transfer=True, release_head=head)
        self.assertEqual((code, commands[-1], adjust.call_count), (0, 'open', 13))

    def test_accepted_hover_skips_extra_centering_taps(self):
        code, commands, policy = self.exercise(centered_offset=.0029)
        self.assertEqual((code, commands, policy[0]), (0, ['center', 'descend', 'open'], ('lower', 101, 100)))

    def test_uncorrected_offset_never_reaches_policy(self):
        self.assertEqual(self.exercise(can_center=False), (ctl.JOGGER_HANDOFF, [], []))

    def test_unconfirmed_opening_hands_over_before_withdrawal(self):
        code, commands, _ = self.exercise(measured_opening=100)
        self.assertEqual((code, commands), (ctl.JOGGER_HANDOFF, ['center', 'descend', 'open']))

    def test_drift_while_waiting_for_images_returns_to_centering(self):
        code, commands, policy = self.exercise(drift_once=True)
        self.assertEqual((code, commands, policy[0]), (0, ['center', 'center', 'descend', 'open'], ('lower',101,100)))

    def test_early_open_leaves_the_jaws_closed_at_hover(self):
        code, commands, decisions = self.exercise(descent='open', hover_height=.00501, stop_after_votes=110)
        self.assertEqual((code, commands), (3, ['center']))
        self.assertEqual(len(decisions), 110)

    def test_early_open_resamples_in_place_then_releases(self):
        height_ok = ctl.release_height_ok
        high_samples = 110
        def settling(*args):
            nonlocal high_samples
            if high_samples:
                high_samples -= 1
                return False
            return height_ok(*args)
        with patch.object(ctl, 'release_height_ok', side_effect=settling):
            code, commands, decisions = self.exercise(descent='open', hover_height=.00499)
        self.assertEqual((code, commands), (0, ['center', 'open']))
        self.assertEqual([phase for phase, *_ in decisions], ['lower'] * 111 + ['open'])

    def test_hold_at_release_keeps_grip(self):
        code, commands, policy = self.exercise(release='hold')
        self.assertEqual((code, commands), (ctl.JOGGER_HANDOFF, ['center', 'descend']))
        self.assertTrue(all(phase == 'lower' for phase, _, _ in policy))

    def test_square_move_waits_for_open_at_an_in_range_hold(self):
        votes = iter([-1., -1., -1., -1., 1., 1.])
        head = Mock(digest='test', score=lambda *_: next(votes))
        code, commands, policy = self.exercise(square_transfer=True, release_head=head)
        self.assertEqual((code, commands), (0, ['center', 'descend', 'open']))
        self.assertEqual(len(policy), 6)

    def test_height_rises_between_lower_and_open(self):
        # The lower phase saw an in-range pose. Every open-phase sample is high.
        with patch.object(ctl, 'release_height_ok', side_effect=[True] + [False] * 20):
            code, commands, policy = self.exercise(descent='open', square_transfer=True, stop_after_votes=21)
        self.assertEqual((code, commands), (3, ['center']))
        self.assertEqual([phase for phase, *_ in policy], ['lower'] + ['open'] * 20)

    def test_heading_uses_directed_nose_and_blocks_wrong_facing_handoff(self):
        for angle in (-180., -6., 6., 180.):
            with self.subTest(angle=angle):
                self.assertFalse(ctl.at_b5_hover((.004, .005, .001, True), angle))
        self.assertTrue(ctl.at_b5_hover((.004, .005, .001, True), -5.))
        # Centering the base alone cannot authorize an ACT observation.
        code, commands, policy = self.exercise(heading=-13., can_center=False, initial_offset=.001)
        self.assertEqual((code, policy), (ctl.JOGGER_HANDOFF, []))

    def test_height_aware_release_keeps_lowering_and_replaces_parent_hold(self):
        head = Mock(digest='test', score=lambda upper_mm, logits: 3. - upper_mm)
        code, commands, policy = self.exercise(release='hold', release_head=head)
        self.assertEqual((code, commands, len(policy)), (0, ['center', 'descend', 'open'], 3))

    def test_hover_requires_both_clearance_and_center(self):
        self.assertTrue(ctl.at_b5_hover((.003,.006,.003,True)))
        for geometry in ((.00299,.004,.001,True), (.004,.00601,.001,True), (.004,.005,.00301,True), (.004,.005,.001,False)):
            self.assertFalse(ctl.at_b5_hover(geometry))

    def test_release_ceiling_is_inclusive_and_operator_and_act_still_gate_opening(self):
        self.assertEqual(self.exercise(descent='open', hover_height=.005),
                         (0, ['center', 'open'], [('lower', 101, 100), ('open', 101, 100)]))
        code, commands, _ = self.exercise(descent='open', release='hold', hover_height=.005, stop_after_votes=25)
        # The renewed hold permits a screened closed-jaw lowering tap at 5 mm.
        self.assertEqual((code, commands), (3, ['center', 'descend']))

    def test_open_uses_recertified_encoder_to_goal_span(self):
        code, commands, _ = self.exercise(opening_lag=2)
        self.assertEqual((code, commands[-1]), (0, 'open'))
        code, commands, _ = self.exercise(opening_lag=4, stop_on_release_wait=True)
        self.assertEqual((code, commands[-1]), (3, 'descend'))

    def test_b5_opens_with_stable_2_85mm_measurement_and_5_45mm_goal(self):
        code, commands, _ = self.exercise(opening_lag=2, descent_heights=(.00285,), latched_height=.00545)
        self.assertEqual((code, commands), (0, ['center', 'descend', 'open']))

    def test_unsent_open_after_settling_uses_a_new_act_observation(self):
        code, commands, decisions = self.exercise(drift_before_open=True)
        self.assertEqual((code, commands), (0, ['center', 'descend', 'open']))
        self.assertEqual([phase for phase, _, _ in decisions].count('open'), 2)

    def test_release_reread_must_be_stable_and_in_range(self):
        raw = dict.fromkeys(JOINTS, 100)
        for heights, ticks, expected in (
                ((.005, .005), 1, True), ((.0049, .00501), 1, False),
                ((.00501, .0049), 1, False), ((.00285, .00285), 2, False)):
            with self.subTest(heights=heights, ticks=ticks), patch.object(
                    ctl, 'placement_geometry', side_effect=[(0, h, 0, True) for h in heights]):
                self.assertEqual(ctl.stable_release_read(None, raw, raw | {'wrist_roll': 100 + ticks}, {}), expected)

    def test_release_uses_upper_height_estimate(self):
        for geometry, expected in (
                ((.002, .005, .005, True), True), ((.002, .005001, .001, True), False),
                ((-.0003, .003, .001, True), True), ((-.000301, .003, .001, True), False),
                ((.002, .003, .00501, True), False),
                ((.002, .003, .001, False), False)):
            with self.subTest(geometry=geometry), patch.object(ctl, 'placement_geometry', return_value=geometry):
                self.assertEqual(ctl.in_release_window(None, None, None), expected)

    def test_act_tap_requires_the_full_encoder_response_range_before_sending(self):
        raw = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        slope = [int(j == axis) for j in JOINTS]
        route = dict(start=raw, goals=[], transit_clearance_rows=[[[1.5, *slope]]], placement_window={})
        action = dict(arm_model_rad=[1.], state=[0.])
        def arm_degrees(_, values):
            return {axis: values[0] * 360 / 4095, 'wrist_flex': 0.}
        def geometry(_, measured, spec, *, hover):
            height = .005 - (measured[axis] - 100) * .0003
            return height, height, .001, True
        with (patch('manipulation.calibration.arm_from_model', side_effect=arm_degrees),
              patch.object(ctl, 'placement_geometry', side_effect=geometry)):
            self.assertIsNone(ctl.b5_tap(None, {}, route, raw, raw, action))
            route.update(response_centers=[raw | {axis: 102.5}], response_rows=[[[2.6, *slope]]])
            goal, _ = ctl.b5_tap(None, {}, route, raw, raw, action)
            self.assertEqual(goal, raw | {axis: 101})

    def test_release_hold_assist_requires_opening_clearance_through_breakaway(self):
        raw = dict.fromkeys(JOINTS, 100)
        axis = 'shoulder_lift'
        route = {'release_window': {}}
        action = dict(intent='hold', arm_model_rad=[0.], state=[0.])
        target = raw | {axis: 101}
        with (patch('manipulation.calibration.arm_from_model', return_value={axis: 0., 'wrist_flex': 0.}),
              patch.object(ctl, 'b5_tap', return_value=(target, [])) as assist,
              patch.object(ctl, 'in_release_window', return_value=True) as in_range,
              patch.object(ctl, 'opening_region', return_value=None) as opening):
            self.assertIsNone(ctl.release_hold_tap(None, {}, route, raw, raw, action))
            opening.assert_called_once_with(route, raw, raw, target,
                                           raw | {axis: 101 + ctl.B5_TAP_EXTRA_TICKS})
            opening.return_value = (raw, [])
            self.assertEqual(ctl.release_hold_tap(None, {}, route, raw, raw, action),
                             (target, opening.return_value))
            assist.reset_mock()
            in_range.return_value = False
            self.assertIsNone(ctl.release_hold_tap(None, {}, route, raw, raw, action))
            self.assertIsNone(ctl.release_hold_tap(None, {}, route, raw, raw, action | {'intent': 'open'}))
            assist.assert_not_called()

    def test_final_heading_tap_can_trade_center_error_within_hover_window(self):
        raw = dict.fromkeys(JOINTS, 100)
        route = dict(start=raw, goals=[], transit_clearance_rows=[[]], placement_window={})
        def geometry(_, measured, spec, *, hover):
            moved = measured['wrist_roll'] != 100
            return .004, .005, .0009 if moved else .0001, True
        def heading(measured):
            return 5.06 - .08 * (measured['wrist_roll'] - 100)
        with (patch.object(ctl, 'held_board_pose', side_effect=lambda _, measured, spec: measured),
              patch.object(ctl, 'knight_heading_deg', side_effect=heading),
              patch.object(ctl, 'placement_geometry', side_effect=geometry),
              patch.object(ctl, 'placement_span_covered', return_value=False) as proof):
            self.assertIsNone(ctl.b5_tap(None, {}, route, raw, raw))
            proof.return_value = True
            target, _ = ctl.b5_tap(None, {}, route, raw, raw)
            self.assertTrue(ctl.at_b5_hover(geometry(None, target, {}, hover=True), heading(target)))

    def test_union_requires_every_part_of_the_swept_box(self):
        low = dict.fromkeys(JOINTS, 100)
        high = low | {'shoulder_pan': 104}
        # A certificate with unit slope has an open interval centered on its anchor.
        def holds(radius):
            return [(anchor, [[radius, 1, 0, 0, 0, 0, 0]], high) for anchor in (low, high)]
        self.assertTrue(ctl.placement_span_covered(holds(2.1), low, high))
        self.assertFalse(ctl.placement_span_covered(holds(2), low, high))
        self.assertFalse(ctl.placement_span_covered(holds(1), low, high))

    def test_powered_pause_accepts_quantization_but_rejects_creep(self):
        def settled(ticks):
            return ctl.settled_encoders([dict.fromkeys(JOINTS, t) for t in ticks])
        self.assertTrue(settled([2048, 2049, 2048, 2049]))
        self.assertFalse(settled([2048, 2049, 2049, 2050]))
        self.assertFalse(settled([2048, 2048, 2048]))
