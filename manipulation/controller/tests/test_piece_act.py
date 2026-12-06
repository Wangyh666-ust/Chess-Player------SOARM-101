"""Session 3 contact dispatch and motor boundary tests using registered encoder starts."""
from copy import deepcopy
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from manipulation.calibration import arm_ticks_to_degrees
from manipulation.controller import piece_act, pick_and_place, supervised_transfer as ctl, visual_controller
from manipulation.piece_profiles import round_trip_profile
from manipulation.controller.tests.session_fixture import write_mock_session
from robot_calibration.records import JOINTS, read_json

CAPTURE = Path('runs/robot-calibration/profile-preflight-rerun-rARkP8uH/bishop-d3-live/capture')
CONTACTS = Path('runs/manipulation/twelve-move-checked-replay')
SYMBOLS = dict(rook='R', queen='Q', bishop='B', king='K', pawn='P')


@lru_cache(maxsize=32)
def registered_plan(request_json):
    from manipulation.controller.supervised_transfer_plan import plan
    return plan(json.loads(request_json))


@unittest.skipUnless(piece_act.PICKUPS.is_dir() and find_spec('torch'), 'needs local evaluated checkpoints')
class PolicyStartup(unittest.TestCase):
    def test_selected_identities_before_port(self):
        session = read_json(pick_and_place.SESSION)
        manifest = read_json(piece_act.PICKUPS / 'hashes.json')
        release = read_json(piece_act.RELEASES)['place']
        class BeforePort(Exception):
            pass
        for kind, symbol in SYMBOLS.items():
            selected = {}
            def load(*args):
                selected.update(original(*args))
                return selected
            original = piece_act.load_policies
            with (self.subTest(kind=kind), TemporaryDirectory() as work,
                  patch.object(piece_act, 'load_policies', side_effect=load),
                  patch.object(visual_controller, 'require_unowned_port', side_effect=BeforePort)):
                folder = Path(work)
                config = folder/'session.json'
                config.write_text(json.dumps(session | {'supervised_piece_act': True}))
                def invoke(command):
                    return SimpleNamespace(returncode=pick_and_place.main(command[3:]))
                with patch.object(pick_and_place.subprocess,'run',side_effect=invoke), self.assertRaises(BeforePort):
                    pick_and_place.pick_and_place('d4','d7',position={'d4':symbol},yaw_deg=0,
                                                  output=folder/'run',session=config)
                policy = selected[kind]
                expected = (read_json(piece_act.PICKUPS/'bishop-jaw-only.json')['sha256']
                            if kind == 'bishop' else manifest[kind]['full'])
                self.assertEqual(policy.pickup.digest, expected)
                import numpy as np
                cams = {v:SimpleNamespace(count=0,latest_sample=None,connection_generation=1) for v in ('fixed','wrist')}
                origin = time.monotonic()
                frame = np.zeros((180,320,3), dtype=np.uint8)
                ticks = read_json(CAPTURE/'pose.json')['final']
                def cycle():
                    time.sleep(.005)
                    for cam in cams.values():
                        cam.count += 1
                        cam.latest_sample = (cam.count, time.monotonic()-origin, frame)
                def feedback():
                    return time.monotonic(), ticks, [cam.latest_sample for cam in cams.values()]
                action = policy.pickup.query('grasp',cams,cycle,feedback,session['hardware']['calibration'],
                                             origin,lambda *_:None,return_action=True,
                                             wait_for_cameras=True,trace_contact=True)
                self.assertEqual(action['model_sha256'],expected)
                self.assertEqual(action['observation_ticks'],ticks)
                self.assertEqual(action['frames'].keys(),cams.keys())
                if kind in ('rook', 'queen'):
                    self.assertEqual(policy.release.digest, release['rook' if kind == 'rook' else 'default']['sha256'])
                else:
                    self.assertIsNone(policy.release)

    def test_bad_checkpoint_and_default(self):
        session = read_json(pick_and_place.SESSION)
        self.assertEqual(piece_act.load_policies(session, {}, SYMBOLS), {})
        self.assertEqual(piece_act.load_policies(session | {'supervised_piece_act':True}, {}, ['knight']), {})
        with TemporaryDirectory() as work:
            folder = Path(work)
            config = folder/'session.json'
            config.write_text(json.dumps(session | {'supervised_piece_act':True}))
            (folder/'hashes.json').write_bytes((piece_act.PICKUPS/'hashes.json').read_bytes())
            (folder/'rook.pt').write_bytes(b'wrong checkpoint')
            with (patch.object(piece_act,'PICKUPS',folder), patch.object(visual_controller,'require_unowned_port') as port,
                  self.assertRaisesRegex(ValueError,'differs from the evaluated model')):
                pick_and_place.run_move('d4','d7',position={'d4':'R'},yaw_deg=0,offset_mm=(0,0),
                                        output=folder/'run',session=config,replay_from=None,**pick_and_place.BENCH)
            port.assert_not_called()


@unittest.skipUnless(CAPTURE.is_dir() and find_spec('pybullet'), 'needs the registered archive and simulator')
class ContactRunner(unittest.TestCase):
    def replay(self, *, pickup=True, intent='close', mode='operator', release='hold',
               expire=False, failed_grip=False, stop_prompt=0, above_ceiling=False, full_move=None,
               expire_open=False, descent_entry=None, encoder_lag=None, clamp_entry=None, outside_stroke=False,
               loaded_width=None, after_repeat=(), carry_checkpoint=None, lift_widths=None, loaded_shift=0,
               landing_checkpoint=None):
        trial = read_json(CONTACTS/'staged-game.json')[3]['trial'].copy()
        if full_move:
            kind, source, destination = full_move
            trial = pick_and_place.move_trial(source,destination,{source:SYMBOLS[kind]},0,(0,0))
        if pickup:
            trial['bench_pickup_only'] = True
        snapshot = read_json(CAPTURE/'passive-snapshot.json')
        raw = read_json(CONTACTS/'contact-starts.json')['4']
        if full_move:
            raw = read_json(CAPTURE/'pose.json')['final']
        registration = read_json(CAPTURE/'registration.json')['observations']
        if clamp_entry:
            trial, start, registration = clamp_entry
            raw = start.copy()
            if pickup:
                trial = trial | {'bench_pickup_only': True}
        if encoder_lag is not None and not clamp_entry:
            recording = (carry_checkpoint.parent if carry_checkpoint else
                         Path('runs/robot-calibration/session3-rook-transfer-vu3miv88/recording'))
            if not recording.exists():
                self.skipTest('needs the registered rook trial')
            request = read_json(recording/'observe-start/request.json')
            trial, raw, registration = request['trial'], request['start'].copy(), request['registration']
            snapshot = snapshot | {key: request[key] for key in ('profile', 'limits')}
            snapshot['hardware'] = snapshot['hardware'] | {'calibration': request['calibration']}
        if descent_entry:
            request, descent_plan, held_start = descent_entry
            trial = request['trial']
            raw = request['start'].copy()
            registration = request['registration']
        if landing_checkpoint:
            trial, raw, registration = (landing_checkpoint['trial'], landing_checkpoint['start'].copy(),
                                        landing_checkpoint['registration'])
            snapshot = snapshot | {key: landing_checkpoint[key] for key in ('profile', 'limits')}
            snapshot['hardware'] = snapshot['hardware'] | {'calibration': landing_checkpoint['calibration']}
        loaded = round_trip_profile(trial['piece'])['pickup']['loaded_encoder_ticks']
        if loaded_width is not None:
            loaded = loaded_width
        after_repeat = iter(after_repeat)
        checkpoint = read_json(carry_checkpoint/'request.json') if carry_checkpoint else None
        replaying_checkpoint = False
        checkpoint_writes = 0
        calibration = snapshot['hardware']['calibration']
        now = 0.
        writes, events, queries = [], [], []
        prompts = 0
        pending = None
        frames = {v: SimpleNamespace(connection_generation=0, latest_sample=(1,0,None),last_frame=0.)
                  for v in ('fixed','wrist')}

        def emit(event, **details):
            events.append((event,details))
            return True

        delays = {}
        injected_departure = False
        def read():
            nonlocal injected_departure
            controller.last_feedback = now
            if encoder_lag is not None:
                self.assertLess(now, 2400, f'No progress in {contact.phase}: {raw}, {controller.goal}')
                for j, target in controller.goal.items():
                    if contact.phase == 'clamp' and j == 'shoulder_pan':
                        # Sustained four-tick residual, matching the magnitude and
                        # sign of the physical approach exit, now at clamp entry.
                        target += 4
                    if replaying_checkpoint and checkpoint_writes < 4:
                        continue  # Simulate breakaway on the fourth tap at the recorded pause.
                    if delays.get(j, 0):
                        delays[j] -= 1
                    else:
                        if j == 'gripper' and contact.phase in ('clamp','test-lift','carry','lower','open'):
                            target = max(target, loaded if contact.phase == 'clamp' else loaded + loaded_shift)
                        raw[j] += max(-2, min(2, target - raw[j]))
                stats = encoder_lag.setdefault(contact.phase, dict(arm=0, jaw=0,
                    entry_recheck=callable(getattr(controller.path_contains, 'recover', None))))
                stats['arm'] = max(stats['arm'], *(abs(raw[j] - controller.goal[j]) for j in ctl.ARM))
                stats['jaw'] = max(stats['jaw'], abs(raw['gripper'] - controller.goal['gripper']))
                if (clamp_entry and not injected_departure and writes and writes[-1][0] == 'clamp'):
                    # Lost qualification after a jaw write. The next read settles
                    # inside the same stroke. Recovery must re-observe before closing.
                    injected_departure = True
                    for ticks in (range(1, 80) if not outside_stroke else (100,)):
                        miss = raw | {'shoulder_pan': raw['shoulder_pan'] + ticks}
                        if not controller.path_contains(miss, controller.goal):
                            raise ctl.placement_guards.CheckedPathDeparture(miss, controller.goal)
                    self.fail('Fixture did not leave the qualified grasp')
                if controller.path_contains and not controller.path_contains(raw, controller.goal):
                    raise ctl.placement_guards.CheckedPathDeparture(raw.copy(), controller.goal.copy())
            if lift_widths is not None and contact.phase == 'test-lift':
                raw['gripper'] = next(lift_widths, raw['gripper'])
            controller.raw_measured = raw.copy()
            for cam in frames.values():
                cam.last_frame = now

        def tick(s):
            nonlocal now
            now += s

        def prompt():
            nonlocal pending, prompts
            prompts += 1
            pending = 'stop' if prompts == stop_prompt else 'next'

        def key(_):
            nonlocal pending
            event, pending = pending, None
            return event

        def query(actor, stage, poll, **kwargs):
            nonlocal pending
            poll()
            self.assertLess(len(queries), 200)
            queries.append((contact.phase,stage))
            self.assertTrue(kwargs['return_action'])
            decision = intent if stage == 'grasp' else release
            if stage == 'grasp' and any(p == 'repeat' for p, _, _ in writes):
                decision = next(after_repeat)
                if decision == 'stop':
                    pending = 'stop'
                    poll()
                    self.fail('Operator stop ignored during clamp')
            if (expire and len(queries) > 1) or (expire_open and queries.count(('open','place')) > 1):
                decision = 'hold'
            return dict(intent=decision,close_step=.25 if decision == 'close' else None,
                        model_sha256='fixture', frames={v:1 for v in frames},
                        observation_time=now,camera_generations={v:cam.connection_generation for v,cam in frames.items()})

        def send(owner, target, actual, *, decision_current=None, **options):
            nonlocal checkpoint_writes
            self.assertEqual(actual, raw)
            held = owner.goal
            changed = [j for j in JOINTS if held[j] != target[j]]
            if not changed:
                return  # send_raw also skips identical goals.
            self.assertEqual(len(changed), 1)
            joint, = changed
            self.assertLessEqual(abs(target[joint] - held[joint]),
                                 ctl.JAW_TAP_TICKS if joint == 'gripper' else ctl.ARM_TAP_TICKS)
            self.assertTrue(all(lo <= target[j] <= hi for j,(lo,hi) in owner.arm.recovery.bounds.items()))
            if owner.path_contains:
                self.assertTrue(owner.path_contains(actual,held,target))
            elif encoder_lag is not None and joint in ctl.ARM:
                limit = {'shoulder_lift':owner.shoulder_lift_tracking_ticks,
                         'elbow_flex':owner.elbow_tracking_ticks}.get(joint, ctl.APPROACH_TRIM_TICKS)
                if limit is not None:
                    self.assertLessEqual(abs(target[joint] - actual[joint]),limit)
            if decision_current:
                if expire or expire_open and contact.phase == 'open':
                    frames['wrist'].connection_generation += 1
                if not decision_current():
                    raise ctl.RecheckTap(actual)
            writes.append((contact.phase, changed[0], target[changed[0]]))
            if replaying_checkpoint:
                checkpoint_writes += 1
            # At the recorded descent handoff, let the goals catch up before
            # the encoders respond. Later taps use the usual ideal motor.
            if encoder_lag is not None:
                # One idle sample at breakaway. A new goal on an already moving
                # shaft does not restart its delay while it follows the tap stream.
                if raw[changed[0]] == held[changed[0]]:
                    delays[changed[0]] = 1
            elif landing_checkpoint and contact.phase == 'open':
                raw['gripper'] = target['gripper']  # The loaded arm offsets persist through release.
            elif not descent_entry or len(writes) > 3:
                raw.update(target)
            if not failed_grip and encoder_lag is None:
                raw['gripper'] = (descent_plan['start']['gripper'] if descent_entry and contact.phase == 'descend'
                                  else max(target['gripper'],loaded))
            owner.goal = target.copy()
            owner.last_send = now

        def repeat(held):
            self.assertEqual(held, controller.goal)
            writes.append(('repeat', 'gripper', held['gripper']))

        arm = SimpleNamespace(operator=SimpleNamespace(event=key, terminal=SimpleNamespace(discard_pending=prompt)),
                              recovery=SimpleNamespace(drift_ticks=2, bounds={j:(m['range_min'],m['range_max'])
                                                                             for j,m in calibration.items()}),
                              normalized_positions=lambda r:arm_ticks_to_degrees(calibration,r), send=repeat)
        controller = SimpleNamespace(goal=raw.copy(),raw=dict,ik=visual_controller.WristIK(snapshot['profile']),
                                     arm=arm,limits=snapshot['limits'],feedback=read,raw_measured=raw,
                                     emit=emit,path_contains=None,elbow_tracking_ticks=8,shoulder_lift_tracking_ticks=8,
                                     clock=lambda:now,last_send=0.,last_feedback=0.)
        if descent_entry:
            controller.goal = held_start.copy()
        if landing_checkpoint:
            controller.goal = landing_checkpoint['held'].copy()
        if full_move:
            mode = piece_act.RELEASE_MODE[trial['piece']]
        policies = piece_act.Policies('pickup', None if mode=='operator' else 'placement', mode)
        contact = piece_act.SupervisedContact(trial,policies,query,emit)
        release_height_ok = ctl.release_height_ok
        def height(*args):
            if above_ceiling and contact.phase == 'open':
                return False
            return release_height_ok(*args)
        withdrawal_requests = []
        transit_steps = ctl.transit_steps
        def replay_transit(owner, plan, actual, cycle, **options):
            nonlocal replaying_checkpoint
            if checkpoint and not replaying_checkpoint and plan['phase'] == 'carry':
                # Fork exactly at the final powered pause of the physical carry.
                replaying_checkpoint = True
                raw.update(checkpoint['start'])
                owner.raw_measured = actual = raw.copy()
                owner.goal = checkpoint['held'].copy()
                saved = carry_checkpoint/'plan.json'
                plan = (read_json(saved) if saved.is_file()
                        else deepcopy(registered_plan(json.dumps(checkpoint, sort_keys=True))))
                delays.clear()
            return transit_steps(owner, plan, actual, cycle, **options)

        def screen(request, directory, poll, **options):
            if landing_checkpoint:
                request = request | {'clamped_at': landing_checkpoint['clamped_at']}
            if replaying_checkpoint:
                request = request | {'clamped_at': checkpoint['clamped_at']}
            if encoder_lag is not None:
                poll()  # The physical planner monitors feedback while goals remain latched.
            if descent_entry and request['phase'] == 'descend' and request['start'] == descent_plan['start']:
                return deepcopy(descent_plan)
            if above_ceiling and request['phase'] == 'lower' and contact.phase == 'open':
                raise InterruptedError('Fixture stopped at checked re-lowering')
            encoded = json.dumps(request,sort_keys=True)
            if full_move and request['phase'] == 'withdraw':
                withdrawal_requests.append(encoded)
                self.assertFalse(len(withdrawal_requests) >= 3 and len(set(withdrawal_requests[-3:])) == 1,
                                 f'Withdrawal repeatedly replanned at {request["start"]}')
            result = deepcopy(registered_plan(encoded))
            if not result['clearance']['clear']:
                if options.get('optional_route'):
                    return None
                raise ctl.JogFallback(f"Blocked {request['phase']}: {result['clearance']}")
            return result
        # Resume at a saved clamp entry. Keep the actual phase loop, clearance,
        # planner, measured feedback, prompts, and write-time decision callback.
        phases = [p for p in ctl.SQUARE_PHASES if p[0] in ('clamp','test-lift','carry','lower','open')]
        if full_move:
            phases = ctl.SQUARE_PHASES
        if descent_entry:
            phases = [p for p in ctl.SQUARE_PHASES if p[0] in ('descend', 'clamp')]
        if landing_checkpoint:
            phases = [p for p in ctl.SQUARE_PHASES if p[0] in ('lower', 'open', 'withdraw', 'observe-end')]
        with (TemporaryDirectory() as work, patch.object(ctl,'SQUARE_PHASES',phases),
              patch.object(ctl,'transit_steps',side_effect=replay_transit),
              patch.object(ctl,'send_raw',side_effect=send),patch.object(ctl,'plan_phase',side_effect=screen),
              patch.object(ctl,'release_height_ok',side_effect=height),
              patch.object(ctl.time,'sleep',tick),patch.object(ctl.time,'monotonic',lambda:now)):
            code = ctl.run(controller,SimpleNamespace(check=lambda:None,cameras=frames),Path(work),trial,
                           registration,snapshot['hardware'],
                           snapshot['profile'],lambda:raw.copy(),contact=contact)
        return code,writes,[d for e,d in events if e=='supervised_piece_contact'],queries

    def test_rook_persistent_offset_at_d7(self):
        checkpoint = Path('runs/robot-calibration/session3-rook-transfer-i8w6g8z7/recording/carry-powered-resume-3')
        if not checkpoint.exists():
            self.skipTest('needs the recorded d7 powered pause')
        request = read_json(checkpoint/'request.json')
        code, writes, contact, _ = self.replay(pickup=False, full_move=('rook','d4','d7'), release='open',
            encoder_lag={}, carry_checkpoint=checkpoint, loaded_width=request['start']['gripper'])
        self.assertEqual(code, 0, contact[-1])
        first = next(w for w in writes if w[0] == 'carry')
        self.assertEqual(first, ('carry', 'shoulder_lift', request['held']['shoulder_lift'] + 3))
        for phase in ('lower', 'open', 'withdraw', 'observe-end'):
            self.assertTrue(any(p == phase for p, _, _ in writes), phase)
        self.assertFalse(any(j == 'gripper' for p, j, _ in writes if p in ('carry', 'lower')))
        self.assertEqual(contact[-1]['outcome'], 'operator verified ACT release')

    def test_rook_g8_continuation_requires_the_checked_hold(self):
        checkpoint = Path('final_demo/runs/knight-rook-bench-qlyp78d0/turn-001-g4g8/carry-powered-resume')
        if not (checkpoint/'request.json').is_file():
            self.skipTest('needs the recorded g4 to g8 carry pause')
        request = read_json(checkpoint/'request.json')
        route = registered_plan(json.dumps(request, sort_keys=True))
        held, raw = request['held'], request['start']
        self.assertEqual(route['carry_entry']['target'], held | {'shoulder_lift': 2537})
        for measured, goal in ((raw, held | {'gripper': held['gripper'] + 1}),
                               (raw | {'wrist_roll': raw['wrist_roll'] + 100}, held)):
            owner = SimpleNamespace(raw=dict, goal=goal)
            with self.subTest(measured=measured, goal=goal), patch.object(ctl, 'send_raw') as writer:
                with self.assertRaises(ctl.JogFallback):
                    ctl.transit_steps(owner, route, measured, lambda: (measured, None))
                writer.assert_not_called()

    def test_sagging_rook_at_g8_hands_off_without_another_lowering_tap(self):
        recording = Path('final_demo/runs/knight-rook-bench-q3t8c57e/turn-001-g4g8')
        checkpoint = recording/'lower-powered-resume/request.json'
        if not checkpoint.exists():
            self.skipTest('needs the recorded g8 lowering pause')
        request = read_json(checkpoint)
        held, measured = request['held'], request['start']
        owner = SimpleNamespace(raw=dict, goal=held.copy(), ik=visual_controller.WristIK(request['profile']),
            arm=SimpleNamespace(normalized_positions=lambda raw: arm_ticks_to_degrees(request['calibration'], raw)),
            path_contains=None, emit=lambda *args, **kwargs: True)
        route = registered_plan(json.dumps(request, sort_keys=True))
        spec = route['release_window']
        self.assertTrue(ctl.sagged_into_release_window(owner, measured, held, spec))
        self.assertFalse(ctl.sagged_into_release_window(owner, held, measured, spec))
        self.assertFalse(ctl.sagged_into_release_window(owner, measured, measured, spec))
        above = read_json(recording/'lower/request.json')
        self.assertFalse(ctl.sagged_into_release_window(owner, above['start'], above['held'], spec))
        # At this earlier physical sample, a replan around the measured pose
        # estimates 5.26 mm for the old command if it uses tilt padding alone.
        with (recording/'samples.jsonl').open() as samples:
            earlier = next(e['registers'] for e in map(json.loads, samples)
                           if e['event'] == 'feedback' and e['time_monotonic'] == 885.262185555)
        previous, old_goal = earlier['Present_Position'], earlier['Goal_Position']
        replanned = registered_plan(json.dumps(request | dict(start=previous, held=old_goal), sort_keys=True))
        self.assertTrue(ctl.sagged_into_release_window(owner, previous, old_goal, replanned['release_window']))
        reads = []
        def poll():
            reads.append(measured)
            return measured, None
        with patch.object(ctl, 'send_raw') as writer:
            actual, checked = ctl.transit_steps(owner, route, measured, poll)
        writer.assert_not_called()
        self.assertTrue(reads)
        self.assertEqual((actual, checked[2]), (measured, held))
        opening = registered_plan(json.dumps(request | {'phase': 'open'}, sort_keys=True))
        self.assertIsNotNone(ctl.opening_region(opening, measured, held))
        self.assertIsNone(ctl.opening_region(opening, measured, held | {'wrist_flex': held['wrist_flex'] + 100}))

        code, writes, contact, _ = self.replay(pickup=False, full_move=('rook','g4','g8'),
            landing_checkpoint=request, loaded_width=measured['gripper'], release='open')
        self.assertEqual(code, 0, contact[-1:])
        self.assertFalse(any(phase == 'lower' for phase, _, _ in writes))
        opened = [(axis, goal) for phase, axis, goal in writes if phase == 'open']
        self.assertTrue(all(axis == 'gripper' for axis, _ in opened))
        self.assertEqual(opened[-1][1], opening['opening_window'][1])
        self.assertTrue(any(phase == 'withdraw' for phase, _, _ in writes))
        self.assertTrue(any(phase == 'observe-end' for phase, _, _ in writes))

    def test_rook_powered_continuation_at_g8(self):
        checkpoint = Path('final_demo/runs/knight-rook-bench-qlyp78d0/turn-001-g4g8/carry-powered-resume')
        if not (checkpoint/'request.json').is_file():
            self.skipTest('needs the recorded g4 to g8 carry pause')
        request = read_json(checkpoint/'request.json')
        code, writes, contact, _ = self.replay(pickup=False, full_move=('rook','g4','g8'), release='open',
            encoder_lag={}, carry_checkpoint=checkpoint, loaded_width=request['start']['gripper'], after_repeat=('hold',))
        self.assertEqual(code, 0, contact[-1])
        self.assertEqual(next(w for w in writes if w[0] == 'carry'), ('carry', 'shoulder_lift', 2537))
        self.assertFalse(any(j == 'gripper' for p, j, _ in writes if p in ('carry', 'lower')))
        for phase in ('lower', 'open', 'withdraw', 'observe-end'):
            self.assertTrue(any(p == phase for p, _, _ in writes), phase)
        self.assertEqual(contact[-1]['outcome'], 'operator verified ACT release')

    def test_recorded_rook_descent_entry(self):
        for session in ('vu3miv88', 'yr621m3d'):
            run = Path(f'runs/robot-calibration/session3-rook-transfer-{session}/recording')
            if not (run/'descend/request.json').is_file():
                self.skipTest(f'needs the recorded rook trial {session}')
            request = read_json(run/'descend/request.json')
            feedback = [e['registers'] for e in map(json.loads, (run/'samples.jsonl').read_text().splitlines())
                        if e['event'] == 'feedback'][-1]
            request = request | {'start': feedback['Present_Position']}
            plan = registered_plan(json.dumps(request, sort_keys=True))
            held = feedback['Goal_Position']
            if session == 'yr621m3d':
                self.assertEqual((request['start']['gripper'], held['gripper']), (2174, 2178))
            for safe in (True, False):
                goal = held if safe else held | {'shoulder_pan': held['shoulder_pan'] + 160}
                with self.subTest(session=session, safe=safe):
                    code, writes, log, queries = self.replay(pickup=False, full_move=('rook','d4','d7'),
                        stop_prompt=1, descent_entry=(request, plan, goal))
                    self.assertFalse(queries)
                    if safe:
                        self.assertEqual(code, 3, log[-1:])  # Operator stops at the straddle prompt.
                        self.assertTrue(writes)
                        self.assertTrue(all(phase == 'descend' and joint != 'gripper' for phase,joint,_ in writes))
                        for joint in {j for _, j, _ in writes}:
                            self.assertEqual([v for _, j, v in writes if j == joint][-1], plan['goals'][-1][joint])
                    else:
                        self.assertEqual(code, 4)
                        self.assertFalse(writes)

    def test_early_missed_stale_and_unconfirmed_close(self):
        for options in [dict(intent='hold'),dict(intent='open'),dict(expire=True),dict(stop_prompt=1)]:
            with self.subTest(options=options):
                code,writes,log,queries = self.replay(**options)
                self.assertIn(code,(3,4))
                self.assertEqual(writes,[])
                self.assertIsNotNone(log[-1]['first_failure'])
                if options.get('expire'):
                    self.assertIn('dispatch vetoed',[row['outcome'] for row in log])
                if options.get('stop_prompt'):
                    self.assertEqual(queries,[])

    def test_failed_grip_does_not_lift(self):
        code,writes,log,_ = self.replay(failed_grip=True)
        self.assertEqual(code,4)
        self.assertEqual({(p,j) for p,j,_ in writes},{('clamp','gripper')})
        self.assertIn('without measured contact',log[-1]['first_failure'])

    def test_recorded_rook_stop_waits_for_hold_at_the_same_effort(self):
        run = Path('runs/robot-calibration/session3-rook-transfer-v9tmaf34/recording')
        if not (run/'samples.jsonl').is_file():
            self.skipTest('needs the recorded rook clamp')
        request = read_json(run/'clamp/request.json')
        with (run/'samples.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        veto = next(row for row in rows if row.get('outcome') == 'vetoed')
        held = next(row['command'] for row in reversed(rows) if row.get('outcome') == 'issued')
        width = veto['raw']['gripper']
        feedback = [row['registers']['Present_Position']['gripper'] for row in rows
                    if row['event'] == 'feedback' and row['registers']['Goal_Position'] == held]
        self.assertEqual((veto['predicted_action'], held['gripper'], width, feedback[-4:]),
                         ('close', 2124, 2129, [2129]*4))
        for followup, expected in [('hold', 0), ('stop', 3), ('open', 4)]:
            with self.subTest(followup=followup):
                code, writes, log, _ = self.replay(
                    clamp_entry=(request['trial'],request['start'],request['registration']),
                    loaded_width=width, after_repeat=('close', 'close', followup))
                self.assertEqual(code, expected, log[-1])
                self.assertEqual([w for w in writes if w[0] == 'repeat'], [('repeat', 'gripper', 2124)])
                self.assertEqual(min(tick for phase, _, tick in writes if phase == 'clamp'), 2124)
                self.assertEqual(any(p == 'test-lift' for p, _, _ in writes), followup == 'hold')

        # A small residual at the close limit and a wider stop before the limit
        # both need a settled repeat. Neither authorizes further closing effort.
        for width, goal in [(2125, 2124), (2142, 2142-ctl.CLOSING_TRACK_TICKS)]:
            with self.subTest(width=width):
                code, writes, _, _ = self.replay(
                    clamp_entry=(request['trial'],request['start'],request['registration']),
                    loaded_width=width, after_repeat=('stop',))
                self.assertEqual(code, 3)
                self.assertEqual(writes[-1], ('repeat', 'gripper', goal))

    def test_pickup_only_and_unverified_lift(self):
        for pickup,stop,expected in [(True,0,0),(False,2,3)]:
            with self.subTest(pickup=pickup):
                code,writes,log,queries = self.replay(pickup=pickup,stop_prompt=stop)
                self.assertEqual(code,expected,log[-1])
                self.assertEqual({p for p,_,_ in writes},{'clamp','test-lift'})
                self.assertEqual(len(queries),sum(p=='clamp' for p,_,_ in writes))
                if pickup:
                    self.assertIn('verified pickup only',log[-1]['outcome'])

    def test_recorded_rook_loaded_jaw_reread(self):
        run = Path('runs/robot-calibration/session3-rook-transfer-v9tmaf34/recording')
        if not (run/'clamp/request.json').is_file():
            self.skipTest('needs the recorded rook clamp')
        request = read_json(run/'clamp/request.json')
        entry = request['trial'], request['start'], request['registration']
        # Recorded clamp stopped at 2129 against 2124. Inject new readings at
        # the test-lift handoff, before the first shoulder write.
        for widths, expected in [([2133, 2134, 2134], 0), ([2134, 2129], 0), ([2124, 2124], 4)]:
            with self.subTest(widths=widths):
                code, writes, log, _ = self.replay(clamp_entry=entry, loaded_width=2129,
                    after_repeat=('hold',), lift_widths=iter(widths))
                self.assertEqual(code, expected, log[-1])
                self.assertEqual(any(p == 'test-lift' for p, _, _ in writes), expected == 0)
                self.assertFalse(any(p == 'carry' for p, _, _ in writes))
                if expected:
                    self.assertIn('resisted closure', log[-1]['first_failure'])

    def test_release_authority_and_support(self):
        for mode,decision,stop,expected in [('operator','hold',0,0),('shadow','hold',0,0),
                                           ('act','hold',0,4),('act','open',3,3),('act','open',0,0)]:
            with self.subTest(mode=mode,decision=decision,stop=stop):
                code,writes,log,queries = self.replay(pickup=False,mode=mode,release=decision,stop_prompt=stop)
                self.assertEqual(code,expected,log[-1])
                self.assertFalse(any(j=='gripper' and p in ('carry','lower','test-lift') for p,j,_ in writes))
                self.assertEqual(any(p=='open' for p,_,_ in writes),expected==0)
                self.assertEqual(('open','place') in queries,mode!='operator' and stop!=3)
                if expected==0:
                    self.assertIn('ACT release' if mode=='act' else 'assisted release',log[-1]['outcome'])

    def test_rook_from_registration_through_withdrawal(self):
        code,writes,log,queries = self.replay(pickup=False,full_move=('rook','d4','d7'),release='open')
        self.assertEqual(code,0,log[-1])
        self.assertEqual({p for p,_,_ in writes},{p for p,_ in ctl.SQUARE_PHASES})
        self.assertEqual({p for p,_ in queries},{'clamp','open'})
        self.assertEqual(log[-1]['outcome'],'operator verified ACT release')

    def test_five_piece_clamp_handoffs_with_lag(self):
        archive = Path('runs/robot-calibration')
        trials = read_json(CONTACTS/'staged-game.json')
        starts = read_json(CONTACTS/'contact-starts.json')
        registration = read_json(CAPTURE/'registration.json')['observations']
        cases = [(trials[i-1]['trial'],starts[str(i)],registration) for i in (4,7)]
        for folder in ('session3-rook-transfer-vu3miv88/recording/preflight',
                       'isolated-bishop-queen-rook-fQRYbLxT/queen-live-start-e7-e8',
                       'profile-preflight-rerun-rARkP8uH/fresh-d3-c4'):
            request = read_json(archive/folder/'clamp/request.json')
            trial = request['trial'] | {'profiled_square_transfer':True,'game_total':1}
            cases.append((trial,request['start'],request['registration']))
        self.assertEqual({trial['piece'] for trial,_,_ in cases},set(SYMBOLS))
        for entry in cases:
            with self.subTest(piece=entry[0]['piece']):
                lag = {}
                code,writes,log,queries = self.replay(clamp_entry=entry,encoder_lag=lag)
                self.assertEqual(code,0,log[-1])
                self.assertGreaterEqual(lag['clamp']['arm'],4)
                self.assertIn('grasp hold recovered; resampling',[row['outcome'] for row in log])
                self.assertEqual(log[-1]['outcome'],'verified pickup only; supported recovery')
                self.assertEqual({p for p,_,_ in writes},{'clamp','test-lift'})
                self.assertGreater(len(queries),sum(p == 'clamp' for p,_,_ in writes))
        code,writes,log,_ = self.replay(clamp_entry=cases[0],encoder_lag={},outside_stroke=True)
        self.assertNotEqual(code,0)
        self.assertEqual(len(writes),1)
        self.assertTrue(log[-1]['first_failure'])

    def test_recorded_rook_through_withdrawal_with_lag(self):
        lag = {}
        code,writes,log,_ = self.replay(pickup=False,full_move=('rook','d4','d7'),release='open',
                                        encoder_lag=lag,loaded_shift=4)
        self.assertEqual(code,0,log[-1])
        self.assertEqual(log[-1]['outcome'],'operator verified ACT release')
        self.assertGreaterEqual(lag['clamp']['arm'],4)
        self.assertGreater(lag['carry']['jaw'], 8)
        print('Maximum measured-to-goal residuals (ticks)', lag, flush=True)
        for phase,_ in ctl.SQUARE_PHASES:
            self.assertGreater(max(lag[phase]['arm'],lag[phase]['jaw']),0,phase)
            if phase in ('carry','lower','open','withdraw','observe-end'):
                self.assertTrue(lag[phase]['entry_recheck'],phase)
            self.assertTrue(any(p == phase for p,_,_ in writes),phase)
        self.assertFalse(any(j == 'gripper' for p,j,_ in writes if p in ('test-lift','carry','lower')))

    def test_profiled_approach_and_departures(self):
        for move in [('bishop','d3','c4'), ('pawn','g4','g5'), ('king','f6','e6')]:
            with self.subTest(move=move):
                code,writes,log,_ = self.replay(pickup=False,full_move=move)
                self.assertEqual(code,0,log[-1] if log else move)
                self.assertEqual({p for p,_,_ in writes}, {p for p,_ in ctl.SQUARE_PHASES})
                self.assertFalse(any(j=='gripper' for p,j,_ in writes if p in ('carry','lower')))
                self.assertIn('assisted release',log[-1]['outcome'])

    def test_release_expiring_at_dispatch(self):
        code,writes,log,_ = self.replay(pickup=False,mode='act',release='open',expire_open=True)
        self.assertEqual(code,4,log[-1])
        self.assertFalse(any(p=='open' for p,_,_ in writes))
        self.assertIn('dispatch vetoed',[row['outcome'] for row in log])

    def test_premature_open_above_ceiling(self):
        code,writes,log,queries = self.replay(pickup=False,mode='act',release='open',above_ceiling=True)
        self.assertEqual(code,3,log[-1])
        self.assertFalse(any(p=='open' for p,_,_ in writes))
        self.assertNotIn(('open','place'),queries)


class PreflightScope(unittest.TestCase):
    def test_full_transfer_rejects_pickup_only_certificate(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder/'clearance.json').write_text(json.dumps(dict(trial=1,simulation_passed=True,scope='pickup_only')))
            visual_controller.require_transfer_preflight(folder,1,pickup_only=True)
            with self.assertRaisesRegex(ValueError,'scope'):
                visual_controller.require_transfer_preflight(folder,1)

    def test_bench_stops_at_lift_and_keeps_failed_attempt_for_manual_recording(self):
        bench = import_module('bench_sessions.03_six_piece_transfers.supervised')
        with TemporaryDirectory() as work:
            folder = Path(work)
            def failed(trial, *, output, session, **options):
                self.assertTrue(trial['bench_pickup_only'])
                self.assertTrue(read_json(session)['supervised_piece_act'])
                output.mkdir()
                event = dict(event='supervised_piece_contact', phase='test-lift',
                             outcome='operator stopped or uncertain', first_failure='retention uncertain')
                (output/'samples.jsonl').write_text(json.dumps(event)+'\n')
                return 3
            with (patch.object(bench, 'SESSION', write_mock_session(folder)),
                  patch.object(bench.sys.stdin,'isatty',return_value=True),
                  patch.object(bench.sys.stdout,'isatty',return_value=True),
                  patch.object(bench,'run_trial',side_effect=failed),
                  patch.object(bench.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as recorder):
                args = ['rook','d4','d7','--yaw-deg','0','--output']
                self.assertEqual(bench.main(['pickup',*args,str(folder/'pickup')]),3)
                self.assertEqual(bench.main(['record-demo',*args,str(folder/'demo')]),0)
            recorder.assert_called_once()
            self.assertIn('--record-transfer-trial',recorder.call_args.args[0])
            self.assertEqual(read_json(folder/'pickup/attempt.json')['first_failure'],'retention uncertain')
            self.assertIn('manual demonstration',read_json(folder/'demo/attempt.json')['operator_outcome'])
