"""Local e4 pickup, operator-controlled carry, and f4 placement."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import time

import numpy as np

from manipulation.calibration import arm_from_model
from robot_calibration.records import ARM, sha256
from robot_calibration.analysis.knight_pickup_check import check
from manipulation.controller.f4_lift import PLACEMENT, close_until_repeat, lift_by_feedback, tap_to

MODELS = Path('runs/remote/e4-act-stages-r1')
PICKUP_CHECK = Path('runs/remote/e4-pickup-check-sideways-r1/pickup-check.pt')
# Terminal jog keys are enabled exclusively during manual carry.
JOG = {key: (joint, direction)
       for joint, plus, minus in zip(ARM, 'qwert', 'azdfg')
       for key, direction in ((plus, 1), (minus, -1))}


class WristPair:
    def __init__(self, camera):
        self.lock = Lock()
        self.recent = deque(maxlen=12)
        self.reset()
        camera.policy_frame_sink = self.capture

    def reset(self):
        with self.lock:
            self.close_time = None
            self.before = None
            self.after = None

    def capture(self, frame):
        with self.lock:
            self.recent.append(frame)
            if self.close_time is not None:
                if frame[2] < self.close_time:
                    self.before = frame
                elif self.after is None and frame[1] >= self.close_time and frame[2] >= self.close_time + .1:
                    self.after = frame

    def commanded(self, when):
        with self.lock:
            self.close_time = when
            self.before = next((f for f in reversed(self.recent) if f[2] < when), None)
            self.after = next((f for f in self.recent if f[1] >= when and f[2] >= when + .1), None)

    def observe(self, current):
        with self.lock:
            if self.close_time is None:
                return [current[2], current[2]], [current[0], current[0]]
            post = self.after
            if post is None or post[0] > current[0]:
                post = next((f for f in reversed(self.recent)
                             if f[1] >= self.close_time and f[0] <= current[0]), None)
            if self.before is None or post is None:
                raise RuntimeError('Missing before/after wrist frames for the commanded close')
            return [self.before[3], post[3]], [self.before[0], post[0]]


class Stages:
    def __init__(self, profile, wrist_camera, temporal_place=False):
        import torch
        from .e4_act import GraspACT
        self.grasp = GraspACT(profile, MODELS/'grasp.pt', views=4)
        self.place = (GraspACT(profile, Path('runs/remote/f4-placement-wrist-alignment-r1/place.pt'), views=3, state_size=12)
                      if temporal_place else GraspACT(profile, MODELS/'place.pt'))
        self.recovery = GraspACT(profile, MODELS/'recovery.pt')
        self.checker = torch.load(PICKUP_CHECK, map_location='cpu', weights_only=True)
        self.pair = WristPair(wrist_camera)
        self.upper_checker = torch.load(MODELS/'upper-check.pt', map_location='cpu', weights_only=True)
        self.digests = dict(grasp=self.grasp.digest, place=self.place.digest, recovery=self.recovery.digest,
                            checker=sha256(PICKUP_CHECK), upper_checker=sha256(MODELS/'upper-check.pt'))
        self.last_jaw_goal = None

    def command(self, goal, when, *, repeated_close=False):
        jaw = goal['gripper']
        if repeated_close or (self.last_jaw_goal is not None and jaw < self.last_jaw_goal):
            self.pair.commanded(when)
        self.last_jaw_goal = jaw

    def verdict(self, before, after):
        import torch
        result = check(before, after)
        model = self.checker
        branch = 'upper_and_lower'
        if 'board_follow_fraction' not in result:
            result = check(before, after, upper_only=True)
            if 'board_follow_fraction' not in result:
                return result
            model = self.upper_checker
            branch = 'upper'
        track = result['tracks']
        upper = np.array(track['upper']['motion'])
        board = np.array(track['board']['motion'])
        # In the taught rank-4 lift, board texture travels down the wrist image.
        if board[1] <= 0:
            return dict(result, decision='uncertain', reason='board motion inconsistent with taught lift')
        features = [upper@board/(board@board)]
        if branch == 'upper_and_lower':
            lower = np.array(track['lower']['motion'])
            features.extend((lower@board/(board@board), np.linalg.norm(upper-lower)))
        else:
            features.append(np.linalg.norm(upper))
        features.append(np.linalg.norm(board))
        if branch == 'upper_and_lower' and model['mean'].numel() == 6:
            board_travel = features[3]
            features.extend((features[0] * board_travel, features[1] * board_travel))
        x = (torch.tensor(features, dtype=torch.float32) - model['mean']) / model['scale']
        weights = model['weights']
        score = torch.sigmoid(weights['weight']@x+weights['bias']).item()
        return dict(result, features=features, branch=branch, score=score, decision='lifted' if score >= .5 else 'miss')

    def execute(self, controller, cycle, move, feedback, registers, calibration, origin, log, *, source='e4', destination='f4', carry=None, inspect_open=None, lift_write=None, manual_place=None):
        pool = ThreadPoolExecutor(max_workers=1)
        def query(actor, stage):
            start = time.monotonic()
            while time.monotonic()-start < 3:
                previous = feedback()
                cycle()
                when, ticks, samples = feedback()
                if all(f is not None and start <= origin+f[1] <= when and when-origin-f[1] <= .15 for f in samples):
                    break
            else:
                raise RuntimeError('No fresh paired frames for '+stage)
            frames = [f[2] for f in samples]
            ids = [f[0] for f in samples]
            if actor is self.grasp:
                extra, pair_ids = self.pair.observe(samples[1])
                frames.extend(extra)
                ids.extend(pair_ids)
            extra_state = ()
            if actor is self.place and carry is not None:
                if previous is None or not 0 < when-previous[0] <= .2:
                    raise RuntimeError('Missing consecutive placement feedback')
                with self.pair.lock:
                    prev_frame = next((f for f in self.pair.recent if f[0]==ids[1]-1), None)
                if prev_frame is None or not 0 < samples[1][1]-prev_frame[2] <= .15:
                    raise RuntimeError('Missing adjacent wrist frame for placement')
                frames.insert(1,prev_frame[3])
                ids.insert(1,prev_frame[0])
                extra_state = ([ticks[j]-previous[1][j] for j in (*ARM,'gripper')],)
            task = pool.submit(actor.predict, frames, ticks, calibration, *extra_state)
            while not task.done():
                cycle()
                if time.monotonic()-when > 1:
                    raise RuntimeError(stage+' inference stale')
            result = task.result()
            log('policy_decision', dict(stage=stage, frames=ids, feedback_monotonic=when,
                                        ticks=ticks, model_sha256=actor.digest, **result))
            return result, samples[1], ticks

        def local_descent(actor, phase, floor, open_ticks):
            # The operator supplies lateral alignment. These stages execute the learned
            # shoulder target in local jog increments and hand open intent to the jaw.
            for _ in range(64):
                result, _, ticks = query(actor, phase)
                if result['intent'] == 'open':
                    if open_ticks <= ticks['gripper']:
                        raise RuntimeError(phase+' opening target already passed')
                    if phase == 'place' and inspect_open:
                        inspect_open()
                    move('gripper', open_ticks)
                    cycle()
                    actual = feedback()[1]['gripper']
                    log('release_readback', dict(stage=phase,start=ticks['gripper'],measured=actual,goal=open_ticks))
                    if actual <= ticks['gripper']:
                        raise RuntimeError(phase+' requested opening produced no encoder travel')
                    return
                if result['intent'] != 'hold':
                    raise RuntimeError(phase+' requested unexpected '+result['intent'])
                # Recover commanded increments from the exported absolute model targets.
                target_deg = arm_from_model(actor.profile, result['arm_model_rad'])
                observed_deg = arm_from_model(actor.profile, result['state'][:5])
                axes = ('shoulder_lift', 'wrist_flex') if phase == 'place' else ('shoulder_lift',)
                joint = max(axes, key=lambda j: abs(target_deg[j]-observed_deg[j]))
                delta = round((target_deg[joint]-observed_deg[joint])*4095/360)
                if phase == 'place' and delta == 0:
                    # A stationary hold is a valid placement action between lowering taps.
                    log('placement_hold', dict(joint=joint, measured=ticks[joint]))
                    continue
                current = ticks[joint]
                step = max(-6, min(6, delta))
                if joint == 'shoulder_lift':
                    step = min(step, floor-current)
                    if step <= 0:
                        raise RuntimeError(f'{phase}: no usable downward step ({delta} ticks, current {current}, floor {floor})')
                if step == 0:
                    raise RuntimeError(phase+' requested hold without movement')
                goal = controller.raw(controller.goal)[joint]
                # A manual tap is relative to the previous written goal. Accumulate
                # the ACT increment even if gravity took up the last encoder tick.
                target = (current if lift_write else goal) + step
                if joint == 'shoulder_lift':
                    target = min(target, floor)
                if target == (current if lift_write else goal):
                    raise RuntimeError(phase+' reached its local descent limit without open intent')
                log('policy_tap', dict(stage=phase, joint=joint, delta=delta, measured=current, applied_target=target))
                move(joint, target)
            raise RuntimeError(phase+' did not reach release')

        def inspect_lift(reference, from_ticks, higher):
            settled = time.monotonic()
            while True:
                cycle()
                when,ticks,pair=feedback()
                if pair[1] is not None and settled+.3 <= origin+pair[1][1] <= when:break
                if time.monotonic()-settled>3:raise RuntimeError('No settled post-lift wrist frame')
            verdict = self.verdict(reference[2], pair[1][2])
            log('pickup_check',dict(attempt=attempt,before=reference[0],higher_check=higher,after=pair[1][0],
                                    start_ticks=from_ticks,end_ticks=ticks['shoulder_lift'],**verdict))
            print('Pickup check:',verdict['decision'],flush=True)
            return verdict, pair[1]

        try:
            self.last_jaw_goal = controller.goal['gripper']
            for attempt in (1, 2):
                cycle()
                if controller.gripper_ticks < PLACEMENT[source][5]:
                    move('gripper', PLACEMENT[source][5])
                self.pair.reset()
                first, _, _ = query(self.grasp, 'grasp')
                if first['intent'] != 'close':
                    raise RuntimeError('Expected a close request at pickup start')
                close_step = first['close_step']
                before = None
                shoulder_target = None
                def evaluate_close():
                    nonlocal close_step, before, shoulder_target
                    result, before, _ = query(self.grasp, 'close_check')
                    close_step = result['close_step'] or .25
                    shoulder_target = result['shoulder_target_deg']
                    if result['intent'] == 'hold': return shoulder_target
                    if result['intent'] != 'close': raise RuntimeError('Unexpected pickup intent')
                    return None
                target = close_until_repeat(controller,cycle,log,controller.gripper_ticks,evaluate_close,
                                            close_step=lambda: close_step, confirmed_close_target=lambda: shoulder_target)
                cycle()
                start, _ = registers()
                measured = controller.arm.normalized_positions({'shoulder_lift': start})['shoulder_lift']
                up = round((measured-target)*4095/360)
                if up < 1: raise RuntimeError('Confirmed grasp prediction has no whole upward tick')
                # Use the 20-tick stroke demonstrated on the e4 return setup.
                floor = start - 20
                # Leave four ticks for delayed encoder travel at the end of the lift.
                highest_target = floor + 4
                lift_by_feedback(lift_write or move,cycle,registers,max(start-up, highest_target),floor,log)
                verdict, first_hover = inspect_lift(before, start, False)
                if verdict['decision']=='uncertain' and carry is not None:
                    current, _ = registers()
                    if current > highest_target:
                        higher = max(highest_target, current - 8)
                        log('pickup_recheck_lift', dict(measured=current, target=higher, limit=floor))
                        lift_by_feedback(lift_write or move,cycle,registers,higher,floor,log)
                        verdict, _ = inspect_lift(first_hover, current, True)
                if verdict['decision']=='lifted': break
                if verdict['decision']=='uncertain' and carry is not None:
                    # The supervised planner checks clearance with the operator before motion.
                    break
                if verdict['decision']!='miss':raise RuntimeError('Pickup check uncertain: '+verdict.get('reason','unknown'))
                local_descent(self.recovery,'recovery',start,PLACEMENT[source][5])
            else: raise RuntimeError(f'Second pickup missed; recovery returned to {source}')
            if carry:
                carry(source, destination, verdict)
            else:
                print('Manual carry to f4. Joint taps of 0.25 degrees: Q/A pan, W/Z shoulder, E/D elbow, R/F wrist flex, T/G roll (+/−). Enter at the centered low placement hover starts ACT set-down. S stops.',flush=True)
                controller.arm.operator.manual_carry=True
                try:
                    while True:
                        key=cycle(holding=True)
                        if key=='next':break
                        if key in JOG:
                            joint,sign=JOG[key]
                            tap_to(controller,joint,controller.goal[joint]+sign*.25,cycle)
                finally:
                    controller.arm.operator.manual_carry=False
            cycle()
            # Nominal supported f4 in the recorded placement is five shoulder ticks
            # below the centered hover. Include the existing eight-tick tracking band.
            start=registers()[0]
            log('planned_carry_finished' if carry else 'manual_carry_finished',dict(destination=destination,ticks=feedback()[1]))
            if manual_place is not None:
                manual_place()
                return
            local_descent(self.place,'place',start+13,PLACEMENT[destination][5])
            print(f'{destination} release completed.', flush=True)
        finally:
            pool.shutdown(wait=False,cancel_futures=True)
