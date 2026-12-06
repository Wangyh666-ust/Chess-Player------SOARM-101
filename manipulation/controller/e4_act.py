"""Two isolated ACT queries for the supervised e4 pickup."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import json

import cv2
import numpy as np
import torch

from manipulation.calibration import arm_from_model, encoder_act_state
from robot_calibration.records import sha256

MODEL = Path('runs/remote/e4-close-size-r1/grasp-inference.pt')
D4_PICKUP_MODEL = Path('runs/manipulation/r28-pickup-act/output/pickup.pt')
D4_PICKUP_SHA256 = 'a7a156cd5fb09f05554e3b87858228aa993829a5cf1ec66c2cd97321cf7e3bcb'
BENCH_KNIGHT_PICKUP_MODEL = Path('runs/manipulation/knight-pickup-dec04/output/pickup.pt')
BENCH_KNIGHT_PICKUP_SHA256 = '6bab2624cf355d29b8d135fd88e5e0e783bc540b1c4521ef851e29c71daf8be7'
B5_PLACEMENT_MODEL = Path('runs/remote/e4-act-stages-r1/place.pt')
VIEWS = ('fixed', 'wrist')


class HeightAwareRelease:
    """Frozen b5 release head paired with its trained placement ACT."""
    path = Path('runs/manipulation/r29-placement-review/release-head.json')

    def __init__(self, parent_digest):
        self.digest = sha256(self.path)
        artifact = json.loads(self.path.read_text())
        if (self.digest != '14f47effe9075faed7c7454f63fcf397533ef34294564a26923172bacd89e0ec'
                or artifact['parent'] != parent_digest):
            raise ValueError('Height-aware release head or parent ACT differs from the evaluated pair')
        self.params = artifact['height_and_act']

    def score(self, upper_mm, logits):
        inputs = (-upper_mm, logits[0] - max(logits[1:]))
        margin = self.params['bias'] + sum(w * (x - c) for w, x, c in
                                           zip(self.params['weights'], inputs, self.params['center'], strict=True))
        if not np.isfinite(margin):
            raise ValueError('Nonfinite height-aware release score')
        return float(margin)


class GraspACT:
    def __init__(self, profile, model_path=MODEL, views=2, state_size=6, *, expected_digest=None):
        self.profile = profile
        self.digest = sha256(model_path)
        if expected_digest is not None and self.digest != expected_digest:
            raise ValueError(f'ACT checkpoint differs from the evaluated model at {model_path}')
        torch.set_num_threads(2)
        self.model = torch.jit.load(str(model_path), map_location='cpu').eval()
        with torch.inference_mode():
            self.model(torch.zeros(1, state_size), torch.zeros(1, views, 3, 180, 320, dtype=torch.uint8))

    @torch.inference_mode()
    def predict(self, frames, ticks, calibration, delta=()):
        state = [*encoder_act_state(self.profile, calibration, ticks), *delta]
        images = [cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)[:, :, ::-1].transpose(2, 0, 1)
                  for frame in frames]
        arm, logits = self.model(torch.tensor([state], dtype=torch.float32),
                                 torch.from_numpy(np.stack(images)[None]))
        if not torch.isfinite(arm).all() or not torch.isfinite(logits).all():
            raise ValueError('Nonfinite ACT output')
        shoulder = arm_from_model(self.profile, arm[0].tolist())['shoulder_lift']
        action = int(logits[0].argmax())
        return dict(close_step={1: .25, 3: .5}.get(action), shoulder_delta_deg=shoulder - arm_from_model(self.profile, state[:5])['shoulder_lift'],
                    intent=('open', 'close', 'hold', 'close')[action],
                    shoulder_target_deg=shoulder,
                    arm_model_rad=arm[0].tolist(), logits=logits[0].tolist(), state=state)

    def query(self, stage, cameras, cycle, feedback, calibration, origin, log, *, return_action=False,
              wait_for_cameras=False, trace_contact=False):
        views = [cameras[name] for name in VIEWS]

        def generations():
            return tuple(getattr(cam, 'connection_generation', 0) for cam in views)

        def frame_numbers():
            return [sample[0] if (sample := cam.latest_sample) is not None else cam.count - 1 for cam in views]

        first = frame_numbers()
        generation = generations()
        deadline = time.monotonic() + 3
        waiting = False
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            while True:
                cycle()
                when, ticks, pair = feedback()
                if generations() != generation:
                    generation = generations()
                    first = frame_numbers()
                if not all(f is not None and f[0] >= i + 2 and 0 <= when - (origin + f[1]) <= .15
                           for f, i in zip(pair, first)):
                    if time.monotonic() >= deadline:
                        if not wait_for_cameras:
                            raise RuntimeError('No fresh aligned ACT camera pair and encoder feedback')
                        if not waiting:
                            log('act_camera_wait', dict(stage=stage))
                            print(f'{stage}: holding for fresh fixed and wrist images. S stops.', flush=True)
                            waiting = True
                    continue
                prediction = pool.submit(self.predict, [f[2] for f in pair], ticks, calibration)
                expires_at = when + 1
                while not prediction.done() and time.monotonic() <= expires_at:
                    cycle()
                expired = time.monotonic() > expires_at
                if expired:
                    if not wait_for_cameras:
                        raise RuntimeError('ACT decision stale')
                    log('act_prediction_expired', dict(stage=stage, observation_time=when))
                    # Keep servicing the powered hold until the worker is free.
                    # Only then take new images and encoders for the retry.
                    while not prediction.done():
                        cycle()
                result = prediction.result()
                if wait_for_cameras and (expired or generations() != generation
                                         or any(cam.latest_sample is None for cam in views)):
                    if trace_contact:
                        log('act_decision_vetoed', dict(stage=stage, model_sha256=self.digest,
                                                        observation_time=when, ticks=ticks,
                                                        frames={v:f[0] for v,f in zip(VIEWS,pair)},
                                                        outcome='expired or disconnected observation', command=None, **result))
                    first = frame_numbers()
                    continue
                break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if wait_for_cameras:
            result.update(observation_time=when, camera_generations=dict(zip(VIEWS, generation)))
        if waiting:
            log('act_camera_resumed', dict(stage=stage))
        log('act_decision', dict(stage=stage, model_sha256=self.digest, ticks=ticks,
                                 feedback_monotonic=when, frames={v: list(f[:2]) for v,f in zip(VIEWS,pair)},
                                 **result))
        if trace_contact:
            result.update(model_sha256=self.digest, frames={v: f[0] for v,f in zip(VIEWS,pair)},
                          observation_ticks=dict(ticks))
        if stage == 'place':
            return result | {'observation_ticks': dict(ticks)}
        if return_action:
            return result
        # A provisional hold uses the smaller confirmation tap if two
        # consecutive commanded taps have not yet agreed on jaw position.
        self.close_step = result['close_step'] or .25
        if stage == 'close_check' and result['intent'] == 'close':
            return None
        expected = {'grasp': 'close', 'lift': 'hold', 'close_check': 'hold'}[stage]
        if result['intent'] != expected:
            log('act_phase_mismatch', dict(stage=stage, predicted=result['intent'], expected=expected))
            raise RuntimeError(f'ACT predicted {result["intent"]} at {stage}; {expected} required')
        if stage in ('lift', 'close_check'):
            log('act_lift_gripper', dict(predicted='hold', applied='hold'))
        return result['shoulder_target_deg']
