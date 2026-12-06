"""Exercise a reconnect without devices, including a disconnect during an ACT query."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from manipulation.controller.pickup_trial import VideoRecorder


class RecorderReconnect(unittest.TestCase):
    def exercise(self, *, changed_size=False):
        try:
            import cv2
        except ModuleNotFoundError:
            self.skipTest('Requires OpenCV')
        recorder = VideoRecorder('camera-by-id', 15, (8, 6))
        events = []
        recorder.on_connection = lambda event, frame: events.append((event, frame))
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        first, unplugged, restored = Mock(), Mock(), Mock()
        first.read.side_effect = [(True, image), (False, None)]
        unplugged.isOpened.return_value = False

        def resumed_read():
            recorder.stop.set()
            return True, image[:2] if changed_size else image

        restored.read.side_effect = resumed_read
        with TemporaryDirectory() as tmp:
            recorder.directory, recorder.origin = Path(tmp), 0.
            writer = Mock()
            with (patch.object(cv2, 'VideoCapture', side_effect=[first, unplugged, restored]) as opens,
                  patch.object(cv2, 'VideoWriter', return_value=writer) as writers,
                  patch.object(recorder.stop, 'wait')):
                recorder._capture()
            self.assertEqual(opens.call_count, 3)
            writers.assert_called_once()
            first.release.assert_called_once()
            unplugged.release.assert_called_once()
            restored.release.assert_called_once()
            rows = list(map(json.loads, (Path(tmp) / 'frames.jsonl').read_text().splitlines()))
            return recorder, events, [r['frame'] for r in rows]

    def test_disconnect_reopens_same_stream_and_preserves_frame_numbers(self):
        recorder, events, frames = self.exercise()
        self.assertEqual(events, [('camera_disconnected', 1), ('camera_reconnected', 1)])
        self.assertEqual(frames, [0, 1])
        self.assertEqual(recorder.close()['frames'], 2)

    def test_changed_resolution_still_fails_after_reconnect(self):
        recorder, events, frames = self.exercise(changed_size=True)
        self.assertEqual(frames, [0])
        self.assertEqual(events, [('camera_disconnected', 1)])
        with self.assertRaisesRegex(RuntimeError, 'dimensions changed'):
            recorder.check()


class PolicyReconnect(unittest.TestCase):
    def test_expired_act_prediction(self):
        try:
            from manipulation.controller import e4_act as act
        except ModuleNotFoundError as exc:
            if exc.name in ('torch', 'cv2'):
                self.skipTest(str(exc))
            raise
        for case in ('completed late', 'still running', 'operator stop', 'model error', 'fail fast'):
            with self.subTest(case=case):
                self.check_expiry(act, case)

    def check_expiry(self, act, case):
        policy = object.__new__(act.GraspACT)
        policy.digest = 'test'
        cams = {v: SimpleNamespace(count=1, latest_sample=(0, 0., 0)) for v in act.VIEWS}
        frame = 0
        submissions = []
        log = Mock()
        # A query starts on frame 2. At 8 Hz the first cycle past its
        # one-second limit is frame 11. Vary completion across that cycle.
        finished_at = 11 if case == 'completed late' else 14

        def cycle():
            nonlocal frame
            frame += 1
            if case == 'operator stop' and frame == 12:
                raise InterruptedError('operator stop')
            self.assertLess(frame, 20)
            for cam in cams.values():
                cam.latest_sample = (frame, frame / 8, frame)

        def feedback():
            return frame / 8, {'gripper': frame}, [c.latest_sample for c in cams.values()]

        def submit(predict, frames, ticks, calibration):
            submissions.append((list(frames), ticks.copy()))
            if len(submissions) == 1:
                def late_result():
                    self.assertGreaterEqual(frame, finished_at)
                    if case == 'model error':
                        raise ValueError('bad model output')
                    return {'intent': 'close'}
                return SimpleNamespace(done=lambda: frame >= finished_at, result=late_result)
            return SimpleNamespace(done=lambda: True, result=lambda: {'intent': 'hold'})

        pool = Mock()
        pool.submit.side_effect = submit
        errors = {'operator stop': InterruptedError, 'model error': ValueError, 'fail fast': RuntimeError}
        with (patch.object(act, 'ThreadPoolExecutor', return_value=pool),
              patch.object(act, 'time', monotonic=lambda: frame / 8)):
            def query():
                return policy.query('grasp', cams, cycle, feedback, {}, 0., log,
                                    wait_for_cameras=case != 'fail fast', return_action=True)
            if case in errors:
                with self.assertRaises(errors[case]):
                    query()
                self.assertEqual(len(submissions), 1)
                self.assertNotIn('act_decision', [c.args[0] for c in log.call_args_list])
            else:
                result = query()
                fresh = finished_at + 2
                self.assertEqual(submissions, [([2, 2], {'gripper': 2}), ([fresh, fresh], {'gripper': fresh})])
                self.assertEqual(result['intent'], 'hold')
                self.assertEqual(result['observation_time'], fresh / 8)
                self.assertEqual([c.args[0] for c in log.call_args_list], ['act_prediction_expired', 'act_decision'])
        pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_wait_for_new_frames_and_discard_interrupted_prediction(self):
        try:
            from manipulation.controller import e4_act as act
        except ModuleNotFoundError as exc:
            if exc.name in ('torch', 'cv2'):
                self.skipTest(str(exc))
            raise
        for stage in ('grasp', 'place'):
            with self.subTest(stage=stage):
                cams = {v: SimpleNamespace(count=1, latest_sample=None, connection_generation=1) for v in act.VIEWS}
                clock = 0
                predictions = []

                def cycle():
                    nonlocal clock
                    clock += 1
                    for name, camera in cams.items():
                        if name == 'wrist' and clock < 42:
                            continue
                        camera.latest_sample = (camera.count, clock / 10, clock)
                        camera.count += 1

                def feedback():
                    return clock / 10, {}, [c.latest_sample for c in cams.values()]

                def submit(predict, frames, ticks, calibration):
                    predictions.append(tuple(frames))
                    if len(predictions) == 1:
                        cams['wrist'].connection_generation += 1
                        cams['wrist'].latest_sample = None
                    return SimpleNamespace(done=lambda: True, result=lambda: {'intent': 'hold'})

                policy = object.__new__(act.GraspACT)
                policy.digest = 'test'
                pool = Mock()
                pool.submit.side_effect = submit
                log = Mock()
                with (patch.object(act, 'ThreadPoolExecutor', return_value=pool),
                      patch.object(act, 'time', monotonic=lambda: clock / 10)):
                    result = policy.query(stage, cams, cycle, feedback, {}, 0., log, return_action=True, wait_for_cameras=True)
                self.assertEqual(len(predictions), 2)
                self.assertGreaterEqual(predictions[0][1], 43)
                self.assertGreater(predictions[1][1], predictions[0][1])
                self.assertEqual(result['camera_generations']['wrist'], 2)
                self.assertEqual([c.args[0] for c in log.call_args_list],
                                 ['act_camera_wait', 'act_camera_resumed', 'act_decision'])
