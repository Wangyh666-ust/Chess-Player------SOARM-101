import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import numpy as np
    import cv2
    from robot_calibration.collection import start_registration as reg
except ModuleNotFoundError as exc:
    if exc.name.split('.')[0] not in ('cv2', 'numpy', 'scipy'):
        raise
    raise unittest.SkipTest('Registration needs OpenCV, NumPy and SciPy')


class StartupRegistrationTest(unittest.TestCase):
    def setUp(self):
        # Inject decoded corners so projection and transform tests do not depend
        # on local teaching videos.
        self.reg = reg.Registration.__new__(reg.Registration)
        self.reg.detector = Mock()
        self.reg.anchors = {1, 4, 5, 8}
        self.reg.height_m = reg.BENCH_BOARD_HEIGHT_M
        self.reg.lens = dict(model='brown5', image_size_wh=[1920, 1080],
                             camera_matrix=[[1200, 0, 960], [0, 1200, 540], [0, 0, 1]],
                             distortion=[0.] * 5)
        _, self.reg.board = reg.load_target(Path('robot_calibration/configs/board_target.json'))
        corners = np.array([[0, 0, 0], [.019, 0, 0], [.019, .019, 0], [0, .019, 0]])
        self.reg.geometry = {20: corners + [.03, -.03, .016],
                             22: corners + [-.02, -.02, .04]}
        self.frame = np.zeros((1080, 1920), np.uint8)

    def observe(self, board_in_base, camera_shift=0.):
        camera = np.eye(4)
        camera[:3, :3] = cv2.Rodrigues(np.array([2.9, .1, .02]))[0]
        camera[:3, 3] = [-.05 + camera_shift, .1, .9]
        geometry = {i: np.asarray(x)/1000 for i, x in self.reg.board.items()}
        for i, xyz in self.reg.geometry.items():
            geom = np.c_[xyz, np.ones(4)] @ np.linalg.inv(board_in_base).T
            geometry[i] = geom[:, :3]
        k = np.array(self.reg.lens['camera_matrix'], dtype=float)
        corners = []
        for xyz in geometry.values():
            xyz = xyz @ camera[:3, :3].T + camera[:3, 3]
            uv = xyz @ k.T
            corners.append((uv[:, :2] / uv[:, 2:]).astype(np.float32)[None])
        self.reg.detector.detectMarkers.return_value = corners, np.array(list(geometry))[:, None], []
        return self.reg.measure(self.frame)

    def test_game_waits_for_markers_and_uses_fourteen_frames_after_reconnect(self):
        camera = Mock(latest_sample=None, connection_generation=0)
        now = 0.
        def poll():
            nonlocal now
            now += 1
            if now == 8:
                camera.connection_generation += 1
            camera.latest_sample = (int(now), now, object()) if now < 8 or now > 40 else None
        registration = Mock()
        registration.measure.side_effect = lambda frame: {}
        with (patch.object(reg, 'Registration', return_value=registration),
              patch.object(reg, 'median_fit'), patch.object(reg, 'displacement', return_value=(np.zeros(3), 0.)),
              patch.object(reg, 'time', monotonic=lambda: now, sleep=lambda _: None),
              patch.object(reg, 'write_json') as save):
            reg.capture_registration(camera, [], Path('.'), poll, wait_for_markers=True)
        self.assertEqual([r['frame'] for r in save.call_args.args[1]['observations']], list(range(41, 55)))

    def test_c6_capture_replaces_covered_anchor_only_for_c6(self):
        for square, anchors in (('c6', {1, 4, 5, 6}), ('d4', {1, 4, 5, 8})):
            with self.subTest(square=square):
                camera = Mock(latest_sample=None)
                frames = iter(range(1, 15))

                def poll():
                    i = next(frames)
                    camera.latest_sample = (i, float(i), self.frame)

                def observe(_):
                    self.assertEqual(self.reg.anchors, anchors)
                    return dict(q=[0., 0., 0.], residuals_m=[[0., 0., 0.]])

                self.reg.anchors = {1, 4, 5, 8}
                with (patch.object(reg, 'Registration', return_value=self.reg),
                      patch.object(self.reg, 'measure', side_effect=observe),
                      patch.object(self.reg, 'reference', side_effect=observe),
                      patch.object(reg, 'write_json') as save):
                    reg.capture_registration(camera, [], Path('.'), poll, square=square)
                self.assertEqual(len(save.call_args.args[1]['observations']), 14)

    def test_detect_base_change_independent_of_camera_shift(self):
        old = reg.level_pose([.115, .102, -1.59])
        new = reg.level_pose([.117, .101, -1.58])
        a, b = self.observe(old), self.observe(new, camera_shift=.012)
        for key, file_x in [('e4', 4.5), ('f4', 5.5)]:
            shift, yaw = reg.displacement(a, b, key)
            expected = ((new-old) @ [file_x*.202/8, 3.5*.198/8, 0, 1])[:3]
            np.testing.assert_allclose(shift, expected, atol=1e-5)
            self.assertAlmostEqual(yaw, .01, places=4)

    def test_game_discards_unstable_batch_before_accepting_registration(self):
        camera = Mock(latest_sample=None, connection_generation=0)
        frames = iter(range(1, 29))
        def poll():
            index = next(frames)
            camera.latest_sample = (index, float(index), object())

        def displacement(first, second, square):
            shift = .002 if second.get('last_frame') == 14 else 0.
            return np.array([shift, 0., 0.]), 0.

        with (patch.object(reg, 'Registration') as registration,
              patch.object(reg, 'median_fit', side_effect=lambda rows: {'last_frame': rows[-1]['frame']}),
              patch.object(reg, 'displacement', side_effect=displacement),
              patch.object(reg, 'write_json') as save):
            registration.return_value.measure.side_effect = lambda _: {}
            reg.capture_registration(camera, [], Path('.'), poll, wait_for_markers=True)
        self.assertEqual([s['frame'] for s in save.call_args.args[1]['observations']], list(range(15, 29)))

    def test_game_recollects_when_two_valid_half_batches_disagree_on_marker_geometry(self):
        camera = Mock(latest_sample=None, connection_generation=0)
        frames = iter(range(1, 29))
        def poll():
            i = next(frames)
            camera.latest_sample = (i, float(i), i)

        def observation(i):
            offset = -.001 if 1 <= i <= 7 else .001 if 8 <= i <= 14 else 0.
            return dict(q=[0., 0., 0.], residuals_m=[[offset, 0., 0.]])

        with (patch.object(reg, 'Registration') as registration, patch.object(reg, 'write_json') as save):
            registration.return_value.reference.return_value = observation(0)
            registration.return_value.measure.side_effect = observation
            reg.capture_registration(camera, [], Path('.'), poll, wait_for_markers=True)
        self.assertEqual([s['frame'] for s in save.call_args.args[1]['observations']], list(range(15, 29)))

    def test_missing_marker_aborts(self):
        self.reg.detector.detectMarkers.return_value = [], np.array([[1], [4], [20]]), []
        with self.assertRaisesRegex(ValueError, r'20, 22'):
            self.reg.measure(self.frame)
