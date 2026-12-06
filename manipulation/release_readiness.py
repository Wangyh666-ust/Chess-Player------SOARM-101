"""Optional release permission from causal wrist poses, never contact truth."""

from collections import deque
import math

import numpy as np

from manipulation.wrist_feedback import feedback_features, tilt_features


class ReleaseReadiness:
    """Require fresh, centred, near-resting, upright and stable observations.

    This is a visual estimate of readiness, not proof of board contact. Begin
    after the supervisor holds the arm; count distinct captures after that time.
    A bounded timeout belongs to the supervisor, which keeps the gripper holding.
    """

    def __init__(self, config):
        required = {'xy_m', 'height_m', 'tilt_deg', 'stability_m', 'duration_s',
                    'samples', 'max_age_s', 'min_confidence', 'timeout_s'}
        if set(config) != required or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in config.values()):
            raise ValueError('Invalid release-readiness bounds')

        if (type(config['samples']) is not int or config['samples'] < 2
                or config['tilt_deg'] >= 90 or config['min_confidence'] > 1
                or config['max_age_s'] > .25
                or config['timeout_s'] <= config['duration_s'] + config['max_age_s']):
            raise ValueError('Inconsistent release-readiness bounds')

        self.config = dict(config)
        self.reset()

    def reset(self):
        """Discard readiness history between transfers."""
        self.started_at = None
        self.samples = deque(maxlen=self.config['samples'])
        self.audit = []

    def start(self, now_s):
        """Start one bounded wait when ACT first requests opening."""
        if self.started_at is not None or not math.isfinite(now_s) or now_s < 0:
            raise ValueError('Readiness wait must start once at a valid time')
        self.started_at = now_s

    def ready(self, observation):
        """Evaluate only public wrist feedback; repeated captures cannot add dwell."""
        now = observation['time_s']
        feedback = observation['wrist_feedback']
        feedback_features(feedback, now)
        if self.started_at is None or now < self.started_at:
            raise ValueError('Readiness wait has not started at this observation time')

        cfg = self.config
        captured = feedback['captured_at_s']
        reason = None
        error = np.asarray(feedback['destination_error_board_m'])
        up = tilt_features(feedback, now, observation['task_context'])
        tilt = math.degrees(math.acos(float(np.clip(up[2], -1, 1)))) if up[3] else None

        if not feedback['position_valid'] or not up[3]:
            reason = 'missing_pose'
        elif feedback['age_s'] > cfg['max_age_s'] or feedback['confidence'] < cfg['min_confidence']:
            reason = 'stale_or_low_confidence'
        elif captured < self.started_at:
            reason = 'capture_before_hold'
        elif np.linalg.norm(error[:2]) > cfg['xy_m']:
            reason = 'off_centre'
        elif abs(error[2]) > cfg['height_m']:
            reason = 'wrong_height'
        elif tilt > cfg['tilt_deg']:
            reason = 'tilted'

        if reason:
            self.samples.clear()
        elif self.samples and captured <= self.samples[-1][0]:
            reason = 'repeated_capture'
        else:
            if self.samples and captured - self.samples[-1][0] > cfg['max_age_s'] + 1e-9:
                self.samples.clear()
            self.samples.append((captured, error.copy()))
            span = self.samples[-1][0] - self.samples[0][0]
            positions = np.asarray([p for _, p in self.samples])
            spread = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1).max()
            if spread > cfg['stability_m']:
                reason = 'moving_or_noisy'
            elif len(self.samples) < cfg['samples'] or span + 1e-9 < cfg['duration_s']:
                reason = 'insufficient_dwell'

        self.audit.append(dict(time_s=now, captured_at_s=captured,
                               error_board_m=error.tolist(), tilt_deg=tilt,
                               ready=reason is None, reason=reason,
                               distinct_samples=len(self.samples)))
        return reason is None
