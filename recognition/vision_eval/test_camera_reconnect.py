"""Exercise the recognition capture and JPEG threads without a camera."""
import time
import unittest
from queue import Queue
from unittest.mock import Mock, patch

import cv2
import numpy as np

from async_capture_worker_v3 import CameraWorker


class CameraReconnect(unittest.TestCase):
    def test_repeated_disconnects_keep_sequence_and_encoder_alive(self):
        device = '/dev/v4l/by-id/test-wrist'
        worker = CameraWorker(device, 'wrist', cv2)
        streams = [Queue() for _ in range(3)]
        handles = []
        for value, stream in enumerate(streams, 1):
            handle = Mock()
            handle.isOpened.return_value = True
            stream.put(True)
            handle.grab.side_effect = stream.get
            handle.retrieve.return_value = True, np.full((6, 8, 3), value, dtype=np.uint8)
            handles.append(handle)
        unavailable = Mock()
        unavailable.isOpened.return_value = False

        connections = [handles[0], unavailable, handles[1], unavailable, handles[2]]
        with patch.object(cv2, 'VideoCapture', side_effect=connections) as opened:
            try:
                worker.start()
                for seq, stream in enumerate(streams, 1):
                    deadline = time.monotonic() + 4
                    while worker.snapshot()['seq'] != seq and time.monotonic() < deadline:
                        time.sleep(.01)
                    frame, actual, _, error = worker.native_frame()
                    self.assertEqual((actual, error, int(frame[0, 0, 0])), (seq, None, seq))
                    self.assertEqual(worker.snapshot()['seq'], seq)
                    if seq < len(handles):
                        stream.put(False)
                        while worker.native_frame()[3] is None and time.monotonic() < deadline:
                            time.sleep(.01)
                        self.assertIsNotNone(worker.native_frame()[3])
                        self.assertEqual(worker.native_frame()[1], seq)
            finally:
                for stream in streams:
                    stream.put(False)
                worker.stop()
            self.assertFalse(worker._capture_thread.is_alive())
            self.assertFalse(worker._encoder_thread.is_alive())
            self.assertEqual(opened.call_count, 5)
            self.assertTrue(all(call.args == (device, cv2.CAP_V4L2) for call in opened.call_args_list))
            for handle in handles:
                handle.release.assert_called_once()
