"""Review both live views at the held open-jaw pose before low descent."""
import base64
import time

import cv2
import numpy as np

from robot_calibration.camera_geometry import camera_parameters, project
from robot_calibration.kinematics import board_landmark
from robot_calibration.collection.start_registration import BENCH_CELL_PITCH_M, Registration


def draw_directions(frame, labels, points, origin):
    """Show local board directions without overlaying the knight or pads."""
    origin = np.asarray(origin)
    for label, vector in zip(labels, points[1:] - points[0], strict=True):
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length <= 0:
            continue
        point = origin + np.rint(36 * vector / length).astype(int)
        cv2.arrowedLine(frame, tuple(origin), tuple(point), (255, 200, 25), 2, tipLength=.22)
        cv2.putText(frame, label, tuple(point + (2, -3)), cv2.FONT_HERSHEY_SIMPLEX, .47,
                    (255, 200, 25), 1, cv2.LINE_AA)


def review_open_jaws(images, registration, poll_hold, *, select_shift):
    """Read the operator's visual correction in board millimetres, with no motion during review."""
    import tkinter as tk
    from tkinter import ttk

    fixed = images['fixed'].copy()
    wrist = images['wrist'].copy()
    camera = registration[len(registration) // 2]['board']
    registered = Registration()
    lens = camera_parameters(registered.lens, fixed.shape[1::-1])
    pose = np.r_[camera['rvec_rad'], camera['translation_m']]
    center = board_landmark('d4', BENCH_CELL_PITCH_M, .012)[:3]
    directions = [('a-file', (-1, 0)), ('h-file', (1, 0)), ('rank 1', (0, -1)), ('rank 8', (0, 1))]
    points = np.array([center, *(center + .015 * np.r_[xy, 0.] for _, xy in directions)])
    pixels = project(points, pose, *lens).round().astype(int)
    x, y = pixels[0]
    h, w = fixed.shape[:2]
    if not 0 <= x < w or not 0 <= y < h:
        raise ValueError('The registered d4 square is outside the fixed view')
    fixed = fixed[max(0, y-155):min(h, y+155), max(0, x-250):min(w, x+250)]
    labels = [label for label, _ in directions]
    draw_directions(fixed, labels, pixels, (76, 65))
    poll_hold()
    corners, ids, _ = registered.detector.detectMarkers(wrist)
    if ids is not None:
        for tag, corners_px in zip(ids.ravel(), corners, strict=True):
            if tag in registered.board:
                target = np.asarray(registered.board[tag], dtype=np.float32)[:, :2].copy()
                matrix = cv2.getPerspectiveTransform(target, corners_px[0].astype(np.float32))
                projected = cv2.perspectiveTransform(np.asarray([1000 * points[:, :2]], dtype=np.float32), matrix)[0]
                draw_directions(wrist, labels, projected, (135, 96))
                break

    poll_hold()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError('Open-jaw alignment requires a local graphical session') from exc
    root.title('Open-jaw alignment over d4')
    images_on_screen = []
    shift = np.zeros(2)
    choice = None
    finished = False

    def finish(accepted):
        nonlocal choice, finished
        choice = shift.tolist() if accepted else None
        finished = True

    root.protocol('WM_DELETE_WINDOW', lambda: finish(False))
    root.bind('<KeyPress-s>', lambda _event: finish(False))
    try:
        for column, (label, frame) in enumerate((('Fixed', fixed), ('Wrist', wrist))):
            poll_hold()
            width = 540
            scaled = cv2.resize(frame, (width, round(width * frame.shape[0] / frame.shape[1])))
            ok, data = cv2.imencode('.png', scaled)
            if not ok:
                raise RuntimeError(f'Could not display the {label.lower()} camera frame')
            photo = tk.PhotoImage(data=base64.b64encode(data.tobytes()))
            images_on_screen.append(photo)
            ttk.Label(root, text=label).grid(row=0, column=column)
            ttk.Label(root, image=photo).grid(row=1, column=column)
        hint = ('Check both views. If one pad is closer, select a jaw shift toward that pad using the fixed-view arrows.'
                if select_shift else 'Check that both open pads clear the knight. Continue only if the knight is centered between them.')
        ttk.Label(root, text=hint, wraplength=950).grid(row=2, columnspan=2, pady=6)
        buttons = ttk.Frame(root)
        buttons.grid(row=3, columnspan=2, pady=5)
        offset = tk.StringVar(value='Selected shift 0 mm')

        def adjust(xy):
            candidate = shift + .5 * np.asarray(xy)
            if np.linalg.norm(candidate) <= 3:
                shift[:] = candidate
            offset.set(f'Selected board shift ({shift[0]:+.1f}, {shift[1]:+.1f}) mm, maximum 3 mm')

        if select_shift:
            for label, xy in directions:
                ttk.Button(buttons, text=f'0.5 mm toward {label}', command=lambda xy=xy: adjust(xy)).pack(side='left')
            ttk.Label(root, textvariable=offset).grid(row=4, columnspan=2)
        ttk.Button(root, text='Continue with checked plan' if select_shift else 'Continue low descent',
                   command=lambda: finish(True)).grid(row=5, column=0, pady=8)
        ttk.Button(root, text='Stop', command=lambda: finish(False)).grid(row=5, column=1, pady=8)
        deadline = time.monotonic() + 180
        while not finished and time.monotonic() < deadline:
            poll_hold()
            root.update()
        if choice is None:
            raise InterruptedError('Open-jaw alignment review stopped or timed out')
        return choice
    finally:
        root.destroy()
