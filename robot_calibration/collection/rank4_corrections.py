"""Experiment 4 setup sheets and operator markers. The schedule never issues motion."""
import argparse
import random


SPLITS = ('train', 'held-out')
# The original yaw assignments are still used by held-out and archived recordings.
SETUPS = (
    ('file+', 0, 0), ('file-', 1, 1),
    ('rank+', 1, 0), ('rank-', 0, 1),
    ('hold A', 0, 1), ('hold B', 1, 0),
)


def schedule(split, *, legacy_train_yaw=False):
    fold = SPLITS.index(split)
    rows = []
    for piece_index, piece in enumerate(('rook', 'knight')):
        for phase_index, phase in enumerate(('pickup', 'placement')):
            for condition, cell_index, yaw_index in SETUPS:
                cell = ('e4', 'f4')[(cell_index + piece_index + phase_index + fold) % 2]
                yaw = (0, 90)[(yaw_index + phase_index + fold) % 2] if piece == 'knight' else None
                row = dict(piece=piece, phase=phase, cell=cell, condition=condition, yaw_deg=yaw)
                if piece == 'knight' and split == 'train' and not legacy_train_yaw:
                    row.update(yaw_deg=0, yaw_abs_limit_exclusive_deg=45)
                rows.append(row)
    random.Random((4101, 4102)[fold]).shuffle(rows)
    for number, row in enumerate(rows, 1):
        row.update(split=split, trial_id=f'{split}-{number:02d}')
    return rows


def yaw_label(row):
    if 'yaw_abs_limit_exclusive_deg' in row:
        limit = row['yaw_abs_limit_exclusive_deg']
        return f'rank 8 (−{limit}° < yaw < +{limit}°)'
    return f"{row['yaw_deg']}°" if row['yaw_deg'] is not None else '—'


def describe(row):
    yaw = '' if row['yaw_deg'] is None else f" · knight yaw {yaw_label(row)}"
    return f"{row['trial_id']} · {row['piece']} {row['phase']} · {row['cell']} · {row['condition']}{yaw}"


def worksheet(split):
    orientation = ('Face training knights toward rank 8. Enter the observed starting yaw in degrees '
                   '(0 straight ahead, positive toward h, negative toward a, strictly inside ±45°).'
                   if split == 'train' else 'Knight yaw 0° faces rank 8 and 90° faces h.')
    lines = [f'# Experiment 4 • {split}', '',
             'Starting error is current minus target. File+ points toward h, rank+ toward 8. '
             'Aim for 7 mm on signed starts and zero on holds, subject to local clearance. '
             f'{orientation} Use the white pieces.', '',
             '| Trial | Piece | Phase | Cell | Start | Knight yaw |',
             '|---|---|---|---|---|---|']
    for row in schedule(split):
        yaw = yaw_label(row)
        lines.append(f"| {row['trial_id']} | {row['piece']} | {row['phase']} | {row['cell']} | {row['condition']} | {yaw} |")
    return '\n'.join(lines)


def marker_panel(root, bar, controller, rows):
    import tkinter as tk
    from tkinter import ttk

    index = stage = 0
    stages = ('before_xy', 'after_xy', 'physical_outcome')
    message = tk.StringVar()
    ttk.Label(bar, textvariable=message, wraplength=700).pack(anchor='w')
    yaw_input = tk.StringVar()
    yaw_box = ttk.Frame(bar) if any('yaw_abs_limit_exclusive_deg' in r for r in rows) else None
    if yaw_box is not None:
        ttk.Label(yaw_box, text='Observed starting yaw (°): 0 toward rank 8, + toward h, − toward a').pack(side='left')
        entry = ttk.Entry(yaw_box, textvariable=yaw_input, width=7)
        entry.pack(side='left')
        # Typing in this field must not activate the window's joint jog shortcuts.
        entry.bind('<KeyPress>', lambda event: 'break' if event.keysym.lower() in 'asdfghqwerty' else None)
    def refresh():
        row = rows[index]
        label = ('Mark start, before any correction', 'Mark end of XY, before close or lower',
                 'Mark visible lift clear' if row['phase'] == 'pickup' else 'Mark released, settled after withdrawal')
        message.set(describe(row))
        advance.configure(text=label[stage])
        if yaw_box is not None:
            yaw_box.pack_forget()
            if stage == 0 and 'yaw_abs_limit_exclusive_deg' in row:
                yaw_input.set('')
                yaw_box.pack(anchor='w', before=advance)

    def mark(failed=False):
        nonlocal index, stage
        with controller.lock:
            if controller.exit or controller.fault:
                return
            controller.release()
            if failed:
                controller.stop('Correction trial stopped — supervise recovery')
                controller.emit('rank4_correction', **rows[index], stage='failed_or_uncertain',
                                expected_stage=stages[stage])
                return
            observation = {}
            limit = rows[index].get('yaw_abs_limit_exclusive_deg')
            if stage == 0 and limit is not None:
                try:
                    yaw = float(yaw_input.get().strip().replace('−', '-'))
                except ValueError:
                    yaw = None
                if yaw is None or not -limit < yaw < limit:
                    message.set(describe(rows[index]) + ' · Enter the observed signed yaw within the shown range.')
                    return
                observation['operator_start_yaw_deg'] = yaw
            saved = controller.emit('rank4_correction', **rows[index], **observation, stage=stages[stage],
                                    expected_stage=stages[stage])
            if not saved:
                message.set(describe(rows[index]) + ' · Wait for fresh feedback and frames, then mark again.')
            elif stage < 2:
                stage += 1
                refresh()
            elif index + 1 == len(rows):
                controller.stop('Correction sheet complete — supervise recovery')
            else:
                index += 1
                stage = 0
                refresh()
    root.title('Rank 4 • supervised manual alignment')
    advance = ttk.Button(bar, command=mark)
    advance.pack(side='left')
    ttk.Button(bar, text='Failed / uncertain — stop', command=lambda: mark(True)).pack(side='left')
    refresh()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Print an Experiment 4 sheet offline.')
    parser.add_argument('split', choices=SPLITS)
    print(worksheet(parser.parse_args().split))
