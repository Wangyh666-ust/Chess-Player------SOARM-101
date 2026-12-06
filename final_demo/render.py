"""Render finalized bench recordings locally. Run python -B -m final_demo.render --help."""
import argparse
import json
import math
import os
import subprocess
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_demo.evidence import Recording, Turn
from manipulation.calibration import arm_ticks_to_degrees, arm_to_model
from robot_calibration.collection.start_registration import BENCH_CELL_PITCH_M, level_pose, median_fit
from robot_calibration.kinematics import Robot, URDF

HERE = Path(__file__).resolve().parent
W, H = 1440, 810
BG, PANEL, TEXT, MUTED = '#10212a', '#172e39', '#f4f3ec', '#b6c8cf'
GREEN, GOLD = '#81e3cd', '#f4c578'
ROBOT = Robot(URDF)


@lru_cache(maxsize=32)
def font(size, bold=False):
    for family in ('Carlito', 'DejaVuSans'):
        filename = family + ('-Bold' if bold else '-Regular' if family == 'Carlito' else '') + '.ttf'
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def frame_at(camera, ref, origin, t, width, height, *, policy):
    if policy:
        if not isinstance(ref, (list, tuple)) or len(ref) < 2:
            return None, {}, 'No recorded input ID'
        frame, stamp = ref[:2]
        row = camera.frames.get(frame, {})
        if not row or abs(row['read_end_s'] - stamp) > 1e-6:
            return None, {'id': frame}, 'Frame ID / timestamp unavailable'
    else:
        row = camera.before(t)
        if not row:
            return None, {}, 'No camera timestamp'
        frame, stamp = row['frame'], row['read_end_s']
    age = t - (origin + stamp)
    info = dict(id=frame, read_end_monotonic=origin + stamp, age_ms=round(1000 * age, 2))
    if age < -1e-6 or (not policy and age > 0.30):
        return None, info, 'Camera gap'
    # Recreate the policy's 320 x 180 resize from the recorded MJPEG source frame.
    rgb = camera.image(frame, 320 if policy else width, 180 if policy else height)
    if rgb is None:
        return None, info, 'Video frame unavailable'
    return Image.fromarray(rgb).resize((width, height)), info, ''


def project(p):
    x, y, z = np.asarray(p).T
    return np.column_stack((780 + (x * .92 + y * .38) * 650,
                            680 + (x * .18 - y * .49 - z * .86) * 650)).round().astype(int).tolist()


def simulation(draw, request, plan, measured):
    if not request:
        return False
    def pose(ticks):
        q = arm_to_model(request['profile'], arm_ticks_to_degrees(request['calibration'], ticks))
        return ROBOT.fk(q)[2]
    if request.get('registration'):
        board = level_pose(median_fit(request['registration'])['q'])
        dx, dy = BENCH_CELL_PITCH_M
        for i in range(9):
            for ends in (((i*dx, 0), (i*dx, 8*dy)), ((0, i*dy), (8*dx, i*dy))):
                line = project([(board @ [x, y, 0, 1])[:3] for x, y in ends])
                draw.line([tuple(p) for p in line], fill='#47626c', width=1)
    for ticks, color, width in ((plan.get('endpoint'), GOLD, 3), (measured, GREEN, 5)):
        if ticks:
            coords = project(pose(ticks))
            draw.line([tuple(p) for p in coords], fill=color, width=width)
            for x, y in coords[1:]:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
    return True


def picture(turn, t, chapter, freeze):
    image = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(image)
    def line(x, y, string, size=22, color=TEXT, bold=False):
        draw.text((x, y), string, fill=color, font=font(size, bold))
    def tile(x, y, w, h, view, ref=None, policy=False):
        pic, evidence, problem = frame_at(turn.rec.cams[view], ref, turn.rec.origin, t, w, h, policy=policy)
        if pic is None:
            draw.rectangle((x, y, x+w-1, y+h-1), fill=PANEL)
            line(x+13, y+h//2-12, problem, 20, MUTED)
        else:
            image.paste(pic, (x, y))
        return evidence | {'displayed': pic is not None, 'problem': problem}

    s = turn.state(t)
    act, phase, fb = s['decision'], s['phase'], s['feedback']
    feedback_age = t - fb.get('feedback_monotonic', fb.get('time_monotonic', -1))
    registers = fb.get('registers', {}) if feedback_age <= .30 else {}
    measured = registers.get('Present_Position', {})
    draw.line((714, 103, 714, 783), fill='#395360')
    line(28, 16, 'BENCH REPLAY', 18, GREEN, True)
    line(27, 38, f"{turn.move}   /   {chapter}", 37, TEXT, True)
    line(1100, 23, f'Host clock   {t:.3f} s', 23)
    line(1100, 52, 'Endpoint freeze' if freeze else 'Recorded time   ·   1×', 19, MUTED)
    draw.line((28, 94, 1412, 94), fill='#47626c')
    line(28, 113, 'Physical arm', 29, TEXT, True)
    side = tile(28, 156, 658, 370, 'angetube')
    frame = side.get('id', '—')
    line(28, 536, f"Side camera   #{frame}    ·    {side.get('age_ms', '—')} ms before clock", 20, MUTED)
    line(28, 580, 'CONTROLLER', 18, GREEN, True)
    phase_label = (phase or 'Phase unavailable').replace('-', ' ').capitalize()
    if turn.phases.at(t).get('event') == 'automatic_phase_complete':
        phase_label += ' complete'
    line(28, 607, phase_label, 31, TEXT, True)
    tap = s['tap']
    command = s['command']
    if tap and (not command or tap['time_monotonic'] >= command['time_monotonic']):
        joint = tap['joint']
        target = tap['raw_target'][joint]
        cmd = f"Last applied tap   ·   {joint.replace('_', ' ')} to {target} ticks"
        cmd += f"   ({t-tap['time_monotonic']:.1f} s ago)"
    elif command:
        jaw = command.get('command', {}).get('gripper')
        cmd = 'Last command recorded' if jaw is None else f'Last command   ·   jaw {jaw:.2f} %'
    else:
        cmd = 'No command recorded yet'
    line(28, 657, cmd, 23)
    line(28, 691, f"Jaw encoder   {measured.get('gripper', '—')} ticks     /     "
         f"Goal register   {registers.get('Goal_Position', {}).get('gripper', '—')} ticks", 21, MUTED)
    m = s['milestone']
    if m:
        names = {'automatic_phase_complete': f"{m.get('phase')} complete",
                 'automatic_fault': f"STOP · {m.get('reason')}",
                 'operator_board': f"Operator confirmed board · {m.get('stage')}",
                 'automatic_test_lift_height': f"Encoder-derived rise · {m.get('rise_mm', 0):.2f} mm",
                 'automatic_clamp_detected': 'Clamp detected', 'automatic_release_confirmed': 'Release confirmed'}
        label = names.get(m['event'], f"STOP · {m.get('reason', 'controller stopped')}")
        line(28, 749, f"{label}   ({t-m['time_monotonic']:.1f} s ago)", 20, GOLD)
    line(740, 113, 'Policy camera inputs', 29, TEXT, True)
    frames = {}
    for view, x in [('fixed', 740), ('wrist', 1084)]:
        ref = act.get('frames', {}).get(view)
        f = tile(x, 156, 328, 184, view, ref, policy=True)
        frames[view] = f
        line(x, 347, f"{view.capitalize()}   #{f.get('id', '—')}", 22, TEXT, True)
        if 'age_ms' in f:
            line(x+145, 350, f"t = {f['read_end_monotonic']:.3f}", 18, MUTED)
    if act:
        stage = act['stage'].replace('_', ' ')
        if s['pending']:
            prediction = f'ACT · {stage}   /   awaiting result'
        else:
            prediction = f"ACT · {stage}   /   predicted {act['intent'].upper()}"
        line(740, 391, prediction, 27, GREEN, True)
        desc = 'Inference window reconstructed from encoder sample to result'
        if not s['pending']:
            desc = f"Decision {act['time_monotonic']:.3f} s   ·   {t-act['time_monotonic']:.1f} s ago"
        line(740, 427, desc, 20, MUTED)
    else:
        line(740, 391, 'No current ACT observation', 26, MUTED)
    head = s['head']
    if act and not s['pending'] and not head and act.get('shoulder_delta_deg') is not None:
        line(740, 459, f"Predicted shoulder change   {act['shoulder_delta_deg']:+.2f}°", 21, MUTED)
    if head:
        line(740, 459, f"Height check   {head['upper_mm']:.2f} mm   ·   margin {head['margin']:+.2f}   →   {head['intent'].upper()}", 22, GOLD)
    draw.line((740, 505, 1412, 505), fill='#47626c')
    line(740, 526, 'Reconstructed pose', 27, TEXT, True)
    plan = turn.plans.get(s['plan'], {})
    request = turn.geometry.get(s['plan'])
    if not simulation(draw, request, plan, measured):
        line(740, 626, 'Missing planner geometry', 20, MUTED)
    line(740, 736, '●  Encoder-derived pose' if measured and request else 'Encoder pose unavailable', 18, GREEN)
    endpoint = plan.get('endpoint')
    legend = f"●  Plan endpoint · jaw {endpoint['gripper']}" if endpoint and 'gripper' in endpoint else 'Plan endpoint unavailable'
    line(740, 764, legend, 18, GOLD)
    line(1060, 526, 'Concurrent checks', 27, TEXT, True)
    state = 'Feedback unavailable'
    if registers:
        torque, status = registers.get('Torque_Enable', {}), registers.get('Status', {})
        state = f"Torque on {sum(v == 1 for v in torque.values())}/{len(torque)}   ·   status flags {sum(v != 0 for v in status.values())}"
    line(1060, 572, state, 21)
    wait = turn.events['motor_feedback_wait'].at(t)
    resume = turn.events['motor_feedback_resumed'].at(t)
    recheck = turn.events['automatic_test_lift_tap_recheck'].at(t)
    cleared = turn.events['automatic_test_lift_tap_cleared'].at(t)
    def newer(a, b):
        return a and a['time_monotonic'] > b.get('time_monotonic', -1)
    if newer(wait, resume):
        worker = 'Motor feedback · waiting'
    elif stop := turn.stops.at(t):
        worker = 'Path check · stopped' if 'checked path' in stop.get('reason', '') else 'Controller stopped'
    elif newer(turn.events['automatic_camera_pause'].at(t), turn.events['automatic_camera_resumed'].at(t)):
        worker = 'Side camera · hold'
    elif newer(recheck, cleared):
        worker = 'Lift clearance · checking'
    elif phase == 'test-lift' and cleared:
        worker = 'Lift tap · cleared'
    elif s['pending']:
        worker = 'ACT + feedback · inferred overlap'
    elif head:
        worker = f"Height gate · {head['intent']}"
    elif turn.events['act_prediction_expired'].at(t) and t-turn.events['act_prediction_expired'].at(t)['time_monotonic'] < 1 and not act:
        worker = 'ACT expired · retry'
    elif act:
        worker = f"ACT returned · {act['intent']}"
    else:
        worker = 'Worker timing unavailable'
    line(1060, 608, worker, 20, GOLD)
    if fb:
        line(1060, 644, f'Feedback age   {feedback_age*1000:.0f} ms', 20, MUTED)
    streams = []
    for view, cam in turn.rec.cams.items():
        frame = cam.before(t)
        connection = turn.connections[view].at(t)
        if frame and t-(cam.origin+frame['read_end_s']) <= .30 and connection.get('event') != 'camera_disconnected':
            streams.append(view)
    line(1060, 668, f"Camera reads < 300 ms   {len(streams)}/3", 19, MUTED)
    line(1060, 700, 'ARCHIVED PHASE SCREEN', 17, MUTED, True)
    clear = {True: 'Clear', False: 'Blocked', None: 'Unavailable'}[plan.get('clear')]
    line(1060, 724, f"{s['plan'] or '—'}   ·   {clear}   ·   {plan.get('waypoints', 0)} steps", 21)
    line(1060, 760, 'Planner runtime unlogged', 18, MUTED)
    audit = dict(t=t, phase=phase, side=side, inputs=frames,
                 act_observation=act.get('observation_time'), act_result=None if s['pending'] else act.get('time_monotonic'),
                 height_result=head.get('time_monotonic'), feedback=fb.get('feedback_monotonic'),
                 command=command.get('time_monotonic'), tap=tap.get('time_monotonic'),
                 planner=s['plan'], check=worker, fresh_streams=streams, milestone=m.get('event'),
                 milestone_time=m.get('time_monotonic'))
    return image, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Archived session or turn directory')
    parser.add_argument('--turn', action='append', help='Turn directory name in the session (repeatable, in edit order)')
    parser.add_argument('--full', action='store_true', help='Continuous source time instead of event excerpts')
    parser.add_argument('--fps', type=int, default=12, choices=range(1, 31), metavar='1..30')
    parser.add_argument('--out', required=True, help='New output directory name within final_demo')
    args = parser.parse_args()
    path = args.source.resolve()
    folder = HERE / args.out
    if not args.out or folder.resolve().parent != HERE or folder.exists():
        parser.error('--out must name a new directory directly under final_demo')
    individual = path.name.startswith('turn-')
    session = path.parent if individual else path
    turns = sorted(p for p in session.glob('turn-*') if p.is_dir())
    if not turns and (path / 'samples.jsonl').is_file():
        turns = [path]
    by_name = {p.name: p for p in turns}
    if individual and args.turn or not turns or any(n not in by_name for n in args.turn or []):
        parser.error('Choose an archived session or turn and valid turn directory names')
    selected = [by_name[n] for n in args.turn] if args.turn else [path] if individual else turns
    owners = {}
    owner = None
    for p in turns:
        if (p / 'samples.jsonl').is_file():
            owner = p
        owners[p] = owner
    if any(owners[p] is None for p in selected):
        parser.error('No bench samples.jsonl for the selected turn(s)')
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        # Load only archives selected by the operator.
        sources = {}
        edit = []
        for p in selected:
            owner = owners[p]
            if owner not in sources:
                rec = sources[owner] = Recording(owner)
                for cam in rec.cams.values():
                    stack.callback(cam.close)
            rec = sources[owner]
            index = turns.index(p)
            lo = rec.origin if p == owner else rec.boundary(p)
            hi = math.inf
            if index+1 < len(turns) and owners[turns[index+1]] == owner:
                hi = rec.boundary(turns[index+1])
            edit.append(Turn(p, rec, lo, hi))
        folder.mkdir()
        video = folder / 'replay.mp4'
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{W}x{H}', '-r', str(args.fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-threads', '1', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(folder / 'rendering.mp4')]
        manifest = dict(fps=args.fps, urdf=ROBOT.model_hash, turns=[])
        index = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, (folder / 'frames.jsonl').open('x') as log:
            try:
                for turn in edit:
                    entry = dict(turn=turn.path.name, recorder=str(turn.rec.owner), origin=turn.rec.origin,
                                 source_bounds=[turn.start, turn.end], planners=turn.plans, clips=[])
                    manifest['turns'].append(entry)
                    for title, start, end in turn.clips(args.full):
                        clip = dict(title=title, first_frame=index, source_start=start, source_end=end)
                        entry['clips'].append(clip)
                        count = math.ceil((end-start)*args.fps)
                        # Include the exact endpoint, even for an interrupted turn.
                        for i in range(count+1):
                            t = min(end, start+i/args.fps)
                            still = i == count and not args.full and end == turn.end
                            image, audit = picture(turn, t, title, still)
                            repeat = args.fps if still else 1
                            pixels = image.tobytes()
                            for _ in range(repeat):
                                encoder.stdin.write(pixels)
                                print(json.dumps(dict(output_frame=index, turn=turn.path.name, **audit)), file=log)
                                index += 1
                        clip['frames'] = index - clip['first_frame']
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg failed')
        (folder / 'edit.json').write_text(json.dumps(manifest, indent=2) + '\n')
        os.replace(folder / 'rendering.mp4', video)
        print(f'{video}   {index} frames, {index/args.fps:.2f} s')


if __name__ == '__main__':
    main()
