"""Repeat the opening screens with R36 feedback and a virtual 40 mm board shift."""
import numpy as np

from .fixture import ARCHIVE, R36, STAGED, edge_mm, level_pose, median_fit, position_before, read_json, screen, version, write_json


def replay(output):
    output.mkdir(parents=True, exist_ok=False)
    version(output)
    pose = read_json(R36 / 'pose.json')
    observed = read_json(R36 / 'registration.json')['observations']
    delta = level_pose(median_fit(observed)['q'])[:2, 1] * .040
    shifted = [dict(q=[*(s['q'][:2] + delta), s['q'][2]], residuals_m=s['residuals_m']) for s in observed]
    centered = {sq: [0, 0, 0] for sq in ('f1', 'h1')} | {'g1': [0, 0, 90]}
    staged = {'f1': [-5, 0, 0], 'h1': [4, 0, 0], 'g1': [-1, 0, 90]}
    summary = {}
    def run(name, move, poses, reg, *, posture='normal', tick=None, hold=None):
        survey = dict(move=move, poses_mm_deg=poses, posture=posture)
        if tick is not None:
            pickup = STAGED / f'{posture}-jaw{tick}-bishop5-rook4-left1.json'
            record = read_json(pickup)
            gap = record['jaw_gap_mm']
            survey.update(jaw=dict(depth_mm=5, ticks=[tick, tick], gaps_mm=[gap, gap]), pickup_evidence=str(pickup))
        board = position_before(move, after_reply=hold is not None)
        report = screen(output / name, board, survey, pose if hold is None else {'final': hold}, reg,
                        provenance=(str(R36 / 'pose.json') if hold is None else 'predicted observation pose after staged-raised withdrawal'),
                        hold=hold is not None, archive=True)
        summary[name] = {k: report[k] for k in ('move', 'status', 'reason', 'first_rejected_phase', 'rank1_edge_mm')
                         if k in report}
        return report
    run('centered-r36', 'g1f3', centered, observed)
    run('centered-shifted', 'g1f3', centered, shifted)
    for tick in (2194, 2160):
        run(f'staged-refined-{tick}', 'g1f3', staged, shifted, posture='refined', tick=tick)
    raised = run('staged-raised', 'g1f3', staged, shifted, posture='raised', tick=2160)
    if raised['status'] == 'screened through withdrawal':
        start = raised['phases']['observe-end']['end']
        sides = {sq: staged[sq] for sq in ('f1', 'h1')}
        run('second-f3', 'f3d4', sides | {'f3': [0, 0, 90]}, shifted, hold=start)
        # Exact archived clearance comparator: the f3 neighbor has the default
        # archived mesh yaw. The measured bench may supply its observed yaw.
        run('separate-b1', 'b1c3', sides | {'b1': [0, 0, 90], 'a1': [0, 0, 0],
                                            'b2': [0, 0, 0], 'c1': [0, 0, 0]}, shifted, hold=start)
    prior = read_json(ARCHIVE / 'whole-game-replay-04/staged-prototype/result.json')
    write_json(output / 'comparison.json', dict(
        archived_ideal_withdrawal=prior['turns'][0]['withdraw_end'],
        current_ideal_withdrawal=raised['phases'].get('withdraw', {}).get('end'),
        shifted_registration='R36 observations translated +40 mm along board Y; no images at this location'))
    write_json(output / 'summary.json', summary)
    # Refined has archived pickup evidence only. Keep the continuation's first
    # rejection, or an accepted route if the current controller reaches withdrawal.
    expected = {'centered-r36': 'approach blocked: IK', 'centered-shifted': 'arm_f1',
                'second-f3': 'demonstrated grasp range', 'separate-b1': 'arm_a1'}
    return 0 if (len(summary) == 7 and all(reason in summary[name].get('reason', '') for name, reason in expected.items())
                 and raised['status'] == 'screened through withdrawal'
                 and all('end' in read_json(output / f'staged-refined-{t}/result.json')['phases']['test-lift']
                         for t in (2160, 2194))
                 and round(edge_mm(shifted), 1) == 153.8) else 1
