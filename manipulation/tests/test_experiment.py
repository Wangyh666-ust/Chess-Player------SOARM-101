"""Exercise reproducibility, rejected collection accounting and split boundaries."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manipulation.create_cases import DEFAULT_SQUARES, make_session, prepare, select_position, validate_session
from manipulation.experiment import collect, compare, load_batch, load_cases, verified_collection, select_checkpoint
from robot_calibration.records import read_json, sha256, write_json


class ExperimentTests(unittest.TestCase):
    def test_rollout_selection_uses_rescored_validation_and_can_select_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = [root / 'first.pt', root / 'second.pt']
            for i, path in enumerate(checkpoints):
                path.write_text(str(i))

            outcomes = [False, True]
            changed_conditions = False

            def evaluate_fixture(batch, checkpoint, output, **kwargs):
                self.assertEqual(kwargs['split'], 'validation')
                output.mkdir()
                report = dict(status='completed', cases=[
                    dict(id='one', status='executed', returncode=0, rollout_manifest=str(checkpoint), success=False),
                    dict(id='missing', status='unevaluable'),
                ])
                write_json(output / 'results.json', report)
                return report

            def rescore_fixture(row):
                checkpoint = Path(row['rollout_manifest'])
                i = checkpoints.index(checkpoint)
                metadata = dict.fromkeys(('episode_sha256', 'query_sha256', 'materialization_sha256',
                                          'criteria', 'max_steps', 'wrist_feedback_config', 'wrist_camera_model',
                                          'source_sha256'), 'same')
                metadata.update(mode='learned_policy', checkpoint_sha256=sha256(checkpoint))
                if changed_conditions and i:
                    metadata['query_sha256'] = 'different'
                return metadata, dict(physical_result='evaluated', complete_transfer_success=outcomes[i],
                                      checks=dict(no_prohibited_contact=True))

            with patch('manipulation.experiment.evaluate', side_effect=evaluate_fixture), patch(
                'manipulation.experiment.rescore_rollout', side_effect=rescore_fixture
            ):
                result = select_checkpoint(root, checkpoints, root / 'selection')
                self.assertEqual(result['selected_checkpoint'], str(checkpoints[1]))
                self.assertEqual(result['candidates'][1]['total'], 2)
                self.assertEqual(result['candidates'][1]['inconclusive'], 1)
                self.assertEqual(result['candidates'][1]['successes'], 1)

                outcomes[:] = [False, False]
                result = select_checkpoint(root, checkpoints, root / 'zero')
                self.assertIsNone(result['selected_checkpoint'])

                changed_conditions = True
                with self.assertRaisesRegex(ValueError, 'conditions or scoring changed'):
                    select_checkpoint(root, checkpoints, root / 'changed')
                self.assertEqual(read_json(root / 'changed/selection.json')['status'], 'failed')
                self.assertIsNone(read_json(root / 'changed/selection.json')['selected_checkpoint'])

                # Runtime code is part of the experiment, even if the scene is identical.
                changed_conditions = False
                original_rescore = rescore_fixture

                def changed_runtime(row):
                    metadata, score = original_rescore(row)
                    if Path(row['rollout_manifest']) == checkpoints[1]:
                        metadata['source_sha256'] = 'changed-controller-code'
                    return metadata, score

                with patch('manipulation.experiment.rescore_rollout', side_effect=changed_runtime):
                    with self.assertRaisesRegex(ValueError, 'conditions or scoring changed'):
                        select_checkpoint(root, checkpoints, root / 'runtime-changed')

    def test_additional_grasp_template_paths_and_hashes_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('materialization.json', 'query.json', 'catalog.json', 'ik.json', 'reference.json'):
                write_json(root / name, {})
            write_json(root / 'template.json', dict(base_query=str(root / 'query.json')))
            write_json(root / 'grasp.json', dict(steps=[dict(type='queen', catalog='catalog.json',
                                                           ik_seed='ik.json', reference='reference.json')]))
            result = prepare(root, root / 'template.json', root / 'cases',
                             dict(train=1, validation=0, test=0), ['queen'], 83001,
                             DEFAULT_SQUARES, 8, [root / 'grasp.json'])
            self.assertIn(str(root / 'catalog.json'), result['inputs_sha256'])
            load_cases(root / 'cases/cases.json')
            write_json(root / 'catalog.json', dict(changed=True))
            with self.assertRaisesRegex(ValueError, 'input changed'):
                load_cases(root / 'cases/cases.json')

    def test_paired_comparison_rejects_changed_conditions_and_keeps_missing_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after = root / 'before.json', root / 'after.json'
            rows = [dict(id='one', status='executed', returncode=0, rollout_manifest='fixture'),
                    dict(id='two', status='unevaluable')]
            report = dict(status='completed', split='validation', checkpoint_sha256='base', cases=rows)
            write_json(before, dict(report, residual_sha256=None))
            write_json(after, dict(report, residual_sha256='residual'))
            metadata = dict.fromkeys(('checkpoint_sha256', 'episode_sha256', 'query_sha256',
                                     'materialization_sha256', 'criteria', 'max_steps', 'wrist_feedback_config'), 'same')
            metadata['mode'] = 'learned_policy'
            fail = dict(physical_result='evaluated', complete_transfer_success=False, checks=dict(no_prohibited_contact=False))
            success = dict(physical_result='evaluated', complete_transfer_success=True, checks=dict(no_prohibited_contact=True))
            with patch('manipulation.experiment.rescore_rollout', side_effect=[(metadata, fail), (metadata, success)]):
                result = compare(before, after, root / 'comparison.json')
            self.assertEqual(result['total_cases'], 2)
            self.assertEqual(result['comparable_cases'], 1)
            self.assertEqual(result['gained'], 1)
            self.assertEqual(result['relative_failure_reduction'], .5)
            self.assertEqual(result['candidate_contacts'], 0)

            with patch('manipulation.experiment.rescore_rollout',
                       side_effect=[(metadata, fail), (dict(metadata, query_sha256='different'), success)]):
                with self.assertRaisesRegex(ValueError, 'Unpaired'):
                    compare(before, after, root / 'invalid.json')

    def test_legal_history_is_reproducible_and_binds_the_simulator_position(self):
        first = select_position(83001, 'queen', DEFAULT_SQUARES, 8)
        second = select_position(83001, 'queen', DEFAULT_SQUARES, 8)
        self.assertEqual(first[0].fen(), second[0].fen())
        self.assertEqual(first[1:], second[1:])
        session = make_session({}, {'type': 'queen'}, *first)
        validate_session(session)

        broken = copy.deepcopy(session)
        broken['pieces'][0]['square'] = 'a1'
        with self.assertRaisesRegex(ValueError, 'differ'):
            validate_session(broken)

    def test_failed_jobs_remain_in_denominator_and_test_cases_stay_reserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = []
            for i, split in enumerate(('train', 'validation', 'test')):
                board, move, history = select_position(84001 + i, 'queen', DEFAULT_SQUARES, 8)
                session = make_session({}, {'type': 'queen'}, board, move, history)
                path = root / f'{split}.json'
                write_json(path, session)
                cases.append(dict(id=session['id'], split=split, fen=board.fen(),
                                  session=str(path), session_sha256=sha256(path)))
            plan = root / 'cases.json'
            write_json(plan, dict(workspace=str(root), inputs_sha256={}, cases=cases))
            output = root / 'batch'

            with patch('manipulation.experiment.run_job', return_value={'returncode': 1}):
                result = collect(plan, output, ['train', 'validation'])
            self.assertEqual({row['split'] for row in result['attempted']}, {'train', 'validation'})
            self.assertEqual(result['success_count'], 0)
            self.assertFalse(verified_collection(root / 'missing')['success'])
            load_batch(output)

            with self.assertRaises(FileExistsError):
                collect(plan, output, ['train'])

            result['attempted'].pop()
            write_json(output / 'results.json', result)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                load_batch(output)

            (root / 'train.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Session changed'):
                load_cases(plan)
