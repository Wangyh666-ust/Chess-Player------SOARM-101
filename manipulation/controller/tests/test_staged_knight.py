import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from manipulation.controller import staged_knight as stage
from robot_calibration.records import ARM


class StagedKnightTest(unittest.TestCase):
    def exercise(self, checks, planned=False, record=False):
        # Exercise the orchestrator with immediate fake encoder and policy responses.
        runner = stage.Stages.__new__(stage.Stages)
        runner.pair = Mock()
        runner.pair.observe.return_value = ([None,None],[0,1])
        runner.verdict = Mock(side_effect=[{'decision': x} for x in checks])
        profile = {'joint_order':list(ARM),'joint_mapping':{'joints':{
            k:{'sign':1,'scale':1,'offset_deg':0} for k in ARM}}}
        ticks = {k:1800 for k in ARM} | {'gripper':2171}
        ctrl=SimpleNamespace(goal=dict(ticks), gripper_ticks=2171, raw=lambda goal: dict(ticks),
                             arm=SimpleNamespace(operator=SimpleNamespace(manual_carry=False),
                             normalized_positions=lambda values: {j: v * 360 / 4095 for j, v in values.items()}))
        def result(intent):
            return dict(intent=intent,close_step=.25,shoulder_target_deg=(1800-10)*360/4095,
                        state=[0]*6,arm_model_rad=[0,.25*np.pi/180,0,0,0])
        runner.grasp=Mock(digest='grasp')
        runner.grasp.predict.side_effect=[result(v) for _ in checks for v in ('close','hold')]
        runner.place=Mock(digest='place',profile=profile)
        stationary = result('hold')
        stationary['arm_model_rad'] = [0, np.deg2rad(.03168), 0, 0, 0]
        runner.place.predict.side_effect=[stationary,result('hold'),result('open')]
        runner.recovery=Mock(digest='recover',profile=profile)
        runner.recovery.predict.side_effect=[result('hold'),result('open')]
        def move(j,goal):
            ticks[j]=goal
            if j=='gripper':ctrl.gripper_ticks=goal
        def cycle(holding=False):
            time.sleep(.001)
            return 'next' if holding else None
        def feedback():
            t=time.monotonic()
            return t,dict(ticks),[(1,t,None)]*2
        def close(controller,cycle,log,start,callback,**kw):
            move('gripper',2084)
            target = callback()
            return (ticks['shoulder_lift']-10)*360/4095 if planned else target
        def lift(move,cycle,read,target,limit,log,**kw):
            self.assertGreaterEqual(target, limit + 4)
            self.assertGreaterEqual(kw.get("goal_limit", limit), limit)
            lifts.append(target)
            move('shoulder_lift',target)
        lifts = []
        with patch.object(stage,'close_until_repeat',side_effect=close),patch.object(stage,'lift_by_feedback',side_effect=lift):
            def carry(src,dst,verdict):
                self.assertEqual(verdict['decision'],'lifted')
                raise StopIteration
            if record:
                sequence = []
                runner.execute(ctrl,cycle,move,feedback,lambda:(ticks['shoulder_lift'],)*2,None,0,Mock(),
                               carry=lambda src,dst,v: sequence.append((src,dst)),
                               manual_place=lambda: sequence.append('jogger'))
                self.assertEqual(sequence,[('e4','f4'),'jogger'])
                self.assertEqual(ticks['gripper'],2084)
                return runner
            if planned:
                with self.assertRaises(StopIteration):
                    runner.execute(ctrl,cycle,move,feedback,lambda:(ticks['shoulder_lift'],)*2,None,0,Mock(),carry=carry)
                self.assertEqual(lifts[:2],[1790,1784])
                return runner
            runner.execute(ctrl,cycle,move,feedback,lambda:(ticks['shoulder_lift'],)*2,None,0,Mock())
        self.assertEqual(runner.place.predict.call_count,3)
        self.assertEqual(ticks['gripper'],2104)
        self.assertFalse(ctrl.arm.operator.manual_carry)
        return runner

    def test_planner_handoff_runs_jogger_before_any_placement_action(self):
        self.exercise(['lifted'], record=True).place.predict.assert_not_called()

    def test_clear_manual_handoff_place(self):
        self.exercise(['lifted']).recovery.predict.assert_not_called()

    def test_miss_recovers_and_retries(self):
        self.assertEqual(self.exercise(['miss','lifted']).recovery.predict.call_count,2)

    def test_uncertain_does_not_start_carry(self):
        with self.assertRaisesRegex(RuntimeError,'uncertain'):
            self.exercise(['uncertain'])

    def test_planned_uncertain_lifts_higher_before_recheck(self):
        self.exercise(['uncertain','lifted'], planned=True).recovery.predict.assert_not_called()

    def test_planned_recheck_miss_recovers_then_regrasps(self):
        runner = self.exercise(['uncertain','miss','lifted'], planned=True)
        self.assertEqual(runner.recovery.predict.call_count, 2)
        self.assertEqual(runner.grasp.predict.call_count, 4)
