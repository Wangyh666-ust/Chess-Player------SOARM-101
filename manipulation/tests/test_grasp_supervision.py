"""Grasp veto timing, action preservation, and causal ACT history."""
import unittest
from types import SimpleNamespace
from collections import deque
from manipulation.staged import StagedController
from manipulation.act_policy import PolicyRunner
from manipulation.tests.test_staged import StagedTests

class GraspSupervisionTests(unittest.TestCase):
    def controller(self):
        c=StagedTests().controller(supervise_grasp=True)
        c.config['arrival_dwell_s']=.2
        c.actors['grasp'].apply_grasp_intent=lambda intent: None
        c._visible=lambda obs: obs.get('visible',True)
        return c

    def command(self,c,t,g,intent,visible=True):
        c.tick=t
        action=c._supervise_grasp(dict(state=[0]*5+[g],visible=visible),dict(arm_targets=[.1]*5,gripper_intent=intent))
        c.previous=action
        self.assertEqual(action['arm_targets'],[.1]*5)
        return action['gripper_intent']

    def test_closure_requires_full_stationary_window_and_valid_wrist(self):
        c=self.controller()
        self.assertEqual(self.command(c,0,.15,'hold'),'close')
        self.assertEqual(self.command(c,1,.13,'hold'),'close')
        self.assertEqual(self.command(c,2,.11,'hold'),'close')
        self.assertEqual(self.command(c,3,.09,'hold'),'close')
        self.assertEqual(self.command(c,4,.09,'hold'),'close')
        self.assertEqual(self.command(c,5,.09,'hold',False),'close')
        self.assertEqual(self.command(c,6,.09,'hold'),'hold')
        self.assertEqual(self.command(c,7,.09,'open'),'hold')
        c.reset();self.assertFalse(c.grasp_closing);self.assertFalse(c.grasp_openings)

    def test_reopening_veto_and_cumulative_drift(self):
        c=self.controller()
        self.assertEqual(self.command(c,0,.15,'open'),'open')
        self.assertEqual(self.command(c,1,.15,'close'),'close')
        self.assertEqual(self.command(c,2,.144,'open'),'close')
        self.assertEqual(self.command(c,3,.138,'hold'),'close')

    def test_act_veto_updates_history_without_advancing_clock(self):
        runner=PolicyRunner.__new__(PolicyRunner)
        runner.control_scope='grasp';runner.tick=9;runner.sample_stride=8
        runner.active_action=dict(arm_targets=[.1]*5,gripper_intent='hold')
        runner.before_intent='close';runner.before_intent_started_tick=2
        runner.intent_started_tick=8;runner.pending=deque([1,2]);runner.history_action=None
        runner.apply_grasp_intent('close')
        self.assertEqual(runner.tick,9)
        self.assertEqual(runner.intent_started_tick,2)
        self.assertEqual(runner.history_action,runner.active_action)
        self.assertFalse(runner.pending)
        runner.control_scope='place'
        with self.assertRaises(ValueError):runner.apply_grasp_intent('close')

if __name__=='__main__':unittest.main()
