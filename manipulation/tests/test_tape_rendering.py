"""Rendering must work while physical pose resets are forbidden."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pybullet as p
import numpy as np
from manipulation.sim_env import SimEnv

class TapeRenderingTest(unittest.TestCase):
    def test_visuals_follow_links_without_resets_or_physical_changes(self):
        client=p.connect(p.DIRECT)
        try:
            robot=p.loadURDF(str(Path('simulation/runtime/reachability_eval/model/so101_new_calib.urdf').resolve()),useFixedBase=True,physicsClientId=client)
            links={p.getJointInfo(robot,i,physicsClientId=client)[12].decode():i for i in range(p.getNumJoints(robot,physicsClientId=client))}
            world=SimpleNamespace(robot=robot,client=client,link_index=links)
            env=object.__new__(SimEnv);env.world=world;env.p=p
            before=[p.getJointState(robot,i,physicsClientId=client) for i in range(p.getNumJoints(robot,physicsClientId=client))]
            with patch.object(p,'resetBasePositionAndOrientation',side_effect=RuntimeError('protected')):
                for _ in range(3):
                    env._position_taped_jaws()
                    self.assertEqual(p.getNumBodies(physicsClientId=client),3)
                    for link,body in world.tape_visuals:
                        self.assertFalse(p.getCollisionShapeData(body,-1,physicsClientId=client))
                        np.testing.assert_allclose(p.getBasePositionAndOrientation(body,physicsClientId=client)[0],p.getLinkState(robot,link,physicsClientId=client)[4])
            self.assertEqual(before,[p.getJointState(robot,i,physicsClientId=client) for i in range(p.getNumJoints(robot,physicsClientId=client))])
        finally:p.disconnect(client)
