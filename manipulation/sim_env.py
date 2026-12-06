"""
Observe an existing execution world without altering its planner or physics.

The frozen runner owns reset, motor control and stepping for expert collection.
This adapter reads that world; it never resets bodies during a transfer. The wrist view supports the measured recording lens and crop.
"""


class SimEnv:
    """Read policy observations and separate privileged evaluation measurements."""

    def __init__(self, world, physics, cameras):
        self.world = world
        self.p = physics
        self.cameras = cameras

        for name in ("width", "height", "every_n_ticks"):
            if type(cameras[name]) is not int or cameras[name] <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if cameras["wrist"]["link"] not in world.link_index:
            raise ValueError("Unknown wrist camera link; inspect the robot link names")

        if not 0 < cameras["near_m"] < cameras["far_m"]:
            raise ValueError("Invalid camera clipping distances")

        from manipulation.wrist_lens import render_map

        self.lens_maps = {}
        for view in ("fixed", "wrist"):
            if "lens" in cameras[view]:
                self.lens_maps[view] = render_map(cameras[view]["lens"], cameras["width"], cameras["height"])
                continue
            if not 0 < cameras[view]["vertical_fov_deg"] < 180:
                raise ValueError(
                    "Camera vertical field of view must be between 0 and 180"
                )

    @property
    def wrist_map(self):
        return self.lens_maps.get("wrist")

    def prepare_visuals(self):
        """Add visual-only squares and piece colours; no collision shapes or masses."""

        world, p = self.world, self.p
        if "board_model" not in world.cfg:
            half_square = world.cfg["square_m"] / 2
            rotation = p.getQuaternionFromEuler([0, 0, world.cfg["yaw_rad"]])
            colours = ([0.025, 0.025, 0.025, 1], [0.78, 0.78, 0.72, 1])
            shapes = [
                p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=[half_square, half_square, 0.00001],
                    rgbaColor=colour,
                    physicsClientId=world.client,
                )
                for colour in colours
            ]

            for rank in range(8):
                for file in range(8):
                    position = world.square_xyz(chr(ord("a") + file) + str(rank + 1))
                    position[2] += 0.00002

                    p.createMultiBody(
                        baseMass=0,
                        baseCollisionShapeIndex=-1,
                        baseVisualShapeIndex=shapes[(rank + file) % 2],
                        basePosition=position,
                        baseOrientation=rotation,
                        physicsClientId=world.client,
                    )

        for piece in world.case["pieces"]:
            colour = (
                [0.82, 0.77, 0.64, 1]
                if piece.get("color", True)
                else [0.025, 0.025, 0.025, 1]
            )

            p.changeVisualShape(
                world.bodies[piece["key"]],
                -1,
                rgbaColor=colour,
                physicsClientId=world.client,
            )

        if "board_model" not in world.cfg:
            p.changeVisualShape(
                world.board,
                -1,
                rgbaColor=[0.45, 0.45, 0.45, 1],
                physicsClientId=world.client,
            )
        p.changeVisualShape(
            world.table,
            -1,
            rgbaColor=[0.35, 0.24, 0.14, 1],
            physicsClientId=world.client,
        )

    def _position_taped_jaws(self):
        """Place the visual-only tape meshes in their current Bullet link frames."""
        from pathlib import Path

        world, p = self.world, self.p
        if not hasattr(world, "tape_shapes"):
            meshes = Path(__file__).with_name("assets") / "taped_jaws"
            world.tape_shapes = []
            world.tape_visuals = []
            for link, mesh in (("gripper_link", "fixed_tape.obj"),
                               ("moving_jaw_so101_v1_link", "moving_tape.obj")):
                shape = p.createVisualShape(
                    p.GEOM_MESH, fileName=str(meshes / mesh),
                    rgbaColor=[0.70, 0.055, 0.10, 1], physicsClientId=world.client,
                )
                world.tape_shapes.append((world.link_index[link], shape))
        # Execution forbids pose resets. Recreate only our collision-free visual
        # bodies at the measured link poses; never relax the physical-world guard.
        for _, body in world.tape_visuals:
            if p.getCollisionShapeData(body, -1, physicsClientId=world.client):
                raise RuntimeError("Tape visual unexpectedly has collision geometry")
            p.removeBody(body, physicsClientId=world.client)
        world.tape_visuals = []
        for link, shape in world.tape_shapes:
            state = p.getLinkState(world.robot, link, computeForwardKinematics=True,
                                   physicsClientId=world.client)
            body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1,
                                    baseVisualShapeIndex=shape, basePosition=state[4],
                                    baseOrientation=state[5], physicsClientId=world.client)
            world.tape_visuals.append((link, body))

    def observe(self):
        """Return current measured positions, before the expert applies its action."""

        world = self.world
        joints = [*world.arm_joints, world.gripper_joint]

        return [
            float(
                self.p.getJointState(world.robot, joint, physicsClientId=world.client)[
                    0
                ]
            )
            for joint in joints
        ]

    def camera_pose(self, view):
        """Return eye/target/up in robot-base coordinates for rendering and sensing."""
        import numpy as np

        world = self.world
        camera = self.cameras[view]

        if view == "fixed":
            eye, target, up = camera["eye_m"], camera["target_m"], camera["up"]
        else:
            link = world.link_index[camera["link"]]
            state = self.p.getLinkState(
                world.robot,
                link,
                computeForwardKinematics=True,
                physicsClientId=world.client,
            )
            position = np.asarray(state[4])
            rotation = np.asarray(self.p.getMatrixFromQuaternion(state[5])).reshape(
                3, 3
            )
            eye = position + rotation @ camera["eye_local_m"]
            target = position + rotation @ camera["target_local_m"]
            up = rotation @ camera["up_local"]

        return np.asarray(eye, dtype=float), np.asarray(target, dtype=float), np.asarray(up, dtype=float)

    def render(self, view):
        """Render RGB from a fixed pose or a rigid wrist-relative camera pose."""
        import numpy as np

        world, p = self.world, self.p
        camera = self.cameras[view]
        eye, target, up = self.camera_pose(view)
        width, height = self.cameras["width"], self.cameras["height"]
        warp = self.lens_maps.get(view)
        if warp is None:
            fov = camera["vertical_fov_deg"]
        else:
            width, height, fov, lower, wx, wy = warp
        projection = self.p.computeProjectionMatrixFOV(
            fov,
            width / height,
            self.cameras["near_m"],
            self.cameras["far_m"],
        )
        if self.cameras.get("render_taped_jaws"):
            self._position_taped_jaws()
        pixels = self.p.getCameraImage(
            width,
            height,
            self.p.computeViewMatrix(eye, target, up),
            projection,
            renderer=self.p.ER_TINY_RENDERER,
            physicsClientId=world.client,
        )[2]

        rgb = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        if warp is None:
            return rgb
        x, y = lower[..., 0], lower[..., 1]
        top = (1-wx)*rgb[y, x] + wx*rgb[y, x+1]
        bottom = (1-wx)*rgb[y+1, x] + wx*rgb[y+1, x+1]
        return np.rint((1-wy)*top + wy*bottom).astype(np.uint8)

    def evaluation_state(self, obs):
        """
        Collect physical evidence after a tick; never return it as policy input.

        Contact distances use metres, normal forces newtons, and poses use the
        piece mesh-bottom frame supplied by the runtime (not its centre of mass).
        """

        world, p = self.world, self.p
        target = world.bodies[world.case["target_key"]]
        fingers = ("fixed_jaw_collision", "moving_jaw_so101_v1_link")
        gaps = []

        for name in fingers:
            points = p.getClosestPoints(
                world.robot,
                target,
                0.05,
                linkIndexA=world.link_index[name],
                physicsClientId=world.client,
            )

            gaps.append(min((float(c[8]) for c in points), default=0.05))

        closest = p.getClosestPoints(
            world.robot, target, 0.05, physicsClientId=world.client
        )
        table = p.getContactPoints(
            world.robot, world.table, physicsClientId=world.client
        )
        neighbours = []

        for key, body in world.bodies.items():
            if body != target:
                neighbours.extend(
                    float(c[9])
                    for c in p.getContactPoints(
                        target, body, physicsClientId=world.client
                    )
                )

        # Preserve measured contact magnitudes; the offline scorer applies limits.
        forbidden_forces = [
            float(c["normalForce"])
            for name in ("robot_board_contacts", "self_contacts", "neighbor_contacts")
            for c in obs[name]
        ]
        forbidden_forces += [float(c[9]) for c in table if c[3] != -1]
        forbidden_forces += neighbours
        allowed = {*fingers, "gripper_frame_link"}
        forbidden_forces += [
            float(c["normalForce"])
            for c in obs["contacts"]
            if c["robot_link"] not in allowed
        ]

        return {
            "time_s": float(world.time),
            "pieces": obs["object_poses"],
            "state": self.observe(),
            "support_N": sum(float(c["normalForce"]) for c in obs["board_contacts"]),
            "forbidden_contact_N": max(forbidden_forces, default=0.0),
            "jaw_forces_N": [
                float(obs["fixed_jaw_collision_sum"]),
                float(obs["moving_jaw_collision_sum"]),
            ],
            "jaw_gaps_m": gaps,
            "tcp_z_m": float(obs["tcp_pos"][2]),
            "robot_target_gap_m": min((float(c[8]) for c in closest), default=0.05),
        }
