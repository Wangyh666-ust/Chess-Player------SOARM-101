"""Gripper intent interface for the existing simulated pressure controller.

The policy predicts a category, never a measured opening disguised as an action.
Close/hold feedback is supplied by the frozen runner; this is not a hardware driver.
"""

import math

INTENTS = ("open", "close", "hold")
ACTION_TYPE = "arm_position_gripper_intent"


def controller_contract(controller):
    """Compare intent semantics while retaining task-specific jaw setpoints.

    Only the known simulation controller permits varying open/close positions.
    Episodes retain their exact settings; checkpoints retain the shared control
    law. Older checkpoints and unknown controllers continue to compare exactly.
    This does not authorize different pressure, speed or hardware controllers.
    """
    if controller.get("implementation") != "frozen_runner_pressure_feedback_with_intent_open_ramp":
        return controller

    for name in ("open_position_rad", "close_limit_rad", "open_speed_rad_s",
                 "simulated_target_contact_force_N"):
        value = controller[name]

        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid controller setting: {name}")

    if (controller["open_position_rad"] <= controller["close_limit_rad"]
            or controller["open_speed_rad_s"] <= 0
            or controller["simulated_target_contact_force_N"] <= 0):
        raise ValueError("Controller requires ordered jaw positions and positive speed/force")

    shared = {key: value for key, value in controller.items()
              if key not in ("open_position_rad", "close_limit_rad")}
    return dict(shared, task_specific_positions=True)


def expert_intent(mode):
    """Translate the expert's explicit control mode, without inferring from images."""

    if mode not in ("position", "close", "hold"):
        raise ValueError(f"Unknown expert gripper mode: {mode}")

    return "open" if mode == "position" else mode


class GripperController:
    """Rate-limit opening; delegate close/hold to the existing pressure feedback.

    command() returns the runner's mode and nominal position argument. In hold,
    that position is overridden by the runner's velocity/effort motor command.
    No position target is substituted for pressure control.
    """

    def __init__(self, open_position_rad, open_speed_rad_s=0.05):
        if not math.isfinite(open_position_rad):
            raise ValueError("Opening position must be finite")

        if not math.isfinite(open_speed_rad_s) or open_speed_rad_s <= 0:
            raise ValueError("Opening speed must be positive")

        self.open_position = open_position_rad
        self.open_speed = open_speed_rad_s
        self.previous_intent = None

    def command(self, intent, previous_command_rad, dt_s):
        """Resolve one intent before stepping; reject hold before any closing."""

        if intent not in INTENTS:
            raise ValueError("Expected open, close or hold")

        if (
            not math.isfinite(previous_command_rad)
            or not math.isfinite(dt_s)
            or dt_s <= 0
        ):
            raise ValueError("Invalid gripper position or control interval")

        if intent == "hold" and self.previous_intent not in ("close", "hold"):
            raise ValueError("Hold requires a preceding close command")

        self.previous_intent = intent

        if intent == "open":
            delta = self.open_position - previous_command_rad
            step = min(abs(delta), self.open_speed * dt_s)

            return "position", previous_command_rad + math.copysign(step, delta)

        return intent, previous_command_rad
