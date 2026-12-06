"""Numerical boundary between validated episodes and the ACT trainer.

The same observation encoder and action decoder are used at inference. No model,
optimizer, image encoder or GPU dependency is required by this module.
"""

import numpy as np

from manipulation.dataset import compute_statistics, contiguous_runs
from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.observations import square_index, validate_context
from manipulation.wrist_feedback import CONTRACT, ENCODING, feedback_features, tilt_features


HISTORY_CONTRACT = "causal_policy_prefix_v1"
WRIST_HISTORY = "causal_wrist_features_12_v1"
WRIST_TILT = "piece_up_axis_board_v1"
LOCAL_PLACEMENT = "metric_task_and_piece_kind_v1"
INTENT_TIMING = {"contract": "previous_issued_intent_elapsed_v1", "scale_s": 5.0, "cap_s": 60.0}
HANDOFF_PROGRESS = {
    "contract": "placement_handoff_elapsed_joint_displacement_v1",
    "time_scale_s": 1.0,
    "time_cap_s": 60.0,
    "joint_scale_rad": float(np.radians(2.0)),
}


def observation_size(statistics):
    """Validate the optional timing contract and return the encoded width."""

    timing = statistics.get("intent_timing")

    if timing is not None and timing != INTENT_TIMING:
        raise ValueError("Unsupported intent timing contract")

    tilt = statistics.get("wrist_tilt")

    if tilt is not None:
        if tilt != WRIST_TILT or statistics.get("wrist_history") != WRIST_HISTORY:
            raise ValueError("Tilt requires the supported wrist history contract")

        history_feature_size(statistics)

    progress = statistics.get("handoff_progress")

    if progress is not None and (progress != HANDOFF_PROGRESS or tilt != WRIST_TILT):
        raise ValueError("Handoff progress requires the supported wrist tilt contract")

    local = statistics.get("local_placement")

    if local is not None and (local != LOCAL_PLACEMENT or progress != HANDOFF_PROGRESS):
        raise ValueError("Local placement requires the supported handoff progress contract")

    # Replace 832 occupancy and 128 square-ID values with six piece kinds.
    return (6 * int(progress is not None) + 4 * int(tilt is not None)
            + (1001 if statistics.get("encoding") == ENCODING else 989)
            + int(timing is not None) - 954 * int(local is not None))


def recorded_placement_handoff(episode):
    """Read an explicit post-lowering handoff, never infer it from future release.

    Older full-descent demonstrations do not establish this boundary. They must
    not silently become zero-progress examples for the new correction policy.
    """

    provenance = episode.get("provenance", {})
    start = provenance.get("takeover", {}).get("takeover_step")
    rows = episode["samples"]
    stride = episode.get("command_stride")

    if (episode.get("segment_kind") != "simulated_expert_takeover"
            or provenance.get("planner_lowering") is not True
            or type(start) is not int or not 0 < start < len(rows)
            or type(stride) is not int or stride < 1 or start % stride
            or not rows[start]["eligible"]):
        raise ValueError("Handoff progress needs an explicit post-lowering placement handoff")

    return start


def history_feature_size(statistics):
    """Keep old 15-value histories; opt in to 12 causal wrist features."""

    contract = statistics.get("wrist_history")

    if contract is None:
        return 15

    if contract != WRIST_HISTORY or statistics.get("encoding") != ENCODING:
        raise ValueError("Wrist history requires the supported wrist observation contract")

    tilt = statistics.get("wrist_tilt")

    if tilt is not None and tilt != WRIST_TILT:
        raise ValueError("Unsupported wrist tilt contract")

    return 31 if tilt else 27


def intent_elapsed_times(rows, start, stop):
    """Elapsed time BEFORE each command; the current target cannot reset it.

    Rows describe commands issued at their timestamps. Reset at eligible-run
    boundaries, so excluded interventions or gaps never supply hidden history.
    """

    changed_at = rows[start]["time_s"]
    previous = None

    for i in range(start, stop):
        if i > start:
            issued = rows[i - 1]

            if issued["gripper_intent"] != previous:
                changed_at = issued["time_s"]
                previous = issued["gripper_intent"]

        yield rows[i]["time_s"] - changed_at



def disturbance_interval(episode):
    """Return the recorded perturbation interval in a successful simulated replay.

    Perturbed commands are known causal inputs, but never expert targets. Require
    collector provenance before allowing history to cross this exclusion.
    """

    if (episode.get("segment_kind") != "simulated_expert_recovery_replay"
            or episode.get("domain") != "simulation"
            or episode.get("physical_outcome_verified") is not True
            or not episode["imitation_candidate"]):
        return None

    provenance = episode.get("provenance", {})
    commands = provenance.get("expert_commands", {})

    if not commands.get("degrees"):
        return None

    start = provenance.get("disturbance_start_tick")

    # A requested disturbance may never trigger if its phase is absent.
    if start is None:
        return None

    stride = commands.get("stride")
    count = commands.get("commands")
    rows = episode["samples"]

    if (type(stride) is not int or stride < 1 or stride != episode.get("command_stride")
            or type(count) is not int or count < 1
            or type(start) is not int or start < 0 or start % stride
            or not rows or rows[0]["source_sample"] != 0
            or not np.isfinite(commands["degrees"]) or abs(commands["degrees"]) > 2):
        raise ValueError("Invalid recorded disturbance boundary")

    stop = start + count * stride

    if stop >= len(rows) or any(
        row["eligible"] or row["exclusion_reasons"] != ["scripted_disturbance"]
        or row["source_sample"] != i
        for i, row in enumerate(rows[start:stop], start)
    ):
        raise ValueError("Disturbance provenance disagrees with recorded samples")

    return start, stop


def history_runs(episode, max_gap_s):
    """Keep recorded policy/disturbance commands as inputs, never expert targets.

    Only verified successful simulations may cross these recorded boundaries.
    Other exclusions, missing samples and time gaps still break history. Work on
    a separate eligibility mask so dataset targets/statistics remain unchanged.
    """

    rows = episode["samples"]
    takeover = episode.get("provenance", {}).get("takeover")
    prefix_stop = 0
    disturbance = disturbance_interval(episode)

    if (
        episode.get("segment_kind") == "simulated_expert_takeover"
        and episode.get("physical_outcome_verified") is True
        and episode["imitation_candidate"]
        and takeover is not None
    ):
        prefix_stop = takeover.get("takeover_step")
        stride = episode.get("command_stride")

        if (
            type(prefix_stop) is not int or not 0 < prefix_stop < len(rows)
            or type(stride) is not int or stride < 1 or prefix_stop % stride
            or rows[0]["source_sample"] != 0
        ):
            raise ValueError("Invalid recorded policy-prefix boundary")

    if prefix_stop or disturbance is not None:
        rows = [dict(row, eligible=(row["eligible"] or (
            i < prefix_stop and row["exclusion_reasons"] == ["policy_prefix"]
        ) or (
            disturbance is not None and disturbance[0] <= i < disturbance[1]
        ))) for i, row in enumerate(rows)]

    yield from contiguous_runs(rows, max_gap_s)


def encode_observation(observation, statistics):
    """Encode known board/task geometry and standardized measured joint state.

    Occupancy and requested squares use one-hot encoding, not ordinal numbers.
    Metric geometry stays in metres; unknown yaw retains its explicit mask.
    """

    context = observation["task_context"]
    validate_context(context, context)
    state = np.asarray(observation["state"], dtype=np.float64)

    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Expected six finite measured joint positions")

    if not observation["goal_known"]:
        raise ValueError("Training and rollout require a known transfer goal")

    goal = np.asarray(observation["goal"])

    if goal.shape != (2,) or goal.dtype.kind not in "iu" or np.any((goal < 0) | (goal > 63)):
        raise ValueError("Invalid source/destination indices")

    if goal.tolist() != [square_index(context[k]) for k in ("source_square", "destination_square")]:
        raise ValueError("Goal disagrees with task geometry")

    geometry = np.concatenate([
        np.asarray(context["robot_from_board"])[:3].reshape(-1),
        context["cell_size_m"], context["source_xyz_m"],
        context["destination_xyz_m"], context["target_yaw_sin_cos"],
        [float(context["target_yaw_known"])],
    ])
    state = (state - statistics["state"]["mean"]) / statistics["state"]["std"]

    features = [state]

    if statistics.get("local_placement") is None:
        features.extend([np.eye(13)[context["board"]].reshape(-1), np.eye(64)[goal].reshape(-1)])

    features.append(geometry)

    if statistics.get("encoding") == ENCODING:
        if "wrist_feedback" not in observation or "time_s" not in observation:
            raise ValueError("Wrist ACT requires explicit feedback, including missing-measurement masks")
        features.append(feedback_features(observation["wrist_feedback"], observation["time_s"]))

    observation_size(statistics)

    if statistics.get("intent_timing") is not None:
        elapsed = observation["intent_elapsed_s"]

        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Intent elapsed time must be finite and nonnegative")

        features.append([min(elapsed, INTENT_TIMING["cap_s"]) / INTENT_TIMING["scale_s"]])

    # Append after timing so migrations preserve every existing input column.
    if statistics.get("wrist_tilt") is not None:
        features.append(tilt_features(observation["wrist_feedback"], observation["time_s"], context))

    if statistics.get("handoff_progress") is not None:
        elapsed = observation["placement_elapsed_s"]
        anchor = np.asarray(observation["placement_start_joints"], dtype=float)

        if (not np.isfinite(elapsed) or elapsed < 0
                or anchor.shape != (5,) or not np.isfinite(anchor).all()):
            raise ValueError("Placement progress needs finite elapsed time and five handoff joints")

        # Use measured displacement, not requested actions or the eventual pose.
        displacement = np.asarray(observation["state"][:5]) - anchor
        features.append([min(elapsed, HANDOFF_PROGRESS["time_cap_s"]) / HANDOFF_PROGRESS["time_scale_s"]])
        features.append(displacement / HANDOFF_PROGRESS["joint_scale_rad"])

    if statistics.get("local_placement") is not None:
        # Piece geometry differs by kind; colour does not change manipulation.
        features.append(np.eye(6)[(context["target_type"] - 1) % 6])

    return np.concatenate(features).astype(np.float32)


def encode_history_step(state, previous_action, statistics, observation=None):
    """Encode measured state and the preceding issued action, never a future target.

    Fifteen values: six joints, five previous arm targets, three intent indicators
    and one previous-action-known flag. At episode/run start the action is unknown.
    Optional wrist features use this row's timestamp and TCP frame, never a future
    camera measurement or a pose recomputed at the end of the history window.
    """

    state = np.asarray(state, dtype=float)

    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("History needs six finite measured joints")

    features = np.zeros(history_feature_size(statistics), dtype=np.float32)
    features[:6] = (state - statistics["state"]["mean"]) / statistics["state"]["std"]

    if previous_action is not None:
        arm = np.asarray(previous_action["arm_targets"], dtype=float)

        if arm.shape != (5,) or not np.isfinite(arm).all():
            raise ValueError("History needs five finite previous arm targets")

        intent = INTENTS.index(previous_action["gripper_intent"])
        features[6:11] = (arm - statistics["action"]["mean"]) / statistics["action"]["std"]
        features[11 + intent] = 1
        features[14] = 1

    if len(features) >= 27:
        if observation is None:
            raise ValueError("Wrist history requires timestamped feedback")

        features[15:27] = feedback_features(observation["wrist_feedback"], observation["time_s"])

    if len(features) == 31:
        features[27:] = tilt_features(
            observation["wrist_feedback"], observation["time_s"], observation["task_context"]
        )

    return features


def pack_history(entries, size, feature_size=15):
    """Right-align oldest-to-newest history; padding has its own attention mask."""

    values = np.zeros((size, feature_size), dtype=np.float32)
    valid = np.zeros(size, dtype=bool)
    recent = list(entries)[-size:] if size else []

    if recent:
        values[-len(recent):] = recent
        valid[-len(recent):] = True

    return values, valid


class TrainingAdapter:
    """Expose numeric examples and batches while preserving splits and masks."""

    def __init__(self, dataset, statistics, history_size=0):
        self.dataset = dataset
        self.statistics = statistics

        if type(history_size) is not int or history_size < 0:
            raise ValueError("History size must be a nonnegative integer")

        if history_feature_size(statistics) > 15 and not history_size:
            raise ValueError("Wrist history requires a positive history size")

        self.history_size = history_size
        self.run_starts = {}
        self.intent_elapsed = {}
        self.placement_starts = {}
        observation_size(statistics)

        for key, episode in dataset.episodes.items():
            for start, stop in history_runs(episode, dataset.index["max_gap_s"]):
                for i, elapsed in enumerate(intent_elapsed_times(episode["samples"], start, stop), start):
                    self.run_starts[key, i] = start

                    if statistics.get("intent_timing") is not None:
                        self.intent_elapsed[key, i] = elapsed

        if statistics.get("handoff_progress") is not None:
            if dataset.index.get("control_scope") != "place" or not dataset.index.get("release_handoff"):
                raise ValueError("Handoff progress requires a placement-only release-handoff index")

            for window in dataset.windows:
                key, start = window["episode_id"], window["start"]

                if key not in self.placement_starts:
                    self.placement_starts[key] = recorded_placement_handoff(dataset.episodes[key])

                anchor = self.placement_starts[key]
                if not self.run_starts[key, start] <= anchor <= start:
                    raise ValueError("Placement handoff must precede the target in the same causal run")

        expected_encoding = ENCODING if dataset.index.get("feedback_contract") == CONTRACT else "structured_989_v1"
        if statistics.get("encoding") != expected_encoding:
            raise ValueError("Observation encoding differs from the dataset contract")

        if statistics.get("coordinate_system") != dataset.index["coordinate_system"]:
            raise ValueError("Normalization belongs to a different coordinate system")

        for episode in dataset.episodes.values():
            if (
                episode.get("observation_type") != "structured_v1"
                or episode["action_type"] != ACTION_TYPE
                or episode["domain"] != "simulation"
                or episode["units"] != {"arm": "model_rad", "gripper": "model_rad"}
            ):
                raise ValueError("Adapter requires structured simulation-radian intent episodes")

        for field, size in (("state", 6), ("action", 5)):
            for name in ("mean", "std"):
                values = np.asarray(statistics[field][name], dtype=float)

                if values.shape != (size,) or not np.isfinite(values).all():
                    raise ValueError("Invalid normalization statistics")

                if name == "std" and np.any(values <= 0):
                    raise ValueError("Normalization scales must be positive")

    @classmethod
    def fit(cls, dataset, history_size=0, intent_timing=False, wrist_history=False, wrist_tilt=False,
            handoff_progress=False, local_placement=False):
        """Fit continuous scales using unique TRAINING rows only."""

        statistics = compute_statistics(dataset)
        statistics["coordinate_system"] = dataset.index["coordinate_system"]
        statistics["encoding"] = ENCODING if dataset.index.get("feedback_contract") == CONTRACT else "structured_989_v1"

        if intent_timing:
            statistics["intent_timing"] = dict(INTENT_TIMING)

        if wrist_history:
            statistics["wrist_history"] = WRIST_HISTORY

        if wrist_tilt:
            statistics["wrist_tilt"] = WRIST_TILT

        if handoff_progress:
            statistics["handoff_progress"] = dict(HANDOFF_PROGRESS)

        if local_placement:
            statistics["local_placement"] = LOCAL_PLACEMENT

        return cls(dataset, statistics, history_size)

    def __len__(self):
        """Return the number of selected action windows."""

        return len(self.dataset)

    def __getitem__(self, index):
        """Prepare one action chunk; never include outcome/contact evidence."""

        example = self.dataset[index]
        observation = example["observation"]

        if self.statistics.get("intent_timing") is not None:
            window = self.dataset.windows[index]
            observation = dict(observation, intent_elapsed_s=self.intent_elapsed[
                window["episode_id"], window["start"]
            ])

        if self.statistics.get("handoff_progress") is not None:
            window = self.dataset.windows[index]
            rows = self.dataset.episodes[window["episode_id"]]["samples"]
            anchor = rows[self.placement_starts[window["episode_id"]]]
            observation = dict(observation,
                               placement_elapsed_s=observation["time_s"] - anchor["time_s"],
                               placement_start_joints=anchor["state"][:5])

        arm = np.asarray(example["action"], dtype=float)
        arm = (arm - self.statistics["action"]["mean"]) / self.statistics["action"]["std"]

        result = {
            "observation": encode_observation(observation, self.statistics),
            "arm_targets": arm.astype(np.float32),
            "gripper_intent": np.asarray(example["gripper_intent"], dtype=np.int64),
            "action_valid": np.asarray(example["action_valid"], dtype=bool),
            "action_offset_s": np.asarray(example["action_offset_s"], dtype=np.float32),
        }

        if self.history_size:
            window = self.dataset.windows[index]
            rows = self.dataset.episodes[window["episode_id"]]["samples"]
            start = window["start"]
            run_start = self.run_starts[window["episode_id"], start]
            stride = self.dataset.index.get("sample_stride", 1)
            # Anchor sampling to the current command, even when a gap leaves
            # the history run starting between command boundaries.
            available = min(self.history_size - 1, (start - run_start) // stride)
            first = start - available * stride
            history = []

            for i in range(first, start + 1, stride):
                previous = None

                if i - stride >= run_start:
                    row = rows[i - stride]
                    previous = {"arm_targets": row["action"], "gripper_intent": row["gripper_intent"]}

                history_row = dict(rows[i], task_context=observation["task_context"])
                history.append(encode_history_step(rows[i]["state"], previous, self.statistics, history_row))

            result["history"], result["history_valid"] = pack_history(
                history, self.history_size, history_feature_size(self.statistics)
            )

        return result

    def batch(self, indices):
        """Stack explicit indices; the caller chooses training shuffle order."""

        rows = [self[index] for index in indices]

        if not rows:
            raise ValueError("Cannot build an empty batch")

        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}

    def decode_action(self, arm_targets, gripper_class):
        """Undo arm normalization for ONE tick; decode an already selected class.

        The policy runner chooses the gripper class and action-chunk scheduling.
        The environment validates physical joint limits after decoding.
        """

        arm = np.asarray(arm_targets, dtype=float)

        if arm.shape != (5,) or not np.isfinite(arm).all():
            raise ValueError("Expected five finite normalized targets")

        if type(gripper_class) not in (int, np.int64, np.int32) or not 0 <= gripper_class < 3:
            raise ValueError("Gripper class must be 0, 1 or 2")

        arm = arm * self.statistics["action"]["std"] + self.statistics["action"]["mean"]

        return {"arm_targets": arm.tolist(), "gripper_intent": INTENTS[gripper_class]}
