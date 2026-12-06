"""Train structured-observation ACT from indexed structured demonstrations.

One collection is loaded into memory for this development trainer. No random
frame split is created: train/validation membership comes from the existing index.
Test windows never participate in training or checkpoint selection.
"""

import argparse
import copy
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from manipulation.episodes import JOINTS
from manipulation.dataset import EpisodeDataset
from manipulation.gripper import ACTION_TYPE, INTENTS, controller_contract
from manipulation.act_policy import ACTPolicy, imitation_loss, resolve_device
from manipulation.training_adapter import (
    HISTORY_CONTRACT, INTENT_TIMING, TrainingAdapter, disturbance_interval,
    history_runs, observation_size, history_feature_size, WRIST_HISTORY, WRIST_TILT, HANDOFF_PROGRESS,
    LOCAL_PLACEMENT,
)
from manipulation.wrist_feedback import CONTRACT, ENCODING
from robot_calibration.records import read_json, sha256, write_json


def prepare_split(root, index, split, statistics=None, history_size=0,
                  intent_timing=False, wrist_history=False, wrist_tilt=False, handoff_progress=False,
                  local_placement=False):
    """Encode one explicit split once; fit scales only when preparing train."""

    dataset = EpisodeDataset(root, index, split=split, include_images=False)

    if statistics is None:
        if split != "train":
            raise ValueError("Only train may fit normalization")

        adapter = TrainingAdapter.fit(dataset, history_size, intent_timing, wrist_history, wrist_tilt,
                                      handoff_progress, local_placement)
    else:
        adapter = TrainingAdapter(dataset, statistics, history_size)

    arrays = adapter.batch(range(len(adapter)))
    batch = {name: torch.from_numpy(value) for name, value in arrays.items()}

    return adapter, batch


def normalized_joint_bounds(urdf, statistics):
    """Read limits from the exact simulation model and express them in action units."""

    expected = "so101-urdf:" + sha256(Path(urdf))

    if statistics["coordinate_system"][-1] != expected:
        raise ValueError("Training URDF hash differs from the demonstrations")

    joints = {joint.get("name"): joint for joint in ET.parse(urdf).getroot().findall("joint")}
    intervals = []

    for name, mean, scale in zip(
        JOINTS[:5], statistics["action"]["mean"], statistics["action"]["std"]
    ):
        limit = joints[name].find("limit")
        lower, upper = float(limit.get("lower")), float(limit.get("upper"))

        if not np.isfinite([lower, upper]).all() or upper - lower <= 2e-6:
            raise ValueError(f"Invalid physical joint interval: {name}")

        # A microradian inset absorbs float32 decoding round-off at hard limits.
        intervals.append([(lower + 1e-6 - mean) / scale, (upper - 1e-6 - mean) / scale])

    return intervals


def control_contract(dataset, batch):
    """Check uniform chunk timing and one explicit grip-controller configuration."""

    selected_episodes = {window["episode_id"] for window in dataset.windows}
    controllers = [controller_contract(dataset.episodes[key].get("gripper_controller", {}))
                   for key in sorted(selected_episodes)]

    if not controllers[0] or any(value != controllers[0] for value in controllers):
        raise ValueError("Episodes need the same gripper control law, speed and pressure settings")

    mask = batch["action_valid"]
    offsets = batch["action_offset_s"]
    adjacent = mask[:, 1:] & mask[:, :-1]
    intervals = torch.diff(offsets, dim=1)[adjacent]

    if intervals.numel() == 0:
        raise ValueError("Use chunks of at least two actions to establish control timing")

    dt = float(intervals.median())

    if dt <= 0 or not torch.allclose(intervals, torch.full_like(intervals, dt), atol=1e-7, rtol=0):
        raise ValueError("ACT execution requires uniformly sampled action chunks")

    if not torch.allclose(offsets[:, 0], torch.zeros_like(offsets[:, 0]), atol=1e-7, rtol=0):
        raise ValueError("First target must belong to the current observation tick")

    # Equal coarse intervals can conceal irregular timestamps in skipped rows.
    # History and the runtime clock both require a uniform underlying tick.
    raw_dt = dt / dataset.index.get("sample_stride", 1)
    for key in selected_episodes:
        rows = dataset.episodes[key]["samples"]

        for start, stop in history_runs(dataset.episodes[key], dataset.index["max_gap_s"]):
            times = np.array([row["time_s"] for row in rows[start:stop]])
            commands = np.array([row["command_interval_s"][0] for row in rows[start:stop]])

            if not np.allclose(np.diff(times), raw_dt, atol=1e-7, rtol=0):
                raise ValueError("Underlying recording ticks must be uniformly sampled")

            if not np.allclose(commands, times, atol=1e-7, rtol=0):
                raise ValueError("Recorded commands must align with observation ticks")

    return dt, controllers[0]


@torch.inference_mode()
def evaluate(model, batch, statistics, batch_size, gripper_weight):
    """Evaluate z=0 predictions, as at rollout, with no future-action leakage."""

    model.eval()
    device = next(model.parameters()).device
    sums = {
        "arm_l1": 0.0,
        "gripper_ce": 0.0,
        "arm_squared_rad": 0.0,
        "first_squared_rad": 0.0,
        "correct": 0,
        "first_correct": 0,
        "valid_actions": 0,
        "windows": 0,
        "startup_squared_rad": 0.0,
        "startup_windows": 0,
        "intent_switches": 0,
        "correct_intent_switches": 0,
    }
    confusion = torch.zeros(3, 3, dtype=torch.int64, device=device)
    scale = torch.tensor(statistics["action"]["std"], dtype=torch.float32, device=device)

    for start in range(0, len(batch["observation"]), batch_size):
        part = {
            name: value[start:start + batch_size].to(device)
            for name, value in batch.items()
        }
        context = {key: part[key] for key in ("history", "history_valid") if key in part}
        arm, logits, _ = model(part["observation"], **context)
        _, arm_loss, gripper_loss, _ = imitation_loss(arm, logits, part, gripper_weight)
        mask = part["action_valid"]
        count = int(mask.sum())
        residual = (arm - part["arm_targets"]) * scale
        correct = logits.argmax(-1) == part["gripper_intent"]

        sums["arm_l1"] += float(arm_loss) * count
        sums["gripper_ce"] += float(gripper_loss) * count
        sums["arm_squared_rad"] += float(residual[mask].square().sum())
        sums["correct"] += int(correct[mask].sum())
        sums["valid_actions"] += count
        sums["first_squared_rad"] += float(residual[:, 0].square().sum())
        sums["first_correct"] += int(correct[:, 0].sum())
        sums["windows"] += len(arm)

        # Averages can hide a bad first command. History marks run starts by
        # the absence of a preceding command, without using expert phase labels.
        if "history" in part:
            startup = part["history"][:, -1, 14] == 0
            sums["startup_squared_rad"] += float(residual[startup, 0].square().sum())
            sums["startup_windows"] += int(startup.sum())

            previous = part["history"][:, -1, 11:14].argmax(-1)
            switches = ~startup & (part["gripper_intent"][:, 0] != previous)
            sums["intent_switches"] += int(switches.sum())
            sums["correct_intent_switches"] += int(correct[switches, 0].sum())

        pairs = part["gripper_intent"][:, 0] * 3 + logits[:, 0].argmax(-1)
        confusion += torch.bincount(pairs, minlength=9).reshape(3, 3)

    count = sums["valid_actions"]
    arm_l1 = sums["arm_l1"] / count
    gripper_ce = sums["gripper_ce"] / count
    windows = sums["windows"]

    return {
        "loss": arm_l1 + gripper_weight * gripper_ce,
        "arm_l1_normalized": arm_l1,
        "gripper_cross_entropy": gripper_ce,
        "arm_rmse_deg": float(np.degrees(np.sqrt(sums["arm_squared_rad"] / (5 * count)))),
        "gripper_accuracy": sums["correct"] / count,
        "first_action_arm_rmse_deg": float(np.degrees(np.sqrt(sums["first_squared_rad"] / (5 * windows)))),
        "first_action_gripper_accuracy": sums["first_correct"] / windows,
        "intent_switches": sums["intent_switches"],
        "intent_switch_accuracy": (sums["correct_intent_switches"] / sums["intent_switches"]
                                   if sums["intent_switches"] else None),
        "startup_windows": sums["startup_windows"],
        "startup_arm_rmse_deg": (
            float(np.degrees(np.sqrt(sums["startup_squared_rad"] / (5 * sums["startup_windows"]))))
            if sums["startup_windows"] else None
        ),
        "valid_chunk_targets": count,
        "first_action_intent_confusion": confusion.cpu().tolist(),
        "first_action_intent_recall": {
            label: float(confusion[i, i] / confusion[i].sum()) if int(confusion[i].sum()) else None
            for i, label in enumerate(INTENTS)
        },
    }


def recovery_windows(dataset, seconds):
    """Mark the first seconds of verified expert correction, for sampling only.

    Prefix/disturbance actions remain excluded targets. This mask is never an actor input;
    all labels still come from independently successful expert continuations.
    """

    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Recovery duration must be positive and finite")

    mask = torch.zeros(len(dataset), dtype=torch.bool)
    starts = {}

    for key, episode in dataset.episodes.items():
        if (episode.get("physical_outcome_verified") is not True
                or not episode["imitation_candidate"]):
            continue

        if episode.get("segment_kind") == "simulated_expert_takeover":
            start = episode["provenance"]["takeover"]["takeover_step"]
        else:
            interval = disturbance_interval(episode)

            if interval is None:
                continue

            start = interval[1]

        starts[key] = episode["samples"][start]["time_s"]

    for i, window in enumerate(dataset.windows):
        key = window["episode_id"]

        if key not in starts:
            continue

        rows = dataset.episodes[key]["samples"]
        elapsed = rows[window["start"]]["time_s"] - starts[key]
        mask[i] = 0 <= elapsed < seconds

    return mask


def sampling_weights(batch, transition_weight, recovery_mask=None, recovery_weight=1.0):
    """Emphasize switches and verified correction windows in TRAINING only.

    Weights combine by maximum, not multiplication. Uniform sampling remains the
    default, validation stays unweighted, and actor inputs never include masks.
    """

    if (not np.isfinite([transition_weight, recovery_weight]).all()
            or min(transition_weight, recovery_weight) < 1):
        raise ValueError("Sampling weights must be finite and at least one")

    labels = batch["gripper_intent"]
    weights = torch.ones(len(labels))

    if "history" not in batch:
        if transition_weight != 1:
            raise ValueError("Transition sampling requires causal history")
    else:
        previous = batch["history"][:, -1]
        important = (previous[:, 14] == 0) | (labels[:, 0] != previous[:, 11:14].argmax(-1))
        weights = torch.where(important, float(transition_weight), 1.)

    if recovery_mask is not None:
        if recovery_mask.dtype != torch.bool or recovery_mask.shape != weights.shape:
            raise ValueError("Recovery mask must be Boolean with one entry per window")

        weights = torch.maximum(weights, torch.where(recovery_mask, float(recovery_weight), 1.))
    elif recovery_weight != 1:
        raise ValueError("Recovery sampling requires an explicit correction mask")

    return weights


def train(root, index_path, output, epochs=100, batch_size=256, hidden_size=128,
          learning_rate=0.0001, gripper_weight=1.0, seed=7, threads=2, robot_urdf=None,
          kl_weight=10.0, n_heads=4, n_layers=2, latent_size=32, dropout=0.1,
          n_action_steps=None, device="cpu", history_size=8, initialize_from=None,
          transition_weight=1.0, intent_timing=False, save_snapshots=False,
          recovery_weight=1.0, recovery_seconds=1.0, arm_head="relative",
          wrist_history=False, wrist_tilt=False, wrist_token=False, handoff_progress=False,
          local_placement=False):
    """Train and save best/last checkpoints with split and source provenance."""

    if any(type(v) is not int or v <= 0 for v in (epochs, batch_size, hidden_size, threads)):
        raise ValueError("Epochs, batch size, hidden size and threads must be positive integers")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    if (not np.isfinite([transition_weight, recovery_weight, recovery_seconds]).all()
            or min(transition_weight, recovery_weight) < 1 or recovery_seconds <= 0):
        raise ValueError("Sampling weights must be at least one and recovery seconds positive; all finite")

    if not np.isfinite([gripper_weight, kl_weight]).all() or min(gripper_weight, kl_weight) <= 0:
        raise ValueError("Gripper and KL weights must be positive and finite")

    if robot_urdf is None:
        raise ValueError("Provide the simulation URDF to bound policy outputs")

    if arm_head not in ("relative", "absolute"):
        raise ValueError("Arm head must be relative or absolute")

    if wrist_token and not (wrist_history and wrist_tilt):
        raise ValueError("--wrist-token requires --wrist-history and --wrist-tilt")

    if handoff_progress and (not wrist_history or not wrist_tilt or wrist_token):
        raise ValueError("--handoff-progress requires wrist history and tilt, without a separate wrist token")

    if local_placement and not handoff_progress:
        raise ValueError("--local-placement requires --handoff-progress")

    device = resolve_device(device)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    index = read_json(Path(index_path))

    if handoff_progress and (index.get("control_scope") != "place" or not index.get("release_handoff")):
        raise ValueError("--handoff-progress requires a placement-only release-handoff index")

    if n_action_steps is None:
        n_action_steps = min(4, index["horizon"])

    if type(n_action_steps) is not int or not 1 <= n_action_steps <= index["horizon"]:
        raise ValueError("Action execution length must be between one and the chunk horizon")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "history_contract": HISTORY_CONTRACT,
        "status": "preparing",
        "architecture": "structured_act_temporal_v2",
        "control_scope": index.get("control_scope", "transfer"),
        "release_handoff": index.get("release_handoff", False),
        "arm_head": arm_head,
        "device": str(device),
        "torch_hip_version": torch.version.hip,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "kl_weight": kl_weight,
        "n_action_steps": n_action_steps,
        "sample_stride": index.get("sample_stride", 1),
        "history_size": history_size,
        "wrist_history": WRIST_HISTORY if wrist_history else None,
        "wrist_tilt": WRIST_TILT if wrist_tilt else None,
        "wrist_token": wrist_token,
        "handoff_progress": dict(HANDOFF_PROGRESS) if handoff_progress else None,
        "local_placement": LOCAL_PLACEMENT if local_placement else None,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "latent_size": latent_size,
        "dropout": dropout,
        "collection_sha256": sha256(Path(root) / "manifest.json"),
        "index_sha256": sha256(Path(index_path)),
        "split_groups": {split: sorted(group for group, assigned in index["split_groups"].items()
                                       if assigned == split)
                         for split in ("train", "validation", "test")},
        "split_lineage_complete": True,
        "robot_urdf_sha256": sha256(Path(robot_urdf)),
        "epochs": epochs, "batch_size": batch_size, "hidden_size": hidden_size,
        "learning_rate": learning_rate, "gripper_weight": gripper_weight,
        "transition_weight": transition_weight,
        "recovery_weight": recovery_weight,
        "recovery_seconds": recovery_seconds,
        "intent_timing": dict(INTENT_TIMING) if intent_timing else None,
        "save_snapshots": save_snapshots,
        "seed": seed, "threads": threads, "torch_version": str(torch.__version__),
        "initialize_from_sha256": sha256(Path(initialize_from)) if initialize_from else None,
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("train.py", "act_policy.py", "training_adapter.py", "dataset.py", "episodes.py", "wrist_feedback.py", "gripper.py")
        },
    }
    write_json(output / "manifest.json", manifest)

    try:
        initial = None

        if initialize_from is not None:
            initial = torch.load(Path(initialize_from), map_location="cpu", weights_only=True)

            parent = initial.get("training_provenance", {})
            ancestors = parent.get("split_groups", {})
            manifest["split_lineage_complete"] = bool(ancestors) and parent.get("split_lineage_complete", False)
            if set(manifest["split_groups"]["validation"]) & set(ancestors.get("train", [])):
                raise ValueError("Validation games were used to train the parent checkpoint")

            for split in ("train", "validation"):
                manifest["split_groups"][split] = sorted(set(manifest["split_groups"][split])
                                                         | set(ancestors.get(split, [])))

            if (
                initial.get("schema_version") not in (4, 5, 6, 7, 8, 9, 10)
                or initial.get("architecture") != manifest["architecture"]
                or initial.get("history_contract") != HISTORY_CONTRACT
                or initial.get("action_type") != ACTION_TYPE
                or initial.get("intent_classes") != list(INTENTS)
            ):
                raise ValueError("Initialization requires a compatible temporal ACT checkpoint")

            # Explicit one-way migration: retain joint scales and all old weights.
            # New wrist input weights start at zero, preserving parent behavior.
            if index.get("feedback_contract") == CONTRACT and initial["schema_version"] == 4:
                initial = copy.deepcopy(initial)
                initial["statistics"]["encoding"] = ENCODING
                initial["model_config"]["observation_size"] = 1001
                initial["model_state"]["context_projection.weight"] = torch.nn.functional.pad(
                    initial["model_state"]["context_projection.weight"], (0, 12)
                )
                manifest["input_migration"] = "989_to_1001_zero_initialized_wrist_columns"

            if intent_timing != (initial["statistics"].get("intent_timing") is not None):
                raise ValueError("Initialization and --intent-timing must agree; train a new timed model first")

            if wrist_history and initial["statistics"].get("wrist_history") is None:
                if not history_size or initial["model_config"].get("history_size") != history_size:
                    raise ValueError("Wrist migration requires unchanged positive history size")

                # Zero new columns: the migrated model initially matches its parent
                # up to floating-point roundoff. Training can then learn to use past wrist poses.
                initial = copy.deepcopy(initial)
                initial["statistics"]["wrist_history"] = WRIST_HISTORY
                initial["model_config"]["history_features"] = 27
                initial["model_state"]["history_projection.weight"] = torch.nn.functional.pad(
                    initial["model_state"]["history_projection.weight"], (0, 12)
                )
                manifest["history_migration"] = "15_to_27_zero_initialized_wrist_columns"

            if wrist_history != (initial["statistics"].get("wrist_history") is not None):
                raise ValueError("Initialization and --wrist-history must agree")

            if wrist_tilt and initial["statistics"].get("wrist_tilt") is None:
                if not wrist_history:
                    raise ValueError("Tilt requires --wrist-history")

                initial = copy.deepcopy(initial)
                initial["statistics"]["wrist_tilt"] = WRIST_TILT
                initial["model_config"]["history_features"] = 31
                initial["model_config"]["observation_size"] = observation_size(initial["statistics"])

                for name in ("context_projection.weight", "history_projection.weight"):
                    initial["model_state"][name] = torch.nn.functional.pad(
                        initial["model_state"][name], (0, 4)
                    )

                manifest["tilt_migration"] = "four_zero_initialized_current_and_history_columns"

            if wrist_tilt != (initial["statistics"].get("wrist_tilt") is not None):
                raise ValueError("Initialization and --wrist-tilt must agree")

            if handoff_progress and initial["statistics"].get("handoff_progress") is None:
                if initial["model_config"].get("wrist_token", False):
                    raise ValueError("Handoff migration requires the combined context encoder")

                initial = copy.deepcopy(initial)
                initial["statistics"]["handoff_progress"] = dict(HANDOFF_PROGRESS)
                initial["model_config"]["observation_size"] = observation_size(initial["statistics"])
                initial["model_state"]["context_projection.weight"] = torch.nn.functional.pad(
                    initial["model_state"]["context_projection.weight"], (0, 6)
                )
                manifest["handoff_migration"] = "six_zero_initialized_current_progress_columns"

            if handoff_progress != (initial["statistics"].get("handoff_progress") is not None):
                raise ValueError("Initialization and --handoff-progress must agree")

            if local_placement and initial["statistics"].get("local_placement") is None:
                initial = copy.deepcopy(initial)
                initial["statistics"]["local_placement"] = LOCAL_PLACEMENT
                initial["model_config"]["observation_size"] = observation_size(initial["statistics"])
                # Retain metric/wrist weights, discard board and square-ID columns,
                # and append zero weights for piece kind. Predictions DO change.
                initial["model_state"]["context_projection.weight"] = torch.nn.functional.pad(
                    initial["model_state"]["context_projection.weight"][:, 960:], (0, 6)
                )
                manifest["local_migration"] = "remove_960_identity_columns_append_six_zero_piece_kinds"

            if local_placement != (initial["statistics"].get("local_placement") is not None):
                raise ValueError("Initialization and --local-placement must agree")

        # Preserve the learned input/output coordinates when adding demonstrations.
        # This is a new fine-tuning run with a fresh optimizer, not exact resume.
        adapter, training = prepare_split(
            root, index, "train", initial["statistics"] if initial else None, history_size, intent_timing,
            wrist_history, wrist_tilt, handoff_progress, local_placement
        )
        dt, controller = control_contract(adapter.dataset, training)
        validation = None

        if any(window["split"] == "validation" for window in index["windows"]):
            validation_adapter, validation = prepare_split(
                root, index, "validation", adapter.statistics, history_size
            )
            validation_dt, validation_controller = control_contract(validation_adapter.dataset, validation)

            if not np.isclose(dt, validation_dt, atol=1e-9, rtol=0) or controller != validation_controller:
                raise ValueError("Training and validation controller/timing contracts differ")

        selection = "validation" if validation is not None else "training_diagnostic_only"
        manifest.update(
            status="training", selection=selection, control_dt_s=dt,
            physics_dt_s=dt / index.get("sample_stride", 1),
            training_windows=len(training["observation"]),
            validation_windows=0 if validation is None else len(validation["observation"]),
        )
        write_json(output / "manifest.json", manifest)
        write_json(output / "normalization.json", adapter.statistics)
        bounds = normalized_joint_bounds(robot_urdf, adapter.statistics)
        model_config = {
            "horizon": index["horizon"],
            "hidden_size": hidden_size,
            "arm_bounds": bounds,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "latent_size": latent_size,
            "dropout": dropout,
            "history_size": history_size,
        }

        if wrist_history:
            model_config["history_features"] = history_feature_size(adapter.statistics)

        if wrist_token:
            model_config["wrist_token"] = True

        if adapter.statistics["encoding"] == ENCODING or intent_timing:
            model_config["observation_size"] = observation_size(adapter.statistics)

        state_stats = adapter.statistics["state"]
        action_stats = adapter.statistics["action"]
        action_scale = np.asarray(action_stats["std"])

        if arm_head == "relative":
            model_config["state_to_action"] = [
                (np.asarray(state_stats["std"][:5]) / action_scale).tolist(),
                ((np.asarray(state_stats["mean"][:5]) - action_stats["mean"]) / action_scale).tolist(),
            ]
        else:
            # Existing ACT absolute head: regress bounded joint targets directly.
            # Observations, physical actions and lower-level control are unchanged.
            model_config["state_to_action"] = None

        manifest["arm_parameterization"] = "measured_joint_relative" if arm_head == "relative" else "absolute_joint_targets"
        write_json(output / "manifest.json", manifest)

        model = ACTPolicy(**model_config).to(device)

        if initial is not None:
            split_token = wrist_token and not initial["model_config"].get("wrist_token", False)
            expected_config = dict(initial["model_config"])

            if split_token:
                expected_config["wrist_token"] = True

            if (
                expected_config != model_config
                or initial["sample_stride"] != index.get("sample_stride", 1)
                or initial["n_action_steps"] != n_action_steps
                or not np.isclose(initial["control_dt_s"], dt, atol=1e-9, rtol=0)
                or initial["gripper_controller"] != controller
            ):
                raise ValueError("Initialization model, timing or controller contract differs")

            if split_token:
                model.load_context_weights(initial["model_state"])
                manifest["token_migration"] = "current_wrist_and_tilt_columns_split_into_appended_token"
            else:
                model.load_state_dict(initial["model_state"])

        # Keep minibatch/posterior draws comparable when input width changes.
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        recovery_mask = recovery_windows(adapter.dataset, recovery_seconds)
        manifest["recovery_windows"] = int(recovery_mask.sum())

        if recovery_weight > 1 and not recovery_mask.any():
            raise ValueError("No verified correction windows available for recovery sampling")

        weights = sampling_weights(training, transition_weight, recovery_mask, recovery_weight)
        manifest["emphasized_training_windows"] = int((weights > 1).sum())
        best_loss = float("inf")
        history = []

        for epoch in range(epochs + 1):
            if epoch:
                model.train()
                order = (torch.randperm(len(weights)) if transition_weight == recovery_weight == 1 else
                         torch.multinomial(weights, len(weights), replacement=True))

                objective_sum = 0.0
                kl_sum = 0.0

                for indices in order.split(batch_size):
                    batch = {name: value[indices].to(device) for name, value in training.items()}
                    optimizer.zero_grad(set_to_none=True)
                    context = {key: batch[key] for key in ("history", "history_valid") if key in batch}
                    arm, logits, posterior = model(batch["observation"], batch, **context)
                    loss, _, _, kl = imitation_loss(
                        arm, logits, batch, gripper_weight, posterior, kl_weight
                    )

                    if not torch.isfinite(loss):
                        raise ValueError("Training loss became non-finite")

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    objective_sum += float(loss.detach()) * len(indices)
                    kl_sum += float(kl.detach()) * len(indices)

            if epoch not in (0, 1, epochs) and epoch % 10:
                continue

            metrics = {"epoch": epoch, "train": evaluate(
                model, training, adapter.statistics, batch_size, gripper_weight
            )}

            if epoch:
                metrics["training_objective"] = objective_sum / len(order)
                metrics["posterior_kl"] = kl_sum / len(order)

            if validation is not None:
                metrics["validation"] = evaluate(
                    model, validation, adapter.statistics, batch_size, gripper_weight
                )

            history.append(metrics)
            write_json(output / "metrics.json", history)
            print(json.dumps(metrics), flush=True)
            selected_loss = metrics.get("validation", metrics["train"])["loss"]
            schema = 5 if adapter.statistics["encoding"] == ENCODING else 4
            if intent_timing:
                schema = 6
            if wrist_history:
                schema = 7
            if wrist_tilt:
                schema = 8
            if handoff_progress:
                schema = 9
            if local_placement:
                schema = 10

            checkpoint = {
                "schema_version": schema,
                "history_contract": HISTORY_CONTRACT,
                "architecture": "structured_act_temporal_v2",
                "action_type": ACTION_TYPE,
                "control_scope": index.get("control_scope", "transfer"),
                "release_handoff": index.get("release_handoff", False),
                "n_action_steps": n_action_steps,
                "sample_stride": index.get("sample_stride", 1),
                "intent_classes": list(INTENTS), "statistics": adapter.statistics,
                "model_config": model_config,
                "model_state": model.state_dict(), "control_dt_s": dt,
                "gripper_controller": controller, "epoch": epoch,
                "selection": selection, "training_provenance": manifest,
            }

            if selected_loss < best_loss:
                best_loss = selected_loss
                torch.save(checkpoint, output / "best.pt")
                manifest["best_epoch"] = epoch

            torch.save(checkpoint, output / "last.pt")

            if save_snapshots:
                snapshots = output / "snapshots"
                snapshots.mkdir(exist_ok=True)
                torch.save(checkpoint, snapshots / f"epoch_{epoch:04d}.pt")

        manifest.update(status="completed", best_selection_loss=best_loss)
        return manifest
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)


def main():
    """Run a reproducible ACT training experiment in a fresh output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--gripper-weight", type=float, default=1.0)
    parser.add_argument("--transition-weight", type=float, default=1.0,
                        help="Training sampling weight for startup/switch chunks; validation stays unweighted")
    parser.add_argument("--recovery-weight", type=float, default=1.0,
                        help="Sampling weight for the start of verified expert takeovers")
    parser.add_argument("--recovery-seconds", type=float, default=1.0,
                        help="Duration after expert takeover eligible for recovery emphasis")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-action-steps", type=int, help="Chunk prefix to execute; default min(4, horizon)")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--arm-head", choices=("relative", "absolute"), default="relative",
                        help="Existing ACT head to train; changing heads requires a fresh model")
    parser.add_argument("--save-snapshots", action="store_true",
                        help="Keep evaluated epochs for later autonomous validation selection")
    parser.add_argument("--intent-timing", action="store_true",
                        help="Append elapsed seconds since the previous issued intent changed")
    parser.add_argument("--wrist-history", action="store_true",
                        help="Include timestamped wrist pose, validity, confidence and age in temporal history")
    parser.add_argument("--wrist-tilt", action="store_true",
                        help="Add board-relative piece tilt and validity to current input and wrist history")
    parser.add_argument("--wrist-token", action="store_true",
                        help="Experimental separate current wrist/tilt token; requires wrist history and tilt")
    parser.add_argument("--handoff-progress", action="store_true",
                        help="Placement-only elapsed time and measured joint displacement since planner lowering")
    parser.add_argument("--local-placement", action="store_true",
                        help="Replace board occupancy and square IDs with piece kind; retain metric task geometry")
    parser.add_argument("--history-size", type=int, default=8)
    parser.add_argument("--initialize-from", type=Path,
                        help="Fine-tune compatible ACT weights and normalization; fresh optimizer")
    args = parser.parse_args()

    train(
        args.episodes, args.index, args.output,
        epochs=args.epochs, batch_size=args.batch_size, hidden_size=args.hidden_size,
        learning_rate=args.learning_rate, gripper_weight=args.gripper_weight,
        seed=args.seed, threads=args.threads, robot_urdf=args.robot_urdf,
        kl_weight=args.kl_weight, n_heads=args.n_heads, n_layers=args.n_layers,
        latent_size=args.latent_size, dropout=args.dropout,
        n_action_steps=args.n_action_steps, device=args.device, history_size=args.history_size,
        initialize_from=args.initialize_from,
        transition_weight=args.transition_weight, intent_timing=args.intent_timing,
        save_snapshots=args.save_snapshots,
        recovery_weight=args.recovery_weight, recovery_seconds=args.recovery_seconds,
        arm_head=args.arm_head, wrist_history=args.wrist_history, wrist_tilt=args.wrist_tilt,
        wrist_token=args.wrist_token, handoff_progress=args.handoff_progress,
        local_placement=args.local_placement,
    )


if __name__ == "__main__":
    main()
