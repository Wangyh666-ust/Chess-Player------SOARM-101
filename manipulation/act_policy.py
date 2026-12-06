"""Structured-observation ACT: conditional VAE, transformer and chunk execution.

This structured-observation adaptation uses native PyTorch modules. The default
arm head learns offsets from measured joints; an absolute-target head is optional.
Both respect simulation URDF limits. Gripper intent is a categorical prediction.
No expert actions are available to the inference path.
"""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from manipulation.gripper import ACTION_TYPE, INTENTS
from manipulation.training_adapter import (
    encode_observation, encode_history_step, pack_history, observation_size, history_feature_size,
)
from manipulation.wrist_feedback import ENCODING


def resolve_device(name):
    """Select CPU or PyTorch's CUDA interface (also used by ROCm on AMD)."""

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    if name not in ("cpu", "cuda"):
        raise ValueError("Device must be auto, cpu or cuda")

    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("GPU requested but this PyTorch installation has no available GPU")

    return torch.device(name)


class ACTPolicy(nn.Module):
    """Predict action chunks conditioned on state, task geometry and a latent z.

    During training a masked transformer encodes demonstrated actions into a
    Gaussian posterior. During inference z is zero: demonstrations are never
    supplied. Observation tokens replace ACT's usual image features.
    """

    def __init__(self, horizon=24, hidden_size=128, arm_bounds=None,
                 n_heads=4, n_layers=2, latent_size=32, dropout=0.1, history_size=0,
                 state_to_action=None, observation_size=989, history_features=15,
                 wrist_token=False):
        super().__init__()

        sizes = (horizon, hidden_size, n_heads, n_layers, latent_size)

        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("ACT dimensions must be positive integers")

        if hidden_size % n_heads or not 0 <= dropout < 1:
            raise ValueError("Hidden size must divide into heads; dropout must be in [0, 1)")

        bounds = torch.as_tensor(arm_bounds, dtype=torch.float32)

        if bounds.shape != (5, 2) or not torch.isfinite(bounds).all():
            raise ValueError("Expected five finite normalized joint intervals")

        if not torch.all(bounds[:, 0] < bounds[:, 1]):
            raise ValueError("Joint intervals must have positive width")

        if type(history_size) is not int or history_size < 0:
            raise ValueError("History size must be a nonnegative integer")

        if history_features not in (15, 27, 31) or (history_features > 15 and not history_size):
            raise ValueError("Unsupported history feature dimensions")

        self.history_features = history_features
        self.history_size = history_size
        if observation_size not in (57, 58, 989, 990, 1001, 1002, 1005, 1006, 1011, 1012):
            raise ValueError("Unsupported structured observation size")
        self.observation_size = observation_size
        if type(wrist_token) is not bool or (wrist_token and (
                observation_size not in (1005, 1006) or history_features != 31)):
            raise ValueError("Separate wrist token requires current wrist tilt and wrist history")

        self.wrist_token = wrist_token
        self.horizon = horizon
        self.latent_size = latent_size
        self.register_buffer("arm_midpoint", bounds.mean(dim=1))
        self.register_buffer("arm_half_range", (bounds[:, 1] - bounds[:, 0]) / 2)

        # Separate robot state and structured environment/task tokens.
        self.state_projection = nn.Linear(6, hidden_size)
        self.context_projection = nn.Linear(observation_size - 6 - 16 * wrist_token, hidden_size)
        self.latent_projection = nn.Linear(latent_size, hidden_size)
        self.context_positions = nn.Embedding(3 + history_size + wrist_token, hidden_size)

        if wrist_token:
            self.wrist_projection = nn.Linear(16, hidden_size)

        if history_size:
            self.history_projection = nn.Linear(history_features, hidden_size)

        self.queries = nn.Embedding(horizon, hidden_size)

        def encoder():
            layer = nn.TransformerEncoderLayer(
                hidden_size, n_heads, hidden_size * 4, dropout,
                batch_first=True, activation="relu",
            )
            return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

        self.observation_encoder = encoder()
        decoder_layer = nn.TransformerDecoderLayer(
            hidden_size, n_heads, hidden_size * 4, dropout,
            batch_first=True, activation="relu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, n_layers)

        # Posterior input: [CLS], measured state, then masked action tokens.
        self.posterior_encoder = encoder()
        self.posterior_cls = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.action_projection = nn.Linear(5 + len(INTENTS), hidden_size)
        self.posterior_positions = nn.Embedding(horizon + 2, hidden_size)
        self.posterior_parameters = nn.Linear(hidden_size, latent_size * 2)
        self.arm_head = nn.Linear(hidden_size, 5)
        self.gripper_head = nn.Linear(hidden_size, len(INTENTS))

        # Convert normalized measured joints to normalized action coordinates.
        # None selects bounded absolute targets instead of measured-joint offsets.
        self.relative_arm = state_to_action is not None

        if self.relative_arm:
            affine = torch.as_tensor(state_to_action, dtype=torch.float32)

            if affine.shape != (2, 5) or not torch.isfinite(affine).all() or not (affine[0] > 0).all():
                raise ValueError("State-to-action conversion needs five positive scales and finite offsets")

            self.register_buffer("state_to_action", affine)
            nn.init.zeros_(self.arm_head.weight)
            nn.init.zeros_(self.arm_head.bias)

    def load_context_weights(self, state):
        """Warm-start a wrist-token model from the original combined encoder.

        Move the 12 current wrist and four tilt columns into their own projection.
        Keep timing in the task token and preserve all existing token positions.
        Attention now sees an extra token, so predictions are NOT preserved;
        this is a trainable architecture experiment, not a checkpoint upgrade.
        """

        if not self.wrist_token:
            raise ValueError("Weight splitting requires a separate wrist token")

        weights = dict(state)
        context = weights["context_projection.weight"]
        expected = (self.context_projection.out_features, self.observation_size - 6)

        if tuple(context.shape) != expected or "wrist_projection.weight" in weights:
            raise ValueError("Expected original combined context weights")

        # Observation layout: state6, task983, wrist12, optional timer1, tilt4.
        weights["wrist_projection.weight"] = torch.cat((context[:, 983:995], context[:, -4:]), dim=1)
        weights["wrist_projection.bias"] = torch.zeros_like(weights["context_projection.bias"])
        weights["context_projection.weight"] = torch.cat((context[:, :983], context[:, 995:-4]), dim=1)
        weights["context_positions.weight"] = F.pad(weights["context_positions.weight"], (0, 0, 0, 1))
        self.load_state_dict(weights)

    def forward(self, observation, targets=None, history=None, history_valid=None):
        """Return arm [B,H,5], logits [B,H,3], and optional posterior (mu, logvar).

        Pass targets only for the CVAE training objective. Padding is sanitized
        before projection as well as masked in attention, so NaNs or invalid
        class IDs in padded slots cannot contaminate the posterior.
        """

        if observation.ndim != 2 or observation.shape[1] != self.observation_size:
            raise ValueError("Observation does not match the ACT input contract")

        state = self.state_projection(observation[:, :6])
        batch_size = observation.shape[0]
        posterior = None
        z = observation.new_zeros(batch_size, self.latent_size)

        if targets is not None:
            valid = targets["action_valid"]

            if valid.dtype != torch.bool or valid.shape != (batch_size, self.horizon):
                raise ValueError("Posterior requires a Boolean [batch, horizon] mask")

            if not valid.any(dim=1).all():
                raise ValueError("Each posterior needs at least one valid action")

            arm = targets["arm_targets"].masked_fill(~valid.unsqueeze(-1), 0)
            classes = targets["gripper_intent"].masked_fill(~valid, 0)
            intents = F.one_hot(classes, len(INTENTS)).to(observation.dtype)
            actions = self.action_projection(torch.cat((arm, intents), dim=-1))
            tokens = torch.cat((
                self.posterior_cls.expand(batch_size, -1, -1),
                state.unsqueeze(1), actions,
            ), dim=1)
            padding = torch.cat((
                valid.new_zeros(batch_size, 2), ~valid,
            ), dim=1)
            encoded = self.posterior_encoder(
                tokens + self.posterior_positions.weight,
                src_key_padding_mask=padding,
            )
            mu, logvar = self.posterior_parameters(encoded[:, 0]).chunk(2, dim=-1)
            posterior = (mu, logvar)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

        context = observation[:, 6:]

        if self.wrist_token:
            context = torch.cat((observation[:, 6:989], observation[:, 1001:-4]), dim=1)

        tokens = torch.stack((
            state, self.context_projection(context), self.latent_projection(z),
        ), dim=1)
        padding = None

        if self.history_size:
            expected = (batch_size, self.history_size)

            if history is None or history.shape != (*expected, self.history_features):
                raise ValueError("History features disagree with model dimensions")

            if history_valid is None or history_valid.shape != expected or history_valid.dtype != torch.bool:
                raise ValueError("Expected a Boolean [batch, history] mask")

            if not history_valid[:, -1].all():
                raise ValueError("History must include the current measured state")

            clean = history.masked_fill(~history_valid.unsqueeze(-1), 0)
            tokens = torch.cat((tokens, self.history_projection(clean)), dim=1)
            padding = torch.cat((history_valid.new_zeros(batch_size, 3), ~history_valid), dim=1)

        if self.wrist_token:
            # Validity, confidence and age stay in the token, including dropouts.
            # Append after history so old positional embeddings keep their meaning.
            wrist = torch.cat((observation[:, 989:1001], observation[:, -4:]), dim=1)
            tokens = torch.cat((tokens, self.wrist_projection(wrist).unsqueeze(1)), dim=1)
            padding = F.pad(padding, (0, 1), value=False)

        memory = self.observation_encoder(
            tokens + self.context_positions.weight, src_key_padding_mask=padding,
        )
        queries = self.queries.weight.unsqueeze(0).expand(batch_size, -1, -1)

        # Encoder masks hide padded keys, not padded output rows. Keep those
        # rows out of decoder cross-attention too, especially at episode start.
        decoded = self.decoder(queries, memory, memory_key_padding_mask=padding)
        prediction = self.arm_head(decoded)

        if self.relative_arm:
            current = observation[:, :5] * self.state_to_action[0] + self.state_to_action[1]
            arm = current.unsqueeze(1) + prediction
            arm = torch.clamp(
                arm, min=self.arm_midpoint - self.arm_half_range,
                max=self.arm_midpoint + self.arm_half_range,
            )
        else:
            arm = self.arm_midpoint + self.arm_half_range * torch.tanh(prediction)

        return arm, self.gripper_head(decoded), posterior


def imitation_loss(arm, gripper, batch, gripper_weight=1.0,
                   posterior=None, kl_weight=10.0):
    """ACT objective: masked arm L1 + categorical cross entropy + Gaussian KL.

    KL is summed over latent dimensions then averaged over the batch. Inference
    evaluation has no posterior, so it reports only zero-latent prediction loss.
    """

    mask = batch["action_valid"]

    if mask.dtype != torch.bool or not mask.any():
        raise ValueError("Loss needs a Boolean mask with at least one valid action")

    if not np.isfinite([gripper_weight, kl_weight]).all() or min(gripper_weight, kl_weight) <= 0:
        raise ValueError("Loss weights must be positive and finite")

    arm_loss = F.l1_loss(arm[mask], batch["arm_targets"][mask])
    gripper_loss = F.cross_entropy(gripper[mask], batch["gripper_intent"][mask])
    kl = arm.new_zeros(())

    if posterior is not None:
        mu, logvar = posterior
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()

    total = arm_loss + gripper_weight * gripper_loss + kl_weight * kl

    return total, arm_loss, gripper_loss, kl


class PolicyRunner:
    """Execute a chunk prefix at the recorded control rate, then replan.

    The environment still checks every action. Call reset() between episodes;
    queued actions must never carry into another initial condition.
    """

    def __init__(self, checkpoint, device="cpu"):
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)

        if payload.get("schema_version") not in (4, 5, 6, 7, 8, 9, 10) or payload.get("architecture") != "structured_act_temporal_v2":
            raise ValueError("Expected a temporal ACT checkpoint (schema 4); retrain older checkpoints")

        if payload.get("action_type") != ACTION_TYPE:
            raise ValueError("Checkpoint has a different action interface")

        if payload.get("intent_classes") != list(INTENTS):
            raise ValueError("Checkpoint gripper class order is incompatible")

        self.control_scope = payload.get("control_scope", "transfer")
        self.statistics = payload["statistics"]
        self.control_dt_s = payload["control_dt_s"]
        self.controller = payload["gripper_controller"]
        self.sample_stride = payload["sample_stride"]

        if type(self.sample_stride) is not int or self.sample_stride < 1:
            raise ValueError("Sample stride must be a positive integer")

        schema = payload["schema_version"]
        encoding = self.statistics.get("encoding")
        timed = self.statistics.get("intent_timing") is not None

        if encoding not in (ENCODING, "structured_989_v1"):
            raise ValueError("Unsupported observation encoding")

        wrist_history = history_feature_size(self.statistics) > 15

        tilt = self.statistics.get("wrist_tilt") is not None
        progress = self.statistics.get("handoff_progress") is not None

        if ((self.statistics.get("local_placement") is not None) != (schema == 10)
                or progress != (schema >= 9)
                or tilt != (schema >= 8)
                or wrist_history != (schema >= 7)
                or (schema < 7 and timed != (schema == 6))
                or (schema < 6 and (encoding == ENCODING) != (schema == 5))):
            raise ValueError("Checkpoint schema and observation contract disagree")

        if progress and (self.control_scope != "place" or not payload.get("release_handoff")):
            raise ValueError("Handoff progress requires a placement release-handoff checkpoint")

        for name, size in (("state", 6), ("action", 5)):
            for field in ("mean", "std"):
                array = np.asarray(self.statistics[name][field], dtype=float)

                if array.shape != (size,) or not np.isfinite(array).all():
                    raise ValueError("Invalid saved normalization")

                if field == "std" and np.any(array <= 0):
                    raise ValueError("Normalization scales must be positive")

        if not np.isfinite(self.control_dt_s) or self.control_dt_s <= 0:
            raise ValueError("Invalid checkpoint control period")

        self.device = resolve_device(device)
        self.model = ACTPolicy(**payload["model_config"]).to(self.device)
        if self.model.observation_size != observation_size(self.statistics):
            raise ValueError("Checkpoint schema and input size disagree")
        if self.model.history_features != history_feature_size(self.statistics):
            raise ValueError("Checkpoint history dimensions and contract disagree")

        self.n_action_steps = payload["n_action_steps"]

        if type(self.n_action_steps) is not int or not 1 <= self.n_action_steps <= self.model.horizon:
            raise ValueError("Chunk execution length must be between one and the horizon")
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.reset()

    def reset(self):
        """Discard commands and history at the start of each rollout."""

        self.pending = deque()
        self.history = deque(maxlen=self.model.history_size)
        self.tick = 0
        self.intent_started_tick = 0
        self.active_action = None
        self.history_action = None
        self.masked_hold_commands = 0
        self.placement_start_tick = None
        self.placement_start_joints = None

    def begin_placement(self, observation):
        """Latch measured handoff joints without resetting history or intent time.

        The staged supervisor calls this once, after nominal planner lowering.
        A progress-aware policy refuses prediction until this explicit handoff.
        """

        joints = np.asarray(observation["state"][:5], dtype=float)

        if (self.control_scope != "place" or self.placement_start_tick is not None
                or self.tick % self.sample_stride
                or joints.shape != (5,) or not np.isfinite(joints).all()):
            raise ValueError("Placement needs one finite measured handoff on a command boundary")

        self.placement_start_tick = self.tick
        self.placement_start_joints = joints.copy()
        self.pending.clear()

    def check_environment(self, coordinate_system, dt_s, controller):
        """Refuse a different robot, control rate or lower-level grip controller."""

        if self.statistics["coordinate_system"][-1] != coordinate_system:
            raise ValueError("Policy and environment use different robot models")

        # Training stores offsets as float32; use the same timing tolerance as
        # control_contract rather than rejecting 0.1 versus 0.10000000149 s.
        if not np.isclose(self.control_dt_s / self.sample_stride, dt_s, atol=1e-7, rtol=0):
            raise ValueError("Policy and environment control periods differ")

        from manipulation.gripper import controller_contract

        expected = controller_contract(controller) if self.controller.get("task_specific_positions") else controller

        if self.controller != expected:
            raise ValueError("Policy and environment gripper controllers differ")

    @torch.inference_mode()
    def __call__(self, observation):
        """Update history at policy ticks; hold commands between physics ticks."""

        if self.statistics.get("handoff_progress") is not None and self.placement_start_tick is None:
            raise ValueError("Progress-aware ACT needs an explicit placement handoff")

        # A supervisor may veto this tick's opening before it reaches the robot.
        self.before_intent = self.active_action["gripper_intent"] if self.active_action else None
        self.before_intent_started_tick = self.intent_started_tick

        if self.tick % self.sample_stride == 0:
            if self.model.history_size:
                self.history.append(encode_history_step(
                    observation["state"], self.history_action, self.statistics, observation,
                ))

            if not self.pending:
                # Timer uses commands already issued, including held physics ticks.
                # Ignore any external timer: replay and hardware share this clock.
                elapsed = (self.tick - self.intent_started_tick) * self.control_dt_s / self.sample_stride
                timed_observation = dict(observation, intent_elapsed_s=elapsed)

                if self.statistics.get("handoff_progress") is not None:
                    # Own this clock and anchor; ignore externally supplied progress.
                    elapsed = (self.tick - self.placement_start_tick) * self.control_dt_s / self.sample_stride
                    timed_observation.update(placement_elapsed_s=elapsed,
                                             placement_start_joints=self.placement_start_joints)

                features = encode_observation(timed_observation, self.statistics)
                inputs = torch.from_numpy(features).unsqueeze(0).to(self.device)
                context = {}

                if self.model.history_size:
                    values, valid = pack_history(self.history, self.model.history_size, self.model.history_features)
                    context = {
                        "history": torch.from_numpy(values).unsqueeze(0).to(self.device),
                        "history_valid": torch.from_numpy(valid).unsqueeze(0).to(self.device),
                    }

                arm, logits, _ = self.model(inputs, **context)

                if not torch.isfinite(arm).all() or not torch.isfinite(logits).all():
                    raise ValueError("Policy returned non-finite predictions")

                arm = arm[0, :self.n_action_steps].cpu().numpy()
                arm = arm * self.statistics["action"]["std"] + self.statistics["action"]["mean"]
                scores = logits[0, :self.n_action_steps].cpu().numpy()

                for targets, intent_scores in zip(arm, scores):
                    self.pending.append((targets.tolist(), intent_scores))

            targets, scores = self.pending.popleft()
            previous = self.active_action["gripper_intent"] if self.active_action else None

            # Hold maintains a previously commanded grasp; it cannot initiate one.
            # Select the model's best legal intent at execution time, including
            # across chunk boundaries. The controller's independent guard stays.
            if previous not in ("close", "hold"):
                self.masked_hold_commands += int(scores.argmax() == INTENTS.index("hold"))
                scores = scores.copy()
                scores[INTENTS.index("hold")] = -np.inf

            intent = INTENTS[int(scores.argmax())]

            if intent != previous:
                self.intent_started_tick = self.tick

            self.active_action = {
                "arm_targets": targets,
                "gripper_intent": intent,
            }

        if self.tick % self.sample_stride == 0:
            self.history_action = self.active_action

        self.tick += 1

        return {
            "arm_targets": list(self.active_action["arm_targets"]),
            "gripper_intent": self.active_action["gripper_intent"],
        }


    def observe_action(self, observation, action):
        """Track a planner/other actor command without predicting or resetting time.

        Call exactly once per physics tick when this actor does not own control.
        Discard queued predictions: they belong to a previous local stage.
        History stores commands on the same sampling grid as the training loader.
        """
        targets = np.asarray(action["arm_targets"], dtype=float)
        intent = action["gripper_intent"]

        if targets.shape != (5,) or not np.isfinite(targets).all() or intent not in INTENTS:
            raise ValueError("Invalid external action")

        self.pending.clear()

        if self.tick % self.sample_stride == 0 and self.model.history_size:
            self.history.append(encode_history_step(
                observation["state"], self.history_action, self.statistics, observation,
            ))

        previous = self.active_action["gripper_intent"] if self.active_action else None

        if intent != previous:
            self.intent_started_tick = self.tick

        self.active_action = dict(arm_targets=targets.tolist(), gripper_intent=intent)

        if self.tick % self.sample_stride == 0:
            self.history_action = self.active_action

        self.tick += 1


    def record_applied_action(self, action):
        """Replace a just-issued arm target with its bounded residual correction."""
        targets = np.asarray(action["arm_targets"], dtype=float)
        if (not self.tick or self.active_action is None or targets.shape != (5,)
                or not np.isfinite(targets).all()
                or action["gripper_intent"] != self.active_action["gripper_intent"]):
            raise ValueError("A residual may only replace the last arm target")

        self.active_action = dict(arm_targets=targets.tolist(), gripper_intent=action["gripper_intent"])
        if (self.tick - 1) % self.sample_stride == 0:
            self.history_action = self.active_action

    def apply_grasp_intent(self, intent):
        """Record a supervised grasp command without advancing the policy clock."""
        if (self.control_scope != "grasp" or not self.tick or self.active_action is None
                or intent not in ("close", "hold")):
            raise ValueError("Expected a just-issued local grasp command")
        self.active_action = dict(self.active_action, gripper_intent=intent)
        self.intent_started_tick = (self.before_intent_started_tick if self.before_intent == intent
                                    else self.tick - 1)
        self.pending.clear()
        self.record_applied_action(self.active_action)

    def defer_release(self, arm_targets):
        """Replace a just-proposed opening with hold without advancing the clock.

        Only the supervisor's release wait uses this. Restore the intent timer
        because the proposed open never executed; discard its queued chunk.
        """
        if (self.active_action is None or self.active_action["gripper_intent"] != "open"
                or self.before_intent not in ("close", "hold")):
            raise ValueError("Only a held grasp's pending release can be deferred")

        targets = np.asarray(arm_targets, dtype=float)
        if targets.shape != (5,) or not np.isfinite(targets).all():
            raise ValueError("Release deferral requires five finite arm targets")

        self.active_action = dict(arm_targets=targets.tolist(), gripper_intent="hold")
        self.intent_started_tick = (self.before_intent_started_tick if self.before_intent == "hold"
                                    else self.tick - 1)
        self.pending.clear()
        self.record_applied_action(self.active_action)
