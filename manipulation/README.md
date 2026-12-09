# Manipulation controller and ACT policies

The game calls [`move_trial`](controller/pick_and_place.py) with the piece, occupied squares and requested transfer. The [planner](controller/supervised_transfer_plan.py) checks observation, approach, lift, carry, lowering and withdrawal against the registered board and encoder limits. The [phase executor](controller/supervised_transfer.py) checks feedback between motor commands. [Game entry point and bench prerequisites](../gameplay/README.md)

## What ACT controls

| Piece and mode | Pickup | Placement and release |
| --- | --- | --- |
| Rank-8-facing knight | December 4 pickup policy, taught contact geometry and measured jaw feedback | The default placement policy and its paired height-aware head evaluate release as the controller lowers the knight. |
| Rook in supervised ACT mode | Piece-specific policy requests jaw taps. The operator confirms the lift. | The operator confirms support and the R16 placement policy must authorize opening. |
| Queen in supervised ACT mode | Piece-specific jaw policy | The default placement policy logs a prediction. The operator decides when to open. |
| Bishop, king and pawn in supervised ACT mode | Piece-specific jaw policies, including the bishop jaw-only export | The operator confirms support and authorizes opening. |

The five non-knight policies are selected by `supervised_piece_act` in the reviewed session. The controller also supports supervised transfers from measured piece profiles. See the [knight policy and release head](controller/e4_act.py), [five-piece policy selection and release checks](controller/piece_act.py), the [six-piece trial results](../bench_sessions/03_six_piece_transfers/README.md) and the [physical knight demonstration](../bench_sessions/01_reference_and_demo/README.md#two-captures-on-the-bench).

## Obtain and check the policies offline

Download `soarm101-act-policies-v1.zip` and `SHA256SUMS.txt` from the [ACT release](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/act-policies-v1). Run `sha256sum -c SHA256SUMS.txt` in the download directory. Extract the ZIP into the root of a fresh checkout of `act-policies-v1` to restore the controller's expected relative paths. From that checkout, run `python act-release/check.py` in a Python 3.12 environment with CPU-enabled PyTorch. The checker verifies the hashes and exercises all eight exports with synthetic input. Its model card and manifest come with the archive.

For the physical workflow, use the [local operator guide](../gameplay/README.md#start-a-commissioned-bench-session). To work on learning or evaluation, start with the [offline workflow](#run-the-offline-workflow) and [evaluation splits](#split-and-evaluation-rules). The dated experiments below use the original bench's local recordings and generated run directories.

## Extend a piece profile or controller phase

For a different physical rook, start with [the rook profile](configs/rook_pick_place.json) and [the loader](piece_profiles.py). The five non-knight profiles use the same schema. Record supervised round trips, keep the source and trial identifiers, and derive pickup height, local offset, pitch, jaw openings and pre-open height from reviewed pickup and release markers. Board distances are in millimetres, angles in degrees and jaw windows in raw encoder ticks. The knight has separate [pickup](configs/knight_pickup.json) and [placement](configs/knight_place.json) contracts and a rank-8-facing ACT path. A six-joint command in model radians would violate the arm interface.

Trace a change through `move_trial` in [pick_and_place.py](controller/pick_and_place.py), the registered candidate in [supervised_transfer_plan.py](controller/supervised_transfer_plan.py), and the phase consumer in [supervised_transfer.py](controller/supervised_transfer.py). Change a phase's goal calculation in the planner, preserve its request and response fields, and exercise both replay and the caller that polls feedback while planning. The serial owner handles actuation and stop/recovery. The older imports in `robot_calibration/collection` are used by archived commands.

In the [offline environment](../robot_calibration/README.md#offline-tests), run

```sh
python -m unittest manipulation.controller.tests.test_piece_profiles manipulation.controller.tests.test_square_transfer -v
```

These check piece routing, neighbors and the startup boundary. With the reviewed recordings present, the profile tests recompute the saved measurements from the 20 recorded legs. A changed profile needs a fresh registered screen and independent supervised validation on the intended rig.

For learning work, follow `collect_demos.py` or `collect_replays.py` → `episodes.py` → `dataset.py` → `train.py` / `act_policy.py` → `rollout.py`. The index records eligible samples and source groups. The independent [episode checker](../simulation/evaluation/check_episode.py) reads hashed simulator evidence when available. Start with [offline workflow](#run-the-offline-workflow), [ACT model and execution](#model-and-execution) and [split and evaluation rules](#split-and-evaluation-rules). Dated experiments below reference local archives. Rebuild the [measured folding board](../assets/chess/board/README.md) from its dimensions with Blender 4.5.15. Some contact experiments also consume a separate authoring scene, generated collision meshes and a recorded bench registration.

## Offline provisional real-arm calibration

The optional local fixed-tip correction is saved in
`runs/robot-calibration/local-correction-20261119/correction.json`.
It fits a camera-XY translation on placement poses 1/2, holding camera depth
correction at zero, then checks pose 3 without refitting. Use
`corrected_fixed_tip_camera(nominal_tip_camera_m, correction)` for a corrected
estimate or `compensate_fixed_tip_target(desired_tip_base_m, camera_from_base,
correction)` for the corresponding offline nominal IK target. The latter
subtracts the bias after rotating it into the base frame; it is not a motor
command. Select the correction explicitly and respect its recorded local pose,
opening, fingertip and camera scope. It does not replace the global tool frame,
joint offsets, grasp-centre geometry or physical validation. The caller must
establish current scene geometry, applicability and a reviewed motion path.

`calibration.py` consumes the explicit calibration delivery without connecting
to hardware or modifying the frozen simulator. Run the saved-evidence check:

```bash
.venv-control/bin/python -m manipulation.calibration \
  --delivery runs/robot-calibration/calibration-delivery-20261119 \
  --capture runs/robot-calibration/minimum-pickup-20261118/opposing-dot-wide-holdout-01/capture.json \
  --output runs/robot-calibration/offline-integration-20261119/conversion-check.json
```

Choose a new output filename for a repeat; existing reports are not overwritten.
`arm_to_model()` / `arm_from_model()` apply the profile's signs, scales and zero
offsets in the five-arm-joint order. The normalized gripper remains separate:
no measured normalized-to-model-angle mapping exists, so these values must not
be passed as a complete six-radian state to `observation_from_confirmation()`.
`jaw_gap_m()` accepts only the measured 5/10 mm depths and interpolation domain.

`context_from_session()` uses the existing task-context builder after checking
the camera/base/board chains and the corner-to-a1-centre shift. The delivery's
uniform rectangular pitch is explicit; unresolved seam geometry is not silently
replaced with the simulator's seam convention. The session describes a historical
capture, not the current scene or the separately converted encoder capture.
Never reuse it for a moved base, board or camera. The report contains all 64
nominal square centres, input hashes and conversion checks. These are software
consistency checks, not physical accuracy, collision clearance or motion approval.

The next physical check is bounded: three independently observed fixed-tip
placements, spread over the board, with unchanged calibration values and fresh
scene estimates. First establish a sharp, identifiable tip and a millimetre
reference in its measurement plane; do not collect more ambiguous dot poses.
Record measured XYZ error and observation uncertainty for each placement, and
stop after those three or at the first unmeasurable observation. A 2D image alone
does not validate Z. This checks fixed-tip placement only; the provisional grasp
midpoint still needs checks at its specified opening and height. No powered path
or target is authorized by this offline procedure.

## Simulation training and rollout

The offline learning pipeline imports real recording segments, records simulated
experts, trains structured ACT policies and scores transfers in PyBullet. Bounded
residual PPO is available after ACT validation. The physical controller uses the
separate [contact policies described above](#what-act-controls).

Run the following simulation commands from the repository root. They write generated data under `runs/`.

## Staged planner + local ACT

The staged simulation controller assigns **approach, carry and retreat to the
existing collision-checked planner**, and **grasping and placement to two local
ACT policies**. Once the place policy requests release, the supervisor holds the
measured arm pose and finishes opening and settling before planner retreat.
`staged.py` runs this in one continuous physics world. A handoff
does not reset the arm, move a piece, or imply success. Full physical scoring
still checks lift, release support, settlement, collisions, neighbours and home.
The full-transfer ACT commands below remain comparison baselines.

### Target workflow for a physical knight transfer

1. The planner brings the open gripper above the source square. Grasp ACT lowers to the pickup height. It uses both views and measured joint angles, with the wrist view showing the gap from the fixed pad to the knight. Short shoulder-pan and wrist-roll corrections bring the fixed pad close. Refresh observations between corrections and discard queued actions when contact or a stage change occurs.
2. At the intended fixed-pad alignment, close the moving pad. Measure jaw travel from the open position and compare the settled encoder readings after two distinct close taps. A repeat after actual closure is the cue to try a small test lift.
3. During the test lift, compare the knight with both the pads and the local board pattern in the wrist view. A retained knight stays with the pads as the board moves in the image. A missed knight follows the board relative to the pads. For a confirmed miss, the intended recovery is to return to the supported pickup pose, reopen, reacquire alignment, reclose and repeat the test lift. An occluded or ambiguous observation calls for inspection. The current physical e4 routine pauses for operator confirmation at this point.
4. After verified retention, the planner lifts vertically over the source square and carries to the destination. Plan with the 3-D pose of the held piece, gripper and neighbouring pieces. The requested clearance is at least 3 mm between the lowest part of the carried assembly and the top of the tallest intervening piece before crossing it. Account for pose uncertainty and check the swept path.
5. Place ACT lowers while keeping the knight centered over the destination. Use the board-relative pose, the calibrated support height and visible placement cues to decide when the knight can stand on the board. Two identical joint angles alone are inconclusive because tracking deadband, obstruction and support can all produce a plateau.
6. Place ACT requests release. The supervisor holds the pose and opens only far enough for the moving pad to clear the knight, using wrist-view clearance on the moving-finger side. The planner retreats after the knight is supported and the jaws are clear.

The e4 run `e4-pickup-1795323997667941342` provides an operator-confirmed positive pickup with both views and encoder feedback. The 3 mm carry target above remains a design requirement.

**Next real-arm test: placement ACT at f4.** The e4–f4 route has been run
multiple times. In `runs/robot-calibration/e4-f4-act-1795448769984068653`,
the pickup and carry reached f4, and the operator reported the knight was
set down flat before recovery. All seven placement decisions were `hold`.
The controller stopped at the reviewed shoulder-lift limit, and the trace
contains no release request.

Replay the saved f4 frames and encoder states through the placement checkpoint
first. Compare the support and release sequence with a recorded manual f4
placement. Then isolate the placement stage at the reviewed f4 handoff with a
knight already held. Success requires a release request after the knight is
supported, observed jaw clearance, and an upright, settled knight after retreat.
Keep the existing motion guards during the retest.

Build two indexes from verified demonstrations that retain their expert `phase`
labels. Use the same game-level splits and command stride for both:

```bash
for stage in grasp place; do
  .venv-control/bin/python -m manipulation.dataset index \
    --episodes runs/manipulation/my-dataset \
    --goals runs/manipulation/my-dataset/goals.json \
    --splits runs/manipulation/my-dataset/splits.json \
    --control-scope "$stage" --horizon 8 --sample-stride 8 --max-gap-s 0.01 \
    --output "runs/manipulation/my-dataset/$stage.json"

  .venv-control/bin/python -m manipulation.train \
    --episodes runs/manipulation/my-dataset \
    --index "runs/manipulation/my-dataset/$stage.json" \
    --robot-urdf runs/manipulation/sim-workspace-20261116/calibration/manipulation_20261109_v1/assets/robot_windows.urdf \
    --output "runs/manipulation/local-$stage" --epochs 100 \
    --intent-timing --wrist-history --save-snapshots
done

# Use paths from ONE recorded case; the episode supplies its initial state and
# gripper settings, not an expert action trajectory for the controller to replay.
.venv-control/bin/python -m manipulation.staged \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query path/to/case/query.json --plan path/to/case/selected_plan.json \
  --episode path/to/case/episode_000.json \
  --grasp runs/manipulation/local-grasp/best.pt \
  --place runs/manipulation/local-place/best.pt \
  --output runs/manipulation/my-staged-trial
```

`grasp` targets cover source/contact entry, closure and initial hold; `place`
targets in new indexes cover lowering/support through the **first release
command**. Opening and settlement afterward belong to the supervisor. Action chunks stop at
these boundaries. Planner rows stay available as **causal history**, and group
splits are unchanged. Phase labels select targets; they are not ACT inputs.
Existing place checkpoints remain compatible: inference stops using their
predictions after the first release request, so they cannot close again while
waiting for retreat. The supervisor's commands remain in both actors' histories.
New place indexes/checkpoints record `release_handoff: true`. Older indexes
without this field retain their original opening/settling targets for reproducible
comparisons; rebuild the place index to train for the current stage ownership.
New `collect_replays` outputs preserve the expert phases. Older replay files
without phases must be regenerated or recovered from hash-verified source
commands; do not guess phases from elapsed time.

Both policies track every actually issued command through
`PolicyRunner.observe_action()`. Their history and gripper-intent clock remain
continuous across handoffs; inactive queued predictions are discarded.
Checkpoints record `control_scope`, so a grasp/place model cannot accidentally
be run by the full-transfer rollout command. `best.pt` still means prediction
loss, not autonomous transfer success.

`configs/staged.json` controls the stage timeout, measured joint-arrival
threshold/dwell, hold/settle durations, opening tolerance, maximum local joint
movement and wrist-position adjustment bound. Units are seconds, radians and
metres. Handoffs require fresh confident wrist feedback; missing feedback or
failed planning stops the trial. After a grasp, the planner fits the wrist
position within 3 mm to measured closed-jaw geometry. This explicitly assumes
bilateral contact; it is **not proof that the grasp worked**. Carry and retreat
use the wrist estimate's full orientation, including roll and pitch.
The fit changes only the planning estimate. It cannot teleport the physical piece
or relax contact checks. Missing or stale full orientation prevents a handoff;
the planner does not silently replace it with an upright piece.
The same bounded fit rejects estimates penetrating the known board geometry;
two jaw contacts alone do not constrain all three position coordinates.
Before retreat, the same 3 mm bound permits a translation that removes estimated
board/jaw penetration. This released-piece fit does **not** impose jaw contact or
move an already-clear estimate. Both fits retain the observed orientation and
are logged; neither establishes actual collision clearance.

The release stage waits for both a measured-open dwell and the configured full
jaw opening travel divided by opening speed, followed by `release_settle_s`.
This conservative minimum uses the episode's gripper settings, not simulator
contact forces. Missing wrist feedback postpones retreat while the arm stays
fixed and the jaws stay open; the stage timeout still stops the trial. It cannot
repair an early release chosen by ACT or guarantee physical support.

### Optional planner lowering before final ACT correction

Add these options to the staged simulation command to execute the planner's
checked nominal descent before handing placement to ACT:

```text
--planner-lowering --place-correction-limit-deg 2
```

This remains opt-in: initial complete-transfer comparisons, including fine-tuning
on post-lowering corrections, did not outperform the existing controller. The same
checked carry route now includes its `lower` nodes. The gripper stays in `hold`;
the planner never executes an opening command. Both actors continue to observe
all issued commands and keep their history and intent clocks. `ownership.json`
identifies the planner's lowering ticks as `lower`. Internally they remain part
of the carry stage, with its existing timeout and measured-arrival dwell.

After lowering, fresh full wrist feedback permits the placement handoff. ACT
handles final corrections and requests release; the supervisor still completes
opening and settling. The default correction bound is two degrees **per joint**
from the measured placement handoff. Exceeding it stops the trial without issuing
that command. It does not tighten grasp control or guarantee Cartesian clearance.
`--place-correction-limit-deg` must be positive and no larger than the general
`max_local_joint_delta_rad` bound, after converting units.

The frozen planner targets a small estimated board gap (about 2 mm); arrival is
not evidence of physical support. Final correction still needs evaluation and
demonstrations matching this new handoff. This mode does not consume simulated
support forces or piece truth to choose actions and does not enable hardware.

#### Training with explicit placement progress

`--handoff-progress` is an experimental training option for the post-lowering
placement actor. Use it with `--wrist-history --wrist-tilt` and a placement-only
release-handoff index. It appends six current inputs: elapsed time since the
planner handed over, and five measured joint displacements from that handoff.
Time uses a one-second scale and a 60-second cap; displacement uses a two-degree
scale. Displacement is not clipped. These are features, not new motion limits
or evidence that the piece is supported.

Training requires recorded post-lowering handoffs: an episode marked
`simulated_expert_takeover`, with `provenance.planner_lowering: true` and
`provenance.takeover.takeover_step`. That step must be on the command grid and
precede each target in the same uninterrupted history. The starting joints come
from the measured state at that step. Old full-descent or release-interception
demonstrations cannot be mixed into these targets by guessing a handoff.

At runtime, use `--planner-lowering`. The staged supervisor calls
`PolicyRunner.begin_placement()` exactly once at measured arrival. The runner
owns the progress clock and ignores externally supplied progress values;
prediction without a handoff fails. Existing command history and gripper-intent
timing remain intact. Reset clears the anchor between episodes.

Progress checkpoints use schema 9. Older checkpoints remain usable unchanged.
Fine-tuning can append six zero-initialized context columns to the existing
combined encoder, initially preserving its predictions. The separate wrist-token
experiment is not supported with this option. Evaluate complete transfers before
promoting a progress checkpoint; a new input is not automatically an improvement.

#### Compact local placement experiment

Add `--local-placement` when training with `--handoff-progress` to remove the
832 board-occupancy and 128 source/destination-ID inputs. Metric board/task
geometry, measured joints, wrist feedback, tilt, timing and causal history remain.
Six piece-kind indicators replace the discarded identities; colour is omitted.
With intent timing, the current observation has 58 values instead of 1,012.
The planner and physical checks still receive the full board context.

These optional checkpoints use schema 10 and the same placement handoff at
runtime. Migration retains weights for metric/wrist features and initializes
piece-kind weights to zero. Removing identity columns changes predictions:
fine-tuning and complete-transfer evaluation are required before use. Existing
checkpoints and defaults are unchanged. A one-piece pilot can shorten debugging,
but must use separate training/evaluation arrangements and cannot establish
performance on other pieces. This option is experimental, not a promoted policy.

### Experimental wrist averaging before retreat

Add `--fuse-retreat-wrist` to the staged simulation command to hold the arm after
opening and settling, then average two distinct wrist poses for retreat planning.
`retreat_feedback.py` requires both captures after the stationary window began,
both at most 250 ms old, and the existing confidence/full-orientation checks.
The two estimates must agree within 6 mm and 10 degrees. Translation is averaged
in robot coordinates; quaternion averaging handles equivalent opposite signs.

Movement above 0.5 degrees in any measured joint, including the gripper, restarts
collection. Failure to obtain consistent frames within two seconds stops the
attempt. Camera agreement does not establish physical support or eliminate bias.
These are experimental bounds, not measured camera accuracy guarantees.

ACT continues observing the original feedback and actual held commands. Only
the retreat planner gets the averaged pose, with the same 3 mm adjustment bound
and unchanged collision checks. `retreat-wrist-fusion.json` saves source frames,
capture times, accepted estimates and rejection reasons. The option is disabled
by default; compare complete transfers before adopting it.

With fusion enabled, `--reacquire-retreat-wrist` optionally retries an
`empty_return_no_plan` failure with at most two additional, disjoint two-frame
pairs. The arm holds its measured pose with the gripper open. Each new pair must
be captured after the preceding failure and pass the same observation gates;
the original two-second collection deadline is never restarted. Every attempt
uses the unchanged pose-fit and route clearance checks. Other planning errors
stop immediately. Failed attempts and their frames are retained in the fusion
audit's `retries` field. This option is also disabled by default and requires
complete-transfer evaluation; a feasible route alone is not a physical success.

### Optional camera-based release check

To test a bounded wait before opening, add this option to the staged command:

```text
--release-readiness manipulation/configs/release_readiness.json
```

The default remains disabled. When enabled, ACT's first open request starts a
supervisor-owned stationary hold at the measured arm pose. ACT stops predicting;
both actors continue to observe the commands actually issued. The veto discards
the pending action chunk and restores the intent timer because opening never
executed. `ownership.json` marks these ticks as `release_wait`.

`release_readiness.py` checks only public wrist estimates. The initial bounds
require XY error at most 3 mm, absolute bottom-origin height error at most 2 mm,
tilt at most 10 degrees, confidence at least 0.8 and measurement age at most
0.2 seconds. Three distinct captures after the hold began must span at least
0.2 seconds, with no gap longer than 0.2 seconds and at most 4 mm positional
spread. Repeated camera frames cannot accumulate dwell. Invalid, stale or
out-of-bounds estimates clear the accumulated observations.

Permission starts the existing opening/settling stage. Otherwise the supervisor
keeps holding and stops with `release_readiness_timeout` after three seconds
(checked on a command boundary). It does not resume the rejected chunk, lower
the arm, recenter the piece, or count a timeout as success. The existing stage
timeout and joint bounds still apply. The config file makes these experimental
bounds explicit; they are not calibrated camera guarantees.

`release-readiness.json` in each enabled rollout records the estimates, reasons
and decisions. Physical contact evidence remains exclusively in independent
scoring. A stable noisy pose near the board can still be unsupported; this check
is **not a contact detector**. Compare complete transfers, premature openings,
timeouts and lost baseline successes before adopting it.

The staged command defaults to `configs/wrist_feedback_full_pose.json`. Its
`tilt_std_deg` adds independent roll/pitch noise (initial assumption: 1 degree)
alongside the existing 3-degree yaw noise. These are unvalidated sensor assumptions.
The legacy `wrist_feedback.json` remains position/yaw-only for earlier experiments.
ACT receives 12 wrist features by default. The optional `--wrist-tilt` contract
also exposes the piece up axis and its validity to ACT; the planner keeps the
full quaternion.

Each trial saves `manifest.json`, `report.json`, `physical.json.gz`, commands,
wrist feedback, `handoffs.json`, per-tick `ownership.json`, planning audits and
`pose-estimates.json`. The physical log records the supervisor's placement
phase as lowering, just as expert recordings do; the checker itself is unchanged.
The planner rechecks the separated approach from measured starting joints and
replans carry/retreat from measured joints and estimated piece position/orientation.
Neighbour poses remain the initial layout: unexpected neighbour movement is
caught by physical evaluation, not by a live scene estimator.

This remains an **offline development controller**. The wrist sensor is a noisy
geometry proxy, not an image estimator. A hold command does not establish contact,
and an open-gripper dwell does not establish board support. Only the independent
physical report establishes simulated success. Local residual RL is a later
adapter; the existing full-transfer residual runner refuses these local policies.
The real wrist estimator, calibrated hardware execution and independent staged
validation remain required before hardware use or a residual-learning gate.

## Run the offline workflow

Use this sequence after preparing the portable simulation workspace and measured
board snapshot described below. Every output directory must be new. Existing
experiments are never overwritten; failures remain in the attempted-case count.

```bash
# 1. Freeze legal games, requested transfers and game-level splits.
.venv-control/bin/python -m manipulation.create_cases \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --template runs/manipulation/calibrated-board-20261118/session.json \
  --output runs/manipulation/my-cases \
  --train 12 --validation 4 --test 4 --seed 85001

# 2. Collect experts, retaining every failure. Test games stay reserved.
.venv-control/bin/python -m manipulation.experiment collect \
  --cases runs/manipulation/my-cases/cases.json \
  --output runs/manipulation/my-experts --workers 2

# 3. Rescore physical evidence; merge only successful train/validation episodes.
.venv-control/bin/python -m manipulation.experiment assemble \
  --batch runs/manipulation/my-experts \
  --output runs/manipulation/my-dataset --horizon 24

# 4. Train ACT and keep snapshots for autonomous validation.
.venv-control/bin/python -m manipulation.train \
  --episodes runs/manipulation/my-dataset \
  --index runs/manipulation/my-dataset/index.json \
  --robot-urdf runs/manipulation/sim-workspace-20261116/calibration/manipulation_20261109_v1/assets/robot_windows.urdf \
  --output runs/manipulation/my-act --epochs 100 --save-snapshots

# 5. Compare saved checkpoints through complete autonomous validation transfers.
.venv-control/bin/python -m manipulation.experiment select \
  --batch runs/manipulation/my-experts \
  --checkpoints runs/manipulation/my-act/snapshots/epoch_0010.pt \
                runs/manipulation/my-act/snapshots/epoch_0050.pt \
                runs/manipulation/my-act/snapshots/epoch_0100.pt \
  --output runs/manipulation/my-act-selection \
  --wrist-feedback manipulation/configs/wrist_feedback.json
```

`create_cases.py` plays capture-biased random **legal** games from the standard
starting position. Each case comes from a distinct seeded game; the complete
move history is saved and replay-checked. It selects one quiet transfer, not
captures, promotion or castling. Use `--pieces`, `--squares` and `--max-pieces`
to restrict the task. Default squares are d2–g5, with 4–12 pieces and transfers
of at most two squares. These restrictions define the development distribution;
they do not prove reachability. The available frozen expert templates cover
queen, rook, bishop, knight and king; a requested pawn fails explicitly until a
pawn grasp template is supplied with `--grasp-session path/to/session.json`.
That explicit override supplies catalogs/IK seeds without editing the frozen
runtime. Do not silently substitute another piece's grasp.

The `cases.json` file fixes the split **before** any planner result is known.
Collection uses fresh subprocesses, bounded run times and a copied approach
configuration. `results.json` retains every attempted case. `assembly.json`
reports actual usable games/windows and whether both train and validation exist.
No successful validation recordings means training is diagnostic only. Once a
validation failure is used to tune code or data, treat that game as development
and create new validation games; never relabel it as unseen afterward.

`--save-snapshots` saves epoch 0, epoch 1, every evaluated tenth epoch, and the
final epoch under `snapshots/`. It is optional; `best.pt` still means lowest
teacher-forced prediction loss, while `last.pt` means the final training epoch.
Those names do not establish autonomous manipulation performance.

`experiment select` evaluates each supplied checkpoint on **validation only**,
rescores its raw physical evidence, and rejects changed initial conditions,
runtime code, physics, camera configuration or success criteria between candidates. Ranking
uses complete transfers first, then fewer prohibited contacts and fewer
inconclusive runs. Every missing case stays in the denominator. It writes
`selection.json` and per-candidate traces without replacing any checkpoint.
If every candidate scores zero complete transfers, `selected_checkpoint` is
null. A selected candidate is for further development; the independent residual
training and hardware readiness gates still apply. Use `experiment evaluate`
for a single checkpoint or a separately reserved final test.

Evaluation counts every selected case. A case without a recorded initialization
is reported as `unevaluable`, rather than disappearing from the denominator.
It exports commands, raw physical evidence, criteria and source/checkpoint hashes.
Checkpoint group provenance includes parent training runs, and batch evaluation
rejects overlap with training (or checkpoint selection for test evaluation).
For final testing, explicitly collect the reserved split into a **different**
batch with `collect --splits test`, then use `evaluate --split test`. Test
collections are excluded from `assemble`.

At 240 Hz, a 24-command chunk spans only 0.1 seconds. To test a slower policy rate,
use `collect_replays --command-stride 8` on each successful source, then independently
check its physical outcome before merging it. Build that index with
`dataset index --sample-stride 8 --horizon 24` (see the replay section below).
This records new states under commands held for 8 ticks; merely dropping rows
from an original recording is not equivalent. At 30 Hz the same chunk spans
0.8 seconds. Gripper transitions and sample timing remain checked.

### Improving ACT while calibration is unfinished

Offline training and policy evaluation can continue against the frozen simulation
model. Final physical calibration is needed to assess transfer to hardware; it
is **not a prerequisite** for improving simulation success. Keep the same board,
robot, scoring criteria and validation cases when comparing experiments.

`train --transition-weight 5` optionally samples startup and chunks whose **first
command** switches gripper intent five times as often as other chunks. The default
`1` retains uniform training. Nonuniform sampling requires causal history.
`sampling_weights` uses training labels only; it adds no phase or future-action
information to policy inputs. Validation remains unweighted. Metrics now include
`intent_switch_accuracy` and its event count, because a high average gripper
accuracy can conceal failures to initiate closing or release. An exact switch
score alone is still not a physical success measure.

`--recovery-weight 20 --recovery-seconds 1` optionally emphasizes the first
second of each **verified successful expert takeover or post-disturbance recovery**.
Recorded disturbance commands remain excluded from targets and normalization,
but are retained as causal history so the gripper timer does not restart when
the expert resumes. Unverified recordings and unrelated exclusions still break
history. In the first correction
batch, those 300 windows were only 0.92% of the 32,639 training windows; the rest
of each continuation mostly repeated nominal motion. `recovery_windows` identifies
that interval from collection provenance, and `sampling_weights` combines its
weight with transition sampling by maximum rather than multiplication. The mask
never enters ACT's observations or targets. Validation remains unweighted. The
default weight is 1; requesting emphasis with no verified corrections fails
explicitly. Related continuations retain their original training-game group.

`--arm-head absolute` tests ACT's existing bounded absolute joint-target head.
The default `relative` predicts offsets from measured joints. Both produce the
same five joint targets and gripper intents, with the same URDF bounds and
controller. This option tests whether the measured-state shortcut contributes
to drift or stalled motion; it does not establish that absolute targets work
better. Switching heads requires a fresh training run, not `--initialize-from`
with a checkpoint of the other type. Compare full autonomous transfers before
choosing a head; small prediction errors alone are insufficient.

`PolicyRunner` now masks the hold intent unless its preceding applied intent was
close or hold, choosing the model's highest-scoring legal alternative. Opening
invalidates hold again. This applies across chunk boundaries and resets between
episodes; it does not schedule grasping or relax the controller/physical checks.
Rollout manifests record `intent_decoding` and `masked_hold_commands`. Compare
both complete transfers and these mask counts; fewer exceptions do not establish
better manipulation.

`train --intent-timing` adds one causal scalar: seconds since the preceding issued
`open`, `close` or `hold` command first became active. It is divided by 5 seconds
and capped at 60 seconds (encoded range 0–12). Startup is zero. For example, the
observation used to **choose** close still describes the preceding open duration;
only the following observation starts counting the new close duration. There is
no expert phase, desired dwell duration, future command or outcome in this input.

`TrainingAdapter` reconstructs the timer from recorded past commands and resets
at excluded interventions, missing samples or time gaps. Verified policy prefixes
remain causal history for expert takeover data. `PolicyRunner` maintains the same
clock from issued commands and the checkpoint's physics period, including held
ticks and queued chunk actions; `reset()` clears it between episodes. It ignores
caller-provided timer values. Changing the intent is still a learned decision.

The option is off by default for reproducible comparisons. Timed checkpoints use
schema 6 and 990 inputs (1002 with wrist feedback); older schemas 4/5 remain
loadable. The clock contract is saved in normalization, training and rollout
manifests. Fine-tuning a timed checkpoint also requires `--intent-timing`; an
untimed checkpoint cannot silently be converted with `--initialize-from`.
Residual RL retains its existing 1014 inputs and receives the timed ACT's chosen
action, while ACT owns the timer. No new sensor or calibration is required.

### Optional piece tilt

Add `--wrist-tilt --wrist-history` to the existing training command to include
piece lean in the current observation and each historical observation. It is
represented by the piece's unit up vector in **board axes**, followed by a
validity flag: `[up_x, up_y, up_z, known]`. An upright piece gives `[0, 0, 1, 1]`;
unknown orientation gives `[0, 0, 0, 0]`. Yaw remains in its existing sine/cosine
features. This avoids Euler angle wrapping and quaternion sign ambiguity.

The four current values are appended **after** the optional intent timer;
history width becomes 31. A timed wrist observation therefore has 1006 values.
Schema-8 checkpoints record `piece_up_axis_board_v1` as `wrist_tilt` in their
normalization metadata. Older checkpoints still load. Fine-tuning explicitly
pads both input projections with zero weights, preserving initial predictions,
normalization and the timer's column. A tilt checkpoint requires both flags
when continuing training.

Every training/live wrist record must explicitly contain `orientation_valid`
and `piece_quaternion_robot_xyzw`. Missing, stale or low-confidence orientation
stays masked; the loader rejects legacy records without orientation fields.
Do not assume an upright orientation to fill them. Collect new full-pose proxy
recordings, or create a traceable offline simulation enrichment from poses at
**capture time**, with sensor noise and the original availability/visibility
masks. Such enrichment is simulated perception, not measured camera accuracy.
The real wrist estimator and calibration still need validation.

### Experimental separate wrist token

Add `--wrist-token --wrist-history --wrist-tilt` to a training command to give
the current 12 wrist features and four tilt features their own transformer
token. The task token then contains board/task geometry and the optional intent
timer. Robot state, action outputs, historical observations and stage ownership
stay unchanged. Missing detections retain their validity, confidence and age
features; simulator contact and expert labels are not inputs.

`ACTPolicy.load_context_weights()` initializes this variant from a combined-token
checkpoint by moving its wrist/tilt projection columns into the new projection.
It retains the other weights and appends a new positional embedding after all
history positions. **The extra attention token changes predictions immediately**;
this migration needs training and complete-transfer evaluation before use.

The option is off by default. Schema 8 still describes the same observation
contract; `model_config.wrist_token` records the encoder variant. Old checkpoints
keep their original encoder. Continuing a token checkpoint requires the flag;
silently reverting it to the combined encoder is rejected. For comparisons, use
the same parent, dataset, seed, training budget and runtime settings for both
variants, and judge physical transfer success rather than imitation loss.

### Wrist pose history

`train --wrist-history --history-size 8` appends the existing 12 wrist features
(position relative to TCP, destination error, yaw, validity flags, confidence and
measurement age) to each temporal token. This changes history width from 15 to
27; the current observation width stays unchanged. The option requires recorded
wrist feedback and positive history length. Add `--wrist-tilt` to include
roll/pitch information as described below. No contact forces, expert phases or
future measurements enter ACT.

Each past pose keeps its own timestamp and TCP frame. Missing/stale poses retain
explicit masks, so they cannot be mistaken for a perfectly centred piece. The
loader and `PolicyRunner.observe_action()` use the same encoder, including during
planner approach/carry and supervisor release. History remains continuous at
stage handoffs and resets at episode/excluded-run boundaries.

Wrist-history checkpoints use schema 7 and record `causal_wrist_features_12_v1`
in their normalization metadata. Old checkpoints remain loadable. To fine-tune
an existing temporal wrist ACT, add `--wrist-history` to its existing training
command (and retain `--intent-timing` if used). The loader explicitly expands the
history projection with zero weights, preserving initial predictions up to
floating-point roundoff; it keeps the parent's normalization and all old weights.
Continuing a schema-7 checkpoint requires the flag. Removing wrist history or
changing history length during initialization is rejected.

At a 30 Hz policy rate, eight samples span about 0.23 seconds from oldest to
newest. The simulated camera runs at 10 Hz with latency/dropout, so consecutive
history entries can share a camera frame. This feature provides motion context;
it does not establish board contact or guarantee better physical success. Compare
against a control with equal additional training on the same game-level split.

### Modules added for this workflow

| File | Responsibility and main functions |
| --- | --- |
| `create_cases.py` | `select_position` plays legal games; `make_session` reuses measured scene/grasp templates; `validate_session` replays history and compares the exact board; `prepare` saves frozen cases. |
| `experiment.py` | `collect` isolates and records attempts; `assemble` rescoring/merge/index; `evaluate` runs unassisted policies and preserves the denominator; `select_checkpoint` ranks saved candidates using rescored validation rollouts; `compare` rescores paired ACT/residual runs and rejects changed initial conditions; `load_cases`/`load_batch` reject stale or incomplete input. |
| `perception.py` | `board_from_confirmation` maps all 64 resolved labels from the existing recognition confirmation service; `observation_from_confirmation` composes metric camera transforms and creates the pre-transfer context. Read-only; no arm connection. |
| `residual.py` | `BoundedCorrection` limits joint corrections; `ResidualEnv` supplies the Gym training loop; `ResidualRunner` applies the same correction rules during rollout. |
| `train_residual.py` | `verify_baseline` rescores the independent ACT gate; `train` freezes ACT and trains the optional PPO correction. |

The trainer now compares the **gripper control law**, speed and pressure settings,
while retaining each episode's measured-model open/close positions. A queen and
knight can therefore share ACT training without pretending they use identical
jaw openings. Exact positions remain in the episode and are supplied to the
controller when initializing its task. Legacy checkpoints keep their original
strict controller comparison; retrain to use the new contract.

### Optional residual RL

Install the optional dependencies only in the project environment:

```bash
.venv-control/bin/python -m pip install -r manipulation/requirements-rl.txt

# A bounded plumbing test, capped at 256 RL steps. Not a useful policy.
.venv-control/bin/python -m manipulation.train_residual \
  --batch runs/manipulation/my-experts \
  --checkpoint runs/manipulation/my-act/best.pt \
  --output runs/manipulation/my-residual-smoke --smoke-test --timesteps 64

# Substantial training requires >=90% complete-transfer success on >=50
# independent validation cases, rescored from raw evidence for this ACT.
.venv-control/bin/python -m manipulation.train_residual \
  --batch runs/manipulation/my-experts \
  --checkpoint runs/manipulation/my-act/best.pt \
  --baseline-results runs/manipulation/my-act-validation/results.json \
  --output runs/manipulation/my-residual --timesteps 100000

# Evaluate ACT + residual on the same frozen validation cases.
.venv-control/bin/python -m manipulation.experiment evaluate \
  --batch runs/manipulation/my-experts \
  --checkpoint runs/manipulation/my-act/best.pt \
  --residual runs/manipulation/my-residual \
  --output runs/manipulation/my-residual-validation

.venv-control/bin/python -m manipulation.experiment compare \
  --baseline runs/manipulation/my-act-validation/results.json \
  --candidate runs/manipulation/my-residual-validation/results.json \
  --output runs/manipulation/my-comparison.json
```

The residual uses [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html)
and its [Gymnasium environment interface](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/custom_env.html).
ACT remains the main controller. PPO's small network predicts **only five bounded
joint offsets**, not a replacement arm policy. Its inputs are the structured
observation, wrist features, ACT's pending action and the previous correction.
Its scalar value function is a learned critic; the physical success checker
remains separate and is not that critic.

`configs/residual.json` defaults to ±0.5° per joint and 5°/s change while active,
with one PPO decision every four physics ticks. Corrections activate only during
ACT's hold intent, with fresh wrist evidence placing the target within 25 mm
horizontally and 15 mm vertically of the destination. Missing feedback, release
or a zero correction immediately returns baseline commands; gripping is never
changed by PPO. These are joint bounds, **not** a proof of Cartesian clearance.
The simulator still rejects joint-limit violations and terminates on prohibited
contact. A zero-residual comparison must match ordinary ACT before interpreting
RL gains. Use identical initial conditions and wrist-sensor settings for paired
comparisons. Reward uses simulated distance improvement plus a terminal physical
score and effort/contact penalties; privileged positions never enter the actor.

The wrist source is currently the explicitly named **synthetic sensor proxy**.
It does not establish real-camera localization accuracy. No residual code may
be interpreted as hardware permission. Substantial RL is blocked until the ACT
success gate passes; the smoke flag deliberately cannot launch a long training
run. Interrupted/failed RL episodes are retained and are not counted as successes.

### Recognition and calibration integration

`perception.py` consumes the existing `recognition/vision_eval/board_confirmation`
service's confirmed object (`id`, `board`, optional `unresolved`). It maps `wP`,
`bR`, etc. by name instead of assuming detector IDs match manipulation IDs.
`empty` maps to zero; `unsure`, missing cells and unresolved reviews reject the
snapshot. Supply the expected confirmation ID explicitly. No extra manual review
workflow is added. A matching ID proves identity, **not freshness**: the executor
must still establish that the board has not changed since the corresponding
capture. `confirmed_at` is a review timestamp, not an image timestamp. This
read-only adapter does not authorize real movement.

Supply six already-converted **model-radian** joints and calibrated camera poses.
`camera_from_board_a1` must refer to the a1 playing-surface centre, x toward h1,
y toward a8; an ArUco pose at the geometric board centre is not interchangeable.
The adapter freezes board occupancy/context before the transfer. During movement,
update joints and timestamped wrist feedback separately. Unknown yaw stays masked.
The real wrist image estimator and hardware execution adapter still depend on
reviewed calibration and real observations; neither is simulated by an API stub.

### Recorded simulation software checks

Development artifacts are under
`runs/manipulation/software-completion-20261118/` (ignored, not source files).
The new legal-game batch completed 7/9 expert transfers: four training games and
three validation games. Both failed attempts remain recorded. Two test games
remain unexecuted. The successful index contains 39,454 train windows and 28,100
validation windows; these are highly correlated ticks, **not** independent trials.
A five-epoch 240 Hz ACT pilot scored **0/4** complete validation transfers:
three executed cases stopped on prohibited contact and one lacked initialization.
Of the seven verified experts, six also passed fresh 30 Hz command-hold replay;
the king replay failed and was excluded. A 50-epoch 30 Hz ACT experiment used
3,757 training and 3,423 validation windows with the synthetic wrist proxy. Its
validation-selected checkpoint scored **0/4**: three invalid hold-before-close
commands were rejected by the controller, and one case lacked initialization.
The rate change was a development experiment, not an improvement claim. These
cases are now development/validation evidence; the reserved test games remain
untouched. Neither ACT checkpoint is ready for substantial RL or hardware.

The source suite passed **84 tests** in that evaluation. A zero residual exactly matched ACT
commands, measured joints and physical scores over two separate 96-tick PyBullet
runs. PPO trained, saved and reloaded in short software checks; those checks did
not reach a complete transfer or establish an RL gain. ACT weights remained
unchanged. The full RL gate correctly rejects the current baseline. See
`summary.json`, `act-validation/results.json`, `act30-validation/results.json`,
`zero-residual-check.json` and `residual-smoke-final/manifest.json` in the artifact
folder for evidence. Optional dependency checks also pass in `.venv-control`.

Remaining readiness work: obtain broader and corrective demonstrations, establish
useful ACT closed-loop success, and then test residual gains. These simulation
experiments can proceed now. Final physical calibration/dynamics are a separate
requirement for transfer to the arm. A real wrist image estimator, fresh-board execution
gate and calibrated hardware command adapter still need real calibration and
sensor evidence. Nothing here sends motor commands to the real arm. The later
sections retain earlier development experiments and their limitations; this
workflow is the current entry point.

### ACT improvement experiments without final calibration

`runs/manipulation/act-improvement-20261118/` retains the new experiments, source
hashes, commands, checkpoints and physical traces. The same frozen simulator,
board, wrist proxy, validation cases and physical criteria were used throughout.
The two reserved test games were not used. No real-arm commands were sent.

Fifteen additional legal training games yielded fourteen physically successful
expert transfers. All fourteen also passed fresh 30 Hz replay. Together with the
previous data, this gives **17 training games and 3 validation games**, with
21,647 and 3,423 indexed windows respectively. These windows are correlated
samples, not extra independent trials.

The experiments checked legal-intent decoding, larger gripper-loss weight,
stronger emphasis on arm motion, expanded data with an eight-command horizon,
and exact-switch sampling. The early sampling experiment emphasized every chunk
containing a future switch; it still learned to copy the preceding intent at the
first command. The final implementation emphasizes the actual first-command
switch and episode starts. The `event-focused` run used weight 100: at epoch 40
it recognized 43/51 training switches, but only 1/9 validation switches. Its
validation-loss-selected epoch 1 recognized 3/9 validation switches. This is
evidence of poor generalization, not a successful policy.
An autonomous rollout on a training queen transfer also failed before pickup;
better teacher-forced predictions have not solved closed-loop execution either.

The expanded-data validation-selected checkpoint achieved 99.53% first-command
gripper accuracy, yet missed all nine exact switches. That average must not be
treated as readiness. Its three runnable autonomous cases timed out without
prohibited contact or pickup. The fourth benchmark case still lacks a recorded
initialization and remains in the four-case denominator. Neither additional data
alone nor the sampling experiments established complete-transfer success; see
`summary.json` for all completed checkpoint comparisons. No checkpoint is promoted
for hardware or residual training. The software regression suite passes 85 tests.

The approved follow-up adds elapsed time since the preceding gripper-intent
change using `--intent-timing`. During a recorded queen close-to-hold transition,
arm-joint variation over the preceding half-second was about 0.0004 degrees or
less; gripper variation was about 0.049 degrees. An eight-sample history at 30 Hz
does not explicitly represent the multi-second dwell. The timer experiment uses
the same expanded dataset and settings as `event-focused`, with both the
validation-loss-selected and final checkpoints evaluated in physical rollouts.
At epoch 40, exact validation-switch accuracy increased from **1/9 to 5/9**;
first-command gripper accuracy increased from **79.55% to 92.84%**, and first-arm
command RMSE fell from **0.1188° to 0.1087°**. Training-switch accuracy increased
from 43/51 to 46/51. Both runs used seed 7, the same 17 training games, three
validation games, 40 epochs, eight-command chunks and transition weight 100.
Adding an input changes random initialization, so this single-seed comparison
is a development result, not evidence of statistical significance.

The last timed checkpoint recognized only one of three open-to-close events,
two of three close-to-hold events and two of three release events. The untimed
checkpoint recognized only the rook release. These are predictions on recorded
expert observations; they do not establish safe timing on the model's own
trajectory. The independent rollout result remains the deciding measure.

The regression suite now passes **89 tests**, covering causal timing, gaps,
verified takeover prefixes, command holding/chunks, reset, timing normalization,
saved-schema compatibility, timed training/fine-tuning and unchanged residual
input dimensions. Local evidence: `timed-tests.log`, `timing-switch-diagnostic.json`,
`intent-dwell-diagnostic.json`, `timed-act/` and `train_timed.py` under the same
experiment folder.

Both the validation-loss-selected checkpoint (epoch 1) and the final timed
checkpoint scored **0/4 complete transfers**, matching the untimed benchmark.
Three cases were runnable; the fourth lacks initialization and remains in the
denominator. The selected timed model stayed open and timed out on all three.
The final model stopped on prohibited contact for queen and king, and timed out
with the rook misplaced by 30.83 mm and tilted 96.05°. Its height-rise check
passed, but that is not sufficient evidence of a successful grasp or transfer.
Final-checkpoint contact stops increased from one untimed case to two timed cases.

The final timed model closed while the nearest robot-to-target gaps were about
21.11 mm (queen) and 32.82 mm (king); neither recorded jaw contact. This points
to an approach/alignment failure in addition to transition timing. The timer
can produce plausible intent sequences while arm motion is still incorrect.
It remains optional, no checkpoint is promoted, and the residual-training gate
is unchanged. `timing-summary.json` rescores all paired evidence and verifies
matching initial conditions, frozen physics, wrist configuration and criteria.

Next: use the existing expert-takeover collector on **training games** to obtain
verified corrections from ACT's approach errors, then retrain and reevaluate
complete transfers on the unchanged validation cases. The objective is to teach
recovery along the policy's own trajectories, before attempting residual RL.
This software experiment can proceed with the frozen simulator; final physical
calibration is still required for real-arm deployment.

## Updated measured board

New board experiments use `assets/chess/board/model.blend` and its adjacent
`dimensions.json`. The repository includes the measured dimensions and builder. Generate the
Blender file with the [measured board instructions](../assets/chess/board/README.md#editing-and-regeneration). `board_model.py` exports the **evaluated Blender mesh**, including
the slit, raised grid, stepped frame, feet and measured markers. It removes
studio objects, preserves metre units and creates a simple colour texture for
PyBullet. Rendering remains diagnostic; ACT receives structured observations.

Prepare a new query/session once after editing the asset:

```bash
.venv-control/bin/python -m manipulation.board_model \
  --query runs/manipulation/sim-workspace-20261116/calibration/manipulation_20261109_v1/keypoint_grasps_20261110_v1/config/rook_e4_e5/query.json \
  --session runs/manipulation/intent-demo-20261117-02/session.json \
  --output runs/manipulation/measured-board-new

.venv-control/bin/python -m manipulation.collect_demos \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --session runs/manipulation/measured-board-new/session.json \
  --output runs/manipulation/measured-board-expert-new
```

Use `--blender /path/to/blender` when the isolated local installation is absent.
The output directory must be new. The generated query pins mesh, texture,
material, Blender and dimension hashes. `collect_demos` and `rollout` install the
same conditional geometry adapter for planning and execution. Older queries
without `board_model` retain their original geometry; changing an asset never
changes an old recording. Use a newly planned expert's query and episode for
subsequent `collect_replays` and ACT runs.

The grid is 202 × 198 mm, pitch 25.25 × 24.75 mm. Rows 4/5 are trimmed around the
1.5 mm slit; their usable centres shift by 0.375 mm. The structured context saves
`seam_width_m` and computes matching source/destination targets without changing
ACT's feature count. The outer board remains 248 × 248 mm. The corrected,
user-confirmed playing height is **19 mm above the table**: 3 mm feet, 15 mm
body to the outer frame, and a 1 mm raised playing area. The grey surround is
also at 19 mm; the highest outer black frame ledge is at 18 mm. The exporter
measures all 64 evaluated square tops and saves `surface_height_m` in the query.
Markers and ink are excluded from that height measurement. Older snapshots
without this field keep their original 18 mm convention. Robot-to-board pose
and friction remain unchanged simulation assumptions.

Old joint trajectories are not newly planned demonstrations for this geometry;
`collect_replays` rejects source episodes with different board targets or pitch.
Static validation checks all 64 cell centres, the recessed slit and surround
height. The first fresh g2→f2 planning attempt was blocked at grasp selection
(`boundedfamily_no_full_plan`), so it produced no training episode. After the
19 mm height correction, a fresh run found three valid contact poses out of
28 candidates, but all 48 complete route attempts failed IK or descent-clearance
checks. No new training episode was produced. The next issue is approach/transfer
planning, not an unconfirmed board height. Keep acceptance tolerances and do not
label old-board results as new-board successes. Results and a geometry preview
are under `runs/manipulation/calibrated-board-20261118` and
`runs/manipulation/calibrated-board-expert-20261118`.

## Separate open-jaw approach for expert collection

The fixed finger does not retract when the moving jaw opens. Simply opening at
the final contact pose leaves too little clearance for descent. The optional
`grasp_planning.py` adapter first solves a separate arm pose away from the fixed
finger, descends with the jaws open, then moves laterally into the established
contact pose before the existing pressure controller closes the gripper.
After release, it withdraws diagonally away from the fixed finger before lifting
clear and returning home. A straight vertical withdrawal can scrape the piece.

```bash
.venv-control/bin/python -m manipulation.collect_demos \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --session runs/manipulation/calibrated-board-20261118/session.json \
  --approach-config manipulation/configs/grasp_planning.json \
  --output runs/manipulation/separate-approach-new
```

Use an existing prepared session and a new output directory. Omitting
`--approach-config` keeps the original approach planner. The optional adapter is
restored after collection, including failures; it does not edit the frozen
runtime or change ACT's observation/action contract.

The configuration searches 6/8 mm retreat offsets and 0.15/0.25 rad additional
model jaw opening. These are candidates, not hardware commands. Actual link
geometry determines the opening. `clearance_margin_m` sets the free-approach
margin (initially 5 mm); `contact_entry_max_m` limits lateral entry to 10 mm.
`minimum_hover_m` starts at 30 mm: the tested 10 mm approaches had complete
grasp/transfer routes, but their initial home-to-approach bridges crowded the
black king. Skip lower hovers before spending the bounded search budget on them.
`withdrawal_rise_m` starts at 4 mm, combined with the lateral retreat; the total
movement must still fit the 10 mm displacement bound. This lets the fingers
clear the neighbouring knight while separating from the placed queen.
Joint paths are sampled at most every 0.25 degrees, retaining the native full-arm,
self-collision and table checks. The gripper keeps its configured obstacle
margin along the sampled descent, entry and withdrawal. Only the two fingers may consume
target clearance during intentional contact entry/separation, with the native penetration guard
still enforced. These sampled checks are not a continuous-path certificate.

The complete transfer and release are planned before execution. Per-candidate
diagnostics are saved in `expert/planner_stats.json`; the manifest records the
configuration and source hashes. A geometric plan alone is not a training
success: dynamic execution and the independent physical report must pass.
The 5 mm margin remains provisional, and the current geometry does not model
the physical finger tape or validate the real jaw-opening calibration.

During this work, a 100 mm distance query against the detailed board returned
142,983 records, including 46,009 invalid all-zero records. Those made the
placement planner incorrectly read a zero gap. The measured-board adapter now
queries increasing radii until it finds the nearest surface, validates the body
IDs and rejects malformed results. It preserves all placement thresholds and
the original board mesh. At the tested placement pose, the corrected query
reports a 1.64 mm gap and the existing placement check passes.

Development evidence under `runs/manipulation/`:

- `separate-approach-expert-20261118-04`: the final diagonal-withdrawal version
  passed the **original crowded g2→f2 transfer**, including support before open,
  no drop/prohibited contact, neighbour preservation and return home. Final XY
  error was **1.37 mm**, final tilt 0.0043°, and maximum neighbour displacement
  0.303 mm. It recorded 11,478 action/state samples over 47.825 simulated seconds.
  `recording/physical-report.json` is the independent verdict. All 75 unit tests
  pass; this is one development transfer, not evidence of general reliability
  or successful ACT policy execution. `integrity.json` rechecks the hashed
  evidence; `index.json` and `adapter-check.json` verify that the existing ACT
  loader accepts the episode, including 24-action chunks and eight-step history.
  This single development group is assigned to training, with no held-out score.
- `separate-approach-expert-20261118-03`: the original crowded g2→f2 transfer
  reached supported release, then its straight vertical withdrawal failed the
  collision guard. The faulted recording is **inconclusive**, not training success.
- `separate-approach-clearance-expert-20261118`: a separate diagnostic with the
  e2 black knight removed passed every independent physical check, with 1.35 mm
  final XY error. Its provenance records that scene change; it does not establish
  success in the original crowded scene.
- `separate-approach-expert-20261118-03/board-gap-validation.json`: moving the
  queried piece upward by 2, 10 and 30 mm changed the reported gap by exactly
  those amounts within 1 µm, without physics steps.

## Varied expert-collection pilot

`runs/manipulation/varied-experts-20261118/` contains eight frozen cases generated
from eight separate legal game histories. Four were assigned to training, two
to validation and two to reserved testing **before** planning. The generator
uses capture-biased random legal play to reach sparse positions; this is not a
claim that the positions follow a human-play distribution. Histories were
replayed to verify every initial FEN and requested noncapture move. Cases have
5–11 pieces in the executed set, centred poses and the same measured board.

The unchanged approach planner was run on the six training/validation cases:

| Split | Piece and move | Complete transfer | Result |
| --- | --- | --- | --- |
| Training | Black queen g5→g4 | Yes | 2.72 mm final XY error |
| Training | Black rook g5→f5 | Yes | 1.04 mm final XY error |
| Training | Black bishop f5→g4 | No | No approach met the clearance check within the search budget; no execution episode |
| Training | White knight d3→e5 | Yes | 1.24 mm final XY error |
| Validation | Black queen g2→e4 | No | Pre-release withdrawal check rejected clearance to a neighbouring black pawn |
| Validation | White king d2→e3 | No | Post-release withdrawal check rejected clearance to the king itself |

The two interrupted executions are independently marked **inconclusive** and
are not imitation targets. The collection completion status alone is not a
success label. The pilot achieved **3/6 complete transfers**; failures remain in
that denominator. This measures the simulated expert, not ACT.

Files in that local run directory:

- `cases.json`, `sessions/`, `case-validation.json`: frozen groups, legal histories,
  exact piece layouts, selected moves, hashes and split assignments.
- `prepare_cases.py`, `run_batch.py`, `assemble_dataset.py`: local reproducibility
  scripts using the existing collector, physical checker, merger and ACT adapter.
- `collections/`, `logs/`, `results.json`: all attempts, including failures.
- `summary.json`: outcome and coverage summary.
- `dataset/`: only the three independently verified successful episodes, with
  reviewed goals, integrity report, index and training-only normalization.

The dataset has **36,116 training samples/windows across three game groups**.
The existing ACT adapter accepts 24-action chunks and eight-step histories.
There are **no usable validation demonstrations** yet; failed validation groups
were not reassigned to training, and the two test cases were not executed.
This small pilot has no pawn case or within-cell pose/perception variations.
No ACT model was retrained from it. These outputs are ignored local artifacts;
the root README, calibration and frozen simulation sources were not changed.

Next, broaden the expert's checked approach/withdrawal candidates for the failed
geometries before scaling collection. If these validation failures guide tuning,
retain them as development regressions and generate fresh validation games;
keep the reserved test cases untouched. The objective is reliable, varied expert
coverage with an honest validation split before judging learned-policy quality.

## Approach clearance precheck

`approach.py` screens a proposed open-jaw descent before IK/path execution.
`configs/approach.json` starts with **5 mm** clearance, based on the user's
offline finger-level transform comparison (roughly 3 mm between means and
4.7 mm maximum saved-sample difference, including rotation). This is a planning
assumption, not a guaranteed uncertainty bound for the whole robot. Keep the
provisional calibration transform; this check does not refit or approve it.

`check_approach(scene, config)` returns:

| Status | Meaning and next action |
| --- | --- |
| `enough_clearance` | The supplied current corridor exceeds the configured margin. Still run full-arm IK/collision checks. |
| `needs_camera_alignment` | A nominal corridor fits, but current clearance is insufficient. Use wrist feedback before descent, verify its residual error, and rerun the check with that justified bound and updated geometry. |
| `cannot_fit` | Neither the supplied nor X-centred corridor fits the conservative envelopes. Change the opening, grasp orientation or approach and check again. This does not prove every possible grasp impossible. |

The checker reads **actual finger positions**, not a symmetrical opening about
the TCP. The rightmost face of `fixed_finger` and leftmost face of `moving_finger`
define the conservative free jaw gap. Their midpoint is the grasp centre, which
moves when only one finger moves. Recompute geometry for each opening. A centred
11 mm target with an 18 mm opening leaves 3.5 mm per side: camera alignment is
required under the initial 5 mm margin. An opening must be **strictly greater
than 21 mm** to satisfy that margin, and the outside fingers still need room.

All boxes are `[minimum_xyz, maximum_xyz]` in **metres**, in one approach frame:
X across the jaws (fixed to moving), Z pointing up from the piece. Supply:

- `fixed_finger`, `moving_finger`: conservative collision envelopes at the final
  open-jaw approach depth, for the actual opening and grasp height.
- `target`: envelope of the whole target piece. Optional `target_parts` are
  named enclosing boxes for **all** collision hulls, avoiding a false collision
  against a wide base below the fingers. Optional `target_capture` encloses every
  section passing through the jaw opening, including a wider head above a narrow
  grasp region. Account for piece orientation; do not supply only the neck.
- `other_gripper`: named boxes for the remaining palm and finger mounts.
- `obstacles`: named boxes for neighbouring pieces, board, table and other known
  obstacles. Include their actual heights and positions.
- `descent_m`: straight descent distance from hover to that end pose.
- `scene_complete: true`: explicit caller acknowledgement that these envelopes
  cover the geometry. Missing/unknown geometry must not be declared free space.

`projected_bounds(vertices, approach_from_geometry)` transforms mesh/collision
hull vertices before enclosing them, so rotation affects the available width.
The bounds are conservative: they can reject usable space around curved pieces.
Do not substitute arbitrary finger thicknesses, nominal TCP positions or a
gripper angle for measured/modelled geometry at the actual opening.

The checker sweeps every supplied gripper envelope through the descent and
through a possible X correction at hover. It reports the limiting obstacle,
the proposed correction and the residual error that must be **strictly smaller**
than the remaining clearance. It never opens the jaws, moves a robot, retries
an approach, changes existing planner tolerances or authorizes hardware motion.
It does not cover full-arm collisions, changing orientation or dynamic objects.
Wrist confidence alone is not a metric residual-error bound; the current
`wrist_feedback.py` confidence value must not automatically shrink the margin.

Run it on a geometry packet supplied by calibration/planning:

```bash
.venv-control/bin/python -m manipulation.approach \
  --scene runs/approach-scene.json \
  --config manipulation/configs/approach.json \
  --output runs/approach-report.json
```

Output files must be new. Insertion into the expert/ACT motion loop is not yet
implemented. The tests exercise 18/21/22 mm openings, asymmetric centre shifts,
neighbour and board collisions, obstacles encountered only during descent,
rotation, and invalid or missing geometry.

### Extracting the simulated approach geometry

`approach_geometry.py` reads the frozen robot's collision meshes and actual link
transforms, including the moving jaw, camera/mount, board, table and every piece.
It creates a separate **static query world** and disconnects afterward; no physics
steps or hardware commands are issued. It preserves mesh scale, collision-origin
transforms, piece bottom origins and asymmetric jaw motion. Input/output hashes
identify the model and query used.

A candidate JSON contains `arm_q_rad` (five joint positions), `gripper_q_rad`,
`robot_from_approach` (4 × 4 metre transform) and `descent_m`. Supply an already
computed open-jaw endpoint: X points from fixed toward moving finger; Z is the
straight retreat direction. A jaw angle is **not** a measured millimetre opening.

```bash
.venv-control/bin/python -m manipulation.approach_geometry \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/calibrated-board-expert-20261118/expert/step01_ply01_g2f2/query.json \
  --candidate runs/manipulation/approach-geometry-20261118/candidate.json \
  --output runs/manipulation/approach-new-check
```

The local example files above are diagnostic run artifacts, not clone-time inputs.
Use your own prepared workspace, query and candidate after cloning. The output is
`scene.json` plus `report.json`. These are conservative **raw mesh** envelopes.
`engine_endpoint` additionally records exact PyBullet closest-point distances
at the current endpoint, including engine collision margins. Those distances
must satisfy both the uncertainty margin and the existing **2 mm planner guard**.
A smaller wrist error budget cannot waive that guard. The proposed centring
correction still requires new IK and a fresh query: the original endpoint's
engine distances cannot be reused after a correction. Full-arm, joint-space path
and self-collision checks remain mandatory. A Cartesian corridor passing this
screen is not an executable joint trajectory. Overlapping envelopes may reject
usable curved geometry.

### Rerunning after wrist alignment

`check_wrist_aligned_approach(scene, config, feedback, now_s, review)` reuses
`wrist_feedback.py`'s timestamp/confidence validation. The caller must rebuild the
geometry using current joints and the latest piece estimate, then attach
`scene["alignment"]` containing that exact `feedback`, `geometry_at_s=now_s` and
`target_origin_m` (piece-bottom origin in the approach frame). Merely attaching
metadata to old geometry does not update it; there is no live estimator here.

The review contains `reviewed: true`, `source`, `translation_bound_m`,
`rotation_bound_rad`, `max_age_s`, `evidence_path`, `evidence_sha256`, and
`includes_calibration_tracking_and_latency: true`. These bounds must account for
localization, calibration, joint tracking and latency under the reviewed operating
conditions. Hash checking identifies evidence; it cannot validate the experiment.
No real residual-error review has yet been established or supplied by this module.

The target margin becomes `translation_bound + 2 * radius * sin(rotation_bound/2)`,
using the full target's maximum radius about its estimated bottom origin. Unknown
yaw uses π radians, so it cannot silently inherit a small orientation error. The
**board and neighbour margins remain 5 mm**. Confidence alone never reduces them.
Missing, stale or mismatched evidence raises an error; callers must hold/replan,
never treat the error as a pass. Even `alignment.current_corridor_passes=true`
only passes this geometric screen, not the existing planner or hardware gate.

## Structured observations (default for new simulation recordings)

The fixed-camera recognition system describes the board; the manipulation policy
will control the requested transfer. It does not need to learn chess recognition
again. `EpisodeDataset(root, index)` automatically loads structured collections
without images or an image cache. Legacy real/image collections retain their
existing image-loading behavior. Mixed observation contracts are rejected.
Use `include_images=True` only for diagnostic collections recorded with images.

Each example contains:

- `state`: five measured arm joint angles and the gripper joint angle, in model
  radians for simulation. These update before each action.
- `goal`: source/destination square indices, `a1=0` through `h8=63`.
- `task_context.board`: 64 initial occupancy codes. Empty is 0; white
  pawn/knight/bishop/rook/queen/king are 1..6, black are 7..12. These are **not**
  YOLO class IDs; map the recognition service's class names explicitly.
- `task_context.robot_from_board`: rigid 4×4 transform with translation in metres.
- `cell_size_m`: separate file/rank cell dimensions, allowing rectangular cells.
- `source_xyz_m`, `destination_xyz_m`: nominal square centres on the playing
  surface in robot-base coordinates, not grasp heights or measured base offsets.
- `target_type`, `target_yaw_sin_cos`, `target_yaw_known`: yaw is currently unknown
  in simulated observations, encoded as `[0, 0]` plus `false`. Known yaw is
  measured about board +z, from +x toward +y. A future wrist estimator can provide
  this initial estimate. The optional per-tick wrist interface below supplies
  moving-piece feedback separately; a real image-based estimator is still needed.

`observations.py` defines this contract. `task_context()` builds it from a complete,
reviewed board and calibration; unresolved squares and occupied destinations are
rejected. Captures require removing the captured piece first. `simulation_context()`
uses initial square labels and board geometry only. It never reads moving piece
poses or contacts. The context is saved once per episode and copied into each
loaded example; it remains the **initial scene**, not an assertion that the piece
stays at its source. Contact forces and actual trajectories are scoring evidence,
not policy inputs in this original contract. The optional wrist contract below
adds a separate, explicitly labelled synthetic pose-sensor approximation.

### Live wrist feedback: optional structured contract

`wrist_feedback.py` adds `wrist_relative_v1` without putting camera images into
ACT. The piece-frame origin is the **bottom centre** of the piece, not its centre
of mass or its intended grasp point. A perception system must estimate this
specific frame. The arm must use the same TCP frame as its calibration.

| Recorded input | Frame / meaning |
| --- | --- |
| `piece_in_tcp_m` | Piece bottom centre relative to the current TCP, expressed in TCP axes |
| `destination_error_board_m` | Piece bottom centre minus the destination surface centre, expressed in board axes |
| `yaw_sin_cos` | Piece local +x direction around board +z; masked when unknown |
| `position_valid`, `yaw_valid` | Explicit validity flags; zero offsets alone never mean a measurement exists |
| `piece_quaternion_robot_xyzw`, `orientation_valid` | Full piece orientation in robot axes for the planner and optional ACT tilt encoding; zero-masked when unknown |
| `confidence`, `age_s` | Estimator confidence in [0,1] and capture age, capped at 1 second for encoding |
| Capture / availability timestamps, source | Causality and provenance; not extra neural-network inputs |

Measurements older than 250 ms or below 0.5 confidence have their pose values
zero-masked. Their confidence and age remain visible. Missing feedback is explicit;
a wrist-enabled model rejects an observation that omits the feedback field.
These thresholds are version-one prototype choices in `wrist_feedback.py`, not
validated hardware accuracy or a hardware motion-safety policy.

| Function | When it is used |
| --- | --- |
| `camera_measurement()` | An external wrist estimator supplies metric camera-from-piece pose and robot-from-camera calibration **at exposure time**. It converts the pose into robot coordinates. |
| `relative_feedback()` | At each control observation, use the latest available measurement and current TCP transform to compute relative offsets. Retained positions are not extrapolated. |
| `feedback_features()` | Episode validation and train/inference encoding check timestamps, confidence, masks and dimensions; encode the same 12 values. |
| `SyntheticWristSensor.observe()` | Simulation only: capture at the configured rate, deliver after latency, and produce the same structured interface. |
| `SyntheticWristSensor.capture()` | Simulation only: approximate frustum/occlusion visibility, noise and missed detections from geometry. It reads no contact-force or outcome information. |

`configs/wrist_feedback.json` sets the synthetic sensor rate, latency, position/yaw
noise, dropout probability, proxy confidence and RNG seed. `configs/cameras.json`
sets its wrist mount and pinhole frustum, shared with diagnostic rendering.
Those camera parameters remain illustrative: they are **not** the measured
fisheye wrist model or a validated camera-to-gripper mount. The visibility test
checks a ray to the piece centre; it is not an image detector, uncertainty
calibration, or a realistic partial-occlusion model. The synthetic 0.9 confidence
and 1 mm noise are assumptions, not measured performance.

For staged planning, `configs/wrist_feedback_full_pose.json` adds `tilt_std_deg`.
Presence of this setting enables the synthetic full-orientation estimate; its
separate RNG preserves the legacy position, yaw and dropout random draws.
Real estimators must explicitly set `orientation_known=True` in
`camera_measurement()` only when they estimate the entire piece frame. A bounding
box or yaw alone is insufficient. Old recordings without the quaternion extension
still validate and encode identically for ACT, but cannot supply full-pose planner
handoffs. This interface does not implement or validate a real image pose estimator.

Record fresh, rate-matched demonstrations with the optional sensor:

```bash
.venv-control/bin/python -m manipulation.collect_replays \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --command-stride 12 --wrist-feedback manipulation/configs/wrist_feedback.json \
  --output runs/manipulation/wrist-demo-new

.venv-control/bin/python -m simulation.evaluation.check_episode \
  --episodes runs/manipulation/wrist-demo-new \
  --output runs/manipulation/wrist-demo-new/integrity.json

.venv-control/bin/python -m manipulation.dataset index \
  --episodes runs/manipulation/wrist-demo-new \
  --goals runs/manipulation/wrist-demo-new/goals.json \
  --output runs/manipulation/wrist-demo-new/index.json \
  --horizon 24 --sample-stride 12
```

Use the normal `train.py` command with this collection/index. It automatically
selects `structured_wrist_1001_v1` (989 existing features + 12 wrist features) and
saves schema-5 ACT checkpoints. Distances in the new features are scaled by
0.1 metre. Joint/action normalization and joint-command history stay unchanged.
`--initialize-from` can explicitly migrate schema 4 to 5: preserve the old scales
and weights, append zero-weight wrist columns, then train. It records this
migration; old examples cannot silently become wrist examples, and mixed
collections are rejected. Recollect observations instead of fabricating perfect
feedback from future post-action evidence. Reverse migration is not supported.

For simulation inference, add the same `--wrist-feedback` configuration to the
normal `rollout.py` command. `wrist-feedback.json` records each observed tick,
including the final observation after the last action. Sensor and camera
configuration are saved in the run manifest. Old schema-4 policies remain usable
and ignore the optional wrist field when collecting new demonstrations.

The first integration pilot recorded 7,620 ticks with valid position feedback on
7,401 ticks (97.1%), under this **illustrative synthetic camera**. Its queen yaw
was always unknown, as intended. The expert replay passed every physical check.
A three-epoch migration/fine-tuning smoke test learned nonzero wrist weights and
changed predictions when the wrist offset changed. Its unassisted rollout lifted
11.63 mm above settled source height and ultimately settled 1.83 mm off target,
but released without support and stopped on prohibited contact during retreat:
**the complete learned transfer failed**. These are same-case development results,
not proof of a real estimator or a causal improvement from wrist feedback.

A subsequent expert correction at 18 s passed independently with 0.29 mm final
XY error and 0.171 s support before release. A later 18.5 s takeover exceeded
its travel bound and was excluded. Fine-tuning on the accepted correction still
failed autonomously (piece tipped; prohibited contact at 18.25 s). Neither wrist
checkpoint has passed a complete transfer. Outputs are under
`runs/manipulation/wrist-*` and `runs/manipulation/act-wrist-*`.

All 58 tests pass, including calibration-frame composition, stale/future/missing
measurements, unknown yaw, sensor delay/visibility/dropout, dataset causality and
schema-4→5 initialization/inference. The mask is an input contract, not an
automatic hardware motion interlock.

**Real-camera handoff:** existing wrist-intrinsic and board-pose candidates do
not establish the camera-to-gripper mount transform. To connect a real estimator,
provide that calibrated transform (with the relevant TCP/joint model),
timestamp-synchronized wrist images and joint readings during approach/pickup,
and a way to validate estimated piece positions/yaw. The estimator must output
metric bottom-centre poses, confidence and capture/availability timestamps.
Do not reinterpret detector-box centres as 3D poses or silently use simulator
contact/pose ground truth as real sensor output. Camera-mount fitting and the
image-based estimator are not implemented by this interface change.

### Fixed-camera calibration and wrist vision

Use the centre of a1 on the playing surface as the board origin, +x toward h1,
+y toward a8 and +z out of the board. Convert the marker calibration's origin and
axes to this convention if they differ. `robot_from_board()` composes:

```python
T_robot_board = inverse(T_camera_robot) @ T_camera_board
```

Both inputs must be metric 3D poses expressed in the **same fixed-camera frame**.
A board homography alone is not this 3D robot calibration. Camera specifications
and a mounting bracket do not establish these transforms. The current recorder
uses the frozen simulator's geometry, not newly measured real calibration.
The helper supports measured 24.5 × 25 mm cells, but it does not change the frozen
runtime's square size. Confirm that geometry before real deployment.

The pulled recognition runtime predicts boxes/classes/confidence, not piece yaw.
Its image-orientation settings are camera rotations. Its multi-window board voting
is designed for a stationary board, not fast wrist corrections during approach.
A wrist estimator can later supply local position/yaw corrections and confidence
as structured measurements. That has a different role from recognizing the whole
board. Using raw wrist images in the policy is possible, but would reintroduce
visual training data and a simulation-to-real appearance gap.

For a learned yaw estimator, collect orientation labels (or suitable keypoints)
and train an orientation head or separate model. Retraining the existing detector
is not mandatory if a separate estimator is used. Grasping the asymmetric knight
is the main reason to resolve yaw; approximately round grasp surfaces generally
need less orientation information. Validate this against the chosen grip location.

No hardware connection or image-based wrist estimator is implemented here. The
new wrist interface expects an already estimated metric pose. Square-centre observations form a baseline;
precise off-centre grasping needs additional measurements and uncertainty handling.

## Record one simulated expert transfer

Use the isolated simulation environment. Rendering is disabled by default;
Pillow and ffmpeg are needed only with `--record-images`.
The simulation dependencies are pinned in `simulation/requirements.txt`; the
image dependencies are listed in `robot_calibration/requirements-analysis.txt`.
Run from the repository root, with fresh workspace/output paths:

```bash
.venv-control/bin/python simulation/tools/portable_snapshot.py prepare \
  --bundle simulation --out runs/manipulation/sim-workspace

.venv-control/bin/python -m manipulation.collect_demos \
  --workspace runs/manipulation/sim-workspace \
  --session runs/manipulation/sim-workspace/calibration/manipulation_20261109_v1/staged_continuous_3x10_20261110_v1/config/random2_seed202.json \
  --output runs/manipulation/demo-001

.venv-control/bin/python -m simulation.evaluation.check_episode \
  --episodes runs/manipulation/demo-001 --verify-videos \
  --output runs/manipulation/demo-001/integrity.json

.venv-control/bin/python -m manipulation.dataset index \
  --episodes runs/manipulation/demo-001 \
  --goals runs/manipulation/demo-001/goals.json \
  --horizon 24 --max-gap-s 0.01 \
  --output runs/manipulation/demo-001/index.json

```

For a visual preview, collect into a fresh output directory with
`--record-images`, then use the same check/index commands and:

```bash
.venv-control/bin/python -m manipulation.dataset preview \
  --episodes runs/manipulation/demo-001 \
  --index runs/manipulation/demo-001/index.json \
  --cache runs/manipulation/demo-001/image-cache \
  --output runs/manipulation/demo-001/preview.jpg
```

The recorder runs **only the first transfer** of the supplied session, from its
original initial arrangement. It is not valid to select an arbitrary later move
without recreating the preceding physical history. Each invocation uses a fresh
Python process because the frozen planner has global module bindings. The
runtime export stays unchanged, including the planner and 0.002 m contact
threshold forwarding. Original expert results and traces are retained in `expert/`.

The shared recording format contains measured joint/gripper positions before
each command. With `--record-images`, camera images are captured before that action every 24 physics
ticks (10 Hz for this runtime's 240 Hz physics). Each intervening tick references
the latest causal camera frame. `horizon=24` therefore covers 0.1 s of commands,
not 24 camera frames. PNGs and encoded camera videos are retained for inspection.
The timestamp is simulation time, not time spent rendering/planning on the CPU.

**Gripper action interface:** new simulation episodes use
`action_type="arm_position_gripper_intent"`. Each row contains five arm joint
position targets in `action` and a separate `gripper_intent` string:
`open`, `close` or `hold`. Measured `state` still has six values, including the
actual gripper position. Every phase of a successfully scored transfer is eligible.

`gripper.py` translates these intents to the existing simulation controller.
Opening moves toward the planned opening at at most 0.05 rad/s (the controller's
configurable constructor parameter). Close and hold use the frozen runner's
pressure feedback, including velocity/effort control during hold. Closing resets
that feedback controller on entry; holding before closing is rejected. The expert
still chooses the arm trajectory and when to switch intent. Its nominal opening
trajectory is now replaced by this common rate limiter, so trajectories need not
be identical to historical runs. The frozen source files are not edited.

The loader returns `action` as horizon × 5 and `gripper_intent` as a separate
integer sequence: `open=0, close=1, hold=2`. `action_valid` masks padding for BOTH
outputs. Use a continuous arm loss and categorical intent loss in the future
trainer. Intent IDs are not angles: do not normalize or interpolate them.
`compute_statistics()` normalizes continuous state/arm targets only. Old
position-only episodes remain readable but cannot be mixed with intent episodes.
Regenerate them to obtain complete intent demonstrations; do not relabel old
measured openings as policy commands.

`applied_gripper_control` preserves nominal position and the actual low-level
control decision for inspection, separately from policy targets. Episodes record
controller parameters and mark hardware validation false. The pressure controller
uses simulated jaw contact forces/gaps and support feedback. That information is
not supplied to the policy, but the controller still depends on it: a real-arm
implementation needs available hardware feedback and physical validation. A motor
effort limit is not a measured pinch force in newtons. This change does not add a
hardware driver or a trained policy; the runner still has expert-specific planning
and success guards that a future policy environment must preserve appropriately.

`goals.json` is filled from the explicit requested simulation transfer for
successful candidates. Failed/inconclusive episodes remain saved but provide no
training windows. A completed collection means recording/export completed, not
that manipulation succeeded. If planning fails before recording starts, the
manifest says `no_episode`, and planner diagnostics remain in `expert/`.

### Camera settings and appearance

Edit `manipulation/configs/cameras.json`, or supply `--cameras another.json`.
Fixed camera eye/target/up are in robot-base coordinates. Wrist eye/target/up
are relative to the named URDF link, so the camera follows the wrist rigidly.
Field of view is **vertical**, in degrees. These poses and pinhole optics are
illustrative, not calibrated from the real cameras. They do not model distortion.

PyBullet renders use visual-only board squares and black/cream piece colours.
These have no collision shapes and do not change masses, friction or control.
This is an observation-pipeline test, not the Blender photorealistic renderer.
Camera/criteria settings and runtime source/config hashes are retained in the
manifest. All variants from the same saved session retain its split group.

### Physical checks

`recording/physical.json.gz` stores every post-step piece pose, joint state,
contact measurements, jaw gaps and timing. `physical-report.json` is the derived
report. `check_episode.py` verifies the evidence hash and recomputes the score;
it does not trust the expert's success flag. Evaluation measurements are never
fed into `EpisodeDataset` observations.

`simulation/evaluation/criteria.json` exposes placement, tilt, supported-release,
settling, home, clearance and neighbour-motion bounds. Change it through
`--criteria another.json` for a new experiment, not by overwriting old reports.
The scorer checks full tick continuity, pre-release drops, prohibited contacts,
all-piece preservation, stable supported placement and return home. Missing or
corrupt evidence and resource/program faults are inconclusive. Real recordings
still have no independent physical scoring evidence and remain unscored.

The neighbour-motion threshold and drop heuristic are development criteria,
not validated hardware criteria. This does not complete the held-out evaluation
benchmark or establish realistic contact forces/magnetism. A successful single
transfer verifies integration, not the expert's overall success rate.

## Import and inspect the returned recordings

The source preparation must already be complete. See [processing returned recordings](../robot_calibration/TOOL_REFERENCE.md#process-the-returned-recordings-offline).
Import/index/check commands use the Python standard library. Image previews also
need `ffmpeg`, NumPy and Pillow, already available in the removable
`.venv-control` analysis environment. No PyTorch installation is needed yet.

```bash
python3 -m manipulation.episodes import \
  --prepared runs/robot-calibration/teammate-2026-11-12/prepared \
  --output runs/manipulation/pilot/episodes

python3 -m manipulation.episodes goals \
  --episodes runs/manipulation/pilot/episodes \
  --output runs/manipulation/pilot/goals.json

python3 -m manipulation.dataset index \
  --episodes runs/manipulation/pilot/episodes \
  --preview-unlabelled \
  --output runs/manipulation/pilot/preview-index.json

.venv-control/bin/python -m manipulation.dataset preview \
  --episodes runs/manipulation/pilot/episodes \
  --index runs/manipulation/pilot/preview-index.json \
  --cache runs/manipulation/pilot/image-cache \
  --output runs/manipulation/pilot/preview.jpg

python3 -m simulation.evaluation.check_episode \
  --episodes runs/manipulation/pilot/episodes \
  --verify-videos \
  --output runs/manipulation/pilot/integrity.json
```

Choose a new output directory/name when repeating an experiment. Imports and
saved indexes/reports refuse to replace existing results. An interrupted import
keeps its partial data with `status: failed`; incomplete collections cannot load.

The actual first run is in `runs/manipulation/data-pilot-20261114/`: 27 segments,
7,385 preserved samples, 3,869 preview windows and 46 verified source videos.
Its training index is intentionally empty because no destination goals have been
reviewed. These are candidate segments, not 27 independent successful transfers.

## Review goals before creating a training index

`goals.json` lists candidate episodes. Inspect the original episode/video and
fill `source_square`, `destination_square` and `reviewer` for a known requested
transfer. Correct a source label if necessary. Leave genuinely unknown goals
unreviewed; a final landing square alone does not prove the intended destination.

The template is bound to the collection's manifest hash, so labels cannot
silently migrate to another import. It does not independently certify action
quality or successful completion. Candidate segments still retain idle time and
may require finer review; the prepared exclusions are the current minimum.

For illustration only, a reviewed entry has this shape (these are not labels for
any real recording):

```json
{
  "source_square": "e2",
  "destination_square": "e4",
  "reviewer": "name or review reference"
}
```

Then create a new training index:

```bash
python3 -m manipulation.dataset index \
  --episodes runs/manipulation/pilot/episodes \
  --goals runs/manipulation/pilot/goals.json \
  --horizon 10 --max-gap-s 0.15 \
  --output runs/manipulation/pilot/training-index.json
```

Without `--preview-unlabelled`, episodes without reviewed goals are excluded.
The command reports zero windows if nothing is trainable; the loader refuses an
empty selection. Preview mode exposes unknown goals as `[-1, -1]` with
`goal_known=False` and cannot generate training normalization statistics. A
future trainer must also reject `mode=preview`.

## What is saved

```text
episodes/
  manifest.json         # completion status, episode hashes, preparation provenance
  episode_000.json      # metadata and all samples for one source segment
  episode_001.json
  ...
goals.json              # editable goal annotations; originals stay unchanged
preview-index.json      # eligible contiguous windows, including unknown goals
training-index.json     # windows only from episodes with reviewed goals
image-cache/            # regenerable RGB images; original videos are not copied
preview.jpg
integrity.json
```

Each episode records the domain, units, joint order, calibration identity, source
trial/segment, source hashes, external video paths/hashes, goal fields, reported
outcome and every sample/exclusion. Raw current/load registers remain in the
original prepared files; they are not policy inputs or force labels.

The six values in `state` and `action` are ordered:

```text
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
```

`state` is the measured position; `action` is the subsequent commanded position.
Real arm values are calibration-centred degrees and gripper values are normalized
0–100. Simulation model radians are a distinct coordinate system. The index
builder refuses to mix domains/calibrations/units without an explicit conversion.
No such calibrated real/simulation conversion is implemented yet.

## How action chunks and images work

- A window starts at one eligible observation and contains up to `horizon`
  recorded actions. It stops at the source-segment end, an excluded row, a skipped
  source index, or a time gap greater than `max_gap_s`.
- Short windows repeat their last action to keep a fixed shape, but return
  `action_valid=False` on padding. A future loss must ignore padded actions.
- The images belong only to the current observation. Future commands are targets,
  never input observations. Outcome labels and privileged simulation facts are
  not returned as policy inputs.
- `action_offset_s` keeps actual command times relative to the observation.
  Ten actions are roughly one second in this recording, not an exact fixed-rate
  control schedule. The underlying logs omitted intermediate commands; this
  pipeline cannot recover them. A fixed-rate trainer needs an explicit timing
  decision, not silent interpolation over missing data.
- Images use the exact frame indices prepared from host timestamps, not AVI
  playback seconds. Unknown exposure/buffering latency remains unresolved.
- A requested frame is decoded with ffmpeg, resized to 320×180 by default and
  cached by video hash, frame and output size. Videos are hash-checked before use.
  The current recordings are 16:9; choose an appropriate size for another camera
  aspect ratio. No image augmentation is applied in this first implementation.
- First-time random video seeks are suitable for this small pilot. Sequential
  frame extraction is the next performance improvement if profiling justifies it.

Minimal Python use after reviewing goals:

```python
from manipulation.dataset import EpisodeDataset, compute_statistics

dataset = EpisodeDataset(
    "runs/manipulation/pilot/episodes",
    "runs/manipulation/pilot/training-index.json",
    split="train",
    cache_dir="runs/manipulation/pilot/image-cache",
)

example = dataset[0]
# example["observation"]: state[6], goal[2], goal_known, fixed/wrist RGB images
# Images: float32 [3, height, width] arrays, scaled to [0, 1].
# example["action"]: horizon × 6 position targets (lists)
# example["action_valid"]: horizon booleans; False means padding
# example["action_offset_s"]: horizon command-time offsets

statistics = compute_statistics(dataset)
```

This map-style Python dataset feeds `training_adapter.py` and the ACT trainer
below. The adapter applies training-only normalization and supplies masks and
goal conditioning. It is not a LeRobot dataset export.
Goals are square indices `a1=0, b1=1, ..., h8=63`; unknowns are preview-only.

## Split and evaluation rules

By default all available groups are assigned to `train`. To define splits,
provide `--splits splits.json`, mapping every session/game group to exactly one
of `train`, `validation`, `test`. All segments/frames from a group stay together.
This real batch has one group (`recording-session-2026-11-12`), so it cannot
provide an independent session-level train/test split. Do not rename segments
into different sessions to get around that limitation.

`compute_statistics()` uses unique, non-padded training rows only. Validation
and test rows never contribute even when the dataset contains all splits.

For real recordings, the checker verifies the data contract and optional video
hashes. Their reported success labels do not prove physical success, so their
physical scores remain null. Simulated recordings additionally carry per-tick
physical evidence that the checker independently scores. A frozen independent case set and broader physical validation are still needed
for the evaluation checkpoint.

## Modules and next work

| Module | Main responsibility |
| --- | --- |
| `episodes.py` | Validate, import, read and write episode records; create goal templates. |
| `dataset.py` | Review goals, split by group, build contiguous windows, decode images, preview samples and calculate training statistics. |
| `../simulation/evaluation/check_episode.py` | Check data integrity and rescore available simulation evidence. |
| `tests/test_pipeline.py` | Verify gaps, interventions, padding, goals, timing, split isolation, hashes and exact video-frame decoding. |

The rollout environment and structured training adapter are implemented below.
A first neural policy and trainer are implemented below. The next step is to
address measured closed-loop failures, then evaluate varied held-out transfers. Real deployment also needs
validated calibration and a recognition-to-observation adapter. Simulated radians must
not be combined with real calibrated degrees until their conversion is validated.

Additional modules:

| Module | Responsibility |
| --- | --- |
| `gripper.py` | Resolve open/close/hold intent; rate-limit opening and retain pressure control. |
| `sim_env.py` | Read measured state, render both views and collect separate physical evidence from the existing world. |
| `wrist_feedback.py` | Validate timestamped pose estimates, encode relative feedback and provide the optional synthetic sensor proxy. |
| `approach.py` | Screen straight approach envelopes; optionally apply a reviewed wrist residual bound to target clearance only. |
| `approach_geometry.py` | Extract collision meshes from a static simulated candidate and write an offline clearance report. |
| `collect_demos.py` | Wrap the existing expert's ticks, save recordings and retain failure diagnostics. |
| `configs/cameras.json` | Image size, sampling interval and fixed/wrist camera poses. |
| `configs/wrist_feedback.json` | Synthetic wrist noise, latency, sampling, dropout and seed. |
| `../simulation/evaluation/physical.py` | Independently score per-tick physical evidence. |
| `../simulation/evaluation/criteria.json` | Explicit development thresholds and units. |
| `tests/test_simulation.py` | Scorer failure/boundary fixtures and observation/action ordering. |

Run the focused tests with image integration enabled:

```bash
.venv-control/bin/python -m unittest discover -s manipulation/tests -v
```

Structured geometry tests require NumPy. The image integration
test explicitly skips if ffmpeg, NumPy or Pillow are unavailable. That skip is
not evidence that image decoding works.

## Verified integration run (16 November 2026)

`runs/manipulation/sim-demo-20261116-04/` records the first transfer of
`random2_seed202`: black queen g2 to f2. Both placement and complete return
passed the independent development scorer: 0.201 mm final XY error and
0.253 mm maximum neighbour displacement. There are 7,585 physics samples
and 317 frames per camera. The position-only index contains 5,897 windows;
1,688 velocity-controlled hold rows are retained but excluded. The two video
hashes, data contract, index loading and paired-image preview were checked.
This is one development transfer, not an independent performance evaluation.
Earlier failed/debug runs remain under `runs/` for diagnosis.

## Structured integration check (16 November 2026)

`runs/manipulation/structured-demo-20261116-01/` repeats the g2→f2 queen
transfer with rendering disabled. It has 7,585 measured samples, zero videos,
and 5,897 eligible position-command windows. The checker and default structured
loader pass. Every recorded joint state, command, phase, timestamp and gripper
control decision exactly matches the earlier rendered run. Placement/return
pass with the same 0.201 mm XY error. This checks the data path, not a learned
policy or real-world success; the 1,688 velocity-controlled rows remain excluded.

## Intent-controller integration check (17 November 2026)

`runs/manipulation/intent-demo-20261117-01/` repeats the first queen g2→f2
transfer through the intent interface. Placement and return passed with 0.102 mm
final XY error and 0.255 mm maximum neighbour displacement. All 7,619 samples
are eligible: 5,463 open, 468 close and 1,688 hold. Camera-free export, integrity
checking, contiguous indexing, categorical labels, padding and five-dimensional
action statistics were checked. Historical position-only runs above remain as
records of the earlier limitation; they are not converted in place.

## Policy rollout and training adapter

These interfaces prepare training data and execute policy actions. The first
policy/trainer is described below; the optional residual RL path is described at the top of this document.

```text
manipulation/
  observations.py       Shared structured board/task contract
  gripper.py            Open/close/hold controller interface
  sim_env.py            Physics observation, optional rendering, scoring measurements
  wrist_feedback.py     Causal relative-pose interface and synthetic wrist proxy
  approach.py           Clearance screen and reviewed wrist residual-error check
  approach_geometry.py Static collision geometry extraction; no execution
  collect_demos.py      Expert-controlled demonstration collection
  collect_replays.py    Rate-matched replays and checked local recovery examples
  placement.py          Bounded support-confirmed simulated placement corrections
  episodes.py           Validated records, collection merging and hashes
  dataset.py            Reviewed goals, splits, contiguous chunks and padding
  training_adapter.py   Numeric model inputs/targets and inverse action conversion
  act_policy.py         ACT, CVAE loss and checkpoint/chunk execution
  train.py              Split-aware ACT training on CPU or GPU
  rollout.py            Policy-controlled physics execution and diagnostic CLI
  tests/                Data, controller, adapter and callback checks
simulation/evaluation/
  physical.py           Independent physical success criteria
  check_episode.py      Saved demonstration integrity and evidence scoring
```

Collection and rollout have different control loops. `collect_demos.py` lets the
expert choose actions and saves demonstrations. `rollout.py` accepts actions from
a callable and does not invoke trajectory planning, IK or the expert's `run()`.
Both use the existing physics world and pressure-controller implementation. The
small `sim_env.py` reader stays shared so observation/evidence extraction is not
reimplemented. The frozen simulator files remain untouched.

The adapter stays separate from `dataset.py`: the dataset preserves units,
timing, provenance, splits and masks; the adapter encodes model inputs and applies
normalization. This lets the eventual neural architecture change without changing
saved episodes. It uses NumPy only; its arrays can later be converted to tensors
by the selected training framework.

### Training preparation

```python
from manipulation.dataset import EpisodeDataset
from manipulation.training_adapter import TrainingAdapter
from robot_calibration.records import write_json
from pathlib import Path

root = Path("runs/manipulation/intent-demo-20261117-02")
dataset = EpisodeDataset(root, root / "index.json", split="train")
adapter = TrainingAdapter.fit(dataset)
batch = adapter.batch([0, 1, 2, 3])
write_json(root / "normalization.json", adapter.statistics)
```

| Function | When it is used |
| --- | --- |
| `TrainingAdapter.fit(dataset)` | Before training: compute scales from unique training rows, excluding validation, test and padding; record the encoding/model-coordinate contract. |
| `TrainingAdapter(dataset, statistics)` | Reuse saved training scales for validation/test; reject mismatched coordinate systems or invalid scales. |
| `encode_observation(observation, statistics)` | Both training and inference: apply identical numeric encoding. It requires a known, consistent transfer goal. |
| `__len__()` / `__getitem__(index)` | Supply a model-ready example from the indexed dataset. |
| `batch(indices)` | Stack caller-selected examples, without changing their split membership. Shuffle training indices only. |
| `decode_action(arm_targets, gripper_class)` | During inference: undo normalization and convert a chosen class to an intent string for one tick. The environment then checks joint limits. |

Observation layout `structured_989_v1`, in fixed order:

- 6 standardized joint/gripper positions;
- 64 × 13 one-hot occupancy values (empty plus 12 piece classes);
- 2 × 64 one-hot requested source/destination squares;
- 12 board-to-robot matrix values (first three rows), 2 cell dimensions;
- 3 source and 3 destination coordinates, 2 yaw sine/cosine values and 1 known mask.

Geometry remains metric, with unknown yaw masked. Target type is already encoded
in source-square occupancy. No outcome, phase, contact force, future state or
future image enters the observation vector. The initial board snapshot remains
static throughout the transfer; it is not a live piece tracker.

For batch size B and chunk horizon H, outputs are:

| Key | Shape / dtype | Use |
| --- | --- | --- |
| `observation` | B × 989, float32 | Model input |
| `arm_targets` | B × H × 5, float32 | Continuous normalized action targets |
| `gripper_intent` | B × H, int64 | Class targets: open=0, close=1, hold=2 |
| `action_valid` | B × H, bool | Mask BOTH arm and categorical losses on padding |
| `action_offset_s` | B × H, float32 | Actual target timing; do not assume arbitrary chunks are uniformly sampled |

The ACT trainer below uses masked arm L1 and gripper cross-entropy plus a
latent KL loss. The simulator advances at 240 Hz in the checked case. ACT uses the indexed
command stride: stride 12 holds each action for 12 physics ticks (20 Hz), while
gripper feedback continues at 240 Hz. Record measurements under the same holding
schedule; merely subsampling a faster expert recording does not reproduce them.

### Executing a policy

`RolloutEnv` takes a materialized workspace, a saved query describing the initial
case, controller parameters and six initial joint positions. A saved query may
come from prior expert collection, but its planned trajectory is not used.
One materialized runtime per Python process is supported because the imported
runtime has global bindings. The saved `query.json` references that workspace.

| Function | When it is used |
| --- | --- |
| `RolloutEnv(...)` | Load case/runtime configuration; no rollout is performed yet. |
| `reset()` | Close any previous world, create a new one, warm up for 0.25 simulation seconds and establish a physical baseline. Return the initial policy observation. |
| `observe()` | Read current joints plus the same structured context used in training. |
| `step(action)` | Validate five radian targets against URDF limits, resolve gripper intent, apply motors and advance exactly one physics tick. Return observation, done and timing/stop info. |
| `_record()` | Internal: record post-step physical evidence separately from policy inputs. |
| `evidence()` | Export raw physical measurements for an independent audit. |
| `score()` | Apply existing success criteria; policy stop or timeout alone never establishes success. |
| `close()` | Release the PyBullet client, including in a `finally` block after errors. |
| `run_policy(env, policy)` | Reset, call `policy(observation)` after each tick, execute returned actions and score on stop. Returning `None` explicitly stops the policy. |
| `main()` | CLI baseline/replay diagnostics, provenance hashes and saved evidence. |

The environment stops on prohibited contact, gripper close failure or the step
budget. Invalid actions raise before motor commands. It does not silently clip
predictions. Warm-up steps are scoring context, not policy actions. `done` is an
execution flag, not a success flag. The optional `ResidualEnv` adds the Gym reward/training interface described above.
The checker still consumes phase labels; rollout derives them from measured
support, destination proximity, actual opening commands and return geometry,
without requesting phase labels from the policy. The labels stay in evidence.

The grip controller still uses simulated contacts and jaw gaps. This baseline
therefore does not resolve the missing equivalent hardware feedback. Its physics,
geometry and force settings remain development assumptions pending validation.

Run an idle feedback baseline (it should fail the transfer, while checking the
callback/physics/scoring path):

```bash
.venv-control/bin/python -m manipulation.rollout \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --output runs/manipulation/idle-rollout --max-steps 240
```

For saved-action replay, use a fresh output directory, add `--replay` and set
`--max-steps 7620` for the checked 7,619-action example. Replay ignores observations
when choosing commands: it tests the controller path, not learned closed-loop
performance. Each output includes a manifest, actions, compressed physical trace
and report. `status=completed` means the diagnostic ran, not that it succeeded.

A custom model can plug into the same callback; `PolicyRunner` implements this
for the trained baseline checkpoint:

```python
# model and model inference are the next implementation; this is the interface.
def policy(observation):
    features = encode_observation(observation, adapter.statistics)
    arm_prediction, intent_logits = model(features)
    return adapter.decode_action(arm_prediction, int(intent_logits.argmax()))

try:
    report = run_policy(env, policy)
finally:
    env.close()
```

Verified on 17 November: the idle policy timed out and failed correctly; joint
limit violations were rejected before stepping. Saved-command replay ran all
7,619 actions without expert planning and passed placement/return, with about
0.101 mm final XY error. This is one integration case, not a trained policy result
or independent generalization evaluation.

## ACT imitation learning

`act_policy.py` implements **structured-observation ACT**, replacing the diagnostic
MLP. It follows the conditional VAE and action-chunk transformer architecture
of [ACT](https://github.com/tonyzhaozh/act) using native PyTorch components.
This is a project-specific adaptation, not a stock LeRobot checkpoint or an
exact reproduction of the published visual model. No LeRobot dependency is needed.

### Model and execution

The 989-value observation becomes a measured-joint token (6 values) and a
board/task/geometry token (983 values). A third token contains the latent z.
Up to eight additional tokens describe recent measured joints and previously
issued commands. A transformer encoder processes these tokens, and a transformer decoder uses
H learned positional queries to predict H future actions. Defaults are hidden
size 128, four attention heads, two layers in each transformer, feedforward
width 512, latent size 32 and dropout 0.1. These are compact initial settings,
not tuned hyperparameters or the dimensions of the published visual ACT model.

During training, another transformer reads a classification token, current
joint state and the demonstrated action chunk. It estimates the Gaussian
posterior mean and log variance; a sampled z conditions the action decoder.
Padding is sanitized before projection and excluded from encoder attention, decoder
cross-attention and losses.
The objective is normalized arm **L1 + gripper cross-entropy + 10 × KL**.
KL is summed over latent dimensions and averaged over examples. Gripper targets
remain classes (open/close/hold), never continuous regression values.

At inference and checkpoint-selection evaluation, z is zero and future expert
actions are unavailable. The arm head predicts offsets from the current measured
joints. Training-only state/action normalization supplies the coordinate conversion;
all H offsets refer to the same current measurement, not cumulative increments.
The head starts at zero offset and learns through the usual ACT imitation loss.
Decoded targets are clipped to the exact URDF limits in normalized coordinates,
inset by 1e-6 rad for rounding. The runtime still receives absolute joint targets.
This is an ACT output formulation, not an RL residual controller. Gripper logits
are decoded with argmax. Bounds do not imply collision-free motion.

`--sample-stride` in the dataset index separates policy time from recording and
physics time. With 240 Hz recordings and stride 12, each policy action lasts
12 physics ticks (20 Hz). The command is held between boundaries; gripper
pressure/opening feedback and all environment checks still execute at 240 Hz.
No commands or measurements are interpolated. A changed command rate must pass
expert replay before it is used for learning.

`PolicyRunner` executes the first `--n-action-steps` actions of each predicted
chunk before replanning; default min(4, H). The example below uses H=24 at 20 Hz:
24 command intervals cover 1.2 seconds, with replanning every 0.2 seconds.
The first command starts at offset zero; the final target is at 1.15 seconds.
These are simulation settings, not validated physical-arm timing parameters.

`--history-size 8` supplies the current and seven previous policy-boundary
observations, spanning 0.35 seconds at 20 Hz. Every history token contains:

- Six normalized measured joints.
- Five normalized arm targets from the preceding policy interval.
- A three-value one-hot encoding of the preceding gripper intent.
- A flag saying whether a preceding action exists.

History has a separate padding mask. At an episode/run start, only the current
observation is valid and its previous action is unknown. Neither future actions,
expert phase labels, contact forces nor episode outcome enter history. During
rollout it contains the policy's own past commands. Training uses recorded past
commands: expert commands in demonstrations and policy commands immediately before
verified expert takeovers. Later correction steps still use expert history, so
this does not eliminate all differences between training and deployment. History updates on every policy boundary, even while a chunk is queued.
`--history-size 0` is an explicit no-history ablation.

There is no temporal averaging, learned stop head or visual backbone in ACT.
Residual RL wraps ACT separately. The queue, history, active command and tick counter all reset between
episodes. Direct users must call `runner.reset()` for each new episode;
`run_policy(env, runner)` does this itself. The CLI creates a fresh runner.

### Install and train

For CPU development, install inside the existing isolated simulation environment:

```bash
.venv-control/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  -r manipulation/requirements-training.txt

# New derived index; keep the original 240 Hz recording and index intact.
.venv-control/bin/python -m manipulation.dataset index \
  --episodes runs/manipulation/intent-demo-20261117-02 \
  --goals runs/manipulation/intent-demo-20261117-02/goals.json \
  --output runs/manipulation/intent-demo-20261117-02/index-20hz.json \
  --horizon 24 --sample-stride 12

# Gate: confirm that holding the resampled expert commands still works.
.venv-control/bin/python -m manipulation.rollout \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --output runs/manipulation/expert-20hz-check \
  --replay --replay-stride 12 --max-steps 10000

.venv-control/bin/python -m manipulation.train \
  --episodes runs/manipulation/intent-demo-20261117-02 \
  --index runs/manipulation/intent-demo-20261117-02/index-20hz.json \
  --robot-urdf runs/manipulation/sim-workspace-20261116/calibration/manipulation_20261109_v1/assets/robot_windows.urdf \
  --output runs/manipulation/act-experiment \
  --epochs 150 --learning-rate 0.0001 --batch-size 128 \
  --hidden-size 128 --n-heads 4 --n-layers 2 --latent-size 32 \
  --kl-weight 10 --gripper-weight 1 --dropout 0.1 \
  --history-size 8 --n-action-steps 4 --device cpu --seed 7 --threads 2
```

`requirements-training.txt` pins PyTorch without forcing a CPU wheel index.
For the AMD desktop, first install a matching ROCm PyTorch build in its own
WSL environment, following [AMD's WSL instructions](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html).
Do not run the CPU installation command in that GPU environment. `--device cuda`
uses PyTorch's GPU interface, which also names AMD ROCm devices `cuda`;
`--device auto` uses an available GPU or CPU. Explicit `cuda` fails if unavailable.
The recorded local check for this experiment used torch 2.9.1+cpu.

Training keeps encoded data in host RAM and moves individual batches to the
selected device. This still materializes all windows in memory; large datasets
will need streaming. AdamW uses gradient clipping at norm 1.0. The trainer requests
deterministic PyTorch algorithms; supported operations can differ by backend.

### Splits, metrics and checkpoints

Index schema 2 records `sample_stride` (old indexes imply stride 1). Windows
advance on a regular grid within each eligible contiguous run. Validation checks
all skipped raw rows too: history and action chunks cannot bridge exclusions,
missing source indices or excessive gaps. A stride that erases a gripper
transition is rejected. Surviving transitions may be delayed by up to stride-1
recording ticks (45.8 ms at stride 12 / 240 Hz), which is why physical replay
remains necessary. The final held interval can extend less than one policy
period past the last recorded timestamp.

Session/game assignments come from the existing index. Normalization uses only
unique training samples; test windows never enter training or model selection.
Validation's zero-latent prediction loss selects `best.pt` when available.
Without validation, selection is marked `training_diagnostic_only`.

Outputs in a fresh experiment directory:

- `manifest.json`: configuration, device, input/source hashes and completion status.
- `normalization.json`: training-only scales and coordinate/model contract.
- `metrics.json`: zero-latent L1/CE, arm RMSE in degrees, gripper accuracy,
  first-action confusion matrix, per-intent recall and separate run-start arm RMSE
  (`startup_arm_rmse_deg`, or null without history/run starts). Training epochs also report sampled-posterior objective
  and KL; these are distinct from the zero-latent evaluation loss.
- `best.pt` / `last.pt`: ACT weights, architecture, normalization, chunk execution
  length, control interval, gripper-controller parameters and provenance.

Metrics are recorded at epoch 0, epoch 1, every ten epochs and the final epoch.
Overlapping windows repeat targets in chunk-wide metrics; first-action metrics
cover each window's first target. Neither is physical transfer success.
Checkpoints support inference, not optimizer-state training resumption.
Schema 4 (`structured_act_temporal_v2`) fixes decoder history masking and records
the arm head's state-to-action conversion alongside history length, sample stride
and policy interval. Earlier schema-1/2/3 checkpoints must be retrained; they are
rejected rather than silently changing their inference behavior. The mask-only
schema-4 diagnostic omits that conversion and retains its absolute arm head. The runtime checks that
`control_dt_s / sample_stride` matches the environment's physics tick.

### Learned-policy rollout

```bash
.venv-control/bin/python -m manipulation.rollout \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --checkpoint runs/manipulation/act-experiment/best.pt \
  --output runs/manipulation/act-experiment-rollout \
  --max-steps 10000 --device cpu
```

The episode supplies initial state and controller metadata; its actions are not
read by the learned controller. Robot hash, control period and gripper-controller
configuration must match. Contact, joint-limit and gripper-transition checks
remain active for every tick. Invalid actions cause failure rather than an
expert fallback. The independent physical scorer evaluates the resulting trace;
failed runs preserve partial evidence. There is no trained stopping decision.

The example paths refer to local development artifacts, not files shipped by a
clone. Generate/materialize demonstrations and their index before training.
Simulation queries with absolute asset paths must be generated for the target
machine. The single existing transfer is an integration fixture, not a dataset
sufficient for held-out training evaluation.

### Function responsibilities

| Function | When used / responsibility |
| --- | --- |
| `ACTPolicy.forward(observation, targets, history=..., history_valid=...)` | Training: infer the latent posterior from masked targets and decode using causal history. |
| `ACTPolicy.forward(observation, history=..., history_valid=...)` | Evaluation/inference: decode with z=0 and no future demonstrations. |
| `imitation_loss()` | Combine masked L1, categorical CE and posterior KL. |
| `encode_history_step()` / `pack_history()` | Share history encoding, chronological order and masks between training and rollout. |
| `check_intent_sampling()` | Reject command sampling that would erase a gripper transition. |
| `prepare_split()` | Encode explicit training/validation membership; fit scales only on training. |
| `normalized_joint_bounds()` | Read arm limits from the matching URDF. |
| `control_contract()` | Check recorded controller metadata and uniform chunk timing. |
| `evaluate()` | Measure zero-latent predictions without future-target input or updates. |
| `train()` | Optimize ACT, select checkpoints and record provenance. |
| `PolicyRunner.check_environment()` | Reject incompatible model, rate or grip-controller settings. |
| `PolicyRunner.reset()` | Discard commands/history and reset the policy-boundary clock. |
| `PolicyRunner.__call__()` | Hold between boundaries; update history and consume/replan chunks at policy boundaries. |

The next training milestone is varied, calibrated demonstrations with held-out
transfers and closed-loop success measurements. ACT implementation does not
complete that milestone. RL remains deferred until IL is a useful controller.

### Earlier state-only ACT integration check, 17 November 2026

`runs/manipulation/act-smoke-20261117/` contains a two-epoch CPU run using the
single 7,619-sample transfer. Zero-latent training arm RMSE reached 2.54 degrees
and gripper accuracy 92.86%. These are training-only metrics, not validation.
`runs/manipulation/act-smoke-rollout-20261117/` loaded that checkpoint and executed
10,000 physics ticks with 12-action prefixes. It timed out without lifting or
placing the piece; no prohibited contact was recorded. This checks the ACT
training-to-rollout path and honest failure scoring, not learned competence.

At that stage, 31 manipulation tests passed, including posterior padding, gradients,
zero-latent inference, queue reset/replanning, checkpoint rejection and split
isolation. The former MLP checkpoints/rollouts were removed; expert demonstrations
and calibration data were preserved. AMD GPU validation remains pending access
to the desktop.

### Temporal ACT and control-rate check, 17 November 2026

The 7,619-tick development transfer produces 635 policy windows at stride 12
(20 Hz), with horizon 24 and eight history tokens. This is still one training
transfer, with no independent validation/test set.

- Expert replay at the new rate completed the transfer, with all physical checks
  passing and a final placement error of 0.093 mm. Evidence:
  `runs/manipulation/temporal-expert-replay-20261117/`.
- A 100-epoch temporal ACT fit and its learned rollout are saved in
  `runs/manipulation/act-temporal-20261117/` and
  `runs/manipulation/act-temporal-rollout-20261117/`. The rollout timed out without
  lifting; every issued gripper command was open.
- A 300-epoch diagnostic with dropout zero is saved in
  `runs/manipulation/act-temporal-overfit-20261117/`. Its selected checkpoint
  (epoch 280) had training first-action arm RMSE 1.64 degrees, gripper accuracy
  99.37%, and close recall 97.44%. The final epoch had 1.43-degree RMSE and
  99.53% gripper accuracy, but was not selected by the combined loss.
- The selected checkpoint's closed-loop run in
  `runs/manipulation/act-temporal-overfit-rollout-20261117/` still timed out after
  10,000 physics ticks without lifting. All gripper commands were open; no
  prohibited contact was recorded. Its first wrist-roll command differed from
  the demonstration by 17.4 degrees. Thus good average training metrics conceal
  a consequential startup error; the exact cause of failure is not established.

These experiments validate the data/runtime plumbing, not learned competence or
an improvement over the state-only policy. Their training budgets differ, so
this is not a controlled architecture comparison. The next diagnostic target is
accurate startup commands followed by a complete closed-loop replay of the
training transfer, before scaling to varied demonstrations and held-out tests.
No expert fallback or hand-coded close event is used to make a rollout pass.

The temporal changes pass 37 manipulation tests, including causal history,
padding, episode/gap reset, skipped-row timing validation and command holding.
ACT now resides in `act_policy.py`; the obsolete MLP `policy.py` was removed.
Experiment outputs remain local under ignored `runs/` directories.

### Startup correction and learned pickup diagnostic, 17 November 2026

Two changes address startup behavior:

1. The decoder now receives the history padding mask. Masking only encoder keys
   left padded encoder output rows visible to decoder cross-attention. A regression
   test corrupts those rows and checks that predictions remain unchanged.
2. The trainer configures a measured-joint-relative arm head. It learns normalized
   offsets, initializes at zero offset, converts using training-only statistics,
   and clips decoded absolute targets to URDF limits. No expert command, phase
   schedule or contact evidence is supplied to the learned policy at inference.

`metrics.json` now reports run-start arm RMSE separately from the dataset average.
The initial rollout board context exactly matched the recording, with measured
joint differences below 0.001 degrees. This ruled out an initial context/pose
mismatch in this development case; it does not validate real calibration.

The mask-only 100-epoch experiment (`runs/manipulation/act-maskfix-20261117/`)
still had a 19.6-degree initial wrist-roll error and failed to lift in its rollout.
The relative-head 150-epoch experiment (`runs/manipulation/act-relative-20261117/`)
selected epoch 150 and achieved these **training-only** metrics:

| Measurement | Result |
| --- | --- |
| Run-start arm RMSE across five joints | 0.319 degrees |
| Initial wrist-roll error | 0.663 degrees (previous diagnostic: 17.4 degrees) |
| First-action arm RMSE over all windows | 0.258 degrees |
| First-action gripper accuracy | 99.37% |
| First-action close recall | 97.44% |

The four-action-prefix rollout (`runs/manipulation/act-relative-rollout-20261117/`)
closed at 10.9 seconds and raised the target about 22 mm, with both jaws exerting
about 0.29 N at peak height. It never issued hold, subsequently dropped the piece,
and stopped for prohibited contact after 6,725 ticks. Placement and complete
transfer both failed; neighbours remained within the configured tolerance.

A diagnostic copy of the same weights with `n_action_steps=1` (`replan1.pt`)
closed at 8.45 seconds and issued hold at 9.8 seconds. Its rollout
(`runs/manipulation/act-relative-replan1-20261117/`) also failed with a drop and
prohibited contact, after 5,277 ticks. The checker recorded a lift in both runs.
Faster replanning alone therefore did not resolve the failure in this case.
The default four-action prefix remains unchanged.

All 39 manipulation tests pass. This is progress from no learned pickup to a
scored lift on the training case, not a successful transfer or generalization.
The experiments use one demonstration and different training budgets; they are
not a controlled estimate of performance across tasks.

### Timing-aligned data diagnostic, 18 November 2026

The successful 20 Hz expert replay was reconstructed into a local collection at
`runs/manipulation/intent-demo-20hz-aligned-20261118/`. Its preparation script is
retained there as `prepare_from_replay.py`. It checks source hashes, successful
physical scoring, command equality, warm-up rows and uniform ticks, then pairs
each command with the preceding evidence row's measured state. It preserves the
source task and split group; this is not a new independent demonstration. Goals
are inherited from the reviewed source transfer and bound to the new collection.

This removes a measured timing mismatch: re-indexing the original 240 Hz execution
at 20 Hz changed the sampled commands without recomputing the resulting states.
At policy boundaries, the replay's arm states differed by up to about 0.35 degrees.
The reconstructed collection contains 7,620 ticks and 635 windows, and passes the
existing episode, index and training timing checks.

With the same 150-epoch settings, `runs/manipulation/act-aligned-20261118/` selected
epoch 150: first-action training RMSE 0.222 degrees, run-start RMSE 0.341 degrees,
and first-action gripper accuracy 99.37%. Its physical rollout at
`runs/manipulation/act-aligned-rollout-20261118/` closed at 10.3 seconds and lifted
about 18 mm. It never issued hold, dropped the piece and stopped for prohibited
contact after 6,058 ticks. Complete transfer remained unsuccessful. Alignment is
more faithful to deployment timing, but did not fix the observed failure alone.

Next, extend demonstration collection to record actual states at the intended
command-holding rate and generate successful grasp/lift transition and recovery
examples from nearby states. Failed learned actions must not become expert labels;
recovery examples need corrective expert commands and physical success checks.
The next success gate remains a complete physically scored transfer, followed by
held-out cases. RL and real-arm deployment remain later steps.


### Collect rate-matched recovery examples

`collect_demos.py` still runs the original expert. Once a full transfer succeeds,
`collect_replays.py` executes its commands in a fresh simulation, holding each
command for the policy interval. It records the measured state **before** each
command. This removes the command-rate mismatch without changing the frozen
expert or physics runtime.

Optionally, one small joint-command offset is applied on entering the recorded
`source` or `hold` phase. The pilot uses wrist roll ±0.25 degrees for two commands
(0.1 seconds at 20 Hz). The two-degree CLI limit is a local diagnostic bound,
not a hardware safety limit. These are commanded movements, not teleported poses.
After the offset, the original trajectory resumes. It must still complete the
whole transfer successfully before any samples become training candidates.

Disturbance commands are excluded from imitation labels. Indexing and history
construction never cross those excluded rows. The subsequent nominal commands
paired with actual disturbed states provide local recovery examples. This is
trajectory continuation from nearby states, not an expert replanner or DAgger;
it does not guarantee recovery from arbitrary learned-policy errors.

Use fresh output directories. The paths below refer to the existing local pilot;
on a new checkout, first prepare a simulation workspace and collect a successful
source with the commands above. Substitute its episode, query and workspace paths.

```bash
PY=.venv-control/bin/python
WORK=runs/manipulation/sim-workspace-20261116
SOURCE=runs/manipulation/intent-demo-20261117-02
OUT=runs/manipulation/recovery-new
QUERY=$SOURCE/expert/step01_ply01_g2f2/query.json

# Baseline: execute and measure the expert at the deployed command rate.
$PY -m manipulation.collect_replays \
  --workspace "$WORK" --query "$QUERY" --episode "$SOURCE/episode_000.json" \
  --output "$OUT/baseline" --command-stride 12

# Four variants, each independently scored for a complete transfer.
for phase in source hold; do
  for degrees in 0.25 -0.25; do
    $PY -m manipulation.collect_replays \
      --workspace "$WORK" --query "$QUERY" --episode "$SOURCE/episode_000.json" \
      --output "$OUT/$phase-$degrees" --command-stride 12 \
      --disturbance-phase "$phase" --disturbance-joint wrist_roll \
      --disturbance-deg "$degrees" --disturbance-commands 2
  done
done

$PY -m manipulation.episodes merge \
  --collection "$OUT/baseline" \
  --collection "$OUT/source-0.25" --collection "$OUT/source--0.25" \
  --collection "$OUT/hold-0.25" --collection "$OUT/hold--0.25" \
  --output "$OUT/collection"

$PY -m manipulation.dataset index \
  --episodes "$OUT/collection" --goals "$OUT/collection/goals.json" \
  --output "$OUT/collection/index.json" --horizon 24 --sample-stride 12

$PY -m manipulation.train \
  --episodes "$OUT/collection" --index "$OUT/collection/index.json" \
  --robot-urdf "$WORK/calibration/manipulation_20261109_v1/assets/robot_windows.urdf" \
  --output "$OUT/act" --epochs 30 --batch-size 128 --hidden-size 128 \
  --learning-rate 0.0001 --history-size 8 --n-action-steps 4 --device cpu --threads 2

$PY -m manipulation.rollout \
  --workspace "$WORK" --query "$QUERY" --episode "$SOURCE/episode_000.json" \
  --checkpoint "$OUT/act/best.pt" --output "$OUT/rollout" \
  --max-steps 10000 --device cpu
```

Check `physical-report.json` in each collection. A completed collection can
contain a physically failed transfer: it is retained for diagnosis but all its
rows are excluded. The collector records evidence hashes and source provenance;
no images or contact-force inputs are added to ACT.

| Function | Role in this workflow |
| --- | --- |
| `ExpertCommands.sample()` | Hold targets/intents for the configured interval and mark one bounded disturbance. |
| `collect_replay()` | Validate the source/query, simulate commands, pair pre-command states and labels, and gate eligibility on physical success. |
| `merge_collections()` | Copy structured episodes with unique IDs and reviewed goals, preserving source split groups and exclusions. |
| `build_index()` / `validate_windows()` | Require the index stride to match the replay's recorded command stride; keep chunks/history within eligible runs. |

Merged collections keep references to original physical evidence; retain their
source directories. All variants of one transfer retain its original split group.
They must stay together when assigning train/validation/test splits. These five
variants alone cannot provide an independent validation set.

### Recovery collection pilot, 18 November 2026

`runs/manipulation/recovery-20261118/` contains one undisturbed 20 Hz replay and
four ±0.25-degree source/hold variants. All five passed the complete physical
transfer checks. Each variant excludes exactly 24 disturbed ticks. The combined
collection has 3,167 training windows with horizon 24 and stride 12.

An initial attempt to hold commands inside the live expert hit its existing
empty-return planning collision check after placement. That collection remains
failed and excluded. The replay approach uses the previously successful full
trajectory; it does not relax collision checks or claim the planner was repaired.

The ACT pilot uses 30 epochs × 25 batches = 750 optimizer updates, matching the
previous one-episode experiment's 150 × 5 updates. This matches update count,
not total sample exposure or independent data diversity. Its outcomes must be
judged from the physical rollout, not just imitation loss.


The selected checkpoint (`runs/manipulation/act-recovery-20261118/best.pt`, epoch
30) has training first-action arm RMSE 0.209 degrees and gripper accuracy 99.49%.
There is no independent validation split. Its learned rollout in
`runs/manipulation/act-recovery-rollout-20261118/` closes at 11.35 seconds, raises
the target about 10.6 mm above its nominal source height and never commands
`hold`. It drops the piece and stops for prohibited contact after 5,716 ticks.
Neighbours remain within tolerance, but placement and full transfer fail.

The local `transition-diagnostic.json` compares selected learned arm postures to
the nearest baseline expert posture. At 14 and 17.2 seconds, their five-joint
RMSE distances are about 2.25 and 4.18 degrees. This comparison ignores gripper
state and history and is not a causal explanation. It does show that the small
±0.25-degree variants do not establish coverage of the observed policy drift.

The next data intervention should target the learned grasp/lift states, with
corrective expert continuations that pass physical scoring. Do not label failed
policy actions as expert actions or force a timed hold transition to make the
policy appear successful. This pilot does not yet demonstrate recovery benefits,
generalization, or readiness for RL/real-arm deployment. All 43 manipulation
tests pass, including replay timing, pre-command pairing, failed-transfer
exclusion, merging and stride consistency.


### Expert takeovers from learned-policy states

`collect_replays.py` also accepts `--checkpoint`, `--takeover-step` and
`--resume-step`. ACT controls the initial part of a fresh episode; the collector
then continues a known expert trajectory in the **same running physics world**.
No robot/piece pose, velocity or pressure-controller state is reset at handover.
The policy prefix is recorded for audit but excluded from imitation labels.
Only the expert suffix of a fully successful transfer becomes training data.

This is an assisted data-collection run, not autonomous policy evaluation. The
resume point is chosen explicitly from the source demonstration. It is not
nearest-neighbour action labelling or an arbitrary-state motion planner. A
successful continuation establishes that these commands worked from this state;
it does not make every handover safe or physically successful. Runtime joint
limits, controller checks, contact stopping and independent scoring still apply.

Both step arguments count **physics ticks** from zero, excluding reset warm-up,
and must lie on command boundaries. At 240 Hz and stride 12, the command interval
is 0.05 seconds. The example below lets ACT run for 11.4 seconds (2736 ticks),
then resumes the expert at 10.3 seconds (2472 ticks). This adjustment accounts
for the learned motion's slower progress; equal elapsed times are not assumed
to mean equal grasp progress.

```bash
.venv-control/bin/python -m manipulation.collect_replays \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --checkpoint runs/manipulation/act-recovery-20261118/best.pt \
  --command-stride 12 --takeover-step 2736 --resume-step 2472 \
  --output runs/manipulation/takeover-new
```

The checkpoint must use the same robot, controller, physics timestep and command
stride. This collector runs ACT on CPU and rejects combining a policy takeover
with a scripted disturbance. Inspect `physical-report.json` and the episode's
`imitation_candidate`; a completed execution is not necessarily successful.

`validate_takeover()` checks the explicit schedule before creating output.
`collect_replay()` calls the policy only during the prefix and records its
actual pre-command state at handover, previous gripper intent, first expert
command, source resume index and checkpoint hash in provenance. It does not
alter `PolicyRunner`, training architecture or autonomous `rollout.py` behavior.

Use `episodes merge`, indexing, training and rollout as above. All related
variants retain their source split group. The dataset excludes the policy prefix
and failed suffixes from targets and chunks. The adapter retains a verified
policy prefix as input history at handover, as described below. Other exclusions
still break history; failed transfers do not supply training targets.

### Takeover collection pilot, 18 November 2026

The local `runs/manipulation/takeovers-20261118/` experiments use the previous
recovery checkpoint and the same queen g2→f2 development transfer:

| ACT handover time | Expert resume time | Complete physical transfer |
| --- | --- | --- |
| 11.4 s | 10.3 s | Pass |
| 11.7 s | 10.6 s | Pass |
| 12.2 s | 11.1 s | Fail: insufficient support before opening |
| 13.0 s | 11.7 s | Pass |

Every recorded policy-prefix command exactly matches the earlier unassisted
failed rollout. The three successful corrections provide 5,148, 5,076 and 4,812
eligible physics ticks respectively. All rows in the failed transfer remain
excluded. This verifies collection from policy-visited states, not independent
case coverage or autonomous recovery. The combined collection retains the failed
case for audit; it contributes no training windows.


Replay records now save the scoring criteria and explicit `warmup_steps` with
the evidence hash. `simulation.evaluation.check_episode` validates the warm-up
phases and offset timestamps before re-scoring the full physical trace. It
retains warm-up measurements for the resting baseline; they are not training
samples. Legacy expert collections with no offset keep their previous contract.

The repeated `verified-11_4` run passes the standalone checker, including all
physical checks. Earlier pilot files predate this metadata fix; an ignored
`evidence-audit.json` rechecks their saved evidence with the same criteria and
explicit offsets supplied in memory. It reproduces all four outcomes without
changing their original files or training provenance. All 45 manipulation tests
pass, including prefix exclusion, successful/failed takeover eligibility, causal
state/action pairing, schedule validation and saved-evidence timing checks.


The combined collection yields 4,420 windows. A fresh ACT run in
`runs/manipulation/act-takeover-20261118/` trained for 22 epochs (770 optimizer
updates), selecting epoch 20 by training diagnostic loss. Its first-action arm
RMSE is 0.279 degrees and gripper accuracy is 99.48%, measured on training data.
The earlier pilot used 750 updates; neither run has independent validation.

The unassisted `act-takeover-rollout-20261118` closes at 11.3 seconds and lifts
about 15.4 mm above nominal source height. It never commands hold, drops the
piece and stops for prohibited contact after 7,166 ticks. Complete transfer
still fails. Assisted success must not be reported as autonomous success.

An offline diagnostic (`takeovers-20261118/inspect_history.py` and
`history-diagnostic.json`, ignored local outputs) examines history sensitivity.
At the 13-second correction state, hold probability is 0.811 with the padded
history supplied by the current training adapter, versus 0.080 with the actual
preceding policy history. Across 1,124 hold-labelled training windows, replacing
known previous intent inputs with close reduces hold predictions from 1,116 to
416. The latter is a counterfactual input test, not a physical experiment or
proof of causation; the former exposes the concrete correction-history mismatch.

This diagnostic motivated retaining policy-prefix input history. The implementation
and follow-up experiment are described below; it does not change the historical
results above.


### Causal policy-prefix history

`TrainingAdapter` now calls `history_runs()` to separate input-history eligibility
from expert-target eligibility. It accepts prefix rows only for physically
verified successful `simulated_expert_takeover` episodes, before their explicit
`takeover_step`, and only when their sole exclusion reason is `policy_prefix`.
A prefix tag alone is insufficient. The source records are never modified.

- Target windows and normalization still use only eligible expert rows.
- History includes the current measured state and **previously issued** commands;
  the current/future expert action is never exposed as an input.
- Other exclusions, missing source indices and excessive time gaps break history.
  Runs remain inside one episode and therefore one assigned split group.
- Sampling stays on the current command's grid, even if a gap leaves the start
  of the available history between command boundaries.
- `train.control_contract()` checks raw timestamps and command alignment in these
  expanded history runs, including prefix rows skipped by policy-rate sampling.

There is no new CLI flag or dataset regeneration step. Reuse the same reviewed
collection/index and train into a fresh output directory. Training manifests and
checkpoints record `history_contract: causal_policy_prefix_v1`. Model dimensions
and inference behavior are unchanged; earlier checkpoints can still load, but
need retraining to learn from the corrected histories.

All 49 manipulation tests pass. The three real correction starts exactly match
history reconstructed from recorded policy states/commands. Only 24 histories change: the first eight windows of each correction. Current
observations, action targets, target masks and timing arrays remain identical
(`runs/manipulation/prefix-history-verification-20261118.json`). The target index
still contains 4,420 windows and fitted normalization is identical to the previous
experiment. The startup metric now counts nine unknown-previous-action starts,
rather than twelve: the three handovers now correctly have known prior actions.
This definition change should not be mistaken for improved startup accuracy.

The controlled follow-up uses the same collection, seed, ACT architecture,
22 epochs, batch size 128, 770 optimizer updates and four-action execution prefix
as the previous takeover experiment. Outputs go to
`runs/manipulation/act-prefix-history-20261118/`; evaluation uses an unassisted
rollout, not an expert takeover. These remain variations of one development
transfer, with no independent validation or generalization estimate.


The selected epoch-20 checkpoint has training first-action arm RMSE
0.276 degrees and gripper accuracy
99.46%. In
`runs/manipulation/act-prefix-history-rollout-20261118/`, the unassisted policy
commands close at 11.95 s, hold at 14.15 s and open at 20.4 s. It lifts about
15.9 mm above nominal source height. The physical scorer passes lift, no-drop
and neighbour-preservation checks, but **complete transfer still fails**.

At opening, the target's mesh-bottom frame is about 8.9 mm above its nominal destination
height, 7.4 mm away in XY, and has zero measured board support. It settles about
8.3 mm off target. The arm then triggers prohibited contact during exit at
26.75 s (6,421 ticks). Passing the scorer's no-drop threshold does not mean the
release was supported. These diagnostics are saved in `release-diagnostic.json`;
privileged force/pose evidence remains outside ACT's inputs.

`correction-predictions.json` also clarifies the earlier history diagnostic:
the expert label at the 13-second takeover is **close**, not hold. With actual
history, the corrected model predicts close with probability 0.949 (previously
0.920). The earlier 0.811 hold probability under padded history was not the
correct label. Fixing that mismatch was warranted, but the probability comparison
alone never established why the old rollout failed.

The next target is supported lowering, accurate placement and a clear retreat.
The completed close→hold transition is progress on this single development case;
independent cases and full-transfer success remain required before RL or hardware
policy deployment.


A bounded follow-up (`runs/manipulation/placement-takeover-20261118/`) lets the
new policy reach 19.8 s, then resumes the saved expert at 18.95 s. That resume
index was selected from hold-labelled reference postures (nearest five-joint
posture, about 5.26-degree RMS difference), not assumed to be a valid correction.
The full physical check is still required. This assisted run reaches 2.21 mm
final XY error, returns home and avoids prohibited contact, but fails support
before opening. The standalone checker reproduces that failure; all 7,824 rows
are excluded from training.

This motivates a feedback-aware placement correction expert: confirm lowering
and board support before release, with bounded motion/time and unchanged physical
success checks. Replaying the old release timestamp is insufficient from the
policy's displaced state. Any future expert-only support measurements must stay
out of policy observations; they certify correction labels, not model inputs.


### Support-confirmed placement expert

For staged demonstrations, `PlacementCorrection.start(env)` can start supervision
at the carry-to-placement handoff, before ACT issues a placement action. Call it
once on a command boundary while the gripper is holding. The expert anchors its
targets to the measured joints; it does not reset the moving world. Configure
its descent, travel and timeout bounds to cover the planner's hover height.
The default bounds below remain intended for late, local corrections.
Increasing those bounds does not turn the local Jacobian correction into a
reliable full-descent expert: the 30 mm hover pilot completed only 1 of 10
transfers. Keep full physical verification when collecting such demonstrations.

Record placement through the first applied release command as labels. Later
opening and settling belong to the supervisor; the placement index excludes
those targets. Retain the preceding planner/grasp commands as causal history
with their original `policy_prefix` exclusion marker. Accept the episode only
after an independently verified
complete transfer. This changes demonstration collection, not runtime stage
ownership or the observations available to ACT.

`placement.py` implements `PlacementCorrection` for local simulated expert
corrections near the destination. Enable it in `collect_replays.py` with
`--placement-correction` together with a policy checkpoint and takeover schedule.
The policy must already be issuing hold at takeover. The collector finds the
first reference hold→open transition at or after `--resume-step`; this index is
saved as `release_source_step`. It replaces the remaining reference carry/lowering
commands immediately, while the piece is airborne, instead of waiting for the
old trajectory to make contact. It resumes the opening/retreat suffix afterwards.

```bash
.venv-control/bin/python -m manipulation.collect_replays \
  --workspace runs/manipulation/sim-workspace-20261116 \
  --query runs/manipulation/intent-demo-20261117-02/expert/step01_ply01_g2f2/query.json \
  --episode runs/manipulation/intent-demo-20261117-02/episode_000.json \
  --checkpoint runs/manipulation/act-prefix-history-20261118/best.pt \
  --command-stride 12 --takeover-step 4752 --resume-step 4548 \
  --placement-correction --output runs/manipulation/placement-correction-new
```

`command()` runs once per physics tick, updating joint targets only at policy
boundaries. It centres the airborne piece, lowers it gradually and counts
continuous supported ticks within the scorer's XY tolerance. Only sustained
support permits opening. It holds the corrected pose during opening and settling,
then resumes the saved retreat. A supported piece outside the destination
tolerance causes a stop, not dragging along the board.

`translate()` uses PyBullet's TCP Jacobian and damped least squares for small
translations while penalizing rotation. This five-joint approximation does not
guarantee exact orientation preservation. It reads the execution world without
resetting joints or bodies. The normal motor simulation applies each command;
existing joint limits and prohibited-contact stopping still apply.

The configuration is deliberately local, in `PlacementCorrection.config`:

| Setting | Default |
| --- | --- |
| Translation increment per policy command | 0.1 mm (2 mm/s nominal at 20 Hz) |
| Maximum accumulated requested translation | 20 mm |
| Maximum accumulated requested descent | 10 mm |
| Maximum joint-target increment per correction command | 0.5 degrees |
| Total correction/opening timeout | 10 seconds |
| Airborne centering tolerance | 1 mm |
| Continuous support before release | At least 0.15 s and the scorer's requirement |

Support-force and accepted XY thresholds come from the unchanged physical
criteria. These are simulation bounds, not calibrated hardware limits or a
collision-free planner. Bound failures stop the episode and exclude all targets.
The correction's configuration, source hash, release index and events are saved
in manifest and episode provenance. Successful corrections still undergo the
independent saved-evidence checker before use.

Piece poses and support forces are privileged **expert-only** measurements. ACT
receives the same structured inputs and recorded causal history as before. It
learns the corrected joint targets and gripper intents; neither the support gate
nor the expert is silently inserted into autonomous policy evaluation.

### Placement correction pilot, 18 November 2026

The initial release-interception experiment passed at 19.8 s, but neighbouring
19.5 s and 20.1 s takeovers reached support outside tolerance and were excluded.
This motivated intervening immediately while airborne. The final version passes
at both tested handover times, using the same queen transfer:

| Policy handover | Final XY error | Support before release | Complete transfer |
| --- | --- | --- | --- |
| 19.5 s | 0.87 mm | 0.171 s | Pass |
| 19.8 s | 0.41 mm | 0.196 s | Pass |

Both saved traces pass the independent checker, including no prohibited contact,
neighbour preservation and return home. Local outputs are
`runs/manipulation/placement-direct-19_5-20261118/` and
`runs/manipulation/placement-direct-19_8-20261118/`. They contribute 5,100 and
5,040 eligible expert ticks; their policy prefixes remain input-only history.
These are assisted same-case successes, not autonomous policy success rates.

All 53 manipulation tests pass, including continuous-support gating, interrupted
support, fixed-pose opening/settling, timeout/motion/joint bounds, refusal to drag
an already supported misplaced piece, and bounded Jacobian commands using only
read operations. Earlier data/history tests remain intact.

The combined `placement-training-20261118` collection has 5,265 windows. The ACT
pilot uses 18 epochs × 42 batches = 756 optimizer updates, compared with 770 in
the preceding run, retaining the same architecture, seed and four-action prefix.
The two new demonstrations also change sample exposure and normalization; this
is not an isolated architecture comparison or an independent validation set.

The selected epoch-18 checkpoint reaches 0.284-degree first-action training RMSE
and 99.54% first-action gripper accuracy. Nevertheless, its **unassisted transfer
fails before pickup**: it remains open for all 8,389 ticks (34.95 s), never passes
the lift criterion, and stops on prohibited contact (0.01024 N against the
unchanged 0.01 N threshold). Final XY error is 25.19 mm. The policy does not reach
the placement stage, so this run cannot establish whether it learned the new
release behavior. High training accuracy does not establish closed-loop success.

Artifacts are in `runs/manipulation/act-supported-placement-20261118/` and
`runs/manipulation/act-supported-placement-rollout-20261118/`, including the
saved physical report and `failure-diagnostic.json`. Keep the earlier
`act-prefix-history-20261118` checkpoint as the pickup/carry baseline; this new
checkpoint is a failed diagnostic, not a replacement. The next experiment should
isolate the effect of adding placement demonstrations and preserve pickup
coverage while testing the entire autonomous transfer. Changed normalization,
sample exposure and optimization are possible contributors, not proven causes.

### Fine-tuning after expert corrections

Use `train.py --initialize-from PATH/best.pt` to add demonstrations without
discarding an existing ACT model or changing its normalization. This initializes
weights and normalization with a **fresh optimizer**; it is not an exact training
resume. Architecture, history contract, robot coordinates, timing, chunk execution
length and gripper controller must match. The parent checkpoint hash is recorded
in the new manifest. Epoch-zero metrics check the inherited model before updates.

For example, the first local placement fine-tune used:

```bash
.venv-control/bin/python -m manipulation.train \
  --episodes runs/manipulation/placement-training-20261118 \
  --index runs/manipulation/placement-training-20261118/index.json \
  --robot-urdf runs/manipulation/sim-workspace-20261116/calibration/manipulation_20261109_v1/assets/robot_windows.urdf \
  --initialize-from runs/manipulation/act-prefix-history-20261118/best.pt \
  --output runs/manipulation/placement-finetune-new \
  --epochs 3 --batch-size 128 --hidden-size 128 --learning-rate 0.00001 \
  --history-size 8 --n-action-steps 4 --device cpu --threads 2
```

Retain parent checkpoints and test the entire unassisted transfer after each
update. A lower training loss alone does not justify replacing a working stage.
Keep independent evaluation groups out of both parent and fine-tuning training
data. These local experiments still have only one development transfer.

The first three-epoch fine-tune closed too early and failed to lift. Executing
only one action per replan also failed for both the original and fine-tuned
checkpoints; four-action execution was retained. Expert takeovers at 7 s and
8 s of the failed policy then passed full physical checks (0.45 and 0.39 mm final
XY error). Adding those two verified expert suffixes restored pickup/carry in
`act-approach-finetune-20261118`: 13.57 mm lift above settled source height, but
release without support at 4.60 mm XY error, followed by an illegal open→hold
command. Two further placement takeovers at 19 s and 20 s passed at 0.70 and
0.58 mm. No policy-prefix commands were promoted to expert targets.

Execution exceptions are now included in raw rollout/replay evidence as well as
the manifest. The independent physical checker marks faulted evidence
inconclusive, even if a pre-fault partial trace would satisfy individual physical
checks. Repeating the illegal-command rollout preserved every applied action and
confirmed the error survives evidence export. All 54 manipulation tests pass.

The next three-epoch fine-tune (`act-placement-iteration2-20261118`) used all
four new correction suffixes, but regressed again: the piece stayed at the source
despite close/hold/open commands, followed by an invalid hold at 28.2 s. This run
is faulted and is not a successful checkpoint. The added replay data therefore
has not established reliable autonomous transfer; the successful expert
continuations must not be reported as learned-policy successes.

The present observation contract remains unchanged: joint/history inputs and
initial board context, with no live piece pose, measured slip or visual grasp
verification. These experiments do not isolate a single cause of instability.
Extending that contract to include deployable visual feedback requires an explicit
interface decision and new data; simulator-only expert measurements must not be
silently substituted for a real estimator.

### Optional grasp-intent supervision

`python -m manipulation.staged --supervise-grasp ...` enables an offline experiment;
its default is disabled. ACT still supplies arm targets. After closure begins,
opening requests are vetoed; hold requests require valid wrist feedback and a
measured gripper-opening range within `opening_tolerance_rad` across
`arrival_dwell_s`. Stationarity is only a timing gate, never proof of grasp.
The existing grasp hold dwell, stage timeout, joint limits, planner contact fit,
and physical success criteria still apply. Applied intents replace vetoed ACT
predictions in causal history without advancing the policy clock, and stale
chunks are cleared. Overrides are saved in `grasp-supervision.json`.
