# Run the knight and rook demo

[`play_knight_rook.py`](play_knight_rook.py) runs the compact four-transfer line **1. Rg8 Rxa8 2. Nb5+ Ka2 3. Nc3+ Ka3 4. Rxa8#**. The arm plays White. The operator plays Black and clears the final capture. Start with the [board setup and launch instructions](KNIGHT_ROOK.md#run-the-compact-setup-on-the-arm), the [compact PGN](knight-rook-compact.pgn) and the [commissioned bench requirements](../gameplay/README.md#start-a-commissioned-bench-session).

From the repository root in the [offline test environment](../robot_calibration/README.md#offline-tests), inspect the launcher and rehearse the moves and prompts with fixture observations.

```sh
python -m final_demo.play_knight_rook --help
python -m unittest discover -s final_demo -v
```

The [carry replay](G4_G8_CARRY_REPLAY.md) documents a physical g4–g8 attempt. The [completed two-capture knight session](../bench_sessions/01_reference_and_demo/README.md#two-captures-on-the-bench) used a different board. For other staged lines see the [mixed-piece PGNs](mixed-piece-options.pgn) and [bishop, queen and rook setup](QUEEN_SACRIFICE.md).

## Render a future session

Run from the repository root with a closed bench recording or a copy of one. Keep the session directory structure together, including the first turn when a later turn shares its recorder. The renderer reads files and runs a single-threaded video encoder in a separate process. The commands below use low CPU priority and limit numerical-library threads during bench work.

```bash
session=runs/robot-calibration/session1-demo-bench-x7srivkc
py=.venv-robot-calibration/bin/python

# All recorded turns, in bench order, with short excerpts around recorded events.
OPENBLAS_NUM_THREADS=1 nice -n 15 "$py" -B -m final_demo.render "$session" --out my-session

# One turn, including a later turn that uses the first turn's camera files.
OPENBLAS_NUM_THREADS=1 nice -n 15 "$py" -B -m final_demo.render "$session/turn-002-d4b5" --out my-turn

# Select turns in edit order. Add --full for continuous source time, including waits.
OPENBLAS_NUM_THREADS=1 nice -n 15 "$py" -B -m final_demo.render "$session" \
    --turn turn-001-c6d4 --full --out my-continuous-turn

"$py" -B -m final_demo.verify final_demo/my-session
```

Replace the example paths with the operator's selected session and turn names. Repeat `--turn` to assemble a sequence. Each `--out` names a new directory under `final_demo/`. `--fps` defaults to 12. The local dependencies are the existing robot-calibration Python environment with OpenCV, Pillow, NumPy and SciPy, plus FFmpeg with libx264. No model inference, device access or live recorder hooks are needed.

Each export contains the MP4, an edit manifest (`edit.json`) and a frame-by-frame evidence index (`frames.jsonl`). The manifest lists cut boundaries, recorder ownership, the simulation URDF hash, and the request/result paths for primary plans, correction plans and preflight screens. The index maps each zero-based MP4 frame to source time, camera IDs, ACT observation/result, controller write, encoder sample and the check displayed. Within an excerpt the clock advances at real speed. The short edit holds the final recorded instant for one second so the outcome stays readable.

## How to read the replay

| On screen | Source and timing |
| --- | --- |
| Physical arm | The existing `VideoRecorder` stores Angetube side footage as MJPEG and writes each zero-based frame number to `frames.jsonl`. The renderer chooses the last read ending at or before the display clock, using `camera_setup.origin_monotonic + read_end_s`. A gap over 300 ms blanks the tile. Camera buffering and exposure latency are unknown. |
| Fixed and wrist inputs | `act_decision.frames` records each exact ID and relative capture timestamp. Both must match the corresponding camera index. These are reconstructions of the model inputs from the recorded, lossy source frames with the policy's 320 × 180 area resize. The colors shown are RGB. Inputs stay paired with the displayed decision even as the side footage advances. |
| ACT and release | `stage`, `intent` and shoulder delta are predictions. The height-aware release head logs its own intent, clearance height and margin, joined by observation time. The result appears only at its recorded emission time. A pending observation uses the recorded encoder sample to estimate the beginning of inference. Expired attempts without input IDs have blank tiles. Historical results expire on phase change or after eight seconds. |
| Motor activity | `command` records a normalized target and `automatic_jog_tap` records the joint and raw target of an applied tap. The logged goal register and present-position encoder reading appear separately. Feedback older than 300 ms is omitted from the pose. |
| Reconstructed pose | The replay converts `Present_Position` ticks using the recorded motor calibration and joint mapping, then runs the frozen SO-101 URDF's forward kinematics. The board grid uses the phase request's median bench registration and bench pitch. Green shows the measured five-joint arm chain. Gold shows the archived primary phase plan's endpoint, with its jaw target in ticks. The jaw is displayed numerically. Piece contact and slip are visible in the footage. |
| Concurrent checks | The feedback loop continues reading registers and checking cameras during ACT inference and planner work. The panel shows torque and status values from the logged read, stream freshness, recorded waits/resumes, the test-lift recheck and clearance, the height decision or the path fault. Individual polls can precede a guard failure. Phase plans have clearance results and waypoint counts but no monotonic worker start/finish records. Their endpoint is phase context. Exact planner runtime and unlogged guard outcomes remain unknown. |

In a shared session the renderer binds each later turn's registration frame ID **and** timestamp to the first turn's fixed-camera index. Each turn uses its own planner files. Time-bounded faults and board confirmations prevent the interrupted clamp from becoming part of the first move. For this fixture the final board checkpoint comes from a local operator.

The bench sources are [camera recording](../manipulation/controller/pickup_trial.py), [ACT inference and input selection](../manipulation/controller/e4_act.py), [phase planning, concurrent polling and height decisions](../manipulation/controller/supervised_transfer.py), [motor and event logging](../manipulation/controller/visual_controller.py), [register checks](../manipulation/controller/placement_guards.py) and [operator board confirmations](../bench_sessions/01_reference_and_demo/run.py). Reconstruction reuses the [joint calibration](../manipulation/calibration.py), [board registration](../robot_calibration/collection/start_registration.py) and [simulation kinematics](../simulation/runtime/reachability_eval/core.py).

## Fixture alignment

The operator's 33-second preview uses an earlier recording. It shows c6–d4 through board confirmation and the subsequent d4–b5 clamp stopping. The paths under `runs/` and `preview/` in these cards identify local archives. The clone includes a separate [seed-202 simulation video](../docs/assets/current-success-seed202-20261110.mp4).

The exported video is 1440 × 810 H.264, 400 frames at 12 fps. The verifier checked the side-camera selection across all 400 frames, the IDs and timestamps for displayed ACT results, and decoded the MP4 and original AVIs at ten decision or outcome checkpoints. At these checkpoints the largest mean absolute pixel difference for any camera tile was 2.43 on the 0–255 scale after resizing and codec loss. Host-time differences below are between the controller event and the first displayed sample in the corresponding excerpt. The local preview stores the checks in `preview/verification.json`.

| Recorded event | Host time (s) | MP4 frame | Display lag | Side ID | ACT fixed / wrist IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| c6–d4 pickup ACT requests close | 145127.104454 | 10 | 33.3 ms | 8632 | 7172 / 12324 |
| Clamp detected, jaw encoder 2088 ticks | 145153.179542 | 47 | 33.3 ms | 9023 | 7551 / 12962 |
| Placement ACT predicts hold | 145337.190826 | 190 | 33.3 ms | 11774 | 10036 / 17252 |
| Release height check selects open | 145380.179104 | 229 | 0.0 ms | 12418 | 10657 / 18427 |
| Release confirmed | 145386.484257 | 264 | 33.3 ms | 12513 | 10657 / 18427 |
| d4–b5 path check stops the clamp | 145991.211625 | 388 | 0.0 ms | 21529 | 19414 / 33215 |

At frame 229 the open-phase ACT prediction was **hold**, the height head selected **open** at an upper gap of 2.535 mm, and the first subsequent jaw tap was logged at 145380.290151 s with a target of 2082 ticks. At the second turn's fault the recorded jaw goal was 2083 and its encoder read 2088. That turn has no lift, release or final board confirmation. The operator’s source report is `runs/robot-calibration/session1-demo-bench-x7srivkc/RESULTS.md`.
