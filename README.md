# SO-ARM101 Chess Player

An SO-ARM101 follower plays White against a human. Two cameras estimate the board, Stockfish selects a legal move, and a supervised controller plans a transfer from the measured arm pose. The operator removes captured pieces. The game checks the board after withdrawal before advancing its move history. The repository also contains a frozen PyBullet simulation that runs from known board states and recorded move lists.

## Paper and demo videos

Read [*Dual-View Chessboard State Recognition and Manipulation for an SO-ARM101 Robot*](docs/dual-view-chessboard-state-recognition-and-manipulation-for-an-so-arm101-robot.pdf) by Yuheng Wang, YiQi Lou and Enzo Dos Anjos.

Watch *The Chess Robot* (1:26) for an overview or *Transfer Study* (3:20) to follow the rook and knight transfers in detail. Both edits use game-camera footage from the physical demo. The wrist insets show separate recorded ACT trials, and the final board is reconstructed from the confirmed game score. [Download both videos](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/chess-robot-demos-v1)

## Try it offline

From a fresh clone, run these commands at the repository root with Python 3. No package installation, camera, model or arm is needed to verify and unpack the simulation inputs.

```sh
mkdir -p runs
python3 simulation/tools/portable_snapshot.py prepare --bundle simulation --out runs/control-workspace
```

Expect **383 files**, their manifest digest and a new `runs/control-workspace/materialization.json`. Use a new destination for another run. To load the virtual arm and 12 pieces, install the pinned control environment and continue at step 3 of the [simulation guide](simulation/README.md). The root `requirements.txt` installs the simulation dependencies.

On a checkout that includes `robot_calibration/`, this command runs the collector end to end using a mock shoulder joint. It writes 510 timestamped samples to `samples.jsonl` and a `metadata.json` in the fresh output directory.

```sh
python3 -m robot_calibration.collection.collect_robot_calibration \
  --backend mock --mode joint_response --joint shoulder_pan \
  --output runs/robot-calibration/mock-first
```

## From a board image to a verified move

| Directory | Entry point and responsibility |
| --- | --- |
| [recognition](recognition/README.md) | `vision_eval/aruco_live_service_v10.py` combines fixed and wrist camera detections on a marker-registered grid. The game consumes five consecutive two-second votes with labels for all 64 squares. A bilingual preview can review the same service. |
| [Synthetic dataset generator](vision_eval/photo_synthetic/README.md) | Stockfish generates legal positions. Blender renders paired fixed and wrist camera views with YOLO labels and checks their lighting and annotations. |
| [gameplay](gameplay/README.md) | `python -m gameplay.chess_game` matches labels to a python-chess board, sends supported legal roots to a Stockfish UCI executable and passes the selected move and occupied squares to the controller. Use a full FEN when resuming a game. |
| [manipulation](manipulation/README.md) | `controller/pick_and_place.py` builds the trial. Registration and the phase planner screen observation, pickup, carry, placement and withdrawal. The serial owner polls feedback between turns. This package also contains offline demonstration collection, episode indexing and Action Chunking Transformer (ACT) training and rollout. |
| [robot_calibration](robot_calibration/README.md) and [scripts](scripts) | Collect joint and camera measurements, fit the board and fingertip frames, and check a rig before motion. The jogger and measurement scripts launch the package entry points. |
| [simulation](simulation/README.md) | `tools/portable_snapshot.py` materializes the frozen runtime. Reviewed records drive its experiment gate. The newer `evaluation/` tools independently score recorded simulation episodes. |
| [bench_sessions](bench_sessions/README.md) and [final_demo](final_demo/README.md) | Numbered setups use the game and transfer controller for specific bench experiments. Demo tools rehearse scripted lines or render existing multi-camera recordings. |
| [artifacts](artifacts/control-20261110/README.md) and [docs](docs/index.html) | Audited simulation results, portability records, video and the project handoff. |

## Development and hardware environments

- **Game and controller tests.** Use Python 3.12 with `robot_calibration/requirements-offline.txt`. From that environment, `python -m manipulation.game_demo --compact-start` prints a four-ply setup and move list. The [gameplay guide](gameplay/README.md) shows a device-free test from camera votes through move selection. See the [complete offline test commands](robot_calibration/README.md#offline-tests).
- **Simulation and ACT.** Use the dedicated control environment for PyBullet and the pinned NumPy ABI. New policy development uses separate optional PyTorch or RL environments. Start with the [piece profile and controller extension guide](manipulation/README.md#extend-a-piece-profile-or-controller-phase).
- **Recognition.** The Ubuntu/V4L2 service needs a compatible 12-class YOLO checkpoint, its SHA-256, two reference frames and camera-specific configs. The service and preview have separate requirements. [Recognition setup](recognition/README.md) · [Deployed detector and offline check](recognition/MODEL.md)
- **Local operator.** Establish the follower ID, port, measured limits, camera modes, fits and scene survey. Install the pinned LeRobot SDK in the hardware environment and start with the passive six-joint read. On a commissioned bench, start recognition, check the scene, then start the game from the local terminal with its reviewed session, matching policy files and an installed Stockfish. The game currently uses the original bench's session and device defaults. [Calibration and passive check](robot_calibration/README.md#passive-check-and-what-to-save) · [Hardware handoff](robot_calibration/CODEX_ARM_HANDOFF.md) · [Game launch and required assets](gameplay/README.md)

## Recorded evidence

The October 23 recognition report documents the live two-camera preview with R1 and the held-out detector evaluation with R3. [English report](REAL_VISION.en.md) · [中文报告](REAL_VISION.md)

The November 10 simulation uses scanned pieces, 25.223 mm squares and native-contact holding. The clone includes the robot and collision geometry, three ten-action inputs, selected raw audits, the static previews and the seed-202 video. The handoff ZIP packages the simulation. The calibration guide records separate physical measurements and their scope. Raw bench videos, operator configurations, detector and ACT weights, training sets and generated run trees are local inputs. [Control handoff](CONTROL_HANDOFF.md) · [Handoff ZIP](docs/assets/control-handoff-20261110-v2.zip) · [Asset provenance](THIRD_PARTY.md) · [Physical validation](robot_calibration/README.md#what-has-been-validated)

[![Current SO-ARM101 ten-step simulation, seed 202](docs/assets/current-success-seed202-20261110.jpg)](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/#successful-game)

The approximately 96-second recorded replay shows all ten moves of the successful second session, including release, settling and checked home. Average playback is about 3.5×, with phase boundaries retained. It uses the current scanned models and native-contact controller; exporting the video adds no physics steps.

| Session | Complete / planned | Outcome |
| --- | ---: | --- |
| seed 101 | 0 / 10 | Queen placed/settled; post-release exit planning blocked |
| seed 202 | **10 / 10** | Complete with checked physical home after every action |
| seed 303 | 5 / 10 | Knight settled at 3.043 mm XY error, above the 3 mm criterion |

**15/30 complete actions, 17 simulated action starts, 13 unattempted; 1/3 complete games.** The remaining issues and possible tolerance revisions are documented without rescoring the baseline. See [portability validation](artifacts/control-20261110/PORTABILITY.md) for the separate Windows and Ubuntu/WSL static loading checks.
