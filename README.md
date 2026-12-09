# SO-ARM101 Chess Player

An SO-ARM101 follower plays White against a human. Two cameras estimate the board, Stockfish selects a legal move, and a supervised controller plans a transfer from the measured arm pose. The operator removes captured pieces. The game checks the board after withdrawal before advancing its move history. The repository also contains a frozen PyBullet simulation that runs from known board states and recorded move lists.

**[Project Showcase & Online Video](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/)** · **[Paper (PDF)](docs/dual-view-chessboard-state-recognition-and-manipulation-for-an-so-arm101-robot.pdf)** · **[Demo Videos Release](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/chess-robot-demos-v1)** · **[ACT Policies Release](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/act-policies-v1)** · **[Vision Detector Package](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/assets/soarm101_chess_vision_best.zip)**

## Paper and demo videos

Read [*Dual-View Chessboard State Recognition and Manipulation for an SO-ARM101 Robot*](docs/dual-view-chessboard-state-recognition-and-manipulation-for-an-so-arm101-robot.pdf) by Yuheng Wang, YiQi Lou and Enzo Dos Anjos.

| *The Chess Robot* — Physical Overview (1:26) | *Transfer Study* — Rook & Knight Study (3:20) |
| :---: | :---: |
| [![The Chess Robot — physical demo overview](docs/assets/demo-overview-poster.jpg)](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/#physical-demos) | [![Transfer Study — rook and knight transfers](docs/assets/demo-transfer-study-poster.jpg)](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/download/chess-robot-demos-v1/the-chess-robot-transfer-study.mp4) |
| Dual-camera recognition, Stockfish move selection, and supervised SO-ARM101 execution.<br>[Watch online](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/#physical-demos) · [Download 1080p MP4](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/download/chess-robot-demos-v1/the-chess-robot-short.mp4) | Detailed physical rook and knight transfers from pickup through carry, lowering, and placement.<br>[Download 1080p MP4](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/download/chess-robot-demos-v1/the-chess-robot-transfer-study.mp4) · [Release notes](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/chess-robot-demos-v1) |

## Try it offline

From a fresh clone, run these commands at the repository root with Python 3. No package installation, camera, model or arm is needed to verify and unpack the simulation inputs.

```sh
mkdir -p runs
python3 simulation/tools/portable_snapshot.py prepare --bundle simulation --out runs/control-workspace
```

Expect **383 files**, their manifest digest and a new `runs/control-workspace/materialization.json`. Use a new destination for another run. To load the virtual arm and 12 pieces, install the pinned control environment and continue at step 3 of the [simulation guide](simulation/README.md). The root `requirements.txt` installs the simulation dependencies.

To exercise the calibration recorder offline, run it with the mock shoulder joint. It writes 510 timestamped samples to `samples.jsonl` and a `metadata.json` in the fresh output directory.

```sh
python3 -m robot_calibration.collection.collect_robot_calibration \
  --backend mock --mode joint_response --joint shoulder_pan \
  --output runs/robot-calibration/mock-first
```

## How the arm plays a turn

1. The game combines five consecutive two-second camera votes into a board position. Stockfish chooses a legal White move the arm supports. For a capture, the operator removes the Black piece before the arm approaches.
2. The controller registers the board and base, reads all six joint encoders, and checks a route past the other pieces. A single process owns the serial port throughout pickup, lift, carry, lowering, release and withdrawal.
3. At contact, Action Chunking Transformer (ACT) policies use fixed and wrist camera frames and encoder state. The knight uses a pickup policy and a placement policy paired with a height-aware release check. In supervised ACT mode the other five pieces have jaw-only pickup policies. The rook also requires a release prediction after the operator confirms support. For the queen the prediction is logged for comparison. The operator authorizes opening for the queen, bishop, king and pawn.
4. The arm returns to its observation pose. The game records the White move once the observed board matches, then waits for Black. The scripted demo also supports explicit operator board confirmations. [Game and operator workflow](gameplay/README.md) · [Controller, policies and extension points](manipulation/README.md) · [Python demo and board setup](final_demo/README.md)

## Repository map

| Directory | Entry point and responsibility |
| --- | --- |
| [recognition](recognition/README.md) | `vision_eval/aruco_live_service_v10.py` combines fixed and wrist camera detections on a marker-registered grid. It serves square labels to the game and images to the bilingual preview. |
| [Synthetic dataset generator](vision_eval/photo_synthetic/README.md) | Stockfish generates legal positions. Blender renders paired fixed and wrist camera views with YOLO labels and checks their lighting and annotations. |
| [gameplay](gameplay/README.md) | `python -m gameplay.chess_game` matches labels to a python-chess board, asks Stockfish to choose among supported legal moves over UCI and passes the selected move and occupied squares to the controller. Use a full FEN when resuming a game. |
| [manipulation](manipulation/README.md) | `controller/pick_and_place.py` builds the trial. Registration and the phase planner screen observation, pickup, carry, placement and withdrawal. The serial owner polls feedback between turns. This package also contains offline demonstration collection, episode indexing and ACT training and rollout. |
| [robot_calibration](robot_calibration/README.md) and [scripts](scripts) | Collect joint and camera measurements, fit the board and fingertip frames, and check a rig before motion. The jogger and measurement scripts launch the package entry points. |
| [simulation](simulation/README.md) | `tools/portable_snapshot.py` materializes the frozen runtime. Reviewed records drive its experiment gate. The newer `evaluation/` tools independently score recorded simulation episodes. |
| [bench_sessions](bench_sessions/README.md) and [final_demo](final_demo/README.md) | Numbered setups use the game and transfer controller for specific bench experiments. Demo tools rehearse scripted lines or render existing multi-camera recordings. |
| [Simulation artifacts](artifacts/control-20261110/README.md) and [project page](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/) | Audited simulation results, portability records, video and the project handoff. |

## Development and hardware environments

- **Game and controller tests.** Use Python 3.12 with `robot_calibration/requirements-offline.txt`. From that environment, `python -m manipulation.game_demo --compact-start` prints a four-ply setup and move list. The [gameplay guide](gameplay/README.md) shows a device-free test from camera votes through move selection. See the [complete offline test commands](robot_calibration/README.md#offline-tests).
- **Simulation and ACT.** Use the dedicated control environment for PyBullet and the pinned NumPy ABI. New policy development uses separate optional PyTorch or RL environments. Start with the [piece profile and controller extension guide](manipulation/README.md#extend-a-piece-profile-or-controller-phase).
- **Recognition.** The Ubuntu/V4L2 service needs a compatible 12-class YOLO checkpoint, its SHA-256, two reference frames and camera-specific configs. The service and preview have separate requirements. [Recognition setup](recognition/README.md) · [Deployed detector and offline check](recognition/MODEL.md)
- **Local operator.** Establish the follower ID, port, measured limits, camera modes, fits and scene survey. Install the pinned LeRobot SDK in the hardware environment and start with the passive six-joint read. On a commissioned bench, start recognition, check the scene, then start the game from the local terminal with its reviewed session, matching policy files and an installed Stockfish. The game currently uses the original bench's session and device defaults. [Calibration and passive check](robot_calibration/README.md#passive-check-and-what-to-save) · [Hardware handoff](robot_calibration/CODEX_ARM_HANDOFF.md) · [Game launch and required assets](gameplay/README.md)

## Recorded evidence

| What you can inspect | What it demonstrates |
| --- | --- |
| [December 5 physical knight demo](bench_sessions/01_reference_and_demo/README.md#two-captures-on-the-bench) | In one powered session the arm played **1. Nxd4 Qb5+ 2. Nxb5**, including both pickups, releases and withdrawals. The operator played Black, removed the captured pieces and confirmed the boards by eye. The guide records the outcome. The raw session stays in the operator archive. |
| [Four-transfer knight and rook script](final_demo/KNIGHT_ROOK.md) · [g4–g8 carry report](final_demo/G4_G8_CARRY_REPLAY.md) | The compact scripted line passes its offline screens. The report follows a physical rook through carry to a stop during lowering. The clone includes the launcher and PGN. |
| [November 12 manual pickup recordings](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/chessarm-recordings-2026-11-12) | Download 23 trials with two camera views, joint telemetry, lift annotations and outcomes, including failed and interrupted attempts. |
| [November 10 simulation audit](artifacts/control-20261110/README.md) · [seed-202 replay video](docs/assets/current-success-seed202-20261110.mp4) · [portable handoff ZIP](docs/assets/control-handoff-20261110-v2.zip) | Three PyBullet sessions completed 0/10, 10/10 and 5/10 actions. The included video replays the ten completed moves of seed 202. |
| [October real-camera report](REAL_VISION.en.md) · [中文报告](REAL_VISION.md) | The live preview used R1. The held-out evaluation used the later R3 candidate. The reports include example images and training and evaluation records. |

**Model downloads.** The [ACT policy release](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/act-policies-v1) contains six pickup and two placement exports, the knight release head and an offline inference check. Download the deployed seed-0 vision detector package [`soarm101_chess_vision_best.zip`](https://wangyh666-ust.github.io/Chess-Player------SOARM-101/assets/soarm101_chess_vision_best.zip) (also bundled at [`docs/assets/soarm101_chess_vision_best.zip`](docs/assets/soarm101_chess_vision_best.zip)) and follow the [model card and reference-image check](recognition/MODEL.md). Each rig also needs its own calibration and camera configuration.
