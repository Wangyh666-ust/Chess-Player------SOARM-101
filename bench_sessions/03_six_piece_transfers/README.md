# Session 3 · Six-piece transfers

The experimental runner uses the shared square-transfer controller for rook, queen, bishop, king and pawn trials. Each powered attempt registers the board and arm base and screens from measured encoders. Record the first failed phase for each shape. Use the [physical test plan](../../docs/PHYSICAL_GAME_TESTS.md) for the routes and contact measurements.

The knight has a separate [reference transfer and two-capture session](../01_reference_and_demo/README.md). Obtain the [model bundle and run its offline check](../../manipulation/README.md#obtain-and-check-the-policies-offline) before trying the policy replay. The recorded inputs for that replay come from the operator archive.

## Rook and queen pickup and placement

Start with a single white rook or queen centered on f4 at 90° board yaw and leave e4 empty. Use a separate attempt for the reverse direction, restaging on e4 with f4 empty. The setup sheet records both directions as independent trials. The f4 start has the better archived pickup result for both pieces. [Setup sheet](rook_queen.csv) · [Bench runner](rook_queen.py)

From the repository root, preview the board or replay the saved policies with all devices closed.

```bash
runner=bench_sessions.03_six_piece_transfers.rook_queen
.venv-robot-calibration/bin/python -m "$runner" rook preview
.venv-robot-calibration/bin/python -m "$runner" queen preview --source e4
.venv-robot-calibration/bin/python -m "$runner" rook replay
.venv-robot-calibration/bin/python -m "$runner" queen replay
```

| Held-out source pickup | Rook close recall | Queen close recall | Early closes, rook / queen |
|---|---:|---:|---|
| f4 | 12/12 | 13/15 | 2/3 and 3/3 |
| e4 | 0/18 | 0/13 | 0/2 and 0/3 |

Each cell represents a single pickup leg. The piece-specific pickup checkpoints also predicted hold at all four marked lifts. On separate rook recordings the rook candidate closed on 631/635 pre-close observations. The R16 release candidate opened on 4/6 demonstrated rook openings and 3/6 loaded holds. The earlier release model held on all 12. The queen archive has four loaded holds and four opening decisions, all used to train R16. R16 held correctly on all four holds and opened on two of four openings. The earlier release model held on all eight. Fresh queen release demonstrations are a priority. The replay checks each pickup prediction against the archived candidate output and reports both placement policies separately. A replay exit of zero means the replay ran to completion. [Pickup experiment](#archive-1)

### Collect an independent demonstration

Use the existing local jogger with the recognition service providing fixed and wrist frames and the Angetube side camera attached. Follow the same serial ownership, supported start, clear-path and accessible power-off procedure as the knight setup. The local operator confirms readiness and controls each jog. Run one command per independently staged trial. [Hardware procedure](../../robot_calibration/AGENTS.md) · [Knight camera setup](../01_reference_and_demo/README.md)

```bash
runner=bench_sessions.03_six_piece_transfers.rook_queen
.venv-robot-calibration/bin/python -m "$runner" rook record-demo
.venv-robot-calibration/bin/python -m "$runner" queen record-demo --source e4
```

Mark the start, ready-to-grip pose, visible lift, destination hover, supported release height, upright release and settled withdrawal in the recorder. Mark a missed grip, slip, drag or uncertain lift as a failed attempt at its actual phase. Follow the owner's recovery prompts before a reset. The command creates a fresh directory under `runs/robot-calibration/session3-*-demo-*`, saves the trial sheet fields and recorder status in `attempt.json`, and preserves timestamps, measured encoders, commands, markers and all three views under `recording/`. Credit a pickup only after visible separation and retention. Credit placement only after supported release, pad clearance and an upright settled piece. Keep a new recording reserved for evaluation before making training windows.

## Supervised ACT trials for all five pieces

The Session 3 runner creates an experimental session configuration with `supervised_piece_act` set to JSON `true`. The ordinary `pick_and_place(source, destination, *, position, yaw_deg, output, ...)` call still performs a complete transfer. It looks up the FEN symbol on the source square and uses the existing calibrated session by default. To opt in for a complete move, pass the experimental session file through its existing `session` argument. Only the Session 3 `pickup` command requests a stop at the test lift. [Shared move entry](../../manipulation/controller/pick_and_place.py) · [Policy selection](../../manipulation/controller/piece_act.py)

Stage one centered white piece on an otherwise empty board for each command. Yaw is the recorded piece orientation in board coordinates. The bench uses the Session 1 fixed and wrist camera service at `127.0.0.1:8765` and the Angetube side camera. Run from the repository root in the separately confirmed local operator session. Each invocation gets its own evidence directory. [Hardware procedure](../../robot_calibration/AGENTS.md)

```bash
py=.venv-robot-calibration/bin/python
runner=bench_sessions.03_six_piece_transfers.supervised
"$py" -m "$runner" pickup rook d4 d7 --yaw-deg 0
"$py" -m "$runner" pickup bishop d3 c4 --yaw-deg 0
"$py" -m "$runner" pickup pawn g4 g5 --yaw-deg 0
"$py" -m "$runner" transfer rook d4 d7 --yaw-deg 0
```

At the clamp prompt, confirm that both pads straddle the piece. Only a fresh close can issue the next screened jaw increment. Visually confirm that the piece is upright and off the board after the 4 mm lift. In a pickup-only trial the controller then enters its supported shutdown procedure. Support both arm and piece and follow the local recovery prompts before setting the piece down and restaging. In a full transfer the controller keeps the jaw latched through carry and lowering. Confirm support at the destination before release and verify the upright landing after withdrawal. Press S for a failed or uncertain observation.

For a **device-free registered screen**, add `--replay-from` with the capture directory. These commands exercise the registered queen and king setups even when the preflight blocks. The same suffix works on every pickup or transfer command above.

```bash
capture=runs/robot-calibration/profile-preflight-rerun-rARkP8uH/bishop-d3-live/capture
"$py" -m "$runner" pickup queen e7 e8 --yaw-deg 0 --replay-from "$capture"
"$py" -m "$runner" transfer queen e7 e8 --yaw-deg 0 --replay-from "$capture"
"$py" -m "$runner" pickup king f6 e6 --yaw-deg 0 --replay-from "$capture"
"$py" -m "$runner" transfer rook d4 d7 --yaw-deg 0 --replay-from "$capture"
```

After a failed or uncertain attempt, finish supported shutdown. To record a fresh manual example, restage the actual setup and run the matching `record-demo` command. The recorder retains the operator's phase markers and three camera views. The automatic trace and the manual demonstration have separate attempt directories.

```bash
"$py" -m "$runner" record-demo queen e7 e8 --yaw-deg 0
"$py" -m "$runner" record-demo king f6 e6 --yaw-deg 0
```

The pickup models control the jaw only. Rook uses the R16 release candidate at confirmed support. Queen logs the default placement ACT's prediction and the operator authorizes opening. Bishop, king and pawn use operator release. The attempt summary distinguishes verified pickup, verified ACT release, verified assisted release, first failure and operator outcome. The detailed trace retains the model digest, observations, encoders, decisions and tap targets. [Registered results and current blockers](#archive-2)

## Operator archive paths

These paths are relative to the operator’s checkout.

- <a id="archive-1"></a>Pickup experiment — `runs/remote/session1-five-piece-20261205-a/REPORT.md`
- <a id="archive-2"></a>Registered results and current blockers — `runs/manipulation/supervised-five-piece-act/RESULTS.md`
