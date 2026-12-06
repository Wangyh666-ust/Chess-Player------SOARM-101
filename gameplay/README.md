# Playing Black against the arm

The game entry point reads the recognition service's five consecutive two-second
board votes. Stockfish plays White and can choose a pawn, knight, bishop, rook,
queen or king. The arm executes single-piece moves, including en passant.
Castling and promotions require additional physical operations and are excluded
from White’s candidates. For a capture, the terminal names the Black piece and its
square. Remove that piece and clear your hand. Vision waits until all 64
squares match the expected pickup position. The White piece stays on its
source square until the arm moves it. The game records the completed capture
after withdrawal and board verification.

Set up White’s pieces centered, with knights facing rank 8. The game uses a
nominal board yaw of 0° for the other five profiles. The cameras identify
piece type, color and square. The pickup uses the knight's taught pad contacts
and measured jaw opening. Its placement uses the modeled knight base and orientation. The other five pieces
use their supervised pickup and placement profiles, including the visual lift
confirmation. Their whole-transfer simulation runs from the registered encoder pose.
The arm planner checks the route from the current encoders with the other pieces
in place. A position with no supported legal move ends automatic play.

## Try a turn with synthetic camera votes

From the repository root in the [offline test environment](../robot_calibration/README.md#offline-tests), run

```sh
python -m unittest gameplay.tests.test_chess_game.VisionGame.test_five_fresh_voting_windows_feed_the_square_controller -v
```

The test feeds two camera states and square labels through the production vote collector, advances its clock, and supplies a test engine that selects `d4b5`. It checks the resulting transfer request and neighbors. A real game needs an installed **Stockfish executable**. The Python `chess` package supplies the UCI client.

## Start a commissioned bench session

First follow the [calibration and passive read procedure](../robot_calibration/README.md#passive-check-and-what-to-save) and the [serial handoff](../robot_calibration/CODEX_ARM_HANDOFF.md). The launch below assumes the original bench configuration. The game CLI passes `SESSION` and `BENCH` from `manipulation/controller/pick_and_place.py`. Another rig must supply its own reviewed session and device mapping before using the game.

Both replay and execution read the session's hardware record, profile and limits. Registered planning also needs the board/base fit, fixed-tip fit, contact geometry and collision assets used by the planner. The operator supplies the follower's calibration and recovery settings and the local camera and simulation environments. Obtain the trained policies and release head from the [ACT release and offline check](../manipulation/README.md#obtain-and-check-the-policies-offline). The [piece-by-piece guide](../manipulation/README.md#what-act-controls) explains which supervised policies can authorize a jaw action. Example JSON with null values is a worksheet.

Install `robot_calibration/requirements-hardware.txt` and `robot_calibration/requirements-controller.txt` in the dedicated Python 3.12 hardware environment. The ACT path also imports PyTorch, NumPy and OpenCV there. The collision planner defaults to `.venv-control/bin/python` and includes the hardware environment's Python 3.12 site-packages in its import path. Use compatible interpreters and extension modules for that pairing. `CHESS_SIM_PYTHON` and `CALIBRATION_PYTHON_LIB` select those paths for a different installation. [Controller setup](../robot_calibration/VISUAL_CONTROLLER.md) · [Simulation setup](../simulation/README.md)

Start the configured recognition service from the recognition environment,
following [its setup instructions](../recognition/README.md). C1 is the wrist
camera and C2 is the fixed camera. The fixed camera supplies its native calibrated
1920×1080 frame to the arm and a 1280×720 image to recognition.

```bash
cd recognition
fixed=/dev/v4l/by-id/usb-CN02KX4NLG0004ABK00_USB_Camera_CN02KX4NLG0004ABK00-video-index0
wrist=/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0
CHESS_ARM_FIXED_DEVICE="$fixed" python vision_eval/aruco_live_service_v10.py \
  --camera-a "$wrist" --camera-b "$fixed" --host 127.0.0.1 --port 8765 --max-seconds 7200
```

From a local terminal in the repository root, running the following command
starts the game. Start with the arm supported, the path clear and power-off
accessible. Use a fresh output directory for each game.

```bash
.venv-robot-calibration/bin/python -m gameplay.chess_game \
  --vision-url http://127.0.0.1:8765 --output runs/robot-calibration/game-001 --execute
```

Use `--stockfish PATH` to select an installed UCI binary. For a resumed game,
use `--fen 'FULL FEN'` so the side to move, castling rights and en passant state
come from the game history. For a custom board without a FEN, White starts with
no castling or en passant rights.

The arm visits the registered observation pose before pickup and returns there
after withdrawal. Vision then checks the board and watches for Black's legal reply. The controller maintains its hold in the same powered session between
turns. The next White move runs through registration and the route screen
before pickup. The runner selects the transfer policy on each turn. S stops motion and J
requests the local jogger. The support and power-off acknowledgement remains
at shutdown and recovery. Each game logs its selected and observed moves in
`moves.jsonl`, phase plans by turn, and continuous camera/encoder recordings
under the first turn directory. Square transfers use the same fixed, wrist and
side camera reconnect handling for every piece. Registration waits for a new
set of 14 observations if the fixed stream reconnects. A move still requires
clearance for the registered board and current encoder position.

For device-free verification, substitute `--snapshot PATH --replay-from CAPTURE`
for `--execute`. The snapshot contains the recognition result's 64-square
`local` map and the capture contains `pose.json` and `registration.json`.
For a capture, supply a JSON array with the observation before removal
and the observation after removal, in that order.
This mode screens one selected move through the nominal transfer and both observation phases.

### Playing controller architecture

```mermaid
flowchart TD
    Cameras["Fixed and wrist cameras"] --> Vision["Recognition service + live_capture_budget.collect"]
    Vision -->|"64 square labels"| Game["chess_game.Game · legal board and turn history"]
    Game -->|"Position and supported legal moves via UCI"| Engine["Stockfish"]
    Engine -->|"Selected move"| Game
    Game -->|"On capture, name the piece and square"| Player["Player removes the captured piece"]
    Player -->|"Changed board"| Cameras
    Game -->|"Source, destination, observed occupants, setup yaw"| Move["pick_and_place.move_trial · transfer request"]
    Move --> Session["visual_controller · one powered session"]
    Cameras -->|"Native frames"| Registration["start_registration · board and base poses"]
    Registration --> Session
    Session --> Phases["supervised_transfer.run · observation, eight transfer phases, return to observation"]
    Phases <-->|"Current encoders, collision-checked routes"| Planner["supervised_transfer_plan · motion planner"]
    Phases <-->|"Knight pickup and release decisions"| ACT["e4_act · pickup and placement policies"]
    Phases <-->|"Other five pieces"| Profiles["Measured profiles · optional supervised jaw ACT and per-piece release checks"]
    Phases <-->|"Checked motor taps and feedback"| Arm["JogController + LeRobotArm"]
    Phases -->|"Hold at the observation pose for the next turn"| Game
```

The game calls `pick_and_place.run_trial` on the first turn. Later turns call
`supervised_transfer.run` on the same controller. During a player move,
capture removal or board reading, the serial owner continues polling feedback
at the observation pose. Each next route starts from the measured encoders.
