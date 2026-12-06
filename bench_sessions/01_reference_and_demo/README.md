# Session 1 · Reference transfer and two-turn demo

Run each setup separately from the repository root. The reference checks whether the knight stays on b5 after both pads leave. The demo checks whether the arm can pick the knight back up where it landed on d4 and finish both White turns in one powered session. [Physical test plan, cases 3 and 14](../../docs/PHYSICAL_GAME_TESTS.md)

Both powered Session 1 setups load the December 4 knight pickup ACT and verify its SHA-256 before opening the arm port. The pickup decisions in the run log include the loaded model digest. [Checkpoint and fit](#archive-1)

## Two captures on the bench

On December 5 the arm completed **1. Nxd4 Qb5+ 2. Nxb5** in one powered session. It picked the knight up from c6, released it on d4, then picked it up there and released it upright on b5. The operator removed both captured pieces, played Black and confirmed the board after each withdrawal. The runner logged the draw by insufficient material and supported power-off. The operator archive contains `runs/robot-calibration/session1-demo-bench-lf1spyv5/RESULTS.md`. [Policy bundle used for the knight](../../manipulation/README.md#obtain-and-check-the-policies-offline)

## Board setups

| Part | Place on the board | What the operator does |
|---|---|---|
| `reference` | Only a white knight, centered on d4 facing rank 8. Leave b5 empty. | Keep the board still from the initial reading through pickup, lowering, release, withdrawal and the final reading. Review the side view for visible lift and upright release. |
| `demo` | White king a4, white knight c6 centered facing rank 8, black king h8, black queen b8 and black rook d4. White to move. FEN `1q5k/8/2N5/8/K2r4/8/8/8 w - - 0 1`. | Remove only the rook when prompted and clear your hand. After the arm returns to its observation pose and prompts for Black, play …Qb5+ from b8 and clear your hand. Remove only the queen when prompted. Leave the knight where the arm placed it on d4 for Nxb5. |

Use the reference board spacing. Measure the base origin to the rank-1 playing edge independently, save the setup photo and compare the ruler reading to the fresh registration. The archived reference screen reports 113.7 mm. Begin with an empty gripper, torque off, the arm supported in its actual starting pose, the path clear and motor power-off in reach. Check board/base marker visibility and the fixed, wrist and side views. The controller screens the route from all six encoders. [Hardware procedure](../../robot_calibration/AGENTS.md) · [Serial ownership and handoff](../../robot_calibration/CODEX_ARM_HANDOFF.md)

The square player measures its starting encoders, visits a registered board-relative observation pose, and approaches the source. After release it withdraws, then returns the empty gripper to that same view before asking for the board vote. Both observation legs keep the current jaw command. The first setup vote still precedes powered motion. The observation target comes from the fixed-pad position and wrist attitude measured in the twice-verified 2hljwhhm start. [Recorded reference pose](#archive-2)

## Offline commands

These commands use the installed simulation interpreter, calibration libraries, the bench-local Stockfish executable and saved local run archives. Each invocation prints a fresh run directory under `runs/robot-calibration/`.

```bash
runner=bench_sessions.01_reference_and_demo.run
PYTHONPATH=.:.venv-robot-calibration/lib/python3.12/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-control/bin/python -m "$runner" reference --replay
PYTHONPATH=.:.venv-robot-calibration/lib/python3.12/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-control/bin/python -m "$runner" demo --replay
```

- **Reference.** The ordinary transfer screen reads the R55 torque-off encoders and registration used for the R36 bench command. Inspect the eight manipulation phases plus `observe-start` and `observe-end` in `turn-001-d4b5/`. A separate regression starts from R37's measured and latched withdrawal pose. The withdrawal replay checks which joints receive commands and uses ideal feedback after the starting sample. See `r37-withdrawal.log`. The final b5 vote in this run uses fixture labels. [R36 bench command](#archive-3) · [R37 withdrawal replay](#archive-4)
- **Demo.** Stockfish selects both White moves. Eight fixture observations exercise the production five-window vote, the two removal waits, both pre-dispatch checks, Black's legal reply and the two post-withdrawal board checks. The screens use measured R34 registration fits and the first measured encoder sample. Turn two starts at turn one's **predicted** observation endpoint. Expect `turn-001-c6d4/`, `turn-002-d4b5/`, and a draw by insufficient material with final FEN `7k/8/8/1N6/K7/8/8/8 b - - 0 2`. [Two-turn fixture](#archive-5)

Both replays use recorded camera cadence and synthetic square labels. They exercise the board decisions and planner. Real contact, grip retention, detector accuracy, serial ownership under load and physical withdrawal require bench observation. The first physical baseline spans a power cycle. R36 picked up, lifted and carried the knight, then handed off during lowering. R37 resumed, lowered and released it upright, then handed off before the first withdrawal command. [R36 observation](#archive-6) · [R37 observation](#archive-7)

A later supervised d4→b5 run captured pickup through opening in one powered session. It stopped after 19 withdrawal taps when wrist flex moved one tick beyond the checked interval. It ended before the settled-board observation. The updated upward withdrawal has been checked offline from that release pose. [Physical run](#archive-8) · [Withdrawal replay results](#archive-9)

### Verified in this working tree

Both offline commands exited 0 on 2026-12-03 (working tree based on `e23003d`). The reference produced three five-window votes and eight clear phase plans from the archived encoder start. The R37 replay accepted its first elbow tap from 2103 to 2101 and completed the checked retreat. The demo produced eight five-window votes and two confirmed White moves. Both turns’ phase counts and six-joint endpoints matched the capture-line fixture, including exact continuity from the first withdrawal to the second approach. [Reference result](#archive-10) · [Withdrawal log](#archive-11) · [Demo moves](#archive-12) · [Demo result](#archive-13)

## Bench commands · local operator only

Use the reviewed arm, robot ID, calibration and camera devices from the bench command. Start the configured recognition service in its own environment as shown below, or use the existing configured service. It owns the wrist and fixed cameras and serves their native frames to the controller. The controller records the Angetube side camera directly. [Recognition setup](../../recognition/README.md) · [Production game setup](../../gameplay/README.md)

```bash
cd recognition
fixed=/dev/v4l/by-id/usb-CN02KX4NLG0004ABK00_USB_Camera_CN02KX4NLG0004ABK00-video-index0
wrist=/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0
CHESS_ARM_FIXED_DEVICE="$fixed" python vision_eval/aruco_live_service_v10.py \
  --camera-a "$wrist" --camera-b "$fixed" --host 127.0.0.1 --port 8765 --max-seconds 7200
```

At a separate local terminal in the repository root, launch the matching command **only when ready for that setup**. Launching with `--execute` authorizes the production startup. The first board reading must match the setup. Position and calibration checks, fresh registration, route screening, contact handling and supervised shutdown are owned by the existing controller.

**Reference**

```bash
.venv-robot-calibration/bin/python -m bench_sessions.01_reference_and_demo.run reference --execute
```

Wait for withdrawal, the return to the observation pose, the settled-board vote and the controller's supported shutdown before resetting the board.

If the cameras cannot reliably classify d4, the local operator can confirm the starting board by eye. Check that the only piece is a white knight centered on d4 facing rank 8, that the gripper is empty, and that the arm is supported with a clear path and motor power-off in reach. Keep the board and piece still through preflight.

```bash
.venv-robot-calibration/bin/python -m bench_sessions.01_reference_and_demo.run reference --execute --operator-confirmed-start
```

The flag records the starting setup in `operator-start.json` in place of both pre-motion piece votes. The runner still registers the board from live frames, screens the route from the encoders, uses the cameras for ACT and votes on the settled board after withdrawal. That vote goes in `votes.jsonl`.

For a withdrawal-only retry after a recorded release, leave the knight upright and free on b5, the jaws open and the board in its original registration. From the local operator terminal, use the turn directory that recorded the release. For example,

```bash
.venv-robot-calibration/bin/python -m bench_sessions.01_reference_and_demo.run reference --execute \
  --withdraw-from runs/robot-calibration/session1-reference-bench-uq4ev0xn/turn-001-d4b5
```

This mode checks for the lone white knight on b5 before startup and again after withdrawal. The ordinary two-camera vote needs valid grids in both views. The controller screens only withdrawal from fresh torque-off encoders, compares the new board registration with the release registration and rechecks the route from the powered hold. Look for a fresh `session1-reference-withdraw-bench-*/` directory and the `withdraw/` phase under its turn directory.

If the next tap's encoder sample ages past 100 ms before dispatch, look for `automatic_tap_feedback_refresh`. The current owner reads all six motors again while holding the existing goals. Placement rescores a changed pose before sending a tap. During a stopped square transfer, `shoulder_settling_warning` and `shoulder_hold_settled` report a bounded shoulder shift against the original hold goal. The terminal still owns supported shutdown. [Archived lowering and recovery replay](#archive-14)

If an arm encoder leaves a checked region, `checked_path_reread` records a second full register read at the same motor goals. During pickup alignment, free travel, lowering and withdrawal, `automatic_path_recheck` records a persistent offset under review. The owner monitors the latched hold while the planner checks the return path from the measured encoders. `automatic_path_recovered` means a fresh read passed and the phase can select its next tap. An unverified return, movement away during the check, or a hardware fault can still lead to supervised recovery. [Pickup stop replay and phase coverage](#archive-15)


After release, automatic withdrawal first tries repeated shoulder-minus taps to raise the open gripper to the existing transit height (56 mm above the board). A shoulder stroke follows an arc. The planner checks that it raises the tip, limits its horizontal excursion to 15 mm, and screens the stroke against the board, the released knight and any neighbors. When the shoulder alone cannot finish, it tries a 4 mm shoulder rise followed by a vertical lift, then a vertical lift from the release pose. Those alternatives use shoulder lift, elbow flex and wrist flex. Pan, wrist roll and jaw keep their latched goals.

The operator confirmed the knight stayed on b5 after 67 automatic shoulder taps in a full reference run. At the withdrawn pose, the wrist view lacked enough board geometry for the final vote. The runner now follows withdrawal with a separately screened return to the registered observation pose. That reference run ended before a camera vote from the observation pose. [Physical withdrawal and marker coverage](#archive-16)

Withdrawal allows up to 15 mm of modeled link displacement around the route wherever clearance permits. The board and released-piece margin is 0.50 mm. The neighbor margin is 3 mm. Before a tap, the controller includes one tick of cross-axis movement in each direction on all five arm encoders. When a local calculation is needed, it tries up to four additional ticks per side and checks the full range of joint positions against the geometry. A replan uses the same upward candidates from the fresh encoder readings. [Withdrawal checks and replay evidence](#archive-9)

At a withdrawal handoff the jogger opens in Wrist mode. When facing the front of the arm, **Your left −Y** requests a horizontal step to your left. Keep the button pressed while a new tap is being screened, or release it and tap again after the check. The owner continues reading the encoders while the planner checks the board, the modeled released piece and any registered neighbors. A rejected tap leaves the motor goals in place. Local checks are saved under `withdraw-jog-*` in the turn directory.

The gripper advances in screened taps of at most two ticks. If it reaches eight ticks of lead near the starting opening before enough measured travel, `automatic_jaw_breakaway_wait` holds the same goal for up to 10 seconds. Fresh feedback showing catch-up allows another checked tap. A persistent stall hands control to the jogger. Neither outcome confirms contact.

During pickup the controller sends the requested close in screened jaw taps and follows the measured response. ACT hold can still produce a closing tap. At the closing effort limit the controller sends the latched motor goal again and compares settled readings before and after that write. If the jaw closes farther, pickup continues. Matching loaded widths and ACT hold allow the 4 mm test lift. The wrist recording shows whether the piece rose with the pads.

Pickup requires three fresh readings within the demonstrated 3 mm grasp volume, including the combinations of joint positions the arm can reach as it settles. Once those readings and the open-pad clearance pass, clamp keeps the five arm goals latched. The controller checks the closing stroke against the board, knight and neighbors and sends only jaw taps. A four-tick wrist offset can pass this check. Jaw contact confirmation and the subsequent 4 mm test lift have separate checks. Each tap checks the board, knight and neighbor clearance for the encoder-to-command span. Placement uses center, height and heading at hover, then the estimated heights across the tilted base during descent. ACT must request opening within the release window (upper base at most 5 mm). The screened shoulder-down assist is available on a hold when the ACT tap cannot lower the base.

The historical audit covers 64 compatible archived starts and 39 recorded grasp checkpoints. It includes the first stationary hold and later wrist-roll stop from the most recent attempt. [Route screens, contact replays and physical evidence](#archive-17)

After clamp confirms contact, the controller keeps the jaw and elbow goals latched. While the piece is seated, it can move the other arm goals toward the measured encoders in small taps inside the verified grasp volume. It then screens the loaded shoulder stroke from the new readings. The commanded test lift is 4 mm. After the stroke, the controller reads the encoders and checks that the held piece clears the board by at least 2 mm throughout the span between the measured pose and the latched goals. The `automatic_test_lift_height` event records the encoder-derived pad rise. A stationary shoulder or an unverified clearance stops automatic motion. [Replay of the four-tick handoff](#archive-18)

During the lift, `automatic_test_lift_tap_recheck` means the next shoulder tap is still unsent. The owner rereads all six motors and checks the tap from the measured pose, including catch-up to the latched goal and possible shoulder overshoot. It checks smaller forward taps down to one tick if necessary. After each geometry check it rereads the motors before choosing a tap. Look for `automatic_test_lift_tap_cleared` followed by `automatic_jog_tap` for a command that went out. If no forward tap clears, `automatic_jogger_handoff` records the reason. [Replay of the one-tick pan shift](#archive-19)

The travel replay reached all 53 empty crossings, 20 loaded carries and two withdrawals under both immediate and delayed modeled feedback. Nine crossings and six carries matched the recorded commands and feedback through their endpoints. Placement centering reached the hover window from all 14 archived starts. At release, an ACT hold can now request the same checked, closed-jaw shoulder correction used during lowering. Opening requires an ACT open decision and two stable measured arm poses with the upper piece-base height at or below 5 mm. The latched goal is used to check clearance over possible motor travel. The two withdrawal archives contain zero and 11 automatic taps respectively before handoff. [Trial-by-trial results and remaining physical checks](#archive-20)

Offline contact checks used a recorded d4 start and ideal shaft response (2.65 mm maximum modeled grasp error), and reproduced all 15 recorded R37 shoulder assists with fresh clearance plans. The e4 archive contains six clear and six empty lifts. A separate supported-knight trial held its close goal for 600 samples but lost the piece when support eased. These observations motivate the local lift review. [e4 outcomes](#archive-21) · [Light-contact trial](#archive-22)

In the adjusted-pose bench retry, the shoulder goal advanced from 1826 to 1828 ticks and the encoder advanced from 1826 to 1830. The descent stopped before clamp. Recovery recorded the operator's power-off acknowledgement. The updated pickup check includes the accumulated goal and breakaway in the tap direction. A local collision check of this same recorded tap covered the shoulder through 1831 ticks. Physical execution of the revised tap remains unverified. [Bench result](#archive-23) · [Local clearance replay](#archive-24)

**Staged demo**

```bash
.venv-robot-calibration/bin/python -m bench_sessions.01_reference_and_demo.run demo --execute
```

The controller stays powered through Black's reply and the queen removal. It registers again and screens d4→b5 from the measured observation hold. A different Stockfish choice or Black reply stops the staged line before another transfer. Success requires the observed final position and the three-ply history to agree.

For a motion rehearsal while piece recognition is unavailable, the local operator can confirm each expected board by eye.

```bash
.venv-robot-calibration/bin/python -m bench_sessions.01_reference_and_demo.run demo --execute --operator-confirmed-demo
```

Press Enter at each prompt only after the actual board matches the displayed position and your hands are clear. S stops the bench run. The two captures, Black's reply and both post-withdrawal positions are recorded in `operator-boards.jsonl`. Live registration and ACT still use the cameras. The rehearsal verifies the draw using the operator observations.

## Read the run

- `result.json` identifies the part, mode, exit code and outcome. `votes.jsonl` records each 64-square vote with its five window records. The demo's `moves.jsonl` records the selected and confirmed White moves with FENs. Use the successive votes to see the removals and the Black reply.
- In a bench run the first turn directory owns the continuous `samples.jsonl`, `recovery.jsonl`, and fixed/wrist/Angetube recordings. Each turn has its own registration, preflight and phase data. A phase plan predicts motion. Use the time-aligned video, feedback, phase events and final vote together to credit a physical transfer. Mark an occluded lift or release unverified.
- **Handoff.** Look for `automatic_jogger_handoff` with its phase and reason in the first turn's `samples.jsonl`. The controller offers the local jogger and returns code 5 after handoff. S stops motion and J requests the jogger. Follow the current owner's support and power-off prompts. Record the last confirmed board, the physical board, the last measured encoders and any manual intervention. A screen rejection, stop, missing final vote or interrupted recording leaves the trial incomplete. Keep the run for review. [Recovery procedure](../../robot_calibration/CODEX_ARM_HANDOFF.md)

## Operator archive paths

These paths are relative to the operator’s checkout.

- <a id="archive-1"></a>Checkpoint and fit — `runs/manipulation/knight-pickup-dec04/output/fit.json`
- <a id="archive-2"></a>Recorded reference pose — `runs/robot-calibration/session1-reference-bench-2hljwhhm/turn-001-d4b5/preflight/pose.json`
- <a id="archive-3"></a>R36 bench command — `runs/robot-calibration/d4-b5-passive-r55/bench.sh`
- <a id="archive-4"></a>R37 withdrawal replay — `runs/manipulation/r37-withdrawal-replay/RESULTS.md`
- <a id="archive-5"></a>Two-turn fixture — `runs/manipulation/whole-game-replay-04/capture-line-a4/result.json`
- <a id="archive-6"></a>R36 observation — `runs/robot-calibration/d4-b5-powered-r36/RESULTS.md`
- <a id="archive-7"></a>R37 observation — `runs/robot-calibration/b5-placement-powered-r37/RESULTS.md`
- <a id="archive-8"></a>Physical run — `runs/robot-calibration/session1-reference-bench-uq4ev0xn/RESULTS.md`
- <a id="archive-9"></a>Withdrawal replay results — `runs/robot-calibration/vertical-withdraw-93ssi1sa/RESULTS.md`
- <a id="archive-10"></a>Reference result — `runs/robot-calibration/session1-reference-offline-replay-0b06n2w0/result.json`
- <a id="archive-11"></a>Withdrawal log — `runs/robot-calibration/session1-reference-offline-replay-0b06n2w0/r37-withdrawal.log`
- <a id="archive-12"></a>Demo moves — `runs/robot-calibration/session1-demo-offline-replay-z88dld91/moves.jsonl`
- <a id="archive-13"></a>Demo result — `runs/robot-calibration/session1-demo-offline-replay-z88dld91/result.json`
- <a id="archive-14"></a>Archived lowering and recovery replay — `runs/robot-calibration/feedback-refresh-gAgsor08/RESULTS.md`
- <a id="archive-15"></a>Pickup stop replay and phase coverage — `runs/robot-calibration/checked-path-recovery-uevJt8WJ/RESULTS.md`
- <a id="archive-16"></a>Physical withdrawal and marker coverage — `runs/robot-calibration/session1-reference-bench-7zya_3mk/RESULTS.md`
- <a id="archive-17"></a>Route screens, contact replays and physical evidence — `runs/robot-calibration/d4-b5-history-YahZ0kpL/RESULTS.md`
- <a id="archive-18"></a>Replay of the four-tick handoff — `runs/robot-calibration/measured-lift-NSHP6ooZ/RESULTS.md`
- <a id="archive-19"></a>Replay of the one-tick pan shift — `runs/robot-calibration/loaded-lift-recheck-8o4zgkED/RESULTS.md`
- <a id="archive-20"></a>Trial-by-trial results and remaining physical checks — `runs/robot-calibration/travel-placement-withdraw-fZ4pO038/RESULTS.md`
- <a id="archive-21"></a>e4 outcomes — `runs/robot-calibration/e4-validation-frozen-20261123-r1/replay/episodes.json`
- <a id="archive-22"></a>Light-contact trial — `runs/robot-calibration/gripper-hold-20261118/knight-supported-002/summary.json`
- <a id="archive-23"></a>Bench result — `runs/robot-calibration/session1-reference-bench-w6vala_q/result.json`
- <a id="archive-24"></a>Local clearance replay — `runs/robot-calibration/pickup-descent-fault-replay-5how5oei/tap/plan.json`
