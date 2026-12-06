# Supervised transfer trials

## Run one square-to-square move

From the repository root, this command screens the eight phases against the archived R36 bench setup. Choose a fresh output directory for each run.

```bash
.venv-robot-calibration/bin/python -m manipulation.controller.pick_and_place d4 b5 \
  --occupants d4=N --yaw-deg 90 --replay-from runs/robot-calibration/d4-b5-passive-r55 \
  --output /tmp/d4-b5-screen
```

For a supervised bench run, use `--execute` in place of `--replay-from DIRECTORY` and give a fresh recording directory. The defaults come from the R36 bench command. The callable takes the same board information. A caller holding a python-chess board can pass its pre-move position directly as a square-to-symbol mapping.

```python
import chess
from manipulation.controller.pick_and_place import pick_and_place

position = {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()}
status = pick_and_place("d4", "b5", position=position, yaw_deg=90,
                        output="runs/robot-calibration/knight-transfer-001")
```

The callable launches the calibration interpreter with the local terminal attached. The game layer selects the move and retains its board state. Include every occupied square, with an empty destination. Source yaw comes from the physical setup or calling layer. Neighbor collision meshes use the planner’s existing upright, default orientation. Optional `offset_mm=(x, y)` locates an off-center piece in board axes. The available contact profile covers the white knight facing rank 8. The planner uses its taught pad contact relative to the source square. Only the b5 knight hover uses the measured 2.2 mm file-axis correction. Other destinations use the nominal square center.

The live controller captures the fixed-camera board and base markers, reads all six encoders and screens the move with torque off. After screening it checks fresh registration, current encoders and all three camera feeds before seeding the hold. It plans each powered phase again from feedback. An empty crossing from across the board or a low pose uses the existing 10 mm spatial corridor with the source piece and listed neighbors present. At the pickup and placement handoffs the phase ranges below apply. On the archived calibration the rook-width opening window is 2186–2194 ticks. The knight contact check retains the repeatable loaded stop and its demonstrated maximum width of 2092 ticks. The 2088-tick jaw in the nominal screen comes from the R36 load measurement. The live test lift uses the measured contact and attachment.

A live return of 0 means the automatic phases completed. Status 3 means stopped, 4 means a failed check, and 5 means control passed to the jogger. Other nonzero exit codes indicate an input, startup or process error. The recording and operator observation establish the physical result. In replay mode, 0 means the nominal phase plans passed.

Run the archived regression with `.venv-robot-calibration/bin/python -m manipulation.controller.tests.replay_square_transfer`. It compares all eight d4-to-b5 waypoint sequences with the R36 passive screen, then checks d5-to-b6 with an occupied a8 from two registered starts. It also executes both empty approaches against idealized encoder feedback.

## Single-knight d4-to-b5 run

Start the white knight on d4 facing d5. In the supervised single-piece run, the planner turns the wrist while carrying the knight above b5. At the low hover it uses the held base center, height and heading to decide when to show the wrist image. Confirm that the base is centered on b5 and the nose points toward b6 before approving ACT lowering. The wrist check is included in `--d4-b5-move`.

At the separate opening prompt, verify that the knight is upright and supported. The placement policy combines its camera and encoder prediction with the planner's upper estimate of base height. The controller checks the release window and measured-to-command clearance before opening. Inspect the piece after withdrawal to confirm the final outcome. [R29 comparison and replay](../runs/manipulation/r29-b5-heading-replay/RESULTS.md)

| Phase | Accepted range or handoff |
| --- | --- |
| d4 approach | The open gripper can start descent from a checked hover within 10 mm of the target. |
| Pickup ACT | The measured and latched grasp poses must both be within 3 mm of the demonstrated grasp. The controller checks that the arm has settled. After a stationary reading the controller continues with screened one-tick nudges or another improving joint, rereading the encoders after each command. When no further tap fits, it holds the current goal and watches for movement. S stops the session. |
| Lift and carry | Inspect retention on the 4 mm test lift. The 10 mm free-travel corridor applies to the loaded carry after the test lift and the empty withdrawal after release. Pickup approach and descent, test lift, placement ACT and release use the R32 checks. Each command checks the measured pose, latched goal and potential catch-up motion against that corridor and the board and piece clearances. |
| Placement ACT | The planner centers the held base within 3 mm of the corrected b5 hover center, with the entire estimated base gap in 3–6 mm and the nose within 5° of b6. Confirm the wrist image at that hover. |
| Release | The estimated upper base height must be at most 3 mm and radial error at most 5 mm from nominal b5. The operator confirms support and the height-aware placement policy approves opening. |

R32’s stopped carry was replayed with the physical corridor. The R33 descent stop and restoration of R32 contact behavior are documented in the [R33 audit](../runs/robot-calibration/d4-b5-powered-r33/RESULTS.md). [Travel checks and replay](../runs/manipulation/r32-spatial-travel/RESULTS.md)

The full-move launcher verifies the R28 knight pickup checkpoint and the pairing of the placement ACT with the R29 height-aware release head before opening the serial port. [R30 correction and R29 handoff replay](../runs/manipulation/d4-r30-controller-audit/RESULTS.md)

## Four-move chess demo

```bash
scripts/supervised-transfer-trial --preview-game-demo
scripts/supervised-transfer-trial --game-demo
scripts/supervised-transfer-trial --game-demo --compact-start
```

Set up the displayed four-piece endgame once. Place the white king on a1, white knight on d4, black pawn on g6, and black king on h8. For the standard setup, face the knight toward the h-file. The line is **1. Nb5 g5 2. Nd6 g4**. The preceding move determines the next board position. Keep the other pieces on the board.

For the compact start, turn the centered d4 knight to face rank 8 along the d-file. This orientation gives the open pad more clearance during approach to the knight. Leave the arm supported with torque off and the gripper empty. The planner checks the route from the full measured pose and fresh board registration. The controller checks the live starting height and reviewed joint limits before energizing.

The compact opening move pauses above low descent and displays fresh fixed and wrist frames. Use the board arrows and the two views to check the open gap. If one pad is closer to the knight, select a shift of the jaws toward that pad in 0.5 mm steps, up to 3 mm, and select **Continue with checked plan**. The planner checks and executes the corrected open-jaw approach from the measured pose. Review both views again at the last checked pose and select **Continue low descent** when the pads clear the knight. Closing still requires the usual pickup confirmation.

Each move has a bench readiness confirmation and a pickup confirmation. At the first **Enter**, confirm the pictured board position, powered motor supply with torque off, arm support, an empty gripper, a clear path and accessible motor power-off. The controller registers the board and runs passive feasibility before energizing. The compact opening move also uses the paired camera review above. At the pickup pose, confirm the pads straddle the piece and the carry and placement area is clear. The controller then runs closure, the checked test lift, carry, placement and withdrawal. **S** can stop the run at any point.

At the supported shutdown prompt, support the arm, switch off motor power and press **P**. After a completed sequence the next move displays its expected board position at its first readiness prompt. Check that the previous piece is upright, released and within 5 mm before confirming readiness for the next move. `move-results.csv` records completed motion sequences and the execution mode. Score the landing from the recording. **J** is available as a fallback when automatic motion stops.

The game demo approaches directly from the measured start and crosses at 92 mm or higher with the elbow goal held. For the opening knight move from d4 to b5, it replans descent from the end of that crossing and goes directly to the elbow-set entry. For the other moves, the planner first checks a pickup hover raised 12 mm and aligned to the calibrated grasp offset. Registration, whole-arm clearance and fresh feedback gate the route.

The game demo blends lateral alignment into the first 6 mm of descent to avoid a separate elbow reversal at hover. The planner tries full three-tick jogger taps with the exact pickup endpoint, and checks the resulting path before it can execute. During descent the controller uses the tracking allowance certified for each waypoint. It settles before entering a narrower envelope and at the pickup pose before asking for permission to close.

The d4 knight pickup in the game demo shifts the tool 1.25 mm laterally to give the fixed pad more room. On the compact opening move, when reaching the pickup posture calls for decreasing elbow ticks, the planner first brings the tip to the 28 mm entry height using the shoulder and wrist while holding the elbow angle. It then sets the elbow above the knight and holds that goal through the final descent. Two full simulated transfers from archived registrations passed with this sequence. Physical descent with this sequence still needs verification. The registered preflight and live pickup both use this path and the same local offset.

For a stalled joint during clearance-checked empty-arm travel, the runner can try extra lead using the same bounded jogger taps. If the elbow still stalls and the last waypoint has enough shoulder clearance, the runner backs off the elbow goal, raises the wrist slightly, and tries the elbow again from that pose. The raised retry keeps sampling briefly when it reaches the tap limit, so late encoder progress can permit another bounded tap. The back-off and shoulder commands leave three ticks of room for overshoot inside the checked envelope. Once the elbow is within the next waypoint's certified tracking allowance, the runner restores the shoulder inside the current clearance envelope before continuing. This correction is limited to one attempt per phase.

The automatic transfer sizes the empty jaws before travelling and uses the same opening threshold when releasing. The recorded rook's widest ring is 15 mm. At 5 mm back from the taped fixed tip, the threshold is 17 mm and the command cap is 18 mm. On the current calibration these are 2186 and 2194 ticks. The controller reads the encoder between taps, stops opening in range and narrows an oversized starting gap while the arm is stationary. Align the fixed finger beside the piece before descent. Opening moves only the opposite finger. Neighbour clearance depends on the entire gripper and its route. [Piece measurements](../robot_calibration/configs/physical_measurements.json) · [Taped-pad calibration](../runs/robot-calibration/calibration-delivery-20261119/post-reseat-held-out-gap-check.json)

Using the archived d4-to-b5 registration, all eight nominal phases passed the empty-board geometry screen with that cap and a straight-up withdrawal. At the modeled d4 grasp pose, shifting the knight 2 mm toward the fixed pad left 4.45 mm of modeled clearance on that side. Separate screens with a rook on c4 or e4 during descent, or on a5 or c5 during release, each fell below the 3 mm neighbour margin. These checks cover those specific poses and squares. The narrower opening still needs physical validation. [Archived starting pose and registration](../runs/robot-calibration/d4-b5-passive-r3/)

If the descent elbow reaches its tracking limit inside a verified clearance box, the runner holds its goals and keeps sampling. **Enter** resumes after settling. **J** selects the guarded jogger on the same connection. **S**, loss of verified feedback, excessive drift or a 60-second pause timeout enters supervised recovery. A jogger takeover is recorded as assisted.

During takeover, hold the elbow button to move continuously. If the commanded elbow goal is already eight ticks ahead of the measured position, the panel displays both values and waits. Each fresh encoder increment permits at most the corresponding additional command within the same allowance. Releasing the button cancels the wait. A blocked single tap expires. A persistent wait with stationary encoders indicates a tracking stall at that posture.

At the pickup confirmation, the controller holds the current motor goals while checking feedback and drift. It plans closure from the measured pose after **Enter**. During closure, it takes up jaw backlash with bounded taps and requires measured jaw travel before a stable stop can start the test lift. The controller aligns the arm goals to the measured grasp pose before requesting the lift plan. A tracking or feedback fault still stops motion.

## Supported wrist check

```bash
scripts/supervised-transfer-trial 1 --check-wrist
```

Remove the knight from d4, leave the gripper empty, and keep the board and base in place. Support the arm near the recorded descent stop with torque off. Keep the catch support clear of the wrist sweep and motor power-off within reach. The command prints the reference and verifies the live board registration and encoder pose before energizing. After powered hold verification, **Enter** authorizes the two wrist taps, with goals of 2787 and 2784 ticks. **S** stops. After the check, follow the supported power-off prompt. The output directory contains `wrist-check.json`, both videos, the full encoder trace, and the recovery log. The report distinguishes reaching 2784 from settling within the transfer's three-tick allowance.

## Selected transfer trials

Run from the checkout root in a local graphical terminal.

```bash
scripts/supervised-transfer-trial 1 --interactive
scripts/supervised-transfer-trial --all
```

The first command stops after Trial 1. The second opens all 12 selected setups one at a time. Use `--all 7` to start at Trial 7. [Selected trial sheet](../runs/manipulation/supervised-transfer-selection-r1/physical-trials.csv) · [Operator guide](../robot_calibration/ARM_OPERATOR_GUIDE.md)

1. Set out the listed piece and neighbours. With the gripper empty and the arm supported, press **Enter** to capture fresh board and arm-base markers, read the encoders and simulate the transfer. The simulation uses the registered board, calibrated wrist limits and full board collision geometry.
2. After a pass, **Enter** selects supervised automatic motion. Confirm readiness at the next prompt with the arm supported, a clear path and the power switch accessible. The controller captures registration again before energizing. **J** chooses the guarded manual jogger. **R** repeats the preflight and **S** stops.
3. During the automatic run, a separate **Enter** starts each phase after planning from the current encoders. Approve the approach, pickup descent, closing and the 4 mm test lift. Before approving carry, verify that the piece is upright, actually between the pads and clear of the board. Approve lowering, opening, withdrawal and final review separately. The arm holds between prompts. At a verified tracking pause, **J** takes over on the same connection. At other prompts, **J** or **F** requests the jogger after recovery. **S** stops.
4. Support the arm and any held piece and physically switch off motor power. Press **P** when prompted to finish recovery. After safe closure, **Enter** accepts the completed recording and advances. **R** repeats the current trial with new registration. A failed or stopped attempt stays on the current number.
5. In the jogger, **Enter** marks the observed phases and the existing buttons or terminal keys stop the session. For same-connection takeover, mark the current pose and continue from there. A joint tap can shorten to fit the available tracking allowance. If no ticks remain in that direction, the jogger holds and shows the measured encoder value and the current goal. For fallback after recovery, restore the listed setup before confirming the jogger's start prompt.

Each attempt is under `runs/robot-calibration/supervised-transfers-*`. Automatic recordings preserve both cameras, live encoder and goal feedback, checked phase plans, confirmation events, and the recovery log. A grip confirmation is the operator's visual check. The embedded model uses the specified source pose and closure encoders to estimate the held envelope. It checks that envelope against the registered board and listed neighbours. The operator checks actual piece alignment, grip, release and unmodeled fixtures. Score the 5 mm landing tolerance from the settled recordings.

The closing goal bounds come from the archived loaded-pad trials and the supervised knight lift. The planner caps closing at those goals and requires a repeatable jaw stop before the test lift. Registration estimates planar translation and yaw at the measured board height. If the board or arm base moves after the trial begins, stop and register again.

Every automatic motor command uses the same single-joint tap handler as the jogger buttons. The planner checks the intermediate poses in the order the taps will execute. During the empty approach, taps are at most three encoder ticks, about the jogger's default quarter degree. Where clearance permits, the runner uses the six- or eight-tick envelope certified for that waypoint. The planner can also verify eight ticks on the joint being tapped while requiring the other arm joints to remain within three. A correction stays within the certified envelope and the motor tracking guard. At pickup hover, the arm must still settle within three ticks before the operator can approve descent. Trial 1 uses a pickup hover 10 mm above its nominal hover for clearance during settling.

Trial 1 now crosses to c4 at 92 mm when that path clears. Its alternative is 75 mm. The 56 mm crossing reached the posture where the elbow stalled in the bench run, so it was removed from this trial's bench options.

From the crossing to the high pickup hover, Trial 1 interpolates the calibrated joint angles to avoid reversing the elbow near the hover. Both preflight and automatic approach check this segment for clearance. Descent still requires a separate confirmation from the measured hover. If tracking falls outside the checked range or fails to settle, the controller cancels the trajectory and requests a supervised hold from the current encoders. A joint drifting from that hold requires operator intervention.

The Trial 1 pawn hover uses the height and pitch from three video-confirmed rank-4 pawn pickups in `manual-piece-round-trips-1795689132735695362`. The fixed-tip lateral offset includes a local adjustment from the c4 hover camera review. At the hover, use both views to check that the open pads straddle the pawn before approving descent. Press **J** if alignment is visibly off.

On the upper part of the Trial 1 descent, a waypoint with a checked clearance envelope allows a correction of up to two ticks while the planner holds that waypoint. The controller restores the planned goal and verifies the three-tick settle before advancing. Waypoints without the clearance envelope use the original settle check.

The preflight prints the measured fixed-fingertip coordinates and elbow ticks. For the pawn reference, automatic startup requires a measured height of at least 75 mm. That is the lowest supported crossing height for this setup. The startup reads a fresh pose and verifies the same floor before energizing. Use `--preflight-live` to check the start while the arm is passive.

## Check the Trial 1 elbow hold

```bash
scripts/supervised-transfer-trial 1 --check-elbow-hold
```

Clear the board and empty the gripper. With torque off and the arm mechanically supported, set up near the old c4 approach stop, with the fixed tip about 34 mm above the board. The command prints the six reference encoder readings and requires every measured joint to be within eight ticks. The transfer itself still starts high. Keep a catch support under the arm and motor power-off accessible.

The first **Enter** authorizes registration, startup checks and energizing at the measured pose. After **Powered hold verified**, let the arm bear its own weight with the catch support still underneath and clear of the arm. With hands clear, press **Enter** for five seconds of feedback. No approach, pickup or other trajectory runs. **S** stops. At the recovery prompt, support the arm, physically switch off motor power, then press **P**.

Use the final **PASS** and `hold-check.json` in `runs/robot-calibration/trial1-elbow-hold-*` as the static result. The check uses the configured two-tick drift limit and verifies feedback during recovery. A static pass leaves dynamic approach tracking to the supervised trial. Set up the pawn and high start again before running Trial 1 separately.

## Individual commands

```bash
scripts/supervised-transfer-trial 2
scripts/supervised-transfer-trial 2 --preflight-live
scripts/supervised-transfer-trial 2 --record
scripts/supervised-transfer-trial 1 --check-auto
```

The first command previews the black knight c4→g4 setup with devices closed. `--preflight-live` captures passive registration and simulates the numbered trial. `--record` starts the standalone manual recorder. `--check-auto` audits the archived Trial 1 trace at its original registration. The older registration showed a 1.15 mm modeled shoulder overlap at the surround. The fresh bench snapshot is checked independently. [Simulation clearance assumptions](../runs/manipulation/board-clearance-wrist-r3/README.md)

The launcher defaults to the existing bench session and devices. Override `CHESS_ARM_PORT`, `CHESS_ARM_ROBOT_ID`, `CHESS_ARM_SESSION`, `CHESS_FIXED_CAMERA`, or `CHESS_WRIST_CAMERA` if a device path or session changes.
