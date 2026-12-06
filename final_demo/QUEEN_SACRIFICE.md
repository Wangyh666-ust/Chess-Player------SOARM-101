# Queen-sacrifice bench rehearsal

**First check the actual setup with cameras only.** The queen on e7 is the only transfer that passed both offline motion checks. The fixed-camera projection predicts that the white rook on e1 obscures the d1 registration marker through all four pickups. No physical move or live camera test was performed for this report.

## Board and moves

The first game in [the demo PGN](mixed-piece-options.pgn) starts with White to move. The runner follows that PGN and checks both players' moves. Each White capture has a separate board check after the operator removes the Black piece.

| White turn | White transfer | Operator action before pickup | Black reply after landing | Offline motion screen |
| --- | --- | --- | --- | --- |
| 1 | Bishop d3 → c4, check | Leave c4 empty | Bishop b7 → d5 | Approach inverse kinematics rejected the target |
| 2 | Bishop c4 × d5, check | Remove the black bishop from d5 | King g8 → h8 | Pickup descent predicted an arm-to-bishop gap of −0.124 mm. The permitted minimum is −0.050 mm |
| 3 | Queen e7 → e8, check | Leave e8 empty | Rook a8 × e8 takes the queen | All eight nominal phases passed. The separate supervisor simulation retained the grip and landed 3.16 mm from center |
| 4 | Rook e1 × e8, checkmate | Remove the black rook from e8 | Game ends | Approach inverse kinematics rejected the target |

Each screen started independently from the six torque-off encoder readings and the board registration in [the archived preflight](../runs/robot-calibration/session1-demo-bench-lf1spyv5/turn-001-c6d4/preflight). The measured rank-1 playing edge was 124.4 mm from the arm base along board Y. Each moving piece was centered, with zero X/Y offset and +90° yaw. Each request included all surviving pieces after capture removal. The bishop, queen and rook profiles come from measured e4/f4 round trips. The intermediate boards and mate in the offline log come from the PGN. The four physical transfers have yet to be verified. [Turn plans and independent supervisor results](runs/queen-sacrifice-game-dec05)

To stage **turn 3 by itself**, use White Kg1, Qe7, Re1, Bd5, pawns a2/g2/h2 and Black Kh8, Qb2, Ra8, pawns a7/g7/h7. FEN for that turn is `r6k/p3Q1pp/8/3B4/8/8/Pq4PP/4R1K1 w - - 1 3`.

## Vision on the proposed board

The replay used 14 distinct fixed-camera exposures that had previously been accepted for another position, fixed IDs 8834 through 8848 with 8836 absent. Each was paired by recorder time with a wrist exposure. Both production chess grid locators recovered a valid grid on all 14 unmodified pairs. Re-decoding the compressed fixed recording passed the arm's per-frame alignment check on 13 of the 14 exposures. One lost base marker 22.

For each game position and each capture removal, centered 3D piece silhouettes were projected onto the real fixed image using its saved camera pose and lens. On the wrist view only the printed markers under occupied squares were masked. Both chess grid locators passed 14/14 pairs at each checkpoint. The modeled fixed view retained 4–6 board markers depending on the position, and the wrist view retained four. New neighboring-piece occlusion in the wrist view and actual piece labels need a real setup vote.

The arm requires all four anchors (1/e8, 4/h1, 5/d1, 8/c6), a separate board marker and both base markers (20, 22). **Zero of the 14 modeled frames passed arm registration at any pickup.** On the opening frame, projecting the e1 rook alone hid 5/d1. Removing the captured black rook for turn 4 exposes 1/e8 again, but the white rook still occupies e1. After mate d1 becomes visible and the white rook covers e8. [Per-frame detections](preview/queen-sacrifice-visibility.json) · [Annotated camera comparison](preview/queen-sacrifice-d1.png)

## Operator commands

Run from the repository root. Use a fresh output directory for each command. For the proposed queen test, stage the turn 3 position above and use the existing recognition service. This camera-only command compares all 64 square labels over five consecutive two-second votes and separately checks the fixed camera for 14 fresh registration samples. It saves the vote, any expected/observed mismatches, the fixed recording and registration result. On turns 2 and 4, clear the captured piece before using this pickup-position check.

```bash
py=.venv-robot-calibration/bin/python
vision=http://127.0.0.1:8765
"$py" -B -m final_demo.queen_sacrifice --check-setup "$vision" --turn 3 \
  --output final_demo/runs/queen-turn3-camera-check
```

For a hand-played rehearsal, start at the full PGN opening. This mode records the real board votes, prompts for the two capture removals and follows the line to mate. A different legal Black reply stops the rehearsal.

```bash
"$py" -B -m final_demo.queen_sacrifice --observe-line "$vision" \
  --output final_demo/runs/queen-line-vision
```

Once the actual position passes the camera check and the operator is ready for that transfer, the following **local bench command can energize the arm**. It prompts for readiness, takes a fresh passive measurement, runs the existing whole-transfer clearance screen and plans each phase from measured encoders. The operator confirms the lift and handles recovery. Board verification follows shutdown. The supervisor uses the piece-specific planner and existing contact checks. The knight ACT policies are outside this path. Omit `--turn 3` for the whole line after individual qualification. Each White move gets a separate supervised session and recording.

```bash
"$py" -B -m final_demo.queen_sacrifice --supervise-line "$vision" --turn 3 \
  --output final_demo/runs/queen-turn3-supervised
```

## Reproduce the offline checks

Historical replay logs record their original output paths under `runs/robot-calibration/`. The four archived `queen-sacrifice-*-dec05` output directories now live under `final_demo/runs/` with the same names.

Verification used the working checkout based on commit `e23003d` on 5 December 2026. All 26 selected game, mixed-piece runner and supervised-controller tests passed in the combined simulation/controller environment. [Verified four-turn replay](runs/queen-sacrifice-final-dec05/line.json)

The replay continues past a rejected move to screen the remaining PGN positions independently. Exit status 1 reports at least one blocked transfer. Both motion commands below produced that status for this fixture. The supervisory screen uses the simulation environment with the controller dependencies on its Python path.

```bash
py=.venv-robot-calibration/bin/python
fixture=runs/robot-calibration/session1-demo-bench-lf1spyv5
out=final_demo/runs/queen-line-new-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B -m final_demo.queen_sacrifice \
  --replay-from "$fixture/turn-001-c6d4/preflight" --output "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:.venv-robot-calibration/lib/python3.12/site-packages \
  .venv-control/bin/python -B -m final_demo.supervised_screen "$out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B -m final_demo.queen_sacrifice_vision \
  "$fixture/turn-001-c6d4" "$fixture/turn-002-d4b5/preflight/registration.json" \
  --output "$out/markers.json" --overlay "$out/opening-markers.png"
```
