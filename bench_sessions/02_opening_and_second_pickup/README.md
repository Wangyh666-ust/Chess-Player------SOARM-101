# Session 2 · Opening and second pickup

Use all 32 opening pieces. Compare a normally centered g1→f3 with the staged g1→f3 at the same measured spacing. If the arm places the knight on f3 and returns to the observation pose, leave the knight exactly where it landed, let Black play e7→e5, and screen f3→d4 in the same hold. Screen b1→c3 separately with the a1 rook, c1 bishop and opening pawns present.

## Start here offline

From the repository root, the unit tests run in the [offline environment](../../robot_calibration/README.md#offline-tests). The second command replays the operator’s archived R36 inputs and starts the Bullet planner for each phase. Both commands run with the devices closed.

```bash
PY=.venv-robot-calibration/bin/python
S2=bench_sessions.02_opening_and_second_pickup
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m unittest "$S2.test_workflow" -v
"$PY" -m "$S2.run" archive --output "runs/robot-calibration/s2-archive-$(date +%s%N)"
```

The [verified replay](#archive-1) starts at the six R36 measured encoders. R36 registered **113.8 mm** from the base origin to the rank-1 playing edge. Translating its 14 fits by 40 mm along board +Y gives **153.8 mm**. The second value is a virtual registration. The R36 images depict the first installation. The known legal board supplies occupancy and the e7→e5 reply. Subsequent replay poses assume exact tracking, including the nominal 2088-tick loaded feedback. The archive runner recomputes pickup and delivery and feeds its own final withdrawal goal to the two second-turn screens. Three arm joints differed by one tick from the archived prototype endpoint. [Encoder comparison](#archive-2)

| Current-controller screen | First result |
|---|---|
| Full centered g1, R36 registration | Approach IK rejected. |
| Full centered g1, translated registration | Descent reached 2.989 mm at the f1 bishop against the 3 mm minimum. |
| Staged g1, refined posture, 17.95 and 14.10 mm | Both screened through pickup and carry. Both stopped during lowering at f3, with modeled held-piece/board gap −0.308 mm against the current −0.300 mm floor. |
| Staged g1, raised posture, 14.10 mm | All eight nominal phases passed through withdrawal. |
| f3→d4 after Nf3 e5, from that withdrawal goal | Closest modeled grasp error was 4.547 mm against the 3 mm limit. |
| Separate b1→c3 on the same board and from the same goal | Descent came within 2.932 mm of the a1 rook against the 3 mm neighbor minimum. |

**Jaw comparison.** At 5 mm pad depth the archive maps 2194 ticks to 17.95 mm and 2160 ticks to 14.10 mm. With the *same refined posture* and 5/4/1 mm staging, nominal bishop/rook minima were 4.71/5.94 mm wide and 4.71/9.44 mm narrow. Contact physics measured 13.14° tilt wide and 14.79° narrow, over the 14° limit in the narrow case. The *raised* narrow posture gave 12.80° tilt and 3.59 mm visible-in-model base clearance. Physics ended after the test lift. The 11.83 and 9.00 mm openings intersected the target in descent. These comparisons do not supply a measured physical opening interval, lift or landing. [Staged trials](#archive-3) · [Spacing sweep](#archive-4) · [Original two-turn replay](#archive-5)

## Set up the board and measurement record

1. Obtain the Session 1 run path, reviewed session/profile/limits, device IDs and camera modes, ruler photograph and registered distance, board/base marker visibility and timing, known-board votes and encoder/phase recordings. The reference pickup, release and withdrawal footage makes a useful physical comparison. Record any change to the pads or jaw calibration. A successful Session 1 transfer is **not a dependency** of the Session 2 screen.
2. Start with the normal full opening. Record the original spacing if comparing installations. At the proposed spacing, measure **from the calibrated arm-base origin to the playing edge of rank 1, perpendicular to the edge along board +Y**. Exclude the frame or table edge. Photograph the ruler, axes, four corners and rank 8. Register again after each board/base/fixed-camera move. Keep a separate centered capture at the proposed spacing so that the layout comparison holds distance constant.
3. For staging, aim for the f1 bishop 5 mm toward e1, h1 rook 4 mm toward the h-file edge, and g1 knight 1 mm toward f1 facing rank 8. Record actual base centers and headings. Confirm all remaining occupants, including pawns, and the empty destination. Photograph the fixed, wrist and side views with a scale. A recognition vote gives squares and symbols. The survey supplies sub-square geometry.
4. Copy the appropriate [survey forms](surveys/) to the trial evidence directory. Each `poses_mm_deg` value is `[X offset mm, Y offset mm, yaw deg]` relative to the square center. Positive X points to h, positive Y to rank 8. The supported source heading is +90°. Add every neighbor offset or heading that differs from its centered, zero-yaw collision mesh. Use the actual asymmetric piece orientation where it matters. Set `remaining_poses_verified` after inspecting the rest. An unresolved f3 heading or a landing outside the supported grasp ends the powered comparison. Save it as found.
5. For staged pickup, independently measure the inside jaw gap 5 mm back from the extreme fixed tip and pair it with the gripper encoder. Supply two distinct measured endpoint ticks in increasing order and their measured gaps, the uncertainty in mm, and the comparison target (`14.1` or `17.95`). Both endpoint measurements must agree with the intended width within the stated uncertainty. Leave the survey incomplete if only the archive's single simulated tick is available. The live controller requires an interval for sizing and feedback. Use `raised` for the selected 14.1 mm candidate. Use `refined` on both surveys for the controlled width comparison.
6. Fill `ruler_edge_mm` and `evidence` with paths to the actual ruler, pad-depth, piece-pose and measurement records. Relative paths resolve beside the survey JSON. For `landing.json`, absolute evidence paths also work after moving the file. Preserve side imagery even if it is occluded and label the unresolved contact or gap.

## Operator commands

Run these commands locally under the [arm instructions](../../robot_calibration/AGENTS.md) and [handoff procedure](../../robot_calibration/CODEX_ARM_HANDOFF.md). Start the ordinary [recognition service](../../gameplay/README.md#playing-black-against-the-arm) in its recognition environment. It owns C1/wrist and C2/fixed and serves the native arm frames. The bench controller owns the separate side camera. Confirm the local port, robot ID, camera modes, reviewed session and recording space. Only one process may own the arm bus.

In the operator terminal (from the repository root):

```bash
PY=.venv-robot-calibration/bin/python
S2=bench_sessions.02_opening_and_second_pickup
RUN="runs/robot-calibration/s2-opening-$(date +%s%N)"
df -h runs/robot-calibration
mkdir -p "$RUN/measurements"
cp bench_sessions/02_opening_and_second_pickup/surveys/*.json "$RUN/measurements/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Budget recording space before capture. The archived R36 fixed, wrist and side streams together occupy about 1.6 GiB. If using a separate recording volume, set `RUN` to a new directory there.

**Centered control, torque off.** Keep the supported arm stationary. Capture both camera streams and 14 fresh registration samples between two five-window board observations. Write the actual survey in `$RUN/measurements/centered.json`. Read the startup edge distance alongside the independent ruler value. Then screen the saved data.

```bash
"$PY" -m "$S2.run" capture --move g1f3 --output "$RUN/centered"
"$PY" -m "$S2.run" screen --survey "$RUN/measurements/centered.json" \
  --capture "$RUN/centered/capture" --snapshot "$RUN/centered/snapshot.json" \
  --output "$RUN/centered-screen"
```

**Staged opening, torque off.** Stage the pieces, refresh the photographs, survey and registration. Repeat the passive capture if any measured setup changes. `screen` returns 0 for nominal acceptance and 2 for a rejection or bad input. Each trial requires a fresh output directory. To compare widths on the same captured setup, repeat the screen into separate directories with the two measured refined-posture surveys. Use a new capture if the arm, board or pieces move.

```bash
"$PY" -m "$S2.run" capture --move g1f3 --output "$RUN/staged"
"$PY" -m "$S2.run" screen --survey "$RUN/measurements/staged.json" \
  --capture "$RUN/staged/capture" --snapshot "$RUN/staged/snapshot.json" \
  --output "$RUN/staged-screen"
```

**Staged line, local operator only.** A complete measured setup and acceptance of its full route are prerequisites for a powered trial. The local operator invokes the next command to confirm readiness for this experiment, with the arm supported, hands and path clear and power-off accessible. A new live preflight reads the actual board, all six encoders and fresh markers. The normal controller retains the phase checks, ACT contact and release decisions, clearance envelopes, re-registration, stop, jogger and supervised recovery.

```bash
"$PY" -m "$S2.run" bench --execute --survey "$RUN/measurements/staged.json" \
  --output "$RUN/live"
```

Watch pad alignment, tilt, board separation, neighbor displacement and detachment through withdrawal. Have Black move e7→e5. Leave the f3 knight untouched. From the imagery measure its as-landed X/Y/yaw, the e5 pawn and the staged neighbors. Record that setup in the landing form. The runner verifies the White move and Black reply with the usual five-window observer. When it prints the invitation, publish the *completed* survey from a second terminal. Set `RUN` there to the same run path. Keeping the temporary file in the destination directory makes publication atomic.

```bash
cp "$RUN/measurements/landing.json" "$RUN/live/landing.tmp"
mv "$RUN/live/landing.tmp" "$RUN/live/landing.json"
```

While waiting, the normal controller polls the observation hold. It registers at f3, takes the six **measured** encoder values from that hold and screens f3→d4. It independently checks the board and registration again before starting an accepted move. The selected g1 jaw window and wrist posture end at the first pickup. A failed second screen or unsupported heading is a recorded result. Follow the local stop/handover prompts. Record manual completion or recentering as intervention. Only the operator confirms support and power removal in recovery.

**Separate b1 comparator.** Keep the a1 rook, c1 bishop and opening pawns present. For the closest paired comparison after Nf3 e5, use the saved turn-two preflight and its observed board. Fill `b1.json` for that layout, including the untouched f3 knight, f1/h1 and e5. This command can run after the arm session ends.

```bash
"$PY" -m "$S2.run" screen --after-reply --survey "$RUN/measurements/b1.json" \
  --capture "$RUN/live/turn-002-f3d4/preflight" --snapshot "$RUN/live/before-2.json" \
  --output "$RUN/b1-paired-screen"
```

If g1 never moved, the paired hold does not exist. Still run an independent b1 comparison on the full opening, identifying its own measured start. For an explicitly chosen powered b1 check, only after an accepted measured screen, use the last command in this block. Use `--after-reply` on capture, screen and bench instead if the physical board is actually the post-e5 position.

```bash
"$PY" -m "$S2.run" capture --move b1c3 --output "$RUN/b1"
"$PY" -m "$S2.run" screen --survey "$RUN/measurements/b1.json" \
  --capture "$RUN/b1/capture" --snapshot "$RUN/b1/snapshot.json" --output "$RUN/b1-screen"
```

The local operator can invoke the separate powered b1 check after reviewing acceptance.

```bash
"$PY" -m "$S2.run" bench --execute --survey "$RUN/measurements/b1.json" --output "$RUN/b1-live"
```

## Read the evidence

- `version.json` records Git HEAD and hashes of the working controller and runner. A screen's `result.json` contains the exact FEN, sub-square survey and references, measured or ideal start provenance, registration distance, plan paths, first rejected phase and reason. Each phase retains `request.json`, `plan.json` and `planner.log`. A collision gives the first blocking pair, modeled sample ticks and gap/limit. An approach IK failure can end before any candidate sample exists. A descent outside the taught range also writes `descend/grasp-miss.json` with the closest modeled pose and error.
- The live run keeps all board votes in `observations.jsonl`, the verified choice snapshots in `before-1.json` and `before-2.json`, surveys, and the normal selected/observed `moves.jsonl` events. Turn one's directory owns the continuous camera, encoder and command logs; subsequent turns own their preflight and phase files. `live/result.json` links route evidence and records measured withdrawal events with frame IDs when available. Compare the measured `observe-end` event in `observation_holds` to the next preflight's `observe-start` input. Encoder feedback can change during the hold.
- Pair trials by installation, measured ruler/registered distance, occupancy, source pose, jaw endpoints/depth, grasp posture and starting encoders. Compare the first failed phase, obstacle or grasp error, actual pad contact, measured loaded jaw, lift, neighbor motion, centered landing and withdrawal. Record who moved each piece, the final observed board and any handover. Mark an invisible contact or landing unverified. A rejected preflight is a completed diagnostic with no physical pickup for that turn.

The game supplies legal moves and observed pieces. The bench adds measured neighbor meshes to every phase and translates the taught contact with the actual source center. The staged candidate supplies a geometric IK target and approach orientation. The planner still evaluates the demonstrated full-piece grasp range, calibrated limits and clearance from the measured start. Release uses its usual verified opening and that opening caps withdrawal. Ordinary gameplay receives none of the fixture's pose or jaw settings. [Game](../../gameplay/chess_game.py) · [Transfer entry](../../manipulation/controller/pick_and_place.py) · [Phase planner](../../manipulation/controller/supervised_transfer_plan.py) · [Physical test cases 5 and 6](../../docs/PHYSICAL_GAME_TESTS.md)

## Operator archive paths

These paths are relative to the operator’s checkout.

- <a id="archive-1"></a>verified replay — `runs/robot-calibration/session2-opening-offline-01/summary.json`
- <a id="archive-2"></a>Encoder comparison — `runs/robot-calibration/session2-opening-offline-01/comparison.json`
- <a id="archive-3"></a>Staged trials — `runs/manipulation/g1-staged-opening-01/RESULTS.md`
- <a id="archive-4"></a>Spacing sweep — `runs/manipulation/board-distance-r36-01/RESULTS.md`
- <a id="archive-5"></a>Original two-turn replay — `runs/manipulation/whole-game-replay-04/RESULTS.md`
