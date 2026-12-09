# Knight and rook queen-sacrifice demo

Use the compact board for the rook recapture. All four chained transfer screens passed. White moves first. Center every piece on its square. Face the knight toward rank 8 (+90° board yaw). The other pieces use 0°. Leave all unlisted squares empty. The same white rook and knight make all four transfers.

| Layout | White | Black |
| --- | --- | --- |
| Compact | King c1, queen a8, rooks b1 and g4, knight d4 | King a3, rook a4 |
| With pawns, rejected on move 4 | Compact setup plus knight f1 and pawns e2, e6, h2, h6 | Compact setup plus pawns e7 and f2 |

The operator’s layout diagrams are `setup.png` under `final_demo/runs/knight-rook-deflection/` and `final_demo/runs/knight-rook-pawns/`.

| Turn | White arm transfer | Black operator reply |
| --- | --- | --- |
| 1 | Rg8, g4 → g8 | Rxa8, a4 → a8. Remove the white queen from a8 before moving the black rook. |
| 2 | Nb5+, d4 → b5 | Ka2, a3 → a2. |
| 3 | Nc3+, b5 → c3 | Ka3, a2 → a3. This is the only legal reply. |
| 4 | Rxa8#, g8 → a8 | Remove the black rook from a8 **before** White's transfer. |

Use the staged PGN for the four-turn take. Black's rook is pinned to its king by the queen. After Rg8 every legal Black reply permits mate on the next White move. Taking the queen gives up no additional time. White can immediately play Rxa8# after the sacrifice and deliberately inserts two knight checks for the four-transfer demonstration. The rook on b1 covers the king's escape squares on the b-file.

[Compact PGN](knight-rook-compact.pgn). Each layout archive has its own `chess.json`. The with-pawns archive also contains `line.pgn`.

## Run the compact setup on the arm

From the local bench terminal, start with the configured recognition service running at `http://127.0.0.1:8765`, the compact board staged, the arm supported, the path clear and the power switch within reach. Run from the repository root.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-robot-calibration/bin/python -m final_demo.play_knight_rook --execute
```

Follow the controller's local readiness, lift and recovery prompts. Play each Black reply when the controller waits for Black. Leave the black rook on a8 until prompted to clear it for White's final capture. The launcher checks the opening against live board votes, uses the calibrated game controller and stops if the scripted move is rejected. Each invocation prints its fresh recording directory under `final_demo/runs/knight-rook-bench-*`.

When lighting makes piece classification unreliable, add `--skip-board-recognition` to the same command. Keep the recognition service running for the fixed and wrist camera feeds. Compare every displayed board with the actual board, clear your hands, and press Enter to confirm. The controller records these confirmations in `operator-boards.jsonl`, continues to register board and base markers, and uses the ordinary preflight and transfer checks. Press S to stop if a position or landing is wrong.

## Archived-pose screen

Each White move uses its own pre-pickup occupancy after the operator removes any captured piece. All on-board squares immediately surrounding both endpoints were empty of other pieces for every White transfer. The motion replay starts from a measured six-joint torque-off pose. Each later move starts from the preceding planned observation endpoint. Rook trials run the profiled physics and phase planner. Knight trials run the nominal ACT-route phase screen with modeled contact. The archive contains a physical d4–b5 on a different board. The table and screens in this section describe offline rehearsals. A later [physical g4–g8 attempt](G4_G8_CARRY_REPLAY.md) reached lowering. The completed [two-capture knight session](../bench_sessions/01_reference_and_demo/README.md#two-captures-on-the-bench) used a different layout.

Each layout archive records the four screens in `screens.json`.

The compact board's two rook simulations settled 2.97 mm and 2.99 mm from their targets, within the 5 mm limit. The populated board passed the first three moves. Its final rook transfer failed the settling check. Use the populated position only for reviewing the rejected simulation. The with-pawns archive records the failed check in `g8a8/profile-check/clearance.json`.

The camera replay uses 14 paired archived exposures for each PGN position, including the empty a8 immediately before the final capture. The fixed view masks projected piece silhouettes. The wrist view masks markers under occupied squares. Both board-grid detectors and the arm registration were evaluated. This checks modeled marker visibility. Real piece classification, lighting, and the camera pose on test day still need a physical board vote.

Each layout archive contains `markers.json`. The with-pawns archive includes the `markers.png` overlay.

In both layouts the fixed registration detected board anchors 1, 4, 5 and 8, independent markers 3 and 11, and base markers 20 and 22 in every modeled exposure. Both grid locators returned a valid board on all 14 exposures at every stage.

## Shorter first rook transfer

For a one-square opening transfer, put White Kc1, Qh2, Rb1, Rg7, Nd4 and Ng4 against Black Ka3 and Nf1. Play **1.Rg8 Nxh2 2.Nb5+ Ka2 3.Nc3+ Ka3 4.Ra8#**. This layout permits 1.Ra7# immediately. The longer line is staged. All four chained motion screens passed and both grids and the registration passed at every stage. The operator’s `final_demo/runs/knight-rook-four/` archive contains `line.pgn`, `setup.png`, `screens.json` and `markers.json`.

## Offline reproduction

From the repository root, use the operator’s archived registration, encoder and camera inputs for the commands below. The paths under `runs/` throughout this card identify local evidence. Choose a new output directory for each replay. For a fresh clone, use the [fixture-based rehearsal](README.md).

```bash
fixture=runs/robot-calibration/session1-demo-bench-lf1spyv5
pgn=final_demo/knight-rook-compact.pgn
out=final_demo/runs/knight-rook-compact-repeat
py=.venv-robot-calibration/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 16 "$py" -B -m final_demo.screen_scripted_line "$pgn" \
  "$fixture/turn-001-c6d4/preflight" "$out"
nice -n 16 "$py" -B -m final_demo.queen_sacrifice_vision \
  "$fixture/turn-001-c6d4" "$fixture/turn-002-d4b5/preflight/registration.json" \
  --pgn "$pgn" --stable-window --game-yaw --output "$out/markers.json" \
  --overlay "$out/markers.png"
```
