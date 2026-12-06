# g4 to g8 carry replay

The subsequent physical run `q3t8c57e` completed carry, then stopped during lowering with the rook still gripped. Its encoder replay and pickup-pitch comparison are in the [loaded landing report](../runs/manipulation/rook-g4-g8-landing-pitch/RESULTS.md).

The captured carry did not reach placement. Preflight passed and the rook completed the 4.29 mm test lift. During carry, the encoder readings and latched goals drifted apart. The original route's matching arm goal is waypoint 1299 of 1647. Shoulder lift was 2546 ticks at the hold and its goal was 2534.

Before the fix, the shared planner reproduced the recorded rejection from the exact resume request. The preferred replacement had no certified first lift tap. A different candidate had only 0.243 mm of modeled clearance from the knight on d4 against a 0.250 mm minimum. Two other candidates could not prove a shared start for measured and commanded poses. A short route directly to the g8 hover also failed when it used the default start certificate.

[Recorded planner refusal](runs/knight-rook-bench-qlyp78d0/turn-001-g4g8/carry-powered-resume/planner.log) · [Archived request](runs/g4g8-carry-replay/resume-request.json) · [Exact planner replay](runs/g4g8-carry-replay/current-planner.log) · [All candidate rejections](runs/g4g8-carry-replay/candidate-diagnostics.json)

## Shared controller changes

A powered carry replan within 10 mm laterally of its destination hover now tries the direct hover route first. The planner checks the loaded piece, board, neighboring pieces and calibrated joint limits across the measured pose, latched goals, outgoing tap and projected response. The whole entry interval must fit the existing 10 mm travel bound about its midpoint. The executor checks fresh feedback against that interval and binds it to the recorded goals and first target. Once the first write is sent, the interval can support the current hold. Each further write needs ordinary route clearance.

If every candidate is refused, the controller retains the goals for supported recovery and logs the planner’s reason. This addresses the second failure in the recording, where handing the loaded hold to an unqualified manual jogger triggered its tracking guard.

[Shared planner](../manipulation/controller/supervised_transfer_plan.py) · [Powered executor](../manipulation/controller/supervised_transfer.py) · [Recorded stop and tracking fault](runs/knight-rook-bench-qlyp78d0/turn-001-g4g8/samples.jsonl#L8360)

## Offline results

| Check | Result |
| --- | --- |
| Carried rook model at the pause | About 7.0 mm laterally from the original g8 hover |
| Unmodified planner | Reproduced the recorded rejection |
| Short route with an independently certified entry | 211 waypoints to a modeled hover 0.16 mm from the g8 center |
| Transit loop with idealized arm-encoder settling | Reached that hover in 215 simulated writes, with measured and commanded gripper widths held at their recorded values |
| Nominal placement from that hover | Lower, open and withdraw passed their geometry screens |
| Shared phase loop with delayed encoder response, g4→g8 | Resumed at the recorded hold, released, replanned twice during withdrawal and reached the final observation pose without a jogger handoff |
| Rook d4→d7 regression with delayed encoders | Released, withdrew and reached the final observation pose |

The first transit replay uses simplified motor settling. The separate phase-loop replay delays the shafts until the fourth command at the recorded pause, then allows up to two encoder ticks of movement per poll. It uses modeled ACT decisions and operator confirmations. The 0.16 mm figure is a modeled hover error. Physical retention, landing accuracy and motor response after the recorded pause still need a bench run.

The first checked write set shoulder lift to 2537 from a goal of 2534, with measured shoulder lift at 2546. The jaw goal stayed at 2127. The normal calibrated dispatch path also reproduced all 215 commands with a fake motor. A changed jaw goal or an encoder pose outside the checked hold prevented the first write.

[Production hover plan](runs/g4g8-carry-resume-controller/hover.json) · [Production transit replay](runs/g4g8-carry-resume-controller/feedback.json) · [Placement screens](runs/g4g8-carry-resume-controller/placement.json) · [Delayed-encoder phase replay](runs/g4g8-carry-resume-controller/delayed-controller.log) · [Original diagnostic probes](runs/g4g8-carry-replay/all-local-taps.json)

## Reproduce from the repository root

These commands run offline from the archived request. Use a fresh output directory for each replay.

```bash
fixture=final_demo/runs/knight-rook-bench-qlyp78d0/turn-001-g4g8
out=$(mktemp -d final_demo/runs/g4g8-carry-repeat-XXXXXX)
export PYTHONPATH=.:.venv-robot-calibration/lib/python3.12/site-packages
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD/$out"
py=.venv-control/bin/python
request="$fixture/carry-powered-resume/request.json"
original="$fixture/carry/plan.json"

"$py" -B -m final_demo.replay_g4g8_carry "$request" "$original" \
  "$out/hover.json" --mode certified-hover
"$py" -B -m final_demo.replay_g4g8_carry "$request" "$out/hover.json" \
  "$out/feedback.json" --mode modeled-feedback
"$py" -B -m final_demo.replay_g4g8_carry "$request" "$out/hover.json" \
  "$out/placement.json" --mode placement

"$py" -B -m unittest \
  manipulation.controller.tests.test_piece_act.ContactRunner.test_rook_g8_continuation_requires_the_checked_hold \
  manipulation.controller.tests.test_piece_act.ContactRunner.test_rook_powered_continuation_at_g8 \
  manipulation.controller.tests.test_piece_act.ContactRunner.test_rook_persistent_offset_at_d7
```
