# Bench sessions

Start with the [local operator workflow](../gameplay/README.md#start-a-commissioned-bench-session). Each numbered directory describes one experimental setup. A later number identifies a different question and starting position.

| Setup | Entry point | What it checks |
| --- | --- | --- |
| [1. Reference and two-turn demo](01_reference_and_demo/README.md) | `01_reference_and_demo/run.py` | Knight lift, release, withdrawal and second pickup. The historical replay uses archived camera cadence, fixture labels and a bench-local Stockfish executable. |
| [2. Opening and second pickup](02_opening_and_second_pickup/README.md) | `02_opening_and_second_pickup/run.py` | Surveyed opening geometry, jaw width and measured second-turn starting encoders. `archive`, `screen`, `capture` and `bench` have different input and device requirements. |
| [3. Six-piece transfers](03_six_piece_transfers/README.md) | `03_six_piece_transfers/supervised.py` and `rook_queen.py` | Profiled pickup and release, operator observations and retained failure records. Supervised ACT modes require matching policy digests. |
| [4. Standard-start game](04_standard_start_game/README.md) | `gameplay.chess_game` | Score completed and independently verified White turns in one powered session. |

Session 1 records the [completed two-capture knight demo](01_reference_and_demo/README.md#two-captures-on-the-bench). Session 4 defines how to score a standard-start game. For the four-transfer staged line use the [knight and rook launcher](../final_demo/README.md).

The [ACT release](https://github.com/Wangyh666-ust/Chess-Player------SOARM-101/releases/tag/act-policies-v1) provides the trained inference policies. The session cards refer to measured poses, ruler photos, closed recordings and evaluated checkpoints by local path. Their histories distinguish modeled routes from observed motion and operator-assisted outcomes. For a fresh clone, use the [device-free tests](../robot_calibration/README.md#offline-tests). They supply synthetic inputs at the device boundaries and can run without those archives.
