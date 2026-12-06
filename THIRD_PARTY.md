# Current simulation assets and dependencies

The `simulation/runtime` snapshot includes the project's current robot URDF/STL assets, scanned-piece OBJ/NPZ/URDF and convex collision slabs.

- Piece source: project-supplied Blender scene `calibration/scene_alignment/manual_layout_20261109/camera_mount_v3/package/initial_mount.blend`; SHA-256 `ae537174266ce94104420e45b7d530ce439f16b5a58d171d5b485babf0148790`. The authoring scene is not bundled. `assets/profiles.json` records source object names, dimensions and generated asset paths. The scanned inputs have no separate upstream license file in the inspected project; this handoff does not grant an additional asset license or certify provenance beyond that recorded source.
- Robot source: the local `so101_new_calib.urdf` identifies an onshape-to-robot export of [this Onshape document](https://cad.onshape.com/documents/7715cc284bb430fe6dab4ffd/w/4fd0791b683777b02f8d975a/e/826c553ede3b7592eb9ca800). The imported SO-ARM101 CAD/STL and SRDF are retained as project inputs. The wider [TheRobotStudio SO-ARM100/101 project](https://github.com/TheRobotStudio/SO-ARM100) publishes an [Apache-2.0 license](https://github.com/TheRobotStudio/SO-ARM100/blob/main/LICENSE); that link alone does not establish byte identity or the complete licensing chain of this local calibrated export. Applicable asset terms remain with their respective owners.
- Export changes: Python control sources and mesh bytes are unchanged. Machine-specific JSON paths become portable tokens; URDF mesh filenames become relative. XML/JSON formatting may change. Original/exported hashes and transformations are recorded in `simulation/manifest.json`; original kinematic URDF header provenance remains in its byte-exact copy.
- Runtime dependencies: PyBullet, NumPy, SciPy and python-chess/chess. Their own licenses apply. The supplied control entrypoint does not require OMPL or vision dependencies.

The 3 g piece masses, approximate inertia, contact envelope and friction values are simulation assumptions rather than measured physical material specifications. See the English handoff before using these assets to infer real-arm behaviour.

## Synthetic chess dataset

The generator uses the project's photo-reference board and six piece models from the synthetic dataset branch. The render board is in `assets/chess/render_board/`. Each asset directory includes its dimensions and authoring notes. Published camera references have a [provenance record](vision_eval/photo_synthetic/references/source.json).

Legal self-play uses python-chess and optionally Stockfish. Install Blender and the Stockfish engine separately. The original Stockfish 19 installation retained its source and GPL license alongside the executable. [Generator setup](vision_eval/photo_synthetic/README.md#local-runtime-installation) · [Stockfish downloads](https://stockfishchess.org/download/)
