# Measured folding chessboard

Build `model.blend` from the measured parameters below, then open its
**Board • photo reference** scene. Select **Board controls**
to edit the dimensions in Custom Properties. The optional render writes `preview.png`.
All controls are in millimetres; mesh coordinates are metres.

## Dimensions and assumptions

Measurements supplied on 17–18 November 2026 replace the older photographic estimates:

| Parameter | Value |
| --- | --- |
| Outer width / depth | 248 × 248 mm |
| Playing grid width / depth | 202 × 198 mm |
| Nominal measured cell pitch | 25 × 24.5 mm (approximate) |
| Body thickness to highest outer frame ledge | 15 mm |
| Feet height | 3 mm |
| Grid and grey surround above highest frame ledge | 1 mm |
| Central slit, between ranks 4 and 5 | 1.5 mm |

The grid extent is authoritative for this model: cells use a uniform **25.25 ×
24.75 mm** pitch, with the two rows beside the slit trimmed to 24 mm depth.
The slit is provisionally included in the 198 mm grid extent. This inclusion was
not confirmed by measurement. Approximate printed black/white widths and the
reported 0.45 mm boundary strokes do not define a consistent alternative grid;
they are not used to distort individual cell dimensions.

The origin is centred on the table, Z=0. The 15 mm body plus 3 mm feet puts
the highest outer black frame ledge at **Z=18 mm**. The grid, grey coordinate
surround and thin black outline form the raised playing area at **Z=19 mm**.
`thickness_mm` controls the body up to the outer frame; `grid_height_above_border_mm`
controls the rise of the entire playing area. Ink and marker stickers have tiny
surface offsets to avoid flickering, without changing the piece placement height.

The frame remains 7.5 mm wide with three outward-rising ledges spanning 0.9 mm.
Those widths/profile, rounded corners, foot footprint (12 mm) and positions are
estimates. The four feet have the measured 3 mm height. Keep grid plus outline
inside the frame, and keep slit width smaller than the cell depth.

## Editing and regeneration

`dimensions.json` stores rebuild parameters. Editing Blender Custom Properties
changes the current model live; update JSON too if the edit must survive rebuilding.
The grid, labels and markers have separate X/Y drivers. Files run +X, ranks +Y;
a1 is black. Pieces and geometry elsewhere are not scaled by this update.

Run from the project root with Blender 4.5 on your PATH:

```bash
blender --background --factory-startup --python-exit-code 1 --python assets/chess/board/create.py
```

Rebuilding replaces `model.blend`. Save manual edits elsewhere first. The script
checks evaluated outer/grid dimensions, 64 squares, slit width, foot contact,
the 1 mm height difference, coordinate labels, markers and a live width change.
It writes `validation.json`, packs the script/parameters/README, and saves with
compression. Append `-- --render-preview` to refresh `preview.png`.

## Materials and markers

White squares, grey surround, glossy black frame and recessed black slit retain
separate editable materials. Dataset `surface_finishes` can override them.

Ten vector ArUco stickers remain in a separate **ArUco markers** collection.
Use **Board controls → aruco_enabled** to toggle their viewport/render visibility.

Each marker's four **black-boundary** corners now reproduce the ruler measurements
recorded on 17 November 2026, with reported precision ±0.5 mm. `corners_mm` in the
`aruco` JSON section uses verified canonical decoded TL/TR/BR/BL order, not corners
sorted by their position on the board. This preserves the actual marker orientation.
The coordinates are in mm from the a1 grid corner, +X towards h1 and +Y towards a8.

The canonical DICT_4X4_50 pattern is mapped onto each measured quadrilateral using
a projective transform. Slightly uneven side lengths and placement are retained;
markers are not forced to be centred, square or aligned to a cell. Pattern rows
are saved in JSON, so Blender needs no OpenCV or image textures to regenerate them.
The builder validates the generated ink vertices against all 40 measured corners.

Paper margins (1.1 mm) and the 0.025 mm surface lift remain estimates; the measured
coordinates describe the black boundary, not paper/tape edges. The source hash and
measurement provenance are retained in `dimensions.json`. The source was copied
from the `robot-calibration` checkout's `configs/board_target.json`; this model does
not require that checkout at render time. Future source measurements must be copied
into `corners_mm` and the asset regenerated. Changing grid size moves the a1 origin
but does not rescale the physical marker measurements.

## Where this model is used

- `vision_eval/photo_synthetic/configs/scene.json` selects this file, scene and
  **Board controls** object for dataset generation.
- `render_dataset.py` bakes its evaluated geometry/materials. Shared
  `board_geometry.py` keeps piece positions, randomization bounds, camera framing
  and lighting QA aligned with the rectangular grid and playing height.
- Environment and lighting pilots load the same source asset when rerun.
- Existing rendered datasets and saved pilot `.blend` scenes are snapshots and
  do not update themselves.
- The frozen PyBullet runtime and real-camera calibration use their own geometry
  or measurement JSON; changing this Blender file does not change them.
- In the manipulation checkout, `manipulation/board_model.py` exports this asset
  into a new, pinned simulation query. Its adapter uses the mesh for collision
  and display, the rectangular grid/slit dimensions for square targets, and
  evaluated square tops for playing height. See `manipulation/README.md` for
  commands. Older queries remain unchanged.
