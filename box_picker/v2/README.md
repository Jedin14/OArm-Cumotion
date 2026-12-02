# Box picker v2 (25 Nov 2026)

v2 = v1, plus three things. v1 (`../v1`) is unchanged, and is what the robot runs.

1. **The box size checked on each box's faces** (`size_check.py`). The size entered (the robot's
   `/beast_arm/held_object/fixed_size`, height x width x depth mm) is compared with the faces measured
   from depth:
   - **Stack rule:** v1 drops an outline holding 2 or more other outlines, as "a whole stack". In v2, only
     outlines with a face of the box size count. On 25 Nov two thin strips at a box's end (try6 scored
     them 0.53-0.82; they have no face) made v1 drop the box.
   - **A box must have a face of the box size:** both edges within 25% of a face of the box, any way
     round; or, partly seen (half hidden, cut off, a top seen flat), one edge within 25% and the other
     shorter, when SAM is sure of it (0.4 or more; the user's choice). Else it is left out (grey in the
     picture). If SAM sees boxes in the carton but none is the size entered: no pick, and a flag
     ("N box-like things in the carton, none is 70 x 50 x 22 mm: check the box size entered").
2. **The 5 pictures vote on each box** (`grid_detector.detect_frames`): the same box in different
   pictures = outlines in the same place; a box counts if it is in at least 3 of the 5, and the order is
   worked out once on those boxes. Before, each picture had its own order, and the next picks came from
   one picture.

3. **The suction cup rule uses the box's own side** (27 Nov, `grid_order.front_short_mm`): a box is
   gripped by its front when the cup fits on it, else by its top. The front's short side is now the
   box's (from the box size entered: which face of the box the front is, as the size check matches it),
   not the one measured from depth, which comes out a few mm short on a thin side. With the robot's
   25 mm cup, on the 691 labelled frames: 27 fallen and 84 standing boxes now by their front instead of
   their top, and 0 stops for "front smaller than the cup" (before: 247 frames). Cup 15 mm: no change.
   A front that is no face of the box: as measured, as before.

   The pick loop's orange "Check the box size" warning (27 Nov) likewise takes the box any way round:
   boxes standing turned (55 wide x 128 high with 125 x 125 x 55 entered) no longer warn; it warns
   only when the fronts are no face of the box size entered.

Everything else is v1: SAM 3.1 with the fine-tuned try6 scoring and the cut-off 0.4, the carton check,
the grid order (fallen boxes first, then the front layer, top row first, left to right), the pick check.

## Results (25 Nov 2026)

| | v1 (try6) | v2 |
|---|---|---|
| 691 labelled frames: first pick right | 676/676 | 676/676 |
| picks 1-4 all right | 99.1% | 99.1% |
| fallen boxes found / called fallen wrongly | 67/67, 0 | 67/67, 0 |
| empty carton, nothing picked | 9/15 | 9/15 (both pick a paper behind the carton, 139 x 26: TODO.md) |
| live looks of 25 Nov, two boxes (try6 split one): both boxes found | some looks | 6 of 6 looks, in 5 of 5 pictures |
| snapshots with a wrong box size entered (4) | picks anyway | no pick, flag: none is the box size |

Known: with a wrong size entered, a box can still pass as "partly seen" when one edge happens to be close
(125 x 125 x 54 entered, 64 x 40 boxes: 40 is within 25% of 54).

## Run

    ./run_pick_loop_v2.sh            # from the repository's top folder; the same options as run_pick_loop.sh

## Tests

    ../../vlm/molmo2-box-picking/.venv/bin/python test_v2.py          # 738 hand-labelled frames, real box sizes (GPU, ~15 min)
    ../../vlm/molmo2-box-picking/.venv/bin/python test_live_v2.py     # saved 5-picture looks of the live loop
    ../../vlm/molmo2-box-picking/.venv/bin/python measure_sizes.py    # how close real boxes' faces are to their size

`test_box_sizes.json`: the real sizes of the hand-labelled boxes (the user, 25 Nov): A and B1-B9
170 x 100 x 25 mm, B10-B24 130 x 130 x 55, C 110 x 110 x 42. Clips A63-A70 (camera too close) are left out.

`candidates.py` saved SAM's outlines down to 0.1 for `measure_sizes.py`. `archive_size_only/`: the first try
at v2 (the box size alone deciding, SAM's floor 0.2), set aside: it was behind v1 on the labelled frames.

To do: `TODO.md`.
