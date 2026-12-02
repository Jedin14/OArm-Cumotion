#!/usr/bin/env python3
"""Offline: the live box picker (order grid, box_picker/v2, tuned scoring) on ONE saved GUI
snapshot. Prints every box's faces and the pick order, and writes the picker's drawing.
Nothing on ROS, nothing moves. Loads its own SAM (~4 GB GPU): check nvidia-smi first.

    cd ~/workspaces/isaac_ros-dev/box_picker/src
    .venv/bin/python ../v2/run_snap.py outputs/gui/2026-11-27_104911/snapshots/snap_114741
    .venv/bin/python ../v2/run_snap.py <prefix> --box 175 100 25 --cup 25 --out /tmp/x.jpg

<prefix> = the snapshot's path without _color.png / _depth_mm.png / _meta.json.
--box = the box size the app sends (high wide deep, mm); --cup = the suction cup (mm).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))                 # box_picker/v2
SRC = os.path.join(os.path.dirname(HERE), 'src')
SCORING = os.path.join(HERE, 'try6_presence_scoring.pt')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('prefix')
ap.add_argument('--box', nargs=3, type=float, default=(175.0, 100.0, 25.0), metavar=('HIGH', 'WIDE', 'DEEP'))
ap.add_argument('--cup', type=float, default=25.0)
ap.add_argument('--out', default=None, help='drawing (default <prefix>_picker.jpg)')
a = ap.parse_args()
prefix = os.path.abspath(a.prefix)
out = os.path.abspath(a.out) if a.out else prefix + '_picker.jpg'

# the live server's imports: box_picker/src first, v2 after it (v2 has files of the same names)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != HERE]
sys.path.insert(0, SRC)
sys.path.append(HERE)
os.chdir(SRC)

import cv2                                   # noqa: E402
import numpy as np                           # noqa: E402
from pick_frame import PickDetector          # noqa: E402
from faces import up_from_accel              # noqa: E402
from rgbd import load                        # noqa: E402
from scoring import add_tuned_scoring        # noqa: E402
from grid_detector import GridDetector       # noqa: E402

old = PickDetector(top_faces=False)
add_tuned_scoring(old.finder, SCORING)
grid = GridDetector(finder=old.finder)
color, depth, intr, accel = load(prefix)
t = grid.detect(color, depth, intr, up_from_accel(accel), box_size=tuple(a.box), gripper_mm=a.cup)

res = grid.res
print('TARGET', json.dumps(t))
print('no_grip', res.get('no_grip'))
print('box_size_mm', res.get('box_size_mm'))
points, boxes, ti = grid.last
for i, b in enumerate(boxes):
    x0, y0, x1, y1 = [int(v) for v in b.bbox]
    print(f'box {i}: bbox x {x0}-{x1} y {y0}-{y1}  score {getattr(b, "score", None)}')
    for f in b.faces:
        print(f'   face {f.kind:6s} size_mm {np.round(f.size_mm, 1)} area_mm2 {f.area_mm2:.0f} '
              f'centroid_px {np.round(f.centroid_px, 0)} z {f.centroid[2]:.3f}')
for k, p in enumerate(res['picks']):
    print(f'pick {k + 1}: box {p["box"]} face {p["face"]} fallen {p["fallen"]} '
          f'size {np.round(p["size_mm"], 1)} uv {np.round(p["uv"], 0)} cell {p["cell"]}'
          + (f' no_front {p.get("no_front")}' if 'no_front' in p else ''))
cv2.imwrite(out, grid.annotate(color))
print('drawing', out)
