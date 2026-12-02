#!/usr/bin/env python3
"""2026-11-24 evening: the box on the cup hit the table, and picks went 2 cm low after the
auto calibration. Fakes only (no ROS graph, nothing moves):

  * the camera tip check only where it sees the tool from the side (--tip-vision-min-angle)
  * the held box attached whenever the press reached the box, felt or not
  * the held box never let through the map on the way home (only straight out of its spot)
  * robot/octomap_gater.py: the box being picked cut out of depth frames and LiDAR clouds;
    the scene-change check; "an arm in the picture"
  * PickStack.target_box / carve_target

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_table_fix.py
"""
import importlib.util
import math
import os
import sys
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(APP)
sys.path.insert(0, APP)
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


spec = importlib.util.spec_from_file_location('octomap_gater', os.path.join(WS, 'robot', 'octomap_gater.py'))
gater = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gater)

# -- the gater: the box cut out --------------------------------------------------------------
K = np.array([[390.0, 0, 320.0], [0, 390.0, 240.0], [0, 0, 1]])
# the camera at (0.03, 0.02, 0.57) looking along world +x (optical z = world x, x = -y, y = -z)
T = np.eye(4)
T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
T[:3, 3] = [0.03, 0.02, 0.57]
# a wall 0.5 m ahead (world x 0.53) filling the picture, mm
d = np.full((480, 640), 500, np.uint16)
# the box being picked: face at x 0.53 centred y 0.06 z 0.51, 54 deep, 100 x 93 face
box = gater.make_box([0.53 + 0.027, 0.06, 0.51, 1, 0, 0, 0, 1, 0, 0.027, 0.05, 0.0465], 0.015)
out = gater.cut_box(d, K, T, box)
v, u = np.mgrid[0:480, 0:640]
z = d / 1000.0
pts = np.stack([(u - 320) / 390 * z, (v - 240) / 390 * z, z], -1).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
inside = gater.inside_box(pts, box).reshape(480, 640)
check('cut_box: every pixel on the box (+1.5 cm) dropped, nothing else', np.all(out[inside] == 0)
      and np.all(out[~inside] == 500) and inside.sum() > 1000, (inside.sum(), (out == 0).sum()))
ys, zs = pts[inside.ravel(), 1], pts[inside.ravel(), 2]
check('...the cut is the box face +1.5 cm (y 0.06+-0.065, z 0.51+-0.0615)',
      abs(ys.min() - (0.06 - 0.065)) < 0.003 and abs(ys.max() - (0.06 + 0.065)) < 0.003
      and abs(zs.min() - (0.51 - 0.0615)) < 0.003 and abs(zs.max() - (0.51 + 0.0615)) < 0.003,
      (ys.min(), ys.max(), zs.min(), zs.max()))
far = np.full((480, 640), 700, np.uint16)                # the wall 20 cm behind the box: kept
check('cut_box: what is behind the box (20 cm further) is kept', np.all(gater.cut_box(far, K, T, box) == 700))
check('make_box: bad input -> None', gater.make_box([0.0] * 11) is None
      and gater.make_box([0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1]) is None)

# the LiDAR cloud
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
pc = PointCloud2()
pc.fields = [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate('xyz')] \
    + [PointField(name='intensity', offset=12, datatype=7, count=1)]
pc.point_step, pc.height = 16, 1
cloud = np.array([[0.55, 0.06, 0.51, 1], [0.53, 0.10, 0.48, 2], [0.53, 0.20, 0.51, 3],
                  [0.40, 0.0, 0.46, 4], [0.53, 0.06, 0.40, 5]], np.float32)
pc.width = len(cloud)
pc.row_step = 16 * len(cloud)
pc.data = cloud.tobytes()
cut = gater.cut_cloud(pc, np.eye(4), box)
kept = np.frombuffer(bytes(cut.data), np.float32).reshape(-1, 4)
check('cut_cloud: LiDAR points in the box dropped, the table (z 0.46) and the box below kept',
      cut.width == 3 and sorted(kept[:, 3].tolist()) == [3.0, 4.0, 5.0], kept)

# the scene-change check
a = np.full((120, 160), 0.5, np.float32)
b = a + np.random.default_rng(1).normal(0, 0.004, a.shape).astype(np.float32)
check('changed_fraction: depth noise (4 mm) is no change', gater.changed_fraction(a, b, 0.03) < 0.001)
c = b.copy()
c[40:80, 60:110] = 0.35                                    # something 15 cm nearer, 10 % of it
check('...an object put in (10 % of the picture) is', gater.changed_fraction(c, a, 0.03) > 0.09)
c2 = a.copy()
c2[:, :] = np.nan
check('...nothing measured: cannot say (None)', gater.changed_fraction(c2, a, 0.03) is None)

# an arm in the picture
check('in_picture: a link 0.4 m straight ahead', gater.in_picture((0, 0, 0.4), K, 640, 480, 0.12))
check('...the hand at pre_pick (66 deg off the axis) is not', not gater.in_picture(
    (-0.16, 0.045, 0.071), K, 640, 480, 0.12))
check('...8 cm outside the edge counts (the link is that big)', gater.in_picture(
    (0.4 * 320 / 390 + 0.08, 0, 0.4), K, 640, 480, 0.12))
check('...15 cm outside it does not', not gater.in_picture((0.4 * 320 / 390 + 0.15, 0, 0.4), K, 640, 480, 0.12))
check('...behind the camera is not', not gater.in_picture((0, 0, -0.5), K, 640, 480, 0.12))
check('...nearer than the camera measures (0.3 m) is not, even straight ahead',
      not gater.in_picture((0, 0, 0.15), K, 640, 480, 0.12))

# -- PickStack.target_box -------------------------------------------------------------------------
import pick_stack                              # noqa: E402
from pick_interfaces.msg import PickTarget     # noqa: E402
t = PickTarget()
t.position.x, t.position.y, t.position.z = 0.53, 0.06, 0.51
t.face_normal.x = -1.0
t.face_long.y = 1.0
t.face_mm = [102.0, 93.0]
t.box_mm = [102.0, 93.0, 54.0]
b = pick_stack.PickStack.target_box(t)
check('target_box: centre half the depth behind the face, into = -normal, half sizes',
      b is not None and np.allclose(b[0], (0.557, 0.06, 0.51)) and np.allclose(b[1], (1, 0, 0))
      and np.allclose(b[3], (0.027, 0.051, 0.0465)), b)
t.box_mm = [102.0, 93.0, 0.0]
check('...depth not seen: 6 cm', np.isclose(pick_stack.PickStack.target_box(t)[3][0], 0.03))
t2 = PickTarget()
check('...no face (a click): None', pick_stack.PickStack.target_box(t2) is None)

sent = []
node = types.SimpleNamespace(args=types.SimpleNamespace(carve_target='on'),
                             exclude_from_map=lambda bx: sent.append(('ex', bx)),
                             rebuild_octomap=lambda: sent.append(('rebuild',)) or 'octomap rebuilt')
said = []
fake = types.SimpleNamespace(node=node, say=lambda text, error=False: said.append(text))
ok = pick_stack.PickStack.carve_target(fake, b)
check('carve_target: the box to the gater, then the map rebuilt, said',
      ok and [s[0] for s in sent] == ['ex', 'rebuild'] and sent[0][1] == b
      and any('without the box being picked' in s for s in said), (sent, said))
sent.clear()
node.args.carve_target = 'off'
check('...--carve-target off: nothing', not pick_stack.PickStack.carve_target(fake, b) and not sent)

import ctm.robot as robot                      # noqa: E402
pub = []
r = types.SimpleNamespace(exclude_pub=types.SimpleNamespace(publish=pub.append), excluded=None)
robot.ClickToMove.exclude_from_map(r, b)
check('exclude_from_map: 12 numbers (centre, into, long, half)', len(pub[0].data) == 12
      and np.allclose(pub[0].data[:3], b[0]) and r.excluded == b, pub[0].data)
robot.ClickToMove.exclude_from_map(r, None)
check('...None: [] (everything in)', list(pub[1].data) == [] and r.excluded is None)
back = gater.make_box(list(pub[0].data))
check('...and the gater reads back the same box', np.allclose(back[0], b[0]) and np.allclose(back[2], b[3]))

# -- the camera tip check only from the side ----------------------------------------------------
import ctm.touch as touch                      # noqa: E402


def sees(point, way, top=False, normal=None, min_angle=30.0):
    cam = np.eye(4)
    cam[:3, 3] = [0.027, 0.020, 0.569]
    n = types.SimpleNamespace(args=types.SimpleNamespace(tip_vision_min_angle=min_angle,
                                                         tip_vision_top='off', tip_learn='on'),
                              pick_normal=normal, latest=lambda: (None, None, None),
                              lookup=lambda base, frame: cam)
    f = types.SimpleNamespace(node=n, top_down=top, _view=(np.asarray(point, float),
                                                           None if way is None else np.asarray(way, float)))
    f._view_side_on_deg = lambda: touch.TouchMixin._view_side_on_deg(f)
    f._camera_origin = lambda: touch.TouchMixin._camera_origin(f)
    return touch.TouchMixin._camera_sees_tip(f), f._view_side_on_deg()


ok, side = sees([0.48, 0.06, 0.51], [1.0, 0.02, -0.03])
check(f'the 19:2x front picks ({side:.0f} deg off the tool axis): no camera tip check', not ok
      and side < 10, side)
ok, side = sees([0.50, 0.25, 0.51], [1.0, 0.0, 0.0])
check(f'...the 19:19 one further left ({side:.0f} deg): none either', not ok and 20 < side < 30, side)
ok, side = sees([0.40, 0.30, 0.45], [0.0, 1.0, 0.0])
check(f'a tool seen from the side ({side:.0f} deg): checked', ok and side > 30, side)
ok, side = sees([0.48, 0.06, 0.51], None, normal=np.array([-1.0, 0, 0]))
check('before the way in is known: into the face the picker measured (-normal)', not ok, side)
ok, side = sees([0.48, 0.06, 0.51], None, normal=None)
check('nothing known about the way in: as before (checked)', ok and side is None)
ok, _ = sees([0.48, 0.06, 0.51], [1.0, 0.02, -0.03], min_angle=0.0)
check('--tip-vision-min-angle 0: everywhere, as before', ok)
ok, _ = sees([0.40, 0.30, 0.45], [0.0, 0.0, -1.0], top=True)
check('TOP DOWN: off as before (--tip-vision-top)', not ok)

src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check('aim_for sets the view (point, way unknown); _tip_vision_fix the real way',
      "self._view = (np.asarray(point, float), None)" in src
      and "self._view = (np.asarray(want, float), np.asarray(way, float))" in src)

# -- the held box --------------------------------------------------------------------------------
check('attached whenever the press reached the box (felt or not), not when it stopped short',
      "reached = 'STOPPED' not in how and 'line ended' not in how\n"
      "                    if reached and size is not None:" in src)
fallbacks = src[src.index('if not back and holding:'):src.index('# ... then straight on to the drop pose')]
code = '\n'.join(line.split('#')[0] for line in fallbacks.splitlines())
check('the ways home: the box is never let through the map (no held_leaving)',
      'held_leaving' not in code and 'box let through' not in code, code[:300])
check('_escape_map: a box on the cup in the map is not let through; the arm\'s links only',
      "if holding and held_id(arm) in links:" in src and "stuck_out(arm, links, held=not holding)" in src)
check('the straight line out of its own spot still lets the box through (held_leaving kept there)',
      "with (node.held_leaving(arm) if holding else contextlib.nullcontext()):" in src)
rsrc = open(os.path.join(APP, 'ctm', 'robot.py')).read()
check('stuck_out(held=False): the held box stays checked',
      "held_free=arm if held else None" in rsrc and "if held or n != held_id(arm)" in rsrc)
check('touch.held_id names it as robot.py does', touch.held_id('left') == robot.held_id('left'))

# the wiring
gui = open(os.path.join(APP, 'web_gui.py')).read()
ps = open(os.path.join(APP, 'pick_stack.py')).read()
ctm_src = open(os.path.join(APP, 'click_to_move.py')).read()
check('both detections carve the box once chosen', 'self.carve_target(box)' in gui
      and 'self.carve_target(box)' in ps)
check('a capture puts everything back in (exclude none) before its rebuild',
      "self.node.exclude_from_map(None)" in ctm_src)
import click_to_move as ctm_app                # noqa: E402
a = ctm_app.make_parser().parse_args([])
check('defaults: --tip-vision-min-angle 30, --carve-target on',
      a.tip_vision_min_angle == 30.0 and pick_stack.make_parser().parse_args([]).carve_target == 'on')

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
