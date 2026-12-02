#!/usr/bin/env python3
"""box_model/target_pose for the pick, and <ns>/vacuum_size (2026-11-24). Fakes (no ROS graph, nothing
moves): the angles back to the face's frame as box_model_node.py made them (box_picker/v1/grip_pose.py),
which pose is taken for a detection, the pose's way in tried first, and the vacuum size message.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_target_pose.py
"""
import importlib.util
import os
import sys
import time
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(APP)
sys.path.insert(0, APP)
import pick_stack                     # noqa: E402
import ctm.robot as robot            # noqa: E402
from pick_interfaces.msg import PickTarget     # noqa: E402
from std_msgs.msg import Float64MultiArray      # noqa: E402
FAILS = []
PS = pick_stack.PickStack


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


spec = importlib.util.spec_from_file_location('grip_pose', os.path.join(WS, 'box_picker', 'v1', 'grip_pose.py'))
grip_pose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grip_pose)

# -- the angles: the box model's rpy back to its face frame -----------------------------------
rng = np.random.default_rng(5)
worst = 0.0
for _ in range(200):
    n = rng.normal(size=3)
    n[0] = -abs(n[0]) - 0.3                      # the face looks back towards the robot
    long = rng.normal(size=3)
    R = grip_pose.rotation(n, long)
    rpy = grip_pose.rpy_deg(R)
    worst = max(worst, float(np.max(np.abs(PS.pose_rotation(*rpy) - R))))
check('roll / pitch / yaw (deg) back to the face frame the box model made (200 random faces)', worst < 1e-9,
      worst)
R = PS.pose_rotation(0, 0, 20)
check('yaw +20: the cup comes in heading 20 deg to the left', np.allclose(R[:, 0], [np.cos(np.radians(20)),
                                                                                  np.sin(np.radians(20)), 0]))


# -- which pose a detection takes ---------------------------------------------------------------
class Node:
    def __init__(self):
        self.logs = []

    def get_logger(self):
        return types.SimpleNamespace(info=self.logs.append, warn=self.logs.append)


def fake():
    f = types.SimpleNamespace(node=Node(), said=[], _target_pose=None, _pose_for=None)
    f.say = lambda text, error=False: f.said.append(text)
    f.POSE_MATCH_M, f.POSE_WAIT_S = PS.POSE_MATCH_M, PS.POSE_WAIT_S
    f.pose_rotation = PS.pose_rotation
    return f


def target(xyz=(0.45, 0.10, 0.40), approach='front'):
    t = PickTarget()
    t.position.x, t.position.y, t.position.z = xyz
    t.approach = approach
    t.face_normal.x = -1.0
    t.face_long.y = 1.0
    return t


def pose_msg(vals):
    m = Float64MultiArray()
    m.data = [float(v) for v in vals]
    return m


f = fake()
asked = time.monotonic()
PS._on_target_pose(f, pose_msg([0.452, 0.101, 0.398, 0.0, -15.0, 20.0]))
t = target()
ok = PS.take_target_pose(f, t, asked, wait=0.05)
Rp = PS.pose_rotation(0, -15, 20)
check('a fresh pose of this box is taken: its position', ok and np.allclose([t.position.x, t.position.y, t.position.z],
                                                                           [0.452, 0.101, 0.398]), ok)
check('...the face normal = minus its x, the long edge = its y',
      np.allclose([t.face_normal.x, t.face_normal.y, t.face_normal.z], -Rp[:, 0])
      and np.allclose([t.face_long.x, t.face_long.y, t.face_long.z], Rp[:, 1]))
check('...the way in (x) kept for this box\'s prepare_target', f._pose_for is not None
      and np.allclose(f._pose_for[1], Rp[:, 0]) and f._pose_for[0] == (0.452, 0.101, 0.398), f._pose_for)
check('...and said', any('picking by box_model/target_pose' in s for s in f.said), f.said)

f = fake()
PS._on_target_pose(f, pose_msg([0.452, 0.101, 0.398, 0, 0, 0]))
time.sleep(0.01)
t = target()
check('a pose from before the detection was asked: not taken (another detection\'s)',
      not PS.take_target_pose(f, t, time.monotonic(), wait=0.05) and t.position.x == 0.45)

f = fake()
asked = time.monotonic()
PS._on_target_pose(f, pose_msg([0.60, 0.10, 0.40, 0, 0, 0]))
t = target()
check('a pose 15 cm from the detected box: another box\'s, not taken, said',
      not PS.take_target_pose(f, t, asked, wait=0.05) and t.position.x == 0.45
      and any('another box' in s for s in f.said), f.said)

f = fake()
asked = time.monotonic()
PS._on_target_pose(f, pose_msg([0.45, 0.10, 0.40, 0, 0, 0]))
check('a TOP pick: comes straight down as before (no pose)', not PS.take_target_pose(f, target(approach='top'), asked,
                                                                                      wait=0.05))
f = fake()
PS._on_target_pose(f, pose_msg([0.45, 0.10, 0.40]))
check('a message with fewer than 6 numbers is refused', f._target_pose is None)


# -- the pose's way in, first among the candidates ------------------------------------------------
class Cand:
    pass


def cands(axis=None, normal=None, tilt_max=45.0):
    c = Cand()
    c.args = types.SimpleNamespace(face_first=True, vacuum_face_max=20.0, pose_max_tilt=tilt_max,
                                   tools={'left': {'on': True}})
    c.pick_axis, c.pick_normal = axis, normal
    return robot.ClickToMove.candidates(c, np.array([0.45, 0.10, 0.40]), np.array([0.03, 0.0, 0.57]),
                                        top_down=False, arm='left')


ax = PS.pose_rotation(0, -15, 20)[:, 0]          # in, heading 20 deg left, 15 deg up
out = cands(ax, -ax)
check('the pose\'s way in comes first, tilted as given (4 rolls)',
      [o[0] for o in out[:4]] == ['target pose roll +0', 'target pose roll +90', 'target pose roll -90',
                                  'target pose roll +180'] and np.allclose(out[0][1], ax), [o[0] for o in out[:5]])
check('...then the level square-on ones as before', any(o[0].startswith('square on') for o in out))
lvl = PS.pose_rotation(0, 0, 20)[:, 0]
out = cands(lvl, -lvl)
check('a level pose: no duplicate square-on (the same way in)', not any(o[0].startswith('square on') for o in out)
      and out[0][0] == 'target pose roll +0', [o[0] for o in out[:6]])
out = cands(ax, np.array([-1.0, 0.0, 0.0]))
check('not this face\'s (the normal differs: a plan box, or turned TOP): not used',
      not any(o[0].startswith('target pose') for o in out))
steep = PS.pose_rotation(0, -60, 0)[:, 0]
out = cands(steep, -steep)
check('steeper than --pose-max-tilt 45 deg: not used (a top pick\'s job)', not any(o[0].startswith('target pose')
                                                                                 for o in out))
out = cands(None, np.array([-1.0, 0.0, 0.0]))
check('no pose: as before (square on first)', out[0][0] == 'square on roll +0', out[0][0])

# -- prepare_target keeps the pose's way in for this box only ---------------------------------------
src = open(os.path.join(APP, 'pick_stack.py')).read()
check('prepare_target: the way in only for the box the pose was taken for (same position)',
      "self.node.pick_axis = (pf[1] if pf is not None and pf[0] == here" in src)
gui = open(os.path.join(APP, 'web_gui.py')).read()
check('both detections take the pose: the pick stack\'s and the web GUI\'s',
      'self.take_target_pose(target, asked)' in src and 'self.take_target_pose(answer.target, asked)' in gui)

# -- <ns>/vacuum_size --------------------------------------------------------------------------------
sent = []
v = types.SimpleNamespace(node=types.SimpleNamespace(args=types.SimpleNamespace(vacuum_size_mm=25)),
                          vacuum_size_pub=types.SimpleNamespace(publish=sent.append))
PS._publish_vacuum_size(v)
check('vacuum_size: std_msgs/Int32 25', sent and type(sent[0]).__name__ == 'Int32' and sent[0].data == 25, sent)
check('...on <ns>/vacuum_size, latched, and every second',
      "self.vacuum_size_pub = pub(Int32, 'vacuum_size', latched)" in src
      and "node.create_timer(1.0, self._publish_vacuum_size" in src)
check('default --vacuum-size-mm 25, --ns /beast_arm', pick_stack.make_parser().parse_args([]).vacuum_size_mm == 25
      and pick_stack.make_parser().parse_args([]).ns == '/beast_arm')

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
