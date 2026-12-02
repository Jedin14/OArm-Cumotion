#!/usr/bin/env python3
"""robot/sensor_align.py (2026-11-24): the LiDAR turned about its OWN axes (the L2 the pivot,
blue = mount_spin_deg), the spin sent to lidar_bridge, Undo / Revert with the spin, a mount
changed outside the window taken by itself (never an old one sent back), Reload. A fake
robot (no ROS graph, no window, nothing moves).

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_sensor_align.py
"""
import importlib.util
import math
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location('sensor_align', os.path.join(WS, 'robot', 'sensor_align.py'))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


class Robot:
    """lidar_bridge's three parameters, and a robot_description without a camera joint."""

    def __init__(self):
        self.xyz, self.rpy, self.spin = [-0.0416, -0.0388, 0.9021], [3.21, 117.66, -0.11], 161.3
        self.sent = []

    def lidar_mount(self):
        return list(self.xyz), list(self.rpy), float(self.spin), (None, None)

    def set_lidar_mount(self, xyz, rpy, spin=None):
        self.sent.append((list(xyz), list(rpy), spin))
        self.xyz, self.rpy = list(xyz), list(rpy)
        if spin is not None:
            self.spin = spin
        return True, ''

    def robot_description(self):
        return None

    def tip(self, arm=None):
        return None


def frame(xyz, rpy, spin):
    return sa.pose(sa.rpy_matrix(*np.radians(rpy)) @ sa.rot_z(math.radians(spin)), xyz)


r = Robot()
al = sa.Aligner(r)
al.load_lidar()
T0 = al.lid.copy()


def apply():
    al._last_lidar_write = 0.0                  # (the window sends at most every 0.3 s)
    al.apply_once()


# -- about its own blue axis: the spin ---------------------------------------------------------
al.turn_lidar_own(2, 45.0)
apply()
xyz, rpy, spin = r.sent[-1]
check('+45 about its own blue axis: spin 161.3 -> 206.3, sent to the bridge',
      spin is not None and abs(spin - 206.3) < 1e-9 and abs(al.spin - 206.3) < 1e-9, r.sent[-1])
check('...roll / pitch / yaw and the position unchanged (the L2 stays where it is)',
      np.allclose(rpy, [3.21, 117.66, -0.11], atol=1e-6) and np.allclose(xyz, [-0.0416, -0.0388, 0.9021]),
      (xyz, rpy))
check('...the same as the 18:35 hand change (lidar_spin 206.3)',
      np.allclose(al.lid, frame([-0.0416, -0.0388, 0.9021], [3.21, 117.66, -0.11], 206.3)))
check('...its blue axis is where it was (a turn about it)', np.allclose(al.lid[:3, 2], T0[:3, 2]))

# -- about its own red axis -----------------------------------------------------------------------
before = al.lid.copy()
al.turn_lidar_own(0, 10.0)
apply()
xyz, rpy, spin = r.sent[-1]
check('+10 about its own red axis: the position and the spin unchanged, its red axis too',
      np.allclose(xyz, before[:3, 3]) and abs(spin - 206.3) < 1e-9
      and np.allclose(al.lid[:3, 0], before[:3, 0]), (xyz, spin))
check('...its blue axis turned by 10 deg', abs(math.degrees(math.acos(np.clip(
    al.lid[:3, 2] @ before[:3, 2], -1, 1))) - 10.0) < 1e-6)
check('...what the bridge builds from what was sent is exactly this frame',
      np.allclose(frame(xyz, rpy, spin), al.lid, atol=1e-9))

# -- Undo / Revert carry the spin -------------------------------------------------------------------
al.undo_last()
check('Undo: back to the frame and spin before the red turn', np.allclose(al.lid, before)
      and abs(al.spin - 206.3) < 1e-9)
al.undo_last()
check('Undo again: back to 161.3', np.allclose(al.lid, T0) and abs(al.spin - 161.3) < 1e-9)
al.turn_lidar_own(2, 90.0)
al.revert()
check('Revert to start: the spin too', np.allclose(al.lid, T0) and abs(al.spin - 161.3) < 1e-9)
apply()

# -- changed outside: taken, never sent back -------------------------------------------------------
n = len(r.sent)
r.spin = 116.3                                  # (ros2 param set elsewhere)
text = al.check_external()
check('a spin changed outside the window: taken by itself, said', text is not None
      and abs(al.spin - 116.3) < 1e-9 and np.allclose(al.lid, frame(r.xyz, r.rpy, 116.3)), text)
apply()
check('...and not sent back (nothing new to send)', len(r.sent) == n, r.sent[n:])
al.turn_lidar_own(2, 5.0)
r.spin = 300.0                                  # changed outside while ours is waiting
check('...but not while a change of ours waits to go out', al.check_external() is None)
apply()
check('...ours goes out from the new one', abs(r.sent[-1][2] - 121.3) < 1e-9, r.sent[-1])
al.undo_last()
check('Undo after a take-over: the taken mount', abs(al.spin - 116.3) < 1e-9)

# -- Reload --------------------------------------------------------------------------------------------
r.xyz, r.spin = [-0.03, 0.0, 0.88], 200.0
al.reload()
check('Reload: both read again (the LiDAR as the bridge has it)', abs(al.spin - 200.0) < 1e-9
      and np.allclose(al.lid[:3, 3], [-0.03, 0.0, 0.88]))

# -- the window has the box ----------------------------------------------------------------------------
src = open(os.path.join(WS, 'robot', 'sensor_align.py')).read()
check('the window: a LiDAR-only box for its own axes, steps to 90 deg, and Reload',
      "Turn the LiDAR about its OWN axes" in src and "'45', '90'" in src
      and "('Reload from the robot', on_reload)" in src)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
