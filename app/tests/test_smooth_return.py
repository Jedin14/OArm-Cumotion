#!/usr/bin/env python3
"""2026-11-25: after the last press, ONE motion back -- up off the box below, straight out
until the box on the cup is clear of its spot (further while it still stands in something),
back onto the way it came, the way in backwards (or a plan from the clear point) -- one
trajectory, one profile. 09:19-09:22 that morning: the line back solved 93 %, a 47 s
"retreat" plan, the box (attached at the saved 125 x 125 x 54, the face seen 72 x 53) in the
map, every plan refused, the arm out with the vacuum on. Fakes only: no ROS graph, nothing
moves. The fake arm's first three joints ARE the tool's x y z.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_smooth_return.py
"""
import contextlib
import os
import sys
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import ctm.robot as robot          # noqa: E402
import ctm.touch as touch          # noqa: E402
from ctm import profile            # noqa: E402
from ctm.common import arm_joints  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402
from moveit_msgs.msg import RobotTrajectory  # noqa: E402

touch.time.sleep = lambda s: None
ROBOT = next(c for c in vars(robot).values() if isinstance(c, type) and hasattr(c, 'path_trajectory'))
FAILS = []
NAMES = arm_joints('left')
WAY = np.array([1.0, 0.0, 0.0])          # the tool goes in along +x
CONTACT = np.array([0.50, 0.26, 0.58])
APPROACH = CONTACT - WAY * 0.10
START = np.array([0.10, 0.30, 0.50])


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


def q_of(p):
    return list(np.asarray(p, float)) + [0.0] * 4


def traj(points, dt=0.1, names=NAMES):
    jt = JointTrajectory()
    jt.joint_names = list(names)
    for k, p in enumerate(points):
        pt = JointTrajectoryPoint()
        pt.positions = q_of(p) if len(p) == 3 else list(p)
        t = k * dt
        pt.time_from_start.sec, pt.time_from_start.nanosec = int(t), int((t % 1) * 1e9)
        jt.points.append(pt)
    r = RobotTrajectory()
    r.joint_trajectory = jt
    return r


def line(a, b, step=0.005):
    n = max(2, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)) + 1)
    return [np.asarray(a) + (np.asarray(b) - np.asarray(a)) * k / (n - 1) for k in range(n)]


class Node:
    LINE_JOINT_SPEED = ROBOT.LINE_JOINT_SPEED
    LINE_JOINT_ACCEL = ROBOT.LINE_JOINT_ACCEL

    def __init__(self, stop_out=None, blocked=None, way_in_clear=True, plan_ok=True,
                 run_ok=True):
        self.args = types.SimpleNamespace(smooth_return='on', lift_after_touch=0.02,
                                          held_line_speed=0.03, line_boost=2.0, line_speed_max=0.16,
                                          held_line_accel=0.12, held_joint_speed=0.7,
                                          held_joint_accel=0.16, velocity=1.0, fast_line_speed=0.08,
                                          held_velocity=0.4)
        self.tcp = CONTACT.copy()
        self.held = {'left': {'extents': [0.063, 0.082, 0.064]}}   # 53 x 72 face + 10, 54 + 10 deep
        self.halt = types.SimpleNamespace(is_set=lambda: False)
        self.stop_out = stop_out          # lifted, the line goes no further back than this (m)
        self.blocked = blocked or (lambda p: [])                    # tool point -> contacts
        self.way_in_clear, self.plan_ok, self.run_ok = way_in_clear, plan_ok, run_ok
        self.exempt = None
        self.log = []
        self.ran = []
        for m in ('path_trajectory', 'ref_limits', 'run_joint_trajectory'):
            setattr(self, m, types.MethodType(getattr(ROBOT, m), self)
                    if m != 'ref_limits' else ROBOT.ref_limits)

    def get_logger(self):
        return types.SimpleNamespace(warn=print, info=print, error=print)

    def lookup(self, base, frame):
        m = np.eye(4)
        m[:3, 3] = self.tcp
        return m

    def arm_positions(self, arm):
        return q_of(self.tcp)

    def octomap_trap(self, arm):
        return (['held_left', 'openarm_left_hand'], [])

    @contextlib.contextmanager
    def stuck_out(self, arm, links=(), held=True):
        self.exempt = (tuple(links), held)
        self.log.append(('exempt', tuple(links), held))
        try:
            yield True
        finally:
            self.exempt = None

    def held_leaving(self, arm):
        return contextlib.nullcontext()

    def fingers_touching(self, arm):
        return contextlib.nullcontext()

    def line_move(self, *a, **k):
        return q_of(self.tcp)

    def cartesian_plan(self, arm, position, quat, start_joints=None, check=True, via=None):
        a = self.tcp if start_joints is None else np.asarray(start_joints[:3])
        pts = []
        for wp in [p for p, _q in (via or [])] + [position]:
            pts += line(a, wp)[(1 if pts else 0):]
            a = wp
        # a joint limit with the tool lifted (the 09:19:57 line: 93 % of 10 cm, at +20 mm)
        keep = len(pts)
        if self.stop_out is not None:
            for k, p in enumerate(pts):
                if p[2] > CONTACT[2] + 0.005 and CONTACT[0] - p[0] > self.stop_out + 1e-9:
                    keep = k
                    break
        frac = keep / len(pts)
        self.log.append(('line', 'checked' if check else 'unchecked',
                         self.exempt is not None, start_joints is not None))
        if keep < 2:
            return 0.0, None, None
        pts = pts[:keep]
        return frac, traj(pts), q_of(pts[-1])

    def tool_points(self, arm, names, q):
        return np.asarray(q, float)[:, :3]

    def state_contacts(self, arm, q):
        return self.blocked(np.asarray(q[:3], float))

    def segment_is_clear(self, arm, a, b):
        return True

    def path_is_clear(self, arm, trajectory, every=3):
        return self.way_in_clear

    def plan_joints(self, arm, positions, velocity=None, tries=2, start=None):
        self.log.append(('plan', tuple(np.round(start[:3], 3))))
        if not self.plan_ok:
            return -1, None
        return 1, traj(line(start[:3], positions[:3], 0.02))

    def execute(self, trajectory, label, timeout=60.0, **k):
        jt = trajectory.joint_trajectory
        self.ran.append((label, jt))
        if self.run_ok:
            self.tcp = np.array(jt.points[-1].positions[:3])
        return self.run_ok, False


class T(touch.TouchMixin):
    def __init__(self, node):
        self.node = node
        self.top_down = False
        self.said = []
        self.last_touch = None

    def phase(self, p):
        pass

    def say(self, text, loud=False):
        self.said.append(text)

    def return_target(self, arm, lt):
        return q_of(START)

    def on_returning(self, *a):
        self.node.log.append(('returning',))


def lt_now():
    return {'arm': 'left', 'way': WAY, 'quat': [0, 0, 0, 1], 'out_to': APPROACH.copy(),
            'trajectory': traj(line(START, APPROACH, 0.02)), 'standoff': 0.10, 'held': True,
            'pressed': True, 'contact_tcp': CONTACT.copy(), 'out': False}


def run(node, holding=True):
    t = T(node)
    lt = lt_now()
    got = t._smooth_return('left', lt, holding, {'lift': True})
    return got, t, lt


# -- the plain case: one motion, the way it came -------------------------------------------------
node = Node()
got, t, lt = run(node)
check('one motion back: "home", ONE trajectory run', got == 'home' and len(node.ran) == 1, (got, node.ran))
q = np.array([p.positions[:3] for p in node.ran[0][1].points])
check('...it starts at the press and ends where the pick started', np.allclose(q[0], CONTACT)
      and np.allclose(q[-1], START, atol=1e-6), (q[0], q[-1]))
up = np.nonzero(q[:, 2] >= CONTACT[2] + 0.019)[0]
check('...up 20 mm first, before it moves out (off the box below)',
      len(up) and abs(q[up[0], 0] - CONTACT[0]) < 1e-6, q[:6])
need = 0.064 + touch.TouchMixin.BOX_CLEAR_M
k_out = np.nonzero(CONTACT[0] - q[:, 0] >= need - 1e-6)[0][0]
check('...still lifted until the box is out of its spot (its depth + 3 cm)',
      np.all(q[:k_out + 1, 2][up[0]:] >= CONTACT[2] + 0.0199), q[:k_out + 2])
k_app = np.nonzero(np.all(np.abs(q - APPROACH) < 1e-6, axis=1))[0]
check('...then back down onto the approach point it came through, and the way in backwards',
      len(k_app) == 1 and k_app[0] > k_out, k_app)
pts = node.ran[0][1].points
t_s = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in pts])
v = np.array([p.velocities for p in pts])
inner = np.max(np.abs(v[1:-1]), axis=1)
check('...never at rest between its ends (no stop and settle between the pieces)',
      np.all(inner > 1e-6) and np.allclose(v[0], 0) and np.allclose(v[-1], 0),
      (inner.min(), np.argmin(inner)))
speed = np.linalg.norm(np.diff(q, axis=0), axis=1) / np.diff(t_s)
check('...gentle while the box leaves its spot (<= 6 cm/s) and the lift <= 2 cm/s',
      speed[:k_out].max() <= 0.0605 and speed[:up[0]].max() <= 0.0205,
      (speed[:up[0]].max(), speed[:k_out].max()))
check('...the line out planned with the hand / box let through the map (their own spot)',
      ('exempt', ('held_left', 'openarm_left_hand'), True) in node.log
      and ('line', 'checked', True, False) in node.log, node.log)
check('...and back down onto the way in planned with everything counted, the box too',
      ('line', 'checked', False, True) in node.log, node.log)
check('...no planning (the way it came is clear with the box)', not any(e[0] == 'plan' for e in node.log))
check('...said once, how', any('back in one motion' in s and 'then the way it came' in s
                              for s in t.said), t.said)
check('...PICK ALL told it is on its way back before it runs', ('returning',) in node.log)

# -- the 09:19:57 case: lifted, the line out goes only 9.3 cm ------------------------------------
node = Node(stop_out=0.093)
got, t, lt = run(node)
q = np.array([p.positions[:3] for p in node.ran[0][1].points]) if node.ran else None
check('lifted, the line out stops at 9.3 cm (the box needs 9.4 - 2 mm): taken - ONE motion, '
      'no 47 s "retreat" plan, no planning at all', got == 'home' and len(node.ran) == 1
      and not any(e[0] == 'plan' for e in node.log), (got, t.said))
check('...from 9.3 cm out onto the way in (down to the approach point), the way in backwards',
      q is not None and np.allclose(q[-1], START, atol=1e-6)
      and len(np.nonzero(np.all(np.abs(q - APPROACH) < 1e-6, axis=1))[0]) == 1, q[-25:] if q is not None else None)
node = Node(stop_out=0.06)
got, t, lt = run(node)
q = np.array([p.positions[:3] for p in node.ran[0][1].points]) if node.ran else None
check('lifted it goes only 6 cm (the box not out): straight out without the lift instead, one motion',
      got == 'home' and len(node.ran) == 1 and q is not None and q[:, 2].max() < CONTACT[2] + 1e-6,
      (got, t.said))

# -- the box still in something at the end: further out, then planned from there ---------------
node = Node(blocked=lambda p: [('held_left', '<octomap>', (0, 0, 0))] if p[0] > 0.385 else [])
got, t, lt = run(node)
q = np.array([p.positions[:3] for p in node.ran[0][1].points]) if node.ran else None
check('the box still stands in the map at the approach point: further out along the tool, '
      'then a plan from where it is clear - still ONE motion',
      got == 'home' and len(node.ran) == 1 and any(e[0] == 'plan' for e in node.log)
      and q is not None and q[:, 0].min() <= 0.385, (got, t.said, node.log[-3:]))
check('...said why it went further', got == 'home' and any('planned from there' in s for s in t.said), t.said)

# -- the way in not clear with the box: a plan from the clear point -----------------------------
node = Node(way_in_clear=False)
got, t, lt = run(node)
check('the way in backwards not clear with the box: planned from the clear point, one motion',
      got == 'home' and len(node.ran) == 1 and ('plan', tuple(np.round(APPROACH, 3))) in node.log,
      (got, node.log))

# -- nothing works: nothing moved, the caller goes step by step ---------------------------------
node = Node(way_in_clear=False, plan_ok=False)
got, t, lt = run(node)
check('no way home from the clear point at all: None (nothing moved), said', got is None
      and not node.ran and any('no one-motion way back' in s for s in t.said), (got, t.said))

# -- a run that stops part-way: "part" -----------------------------------------------------------
node = Node(run_ok=False)
got, t, lt = run(node)
check('the run does not complete: "part" (on from where it is)', got == 'part', got)

# -- no box held: the same motion, out to the approach point ------------------------------------
node = Node()
node.held = {}
got, t, lt = run(node, holding=False)
check('no box held (the press got there): one motion as well', got == 'home' and len(node.ran) == 1)

# -- the press loop hands over; return_to_start runs it, then the drop part ----------------------
src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check('the last press (it got to the box) -> the one motion, no lift / weigh stop first',
      "if reached and self._smooth_on():" in src and "self.last_touch['smooth'] = {'lift'" in src)
calls = []
t = T(Node())
t.last_touch = lt_now()
t.last_touch['smooth'] = {'lift': True}
t._smooth_return = lambda arm, lt, holding, smooth: (calls.append('smooth') or 'home')
t._return_rest = lambda arm, lt, holding, arrived=False: (calls.append(('rest', arrived)),
                                                          setattr(t, 'last_touch', None))
t._exempt = contextlib.ExitStack()
ok = t.return_to_start()
check('return_to_start: the one motion, then the spot check / drop with arrived=True',
      ok and calls == ['smooth', ('rest', True)], calls)
calls = []
t = T(Node())
t.last_touch = lt_now()
t.last_touch['smooth'] = {'lift': True}
t._smooth_return = lambda arm, lt, holding, smooth: None
t._lift_after_touch = lambda arm, quat: (calls.append('lift') or np.array([0, 0, 0.02]))
t._back_out = lambda arm, lt, holding: calls.append('back_out')
t._return_rest = lambda arm, lt, holding, arrived=False: (calls.append(('rest', arrived)),
                                                          setattr(t, 'last_touch', None))
t._exempt = contextlib.ExitStack()
t.return_to_start()
check('...no one motion possible: the lift, then step by step as before',
      calls[:2] == ['lift', 'back_out'] and ('rest', False) in calls, calls)
check('...a later RETURN goes step by step (the one motion offered once)',
      'smooth' not in (t.last_touch or {}), t.last_touch)

# -- the profile: one limit per waypoint ----------------------------------------------------------
qq = np.linspace(0, 1, 40)[:, None] * np.ones((1, 2))
s = profile.joint_path_s(qq)
cap = np.where(np.arange(40) < 20, 0.05, np.inf)
tt, qd, _qdd, _q = profile.path_times(qq, s, v_path=cap, a_path=1.0, v_joint=[1, 1], a_joint=[2, 2])
spd = np.diff(s) / np.diff(tt)
check('profile: a slow zone and a fast one in one profile', spd[:18].max() <= 0.0505 and spd[25:].max() > 0.2,
      (spd[:18].max(), spd[25:].max()))

# -- the box attached is the box seen ----------------------------------------------------------------
psrc = open(os.path.join(APP, 'pick_stack.py')).read()
check('the face seen is no face of the saved size: the box seen is attached (wins), with the saved depth',
      "self._held_from_model(target, seen, depth_mm=known[2], wins=True)" in psrc
      and "if picked and picked.get('wins'):" in src)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
