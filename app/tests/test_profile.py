#!/usr/bin/env python3
"""The motion profile (app/ctm/profile.py, 2026-11-24): accelerate, cruise, decelerate on a
path kept as planned. Synthetic paths, and real straight lines from the plain-URDF kinematics.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_profile.py
"""
import os
import sys
import types

import numpy as np
import yaml

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(APP)
sys.path.insert(0, APP)
from ctm import profile            # noqa: E402
import ctm.robot as robot          # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


def on_original_path(q_orig, q_new, tol=1e-9):
    """Every new waypoint lies on the joint-linear path through the original ones, in order."""
    seg = 0
    for p in q_new:
        while seg < len(q_orig) - 1:
            a, b = q_orig[seg], q_orig[seg + 1]
            d = b - a
            u = float(np.dot(p - a, d) / max(np.dot(d, d), 1e-18))
            if -1e-9 <= u <= 1 + 1e-9 and np.max(np.abs(a + u * d - p)) < 1e-7:
                break
            seg += 1
        else:
            return False
    return True


# -- the shape on a straight joint-space line --------------------------------------------------
q = np.linspace([0.0] * 7, [0.5, -0.2, 0.1, 0.3, 0.0, 0.1, -0.1], 21)
s = profile.joint_path_s(q)
t, qd, qdd, qq = profile.path_times(q, s, v_joint=[0.4] * 7, a_joint=[1.0] * 7)
sd = np.linalg.norm(qd, axis=1)
check('starts and ends at rest', np.allclose(qd[0], 0) and np.allclose(qd[-1], 0))
check('times increase', np.all(np.diff(t) > 0))
check('every joint within its speed', np.max(np.abs(qd)) <= 0.4 + 1e-6, np.max(np.abs(qd)))
check('every joint within its acceleration (finite differences, +15 %)', np.max(np.abs(qdd)) <= 1.15,
      np.max(np.abs(qdd)))
k = int(np.argmax(sd))
check('accelerates, cruises, decelerates (speed up to the middle, down after)',
      np.all(np.diff(sd[:k + 1]) >= -1e-6) and np.all(np.diff(sd[k:]) <= 1e-6))
check('the path is the same (all waypoints on the original line)', on_original_path(q, qq))

# a curved joint path: the curvature term respected
th = np.linspace(0, np.pi / 2, 40)
qc = np.zeros((40, 7))
qc[:, 0], qc[:, 1] = 0.6 * np.cos(th), 0.6 * np.sin(th)
t, qd, qdd, qq = profile.path_times(qc, profile.joint_path_s(qc), v_joint=[1.0] * 7, a_joint=[1.6] * 7)
check('a curved path: joint speed and acceleration within limits',
      np.max(np.abs(qd)) <= 1.0 + 1e-6 and np.max(np.abs(qdd)) <= 1.6 * 1.15,
      (np.max(np.abs(qd)), np.max(np.abs(qdd))))

# -- real straight lines (plain URDF): the same path, tool speed and acceleration in bounds -----
from ctm.kinematics import Arm, tcp_batch, ik_batch_rows   # noqa: E402
kin = Arm('left')
names = [f'openarm_left_joint{i}' for i in range(1, 8)]
P = yaml.safe_load(open(os.path.join(WS, 'robot', 'pick_place_states_left.yaml')))['states']
lim = np.array([(-3.49, 1.39), (-3.31, 0.17), (-1.57, 1.57), (-0.05, 2.44), (-1.57, 1.57),
                (-0.78, 0.78), (-1.57, 1.57)])
# a posture at a box (as a pick has it): pre_pick's tool 12 cm further out
qp = np.array(P['pre_pick_state']['joints'])
Tp = tcp_batch(kin, qp[None])[0]
Tb = Tp.copy()
Tb[:3, 3] += [0.12, 0.0, 0.0]
qb, okb, _ = ik_batch_rows(kin, Tb[None], qp[None], lim, iters=60)
q0 = np.asarray(qb).reshape(-1, 7)[0] if np.all(okb) else qp
T0 = tcp_batch(kin, q0[None])[0]


def real_line(direction, length):
    n = max(2, int(round(length / 0.005)) + 1)
    targets = []
    for k in range(n):
        T = T0.copy()
        T[:3, 3] = T0[:3, 3] + np.asarray(direction, float) * length * k / (n - 1)
        targets.append(T)
    qs, ok, _ = ik_batch_rows(kin, np.array(targets), q0[None], lim, iters=40)
    return np.asarray(qs).reshape(-1, 7) if np.all(ok) else None


def fake_node(**over):
    args = types.SimpleNamespace(motion_profile='on', line_boost=2.0, line_speed_max=0.16,
                                 line_accel=0.6, held_line_accel=0.12, held_line_speed=0.03,
                                 held_joint_speed=0.7, held_joint_accel=0.16)
    for k, v in over.items():
        setattr(args, k, v)
    n = types.SimpleNamespace(args=args, get_logger=lambda: types.SimpleNamespace(warn=print))
    n._on = lambda name, default=True: str(getattr(args, name, 'on' if default else 'off')) != 'off'
    for m in ('profile_line', '_tool_arc', 'LINE_JOINT_SPEED', 'LINE_JOINT_ACCEL'):
        attr = getattr(robot.RobotNode if hasattr(robot, 'RobotNode') else ROBOT, m)
        setattr(n, m, types.MethodType(attr, n) if callable(attr) else attr)
    n.retime = ROBOT.retime                          # (a staticmethod)
    return n


ROBOT = next(c for c in vars(robot).values() if isinstance(c, type) and hasattr(c, 'profile_line'))
robot.RobotNode = ROBOT
from moveit_msgs.msg import RobotTrajectory          # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint   # noqa: E402


def traj_of(qs, duration=1.0):
    jt = JointTrajectory(joint_names=names)
    for i, qq in enumerate(qs):
        p = JointTrajectoryPoint(positions=[float(v) for v in qq])
        tt = duration * i / max(len(qs) - 1, 1)
        p.time_from_start.sec, p.time_from_start.nanosec = int(tt), int((tt % 1) * 1e9)
        jt.points.append(p)
    return RobotTrajectory(joint_trajectory=jt)


print('\n  line                         old (constant)   new (profiled)   tool peak')
for label, direction, length, speed in (
        ('line in 5 cm (8 cm/s)', [-1, 0, 0], 0.05, 0.08),
        ('back out 10 cm with a box', [-1, 0, 0], 0.10, 0.03),
        ('lift 2 cm (1 cm/s)', [0, 0, 1], 0.02, 0.01),
        ('off the surface 3 cm, box', [-1, 0, 0], 0.03, 0.03)):
    qs = real_line(direction, length)
    if qs is None:
        check(f'{label}: IK for the test line', False)
        continue
    old = max(0.3, length / speed)
    tr = traj_of(qs)
    n = fake_node()
    new = n.profile_line('left', tr, length, speed)
    jt = tr.joint_trajectory
    qn = np.array([p.positions for p in jt.points])
    tn = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])
    pts = tcp_batch(kin, qn)[:, :3, 3]
    v_tool = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.diff(tn)
    held = speed <= 0.03 + 1e-9
    cap = min(2 * speed, 0.16)
    print(f'  {label:28s} {old:6.2f} s          {new:6.2f} s          {np.max(v_tool):.3f} m/s')
    check(f'{label}: the same path (every waypoint on the planned one)', on_original_path(qs, qn))
    check(f'{label}: tool speed <= {cap:.3f} m/s', np.max(v_tool) <= cap * 1.05, np.max(v_tool))
    a_tool = np.abs(np.diff(v_tool) / np.diff(tn)[1:])
    check(f'{label}: gentle start/stop (tool accel <= {0.12 if held else 0.6} m/s^2, +25 %)',
          np.percentile(a_tool, 95) <= (0.12 if held else 0.6) * 1.25, np.percentile(a_tool, 95))
    if not held:
        check(f'{label}: about as fast as before (within 10 %) -- gentle ends, no time lost',
              new <= old * 1.10, (new, old))
    check(f'{label}: arrives decelerating (the last 10 % of the way slower than the cruise)',
          np.mean(v_tool[-max(1, len(v_tool) // 10):]) < 0.6 * np.max(v_tool))
    if held:
        # (a short line is all start and stop: within 10 %; the longer ones faster)
        check(f'{label}: ' + ('faster than before' if length >= 0.05 else 'within 10 % of before'),
              new < old if length >= 0.05 else new <= old * 1.10, (new, old))

# -- the way back with a box (retrace) ---------------------------------------------------------
# a cuRobo-like approach move: 1.0 rad on the shoulder, min-jerk, 1.3 s -- retraced at 0.4 before
tt = np.linspace(0, 1.3, 66)
x = tt / 1.3
mj = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
qa = np.array(q0)[None] + np.outer(mj, [0.6, -0.5, 0.3, 0.4, 0.0, 0.2, 0.0])
old = 1.3 / 0.4
acc_old = np.max(np.abs(np.gradient(np.gradient(qa, tt, axis=0), tt, axis=0)), axis=0) * 0.4 ** 2
n = fake_node()
jt = traj_of(qa, 1.3).joint_trajectory
out = ROBOT._profiled_reverse(n, names, list(qa[-1]), jt, False)
qn = np.array([p.positions for p in out.points])
tn = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in out.points])
vn = np.array([p.velocities for p in out.points])
an = np.gradient(vn, tn, axis=0)
print(f'\n  way back with a box: old {old:.2f} s (uniform 0.4), new {tn[-1]:.2f} s; peak joint accel '
      f'old {np.max(acc_old):.2f}, new {np.max(np.abs(an)):.2f} rad/s^2')
check('way back: no joint accelerates harder than before (+5 % for finite differences)',
      np.all(np.max(np.abs(an), axis=0) <= np.maximum(acc_old, 0.2 * 0.16) * 1.05),
      (np.max(np.abs(an), axis=0), acc_old))
check('way back: from where it is to the start, at rest at both ends',
      np.allclose(qn[0], qa[-1]) and np.allclose(qn[-1], qa[0]) and np.allclose(vn[0], 0)
      and np.allclose(vn[-1], 0))
check('way back: the same path (reversed)', on_original_path(qa[::-1], qn))
check('way back: faster than before at the same peak acceleration', tn[-1] < old, (tn[-1], old))

# -- line_move uses it; off = as before ------------------------------------------------------
src = open(os.path.join(APP, 'ctm', 'robot.py')).read()
check('line_move times its line with the profile',
      'wanted = self.profile_line(arm, trajectory, length, speed or self.args.line_speed)' in src)
check('the guarded press keeps its constant contact speed (contact detection needs it)',
      "wanted = self.retime(trajectory, length,\n                             min(args.contact_speed, 0.01) if soft else args.contact_speed)" in src)
qs = real_line([1, 0, 0], 0.05)
n = fake_node(motion_profile='off')
d = n.profile_line('left', traj_of(qs), 0.05, 0.08)
check('--motion-profile off: the old constant speed (0.625 s for 5 cm at 8 cm/s)', abs(d - 0.625) < 1e-6, d)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
