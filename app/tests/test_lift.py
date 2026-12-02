#!/usr/bin/env python3
"""The lift after the touch (2026-11-23): straight up --lift-after-touch with the box on the cup,
before it is pulled out, so the box below (and what stands on it) is not dragged along. Fakes for
the flow; the plain-URDF kinematics for whether a 1 cm lift solves from real contact postures.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_lift.py
"""
import contextlib
import os
import sys
import types

import numpy as np
import yaml

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import ctm.touch as touch          # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


class Node:
    def __init__(self, lift=0.01, line_ok=True, trap=(['openarm_left_hand', 'held_left'], [])):
        self.args = types.SimpleNamespace(lift_after_touch=lift)
        self.log = []
        self.line_ok = line_ok
        self.trap = trap
        self.exempt = None
        self.halt = types.SimpleNamespace(is_set=lambda: False)

    def lookup(self, base, frame):
        m = np.eye(4)
        m[:3, 3] = [0.5, 0.1, 0.6]
        return m

    def octomap_trap(self, arm):
        return self.trap

    @contextlib.contextmanager
    def stuck_out(self, arm, links=()):
        self.exempt = list(links)
        try:
            yield True
        finally:
            self.exempt = None

    def settle(self, arm, q, timeout=1.0):
        self.log.append(('settle', timeout))

    def line_move(self, arm, position, quat, label, speed=None, check=True):
        self.log.append((label, np.round(position, 4).tolist(), self.exempt, speed))
        return [0.0] * 7 if self.line_ok else None


def run(**kw):
    n = Node(**kw)
    said = []
    t = types.SimpleNamespace(node=n, say=lambda text, loud=False: said.append(text),
                              phase=lambda p: None,
                              last_touch={'out_short': np.array([0.47, 0.1, 0.6])})
    lift = touch.TouchMixin._lift_after_touch(t, 'left', [0, 0, 0, 1])
    return lift, n.log, said, t.last_touch


lift, log, said, lt = run()
check('lifts 10 mm straight up from where the cup is, slowly',
      np.allclose(lift, [0, 0, 0.01]) and log and log[0][1] == [0.5, 0.1, 0.61] and log[0][3] == 0.01,
      log)
check('... with the hand and the box let through the map for that move',
      log[0][2] == ['openarm_left_hand', 'held_left'], log)
check('... and the back-out starts at that height', np.allclose(lt['out_short'], [0.47, 0.1, 0.61]),
      lt['out_short'])
check('says so', any('lifted the box 10 mm' in s for s in said), said)
lift, log, said, lt = run(line_ok=False)
check('no straight line up: no lift, says so, backs out as before',
      not np.any(lift) and np.allclose(lt['out_short'], [0.47, 0.1, 0.6])
      and any('could not lift' in s for s in said), said)
lift, log, said, lt = run(lift=0.0)
check('--lift-after-touch 0: nothing', not np.any(lift) and not log, log)
lift, log, said, lt = run(trap=(['openarm_left_hand'], [('openarm_left_hand', 'box_3')]))
check('something real touching too: not let through the map (the line checks it)',
      log and log[0][2] == [], log)

src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check('in the press loop: on every press that got to the face (also "no contact felt"), not a TOP DOWN pick',
      "reached = 'STOPPED' not in how and 'line ended' not in how" in src
      and "if reached and not self.top_down:\n"
      "                            lifted = self._lift_after_touch(arm, quat)" in src)
check('... it settles up there before the pull', any(e[0] == 'settle' for e in run()[1]), run()[1])
check('default lift 20 mm', "_opt(args, 'lift_after_touch', 0.02)" in src)
check('the weighing and the way out use the lifted height (straight to NEAR, no dip, 2026-11-24)',
      "node.line_move(arm, short + offset + lifted, quat,\n                                      f'{arm} off the surface'" in src
      and 'short - way * REWEIGH' not in src and "f'{arm} to weigh'" not in src
      and "self.last_touch['out_to'] = approach + offset + lifted" in src)
check('pressing again: down by the lift first',
      "node.line_move(arm, short + offset, quat, f'{arm} down again', speed=0.02)" in src)

# -- does a 1 cm lift solve from real contact postures? (plain URDF) ---------------------------------
import ctm.robot as robot          # noqa: E402
import ctm.reach_fast as rf        # noqa: E402
import ctm.tools as tools          # noqa: E402
from ctm.kinematics import ik_batch_rows, joint_margin, tcp_batch  # noqa: E402
ROBOT = next(c for c in vars(robot).values() if isinstance(c, type) and hasattr(c, 'candidates'))
args = types.SimpleNamespace(standoff=0.10, min_standoff=0.04, touch_offset=0.0, limit_margin=0.10,
                             free_roll='on', past_contact=0.02, face_first=True, vacuum_lean=30,
                             vacuum_face_max=20.0, correction_room=0.025)
tools.apply(args, tools.load())
args.tools = tools.load()
node = types.SimpleNamespace(args=args, pick_normal=np.array([-1.0, 0.0, 0.0]), retract=None)
node.joint_limits = types.MethodType(ROBOT.joint_limits, node)
node.lookup = lambda a, b: None
node.candidates = types.MethodType(ROBOT.candidates, node)
P = yaml.safe_load(open(os.path.join(os.path.dirname(APP), 'robot',
                                     'pick_place_states_left.yaml')))['states']
app = types.SimpleNamespace(node=node, pose=lambda arm, n: P[n]['joints'])
lim = np.array(node.joint_limits('left'), float)
kin = rf._kin(node, 'left')
start = np.array(P['pre_pick_state']['joints'])
cam = np.array([0.03, 0.067, 0.58])
for name, pt in (('bottom row', [0.45, 0.12, 0.44]), ('middle row', [0.50, 0.15, 0.58]),
                 ('top row (55 cm ahead)', [0.56, 0.15, 0.71])):
    pt = np.array(pt)
    entries, _info = rf.rank(app, 'left', pt, pt, cam, start)
    best = sorted([e for e in entries if e['margin_ok']], key=lambda e: e['oblique'])[:5]
    ok = 0
    for e in best:
        q0 = np.asarray(e['q_contact'], float)
        T0 = tcp_batch(kin, q0[None])[0]
        T1 = T0.copy()
        steps = [T0.copy() for _ in range(5)]
        for k, s in enumerate(np.linspace(0.004, 0.02, 5)):
            steps[k][2, 3] += s
        q, good, _err = ik_batch_rows(kin, np.array(steps), q0[None], lim, iters=30)
        q = np.asarray(q).reshape(-1, 7)
        if np.all(good) and joint_margin(q, lim).min() > 0.02 and np.max(np.abs(q[-1] - q0)) < 0.15:
            ok += 1
    check(f'{name}: a 20 mm lift solves from the contact posture ({ok} of {len(best)} best ways in)',
          len(best) > 0 and ok == len(best), (ok, len(best)))

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
