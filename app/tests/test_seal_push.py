#!/usr/bin/env python3
"""The seal push (2026-11-24): once the press has felt the box, on along the tool --seal-push
(6 mm), slowly, so the soft cup squashes enough to seal -- instead of the second press the weighing
used to ask for. Fakes only (nothing moves).

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_seal_push.py
"""
import contextlib
import os
import sys
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import ctm.touch as touch          # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


class Node:
    def __init__(self, seal=0.006, ok=True):
        self.args = types.SimpleNamespace(seal_push=seal, press_hand_free='on', press_coax_deg=3.0)
        self.moves, self.exempt, self.ok, self.settled = [], [], ok, []

    @contextlib.contextmanager
    def press_touching(self, arm):
        self.exempt.append('hand')
        try:
            yield
        finally:
            self.exempt.pop()

    def line_move(self, arm, position, quat, label, speed=None, check=True):
        self.moves.append((label, np.round(position, 4).tolist(), speed, list(self.exempt)))
        return [0.1] * 7 if self.ok else None

    def settle(self, arm, q, timeout=1.0):
        self.settled.append(timeout)


def run(seal=0.006, ok=True, free=True):
    n = Node(seal, ok)
    said = []
    t = types.SimpleNamespace(node=n, say=lambda text, loud=False: said.append(text),
                              _press_hand_free=lambda quat, way, arm=None: free)
    tcp = np.eye(4)
    tcp[:3, 3] = [0.40, 0.10, 0.45]
    pushed = touch.TouchMixin._seal_push(t, 'left', tcp, [2.0, 0.0, 0.0], [0, 0, 0, 1])
    return pushed, n, said


pushed, n, said = run()
check('pushes 6 mm on along the tool from where it touched, at 1 cm/s',
      pushed == 0.006 and n.moves and n.moves[0][1] == [0.406, 0.1, 0.45] and n.moves[0][2] == 0.01, n.moves)
check('...with the hand let through the map when the press is coaxial (as the press itself)',
      n.moves[0][3] == ['hand'], n.moves)
check('...and settles there before holding', n.settled == [0.3], n.settled)
pushed, n, said = run(free=False)
check('not coaxial: only the fingers let through (the press\'s own exemption)', n.moves[0][3] == [], n.moves)
pushed, n, said = run(seal=0.0)
check('--seal-push 0: no push', pushed == 0.0 and not n.moves)
pushed, n, said = run(ok=False)
check('the push does not solve: holds where it touched, says so', pushed == 0.0
      and any('could not push' in s for s in said), said)

src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check('only after a real touch at the surface (not a stop short, not "no contact felt")',
      "if touched and at_surface and tcp_now is not None:\n"
      "                        pushed = self._seal_push(arm, tcp_now, way, quat)" in src)
import click_to_move as ctm_app    # noqa: E402
a = ctm_app.make_parser().parse_args([])
check('default --seal-push 11 mm (6 + the 5 mm deeper of 2026-11-26)', a.seal_push == 0.011, a.seal_push)
check('default --past-contact 25 mm (20 + 5, 2026-11-26)', a.past_contact == 0.025, a.past_contact)
check('--top-past-contact unchanged at 4 cm', a.top_past_contact == 0.04, a.top_past_contact)
pt = touch.TouchMixin.__new__(touch.TouchMixin)
pt.node, pt.top_down = types.SimpleNamespace(args=a), False
check('the press tries 25 mm past first, then 2 cm / 1 cm / 3 mm as before',
      pt._past_list() == [0.025, 0.02, 0.01, 0.003], pt._past_list())

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
