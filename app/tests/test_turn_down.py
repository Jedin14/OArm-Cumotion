#!/usr/bin/env python3
"""2026-11-26: TOP DOWN, the wrist's turn down must end on the arm posture the reach check
verified. 12:07:30 and 12:13:49 the level pose up there (IK seeded with that posture) came
back in ANOTHER posture, ~3 rad away in j1-j3: the turn ended in it, the line in did not
solve from there (12:07, "3.08 rad - too far for a joint step"), and the approach's checks,
still against the verified joints, read "a joint is 3020 mrad off its command" with the tip
4.5 mm from the target (12:13). Fakes only: no ROS graph, nothing moves.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_turn_down.py
"""
import os
import re
import sys

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import ctm.touch as touch          # noqa: E402

FAILS = []
DOWN_Q = [1.12, -3.14, -0.83, 0.83, 0.84, 0.16, -1.27]          # the posture checked
# the 12:13 log's "measured - expected" added: the other posture, same tool pose
FLIPPED = list(np.add(DOWN_Q, [-2.841, 3.020, 2.367, -0.003, 0.718, -0.112, -0.301]))
SAME_LEVEL = [1.10, -3.10, -0.80, 0.85, 0.20, 0.10, -0.60]      # level, the same posture
FLIP_LEVEL = list(np.add(FLIPPED, [0.0, 0.0, 0.0, 0.0, -0.6, 0.0, 0.6]))
DOWN_TCP = np.array([0.46, 0.09, 0.56])
DOWN_QUAT = (1.0, 0.0, 0.0, 0.0)


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


class Node:
    """back: what the turn UP from DOWN_Q gives (fraction, joints); ik: the seeded IK's
    answer; ends: where the turn DOWN from given level joints ends (else DOWN_Q)."""

    def __init__(self, back=(0.0, None), ik=None, ends=None, ik_rolls=None):
        self.back, self.ik, self.ends = back, ik, dict(ends or {})
        self.ik_rolls = ik_rolls                 # roll index -> IK answer (None: self.ik)
        self.calls, self.roll = [], -1
        self._last_quat = None

    def tcp_for_tip(self, tip, ray, arm):
        return np.asarray(tip, float) + np.array([0.0, 0.0, 0.04])

    def turn_steps(self, a, qa, b, qb, step_deg=10.0):
        return [((np.asarray(a) + np.asarray(b)) / 2, qa)]

    def solve_ik(self, arm, tcp, quat, seed):
        self.calls.append(('ik', list(seed)))
        if self.ik_rolls is not None:
            return self.ik_rolls.get(self._roll(quat))
        return self.ik

    def _roll(self, quat):
        key = tuple(np.round(quat, 6))
        if key != self._last_quat:
            self._last_quat, self.roll = key, self.roll + 1
        return self.roll

    def cartesian_plan(self, arm, position, quat, start_joints=None, check=True, via=None):
        if np.allclose(position, DOWN_TCP):                      # the turn down
            self.calls.append(('down', list(start_joints)))
            end = self.ends.get(tuple(np.round(start_joints, 4)), DOWN_Q)
            return 1.0, 'T', end
        self._roll(quat)
        self.calls.append(('up', list(start_joints)))          # the turn up from DOWN_Q
        fraction, q = self.back
        return fraction, ('T' if q is not None else None), q


class Fake(touch.TouchMixin):
    def __init__(self, node):
        self.node = node


def level(node):
    return Fake(node)._level_above('left', np.array([0.457, 0.087, 0.409]), 0.12,
                                   np.array([0.0, 0.0, 0.6]), DOWN_Q, DOWN_TCP, DOWN_QUAT)


k = lambda q: tuple(np.round(q, 4))

# 1. the turn up from the checked posture works: its end is the level pose, whatever IK says
n = Node(back=(1.0, SAME_LEVEL), ik=FLIP_LEVEL, ends={k(FLIP_LEVEL): FLIPPED})
got = level(n)
check('turned back from the checked posture: that level pose is used',
      got is not None and np.allclose(got['joints'], SAME_LEVEL), got)
check('... the IK answer not even asked', not any(c[0] == 'ik' for c in n.calls), n.calls)
check('... the turn up starts from the checked joints',
      n.calls[0] == ('up', DOWN_Q), n.calls[:1])

# 2. 12:13 replayed: no turn up, IK gives the other posture, its turn ends 3 rad away
n = Node(back=(0.4, None), ik=FLIP_LEVEL, ends={k(FLIP_LEVEL): FLIPPED})
got = level(n)
check('IK in another posture (its turn ends 3020 mrad off): not used -> None '
      '(the reach check tries the next posture)', got is None, got)
check('... all four rolls tried', sum(c[0] == 'up' for c in n.calls) == 4, n.calls)

# 3. no turn up, IK in the same posture: as before 2026-11-26
n = Node(back=(0.4, None), ik=SAME_LEVEL)
got = level(n)
check('IK in the same posture: used as before',
      got is not None and np.allclose(got['joints'], SAME_LEVEL), got)

# 4. the turn up only partly solves: its end is not the level pose
n = Node(back=(0.97, list(np.add(DOWN_Q, 0.05))), ik=SAME_LEVEL)
got = level(n)
check('a turn up that solved 97 %: its end not used, IK instead',
      got is not None and np.allclose(got['joints'], SAME_LEVEL), got)

# 5. turned back, but the turn down from there drifts more than TURN_SAME
drift = list(np.add(DOWN_Q, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, touch.TURN_SAME + 0.05]))
n = Node(back=(1.0, SAME_LEVEL), ik=None, ends={k(SAME_LEVEL): drift})
check('a turn down ending 0.2 rad off the checked posture: not used', level(n) is None)

# 6. inside TURN_SAME: used
near = list(np.add(DOWN_Q, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, touch.TURN_SAME - 0.05]))
n = Node(back=(1.0, SAME_LEVEL), ik=None, ends={k(SAME_LEVEL): near})
got = level(n)
check('a turn down ending 0.1 rad off: used',
      got is not None and np.allclose(got['joints'], SAME_LEVEL), got)

# 7. the next roll: roll 0 only the other posture, roll 90 the same one
n = Node(back=(0.4, None), ik_rolls={0: FLIP_LEVEL, 1: SAME_LEVEL},
         ends={k(FLIP_LEVEL): FLIPPED})
got = level(n)
check('roll 0 in another posture, roll 90 in the same: roll 90 used',
      got is not None and np.allclose(got['joints'], SAME_LEVEL) and n.roll == 1, (got, n.roll))

# 8. _posture_off
check('_posture_off: the 12:13 pair is 3020 mrad',
      abs(touch._posture_off(FLIPPED, DOWN_Q) - 3.020) < 1e-9)
check('_posture_off: missing joints = inf', touch._posture_off(None, DOWN_Q) == float('inf')
      and touch._posture_off(DOWN_Q[:6], DOWN_Q) == float('inf'))

# 9. the approach compares with where the turn ENDED (source: the block is inside touch())
src = open(touch.__file__).read()
body = src[src.index("lvl = plan.get('level')\n        # the joints the arm was last sent"):
           src.index("why_back = self._bad_arrival(arm, arrival, too_far, motor0, "
                     "'the approach')")]
check('the turn down\'s end joints are kept', "turned = node.line_move(arm, approach" in body)
check('the joint-move fallback ends on the checked joints', "turned = plan['above']" in body)
check('the settle before the corrections: against them',
      "node.settle(arm, above_q, timeout=args.settle_time)" in body)
check('the corrections (and their "going back"): against them',
      "'the approach', above_q, offset," in body)
check('the settle / hybrid arrival: against them', "self._arrive(arm, above_q," in body)
check('no plan[\'above\'] left as a reference after the turn',
      not re.search(r"settle\(arm, plan\['above'\]|'the approach', plan\['above'\]|"
                    r"_arrive\(arm, plan\['above'\]", body))
check('the return knows the posture the arm is in', "self.last_touch['above'] = above_q" in body)


if FAILS:
    print(f'\n{len(FAILS)} FAILED: ' + '; '.join(FAILS))
    sys.exit(1)
print('\nALL PASSED')
