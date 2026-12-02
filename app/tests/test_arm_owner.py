#!/usr/bin/env python3
"""2026-11-23: the boot walk drove the arms while the web GUI was picking (the right arm to
navigation via home, the left one mid-pick), and the web GUI's remembered "pick mode" let picks
start from wherever the arms were. Plus the spot check on a thin (20 mm) box. Fakes only:

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_arm_owner.py
"""
import os
import sys
import threading
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(APP)
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(WS, 'robot'))
import boot_pre_pick as bpp       # noqa: E402
import ctm.modes as modes          # noqa: E402
import ctm.touch as touch          # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


def walker(nodes=(), joints=None):
    w = types.SimpleNamespace(lock=threading.Lock(), joints=dict(joints or {}), rest=None,
                              moving=False, stood_down=None, said=[])
    w.get_node_names_and_namespaces = lambda: [(n, '/') for n in nodes]
    w.get_logger = lambda: types.SimpleNamespace(warn=w.said.append, info=w.said.append,
                                                 error=w.said.append)
    for m in ('other_driver', 'check', 'note_rest', 'execute', 'run'):
        setattr(w, m, types.MethodType(getattr(bpp.BootPrePick, m), w))
    return w


J = {f'openarm_{a}_joint{i}': 0.1 * i for a in ('left', 'right') for i in range(1, 8)}

# -- the boot walk stands down -------------------------------------------------------------------
w = walker()
check('nobody else: the boot walk carries on', w.other_driver() is None)
w = walker(nodes=['move_group', 'click_to_move'])
why = w.other_driver()
check('the web GUI / pick stack up (click_to_move on the graph): it stands down',
      why and 'click_to_move' in why, why)
w = walker(joints=J)
w.note_rest()
w.joints['openarm_right_joint1'] += 0.2
why = w.other_driver()
check('the arms moved 0.2 rad without it: it stands down', why and 'moved' in why, why)
w = walker(joints=J)
w.note_rest()
w.joints['openarm_right_joint1'] += 0.01
check('a 0.01 rad sag: not a reason', w.other_driver() is None)
w = walker(joints=J)
w.note_rest()
w.moving = True
w.joints['openarm_right_joint1'] += 0.3
check('its own motion moving the arms: not a reason', w.other_driver() is None)

# its motion running when the web GUI comes up: cancelled at once
class Fut:
    def __init__(self, value=None, done=False):
        self.value, self.done_ = value, done
        self.cbs = []

    def add_done_callback(self, cb):
        if self.done_:
            cb(self)
        else:
            self.cbs.append(cb)

    def result(self):
        return self.value


cancelled = []
handle = types.SimpleNamespace(accepted=True, get_result_async=lambda: Fut(),   # never finishes
                               cancel_goal_async=lambda: cancelled.append(True))
w = walker(joints=J)
w.execute_client = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True,
                                         send_goal_async=lambda goal: Fut(handle, True))
names = {'list': []}
w.get_node_names_and_namespaces = lambda: [(n, '/') for n in names['list']]
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint   # noqa: E402
jt = JointTrajectory(joint_names=list(J)[:7])
p = JointTrajectoryPoint(positions=[0.0] * 7)
p.time_from_start.sec = 5
jt.points.append(p)
timer = threading.Timer(0.5, lambda: names['list'].append('click_to_move'))
timer.start()
try:
    w.execute(jt)
    raised = False
except bpp.StandDown:
    raised = True
check('its motion running, the web GUI comes up: the motion is cancelled and it stops',
      raised and cancelled == [True] and not w.moving, (raised, cancelled))
w = walker(nodes=['click_to_move'])
w._run = lambda: (w.check(), 'went on')[1]
check('run(): standing down is not an error (exit 0)', w.run() is True)

# -- pick mode follows the joints, not a remembered flag ------------------------------------------
def gui(mode, at):
    moved = []
    m = types.SimpleNamespace(mode=mode, say=lambda text, loud=False: None)
    m.detect_mode = lambda: 'pick' if at else None
    m.go_mode = lambda md: moved.append(md) or True
    m.ensure_pick_mode = types.MethodType(modes.ModesMixin.ensure_pick_mode, m)
    return m, moved


m, moved = gui('pick', at=False)
m.ensure_pick_mode()
check('"pick mode" remembered but the arms are elsewhere (the boot walk moved them): back to pre_pick',
      moved == ['pick'], moved)
m, moved = gui('pick', at=True)
m.ensure_pick_mode()
check('really at pre_pick: no move', moved == [], moved)
src = open(os.path.join(APP, 'web_gui.py')).read()
check('no web GUI call skips the check on the remembered mode',
      "self.mode != 'pick' and not self.ensure_pick_mode()" not in src)

# -- the spot check on a thin box ----------------------------------------------------------------
t = types.SimpleNamespace(node=None, SPOT_GONE_M=touch.TouchMixin.SPOT_GONE_M,
                          SPOT_SAME_M=touch.TouchMixin.SPOT_SAME_M,
                          SPOT_SHARE=touch.TouchMixin.SPOT_SHARE)
d0 = np.full((480, 640), 0.52, np.float32)
mask = np.zeros_like(d0, bool)
mask[200:240, 300:340] = True


def spot(after, deep):
    t.node = types.SimpleNamespace(averaged_depth=lambda n: (after, None))
    return touch.TouchMixin._spot_check(t, {'mask': mask, 'depth': d0, 'n': int(mask.sum()),
                                            'box_depth': deep})


after = d0.copy()
after[mask] = 0.52 + 0.02                         # what was behind the 20 mm box
got, text = spot(after, 0.020)
check('a 20 mm box gone (2 cm deeper behind it): "left its spot"', got is True, text)
got, text = spot(after, None)
check('... with no box depth known: "cannot tell", as before', got is None, text)
after[mask] = 0.52 + 0.004
got, text = spot(after, 0.020)
check('a 20 mm box still there (4 mm noise): "still in its spot"', got is False, text)
after[mask] = 0.52 + 0.06
got, text = spot(after, 0.054)
check('the 54 mm box gone: unchanged thresholds', got is True, text)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
