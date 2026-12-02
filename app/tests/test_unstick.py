#!/usr/bin/env python3
"""2026-11-23: the arm out at the top row with voxels on itself and the box it held -- MoveIt
refused every plan home, RETURN too; and an empty box under --held-min-g read as "nothing".
Fakes only, no ROS graph, no robot:

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_unstick.py
"""
import contextlib
import os
import sys
import threading
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import ctm.robot as robot          # noqa: E402
import ctm.touch as touch          # noqa: E402
from ctm.common import OCTOMAP_NAME  # noqa: E402

touch.time.sleep = lambda s: None
robot.time.sleep = lambda s: None
ROBOT = next(c for c in vars(robot).values() if isinstance(c, type) and hasattr(c, 'stuck_out'))
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


# -- the exemption in MoveIt's collision matrix ------------------------------------------------
class Done:
    def __init__(self, v):
        self.v = v


def acm_node():
    from moveit_msgs.msg import AllowedCollisionMatrix, AllowedCollisionEntry
    names = ['openarm_body_link0', 'camera_link', 'openarm_left_link0', 'openarm_right_link0',
             'openarm_left_link6', 'openarm_left_link7', 'openarm_left_hand',
             'openarm_left_left_finger', 'openarm_left_right_finger', 'openarm_right_hand',
             'openarm_right_left_finger', 'openarm_right_right_finger', OCTOMAP_NAME]
    state = {'acm': AllowedCollisionMatrix(entry_names=names, entry_values=[
        AllowedCollisionEntry(enabled=[False] * len(names)) for _ in names])}

    def query(req):
        return Done(types.SimpleNamespace(scene=types.SimpleNamespace(
            allowed_collision_matrix=state['acm'])))

    def apply(req):
        state['acm'] = req.scene.allowed_collision_matrix
        return Done(types.SimpleNamespace(success=True))
    n = types.SimpleNamespace(
        scene_query=types.SimpleNamespace(wait_for_service=lambda timeout_sec: True,
                                          call_async=query),
        scene_apply=types.SimpleNamespace(wait_for_service=lambda timeout_sec: True,
                                          call_async=apply),
        wait=lambda f, t: f.v, _acm_lock=threading.RLock(),
        get_logger=lambda: types.SimpleNamespace(warn=print, error=print, info=print))
    for m in ('allow_grippers_in_octomap', '_allow_grippers_in_octomap', 'stuck_out', '_revoke',
              'octomap_trap'):
        setattr(n, m, types.MethodType(getattr(ROBOT, m), n))
    return n, state


def free(state, link):
    acm = state['acm']
    names = list(acm.entry_names)
    return bool(acm.entry_values[names.index(link)].enabled[names.index(OCTOMAP_NAME)])


n, st = acm_node()
with n.stuck_out('left', ['openarm_left_link6']):
    inside = {k: free(st, k) for k in ('openarm_left_hand', 'openarm_left_left_finger',
                                       'openarm_left_link6', 'openarm_left_link7',
                                       'openarm_right_hand', robot.held_id('left'),
                                       robot.tool_id('left'))}
check('stuck_out: hand, fingers, tool, held box and the named link6 free of the map',
      all(inside[k] for k in ('openarm_left_hand', 'openarm_left_left_finger',
                              'openarm_left_link6', robot.held_id('left'), robot.tool_id('left'))),
      inside)
check('... link7 (not named) and the other arm still checked',
      not inside['openarm_left_link7'] and not inside['openarm_right_hand'], inside)
after = {k: free(st, k) for k in ('openarm_left_hand', 'openarm_left_link6', robot.held_id('left'))}
check('after it: all checked again (link6 too, though only named inside)', not any(after.values()),
      after)

# -- what the arm stands in ---------------------------------------------------------------------
n.arm_positions = lambda arm: [0.0] * 7
n.state_contacts = lambda arm, q: [(OCTOMAP_NAME, 'openarm_left_hand', (0, 0, 0)),
                                   ('held_left', OCTOMAP_NAME, (0, 0, 0))]
links, others = n.octomap_trap('left')
check('octomap_trap: the hand and the held box in the map, nothing else',
      links == sorted(['openarm_left_hand', 'held_left']) and others == [], (links, others))
n.state_contacts = lambda arm, q: [(OCTOMAP_NAME, 'openarm_left_hand', (0, 0, 0)),
                                   ('openarm_left_hand', 'box_3', (0, 0, 0))]
links, others = n.octomap_trap('left')
check('... and a real object too: reported as "others"', others == [('openarm_left_hand', 'box_3')],
      others)

# -- the way home ------------------------------------------------------------------------------
HOME, DROP = [0.1] * 7, [0.9] * 7


class Node:
    def __init__(self, trap):
        self.args = types.SimpleNamespace(drop_hold=1.0, skip_empty_drop='on', spot_check='off',
                                          no_drop_x=None, velocity=1.0, drop_velocity=0.7)
        self.held = {'left': object()}
        self.log = []
        self.exempt = None
        self.trap = trap
        self.halt = types.SimpleNamespace(is_set=lambda: False)
        self.vertical = None

    def vertical_x(self, max_age=3.0):
        return None

    def state_contacts(self, arm, joints):
        return []

    def octomap_trap(self, arm):
        return self.trap

    @contextlib.contextmanager
    def stuck_out(self, arm, links=(), held=True):
        self.exempt = list(links)
        self.log.append(('exempt', tuple(links)))
        self.log.append(('held_free', held))
        try:
            yield True
        finally:
            self.exempt = None
            self.log.append(('revoked',))

    def held_leaving(self, arm):
        return contextlib.nullcontext()

    def settle(self, *a, **k):
        pass

    def path_is_clear(self, *a):
        return False

    def retrace(self, arm, traj, label, scale=1.0):
        self.log.append(('retrace', label, self.exempt is not None))
        return self.exempt is not None            # only with the arm let through the map

    def move_joints(self, arm, goal, label, **k):
        self.log.append(('move', label, self.exempt is not None))
        return False

    def detach_held(self, arm):
        self.held.pop(arm, None)

    def get_logger(self):
        return types.SimpleNamespace(warn=lambda m: None, info=lambda m: None)


class T(touch.TouchMixin):
    def __init__(self, node):
        self.node = node
        self.last_touch = 'x'
        self.last_contact = {'held': None}

    def _carry(self, lt, holding):
        return 0.02, 0.5

    def on_returning(self, *a):
        pass

    def return_target(self, arm, lt):
        return HOME

    def pose(self, arm, name):
        return DROP if name == 'drop_state' else HOME

    def _at_goal(self, arm, pose):
        return True

    def _leg(self, arm, key, goal, label, velocity=None, start=None, start_name=None,
             fallback=True):
        self.node.log.append(('leg', key))
        return True

    def phase(self, p):
        pass

    def say(self, text, loud=False):
        self.node.log.append(('say', text))

    def vacuum(self, arm, on):
        self.node.log.append(('vacuum', on))

    def on_dropped(self, arm):
        pass

    def _commanded(self, arm):
        return HOME

    def _pose_name(self, arm, j):
        return 'pre_pick_state'


def back_home(trap):
    nd = Node(trap)
    t = T(nd)
    t._return_rest('left', {'above': HOME, 'start': HOME, 'trajectory': [], 'held': True,
                            'pressed': True}, True)
    says = [e[1] for e in nd.log if e[0] == 'say']
    return nd.log, says


log, says = back_home((['held_left', 'openarm_left_hand'], []))
# 2026-11-24: a box on the cup hit the table -- the box is never let through the map on the
# way home any more (its own spot is cut out of the map instead, octomap_gater exclude_box)
check('voxels on the held box: NOT let through on the way home (it hit the table, 2026-11-24); said',
      not any(e[0] == 'exempt' for e in log)
      and any('box on the cup stands in the camera map' in s for s in says), log)
check('... nor in the automatic tries ("box let through" gone)',
      not any('box let through' in str(e) for e in log), log)
log, says = back_home((['openarm_left_hand'], []))
check('voxels on the hand only, a box on the cup: the hand let through, the box kept checked, home',
      ('exempt', ('openarm_left_hand',)) in log and ('held_free', False) in log
      and ('retrace', 'left return (the way in, map let through)', True) in log
      and ('revoked',) in log and any('out of it - home' in s for s in says)
      and ('leg', 'to_drop') in log, log)
check('... the automatic tries and RETURN were not needed',
      not any('trying again by itself' in s for s in says), says)
log, says = back_home((['openarm_left_hand'], [('openarm_left_hand', 'box_3')]))
check('the hand also against a real object: NOT let through, says what it touches',
      not any(e[0] == 'exempt' for e in log) and any('touches openarm_left_hand / box_3' in s
                                                     for s in says), says)
log, says = back_home(([], []))
check('nothing in the map (another cause): no exemption, the usual tries',
      not any(e[0] == 'exempt' for e in log) and any('trying again by itself' in s for s in says))

# -- the weighing --------------------------------------------------------------------------------
def weigh(grams, err=3.0):
    said = []
    node = types.SimpleNamespace(
        args=types.SimpleNamespace(held_min_g=30.0), held={},
        still_torque=lambda arm: [0.0] * 7, fingertip=lambda arm: np.zeros(3),
        lookup=lambda b, f: np.eye(4), held_grams=lambda arm, a, b, c: (grams, err))
    t = types.SimpleNamespace(node=node, last_contact={}, LIGHT_G=touch.TouchMixin.LIGHT_G,
                              say=lambda text, loud=False: said.append(text))
    v = touch.TouchMixin._weigh_held(t, 'left', [0.0] * 7, True)
    return v, said[-1], t.last_contact
for g, want in ((5.0, False), (13.0, None), (22.0, None), (29.0, None), (35.0, True), (-36.0, False)):
    v, text, lc = weigh(g)
    check(f'weighed {g:+.0f} g: {want}  ({text[:60]})', v is want and lc.get('held') is want, (v, text))

# -- the pick check ------------------------------------------------------------------------------
import web_gui                     # noqa: E402
GUI = next(c for c in vars(web_gui).values() if isinstance(c, type) and hasattr(c, '_combine_checks'))
me = types.SimpleNamespace(say=lambda *a, **k: None)
r = GUI._combine_checks(me, (False, 'missed', 'the cup holds nothing (weighed)', None),
                        (True, 'success', 'the box left its spot', None))
check('weighed nothing, the camera: gone -> success (a light box), not "dropped"',
      r[0] is True and r[1] == 'success' and 'light box' in r[2], r)
r = GUI._combine_checks(me, (False, 'missed', 'nothing', None), (False, 'missed', 'still there', None))
check('weighed nothing, still in its spot -> missed', r[0] is False and r[1] == 'missed', r)

# -- a mode button with the arm standing in the map (after a restart) ---------------------------
import ctm.modes as modes          # noqa: E402
nd = Node((['openarm_left_hand'], []))
nd.require_move_group = lambda: None
nd.arm_positions = lambda arm: [0.5] * 7
nd.move_joints = lambda arm, goal, label, **k: (nd.log.append(('move', label, nd.exempt is not None))
                                                or nd.exempt is not None or arm == 'right')
m = types.SimpleNamespace(node=nd, poses={'left': {'pre_pick_state': HOME}, 'right': {'pre_pick_state': HOME}},
                          say=lambda text, loud=False: nd.log.append(('say', text)), next_hint='')
for f in ('pose', 'go_mode', '_out_of_the_map', 'detect_mode', 'at_pose'):
    setattr(m, f, types.MethodType(getattr(modes.ModesMixin, f), m))
ok = m.go_mode('pick')
check('pick mode with the left hand in the map: let through once, gets there',
      ok and ('move', 'left to pre_pick_state (map let through)', True) in nd.log, nd.log)

# -- the 10:25 timeline: in the map after backing out -> no planning first ----------------------
nd = Node((['openarm_left_hand'], []))
t = T(nd)
t._return_rest('left', {'above': HOME, 'start': HOME, 'trajectory': [], 'held': True,
                        'pressed': True}, True)
first_moves = [e for e in nd.log if e[0] in ('move', 'retrace')]
check('standing in the map after backing out: straight back the way it came, no plan refused first',
      first_moves[:1] == [('retrace', 'left return (the way in, map let through)', True)]
      and not any(e[0] == 'move' for e in nd.log), first_moves)
nd = Node(([], []))
nd.path_is_clear = lambda *a: True
nd.retrace = lambda arm, traj, label, scale=1.0: (nd.log.append(('retrace', label, False)) or True)
t = T(nd)
t._return_rest('left', {'above': HOME, 'start': HOME, 'trajectory': [], 'held': True,
                        'pressed': True}, True)
check('not in the map, way clear: the plain retrace as before (no exemption)',
      ('retrace', 'left return', False) in nd.log and not any(e[0] == 'exempt' for e in nd.log), nd.log)

# -- no map re-take after the lift by default -----------------------------------------------------
src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check("the camera map is re-taken after the lift only with --relook-after-lift on",
      "if holding and _on(node.args, 'relook_after_lift', False):" in src)

# -- PICK ALL takes the touch's own camera look at the spot (no minute of waiting) ---------------
import time as _t                  # noqa: E402
me2 = types.SimpleNamespace(halted=lambda: False)
sv = lambda contact, ahead=None, longest=6.0: GUI._spot_verdict(me2, contact, ahead, longest)
r = sv({'spot_left': True})
check('the touch saw the spot emptied: PICK SUCCESS at once', r and r[0] is True and r[1] == 'success', r)
r = sv({'spot_left': False})
check('... still in its spot: missed', r and r[0] is False and r[1] == 'missed', r)
t0 = _t.monotonic()
r = sv({'spot_left': None})
check('no look made (None): no verdict, and no waiting', r is None and _t.monotonic() - t0 < 0.2, r)
ahead_done = {'done': threading.Event()}
ahead_done['done'].set()
t0 = _t.monotonic()
r = sv({}, ahead_done)
check('not said yet but the touch is over: no verdict, at once', r is None and _t.monotonic() - t0 < 0.2, r)
src_gui = open(os.path.join(APP, 'web_gui.py')).read()
check('PICK ALL: the touch\'s verdict first, the picker\'s slow check only without it',
      "cam = self._spot_verdict(contact, ahead)\n                    if cam is None:" in src_gui)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
