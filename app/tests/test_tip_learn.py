#!/usr/bin/env python3
"""Camera-learned tip corrections (2026-11-24, ctm/tip_learn.py + ctm/touch.py): what the
camera saw the tip off from where the encoders put it, remembered per spot, used for the aim,
and the camera skipped once a spot's looks agree. Synthetic samples on a temporary file; the
pick-side code with fakes (no ROS, nothing moves).

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_tip_learn.py
"""
import os
import sys
import tempfile
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
from ctm import tip_learn               # noqa: E402
import ctm.touch as touch               # noqa: E402
FAILS = []
TMP = tempfile.mkdtemp(prefix='tip_learn_test_')
tip_learn.FILE = os.path.join(TMP, 'tip_learned.yaml')      # never the real one


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


FP = {'camera': 'current (V15): <origin xyz="0 0 0"/>', 'tip_offset': 0.08, 'tool': 0.02,
      'hand_mount': [0.0, 0.0, 0.1], 'masses': {'link7': 0.001, 'hand': 0.243}, 'model': None}
X, Y, Z = np.eye(3)
P = np.array([0.44, 0.10, 0.45])
rng = np.random.default_rng(7)


def sample(point, error, dirs=(Y, X), fp=FP, mode='top-down'):
    return tip_learn.make_sample('left', mode, point, error, dirs, fp, how='colour', at='the approach')


# -- one sample -----------------------------------------------------------------------------
s = sample(P, [0.004, -0.003, 0.010], dirs=(Y, X))
check('a sample: the correction is minus the error, along the measured directions only',
      np.allclose(s['correction'], [-0.004, 0.003, 0.0]), s['correction'])
s = sample(P, [0.004, -0.003, 0.010], dirs=(Y,))
check('...only across measured: nothing learned the other way', np.allclose(s['correction'], [0, 0.003, 0]),
      s['correction'])

# -- predict ------------------------------------------------------------------------------------
p = tip_learn.predict('left', 'top-down', P, FP, samples=[])
check('nothing learned: no correction, not learned', np.allclose(p['correction'], 0) and not p['learned'])

err = np.array([0.005, -0.004, 0.0])          # the real tip 5 mm out, 4 mm right of the encoders
good = [sample(P + rng.normal(0, 0.01, 3) * [1, 1, 0], err + rng.normal(0, 0.0005, 3)) for _ in range(4)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=good)
check('4 agreeing looks near: the correction is minus their error (within 0.6 mm)',
      np.max(np.abs(p['correction'] - (-err))) < 0.0006, p['correction'])
check('...and the spot is LEARNED (the camera skipped there)', p['learned'] and p['near'] == 4,
      (p['learned'], p['near'], p['spread']))
p3 = tip_learn.predict('left', 'top-down', P, FP, samples=good[:3])
check('3 looks: not learned yet (it keeps looking)', not p3['learned'], p3)
p = tip_learn.predict('left', 'level', P, FP, samples=good)
check('a top-down look says nothing for a level pick', np.allclose(p['correction'], 0) and p['used'] == 0)

across = [sample(P, err, dirs=(Y,)) for _ in range(4)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=across)
check('looks measured across only: corrected across, the other way stays 0',
      abs(p['correction'][1] - 0.004) < 0.0003 and abs(p['correction'][0]) < 1e-4, p['correction'])

scatter = [sample(P, [0.0, s_, 0.0]) for s_ in (0.006, -0.005, 0.004, -0.006, 0.005)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=scatter)
check('looks that scatter (play differing pick to pick): all kept, NOT learned -- keeps looking',
      not p['learned'] and p['dropped'] == 0 and p['spread'] is not None and p['spread'] > tip_learn.LEARN_SPREAD, p)
scatter8 = [sample(P, [0.0, s_, 0.0]) for s_ in (0.006, -0.005, 0.004, -0.006, 0.005, -0.004, 0.006, -0.005)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=scatter8)
check('...8 of them: still not trimmed into agreeing', not p['learned'] and p['dropped'] == 0, p)

bad = good + [sample(P, [0.0, 0.025, 0.0])]
p = tip_learn.predict('left', 'top-down', P, FP, samples=bad)
check('one misreading among them is left out', p['dropped'] == 1
      and np.max(np.abs(p['correction'] - (-err))) < 0.0006, (p['dropped'], p['correction']))

moved = dict(FP, camera='current (V16): <origin xyz="0.01 0 0"/>')
p = tip_learn.predict('left', 'top-down', P, moved, samples=good)
check('the camera moved: the old looks do not apply (it learns again)', p['used'] == 0
      and np.allclose(p['correction'], 0))
p = tip_learn.predict('left', 'top-down', P, dict(FP, model='2026-11-30T10:00:00'), samples=good)
check('another arm model in use: the old looks do not apply', p['used'] == 0)

far = tip_learn.predict('left', 'top-down', P + [0, 0.30, 0], FP, samples=good)
shrink = 0.5 * tip_learn.GLOBAL_W / (tip_learn.GLOBAL_W + tip_learn.RIDGE)
check('a spot 30 cm away: none near, half the arm\'s general correction (not learned)',
      far['near'] == 0 and not far['learned']
      and np.max(np.abs(far['correction'] - (-err) * shrink)) < 0.001, far)
p1 = tip_learn.predict('left', 'top-down', P, FP, samples=good[:1])
check('one look: trusted half way', np.max(np.abs(p1['correction'] - 0.5 * np.array(good[0]['correction']))) < 1e-4,
      (p1['correction'], good[0]['correction']))

# -- the real looks of 2026-11-24 (TOP DOWN: across only, the direction wandering a little) ------
# they blew up to (-17.3, -3.0) mm before the well-measured-directions fix
REAL_TOP = [((-1.6, 5.2), (-0.2939, 0.9558)), ((0.6, -1.8), (-0.3208, 0.9471)), ((-0.4, 1.6), (-0.2654, 0.9641)),
            ((0.6, -1.8), (-0.3085, 0.9512)), ((-0.8, 2.8), (-0.2834, 0.959)), ((-3.5, 10.8), (-0.3047, 0.9525)),
            ((0.0, -0.0), (-0.2814, 0.9596)), ((-1.8, 5.2), (-0.3196, 0.9475)), ((1.1, -3.5), (-0.2953, 0.9554)),
            ((-2.0, 6.3), (-0.3021, 0.9533)), ((-0.9, 2.9), (-0.2893, 0.9572)), ((0.2, -0.7), (-0.2077, 0.9782)),
            ((1.0, -4.0), (-0.233, 0.9725)), ((-0.8, 3.3), (-0.2395, 0.9709))]
real = []
for (cx, cy), (ux, uy) in REAL_TOP:
    s_ = sample(P, [0, 0, 0], dirs=([ux, uy, 0.0],))
    s_['correction'] = [cx / 1000, cy / 1000, 0.0]
    real.append(s_)
pr = tip_learn.predict('left', 'top-down', P, FP, samples=real)
u = np.mean([d for _, d in REAL_TOP], axis=0); u = np.r_[u, 0] / np.linalg.norm(u)
along = float(pr['correction'] @ u)
perp = float(np.linalg.norm(pr['correction'] - along * u))
print(f'  the 14 real top-down looks: correction {np.round(1000 * pr["correction"], 1)} mm '
      f'({1000 * along:+.1f} along the measured direction, {1000 * perp:.1f} across it)')
check('real top-down looks: corrected only along what they measured (< 0.5 mm off it), a few mm',
      perp < 0.0005 and abs(along) < 0.005, pr['correction'])
REAL_LEVEL = [((-0.2, -5.8, 13.0), ((-0.0167, -0.607, -0.7945), (0.0218, 0.7942, -0.6072))),
              ((-0.1, -2.3, 5.6), ((-0.0141, -0.5121, -0.8588), (0.0236, 0.8585, -0.5123))),
              ((-2.4, -2.9, -18.9), ((0.3655, -0.9308, 0.001), (-0.1613, -0.0644, -0.9848))),
              ((-0.2, 3.4, 1.2), ((-0.0528, -0.6595, -0.7498), (-0.2039, 0.7422, -0.6384))),
              ((-1.6, 7.3, -4.2), ((-0.0656, -0.6111, -0.7888), (-0.2002, 0.7825, -0.5896))),
              ((-0.3, 2.8, 8.7), ((0.0808, -0.7953, -0.6008), (-0.0607, 0.5977, -0.7994))),
              ((0.1, -1.4, 5.6), ((0.0771, -0.7595, -0.6459), (-0.0653, 0.6426, -0.7634))),
              ((-4.2, -14.3, -7.0), ((-0.2434, -0.4186, -0.8749), (0.1004, 0.8863, -0.452))),
              ((-3.0, -10.3, -5.0), ((-0.2406, -0.3946, -0.8868), (0.107, 0.8973, -0.4282)))]
lv = []
for c_, dd in REAL_LEVEL:
    s_ = sample(P, [0, 0, 0], dirs=dd, mode='level')
    s_['correction'] = [v / 1000 for v in c_]
    lv.append(s_)
pl = tip_learn.predict('left', 'level', P, FP, samples=lv)
print(f'  the real level looks: correction {np.round(1000 * pl["correction"], 1)} mm (was -28.7 mm along x)')
check('real level looks: nothing along the way in (x, never measured), all within 1 cm',
      abs(pl['correction'][0]) < 0.003 and np.linalg.norm(pl['correction']) < 0.01, pl['correction'])
mixed = good + [sample(P + [0, 0.30, 0], [0.0, -0.010, 0.0]) for _ in range(30)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=mixed)
check('many looks far away do not outweigh the near ones', np.max(np.abs(p['correction'] - (-err))) < 0.0015,
      p['correction'])
big = [sample(P, [0.0, 0.05, 0.0]) for _ in range(4)]
p = tip_learn.predict('left', 'top-down', P, FP, samples=big)
check('never more than MAX_CORRECTION', np.linalg.norm(p['correction']) <= tip_learn.MAX_CORRECTION + 1e-9)

# -- the file -----------------------------------------------------------------------------------
for s_ in good:
    n = tip_learn.record(s_)
check('recorded to the file and read back', n == 4 and len(tip_learn.load()) == 4)
p = tip_learn.predict('left', 'top-down', P, FP)
check('predict() from the file = from the list', p['learned'] and np.max(np.abs(p['correction'] + err)) < 0.0006)
old_max = tip_learn.MAX_SAMPLES
tip_learn.MAX_SAMPLES = 5
for k in range(4):
    tip_learn.record(sample(P, [0, 0.001 * k, 0]))
kept = tip_learn.load()
tip_learn.MAX_SAMPLES = old_max
check('at most MAX_SAMPLES per arm, the oldest dropped', len(kept) == 5
      and np.allclose(kept[-1]['correction'], [0, -0.003, 0]), len(kept))

r = tip_learn.Rechecks(5)
due = [r.due('left', 'top-down', P) for _ in range(10)]
check('a learned spot is looked at again every 5th pick', due == [False] * 4 + [True] + [False] * 4 + [True],
      due)

# -- the pick side (ctm/touch.py) with fakes ------------------------------------------------------
os.remove(tip_learn.FILE)
for s_ in good:
    s_ = dict(s_, mode='level')
    tip_learn.record(s_)
tip_learn.fingerprint = lambda arm, model=None: dict(FP, model=model)


class Node:
    def __init__(self):
        self.args = types.SimpleNamespace(tip_learn='on', tip_vision='off', tip_learn_recheck=5,
                                          tip_vision_max=0.03, tolerance=0.0015, top_x_offset=0.0,
                                          tip_vision_top='off', past_contact=0.02, top_past_contact=0.04)
        self.moves = []

    def get_logger(self):
        return types.SimpleNamespace(warn=print, info=print, error=print)

    def line_or_step(self, arm, position, quat, label, speed=None):
        self.moves.append((label, np.round(position, 4).tolist()))
        return [0.0] * 7


class Fake(touch.TouchMixin):
    def __init__(self, seen_list=()):
        self.node = Node()
        self.top_down = False
        self.frame = ('bg',)
        self.said = []
        self.arm_models = types.SimpleNamespace(tag=lambda arm: None)
        self.seen = list(seen_list)

    def say(self, text, loud=False):
        self.said.append(text)

    def measure_tip_now(self, arm, way=None):
        return self.seen.pop(0) if self.seen else {'ok': False, 'why': 'blocked by the arm?'}


f = Fake()
aim, learned, taught = f.aim_for('left', P)
check('aim_for (level): the point + the learned correction',
      np.max(np.abs(aim - (P - err))) < 0.0006, aim - P)
ft = Fake()
ft.top_down = True
aim_t, _l, _t = ft.aim_for('left', P)
check('TOP DOWN: no camera-learned correction (the camera cannot see the tip there), no x offset',
      np.allclose(aim_t, P), aim_t - P)
skips = [f._cam_skip('left', P) for _ in range(5)]
check('learned spot: the camera skipped on 4 of 5 picks', skips == [True] * 4 + [False], skips)

# a look: the encoders put the tip at `pred`; the camera sees it 4 mm right (y) and 2 mm out (x)
way = np.array([0.0, 0.0, -1.0])
want = P + [0, 0, 0.10]
pred_tip = want.copy()


def look(tip_off, pred_off=(0.0, 0.0, 0.0), n_depth=400):
    """The camera's result: the tip seen at want + tip_off, the encoders' tip at want + pred_off."""
    base = want + np.asarray(pred_off, float)
    tip = want + np.asarray(tip_off, float)
    rel = tip - base
    return {'ok': True, 'tip': tip, 'pred': base, 'across': Y, 'other': X,
            'across_off': float(rel @ Y), 'other_off': float(rel @ X),
            'other_from': 'depth', 'n_depth': n_depth, 'width': 0.03, 'how': 'colour'}


# first look: the real tip 2 mm out (x) and 4 mm right (y) of the line; after the move, on it
f = Fake([look((0.002, 0.004, 0)), look((0.0001, 0.0004, 0), pred_off=(-0.002, -0.004, 0))])
f.cam_pred = {'left': dict(tip_learn.predict('left', 'top-down', P + [0.3, 0, 0], FP), point=P + [0.3, 0, 0])}
n0 = len(tip_learn.load())
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('--tip-learn on (tip-vision off): looks, moves the tip onto the line (one move)',
      shift is not None and np.allclose(shift, [-0.002, -0.004, 0]) and len(f.node.moves) == 1,
      (shift, f.node.moves))
check('...and remembers that look (one new sample)', len(tip_learn.load()) == n0 + 1, len(tip_learn.load()))
last = tip_learn.load()[-1]
check('...the sample: minus the error along across + other, for the pick point',
      np.allclose(last['correction'], [-0.002, -0.004, 0]) and np.allclose(last['point'], P + [0.3, 0, 0]),
      last)
check('...says so', any('remembered' in t for t in f.said), f.said)

f = Fake([look((0.002, 0.004, 0), n_depth=20), look((0.002, 0.0, 0), pred_off=(0, -0.004, 0), n_depth=20)])
f.cam_pred = {'left': None}
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
last = tip_learn.load()[-1]
check('few depth readings: the other direction is not moved on, nor learned',
      np.allclose(shift, [0, -0.004, 0]) and len(last['dirs']) == 1 and np.allclose(last['correction'], [0, -0.004, 0]),
      (shift, last['dirs'], last['correction']))

f = Fake([look((0, 0.004, 0)), look((0, 0.009, 0), pred_off=(0, -0.004, 0))])
f.cam_pred = {'left': None}
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('a move that made it worse goes back', np.allclose(shift, 0) and len(f.node.moves) == 2
      and 'back onto the line' in f.node.moves[-1][0], (shift, f.node.moves))

f = Fake([])
f.cam_pred = {'left': dict(tip_learn.predict('left', 'level', P, FP), point=P)}
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('the arm hides the tip: no move, uses what it learned near here',
      shift is None and not f.node.moves and any('learned near here' in t for t in f.said), f.said)

ft = Fake([look((0.004, 0.004, 0))])
ft.top_down = True
ft.cam_pred = {'left': None}
check('TOP DOWN: the camera tip check is not used (nothing measured, nothing moved)',
      ft._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach') is None
      and len(ft.seen) == 1 and not ft.node.moves)
ft = Fake([look((0.0, 0.004, 0)), look((0.0, 0.0, 0), pred_off=(0, -0.004, 0))])
ft.top_down = True
ft.node.args.tip_vision_top = 'on'
ft.cam_pred = {'left': None}
sh = ft._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('...--tip-vision-top on: it is', sh is not None and np.allclose(sh, [0, -0.004, 0]), sh)

# a direction the camera did not measure (other from the model): never moved along it
f = Fake([look((0.010, 0.004, 0), n_depth=0), look((0.010, 0.0, 0), pred_off=(0, -0.004, 0), n_depth=0)])
f.cam_pred = {'left': None}
for s_ in f.seen:
    s_['other_from'] = 'model'
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('only along what the camera measured: the 10 mm the other way (encoders\' own) is not moved on',
      shift is not None and np.allclose(shift, [0, -0.004, 0]), shift)

f = Fake([look((0, 0.004, 0))])
f.node.args.tip_learn = 'off'
f.cam_pred = {'left': None}
shift = f._tip_vision_fix('left', want, way, want, [0, 0, 0, 1], 'the approach')
check('--tip-learn off and --tip-vision off: the camera is not used at all (as before)', shift is None
      and len(f.seen) == 1)
aim, _l, _t = f.aim_for('left', P)
check('--tip-learn off: the aim has no learned correction', np.allclose(aim, P))

# press depth past the measured surface
f = Fake()
check('level press: up to --past-contact 2 cm past the surface', f._past_list() == [0.02, 0.01, 0.003], f._past_list())
f.top_down = True
check('TOP DOWN press: up to --top-past-contact 4 cm, then 2 / 1 cm / 3 mm', f._past_list() == [0.04, 0.02, 0.01, 0.003],
      f._past_list())
import ctm.reach_fast as rf                     # noqa: E402
check('the reach check plans the same depths', rf._press_pasts(f.node.args, f) == [0.003, 0.01, 0.02, 0.04],
      rf._press_pasts(f.node.args, f))

# this pick's own background (PICK ALL's one look is stale where boxes went)
img = np.zeros((4, 4, 3), np.uint8)
touch.decode_image = lambda msg: img
f = Fake()
f.node.fingertip = lambda arm: np.array([0.10, 0.18, 0.53])         # at pre_pick: away
f.node.latest = lambda: ('colour msg', None, None)
f.node.averaged_depth = lambda n: (np.ones((4, 4)), None)
f._spot_depth = (np.full((4, 4), 2.0), __import__('time').monotonic())
f._fresh_tip_bg('left', P)
check('a fresh background at the pick, the arm away (the spot check\'s depth reused)',
      f.tip_bg is not None and f.tip_bg['color'] is img and float(f.tip_bg['depth'][0, 0]) == 2.0, f.tip_bg)
f.tip_bg = None
f.node.fingertip = lambda arm: P + [0, 0, 0.05]                     # out at the box: not "away"
f._fresh_tip_bg('left', P)
check('...not when the arm is at the box', f.tip_bg is None)

src = open(os.path.join(APP, 'ctm', 'touch.py')).read()
check('measure_tip_now prefers this pick\'s background', "bg_color = fresh['color']" in src)
check('after the press: straight to NEAR and weighed there -- no dip up and back down',
      "f'{arm} to weigh'" not in src and 'short - way * REWEIGH' not in src)
check('never pressed again because the weighing read nothing (only when it did not get to the box)',
      "if not stopped_short:\n                if on_cup is False:" in src
      and "if not stopped_short and (on_cup is None or on_cup is True):" not in src)
import click_to_move as ctm_app                 # noqa: E402
a = ctm_app.make_parser().parse_args([])
check('defaults: --top-x-offset 0, --top-past-contact 4 cm, --tip-vision-top off',
      a.top_x_offset == 0.0 and a.top_past_contact == 0.04 and a.tip_vision_top == 'off')
gui = open(os.path.join(APP, 'web_gui.py')).read()
ps = open(os.path.join(APP, 'pick_stack.py')).read()
check('PICK ALL: a weighing of nothing is never a miss by itself; "empty" never sent to the picker',
      "return False, 'missed', 'the cup holds nothing (weighed)', None" not in gui
      and "False: 'empty'" not in gui and "False: 'empty'" not in ps and 'ok = felt and held is not False' not in ps)
check('both camera checks aim at the real spot (target), not the encoder aim',
      "target - way * standoff, way, approach + offset" in src and "target - way * correct_d, way, stop + offset" in src)
check('both are skipped on a learned spot', src.count('None if cam_skip else self._tip_vision_fix(') == 2)

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
