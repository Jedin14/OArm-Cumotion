#!/usr/bin/env python3
"""LiDAR fog where the camera cannot see (2026-11-24 09:40: voxels 11-17 cm in front of the
leftmost boxes, in the D455's invalid left band and off its picture, blocked every way in).
A simulated L2 over a carton floor and a wall of boxes, some of its returns cut short (fog);
a depth picture with the D455's empty left band. The real filters of robot/lidar_bridge.py.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_blind_fog.py
"""
import os
import sys
import types

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(APP)
sys.path.insert(0, os.path.join(WS, 'robot'))
import lidar_bridge as lb          # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


rng = np.random.default_rng(3)
L2 = np.array([-0.04, -0.04, 0.90])
FLOOR_Z, FACE_X = 0.367, 0.445
POLE = (0.33, 0.20, 0.03)          # a real thin pole (x, y, radius), floor to 0.50, in the blind area


def cast(dirs, with_pole):
    """First hit of rays from the L2: the carton floor, the box faces (x 0.445, z up to 0.49),
    optionally a pole. -> points (N, 3), ok (N,)"""
    out = np.full((len(dirs), 3), np.nan)
    best = np.full(len(dirs), np.inf)
    # floor (in front of the boxes)
    tf = (FLOOR_Z - L2[2]) / dirs[:, 2]
    pf = L2 + tf[:, None] * dirs
    okf = (tf > 0) & (pf[:, 0] > 0.15) & (pf[:, 0] < FACE_X) & (np.abs(pf[:, 1] - 0.1) < 0.35)
    best = np.where(okf, tf, best)
    # box faces
    tb = (FACE_X - L2[0]) / dirs[:, 0]
    pb = L2 + tb[:, None] * dirs
    okb = (tb > 0) & (pb[:, 2] > FLOOR_Z) & (pb[:, 2] < 0.49) & (np.abs(pb[:, 1] - 0.1) < 0.35)
    best = np.where(okb & (tb < best), tb, best)
    if with_pole:
        # a vertical cylinder at POLE: solve |(p - c)_xy| = r
        c = np.array(POLE[:2])
        o = L2[:2] - c
        d = dirs[:, :2]
        a = np.sum(d * d, axis=1)
        b = 2 * np.sum(o * d, axis=1)
        cc = np.sum(o * o) - POLE[2] ** 2
        disc = b * b - 4 * a * cc
        tp = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
        zp = L2[2] + tp * dirs[:, 2]
        okp = (disc > 0) & (tp > 0) & (zp > FLOOR_Z) & (zp < 0.50)
        best = np.where(okp & (tp < best), tp, best)
    ok = np.isfinite(best)
    out[ok] = L2 + best[ok, None] * dirs[ok]
    return out, ok


def scan(with_pole=False, fog=0.7):
    """One L2 scan towards the work area: directions spread over it; of the returns whose
    rays end on the floor at the left (y > 0.22), a share `fog` is a GHOST -- short of the
    floor by an amount that is the same along each view line (8-25 cm, +-5 mm): it repeats,
    so the usual steady test (2 at the range for 1 beyond) lets it through at ~2/3 (the
    11-13 measurement: two thirds of the points near a box false)."""
    n = 6000
    aim = np.c_[rng.uniform(0.2, 0.6, n), rng.uniform(-0.25, 0.42, n), rng.uniform(0.36, 0.5, n)]
    dirs = aim - L2
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    p, ok = cast(dirs, with_pole)
    p, dirs = p[ok], dirs[ok]
    r = np.linalg.norm(p - L2, axis=1)
    on_floor_left = (np.abs(p[:, 2] - FLOOR_Z) < 1e-6) & (p[:, 1] > 0.22)
    fogged = on_floor_left & (rng.random(len(p)) < fog)
    keys = lb.view_cells(dirs, np.ones(len(dirs)), 2.0)
    ghost = 0.08 + 0.17 * ((keys * 2654435761) % 1000) / 1000.0     # fixed per view line
    r = np.where(fogged, r - ghost + rng.normal(0, 0.005, len(p)), r)
    pts = L2 + r[:, None] * dirs
    return pts - L2, r, pts, fogged          # (sensor frame = world axes, origin at the L2)


# the camera: its pose, K, and a depth picture valid everywhere but the left band (u < 45)
K = np.array([[387.3, 0, 322.3], [0, 386.7, 245.7], [0, 0, 1.0]])
cam_t_world = np.array([0.0287, 0.067, 0.5804])
R_wo = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)      # optical axes in the world
R = R_wo.T
t = -R @ cam_t_world
depth = np.full((480, 640), 0.45, np.float32)
depth[:, :45] = 0.0

# -- pieces ------------------------------------------------------------------------------------
pts = np.array([[0.334, 0.294, 0.466], [0.275, 0.295, 0.455], [0.445, 0.10, 0.43], [0.30, 0.0, 0.44]])
m = lb.camera_measured(pts, depth, K, R, t)
check('camera_measured: the voxel in the left band and the one off the picture are blind; '
      'the middle of the picture is judged', list(m) == [False, False, True, True], m)
d = lb.blind_doubtful([3, 9, 9, 20], [0, 0, 2, 3], 8, 6.0)
check('blind_doubtful: too few at the range, or seen past -- doubtful; many, nothing beyond -- sure',
      list(d) == [True, False, True, False], d)

# -- the scene, 2 s of scans ------------------------------------------------------------------
steady = lb.SteadyFilter(2.0, 2.0, 0.03, 4)
for k in range(19):
    xyz, r, _p, _f = scan()
    steady(xyz, r, np.ones(len(r), bool), 0.1 * k)
xyz, r, p, fogged = scan()
keep_old, _keys = steady(xyz, r, np.ones(len(r), bool), 1.9)
blind = ~lb.camera_measured(p, depth, K, R, t)
doubt = lb.blind_doubtful(steady.near, steady.far, 8, 6.0)
keep_new = keep_old & ~(blind & doubt)
front = (p[:, 0] > 0.25) & (p[:, 0] < 0.40) & (p[:, 1] > 0.24) & (p[:, 2] > 0.42) & (p[:, 2] < 0.50)
print(f'  in front of the leftmost boxes (where the voxels were): fog kept {int((keep_old & fogged & front).sum())} '
      f'by the old test, {int((keep_new & fogged & front).sum())} with the camera-blind test '
      f'(of {int((fogged & front).sum())} fog points there)')
check('the old test lets fog in front of the leftmost boxes through (as at 09:40)',
      int((keep_old & fogged & front).sum()) > 0, int((keep_old & fogged & front).sum()))
check('... the camera-blind test takes most of it out (>= 75 % of what the old one kept; the rest '
      'had no return beyond it at all in 2 s -- the LiDAR alone cannot tell those from a real object)',
      int((keep_new & fogged & front).sum()) <= 0.25 * max(1, int((keep_old & fogged & front).sum())),
      (int((keep_new & fogged & front).sum()), int((keep_old & fogged & front).sum())))
real_blind = blind & ~fogged & keep_old
check('real points where the camera is blind (floor, faces) mostly stay (>= 70 %)',
      (keep_new & real_blind).sum() >= 0.7 * real_blind.sum(),
      (int((keep_new & real_blind).sum()), int(real_blind.sum())))
check('where the camera judges, nothing changes', np.array_equal(keep_new[~blind], keep_old[~blind]))

# a real pole standing in the blind area: it stays
steady = lb.SteadyFilter(2.0, 2.0, 0.03, 4)
for k in range(19):
    xyz, r, _p, _f = scan(with_pole=True, fog=0.0)
    steady(xyz, r, np.ones(len(r), bool), 0.1 * k)
xyz, r, p, _f = scan(with_pole=True, fog=0.0)
keep_old, _ = steady(xyz, r, np.ones(len(r), bool), 1.9)
blind = ~lb.camera_measured(p, depth, K, R, t)
keep_new = keep_old & ~(blind & lb.blind_doubtful(steady.near, steady.far, 8, 6.0))
on_pole = np.hypot(p[:, 0] - POLE[0], p[:, 1] - POLE[1]) < POLE[2] + 0.005
check(f'a real pole in the blind area stays in the map ({int((keep_new & on_pole).sum())} of '
      f'{int((keep_old & on_pole).sum())} of its points)',
      (keep_old & on_pole).sum() > 0 and (keep_new & on_pole).sum() >= 0.7 * (keep_old & on_pole).sum(),
      (int((keep_new & on_pole).sum()), int((keep_old & on_pole).sum())))

# -- the dump ------------------------------------------------------------------------------------
saved = {}
lb_np_save = lb.np.savez_compressed
lb.np.savez_compressed = lambda path, **kw: saved.update(path=path, **kw)
me = types.SimpleNamespace(lock=__import__('threading').Lock(), DUMP_KEEP=20,
                           dump_hist=[(1.0, p[:5].astype(np.float32), {'keep': keep_new[:5], 'blind': blind[:5]})],
                           depth_view=lambda: (depth, K, R, t))
res = types.SimpleNamespace(success=None, message='')
lb.LidarBridge.on_dump(me, None, res)
lb.np.savez_compressed = lb_np_save
check('/lidar/dump: the points, their flags and the camera view saved',
      res.success and 'lidar_dump' in res.message and len(saved.get('p', [])) == 5
      and 'blind' in saved and 'depth' in saved, (res.success, res.message, list(saved)))
src = open(os.path.join(APP, 'ctm', 'reach_fast.py')).read()
check('a reach check blocked by the map asks for the dump',
      "node.lidar_dump()" in src)

# -- the reach check: nearer approach points when the far one stands in the map ---------------
sys.path.insert(0, APP)
import ctm.reach_fast as rf      # noqa: E402
e = {'label': 'square on roll +90', 'standoff': 0.10, 'contact': np.array([0.44, 0.29, 0.46]),
     'way': np.array([1.0, 0.0, 0.0]), 'approach': np.array([0.34, 0.29, 0.46]),
     'q_above': 'qa10', 'q_pre': 'qp10',
     'nearer': [(0.085, 'qa85', 'qp85'), (0.07, 'qa7', 'qp7'), (0.055, 'qa55', 'qp55')]}
alts = rf._nearer(e)
check('nearer ways in: the next two approach points, the same contact and line, the approach moved',
      [a['standoff'] for a in alts] == [0.085, 0.07] and np.allclose(alts[1]['approach'], [0.37, 0.29, 0.46])
      and alts[0]['q_above'] == 'qa85' and np.allclose(alts[0]['contact'], e['contact']), alts)
tried = []
real_try = rf._try
rf._log = lambda node, text, warn=False: None
def fake_try(app, arm, e2, ctx, with_path=True):
    tried.append(e2['standoff'])
    return ({'plan': e2['standoff']}, None) if e2['standoff'] <= 0.07 else (None, 'the approach posture touches something')
rf._try = fake_try
plan = rf._try_nearer(types.SimpleNamespace(node=None), 'left', e, {}, lambda: False)
check('the far one in the map: 8.5 cm in the map too, 7 cm plans -- taken', plan == {'plan': 0.07} and tried == [0.085, 0.07],
      (plan, tried))
tried.clear()
rf._try = lambda app, arm, e2, ctx, with_path=True: (tried.append(e2['standoff']), (None, 'the line in runs a joint out of its range'))[1]
plan = rf._try_nearer(types.SimpleNamespace(node=None), 'left', e, {}, lambda: False)
check('a nearer one failing for another reason: no more tries (nearer will not help)', plan is None and tried == [0.085],
      tried)
rf._try = real_try
src = open(os.path.join(APP, 'ctm', 'reach_fast.py')).read()
check('both the main and the edge loops try nearer when the approach posture stands in the map',
      src.count("plan = _try_nearer(app, arm, e, ctx, late)") == 2)
# the real ranking fills e['nearer'] (plain URDF)
import yaml                        # noqa: E402
import ctm.robot as robot_mod      # noqa: E402
import ctm.tools as tools          # noqa: E402
ROBOT = next(c for c in vars(robot_mod).values() if isinstance(c, type) and hasattr(c, 'candidates'))
args = types.SimpleNamespace(standoff=0.10, min_standoff=0.04, touch_offset=0.0, limit_margin=0.10,
                             free_roll='on', past_contact=0.02, face_first=True, vacuum_lean=30,
                             vacuum_face_max=20.0, correction_room=0.025)
tools.apply(args, tools.load())
args.tools = tools.load()
node = types.SimpleNamespace(args=args, pick_normal=np.array([-1.0, 0.0, 0.0]), retract=None)
node.joint_limits = types.MethodType(ROBOT.joint_limits, node)
node.lookup = lambda a, b: None
node.candidates = types.MethodType(ROBOT.candidates, node)
P = yaml.safe_load(open(os.path.join(WS, 'robot', 'pick_place_states_left.yaml')))['states']
app = types.SimpleNamespace(node=node, pose=lambda arm, n: P[n]['joints'])
pt = np.array([0.445, 0.292, 0.461])      # the 09:40 box
entries, _info = rf.rank(app, 'left', pt, pt, np.array([0.03, 0.067, 0.58]), np.array(P['pre_pick_state']['joints']))
with_alts = [x for x in entries if x['standoff'] >= 0.099 and x['nearer']]
check(f'the 09:40 box: its ways in from 10 cm carry nearer approach points ({len(with_alts)} of '
      f'{sum(1 for x in entries if x["standoff"] >= 0.099)})',
      len(with_alts) > 0 and all(a[0] < 0.10 for a in with_alts[0]['nearer']),
      [x['nearer'][:1] for x in entries[:3]])

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
