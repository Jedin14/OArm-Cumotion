"""Camera-learned tip corrections (2026-11-24): where the camera saw the tool's tip
against where the encoders put it, remembered per spot, so a correction once
seen need not be seen again.

The user: "cant you adjust the tcp based on where it is given and where it went
to based on visual feedback? sometimes arm covers it but otherwise and create a
yaml ... such that this correction once done, neednt be always done".

At the approach (and 3 cm short) of a pick the camera finds the tool's tip
(ctm/tip_vision.py measure_tip_rgb: the colour outline, exact across the view;
the other sideways direction from depth on the tool, when enough of it is read).
What it saw minus the encoders' tip is the error the encoders do not see --
sag, gear play, the camera's own mounting error, all of it. Each look is a
SAMPLE here, kept in calibration/tip_learned.yaml:

    correction   what to add to the aim so the real tip lands on the point
                 (minus the error, m, world) -- only along the directions the
                 camera really measured (`dirs`, unit vectors, sideways to the
                 way in: along it the guarded contact finds the surface anyway)
    point        the pick point it is for; mode 'level' / 'top-down'
    fp           the robot it was seen on (robot_fingerprint: the camera mount,
                 the tool, the hand mount, masses; + the arm model in use).
                 Move the camera or change the tool and the old samples stop
                 applying -- they are kept, not used -- and it learns again.

predict() blends the samples near a point (Gaussian, sigma 6 cm, out to 15 cm;
the rest of the mode's samples count a little so a spot never seen still gets
the arm's general correction) by weighted least squares over the measured
directions only. A spot is LEARNED when at least LEARN_MIN samples are near and
they agree within LEARN_SPREAD: the camera is then skipped there (except every
RECHECK_EVERY-th pick, to notice a drift). Where they scatter -- play that sits
differently each time -- it keeps looking on every pick and says so.

Pure numpy + yaml (no ROS): `python3 -m ctm.tip_learn` prints what is learned;
`--clear` moves the file aside (a backup) and starts again.
"""

import datetime
import math
import os
import shutil
import sys

import numpy as np
import yaml

from ctm.common import CALIB_DIR, fingerprint_diff, plain, robot_fingerprint

FILE = os.path.join(CALIB_DIR, 'tip_learned.yaml')
SIGMA = 0.06               # m: how far a sample's correction carries at full weight
RADIUS = 0.15              # m: samples further than this are not "near"
GLOBAL_W = 0.5             # all of the mode's samples together, wherever they are (the arm's general correction)
RIDGE = 0.02               # pulls directions nobody measured (along the way in) to zero
# Only the directions the looks really pin down are corrected (2026-11-24): looks that measure
# one direction each, all nearly the same one (TOP DOWN: across only), leave the others almost
# free, and least squares then blew their noise up into the free direction -- (-17, -3) mm top
# down and (-29, -5) mm level from looks of +-3..19 mm, the picks aimed 1.7-2.9 cm off. A
# direction counts only with at least this share of the best one's information.
WELL_MEASURED = 0.25
LEARN_MIN = 4              # samples near a spot ...
LEARN_SPREAD = 0.0025      # ... agreeing within this (RMS, m): learned, the camera skipped there
OUTLIER = 0.006            # m: a sample this far from the blend of the others is a misreading
MAX_CORRECTION = 0.03      # m: never more than this from what was learned
MAX_SAMPLES = 300          # per arm; the oldest go first
RECHECK_EVERY = 5          # a learned spot is looked at again every this many picks
MATCH_CELL = 0.05          # m: picks within this count as "the same spot" for the recheck


def fingerprint(arm, model=None):
    """The robot as a sample depends on it: robot_fingerprint() + the arm model tag."""
    fp = robot_fingerprint(arm)
    fp['model'] = model
    return fp


def same_robot(a, b):
    """Do two fingerprint()s describe the same robot (camera, tool, hand, masses, model)?"""
    if (a or {}).get('model') != (b or {}).get('model'):
        return False
    return not fingerprint_diff({k: v for k, v in (a or {}).items() if k != 'model'},
                                {k: v for k, v in (b or {}).items() if k != 'model'})


def load(path=None):
    try:
        with open(path or FILE) as handle:
            return list((yaml.safe_load(handle) or {}).get('samples', []) or [])
    except (OSError, yaml.YAMLError):
        return []


def _write(samples, path=None):
    path = path or FILE
    tmp = path + '.tmp'
    with open(tmp, 'w') as handle:
        handle.write('# Camera-learned tip corrections (ctm/tip_learn.py): what the camera saw the\n'
                     '# tool tip off from where the encoders put it, per pick spot. Written by the\n'
                     '# picks themselves; python3 -m ctm.tip_learn shows it, --clear starts again.\n'
                     + yaml.safe_dump({'samples': plain(samples)}, sort_keys=False))
    os.replace(tmp, path)


def make_sample(arm, mode, point, error, dirs, fp, how='', at='', extra=None):
    """A sample from one look: `error` = seen tip - encoder tip (world, m); `dirs` = the
    unit vectors the camera really measured. Stored as the correction (minus the error
    along those directions only)."""
    dirs = [np.asarray(d, float) / np.linalg.norm(d) for d in dirs if np.linalg.norm(d) > 1e-9]
    error = np.asarray(error, float)
    correction = -sum((float(d @ error) * d for d in dirs), np.zeros(3))
    out = {'arm': arm, 'mode': mode,
           'point': [round(float(v), 4) for v in point],
           'correction': [round(float(v), 5) for v in correction],
           'dirs': [[round(float(v), 4) for v in d] for d in dirs],
           'how': how, 'at': at,
           'when': datetime.datetime.now().isoformat(timespec='seconds'),
           'fp': plain(fp)}
    if extra:
        out.update(plain(extra))
    return out


def record(sample, path=None):
    """Append one sample (the oldest of that arm dropped past MAX_SAMPLES). The count of
    the arm's samples."""
    samples = load(path)
    samples.append(sample)
    mine = [i for i, s in enumerate(samples) if s.get('arm') == sample.get('arm')]
    if len(mine) > MAX_SAMPLES:
        drop = set(mine[:len(mine) - MAX_SAMPLES])
        samples = [s for i, s in enumerate(samples) if i not in drop]
    _write(samples, path)
    return sum(1 for s in samples if s.get('arm') == sample.get('arm'))


def usable(samples, arm, mode, fp):
    """This arm's and mode's samples seen on this robot."""
    return [s for s in samples
            if s.get('arm') == arm and s.get('mode') == mode and same_robot(s.get('fp'), fp)
            and s.get('dirs')]


def _parts(w, dirs, c):
    """One sample's share of the normal equations: (A (3, 3), b (3,))."""
    a = np.zeros((3, 3))
    for d in dirs:
        a += np.outer(d, d) * w
    return a, a @ c


def _solve_measured(a, b):
    """The correction from the normal equations (a (3, 3), b (3,)) along the well-measured
    directions only (eigenvectors of a with >= WELL_MEASURED of the largest eigenvalue, and
    more than the ridge); zero along the rest."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not np.any(a):
        return np.zeros(3)
    vals, vecs = np.linalg.eigh(a)
    top = float(vals.max())
    c = np.zeros(3)
    for lam, v in zip(vals, vecs.T):
        if lam >= WELL_MEASURED * top and lam > RIDGE:
            c += (float(v @ b) / (lam + RIDGE)) * v
    return c


def predict(arm, mode, point, fp, samples=None):
    """{'correction': (3,) m, 'near': samples near the point, 'used': all usable,
    'spread': RMS disagreement of the near ones (m, None with < 2), 'learned': bool,
    'dropped': misreadings left out} for a pick of `arm` in `mode` at `point`.

    The correction best matches every sample along its own measured directions
    (weighted least squares; directions nobody measured stay near zero)."""
    samples = load() if samples is None else samples
    pool = usable(samples, arm, mode, fp)
    out = {'correction': np.zeros(3), 'near': 0, 'used': len(pool), 'spread': None,
           'learned': False, 'dropped': 0}
    if not pool:
        return out
    point = np.asarray(point, float)
    g = GLOBAL_W / len(pool)                 # all the far ones together weigh GLOBAL_W
    rows = []
    for s in pool:
        dist = float(np.linalg.norm(np.asarray(s['point'], float) - point))
        near = dist <= RADIUS
        w = (math.exp(-0.5 * (dist / SIGMA) ** 2) if near else 0.0) + g
        d, c = np.asarray(s['dirs'], float).reshape(-1, 3), np.asarray(s['correction'], float)
        a, b = _parts(w, d, c)
        rows.append({'w': w, 'd': d, 'c': c, 'near': near, 'a': a, 'b': b})
    def solve(active):
        return _solve_measured(sum(r['a'] for r in active), sum(r['b'] for r in active))

    def off(r, c):
        return max(abs(float(u @ (c - r['c']))) for u in r['d'])

    # Misreadings: the near look furthest from the blend is dropped if, against what the
    # OTHERS say, it is off by more than OUTLIER and by more than 4x their own scatter
    # (looks that scatter evenly -- play -- are all kept); then the next, up to a quarter.
    keep = list(rows)
    near_n = sum(1 for r in rows if r['near'])
    for _ in range(near_n // 4):
        near_keep = [r for r in keep if r['near']]
        if len(near_keep) < 4:
            break
        c = solve(keep)
        worst = max(near_keep, key=lambda r: off(r, c))
        rest = [r for r in keep if r is not worst]
        c_o = solve(rest)
        scatter = float(np.median([off(r, c_o) for r in rest if r['near']]))
        if off(worst, c_o) <= max(OUTLIER, 4.0 * scatter):
            break
        keep = rest
    out['dropped'] = len(rows) - len(keep)
    c = solve(keep)
    near_rows = [r for r in keep if r['near']]
    out['near'] = len(near_rows)
    if len(near_rows) >= 2:
        res = sum(r['w'] * float(u @ (c - r['c'])) ** 2 for r in near_rows for u in r['d'])
        wsum = sum(r['w'] * len(r['d']) for r in near_rows)
        out['spread'] = math.sqrt(res / wsum) if wsum > 0 else None
    # few looks: trusted part way (1 look: half, 3: 75 %; from LEARN_MIN on: all of it);
    # none near: half the arm's general correction
    n = len(near_rows)
    c = c * (1.0 if n >= LEARN_MIN else (n / (n + 1.0) if n else 0.5))
    norm = float(np.linalg.norm(c))
    if norm > MAX_CORRECTION:
        c = c * (MAX_CORRECTION / norm)
    out['correction'] = c
    out['learned'] = (out['near'] >= LEARN_MIN and out['spread'] is not None
                      and out['spread'] <= LEARN_SPREAD)
    return out


class Rechecks:
    """How many picks in a row a learned spot was not looked at (in memory only)."""

    def __init__(self, every=RECHECK_EVERY):
        self.every = max(1, int(every))
        self.count = {}

    def _key(self, arm, mode, point):
        return (arm, mode) + tuple(int(round(float(v) / MATCH_CELL)) for v in point)

    def due(self, arm, mode, point):
        """True: look this time (and start counting again)."""
        key = self._key(arm, mode, point)
        n = self.count.get(key, 0) + 1
        if n >= self.every:
            self.count[key] = 0
            return True
        self.count[key] = n
        return False

    def reset(self, arm, mode, point):
        self.count[self._key(arm, mode, point)] = 0


def describe(pred):
    """'(+1.2, -3.4, +0.0) mm from 5 samples near (+-1.1 mm)'."""
    c = 1000 * np.asarray(pred['correction'], float)
    spread = pred.get('spread')
    return (f'({c[0]:+.1f}, {c[1]:+.1f}, {c[2]:+.1f}) mm from {pred["near"]} sample'
            f'{"s" if pred["near"] != 1 else ""} near'
            + (f' (+-{1000 * spread:.1f} mm)' if spread is not None else '')
            + (f', {pred["used"]} in all' if pred['used'] != pred['near'] else ''))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='camera-learned tip corrections')
    parser.add_argument('--clear', action='store_true', help='move the file aside (backup) and start again')
    args = parser.parse_args(argv)
    if args.clear:
        if os.path.exists(FILE):
            backup = FILE + '.' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            shutil.move(FILE, backup)
            print(f'moved to {backup}')
        else:
            print('nothing learned yet')
        return 0
    samples = load()
    if not samples:
        print(f'nothing learned yet ({FILE})')
        return 0
    for arm in ('left', 'right'):
        fp = fingerprint(arm)
        for mode in ('level', 'top-down'):
            mine = [s for s in samples if s.get('arm') == arm and s.get('mode') == mode]
            if not mine:
                continue
            pool = usable(samples, arm, mode, fp)
            print(f'{arm} {mode}: {len(mine)} samples, {len(pool)} on this robot as it is now '
                  '(arm model off)')
            for s in pool[-12:]:
                c = 1000 * np.asarray(s['correction'], float)
                print(f'   {s["when"]}  at {s["point"]}  correction ({c[0]:+.1f}, {c[1]:+.1f}, '
                      f'{c[2]:+.1f}) mm  [{s.get("how", "")}, {s.get("at", "")}, '
                      f'{len(s["dirs"])} direction{"s" if len(s["dirs"]) > 1 else ""}]')
            if pool:
                pts = np.array([s['point'] for s in pool], float)
                pred = predict(arm, mode, pts.mean(0), fp, samples)
                print(f'   at their middle: {describe(pred)}'
                      + (' -- LEARNED' if pred['learned'] else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
