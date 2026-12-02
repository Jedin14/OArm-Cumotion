#!/usr/bin/env python3
"""The Advanced tab's CLICK TO MOVE (2026-11-24): a click on the picture with FRONT / TOP and
LEFT / RIGHT, as a typed target. Fakes only (nothing moves).

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_click_move.py
"""
import os
import re
import sys
import types

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import web_gui                       # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


CLS = next(c for c in vars(web_gui).values() if isinstance(c, type) and hasattr(c, 'click')
           and hasattr(c, 'manual_target'))


def fake(click_only=False):
    f = types.SimpleNamespace(click_only=click_only, anchor_mode=False, teaching=False,
                              calibrating=False, calib_view=None, busy=False, pick_tool='vacuum',
                              top_down=False, model_pick='old', picker_shown=None, retry=None,
                              check_shown=False, target=None, box=None, view='captured',
                              frame=(types.SimpleNamespace(shape=(480, 640, 3)), None, None, 'cam'),
                              mode='pick', said=[], points=[], tools=[], status='')
    f.node = types.SimpleNamespace(resume=lambda: None, pick_box=1, pick_size=1, pick_normal=1,
                                   pick_face_mm=1)
    f.say = lambda text, error=False: f.said.append(text)
    f.set_tool_mode = lambda tool: (f.tools.append(tool), setattr(f, 'pick_tool', tool))
    f.select_point = lambda u, v, world=None: (f.points.append((u, v)), {'pick': (u, v)})[1]
    f.check_pick = lambda check, in_job=False: None
    f.in_background = lambda job: job()
    f.ensure_pick_mode = lambda: True
    return f


f = fake()
ok, msg = CLS.click(f, 0.25, 0.5)
check('the box model\'s mode, a plain click: refused as before', not ok and 'Click to move' in msg, msg)
f = fake()
ok, msg = CLS.click(f, 0.25, 0.5, 'top', 'right')
check('click to move TOP by the RIGHT arm: the fingers chosen, TOP, the point checked',
      ok and f.tools == ['finger'] and f.top_down is True and f.points == [(160.0, 240.0)]
      and any('TOP pick by the right arm' in s for s in f.said), (ok, msg, f.tools, f.top_down, f.points))
check('...the box model\'s last pick forgotten (MOVE touches this point, as a typed target)',
      f.model_pick is None and f.node.pick_normal is None)
f = fake()
ok, msg = CLS.click(f, 0.7, 0.2, 'front', 'left')
check('FRONT by the LEFT arm: the vacuum, level', ok and f.tools == ['vacuum'] and f.top_down is False)
f = fake()
check('bad approach / arm refused', not CLS.click(f, 0.5, 0.5, 'side', 'left')[0]
      and not CLS.click(f, 0.5, 0.5, 'front', 'middle')[0])
f = fake()
f.busy = True
check('busy: refused', not CLS.click(f, 0.5, 0.5, 'front', 'left')[0])

src = open(os.path.join(APP, 'web_gui.py')).read()
check('/api/click passes approach and arm', "stack.click(x, y, body.get('approach'), body.get('arm'))" in src)
html = open(os.path.join(APP, 'web', 'index.html')).read()
js = open(os.path.join(APP, 'web', 'app.js')).read()
ids = set(re.findall(r'id="([^"]+)"', html))
used = set(re.findall(r"\$\('([A-Za-z0-9_]+)'\)", js))
missing = sorted(i for i in used if i not in ids)
check('every element app.js asks for is in the page', not missing, missing)
check('the Advanced tab has the card: the switch, Front / Top, Left / Right',
      all(f'id="{i}"' in html for i in ('clickMoveCard', 'tgClickMove', 'cFront', 'cTop', 'cLeft', 'cRight'))
      and html.index('id="clickMoveCard"') > html.index('data-pane="advanced"')
      and html.index('id="clickMoveCard"') < html.index('data-pane="pickall"'))
check('the picture sends approach + arm while it is on, and takes clicks then',
      "!clickMove.on) return;" in js and "approach: clickMove.approach, arm: clickMove.arm" in js)
print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
