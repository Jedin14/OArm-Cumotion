#!/usr/bin/env python3
"""WEB GUI: every tool of the arms in one browser page -- click_to_move,
the box model's picks, calibrate.py and the pick stack's ROS interface, together.

    native/run_web_gui.sh                 (the robot stack first: run_launch_everything.sh)
    then open http://beast:8080 (or http://localhost:8080 on beast itself)

One process: the ROS node and its topics (arm_state, arm_action, ... exactly
as pick_stack.py), the same touch, pick and calibration code as the OpenCV
windows, and a web server for the page:

  GET  /                 the page (web/)
  GET  /stream.mjpg      the camera with what is drawn on it (live markers,
                         the picked point, the boxes, the robot overlay, ...)
  GET  /api/events       the state, as server-sent events (~5 a second)
  POST /api/click        {x, y} in 0..1 of the picture: pick that point
  POST /api/action       {name, ...}: every button (see WebStack.actions)

The box model is the /beast_arm/box_model/detect service: run_web_gui.sh starts
box_model_node.py beside it. --click: click-only, like click_to_move -- no
model, no DETECT BOX / AUTO PICK (native/run_web_gui.sh --click).

Anyone who can open the page can move the arms: it listens on every
interface for the laptop on the network (--host 127.0.0.1 keeps it local).
"""

import asyncio
import collections
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

import calibrate as calib_app
import click_to_move as ctm_app
import pick_stack
from ctm import armcal, board as bd, calib_box as cb, depth_cal
from ctm.common import APP_DIR, BASE_FRAME, TOOL_ARM, decode_image
from ctm.robot import ClickToMove
from pick_interfaces.msg import PickTarget
from pick_interfaces.srv import DetectTarget

WEB_DIR = os.path.join(APP_DIR, 'web')
MARKER_EVERY = 0.15            # s between marker detections (every frame kept 2+ cores busy)
FPS = 15


class _LookAgain(Exception):
    """PICK ALL's look-ahead gives up: the touch ended first, STOP, or the arm
    would not stay out of the picture -- the next box is found after the
    touch instead."""


def view_hits(centres, radii, t_wo, info, margin_px=0.0, near=0.05):
    """Which spheres (world centres, radii, m) reach into the camera's picture:
    its view (a pinhole on info.k), the picture widened by margin_px on every
    side -- each sphere not wholly outside any of the four sides, nor behind
    `near` m. (bool array; a little generous at the corners.) t_wo: world <-
    optical frame (x right, y down, z forward)."""
    k = np.asarray(info.k, float).reshape(3, 3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    u0, v0 = -margin_px, -margin_px
    u1, v1 = float(info.width) + margin_px, float(info.height) + margin_px
    p = (np.asarray(centres, float).reshape(-1, 3) - t_wo[:3, 3]) @ t_wo[:3, :3]
    r = np.asarray(radii, float).reshape(-1)
    # u >= u0  <=>  fx x + (cx - u0) z >= 0, and so on: the four sides as planes
    sides = np.array([[fx, 0.0, cx - u0], [-fx, 0.0, u1 - cx],
                      [0.0, fy, cy - v0], [0.0, -fy, v1 - cy]])
    dist = (p @ sides.T) / np.linalg.norm(sides, axis=1)
    return np.all(dist >= -r[:, None], axis=1) & (p[:, 2] >= near - r)


def _plain(v):
    """v with numpy numbers and arrays as Python ones, and NaN / inf as None:
    json.dumps writes NaN, which the page's JSON.parse refuses -- one bad number
    would stop every update to the page (2026-11-16)."""
    if isinstance(v, dict):
        return {(k if isinstance(k, str) else str(k)): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _round(v, digits):
    """A number rounded for the page; anything else (None, text) as it is."""
    if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
        return round(float(v), digits) if np.isfinite(v) else None
    return v


class WebStack(pick_stack.PickStack):
    """The pick stack's ROS interface plus every window tool, for the page."""

    CALIBRATION = True

    def __init__(self, node):
        super().__init__(node)
        self.anchor_mode = False
        self.view = 'live'            # 'live' camera or the 'captured' frame
        # the box picker's drawing of its last answer (box_model/image): shown in
        # the captured view after DETECT BOX, until a click or a recapture
        self.picker_image = None      # (BGR, monotonic time received)
        self.picker_shown = None      # the drawing shown now, or None
        self.check_shown = False      # ... and it is the pick check's (after a pick)
        self.scene_msg = None         # box_model/scene: (dict, monotonic time received)
        self.scene_shown = None       # what the page draws over picker_shown
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String as RosString
        node.create_subscription(
            RosString, f'{node.args.ns.rstrip("/")}/box_model/scene', self._on_scene,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        from sensor_msgs.msg import Image as RosImage
        node.create_subscription(
            RosImage, f'{node.args.ns.rstrip("/")}/box_model/image', self._on_picker_image,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # what the picker's own window shows (box_picker/src/pick_loop.py, 2026-11-03):
        # its drawing (V), the depth picture (D), the target close up, its settings
        self.picker_view = None       # (BGR, monotonic time): the picker's own drawing
        self.close_up = None          # (JPEG bytes, monotonic time): the target box, cut out
        self.picker_settings = {}     # box_model/settings: frames, score, order, skipped, tilt, last
        self.depth_on = False         # D: the depth picture instead of the colour one
        self.picker_on = False        # V: the picker's own drawing in the captured view
        self.tally = {'picked': 0, 'failed': 0}
        self.history = collections.deque(maxlen=12)   # the last picks: close-up, result
        self._history_n = 0
        self._rate = collections.deque(maxlen=16)     # (monotonic, colour frames): the camera's rate
        self.snapshot_path = None     # the last S: colour + depth saved
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        ns = node.args.ns.rstrip('/')
        node.create_subscription(RosImage, f'{ns}/box_model/picker_view', self._on_picker_view, latched)
        node.create_subscription(RosImage, f'{ns}/box_model/close_up', self._on_close_up, latched)
        node.create_subscription(RosString, f'{ns}/box_model/settings', self._on_settings, latched)
        self.show_markers = True      # the live ArUco outlines + ids
        self.click_only = bool(node.args.click)   # --click: no box model
        # the model decides the box and FRONT / TOP; clicking points (and the
        # click-to-move options) only with --click
        self.next_hint = 'Click a point, then MOVE.' if self.click_only else \
            'Detect a box, then MOVE.'
        self.dummy = False            # publish a test size on held_object/size
        self.size_presets, self.size_name = {}, None
        # (2026-11-18) the user's fixed size, for other systems: latched on
        # held_object/fixed_size (frame_id = its saved name, or "dummy") at every change,
        # and again on request (held_object/get_size, which also answers the camera's
        # last measured box from box_model/box_size)
        from pick_interfaces.msg import ObjectSize
        from std_srvs.srv import Trigger
        self.fixed_pub = node.create_publisher(ObjectSize, f'{ns}/held_object/fixed_size', latched)
        self.measured_size = None
        node.create_subscription(ObjectSize, f'{ns}/box_model/box_size',
                                 lambda m: setattr(self, 'measured_size', m), latched)
        node.create_service(Trigger, f'{ns}/held_object/get_size', self._on_get_size)
        self._load_sizes()            # (2026-11-18) on, with the last size, unless switched off
        self._publish_fixed()
        node.create_timer(1.0, self._publish_dummy)
        self.box = None               # the last DETECT BOX result (PickTarget)
        self.model_pick = None        # self.pick when it came from that result
        self.retry = None             # the last pick did not take its box: MOVE = TRY AGAIN
        # BYPASS (2026-11-05, on by default): DETECT BOX picks the box at once when the
        # reach check says it can be picked -- no MOVE to press. Off: it waits for MOVE
        self.bypass = True
        self.picking_all = None       # PICK ALL running: {'round', 'picked', 'skipped'}
        self._ahead = None            # ... its look-ahead for the pick running now (_pick_all_one)
        self.pick_all_report = None   # the last PICK ALL's time record (the page tells you it is done)
        # a box it could not pick from here: the wheel moves that would bring it to its
        # spot (base_correction_for) -- shown, not sent (PICK ALL never moves the base)
        self.base_correction = None
        # PICK ALL, "No base movement" (on by default): a box out of reach is skipped.
        # Off: it waits for the base to be moved (base_wait, the alert), then picks it
        self.no_base_move = True
        self.base_wait = None         # waiting for the base: {'correction', 'since', 'note'}
        self._base_cmd = None         # the alert's buttons: 'try' / 'skip'
        self.base_corr_pub = node.create_publisher(
            String, f'{node.args.ns.rstrip("/")}/base_correction',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.boxes = []               # every box of that frame (pixels)
        self.log = collections.deque(maxlen=80)
        # whether each arm model is applied, and why not (--arm-model auto refuses a
        # model fitted for another wrist/tool/camera, 2026-11-17): once, at start
        for line in getattr(getattr(self, 'arm_models', None), 'notes', None) or []:
            self.log.append({'t': time.time(), 'text': line,
                             'error': line.startswith('WARNING')})
        # BARCODE PHOTO (2026-12-03): the button asks robot/barcode_capture.py (next to the
        # camera, on the USB PC) for one full-resolution colour picture: /barcode_request ->
        # /barcode (+ /barcode/status). The page shows its status and the last picture.
        from std_msgs.msg import Empty as RosEmpty
        self.barcode_pub = node.create_publisher(RosEmpty, '/barcode_request', 10)
        self.barcode = {}             # /barcode/status: state, ok, message, time
        self.barcode_jpg = None       # (JPEG bytes, time received) of the last /barcode picture
        node.create_subscription(RosString, '/barcode/status', self._on_barcode_status, latched)
        node.create_subscription(RosImage, '/barcode', self._on_barcode_image, QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # cuMOTION STATUS (2026-12-04): robot/cumotion_status.py (next to cuMotion) says whether
        # the GPU planner is up, and while it is not, its stage, progress and about how long still
        self.cumotion = None          # (its last /cumotion/status, time.monotonic() received)
        node.create_subscription(RosString, '/cumotion/status', self._on_cumotion_status, latched)
        # THE LIFT (2026-12-08): robot/lift_node.py on the receiver -- its laser (the height box's
        # x) and its servo. The page's hold buttons send /lift/jog (m/s, + up) over and over
        # while held; the node stops by itself 0.5 s after the last one
        from std_msgs.msg import Float32 as RosFloat32
        self.lift = None              # (its last /lift/status, time.monotonic() received)
        self.lift_pub = node.create_publisher(RosFloat32, '/lift/jog', 10)
        node.create_subscription(RosString, '/lift/status', self._on_lift_status, 10)
        self.error = False
        self.aruco = cv2.aruco.DetectorParameters_create()
        self._found = ((), None)
        self._found_at = 0.0
        self.seen = []                # marker ids in view
        self.status = ('Ready. Click the picture to pick a point.' if self.click_only else
                       'Ready. Click the picture to pick a point, or detect a box.')

    # -- messages ---------------------------------------------------------------

    def say(self, text, error=False):
        super().say(text, error)
        self.error = error
        self.log.append({'t': time.time(), 'text': text, 'error': bool(error)})

    # -- calibrate.py's ANCHOR and REFIT ------------------------------------------

    refit = calib_app.CalibrateApp.refit
    _anchor_error = calib_app.CalibrateApp._anchor_error

    # -- the buttons ---------------------------------------------------------------

    def action(self, name, data):
        """One button. Returns (ok, message) for the page's toast."""
        motion = {'move', 'pick', 'return', 'navigation', 'pre_pick', 'cal_arms', 'calibrate',
                  'ready_to_pick', 'detect', 'recapture', 'overlay', 'manual_target', 'pick_all'}
        if name == 'lift_jog':
            # held ▲ / ▼ on the page: sent ~7 times a second while held, dir 0 at the release.
            # Not a motion of the arms: allowed at any time, also mid-pick
            return self.lift_jog(data)
        if name == 'stop':
            self.lift_stop()
            self.node.stop_motion()
            self.abort.set()
            if self.calibrating or self.teaching:
                self.answer('abort')
            self.say('STOP: motion cancelled; the arms hold where they are. Any move clears it',
                     True)
            self.report('stopped')
            return True, 'stopped'
        if name == 'vacuum':
            # by hand, at any time -- also mid-pick (OFF lets go of a box on the
            # cup). The same /beast_arm/vacuum a pick switches; the ESP32 bridge
            # (terminal 1) follows it
            if data.get('value') not in ('on', 'off'):
                return False, 'on or off?'
            on = data['value'] == 'on'
            self.vacuum(TOOL_ARM['vacuum'], on)
            self.say(f'VACUUM {"ON" if on else "OFF"} (by hand)')
            if not self.vacuum_pub.get_subscription_count():
                return False, (f'vacuum {data["value"]} -- but no bridge is listening '
                               '(terminal 1 starts it): nothing switches')
            return True, f'vacuum {data["value"]}'
        if name == 'no_base_move':
            # a setting, at any time (from the next box out of reach on)
            self.no_base_move = not self.no_base_move
            return True, ('no base movement: a box out of reach is skipped' if self.no_base_move
                          else 'base movement allowed: Pick all asks for the base to be moved, '
                               'then picks the box by itself')
        if name in ('base_try', 'base_skip'):
            if self.base_wait is None:
                return False, 'not waiting for the base'
            self._base_cmd = 'try' if name == 'base_try' else 'skip'
            if name == 'base_try' and self.base_wait is not None:
                self.base_wait['note'] = 'Try now: one more look, then the reach check (up to 30 s)...'
            return True, ('Try now: looking, then checking the reach (up to 30 s)'
                          if name == 'base_try' else 'skipping this box')
        if name == 'bypass':
            # a setting, at any time -- also during DETECT BOX (off: it stops at the check)
            self.bypass = not self.bypass
            return True, ('bypass on: a box that can be picked is picked at once' if self.bypass
                          else 'bypass off: DETECT BOX waits for MOVE')
        if name == 'barcode':
            # nothing moves, but the camera changes resolution for ~2 s: not while busy
            if self.busy:
                return False, 'busy: a barcode photo only while the robot is idle'
            if not self.barcode_pub.get_subscription_count():
                return False, ('no barcode capture is listening on /barcode_request '
                               '(robot/barcode_capture.py starts with twopc/run_io.sh)')
            from std_msgs.msg import Empty as RosEmpty
            self.barcode_pub.publish(RosEmpty())
            self.say('BARCODE PHOTO: asked for one 1280 x 800 picture (/barcode_request)')
            return True, 'barcode photo requested'
        picker = self.picker_action(name, data)
        if picker is not None:
            return picker
        if name == 'tip_check':
            # measures only (nothing moves): also while a touch is held
            arm = data.get('arm') or (self.last_touch or {}).get('arm') or self.tip_arm()
            if self.frame is None:
                return False, 'Recapture first, with the arms at pre_pick (the background)'

            def job():
                r = self.measure_tip_now(arm)
                if r is None or not r.get('ok'):
                    self.say(f'TIP CHECK {arm}: {(r or {}).get("why", "no frame")}', True)
                    return
                self.say(f'TIP CHECK {arm}: the camera sees the tip {1000 * r["across_off"]:+.1f} mm '
                         f'across the view and {1000 * r["other_off"]:+.1f} mm the other way '
                         f'({r["other_from"]}) from where the arm model puts it; the tool seen '
                         f'{1000 * r["width"]:.0f} mm wide')
            threading.Thread(target=job, daemon=True).start()
            return True, 'measuring'
        if name == 'weigh_tool':
            self.node.resume()
            return self._start(lambda: self.weigh_tool(data.get('arm') or 'left'), 'WEIGH TOOL')
        if name == 'apply_weight':
            return self._start(self.apply_weight, 'APPLY WEIGHT')
        if name == 'depth_capture':
            return self._start(self.depth_capture, 'depth capture')
        if name == 'depth_fit':
            return self._start(self.depth_fit, 'depth fit')
        if name == 'box_cal':
            self.node.resume()
            return self._start(lambda: self.calibrate_tip_box(data.get('arm') or 'left'),
                               'CAL TIP')
        if name == 'auto_cal':
            # AUTO CALIBRATE (2026-11-16): the one button -- weigh the tool (arm
            # empty), wait for the box on the cup, measure the whole workspace,
            # choose the model itself, check it on unseen postures, save if better
            # (2026-11-17: not weighed unless asked -- a weigh inside the run changes
            # the URDF masses under the readings, and the saved model's fingerprint
            # then no longer matches after the restart; WEIGH TOOL separately)
            weigh = data.get('weigh', False) not in (False, None, 0, '0', 'false', 'off')
            self.node.resume()
            return self._start(lambda: self.calibrate_auto('left', weigh=weigh), 'AUTO CALIBRATE')
        if name == 'autocal_box_on':
            # pressed while the run waits at pre_pick (it is busy and calibrating
            # then): the box is on the cup, go on
            step = (getattr(self, 'autocal', None) or {}).get('step')
            if step != 'wait_box':
                if self._autocal_running():
                    return True, 'the camera has seen the box already: going on'
                return False, 'the auto calibration is not waiting for the box'
            self.autocal_box_on()
            return True, 'box on the cup: going on'
        if name == 'abort' and self._autocal_running() and not self.calibrating:
            # (its weighing or the wait for the box: no calibration prompt to answer)
            self.answer('abort')
            return True, 'aborting the auto calibration'
        if name == 'dummy_dims':
            # height x width x depth, mm (the GUI's fields)
            try:
                dims = tuple(float(data[k]) for k in ('h', 'w', 'd'))
            except (KeyError, TypeError, ValueError):
                return False, 'height, width and depth in mm, please'
            if not all(5.0 <= v <= 600.0 for v in dims):
                return False, 'each size between 5 and 600 mm'
            self.DUMMY_MM = dims
            self.size_name = next((n for n, v in self.size_presets.items()
                                   if tuple(v) == tuple(dims)), None)
            self._save_sizes()
            if self.dummy:
                self._publish_dummy()
            return True, 'dummy size {:.0f} x {:.0f} x {:.0f} mm'.format(*dims)
        if name == 'dummy_size':
            self.set_dummy(not self.dummy)
            self._save_sizes()
            return True, 'dummy size ' + ('on' if self.dummy else 'off')
        if name in ('size_save', 'size_use', 'size_delete'):
            # (the page sends the size's name as "label": "name" is the action's own)
            label = ' '.join(str(data.get('label') or '').split())[:40]
            if not label:
                return False, 'a name for the size, please'
            if name == 'size_save':
                self.size_presets[label] = [round(float(v), 1) for v in self.DUMMY_MM]
                self.size_name = label
                msg = 'saved "{}": {:.0f} x {:.0f} x {:.0f} mm'.format(label, *self.DUMMY_MM)
            elif label not in self.size_presets:
                return False, f'no saved size "{label}"'
            elif name == 'size_use':
                self.DUMMY_MM = tuple(float(v) for v in self.size_presets[label])
                self.size_name = label
                if not self.dummy:
                    self.set_dummy(True)
                else:
                    self._publish_dummy()
                msg = 'using "{}": {:.0f} x {:.0f} x {:.0f} mm'.format(label, *self.DUMMY_MM)
            else:
                del self.size_presets[label]
                if self.size_name == label:
                    self.size_name = None
                msg = f'deleted "{label}"'
            self._save_sizes()
            return True, msg
        if name == 'release':
            if not self.node.held:
                return False, 'no arm holds a box'
            if self.busy:
                return False, 'not while an arm is moving'
            self.release()
            return True, 'released'
        if name in motion and not self.busy:
            self.node.resume()                       # (a refused press must not undo STOP)
        if self.teaching:
            if name.rstrip('5') in ('left', 'right', 'up', 'down', 'in', 'out') or \
                    name in ('save', 'skip'):
                self.answer(name)
                return True, name
            return False, 'a touch is held for TEACH / ANCHOR: nudge, SAVE or SKIP first'
        if self.calibrating and name in ('confirm', 'skip', 'abort'):
            self.answer(name)
            return True, name
        if name == 'view':
            self.view = 'captured' if data.get('value') == 'captured' and self.frame is not None \
                else 'live'
            return True, self.view
        if name == 'pick_tool':
            tool = data.get('value')
            if tool not in TOOL_ARM:
                return False, 'vacuum or finger?'
            if self.busy:
                return False, 'busy'
            self.set_tool_mode(tool)
            self.box = self.model_pick = self.retry = None
            return True, f'{tool}: the {TOOL_ARM[tool]} arm picks'
        if name == 'manual_target':
            # ADVANCED: a point typed in the colour camera's frame (the box
            # picker's x_m, y_m, z_m: x right, y down, z forward), metres
            try:
                xyz = [float(data[k]) for k in ('x', 'y', 'z')]
            except (KeyError, TypeError, ValueError):
                return False, 'x, y and z in metres, please'
            if not (0.15 <= xyz[2] <= 2.0 and abs(xyz[0]) <= 1.0 and abs(xyz[1]) <= 1.0):
                return False, 'camera frame: z 0.15 to 2 m forward, x and y within 1 m'
            approach = str(data.get('approach') or 'front').lower()
            if approach not in ('front', 'top'):
                return False, 'front or top?'
            arm = str(data.get('arm') or TOOL_ARM.get(self.pick_tool, 'left')).lower()
            if arm not in ('left', 'right'):
                return False, 'left or right arm?'
            if self.busy:
                return False, 'busy'
            # the tool fixes the arm: the left arm picks with the vacuum, the right
            # with the fingers -- choosing the arm chooses the gripper
            tool = next(t for t, a in TOOL_ARM.items() if a == arm)
            self.set_tool_mode(tool)
            return self._start(lambda: self.manual_target(xyz, approach),
                               f'checking the typed target ({arm} arm, {approach})')
        if name in ('topdown', 'teach', 'pieces') and not self.click_only:
            # the model decides FRONT / TOP; TEACH and the pieces are click-to-move's
            return False, 'the box model decides this (start with --click for it)'
        if name == 'markers':
            self.show_markers = not self.show_markers
            return True, 'markers on' if self.show_markers else 'markers off'
        if name == 'tool':
            arm = data.get('arm')
            if arm not in ('left', 'right'):
                return False, 'which arm?'
            step = float(data.get('step') or 0.0)
            self.change_tool(arm, toggle=not step, step=step)
            return True, 'tool'
        if name == 'anchor':
            self.anchor_mode = not self.anchor_mode
            self.teach = self.anchor_mode
            self.say('ANCHOR on: click a precise point (marker 11 centre, a box top), MOVE; '
                     'nudge the tip exactly onto it, SAVE' if self.anchor_mode else 'ANCHOR off')
            return True, 'anchor'
        if name == 'teach':
            if self.anchor_mode:
                self.anchor_mode = False
            self.press('teach')
            return True, 'teach'
        if name == 'refit':
            return self._start(self.refit)
        if name in ('detect', 'ready_to_pick', 'pick_all') and self.click_only:
            return False, 'click-only mode (--click): no box model - click the picture'
        if name == 'detect':
            return self._start(self._detect_job)
        if name == 'pick_all':
            if self.last_touch is not None:
                return False, 'an arm is still out: RETURN it first'
            if TOOL_ARM.get(self.pick_tool) in self.node.held:
                return False, 'the arm still holds a box: take it off the cup, then RELEASE'
            # COUNT (2026-11-17): "Pick N" stops once N boxes are picked; "All" (or no
            # count, or 0) clears every box it can, as before
            ok, want = self._pick_count(data.get('count'))
            if not ok:
                return False, f'how many boxes? 1 to {self.PICK_ALL_ROUNDS}, or all'
            return self._start(lambda: self.pick_all(want),
                               f'PICK {want}' if want else 'PICK ALL')
        if name in ('pick', 'move') and self.retry is not None and self.pick is None:
            return self._start(lambda: self._pick_and_retry(self.try_again), 'trying again')
        if name == 'pick' or name == 'move':
            if self.pick is None:
                return False, 'pick a point or DETECT BOX first'
            if self.check is not None and self.check.get('ok') is False:
                return False, 'not reachable: ' + str(self.check.get('why') or '')
            self.move()
            return True, 'moving'
        if name == 'ready_to_pick':
            self._on_action(String(data='ready_to_pick ' + data.get('approach', 'auto')))
            return True, 'ready_to_pick'
        if name in ('navigation', 'pre_pick'):
            if self.busy:
                return False, 'busy'
            self.go_to(name)
            return True, name
        if name == 'cal_arms':
            # never without the folded pieces in the planners (they stick out 4 cm)
            self.node.pieces_on = True
            return self._start(self.calibrate_arms, 'CAL ARMS')
        if name == 'recapture' and not self.busy:
            self.retry = None
        names = {'recapture': 'recapture', 'calibrate': 'calibrate', 'apply': 'apply',
                 'overlay': 'overlay', 'return': 'return', 'topdown': 'topdown',
                 'pieces': 'pieces'}
        if name in names:
            if self.busy and name not in ('topdown',):
                return False, 'busy'
            self.press(names[name])
            if name in ('recapture', 'overlay'):
                self.view = 'captured'
            return True, name
        return False, f'unknown action {name}'

    # -- the box picker's own window (pick_loop.py's keys) ----------------------------------

    PICKER_LIMITS = {'frames': (1, 15, 1), 'score': (0.2, 0.9, 0.05), 'check_frames': (1, 10, 1)}

    def picker_action(self, name, data):
        """The picker window's keys, as buttons: (ok, message), or None for the
        other buttons. D depth picture, V the picker's view, S save colour + depth,
        T next target, skip, R forget skipped, O order, C check now, and the
        - / + settings."""
        if name == 'depth_view':
            self.depth_on = not self.depth_on
            return True, 'depth picture ' + ('on (red near, blue far, black: no reading)'
                                             if self.depth_on else 'off')
        if name == 'picker_view':
            self.picker_on = not self.picker_on
            return True, "the picker's view " + ('on: every box it found, its faces and grip points'
                                                 if self.picker_on else 'off')
        if name not in ('snapshot_save', 'next_target', 'skip_box', 'forget_skipped', 'order',
                        'picker_setting', 'check_now', 'top_faces'):
            return None
        if self.click_only:
            return False, 'click-only mode (--click): no box model'
        if name == 'snapshot_save':
            threading.Thread(target=self._save_snapshot, daemon=True).start()
            return True, 'saving colour + depth'
        if name == 'top_faces':
            # box_picker/src/pick_rules.py: from the next detection (nothing moves, also
            # during PICK ALL). off: a box on a box by its front; on: the larger face
            value = data.get('value')
            if value not in ('on', 'off'):
                return False, 'top faces on or off?'
            threading.Thread(target=lambda: self._say_cmd(self.model_cmd(f'set top_faces {value}')),
                             daemon=True).start()
            return True, ('faces: the larger of front and top, anywhere' if value == 'on' else
                          'faces: a box on a box by its front') + ' (from the next detection)'
        if name == 'forget_skipped':
            threading.Thread(target=lambda: self._say_cmd(self.model_cmd('reset')),
                             daemon=True).start()
            return True, 'forgetting the skipped boxes'
        if name == 'picker_setting':
            key = data.get('key')
            if key not in self.PICKER_LIMITS:
                return False, 'frames, score or check_frames?'
            lo, hi, unit = self.PICKER_LIMITS[key]
            now = self.picker_settings.get(key)
            if now is None:
                return False, 'the box picker has not started yet'
            value = round(min(max(float(now) + unit * (1 if float(data.get('step') or 0) > 0 else -1),
                                  lo), hi), 2)
            threading.Thread(target=lambda: self._say_cmd(self.model_cmd(f'set {key} {value:g}')),
                             daemon=True).start()
            return True, f'{key}: {value:g}'
        if self.busy:
            return False, 'busy'
        if name == 'order':
            value = data.get('value')
            if value not in ('v1', 'v2'):
                return False, 'order v1 or v2?'
            if self.picker_settings.get('order') == value:
                return True, f'order {value}'
            return self._start(lambda: self._cmd_then_detect(f'set order {value}'),
                               f'order {value}: choosing again')
        if name == 'next_target':
            return self._start(lambda: self._cmd_then_detect('pass'), 'next target')
        if name == 'skip_box':
            return self._start(lambda: self._cmd_then_detect('skip'), 'skipping this box')
        return self._start(self._check_now, 'checking')       # check_now

    def model_cmd(self, text, wait=5.0):
        """box_model/cmd, and its answer (box_model/settings' "last"), or None."""
        sent = time.time()
        self.model_cmd_pub.publish(String(data=text))
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            last = self.picker_settings.get('last') or {}
            if str(last.get('text', '')).startswith(text) and float(last.get('time') or 0) >= sent - 1.0:
                return last
            time.sleep(0.05)
        return None

    def _say_cmd(self, last):
        if last is None:
            self.say('the box model did not answer (is box_model_node.py running?)', True)
        else:
            self.say(f'box picker: {last.get("message")}', not last.get('ok'))
        return last

    def _cmd_then_detect(self, text):
        """A setting or a box passed over / skipped, then DETECT BOX again."""
        last = self._say_cmd(self.model_cmd(text))
        if last is not None and last.get('ok'):
            self.box = self.model_pick = self.retry = None
            self._detect_job()

    def _save_snapshot(self):
        """S: the newest colour + depth, as the picker saves it (pick_pipeline.py
        --capture replays it), with the tilt."""
        last = self._say_cmd(self.model_cmd('save', 35.0))
        if last is not None and last.get('ok'):
            self.snapshot_path = last.get('path')

    def _check_now(self):
        """C: the pick check now, as if the robot said "done" -- for a box taken
        by hand, or to look again: the scene against the last detection."""
        self.activity = 'checking'
        try:
            asked = time.monotonic()
            self.say('CHECK NOW: comparing new frames with the last detection...')
            picked, outcome, message, verdict = self.verify_pick()
            shown = self._new_picture(asked)
            if shown is not None:
                if self.frame is not None:
                    self.capture()                       # the scene now, for the next detection
                self.picker_shown, self.scene_shown = shown
                self.check_shown = True
                self.view = 'captured'
            self.say(f'check: {message}', picked is not True)
            if picked is True:
                self.pick = self.check = self.box = self.model_pick = self.retry = None
            self.record_pick({'picked': picked, 'outcome': outcome, 'message': message,
                              'verdict': verdict})
        finally:
            self.activity = None

    def record_pick(self, r, close_up=None):
        """The tally and the strip of the last picks (close-up, result colour).
        close_up: the box's (PICK ALL has the next box's by then)."""
        if not r or r.get('outcome') in ('arm_out', 'not_started', 'stopped', None, ''):
            return
        picked = r.get('picked')
        if picked is True:
            self.tally['picked'] += 1
        elif picked is False:
            self.tally['failed'] += 1
        self._history_n += 1
        close_up = close_up or self.close_up
        self.history.append({'n': self._history_n, 'jpg': close_up[0] if close_up else None,
                             'tone': 'ok' if picked is True else 'bad' if picked is False else 'edge',
                             'outcome': r.get('outcome'), 'time': time.strftime('%H:%M:%S')})

    def _on_barcode_status(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        old_t = self.barcode.get('time')
        self.barcode = d
        if d.get('state') in ('done', 'failed') and d.get('time') != old_t \
                and time.time() - float(d.get('time') or 0) < 30:
            self.say(f"BARCODE PHOTO: {d.get('message')}", not d.get('ok'))

    def _on_cumotion_status(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        before = (self.cumotion or ({}, 0))[0].get('state')
        self.cumotion = (d, time.monotonic())
        state = d.get('state')
        if before and state != before and state in ('ready', 'error', 'restarting'):
            self.say(d.get('message') or f'cuMotion: {state}', state != 'ready')

    def _on_lift_status(self, msg):
        try:
            self.lift = (json.loads(msg.data), time.monotonic())
        except ValueError:
            pass

    LIFT_MAX_MM_S = 20.0              # robot/lift_node.py's max_speed_mps, the page's top speed

    def lift_jog(self, data):
        try:
            direction = int(data.get('dir', 0))
            speed = float(data.get('speed_mm_s', 5.0))
        except (TypeError, ValueError):
            return False, 'lift: dir and speed_mm_s are numbers'
        direction = (direction > 0) - (direction < 0)
        speed = max(0.0, min(speed, self.LIFT_MAX_MM_S))
        from std_msgs.msg import Float32 as RosFloat32
        self.lift_pub.publish(RosFloat32(data=direction * speed / 1000.0))
        if direction and not self.lift_pub.get_subscription_count():
            return True, 'lift: nobody listens on /lift/jog (robot/lift_node.py not running?)'
        return True, 'lift ' + ('up' if direction > 0 else 'down' if direction < 0 else 'stopped')

    def lift_stop(self):
        from std_msgs.msg import Float32 as RosFloat32
        self.lift_pub.publish(RosFloat32(data=0.0))

    def _lift_state(self):
        """The lift for the page: lift_node's last word, with how old it is; None if it never
        spoke (lift_node not running / not reachable)."""
        if not self.lift:
            return None
        d, t = self.lift
        return dict(d, age_s=round(time.monotonic() - t, 1),
                    listening=self.lift_pub.get_subscription_count() > 0)

    def _cumotion_state(self):
        """cuMotion for the page: the status node's last word, None if it never spoke;
        stale (older than 5 s): the status node itself is gone."""
        if not self.cumotion:
            return None
        d, t = self.cumotion
        age = time.monotonic() - t
        return {k: d.get(k) for k in ('state', 'ok', 'message', 'elapsed_s', 'eta_s', 'progress',
                                       'expected_s', 'restarts', 'compiling')} | {
            'age_s': round(age, 1), 'stale': age > 5.0}

    def _on_barcode_image(self, msg):
        try:
            ok, jpg = cv2.imencode('.jpg', decode_image(msg), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                self.barcode_jpg = (jpg.tobytes(), time.time())
        except ValueError:
            pass

    def _on_picker_view(self, msg):
        try:
            self.picker_view = (decode_image(msg), time.monotonic())
        except ValueError:
            pass

    def _on_close_up(self, msg):
        try:
            ok, jpg = cv2.imencode('.jpg', decode_image(msg), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                self.close_up = (jpg.tobytes(), time.monotonic())
        except ValueError:
            pass

    def _on_settings(self, msg):
        try:
            self.picker_settings = json.loads(msg.data) or {}
        except ValueError:
            pass

    def history_jpg(self, n):
        return next((h['jpg'] for h in self.history if h['n'] == n), None)

    def camera_fps(self):
        """Colour frames a second, over the last few seconds."""
        now = time.monotonic()
        self._rate.append((now, getattr(self.node, 'color_count', 0)))
        while len(self._rate) > 2 and now - self._rate[0][0] > 3.0:
            self._rate.popleft()
        (t0, c0), (t1, c1) = self._rate[0], self._rate[-1]
        return round((c1 - c0) / (t1 - t0), 1) if t1 - t0 > 0.5 else None

    DUMMY_MM = (170.0, 100.0, 25.0)   # height x width x depth

    SIZES_FILE = os.path.join(APP_DIR, '..', 'calibration', 'held_sizes.json')

    def _load_sizes(self):
        """(2026-11-18, the user: "dummy size should be always on, with the last stored
        size, also allow me to save it as object names to sizes") the dummy size's state
        and the named sizes, from calibration/held_sizes.json; no file: on, the default."""
        self.dummy = True
        try:
            with open(self.SIZES_FILE) as f:
                data = json.load(f)
            dims = [float(v) for v in data.get('size_mm') or self.DUMMY_MM]
            if len(dims) == 3 and all(5.0 <= v <= 600.0 for v in dims):
                self.DUMMY_MM = tuple(dims)
            self.dummy = bool(data.get('on', True))
            self.size_presets = {str(k): [float(v) for v in vals]
                                 for k, vals in (data.get('presets') or {}).items()
                                 if isinstance(vals, (list, tuple)) and len(vals) == 3}
            self.size_name = data.get('name') if data.get('name') in self.size_presets else None
        except FileNotFoundError:
            pass
        except Exception as exc:                         # noqa: BLE001 - defaults then
            self.node.get_logger().warn(f'{self.SIZES_FILE}: not read ({exc}); dummy size on, '
                                        f'{self.DUMMY_MM}')

    def _save_sizes(self):
        try:
            tmp = self.SIZES_FILE + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'on': self.dummy, 'size_mm': [round(float(v), 1) for v in self.DUMMY_MM],
                           'name': self.size_name, 'presets': self.size_presets,
                           'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)
            os.replace(tmp, self.SIZES_FILE)
        except Exception as exc:                         # noqa: BLE001 - kept in memory
            self.say(f'held sizes not saved ({exc})', True)
        self._publish_fixed()

    def _publish_fixed(self):
        """held_object/fixed_size: the user's fixed size now (whether or not Dummy size is
        on -- it says so nowhere else; frame_id: its saved name, or "dummy")."""
        try:
            from pick_interfaces.msg import ObjectSize
            msg = ObjectSize(height_mm=float(self.DUMMY_MM[0]), width_mm=float(self.DUMMY_MM[1]),
                             depth_mm=float(self.DUMMY_MM[2]))
            msg.header.frame_id = self.size_name or 'dummy'
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.fixed_pub.publish(msg)
        except Exception as exc:                         # noqa: BLE001 - an extra
            self.node.get_logger().warn(f'fixed size not published ({exc})')

    def _on_get_size(self, _request, response):
        """held_object/get_size (std_srvs/Trigger): pushes the fixed size again (and, with
        Dummy size on, held_object/size) and answers both sizes as JSON."""
        self._publish_fixed()
        if self.dummy:
            self._publish_dummy()
        m = self.measured_size
        h, w, d = self.DUMMY_MM
        response.success = True
        response.message = json.dumps({
            'fixed': {'name': self.size_name, 'height_mm': h, 'width_mm': w, 'depth_mm': d,
                      'dummy_on': self.dummy},
            'measured': (None if m is None else
                         {'height_mm': m.height_mm, 'width_mm': m.width_mm,
                          'depth_mm': m.depth_mm, 'stamp': m.header.stamp.sec})})
        return response

    def _publish_dummy(self):
        if self.dummy:
            from pick_interfaces.msg import ObjectSize
            msg = ObjectSize(height_mm=self.DUMMY_MM[0], width_mm=self.DUMMY_MM[1],
                             depth_mm=self.DUMMY_MM[2])
            msg.header.frame_id = 'dummy'
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.size_pub.publish(msg)

    def set_dummy(self, on):
        from pick_interfaces.msg import ObjectSize
        self.dummy = on
        if on:
            self._publish_dummy()
            h, w, d = self.DUMMY_MM
            self.say(f'DUMMY SIZE on: publishing {h:.0f} x {w:.0f} x {d:.0f} mm on '
                     f'held_object/size every second; the next felt contact attaches it')
        else:
            size = self.node.object_size
            if size is not None and size['source'] == 'dummy':
                msg = ObjectSize()                   # zeros: no object
                msg.header.frame_id = 'dummy'
                self.size_pub.publish(msg)
            self.say('DUMMY SIZE off')

    def _on_action(self, msg):
        if self.click_only and msg.data.strip().lower().startswith('ready_to_pick'):
            self.report('pick_failed: click-only mode (--click), no box model')
            return
        super()._on_action(msg)

    def _depth_cal_text(self):
        try:
            import yaml
            d = yaml.safe_load(open(depth_cal.FILE)) or {}
            return f'{d.get("rms_after_mm")} mm rms ({d.get("placements")} placements)'
        except (OSError, ValueError):
            return None

    # -- AUTO CALIBRATE, for the page (2026-11-16) ---------------------------------

    AUTOCAL_RUNNING = ('weigh', 'wait_box', 'choose', 'measure', 'fit')
    AUTOCAL_POINTS = 150          # error-map points sent (the page redraws them on change only)

    def _autocal_running(self):
        """The one-button run is going (a step of its own, and its job alive:
        a job that died leaves its last step behind)."""
        return bool(self.busy and (getattr(self, 'autocal', None) or {}).get('step')
                    in self.AUTOCAL_RUNNING)

    def _autocal_state(self):
        """A copy of the run's progress and result (it writes them from its own
        thread), in plain numbers, the error map's points capped and rounded --
        the page gets this 5 times a second."""
        ac = dict(getattr(self, 'autocal', None) or {})
        if not ac:
            return {}
        mm, metres = {'dx', 'dy', 'dz', 'e'}, {'x', 'y', 'z'}
        try:
            points = []
            for p in list(ac.get('points') or [])[:self.AUTOCAL_POINTS]:
                if isinstance(p, dict):
                    points.append({k: (_round(v, 4) if k in metres else
                                       _round(v, 1) if k in mm else v) for k, v in p.items()})
            ac['points'] = points
            ac['running'] = self._autocal_running()
            return json.loads(json.dumps(_plain(ac), default=str))
        except Exception as exc:                     # noqa: BLE001 - never the whole page
            # (a snapshot that raises ends the page's event stream: nothing would update)
            return {'step': str(ac.get('step')), 'running': self._autocal_running(),
                    'text': f'{ac.get("text") or ""} (the page could not show the rest: {exc})'}

    def tip_arm(self):
        """The arm with a tool on, else left."""
        tools = self.node.args.tools
        return next((a for a in ('left', 'right') if tools.get(a, {}).get('on')), 'left')

    def _start(self, work, label=None):
        if self.busy:
            return False, 'busy'
        self.in_background(work)
        return True, label or 'started'

    # -- a click on the picture ------------------------------------------------------

    def click(self, x, y, approach=None, arm=None):
        """x, y in 0..1 of the picture shown. approach / arm (the Advanced tab's CLICK TO
        MOVE, 2026-11-24): this point, FRONT or TOP, by that arm -- whatever the box model
        would say; checked first, MOVE goes (as a typed target)."""
        advanced = approach is not None or arm is not None
        if not self.click_only and not self.anchor_mode and not advanced:
            return False, 'the box model picks the point: DETECT BOX (or Click to move, Advanced tab)'
        if self.teaching or self.calibrating or self.calib_view is not None:
            return False, 'not now: finish the step in progress'
        if self.busy:
            return False, 'busy'
        if advanced:
            approach = str(approach or 'front').lower()
            arm = str(arm or TOOL_ARM.get(self.pick_tool, 'left')).lower()
            if approach not in ('front', 'top'):
                return False, 'front or top?'
            if arm not in ('left', 'right'):
                return False, 'left or right arm?'
            # the arm chooses the gripper (left: vacuum, right: fingers), as a typed target
            self.set_tool_mode(next(t for t, a in TOOL_ARM.items() if a == arm))
            self.top_down = approach == 'top'
            self.model_pick = None
            self.say(f'click to move: a {approach.upper()} pick by the {arm} arm')
        self.picker_shown = None                         # a point of your own now
        self.retry = None
        self.check_shown = False
        self.node.pick_box = None                        # (no measured face for it)
        self.node.pick_size = None                       # (nor the box model's size, 2026-11-17)
        self.node.pick_normal = None
        self.node.pick_face_mm = None
        self.target = self.box = None
        self.node.resume()
        if self.view == 'captured' and self.frame is not None:
            h, w = self.frame[0].shape[:2]
            check = self.select_point(x * w, y * h)
            if check is None:
                return False, self.status
            if self.mode != 'pick':
                self.in_background(lambda: self.ensure_pick_mode() and
                                   self.check_pick(check, in_job=True))
            else:
                threading.Thread(target=self.check_pick, args=(check,), daemon=True).start()
            return True, 'checking'

        # live: a fresh capture (arms to pre_pick first), then that point
        def job():
            if not self.ensure_pick_mode():
                return
            self.capture()
            if self.frame is None:
                return
            self.view = 'captured'
            h, w = self.frame[0].shape[:2]
            check = self.select_point(x * w, y * h)
            if check is not None:
                self.check_pick(check, in_job=True)
        self.in_background(job)
        return True, 'capturing'

    # -- DETECT BOX: the model, then the reach check (nothing moves) -----------------

    def capture(self):
        self.picker_shown = None                         # RECAPTURE: the camera again
        self.check_shown = False
        super().capture()

    def finish_pick(self, arm):
        """After the pick: the camera's check, then its picture -- the scene now,
        the box's outline (red where it is gone), the verdict -- in the
        captured view. A fresh capture under it, so the next click or DETECT
        BOX works on the scene as it is now."""
        asked = time.monotonic()
        super().finish_pick(arm)
        r = self.pick_result or {}
        self.record_pick(r)
        # not taken (or can't tell): MOVE becomes TRY AGAIN, for that box only
        self.retry = ({'xyz': r.get('xyz'), 'outcome': r.get('outcome') or '?',
                       'pick': self.pick, 'target': self.target}
                      if r.get('picked') is not True
                      and r.get('outcome') not in ('arm_out', 'not_started', 'stopped')
                      and not r.get('base_adjust')                # (the base moves first)
                      and r.get('xyz') and self.pick is not None else None)
        if self.last_touch is None:                      # (an arm out keeps it, for RETURN)
            self.pick = self.check = None
            self.box = self.model_pick = None
        shown = self._new_picture(asked)
        if shown is None:
            return                                       # no check ran: nothing new to show
        if self.last_touch is None:
            self.capture()                               # the scene now (the arm is back)
        self.picker_shown, self.scene_shown = shown
        self.check_shown = True
        self.view = 'captured'

    def _new_picture(self, asked, wait=2.0):
        """The model's picture and scene published after `asked` (they come just
        before its answer): (image, scene or None), or None."""
        deadline = time.monotonic() + wait
        fresh = lambda m: m is not None and m[1] >= asked
        while time.monotonic() < deadline and not (fresh(self.picker_image) and
                                                   fresh(self.scene_msg)):
            time.sleep(0.03)
        if not fresh(self.picker_image):
            return None
        return self.picker_image[0], (self.scene_msg[0] if fresh(self.scene_msg) else None)

    def _on_scene(self, msg):
        try:
            self.scene_msg = (json.loads(msg.data), time.monotonic())
        except ValueError:
            return
        # the last of each kind, for the target and result cards
        setattr(self, 'last_check_scene' if self.scene_msg[0].get('kind') == 'check'
                else 'last_detect_scene', self.scene_msg[0])

    def _on_picker_image(self, msg):
        try:
            self.picker_image = (decode_image(msg), time.monotonic())
        except ValueError:
            pass

    def detect_box(self, start_from=None, before_check=None):
        """DETECT BOX: the box picker looks (5 frames), its drawing is shown --
        every box, the one it chose, FRONT or TOP by its rules -- the pick is
        planned; nothing moves until MOVE.

        PICK ALL's look-ahead (the arm away at the drop): start_from, the joints
        the reach check plans from (the pre_pick the arm comes back to; nothing
        is moved to get there), and before_check(), called once the box is
        chosen -- False: stop there, no reach check (the arm came into the
        picture while the picker looked)."""
        if start_from is None and not self.ensure_pick_mode():
            return
        if not self.detect_client.wait_for_service(timeout_sec=3.0):
            self.say(f'no box model ({self.detect_client.srv_name}) - is box_model_node.py '
                     f'running?', True)
            return
        self.say('DETECT BOX: the box picker is looking (5 frames)...')
        asked = time.monotonic()
        # the frame and the octomap meanwhile: the same still scene (~2 s saved)
        captured = threading.Thread(target=self.capture, daemon=True)
        captured.start()
        answer = self.node.wait(self.detect_client.call_async(
            DetectTarget.Request(approach='auto', tool=self.pick_tool)), 90.0)   # its rules decide
        captured.join()                                  # (before the drawing: it clears it)
        # its drawing (published just before the answer): shown either way
        self.check_shown = False
        self.picker_shown, self.scene_shown = self._new_picture(asked) or (None, None)
        if answer is None or not answer.found:
            self.box = None
            self.pick = self.check = None
            if self.picker_shown is not None:
                self.view = 'captured'
            self.say('no box: ' + (answer.message if answer else 'the model did not answer'),
                     True)
            return
        self.box = self.target = answer.target
        self._box_from_plan = False
        self.take_target_pose(answer.target, asked)     # its pose, when given (2026-11-24)
        box = self.target_box(answer.target)            # (as measured, before prepare_target)
        self.prepare_target(answer.target)              # the tool's arm, the box matched
        self.carve_target(box)                          # the map without it (2026-11-24)
        self.target_pub.publish(answer.target)
        if self.picking_all is not None:
            self._remember_plan(self.picking_all)       # the boxes after this one (2026-11-18)
        if self.frame is None:
            return
        self.view = 'captured'
        t = answer.target
        self.top_down = t.approach == PickTarget.APPROACH_TOP
        h, w = self.frame[0].shape[:2]
        check = self.select_point(t.u * w / float(t.image_width or w),
                                  t.v * h / float(t.image_height or h),
                                  world=np.array([t.position.x, t.position.y, t.position.z]))
        self.say(f'box: {answer.message}')
        self.model_pick = self.pick
        if check is not None:
            if before_check is not None and not before_check():
                return
            if start_from is not None:
                check['start_from'] = [float(v) for v in start_from]
            self.check_pick(check, in_job=True)
            ok = check.get('ok')
            base = ''
            if ok is False and check.get('not_here'):    # not pickable from here: the wheels
                self.base_correction = self.base_correction_for(
                    self._target_xyz(t), t.approach, check.get('why') or 'not reachable')
                base = f' - base: {self.correction_text(self.base_correction)}'
                self.unreachable_adjust(check.get('why') or 'not reachable')
                self.retry = None
            elif ok and self.picking_all is None:
                self.base_correction = None              # (this one can be picked from here)
            self.say(f'{t.approach.upper()} pick of the box shown - ' +
                     (('picking it' if self.bypass or self.picking_all is not None
                       else 'press MOVE to pick it') if ok else
                      f'cannot pick it: {check.get("why") or "not reachable"}{base}'), not ok)

    def move(self):
        """MOVE: a detected box is picked as ready_to_pick does -- its box
        attached at contact, then the camera's check (pick_result); a point of
        your own is only touched."""
        if self.busy:
            return
        if self.pick is None or self.pick is not getattr(self, 'model_pick', None):
            self.node.pick_box = self.node.pick_face_mm = self.node.pick_normal = None
            self.node.pick_size = None                   # (a point of your own: no box, 2026-11-17)
            return super().move()
        self.in_background(lambda: self._pick_and_retry(self._pick_detected))

    def _pick_and_retry(self, first):
        """`first` (the pick, or TRY AGAIN), then TRY AGAIN by itself while the
        box is not taken -- until it is, or --adjust-after failures on it have
        asked the wheels to move (base_adjust), or STOP."""
        self.abort.clear()                               # a new command: STOP is past
        tries = max(1, int(getattr(self.node.args, 'adjust_after', 2) or 1))
        n = 1
        try:
            self.final_attempt = tries == 1
            first()
            while (self.retry is not None and n < tries and not self.halted()
                   and self.last_touch is None):
                n += 1
                self.final_attempt = n == tries
                self.say(f'not picked ({self.retry["outcome"]}) - trying again by itself '
                         f'({n}/{tries})')
                self.try_again()
        finally:
            self.final_attempt = True
            self.activity = None

    def manual_target(self, xyz_cam, approach):
        """ADVANCED: the point typed in the colour camera's optical frame (x
        right, y down, z forward, m -- as the box picker gives it), picked
        FRONT or TOP as typed: to pre_pick, a fresh capture (frame and map),
        into the world by the TF, the reach check, shown; MOVE picks it."""
        self.retry = self.model_pick = None
        self.picker_shown, self.check_shown = None, False
        self.node.pick_box = self.node.pick_face_mm = self.node.pick_normal = None
        self.node.pick_size = None                       # (prepare_target below clears it too)
        if not self.ensure_pick_mode():
            return
        self.capture()
        if self.frame is None:
            return
        bgr, _depth, info, frame_id = self.frame
        m = self.node.lookup(BASE_FRAME, frame_id)
        if m is None or info is None:
            self.say(f'no transform from the camera ({frame_id}) to {BASE_FRAME}', True)
            return
        q = np.asarray(xyz_cam, float)
        p = m[:3, :3] @ q + m[:3, 3]
        k = np.asarray(info.k, float).reshape(3, 3)
        h, w = bgr.shape[:2]
        u = (k[0, 0] * q[0] / q[2] + k[0, 2]) * w / float(info.width or w)
        v = (k[1, 1] * q[1] / q[2] + k[1, 2]) * h / float(info.height or h)
        t = PickTarget()
        t.header.frame_id = BASE_FRAME
        t.header.stamp = self.node.get_clock().now().to_msg()
        t.position.x, t.position.y, t.position.z = (float(c) for c in p)
        t.approach = approach
        t.u, t.v = float(u), float(v)
        t.image_width, t.image_height = int(w), int(h)
        self.box = self.target = t
        self.prepare_target(t)                           # the tool and its arm
        self.top_down = approach == 'top'
        self.view = 'captured'
        self.say(f'typed target: camera ({q[0]:+.3f}, {q[1]:+.3f}, {q[2]:.3f}) m = world '
                 f'x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f}, {approach.upper()} - checking '
                 f'the reach')
        if not (0 <= u < w and 0 <= v < h):
            self.say('the typed point is outside the camera picture - is it in the camera '
                     'frame (x right, y down, z forward)?', True)
        check = self.select_point(min(max(u, 0), w - 1), min(max(v, 0), h - 1), world=p)
        if check is not None:
            self.check_pick(check, in_job=True)

    def _detect_job(self):
        self.retry = None                                # a fresh look: no TRY AGAIN
        self.activity = 'detecting'
        try:
            self.detect_box()
        finally:
            self.activity = None
        # BYPASS: a box the reach check passed is picked at once, as MOVE would
        if self.bypass and self._detected_pickable() and not self.halted():
            self._pick_and_retry(self._pick_detected)

    def _detected_pickable(self):
        """DETECT BOX's box has a pick the reach check passed."""
        return (self.pick is not None and self.pick is self.model_pick
                and (self.check or {}).get('ok') is True)

    # -- PICK ALL ----------------------------------------------------------------------

    PICK_ALL_ROUNDS = 200         # at most this many detections in one PICK ALL (a backstop);
    #                               also the most the page's count may ask for
    SKIP_FAILED = 'not skipped'   # the look-ahead's fate when the picker refused its skip
    PICK_ALL_PASSES = 3           # rounds over the skipped boxes, while each one takes some
    PICK_ALL_REOFFERS = 3         # a skipped box offered again: skipped again this often per pass
    VIEW_MARGIN_PX = 30           # the picture's edges widened (the lens shows a little more)
    ARM_RADIUS_M = 0.05           # the arm, as a chain of spheres this big
    BOX_UNKNOWN_M = 0.15          # a box on the cup: at least this long (its depth is not seen)

    @classmethod
    def _pick_count(cls, raw):
        """The page's count for PICK ALL (2026-11-17): (True, None) for every box
        ("all", 0, or none given), (True, n) for 1..PICK_ALL_ROUNDS, (False, None)
        for anything else (refused, never guessed: it decides how many boxes move)."""
        if raw is None or (isinstance(raw, str) and raw.strip().lower() in ('', 'all')):
            return True, None
        if isinstance(raw, bool):
            return False, None
        try:
            f = float(raw)
        except (TypeError, ValueError):
            return False, None
        if not np.isfinite(f) or f != int(f):
            return False, None
        n = int(f)
        if n == 0:
            return True, None
        return (True, n) if 1 <= n <= cls.PICK_ALL_ROUNDS else (False, None)

    @staticmethod
    def _enough(run):
        """PICK N (2026-11-17): N boxes picked -- nothing more is started (no look,
        no reach check, no pick). Never with "All" (want None)."""
        want = run.get('want')
        return bool(want) and run['picked'] >= want

    @staticmethod
    def _picked_text(run):
        """"2 of 3 picked" (PICK N) / "2 picked" (All)."""
        want = run.get('want')
        return f'{run["picked"]} of {want} picked' if want else f'{run["picked"]} picked'

    def pick_all(self, want=None):
        """PICK ALL: clear every box it can -- the picker's boxes one after another,
        with no MOVE to press: DETECT BOX, the pick, the drop, the next.

        want (2026-11-17, the page's count): stop once that many boxes are picked
        (_enough: checked before every look, in the look-ahead and before the
        next pick, so no extra box is started); None: every box it can, as
        before. A box the camera could not judge but the cup weighed (held)
        counts as picked ("picked (by weight)"), so an exact count does not
        take one too many.

        A box it cannot pick is never tried: the reach check says no, it is
        skipped (the picker's "skip") and the next one taken. One try per box
        (2026-11-05: a box not taken cost 1.5-2.5 min of TRY AGAIN): one the
        camera says is still in its place is skipped -- flagged first when the
        cup touched it (photos for a person). The base is never asked to move.

        To clear everything it can (2026-11-05): when the picker has no box left
        but some were skipped and others taken meanwhile, it goes round once
        more -- the skipped ones forgotten, as taking their neighbours may have
        freed them -- until a round takes none (at most PICK_ALL_PASSES). A box
        the reach check could never pick from here (out of reach, the wrist, no
        posture: not "something in the way") is skipped at once in the later
        rounds, with no reach check.

        The next box is found while the arm takes the last one away
        (_look_ahead): once the arm has backed out and it -- and the box it may
        hold -- is out of the camera's picture, the camera checks the pick, the
        picker looks for the next box and the reach check plans it from the
        pre_pick the arm comes back to, skipping what cannot be picked.

        Ends when a round takes nothing, on STOP, with an arm left out or a box
        still on the cup -- or with `want` boxes picked. The boxes skipped in the
        last round stay skipped after it: Forget skipped brings them back."""
        self.base_correction = None
        run = self.picking_all = {'round': 0, 'picked': 0, 'skipped': 0, 'pass': 1,
                                  'want': want,
                                  'unreachable': [], 'picks': [], 'out_of_reach': [],
                                  'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                                  't0': time.monotonic(), 'last_end': time.monotonic()}
        self.abort.clear()                               # a new command: STOP is past
        why, bad = 'STOP', True
        try:
            last = self._say_cmd(self.model_cmd('reset'))   # every box in view, skipped ones too
            while True:
                taken = run['picked']
                run['skipped'], run['retry'], run['reoffers'] = 0, 0, 0
                run['out_of_reach'] = []                 # (this round's: what is left at the end)
                given_up = []                            # where this round's skipped boxes are
                tried = []                               # tried: the camera could not tell / dropped
                run['plan'], run['ref'] = [], None       # (a round starts with a full look)
                go, why, bad = self._next_pickable(run, given_up, tried)
                while go and not self._enough(run):
                    go, why, bad = self._pick_all_one(run, given_up, tried)
                if not bad and self._enough(run):
                    # PICK N (2026-11-17): done as asked -- nothing left half-chosen
                    # for MOVE (the box just picked is gone)
                    why = f'{run["picked"]} picked, as asked'
                    self.box = self.pick = self.check = self.model_pick = None
                    break
                if bad or not run['retry'] or run['picked'] == taken or \
                        run['pass'] >= self.PICK_ALL_PASSES:
                    break
                # skipped boxes that may come free now their neighbours are gone
                run['pass'] += 1
                self.say(f'PICK ALL: round {run["pass"]} - the {run["retry"]} box(es) skipped '
                         f'that may be free now, once more ({run["picked"] - taken} taken in '
                         f'the last round)')
                last = self._say_cmd(self.model_cmd('reset'))
                if last is None or not last.get('ok'):
                    why, bad = 'the picker did not forget the skipped boxes', True
                    break
        finally:
            self.picking_all = None
            self._ahead = None
            self.retry = None
            self.activity = None
            if self.pick is None:
                # (2026-11-17) no box left chosen: the box model's size of the last
                # one must not ride on a later touch (a click, a wall touch)
                self.node.pick_size = None
        dropped = f', {run["dropped"]} dropped' if run.get('dropped') else ''
        rounds = f' in {run["pass"]} rounds' if run['pass'] > 1 else ''
        left = run.get('out_of_reach') or []
        if left:                                         # the boxes left that it could not reach
            self.base_correction = dict(left[0], more=len(left) - 1)
        fault = getattr(self.node, 'motor_fault', None)
        if bad and str(why).startswith('STOP') and fault:
            # (2026-11-18) the STOP was a motor that stopped driving: say which
            why = (f'STOP - the {fault["joint"]} motor stopped driving at {fault["time"]} '
                   f'(status {fault["status"]:g}); the driver re-enables it where it is - check '
                   f'its power and CAN cable, then clear STOP')
        rep = self._pick_all_report(run, why, bad)
        took = f'; {self._duration(rep["total_s"])} in all' + (
            f', {self._duration(rep["per_box_s"])} per box picked (each pick '
            f'{self._duration(rep["pick_s"])})' if rep['per_box_s'] else '')
        self.say(f'PICK ALL done: {self._picked_text(run)}, {run["skipped"]} skipped{dropped}'
                 f'{rounds} - {why}{took}' +
                 ('. The skipped boxes stay skipped: Forget skipped (Advanced) brings them back'
                  if run['skipped'] else '') +
                 (f'. Base correction for the box out of reach: '
                  f'{self.correction_text(self.base_correction)}' if left else '') +
                 (f'. Time record: {rep["file"]}' if rep['file'] else ''), bad)

    @staticmethod
    def _for_good(why):
        """A reach check's no that taking other boxes cannot change (out of reach,
        the wrist, no posture, too near the camera) -- not "something in the
        way" or "blocked", nor a check that failed or was stopped. Nor one that
        ran out of time (2026-11-17: "... found in 30 s (--plan-budget)" is the
        search's clock, not the box's place -- the next round looks again)."""
        w = (why or '').lower()
        return bool(w) and not any(k in w for k in ('in the way', 'blocked', 'could not check',
                                                     'stop', 'plan-budget'))

    def _next_pickable(self, run, given_up, tried, detect=None, can_wait=True):
        """DETECT BOX until the picker offers a box the reach check can pick
        (self.pick, as DETECT BOX leaves it), skipping every one it cannot -- one
        known from an earlier round to be out of reach from here without a
        reach check. detect(before_check): how to look (the look-ahead's,
        during the drop). (found, why not, whether that is a fault).

        With "No base movement" off (self.no_base_move False), a box out of reach
        that a base move would bring into reach is not skipped: Pick all waits
        for the base to be moved (_wait_for_base) and picks it then. can_wait
        False (the look-ahead, the arm still away): ('wait', ...) instead --
        pick_all waits once the arm is back."""
        detect = detect or (lambda before_check: self._detect_from_plan(None, before_check))
        while True:
            if self.halted():
                return False, 'STOP', True
            if self._enough(run):                        # PICK N: done -- no look (2026-11-17)
                return False, f'{run["picked"]} picked, as asked', False
            if run['round'] >= self.PICK_ALL_ROUNDS:
                return False, f'{self.PICK_ALL_ROUNDS} detections, the most in one PICK ALL', True
            run['round'] += 1
            self.say(f'PICK ALL {run["round"]}: looking ({self._picked_text(run)}, '
                     f'{run["skipped"]} skipped so far)')
            self.retry = None
            self.box = self.pick = self.check = self.model_pick = None   # this look's only
            known = []

            def before_check():
                at = self._target_xyz(self.box)
                known.extend(u for u in run.get('unreachable', [])
                             if np.linalg.norm(at - u['xyz']) < 0.03)
                return not known                         # (known: no reach check again)
            detect(before_check)
            if self.halted():
                return False, 'STOP', True
            if self.box is None:
                return (False, 'no box to take (the picker found none, or its look failed: '
                        'above)', False)
            where = self._target_xyz(self.box)
            retry = True                                 # may come free in a later round
            if any(np.linalg.norm(where - g) < 0.03 for g in given_up):
                # skipped already: its outline in the picture did not cover it -- again
                run['reoffers'] = run.get('reoffers', 0) + 1
                if run['reoffers'] > self.PICK_ALL_REOFFERS:
                    return False, 'the picker keeps offering boxes it was told to skip', True
                reason, retry = 'offered again after a skip', False
            elif known or (not self._detected_pickable() and (self.check or {}).get('not_here')):
                # out of reach from here: a base move would help
                why = known[0]['why'] if known else \
                    ((self.check or {}).get('why') or 'it cannot be picked from here')
                corr = self.base_correction_for(where, self.box.approach, why)
                centre = False
                if not corr['moves'] and corr['inside']:
                    # in its zone already and still out of reach: the zone's middle, if
                    # that is any move at all
                    corr = self.base_correction_for(where, self.box.approach, why, True)
                    centre = True
                if not self.no_base_move and corr['moves']:
                    if not can_wait:
                        return 'wait', why, False        # (the arm away: once it is back)
                    got, where = self._wait_for_base(run, given_up, tried, corr, centre)
                    if got == 'pickable':
                        return True, None, False
                    if got == 'stop':
                        return False, 'STOP', True
                    if got == 'gone':
                        continue                         # (out of view now: look again)
                    reason, retry = 'skipped while waiting for the base (Skip box)', False
                    corr = self.base_correction or corr
                elif known:
                    reason, retry = f'out of reach from here, as found before ({why})', False
                else:
                    reason = why
                    if self._for_good(reason):
                        run.setdefault('unreachable', []).append({'xyz': where, 'why': reason})
                        retry = False
                run.setdefault('out_of_reach', []).append(corr)
            elif not self._detected_pickable():
                reason = (self.check or {}).get('why') or 'it cannot be picked from here'
            elif any(np.linalg.norm(where - g) < 0.03 for g in tried):
                reason = 'tried once already (the camera could not tell, or it was dropped)'
            else:
                return True, None, False
            if not self._skip_box(where, given_up, reason):
                return False, 'the picker did not skip it', True
            run['skipped'] += 1
            run['retry'] = run.get('retry', 0) + int(retry)

    BASE_CLOSE_M = 0.03           # every move left this small or less: try the reach again
    BASE_STILL_M = 0.01           # two looks this close: the base has stopped

    def _wait_for_base(self, run, given_up, tried, corr, centre=False):
        """PICK ALL with base movement allowed, a box out of reach: the alert (the
        correction, on the page and on <ns>/base_correction), then the camera
        watched -- each look shows what is left to move -- until the box is
        within BASE_CLOSE_M of its spot and the base has stopped (two looks
        within BASE_STILL_M); then the reach check, and picked if it passes (else
        on waiting, with the new correction). The alert's Try now checks the
        reach as it is; Skip box gives up on it. Once the base has moved, every
        place remembered (skipped boxes, out of reach) is from before: forgotten.
        (result, where): 'pickable' (self.pick checked), 'skip', 'gone' (the box
        out of view after the base moved), 'stop'."""
        where0 = np.array(corr['box'], float)
        where, prev, last_try = where0, None, None
        moved = False                                    # centre: the zone's middle, not its edge
        misses = 0                                       # looks in a row with no box
        self._base_cmd = None
        self.base_correction = corr
        self.base_wait = {'correction': corr, 'since': time.time(), 'note': '', 'checking': False}
        self._publish_base('needed', corr)
        self.say(f'PICK ALL: cannot pick this box from here ({corr["why"]}) - move the base: '
                 f'{self.correction_text(corr)}. It goes on by itself once the box is in place '
                 f'(or: Try now / Skip box)', True)
        result = 'stop'
        try:
            while not self.halted():
                cmd, self._base_cmd = self._base_cmd, None
                if cmd == 'skip':
                    result = 'skip'
                    break
                self.box = self.pick = self.check = self.model_pick = None
                self.detect_box(before_check=lambda: False)   # the look and the map; no reach check
                if self.halted():
                    break
                if self.box is None:
                    misses += 1
                    dead = any(k in (self.status or '') for k in (
                        'failed to start', 'stopped while looking', 'no depth frames',
                        'no camera frames', 'did not answer'))
                    self.base_wait['note'] = (
                        'the camera / box picker is not sending pictures (the D455 unplugged? '
                        'check terminal 1) - waiting' if dead else
                        'no box in view right now - still moving?')
                    if moved and not dead:
                        result = 'gone'
                        break
                    time.sleep(2.0 if dead else 0.5)
                    continue
                misses = 0
                where = self._target_xyz(self.box)
                moved = moved or float(np.linalg.norm(where - where0)) > 0.02
                corr = self.base_correction_for(where, self.box.approach, corr['why'], centre)
                still = prev is not None and float(np.linalg.norm(where - prev)) < self.BASE_STILL_M
                prev = where
                close = all(m['m'] <= self.BASE_CLOSE_M for m in corr['moves'])
                self.base_correction = corr
                self.base_wait.update(correction=corr, note=(
                    'in place - checking the reach' if close and still else
                    'in place - waiting for the base to stop' if close else
                    'waiting for the base to move'))
                self._publish_base('needed', corr)
                fresh = last_try is None or float(np.linalg.norm(where - last_try)) > 0.01
                if cmd == 'try' or (close and still and fresh):
                    last_try = where
                    check = self.check
                    if check is not None:
                        self.base_wait.update(checking=True, note=(
                            'Try now: checking the reach where the robot stands - up to 30 s'
                            if cmd == 'try' else 'in place - checking the reach - up to 30 s'))
                        self.check_pick(check, in_job=True)
                        self.base_wait['checking'] = False
                        if self._detected_pickable():
                            result = 'pickable'
                            break
                        why = check.get('why') or 'not reachable'
                        # in its zone already and still not: on to the middle of it
                        inside = self.base_correction_for(where, self.box.approach, why)['inside']
                        centre = centre or inside
                        corr = self.base_correction_for(where, self.box.approach, why, centre)
                        self.base_correction = corr
                        self.base_wait.update(correction=corr, note=(
                            f'still out of reach here ({why}) - '
                            + (self.correction_text(corr) if corr['moves'] else 'Skip box?')))
                        self.say(f'PICK ALL: still cannot pick it ({why}) - '
                                 f'{self.correction_text(corr)}, or Skip box', True)
                time.sleep(0.3)
        finally:
            self.base_wait = None
            self._base_cmd = None
            self._publish_base({'pickable': 'done', 'skip': 'skipped', 'gone': 'done'}.get(
                result, 'cancelled'), corr)
        if moved:                                        # the robot moved: all places are old
            self._say_cmd(self.model_cmd('reset'))
            given_up.clear()
            tried.clear()
            run['unreachable'] = []
            run['out_of_reach'] = []
            run['reoffers'] = 0
        if result == 'pickable':
            self.base_correction = None
            self.say('PICK ALL: the box is in reach now - picking it')
        return result, where

    def _publish_base(self, state, corr):
        """<ns>/base_correction (latched JSON): what the base should do -- "needed"
        with the moves, then "done" / "skipped" / "cancelled"."""
        try:
            self.base_corr_pub.publish(String(data=json.dumps(
                {'state': state, 'moves': (corr or {}).get('moves', []),
                 'box': (corr or {}).get('box'), 'approach': (corr or {}).get('approach'),
                 'spot': (corr or {}).get('spot'), 'why': (corr or {}).get('why'),
                 'time': time.strftime('%Y-%m-%d %H:%M:%S')})))
        except Exception as exc:                         # noqa: BLE001 - only a report
            self.node.get_logger().warn(f'base_correction: {exc}')

    def _pick_all_one(self, run, given_up, tried):
        """The box DETECT BOX left in self.pick, picked -- one try -- with the next
        box looked for meanwhile (_look_ahead). (go on, why not, fault)"""
        if not self.ensure_pick_mode():
            return False, 'STOP' if self.halted() else 'could not get to pre_pick', True
        if run.get('ref') is not None:
            run['ref']['checked'] = False                # this pick changes the scene: look once
        _u, _v, point, arm, origin = self.pick
        mine = {'pick': self.pick, 'target': self.target, 'close_up': self.close_up,
                'where': self._target_xyz(self.box if self.box is not None else self.target),
                'from_plan': bool(getattr(self, '_box_from_plan', False))}
        ahead = {'arm': arm, 'box_m': self._box_size_m(self.target), 'box': 0.0, 'start': None,
                 'returning': threading.Event(), 'done': threading.Event(),
                 'cancel': threading.Event(), 'verified': None, 'fate': None, 'found': None}
        worker = threading.Thread(target=self._look_ahead,
                                  args=(ahead, mine, run, given_up, tried), daemon=True)
        self._ahead = ahead                              # on_returning: the arm on its way back
        self.retry = None
        self.activity = 'picking'
        self.report('picking')
        t_start = time.monotonic()                       # (the time record: from here)
        worker.start()
        try:
            self.touch(arm, point, origin, self.frame)
        finally:
            ahead['done'].set()
            if self.last_touch is not None or self.halted() or \
                    not getattr(self, 'touch_moved', True):
                ahead['cancel'].set()                    # (refused, left out, STOP: no look-ahead)
            worker.join()
            self._ahead = None
            self.activity = None
        verified = ahead['verified']
        if verified is None and self.last_touch is None and not self.halted():
            # (no look-ahead) the cup's weight, else one depth frame of the box's spot
            # (the arm back at pre_pick, out of the picture); the camera check only in
            # camera mode, or with nothing to compare with
            verified = self._verified_by_weight(self.last_contact, mine)
            if self.last_contact is not None and not self._camera_check_mode() and \
                    run.get('ref') is not None:
                self._wait_arm_clear(arm)               # (back at pre_pick: out of view)
                verified = self._combine_checks(verified, self._verified_by_depth(run['ref']))
            elif self.last_contact is not None and (verified is None or verified[0] is not True):
                cam = self._spot_verdict(self.last_contact, longest=0.0)   # (the touch's own)
                if cam is not None:
                    verified = cam if verified is None or verified[0] is None else \
                        self._combine_checks(verified, cam)
        pick_stack.PickStack.finish_pick(self, arm, pick=mine['pick'], target=mine['target'],
                                         verified=verified, count=False)
        r = self.pick_result or {}
        self.record_pick(r, close_up=mine['close_up'])
        out = 'an arm is still out: RETURN it' if self.last_touch is not None else None
        if self.halted() or r.get('outcome') == 'stopped':
            self._time_pick(run, mine, r, 'stopped', t_start)
            return False, 'STOP' + (f' - {out}' if out else ''), True
        if out:
            self._time_pick(run, mine, r, 'arm out', t_start)
            return False, out, True
        if TOOL_ARM.get(self.pick_tool) in self.node.held:
            self._time_pick(run, mine, r, 'still on the cup', t_start)
            return False, 'a box is still on the cup: take it off, then RELEASE', True
        fate = ahead['fate']
        if fate == self.SKIP_FAILED:
            # the look-ahead's skip failed already: not tried a second time
            # (2026-11-17: twice after a Broken pipe, 2026-11-16 17:40:44)
            self._time_pick(run, mine, r, 'not skipped', t_start)
            return False, 'the picker did not skip it', True
        if fate is None:                                 # (no look-ahead: decided here)
            picked = False if r.get('outcome') == 'not_started' else r.get('picked')
            held = (self.last_contact or {}).get('held') is True and \
                r.get('outcome') != 'not_started'
            fate = self._box_fate(mine, picked, r.get('outcome'), self.last_contact is not None,
                                  run, given_up, tried, gone=r.get('outcome') == 'dropped',
                                  held=held)
            if fate is None:
                self._time_pick(run, mine, r, 'not skipped', t_start)
                return False, 'the picker did not skip it', True
        self._time_pick(run, mine, r, fate, t_start)
        if self._enough(run):
            # PICK N (2026-11-17): that was the last one asked for -- the next box
            # is neither used nor looked for
            return False, f'{run["picked"]} picked, as asked', False
        if ahead['found'] is not None:
            if ahead['found'][0] == 'wait':              # out of reach, the base may move: from here
                return self._next_pickable(run, given_up, tried)
            if ahead['found'][0]:
                self.say('PICK ALL: the next box was found and planned during the drop - '
                         'picking it')
            return ahead['found']
        return self._next_pickable(run, given_up, tried)

    def _time_pick(self, run, mine, r, result, t_start):
        """The time record of one box: how long its pick took (the arm leaving to its
        result known) and since the last box's end (with the waiting before it)."""
        now = time.monotonic()
        t = mine.get('target')
        face = [round(float(v)) for v in getattr(t, 'face_mm', None) if float(v) > 0] \
            if t is not None and getattr(t, 'face_mm', None) is not None else []
        entry = {'n': len(run['picks']) + 1, 'result': result, 'outcome': r.get('outcome'),
                 'seconds': round(now - t_start, 1), 'cycle': round(now - run['last_end'], 1),
                 'at': time.strftime('%H:%M:%S'), 'round': run.get('pass', 1),
                 'approach': getattr(t, 'approach', None) if t is not None else None,
                 'face_mm': face, 'xyz': [round(float(v), 3) for v in mine['where']]}
        run['picks'].append(entry)
        run['last_end'] = now
        count = f' ({self._picked_text(run)})' if run.get('want') else ''
        self.say(f'PICK ALL: box {entry["n"]} {result}{count} - {entry["seconds"]:.1f} s '
                 f'({entry["cycle"]:.1f} s since the last box)',
                 not str(result).startswith('picked'))   # ('picked (by weight)' too)

    @staticmethod
    def _duration(seconds):
        """42.3 -> "42.3 s", 252 -> "4 min 12 s"."""
        if seconds is None:
            return '-'
        if seconds < 60:
            return f'{seconds:.1f} s'
        return f'{int(seconds // 60)} min {int(round(seconds % 60))} s'

    def _pick_all_report(self, run, why, bad):
        """The run's time record: kept for the page (pick_all_report: it tells you it
        is done) and saved as native/logs/pick_all/pick_all_<when>.json and .csv.
        The report."""
        total = time.monotonic() - run['t0']
        picked = [p for p in run['picks'] if str(p['result']).startswith('picked')]
        report = {'id': int(time.time() * 1000), 'started': run['started'],
                  'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'total_s': round(total, 1),
                  'picked': run['picked'], 'want': run.get('want'), 'skipped': run['skipped'],
                  'dropped': run.get('dropped', 0), 'rounds': run.get('pass', 1), 'why': why,
                  'ok': not bad, 'per_box_s': round(total / len(picked), 1) if picked else None,
                  'pick_s': (round(sum(p['seconds'] for p in picked) / len(picked), 1)
                             if picked else None),
                  'picks': list(run['picks']), 'file': None,
                  'base_correction': self.base_correction}
        try:
            out = os.path.join(APP_DIR, '..', 'native', 'logs', 'pick_all')
            os.makedirs(out, exist_ok=True)
            base = os.path.join(os.path.abspath(out), time.strftime('pick_all_%Y-%m-%d_%H%M%S'))
            with open(base + '.json', 'w') as f:
                json.dump(report, f, indent=1)
            with open(base + '.csv', 'w') as f:
                f.write('n,result,outcome,seconds,since_last_s,at,round,approach,face_mm,x,y,z\n')
                for p in report['picks']:
                    f.write(','.join(str(v) for v in (
                        p['n'], p['result'], p['outcome'] or '', p['seconds'], p['cycle'], p['at'],
                        p['round'], p['approach'] or '', 'x'.join(str(v) for v in p['face_mm']),
                        *p['xyz'])) + '\n')
                f.write(f'total,,,{report["total_s"]},,{report["finished"][-8:]},{report["rounds"]},,,,,\n')
            report['file'] = base + '.json'
        except OSError as exc:
            self.node.get_logger().warn(f'PICK ALL: the time record was not saved ({exc})')
        self.pick_all_report = report
        return report

    def on_dropped(self, arm):
        """The box let go at the drop: PICK ALL's look-ahead stops counting a box on
        the cup (it kept one, and back at pre_pick its imaginary box reached into
        the picture: every look during the drop was thrown away, 6 s a pick,
        2026-11-05)."""
        ahead = getattr(self, '_ahead', None)
        if ahead is not None and ahead['arm'] == arm:
            ahead['box'] = 0.0

    def _box_fate(self, mine, picked, outcome, touched, run, given_up, tried, gone=False,
                  held=False):
        """After its pick: a box taken is counted; one not taken and still in its
        place is skipped (flagged first when the cup touched it: photos for a
        person); one gone from its place without being taken (dropped, knocked
        off) is not -- the picker skips by the place in the picture, and what is
        there now is another box, or the next one behind; one the camera could
        not tell about is remembered -- offered again, it is skipped then.
        held (2026-11-17): the cup weighed the box after the press -- one the
        camera could not tell about is counted as picked then ('picked (by
        weight)'), so PICK N does not take one too many; it is remembered as
        tried all the same (offered again: skipped, not picked twice).
        'picked', 'picked (by weight)', 'skipped', 'dropped', 'tried', or None
        (the picker did not skip)."""
        if picked is True:
            run['picked'] += 1
            return 'picked'
        if picked is None:
            tried.append(mine['where'])
            if held:
                run['picked'] += 1
                self.say(f'PICK ALL: the camera could not tell ({outcome or "?"}), but the cup '
                         f'weighed the box - counted as picked (by weight)')
                return 'picked (by weight)'
            return 'tried'
        if touched:
            self.model_cmd('flag', 15.0)                 # (before the skip: of this box)
        if gone:
            tried.append(mine['where'])                  # (fell back there: skipped then)
            run['dropped'] = run.get('dropped', 0) + 1
            self.say(f'PICK ALL: not taken ({outcome or "?"}), but gone from its place - '
                     f'not skipped (the picker may find it where it fell)', True)
            return 'dropped'
        if not self._skip_box(mine['where'], given_up, f'not picked: {outcome or "?"}'):
            return None
        run['skipped'] += 1
        run['retry'] = run.get('retry', 0) + 1           # (a later round tries it once more)
        return 'skipped'

    def on_returning(self, arm, lt, holding):
        """The touch is out of the box, on its way back: PICK ALL's look-ahead may
        start once the arm -- and the box, if the cup pressed one -- is out of the
        picture. The reach check plans from where the arm comes back to."""
        ahead = getattr(self, '_ahead', None)
        if ahead is None or ahead['arm'] != arm or ahead['returning'].is_set():
            return
        # (2026-11-17) the pose the arm really comes back to: touch's return_target
        # (the nominal pre_pick when near it), else where this pick started
        start = lt['start']
        target = getattr(self, 'return_target', None)
        if callable(target):
            try:
                start = target(arm, lt)
            except Exception as exc:                     # noqa: BLE001 - then the old start
                self.node.get_logger().warn(f'PICK ALL: return_target failed ({exc})')
                start = lt['start']
        ahead['start'] = [float(v) for v in (start if start is not None else lt['start'])]
        if holding or lt.get('pressed'):
            held = self.node.held.get(arm) or {}
            ahead['box'] = max([ahead['box_m']] + [float(v) for v in held.get('extents') or []])
        ahead['returning'].set()

    # -- PICK ALL's plan (2026-11-18): look once, then take the boxes in order ----------
    #
    # The user: "the detection side already detects everything initially, just check if it
    # is same, if it is same and unchanged then pick up next, only in case of change detect
    # once again and go pick". The 09:27 run took 65-114 s a box: a full DETECT BOX (4 s)
    # and the picker's camera check (~30 s, "CAN'T TELL YET: arm still in view") before
    # every box. Now: the picker's first look gives the whole order (box_model/scene "plan");
    # after each pick one depth frame (arm out of the picture) is compared with the last
    # look's -- only the picked box may have changed -- and the next box in the order is
    # planned at once. Any other change (a box knocked, fallen, moved): a full look again.

    def _remember_plan(self, run):
        """After a full DETECT BOX in PICK ALL: the picker's order after its target and
        what to compare the scene with (the averaged depth of that capture, the boxes'
        outlines, the target's)."""
        run['plan'], run['ref'] = [], None
        if str(getattr(self.node.args, 'pick_all_plan', 'on')) != 'on' or self.frame is None:
            return
        scene = self.scene_shown or {}
        plan = [q for q in (scene.get('plan') or []) if q.get('xyz') and q.get('u') is not None]
        boxes = scene.get('boxes') or []
        target = next((b.get('poly') for b in boxes if b.get('target')), None)
        if not plan or not boxes or target is None:
            return
        run['plan'] = plan
        run['ref'] = {'frame': self.frame, 'depth': self.frame[1].copy(), 'size': scene.get('size'),
                      'polys': [b.get('poly') for b in boxes], 'picked_poly': target,
                      'box_mm': [float(v) for v in (getattr(self.target, 'box_mm', None)
                                                    if getattr(self.target, 'box_mm', None) is not None
                                                    else [])],
                      'checked': False}

    def _polys_mask(self, polys, shape, size, grow=0):
        """A bool mask (shape) of the picker's outlines (in its picture of `size`),
        grown by `grow` px."""
        h, w = shape
        sx = w / float(size[0]) if size else 1.0
        sy = h / float(size[1]) if size else 1.0
        m = np.zeros((h, w), np.uint8)
        for poly in polys:
            if poly:
                pts = np.round(np.asarray(poly, float) * [sx, sy]).astype(np.int32)
                cv2.fillPoly(m, [pts], 1)
        if grow > 0:
            m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
        return m.astype(bool)

    def _scene_changed(self, ref):
        """Has anything but the picked box changed since ref's depth? One median of 3
        depth frames against it, inside the stack (the boxes' outlines, grown 15 px) and
        outside the picked box (grown 25 px: it and what was behind it). (changed True /
        False / None = cannot tell, text, the new depth)."""
        args = self.node.args
        d1, _last = self.node.averaged_depth(3)
        d0 = ref['depth']
        if d1 is None or d1.shape != d0.shape:
            return None, 'no depth frames to compare', None
        stack = self._polys_mask(ref['polys'], d0.shape, ref['size'], 15)
        picked = self._polys_mask([ref['picked_poly']], d0.shape, ref['size'], 25)
        region = stack & ~picked & (d0 > 0.15) & (d1 > 0.15)
        n = int(region.sum())
        if n < 500:
            return None, f'too little of the stack to compare ({n} px)', d1
        moved = region & (np.abs(d1 - d0) > float(getattr(args, 'plan_change_mm', 15.0)) / 1000.0)
        share = moved.sum() / float(n)
        biggest = 0
        if moved.any():
            k, _lab, stats, _c = cv2.connectedComponentsWithStats(moved.astype(np.uint8), connectivity=8)
            biggest = int(stats[1:, cv2.CC_STAT_AREA].max()) if k > 1 else 0
        text = f'{100 * share:.1f} % of the stack moved, the largest patch {biggest} px'
        changed = share > 0.02 or biggest > int(getattr(args, 'plan_change_px', 600))
        return changed, text, d1

    def _detect_from_plan(self, ahead, before_check):
        """PICK ALL's next box: the plan's next one if the scene is unchanged (checked
        once per pick, the arm out of the picture), else a full DETECT BOX (the
        look-ahead's during the drop when `ahead`)."""
        run = self.picking_all

        def full():
            if ahead is not None and run is not None and \
                    str(getattr(self.node.args, 'pick_all_plan', 'on')) == 'on':
                # (2026-11-18) a full look takes the picker 4-10 s and the arm comes back
                # through the picture in less ("the arm came into the picture while the
                # picker looked" every time): it looks once the arm is back at pre_pick,
                # out of the picture, straight after the touch
                raise _LookAgain()
            if ahead is None:
                self._wait_arm_clear(TOOL_ARM.get(self.pick_tool, 'left'))
                return self.detect_box(before_check=before_check)
            return self._detect_ahead(ahead, before_check)
        ref = (run or {}).get('ref')
        if not run or not run.get('plan') or ref is None:
            return full()
        if not ref['checked']:
            if ahead is not None:
                # one try: if the arm comes into the picture meanwhile, the check is made
                # at once when it is back at pre_pick, not waited for again (2026-11-18)
                changed, text, d1 = self._out_of_view(ahead, lambda: self._scene_changed(ref),
                                                      tries=1)
            else:
                self._wait_arm_clear(TOOL_ARM.get(self.pick_tool, 'left'))
                changed, text, d1 = self._scene_changed(ref)
            if changed is not False:
                self.say(f'PICK ALL: the scene changed ({text}) - looking again')
                run['plan'], run['ref'] = [], None
                return full()
            ref['depth'], ref['checked'] = d1, True
            self.say(f'PICK ALL: the scene is as it was ({text}) - the next box in the order')
        q = run['plan'].pop(0)
        check = before_check
        if ahead is not None:
            def check():
                # (as _detect_ahead: the reach check only once the box the arm held is
                # out of the planners -- they would carry it on the tool)
                if before_check is not None and not before_check():
                    return False
                while ahead['arm'] in self.node.held:
                    if ahead['cancel'].is_set() or self.halted() or ahead['done'].is_set():
                        raise _LookAgain()
                    time.sleep(0.05)
                return True
        try:
            self._use_plan_box(q, ref, ahead['start'] if ahead is not None else None, check)
        except _LookAgain:
            run['plan'].insert(0, q)                      # (not used: the next look has it)
            raise
        if q.get('box') is not None and q['box'] < len(ref['polys']):
            ref['picked_poly'] = ref['polys'][q['box']]   # what may change at the next look

    def _use_plan_box(self, q, ref, start_from, before_check):
        """The plan's box q as DETECT BOX would leave it: the target (world, from the
        picker's first look), the pick on the frame of that look, the reach check."""
        t = PickTarget()
        t.header.frame_id = BASE_FRAME
        t.header.stamp = self.node.get_clock().now().to_msg()
        t.position.x, t.position.y, t.position.z = (float(v) for v in q['xyz'])
        t.approach = str(q.get('approach') or 'front')
        for vec, key in ((t.face_normal, 'normal'), (t.face_long, 'long')):
            if q.get(key):
                vec.x, vec.y, vec.z = (float(v) for v in q[key])
        if q.get('face_mm'):
            t.face_mm = [float(v) for v in q['face_mm']]
        t.confidence = 1.0
        t.u, t.v = float(q['u']), float(q['v'])
        t.bbox = [0.0, 0.0, 0.0, 0.0]
        size = ref.get('size') or [0, 0]
        t.image_width, t.image_height = int(size[0]), int(size[1])
        if ref.get('box_mm'):
            t.box_mm = [float(v) for v in ref['box_mm']]     # one size in a grid
        self.frame = ref['frame']                          # the look it came from (unchanged)
        self.retry = None
        self.box = self.target = t
        self._box_from_plan = True
        self.prepare_target(t)
        self.target_pub.publish(t)
        self.view = 'captured'
        self.top_down = t.approach == PickTarget.APPROACH_TOP
        h, w = self.frame[0].shape[:2]
        check = self.select_point(t.u * w / float(t.image_width or w),
                                  t.v * h / float(t.image_height or h),
                                  world=np.array([t.position.x, t.position.y, t.position.z]))
        cell = f' (cell {q["cell"]})' if q.get('cell') else ''
        self.say(f'box: {t.approach}, from the first look{cell}, at x={t.position.x:+.3f} '
                 f'y={t.position.y:+.3f} z={t.position.z:+.3f}')
        self.model_pick = self.pick
        if check is None:
            return
        if before_check is not None and not before_check():
            return
        if start_from is not None:
            check['start_from'] = [float(v) for v in start_from]
        self.check_pick(check, in_job=True)
        ok = check.get('ok')
        self.say(f'{t.approach.upper()} pick of the next box - ' +
                 ('picking it' if ok else f'cannot pick it: {check.get("why") or "not reachable"}'),
                 not ok)

    def _verified_by_weight(self, contact, mine):
        """PICK ALL --pick-all-verify weight: (picked, outcome, message, None) from the
        cup's weighing, or None (ask the camera). A box from the plan is not the
        picker's target: never its camera check (no_check, decided by the contact)."""
        if contact is None:
            return None
        held = contact.get('held')
        if not self._camera_check_mode():
            if held is True:
                return True, 'success', 'the cup weighed the box', None
            # (2026-11-24) a weighing of "nothing" is never a miss by itself -- it read nothing
            # with the box on the cup and the pick was made again and again ("make sure to not
            # keep repeating the pick ... based on weight"): the camera decides
        if mine.get('from_plan') and self._camera_check_mode():
            # (the picker's check is of its own target, another box)
            return None, 'no_check', 'no camera check for a box from the plan', None
        return None

    def _spot_verdict(self, contact, ahead=None, longest=6.0):
        """The touch's camera check of the box's spot at pre_pick (touch.py, contact
        ['spot_left']) as a pick verdict -- waited for while the touch is still on its way
        back, at most `longest` s; None if it has none (it could not tell, or was off)."""
        t0 = time.monotonic()
        while contact is not None and 'spot_left' not in contact:
            done = ahead is not None and ahead['done'].is_set()
            if done or self.halted() or time.monotonic() - t0 > longest:
                break
            time.sleep(0.05)
        seen = (contact or {}).get('spot_left')
        if seen is True:
            return True, 'success', 'the box left its spot (camera, the arm back at pre_pick)', None
        if seen is False:
            return False, 'missed', 'the box is still in its spot (camera, at pre_pick)', None
        return None

    def _combine_checks(self, weight, cam):
        """The cup's weighing and the camera's check of the box's spot, as one verdict
        (picked, outcome, message, None). The weight wins when both speak; a camera
        that disagrees is said (a person should look)."""
        seen = cam is not None and cam[0] is not None
        if weight is None:
            return cam
        if not seen:
            return weight if cam is None else (weight[0], weight[1],
                                               f'{weight[2]}; camera: {cam[2]}', None)
        text = f'{weight[2]}; camera: {cam[2]}'
        if weight[0] is True and cam[0] is False:
            self.say(f'PICK ALL: the cup weighed a box but the camera still sees one in its spot '
                     f'- have a look ({cam[2]})', True)
            return True, 'success', text + ' - DISAGREE', None
        if weight[0] is False and cam[0] is True:
            # (2026-11-23) the weighing misses light (empty) boxes and FRONT-picked ones still
            # resting on the box below: the camera's "gone" counts -- a box that fell on the
            # way is found again by the next look
            return True, 'success', text + ' (the cup weighed nothing: a light box)', None
        return weight[0], weight[1], text, None

    def _camera_check_mode(self):
        return str(getattr(self.node.args, 'pick_all_verify', 'weight')) == 'camera'

    def _verified_by_depth(self, ref):
        """Is the picked box gone from its spot? One median of 3 depth frames against
        the last look's, inside its outline (shrunk 6 px): mostly farther by 3 cm or
        more / no reading -> gone (picked); mostly the same -> still there (missed);
        between -> cannot tell. (picked, outcome, message, None) as verify_pick."""
        d1, _last = self.node.averaged_depth(3)
        d0 = ref['depth'] if ref else None
        if d1 is None or d0 is None or d1.shape != d0.shape:
            return None, 'no_check', 'no depth frames for the pick check', None
        spot = self._polys_mask([ref['picked_poly']], d0.shape, ref['size'])
        spot = cv2.erode(spot.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & (d0 > 0.15)
        n = int(spot.sum())
        if n < 200:
            return None, 'no_check', f'too little of the box\'s spot to see ({n} px)', None
        gone = spot & ((d1 <= 0.15) | (d1 - d0 > 0.03))
        same = spot & (d1 > 0.15) & (np.abs(d1 - d0) <= 0.015)
        g, k = gone.sum() / float(n), same.sum() / float(n)
        text = f'{100 * g:.0f} % of its spot emptied, {100 * k:.0f} % unchanged (depth)'
        if g >= 0.6:
            return True, 'success', f'the box left its spot: {text}', None
        if k >= 0.6:
            return False, 'missed', f'the box is still in its spot: {text}', None
        return None, 'blocked', f'cannot tell: {text}', None

    def _look_ahead(self, ahead, mine, run, given_up, tried):
        """PICK ALL, while the arm takes its box away (a thread beside the touch):
        once the arm is on its way back and out of the camera's picture, the
        camera's check of this pick (ahead['verified']), this box skipped if it
        was not taken (ahead['fate']), then the next pickable box -- left in
        self.pick, checked from the pre_pick the arm comes back to
        (ahead['found']). Nothing if the touch ends first without that (refused
        before moving, an arm left out, STOP): pick_all then does it after the
        touch, as before."""
        try:
            self._wait_out_of_view(ahead)
            if not ahead['done'].is_set():
                self.say('PICK ALL: the arm is out of the picture - checking this pick and '
                         'finding the next box while it drops')
            contact = self.last_contact                  # this pick's (set at the press)
            holding = {True: 'held'}.get((contact or {}).get('held'), '')   # ("empty": never, 11-24)
            by_weight = self._verified_by_weight(contact, mine)
            if contact is None:
                # never touched: not taken -- no camera check for it (2026-11-17: 49 s
                # of "waiting for the arm" on a box never touched, 2026-11-16 17:39:55)
                verified = (False, 'no_contact', 'the arm never touched the box', None)
            elif self._camera_check_mode() or run.get('ref') is None:
                if by_weight is not None and (by_weight[0] is True or by_weight[1] == 'no_check'):
                    verified = by_weight
                else:
                    # a weighing of "nothing" is asked of the camera too (2026-11-23: empty
                    # boxes weigh under --held-min-g) -- the touch's own look at the box's spot
                    # at pre_pick first (made already: no wait); the picker's slower check only
                    # without it (11:57:02-11:58:05: a minute, "the arm came into the picture")
                    cam = self._spot_verdict(contact, ahead)
                    if cam is None:
                        cam = self._out_of_view(ahead, lambda: self.verify_pick(holding, wait=0.0))
                    verified = cam if by_weight is None or by_weight[0] is None else \
                        self._combine_checks(by_weight, cam)
            else:
                # (2026-11-18) the camera's pick check on every pick, with the cup's
                # weight: the box's spot in one depth frame, the arm out of the picture
                # (the picker's own check waited ~30 s with the hand in view). If the arm
                # comes into the picture meanwhile: made at once once it is back
                cam = self._out_of_view(ahead, lambda: self._verified_by_depth(run['ref']),
                                        tries=1)
                verified = self._combine_checks(by_weight, cam)
            ahead['verified'] = verified
            # as finish_pick will read it: never touched = not taken; no camera check:
            # the contact and the weight
            picked, outcome = verified[0], verified[1]
            gone = picked is True or outcome == 'dropped'     # (from its place, by the camera)
            if contact is None:
                picked, outcome = False, 'no_contact'
            elif outcome == 'no_check':
                # (the weighing alone does not undo a press that got to the box, 2026-11-24)
                felt = bool(contact.get('felt')) and 'STOPPED' not in contact.get('how', '')
                picked = felt
            fate = self._box_fate(mine, picked, outcome, contact is not None, run, given_up,
                                  tried, gone=gone,
                                  held=(contact or {}).get('held') is True)
            # (a failed skip is marked: _pick_all_one must not try it again)
            ahead['fate'] = self.SKIP_FAILED if fate is None else fate
            if fate is None:
                ahead['found'] = (False, 'the picker did not skip it', True)
                return
            if self._enough(run):
                # PICK N (2026-11-17): that was the last one asked for -- no look, no
                # reach check for a box that will not be picked
                ahead['found'] = (False, f'{run["picked"]} picked, as asked', False)
                return
            ahead['found'] = self._next_pickable(run, given_up, tried,
                                                 detect=lambda bc: self._detect_from_plan(ahead, bc),
                                                 can_wait=False)
        except _LookAgain:
            pass                                         # after the touch, as before
        except Exception as exc:                         # noqa: BLE001 - then after the touch
            self.say(f'PICK ALL: looking ahead failed ({exc}) - after the drop instead', True)

    def _wait_out_of_view(self, ahead):
        """Until the touch is on its way back and the arm (and the box it may hold)
        has been out of the camera's picture for 0.3 s -- the frames from then on
        are without it -- or the touch is over with the arm back. _LookAgain if
        the touch ends otherwise, or on STOP. (Out since: ahead['clear_since'],
        kept from one step to the next.)"""
        while True:
            if ahead['cancel'].is_set() or self.halted():
                raise _LookAgain()
            if ahead['returning'].is_set():
                if ahead['done'].is_set():
                    if self.last_touch is None:
                        return                           # back at pre_pick: out of it
                    raise _LookAgain()
                now = time.monotonic()
                if self.arm_in_view(ahead['arm'], ahead['box']) is False:
                    ahead['clear_since'] = ahead.get('clear_since') or now
                    if now - ahead['clear_since'] >= 0.3:
                        return
                else:
                    ahead['clear_since'] = None          # (in it, or cannot tell)
            elif ahead['done'].is_set():
                raise _LookAgain()                       # never on its way back
            time.sleep(0.05)

    def _watch_view(self, ahead):
        """A thread: sets ['spoiled'] if the arm comes into the picture (or it
        cannot tell) before ['stop'] -- or the touch is over, the arm back."""
        watch = {'stop': threading.Event(), 'spoiled': threading.Event()}

        def poll():
            while not watch['stop'].is_set() and not ahead['done'].is_set():
                if self.arm_in_view(ahead['arm'], ahead['box']) is not False:
                    if not ahead['done'].is_set():
                        watch['spoiled'].set()
                        ahead['clear_since'] = None      # (the 0.3 s out again first)
                    return
                watch['stop'].wait(0.05)
        threading.Thread(target=poll, daemon=True).start()
        return watch

    def _out_of_view(self, ahead, work, tries=3):
        """work() with the arm out of the picture all the while -- again if it came
        into it. Its answer; _LookAgain if it never stayed out."""
        for _ in range(tries):
            self._wait_out_of_view(ahead)
            watch = self._watch_view(ahead)
            try:
                out = work()
            finally:
                watch['stop'].set()
            if not watch['spoiled'].is_set():
                return out
            self.say('PICK ALL: the arm came into the picture meanwhile - ' +
                     ('again' if tries > 1 else 'looking as soon as it is back at pre_pick'))
        raise _LookAgain()

    def _wait_arm_clear(self, arm, longest=3.0):
        """Until the arm is out of the camera's picture (it should be, at pre_pick), at
        most `longest` s -- then on anyway, said."""
        t0 = time.monotonic()
        while self.arm_in_view(arm) is True:
            if self.halted() or time.monotonic() - t0 > longest:
                if not self.halted():
                    self.say(f'PICK ALL: the {arm} arm is still in the picture at pre_pick - '
                             f'looking anyway', True)
                return
            time.sleep(0.05)

    def _detect_ahead(self, ahead, also=None, tries=3):
        """DETECT BOX during the drop: the picker's look and the capture with the arm
        out of the picture all the while (else again); the reach check from the
        pre_pick the arm comes back to, once the box it held is out of the
        planners (they would carry it on the tool) -- and only if also() (a box
        known out of reach: none)."""
        for _ in range(tries):
            self._wait_out_of_view(ahead)
            watch = self._watch_view(ahead)

            def before_check():
                watch['stop'].set()
                if watch['spoiled'].is_set():
                    return False
                if also is not None and not also():
                    return False
                while ahead['arm'] in self.node.held:
                    if ahead['cancel'].is_set() or self.halted() or ahead['done'].is_set():
                        raise _LookAgain()           # (over with the box still on: PICK ALL stops)
                    time.sleep(0.05)
                return True
            try:
                self.detect_box(start_from=ahead['start'], before_check=before_check)
            finally:
                watch['stop'].set()
            if not watch['spoiled'].is_set():
                return
            self.say('PICK ALL: the arm came into the picture while the picker looked - '
                     'looking again', True)
        raise _LookAgain()

    def arm_in_view(self, arm, box_m=0.0):
        """Is any of this arm in the colour camera's picture -- its links as a chain
        of ARM_RADIUS_M spheres from link2 to the tool's tip, and a box of up to
        box_m on the cup (a sphere around where it can hang)? None if it cannot
        tell (no camera info or tf)."""
        node = self.node
        _c, _d, info = node.latest()
        if info is None or not info.width or not info.height:
            return None
        optical = info.header.frame_id or (self.frame[3] if self.frame is not None else None)
        t_wo = node.lookup(BASE_FRAME, optical) if optical else None
        frames = [node.lookup(BASE_FRAME, f'openarm_{arm}_{n}') for n in
                  ('link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'hand', 'hand_tcp')]
        if t_wo is None or any(f is None for f in frames):
            return None
        axis = frames[-1][:3, 2]
        tip = frames[-1][:3, 3] + axis * node.args.tip_offsets[arm]
        chain = [f[:3, 3] for f in frames] + [tip]
        centres = [a + (b - a) * s for a, b in zip(chain[:-1], chain[1:])
                   for s in np.linspace(0.0, 1.0, 5)]
        radii = [self.ARM_RADIUS_M] * len(centres)
        if box_m > 0:
            # the cup on one face, the box any way turned on it: within 0.75 of its
            # longest side from a point that far along the tool, and 2 cm of swing
            centres.append(tip + axis * (box_m / 2.0))
            radii.append(0.75 * box_m + 0.02)
        return bool(view_hits(centres, radii, t_wo, info, self.VIEW_MARGIN_PX).any())

    ZONE_MARGIN_M = 0.01          # the move ends this far inside the zone's edge
    MOVE_MIN_M = 0.01             # a move smaller than this is not asked for

    def base_correction_for(self, xyz, approach, why=None, centre=False):
        """The shortest wheel moves that bring a box it cannot pick from here into
        the zone where that pick works (--top-zone / --front-zone: from the reach
        checks in the logs, 2026-11-06 -- top picks succeeded 38-47 cm ahead, 2 cm
        right to 6 cm left; front ones most reliably 44-50 cm ahead, 6-20 cm left):
        just inside its nearest edge, not to its middle (the user: "a pickable
        area with minimum movement"). centre: to the zone's middle instead (in it
        already, and still out of reach). Across: left / right (the robot moving
        left brings the box to its right); ahead: forward / back. Only moves of
        MOVE_MIN_M or more. Shown -- the base is never driven from here."""
        args = self.node.args
        top = str(approach) == PickTarget.APPROACH_TOP
        zone = args.top_zone if top else args.front_zone
        if not top and len(xyz) > 2 and float(xyz[2]) >= float(getattr(args, 'high_row_z', 9.0)):
            zone = getattr(args, 'front_zone_high', zone)      # the top row (2026-11-20)
        near, far, right, left = zone
        x, y = float(xyz[0]), float(xyz[1])
        m = self.ZONE_MARGIN_M
        inside = near <= x <= far and right <= y <= left
        if centre:
            tx, ty = (near + far) / 2.0, (right + left) / 2.0
        elif inside:
            tx, ty = x, y                                # in the zone: no move
        else:
            tx = min(max(x, near + m), far - m)
            ty = min(max(y, right + m), left - m)
        moves = []
        dy, dx = y - ty, x - tx
        if abs(dy) >= self.MOVE_MIN_M:
            moves.append({'dir': 'left' if dy > 0 else 'right', 'm': round(abs(dy), 3)})
        if abs(dx) >= self.MOVE_MIN_M:
            moves.append({'dir': 'forward' if dx > 0 else 'back', 'm': round(abs(dx), 3)})
        return {'approach': 'top' if top else 'front', 'box': [round(float(v), 3) for v in xyz[:3]],
                'ahead_m': round(x, 3), 'side_m': round(y, 3), 'moves': moves,
                'inside': bool(inside), 'centre': bool(centre),
                'spot': {'near': near, 'far': far, 'right': right, 'left': left},
                'why': why, 'time': time.strftime('%H:%M:%S'), 'more': 0}

    @staticmethod
    def correction_text(c):
        """"move left 21 cm, forward 15 cm" / "in position (...)"."""
        if not c:
            return '-'
        if not c['moves']:
            return 'none - the box is in its zone already; it cannot be picked for another reason'
        return 'move ' + ', '.join(f'{m["dir"]} {100 * m["m"]:.0f} cm' for m in c['moves'])

    def _lidar_state(self):
        """The L2 LiDAR for the page: its bridge's last word (robot/lidar_bridge.py) and
        whether the last capture left the walls off."""
        st = getattr(self.node, 'lidar_status', None)
        if not st:
            return None
        d, t = st
        return {'ok': self.node.lidar_ok(), 'rate_hz': d.get('rate_hz'),
                'work_points': d.get('work_points'), 'why': d.get('why') or '',
                'lean_deg': d.get('lean_deg'), 'reach_points': d.get('reach_points'),
                'age_s': round(time.monotonic() - t, 1),
                'walls_off': bool(getattr(self.node, 'walls_off', False))}

    def _pick_all_state(self):
        """PICK ALL running, for the page: its counts, how long so far, each box's time
        -- and want, how many were asked for (None: all; 2026-11-17)."""
        run = self.picking_all
        if not run:
            return None
        return {'round': run['round'], 'picked': run['picked'], 'want': run.get('want'),
                'skipped': run['skipped'],
                'dropped': run.get('dropped', 0), 'pass': run.get('pass', 1),
                'elapsed_s': round(time.monotonic() - run['t0'], 1),
                'picks': list(run.get('picks', []))}

    def _box_size_m(self, target):
        """The longest side the box being picked may have, m: its measured face (and
        the known box), at least BOX_UNKNOWN_M -- the depth along the tool is
        not seen."""
        sides = []
        for name in ('face_mm', 'box_mm'):               # (numpy arrays in a real PickTarget:
            values = getattr(target, name, None)         # never `values or []`)
            if values is not None:
                sides += [float(v) for v in values if float(v) > 0]
        return min(0.30, max([self.BOX_UNKNOWN_M] + [v / 1000.0 for v in sides]))

    @staticmethod
    def _target_xyz(t):
        return np.array([t.position.x, t.position.y, t.position.z], float)

    def _skip_box(self, where, given_up, reason):
        """The picker's "skip" for its last box (it says when it has it): the
        next detection takes another. False if it did not answer."""
        self.say(f'PICK ALL: skipping this box ({reason}) - the next one', True)
        if getattr(self, '_box_from_plan', False):
            # a box from the plan (2026-11-18) is not the picker's last target: its
            # "skip" would skip another -- remembered here (given_up) only
            given_up.append(where)
            return True
        last = self.model_cmd('skip')
        if last is None or not last.get('ok'):
            self._say_cmd(last)
            return False
        given_up.append(where)
        return True

    def request_base_adjust(self, result, outcomes):
        """PICK ALL keeps the robot where it is: no base_adjust -- the box is
        skipped (pick_all) and the next one taken."""
        if self.picking_all is None:
            return super().request_base_adjust(result, outcomes)
        if outcomes != ['unreachable']:
            self.model_cmd_pub.publish(String(data='flag'))   # photos of it for a person
        return None

    def _pick_detected(self):
        """The pick of the detected box (self.pick), in a job."""
        _u, _v, point, arm, origin = self.pick
        scene = self.frame
        if self.halted():
            self.report('stopped')
            return
        if not self.ensure_pick_mode():
            self.report('stopped' if self.halted() else 'pick_failed: could not reach pre_pick')
            return
        self.retry = None
        self.activity = 'picking'
        self.report('picking')
        try:
            self.touch(arm, point, origin, scene)
            self.finish_pick(arm)
        finally:
            self.activity = None
            self.model_pick = None                       # picked: detect again for the next

    def try_again(self):
        """TRY AGAIN (MOVE after a pick that did not take its box). First a look:
        new frames against the ones the box was chosen from (the picker's
        check). Unchanged -> the same box, picked again at once. Changed
        (pushed, tipped, a neighbour knocked) -> DETECT BOX again, then that
        pick -- unless the picker now chooses a box elsewhere (> 5 cm), which
        is only shown, for MOVE."""
        failed = self.retry
        if failed is None or self.halted():
            self.report('stopped' if self.halted() else 'pick_failed: nothing to try again')
            return
        self.activity = 'checking'
        self.say(f'TRY AGAIN (last: {failed["outcome"]}): is the box as it was?')
        self.report('checking')
        asked = time.monotonic()
        picked, outcome, message, _verdict = self.verify_pick()
        shown = self._new_picture(asked)                 # its picture: what it compared
        if shown is not None:
            self.picker_shown, self.scene_shown = shown
            self.check_shown = True
            self.view = 'captured'
        if picked is True and failed['outcome'] in ('blocked', 'camera_moved', 'unknown'):
            self.retry = None                            # the last check could not tell: it was
            self.say(f'the box is gone from its place now ({message}) - it was picked')
            r = dict(self.pick_result or {}, picked=True, outcome='success', message=message)
            self.pick_result = r
            self.result_pub.publish(String(data=json.dumps(r, default=str)))
            self.report('pick_complete')
            return
        if picked is True:
            # gone, but the arm never held it (no contact, nothing on the cup):
            # knocked or dragged off its place -- find it again (2026-10-28: a box
            # the arm never touched read "PICK SUCCESS" and the retries stopped)
            outcome, message = 'moved', 'it is no longer where it was (knocked or dragged off)'
        if outcome == 'missed':
            # unchanged: the same point, planned again from where the arm is
            u, v, point, _arm, _origin = failed['pick']
            target = failed['target']
            self.say('the box is unchanged: picking it again')
            if target is not None:
                self.box = self.target = target
                self.prepare_target(target)
            self.top_down = bool(target is not None and target.approach == PickTarget.APPROACH_TOP)
            self.view = 'captured'
            check = self.select_point(u, v, world=np.asarray(point, float))
            if check is None:
                self.retry = None
                self.report(f'pick_failed: {self.status}')
                return
            self.model_pick = self.pick
            self.check_pick(check, in_job=True)
            if not check.get('ok'):
                why = check.get('why') or 'not reachable'
                self.say(f'cannot pick it now: {why}', True)
                self.retry = None
                adjust = self.unreachable_adjust(why) if check.get('not_here') else None
                self.report(f'pick_failed: {why}' + ('; base_adjust requested' if adjust else ''))
                return
            self._pick_detected()
            return
        why = message if outcome in ('', 'no_check') else f'{outcome}: {message}'
        self.say(f'the box changed ({why}) - detecting it again')
        self.detect_box()
        if self.pick is None or self.pick is not self.model_pick:
            self.retry = None
            self.report(f'no_target: {self.status}')     # nothing found: said why
            return
        if not (self.check or {}).get('ok'):
            self.retry = None
            self.report(f'pick_failed: {(self.check or {}).get("why") or "not reachable"}')
            return
        off = float(np.linalg.norm(np.asarray(self.pick[2]) - np.asarray(failed['xyz'])))
        if off > 0.05:
            self.retry = None
            self.say(f'the picker chose a box {100 * off:.0f} cm from the last one - press MOVE '
                     f'to pick it', True)
            self.report('pick_failed: the picker now chooses another box - press MOVE for it')
            return
        self.say(f'found it again ({1000 * off:.0f} mm from the last try): picking it')
        self._pick_detected()

    # -- the state, for the page -------------------------------------------------------

    def snapshot(self):
        check = self.check or {}
        plan = check.get('plan') or {}
        pick = None
        if self.pick is not None:
            _u, _v, p, arm, _o = self.pick
            pick = {'arm': arm, 'xyz': [round(float(v), 4) for v in p],
                    'uv': [round(float(_u), 1), round(float(_v), 1)],
                    'ok': check.get('ok'), 'why': check.get('why'),
                    'label': plan.get('label'), 'edge': bool(plan.get('edge'))}
        models = {}
        raw = armcal.load_model_raw()
        for arm in ('left', 'right'):
            r = raw.get(arm) or {}
            models[arm] = {'has': self.arm_models.has(arm), 'model': r.get('model'),
                           'status': getattr(self.arm_models, 'status', lambda a: None)(arm),
                           'rms_px': r.get('rms_px'), 'anchor_mm': r.get('anchor_mm'),
                           'anchors': len(armcal.load_anchors(arm))}
        t = self.target
        color, _d, _i = self.node.latest()
        return {
            'status': self.status, 'error': self.error, 'detail': self.detail,
            'busy': self.busy, 'arm_state': self.current_state(), 'mode': self.mode,
            'result': self.result, 'halted': self.node.halt.is_set(),
            'top_down': self.top_down, 'teach': self.teach, 'teaching': self.teaching,
            'anchor_mode': self.anchor_mode, 'calibrating': self.calibrating,
            'confirming': bool(getattr(self, 'confirming', False)),
            'calib_view': self.calib_view is not None,
            'calibration_ready': self.calibration is not None,
            'overlay': self.overlay is not None, 'view': self.view,
            'captured': self.frame is not None, 'show_markers': self.show_markers,
            'markers': self.seen, 'pieces_on': self.node.pieces_on,
            'tools': {a: {'on': bool(v['on']), 'length': round(float(v['length']), 4)}
                      for a, v in self.node.args.tools.items()},
            'pick': pick, 'last_touch': self.last_touch is not None,
            'target': ({'approach': t.approach, 'tool': t.tool, 'arm': t.arm,
                        'confidence': round(float(t.confidence), 2),
                        'xyz': [round(t.position.x, 4), round(t.position.y, 4),
                                round(t.position.z, 4)], 'boxes': int(t.num_boxes),
                        'face_mm': [round(float(v)) for v in t.face_mm],
                        'box_mm': [round(float(v)) for v in t.box_mm]}
                       if t is not None else None),
            'pick_tool': self.pick_tool, 'pick_result': self.pick_result,
            'vacuum': self.vacuum_on,
            'vacuum_listeners': self.vacuum_pub.get_subscription_count(),
            'bypass': self.bypass,
            'pick_all': self._pick_all_state(),
            'pick_all_report': self.pick_all_report,
            'base_correction': self.base_correction,
            'no_base_move': self.no_base_move,
            'base_wait': self.base_wait,
            'lidar': self._lidar_state(),
            'lift': self._lift_state(),
            'cumotion': self._cumotion_state(),
            'retry': self.retry['outcome'] if self.retry else None,
            # what the page draws over the picker's picture (box_model/scene); not
            # over the picker's own drawing (V), which has its own
            'scene': (self.scene_shown if self.view == 'captured' and self.picker_shown
                      is not None and self.calib_view is None
                      and not (self.picker_on and self.picker_view is not None) else None),
            'picker': self.picker_state(),
            'barcode': {'state': self.barcode.get('state'), 'ok': self.barcode.get('ok'),
                        'message': self.barcode.get('message'), 'time': self.barcode.get('time'),
                        'image': self.barcode_jpg[1] if self.barcode_jpg else None},
            'models': models, 'model_when': raw.get('when'),
            'depth_n': len(getattr(self, 'depth_samples', [])),
            'depth_cal': self._depth_cal_text(),
            'box_cal': ({k: (raw.get('left') or {}).get(k) for k in
                         ('box_tips', 'box_holdout_mm', 'box_holdout_p90_mm')}
                        if (raw.get('left') or {}).get('box_tips') else None),
            'autocal': self._autocal_state(),
            'camera': color is not None, 'click_only': self.click_only,
            'phase': self.step, 'dummy': self.dummy, 'ns': self.ns,
            'dummy_mm': [round(v, 1) for v in self.DUMMY_MM],
            'size_presets': self.size_presets, 'size_name': self.size_name,
            'held': {a: [round(1000 * v) for v in h['size']] for a, h in self.node.held.items()},
            'object_size': ([round(1000 * v) for v in self.node.object_size['hwd']]
                            if self.node.object_size else None),
            'object_source': (self.node.object_size or {}).get('source'),
            'log': list(self.log)[-40:],
        }

    def picker_state(self):
        """The picker window's panel, for the page: settings, tilt, tally, the
        target (camera coordinates, timings, close-up), the last check's numbers,
        the strip of the last picks, the camera's rate."""
        ps = self.picker_settings or {}
        det = getattr(self, 'last_detect_scene', None) or {}
        chk = getattr(self, 'last_check_scene', None) or {}
        t = det.get('target') or {}
        last = ps.get('last') or {}
        same = self.fails.get('xyz') is not None and self.pick is not None and float(np.linalg.norm(
            np.subtract(self.pick[2], self.fails['xyz']))) <= 0.05
        return {
            'settings': {k: ps.get(k) for k in ('frames', 'check_frames', 'score', 'order',
                                                'top_faces')},
            'tilt': ps.get('tilt') or det.get('tilt'),
            'depth_on': self.depth_on, 'picker_on': self.picker_on,
            'has_view': self.picker_view is not None,
            'tally': {**self.tally, 'skipped': ps.get('skipped') or 0, 'passed': ps.get('passed') or 0},
            'target': ({'cam': [t.get('x_m'), t.get('y_m'), t.get('z_m')], 'approach': t.get('approach'),
                        'size_mm': t.get('size_mm'), 'agreeing': t.get('agreeing'),
                        'frames': t.get('frames'), 'boxes': t.get('num_boxes'),
                        'took': det.get('took'), 'seconds': det.get('seconds')} if t else None),
            'close_up': int(self.close_up[1] * 1000) if self.close_up else None,
            'attempt': (len(self.fails['outcomes']) if same else 0) + 1,
            'tries': max(1, int(getattr(self.node.args, 'adjust_after', 2) or 1)),
            'check': ({'outcome': chk.get('outcome'), 'picked': chk.get('picked'),
                       'frames': chk.get('frames'), 'disturbed': len(chk.get('disturbed') or []),
                       **(chk.get('verdict') or {})} if chk else None),
            'history': [{k: h[k] for k in ('n', 'tone', 'outcome', 'time')} | {'img': h['jpg'] is not None}
                        for h in self.history],
            'last': {k: last.get(k) for k in ('text', 'ok', 'message', 'path', 'photos', 'time')}
            if last else None,
            'fps': self.camera_fps(),
        }

    # -- the picture -------------------------------------------------------------------

    def picture(self):
        """The frame the page shows, BGR."""
        if getattr(self, 'calib_live', False):
            # AUTO CALIBRATE: the camera live, every marker outlined -- what the
            # run sees at each posture -- and its last reading
            color, _d, _i = self.node.latest()
            img = decode_image(color).copy() if color is not None else \
                np.full((480, 640, 3), 24, np.uint8)
            if color is not None:
                self._draw_markers(img)
            last = getattr(self, 'calib_last', None)
            if last and time.monotonic() - last['when'] < 4.0:
                h = img.shape[0]
                cv2.rectangle(img, (0, h - 28), (300, h), (0, 0, 0), -1)
                cv2.putText(img, f'box read: {last["n"]} markers, {last["rms"]:.2f} px',
                            (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 220, 60), 1,
                            cv2.LINE_AA)
            return img
        if self.calib_view is not None:
            img, predicted, found, mask = self.calib_view
            img = img.copy()
            if mask is not None:
                img[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 120, 0])).astype(np.uint8)
            if predicted is not None and np.all(np.isfinite(predicted)):
                cv2.circle(img, (int(predicted[0]), int(predicted[1])), 9, (0, 255, 0), 2)
            if found is not None:
                cv2.drawMarker(img, (int(found[0]), int(found[1])), (0, 0, 255),
                               cv2.MARKER_CROSS, 18, 2)
            return img
        if self.view == 'captured' and self.picker_shown is not None:
            # the box picker's answer: clean (the page draws the boxes), or its own
            # drawing (V), or the depth picture of that moment (D)
            if self.picker_on and self.picker_view is not None:
                img = self.picker_view[0].copy()
            elif self.depth_on and self.frame is not None:
                img = depth_picture(self.frame[1])
            else:
                img = self.picker_shown.copy()
            if self.frame is not None and img.shape[:2] != self.frame[0].shape[:2]:
                img = cv2.resize(img, (self.frame[0].shape[1], self.frame[0].shape[0]))
            if not self.check_shown and not self.picker_on:
                self._draw_tip_seen(img)
            return img
        if self.view == 'captured' and self.frame is not None:
            img = depth_picture(self.frame[1]) if self.depth_on else self.frame[0].copy()
            h, w = img.shape[:2]
            if self.unreachable is not None and self.unreachable.shape == (h, w):
                bad = self.unreachable
                img[bad] = (0.6 * img[bad] + 0.4 * np.array([40, 40, 200])).astype(np.uint8)
            t = self.box
            if t is not None and any(t.bbox):         # (the box picker gives a face, no box)
                x1, y1, x2, y2 = (int(round(c)) for c in t.bbox)
                cv2.rectangle(img, (x1, y1), (x2, y2), (80, 200, 80), 2)
            if self.pick:
                u, v = int(self.pick[0]), int(self.pick[1])
                ok = (self.check or {}).get('ok')
                colour = (90, 200, 60) if ok else (60, 60, 230) if ok is False \
                    else (0, 190, 255)
                cv2.circle(img, (u, v), 12, colour, 2, cv2.LINE_AA)
                cv2.drawMarker(img, (u, v), colour, cv2.MARKER_CROSS, 30, 1, cv2.LINE_AA)
            if self.overlay is not None:
                pts, agree = self.overlay
                ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
                p = pts[ok].astype(int)
                img[p[:, 1], p[:, 0]] = np.where(agree[ok][:, None], [0, 255, 0], [0, 0, 255])
        else:
            color, depth, _i = self.node.latest()
            if self.depth_on and depth is not None:
                img = depth_picture(decode_image(depth))
            else:
                img = decode_image(color).copy() if color is not None else \
                    np.full((480, 640, 3), 24, np.uint8)
                if color is not None and self.show_markers:
                    self._draw_markers(img)
        self._draw_tip_seen(img)
        h, w = img.shape[:2]
        cv2.line(img, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)
        return img

    def _draw_tip_seen(self, img):
        """The camera's last view of a tip, for 20 s: the tool's end region
        (cyan), the tip it measured (green ring), the arm model's (orange +)."""
        r = getattr(self, 'tip_seen', None)
        if not r or time.monotonic() - r.get('when', 0) > 20.0:
            return
        h, w = img.shape[:2]
        if r.get('end_px') is not None:
            px = np.asarray(r['end_px'])
            ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            img[px[ok, 1], px[ok, 0]] = (255, 220, 0)
        if r.get('pred_px'):
            cv2.drawMarker(img, tuple(int(v) for v in r['pred_px']), (0, 140, 255),
                           cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        if r.get('ok') and r.get('tip_px'):
            cv2.circle(img, tuple(int(v) for v in r['tip_px']), 7, (90, 220, 60), 2, cv2.LINE_AA)

    def _draw_markers(self, img):
        """calibrate.py's live view: every marker outlined with its id and name
        (green: big enough to read well, orange: small)."""
        now = time.monotonic()
        if now - self._found_at > MARKER_EVERY:
            corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                                      cb.dictionary(), parameters=self.aruco)
            self._found = (corners, ids)
            self._found_at = now
            self.seen = sorted(int(i) for i in ids.ravel()) if ids is not None else []
        corners, ids = self._found
        for c, i in zip(corners or [], ids.ravel() if ids is not None else []):
            c = c.reshape(4, 2)
            size = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
            colour = (90, 200, 60) if size >= 20 else (0, 170, 255)
            cv2.polylines(img, [np.round(c).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
            label = f'{int(i)} {bd.name_of(int(i)) or cb.name_of(int(i))}'.strip()
            x, y = int(c[:, 0].min()), max(14, int(c[:, 1].min()) - 6)
            cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1,
                        cv2.LINE_AA)


DEPTH_RANGE = (0.30, 0.65)    # m, warm (near) to cool (far): the picker window's depth picture


def depth_picture(depth_m):
    """Depth (metres) as a picture, as the picker's window draws it
    (loop_screen.depth_view): red near, blue far, black where there is none."""
    near, far = DEPTH_RANGE
    depth_m = np.nan_to_num(np.asarray(depth_m, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    t = np.clip((far - depth_m) / (far - near), 0, 1)
    out = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[depth_m <= 0] = 0
    return out


# -- the web server ----------------------------------------------------------------------

def make_app(stack):
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title='OpenArm')
    app.mount('/static', StaticFiles(directory=WEB_DIR), name='static')

    @app.middleware('http')
    async def fresh(request, call_next):
        # the browser checks every file each load (an old cached app.js kept
        # the DUMMY SIZE toggle disabled while an arm was busy, 2026-10-21)
        response = await call_next(request)
        if request.url.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-cache'
        return response

    @app.get('/')
    def index():
        # the files' times as a version on their links: a changed file is a new URL
        html = open(os.path.join(WEB_DIR, 'index.html')).read()
        for name in ('style.css', 'app.js'):
            stamp = int(os.path.getmtime(os.path.join(WEB_DIR, name)))
            html = html.replace(f'/static/{name}"', f'/static/{name}?v={stamp}"')
        return HTMLResponse(html, headers={'Cache-Control': 'no-store'})

    @app.get('/stream.mjpg')
    async def stream():
        async def frames():
            loop = asyncio.get_running_loop()
            try:
                while True:
                    t0 = time.monotonic()
                    jpg = await loop.run_in_executor(None, lambda: cv2.imencode(
                        '.jpg', stack.picture(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                           + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                    await asyncio.sleep(max(0.0, 1.0 / FPS - (time.monotonic() - t0)))
            except asyncio.CancelledError:               # the page closed, or Ctrl-C
                return
        return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame',
                                 headers={'Cache-Control': 'no-store'})

    @app.get('/sheets/{name}')
    def sheets(name: str):
        """The printable calibration sheets, made fresh (print at 100 %)."""
        from fastapi.responses import FileResponse, PlainTextResponse
        made = {'calib_box_sheets.pdf': cb.write_box_sheets,
                'charuco_board.pdf': cb.write_board_sheet}
        if name not in made:
            return PlainTextResponse('no such sheet', status_code=404)
        return FileResponse(made[name](), media_type='application/pdf', filename=name)

    @app.get('/snapshot.jpg')
    def snapshot():
        from fastapi.responses import Response
        jpg = cv2.imencode('.jpg', stack.picture(), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        return Response(jpg.tobytes(), media_type='image/jpeg',
                        headers={'Cache-Control': 'no-store'})

    @app.get('/picker/close_up.jpg')
    def close_up():
        """The target box, cut out, its pick face boxed in red."""
        from fastapi.responses import Response
        if stack.close_up is None:
            return Response(status_code=404)
        return Response(stack.close_up[0], media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    @app.get('/barcode.jpg')
    def barcode_jpg():
        """The last barcode photo (/barcode, 1280 x 800), as JPEG."""
        from fastapi.responses import Response
        if stack.barcode_jpg is None:
            return Response(status_code=404)
        return Response(stack.barcode_jpg[0], media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    @app.get('/picker/history/{n}.jpg')
    def history(n: int):
        """A past pick's close-up, for the strip of the last picks."""
        from fastapi.responses import Response
        jpg = stack.history_jpg(n)
        if jpg is None:
            return Response(status_code=404)
        return Response(jpg, media_type='image/jpeg', headers={'Cache-Control': 'max-age=3600'})

    @app.get('/api/events')
    async def events(request: Request):
        async def push():
            try:
                while not await request.is_disconnected():
                    yield f'data: {json.dumps(stack.snapshot(), default=str)}\n\n'
                    await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                return
        return StreamingResponse(push(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-store'})

    @app.get('/api/state')
    def state():
        return JSONResponse(stack.snapshot())

    @app.post('/api/click')
    async def click(request: Request):
        body = await request.json()
        x, y = float(body.get('x', -1)), float(body.get('y', -1))
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return JSONResponse({'ok': False, 'message': 'outside the picture'})
        ok, message = stack.click(x, y, body.get('approach'), body.get('arm'))
        return JSONResponse({'ok': ok, 'message': message})

    @app.post('/api/action')
    async def action(request: Request):
        body = await request.json()
        try:
            ok, message = stack.action(str(body.get('name', '')), body)
        except Exception as exc:                     # noqa: BLE001 - shown on the page
            ok, message = False, str(exc)
        return JSONResponse({'ok': ok, 'message': message})

    return app


def make_parser():
    parser = pick_stack.make_parser()
    parser.description = __doc__.split('\n')[0]
    parser.add_argument('--host', default='0.0.0.0',
                        help='where the page listens (127.0.0.1: only on this machine)')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--top-zone', type=float, nargs=4, default=[0.38, 0.47, -0.02, 0.06],
                        metavar=('NEAR', 'FAR', 'RIGHT', 'LEFT'),
                        help='where a TOP pick works, robot frame m: NEAR..FAR straight ahead (x), '
                             'RIGHT..LEFT across (y, + left). A box it cannot pick: the base '
                             'correction is the shortest move into it. Default from the reach checks '
                             'in the logs (2026-11-06): 29 top picks reachable here, none at 30-37 cm')
    parser.add_argument('--front-zone', type=float, nargs=4, default=[0.44, 0.50, 0.06, 0.20],
                        metavar=('NEAR', 'FAR', 'RIGHT', 'LEFT'),
                        help='the same for a FRONT pick (the band where front picks were reachable '
                             'and not at the edge of reach)')
    parser.add_argument('--front-zone-high', type=float, nargs=4, default=[0.55, 0.60, 0.05, 0.30],
                        metavar=('NEAR', 'FAR', 'RIGHT', 'LEFT'),
                        help='--front-zone for a box at --high-row-z or higher (the top row): '
                             'there the left arm comes in square to the face (with room for its '
                             'correction) only with the box 55-60 cm ahead -- 44-50 cm gave '
                             '20-23 deg, the cup slid off the centre (URDF reach map, 2026-11-20)')
    parser.add_argument('--high-row-z', type=float, default=0.65,
                        help='a FRONT box this high (world z, m) or higher uses --front-zone-high')
    parser.add_argument('--pick-all-plan', choices=('on', 'off'), default='on',
                        help='PICK ALL (2026-11-18): the boxes after the first, in the picker\'s order, '
                             'are taken from its first look while the scene stays as it was (one depth '
                             'frame compared, only the picked box changed); any other change: it '
                             'looks again. off: a full DETECT BOX before every box, as before')
    parser.add_argument('--pick-all-verify', choices=('weight', 'camera'), default='weight',
                        help='PICK ALL: weight -- a box the cup weighed is picked, one it weighed '
                             'empty is not, with no camera check (the picker\'s check could not decide '
                             'while the hand was in its view: ~30 s a box); camera: its check, as before '
                             '(also used when the cup could not weigh)')
    parser.add_argument('--plan-change-mm', type=float, default=15.0,
                        help='PICK ALL plan: a pixel has changed when its depth moved this much')
    parser.add_argument('--plan-change-px', type=int, default=600,
                        help='PICK ALL plan: the scene has changed when a patch of changed pixels '
                             '(outside the picked box) is this big, or 2 %% of the stack')
    parser.add_argument('--click', action='store_true',
                        help='click-only, like click_to_move: no box model, no DETECT BOX '
                             'or AUTO PICK (ready_to_pick on arm_action is refused)')
    parser.set_defaults(gui='off')
    return parser


def main():
    args = make_parser().parse_args(remove_ros_args(sys.argv)[1:])
    ctm_app.finish_args(args)
    rclpy.init(args=sys.argv)
    node = ClickToMove(args)
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    stack = WebStack(node)
    deadline = time.monotonic() + 10.0
    while node.arm_positions('left') is None and time.monotonic() < deadline:
        time.sleep(0.2)
    stack.publish_state()
    import uvicorn
    node.get_logger().info(f'web GUI on http://{args.host}:{args.port} '
                           f'(arm_state: {stack.snapshot()["arm_state"]})')
    try:
        uvicorn.run(make_app(stack), host=args.host, port=args.port, log_level='warning',
                    lifespan='off')
    except KeyboardInterrupt:
        pass
    finally:
        try:
            executor.shutdown()
            node.destroy_node()
        except BaseException:                        # noqa: BLE001 - a second Ctrl-C
            pass
        rclpy.try_shutdown()
        os._exit(0)


if __name__ == '__main__':
    main()
