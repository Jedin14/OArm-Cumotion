"""A touch: the reach check after a click, the plan of the whole touch,
and the sequence itself (approach, correct out at the approach point, one straight
line in with guarded contact, hold, back out, retrace home); plus TEACH."""

import contextlib
import copy
import math
import time

import cv2
import numpy as np

import robot_camera_calibration as rcc
from ctm.kinematics import directions
from ctm.common import (ARM_REACH, BASE_FRAME, TOOL_ARM, NUDGE, arm_joints, decode_image,
                        matrix_from_quat, project,
                        quat_from_matrix,
                        tool_frame_along)
from ctm import armcal
from ctm import box_match
from ctm import reach_fast
from ctm import tip_learn
from ctm import tip_vision
from ctm.corrections import learned_correction, save_correction

# The camera's "other" sideways direction (roughly towards it) comes from the depth
# readings on the tool; with only a few the replays of 10-27/28 read +54 mm (14-17 px)
# where the colour outline across agreed with itself to 1 mm. Fewer than this: that
# direction is not measured (left as the encoders have it, and not learned).
OTHER_MIN_PX = 150


def held_id(arm):
    """The held box's planning-scene id (as ctm/robot.py names it)."""
    return f'held_{arm}'

try:                                 # per arm since 2026-11-17 (the left 5 cm bracket)
    from ctm.common import arm_reach
except ImportError:                  # (an older common.py: one reach for both)
    def arm_reach(_arm):
        return ARM_REACH

# The last NEAR m onto the surface is the only part where the gripper (its
# fingers, this arm only) may touch the octomap; everything before it is
# checked for every link.
NEAR = 0.03
REWEIGH = 0.01    # (unused since 2026-11-24: the back-off goes straight to NEAR, no dip)
# A press that stopped this far before the measured surface did not reach the
# box: its weighing is not believed and it presses again. The weighing read
# 46-119 g "on the cup" with the cup 2.5 cm above the box -- each pick then
# MISSED by the camera (2026-10-29/30).
PRESS_SHORT_M = 0.015
# A press that ran to the end of its line without contact and ended this far
# above the surface did not reach it either: pressed again, further
ENDED_SHORT_M = 0.005
CLOSE_FREE = 0.15  # (0.3 until 2026-11-13: the other boxes count as obstacles for the
                   # tool too, all but the very end)
                   # an approach point nearer than NEAR: the last share of the flight there
                  # may have the tool near the box (the rest is checked with it counted)
# The re-aim and the corrections happen this far short of the surface; from
# there in it is one straight line (the user asked for 5 cm, 2026-10-13).
CORRECT_AT = 0.05
# The most the tip may still be off the target there before going in, m
# (--max-miss). 5 mm stopped good front touches 7 mm off, where the guarded
# contact finds the face anyway (2026-10-26); the case it guards against was
# 26 mm beside a box (2026-10-14).
MAX_LEFT = 0.010
# TOP DOWN (2026-11-26): the wrist's turn down must end on the arm posture the reach
# check verified -- every joint within this, rad. The level pose up there was the IK
# answer seeded with that posture; at the edge of reach MoveIt gave ANOTHER posture
# (12:07 and 12:13: j1-j3 ~3 rad off, j3 at its limit), the turn ended in it, the line
# in did not solve from there (12:07) and the checks, still against the verified
# joints, read "a joint is 3020 mrad off its command" and gave up (12:13).
TURN_SAME = 0.15


def _posture_off(q, ref):
    """The largest joint difference between q and ref, rad (inf if either is missing)."""
    if q is None or ref is None or len(q) != len(ref):
        return float('inf')
    return max(abs(float(a) - float(b)) for a, b in zip(q, ref))


# A checked plan whose start is this far from where the arm is (rad, any joint)
# is flown from where the arm is: a short joint move onto its start first
# (node.lead_in, not collision checked: at most ~3 cm at the tool, from pre_pick
# where nothing is near). Nearer: flown as it is; further: checked again from here.
LEAD_IN_FROM = 0.02
LEAD_IN_MAX = 0.06   # (2026-11-17: the most led in UNCHECKED; up to --lead-in-max with the
                     # lead-in collision-checked -- _checked_already, execute(lead=True))
# 2026-11-17: the precise arrival (--correct-mode settle, FRONT picks). The
# encoder-based corrections (correct_to) measured pure servo error -- the
# encoder fingertip against the command -- and added it to the command for good;
# the driver's integral pulls the joints onto the command anyway, so the offset
# that "fixed" a transient error became an overshoot of the same size later:
# "correction made it worse" in 3 of 5 runs, offsets piling up to ~40 mm, 8-13 s
# a pick (2026-11-16, 17:21-17:40). Now the arm is let settle onto its command
# and measured, and only the camera (externally measured) moves the command.
SETTLE_MIN_WAIT = 0.5      # s: (no guard by itself -- settle's "stopped" exit needs 0.5 s of
                           # history anyway; SETTLE_STOPPED_BELOW is what keeps a joint held
                           # by friction from counting as stopped, 2026-11-17 review)
SETTLE_STOPPED_BELOW = 0.005  # rad: a joint further off than this is not "stopped", only stuck
RETURN_NEAR = 0.15         # rad: a pick that started this near pre_pick comes back to pre_pick
SAME_POSE = 0.001          # rad: the arm was last sent to this pose (no move needed)
LEG_GOAL_SAME = 0.01       # rad: a leg ending this near its goal (the planners' goal
                           # tolerance) counts as sent to the goal itself (last_goal)
STORED_START_TOL = 0.05    # rad: a stored segment flown as it is (MoveIt's start tolerance)


def _opt(args, name, default):
    """An option, `default` when the parser that made args does not have it."""
    value = getattr(args, name, default)
    return default if value is None else value


def _on(args, name, default=True):
    """An on/off option: a bool, or 'on' / 'off' (a CLI choice -- 'off' is a true
    string, so a plain getattr would read it as on)."""
    value = getattr(args, name, default)
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ('off', 'false', 'no', '0', '')
    return bool(value)



def cm(x):
    """m as cm for the messages: 0.025 -> "2.5", 0.1 -> "10"."""
    return f'{100 * x:.1f}'.rstrip('0').rstrip('.')

class TouchMixin:
    """Part of click_to_move.App; uses self.node, self.frame, self.say..."""

    def reach_map(self):
        """Pixels of the captured frame whose surface is beyond the reach of
        the arm that would go there (left half: left arm), as (H, W) bool.
        Only a hint drawn on the image; the check after a click is the real one."""
        node, args = self.node, self.node.args
        bgr, depth, info, optical = self.frame
        t_wo = node.lookup(BASE_FRAME, optical)
        shoulders = {a: node.lookup(BASE_FRAME, f'openarm_{a}_link1') for a in ('left', 'right')}
        if t_wo is None or any(m is None for m in shoulders.values()):
            return None
        h, w = depth.shape
        vs, us = np.mgrid[0:h:4, 0:w:4]
        sx, sy = info.width / float(w), info.height / float(h)
        px = np.column_stack([us.ravel() * sx, vs.ravel() * sy]).reshape(-1, 1, 2)
        k, d = rcc.intrinsics(info)
        xy = cv2.undistortPoints(px.astype(np.float64), k, d).reshape(-1, 2)
        z = depth[vs, us].ravel().astype(np.float64)
        world = np.column_stack([xy * z[:, None], z]) @ t_wo[:3, :3].T + t_wo[:3, 3]
        left = (us.ravel() * sx < info.width / 2.0) if args.arm == 'auto' else \
            np.full(len(z), args.arm == 'left')
        shoulder = np.where(left[:, None], shoulders['left'][:3, 3], shoulders['right'][:3, 3])
        tip = np.where(left, args.tip_offsets['left'], args.tip_offsets['right'])
        reach = np.where(left, arm_reach('left'), arm_reach('right'))
        beyond = np.linalg.norm(world - shoulder, axis=1) - tip - reach
        bad = ((z > 0.1) & (beyond > 0)).reshape(vs.shape).astype(np.uint8)
        return cv2.resize(bad, (bgr.shape[1], bgr.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    def aim_for(self, arm, point):
        """(aim, learned, taught): where to send the fingertip -- the TEACH
        corrections for this arm, point and mode, taught on the current arm
        model."""
        learned, _used, taught = learned_correction(arm, point, self.mode_name(),
                                                    self.arm_models.tag(arm))
        aim = point + learned
        # (the camera's view of this pick, for _camera_sees_tip: the way in not known yet)
        self._view = (np.asarray(point, float), None)
        # what the camera has seen the tip do at picks near here (ctm/tip_learn.py)
        cam = self._cam_learned(arm, point)
        if cam is not None:
            aim = aim + cam['correction']
        if self.top_down:
            # TOP DOWN went in too deep along x, straight ahead (2026-11-06: the user
            # asked for it 1.5 cm back): --top-x-offset, world x. (TEACH saves its
            # nudge on top of `learned`, so a taught spot stays right with it.)
            aim = aim + np.array([float(getattr(self.node.args, 'top_x_offset', 0.0)), 0.0, 0.0])
        return aim, learned, taught

    def mode_name(self):
        return 'top-down' if self.top_down else 'level'

    def _seal_push(self, arm, tcp_now, way, quat):
        """Once the press has felt the box: on along the tool --seal-push more, slowly, so the
        soft cup squashes enough to seal (2026-11-24). The press stops at the first touch, and
        the cup then often held nothing: the second press "5 mm deeper" got the box (14:49:56 ->
        14:50:10, 223 g) -- but that press came from the weighing, which also pressed again on
        boxes already held. Now one press goes to the depth. m pushed, or 0."""
        node, args = self.node, self.node.args
        seal = float(_opt(args, 'seal_push', 0.011))
        if seal <= 0:
            return 0.0
        way = np.asarray(way, float) / np.linalg.norm(way)
        target = np.asarray(tcp_now[:3, 3], float) + way * seal
        free = self._press_hand_free(quat, way, arm)
        with (node.press_touching(arm) if free else contextlib.nullcontext()):
            moved = node.line_move(arm, target, quat, f'{arm} seal', speed=0.01)
        if moved is None:
            self.say(f'{arm} arm: could not push the cup {1000 * seal:.0f} mm more to seal - holding '
                     f'where it touched')
            return 0.0
        node.settle(arm, moved, timeout=0.3)
        return seal

    def _past_contact(self):
        """How far past the measured surface the press may go, m: --past-contact, TOP DOWN
        --top-past-contact (2026-11-24, the user: "make sure to go lower to the point it is
        supposed to pick from else it won't touch": 5 of 6 top-down presses went the whole
        2 cm past the box top without feeling it). It stops as soon as it feels the box."""
        args = self.node.args
        if self.top_down:
            return float(getattr(args, 'top_past_contact', None) or args.past_contact)
        return float(args.past_contact)

    def _past_list(self):
        """The press depths past the surface to try, deepest first (then 2 cm, 1 cm, 3 mm)."""
        past = self._past_contact()
        return list(dict.fromkeys((past, min(past, 0.02), min(past, 0.01), min(past, 0.003))))

    # -- camera-learned tip corrections (ctm/tip_learn.py, 2026-11-24) ------------------

    def _learn_on(self):
        return str(getattr(self.node.args, 'tip_learn', 'off')) != 'off' and self._camera_sees_tip()

    def _camera_sees_tip(self):
        """Can the camera's tip check be used for this pick? Not TOP DOWN (unless
        --tip-vision-top on): from the camera the tool hangs in front of the stack, and the
        check found "the tool" in the boxes' print behind it (2026-11-24 14:16:15, the real cup
        well above) -- its across readings were noise and moved the cup sideways.
        Nor a pick the camera sees the tool nearly end-on (its line of sight within
        --tip-vision-min-angle, 30 deg, of the tool's axis): 2026-11-24 19:19-19:29, after the
        auto calibration, the front picks at the stack were seen 7-24 deg off the tool's axis --
        the cup hidden behind the hand, "the tip" read off the top of the hand and bracket, 5-15
        mm high -- and the check moved the cup down onto "the line": 13-27 mm below the box's
        centre (the user: "2 cm lower than the centre"), where the arm model had it right."""
        if self.top_down:
            return str(getattr(self.node.args, 'tip_vision_top', 'off')) == 'on'
        side = self._view_side_on_deg()
        return side is None or side >= float(getattr(self.node.args, 'tip_vision_min_angle', 30.0))

    def _view_side_on_deg(self):
        """Degrees between the camera's line of sight to this pick's point and the tool's
        axis (the way in; before it is known, into the face the picker measured), or None
        when one of them is not known."""
        point, way = getattr(self, '_view', None) or (None, None)
        if point is None:
            return None
        node = self.node
        if way is None:
            normal = getattr(node, 'pick_normal', None)
            if normal is None:
                return None
            way = -np.asarray(normal, float)
        way = np.asarray(way, float)
        cam = self._camera_origin()
        if cam is None or float(np.linalg.norm(way)) < 1e-9:
            return None
        ray = np.asarray(point, float) - cam
        if float(np.linalg.norm(ray)) < 1e-6:
            return None
        c = abs(float(ray @ way)) / (float(np.linalg.norm(ray)) * float(np.linalg.norm(way)))
        return math.degrees(math.acos(min(1.0, c)))

    def _camera_origin(self):
        """Where the colour camera is (world), or None."""
        node = self.node
        frame = 'camera_color_optical_frame'
        try:
            _color, _depth, info = node.latest()     # (a fake without it: the default)
            if info is not None and info.header.frame_id:
                frame = info.header.frame_id
        except Exception:                            # noqa: BLE001 - the default frame then
            pass
        look = getattr(node, 'lookup', None)
        t = look(BASE_FRAME, frame) if look is not None else None
        return None if t is None else np.asarray(t[:3, 3], float)

    @staticmethod
    def _measured_part(seen, vec):
        """`vec` (sideways, m) along the directions the camera really measured only: across,
        and the other one when the depth carried it. Along a direction it did not measure the
        'seen' tip is just the encoders' -- moving on it undid the deliberate aim (the learned
        and taught corrections), 16 mm at 14:16:16 on 2026-11-24."""
        vec = np.asarray(vec, float)
        dirs = [np.asarray(seen['across'], float)]
        if seen.get('other_from') == 'depth':
            dirs.append(np.asarray(seen['other'], float))
        out = np.zeros(3)
        for u in dirs:
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            out += float(u @ vec) * u
        return out

    def _cam_learned(self, arm, point):
        """The camera-learned correction for this arm and mode at `point` (a
        tip_learn.predict() dict, also kept in self.cam_pred[arm] with the point),
        or None when --tip-learn is off or it cannot be read."""
        if not hasattr(self, 'cam_pred'):
            self.cam_pred = {}
        self.cam_pred[arm] = None
        if not self._learn_on():
            return None
        try:
            pred = tip_learn.predict(arm, self.mode_name(), point,
                                     tip_learn.fingerprint(arm, self.arm_models.tag(arm)))
        except Exception as exc:                     # noqa: BLE001 - never stop a pick for it
            self.node.get_logger().warn(f'tip_learn: {exc}')
            return None
        self.cam_pred[arm] = dict(pred, point=np.asarray(point, float))
        return pred

    def _cam_skip(self, arm, point):
        """True: the camera is not needed at this pick -- the spot is learned (the
        samples near it agree), and it is not this spot's turn for a re-check."""
        pred = (getattr(self, 'cam_pred', None) or {}).get(arm)
        if not self._learn_on() or not pred:
            return False
        if not hasattr(self, 'tip_rechecks'):
            self.tip_rechecks = tip_learn.Rechecks(
                int(getattr(self.node.args, 'tip_learn_recheck', tip_learn.RECHECK_EVERY)))
        if not pred['learned']:
            self.tip_rechecks.reset(arm, self.mode_name(), point)
            return False
        return not self.tip_rechecks.due(arm, self.mode_name(), point)

    def _trusted_seen(self, seen):
        """A measure_tip_now() result with the "other" direction taken back to the
        encoders' value when too few depth readings carried it (OTHER_MIN_PX)."""
        if not seen or not seen.get('ok') or seen.get('other_from') != 'depth':
            return seen
        if int(seen.get('n_depth') or 0) >= OTHER_MIN_PX:
            return seen
        seen = dict(seen)
        seen['tip'] = np.asarray(seen['tip'], float) - np.asarray(seen['other'], float) * float(
            seen.get('other_off') or 0.0)
        seen['other_off'] = 0.0
        seen['other_from'] = f'model ({int(seen.get("n_depth") or 0)} depth px)'
        return seen

    def _fresh_tip_bg(self, arm, point):
        """self.tip_bg: the view now (colour + depth), taken with the arm away from the
        box (its tip > 15 cm from the point), for this pick's tip checks. None otherwise
        (then the frame the click came from, as before)."""
        node = self.node
        try:
            tip = node.fingertip(arm)
            if tip is None or float(np.linalg.norm(np.asarray(tip) - np.asarray(point, float))) < 0.15:
                return
            color, _d, _info = node.latest()
            if color is None:
                return
            spot = getattr(self, '_spot_depth', None)
            if spot is not None and time.monotonic() - spot[1] < 5.0:
                depth = spot[0]
            else:
                depth, _last = node.averaged_depth(3)
            self.tip_bg = {'arm': arm, 'color': decode_image(color), 'depth': depth,
                           'when': time.monotonic()}
        except Exception as exc:                     # noqa: BLE001 - the old background then
            node.get_logger().warn(f'tip check background: {exc}')

    def _learn_sample(self, arm, seen, way, label):
        """Remember one look (ctm/tip_learn.py): where the camera saw the tip minus
        where the encoders put it, along the directions it really measured."""
        if not self._learn_on() or not seen or not seen.get('ok') or seen.get('pred') is None:
            return
        way = np.asarray(way, float) / np.linalg.norm(way)
        error = np.asarray(seen['tip'], float) - np.asarray(seen['pred'], float)
        lateral = error - (error @ way) * way
        if float(np.linalg.norm(lateral)) > float(getattr(self.node.args, 'tip_vision_max', 0.03)):
            return                                   # a misreading (or the arm model is far off)
        dirs = [seen['across']] + ([seen['other']] if seen.get('other_from') == 'depth' else [])
        pred = (getattr(self, 'cam_pred', None) or {}).get(arm) or {}
        point = pred.get('point') if pred.get('point') is not None else seen['tip']
        try:
            fp = tip_learn.fingerprint(arm, self.arm_models.tag(arm))
            sample = tip_learn.make_sample(
                arm, self.mode_name(), point, error, dirs, fp, how=seen.get('how', 'colour'),
                at=label, extra={'n_depth': int(seen.get('n_depth') or 0),
                                 'width_mm': round(1000 * float(seen.get('width') or 0.0), 1)})
            n = tip_learn.record(sample)
        except Exception as exc:                     # noqa: BLE001 - never stop a pick for it
            self.node.get_logger().warn(f'tip_learn: not saved: {exc}')
            return
        across = 1000 * float(lateral @ np.asarray(seen['across'], float))
        other = 1000 * float(lateral @ np.asarray(seen['other'], float))
        self.say(f'{arm} arm: camera saw the real tip {across:+.1f} mm across'
                 + (f', {other:+.1f} mm the other way' if len(dirs) > 1 else '')
                 + f' from where the encoders put it at {label}; remembered ({n} looks kept)')

    def check_pick(self, check, in_job=False):
        """Right after a click: can its arm touch that point -- reach, a
        front approach, a collision-free path and the straight line in, all
        planned, nothing moved. The plan is kept for MOVE if nothing changes."""
        node = self.node
        _u, _v, point, arm, origin = check['pick']
        try:
            with self.plan_lock:
                if self.check is not check or (self.busy and not in_job):
                    return
                node.require_move_group()
                node.ensure_grippers_in_octomap()
                aim = self.aim_for(arm, point)[0]
                # check['start_from']: the joints the arm will start from, when it is
                # not there yet (PICK ALL checks the next box during the drop, from
                # the pre_pick it comes back to)
                start = check.get('start_from')
                self._plan_start = start
                try:
                    if start is None:
                        start = node.arm_positions(arm)
                    plan, why = self._checked_plan(arm, aim, point, origin, start)
                finally:
                    self._plan_start = None
        except Exception as exc:                     # noqa: BLE001 - only a preview
            plan, why, aim, start = None, f'could not check ({exc})', None, None
            check['error'] = True
        # not pickable from where the robot stands (a base move helps), as
        # against a check that failed (move_group down, an error)
        # (cut short by STOP: not a verdict on the box -- no base move for it)
        check.update(ok=plan is not None, plan=plan, aim=aim, start=start, why=why,
                     time=time.monotonic(),
                     not_here=plan is None and not check.get('error')
                     and not node.halt.is_set())
        if self.check is not check or (self.busy and not in_job):
            return
        if plan is not None:
            self.say(f'{check["where"]}: the {arm} arm can touch it [{plan["label"]}]'
                     + (' but it is at the edge of reach' if plan['edge'] else '')
                     + ' - press MOVE')
        else:
            self.say(f'{check["where"]}: the {arm} arm cannot touch it -- {why}', True)

    def _checked_plan(self, arm, aim, point, origin, start):
        """preplan, and what makes a pick not worth trying from here: the box
        too near the camera to trust its depth (at 0.29 m it was 2.6 cm nearer
        than measured, and the cup was driven into it, 2026-10-28), or only an
        edge-of-reach plan (no room to correct: 16-28 mm off, the corrections
        diverged, a neighbour was knocked over -- the robot should move
        instead, base_adjust). (plan, why)"""
        args = self.node.args
        dist = float(np.linalg.norm(np.asarray(point, float) - np.asarray(origin, float)))
        if dist < getattr(args, 'min_depth', 0.0):
            return None, (f'only {dist:.2f} m from the camera - its depth is not reliable '
                          f'under {args.min_depth:.2f} m')
        plan, why = self.preplan(arm, aim, point, origin, start)
        if plan is not None and plan['edge'] and getattr(args, 'edge', 'try') == 'adjust' \
                and not self._edge_ok():
            face = getattr(self.node, 'pick_face_mm', None)
            return None, ('at the edge of the arm\'s reach (no room there to correct the tool, '
                          'and corrections diverge)'
                          + (f' - and the {face:.0f} mm face is too narrow to risk it'
                             if face else ''))
        return plan, why

    def _edge_ok(self):
        """An edge-of-reach plan is worth flying: the face is wide enough that the
        cup stays on it even 30 mm off (16-28 mm off on a 30 mm face knocked a
        stack, 2026-10-29; a 179 x 122 mm top was refused for nothing)."""
        face = getattr(self.node, 'pick_face_mm', None)
        return bool(face) and face >= getattr(self.node.args, 'edge_face_mm', 60.0)

    def move(self):
        """The MOVE button: touch the selected point with its arm."""
        if self.pick is None:
            self.say('click a point first, then press MOVE', True)
            return
        _u, _v, point, arm, origin = self.pick
        scene = self.frame                           # the frame clicked on: no arm in it
        # Never from navigation: both arms to pre_pick first, then the touch.
        self.in_background(lambda: self.ensure_pick_mode() and
                           self.touch(arm, point, origin, scene))

    # -- the touch ------------------------------------------------------------

    def correct_to(self, arm, tcp_goal, axis, quat, label, expected, offset=None,
                   corrections=None, too_far=0.04, settle=None, gain=1.0, tolerance=None,
                   along=None):
        """Settle on `expected` joints, measure the fingertip, and fly out the
        error. Returns the offset that had to be added to the command (world,
        m) and the error left over (m).

        Plain corrections (gain 1), measured only once the arm has really
        stopped (settle()). Scaling corrections up to make up for apparent
        undershoot was tried and diverged: the "undershoot" was the arm still
        moving. If a correction makes things worse, the best offset so far is
        restored and the loop stops.
        """
        node, args = self.node, self.node.args
        # the tip as the hand is COMMANDED (quat): the arm model tilts the hand a few deg off
        # the planned axis, and the encoders' fingertip (node.fingertip) is along the hand's
        # own z -- with the untilted axis here, a false 4-9 mm error was "corrected" into the
        # arm (2026-11-16)
        z_cmd = matrix_from_quat(*quat)[:3, 2]
        wanted = tcp_goal + z_cmd * args.tip_offsets[arm]
        offset = np.zeros(3) if offset is None else np.array(offset, dtype=float)
        best = None                                  # (residual, offset, joints)
        corrections = args.corrections if corrections is None else corrections
        tolerance = args.tolerance if tolerance is None else tolerance
        # the correction moves: a few mm to 4 cm, out in free space (--correct-speed;
        # they ran at --line-speed, 2 cm/s, until 2026-11-05)
        speed = getattr(args, 'correct_speed', None) or args.line_speed
        for attempt in range(corrections + 1):
            t0 = time.monotonic()
            joint_err = node.settle(arm, expected, timeout=settle)
            waited = time.monotonic() - t0
            tip = node.fingertip(arm)
            if tip is None:
                break
            error = wanted - tip
            if along is not None:
                # only sideways to the way in: along it the slow contact finds the
                # surface anyway. Top down, most of the 3-D error was the arm's
                # vertical sag; correcting it spent the move on height and, at the
                # edge of reach, did not solve (2026-10-29: 24-28 mm off, the
                # correction "only 44-70 % of the straight line")
                way_u = np.asarray(along, float) / np.linalg.norm(along)
                error = error - (error @ way_u) * way_u
            residual = float(np.linalg.norm(error))
            self.node.get_logger().info(
                f'{label}: settled in {waited:.1f} s, joints {1000 * (joint_err or 0):.1f} mrad '
                f'from command, fingertip {1000 * residual:.1f} mm from target')
            if best is not None and residual > best[0]:
                self.say(f'{arm} arm: correction made it worse ({1000 * best[0]:.1f} -> '
                         f'{1000 * residual:.1f} mm); going back')
                if node.line_or_step(arm, tcp_goal + best[1], quat, f'{arm} back',
                                     speed=speed) is None:
                    return offset, residual              # still where it is now
                node.settle(arm, best[2])
                return best[1], best[0]
            best = (residual, offset.copy(), expected)
            if residual <= tolerance or attempt == corrections:
                break
            if residual > too_far:
                self.say(f'{arm} arm: {1000 * residual:.0f} mm off at {label} -- too far '
                         f'for a correction; not correcting', True)
                break
            # the first step in full, later ones damped: the joints stop within
            # a few mm of where they are sent, and a full step on a 5 mm error
            # overshot as often as not ("4.8 -> 4.8 mm", 2026-10-26)
            offset += error * (1.0 if attempt == 0 else gain)
            self.say(f'{arm} arm: {1000 * residual:.1f} mm off at {label}; correcting')
            expected = node.line_or_step(arm, tcp_goal + offset, quat, f'{arm} correct',
                                         speed=speed)
            if expected is None:
                break
        return (best[1], best[0]) if best else (offset, None)

    # -- precise arrival, stored segments, the press (2026-11-17) ---------------

    def _correct_mode(self):
        """--correct-mode for a FRONT pick: 'settle' (the default), 'hybrid' or
        'cartesian' (the encoder corrections as before 2026-11-17). TOP DOWN keeps
        cartesian: its sag is 36-42 mm and it has no stored segments."""
        if self.top_down:
            return 'cartesian'
        mode = str(_opt(self.node.args, 'correct_mode', 'settle')).lower()
        return mode if mode in ('settle', 'hybrid', 'cartesian') else 'settle'

    def _motor_now(self, arm):
        """This arm's motor status values now (node.arm_status), or None."""
        status = getattr(self.node, 'arm_status', None)
        try:
            return status(arm) if callable(status) else None
        except Exception:                            # noqa: BLE001 - diagnostics only
            return None

    def _joint_text(self, vec):
        """Per-joint error in mrad for the log ('j1 +12 j2 -3 ...')."""
        fmt = getattr(self.node, 'joint_error_text', None)
        if callable(fmt):
            return fmt(vec)
        if vec is None:
            return 'n/a'
        return ' '.join(f'j{i + 1} {1000.0 * float(v):+.0f}' for i, v in enumerate(vec))

    def _tip_error(self, arm, tcp_goal, quat, way):
        """The encoders' fingertip against the target (the tip as the hand is
        COMMANDED, quat -- as correct_to measures it), sideways to `way` only
        (along it the guarded contact finds the face). m, or None."""
        node = self.node
        tip = node.fingertip(arm)
        if tip is None or tcp_goal is None or quat is None:
            return None
        z_cmd = matrix_from_quat(*quat)[:3, 2]
        error = np.asarray(tcp_goal, float) + z_cmd * node.args.tip_offsets[arm] - tip
        if way is not None:
            way_u = np.asarray(way, float) / np.linalg.norm(way)
            error = error - (error @ way_u) * way_u
        return error

    def _arrive(self, arm, expected, label, way, settle_max, tcp_goal=None, quat=None):
        """settle mode: let the arm settle onto its command `expected` (at most
        settle_max s; the "stopped" exit only after SETTLE_MIN_WAIT -- a joint held
        by friction moves again once the integral breaks it free), then measure.
        Nothing is moved. {'residual' (m, sideways tip error, or None), 'worst',
        'vec' (per joint, rad), 'status', 'motor', 'measured': True} -- and one
        log line with the per-joint vector."""
        node = self.node
        t0 = time.monotonic()
        try:
            worst = node.settle(arm, expected, timeout=settle_max, min_wait=SETTLE_MIN_WAIT,
                                stopped_below=SETTLE_STOPPED_BELOW)
        except TypeError:                            # (a node without min_wait)
            worst = node.settle(arm, expected, timeout=settle_max)
        waited = time.monotonic() - t0
        info = dict(getattr(node, 'last_settle', None) or {})
        vec = info.get('vec')
        if vec is None and expected is not None:
            here = node.arm_positions(arm)
            if here is not None:
                vec = [float(a - b) for a, b in zip(here, expected)]
        error = self._tip_error(arm, tcp_goal, quat, way)
        residual = None if error is None else float(np.linalg.norm(error))
        motor = info.get('motor', self._motor_now(arm))
        node.get_logger().info(
            f'{label}: settled in {waited:.1f} s ({info.get("status", "?")}), joints '
            f'[{self._joint_text(vec)}] mrad, tip '
            + (f'{1000 * residual:.1f} mm' if residual is not None else 'not measured')
            + (f', motors {motor}' if motor is not None else ''))
        return {'residual': residual, 'worst': worst, 'vec': vec,
                'status': info.get('status'), 'motor': motor, 'measured': True}

    def _bad_arrival(self, arm, arrival, too_far, motor0, label):
        """Why the arm must not go in from where it arrived, or None (2026-11-17):
        the tip more than too_far off (or, measured, not measurable), any joint
        more than --abort-joint-err off its command, or a motor's status changed
        since the touch started. Logged with the vector and the status."""
        node, args = self.node, self.node.args
        why = None
        residual = arrival.get('residual')
        vec = arrival.get('vec')
        worst = (max(abs(float(v)) for v in vec if v is not None)
                 if vec and any(v is not None for v in vec) else None)
        limit = float(_opt(args, 'abort_joint_err', 0.10))
        motor = self._motor_now(arm)
        if too_far is not None and residual is not None and residual > too_far:
            why = f'{1000 * residual:.0f} mm off at {label} (more than {1000 * too_far:.0f})'
        elif too_far is not None and residual is None and arrival.get('measured'):
            why = f'could not measure where the tip is at {label}'
        elif worst is not None and worst > limit:
            why = (f'a joint is {1000 * worst:.0f} mrad off its command at {label} '
                   f'(more than {1000 * limit:.0f})')
        elif motor0 is not None and motor is not None and list(motor) != list(motor0):
            why = f'a motor\'s status changed at {label} ({motor0} -> {motor})'
        if why:
            node.get_logger().error(f'{arm} arm: {why}; joints [{self._joint_text(vec)}] mrad, '
                                    f'motors {motor}')
        return why

    def _hybrid_fix(self, arm, stop, quat, way, offset, left, label):
        """hybrid mode, CORRECT_AT short: at most ONE encoder correction, 60 % of
        the sideways error, the offset capped to --correction-room (what the
        reach check verified room for). Worse after it: back. (offset, left)."""
        node, args = self.node, self.node.args
        tol = _opt(args, 'short_tolerance', None) or args.tolerance
        if left is None or left <= tol or left > 0.05:
            return offset, left
        error = self._tip_error(arm, stop, quat, way)
        if error is None:
            return offset, left
        new = np.asarray(offset, float) + 0.6 * error
        room = float(_opt(args, 'correction_room', 0.025))
        if np.linalg.norm(new) > room:
            new = new * (room / float(np.linalg.norm(new)))
        speed = _opt(args, 'correct_speed', None) or args.line_speed
        self.say(f'{arm} arm: {1000 * left:.1f} mm off at {label}; one correction (hybrid)')
        moved = node.line_or_step(arm, stop + new, quat, f'{arm} correct', speed=speed)
        if moved is None:
            return offset, left
        again = self._arrive(arm, moved, f'{label} (corrected)', way,
                             float(_opt(args, 'short_settle', 2.5)), stop, quat)
        if again['residual'] is not None and again['residual'] > left:
            self.say(f'{arm} arm: the correction made it worse ({1000 * left:.1f} -> '
                     f'{1000 * again["residual"]:.1f} mm); going back')
            back = node.line_or_step(arm, stop + offset, quat, f'{arm} back', speed=speed)
            if back is None:
                return new, again['residual']
            node.settle(arm, back, timeout=float(_opt(args, 'short_settle', 2.5)))
            return offset, left
        return new, again['residual']

    def _press_hand_free(self, quat, way, arm=None):
        """May the press be checked (and flown) with the hand exempt too: the
        press along the tool's own axis -- within --press-coax-deg -- and
        --press-hand-free on, and a node that has press_touching; and an arm
        whose hand is no wider than its exempt tool (node.hand_press_ok: the
        left arm with its tool on -- the right hand is a 57 x 168 mm plate,
        2026-11-17 review)."""
        node = self.node
        if not hasattr(node, 'press_touching') or not _on(node.args, 'press_hand_free', True):
            return False
        ok = getattr(node, 'hand_press_ok', None)
        if arm is not None and not (ok(arm) if callable(ok) else arm == 'left'):
            return False
        z = matrix_from_quat(*quat)[:3, 2]
        w = np.asarray(way, float) / max(float(np.linalg.norm(way)), 1e-9)
        angle = math.degrees(math.acos(float(np.clip(z @ w, -1.0, 1.0))))
        return angle <= float(_opt(node.args, 'press_coax_deg', 3.0))

    def _legacy_segments(self, arm, g):
        """The legacy reach check's line in and press (_solve_standoff_at) as the
        segments the touch flies -- the keys reach_fast's plans have -- or None
        when they do not end where the touch stops (then planned at run time).
        2026-11-17 review: the line in is two lines (to 5 cm short, then to 3 cm),
        each ending where it should -- move_group keeps a line's end, not its
        waypoints (it resamples every Cartesian path)."""
        line_t, line5_t, press_t = g.get('line_traj'), g.get('line5_traj'), g.get('press_traj')
        if line_t is None or press_t is None:
            return None
        try:
            kin = reach_fast._kin(self.node, arm)
            way = np.asarray(g['way'], float)
            rows, prow = reach_fast._rows(arm, line_t), reach_fast._rows(arm, press_t)
            if rows is None or prow is None or len(rows) < 2 or len(prow) < 2:
                return None
            s, in5_d, near_d = g['standoff'], g['in5_d'], g['near_d']
            has5 = s - in5_d > 0.001
            rows5 = reach_fast._rows(arm, line5_t) if has5 else None
            if has5 and (rows5 is None or len(rows5) < 2 or abs(
                    reach_fast._along(kin, rows5, way)[-1] - (s - in5_d)) > reach_fast.WAYPOINT_TOL):
                return None                          # (not the line asked for)
            in3 = (in5_d if has5 else s) - near_d
            if abs(reach_fast._along(kin, rows, way)[-1] - in3) > reach_fast.WAYPOINT_TOL:
                return None                          # (not the line asked for)
            beyond = float(g['beyond'])
            return {'seg_in5': reach_fast._segment(line5_t, 0, len(rows5) - 1) if has5 else None,
                    'seg_in3': reach_fast._segment(line_t, 0, len(rows) - 1),
                    'seg_press': reach_fast._segment(press_t, 0, len(prow) - 1),
                    'press_target': np.asarray(g['contact'], float) + way * beyond,
                    'press_beyond': beyond, 'tool_free': False,
                    'hand_free': bool(g.get('hand_free')),
                    'q_in5': [float(v) for v in (rows5[-1] if has5 else rows[0])],
                    'q_near': [float(v) for v in rows[-1]]}
        except Exception as exc:                     # noqa: BLE001 - then planned at run time
            self.node.get_logger().warn(f'{arm} arm: the checked lines could not be kept '
                                        f'({exc}) - planned at run time')
            return None

    def _recheck(self, arm, plan):
        """Is what `plan` verified still clear in the planning scene as it is
        now -- its path to the approach and every stored segment, each under the
        exemption it was checked with? True / False (None from move_group: False)."""
        node = self.node
        close = plan.get('standoff', 1.0) <= NEAR + 1e-6
        traj = plan.get('trajectory')
        if traj is not None and traj.joint_trajectory.points:
            with (node.fingers_touching(arm) if close else contextlib.nullcontext()):
                if node.path_is_clear(arm, traj) is not True:
                    return False
        segs = plan.get('segments') or {}
        for key, exempt in (('seg_in5', None),
                            ('seg_in3', 'fingers' if segs.get('tool_free') else None),
                            ('seg_press', 'press' if segs.get('hand_free') else 'fingers')):
            seg = segs.get(key)
            if seg is None:
                continue
            ctx = (node.press_touching(arm) if exempt == 'press' and hasattr(node, 'press_touching')
                   else node.fingers_touching(arm) if exempt else contextlib.nullcontext())
            with ctx:
                if node.path_is_clear(arm, seg, every=1) is not True:
                    return False
        return True

    def _plan_still_valid(self, arm, plan):
        """`plan` if the map is the one it was checked on, or what it verified is
        still clear in the map as it is now (a copy, marked with this map); None
        if not. --map-recheck off: `plan` as it is (as before 2026-11-17)."""
        node = self.node
        if not _on(node.args, 'map_recheck', True):
            return plan
        now, then = getattr(node, 'map_version', None), plan.get('map_version')
        if now is None or then is None or now == then:
            return plan
        if self._recheck(arm, plan):
            node.get_logger().info(f'{arm} arm: the map changed since the check ({then} -> {now}); '
                                   f'the plan is still clear in it')
            return dict(plan, map_version=now)
        node.get_logger().warn(f'{arm} arm: the map changed since the check ({then} -> {now}); '
                               f'the plan is not clear in it any more')
        return None

    def _segments_now(self, arm, plan, offset, shifted):
        """The plan's stored segments, if they may be flown now: --stored-segments
        on, nothing moved the command off them (no offset, no camera shift) and,
        after a map change, still clear (re-checked; then marked with the new
        map). None: plan the rest from where the arm is."""
        node = self.node
        segs = plan.get('segments')
        if not segs or not _on(node.args, 'stored_segments', True) or shifted or \
                float(np.linalg.norm(offset)) >= 0.0005:
            return None
        now, then = getattr(node, 'map_version', None), plan.get('map_version')
        # octomap:=live (no gater, so no /octomap_gater/version: node._gater_version
        # None): the map changes all the time and map_version only on a rebuild --
        # the segments are checked again in the map as it is now, every time
        # (2026-11-17 review; with the gater, its version says when)
        live = hasattr(node, '_gater_version') and node._gater_version is None
        if _on(node.args, 'map_recheck', True) and now is not None and then is not None \
                and (now != then or live):
            if not self._recheck(arm, plan):
                node.get_logger().warn(f'{arm} arm: the map changed ({then} -> {now}'
                                       + (', live map' if live else '')
                                       + ') and the stored segments are not clear in it - '
                                       'planned from here')
                plan['segments'] = None
                return None
            plan['map_version'] = now
        return segs

    def _fly_segment(self, arm, seg, label, length, speed):
        """A stored segment flown as it was checked: a copy, re-timed to `speed`
        over its `length` m. From its first point, which the arm holds: as it is
        within STORED_START_TOL, else led in onto it (execute(lead=True): checked,
        at most --lead-in-max). The joints it ends on, or None."""
        node = self.node
        traj = copy.deepcopy(seg)
        rows = reach_fast._rows(arm, traj)
        if rows is None:
            return None
        end = [float(v) for v in rows[-1]]
        if len(rows) < 2:
            return end
        wanted = node.retime(traj, max(float(length), 0.001), speed)
        here = node.arm_positions(arm)
        gap = float(np.max(np.abs(np.subtract(here, rows[0])))) if here is not None else 1.0
        ok, _ = node.execute(traj, label, timeout=wanted + 20.0, lead=gap > STORED_START_TOL)
        return end if ok else None

    def _stored_press(self, arm, plan, offset, shifted, near_d, contact, quat):
        """The first press as the reach check verified it: the stored segment,
        flown by guarded_line (stopping on contact as ever) -- with the hand
        exempt only if it was checked so and the press is coaxial from where the
        tool really is (node.press_is_coaxial). (ends, touched, target, surface)
        once flown, or None -- not usable: the caller plans the press from here."""
        node = self.node
        segs = self._segments_now(arm, plan, offset, shifted)
        if segs is None or segs.get('seg_press') is None:
            return None
        seg = segs['seg_press']
        rows = reach_fast._rows(arm, seg)
        here = node.arm_positions(arm)
        if rows is None or here is None or \
                float(np.max(np.abs(np.subtract(here, rows[0])))) > STORED_START_TOL:
            return None                              # (guarded_line would refuse it)
        target = np.asarray(segs['press_target'], float)
        coax = False
        if segs.get('hand_free'):
            if not hasattr(node, 'press_is_coaxial'):
                return None
            coax, why = node.press_is_coaxial(arm, target, quat, near=near_d,
                                              past=float(segs.get('press_beyond', 0.02)))
            node.get_logger().info(f'{arm} arm: stored press - {why}')
            if not coax:
                return None                          # (checked with the hand exempt: not so)
        with (node.press_touching(arm) if coax else contextlib.nullcontext()):
            ends, touched = node.guarded_line(arm, target, quat, f'{arm} contact (stored)',
                                              needed=near_d + 0.003, trajectory=seg)
        return ends, touched, target, np.asarray(contact, float)

    def teach_touch(self, arm, point, learned, axis, quat, command, scene):
        """TEACH: hold the touch while the operator nudges the fingertip onto
        the spot, then save the total correction for this arm and point."""
        node = self.node
        info, optical = (scene[2], scene[3]) if scene else (None, None)
        t_wo = node.lookup(BASE_FRAME, optical) if optical else None
        right = t_wo[:3, 0] if t_wo is not None else np.array([0.0, -1.0, 0.0])
        right = right - right[2] * np.array([0.0, 0.0, 1.0])     # level: image right
        right /= max(np.linalg.norm(right), 1e-9)
        steps = {'left': -right, 'right': right, 'up': np.array([0.0, 0.0, 1.0]),
                 'down': np.array([0.0, 0.0, -1.0]), 'in': axis, 'out': -axis}
        nudge = np.zeros(3)
        self.teaching = True
        try:
            while True:
                self.say(f'TEACH: nudge onto the spot ({1000 * np.linalg.norm(nudge):.0f} mm '
                         f'so far), then SAVE')
                self.calib_event.clear()
                if not self.calib_event.wait(120.0):
                    self.say('TEACH: no answer for 2 minutes; not saved', True)
                    return
                what = self.calib_answer[0]
                times = 5 if what.endswith('5') and what[:-1] in steps else 1   # 'left5': 5 mm
                what = what[:-1] if times == 5 else what
                if what in steps:
                    nudge = nudge + steps[what] * NUDGE * times
                    node.line_move(arm, command + nudge, quat, f'{arm} nudge')
                elif what == 'save' and getattr(self, 'anchor_mode', False):
                    # ANCHOR (calibrate.py): the real tip is on the point now --
                    # ground truth for the arm model's fit
                    node.settle(arm, node.arm_positions(arm), timeout=1.5)
                    n = armcal.save_anchor(arm, node.arm_positions(arm), point,
                                           node.args.tip_offsets[arm])
                    self.say(f'ANCHOR saved for the {arm} arm ({n} so far; 3-4 at different '
                             f'spots, then REFIT)')
                    time.sleep(0.8)
                    return
                elif what == 'save':
                    total = learned + nudge
                    n = save_correction(arm, point, total, mode=self.mode_name(),
                                        model=self.arm_models.tag(arm))
                    self.say(f'TEACH: saved ({1000 * total[0]:+.0f}, {1000 * total[1]:+.0f}, '
                             f'{1000 * total[2]:+.0f}) mm for the {arm} arm here '
                             f'({n} corrections stored)')
                    time.sleep(0.8)
                    return
                elif what in ('skip', 'abort'):
                    self.say('TEACH: not saved')
                    return
        finally:
            self.teaching = False

    def _line_room(self, arm, approach, contact, way, quat, seed, near_d, room, beyond=None):
        """Does the straight line in (approach -> NEAR short) still solve, in
        full, with both ends moved `room` sideways -- each of 4 ways? With
        `beyond`: the press from there too (to `beyond` past the surface, the
        fingers allowed to touch) -- it is pressed from the corrected NEAR,
        and at the edge of reach that line failed where the planned one did
        not (2026-10-30)."""
        node = self.node
        side = np.cross(way, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(way, [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        up = np.cross(side, way)
        for d in (side, -side, up, -up):
            q = node.solve_ik(arm, approach + room * d, quat, seed)
            if q is None:
                return False
            fraction, _t, near_q = node.cartesian_plan(arm, contact + room * d - way * near_d,
                                                       quat, start_joints=q)
            if fraction < 0.98 or near_q is None:
                return False
            if beyond is not None:
                with node.fingers_touching(arm):
                    fraction, _t, _f = node.cartesian_plan(arm, contact + room * d + way * beyond,
                                                           quat, start_joints=near_q)
                if fraction < 0.98:
                    return False
        return True

    def _press_line(self, arm, contact, way, past, offset, quat, needed, mode='settle'):
        """Where to press: (target, where the surface is taken to be, hand exempt,
        `needed` for guarded_line), or None -- then no press at all (never a push
        that was not checked).

        2026-11-17: always straight on along the way in. settle / hybrid: from
        where the tool IS, to the face plane (through `contact`) and `past`
        beyond it; cartesian: onto the corrected line (contact + offset), as
        before. `past`, else less far past (10, 3 mm) -- no longer with half and
        none of the offset: those were diagonals planned from the measured
        state (the fallback presses of 2026-10-30). The hand may touch the map
        too (press_touching) only for a press along the tool's own axis
        (node.press_is_coaxial); the caller holds fingers_touching."""
        node = self.node
        tcp = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if tcp is None:
            return None
        here = tcp[:3, 3]
        way = np.asarray(way, float) / np.linalg.norm(way)
        if mode == 'cartesian':
            surface = np.asarray(contact, float) + np.asarray(offset, float)
        else:
            surface = here + way * float((np.asarray(contact, float) - here) @ way)
        to_face = max(0.0, float((surface - here) @ way))
        if mode != 'cartesian':
            needed = to_face + 0.003                     # (the surface along this line, +3 mm)
        pasts = list(dict.fromkeys((past, min(past, 0.02), min(past, 0.01), min(past, 0.003))))
        hand_ok = self._press_hand_free(quat, way, arm) and hasattr(node, 'press_is_coaxial')
        for p in pasts:
            target = surface + way * p
            coax = False
            if hand_ok:
                coax, why = node.press_is_coaxial(arm, target, quat, near=to_face, past=p)
                if not coax:
                    node.get_logger().info(f'{arm} arm: press {1000 * p:.0f} mm past: {why} - '
                                           f'the hand stays checked')
            with (node.press_touching(arm) if coax else contextlib.nullcontext()):
                fraction, _t, _f = node.cartesian_plan(arm, target, quat)
            if fraction >= 0.98 or \
                    fraction * float(np.linalg.norm(target - here)) >= needed:
                if p < past:
                    self.say(f'{arm} arm: the press line solves only {1000 * p:.0f} mm past the '
                             f'surface - pressing so')
                return target, surface, coax, needed
        return None

    def _room_to_correct(self, arm, tcp, axis, quat, seed, room=0.01):
        """Can the arm still reach `tcp` moved `room` sideways, every way?
        The corrections move the line in by the arm's flex (5-10 mm); at
        the edge of reach that can leave the corrected line unreachable."""
        side = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(axis, [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        up = np.cross(side, axis)
        return all(self.node.solve_ik(arm, tcp + room * d, quat, seed) is not None
                   for d in (side, -side, up, -up))

    def _standoffs(self):
        """Approach distances to try, far to near: --standoff (TOP DOWN:
        --top-standoff) down to --min-standoff in 1.5 cm steps."""
        args = self.node.args
        far = args.top_standoff if self.top_down else args.standoff
        near = min(args.min_standoff, far)
        out, d = [far], far
        while d - 0.015 > near + 1e-6:
            d = round(d - 0.015, 4)
            out.append(d)
        if out[-1] > near + 1e-6:
            out.append(near)
        # FRONT, when no straight line in works from any of those (the box against a
        # wall, a neighbour beside the line): just a path -- planned around everything
        # to NEAR in front of the face (the tool counted up to the flight's last 15 %),
        # then only the press (--direct-path; the user, 2026-11-13: "straight, diagonal,
        # or just a path to it is fine")
        if not self.top_down and getattr(args, 'direct_path', False) and out[-1] > NEAR + 1e-6:
            out.append(NEAR)
        return out

    def _solve_standoff(self, arm, aim, label, axis, quat, way, contact, standoff, start, tally):
        """Up to 3 arm postures that reach the approach point `standoff` short
        of the contact AND from which the straight line in (fully checked)
        and the contact line both solve. [] if none: counted in `tally`.
        Nearer than NEAR (down to 1 cm, when nothing further out works): the
        tool may be near the box there, so it is exempt from the octomap while
        these are solved; no straight line in (it is there already) and no
        room to correct -- an edge plan, flown checked as _plan_close says."""
        if standoff <= NEAR + 1e-6:
            with self.node.fingers_touching(arm):
                return self._solve_standoff_at(arm, aim, label, axis, quat, way, contact,
                                               standoff, start, tally, close=True)
        return self._solve_standoff_at(arm, aim, label, axis, quat, way, contact, standoff,
                                       start, tally)

    def _solve_standoff_at(self, arm, aim, label, axis, quat, way, contact, standoff, start,
                           tally, close=False):
        node, args = self.node, self.node.args
        approach = node.tcp_for_tip(aim - way * standoff, axis, arm)
        if self.top_down:
            # Can the arm point this way there at all? (fast, all postures;
            # KDL from a few seeds missed most of them -- 2026-10-14)
            seeds = self._fast_ik(arm, approach, quat, start)
        else:
            # the same quick question first: a pose no posture reaches costs
            # each seed's whole IK timeout (the reach check took 72 s, 2026-10-28)
            if not self._fast_ik(arm, approach, quat, start, want=1):
                tally['ik'] += 1
                return []
            seeds = node.seeds(arm, start, approach, quat)
        near_d = min(NEAR, standoff)
        out, found = [], []
        for seed in seeds:
            above = node.solve_ik(arm, approach, quat, seed)
            if above is None or any(np.max(np.abs(np.subtract(above, f))) < 0.1 for f in found):
                continue
            # the posture NEAR short of the surface, fully checked: gripper
            # included (it may only touch the clicked surface)
            near_q = node.solve_ik(arm, contact - way * near_d, quat, above)
            if near_q is None:
                self._note('reach')
                continue
            app_c, con_c, quat_c = approach, contact, quat
            if self.arm_models.has(arm):
                # CALIBRATE ARMS: the joints that, by the arm model, put the real
                # tool NEAR short of the surface -- and where the URDF puts those
                # joints, which is what the planner gets (sag out of the tilt
                # as well as the position). Re-taken at contact (_touch).
                cmd = self._model_command(arm, contact - way * near_d, quat, near_q, above)
                if cmd is None:
                    self._note('model')
                    continue
                delta = cmd[0] - (contact - way * near_d)
                quat_c = quat_from_matrix(cmd[1])
                app_c, con_c = approach + delta, contact + delta
                above = node.solve_ik(arm, app_c, quat_c, above)
                near_q = (node.solve_ik(arm, con_c - way * near_d, quat_c, above)
                          if above is not None else None)
                if above is None or near_q is None:
                    self._note('reach')
                    continue
            found.append(above)
            # The line in, fully checked -- every link, the gripper too -- to
            # NEAR short of the surface; then the contact, where only this
            # arm's tip may touch the map. It aims past the surface; at the
            # edge of reach 1 cm past, at least 3 mm (it stops on contact
            # anyway -- but the arm lags ~8 mm there: a line 3 mm past ended
            # 5 mm above the box, 2026-10-30).
            line_t = line5_t = press_t = None            # kept for the touch (2026-11-17)
            in5_d = min(CORRECT_AT, standoff)
            # (the line in as two straight lines, the second from the first one's end:
            # the two segments the touch flies -- the arm stops 5 cm short to settle.
            # Not one line through a waypoint there: move_group resamples every
            # Cartesian path in time and keeps only its start and end, 2026-11-17 review)
            has5 = standoff - in5_d > 0.001
            if close:                                    # at NEAR already: no line in
                near_joints = above
            else:
                fraction, in5_joints = 1.0, above
                if has5:
                    fraction, line5_t, in5_joints = node.cartesian_plan(
                        arm, con_c - way * in5_d, quat_c, start_joints=above)
                if fraction >= 0.98 and in5_joints is not None:
                    fraction, line_t, near_joints = node.cartesian_plan(
                        arm, con_c - way * near_d, quat_c, start_joints=in5_joints)
                else:
                    near_joints = None
                if fraction < 0.98 or near_joints is None:
                    # blocked by the map, or the arm itself (a joint's range)? the same
                    # line without the collision check tells (the first few only: time)
                    if self._note_budget():
                        free, _t, _f = node.cartesian_plan(arm, con_c - way * near_d, quat_c,
                                                           start_joints=above, check=False)
                        self._note('blocked' if free >= 0.98 else 'wrist')
                    else:
                        self._note('line')
                    continue
            # the press: the hand may touch the map too (press_touching) when it is a
            # straight press along the tool's own axis -- then it only sweeps where the
            # exempt tool went first (2026-11-17: the hand, 22.75 mm behind the tip
            # since the 5 cm bracket, met the face's voxels: the 17:35 press refusal)
            hand_free = self._press_hand_free(quat_c, way, arm)
            with (node.press_touching(arm) if hand_free else node.fingers_touching(arm)):
                for beyond in self._past_list():
                    fraction, press_t, _f = node.cartesian_plan(arm, con_c + way * beyond,
                                                                quat_c, start_joints=near_joints)
                    if fraction >= 0.98:
                        break
            if fraction < 0.98:
                self._note('press')
                continue
            # Room for the corrections: the WHOLE line in must still solve from
            # an approach point moved --correction-room sideways, every way --
            # they moved it ~3 cm, and the checked line then failed part-way
            # at the edge of reach (2026-10-27). 1 cm only: an edge plan, used
            # if nothing better; not even that: not used at all.
            if close:
                # no line in from here: room = the IK still solves with the
                # approach point moved sideways (the tool may be near the box)
                room = self._room_to_correct(arm, app_c, axis, quat_c, above,
                                             room=args.correction_room)
                if not room and not self._room_to_correct(arm, app_c, axis, quat_c, above,
                                                          room=0.01):
                    self._note('room')
                    continue
            else:
                room = self._line_room(arm, app_c, con_c, way, quat_c, above, near_d,
                                       args.correction_room, beyond=beyond)
                room_min = room or self._line_room(arm, app_c, con_c, way, quat_c, above,
                                                   near_d, 0.01)
                if not room_min:
                    self._note('room')
                    continue
            # joint travel, plus a penalty for a joint near its limit (no room
            # there for a correction); a nearer approach point costs a little
            # (less room to correct out there)
            lim = min(node.limit_room(arm, above), node.limit_room(arm, near_q))
            cost = (sum(abs(x - y) for x, y in zip(above, start)) + 20.0 * max(0.0, 0.1 - lim)
                    + 2.0 * (args.standoff - standoff if not self.top_down
                             else args.top_standoff - standoff))
            if self.top_down and self.arm_models.pieces.get(arm) and \
                    self.strip_visible(arm, above) < 4:
                cost += 3.0         # the camera cannot check the tip at the hover point
            out.append({'cost': cost, 'label': label, 'axis': axis, 'quat': quat_c,
                        'quat0': quat, 'approach': app_c, 'contact': con_c, 'contact0': contact,
                        'above': above, 'raw': (contact, quat), 'way': way,
                        'standoff': standoff, 'beyond': beyond, 'room': room,
                        'line_traj': line_t, 'line5_traj': line5_t, 'press_traj': press_t,
                        'hand_free': hand_free,
                        'near_d': near_d, 'in5_d': in5_d})
            if len(found) >= 3:
                break
        if not out:
            tally['line' if found else 'ik'] += 1
        return out

    def _note(self, what):
        """Count why a posture's way in was not usable (within one reach check)."""
        notes = self.__dict__.setdefault('_line_notes', {})
        notes[what] = notes.get(what, 0) + 1

    def _note_budget(self, most=8):
        """True for the first `most` failed lines of a reach check: those are asked again
        without the collision check, to tell a blocked line from the arm's own limits."""
        notes = self.__dict__.setdefault('_line_notes', {})
        notes['_asked'] = notes.get('_asked', 0) + 1
        return notes['_asked'] <= most

    def _notes_text(self):
        """The counts as words, for the message and the log ('' if none)."""
        notes = {k: v for k, v in getattr(self, '_line_notes', {}).items() if not k.startswith('_')}
        words = {'blocked': 'the line in is blocked by something in the map',
                 'wrist': 'the line in runs a joint out of its range',
                 'line': 'the line in does not solve',
                 'reach': 'no arm posture 3 cm short of the face',
                 'model': 'the arm model has no joints for it',
                 'press': 'the last 3 cm onto the face do not solve',
                 'room': 'no room beside the line (1 cm) for a correction'}
        return '; '.join(f'{words.get(k, k)} x{v}' for k, v in sorted(notes.items(), key=lambda kv: -kv[1]))

    def _plan_close(self, arm, plan):
        """The flight to an approach point nearer than NEAR: planned with the
        tool exempt from the octomap (it ends near the box), then checked
        again with the tool counted -- all but the last CLOSE_FREE of it, the
        part closing in on the box -- so it cannot sweep through the others.
        The trajectory, or None."""
        node = self.node
        with node.fingers_touching(arm):
            _code, traj = self._plan_path(arm, plan['above'])
        if traj is None:
            return None
        import copy
        head = copy.deepcopy(traj)
        pts = head.joint_trajectory.points
        keep = max(2, int(len(pts) * (1.0 - CLOSE_FREE)))
        head.joint_trajectory.points = pts[:keep]
        clear = node.path_is_clear(arm, head, every=2)
        if clear is not True:
            self.node.get_logger().warn(
                f'{arm} arm: the flight to {cm(plan["standoff"])} cm from the box passes '
                f'through something before it closes in - not used')
            return None
        self.node.get_logger().info(
            f'{arm} arm: a way to {cm(plan["standoff"])} cm in front of the box (checked with the '
            f'tool counted up to the last {100 * CLOSE_FREE:.0f} % of it)')
        return traj

    def _checked_already(self, check, arm, point, aim, start):
        """The plan the reach check made for this very point, if it still holds
        from `start` (where the arm is): as it is when the arm has not moved; with
        a lead-in onto its start when it is a little off that (PICK ALL plans the
        next box from where the arm comes back to); else None -- check again.

        2026-11-17: also None when the map was rebuilt since and what the plan
        verified is no longer clear in it (the 17:35 pick flew a 17:32 plan after
        three rebuilds); the lead-in up to --lead-in-max, collision-checked over
        LEAD_IN_MAX (the approach is executed with lead=True: the lead-in is
        built and checked there, from where the arm is then)."""
        if not (check is not None and check.get('plan') is not None
                and check['pick'][2] is point and np.allclose(check['aim'], aim)
                and time.monotonic() - check['time'] < 300.0):
            return None
        plan = self._plan_still_valid(arm, check['plan'])
        if plan is None:
            self.node.get_logger().warn(f'{arm} arm: the map changed since the reach check and '
                                        f'its plan is not clear in it any more - checking again')
            return None
        if plan is not check['plan']:
            check['plan'] = plan                     # (checked on this map now)
        off = float(np.max(np.abs(np.array(check['start']) - np.array(start))))
        if off < LEAD_IN_FROM:
            # checked on the click; the arm has not moved (it creeps a few mrad
            # at rest: with 3 mrad the 72 s check was done twice, 2026-10-28)
            return plan
        if off > min(float(_opt(self.node.args, 'lead_in_max', 0.10)), 0.10):
            return None
        traj = plan.get('trajectory')
        if traj is None or not traj.joint_trajectory.points:
            return None
        if off > LEAD_IN_MAX:
            # further than was ever led in unchecked: only with the lead-in clear
            jt = traj.joint_trajectory
            first = dict(zip(jt.joint_names, jt.points[0].positions))
            if any(n not in first for n in arm_joints(arm)) or self.node.segment_is_clear(
                    arm, start, [first[n] for n in arm_joints(arm)]) is not True:
                return None
        # planned from where the arm was to come back to, and it stopped a little
        # off that: onto the planned start first (execute(lead=True) in _touch),
        # then the path as checked (not checked again for 2-27 s)
        self.node.get_logger().info(f'{arm} arm: {1000 * off:.0f} mrad from the planned start; '
                                    f'onto it first, then the checked path')
        return plan

    def _plan_path(self, arm, goal):
        """The reach check's path to the approach: from where the arm is, or --
        while check_pick has a check['start_from'] -- from those joints."""
        return self.node.plan_joints(arm, goal, start=getattr(self, '_plan_start', None))

    def _fast_ik(self, arm, tcp, quat, start, want=3):
        """node.fast_ik, timed and remembered within a reach check."""
        node = self.node
        r = lambda v, d: tuple(np.round(np.asarray(v, float).ravel(), d))
        return node._cached('fast_ik', (arm, r(tcp, 4), r(quat, 4), r(start, 3), want),
                            lambda: node.fast_ik(arm, tcp, quat, start, want=want))

    def _model_command(self, arm, tcp, quat, near_q, above):
        """arm_models.command (an optimisation: the joints that put the real
        tool at tcp), remembered within a reach check -- the same for every
        approach point."""
        node = self.node
        r = lambda v, d: tuple(np.round(np.asarray(v, float).ravel(), d))
        return node._cached('model', (arm, r(tcp, 4), r(quat, 4), r(near_q, 2),
                                      r(directions(above, near_q), 0)),
                            lambda: self.arm_models.command(
                                arm, tcp, matrix_from_quat(*quat), near_q,
                                node.joint_limits(arm), directions(above, near_q)))

    def _finish_first(self, arm, aim, origin, found, ring, tally, edge, late, start):
        """The first of `found` (one candidate's postures, best first) whose way
        there plans -- or, blocked, the first nearer approach point that does.
        None if none (postures with no room to correct go to `edge`)."""
        for g in found:
            if late():
                return None
            set_aside = len(edge)
            plan = self._finish_plan(arm, aim, origin, g, ring, tally, edge)
            if plan is not None:
                return plan
            if len(edge) > set_aside:
                continue                                 # only no room (edge), not blocked
            for standoff in g['nearer']:                 # the way there blocked: nearer
                if late():
                    return None
                more = self._solve_standoff(arm, aim, g['label'], g['axis'], g['quat0'],
                                            g['way'], g['contact0'], standoff, start, tally)
                if more:
                    plan = self._finish_plan(arm, aim, origin, more[0], ring, tally, edge)
                    if plan is not None:
                        return plan
                    break
        return None

    def _finish_plan(self, arm, aim, origin, g, ring, tally, edge):
        """A posture that passed _solve_standoff: (TOP DOWN) the level way up
        there, then the planned path to it. The plan, or None (a plan with
        no room to correct goes to `edge`, used only if nothing better)."""
        plan = {'label': g['label'] + f', from {100 * g["standoff"]:.1f} cm',
                'axis': g['axis'], 'way': g['way'], 'quat': g['quat'],
                'standoff': g['standoff'], 'approach': g['approach'],
                'contact': g['contact'], 'above': g['above'], 'beyond': g['beyond'],
                'edge': False, 'contact_raw': g['raw'], 'level': None,
                # what the checks verified, flown as it is (2026-11-17; FRONT only)
                'segments': None if self.top_down else self._legacy_segments(arm, g),
                'map_version': getattr(self, '_check_map_version', None)}
        if self.top_down:
            # Fly there level and turn the wrist down only up there: flown in
            # already pointing down, the hanging hand hit the boxes (2026-10-14).
            plan['level'] = self._level_above(arm, aim, g['standoff'], origin, g['above'],
                                              g['approach'], g['quat'])
            if plan['level'] is None:
                tally['line'] += 1
                return None
        if not g['room'] and not (self.top_down and ring == 0) and not self._edge_ok():
            edge.append(dict(plan, edge=True))       # only if nothing better
            return None
        # (TOP DOWN: straight down at the edge of reach beats a lean -- the cup
        # seals best flat; if it cannot be corrected to MAX_LEFT, it does not go in)
        plan['edge'] = not g['room']
        if g['standoff'] <= NEAR + 1e-6 and not plan['level']:
            plan['trajectory'] = self._plan_close(arm, plan)     # ends near the box
        else:
            _code, plan['trajectory'] = self._plan_path(
                arm, plan['level']['joints'] if plan['level'] else g['above'])
        if plan['trajectory'] is not None:
            return plan
        tally['path'] += 1
        return None

    def preplan(self, arm, aim, point, origin, start):
        """_preplan, with every IK and straight-line question asked once
        (node.planning_cache) and where its time went in the log."""
        t0 = time.monotonic()
        self._cmd_cache = {}
        self._line_notes = {}
        # the map the check is made on: a plan is checked again if it changed (2026-11-17)
        self._check_map_version = getattr(self.node, 'map_version', None)
        with self.node.planning_cache() as stats:
            try:
                if not self.top_down and \
                        str(_opt(self.node.args, 'reach_search', 'fast')).lower() == 'fast':
                    # FRONT (2026-11-17): the way in decided in numbers first, move_group
                    # asked only about the best few (ctm/reach_fast.py) -- 13-32 s a box
                    # before. No legacy search after it: --reach-search full for that.
                    return reach_fast.preplan(self, arm, aim, point, origin, start)
                return self._preplan(arm, aim, point, origin, start)
            finally:
                names = {'fast_ik': 'quick reach', 'ik': 'IK', 'line': 'straight lines',
                         'path': 'path planning', 'model': 'arm model'}
                parts = ', '.join(f'{names.get(k, k)} {v[1]}' + (f'/{v[0]}' if v[0] != v[1] else '')
                                  + f' in {v[2]:.1f} s' for k, v in stats.items())
                self.node.get_logger().info(f'{arm} reach check: {time.monotonic() - t0:.1f} s '
                                            f'({parts}; asked/needed)'
                                            + (f' -- ways in not used: {self._notes_text()}'
                                               if self._notes_text() else ''))
                self._cmd_cache = None

    def _preplan(self, arm, aim, point, origin, start):
        """Plan the whole touch before anything moves. (plan, reason)

        For each candidate approach (front rings, then rolls by joint travel):
        IK for the approach and contact poses, a cuMotion plan from where the
        arm is to the approach pose (around the octomap), and the straight
        line from the approach pose to just past the contact. The first
        candidate that passes all of them is returned, with its planned
        trajectory, so execution flies exactly what was checked. None, with
        the reason, if nothing passes -- and then nothing moves.
        """
        node, args = self.node, self.node.args
        shoulder = node.lookup(BASE_FRAME, f'openarm_{arm}_link1')
        if shoulder is not None:
            far = float(np.linalg.norm(aim - shoulder[:3, 3])) - args.tip_offsets[arm] \
                - arm_reach(arm)
            if far > 0:
                return None, (f'out of reach: {100 * far:.0f} cm beyond what the {arm} arm '
                              f'can reach')
        tally = {'ik': 0, 'path': 0, 'line': 0}
        edge = []                    # plans with no room for corrections, if that is all
        # a budget: nothing found by then means not from here (each failure that
        # ran to the end took 70-90 s, 2026-10-28) -- base_adjust says where to go
        deadline = time.monotonic() + getattr(args, 'plan_budget', 1e9)
        cut = [False]                                # the search stopped before its end

        def late():
            # STOP too (the motion's: abort may still be set from an earlier STOP):
            # PICK ALL checks the next box during the drop, and STOP waits for it
            if time.monotonic() > deadline or node.halt.is_set():
                cut[0] = True
            return cut[0]
        rings = {}
        for cand in node.candidates(point, origin, top_down=self.top_down, arm=arm):
            rings.setdefault(cand[3], []).append(cand)
        standoffs = self._standoffs()
        for ring in sorted(rings):
            if late():
                break
            for label, axis, quat, _ring in rings[ring]:
                if late():
                    break
                # The way the tip travels in: along the tool, or in TOP DOWN
                # straight down whatever the tool's lean -- coming in along a
                # leaned tool (20 deg: the wrist cannot point straight down
                # ~45 cm out) caught the box's near edge (2026-10-14).
                way = np.array([0.0, 0.0, -1.0]) if self.top_down else axis
                contact = node.tcp_for_tip(aim - way * args.touch_offset, axis, arm)
                # no posture puts the tool NEAR short of it this way: no approach
                # point helps -- skip them all (fast, local; no IK timeouts)
                if not self._fast_ik(arm, contact - way * NEAR, quat, start, want=1):
                    tally['ik'] += 1
                    continue
                # The approach point: as far out as works -- the arm gets there,
                # the whole straight line in AND the contact solve from there --
                # down to --min-standoff (room for the cup to seat). One fixed
                # distance was sometimes unreachable, and then the line in
                # failed part-way ("only 64 % of the straight line", 2026-10-16).
                for k, standoff in enumerate(standoffs):
                    got = self._solve_standoff(arm, aim, label, axis, quat, way, contact,
                                               standoff, start, tally)
                    if got:
                        for g in got:
                            g['nearer'] = standoffs[k + 1:]
                        break
                # the first that flies: done (a whole ring searched first took up
                # to 30 s before anything was tried, 2026-10-29)
                got = sorted(got or [], key=lambda g: (not g['room'], g['cost']))
                plan = self._finish_first(arm, aim, origin, got, ring, tally, edge, late, start)
                if plan is not None:
                    return plan, None
        edge.sort(key=lambda p: -p['standoff'])          # the furthest out first
        if edge and getattr(args, 'edge', 'try') == 'adjust':
            return edge[0], None         # not flown (_checked_plan: the robot moves instead)
        for plan in edge:
            if late():
                break
            if plan['level']:                            # TOP DOWN: level, then turn up there
                _code, plan['trajectory'] = self._plan_path(arm, plan['level']['joints'])
            elif plan['standoff'] <= NEAR + 1e-6:
                plan['trajectory'] = self._plan_close(arm, plan)
            else:
                _code, plan['trajectory'] = self._plan_path(arm, plan['above'])
            if plan['trajectory'] is not None:
                return plan, None
            tally['path'] += 1
        how = 'from above' if self.top_down else 'from the front'
        if cut[0] and node.halt.is_set():
            return None, 'STOP: the reach check was cut short'
        if cut[0]:
            return None, (f'no way to pick it {how} found in {args.plan_budget:.0f} s '
                          f'(--plan-budget) - not from here')
        if self.top_down and args.tools[arm]['on'] and tally['path'] == 0:
            return None, (f'the wrist cannot point the tool down there, even leaned up to '
                          f'{min(args.vacuum_lean, 30):.0f} deg -- use the front approach')
        if tally['path'] == 0 and tally['line'] == 0:
            return None, f'out of reach {how} (no arm posture gets there)'
        if tally['line'] and not tally['path']:
            tried = self._standoffs()
            return None, (f'the straight line in {how} is blocked, or runs the wrist out of '
                          f'range part-way, from every approach point {100 * tried[0]:.0f} to '
                          f'{100 * tried[-1]:.0f} cm out'
                          + (f' ({self._notes_text()})' if self._notes_text() else '')
                          + (' -- try a point nearer the robot, or TOP DOWN '
                             'off' if self.top_down else ''))
        return None, ('no collision-free path to the approach point (something is in '
                      'the way)' if tally['path'] else 'not reachable')

    def measure_tip_now(self, arm, way=None):
        """Where the camera sees this arm's tip now (ctm/tip_vision.py): the
        colour picture now against the one captured with the arms away (the
        tool's outline: exact across the view), and the depth readings on the
        tool for the other sideways direction. `way`: the line in (default
        the tool's axis). The result dict, kept in self.tip_seen for the
        picture; None without a captured frame. Every one is saved for replay."""
        node = self.node
        if self.frame is None:
            return None
        node.settle(arm, node.arm_positions(arm), timeout=1.0)
        depth, last = node.averaged_depth(6)
        msg = node.fresh_color(timeout=1.5)
        _c, _d, info = node.latest()
        if msg is None or info is None:
            return {'ok': False, 'why': 'no camera frames'}
        color = decode_image(msg)
        frame_id = (last.header.frame_id if last is not None else '') or info.header.frame_id
        t_wo = node.lookup(BASE_FRAME, frame_id)
        tcp = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if t_wo is None or tcp is None:
            return {'ok': False, 'why': 'no tf for the camera or the tool'}
        axis = tcp[:3, 2]
        way = axis if way is None else np.asarray(way, float)
        tip_pred = tcp[:3, 3] + axis * node.args.tip_offsets[arm]
        if self.arm_models.has(arm):
            tip_pred = tip_pred + self.arm_models.tip_shift(arm, node.arm_positions(arm),
                                                            node.args.tip_offsets[arm])
        bg_color, bg_depth = self.frame[0], self.frame[1]
        fresh = getattr(self, 'tip_bg', None)
        if fresh and fresh.get('arm') == arm and time.monotonic() - fresh['when'] < 180.0 \
                and fresh['color'].shape == bg_color.shape:
            bg_color = fresh['color']                # this pick's own view without the arm
            if fresh.get('depth') is not None:
                bg_depth = fresh['depth']
        bg_depth = bg_depth if depth is not None and bg_depth is not None \
            and bg_depth.shape == depth.shape else None
        result = tip_vision.measure_tip_rgb(color, bg_color, info, t_wo, tip_pred, axis, way,
                                            depth=depth, depth_bg=bg_depth)
        result['pred'] = tip_pred
        result['arm'] = arm
        result['when'] = time.monotonic()
        self.tip_seen = result
        enc = lambda img: np.frombuffer(cv2.imencode('.png', img)[1].tobytes(), np.uint8)
        tip_vision.save_debug(arm, color=enc(color), bg_color=enc(bg_color),
                              depth=None if depth is None else depth.astype(np.float32),
                              background=None if bg_depth is None else bg_depth.astype(np.float32),
                              k=np.array(info.k), d=np.array(info.d), t_wo=t_wo,
                              tip_pred=tip_pred, axis=axis, way=way,
                              tip=result.get('tip'), why=result.get('why', ''))
        return result

    def _tip_vision_fix(self, arm, want, way, command, quat, label):
        """The camera's check of the tip (measure_tip_now): the sideways error
        between where it sees the tip and the line it must travel in on
        (through `want`, along `way`), moved out -- up to 3 times. The total
        shift (zero if it was already on the line), or None if the camera
        could not see the tip (then the arm model, as before)."""
        node, args = self.node, self.node.args
        self._view = (np.asarray(want, float), np.asarray(way, float))
        mode = getattr(args, 'tip_vision', 'log')
        if mode in (False, None, 'off') and self._learn_on():
            mode = 'on'                      # --tip-learn: look, move onto the line, remember
        if mode in (False, None, 'off') or self.frame is None or not self._camera_sees_tip():
            return None
        way = np.asarray(way, float) / np.linalg.norm(way)
        shift = np.zeros(3)
        self.vision_miss = None              # what is left after the last move, m
        if mode == 'log':
            # measure and keep (for tuning on the robot's own pictures), move nothing
            seen = self._trusted_seen(self.measure_tip_now(arm, way))
            if seen is not None and seen.get('ok'):
                self._learn_sample(arm, seen, way, label)
                err = np.asarray(seen['tip']) - np.asarray(want)
                lat = self._measured_part(seen, err - (err @ way) * way)
                self.say(f'{arm} arm: camera (log only) sees the tip {1000 * np.linalg.norm(lat):.1f}'
                         f' mm off the line at {label}: across {1000 * (lat @ seen["across"]):+.1f}'
                         f', other {1000 * (lat @ seen["other"]):+.1f} mm ({seen["other_from"]})')
            else:
                self.say(f'{arm} arm: camera (log only) at {label}: '
                         f'{(seen or {}).get("why", "no frame")}')
            return None
        prev_miss, last_lat = None, None
        for attempt in range(3):
            seen = self._trusted_seen(self.measure_tip_now(arm, way))
            if seen is None or not seen.get('ok'):
                why = (seen or {}).get('why', 'no frame')
                if attempt == 0:
                    learned = (getattr(self, 'cam_pred', None) or {}).get(arm)
                    self.say(f'{arm} arm: camera check at {label}: {why} - '
                             + ('using what it learned near here' if learned and learned['near']
                                else 'using the arm model'))
                    return None
                break
            if attempt == 0:
                self._learn_sample(arm, seen, way, label)
            err = np.asarray(seen['tip']) - np.asarray(want)
            lat = self._measured_part(seen, err - (err @ way) * way)
            miss = float(np.linalg.norm(lat))
            if prev_miss is not None and miss > prev_miss + 0.0005:
                # the move made it worse (a misreading either time): back to where it was
                self.say(f'{arm} arm: the camera\'s move made it worse ({1000 * prev_miss:.1f} -> '
                         f'{1000 * miss:.1f} mm); going back')
                shift = shift + last_lat
                if node.line_or_step(arm, command + shift, quat, f'{arm} back onto the line',
                                     speed=0.02) is None:
                    shift = shift - last_lat
                    self.vision_miss = miss
                else:
                    self.vision_miss = prev_miss
                return shift
            self.vision_miss = miss
            if miss > args.tip_vision_max:
                self.say(f'{arm} arm: the camera puts the tip {1000 * miss:.0f} mm off the line '
                         f'at {label} - too far to trust; using the arm model', True)
                return None if attempt == 0 else shift
            self.say(f'{arm} arm: camera sees the tip {1000 * miss:.1f} mm off the line at '
                     f'{label}' + ('; moving it on' if miss > args.tolerance else ''))
            if miss <= args.tolerance:
                break
            shift = shift - lat
            if node.line_or_step(arm, command + shift, quat, f'{arm} onto the line',
                              speed=0.02) is None:
                shift = shift + lat
                break
            prev_miss, last_lat = miss, lat
            self.vision_miss = None              # moved: unknown until measured again
        if self.vision_miss is None:             # the last move was not measured after
            seen = self._trusted_seen(self.measure_tip_now(arm, way))
            if seen is not None and seen.get('ok'):
                err = np.asarray(seen['tip']) - np.asarray(want)
                self.vision_miss = float(np.linalg.norm(self._measured_part(seen, err - (err @ way) * way)))
        return shift

    def _top_vision_fix(self, arm, aim, way, standoff, approach, quat, offset):
        """TOP DOWN, at the hover point: the gripper pieces face up -- read
        them, and so where the real tip is, and move it over the point. No
        model there: measured, sag and play and all. (shift for the targets
        that follow, offset) -- or None if the pieces are not read (then the
        arm model, as before)."""
        node = self.node
        boards = self.arm_models.pieces.get(arm)
        if not boards or self.frame is None:
            return None
        t_wo = node.lookup(BASE_FRAME, self.frame[3])
        if t_wo is None:
            return None
        want = np.asarray(aim, float) - way * standoff        # the tip, over the point
        shift = np.zeros(3)
        for attempt in range(3):
            node.settle(arm, node.arm_positions(arm), timeout=1.0)
            frames = []
            for _ in range(6):
                msg = node.fresh_color(timeout=1.0)
                if msg is not None:
                    frames.append(decode_image(msg))
            real = self.tip_from_pieces(arm, frames, boards, t_wo, self.frame[2])
            if real is None:
                if attempt == 0:
                    self.say(f'{arm} arm: pieces not seen above the box; using the arm model')
                    return None
                break
            err = real - want
            if np.linalg.norm(err) > 0.05:
                self.say(f'{arm} arm: the camera puts the tip {1000 * np.linalg.norm(err):.0f} mm '
                         f'off - too far to trust; using the arm model', True)
                return None if attempt == 0 else (shift, offset)
            self.say(f'{arm} arm: camera sees the tip {1000 * np.linalg.norm(err):.1f} mm from '
                     f'over the point' + ('; moving it over' if np.linalg.norm(err) > 0.0015
                                          else ''))
            if np.linalg.norm(err) <= 0.0015:
                break
            shift = shift - err
            if node.line_move(arm, approach + shift + offset, quat, f'{arm} over the point',
                              speed=0.02) is None:
                shift = shift + err
                break
        return shift, offset

    def _level_above(self, arm, aim, standoff, origin, down_q, down_tcp, down_quat):
        """TOP DOWN: the pose to fly to -- the tip `standoff` above the point,
        the tool level (pointing away from the camera, like a front touch),
        from which the wrist turns down in place (in 10 deg steps, the path
        checked). {'joints', 'tcp', 'quat', 'via'} or None.

        2026-11-26: kept only if the turn down ENDS ON down_q, the posture the
        reach check verified (TURN_SAME). The level joints are first those the
        turn reached going BACK from down_q (the same posture by construction),
        the IK answer seeded with down_q only after that -- alone, it put the arm
        in another posture ~3 rad away at the edge of reach (12:07, 12:13)."""
        node = self.node
        ray = np.asarray(aim, float) - np.asarray(origin, float)
        ray[2] = 0.0
        ray /= max(np.linalg.norm(ray), 1e-9)
        tip = np.asarray(aim, float) + np.array([0.0, 0.0, standoff])
        tcp = node.tcp_for_tip(tip, ray, arm)
        for roll in (0, 90, -90, 180):
            quat = quat_from_matrix(tool_frame_along(ray, math.radians(roll)))
            via = node.turn_steps(tcp, quat, down_tcp, down_quat)
            for q in self._level_starts(arm, tcp, quat, down_q, down_tcp, down_quat):
                fraction, _t, end = node.cartesian_plan(arm, down_tcp, down_quat,
                                                        start_joints=q, via=via)
                if fraction >= 0.98 and _posture_off(end, down_q) <= TURN_SAME:
                    return {'joints': q, 'tcp': tcp, 'quat': quat, 'via': via}
        return None

    def _level_starts(self, arm, tcp, quat, down_q, down_tcp, down_quat):
        """The level joints _level_above tries for one roll: where the wrist's turn
        UP from down_q ends (the whole turn solved, checked), then the IK answer
        seeded with down_q (as before 2026-11-26)."""
        node = self.node
        back = node.turn_steps(down_tcp, down_quat, tcp, quat)
        fraction, _t, q = node.cartesian_plan(arm, tcp, quat, start_joints=down_q, via=back)
        if fraction >= 0.999 and q is not None:
            yield [float(v) for v in q]
        q = node.solve_ik(arm, tcp, quat, down_q)
        if q is not None:
            yield q

    def vacuum(self, arm, on):
        """The vacuum: on before the cup goes in, off at the drop. The pick
        stack publishes it (<ns>/vacuum); app/vacuum_bridge.py switches the
        ESP32 relay from that."""
        return None

    def _weigh_held(self, arm, still_in, weigh_at):
        """After a press, held still where `still_in` was measured: is the box
        on the cup? True / False, or None if it cannot tell. Recorded in
        self.last_contact (held, held_g) for the pick check."""
        node, args = self.node, self.node.args
        verdict, grams, err = None, None, None
        after = node.still_torque(arm) if (still_in is not None and weigh_at) else None
        tip = node.fingertip(arm)
        tcp = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if after is not None and tip is not None and tcp is not None:
            depth = node.held[arm]['extents'][2] if arm in node.held else 0.025
            grams, err = node.held_grams(arm, still_in, after, tip + tcp[:3, 2] * depth / 2.0)
        min_g = getattr(args, 'held_min_g', 30.0)
        if grams is None:
            self.say(f'{arm} arm: could not weigh what the cup holds - the camera will tell')
        elif err > min_g:
            self.say(f'{arm} arm: the torques are too unsteady to weigh the box '
                     f'({grams:+.0f} +- {err:.0f} g) - the camera will tell')
        elif self.LIGHT_G <= grams < min_g:
            # an empty box weighs ~30 g, and the cup has read up to +13 g holding nothing
            # (2026-11-23): not "nothing" -- no press again on a box that may be on the
            # cup; the camera tells once the arm is back
            self.say(f'{arm} arm: {grams:.0f} +- {err:.0f} g on the cup - a light box or '
                     f'nothing; the camera will tell')
        else:
            verdict = grams >= min_g
            self.say(f'{arm} arm: ' + (f'the box is on the cup ({grams:.0f} +- {err:.0f} g)'
                                       if verdict else
                                       f'nothing on the cup ({grams:+.0f} +- {err:.0f} g)'),
                     not verdict)
        if self.last_contact is not None:
            self.last_contact.update(held=verdict,
                                     held_g=None if grams is None else round(grams, 1))
        return verdict

    def touch(self, arm, point, origin, scene=None):
        """Touch `point` with `arm`, then always try to bring the arm back --
        also when something failed part-way (an arm left out at the board,
        with every later move failing, was the "stuck" of 2026-10-07)."""
        want = TOOL_ARM.get(getattr(self, 'pick_tool', 'auto'))
        if want is not None and arm != want:         # the last guard: vacuum = left only
            self.say(f'{self.pick_tool} pick: only the {want} arm picks - the {arm} arm is '
                     f'not moved', True)
            self.last_contact = None
            return
        self.last_touch = None
        self.last_contact = None
        self.touch_moved = False                     # set once the arm leaves (finish_pick)
        if self.node.halt.is_set():
            self.say(f'{arm} arm: STOP is on - not moving', True)
            return
        # an approach point nearer than NEAR keeps the tool exempt from the
        # octomap for the whole touch (entered by _touch), until it is back
        self._exempt = contextlib.ExitStack()
        try:
            self._touch(arm, point, origin, scene)
        except Exception as exc:                     # noqa: BLE001 - shown in the window
            self.say(f'{arm} arm: touch failed ({exc}); bringing it back', True)
        finally:
            try:
                if self.last_touch is not None:
                    self.return_to_start()
            finally:
                self._exempt.close()
                if self.last_touch is None and arm not in self.node.held:
                    self.vacuum(arm, False)              # home, nothing on the cup

    def _carry(self, lt, holding):
        """(line speed m/s, joint velocity scaling or None) for the moves out:
        gentle while the box may be on the cup -- held, or pressed at all (it
        is held only when the box size is known; the vacuum grips without it).
        Full speed and acceleration yanked a held box into the boxes beside
        it (2026-10-30)."""
        args = self.node.args
        if holding or lt.get('pressed'):
            return (min(args.fast_line_speed, getattr(args, 'held_line_speed', 0.03)),
                    min(args.velocity, getattr(args, 'held_velocity', 0.4)))
        return args.fast_line_speed, None

    def return_to_start(self):
        """Back out along the tool axis (if near the surface), let the joints
        settle, then retrace the approach path to the starting posture --
        planning a way back only if that is not possible. Also the RETURN
        button (b). True once the arm is back."""
        node = self.node
        lt = self.last_touch
        if lt is None:
            self.say('nothing to return from: no arm is out')
            return True
        arm = lt['arm']
        holding = bool(lt.get('held')) and arm in node.held
        line_speed, _velocity = self._carry(lt, holding)
        # an approach point nearer than NEAR: the tool is near the box until it
        # is out -- exempt from the octomap till then (also on a later RETURN),
        # and not after: the way home and the held box are checked as usual
        close = lt.get('standoff', 1.0) <= NEAR + 1e-6
        smooth = lt.pop('smooth', None)                  # (once: a later RETURN goes step by step)
        if not lt['out'] and smooth is not None and not node.halt.is_set():
            got = self._smooth_return(arm, lt, holding, smooth)
            if got == 'home':
                lt['out'] = True
                exempt = getattr(self, '_exempt', None)
                if exempt is not None:
                    exempt.close()
                self._return_rest(arm, lt, holding, arrived=True)
                return self.last_touch is None
            if got is None and smooth.get('lift'):
                # nothing moved: the lift the one motion would have made, then step by step
                lt['out_to'] = np.asarray(lt['out_to'], float) + self._lift_after_touch(
                    arm, lt['quat'])
            elif got == 'part':
                lt['near_out'] = True                    # (never back toward the box from here)
                if self._out_by(arm, lt) >= self._box_need(arm, holding) - 0.005:
                    lt['out'] = True                     # the box is out of its spot already
        if not lt['out']:
            self.phase(f'{arm} back_out')
            self.say(f'{arm} arm: backing straight out')
            with (node.fingers_touching(arm) if close else contextlib.nullcontext()):
                if not lt.get('near_out') and 'out_short' in lt:
                    with node.fingers_touching(arm):     # still at the surface
                        if node.line_move(arm, lt['out_short'], lt['quat'],
                                          f'{arm} off the surface',
                                          speed=line_speed) is not None:
                            lt['near_out'] = True
                # a held box leaves the spot it came from straight along the tool,
                # where the octomap still has it: free of the map until it is out
                with (node.held_leaving(arm) if holding else contextlib.nullcontext()):
                    self._back_out(arm, lt, holding)
                    if close:                        # on out to CORRECT_AT: clear of the box
                        node.line_move(arm, lt['out_to'] - lt['way'] * max(
                            0.0, CORRECT_AT - lt['standoff']), lt['quat'],
                            f'{arm} clear of the box', speed=line_speed)
            if holding and _on(node.args, 'relook_after_lift', False):
                # the camera map still has the box where it was: with it on the
                # tool, every plan home started "in collision" and the arm stayed
                # out (2026-10-29). Taken again now, the arm and the held box are
                # masked out of it and the old spot is empty. Off by default since
                # 2026-11-23: taken with the arm still at the stack, it put voxels on
                # the arm and the box (+-3 cm LiDAR, an off-centre box) -- the way back
                # now lets the arm's own bodies through the map instead (_escape_map),
                # and the 2 s are saved
                self.say(f'{arm} arm: box lifted - the camera map again, without the box in '
                         f'its old spot')
                node.rebuild_octomap()
            lt['out'] = True
        exempt = getattr(self, '_exempt', None)
        if exempt is not None:
            exempt.close()                           # (the close approach's: the tool counted again)
        self._return_rest(arm, lt, holding)
        return self.last_touch is None

    # -- ONE motion back (2026-11-25) ------------------------------------------------------
    #
    # 2026-11-25 09:19:57-09:22:56: the press held the box, the straight line back out (at the
    # lifted height) solved 93 %, the planned "retreat" took 47 s, and then the box on the cup
    # (attached 125 x 125 x 54 mm -- the saved size, though the face seen was 72 x 53) stood
    # in the camera map: every plan home was refused and the arm stayed out, the vacuum on.
    # The user: "it needs to return the way it came and if it is holding an object it should
    # move back enough such that the object doesnt hit anywhere / this needs to be a smooth 1
    # motion operation". Now, after the last press: up off the box below, straight back along
    # the tool (the way it came in) until the box is out of its spot -- further, while the box
    # still stands in anything there -- then the way in backwards (checked with the box), or a
    # plan from that clear point; all ONE trajectory, one accelerate / cruise / decelerate.

    BOX_CLEAR_M = 0.03          # the box this far past its own depth out of its spot
    PULL_MORE = (0.0, 0.04, 0.08, 0.12)   # further out while the box still stands in something
    BRIDGE_MAX = 0.3            # rad: from the end of the line onto the way in, checked

    def _smooth_on(self):
        return _on(self.node.args, 'smooth_return', True) and not self.top_down

    def _box_need(self, arm, holding):
        """How far back from the contact the tool must be for the box on the cup to be out
        of its spot: its depth along the tool + BOX_CLEAR_M; NEAR with no box held."""
        held = self.node.held.get(arm) if holding else None
        try:
            return float(held['extents'][2]) + self.BOX_CLEAR_M
        except (TypeError, KeyError, IndexError):
            return NEAR

    def _out_by(self, arm, lt):
        """How far the tool is back from the contact along the way in, m (0 if unknown)."""
        here = self.node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        contact = lt.get('contact_tcp', lt.get('press_tcp'))
        if here is None or contact is None:
            return 0.0
        return float((np.asarray(contact, float) - here[:3, 3]) @ np.asarray(lt['way'], float))

    def _pull_line(self, arm, p0, lift, way, quat, need, ends=()):
        """The straight line back from the press, in two pieces. 1: up by `lift`, then back
        along the tool until the tool is `need` back (the box out of its spot) -- planned with
        this arm's hand, tool, held box and whatever of it stands in the camera map let
        through the map (the box's own spot, the face it pressed), the rest checked;
        unchecked if that does not solve (it is the line it came in on); taken short of its
        end if it gets `need` back. 2: on to the first of `ends` (points) that solves from
        there, everything counted, the box too -- none if none does. (names, q (N, 7),
        waypoints in the lift, waypoints in piece 1, how far back it got m) or None."""
        node = self.node
        names = arm_joints(arm)
        p0 = np.asarray(p0, float)
        target = p0 - way * need + lift
        via = [(p0 + lift, quat)] if np.any(lift) else None
        trap = node.octomap_trap(arm) if hasattr(node, 'octomap_trap') else None
        links = trap[0] if trap and not trap[1] else []

        def joints_of(traj):
            points = list(traj.joint_trajectory.points) if traj is not None else []
            if len(points) < 2:
                return None
            order = [list(traj.joint_trajectory.joint_names).index(n) for n in names]
            return np.array([[p.positions[i] for i in order] for p in points], float)

        q1 = pts = None
        for check in (True, False):
            exempt = (node.stuck_out(arm, links) if check and hasattr(node, 'stuck_out')
                      else contextlib.nullcontext())
            with exempt:
                fraction, traj, _final = node.cartesian_plan(arm, target, quat, check=check,
                                                             via=via)
            q = joints_of(traj)
            if q is None:
                continue
            pts = node.tool_points(arm, names, q)
            if pts is None:
                return None
            if fraction < 0.98 and float((p0 - pts[-1]) @ way) < need - 0.002:
                continue
            if np.any(lift) and not np.any(pts[:, 2] - p0[2] >= 0.95 * float(lift[2])):
                continue                                 # (the lift did not go)
            q1 = q
            break
        if q1 is None:
            return None
        n_lift = 0
        if np.any(lift):
            n_lift = int(np.nonzero(pts[:, 2] - p0[2] >= 0.95 * float(lift[2]))[0][0]) + 1
        q_line, end_pt = q1, pts[-1]
        for end in ends:
            end = np.asarray(end, float)
            if float(np.linalg.norm(end - end_pt)) < 0.002:
                break                                    # (there already)
            fraction, traj, _final = node.cartesian_plan(arm, end, quat, start_joints=list(q1[-1]),
                                                         check=True)
            q2 = joints_of(traj)
            if q2 is not None and fraction >= 0.98:
                q_line = np.vstack([q1, q2[1:]])
                end_pt = end
                break
        got = float((p0 - np.asarray(end_pt, float)) @ way)
        return names, q_line, n_lift, len(q1), got

    def _home_from(self, arm, lt, names, q_out, home, beyond):
        """The way home from q_out (the end of the line out), the box on the cup counted:
        the way it came in backwards when the line ends near its end (not `beyond` it) --
        onto it by a short, checked joint move -- else a plan from q_out. (q (N, 7) from
        q_out on, the trajectory its timing comes from, what it is) or (None, None, why)."""
        node = self.node
        traj = lt.get('trajectory')
        jt = traj.joint_trajectory if traj is not None else None
        why = None
        if jt is not None and len(jt.points) >= 2 and not beyond and not lt.get('level'):
            order = [list(jt.joint_names).index(n) for n in names]
            q_in = np.array([[p.positions[i] for i in order] for p in jt.points], float)
            gap = float(np.max(np.abs(q_in[-1] - np.asarray(q_out, float))))
            if gap <= self.BRIDGE_MAX:
                onto = node.segment_is_clear(arm, q_out, q_in[-1]) if gap > 0.002 else True
                path = node.path_is_clear(arm, traj) if onto is True else None
                if onto is True and path is True:
                    return q_in[::-1], traj, 'the way it came'
                why = ('the way it came is not clear with the box on the cup' if False in (onto, path)
                       else 'the way it came cannot be checked')
            else:
                why = f'the line ends {gap:.2f} rad off the way it came'
        code, plan = node.plan_joints(arm, home, self.node.args.velocity, start=list(q_out))
        pts = list(plan.joint_trajectory.points) if plan is not None else []
        if len(pts) >= 2:
            order = [list(plan.joint_trajectory.joint_names).index(n) for n in names]
            q_p = np.array([[p.positions[i] for i in order] for p in pts], float)
            q_p[0] = np.asarray(q_out, float)            # (the planner's start: where the line ends)
            return q_p, plan, ('planned from there' + (f' ({why})' if why else ''))
        return None, None, (why + '; ' if why else '') + f'no plan home from there (MoveIt {code})'

    def _smooth_return(self, arm, lt, holding, smooth):
        """ONE motion from the press back to where the pick started (see above). 'home' once
        there; 'part' if it moved but did not get there (stopped, a failed run); None if
        nothing moved (no such motion could be made: the caller goes step by step)."""
        node, args = self.node, self.node.args
        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if here is None or node.arm_positions(arm) is None:
            return None
        way = np.asarray(lt['way'], float)
        quat = lt['quat']
        p0 = here[:3, 3].copy()
        lt['press_tcp'] = p0.copy()                      # (how far out it got, if it stops)
        dz = float(_opt(args, 'lift_after_touch', 0.02)) if smooth.get('lift') else 0.0
        lift = np.array([0.0, 0.0, max(dz, 0.0)])
        base = max(float((p0 - np.asarray(lt['out_to'], float)) @ way), 0.0)  # to the approach
        need = self._box_need(arm, holding)
        home = self.return_target(arm, lt)
        if home is None:
            return None
        self.phase(f'{arm} return')
        why = None
        out_to = np.asarray(lt['out_to'], float)
        for more in self.PULL_MORE:
            dist = max(base, need) + more

            def ends(lift):
                # (first) back down onto the way it came in -- the approach point, the box
                # clear of its spot by then; else straight on at the lifted height. Further
                # out (more): straight on
                level = p0 - way * dist + lift
                return ([out_to, level] if more == 0.0 and base >= need + 0.005 and np.any(lift)
                        else [out_to] if more == 0.0 and base >= need + 0.005 else [level])
            line = self._pull_line(arm, p0, lift, way, quat, need, ends(lift))
            if line is None and np.any(lift):
                lift = np.zeros(3)                       # (no line up and out: straight out)
                line = self._pull_line(arm, p0, lift, way, quat, need, ends(lift))
            if line is None:
                why = f'no straight line {cm(need)} cm back along the tool'
                break
            names, q_line, n_lift, _n_out, got = line
            hits = node.state_contacts(arm, q_line[-1])
            if hits is None:
                why = 'MoveIt cannot check where the line out ends'
                break
            if hits:
                what = ', '.join(sorted({f'{a} / {b}' for a, b, *_ in hits})[:3])
                why = f'{cm(got)} cm out it still touches {what}'
                if got + 0.005 < dist:
                    break                                # (the line goes no further)
                continue                                 # further out
            q_rest, ref, how = self._home_from(arm, lt, names, q_line[-1], home,
                                               beyond=got > base + 0.01)
            if q_rest is None:
                why = how
                break
            q_all = np.vstack([q_line, q_rest[1:]])
            line_speed = float(_opt(args, 'held_line_speed', 0.03))
            boost = float(_opt(args, 'line_boost', 2.0))
            v_out = min(line_speed * boost, float(_opt(args, 'line_speed_max', 0.16)))
            a_out = float(_opt(args, 'held_line_accel', 0.12))
            zones = ([(n_lift, 0.01 * boost, a_out)] if n_lift else []) + \
                [(len(q_line), v_out, a_out)]
            limits = node.ref_limits(ref.joint_trajectory,
                                     float(_opt(args, 'held_joint_speed', 0.7)),
                                     float(_opt(args, 'held_joint_accel', 0.16)))
            if limits is None:                           # (no timing to go by: gently)
                limits = (np.full(len(names), 0.5), np.full(len(names), 0.4))
            jt = node.path_trajectory(arm, names, q_all, zones, limits)
            if jt is None:
                why = 'its timing could not be made'
                break
            seconds = jt.points[-1].time_from_start.sec + jt.points[-1].time_from_start.nanosec * 1e-9
            self.say(f'{arm} arm: back in one motion ({seconds:.1f} s) - '
                     + (f'up {1000 * lift[2]:.0f} mm, ' if np.any(lift) else '')
                     + f'{cm(got)} cm straight out'
                     + (f' (the box clear of its spot: {cm(need)} cm)' if holding else '')
                     + f', then {how}')
            self.on_returning(arm, lt, holding)
            ok, stopped = node.run_joint_trajectory(jt, f'{arm} return (one motion)')
            if ok and not stopped:
                return 'home'
            self.say(f'{arm} arm: the one motion back did not complete - on from where it is',
                     True)
            return 'part'
        self.say(f'{arm} arm: no one-motion way back ({why}) - step by step', True)
        return None

    def _back_out(self, arm, lt, holding):
        node = self.node
        line_speed, velocity = self._carry(lt, holding)
        if node.line_move(arm, lt['out_to'], lt['quat'], f'{arm} out',
                          speed=line_speed) is None:
            # MoveIt may see this pose as colliding (TEACH nudges once put
            # the left forearm against the camera model): then every checked
            # move fails. The way out is the line it came in on, unchecked.
            self.say(f'{arm} arm: backing out along the way in (model says this pose '
                     f'touches something)')
            if node.line_move(arm, lt['out_to'], lt['quat'], f'{arm} out (unchecked)',
                              speed=line_speed, check=False) is None:
                node.move_joints(arm, lt['above'], f'{arm} retreat', velocity=velocity,
                                 via_home=False)
        if holding:
            # all of the box out of its old spot: the tool backed off the
            # contact by at least the box's length along it, plus 3 cm
            along = node.held[arm]['extents'][2] + 0.03
            clear = lt['contact_tcp'] - lt['way'] * along
            here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
            if here is None or (lt['contact_tcp'] - here[:3, 3]) @ lt['way'] < along - 0.005:
                self.phase(f'{arm} box_clear')
                self.say(f'{arm} arm: lifting the box clear ({100 * along:.0f} cm off the '
                         f'contact)')
                if node.line_move(arm, clear, lt['quat'], f'{arm} box clear',
                                  speed=line_speed) is None:
                    self.say(f'{arm} arm: could not take the box further out along the '
                             f'tool; the planners may see it in its old spot', True)

    def _go_home(self, arm, lt, holding, velocity, slow):
        """_return_rest's way back, step by step: from out at the approach to the start
        posture (retraced, planned, out of the map). (back, home)."""
        node = self.node
        self.on_returning(arm, lt, holding)
        lvl = lt.get('level')
        # plans and the straight lines up there start from where it is: still first.
        # The retrace leads in onto its path from wherever the arm is -- the 1.5 s
        # wait before it was only standing still (2026-11-05): 0.3 s; 0.8 s with a
        # box maybe on the cup (it starts gently, not while the arm still moves)
        node.settle(arm, lt['above'], timeout=1.5 if lvl is not None and lt.get('turned')
                    else 0.8 if (holding or lt.get('pressed')) else 0.3)
        if lvl is not None and lt.get('turned') and (holding or lt.get('pressed')) and \
                self._to_top_pre_pick(arm, velocity):
            lt['turned'] = False
            lt['top_carry'] = True                   # at pre_pick_top: on to the drop
        if lvl is not None and lt.get('turned'):
            # TOP DOWN: the tool level again, up there, before retracing the
            # (level) way it came
            self.phase(f'{arm} turn_level')
            self.say(f'{arm} arm: turning the tool level')
            turn = lambda: (node.line_move(arm, lvl['tcp'], lvl['quat'], f'{arm} turn level',
                                           speed=0.02,
                                           via=[(p, q) for p, q in reversed(lvl['via'])],
                                           length=0.05) is not None
                            or node.move_joints(arm, lvl['joints'], f'{arm} turn level',
                                                velocity=velocity, via_home=False))
            if not turn() and holding:
                # up here, above the stack: the held box may pass through the map
                self.say(f'{arm} arm: turning level with the box let through the camera map')
                with node.held_leaving(arm):
                    turn()
            lt['turned'] = False
            node.settle(arm, lvl['joints'], timeout=1.5)
        # Back to pre_pick the way it came (retrace; planned if that fails) ...
        # With a box held, only if that way is clear of everything WITH the
        # box: the way in was checked without it. (From pre_pick_top: on to
        # the drop as it is.)
        back = bool(lt.get('top_carry'))
        if not back:
            self.phase(f'{arm} return')
        clear = node.path_is_clear(arm, lt['trajectory']) if holding and not back else True
        tried = False
        if back:
            pass
        elif clear:
            self.say(f'{arm} arm: returning the way it came')
            back = node.retrace(arm, lt['trajectory'], f'{arm} return', scale=slow)
            tried = True
        # standing in the map (voxels on the arm or the box it holds: "starts in
        # collision"): straight back the way it came, those let through -- before any
        # planning, which MoveIt refuses from there (2026-11-23 10:25:04-14: 10 s of it)
        if not back and not node.halt.is_set():
            back = self._escape_map(arm, lt, slow, velocity, self.return_target(arm, lt))
        if not back and not node.halt.is_set():
            # (retrace leads in onto its path only within --lead-in-max, checked:
            # further off, or not clear -- planned from here, 2026-11-17 review)
            self.say(f'{arm} arm: ' + ('not near enough the way it came' if tried else
                                       'the way in is too tight with the box')
                     + ' - planning a way back')
        home = self.return_target(arm, lt)           # (nominal pre_pick when near it, 2026-11-17)
        if not back:
            node.settle(arm, lt['start'], timeout=1.0)
            back = node.move_joints(arm, home, f'{arm} return', velocity=velocity,
                                    via_home=False)
        if not back and holding:
            # never left out with a box: the way it came in, backwards -- checked WITH
            # the box. (Until 2026-11-24 with the box let through the map: the arm's path
            # is known clear, but the box on the cup sweeps more than the arm did -- it
            # hangs below the tool -- and a box on the cup hit the table, the user.)
            self.say(f'{arm} arm: no planned way home with the box - retracing the way in '
                     f'(the box kept clear of the map)', True)
            back = node.retrace(arm, lt['trajectory'], f'{arm} return (retrace)',
                                scale=slow) or \
                node.move_joints(arm, home, f'{arm} return', velocity=velocity,
                                 via_home=False)
        # Standing in the map itself (voxels on the arm or the box it holds -- every plan
        # home "starts in collision"): back the way it came with those let through
        # (2026-11-23: refused 3 x 2 tries and every RETURN, the arm out at the top row)
        if not back and not node.halt.is_set():
            back = self._escape_map(arm, lt, slow, velocity, home)
        # Still no way home: again by itself -- via the home posture, then with a held
        # box let through the map -- not left waiting for RETURN (2026-11-20, the user:
        # "i dont want it to be stuck or remain paused unable to return back home")
        for again in range(1, self.HOME_RETRIES + 1):
            if back or node.halt.is_set():
                break
            self.say(f'{arm} arm: no way home yet - trying again by itself ({again}/'
                     f'{self.HOME_RETRIES})', True)
            time.sleep(1.0)
            back = node.move_joints(arm, home, f'{arm} return (again)', velocity=velocity,
                                    via_home=True)
            # (no second try "with the box let through the map" any more, 2026-11-24: the
            # box on the cup hit the table. The box's own spot is cut out of the map now
            # -- robot/octomap_gater.py exclude_box -- so it does not stand in it.)
        return back, home

    def _return_rest(self, arm, lt, holding, arrived=False):
        """From out at the approach: back to pre_pick, the drop, pre_pick. A FRONT
        pick goes back the way it came (the tool as it is at pre_pick). A TOP pick
        with the box maybe on the cup goes to pre_pick_top instead -- near
        pre_pick, the tool still pointing down -- and on to the drop from there
        (2026-11-04: turning the tool level with the box on it swung it about);
        without one, the tool is turned level and the way back retraced. Clears
        self.last_touch once back."""
        node, args = self.node, self.node.args
        _line_speed, velocity = self._carry(lt, holding)
        slow = velocity or 1.0                       # the retrace: as much slower
        if arrived:
            # (the one motion back is there already, 2026-11-25)
            back, home = True, self.return_target(arm, lt)
        else:
            back, home = self._go_home(arm, lt, holding, velocity, slow)
        # ... then straight on to the drop pose, hold, and back to pre_pick.
        drop = self.pose(arm, 'drop_state') if args.drop_hold >= 0 else None
        # Did the box go with the cup? The camera on its spot, the arm back out of the
        # picture (2026-11-20: the cup's weighing said "nothing" three times with the
        # box on it -- a FRONT-picked box still rests on the one below while weighed)
        seen = None
        if back and drop is not None and not lt.get('dropped') and lt.get('spot') is not None \
                and (lt.get('pressed') or lt.get('held') or arm in node.held):
            seen, text = self._spot_check(lt['spot'])
            self.say(f'{arm} arm: the camera - {text}')
            if self.last_contact is not None:
                self.last_contact['spot_left'] = seen
        if self.last_contact is not None:
            self.last_contact.setdefault('spot_left', seen)   # (None: no look -- said at once)
        weighed = (self.last_contact or {}).get('held')
        if seen is True and weighed is False:
            self.say(f'{arm} arm: the box left its spot though the cup weighed nothing - it is '
                     f'taken to the drop')
        # nothing to take there: no box held and the cup never pressed, or the camera sees
        # the box still in its spot (and the cup did not weigh it) -- straight back to
        # pre_pick (2026-11-17: the empty round trip to the drop cost ~6 s). The weighing
        # alone never skips the drop: it misses boxes on the cup
        still_there = seen is False and weighed is not True
        empty = (not (arm in node.held or lt.get('held') or lt.get('pressed')) or still_there) \
            and _on(args, 'skip_empty_drop', True)
        # the drop pose would collide (x 87-152 cm, or it is in something now): let go
        # at pre_pick -- asked once, before the moves (2026-11-19: the hand was in the
        # height box at x 84.5 and cuMotion tried 3 x 11 s, OMPL once, then gave up)
        blocked = None
        if back and drop is not None and not lt.get('dropped') and not empty:
            blocked = self._drop_blocked(arm, drop)
        if back and drop is not None and not lt.get('dropped') and empty:
            lt['dropped'] = True
            if still_there:
                self.say(f'{arm} arm: the box is still in its spot - nothing to take to the drop')
                if arm in node.held:
                    node.detach_held(arm)            # (the vacuum goes off once home)
            if not self._at_goal(arm, home):
                self.phase(f'{arm} to_pre_pick')
                self.say(f'{arm} arm: nothing on the cup - back to pre_pick (no drop)')
                back = self._leg(arm, 'to_rest', home, f'{arm} return',
                                 start=self._commanded(arm), start_name='measured')
        elif back and drop is not None and not lt.get('dropped') and blocked is not None:
            # the drop pose would collide: let go at pre_pick instead
            lt['dropped'] = True
            self.say(f'{arm} arm: {blocked} - the drop pose would collide; letting go at '
                     f'pre_pick instead')
            if not self._at_goal(arm, home):
                self.phase(f'{arm} to_pre_pick')
                back = self._leg(arm, 'to_rest', home, f'{arm} return',
                                 start=self._commanded(arm), start_name='measured')
            if back:
                self.phase(f'{arm} drop')
                self.say(f'{arm} arm: at pre_pick; letting go, holding {max(args.drop_hold, 0):g} s')
                self.vacuum(arm, False)                  # let go of the box
                time.sleep(max(args.drop_hold, 0.0))
                if arm in node.held:
                    node.detach_held(arm)
                    self.say(f'{arm} arm: box let go at pre_pick - out of the planners')
                self.on_dropped(arm)
            else:
                self.say(f'{arm} arm: could not get to pre_pick to let go - the box is still on '
                         f'the cup', True)
        elif back and drop is not None and not lt.get('dropped'):
            lt['dropped'] = True                     # once per touch, also after a RETURN
            self.phase(f'{arm} to_drop')
            self.say(f'{arm} arm: to the drop pose')
            # planned from the pose it is sent back to (nominal pre_pick when near
            # it): the same start every pick, so the stored leg is used again
            let_go_home = False
            if self._leg(arm, 'to_drop', drop, f'{arm} to drop', self._drop_velocity(velocity),
                         start=home, start_name=self._pose_name(arm, home), fallback=False):
                self.phase(f'{arm} drop')
                self.say(f'{arm} arm: at the drop pose; holding {args.drop_hold:g} s')
                self.vacuum(arm, False)                  # let go of the box
                time.sleep(args.drop_hold)
                if arm in node.held:
                    node.detach_held(arm)
                    self.say(f'{arm} arm: box dropped - out of the planners')
                self.on_dropped(arm)
            else:
                # (2026-11-20: not left hanging on the cup at pre_pick -- it let go there)
                self.say(f'{arm} arm: could not reach the drop pose - letting go at pre_pick',
                         True)
                let_go_home = True
            self.phase(f'{arm} to_pre_pick')
            self.say(f'{arm} arm: back to pre_pick')
            back = self._leg(arm, 'from_drop', home, f'{arm} return',
                             start=drop, start_name='drop_state')
            if back and let_go_home:
                self.phase(f'{arm} drop')
                self.vacuum(arm, False)
                time.sleep(max(args.drop_hold, 0.0))
                if arm in node.held:
                    node.detach_held(arm)
                    self.say(f'{arm} arm: box let go at pre_pick - out of the planners')
                self.on_dropped(arm)
        elif back and lt.get('top_carry'):
            # at pre_pick_top with no drop pose (or past it already): on to pre_pick
            self.phase(f'{arm} to_pre_pick')
            self.say(f'{arm} arm: from pre_pick_top back to pre_pick')
            back = node.move_joints(arm, home, f'{arm} return', velocity=velocity,
                                    via_home=False)
        if back and arm in node.held and drop is None:
            # no drop pose: the box goes where the system takes it from pre_pick
            node.detach_held(arm)
            self.say(f'{arm} arm: back at pre_pick with the box; released from the planners')
        if back:
            self.last_touch = None
            self.phase(f'{arm} done')
            return
        self.say(f'{arm} arm: could not get back to the start posture -- press RETURN (b) to '
                 f'try again', True)

    HOME_RETRIES = 2            # more tries home by itself before it waits for RETURN
    LIGHT_G = 12.0              # g: from here to --held-min-g "a light box or nothing"
    SPOT_GONE_M = 0.03          # the spot this much farther (or no reading): the box left it
    SPOT_SAME_M = 0.015         # ... within this: still there
    SPOT_SHARE = 0.6            # of the spot's pixels, to say either
    SPOT_MIN_PX = 150

    def _spot_ref(self, point):
        """The box's spot as the camera sees it now, the arm away: its pixels within
        ~a third of the face of `point` and on the face (depth within 3 cm of the
        point's), and a median of 3 depth frames. None if it cannot be had."""
        node = self.node
        try:
            _c, _d, info = node.latest()
            optical = info.header.frame_id if info is not None else None
            t_wo = node.lookup(BASE_FRAME, optical) if optical else None
            if t_wo is None or not info.width:
                return None
            depth, _last = node.averaged_depth(3)
            if depth is None:
                return None
            self._spot_depth = (depth, time.monotonic())     # (the tip check's background too)
            p = np.asarray(point, float).reshape(3)
            z = float((np.linalg.inv(t_wo) @ np.r_[p, 1.0])[2])
            if z <= 0.15:
                return None
            u, v = project([p], t_wo, info)[0]
            face = getattr(node, 'pick_face_mm', None)
            radius = min(max(0.35 * (face or 85.0) / 1000.0, 0.02), 0.05)
            r_px = float(info.k[0]) * radius / z
            h, w = depth.shape
            yy, xx = np.ogrid[:h, :w]
            mask = ((xx - u) ** 2 + (yy - v) ** 2 <= r_px ** 2) & (depth > 0.15) & \
                (np.abs(depth - z) <= 0.03)
            if int(mask.sum()) < self.SPOT_MIN_PX:
                return None
            # how deep the box is along the tool: what is behind it shows that much farther
            size = getattr(node, 'object_size', None) or getattr(node, 'pick_size', None)
            try:
                deep = float(size['hwd'][2]) if size else None
            except (KeyError, IndexError, TypeError, ValueError):
                deep = None
            return {'mask': mask, 'depth': depth, 'n': int(mask.sum()), 'box_depth': deep}
        except Exception:                            # noqa: BLE001 - no camera check, as before
            return None

    def _spot_check(self, ref):
        """The box's spot again, the arm back out of the picture: (False, text) it is
        still there -- not taken; (True, text) it left -- on the cup (or fell); (None,
        text) cannot tell (no frames; something in front of it -- the arm, a box on
        the cup)."""
        try:
            depth, _last = self.node.averaged_depth(3)
        except Exception:                            # noqa: BLE001
            depth = None
        if depth is None or ref is None or depth.shape != ref['depth'].shape:
            return None, 'no depth frames to check the box\'s spot'
        m = ref['mask']
        d0, d1 = ref['depth'][m], depth[m]
        # a thin box leaves only its depth behind it (2026-11-23: a 20 mm box, "cannot tell",
        # 0 % emptied / 11 % unchanged with 3 cm / 1.5 cm): the thresholds scale with it
        deep = ref.get('box_depth')
        gone_m, same_m = self.SPOT_GONE_M, self.SPOT_SAME_M
        if deep:
            gone_m = min(max(0.6 * deep, 0.008), self.SPOT_GONE_M)
            same_m = min(max(0.4 * deep, 0.005), self.SPOT_SAME_M)
        gone = float(np.mean((d1 <= 0.15) | (d1 - d0 > gone_m)))
        same = float(np.mean((d1 > 0.15) & (np.abs(d1 - d0) <= same_m)))
        front = float(np.mean((d1 > 0.15) & (d0 - d1 > self.SPOT_GONE_M)))
        text = (f'{100 * gone:.0f} % of the box\'s spot emptied, {100 * same:.0f} % unchanged'
                + (f', {100 * front:.0f} % hidden by something in front' if front >= 0.1 else ''))
        if same >= self.SPOT_SHARE:
            return False, f'the box is still in its spot ({text})'
        if gone >= self.SPOT_SHARE:
            return True, f'the box left its spot ({text})'
        return None, f'cannot tell ({text})'

    def _lift_after_touch(self, arm, quat):
        """Straight up by --lift-after-touch with the box on the cup, before it is pulled
        out: off the box it stands on, so that one (and what is on it) is not dragged
        along. The hand, tool and box are at the face, in its voxels: let through the
        map for this move only. The back-out then runs at that height. Returns the lift
        (world vector, m) -- zeros if off or it did not go."""
        node, args = self.node, self.node.args
        dz = float(_opt(args, 'lift_after_touch', 0.02))
        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if dz <= 0.0 or here is None or node.halt.is_set():
            return np.zeros(3)
        lift = np.array([0.0, 0.0, dz])
        trap = node.octomap_trap(arm) if hasattr(node, 'octomap_trap') else None
        links = trap[0] if trap and not trap[1] else []
        exempt = node.stuck_out(arm, links) if hasattr(node, 'stuck_out') else contextlib.nullcontext()
        self.phase(f'{arm} lift')
        with exempt:
            went = node.line_move(arm, here[:3, 3] + lift, quat, f'{arm} lift', speed=0.01)
        if went is None:
            self.say(f'{arm} arm: could not lift the box {1000 * dz:.0f} mm (no straight line up '
                     f'from here) - backing out as it is')
            return np.zeros(3)
        node.settle(arm, went, timeout=0.6)          # up for real before anything pulls it out
        self.say(f'{arm} arm: lifted the box {1000 * dz:.0f} mm off what it stood on')
        if self.last_touch is not None and 'out_short' in self.last_touch:
            self.last_touch['out_short'] = self.last_touch['out_short'] + lift
        return lift

    def _escape_map(self, arm, lt, slow, velocity, home):
        """The arm stands in the camera map -- only this arm's own bodies against
        <octomap>, nothing else: the way in backwards, then a planned way home, with
        exactly those (and the hand, fingers, tool, held box) let through the map.
        The way in is space the arm has just come through. True once home."""
        node = self.node
        trap = node.octomap_trap(arm) if hasattr(node, 'octomap_trap') else None
        if not trap:
            return False
        links, others = trap
        if not links or others:
            if others:
                self.say(f'{arm} arm: no way home - it touches '
                         + ', '.join(sorted({f'{a} / {b}' for a, b in others})[:3]), True)
            return False
        # the box on the cup is never let through the map on the way home (2026-11-24: a
        # box on the cup hit the table, the user) -- only on the straight line out of its
        # own spot (held_leaving), which is cut out of the map besides
        holding = arm in node.held
        if holding and held_id(arm) in links:
            # never left out with the box (2026-11-25: 3 minutes out, the vacuum on): further
            # out along the way it came in until the box stands clear, then home from there
            if self._pull_clear(arm, lt):
                back = node.move_joints(arm, home, f'{arm} return (the box clear)',
                                        velocity=velocity, via_home=True)
                if back:
                    self.say(f'{arm} arm: out with the box clear - home')
                return back
            self.say(f'{arm} arm: the box on the cup stands in the camera map, and further out '
                     f'along the tool it still does - it is not let through it on the way home; '
                     f'RETURN once the way is clear, or take the box off the cup', True)
            return False
        short = ', '.join(n.replace(f'openarm_{arm}_', '') for n in links)
        self.say(f'{arm} arm: it stands in the camera map ({short} in its voxels - the map\'s '
                 f'copy of the arm) - back the way it came, those let through'
                 + (' (the box on the cup kept clear)' if holding else ''), True)
        with node.stuck_out(arm, links, held=not holding):
            back = node.retrace(arm, lt['trajectory'], f'{arm} return (the way in, map let '
                                f'through)', scale=slow)
            if not back and not node.halt.is_set():
                back = node.move_joints(arm, home, f'{arm} return (map let through)',
                                        velocity=velocity, via_home=False)
        if back:
            self.say(f'{arm} arm: out of it - home')
        return back

    def _pull_clear(self, arm, lt):
        """The box on the cup stands in the map out here: straight further out along the
        tool (the way it came in, backwards) by the first of PULL_MORE[1:] that ends with
        the box -- and the arm -- clear of everything, the box let through the map on the
        line only (it starts in it). True once out there."""
        node = self.node
        if lt.get('way') is None or lt.get('quat') is None or not all(
                hasattr(node, f) for f in ('lookup', 'cartesian_plan', 'state_contacts')):
            return False
        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        if here is None:
            return False
        way = np.asarray(lt['way'], float)
        trap = node.octomap_trap(arm) if hasattr(node, 'octomap_trap') else None
        links = trap[0] if trap and not trap[1] else []
        for more in self.PULL_MORE[1:]:
            target = here[:3, 3] - way * more
            with node.stuck_out(arm, links):
                fraction, traj, final = node.cartesian_plan(arm, target, lt['quat'], check=True)
            if traj is None or fraction < 0.98 or final is None:
                break                                    # (no further along the tool)
            if node.state_contacts(arm, final) != []:
                continue                                 # still in something there: further
            self.say(f'{arm} arm: the box on the cup stands in the camera map - {cm(more)} cm '
                     f'further out along the tool, where it is clear')
            wanted = node.profile_line(arm, traj, more, float(_opt(node.args, 'held_line_speed',
                                                                   0.03)))
            ok, stopped = node.execute(traj, f'{arm} box clear (further out)', timeout=wanted + 20.0)
            return bool(ok and not stopped)
        return False

    def _drop_blocked(self, arm=None, drop=None):
        """Why the drop pose would collide, or None: x (cm) within --no-drop-x (the box
        under the arms that high), or the drop pose in something in the planning scene
        now (the robot, its tool and the held box as they are) -- MoveIt's own check.
        No fresh x, or MoveIt cannot say: None (the drop pose as usual)."""
        node, args = self.node, self.node.args
        rng = getattr(args, 'no_drop_x', None)
        get = getattr(node, 'vertical_x', None)
        if rng and len(rng) == 2 and get is not None:
            lo, hi = float(rng[0]), float(rng[1])
            x = get()
            if x is not None and hi > lo and lo <= x <= hi:
                return f'x {x:.1f} cm'
        if arm is not None and drop is not None and hasattr(node, 'state_contacts'):
            try:
                hits = node.state_contacts(arm, drop)
            except Exception:                        # noqa: BLE001 - cannot say: as usual
                hits = None
            if hits:
                what = sorted({f'{a} / {b}' for a, b, *_ in hits})
                return 'the drop pose is in collision (' + ', '.join(what[:3]) + ')'
        return None

    def on_returning(self, arm, lt, holding):
        """Called once the arm is out of the box and on its way back (pre_pick,
        the drop, pre_pick): PICK ALL looks ahead from here (web_gui.py)."""

    def on_dropped(self, arm):
        """Called once the box was let go at the drop pose (the vacuum off, held
        --drop-hold): nothing on the cup any more (web_gui.py's look-ahead)."""

    LEG_END_TOL = 0.03                               # rad: a stored leg ends near enough its goal

    def _leg(self, arm, key, goal, label, velocity=None, start=None, start_name=None,
             fallback=True):
        """A joint move made every pick between the same poses (pre_pick -> the drop
        -> pre_pick): planned once and stored, then flown again. Planning it every
        time cost 1.2-1.6 s per leg (2026-11-05). True once there.

        2026-11-17: stored per (arm, key, velocity, start_name) and planned FROM
        `start` -- the pose the arm was sent to (pre_pick, the drop), not where it
        happens to stand -- so the next pick's leg is the same plan. Flown from
        where the arm is with execute(lead=True): onto its start by a short,
        collision-checked lead-in, at most --lead-in-max (the arm stops 70-114
        mrad off a commanded pose; the old reuse needed it within 0.06 rad of
        the stored start and the stored end within 0.03 of the measured start,
        and was rarely taken). Reused when the arm is within --lead-in-max of
        its start, it ends within LEG_END_TOL of `goal` and it is clear in the
        planning scene now (the held box, the map, the walls). A fresh plan is
        led in the same way. Failing both, move_joints as before."""
        node, args = self.node, self.node.args
        lead_max = min(float(_opt(args, 'lead_in_max', 0.10)), 0.10)
        legs = self.__dict__.setdefault('_legs', {})
        names = arm_joints(arm)
        here = node.arm_positions(arm)
        if start is not None and (here is None or
                                  np.max(np.abs(np.subtract(here, start))) > lead_max):
            start = None                             # not near it: from where it is
        if start is None:
            start_name = 'measured'
        store = (arm, key, velocity, start_name)
        got = legs.get(store)
        if got is not None and here is not None and not node.halt.is_set():
            traj, t_start, end = got
            if (np.max(np.abs(np.subtract(here, t_start))) <= lead_max
                    and np.max(np.abs(np.subtract(goal, end))) <= self.LEG_END_TOL
                    and node.path_is_clear(arm, traj) is True):
                ok, _ = node.execute(copy.deepcopy(traj), f'{label} (stored path)', lead=True)
                if ok:
                    self._arrived_at(arm, end, goal)
                    return True
                if node.halt.is_set():
                    return False
        if node.halt.is_set():
            return False
        _code, traj = node.plan_joints(arm, goal, velocity=velocity, start=start)
        if traj is not None and traj.joint_trajectory.points and arm in node.held and \
                node.path_is_clear(arm, traj) is not True:
            # with a box on the tool: flown only if clear WITH it, as a stored leg is
            # (2026-11-17 review: a plan from `start` that fell back to OMPL was planned
            # without the attached box -- robot.py _joint_goal keeps it now as well)
            node.get_logger().warn(f'{label}: the planned leg is not clear with the box held - '
                                   f'planned again from where the arm is')
            traj = None
        if traj is not None and traj.joint_trajectory.points:
            kept = copy.deepcopy(traj)
            ok, _ = node.execute(traj, label, lead=True)
            if ok:
                jt = kept.joint_trajectory
                first = dict(zip(jt.joint_names, jt.points[0].positions))
                last = dict(zip(jt.joint_names, jt.points[-1].positions))
                if all(n in first and n in last for n in names):
                    legs[store] = (kept, [first[n] for n in names], [last[n] for n in names])
                    self._arrived_at(arm, [last[n] for n in names], goal)
                return True
            if node.halt.is_set():
                return False
        if not fallback:
            # (the drop leg, 2026-11-20: move_joints' retries took ~58 s on a goal it
            # could not reach, the box hanging on the cup the while)
            node.get_logger().warn(f'{label}: no plan - not retried')
            return False
        return node.move_joints(arm, goal, label, velocity=velocity, via_home=False)

    def _arrived_at(self, arm, end, goal):
        """A leg ended within the planner's goal tolerance of `goal`: the pose itself
        is what the arm was sent to (node.last_goal), as move_joints records it --
        so pick mode is told from the pose, not from a leg that ended 3-9 mrad off it
        (2026-11-17 review: an OMPL or reused leg then made PICK ALL re-move both
        arms to pre_pick, 3.2 s)."""
        last_goal = getattr(self.node, 'last_goal', None)
        if not isinstance(last_goal, dict) or end is None or goal is None:
            return
        if len(end) == len(goal) and \
                float(np.max(np.abs(np.subtract(end, goal)))) <= LEG_GOAL_SAME:
            last_goal[arm] = [float(v) for v in goal]

    def return_target(self, arm, lt):
        """Where a pick brings the arm back to (2026-11-17): the nominal
        pre_pick_state when the pick started within RETURN_NEAR of it and
        --return-to is nominal; else the posture it started from, as before.
        Coming back to the measured start (sagged a little each time) made the
        rest posture drift, and every PICK ALL round then re-moved both arms to
        pre_pick, 3.2 s. Public: web_gui.py's look-ahead plans from it."""
        start = (lt or {}).get('start')
        if str(_opt(self.node.args, 'return_to', 'nominal')).lower() != 'nominal':
            return start
        pre = self.pose(arm, 'pre_pick_state') if hasattr(self, 'pose') else None
        if pre is None or start is None or len(pre) != len(start):
            return start
        if float(np.max(np.abs(np.subtract(start, pre)))) <= RETURN_NEAR:
            return [float(v) for v in pre]
        return start

    def _commanded(self, arm):
        """The pose the arm was last sent to and holds (node.last_goal), or None."""
        goal = (getattr(self.node, 'last_goal', None) or {}).get(arm)
        return None if goal is None else [float(v) for v in goal]

    def _at_goal(self, arm, pose):
        """Is the arm at `pose` already: last sent exactly there (and not moved off
        it since), or -- without node.last_goal -- measured within 2 mrad."""
        if pose is None:
            return False
        goal = self._commanded(arm)
        if goal is not None:
            return float(np.max(np.abs(np.subtract(goal, pose)))) <= SAME_POSE
        here = self.node.arm_positions(arm)
        return here is not None and float(np.max(np.abs(np.subtract(here, pose)))) <= 0.002

    def _pose_name(self, arm, joints):
        """'pre_pick_state' if `joints` is that pose, else 'measured' (a stored leg's key)."""
        pre = self.pose(arm, 'pre_pick_state') if hasattr(self, 'pose') else None
        if pre is not None and joints is not None and len(pre) == len(joints) and \
                float(np.max(np.abs(np.subtract(joints, pre)))) <= SAME_POSE:
            return 'pre_pick_state'
        return 'measured'

    def _drop_velocity(self, velocity):
        """The move to the drop pose starts at pre_pick (or pre_pick_top), clear of
        the boxes: --drop-velocity with the box maybe on the cup (--held-velocity is
        for the way out beside the others, where the yank swung it into them), the
        full --velocity without (velocity None)."""
        if velocity is None:
            return None
        args = self.node.args
        return min(args.velocity, max(velocity, getattr(args, 'drop_velocity', velocity)))

    def _to_top_pre_pick(self, arm, velocity):
        """TOP DOWN, the box maybe on the cup: from up above it to pre_pick_top --
        near pre_pick, the tool still pointing straight down -- so the box is never
        turned on its side. The place is pre_pick_top_state's tool. Straight down
        there is reached only turned about the vertical another way than above most
        boxes (2026-11-04), so: a straight line there, the tool kept down and turned
        about the vertical by the least that reaches; else a planned move to the
        joints that put it down there, found from where the arm is (a joint move
        leaves the tool within a few degrees of down); else pre_pick_top_state's own
        joints. True once there; False with nothing moved."""
        node, args = self.node, self.node.args
        pose = self.pose(arm, 'pre_pick_top_state')
        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
        q_here = node.arm_positions(arm)
        if pose is None or here is None or q_here is None:
            if pose is None:
                self.say(f'{arm} arm: no pre_pick_top_state on file - turning the tool level with '
                         f'the box on it', True)
            return False
        place = self._tcp_of(arm, pose)
        down = np.array([0.0, 0.0, -1.0])
        roll = math.atan2(here[0, 0], here[1, 0])    # the hand's x, about the vertical
        quats = [quat_from_matrix(tool_frame_along(down, roll + math.radians(d)))
                 for d in sorted(range(-180, 181, 15), key=lambda d: (abs(d), d))]
        # (plain IK first: milliseconds, and most turns cannot be down there at all)
        reach = [q for q in quats if len(self._fast_ik(arm, place, q, q_here, want=1))]
        self.phase(f'{arm} to_pre_pick_top')
        speed = min(args.fast_line_speed, getattr(args, 'top_carry_speed', 0.05))
        for quat in reach:
            fraction, _t, _end = node.cartesian_plan(arm, place, quat)
            if fraction < 0.98:
                continue
            self.say(f'{arm} arm: to pre_pick_top in a straight line, the tool still pointing '
                     f'down (the box stays level)')
            if node.line_move(arm, place, quat, f'{arm} to pre_pick_top', speed=speed) is not None:
                return True
            break                                    # it failed on the way: a planned move
        q_now = node.arm_positions(arm) or q_here
        for quat in reach[:3]:
            q = node.solve_ik(arm, place, quat, q_now)
            if q is None:
                continue
            self.say(f'{arm} arm: to pre_pick_top (planned), the tool pointing down')
            if node.move_joints(arm, q, f'{arm} to pre_pick_top', velocity=velocity,
                                via_home=False):
                return True
        if node.move_joints(arm, pose, f'{arm} to pre_pick_top_state', velocity=velocity,
                            via_home=False):
            self.say(f'{arm} arm: at pre_pick_top_state, the tool pointing down')
            return True
        self.say(f'{arm} arm: no way to pre_pick_top - turning the tool level with the box on it '
                 f'and going back the way it came', True)
        return False

    def _tcp_of(self, arm, joints):
        """Where hand_tcp is at `joints`, plain URDF (the planners' model)."""
        from ctm.kinematics import Arm
        if not hasattr(self.node, '_kin'):
            self.node._kin = {}
        if arm not in self.node._kin:
            self.node._kin[arm] = Arm(arm)
        return self.node._kin[arm].tcp(np.asarray(joints, float))[:3, 3]

    def _touch(self, arm, point, origin, scene=None):
        node, args = self.node, self.node.args
        start = node.arm_positions(arm)
        if start is None:
            self.say(f'no /joint_states for the {arm} arm yet', True)
            return
        if arm in node.held:
            self.say(f'{arm} arm: still holds the box from the last pick - release it first '
                     f'(Release, or /beast_arm/held_object/release)', True)
            return
        node.require_move_group()
        # Every time: a respawned move_group has forgotten it, and without it
        # the clicked surface counts as a collision and nothing solves.
        ok, message = node.ensure_grippers_in_octomap()
        if not ok:
            self.say(f'{message} -- not moving', True)
            return
        if args.close_gripper:
            self.say(f'{arm} arm: closing the gripper so the fingertips meet')
            node.close_gripper(arm)

        aim, learned, taught = self.aim_for(arm, point)

        t0 = time.monotonic()
        with self.plan_lock:                         # lets the click's own check finish
            plan, why = self._checked_already(self.check, arm, point, aim, start), None
            if plan is None:
                self.say(f'{arm} arm: checking the whole touch before moving...')
                plan, why = self._checked_plan(arm, aim, point, origin, start)
                if plan is not None and self._plan_still_valid(arm, plan) is None:
                    # the map was rebuilt while it was checked (2026-11-16 17:35: a plan
                    # from 17:32 flown after three rebuilds) and what it verified is not
                    # clear any more: once more, on the map as it is now
                    self.say(f'{arm} arm: the map changed during the check - checking again')
                    plan, why = self._checked_plan(arm, aim, point, origin, start)
                    if plan is not None and self._plan_still_valid(arm, plan) is None:
                        plan, why = None, 'the map keeps changing under the check'
        if plan is None:
            self.say(f'{arm} arm: not moving -- {why}.', True)
            return
        axis, quat = plan['axis'], plan['quat']
        way = plan.get('way', axis)                  # the way the tip travels in
        standoff = plan.get('standoff', args.standoff)
        near_d, correct_d = min(NEAR, standoff), min(CORRECT_AT, standoff)
        approach, contact = plan['approach'], plan['contact']
        node.publish_target(contact, quat)
        dx = float(getattr(args, 'top_x_offset', 0.0)) if self.top_down else 0.0
        if dx:
            self.say(f'{arm} arm: TOP DOWN - aiming {abs(1000 * dx):.0f} mm '
                     f'{"nearer the robot" if dx < 0 else "further out"} in x (--top-x-offset)')
        self.say(f'{arm} arm: planned in {time.monotonic() - t0:.1f} s [{plan["label"]}]'
                 + (f'; taught correction from {taught} touches' if taught else '')
                 + ('; AT THE EDGE OF REACH - a correction may not fit' if plan['edge']
                    else ''))
        # The real spot the tip must reach (what the camera checks against): the point,
        # moved by --top-x-offset TOP DOWN. `aim` is where the ENCODERS are sent -- the
        # learned corrections in it are for them, not for the camera's view of the tip.
        target = np.asarray(point, float) + np.array([dx, 0.0, 0.0])
        cam_skip = self._cam_skip(arm, point)
        pred = (getattr(self, 'cam_pred', None) or {}).get(arm)
        if pred and pred['used']:
            self.say(f'{arm} arm: camera-learned correction here {tip_learn.describe(pred)}'
                     + ('; learned - not looking this time' if cam_skip else
                        ('; learned - looking again (re-check)' if pred['learned'] else
                         ('; they disagree - play that differs pick to pick? looking every time'
                          if pred['spread'] is not None and pred['near'] >= tip_learn.LEARN_MIN
                          else '; still learning - looking'))))
        elif self._learn_on():
            self.say(f'{arm} arm: nothing learned near here yet - the camera looks')
        elif str(getattr(args, 'tip_learn', 'off')) != 'off' and not self.top_down:
            side = self._view_side_on_deg()
            if side is not None:
                self.say(f'{arm} arm: the camera sees the tool nearly end-on here ({side:.0f} deg off '
                         f'its axis, under --tip-vision-min-angle '
                         f'{float(getattr(args, "tip_vision_min_angle", 30.0)):.0f}) - no camera tip '
                         f'check; the arm model aims')

        if standoff <= NEAR + 1e-6:
            # starting nearer than NEAR: near the box from the start -- the tool
            # may touch the octomap for the corrections and the way in and out
            self._exempt.enter_context(node.fingers_touching(arm))
            self.say(f'{arm} arm: no approach from further out works - flying to '
                     f'{cm(standoff)} cm in front of the box (that way checked with the tool '
                     f'counted up to its last {100 * CLOSE_FREE:.0f} %), then in')
        # the box's spot as the camera sees it, the arm still away (2026-11-20): asked
        # again once the arm is back -- whether the box went with the cup
        spot = self._spot_ref(point) if _on(args, 'spot_check', True) else None
        # the camera's tip check compares with a picture of this view without the arm:
        # taken now, the arm still away (PICK ALL's one look is stale where boxes went)
        self.tip_bg = None
        if not cam_skip and (self._learn_on() or str(getattr(args, 'tip_vision', 'off')) != 'off'):
            self._fresh_tip_bg(arm, point)
        # From here on the arm is out: touch() brings it back whatever happens.
        self.touch_moved = True
        self.last_touch = {'arm': arm, 'trajectory': plan['trajectory'], 'start': start,
                           'above': plan['above'], 'quat': quat, 'out_to': approach,
                           'out': True, 'level': plan.get('level'),
                           'standoff': standoff, 'way': np.array(way, float), 'spot': spot}
        self.phase(f'{arm} approach')
        mode = self._correct_mode()
        motor0 = self._motor_now(arm)                # a change from this by the way in: abort
        # led in onto the plan's start when the arm is a little off it (still settling
        # after the last move, or a plan made from where it was to come back to): the
        # lead-in collision-checked, at most --lead-in-max; further off it is refused
        # (2026-11-17: a stale start was code -4, or a jump of the controller)
        run = getattr(node, '_execute', None)
        if callable(run):
            ok, _stopped, _code, how = run(plan['trajectory'], f'{arm} approach', lead=True)
        else:
            (ok, _), how = node.execute(plan['trajectory'], f'{arm} approach', lead=True), None
        if not ok and how == 'lead':
            # the lead-in refused: nothing was sent, the arm never left -- nothing to
            # come back from (2026-11-17 review: the "return" retraced the plan, led
            # onto the approach pose, toward the box, unchecked). (A goal move_group
            # did not answer may still run: that one is brought back as before.)
            self.last_touch = None
            self.touch_moved = False
            self.say(f'{arm} arm: the approach was refused before moving (the arm is too far '
                     f'off the plan\'s start, or the way onto it is not clear) - not moved', True)
            return
        if not ok:
            self.say(f'{arm} arm: the approach did not complete', True)
            return
        lvl = plan.get('level')
        # the joints the arm was last sent to at the approach: what its settle, the
        # corrections and the bad-arrival check compare with
        above_q = plan['above']
        if lvl is not None:
            # TOP DOWN: arrived level, high above the box; turn the wrist down
            # here, clear of everything, then on as usual
            node.settle(arm, lvl['joints'], timeout=args.settle_time)
            self.phase(f'{arm} turn_down')
            self.say(f'{arm} arm: above the box; turning the tool down')
            self.last_touch['turned'] = True
            turned = node.line_move(arm, approach, quat, f'{arm} turn down', speed=0.02,
                                    via=lvl['via'], length=0.05)
            if turned is None:
                # The checked turn starts from where the arm was planned to
                # be; it arrived a little off and the path did not solve
                # (2026-10-14). Up here a planned joint move does it as well.
                if not node.move_joints(arm, plan['above'], f'{arm} turn down (joints)',
                                        via_home=False):
                    self.say(f'{arm} arm: could not turn the tool down here - coming back',
                             True)
                    return
                turned = plan['above']
            # (2026-11-26) where the turn ENDED is what the arm was sent to: compared with
            # the reach check's joints instead, a turn into another posture read "3020 mrad
            # off its command" with the tip 4.5 mm from the target, and the try was given up
            off = _posture_off(turned, plan['above'])
            if off > TURN_SAME and off != float('inf'):
                self.say(f'{arm} arm: the tool turned down into another arm posture than the '
                         f'one checked ({1000 * off:.0f} mrad off it) - going on from where it '
                         f'is; every move from here is checked as it goes', True)
            if off != float('inf'):
                above_q = [float(v) for v in turned]
                self.last_touch['above'] = above_q
        offset = np.zeros(3)
        self.phase(f'{arm} correct')
        off_at_approach = None
        too_far = 0.06 if self.top_down else 0.04
        if mode == 'cartesian':
            # Corrections happen out at the approach point (--standoff, 10 cm),
            # away from the object, and again NEAR short; from there the way in
            # is ONE straight line along the tool axis, slow at the end until it
            # feels the surface. Settled here AND again in correct_to before the first
            # measurement: with only correct_to's (2026-11-05, to save ~1.2 s) the arm
            # was still 52 mrad off its command when measured (37 with both), the
            # approach read 29 mm off (15-21), the corrections started from a wrong
            # reading -- and that run picked nothing. Kept (--correct-mode cartesian,
            # and TOP DOWN).
            node.settle(arm, above_q, timeout=args.settle_time)
            # TOP DOWN: the arm sags much more reaching down (36-42 mm off at
            # the approach, 2026-10-09): two corrections, and larger ones.
            measured = standoff > correct_d + 0.005
            if measured:
                # (from just above, TOP DOWN, the corrections below are these)
                offset, off_at_approach = self.correct_to(
                    arm, approach, axis, quat, 'the approach', above_q, offset,
                    corrections=max(args.corrections, 2) if self.top_down else None,
                    too_far=too_far, along=way)
            arrival = {'residual': off_at_approach, 'measured': measured,
                       'vec': (getattr(node, 'last_settle', None) or {}).get('vec')}
        else:
            # settle / hybrid (2026-11-17): ONE settle onto the command (at most
            # --approach-settle s), measured; no command offset for the encoders' error
            # (it is the servo's, and the integral takes it out by itself)
            arrival = self._arrive(arm, above_q, 'the approach', way,
                                   float(_opt(args, 'approach_settle', 2.5)), approach, quat)
            off_at_approach = arrival['residual']
        # Never on in from a bad arrival (2026-11-16 17:39: "164 mm off - too far for a
        # correction", and an 18 cm line in toward the stack was flown from there anyway)
        why_back = self._bad_arrival(arm, arrival, too_far, motor0, 'the approach')
        if why_back:
            self.say(f'{arm} arm: {why_back} - not going in; coming back', True)
            return

        # The camera's check (any approach): where it sees the tip against the
        # line in, moved onto it. Without a view of the tip, TOP DOWN reads the
        # gripper pieces if it has them; else the arm model, as before.
        # (--tip-learn: not where the camera's corrections near here agree -- they are
        # in the aim already -- except every --tip-learn-recheck-th pick there)
        seen_fix = None
        cam = None if cam_skip else self._tip_vision_fix(
            arm, target - way * standoff, way, approach + offset, quat, 'the approach')
        if cam is not None:
            seen_fix = (cam, offset)
        elif self.top_down and not cam_skip:
            seen_fix = self._top_vision_fix(arm, target, way, standoff, approach, quat, offset)
        if seen_fix:
            # the camera saw where the tip really is: shift what follows by it
            shift, offset = seen_fix
            approach, contact = approach + shift, contact + shift
            self.last_touch['out_to'] = approach + offset

        short = contact - way * near_d
        stop = contact - way * correct_d
        self.last_touch['out'] = False
        self.last_touch['out_short'] = stop + offset
        ends, touched = None, False
        why_not = None                               # the step that did not go, for the message
        # The segments the reach check verified (2026-11-17), flown as they are --
        # while nothing moved the command off them (no camera shift, no offset) and
        # they are still clear in the map as it is now. Else planned from here.
        shifted = bool(seen_fix) and float(np.linalg.norm(seen_fix[0])) > 0.0005
        segs = self._segments_now(arm, plan, offset, shifted)
        stored_in = segs is not None
        # In to CORRECT_AT short of the surface, every link checked (the gripper too).
        self.phase(f'{arm} in')
        near = None
        if segs is not None:
            if segs.get('seg_in5') is None:          # the approach is CORRECT_AT short already
                near = [float(v) for v in plan['above']]
            else:
                near = self._fly_segment(arm, segs['seg_in5'], f'{arm} in (stored)',
                                         standoff - correct_d, args.fast_line_speed)
            if near is None:
                stored_in = False
                if node.halt.is_set():
                    return
                self.say(f'{arm} arm: the stored line in did not run - planning it from here')
        if near is None:
            near = node.line_or_step(arm, stop + offset, quat, f'{arm} in',
                                     speed=args.fast_line_speed)
        if near is None:
            # never got in: the way out must not start with a move TOWARD the
            # box (to out_short), the tool exempt
            self.last_touch['near_out'] = True
            why_not = f'the straight line in to {cm(correct_d)} cm short did not solve'
        if near is not None and self.arm_models.has(arm) and not seen_fix and not stored_in:
            # The arm model's correction where the contact really happens: the
            # plan took it NEAR short, and gravity's sag changes over the last
            # cm (2-7 mm, simulated 2026-10-12). Re-aim there and slide the
            # line sideways before going in (the tilt stays as planned).
            # (Not on the stored segments: they were checked with the model's
            # command already, and a re-aim would take the arm off them.)
            raw, level = plan['contact_raw']
            with node.fingers_touching(arm):          # (the tool is AT the surface there)
                q_c = node.solve_ik(arm, contact, quat, near)
            cmd = (self.arm_models.command(arm, raw, matrix_from_quat(*level), q_c,
                                           node.joint_limits(arm), directions(near, q_c))
                   if q_c is not None else None)
            con = cmd[0] if cmd is not None else contact
            if np.linalg.norm(con - contact) > 0.0005:
                moved = node.line_or_step(arm, con - way * correct_d + offset, quat,
                                       f'{arm} re-aim', speed=args.fast_line_speed)
                if moved is not None:
                    contact = con
                    short = contact - way * near_d
                    stop = contact - way * correct_d
                    self.last_touch['out_short'] = stop + offset
                    near = moved
        if near is not None:
            if mode == 'cartesian':
                # Where the arm really got to, CORRECT_AT short: a joint-space controller
                # under gravity stops short of its command -- 27 mm at the approach
                # on the robot, and the one correction out there did not carry
                # through the line in and the re-aim (touches 7-8 mm off,
                # 2026-10-13). Fly it out here; the contact line keeps the offset.
                # Up to 4, until within --tolerance, each after a longer settle:
                # with 2 the left arm (rubber tool) still ended 10-17 mm off -- each
                # correction took out only about half (robot, 2026-10-13).
                # (nearer than CORRECT_AT -- the direct path ends NEAR in front of the box --
                # only measured, never moved sideways: the neighbours are right there)
                offset, left = self.correct_to(
                    arm, stop, axis, quat, f'{cm(correct_d)} cm short', near, offset,
                    corrections=(getattr(args, 'short_corrections', 6)
                                 if correct_d > NEAR + 0.005 else getattr(args, 'near_corrections', 0)),
                    too_far=0.05,
                    settle=max(args.settle_time, 3.0), gain=0.6, tolerance=getattr(args, 'short_tolerance', None),
                    along=way)
                arrival = {'residual': left, 'measured': False,
                           'vec': (getattr(node, 'last_settle', None) or {}).get('vec')}
            else:
                # settle (2026-11-17): settled and measured, nothing moved sideways 5 cm
                # from the box; hybrid: then at most one correction (60 %, capped)
                arrival = self._arrive(arm, near, f'{cm(correct_d)} cm short', way,
                                       float(_opt(args, 'short_settle', 2.5)), stop, quat)
                left = arrival['residual']
                if mode == 'hybrid' and correct_d > NEAR + 0.005:
                    offset, left = self._hybrid_fix(arm, stop, quat, way, offset, left,
                                                    f'{cm(correct_d)} cm short')
                    arrival = dict(arrival, residual=left)
            # (the joints and the motors once more before the line in; how far off the
            # tip is, is the gate below's)
            why_back = self._bad_arrival(arm, dict(arrival, measured=False), None, motor0,
                                         f'{cm(correct_d)} cm short')
            if why_back:
                self.say(f'{arm} arm: {why_back} - not going in; coming back', True)
                return
            self.last_touch['out_short'] = stop + offset
            # the camera once more, right before the straight line in: what it
            # sees replaces the joints' idea of how far off the tip still is
            cam = None if cam_skip else self._tip_vision_fix(
                arm, target - way * correct_d, way, stop + offset, quat, f'{cm(correct_d)} cm short')
            if cam is not None:
                offset = offset + cam
                self.last_touch['out_short'] = stop + offset
                if self.vision_miss is not None:
                    left = self.vision_miss          # measured, not inferred from the joints
            # Never go in from where the arm is not: a TOP DOWN pick at the edge
            # of reach arrived 26 mm off, its correction did not solve, and it
            # went down anyway -- beside the box, pushing the others aside
            # (2026-10-14). The paths were checked for where it was sent.
            # how far off may still go in: --max-miss, or on a wide face as much as
            # keeps the whole 25 mm cup on it with 5 mm to spare (at most 25 mm)
            face = getattr(node, 'pick_face_mm', None)
            allowed = getattr(args, 'max_miss', MAX_LEFT)
            if face:
                allowed = max(allowed, min(0.025, face / 2000.0 - 0.0175))
            if left is None or left > allowed:
                self.say(f'{arm} arm: ' + (f'still {1000 * left:.0f} mm off the target '
                                           f'{cm(correct_d)} cm short and it cannot be '
                                           f'corrected (edge of reach?)' if left is not None else
                                           f'could not measure where the tip is '
                                           f'{cm(correct_d)} cm short')
                         + ' - not going in; coming back', True)
                return
            # then straight on, no more sideways moves, to NEAR short: the stored
            # segment if nothing moved the command off it (an offset, the camera)
            segs = self._segments_now(arm, plan, offset, shifted) if stored_in else None
            near = None
            if segs is not None:
                tool_free = bool(segs.get('tool_free'))
                with (node.fingers_touching(arm) if tool_free else contextlib.nullcontext()):
                    near = self._fly_segment(arm, segs['seg_in3'],
                                             f'{arm} in to {cm(near_d)} cm (stored'
                                             + (', the tool allowed near the box)' if tool_free
                                                else ')'),
                                             correct_d - near_d,
                                             0.03 if tool_free else args.fast_line_speed)
                if near is None:
                    stored_in = False
                    if node.halt.is_set():
                        return
                    self.say(f'{arm} arm: the stored line to {cm(near_d)} cm did not run - '
                             f'planning it from here')
            else:
                stored_in = False
            if near is None:
                near = node.line_or_step(arm, short + offset, quat,
                                         f'{arm} in to {cm(near_d)} cm',
                                         speed=args.fast_line_speed)
            if near is None:
                # The straight line to NEAR did not solve: with the tool counted
                # against the octomap that close to the box, the line to 3 cm
                # short solved only 80 % and the step was "not clear" (2026-10-28).
                # Then the same NEAR point, the tool allowed near the box (as for
                # the contact), slowly, straight along the tool. Never nearer: with
                # the depth or the aim a little off, 1 cm was in the box -- it was
                # driven 1.6 cm into one and knocked a stack (2026-10-28/29).
                for gap in (near_d,):
                    self.say(f'{arm} arm: no straight line to {cm(near_d)} cm short - going to '
                             f'{cm(gap)} cm in front of the box, the tool allowed near it, '
                             f'then in')
                    with node.fingers_touching(arm):
                        near = node.line_or_step(arm, contact - way * gap + offset, quat,
                                                 f'{arm} in to {cm(gap)} cm', speed=0.03)
                    if near is not None:
                        near_d, short = gap, contact - way * gap
                        break
                else:
                    why_not = (f'no straight line in from {cm(correct_d)} cm short, not even with '
                               f'the tool allowed near the box')
            if near is not None and getattr(args, 'near_corrections', 0) > 0:
                # once more right above it, sideways only: the line in from
                # CORRECT_AT added 4-7 mm (top down, 2026-10-29). Off by default since
                # 2026-11-13 (--near-corrections 0): sideways moves 3 cm from the box
                # can push its neighbours over; from 5 cm short it is one straight line.
                offset, _left = self.correct_to(
                    arm, short, axis, quat, f'{cm(near_d)} cm short', near, offset,
                    corrections=int(args.near_corrections), too_far=0.03, settle=1.5, gain=0.6,
                    tolerance=getattr(args, 'short_tolerance', None), along=way)
                self.last_touch['out_short'] = short + offset
                stored_in = stored_in and float(np.linalg.norm(offset)) < 0.0005
        presses, deeper = 0, 0.0
        lifted = np.zeros(3)                             # the lift after the touch (world, m)
        short_by = None                                  # the last press: how far short it stopped
        while near is not None:
            at_surface = False                           # this press reached the measured surface
            smooth = False                               # the last press: one motion back (2026-11-25)
            # The last NEAR, on the same line: only now may this arm's fingers
            # touch the octomap -- slowly, stopping when it feels the surface,
            # so the depth comes from the object itself. First the torques held
            # still here: after the press they say whether the box came along.
            still_in = node.still_torque(arm)
            self.vacuum(arm, True)                       # sucking before it touches
            self.phase(f'{arm} contact')
            with node.fingers_touching(arm):
                ends, touched, short_by = None, False, None
                # the first press: the stored, verified one if the arm came in on the
                # stored segments; else -- and every press after it -- straight on
                # along the tool from where the tool is (2026-11-17)
                stored = (self._stored_press(arm, plan, offset, shifted, near_d, contact, quat)
                          if stored_in and presses == 0 else None)
                if stored is not None:
                    ends, touched, target, surface_at = stored
                    if ends is None:
                        why_not = 'the stored press onto the box did not run'
                else:
                    press = self._press_line(arm, contact, way, plan['beyond'] + deeper, offset,
                                             quat, near_d + 0.003, mode)
                    if press is None:
                        why_not = ('the press line onto the box does not solve from where the '
                                   'arm is, straight along the tool - not even 3 mm past the '
                                   'surface')
                    else:
                        target, surface_at, coax, needed = press
                        with (node.press_touching(arm) if coax else contextlib.nullcontext()):
                            ends, touched = node.guarded_line(arm, target, quat,
                                                              f'{arm} contact', needed=needed)
                if ends is not None:
                    held = time.monotonic()
                    self.last_touch['pressed'] = True    # the box may be on the cup: out gently
                    node.settle(arm, ends, timeout=0.1)
                    how = 'felt the surface' if touched else 'no contact felt'
                    # Stopped well short of the measured surface: not a touch
                    # (a false stop once left the cup 2.4 cm above the box,
                    # reported as "felt the surface", 2026-10-14; 2.6 cm, every
                    # press, 2026-10-30). Nor a line that ended above it: the
                    # arm lags ~8 mm at the edge of reach, and a line 3 mm past
                    # the surface left the cup 5 mm above the box (2026-10-30)
                    tcp_now = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
                    if tcp_now is not None:
                        short_by = float((surface_at - tcp_now[:3, 3]) @ way)
                    if touched and short_by is not None:
                        at_surface = short_by <= PRESS_SHORT_M
                        if not at_surface:
                            how = (f'STOPPED {100 * short_by:.1f} cm before the surface - '
                                   f'not touching')
                            self.say(f'{arm} arm: stopped {100 * short_by:.1f} cm before the '
                                     f'measured surface', True)
                    elif short_by is not None and short_by > ENDED_SHORT_M:
                        how = f'no contact felt - the line ended {1000 * short_by:.0f} mm above the surface'
                    if touched and at_surface and tcp_now is not None:
                        pushed = self._seal_push(arm, tcp_now, way, quat)
                        if pushed:
                            how += f'; pushed {1000 * pushed:.0f} mm more to seal'
                    self.phase(f'{arm} holding')
                    self.say(f'{arm} arm: touching ({how}); holding {args.hold:.1f} s')
                    # the box is on the tool now: its size goes into the planners,
                    # so the way back keeps it clear of everything (2026-10-21)
                    # (2026-11-17: or the box the model measured, node.pick_size -- the
                    # held box was never attached on a normal pick before: no
                    # held_object/size; --held-size off: only held_object/size)
                    size = node.object_size
                    if size is None and str(_opt(args, 'held_size', 'model')).lower() != 'off':
                        size = getattr(node, 'pick_size', None)
                    # (2026-11-25) the face seen is no face of the given size: the box seen
                    picked = getattr(node, 'pick_size', None)
                    if picked and picked.get('wins'):
                        size = picked
                    # Whenever the press reached the box -- felt or not: 2026-11-24 19:22 and
                    # 19:29 the press felt nothing, the vacuum had the box all the same, and the
                    # planners carried an empty cup home and to the drop -- the box hit the
                    # table (the user). Not when it stopped short or the line ended above the
                    # surface (then the cup is not at the box). The camera's spot check lets
                    # it go again when the box stayed (_return_rest).
                    reached = 'STOPPED' not in how and 'line ended' not in how
                    if reached and size is not None:
                        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
                        # the box matched to the measured face: turned as it was seen
                        # (2026-10-28); else laid out by the tool's direction
                        exact, pb = None, getattr(node, 'pick_box', None)
                        if here is not None and pb is not None:
                            exact = box_match.box_on_tool(here[:3, :3], pb['long'], pb['box_mm'],
                                                          args.tip_offsets[arm])
                        if here is not None and node.attach_held(arm, size['hwd'],
                                                                 args.tip_offsets[arm], exact):
                            self.last_touch.update(held=True, contact_tcp=here[:3, 3].copy(),
                                                   way=np.array(way, float))
                            h, w, d = (1000 * v for v in size['hwd'])
                            self.say(f'{arm} arm: holding the box ({h:.0f} x {w:.0f} x {d:.0f} mm,'
                                     f' {size["source"]}) - the planners keep it clear until the '
                                     f'drop')
                    tip = node.fingertip(arm)
                    seen_by = 'joints'
                    if tip is not None and self.arm_models.has(arm):
                        # where the arm model says the tip really is
                        here_q = node.arm_positions(arm)
                        tip = tip + self.arm_models.tip_shift(arm, here_q, args.tip_offsets[arm],
                                                              directions(near, here_q))
                        seen_by = 'arm model'
                    if tip is not None:
                        self.last_contact = {'arm': arm, 'tip': tip, 'aim': aim,
                                             'axis': way, 'felt': touched, 'how': how}
                        miss = aim - tip
                        along = float(miss @ way)
                        sideways = float(np.linalg.norm(miss - along * way))
                        self.last_contact['sideways'] = sideways
                        # which way, in the world (tip minus target, square to the
                        # tool): "the y axis was wrong" needs the axis (2026-10-30)
                        side = 1000.0 * (along * way - miss)
                        self.detail = (f'last touch: {how}; tip {1000 * sideways:.1f} mm from the click '
                                       f'sideways (x {side[0]:+.0f} y {side[1]:+.0f} '
                                       f'z {side[2]:+.0f} mm, {seen_by})'
                                       + (f', {1000 * off_at_approach:.1f} mm off at the approach'
                                          if off_at_approach is not None else '')
                                       + f'; {held - t0:.1f} s to touch')
                        node.get_logger().info(self.detail)
                    if self.teach:
                        here = node.lookup(BASE_FRAME, f'openarm_{arm}_hand_tcp')
                        self.teach_touch(arm, point, learned, axis, quat,
                                         here[:3, 3] if here is not None else contact + offset,
                                         scene)
                    else:
                        time.sleep(max(0.0, args.hold + 0.5 * presses - (time.monotonic() - held)))
                        # up off the box below before anything pulls it out (2026-11-23, the
                        # user: "lift the object up by a small distance and then return back,
                        # to avoid other stacked objects from falling off")
                        # (on every press that got to the face: also "no contact felt" -- the
                        # line ran its length past the face, the box taken all the same, 11:56:51
                        # on 2026-11-23 -- not one that stopped short or ended above it)
                        reached = 'STOPPED' not in how and 'line ended' not in how
                        # The press got to the box: no press again -- the way back is ONE
                        # motion from here, the lift in it (2026-11-25, the user: "it needs to
                        # return the way it came and if it is holding an object it should move
                        # back enough such that the object doesnt hit anywhere / this needs to
                        # be a smooth 1 motion operation"): return_to_start -> _smooth_return.
                        # No stop at NEAR to weigh: the weighing decides nothing alone any more
                        # (the camera tells at pre_pick, 2026-11-24)
                        if reached and self._smooth_on():
                            smooth = True
                        elif reached and not self.top_down:
                            lifted = self._lift_after_touch(arm, quat)
                weigh_at = None
                if not smooth:
                    self.phase(f'{arm} off_surface')
                    # back off the surface the way it came, fingers still allowed, straight
                    # to NEAR and weighed there (2026-11-24, the user: "why did it go up first
                    # then back down, it doesnt need extra unnecessary motion" -- it went
                    # REWEIGH past NEAR and back down onto it, so the joints' friction matched
                    # the reading on the way in; the weighing no longer decides anything alone)
                    # (gently: the box may be on the cup, the others right beside it)
                    if node.line_move(arm, short + offset + lifted, quat,
                                      f'{arm} off the surface',
                                      speed=self._carry(self.last_touch, False)[0]) is not None:
                        self.last_touch['near_out'] = True
                        weigh_at = True
            if smooth:
                # (the lift not done yet: _smooth_return lifts, in the same motion)
                self.last_touch['smooth'] = {'lift': not self.top_down}
                break
            # Did the box come along? Its weight in the shoulder and elbow,
            # held still at NEAR before and after (2026-10-28). Nothing on the
            # cup: press again from here, deeper and longer, before giving up.
            if ends is None or self.teach:
                if ends is None and presses:
                    self.say(f'{arm} arm: could not press again from here', True)
                break
            # (no contact felt too: the box may be further than measured -- the
            # next press goes 5 mm deeper)
            on_cup = self._weigh_held(arm, still_in, weigh_at)
            # stopped short of the box: whatever the weighing says, it did not
            # get there (its friction alone read 46-119 g, 2026-10-29/30)
            stopped_short = touched and short_by is not None and not at_surface
            # the line ran out above the surface (no contact): press further
            ended_short = not touched and short_by is not None and short_by > ENDED_SHORT_M
            stopped_short = stopped_short or ended_short
            if stopped_short and self.last_contact is not None:
                self.last_contact['held'] = None         # not believed: the camera tells
            # Pressed again ONLY when the press did not get to the box (stopped short, or the
            # line ended above it). Never because the weighing read nothing (2026-11-24, the
            # user: "randomly it keeps trigger no box picked with weight but in reality it was
            # there in the arm so make sure to not keep repeating the pick again and again
            # over there based on weight"): the camera tells at pre_pick whether it came along.
            if not stopped_short:
                if on_cup is False:
                    self.say(f'{arm} arm: the weighing reads nothing on the cup - not pressing '
                             f'again on that; the camera tells at pre_pick')
                break
            # Not again where it would push the boxes around: the cup beside the
            # face (16-21 mm off a 30 mm face, deeper each time, knocked a stack
            # over, 2026-10-29), or something pushing up on it (-224 g there)
            lc = self.last_contact or {}
            face = getattr(node, 'pick_face_mm', None)
            if face and lc.get('sideways') is not None and lc['sideways'] > face / 2000.0:
                self.say(f'{arm} arm: the cup pressed {1000 * lc["sideways"]:.0f} mm from the '
                         f'centre of the {face:.0f} mm face - beside it; not pressing again', True)
                break
            # (front only: top down at the edge the arm's lag biases the weighing --
            # -57..-89 g with the cup 3 cm above the box, 2026-10-29)
            if not self.top_down and lc.get('held_g') is not None and lc['held_g'] < -60.0:
                self.say(f'{arm} arm: something pushes up on the cup ({lc["held_g"]:.0f} g) - '
                         f'not the box face; not pressing again', True)
                break
            if presses >= getattr(args, 'press_retries', 2):
                self.say(f'{arm} arm: ' + (f'still {100 * short_by:.1f} cm above the measured '
                                           f'surface' if stopped_short else
                                           'still nothing on the cup')
                         + f' after {presses + 1} presses', True)
                break
            presses += 1
            # ended above the surface: as much deeper as it was short, and 5 mm
            more = max(0.005, short_by + 0.005) if ended_short else 0.005
            deeper += more
            self.say(f'{arm} arm: ' + (f'the line ended {1000 * short_by:.0f} mm above the surface'
                                       if ended_short else
                                       f'stopped {100 * short_by:.1f} cm short of the box'
                                       if stopped_short else 'nothing on the cup')
                     + f' - pressing again, {1000 * more:.0f} mm deeper and {0.5 * presses:.1f} s '
                       f'longer ({presses}/{getattr(args, "press_retries", 2)})')
            if arm in node.held:
                node.detach_held(arm)
                self.last_touch['held'] = False
            if np.any(lifted):
                # (pressed again from where it pressed: down by the lift first)
                node.line_move(arm, short + offset, quat, f'{arm} down again', speed=0.02)
                self.last_touch['out_short'] = self.last_touch['out_short'] - lifted
                lifted = np.zeros(3)
        if ends is None and presses == 0:
            self.say(f'{arm} arm: could not touch -- '
                     f'{why_not or "the slow line onto the box did not solve (edge of reach?)"}',
                     True)
        self.last_touch['out_to'] = approach + offset + lifted   # (out at the lifted height)
        if self.return_to_start() and ends is not None:
            self.say(f'{arm} arm: done in {time.monotonic() - t0:.1f} s. {self.next_hint}')
