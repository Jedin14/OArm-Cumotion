#!/usr/bin/env python3
"""Play check: how much of the cup's movement the joint encoders see (2026-11-24).

    source native/setup.bash
    PYTHONNOUSERSITE=1 python3 app/tools/play_check.py --arm left

The user: "the wrist feedback is wrong ... it bends more than required or less in
cases ... this causes error in the top down approach picks". The joint encoders sit
on the motor side of each gearbox: play and flex between the motor and the link
are invisible to them, and a pick placed and corrected from the encoders
(fingertip(), the TOP DOWN correction loop) is off by exactly that much.

Why TOP DOWN: level, gravity pushes each joint's gears to one side of their play,
the same side every time -- a repeatable error. Top down several joints lose
that load (URDF with the weighed tool, picks of 2026-11-24): j2 1.88 -> 0.05 Nm,
j5 0.14 -> 0.03, j7 0.34 -> 0.03, j4 2.66 -> 0.61. An unloaded gear rests
anywhere in its play, so the tool lands differently each time. j2 moves the cup
0.5 mm per mrad there; j5 and j7 0.27.

How to use it: put the arm in a TOP DOWN posture over a box (a pick stopped above
the box, or TEACH), leave it holding still, start this, and wait for "reference
taken". Then push the cup GENTLY with a fingertip, slowly, one way and then the
other (left/right, then forward/back, then up/down): it moves freely a little
before the motors push back. If the cup moved a few mm by eye (or against a
ruler) but the encoders saw well under a millimetre, the difference is hidden
play: no calibration removes it, because it is different every time.

Read-only: it only LISTENS to /joint_states. It sends no command, no goal, no
service call. Ctrl-C ends it, with a summary.
"""

import argparse
import os
import signal
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

REFERENCE_S = 1.0          # s of readings averaged into the reference
COMMANDED_RAD = 0.005      # the trajectory controller's reference moved this far: the arm was commanded
UNLOADED_NM = 0.1          # a joint with less gravity load than this: nothing holds its gears to one side


def arm_joints(arm):
    return [f'openarm_{arm}_joint{i}' for i in range(1, 8)]


def tip_offset(arm):
    """m past hand_tcp to the working tip: fingertips + the tool, as the picks use."""
    from ctm import tools
    from ctm.common import FINGERTIP_BEYOND_TCP
    t = tools.load()[arm]
    return FINGERTIP_BEYOND_TCP + (t['length'] if t['on'] else 0.0)


class Tip:
    """Encoder joints -> working tip (world), the plain URDF, as fingertip() has it."""

    def __init__(self, arm):
        from ctm.kinematics import Arm, tcp_batch, gravity_torque_batch
        self.kin = Arm(arm)
        self._tcp = tcp_batch
        self._tau = gravity_torque_batch
        self.offset = tip_offset(arm)

    def at(self, q):
        q = np.atleast_2d(np.asarray(q, float))
        T = self._tcp(self.kin, q)
        return T[:, :3, 3] + T[:, :3, 2] * self.offset, T[:, :3, 2]

    def load(self, q):
        """Gravity torque (Nm) on joints 1-7 at q, from the URDF's masses."""
        return np.asarray(self._tau(self.kin, np.atleast_2d(np.asarray(q, float))))[0]

    def lever(self, q, dq=1e-3):
        """mm the tip moves per mrad of each joint at q, (7,)."""
        q = np.asarray(q, float)
        p0 = self.at(q)[0][0]
        out = np.zeros(7)
        for j in range(7):
            d = np.zeros(7)
            d[j] = dq
            out[j] = np.linalg.norm(self.at(q + d)[0][0] - p0) / dq      # m/rad = mm/mrad
        return out


def summary(tip, ref_q, qs, ref_tip, tail=5):
    """{'span_mm': (3,) max-min of the encoder tip per world axis, 'ptp_mrad': (7,),
    'max_mm': largest distance from the reference, 'end_mm' / 'end_mrad': where it rested at
    the end (mean of the last `tail` readings) against the reference, 'n': readings} over qs (N, 7)."""
    qs = np.asarray(qs, float)
    if not len(qs):
        return None
    tips, _ = tip.at(qs)
    d = tips - ref_tip
    end_q = qs[-max(1, min(tail, len(qs))):].mean(0)
    return {'span_mm': 1000 * (tips.max(0) - tips.min(0)),
            'ptp_mrad': 1000 * (qs.max(0) - qs.min(0)),
            'max_mm': 1000 * float(np.max(np.linalg.norm(d, axis=1))),
            'end_mm': 1000 * float(np.linalg.norm(tip.at(end_q)[0][0] - ref_tip)),
            'end_mrad': 1000 * (end_q - ref_q),
            'n': len(qs)}


def unloaded(tip, q):
    """Joint numbers (1-7) with almost no gravity load at q."""
    return [j + 1 for j, v in enumerate(tip.load(q)) if abs(v) < UNLOADED_NM]


def describe_posture(tip, q):
    p, axis = tip.at(q)
    load, lever = tip.load(q), tip.lever(q)
    kind = 'TOP DOWN' if axis[0][2] < -0.9 else ('level' if abs(axis[0][2]) < 0.35 else 'tilted')
    free = unloaded(tip, q)
    lines = [f'posture: {kind} (tool axis {np.round(axis[0], 2).tolist()}), tip at {np.round(p[0], 3).tolist()} m',
             '  gravity load Nm   ' + '  '.join(f'j{j + 1} {v:+5.2f}' for j, v in enumerate(load)),
             '  mm per mrad       ' + '  '.join(f'j{j + 1} {v:5.2f}' for j, v in enumerate(lever))]
    if free:
        lines.append(f'  nearly unloaded here: j{", j".join(map(str, free))} -- their gears can rest anywhere in '
                     'their play')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--arm', choices=('left', 'right'), default='left')
    parser.add_argument('--seconds', type=float, default=120.0, help='stop after this long')
    parser.add_argument('--rate', type=float, default=5.0, help='live lines per second')
    args = parser.parse_args(argv)

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    try:
        from control_msgs.msg import JointTrajectoryControllerState
    except ImportError:                             # (no control_msgs: no "commanded" check)
        JointTrajectoryControllerState = None

    names = arm_joints(args.arm)
    tip = Tip(args.arm)
    lock = threading.Lock()
    readings = []                                   # (t, q)
    reference = {'now': None}                       # the trajectory controller's reference
    stop = threading.Event()
    try:                                            # Ctrl-C ends the loop, then the summary
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    node = Node('play_check')

    def on_joints(msg):
        idx = {n: k for k, n in enumerate(msg.name)}
        if all(n in idx for n in names):
            with lock:
                readings.append((time.monotonic(), [msg.position[idx[n]] for n in names]))

    node.create_subscription(JointState, '/joint_states', on_joints, 50)

    def on_state(msg):
        idx = {n: k for k, n in enumerate(msg.joint_names)}
        ref = msg.reference if msg.reference.positions else msg.desired
        if ref.positions and all(n in idx for n in names):
            with lock:
                reference['now'] = np.array([ref.positions[idx[n]] for n in names])

    if JointTrajectoryControllerState is not None:
        node.create_subscription(JointTrajectoryControllerState,
                                 f'/{args.arm}_joint_trajectory_controller/controller_state', on_state, 10)
    print(f'{args.arm} arm, tip {1000 * tip.offset:.1f} mm past hand_tcp. Read-only: nothing is sent.\n'
          f'Hold the arm still; taking the reference...', flush=True)
    t_start = time.monotonic()
    ref_q = ref_tip = ref_cmd = None
    after = []                                      # readings after the reference
    moved = False
    next_line = 0.0
    try:
        while not stop.is_set() and rclpy.ok() and time.monotonic() - t_start < args.seconds:
            try:
                rclpy.spin_once(node, timeout_sec=0.05)
            except Exception:                       # noqa: BLE001 - shut down under us: summary
                break
            with lock:
                fresh, readings[:] = list(readings), []
                cmd_now = reference['now']
            if ref_q is None:
                after.extend(fresh)
                if after and after[-1][0] - after[0][0] >= REFERENCE_S:
                    ref_q = np.mean([q for _, q in after], axis=0)
                    ref_tip = tip.at(ref_q)[0][0]
                    ref_cmd = cmd_now
                    after = []
                    print(describe_posture(tip, ref_q))
                    print('reference taken -- now push the cup gently, slowly, one way then the other. '
                          'Ctrl-C when done.\n', flush=True)
                elif time.monotonic() - t_start > 5.0 and not after:
                    print('no /joint_states for this arm in 5 s -- is the stack up (same ROS_DOMAIN_ID)?')
                    return 2
                continue
            after.extend(q for _, q in fresh)
            if not after:
                continue
            q = np.asarray(after[-1], float)
            if ref_cmd is None and cmd_now is not None:
                ref_cmd = cmd_now
            if ref_cmd is not None and cmd_now is not None and not moved \
                    and np.max(np.abs(cmd_now - ref_cmd)) > COMMANDED_RAD:
                moved = True
                print(f'!! the arm was COMMANDED (its controller\'s target moved '
                      f'{1000 * np.max(np.abs(cmd_now - ref_cmd)):.0f} mrad) -- the numbers from here '
                      'are not your push. Run this with nothing else moving the arm.', flush=True)
            now = time.monotonic()
            if now >= next_line:
                next_line = now + 1.0 / max(args.rate, 0.5)
                d = 1000 * (tip.at(q)[0][0] - ref_tip)
                dj = 1000 * (q - ref_q)
                print(f'encoders see the tip moved {np.linalg.norm(d):5.2f} mm  (x {d[0]:+5.1f} y {d[1]:+5.1f} '
                      f'z {d[2]:+5.1f})   mrad ' + ' '.join(f'j{j + 1} {v:+5.1f}' for j, v in enumerate(dj)),
                      flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if ref_q is None:
        print('no reference taken (no readings for this arm).')
        return 2
    s = summary(tip, ref_q, after, ref_tip)
    if s is None:
        print('no readings after the reference.')
        return 2
    print(f'\nSUMMARY ({s["n"]} readings): the encoders saw the tip move at most {s["max_mm"]:.2f} mm; '
          f'span x {s["span_mm"][0]:.1f}, y {s["span_mm"][1]:.1f}, z {s["span_mm"][2]:.1f} mm.\n'
          f'joint peak-to-peak mrad: ' + ', '.join(f'j{i + 1} {v:.1f}' for i, v in enumerate(s['ptp_mrad'])) +
          f'\nat the end it rested {s["end_mm"]:.2f} mm from where it started (mrad: '
          + ', '.join(f'j{i + 1} {v:+.1f}' for i, v in enumerate(s['end_mrad'])) + ')')
    print('Compare with how far the cup ACTUALLY moved (by eye / against a ruler): what the encoders did\n'
          'not see is play or flex past the motors -- different on every pick, so no calibration removes\n'
          'it; it has to be preloaded away or measured at the pick.')
    return 1 if moved else 0


if __name__ == '__main__':
    sys.exit(main())
