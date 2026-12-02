#!/usr/bin/env python3
"""app/tools/play_check.py (2026-11-24): the posture read-out and, on a private ROS domain
(77) with synthetic /joint_states, the live "encoders see" numbers and the summary.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_play_check.py
"""
import atexit
import os
import re
import subprocess
import sys
import time

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, 'tools'))
import play_check as wrist_play         # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


# a TOP DOWN posture: the goal of "left in to 3 cm", 2026-11-24 11:34:30 (native/logs/arrivals.jsonl)
TOP = [-1.3508, -0.2236, 1.431, 0.8574, -1.2206, -0.1402, 1.3507]
tip = wrist_play.Tip('left')
text = wrist_play.describe_posture(tip, TOP)
print(' ', text)
check('a top-down posture is called TOP DOWN', 'TOP DOWN' in text, text)
check('...with j2, j5, j6 and j7 nearly unloaded', 'nearly unloaded here: j2, j5, j6, j7' in text, text)

# summary: j6 +5 mrad -> the tip moves by about lever x 5 mrad
q2 = np.array(TOP) + np.array([0, 0, 0, 0, 0, 0.005, 0])
p0, p1 = tip.at(TOP)[0][0], tip.at(q2)[0][0]
s = wrist_play.summary(tip, np.array(TOP), [TOP, q2], p0)
check('summary: j6 peak-to-peak 5 mrad', abs(s['ptp_mrad'][5] - 5.0) < 1e-6, s['ptp_mrad'])
check('summary: the tip distance is the FK difference', abs(s['max_mm'] - 1000 * np.linalg.norm(p1 - p0)) < 1e-6)
print(f'  (5 mrad on j6 = {s["max_mm"]:.2f} mm at the tip)')
lev = tip.lever(TOP)
check('lever: the FK difference per mrad (j6)', abs(lev[5] - s['max_mm'] / 5.0) < 0.01, (lev[5], s['max_mm'] / 5))

# -- live, domain 77 ----------------------------------------------------------------------------
import signal                           # noqa: E402
env = dict(os.environ, ROS_DOMAIN_ID='77', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1')
os.environ['ROS_DOMAIN_ID'] = '77'
import rclpy                            # noqa: E402
from control_msgs.msg import JointTrajectoryControllerState   # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from trajectory_msgs.msg import JointTrajectoryPoint          # noqa: E402
rclpy.init()
node = rclpy.create_node('play_check_test_pub')
pub = node.create_publisher(JointState, '/joint_states', 10)
cpub = node.create_publisher(JointTrajectoryControllerState, '/left_joint_trajectory_controller/controller_state', 10)
names = [f'openarm_left_joint{i}' for i in range(1, 8)]


def run(seconds_arg, publish_s, push, command=None, sigint_at=None):
    """The tool on domain 77 against synthetic joints: push(t) -> joint offsets; command(t) ->
    the controller reference's offset (None: no controller state). (output, exit code)"""
    proc = subprocess.Popen([sys.executable, '-s', os.path.join(APP, 'tools', 'play_check.py'), '--arm', 'left',
                             '--seconds', str(seconds_arg), '--rate', '10'], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    atexit.register(lambda: proc.poll() is None and proc.kill())
    t0 = time.monotonic()
    sent = False
    while time.monotonic() - t0 < publish_s:
        t = time.monotonic() - t0
        q = np.array(TOP) + push(t)
        m = JointState(name=names, position=[float(v) for v in q])
        m.header.stamp = node.get_clock().now().to_msg()
        pub.publish(m)
        if command is not None:
            c = JointTrajectoryControllerState(joint_names=names)
            c.reference = JointTrajectoryPoint(positions=[float(v) for v in np.array(TOP) + command(t)])
            cpub.publish(c)
        if sigint_at is not None and t > sigint_at and not sent:
            proc.send_signal(signal.SIGINT)
            sent = True
        rclpy.spin_once(node, timeout_sec=0.02)
    try:
        out, _ = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out, proc.returncode


PUSH = np.array([0, 0, 0, 0, -0.003, 0.005, 0])
out, code = run(6, 5.0, lambda t: PUSH if 2.5 < t < 4.0 else np.zeros(7))
print('  ' + '\n  '.join(out.strip().splitlines()[-5:]))
check('live: the reference is taken', 'reference taken' in out, out[-800:])
lines = [float(x) for x in re.findall(r'encoders see the tip moved\s+([\d.]+) mm', out)]
check('live: still at first (0.0 mm), then the push shows', lines and lines[0] < 0.05 and max(lines) > 0.3, lines)
m = re.search(r'at most ([\d.]+) mm', out)
expect = 1000 * np.linalg.norm(tip.at(np.array(TOP) + PUSH)[0][0] - p0)
check(f'live: summary max = the pushed posture ({expect:.2f} mm)', m and abs(float(m.group(1)) - expect) < 0.02,
      m and m.group(1))
m = re.search(r'at the end it rested ([\d.]+) mm', out)
check('live: where it rested after the push (back at the start: ~0 mm)', m and float(m.group(1)) < 0.05,
      m and m.group(1))
check('live: exits 0 (nothing commanded)', code == 0, code)

# a big push (70 mrad, as the robot run on 11-24 had) is a push, not a command
out, code = run(5, 4.0, lambda t: np.array([0, 0, 0, 0, -0.07, 0.075, 0]) if t > 2.0 else np.zeros(7),
                command=lambda t: np.zeros(7))
check('live: a 70 mrad push with the controller target still -- no "commanded" warning',
      'COMMANDED' not in out and code == 0, out[-600:])
m = re.search(r'at the end it rested ([\d.]+) mm', out)
check('live: ...and it says it rested off where it started', m and float(m.group(1)) > 5, m and m.group(1))

# the controller's target moves: commanded
out, code = run(5, 4.0, lambda t: np.zeros(7), command=lambda t: np.array([0, 0, 0, 0.02, 0, 0, 0]) * (t > 2.5))
check('live: the controller target moved -- "commanded", exit 1', 'COMMANDED' in out and code == 1, out[-600:])

# Ctrl-C: the summary, no traceback
out, code = run(60, 4.0, lambda t: PUSH if t > 2.0 else np.zeros(7), sigint_at=3.0)
check('live: Ctrl-C ends it with the summary and no traceback',
      'SUMMARY' in out and 'Traceback' not in out, out[-800:])
node.destroy_node()
rclpy.shutdown()

print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
