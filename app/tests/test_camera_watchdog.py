#!/usr/bin/env python3
"""robot/camera_watchdog.py for real on ROS_DOMAIN_ID 77 (not the robot's), with short times:
a fake /camera/camera/hw_reset (std_srvs/Empty) and a fake colour stream. No pictures -> it
resets; pictures -> it stops and counts again; still none after max_resets -> it gives up and
says to replug. (2026-11-24)

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_camera_watchdog.py
"""
import json
import os
import signal
import subprocess
import sys
import time

os.environ['ROS_DOMAIN_ID'] = '77'
import rclpy                                              # noqa: E402
from rclpy.node import Node                               # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile        # noqa: E402
from rclpy.signals import SignalHandlerOptions            # noqa: E402
from sensor_msgs.msg import Image                         # noqa: E402
from std_msgs.msg import String                           # noqa: E402
from std_srvs.srv import Empty                            # noqa: E402

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info, flush=True)
    if not ok:
        FAILS.append(label)


class Fake(Node):
    def __init__(self):
        super().__init__('camera_watchdog_test')
        self.resets = 0
        self.streaming = False
        self.status = None
        self.create_service(Empty, '/camera/camera/hw_reset', self.on_reset)
        self.pub = self.create_publisher(Image, '/camera/camera/color/image_raw', 5)
        self.create_subscription(String, '/camera_watchdog/status', self.on_status,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.1, self.tick)

    def on_reset(self, _req, resp):
        self.resets += 1
        return resp

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def tick(self):
        if self.streaming:
            img = Image()
            img.width, img.height, img.encoding, img.step = 4, 4, 'rgb8', 12
            img.data = bytes(48)
            self.pub.publish(img)


def spin_for(node, s):
    end = time.time() + s
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


env = dict(os.environ, ROS_DOMAIN_ID='77')
proc = subprocess.Popen([sys.executable, os.path.join(WS, 'robot', 'camera_watchdog.py'), '--ros-args',
                         '-p', 'silent_s:=2.0', '-p', 'start_grace_s:=2.0', '-p', 'reset_every_s:=3.0',
                         '-p', 'max_resets:=2'], env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
node = Fake()
try:
    spin_for(node, 6.0)
    check('no pictures after the start: it resets the camera', node.resets >= 1, node.resets)
    node.streaming = True
    spin_for(node, 4.0)
    n = node.resets
    check('pictures: ok, no more resets', node.status and node.status['ok'] and node.status['resets'] == 0,
          node.status)
    spin_for(node, 3.0)
    check('...still none while they come', node.resets == n, (n, node.resets))
    node.streaming = False
    spin_for(node, 14.0)
    check('pictures stop: resets again, at most max_resets (2), then gives up and says replug',
          node.resets - n == 2 and node.status and node.status['gave_up']
          and 'unplug' in node.status['why'], (node.resets - n, node.status))
finally:
    node.destroy_node()
    rclpy.shutdown()
    proc.send_signal(signal.SIGINT)
    try:
        out, _ = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    print('--- watchdog log ---')
    print('\n'.join(l[:200] for l in out.strip().splitlines()[-6:]))
print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
