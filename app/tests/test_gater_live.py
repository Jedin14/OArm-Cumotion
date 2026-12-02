#!/usr/bin/env python3
"""robot/octomap_gater.py, run for real on ROS_DOMAIN_ID 77 (not the robot's): a fake depth
camera (a wall 0.5 m ahead), its camera_info, the TF of the camera and both arms' links.
Checks (2026-11-24): a refresh passes 3 frames; exclude_box cuts the box out of them; an
object put in front is passed by itself (always) while the arms are out of the picture; not
while an arm is in it; and once it is out again.

    source native/setup.bash; PYTHONNOUSERSITE=1 python3 app/tests/test_gater_live.py
"""
import os
import signal
import subprocess
import sys
import time

os.environ['ROS_DOMAIN_ID'] = '77'
import numpy as np                                        # noqa: E402
import rclpy                                              # noqa: E402
from geometry_msgs.msg import TransformStamped            # noqa: E402
from rclpy.node import Node                               # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile        # noqa: E402
from rclpy.signals import SignalHandlerOptions            # noqa: E402
from sensor_msgs.msg import CameraInfo, Image             # noqa: E402
from std_msgs.msg import Float64MultiArray                # noqa: E402
from std_srvs.srv import Trigger                          # noqa: E402
from tf2_ros import TransformBroadcaster                  # noqa: E402

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAILS = []
LINKS = ('link3', 'link4', 'link5', 'link6', 'link7', 'hand', 'hand_tcp')


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info, flush=True)
    if not ok:
        FAILS.append(label)


class Fake(Node):
    def __init__(self):
        super().__init__('gater_live_test')
        self.depth_pub = self.create_publisher(Image, '/camera/camera/depth/image_rect_raw_in', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/camera/depth/camera_info', 10)
        self.ex_pub = self.create_publisher(Float64MultiArray, '/octomap_gater/exclude_box',
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self.on_passed, 10)
        self.refresh = self.create_client(Trigger, '/octomap_gater/refresh')
        self.tf = TransformBroadcaster(self)
        self.passed = []
        self.scene = np.full((480, 640), 500, np.uint16)
        self.hand_in_view = False
        self.create_timer(0.1, self.tick)

    def on_passed(self, msg):
        self.passed.append(np.frombuffer(bytes(msg.data), np.uint16).reshape(480, 640).copy())

    def tick(self):
        now = self.get_clock().now().to_msg()
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = now, 'camera_depth_optical_frame'
        info.width, info.height = 640, 480
        info.k = [390.0, 0.0, 320.0, 0.0, 390.0, 240.0, 0.0, 0.0, 1.0]
        self.info_pub.publish(info)
        img = Image()
        img.header = info.header
        img.width, img.height, img.encoding, img.step = 640, 480, '16UC1', 1280
        img.data = self.scene.tobytes()
        self.depth_pub.publish(img)
        tfs = []
        cam = TransformStamped()
        cam.header.stamp, cam.header.frame_id, cam.child_frame_id = now, 'world', 'camera_depth_optical_frame'
        cam.transform.translation.x, cam.transform.translation.y, cam.transform.translation.z = 0.03, 0.02, 0.57
        # optical z = world x, optical x = -world y, optical y = -world z
        cam.transform.rotation.x, cam.transform.rotation.y = -0.5, 0.5
        cam.transform.rotation.z, cam.transform.rotation.w = -0.5, 0.5
        tfs.append(cam)
        for arm, side in (('left', 1), ('right', -1)):
            for link in LINKS:
                t = TransformStamped()
                t.header.stamp, t.header.frame_id = now, 'world'
                t.child_frame_id = f'openarm_{arm}_{link}'
                x, y, z = -0.15, 0.25 * side, 0.65        # parked beside / behind the camera
                if arm == 'left' and link == 'hand_tcp' and self.hand_in_view:
                    x, y, z = 0.45, 0.05, 0.50             # out at the stack
                t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
                t.transform.rotation.w = 1.0
                tfs.append(t)
        self.tf.sendTransform(tfs)


def spin_for(node, seconds):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def main():
    env = dict(os.environ, ROS_DOMAIN_ID='77')
    env.pop('DISPLAY', None)
    proc = subprocess.Popen([sys.executable, os.path.join(WS, 'robot', 'octomap_gater.py')], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Fake()
    try:
        assert node.refresh.wait_for_service(timeout_sec=15), 'no gater'
        spin_for(node, 2.0)
        check('nothing passes before anything asks (the first refresh first)', not node.passed, len(node.passed))
        f = node.refresh.call_async(Trigger.Request())
        spin_for(node, 1.5)
        check('a refresh passes 3 frames', len(node.passed) == 3 and f.done(), len(node.passed))
        spin_for(node, 3.0)
        check('...then a still scene: nothing more (no change)', len(node.passed) == 3, len(node.passed))
        # the box being picked: face 0.5 m ahead (world x 0.53), y 0.06 z 0.51
        ex = Float64MultiArray()
        ex.data = [0.557, 0.06, 0.51, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.027, 0.05, 0.0465]
        node.scene[245:330, 245:330] = 510                    # the box (its face at x 0.53+-, depth 0.51)
        node.ex_pub.publish(ex)
        spin_for(node, 0.5)
        n0 = len(node.passed)
        node.refresh.call_async(Trigger.Request())
        spin_for(node, 1.5)
        last = node.passed[-1] if len(node.passed) > n0 else None
        check('exclude_box: the box\'s pixels cut out of what is passed, the wall beside kept',
              last is not None and np.all(last[245:330, 245:330] == 0) and last[50, 50] == 500
              and last[240, 450] == 500, None if last is None else (last[280, 290], last[50, 50]))
        spin_for(node, 3.0)
        n1 = len(node.passed)
        check('...and the cut box is no "change"', n1 == n0 + 3, (n0, n1))
        # an object put in, arms out of the picture: passed by itself
        node.scene[350:450, 50:200] = 350
        spin_for(node, 4.0)
        n2 = len(node.passed)
        check('always: an object put in front is passed by itself (2 frames)', n2 == n1 + 2, (n1, n2))
        spin_for(node, 3.0)
        check('...once (the scene still after that)', len(node.passed) == n2, (n2, len(node.passed)))
        # the left hand out at the stack: in the picture -> nothing passed
        node.hand_in_view = True
        spin_for(node, 1.0)
        node.scene[350:450, 50:200] = 500                     # the object taken away
        spin_for(node, 4.0)
        check('an arm in the picture: nothing passed, whatever changes', len(node.passed) == n2,
              (n2, len(node.passed)))
        node.hand_in_view = False
        spin_for(node, 4.5)
        check('...the arm out again: the change is passed', len(node.passed) == n2 + 2, (n2, len(node.passed)))
    finally:
        node.destroy_node()
        rclpy.shutdown()
        proc.send_signal(signal.SIGINT)
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        print('--- gater log (last lines) ---')
        print('\n'.join(out.strip().splitlines()[-8:]))
    print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
