#!/usr/bin/env python3
"""CAMERA WATCHDOG (2026-11-24): the D455 sends no pictures -> reset it.

2026-11-24 20:02-20:15 the D455 came back on the USB after a cable was knocked, but
realsense2_camera stopped at "Error starting device: depth_module.enable_auto_exposure"
(a failed USB control call, get_xu) and then sat there sending nothing: no picture, no
depth, nothing in RViz, and nothing said it again. The launch now resets the camera at
every start (initial_reset); this node covers the rest: no colour frame for `silent_s`
(20 s; `start_grace_s` 30 s after the start) -> the driver's own reset service
(/camera/camera/hw_reset), at most every `reset_every_s` (60 s), `max_resets` (5) in a
row -- a frame arriving starts the count again. It says each reset, and once that it
gave up (then: unplug the D455's cable at both ends and plug it in again).

Status, latched: /camera_watchdog/status (std_msgs/String, JSON: ok, frame_age_s,
resets, why).

    python3 robot/camera_watchdog.py     (launch_everything starts it; camera_watchdog:=off: not)
"""

import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

SERVICE = '/camera/camera/hw_reset'


class CameraWatchdog(Node):
    def __init__(self):
        super().__init__('camera_watchdog')
        p = self.declare_parameter
        p('topic', '/camera/camera/color/image_raw')
        p('silent_s', 20.0)
        p('start_grace_s', 30.0)
        p('reset_every_s', 60.0)
        p('max_resets', 5)
        self.started = time.monotonic()
        self.last_frame = None
        self.frames = 0
        self.resets = 0
        self.last_reset = None
        self.gave_up = False
        self.client = None
        self.why = 'waiting for the first picture'
        self.create_subscription(Image, self.get_parameter('topic').value, self.on_frame,
                                 qos_profile_sensor_data)
        self.status_pub = self.create_publisher(
            String, '/camera_watchdog/status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(2.0, self.tick)
        self.get_logger().info(f'watching {self.get_parameter("topic").value}: no picture for '
                               f'{self.get_parameter("silent_s").value:g} s -> {SERVICE}')

    def on_frame(self, _msg):
        if self.last_frame is None or (self.resets and self.frames == 0):
            self.get_logger().info('the camera sends pictures'
                                   + (f' (after {self.resets} reset(s))' if self.resets else ''))
        self.last_frame = time.monotonic()
        self.frames += 1
        if self.resets or self.gave_up:
            self.resets, self.gave_up = 0, False

    def _client(self):
        """A client of the driver's reset service, of whatever type it has (Empty or
        Trigger), or None while it is not there."""
        if self.client is not None:
            return self.client
        for name, types in self.get_service_names_and_types():
            if name != SERVICE or not types:
                continue
            if types[0] == 'std_srvs/srv/Trigger':
                from std_srvs.srv import Trigger as kind
            elif types[0] == 'std_srvs/srv/Empty':
                from std_srvs.srv import Empty as kind
            else:
                self.why = f'{SERVICE} has an unknown type {types[0]}'
                return None
            self.client = (self.create_client(kind, SERVICE), kind)
            return self.client
        return None

    def tick(self):
        now = time.monotonic()
        silent = float(self.get_parameter('silent_s').value)
        age = None if self.last_frame is None else now - self.last_frame
        quiet = (now - self.started > float(self.get_parameter('start_grace_s').value)) and (
            age is None or age > silent)
        ok = not quiet and age is not None
        if ok:
            self.why = ''
        elif quiet and not self.gave_up:
            self.maybe_reset(now, age)
        self.status_pub.publish(String(data=json.dumps({
            'ok': ok, 'frame_age_s': None if age is None else round(age, 1),
            'resets': self.resets, 'gave_up': self.gave_up, 'why': self.why})))

    def maybe_reset(self, now, age):
        if self.last_reset is not None and now - self.last_reset < float(
                self.get_parameter('reset_every_s').value):
            return
        if self.resets >= int(self.get_parameter('max_resets').value):
            self.gave_up = True
            self.why = (f'no picture after {self.resets} resets: unplug the D455\'s USB cable at '
                        f'both ends and plug it in again, then restart terminal 1')
            self.get_logger().error(f'camera: {self.why}')
            return
        client = self._client()
        if client is None:
            self.why = f'no picture, and no {SERVICE} (is realsense2_camera running?)'
            self.last_reset = now                   # (asked again after reset_every_s)
            self.get_logger().warn(f'camera: {self.why}')
            return
        cli, kind = client
        self.resets += 1
        self.frames = 0
        self.last_reset = now
        seen = 'never' if age is None else f'{age:.0f} s ago'
        self.why = f'no picture (last {seen}): reset {self.resets}'
        self.get_logger().warn(f'camera: no picture (last one {seen}) - resetting the D455 '
                               f'({self.resets}/{int(self.get_parameter("max_resets").value)})')
        cli.call_async(kind.Request())


def main():
    rclpy.init()
    node = CameraWatchdog()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
