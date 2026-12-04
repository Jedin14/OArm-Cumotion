#!/usr/bin/env python3
"""BARCODE PHOTO (2026-12-03): one D455 colour picture at its full resolution, on request.

    /barcode_request  std_msgs/Empty         a request (the web GUI's "Barcode photo" button, or
                                             ros2 topic pub --once /barcode_request std_msgs/msg/Empty {})
    /barcode          sensor_msgs/Image      the picture: 1280 x 800, the D455's largest colour profile
                                             (reliable, latched: a late subscriber still gets the last one)
    /barcode/camera_info  sensor_msgs/CameraInfo  its intrinsics at that resolution (latched)
    /barcode/status   std_msgs/String (JSON) busy / done / failed, with why (latched)

The camera runs at 640 x 480 for everything else (the box picker, the LiDAR check, the octomap
are calibrated for it). A request switches the colour stream to full_profile (realsense-ros
changes it while running), skips settle_frames frames (exposure), publishes one, and switches
back to the profile it found. The colour pictures pause for about 2 s each way; the depth
stream is untouched. Refused while the robot is busy (/beast_arm/status "busy": a detection
or pick would get a picture of the wrong size).

Runs next to the camera: twopc/run_io.sh (robot/io.launch.py) on the USB PC.
"""
import json
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, String

PROFILE = 'rgb_camera.color_profile'


class BarcodeCapture(Node):
    def __init__(self):
        super().__init__('barcode_capture')
        p = self.declare_parameter
        p('camera_node', '/camera/camera')
        p('color_topic', '/camera/camera/color/image_raw')
        p('info_topic', '/camera/camera/color/camera_info')
        p('full_profile', '1280x800x15')
        p('settle_frames', 8)               # after the switch: auto exposure settles
        p('timeout_s', 10.0)                # per step (switch, frames)
        p('busy_topic', '/beast_arm/status')
        gp = lambda n: self.get_parameter(n).value
        cam = gp('camera_node').rstrip('/')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(Image, '/barcode', latched)
        self.info_pub = self.create_publisher(CameraInfo, '/barcode/camera_info', latched)
        self.status_pub = self.create_publisher(String, '/barcode/status', latched)
        self.set_cli = self.create_client(SetParameters, f'{cam}/set_parameters')
        self.get_cli = self.create_client(GetParameters, f'{cam}/get_parameters')
        self.lock = threading.Lock()
        self.want = None                    # (w, h) while collecting frames
        self.frames, self.infos = [], {}
        self.busy_robot = False
        self.running = False
        self.create_subscription(Image, gp('color_topic'), self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, gp('info_topic'), self.on_info, qos_profile_sensor_data)
        self.create_subscription(String, gp('busy_topic'), self.on_robot_status, 10)
        self.create_subscription(Empty, '/barcode_request', self.on_request, 10)
        self.status('idle', ok=True, message='waiting for /barcode_request')
        self.get_logger().info(f'barcode photo: /barcode_request -> /barcode ({gp("full_profile")}), '
                               f'camera {cam}, pictures from {gp("color_topic")}')

    # -- inputs ---------------------------------------------------------------------
    def on_image(self, msg):
        with self.lock:
            if self.want and (msg.width, msg.height) == self.want:
                self.frames.append(msg)

    def on_info(self, msg):
        with self.lock:
            if self.want and (msg.width, msg.height) == self.want:
                st = msg.header.stamp
                self.infos[(st.sec, st.nanosec)] = msg

    def on_robot_status(self, msg):
        try:
            self.busy_robot = bool(json.loads(msg.data).get('busy'))
        except (ValueError, AttributeError):
            pass

    def on_request(self, _msg):
        if self.running:
            self.get_logger().warn('barcode photo: already taking one')
            return
        if self.busy_robot:
            self.status('failed', ok=False, message='the robot is busy (a detection or pick): '
                        'the camera can not change resolution now -- try again when it is idle')
            return
        self.running = True
        threading.Thread(target=self.capture, daemon=True).start()

    # -- the capture ------------------------------------------------------------------
    def status(self, state, ok, message, **extra):
        d = {'state': state, 'ok': ok, 'message': message, 'time': time.time(), **extra}
        self.status_pub.publish(String(data=json.dumps(d)))
        if ok:
            self.get_logger().info(f'barcode photo: {state}: {message}')
        else:
            self.get_logger().warning(f'barcode photo: {state}: {message}')

    def call(self, client, request):
        timeout = float(self.get_parameter('timeout_s').value)
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'no camera parameter service ({client.srv_name}): is the camera running?')
        fut = client.call_async(request)
        end = time.monotonic() + timeout
        while not fut.done():
            if time.monotonic() > end:
                raise RuntimeError(f'{client.srv_name} did not answer in {timeout:.0f} s')
            time.sleep(0.02)
        return fut.result()

    def get_profile(self):
        r = self.call(self.get_cli, GetParameters.Request(names=[PROFILE]))
        return r.values[0].string_value

    def set_param(self, name, value):
        r = self.call(self.set_cli, SetParameters.Request(parameters=[Parameter(name=name, value=value)]))
        res = r.results[0]
        if not res.successful:
            raise RuntimeError(f'the camera refused {name}: {res.reason}')

    def set_profile(self, profile):
        """realsense-ros takes a new profile only when the stream is re-enabled ("re-enable the
        stream for the change to take effect"): colour off, the profile, colour on."""
        on = lambda b: ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=b)
        self.set_param('enable_color', on(False))
        try:
            self.set_param(PROFILE, ParameterValue(type=ParameterType.PARAMETER_STRING,
                                                   string_value=profile))
        finally:
            self.set_param('enable_color', on(True))

    def frames_at(self, size, count):
        """Collect frames of that size; return the count-th (or None on timeout)."""
        timeout = float(self.get_parameter('timeout_s').value)
        with self.lock:
            self.want, self.frames, self.infos = size, [], {}
        end = time.monotonic() + timeout
        try:
            while time.monotonic() < end:
                with self.lock:
                    if len(self.frames) >= count:
                        return self.frames[count - 1], dict(self.infos)
                time.sleep(0.02)
            return None, {}
        finally:
            with self.lock:
                self.want = None

    def capture(self):
        t0 = time.monotonic()
        normal = None
        try:
            normal = self.get_profile()
            full = str(self.get_parameter('full_profile').value)
            fw, fh = (int(v) for v in full.split('x')[:2])
            self.status('busy', ok=True, message=f'switching the colour camera {normal} -> {full}')
            if normal != full:
                self.set_profile(full)
            frame, infos = self.frames_at((fw, fh), int(self.get_parameter('settle_frames').value) + 1)
            if frame is None:
                raise RuntimeError(f'no {fw} x {fh} picture came within '
                                   f'{float(self.get_parameter("timeout_s").value):.0f} s')
            st = frame.header.stamp
            info = infos.get((st.sec, st.nanosec)) or (list(infos.values())[-1] if infos else None)
            self.pub.publish(frame)
            if info is not None:
                self.info_pub.publish(info)
            took = time.monotonic() - t0
            shot = {'width': frame.width, 'height': frame.height, 'encoding': frame.encoding,
                    'stamp': st.sec + st.nanosec * 1e-9, 'frame_id': frame.header.frame_id}
            if normal != full:
                self.set_profile(normal)
                nw, nh = (int(v) for v in normal.split('x')[:2])
                back, _ = self.frames_at((nw, nh), 1)
                if back is None:
                    self.status('done', ok=False, message=f'picture sent on /barcode ({fw} x {fh}), but '
                                f'the camera did not come back to {normal}: check it', **shot)
                    return
            self.status('done', ok=True, message=f'picture sent on /barcode: {fw} x {fh} '
                        f'({took:.1f} s; camera back at {normal})', **shot)
        except Exception as exc:            # noqa: BLE001 - reported on /barcode/status
            if normal:
                try:
                    if self.get_profile() != normal:
                        self.set_profile(normal)
                except Exception:           # noqa: BLE001
                    pass
            self.status('failed', ok=False, message=str(exc))
        finally:
            self.running = False


def main():
    rclpy.init()
    node = BarcodeCapture()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
