#!/usr/bin/env python3
"""NET IMAGE (two PCs over Wi-Fi, twopc/README.md): the camera's pictures compressed for the trip.

  pack    on the receiver (the robot's PC): raw sensor_msgs/Image -> sensor_msgs/CompressedImage
          colour: JPEG quality 95 (~80 KB a 640x480 frame instead of 900 KB)
          depth:  PNG, LOSSLESS (~80 KB instead of 600 KB): every millimetre arrives as measured
          It only works while someone subscribes to its output, and at most @FPS a second.
  unpack  on the main PC: CompressedImage -> raw Image under the usual /camera/camera/... names,
          same header (stamp, frame), same encoding -- the box picker, the GUI, the octomap see
          what they always saw.

All three 640x480 streams at 15 fps: ~30 Mbit/s instead of ~300.

    python3 robot/net_image.py pack   IN=OUT[@FPS] ...     (robot/io.launch.py)
    python3 robot/net_image.py unpack IN=OUT ...           (robot/brain.launch.py, link:=wifi)

Status, latched: /net_image_pack/status, /net_image_unpack/status (std_msgs/String, JSON).
"""
import json
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

JPEG_QUALITY = 95
PNG_LEVEL = 1                 # fastest PNG (4 ms a depth frame); 3 saves only ~10 %
QUIET_S = 5.0
LOCAL = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
# over the Wi-Fi: reliable, so a lost piece is sent again instead of the frame being dropped;
# keep-last 2, so a slow moment drops old frames rather than queueing them
WIRE = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.RELIABLE)
OUT = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.RELIABLE)
COLOUR = ('rgb8', 'bgr8')
DEPTH = ('16UC1', 'mono16')
GREY = ('mono8', '8UC1')


def encode(msg):
    """(format, bytes) or (None, why)."""
    h, w, enc = msg.height, msg.width, msg.encoding
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in COLOUR:
        img = np.ascontiguousarray(raw.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3))
        if enc == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        codec = 'jpeg'
    elif enc in DEPTH:
        img = raw.view('>u2' if msg.is_bigendian else '<u2').reshape(h, msg.step // 2)[:, :w]
        img = np.ascontiguousarray(img.astype('<u2', copy=False))
        ok, buf = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
        codec = 'png'
    elif enc in GREY:
        img = np.ascontiguousarray(raw.reshape(h, msg.step)[:, :w])
        ok, buf = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
        codec = 'png'
    else:
        return None, f'encoding {enc} not handled'
    if not ok:
        return None, 'cv2 could not encode it'
    return f'{enc}; {codec}', buf.tobytes()


def decode(msg):
    """sensor_msgs/Image or (None, why)."""
    enc = msg.format.split(';')[0].strip()
    img = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, f'could not decode a "{msg.format}" frame'
    if enc == 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = Image()
    out.header = msg.header
    out.height, out.width = int(img.shape[0]), int(img.shape[1])
    out.encoding = enc
    out.is_bigendian = 0
    out.step = int(img.strides[0])
    out.data = img.tobytes()
    return out, ''


class Stream:
    def __init__(self, src, dst, fps):
        self.src, self.dst, self.fps = src, dst, fps
        self.pub = self.sub = None
        self.count = self.bytes = 0
        self.last = self.last_sent = None
        self.quiet = False
        self.why = ''


class NetImage(Node):
    def __init__(self, mode, streams):
        super().__init__(f'net_image_{mode}')
        self.mode, self.streams = mode, streams
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, f'/net_image_{mode}/status', latched)
        for s in streams:
            if mode == 'pack':
                s.pub = self.create_publisher(CompressedImage, s.dst, WIRE)
            else:
                s.pub = self.create_publisher(Image, s.dst, OUT)
                s.sub = self.create_subscription(CompressedImage, s.src,
                                                 lambda m, s=s: self.unpack(s, m), WIRE)
            self.get_logger().info(f'{mode} {s.src} -> {s.dst}' + (f' (at most {s.fps:g}/s)' if s.fps else ''))
        self.last_report = time.monotonic()
        if mode == 'pack':
            self.create_timer(1.0, self.follow_demand)
        self.create_timer(2.0, self.report)

    def follow_demand(self):
        """pack: subscribe to the raw pictures only while someone wants the compressed ones."""
        for s in self.streams:
            wanted = s.pub.get_subscription_count() > 0
            if wanted and s.sub is None:
                s.sub = self.create_subscription(Image, s.src, lambda m, s=s: self.pack(s, m), LOCAL)
                self.get_logger().info(f'{s.dst}: wanted, packing {s.src}')
            elif not wanted and s.sub is not None:
                self.destroy_subscription(s.sub)
                s.sub = None
                self.get_logger().info(f'{s.dst}: nobody listening, stopped')

    def pack(self, s, msg):
        now = time.monotonic()
        if s.fps and s.last_sent is not None and now - s.last_sent < 0.9 / s.fps:
            return
        fmt, data = encode(msg)
        if fmt is None:
            if s.why != data:
                self.get_logger().warn(f'{s.src}: {data}')
                s.why = data
            return
        out = CompressedImage()
        out.header, out.format, out.data = msg.header, fmt, data
        s.pub.publish(out)
        s.last_sent = now
        self.seen(s, len(data), now)

    def unpack(self, s, msg):
        out, why = decode(msg)
        if out is None:
            if s.why != why:
                self.get_logger().warn(f'{s.src}: {why}')
                s.why = why
            return
        s.pub.publish(out)
        self.seen(s, len(msg.data), time.monotonic())

    def seen(self, s, nbytes, now):
        s.count += 1
        s.bytes += nbytes
        if s.last is None or s.quiet:
            self.get_logger().info(f"{s.src}: frames coming{' again' if s.quiet else ''}")
            s.quiet = False
        s.last = now

    def report(self):
        now = time.monotonic()
        span = max(now - self.last_report, 1e-3)
        self.last_report = now
        status = {}
        for s in self.streams:
            age = None if s.last is None else now - s.last
            active = self.mode == 'unpack' or s.sub is not None
            if active and age is not None and age > QUIET_S and not s.quiet:
                s.quiet = True
                self.get_logger().warn(f'{s.src}: no frame for {age:.0f} s')
            status[s.dst] = {'fps': round(s.count / span, 1),
                             'kb': round(s.bytes / max(s.count, 1) / 1024, 1),
                             'mbit_s': round(s.bytes * 8 / span / 1e6, 1),
                             'age_s': None if age is None else round(age, 2),
                             'active': active}
            s.count = s.bytes = 0
        self.status_pub.publish(String(data=json.dumps(status)))


def parse(mode, argv):
    streams = []
    for arg in argv:
        pair, _, fps = arg.partition('@')
        src, sep, dst = pair.partition('=')
        if not sep or not src.startswith('/') or not dst.startswith('/') or src == dst:
            raise SystemExit(f'net_image: "{arg}" is not IN=OUT[@FPS]')
        streams.append(Stream(src, dst, float(fps) if fps else 0.0))
    if not streams:
        raise SystemExit('net_image: nothing to do (IN=OUT ...)')
    return streams


def main():
    argv = remove_ros_args(sys.argv)[1:]
    if not argv or argv[0] not in ('pack', 'unpack'):
        raise SystemExit('usage: net_image.py pack|unpack IN=OUT[@FPS] ...')
    mode = argv[0]
    rclpy.init()
    node = NetImage(mode, parse(mode, argv[1:]))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
