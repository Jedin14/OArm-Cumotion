#!/usr/bin/env python3
"""NET RELAY (two PCs, twopc/README.md): each big camera picture crosses the network ONCE.

The USB PC publishes the D455's colour and aligned depth under /io/camera/...; this node, on the
main PC, takes one copy of each and publishes it here under the usual /camera/camera/... name.
The box picker, the web GUI, click_to_move and the rest then read it on this PC (shared memory),
instead of each pulling its own ~1 MB-a-frame copy over the network.

The bytes are passed on as they came (no decoding). Over the network: best effort (a lost frame is
dropped, not resent late); here: reliable, so every kind of subscriber gets it.

    python3 robot/net_relay.py IN=OUT [IN=OUT ...]     (brain.launch.py starts it)

Status, latched: /net_relay/status (std_msgs/String, JSON: per output topic, frames/s and the age
of the last frame).
"""
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.executors import ExternalShutdownException
from rclpy.utilities import remove_ros_args
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import String

QUIET_S = 5.0            # no frame for this long: said once (and once when it comes back)
NET_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2,
                     reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)
LOCAL_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)


class NetRelay(Node):
    def __init__(self, pairs):
        super().__init__('net_relay')
        self.waiting = dict(pairs)           # in -> out, until the input's type is known
        self.relays = {}                     # out -> {'count', 'last', 'quiet', ...}
        self.subs = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/net_relay/status', latched)
        self.create_timer(1.0, self.connect)
        self.create_timer(2.0, self.report)
        self.last_report = time.monotonic()
        for src, dst in pairs:
            self.get_logger().info(f'{src} -> {dst}: waiting for it to appear')

    def connect(self):
        if not self.waiting:
            return
        types = dict(self.get_topic_names_and_types())
        for src, dst in list(self.waiting.items()):
            names = types.get(src)
            if not names:
                continue
            msg_type = get_message(names[0])
            pub = self.create_publisher(msg_type, dst, LOCAL_QOS)
            state = {'src': src, 'count': 0, 'last': None, 'quiet': False}
            self.relays[dst] = state
            self.subs.append(self.create_subscription(
                msg_type, src, lambda data, p=pub, s=state: self.relay(p, s, data), NET_QOS,
                raw=True))
            del self.waiting[src]
            self.get_logger().info(f'{src} -> {dst} ({names[0]})')

    def relay(self, pub, state, data):
        pub.publish(data)
        state['count'] += 1
        now = time.monotonic()
        if state['last'] is None or state['quiet']:
            self.get_logger().info(f"{state['src']}: frames coming" +
                                   (' again' if state['quiet'] else ''))
            state['quiet'] = False
        state['last'] = now

    def report(self):
        now = time.monotonic()
        span = max(now - self.last_report, 1e-3)
        self.last_report = now
        status = {'waiting_for': sorted(self.waiting)}
        for dst, s in self.relays.items():
            age = None if s['last'] is None else now - s['last']
            if age is not None and age > QUIET_S and not s['quiet']:
                s['quiet'] = True
                self.get_logger().warn(f"{s['src']}: no frame for {age:.0f} s (the USB PC's "
                                       'camera, or the network)')
            status[dst] = {'fps': round(s['count'] / span, 1),
                           'age_s': None if age is None else round(age, 2)}
            s['count'] = 0
        self.status_pub.publish(String(data=json.dumps(status)))


def parse(argv):
    pairs = []
    for arg in argv:
        src, sep, dst = arg.partition('=')
        if not sep or not src.startswith('/') or not dst.startswith('/') or src == dst:
            raise SystemExit(f'net_relay: "{arg}" is not IN=OUT (two different /topic names)')
        pairs.append((src, dst))
    if not pairs:
        raise SystemExit('net_relay: nothing to relay (IN=OUT ...)')
    return pairs


def main():
    pairs = parse(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = NetRelay(pairs)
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
