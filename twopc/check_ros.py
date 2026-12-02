#!/usr/bin/env python3
"""twopc/check.sh's ROS part: which of the other PC's nodes are seen, and what arrives how often.
Only listens (a few seconds), then exits by itself.

    python3 twopc/check_ros.py brain|io
"""
import sys
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

# the other PC's nodes this one must see
EXPECT = {
    'brain': ['/controller_manager', '/camera/camera', '/l2_driver', '/vacuum_bridge',
              '/camera_watchdog'],
    'io': ['/move_group', '/robot_state_publisher', '/net_relay', '/cumotion_planner'],
}
# topic -> what it is; how often it should come (per s)
TOPICS = {
    'brain': [('/joint_states', 'the motors (USB PC)', 50),
              ('/io/camera/color/image_raw', 'camera colour over the network', 12),
              ('/camera/camera/color/image_raw', 'camera colour after the relay', 12),
              ('/camera/camera/aligned_depth_to_color/image_raw', 'aligned depth after the relay', 12),
              ('/camera/camera/depth/image_rect_raw_in', 'depth for the octomap (network)', 12),
              ('/l2/cloud', 'the L2 (USB PC)', 8)],
    'io': [('/joint_states', 'the motors (this PC)', 50),
           ('/io/camera/color/image_raw', 'camera colour (this PC)', 12),
           ('/l2/cloud', 'the L2 (this PC)', 8)],
}
LISTEN_S = 5.0


def main():
    role = sys.argv[1] if len(sys.argv) > 1 else 'brain'
    rclpy.init()
    node = rclpy.create_node('two_pc_check')
    end = time.monotonic() + 4.0                 # discovery
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    names = {('/' + n if ns == '/' else f'{ns}/{n}').replace('//', '/')
             for n, ns in node.get_node_names_and_namespaces()}
    print(f'  ROS nodes seen: {len(names)}')
    missing = [n for n in EXPECT[role] if n not in names]
    for n in EXPECT[role]:
        print(f"    {'ok     ' if n in names else 'MISSING'} {n}")

    types = dict(node.get_topic_names_and_types())
    counts, subs = {}, []
    qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for topic, _what, _rate in TOPICS[role]:
        if topic in types:
            counts[topic] = 0
            subs.append(node.create_subscription(
                get_message(types[topic][0]), topic,
                lambda _m, t=topic: counts.__setitem__(t, counts[t] + 1), qos, raw=True))
    start = time.monotonic()
    while time.monotonic() - start < LISTEN_S:
        rclpy.spin_once(node, timeout_sec=0.05)
    span = time.monotonic() - start
    slow = []
    print(f'  messages in {span:.0f} s:')
    for topic, what, rate in TOPICS[role]:
        if topic not in counts:
            print(f'    none    {topic}  ({what}: no publisher)')
            slow.append(topic)
            continue
        hz = counts[topic] / span
        ok = hz >= 0.6 * rate
        print(f"    {'ok  ' if ok else 'SLOW'} {hz:5.1f}/s {topic}  ({what}, ~{rate}/s expected)")
        if not ok:
            slow.append(topic)
    node.destroy_node()
    rclpy.shutdown()
    return 1 if (missing or slow) else 0


if __name__ == '__main__':
    sys.exit(main())
