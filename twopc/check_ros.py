#!/usr/bin/env python3
"""twopc/check.sh's ROS part: which of the other PC's nodes are seen, and what arrives how often.
Only listens (a few seconds), then exits by itself. Never pulls the raw camera over Wi-Fi.

    python3 twopc/check_ros.py brain|io [wifi|wired]
"""
import sys
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

LISTEN_S = 5.0


def expected(role, link):
    """(nodes of the other PC, [(topic, what, per s)])"""
    if role == 'brain':
        nodes = ['/controller_manager', '/camera/camera', '/camera_watchdog', '/l2_driver',
                 '/vacuum_bridge', '/net_image_pack']
        net = ('/io/camera/color/compressed', 'camera colour, compressed (network)', 12) \
            if link == 'wifi' else ('/io/camera/color/image_raw', 'camera colour, raw (network)', 12)
        topics = [('/joint_states', 'the motors (receiver)', 50), net,
                  ('/camera/camera/color/image_raw', 'camera colour here', 12),
                  ('/camera/camera/aligned_depth_to_color/image_raw', 'aligned depth here', 12),
                  ('/l2/cloud', 'the L2 (receiver)', 8)]
    else:
        nodes = ['/move_group', '/robot_state_publisher', '/cumotion_planner']
        topics = [('/joint_states', 'the motors (this PC)', 50),
                  ('/io/camera/color/image_raw', 'camera colour (this PC)', 12),
                  ('/l2/cloud', 'the L2 (this PC)', 8)]
    return nodes, topics


def main():
    role = sys.argv[1] if len(sys.argv) > 1 else 'brain'
    link = sys.argv[2] if len(sys.argv) > 2 else 'wifi'
    want_nodes, want_topics = expected(role, link)
    rclpy.init()
    node = rclpy.create_node('two_pc_check')
    end = time.monotonic() + 4.0                 # discovery
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    names = {('/' + n if ns == '/' else f'{ns}/{n}').replace('//', '/')
             for n, ns in node.get_node_names_and_namespaces()}
    print(f'  ROS nodes seen: {len(names)}')
    missing = [n for n in want_nodes if n not in names]
    for n in want_nodes:
        print(f"    {'ok     ' if n in names else 'MISSING'} {n}")

    types = dict(node.get_topic_names_and_types())
    counts, subs = {}, []
    qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    for topic, _what, _rate in want_topics:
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
    for topic, what, rate in want_topics:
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
