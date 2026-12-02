#!/usr/bin/env python3
"""DOMAIN BRIDGE (two PCs, twopc/README.md): topics from devices on ROS domain 0 into this
robot's own domain.

Each robot's ROS traffic lives in its own domain (so no other robot PC ever receives it), but
some devices on the network publish on domain 0 -- the height sensor, /c60000004/vertical_distance,
that robot/height_box.py and the pick stack read. This node listens to those topics on domain 0
and publishes them, unchanged (the bytes as they came), on the robot's domain. One way only.

    python3 robot/domain_bridge.py --from 0 --to 1 /c60000004/vertical_distance [...]
    (robot/io.launch.py starts it with BRIDGE_TOPICS from twopc/robot.env)
"""
import argparse
import threading

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rosidl_runtime_py.utilities import get_message

IN_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)    # matches any publisher
OUT_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)      # matches any subscriber


def main():
    import sys
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--from', dest='src', type=int, default=0)
    ap.add_argument('--to', dest='dst', type=int, required=True)
    ap.add_argument('topics', nargs='+')
    args = ap.parse_args(remove_ros_args(sys.argv)[1:])
    if args.src == args.dst:
        print(f'[domain_bridge] both domains are {args.src}: nothing to bridge')
        return

    ctx_in, ctx_out = Context(), Context()
    rclpy.init(context=ctx_in, domain_id=args.src)
    rclpy.init(context=ctx_out, domain_id=args.dst)
    node_in = Node('domain_bridge_in', context=ctx_in)
    node_out = Node('domain_bridge_out', context=ctx_out)
    log = node_in.get_logger()
    pending = list(args.topics)
    keep = []

    def connect():
        types = dict(node_in.get_topic_names_and_types())
        for topic in list(pending):
            if topic not in types:
                continue
            msg_type = get_message(types[topic][0])
            pub = node_out.create_publisher(msg_type, topic, OUT_QOS)
            first = {'yet': False}

            def relay(data, pub=pub, topic=topic, first=first):
                pub.publish(data)
                if not first['yet']:
                    first['yet'] = True
                    log.info(f'{topic}: domain {args.src} -> {args.dst}, messages coming')

            keep.append(node_in.create_subscription(msg_type, topic, relay, IN_QOS, raw=True))
            pending.remove(topic)
            log.info(f'{topic} ({types[topic][0]}): bridged domain {args.src} -> {args.dst}')

    log.info(f"waiting for {', '.join(pending)} on domain {args.src}")
    node_in.create_timer(2.0, connect)
    ex_in = SingleThreadedExecutor(context=ctx_in)
    ex_out = SingleThreadedExecutor(context=ctx_out)
    ex_in.add_node(node_in)
    ex_out.add_node(node_out)
    spin_out = threading.Thread(target=ex_out.spin, daemon=True)
    spin_out.start()
    try:
        ex_in.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for ctx in (ctx_in, ctx_out):
            if ctx.ok():
                rclpy.shutdown(context=ctx)


if __name__ == '__main__':
    main()
