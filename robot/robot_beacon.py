#!/usr/bin/env python3
"""ROBOT BEACON (two PCs, twopc/README.md): the receiver PC -- the one the robot's USB / CAN is
plugged into -- keeps a UDP port open (47600) so the main PC can find it on the Wi-Fi.

Every receiver has a unique ID (c60000001, c60000002, ...). The main PC asks on the port
"who is c60000001?" (twopc/find_robots.py); only the PC with that ID answers, with its current
address (DHCP may change it), its ROS domain (unique per robot: the robot's ROS traffic is in
that domain only, so no other receiver ever gets it) and what is running. Every `announce`
seconds it also says "hello" on the network, so a main PC that is listening sees it appear.

It only answers questions; it takes no commands. No ROS needed (python3 alone).

    python3 robot/robot_beacon.py --id c60000001 --domain 1 --iface wlo1
    (twopc/run_io.sh starts it through robot/io.launch.py)
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

PROTOCOL = 'openarm-twopc/1'
PROCESSES = {                        # what the beacon reports as running: a program's name
    'motors': 'ros2_control_node',   # (argv[0] or a script given to python, by base name)
    'camera': 'realsense2_camera_node',
    'lidar': 'l2_driver_node',
    'vacuum': 'vacuum_bridge.py',
}


def iface_addr(iface):
    """(address, broadcast address) of an interface's IPv4, or (None, None)."""
    try:
        out = subprocess.run(['ip', '-4', '-o', 'addr', 'show', 'dev', iface],
                             capture_output=True, text=True, timeout=2).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    addr = brd = None
    for i, word in enumerate(out[:-1]):
        if word == 'inet' and addr is None:
            addr = out[i + 1].split('/')[0]
        elif word == 'brd' and brd is None:
            brd = out[i + 1]
    return addr, brd


def running():
    """{name: True/False} from /proc (not pgrep: another pgrep with the same pattern matched)."""
    names = set()
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = f.read().split(b'\0')[:2]
        except OSError:
            continue
        names.update(os.path.basename(a.decode(errors='replace')) for a in argv if a)
    return {key: prog in names for key, prog in PROCESSES.items()}


class Beacon:
    def __init__(self, args):
        self.args = args
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, 'SO_REUSEPORT'):
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(('', args.port))
        self.sock.settimeout(1.0)
        self.started = time.time()
        self.last_addr = None

    def info(self, kind):
        addr, _ = iface_addr(self.args.iface)
        if addr != self.last_addr:
            print(f'[beacon] {self.args.id}: {self.args.iface} is {addr or "DOWN (no address)"}',
                  flush=True)
            self.last_addr = addr
        return {'p': PROTOCOL, 'a': kind, 'id': self.args.id, 'ip': addr,
                'domain': self.args.domain, 'host': socket.gethostname(),
                'port': self.args.port, 'up': running(), 'since': round(self.started)}

    def answer(self, data, sender):
        t_recv = time.time()
        try:
            q = json.loads(data.decode())
        except (UnicodeDecodeError, ValueError):
            return
        if not isinstance(q, dict) or q.get('p') != PROTOCOL or q.get('q') != 'who':
            return
        if q.get('id') not in ('*', self.args.id):      # another robot's question: not ours
            return
        reply = self.info('here')
        reply.update({'t_q': q.get('t'), 't_recv': t_recv})
        reply['t_send'] = time.time()
        try:
            self.sock.sendto(json.dumps(reply).encode(), sender)
        except OSError as exc:
            print(f'[beacon] could not answer {sender[0]}: {exc}', flush=True)

    def announce(self):
        _, brd = iface_addr(self.args.iface)
        if not brd:
            return
        try:
            self.sock.sendto(json.dumps(self.info('hello')).encode(), (brd, self.args.port))
        except OSError:
            pass

    def run(self):
        print(f'[beacon] {self.args.id} (ROS domain {self.args.domain}) listening on UDP '
              f'{self.args.port}, {self.args.iface}', flush=True)
        self.info('start')
        next_hello = 0.0
        while True:
            if self.args.announce > 0 and time.monotonic() >= next_hello:
                self.announce()
                next_hello = time.monotonic() + self.args.announce
            try:
                data, sender = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            self.answer(data, sender)


def main():
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--id', default=env('ROBOT_ID'), help='this receiver\'s unique ID')
    ap.add_argument('--domain', type=int, default=int(env('ROS_DOMAIN_ID', '0')))
    ap.add_argument('--iface', default=env('NET_IFACE', 'wlo1'))
    ap.add_argument('--port', type=int, default=int(env('BEACON_PORT', '47600')))
    ap.add_argument('--announce', type=float, default=10.0, help='s between hellos (0: none)')
    args = ap.parse_args()
    if not args.id:
        sys.exit('robot_beacon: no --id (or ROBOT_ID)')
    try:
        Beacon(args).run()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
