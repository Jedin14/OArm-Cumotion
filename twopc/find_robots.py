#!/usr/bin/env python3
"""FIND THE ROBOTS on the network (two PCs, twopc/README.md): asks every receiver PC's beacon
(robot/robot_beacon.py, UDP 47600) who is there, or one ID only -- only that PC answers.

    python3 twopc/find_robots.py                       # every robot
    python3 twopc/find_robots.py --id c60000001        # just that one (exit 1: not found)
    python3 twopc/find_robots.py --id c60000001 --env twopc/generated/target.env   # connect

For each: its ID, address, ROS domain, what runs on it, and how far its clock is from this
PC's (from the round trip, like NTP). No ROS needed (python3 alone).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

PROTOCOL = 'openarm-twopc/1'


def iface_addr(iface):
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


def find(want, port, iface, timeout, scan=False):
    """{id: reply (+ 'from', 'offset_ms', 'rtt_ms')}; replies from two PCs with one ID: both
    kept under 'clash'."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.bind(('', 0))
    addr, brd = iface_addr(iface)
    targets = {'255.255.255.255', '127.0.0.1'} | {a for a in (addr, brd) if a}
    if scan and addr:                                 # broadcasts blocked: every address of the /24
        base = addr.rsplit('.', 1)[0]
        targets |= {f'{base}.{i}' for i in range(1, 255)}
    found = {}
    end = time.monotonic() + timeout
    sent = False
    while time.monotonic() < end:
        if not sent:
            t = time.time()
            msg = json.dumps({'p': PROTOCOL, 'q': 'who', 'id': want, 't': t}).encode()
            for target in sorted(targets):
                try:
                    sock.sendto(msg, (target, port))
                except OSError:
                    pass
            sent = True
        sock.settimeout(max(0.05, end - time.monotonic()))
        try:
            data, sender = sock.recvfrom(4096)
        except socket.timeout:
            break
        t_back = time.time()
        try:
            r = json.loads(data.decode())
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(r, dict) or r.get('p') != PROTOCOL or r.get('a') != 'here':
            continue
        if want != '*' and r.get('id') != want:
            continue
        try:
            r['offset_ms'] = round(((r['t_recv'] - r['t_q']) + (r['t_send'] - t_back)) / 2 * 1000, 1)
            r['rtt_ms'] = round(((t_back - r['t_q']) - (r['t_send'] - r['t_recv'])) * 1000, 1)
        except (KeyError, TypeError):
            pass
        r['from'] = sender[0]
        old = found.get(r['id'])
        if old and old.get('host') != r.get('host'):
            old.setdefault('clash', [old.get('host')]).append(r.get('host'))
        elif not old:
            found[r['id']] = r
    return found


def main():
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--id', default='*', help="a robot's ID (default: every robot)")
    ap.add_argument('--port', type=int, default=int(env('BEACON_PORT', '47600')))
    ap.add_argument('--iface', default=env('NET_IFACE', 'wlo1'))
    ap.add_argument('--timeout', type=float, default=1.5)
    ap.add_argument('--scan', action='store_true',
                    help='also ask every address of this /24 (where the Wi-Fi drops broadcasts)')
    ap.add_argument('--env', help='write the robot (--id) to this file for twopc/env.sh')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    found = find(args.id, args.port, args.iface, args.timeout, args.scan)
    if not found and not args.scan:
        found = find(args.id, args.port, args.iface, args.timeout)      # one more try
    if not args.quiet:
        if not found:
            print(f"no robot{'' if args.id == '*' else ' ' + args.id} answered on UDP {args.port} "
                  f'({args.iface}). Is twopc/run_io.sh running there, on the same network? '
                  'Wi-Fi dropping broadcasts: --scan')
        for rid, r in sorted(found.items()):
            up = ' '.join(f"{k}:{'up' if v else 'off'}" for k, v in (r.get('up') or {}).items())
            print(f"{rid:12s} {r.get('ip') or '?':15s} domain {r.get('domain'):<3} "
                  f"host {r.get('host')}  clock {r.get('offset_ms', '?')} ms off "
                  f"(round trip {r.get('rtt_ms', '?')} ms)  {up}")
            if r.get('clash'):
                print(f"  PROBLEM: two PCs say they are {rid}: {', '.join(r['clash'])} -- give one "
                      'another ROBOT_ID')
        domains = {}
        for rid, r in found.items():
            domains.setdefault(r.get('domain'), []).append(rid)
        for d, ids in domains.items():
            if len(ids) > 1:
                print(f"PROBLEM: {', '.join(ids)} share ROS domain {d}: each robot needs its own "
                      '(ROS_DOMAIN_ID in its twopc/robot.env)')
    if args.id == '*':
        return 0 if found else 1
    r = found.get(args.id)
    if not r:
        return 1
    if r.get('clash') or not r.get('ip'):
        return 2
    if args.env:
        os.makedirs(os.path.dirname(os.path.abspath(args.env)), exist_ok=True)
        tmp = args.env + '.tmp'
        with open(tmp, 'w') as f:
            f.write(f"# written by twopc/find_robots.py {time.strftime('%F %T')}: the robot this PC drives\n"
                    f"ROBOT_ID={r['id']}\nROBOT_IP={r['ip']}\nROBOT_DOMAIN={r['domain']}\n"
                    f"ROBOT_HOST={r.get('host', '')}\n")
        os.replace(tmp, args.env)
    return 0


if __name__ == '__main__':
    sys.exit(main())
