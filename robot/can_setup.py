#!/usr/bin/env python3
"""The arms' CAN-FD buses up before the motors start (2026-11-24, the user: these two lines
"should happen with launch everything"):

    sudo ip link set can0 type can bitrate 1000000 dbitrate 5000000 fd on && sudo ip link set can0 up
    sudo ip link set can1 type can bitrate 1000000 dbitrate 5000000 fd on && sudo ip link set can1 up

launch_everything.launch.py calls ensure_can() first thing (not with use_fake_hardware:=true).
A bus already up as CAN-FD 1 M / 5 M (and not bus-off) is left alone; otherwise it is set
down, configured and set up -- with `sudo -n` (no password prompt: launch has no terminal for
one), which needs the one-time sudoers rule robot/sudoers-openarm-can:

    sudo visudo -cf robot/sudoers-openarm-can && \\
    sudo install -m 0440 -o root -g root robot/sudoers-openarm-can /etc/sudoers.d/openarm-can

It allows exactly those `ip link set` commands for can0 / can1, nothing else. Without it the
launch says so and prints the two lines to run by hand. Never touched while a
ros2_control_node runs (the motors are on the bus).

    python3 robot/can_setup.py [can0 can1]       (the same, by hand)
"""

import json
import subprocess
import sys

IP = '/usr/sbin/ip'                 # the path the sudoers rule names
BITRATE, DBITRATE = 1000000, 5000000
import os
SUDOERS = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'sudoers-openarm-can')


def state(iface):
    """{'present', 'up', 'fd', 'bitrate', 'dbitrate', 'bus'} of a CAN interface (ip -details)."""
    r = subprocess.run([IP, '-details', '-json', 'link', 'show', iface], capture_output=True,
                       text=True)
    if r.returncode != 0:
        return {'present': False}
    try:
        d = json.loads(r.stdout)[0]
    except (ValueError, IndexError):
        return {'present': False}
    info = (d.get('linkinfo') or {}).get('info_data') or {}
    return {'present': True,
            'up': 'UP' in (d.get('flags') or []),
            'fd': 'FD' in (info.get('ctrlmode') or []),
            'bitrate': (info.get('bittiming') or {}).get('bitrate'),
            'dbitrate': (info.get('data_bittiming') or {}).get('bitrate'),
            'bus': info.get('state')}


def ready(s):
    return (s.get('present') and s.get('up') and s.get('fd') and s.get('bitrate') == BITRATE
            and s.get('dbitrate') == DBITRATE and s.get('bus') not in ('BUS-OFF', 'STOPPED'))


def motors_running():
    r = subprocess.run(['pgrep', '-x', 'ros2_control_no'], capture_output=True, text=True)
    r2 = subprocess.run(['pgrep', '-f', 'lib/controller_manager/ros2_control_node'],
                        capture_output=True, text=True)
    return bool(r.stdout.strip() or r2.stdout.strip())


def _sudo(args):
    r = subprocess.run(['sudo', '-n', IP] + args, capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or r.stdout).strip()


def ensure_can(ifaces, say=print, run=None):
    """Each interface up as CAN-FD 1 M / 5 M. -> True when all are. `run` (tests): replaces
    _sudo."""
    run = run or _sudo
    ok_all = True
    for iface in ifaces:
        s = state(iface)
        if not s.get('present'):
            say(f'[can] {iface}: no such interface -- is its USB-CAN adapter plugged in?')
            ok_all = False
            continue
        if ready(s):
            say(f'[can] {iface}: up, CAN-FD 1 M / 5 M ({s.get("bus")})')
            continue
        if motors_running():
            say(f'[can] {iface}: not as it should be ({s}) but ros2_control_node is running on the '
                f'bus -- not touched; stop terminal 1 first')
            ok_all = False
            continue
        steps = ([['link', 'set', iface, 'down']] if s.get('up') else []) + [
            ['link', 'set', iface, 'type', 'can', 'bitrate', str(BITRATE), 'dbitrate',
             str(DBITRATE), 'fd', 'on'],
            ['link', 'set', iface, 'up']]
        failed = None
        for step in steps:
            ok, err = run(step)
            if not ok:
                failed = (step, err)
                break
        if failed is not None:
            step, err = failed
            ok_all = False
            if 'password' in err.lower() or 'sudo' in err.lower():
                say(f'[can] {iface}: could not set it up -- sudo wants a password and launch has no '
                    f'terminal for one. Once, on beast:\n'
                    f'      sudo visudo -cf {SUDOERS} && sudo install -m 0440 -o root -g root '
                    f'{SUDOERS} /etc/sudoers.d/openarm-can\n'
                    f'    or this time by hand:\n'
                    f'      sudo ip link set {iface} type can bitrate {BITRATE} dbitrate {DBITRATE} '
                    f'fd on && sudo ip link set {iface} up')
            else:
                say(f'[can] {iface}: `ip {" ".join(step)}` failed: {err}')
            continue
        s = state(iface)
        if ready(s):
            say(f'[can] {iface}: set up, CAN-FD 1 M / 5 M ({s.get("bus")})')
        else:
            ok_all = False
            say(f'[can] {iface}: set, but it reads {s}')
    return ok_all


if __name__ == '__main__':
    sys.exit(0 if ensure_can(sys.argv[1:] or ['can0', 'can1']) else 1)
