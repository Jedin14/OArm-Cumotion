#!/usr/bin/env python3
"""robot/can_setup.py (2026-11-24): the CAN-FD buses up at launch. Fakes (no sudo, nothing
changes on the machine).

    python3 app/tests/test_can_setup.py
"""
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'robot'))
import can_setup                    # noqa: E402
FAILS = []


def check(label, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + label, '' if ok else info)
    if not ok:
        FAILS.append(label)


UP = {'present': True, 'up': True, 'fd': True, 'bitrate': 1000000, 'dbitrate': 5000000,
      'bus': 'ERROR-ACTIVE'}
DOWN = {'present': True, 'up': False, 'fd': False, 'bitrate': None, 'dbitrate': None, 'bus': 'STOPPED'}


def run_with(states, sudo_ok=True, motors=False):
    seq = {k: list(v) for k, v in states.items()}
    can_setup.state = lambda iface: seq[iface].pop(0) if len(seq[iface]) > 1 else seq[iface][0]
    can_setup.motors_running = lambda: motors
    steps, said = [], []

    def run(args):
        steps.append(args)
        return (True, '') if sudo_ok else (False, 'sudo: a password is required')
    ok = can_setup.ensure_can(['can0', 'can1'], say=said.append, run=run)
    return ok, steps, said


ok, steps, said = run_with({'can0': [DOWN, UP], 'can1': [DOWN, UP]})
check('both down (after a reboot): configured and up, exactly the user\'s commands',
      ok and steps == [['link', 'set', 'can0', 'type', 'can', 'bitrate', '1000000', 'dbitrate', '5000000', 'fd', 'on'],
                       ['link', 'set', 'can0', 'up'],
                       ['link', 'set', 'can1', 'type', 'can', 'bitrate', '1000000', 'dbitrate', '5000000', 'fd', 'on'],
                       ['link', 'set', 'can1', 'up']], steps)
ok, steps, said = run_with({'can0': [UP], 'can1': [UP]})
check('already up as CAN-FD 1 M / 5 M: left alone', ok and steps == [], steps)
wrong = dict(UP, dbitrate=2000000)
ok, steps, said = run_with({'can0': [wrong, UP], 'can1': [UP]})
check('up but the wrong data rate: down, configured, up', ok and steps[0] == ['link', 'set', 'can0', 'down']
      and steps[-1] == ['link', 'set', 'can0', 'up'] and len(steps) == 3, steps)
busoff = dict(UP, bus='BUS-OFF')
ok, steps, said = run_with({'can0': [busoff, UP], 'can1': [UP]})
check('bus-off: bounced', ok and steps[0] == ['link', 'set', 'can0', 'down'], steps)
ok, steps, said = run_with({'can0': [wrong], 'can1': [UP]}, motors=True)
check('ros2_control_node running: not touched, said', not ok and steps == []
      and any('not touched' in s for s in said), said)
ok, steps, said = run_with({'can0': [DOWN], 'can1': [DOWN]}, sudo_ok=False)
check('no sudoers rule (password wanted): says the one-time install and the lines by hand',
      not ok and any('sudoers-openarm-can' in s and 'sudo ip link set can0 type can' in s for s in said), said)
ok, steps, said = run_with({'can0': [{'present': False}], 'can1': [UP]})
check('no interface: says to plug in the adapter', not ok and any('USB-CAN adapter' in s for s in said))

rule = open(os.path.join(WS, 'robot', 'sudoers-openarm-can')).read()
cmds = [c.strip(' \\,\n') for c in rule.split('OPENARM_CAN =')[1].split('mr ALL')[0].split(',')]
want = {f'/usr/sbin/ip link set {i} {a}' for i in ('can0', 'can1')
        for a in ('down', 'up', 'type can bitrate 1000000 dbitrate 5000000 fd on')}
check('the sudoers rule allows exactly the commands it runs, nothing else', set(cmds) == want, cmds)
check('...and it runs them by that path', can_setup.IP == '/usr/sbin/ip')
src = open(os.path.join(WS, 'robot', 'launch_everything.launch.py')).read()
check('launch_everything runs it before the arms start (before demo_launch), imports sys',
      src.index('OpaqueFunction(function=can_up)') < src.index('        demo_launch,')
      and '\nimport sys\n' in src)
print('ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
