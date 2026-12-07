#!/usr/bin/env python3
"""cuMOTION STATUS (2026-12-04): is the GPU planner up yet, and if not, how far along and how long.

    /cumotion/status  std_msgs/String (JSON, latched, about once a second)
        state     not_started | compiling | loading | warming_up | ready | restarting | error
        elapsed_s seconds since this cuMotion process started
        eta_s     about how many seconds are left (None: ready, unknown, or later than usual)
        progress  0..1 (an estimate from the earlier starts on this PC)
        message   one line for people
        pid, restarts, expected_s, compiling (bool)

cuMotion (cumotion_goal_set_planner_node, node cumotion_planner) logs nothing for most of its
start, so the stages come from outside:
    compiling   the process runs nvcc / ninja / cicc (cuRobo's CUDA kernels built into
                native/cache/torch_extensions: the first start on a PC, or after a torch change)
    loading     the process runs, its node is not up yet (imports, CUDA, the robot model)
    warming_up  it logged "warming up cuMotion"
    ready       its action server cumotion/move_group answers
    restarting  the process died (launch brings it back after 4 s)
    error       the NVIDIA driver and its library differ (an update without a reboot): it can not
                start until this PC is rebooted
How long each start took is kept per PC in native/cache/cumotion_starts.json (not synced), and
the estimate is the median of the last ones of the same kind (with or without compiling).

Runs next to cuMotion: robot/brain.launch.py (main PC) and robot/launch_everything.launch.py.
"""
import json
import os
import statistics
import subprocess
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import Log
from std_msgs.msg import String

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY = os.environ.get('CUMOTION_STARTS_FILE') or os.path.join(WS, 'native', 'cache', 'cumotion_starts.json')
PROCESS_NAMES = ('cumotion_goal_set_planner_node', 'cumotion_planner_node')
NODE_NAME = 'cumotion_planner'
COMPILERS = {'nvcc', 'cicc', 'ptxas', 'ninja', 'cc1plus', 'c++', 'g++', 'gcc', 'fatbinary', 'nvlink'}
# measured on beast 2026-11/12: 40-80 s with the kernels built; building them ~2.5 min more
DEFAULT_S = {False: 70.0, True: 70.0 + 150.0}
WARM_DEFAULT_S = 50.0               # "warming up" to "ready"
TICKS = os.sysconf('SC_CLK_TCK')


def boot_time():
    with open('/proc/stat') as f:
        for line in f:
            if line.startswith('btime'):
                return float(line.split()[1])
    return 0.0


BOOT = boot_time()


def proc_stat(pid):
    """(ppid, start wall time, comm) of a process, or None."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read()
    except OSError:
        return None
    comm = s[s.index('(') + 1:s.rindex(')')]
    rest = s[s.rindex(')') + 2:].split()
    return int(rest[1]), BOOT + int(rest[19]) / TICKS, comm


def cmdline(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return f.read().replace(b'\0', b' ').decode(errors='replace')
    except OSError:
        return ''


def find_planner():
    """(pid, start wall time) of the cuMotion process (the oldest, if several), or None."""
    found = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        cmd = cmdline(pid)
        if not any(n in cmd for n in PROCESS_NAMES) or 'cumotion_status' in cmd:
            continue
        st = proc_stat(pid)
        if st and st[2] not in ('ros2', 'bash', 'sh'):
            found.append((st[1], int(pid)))
    if not found:
        return None
    t, pid = min(found)
    return pid, t


def compiling_under(root):
    """True if a compiler runs below process root."""
    parents = {}
    comms = {}
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            st = proc_stat(pid)
            if st:
                parents[int(pid)], comms[int(pid)] = st[0], st[2]
    for pid, comm in comms.items():
        if comm not in COMPILERS:
            continue
        p, hops = parents.get(pid), 0
        while p and hops < 8:
            if p == root:
                return True
            p, hops = parents.get(p), hops + 1
    return False


def nvidia_mismatch():
    """The NVIDIA error line if the driver and its library differ, else ''."""
    try:
        r = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    out = (r.stdout + r.stderr).strip()
    return out.splitlines()[0] if 'mismatch' in out.lower() else ''


def mmss(s):
    s = int(round(max(0.0, s)))
    return f'{s // 60}:{s % 60:02d}'


class CumotionStatus(Node):
    def __init__(self):
        super().__init__('cumotion_status')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(String, '/cumotion/status', latched)
        # /rosout keeps its last 1000 lines for late subscribers (transient local)
        rosout_qos = QoSProfile(depth=1000, history=HistoryPolicy.KEEP_LAST,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Log, '/rosout', self.on_log, rosout_qos)
        from moveit_msgs.action import MoveGroup
        self.action = ActionClient(self, MoveGroup, 'cumotion/move_group')
        self.history = self.load_history()
        self.pid = None             # the cuMotion process being watched
        self.started = None         # its start, wall time
        self.compiled = False       # a compiler ran during this start
        self.warm_at = None         # "warming up" logged, wall time
        self.ready_at = None        # "ready" logged (or the action server seen), wall time
        self.recorded = False       # this start's time saved
        self.restarts = 0
        self.died_at = None
        self.last_error = ''
        self.mismatch = ''
        self.mismatch_checked = 0.0
        self.create_timer(1.0, self.tick)
        self.tick()

    # -- the history of starts ---------------------------------------------------------
    def load_history(self):
        try:
            with open(HISTORY) as f:
                d = json.load(f)
            return d if isinstance(d, list) else []
        except (OSError, ValueError):
            return []

    def save_start(self, total_s, warm_s):
        self.history.append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'total_s': round(total_s, 1),
                             'warm_s': None if warm_s is None else round(warm_s, 1),
                             'compiled': self.compiled})
        self.history = self.history[-30:]
        try:
            os.makedirs(os.path.dirname(HISTORY), exist_ok=True)
            tmp = HISTORY + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.history, f, indent=1)
            os.replace(tmp, HISTORY)
        except OSError as exc:
            self.get_logger().warning(f'could not save {HISTORY}: {exc}')

    def expected(self, compiled):
        """About how long a start takes on this PC: (total s, warm-up s)."""
        same = [h for h in self.history if bool(h.get('compiled')) == compiled][-7:]
        total = statistics.median([h['total_s'] for h in same]) if same else DEFAULT_S[compiled]
        if compiled and not same:           # no compiled start recorded: a cached one + building
            cached = [h['total_s'] for h in self.history if not h.get('compiled')][-7:]
            if cached:
                total = statistics.median(cached) + DEFAULT_S[True] - DEFAULT_S[False]
        warm = [h['warm_s'] for h in self.history if h.get('warm_s')][-7:]
        return total, statistics.median(warm) if warm else WARM_DEFAULT_S

    # -- inputs -------------------------------------------------------------------------
    def on_log(self, msg):
        if msg.name != NODE_NAME or self.started is None:
            return
        t = msg.stamp.sec + msg.stamp.nanosec * 1e-9
        if t < self.started - 1.0:          # an earlier process's line
            return
        if 'warming up cuMotion' in msg.msg:
            self.warm_at = t
        elif 'ready for planning' in msg.msg:
            self.ready_at = t
        elif msg.level >= Log.ERROR and not self.ready_at:
            self.last_error = msg.msg.strip().splitlines()[0][:200]

    # -- each second --------------------------------------------------------------------
    def new_process(self, pid, started):
        if self.pid is not None:
            self.restarts += 1
        self.pid, self.started = pid, started
        self.compiled = False
        self.warm_at = self.ready_at = None
        self.recorded = False
        self.died_at = None
        self.last_error = ''
        self.get_logger().info(f'cuMotion process {pid} started {time.time() - started:.0f} s ago')

    def tick(self):
        now = time.time()
        found = find_planner()
        if found and found[0] != self.pid:
            self.new_process(*found)
        if not found and self.pid is not None and self.died_at is None:
            self.died_at = now
            self.get_logger().warning(f'cuMotion process {self.pid} is gone')
        server = found is not None and self.action.server_is_ready()
        if found and not self.ready_at and server:
            self.ready_at = now
        if found and not self.ready_at and compiling_under(found[0]):
            self.compiled = True
        if self.ready_at and not self.recorded:
            self.recorded = True
            total = self.ready_at - self.started
            warm = self.ready_at - self.warm_at if self.warm_at else None
            if 3.0 < total < 3600.0:
                self.save_start(total, warm)
            self.get_logger().info(f'cuMotion ready after {total:.0f} s'
                                   + (' (its CUDA kernels were built)' if self.compiled else ''))
        # the NVIDIA check while it is not up (every 30 s: nvidia-smi takes a moment)
        if not server and now - self.mismatch_checked > 30.0:
            self.mismatch_checked = now
            self.mismatch = nvidia_mismatch()
        elif server:
            self.mismatch = ''
        self.publish(self.state(now, found, server))

    def state(self, now, found, server):
        d = {'pid': self.pid, 'restarts': self.restarts, 'compiling': self.compiled,
             'elapsed_s': None, 'eta_s': None, 'progress': None, 'expected_s': None, 'time': now}
        if self.mismatch:
            return {**d, 'state': 'error', 'ok': False,
                    'message': 'NVIDIA driver and library differ (driver updated, PC not rebooted): '
                               f'reboot this PC -- {self.mismatch}'}
        if not found:
            if self.pid is None:
                return {**d, 'state': 'not_started', 'ok': False,
                        'message': 'cuMotion is not running (yet): start the planning launch'}
            gone = now - (self.died_at or now)
            why = f': {self.last_error}' if self.last_error else ''
            return {**d, 'state': 'restarting', 'ok': False,
                    'message': f'cuMotion stopped {gone:.0f} s ago{why} -- it comes back by itself'}
        elapsed = now - self.started
        if server:
            return {**d, 'state': 'ready', 'ok': True, 'elapsed_s': round(elapsed, 1), 'progress': 1.0,
                    'message': 'cuMotion is ready' + (f' (restarted {self.restarts}x)' if self.restarts else '')}
        total, warm = self.expected(self.compiled)
        if self.warm_at:
            # warming up: its own clock (its start may have been slower or faster than usual)
            total = max(total, (self.warm_at - self.started) + warm)
            state, what = 'warming_up', 'warming up (the GPU planner tries its first plans)'
        elif self.compiled:
            state, what = 'compiling', "building its CUDA kernels (first start on this PC: minutes)"
        elif NODE_NAME in self.get_node_names():
            state, what = 'loading', 'loading the robot model'
        else:
            state, what = 'loading', 'starting (CUDA, imports)'
        progress = min(0.99, elapsed / total) if total > 0 else None
        late = elapsed > total
        eta = None if late else total - elapsed
        msg = (f'cuMotion {what}: {mmss(elapsed)}'
               + (f' -- taking longer than usual (~{mmss(total)})' if late else f' of ~{mmss(total)}'))
        if self.last_error:
            msg += f' (said: {self.last_error})'
        return {**d, 'state': state, 'ok': False, 'elapsed_s': round(elapsed, 1),
                'eta_s': None if eta is None else round(eta), 'progress': round(progress or 0, 3),
                'expected_s': round(total), 'message': msg}

    def publish(self, d):
        self.pub.publish(String(data=json.dumps(d)))


def main():
    rclpy.init()
    node = CumotionStatus()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
