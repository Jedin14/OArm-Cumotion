#!/usr/bin/env python3
"""BOX MODEL NODE: the box picker (box_picker/) as a ROS 2 node.

The box picker -- SAM 3.1 finds each box's outline, the depth gives its 3D
faces, the picking rules choose the next box (on top first, nothing in
front, nearest, leftmost), over 5 frames, the box they agree on -- runs as
its own process (box_picker/src/pick_server.py --ros, Python 3.11 in
box_picker/src/.venv), fed by its ros_bridge.py. Its grip point (the centre
of the face, colour camera frame) is put into the world frame here, with the
depth check's correction (ctm/depth_cal.py), as a pick_interfaces/PickTarget:

    position   the centre of the face to grip, world frame, m
    approach   "front" (the face towards the camera) or "top" (from above):
               the picker's rules choose
    tool, arm  "vacuum" -> "left", "finger" -> "right" (the request's tool,
               else the `tool` parameter): always both, always matching
    face_*     the gripped face, world frame: size (long, short mm), normal,
               long edge's direction -- the pick stack matches it to the box
    u v (pixels), confidence (the share of frames that agree), num_boxes;
    bbox not given

    service   /beast_arm/box_model/detect   pick_interfaces/srv/DetectTarget
              /beast_arm/box_model/check    pick_interfaces/srv/CheckPick: after the
                                            pick, with the arm out of view, is the box
                                            gone? (the picker's pick check)
    publishes /beast_arm/box_model/target   pick_interfaces/msg/PickTarget, each detection
              /beast_arm/box_model/target_pose  std_msgs/Float64MultiArray, each FRONT pick (24 Nov
                                            2026), 6 numbers: [x, y, z, roll, pitch, yaw] -- the
                                            grip point (m, as target.position) and the front's
                                            angle (degrees: ROS's roll / pitch / yaw about the
                                            world's fixed x, y, z), world frame, for the arm to
                                            set the suction cup flat on the front, e.g. of a
                                            fallen box lying turned. The face's frame
                                            (box_picker/v1/grip_pose.py): x into the face (the
                                            way the cup moves in), y along its long edge
                                            (pointed left, else up), z = x cross y. A front
                                            square to the robot: 0 0 0. Over the 5 frames, the
                                            median direction. A top pick: nothing here, as
                                            before (the arm comes straight down)
              /beast_arm/box_model/image    sensor_msgs/Image (latched): the picker's drawing
                                            of each answer -- every box, the chosen face
                                            -- and of each check
              /beast_arm/box_model/check_result  std_msgs/String (latched): each check,
                                            JSON {picked, outcome, message, verdict}
              /beast_arm/box_model/scene    std_msgs/String (latched): what box_model/image
                                            shows, JSON, for a GUI to draw over it --
                                            {kind: detect, size, boxes: [{poly, face, kind,
                                            size_mm, target, why_not}], target, took, seconds}
                                            or {kind: check, size, outline, picked, outcome,
                                            title, why, verdict, frames}
              /beast_arm/box_model/picker_view  sensor_msgs/Image (latched): the picker's own
                                            drawing of each answer (every box, its faces and
                                            grip points) and of each check (red gone, green
                                            unchanged, blue nearer, purple another box)
              /beast_arm/box_model/close_up sensor_msgs/Image (latched): the target box cut
                                            out, its pick face boxed in red
              /beast_arm/box_model/settings std_msgs/String (latched), JSON: frames,
                                            check_frames, score, order, skipped, passed,
                                            tilt {source, deg}, last {text, ok, message,
                                            path, photos, time}
    listens   /beast_arm/vacuum_size        std_msgs/Int32 (latched): the suction cup's diameter,
                                            mm (24 Nov 2026); none: no pick
              /beast_arm/box_model/cmd      std_msgs/String: what the picker window's keys
                                            do -- "set frames 7", "set score 0.45", "set
                                            check_frames 3", "set order v2", "pass" (next
                                            target), "skip", "reset" (forget skipped),
                                            "save" (colour + depth snapshot), "flag" (photos
                                            of the target for a person), "settings"

    parameters  ns (/beast_arm), frames (5), world_frame (world),
                vacuum_size_topic (/beast_arm/vacuum_size, std_msgs/Int32, latched: the
                suction cup's diameter in mm; a box by its front only if the cup fits on
                it, else by its top. None received, or 0: no pick. A next box with its
                front narrower than the cup and no top seen: no pick, and a FLAG
                warning -- a person is needed),
                picker_dir (box_picker/src), picker_version (v2: order grid from box_picker/v2 --
                v1 + the box size checked on each box's faces, a box of another size left out (boxes
                in the carton but none of the size entered: no pick, a FLAG warning, "check the box
                size entered"), the 5 pictures vote on each box; v1: box_picker/v1 as before; v2 not
                installed: v1), tool (vacuum),
                score (0.4: SAM's confidence to count as a box, as pick_loop.py),
                order (grid, the default since 2026-11-16: box_picker/v1, for boxes
                of one size in a grid -- fallen first, then the front layer, top row
                first, left to right; v1: stack tops, highest first, then nearest, then
                leftmost; v2: the leftmost free box -- for boxes standing apart
                or in neat rows), top_faces (false: box_picker/src/pick_rules.py,
                a box on a box by its front, a top only when no front was found;
                true: the larger of front and top anywhere, as before 2026-11-05)

The camera's tilt for the picker, each request: its accelerometer (the camera
launch's accel), read here; else the one ros_bridge.py sends with the frames;
else the last reading, saved (calibration/camera_tilt.yaml) -- the camera is
fixed to the robot; only without any, the TF's tilt (--pitch at start), which
is not gravity's.
Install the picker once: cd box_picker/src && ./setup.sh

    source native/setup.bash; python3 box_model_node.py
"""

import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from rclpy.qos import DurabilityPolicy, QoSProfile
import tf2_ros

from std_msgs.msg import Float64MultiArray, Int32, MultiArrayDimension
from pick_interfaces.msg import ObjectSize, PickTarget
from pick_interfaces.srv import CheckPick, DetectTarget

from ctm import depth_cal
from ctm.common import BASE_FRAME, CALIB_DIR, INFO_TOPIC, TOOL_ARM, WS, matrix_from_quat

TILT_FILE = os.path.join(CALIB_DIR, 'camera_tilt.yaml')   # the accelerometer's last tilt
COMMANDS = ('set', 'pass', 'skip', 'reset', 'save', 'flag', 'settings')
# The face's frame and angles (numpy only), shared with the picker: loaded from its file so box_picker/v1's
# other modules don't come onto this node's path.
GRIP_POSE = os.path.join(WS, 'box_picker', 'v1', 'grip_pose.py')
GRIP_POSE_V2 = os.path.join(WS, 'box_picker', 'v2', 'grip_pose.py')   # the same file, in box_picker/v2 (25 Nov 2026)


def _load_grip_pose():
    import importlib.util
    path = next((f for f in (GRIP_POSE, GRIP_POSE_V2) if os.path.isfile(f)), None)
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location('grip_pose', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BoxModelNode(Node):
    def __init__(self):
        super().__init__('box_model')
        self.declare_parameter('ns', '/beast_arm')
        self.declare_parameter('approach', 'auto')       # (kept for the launch files)
        self.declare_parameter('frames', 5)
        self.declare_parameter('tool', 'vacuum')         # when a request does not say
        self.declare_parameter('world_frame', BASE_FRAME)
        self.declare_parameter('picker_dir', os.path.join(WS, 'box_picker', 'src'))
        # order grid's folder (25 Nov 2026): 'v2' = box_picker/v2 (v1 + the box size checked on the faces + the 5
        # pictures vote on each box); 'v1' = box_picker/v1 as before. Not there: v1.
        self.declare_parameter('picker_version', 'v2')
        self.declare_parameter('score', 0.4)
        self.declare_parameter('order', 'grid')
        # Fine-tuned scoring parts next to SAM 3.1's own (box_picker/v1/scoring.py, 23 Nov 2026): each outline
        # gets the higher of the two scores. try6 = box scoring + presence; the fallback is try3_e5_scoring.pt
        # (box scoring only). Not there, or '': SAM 3.1's own scores, as before.
        self.declare_parameter('scoring', os.path.join(WS, 'box_picker', 'v1', 'try6_presence_scoring.pt'))
        # box_picker/src/pick_rules.py (5 Nov 2026): false -- a box on a box by its front,
        # its top only when no front was found ("top_only"); true -- the larger of front
        # and top anywhere, as before
        self.declare_parameter('top_faces', False)
        cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.info = None
        self.create_subscription(CameraInfo, INFO_TOPIC, self._on_info, 2, callback_group=cb)
        # the D455's accelerometer: the true up for the picker (the TF's tilt was
        # ~9 deg off -- 4.5 up for ~4.7 down -- and box tops lost to their fronts,
        # 2026-10-29). Needs enable_accel in the camera launch.
        import collections
        self.accel = collections.deque(maxlen=200)       # (monotonic time, vector, frame)
        # (comma-separated; the driver may send it on accel/sample or, accel and gyro united, on imu)
        self.declare_parameter('accel_topic', '/camera/camera/accel/sample,/camera/camera/imu')
        for topic in str(self.get_parameter('accel_topic').value).split(','):
            if topic.strip():
                self.create_subscription(Imu, topic.strip(), self._on_accel, qos_profile_sensor_data,
                                         callback_group=cb)
        # the box size entered in the robot's GUI (the pick stack's, latched): order grid's layers
        # need its depth, and it doesn't pick without it (18 Nov 2026). Read only.
        self.box_size = None
        self.declare_parameter('box_size_topic', '/beast_arm/held_object/fixed_size')
        self.create_subscription(ObjectSize, str(self.get_parameter('box_size_topic').value), self._on_box_size,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                 callback_group=cb)
        # the suction cup's diameter in mm, published by the arm (latched, as the box size): order grid grips
        # a box by its front only if the cup fits on it, else by its top; it doesn't pick without it (24 Nov 2026)
        self.gripper_mm = None
        self.declare_parameter('vacuum_size_topic', '/beast_arm/vacuum_size')
        self.create_subscription(Int32, str(self.get_parameter('vacuum_size_topic').value), self._on_vacuum_size,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                 callback_group=cb)
        self._up_said = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        ns = str(self.get_parameter('ns').value).rstrip('/')
        self.target_pub = self.create_publisher(PickTarget, f'{ns}/box_model/target', 10)
        self.pose_pub = self.create_publisher(Float64MultiArray, f'{ns}/box_model/target_pose', 10)
        self.grip_pose = _load_grip_pose()
        if self.grip_pose is None:
            self.get_logger().warn(f'{GRIP_POSE} not found: no target_pose (install the 24 Nov '
                                   f'2026 box_picker/v1)')
        self.image_pub = self.create_publisher(
            Image, f'{ns}/box_model/image',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.scene_pub = self.create_publisher(
            String, f'{ns}/box_model/scene',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.check_pub = self.create_publisher(
            String, f'{ns}/box_model/check_result',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.picker_view_pub = self.create_publisher(Image, f'{ns}/box_model/picker_view', latched)
        self.close_up_pub = self.create_publisher(Image, f'{ns}/box_model/close_up', latched)
        self.settings_pub = self.create_publisher(String, f'{ns}/box_model/settings', latched)
        self.settings = {}                               # the picker's, from its last answer
        self.last_cmd = None                             # the last box_model/cmd and its answer
        self.saved_up = self._load_tilt()                # (up, deg, when) or None
        self.tilt = {'source': 'tf', 'deg': None}        # what the last request used
        import queue
        self.commands = queue.Queue()
        self.create_subscription(String, f'{ns}/box_model/cmd',
                                 lambda m: self.commands.put(m.data), 10, callback_group=cb)
        threading.Thread(target=self._command_worker, daemon=True).start()
        self.overlay = os.path.join(WS, 'native', 'cache',
                                    'box_picker_overlay.jpg')
        self.detect_lock = threading.Lock()
        self.service_name = f'{ns}/box_model/detect'
        self.create_service(DetectTarget, self.service_name, self._on_detect,
                            callback_group=cb)
        self.create_service(CheckPick, f'{ns}/box_model/check', self._on_check,
                            callback_group=cb)
        self.picker = self.bridge_proc = None
        self.detector = None
        self.load_error = None
        pdir = str(self.get_parameter('picker_dir').value)
        if not os.path.exists(os.path.join(pdir, '.venv', 'bin', 'python')):
            self.load_error = (f'the box picker is not installed ({pdir}/.venv missing): '
                               f'cd box_picker/src && ./setup.sh')
            self.get_logger().error(self.load_error)
        else:
            self.ready = threading.Event()
            self.restart_lock = threading.Lock()
            self._stop_orphans()
            threading.Thread(target=self._load_picker, daemon=True).start()

    def _on_box_size(self, msg):
        size = (float(msg.height_mm), float(msg.width_mm), float(msg.depth_mm))
        size = size if all(v > 0 for v in size) else None
        if size != self.box_size:
            self.get_logger().info('box size: ' + ('not set (a side is 0)' if size is None else
                                   '%.0f high x %.0f wide x %.0f deep mm' % size) + f' ({msg.header.frame_id})')
        self.box_size = size

    def _on_vacuum_size(self, msg):
        d = float(msg.data) if msg.data > 0 else None
        if d != self.gripper_mm:
            self.get_logger().info('suction cup: ' + ('not set (0)' if d is None else '%.0f mm across' % d))
        self.gripper_mm = d

    def _on_accel(self, msg):
        a = msg.linear_acceleration
        with self.lock:
            self.accel.append((time.monotonic(), np.array([a.x, a.y, a.z]), msg.header.frame_id))

    def current_up(self):
        """Up in the colour camera's optical frame from the last second of the
        accelerometer (at rest it measures the reaction to gravity: up), or None
        without recent readings or the TF between the two."""
        now = time.monotonic()
        with self.lock:
            recent = [(v, f) for t, v, f in self.accel if now - t < 1.0]
            info = self.info
        if len(recent) < 20 or info is None:
            return None
        mean = np.mean([v for v, _f in recent], axis=0)
        if not 8.0 < np.linalg.norm(mean) < 11.6:
            return None                                  # moving, not at rest
        rot = self.lookup(info.header.frame_id, recent[-1][1])
        if rot is None:
            return None
        up = rot[:3, :3] @ (mean / np.linalg.norm(mean))
        tilt = float(np.degrees(np.arcsin(np.clip(-up[2], -1, 1))))
        if self._up_said is None or abs(tilt - self._up_said) > 1.0:
            self._up_said = tilt
            self.get_logger().info(f'camera tilt from its accelerometer: {tilt:+.1f} deg down '
                                   f'(the picker\'s up direction)')
        if self.saved_up is None or abs(tilt - self.saved_up[1]) > 0.3:
            self._save_tilt(up, tilt)
        return up

    def picker_up(self):
        """(up, source) for the picker: the accelerometer now, else its saved
        reading, else None (the picker keeps the TF's tilt from --pitch)."""
        up = self.current_up()
        if up is not None:
            source = 'accelerometer'
        elif self.saved_up is not None:
            up, source = self.saved_up[0], f'accelerometer, saved {self.saved_up[2]}'
        else:
            source = 'tf'
        deg = (float(np.degrees(np.arcsin(np.clip(-up[2], -1, 1)))) if up is not None
               else getattr(self, 'tf_pitch', None))
        self.tilt = {'source': source, 'deg': None if deg is None else round(deg, 1)}
        return up, source

    def _load_tilt(self):
        try:
            import yaml
            d = yaml.safe_load(open(TILT_FILE)) or {}
            up = np.asarray(d['up'], float)
            return up / np.linalg.norm(up), float(d['tilt_deg']), str(d.get('when', '?'))
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def _save_tilt(self, up, tilt):
        """The accelerometer's up in the colour camera's frame, for when it is off."""
        import yaml
        when = time.strftime('%Y-%m-%d %H:%M')
        self.saved_up = (np.asarray(up, float), float(tilt), when)
        try:
            with open(TILT_FILE, 'w') as f:
                f.write('# The D455 accelerometer\'s up direction in the colour camera\'s optical frame\n'
                        '# (x right, y down, z forward): the box picker\'s tilt while the accelerometer\n'
                        '# is off. Written by box_model_node.py.\n')
                yaml.safe_dump({'up': [round(float(v), 5) for v in up], 'tilt_deg': round(tilt, 2),
                                'when': when}, f, sort_keys=False)
        except OSError as exc:
            self.get_logger().warn(f'could not save the camera tilt: {exc}')

    def _on_info(self, msg):
        with self.lock:
            self.info = msg

    def lookup(self, target, source):
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time())
        except Exception:                            # noqa: BLE001
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        m = np.eye(4)
        m[:3, :3] = matrix_from_quat(q.x, q.y, q.z, q.w)
        m[:3, 3] = (t.x, t.y, t.z)
        return m

    def _on_detect(self, request, response):
        with self.detect_lock:
            try:
                found, message, target = self.detect(
                    request.approach or self.get_parameter('approach').value,
                    request.tool or str(self.get_parameter('tool').value))
            except Exception as exc:                 # noqa: BLE001 - answered, not raised
                found, message, target = False, f'detection failed: {exc}', PickTarget()
        response.found, response.message, response.target = found, message, target
        self.get_logger().info(message if found else f'no target: {message}')
        return response

    def _picker_env(self):
        """The environment for the picker's own Python 3.11: without the ROS /
        native PYTHONPATH and library paths (Python 3.10 packages, another CUDA)."""
        env = dict(os.environ)
        for k in ('PYTHONPATH', 'PYTHONHOME', 'LD_LIBRARY_PATH', 'VIRTUAL_ENV', 'AMENT_PREFIX_PATH',
                  'COLCON_PREFIX_PATH', 'CMAKE_PREFIX_PATH'):
            env.pop(k, None)
        return env

    def _stop_orphans(self):
        """pick_server.py / ros_bridge.py left running by a run that was killed
        (their parent gone): each picker holds ~4 GB of GPU memory, and one left
        over made the next run's first detection run out (2026-10-27)."""
        import signal
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode()
                ppid = int(open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ('pick_server.py' in cmd or 'box_picker_server.py' in cmd
                    or 'ros_bridge.py' in cmd) and ppid == 1:
                self.get_logger().warn(f'stopping a box picker left from an earlier run: '
                                       f'pid {pid}')
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except OSError:
                    pass

    def _last_error(self):
        """The last line of the picker's own log that says what went wrong."""
        path = os.path.join(WS, 'native', 'logs',
                            'box_picker.log')
        try:
            lines = [ln.strip() for ln in open(path, errors='replace') if ln.strip()]
        except OSError:
            return ''
        for ln in reversed(lines[-80:]):
            if 'Error' in ln or 'error' in ln or 'out of memory' in ln:
                return ln[:200]
        return lines[-1][:200] if lines else ''

    def _load_picker(self):
        """ros_bridge.py (this Python: it needs rclpy) and pick_server.py --ros
        (the picker's .venv), the camera's tilt from the TF."""
        import subprocess
        pdir = str(self.get_parameter('picker_dir').value)
        logdir = os.path.join(WS, 'native', 'logs')
        os.makedirs(logdir, exist_ok=True)
        self.ready.clear()
        try:
            if self.bridge_proc is None or self.bridge_proc.poll() is not None:
                self.bridge_proc = subprocess.Popen(
                    [sys.executable, 'ros_bridge.py'], cwd=pdir,
                    stdout=open(os.path.join(logdir, 'box_picker_bridge.log'), 'w'),
                    stderr=subprocess.STDOUT)
            # the camera's tilt: the colour optical frame's forward axis
            pitch, deadline = None, time.monotonic() + 30.0
            while pitch is None and time.monotonic() < deadline:
                with self.lock:
                    info = self.info
                t_wo = self.lookup(str(self.get_parameter('world_frame').value),
                                   info.header.frame_id) if info is not None else None
                if t_wo is not None:
                    pitch = float(np.degrees(np.arcsin(np.clip(-t_wo[2, 2], -1, 1))))
                else:
                    time.sleep(0.5)
            if pitch is None:
                raise RuntimeError('no camera info / tf for the camera after 30 s')
            self.tf_pitch = pitch
            self._wait_for_bridge()
            time.sleep(2.0)                                  # the bridge's first frames
            # our box_picker_server.py: pick_server.py's answer plus the drawing
            os.makedirs(os.path.dirname(self.overlay), exist_ok=True)
            order = str(self.get_parameter('order').value)
            self.picker = subprocess.Popen(
                [os.path.join(pdir, '.venv', 'bin', 'python'),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), 'box_picker_server.py'),
                 '--pitch', f'{pitch:.1f}', '--ros',
                 '--frames', str(int(self.get_parameter('frames').value)),
                 '--score', f"{float(self.get_parameter('score').value):.2f}",
                 '--order', order if order in ('grid', 'v1', 'v2') else 'grid',
                 '--overlay', self.overlay]
                + (['--top-faces'] if bool(self.get_parameter('top_faces').value) else [])
                + self._scoring_args() + self._grid_args(),
                cwd=pdir, env=self._picker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=open(os.path.join(logdir, 'box_picker.log'), 'w'), text=True, bufsize=1)
            self._start_reader()
            first = self._picker_line(120.0, key='ready')
            if not first or not first.get('ready'):
                raise RuntimeError(f'pick_server.py did not start ({first}); see '
                                   f'native/logs/box_picker.log')
            self.detector = 'picker'
            self.load_error = None
            self.settings = first.get('settings') or {}
            self.picker_up()                             # (where the tilt comes from, for the GUI)
            self._publish_settings()
            self.ready.set()
            self.get_logger().info(f'box picker ready (camera pitch {pitch:.1f} deg); serving '
                                   f'{self.service_name}')
        except Exception as exc:                     # noqa: BLE001 - reported per request
            why = self._last_error()
            self.load_error = f'box picker failed to start: {exc}' + (f' - {why}' if why else '')
            self.get_logger().error(self.load_error)
            self.ready.set()                             # (waiters see load_error)

    def _grid_args(self):
        """['--grid-dir', box_picker/<picker_version>]: v2 when installed, else v1 (the server's default)."""
        version = str(self.get_parameter('picker_version').value or 'v1')
        path = os.path.join(WS, 'box_picker', version)
        if version != 'v1' and os.path.isfile(os.path.join(path, 'grid_detector.py')):
            self.get_logger().info(f'box picker: order grid from {path}')
            return ['--grid-dir', path]
        if version != 'v1':
            self.get_logger().warn(f'box picker: {path} is not there; box_picker/v1')
        return []

    def _scoring_args(self):
        """['--scoring', path] when the scoring parameter names a file that is there, else []."""
        path = str(self.get_parameter('scoring').value or '')
        alt = os.path.join(WS, 'box_picker', str(self.get_parameter('picker_version').value or 'v1'),
                           os.path.basename(path)) if path else ''
        if path and not os.path.isfile(path) and alt and os.path.isfile(alt):
            path = alt                                   # the same file, in box_picker/v2
        if path and os.path.isfile(path):
            self.get_logger().info(f'box picker scoring: the higher of SAM 3.1\'s own and {path}')
            return ['--scoring', path]
        if path:
            self.get_logger().warn(f'box picker scoring: {path} is not there; SAM 3.1\'s own scores')
        return []

    def _wait_for_bridge(self, port=50555, timeout=20.0):
        """Until ros_bridge.py takes connections. The picker's RosCamera starts a
        bridge of its own when it finds none (2026-11-03), and a second one on the
        same port fails and takes the picker down with it."""
        import socket
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                socket.create_connection(('127.0.0.1', port), timeout=1.0).close()
                return
            except OSError:
                if self.bridge_proc is not None and self.bridge_proc.poll() is not None:
                    return                   # ours ended (port taken: one is running already)
                time.sleep(0.25)
        raise RuntimeError(f'ros_bridge.py not listening on {port} after {timeout:.0f} s; see '
                           f'native/logs/box_picker_bridge.log')

    def _start_reader(self):
        """One thread reads all of pick_server.py's stdout into a queue (two
        readers racing for one pipe lost answers)."""
        import queue
        self.lines = queue.Queue()
        proc = self.picker

        def read():
            for line in proc.stdout:
                self.lines.put(line)
            self.lines.put(None)                         # the process ended
        threading.Thread(target=read, daemon=True).start()

    def _drain(self):
        """Drop lines left from an earlier request (an answer that came after
        its timeout would be read as this request's)."""
        import queue
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return
            if line is None:                             # the process ended: keep that
                self.lines.put(None)
                return

    def _picker_line(self, timeout, key='target'):
        """The next JSON line from pick_server.py that has `key`; None if it
        ended or `timeout` s passed (self.picker_ended says which)."""
        import json
        import queue
        deadline = time.monotonic() + timeout
        self.picker_ended = False
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                self.picker_ended = True
                return None
            try:
                obj = json.loads(line)
            except ValueError:
                self.get_logger().info(f'box picker said: {line.strip()[:160]}')
                continue
            if isinstance(obj, dict) and key in obj:
                return obj

    def _publish_overlay(self, ans):
        """The frame of this answer (clean) on box_model/image, the picker's own
        drawing and the target's close-up, and what it found on box_model/scene,
        for the GUI to draw."""
        import json
        self._publish_image(ans.get('picker_view'), None, self.picker_view_pub)
        self._publish_image(ans.get('close_up'), None, self.close_up_pub)
        self._publish_image(ans.get('overlay'), None)
        t = ans.get('target')
        self.scene_pub.publish(String(data=json.dumps({
            'kind': 'detect', 'time': time.time(), 'size': ans.get('size'),
            'boxes': ans.get('boxes') or [], 'took': ans.get('took'),
            'seconds': ans.get('seconds'), 'tilt': self.tilt,
            'target': ({k: t.get(k) for k in ('u', 'v', 'x_m', 'y_m', 'z_m', 'approach', 'size_mm',
                                               'agreeing', 'frames', 'num_boxes')} if t else None)})))
        self.last_answer = ans
        self._take_settings(ans)

    def _publish_image(self, path, img, pub=None):
        """An image (or the file at path) on box_model/image, or on `pub`."""
        import cv2
        if img is None:
            img = cv2.imread(path) if path else None
            if img is None:
                return
        msg = Image(height=img.shape[0], width=img.shape[1], encoding='bgr8', is_bigendian=0,
                    step=img.shape[1] * 3, data=img.tobytes())
        msg.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            info = self.info
        msg.header.frame_id = info.header.frame_id if info is not None else ''
        (pub or self.image_pub).publish(msg)

    def _take_settings(self, ans):
        if isinstance(ans.get('settings'), dict):
            self.settings = ans['settings']
            self._publish_settings()

    def _publish_settings(self):
        import json
        self.settings_pub.publish(String(data=json.dumps(
            {**self.settings, 'tilt': self.tilt, 'last': self.last_cmd})))

    # -- the picker window's keys: box_model/cmd ---------------------------------------

    def _command_worker(self):
        """box_model/cmd, one at a time, between the detections and checks."""
        while True:
            text = ' '.join(str(self.commands.get()).strip().lower().split())
            if not text:
                continue
            try:
                ok, message, ans = self.command(text)
            except Exception as exc:                     # noqa: BLE001 - reported, not raised
                ok, message, ans = False, f'{text} failed: {exc}', {}
            self.last_cmd = {'text': text, 'ok': ok, 'message': message,
                             'path': ans.get('path'), 'photos': ans.get('photos'),
                             'time': time.time()}
            self._take_settings(ans)
            self._publish_settings()
            # (one severity per call site: rclpy refuses a line that changes it)
            if ok:
                self.get_logger().info(f'box_model/cmd "{text}": {message}')
            else:
                self.get_logger().warn(f'box_model/cmd "{text}": {message}')

    def command(self, text):
        """One box_model/cmd line for the picker: (ok, message, its answer)."""
        cmd = text.split()[0]
        if cmd not in COMMANDS:
            return False, f'unknown command "{cmd}" ({", ".join(COMMANDS)})', {}
        if cmd == 'save' and len(text.split()) == 1:
            up, _source = self.picker_up()               # the tilt, saved with the frames
            if up is not None:
                text += ' %.5f %.5f %.5f' % tuple(up)
        with self.detect_lock:
            if not hasattr(self, 'ready') or not self.ready.is_set() or \
                    self.picker is None or self.picker.poll() is not None:
                return False, 'the box picker is not running', {}
            self._drain()
            self.picker.stdin.write(text + '\n')
            self.picker.stdin.flush()
            ans = self._picker_line(30.0 if cmd == 'save' else 10.0, key='cmd')
        if ans is None:
            return False, 'the box picker did not answer', {}
        return bool(ans.get('ok')), str(ans.get('message', '')), ans

    def detect_picker(self):
        """pick_server.py's answer, into the world frame: (found, message, target)."""
        if not hasattr(self, 'ready'):
            return False, self.load_error, PickTarget()
        if not self.ready.wait(90.0):                    # still loading: wait for it
            return False, 'the box picker is still starting - try again', PickTarget()
        if self.picker is None or self.picker.poll() is not None:
            # it died (e.g. the GPU ran out): once more, then this request
            with self.restart_lock:
                if self.picker is None or self.picker.poll() is not None:
                    why = self._last_error()
                    self.get_logger().warn('the box picker had stopped' +
                                           (f' ({why})' if why else '') + ' - starting it again')
                    self._load_picker()
            if self.picker is None or self.picker.poll() is not None or self.load_error:
                return False, self.load_error or 'the box picker is not running', PickTarget()
        self._drain()
        up, source = self.picker_up()
        if source != 'accelerometer' and getattr(self, '_tilt_said', None) != source:
            self._tilt_said = source
            self.get_logger().warn(
                f'no accelerometer readings (the camera launch\'s accel; the RealSense udev rules): '
                f'the tilt from its saved reading ({self.saved_up[2]})' if self.saved_up is not None
                else 'no accelerometer readings, nor a saved one (the camera launch\'s accel; the '
                     'RealSense udev rules): the tilt from the TF, which is not gravity\'s -- tops '
                     'may lose to fronts')
        # (a saved tilt is marked: a live reading sent with the frames goes before it)
        grip = self.gripper_mm
        self.picker.stdin.write('pick' + ('' if up is None else ' %.5f %.5f %.5f' % tuple(up)) +
                                (' saved' if up is not None and source != 'accelerometer' else '') +
                                ('' if grip is None else ' grip %g' % grip) +
                                ('' if self.box_size is None else ' box %.0f %.0f %.0f' % self.box_size) + '\n')
        self.picker.stdin.flush()
        ans = self._picker_line(60.0)
        if ans is None:
            if getattr(self, 'picker_ended', False):
                why = self._last_error()
                return False, ('the box picker stopped while looking' +
                               (f': {why}' if why else '') + ' - it restarts on the next try'), \
                    PickTarget()
            return False, 'the box picker did not answer in 60 s', PickTarget()
        if ans.get('up_source') == 'camera' and ans.get('up'):
            # this node had no reading, but the bridge sent one with the frames
            u = np.asarray(ans['up'], float)
            self.tilt = {'source': 'accelerometer (with the frames)',
                         'deg': round(float(np.degrees(np.arcsin(np.clip(-u[2], -1, 1)))), 1)}
        self._publish_overlay(ans)
        t = ans.get('target')
        if not t and ans.get('no_grip'):                 # the next box can't be gripped: a person is needed
            self.get_logger().warn(f'FLAG: {ans["why"]} - waiting (no pick until it is moved)')
        if not t and ans.get('size_mismatch'):           # v2: boxes seen, none of the size entered: a person is needed
            self.get_logger().warn(f'FLAG: {ans["why"]} - no pick')
        if not t and ans.get('why'):                     # e.g. no box size (order grid doesn't pick without it)
            return False, f'no box to pick - {ans["why"]} ({ans.get("seconds", "?")} s)', PickTarget()
        if not t:
            # say what is in view: "no box" with a box in the picture read as a fault
            # (2026-11-06: the one left was skipped, out of reach)
            seen = len(ans.get('boxes') or [])
            skipped = int((ans.get('settings') or {}).get('skipped') or 0)
            carton = ans.get('carton') or {}
            if carton.get('found') and not carton.get('boxes_in'):
                # v2's carton check: only the carton in front is picked from (2026-11-16)
                out = int(carton.get('left_out') or 0)
                return False, ('no box to pick - the carton in front is empty'
                               + (f' ({out} box(es) outside it left out)' if out else '')
                               + f' ({ans.get("seconds", "?")} s)'), PickTarget()
            why = ' - no carton found' if carton and carton.get('found') is False else ''
            if seen:
                why += f' - {seen} box(es) in view' + (
                    f', {skipped} skipped (out of reach, or not taken: Forget skipped brings them '
                    f'back; the base correction shows where the robot should stand)'
                    if skipped else ', none it can grip (a box on it or in front)')
            return False, f'no box to pick{why} ({ans.get("seconds", "?")} s)', PickTarget()
        frames, agreeing = int(t.get('frames', 0)), int(t.get('agreeing', 0))
        if agreeing * 2 < frames:
            return False, (f'the frames disagree ({agreeing} of {frames}: something moved) - '
                           f'ask again'), PickTarget()
        with self.lock:
            info = self.info
        world = str(self.get_parameter('world_frame').value)
        t_wo = self.lookup(world, info.header.frame_id) if info is not None else None
        if t_wo is None:
            return False, f'no tf {world} -> the camera', PickTarget()
        p = np.array([t['x_m'], t['y_m'], t['z_m']], float)
        coef = depth_cal.load()                        # the depth check, as for every depth
        if coef is not None and p[2] > 0:
            a, b, c, e = coef
            xn, yn = p[0] / p[2], p[1] / p[2]
            z = p[2] * (1 + a) + b + c * xn + e * yn
            p = np.array([xn * z, yn * z, z])
        position = t_wo[:3, :3] @ p + t_wo[:3, 3]
        target = PickTarget()
        target.header.frame_id = world
        target.header.stamp = self.get_clock().now().to_msg()
        target.position.x, target.position.y, target.position.z = (float(v) for v in position)
        target.approach = str(t.get('approach', 'front'))
        face = ans.get('face')
        angles = None
        if face:                                         # the face, into the world
            r = t_wo[:3, :3]
            for vec, key in ((target.face_normal, 'normal'), (target.face_long, 'long')):
                vec.x, vec.y, vec.z = (float(v) for v in r @ np.asarray(face[key], float))
            target.face_mm = [float(v) for v in face['size_mm']]
            if self.grip_pose is not None and target.approach == 'front':   # a front's orientation (24 Nov 2026)
                rot = self.grip_pose.rotation(r @ np.asarray(face['normal'], float),
                                              r @ np.asarray(face['long'], float))
                angles = self.grip_pose.rpy_deg(rot)
        target.confidence = float(agreeing) / max(frames, 1)
        target.u, target.v = float(t.get('u', 0.0)), float(t.get('v', 0.0))
        target.bbox = [0.0, 0.0, 0.0, 0.0]                 # the picker gives the face, not a box
        target.image_width = int(info.width) if info is not None else 0
        target.image_height = int(info.height) if info is not None else 0
        target.num_boxes = int(t.get('num_boxes', 0))
        self.target_pub.publish(target)
        if angles is not None:                           # [x, y, z m, roll, pitch, yaw deg], world frame
            pose = Float64MultiArray()
            pose.layout.dim = [MultiArrayDimension(
                label=f'x_m y_m z_m roll_deg pitch_deg yaw_deg ({world})', size=6, stride=6)]
            pose.data = [float(v) for v in position] + [float(v) for v in angles]
            self.pose_pub.publish(pose)
        size = t.get('size_mm') or ['?', '?']
        # pick_rules.py: a box on a box with only its top found is picked by it as a last
        # resort, and a person is told
        top_only = ('; TOP ONLY: a box on a box with no front found - picked by its top as a '
                    'last resort, have a look' if t.get('top_only') else '')
        if top_only:
            self.get_logger().warn(f'box picker{top_only}')
        turn = ('' if angles is None else
                ' roll %+.0f pitch %+.0f yaw %+.0f deg' % tuple(angles))
        return True, (f'{target.approach}, {agreeing} of {frames} frames agree, face '
                      f'{size[0]} x {size[1]} mm, {target.num_boxes} boxes seen, at '
                      f'x={position[0]:+.3f} y={position[1]:+.3f} z={position[2]:+.3f}{turn} '
                      f'({ans.get("seconds", "?")} s){top_only}'), target

    # -- the pick check -----------------------------------------------------------

    def _on_check(self, request, response):
        import json
        with self.detect_lock:
            try:
                picked, outcome, message, verdict = self.check_pick(request.holding.strip().lower())
            except Exception as exc:                 # noqa: BLE001 - answered, not raised
                picked, outcome, message, verdict = None, '', f'check failed: {exc}', None
        response.picked = {True: 1, False: 0}.get(picked, -1)
        response.outcome, response.message = outcome, message
        response.verdict_json = json.dumps(verdict)
        self.check_pub.publish(String(data=json.dumps(
            {'picked': picked, 'outcome': outcome, 'message': message, 'verdict': verdict,
             'time': time.strftime('%Y-%m-%d %H:%M:%S')})))
        self.get_logger().info(f'pick check: {message}')
        return response

    def check_pick(self, holding):
        """The picker's pick check: (picked True/False/None, outcome, message, verdict)."""
        import json
        if not hasattr(self, 'ready') or not self.ready.is_set() or \
                self.picker is None or self.picker.poll() is not None:
            return None, '', 'no check: the box picker is not running', None
        word = holding if holding in ('held', 'empty') else ''
        self._drain()
        self.picker.stdin.write(f'check {word}'.strip() + '\n')
        self.picker.stdin.flush()
        ans = self._picker_line(20.0, key='check')
        if ans is None:
            return None, '', 'no check: the box picker did not answer in 20 s', None
        self._publish_image(ans.get('picker_view'), None, self.picker_view_pub)
        self._publish_image(ans.get('overlay'), None)
        verdict = ans.get('check')
        if verdict is not None:
            self.scene_pub.publish(String(data=json.dumps({
                'kind': 'check', 'time': time.time(), 'size': ans.get('size'),
                'outline': ans.get('outline'), 'picked': ans.get('picked'),
                'outcome': verdict['outcome'], 'title': ans.get('title'), 'why': ans.get('why'),
                'disturbed': verdict.get('disturbed') or [], 'frames': ans.get('frames'),
                'verdict': {k: verdict.get(k) for k in ('gone', 'same', 'closer', 'other_box', 'by',
                                                        'boxes_around', 'holding')}})))
        self._take_settings(ans)
        if verdict is None:
            return None, '', ans.get('message', 'nothing to check'), None
        return ans.get('picked'), verdict['outcome'], ans.get('message', verdict['outcome']), verdict

    # -- a request ----------------------------------------------------------------

    def detect(self, approach, tool='vacuum'):
        if approach not in ('auto', 'top', 'front', ''):
            return False, f'approach must be auto, top or front, not "{approach}"', PickTarget()
        tool = tool.strip().lower()
        if tool not in TOOL_ARM:
            return False, f'tool must be vacuum or finger, not "{tool}"', PickTarget()
        # the picker chooses the face by its rules: a forced approach would grip
        # a face it did not measure -- only reported
        found, msg, target = self.detect_picker()
        target.tool, target.arm = tool, TOOL_ARM[tool]
        if found:
            msg += f'; {tool} -> {target.arm} arm'
        if found and approach not in ('auto', '') and target.approach != approach:
            msg += f' (asked for {approach}: the picker\'s rules chose {target.approach})'
        return found, msg, target


def main():
    rclpy.init()
    node = BoxModelNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (getattr(node, 'picker', None), getattr(node, 'bridge_proc', None)):
            try:
                if proc is not None and proc.poll() is None:
                    if proc is node.picker:
                        proc.stdin.write('quit\n')
                        proc.stdin.flush()
                        proc.wait(timeout=5)
                    else:
                        proc.terminate()
            except Exception:                        # noqa: BLE001
                if proc is not None:
                    proc.kill()
        try:
            executor.shutdown()
            node.destroy_node()
        except BaseException:                        # noqa: BLE001 - a second Ctrl-C
            pass
        rclpy.try_shutdown()
        os._exit(0)                                  # (no waiting on worker threads)


if __name__ == '__main__':
    main()
