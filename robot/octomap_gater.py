#!/usr/bin/env python3
"""Gate depth frames into the MoveIt octomap, on demand.

In `octomap:=static` mode launch_everything.launch.py remaps the RealSense depth
topic to .../image_rect_raw_in and puts this node in the middle, so the octomap
only updates when something asks it to. That used to be a Tk button only, which
made it unusable from an autonomous loop and fatal on a headless box (tkinter
raises on a missing DISPLAY before rclpy ever spins).

Now there are three ways in, and the button is still one of them:

    ros2 service call /octomap_gater/refresh std_srvs/srv/Trigger
    ros2 topic pub --once /octomap_gater/allow_frames std_msgs/Int32 "{data: 5}"
    the Refresh button, when a display is available

The Unitree L2 LiDAR (2026-11-11): each refresh also collects its work-area
clouds (/lidar/cloud_work, robot/lidar_bridge.py) for lidar_window seconds after
the call -- only clouds from after it: an older one could still have the arm in
it -- and passes them on as one cloud to /lidar/cloud_octomap, which MoveIt's
point-cloud updater (sensors_3d.yaml, l2_lidar) turns into voxels. No LiDAR: no
clouds, nothing passed, the camera's frames as before.

No specks (2026-11-16): each depth frame passed on has its small islands of depth
removed first (cv2.filterSpeckles: regions under speckle_px pixels whose neighbours
differ by more than speckle_diff_mm) -- the flying pixels at the boxes' edges, which
became single voxels in the air and blocked the arm's straight lines in.

Kept up to date (2026-11-24, the user: "make sure octomap is being generated always ...
everything in camera except the object that is going to be picked should be in octomap"):

  * always (default on): once a second the gater looks at the depth picture, and when the
    scene has changed since the last frame it passed (change_frac of the pixels moved by
    more than change_mm, twice running) it passes always_frames frames and a LiDAR window
    -- without clearing the map: MoveIt's own rays clear what went away. Only while no arm
    is in the picture (both arms' links, view_margin round them, from the TF): the
    self-filter's 12 cm padding clears the map round whatever robot it sees, and with an
    arm at the stack that is the table and the boxes beside it.
  * exclude_box (std_msgs/Float64MultiArray, latched): the box being picked, cut out of
    every frame and cloud passed -- depth pixels and LiDAR points inside it (+ exclude_margin)
    dropped. [cx cy cz, ax ay az (into the box), lx ly lz (its long edge), hx hy hz (half
    sizes)] m in map_frame; [] = none. The app sets it once it has chosen the box, and
    rebuilds the map; the next capture clears it. So the box on the cup does not stand in
    its own copy, and the rest -- the table, the boxes beside it -- stays in the map.

Map version (2026-11-17): /octomap_gater/version (std_msgs/UInt32, latched) counts
the map changes this node makes -- up when a refresh starts, and again once its last
depth frame and its LiDAR cloud have been passed on. A plan checked against one map
and flown after a refresh (sensor_align.py refreshes too) is then known to be stale:
the 17:35 pick of 2026-11-16 flew a 17:32 plan after three rebuilds. Only "same or
not" means anything; the count restarts at 0 with this node.
"""

import math
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float64MultiArray, Int32, UInt32
from std_srvs.srv import Trigger

try:                                    # (the TF only for always / exclude_box)
    from tf2_ros import Buffer, TransformListener
except ImportError:                     # pragma: no cover - tf2_ros is part of ROS 2
    Buffer = TransformListener = None

# the links that put an arm "in the picture" (always mode waits while one is)
VIEW_LINKS = ('link3', 'link4', 'link5', 'link6', 'link7', 'hand', 'hand_tcp')


class OctomapGater(Node):

    def __init__(self):
        super().__init__('octomap_gater')
        self.declare_parameter('default_frames', 3)
        self.declare_parameter('lidar_window', 0.8)
        self.declare_parameter('speckle_px', 200)       # 0: off
        self.declare_parameter('speckle_diff_mm', 25)
        # kept up to date (see the top)
        self.declare_parameter('always', True)
        self.declare_parameter('always_period', 1.0)    # s between looks
        self.declare_parameter('always_frames', 2)
        self.declare_parameter('change_mm', 30.0)       # a pixel moved by more than this...
        self.declare_parameter('change_frac', 0.02)     # ...and this share of them: changed
        self.declare_parameter('view_margin', 0.12)     # m round each arm link for "in the picture"
        self.declare_parameter('view_near', 0.3)        # m: nearer the camera measures nothing
        self.declare_parameter('map_frame', 'world')
        self.declare_parameter('exclude_margin', 0.015)  # m round the box being picked

        cb = ReentrantCallbackGroup()
        self.subscription = self.create_subscription(
            Image, '/camera/camera/depth/image_rect_raw_in', self.image_callback, 10,
            callback_group=cb)
        self.publisher = self.create_publisher(
            Image, '/camera/camera/depth/image_rect_raw', 10)

        self.create_service(Trigger, '/octomap_gater/refresh', self.refresh_callback,
                            callback_group=cb)
        self.create_subscription(Int32, '/octomap_gater/allow_frames',
                                 self.allow_frames_callback, 10, callback_group=cb)

        self.frames_to_pass = 0
        self.pass_why = 'refresh'           # 'refresh' (asked) or 'changed' (always)
        self.lock = threading.Lock()
        # always / exclude_box (see the top)
        self.depth_info = None
        self.reference = None               # the last frame passed, small, m (NaN: none)
        self.last_look = 0.0
        self.changed_looks = 0
        self.exclude = None                 # (centre, axes rows, half sizes) in map_frame
        self._warned = set()
        self.tf_buffer = Buffer() if Buffer is not None else None
        self.tf_listener = (TransformListener(self.tf_buffer, self)
                            if self.tf_buffer is not None else None)
        self.create_subscription(CameraInfo, '/camera/camera/depth/camera_info',
                                 self.info_callback, 5, callback_group=cb)
        self.create_subscription(
            Float64MultiArray, '/octomap_gater/exclude_box', self.exclude_callback,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), callback_group=cb)
        # the LiDAR: its work-area clouds collected during a refresh, then one cloud
        self.create_subscription(
            PointCloud2, '/lidar/cloud_work', self.lidar_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT), callback_group=cb)
        self.lidar_publisher = self.create_publisher(PointCloud2, '/lidar/cloud_octomap', 5)
        self.lidar_until = None
        self.lidar_parts = []
        self.create_timer(0.05, self.lidar_flush, callback_group=cb)
        # the map version (see the top), latched: a client started later gets it too
        self.version = 0
        self.version_lock = threading.Lock()        # (bumped from several callbacks)
        self.version_publisher = self.create_publisher(
            UInt32, '/octomap_gater/version',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.version_publisher.publish(UInt32(data=self.version))

        self.get_logger().info(
            'octomap gater started; call /octomap_gater/refresh to update the map')

    def image_callback(self, msg):
        with self.lock:
            if self.frames_to_pass > 0:
                if self.pass_why == 'changed' and self.why_not_now(msg.header.frame_id):
                    self.frames_to_pass = 0         # an arm came into the picture: no more
                    self.bump_version()
                    return
                out = self.prepare(msg)
                self.publisher.publish(out)
                self.reference = self.small(out)
                self.frames_to_pass -= 1
                if self.frames_to_pass == 0:
                    self.bump_version()             # the camera's part of the map is in
                    self.get_logger().info('frames sent; octomap is static again')
                return
        self.look(msg)

    # -- kept up to date (see the top) ---------------------------------------------

    def look(self, msg):
        """always: once every always_period, has the scene changed since the last frame
        passed? Then pass always_frames more (and a LiDAR window) -- while no arm is in
        the picture."""
        if not self.get_parameter('always').value:
            return
        now = time.monotonic()
        if now - self.last_look < float(self.get_parameter('always_period').value):
            return
        self.last_look = now
        if self.reference is None:
            return                                  # nothing passed yet: the first refresh first
        if self.why_not_now(msg.header.frame_id):
            self.changed_looks = 0
            return
        small = self.small(self.prepare(msg))
        frac = changed_fraction(small, self.reference,
                                float(self.get_parameter('change_mm').value) / 1000.0)
        if frac is None or frac < float(self.get_parameter('change_frac').value):
            self.changed_looks = 0
            return
        self.changed_looks += 1
        if self.changed_looks < 2:                  # twice running: not one noisy frame
            return
        self.changed_looks = 0
        count = self.allow_frames(int(self.get_parameter('always_frames').value), why='changed')
        self.get_logger().info(f'the scene changed ({100 * frac:.1f} % of the picture): '
                               f'passing {count} frames and the LiDAR to the octomap')

    def why_not_now(self, optical_frame):
        """Why frames may not be passed by `always` now (an arm in the picture, no
        camera_info or TF), or None."""
        info = self.depth_info
        if info is None or self.tf_buffer is None or not optical_frame:
            return 'no camera_info / TF'
        k = np.asarray(info.k, float).reshape(3, 3)
        margin = float(self.get_parameter('view_margin').value)
        for arm in ('left', 'right'):
            for link in VIEW_LINKS:
                try:
                    tf = self.tf_buffer.lookup_transform(optical_frame, f'openarm_{arm}_{link}',
                                                         Time())
                except Exception:                   # noqa: BLE001 - not known: wait
                    return f'no TF for openarm_{arm}_{link}'
                p = tf.transform.translation
                if in_picture((p.x, p.y, p.z), k, info.width, info.height, margin,
                              float(self.get_parameter('view_near').value)):
                    return f'{arm} {link} in the picture'
        return None

    def small(self, msg):
        """The frame, every 4th pixel, in m (NaN where none) -- for changed_fraction."""
        d = depth_m(msg)
        return None if d is None else d[::4, ::4]

    def info_callback(self, msg):
        self.depth_info = msg

    def exclude_callback(self, msg):
        vals = [float(v) for v in msg.data]
        if not vals:
            self.exclude = None
            self.get_logger().info('exclude_box: none (everything the camera sees goes in)')
            return
        box = make_box(vals, float(self.get_parameter('exclude_margin').value))
        if box is None:
            self.get_logger().warn(f'exclude_box: 12 finite numbers needed, got {len(vals)}; '
                                   f'none used')
            self.exclude = None
            return
        self.exclude = box
        c, _axes, half = box
        self.get_logger().info(f'exclude_box: the box being picked is cut out of the map -- centre '
                               f'{np.round(c, 3).tolist()}, {np.round(2000 * half).tolist()} mm '
                               f'(with the margin)')

    def prepare(self, msg):
        """A frame for the octomap: its specks removed and the box being picked cut out."""
        return self.mask_box(self.despeckle(msg))

    def mask_box(self, msg):
        """The depth pixels inside exclude_box dropped (no reading: no voxel)."""
        box = self.exclude
        if box is None or self.depth_info is None:
            return msg
        if msg.encoding not in ('16UC1', 'mono16') or msg.is_bigendian:
            self._warn_once('enc', f'exclude_box: {msg.encoding} depth not cut (16UC1 only)')
            return msg
        t = self._to_frame(msg.header.frame_id)
        if t is None:
            self._warn_once('tf', f'exclude_box: no TF {self.get_parameter("map_frame").value} -> '
                                  f'{msg.header.frame_id}; not cut')
            return msg
        d = np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        out = cut_box(d, np.asarray(self.depth_info.k, float).reshape(3, 3), t, box)
        msg.data = out.tobytes()
        msg.step = 2 * msg.width
        return msg

    def _to_frame(self, frame):
        """4x4 map_frame <- frame from the TF (latest), or None."""
        if self.tf_buffer is None or not frame:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(str(self.get_parameter('map_frame').value),
                                                 frame, Time())
        except Exception:                           # noqa: BLE001
            return None
        return transform_matrix(tf.transform)

    def _warn_once(self, key, text):
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(text)

    def despeckle(self, msg):
        """The depth frame without its small islands (see the top). 16-bit (mm) only;
        anything else, or speckle_px 0, passes as it is."""
        size = int(self.get_parameter('speckle_px').value)
        if size <= 0 or msg.encoding not in ('16UC1', 'mono16') or msg.is_bigendian:
            return msg
        d = np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        s = np.minimum(d, 32767).astype(np.int16)
        cv2.filterSpeckles(s, 0, size, int(self.get_parameter('speckle_diff_mm').value))
        out = np.where(s == 0, 0, d).astype(np.uint16)
        msg.data = out.tobytes()
        msg.step = 2 * msg.width
        return msg

    def lidar_callback(self, msg):
        with self.lock:
            if self.lidar_until is not None and time.monotonic() < self.lidar_until:
                self.lidar_parts.append(msg)

    def lidar_flush(self):
        """Once the window is over: the clouds of it, as one, to the octomap."""
        with self.lock:
            if self.lidar_until is None or time.monotonic() < self.lidar_until:
                return
            parts, self.lidar_parts, self.lidar_until = self.lidar_parts, [], None
        merged = merge_clouds(parts)
        if merged is not None and self.exclude is not None:
            t = self._to_frame(merged.header.frame_id)
            if t is None:
                self._warn_once('tf_lidar', f'exclude_box: no TF for the LiDAR cloud '
                                            f'({merged.header.frame_id}); not cut')
            else:
                merged = cut_cloud(merged, t, self.exclude)
        if merged is not None:
            self.lidar_publisher.publish(merged)
            self.bump_version()                     # the LiDAR's part of the map is in
            self.get_logger().info(f'LiDAR: {len(parts)} clouds, {merged.width} points passed '
                                   f'to the octomap')

    def bump_version(self):
        """The map changes: /octomap_gater/version up by one."""
        with self.version_lock:
            self.version = (self.version + 1) % (1 << 32)
            self.version_publisher.publish(UInt32(data=self.version))

    def allow_frames(self, num_frames=3, why='refresh'):
        with self.lock:
            self.pass_why = why
            self.frames_to_pass = max(1, int(num_frames))
            count = self.frames_to_pass
            self.lidar_until = time.monotonic() + float(self.get_parameter('lidar_window').value)
            self.lidar_parts = []
            self.bump_version()                     # a new map is on its way
        self.get_logger().info(f'passing the next {count} frames to the octomap')
        return count

    def refresh_callback(self, _request, response):
        count = self.allow_frames(self.get_parameter('default_frames').value)
        response.success = True
        response.message = f'passing {count} frames'
        return response

    def allow_frames_callback(self, msg):
        self.allow_frames(msg.data)


def depth_m(msg):
    """A 16UC1 (mm) depth frame as float m, NaN where there is no reading; None if
    another encoding."""
    if msg.encoding not in ('16UC1', 'mono16') or msg.is_bigendian:
        return None
    d = np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
    out = d.astype(np.float32) / 1000.0
    out[d == 0] = np.nan
    return out


def changed_fraction(a, b, tol):
    """Of the pixels measured in both small frames, the share whose depth differs by
    more than tol (m); None when they cannot be compared."""
    if a is None or b is None or a.shape != b.shape:
        return None
    both = np.isfinite(a) & np.isfinite(b)
    n = int(both.sum())
    if n < 100:
        return None
    return float((np.abs(a[both] - b[both]) > tol).sum()) / n


def in_picture(p, k, width, height, margin, near=0.3):
    """Is the point p (optical frame, m) -- or anything within `margin` of it -- in
    the picture of intrinsics k, at a depth the camera measures (from `near`: the D455
    has no depth nearer ~0.3 m, and what it does not measure the self-filter does not
    clear round)?"""
    x, y, z = (float(v) for v in p)
    if z + margin < near or z > 3.0:
        return False
    pad = margin * float(k[0, 0]) / max(z, 0.05)
    u = float(k[0, 0]) * x / z + float(k[0, 2])
    v = float(k[1, 1]) * y / z + float(k[1, 2])
    return -pad <= u <= width + pad and -pad <= v <= height + pad


def make_box(vals, margin=0.0):
    """exclude_box's 12 numbers -> (centre, axes rows (into, long, third), half sizes +
    margin), or None."""
    if len(vals) != 12 or not all(math.isfinite(v) for v in vals):
        return None
    c = np.array(vals[0:3])
    a = np.array(vals[3:6])
    lg = np.array(vals[6:9])
    half = np.abs(np.array(vals[9:12])) + float(margin)
    if np.linalg.norm(a) < 1e-6:
        return None
    a = a / np.linalg.norm(a)
    lg = lg - (lg @ a) * a
    if np.linalg.norm(lg) < 1e-6:                   # no long edge: any square to a
        lg = np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0])
    lg = lg / np.linalg.norm(lg)
    return c, np.stack([a, lg, np.cross(a, lg)]), half


def inside_box(pts, box):
    """(N,) bool: the (N, 3) points (map frame) inside the box."""
    c, axes, half = box
    local = (np.asarray(pts, float) - c) @ axes.T
    return np.all(np.abs(local) <= half, axis=1)


def transform_matrix(tr):
    """4x4 of a geometry_msgs Transform."""
    x, y, z, w = tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
    return m


def cut_box(d, k, t, box):
    """The uint16 (mm) depth d with the pixels whose point lies in the box (map frame;
    t: 4x4 map <- optical) set to 0 -- only the window the box's corners project to,
    or the whole picture when a corner is behind the camera."""
    c, axes, half = box
    r, p = t[:3, :3], t[:3, 3]
    corners = np.array([c + axes.T @ (half * np.array(s)) for s in
                        [(i, j, l) for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)]])
    co = (corners - p) @ r                           # optical frame
    h, w = d.shape
    if np.all(co[:, 2] > 0.05):
        u = k[0, 0] * co[:, 0] / co[:, 2] + k[0, 2]
        v = k[1, 1] * co[:, 1] / co[:, 2] + k[1, 2]
        u0, u1 = max(0, int(np.floor(u.min()))), min(w, int(np.ceil(u.max())) + 1)
        v0, v1 = max(0, int(np.floor(v.min()))), min(h, int(np.ceil(v.max())) + 1)
        if u0 >= u1 or v0 >= v1:
            return d                                 # off the picture
    else:
        u0, u1, v0, v1 = 0, w, 0, h
    win = d[v0:v1, u0:u1].astype(np.float64) / 1000.0
    vv, uu = np.mgrid[v0:v1, u0:u1]
    pts = np.stack([(uu - k[0, 2]) / k[0, 0] * win, (vv - k[1, 2]) / k[1, 1] * win, win], -1)
    world = pts.reshape(-1, 3) @ r.T + p
    cut = inside_box(world, box).reshape(win.shape) & (win > 0)
    if not cut.any():
        return d
    out = d.copy()
    out[v0:v1, u0:u1][cut] = 0
    return out


def cut_cloud(msg, t, box):
    """The PointCloud2 without its points inside the box (map frame; t: 4x4 map <- the
    cloud's frame). Float32 x, y, z fields only; anything else passes as it is."""
    names = {f.name: f for f in msg.fields}
    n = msg.width * msg.height
    if n == 0 or msg.is_bigendian or not all(a in names and names[a].datatype == 7
                                             for a in ('x', 'y', 'z')):
        return msg
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(n, msg.point_step)
    xyz = np.stack([raw[:, names[a].offset:names[a].offset + 4].copy().view(np.float32)[:, 0]
                    for a in ('x', 'y', 'z')], 1).astype(np.float64)
    world = xyz @ t[:3, :3].T + t[:3, 3]
    keep = ~inside_box(world, box)
    if keep.all():
        return msg
    out = PointCloud2()
    out.header, out.fields, out.is_bigendian = msg.header, msg.fields, msg.is_bigendian
    out.point_step, out.height = msg.point_step, 1
    out.width = int(keep.sum())
    out.row_step = out.point_step * out.width
    out.is_dense = msg.is_dense
    out.data = raw[keep].tobytes()
    return out


def merge_clouds(parts):
    """One PointCloud2 of several of the same layout and frame (the LiDAR's, the
    robot standing still); the newest one's stamp. None if there are none."""
    parts = [m for m in parts if m.width * m.height > 0]
    if not parts:
        return None
    first = parts[-1]
    same = [m for m in parts if m.point_step == first.point_step
            and m.header.frame_id == first.header.frame_id
            and [f.name for f in m.fields] == [f.name for f in first.fields]]
    out = PointCloud2()
    out.header = first.header
    out.fields, out.is_bigendian = first.fields, first.is_bigendian
    out.point_step = first.point_step
    out.height = 1
    out.width = sum(m.width * m.height for m in same)
    out.row_step = out.point_step * out.width
    out.is_dense = all(m.is_dense for m in same)
    out.data = b''.join(bytes(m.data) for m in same)
    return out


def run_gui(node):
    """Tk control panel. Skipped when there is no display."""
    import tkinter as tk

    root = tk.Tk()
    root.title('Octomap Controller')
    root.geometry('300x150')

    tk.Label(root, text='Octomap: on refresh + on scene changes', font=('Helvetica', 12)).pack(pady=10)
    btn = tk.Button(root, text='Refresh Octomap',
                    command=lambda: node.allow_frames(
                        node.get_parameter('default_frames').value),
                    font=('Helvetica', 16), bg='lightblue')
    btn.pack(expand=True, fill='both', padx=20, pady=10)

    root.protocol('WM_DELETE_WINDOW', rclpy.shutdown)
    root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = OctomapGater()

    gui_thread = None
    if os.environ.get('DISPLAY'):
        try:
            gui_thread = threading.Thread(target=run_gui, args=(node,), daemon=True)
            gui_thread.start()
        except Exception as exc:
            node.get_logger().warn(f'GUI unavailable ({exc}); service only')
    else:
        node.get_logger().info('no DISPLAY: running without the Tk panel')

    code = 0
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:                        # noqa: BLE001 - said, and a non-zero exit
        if type(exc).__name__ == 'ExternalShutdownException':
            pass                                    # (the Tk window closed: rclpy.shutdown)
        else:
            # a callback's bug: loud, with its traceback, and exit 1 -- so launch says
            # the gater died (it was silent, exit 0, 2026-11-17 review)
            traceback.print_exc()
            code = 1
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except BaseException:                       # a second Ctrl-C mid-cleanup
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException:                       # noqa: BLE001
            pass
        # leave now: a normal exit waits on the Tk thread's Tcl interpreter and
        # could outlive Ctrl-C and SIGTERM, leaving `ros2 launch` waiting (11-17)
        os._exit(code)


if __name__ == '__main__':
    main()
