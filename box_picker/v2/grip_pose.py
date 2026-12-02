"""The orientation of a front to grip (24 Nov 2026): which way it faces, so the arm can set its suction
cup flat on it, as for a fallen box lying turned. A top pick has none (the arm comes straight down, as
before). Only numpy: the robot's node imports it too.

The face's own frame:
    x  into the face: the way the cup moves in (minus the face's outward normal)
    y  along the face's long edge, pointed left (else up, else forward) so it doesn't flip
    z  x cross y
Its angles are ROS's roll / pitch / yaw (about the fixed x, y, z axes: R = Rz(yaw) Ry(pitch) Rx(roll)),
in a frame with x forward, y left, z up (the robot's world frame; on this PC, the camera's view made
level with the accelerometer). A front face square to the camera: 0, 0, 0. A face the cup must come
in to heading 20 deg to the left: yaw +20. A box standing on its end (long edge up): roll 90.

The direction wobbles a few degrees from frame to frame on a small face, so over the frames that
agree on the target the middle value (median) is taken (median_axes)."""
import numpy as np


def face_axes(face, intr):
    """(normal, long edge) of a faces.Face, unit vectors, camera frame: its rectangle's corners
    (drawn into the image from the plane) put back on the plane."""
    n = np.asarray(face.normal, float)
    c = np.asarray(face.centroid, float)
    pts = []
    for u, v in face.corners_px:
        ray = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
        pts.append(ray * (n @ c) / (n @ ray))
    e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
    long = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    long = long - (long @ n) * n
    return n / np.linalg.norm(n), long / np.linalg.norm(long)


def median_axes(axes, ref=0):
    """The middle (normal, long edge) of [(normal, long), ...] from several frames. Each frame's
    edge is first turned to the one of its four (long, short, either way) nearest the ref frame's,
    so a nearly square face whose long edge swaps between frames doesn't spoil it."""
    n0, l0 = (np.asarray(v, float) for v in axes[ref])
    ns, ls = [], []
    for n, l in axes:
        n, l = np.asarray(n, float), np.asarray(l, float)
        n = n if n @ n0 >= 0 else -n
        s = np.cross(n, l)
        ns.append(n)
        ls.append(max((l, -l, s, -s), key=lambda c: c @ l0))
    n = np.median(ns, axis=0)
    n /= np.linalg.norm(n)
    l = np.median(ls, axis=0)
    l -= (l @ n) * n
    return n, l / np.linalg.norm(l)


def level_axes(up):
    """The camera's view made level, in camera coordinates: (forward, left, up) unit vectors."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    return fwd, np.cross(up, fwd), up


def rotation(normal, long, X=(1, 0, 0), Y=(0, 1, 0), Z=(0, 0, 1)):
    """The face's frame (see the top) as a 3x3 matrix whose columns are its x, y, z axes, in the
    frame whose forward, left and up are X, Y, Z (given in the same coordinates as normal and long)."""
    B = np.array([X, Y, Z], float)                 # rows: forward, left, up
    n, l = B @ np.asarray(normal, float), B @ np.asarray(long, float)
    x = -n / np.linalg.norm(n)
    y = l - (l @ x) * x
    y /= np.linalg.norm(y)
    for k in (1, 2, 0):                            # left, else up, else forward
        if abs(y[k]) > 0.2:
            y = y if y[k] > 0 else -y
            break
    return np.column_stack([x, y, np.cross(x, y)])


def rpy_deg(R):
    """ROS roll, pitch, yaw of a rotation matrix, degrees."""
    c = np.hypot(R[0, 0], R[1, 0])
    if c > 1e-3:                                   # (under: within 0.06 deg of straight up or down)
        roll, pitch, yaw = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(-R[2, 0], c), np.arctan2(R[1, 0], R[0, 0])
    else:                                          # x straight up or down: all the turn in yaw
        roll, pitch, yaw = 0.0, np.arctan2(-R[2, 0], c), np.arctan2(-R[0, 1], R[1, 1])
    return [float(np.degrees(a)) for a in (roll, pitch, yaw)]

