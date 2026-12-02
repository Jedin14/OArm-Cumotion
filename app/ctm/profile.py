"""Motion profiles (2026-11-24): accelerate, cruise, decelerate -- on a path kept exactly as
planned. Only the timing changes, so the path's collision checks (planner, MoveIt, the map)
still stand; nothing here moves a waypoint.

The user: "when it starts to move keep accelerating it and when it is about to reach the
object decelerate it ... this should increase movement speed while avoiding obstacles".
Before, a straight line was re-timed to one constant speed (robot.retime: full speed from
the first instant, a stop from full speed), and the moves with a box on the cup were slowed
as a whole (velocity 0.4 = 16 % of the acceleration) -- the abrupt start had swung a held
box into its neighbours (2026-10-30). With a gentle start and stop the cruise can be faster
for the same (or a lower) acceleration, and the arm arrives decelerating: less overshoot to
settle out.

path_times() is a discrete time-optimal parameterisation (forward / backward pass, as
TOTG does with continuous curves): the path speed is limited at every waypoint by the
joints' velocity limits (along the path's direction there) and by its curvature, and the
path acceleration by the joints' acceleration limits; it starts and ends at rest. The
corners of the resulting trapezoid are rounded (`round_s`), so the jerk is not infinite.
"""
import numpy as np

MIN_POINTS = 24          # a path is resampled to at least this many waypoints


def densify(q, s, n_min=MIN_POINTS):
    """Waypoints added by linear interpolation (in q, as the controller does between two
    waypoints) until there are at least n_min; the given ones are all kept."""
    q = np.asarray(q, float)
    s = np.asarray(s, float)
    if len(q) >= n_min or len(q) < 2:
        return q, s
    per = int(np.ceil((n_min - 1) / (len(q) - 1)))
    qs, ss = [q[0]], [s[0]]
    for i in range(len(q) - 1):
        for k in range(1, per + 1):
            a = k / per
            qs.append(q[i] + a * (q[i + 1] - q[i]))
            ss.append(s[i] + a * (s[i + 1] - s[i]))
    return np.array(qs), np.array(ss)


def path_times(q, s, v_path=np.inf, a_path=np.inf, v_joint=None, a_joint=None, round_s=0.15):
    """(times (N,), qdot (N, J), qddot (N, J), q (N, J)) for waypoints q at increasing path
    coordinates s (m for a Cartesian line, rad for a joint path): at rest at both ends, the
    path speed <= v_path, its rate <= a_path, every joint |qdot| <= v_joint[j] and, along
    the path, |qddot| <= a_joint[j]. q may come back densified (more waypoints).

    v_path / a_path may also be one value per waypoint (2026-11-25: the one-motion way back
    -- slow while the box leaves its spot, faster after it, in one profile)."""
    s_given = np.asarray(s, float)
    q, s = densify(q, s)
    n, jn = q.shape
    v_path = _per_point(v_path, s_given, s)
    a_path = _per_point(a_path, s_given, s)
    v_joint = np.full(jn, np.inf) if v_joint is None else np.asarray(v_joint, float)
    a_joint = np.full(jn, np.inf) if a_joint is None else np.asarray(a_joint, float)
    ds = np.diff(s)
    if n < 2 or not np.all(ds > 0):
        raise ValueError('the path coordinate must increase')
    dq = np.gradient(q, s, axis=0)                   # dq/ds at each waypoint
    ddq = np.gradient(dq, s, axis=0)                 # d2q/ds2 (the curvature term)
    adq, addq = np.abs(dq), np.abs(ddq)
    with np.errstate(divide='ignore', invalid='ignore'):
        v_max = np.minimum(v_path, np.min(np.where(adq > 1e-12, v_joint / adq, np.inf), axis=1))
        # curvature: qddot = q'' sdot^2 + q' sddot -- the speed at which q'' sdot^2 alone uses
        # 90 % of a joint's acceleration is the most it may go there
        v_curve = np.min(np.where(addq > 1e-9, np.sqrt(0.9 * a_joint / addq), np.inf), axis=1)
    v_max = np.minimum(v_max, v_curve)
    v = v_max.copy()
    v[0] = v[-1] = 0.0

    def accel_at(i, vi):
        """The path acceleration available at waypoint i moving at vi: what each joint's
        acceleration leaves after the curvature takes its share (q'' vi^2), along q'."""
        with np.errstate(divide='ignore', invalid='ignore'):
            room = np.where(adq[i] > 1e-12, (a_joint - addq[i] * vi * vi) / adq[i], np.inf)
        return max(min(float(a_path[i]), float(np.min(room))), 1e-4)

    if not np.isfinite(accel_at(0, 0.0)) or not np.all(np.isfinite(v_max[1:-1])):
        raise ValueError('a path with no velocity or acceleration limit at all')
    for i in range(n - 1):                           # accelerating from rest
        a = min(accel_at(i, v[i]), accel_at(i + 1, v[i]))
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2.0 * a * ds[i]))
    for i in range(n - 2, -1, -1):                   # decelerating to rest
        a = min(accel_at(i, v[i + 1]), accel_at(i + 1, v[i + 1]))
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * a * ds[i]))
    t = _times(v, ds)
    if round_s > 0 and t[-1] > 2 * round_s:
        # the corners rounded: the path speed averaged over a window of round_s, never above
        # what it was (so no limit is exceeded); the ends stay at rest
        for _ in range(2):
            vs = v.copy()
            for i in range(1, n - 1):
                lo = np.searchsorted(t, t[i] - round_s / 2)
                hi = np.searchsorted(t, t[i] + round_s / 2, side='right')
                vs[i] = min(v[i], float(np.mean(v[lo:hi])))
            v = vs
            v[0] = v[-1] = 0.0
            t = _times(v, ds)
    qdot = dq * v[:, None]
    qdot[0] = qdot[-1] = 0.0
    qddot = np.gradient(qdot, t, axis=0)
    # the limits as the controller will see them (finite differences between waypoints): any
    # excess -- the rounded corners, the discretisation -- stretches the whole profile in time
    # (accelerations go with 1/k^2, speeds with 1/k), so nothing is over its limit
    sdd = np.gradient(v, t)
    with np.errstate(divide='ignore', invalid='ignore'):
        over = [float(np.max(np.abs(qddot) / a_joint)) if np.all(np.isfinite(a_joint)) else 0.0,
                float(np.max(np.where(np.isfinite(a_path), np.abs(sdd) / a_path, 0.0))),
                float(np.max(np.abs(qdot) / v_joint)) ** 2 if np.all(np.isfinite(v_joint)) else 0.0,
                float(np.max(np.where(np.isfinite(v_path), v / v_path, 0.0))) ** 2]
    ratio = max([r for r in over if np.isfinite(r)] + [0.0])
    if ratio > 1.0:
        k = float(np.sqrt(ratio)) * 1.001
        t, qdot, qddot = t * k, qdot / k, qddot / (k * k)
    return t, qdot, qddot, q


def _per_point(limit, s_given, s):
    """A path limit as one value per waypoint of s: a single value repeated, or one per
    given waypoint (at s_given) carried onto the densified ones (the smaller neighbour's)."""
    lim = np.asarray(limit, float)
    if lim.ndim == 0:
        return np.full(len(s), float(lim))
    if len(lim) != len(s_given):
        raise ValueError('one limit per waypoint, or one for all')
    if len(s_given) == len(s):
        return lim.copy()
    idx = np.clip(np.searchsorted(s_given, s, side='right') - 1, 0, len(lim) - 1)
    nxt = np.clip(idx + 1, 0, len(lim) - 1)
    return np.minimum(lim[idx], lim[nxt])


def _times(v, ds):
    """Waypoint times for path speeds v (at the waypoints) over segments ds."""
    mean = np.maximum(0.5 * (v[:-1] + v[1:]), 1e-9)
    dt = ds / mean
    # a segment between two points at rest (a 2-point path): at the average of its neighbours
    return np.concatenate([[0.0], np.cumsum(dt)])


def joint_path_s(q):
    """The joint-space arc length along waypoints q (N, J), rad (strictly increasing: equal
    neighbours dropped by the caller first)."""
    q = np.asarray(q, float)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])


def dedup(q, s=None, eps=1e-7):
    """Waypoints with (almost) no motion between them dropped (the first one kept)."""
    q = np.asarray(q, float)
    keep = [0]
    for i in range(1, len(q)):
        if np.max(np.abs(q[i] - q[keep[-1]])) > eps:
            keep.append(i)
    if len(keep) == 1 and len(q) > 1:
        keep.append(len(q) - 1)
    return q[keep], (None if s is None else np.asarray(s, float)[keep])


def write(jt, t, qdot, qddot, q, t0=0.0):
    """Put the profile into a trajectory_msgs/JointTrajectory (its joint order), in place."""
    from trajectory_msgs.msg import JointTrajectoryPoint
    jt.points = []
    for i in range(len(t)):
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in q[i]]
        p.velocities = [float(v) for v in qdot[i]]
        p.accelerations = [float(v) for v in qddot[i]]
        ns = int(round(float(t0 + t[i]) * 1e9))
        p.time_from_start.sec = ns // 1000000000
        p.time_from_start.nanosec = ns % 1000000000
        jt.points.append(p)
    return jt
