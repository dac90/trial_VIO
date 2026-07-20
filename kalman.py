import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AGZ", "Log Files")

# timestamps in this dataset are in microseconds (PX4/Pixhawk hrt_absolute_time
# convention), so 10ms of tolerance is 10,000 units
EXACT_MATCH_TOLERANCE = 10_000

# WGS84 geographic (lat, lon) -> WGS 84 / UTM zone 32N, matching the
# GroundTruthAGL x_gt/y_gt/z_gt coordinate system
_WGS84_TO_UTM32N = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)


def quat_to_euler(q):
    """Convert unit quaternion [w, x, y, z] to Euler angles (roll, pitch, yaw) in radians.

    Uses the ZYX (yaw-pitch-roll) convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    w, x, y, z = q

    # roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)  # guard against numerical drift past +/-1 at the poles
    pitch = np.arcsin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])


def euler_to_quat(euler):
    """Convert Euler angles (roll, pitch, yaw) in radians to unit quaternion [w, x, y, z].

    Uses the ZYX (yaw-pitch-roll) convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    roll, pitch, yaw = euler

    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return np.array([w, x, y, z])


def rotate_vector_by_quaternion(q, v):
    """Rotate 3-vector v from body frame into world frame using unit quaternion q = [w, x, y, z]."""
    w = q[0]
    qv = np.asarray(q[1:4])
    v = np.asarray(v)
    t = 2 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_conjugate(q):
    """Conjugate of unit quaternion q = [w, x, y, z]; equals its inverse since q is unit-norm."""
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_multiply(q1, q2):
    """Hamilton product q1 (x) q2: rotating by the result applies q2's rotation first, then q1's."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


# Fixed camera-frame -> vehicle-body-frame mounting rotation (a +90 degree
# rotation about the body X axis), taken from main.py's R_cb. omega_gt/phi_gt/
# kappa_gt gives the world-to-camera rotation; this is composed with its
# inverse (camera-to-world) below to express ground-truth orientation in the
# same world-from-body convention as the onboard attitude quaternion.
R_CB = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [0.0, 1.0, 0.0]])
Q_CB = euler_to_quat(np.array([np.pi / 2, 0.0, 0.0]))

# Fixed world-frame yaw reference correction: the UTM-based omega/phi/kappa
# yaw reference and the onboard attitude's own yaw reference are offset by a
# further +90 degrees about the world Z axis (confirmed against the position
# data). Left-multiplying (rather than composing on the body side) shifts
# yaw only, leaving the already-correct roll/pitch untouched.
Q_WORLD_YAW_FIX = euler_to_quat(np.array([0.0, 0.0, np.pi / 2]))


class SequentialInterpolator:
    """Linear interpolator over a monotonically increasing timestamp series.

    Keeps a pointer to the last bracket used so that repeated calls with
    increasing query timestamps resume searching from there instead of
    restarting from the beginning of the series each time.
    """

    def __init__(self, timestamps, positions):
        self.timestamps = np.asarray(timestamps, dtype=float)
        self.positions = np.asarray(positions, dtype=float)
        self._idx = 0

    def interpolate(self, t):
        ts = self.timestamps
        n = len(ts)

        if t <= ts[0]:
            self._idx = 0
            return self.positions[0].copy()
        if t >= ts[-1]:
            self._idx = n - 2
            return self.positions[-1].copy()

        if t < ts[self._idx]:
            self._idx = 0
        while self._idx < n - 2 and ts[self._idx + 1] < t:
            self._idx += 1

        t0, t1 = ts[self._idx], ts[self._idx + 1]

        # Exact Match
        if abs(t - t0) <= EXACT_MATCH_TOLERANCE:
            return self.positions[self._idx].copy()
        if abs(t - t1) <= EXACT_MATCH_TOLERANCE:
            return self.positions[self._idx + 1].copy()

        alpha = (t - t0) / (t1 - t0)
        return self.positions[self._idx] + alpha * (self.positions[self._idx + 1] - self.positions[self._idx])


def slerp(q0, q1, alpha):
    """Spherical linear interpolation between unit quaternions q0 and q1 at fraction alpha in [0, 1]."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)

    dot = np.dot(q0, q1)
    if dot < 0.0:
        # take the shorter path around the hypersphere: q and -q represent
        # the same rotation, so flipping the sign here avoids interpolating
        # "the long way around", which is what produces erratic jumps
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)

    if dot > 0.9995:
        # nearly identical rotations: linear interpolation is numerically
        # safer here since sin(theta_0) below would be close to zero
        result = q0 + alpha * (q1 - q0)
        return result / np.linalg.norm(result)

    theta_0 = np.arccos(dot)
    theta = theta_0 * alpha
    sin_theta_0 = np.sin(theta_0)
    s0 = np.cos(theta) - dot * np.sin(theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


class QuaternionSequentialInterpolator:
    """Like SequentialInterpolator, but spherically interpolates (slerps) unit quaternions.

    Linearly interpolating Euler angles (or raw quaternion components) can
    produce artifacts near angle wraparound / antipodal quaternions -
    slerp avoids both by always taking the shortest rotational path between
    samples and staying on the unit quaternion manifold throughout.
    """

    def __init__(self, timestamps, quaternions):
        self.timestamps = np.asarray(timestamps, dtype=float)
        q = np.asarray(quaternions, dtype=float)
        self.quaternions = q / np.linalg.norm(q, axis=1, keepdims=True)
        self._idx = 0

    def interpolate(self, t):
        ts = self.timestamps
        n = len(ts)

        if t <= ts[0]:
            self._idx = 0
            return self.quaternions[0].copy()
        if t >= ts[-1]:
            self._idx = n - 2
            return self.quaternions[-1].copy()

        if t < ts[self._idx]:
            self._idx = 0
        while self._idx < n - 2 and ts[self._idx + 1] < t:
            self._idx += 1

        t0, t1 = ts[self._idx], ts[self._idx + 1]

        # Exact Match
        if abs(t - t0) <= EXACT_MATCH_TOLERANCE:
            return self.quaternions[self._idx].copy()
        if abs(t - t1) <= EXACT_MATCH_TOLERANCE:
            return self.quaternions[self._idx + 1].copy()

        alpha = (t - t0) / (t1 - t0)
        return slerp(self.quaternions[self._idx], self.quaternions[self._idx + 1], alpha)


_gt_timestamp_lookup = None


def _get_ground_truth_timestamps(log_dir=LOG_DIR):
    """imgid -> timestamp lookup for GroundTruthAGL rows.

    GroundTruthAGL has no timestamp column of its own, so this pulls one
    from GroundTruthAGM: column 0 is the timestamp, column 1 is the imgid
    it corresponds to. Loaded once and cached for subsequent calls.
    """
    global _gt_timestamp_lookup
    if _gt_timestamp_lookup is None:
        agm = pd.read_csv(os.path.join(log_dir, "GroundTruthAGM.csv"), usecols=[0, 1])
        agm.columns = [c.strip() for c in agm.columns]
        _gt_timestamp_lookup = agm.rename(columns={"Timpstemp": "timestamp"})
    return _gt_timestamp_lookup

def _load_ground_truth_interpolator(log_dir=LOG_DIR):
    gt = pd.read_csv(os.path.join(log_dir, "GroundTruthAGL.csv"))
    gt.columns = [c.strip() for c in gt.columns]

    timestamps = _get_ground_truth_timestamps(log_dir)
    merged = gt.merge(timestamps, on="imgid").sort_values("timestamp")
    return SequentialInterpolator(merged["timestamp"].values, merged[["x_gt", "y_gt", "z_gt"]].values)


def _load_gps_interpolator(log_dir=LOG_DIR):
    gps = pd.read_csv(os.path.join(log_dir, "OnboardGPS.csv"))
    gps.columns = [c.strip() for c in gps.columns]
    gps = gps.rename(columns={"Timpstemp": "timestamp"}).sort_values("timestamp")

    # reproject lat/lon (WGS84) into WGS 84 / UTM zone 32N so it lives in the
    # same easting/northing/altitude frame as GroundTruthAGL's x_gt/y_gt/z_gt
    easting, northing = _WGS84_TO_UTM32N.transform(gps["lon"].values, gps["lat"].values)
    positions = np.column_stack([easting, northing, gps["alt"].values])
    return SequentialInterpolator(gps["timestamp"].values, positions)


def _load_ground_truth_orientation_interpolator(log_dir=LOG_DIR):
    gt = pd.read_csv(os.path.join(log_dir, "GroundTruthAGL.csv"))
    gt.columns = [c.strip() for c in gt.columns]

    timestamps = _get_ground_truth_timestamps(log_dir)
    merged = gt.merge(timestamps, on="imgid").sort_values("timestamp")

    # omega_gt/phi_gt/kappa_gt are stored in degrees; convert each row to a
    # quaternion up front so interpolation between rows can slerp instead of
    # linearly blending Euler angles (which is what caused the erratic
    # behavior near angle wraparounds, e.g. kappa_gt swinging through +/-180)
    euler_rad = np.radians(merged[["omega_gt", "phi_gt", "kappa_gt"]].values)

    quats = []
    for e in euler_rad:
        # euler_to_quat(e) gives the world-to-camera rotation; invert it to
        # get camera-to-world, then compose with the fixed camera->body
        # mounting rotation Q_CB so the result is directly comparable to the
        # onboard attitude quaternion (world-from-body), matching how
        # main.py's build_gt_trajectory() derives ground-truth orientation
        q_world_to_camera = euler_to_quat(e)
        q_camera_to_world = quat_conjugate(q_world_to_camera)
        q_body = quat_multiply(q_camera_to_world, Q_CB)
        quats.append(quat_multiply(Q_WORLD_YAW_FIX, q_body))
    quats = np.array(quats)

    return QuaternionSequentialInterpolator(merged["timestamp"].values, quats)


def _load_onboard_orientation_interpolator(log_dir=LOG_DIR):
    pose = pd.read_csv(os.path.join(log_dir, "OnboardPose.csv"))
    pose.columns = [c.strip() for c in pose.columns]
    pose = pose.rename(columns={"Timpstemp": "timestamp"}).sort_values("timestamp")
    quats = pose[["Attitude_w", "Attitude_x", "Attitude_y", "Attitude_z"]].values
    return QuaternionSequentialInterpolator(pose["timestamp"].values, quats)


_gt_interpolator = None
_gps_interpolator = None
_gt_orientation_interpolator = None
_onboard_orientation_interpolator = None


def interpolate_ground_truth_position(t, log_dir=LOG_DIR):
    """Linearly interpolate [x_gt, y_gt, z_gt] at timestamp t. Call with increasing t."""
    global _gt_interpolator
    if _gt_interpolator is None:
        _gt_interpolator = _load_ground_truth_interpolator(log_dir)
    return _gt_interpolator.interpolate(t)


def interpolate_gps_position(t, log_dir=LOG_DIR):
    """Linearly interpolate [easting, northing, alt] (WGS 84 / UTM zone 32N) at timestamp t. Call with increasing t."""
    global _gps_interpolator
    if _gps_interpolator is None:
        _gps_interpolator = _load_gps_interpolator(log_dir)
    return _gps_interpolator.interpolate(t)


def interpolate_ground_truth_orientation(t, log_dir=LOG_DIR):
    """Interpolate ground-truth orientation at timestamp t, returned as a [w, x, y, z] quaternion.

    Each omega_gt/phi_gt/kappa_gt row is first converted to a quaternion,
    then consecutive quaternions are spherically interpolated (slerp) at t.
    Call with increasing t.
    """
    global _gt_orientation_interpolator
    if _gt_orientation_interpolator is None:
        _gt_orientation_interpolator = _load_ground_truth_orientation_interpolator(log_dir)
    return _gt_orientation_interpolator.interpolate(t)


def interpolate_onboard_orientation(t, log_dir=LOG_DIR):
    """Interpolate the onboard/autopilot attitude at timestamp t, returned as a [w, x, y, z] quaternion.

    This is the OnboardPose Attitude_w/x/y/z quaternion, spherically
    interpolated (slerp) between samples. Used only as a benchmark/comparison
    against ground truth, not as part of the estimation pipeline itself.
    Call with increasing t.
    """
    global _onboard_orientation_interpolator
    if _onboard_orientation_interpolator is None:
        _onboard_orientation_interpolator = _load_onboard_orientation_interpolator(log_dir)
    return _onboard_orientation_interpolator.interpolate(t)


# ---------------------------------------------------------------------------
# Phase 1: pure IMU strapdown integration (no filter, no covariance, no bias
# estimation yet). Frame resolution (Phase 0) is deliberately deferred - this
# integrates RawGyro/RawAccel directly and initializes from ground truth's
# own (Q_CB/Q_WORLD_YAW_FIX-corrected) orientation, so any systematic
# orientation error beyond plain IMU noise is expected and attributable to
# that still-open gap, not necessarily a bug in the integration itself.
# ---------------------------------------------------------------------------

# Temporary fixed biases - Phase 1 has no bias estimation, these are supplied
# constants, not derived from any filter.
TEMP_GYRO_BIAS = np.array([-0.015, -0.027, 0.031])

# A small, plausible pure sensor bias (gravity's contribution is no longer
# folded in here - see GRAVITY_WORLD below, which the velocity update adds
# back explicitly).
TEMP_ACCEL_BIAS = np.array([0.6, -0.65, 0.6])

# World-frame gravity vector (UTM world frame is Z-up, so gravity points
# along -Z), added explicitly in the velocity update now that TEMP_ACCEL_BIAS
# no longer cancels it on its own.
GRAVITY_WORLD = np.array([0.0, 0.0, -9.81])


def exp_quat(phi):
    """Exponential map: rotation vector phi (axis * angle, radians) to a unit quaternion."""
    angle = np.linalg.norm(phi)
    if angle < 1e-8:
        # small-angle approximation avoids a 0/0 division on the rotation axis
        return np.array([1.0, phi[0] / 2, phi[1] / 2, phi[2] / 2])
    axis = phi / angle
    half = angle / 2.0
    return np.array([np.cos(half), *(axis * np.sin(half))])


def log_quat(q):
    """Logarithmic map: unit quaternion [w, x, y, z] to a rotation vector (axis * angle, radians).

    Inverse of exp_quat. q and -q represent the same rotation, so the
    representative with non-negative scalar part is used, giving the
    smaller of the two possible angles.
    """
    q = np.asarray(q, dtype=float)
    if q[0] < 0:
        q = -q
    w = np.clip(q[0], -1.0, 1.0)
    v = q[1:4]
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-8:
        return 2 * v
    angle = 2 * np.arctan2(v_norm, w)
    return (angle / v_norm) * v


_raw_imu = None


def _get_raw_imu(log_dir=LOG_DIR):
    """Combined RawGyro + RawAccel samples: timestamp, gx/gy/gz (rad/s), ax/ay/az (m/s^2).

    Both logs have the same number of rows at nearly (within ~1ms) the same
    timestamps, so they're paired by row index rather than merged/interpolated.
    """
    global _raw_imu
    if _raw_imu is None:
        gyro = pd.read_csv(os.path.join(log_dir, "RawGyro.csv"))
        gyro.columns = [c.strip() for c in gyro.columns]
        accel = pd.read_csv(os.path.join(log_dir, "RawAccel.csv"))
        accel.columns = [c.strip() for c in accel.columns]

        timestamps = gyro["Timpstemp"].values.astype(float)
        gyro_xyz = gyro[["x", "y", "z"]].values
        accel_xyz = accel[["x", "y", "z"]].values

        order = np.argsort(timestamps)
        _raw_imu = (timestamps[order], gyro_xyz[order], accel_xyz[order])
    return _raw_imu


def _interp_imu_sample(t, timestamps, gyro, accel):
    """Linearly interpolate gyro/accel at timestamp t, clamped at the ends."""
    if t <= timestamps[0]:
        return gyro[0], accel[0]
    if t >= timestamps[-1]:
        return gyro[-1], accel[-1]
    i = np.searchsorted(timestamps, t) - 1
    t0, t1 = timestamps[i], timestamps[i + 1]
    alpha = (t - t0) / (t1 - t0)
    g = gyro[i] + alpha * (gyro[i + 1] - gyro[i])
    a = accel[i] + alpha * (accel[i + 1] - accel[i])
    return g, a


def _strapdown_step(p, v, q, dt_us, gyro0, gyro1, accel0, accel1, gyro_bias, accel_bias):
    """One trapezoidal strapdown step from (p, v, q) over dt_us microseconds."""
    dt = dt_us * 1e-6

    omega_avg = 0.5 * (gyro0 + gyro1) - gyro_bias
    accel_avg = 0.5 * (accel0 + accel1) - accel_bias

    q_new = quat_multiply(q, exp_quat(omega_avg * dt))
    q_new = q_new / np.linalg.norm(q_new)

    # rotate the average specific force by the midpoint orientation (halfway
    # through the interval) for second-order accuracy, matching the
    # trapezoidal/midpoint preintegration scheme discussed earlier
    q_mid = quat_multiply(q, exp_quat(omega_avg * dt * 0.5))
    a_world = rotate_vector_by_quaternion(q_mid, accel_avg) + GRAVITY_WORLD

    v_new = v + a_world * dt
    p_new = p + 0.5 * (v + v_new) * dt

    return p_new, v_new, q_new


def integrate_imu_strapdown(t_start, t_end, p0, v0, q0, gyro_bias=TEMP_GYRO_BIAS,
                             accel_bias=TEMP_ACCEL_BIAS, log_dir=LOG_DIR, return_trajectory=False):
    """Integrate raw gyro/accel from t_start to t_end starting at (p0, v0, q0).

    Uses every raw IMU sample strictly inside (t_start, t_end), plus the
    (linearly interpolated) IMU reading at t_start and t_end themselves, so
    the integrated window exactly matches the requested one regardless of
    where it falls relative to the raw sample grid.
    """
    timestamps, gyro, accel = _get_raw_imu(log_dir)

    i0 = np.searchsorted(timestamps, t_start)
    i1 = np.searchsorted(timestamps, t_end)
    inner_ts = timestamps[i0:i1]
    inner_gyro = gyro[i0:i1]
    inner_accel = accel[i0:i1]

    g_start, a_start = _interp_imu_sample(t_start, timestamps, gyro, accel)
    g_end, a_end = _interp_imu_sample(t_end, timestamps, gyro, accel)

    node_ts = np.concatenate([[t_start], inner_ts, [t_end]])
    node_gyro = np.vstack([g_start, inner_gyro, g_end])
    node_accel = np.vstack([a_start, inner_accel, a_end])

    p, v, q = np.asarray(p0, dtype=float), np.asarray(v0, dtype=float), np.asarray(q0, dtype=float)
    traj = [(t_start, p.copy(), v.copy(), q.copy())]
    for i in range(len(node_ts) - 1):
        dt_us = node_ts[i + 1] - node_ts[i]
        if dt_us <= 0:
            continue
        p, v, q = _strapdown_step(p, v, q, dt_us, node_gyro[i], node_gyro[i + 1],
                                   node_accel[i], node_accel[i + 1], gyro_bias, accel_bias)
        traj.append((node_ts[i + 1], p.copy(), v.copy(), q.copy()))

    if return_trajectory:
        return traj
    return p, v, q


def test_imu_strapdown_drift(window_seconds=3.0, n_windows=8, velocity_delta_seconds=0.5, log_dir=LOG_DIR):
    """Phase 1 validation: open-loop strapdown integration vs. ground truth over short windows.

    For several starting timestamps spread across the flight: take ground
    truth position/orientation at t_start (orientation via the Q_CB/
    Q_WORLD_YAW_FIX-corrected pipeline), estimate initial velocity by
    finite-differencing ground truth position, integrate forward
    window_seconds of raw IMU, then compare the endpoint against ground
    truth at t_end. Prints position error (m) and orientation error
    (geodesic degrees) per window.
    """
    timestamps, _, _ = _get_raw_imu(log_dir)
    t0_candidates = np.linspace(timestamps[0], timestamps[-1] - window_seconds * 1e6, n_windows)

    dv = velocity_delta_seconds * 1e6
    print(f"{'t_start (s)':>12} {'pos err (m)':>12} {'orient err (deg)':>18}")
    for t_start in t0_candidates:
        t_end = t_start + window_seconds * 1e6

        p0 = interpolate_ground_truth_position(t_start, log_dir)
        q0 = interpolate_ground_truth_orientation(t_start, log_dir)
        p_before = interpolate_ground_truth_position(t_start - dv, log_dir)
        p_after = interpolate_ground_truth_position(t_start + dv, log_dir)
        v0 = (p_after - p_before) / (2 * velocity_delta_seconds)

        p_est, v_est, q_est = integrate_imu_strapdown(t_start, t_end, p0, v0, q0, log_dir=log_dir)

        p_true = interpolate_ground_truth_position(t_end, log_dir)
        q_true = interpolate_ground_truth_orientation(t_end, log_dir)

        pos_err = np.linalg.norm(p_est - p_true)
        dot = np.clip(np.abs(np.dot(q_est, q_true)), -1.0, 1.0)
        orient_err_deg = np.degrees(2 * np.arccos(dot))

        print(f"{t_start * 1e-6:12.1f} {pos_err:12.2f} {orient_err_deg:18.1f}")


def get_delta_orientation_series(timestamps, log_dir=LOG_DIR):
    """Per-step (t_i -> t_i+1) incremental rotation, IMU-integrated vs. ground truth (degrees).

    The IMU side integrates gyro alone over just that one step, starting
    from identity (q0 = [1,0,0,0]), so the result IS the relative rotation
    the gyro reports for that step - no absolute orientation involved. This
    sidesteps the still-open Phase 0 frame question entirely: it only checks
    whether the *relative* rotation the gyro measured over a short interval
    matches the *relative* rotation ground truth actually underwent, about
    each axis, independent of what fixed frame offset the two are related by.
    """
    imu_deltas = []
    gt_deltas = []
    identity_q = np.array([1.0, 0.0, 0.0, 0.0])
    for t0, t1 in zip(timestamps[:-1], timestamps[1:]):
        _, _, q_imu_delta = integrate_imu_strapdown(t0, t1, np.zeros(3), np.zeros(3), identity_q, log_dir=log_dir)
        imu_deltas.append(np.degrees(log_quat(q_imu_delta)))

        q0 = interpolate_ground_truth_orientation(t0, log_dir)
        q1 = interpolate_ground_truth_orientation(t1, log_dir)
        q_gt_delta = quat_multiply(quat_conjugate(q0), q1)
        gt_deltas.append(np.degrees(log_quat(q_gt_delta)))

    return np.array(imu_deltas), np.array(gt_deltas)


def get_delta_velocity_series(timestamps, velocity_delta_seconds=0.5, log_dir=LOG_DIR):
    """Per-step (t_i -> t_i+1) change in velocity, IMU-integrated vs. ground truth (m/s).

    Ground truth has no direct velocity signal, so it's estimated at each
    endpoint by central-differencing ground-truth position. The IMU side
    integrates accel alone over just that one step (v0 = 0), starting from
    ground truth's own orientation at t_i so the accelerometer reading has
    something to rotate by. Unlike the orientation comparison above, this
    one is NOT fully decoupled from the open Phase 0 frame question - but
    because each step re-starts from ground truth's orientation rather than
    accumulating across the whole flight, a fixed frame offset would show up
    here as a roughly consistent per-axis bias rather than growing drift.
    """
    dv = velocity_delta_seconds * 1e6

    def gt_velocity(t):
        p_before = interpolate_ground_truth_position(t - dv, log_dir)
        p_after = interpolate_ground_truth_position(t + dv, log_dir)
        return (p_after - p_before) / (2 * velocity_delta_seconds)

    imu_deltas = []
    gt_deltas = []
    for t0, t1 in zip(timestamps[:-1], timestamps[1:]):
        q0 = interpolate_ground_truth_orientation(t0, log_dir)
        _, v_imu_delta, _ = integrate_imu_strapdown(t0, t1, np.zeros(3), np.zeros(3), q0, log_dir=log_dir)
        imu_deltas.append(v_imu_delta)

        gt_deltas.append(gt_velocity(t1) - gt_velocity(t0))

    return np.array(imu_deltas), np.array(gt_deltas)


def plot_delta_orientation_comparison(timestamps, imu_deltas_deg, gt_deltas_deg):
    labels = ["Delta Rx (deg)", "Delta Ry (deg)", "Delta Rz (deg)"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    for i, ax in enumerate(axes):
        ax.plot(timestamps[1:], gt_deltas_deg[:, i], label="Ground Truth", color="tab:blue")
        ax.plot(timestamps[1:], imu_deltas_deg[:, i], label="IMU (gyro only)", color="tab:orange")
        ax.set_ylabel(labels[i])
        ax.legend()
    axes[-1].set_xlabel("Timestamp")
    fig.suptitle("Per-Step Delta Orientation: IMU vs Ground Truth")
    return fig


def plot_delta_velocity_comparison(timestamps, imu_deltas, gt_deltas):
    labels = ["Delta Vx (m/s)", "Delta Vy (m/s)", "Delta Vz (m/s)"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    for i, ax in enumerate(axes):
        ax.plot(timestamps[1:], gt_deltas[:, i], label="Ground Truth", color="tab:blue")
        ax.plot(timestamps[1:], imu_deltas[:, i], label="IMU (accel only)", color="tab:orange")
        ax.set_ylabel(labels[i])
        ax.legend()
    axes[-1].set_xlabel("Timestamp")
    fig.suptitle("Per-Step Delta Velocity: IMU vs Ground Truth")
    return fig


def plot_position_comparison(timestamps, gt_positions, gps_positions):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2], label="Ground Truth", color="tab:blue")
    ax.plot(gps_positions[:, 0], gps_positions[:, 1], gps_positions[:, 2], label="GPS", color="tab:orange")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("Drone Position: GPS vs Ground Truth (WGS 84 / UTM zone 32N)")
    ax.legend()
    return fig


def plot_orientation_comparison(timestamps, gt_orientations, onboard_orientations):
    gt_euler_deg = np.degrees(np.array([quat_to_euler(q) for q in gt_orientations]))
    onboard_euler_deg = np.degrees(np.array([quat_to_euler(q) for q in onboard_orientations]))
    labels = ["Omega / Roll (deg)", "Phi / Pitch (deg)", "Kappa / Yaw (deg)"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    for i, ax in enumerate(axes):
        ax.plot(timestamps, gt_euler_deg[:, i], label="Ground Truth", color="tab:blue")
        ax.plot(timestamps, onboard_euler_deg[:, i], label="Onboard (autopilot)", color="tab:orange")
        ax.set_ylabel(labels[i])
        ax.legend()
    axes[-1].set_xlabel("Timestamp")
    fig.suptitle("Drone Orientation: Onboard Autopilot vs Ground Truth")
    return fig


def plot_orientation_vectors_comparison(timestamps, gt_orientations, onboard_orientations):
    # both quaternion series are now in the same world-from-body convention
    # (see the camera->body correction in _load_ground_truth_orientation_interpolator),
    # so a single shared pair of body axes applies to both sources
    body_up = np.array([0.0, 0.0, 1.0])
    body_forward = np.array([1.0, 0.0, 0.0])

    gt_up = np.array([rotate_vector_by_quaternion(q, body_up) for q in gt_orientations])
    gt_forward = np.array([rotate_vector_by_quaternion(q, body_forward) for q in gt_orientations])
    onboard_up = np.array([rotate_vector_by_quaternion(q, body_up) for q in onboard_orientations])
    onboard_forward = np.array([rotate_vector_by_quaternion(q, body_forward) for q in onboard_orientations])

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(gt_up[:, 0], gt_up[:, 1], gt_up[:, 2], linestyle="-", color="tab:blue", label="Ground Truth Up")
    ax.plot(gt_forward[:, 0], gt_forward[:, 1], gt_forward[:, 2], linestyle=":", color="tab:blue",
            label="Ground Truth Forward")
    ax.plot(onboard_up[:, 0], onboard_up[:, 1], onboard_up[:, 2], linestyle="-", color="tab:orange",
            label="Onboard Up")
    ax.plot(onboard_forward[:, 0], onboard_forward[:, 1], onboard_forward[:, 2], linestyle=":", color="tab:orange",
            label="Onboard Forward")

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Drone Orientation: Onboard Autopilot vs Ground Truth (unit vectors)")
    ax.legend()
    return fig


if __name__ == "__main__":
    imgids = np.arange(1, 80002, 30)
    timestamps = _get_ground_truth_timestamps()["timestamp"].values[imgids-1]
    gt_positions = np.array([interpolate_ground_truth_position(t) for t in timestamps])
    gt_orientations = np.array([interpolate_ground_truth_orientation(t) for t in timestamps])
    gps_positions = np.array([interpolate_gps_position(t) for t in timestamps])
    onboard_orientations = np.array([interpolate_onboard_orientation(t) for t in timestamps])
    plot_position_comparison(timestamps, gt_positions, gps_positions)
    plot_orientation_comparison(timestamps, gt_orientations, onboard_orientations)
    plot_orientation_vectors_comparison(timestamps, gt_orientations, onboard_orientations)

    imu_delta_orientations, gt_delta_orientations = get_delta_orientation_series(timestamps)
    imu_delta_velocities, gt_delta_velocities = get_delta_velocity_series(timestamps)
    plot_delta_orientation_comparison(timestamps, imu_delta_orientations, gt_delta_orientations)
    plot_delta_velocity_comparison(timestamps, imu_delta_velocities, gt_delta_velocities)

    plt.show()
