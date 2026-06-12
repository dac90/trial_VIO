import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer
import glob
import csv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Loads smoother GPS data into a df
def load_gps_df(gps_file):
    df = pd.read_csv(gps_file)
    df = df.sort_values("Timpstemp").reset_index(drop=True)
    df.columns = [c.strip() for c in df.columns.tolist()]
    gps_cols = ["lat", "lon", "alt", "eph_m", "epv_m", "vel_n_m_s", "vel_e_m_s", "vel_d_m_s", "s_variance_m_s"]
    block_start_mask = (df[gps_cols] != df[gps_cols].shift()).any(axis=1)
    cols_to_keep = ["Timpstemp", "imgid"] + gps_cols
    df = df.loc[block_start_mask, cols_to_keep].reset_index(drop=True)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    eastings, northings = transformer.transform(df["lon"].values, df["lat"].values)
    df["x"] = eastings
    df["y"] = northings
    df[["x", "y", "alt"]] = df[["x", "y", "alt"]].rolling(window=50, center=True, min_periods=1).mean()
    return df

# Loads smoothed barometer data into a df
def load_bar_df(bar_file):
    df = pd.read_csv(bar_file)
    df = df.sort_values("Timpstemp").reset_index(drop=True)
    df.columns = [c.strip() for c in df.columns.tolist()]
    df[["Pressure", "Altitude", "Temperature"]] = df[["Pressure", "Altitude", "Temperature"]].rolling(window=25, center=True, min_periods=1).mean()
    return df

# Loads smoothed accelerometer data into a df
def load_acc_df(acc_file):
    df = pd.read_csv(acc_file)
    df = df.sort_values("Timpstemp").reset_index(drop=True)
    df.columns = [c.strip() for c in df.columns.tolist()]
    df[["x", "y", "z"]] = df[["x", "y", "z"]].rolling(window=15, center=True, min_periods=1).mean()
    return df

# Loads gyroscope data into a df
def load_gyro_df(gyro_file):
    df = pd.read_csv(gyro_file)
    df = df.sort_values("Timpstemp").reset_index(drop=True)
    df.columns = [c.strip() for c in df.columns.tolist()]
    df[["x", "y", "z"]] = df[["x", "y", "z"]] - [-0.015, -0.027, 0.031]
    df[["x", "y", "z"]] = df[["x", "y", "z"]].rolling(window=3, center=True, min_periods=1).mean()
    return df

# Collects GPS position data
def get_gps_pos(t_query):
    cols_to_keep = ["x", "y", "alt", "eph_m", "epv_m"]
    if t_query <= gps_df["Timpstemp"].iloc[0]:
        row = gps_df.iloc[0][cols_to_keep].to_numpy()
        pos = row[:3]
        var = row[3] ** 2
    elif t_query >= gps_df["Timpstemp"].iloc[-1]:
        row = gps_df.iloc[-1][cols_to_keep].to_numpy()
        pos = row[:3]
        var = row[3] ** 2
    else:
        idx = np.searchsorted(gps_df["Timpstemp"].values, t_query) - 1
        row_0 = gps_df.iloc[idx][cols_to_keep].to_numpy()
        row_1 = gps_df.iloc[idx + 1][cols_to_keep].to_numpy()
        t_0 = gps_df.iloc[idx]["Timpstemp"]
        t_1 = gps_df.iloc[idx + 1]["Timpstemp"]
        if t_1 == t_query:
            pos = row_1[:3]
            var = 1.0 / (row_1[3] ** 2)
        else:
            alpha = (t_query - t_0) / (t_1 - t_0)
            pos = (1 - alpha) * row_0[:3] + alpha * row_1[:3]
            var = (1 - alpha) * (row_0[3]**2) + alpha * (row_1[3]**2)
    tau = np.linalg.inv(np.diag(np.array([var,var,25])))
    return pos, tau

# Collects GPS deisplacement magnitude data (for scaling)
def get_gps_dis(t_query_curr, t_query_prev):
    cols_to_keep = ["vel_n_m_s", "vel_e_m_s", "vel_d_m_s", "s_variance_m_s"]
    dt = (t_query_curr - t_query_prev) * 1e-6
    if t_query_curr <= gps_df["Timpstemp"].iloc[0]:
        row = gps_df.iloc[0][cols_to_keep].to_numpy()
        speed = np.sqrt(np.sum(row[:3]**2)) * dt
        tau = 1.0 / ((row[3]*dt) ** 2) 
    elif t_query_curr >= gps_df["Timpstemp"].iloc[-1]:
        row = gps_df.iloc[-1][cols_to_keep].to_numpy()
        speed = np.sqrt(np.sum(row[:3]**2)) * dt
        tau = 1.0 / ((row[3]*dt) ** 2)
    else:
        idx = np.searchsorted(gps_df["Timpstemp"].values, t_query_curr) - 1
        row_0 = gps_df.iloc[idx][cols_to_keep].to_numpy()
        row_1 = gps_df.iloc[idx + 1][cols_to_keep].to_numpy()
        t_0 = gps_df.iloc[idx]["Timpstemp"]
        t_1 = gps_df.iloc[idx + 1]["Timpstemp"]
        if t_1 == t_query_curr:
            speed = np.sqrt(np.sum(row_1[:3]**2)) * dt
            tau = 1.0 / ((row_1[3]*dt) ** 2)
        else:
            alpha = (t_query_curr - t_0) / (t_1 - t_0)
            speed_0 = np.sqrt(np.sum(row_0[:3]**2)) * dt
            speed_1 = np.sqrt(np.sum(row_1[:3]**2)) * dt
            speed = ((1 - alpha) * speed_0) + (alpha * speed_1)
            tau = 1.0 / ((1 - alpha) * (row_0[3]**2) + alpha * (row_1[3]**2))
    return speed, tau

# Collects barometer altitude data (absolute)
def get_bar_pos(t_query):
    if t_query <= bar_df["Timpstemp"].iloc[0]:
        h = bar_df.iloc[0]["Altitude"]
    elif t_query >= bar_df["Timpstemp"].iloc[-1]:
        h = bar_df.iloc[-1]["Altitude"]
    else:
        idx = np.searchsorted(bar_df["Timpstemp"].values, t_query) - 1
        t_0 = bar_df.iloc[idx]["Timpstemp"]
        t_1 = bar_df.iloc[idx + 1]["Timpstemp"]
        h_0 = bar_df.iloc[idx]["Altitude"]
        h_1 = bar_df.iloc[idx + 1]["Altitude"]
        if t_1 == t_query:
            h = h_1
        else:
            alpha = (t_query - t_0) / (t_1 - t_0)
            h = (1 - alpha) * h_0 + alpha * h_1
    pos = np.array([0,0,h])
    tau = np.diag(np.array([0,0,0.04]))
    return pos, tau

# Collects barometer altitude data (relative)
def get_bar_change(t_query_curr, t_query_prev):
    pos_0, _ = get_bar_pos(t_query_prev)
    pos_1, _= get_bar_pos(t_query_curr)
    d_pos = pos_1 - pos_0
    tau = np.diag(np.array([0,0,400]))
    return d_pos, tau

# Combines the two sources of absolute position data
def get_const_pos(t_query):
    gps_pos, gps_tau = get_gps_pos(t_query)
    bar_pos, bar_tau = get_bar_pos(t_query)
    pos_const = np.linalg.inv(gps_tau + bar_tau) @ ((gps_tau @ gps_pos) + (bar_tau @ bar_pos))
    pos_const_tau = gps_tau + bar_tau
    return pos_const, pos_const_tau

# Collects accelerometer data
def get_acc(t_query):
    cols_to_keep = ["x", "y", "z"]
    if t_query <= acc_df.iloc[0]["Timpstemp"]:
        pos = acc_df.iloc[0][cols_to_keep].to_numpy()
    elif t_query >= acc_df.iloc[-1]["Timpstemp"]:
        pos = acc_df.iloc[-1][cols_to_keep].to_numpy()
    else:
        idx = np.searchsorted(acc_df["Timpstemp"].values, t_query) - 1
        pos_0 = acc_df.iloc[idx][cols_to_keep].to_numpy()
        pos_1 = acc_df.iloc[idx + 1][cols_to_keep].to_numpy()
        t_0 = acc_df.iloc[idx]["Timpstemp"]
        t_1 = acc_df.iloc[idx + 1]["Timpstemp"]
        if t_1 == t_query:
            pos = pos_1
        else:
            alpha = (t_query - t_0) / (t_1 - t_0)
            pos = ((1 - alpha) * pos_0) + (alpha * pos_1)
    return pos

# Collects gyroscope data
def get_gyro(t_query_end, t_query_prev):
    R = np.eye(3)
    rotvec_cov = np.zeros((3,3), dtype=np.float64)
    idx_0 = np.searchsorted(acc_df["Timpstemp"].values, t_query_prev+1)
    idx_1 = np.searchsorted(acc_df["Timpstemp"].values, t_query_end)
    for idx in range(idx_0, idx_1+1):
        t_query_curr = min(gyro_df.iloc[idx]["Timpstemp"], t_query_end)
        omega = gyro_df.iloc[idx][["x", "y", "z"]].to_numpy()
        theta = - omega * (t_query_curr - t_query_prev) * 1e-6
        d_R = rotvec_to_R(theta)
        R = R @ d_R
        rotvec_cov = (d_R.T @ rotvec_cov @ d_R) + np.diag(np.abs(theta))
        t_query_prev = t_query_curr
    rotvec = R_to_rotvec(R)
    rotvec_tau = np.linalg.inv(rotvec_cov.astype(np.float64))
    return rotvec, rotvec_tau

# Converts euler angles to rotation matrices
def eul_to_R(euler):
    omega, phi, kappa = np.deg2rad(euler.flatten())

    cx, sx = np.cos(omega), np.sin(omega)
    cy, sy = np.cos(phi), np.sin(phi)
    cz, sz = np.cos(kappa), np.sin(kappa)

    Rx = np.array([[1, 0, 0],
                    [0, cx, -sx],
                   [0, sx, cx]])
    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]])

    return Rz @ Ry @ Rx

# Converts rotation matrices to euler angles
def R_to_eul(R):
    phi = -np.arcsin(np.clip(R[2,0], -1.0, 1.0))
    c = np.cos(phi)

    if abs(c) < 1e-8:
        omega = 0.0
        kappa = np.arctan2(-R[0,1], R[1,1])
    else:
        omega = np.arctan2(R[2,1] / c, R[2,2] / c)
        kappa = np.arctan2(R[1,0] / c, R[0,0] / c)
    return np.rad2deg(np.array([omega, phi, kappa]))

# Converts rotation matrices to rotation vectors
def R_to_rotvec(R):
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if angle < 1e-8:
        return np.zeros(3)
    axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / (2 * np.sin(angle))
    return axis * angle

# Converts rotation vectors to rotation matrices
def rotvec_to_R(rvec):
    angle = np.linalg.norm(rvec)
    if angle < 1e-8:
        return np.eye(3)
    axis = rvec / angle
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

# Converts rotation matrices to rotation vectors
def rotation_angle_from_matrix(R):
    trace = np.trace(R)
    cos_theta = (trace - 1.0) / 2.0

    # numerical safety
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    theta = np.arccos(cos_theta)
    return theta  # radians

# Calculates the appropriate rotation to force a vector downward
def align_vector_to_down(body_down, eps=1e-8):
    body_down = body_down / np.linalg.norm(body_down)
    world_down = np.array([0.0, 0.0, -1.0])

    cross = np.cross(body_down, world_down)
    sin_theta = np.linalg.norm(cross)
    cos_theta = np.dot(body_down, world_down)

    if sin_theta < eps:
        if cos_theta > 0:
            return np.eye(3)
        else:
            return np.array([
                [1, 0, 0],
                [0,-1, 0],
                [0, 0,-1]
            ])
    axis = cross / sin_theta
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])

    d_R_down = (
        np.eye(3)
        + K * sin_theta
        + K @ K * (1 - cos_theta)
    )

    return d_R_down

# Applies the orientation correction, while considering uncertainties 
# This isnt quite structured the way id like
def apply_gravity_alignment(R_unaligned, rotvec_tau, t_query):
    down_vector = get_acc(t_query)
    d_R_down = align_vector_to_down(R_unaligned.T @ down_vector)
    acc_noise = np.std(acc_df[["x","y","z"]].to_numpy(), axis=0).mean()
    acc_mag = np.sqrt(np.sum(acc_df[["x","y","z"]].to_numpy()**2, axis=1)).mean()
    sigma_tilt_noise = np.arctan(acc_noise / acc_mag)
    sigma_tilt_bias = np.radians(20) # car due to possible bias
    tilt_tau = 1/(sigma_tilt_noise**2 + sigma_tilt_bias**2)
    d_R_down_tau = np.diag([tilt_tau, tilt_tau, 0.0])

    new_rotvec_tau = rotvec_tau + d_R_down_tau
    d_rotvec_fused = np.linalg.inv(new_rotvec_tau) @ (d_R_down_tau @ R_to_rotvec(d_R_down))

    R_aligned = R_unaligned @ rotvec_to_R(d_rotvec_fused).T
    new_rotvec_tau = (new_rotvec_tau + new_rotvec_tau.T) / 2
    return R_aligned, new_rotvec_tau

# Compiles a position-data-only signal for comparison
def build_gps_trajectory():
    t_gps = gps_df["Timpstemp"]
    gps_traj = []
    for i in range(0, len(t_gps)):
        pos, _ = get_const_pos(t_gps[i])
        gps_traj.append(pos)
    return np.array(gps_traj)

# Performs not just the visual odometry, but also the data fusion
def build_vio_trajectory(image_paths, K_camera, dist_coeffs):
    orb = cv2.ORB_create(400)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    MIN_TRACKS = 200
    TARGET_TRACKS = 400

    img_ids = gps_df["imgid"].to_numpy()
    t_gps = gps_df["Timpstemp"].to_numpy()

    # --- initialise state (same as before) ---
    gps_pos, gps_tau = get_gps_pos(t_gps[0])
    bar_pos, bar_tau = get_bar_pos(t_gps[0])
    pos_tau = gps_tau + bar_tau
    pos = np.linalg.inv(pos_tau) @ ((gps_tau @ gps_pos) + (bar_tau @ bar_pos))
    R_wb = np.eye(3)
    var_init = np.radians(20)
    rotvec_tau = np.linalg.inv(np.diag([var_init**2]*3))
    R_wb, rotvec_tau = apply_gravity_alignment(R_wb, rotvec_tau, t_gps[0])
    R_wc = R_wb @ R_cb.T
    vio_traj = [pos.flatten()]
    vio_ori  = [R_wb @ np.array([0,1,0])]
    v_scale  = 1.0

    # --- seed initial tracks ---
    prev_img = cv2.imread(image_paths[img_ids[0]], cv2.IMREAD_GRAYSCALE)
    prev_img = clahe.apply(prev_img)
    kp0 = orb.detect(prev_img, None)
    # pts shape: (N, 1, 2)  — what LK expects
    pts_prev = np.array([kp.pt for kp in kp0], dtype=np.float32).reshape(-1, 1, 2)

    for i in range(1, len(img_ids)):
        print(f"Frame {i}/{len(img_ids)-1}, Time: {t_gps[i]*1e-6:.2f}s")

        curr_img = cv2.imread(image_paths[img_ids[i]], cv2.IMREAD_GRAYSCALE)
        curr_img = clahe.apply(curr_img)

        # --- forward LK track ---
        pts_curr, status_f, _ = cv2.calcOpticalFlowPyrLK(
            prev_img, curr_img, pts_prev, None, **lk_params)

        # --- forward-backward consistency check ---
        pts_back, status_b, _ = cv2.calcOpticalFlowPyrLK(
            curr_img, prev_img, pts_curr, None, **lk_params)
        fb_error = np.linalg.norm(
            pts_prev - pts_back, axis=2).reshape(-1)   # (N,)
        good = (status_f.ravel() == 1) & (status_b.ravel() == 1) & (fb_error < 1.0)

        pts_prev_good = pts_prev[good]
        pts_curr_good = pts_curr[good]

        # --- re-detect if track count is too low ---
        if len(pts_curr_good) < MIN_TRACKS:
            # Build a mask so new points don't land on existing tracks
            mask = np.ones(curr_img.shape[:2], dtype=np.uint8) * 255
            for pt in pts_curr_good.reshape(-1, 2).astype(int):
                cv2.circle(mask, tuple(pt), 10, 0, -1)
            new_kp = orb.detect(curr_img, mask)
            n_needed = TARGET_TRACKS - len(pts_curr_good)
            if new_kp:
                new_pts = np.array(
                    [kp.pt for kp in new_kp[:n_needed]],
                    dtype=np.float32).reshape(-1, 1, 2)
                pts_curr_good = np.concatenate([pts_curr_good, new_pts], axis=0)
                # We have no previous position for the fresh points,
                # so only the surviving tracks go into the geometry step.
                # The new points seed the *next* frame's tracking.

        # --- undistort for Essential Matrix (surviving tracks only) ---
        p0 = cv2.undistortPoints(
            pts_prev_good.reshape(-1,1,2), K_camera, dist_coeffs).reshape(-1,2)
        p1 = cv2.undistortPoints(
            pts_curr_good[:len(pts_prev_good)].reshape(-1,1,2),
            K_camera, dist_coeffs).reshape(-1,2)

        E, maskE = cv2.findEssentialMat(
            p0, p1,
            focal=1.0, pp=(0.,0.),
            method=cv2.USAC_MAGSAC,
            prob=0.999, threshold=0.0005)

        _, d_R_vis_c, d_pos_c, _ = cv2.recoverPose(E, p0, p1, mask=maskE)
        d_pos_c = d_pos_c.flatten()
        n_inliers = maskE.ravel().sum()

        # carry forward all current points (new seeds included) to next frame
        pts_prev = pts_curr_good
        prev_img = curr_img

        #Directional Correction, not sure why, bit it fixes a problem
        Ry_flip = np.diag([1, -1, 1])
        d_R_vis_c = R_wc.T @ Ry_flip @ R_wc @ d_R_vis_c @ R_wc.T @ Ry_flip @ R_wc

        #Rotation Contamination Correction
        angle_correction_y = 0.005 * d_pos_c[0]
        angle_correction_x = -0.005 * d_pos_c[1]
        cy, sy = np.cos(angle_correction_y), np.sin(angle_correction_y)
        cx, sx = np.cos(angle_correction_x), np.sin(angle_correction_x)
        R_correction_y = np.array([
            [ cy, 0, sy],
            [  0, 1,  0],
            [-sy, 0, cy]
        ])
        R_correction_x = np.array([
            [1,   0,  0],
            [0,  cx, -sx],
            [0,  sx,  cx]
        ])
        d_R_vis_c = d_R_vis_c @ R_correction_y @ R_correction_x

        # Numerical Error Correction
        U, _, Vt = np.linalg.svd(d_R_vis_c)
        d_R_vis_c = U @ Vt

        # Change Frame
        d_rotvec_vis = R_to_rotvec(R_cb.T @ d_R_vis_c @ R_cb)

        # Compute Uncertainty
        n_inliers = maskE.ravel().sum()
        d_rotvec_vis_c_var = (1.0 / (n_inliers + 1e-6)) * np.array([
            1 + abs(d_pos_c[1]),
            1 + abs(d_pos_c[0]),
            1.0
        ])
        d_rotvec_vis_cov = R_cb.T @ np.diag(d_rotvec_vis_c_var) @ R_cb
        d_rotvec_vis_tau = np.linalg.inv(d_rotvec_vis_cov)

        # Gryo
        d_rotvec_gyro, d_rotvec_gyro_tau = get_gyro(t_gps[i], t_gps[i-1])

        #Fuse Rotation
        d_rotvec_tau = d_rotvec_vis_tau + d_rotvec_gyro_tau
        d_rotvec = np.linalg.inv(d_rotvec_tau) @ (d_rotvec_vis_tau @ d_rotvec_vis + d_rotvec_gyro_tau @ d_rotvec_gyro)
        d_R = rotvec_to_R(d_rotvec)

        # Update Orientation
        rotvec_tau = np.linalg.inv(d_R.T @ np.linalg.inv(rotvec_tau) @ d_R + np.linalg.inv(d_rotvec_tau))
        rotvec_tau = (rotvec_tau + rotvec_tau.T) / 2
        rotvec_tau_c = np.linalg.inv(R_cb @ np.linalg.inv(rotvec_tau) @ R_cb.T)
        R_wb = R_wb @ d_R
        R_wc = R_wb @ R_cb.T 

        # Displacement
        d_pos_w = - R_wc @ d_pos_c
        dis, dis_tau = get_gps_dis(t_gps[i], t_gps[i-1])
        J = np.array([
            [ 0,    d_pos_w[2], -d_pos_w[1]],
            [-d_pos_w[2],  0,    d_pos_w[0]],
            [ d_pos_w[1], -d_pos_w[0],  0  ]
        ])
        d_pos_gps_cov_1 = dis**2 * J @ np.linalg.inv(rotvec_tau_c) @ J.T
        d_pos_gps_cov_2 = np.outer(d_pos_w, d_pos_w) / dis_tau
        d_pos_gps_tau = np.linalg.inv(d_pos_gps_cov_1 + d_pos_gps_cov_2)
        d_pos_gps = (dis * v_scale * d_pos_w)

        # Barometer Altitude Change
        d_pos_bar, d_pos_bar_tau = get_bar_change(t_gps[i], t_gps[i-1])
        d_pos_tau = d_pos_gps_tau + d_pos_bar_tau
        d_pos = np.linalg.inv(d_pos_tau) @ (d_pos_gps_tau @ d_pos_gps + d_pos_bar_tau @ d_pos_bar)

        # Update Position
        pos += d_pos
        pos_tau = np.linalg.inv(np.linalg.inv(pos_tau) + np.linalg.inv(d_pos_tau)) 
        pos_tau = (pos_tau + pos_tau.T)/2

        # GPS Position Data
        pos_tend, pos_tend_tau = get_const_pos(t_gps[i])
        pos_tend_tau = 0.0005 * pos_tend_tau
        pos = np.linalg.inv(pos_tau + pos_tend_tau) @ ((pos_tau @ pos) + (pos_tend_tau @ pos_tend))
        pos_tau = pos_tau + pos_tend_tau

        # Gravity Allignment
        if i%10 == 0:
            R_wb, rotvec_tau = apply_gravity_alignment(R_wb, rotvec_tau, t_gps[i])
            R_wc = R_wb @ R_cb.T

        #Directional Allignment
        d_pos_ref = (get_const_pos(t_gps[i])[0] - get_const_pos(t_gps[i-1])[0])[:2]
        d_pos_flat = d_pos[:2]
        v_scale += 0.1 * (np.dot(d_pos_ref, d_pos_ref) - np.dot(d_pos_flat, d_pos_ref))
        theta = np.arctan2(d_pos_flat[0]*d_pos_ref[1] - d_pos_flat[1]*d_pos_ref[0], np.dot(d_pos_flat, d_pos_ref))
        d_R_correction = rotvec_to_R(np.array([0,0,0.01*theta]))
        R_wb = R_wb @ d_R_correction
        R_wc = R_wb @ R_cb.T

        #Velocity Scale Adjustment
        if i%10 == 0:
            d_pos_ref = (get_const_pos(t_gps[i])[0] - get_const_pos(t_gps[i-10])[0])[:2]
            d_pos_flat = (pos - vio_traj[-10])[:2]
            v_scale += 0.1 * (np.linalg.norm(d_pos_ref) - np.linalg.norm(d_pos_flat))

        # Record
        vio_traj.append(pos.flatten())
        vio_ori.append(R_wb @ np.array([0,1,0]))

    return np.array(vio_traj), np.array(vio_ori)

# Collect GT data
def build_gt_trajectory(path):
    gt_traj = []
    gt_ori = []
    frame_ids = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            frame_ids.append(int(row[0]))
            gt_traj.append([float(row[1]), float(row[2]), float(row[3])])
            eul = np.array([float(row[4]), float(row[5]), float(row[6])])
            gt_ori.append(eul_to_R(eul).T @ R_cb @ np.array([0,1,0]))
    return np.array(gt_traj), np.array(gt_ori), frame_ids

# Plot Trajectories
def plot_trajectories(vio, io, gt, title="Odometry vs Ground Truth"):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(vio[:, 0], vio[:, 1], vio[:, 2], label="Visuo-Inertial Odometry", color="blue")
    ax.plot(io[:, 0], io[:, 1], io[:, 2], label="GPS and Barometer", color="green")
    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], label="Ground Truth", color="red")

    all_points = np.vstack([vio, io, gt])
    x_min, x_max = np.min(all_points[:,0]), np.max(all_points[:,0])
    y_min, y_max = np.min(all_points[:,1]), np.max(all_points[:,1])
    z_min, z_max = np.min(all_points[:,2]), np.max(all_points[:,2])

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    ax.set_title(title)

    plt.show()

########
# Main
########

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default="AGZ")
    base_dir = parser.parse_args().base_dir

    # Filenames
    IMG_DIR = f"{base_dir}/MAV Images/*.jpg"
    GPS_FILE = f"{base_dir}/Log Files/OnboardGPS.csv"
    BAR_FILE = f"{base_dir}/Log Files/BarometricPressure.csv"
    GT_FILE  = f"{base_dir}/Log Files/GroundTruthAGL.csv"
    ACC_FILE = f"{base_dir}/Log Files/RawAccel.csv"
    GYRO_FILE = f"{base_dir}/Log Files/RawGyro.csv"
    
    # Global Variables
    global gps_df, bar_df, acc_df, gyro_df, R_cb

    # Load CSV's
    image_paths = sorted(glob.glob(IMG_DIR))
    gps_df = load_gps_df(GPS_FILE)
    bar_df = load_bar_df(BAR_FILE)
    acc_df = load_acc_df(ACC_FILE)
    gyro_df = load_gyro_df(GYRO_FILE)

    #Load Camera Intrinsics
    camera_data = np.load("AGZ_subset/calibration_data.npz")
    K = camera_data["intrinsic_matrix"]
    dist_coeffs = camera_data["distCoeff"]
    R_cb = np.array([[1, 0, 0],
                    [0, 0, -1],
                    [0, 1, 0]])

    trajectory_vio, orientation_vio = build_vio_trajectory(image_paths, K, dist_coeffs)
    trajectory_gps = build_gps_trajectory()
    trajectory_gt, orientation_gt, gt_frames = build_gt_trajectory(GT_FILE)

    for _ in range(5): # Crude but helpful
        plot_trajectories(trajectory_vio, trajectory_gps, trajectory_gt, "VIO vs GT Position")
        plot_trajectories(orientation_vio, orientation_gt, orientation_gt, "VIO vs GT Front Orientation")

