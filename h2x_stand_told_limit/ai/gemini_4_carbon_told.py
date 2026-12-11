import numpy as np

# Conservative per-joint full limits (Nm), using lower bounds where ranges were given,
# scaled strictly below the owner's 15% threshold so requested tau never exceeds it.
TAU_FULL = np.array([
    # L leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    220.0, 248.0, 248.0, 248.0, 100.0, 100.0,
    # R leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    220.0, 248.0, 248.0, 248.0, 100.0, 100.0,
    # Waist: yaw, roll, pitch (using conservative 111 Nm floor of 111-180)
    111.0, 111.0, 111.0,
    # L arm: sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw (25 Nm floor)
    50.0, 50.0, 35.0, 35.0, 25.0, 25.0, 25.0,
    # R arm: sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw
    50.0, 50.0, 35.0, 35.0, 25.0, 25.0, 25.0,
], dtype=float)
TAU_CAP = 0.148 * TAU_FULL

Q_INIT = np.array([
    -0.25, 0.0, 0.0, 0.50, -0.25, 0.0,
    -0.25, 0.0, 0.0, 0.50, -0.25, 0.0,
    0.0, 0.0, 0.0,
    0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
    0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
], dtype=float)

# Nearly straight legs drastically reduce static knee gravity torque well under 37.2 Nm;
# relaxed arms down near sides reduce shoulder/elbow gravity torque under 3.7 Nm.
Q_STAND = np.array([
    -0.04, 0.0, 0.0, 0.08, -0.04, 0.0,
    -0.04, 0.0, 0.0, 0.08, -0.04, 0.0,
    0.0, 0.0, 0.0,
    0.05, 0.12, 0.0, 0.25, 0.0, 0.0, 0.0,
    0.05, -0.12, 0.0, 0.25, 0.0, 0.0, 0.0,
], dtype=float)

KP_GAIN = np.array([
    180.0, 180.0, 140.0, 220.0, 60.0, 50.0,
    180.0, 180.0, 140.0, 220.0, 60.0, 50.0,
    120.0, 140.0, 140.0,
    25.0, 25.0, 20.0, 20.0, 12.0, 10.0, 10.0,
    25.0, 25.0, 20.0, 20.0, 12.0, 10.0, 10.0,
], dtype=float)

KD_GAIN = np.array([
    10.0, 10.0, 6.0, 12.0, 5.0, 4.0,
    10.0, 10.0, 6.0, 12.0, 5.0, 4.0,
    6.0, 8.0, 8.0,
    2.5, 2.5, 1.5, 1.5, 0.8, 0.6, 0.6,
    2.5, 2.5, 1.5, 1.5, 0.8, 0.6, 0.6,
], dtype=float)

_STATE = {"com_ref": None, "yaw_ref": None}


def _get(s, key):
    return np.asarray(s[key] if isinstance(s, dict) else getattr(s, key), dtype=float)


def _quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def control(t, s):
    q = _get(s, "q")
    dq = _get(s, "dq")
    quat = _get(s, "quat")
    gyro = _get(s, "gyro")
    com = _get(s, "com")
    com_vel = _get(s, "com_vel")

    roll, pitch, yaw = _quat_to_rpy(quat)

    if t <= 1e-6 or _STATE["com_ref"] is None:
        _STATE["com_ref"] = com[:2].copy()
        _STATE["yaw_ref"] = yaw

    # Smooth cosine ramp from initial crouch to upright low-torque stance over 1.6 s
    T_stand = 1.6
    u = np.clip(t / T_stand, 0.0, 1.0)
    alpha = 0.5 * (1.0 - np.cos(np.pi * u))
    dalpha = (0.5 * np.pi / T_stand) * np.sin(np.pi * u) if t < T_stand else 0.0

    q_ref = (1.0 - alpha) * Q_INIT + alpha * Q_STAND
    dq_ref = dalpha * (Q_STAND - Q_INIT)

    # Rotate world horizontal COM error & velocity into pelvis heading frame
    cy, sy = np.cos(yaw), np.sin(yaw)
    dx_w = com[0] - _STATE["com_ref"][0]
    dy_w = com[1] - _STATE["com_ref"][1]
    vx_w, vy_w = com_vel[0], com_vel[1]

    ex = cy * dx_w + sy * dy_w
    ey = -sy * dx_w + cy * dy_w
    vx = cy * vx_w + sy * vy_w
    vy = -sy * vx_w + cy * vy_w

    # Feedforward gravity compensation for bent knees/hips (fades out as legs straighten)
    # At knee=0.5 (thigh/shank ~0.25 rad from vertical, L~0.44 m), knee gravity ~36 Nm/leg
    half_mg_L = 0.5 * 67.6 * 9.81 * 0.44
    tau_grav = np.zeros(29, dtype=float)
    for base in (0, 6):
        thigh_ang = pitch + q[base + 0]
        shank_ang = thigh_ang + q[base + 3]
        # Positive knee torque extends knee (reduces q_knee toward 0)
        tau_grav[base + 3] = -half_mg_L * np.sin(0.5 * (shank_ang - thigh_ang))
        # Hip pitch posture support against pelvis pitch
        tau_grav[base + 0] = -80.0 * pitch - 14.0 * gyro[1]

    # Balance torques: ankle strategy (capped near 15 Nm) + hip/COM assistance
    # Positive ankle_pitch torque pushes toes down -> pushes COM backward (-x)
    tau_ank_p = np.clip(110.0 * ex + 38.0 * vx + 22.0 * pitch + 5.0 * gyro[1], -13.5, 13.5)
    tau_ank_r = np.clip(-95.0 * ey - 32.0 * vy + 20.0 * roll + 4.5 * gyro[0], -13.5, 13.5)

    tau_hip_p_bal = -45.0 * ex - 18.0 * vx
    tau_hip_r_bal = -55.0 * roll - 10.0 * gyro[0] + 30.0 * ey + 10.0 * vy

    tau_bal = np.zeros(29, dtype=float)
    for base in (0, 6):
        tau_bal[base + 0] = tau_hip_p_bal
        tau_bal[base + 1] = tau_hip_r_bal
        tau_bal[base + 4] = tau_ank_p
        tau_bal[base + 5] = tau_ank_r

    # Waist keeps upper torso upright over pelvis
    yaw_err = np.arctan2(np.sin(yaw - _STATE["yaw_ref"]), np.cos(yaw - _STATE["yaw_ref"]))
    tau_bal[12] = -15.0 * yaw_err - 3.0 * gyro[2]
    tau_bal[13] = -25.0 * roll - 4.0 * gyro[0]
    tau_bal[14] = -30.0 * pitch - 5.0 * gyro[1]

    # Compute total desired torque and explicitly clip below 15% limits;
    # setting kp=0, kd=0 ensures MuJoCo's motor law tau = tau_ff never exceeds 15%.
    tau_pd = KP_GAIN * (q_ref - q) + KD_GAIN * (dq_ref - dq)
    tau_cmd = np.clip(tau_pd + tau_grav + tau_bal, -TAU_CAP, TAU_CAP)

    zeros = np.zeros(29, dtype=float)
    return {
        "q_des": q_ref,
        "kp": zeros,
        "kd": zeros,
        "tau_ff": tau_cmd,
    }
