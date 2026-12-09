import numpy as np

# Untested, stateful controller; no simulator/model access required.
# Assumes positive pitch about +y and positive roll about +x.
# Geometry-dependent values below are tuning assumptions, not H2X specs.

def control(t, s):
    def read(name):
        return np.asarray(
            s[name] if isinstance(s, dict) else getattr(s, name),
            dtype=float
        )

    q, dq = read("q"), read("dq")
    com, vel = read("com"), read("com_vel")
    quat, gyro = read("quat"), read("gyro")

    w, x, y, z = quat / max(np.linalg.norm(quat), 1e-12)
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]
    ])

    q0 = np.zeros(29)
    q0[:6] = q0[6:12] = [-0.25, 0, 0, 0.50, -0.25, 0]
    q0[15:22] = [0.35, 0.18, 0, 0.87, 0, 0, 0]
    q0[22:29] = [0.35, -0.18, 0, 0.87, 0, 0, 0]

    # More support and damping than the supplied falling baseline.
    kp = np.array(
        [320, 300, 180, 500, 70, 60] * 2
        + [180, 220, 220]
        + [55, 55, 40, 55, 30, 20, 20] * 2,
        dtype=float
    )
    kd = np.array(
        [10, 10, 6, 14, 4, 3] * 2
        + [5, 7, 7]
        + [3, 3, 2, 3, 1.5, 1, 1] * 2,
        dtype=float
    )

    # Use the lowest supplied limits where individual ratings are unknown.
    motor_limit = np.array(
        [220, 248, 248, 248, 100, 100] * 2
        + [111] * 3 + [25] * 14,
        dtype=float
    )
    torque_limit = motor_limit.copy()

    # Contact, rather than motor strength, limits useful ankle torque.
    # These conservative caps assume ordinary humanoid-sized soles.
    torque_limit[[4, 10]] = 30.0
    torque_limit[[5, 11]] = 15.0

    st = getattr(control, "_state", None)
    if st is None or float(t) < st["last_t"] or float(t) == 0.0:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, sn = np.cos(yaw), np.sin(yaw)
        # World vectors -> fixed initial-heading frame.
        H = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]])
        st = {
            "last_t": float(t),
            "H": H,
            "com0": com.copy(),
            "v": H @ vel,
            "omega": H @ (R @ gyro),
            "joint_i": np.zeros(29),
            "com_i": np.zeros(2),
        }
        control._state = st
        dt = 0.005
    else:
        dt = float(np.clip(float(t) - st["last_t"], 0.0, 0.02))
    st["last_t"] = float(t)

    H = st["H"]
    alpha = 1.0 - np.exp(-dt / 0.025)
    st["v"] += alpha * (H @ vel - st["v"])
    st["omega"] += alpha * (H @ (R @ gyro) - st["omega"])

    # Tilt and angular velocity expressed in the same fixed frame.
    up = H @ R[:, 2]
    roll = np.arctan2(-up[1], up[2])
    pitch = np.arctan2(up[0], up[2])
    omega = st["omega"]

    q_des = q0.copy()
    # Positive hip torque reacts against the pelvis to reduce positive tilt.
    hip_pitch_correction = np.clip(
        0.65 * pitch + 0.10 * omega[1], -0.16, 0.16
    )
    hip_roll_correction = np.clip(
        0.55 * roll + 0.09 * omega[0], -0.12, 0.12
    )
    q_des[[0, 6]] += hip_pitch_correction
    q_des[[1, 7]] += hip_roll_correction

    # Approximate crouch support: equal loading and a 0.40 m lever.
    # Negative knee torque extends the knees in the supplied convention.
    support = np.zeros(29)
    support[[3, 9]] = (
        -0.5 * 67.6 * 9.81 * 0.40
        * np.sin(0.5 * np.clip(q[[3, 9]], 0.0, 1.2))
    )

    e = (H @ (com - st["com0"]))[:2]
    v = st["v"][:2]
    h = float(np.clip(com[2], 0.65, 1.15))

    # Linear inverted-pendulum feedback:
    # p = e - h/g * a_des, a_des = -9e - 6v - 3 integral(e).
    # Positive forward error needs positive ankle-pitch torque.
    # Positive leftward error needs negative ankle-roll torque.
    active = (
        abs(roll) < 0.30 and abs(pitch) < 0.30
        and com[2] > 0.72 * st["com0"][2]
    )
    candidate_i = np.clip(
        st["com_i"] + (dt * e if active else 0.0), -0.25, 0.25
    )

    def balance_torque(integral):
        cop_shift = e + h / 9.81 * (9.0 * e + 6.0 * v + 3.0 * integral)
        return 0.5 * 67.6 * 9.81 * np.array(
            [cop_shift[0], -cop_shift[1]]
        )

    pd = kp * (q_des - q) - kd * dq
    trial_balance = balance_torque(candidate_i)

    # Stop COM integration when it would increase ankle saturation.
    for axis, joints, sign in (
        (0, [4, 10], 1.0),
        (1, [5, 11], -1.0),
    ):
        trial = pd[joints] + trial_balance[axis]
        excess = trial - np.clip(
            trial, -torque_limit[joints], torque_limit[joints]
        )
        if np.any(excess * (sign * e[axis]) > 0):
            candidate_i[axis] = st["com_i"][axis]
    st["com_i"] = candidate_i

    balance = balance_torque(st["com_i"])
    support[[4, 10]] += balance[0]
    support[[5, 11]] += balance[1]

    # Slow, bounded correction for imperfect gravity support.
    # Ankle integrators are disabled: COM feedback owns their bias.
    ki = np.array(
        [35, 25, 10, 65, 0, 0] * 2
        + [10, 20, 20] + [8, 8, 4, 8, 2, 1, 1] * 2,
        dtype=float
    )
    i_limit = np.array(
        [25, 20, 10, 45, 0, 0] * 2
        + [15, 20, 20] + [8] * 14,
        dtype=float
    )
    error = q_des - q
    candidate = np.clip(
        st["joint_i"] + (dt * ki * error if active else 0.0),
        -i_limit, i_limit
    )
    trial = pd + support + candidate
    excess = trial - np.clip(trial, -torque_limit, torque_limit)
    winding_up = excess * error > 0
    candidate[winding_up] = st["joint_i"][winding_up]
    st["joint_i"] = candidate

    total = np.clip(
        pd + support + st["joint_i"], -torque_limit, torque_limit
    )

    # Preserve the requested PD interface while limiting TOTAL torque,
    # including PD; clipping feedforward alone would not do this.
    return {
        "q_des": q_des,
        "kp": kp,
        "kd": kd,
        "tau_ff": total - pd,
    }
