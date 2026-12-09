import numpy as np

# Untested heuristic, not model-based inverse dynamics.
# Robot specifications come from the question; gains and support estimates
# below are design choices, not verified H2X parameters.
#
# Assumptions:
# - quat maps pelvis-frame vectors into world coordinates.
# - Both legs use +Y pitch axes and +X roll axes.
# - Initial COM projection is inside the support polygon.
# Missing foot geometry/contact forces prevent enforcing the true CoP bounds.

def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=float)
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = np.array([w, x, y, z]) / max(n, 1e-12)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]
    ])

def control(t, s):
    def read(name):
        return np.asarray(
            s[name] if isinstance(s, dict) else getattr(s, name),
            dtype=float
        )

    q, dq = read("q"), read("dq")
    com, vel = read("com"), read("com_vel")
    R = _rotation(read("quat"))

    q0 = np.zeros(29)
    q0[:6] = [-0.25, 0.0, 0.0, 0.50, -0.25, 0.0]
    q0[6:12] = q0[:6]
    q0[15:22] = [0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0]
    q0[22:29] = [0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0]

    reset = (
        not hasattr(control, "_state")
        or t <= 0.0
        or t < control._state["time"]
    )
    if reset:
        yaw0 = np.arctan2(R[1, 0], R[0, 0])
        c, sn = np.cos(yaw0), np.sin(yaw0)
        control._state = {
            "time": float(t),
            "origin": com.copy(),
            "heading": np.array([[c, -sn, 0.0],
                                 [sn, c, 0.0],
                                 [0.0, 0.0, 1.0]]),
            "joint_i": np.zeros(29),
            "balance_i": np.zeros(2),
            "velocity": vel.copy(),
            "omega": R @ read("gyro"),
        }

    st = control._state
    dt = 0.005 if reset else np.clip(t - st["time"], 0.0, 0.02)
    st["time"] = float(t)

    # Short filters avoid excessive phase lag in the balance loop.
    alpha = 1.0 - np.exp(-dt / 0.015)
    st["velocity"] += alpha * (vel - st["velocity"])
    st["omega"] += alpha * (R @ read("gyro") - st["omega"])

    H = st["heading"]
    displacement = H.T @ (com - st["origin"])
    velocity = H.T @ st["velocity"]
    omega = H.T @ st["omega"]
    relative_R = H.T @ R
    roll = np.arctan2(relative_R[2, 1], relative_R[2, 2])
    pitch = np.arctan2(
        -relative_R[2, 0],
        np.hypot(relative_R[2, 1], relative_R[2, 2])
    )
    yaw = np.arctan2(relative_R[1, 0], relative_R[0, 0])

    q_des = q0.copy()
    kp = np.array(
        [320, 280, 180, 420, 70, 70] * 2
        + [160, 180, 180]
        + [60, 60, 40, 50, 30, 20, 20] * 2,
        dtype=float
    )
    kd = np.array(
        [14, 12, 8, 18, 6, 6] * 2
        + [8, 9, 9]
        + [3, 3, 2, 3, 2, 1, 1] * 2,
        dtype=float
    )

    # Conservative limits where the prompt gives only a range.
    limits = np.array(
        [220, 248, 248, 248, 100, 100] * 2
        + [111, 111, 111] + [25] * 14,
        dtype=float
    )
    ankles = np.array([4, 5, 10, 11])

    # Bounded integral compensation learns static posture loads.
    ki = np.array(
        [35, 30, 15, 55, 0, 0] * 2
        + [15, 20, 20] + [8] * 14,
        dtype=float
    )
    i_limit = np.array(
        [22, 18, 10, 28, 0, 0] * 2
        + [15, 15, 15] + [8] * 14,
        dtype=float
    )
    error = q_des - q

    ff = np.zeros(29)

    # Initial knee-extension support: approximate, deliberately bounded.
    # Height feedback adds support if the crouch begins collapsing.
    height_error = st["origin"][2] - com[2]
    extra_support = np.clip(
        -120.0 * height_error + 20.0 * velocity[2], -15.0, 15.0
    )
    ff[[3, 9]] = -28.0 + extra_support

    # Hip torques act oppositely on the pelvis.
    # Keep these secondary to joint posture and COM control.
    ff[[0, 6]] += np.clip(65.0*pitch + 9.0*omega[1], -18, 18)
    ff[[1, 7]] += np.clip(55.0*roll + 8.0*omega[0], -16, 16)
    ff[[2, 8]] += np.clip(20.0*yaw + 4.0*omega[2], -8, 8)

    # Linear-inverted-pendulum-inspired ankle feedback.
    # Positive forward COM error -> positive ankle pitch torque.
    # Positive leftward COM error -> negative ankle roll torque.
    mass, gravity = 67.6, 9.81
    height = np.clip(com[2], 0.65, 1.05)
    e = np.clip(displacement[:2], -0.12, 0.12)
    v = np.clip(velocity[:2], -0.7, 0.7)
    signed_error = np.array([e[0], -e[1]])

    acceleration_term = 9.0*e + 6.0*v
    balance = 0.5 * mass * (
        gravity*e + height*acceleration_term
    )
    ankle_ff = np.array([balance[0], -balance[1]]) + st["balance_i"]
    ff[ankles] = np.tile(ankle_ff, 2)

    pd = kp*error - kd*dq
    raw = pd + ff + st["joint_i"]

    # Smaller ankle limits reduce the chance of rolling over a foot edge.
    # These are torque heuristics, not verified contact constraints.
    command_limits = limits.copy()
    command_limits[ankles] = [30.0, 14.0, 30.0, 14.0]
    torque = np.clip(raw, -command_limits, command_limits)

    # Conditional integration: stop winding up into saturation.
    joint_increment = ki * np.clip(error, -0.15, 0.15) * dt
    allow = (np.abs(raw) < command_limits) | (
        joint_increment * raw < 0.0
    )
    st["joint_i"] = np.clip(
        st["joint_i"] + np.where(allow, joint_increment, 0.0),
        -i_limit, i_limit
    )

    balance_increment = 140.0 * signed_error * dt
    for axis, pair in enumerate(((4, 10), (5, 11))):
        blocked = any(
            abs(raw[j]) >= command_limits[j]
            and balance_increment[axis] * raw[j] > 0.0
            for j in pair
        )
        if not blocked:
            st["balance_i"][axis] = np.clip(
                st["balance_i"][axis] + balance_increment[axis],
                -8.0, 8.0
            )

    # Exactly reproduce the bounded total torque under the supplied
    # motor equation; do not accidentally add PD a second time.
    return {
        "q_des": q_des,
        "kp": kp,
        "kd": kd,
        "tau_ff": torque - pd,
    }
