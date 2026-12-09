import numpy as np

# NumPy only; no simulator, model loading, or runtime downloads.
# Assumes the supplied joint order and body-to-world wxyz quaternion.
# Gains are engineering estimates, not experimentally validated.

_Q0 = np.array(
    [-.25, 0, 0, .50, -.25, 0] * 2
    + [0, 0, 0]
    + [.35, .18, 0, .87, 0, 0, 0]
    + [.35, -.18, 0, .87, 0, 0, 0], dtype=float
)
_KP = np.array(
    [450, 450, 250, 650, 100, 100] * 2
    + [220, 280, 280]
    + [60, 60, 40, 50, 30, 20, 20] * 2, dtype=float
)
_KD = np.array(
    [18, 18, 12, 24, 8, 8] * 2
    + [8, 12, 12]
    + [3, 3, 2, 3, 1.5, 1, 1] * 2, dtype=float
)
# Conservative limits where the question gives only a range.
_LIMIT = np.array(
    [220, 248, 248, 248, 100, 100] * 2
    + [111] * 3 + [25] * 14, dtype=float
)
_KI = np.array(
    [12, 12, 8, 15, 0, 0] * 2
    + [20, 20, 20] + [8] * 14, dtype=float
)

# Rounded H2X leg geometry, masses, and link-local centers of mass.
_OFF = np.array([
    [0, .133122, -.1183],
    [0, 0, -.051504],
    [.014259, 0, -.077690],
    [-.014259, 0, -.257390],
    [0, 0, -.457800],
    [0, 0, -.017500],
])
_MASS = np.array([2.62191, .716156, 3.27598,
                  5.80499, .053456, .923957])
_LCOM = np.array([
    [.006105, -.002966, -.046235],
    [.001974, 0, -.027129],
    [-.002423, .002356, -.079819],
    [.003561, -.002031, -.113192],
    [-.010697, 0, -.012178],
    [.031865, 0, -.024865],
])
_AXES = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1],
                  [0, 1, 0], [0, 1, 0], [1, 0, 0]],
                 dtype=float)


def _rotation(axis, angle):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _quaternion_rotation(quat):
    quat = np.asarray(quat, dtype=float)
    w, x, y, z = quat / max(np.linalg.norm(quat), 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def _leg_support(q, pelvis_R, side, force_z, cop_shift):
    """Approximate inverse statics: gravity - J_contact.T @ force."""
    R = pelvis_R.copy()
    p = np.zeros(3)
    origins = np.zeros((6, 3))
    axes = np.zeros((6, 3))
    gravity = np.zeros(6)

    for j in range(6):
        offset = _OFF[j].copy()
        offset[1] *= side
        p = p + R @ offset
        origins[j] = p
        axes[j] = R @ _AXES[j]
        R = R @ _rotation(_AXES[j], q[j])

        local_com = _LCOM[j].copy()
        local_com[1] *= side
        link_com = p + R @ local_com
        dz_dq = np.cross(
            axes[:j + 1], link_com - origins[:j + 1]
        )[:, 2]
        gravity[:j + 1] += _MASS[j] * 9.81 * dz_dq

    foot_center = p + R @ np.array([.0375, 0, -.0435])
    cop = foot_center + np.array([cop_shift[0], cop_shift[1], 0])
    contact_dz_dq = np.cross(axes, cop - origins)[:, 2]
    return gravity - force_z * contact_dz_dq


def control(t, s):
    """Return 29-element arrays for the specified motor interface."""
    def read(name):
        return np.asarray(
            s[name] if isinstance(s, dict) else getattr(s, name),
            dtype=float
        )

    q, dq = read("q"), read("dq")
    com, velocity = read("com"), read("com_vel")
    world_R = _quaternion_rotation(read("quat"))

    mem = getattr(control, "_mem", None)
    if mem is None or float(t) <= mem["last_t"]:
        yaw = np.arctan2(world_R[1, 0], world_R[0, 0])
        heading = _rotation(np.array([0., 0., 1.]), yaw)
        mem = {
            "last_t": float(t) - .005,
            "heading": heading,
            "com0": com.copy(),
            "vel": heading.T @ velocity,
            "omega": heading.T @ world_R @ read("gyro"),
            "com_i": np.zeros(2),
            "joint_i": np.zeros(29),
        }
        control._mem = mem

    dt = float(np.clip(float(t) - mem["last_t"], .001, .02))
    mem["last_t"] = float(t)
    H = mem["heading"]
    R = H.T @ world_R
    error = H.T @ (com - mem["com0"])

    # All balance quantities use the same fixed, initial-heading frame.
    alpha = dt / (.020 + dt)
    mem["vel"] += alpha * (H.T @ velocity - mem["vel"])
    mem["omega"] += alpha * (
        H.T @ world_R @ read("gyro") - mem["omega"]
    )
    v, omega = mem["vel"], mem["omega"]

    # Shift pressure toward a developing fall to brake COM motion.
    # Limits deliberately retain margin inside each nominal foot.
    raw_shift = 2.3 * error[:2] + .65 * v[:2] + .6 * mem["com_i"]
    cop_bound = np.array([.075, .025])
    cop_shift = np.clip(raw_shift, -cop_bound, cop_bound)

    # Conditional integration: no accumulation into a saturated command.
    can_integrate = (
        (np.abs(raw_shift) < cop_bound)
        | (raw_shift * error[:2] < 0)
    )
    mem["com_i"] = np.clip(
        mem["com_i"] + dt * error[:2] * can_integrate, -.03, .03
    )

    # Modest vertical support correction; retain the original crouch.
    weight = 67.6 * 9.81
    total_fz = np.clip(
        weight + 67.6 * (-25.0 * error[2] - 7.0 * v[2]),
        .75 * weight, 1.25 * weight
    )

    ff = np.zeros(29)
    ff[:6] = _leg_support(q[:6], R, +1, total_fz / 2, cop_shift)
    ff[6:12] = _leg_support(q[6:12], R, -1,
                            total_fz / 2, cop_shift)

    # Positive hip torque reacts against forward/right-axis pelvis tilt.
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
    hip_pitch = np.clip(45 * pitch + 8 * omega[1], -18, 18)
    hip_roll = np.clip(45 * roll + 8 * omega[0], -18, 18)
    ff[[0, 6]] += hip_pitch
    ff[[1, 7]] += hip_roll

    # Bounded integral torque removes residual posture/gravity errors.
    # Ankle integration is disabled; COM feedback owns its steady bias.
    old_i = mem["joint_i"].copy()
    candidate_i = np.clip(old_i + dt * _KI * (_Q0 - q), -12, 12)
    pd = _KP * (_Q0 - q) - _KD * dq
    candidate_tau = pd + ff + candidate_i
    pushes_saturation = (
        (np.abs(candidate_tau) > _LIMIT)
        & (candidate_tau * (candidate_i - old_i) > 0)
    )
    mem["joint_i"] = np.where(pushes_saturation, old_i, candidate_i)

    # Clip the complete motor command, including PD and feedforward.
    torque = np.clip(pd + ff + mem["joint_i"], -_LIMIT, _LIMIT)
    return {
        "q_des": _Q0.copy(),
        "kp": _KP.copy(),
        "kd": _KD.copy(),
        "tau_ff": torque - pd,
    }
