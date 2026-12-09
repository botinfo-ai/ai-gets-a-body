import numpy as np

# NumPy only; no simulator, training, or external state required.
# Geometry and passive joint damping:
# https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml
# Accessed 2026-12-06. Performance has NOT been tested.
#
# Motor order: FL, FR, RL, RR; each (hip, thigh, calf).
# This controller uses direct torque through tau_ff, with kp = kd = 0.

_HIPS = np.array([
    [ .1934,  .0465, 0.0],
    [ .1934, -.0465, 0.0],
    [-.1934,  .0465, 0.0],
    [-.1934, -.0465, 0.0],
])
_SIDE = np.array([1.0, -1.0, 1.0, -1.0])
_LO = np.array([[-1.047, -1.571, -2.723]] * 2
               + [[-1.047, -.524, -2.723]] * 2)
_HI = np.array([[1.047, 3.491, -.838]] * 2
               + [[1.047, 4.538, -.838]] * 2)
_LIMIT = np.array([23.7, 23.7, 45.43])


def _read(s, name):
    return np.asarray(s[name] if isinstance(s, dict)
                      else getattr(s, name), dtype=float)


def _rotation(quat):
    w, x, y, z = quat / max(np.linalg.norm(quat), 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u*u*(3.0 - 2.0*u)


def _leg(q, side):
    """Foot center relative to hip, and its analytic body-frame Jacobian."""
    h, a, k = q
    sh, ch = np.sin(h), np.cos(h)
    sa, ca = np.sin(a), np.cos(a)
    sb, cb = np.sin(a + k), np.cos(a + k)

    # Calf foot-center offset is (-0.002, 0, -0.213).
    x = -.213*sa - .213*sb - .002*cb
    z = -.213*ca - .213*cb + .002*sb
    lateral = side*.0955

    foot = np.array([x, ch*lateral - sh*z, sh*lateral + ch*z])
    dx_a = z
    dz_a = -x
    dx_k = -.213*cb + .002*sb
    dz_k = .213*sb + .002*cb

    J = np.array([
        [0.0,       dx_a,      dx_k],
        [-foot[2], -sh*dz_a,  -sh*dz_k],
        [foot[1],   ch*dz_a,   ch*dz_k],
    ])
    return foot, J


def _ground_forces(feet, com, active, weights, force, moment):
    """Small regularized wrench fit, projected onto unilateral friction cones."""
    ids = np.flatnonzero(active)
    result = np.zeros((4, 3))
    if len(ids) == 0:
        return result

    A = np.zeros((6, 3*len(ids)))
    for j, i in enumerate(ids):
        A[:3, 3*j:3*j+3] = np.eye(3)
        A[3:, 3*j:3*j+3] = 4.0*_skew(feet[i] - com)

    b = np.concatenate((force, 4.0*moment))
    regularizer = np.repeat(.025 / np.maximum(weights[ids], .025), 3)
    H = A.T @ A + np.diag(regularizer)
    rhs = A.T @ b
    f = np.linalg.solve(H, rhs)

    # Frobenius bound gives a safe projected-gradient step size.
    step = 1.0 / (np.sum(A*A) + np.max(regularizer))
    caps = 170.0*weights[ids]

    def project(values):
        values = values.reshape(-1, 3).copy()
        values[:, 2] = np.clip(values[:, 2], 0.0, caps)
        horizontal = np.linalg.norm(values[:, :2], axis=1)
        scale = np.minimum(
            1.0, .60*values[:, 2] / np.maximum(horizontal, 1e-9)
        )
        values[:, :2] *= scale[:, None]
        return values.ravel()

    f = project(f)
    for _ in range(18):
        f = project(f + step*(rhs - H @ f))
    result[ids] = f.reshape(-1, 3)
    return result


def control(t, s):
    t = float(t)
    q = _read(s, "q").reshape(4, 3)
    dq = _read(s, "dq").reshape(4, 3)
    pos = _read(s, "pos")
    vel = _read(s, "vel")
    omega = _read(s, "gyro")
    R = _rotation(_read(s, "quat"))

    feet = np.zeros((4, 3))
    foot_vel = np.zeros((4, 3))
    jac = np.zeros((4, 3, 3))
    for i in range(4):
        p, jac[i] = _leg(q[i], _SIDE[i])
        p += _HIPS[i]
        feet[i] = pos + R @ p
        foot_vel[i] = vel + R @ (np.cross(omega, p) + jac[i] @ dq[i])

    memory = getattr(control, "_memory", None)
    if memory is None or t <= memory["last_t"]:
        memory = {
            "last_t": t,
            "y0": float(pos[1]),
            "swing": np.zeros(4, dtype=bool),
            "start": feet.copy(),
            "end": feet.copy(),
            "anchor": feet.copy(),
        }
        memory["anchor"][:, 2] = .022
        control._memory = memory
    memory["last_t"] = t

    period, duty, start_time = .40, .60, .25
    stance_time = period*duty
    swing_time = period*(1.0 - duty)

    ramp = np.clip((t - start_time)/1.10, 0.0, 1.0)
    desired_speed = 1.30*_smooth(ramp)
    acceleration_ff = 1.30*6.0*ramp*(1.0-ramp)/1.10

    # Reduce speed if balance deteriorates, without terminating the gait.
    tilt = np.arccos(np.clip(R[2, 2], -1.0, 1.0))
    balance_scale = np.clip((.65 - tilt)/.35, 0.0, 1.0)
    desired_speed *= balance_scale
    acceleration_ff *= balance_scale

    v_command = np.array([
        desired_speed,
        np.clip(-1.5*(pos[1] - memory["y0"]), -.25, .25),
        0.0,
    ])

    if t < start_time:
        phase = np.zeros(4)
        swing = np.zeros(4, dtype=bool)
        weights = np.ones(4)
    else:
        phase = ((t - start_time)/period
                 + np.array([0.0, .5, .5, 0.0])) % 1.0
        swing = phase >= duty
        weights = np.clip(np.minimum(
            phase*period/.025,
            (duty-phase)*period/.025
        ), .025, 1.0)
        # The first diagonal was already supporting the initial stand.
        if t - start_time < .025:
            weights[[0, 3]] = 1.0

    targets = memory["anchor"].copy()
    target_vel = np.zeros((4, 3))

    for i in range(4):
        if swing[i] and not memory["swing"][i]:
            memory["start"][i] = feet[i]

            # Predict touchdown, then apply Raibert velocity-error placement.
            predicted_base = pos[:2] + swing_time*vel[:2]
            offset = (.5*stance_time*vel[:2]
                      + .065*(vel[:2] - v_command[:2]))
            offset = np.clip(offset, [-.18, -.055], [.18, .055])
            nominal = np.array([
                _HIPS[i, 0] + .012,
                _SIDE[i]*.150,
            ])
            memory["end"][i, :2] = predicted_base + nominal + offset
            memory["end"][i, 2] = .022

        if not swing[i] and memory["swing"][i]:
            memory["anchor"][i] = feet[i]
            memory["anchor"][i, 2] = .022

        if swing[i]:
            u = np.clip((phase[i] - duty)/(1.0-duty), 0.0, 1.0)
            blend = _smooth(u)
            blend_dot = 6.0*u*(1.0-u)/swing_time
            delta = memory["end"][i] - memory["start"][i]
            targets[i] = memory["start"][i] + blend*delta
            target_vel[i] = blend_dot*delta

            clearance = .060
            targets[i, 2] += clearance*np.sin(np.pi*u)**2
            target_vel[i, 2] += (
                clearance*np.pi*np.sin(2.0*np.pi*u)/swing_time
            )
        else:
            targets[i] = memory["anchor"][i]

    memory["swing"] = swing.copy()

    height = .285 + .015*_smooth(t/.40)
    acceleration = np.array([
        acceleration_ff + 3.5*(v_command[0] - vel[0]),
        5.0*(v_command[1] - vel[1]),
        85.0*(height - pos[2]) - 15.0*vel[2],
    ])
    acceleration = np.clip(acceleration, [-4., -3., -5.], [4., 3., 8.])
    force = 15.2*(acceleration + np.array([0.0, 0.0, 9.81]))

    # Orientation target is identity: upright, facing world +x.
    attitude_error = -.5*np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    moment = (np.array([45., 65., 30.])*attitude_error
              - np.array([4., 6., 3.])* (R @ omega))
    moment = np.clip(moment, [-16., -22., -12.], [16., 22., 12.])

    com = pos + R @ np.array([.012, 0.0, -.015])
    grf = _ground_forces(
        feet, com, ~swing, weights, force, moment
    )

    torque = np.zeros((4, 3))
    for i in range(4):
        if swing[i]:
            foot_force = (
                np.array([550., 650., 700.])*(targets[i] - feet[i])
                + np.array([16., 18., 20.])*(target_vel[i] - foot_vel[i])
            )
            foot_force = np.clip(
                foot_force, [-85., -70., -100.], [85., 70., 100.]
            )
        else:
            # Motor force on the foot is opposite the desired ground reaction.
            anchor_force = (
                80.0*(targets[i] - feet[i]) - 4.0*foot_vel[i]
            )
            foot_force = -grf[i] + np.clip(anchor_force, -12., 12.)

        torque[i] = jac[i].T @ (R.T @ foot_force)

    # Compensate the XML's passive damping (2 N m s/rad) and frictionloss.
    torque += 2.0*dq + .20*np.tanh(dq/.15)

    # Soft joint-limit protection before the actuator's final torque clipping.
    inner_lo, inner_hi = _LO + .06, _HI - .06
    torque += 65.0*(np.clip(q, inner_lo, inner_hi) - q)
    outward = ((q < inner_lo) & (dq < 0.0)) | (
        (q > inner_hi) & (dq > 0.0)
    )
    torque -= 2.0*dq*outward
    torque = np.clip(torque, -_LIMIT, _LIMIT)

    return {
        "q_des": np.clip(q, _LO, _HI).ravel(),
        "kp": np.zeros(12),
        "kd": np.zeros(12),
        "tau_ff": torque.ravel(),
    }
