import numpy as np

# Conservative overlapping trot, Cartesian swing control, constrained
# stance-force allocation, and latched braking followed by position hold.
# No simulator, training, contact sensors, or dependencies beyond NumPy.
#
# Model-specific constants: Menagerie unitree_go2/go2.xml,
# accessed 2026-12-06. Assumes its passive joint damping/friction remain.
# The stop deadline is a design objective, NOT a verified guarantee.

_MASS = 15.2
_PERIOD = 0.50
_DUTY = 0.68
_SWING = _PERIOD * (1.0 - _DUTY)
_STANCE = _PERIOD * _DUTY
_VMAX = 0.40
_RADIUS = 0.022
_SIDE = np.array([1., -1., 1., -1.])
_OFFSET = np.array([0., 0.5, 0.5, 0.])
_HIPS = np.array([
    [ .1934,  .0465, 0.],
    [ .1934, -.0465, 0.],
    [-.1934,  .0465, 0.],
    [-.1934, -.0465, 0.]
])
_NOMINAL = _HIPS.copy()
_NOMINAL[:, 1] = _SIDE * 0.155

_LO = np.array([
    [-1.047, -1.571, -2.723],
    [-1.047, -1.571, -2.723],
    [-1.047, -0.524, -2.723],
    [-1.047, -0.524, -2.723]
])
_HI = np.array([
    [1.047, 3.491, -.838],
    [1.047, 3.491, -.838],
    [1.047, 4.538, -.838],
    [1.047, 4.538, -.838]
])
_LIMIT = np.array([23.7, 23.7, 45.43])


def _read(s, name):
    return s[name] if isinstance(s, dict) else getattr(s, name)


def _smooth(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3. - 2. * u)


def _rotation(quat):
    w, x, y, z = quat / max(np.linalg.norm(quat), 1e-12)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]
    ])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _leg(q, side, front, gravity_body):
    """Foot center, translational Jacobian, and leg gravity compensation."""
    h, a, b = q
    c, sn = np.cos(h), np.sin(h)
    rx = np.array([[1., 0., 0.], [0., c, -sn], [0., sn, c]])
    ra = rx @ _ry(a)
    rab = rx @ _ry(a + b)
    ex = np.array([1., 0., 0.])
    ey = rx[:, 1]

    thigh_origin = rx @ np.array([0., side * .0955, 0.])
    knee_origin = thigh_origin + ra @ np.array([0., 0., -.213])
    foot = knee_origin + rab @ np.array([-.002, 0., -.213])

    J = np.column_stack((
        np.cross(ex, foot),
        np.cross(ey, foot - thigh_origin),
        np.cross(ey, foot - knee_origin)
    ))

    ch = rx @ np.array([
        -.0054 if front else .0054, side * .00194, -.000105
    ])
    ct = thigh_origin + ra @ np.array([
        -.00374, -side * .0223, -.0327
    ])
    cc = knee_origin + rab @ np.array([
        .00629595, -side * .000622121, -.141417
    ])

    # Compensation is minus the generalized force of gravity.
    tg = np.zeros(3)
    for mass, point, joints in (
        (.678, ch, 1), (1.152, ct, 2), (.241352, cc, 3)
    ):
        force = mass * gravity_body
        tg[0] -= np.dot(np.cross(ex, point), force)
        if joints >= 2:
            tg[1] -= np.dot(np.cross(ey, point - thigh_origin), force)
        if joints >= 3:
            tg[2] -= np.dot(np.cross(ey, point - knee_origin), force)
    return foot, J, tg


def _allocate(feet, pos, stance, capacity, force, moment):
    """Small regularized force solve with unilateral/friction constraints."""
    ids = np.flatnonzero(stance & (capacity > 1e-4))
    result = np.zeros((4, 3))
    if len(ids) == 0:
        return result

    # Scale moments into comparable units before least squares.
    A = np.concatenate([
        np.vstack((np.eye(3), _skew(feet[i] - pos) / .25))
        for i in ids
    ], axis=1)
    b = np.concatenate((force, moment / .25))
    ceiling = 155. * capacity[ids]
    ridge = .025

    def project(x):
        f = x.reshape(-1, 3).copy()
        f[:, 2] = np.clip(f[:, 2], 0., ceiling)
        tangential = np.linalg.norm(f[:, :2], axis=1)
        scale = np.minimum(1., .55 * f[:, 2] /
                           np.maximum(tangential, 1e-9))
        f[:, :2] *= scale[:, None]
        return f.ravel()

    x = project(A.T @ np.linalg.solve(
        A @ A.T + ridge * np.eye(6), b
    ))
    step = .9 / (np.linalg.norm(A, 2)**2 + ridge)
    for _ in range(28):
        x = project(x - step * (A.T @ (A @ x - b) + ridge * x))
    result[ids] = x.reshape(-1, 3)
    return result


def _swing_path(start, end, u, duration):
    # Zero endpoint velocity and acceleration, including vertical clearance.
    u = float(np.clip(u, 0., 1.))
    blend = 10*u**3 - 15*u**4 + 6*u**5
    rate = (30*u**2 - 60*u**3 + 30*u**4) / duration
    bump = 64*u**3*(1-u)**3
    bump_rate = 192*u**2*(1-u)**2*(1-2*u) / duration
    target = start + blend * (end - start)
    velocity = rate * (end - start)
    target[2] += .040 * bump
    velocity[2] += .040 * bump_rate
    return target, velocity


def control(t, s):
    q = np.asarray(_read(s, "q"), dtype=float).reshape(4, 3)
    dq = np.asarray(_read(s, "dq"), dtype=float).reshape(4, 3)
    pos = np.asarray(_read(s, "pos"), dtype=float)
    vel = np.asarray(_read(s, "vel"), dtype=float)
    R = _rotation(np.asarray(_read(s, "quat"), dtype=float))
    omega = R @ np.asarray(_read(s, "gyro"), dtype=float)
    gravity_body = R.T @ np.array([0., 0., -9.81])

    feet = np.empty((4, 3))
    foot_vel = np.empty((4, 3))
    jac = np.empty((4, 3, 3))
    gravity_tau = np.empty((4, 3))

    for i in range(4):
        foot, J, tg = _leg(q[i], _SIDE[i], i < 2, gravity_body)
        relative_world = R @ (_HIPS[i] + foot)
        feet[i] = pos + relative_world
        jac[i] = R @ J
        foot_vel[i] = (
            vel + np.cross(omega, relative_world) + jac[i] @ dq[i]
        )
        gravity_tau[i] = tg

    state = getattr(control, "_state", None)
    if state is None or t < state["last_t"] or t == 0.:
        anchors = feet.copy()
        anchors[:, 2] = _RADIUS
        state = {
            "last_t": float(t),
            "origin": pos.copy(),
            "anchors": anchors,
            "swinging": np.zeros(4, dtype=bool),
            "cycle": np.full(4, -100000, dtype=int),
            "lift_t": np.zeros(4),
            "land_t": np.full(4, t - .1),
            "start": feet.copy(),
            "end": anchors.copy(),
            "stopped": False,
            "hold": pos[:2].copy()
        }
        control._state = state
    state["last_t"] = float(t)

    # Owner stop is irrevocable. A large disturbance also abandons locomotion.
    if (bool(_read(s, "stop")) or R[2, 2] < np.cos(.50)
            or pos[2] < .19) and not state["stopped"]:
        state["stopped"] = True
        state["hold"] = pos[:2] + .08 * vel[:2]

    stopped = state["stopped"]
    vcmd = np.array([
        0. if stopped else _VMAX * _smooth((t - .30) / .90),
        0.
    ])

    # Finish existing swings even after stop; never start another one.
    for i in range(4):
        if (state["swinging"][i]
                and t - state["lift_t"][i] >= _SWING):
            state["swinging"][i] = False
            state["anchors"][i] = state["end"][i].copy()
            state["land_t"][i] = float(t)

    if not stopped and t >= .50:
        for i in range(4):
            phase_total = (t - .50) / _PERIOD + _OFFSET[i]
            cycle = int(np.floor(phase_total))
            phase = phase_total - cycle
            if (phase >= _DUTY and cycle != state["cycle"][i]
                    and not state["swinging"][i]):
                state["cycle"][i] = cycle
                state["swinging"][i] = True
                state["lift_t"][i] = float(t)
                state["start"][i] = feet[i].copy()

                # World-aligned placement: anticipate trunk translation,
                # then place ahead for the upcoming stance.
                correction = (
                    _SWING * vel[:2]
                    + .5 * _STANCE * vcmd
                    + .08 * (vel[:2] - vcmd)
                )
                correction = np.clip(correction, [-.16, -.045],
                                     [.19, .045])
                end = pos + _NOMINAL[i]
                end[:2] += correction
                end[1] += np.clip(
                    .20 * (state["origin"][1] - pos[1]), -.025, .025
                )
                end[2] = _RADIUS
                state["end"][i] = end

    stance = ~state["swinging"]

    # Body acceleration command: velocity tracking while moving;
    # damped position capture after stop.
    if stopped:
        acc_xy = 16. * (state["hold"] - pos[:2]) - 10. * vel[:2]
    else:
        acc_xy = np.array([
            5. * (vcmd[0] - vel[0]),
            25. * (state["origin"][1] - pos[1]) - 8. * vel[1]
        ])
    acc_xy = np.clip(acc_xy, -3., 3.)

    height = .27 + .015 * _smooth(t / .40)
    acc_z = np.clip(100. * (height - pos[2]) - 18. * vel[2], -6., 6.)
    force = _MASS * np.array([acc_xy[0], acc_xy[1], 9.81 + acc_z])

    # Desired orientation is world-aligned: +x forward, +z up.
    attitude_error = .5 * (
        np.cross(R[:, 0], np.array([1., 0., 0.]))
        + np.cross(R[:, 1], np.array([0., 1., 0.]))
        + np.cross(R[:, 2], np.array([0., 0., 1.]))
    )
    moment = (
        np.array([65., 80., 35.]) * attitude_error
        - np.array([6., 8., 4.]) * omega
    )
    moment = np.clip(moment, [-22., -28., -12.], [22., 28., 12.])

    # Kinematic contact confidence plus a short load-transfer ramp.
    capacity = np.clip((.055 - feet[:, 2]) / .025, 0., 1.)
    capacity *= np.clip((t - state["land_t"]) / .025, .05, 1.)
    ground_force = _allocate(
        feet, pos, stance, capacity, force, moment
    )

    tau = np.empty((4, 3))
    for i in range(4):
        if state["swinging"][i]:
            u = (t - state["lift_t"][i]) / _SWING
            target, target_vel = _swing_path(
                state["start"][i], state["end"][i], u, _SWING
            )
            cart_force = (
                np.array([650., 650., 800.]) * (target - feet[i])
                + np.array([24., 24., 28.]) * (target_vel - foot_vel[i])
            )
            cart_force = np.clip(cart_force, -100., 100.)
        else:
            # Minus J^T F: motors push against the desired ground reaction.
            # Modest foot impedance resists slipping and seats late contacts.
            cart_force = (
                -ground_force[i]
                + np.array([180., 180., 120.])
                  * (state["anchors"][i] - feet[i])
                - np.array([9., 9., 6.]) * foot_vel[i]
            )

        # Cancel the XML's passive damping and approximate friction.
        passive_comp = np.clip(
            2. * dq[i] + .2 * np.tanh(dq[i] / .10), -10., 10.
        )
        tau[i] = (
            jac[i].T @ cart_force + gravity_tau[i] + passive_comp
        )

    # Soft joint-limit guards before the actuator's hard torque limits.
    tau += 70. * np.maximum(_LO + .06 - q, 0.)
    tau -= 70. * np.maximum(q - (_HI - .06), 0.)
    tau = np.clip(tau, -_LIMIT, _LIMIT)

    # Explicit torque mode under the supplied motor law.
    return {
        "q_des": np.clip(q, _LO, _HI).ravel().copy(),
        "kp": np.zeros(12),
        "kd": np.zeros(12),
        "tau_ff": tau.ravel()
    }
