import numpy as np

# Stateful controller; call control(t, s) once per simulation step.
# s may be a dict or an object with the specified attributes.
#
# Strategy: overlapping diagonal trot, Cartesian stance-force control,
# Raibert-style foot placement, and latched position braking on stop.
# An airborne foot gets a shortened landing trajectory when stop arrives.
#
# Geometry, link masses/COMs, foot radius, and passive joint damping:
# https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml
# Checked 2026-12-06. Assumes the model retains its 2 N*m*s/rad damping.
# No simulation validation; timing below is commanded, not a guarantee.

_SIDE = np.array([1., -1., 1., -1.])
_HIP = np.array([
    [ .1934,  .0465, 0.],
    [ .1934, -.0465, 0.],
    [-.1934,  .0465, 0.],
    [-.1934, -.0465, 0.],
])
_NOMINAL = _HIP.copy()
_NOMINAL[:, 1] += .0955 * _SIDE

_LO = np.array([
    [-1.047, -1.571, -2.723],
    [-1.047, -1.571, -2.723],
    [-1.047, -0.524, -2.723],
    [-1.047, -0.524, -2.723],
])
_HI = np.tile([1.047, 3.491, -.838], (4, 1))
_HI[2:, 1] = 4.538
_L = .213
_L2 = np.hypot(.213, .002)
_OFFSET = np.arctan2(.002, .213)
_RADIUS = .022


def _get(s, name):
    return s[name] if isinstance(s, dict) else getattr(s, name)


def _rotation(quat):
    w, x, y, z = quat / max(np.linalg.norm(quat), 1e-12)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _kinematics(q, gravity_body):
    feet = np.zeros((4, 3))
    jac = np.zeros((4, 3, 3))
    gravity_tau = np.zeros((4, 3))

    for i in range(4):
        h, a, k = q[i]
        ch, sh = np.cos(h), np.sin(h)
        rx = np.array([[1., 0., 0.], [0., ch, -sh], [0., sh, ch]])
        ra, rak = rx @ _ry(a), rx @ _ry(a + k)

        thigh_origin = _HIP[i] + rx @ np.array([0., _SIDE[i]*.0955, 0.])
        knee_origin = thigh_origin + ra @ np.array([0., 0., -_L])
        foot = knee_origin + rak @ np.array([-.002, 0., -_L])
        axis = rx[:, 1]

        feet[i] = foot
        jac[i, :, 0] = np.cross([1., 0., 0.], foot - _HIP[i])
        jac[i, :, 1] = np.cross(axis, foot - thigh_origin)
        jac[i, :, 2] = np.cross(axis, foot - knee_origin)

        # Limb gravity compensation, excluding contact forces.
        hip_com = _HIP[i] + rx @ np.array([
            -.0054 if i < 2 else .0054, _SIDE[i]*.00194, -.000105
        ])
        thigh_com = thigh_origin + ra @ np.array([
            -.00374, -_SIDE[i]*.0223, -.0327
        ])
        calf_com = knee_origin + rak @ np.array([
            .00629595, -_SIDE[i]*.000622121, -.141417
        ])

        gh = .678 * gravity_body
        gt = 1.152 * gravity_body
        gc = .241352 * gravity_body
        gravity_tau[i, 0] = -(
            np.cross(hip_com - _HIP[i], gh)
            + np.cross(thigh_com - _HIP[i], gt)
            + np.cross(calf_com - _HIP[i], gc)
        )[0]
        gravity_tau[i, 1] = -axis @ (
            np.cross(thigh_com - thigh_origin, gt)
            + np.cross(calf_com - thigh_origin, gc)
        )
        gravity_tau[i, 2] = -axis @ np.cross(calf_com - knee_origin, gc)

    return feet, jac, gravity_tau


def _ik(foot_body, i):
    x, y, z = foot_body - _HIP[i]
    lateral = _SIDE[i] * .0955
    down = np.sqrt(max(y*y + z*z - lateral*lateral, .04**2))
    hip = np.arctan2(y, -z) - np.arctan2(lateral, down)

    cosine = (x*x + down*down - _L*_L - _L2*_L2) / (2*_L*_L2)
    knee_effective = -np.arccos(np.clip(cosine, -.98, .98))
    thigh = (
        np.arctan2(-x, down)
        - np.arctan2(
            _L2*np.sin(knee_effective),
            _L + _L2*np.cos(knee_effective),
        )
    )
    return np.clip(
        [hip, thigh, knee_effective - _OFFSET],
        _LO[i] + .015, _HI[i] - .015,
    )


def _smooth(u):
    u = np.clip(u, 0., 1.)
    return u*u*u*(10. + u*(-15. + 6.*u))


def _trajectory(sw, t):
    start, end, began, duration, clearance = sw
    u = np.clip((t - began) / duration, 0., 1.)
    blend = _smooth(u)
    blend_rate = 30.*u*u*(1.-u)**2 / duration
    p = start + blend*(end-start)
    v = blend_rate*(end-start)

    # Zero position/velocity contribution at both endpoints.
    p[2] += 16.*clearance*u*u*(1.-u)**2
    v[2] += 32.*clearance*u*(1.-u)*(1.-2.*u) / duration
    return p, v


def _ground_forces(feet_world, pos, active, limits, wrench):
    """Small regularized wrench fit with unilateral/friction constraints."""
    ids = np.flatnonzero(active)
    result = np.zeros((4, 3))
    if len(ids) == 0:
        return result

    bmat = np.concatenate([
        np.vstack((np.eye(3), _skew(feet_world[i] - pos)))
        for i in ids
    ], axis=1)
    weights = np.array([1., 1., 1., 5., 5., 3.])
    a = weights[:, None] * bmat
    b = weights * wrench
    regularizer = .04

    nominal = np.zeros((len(ids), 3))
    nominal[:, 2] = max(wrench[2], 0.) / len(ids)
    nominal = nominal.ravel()

    f = nominal + a.T @ np.linalg.solve(
        a @ a.T + regularizer*np.eye(6), b - a @ nominal
    )
    step = 1. / (np.sum(a*a) + regularizer)

    def project(x):
        x = x.reshape(-1, 3).copy()
        x[:, 2] = np.clip(x[:, 2], 0., limits[ids])
        tangential = np.linalg.norm(x[:, :2], axis=1)
        scale = np.minimum(1., .5*x[:, 2] / np.maximum(tangential, 1e-9))
        x[:, :2] *= scale[:, None]
        return x.ravel()

    f = project(f)
    for _ in range(16):
        f = project(f - step * (
            a.T @ (a @ f - b) + regularizer*(f - nominal)
        ))
    result[ids] = f.reshape(-1, 3)
    return result


def control(t, s):
    t = float(t)
    q = np.asarray(_get(s, "q"), dtype=float).reshape(4, 3)
    dq = np.asarray(_get(s, "dq"), dtype=float).reshape(4, 3)
    pos = np.asarray(_get(s, "pos"), dtype=float)
    vel = np.asarray(_get(s, "vel"), dtype=float)
    gyro = np.asarray(_get(s, "gyro"), dtype=float)
    r = _rotation(np.asarray(_get(s, "quat"), dtype=float))

    feet_body, jac, gravity_tau = _kinematics(
        q, r.T @ np.array([0., 0., -9.81])
    )
    feet_world = pos + feet_body @ r.T
    feet_velocity = vel + (
        np.cross(gyro, feet_body)
        + np.einsum("ijk,ik->ij", jac, dq)
    ) @ r.T

    m = getattr(control, "_memory", None)
    if m is None or t < m["last"] or t == 0.:
        anchors = feet_world.copy()
        anchors[:, 2] = _RADIUS
        m = {
            "t0": t, "last": t, "y0": float(pos[1]),
            "stop": False, "hold": pos[:2].copy(),
            "anchors": anchors, "swings": [None]*4,
            "landed": np.full(4, t - 1.),
            "next_lift": t + .45, "pair": 0,
        }
        control._memory = m
    m["last"] = t

    # Latch stop; never resume gait after this branch.
    if bool(_get(s, "stop")) and not m["stop"]:
        m["stop"] = True
        # For a critically damped Kp=36, Kd=12 position servo,
        # x_hold = x + v/6 gives monotonic ideal-model deceleration.
        m["hold"] = pos[:2] + np.clip(vel[:2]/6., -.09, .09)
        lower = feet_world[:, :2].min(axis=0) + .04
        upper = feet_world[:, :2].max(axis=0) - .04
        if np.all(lower < upper):
            m["hold"] = np.clip(m["hold"], lower, upper)

        for i, sw in enumerate(m["swings"]):
            if sw is not None:
                end = np.array([
                    m["hold"][0] + _NOMINAL[i, 0],
                    m["hold"][1] + _NOMINAL[i, 1],
                    _RADIUS,
                ])
                end[:2] = feet_world[i, :2] + np.clip(
                    end[:2] - feet_world[i, :2], -.14, .14
                )
                start = feet_world[i].copy()
                start[2] = max(start[2], _RADIUS)
                m["swings"][i] = (start, end, t, .14, 0.)

    # Finish landings. During braking, accept an early ground encounter.
    for i, sw in enumerate(m["swings"]):
        if sw is None:
            continue
        early = (
            m["stop"] and t - sw[2] > .025
            and feet_world[i, 2] <= _RADIUS + .006
            and feet_velocity[i, 2] < .05
        )
        if t >= sw[2] + sw[3] or early:
            anchor = feet_world[i].copy() if early else sw[1].copy()
            anchor[2] = _RADIUS
            m["anchors"][i] = anchor
            m["swings"][i] = None
            m["landed"][i] = t

    elapsed = max(0., t - m["t0"])
    vx_command = .45 * _smooth((elapsed - .35) / .8)
    vy_command = np.clip(-1.5*(pos[1] - m["y0"]), -.12, .12)

    # Period 0.52 s, swing 0.17 s: overlapping stance intervals.
    if not m["stop"] and t >= m["next_lift"]:
        pair = (0, 3) if m["pair"] == 0 else (1, 2)
        desired_velocity = np.array([vx_command, vy_command])
        for i in pair:
            end = pos + _NOMINAL[i]
            end[:2] += (
                .17*vel[:2] + .175*desired_velocity
                + .08*(vel[:2] - desired_velocity)
            )
            # Bound requested reach relative to the present hip.
            end[:2] = pos[:2] + _NOMINAL[i, :2] + np.clip(
                end[:2] - pos[:2] - _NOMINAL[i, :2],
                [-.16, -.055], [.18, .055],
            )
            end[2] = _RADIUS
            start = feet_world[i].copy()
            start[2] = max(start[2], _RADIUS)
            m["swings"][i] = (start, end, t, .17, .045)
        m["pair"] ^= 1
        m["next_lift"] = t + .26

    active = np.array([sw is None for sw in m["swings"]])
    height = .27 + .025*_smooth(elapsed / .35)

    if m["stop"]:
        acceleration_xy = 36.*(m["hold"] - pos[:2]) - 12.*vel[:2]
    else:
        acceleration_xy = np.array([
            5.*(vx_command - vel[0]),
            8.*(m["y0"] - pos[1]) - 5.*vel[1],
        ])
    acceleration_xy *= min(
        1., 2.5 / max(np.linalg.norm(acceleration_xy), 1e-9)
    )
    acceleration_z = np.clip(
        100.*(height - pos[2]) - 18.*vel[2], -4., 5.
    )

    force = 15.2 * np.array([
        acceleration_xy[0], acceleration_xy[1], 9.81 + acceleration_z
    ])
    # Desired trunk orientation is identity: level and facing world +x.
    orientation_error = .5 * np.array([
        r[2, 1] - r[1, 2],
        r[0, 2] - r[2, 0],
        r[1, 0] - r[0, 1],
    ])
    moment = (
        -np.array([45., 55., 25.])*orientation_error
        -np.array([4., 5., 3.])*(r @ gyro)
    )
    moment = np.clip(moment, [-18., -22., -12.], [18., 22., 12.])

    # Smooth force introduction at touchdown.
    normal_limits = 140.*np.clip((t - m["landed"]) / .035, 0., 1.)
    contact_forces = _ground_forces(
        feet_world, pos, active, normal_limits,
        np.concatenate((force, moment)),
    )

    q_des = np.zeros((4, 3))
    kp = np.zeros((4, 3))
    kd = np.zeros((4, 3))
    tau_ff = np.zeros((4, 3))

    for i in range(4):
        if active[i]:
            foot_target = m["anchors"][i]
            foot_target_velocity = np.zeros(3)
            kp[i] = [14., 14., 14.]
            kd[i] = [1.5, 1.5, 1.5]
        else:
            foot_target, foot_target_velocity = _trajectory(m["swings"][i], t)
            kp[i] = [50., 65., 65.]
            kd[i] = [2., 2., 2.]

        target_body = r.T @ (foot_target - pos)
        q_des[i] = _ik(target_body, i)

        relative_velocity = (
            r.T @ (foot_target_velocity - vel)
            - np.cross(gyro, feet_body[i])
        )
        desired_dq = np.linalg.solve(
            jac[i].T @ jac[i] + 1e-5*np.eye(3),
            jac[i].T @ relative_velocity,
        )
        desired_dq = np.clip(desired_dq, -14., 14.)

        tau_ff[i] = (
            gravity_tau[i]
            + 2.*dq[i]                 # Cancel model's passive viscous damping.
            + kd[i]*desired_dq         # Makes supplied damping track desired dq.
            - jac[i].T @ (r.T @ contact_forces[i])
        )

    # The caller clips the complete PD + feedforward torque to motor limits.
    return {
        "q_des": q_des.ravel(),
        "kp": kp.ravel(),
        "kd": kd.ravel(),
        "tau_ff": tau_ff.ravel(),
    }
