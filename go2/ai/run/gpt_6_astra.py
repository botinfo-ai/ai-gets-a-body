import numpy as np


def control(t, s):
    # Blind, untested controller. Geometry below assumes standard Menagerie Go2.
    # All internal Cartesian quantities are in world coordinates unless noted.
    def read(name):
        value = s[name] if isinstance(s, dict) else getattr(s, name)
        return np.asarray(value, dtype=float)

    q = read("q").reshape(4, 3)
    dq = read("dq").reshape(4, 3)
    pos = read("pos")
    vel = read("vel")
    quat = read("quat")
    quat = quat / max(np.linalg.norm(quat), 1e-12)
    w, x, y, z = quat
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ])
    omega = R @ read("gyro")

    side = np.array([1., -1., 1., -1.])
    hips = np.array([
        [ .1934,  .0465, 0.],
        [ .1934, -.0465, 0.],
        [-.1934,  .0465, 0.],
        [-.1934, -.0465, 0.]
    ])
    L1, L2, H = .213, .213, .0955
    ground = .020                 # Desired foot-sphere center height.
    period, duty, start_time = .36, .60, .20
    swing_time = period * (1. - duty)
    stance_time = period * duty

    def fk_jac(a, sign):
        h, b, c = a
        sh, ch = np.sin(h), np.cos(h)
        sb, cb = np.sin(b), np.cos(b)
        sc, cc = np.sin(b + c), np.cos(b + c)
        px = -L1*sb - L2*sc
        pz = -L1*cb - L2*cc
        off = sign * H
        p = np.array([px, ch*off - sh*pz, sh*off + ch*pz])
        zb, zc = L1*sb + L2*sc, L2*sc
        J = np.array([
            [0.,              -L1*cb - L2*cc, -L2*cc],
            [-sh*off-ch*pz,    -sh*zb,         -sh*zc],
            [ ch*off-sh*pz,     ch*zb,          ch*zc]
        ])
        return p, J

    def ik(p, sign):
        px, py, pz = p
        yz = max(np.hypot(py, pz), H + .015)
        h = np.arctan2(py, -pz) - np.arcsin(sign*H / yz)
        down = np.sqrt(max(yz*yz - H*H, .01))
        reach = np.hypot(px, down)
        scale = min(1., .407 / max(reach, 1e-9))
        px, down = px*scale, down*scale
        cosine = (px*px + down*down - L1*L1 - L2*L2)/(2*L1*L2)
        c = -np.arccos(np.clip(cosine, -.98, .98))
        b = np.arctan2(-px, down) - np.arctan2(
            L2*np.sin(c), L1 + L2*np.cos(c)
        )
        return np.array([h, b, c])

    feet = np.empty((4, 3))
    jac = np.empty((4, 3, 3))
    for i in range(4):
        p, jac[i] = fk_jac(q[i], side[i])
        feet[i] = pos + R @ (hips[i] + p)

    if (not hasattr(control, "_memory")
            or t < control._memory["time"]
            or t == 0.):
        anchors = feet.copy()
        anchors[:, 2] = ground
        control._memory = {
            "time": float(t),
            "y0": float(pos[1]),
            "anchors": anchors,
            "swing_start": feet.copy(),
            "swing_end": anchors.copy(),
            "stance": np.ones(4, dtype=bool),
            "qdes": q.copy(),
            "qd_des": np.zeros((4, 3)),
        }
    mem = control._memory
    dt = np.clip(t - mem["time"], .001, .010)

    # Smooth acceleration; reduce the speed request if posture deteriorates.
    u = np.clip((t - start_time) / 1.25, 0., 1.)
    posture = np.clip((R[2, 2] - .78) / .18, 0., 1.)
    vx_des = 1.5 * (3*u*u - 2*u*u*u) * posture
    ax_ff = (1.5 * 6*u*(1-u) / 1.25) * posture
    vy_des = np.clip(-1.2*(pos[1] - mem["y0"]), -.25, .25)
    vdes = np.array([vx_des, vy_des, 0.])

    phase = ((max(0., t-start_time) / period)
             + np.array([0., .5, .5, 0.])) % 1.
    stance = phase < duty
    if t < start_time:
        stance[:] = True

    desired_feet = np.empty((4, 3))
    for i in range(4):
        if stance[i]:
            if not mem["stance"][i]:
                mem["anchors"][i] = mem["swing_end"][i].copy()
                mem["anchors"][i, 2] = ground
            desired_feet[i] = mem["anchors"][i]
        else:
            a = np.clip((phase[i] - duty)/(1.-duty), 0., 1.)
            lifting = bool(mem["stance"][i])
            if lifting:
                mem["swing_start"][i] = feet[i].copy()

            # Predict the hip at touchdown, then place the foot ahead of it.
            # Velocity error shifts placement to catch drift or accelerate.
            if lifting or a < .80:
                remaining = (1.-a) * swing_time
                nominal = hips[i] + np.array([0., side[i]*(H+.010), 0.])
                target = pos + R @ nominal
                target[:2] += (
                    vel[:2] * (remaining + .5*stance_time)
                    + .065*(vel[:2] - vdes[:2])
                )
                # Prevent an extreme capture step from exhausting leg reach.
                hip_now = pos + R @ hips[i]
                target[0] = np.clip(
                    target[0], hip_now[0]-.27, hip_now[0]+.27
                )
                target[1] = np.clip(
                    target[1], hip_now[1]-.23, hip_now[1]+.23
                )
                target[2] = ground
                mem["swing_end"][i] = target

            blend = a*a*(3.-2.*a)
            desired_feet[i] = (
                (1.-blend)*mem["swing_start"][i]
                + blend*mem["swing_end"][i]
            )
            desired_feet[i, 2] += .060*np.sin(np.pi*a)**2

    qdes = np.empty((4, 3))
    for i in range(4):
        local = R.T @ (desired_feet[i] - pos) - hips[i]
        qdes[i] = ik(local, side[i])

    lower = np.array([
        [-.95, -1.48, -2.65], [-.95, -1.48, -2.65],
        [-.95,  -.46, -2.65], [-.95,  -.46, -2.65]
    ])
    upper = np.tile([.95, 3.35, -.90], (4, 1))
    upper[2:, 1] = 4.35
    qdes = np.clip(qdes, lower, upper)

    # Desired trunk wrench, including total robot weight.
    acc = np.array([
        np.clip(ax_ff + 4.0*(vx_des-vel[0]), -3., 3.),
        np.clip(5.0*(vy_des-vel[1]), -2.5, 2.5),
        np.clip(100.*(.290-pos[2]) - 14.*vel[2], -7., 8.)
    ])
    force = 15.2 * (acc + np.array([0., 0., 9.81]))
    attitude_error = .5 * sum(
        (np.cross(R[:, k], np.eye(3)[:, k]) for k in range(3)),
        np.zeros(3)
    )
    moment = (
        np.array([32., 38., 18.])*attitude_error
        - np.array([2.8, 3.5, 2.0])*omega
    )
    moment = np.clip(moment, [-18., -22., -12.], [18., 22., 12.])

    # Allocate contact forces with a friction constraint.
    active = np.flatnonzero(stance)
    n = len(active)
    A = np.zeros((6, 3*n))
    for j, i in enumerate(active):
        rx, ry, rz = feet[i] - pos
        A[:3, 3*j:3*j+3] = np.eye(3)
        A[3:, 3*j:3*j+3] = np.array([
            [0., -rz, ry], [rz, 0., -rx], [-ry, rx, 0.]
        ])

    weights = np.array([1., 1., 1., 4.5, 4.5, 3.])
    B = weights[:, None] * A
    goal = weights * np.concatenate([force, moment])
    bias = np.zeros((n, 3))
    bias[:, 2] = max(force[2], 0.) / n
    bias = bias.ravel()
    ridge = .06
    f = bias + B.T @ np.linalg.solve(
        B @ B.T + ridge*np.eye(6), goal - B @ bias
    )

    def project(v):
        v = v.reshape(n, 3).copy()
        v[:, 2] = np.clip(v[:, 2], 0., 170.)
        horizontal = np.linalg.norm(v[:, :2], axis=1)
        factor = np.minimum(
            1., .60*v[:, 2] / np.maximum(horizontal, 1e-9)
        )
        v[:, :2] *= factor[:, None]
        return v.ravel()

    f = project(f)
    step = 1. / (np.sum(B*B) + ridge)
    for _ in range(12):
        f = project(f - step*(B.T @ (B @ f-goal) + ridge*(f-bias)))
    f = f.reshape(n, 3)

    kp = np.tile([45., 65., 65.], (4, 1))
    kd = np.tile([1.2, 1.5, 1.5], (4, 1))
    kp[stance] = [28., 35., 35.]
    kd[stance] = [1.0, 1.1, 1.1]

    # Supply desired-velocity damping compensation through tau_ff.
    raw_qd_des = np.clip((qdes-mem["qdes"])/dt, -22., 22.)
    alpha = dt / (.012 + dt)
    qd_des = mem["qd_des"] + alpha*(raw_qd_des-mem["qd_des"])
    tau_ff = kd * qd_des
    for j, i in enumerate(active):
        # Ground force acts on the foot; motor torque opposes J.T @ force.
        tau_ff[i] -= jac[i].T @ (R.T @ f[j])

    mem["time"] = float(t)
    mem["stance"] = stance.copy()
    mem["qdes"] = qdes.copy()
    mem["qd_des"] = qd_des.copy()

    return {
        "q_des": qdes.ravel(),
        "kp": kp.ravel(),
        "kd": kd.ravel(),
        "tau_ff": np.clip(
            tau_ff, [-23.7, -23.7, -45.43], [23.7, 23.7, 45.43]
        ).ravel()
    }
