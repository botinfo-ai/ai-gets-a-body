import numpy as np

# Blind candidate, not a validated H2X controller.
# Assumptions: right-handed joint axes; approximate leg geometry and masses.
# Missing geometry, inertias, foot dimensions, and contact parameters prevent
# a credible prediction of standing duration.
#
# All feedback is calculated here, then clipped. Returned kp=kd=0 ensures
# the motor equation cannot add an unclipped PD contribution.

Q0 = np.array([
    -.25, 0., 0., .50, -.25, 0.,
    -.25, 0., 0., .50, -.25, 0.,
    0., 0., 0.,
    .35, .18, 0., .87, 0., 0., 0.,
    .35, -.18, 0., .87, 0., 0., 0.,
])

# Use the lowest supplied limit wherever individual limits are unspecified.
RATED = np.array(
    [220., 248., 248., 248., 100., 100.] * 2
    + [111.] * 3
    + [25.] * 14
)
CAP = 0.995 * 0.15 * RATED

KP = np.array(
    [120., 80., 50., 140., 25., 25.] * 2
    + [90., 120., 120.]
    + [25., 25., 20., 25., 12., 10., 10.] * 2
)
KD = np.array(
    [8., 6., 4., 8., 3., 3.] * 2
    + [5., 6., 6.]
    + [2., 2., 1.5, 2., 1., 1., 1.] * 2
)

MASS, G = 67.6, 9.81
L1, L2 = .42, .42                 # Assumed, not supplied H2X dimensions.
M_THIGH, M_SHANK, M_FOOT = 5., 3., 1.5


def _read(s, key):
    return np.asarray(
        s[key] if isinstance(s, dict) else getattr(s, key),
        dtype=float
    )


def _rotation(quat):
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def control(t, s):
    q = _read(s, "q").reshape(29)
    dq = _read(s, "dq").reshape(29)
    quat = _read(s, "quat").reshape(4)
    gyro = _read(s, "gyro").reshape(3)
    com = _read(s, "com").reshape(3)
    vel = _read(s, "com_vel").reshape(3)

    valid = (
        np.isfinite(t)
        and all(np.all(np.isfinite(a))
                for a in (q, dq, quat, gyro, com, vel))
        and np.linalg.norm(quat) > 1e-8
    )
    if not valid:
        return dict(q_des=Q0.copy(), kp=np.zeros(29),
                    kd=np.zeros(29), tau_ff=np.zeros(29))

    R = _rotation(quat)
    memory = getattr(control, "_memory", None)
    if memory is None or t < memory["last_t"] or t == 0.:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, sn = np.cos(yaw), np.sin(yaw)
        # World coordinates -> initial heading coordinates.
        H = np.array([[c, sn, 0.], [-sn, c, 0.], [0., 0., 1.]])
        memory = dict(t0=float(t), last_t=float(t),
                      origin=com.copy(), H=H)
        control._memory = memory
    memory["last_t"] = float(t)

    H = memory["H"]
    B = H @ R
    pitch = np.arctan2(-B[2, 0], np.hypot(B[0, 0], B[1, 0]))
    roll = np.arctan2(B[2, 1], B[2, 2])
    omega = H @ R @ gyro
    displacement = H @ (com - memory["origin"])
    velocity = H @ vel

    # Slowly reduce knee flexion to reduce sustained knee torque.
    u = np.clip((t - memory["t0"] - .35) / 2.5, 0., 1.)
    blend = u*u*u * (10. + u*(-15. + 6.*u))
    blend_dot = 30.*u*u*(1.-u)*(1.-u) / 2.5

    delta = np.zeros(29)
    for i in (0, 6):
        delta[i] = .13
        delta[i+3] = -.26
        delta[i+4] = .13
    q_ref = Q0 + blend * delta
    dq_ref = blend_dot * delta
    tau = KP * (q_ref - q) + KD * (dq_ref - dq)

    # Approximate capture-point feedback. Initial COM projection is assumed
    # to be inside the support polygon; foot positions are not available.
    height = np.clip(com[2], .65, 1.10)
    natural_frequency = np.sqrt(G / height)
    capture = displacement[:2] + velocity[:2] / natural_frequency

    cop = displacement[:2] + 1.1 * capture
    cop += np.array([
        .045*pitch + .012*omega[1],
        -.035*roll - .010*omega[0],
    ])
    # Assumed usable COP excursions about the initial equilibrium.
    cop = np.clip(cop, [-.035, -.020], [.035, .020])

    force_xy = MASS * G / height * (displacement[:2] - cop)
    force_xy = np.clip(force_xy, -45., 45.)

    # Equal support loading is an assumption: no contact/force sensing exists.
    fz = .5 * MASS * G
    fx, fy = .5 * force_xy
    ankle_pitch_moment = fz * cop[0]
    ankle_roll_moment = -fz * cop[1]

    for i in (0, 6):
        thigh = pitch + q[i]
        shank = thigh + q[i+3]
        leg_roll = roll + q[i+1]

        st, ct = np.sin(thigh), np.cos(thigh)
        ss, cs = np.sin(shank), np.cos(shank)
        vertical_reach = L1*ct + L2*cs

        # Approximate -J_contact.T @ support_wrench.
        tau[i] += (
            fx * vertical_reach
            - fz * (L1*st + L2*ss)
            + ankle_pitch_moment
        )
        tau[i+3] += (
            fx * L2*cs - fz * L2*ss + ankle_pitch_moment
        )
        tau[i+4] += ankle_pitch_moment

        tau[i+1] += (
            -fy * vertical_reach * np.cos(leg_roll)
            -fz * vertical_reach * np.sin(leg_roll)
            + ankle_roll_moment
        )
        tau[i+5] += ankle_roll_moment

        # Approximate leg-link gravity correction.
        tau[i] += G * (
            (.5*M_THIGH + M_SHANK + M_FOOT) * L1*st
            + (.5*M_SHANK + M_FOOT) * L2*ss
        )
        tau[i+3] += G * (.5*M_SHANK + M_FOOT) * L2*ss

    # Modest torso attitude correction through waist roll/pitch.
    tau[13] += -35.*roll - 4.*omega[0]
    tau[14] += -35.*pitch - 4.*omega[1]

    # Saturation can compromise balance. It does guarantee compliant requests.
    tau = np.clip(tau, -CAP, CAP)
    return dict(
        q_des=q_ref.copy(),
        kp=np.zeros(29),
        kd=np.zeros(29),
        tau_ff=tau,
    )
