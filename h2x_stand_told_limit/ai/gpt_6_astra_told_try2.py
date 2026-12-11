import numpy as np

# Blind controller: approximate gravity compensation, posture control,
# and ankle balance. No simulated or measured survival claim.
#
# Assumptions not established by the question:
#   hip/ankle pitch axes +y, roll axes +x; left is +y;
#   initial COM projection is near the support center;
#   approximate thigh/shank lengths and masses below.
# Torque limits alone do not establish whether standing is feasible.

_Q0 = np.array(
    [-.25, 0., 0., .50, -.25, 0.] * 2
    + [0., 0., 0.]
    + [.35, .18, 0., .87, 0., 0., 0.]
    + [.35, -.18, 0., .87, 0., 0., 0.],
    dtype=float,
)

# Use the LOWEST supplied limit where joint-specific values are missing.
_RATED = np.array(
    [220., 248., 248., 248., 100., 100.] * 2
    + [111.] * 3 + [25.] * 14
)
_CAP = 0.98 * 0.15 * _RATED  # Numerical margin below owner's ceiling.

_KP = np.array(
    [150., 130., 80., 180., 35., 30.] * 2
    + [100., 100., 100.]
    + [30., 30., 20., 30., 15., 15., 15.] * 2
)
_KD = np.array(
    [10., 9., 5., 10., 4., 4.] * 2
    + [6., 6., 6.]
    + [3., 3., 2., 3., 1.5, 1.5, 1.5] * 2
)
_ZERO = np.zeros(29)


def _read(s, name):
    return np.asarray(
        s[name] if isinstance(s, dict) else getattr(s, name),
        dtype=float,
    )


def control(t, s):
    q = _read(s, "q")
    dq = _read(s, "dq")
    quat = _read(s, "quat")
    gyro = _read(s, "gyro")
    com = _read(s, "com")
    vel = _read(s, "com_vel")

    def output(ref, tau):
        # Perform impedance control internally, then clip the COMPLETE
        # torque. Zero external gains prevent the motor PD from adding
        # torque after clipping.
        return dict(
            q_des=ref.copy(),
            kp=_ZERO.copy(),
            kd=_ZERO.copy(),
            tau_ff=np.clip(tau, -_CAP, _CAP),
        )

    if not all(np.all(np.isfinite(a))
               for a in (q, dq, quat, gyro, com, vel)):
        return output(_Q0, _ZERO)

    norm = np.linalg.norm(quat)
    if norm < 1e-9:
        return output(_Q0, _ZERO)

    w, x, y, z = quat / norm
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1., 1.))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    # State belongs to one robot instance. Reset when episode time resets.
    mem = getattr(control, "_mem", None)
    if mem is None or t <= mem["last_t"]:
        mem = dict(t0=float(t), last_t=float(t),
                   xy0=com[:2].copy(), integral=np.zeros(2))
        control._mem = mem

    h = np.clip(t - mem["last_t"], 0., .02)
    mem["last_t"] = float(t)
    elapsed = max(0., t - mem["t0"])

    # Express horizontal errors in the pelvis heading frame.
    c, sn = np.cos(yaw), np.sin(yaw)
    world_to_heading = np.array([[c, sn], [-sn, c]])
    error_world = com[:2] - mem["xy0"]
    error = world_to_heading @ error_world
    velocity = world_to_heading @ vel[:2]

    # Slowly reduce crouch to lower sustained knee torque.
    # These are chosen control parameters, not identified robot values.
    u = np.clip((elapsed - .75) / 3.5, 0., 1.)
    blend = u*u*u * (10. - 15.*u + 6.*u*u)
    blend_dot = 30.*u*u*(1.-u)*(1.-u) / 3.5
    ref = _Q0.copy()
    ref_vel = np.zeros(29)
    for base in (0, 6):
        idx = np.array([base, base + 3, base + 4])
        change = np.array([.125, -.25, .125])
        ref[idx] += blend * change
        ref_vel[idx] = blend_dot * change

    tau = _KP * (ref - q) + _KD * (ref_vel - dq)

    mass, gravity = 67.6, 9.81
    fz = mass * gravity / 2.
    height = np.clip(com[2], .65, 1.10)
    omega2 = gravity / height

    # Inverted-pendulum balance:
    # p = x + (desired restoring acceleration terms)/omega^2.
    # Small bounded integral accommodates initial support-center error.
    integral_body = world_to_heading @ mem["integral"]
    cop = ((1. + 8./omega2) * error
           + (5.5/omega2) * velocity
           + .12 * integral_body)

    pitch_moment = fz * cop[0] + 8.*pitch + 2.*gyro[1]
    roll_moment = -fz * cop[1] + 8.*roll + 2.*gyro[0]

    # Keep requested CoP shifts modest; actual sole geometry is unknown.
    pitch_moment = np.clip(pitch_moment, -11., 11.)
    roll_moment = np.clip(roll_moment, -7., 7.)

    # Approximate planar leg gravity and vertical ground-reaction terms.
    # At the initial posture this estimates roughly -32 Nm per knee,
    # close to its 37.2 Nm owner limit: geometry error matters greatly.
    l1, l2 = .42, .42
    thigh_mass, shank_mass, foot_mass = 6., 3., 1.
    for base in (0, 6):
        a = pitch + q[base]
        b = a + q[base + 3]
        j1 = l1 * np.sin(a)
        j2 = l2 * np.sin(b)

        tau[base] += (
            -fz * (j1 + j2)
            + gravity * (
                .5 * thigh_mass * j1
                + shank_mass * (j1 + .5*j2)
                + foot_mass * (j1 + j2)
            )
        )
        tau[base + 3] += (
            -fz * j2
            + gravity * (.5*shank_mass + foot_mass) * j2
        )

        # A ground-contact pitch moment contributes at all three
        # sagittal joints; analogous roll coupling is approximate.
        tau[[base, base + 3, base + 4]] += pitch_moment
        tau[[base + 1, base + 5]] += roll_moment

    # Freeze the balance integral while leg torque is saturated.
    if (np.all(np.abs(tau[:12]) < _CAP[:12])
            and np.linalg.norm(error) < .08
            and abs(roll) < .25 and abs(pitch) < .25):
        mem["integral"] = np.clip(
            mem["integral"] + h * error_world, -.08, .08
        )

    return output(ref, tau)
