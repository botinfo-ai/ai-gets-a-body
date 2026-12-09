import numpy as np

L = 0.213            # thigh = calf length (m)
H0 = 0.265           # hip-to-foot height, = 2*L*cos(0.9)
M, G = 15.2, 9.81
DT = 0.002
V = 0.8              # cruise command (m/s)
T = 0.4              # gait period (s) -> 2.5 Hz trot
DSW = 0.45           # swing fraction of the cycle
TST = T * (1.0 - DSW)
HSW = 0.07           # swing clearance (m)
T0 = 0.15            # settle time before trotting
SIDE = np.array([1.0, -1.0, 1.0, -1.0])            # FL FR RL RR (left = +y)
XH = np.array([0.1934, 0.1934, -0.1934, -0.1934])  # hip x in trunk
YH = SIDE * 0.142                                   # foot y in trunk
OFF = np.array([0.0, 0.5, 0.5, 0.0])               # diagonal pairs
DHIP = 0.0955
QLO = np.array([-1.047, -1.571, -2.723, -1.047, -1.571, -2.723,
                -1.047, -0.524, -2.723, -1.047, -0.524, -2.723])
QHI = np.array([1.047, 3.491, -0.838, 1.047, 3.491, -0.838,
                1.047, 4.538, -0.838, 1.047, 4.538, -0.838])

S = dict(x=np.zeros(4), y=np.zeros(4), z=-H0 * np.ones(4),
         xlo=np.zeros(4), ylo=np.zeros(4), sw=[False] * 4,
         ts=None, v0=0.0, vc=0.0, frozen=False, zf=None, tf=0.0)


def _ik(x, z):
    r2 = float(np.clip(x * x + z * z, 0.12 ** 2, 0.41 ** 2))
    th2 = -np.arccos(np.clip(r2 / (2 * L * L) - 1.0, -1.0, 1.0))
    th1 = np.arctan2(-x, -z) - 0.5 * th2
    return th1, th2


def control(t, s):
    w, qx, qy, qz = [float(v) for v in s['quat']]
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy)],
        [2 * (qx * qy + w * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx)],
        [2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy)]])
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))   # >0 = nose down
    yaw = np.arctan2(R[1, 0], R[0, 0])
    vb = R.T @ np.asarray(s['vel'], dtype=float)
    vx, vy = float(vb[0]), float(vb[1])
    gx, gy, gz = [float(v) for v in s['gyro']]

    # speed command and stop bookkeeping
    if s['stop'] and S['ts'] is None:
        S['ts'] = t
        S['v0'] = S['vc']
    if S['ts'] is None:
        vc = V * float(np.clip((t - T0) / 1.0, 0.0, 1.0))
        hold = 1e9
    else:
        v0 = S['v0']
        ramp = 0.4 * min(1.0, v0 / 0.4) + 1e-3
        vc = v0 * max(0.0, 1.0 - (t - S['ts']) / ramp)
        hold = 0.0 if v0 < 1e-6 else 0.15 + 0.35 * min(1.0, v0 / 0.4)
    S['vc'] = vc

    x = S['x'].copy()
    y = S['y'].copy()
    z = np.zeros(4)
    Fz = np.zeros(4)
    kp_leg = np.full(4, 70.0)
    kd_leg = np.full(4, 2.5)

    stand = (S['ts'] is not None) and (t - S['ts'] >= hold)
    if stand or t < T0:
        # all four feet down, x/y frozen where they were last commanded
        if stand and not S['frozen']:
            S['frozen'] = True
            S['zf'] = S['z'].copy()
            S['tf'] = t
        if S['frozen']:
            a = float(np.clip((t - S['tf']) / 0.08, 0.0, 1.0))
            zb = S['zf'] + (-H0 - S['zf']) * a
        else:
            a = 1.0
            zb = -H0 * np.ones(4)
        dz = np.clip(-0.3 * pitch * XH + 0.3 * roll * YH, -0.03, 0.03)
        z = zb + dz * a
        Fz[:] = 0.9 * M * G / 4.0 * a
        S['z'] = zb.copy()
    else:
        c = float(np.clip(1.5 * yaw + 0.3 * gz, -0.3, 0.3))   # heading hold
        for i in range(4):
            ph = ((t - T0) / T + OFF[i]) % 1.0
            vi = vc * (1.0 + SIDE[i] * c)
            if ph < DSW:                                   # swing
                if not S['sw'][i]:
                    S['sw'][i] = True
                    S['xlo'][i] = S['x'][i]
                    S['ylo'][i] = S['y'][i]
                sp = ph / DSW
                b = 3 * sp * sp - 2 * sp ** 3
                xtd = float(np.clip(vi * TST / 2 + 0.15 * (vx - vc), -0.15, 0.15))
                ytd = float(np.clip(0.15 * vy, -0.06, 0.06))
                x[i] = S['xlo'][i] + (xtd - S['xlo'][i]) * b
                y[i] = S['ylo'][i] + (ytd - S['ylo'][i]) * b
                z[i] = -H0 + HSW * np.sin(np.pi * sp)
                S['z'][i] = z[i]
                kp_leg[i] = 90.0
                kd_leg[i] = 1.5
            else:                                          # stance
                S['sw'][i] = False
                u = (ph - DSW) / (1.0 - DSW)
                x[i] = max(S['x'][i] - vi * DT, -0.17)
                dz = -0.5 * (pitch + 0.02 * gy) * XH[i] + 0.5 * (roll + 0.02 * gx) * YH[i]
                z[i] = -H0 + float(np.clip(dz, -0.03, 0.03))
                S['z'][i] = -H0
                wgt = float(np.clip(min(u / 0.1, (1.0 - u) / 0.1), 0.3, 1.0))
                Fz[i] = 0.85 * M * G / 2.0 * wgt
                kp_leg[i] = 70.0
                kd_leg[i] = 2.0
        S['x'] = x.copy()
        S['y'] = y.copy()

    q_des = np.zeros(12)
    tau = np.zeros(12)
    kp = np.zeros(12)
    kd = np.zeros(12)
    for i in range(4):
        th1, th2 = _ik(x[i], z[i])
        hip = float(np.clip(y[i] / H0, -0.3, 0.3))
        q_des[3 * i:3 * i + 3] = [hip, th1, th2]
        s1, s12 = np.sin(th1), np.sin(th1 + th2)
        tau[3 * i + 0] = -SIDE[i] * DHIP * Fz[i]
        tau[3 * i + 1] = -L * (s1 + s12) * Fz[i]
        tau[3 * i + 2] = -L * s12 * Fz[i]
        kp[3 * i:3 * i + 3] = kp_leg[i]
        kd[3 * i:3 * i + 3] = kd_leg[i]
    q_des = np.clip(q_des, QLO + 0.02, QHI - 0.02)
    tau = np.clip(tau, -20.0, 20.0)
    return dict(q_des=q_des, kp=kp, kd=kd, tau_ff=tau)
