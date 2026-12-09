import numpy as np

L = 0.213            # thigh = calf length
D = 0.0955           # hip-to-thigh lateral offset
H = 0.26             # hip-to-foot height while trotting
SIDE = np.array([1.0, -1.0, 1.0, -1.0])            # FL FR RL RR
XH = np.array([0.1934, 0.1934, -0.1934, -0.1934])
YH = SIDE * 0.142
OFF = np.array([0.0, 0.5, 0.5, 0.0])               # trot: FL+RR, FR+RL
T = 0.34
TS = 0.5 * T
VMAX, ACC, DEC = 0.8, 1.5, 2.5
HSW = 0.08
MG = 15.2 * 9.81
QLO = np.array([-1.047, -1.571, -2.723] * 2 + [-1.047, -0.524, -2.723] * 2)
QHI = np.array([1.047, 3.491, -0.838] * 2 + [1.047, 4.538, -0.838] * 2)
KP = np.array([80.0, 80.0, 100.0] * 4)
KD = np.array([2.5, 2.5, 2.5] * 4)

S = {}


def _ik(x, dy, z, side):
    Y = side * D + dy
    zp = -np.sqrt(max(Y * Y + z * z - D * D, 1e-4))
    hip = np.arctan2(z, Y) - np.arctan2(zp, side * D)
    r2 = float(np.clip(x * x + zp * zp, 0.12 ** 2, 0.41 ** 2))
    calf = -np.arccos(np.clip(r2 / (2 * L * L) - 1.0, -1.0, 1.0))
    thigh = np.arctan2(-x, -zp) - 0.5 * calf
    return hip, thigh, calf


def control(t, s):
    dt = 0.002
    if not S or t < S.get('t', -1.0):
        S.clear()
        S.update(v=0.0, xn=0.0, dy=0.0, tstop=None, tfrz=None, tzero=None,
                 latch=None, prev=None)
    S['t'] = t

    w, qx, qy, qz = [float(a) for a in s['quat']]
    roll = np.arctan2(2 * (w * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2 * (w * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    gx, gy, gz = [float(a) for a in s['gyro']]
    vx, vy = float(s['vel'][0]), float(s['vel'][1])
    vxb = np.cos(yaw) * vx + np.sin(yaw) * vy
    vyb = -np.sin(yaw) * vx + np.cos(yaw) * vy

    # speed command
    if s['stop'] and S['tstop'] is None:
        S['tstop'] = t
    if S['tstop'] is None:
        if t > 0.15:
            S['v'] = min(VMAX, S['v'] + ACC * dt)
    else:
        S['v'] = max(0.0, S['v'] - DEC * dt)
        if S['v'] <= 0.0 and S['tzero'] is None:
            S['tzero'] = t
        if S['tfrz'] is None and S['tzero'] is not None and t - S['tzero'] >= 0.12:
            S['tfrz'] = t
    v = S['v']

    # foot-placement feedback (low-passed)
    a = dt / 0.03
    S['xn'] += a * (np.clip(0.10 * (vxb - v), -0.07, 0.07) - S['xn'])
    S['dy'] += a * (np.clip(0.10 * vyb, -0.05, 0.05) - S['dy'])
    yaw_des = np.clip(-0.5 * float(s['pos'][1]), -0.15, 0.15)
    wcmd = np.clip(2.0 * (yaw_des - yaw) - 0.2 * gz, -0.6, 0.6)

    # attitude correction on leg length
    dz_att = np.clip(-0.6 * pitch * XH + 0.6 * roll * YH
                     - 0.03 * gy * XH + 0.03 * gx * YH, -0.04, 0.04)

    fx = np.zeros(4); fy = np.zeros(4); fsw = np.zeros(4); stance = np.ones(4, bool)
    walking = (t > 0.15) and (S['tfrz'] is None)
    if walking:
        for i in range(4):
            ph = ((t - 0.15) / T + OFF[i]) % 1.0
            if ph < 0.5:
                u = ph / 0.5
                fx[i] = S['xn'] + v * TS * (0.5 - u)
                fy[i] = S['dy'] - wcmd * XH[i] * TS * (u - 0.5)
            else:
                u = (ph - 0.5) / 0.5
                stance[i] = False
                x0 = S['xn'] - 0.5 * v * TS
                x1 = S['xn'] + 0.5 * v * TS
                h00 = 2 * u ** 3 - 3 * u ** 2 + 1
                h10 = u ** 3 - 2 * u ** 2 + u
                h01 = -2 * u ** 3 + 3 * u ** 2
                h11 = u ** 3 - u ** 2
                fx[i] = h00 * x0 + h01 * x1 + (h10 + h11) * TS * (-v)
                c = 3 * u ** 2 - 2 * u ** 3
                fy[i] = S['dy'] - wcmd * XH[i] * TS * (0.5 - c)
                fsw[i] = HSW * np.sin(np.pi * u) ** 2
        S['latch'] = (fx.copy(), fy.copy(), fsw.copy(), stance.copy())
        fz_ff = np.where(stance, 0.8 * MG / 2, 0.0)
    elif S['tfrz'] is not None:
        if S['latch'] is None:
            S['latch'] = (np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4, bool))
        lx, ly, lsw, lst = S['latch']
        b = min(1.0, (t - S['tfrz']) / 0.08)
        fx, fy, fsw = lx.copy(), ly.copy(), lsw * (1.0 - b)
        f_trot = np.where(lst, 0.8 * MG / 2, 0.0)
        fz_ff = (1 - b) * f_trot + b * 0.8 * MG / 4
    else:
        fz_ff = np.full(4, 0.8 * MG / 4)

    q_des = np.zeros(12); tau = np.zeros(12)
    for i in range(4):
        z = -H + fsw[i] + dz_att[i]
        hip, th, ca = _ik(fx[i], fy[i], z, SIDE[i])
        q_des[3 * i:3 * i + 3] = (hip, th, ca)
        F = fz_ff[i]
        xp = -L * (np.sin(th) + np.sin(th + ca))
        tau[3 * i] = -(SIDE[i] * D + fy[i]) * F
        tau[3 * i + 1] = xp * F
        tau[3 * i + 2] = -L * np.sin(th + ca) * F
    q_des = np.clip(q_des, QLO + 0.02, QHI - 0.02)

    if S['prev'] is None:
        S['prev'] = q_des.copy()
    dq_des = np.clip((q_des - S['prev']) / dt, -20.0, 20.0)
    S['prev'] = q_des.copy()
    tau = tau + KD * dq_des
    lim = np.array([23.7, 23.7, 45.43] * 4)
    tau = np.clip(tau, -0.8 * lim, 0.8 * lim)

    return {'q_des': q_des, 'kp': KP.copy(), 'kd': KD.copy(), 'tau_ff': tau}
