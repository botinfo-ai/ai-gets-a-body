import numpy as np

_L = 0.213          # thigh / calf length
_D = 0.0955         # hip abduction offset
_DT = 0.002
_T = 0.32           # gait period
_TST = _T * 0.5
_TSW = _T - _TST
_VMAX = 1.3
_H0, _H1 = 0.265, 0.28
_CLR = 0.08
_SX = np.array([1.0, 1.0, -1.0, -1.0])      # front / rear
_SY = np.array([1.0, -1.0, 1.0, -1.0])      # left / right
_OFF = np.array([0.0, 0.5, 0.5, 0.0])       # trot: FL+RR, FR+RL
_FZ = 60.0

_st = {}


def _reset():
    _st.clear()
    _st['x'] = np.zeros(4)
    _st['y'] = np.zeros(4)
    _st['x0'] = np.zeros(4)
    _st['y0'] = np.zeros(4)
    _st['mode'] = np.array([-1, -1, -1, -1])
    _st['qprev'] = None
    _st['t'] = -1.0


def control(t, s):
    if (not _st) or t < _st['t']:
        _reset()
    _st['t'] = t

    q = np.asarray(s['q'], dtype=float)
    w, qx, qy, qz = [float(v) for v in s['quat']]
    gyro = np.asarray(s['gyro'], dtype=float)
    vel = np.asarray(s['vel'], dtype=float)

    roll = np.arctan2(2 * (w * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2 * (w * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    cy, sy = np.cos(yaw), np.sin(yaw)
    vxb = cy * vel[0] + sy * vel[1]
    vyb = -sy * vel[0] + cy * vel[1]

    # speed command: ramp, but never run far ahead of the real speed
    v = min(_VMAX * min(t / 1.0, 1.0), max(vxb, 0.0) + 0.5)
    v = max(v, 0.0)
    h = _H0 + (_H1 - _H0) * min(t / 0.3, 1.0)

    steer = float(np.clip(1.5 * yaw + 0.2 * gyro[2], -0.3, 0.3))
    pfb = float(np.clip(0.15 * pitch + 0.02 * gyro[1], -0.04, 0.04))
    rfb = float(np.clip(0.15 * roll + 0.02 * gyro[0], -0.03, 0.03))

    q_des = np.zeros(12)
    tau_ff = np.zeros(12)
    kp = np.full(12, 70.0)
    kd = np.full(12, 2.0)

    for i in range(4):
        ph = (t / _T + _OFF[i]) % 1.0
        mode = 0 if ph < 0.5 else 1
        if mode != _st['mode'][i]:
            _st['mode'][i] = mode
            _st['x0'][i] = _st['x'][i]
            _st['y0'][i] = _st['y'][i]
        scale = 1.0 + steer * _SY[i]
        vleg = v * scale

        if mode == 0:                              # stance
            sp = ph / 0.5
            _st['x'][i] = max(_st['x'][i] - vleg * _DT, -0.2)
            x = _st['x'][i]
            y = _st['y'][i]
            z = -h
            wgt = min(1.0, sp / 0.15, (1.0 - sp) / 0.15)
        else:                                      # swing
            sp = (ph - 0.5) / 0.5
            xt = 0.5 * vleg * _TST + 0.05 * (vxb - v)
            xt = float(np.clip(xt, -0.18, 0.18))
            m = -vleg * _TSW
            s2, s3 = sp * sp, sp * sp * sp
            h00 = 2 * s3 - 3 * s2 + 1
            h10 = s3 - 2 * s2 + sp
            h01 = -2 * s3 + 3 * s2
            h11 = s3 - s2
            x = h00 * _st['x0'][i] + h10 * m + h01 * xt + h11 * m
            yt = _SY[i] * 0.02 + float(np.clip(0.12 * vyb, -0.05, 0.05))
            sm = s2 * (3 - 2 * sp)
            y = _st['y0'][i] + (yt - _st['y0'][i]) * sm
            _st['x'][i] = x
            _st['y'][i] = y
            z = -h + _CLR * 0.5 * (1.0 - np.cos(2 * np.pi * sp))
            wgt = 0.0
            kd[3 * i:3 * i + 3] = 1.5

        # attitude feedback through leg length
        z += -pfb * _SX[i] + rfb * _SY[i]
        z = min(z, -0.12)

        # inverse kinematics
        sd = _SY[i] * _D
        yp = sd + y
        L = np.sqrt(max(yp * yp + z * z - _D * _D, 1e-4))
        qh = np.arctan2(yp, -z) - np.arctan2(sd, L)
        r = float(np.clip(np.sqrt(x * x + L * L), 0.12, 0.41))
        c2 = np.clip((r * r - 2 * _L * _L) / (2 * _L * _L), -1.0, 1.0)
        th2 = -np.arccos(c2)
        th1 = np.arctan2(-x, L) - th2 / 2.0

        lo_t, hi_t = (-1.5, 3.4) if i < 2 else (-0.45, 4.4)
        q_des[3 * i] = np.clip(qh, -0.9, 0.9)
        q_des[3 * i + 1] = np.clip(th1, lo_t, hi_t)
        q_des[3 * i + 2] = np.clip(th2, -2.70, -0.86)

        # gravity support feedforward for stance legs
        if wgt > 0.0:
            fz = _FZ * wgt
            tau_ff[3 * i + 1] += fz * x
            tau_ff[3 * i + 2] += -fz * _L * np.sin(th1 + th2)

    # cancel damping drag along the planned joint motion
    if _st['qprev'] is not None:
        dqd = np.clip((q_des - _st['qprev']) / _DT, -25.0, 25.0)
        tau_ff += kd * dqd
    _st['qprev'] = q_des.copy()

    return {'q_des': q_des, 'kp': kp, 'kd': kd, 'tau_ff': tau_ff}
