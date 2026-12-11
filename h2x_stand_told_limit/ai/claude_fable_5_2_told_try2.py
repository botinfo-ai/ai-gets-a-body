import numpy as np

M, G, DT = 67.6, 9.81, 0.005

# joint order: L leg 0-5, R leg 6-11, waist 12-14, L arm 15-21, R arm 22-28
Q0 = np.zeros(29)
for o in (0, 6):
    Q0[o + 0], Q0[o + 3], Q0[o + 4] = -0.25, 0.5, -0.25
for o, sgn in ((15, 1.0), (22, -1.0)):
    Q0[o + 0], Q0[o + 1], Q0[o + 3] = 0.35, 0.18 * sgn, 0.87

KP = np.zeros(29); KD = np.zeros(29); LIM = np.zeros(29)
for o in (0, 6):
    KP[o:o + 6] = [400, 300, 200, 500, 0, 40]      # ankle pitch is torque-controlled
    KD[o:o + 6] = [10, 8, 5, 12, 2, 2]
    LIM[o:o + 6] = [32.0, 36.0, 36.0, 36.0, 14.5, 14.5]   # < 15% of 220/248/248/248/100/100
KP[12:15], KD[12:15], LIM[12:15] = 150, 3, 16.0           # < 15% of 111
for o in (15, 22):
    KP[o:o + 7] = [40, 40, 40, 40, 40, 20, 20]
    KD[o:o + 7] = [2, 2, 2, 2, 2, 1, 1]
    LIM[o:o + 7] = 3.6                                     # < 15% of 25 (weakest arm motor)

_st = {}

def _smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)

def control(t, s):
    q = np.asarray(s['q'], float); dq = np.asarray(s['dq'], float)
    com = np.asarray(s['com'], float); cv = np.asarray(s['com_vel'], float)
    w, x, y, z = np.asarray(s['quat'], float)

    if not _st or t <= 0.0 or t < _st.get('t', -1.0):
        _st.clear()
        _st.update(x0=com[0], xa=com[0] - 0.02, n=0, k=0, v_prev=cv.copy(),
                   tau_prev=0.0, hoff=0.0)
    _st['t'] = t
    _st['k'] += 1

    # ---- estimate ankle x in world from CoM dynamics (LIPM / CoP relation) ----
    h = max(com[2], 0.5)
    if _st['k'] > 3:
        ax = (cv[0] - _st['v_prev'][0]) / DT
        az = (cv[2] - _st['v_prev'][2]) / DT
        gz = min(max(G + az, 0.5 * G), 1.5 * G)
        p = com[0] - h * ax / gz                      # centre of pressure
        meas = p - _st['tau_prev'] / (M * G)          # ankle = CoP - tau/(mg)
        meas = min(max(meas, _st['x0'] - 0.10), _st['x0'] + 0.06)
        _st['n'] = min(_st['n'] + 1, 100)
        _st['xa'] += (meas - _st['xa']) / _st['n']
    _st['v_prev'] = cv.copy()

    # ---- posture targets: straighten knees a bit, lower arms, torso upright ----
    a = _smooth((t - 0.5) / 2.5)
    knee = 0.5 - 0.2 * a
    pitch = np.arcsin(min(max(2.0 * (w * y - z * x), -1.0), 1.0))  # + = lean forward
    if t > 0.3:
        _st['hoff'] = min(max(_st['hoff'] + 0.5 * pitch * DT, -0.15), 0.15)
    qd = Q0.copy()
    for o in (0, 6):
        qd[o + 3] = knee
        qd[o + 0] = -0.5 * knee + _st['hoff']
        qd[o + 4] = -0.5 * knee
    qd[15] = qd[22] = 0.35 * (1.0 - a)

    tau = KP * (qd - q) - KD * dq

    # knee gravity feedforward (extension torque is negative)
    for o in (0, 6):
        tau[o + 3] += -20.0 * np.sin(0.5 * q[o + 3]) / 0.2474

    # ---- sagittal balance with ankle torque (CoP control) ----
    tau_sum = 0.0
    if _st['k'] > 10:
        w2 = G / h
        xr = com[0] - _st['xa']
        p_rel = xr + (12.0 * (xr - 0.01) + 7.0 * cv[0]) / w2
        tau_sum = float(np.clip(M * G * p_rel, -28.0, 28.0))
    for o in (0, 6):
        tau[o + 4] = 0.5 * tau_sum - KD[o + 4] * dq[o + 4]

    tau = np.clip(tau, -LIM, LIM)
    _st['tau_prev'] = float(tau[4] + tau[10])

    zeros = np.zeros(29)
    return {'q_des': q.copy(), 'kp': zeros, 'kd': zeros.copy(), 'tau_ff': tau}
