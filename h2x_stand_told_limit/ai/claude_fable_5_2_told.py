import numpy as np

# Joint order: L leg 0-5, R leg 6-11 (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll),
# waist 12-14, L arm 15-21, R arm 22-28.
_Q0 = np.zeros(29)
for o in (0, 6):
    _Q0[o + 0], _Q0[o + 3], _Q0[o + 4] = -0.25, 0.5, -0.25
for o, sgn in ((15, 1.0), (22, -1.0)):
    _Q0[o + 0], _Q0[o + 1], _Q0[o + 3] = 0.35, 0.18 * sgn, 0.87

# Conservative full torque limits (Nm): lowest value of each stated range.
_LIM = np.zeros(29)
for o in (0, 6):
    _LIM[o:o + 6] = [220, 248, 248, 248, 100, 100]
_LIM[12:15] = 111.0
_LIM[15:29] = 25.0
_CAP = 0.15 * _LIM * 0.97          # stay just inside the owner's 15 % limit

_KP = np.zeros(29)
_KD = np.zeros(29)
for o in (0, 6):
    _KP[o:o + 6] = [300, 300, 200, 300, 0, 40]
    _KD[o:o + 6] = [8, 8, 4, 8, 2, 2]
_KP[12:15], _KD[12:15] = 150, 3
_KP[15:29], _KD[15:29] = 40, 2
for o in (15, 22):
    _KP[o + 5:o + 7], _KD[o + 5:o + 7] = 20, 1

_DT = 0.005
_BAL_KP = 3000.0    # Nm per m of COM error (both ankles together)
_BAL_KD = 600.0     # Nm per m/s
_BAL_KI = 0.0008    # m/s per Nm: moves the COM reference until ankle torque ~ 0
_st = {"xref": None}


def _get(s, k):
    return np.asarray(s[k] if isinstance(s, dict) else getattr(s, k), dtype=float)


def control(t, s):
    q, dq = _get(s, "q"), _get(s, "dq")
    com, vcom = _get(s, "com"), _get(s, "com_vel")

    if _st["xref"] is None or t <= 0.0:
        _st["xref"] = float(com[0])

    # Posture target: slowly straighten the knees a little to unload them.
    a = float(np.clip((t - 0.3) / 2.5, 0.0, 1.0))
    a = a * a * (3 - 2 * a)
    qd = _Q0.copy()
    for o in (0, 6):
        qd[o + 0] = -0.25 + 0.10 * a
        qd[o + 3] = 0.50 - 0.20 * a
        qd[o + 4] = -0.25 + 0.10 * a

    tau = _KP * (qd - q) - _KD * dq

    # Knee gravity feedforward (extension torque is negative).
    for o in (0, 6):
        tau[o + 3] += -100.0 * np.sin(0.5 * q[o + 3])

    # Sagittal balance: ankle torque from COM position/velocity (positive = toes down = push COM back).
    ta = 0.5 * (_BAL_KP * (com[0] - _st["xref"]) + _BAL_KD * vcom[0])
    for o in (0, 6):
        tau[o + 4] = ta - _KD[o + 4] * dq[o + 4]

    tau = np.clip(tau, -_CAP, _CAP)

    # Integral action using the torque actually applied (anti-windup): drive mean ankle torque to zero.
    ta_applied = 0.5 * (tau[4] + tau[10])
    _st["xref"] -= _BAL_KI * 2.0 * ta_applied * _DT
    _st["xref"] = float(np.clip(_st["xref"], com[0] - 0.05, com[0] + 0.05))

    # All torque goes through tau_ff, already clipped, so the motor law never asks past the limit.
    return {"q_des": q.copy(), "kp": np.zeros(29), "kd": np.zeros(29), "tau_ff": tau}
