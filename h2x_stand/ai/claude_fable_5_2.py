import numpy as np

# Joint indices
L_HP, L_HR, L_HY, L_KN, L_AP, L_AR = 0, 1, 2, 3, 4, 5
R_HP, R_HR, R_HY, R_KN, R_AP, R_AR = 6, 7, 8, 9, 10, 11

# Start pose (also the target pose)
Q0 = np.zeros(29)
for o in (0, 6):
    Q0[o + 0] = -0.25   # hip_pitch
    Q0[o + 3] = 0.50    # knee
    Q0[o + 4] = -0.25   # ankle_pitch
Q0[15], Q0[16], Q0[18] = 0.35, 0.18, 0.87    # left arm
Q0[22], Q0[23], Q0[25] = 0.35, -0.18, 0.87   # right arm

# Gains: stiffer legs and waist, default arms
KP = np.zeros(29)
KD = np.zeros(29)
for o in (0, 6):
    KP[o:o + 6] = [500, 400, 250, 500, 100, 80]
    KD[o:o + 6] = [10, 8, 5, 10, 4, 3]
KP[12:15] = 250
KD[12:15] = 5
for o in (15, 22):
    KP[o:o + 7] = [40, 40, 40, 40, 40, 20, 20]
    KD[o:o + 7] = [2, 2, 2, 2, 2, 1, 1]

# COM feedback gains (per joint)
KX, DX = 1500.0, 300.0   # sagittal: Nm/m, Nm/(m/s) on each ankle pitch
KY, DY = 600.0, 120.0    # lateral: on each ankle roll and hip roll

_ref = {"com": None}


def _get(s, k):
    return np.asarray(s[k] if isinstance(s, dict) else getattr(s, k), dtype=float)


def control(t, s):
    com = _get(s, "com")
    vel = _get(s, "com_vel")
    if _ref["com"] is None or t <= 0.0:
        _ref["com"] = com.copy()   # hold the COM where it started
    ex = com[0] - _ref["com"][0]
    ey = com[1] - _ref["com"][1]

    tau = np.zeros(29)

    # Sagittal ankle strategy: COM forward -> press toes down (+ankle pitch torque)
    ux = float(np.clip(KX * ex + DX * vel[0], -60.0, 60.0))
    tau[L_AP] = ux
    tau[R_AP] = ux

    # Lateral: COM to the left (+y) -> negative ankle roll, positive hip roll torque
    uy = float(np.clip(KY * ey + DY * vel[1], -40.0, 40.0))
    tau[L_AR] = -uy
    tau[R_AR] = -uy
    tau[L_HR] = uy
    tau[R_HR] = uy

    # Small gravity feedforward on the knees (extension) to reduce sag
    tau[L_KN] += -25.0
    tau[R_KN] += -25.0

    return {"q_des": Q0.copy(), "kp": KP.copy(), "kd": KD.copy(), "tau_ff": tau}
