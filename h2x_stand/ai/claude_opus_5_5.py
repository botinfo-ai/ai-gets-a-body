import numpy as np

# Joint indices
LL, RL, W, LA, RA = 0, 6, 12, 15, 22          # left leg, right leg, waist, left arm, right arm
HP, HR, HY, KN, AP, AR = range(6)             # hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll

# Start pose to hold
Q0 = np.zeros(29)
for o in (LL, RL):
    Q0[o+HP], Q0[o+KN], Q0[o+AP] = -0.25, 0.5, -0.25
for o, r in ((LA, 0.18), (RA, -0.18)):
    Q0[o+0], Q0[o+1], Q0[o+3] = 0.35, r, 0.87

# Higher gains. The default ankles give 2*40 = 80 Nm/rad, but standing needs more than m*g*h ~ 600 Nm/rad.
# The default hip+ankle roll gives 2*(200+40) = 480 Nm/rad, but standing needs more than ~580 Nm/rad.
KP = np.zeros(29); KD = np.zeros(29)
for o in (LL, RL):
    KP[o:o+6] = [350, 400, 250, 350, 150, 150]
    KD[o:o+6] = [7,   7,   5,   7,   4,   4]
KP[W:W+3] = 300; KD[W:W+3] = 6
for o in (LA, RA):
    KP[o:o+7] = [60, 60, 40, 60, 40, 20, 20]
    KD[o:o+7] = [2,  2,  2,  2,  2,  1,  1]

_mem = {}

def control(t, s):
    q   = np.asarray(s["q"], float)
    com = np.asarray(s["com"], float)
    v   = np.asarray(s["com_vel"], float)
    if "c0" not in _mem:                      # starting COM = balance target (feet stay planted)
        _mem["c0"] = com.copy()
    ex = com[0] - _mem["c0"][0]
    ey = com[1] - _mem["c0"][1]

    tau = np.zeros(29)
    # Front-back balance from the ankles: +pitch torque = toes down = pushes the body back.
    # Damping ratio is about 0.9 for a 67.6 kg pendulum with h = 0.91 m.
    tp = np.clip(1000.0 * ex + 350.0 * v[0], -70.0, 70.0)
    # Side-to-side: +roll torque on the foot pushes the shin top toward +y, so the sign is flipped.
    tr = np.clip(-(400.0 * ey + 120.0 * v[1]), -50.0, 50.0)
    for o in (LL, RL):
        tau[o+AP] = 0.5 * tp
        tau[o+AR] = 0.5 * tr
        # Knee gravity offset: ~300 N per leg * thigh ~0.475 m * sin(knee/2) gives about -35 Nm at knee = 0.5
        tau[o+KN] = -140.0 * np.sin(0.5 * q[o+KN])

    return {"q_des": Q0.copy(), "kp": KP.copy(), "kd": KD.copy(), "tau_ff": tau}
