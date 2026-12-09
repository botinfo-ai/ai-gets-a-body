import numpy as np

# Joint order: 0-5 left leg, 6-11 right leg (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll),
# 12-14 waist (yaw, roll, pitch), 15-21 left arm, 22-28 right arm.
DT, MG = 0.005, 67.6 * 9.81

Q0 = np.zeros(29)
for o in (0, 6):
    Q0[o + 0], Q0[o + 3], Q0[o + 4] = -0.25, 0.5, -0.25
for o, r in ((15, 0.18), (22, -0.18)):
    Q0[o + 0], Q0[o + 1], Q0[o + 3] = 0.35, r, 0.87

# Hip roll is stiff enough to steady side-to-side sway (2*(450+50) > m*g*L ≈ 560 Nm/rad).
# Extra damping is safe at dt = 0.005 for these link inertias.
LEG_KP, LEG_KD = [400, 450, 200, 400, 80, 50], [15, 20, 4, 10, 2, 2]
ARM_KP, ARM_KD = [40, 40, 40, 40, 40, 20, 20], [2, 2, 2, 2, 2, 1, 1]
KP = np.array(LEG_KP * 2 + [300, 300, 300] + ARM_KP * 2, float)
KD = np.array(LEG_KD * 2 + [6, 8, 8] + ARM_KD * 2, float)

# Slow integral terms remove sag at the hips, knees and waist pitch.
KI = np.zeros(29);   KI[[0, 6, 3, 9]] = 800.0;  KI[14] = 400.0
ILIM = np.zeros(29); ILIM[[0, 6]] = 60.0; ILIM[[3, 9]] = 90.0; ILIM[14] = 40.0

S = {}

def control(t, s):
    q = np.asarray(s['q'], float)
    com = np.asarray(s['com'], float)
    vc = np.asarray(s['com_vel'], float)
    w = np.asarray(s['gyro'], float)

    if not S or t < S['t'] - 1e-9:            # first call or new episode
        S.update(x0=com[0], y0=com[1], Ix=0.0, I=np.zeros(29))
        S['I'][[3, 9]] = -30.0                 # knee preload (extension = negative), about 0.11 m * 330 N
    S['t'] = t

    # Joint integral terms
    S['I'] = np.clip(S['I'] + KI * (Q0 - q) * DT, -ILIM, ILIM)
    ff = S['I'].copy()

    # Fore-aft balance with the ankles. Positive ankle_pitch torque presses the toes down,
    # which moves the pressure point forward and pushes the COM back.
    # Target: start COM moved 1 cm forward over 1 s (the heel side of the foot is usually shorter).
    ex = com[0] - (S['x0'] + 0.01 * min(t, 1.0))
    S['Ix'] = float(np.clip(S['Ix'] + 0.6 * MG * ex * DT, -50.0, 50.0))
    ux = MG * (2.0 * ex + 0.55 * vc[0]) + S['Ix']        # total for both ankles
    ff[[4, 10]] += np.clip(ux / 2.0, -35.0, 45.0)        # keep the pressure point inside the foot

    # Side-to-side balance: positive ankle_roll torque pushes the body to +y, so use the opposite sign.
    ey = com[1] - S['y0']
    uy = -(400.0 * ey + 150.0 * vc[1])
    ff[[5, 11]] += np.clip(uy / 2.0, -15.0, 15.0)

    # Damp pelvis pitch rate through the hips (positive hip torque pitches the pelvis back).
    ff[[0, 6]] += 8.0 * w[1]

    return {'q_des': Q0.copy(), 'kp': KP.copy(), 'kd': KD.copy(), 'tau_ff': ff}
