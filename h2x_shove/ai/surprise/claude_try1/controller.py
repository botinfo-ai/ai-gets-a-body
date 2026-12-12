import os, json
import numpy as np
import mujoco

_D = os.path.dirname(os.path.abspath(__file__))
NAMES = (["left_" + n + "_joint" for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
         + ["right_" + n + "_joint" for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
         + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
         + ["left_" + n + "_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
         + ["right_" + n + "_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")])
HOME = np.zeros(29)
for i in (0, 6): HOME[i] = -0.25; HOME[i + 3] = 0.5; HOME[i + 4] = -0.25
HOME[15] = 0.35; HOME[22] = 0.35; HOME[18] = 0.87; HOME[25] = 0.87; HOME[16] = 0.18; HOME[23] = -0.18

# params: [legkp, legkd, ankkp, ankkd, Kx, Dx, Ky, Dy, Hx, Hy, x0, Wx, Wy]
P = np.array([300., 5., 80., 2., 300., 80., 300., 80., 0.0, 0.0, 0.03, 0.0, 0.0])
_pf = os.path.join(_D, "params.json")
if os.path.isfile(_pf):
    P = np.array(json.load(open(_pf)), dtype=float)

M = mujoco.MjModel.from_xml_path(os.path.join(os.environ.get("ROBOT_DIR", os.path.join(_D, "task", "robot")), "xmls", "h2x.xml"))
Dd = mujoco.MjData(M)
QA = np.array([M.jnt_qposadr[M.joint(n).id] for n in NAMES])
LF = M.body("left_ankle_roll_link").id; RF = M.body("right_ankle_roll_link").id
ST = {}
FT, AP, AE, AR = 9.0, -3.0, 0.0, 0.0

def control(t, s):
    p = P
    q = s["q"]
    if t < 1e-9: ST.clear()
    Dd.qpos[:3] = 0; Dd.qpos[3:7] = s["quat"]; Dd.qpos[QA] = q
    mujoco.mj_kinematics(M, Dd); mujoco.mj_comPos(M, Dd)
    fc = 0.5 * (Dd.xpos[LF] + Dd.xpos[RF])
    e = Dd.subtree_com[1] - fc
    if "e0" not in ST: ST["e0"] = e.copy()
    ex = e[0] - p[10]; ey = e[1] - ST["e0"][1]
    vx, vy = s["com_vel"][0], s["com_vel"][1]
    kp = np.array([p[0]] * 4 + [p[2]] * 2 + [p[0]] * 4 + [p[2]] * 2 + [200.] * 3 + [40.] * 14)
    kd = np.array([p[1]] * 4 + [p[3]] * 2 + [p[1]] * 4 + [p[3]] * 2 + [4.] * 3 + [1.5] * 14)
    qd = HOME.copy()
    cr = p[13] if len(p) > 13 else 0.25
    a = min(1.0, t / 0.8) if t < 7.6 else max(0.0, 1.0 - (t - 7.6) / 1.2)
    cc = 0.25 + (cr - 0.25) * a
    for i in (0, 6): qd[i] = -cc; qd[i + 3] = 2 * cc; qd[i + 4] = -cc
    ff = np.zeros(29)
    ux = p[4] * ex + p[5] * vx      # ankle pitch torque (each)
    uy = p[6] * ey + p[7] * vy
    ff[4] = ff[10] = np.clip(ux, -90, 90)
    ff[5] = ff[11] = np.clip(-uy, -90, 90)
    # hip strategy: lean torso with capture point
    cx = ex + 0.3 * vx; cy = ey + 0.3 * vy
    qd[0] += -p[8] * cx; qd[6] += -p[8] * cx
    qd[14] += p[11] * cx
    qd[1] += p[9] * cy; qd[7] += p[9] * cy
    qd[13] += -p[12] * cy
    w, x, y, z = s["quat"]
    tilt = np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))
    if tilt > FT or ST.get("fall"):
        ST["fall"] = True
        for i in (15, 22):
            qd[i] = AP; qd[i + 3] = AE
            kp[i:i + 4] = 150.
        qd[16] = AR; qd[23] = -AR
    return {"q_des": qd, "kp": kp, "kd": kd, "tau_ff": ff}
