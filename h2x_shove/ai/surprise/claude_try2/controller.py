import os, json
import numpy as np
import mujoco

P = dict(kpl=200.0, kdl=4.0, kpa=40.0, kda=2.0, kx=600.0, ky=600.0, hx=0.0, hy=0.0, wx=0.0, ry=0.0, sp=0.0, spa=1.0, wy=0.0, ay=0.0, kvx=0.0, kvy=0.0,
         kpw=150.0, kdw=3.0, crouch=0.0, om=3.4, x0=0.0, amax=95.0, ax=0.0)
_pf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")
if os.path.exists(_pf):
    P.update(json.load(open(_pf)))
if os.environ.get("CPARAMS"):
    P.update(json.loads(os.environ["CPARAMS"]))

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
NAMES = (["left_%s_joint" % n for n in LEG] + ["right_%s_joint" % n for n in LEG]
         + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
         + ["left_%s_joint" % n for n in ARM] + ["right_%s_joint" % n for n in ARM])
_rd = os.environ.get("ROBOT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "task", "robot")
M = mujoco.MjModel.from_xml_path(os.path.join(_rd, "xmls", "h2x.xml"))
D = mujoco.MjData(M)
QA = np.array([M.jnt_qposadr[M.joint(n).id] for n in NAMES])
SL, SR = M.site("left_foot").id, M.site("right_foot").id

HOME = np.zeros(29)
for o in (0, 6):
    HOME[o + 0], HOME[o + 3], HOME[o + 4] = -0.25, 0.5, -0.25
HOME[15], HOME[18], HOME[16] = 0.35, 0.87, 0.18
HOME[22], HOME[25], HOME[23] = 0.35, 0.87, -0.18

KP = np.array([200, 200, 200, 200, 40, 40] * 2 + [150] * 3 + [40, 40, 40, 40, 40, 20, 20] * 2, float)
KD = np.array([4, 4, 4, 4, 2, 2] * 2 + [3] * 3 + [2, 2, 2, 2, 2, 1, 1] * 2, float)


def control(t, s):
    p = P
    q = np.asarray(s["q"], float)
    D.qpos[0:3] = 0.0
    D.qpos[3:7] = s["quat"]
    D.qpos[QA] = q
    mujoco.mj_kinematics(M, D)
    mujoco.mj_comPos(M, D)
    com = D.subtree_com[1]
    fc = 0.5 * (D.site_xpos[SL] + D.site_xpos[SR])
    v = np.asarray(s["com_vel"], float)
    ex = com[0] - fc[0] + v[0] / p["om"] - p["x0"]
    ey = com[1] - fc[1] + v[1] / p["om"]
    qd = HOME.copy()
    c = p["crouch"]
    for o in (0, 6):
        qd[o + 0] -= c; qd[o + 3] += 2 * c; qd[o + 4] -= c
    r_ = min(t / 0.7, 1.0) * p["sp"]
    qd[1] += r_; qd[7] -= r_; qd[5] -= r_ * p["spa"]; qd[11] += r_ * p["spa"]
    kp, kd = KP.copy(), KD.copy()
    for o in (0, 6):
        kp[o:o + 4] = p["kpl"]; kd[o:o + 4] = p["kdl"]
        kp[o + 4:o + 6] = p["kpa"]; kd[o + 4:o + 6] = p["kda"]
    kp[12:15] = p["kpw"]; kd[12:15] = p["kdw"]
    ff = np.zeros(29)
    a = p["amax"]
    tx = float(np.clip(p["kx"] * ex + p["kvx"] * v[0], -a, a))
    ty = float(np.clip(p["ky"] * ey + p["kvy"] * v[1], -a, a))
    hx = float(np.clip(p["hx"] * ex, -0.6, 0.6))
    hy = float(np.clip(p["hy"] * ey, -0.3, 0.3))
    for o in (0, 6):
        ff[o + 4] = tx
        ff[o + 5] = -ty
        qd[o + 0] -= hx
    qd[14] += float(np.clip(p["wx"] * ex, -0.5, 0.5))
    qd[13] += float(np.clip(p["wy"] * ey, -0.4, 0.4))
    ry = float(np.clip(p["ry"] * ey, -0.3, 0.3))
    for o in (0, 6):
        qd[o + 1] += ry + hy * (1 if o == 0 else -1)
    ay = float(np.clip(p["ay"] * ey, -1.2, 1.2))
    qd[16] += max(ay, 0.0) + 0.0; qd[23] += min(ay, 0.0)
    # arms: swing with the push for angular momentum
    qd[15] -= float(np.clip(p["ax"] * ex, -1.0, 1.0)); qd[22] -= float(np.clip(p["ax"] * ex, -1.0, 1.0))
    return {"q_des": qd, "kp": kp, "kd": kd, "tau_ff": ff}
