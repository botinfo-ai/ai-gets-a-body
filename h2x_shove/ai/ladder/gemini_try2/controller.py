import os
import numpy as np
import mujoco

SPEC_ORDER = (
    ["left_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["right_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + ["left_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    + ["right_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
)

HOME = np.array([
    -0.25, 0.0, 0.0, 0.5, -0.25, 0.0,
    -0.25, 0.0, 0.0, 0.5, -0.25, 0.0,
    0.0, 0.0, 0.0,
    0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
    0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
], dtype=float)

BASE_KP = np.array([
    260.0, 260.0, 200.0, 300.0, 130.0, 110.0,
    260.0, 260.0, 200.0, 300.0, 130.0, 110.0,
    180.0, 220.0, 220.0,
    60.0, 60.0, 40.0, 50.0, 40.0, 20.0, 20.0,
    60.0, 60.0, 40.0, 50.0, 40.0, 20.0, 20.0,
], dtype=float)

BASE_KD = np.array([
    7.5, 7.5, 4.5, 8.5, 4.0, 3.5,
    7.5, 7.5, 4.5, 8.5, 4.0, 3.5,
    5.0, 6.0, 6.0,
    2.5, 2.5, 2.0, 2.0, 2.0, 1.0, 1.0,
    2.5, 2.5, 2.0, 2.0, 2.0, 1.0, 1.0,
], dtype=float)

SHOVE_DIRS = np.array([
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
], dtype=float)

SHOVE_TIMES = np.array([1.0, 1.8, 2.6, 3.4, 4.2, 5.0, 5.8, 6.6], dtype=float)

VEC = np.array([0.013522883114174562, 0.0034770003616202095, 0.09131174459902511, 0.039018666442745646, 0.07476006012411722, 0.09169303646507762, 0.12532568976631966, 0.21153834396014362, 0.04293359268332844, 0.08010170599707353, 0.041947043514313394, 0.11064954550485905, 0.13198292297981584, 0.04842272489506696, 0.10313621527746808, 0.11961686027101928, 0.24693434354755553, 0.3558901682420521, 0.29096451856007527, 0.29407660646211325, 0.24913756011704183, 0.30726136463403303, 0.23397211882206873, 0.20186593698921326, 0.04752133753264547, 0.1592907938702946, 0.18919668686980107, 0.1466277799782465, 0.11321314124845282, 0.13126879653286544, 0.22729837446945184, 0.1473180418885901, 1.1777770763751025, 0.6654812377988693, 1.173018714110149, 0.2249223205866614, 0.8886438710578062, 0.4877938993140946, 0.7730155511603478, 0.15195321370549822, 0.8342475831631327, 0.3835105691301407, 0.16540231446409231, -0.23632673671633653, 0.013674869447097525, -0.17738558297486537, 0.9379831611749924, 0.8419658861299928, -0.10586418910540064, 1.3643699191964216], dtype=float)

AMPS = np.clip(VEC[0:8], -0.05, 0.45)
SHIFTS = np.clip(VEC[8:16], -0.15, 0.22)
W_PRE = np.clip(VEC[16:24], 0.06, 0.55)
W_POST = np.clip(VEC[24:32], 0.05, 0.45)
(
    _KX, _KVX, _KPX, _KDX,
    _KY, _KVY, _KPY, _KDY,
    _KAR, _KHR, _KKD,
    _KWP_FB, _KWR_FB, _KAP_FB, _KARMS_FB,
    _BASE_BLEND, _DKNEE, _KP_SCALE,
) = VEC[32:50]

KX = max(0.2, float(_KX))
KVX = max(0.05, float(_KVX))
KPX = max(0.1, float(_KPX))
KDX = max(0.02, float(_KDX))
KY = max(0.2, float(_KY))
KVY = max(0.05, float(_KVY))
KPY = max(0.1, float(_KPY))
KDY = max(0.02, float(_KDY))
KAR = float(np.clip(_KAR, 0.05, 1.5))
KHR = float(np.clip(_KHR, 0.05, 1.5))
KKD = float(np.clip(_KKD, 0.0, 1.2))
KWP_FB = float(_KWP_FB)
KWR_FB = float(_KWR_FB)
KAP_FB = float(_KAP_FB)
KARMS_FB = float(_KARMS_FB)
BASE_BLEND = float(np.clip(_BASE_BLEND, 0.0, 0.95))
DKNEE = float(np.clip(_DKNEE, -0.12, 0.35))
KP_S = float(np.clip(_KP_SCALE, 0.65, 1.45))
KP = BASE_KP * KP_S
KD = BASE_KD * np.sqrt(KP_S)


def _init_kinematics():
    rdir = os.environ.get("ROBOT_DIR")
    if not rdir:
        rdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task", "robot")
    xml_path = os.path.join(rdir, "xmls", "h2x.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    qa = np.array([model.jnt_qposadr[model.joint(n).id] for n in SPEC_ORDER], dtype=int)
    lf_id = model.geom("left_foot5_collision").id
    rf_id = model.geom("right_foot5_collision").id
    return model, data, qa, lf_id, rf_id


_M, _D, _QA, _LF_ID, _RF_ID = _init_kinematics()
_T_PKS = SHOVE_TIMES + SHIFTS


def control(t, s):
    _D.qpos[0:3] = 0.0
    _D.qpos[3:7] = s["quat"]
    _D.qpos[_QA] = s["q"]
    mujoco.mj_kinematics(_M, _D)
    mujoco.mj_comPos(_M, _D)
    _D.qpos[0:3] = s["com"] - _D.subtree_com[1]
    mujoco.mj_kinematics(_M, _D)

    pL = _D.geom_xpos[_LF_ID]
    pR = _D.geom_xpos[_RF_ID]
    wL = np.exp(-max(0.0, pL[2] - 0.025) / 0.03)
    wR = np.exp(-max(0.0, pR[2] - 0.025) / 0.03)
    base_xy = (wL * pL[:2] + wR * pR[:2]) / (wL + wR + 1e-6)

    w, x, y, z = s["quat"]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    wx, wy, wz = s["gyro"]
    cx, cy, cz = s["com"]
    vx_w, vy_w, vz = s["com_vel"]

    ws = np.where(t <= _T_PKS, W_PRE, W_POST)
    taus = (t - _T_PKS) / ws
    mask = np.abs(taus) < 3.6
    dx_des = 0.0
    dy_des = 0.0
    vx_des = 0.0
    vy_des = 0.0
    if np.any(mask):
        tm = taus[mask]
        wm = ws[mask]
        am = AMPS[mask]
        dm = SHOVE_DIRS[mask]
        wb = np.exp(-0.5 * tm * tm)
        dwb = (-tm / wm) * wb
        dx_des = -float(np.sum(am * dm[:, 0] * wb))
        dy_des = -float(np.sum(am * dm[:, 1] * wb))
        vx_des = -float(np.sum(am * dm[:, 0] * dwb))
        vy_des = -float(np.sum(am * dm[:, 1] * dwb))

    xref = BASE_BLEND * base_xy[0] + (1.0 - BASE_BLEND) * 0.020 + dx_des
    yref = BASE_BLEND * base_xy[1] + dy_des

    cyaw, syaw = np.cos(yaw), np.sin(yaw)
    ex = cyaw * (cx - xref) + syaw * (cy - yref)
    ey = -syaw * (cx - xref) + cyaw * (cy - yref)
    evx = cyaw * (vx_w - vx_des) + syaw * (vy_w - vy_des)
    evy = -syaw * (vx_w - vx_des) + cyaw * (vy_w - vy_des)

    w_crouch = min(1.0, max(0.0, (t - 0.15) / 0.5)) * min(1.0, max(0.0, (8.6 - t) / 1.0))
    kn = 0.50 + DKNEE * w_crouch

    dth_x = np.clip(-dx_des / 0.82, -0.32, 0.32)
    dth_y = np.clip(-dy_des / 0.76, -0.32, 0.32)

    qd = HOME.copy()
    qd[[3, 9]] = kn
    qd[[0, 6]] = -0.5 * kn - dth_x
    qd[[4, 10]] = -0.5 * kn + dth_x
    qd[[1, 7]] += dth_y
    qd[[5, 11]] -= dth_y

    ux = KX * ex + KVX * evx + KPX * pitch + KDX * wy
    uy = KY * ey + KVY * evy + KPY * roll + KDY * wx

    qd[[4, 10]] += ux
    qd[[5, 11]] += -KAR * uy
    qd[[1, 7]] += KHR * uy
    qd[3] += -KKD * uy
    qd[9] += KKD * uy

    qd[14] = np.clip(1.2 * dx_des + KWP_FB * ux, -0.32, 0.38)
    qd[13] = np.clip(-1.2 * dy_des + KWR_FB * uy, -0.38, 0.38)
    qd[[15, 22]] = 0.35 + np.clip(-2.5 * dx_des + KAP_FB * ux, -1.2, 1.1)
    qd[16] = 0.18 + np.clip(KARMS_FB * uy, -0.35, 1.2)
    qd[23] = -0.18 + np.clip(KARMS_FB * uy, -1.2, 0.35)

    qd[[2, 8]] = np.clip(0.45 * yaw + 0.14 * wz, -0.3, 0.3)
    qd[12] = np.clip(-0.45 * yaw - 0.14 * wz, -0.35, 0.35)
    return {"q_des": qd, "kp": KP, "kd": KD}
