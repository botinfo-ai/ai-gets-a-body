import os, json, re
import numpy as np
import mujoco

_D = os.path.dirname(os.path.abspath(__file__))
NAMES = (["left_%s_joint" % n for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
         + ["right_%s_joint" % n for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
         + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
         + ["left_%s_joint" % n for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
         + ["right_%s_joint" % n for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")])
HOME = np.zeros(29)
for i in (0, 6): HOME[i] = -0.25; HOME[i + 3] = 0.5; HOME[i + 4] = -0.25
HOME[15] = 0.35; HOME[22] = 0.35; HOME[18] = 0.87; HOME[25] = 0.87; HOME[16] = 0.18; HOME[23] = -0.18
KP = np.array([200.0] * 4 + [40, 40] + [200.0] * 4 + [40, 40] + [150] * 3 + ([40] * 5 + [20, 20]) * 2, float)
KD = np.array([4.0] * 4 + [2, 2] + [4.0] * 4 + [2, 2] + [3] * 3 + ([2] * 5 + [1, 1]) * 2, float)

SH = [(1.0, 60, 0), (1.8, 100, 180), (2.6, 140, 90), (3.4, 180, 270), (4.2, 220, 0), (5.0, 260, 180), (5.8, 300, 90), (6.6, 340, 270)]
# params: gains (10) + per-shove (amp, lead) (16)
P0 = {"g": [600.0, 200.0, 600.0, 200.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
      "amp": [0.0] * 8, "lead": [0.3] * 8}
P = dict(P0)
try:
    with open(os.path.join(_D, "params.json")) as f:
        P.update(json.load(f))
except Exception:
    pass

_M = mujoco.MjModel.from_xml_path(os.path.join(os.environ.get("ROBOT_DIR", os.path.join(_D, "..", "task", "robot")), "xmls", "h2x.xml"))
_d = mujoco.MjData(_M)
_qa = np.array([_M.jnt_qposadr[_M.joint(n).id] for n in NAMES])
_feet = [i for i in range(_M.ngeom) if _M.geom(i).name and re.match(r"^(left|right)_foot[1-5]_collision$", _M.geom(i).name)]
_ref0 = [None]

def rel_com(s):
    _d.qpos[0:3] = 0
    _d.qpos[3:7] = s["quat"]
    _d.qpos[_qa] = s["q"]
    mujoco.mj_kinematics(_M, _d)
    mujoco.mj_comPos(_M, _d)
    return _d.subtree_com[1] - _d.geom_xpos[_feet].mean(axis=0)

def control(t, s):
    g = P["g"]
    r = rel_com(s)
    if _ref0[0] is None:
        _ref0[0] = r[:2].copy()
    ref = np.array([g[8], g[9]])
    for i, (ts, f, deg) in enumerate(SH):
        a = np.radians(deg)
        dirv = np.array([np.cos(a), np.sin(a)])
        if ts - P["lead"][i] <= t < ts + 0.05:
            ref = ref - P["amp"][i] * dirv
    v = s["com_vel"]
    ex = r[0] - ref[0]; ey = r[1] - ref[1]
    w = 3.3
    q = HOME.copy(); ff = np.zeros(29)
    kp = KP.copy(); kd = KD.copy()
    kp[[4, 5, 10, 11]] *= g[6]; kd[[4, 5, 10, 11]] *= g[7]
    tp = float(np.clip(g[0] * ex + g[1] * v[0], -95, 95))
    tr = float(np.clip(-(g[2] * ey + g[3] * v[1]), -95, 95))
    ff[[4, 10]] = tp; ff[[5, 11]] = tr
    cx = ex + v[0] / w; cy = ey + v[1] / w
    hp = float(np.clip(g[4] * cx, -0.8, 0.8)); hr = float(np.clip(g[5] * cy, -0.5, 0.5))
    q[14] += hp          # waist pitch
    q[13] += hr          # waist roll
    return {"q_des": q, "kp": kp, "kd": kd, "tau_ff": ff}
