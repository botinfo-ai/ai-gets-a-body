import os
import re
import numpy as np
import mujoco

SPEC_ORDER = (
    ["left_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["right_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + ["left_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    + ["right_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
)
H2X_ACT = [
    (r".*_hip_pitch.*", 200.0, 4.0, 220.0),
    (r".*_hip_roll.*|.*_hip_yaw.*|.*_knee.*", 200.0, 4.0, 248.0),
    (r".*_ankle_pitch.*|.*_ankle_roll.*", 40.0, 2.0, 100.0),
    (r"waist_yaw.*", 150.0, 3.0, 111.0),
    (r"waist_roll.*|waist_pitch.*", 150.0, 3.0, 180.0),
    (r".*_shoulder_pitch.*", 40.0, 2.0, 111.0),
    (r".*_shoulder_roll.*|.*_shoulder_yaw.*|.*_elbow.*|.*_wrist_roll.*", 40.0, 2.0, 53.7),
    (r".*_wrist_pitch.*|.*_wrist_yaw.*", 20.0, 1.0, 24.8),
]
H2X_HOME = {
    r".*_hip_pitch_joint": -0.25,
    r".*_knee_joint": 0.5,
    r".*_ankle_pitch_joint": -0.25,
    r".*_shoulder_pitch_joint": 0.35,
    r".*_elbow_joint": 0.87,
    r"left_shoulder_roll_joint": 0.18,
    r"right_shoulder_roll_joint": -0.18,
}


def _gain(name, k):
    hit = [a for a in H2X_ACT if re.fullmatch(a[0], name)]
    return hit[0][k]


KP0 = np.array([_gain(n, 1) for n in SPEC_ORDER])
KD0 = np.array([_gain(n, 2) for n in SPEC_ORDER])
HOME = np.array([next((v for p, v in H2X_HOME.items() if re.fullmatch(p, n)), 0.0) for n in SPEC_ORDER])


def _build_model():
    rdir = os.environ.get("ROBOT_DIR")
    if not rdir:
        rdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task", "robot")
    spec = mujoco.MjSpec.from_file(os.path.join(rdir, "xmls", "h2x.xml"))
    spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = 0.005, 10, 20
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    joints = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for jn in joints:
        spec.joint(jn).armature = 0.01
    M = spec.compile()
    jid = [M.joint(n).id for n in SPEC_ORDER]
    qa = np.array([M.jnt_qposadr[j] for j in jid])
    va = np.array([M.jnt_dofadr[j] for j in jid])
    return M, mujoco.MjData(M), qa, va


_M, _D, _QA, _VA = _build_model()
_GID_L = _M.geom("left_foot5_collision").id
_GID_R = _M.geom("right_foot5_collision").id
_MASS = float(_M.body_subtreemass[1])
_JACP_L = np.zeros((3, _M.nv))
_JACR_L = np.zeros((3, _M.nv))
_JACP_R = np.zeros((3, _M.nv))
_JACR_R = np.zeros((3, _M.nv))

_SHOVES = [
    (1.0, 0.2,  60.0,   0.0),
    (1.8, 0.2, 100.0, 180.0),
    (2.6, 0.2, 140.0,  90.0),
    (3.4, 0.2, 180.0, 270.0),
    (4.2, 0.2, 220.0,   0.0),
    (5.0, 0.2, 260.0, 180.0),
    (5.8, 0.2, 300.0,  90.0),
    (6.6, 0.2, 340.0, 270.0),
]

# Optimized parameters (evolutionary search over 0.80x..1.40x shove ladder)
_OMEGA_X = 3.4733
_OMEGA_Y = 3.4889
_ALPHA_X = 1.1238
_ALPHA_Y = 1.0895
_CROUCH = 0.1384
_K_FX_P, _K_FX_D = 434.3190, 156.6522
_K_FY_P, _K_FY_D = 348.9725, 140.1675
_K_COPX_P, _K_COPX_D = 1.6391, 0.6873
_K_COPY_P, _K_COPY_D = 1.8249, 0.7018
_K_AP_P, _K_AP_D = 1.3359, 0.5595
_K_AR_P, _K_AR_D = 1.4938, 0.5314
_KP_ANKLE, _KP_LEG = 62.2839, 233.3807
_K_FF_X, _K_FF_Y = -0.0182, -0.0191

_DT = 0.005
_T_GRID = np.arange(3000) * _DT
_F_EXT = np.zeros((len(_T_GRID), 2))
for _ts, _dur, _fn, _deg in _SHOVES:
    _rad = np.radians(_deg)
    _k0 = int(round(_ts / _DT))
    _k1 = _k0 + int(round(_dur / _DT))
    _F_EXT[_k0:_k1, 0] = _fn * np.cos(_rad)
    _F_EXT[_k0:_k1, 1] = _fn * np.sin(_rad)

_DIFF = _T_GRID[:, None] - _T_GRID[None, :]
_ABS_DIFF = np.abs(_DIFF)
_SGN_DIFF = np.sign(_DIFF)
_EX_X = np.exp(-_OMEGA_X * _ABS_DIFF) * _DT
_EX_Y = np.exp(-_OMEGA_Y * _ABS_DIFF) * _DT
_POS_X = (-0.5 / _OMEGA_X * _EX_X) @ ((_ALPHA_X / _MASS) * _F_EXT[:, 0])
_VEL_X = (0.5 * _SGN_DIFF * _EX_X) @ ((_ALPHA_X / _MASS) * _F_EXT[:, 0])
_POS_Y = (-0.5 / _OMEGA_Y * _EX_Y) @ ((_ALPHA_Y / _MASS) * _F_EXT[:, 1])
_VEL_Y = (0.5 * _SGN_DIFF * _EX_Y) @ ((_ALPHA_Y / _MASS) * _F_EXT[:, 1])

_KP = KP0.copy()
_KD = KD0.copy()
_KP[[4, 5, 10, 11]] = _KP_ANKLE
_KD[[4, 5, 10, 11]] = 2.5
_KP[[0, 1, 3, 6, 7, 9]] = _KP_LEG
_KD[[0, 1, 3, 6, 7, 9]] = 4.5


def control(t, s):
    k = min(len(_T_GRID) - 1, max(0, int(round(t / _DT))))
    _D.qpos[0:3] = 0.0
    _D.qpos[3:7] = s["quat"]
    _D.qpos[_QA] = s["q"]
    _D.qvel[:] = 0.0
    mujoco.mj_forward(_M, _D)

    pelvis_pos = s["com"] - _D.subtree_com[1]
    pL = _D.geom_xpos[_GID_L] + pelvis_pos
    pR = _D.geom_xpos[_GID_R] + pelvis_pos
    cx, cy, _ = s["com"]
    vx, vy, _ = s["com_vel"]

    s_crouch = min(1.0, t / 0.5) * (1.0 - max(0.0, (t - 8.2) / 1.2))
    c = _CROUCH * max(0.0, s_crouch)

    mid = 0.5 * (pL + pR)
    base_x = 0.5 * mid[0] + 0.5 * 0.02
    base_y = 0.5 * mid[1]
    tx = base_x + _POS_X[k]
    ty = base_y + _POS_Y[k]
    ex = cx - tx
    ey = cy - ty
    evx = vx - _VEL_X[k]
    evy = vy - _VEL_Y[k]

    Fx_nom = _MASS * (_OMEGA_X ** 2) * _POS_X[k] - _K_FF_X * _F_EXT[k, 0]
    Fy_nom = _MASS * (_OMEGA_Y ** 2) * _POS_Y[k] - _K_FF_Y * _F_EXT[k, 1]
    Fx = np.clip(Fx_nom - _K_FX_P * ex - _K_FX_D * evx, -340.0, 340.0)
    Fy = np.clip(Fy_nom - _K_FY_P * ey - _K_FY_D * evy, -340.0, 340.0)
    fg = _MASS * 9.81

    dy = pL[1] - pR[1]
    cop_x_des = base_x + np.clip(_K_COPX_P * ex + _K_COPX_D * evx, -0.11, 0.135)
    cop_y_des = base_y + np.clip(_K_COPY_P * ey + _K_COPY_D * evy, -0.175, 0.175)

    alpha = np.clip((cop_y_des - pR[1]) / dy, 0.05, 0.95) if abs(dy) > 1e-3 else 0.5
    FzL = alpha * fg
    FzR = (1.0 - alpha) * fg

    cop_y_split = alpha * pL[1] + (1.0 - alpha) * pR[1]
    rem_y = np.clip(cop_y_des - cop_y_split, -0.045, 0.045)

    MyL = np.clip((pL[0] - cop_x_des) * FzL, -0.135 * FzL, 0.105 * FzL)
    MyR = np.clip((pR[0] - cop_x_des) * FzR, -0.135 * FzR, 0.105 * FzR)
    MxL = np.clip(rem_y * FzL, -0.05 * FzL, 0.05 * FzL)
    MxR = np.clip(rem_y * FzR, -0.05 * FzR, 0.05 * FzR)

    WL = np.array([alpha * Fx, alpha * Fy, FzL, MxL, MyL, 0.0])
    WR = np.array([(1.0 - alpha) * Fx, (1.0 - alpha) * Fy, FzR, MxR, MyR, 0.0])

    mujoco.mj_jacGeom(_M, _D, _JACP_L, _JACR_L, _GID_L)
    mujoco.mj_jacGeom(_M, _D, _JACP_R, _JACR_R, _GID_R)
    JL = np.vstack([_JACP_L, _JACR_L])[:, _VA]
    JR = np.vstack([_JACP_R, _JACR_R])[:, _VA]
    tau_ff = _D.qfrc_bias[_VA] - JL.T @ WL - JR.T @ WR

    q_des = HOME.copy()
    q_des[[0, 6]] -= c
    q_des[[3, 9]] += 2.0 * c
    q_des[[4, 10]] -= c

    h_leg = 0.86 - 0.18 * c
    lean_ap = -_POS_X[k] / h_leg
    lean_ar = +_POS_Y[k] / h_leg
    q_des[[4, 10]] += lean_ap + _K_AP_P * ex + _K_AP_D * evx
    q_des[[0, 6]] += -lean_ap
    q_des[[5, 11]] += lean_ar - _K_AR_P * ey - _K_AR_D * evy
    q_des[[1, 7]] += -lean_ar

    return {"q_des": q_des, "kp": _KP, "kd": _KD, "tau_ff": tau_ff}
