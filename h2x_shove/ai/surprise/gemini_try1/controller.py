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
H2X_FOOT = re.compile(r"^(left|right)_foot[1-5]_collision$")


def _gain(name: str, k: int) -> float:
    hit = [a for a in H2X_ACT if re.fullmatch(a[0], name)]
    return hit[0][k]


KP0 = np.array([_gain(n, 1) for n in SPEC_ORDER])
KD0 = np.array([_gain(n, 2) for n in SPEC_ORDER])
HOME = np.array([next((v for p, v in H2X_HOME.items() if re.fullmatch(p, n)), 0.0) for n in SPEC_ORDER])


def _load_model():
    rdir = os.environ.get("ROBOT_DIR")
    if not rdir:
        rdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task", "robot")
    spec = mujoco.MjSpec.from_file(os.path.join(rdir, "xmls", "h2x.xml"))
    spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = 0.005, 10, 20
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for g in spec.geoms:
        if g.name and g.name.endswith("_collision"):
            g.contype, g.conaffinity = 1, 1
            if H2X_FOOT.match(g.name):
                g.condim, g.priority, g.friction = 3, 1, [0.6, 0.005, 0.0001]
            else:
                g.condim = 1
    joints = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for jn in joints:
        spec.joint(jn).armature = 0.01
    return spec.compile()


class Controller:
    def __init__(self):
        self.M = _load_model()
        self.d = mujoco.MjData(self.M)
        jid = [self.M.joint(n).id for n in SPEC_ORDER]
        self.qa = np.array([self.M.jnt_qposadr[j] for j in jid])
        self.va = np.array([self.M.jnt_dofadr[j] for j in jid])
        self.lf_site = self.M.site("left_foot").id
        self.rf_site = self.M.site("right_foot").id
        self.jacp_L = np.zeros((3, self.M.nv))
        self.jacr_L = np.zeros((3, self.M.nv))
        self.jacp_R = np.zeros((3, self.M.nv))
        self.jacr_R = np.zeros((3, self.M.nv))
        self.q_nom = HOME.copy()
        self.kp = KP0.copy()
        self.kd = KD0.copy()
        self.kp[0:12] = [80, 100, 80, 120, 30, 30] * 2
        self.kd[0:12] = [6, 6, 5, 8, 3, 3] * 2
        self.kp[12:15] = [150, 180, 180]
        self.kd[12:15] = [6, 8, 8]
        self.kd[15:29] = KD0[15:29] * 1.5
        self.com_z_nom = 0.91

    def step(self, t: float, s: dict) -> dict:
        M, d = self.M, self.d
        d.qpos[0:3] = 0.0
        d.qpos[3:7] = s["quat"]
        d.qpos[self.qa] = s["q"]
        d.qvel[0:3] = 0.0
        d.qvel[3:6] = s["gyro"]
        d.qvel[self.va] = s["dq"]
        mujoco.mj_kinematics(M, d)
        mujoco.mj_comPos(M, d)
        mujoco.mj_subtreeVel(M, d)
        d.qpos[0:3] = s["com"] - d.subtree_com[1]
        d.qvel[0:3] = s["com_vel"] - d.subtree_linvel[1]
        mujoco.mj_forward(M, d)

        mujoco.mj_jacSite(M, d, self.jacp_L, self.jacr_L, self.lf_site)
        mujoco.mj_jacSite(M, d, self.jacp_R, self.jacr_R, self.rf_site)
        J_L = np.vstack([self.jacp_L, self.jacr_L])
        J_R = np.vstack([self.jacp_R, self.jacr_R])

        p_L = d.site_xpos[self.lf_site]
        p_R = d.site_xpos[self.rf_site]
        p_mid = 0.5 * (p_L + p_R)

        com = s["com"]
        vcom = s["com_vel"]

        R = d.xmat[1].reshape(3, 3)
        skew = 0.5 * (R.T - R)
        err_world = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        err_body = R.T @ err_world
        omega_body = s["gyro"]

        fx = 250.0 * (p_mid[0] - com[0]) - 110.0 * vcom[0]
        fy = 250.0 * (p_mid[1] - com[1]) - 110.0 * vcom[1]
        fz = 400.0 * (self.com_z_nom - com[2]) - 80.0 * vcom[2]
        F_net = np.array([fx, fy, fz])

        tx_b = 120.0 * err_body[0] - 12.0 * omega_body[0]
        ty_b = 120.0 * err_body[1] - 12.0 * omega_body[1]
        tz_b = 80.0 * err_body[2] - 8.0 * omega_body[2]

        r_com_pelvis = com - d.qpos[0:3]
        tau_from_F_world = np.cross(r_com_pelvis, F_net)
        W_des = d.qfrc_bias[0:6] + np.concatenate([F_net, R.T @ tau_from_F_world + np.array([tx_b, ty_b, tz_b])])

        A = np.hstack([J_L[:, 0:6].T, J_R[:, 0:6].T])
        W_eq = np.diag([1.0, 1.0, 4.0, 8.0, 8.0, 4.0])
        reg = np.diag([1e-3, 1e-3, 1e-4, 5e-2, 2e-2, 5e-2] * 2)
        AW = W_eq @ A
        W_feet = np.linalg.solve(AW.T @ AW + reg, AW.T @ (W_eq @ W_des))
        W_L, W_R = W_feet[0:6], W_feet[6:12]

        for W in (W_L, W_R):
            W[2] = max(0.0, W[2])
            fmax = 0.55 * W[2]
            W[0] = np.clip(W[0], -fmax, fmax)
            W[1] = np.clip(W[1], -fmax, fmax)
            W[3] = np.clip(W[3], -0.045 * W[2], 0.045 * W[2])
            W[4] = np.clip(W[4], -0.11 * W[2], 0.11 * W[2])
            W[5] = np.clip(W[5], -0.05 * W[2], 0.05 * W[2])

        tau_ff = d.qfrc_bias[self.va] - J_L[:, self.va].T @ W_L - J_R[:, self.va].T @ W_R
        return {"q_des": self.q_nom, "kp": self.kp, "kd": self.kd, "tau_ff": tau_ff}


_CTRL = Controller()


def control(t: float, s: dict) -> dict:
    return _CTRL.step(t, s)
