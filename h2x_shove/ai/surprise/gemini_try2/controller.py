import os
import numpy as np
import mujoco

_SPEC_ORDER = (
    ["left_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["right_{}_joint".format(n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + ["left_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    + ["right_{}_joint".format(n) for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
)

_HOME = np.array([
    -0.25, 0.0, 0.0, 0.5, -0.25, 0.0,
    -0.25, 0.0, 0.0, 0.5, -0.25, 0.0,
    0.0, 0.0, 0.0,
    0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
    0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0
], dtype=float)

_KP0 = np.array([
    200, 200, 200, 200, 40, 40,
    200, 200, 200, 200, 40, 40,
    150, 150, 150,
    40, 40, 40, 40, 40, 20, 20,
    40, 40, 40, 40, 40, 20, 20
], dtype=float)

_KD0 = np.array([
    4, 4, 4, 4, 2, 2,
    4, 4, 4, 4, 2, 2,
    3, 3, 3,
    2, 2, 2, 2, 2, 1, 1,
    2, 2, 2, 2, 2, 1, 1
], dtype=float)


def _find_robot_xml():
    rdir = os.environ.get("ROBOT_DIR")
    if rdir and os.path.isfile(os.path.join(rdir, "xmls", "h2x.xml")):
        return os.path.join(rdir, "xmls", "h2x.xml")
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "task", "robot", "xmls", "h2x.xml"),
        os.path.join(here, "..", "task", "robot", "xmls", "h2x.xml"),
    ):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError("h2x.xml not found")


class H2XController:
    def __init__(self):
        self.M = mujoco.MjModel.from_xml_path(_find_robot_xml())
        self.d = mujoco.MjData(self.M)
        self.mass = float(np.sum(self.M.body_mass))
        self.lf_site = self.M.site("left_foot").id
        self.rf_site = self.M.site("right_foot").id
        self.lf_body = self.M.body("left_ankle_roll_link").id
        self.rf_body = self.M.body("right_ankle_roll_link").id
        self.Jp_L = np.zeros((3, self.M.nv))
        self.Jp_R = np.zeros((3, self.M.nv))

    def __call__(self, t, s):
        self.d.qpos[0:3] = 0.0
        q = s["quat"]
        qn = float(np.linalg.norm(q))
        self.d.qpos[3:7] = q / qn if qn > 1e-9 else [1.0, 0.0, 0.0, 0.0]
        self.d.qpos[7:36] = s["q"]
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.M, self.d)
        qfrc_grav = self.d.qfrc_bias[6:35].copy()
        self.d.qpos[0:3] = s["com"] - self.d.subtree_com[1]
        mujoco.mj_kinematics(self.M, self.d)

        p_lf = self.d.site_xpos[self.lf_site].copy()
        p_rf = self.d.site_xpos[self.rf_site].copy()
        p_mid = 0.5 * (p_lf + p_rf)

        R = self.d.xmat[1].reshape(3, 3)
        up = float(np.clip((R[2, 2] - 0.5) / 0.5, 0.0, 1.0))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        cy, sy = np.cos(yaw), np.sin(yaw)
        R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        com_rel = R_yaw.T @ (s["com"] - p_mid)
        vel_rel = R_yaw.T @ s["com_vel"]

        x_cp = com_rel[0] + 0.35 * vel_rel[0]
        y_cp = com_rel[1] + 0.35 * vel_rel[1]
        dx_cop = float(np.clip(2.2 * x_cp, -0.115, 0.115))
        alpha_L = float(np.clip(0.5 + 3.0 * y_cp, 0.03, 0.97))
        dy_cop = float(np.clip(1.5 * y_cp, -0.045, 0.045))

        cop_L = p_lf + R_yaw @ np.array([dx_cop, dy_cop, 0.0])
        cop_R = p_rf + R_yaw @ np.array([dx_cop, dy_cop, 0.0])
        self.Jp_L[:] = 0.0
        self.Jp_R[:] = 0.0
        mujoco.mj_jac(self.M, self.d, self.Jp_L, None, cop_L, self.lf_body)
        mujoco.mj_jac(self.M, self.d, self.Jp_R, None, cop_R, self.rf_body)

        Fz = self.mass * 9.81 * up
        tau_ff = (
            up * qfrc_grav
            - self.Jp_L[:, 6:35].T @ np.array([0.0, 0.0, alpha_L * Fz])
            - self.Jp_R[:, 6:35].T @ np.array([0.0, 0.0, (1.0 - alpha_L) * Fz])
        )

        qd = _HOME.copy()
        ap = float(np.clip(1.2 * x_cp, -0.08, 0.08))
        ar = float(np.clip(-0.8 * y_cp, -0.10, 0.10))
        qd[4] += -0.015 + ap
        qd[10] += -0.015 + ap
        qd[5] += ar
        qd[11] += ar

        kp = _KP0.copy()
        kp[4] = 100.0; kp[10] = 100.0; kp[5] = 80.0; kp[11] = 80.0
        kd = _KD0.copy() * 1.5
        kd[15:] = _KD0[15:]
        return {"q_des": qd, "kp": kp, "kd": kd, "tau_ff": tau_ff}


_CTRL = H2XController()


def control(t, s):
    return _CTRL(t, s)
