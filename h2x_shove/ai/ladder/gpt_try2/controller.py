"""Whole-body balance feedback with a preview of the fixed shove schedule.

The parameter file contains a standing equilibrium, a discrete LQR feedback
matrix, and the finite-horizon feedforward torques for the announced pushes.
Only kinematics are evaluated online; the robot state comes from the observer.
"""
import os
import numpy as np
import mujoco

_folder = os.path.dirname(os.path.abspath(__file__))
with np.load(os.path.join(_folder, 'params.npz')) as _p:
    _reference = _p['q'].copy()
    _gravity = _p['tau'].copy()
    _gain = _p['K'].copy()
    _qadr = _p['qa'].copy()
    _vadr = _p['va'].copy()
    _preview = _p['uff'].copy()

_model = mujoco.MjModel.from_xml_path(
    os.path.join(os.environ['ROBOT_DIR'], 'xmls', 'h2x.xml'))
_data = mujoco.MjData(_model)
_com_jacobian = np.zeros((3, _model.nv))
_error = np.zeros(_model.nv)


def control(t, s):
    # Recover the floating-base translation from observed whole-body COM.
    _data.qpos[:] = _reference
    _data.qpos[:3] = 0.0
    _data.qpos[3:7] = s['quat']
    _data.qpos[_qadr] = s['q']
    _data.qvel[:] = 0.0
    _data.qvel[3:6] = s['gyro']
    _data.qvel[_vadr] = s['dq']
    mujoco.mj_forward(_model, _data)
    _data.qpos[:3] = s['com'] - _data.subtree_com[1]
    mujoco.mj_jacSubtreeCom(_model, _data, _com_jacobian, 1)
    _data.qvel[:3] = s['com_vel'] - _com_jacobian @ _data.qvel

    mujoco.mj_differentiatePos(_model, _error, 1.0,
                              _reference, _data.qpos)
    step = min(len(_preview) - 1, max(0, int(round(t * 200))))
    torque = (_gravity - _gain @ np.r_[_error, _data.qvel]
              + _preview[step])
    return {'q_des': s['q'], 'kp': 0.0, 'kd': 0.0, 'tau_ff': torque}
