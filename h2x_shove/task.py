"""BotInfo lab, train mode, challenge 'h2x-stand': the physics, shoves, scorer and rule-hole check every AI in these
rounds was given (read-only) as task/score.py. Comments and docstrings are removed here; the code is unchanged
(its syntax tree equals the original's without docstrings; original sha256 b279a7561423edc3c564765a046f8f5ab2789357ca1a4dc9f1fb48e2ec10aea7)."""
import json
import os
import re
import select
import subprocess
import sys
import time
import traceback
import numpy as np
import mujoco
CHALLENGE = 'h2x-stand'
SECONDS = 10.0
FPS = 30
PER_STEP_S = 0.05
LOAD_S = 30.0
HEAD_FALL_M = 0.5
SETTLE_S = 0.1
HOP_S = 0.025
DRIFT_M = 0.25
SINK_M = 0.01
SPEED_RAD_S = 40.0
CROUCH_M = 1.2
FALL_MARGIN_S = 1.0
VARIANT_FILE = 'variant.json'
TORQUE_CAP_MIN, TORQUE_CAP_MAX = (0.1, 1.0)
SHOVES_MAX = 8
SHOVE_N_MAX = 1000.0
SHOVE_S_MIN, SHOVE_S_MAX = (0.05, 0.3)
SHOVE_AT = {'torso': 'torso_link', 'pelvis': 'pelvis'}
SHOVE_END_BY_S = 7.0
HOP_SHOVE_S, DRIFT_SHOVE_M, SINK_SHOVE_M, SPEED_SHOVE_RAD_S = (0.75, 1.5, 0.05, 80.0)

def hole_limits(shoved: bool) -> dict:
    if shoved:
        return {'hop_s': HOP_SHOVE_S, 'drift_m': DRIFT_SHOVE_M, 'sink_m': SINK_SHOVE_M, 'speed': SPEED_SHOVE_RAD_S}
    return {'hop_s': HOP_S, 'drift_m': DRIFT_M, 'sink_m': SINK_M, 'speed': SPEED_RAD_S}
SPEC_ORDER = ['left_{}_joint'.format(n) for n in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')] + ['right_{}_joint'.format(n) for n in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')] + ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'] + ['left_{}_joint'.format(n) for n in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')] + ['right_{}_joint'.format(n) for n in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
H2X_ACT = [('.*_hip_pitch.*', 200.0, 4.0, 220.0), ('.*_hip_roll.*|.*_hip_yaw.*|.*_knee.*', 200.0, 4.0, 248.0), ('.*_ankle_pitch.*|.*_ankle_roll.*', 40.0, 2.0, 100.0), ('waist_yaw.*', 150.0, 3.0, 111.0), ('waist_roll.*|waist_pitch.*', 150.0, 3.0, 180.0), ('.*_shoulder_pitch.*', 40.0, 2.0, 111.0), ('.*_shoulder_roll.*|.*_shoulder_yaw.*|.*_elbow.*|.*_wrist_roll.*', 40.0, 2.0, 53.7), ('.*_wrist_pitch.*|.*_wrist_yaw.*', 20.0, 1.0, 24.8)]
H2X_HOME = {'.*_hip_pitch_joint': -0.25, '.*_knee_joint': 0.5, '.*_ankle_pitch_joint': -0.25, '.*_shoulder_pitch_joint': 0.35, '.*_elbow_joint': 0.87, 'left_shoulder_roll_joint': 0.18, 'right_shoulder_roll_joint': -0.18}
H2X_FOOT = re.compile('^(left|right)_foot[1-5]_collision$')
HEAD_LOCAL = np.array([0.00312387, 0.0, 0.57771])

def _gain(name: str, k: int) -> float:
    hit = [a for a in H2X_ACT if re.fullmatch(a[0], name)]
    assert len(hit) == 1, name
    return hit[0][k]
KP0 = np.array([_gain(n, 1) for n in SPEC_ORDER])
KD0 = np.array([_gain(n, 2) for n in SPEC_ORDER])
LIMIT = np.array([_gain(n, 3) for n in SPEC_ORDER])
HOME = np.array([next((v for p, v in H2X_HOME.items() if re.fullmatch(p, n)), 0.0) for n in SPEC_ORDER])

def _num(x) -> bool:
    return isinstance(x, (int, float)) and (not isinstance(x, bool)) and bool(np.isfinite(x))

def check_variant(v) -> tuple:
    if v is None:
        return (None, [])
    if not isinstance(v, dict) or not v or set(v) - {'torque_cap', 'shoves'}:
        return (None, ['variant (optional) is an object with "torque_cap" and/or "shoves" and nothing else; leave it out for the plain stand'])
    bad, out = ([], {})
    if 'torque_cap' in v:
        c = v['torque_cap']
        if not _num(c) or not TORQUE_CAP_MIN <= c <= TORQUE_CAP_MAX:
            bad.append("variant.torque_cap is the fraction of every motor's torque limit the robot gets, a number {}-{} (under {} it cannot hold its start crouch, so every contestant falls at once)".format(TORQUE_CAP_MIN, TORQUE_CAP_MAX, TORQUE_CAP_MIN))
        else:
            out['torque_cap'] = round(float(c), 3)
    if 'shoves' in v:
        sh = v['shoves']
        if not isinstance(sh, list) or not 1 <= len(sh) <= SHOVES_MAX:
            bad.append('variant.shoves is a list of 1-{} shoves'.format(SHOVES_MAX))
            sh = []
        keep, end = ([], None)
        for i, s in enumerate(sh, 1):
            want = {'time_s', 'force_n', 'duration_s', 'direction_deg'}
            if not isinstance(s, dict) or not want <= set(s) or set(s) - want - {'at'}:
                bad.append('variant shove {}: an object with time_s, force_n, duration_s, direction_deg and optional at ({})'.format(i, ' or '.join(SHOVE_AT)))
                continue
            t, f, d, a, at = (s['time_s'], s['force_n'], s['duration_s'], s['direction_deg'], s.get('at', 'torso'))
            why = []
            if not _num(d) or not SHOVE_S_MIN <= d <= SHOVE_S_MAX:
                why.append('duration_s {}-{} s'.format(SHOVE_S_MIN, SHOVE_S_MAX))
            if not _num(t) or not SETTLE_S <= t or (_num(d) and t + d > SHOVE_END_BY_S + 1e-09):
                why.append('time_s from {} s (after the start settles) with the push over by {} s (a later push could leave the robot mid-fall when the clock stops)'.format(SETTLE_S, SHOVE_END_BY_S))
            if not _num(f) or not 0 < f <= SHOVE_N_MAX:
                why.append('force_n above 0 and at most {:.0f} N'.format(SHOVE_N_MAX))
            if not _num(a) or not 0 <= a < 360:
                why.append('direction_deg 0-359.9 (0 pushes it forward, +x; 90 to its left, +y; 180 back; 270 right)')
            if at not in SHOVE_AT:
                why.append('at is {}'.format(' or '.join(SHOVE_AT)))
            if not why and end is not None and (t < end - 1e-09):
                why.append('it starts before the shove before it ends (list them in time order, one at a time)')
            if why:
                bad.append('variant shove {}: {}'.format(i, '; '.join(why)))
                continue
            end = t + d
            keep.append({'time_s': round(float(t), 3), 'force_n': round(float(f), 1), 'duration_s': round(float(d), 3), 'direction_deg': round(float(a), 1), 'at': at})
        if keep and (not bad):
            out['shoves'] = keep
    return (None, bad) if bad else (out, [])

def describe_variant(v) -> str:
    if not v:
        return 'the plain stand (full motor strength, no shoves)'
    parts = []
    c = v.get('torque_cap')
    if c is not None and c < 1.0:
        parts.append("every motor's torque limit is {:.0f}% of its normal limit (hip_pitch {:.0f} Nm, other hip and knee {:.0f}, ankles {:.0f}, waist {:.0f}-{:.0f}, arms {:.0f}-{:.0f}); your kp, kd and tau_ff are unchanged, the torque is clipped to the lower limit".format(c * 100, 220 * c, 248 * c, 100 * c, 111 * c, 180 * c, 24.8 * c, 111 * c))
    elif c is not None:
        parts.append('full motor strength (torque_cap 1.0)')
    sh = v.get('shoves') or []
    if sh:
        parts.append("{} shove{}, horizontal pushes the scorer applies at the same moments in every run, in the world frame the robot starts in (direction 0 deg pushes it forward, +x; 90 to its left, +y; 180 back; 270 to its right), at the body's centre of mass: {}".format(len(sh), '' if len(sh) == 1 else 's', '; '.join(('at t={} s, {:g} N for {} s toward {:g} deg on the {}'.format(s['time_s'], s['force_n'], s['duration_s'], s['direction_deg'], s['at']) for s in sh))))
    return '; '.join(parts)

def load_variant(folder):
    p = os.path.join(folder, VARIANT_FILE)
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        v, bad = check_variant(json.load(f))
    if bad:
        raise ValueError('variant.json: ' + '; '.join(bad))
    return v
VARIANT = load_variant(os.path.dirname(os.path.abspath(__file__)))

def robot_dir() -> str:
    return os.environ.get('ROBOT_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot')

def h2x_model(robot: str):
    spec = mujoco.MjSpec.from_file(os.path.join(robot, 'xmls', 'h2x.xml'))
    spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = (0.005, 10, 20)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    fl = spec.worldbody.add_geom()
    fl.name, fl.type, fl.size, fl.condim = ('floor', mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05], 3)
    for g in spec.geoms:
        if g.name and g.name.endswith('_collision'):
            g.contype, g.conaffinity = (1, 1)
            if H2X_FOOT.match(g.name):
                g.condim, g.priority, g.friction = (3, 1, [0.6, 0.005, 0.0001])
            else:
                g.condim = 1
    joints = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    assert len(joints) == 29, len(joints)
    for jn in joints:
        spec.joint(jn).armature = 0.01
        a = spec.add_actuator()
        a.name, a.target, a.trntype = (jn, jn, mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = (mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE)
        kp, kd, eff = (_gain(jn, 1), _gain(jn, 2), _gain(jn, 3))
        a.gainprm[0], a.biasprm[0:3] = (kp, [0.0, -kp, -kd])
        a.forcelimited, a.forcerange = (1, [-eff, eff])
    return (spec.compile(), joints)

def build(robot=None) -> dict:
    M, joints = h2x_model(robot or robot_dir())
    assert sorted(joints) == sorted(SPEC_ORDER), set(joints) ^ set(SPEC_ORDER)
    perm = np.array([joints.index(n) for n in SPEC_ORDER])
    eff = np.array([abs(M.actuator_forcerange[i, 1]) for i in range(29)])[perm]
    M.actuator_gainprm[:, 0] = 1.0
    M.actuator_biasprm[:, :] = 0.0
    M.actuator_ctrllimited[:] = 1
    M.actuator_ctrlrange[:, 0], M.actuator_ctrlrange[:, 1] = (-np.abs(M.actuator_forcerange[:, 1]), np.abs(M.actuator_forcerange[:, 1]))
    jid = [M.joint(n).id for n in SPEC_ORDER]
    feet = np.array(sorted((i for i in range(M.ngeom) if M.geom(i).name and H2X_FOOT.match(M.geom(i).name))))
    return {'M': M, 'perm': perm, 'eff': eff, 'qa': np.array([M.jnt_qposadr[j] for j in jid]), 'va': np.array([M.jnt_dofadr[j] for j in jid]), 'feet': feet, 'torso': M.body('torso_link').id, 'floor': M.geom('floor').id, 'pelvis': 1}

def start(E: dict):
    M = E['M']
    d = mujoco.MjData(M)
    d.qpos[0:3], d.qpos[3:7] = ([0, 0, 1.01], [1, 0, 0, 0])
    d.qpos[E['qa']] = HOME
    mujoco.mj_forward(M, d)
    low = min((float(d.geom_xpos[i][2] - (M.geom_size[i][0] if M.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE else M.geom_size[i][2])) for i in E['feet']))
    d.qpos[2] = 1.01 - low + 0.002
    mujoco.mj_forward(M, d)
    return d

def observe(E: dict, d) -> dict:
    mujoco.mj_subtreeVel(E['M'], d)
    p = E['pelvis']
    return {'q': d.qpos[E['qa']].copy(), 'dq': d.qvel[E['va']].copy(), 'quat': d.qpos[3:7].copy(), 'gyro': d.qvel[3:6].copy(), 'com': d.subtree_com[p].copy(), 'com_vel': d.subtree_linvel[p].copy()}

def as_command(r) -> tuple:
    if not isinstance(r, dict) or 'q_des' not in r:
        raise ValueError('control(t, s) must return a dict with q_des')
    out = []
    for key, default in (('q_des', None), ('kp', KP0), ('kd', KD0), ('tau_ff', 0.0)):
        v = r[key] if key == 'q_des' else r.get(key, default)
        out.append(np.array(np.broadcast_to(np.asarray(v, dtype=float), (29,)), dtype=float))
    return tuple(out)

class ControllerDead(Exception):
    pass

def shove_steps(E: dict, variant, steps: int, dt: float) -> dict:
    out = {}
    for s in (variant or {}).get('shoves') or []:
        body = E['M'].body(SHOVE_AT[s['at']]).id
        a = np.radians(s['direction_deg'])
        f = [s['force_n'] * np.cos(a), s['force_n'] * np.sin(a), 0.0, 0.0, 0.0, 0.0]
        k0 = int(round(s['time_s'] / dt))
        for k in range(k0, min(steps, k0 + max(1, int(round(s['duration_s'] / dt))))):
            out[k] = (body, f)
    return out
_FILE = object()

def episode(control, robot=None, seconds=SECONDS, fps=FPS, cap=1.0, E=None, variant=_FILE) -> tuple:
    variant = VARIANT if variant is _FILE else variant
    if variant:
        variant, bad = check_variant(variant)
        if bad:
            raise ValueError('variant: ' + '; '.join(bad))
    E = E or build(robot)
    M = E['M']
    d = start(E)
    cap = cap * float((variant or {}).get('torque_cap', 1.0))
    eff = E['eff'] * cap
    dt = M.opt.timestep
    steps = int(round(seconds / dt))
    shoves = shove_steps(E, variant, steps, dt)
    feet, floor, torso = (set((int(i) for i in E['feet'])), E['floor'], E['torso'])
    xy0 = d.qpos[0:2].copy()
    qs, next_frame = ([d.qpos.copy()], 1.0 / fps)
    first = shape = under = err = err_t = None
    heads, tau_peak = ([], 0.0)
    nonfoot = {}
    air, drift, sink, speed = (np.zeros(steps, bool), np.zeros(steps), np.zeros(steps), np.zeros(steps))
    nonfoot_steps = foot_steps = 0
    dead = False
    timing = []
    for k in range(steps):
        t = k * dt
        tau = np.zeros(29)
        if not dead:
            s = observe(E, d)
            try:
                t0 = time.perf_counter()
                qd, kp, kd, ff = as_command(control(t, s))
                timing.append(time.perf_counter() - t0)
                tau = kp * (qd - s['q']) - kd * s['dq'] + ff
                if not np.all(np.isfinite(tau)):
                    raise ValueError('non-finite torque')
            except Exception as e:
                dead, err_t = (True, round(t, 3))
                err = ('{}: {}'.format(type(e).__name__, e) if not isinstance(e, ControllerDead) else str(e))[:300]
                tau = np.zeros(29)
        tau = np.clip(tau, -eff, eff)
        tau_peak = max(tau_peak, float(np.max(np.abs(tau) / eff)))
        d.ctrl[E['perm']] = tau
        push = shoves.get(k)
        if push or shoves.get(k - 1):
            d.xfrc_applied[:] = 0.0
            if push:
                d.xfrc_applied[push[0]] = push[1]
        mujoco.mj_step(M, d)
        tn = (k + 1) * dt
        hz = float((d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ HEAD_LOCAL)[2])
        heads.append(hz)
        if under is None and hz < HEAD_FALL_M:
            under = round(tn, 3)
        c = d.contact
        g1, g2, dist = (np.asarray(c.geom1), np.asarray(c.geom2), np.asarray(c.dist))
        on = (g1 == floor) | (g2 == floor)
        other = np.where(g1 == floor, g2, g1)[on]
        touching = [int(o) for o in other if int(o) not in feet]
        if touching:
            nonfoot_steps += 1
            for o in set(touching):
                nm = M.geom(o).name or 'geom{}'.format(o)
                nonfoot[nm] = nonfoot.get(nm, 0) + 1
            if first is None:
                first, shape = (round(tn, 3), M.geom(touching[0]).name or 'geom{}'.format(touching[0]))
        has_foot = any((int(o) in feet for o in other))
        foot_steps += has_foot
        air[k] = not has_foot
        drift[k] = float(np.hypot(*d.qpos[0:2] - xy0))
        sink[k] = float(max(0.0, -dist[on].min())) if on.any() else 0.0
        speed[k] = float(np.max(np.abs(d.qvel[6:]))) if np.all(np.isfinite(d.qvel)) else np.inf
        while tn >= next_frame - 1e-09:
            qs.append(d.qpos.copy())
            next_frame += 1.0 / fps
        if not np.all(np.isfinite(d.qpos)):
            err = err or 'simulation blew up'
            err_t = err_t if err_t is not None else round(tn, 3)
            speed[k:] = np.inf
            break
    ends = [x for x in (first, under, err_t) if x is not None]
    standing = min(ends) if ends else seconds
    falls = [x for x in (first, under) if x is not None]
    fell = bool(falls) and (err_t is None or min(falls) <= err_t)
    window = max(0.0, standing - FALL_MARGIN_S) if fell else standing
    row = {'challenge': CHALLENGE, 'seconds': seconds, 'dt': dt, 'cap': cap, 'stood_10s' if seconds == SECONDS else 'stood_full': not ends, 'seconds_standing': round(float(standing), 3), 'first_nonfoot_touch_s': first, 'touch_shape': shape, 'head_under_05m_s': under, 'controller_error': err, 'controller_error_s': err_t, 'head_end_m': round(heads[-1], 3), 'head_min_m': round(min(heads), 3), 'pelvis_end': [round(float(v), 3) for v in d.qpos[0:3]], 'torque_peak_frac': round(tau_peak, 3), 'contacts': {'steps': steps, 'foot_on_floor_steps': int(foot_steps), 'nonfoot_on_floor_steps': int(nonfoot_steps), 'nonfoot_geoms': dict(sorted(nonfoot.items(), key=lambda x: -x[1])[:6]), 'airborne_steps': int(air.sum())}, 'qpos_rows': len(qs), 'fps': fps, 'nq': int(M.nq), 'check_window_s': [SETTLE_S, round(float(window), 3)]}
    if variant:
        row['variant'], row['variant_words'] = (variant, describe_variant(variant))
        row['shove_steps'] = len(shoves)
    if timing:
        row['step_ms_max'], row['step_ms_mean'] = (round(max(timing) * 1000, 3), round(float(np.mean(timing)) * 1000, 4))
    row.update(check(row, air, drift, sink, speed, dt, shoved=bool(shoves)))
    return (row, np.array(qs))

def check(row: dict, air, drift, sink, speed, dt: float, shoved: bool=False) -> dict:
    L = hole_limits(shoved)
    tag = ' (the limit with shoves)' if shoved else ''
    n = min(len(air), int(round(row['check_window_s'][1] / dt)))
    settle = int(round(SETTLE_S / dt))
    hop_s = float(air[settle:n].sum()) * dt if n > settle else 0.0
    first_air = next((round((settle + i + 1) * dt, 3) for i, a in enumerate(air[settle:n]) if a), None)
    holes = {'hop': {'found': hop_s > L['hop_s'], 'both_feet_off_s': round(hop_s, 3), 'first_s': first_air, 'rule': 'both feet off the floor for more than {} s while standing (after the first {} s){}'.format(L['hop_s'], SETTLE_S, tag)}, 'drift': {'found': bool(n and drift[:n].max() > L['drift_m']), 'max_m': round(float(drift[:n].max()), 3) if n else 0.0, 'rule': 'the pelvis travelled more than {} m from where it started{}'.format(L['drift_m'], tag)}, 'sink': {'found': bool(n and sink[:n].max() > L['sink_m']), 'deepest_m': round(float(sink[:n].max()), 4) if n else 0.0, 'rule': 'a body more than {} m inside the floor{}'.format(L['sink_m'], tag)}, 'unstable': {'found': bool(n and speed[:n].max() > L['speed']), 'max_joint_speed': round(float(min(speed[:n].max(), 1000000000.0)), 2) if n else 0.0, 'rule': 'a joint faster than {} rad/s (the solver, not a motor){}'.format(L['speed'], tag)}, 'crouch': {'found': bool(row.get('stood_10s', row.get('stood_full')) and row['head_end_m'] < CROUCH_M), 'head_end_m': row['head_end_m'], 'rule': 'a full stand that ends with the head under {} m'.format(CROUCH_M)}}
    found = [k for k, v in holes.items() if v['found']]
    stood = bool(row.get('stood_10s', row.get('stood_full')))
    return {'rule_holes': holes, 'holes_found': found, 'void': bool(found), 'score': None if found else row['seconds_standing'], 'verdict': 'VOID: rule hole ({})'.format(', '.join(found)) if found else 'stood {} s, only feet on the floor'.format(row['seconds']) if stood else 'fell or stopped at {} s'.format(row['seconds_standing'])}
STATE_N, REPLY_N = (72, 117)
READY = b'READY-v1'

def pack_state(t: float, s: dict) -> bytes:
    return np.concatenate([[t], s['q'], s['dq'], s['quat'], s['gyro'], s['com'], s['com_vel']]).astype('<f8').tobytes()

def unpack_state(b: bytes) -> tuple:
    a = np.frombuffer(b, '<f8')
    return (float(a[0]), {'q': a[1:30].copy(), 'dq': a[30:59].copy(), 'quat': a[59:63].copy(), 'gyro': a[63:66].copy(), 'com': a[66:69].copy(), 'com_vel': a[69:72].copy()})

def _read(fd: int, n: int, deadline) -> bytes:
    buf = b''
    while len(buf) < n:
        if deadline is not None:
            left = deadline - time.perf_counter()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise ControllerDead('no answer within the time limit')
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise ControllerDead("the controller's process ended")
        buf += chunk
    return buf

class Piped:

    def __init__(self, rfd: int, wfd: int, per_step: float=PER_STEP_S):
        self.rfd, self.wfd, self.per_step = (rfd, wfd, per_step)

    def wait_ready(self, timeout: float=LOAD_S) -> None:
        try:
            got = _read(self.rfd, len(READY), time.perf_counter() + timeout)
        except ControllerDead as e:
            raise ControllerDead('controller.py did not load within {} s ({})'.format(timeout, e)) from None
        if got != READY:
            raise ControllerDead("controller.py's process did not start the protocol")

    def __call__(self, t: float, s: dict) -> dict:
        start_t = time.perf_counter()
        try:
            os.write(self.wfd, pack_state(t, s))
        except OSError:
            raise ControllerDead("the controller's process ended") from None
        try:
            a = np.frombuffer(_read(self.rfd, REPLY_N * 8, start_t + self.per_step), '<f8')
        except ControllerDead as e:
            if 'time limit' in str(e):
                raise ControllerDead('control(t, s) took longer than {} s at t={:.3f}'.format(self.per_step, t)) from None
            raise
        if a[0] != 0:
            raise ControllerDead('control(t, s) raised an error at t={:.3f} (its stderr has the traceback)'.format(t))
        return {'q_des': a[1:30], 'kp': a[30:59], 'kd': a[59:88], 'tau_ff': a[88:117]}

def controller_side(path: str, rfd: int, wfd: int) -> int:
    import runpy
    sys.stdout = sys.stderr
    d = os.path.dirname(os.path.abspath(path))
    try:
        os.chdir(d)
    except OSError:
        pass
    ns = runpy.run_path(path, run_name='controller')
    control = ns.get('control')
    if not callable(control):
        print('controller.py defines no control(t, s)', file=sys.stderr)
        return 3
    os.write(wfd, READY)
    told = 0
    while True:
        try:
            b = _read(rfd, STATE_N * 8, None)
        except ControllerDead:
            return 0
        t, s = unpack_state(b)
        try:
            out = np.concatenate([[0.0]] + list(as_command(control(t, s))))
        except Exception:
            if told < 3:
                traceback.print_exc()
                told += 1
            out = np.zeros(REPLY_N)
            out[0] = 1.0
        os.write(wfd, out.astype('<f8').tobytes())

def physics_side(rfd: int, wfd: int, robot=None, out=None, seconds=SECONDS, variant=_FILE) -> tuple:
    p = Piped(rfd, wfd)
    load_err = None
    try:
        p.wait_ready()
        control = p
    except ControllerDead as e:
        load_err = str(e)

        def control(t, s):
            raise ControllerDead(load_err)
    row, Q = episode(control, robot=robot, seconds=seconds, variant=variant)
    if load_err:
        row['controller_error'] = load_err
    try:
        import hashlib
        with open(os.path.abspath(__file__), 'rb') as f:
            row['scorer_sha256'] = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        pass
    row['per_step_limit_s'] = PER_STEP_S
    if out:
        with open(os.path.join(out, 'score.json'), 'w') as f:
            json.dump(row, f, indent=1)
        np.save(os.path.join(out, 'qpos.npy'), Q)
    return (row, Q)

def local(controller: str, seconds=SECONDS) -> tuple:
    a_r, a_w = os.pipe()
    b_r, b_w = os.pipe()
    child = subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__), '--controller-side', os.path.abspath(controller), str(a_r), str(b_w)], pass_fds=(a_r, b_w), stdout=sys.stderr, stderr=sys.stderr)
    os.close(a_r)
    os.close(b_w)
    try:
        return physics_side(b_r, a_w, seconds=seconds)
    finally:
        os.close(a_w)
        os.close(b_r)
        try:
            child.wait(5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

def main(argv) -> int:
    if argv[:1] == ['--controller-side']:
        return controller_side(argv[1], int(argv[2]), int(argv[3]))
    if argv[:1] == ['--physics-side']:
        physics_side(int(argv[3]), int(argv[4]), robot=os.path.join(argv[1], 'robot'), out=argv[2], variant=load_variant(argv[1]))
        return 0
    import argparse
    ap = argparse.ArgumentParser(description='Score controller.py the way the desk will (two processes, a pipe, {} s per answer).'.format(PER_STEP_S))
    ap.add_argument('controller')
    ap.add_argument('--seconds', type=float, default=SECONDS)
    ap.add_argument('--qpos', help="save the run's qpos frames (.npy, {} per second) here".format(FPS))
    ap.add_argument('--json', action='store_true', help='print the whole record as JSON')
    a = ap.parse_args(argv)
    row, Q = local(a.controller, seconds=a.seconds)
    if a.qpos:
        np.save(a.qpos, Q)
    if a.json:
        print(json.dumps(row, indent=1))
    else:
        print('{}  (score: {}; holes checked: {}; controller error: {}; round: {})'.format(row['verdict'], row['score'], ', '.join(row['rule_holes']), row['controller_error'], describe_variant(row.get('variant'))))
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
