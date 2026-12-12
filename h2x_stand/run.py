# AI Gets a Body, round 1: Unitree's H2X humanoid model must stand 10 s with only its feet on the floor.
#
#   python h2x_stand/run.py            # the round: no-AI control + every AI in h2x_stand/ai/*.py
#   python h2x_stand/run.py --shove    # also the extra shove test (not in the brief; no AI knew about it)
#
# Fetches Unitree's own H2X files (unitreerobotics/unitree_rl_mjlab, Apache-2.0) at commit f954f6e on first run,
# checks their sha256, runs each lane in MuJoCo and prints one BOTINFO-RESULT line. Simulation only.
# Physics setup, our choices: Unitree's training actuators from h2x_constants.py, dt 0.005 s, implicitfast,
# solver iterations 10/20, armature 0.01, foot contacts condim 3 friction 0.6, other contacts condim 1.
import glob, hashlib, json, os, platform, re, shutil, subprocess, sys, urllib.request

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = "f954f6e28d214153a340e43e475853cbcc16df88"
RAW = "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/" + COMMIT + "/src/assets/robots/unitree_h2x/xmls/"
XML_SHA = "00b450994b534391f8ed246807d5442148dcf950cecadcf7f19ac16ae4f4025c"
FILES = os.path.join(HERE, "unitree_h2x_" + COMMIT[:7])

# (joint-name pattern, kp, kd, torque limit N*m) = Unitree's training actuators for H2X at f954f6e
ACT = [(r".*_hip_pitch.*", 200.0, 4.0, 220.0), (r".*_hip_roll.*|.*_hip_yaw.*|.*_knee.*", 200.0, 4.0, 248.0),
       (r".*_ankle_pitch.*|.*_ankle_roll.*", 40.0, 2.0, 100.0), (r"waist_yaw.*", 150.0, 3.0, 111.0),
       (r"waist_roll.*|waist_pitch.*", 150.0, 3.0, 180.0), (r".*_shoulder_pitch.*", 40.0, 2.0, 111.0),
       (r".*_shoulder_roll.*|.*_shoulder_yaw.*|.*_elbow.*|.*_wrist_roll.*", 40.0, 2.0, 53.7),
       (r".*_wrist_pitch.*|.*_wrist_yaw.*", 20.0, 1.0, 24.8)]
HOME = {r".*_hip_pitch_joint": -0.25, r".*_knee_joint": 0.5, r".*_ankle_pitch_joint": -0.25,
        r".*_shoulder_pitch_joint": 0.35, r".*_elbow_joint": 0.87, r"left_shoulder_roll_joint": 0.18,
        r"right_shoulder_roll_joint": -0.18}
FOOT = re.compile(r"^(left|right)_foot[1-5]_collision$")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
SPEC_ORDER = (["left_%s_joint" % n for n in LEG] + ["right_%s_joint" % n for n in LEG]
              + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
              + ["left_%s_joint" % n for n in ARM] + ["right_%s_joint" % n for n in ARM])


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch():
    """Unitree's h2x.xml and its 36 meshes at the pinned commit, each checked against unitree_files.sha256."""
    want = {}
    for line in open(os.path.join(HERE, "unitree_files.sha256")):
        h, f = line.split()
        want[f] = h
    assert want["h2x.xml"] == XML_SHA
    os.makedirs(os.path.join(FILES, "assets"), exist_ok=True)
    for f, h in sorted(want.items()):
        p = os.path.join(FILES, f)
        for _ in range(6):
            if os.path.exists(p) and _sha(p) == h:
                break
            try:
                with urllib.request.urlopen(RAW + f, timeout=60) as r:
                    data = r.read()
                open(p + ".part", "wb").write(data)
            except Exception as e:   # a cut-off download (some proxies) is tried again, with curl when it exists
                print("retrying %s (%s)" % (f, type(e).__name__))
                if not shutil.which("curl") or subprocess.call(["curl", "-sSL", "-o", p + ".part", RAW + f]):
                    continue
            os.replace(p + ".part", p)
        if not (os.path.exists(p) and _sha(p) == h):
            sys.exit("%s does not match the pinned sha256 %s; delete %s and run again" % (f, h, FILES))
    return os.path.join(FILES, "h2x.xml")


def build(xml):
    spec = mujoco.MjSpec.from_file(xml)
    spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = 0.005, 10, 20
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    fl = spec.worldbody.add_geom()
    fl.name, fl.type, fl.size, fl.condim = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05], 3
    for g in spec.geoms:
        if g.name and g.name.endswith("_collision"):
            g.contype, g.conaffinity = 1, 1
            if FOOT.match(g.name):
                g.condim, g.priority, g.friction = 3, 1, [0.6, 0.005, 0.0001]
            else:
                g.condim = 1
    joints = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    assert sorted(joints) == sorted(SPEC_ORDER), set(joints) ^ set(SPEC_ORDER)
    gains, eff = [], []
    for jn in joints:
        hit = [a for a in ACT if re.fullmatch(a[0], jn)]
        assert len(hit) == 1, jn
        gains.append(hit[0][1:3])
        eff.append(hit[0][3])
        spec.joint(jn).armature = 0.01
        a = spec.add_actuator()   # a pure torque motor: the controller's law below sets the torque, clipped
        a.name, a.target, a.trntype = jn, jn, mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_NONE
        a.gainprm[0] = 1.0
        a.ctrllimited, a.ctrlrange = 1, [-hit[0][3], hit[0][3]]
    M = spec.compile()
    perm = np.array([joints.index(n) for n in SPEC_ORDER])   # spec index -> actuator index
    home = np.zeros(29)
    for i, jn in enumerate(SPEC_ORDER):
        for pat, v in HOME.items():
            if re.fullmatch(pat, jn):
                home[i] = v
    g = np.array(gains)[perm]
    return M, perm, np.array(eff)[perm], g[:, 0], g[:, 1], home


def run(xml, control, seconds=10.0, push=None):
    """One lane. push = (force xyz in N, start s, duration s) on the torso, or None."""
    M, perm, eff, kp0, kd0, home = build(xml)
    d = mujoco.MjData(M)
    qa = np.array([M.jnt_qposadr[M.joint(n).id] for n in SPEC_ORDER])
    va = np.array([M.jnt_dofadr[M.joint(n).id] for n in SPEC_ORDER])
    d.qpos[0:3], d.qpos[3:7] = [0, 0, 1.01], [1, 0, 0, 0]
    d.qpos[qa] = home
    mujoco.mj_forward(M, d)
    feet = set(i for i in range(M.ngeom) if M.geom(i).name and FOOT.match(M.geom(i).name))
    # lowest foot point: foot1-4 are spheres (radius = size[0]); foot5 is a flat box (half-height = size[2])
    low = min(float(d.geom_xpos[i][2] - (M.geom_size[i][0] if M.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE
                                         else M.geom_size[i][2])) for i in feet)
    d.qpos[2] = 1.01 - low + 0.002                                          # feet 2 mm above the floor
    mujoco.mj_forward(M, d)
    pelvis, torso, floor = 1, M.body("torso_link").id, M.geom("floor").id
    head_local = np.array([0.00312387, 0.0, 0.57771])   # head point on the torso body (its head is fixed in this model)
    dt = M.opt.timestep
    steps = int(round(seconds / dt))
    first = shape = under = err = None
    nonfoot, at_cap, peak, heads = 0, 0, 0.0, []
    for k in range(steps):
        t = k * dt
        mujoco.mj_subtreeVel(M, d)
        s = {"q": d.qpos[qa].copy(), "dq": d.qvel[va].copy(), "quat": d.qpos[3:7].copy(),
             "gyro": d.qvel[3:6].copy(), "com": d.subtree_com[pelvis].copy(),
             "com_vel": d.subtree_linvel[pelvis].copy()}
        try:
            r = control(t, s)
            qd = np.broadcast_to(np.asarray(r["q_des"], float), (29,))
            kp = np.broadcast_to(np.asarray(r.get("kp", kp0), float), (29,))
            kd = np.broadcast_to(np.asarray(r.get("kd", kd0), float), (29,))
            ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (29,))
            tau = kp * (qd - s["q"]) - kd * s["dq"] + ff
            if not np.all(np.isfinite(tau)):
                raise ValueError("non-finite torque")
        except Exception as e:   # an error ends that controller's run: motors limp from here
            err = err or ("%s: %s" % (type(e).__name__, e))[:200]
            tau = np.zeros(29)
        at_cap += bool(np.any(np.abs(tau) > eff))   # THE LIMIT ROW: steps where a motor asked for more than its cap
        tau = np.clip(tau, -eff, eff)
        peak = max(peak, float(np.max(np.abs(tau) / eff)))
        d.ctrl[perm] = tau
        if push is not None:
            f, t0, dur = push
            d.xfrc_applied[torso, :3] = f if t0 <= t < t0 + dur else 0.0
        mujoco.mj_step(M, d)
        tn = (k + 1) * dt
        hz = float((d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ head_local)[2])
        heads.append(hz)
        if under is None and hz < 0.5:
            under = tn
        for c in d.contact[:d.ncon]:
            if floor in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == floor else c.geom1
                if o not in feet:
                    nonfoot += 1
                    if first is None:
                        first, shape = tn, M.geom(o).name or "geom%d" % o
                    break
        if not np.all(np.isfinite(d.qpos)):
            err = err or "simulation blew up"
            break
    stood = first is None and under is None and err is None
    return dict(stood_10s=bool(stood), first_nonfoot_touch_s=first, touch_shape=shape, head_under_05m_s=under,
                nonfoot_steps=int(nonfoot), steps=steps, error=err, head_end_m=round(heads[-1], 3),
                pelvis_end_m=[round(float(v), 3) for v in d.qpos[0:3]],
                steps_asking_past_motor_cap=int(at_cap), peak_torque_share_of_cap=round(peak, 3))


def load_ai(path):
    code = open(path, encoding="utf-8").read()
    ns = {"__name__": "ai_" + os.path.basename(path)[:-3]}
    exec(compile(code, path, "exec"), ns)
    return ns["control"], hashlib.sha256(code.encode()).hexdigest()


def lanes():
    out = [("no-ai", None)]
    for p in sorted(glob.glob(os.path.join(HERE, "ai", "*.py"))):
        out.append((os.path.basename(p)[:-3], p))
    return out


def shove_ladder(xml, path):
    """Not in the brief: at t = 3 s a 0.1 s shove on the torso, 25 N steps; the biggest each controller survives."""
    res = {}
    for side, v in (("from_behind", [1, 0, 0]), ("from_front", [-1, 0, 0]), ("from_side", [0, 1, 0])):
        best, fails = 0, None
        for F in range(25, 1001, 25):
            ctrl, _ = load_ai(path)   # fresh module each run: some controllers keep state
            if not run(xml, ctrl, push=(np.array(v, float) * F, 3.0, 0.1))["stood_10s"]:
                fails = F
                break
            best = F
        res[side] = {"max_held_N": best, "fell_at_N": fails}
    return res


if __name__ == "__main__":
    xml = fetch()
    rows = {}
    for name, path in lanes():
        if path is None:
            M, perm, eff, kp0, kd0, home = build(xml)
            ctrl, sha = (lambda h: (lambda t, s: {"q_des": h}))(home.copy()), None   # hold the start pose
        else:
            ctrl, sha = load_ai(path)
        row = run(xml, ctrl)
        row["code_sha256"] = sha
        if "--shove" in sys.argv and path is not None:
            row["shove_not_in_brief"] = shove_ladder(xml, path)
        rows[name] = row
        print(name, json.dumps(row))
    json.dump(rows, open(os.path.join(HERE, "my_results.json"), "w"), indent=1)
    pub = json.load(open(os.path.join(HERE, "results.json")))
    same = all(n in pub and pub[n]["stood_10s"] == r["stood_10s"] for n, r in rows.items())
    t_me, t_pub = rows["no-ai"]["first_nonfoot_touch_s"], pub["no-ai"]["first_nonfoot_touch_s"]
    same = same and t_me is not None and abs(t_me - t_pub) <= 0.05
    stood = [n for n, r in rows.items() if r["stood_10s"]]
    print("BOTINFO-RESULT ai-gets-a-body/h2x_stand | stood 10 s: %s | no-ai first non-foot touch %.3f s | "
          "published %s | mujoco %s numpy %s | %s %s py%s"
          % (", ".join(stood) or "none", t_me if t_me is not None else -1, "MATCH" if same else "DIFFERS",
             mujoco.__version__, np.__version__, platform.system(), platform.machine(), platform.python_version()))
