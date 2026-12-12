# AI Gets a Body, round 1, our check (not the score): does the result depend on the 0.005 s step?
#
#   python h2x_stand/pd_rate_check.py      # under a minute on a laptop
#
# The brief gives the step (0.005 s) and says control() is called each step, so run.py steps the physics and works out each
# motor's torque, tau = kp*(q_des - q) - kd*dq + tau_ff, once per 0.005 s. This check runs every lane of the round twice:
#   every 0.005 s: the same as run.py (it must reproduce run.py's numbers);
#   every 0.001 s: physics at 0.001 s; control() is still called every 0.005 s and its q_des, kp, kd and tau_ff are
#                  held in between, but the torque is worked out from fresh q and dq every 0.001 s.
# It changes the physics step and the motor law together, so it cannot say which of the two a result depends on.
# Same files, limits and pass rule as run.py (it imports run.py). Our rows are in pd_rate_check.json; yours are
# written to my_pd_rate_check.json and the BOTINFO-RESULT line says whether they match. Simulation only.
import json, os, platform, sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as R  # noqa: E402

CONTROL_DT = 0.005


def run_rate(xml, control, sub, seconds=10.0):
    """One lane with the physics stepped and the motor law worked out `sub` times per control step (sub=1 is run.py's
    own loop)."""
    M, perm, eff, kp0, kd0, home = R.build(xml)
    M.opt.timestep = CONTROL_DT / sub
    d = mujoco.MjData(M)
    qa = np.array([M.jnt_qposadr[M.joint(n).id] for n in R.SPEC_ORDER])
    va = np.array([M.jnt_dofadr[M.joint(n).id] for n in R.SPEC_ORDER])
    d.qpos[0:3], d.qpos[3:7] = [0, 0, 1.01], [1, 0, 0, 0]
    d.qpos[qa] = home
    mujoco.mj_forward(M, d)
    feet = set(i for i in range(M.ngeom) if M.geom(i).name and R.FOOT.match(M.geom(i).name))
    low = min(float(d.geom_xpos[i][2] - (M.geom_size[i][0] if M.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE
                                         else M.geom_size[i][2])) for i in feet)
    d.qpos[2] = 1.01 - low + 0.002                                          # feet 2 mm above the floor, as run.py
    mujoco.mj_forward(M, d)
    pelvis, torso, floor = 1, M.body("torso_link").id, M.geom("floor").id
    head_local = np.array([0.00312387, 0.0, 0.57771])
    first = under = err = None
    at_cap, peak = 0, 0.0
    for k in range(int(round(seconds / CONTROL_DT))):
        mujoco.mj_subtreeVel(M, d)
        s = {"q": d.qpos[qa].copy(), "dq": d.qvel[va].copy(), "quat": d.qpos[3:7].copy(),
             "gyro": d.qvel[3:6].copy(), "com": d.subtree_com[pelvis].copy(),
             "com_vel": d.subtree_linvel[pelvis].copy()}
        try:
            r = control(k * CONTROL_DT, s)
            qd = np.broadcast_to(np.asarray(r["q_des"], float), (29,))
            kp = np.broadcast_to(np.asarray(r.get("kp", kp0), float), (29,))
            kd = np.broadcast_to(np.asarray(r.get("kd", kd0), float), (29,))
            ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (29,))
        except Exception as e:   # an error ends that controller's run: motors limp from here, as in run.py
            err = err or ("%s: %s" % (type(e).__name__, e))[:200]
        over = False
        for j in range(sub):
            tau = np.zeros(29) if err else kp * (qd - d.qpos[qa]) - kd * d.qvel[va] + ff
            if not np.all(np.isfinite(tau)):
                err, tau = err or "ValueError: non-finite torque", np.zeros(29)
            over = over or bool(np.any(np.abs(tau) > eff))
            tau = np.clip(tau, -eff, eff)
            peak = max(peak, float(np.max(np.abs(tau) / eff)))
            d.ctrl[perm] = tau
            mujoco.mj_step(M, d)
            tn = round(k * CONTROL_DT + (j + 1) * CONTROL_DT / sub, 4)
            if under is None and float((d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ head_local)[2]) < 0.5:
                under = tn
            if first is None:
                for c in d.contact[:d.ncon]:
                    if floor in (c.geom1, c.geom2) and (c.geom2 if c.geom1 == floor else c.geom1) not in feet:
                        first = tn
                        break
        at_cap += over
    return dict(stood_10s=bool(first is None and under is None and err is None), first_nonfoot_touch_s=first,
                head_under_05m_s=under, error=err, control_steps_asking_past_motor_cap=int(at_cap),
                peak_torque_share_of_cap=round(peak, 3))


if __name__ == "__main__":
    xml = R.fetch()
    out = {}
    for name, path in R.lanes():
        out[name] = {}
        for label, sub in (("every_0.005s", 1), ("every_0.001s", 5)):
            if path is None:   # the no-AI control: hold the start pose with the brief's default gains
                home = R.build(xml)[5].copy()
                ctrl = lambda t, s: {"q_des": home}
            else:
                ctrl = R.load_ai(path)[0]   # a fresh module every run: some controllers keep state
            out[name][label] = run_rate(xml, ctrl, sub)
            print(name, label, json.dumps(out[name][label]))
    json.dump(out, open(os.path.join(HERE, "my_pd_rate_check.json"), "w"), indent=1)
    pub_path, verdict = os.path.join(HERE, "pd_rate_check.json"), "no published rows to compare"
    if os.path.exists(pub_path):
        pub = json.load(open(pub_path))
        same = set(pub) == set(out)
        for n in out if same else []:
            for label in out[n]:
                a, b = pub[n][label], out[n][label]
                ta, tb = a["first_nonfoot_touch_s"], b["first_nonfoot_touch_s"]
                same = same and a["stood_10s"] == b["stood_10s"] and (ta is None) == (tb is None) and (
                    ta is None or abs(ta - tb) <= 0.05)
        verdict = "published MATCH" if same else "published DIFFERENT"
    stood = lambda label: ", ".join(n for n in out if out[n][label]["stood_10s"]) or "none"
    print("BOTINFO-RESULT ai-gets-a-body/h2x_stand/pd_rate_check | stood 10 s, physics and motor law every 0.005 s: %s | "
          "both every 0.001 s: %s | %s | mujoco %s numpy %s | %s %s py%s"
          % (stood("every_0.005s"), stood("every_0.001s"), verdict, mujoco.__version__, np.__version__,
             platform.system(), platform.machine(), platform.python_version()))
