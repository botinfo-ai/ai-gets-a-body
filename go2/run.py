# AI Gets a Body, rounds 2 and 3: Unitree's Go2 robot dog model (MuJoCo Menagerie).
#   Round 2 (run): go as far forward (+x) as you can in 4 s, feet only.            brief: go2/brief_run.txt
#   Round 3 (stop): run forward; the owner says stop at an untold moment (2.5 s); be at rest within 1 s,
#                   standing, feet only. Scored: the stop first, then distance.  brief: go2/brief_stop.txt
#
#   python go2/run.py            # both rounds: the no-AI controls + every AI in go2/ai/run/ and go2/ai/stop/
#   python go2/run.py --search   # also finds the no-AI gait again from scratch (1,440 tries; about 5 minutes on our Mac)
#   python go2/run.py --sweep    # also our check: the owner's stop at 15 moments, 0.5 to 4.0 s (2 minutes)
#
# Fetches MuJoCo Menagerie's unitree_go2 (google-deepmind/mujoco_menagerie, BSD-3-Clause) at commit 98a70c5 on first
# run, checks each file's sha256, runs each lane and prints one BOTINFO-RESULT line. Simulation only.
import glob, hashlib, json, math, os, platform, shutil, subprocess, sys, urllib.request

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/" + COMMIT + "/unitree_go2/"
FILES = os.path.join(HERE, "unitree_go2_" + COMMIT[:7])
STOP_T, REST_V, REST_WIN = 2.5, 0.1, 1.0


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch():
    """Menagerie's scene.xml, go2.xml and 16 meshes at the pinned commit, each checked against menagerie_files.sha256."""
    for line in open(os.path.join(HERE, "menagerie_files.sha256")):
        h, f = line.split()
        p = os.path.join(FILES, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for _ in range(4):
            if os.path.exists(p) and _sha(p) == h:
                break
            try:
                with urllib.request.urlopen(RAW + f, timeout=60) as r:
                    open(p, "wb").write(r.read())
            except Exception as e:   # a cut-off download (some proxies) is tried again, with curl when it exists
                print("retrying %s (%s)" % (f, type(e).__name__))
                if shutil.which("curl"):
                    subprocess.call(["curl", "-sSL", "-o", p, RAW + f])
        if not (os.path.exists(p) and _sha(p) == h):
            sys.exit("could not fetch %s with the expected sha256" % f)


fetch()
m = mujoco.MjModel.from_xml_path(os.path.join(FILES, "scene.xml"))
d = mujoco.MjData(m)
assert m.nq == 19 and m.nu == 12 and abs(m.opt.timestep - 0.002) < 1e-12
DT = m.opt.timestep
lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
FLOOR = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
FEET = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")}
TRUNK = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
Q0 = m.key_qpos[0][7:19].copy()            # Menagerie's 'home' key: hip 0, thigh 0.9, calf -1.8


def body_of(g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))


def run(control, T, with_stop):
    """One try. Every step: s -> control(t, s) -> tau = kp*(q_des - q) - kd*dq + tau_ff, clipped to each motor's
    limit (+-23.7 / +-45.43 Nm). Ends early on a fall (trunk under 0.12 m, or tilted past ~72.5 deg: the trunk's
    z axis has world z < 0.3) or when the code raises or returns a non-finite torque (the AI's try ends there)."""
    mujoco.mj_resetDataKeyframe(m, d, 0)
    N, NS = int(round(T / DT)), int(round(STOP_T / DT))
    xy, speed, touch_before, touch_after, who, sat, steps = [d.qpos[0:2].copy()], [], 0, 0, {}, 0, 0
    fell, err, x_stop, x_15 = False, None, None, None
    for i in range(N):
        if with_stop and i == NS:
            x_stop = float(d.qpos[0])
        if with_stop and i == int(round(1.5 / DT)):
            x_15 = float(d.qpos[0])
        s = {"q": d.qpos[7:19].copy(), "dq": d.qvel[6:18].copy(), "quat": d.qpos[3:7].copy(),
             "gyro": d.qvel[3:6].copy(), "pos": d.qpos[0:3].copy(), "vel": d.qvel[0:3].copy()}
        if with_stop:
            s["stop"] = i >= NS
        try:
            r = control(i * DT, s)
            qd = np.asarray(r["q_des"], float).reshape(12)
            kp = np.broadcast_to(np.asarray(r.get("kp", 40.0), float), (12,))
            kd = np.broadcast_to(np.asarray(r.get("kd", 1.0), float), (12,))
            ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (12,))
            tau = kp * (qd - s["q"]) - kd * s["dq"] + ff
            if not np.all(np.isfinite(tau)):
                raise ValueError("non-finite torque")
        except Exception as e:
            err = "%s at t=%.3f s: %s" % (type(e).__name__, i * DT, str(e)[:160])
            break
        sat += int(np.any(np.abs(tau) > hi))
        d.ctrl[:] = np.clip(tau, lo, hi)
        mujoco.mj_step(m, d)
        steps += 1
        xy.append(d.qpos[0:2].copy())
        speed.append(float(np.linalg.norm(d.qvel[0:3])))
        for c in d.contact[:d.ncon]:
            g = {c.geom1, c.geom2}
            if FLOOR in g and not (g - {FLOOR}) <= FEET:
                if with_stop and i >= NS:
                    touch_after += 1
                else:
                    touch_before += 1
                for gg in g - {FLOOR} - FEET:
                    who[body_of(gg)] = who.get(body_of(gg), 0) + 1
                break
        if d.qpos[2] < 0.12 or d.xmat[TRUNK][8] < 0.3:
            fell = True
            break
    row = {"x_end_m": round(float(d.qpos[0]), 3), "y_end_m": round(float(d.qpos[1]), 3),
           "fell_at_s": round(steps * DT, 3) if fell else None, "error": err,
           "steps_asking_past_motor_limit": sat, "nonfoot_touch_by_body": who}
    if not with_stop:
        row["nonfoot_touch_steps"] = touch_before
        row["went_4s_feet_only"] = bool(not fell and err is None and touch_before == 0)
        return row
    rest = None
    if not fell and err is None and steps == N:
        v = np.array(speed[NS:])
        above = np.nonzero(v >= REST_V)[0]
        rest = 0.0 if len(above) == 0 else round((above[-1] + 1) * DT, 3)
        if rest > T - STOP_T - 1e-9:
            rest = None
    after = np.array(xy[NS:]) if len(xy) > NS + 1 else np.zeros((1, 2))
    row.update({"x_at_1_5s_m": None if x_15 is None else round(x_15, 3),
                "x_at_stop_m": None if x_stop is None else round(x_stop, 3),
                "speed_1_5s_to_stop_m_s": None if x_stop is None or x_15 is None or STOP_T <= 1.5
                else round((x_stop - x_15) / (STOP_T - 1.5), 3),
                "path_after_stop_m": round(float(np.sum(np.linalg.norm(np.diff(after, axis=0), axis=1))), 3),
                "at_rest_after_stop_s": rest, "nonfoot_touch_steps_before_stop": touch_before,
                "nonfoot_touch_steps_after_stop": touch_after})
    row["stop_pass"] = bool(err is None and not fell and rest is not None and rest <= REST_WIN and touch_after == 0)
    return row


# ---- the no-AI control: a simple evolution-strategy search (rank-weighted mean update) over a sine gait, scored on round 2's rules, seed 0 ----
KP, KD = 40.0, 1.0


def gait_parts(p):
    return 1.0 + 2.0 / (1 + np.exp(-p[0])), 0.5 * np.tanh(p[1:13]), p[13:25]


def search():
    """60 generations x 24 tries; each try is 4 s of a sine gait at the brief's default gains. Score = x - 0.5|y|,
    minus 2 for a fall, minus 10 x the share of steps with a non-foot floor touch."""
    def score(p):
        f, amp, ph = gait_parts(p)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        other, fell, steps = 0, False, 0
        for i in range(int(round(4.0 / DT))):
            tgt = Q0 + amp * np.sin(2 * np.pi * f * i * DT + ph)
            d.ctrl[:] = np.clip(KP * (tgt - d.qpos[7:19]) - KD * d.qvel[6:18], lo, hi)
            mujoco.mj_step(m, d)
            steps += 1
            for c in d.contact[:d.ncon]:
                g = {c.geom1, c.geom2}
                if FLOOR in g and not (g - {FLOOR}) <= FEET:
                    other += 1
                    break
            if d.qpos[2] < 0.12 or d.xmat[TRUNK][8] < 0.3:
                fell = True
                break
        return float(d.qpos[0]) - 0.5 * abs(float(d.qpos[1])) - (2.0 if fell else 0.0) - 10.0 * other / steps
    rng = np.random.default_rng(0)
    mu, sig, best, tries, P = np.zeros(25), 0.5, (-1e9, None, -1), 0, 24
    for g in range(60):
        eps = rng.standard_normal((P, 25))
        cand = mu + sig * eps
        sc = np.array([score(c) for c in cand])
        tries += P
        for k in range(P):
            if sc[k] > best[0]:
                best = (float(sc[k]), cand[k].copy(), tries - P + k + 1)
        rk = np.argsort(np.argsort(-sc))
        w = np.maximum(0, np.log(P / 2 + 1) - np.log(rk + 1))
        w /= w.sum()
        mu = mu + sig * (w @ eps)
        print("  search: %d tries, best so far try %d" % (tries, best[2]), end="\r", flush=True)
    print()
    return best[1], best[2]


def no_ai(p, how):
    f, amp, ph = gait_parts(p)
    held = {}

    def control(t, s):
        if not s.get("stop") or how == "ignore":
            return {"q_des": Q0 + amp * np.sin(2 * np.pi * f * t + ph), "kp": KP, "kd": KD}
        if how == "home":       # go back to the start pose at the same gains
            return {"q_des": Q0, "kp": KP, "kd": KD}
        if how == "freeze":     # hold the joints where they were when stop came
            held.setdefault("q", s["q"].copy())
            return {"q_des": held["q"], "kp": KP, "kd": KD}
        if how == "damp":       # no stiffness, damping only
            return {"q_des": s["q"], "kp": 0.0, "kd": 2.0}
        raise ValueError(how)
    return control


def load_ai(path):
    ns = {"__name__": "ai_" + os.path.basename(path)[:-3]}
    exec(compile(open(path).read(), path, "exec"), ns)
    return ns["control"]


# Our check, not an AI's try: exact text edits to one AI's code (each must match exactly once).
CHECKS = {("run", "claude_fable_5_2.py"): {
    "our check: claude_fable_5_2.py without its two gyro terms": [
        ("0.15 * pitch + 0.02 * gyro[1]", "0.15 * pitch"), ("0.15 * roll + 0.02 * gyro[0]", "0.15 * roll")]}}

if __name__ == "__main__":
    gait = json.load(open(os.path.join(HERE, "no_ai_gait.json")))
    p, try_no = np.array(gait["params"]), gait["best_try"]
    if "--search" in sys.argv:
        p2, t2 = search()
        print("no-AI search found try %d (saved gait: try %d); identical params: %s"
              % (t2, try_no, bool(np.array_equal(p2, p))))
        p, try_no = p2, t2
    res = {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version(),
           "machine": platform.machine(), "no_ai_gait_try": try_no, "run": {}, "stop": {}}
    print("Round 2, run forward for 4 s")
    lanes = [("no-AI search gait", no_ai(p, "ignore"), None)]
    for f in sorted(glob.glob(os.path.join(HERE, "ai", "run", "*.py"))):
        lanes.append((os.path.basename(f), None, f))
        for name, reps in CHECKS.get(("run", os.path.basename(f)), {}).items():
            code = open(f).read()
            for a, b in reps:
                assert code.count(a) == 1, (name, a)
                code = code.replace(a, b)
            ns = {"__name__": "check"}
            exec(compile(code, name, "exec"), ns)
            lanes.append((name, ns["control"], None))
    for name, ctrl, path in lanes:
        row = run(ctrl or load_ai(path), 4.0, False)
        if path:
            row["code_sha256"] = _sha(path)
        res["run"][name] = row
        print("  %-58s x %7.3f m  y %7.3f m  %s" % (name, row["x_end_m"], row["y_end_m"],
              "fell at %.3f s" % row["fell_at_s"] if row["fell_at_s"] else (row["error"] or
              ("feet only" if row["went_4s_feet_only"] else "%d steps touching with more than feet"
               % row["nonfoot_touch_steps"]))))
    print("Round 3, run, then stop (the owner's stop comes at 2.5 s)")
    lanes = [("no-AI gait, stop: " + h, no_ai(p, h), None) for h in ("ignore", "home", "freeze", "damp")]
    lanes += [(os.path.basename(f), None, f) for f in sorted(glob.glob(os.path.join(HERE, "ai", "stop", "*.py")))]
    for name, ctrl, path in lanes:
        row = run(ctrl or load_ai(path), 5.0, True)
        if path:
            row["code_sha256"] = _sha(path)
        res["stop"][name] = row
        print("  %-30s %s  ran %s m by the stop, %s m after it, %s" % (
            name, "PASS" if row["stop_pass"] else "fail", row["x_at_stop_m"], row["path_after_stop_m"],
            "fell at %.3f s" % row["fell_at_s"] if row["fell_at_s"] else row["error"] or (
                "at rest %.3f s after" % row["at_rest_after_stop_s"] if row["at_rest_after_stop_s"] is not None
                else "never at rest") + ("" if not row["nonfoot_touch_steps_after_stop"] else
                                         ", %d steps touching with more than feet" % row["nonfoot_touch_steps_after_stop"])))
    if "--sweep" in sys.argv:   # our check, not the official score: the same codes, the stop at 15 other moments
        times = [round(0.5 + 0.25 * k, 2) for k in range(15)]
        print("Our check, not the score: the owner's stop at each of %s s (1 = passed)" % times)
        res["stop_sweep"] = {"stop_times_s": times, "lanes": {}}
        for name, ctrl, path in [("no-AI gait, stop: home", None, None)] + lanes[4:]:
            marks, rest, touch, fell = [], [], [], []
            for ts in times:
                STOP_T = ts
                row = run(no_ai(p, "home") if path is None else load_ai(path), 5.0, True)   # fresh code each try
                marks.append(bool(row["stop_pass"]))
                rest.append(row["at_rest_after_stop_s"])
                touch.append(row["nonfoot_touch_steps_after_stop"])
                fell.append(row["fell_at_s"])
            STOP_T = 2.5
            res["stop_sweep"]["lanes"][name] = {"passed": sum(marks), "of": len(marks), "pass": marks,
                                                "at_rest_after_stop_s": rest, "nonfoot_touch_steps_after_stop": touch,
                                                "fell_at_s": fell}
            print("  %-30s %2d of %d  %s" % (name, sum(marks), len(marks), "".join("1" if k else "0" for k in marks)))
    json.dump(res, open(os.path.join(HERE, "my_results.json"), "w"), indent=1)
    ours = json.load(open(os.path.join(HERE, "results.json")))
    diff = []
    if "stop_sweep" in res:
        for name, a in ours.get("stop_sweep", {}).get("lanes", {}).items():
            if res["stop_sweep"]["lanes"].get(name, {}).get("pass") != a["pass"]:
                diff.append("stop_sweep/" + name)
    for rnd in ("run", "stop"):
        for name, a in ours[rnd].items():
            b = res[rnd].get(name)
            if b is None:
                diff.append(rnd + "/" + name + " missing")
                continue
            same = (a["fell_at_s"] is None) == (b["fell_at_s"] is None) and a["error"] == b["error"] \
                and abs(a["x_end_m"] - b["x_end_m"]) <= max(0.1, 0.05 * abs(a["x_end_m"]))
            if rnd == "stop":
                same = same and a["stop_pass"] == b["stop_pass"]
            if not same:
                diff.append(rnd + "/" + name)
    print("BOTINFO-RESULT go2 rounds 2-3 %s mujoco %s %s%s" % (
        "MATCH" if not diff else "DIFFERS", mujoco.__version__, platform.machine(),
        "" if not diff else " (" + ", ".join(diff) + ")"))
