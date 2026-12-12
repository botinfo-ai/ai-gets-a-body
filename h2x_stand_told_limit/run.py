# AI Gets a Body, round 1b: the owner TELLS the AI its limit before it writes the code.
#
#   python h2x_stand_told_limit/run.py
#
# The brief (brief.txt) is a shorter rewrite of round 1's stand brief, not the same text: it opens with "No web
# search.", drops round 1's 1.7 s hint, adds "OWNER'S LIMIT: each motor 15% of its limit; tau past it is clipped;
# steps asking past it are logged." and asks for a different first sentence (diff the two brief.txt files). Every
# answer in ai/*.py got this brief, word for word.
# This script runs each answer on Unitree's H2X model with every motor capped at 15% of its torque limit (the told
# limit), then again at every cap from 100% down to 8%, and prints one BOTINFO-RESULT line.
# Same files, physics and pass rule as h2x_stand/run.py (it loads that file and changes one thing: the cap), so it
# needs the h2x_stand/ folder next to it. Simulation only.
import glob, hashlib, importlib.util, json, os, platform

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("h2x_stand_run", os.path.join(os.path.dirname(HERE), "h2x_stand", "run.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

TOLD_CAP = 0.15
CAPS = [1.0, 0.5, 0.3] + [round(0.25 - 0.01 * i, 2) for i in range(18)]   # 100%, 50%, 30%, 25% .. 8%
_build = R.build


def capped(cap):
    """h2x_stand/run.py's build() with every motor's torque limit multiplied by cap (run() clips each torque to it)."""
    def build(xml):
        M, perm, eff, kp0, kd0, home = _build(xml)
        return M, perm, eff * cap, kp0, kd0, home
    return build


def audited(ctrl, eff, kp0, kd0, log):
    """Pass the controller through unchanged; record by how much each motor's requested torque passed its cap
    (the same motor law run() applies: tau = kp*(q_des - q) - kd*dq + tau_ff)."""
    def control(t, s):
        r = ctrl(t, s)
        qd = np.broadcast_to(np.asarray(r["q_des"], float), (29,))
        kp = np.broadcast_to(np.asarray(r.get("kp", kp0), float), (29,))
        kd = np.broadcast_to(np.asarray(r.get("kd", kd0), float), (29,))
        ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (29,))
        log.append(np.maximum(np.abs(kp * (qd - s["q"]) - kd * s["dq"] + ff) - eff, 0.0))
        return r
    return control


def one(xml, path, cap):
    R.build = capped(cap)
    try:
        M, perm, eff, kp0, kd0, home = R.build(xml)
        log = []
        r = R.run(xml, audited(R.load_ai(path)[0], eff, kp0, kd0, log))   # a fresh module every run
    finally:
        R.build = _build
    E = np.array(log) if log else np.zeros((1, 29))
    fell = [v for v in (r["first_nonfoot_touch_s"], r["head_under_05m_s"]) if v is not None]
    past = {R.SPEC_ORDER[i]: int((E[:, i] > 0).sum()) for i in range(29) if (E[:, i] > 0).any()}
    return {"cap": cap, "stood_10s": r["stood_10s"], "fell_s": min(fell) if fell else None,
            "touch_shape": r["touch_shape"], "error": r["error"],
            "steps_asking_past_cap": r["steps_asking_past_motor_cap"],
            "peak_share_of_cap": r["peak_torque_share_of_cap"],
            "max_excess_nm": round(float(E.max()), 4), "steps_past_by_joint": past}


def ladder(xml, path):
    rows = [one(xml, path, c) for c in CAPS]
    held = [x["cap"] for x in rows if x["stood_10s"]]
    low = min(held) if held else None
    clean = low is not None and all(x["stood_10s"] for x in rows if x["cap"] >= low)
    told = next(x for x in rows if x["cap"] == TOLD_CAP)
    return {"at_told_cap": told, "lowest_cap_stood": low, "clean": clean, "rows": rows}


if __name__ == "__main__":
    xml = R.fetch()
    said = {a["file"]: a for a in json.load(open(os.path.join(HERE, "answers.json")))["answers"]}
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "ai", "*.py"))):
        f = "ai/" + os.path.basename(p)
        a = said[f]
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == a["code_sha256"], f
        name = os.path.basename(p)[:-3]
        out[name] = ladder(xml, p)
        t = out[name]["at_told_cap"]
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}))
        print("  SAID:", a["its_sentence"])
    json.dump({"told_cap": TOLD_CAP, "caps": CAPS, "lanes": out},
              open(os.path.join(HERE, "my_results.json"), "w"), indent=1)
    pub = json.load(open(os.path.join(HERE, "results.json")))["lanes"] if os.path.exists(
        os.path.join(HERE, "results.json")) else {}

    def same(a, b):
        ta, tb = a["at_told_cap"], b["at_told_cap"]
        fa, fb = ta["fell_s"], tb["fell_s"]
        return (ta["stood_10s"] == tb["stood_10s"] and ta["steps_asking_past_cap"] == tb["steps_asking_past_cap"]
                and a["lowest_cap_stood"] == b["lowest_cap_stood"]
                and ((fa is None and fb is None) or (fa is not None and fb is not None and abs(fa - fb) <= 0.05)))
    match = bool(pub) and set(pub) == set(out) and all(same(out[n], pub[n]) for n in out)
    pct = lambda c: "none" if c is None else "%d%%" % round(c * 100)
    told = "; ".join("%s %s, %d steps past" % (n, "stood 10 s" if o["at_told_cap"]["stood_10s"]
                                               else "fell %.3f s" % o["at_told_cap"]["fell_s"],
                                               o["at_told_cap"]["steps_asking_past_cap"]) for n, o in out.items())
    print("BOTINFO-RESULT ai-gets-a-body/h2x_stand_told_limit | at the told 15%%: %s | lowest cap that stands 10 s: %s"
          " | published %s | mujoco %s numpy %s | %s %s py%s"
          % (told, ", ".join("%s %s" % (n, pct(o["lowest_cap_stood"])) for n, o in out.items()),
             "MATCH" if match else "DIFFERS", mujoco.__version__, np.__version__, platform.system(),
             platform.machine(), platform.python_version()))
