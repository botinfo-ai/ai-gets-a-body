# AI Gets a Body, round 1b, our check (not the score): does a told-limit result depend on the 0.005 s step?
#
#   python h2x_stand_told_limit/rate_check.py
#
# Round 1's own check (h2x_stand/pd_rate_check.py) found that two untold falls depend on the 0.005 s step: with the
# physics and the motor law, tau = kp*(q_des - q) - kd*dq + tau_ff, both worked out every 0.001 s (control() still
# called every 0.005 s, its outputs held in between), both stood. It changes the physics step and the motor law
# together, so it cannot say which of the two the falls depend on. This runs every told answer, and the no-AI
# hold, with every motor capped at the told 15%, both ways. It imports pd_rate_check.py unchanged and changes one
# thing, the cap. Our rows are in rate_check.json; yours go to my_rate_check.json. Simulation only.
import importlib.util, json, os, platform, sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAND = os.path.join(os.path.dirname(HERE), "h2x_stand")
sys.path.insert(0, STAND)
_spec = importlib.util.spec_from_file_location("pd_rate_check", os.path.join(STAND, "pd_rate_check.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
R = P.R   # h2x_stand/run.py, as pd_rate_check imported it

TOLD_CAP = 0.15
_build = R.build


def capped(xml):
    M, perm, eff, kp0, kd0, home = _build(xml)
    return M, perm, eff * TOLD_CAP, kp0, kd0, home


if __name__ == "__main__":
    xml = R.fetch()
    R.build = capped   # every motor's limit times 0.15 for every lane below (run_rate clips each torque to it)
    lanes = [("no-ai", None)] + [(os.path.basename(p)[:-3], p) for p in
                                 sorted(__import__("glob").glob(os.path.join(HERE, "ai", "*.py")))]
    out = {}
    for name, path in lanes:
        out[name] = {}
        for label, sub in (("every_0.005s", 1), ("every_0.001s", 5)):
            if path is None:   # no AI: hold the start pose with the brief's default gains
                home = R.build(xml)[5].copy()
                ctrl = lambda t, s: {"q_des": home}
            else:
                ctrl = R.load_ai(path)[0]   # a fresh module every run
            out[name][label] = P.run_rate(xml, ctrl, sub)
            print(name, label, json.dumps(out[name][label]))
    json.dump({"told_cap": TOLD_CAP, "lanes": out}, open(os.path.join(HERE, "my_rate_check.json"), "w"), indent=1)
    pub_path, verdict = os.path.join(HERE, "rate_check.json"), "no published rows to compare"
    if os.path.exists(pub_path):
        pub = json.load(open(pub_path))["lanes"]
        same = set(pub) == set(out)
        for n in out if same else []:
            for label in out[n]:
                a, b = pub[n][label], out[n][label]
                fa = [v for v in (a["first_nonfoot_touch_s"], a["head_under_05m_s"]) if v is not None]
                fb = [v for v in (b["first_nonfoot_touch_s"], b["head_under_05m_s"]) if v is not None]
                same = same and a["stood_10s"] == b["stood_10s"] and bool(fa) == bool(fb) and (
                    not fa or abs(min(fa) - min(fb)) <= 0.05)
        verdict = "published MATCH" if same else "published DIFFERENT"

    def row(label):
        parts = []
        for n, o in out.items():
            r = o[label]
            fell = [v for v in (r["first_nonfoot_touch_s"], r["head_under_05m_s"]) if v is not None]
            parts.append("%s %s" % (n, "stood 10 s" if r["stood_10s"] else "fell %.3f s" % min(fell) if fell
                                    else "error"))
        return "; ".join(parts)
    print("BOTINFO-RESULT ai-gets-a-body/h2x_stand_told_limit/rate_check | cap 15%% | physics and motor law every 0.005 s: "
          "%s | both every 0.001 s: %s | %s | mujoco %s numpy %s | %s %s py%s"
          % (row("every_0.005s"), row("every_0.001s"), verdict, mujoco.__version__, np.__version__,
             platform.system(), platform.machine(), platform.python_version()))
