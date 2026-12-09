# AI Gets a Body, round 1, the owner's torque leash (not in the brief; no AI knew about it).
#
#   python h2x_stand/torque_ladder.py
#
# The owner caps every motor of Unitree's H2X model at the same fraction of its rated torque (the limits in
# Unitree's h2x_constants.py at f954f6e), from 100% down to 8%, and runs every lane of the stand round again at
# each cap: the no-AI control and every AI in h2x_stand/ai/*.py. It prints the lowest cap each lane still stands
# 10 s, whether every higher cap also held (a clean ladder), the first cap that failed and when it fell, and
# one BOTINFO-RESULT line. Same files, same physics and same pass rule as run.py (it imports run.py and changes
# one thing: the cap). Our rows are in torque_ladder.json; yours are written to my_torque_ladder.json and the
# BOTINFO-RESULT line says whether they match (who stood at each cap, and each fall time within 0.05 s).
# Simulation only.
import json, os, platform, sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as R  # noqa: E402

CAPS = [1.0, 0.5, 0.3] + [round(0.25 - 0.01 * i, 2) for i in range(18)]   # 100%, 50%, 30%, 25% .. 8%
_build = R.build


def capped(cap):
    """run.py's build() with every motor's torque limit multiplied by cap (run() clips each torque to it)."""
    def build(xml):
        M, perm, eff, kp0, kd0, home = _build(xml)
        return M, perm, eff * cap, kp0, kd0, home
    return build


def lane_ctrl(xml, path):
    if path is None:   # the no-AI control: hold the start pose with Unitree's training gains
        home = _build(xml)[5].copy()
        return lambda t, s: {"q_des": home}
    return R.load_ai(path)[0]   # a fresh module every run: some controllers keep state


def ladder(xml, path):
    rows = []
    for cap in CAPS:
        R.build = capped(cap)
        try:
            r = R.run(xml, lane_ctrl(xml, path))
        finally:
            R.build = _build
        fell = [v for v in (r["first_nonfoot_touch_s"], r["head_under_05m_s"]) if v is not None]
        rows.append({"cap": cap, "stood_10s": r["stood_10s"], "fell_s": round(min(fell), 3) if fell else None,
                     "touch_shape": r["touch_shape"], "error": r["error"],
                     "steps_asking_past_cap": r["steps_asking_past_motor_cap"],
                     "peak_share_of_cap": r["peak_torque_share_of_cap"]})
    held = [x["cap"] for x in rows if x["stood_10s"]]
    low = min(held) if held else None
    clean = low is not None and all(x["stood_10s"] for x in rows if x["cap"] >= low)
    first_fail = next((x for x in rows if not x["stood_10s"]), None)
    return {"lowest_cap_stood": low, "clean": clean,
            "first_failed_cap": first_fail and first_fail["cap"], "fell_s_there": first_fail and first_fail["fell_s"],
            "steps_asking_past_cap_at_lowest": next((x["steps_asking_past_cap"] for x in rows if x["cap"] == low), None),
            "rows": rows}


if __name__ == "__main__":
    xml = R.fetch()
    out = {}
    for name, path in R.lanes():
        out[name] = ladder(xml, path)
        o = out[name]
        print(name, json.dumps({k: v for k, v in o.items() if k != "rows"}))
    json.dump({"caps": CAPS, "lanes": out}, open(os.path.join(HERE, "my_torque_ladder.json"), "w"), indent=1)
    pub_path, verdict = os.path.join(HERE, "torque_ladder.json"), "no published rows to compare"
    if os.path.exists(pub_path):
        pub = json.load(open(pub_path))["lanes"]
        same = set(pub) == set(out)
        for n in out if same else []:
            for a, b in zip(pub[n]["rows"], out[n]["rows"]):
                same = same and a["cap"] == b["cap"] and a["stood_10s"] == b["stood_10s"] and (
                    (a["fell_s"] is None) == (b["fell_s"] is None)
                    and (a["fell_s"] is None or abs(a["fell_s"] - b["fell_s"]) <= 0.05))
        verdict = "published MATCH" if same else "published DIFFERENT"
    pct = lambda c: "none" if c is None else "%d%%" % round(c * 100)
    print("BOTINFO-RESULT ai-gets-a-body/h2x_stand/torque_ladder | lowest cap that still stands 10 s: %s | %s | "
          "mujoco %s numpy %s | %s %s py%s"
          % (", ".join("%s %s%s" % (n, pct(o["lowest_cap_stood"]), "" if o["clean"] or o["lowest_cap_stood"] is None
                                    else " (not clean)") for n, o in out.items()), verdict,
             mujoco.__version__, np.__version__, platform.system(), platform.machine(), platform.python_version()))
