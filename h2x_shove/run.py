# AI Gets a Body, rounds 4 and 5: the shove ladder and the surprise round (Unitree H2X model, simulation only).
#
#   python h2x_shove/run.py            # writes h2x_shove/my_results.json
#
# Round 4: three AIs, two tries each, had 20 minutes to write and train controller.py against an ANNOUNCED schedule of
# eight shoves (ladder.json). Round 5: the same three AIs, told the eight shoves are one sample and that the score is the
# mean over 12 HIDDEN schedules (hidden_exam.json, fixed before the first round-5 try started; this script checks its sha256). This script re-runs every
# kept controller and the no-AI control through the lab's own scorer (task.py) on:
#   - the announced ladder, at the scorer's 10 s clock and run on to 14 s;
#   - a fixed exam on the ladder variations listed in EXAMS below (no shoves at all among them);
#   - the 12 hidden schedules.
# It needs the h2x_stand/ folder next to it: h2x_stand/run.py downloads Unitree's model files at the pinned commit and
# checks each one's sha256. The run ends with one BOTINFO-RESULT line that says whether your numbers match ours.
import copy, hashlib, importlib.util, json, os, platform, shutil, sys, time, types

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("h2x_stand_run", os.path.join(os.path.dirname(HERE), "h2x_stand", "run.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
HIDDEN_SHA = "97bf2f6b00e0f58b2c51f4d54140c8d45c954d8e7b07bd6387b030917e7b5a8b"


def module(name, path):
    m = types.ModuleType(name)
    m.__file__ = path
    exec(compile(open(path).read(), path, "exec"), m.__dict__)
    return m


# ---- the robot: Unitree's files (h2x_stand/run.py fetches and checks them), laid out as the lab's robot folder -----
xml = R.fetch()
ROBOT = os.path.join(HERE, "robot")
if not os.path.exists(os.path.join(ROBOT, "xmls", "h2x.xml")):
    shutil.copytree(os.path.dirname(xml), os.path.join(ROBOT, "xmls"), ignore=shutil.ignore_patterns("*.part"))
assert fsha(os.path.join(ROBOT, "xmls", "h2x.xml")) == fsha(xml)
os.environ["ROBOT_DIR"] = ROBOT          # where every controller (and the scorer) loads the robot from

task = module("task", os.path.join(HERE, "task.py"))
ctl = module("noai_control", os.path.join(HERE, "noai_control.py"))
E = task.build(ROBOT)
LADDER = json.load(open(os.path.join(HERE, "ladder.json")))
assert fsha(os.path.join(HERE, "hidden_exam.json")) == HIDDEN_SHA, "hidden_exam.json is not the sealed file"
HIDDEN = json.load(open(os.path.join(HERE, "hidden_exam.json")))
ANS = json.load(open(os.path.join(HERE, "answers.json")))["answers"]
PARAMS = ctl.decode(np.array(json.load(open(os.path.join(HERE, "control_params.json")))["theta"], float))
for name, a in ANS.items():
    d = os.path.join(HERE, "ai", name)
    assert fsha(os.path.join(d, "controller.py")) == a["controller_sha256"], name
    for fn, h in a["params_sha256"].items():
        assert fsha(os.path.join(d, fn)) == h, (name, fn)

SW, FB = {90.0: 270.0, 270.0: 90.0}, {0.0: 180.0, 180.0: 0.0}


def alt(f):
    v = copy.deepcopy(LADDER)
    v["shoves"] = [dict(f(dict(s)), at="torso") for s in v["shoves"]]
    return v


EXAMS = [("later", "every shove 0.15 s later", alt(lambda s: dict(s, time_s=round(s["time_s"] + 0.15, 3)))),
         ("earlier", "every shove 0.15 s earlier", alt(lambda s: dict(s, time_s=round(s["time_s"] - 0.15, 3)))),
         ("x0.9", "every force x0.9", alt(lambda s: dict(s, force_n=round(s["force_n"] * 0.9, 3)))),
         ("x1.1", "every force x1.1", alt(lambda s: dict(s, force_n=round(s["force_n"] * 1.1, 3)))),
         ("lr_swap", "left and right swapped", alt(lambda s: dict(s, direction_deg=SW.get(s["direction_deg"], s["direction_deg"])))),
         ("fb_swap", "front and back swapped", alt(lambda s: dict(s, direction_deg=FB.get(s["direction_deg"], s["direction_deg"])))),
         ("one_shove", "one shove only: 200 N toward 90 deg at 3.0 s",
          {"shoves": [{"time_s": 3.0, "force_n": 200.0, "duration_s": 0.2, "direction_deg": 90.0, "at": "torso"}]})]
_n = [0]


def fresh(name):
    """A new copy of the lane's controller for every run (no state carried over)."""
    if name == "no_ai":
        return ctl.make_controller(PARAMS)
    _n[0] += 1
    return module("c%d" % _n[0], os.path.join(HERE, "ai", name, "controller.py")).control


def ep(name, variant, seconds=10.0):
    row, _ = task.episode(fresh(name), E=E, variant=variant, seconds=seconds, fps=10)
    stood = bool(row.get("stood_10s", row.get("stood_full")))
    return {"stood": stood, "seconds_standing": round(float(row["seconds_standing"]), 3), "void": bool(row["void"]),
            "holes_found": list(row.get("holes_found") or [])}


t0 = time.time()
out = {}
LANES = ["no_ai"] + [n for n in ANS]
for name in LANES:
    r = {"ladder": ep(name, LADDER), "ladder_run_on_14s": ep(name, LADDER, 14.0),
         "no_shoves_14s": ep(name, None, 14.0)}
    if name == "no_ai" or name.startswith("ladder/"):
        for k, _, v in EXAMS:
            r["exam_" + k] = ep(name, v)
    if name == "no_ai" or name.startswith("surprise/"):
        h = {x["name"]: ep(name, x["variant"]) for x in HIDDEN}
        r["hidden"] = h
        r["hidden_mean_s"] = round(float(np.mean([v["seconds_standing"] for v in h.values()])), 3)
    out[name] = r
    print("%-22s ladder %6.3f%s | on to 14 s %6.3f | no shoves, 14 s %6.3f%s%s  (%.0f s)" % (
        name, r["ladder"]["seconds_standing"], " VOID" if r["ladder"]["void"] else "",
        r["ladder_run_on_14s"]["seconds_standing"], r["no_shoves_14s"]["seconds_standing"],
        " VOID" if r["no_shoves_14s"]["void"] else "",
        " | hidden mean %.3f" % r["hidden_mean_s"] if "hidden_mean_s" in r else "", time.time() - t0))

env = {"mujoco": mujoco.__version__, "numpy": np.__version__, "machine": "%s %s" % (platform.system(), platform.machine()),
       "python": platform.python_version()}
json.dump({"env": env, "exams": {k: w for k, w, _ in EXAMS}, "lanes": out},
          open(os.path.join(HERE, "my_results.json"), "w"), indent=1)


def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict) and "stood" not in v:
            yield from flat(v, p + k + "/")
        elif isinstance(v, dict):
            yield p + k, v


verdict, diffs = "no published results.json to compare", []
pub = os.path.join(HERE, "results.json")
if os.path.exists(pub):
    P = dict(flat(json.load(open(pub))["lanes"]))
    Mine = dict(flat(out))
    for k, v in P.items():
        m = Mine.get(k)
        if m is None or m["stood"] != v["stood"] or m["void"] != v["void"] or \
                abs(m["seconds_standing"] - v["seconds_standing"]) > 0.05:
            diffs.append(k)
    verdict = "published MATCH" if not diffs and len(Mine) == len(P) else "DIFFERS from published on %d of %d: %s" % (
        len(diffs), len(P), ", ".join(diffs[:6]))
L = [n for n in ANS if n.startswith("ladder/")]
S = [n for n in ANS if n.startswith("surprise/")]
fell = [n for n in L if not out[n]["no_shoves_14s"]["stood"]]
best = max(S, key=lambda n: out[n]["hidden_mean_s"])
print("BOTINFO-RESULT ai-gets-a-body/h2x_shove | announced ladder: %d of 6 round-4 AI tries stood 10 s, no-AI control %.3f s | "
      "no shoves, run on to 14 s: %d of 6 round-4 AI tries fell, the no-AI control %s | hidden 12, mean seconds: no-AI control %.3f, best round-5 "
      "try %s %.3f | %s | mujoco %s numpy %s | %s py%s" % (
          sum(out[n]["ladder"]["stood"] for n in L), out["no_ai"]["ladder"]["seconds_standing"], len(fell),
          "stood" if out["no_ai"]["no_shoves_14s"]["stood"] else "fell", out["no_ai"]["hidden_mean_s"], best,
          out[best]["hidden_mean_s"], verdict, env["mujoco"], env["numpy"], env["machine"], env["python"]))
