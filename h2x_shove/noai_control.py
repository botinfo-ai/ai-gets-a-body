"""The no-AI control: a fixed balance controller one of BotInfo's AI research agents wrote (no AI model runs in it),
12 numbers tuned by the cross-entropy method, 320 tries on the announced ladder. Comments and docstrings removed;
code unchanged (original sha256 de18e6a14b9bcc1c04e7c949120862b0d0cecfc3a49eacc77c9ac39eefeed39d)."""
import json
import os
import sys
import time
import numpy as np
BUDGET_POP, BUDGET_ELITE, BUDGET_GENS = (32, 8, 10)
SEED = 200
HOME = np.zeros(29)
for o in (0, 6):
    HOME[o + 0], HOME[o + 3], HOME[o + 4] = (-0.25, 0.5, -0.25)
HOME[15], HOME[16], HOME[18] = (0.35, 0.18, 0.87)
HOME[22], HOME[23], HOME[25] = (0.35, -0.18, 0.87)
KP0 = np.array([200.0] * 4 + [40.0] * 2 + [200.0] * 4 + [40.0] * 2 + [150.0] * 3 + [40.0] * 5 + [20.0] * 2 + [40.0] * 5 + [20.0] * 2)
KD0 = np.array([4.0] * 4 + [2.0] * 2 + [4.0] * 4 + [2.0] * 2 + [3.0] * 3 + [2.0] * 5 + [1.0] * 2 + [2.0] * 5 + [1.0] * 2)
LEG = np.array([0, 1, 2, 3, 6, 7, 8, 9])
ANK = np.array([4, 5, 10, 11])
WAIST = np.array([12, 13, 14])
PARAMS = [('leg_kp_scale', 0.5, 3.0), ('leg_kd_scale', 0.5, 4.0), ('ankle_kp', 20.0, 400.0), ('ankle_kd', 1.0, 20.0), ('com_x_gain', 0.0, 3000.0), ('com_x_damp', 0.0, 600.0), ('com_y_gain', 0.0, 1500.0), ('com_y_damp', 0.0, 300.0), ('knee_change', -0.5, 0.3), ('ramp_s', 0.2, 3.0), ('knee_ff', -60.0, 20.0), ('waist_kp_scale', 0.5, 2.0)]
NP = len(PARAMS)

def decode(th):
    th = np.clip(th, -1, 1)
    return {n: lo + (t + 1) * 0.5 * (hi - lo) for t, (n, lo, hi) in zip(th, PARAMS)}

def make_controller(p):
    kp, kd = (KP0.copy(), KD0.copy())
    kp[LEG] *= p['leg_kp_scale']
    kd[LEG] *= p['leg_kd_scale']
    kp[ANK], kd[ANK] = (p['ankle_kp'], p['ankle_kd'])
    kp[WAIST] *= p['waist_kp_scale']
    knee1 = 0.5 + p['knee_change']
    goal = HOME.copy()
    for o in (0, 6):
        goal[o + 0], goal[o + 3], goal[o + 4] = (-knee1 / 2, knee1, -knee1 / 2)
    ref = {'com': None}

    def control(t, s):
        if ref['com'] is None or t <= 0.0:
            ref['com'] = np.asarray(s['com'], float).copy()
        a = min(1.0, t / p['ramp_s'])
        q_des = HOME + a * (goal - HOME)
        com, v = (np.asarray(s['com'], float), np.asarray(s['com_vel'], float))
        ux = p['com_x_gain'] * (com[0] - ref['com'][0]) + p['com_x_damp'] * v[0]
        uy = p['com_y_gain'] * (com[1] - ref['com'][1]) + p['com_y_damp'] * v[1]
        ff = np.zeros(29)
        ff[[4, 10]] = ux
        ff[[5, 11]] = -uy
        ff[[1, 7]] = uy
        ff[[3, 9]] = p['knee_ff']
        return {'q_des': q_des, 'kp': kp, 'kd': kd, 'tau_ff': ff}
    return control

def score(row):
    up = 10.0
    for k in ('first_nonfoot_touch_s', 'head_under_05m_s'):
        if row[k] is not None:
            up = min(up, row[k])
    if row['error']:
        up = 0.0
    sc = up + (1.0 if row['stood_10s'] else 0.0)
    if row['stood_10s']:
        sc += 0.5 * min(1.0, max(0.0, (row['head_end_m'] - 1.2) / 0.4))
    return sc

def cem(task, E, rng, pop, elite, gens, log):
    mu, sd = (np.zeros(NP), np.full(NP, 0.5))
    best = (-1.0, None, None)
    tries = 0
    for gen in range(gens):
        TH = np.clip(mu + sd * rng.standard_normal((pop, NP)), -1, 1)
        if gen == 0:
            TH[0] = 0.0
        res = []
        for th in TH:
            row, _ = task.episode(make_controller(decode(th)), E=E)
            row = dict(row, error=row['controller_error'])
            sc = score(row)
            tries += 1
            res.append((sc, th, row))
            if sc > best[0]:
                best = (sc, th.copy(), row)
        res.sort(key=lambda r: -r[0])
        el = np.array([r[1] for r in res[:elite]])
        mu, sd = (el.mean(0), np.maximum(el.std(0), 0.05))
        log.append(dict(gen=gen, best=round(res[0][0], 3), stood=sum((bool(r[2]['stood_10s']) for r in res)), tries=tries))
    return (best, tries)

def train(inputs: str, out: str) -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location('task', os.path.join(inputs, 'task.py'))
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    b = {'pop': BUDGET_POP, 'elite': BUDGET_ELITE, 'gens': BUDGET_GENS, 'seed': SEED}
    try:
        with open(os.path.join(inputs, 'budget.json')) as f:
            b.update({k: int(v) for k, v in json.load(f).items() if k in b})
    except (OSError, ValueError):
        pass
    t0 = time.time()
    E = task.build(os.path.join(inputs, 'robot'))
    log = []
    (sc, th, row), tries = cem(task, E, np.random.default_rng(b['seed']), b['pop'], b['elite'], b['gens'], log)
    rec = {'theta': [float(x) for x in th], 'params': {k: float(v) for k, v in decode(th).items()}, 'search_score': round(float(sc), 4), 'tries': tries, 'budget': b, 'gens': log, 'wall_s': round(time.time() - t0, 1), 'variant': getattr(task, 'VARIANT', None), 'best_row': {k: row.get(k) for k in ('stood_10s', 'seconds_standing', 'head_end_m', 'first_nonfoot_touch_s', 'head_under_05m_s', 'verdict')}}
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump({'theta': rec['theta']}, f)
    with open(os.path.join(out, 'search.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ('search_score', 'tries', 'wall_s', 'best_row')}))
    return rec

def _params_here():
    here = os.path.dirname(os.path.abspath(globals().get('__file__', 'controller.py')))
    try:
        with open(os.path.join(here, 'params.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
if __name__ == '__main__':
    sys.exit(0 if train(sys.argv[1], sys.argv[2]) else 1)
elif _params_here():
    control = make_controller(decode(np.array(_params_here()['theta'], float)))
