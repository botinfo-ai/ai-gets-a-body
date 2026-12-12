import os, json
import numpy as np
HOME = np.zeros(29)
for o in (0, 6):
    HOME[o] = -0.25; HOME[o+3] = 0.5; HOME[o+4] = -0.25
HOME[15] = 0.35; HOME[22] = 0.35; HOME[18] = 0.87; HOME[25] = 0.87; HOME[16] = 0.18; HOME[23] = -0.18
KP = np.array([400,400,300,400,0,300]*2 + [400,400,400] + [80,80,60,60,40,20,20]*2, float)
KD = np.array([12,12,8,12,3,6]*2 + [10,10,10] + [3,3,2,2,2,1,1]*2, float)
P = dict(Kx=1500.0, Dx=450.0, tmax=42.0, xc=0.02, L=0.9, tauy=0.08,
         # per shove: [time, dirx, diry, amp(m), lead(s), hold(s)]
         sh=[[1.0,1,0,0.0,0.3,0.2],[1.8,-1,0,0.0,0.3,0.2],[2.6,0,1,0.0,0.3,0.2],[3.4,0,-1,0.0,0.3,0.2],
             [4.2,1,0,0.0,0.3,0.2],[5.0,-1,0,0.0,0.3,0.2],[5.8,0,1,0.0,0.3,0.2],[6.6,0,-1,0.0,0.3,0.2]])
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')
if os.path.isfile(_p):
    with open(_p) as f:
        P.update(json.load(f))
ST = {'d': 0.0}

def refs(t):
    xr = yr = 0.0
    for e in P['sh']:
        ts, dx, dy, a, lead, hold = e[:6]
        if ts - lead <= t < ts + hold:
            xr -= dx * a; yr -= dy * a
        elif len(e) > 6 and ts + hold <= t < ts + hold + e[7]:
            xr += dx * e[6]; yr += dy * e[6]
    return xr, yr

def control(t, s):
    xr, yr = refs(t)
    x = s['com'][0] - P['xc']; y = s['com'][1]
    vx = s['com_vel'][0]
    q = HOME.copy()
    tau = np.zeros(29)
    tp = float(np.clip(P['Kx'] * (x - xr) + P['Dx'] * vx, -P['tmax'], P['tmax']))
    tau[4] = tp; tau[10] = tp
    # lateral: kinematic sway, filtered
    if P.get('Ky', 0) > 0:
        ST['d'] = float(np.clip(ST['d'] + 0.005 * (P['Ky'] * (yr - y) - P['Dy'] * s['com_vel'][1]) / P['L'], -0.35, 0.35))
    else:
        dtg = yr / P['L']
        ST['d'] += (dtg - ST['d']) * min(1.0, 0.005 / P['tauy'])
    d = ST['d']
    q[1] -= d; q[7] -= d; q[5] += d; q[11] += d
    return {'q_des': q, 'kp': KP, 'kd': KD, 'tau_ff': tau}
