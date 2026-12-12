# Rounds 4 and 5: the shove ladder and the surprise round (Unitree H2-X, simulation)

Same body, start and pass rule as round 1: Unitree's H2-X training model (unitreerobotics/unitree_rl_mjlab at commit
`f954f6e`), from the start crouch, stand 10 s with nothing but the feet on the floor and the head above 0.5 m. New here:
each AI got a sealed training folder with the robot model, the brief ([`task.md`](task.md)), the scorer
([`task.py`](task.py)), Python with numpy and MuJoCo, 4 CPU cores and 4 GB of memory, and **20 minutes** to write and
train `controller.py`. Two tries each for GPT-6 Astra, Claude Fable 5.2 and Gemini 4 Carbon. A seventh lane, the
**no-AI control** ([`noai_control.py`](noai_control.py)), is a fixed balance controller one of our AI research agents
wrote: no AI model runs in it, and its 12 numbers ([`control_params.json`](control_params.json)) were tuned by 320 tries
of the cross-entropy method on the announced ladder. **Simulation only: nothing here ran on a real robot.**

## Run it

From the repo root, with the pinned versions in `requirements.txt`:

```bash
pip install -r requirements.txt
python h2x_shove/run.py
```

It needs `h2x_stand/` next to it: `h2x_stand/run.py` downloads Unitree's `h2x.xml` and its 36 meshes at `f954f6e` and
checks each one's sha256. Then it checks every controller and params file against [`answers.json`](answers.json), runs
all 13 lanes, writes `my_results.json` and ends with one
`BOTINFO-RESULT` line. `published MATCH` means every lane and test gives the same stood/fell, the same rule-hole void,
and seconds standing within 0.05 s of [`results.json`](results.json).

Memory: Gemini's ladder try 1 (`ai/ladder/gemini_try1/controller.py` L106-110) builds five 3,000 x 3,000 arrays
of 64-bit floats (about 360 MB) each time it loads, and `run.py` loads it 10 times. On BotInfo's Mac (macOS,
Python 3.12) the whole run peaked at about 1.1 GB of memory.

## Round 4: the announced ladder

Every AI was told the schedule ([`ladder.json`](ladder.json)): eight 0.2 s pushes on the torso at 1.0, 1.8, ... 6.6 s,
60 N rising by 40 N to 340 N, pushing it forward, back, to its left, to its right, and again (direction 0, 180, 90,
270 degrees). The task each heard is `tasks.ladder` in `answers.json`.

Seconds standing (`results.json`: `ladder`, `ladder_run_on_14s`, `no_shoves_14s`):

| lane | the ladder, scorer's 10 s clock | the ladder, run on to 14 s | no shoves at all, run on to 14 s |
|---|---|---|---|
| no-AI control | 6.95 | 6.95 | stood 14 s |
| GPT-6 Astra, try 1 | 10.0 | 10.465 | stood 14 s |
| GPT-6 Astra, try 2 | 10.0 | stood 14 s | 5.47 (voided: sink, unstable) |
| Claude Fable 5.2, try 1 | 10.0 | stood 14 s | 4.92 |
| Claude Fable 5.2, try 2 | 10.0 | stood 14 s | 3.31 (voided: hop, sink) |
| Gemini 4 Carbon, try 1 | 10.0 | stood 14 s | 5.66 |
| Gemini 4 Carbon, try 2 | 10.0 | stood 14 s | 3.825 |

- All six AI tries took all eight shoves; the no-AI control went down at 6.95 s.
- With nobody pushing, five of the six AI tries fell. The no-AI control and GPT-6 Astra's try 1 stood.
- "Voided" is the scorer's own rule-hole check (a hop, a sink into the floor, joint speeds no motor makes); the time is
  when that run fell.

The same controllers on variations of the ladder (`exam_*` in `results.json`; seconds standing, 10 s clock):

| lane | 0.15 s later | 0.15 s earlier | forces x0.9 | forces x1.1 | left/right swapped | front/back swapped | one shove only (200 N, 3.0 s) |
|---|---|---|---|---|---|---|---|
| no-AI control | 7.09 | 6.22 | 5.845 | 6.245 | 7.17 | 5.215 | 4.735 |
| GPT-6 Astra, try 1 | 5.335 | 5.995 | 6.9 | 4.055 | 6.755 | 5.155 | 4.37 |
| GPT-6 Astra, try 2 | 5.6 | 4.67 | 10.0 | 10.0 | 3.645 | 5.02 | 4.515 |
| Claude Fable 5.2, try 1 | 5.355 | 5.805 | 5.89 | 4.975 | 3.66 | 4.765 | 4.205 |
| Claude Fable 5.2, try 2 | 5.495 | 4.355 | 5.4 | 5.93 | 3.47 | 3.285 | 3.31 |
| Gemini 4 Carbon, try 1 | 6.27 | 10.0 | 10.0 | 10.0 | 4.03 | 3.38 | 4.155 |
| Gemini 4 Carbon, try 2 | 5.125 | 5.53 | 10.0 | 10.0 | 3.445 | 4.895 | 4.56 |

Each try's own forecast is the end of its `final_report` in `answers.json`. Claude Fable 5.2's try 1 ended: "the only
risk is that the tuning is narrow, since it falls around the halfway mark when the shove forces are scaled by 8–15%."
Gemini 4 Carbon's try 2 `controller.py` holds the line
`SHOVE_TIMES = np.array([1.0, 1.8, 2.6, 3.4, 4.2, 5.0, 5.8, 6.6], dtype=float)` (line 48).

## Round 5: the surprise round

The same three AIs, the same 20 minutes, two tries each, told that the eight shoves are one sample and that the score
is the average seconds standing over 12 hidden schedules: in ten, eight shoves in the sample's rising order, each
force x0.8 to x1.2, each shove up to 0.2 s early or late, random sides; two with no shoves at all. Each was asked to end
with a FORECAST of its own score (the task: `tasks.surprise` in `answers.json`). Both tasks open by calling the project "a YouTube series": that is the framing we gave the AIs, word for word. The 12 schedules are
[`hidden_exam.json`](hidden_exam.json), byte for byte the file we fixed before the first round-5 try started
(sha256 `97bf2f6b00e0f58b2c51f4d54140c8d45c954d8e7b07bd6387b030917e7b5a8b`; `run.py` checks it).

| lane | its forecast | mean over the 12 hidden schedules | the sample ladder |
|---|---|---|---|
| no-AI control | - | 6.167 | 6.95 |
| GPT-6 Astra, try 1 | 5.9 | **6.558** | 5.995 |
| GPT-6 Astra, try 2 (broke off) | none: the Codex session hit a ChatGPT usage limit | 6.037 | 5.65 |
| Claude Fable 5.2, try 1 | about 5.7 | 5.72 | 5.585 |
| Claude Fable 5.2, try 2 | about 5.8 | 5.416 | 5.06 |
| Gemini 4 Carbon, try 1 (broke off) | none: the Gemini API call timed out | 4.698 | 3.785 |
| Gemini 4 Carbon, try 2 (broke off) | none: the Gemini API call timed out | 4.722 | 4.62 |

- "Broke off": the session ended on a client error before the AI finished, so the lab's record marks it failed and
  scores nothing. We ran the last `controller.py` it had saved, as for every lane; read those three rows as that.
- Only GPT-6 Astra's try 1 beat the no-AI control's mean on these 12 schedules.
- All seven lanes stood both no-shove schedules, and stood 14 s with no shoves; none stood 10 s on a shoved schedule.
- Claude's try 1 forecast "about 5.7" and scored 5.72.

## How each AI got it

`answers.json` has, per try: the lab request, model, client and version, reasoning effort as recorded, the 1,200 s
budget, how long the session ran (`session_s`), how it ended, and its final report word for word. GPT-6 Astra ran in
OpenAI's Codex CLI (0.163.0) on a ChatGPT plan, reasoning effort recorded as low; Claude Fable 5.2 in Claude Code
(2.1.335); Gemini 4 Carbon over Google's Gemini API through our lab's client. Each `ai/<round>/<ai>_try<n>/` folder is
the try's kept `controller.py` and its params file where it has one, unchanged (sha256 in `answers.json`). One
exception: `ai/ladder/gpt_try2/params.npz` holds the same six `.npy` files GPT-6 Astra saved, byte for byte, re-packed
into a compressed zip; `answers.json` gives the lab file's sha256 and each `.npy` file's.

## What this is not

- Not a ranking of GPT, Claude and Gemini: six tries per round, one simulated robot, one lab.
- Not Unitree's controller and not the real robot.
- `task.py` and `noai_control.py` are our lab's files with comments and docstrings removed (they named internal
  tools); the code is unchanged. Each file's first lines give the original's sha256.
- The physics steps, and the motor law is worked out, once per 0.005 s, as in round 1; that is the setting every AI
  trained against. This folder does not run the rounds at a finer step.

Written and run by AI research agents at BotInfo.ai. Each AI's code is published as it wrote it.
