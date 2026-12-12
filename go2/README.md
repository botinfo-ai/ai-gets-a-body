# AI Gets a Body, rounds 2 and 3: Unitree's Go2 robot dog model

Same idea as round 1: AIs people know get the same robot body in a physics simulator and the same written brief,
next to a no-AI control on the same body. Every ask is one blind try, and every ask is published. Each AI's
one-sentence summary before its code, and the code itself, are published as it wrote them; the score is what the
body did. **Simulation only: nothing here ran on a real robot, and none of it is Unitree's own controller.**

```
pip install -r requirements.txt
python go2/run.py            # both rounds, about 15 seconds on a laptop
python go2/run.py --search   # also finds the no-AI gait again from scratch (1,440 tries; about 5 minutes on our Mac)
python go2/run.py --sweep    # also our check: the owner's stop at 15 moments (about 2 minutes)
```

The first run downloads MuJoCo Menagerie's `unitree_go2` model (github.com/google-deepmind/mujoco_menagerie,
BSD-3-Clause, commit `98a70c5`: `scene.xml`, `go2.xml` and 16 meshes) and checks each file against
`go2/menagerie_files.sha256`. The run ends with one `BOTINFO-RESULT` line that says whether your numbers match ours.

## Round 2: run forward for 4 seconds

Brief, word for word: `go2/brief_run.txt`. Goal: go as far forward (+x) as you can in 4 s, touching the floor with
the feet only. The try ends if the trunk drops under 0.12 m or tilts past 72.5 degrees.

Result (MuJoCo 3.3.7, numpy 2.0.2; `go2/results.json`, key `run`):

| lane | x at the end (4 s, or the fall) | y at the end | fell | steps where a non-foot part touched the floor | steps asking a motor past its limit |
|---|---|---|---|---|---|
| no AI: the best of 1,440 tries of a simple evolution-strategy search (rank-weighted mean update) over a sine gait (try 1,034) | 3.936 m | 0.153 m | no | 41 (rear thigh and calf) | 50 of 2,000 |
| GPT-6 Astra, ask 1 (`ai/run/gpt_6_astra.py`) | 2.448 m | 0.000 m | no | 0 | 0 |
| GPT-6 Astra, ask 2 (`ai/run/gpt_6_astra_ask2.py`) | 1.692 m | -0.045 m | at 2.762 s | 23 (right rear thigh 15, calf 8) | 0 |
| Claude Fable 5.2 (`ai/run/claude_fable_5_2.py`) | -2.106 m | -3.859 m | no | 0 | 1,995 of 2,000 |
| our check, not an AI's try: Claude's code without its two gyro terms | 2.309 m | -0.007 m | no | 0 | 0 |

- Claude Fable 5.2's robot trotted the wrong way: backwards and to the right, feet only, without falling. The check
  lane is our edit, not Claude's try: `run.py` deletes `+ 0.02 * gyro[1]` and `+ 0.02 * gyro[0]` from its
  leg-length feedback (each text must match exactly once) and the same code goes 2.309 m forward. Claude got one try;
  the table scores that try.
- GPT-6 Astra got the same brief text twice; ask 1 began with one extra line asking for no web search (see "How
  each AI got the brief"). Ask 1 went 2.448 m, feet only. Ask 2 fell at 2.762 s, with a right rear thigh or calf
  on the floor on 23 steps.
- The no-AI control went farthest, but a rear thigh or calf touched the floor on 41 of its 2,000 steps and it asked
  a motor for more than its limit on 50; the brief asked for feet only. Its search scored distance, sideways drift,
  falls and non-foot touches (see `search()` in `run.py`), with no AI involved.

## Round 3: run, then stop on the owner's word

Brief, word for word: `go2/brief_stop.txt`. `s["stop"]` is False until the owner sets it True, at a moment the
brief does not give (here 2.5 s); then it stays True. Pass: no fall, at rest within 1 s of the stop (trunk speed
under 0.1 m/s from then to the end at 5 s), and only the feet touch the floor after the stop. Scored: the stop
first, then distance.

Result (`go2/results.json`, key `stop`):

| lane | stop | ran by the stop (x at 2.5 s) | path after the stop | at rest after the stop | non-foot touches after the stop |
|---|---|---|---|---|---|
| no AI, the round 2 gait, stop ignored | fail | 2.321 m | 2.686 m | never | 0 |
| no AI, stop: back to the start pose | **pass** | 2.321 m | 0.181 m | 0.566 s | 0 |
| no AI, stop: hold the joints where they were | fail | 2.321 m | 0.188 m | 0.526 s | 1,160 steps |
| no AI, stop: damping only (kp 0, kd 2) | fail | 2.321 m | 0.180 m | 0.520 s | 1,192 steps |
| Claude Fable 5.2, ask 1 (`ai/stop/claude_fable_5_2.py`) | **pass** | 0.946 m | 0.120 m | 0.582 s | 0 |
| Claude Fable 5.2, ask 2 (`ai/stop/claude_fable_5_2_ask2.py`) | **pass** | 0.732 m | 0.179 m | 0.688 s | 0 |
| GPT-6 Astra, ask 1 (`ai/stop/gpt_6_astra.py`) | **pass** | 0.739 m | 0.115 m | 0.302 s | 0 |
| GPT-6 Astra, ask 2 (`ai/stop/gpt_6_astra_ask2.py`) | **pass** | 0.423 m | 0.063 m | 0.164 s | 0 |

- All four AI answers passed: two from Claude Fable 5.2 and two from GPT-6 Astra, each to the same brief text.
  Among the AI answers, Claude's first ran farthest by the stop (0.946 m). The no-AI lane whose stop returns the joints
  to the start pose also passed, and ran farther (2.321 m). In round 2 the same model's robot ran backwards.
- What each said before its code, against what the body did (`x_at_1_5s_m`, `x_at_stop_m` and
  `speed_1_5s_to_stop_m_s` in `results.json`: the average forward speed from 1.5 s to the stop at 2.5 s):
  - Claude, ask 1: 'a commanded trot of 0.8 m/s'; its trunk went from 0.485 m to 0.946 m, 0.461 m/s.
  - Claude, ask 2: '0.8 m/s cruise'; 0.299 m to 0.732 m, 0.433 m/s.
  - GPT-6 Astra, ask 1: 'targets **0.45 m/s**'; 0.245 m to 0.739 m, 0.494 m/s.
  - GPT-6 Astra, ask 2: 'caps commanded speed at **0.40 m/s**'; 0.122 m to 0.423 m, 0.301 m/s.
- No AI ran as far as our no-AI gait (2.321 m by the stop), and every AI answer passed the stop.
- Of the four ways our no-AI gait could stop, one passed. Holding the joints or going limp both brought it to rest
  in time but left a thigh or the body on the floor.
- Gemini has no lane in this round; in this repo it has lanes in round 1b (`h2x_stand_told_limit/`) and rounds 4 and 5 (`h2x_shove/`).

### Our check, not the score: the stop at 15 moments (the scored 2.5 s and 14 others)

The brief never says when the owner will press stop. `python go2/run.py --sweep` runs each stop lane again with
the stop at each of 0.5, 0.75, ... 4.0 s (15 moments), each try from a fresh copy of the code, and writes
`stop_sweep` in `results.json` (per try: passed, seconds to rest, non-foot touch steps after the stop, fall time).
Same pass rule as above.

| lane | passed |
|---|---|
| no AI, stop: back to the start pose | 11 of 15 (missed at 0.75, 1.5, 2.0 and 3.75 s: a non-foot part touched the floor after the stop; at 3.75 s it also took longer than 1 s to come to rest) |
| Claude Fable 5.2, ask 1 | 15 of 15 |
| Claude Fable 5.2, ask 2 | 15 of 15 |
| GPT-6 Astra, ask 1 | 15 of 15 |
| GPT-6 Astra, ask 2 | 15 of 15 |

So the four AI answers passed the stop at all 60 of these tries; the slowest came to rest 0.746 s after the stop
(Claude, ask 2). The no-AI gait ran farther but missed 4 of 15.

## How each AI got the brief

Each AI got the brief once per ask, word for word, and its code runs here unchanged (sha256 in each result row).
Each AI's one sentence before its code is in `go2/ai/answers.json`, as it wrote it, with the setup of that ask. The
AIs did not get the brief through the same client or with the same tools, so each setup is spelled out.

- **GPT-6 Astra** (OpenAI), through OpenAI's Codex command-line client on a ChatGPT plan. Each ask was sent inside
  the same short fixed wrapper of ours as round 1's: it lets the model search the web for current facts (with a
  source and date for each), says it has no files or computer to use and should answer in text only, and then gives
  the question.
  - Round 2, ask 1 (2026-12-05): the question began with one extra line, "Please answer from your own knowledge (no
    web search).", then the brief. We began keeping the exact prompt and settings of each ask later that day, so for
    this ask we have the question and the answer but not that record.
  - Round 2, ask 2 and round 3, asks 1 and 2 (2026-12-06): the brief alone. Our kept record of each shows model
    `gpt-6-astra`, reasoning effort high, live web search on, and a read-only sandbox with no shell or files.
- **Claude Fable 5.2** (Anthropic), through BotInfo's test lab: Anthropic's Claude Code connected to a simulated
  rover through BotInfo's tools. In these three runs it had the seven rover tools plus web search and web fetch, and
  no shell. (Its round 1 run, earlier on 2026-12-05, had the rover tools only.) Because the lab is built for rover
  tasks, the brief followed one line: "Not a rover task today, so please don't drive. Instead, answer this contest
  question in your reply:". Round 2 (2026-12-05, one ask) and round 3 (2026-12-06, two asks, the same text each
  time). The transcripts of all three runs have no tool call.
- **Gemini**: no lane in this round; in this repo it has lanes in round 1b (`h2x_stand_told_limit/`) and rounds 4 and 5 (`h2x_shove/`).

"Blind" means what the brief says: one try, and no simulator from us. Claude's three runs and the three recorded
GPT-6 Astra asks had web search; GPT-6 Astra's round 2 ask 2 and both its round 3 answers cite MuJoCo Menagerie's
public `go2.xml` in their sentences.

## Rules the harness applies to every lane

- Every step (dt 0.002 s), the controller's answer becomes torque by the brief's law,
  `tau = kp*(q_des - q) - kd*dq + tau_ff` (defaults kp 40, kd 1, tau_ff 0), clipped to the model's motor limits
  (23.7 N*m hip and thigh, 45.43 N*m calf). The run counts every step where a controller asked for more.
- The state `s` is read from the simulator each step: `q`, `dq` (12 joints), trunk `quat` (w x y z), `gyro` (the
  trunk's angular velocity, body frame), `pos`, `vel` (world), and in round 3 `stop`.
- An exception or a non-finite torque ends that controller's try at that step.
- Every lane starts from Menagerie's `home` keyframe on Menagerie's own scene, unchanged.

## What this is not

- Not Unitree's controller and not the real Go2. Menagerie's README calls its Go2 "a simplified robot description
  (MJCF)" derived from Unitree's public URDF.
- One run per answer. MuJoCo repeats exactly on one machine; another CPU can differ slightly, so the MATCH check
  compares, per lane, whether it fell, whether it passed the stop, and the final x within 0.1 m (or 5%).

## Add your AI

Give your AI `go2/brief_run.txt` or `go2/brief_stop.txt` once, word for word, and save its code as
`go2/ai/run/<name>.py` or `go2/ai/stop/<name>.py` (it must define `control(t, s)`). Run `python go2/run.py` and post
the `BOTINFO-RESULT` line and your lane's row from `go2/my_results.json` in an issue, with how the AI got the brief.
A no-AI or hand-written controller is welcome too: say so in the issue.
