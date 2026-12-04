# Coach v5: the deployed task distribution (route from anywhere + varied slots + obstacles)

**Simulated learners only.** Same population, protocol and pre-registered comparison as v4 (below): baselines
tuned on seed 900, evaluation on seeds 1 (in distribution) and 2 (held-out learner families).

## Task and how it is simulated (`rl/coach/task_v5.py`, `session_v5.py`, `route_batch.py`)
- **Episodes.**
  - Layouts come from `lofisim.slots.LayoutDist`: slot width, depth, angle and side; parked neighbour trailers and
    bollards as obstacles; cones; yard shape.
  - Starts are anywhere in the yard. Rigs come from `RigMixture`.
  - The route to the layout's set-up pose is planned with the deployed planner (`lofisim.route.Planner`,
    time cap 8 s). This is done offline, in 14 CPU processes, which is the **proxy** for online planning.
  - Training library: 768 layouts, 3069 starts, **2093 routes**. Held-out evaluation library: 256 different
    layouts, 1024 starts, **736 routes**. Planning took 1.0 h of CPU.
  - Only layouts where expert_v3 docks at ≥ 0.75 from the set-up pose are used. That is 96 % of training layouts
    and 98 % of evaluation layouts, with mean docking rates of 0.966 and 0.974.
- **Route phase.** Guidance = the route tracker. `BatchTracker` is a vectorized `lofisim.route.Tracker`; it matches
  the original to 1e-5 in steering, with identical legs and completion (tested).
  - The direction follows the route legs. A handoff happens when the route is finished and the rig has stopped.
  - **Proxy:** there is no online replanning. A route phase longer than 240 s aborts the attempt, which counts as a
    failed segment.
- **Dock phase.** Guidance = expert_v3 on the 32-key observation, in `lofisim.multi.MultiDockEnv` with that
  episode's layout. Training and tuning used `expert_v3.ts`. The final evaluation and the export use
  `expert_v3_1.ts` (same contract), as instructed. The coach was not retrained for v3_1.
- **Skill events.** The handoff counts as a passed segment, then C1, C2, C3. A route abort, rescue, timeout or hard
  stop counts as a failed segment.
- **Coach features.** `phase_route` = 1 during the route; box width and depth vary per layout.
- **Training.** Coach v5 uses the same recipe as v4 (structured MIA-parameter action, asymmetric critic). It was
  initialized from coach v4c and trained for 400 iterations at 16,384 envs on MPS, about 95–100 k samples/s
  (73 min). `data/models/v5/coach_v5.pt` → `data/models/deploy/coach_v5.ts`.
- **Belief.** Refit on this task: 225,606 passes, `data/models/deploy/coach_v5_belief.json`.
  - Held-out RMSE vs the true θ is 0.113 over the last 10 min of a block and 0.140 on average. A constant estimate
    scores 0.244, and correlation at the end of the block is 0.87.
  - It is worse than on the fixed dock (0.074), because routes and varied layouts add variance to time and gap.

## No-coaching ceiling on this task (seed 900, `indist` family, 2048 learners)
**The task is not less saturating for the simulated learners.**
- Without coaching, **52 %** of learners reach θ = 1 within the block (46 % on the fixed dock).
- Retained gain: no coaching 0.599, best possible 0.699.
- Unassisted success rises from pre to post by +0.65, the same as on the fixed dock.

Attempts are harder and longer: unassisted success is 0.11 at θ = 0.2 and 0.85 at θ = 0.6, and an attempt
including its route lasts 200–330 s against about 150 s on the fixed dock. However, the learning model credits
every passed segment, and the route adds one easy, mostly-forward passed segment per attempt. So learners still
saturate.

In our model, saturation is a property of the PFA event rates, not of task difficulty. A non-saturating comparison
needs either learning rates fitted to humans or a shorter block. It cannot come from making the task harder.

## Baseline tuning (seed 900, training library)

| scheme | retained gain | Δ success | mean λ |
|---|---|---|---|
| none | 0.599 ± 0.008 | +0.654 ± 0.017 | 0 |
| always expert | −0.124 | −0.042 | 1 |
| RBF 0.6→0 / **0.4→0** / 0.8→0 / 0.8→0.2 | 0.595 / **0.601** / 0.588 / 0.550 | +0.672 / +0.672 / +0.675 / +0.653 | 0.30 / 0.20 / 0.40 / 0.50 |
| MIA tol 0.1 / **0.2** / 0.3 / 0.5 | 0.625 / **0.635** / 0.629 / 0.619 | +0.692 / +0.702 / +0.682 / +0.692 | 0.16 / 0.06 / 0.04 / 0.02 |
| **mia_fade (tol 0.1, k 1)** / k 0.5 / k 2 | **0.628** / 0.626 / 0.615 | +0.706 / +0.687 / +0.688 | 0.11 / 0.03 / 0.02 |

Selected baselines: RBF 0.4→0, MIA tol 0.2, mia_fade (tol 0.1, k 1).

## Results on held-out layouts (evaluation library, guidance expert_v3_1)
`data/results/coach_v5/main_indist` (seed 1, 3072 learners per scheme) and `main_heldout` (seed 2, 640 per scheme
and family). Reproduce with `sh data/coach_v5/pipeline.sh` (libraries, feasibility, belief, tuning, training),
then `sh data/coach_v5/eval.sh`. Each evaluation took about 5.5 h on MPS: 41,500 steps, 31–34 k learner rows, with the
GPU shared with other agents.

**In distribution:**

| scheme | Δ success (post − pre) | Δ time (s) | Δ pull-ups | retained skill gain | mean λ | at ceiling |
|---|---|---|---|---|---|---|
| none | +0.684 ± 0.014 | −151.1 ± 3.2 | −6.35 ± 0.14 | 0.597 ± 0.007 | 0 | 51 % |
| always expert | −0.046 ± 0.013 | +5.0 ± 3.3 | +0.29 ± 0.15 | −0.127 ± 0.003 | 1 | 0 % |
| RBF 0.4→0 | +0.673 ± 0.014 | −149.7 ± 3.3 | −6.29 ± 0.15 | 0.590 ± 0.007 | 0.201 | 49 % |
| MIA tol 0.2 | +0.709 ± 0.013 | −159.1 ± 3.0 | −6.72 ± 0.14 | 0.628 ± 0.007 | 0.062 | 56 % |
| mia_fade | +0.713 ± 0.013 | −160.6 ± 3.1 | −6.77 ± 0.14 | 0.626 ± 0.007 | 0.108 | 56 % |
| L2C v3 (old coach) | +0.718 ± 0.013 | −157.4 ± 3.1 | −6.63 ± 0.14 | 0.609 ± 0.007 | 0.165 | 55 % |
| **L2C v5 (belief, prior 0.3)** | +0.722 ± 0.013 | −160.8 ± 3.1 | −6.82 ± 0.14 | 0.630 ± 0.007 | 0.045 | 56 % |
| L2C v5, true θ / wrong prior / noisy / constant θ | +0.715 / +0.719 / +0.716 / +0.723 | | | 0.628 / 0.630 / 0.628 / 0.630 | 0.044–0.046 | 56 % |

Pre-test success is 0.23 for every scheme. CDL points are too noisy here (± 7–11) to separate any coaching scheme.

Paired differences, L2C v5 with belief minus baseline:

| vs | retained skill | Δ success |
|---|---|---|
| none | **+0.033 ± 0.005** | **+0.038 ± 0.016** |
| RBF | **+0.040 ± 0.005** | **+0.049 ± 0.016** |
| L2C v3 | +0.021 (point estimate; v3 − MIA is −0.019 ± 0.004) | +0.004 |
| MIA tol 0.2 | +0.002 ± 0.004 | +0.013 ± 0.015 |
| mia_fade | +0.004 ± 0.004 | +0.009 ± 0.015 |

**Held-out learner families** (retained skill, L2C v5 with belief minus baseline):

| family | − none | − RBF | − MIA | − mia_fade |
|---|---|---|---|---|
| lag | **+0.037 ± 0.013** | **+0.037 ± 0.011** | +0.002 ± 0.008 | **+0.014 ± 0.010** |
| bias | **+0.028 ± 0.011** | **+0.030 ± 0.011** | −0.003 ± 0.009 | −0.002 ± 0.009 |
| sensitive | **+0.026 ± 0.012** | **+0.061 ± 0.013** | +0.005 ± 0.010 | **+0.022 ± 0.011** |
| fastslow | **+0.027 ± 0.010** | **+0.033 ± 0.010** | +0.003 ± 0.008 | +0.005 ± 0.009 |
| paper (help is free) | +0.013 ± 0.010 | **+0.020 ± 0.010** | −0.002 ± 0.008 | +0.000 ± 0.008 |
| skilled | −0.004 ± 0.004 | +0.004 ± 0.004 | −0.002 ± 0.004 | +0.002 ± 0.004 |

The true θ and the wrong prior agree within ±0.01 in every family.

**Behaviour** (in distribution):
- λ falls with skill: 0.16, 0.16, 0.10, 0.05, 0.00 by θ bin.
- λ falls over the block: 0.12 → 0.01.
- λ is 0.50 while the learner steers the wrong way and 0.06 otherwise. Mean λ (0.045) is lower than MIA's (0.062).
- Jackknife warnings: 1.0 per attempt (MIA 0.95, RBF 2.0).

## Verdict on the real task: still a tie with MIA
- Coach v5 beats no coaching, always-expert, RBF and the old coach v3 significantly, in distribution and in 5 of 6
  held-out families.
- It is never significantly different from tuned MIA: +0.002 ± 0.004 in distribution, and within ±0.010 in every
  held-out family.
- Against mia_fade it is a tie in distribution. It is significantly better only for learners who react late
  (lag) or depend strongly on guidance (sensitive), where fading on a fixed schedule hurts.
- Making the task realistic did not separate the coaches. The simulated learners still saturate: 51 % reach full
  skill unassisted, and the learning model is still charged by mean λ, under which MIA is close to optimal. The answer
  depends on the learner model, which only pilot data can settle (`study/COACH_VALIDATION_PROTOCOL.md`).

---

# Coach v4: population benchmark, belief, honest verdict (current)

**Everything below is simulated learners.** Nothing here is evidence about people; see
`study/COACH_VALIDATION_PROTOCOL.md` for the human data that is still needed.

## Definition of quality used
A coach is "excellent" if, on simulated learners, it gives a larger **post − pre improvement in unassisted
performance** than the baselines, with paired 95 % CIs that exclude zero. The improvements measured are success
rate, attempt time, pull-ups, CDL penalty points and final error, plus the latent **retained skill gain**
(θ_perf at block end − θ0, where θ_perf = θ − δD includes guidance dependence). It must also:
1. hold on held-out learner families;
2. survive a wrong or noisy skill belief;
3. run with the deployable belief instead of the true θ;
4. behave sanely: λ falls with skill and over the block, and it never adds help while the learner is on track.

Protocol (`rl/coach/benchmark.py`): pre-test of 2 unassisted attempts → coached block of 2400 s or 15 attempts →
post-test of 2 unassisted attempts.
- θ is frozen during the tests, but guidance dependence D still decays.
- Each family has n learners per scheme, and every scheme drives the same learners (common random numbers).
- CIs are 95 % normal intervals over learners. Paired columns use per-learner differences.
- Baselines were tuned on seed 900 (`data/results/coach_v4/tune_baselines`): MIA tol 0.3 (the old tol 0.1 is no
  better than no coaching here), RBF 0.6 → 0, and mia_fade (MIA tol 0.1 × (1 − progress), a hand-made hybrid we
  added as the strongest baseline).
- Checkpoints were selected on seed 900. Evaluation used seed 1 (in-distribution) and seed 2 (held-out).

## What was built
- **Learner population** (`rl/learner/population.py`). Each learner has its own noise, wrong-way rate and
  persistence, gain error, bias and lag; its own PFA parameters, step size and credit (p, κ); and **guidance
  dependence** (D follows the segment-mean λ; performance skill θ − δD). Families: `train` (used for training),
  `indist` (the same ranges with θ0 ∈ [0, 0.6]), and held-out `lag`, `bias`, `sensitive` (p ∈ [1.2, 2],
  δ ∈ [0.3, 0.5]), `fastslow`, `paper` (help is free) and `skilled` (θ0 ∈ [0.6, 1]).
- **Deployable observation and belief** (`rl/coach/features.py`, `deploy/belief.py`). Everything is computed from
  the obs stream plus h, e and λ: EMAs of |h − e|, wrong-way steering and λ, segment λ, a dependence proxy, block
  progress, a route-phase flag and box-geometry features (constant now, so a retrain covers routes and varied
  slots).
  - The belief is a grid-HMM over θ. It updates at checkpoint passes (detected from the obs) using log RMS(h − e)
    and log segment time, with fitted λ terms and a fitted skill transition.
  - It was fitted on 935,885 simulated passes (`rl/coach/fit_belief_v4.py`, `data/models/deploy/coach_v4_belief.json`).
  - Held-out accuracy: RMSE vs the true θ is 0.14 after 2 min, 0.074 over the last 10 min of a block, and 0.10 on
    average. A constant estimate scores 0.24. Correlation at the end of the block is 0.91.
  - Refit hook: `deploy.belief.fit_filter(rows, pairs)`, then `python -m rl.export --belief`.
- **Training** (`rl/coach/env_v4.py`, `train_v4.py`):
  - one episode = one whole coaching block with a new learner;
  - reward = expected Δθ, minus δ·D at the block end (the post-test penalty from dependence);
  - an asymmetric critic that also sees the true θ, D, δ, p and κ;
  - MPS, 32,768 envs, 180–310 k samples/s.
- **Action space.** v4a output λ directly (BC from MIA, then PPO, 900 iterations, 2.9 h) and **failed**: 0.608
  retained vs 0.620 for mia_fade on the tuning seed. Gaussian exploration on λ adds help at every step during
  training, and the guidance credit charges for it, so the policy cannot represent "no help while on track".
  - **v4 (shipped, v4c, 600 iterations, 68 min).** The coach outputs the parameters of a minimal-intervention law
    every 0.1 s: λ = clamp(gain · max(0, 1 − tol/|h − e|)), with tol and gain chosen from the 41 features.
    At zero output this is MIA with tol 0.32.
- **Export.** `data/models/deploy/coach_v4.ts` keeps the v3 call contract, `Coach(obs, theta, human)`. It is
  stateful inside `rl/export.py`: it runs the tracker and belief, and `theta` is the belief prior. It matches
  PyTorch exactly over 300 steps at 0.26 ms/call, and `deploy/coach.py` loads it unchanged.

## Results, in distribution (`indist`, 4096 learners per scheme, seed 1; `data/results/coach_v4/main_indist`)

| scheme | Δ success (post − pre) | Δ time (s) | Δ pull-ups | Δ points | retained skill gain | mean λ |
|---|---|---|---|---|---|---|
| none | +0.638 ± 0.012 | −156.1 ± 2.5 | −7.16 ± 0.14 | −28.8 ± 2.0 | 0.581 ± 0.006 | 0 |
| always expert (λ = 1) | −0.070 ± 0.011 | +11.0 ± 2.1 | +0.45 ± 0.14 | +3.6 ± 3.4 | −0.126 ± 0.003 | 1 |
| RBF 0.6 → 0 | +0.657 ± 0.012 | −159.6 ± 2.5 | −7.24 ± 0.13 | −30.2 ± 2.2 | 0.584 ± 0.006 | 0.331 |
| MIA tol 0.3 | +0.678 ± 0.012 | −167.2 ± 2.3 | −7.63 ± 0.13 | −30.1 ± 1.9 | 0.613 ± 0.006 | 0.060 |
| mia_fade | +0.683 ± 0.012 | −166.2 ± 2.4 | −7.61 ± 0.13 | −30.7 ± 2.0 | 0.614 ± 0.006 | 0.152 |
| L2C v3 (belief θ) | +0.675 ± 0.012 | −163.3 ± 2.4 | −7.50 ± 0.13 | −32.3 ± 2.6 | 0.595 ± 0.006 | 0.176 |
| **L2C v4 (belief, prior 0.3)** | +0.680 ± 0.012 | −166.4 ± 2.4 | −7.63 ± 0.13 | −30.9 ± 2.1 | 0.612 ± 0.006 | 0.078 |
| L2C v4, true θ | +0.683 ± 0.012 | −167.0 ± 2.3 | −7.65 ± 0.13 | −31.9 ± 2.6 | 0.610 ± 0.006 | 0.074 |
| L2C v4, wrong prior (0.9) | +0.675 ± 0.012 | −165.9 ± 2.4 | −7.62 ± 0.13 | −31.0 ± 2.2 | 0.612 ± 0.006 | 0.077 |
| L2C v4, noisy belief | +0.677 ± 0.012 | −166.3 ± 2.4 | −7.60 ± 0.13 | −31.5 ± 2.3 | 0.610 ± 0.006 | 0.078 |
| L2C v4, constant θ 0.5 | +0.678 ± 0.012 | −165.7 ± 2.4 | −7.54 ± 0.13 | −31.2 ± 2.3 | 0.611 ± 0.006 | 0.077 |

Pre-test success is 0.27 for every scheme (same learners).

Paired differences (v4 with belief minus baseline, per learner):

| vs | retained skill | Δ success | Δ points |
|---|---|---|---|
| none | **+0.031 ± 0.005** | **+0.042 ± 0.014** | −2.1 ± 2.9 |
| RBF | **+0.027 ± 0.004** | **+0.022 ± 0.014** | −0.8 ± 3.0 |
| always expert | **+0.738** | **+0.75** | — |
| L2C v3 | **+0.016 ± 0.004** | +0.005 | — |
| MIA tol 0.3 | −0.001 ± 0.004 | +0.002 ± 0.013 | −0.9 ± 2.8 |
| mia_fade | −0.002 ± 0.004 | −0.003 ± 0.013 | −0.2 ± 2.9 |

## Results, held-out families (768 learners per scheme, seed 2; `data/results/coach_v4/main_heldout`)
Paired retained-skill difference, L2C v4 with belief minus each baseline:

| family | − none | − RBF | − MIA | − mia_fade | − L2C v3 (point estimate) |
|---|---|---|---|---|---|
| lag (reacts 0.3–0.6 s late) | **+0.077 ± 0.014** | **+0.041 ± 0.011** | +0.002 ± 0.008 | −0.004 ± 0.008 | +0.039 |
| bias (constant offset) | **+0.028 ± 0.012** | **+0.025 ± 0.011** | −0.006 ± 0.009 | −0.013 ± 0.009 | +0.014 |
| sensitive (strong dependence) | +0.006 ± 0.012 | **+0.060 ± 0.012** | −0.008 ± 0.009 | +0.000 ± 0.010 | +0.067 |
| fastslow (learning rates) | **+0.042 ± 0.011** | **+0.029 ± 0.009** | −0.001 ± 0.007 | −0.001 ± 0.007 | +0.015 |
| paper (help is free) | **+0.019 ± 0.010** | −0.006 ± 0.009 | −0.007 ± 0.008 | −0.008 ± 0.008 | +0.002 |
| skilled (θ0 ≥ 0.6) | −0.006 ± 0.004 | **+0.011 ± 0.004** | −0.003 ± 0.004 | −0.000 ± 0.004 | +0.004 |

Under the held-out families v3 falls well behind (in `sensitive`, below no coaching, −0.061). v4 is never
significantly worse than the best baseline in any family. Results for the true θ and the wrong prior are in the
summary JSON and agree within ±0.01.

## Behaviour (in distribution; plots in `main_indist/`: `lambda_by_attempt.png`, `lambda_by_theta.png`)
- **λ falls with skill.** By true-θ bin it is 0.30, 0.23, 0.14, 0.06, 0.01 (MIA: 0.25 … 0.00).
- **λ falls over the block.** From 0.20 in the first tenth to 0.01 in the last.
- **λ by θ0 tercile.** It starts at 0.27 for low, 0.21 for mid and 0.13 for high θ0, and all three fade below 0.02
  by attempt 15.
- **Recoveries.** λ is 0.50 while the learner steers the wrong way and 0.07 otherwise, so help concentrates in
  recoveries from wrong-way steering. During forward pull-ups λ is about 0.01 (forward steering errors are small),
  so "high during recoveries" holds for wrong-way recovery, not for pull-ups.
- **Never fights the learner.** λ is 0 whenever |h − e| < tol, and executed steering is always between h and e.
  Jackknife warnings per attempt drop from 2.45 (none) to 0.04, and encroachments from 1.08 to 0.42.
- **Oscillation.** λ reacts per step to h − e like MIA (mean |Δλ| 0.039 per step; 35 steps/min with a jump
  > 0.25, against 24 for MIA and 58 for mia_fade). In ATS, `deploy.blend` rate-limits λ, so the executed steering
  never steps.

## Verdict: not excellent. v4 is the best learned coach, but it ties MIA
- **Met:** v4 beats no coaching, always-expert, RBF and the previous learned coach (v3) with CIs that exclude zero,
  in distribution and in 5 of 6 held-out families.
- **Met:** it is robust to the belief. Belief, true θ, a wrong prior, noisy updates and a constant θ all agree
  within 0.003.
- **Not met:** it does **not** beat tuned MIA or mia_fade. The differences are −0.001 to −0.002 ± 0.004 in
  distribution, and within ±0.013 (CI includes 0) in every held-out family.

Why it cannot beat them here, as diagnosed:
1. **Ceiling.** In a 40-minute block, 46 % of learners reach θ = 1 even without coaching. The best possible
   retained gain is 0.70, no coaching gives 0.58 and MIA 0.61. Only 0.12 is left to compete for, and MIA already
   takes 0.03 of it.
2. **MIA is near-optimal under the credit model.** Learning is charged by mean λ, and help is only worth giving
   when |h − e| is large, which is what MIA does. Its credit is close to 1 (λ 0.06), so there is almost nothing
   left to trade. v4 converged to "MIA with slightly more help early and a fade", which is the same policy class.
3. **The θ signal adds little.** v4 with a constant θ is as good as with the true θ. A deviation-based law already
   adapts to skill through h − e.
4. **Direct-λ RL was worse** for the exploration-cost reason above. The structured action fixed that but cannot
   exceed the class it parameterizes by much.

What would make a learned coach clearly better, if humans show it matters: a learner model where *when* and *how*
help is given matters beyond mean λ. Examples: error-based learning from self-corrected mistakes, timing-dependent
dependence, or transfer from demonstrated recoveries. Also a shorter or harder block, so learners do not saturate.
All of these must come from pilot data (Phase A in the protocol), not be invented to favour the coach.

## Reproduce
```bash
export PYTHONPATH=$PWD
uv run python -m rl.coach.fit_belief_v4 --out data/models/deploy/coach_v4_belief.json --report data/results/coach_v4/belief_fit.json
uv run python -m rl.coach.benchmark --families indist:3072 --seed 900 --schemes none,expert,rbf,mia,mia_fade,mia_0.05,mia_0.2,mia_0.3,mia_fade_0.5,mia_fade_2,rbf_0.6_0,rbf_0.8_0,rbf_0.6_0.2,rbf_1_0.2 --extra-mia 0.05 0.2 0.3 --extra-fade 0.5 2 --extra-rbf 0.6:0 0.8:0 0.6:0.2 1:0.2 --mia-tol 0.1 --rbf 0.8 0.2 1 --out data/results/coach_v4/tune_baselines
uv run python -m rl.coach.train_v4 --num-envs 32768 --iters 600 --init-std 0.5 --log-std-max -0.3 --seed 2 --out data/models/v4/coach_v4c.pt   # shipped
uv run python -m rl.coach.train_v4 --action lam --iters 900 --out data/models/v4/coach_v4a.pt   # failed direct-lambda variant
cp data/models/v4/coach_v4c.pt data/models/coach_v4.pt
uv run python -m rl.export --coach data/models/coach_v4.pt --coach-name coach_v4 --expert-ts data/models/deploy/expert.ts --belief data/models/deploy/coach_v4_belief.json --out data/models/deploy
uv run python -m rl.coach.benchmark --families indist:4096 --seed 1 --v3 data/models/coach_v3.pt --v4 data/models/coach_v4.pt --out data/results/coach_v4/main_indist
uv run python -m rl.coach.benchmark --families lag:768,bias:768,sensitive:768,fastslow:768,paper:768,skilled:768 --seed 2 --v3 data/models/coach_v3.pt --v4 data/models/coach_v4.pt --schemes none,expert,rbf,mia,mia_fade,l2c_v3,l2c_v4,l2c_v4_true,l2c_v4_wrong --out data/results/coach_v4/main_heldout
uv run python -m rl.coach.report_v4 data/results/coach_v4/main_indist   # markdown tables
```
Each benchmark run takes about 40–45 min on MPS (36,500 steps, 41–53 k learner rows, 600–800 k learner-steps/s).

---

# Coach v2/v3: making λ matter (simulated learners)

**Caveat first:** everything here is simulated. The learners are `rl/learner/model.py` (noise plus wrong-way
steering) and the skill model is our PFA (`rl/learner/pfa.py`). The "gain" is the change in simulated θ over a
2400 s session (θ0 ~ U[0, 0.5], 2048 learners per seed). None of it says anything about humans. The learning
model added here (practice credit) is an assumption grounded in the literature, and the numbers depend on it.

**Status.** The current defaults are the guidance PFA and the stop-aware gear (§7).
- **v2** (obs + θ) beats tuned RBF but not MIA (§4).
- **v3** (also sees the learner's command, `coach_v3.ts`) beats none, RBF, state-only MIA and v2 with
  non-overlapping paired CIs on both gear models. It **ties** MIA: +0.0009 ± 0.0028 on the stop-aware gear,
  +0.0014 ± 0.0014 on the old gear (§6–§7).
- §4–§6 used the old SkillGear; §7 repeats the comparison under the fixed gear.

## 1. Why the old coach could not learn (before)

Under the original PFA (`model="paper"`), a segment's success is judged on the executed (blended) outcome, so
λ = 1 gives the most successes and up-skill at no cost. Fixed-λ sweep, 600 s sessions per θ band
(`data/runs/coach_v2/sweep_paper.json`):

| θ0 band | λ=0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| 0.0–0.2 | 0.225 | 0.251 | 0.316 | 0.397 | **0.435** |
| 0.4–0.6 | 0.200 | 0.211 | 0.222 | 0.232 | **0.236** |
| 0.8–1.0 | 0.076 | 0.075 | 0.076 | 0.076 | 0.076 |

λ = 1 is best or tied everywhere. The best coach is "always drive for them", which is exactly what the guidance
literature says does not teach. Session evaluation from the diagnosis (`data/runs/coacheval_executed_*.log`,
2400 s): none 0.535, expert 0.553, MIA 0.552, RBF 0.549, L2C 0.534. All schemes land within 0.02 of each other.

## 2. Changes

| What | Where |
|---|---|
| Guidance PFA: every transition probability of a segment is scaled by the practice credit c = (1 − m^p)^κ, where m is the mean λ over the segment (p ~ U[2, 4], κ = 1 per learner), plus a small failure down-skill bF(θ) at low θ. The old model is kept as `model="paper"`, which is still the `SkillPFA`/`CoachEnv` default, so existing callers and tests are unchanged. | `rl/learner/pfa.py` |
| `CoachEnv`: `pfa_model`; `hold` (a decision interval: λ is held for k steps and the rewards are summed); `reward="expected"` (the Rao-Blackwellized E[Δθ] from the PFA probabilities, while θ still moves stochastically); `end_on_theta_change=False` (continuing coach episodes, so the return is the skill gained over the horizon); mean λ tracked per segment (`seg_lam_last`); `expert_obs` (the expert's command as an extra feature). | `rl/coach/env.py` |
| Training CLI defaults: guidance PFA, expected reward, continuing episodes; `--hold`, `--expert-obs`, `--teacher`/`--bc-coef`/`--bc-iters` (behaviour-cloned warm start), `--resume`, `--lr`, `--target-kl`, `--gae-lambda`; a `.ts` expert is accepted. | `rl/coach/train.py` |
| Evaluation: `pfa_model` (default guidance), `hold` taken from the coach checkpoint, tunable RBF (`--rbf`), MIA tolerance, a new state-only baseline `wmia`, mean λ per finished segment by θ bin (`seg_lam_by_theta_bin`), `mean_credit`, per-seed gains, and the paired difference to `none`. | `rl/coach/evaluate.py` |
| `wheel_mia_lambda`: a state-only MIA that compares the road-wheel angle (obs `steer`) with the expert command instead of using the learner's input. | `rl/coach/baselines.py` |
| Fixed-λ sweep CLI. | `rl/coach/sweep.py` |
| Export: `--coach-name`. A coach trained with `expert_obs` gets the expert TorchScript baked in, so the input keys (`EXPERT_KEYS + theta`) are identical to the current `coach.ts`. | `rl/export.py` |

### Assumptions (also in the docstrings)

- **Credit form.** A segment is an effective practice trial with probability c. This follows the guidance
  hypothesis (Salmoni, Schmidt & Walter 1984; Schmidt 1991): guidance that does the task for the learner improves
  practice performance but reduces learning. With p > 1, light assistance is nearly free (Winstein et al. 1994: 50 %
  guidance did not hurt retention; faded and bandwidth guidance help), and full assistance teaches nothing.
- **First try rejected.** We first used c = (1 − m)^κ with κ ~ U[0.5, 1.5]. With that form every constant λ cost
  more than it returned, so the best constant λ was 0 even for novices (0.0–0.2 band: 0.202, 0.191, 0.174, 0.162,
  0.127, 0.000 for λ = 0 … 1; `sweep_guidance_firstform_partial.json`). That swaps one degenerate optimum for
  another.
- **bF(θ)** = sigmoid(−k(θ − o)), with k ∈ [6, 10] and o ∈ [−0.4, −0.2]: 0.04–0.23 at θ = 0 and below 0.05 from
  θ = 0.3. It is scaled by c too. Grounding: the challenge point framework (Guadagnoli & Lee 2004).
- **Mean λ** (not λ weighted by disagreement) measures assistance.
- **Warm start.** The deployed coach is behaviour-cloned from the state-only `wmia` rule (tol 0.1) for 100 PPO
  iterations, then trained with PPO on the expected-Δθ reward. This is ours, not the paper's.
- **Deployment cadence.** The coach is a function of the observation, so deployment may query it every frame even
  when it was trained with `hold` > 1. coach_v2 itself uses hold = 1.
- **True θ.** Coaches see the true θ in sim. Deployment uses a belief, so the sim numbers are an upper bound.

## 3. The trade-off exists now (fixed-λ sweep, guidance PFA)

600 s sessions per θ band, 8192 learners (`data/runs/coach_v2/sweep_guidance.json`):

| θ0 band | λ=0 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | best λ |
|---|---|---|---|---|---|---|---|
| 0.0–0.2 | 0.203 | 0.214 | 0.230 | **0.268** | 0.250 | 0.000 | ≈ 0.5 |
| 0.4–0.6 | 0.204 | 0.204 | **0.205** | 0.195 | 0.145 | 0.000 | ≈ 0.1–0.25 |
| 0.8–1.0 | **0.076** | **0.076** | 0.075 | 0.071 | 0.055 | 0.000 | ≈ 0 |

The best constant λ now falls with θ, from about 0.5 for novices to about 0 for skilled learners, and the λ values
differ meaningfully. Full assistance is now the worst choice instead of the best.

## 4. Results (after)

Setup: guidance PFA, 5 evaluation seeds (5000–5004) × 2048 learners × 2400 s, θ0 ~ U[0, 0.5], `rules=recover`,
`speed=skill`, expert `data/models/deploy/expert.ts`. CI95 uses a t-interval over seeds. All schemes share the
same learners (common random numbers), so the paired columns are the meaningful comparisons. The baselines were
tuned on a separate seed (900), not on the evaluation seeds:
- **RBF:** grid over λ0 ∈ {0.3 … 0.9}, λ1 ∈ {0, 0.1, 0.2, 0.25, 0.4} and power ∈ {0.5, 1, 2}. The best was λ0 = 0.6,
  λ1 = 0.2, power 1 (gain 0.656, against 0.645 for the old default 0.8/0/1).
- **MIA:** tol ∈ {0.1, 0.15, 0.2, 0.25, 0.3, 0.5}. The best was 0.2.
- **wmia:** tol ∈ {0.05, 0.1, 0.15, 0.25, 0.4}, plus θ-dependent variants. The best was 0.1 (`data/runs/coach_v2/tune_*.json`,
  `ev_*.json`).

Results are in `data/runs/coach_v2/final/*.json`:

| scheme | gain (CI95) | gain − none (paired) | L2C-v2 − scheme (paired) | mean credit | segments passed | failures | mean λ per segment, θ bins 0–.2 … .8–1 |
|---|---|---|---|---|---|---|---|
| none | 0.622 ± 0.002 | — | +0.066 ± 0.003 | 1.000 | 29.8 | 34.9 | 0, 0, 0, 0, 0 |
| expert (λ=1) | 0.000 ± 0.000 | −0.622 | +0.688 | 0.000 | 39.2 | 10.4 | 1, 1, 1, –, – |
| RBF (tuned 0.6→0.2) | 0.653 ± 0.004 | +0.031 ± 0.005 | **+0.035 ± 0.003** | 0.914 | 36.5 | 12.6 | .55, .51, .46, .39, .31 |
| MIA (tol 0.2, sees learner input) | **0.693 ± 0.004** | +0.071 ± 0.002 | **−0.005 ± 0.003** | 0.991 | 41.3 | 10.9 | .37, .29, .20, .09, .00 |
| wmia (state-only MIA, tol 0.1) | 0.685 ± 0.004 | +0.063 ± 0.005 | +0.003 ± 0.004 | 0.975 | 40.7 | 11.2 | .43, .34, .29, .22, .10 |
| L2C old (`coach_rec_executed.pt`) | 0.619 ± 0.003 | −0.003 ± 0.003 | +0.070 ± 0.004 | 0.775 | 36.7 | 12.1 | .60, .59, .58, .57, .55 |
| L2C v2, PPO only (`coach_v2a_200.pt`) | 0.669 ± 0.003 | +0.047 ± 0.005 | +0.020 ± 0.003 | 0.874 | 42.3 | 10.7 | .68, .61, .53, .45, .36 |
| **L2C v2 (`coach_v2.pt`)** | **0.688 ± 0.002** | +0.066 ± 0.003 | — | 0.975 | 41.2 | 11.0 | .40, .35, .29, .23, .10 |

(For expert, θ never leaves the lower bins, because no learning happens.)

**What the coach learns:** λ falls with θ. The mean λ per segment goes from 0.40 (θ < 0.2) to 0.10 (θ > 0.8), and
the help is state-dependent. Most of the time the coach leaves the learner in charge and takes over when the
wheels drift away from the expert's command. Mean practice credit is 0.975, and failures drop from 34.9
(unassisted) to 11.0 per session.

**Against the success criterion:**
- λ falls with θ: **met**.
- L2C v2 beats tuned RBF: **met**, +0.035 ± 0.003 paired, and the gain CIs do not overlap (0.688 ± 0.002 vs
  0.653 ± 0.004).
- L2C v2 beats MIA: **not met**. MIA is ahead by 0.005 ± 0.003 (paired), and L2C v2 is level with the state-only
  wmia rule it was warm-started from.

Pure PPO from scratch (v2a: 600 iterations; also tried hold 5 and 10, γ 0.99–0.998, an expert feature with hold
2 and 3, and adaptive or fixed learning rates) learns the right θ trend but stays at 0.67. Its λ is too high
everywhere, because the gain surface is flat near the optimum. Each 0.1 s decision has a tiny effect on segment
outcomes 30–60 s later, so the gradient signal is weak. The behaviour-cloned warm start from wmia closes most of
the gap. Another 400 PPO iterations after it did not improve it further: gains 0.687–0.692 on the tuning seed for
checkpoints 100–500.

**Why MIA is hard to beat here:** MIA sees the learner's command, and the coach's observation contract (the
`EXPERT_KEYS + theta` dict that `deploy/coach.py` passes) does not include it. The coach can infer a wrong-way
input only from the road-wheel angle, which trails the command at the steering rate. MIA's per-step reaction to
the learner's own input is also almost exactly the intervention our learner model rewards, because its main error
is a persistent wrong-way mode. Adding the learner's steering (`h`) to the coach observation would be the natural
next step, and `deploy/coach.py` already computes it. That changes the deploy contract, so it is left for the
deploy owner.

**Paper model, for reference:** under `--pfa-model paper` (the diagnosis numbers above), assistance is free and
every scheme lands within 0.02. That is why the original coach had nothing to learn.

## 6. Coach v3: the coach also sees the learner's command

v2 lost to MIA because MIA reads the learner's command and v2 could not. In v3 the coach observes `h`, the learner's
command for the step it is about to blend, plus `h − e`. That is the same h that MIA uses and that `deploy/coach.py`
blends.
- **Training** (`CoachEnv(learner_obs=True)`): the learner's action is drawn when the observation is formed, so
  the coach acts on the same h that is then executed. The features are `[obs, θ, e, h, h − e]`.
- **Deploy contract** (`rl/export.py`): `coach_v3.ts` declares the keys `EXPERT_KEYS + ["theta", "human_steer"]`
  and is called as `Coach(obs, theta, human)`. The expert is baked into the module.
- **Deploy** (`deploy/coach.py`): `lam_source` passes the learner's h only when the file declares `human_steer`, so
  `coach.ts` and `coach_v2.ts` work unchanged. θ still comes from `--theta-estimate`; the belief path is as before.
- **Recipe:** behaviour-clone MIA (tol 0.2) for 100 iterations, then PPO on the expected-Δθ reward. Same
  hyperparameters as v2, hold = 1, MPS.
- **Headroom check before training:** θ-dependent MIA variants (a tolerance growing with θ, a λ floor at low θ)
  were all at or below plain MIA on the tuning seed (0.687–0.6925 vs 0.6936). So the remaining room in this
  learner model is small.

**Old gear (SkillGear), same protocol and seeds as §4.** The coach is `coach_v3_oldgear.pt` (`coach_v3a_200`,
chosen on seed 900 from checkpoints 100–500). The MIA re-run reproduced §4 exactly (0.6929), which confirms common
random numbers. Results are in `data/runs/coach_v2/final_v3_oldgear/`.

| scheme | gain | v3 − scheme (paired) |
|---|---|---|
| none | 0.6220 ± 0.0025 | +0.0723 ± 0.0011 |
| RBF (0.6→0.2) | 0.6531 ± 0.0041 | +0.0412 ± 0.0057 |
| MIA (tol 0.2) | 0.6929 ± 0.0042 | **+0.0014 ± 0.0014** |
| wmia | 0.6853 ± 0.0040 | +0.0090 ± 0.0057 |
| L2C v2 | 0.6883 ± 0.0025 | +0.0059 ± 0.0033 |
| **L2C v3** | **0.6943 ± 0.0034** | — |

λ per segment by θ bin for v3: 0.45, 0.37, 0.27, 0.15, 0.03. Compared with MIA (0.37 … 0.00), v3 helps more at low
and middle θ. On the old gear, v3 beats every baseline, but the paired margin over MIA only just touches zero. That
is not a clear win.

## 7. The gear-model fix (StopAwareGear) and results under it

The expert work found that `rl.learner.gear.SkillGear` stops too late. It has no coasting allowance and no rule
for backing past the box end, so about 28 % of attempts stood past the 18 m end until the rescue, repeated, and
timed out. That caps any steering policy at about 0.72 success with `--speed skill`, and it distorted the coach's
skill events regardless of λ.

The fix moves HumanSpeed's coast-aware stop rule (plus "ease forward when past the end") into
`rl/learner/gear.py`, as `stop_rule` and `StopAwareGear`. Every other SkillGear behaviour is kept.
`rl/expert/gear.py` now re-exports it. It is the default for coach training (`--gear stopaware`), evaluation and
sweeps; `--gear skill` reproduces §1–§6. The coaches were retrained under it with the same recipes:
- **v2:** `coach_v2_stopaware.pt` = `coach_v2g_300`.
- **v3:** `coach_v3.pt` = `coach_v3g_400`, exported as `data/models/deploy/coach_v3.ts`.

Expert: still `expert.ts`, kept for comparability. `expert_v2.ts` exists, but switching it in would change every
baseline as well.

**Fixed-λ sweep under the stop-aware gear** (600 s, 8192 learners, `data/runs/coach_v2/sweep_stopaware/`):

| θ0 band | λ=0 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | best λ |
|---|---|---|---|---|---|---|---|
| 0.0–0.2 | 0.202 | 0.214 | 0.235 | 0.304 | **0.328** | 0.000 | ≈ 0.75 |
| 0.4–0.6 | 0.219 | 0.227 | 0.234 | **0.236** | 0.197 | 0.000 | ≈ 0.25–0.5 |
| 0.8–1.0 | **0.071** | **0.071** | 0.070 | 0.065 | 0.051 | 0.000 | ≈ 0 |

Skilled learners now pass about twice as many segments (23 instead of 12 per 600 s), because they no longer stall
past the box end. The trade-off is steeper than under the old gear: novices gain more from help, and the best
constant λ still falls with θ.

Baselines were re-tuned on seed 900 under this gear: MIA tol ∈ {0.1, 0.2, 0.3} gave 0.7173 / 0.7157 / 0.7119, so
tol 0.1. RBF over 8 schedules gave best 0.8 → 0.2 at 0.6842 (`g_*.json`, copied to `data/runs/coach_v2/`).

**Final comparison under the stop-aware gear.** Same protocol (seeds 5000–5004 × 2048 learners × 2400 s, guidance
PFA), run with `data/runs/coach_v2/final_stopaware.sh`; RBF was re-run with its re-tuned schedule
(`rbf_tuned.json`). Results are in `data/runs/coach_v2/final_stopaware/`:

| scheme | gain (CI95) | L2C-v3 − scheme (paired) | mean credit | segments | failures | mean λ per segment by θ bin |
|---|---|---|---|---|---|---|
| none | 0.6350 ± 0.0026 | +0.0839 ± 0.0053 | 1.000 | 50.3 | 29.4 | 0 |
| expert (λ=1) | 0.000 | +0.719 | 0.000 | 65.5 | 5.5 | 1, 1, 1, –, – |
| RBF (re-tuned 0.8→0.2) | 0.6833 ± 0.0060 | +0.0356 ± 0.0033 | 0.840 | 73.0 | 6.2 | .74, .70, .63, .51, .37 |
| MIA (re-tuned tol 0.1) | 0.7180 ± 0.0034 | **+0.0009 ± 0.0028** | 0.976 | 86.2 | 3.4 | .54, .47, .39, .25, .03 |
| wmia (state-only, tol 0.1) | 0.7130 ± 0.0037 | +0.0059 ± 0.0007 | 0.981 | 80.2 | 4.9 | .43, .35, .30, .23, .10 |
| L2C v2 (retrained, `coach_v2_stopaware.pt`) | 0.7144 ± 0.0027 | +0.0045 ± 0.0020 | 0.971 | 82.5 | 4.3 | .45, .40, .36, .29, .16 |
| **L2C v3 (`coach_v3.pt`)** | **0.7189 ± 0.0036** | — | 0.986 | 83.6 | 4.1 | .45, .38, .30, .17, .03 |
| L2C v3 + 350 more PPO iterations (`coach_v3h_800.pt`, best on seed 900) | 0.7192 ± 0.0018 | v3h − MIA: +0.0011 ± 0.0026 | 0.969 | 89.2 | 2.8 | .54, .49, .41, .29, .11 |

**Verdict on v3 vs MIA: tied, not beaten.**
- v3 beats every other scheme with a non-overlapping paired CI: none, RBF, wmia and v2, on both gear models.
- Against MIA the paired difference is +0.0009 ± 0.0028 on the stop-aware gear and +0.0014 ± 0.0014 on the old
  gear. The extra PPO run gives +0.0011 ± 0.0026. All three are consistent with zero.
- On the tuning seed v3 looked ahead (+0.003 to +0.004), which was selection noise.

**Why MIA cannot be beaten here, after a fair effort.** This includes BC from MIA plus PPO, 450 and 800 iterations,
two gear models, θ-aware MIA variants, and re-tuned baselines.
1. With the learner's command observed, MIA is close to the ceiling of this learner model:
   - Its credit is 0.976–0.991, so assistance costs it at most 1–2 % of learning.
   - Its failures (3.4 per session) are below the λ = 1 expert's (5.5), so there are no failures left to prevent.
   - The only remaining lever is trading a little credit for faster or more segments. v3 does exactly that (more
     help at low θ: λ 0.45–0.54 vs MIA's 0.54, less in the mid bins), and it nets about +0.001.
2. Our learner's errors (a persistent wrong-way mode plus correlated noise) are exactly the deviations MIA
   corrects step by step, and the credit model charges only mean λ. Under this model, "correct only when the learner
   deviates" is the near-optimal policy class.

What could separate a learned coach from MIA is a learner model whose learning depends on more than mean λ, for
example on errors the learner gets to experience and correct (error-based learning), or on delayed or fading
dependence. That model has to be fitted to pilot data, not invented here.

**Deploy.** `data/models/deploy/coach_v3.ts` (from `coach_v3.pt`) has the keys `EXPERT_KEYS + theta + human_steer`
and matches the PyTorch model to 7e-6. `deploy/coach.py --coach data/models/deploy/coach_v3.ts` feeds it the
learner's current command. `coach.ts` and `coach_v2.ts` still load and run unchanged.

**The evaluate "expert" row (checked).** Under the guidance PFA, λ = 1 gives practice credit 0, so the gain is
exactly 0. That is the intended "the expert drove, nobody learned" result, not a bug. The old
`lam_by_theta_bin = [1, 1, 1, 0, 0]` was misleading: θ0 ≤ 0.5 and nobody learns, so bins 3–4 were never visited
and the code reported 0 / max(0, 1) as 0. Unvisited bins are now `None`, so the row reads [1, 1, 1, –, –].


## 5. Reproduce

```bash
export PYTHONPATH=$PWD
# fixed-lambda sweeps (before = paper model, after = guidance)
uv run python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model paper --gear skill --lams 0,0.25,0.5,0.75,1 --json data/runs/coach_v2/sweep_paper.json
uv run python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model guidance --gear skill --json data/runs/coach_v2/sweep_guidance.json
uv run python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model guidance --gear stopaware --json data/runs/coach_v2/sweep_stopaware.json
# baseline tuning on a separate seed (900), e.g.
uv run python -m rl.coach.evaluate --expert data/models/deploy/expert.ts --schemes rbf --rbf 0.6 0.2 1 --seeds 1 --seed0 900 --device cpu
# coach_v2: BC warm start from wmia, then PPO (MPS, ~20 min); old gear (stop-aware retrain: --gear stopaware --seed 9 --iters 300 -> coach_v2g)
uv run python -m rl.coach.train --env dock --expert data/models/deploy/expert.ts --rigs --speed skill --rules recover --gear skill \
  --device mps --num-envs 8192 --rollout 64 --hold 1 --gamma 0.999 --gae-lambda 0.95 --lr 3e-4 --target-kl 0 \
  --entropy 0 --init-std 0.3 --log-std-max -1.2 --iters 500 --save-every 50 --max-steps 3000 --seed 4 \
  --expert-obs --teacher wmia:0.1,0,0,0 --bc-coef 5 --bc-iters 100 --out data/models/coach_v2e.pt
cp data/models/coach_v2e_150.pt data/models/coach_v2.pt   # selected on the tuning seed
# pure-PPO comparison (no warm start): coach_v2a_200.pt
uv run python -m rl.coach.train --env dock --expert data/models/deploy/expert.ts --rigs --speed skill --rules recover --gear skill \
  --device mps --num-envs 8192 --rollout 32 --hold 10 --gamma 0.99 --entropy 0.01 --init-std 0.5 --log-std-max -0.7 \
  --iters 400 --save-every 50 --out data/models/coach_v2a.pt
# export (same input keys as coach.ts; the expert is baked in)
uv run python -m rl.export --coach data/models/coach_v2.pt --coach-name coach_v2 --expert-ts data/models/deploy/expert.ts --out data/models/deploy
# final evaluation, old SkillGear (both scripts pass --gear skill): 5 seeds x 2048 learners x 2400 s, one process per scheme
data/runs/coach_v2/final.sh data/runs/coach_v2/final guidance 5
data/runs/coach_v2/final_v3.sh data/runs/coach_v2/final_v3_oldgear data/models/coach_v3_oldgear.pt
uv run python data/runs/coach_v2/table.py data/runs/coach_v2/final data/runs/coach_v2/final_v3_oldgear
# coach v3 (learner command in the obs), stop-aware gear (the default)
uv run python -m rl.coach.train --env dock --expert data/models/deploy/expert.ts --rigs --speed skill --rules recover \
  --device mps --num-envs 8192 --rollout 64 --hold 1 --gamma 0.999 --gae-lambda 0.95 --lr 3e-4 --target-kl 0 \
  --entropy 0 --init-std 0.3 --log-std-max -1.2 --iters 450 --save-every 50 --max-steps 3000 --seed 8 \
  --learner-obs --teacher mia:0.2 --bc-coef 5 --bc-iters 100 --gear stopaware --out data/models/coach_v3g.pt
cp data/models/coach_v3g_400.pt data/models/coach_v3.pt
uv run python -m rl.export --coach data/models/coach_v3.pt --coach-name coach_v3 --expert-ts data/models/deploy/expert.ts --out data/models/deploy
data/runs/coach_v2/final_stopaware.sh            # all schemes under the stop-aware gear
uv run python data/runs/coach_v2/table.py data/runs/coach_v2/final_stopaware   # paired table
```
