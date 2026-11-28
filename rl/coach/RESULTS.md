# Coach v2: making λ matter (simulated learners)

**Caveat first:** everything here is simulated. The learners are `rl/learner/model.py` (noise plus wrong-way
steering) and the skill model is our PFA (`rl/learner/pfa.py`). The "gain" is the change in simulated θ over a
2400 s session (θ0 ~ U[0, 0.5], 2048 learners per seed). None of it says anything about humans. The learning
model added here (practice credit) is an assumption grounded in the literature, and the numbers depend on it.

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

## 5. Reproduce

```bash
export PYTHONPATH=$PWD
# fixed-lambda sweeps (before = paper model, after = guidance)
uv run python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model paper --lams 0,0.25,0.5,0.75,1 --json data/runs/coach_v2/sweep_paper.json
uv run python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model guidance --json data/runs/coach_v2/sweep_guidance.json
# baseline tuning on a separate seed (900), e.g.
uv run python -m rl.coach.evaluate --expert data/models/deploy/expert.ts --schemes rbf --rbf 0.6 0.2 1 --seeds 1 --seed0 900 --device cpu
# coach_v2: BC warm start from wmia, then PPO (MPS, ~20 min)
uv run python -m rl.coach.train --env dock --expert data/models/deploy/expert.ts --rigs --speed skill --rules recover \
  --device mps --num-envs 8192 --rollout 64 --hold 1 --gamma 0.999 --gae-lambda 0.95 --lr 3e-4 --target-kl 0 \
  --entropy 0 --init-std 0.3 --log-std-max -1.2 --iters 500 --save-every 50 --max-steps 3000 --seed 4 \
  --expert-obs --teacher wmia:0.1,0,0,0 --bc-coef 5 --bc-iters 100 --out data/models/coach_v2e.pt
cp data/models/coach_v2e_150.pt data/models/coach_v2.pt   # selected on the tuning seed
# pure-PPO comparison (no warm start): coach_v2a_200.pt
uv run python -m rl.coach.train --env dock --expert data/models/deploy/expert.ts --rigs --speed skill --rules recover \
  --device mps --num-envs 8192 --rollout 32 --hold 10 --gamma 0.99 --entropy 0.01 --init-std 0.5 --log-std-max -0.7 \
  --iters 400 --save-every 50 --out data/models/coach_v2a.pt
# export (same input keys as coach.ts; the expert is baked in)
uv run python -m rl.export --coach data/models/coach_v2.pt --coach-name coach_v2 --expert-ts data/models/deploy/expert.ts --out data/models/deploy
# final evaluation: 5 seeds x 2048 learners x 2400 s, one process per scheme
data/runs/coach_v2/final.sh data/runs/coach_v2/final guidance 5
```
