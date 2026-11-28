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
