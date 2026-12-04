# Coach quality: what human data is needed (pilot and main study)

Everything about coach quality so far (rl/coach/RESULTS.md, "Coach v4") is measured on **simulated learners**
whose steering errors, learning dynamics (guidance PFA) and guidance dependence are our assumptions. None of it is
evidence about people. This note lists what must be collected to (a) replace the assumptions with fitted models and
(b) test the coach's quality directly.

## What remains unproven until humans are measured

1. That the learner model is right: real backing errors (wrong-way steering, noise, lag, bias), how they shrink
   with practice, and how they depend on the help given.
2. That assistance costs learning at all (the guidance-hypothesis credit `(1 - mean λ^p)^κ`), and how strongly
   (p, κ). The coach's whole advantage depends on this trade-off; under the paper's PFA (help is free) every scheme
   is close.
3. That guidance dependence exists in this task and decays the way we model it (D after each segment with rate η;
   post-test performance θ − δ D). This is what makes fading at the end of the block worthwhile.
4. That the skill belief works on people: the per-segment likelihoods (log learner-vs-expert gap, log segment
   time) are fitted on simulated learners. Human gaps and times may relate to skill differently (e.g. cautious
   slow experts).
5. That the blended steering feels acceptable (no fighting, no surprise), at the deploy blending rates.
6. Transfer: post-test in ATS, not in the real truck.

## Phase A: model-fitting pilot (no learned coach needed)

Goal: fit the learner model, PFA/credit and the belief likelihoods; check they predict held-out sessions.

- **Participants:** 12-16 novices (no CDL, no truck-backing experience), plus 3-4 experienced drivers (CDL holders
  or proficient ATS players) to anchor θ ≈ 1. The paper validated its learner model on 118 laps; with ~20
  attempts each and 3 segments per attempt, 12 novices give ~700 segment observations.
- **Design:** within each participant, blocks with fixed assistance levels so the λ effect on learning is
  identifiable: pre-test (2 unassisted) → 3 practice blocks of 5 attempts at λ ∈ {0, 0.3, 0.6} in a
  counterbalanced order (or randomized per participant between-subject if carry-over is a concern) with a 2-attempt
  unassisted probe after each block → post-test (2 unassisted). Optional retention test after 24-48 h (2
  unassisted), which is the cleanest test of guidance dependence.
- **Logged (already by study.pilot / deploy.coach):** per control step h, e, λ, executed steering, gear, pose;
  per attempt the scorer result (checkpoints with times, pull-ups, encroachments, jackknife warnings, rescues,
  final error, CDL-style points).
- **Fits:**
  - `rl.learner.fit` for the steering noise model per direction (extend with lag and bias terms if residuals show
    them; held-out family "lag"/"bias" in the benchmark tests whether the coach would cope).
  - PFA + credit (p, κ) and dependence (δ, η): fit by maximum likelihood on the probe/post-test outcomes given
    the λ schedule each person received (needs a small extension of `rl.learner.fit.fit_pfa` with the credit and
    D terms; the forward model is `rl.learner.population.Population`).
  - Belief likelihoods: build rows {segment, theta, lam, gap_rms, time_s} per passed segment (θ labels from the
    fitted PFA filter, `rl.learner.fit.filter_skill`), then `deploy.belief.fit_filter` → JSON →
    `python -m rl.export --coach <v4.pt> --belief <json>` (the hook described in deploy/belief.py).
- **Validation:** checkpoint-level skill prediction RMSE on held-out participants (as the paper), calibration of
  the belief (coverage of its 80 % interval), and whether the fitted population lies inside the training
  ranges of `rl.learner.population.TRAIN`. If not, widen the ranges and retrain the coach.

## Phase B: coach comparison (the claim "the coach is excellent")

- **Arms (between-subject):** L2C v4 (retrained on the Phase-A-fitted population), MIA (tol 0.1), RBF
  (0.8 → 0.2), and an unassisted-practice control. If budget allows, mia_fade (MIA scaled by 1 − progress), since it
  is the strongest hand-made baseline in simulation.
- **Protocol:** as CLAUDE.md Phase 9: unassisted pre-test (2 attempts) → coached block (15 attempts or 40 min) →
  unassisted post-test (2 attempts), plus a delayed retention test (2 attempts, 24-48 h) if possible.
- **Primary outcome:** post − pre change in unassisted success rate and CDL-style points (pre-registered, one
  primary). Secondary: attempt time, pull-ups, encroachments, final lateral/heading error, rescues during the block,
  retention.
- **Sample size:** the simulated paired effect of L2C v4 over the best baseline is small relative to the
  per-learner spread of a 2-attempt test (see RESULTS.md for the numbers). Between-subject with 2 test attempts this
  needs on the order of hundreds of participants per arm for the small effects, so for a feasible study (20-30 per
  arm, as in the paper's size class) **lengthen the tests (≥ 6 attempts) or use a continuous primary (points,
  time)**, and treat Phase B as a pilot that estimates the effect size. State this as a limitation; do not claim
  superiority from a 2-attempt test with 20 people per arm.
- **Safety/acceptability:** a short questionnaire after the block (perceived control, "did the help fight me",
  workload, e.g. NASA-TLX), and logged λ oscillation and |executed − human| when λ is high.
- **Belief check:** log the coach's belief every pass; compare it with the post-hoc PFA skill estimate.

## Decision rules

- If Phase A finds no learning cost of assistance (p, κ such that credit ≈ 1 for the λ used), the learned coach has
  no trade-off to exploit; ship MIA (simpler) and retrain only if a later study finds a cost.
- If guidance dependence (δ) is ≈ 0, fading at the end of the block is unnecessary; the v4 advantage that relies on it
  disappears and should be re-measured in simulation with the fitted population before Phase B.

## Added after coach v5 (deployed task distribution)
- In simulation, routes from anywhere, varied slots and obstacles did **not** make the comparison less saturated:
  52 % of simulated learners reach full skill without coaching (46 % on the fixed dock). The model credits every
  passed segment, and a route adds an easy one per attempt. Whether real learners saturate within a 40-minute block
  is an empirical question for Phase A. Measure it before fixing the block length for Phase B. If people plateau
  early, shorten the block or add a delayed retention test, which also discriminates the coaches better.
- Phase A should log the route phase separately (`cmd.route` rows already do). Route steering errors are mostly
  forward-driving errors and may teach little about backing. The v5 learning model counts the route segment like
  any other, and that assumption needs data.
- The deploy loop now passes the coach the route phase, slot geometry and rescue count. A coaching block started with
  `deploy.coach --belief-prior <pre-test summary.json>` uses the skill belief that a passive `--track-belief` run
  estimated during the unassisted pre-test.
