# Expert v2 (2026-11-28)

`data/models/expert_v2.pt` → `data/models/deploy/expert_v2.ts`. It uses the same 25-key observation contract as
`expert.ts` (`EXPERT_KEYS`, in the same order). `expert.ts` is unchanged, because coaches depend on it.

## TL;DR
- The deployed `expert.ts` (exported from `data/models/expert_rec.pt`) reached 0.836 success on the vnl56 study rig
  with `--speed mix`. **Its policy was not the cause of the timeouts.** With the scripted `--speed human` driver it
  already reached 1.000. All the losses came from the `skill` gear model (`rl.learner.gear.SkillGear`), and 93% of
  those (284 of 305 failures at `--speed skill`) were a deadlock in that gear model that steering cannot change.
- The deadlock: SkillGear decides to stop (`parked`) as soon as the trailer rear is 0.3 m past C3's minimum depth,
  with no allowance for coasting. With the training creep, speed-lag and deceleration ranges, the rig coasts 0.5–3.4 m
  after that decision. About 28% of attempts therefore stop with the rear past the 18 m box depth. That is outside
  C3's window, and SkillGear has no "backed too far, ease forward" rule, so the rig stands still. After 180 s the
  segment rescue restores C2, the same stop happens again, and the attempt times out at 300 s. The policy controls
  only steering, so this caps success at about 0.72 under `--speed skill` and about 0.85 under `--speed mix` for
  **any** steering policy. The lofisim planner (0.67) and every expert checkpoint (0.70–0.72) sit at that cap.
  Renders: `data/runs/expert_v2/renders/skillgear_overshoot_env{4,24}.png`.
- Fix, opt-in and kept inside `rl/expert`: `rl/expert/gear.py: StopAwareGear`. It keeps all of SkillGear (late,
  spurious and short pull-ups, positioning moves) and replaces only the stop decision with `lofisim.env.HumanSpeed`'s
  rule: stop early enough to coast to depth, and ease forward when past the end of the box. The new `--gear stopaware`
  flag is on `rl.expert.train` and `rl.expert.evaluate`. The default (`skill`) and `rl/learner` are unchanged, so the
  coach's results are unaffected. **Recommendation:** whoever owns `rl/learner/gear.py` should port this stop rule
  there (or adopt `StopAwareGear`). Until then, the coach trains and evaluates with simulated learners that sometimes
  cannot finish, whatever the steering does.
- Once the deadlock was removed, the remaining failures were real steering failures: repeated short novice
  pull-ups at the box opening that never line up, until the 4-pull-up rescue fires (render
  `stopaware_fail_env{117,151}.png`). Fine-tuning with PPO under StopAwareGear fixed most of them.
- **Result (vnl56 study rig, StopAwareGear): success 0.979 → 0.994 at `--speed skill` and 0.989 → 0.999 at
  `--speed mix`, with no jackknife warnings.** A held-out seed (2000, n=2048) gives 0.997 and 0.998. Every other rig
  also improves under StopAwareGear and stays at 1.000 under `--speed human`. Under the original SkillGear the
  official command gives 0.843 (was 0.836). That is the deadlock cap, not the policy.

## Before / after
n = 1024 per cell, seed 1000, rules `recover`. Each cell shows success / pull-ups per attempt / encroachments per
attempt / jackknife warnings per attempt. vnl56 = `--scenario scenarios/alley_dock_v1_vnl56.yaml` (the calibrated
study rig, L1 5.633, hitch 0.272, L2 11.065). The other rigs are `--rig vnl|28|hull|53`. Before = `deploy/expert.ts`,
after = `deploy/expert_v2.ts` (identical to `expert_v2.pt`). Raw JSON: `data/runs/expert_v2/{before,v2b}_<rig>_<speed>[_stopaware].json`.

### `--gear stopaware` (gear deadlock removed; the meaningful comparison)
| rig | speed | before | after |
|---|---|---|---|
| **vnl56** | skill | 0.979 / 0.96 / 0.29 / 0 | **0.994** / 0.87 / 0.05 / 0 |
| **vnl56** | mix | 0.989 / 0.45 / 0.13 / 0 | **0.999** / 0.43 / 0.02 / 0 |
| vnl (53 ft tri-axle) | skill | 0.988 / 0.85 / 0.19 / 0.047 | 0.998 / 0.78 / 0.05 / 0.022 |
| vnl | mix | 0.986 / 0.51 / 0.12 / 0.019 | 0.996 / 0.44 / 0.02 / 0.009 |
| 28 ft | skill | 0.926 / 2.08 / 0.92 / 0.065 | 0.986 / 0.85 / 0.17 / 0.001 |
| 28 ft | mix | 0.943 / 1.53 / 0.60 / 0.028 | 0.993 / 0.62 / 0.11 / 0.001 |
| hull | skill | 0.941 / 1.61 / 0.68 / 0.019 | 0.989 / 0.94 / 0.21 / 0.003 |
| hull | mix | 0.947 / 1.16 / 0.41 / 0.008 | 0.990 / 0.60 / 0.13 / 0.002 |
| 53 (provisional) | skill | 0.915 / 1.54 / 0.73 / 0.002 | 0.955 / 1.30 / 0.38 / 0.001 |
| 53 | mix | 0.938 / 0.92 / 0.45 / 0.002 | 0.978 / 0.61 / 0.20 / 0.001 |

### `--speed human` (scripted competent driver; the gear model does not matter)
| rig | before | after |
|---|---|---|
| vnl56 | 1.000 / 0.05 / 0.005 / 0, 54.6 s | 1.000 / 0.16 / 0 / 0, 58.1 s |
| vnl | 1.000 / 0.03 / 0.001 / 0, 53.3 s | 1.000 / 0.15 / 0 / 0, 57.6 s |
| 28 ft | 0.979 / 0.86 / 0.20 / 0, 77.6 s | 1.000 / 0.35 / 0.06 / 0, 65.3 s |
| hull | 0.983 / 0.55 / 0.10 / 0, 67.3 s | 1.000 / 0.28 / 0.05 / 0, 62.6 s |
| 53 | 0.996 / 0.06 / 0.009 / 0, 53.5 s | 1.000 / 0.07 / 0 / 0, 54.9 s |

The one regression: on the two VNL rigs with the scripted driver, pull-ups rose 0.05 → 0.16 per attempt and mean time
rose about 4 s (success stays 1.000 and encroachments reach 0). The candidate `expert_v2c.pt` (below) avoids it
(vnl56 human: 0.05 pull-ups, 54.5 s). It is slightly better on vnl56 under skill (0.999), but clearly worse on
28 ft, hull and 53 (0.978 / 0.980 / 0.935 under skill+stopaware). v2b was chosen for its robustness across rigs.

### Default `--gear skill` (the original command; capped by the deadlock)
| rig | speed | before | after |
|---|---|---|---|
| **vnl56** | mix | 0.836 (timeouts 0.163) | 0.843 (0.157) |
| vnl56 | skill | 0.702 | 0.714 |
| vnl | mix / skill | 0.840 / 0.704 | 0.846 / 0.706 |
| 28 ft | mix / skill | 0.808 / 0.675 | 0.846 / 0.709 |
| hull | mix / skill | 0.812 / 0.676 | 0.844 / 0.701 |
| 53 | mix / skill | 0.806 / 0.659 | 0.825 / 0.678 |

Even here encroachments, pull-ups and jackknife warnings drop on every rig (for example 28 ft skill: encroachments
1.56 → 0.79, jackknife warnings 0.086 → 0.001).

## Recipe
The lineage was recovered from the checkpoint metadata and `data/runs/expert_*.log`. `deploy/expert.ts` is
`expert_rec.pt`, iteration 850, resumed from `expert.pt` (550) with `--rigs --speed mix --rules recover
--gamma 0.999 --lr 2e-5 --target-kl 0 --bc-coef 0.5 --freeze-norm`. v2 continues from it with the same recipe plus
the StopAwareGear driver and a weaker planner-imitation regularizer:
```
uv run python -m rl.expert.train --rigs --speed mix --rules recover --gear stopaware --gamma 0.999 --lr 2e-5 \
  --target-kl 0 --bc-coef 0.1 --freeze-norm --resume data/models/expert_rec.pt --device mps --num-envs 8192 \
  --iters 300 --save-every 25 --threads 4 --seed 1 --out data/models/expert_v2b.pt    # iteration 850 -> 1150
cp data/models/expert_v2b.pt data/models/expert_v2.pt
# export WITHOUT touching expert.ts (python -m rl.export --expert always writes <out>/expert.ts):
uv run python -c "from rl.export import export; export('data/models/expert_v2.pt', 'data/models/deploy/expert_v2.ts', 'expert')"
```
Logs: `data/runs/expert_v2/train_v2{a,b,c}.log`. Training took about 8 minutes on MPS, shared with a coach run.

Variants (all resumed from `expert_rec.pt`, StopAwareGear, 8192 envs):
| run | change | vnl56 skill+SA | 28 skill+SA | 53 skill+SA |
|---|---|---|---|---|
| v2a | bc 0.5 (original) | 0.998 | 0.940 | 0.924 |
| **v2b** | **bc 0.1** | **0.994** | **0.986** | **0.955** |
| v2c | bc 0.1, lr 4e-5, `--mix-skill 0.75`, 400 iters | 0.999 | 0.978 | 0.935 |
| (dropped) | lr 1e-4 + `--critic-warmup 20` | diverged right after warmup (KL 3, value loss 60) | | |

The planner the BC term imitates reaches only 0.67 under SkillGear, so a strong pull toward it (0.5) slows
improvement on the short and provisional rigs.

## Evaluation commands
```
S=scenarios/alley_dock_v1_vnl56.yaml
for E in data/models/deploy/expert.ts data/models/deploy/expert_v2.ts; do
  for sp in human skill mix; do
    uv run python -m rl.expert.evaluate --expert $E --scenario $S --speed $sp --n 1024             # original gear
    uv run python -m rl.expert.evaluate --expert $E --scenario $S --speed $sp --n 1024 --gear stopaware
    for r in vnl 28 hull 53; do
      uv run python -m rl.expert.evaluate --expert $E --rig $r --speed $sp --n 1024 [--gear stopaware]
    done
  done
done
```

## Code changes (all opt-in; defaults unchanged)
- `rl/expert/gear.py` (new): `StopAwareGear(SkillGear)` and `use_stop_aware(adapter, seed)`, which swaps a
  DockAdapter's gear model in place. It is a no-op for `speed="human"`.
- `rl/expert/train.py`: adds `--gear {skill,stopaware}` (also applied to the DAgger env) and `--mix-skill` (the
  share of SkillGear attempts under `--speed mix`, default 0.5 as before). Checkpoint metadata now also records
  gear, mix_skill and resume.
- `rl/expert/evaluate.py`: adds `--gear {skill,stopaware}`.
- `tests/test_expert_gear.py`: checks that SkillGear deadlocks past the box and StopAwareGear eases forward, that the
  coast-aware stop works, and that `use_stop_aware` is a no-op for human speed.

## Assumptions
- **Stop rule:** every simulated driver, novice or not, sees the end of the dock box and stops early enough to coast
  to it, or eases forward after overshooting. The rule is skill-independent, like HumanSpeed's. Novice error stays in
  pull-up timing, frequency and distance, as in SkillGear. All of this is a guess until pilot data shows how
  novices actually stop.
- **Rigs:** the vnl56 study rig (L1 5.633, L2 11.065) is not a named component of `RigMixture`. It is covered only by
  the uniform "hull" component (20% of draws). I did not add it to the mixture because `rl/rigs.py` is shared with
  the coach, and v2 already reaches 1.000 / 0.994 / 0.999 on it under human / skill / mix with StopAwareGear.
- **Scope:** `--rig scenario` evaluates the spec's rig at nominal values, with the training ranges for steer rate,
  creep and timing. Yard and box geometry are identical in `alley_dock_v1.yaml` and `alley_dock_v1_vnl56.yaml`.
- **"No jackknifes":** read as no jackknife warnings (|hitch| > 60°) on the study rig. There are 0 in every vnl56
  cell. The other rigs keep a small rate (≤ 0.022 per attempt).
- **ATS transfer** of v2 is untested. Its human-speed behaviour is close to v1 (slightly more pull-ups on the VNL rigs).
