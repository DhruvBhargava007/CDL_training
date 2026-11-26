"""Thin adapter: lofisim.DockEnv -> rl.protocol.BatchedEnv. The only rl/ code that knows lofisim.

speed="human": DockEnv's scripted HumanSpeed (competent gear choices). speed="skill": rl.learner.gear.SkillGear
drives DockEnv's speed_mode="action". speed="mix": each attempt draws one of the two (SkillGear with probability
mix_skill), so a policy sees both competent and novice gear timing. Expert and coach stay steering-only in all.

rigs=True: rig domain randomization over the 53 ft and 28 ft rigs (rl.rigs.RigMixture) plus start noise, and the
four rig parameters (L1, hitch_offset, L2, max_steer; raw SI) are appended to the observation (rig_obs).
"""
import torch

from rl.learner.gear import GearSignals, SkillGear
from rl.protocol import Step


class DockAdapter:
    def __init__(self, num_envs, device="cpu", seed=0, randomize=False, reset_to="start", speed="human",
                 gear_params=None, rigs=False, rig_obs=None, mix_skill=0.5, shaping_gamma=None, **kw):
        from lofisim import DockEnv, ParamRanges, load_scenario
        if rigs:
            from rl.rigs import RigMixture
            kw.setdefault("ranges", RigMixture())
            kw.setdefault("start_noise", (1.0, 0.05, 0.05))
        if randomize:
            kw.setdefault("ranges", ParamRanges.randomized(load_scenario().spec["rig"]))
            kw.setdefault("start_noise", (0.5, 0.035, 0.035))
        if speed not in ("human", "skill", "mix"):
            raise ValueError("bad speed")
        self.env = DockEnv(num_envs, device=device, seed=seed, reset_to=reset_to,
                           speed_mode="human" if speed == "human" else "action", **kw)
        self.rig_obs = bool(rigs) if rig_obs is None else rig_obs
        self.num_envs, self.obs_dim, self.act_dim = num_envs, self.env.obs_dim + 4 * self.rig_obs, 1
        self.dt, self.device = self.env.dt, self.env.device
        self.gear = SkillGear(num_envs, self.dt, gear_params, seed, self.device) if speed != "human" else None
        self.speed, self.mix_skill, self.shaping_gamma = speed, mix_skill, shaping_gamma
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.theta, self.theta_given = torch.rand(num_envs, generator=self.gen, device=self.device), False
        self.use_skill = torch.full((num_envs,), speed == "skill", device=self.device)
        if speed == "mix":
            self.use_skill = torch.rand(num_envs, generator=self.gen, device=self.device) < mix_skill

    def _cat(self, obs, params=None):
        if not self.rig_obs:
            return obs
        from rl.rigs import rig_obs
        return torch.cat([obs, rig_obs(self.env.params if params is None else params)], -1)

    @property
    def direction(self):
        return self.env.gear.sign()

    def set_theta(self, theta):
        """Driver skill for the gear model. Without this call each new attempt draws theta ~ U[0, 1]."""
        self.theta, self.theta_given = theta, True

    def _reset_driver(self, mask):
        if self.gear is not None:
            self.gear.reset(mask)
            if self.speed == "mix":
                new = torch.rand(self.num_envs, generator=self.gen, device=self.device) < self.mix_skill
                self.use_skill = torch.where(mask, new, self.use_skill)
            if not self.theta_given:
                new = torch.rand(self.num_envs, generator=self.gen, device=self.device)
                self.theta = torch.where(mask, new, self.theta)

    def reset(self, mask=None):
        obs = self.env.reset(mask)
        self._reset_driver(torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                           if mask is None else mask)
        return self._cat(obs)

    def _signals(self):
        from lofisim import kinematics as K
        from lofisim import scenario as S
        e = self.env
        st, sc, err = e.state, e.sc, e.sc.trailer_errors(e.state, e.params)
        c3, box = sc.spec["checkpoints"]["C3"], err["depth"]
        nose = e.params.L1 + sc.spec["rig"]["tractor"]["front_overhang"] + 2.0
        ahead = st[:, :2] + nose[:, None] * K.fwd(st[:, K.YAW])
        bad = (box > -1.5) & (box < 1.0) & ((err["rear_u"].abs() > 0.28) | (err["theta"].abs() > 0.10))
        return GearSignals(
            pos=st[:, :2], hitch=st[:, K.HITCH].abs(), misaligned=bad,
            parked=(box > c3["min_depth"] + 0.3) & (err["lateral"].abs() < c3["max_lateral"]),
            forward_clear=S.in_polygon(ahead, sc.polygon), fresh=e.time < self.dt / 2,
            reverse_gear=e.gear < 0)

    def step(self, action):
        action = action.reshape(self.num_envs, -1)[:, :1]
        if self.gear is not None:
            mode = self.gear(self.theta, self._signals())
            if self.speed == "mix":  # HumanSpeed is stateful: call it every step so it tracks the attempt
                mode = torch.where(self.use_skill, mode, self.env.human())
            action = torch.cat([action, mode[:, None].to(action.dtype)], -1)
        import copy
        e = self.env
        before = copy.copy(e.params)
        if self.shaping_gamma is not None:
            phi0 = e._potential(e.sc.trailer_errors(e.state, e.params))
        obs, reward, term, trunc, info = e.step(action)
        done = term | trunc
        if self.shaping_gamma is not None:
            # lofisim shapes with phi(s') - phi(s), which under discounting is a living penalty of
            # (1 - gamma) |phi| per step and makes early failure attractive far from the box. Use the
            # potential-based form gamma phi(s') - phi(s) on the true successor instead (Ng et al. 1999): the
            # pre-reset state where the attempt ended, else the current state, which after a rescue is the
            # restored checkpoint (so the progress lost by a rescue is charged and cannot be farmed).
            phi_end = e._potential(e.sc.trailer_errors(info["final_state"], before))
            phi_now = e._potential(e.sc.trailer_errors(e.state, e.params))
            fix = e.w["progress"] * (self.shaping_gamma * torch.where(done, phi_end, phi_now) - phi0)
            reward = reward - info["reward_terms"]["progress"] + fix
            info["reward_terms"]["progress"] = fix
        # final_obs must be the successor obs except where the attempt ended: a rescue continues the episode
        obs = self._cat(obs)
        info["final_obs"] = torch.where(done[:, None], self._cat(info["final_obs"], before), obs)
        self.last_info = info
        if done.any():
            self._reset_driver(done)
        # a timeout or hard stop truncates/ends the RL return and counts as a failed segment; under
        # rules="recover" a rescue (restore of the previous checkpoint) also counts as a failed segment for the
        # skill model. Pull-ups and encroachments are penalty events, never segment failures.
        rescued = info.get("rescued", torch.zeros_like(done))
        return Step(obs, reward, term, trunc, info["final_obs"], info["checkpoint_hit"],
                    (info["failure"] > 0) | rescued, self.direction)

    def planner_expert(self, _obs):
        """Geometric controller reading true sim state. A stand-in expert, not a trained policy."""
        from lofisim.planner import steer
        return steer(self.env)


def make_env(kind, num_envs, device="cpu", seed=0, **kw):
    if kind == "toy":
        from rl.toy import ToyLaneEnv
        return ToyLaneEnv(num_envs, seed=seed, device=device)
    return DockAdapter(num_envs, device, seed, **kw)
