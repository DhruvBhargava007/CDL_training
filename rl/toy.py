"""Tiny steering task used to test rl/ without lofisim. Not a truck model."""
import torch

from rl.protocol import Step


class ToyLaneEnv:
    """Keep y near 0: y' = steer + drift. Passing every `seg` steps is a success; |y| > 1 is a failure."""
    act_dim = 1

    def __init__(self, num_envs=64, dt=0.1, horizon=60, seg=15, seed=0, device="cpu",
                 flip=0):
        self.flip = flip  # > 0: direction alternates R/F every `flip` steps; forward inverts the steering effect
        self.obs_dim = 3 if flip else 2
        self.num_envs, self.dt, self.horizon, self.seg = num_envs, dt, horizon, seg
        self.device = torch.device(device)
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.y = torch.zeros(num_envs, device=self.device)
        self.drift = torch.zeros_like(self.y)
        self.t = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def _obs(self):
        o = torch.stack([self.y, self.drift], -1)
        return torch.cat([o, self.direction[:, None].float()], -1) if self.flip else o

    @property
    def direction(self):
        if not self.flip:
            return torch.full_like(self.t, -1)
        return torch.where((self.t // self.flip) % 2 == 0, -1, 1)

    def _rand(self):
        return 2 * torch.rand(self.num_envs, generator=self.gen, device=self.device) - 1

    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.y = torch.where(mask, 0.5 * self._rand(), self.y)
        self.drift = torch.where(mask, 0.4 * self._rand(), self.drift)
        self.t = torch.where(mask, 0, self.t)
        return self._obs()

    def step(self, action):
        a = action.reshape(self.num_envs, -1)[:, 0].clamp(-1, 1)
        self.y = self.y + self.dt * (-self.direction * a + self.drift)
        self.t = self.t + 1
        failure = self.y.abs() > 1
        success = (self.t % self.seg == 0) & ~failure
        truncated = (self.t >= self.horizon) & ~failure
        reward = 1 - self.y.abs() - 5.0 * failure
        final = self._obs()
        done = failure | truncated
        obs = self.reset(done) if done.any() else final
        return Step(obs, reward, failure, truncated, final, success, failure,
                    self.direction)


def toy_expert(obs):
    u = (-2.0 * obs[:, 0] - obs[:, 1]).clamp(-1, 1)
    return -obs[:, 2] * u if obs.shape[1] > 2 else u
