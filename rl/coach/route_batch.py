"""Batched (vectorized) twin of lofisim.route.Tracker for many envs on the GPU.

lofisim.route.Tracker loops over envs in Python (fine for one truck in ATS, too slow for 16k simulated learners).
BatchTracker implements the same control law on padded tensors: per leg (run of constant direction), find the
nearest path point in a 40-row window from the last index (tractor rear axle on forward legs, trailer axle on
reverse legs), switch to the next leg when the remaining leg length is below the stopping distance + 0.2 m, aim
look_fwd / look_rev metres ahead (extended straight past the leg end), then pure pursuit (forward) or trailer-axle
pursuit -> desired hitch -> steering (reverse), as Tracker._steer. tests/test_coach_v5.py checks it against
Tracker on planned routes.

    lib = PathLibrary(paths, params_rows, device)    # paths: list of (N, 7) lofisim.route paths (canonical frame)
    tr = BatchTracker(lib, B, device)
    tr.assign(mask, episode_idx)                     # start following episode paths in masked rows
    steer, direction, done = tr.step(state, coast, params)
"""
import torch

from lofisim import kinematics as K
from lofisim.route import PS, legs

WINDOW = 40


class PathLibrary:
    """Padded paths (E, N, 7), trailer-axle points (E, N, 2), legs (E, L, 3) = (start row, end row, dir)."""

    def __init__(self, paths, params_rows, device="cpu"):
        self.E = len(paths)
        n = max(p.shape[0] for p in paths)
        lg = [legs(p) for p in paths]
        nl = max(len(x) for x in lg)
        P = torch.zeros(self.E, n, 7)
        TAX = torch.zeros(self.E, n, 2)
        LEG = torch.zeros(self.E, nl, 3, dtype=torch.long)
        ARC = torch.full((self.E, n), float("inf"))
        for i, (p, l_, pr) in enumerate(zip(paths, lg, params_rows)):
            m = p.shape[0]
            P[i, :m] = p
            P[i, m:] = p[-1]
            ARC[i, :m] = p[:, PS]
            prm = K.Params(**{k: torch.full((m,), float(v)) for k, v in pr.items()})
            st = torch.cat([p[:, :4], p.new_zeros(m, 2)], 1)
            TAX[i, :m] = K.trailer_axle(st, prm)
            TAX[i, m:] = TAX[i, m - 1]
            for j, (s, e, d) in enumerate(l_):
                LEG[i, j] = torch.tensor([s, e, d])
            LEG[i, len(l_):] = LEG[i, len(l_) - 1]
        self.n_legs = torch.tensor([len(x) for x in lg], device=device)
        self.P, self.TAX, self.LEG, self.ARC = P.to(device), TAX.to(device), LEG.to(device), ARC.to(device)
        self.length = torch.tensor([float(p[-1, PS]) for p in paths], device=device)


class BatchTracker:
    def __init__(self, lib: PathLibrary, B, device="cpu", look_fwd=5.0, look_rev=4.0, k_hitch=0.8, max_hitch=0.6):
        self.lib, self.B, self.device = lib, B, torch.device(device)
        self.lf, self.lr, self.kh, self.mh = look_fwd, look_rev, k_hitch, max_hitch
        z = torch.zeros(B, dtype=torch.long, device=self.device)
        self.ep, self.leg, self.idx = z.clone(), z.clone(), z.clone()
        self.done = torch.ones(B, dtype=torch.bool, device=self.device)

    def assign(self, mask, episodes):
        self.ep = torch.where(mask, episodes, self.ep)
        self.leg = torch.where(mask, 0, self.leg)
        self.idx = torch.where(mask, 0, self.idx)
        self.done = torch.where(mask, False, self.done)

    def _leg(self):
        L = self.lib.LEG[self.ep, self.leg]
        return L[:, 0], L[:, 1], L[:, 2]

    def _pts(self, rows, d):
        """rows (B, k) absolute path rows -> reference points (B, k, 2): path xy (forward) / trailer axle."""
        e = self.ep[:, None].expand_as(rows)
        fw = self.lib.P[e, rows, :2]
        rv = self.lib.TAX[e, rows]
        return torch.where((d > 0)[:, None, None], fw, rv)

    def step(self, state, coast, params):
        """state (B, 6), coast (B,) m, params: lofisim Params with (B,) rows. Returns steer (B,), dir (B,), done (B,)."""
        B, dev = self.B, self.device
        ar = torch.arange(B, device=dev)
        tax_now = K.trailer_axle(state, params)
        s, e, d = self._leg()
        ref = torch.where((d > 0)[:, None], state[:, :2], tax_now)
        lo = torch.maximum(self.idx, s)
        rows = (lo[:, None] + torch.arange(WINDOW, device=dev)[None]).minimum(e[:, None])
        dist = (self._pts(rows, d) - ref[:, None]).norm(dim=-1)
        jj = rows[ar, dist.argmin(1)]
        arc = self.lib.ARC[self.ep]  # (B, N)
        remaining = arc[ar, e] - arc[ar, jj]
        adv = ~self.done & (remaining < coast + 0.2)
        last = self.leg + 1 >= self.lib.n_legs[self.ep]
        finish = adv & last
        nxt = adv & ~last
        self.done = self.done | finish
        self.leg = torch.where(nxt, self.leg + 1, self.leg)
        s2, e2, d2 = self._leg()
        jj = torch.where(nxt, s2, jj)
        s, e, d = s2, e2, d2
        ref = torch.where((d > 0)[:, None], state[:, :2], tax_now)
        # lookahead target along the leg, extended straight past its end
        look = torch.where(d > 0, torch.full_like(remaining, self.lf), torch.full_like(remaining, self.lr))
        want = arc[ar, jj] + look
        k = torch.searchsorted(arc.contiguous(), want[:, None].contiguous())[:, 0]
        k = torch.maximum(torch.minimum(k, e), jj)
        tgt = self._pts(k[:, None], d)[:, 0]
        over = (want - arc[ar, k]).clamp(min=0)
        pe = self._pts(e[:, None], d)[:, 0]
        pe1 = self._pts((e - 1).maximum(s)[:, None], d)[:, 0]
        dirv = pe - pe1
        has = (e > s) & (over > 0)
        tgt = torch.where(has[:, None], tgt + over[:, None] * dirv / dirv.norm(dim=-1, keepdim=True).clamp(min=1e-6),
                          tgt)
        steer = self._steer(state, tgt, ref, d, params)
        self.idx = torch.where(self.done, self.idx, jj)
        live = ~self.done
        return torch.where(live, steer, 0.0), torch.where(live, d, 0), self.done.clone()

    def _steer(self, st, tgt, ref, d, p):
        L1, h, L2, ms = p.L1, p.hitch_offset, p.L2, p.max_steer
        yaw, hitch = st[:, K.YAW], st[:, K.HITCH]
        dv = tgt - ref
        f, lf = K.fwd(yaw), K.left(yaw)
        alpha_f = torch.atan2((dv * lf).sum(-1), (dv * f).sum(-1))
        delta_f = torch.atan(2 * L1 * torch.sin(alpha_f) / dv.norm(dim=-1).clamp(min=1.0))
        y2 = yaw + hitch
        back, lb = -K.fwd(y2), -K.left(y2)
        alpha_r = torch.atan2((dv * lb).sum(-1), (dv * back).sum(-1))
        kappa = 2 * torch.sin(alpha_r) / dv.norm(dim=-1).clamp(min=1.0)
        hd = torch.asin((kappa * L2).clamp(-0.95, 0.95)).clamp(-self.mh, self.mh)
        w1 = (torch.sin(hitch) / L2 - self.kh * (hd - hitch)) / (1 - h * torch.cos(hitch) / L2)
        delta_r = torch.atan(-L1 * w1)
        delta = torch.where(d > 0, delta_f, delta_r)
        return (delta / ms).clamp(-1, 1)

