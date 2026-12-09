"""Train the small recurrent model. Needs the optional training framework;
playback does not."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..models import RecurrentModel


def available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class RNNConfig:
    hidden: int = 16
    seq: int = 4096
    warm: int = 1024
    batch: int = 16
    steps: int = 600
    lr: float = 3e-3
    seconds: float = 120.0
    time_limit_s: float = 1800.0
    seed: int = 0


def fit_recurrent(train_pairs, sample_rate: int, cfg: RNNConfig, init: RecurrentModel | None = None,
                  progress=None) -> RecurrentModel:
    import torch

    say = progress or (lambda m: None)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    xs = [x.astype(np.float32) for x, _, _ in train_pairs]
    ys = [y.astype(np.float32) for _, y, _ in train_pairs]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(2, cfg.hidden, batch_first=True)
            self.out = torch.nn.Linear(cfg.hidden, 2)
            torch.nn.init.zeros_(self.out.weight)
            torch.nn.init.zeros_(self.out.bias)
            self.skip = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            h, _ = self.gru(torch.cat([x, x * x], dim=-1))
            ro = self.out(h)
            return self.skip * x + ro[..., :1] + x * ro[..., 1:]

    net = Net()
    if init is not None:
        with torch.no_grad():
            net.gru.weight_ih_l0.copy_(torch.tensor(init.w_ih))
            net.gru.weight_hh_l0.copy_(torch.tensor(init.w_hh))
            net.gru.bias_ih_l0.copy_(torch.tensor(init.b_ih))
            net.gru.bias_hh_l0.copy_(torch.tensor(init.b_hh))
            net.out.weight.copy_(torch.tensor(init.w_out))
            net.out.bias.copy_(torch.tensor(init.b_out))
            net.skip.copy_(torch.tensor(init.skip))
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr / 20)
    total = cfg.seq + cfg.warm
    start_time = time.monotonic()
    for step in range(1, cfg.steps + 1):
        bx = np.empty((cfg.batch, total, 1), np.float32)
        by = np.empty((cfg.batch, total, 1), np.float32)
        for i in range(cfg.batch):
            k = int(rng.integers(len(xs)))
            s = int(rng.integers(0, len(xs[k]) - total))
            bx[i, :, 0] = xs[k][s:s + total]
            by[i, :, 0] = ys[k][s:s + total]
        tx, ty = torch.from_numpy(bx), torch.from_numpy(by)
        pred = net(tx)
        e = (pred - ty)[:, cfg.warm:]
        loss = (e ** 2).sum() / ((ty[:, cfg.warm:] ** 2).sum() + 1e-9)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            say(f"recurrent step {step}: train ESR {loss.item():.3e}")
        if time.monotonic() - start_time > cfg.time_limit_s:
            say("recurrent training stopped at its time limit")
            break

    g = net.gru
    d = lambda t: t.detach().double().numpy().copy()
    return RecurrentModel(sample_rate, d(g.weight_ih_l0), d(g.weight_hh_l0), d(g.bias_ih_l0), d(g.bias_hh_l0),
                          d(net.out.weight), d(net.out.bias), d(net.skip))
