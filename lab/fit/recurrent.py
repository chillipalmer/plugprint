"""Train the small recurrent model. Needs the optional training framework;
playback does not."""
from __future__ import annotations

import copy
import math
import os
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


DEVICE_ENV = "PLUGPRINT_TORCH_DEVICE"
#: Consecutive diverged steps (each restarting from the last finite weights
#: at half the learning rate) before training gives up.
MAX_BAD_STEPS = 8


def pick_device(want: str | None = None) -> str:
    """The device recurrent training runs on: `want`, else $PLUGPRINT_TORCH_DEVICE,
    else "auto": a CUDA GPU, else the CPU. Apple silicon's GPU ("mps") is
    only used when asked for: on this small model it trains about three
    times slower than the CPU of the same machine."""
    import torch

    want = (want or os.environ.get(DEVICE_ENV) or "auto").lower()
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want not in ("cpu", "cuda", "mps"):
        raise ValueError(f"unknown training device {want!r} (auto, cpu, cuda or mps)")
    return want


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
    device: str | None = None       # None: pick_device()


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

    device = pick_device(cfg.device)
    if device != "cpu":
        try:
            _gpu_check(Net, device)
        except Exception as exc:    # an operation the GPU backend lacks
            say(f"recurrent training: {device} unusable ({exc}); using the CPU")
            device = "cpu"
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
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    good = copy.deepcopy(net.state_dict())      # last weights known to be finite
    peak_lr, bad, bad_total = cfg.lr, 0, 0
    total = cfg.seq + cfg.warm
    start_time = time.monotonic()
    step = 0
    for step in range(1, cfg.steps + 1):
        # Cosine decay over whichever runs out first, the steps or the time
        # limit, so a time-limited round still ends at a low learning rate.
        frac = max((step - 1) / cfg.steps, (time.monotonic() - start_time) / max(cfg.time_limit_s, 1e-9))
        lr = peak_lr / 20 + (peak_lr - peak_lr / 20) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        for group in opt.param_groups:
            group["lr"] = lr
        bx = np.empty((cfg.batch, total, 1), np.float32)
        by = np.empty((cfg.batch, total, 1), np.float32)
        for i in range(cfg.batch):
            k = int(rng.integers(len(xs)))
            s = int(rng.integers(0, len(xs[k]) - total))
            bx[i, :, 0] = xs[k][s:s + total]
            by[i, :, 0] = ys[k][s:s + total]
        tx, ty = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
        pred = net(tx)
        e = (pred - ty)[:, cfg.warm:]
        loss = (e ** 2).sum() / ((ty[:, cfg.warm:] ** 2).sum() + 1e-9)
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(norm)):
            # A step that overflowed would turn every weight into NaN: go
            # back to the last finite weights with a fresh optimiser and
            # half the learning rate.
            bad += 1
            bad_total += 1
            net.load_state_dict(good)
            peak_lr /= 2
            opt = torch.optim.Adam(net.parameters(), lr=peak_lr)
            say(f"recurrent step {step}: non-finite loss or gradient; back to the last finite weights, "
                f"peak learning rate {peak_lr:.1e}")
            if bad >= MAX_BAD_STEPS:
                say("recurrent training stopped: it keeps diverging")
                break
            continue
        opt.step()
        if step % 50 == 0:
            if all(bool(torch.isfinite(p).all()) for p in net.parameters()):
                good = copy.deepcopy(net.state_dict())
                bad = 0
        if step % 50 == 0:
            say(f"recurrent step {step}: train ESR {loss.item():.3e}")
        if time.monotonic() - start_time > cfg.time_limit_s:
            say("recurrent training stopped at its time limit")
            break
    if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):
        net.load_state_dict(good)
    say(f"recurrent training: {step} steps in {time.monotonic() - start_time:.0f} s on {device}"
        + (f" ({bad_total} non-finite steps skipped)" if bad_total else ""))

    net = net.to("cpu")
    g = net.gru
    d = lambda t: t.detach().double().numpy().copy()
    return RecurrentModel(sample_rate, d(g.weight_ih_l0), d(g.weight_hh_l0), d(g.bias_ih_l0), d(g.bias_hh_l0),
                          d(net.out.weight), d(net.out.bias), d(net.skip))


def _gpu_check(net_cls, device: str) -> None:
    """One forward and backward pass on `device`, so a backend that lacks an
    operation fails here rather than mid-training."""
    import torch

    net = net_cls().to(device)
    x = torch.zeros((1, 8, 1), device=device)
    net(x).sum().backward()
