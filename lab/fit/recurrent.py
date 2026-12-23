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
from ..models.recurrent import dc_pole, rest_state, silent_bias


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
LOSS_FLOOR = 1e-3         # of the training data's mean energy, per scored sample
LR_RECOVER_STEPS = 300   # good steps before a halved learning rate doubles again
REST_TRACK_STEPS = 64     # silent steps per training step that track the rest state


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
    #: Each batch row can be a stream that carries its state from one
    #: step's window to the next (truncated backpropagation through time),
    #: restarting elsewhere at this rate per step or when its segment runs
    #: out. 1.0 restarts every row every step (independent windows): on
    #: real compressors streams gained nothing and cost the limiter 2-4x in
    #: dev ESR, so independent windows are the default.
    restart: float = 1.0
    #: Share of restarts that go to the loudest of several candidate places
    #: (0: uniform; on a real limiter loud sampling did not help).
    loud: float = 0.0
    readout: str = "rest"
    #: High-pass corner of the DC blocker on the readout terms ("rest"
    #: readout): it keeps the clone from adding DC while signal plays.
    dc_block_hz: float = 5.0
    #: With a value a > 0, half the loss is the error after the first-order
    #: pre-emphasis e[n] - a e[n-1] (relative to the target's, filtered the
    #: same way): a plain sample error mostly rewards the low end, and a
    #: clone fitted on it can round off the bright attack of each hit.
    pre_emphasis: float = 0.0


def fit_recurrent(train_pairs, sample_rate: int, cfg: RNNConfig, init: RecurrentModel | None = None,
                  progress=None, knob: dict | None = None) -> RecurrentModel:
    """Train on (input, output, warm-up) pairs. With `knob` (a settings
    grid's knob: pid, name and the grid ends low and high), every pair
    carries a fourth item, its setting's knob value scaled to 0..1, and the
    model learns all the settings at once with the value as an input."""
    import torch

    say = progress or (lambda m: None)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    xs = [p[0].astype(np.float32) for p in train_pairs]
    ys = [p[1].astype(np.float32) for p in train_pairs]
    if init is not None and knob is None:
        knob = init.knob
    conditioned = knob is not None
    if conditioned and any(len(p) < 4 for p in train_pairs):
        raise ValueError("knob-conditioned training needs each pair's knob value")
    cs = [float(p[3]) if conditioned else 0.0 for p in train_pairs]
    knob_values = sorted(set(cs))
    knob_index = [knob_values.index(c) for c in cs]
    n_in = 4 if conditioned else 2
    gain_form = conditioned and knob.get("form", "inputs") == "gain"

    readout = init.readout if init is not None else cfg.readout
    if conditioned and readout != "rest":
        raise ValueError("knob-conditioned training needs the rest readout")
    block_hz = (init.dc_block_hz if init is not None else cfg.dc_block_hz) if readout == "rest" else 0.0
    pole = dc_pole(block_hz, sample_rate)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(n_in, cfg.hidden, batch_first=True)
            self.out = torch.nn.Linear(cfg.hidden, 2)
            torch.nn.init.zeros_(self.out.weight)
            torch.nn.init.zeros_(self.out.bias)
            self.skip = torch.nn.Parameter(torch.ones(1))
            if gain_form:
                # input and output gain laws over the knob, starting at unity
                self.knob_gain = torch.nn.Parameter(torch.zeros(2, 3))
            # The state the cell settles to in silence ("rest" readout):
            # tracked during training without gradient, warm-started from
            # its last value, and computed exactly for the exported model.
            # One rest state per knob value in the training data.
            self.register_buffer("h_rest", torch.zeros(len(knob_values), cfg.hidden))

        def track_rest(self, steps=REST_TRACK_STEPS):
            g = self.gru
            d = lambda t: t.detach().double().cpu().numpy()
            w_ih, b_ih = d(g.weight_ih_l0), d(g.bias_ih_l0)
            for k, c in enumerate(knob_values):
                bias = silent_bias(w_ih, b_ih, c if conditioned else None)
                h, _ = rest_state(d(g.weight_hh_l0), bias, d(g.bias_hh_l0), d(self.h_rest[k]), max_steps=steps)
                if np.all(np.isfinite(h)):
                    self.h_rest[k].copy_(torch.from_numpy(h).to(self.h_rest))

        def forward(self, x, h0=None, c=None, k=None):
            """x (B, T, 1); with a knob, c (B, 1, 1) the rows' knob values and
            k (B,) the index of each row's rest state."""
            g_out = None
            if gain_form:
                poly = torch.cat([torch.ones_like(c), c, c * c], dim=-1)      # (B, 1, 3)
                g = torch.exp(poly @ self.knob_gain.T)                         # (B, 1, 2)
                x, g_out = x * g[..., :1], g[..., 1:]
            feats = [x, x * x]
            if conditioned:
                feats += [c.expand_as(x), c * x]
            h, hn = self.gru(torch.cat(feats, dim=-1), h0)
            ro = self.out(h)
            if readout == "rest":
                rest = self.h_rest[k].unsqueeze(1) if k is not None else self.h_rest[0]
                shaped = (h - rest) @ self.out.weight[:1].T + x * ro[..., 1:]
                if block_hz > 0:
                    shaped = _dc_block(shaped, pole)
                out = self.skip * x + shaped
                return (out * g_out if g_out is not None else out), hn
            first = ro[..., :1] if readout == "additive" else x * x * ro[..., :1]
            return self.skip * x + first + x * ro[..., 1:], hn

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
            if gain_form and init.knob_gain is not None:
                net.knob_gain.copy_(torch.tensor(init.knob_gain))
            if not conditioned:
                net.h_rest[0].copy_(torch.tensor(init.h_rest))
    if readout == "rest":
        net.track_rest(steps=REST_TRACK_STEPS * 16)
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    good = copy.deepcopy(net.state_dict())      # last weights known to be finite
    peak_lr, bad, bad_total, calm, last_bad = cfg.lr, 0, 0, 0, -1
    energy_floor = LOSS_FLOOR * float(np.mean([np.mean(y.astype(np.float64) ** 2) for y in ys]))
    streams = _Streams(xs, ys, cfg, rng)
    row_c = np.asarray(cs, np.float32)
    row_k = np.asarray(knob_index, np.int64)
    h = torch.zeros((1, cfg.batch, cfg.hidden), device=device)
    start_time = time.monotonic()
    step = 0
    for step in range(1, cfg.steps + 1):
        # Cosine decay over whichever runs out first, the steps or the time
        # limit, so a time-limited round still ends at a low learning rate.
        frac = max((step - 1) / cfg.steps, (time.monotonic() - start_time) / max(cfg.time_limit_s, 1e-9))
        lr = peak_lr / 20 + (peak_lr - peak_lr / 20) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        for group in opt.param_groups:
            group["lr"] = lr
        bx, by, bm, fresh = streams.next()
        if fresh.any():
            h = h.clone()
            h[:, torch.from_numpy(fresh).to(device)] = 0.0
        tx, ty = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
        tm = torch.from_numpy(bm).to(device)
        tc = torch.from_numpy(row_c[streams.k].reshape(-1, 1, 1)).to(device)
        tk = torch.from_numpy(row_k[streams.k]).to(device)
        if readout == "rest":
            net.track_rest()
        pred, hn = net(tx, h, tc, tk)
        h = hn.detach()
        e = (pred - ty) * tm
        # A window that is nearly silent in the target would divide by
        # almost nothing: floor the energy at a fraction of the training
        # data's mean, per scored sample.
        loss = (e ** 2).sum() / (((ty * tm) ** 2).sum() + energy_floor * tm.sum() + 1e-12)
        if cfg.pre_emphasis > 0:
            a = cfg.pre_emphasis
            ep = (e[:, 1:] - a * e[:, :-1]) * tm[:, 1:]
            yp = (ty[:, 1:] - a * ty[:, :-1]) * tm[:, 1:]
            loss_pe = (ep ** 2).sum() / ((yp ** 2).sum() + energy_floor * (1 - a) ** 2 * tm[:, 1:].sum() + 1e-12)
            loss = 0.5 * loss + 0.5 * loss_pe
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(norm)):
            # A step that overflowed would turn every weight into NaN: go
            # back to the last finite weights with a fresh optimiser. One
            # bad batch only skips that batch; the rate halves when the next
            # batch fails too (the weights, not the batch, are the trouble).
            bad += 1
            calm = 0
            bad_total += 1
            what = "loss" if not torch.isfinite(loss) else "gradient"
            net.load_state_dict(good)
            h = torch.zeros_like(h)
            streams.restart_all()
            if last_bad == step - 1:
                peak_lr /= 2
            last_bad = step
            opt = torch.optim.Adam(net.parameters(), lr=peak_lr)
            say(f"recurrent step {step}: non-finite {what}; back to the last finite weights, "
                f"peak learning rate {peak_lr:.1e}")
            if bad >= MAX_BAD_STEPS:
                say("recurrent training stopped: it keeps diverging")
                break
            continue
        opt.step()
        calm += 1
        if calm >= LR_RECOVER_STEPS and peak_lr < cfg.lr:
            # A stretch of good steps: let the rate climb back, so a few
            # overflows early on do not leave the rest of training crawling.
            peak_lr = min(cfg.lr, peak_lr * 2)
            calm = 0
            say(f"recurrent step {step}: peak learning rate back to {peak_lr:.1e}")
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
                          d(net.out.weight), d(net.out.bias), d(net.skip), readout=readout,
                          dc_block_hz=block_hz,
                          knob={**knob, "value": float(knob.get("value", knob["low"]))} if conditioned else None,
                          knob_gain=d(net.knob_gain) if gain_form else None)


DC_BLOCK_CHUNK = 256


def _dc_block(u, a: float):
    """y[n] = u[n] - u[n-1] + a y[n-1] along dim 1 of (B, T, 1), from a zero
    state, as a chunked scan: within a chunk y = a^n cumsum(a^-k d[k]),
    whose powers stay small; the carry links the chunks."""
    import torch

    d = torch.cat([u[:, :1], u[:, 1:] - u[:, :-1]], dim=1)
    out, carry = [], None
    for s0 in range(0, d.shape[1], DC_BLOCK_CHUNK):
        dc = d[:, s0:s0 + DC_BLOCK_CHUNK]
        n = torch.arange(dc.shape[1], device=u.device, dtype=u.dtype).view(1, -1, 1)
        y = a ** n * torch.cumsum(dc * a ** (-n), dim=1)
        if carry is not None:
            y = y + carry * a ** (n + 1)
        out.append(y)
        carry = y[:, -1:]
    return torch.cat(out, dim=1)


class _Streams:
    """Training windows for each batch row. A row continues from where its
    last window ended (its state carried over) until it restarts: at random,
    or at the end of its segment. A restarted row's window starts `warm`
    samples early and those are not scored, as the state settles."""

    def __init__(self, xs, ys, cfg, rng):
        self.xs, self.ys, self.cfg, self.rng = xs, ys, cfg, rng
        self.total = cfg.seq + cfg.warm
        usable = [i for i, x in enumerate(xs) if len(x) > self.total]
        if not usable:
            raise ValueError("training segments are shorter than one window")
        self.usable = usable
        lengths = np.array([len(xs[i]) - self.total for i in usable], np.float64)
        self.p = lengths / lengths.sum()
        self.k = np.zeros(cfg.batch, int)
        self.pos = np.zeros(cfg.batch, int)
        self.restart_all()

    def restart_all(self):
        self.live = np.zeros(self.cfg.batch, bool)

    def _place(self):
        k = self.usable[int(self.rng.choice(len(self.usable), p=self.p))]
        tries = 4 if self.rng.random() < self.cfg.loud else 1
        best = None
        for _ in range(tries):
            kk = k if best is None else self.usable[int(self.rng.choice(len(self.usable), p=self.p))]
            s = int(self.rng.integers(0, len(self.xs[kk]) - self.total))
            span = self.ys[kk][s:s + self.total]
            rms = float(np.mean(span.astype(np.float64) ** 2))
            if best is None or rms > best[0]:
                best = (rms, kk, s)
        return best[1], best[2]

    def next(self):
        cfg, n = self.cfg, self.cfg.batch
        bx = np.zeros((n, self.total, 1), np.float32)
        by = np.zeros((n, self.total, 1), np.float32)
        bm = np.zeros((n, self.total, 1), np.float32)
        fresh = np.zeros(n, bool)
        for i in range(n):
            if (not self.live[i] or self.rng.random() < cfg.restart
                    or self.pos[i] + self.total > len(self.xs[self.k[i]])):
                self.k[i], self.pos[i] = self._place()
                self.live[i] = True
                fresh[i] = True
                a, b = self.pos[i], self.pos[i] + self.total
                bm[i, cfg.warm:, 0] = 1.0
            else:
                # A continuing row: its state is already settled, so the
                # whole window is scored.
                a, b = self.pos[i], self.pos[i] + self.total
                bm[i, :, 0] = 1.0
            bx[i, :, 0] = self.xs[self.k[i]][a:b]
            by[i, :, 0] = self.ys[self.k[i]][a:b]
            self.pos[i] = b
        return bx, by, bm, fresh


def _gpu_check(net_cls, device: str) -> None:
    """One forward and backward pass on `device`, so a backend that lacks an
    operation fails here rather than mid-training."""
    import torch

    net = net_cls().to(device)
    x = torch.zeros((1, 8, 1), device=device)
    net(x, None, torch.zeros((1, 1, 1), device=device), torch.zeros(1, dtype=torch.long, device=device))[0].sum().backward()
