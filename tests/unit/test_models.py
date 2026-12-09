import numpy as np
import pytest

from lab.models import FIRModel, RecurrentModel, WHModel, dsp
from lab.models.dsp import knots


def test_wh_streaming_matches_offline_path():
    rng = np.random.default_rng(0)
    r = 1.5
    t = knots(24, r)
    coef = np.tanh(2 * np.linspace(-r, r, 24))
    br = {"a": np.r_[0.8, 0.2], "coef": coef, "r": r, "b": np.r_[1.0, -0.3, 0.1]}
    m = WHModel(48000, [br])
    x = 0.5 * rng.standard_normal(5000)
    streamed = np.concatenate([m.process_block(x[i:i + 300]) for i in range(0, len(x), 300)])
    spec = dsp.OversamplerSpec(48000)
    curve = dsp.CubicCurve(coef, r)
    offline = dsp.fir(dsp.down4(curve(dsp.up4(dsp.fir(x, br["a"]), spec)), spec), br["b"])
    assert np.max(np.abs(streamed - offline)) < 1e-12
    assert t[0] == -r and t[-1] == r


def test_oversampler_latency_is_whole_samples_and_flat():
    spec = dsp.OversamplerSpec(48000)
    imp = np.zeros(4096)
    imp[0] = 1.0
    h = dsp.down4(dsp.up4(imp, spec), spec)
    assert int(np.argmax(np.abs(h))) == spec.latency
    f = np.linspace(20, 20000, 300)
    H = np.array([np.sum(h * np.exp(-2j * np.pi * fi * np.arange(len(h)) / 48000)) for fi in f])
    assert np.max(np.abs(20 * np.log10(np.abs(H)))) < 0.001


def test_fir_model_block_invariant():
    h = np.random.default_rng(1).standard_normal(300)
    m = FIRModel(48000, h)
    x = np.random.default_rng(2).standard_normal(4000)
    a = m.process(x, block=512)
    b = m.process(x, block=77)
    assert np.max(np.abs(a - b)) < 1e-12
    assert np.max(np.abs(a - np.convolve(x, h)[:4000])) < 1e-10


def _rnn(hidden=4, seed=0):
    rng = np.random.default_rng(seed)
    return RecurrentModel(48000, rng.normal(0, .5, (3 * hidden, 2)), rng.normal(0, .5, (3 * hidden, hidden)),
                          rng.normal(0, .1, 3 * hidden), rng.normal(0, .1, 3 * hidden),
                          rng.normal(0, .5, (2, hidden)), rng.normal(0, .1, 2), np.ones(1))


def test_recurrent_numpy_matches_training_framework():
    torch = pytest.importorskip("torch")
    m = _rnn()
    gru = torch.nn.GRU(2, 4, batch_first=True).double()
    with torch.no_grad():
        gru.weight_ih_l0.copy_(torch.tensor(m.w_ih))
        gru.weight_hh_l0.copy_(torch.tensor(m.w_hh))
        gru.bias_ih_l0.copy_(torch.tensor(m.b_ih))
        gru.bias_hh_l0.copy_(torch.tensor(m.b_hh))
    x = np.random.default_rng(3).standard_normal(500) * 0.3
    with torch.no_grad():
        h, _ = gru(torch.tensor(np.stack([x, x * x], axis=1)).view(1, -1, 2))
    ro = h[0].numpy() @ m.w_out.T + m.b_out
    want = m.skip[0] * x + ro[:, 0] + x * ro[:, 1]
    assert np.max(np.abs(m.process(x, block=64) - want)) < 1e-10
