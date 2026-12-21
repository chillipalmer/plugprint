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


def _rnn(hidden=4, seed=0, readout="rest"):
    rng = np.random.default_rng(seed)
    return RecurrentModel(48000, rng.normal(0, .5, (3 * hidden, 2)), rng.normal(0, .5, (3 * hidden, hidden)),
                          rng.normal(0, .1, 3 * hidden), rng.normal(0, .1, 3 * hidden),
                          rng.normal(0, .5, (2, hidden)), rng.normal(0, .1, 2), np.ones(1), readout=readout)


@pytest.mark.parametrize("readout", ["rest", "even", "additive"])
def test_recurrent_numpy_matches_training_framework(readout):
    torch = pytest.importorskip("torch")
    m = _rnn(readout=readout)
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
    if readout == "rest":
        want = m.skip[0] * x + (h[0].numpy() - m.h_rest) @ m.w_out[0] + x * ro[:, 1]
    else:
        first = ro[:, 0] if readout == "additive" else x * x * ro[:, 0]
        want = m.skip[0] * x + first + x * ro[:, 1]
    assert np.max(np.abs(m.process(x, block=64) - want)) < 1e-10


@pytest.mark.parametrize("n", [1000, 1001])
def test_resampler_adjoints_and_fir_equivalence(n):
    from lab.models import dsp as d
    rng = np.random.default_rng(n)
    spec = d.OversamplerSpec(48000, 16)
    for h in spec.stages:
        v = rng.standard_normal(n)
        np.testing.assert_allclose(d.down2(v, h), d.fir(v, h)[::2], atol=1e-12)
        g = rng.standard_normal((n + 1) // 2)
        assert abs(g @ d.down2(v, h) - d.down2_adjoint(g, h, n) @ v) < 1e-9
        x = rng.standard_normal(n // 2)
        z = np.zeros(2 * len(x)); z[::2] = 2 * x
        np.testing.assert_allclose(d.up2(x, h), d.fir(z, h), atol=1e-12)
        gu = rng.standard_normal(2 * len(x))
        assert abs(gu @ d.up2(x, h) - d.up2_adjoint(gu, h) @ x) < 1e-9


@pytest.mark.parametrize("factor", [2, 4, 8, 16])
def test_oversampler_round_trip_delay_matches_latency(factor):
    from lab.models import dsp as d
    spec = d.OversamplerSpec(48000, factor)
    x = np.zeros(4000)
    x[100] = 1.0
    y = d.down(d.up(x, spec), spec)
    assert int(np.argmax(np.abs(y))) - 100 == spec.latency
    # Symmetric about the peak: the delay is exact, not rounded.
    p = 100 + spec.latency
    np.testing.assert_allclose(y[p - 20:p], y[p + 20:p:-1], atol=1e-12)


def test_adapted_knots_gather_at_a_kink():
    from lab.models import dsp as d
    r = 1.0
    u = np.linspace(-r, r, 4001)
    target = np.clip(2 * u, -0.7, 0.7)
    unit = None
    for _ in range(3):
        B = d.basis(u, 40, r, unit).toarray()
        coef = np.linalg.lstsq(B, target, rcond=None)[0]
        curve = d.CubicCurve(coef, r, unit)
        err = np.max(np.abs(curve(u) - target)[np.abs(u) < 0.25])
        unit = d.adapt_unit_knots(curve)
        d.check_unit_knots(unit, 40)
    first = np.max(np.abs(d.CubicCurve(np.linalg.lstsq(d.basis(u, 40, r).toarray(), target, rcond=None)[0], r)(u)
                          - target)[np.abs(u) < 0.25])
    assert err < first / 10
    assert np.sum(np.abs(np.abs(unit * r) - 0.35) < 0.05) >= 8


def test_corner_knots_fit_a_hard_clip():
    """Knots gathered at the clip points fit a hard clip almost exactly."""
    from lab.models import dsp
    r, n = 2.0, 32
    u = np.linspace(-r, r, 20001)
    y = np.clip(2 * u, -0.7, 0.7)
    def fit(unit):
        B = dsp.basis(u, n, r, unit).toarray()
        c = np.linalg.lstsq(B, y, rcond=None)[0]
        return c, float(np.mean((B @ c - y) ** 2) / np.mean(y ** 2))
    c, err = fit(None)
    curve = dsp.CubicCurve(c, r)
    corners = dsp.find_corners(curve)
    assert np.allclose(np.abs(corners), 0.35 / r, atol=0.02)
    unit = dsp.corner_unit_knots(dsp.warped_unit_knots(n), [-0.35 / r, 0.35 / r])
    dsp.check_unit_knots(unit, n)
    assert fit(unit)[1] < 1e-3 * err


def test_recurrent_rest_readout_settles_to_silence():
    """After a loud passage the state returns to its rest point in silence,
    and so does the output, although the additive term is free to ring."""
    from lab.models.recurrent import rest_state
    m = _rnn()
    assert rest_state(m.w_hh, m.b_ih, m.b_hh)[1]
    m.process(np.zeros(500), block=512)
    loud = np.random.default_rng(5).standard_normal(4000)
    m.process(loud, block=512)
    tail = m.process(np.zeros(4000), block=512)
    assert np.any(tail[:10] != 0.0)
    assert np.max(np.abs(tail[-500:])) < 1e-9


def test_recurrent_rest_readout_is_the_default_for_training():
    from lab.fit.recurrent import RNNConfig
    assert RNNConfig().readout == "rest"
    assert _rnn().config()["readout"] == "rest"


def test_recurrent_even_readout_is_silent_in_silence():
    """The even readout cannot put out anything without input, whatever the
    state: no drift or hum after a loud passage."""
    m = _rnn(readout="even")
    loud = np.random.default_rng(5).standard_normal(4000)
    m.process(loud, block=512)
    assert np.all(m.process(np.zeros(2000), block=512) == 0.0)


def test_old_recurrent_packages_keep_the_additive_readout():
    m = _rnn()
    cfg = {k: v for k, v in m.config().items() if k != "readout"}
    old = RecurrentModel.from_parts(48000, cfg, m.tensors())
    assert old.readout == "additive"


def test_dc_block_scan_matches_the_filter():
    torch = pytest.importorskip("torch")
    from scipy.signal import lfilter

    from lab.fit.recurrent import _dc_block
    from lab.models.recurrent import dc_pole
    u = np.random.default_rng(7).standard_normal((2, 1000, 1)) + 0.3
    a = dc_pole(5.0, 8000)
    got = _dc_block(torch.tensor(u), a).numpy()
    want = lfilter([1.0, -1.0], [1.0, -a], u, axis=1)
    assert np.max(np.abs(got - want)) < 1e-9


@pytest.mark.parametrize("term", ["additive", "gain"])
def test_dc_block_keeps_the_readout_free_of_dc(term):
    """Under a steady loud tone the state sits away from rest and the gain
    follows the waveform; without the blocker either term gives an offset."""
    def additive_only(hz):
        m = _rnn(seed=2)
        row = 1 if term == "additive" else 0
        m.w_out[row] = 0.0
        m.b_out[row] = 0.0
        m.skip[0] = 0.0
        m.dc_block_hz = hz
        return m
    fs = 48000
    x = 0.9 * np.sin(2 * np.pi * 100.0 * np.arange(3 * fs) / fs)
    open_ = additive_only(0.0).process(x, block=4096)[-fs:]
    blocked = additive_only(5.0).process(x, block=4096)[-fs:]
    assert abs(open_.mean()) > 1e-2
    assert abs(blocked.mean()) < 1e-3 * abs(open_.mean()) + 1e-6
    # The block size does not change the output.
    np.testing.assert_allclose(additive_only(5.0).process(x[:20000], block=4096),
                               additive_only(5.0).process(x[:20000], block=333), atol=1e-12)
