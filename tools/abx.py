"""Build a blind ABX listening test from pairs of renders.

Each pair is the same input rendered through a target and through its clone
(see `plugprint render`). For every pair the clone render is aligned to the
target render and level-matched to it, both are trimmed and faded the same
way, and the two are stored losslessly inside one self-contained HTML page
that runs the test offline in a browser.

The page never says which file came from which source: the two files of a
pair are given to A and B at random when the page is built. That key is
written next to the page in key.json, which the page does not read.

    python3 tools/abx.py pairs.json out_dir [--trials 10] [--seed N]

pairs.json is a list of objects:
    {"name": "Short title", "note": "what to listen for",
     "target": "path.wav", "clone": "path.wav"}
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PAGE = Path(__file__).with_name("abx_page.html")
MAX_LAG = 2048          # samples searched either side when aligning
FADE_S = 0.02


def align(ref: np.ndarray, y: np.ndarray, max_lag: int = MAX_LAG) -> tuple[np.ndarray, int]:
    """y shifted by the integer lag that best matches ref, and that lag."""
    n = 1 << int(math.ceil(math.log2(len(ref) + len(y))))
    xc = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(y, n)), n)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([xc[:max_lag + 1], xc[-max_lag:]])
    lag = int(lags[int(np.argmax(vals))])
    out = np.zeros_like(y)
    if lag >= 0:
        out[lag:] = y[:len(y) - lag]
    else:
        out[:lag] = y[-lag:]
    return out, lag


def rms_db(x: np.ndarray) -> float:
    return 10 * math.log10(max(float(np.mean(np.square(x, dtype=np.float64))), 1e-30))


def prepare(target: np.ndarray, clone: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    n = min(len(target), len(clone))
    t = target[:n].astype(np.float64)
    c, lag = align(t, clone[:n].astype(np.float64))
    level_diff = rms_db(c) - rms_db(t)
    c *= 10 ** (-level_diff / 20)
    # trim the edges the shift left uneven, then fade both the same way
    cut = abs(lag)
    t, c = (t[:n - cut], c[:n - cut]) if lag >= 0 else (t[cut:], c[cut:])
    nf = int(FADE_S * 48000)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, nf))
    for s in (t, c):
        s[:nf] *= ramp
        s[-nf:] *= ramp[::-1]
    # same gain on both, so the louder of the pair peaks no higher than -1 dBFS
    peak = max(float(np.max(np.abs(t))), float(np.max(np.abs(c))))
    headroom = min(1.0, 10 ** (-1 / 20) / peak) if peak > 0 else 1.0
    t, c = t * headroom, c * headroom
    diff = c - t
    info = {"lag_samples": lag, "level_diff_db": round(level_diff, 3),
            "null_db": round(rms_db(diff) - rms_db(t), 2),
            "rms_dbfs": round(rms_db(t), 2), "playback_gain_db": round(20 * math.log10(headroom), 2),
            "peak_dbfs": round(20 * math.log10(max(float(np.max(np.abs(t))), 1e-12)), 2)}
    return t, c, info


def flac_b64(x: np.ndarray, sr: int, rng: np.random.Generator) -> str:
    lsb = 2.0 ** -23
    x = x + (rng.random(len(x)) - rng.random(len(x))) * lsb      # TPDF dither at 24 bit
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1 - lsb), sr, subtype="PCM_24", format="FLAC")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs")
    ap.add_argument("out")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--title", default="Blind ABX test")
    args = ap.parse_args(argv)

    base = Path(args.pairs).parent
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = np.random.default_rng(seed)
    clips, key = [], []
    for i, p in enumerate(pairs):
        t, sr = sf.read(base / p["target"], dtype="float64", always_2d=False)
        c, sr2 = sf.read(base / p["clone"], dtype="float64", always_2d=False)
        if sr != sr2:
            raise SystemExit(f"{p['name']}: sample rates differ")
        t, c, info = prepare(t, c)
        flip = bool(rng.integers(2))
        a, b = (c, t) if flip else (t, c)
        clips.append({"id": f"c{i + 1:02d}", "name": p["name"], "note": p.get("note", ""),
                      "seconds": round(len(t) / sr, 2), "a": flac_b64(a, sr, rng), "b": flac_b64(b, sr, rng)})
        key.append({"id": f"c{i + 1:02d}", "name": p["name"], "A": "clone" if flip else "target",
                    "B": "target" if flip else "clone", **info})
        print(f"{p['name']:28} lag {info['lag_samples']:+d}  level {info['level_diff_db']:+.2f} dB  "
              f"null {info['null_db']:.1f} dB  rms {info['rms_dbfs']:.1f} dBFS  peak {info['peak_dbfs']:.1f} dBFS",
              file=sys.stderr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {"title": args.title, "trials": args.trials, "clips": clips}
    html = PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data))
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "key.json").write_text(json.dumps({"seed": seed, "clips": key}, indent=2) + "\n", encoding="utf-8")
    print(out / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
