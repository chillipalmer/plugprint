# M4 sweep summary

Eight third-party plugins, each at its defaults (a) and one characterful
setting (b), run end to end with `tools/sweep.py` (full preset, 1 h fit
budget, sealed exam) at code 7d9ab50. Plugins are named only by anonymous
catalogue labels; the catalogue stays private. Five further plugins were not
run because they hang while loading in the host.

Runs: 16. Unmodellable 6, inconclusive 3, pass 2, fail 2, partially modelled 2, pass with limits 1.

| label | category | verdict | grade | relative | test ESR | min | tags |
|---|---|---|---|---|---|---|---|
| P001-a | clean eq | pass | close | close | 8.7e-12 | 1 | none (defaults pass audio through unchanged) |
| P001-b | clean eq | pass | close | close | 9.2e-12 | 1 | none |
| P002-a | saturation | pass with limits | none | none | 0.0044 | 34 | linear response, harmonics, imd, transfer curve, aliasing |
| P002-b | saturation | inconclusive | none | none | 0.2 | 27 | overall error, linear response, harmonics, dc offset, imd, transfer curve, aliasing, dynamics, stability |
| P003-a | analogue eq | fail | none | none | 0.0024 | 44 | linear response, harmonics, imd, transfer curve, aliasing, stability |
| P003-b | analogue eq | fail | none | none | 0.0056 | 46 | linear response, harmonics, dc offset, imd, transfer curve, aliasing, stability |
| P004-a | tape | unmodellable | none | none |  | 22 | noise (wow and flutter on) |
| P004-b | tape | partially modelled | none | none | 0.01 | 59 | overall error, linear response, harmonics, imd, transfer curve, aliasing |
| P005-a | optical compressor | unmodellable | none | none |  | 22 | long memory |
| P005-b | optical compressor | unmodellable | none | none |  | 21 | long memory |
| P006-a | fet compressor | unmodellable | none | none |  | 21 | long memory |
| P006-b | fet compressor | unmodellable | none | none |  | 21 | long memory |
| P007-a | vari-mu compressor | unmodellable | none | none |  | 21 | long memory |
| P007-b | vari-mu compressor | inconclusive | none | none | 0.084 | 49 | overall error, linear response, harmonics, dc offset, imd, transfer curve, aliasing, dynamics |
| P008-a | limiter | inconclusive | none | none | 0.039 | 56 | overall error, linear response, harmonics, dc offset, imd, transfer curve, aliasing |
| P008-b | limiter | partially modelled | none | none | 0.042 | 33 | overall error, harmonics, imd, transfer curve, aliasing, dynamics |

## Failure tags

| tag | runs |
|---|---|
| harmonics | 8 |
| imd | 8 |
| transfer curve | 8 |
| aliasing | 8 |
| linear response | 7 |
| overall error | 5 |
| long memory | 5 |
| dc offset | 4 |
| dynamics | 3 |
| stability | 3 |
| noise | 1 |

## Findings

Lab limits (not limits of the targets):

- **Memory gate.** Five compressor runs stopped before any fit because
  recovery after a loud passage lasted more than 2 s (four reached the 2.5 s
  probe length, so the true figure is longer). The level-dependent families
  have no such limit; the gate is meant for fixed-filter models.
- **Recurrent family never ran.** It needs the optional `neural` extra, which
  was not installed on the sweep machine, so every dynamic run stopped after
  the level-dependent rounds.
- **Limiter at defaults read as static.** The lookahead and history probes
  peak at about 0 dBFS, which barely reaches a 0 dB ceiling, so the profile
  showed no lookahead and no release and only static families were tried.
- **Harmonic error is unbounded.** Where the clone lacks a harmonic the
  target has, the row reports the gap in dB (up to 128 dB), and a harmonic
  the clone adds where the target has none is only seen through THD.

Model gaps:

- **Wrong harmonic symmetry.** On P002-a the target has no even harmonics
  (below -108 dBc) and the clone adds H2 at -55 to -74 dBc.
- **Level-independent odd harmonics.** On P004-b the target keeps H3 near
  -63 dBc and H5 near -80 dBc even at -48 dBFS, as hysteresis does; the clone's
  polynomial curve lets them fall away.
- **Gain recovery.** The one compressor run that reached a fit (P007-b,
  memory 1.3 s) stalled at dev ESR 0.09 with the level-dependent family.
