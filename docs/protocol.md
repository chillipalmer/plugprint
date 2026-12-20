# Measurement protocol

Every capture runs the same sequence at 48 kHz, 32-bit float, offline, with a
512-sample block (`lab/measure.py`). Changing any condition makes it a
different experiment, recorded as such.

## Conditions

- **Level reference.** 0 dBFS is a sine with peak 1.0. Signals are specified by
  peak level; RMS and crest factor are recorded alongside.
- **Level ladder.** −48 to 0 dBFS in 6 dB steps. +6 dBFS is added when the
  target passes a headroom check (finite output for a +6 dBFS burst).
- **Frequency grid.** 31 third-octave centres from 20 Hz to 20 kHz, each moved
  to the nearest odd FFT bin so sines are coherent and harmonic and folded
  products never share a bin.
- **No resampling around the target.** The target always runs at the session
  rate.

## Sequence

1. **Integrity**: silence and a −18 dBFS pink burst; non-finite, empty or
   truncated output rejects the target.
2. **Latency**: impulse response from a −18 dBFS exponential sweep. Three
   things are kept apart: the latency the target reports, the onset of the
   main peak (first sample within 20 dB of it), and the group delay at every
   grid frequency. Output is aligned for analysis and fitting at the reported
   latency, or at 32 samples before the onset when the target delays more than
   it reports (so pre-ringing stays causal), or at the onset when it reports
   more than it delays. Delay beyond the reported latency belongs to the
   effect: a clone keeps it as plain delay and declares only what the target
   would, plus its own oversampling latency.
3. **Linear profile**: sweeps at −48, −30 and −18 dBFS. Spectral division and
   keeping only the causal part of the response removes harmonic responses.
4. **Nonlinear profile**: stepped sines over grid and ladder, each from a fresh
   instance after 1 s of warm-up: harmonic amplitude and phase to the 9th
   (phase referenced to the input fundamental), DC, folded energy and residual.
5. **Transfer curves**: 50 Hz sine per ladder level, binned into rising and
   falling branches.
6. **Intermodulation**: 60 Hz + 7 kHz at 4:1 and 19 + 20 kHz equal, at −18, −6
   and 0 dBFS; products up to fifth order.
7. **Dynamics and history**: ±12 and ±24 dB level steps of a 1 kHz sine give
   gain trajectories and time constants. A −18 dBFS probe after silence and
   after 0 dBFS reveals history dependence. A −30 dBFS tone stepping to
   0 dBFS shows lookahead: a short FIR fitted to the settled quiet part
   predicts the aligned output, and the lead is how many samples before the
   step the output leaves that prediction by more than about 0.5 dB. The
   history probe lasts 8 s (2.5 s in the quick preset). When the target has
   headroom and the lookahead step finds nothing, it is repeated 6 dB over
   full scale; if that shows a lookahead (a limiter whose ceiling sits at
   0 dBFS), the history probe is repeated the same way.
8. **Repeatability floor**: every signal above is rendered again from fresh
   instances (once in both presets); the worst null between repeats is the floor. Each null is taken
   against the larger of that render's RMS and the loudest render's RMS less
   40 dB, so a faint noise floor seeded afresh per instance (dither, a
   clock-seeded noise source) is not read as randomness on the renders of
   silence and very quiet tones, where it is all there is to compare.
9. **Rate, block and time checks**: repeat sweeps and tones at 96 kHz and at a
   64-sample block, and repeat a noise burst at a 0.37 s offset.
10. **Dataset**: train, dev and test segments, each after 1 s of warm-up.
    Test material comes from different generators and seeds, and the fit
    stage cannot open it. When the target passes the headroom check, every
    other segment of each split is raised to a +6 dBFS peak, so sustained
    loud levels (which the steady tones reach) are in the material too.
    Training material includes stepped steady tones, whose RMS level is
    close to their peak level, as the measurement's tones are.

## Render consistency

Plugin captures end with a consistency check (`lab/consistency.py`). A fixed
6 s signal (log sweep at −12 dBFS, noise bursts at −30, −18 and −6 dBFS, and a
220 Hz tone stepping between −24 and −6 dBFS) is rendered from fresh
instances: offline at the capture's block size twice (reference and repeat),
offline at 64 and 4096 samples, and in real-time process mode. Each variant
is nulled against the reference, after removing any difference in reported
latency. A null above the limit (−100 dB, or 6 dB above the repeat null if
that is higher) marks the target as block- or mode-dependent. The rows are
kept in the capture and shown in each report; they describe the target and
do not change a verdict, since the clone is always fitted to offline renders.

## Behaviour taxonomy

`lab/taxonomy/profile.py` turns the measurement into a profile. Every
tolerance is listed in `TOLERANCES` and is never tighter than the
repeatability floor allows.

| Property | Decision |
| --- | --- |
| deterministic | repeat null deeper than −60 dB |
| time-invariant | offset null deeper than −100 dB (or floor + 6 dB) |
| linear | sweeps agree across levels (0.01 dB, 0.1°), no harmonic above −100 dBc, fundamental gain constant across the ladder (0.01 dB) |
| memory: long | history difference above −40 dB after a 100 ms guard |
| memory: static | small-signal response flat (0.05 dB, 0.5°) and no transfer-curve hysteresis |
| memory: short | otherwise |
| rate-dependent | 96 kHz response differs by more than 0.05 dB, or harmonics by more than 0.1 dB |
| block-size dependent | 64-sample block null above −120 dB (or floor + 6 dB) |
| memory borderline | nonlinear, no lookahead, history difference within 10 dB of −40 dB (`memory_borderline`): static and level-dependent families are both tried |
| lookahead | output departs from the quiet tone 8 or more samples before a loud step (`lookahead_samples`) |
