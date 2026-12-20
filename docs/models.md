# Model families and validation

## Families

| Family | Chosen when | Structure |
| --- | --- | --- |
| FIR | profile is linear | one least-squares FIR, length from the measured memory |
| Wiener-Hammerstein | nonlinear, static or short memory | per branch: FIR, cubic spline curve at 16x oversampling, FIR; one or two branches |
| Level-dependent curve | nonlinear with long memory | peak or RMS level detector with attack and release, then a cubic spline surface F(x, level) = x * S(x, level) + D(level); optionally 16x oversampled |
| Lookahead gain | long memory, and gain moves before the step that causes it | peak level over a window, a spline static gain in level, attack and release smoothing of the gain itself, applied to the input delayed by the lookahead |
| Recurrent | long memory (after one curve round, when installed) | GRU cell with a linear readout and a direct gain; trains on a CUDA GPU when there is one, else the CPU; `PLUGPRINT_TORCH_DEVICE` = auto, cpu, cuda or mps (Apple silicon's GPU is slower than its CPU on this model, so only on request) |

The 16x oversampler is four linear-phase half-band stages with at least 120 dB
stop-band and an exact integer latency (71 samples at 48 kHz). The
base-rate stage is designed for 150 dB, which steepens its transition band so
curve harmonics just above 24 kHz fold back into the audio band no more than
they do in a cleanly oversampled target. 16x replaced
the original 4x because 4x folds enough curve harmonics back into the audio
band that clones fail the aliasing rule against cleanly oversampled targets. Fits
run through it; the authentic package may play the fitted parts through
another oversampler chosen to copy the target's aliasing (see below). The
oversampler is fixed in each package and cannot change at playback.

## Fitting

The refinement loop (`lab/fit/refine.py`) grows capacity round by round and
scores each round on the dev split. It stops when dev ESR beats the threshold
by a factor of four and is also below a structure target (1e-5 for
Wiener-Hammerstein, 1e-6 for level-dependent curves, because a model can
meet the loose nonlinear ESR threshold while missing structure), when dev
ESR improves by less than 10% over three rounds, or when the compute budget
runs out. A fallback family is only tried while the best model so far
misses the threshold with margin. When the history difference is within
10 dB of the long-memory line (`memory_borderline`), both kinds are
scheduled: two static rounds before the level-dependent ones for a target
classed long, the level-dependent ones after the static ones otherwise. For level-dependent (long-memory) targets
one lookahead gain round runs first when a lookahead was measured, then
one level-dependent curve round (cheap, and enough for a plain
compressor), then the recurrent family when installed, which may use up to 80%
of the compute budget (one round in the full preset, two in quick), then the
remaining rounds. The rounds before the recurrent one share at most the
other 20% between them, so a slow first curve round on a real plugin cannot
halve the recurrent model's training.

Wiener-Hammerstein starts come from the quietest measured sweep: at -48 dBFS
the target is nearly linear, so a rational fit recovers the poles and zeros
of its filters, and every allocation of them to the pre filter is tried.
Spline knots then move towards the curve's bends (at the end of the fit,
three knots can gather at each of a curve's sharpest bends, so a hard
clipper's knees are exact corners), and post filters are held
to zero DC gain when the tone measurements show a DC blocker after the
curve.
Where training data is sparse, at the ends of the curve's range, the
curve is held hard to a straight line along its input (not along the
coefficient index, which bends wherever knots are unevenly spaced), so it
continues straight past the range instead of bending over.

After each round the loop's state and best model so far are saved under the
data root (`checkpoints/`). A run of the same target and preset that was
stopped part way, by the same committed code version, reuses its capture and
continues after its last finished round; the checkpoint is removed once
validation finishes.

Level-dependent curve fits search the detector's attack and release on a
grid at the base rate, polish the best few, then re-rank and polish them
through the oversampler, where an oversampled target's aliasing no longer
hides the detector. The base-rate surface is kept instead when it fits
better (a target that does not band-limit its output). A second round keeps
the detector and fits a gain that depends on level only, as a compressor's
does; its level knots can gather into a corner at a searched knee position,
so a hard knee fits without ringing either side of it.

The measurement steps a -30 dBFS tone to 0 dBFS and records how many
samples before the step the aligned output already departs from the quiet
tone (`checks.lookahead`). Eight samples or more is reported as the
profile's `lookahead_samples`; one lookahead gain round is then tried first,
a second after the recurrent round, and such a target is never counted as
borderline memory. Shorter leads come from linear-phase filters
ringing ahead of a loud step's harmonics, or a fast compressor's onset. The family runs at the base rate,
as lookahead limiters usually do. Its fit scores each lookahead and peak
window by the exact least-squares static gain, then searches attack and
release: for fixed smoothing times the output is linear in the static
gain's coefficients once it is known which samples are attack and which
release, so each score alternates least squares with recomputing that
pattern. Every score is the model's own playback on the training chunks: a
solve under a frozen pattern can fit that pattern with gains the model never
plays back, so a pass is taken (damped if need be) only when playback
improves, and the static gain is held to 0 to 16 (+24 dB). A slow attack over a long window looks like a fast one over the
right window, so a coarse smoothing grid is tried at several likely
lookaheads before the fine search. On the full training set the static
gain is then solved as a linear gain and held in dB, each with and without
a hard corner at its knee (in dB a limiter's or compressor's knee is a
corner between straight lines, which a cubic with a triple knot represents
exactly); the smoothing times are polished with the best of them, and
lookaheads within two samples are checked again. The clone's latency is
its lookahead, which matches the latency such a target reports.

Each Wiener-Hammerstein round then alternates exact least squares for the
curve and post filter with L-BFGS on the pre filter.

## Packages

A package is `model.json` plus `weights.safetensors`. Loading checks the
manifest schema, the weight file's size and hash, every tensor's name, shape
and dtype, and the sample rate. Nothing is deserialised as code. Packages of
third-party captures cannot be exported without a per-file override. The manifest
declares `latency_samples` (what a host compensates) and
`extra_delay_samples` (plain delay the clone adds so an effect's own delay
survives cloning). For a linear target the fit starts up to 128 samples
before the alignment point when the impulse response has energy there (more
than 1e-9 of the total), as linear-phase and oversampling filters do; a causal
model aligned later cannot reproduce it, and the clone's declared latency
grows by the same amount. The manifest's `max_input_peak` is 2.0 (+6 dBFS) when the target had headroom
for the +6 dBFS measurements and training material, otherwise 1.0.

## Validation and verdicts

`lab/validate` renders the clone through the same measurement protocol as the
target and compares them row by row against `lab/validate/thresholds.py`.
Core rows are test-split ESR, stability, bit-exact reload and
reproducibility. All other rows are secondary.

Stability plays 60 s each of silence, full-scale noise and (when the target
has headroom) +6 dBFS bursts, each followed by 2 s of silence. It fails on
any non-finite sample, an output peak of +24 dBFS or more, or, in the last
second of the silence, DC above 1e-4 of full scale or ringing (RMS with DC
removed) above 1e-4.

The report lists each test segment's ESR and RMS level, and summarises the
segments more than 12 dB below the loudest one (count and worst ESR) so a
pooled ESR dominated by loud material cannot hide quiet-passage errors. The
secondary row `esr_quiet_segments` holds that worst quiet ESR to the same
limit as the pooled one.

## Fidelity grades

A report that passes, with or without limits, names a grade. Each grade
has a test ESR limit, and each aspect row of the exam (magnitude, phase,
harmonics, THD, intermodulation, transfer curve, dynamics) must be inside a
fraction of its own pass limit:

| Grade | Test ESR | Aspect error, share of its pass limit |
| --- | --- | --- |
| reference | 1e-5 (-50 dB) | 25% |
| transparent | 1e-4 (-40 dB) | 50% |
| close | 1e-3 (-30 dB) | 100% |
| functional | 1e-2 (-20 dB) | 200% |

The headline is the worst of the ESR grade and the aspect grades, and the
report lists each one. Two headlines are given side by side:

- **absolute**: the limits above, as written;
- **relative to the target's repeatability**: each ESR limit raised to four
  times the repeatability floor (as an ESR) when that is larger, so no grade
  asks for better than the target matches itself. The report lists the
  grades the floor raised. A bit-identical target has no floor, and its two
  headlines agree.

Transparent and reference are numbers, not proof that nobody can hear a
difference. They are given only when a blind listening record for the model
shows listeners could not tell clone and target apart: at least 3 clips,
at least 16 ABX trials each, and no clip scored better than chance at
p < 0.05 (one-sided binomial). Without one the headline stops at close and
the report names the tier awaiting a listening test. Record a test with

```sh
plugprint listening <model id> --clip "low pluck:16:9" --clip "band mix:16:7" --clip "vocal:16:8"
plugprint exam <capture id> <model id>      # grade again with the record
```

Records live under the data root (`listening/`), not in the repository.
The report also names the deepest precision target the test ESR meets
(-60, -80 or -100 dB); these are targets, not grades.

`plugprint run --grade NAME` (or `fit --grade`) keeps refining past the
pass threshold until the dev ESR meets that grade's ESR limit (relative to
the floor) with the usual margin, or the budget runs out; the pass
thresholds and verdicts do not change.

| Verdict | Rule |
| --- | --- |
| pass | every applicable row passes |
| pass with limits | core rows pass; the failing secondary rows are listed with their range |
| partially modelled | only the test ESR fails among the core rows, and some test segments meet the ESR limit while others do not; the passing and failing level ranges are listed |
| fail | a core row fails while dev ESR is still improving or budget remains |
| budget exhausted | a core row fails and the compute budget ran out |
| inconclusive | a core row fails and every model family tried stopped improving (dev ESR better by under 10% over three rounds, or every round used); a richer family may still succeed |
| unmodellable | the profile rules out snapshot mode: stochastic, time-varying, memory over 2 s (30 s for level-dependent targets), or block-size dependent |

The compute budget is a hard limit, give or take one round. No round starts
with less than a minute left or when the last round of the same family
took longer than what is left (a round of a family not yet run starts with
what is left as its limit), and each round gets at most 80% of what is left:
Wiener-Hammerstein fits stop their starts, knot adaptation, iterations and
corner trials at that limit (keeping the best so far), recurrent fits stop
their iterations (each recurrent round gets an equal part of what is left of
the recurrent share, and its learning rate decays over that time; a step
whose loss or gradient is not finite goes back to the last finite weights
at half the learning rate), a round whose dev ESR is not finite is
discarded, and level-dependent fits stop their detector polishes and
keep the best point so far. The first round always runs, since a run
without a model has nothing to examine, so a run can overrun by at most one
round's overheads. Adaptive probe rounds share what is left equally and are
skipped when a share would be under a minute. The exam report records the
budget, the time used before the exam and any overrun. When a family stalls and the schedule holds
another family, the next family is tried before the run stops.

## Splits and the final exam

A capture's material is split four ways, and each split has one job:

| Split | Job |
|---|---|
| train | fits weights and coefficients |
| dev | picks families, rounds, oversamplers and grade targets |
| diag | steers adaptive experiments and picks between their rounds |
| test | the final exam, sealed until the clone is frozen |

The diagnostic and test splits use generators the training material does
not, with different seeds from each other. A dataset view opened for
fitting can read only train and dev; one opened for diagnostics adds diag;
only the exam (`lab/validate/run.py`) opens the test split, and
`tools/check_boundaries.py` fails if fitting, adaptive or diagnostic code
imports the exam or any other module opens an exam view.

The exam scores the saved package, not a model in memory. Its report
records the test split's fingerprint and generation. When that test split
has already examined another model (the authentic and enhanced packages of
one fit count as one), the grade is marked provisional: development that
went on after the first exam may have been steered by it. An independent
exam needs a new test generation, the same generators with new seeds:

```sh
plugprint exam <capture id> <model id> --new-test --target plugin:NAME --bundle <path>
```

This renders the new test split through the target (with the settings
stored under its label), writes a capture that differs only in its test
split, and examines the model on it.

## Adaptive experiments

`plugprint run TARGET --adaptive` (and `tools/gate.py --adaptive`) gives a
clone that is not a pass on diagnostics up to three rounds of probes aimed
at its misses. Before the first round the target is measured once more on a
diagnostic grid, a sixth of an octave and 3 dB away from the exam's tones
and levels, and the diagnostic split is rendered if the capture lacks one.
Each clone is then judged on that grid and on the diagnostic split, never
on the exam's measurement or the test split. Each failing diagnostic row
keeps the (frequency, level) conditions it failed at, and the dev split's
worst segments name the material the model handles worst. Both map to
probes:

| Miss | Probe |
|---|---|
| transfer curve, harmonics, THD | steady tones in 1 dB steps around the failing levels |
| harmonics, DC | asymmetric tones (a fundamental plus its second harmonic) |
| frequency response below 200 Hz | long low tones at three levels |
| dynamics | loud-to-quiet tone steps |
| intermodulation | two-tone sets at the failing levels |
| aliasing (authentic match or added) | steady tones at the failing frequencies, in 1 dB steps around the failing levels |
| worst dev segments | more of the same family with new seeds |

Probes are rendered through the target with the dataset's warm-up and
alignment and added to the training split only, in a new capture record that
names its parent and lists every probe with its round, reason and the row it
aims at. The dev, diagnostic and test splits are copied unchanged (the run
checks the test split is identical) and the measurements are shared. Probes stay below
full scale unless the target passed the headroom check. The probe
experiment's integrity block reports what the renders did: non-finite
samples, truncation, retried renders, output peak and a repeat null
measured by rendering the first two probes twice. A probe whose render has
non-finite samples or is truncated is listed as dropped and left out of
training. Dataset experiments carry the same measured block (their repeat
null is the capture's repeatability floor, and says so), and a broken
dataset render stops the capture. A run renders at
most 20% of the original dataset's length in probes, shared across the
rounds and between the failing rows, and the first fit gets 80% of the
compute budget. Each probe round continues from the best clone so far
(same family, shape and oversampler) rather than fitting from scratch. The
clone kept is the best one by diagnostic verdict, then diagnostic ESR; only
then is it examined, once, and the exam report lists every round with its
diagnostic results.

`--exclude-family FAMILY` leaves a training family out of the train and dev
splits, for ablations (the test split never changes).

## Gate

`python3 tools/gate.py` runs every benchmark at the full preset and checks
each verdict against `benchmarks/registry.yaml`. It is resumable: finished
benchmarks are kept in a summary under the data root, and a benchmark
stopped part way resumes from its capture and fit checkpoints.

## Aliasing: authentic and enhanced clones

Every fit writes two packages. The default, **authentic**, copies the
target's aliasing: many effects run their nonlinear stages at the base rate
or through a short filter, and the products those fold back into the audio
band are part of their sound. The **enhanced** package plays the same
fitted parts through the clean 16x cascade, so it aliases less than the
target. Each manifest records its `aliasing_mode`; the authentic report
summarises the enhanced one.

After the first Wiener-Hammerstein or level-dependent round (fitted through
the clean cascade), `lab/fit/aliasing.py` plays the fitted parts through
each candidate oversampler (none; half-band cascades at 2x to 16x;
single-stage polyphase Kaiser filters at 2x to 16x with 4 to 56 taps per
phase and 40 to 140 dB stop-band) and measures the folded products of
measurement tones as the target's were measured. The candidate whose
products differ least from the target's (in dB, each floored at -100 dBc)
is chosen, unless it beats the clean cascade by under 0.5 dB. Fold levels
also depend on the fitted parts (a model fitted through the clean cascade
has already taken on the target filter's passband droop), so when a
Wiener-Hammerstein round picks a Kaiser filter, short warm-started fits
through each filter at that factor (taps per phase first, then stop-band)
pick the one that fits the dev split best. When the choice is
not the clean cascade, the round is fitted again through it, and later
rounds of those families use it too. Targets that do not alias above
-100 dBc keep the clean cascade, so their two packages are one. The
lookahead gain family has no oversampler and runs at the base rate, as such
limiters do.

## Aliasing rule

Authentic clones: wherever the target's or the clone's folded products are
above -100 dBc, they must agree within 3 dB (`aliasing_match_db`).

Enhanced clones: added aliasing is judged only where the clone's folded
products are above -100 dBc. Below that floor they are ignored, even when
the target is cleaner, because such products are inaudible under any
realistic material. Above the floor a clone may exceed the target by 0 dB
(linear) or 3 dB (nonlinear).
