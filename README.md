# Plugprint

A measurement and modelling lab for audio effects. Plugprint renders test
signals through a mono effect at one fixed setting, measures how it behaves,
fits a model, and validates that model against fixed numeric thresholds on
held-out material. Every model ships with a report that states what was tested,
where the model falls short, and a verdict, which can be "unmodellable".

The Python lab is proven against original benchmark processors whose
behaviour is known exactly (M1a). Real plugins are reached through an
isolated native host (M1b, see docs/host.md).

## Setup

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
sh tools/setup_repo.sh      # repository-local identity and privacy hooks
pytest                      # fast suite
pytest -m slow              # long fits: run locally before a milestone closes (not in CI)
```

Runtime data (captures, datasets, models, reports) is written under the data
root, set by `PLUGPRINT_DATA` (default: `.plugprint` in the home directory).
Nothing is written inside the repository at runtime.

## Usage

```sh
plugprint run B06 --preset quick     # measure, fit and examine one benchmark
plugprint measure B04                # capture only; prints the capture id and profile
plugprint fit <capture-id>           # fit and package a model
plugprint exam <capture-id> <model-id>   # the final exam on the sealed test split
plugprint report <report-id>
plugprint export <model-id> <directory>
plugprint render plugin:<label> in.wav out.wav --bundle <path>   # a file through a target
plugprint render model:<model-id> in.wav out.wav                 # the same file through a clone
plugprint catalogue add <bundle> --category "clean eq"           # a real plugin under an anonymous id
```

Real plugins are named by anonymous catalogue labels such as `plugin:P001-b`;
see docs/privacy.md. To clone many of them, list labels one per line in a
plan file and run `python3 tools/sweep.py plan.txt --budget 3600`: each label
gets its own end-to-end run, the sweep resumes where it stopped, and a plugin
that crashes or hangs is recorded and skipped. `plugprint sweep-report` then
writes an anonymous summary (`sweep/summary.md` in the data root: verdicts,
grades and failure tags) and a private report with the plugins' names.

A settings grid captures one knob at several values, for clones that take the
knob as an input. `plugprint catalogue grid P002 drive --values 0 20 40 60 80
100 --held-out 40 80 --set "Drive={v}" --base b` stores it; the points are
labels such as `plugin:P002-drive40`. `plugprint grid P002 drive --capture`
captures every setting from the same signals. Held-out settings are the sealed
test: fitting never opens them, and the exam sees only test splits.
`plugprint grid P002 drive --fit --budget 3600` fits one recurrent model on
the fit settings with the knob value as an input, picked on their dev splits;
`plugprint grid P002 drive --exam <model>` examines it on every setting's test
split, held-out ones included, playing it at each setting's knob value.

To check a clone by ear, render the same clips through the target and the
clone, list the pairs in a JSON file and run `python3 tools/abx.py pairs.json
<directory>`. It aligns and level-matches each pair and writes a single
offline page that runs a blind ABX test (see the script for the format).

Each run ends in a verdict: pass, pass with limits, partially modelled, fail
(still improving), budget exhausted, inconclusive (the model families tried
stopped improving) or unmodellable (the behaviour rules out a fixed-setting
model), with the reasons and the evidence. See docs/models.md.

## Current limits

These are limits of the lab as built today, not claims that the behaviour
cannot be modelled:

- one mono input and output; independent stereo channels and sidechain
  inputs are switched off
- one fixed setting per clone; knob-conditioned clones are a later milestone
- clones are fitted to renders in the host's offline mode at the capture's
  sample rate and block size; for plugins, each capture also records whether
  real-time mode and other block sizes sound different, but other sample
  rates are not yet compared
- behaviour that changes between identical renders (noise, drift,
  modulation) is reported as unmodellable in snapshot mode rather than
  modelled, and so is memory longer than 2 s, except for level-dependent
  targets such as compressors, whose models carry their own state (up to 30 s)
- grades are numeric; transparent and reference also need a blind listening
  record (docs/models.md)

These are different from the verdicts a run reaches: a clone that fails
does so for the families and budget tried, and the report says which.

## Layout

- `schema/` JSON Schema for every record type
- `lab/` the measure, fit and validate loop
- `benchmarks/` original reference processors, reached only through the render interface
- `tests/` unit and regression suites
- `tools/` privacy scanner and git hooks
- `docs/` measurement protocol and design notes

## Privacy

See `docs/privacy.md`. Commits, files and history are scanned automatically.
