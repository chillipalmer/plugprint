# Plugprint

A measurement and modelling lab for audio effects. Plugprint renders test
signals through a mono effect at one fixed setting, measures how it behaves,
fits a model, and validates that model against fixed numeric thresholds on
held-out material. Every model ships with a report that states what was tested,
where the model falls short, and a verdict, which can be "unmodellable".

The current milestone (M1a) is a Python lab proven against original benchmark
processors whose behaviour is known exactly. Native plugin hosting comes next.

## Setup

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
sh tools/setup_repo.sh      # repository-local identity and privacy hooks
pytest                      # fast suite
pytest -m slow              # long fits
```

Runtime data (captures, datasets, models, reports) is written under the data
root, set by `PLUGPRINT_DATA` (default: `.plugprint` in the home directory).
Nothing is written inside the repository at runtime.

## Usage

```sh
plugprint run B06 --preset quick     # measure, fit and validate one benchmark
plugprint measure B04                # capture only; prints the capture id and profile
plugprint fit <capture-id>           # fit and package a model
plugprint validate <capture-id> <model-id>
plugprint report <report-id>
plugprint export <model-id> <directory>
```

Each run ends in one of four verdicts: pass, pass with limits, fail
(modellable, not yet achieved) or unmodellable, with the failing property
and the evidence.

## Layout

- `schema/` JSON Schema for every record type
- `lab/` the measure, fit and validate loop
- `benchmarks/` original reference processors, reached only through the render interface
- `tests/` unit and regression suites
- `tools/` privacy scanner and git hooks
- `docs/` measurement protocol and design notes

## Privacy

See `docs/privacy.md`. Commits, files and history are scanned automatically.
