# Plugin host

Real plugins are reached through a small native worker, `plugprint-host`,
built from `host/`. The lab starts one worker process per plugin instance and
drives it through `lab/render/plugin_backend.py`, which implements the same
render interface as the benchmark backend. Measurement, fitting and
validation do not know which backend they use.

## Build

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release
cmake --build host/build -j
```

On macOS the Command Line Tools are enough (`xcode-select --install`), plus
CMake and Python 3.11 or newer. The full Xcode app is not needed.

The plugin SDK is fetched at configure time (pinned release) unless
`-DVST3_SDK_DIR=<checkout>` names a local copy. Nothing is installed outside
the build tree. The build also makes the self-test plugin and writes its
location to `host/build/selftest_bundle.txt`. Set `PLUGPRINT_HOST` to use a
worker binary elsewhere.

## Isolation

- A plugin crash ends only its worker. The render is repeated once from a
  fresh worker (the count is kept in each experiment record as
  `retried_renders`); a second crash raises `RenderCrash`.
- Every request has a deadline (30 s by default); a hung plugin is killed and
  reported as timed out.
- The plugin's own console output goes to the worker's stderr, never into the
  protocol stream.
- Output is checked for length (a longer block is an error) and finiteness
  (non-finite samples are counted and zeroed, and the render is not `ok`).

## What the worker does

- Loads one bundle and lists its effect classes (name, vendor, version,
  categories, class id).
- Opens one class at a sample rate, offline (or in real-time process mode
  when asked, for the consistency check), 32-bit, with the main input and
  output buses set to mono, or to stereo when the plugin refuses mono; extra
  buses (sidechains) are switched off. A mono signal feeds both stereo inputs,
  the left output is returned, and the largest left/right difference is
  reported.
- Supplies a transport (120 BPM, 4/4, playing, sample position advancing).
- Reports the latency the plugin declares.
- Lists parameters, sets them by normalised value (applied immediately with
  a zero-length process call), and saves and restores component and
  controller state.

## Command line

```sh
plugprint plugin effects <bundle>                 # effect classes in a bundle
plugprint plugin params <bundle> --class 0        # parameter ids, titles and displayed values
plugprint measure plugin:<label> --bundle <bundle> --class 0 \
    --set "<parameter title>=<text as displayed>" --set-value "<id or title>=<0..1>"
```

`<label>` is your own name for the target at those settings (letters, digits,
`.`, `_`, `-`). The class, parameter ids and normalised values are kept in
`targets/<label>.json` in the data root; the bundle path is not. Measuring the
same label with other settings is refused. `--set` asks the plugin to turn
displayed text into a value, so the text must be one the plugin accepts; the
command prints each setting as the plugin then displays it. `run` takes the
same options.

## Moving a capture

A capture is made where the plugin is installed and can be fitted anywhere:

```sh
plugprint pack <capture id> <file or directory>   # on the machine with the plugin
plugprint unpack <file>                           # on the machine that fits
plugprint fit <capture id>
plugprint exam <capture id> <model id>
```

The archive holds the capture record, its experiment records, every audio and
array blob they name, and the target's settings file. `unpack` accepts only
those kinds of file and checks every blob against its hash. Validation uses
the stored target measurements, so it does not need the plugin. Archives are
personal captures: keep them out of the repository.

## Self-test plugin

`host/selftest/` builds a plugin with three effects: B04 and B06 reproduced
in C++ (B06 uses the benchmark's own oversampling filter, generated into
`b06_fir.h` by `tools/gen_selftest_fir.py`), and a fault effect whose
parameter makes it crash, hang or output NaN. `tests/host/` checks that the
hosted B04 and B06 match the Python benchmark backend within 1e-6 at block
sizes 32, 512 and 4096, that state and parameters round-trip, that a stereo
bus gives the same output as mono, that faults are reported, and that the
whole capture, fit and validation pipeline passes through the host.

## Privacy

Bundle paths are passed by the caller and never written to records. A
plugin target is identified only by its `TargetRef`.
