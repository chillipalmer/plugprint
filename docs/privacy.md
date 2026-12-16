# Privacy safeguards

Privacy is enforced by automated checks at commit, push, CI and release time.

| Rule | Check |
| --- | --- |
| Commits use the project identity only | `tools/setup_repo.sh` sets it per clone; the pre-push hook and CI reject any other author or committer |
| No personal identifiers in files or messages | `tools/privacy_scan.py` with a denylist kept outside the repository |
| No names of other software or companies in public text | Second denylist, same scanner; `NOTICE` is exempt, and so are C++ and CMake files under `host/`, which must use the plugin SDK's own names (only the name rule is lifted there) |
| No absolute local paths | Scanner pattern check; record writers store paths relative to the data root |
| No credit trailers in commit messages | `commit-msg` hook and CI |
| No captures, datasets, weights or plugin binaries | Extension guard outside `tests/fixtures/`, 1 MB file limit, 1 MB fixture budget |
| No hidden metadata in binary files | PNG, JPEG, PDF and WAV metadata checks |
| No secrets | Credential pattern check |

## Denylists

Both denylists live outside the repository, one entry per line:

- `$PLUGPRINT_DATA/privacy/identifiers.txt` for personal identifiers
- `$PLUGPRINT_DATA/privacy/names.txt` for names of other software and companies

CI reads the same lists from the repository secrets `PLUGPRINT_DENY_IDENTIFIERS`
and `PLUGPRINT_DENY_NAMES` and runs the scanner with `--require-denylists`, so
CI fails closed: without both lists the privacy job fails. Locally, without
them, the scanner warns and the identifier and name rules are inactive.

## Real plugins

Real plugins are known in the repository, records and reports only by
anonymous catalogue labels such as `P007-b` (plugin P007, setting b; setting
a is always the plugin's defaults). The private catalogue that maps a label
to its bundle, effect class and settings is `$PLUGPRINT_DATA/private/catalogue.json`.

```sh
plugprint catalogue add <bundle> --category "tape"         # prints the new id
plugprint catalogue setting P007-b --set "Drive=6 dB" --note "warm"
plugprint run plugin:P007-b                                 # no --bundle needed
plugprint catalogue check
```

`catalogue add` puts the effect class name, vendor and bundle name on the
local name denylist (`--name` adds others). Add the same names to the
`PLUGPRINT_DENY_NAMES` secret so CI refuses them too. `catalogue check`
confirms every name is on the denylist and that no file in the data root,
outside `private/` and `privacy/`, mentions a catalogued name or bundle path.

## Release gate

Before the repository or any release is made public, run

```sh
python3 tools/privacy_scan.py --history --require-denylists
```

Any finding blocks publication until the history is rewritten on a fresh
repository.
