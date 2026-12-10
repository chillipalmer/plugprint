#!/usr/bin/env python3
"""Privacy and hygiene scanner.

Runs at commit (staged changes), at push (the pushed commit range), in CI, and
before any release (the whole history). Every rule fails loudly; nothing here
relies on anyone remembering the rules.

Modes:
  --staged              scan the staged version of every staged file
  --tree                scan every tracked file at HEAD
  --range REVS          scan files, messages and identities of commits in a range
  --history             scan every commit, message and blob (release gate)
  --commit-msg FILE     scan a commit message before the commit is created

Denylists are never stored in the repository, because a list of identifiers
would itself leak them. They are read from:
  $PLUGPRINT_DATA/privacy/identifiers.txt   (personal identifiers)
  $PLUGPRINT_DATA/privacy/names.txt         (other software and company names)
and, for CI, from the environment variables PLUGPRINT_DENY_IDENTIFIERS and
PLUGPRINT_DENY_NAMES (one entry per line). Lines starting with # are ignored.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

APPROVED_IDENTITY = ("plugprint-dev", "plugprint-dev@users.invalid")
# GitHub rewrites the committer to its own web-flow identity when a pull request
# is rebase-merged. It identifies nobody, so it is allowed as committer only.
WEB_FLOW_COMMITTER = ("GitHub", "noreply@github.com")

MAX_FILE_BYTES = 1_000_000
FIXTURES_DIR = "tests/fixtures/"
MAX_FIXTURES_BYTES = 1_000_000

# Extensions for audio, datasets, model weights, plugin binaries and presets.
GUARDED_EXTENSIONS = {
    ".wav", ".flac", ".aif", ".aiff", ".mp3", ".ogg",
    ".npz", ".npy", ".safetensors", ".pt", ".pth", ".onnx", ".pkl", ".pickle",
    ".vst3", ".component", ".dll", ".dylib", ".so", ".exe",
    ".fxp", ".fxb", ".vstpreset",
}

# Files where legally required third-party notices live; exempt from the
# name rule, never from the identifier rule.
NAME_RULE_EXEMPT = {"NOTICE"}
# Native host sources must spell the plugin SDK's own namespaces, headers and
# download location (owner decision, 2026-12-10). Only the name rule is lifted
# there; identifiers, paths and secrets are still checked.
NAME_RULE_EXEMPT_DIRS = ("host/",)
NAME_RULE_EXEMPT_SUFFIXES = {".cpp", ".h", ".mm", ".txt", ".cmake"}

ABSOLUTE_PATH_PATTERNS = [
    re.compile(r"(?<![\w.~])/(?:home|Users)/[A-Za-z0-9._-]+"),
    re.compile(r"\b[A-Za-z]:\\+(?:Users|Documents and Settings)\\+", re.I),
    re.compile(r"(?<![\w.~])/(?:mnt|media|Volumes)/[A-Za-z0-9._-]+/"),
]

SECRET_PATTERNS = [
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{32,}\b"),
]

# Commit trailers that credit a co-author or a generating tool.
TRAILER_PATTERN = re.compile(
    r"^\s*(co-authored-by|generated-by|assisted-by|session)\s*:", re.I | re.M
)


@dataclass
class Finding:
    where: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.where}: [{self.rule}] {self.detail}"


# ---------------------------------------------------------------- denylists


def _data_root() -> Path:
    env = os.environ.get("PLUGPRINT_DATA")
    return Path(env).expanduser() if env else Path.home() / ".plugprint"


def _parse_list(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def load_denylist(kind: str) -> list[str]:
    file_name = {"identifiers": "identifiers.txt", "names": "names.txt"}[kind]
    env_name = {"identifiers": "PLUGPRINT_DENY_IDENTIFIERS", "names": "PLUGPRINT_DENY_NAMES"}[kind]
    entries: list[str] = []
    path = _data_root() / "privacy" / file_name
    if path.is_file():
        entries += _parse_list(path.read_text(encoding="utf-8"))
    entries += _parse_list(os.environ.get(env_name, ""))
    return sorted(set(entries), key=str.lower)


def _compile_terms(terms: list[str]) -> re.Pattern | None:
    if not terms:
        return None
    parts = []
    for t in terms:
        esc = re.escape(t)
        left = r"(?<![A-Za-z0-9])" if t[0].isalnum() else ""
        right = r"(?![A-Za-z0-9])" if t[-1].isalnum() else ""
        parts.append(left + esc + right)
    return re.compile("|".join(parts), re.I)


# ---------------------------------------------------------------- checks


class Scanner:
    def __init__(self, identifiers: list[str], names: list[str]):
        self.identifiers = _compile_terms(identifiers)
        self.names = _compile_terms(names)
        self.findings: list[Finding] = []

    def add(self, where: str, rule: str, detail: str) -> None:
        self.findings.append(Finding(where, rule, detail))

    def scan_text(self, where: str, text: str, *, name_rule: bool = True) -> None:
        for lineno, line in enumerate(text.splitlines(), 1):
            loc = f"{where}:{lineno}"
            if self.identifiers and self.identifiers.search(line):
                self.add(loc, "identifier", "personal identifier from the denylist")
            if name_rule and self.names and (m := self.names.search(line)):
                self.add(loc, "name", f"names other software or a company: {m.group(0)!r}")
            for pat in ABSOLUTE_PATH_PATTERNS:
                if m := pat.search(line):
                    self.add(loc, "absolute-path", f"absolute local path: {m.group(0)!r}")
            for pat in SECRET_PATTERNS:
                if pat.search(line):
                    self.add(loc, "secret", "looks like a credential or private key")

    def scan_message(self, where: str, text: str) -> None:
        # Drop git's own comment lines from an editor buffer.
        body = "\n".join(l for l in text.splitlines() if not l.startswith("#"))
        if m := TRAILER_PATTERN.search(body):
            self.add(where, "trailer", f"credit trailer is not allowed: {m.group(0).strip()!r}")
        self.scan_text(where, body)

    def scan_identity(self, where: str, author: tuple[str, str], committer: tuple[str, str]) -> None:
        for role, ident in (("author", author), ("committer", committer)):
            if tuple(ident) == APPROVED_IDENTITY:
                continue
            if role == "committer" and tuple(ident) == WEB_FLOW_COMMITTER:
                continue
            self.add(where, "identity", f"{role} is {ident[0]} <{ident[1]}>, expected "
                     f"{APPROVED_IDENTITY[0]} <{APPROVED_IDENTITY[1]}>")

    def scan_file(self, path: str, data: bytes) -> None:
        suffix = Path(path).suffix.lower()
        if len(data) > MAX_FILE_BYTES:
            self.add(path, "size", f"{len(data)} bytes exceeds the {MAX_FILE_BYTES} byte limit")
        if suffix in GUARDED_EXTENSIONS and not path.startswith(FIXTURES_DIR):
            self.add(path, "extension", f"{suffix} files may only live under {FIXTURES_DIR}")
        meta = binary_metadata(suffix, data)
        if meta:
            self.add(path, "metadata", meta)
        if b"\0" in data[:8192]:
            return  # binary: text rules do not apply
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return
        self.scan_text(path, text, name_rule=not name_rule_exempt(path))


def name_rule_exempt(path: str) -> bool:
    p = Path(path)
    if p.name in NAME_RULE_EXEMPT:
        return True
    return path.startswith(NAME_RULE_EXEMPT_DIRS) and p.suffix.lower() in NAME_RULE_EXEMPT_SUFFIXES


def binary_metadata(suffix: str, data: bytes) -> str | None:
    """Return a description of embedded metadata, or None if the file is clean."""
    if suffix == ".png" and data[:8] == b"\x89PNG\r\n\x1a\n":
        pos = 8
        while pos + 8 <= len(data):
            length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
            if ctype in (b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME"):
                return f"PNG {ctype.decode()} chunk; strip metadata before committing"
            pos += 12 + length
    if suffix in (".jpg", ".jpeg") and data[:2] == b"\xff\xd8":
        if b"Exif\0" in data[:65536] or b"http://ns.adobe.com/xap" in data[:65536]:
            return "JPEG EXIF or XMP block; strip metadata before committing"
    if suffix == ".wav" and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        pos = 12
        while pos + 8 <= len(data):
            cid, size = struct.unpack("<4sI", data[pos:pos + 8])
            if cid not in (b"fmt ", b"data", b"fact"):
                return f"WAV {cid.decode(errors='replace')!r} chunk; fixtures must hold audio only"
            pos += 8 + size + (size & 1)
    if suffix == ".pdf" and (b"/Author" in data or b"/Creator" in data or b"/Producer" in data):
        return "PDF document info; strip metadata before committing"
    return None


# ---------------------------------------------------------------- git access


def git(*args: str, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True, input=input_bytes).stdout


def staged_files() -> list[str]:
    out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    return [p for p in out.decode().split("\0") if p]


def tracked_files(rev: str = "HEAD") -> list[str]:
    out = git("ls-tree", "-r", "--name-only", "-z", rev)
    return [p for p in out.decode().split("\0") if p]


def commits_in(revs: str) -> list[str]:
    return git("rev-list", *revs.split()).decode().split()


def commit_info(sha: str) -> tuple[tuple[str, str], tuple[str, str], str]:
    fmt = "%an%x00%ae%x00%cn%x00%ce%x00%B"
    an, ae, cn, ce, body = git("show", "-s", f"--format={fmt}", sha).decode().split("\0", 4)
    return (an, ae), (cn, ce), body


def changed_files(sha: str) -> list[str]:
    out = git("diff-tree", "--no-commit-id", "--root", "-r", "--name-only",
              "--diff-filter=ACMR", "-z", sha)
    return [p for p in out.decode().split("\0") if p]


def check_fixture_budget(scanner: Scanner, files: dict[str, int]) -> None:
    total = sum(size for path, size in files.items() if path.startswith(FIXTURES_DIR))
    if total > MAX_FIXTURES_BYTES:
        scanner.add(FIXTURES_DIR, "size", f"fixtures total {total} bytes, limit {MAX_FIXTURES_BYTES}")


# ---------------------------------------------------------------- modes


def scan_commits(scanner: Scanner, shas: list[str], *, all_blobs: bool) -> None:
    for sha in shas:
        short = sha[:10]
        author, committer, body = commit_info(sha)
        scanner.scan_identity(f"commit {short}", author, committer)
        scanner.scan_message(f"commit {short} message", body)
        paths = tracked_files(sha) if all_blobs else changed_files(sha)
        for path in paths:
            scanner.scan_file(f"{short}:{path}", git("show", f"{sha}:{path}"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--tree", action="store_true")
    mode.add_argument("--range", metavar="REVS",
                      help="git rev-list arguments as one string, e.g. 'A..B' or 'SHA --not --remotes'")
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--commit-msg", metavar="FILE")
    ap.add_argument("--require-denylists", action="store_true",
                    help="fail if either denylist is empty (use in CI and the release gate)")
    args = ap.parse_args(argv)

    identifiers, names = load_denylist("identifiers"), load_denylist("names")
    scanner = Scanner(identifiers, names)
    if not identifiers or not names:
        msg = "privacy scan: denylist missing ({}); identifier and name rules are partly inactive".format(
            ", ".join(k for k, v in (("identifiers", identifiers), ("names", names)) if not v))
        if args.require_denylists:
            print(msg, file=sys.stderr)
            return 2
        print("warning: " + msg, file=sys.stderr)

    if args.commit_msg:
        scanner.scan_message("commit message", Path(args.commit_msg).read_text(encoding="utf-8"))
    elif args.staged:
        sizes = {}
        for path in staged_files():
            data = git("show", f":{path}")
            sizes[path] = len(data)
            scanner.scan_file(path, data)
        tree_sizes = {p: len(git("show", f":{p}")) for p in
                      git("ls-files", "-z", FIXTURES_DIR).decode().split("\0") if p}
        check_fixture_budget(scanner, {**tree_sizes, **sizes})
    elif args.tree:
        sizes = {}
        for path in tracked_files():
            data = git("show", f"HEAD:{path}")
            sizes[path] = len(data)
            scanner.scan_file(path, data)
        check_fixture_budget(scanner, sizes)
    elif args.range:
        scan_commits(scanner, commits_in(args.range), all_blobs=False)
    elif args.history:
        shas = git("rev-list", "--all").decode().split()
        scan_commits(scanner, shas, all_blobs=True)
        for tag in git("tag", "--list").decode().split():
            scanner.scan_message(f"tag {tag}", git("tag", "-l", "--format=%(contents)", tag).decode())

    for f in scanner.findings:
        print(f, file=sys.stderr)
    if scanner.findings:
        print(f"privacy scan: {len(scanner.findings)} finding(s); fix them before continuing", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
