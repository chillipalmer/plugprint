import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import privacy_scan as ps  # noqa: E402

GOOD = ps.APPROVED_IDENTITY


def scanner(identifiers=(), names=()):
    return ps.Scanner(list(identifiers), list(names))


def rules(s):
    return {f.rule for f in s.findings}


def test_identifier_and_name_denylists_match_whole_words():
    s = scanner(identifiers=["Jane Example"], names=["Acmeverb"])
    s.scan_text("f", "written by jane example\nsounds like ACMEVERB here\nacmeverbose is fine")
    assert [f.rule for f in s.findings] == ["identifier", "name"]


def test_name_rule_skips_notice():
    s = scanner(names=["Acmeverb"])
    s.scan_file("NOTICE", b"Copyright Acmeverb contributors\n")
    assert not s.findings


def test_name_rule_skips_host_sources_only():
    s = scanner(identifiers=["Jane Example"], names=["Acmeverb"])
    s.scan_file("host/src/worker.cpp", b"using namespace Acmeverb;\n")
    s.scan_file("host/CMakeLists.txt", b"# Acmeverb SDK\n")
    assert not s.findings
    s.scan_file("host/src/worker.cpp", b"// by Jane Example\n")
    s.scan_file("host/README.md", b"Acmeverb\n")
    s.scan_file("docs/host.md", b"Acmeverb\n")
    s.scan_file("lab/render/host.cpp", b"Acmeverb\n")
    assert [f.rule for f in s.findings] == ["identifier", "name", "name", "name"]


def test_absolute_paths_and_secrets():
    home = "/" + "home/someone/project"
    win = "C:" + "\\Users\\someone\\x"
    key = "-----BEGIN " + "RSA PRIVATE KEY-----"
    s = scanner()
    s.scan_text("f", f"{home}\n{win}\n{key}\nrelative/path.txt\n~/.plugprint ok")
    assert [f.rule for f in s.findings] == ["absolute-path", "absolute-path", "secret"]


def test_credit_trailers_rejected():
    s = scanner()
    s.scan_message("m", "Add filters\n\n" + "Co-" + "authored-by: someone <x@y>\n")
    assert rules(s) == {"trailer"}
    s2 = scanner()
    s2.scan_message("m", "Add filters\n\nExplain the co-authored design in prose.\n")
    assert not s2.findings


def test_guarded_extensions_and_size():
    s = scanner()
    s.scan_file("data/capture.wav", b"RIFF")
    s.scan_file("tests/fixtures/tiny.wav", b"RIFF")
    s.scan_file("big.txt", b"a" * (ps.MAX_FILE_BYTES + 1))
    assert [(f.where, f.rule) for f in s.findings] == [("data/capture.wav", "extension"), ("big.txt", "size")]


def test_wav_metadata_chunk_detected():
    import struct
    fmt = struct.pack("<HHIIHH", 3, 1, 48000, 192000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"LIST" + struct.pack("<I", 4) + b"INFO"
    body += b"data" + struct.pack("<I", 0)
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    assert "LIST" in ps.binary_metadata(".wav", wav)
    clean = wav.replace(b"LIST" + struct.pack("<I", 4) + b"INFO", b"")
    assert ps.binary_metadata(".wav", clean) is None


def test_png_text_chunk_detected():
    import struct
    import zlib
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", b"\0" * 13) + chunk(b"tEXt", b"Author\0x") + chunk(b"IEND", b"")
    assert "tEXt" in ps.binary_metadata(".png", png)


def _git(repo, *args, env=None):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, env=env)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "user.name", GOOD[0])
    _git(r, "config", "user.email", GOOD[1])
    _git(r, "config", "commit.gpgsign", "false")
    monkeypatch.chdir(r)
    return r


def test_range_mode_rejects_other_identity(repo):
    (repo / "a.txt").write_text("hello\n")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-qm", "first")
    (repo / "b.txt").write_text("hello\n")
    _git(repo, "add", "b.txt")
    _git(repo, "-c", "user.name=Somebody", "-c", "user.email=somebody@example.org", "commit", "-qm", "second")
    assert ps.main(["--range", "HEAD~1..HEAD"]) == 1
    assert ps.main(["--range", "HEAD~1"]) == 0


def test_staged_mode(repo):
    (repo / "ok.py").write_text("x = 1\n")
    _git(repo, "add", "ok.py")
    assert ps.main(["--staged"]) == 0
    (repo / "bad.py").write_text("p = '/" + "home/someone/x'\n")
    _git(repo, "add", "bad.py")
    assert ps.main(["--staged"]) == 1


def test_require_denylists(repo, monkeypatch):
    monkeypatch.delenv("PLUGPRINT_DENY_IDENTIFIERS", raising=False)
    monkeypatch.delenv("PLUGPRINT_DENY_NAMES", raising=False)
    (repo / "a.txt").write_text("x\n")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-qm", "first")
    assert ps.main(["--tree", "--require-denylists"]) == 2
    monkeypatch.setenv("PLUGPRINT_DENY_IDENTIFIERS", "Jane Example")
    monkeypatch.setenv("PLUGPRINT_DENY_NAMES", "Acmeverb")
    assert ps.main(["--history", "--require-denylists"]) == 0


def test_web_flow_committer_allowed_only_as_committer():
    web = ps.WEB_FLOW_COMMITTER
    s = scanner()
    s.scan_identity("c1", GOOD, web)
    assert not s.findings
    s.scan_identity("c2", web, GOOD)
    s.scan_identity("c3", GOOD, ("Somebody", "somebody@example.org"))
    assert [f.where for f in s.findings] == ["c2", "c3"]
