"""Unpacking accepts only what pack writes, and checks every blob."""
import io
import tarfile

import pytest

from lab import records, transfer


def _archive(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("name", ["../escape.json", "/abs.json", "records/models/x.json", "notes.txt",
                                  "blobs/ab/short.wav"])
def test_unexpected_members_are_refused(tmp_path, name):
    arc = _archive(tmp_path / "a.tar", [(name, b"{}")])
    with pytest.raises(records.RecordError, match="unexpected"):
        transfer.unpack(arc)


def test_blob_must_match_its_hash(tmp_path):
    sha = "0" * 64
    arc = _archive(tmp_path / "a.tar", [(f"blobs/00/{sha}.npz", b"not the data")])
    with pytest.raises(records.RecordError, match="does not match"):
        transfer.unpack(arc)
    assert not (records.data_root() / "blobs" / "00").exists()


def test_archive_without_capture_is_refused(tmp_path):
    import hashlib
    data = b"payload"
    sha = hashlib.sha256(data).hexdigest()
    arc = _archive(tmp_path / "a.tar", [(f"blobs/{sha[:2]}/{sha}.npz", data)])
    with pytest.raises(records.RecordError, match="no capture"):
        transfer.unpack(arc)
