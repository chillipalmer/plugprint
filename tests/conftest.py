import pytest


@pytest.fixture(autouse=True)
def isolated_data_root(tmp_path, monkeypatch):
    """Every test gets its own empty data root outside the repository."""
    root = tmp_path / "data"
    monkeypatch.setenv("PLUGPRINT_DATA", str(root))
    return root
