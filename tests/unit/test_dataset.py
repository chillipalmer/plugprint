import pytest

from lab.dataset import DatasetConfig, DatasetView, SplitLocked, plan


def test_test_split_uses_other_generators_and_seeds():
    cfg = DatasetConfig.preset("quick")
    train = plan("train", cfg)
    test = plan("test", cfg)
    fam = lambda s: s.id.split("_", 2)[2]
    assert not {fam(s) for s in train} & {fam(s) for s in test}
    assert not {s.seed for s in train} & {s.seed for s in test if s.seed is not None}


def test_fit_view_cannot_open_test_split():
    view = DatasetView({"train": [], "dev": [], "test": []}, "fit")
    assert view.pairs("train") == []
    with pytest.raises(SplitLocked):
        view.pairs("test")
    assert DatasetView({"test": []}, "validate").pairs("test") == []
