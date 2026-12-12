import pytest

from flashrank.config.config import load_config


def test_overrides_apply_on_top_of_base(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 0\ndrafter: {width: 8, depth: 2}\n")
    (tmp_path / "run.yaml").write_text("base: base.yaml\ndrafter: {depth: 3}\n")
    config = load_config(tmp_path / "run.yaml", ["drafter.width=16"])
    assert (config.seed, config.drafter.width, config.drafter.depth) == (0, 16, 3)


def test_unknown_keys_are_rejected(tmp_path):
    (tmp_path / "run.yaml").write_text("drafter: {width: 8}\n")
    with pytest.raises(KeyError, match=r"drafter\.widht"):
        load_config(tmp_path / "run.yaml", ["drafter.widht=16"])
