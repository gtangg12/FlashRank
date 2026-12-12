"""YAML experiment configuration with inheritance and command-line overrides."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def _load_with_base(path: Path) -> DictConfig:
    config = OmegaConf.load(path)
    base = config.pop("base", None)
    if base is None:
        return config
    defaults = _load_with_base(path.parent / base)
    OmegaConf.set_struct(defaults, True)
    return OmegaConf.merge(defaults, config)


def load_config(path: Path, overrides: list[str] = ()) -> DictConfig:
    """Loads an experiment file on top of its `base` file.

    Keys that the base does not define raise an error, so a misspelled key fails instead of
    being ignored.

    Args:
        path: YAML file; an optional `base` key names a file in the same folder.
        overrides: Dotted assignments such as "drafter.depth=6".

    Returns:
        The merged configuration.
    """
    config = _load_with_base(Path(path))
    OmegaConf.set_struct(config, True)
    return OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
