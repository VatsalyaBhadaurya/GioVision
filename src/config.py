"""Configuration loading and CLI override handling.

Configs are plain YAML. We wrap them in a light attribute-access namespace so
code reads `cfg.train.lr` instead of `cfg["train"]["lr"]`, while staying a dict
underneath (easy to serialize back into run directories).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Union

import yaml


class Config(Mapping):
    """Read-only-ish nested namespace over a dict (supports attr + item access)."""

    def __init__(self, data: Dict[str, Any]):
        object.__setattr__(self, "_data", {})
        for k, v in data.items():
            self._data[k] = Config(v) if isinstance(v, dict) else v

    def __getattr__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self._data.items():
            out[k] = v.to_dict() if isinstance(v, Config) else v
        return out

    def __repr__(self) -> str:
        return f"Config({self.to_dict()!r})"


def _deep_update(base: Dict[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _set_dotted(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set d['a']['b'] from key 'a.b'. Creates intermediate dicts as needed."""
    keys = dotted_key.split(".")
    node = d
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set '{dotted_key}': '{k}' is not a mapping.")
    node[keys[-1]] = value


def load_config(
    path: Union[str, Path],
    overrides: Union[Mapping[str, Any], None] = None,
) -> Config:
    """Load a YAML config and apply optional overrides.

    `overrides` keys may be dotted (e.g. {"train.lr": 1e-4}) or nested dicts.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if overrides:
        flat_nested: Dict[str, Any] = {}
        for k, v in overrides.items():
            if v is None:
                continue
            if "." in k:
                _set_dotted(flat_nested, k, v)
            else:
                flat_nested[k] = v
        data = _deep_update(data, flat_nested)

    return Config(data)


def save_config(cfg: Union[Config, Dict[str, Any]], path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = cfg.to_dict() if isinstance(cfg, Config) else cfg
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
