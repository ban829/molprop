"""Configuration loading.

The pipeline takes every tunable parameter from a YAML file so that a run is
described by (config file, git commit) and nothing else. Values are reachable
with dotted keys, e.g. ``cfg.get("features.fingerprint_bits")``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


class Config:
    """A read-only view over a nested configuration dictionary."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = copy.deepcopy(data)
        self.source = Path(source) if source is not None else None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Load a config file, falling back to the packaged default."""
        config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
        return cls(data, source=config_path)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Look up ``a.b.c``. Returns ``default`` if any level is missing."""
        node: Any = self._data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return copy.deepcopy(node)

    def require(self, dotted_key: str) -> Any:
        """Like :meth:`get`, but raises if the key is absent."""
        sentinel = object()
        value = self.get(dotted_key, sentinel)
        if value is sentinel:
            raise KeyError(f"Required config key missing: {dotted_key}")
        return value

    def section(self, name: str) -> dict[str, Any]:
        """Return one top-level section as a plain dict."""
        value = self.get(name, {})
        return value if isinstance(value, dict) else {}

    def as_dict(self) -> dict[str, Any]:
        """The whole config, copied, for recording in a run manifest."""
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config(source={self.source}, keys={sorted(self._data)})"
