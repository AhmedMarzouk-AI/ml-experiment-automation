"""Search-space definition, deterministic sampling and config fingerprints.

A space is described by a small JSON/YAML document::

    {"parameters": {
        "clf__C":        {"type": "float", "low": 0.03, "high": 30, "log": true},
        "features__kind":{"type": "choice", "values": ["word", "char", "union"]},
        "min_df":        {"type": "int", "low": 1, "high": 5}
    }}

Every sampled configuration is canonicalised before it is used or stored, so two
configurations that mean the same thing always produce the same fingerprint, and
a sweep can never spend compute on a configuration it has already run.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Iterator

TYPES = ("choice", "int", "float", "fixed")


def canonical_value(value: Any) -> Any:
    """Round-trip a value through the canonical representation.

    Floats are trimmed to 12 significant digits, so ``1e-3`` and ``0.001`` (and a
    float that came back from JSON as ``0.0010000000000000002``) hash the same.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("search spaces cannot contain NaN or infinity")
        return float(f"{value:.12g}")
    if isinstance(value, (list, tuple)):
        return [canonical_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): canonical_value(v) for k, v in sorted(value.items())}
    return value


def canonical_json(config: dict[str, Any]) -> str:
    return json.dumps(
        {str(k): canonical_value(v) for k, v in sorted(config.items())},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def fingerprint(config: dict[str, Any]) -> str:
    """Stable 16-hex-character identity of a configuration."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Parameter:
    name: str
    type: str
    values: tuple[Any, ...] | None = None
    low: float | None = None
    high: float | None = None
    log: bool = False
    value: Any = None
    grid: tuple[Any, ...] | None = None

    @classmethod
    def from_dict(cls, name: str, spec: dict[str, Any]) -> "Parameter":
        kind = spec.get("type")
        if kind not in TYPES:
            raise ValueError(f"parameter {name!r}: unknown type {kind!r}")
        grid = spec.get("grid")
        grid = tuple(canonical_value(v) for v in grid) if grid else None
        if kind == "choice":
            values = spec.get("values")
            if not values:
                raise ValueError(f"parameter {name!r}: choice needs a non-empty 'values'")
            return cls(name=name, type=kind, values=tuple(canonical_value(v) for v in values), grid=grid)
        if kind == "fixed":
            if "value" not in spec:
                raise ValueError(f"parameter {name!r}: fixed needs 'value'")
            return cls(name=name, type=kind, value=canonical_value(spec["value"]), grid=grid)
        low, high = spec.get("low"), spec.get("high")
        if low is None or high is None:
            raise ValueError(f"parameter {name!r}: {kind} needs 'low' and 'high'")
        if low > high:
            raise ValueError(f"parameter {name!r}: low > high")
        log = bool(spec.get("log", False))
        if log and low <= 0:
            raise ValueError(f"parameter {name!r}: a log scale needs low > 0")
        return cls(name=name, type=kind, low=float(low), high=float(high), log=log, grid=grid)

    def grid_values(self) -> tuple[Any, ...]:
        """Values a grid sweep uses. Continuous parameters need an explicit 'grid'."""
        if self.grid:
            return self.grid
        if self.type == "choice":
            return self.values or ()
        if self.type == "fixed":
            return (self.value,)
        raise ValueError(
            f"parameter {self.name!r} is continuous; add \"grid\": [...] to enumerate it "
            "or use the random/halving strategy"
        )

    def sample(self, rng: random.Random) -> Any:
        if self.type == "choice":
            return canonical_value(rng.choice(self.values or ()))
        if self.type == "fixed":
            return self.value
        if self.type == "int":
            return int(rng.randint(int(self.low), int(self.high)))
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            return canonical_value(math.exp(rng.uniform(lo, hi)))
        return canonical_value(rng.uniform(self.low, self.high))


class SearchSpace:
    def __init__(self, parameters: dict[str, Parameter], grid_hints: dict[str, list[Any]] | None = None):
        self.parameters = parameters
        self.grid_hints = grid_hints or {}

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> "SearchSpace":
        raw = spec.get("parameters")
        if not isinstance(raw, dict) or not raw:
            raise ValueError("space needs a non-empty 'parameters' mapping")
        params = {name: Parameter.from_dict(name, body) for name, body in raw.items()}
        hints = {k: [canonical_value(v) for v in vals] for k, vals in (spec.get("grid") or {}).items()}
        for name in hints:
            if name not in params:
                raise ValueError(f"'grid' mentions unknown parameter {name!r}")
        return cls(params, hints)

    @classmethod
    def from_file(cls, path) -> "SearchSpace":
        from pathlib import Path

        text = Path(path).read_text(encoding="utf-8")
        if str(path).endswith((".yaml", ".yml")):
            import yaml

            spec = yaml.safe_load(text)
        else:
            spec = json.loads(text)
        return cls.from_dict(spec)

    def grid_values(self, name: str) -> tuple[Any, ...]:
        if name in self.grid_hints:
            return tuple(self.grid_hints[name])
        return self.parameters[name].grid_values()

    def grid_size(self) -> int:
        return math.prod(len(self.grid_values(n)) for n in self.parameters)

    def grid(self, limit: int | None = None) -> Iterator[dict[str, Any]]:
        names = list(self.parameters)
        axes = [self.grid_values(n) for n in names]
        for i, combo in enumerate(itertools.product(*axes)):
            if limit is not None and i >= limit:
                return
            yield {n: canonical_value(v) for n, v in zip(names, combo)}

    def sample(self, n: int, seed: int = 0, limit_tries: int | None = None) -> list[dict[str, Any]]:
        """``n`` distinct configurations, deterministic for a given seed.

        Duplicates are rejected by fingerprint, so a coarse discrete space returns
        fewer than ``n`` configurations rather than repeating work.
        """
        rng = random.Random(seed)
        seen: dict[str, dict[str, Any]] = {}
        tries = 0
        max_tries = limit_tries if limit_tries is not None else max(1000, n * 200)
        while len(seen) < n and tries < max_tries:
            tries += 1
            config = {name: p.sample(rng) for name, p in self.parameters.items()}
            config = {k: canonical_value(v) for k, v in config.items()}
            seen.setdefault(fingerprint(config), config)
        return list(seen.values())
