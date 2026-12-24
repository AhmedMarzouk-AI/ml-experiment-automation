"""Tests for the search space: identity, sampling, enumeration."""

import pytest

from sweepkit.space import Parameter, SearchSpace, canonical_json, fingerprint


def space_dict(**overrides):
    params = {
        "features__kind": {"type": "choice", "values": ["word", "char"]},
        "features__min_df": {"type": "choice", "values": [1, 2, 3]},
        "clf__C": {"type": "float", "low": 0.01, "high": 10.0, "log": True},
        "clf__fixed": {"type": "fixed", "value": "yes"},
    }
    params.update(overrides)
    return {"parameters": params}


def test_fingerprint_ignores_key_order_and_float_noise():
    a = {"x": 1e-3, "y": "word"}
    b = {"y": "word", "x": 0.0010000000000000002}
    assert fingerprint(a) == fingerprint(b)
    assert canonical_json(a) == '{"x":0.001,"y":"word"}'


def test_fingerprint_separates_different_configs():
    assert fingerprint({"x": 1}) != fingerprint({"x": 2})
    assert fingerprint({"x": 1}) != fingerprint({"x": 1, "y": 0})


def test_sample_is_deterministic_and_unique():
    space = SearchSpace.from_dict(space_dict())
    first = space.sample(10, seed=7)
    again = space.sample(10, seed=7)
    other = space.sample(10, seed=8)
    assert first == again
    assert first != other
    assert len({fingerprint(c) for c in first}) == len(first)


def test_sample_never_exceeds_the_space():
    space = SearchSpace.from_dict(
        {"parameters": {"a": {"type": "choice", "values": [1, 2]}, "b": {"type": "choice", "values": ["x"]}}}
    )
    sampled = space.sample(10, seed=0, limit_tries=500)
    assert len(sampled) == 2


def test_grid_enumerates_every_combination():
    space = SearchSpace.from_dict(space_dict(clf__C={"type": "float", "low": 1, "high": 2, "grid": [1, 2]}))
    grid = list(space.grid())
    assert space.grid_size() == 2 * 3 * 2 * 1
    assert len(grid) == space.grid_size()
    assert grid[0]["clf__fixed"] == "yes"


def test_continuous_parameter_needs_a_grid():
    space = SearchSpace.from_dict(space_dict())
    with pytest.raises(ValueError, match="continuous"):
        list(space.grid())


def test_invalid_specs_are_rejected():
    with pytest.raises(ValueError):
        Parameter.from_dict("p", {"type": "nope"})
    with pytest.raises(ValueError):
        Parameter.from_dict("p", {"type": "choice", "values": []})
    with pytest.raises(ValueError):
        Parameter.from_dict("p", {"type": "float", "low": 5, "high": 1})
    with pytest.raises(ValueError):
        Parameter.from_dict("p", {"type": "float", "low": 0, "high": 1, "log": True})
    with pytest.raises(ValueError):
        SearchSpace.from_dict({"parameters": {}})
