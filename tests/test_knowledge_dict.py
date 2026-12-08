# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CausalKnowledge.from_dict / to_dict: the plain-data form a knowledge file
(``discover --knowledge``) and summary.json use."""

import pytest

from causalts.cdnots.ancestral import CausalKnowledge

FULL = {
    "forbid": [{"cause": "river", "effect": "rain", "lags": None}],
    "require": [
        {"cause": "rain", "effect": "river", "lags": [1, 2, 3], "quantifier": "any"}
    ],
    "exogenous": ["temp"],
    "sink": ["river"],
    "tiers": [["temp"], ["rain", "river"]],
    "tiers_contemporaneous_only": True,
    "require_ancestor": [{"ancestor": "temp", "descendant": "river"}],
    "forbid_ancestor": [{"ancestor": "river", "descendant": "temp"}],
}


def test_full_dict_round_trips():
    kn = CausalKnowledge.from_dict(FULL)
    assert kn.to_dict() == FULL
    assert CausalKnowledge.from_dict(kn.to_dict()).to_dict() == FULL


def test_from_dict_matches_the_builder_calls():
    kn = CausalKnowledge.from_dict(FULL)
    built = (
        CausalKnowledge()
        .forbid_edge("river", "rain")
        .require_edge("rain", "river", lags=[1, 2, 3])
        .exogenous("temp")
        .sink("river")
        .tiers([["temp"], ["rain", "river"]], contemporaneous_only=True)
        .require_ancestor("temp", "river")
        .forbid_ancestor("river", "temp")
    )
    assert kn.to_dict() == built.to_dict()
    assert kn.kinds() == built.kinds()


@pytest.mark.parametrize(
    "lags, expected",
    [
        (None, None),
        (2, [2]),
        ([3, 1], [1, 3]),
        ({"min": 1, "max": 3}, [1, 2, 3]),
    ],
)
def test_lag_forms_canonicalize(lags, expected):
    entry = {"cause": "a", "effect": "b"}
    if lags is not None:
        entry["lags"] = lags
    out = CausalKnowledge.from_dict({"forbid": [entry]}).to_dict()
    assert out == {"forbid": [{"cause": "a", "effect": "b", "lags": expected}]}


def test_quantifier_defaults_to_any_and_all_is_kept():
    out = CausalKnowledge.from_dict(
        {
            "require": [
                {"cause": "a", "effect": "b", "lags": [1]},
                {"cause": "a", "effect": "c", "lags": [1, 2], "quantifier": "all"},
            ]
        }
    ).to_dict()
    assert [e["quantifier"] for e in out["require"]] == ["any", "all"]


def test_empty_dict_is_empty_knowledge():
    kn = CausalKnowledge.from_dict({})
    assert kn.to_dict() == {}
    assert kn.variable_names() == []


@pytest.mark.parametrize(
    "data, match",
    [
        ({"forbidden": []}, r"unknown knowledge key\(s\) \['forbidden'\]"),
        (
            {"forbid": [{"cause": "a", "effect": "b", "lag": 1}]},
            r"forbid\[0\]: unknown key\(s\) \['lag'\]",
        ),
        (
            {"forbid": [{"cause": "a", "effect": "b", "quantifier": "all"}]},
            r"forbid\[0\]: unknown key\(s\) \['quantifier'\]",
        ),
        ({"require": [{"cause": "a"}]}, r"require\[0\]: missing key\(s\) \['effect'\]"),
        (
            {"require_ancestor": [{"ancestor": "a", "child": "b"}]},
            r"require_ancestor\[0\]: unknown key",
        ),
        ({"forbid": {"cause": "a"}}, "forbid must be a list"),
        ({"forbid": [{"cause": "a", "effect": 3}]}, "effect must be a variable name"),
        (
            {"forbid": [{"cause": "a", "effect": "b", "lags": {"min": 3, "max": 1}}]},
            "min 3 is above max 1",
        ),
        (
            {"forbid": [{"cause": "a", "effect": "b", "lags": {"from": 1}}]},
            "a lag range is",
        ),
        (
            {"forbid": [{"cause": "a", "effect": "b", "lags": "1"}]},
            "lags must be null",
        ),
        (
            {"forbid": [{"cause": "a", "effect": "b", "lags": [-1]}]},
            r"forbid\[0\]:",
        ),
        (
            {"require": [{"cause": "a", "effect": "b", "quantifier": "some"}]},
            r"require\[0\]:",
        ),
        ({"tiers": [["a"]]}, "tiers:"),
        ({"tiers_contemporaneous_only": True}, "tiers is empty"),
        ({"tiers_contemporaneous_only": "yes"}, "must be true or false"),
        ({"exogenous": "temp"}, "exogenous must be a list"),
        ([], "knowledge must be an object"),
    ],
)
def test_from_dict_rejects_malformed_input(data, match):
    with pytest.raises(ValueError, match=match):
        CausalKnowledge.from_dict(data)


def test_to_dict_refuses_what_the_format_cannot_hold():
    legacy = CausalKnowledge().add_forbidden_edge("a", "b", cause_lag=1, effect_lag=0)
    with pytest.raises(ValueError, match="add_forbidden_edge"):
        legacy.to_dict()
    two = CausalKnowledge().tiers([["a"], ["b"]]).tiers([["c"], ["d"]])
    with pytest.raises(ValueError, match="more than one tiers"):
        two.to_dict()
    with pytest.raises(ValueError, match="must be strings"):
        CausalKnowledge().exogenous(0).to_dict()
    with pytest.raises(ValueError, match="must be strings"):
        CausalKnowledge().forbid_edge(0, 1).to_dict()


def test_variable_names_cover_every_constraint_kind():
    kn = CausalKnowledge.from_dict(FULL)
    assert kn.variable_names() == ["river", "rain", "temp"]
    kn = CausalKnowledge().require_ancestor("x", "y")
    assert kn.variable_names() == ["x", "y"]
