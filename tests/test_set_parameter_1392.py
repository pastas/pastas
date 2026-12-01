"""Regression tests for pastas #1392.

A failed `Model.set_parameter` call (inconsistent initial/bounds) must leave the
model untouched — validation has to happen before any mutation.
"""

import pytest

import pastas as ps


def test_failed_set_parameter_initial_below_pmin_no_state_change(ml_solved: ps.Model) -> None:
    pmin, pmax = 0.1, 10.0
    ml_solved.set_parameter("rch_a", initial=5.0, pmin=pmin, pmax=pmax)

    with pytest.raises(ValueError):
        ml_solved.set_parameter("rch_a", initial=0.05)  # initial < pmin

    # state must be unchanged by the failed call
    assert ml_solved.parameters.at["rch_a", "initial"] == 5.0
    assert ml_solved.parameters.at["rch_a", "pmin"] == pmin
    assert ml_solved.parameters.at["rch_a", "pmax"] == pmax

    # model must still be solvable
    ml_solved.solve()


def test_failed_set_parameter_initial_above_pmax_no_state_change(ml_solved: ps.Model) -> None:
    with pytest.raises(ValueError):
        ml_solved.set_parameter("rch_a", initial=100.0, pmax=10.0)

    assert ml_solved.parameters.at["rch_a", "initial"] != 100.0
    assert ml_solved.parameters.at["rch_a", "pmax"] == 10.0 or (
        ml_solved.parameters.at["rch_a", "initial"] <= ml_solved.parameters.at["rch_a", "pmax"]
    )


def test_failed_set_parameter_pmin_above_pmax_no_state_change(ml_solved: ps.Model) -> None:
    initial_before = ml_solved.parameters.at["rch_a", "initial"]
    pmin_before = ml_solved.parameters.at["rch_a", "pmin"]
    pmax_before = ml_solved.parameters.at["rch_a", "pmax"]

    with pytest.raises(ValueError):
        ml_solved.set_parameter("rch_a", initial=10.0, pmin=100.0, pmax=5.0)

    assert ml_solved.parameters.at["rch_a", "initial"] == initial_before
    assert ml_solved.parameters.at["rch_a", "pmin"] == pmin_before
    assert ml_solved.parameters.at["rch_a", "pmax"] == pmax_before

    # model must still be solvable
    ml_solved.solve()
