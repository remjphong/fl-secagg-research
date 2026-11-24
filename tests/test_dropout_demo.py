
"""Toy dropout recovery: arithmetic only, not cryptographic."""

import pytest


def scenario():
    n_a, n_b, n_c = 100, 500, 200
    delta_a, delta_b, delta_c = 2, -1, 3

    # Pairwise masks
    r_ab, r_ac, r_bc = 7, 3, 2

    # Weighted, masked contributions
    y_a = n_a * delta_a + r_ab + r_ac
    y_b = n_b * delta_b - r_ab + r_bc
    y_c = n_c * delta_c - r_ac - r_bc

    all_present = (
        (y_a + y_b + y_c) / (n_a + n_b + n_c)
    )

    # C drops out before sending its update
    dropped_no_recovery = (y_a + y_b) / (n_a + n_b)

    # Recover only the residual masks related to C
    leftover_mask = r_ac + r_bc
    dropped_recovered = (
        (y_a + y_b - leftover_mask) / (n_a + n_b)
    )

    expected_survivors = (
        (n_a * delta_a + n_b * delta_b) / (n_a + n_b)
    )

    return (
        all_present,
        dropped_no_recovery,
        dropped_recovered,
        expected_survivors,
    )


def test_all_clients_present():
    all_present, _, _, _ = scenario()
    assert all_present == pytest.approx(0.375)


def test_dropout_without_recovery_is_wrong():
    _, uncorrected, _, expected = scenario()
    assert uncorrected != pytest.approx(expected)


def test_dropout_recovery_restores_fedavg():
    _, _, recovered, expected = scenario()
    assert recovered == pytest.approx(expected)
    assert recovered == pytest.approx(-0.5)
