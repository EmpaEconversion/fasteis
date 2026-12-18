# Copyright © 2026, Empa.
"""Tests for Circuit.fit()."""

from __future__ import annotations

import numpy as np
import pytest

import fasteis
from tests.circuit_cases import element

FREQS: list[float] = list(np.logspace(-1, 6, 60))


def _synthetic(circuit: fasteis.Circuit, freqs: list[float] = FREQS) -> np.ndarray:
    return np.asarray(circuit.impedance(freqs), dtype=np.complex128)


@pytest.mark.parametrize(
    ("name", "truth_params", "guess_params"),
    [
        ("R", (100.0,), (60.0,)),
        ("CPE", (3e-4, 0.85), (1e-3, 0.5)),
        ("Zarc", (50.0, 0.2, 0.9), (10.0, 0.05, 0.4)),
    ],
)
def test_fit_recovers_single_element_params_by_name(
    name: str, truth_params: tuple[float, ...], guess_params: tuple[float, ...]
) -> None:
    truth = fasteis.Series([element(name, truth_params)])
    guess = fasteis.Series([element(name, guess_params)])
    z = _synthetic(truth)

    result = guess.fit(FREQS, list(z))

    assert result.success
    prefix = name.replace("CPE", "Cpe")
    fields = _field_names(name)
    expected_names = {f"{prefix}0.{field}" for field in fields}
    assert set(result.params) == expected_names
    assert len(fields) == len(truth_params)
    for field, expected in zip(fields, truth_params):
        assert result.params[f"{prefix}0.{field}"] == pytest.approx(expected, rel=1e-4)


def _field_names(name: str) -> list[str]:
    return {
        "R": ["r"],
        "CPE": ["q", "alpha"],
        "Zarc": ["r", "tau_k", "gamma"],
    }[name]


def _make_randles(rs: float, rct: float, cdl: float, aw: float) -> fasteis.Circuit:
    return fasteis.Series(
        [
            fasteis.R(rs),
            fasteis.Parallel(
                [
                    fasteis.Series([fasteis.R(rct), fasteis.W(aw)]),
                    fasteis.C(cdl),
                ]
            ),
        ]
    )


def _make_three_branch_parallel(r: float, c: float, l: float) -> fasteis.Circuit:
    # R, C, L in parallel
    return fasteis.Parallel(
        [
            fasteis.R(r),
            fasteis.C(c),
            fasteis.L(l),
        ]
    )


@pytest.mark.parametrize(
    ("truth", "guess"),
    [
        (
            _make_randles(20.0, 150.0, 20e-6, 60.0),
            _make_randles(35.0, 90.0, 8e-6, 90.0),
        ),
        (
            _make_three_branch_parallel(100.0, 1e-6, 1e-3),
            _make_three_branch_parallel(60.0, 4e-6, 4e-3),
        ),
    ],
    ids=["randles_cell", "three_branch_parallel"],
)
def test_fit_recovers_impedance_for_composed_topologies(
    truth: fasteis.Circuit, guess: fasteis.Circuit
) -> None:
    """Fit synthetic circuits."""
    z = _synthetic(truth)

    result = guess.fit(FREQS, list(z))

    assert result.success
    got = np.asarray(result.circuit.impedance(FREQS), dtype=np.complex128)
    np.testing.assert_allclose(got, z, rtol=1e-4, atol=1e-8)


def test_fit_weight_modulus_vs_unit_differ() -> None:
    """Fit synthetic circuits with noise across large freq range.

    Weighting by unit vs modulus results in different fits.
    """
    truth = fasteis.Series([fasteis.R(1.0), fasteis.Cpe(1e-2, 0.7)])
    guess = fasteis.Series([fasteis.R(3.0), fasteis.Cpe(5e-3, 0.5)])
    freqs = list(np.logspace(0, 6, 40))
    z = _synthetic(truth, freqs)
    rng = np.random.default_rng(0)
    z = z * (1.0 + 0.01 * rng.standard_normal(z.shape))

    modulus = guess.fit(freqs, list(z), weight="modulus")
    unit = guess.fit(freqs, list(z), weight="unit")

    assert modulus.params != pytest.approx(unit.params)


def test_fit_reports_success_and_finite_stderr() -> None:
    """Fit reports success, has sensible stderr."""
    truth = _make_randles(20.0, 150.0, 20e-6, 60.0)
    guess = _make_randles(25.0, 120.0, 1.5e-5, 70.0)
    z = _synthetic(truth)

    result = guess.fit(FREQS, list(z))

    assert result.success
    assert result.iterations < 200
    assert result.stderr is not None
    for value in result.stderr.values():
        assert np.isfinite(value)
        assert value >= 0.0


@pytest.mark.parametrize("r2", [1e13, 1e17, 1e42])
def test_fit_undetermined_parameter_leaves_other_errors_alone(r2: float) -> None:
    """An arc that never closes hides R2, the rest have errors close to a fit without R2."""
    values = {"R0.r": 10.0, "R1.r": 100.0, "C1.c": 1e-5, "C2.c": 1e-2}
    closed = fasteis.Circuit("R0-(R1,C1)-C2").with_named_values(values)
    unclosed = fasteis.Circuit("R0-(R1,C1)-(R2,C2)").with_named_values({**values, "R2.r": r2})
    z = _synthetic(closed)
    rng = np.random.default_rng(0)
    z = z * (1.0 + 0.005 * rng.standard_normal(z.shape))

    expected = closed.fit(FREQS, list(z)).stderr
    stderr = unclosed.fit(FREQS, list(z)).stderr

    assert expected is not None
    assert stderr is not None
    assert stderr["R2.r"] > 1e3 * r2
    for name, value in expected.items():
        assert stderr[name] == pytest.approx(value, rel=0.2)


def test_fit_interchangeable_resistors_have_infinite_errors() -> None:
    """Only R0 + R1 is determined, the arc keeps finite errors."""
    circuit = fasteis.Circuit("R0-R1-(R2,C2)").with_named_values(
        {"R0.r": 10.0, "R1.r": 20.0, "R2.r": 100.0, "C2.c": 1e-5}
    )
    z = _synthetic(circuit)
    rng = np.random.default_rng(0)
    z = z * (1.0 + 0.005 * rng.standard_normal(z.shape))

    stderr = circuit.fit(FREQS, list(z)).stderr

    assert stderr is not None
    assert np.isinf(stderr["R0.r"])
    assert np.isinf(stderr["R1.r"])
    assert stderr["R2.r"] < 1.0
    assert stderr["C2.c"] < 1e-6


def test_fit_rejects_mismatched_lengths() -> None:
    """Error on mismatched f and Z lengths."""
    circuit = fasteis.Series([fasteis.R(100.0)])
    with pytest.raises(ValueError):
        circuit.fit(FREQS, [complex(1.0, 0.0)])


def test_fit_rejects_unknown_weight() -> None:
    """Error on bad inputs."""
    circuit = fasteis.Series([fasteis.R(100.0)])
    z = _synthetic(circuit)
    with pytest.raises(ValueError):
        circuit.fit(FREQS, list(z), weight="bogus")


def test_fit_fixed_dict_holds_value_and_recovers_the_rest() -> None:
    """A dict holds its parameter at the given value, the rest are fitted."""
    truth = _make_randles(20.0, 150.0, 20e-6, 60.0)
    guess = _make_randles(25.0, 120.0, 1.5e-5, 70.0)
    z = _synthetic(truth)

    result = guess.fit(FREQS, list(z), fixed={"R0.r": 20.0})

    assert result.success
    assert result.params["R0.r"] == 20.0
    assert result.circuit.param_values()[0] == 20.0
    for name, expected in zip(truth.param_names(), truth.param_values()):
        assert result.params[name] == pytest.approx(expected, rel=1e-4)
    assert result.stderr is not None
    assert set(result.stderr) == set(truth.param_names())
    assert np.isnan(result.stderr["R0.r"])
    assert all(np.isfinite(e) for name, e in result.stderr.items() if name != "R0.r")


@pytest.mark.parametrize("fixed", [["R0.r"], "R0.r"])
def test_fit_fixed_names_hold_current_value(fixed: list[str] | str) -> None:
    """A name or list of names holds the circuit's value, the rest lower the cost."""
    truth = _make_randles(20.0, 150.0, 20e-6, 60.0)
    guess = _make_randles(30.0, 120.0, 1.5e-5, 70.0)
    z = _synthetic(truth)
    start = np.asarray(guess.residuals(guess.param_values(), FREQS, list(z)))

    result = guess.fit(FREQS, list(z), fixed=fixed)

    assert result.params["R0.r"] == 30.0
    assert result.cost < 0.5 * np.sum(start**2)


def test_fit_fixed_overrides_ml_guess() -> None:
    """The guess starts the free parameters, the fixed value is kept."""
    truth = fasteis.Circuit("sei_randles").with_named_values(
        {
            "R0.r": 100.0,
            "R1.r": 50.0,
            "CPE1.q": 1e-5,
            "CPE1.alpha": 0.9,
            "R2.r": 200.0,
            "W2.aw": 30.0,
            "CPE2.q": 1e-3,
            "CPE2.alpha": 0.8,
        }
    )
    z = _synthetic(truth)

    result = fasteis.Circuit("sei_randles").fit(FREQS, list(z), fixed={"R0.r": 100.0})

    assert result.params["R0.r"] == 100.0
    got = np.asarray(result.circuit.impedance(FREQS), dtype=np.complex128)
    np.testing.assert_allclose(got, z, rtol=1e-3)


METHODS = [
    "levenberg_marquardt",
    "particle_swarm",
    "nelder_mead",
    "differential_evolution",
    "simulated_annealing",
    "basin_hopping",
]

# time constants of 1e-4 s and 1e-1 s
FAST_FIRST = {"R0.r": 5.0, "R1.r": 10.0, "C1.c": 1e-5, "R2.r": 20.0, "C2.c": 5e-3}
SLOW_FIRST = {"R0.r": 5.0, "R1.r": 20.0, "C1.c": 5e-3, "R2.r": 10.0, "C2.c": 1e-5}


@pytest.mark.parametrize("method", METHODS)
def test_fit_returns_arcs_fastest_first(method: str) -> None:
    """Starting with the slow arc first, params, stderr and circuit are all reordered."""
    circuit = fasteis.Circuit("R0-(R1,C1)-(R2,C2)")
    fast_first = circuit.with_named_values(FAST_FIRST)
    z = _synthetic(fast_first)
    rng = np.random.default_rng(0)
    z = z * (1.0 + 0.01 * rng.standard_normal(z.shape))

    expected = fast_first.fit(FREQS, list(z))
    result = circuit.with_named_values(SLOW_FIRST).fit(FREQS, list(z), method=method, seed=1)

    assert result.params == pytest.approx(FAST_FIRST, rel=0.05)
    assert result.params == pytest.approx(expected.params, rel=1e-3)
    assert result.stderr == pytest.approx(expected.stderr, rel=1e-2)
    assert result.circuit.param_names() == circuit.param_names()
    values = dict(zip(result.circuit.param_names(), result.circuit.param_values()))
    assert values == result.params


def test_fit_leaves_arcs_with_a_fixed_parameter_in_place() -> None:
    """Sorting would report the held value under another name."""
    circuit = fasteis.Circuit("R0-(R1,C1)-(R2,C2)").with_named_values(SLOW_FIRST)
    z = _synthetic(circuit)

    result = circuit.fit(FREQS, list(z), fixed=["R1.r"])

    assert result.params["R1.r"] == SLOW_FIRST["R1.r"]
    assert result.params == pytest.approx(SLOW_FIRST, rel=1e-4)
    assert result.stderr is not None
    assert np.isnan(result.stderr["R1.r"])


def test_fit_fixed_list_rejects_circuit_without_values() -> None:
    """A list would hold a placeholder, so it needs a circuit with values."""
    circuit = fasteis.Circuit("R0-(R1,C1)")
    z = _synthetic(
        fasteis.Series([fasteis.R(10.0), fasteis.Parallel([fasteis.R(5.0), fasteis.C(1e-3)])])
    )
    with pytest.raises(ValueError, match="dict"):
        circuit.fit(FREQS, list(z), fixed=["R0.r"])


def test_fit_fixed_rejects_unknown_name() -> None:
    """Unknown names get a suggestion."""
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(ValueError, match='did you mean "R0.r"'):
        circuit.fit(FREQS, list(z), fixed={"R0.R": 20.0})


@pytest.mark.parametrize("value", [-1.0, 0.0, float("nan"), float("inf")])
def test_fit_fixed_rejects_out_of_bounds_value(value: float) -> None:
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(ValueError, match='"R0.r" = .* is outside its bounds'):
        circuit.fit(FREQS, list(z), fixed={"R0.r": value})


def test_fit_options_are_keyword_only() -> None:
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(TypeError):
        circuit.fit(FREQS, list(z), False)  # type: ignore[misc]


def test_fit_fixed_rejects_every_parameter_fixed() -> None:
    """Nothing left to fit."""
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(ValueError, match="no free parameters"):
        circuit.fit(FREQS, list(z), fixed=circuit.param_names())


@pytest.mark.parametrize("method", ["residuals", "jacobian"])
@pytest.mark.parametrize("n_params", [3, 5])
def test_residuals_and_jacobian_reject_wrong_param_count(method: str, n_params: int) -> None:
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(ValueError, match=f"expected 4 values, got {n_params}"):
        getattr(circuit, method)([1.0] * n_params, FREQS, list(z))


@pytest.mark.parametrize("method", ["residuals", "jacobian"])
def test_residuals_and_jacobian_weight_is_keyword_only(method: str) -> None:
    circuit = _make_randles(20.0, 150.0, 20e-6, 60.0)
    z = _synthetic(circuit)
    with pytest.raises(TypeError):
        getattr(circuit, method)(circuit.param_values(), FREQS, list(z), "modulus")
