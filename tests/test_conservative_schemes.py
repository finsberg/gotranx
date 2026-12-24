"""The shared-rate (conservative) Rush-Larsen schemes (finsberg/gotranx#322): each
conservation group is updated with one rate, the smallest diagonal Jacobian entry of
its members, so the group's sum is conserved exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy

import gotranx
from gotranx import schemes
from gotranx.codegen.python import Format
from gotranx.schemes import Scheme

HERE = Path(__file__).parent
ODEFILES = HERE / "odefiles"
GOLDEN = HERE / "data" / "golden"
CHAIN = ["C1", "C2", "C3", "I", "O"]


def _model(ode, scheme, **kwargs) -> dict:
    code = gotranx.cli.gotran2py.get_code(ode, scheme=[scheme], **kwargs)
    ns: dict = {}
    exec(compile(code, "<generated>", "exec"), ns)
    return ns


def _run(step, y0, p, T, dt, *extra):
    y, t = np.array(y0, dtype=float), 0.0
    for _ in range(round(T / dt)):
        y = step(y, t, dt, p, *extra)
        t += dt
    return y


def _rates(errors):
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


def _reference(rhs, y0, p, T):
    from scipy.integrate import solve_ivp

    sol = solve_ivp(
        lambda t, y: rhs(t, y, p),
        (0.0, T),
        np.array(y0, dtype=float),
        method="Radau",
        rtol=1e-12,
        atol=1e-14,
    )
    return sol.y[:, -1]


@pytest.fixture(scope="module")
def chain():
    return gotranx.load_ode(ODEFILES / "markov_chain.ode")


def _chain_index(ns) -> list[int]:
    return [ns["state_index"](name) for name in CHAIN]


def _max_drift(ns, scheme, dt, steps, every=1000, parameters=None):
    step = ns[scheme]
    y = ns["init_state_values"]()
    p = ns["init_parameter_values"]() if parameters is None else parameters
    index = _chain_index(ns)
    total0 = y[index].sum()
    drift, t = 0.0, 0.0
    for n in range(steps):
        y = step(y, t, dt, p)
        t += dt
        if (n + 1) % every == 0:
            drift = max(drift, abs(y[index].sum() - total0))
    return drift, y


@pytest.mark.parametrize("stem", ["markov_chain", "beeler_reuter_1977"])
def test_rush_larsen_output_is_unchanged(stem):
    ode = gotranx.load_ode(ODEFILES / f"{stem}.ode")
    code = gotranx.cli.gotran2py.get_code(ode, scheme=[Scheme.rush_larsen], format=Format.none)
    assert code == (GOLDEN / f"rush_larsen_{stem}.txt").read_text()


def test_without_groups_it_is_rush_larsen():
    ode = gotranx.load_ode(ODEFILES / "beeler_reuter_1977.ode")
    dt = sympy.Symbol("dt")
    assert schemes.conservative_rush_larsen(ode, dt) == schemes.rush_larsen(ode, dt)


def test_group_sum_is_conserved_order_1(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    drift, _ = _max_drift(ns, "conservative_rush_larsen", 0.01, 100_000)
    assert drift <= 1e-12
    control = _model(chain, Scheme.rush_larsen)
    control_drift, _ = _max_drift(control, "rush_larsen", 0.01, 100_000)
    assert control_drift > 1e-6


@pytest.mark.parametrize("dt", [1.0, 10.0, 100.0])
def test_stiff_chain_is_bounded_and_positive_order_1(chain, dt):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    step, index = ns["conservative_rush_larsen"], _chain_index(ns)
    y, p, t = ns["init_state_values"](), ns["init_parameter_values"](), 0.0
    for _ in range(1000):
        y = step(y, t, dt, p)
        t += dt
        assert np.all(np.isfinite(y))
        assert np.all(y[index] >= -1e-14) and np.all(y[index] <= 1 + 1e-14)


def _errors(ns, scheme, dts, k=1.0, T=5.0):
    y0, p = ns["init_state_values"](), ns["init_parameter_values"]()
    p[ns["parameter_index"]("k")] = k
    reference = _reference(ns["rhs"], y0, p, T)
    index = _chain_index(ns)
    return [np.max(np.abs(_run(ns[scheme], y0, p, T, dt) - reference)[index]) for dt in dts]


def test_order_1(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    errors = _errors(ns, "conservative_rush_larsen", [0.04, 0.02, 0.01, 0.005])
    assert np.all(_rates(errors) >= 0.9), errors


def test_as_accurate_as_rush_larsen_order_1(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    control = _model(chain, Scheme.rush_larsen)
    (error,) = _errors(ns, "conservative_rush_larsen", [0.01])
    (rl_error,) = _errors(control, "rush_larsen", [0.01])
    assert error <= 1.5 * rl_error, (error, rl_error)


def test_all_zero_group_is_left_alone(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    y, p = np.zeros_like(ns["init_state_values"]()), ns["init_parameter_values"]()
    y[ns["state_index"]("x")] = 0.5
    y_next = ns["conservative_rush_larsen"](y, 0.0, 0.1, p)
    assert np.all(np.isfinite(y_next))
    assert np.all(y_next[_chain_index(ns)] == 0.0)


def test_vanishing_rates_are_the_identity(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen)
    y, p = ns["init_state_values"](), ns["init_parameter_values"]()
    p[ns["parameter_index"]("k")] = 0.0
    y_next = ns["conservative_rush_larsen"](y, 0.0, 1.0, p)
    index = _chain_index(ns)
    assert np.all(np.isfinite(y_next))
    assert np.array_equal(y_next[index], y[index])


def test_generated_names_do_not_collide():
    text = (ODEFILES / "markov_chain.ode").read_text()
    text = text.replace("tau_x=5.0)", "tau_x=5.0, _conservation_factor_0=2.0)")
    ns = _model(gotranx.load.ode_from_string(text), Scheme.conservative_rush_larsen)
    drift, _ = _max_drift(ns, "conservative_rush_larsen", 0.01, 100, every=1)
    assert drift <= 1e-12


ABSORBING = """
parameters(a=1.0, b=0.5, c=0.2)
states("trap", A=1.0, B=0.0, T=0.0)
expressions("trap")
dA_dt = -a*A + b*B
dB_dt = a*A - b*B - c*B
dT_dt = c*B
"""


def test_absorbing_member_gets_the_shared_update():
    ns = _model(gotranx.load.ode_from_string(ABSORBING), Scheme.conservative_rush_larsen)
    y = _run(
        ns["conservative_rush_larsen"],
        ns["init_state_values"](),
        ns["init_parameter_values"](),
        10_000.0,
        1.0,
    )
    assert abs(y.sum() - 1.0) <= 1e-12
    assert y[ns["state_index"]("T")] > 0.99


def test_listed():
    assert "conservative_rush_larsen" in schemes.list_schemes()
    assert schemes.get_scheme("conservative_rush_larsen").__name__ == "conservative_rush_larsen"


# Order 2


@pytest.mark.parametrize("stem", ["markov_chain", "beeler_reuter_1977"])
def test_rush_larsen_2_output_is_unchanged(stem):
    ode = gotranx.load_ode(ODEFILES / f"{stem}.ode")
    code = gotranx.cli.gotran2py.get_code(ode, scheme=[Scheme.rush_larsen_2], format=Format.none)
    assert code == (GOLDEN / f"rush_larsen_2_{stem}.txt").read_text()


def test_without_groups_it_is_rush_larsen_2():
    ode = gotranx.load_ode(ODEFILES / "beeler_reuter_1977.ode")
    dt = sympy.Symbol("dt")
    assert schemes.conservative_rush_larsen_2(ode, dt) == schemes.rush_larsen_2(ode, dt)


def test_group_sum_is_conserved_order_2(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen_2)
    drift, _ = _max_drift(ns, "conservative_rush_larsen_2", 0.01, 100_000)
    assert drift <= 1e-12
    control = _model(chain, Scheme.rush_larsen_2)
    control_drift, _ = _max_drift(control, "rush_larsen_2", 0.01, 100_000)
    assert control_drift > 1e-6


@pytest.mark.parametrize("dt", [1.0, 10.0, 100.0])
def test_stiff_chain_is_bounded_and_positive_order_2(chain, dt):
    ns = _model(chain, Scheme.conservative_rush_larsen_2)
    step, index = ns["conservative_rush_larsen_2"], _chain_index(ns)
    y, p, t = ns["init_state_values"](), ns["init_parameter_values"](), 0.0
    for _ in range(1000):
        y = step(y, t, dt, p)
        t += dt
        assert np.all(np.isfinite(y))
        assert np.all(y[index] >= -1e-14) and np.all(y[index] <= 1 + 1e-14)


def test_order_2(chain):
    # At k = 1, rush_larsen_2 itself reaches only 1.2-1.3 on this grid
    ns = _model(chain, Scheme.conservative_rush_larsen_2)
    errors = _errors(ns, "conservative_rush_larsen_2", [0.04, 0.02, 0.01, 0.005], k=0.01)
    assert np.all(_rates(errors) >= 1.8), errors


def test_as_accurate_as_rush_larsen_2(chain):
    ns = _model(chain, Scheme.conservative_rush_larsen_2)
    control = _model(chain, Scheme.rush_larsen_2)
    (error,) = _errors(ns, "conservative_rush_larsen_2", [0.01])
    (rl2_error,) = _errors(control, "rush_larsen_2", [0.01])
    assert error <= 1.5 * rl2_error, (error, rl2_error)


def _random_chain(rng) -> tuple[str, list[str]]:
    """A conservative chain with constant rates on a random connected set of edges."""
    n = int(rng.integers(2, 10))
    names = [f"S{i}" for i in range(n)]
    edges = {(i, int(rng.integers(0, i))) for i in range(1, n)}  # a spanning tree
    for _ in range(int(rng.integers(0, n))):
        i, j = (int(v) for v in rng.choice(n, 2, replace=False))
        edges.add((max(i, j), min(i, j)))
    parameters, fluxes = [], []
    derivative: dict[str, list[str]] = {name: [] for name in names}
    for e, (i, j) in enumerate(sorted(edges)):
        forward, backward = np.exp(rng.uniform(-6, 6, size=2))
        parameters += [f"kf{e}={float(forward)!r}", f"kb{e}={float(backward)!r}"]
        fluxes.append(f"J{e} = kf{e}*{names[i]} - kb{e}*{names[j]}")
        derivative[names[i]].append(f"- J{e}")
        derivative[names[j]].append(f"+ J{e}")
    start = rng.uniform(0, 1, size=n)
    start /= start.sum()
    states = ", ".join(f"{name}={float(value)!r}" for name, value in zip(names, start))
    text = "\n".join(
        [
            f"parameters({', '.join(parameters)})",
            f'states("chain", {states})',
            'expressions("chain")',
        ]
        + fluxes
        + [f"d{name}_dt = 0 {' '.join(terms)}" for name, terms in derivative.items()]
    )
    return text, names


@pytest.mark.parametrize(
    "scheme", [Scheme.conservative_rush_larsen, Scheme.conservative_rush_larsen_2]
)
def test_random_chains_conserve_and_stay_nonnegative(scheme):
    rng = np.random.default_rng(20261224)
    for _ in range(30):
        text, names = _random_chain(rng)
        ode = gotranx.load.ode_from_string(text)
        assert gotranx.linearization.conservation_groups(ode) == [sorted(names)]
        ns = _model(ode, scheme)
        p = ns["init_parameter_values"]()
        for h in [1e-3, 1.0, 1e3]:
            y = ns["init_state_values"]()
            for _ in range(50):
                y = ns[scheme.value](y, 0.0, h, p)
            assert np.all(np.isfinite(y)), (text, h)
            assert abs(y.sum() - 1.0) <= 1e-12, (text, h)
            assert np.all(y >= -1e-14), (text, h, y)
