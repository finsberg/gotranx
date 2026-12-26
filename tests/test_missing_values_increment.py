"""`missing_values_increment`: what a module of a split model applied over one step.

Split at `cai`, the toy composition (tests/compose_files/toy_recipe.toml) sends EP the troponin
flux `J = 0.07*dCaTRPN_dt`. The mechanics module moves `CaTRPN` by its scheme's increment, so the
flux EP must remove is `0.07*(CaTRPN_new - CaTRPN_old)/dt`, not the derivative at one point in
time. `missing_values_increment` returns that; an output without a derivative (the tension `Ta`)
is its value at `(t + dt, states_new)`.
"""

import ctypes
import inspect
from pathlib import Path

import numpy
import pytest
import sympy
from compilers import CXX_FLAGS
from conftest import only, rest

import gotranx
from gotranx.cli import gotran2c, gotran2cpp, gotran2cuda, gotran2py, gotran2ufl
from gotranx.codegen import CFormat
from gotranx.increments import increment_expressions
from gotranx.load import ode_from_string
from gotranx.schemes import Scheme

HERE = Path(__file__).parent
RECIPE = HERE / "compose_files" / "toy_recipe.toml"
SCHEMES = [
    Scheme.rush_larsen,
    Scheme.rush_larsen_2,
    Scheme.generalized_rush_larsen,
    Scheme.conservative_rush_larsen,
    Scheme.explicit_euler,
]
OUTPUTS = {"J": 0, "Ta": 1}
CAI = 0.002  # mM: 2 uM, so that troponin binds calcium during the step
T = 3.0
DT = 0.5


@pytest.fixture(scope="module")
def split() -> gotranx.ODE:
    return gotranx.compose(RECIPE).split("mechanics", inputs=["cai"], outputs=["J", "Ta"])


@pytest.fixture(scope="module")
def mechanics(split) -> gotranx.ODE:
    return only(split, "mechanics")


@pytest.fixture(scope="module")
def ep(split) -> gotranx.ODE:
    return rest(split, "mechanics")


def module(code: str) -> dict:
    namespace: dict = {}
    exec(code, namespace)
    return namespace


@pytest.fixture(scope="module")
def python(mechanics) -> dict:
    return module(
        gotran2py.get_code(
            mechanics,
            scheme=SCHEMES,
            missing_values=OUTPUTS,
            missing_values_increment=True,
        )
    )


def one_step(python: dict, scheme: Scheme):
    """The mechanics module's states before and after one step of `scheme`, and its arguments"""
    old = python["init_state_values"]()
    p = python["init_parameter_values"]()
    mv = numpy.array([CAI])
    new = python[scheme.value](old, T, DT, p, mv)
    return old, new, p, mv


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.value)
def test_increment_is_exact_for_every_scheme(python, scheme):
    old, new, p, mv = one_step(python, scheme)
    i = python["state_index"]("CaTRPN")
    assert new[i] != old[i]
    increment = python["missing_values_increment"](old, new, T, DT, p, mv)
    numpy.testing.assert_allclose(
        increment[OUTPUTS["J"]], 0.07 * (new[i] - old[i]) / DT, rtol=1e-14, atol=0
    )


def test_algebraic_output_passes_through(python):
    old, new, p, mv = one_step(python, Scheme.rush_larsen)
    increment = python["missing_values_increment"](old, new, T, DT, p, mv)
    expected = python["missing_values"](T + DT, new, p, mv)
    assert increment[OUTPUTS["Ta"]] == expected[OUTPUTS["Ta"]]


INEXACT = """
parameters(k=2.0)
states(CaTRPN=0.3)
dCaTRPN_dt = -k*CaTRPN
J = CaTRPN*dCaTRPN_dt
"""


def test_inexact_output_is_refused():
    ode = ode_from_string(INEXACT, name="inexact")
    with pytest.raises(ValueError, match="'J'"):
        gotran2py.get_code(ode, missing_values={"J": 0}, missing_values_increment=True)


@pytest.mark.parametrize(
    "expression, exact",
    [
        ("0.07*dx_dt", True),
        ("k*(dx_dt + 2*dy_dt)/c", True),
        ("dx_dt*(1 + 0*x)", True),
        ("Conditional(Gt(t, 1), dx_dt, 2*dx_dt)", True),
        ("x*dx_dt", False),
        ("dx_dt*dy_dt", False),
        ("dx_dt**2", False),
        ("0.07*dx_dt + k", False),
        ("0.07*dx_dt + x", False),
        ("Max(dx_dt, 0)", False),
        ("abs(dx_dt)", False),
        ("exp(dx_dt)", False),
        ("Conditional(Gt(x, 1), dx_dt, 0)", False),
        ("Conditional(Gt(dx_dt, 0), dx_dt, 0)", False),
    ],
)
def test_which_outputs_have_an_exact_increment(expression, exact):
    ode = ode_from_string(
        f"""
        parameters(k=2.0, c=3.0)
        states(x=0.3, y=0.1)
        dx_dt = -k*x
        dy_dt = k*x - y
        out = {expression}
        """,
        name="exactness",
    )
    old = {s.symbol: sympy.Symbol(f"{s.name}_old", real=True) for s in ode.states}
    dt = sympy.Symbol("dt")
    if exact:
        (expr,) = increment_expressions(ode, ["out"], old, dt).values()
        derivatives = {d.symbol for d in ode.state_derivatives}
        assert not expr.free_symbols & derivatives
    else:
        with pytest.raises(ValueError, match="'out' has no exact increment"):
            increment_expressions(ode, ["out"], old, dt)


def test_increment_expressions():
    ode = ode_from_string(
        """
        parameters(k=2.0, c=3.0)
        states(x=0.3)
        dx_dt = -k*x
        a = c*t
        flux = a*dx_dt
        tension = c*x + t
        """,
        name="expressions",
    )
    (state,) = ode.states
    x = state.symbol
    c = next(p.symbol for p in ode.parameters if p.name == "c")
    x_old, dt = sympy.Symbol("x_old"), sympy.Symbol("dt")
    exprs = increment_expressions(ode, ["flux", "tension", "dx_dt", "x", "k"], {x: x_old}, dt)
    assert list(exprs) == ["flux", "tension", "dx_dt", "x", "k"]
    # Everything is evaluated at (t + dt, states_new)
    assert sympy.simplify(exprs["flux"] - c * (ode.t + dt) * (x - x_old) / dt) == 0
    assert sympy.simplify(exprs["tension"] - (c * x + ode.t + dt)) == 0
    assert sympy.simplify(exprs["dx_dt"] - (x - x_old) / dt) == 0
    assert exprs["x"] == x
    assert exprs["k"] == next(p.symbol for p in ode.parameters if p.name == "k")


def test_unknown_output_is_refused(mechanics):
    with pytest.raises(ValueError, match="'nope'"):
        increment_expressions(mechanics, ["nope"], {}, sympy.Symbol("dt"))


def test_code_skips_names_not_in_the_module(mechanics):
    """As `missing_values` does, e.g. an output of a third module in EP's `missing_variables`:
    its value stays zero"""
    values = {"J": 0, "other": 1, "Ta": 2}
    python = module(
        gotran2py.get_code(
            mechanics,
            scheme=[Scheme.rush_larsen],
            missing_values=values,
            missing_values_increment=True,
        )
    )
    old, new, p, mv = one_step(python, Scheme.rush_larsen)
    increment = python["missing_values_increment"](old, new, T, DT, p, mv)
    expected = python["missing_values"](T + DT, new, p, mv)
    assert increment[values["other"]] == expected[values["other"]] == 0
    assert increment[values["Ta"]] == expected[values["Ta"]]
    i = python["state_index"]("CaTRPN")
    numpy.testing.assert_allclose(increment[values["J"]], 0.07 * (new[i] - old[i]) / DT, rtol=1e-14)


@pytest.mark.parametrize("backend", [gotran2py, gotran2c, gotran2cpp, gotran2cuda, gotran2ufl])
def test_requires_missing_values(mechanics, backend):
    with pytest.raises(ValueError, match="missing_values"):
        backend.get_code(mechanics, missing_values_increment=True)


@pytest.mark.parametrize("backend", [gotran2py, gotran2c, gotran2cpp, gotran2cuda, gotran2ufl])
def test_code_is_unchanged_without_the_flag(mechanics, backend):
    code = backend.get_code(mechanics, missing_values=OUTPUTS)
    assert code == backend.get_code(
        mechanics, missing_values=OUTPUTS, missing_values_increment=False
    )
    assert "missing_values_increment" not in code


def test_python_signature(python):
    assert list(inspect.signature(python["missing_values_increment"]).parameters) == [
        "states_old",
        "states_new",
        "t",
        "dt",
        "parameters",
        "missing_variables",
    ]


def test_python_without_missing_variables():
    ode = ode_from_string(INEXACT.replace("CaTRPN*dCaTRPN_dt", "0.5*dCaTRPN_dt"), name="plain")
    code = module(
        gotran2py.get_code(
            ode, scheme=[Scheme.rush_larsen], missing_values={"J": 0}, missing_values_increment=True
        )
    )
    old = code["init_state_values"]()
    p = code["init_parameter_values"]()
    new = code["rush_larsen"](old, 0.0, 0.1, p)
    increment = code["missing_values_increment"](old, new, 0.0, 0.1, p)
    numpy.testing.assert_allclose(increment[0], 0.5 * (new[0] - old[0]) / 0.1, rtol=1e-14)


def test_python_many_cells(python):
    """States `(num_states, n_cells)` give values `(num_outputs, n_cells)`, as missing_values"""
    old = python["init_state_values"]()
    old = numpy.outer(old, [1.0, 1.1, 1.2])
    p = python["init_parameter_values"]()
    mv = numpy.array([CAI])
    new = python["rush_larsen"](old, T, DT, p, mv)
    increment = python["missing_values_increment"](old, new, T, DT, p, mv)
    assert increment.shape == (2, 3)
    i = python["state_index"]("CaTRPN")
    numpy.testing.assert_allclose(increment[0], 0.07 * (new[i] - old[i]) / DT, rtol=1e-14)


def ptr(array: numpy.ndarray):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def test_c_backend_compiles_and_agrees(mechanics, python, c_compiler, tmp_path):
    code = gotran2c.get_code(
        mechanics, missing_values=OUTPUTS, missing_values_increment=True, format=CFormat.none
    )
    assert "void missing_values_increment(" in code
    source = tmp_path / "model.c"
    source.write_text(code)
    lib = ctypes.CDLL(str(c_compiler.shared_library(source)))
    old, new, p, mv = one_step(python, Scheme.generalized_rush_larsen)
    old, new, p, mv = (numpy.ascontiguousarray(a, dtype=float) for a in (old, new, p, mv))
    out = numpy.zeros(len(OUTPUTS))
    lib.missing_values_increment.restype = None
    lib.missing_values_increment(
        ptr(old), ptr(new), ctypes.c_double(T), ctypes.c_double(DT), ptr(p), ptr(out), ptr(mv)
    )
    expected = python["missing_values_increment"](old, new, T, DT, p, mv)
    numpy.testing.assert_allclose(out, expected, rtol=1e-14, atol=0)


def test_cpp_compiles(mechanics, cxx_compiler, tmp_path):
    code = gotran2cpp.get_code(
        mechanics, missing_values=OUTPUTS, missing_values_increment=True, format=CFormat.none
    )
    assert "inline void missing_values_increment(" in code
    (tmp_path / "model.hpp").write_text(code)
    source = tmp_path / "model.cpp"
    source.write_text('#include "model.hpp"\n')
    assert CXX_FLAGS[0] in cxx_compiler.flags
    cxx_compiler.shared_library(source)


def test_cuda_kernel_agrees_with_python(mechanics, python, cxx_compiler, tmp_path):
    """The kernel, run on the CPU through cuda_emulation.h, on cells stored state-major"""
    code = gotran2cuda.get_code(
        mechanics, missing_values=OUTPUTS, missing_values_increment=True, format=CFormat.none
    )
    assert "__global__ void missing_values_increment(" in code
    ns = mechanics.name
    (tmp_path / "model.cuh").write_text(code)
    source = tmp_path / "model.cpp"
    source.write_text(
        "\n".join(
            [
                '#include "cuda_emulation.h"',
                '#include "model.cuh"',
                'extern "C" void run(const double* o, const double* s, double t, double dt, '
                "const double* p, double* v, const double* m, long long n) "
                f"{{ gotranx_launch(n, 1, [&] {{ {ns}::missing_values_increment"
                "(o, s, t, dt, p, v, m, n); }); }",
            ]
        )
        + "\n"
    )
    compiler = cxx_compiler.with_flags("-I", str(HERE), "-Wno-unused-function")
    lib = ctypes.CDLL(str(compiler.shared_library(source)))
    lib.run.restype = None
    n_cells = 3
    old = numpy.outer(python["init_state_values"](), [1.0, 1.1, 1.2])
    p = python["init_parameter_values"]()
    mv = numpy.full((1, n_cells), CAI)
    new = python["rush_larsen"](old, T, DT, p, mv)
    old, new, p, mv = (numpy.ascontiguousarray(a, dtype=float) for a in (old, new, p, mv))
    out = numpy.zeros((len(OUTPUTS), n_cells))
    lib.run(
        ptr(old),
        ptr(new),
        ctypes.c_double(T),
        ctypes.c_double(DT),
        ptr(p),
        ptr(out),
        ptr(mv),
        ctypes.c_longlong(n_cells),
    )
    expected = python["missing_values_increment"](old, new, T, DT, p, mv)
    numpy.testing.assert_allclose(out, expected, rtol=1e-14, atol=0)


def test_ufl_agrees_with_python(mechanics, python):
    pytest.importorskip("ufl")
    code = module(
        gotran2ufl.get_code(mechanics, missing_values=OUTPUTS, missing_values_increment=True)
    )
    old, new, p, mv = one_step(python, Scheme.rush_larsen)
    values = code["missing_values_increment"](
        [float(x) for x in old],
        [float(x) for x in new],
        T,
        DT,
        [float(x) for x in p],
        [float(x) for x in mv],
    )
    expected = python["missing_values_increment"](old, new, T, DT, p, mv)
    numpy.testing.assert_allclose([float(v) for v in values], expected, rtol=1e-14, atol=0)


EXCHANGES = 50
DT_EP = 0.1
EP_STEPS = 10  # EP steps per mechanics step


def simulate(split, exchange: str, ep_scheme: Scheme = Scheme.rush_larsen) -> dict:
    """The toy split stepped for `EXCHANGES` exchanges, with the flux sent as `exchange`
    ("increment" or "derivative"). Per exchange: what troponin bound (`0.07*dCaTRPN`), what EP
    was sent (`J*dt_mech`), and EP's own sum of its other sources (`dt_ep*(release - k_up*cai)`
    at the states it stepped from); and `cai + 0.07*CaTRPN` before the first and after each.

    The mechanics module (`rush_larsen`) steps first, from the calcium EP last sent; EP then
    steps `EP_STEPS` times with `ep_scheme` and the flux the mechanics module sent held (the
    order of the paper's experiment).
    """
    mechanics, ep = only(split, "mechanics"), rest(split, "mechanics")
    m = module(
        gotran2py.get_code(
            mechanics,
            scheme=[Scheme.rush_larsen],
            missing_values=ep.missing_variables,
            missing_values_increment=True,
        )
    )
    e = module(
        gotran2py.get_code(ep, scheme=[ep_scheme], missing_values=mechanics.missing_variables)
    )
    y_m, p_m = m["init_state_values"](), m["init_parameter_values"]()
    y_e, p_e = e["init_state_values"](), e["init_parameter_values"]()
    i, c = m["state_index"]("CaTRPN"), e["state_index"]("cai")
    j = ep.missing_variables["J"]
    dt_mech = EP_STEPS * DT_EP
    flux = numpy.zeros(len(ep.missing_variables))
    no_flux = numpy.zeros_like(flux)
    out: dict[str, list[float]] = {"bound": [], "sent": [], "sources": []}
    out["total"] = [y_e[c] + 0.07 * y_m[i]]
    t = 0.0
    for _ in range(EXCHANGES):
        cai = e["missing_values"](t, y_e, p_e, flux)
        old = y_m.copy()
        y_m = m["rush_larsen"](y_m, t, dt_mech, p_m, cai)
        if exchange == "increment":
            flux = m["missing_values_increment"](old, y_m, t, dt_mech, p_m, cai)
        else:
            flux = m["missing_values"](t + dt_mech, y_m, p_m, cai)
        sources = 0.0
        for k in range(EP_STEPS):
            sources += DT_EP * e["rhs"](t + k * DT_EP, y_e, p_e, no_flux)[c]
            y_e = e[ep_scheme.value](y_e, t + k * DT_EP, DT_EP, p_e, flux)
        out["bound"].append(0.07 * (y_m[i] - old[i]))
        out["sent"].append(flux[j] * dt_mech)
        out["sources"].append(sources)
        out["total"].append(y_e[c] + 0.07 * y_m[i])
        t += dt_mech
    return {key: numpy.array(value) for key, value in out.items()}


def mismatch(split, exchange: str) -> numpy.ndarray:
    """The cumulative `J*dt_mech - 0.07*dCaTRPN` after each exchange, in units of the total
    `0.07*|dCaTRPN|` moved: what EP was sent minus what troponin bound."""
    run = simulate(split, exchange)
    return numpy.cumsum(run["sent"] - run["bound"]) / numpy.sum(numpy.abs(run["bound"]))


def test_split_exchange_is_exact(split):
    increment = mismatch(split, "increment")
    assert numpy.max(numpy.abs(increment)) < 1e-12
    derivative = mismatch(split, "derivative")
    magnitude = numpy.abs(derivative)
    assert numpy.all(numpy.diff(magnitude) > 0)
    assert magnitude[-1] > 1e-3


def total_error(split, exchange: str) -> float:
    """With EP on forward Euler, which removes exactly `J*dt_mech` per exchange: the change in
    `cai + 0.07*CaTRPN` over the run minus EP's own sum of its other sources, in units of the
    sum of the magnitudes of everything that moved `cai` or `CaTRPN`."""
    run = simulate(split, exchange, ep_scheme=Scheme.explicit_euler)
    change = run["total"][-1] - run["total"][0]
    scale = numpy.sum(numpy.abs(run["sources"])) + numpy.sum(numpy.abs(run["bound"]))
    return (change - numpy.sum(run["sources"])) / scale


def test_split_total_conserved_with_exact_receiver(split):
    # Increment exchange: the total moves only by EP's other sources, to round-off
    assert abs(total_error(split, "increment")) < 1e-13
    # Derivative exchange: calcium is created or lost at the split
    assert abs(total_error(split, "derivative")) > 1e-3
