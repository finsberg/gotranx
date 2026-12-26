"""What a module of a split model applied over one step, for the module on the other side.

When a model is split in two modules that are stepped separately, a flux that crosses the split,
such as the troponin flux `J_TRPN = trpnmax*dCaTRPN_dt`, is applied on both sides. The module
that owns `CaTRPN` moves it by its scheme's increment over the step, `CaTRPN_new - CaTRPN_old`.
If the other module is sent the derivative at one point in time instead, it removes a different
amount, and the difference accumulates over the steps. The applied increment,
`trpnmax*(CaTRPN_new - CaTRPN_old)/dt`, is exactly what the owning module moved, whatever its
scheme.

:func:`increment_expressions` gives, for each output, that expression; the code generators
print it as the function `missing_values_increment`, next to `missing_values`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import sympy

from . import atoms
from .ode import ODE


def _inexact(name: str, reason: str) -> ValueError:
    return ValueError(
        f"{name!r} has no exact increment: {reason}. Only an expression that is linear in "
        "the derivatives (d<state>_dt) of the module's own states, with coefficients that do "
        "not depend on its states, has one"
    )


def _depends_on(expr: sympy.Expr, symbols: set[sympy.Symbol]) -> bool:
    """Whether `expr` depends on any of `symbols`. A symbol that only appears in a term that
    sympy simplifies away (`0*x`) is not a dependency."""
    if not expr.free_symbols & symbols:
        return False
    return bool(sympy.simplify(expr).free_symbols & symbols)


def _is_zero(expr: sympy.Expr) -> bool:
    return expr == 0 or sympy.simplify(expr) == 0


def increment_expressions(
    ode: ODE,
    names: Sequence[str],
    old: Mapping[sympy.Symbol, sympy.Symbol],
    dt: sympy.Symbol,
) -> dict[str, sympy.Expr]:
    """The increment each output in `names` applied over the step from `t` to `t + dt`.

    Each output is evaluated at `(t + dt, states_new)`, with every derivative `dX_dt` of the
    ODE's own states replaced by the rate the step applied, `(X - old[X]) / dt`:

    - An output that is linear in those derivatives, with coefficients that do not depend on
      the ODE's states (e.g. `J = 0.07*dCaTRPN_dt`), becomes `0.07*(CaTRPN - CaTRPN_old)/dt`:
      the amount the step moved, whatever the scheme.
    - An output with no such derivative (e.g. a tension `Ta`, a state or a parameter) is its
      ordinary value at the new state, with time `t + dt`.
    - Any other output (`CaTRPN*dCaTRPN_dt`, `Max(dCaTRPN_dt, 0)`, `0.07*dCaTRPN_dt + k`) has no
      exact increment and raises a `ValueError` that names it.

    The coefficients are evaluated at `t + dt`, so the increment is exact only when they do not
    change with time. A coefficient that depends on `t` is accepted, but `k(t)*dX_dt` becomes
    `k(t + dt)*(X - old[X])/dt`, not the integral of `k(t)*dX_dt` over the step. (A coefficient
    of the missing variables is exact, as long as they are the values held over the step.)

    Parameters
    ----------
    ode : gotranx.ode.ODE
        The module that applies the step
    names : Sequence[str]
        The outputs: states, parameters, intermediates or state derivatives of `ode`
    old : Mapping[sympy.Symbol, sympy.Symbol]
        The symbol of each state's value before the step, by the state's symbol (its value
        after the step)
    dt : sympy.Symbol
        The time step

    Returns
    -------
    dict[str, sympy.Expr]
        The expression of each output, in the order of `names`, in terms of the new states
        (the ODE's own state symbols), the old states, `dt`, the time, the parameters and the
        missing variables. Intermediates are inlined.

    Raises
    ------
    ValueError
        If an output is not in `ode`, or has no exact increment
    """
    t = ode.t
    states = {s.symbol for s in ode.states}
    derivatives = {d.symbol: d for d in ode.state_derivatives}
    atoms_by_name: dict[str, atoms.Atom] = {
        a.name: a for a in (*ode.states, *ode.parameters, *ode.intermediates)
    }
    atoms_by_name.update({d.name: d for d in ode.state_derivatives})

    unknown = [name for name in names if name not in atoms_by_name]
    if unknown:
        raise ValueError(
            f"{', '.join(map(repr, unknown))} is not a state, parameter or expression of "
            f"{ode.name!r}"
        )

    # Inline the intermediates the outputs need, in dependency order, with time t + dt; the
    # derivative symbols stay
    intermediates = {x.symbol: x for x in ode.intermediates}
    needed: set[sympy.Symbol] = set()
    stack = [atoms_by_name[name].symbol for name in names]
    while stack:
        symbol = stack.pop()
        if symbol in intermediates and symbol not in needed:
            needed.add(symbol)
            stack.extend(intermediates[symbol].expr.free_symbols)
    inlined: dict[sympy.Symbol, sympy.Expr] = {t: t + dt}
    # The derivative symbols each one depends on, found from the symbols of each expression
    # rather than from the inlined expression, which may be large
    uses: dict[sympy.Symbol, set[sympy.Symbol]] = {d: {d} for d in derivatives}
    for x in ode.sorted_assignments(remove_unused=False):
        if x.symbol in needed:
            inlined[x.symbol] = x.expr.xreplace(inlined)
            uses[x.symbol] = set().union(*(uses.get(s, set()) for s in x.expr.free_symbols))

    applied_rate = {
        symbol: (d.state.symbol - old[d.state.symbol]) / dt
        for symbol, d in derivatives.items()
        if d.state.symbol in old
    }

    result: dict[str, sympy.Expr] = {}
    for name in names:
        atom = atoms_by_name[name]
        expr = inlined.get(atom.symbol, atom.symbol)
        present = uses.get(atom.symbol, set())
        if not present:
            result[name] = expr
            continue
        coefficients = {}
        for d in sorted(present, key=str):
            coefficients[d] = sympy.diff(expr, d)
            if _depends_on(coefficients[d], present):
                raise _inexact(name, f"it is not linear in {d}")
            if _depends_on(coefficients[d], states):
                raise _inexact(name, f"the coefficient of {d} depends on the states")
        # Also catches what the derivatives miss: a term without a derivative, and a
        # condition on a derivative (sympy differentiates a Piecewise branch by branch)
        if not _is_zero(expr - sum(c * d for d, c in coefficients.items())):
            raise _inexact(name, "it is not a sum of derivatives times coefficients")
        missing = [str(d) for d in present if d not in applied_rate]
        if missing:
            raise ValueError(f"No old state for {', '.join(sorted(missing))} (needed by {name!r})")
        result[name] = expr.xreplace({d: applied_rate[d] for d in present})
    return result
