from __future__ import annotations

import typing

import itertools
import random

import sympy
from structlog import get_logger

from . import atoms
from .ode import ODE

logger = get_logger()

__all__ = ["check_conservation_groups", "conservation_groups", "diagonal_jacobian", "gating_states"]


def _tangent_sweep(assignments, seed: sympy.Symbol) -> dict[sympy.Symbol, sympy.Expr]:
    """Forward-mode derivative of every assignment with respect to ``seed``.

    Returns the tangent of ``seed`` (one) and of every assignment symbol, in
    terms of the model's own symbols (intermediates are not expanded).
    """
    tangent: dict[sympy.Symbol, sympy.Expr] = {seed: sympy.Integer(1)}
    for assignment in assignments:
        derivative = sympy.Integer(0)
        for symbol in assignment.expr.free_symbols:
            s = tangent.get(symbol)
            if s is None or s == 0:
                # This symbol carries no dependence on `seed`.
                continue
            derivative += sympy.diff(assignment.expr, symbol) * s
        tangent[assignment.symbol] = derivative
    return tangent


def diagonal_jacobian(ode: ODE, remove_unused: bool = False) -> dict[str, sympy.Expr]:
    r"""Compute :math:`\partial f_i / \partial y_i` for every state.

    This is the diagonal of the Jacobian of the full right-hand side, which is
    the quantity the generalized Rush-Larsen method is defined in terms of. It
    differentiates *through* intermediate assignments, so it does not depend on
    whether the model author named a subexpression.

    Implemented as forward-mode automatic differentiation: one tangent sweep per
    state over the topologically sorted assignments, seeded at that state.

    Parameters
    ----------
    ode : gotranx.ode.ODE
        The ODE
    remove_unused : bool, optional
        Sweep only the assignments the state derivatives depend on, by default
        False. Should match the value passed to ``ode.sorted_assignments`` by
        the caller.

    Returns
    -------
    dict[str, sympy.Expr]
        Mapping from state *name* to its diagonal Jacobian entry. Every state of
        the ODE is present; an entry may be zero, which means the derivative
        genuinely does not depend on its own state.
    """
    assignments = ode.sorted_assignments(remove_unused=remove_unused)
    derivative_symbol = {
        a.state.name: a.symbol for a in assignments if isinstance(a, atoms.StateDerivative)
    }
    jacobian: dict[str, sympy.Expr] = {}
    for state in ode.states:
        tangent = _tangent_sweep(assignments, state.symbol)
        symbol = derivative_symbol.get(state.name)
        if symbol is not None:
            jacobian[state.name] = tangent[symbol]
        # `check_components` guarantees every state has a matching
        # `StateDerivative`. Enforce the docstring's promise anyway: a caller
        # indexing this dict by state name should get a defined zero, not a
        # bare `KeyError`.
        jacobian.setdefault(state.name, sympy.Integer(0))
    logger.debug(
        "Computed diagonal Jacobian",
        num_states=len(jacobian),
        num_nonzero=sum(1 for v in jacobian.values() if not v.is_zero),
    )
    return jacobian


def _dependency_cone(root: sympy.Symbol, by_symbol: dict) -> set[sympy.Symbol]:
    """``root`` and every assignment symbol it depends on, transitively."""
    cone = {root}
    stack = [root]
    while stack:
        assignment = by_symbol.get(stack.pop())
        if assignment is None:
            continue
        for symbol in assignment.expr.free_symbols:
            if symbol not in cone:
                cone.add(symbol)
                stack.append(symbol)
    return cone


def gating_states(ode: ODE, remove_unused: bool = False) -> list[str]:
    r"""The states whose right-hand side is affine in the state itself.

    These are the states the classic Rush-Larsen method integrates
    exponentially: :math:`f_i = a_i y_i + b_i` with :math:`a_i \ne 0` and
    :math:`a_i`, :math:`b_i` independent of :math:`y_i` (e.g. a
    Hodgkin-Huxley gate :math:`(m_\infty - m)/\tau_m`). A state qualifies when

    * its diagonal Jacobian entry :math:`a_i` is not zero,
    * :math:`\partial a_i / \partial y_i` is structurally zero, and
    * no conditional that :math:`f_i` depends on has a condition that depends
      on :math:`y_i` (differentiation ignores conditions, so a branch switch
      on :math:`y_i` would otherwise go unnoticed).

    Anything that cannot be shown to satisfy these is not gating.

    Parameters
    ----------
    ode : gotranx.ode.ODE
        The ODE
    remove_unused : bool, optional
        Passed on to ``ode.sorted_assignments``, by default False

    Returns
    -------
    list[str]
        The names of the gating states, in ``ode.states`` order
    """
    analysis = _affine_analysis(ode, remove_unused)
    gating = [name for name, (_, a, affine) in analysis.items() if affine and not a.is_zero]
    logger.debug("Detected gating states", gating_states=gating)
    return gating


def _directional(expr: sympy.Expr, tangent: dict[sympy.Symbol, sympy.Expr]) -> sympy.Expr:
    """The derivative of ``expr`` along ``tangent`` (one ``_tangent_sweep``)."""
    derivative = sympy.Integer(0)
    for symbol in expr.free_symbols:
        s = tangent.get(symbol)
        if s is None or s == 0:
            continue
        derivative += sympy.diff(expr, symbol) * s
    return derivative


def _affine_analysis(
    ode: ODE, remove_unused: bool
) -> dict[str, tuple[dict[sympy.Symbol, sympy.Expr], sympy.Expr, bool]]:
    """Per state, in ``ode.states`` order: its tangent sweep, its diagonal
    Jacobian entry :math:`a_i`, and whether its derivative is affine in the
    state itself (:math:`a_i` independent of :math:`y_i`, and no condition the
    derivative depends on branches on :math:`y_i`). :math:`a_i` may be zero."""
    assignments = ode.sorted_assignments(remove_unused=remove_unused)
    by_symbol = {a.symbol: a for a in assignments}
    derivative_of = {a.state.name: a for a in assignments if isinstance(a, atoms.StateDerivative)}
    result = {}
    for state in ode.states:
        derivative = derivative_of.get(state.name)
        if derivative is None:
            continue
        tangent = _tangent_sweep(assignments, state.symbol)
        a = tangent[derivative.symbol]
        affine = _directional(a, tangent) == 0
        if affine:
            depends_on_state = {sym for sym, t in tangent.items() if t != 0}
            for symbol in _dependency_cone(derivative.symbol, by_symbol):
                assignment = by_symbol.get(symbol)
                if assignment is None:
                    continue
                for piecewise in assignment.expr.atoms(sympy.Piecewise):
                    for _, condition in piecewise.args:
                        if getattr(condition, "free_symbols", set()) & depends_on_state:
                            affine = False
        result[state.name] = (tangent, a, affine)
    return result


def _affine_in_self(ode: ODE, remove_unused: bool = False) -> list[str]:
    """The states whose derivative is affine in the state itself, including
    those that do not depend on it at all (:math:`a_i = 0`), in ``ode.states``
    order."""
    return [name for name, (_, _, affine) in _affine_analysis(ode, remove_unused).items() if affine]


#: Components larger than this are only tested whole, not searched for a subset
MAX_SEARCHED_COMPONENT = 14

#: Random points at which a sum of derivatives is evaluated before it is simplified
NUMERIC_POINTS = 5
_NUMERIC_DIGITS = 30
#: A sum larger than this times the sum of its terms' magnitudes is not zero
_NUMERIC_TOLERANCE = 1e-12


class _Groups:
    """What the group tests need of one ODE: each state's derivative, tangent
    sweep and the states it reads."""

    def __init__(self, ode: ODE, remove_unused: bool) -> None:
        self.ode = ode
        self.assignments = ode.sorted_assignments(remove_unused=remove_unused)
        # Computed on demand: a check of given groups needs only their members'
        self._tangents: dict[str, dict[sympy.Symbol, sympy.Expr]] = {}
        self._symbol = {s.name: s.symbol for s in ode.states}
        self.derivative = {
            a.state.name: a for a in self.assignments if isinstance(a, atoms.StateDerivative)
        }
        self.order = {s.name: i for i, s in enumerate(ode.states)}
        self._samples: list[dict[str, sympy.Float]] | None = None

    def tangent(self, name: str) -> dict[sympy.Symbol, sympy.Expr]:
        if name not in self._tangents:
            self._tangents[name] = _tangent_sweep(self.assignments, self._symbol[name])
        return self._tangents[name]

    def depends(self, i: str, j: str) -> bool:
        """Whether the derivative of state ``i`` depends on state ``j``."""
        return self.tangent(j).get(self.derivative[i].symbol, 0) != 0

    def nonlinear_pairs(self, i: str, among: list[str]) -> set[frozenset[str]]:
        """The pairs {j, k} of ``among`` with a nonzero second derivative of f_i."""
        f = self.derivative[i].symbol
        pairs = set()
        for j in among:
            first = self.tangent(j).get(f, 0)
            if first == 0:
                continue
            for k in among:
                if _directional(first, self.tangent(k)) != 0:
                    pairs.add(frozenset((j, k)))
        return pairs

    def samples(self) -> list[dict[str, sympy.Float]]:
        """Every state's derivative at a few random points near the model's
        own values, in high precision. Points where the model cannot be
        evaluated to a finite real number (a division by zero, a logarithm of
        a negative number) are left out."""
        if self._samples is None:
            self._samples = []
            rng = random.Random(0)
            known = {a.symbol for a in self.assignments}
            base: dict[sympy.Symbol, typing.Any] = {
                s.symbol: s.value for s in (*self.ode.states, *self.ode.parameters)
            }
            free = sorted(
                {s for a in self.assignments for s in a.expr.free_symbols} - known, key=str
            )
            for _ in range(NUMERIC_POINTS):
                values: dict[sympy.Symbol, sympy.Expr] = {}
                for symbol in free:
                    try:
                        v = float(base.get(symbol, 1.0))
                    except TypeError:
                        v = 1.0
                    v = v * rng.uniform(0.8, 1.2) if v != 0 else rng.uniform(-1.0, 1.0)
                    values[symbol] = sympy.Float(v, _NUMERIC_DIGITS)
                try:
                    for a in self.assignments:
                        values[a.symbol] = a.expr.xreplace(values)
                except (TypeError, ValueError, ZeroDivisionError):
                    continue
                sample = {name: values[d.symbol] for name, d in self.derivative.items()}
                if all(v.is_real and v.is_finite for v in sample.values()):
                    self._samples.append(sample)
        return self._samples

    def clearly_nonzero(self, members: typing.Iterable[str]) -> bool:
        """Whether the derivatives of ``members`` clearly do not sum to zero:
        at one of the :meth:`samples`, their sum is far above rounding error."""
        members = list(members)
        for sample in self.samples():
            values = [sample[i] for i in members]
            total = abs(sympy.Add(*values))
            scale = sympy.Add(*(abs(v) for v in values))
            if total > _NUMERIC_TOLERANCE * scale:
                return True
        return False

    def sums_to_zero(self, members: typing.Iterable[str], simplify: bool = False) -> bool:
        """Whether the derivatives of ``members`` sum to zero. Without
        ``simplify`` only as written (expanded); with it also after inlining
        every intermediate and simplifying, unless the sum is
        :meth:`clearly_nonzero`. A sum too large to simplify does not count
        as zero."""
        members = list(members)
        total = sympy.Add(*(self.derivative[i].expr for i in members))
        if total == 0 or sympy.expand(total) == 0:
            return True
        if not simplify or self.clearly_nonzero(members):
            return False
        roots = {self.derivative[i].symbol for i in members}
        by_symbol = {a.symbol: a for a in self.assignments}
        cone: set[sympy.Symbol] = set()
        for root in roots:
            cone |= _dependency_cone(root, by_symbol)
        inlined: dict[sympy.Symbol, sympy.Expr] = {}
        for a in self.assignments:
            if a.symbol in cone:
                inlined[a.symbol] = a.expr.xreplace(inlined)
        total = sympy.Add(*(inlined[r] for r in roots))
        try:
            return sympy.simplify(total) == 0
        except RecursionError:
            logger.warning(
                f"The sum of the derivatives of {', '.join(members)} is too large to "
                "simplify, so it cannot be shown to be zero"
            )
            return False

    def components(self, states: typing.Iterable[str]) -> list[list[str]]:
        """Connected components of ``states``, joined where one reads the other."""
        remaining = set(states)
        result = []
        while remaining:
            stack = [min(remaining, key=self.order.__getitem__)]
            component = set(stack)
            while stack:
                i = stack.pop()
                for j in remaining - component:
                    if self.depends(i, j) or self.depends(j, i):
                        component.add(j)
                        stack.append(j)
            remaining -= component
            result.append(sorted(component, key=self.order.__getitem__))
        return result

    def is_group(self, members: list[str], nonlinear: dict[str, set[frozenset[str]]]) -> bool:
        inside = set(members)
        for i in members:
            if any(pair <= inside for pair in nonlinear[i]):
                return False
        return self.sums_to_zero(members, simplify=True)

    def split(self, members: list[str]) -> list[list[str]]:
        """A group split into its own components where each sums to zero on
        its own. The components that do not are kept together as one group:
        since the whole sums to zero, so do they."""
        groups = []
        together: list[str] = []
        for part in self.components(members):
            if self.sums_to_zero(part, simplify=True):
                if len(part) >= 2:
                    groups.append(part)
            else:
                together.extend(part)
        if together:
            groups.append(sorted(together, key=self.order.__getitem__))
        return groups

    def search(self, component: list[str]) -> list[list[str]]:
        """The groups within one component: the largest subset that is linear
        in itself and sums to zero, :meth:`split`, and then the same for what
        is left."""
        if len(component) < 2:
            return []
        nonlinear = {i: self.nonlinear_pairs(i, component) for i in component}
        if self.is_group(component, nonlinear):
            return [component]
        if len(component) > MAX_SEARCHED_COMPONENT:
            logger.warning(
                f"Not searching the {len(component)} states {', '.join(component)} for a "
                f"conservation group: only components of up to {MAX_SEARCHED_COMPONENT} "
                "states are searched. Give the groups by hand (conservation_groups, or "
                "--conservation-groups) to conserve any among them"
            )
            return []
        for size in range(len(component) - 1, 1, -1):
            for subset in itertools.combinations(component, size):
                members = list(subset)
                if not self.is_group(members, nonlinear):
                    continue
                groups = self.split(members)
                rest = [s for s in component if s not in subset]
                for part in self.components(rest):
                    groups.extend(self.search(part))
                return groups
        logger.debug("No conservation group in component", states=component)
        return []


def conservation_groups(ode: ODE, remove_unused: bool = False) -> list[list[str]]:
    r"""The conservation groups of the ODE, such as the states of a Markov chain.

    A conservation group is a set :math:`G` of at least two states whose
    derivatives sum to zero, :math:`\sum_{i \in G} f_i \equiv 0`, and are each
    linear in the states of :math:`G` (the coefficients may depend on anything
    else: other states, parameters, missing variables, time). The
    ``conservative_rush_larsen`` schemes conserve each group's sum exactly.

    The candidates are the states whose derivative is affine in the state
    itself (an absorbing state, whose derivative does not depend on itself,
    included). They are joined into components where one state's derivative
    depends on another's state. Each component that is linear in itself and
    sums to zero is a group; otherwise its largest subset that is (e.g. a
    chain without a gate that only reads it) is, and so on for the rest. A
    group is split into the parts that do not read each other where each part
    sums to zero on its own; parts that only cancel together stay one group.
    A component of more than ``MAX_SEARCHED_COMPONENT`` states is only tested
    whole, with a warning.

    Parameters
    ----------
    ode : gotranx.ode.ODE
        The ODE
    remove_unused : bool, optional
        Passed on to ``ode.sorted_assignments``, by default False

    Returns
    -------
    list[list[str]]
        The groups, each in ``ode.states`` order, ordered by their first state
    """
    groups = _Groups(ode, remove_unused)
    analysis = _affine_analysis(ode, remove_unused)
    groups._tangents.update((name, tangent) for name, (tangent, _, _) in analysis.items())
    candidates = [name for name, (_, _, affine) in analysis.items() if affine]
    found = []
    for component in groups.components(candidates):
        found.extend(groups.search(component))
    found.sort(key=lambda g: groups.order[g[0]])
    for group in found:
        logger.info(f"conservation group: {', '.join(group)}")
    return found


def check_conservation_groups(
    ode: ODE, groups: typing.Sequence[typing.Sequence[str]], remove_unused: bool = False
) -> list[list[str]]:
    """Check conservation groups given by hand, and return them normalized.

    Each group needs at least two states of the ODE, no state may be named
    twice, and the derivatives of each group must sum to zero. A group whose
    derivatives are not linear in its states is accepted with a warning: the
    schemes still conserve its sum, but the stability argument for them does
    not apply.

    Parameters
    ----------
    ode : gotranx.ode.ODE
        The ODE
    groups : Sequence[Sequence[str]]
        The groups, by state name
    remove_unused : bool, optional
        Passed on to ``ode.sorted_assignments``, by default False

    Returns
    -------
    list[list[str]]
        The groups, each in ``ode.states`` order, ordered by their first state

    Raises
    ------
    ValueError
        If a group has fewer than two states, names an unknown state, a state
        is named twice, or a group's derivatives do not sum to zero
    """
    info = _Groups(ode, remove_unused)
    seen: set[str] = set()
    result = []
    if isinstance(groups, str):
        raise ValueError(
            f"The conservation groups must be a list of groups, not the string {groups!r}"
        )
    for group in groups:
        if isinstance(group, str):
            raise ValueError(
                f"A conservation group must be a list of state names, not the string {group!r}"
            )
        names = list(group)
        if len(set(names)) < 2:
            raise ValueError(f"A conservation group has fewer than two states: {names}")
        for name in names:
            if name not in info.derivative:
                raise ValueError(f"Conservation group {names} names {name!r}, which is not a state")
            if name in seen:
                raise ValueError(f"State {name!r} is named twice in the conservation groups")
            seen.add(name)
        members = sorted(names, key=info.order.__getitem__)
        if not info.sums_to_zero(members, simplify=True):
            raise ValueError(f"The derivatives of conservation group {members} do not sum to zero")
        if any(any(p <= set(members) for p in info.nonlinear_pairs(i, members)) for i in members):
            logger.warning(
                f"The derivatives of conservation group {members} are not linear in its "
                "states; their sum is conserved, but the stability argument does not apply"
            )
        result.append(members)
    result.sort(key=lambda g: info.order[g[0]])
    for group in result:
        logger.info(f"conservation group: {', '.join(group)}")
    return result
