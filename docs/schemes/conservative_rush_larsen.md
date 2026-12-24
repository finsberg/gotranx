---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Conservative Rush–Larsen

Many cell models describe an ion channel by a *Markov chain*: a set of states $C_1, C_2, \ldots, O, I$ whose occupancies are probabilities, with voltage-dependent rates between them. The occupancies sum to one, and the exact solution keeps them summing to one. The Rush–Larsen family of schemes does not. `conservative_rush_larsen` and `conservative_rush_larsen_2` do, exactly, at any time step, and keep the accuracy of {doc}`rush_larsen` and `rush_larsen_2`.

## Why the Rush–Larsen schemes drift

Take the smallest chain, two states exchanging probability at the rates $\alpha$ and $\beta$ ([gotranx#322](https://github.com/finsberg/gotranx/issues/322)):

```{math}
\frac{\mathrm{d} A}{\mathrm{d} t} = -\alpha A + \beta B, \qquad
\frac{\mathrm{d} B}{\mathrm{d} t} = \alpha A - \beta B.
```

The derivatives sum to zero, so $A + B$ is constant. Each state's derivative is affine in the state itself, so {doc}`rush_larsen` and {doc}`generalized_rush_larsen` treat both as gating variables and step each one with its own exponential. $A$ is updated with the factor $\varphi(-\alpha, \Delta t)$ and $B$ with $\varphi(-\beta, \Delta t)$, where $\varphi(a, h) = (e^{a h} - 1)/a$. The same flux therefore leaves $A$ at one rate and enters $B$ at another, and the sum changes in every step where $\alpha \ne \beta$:

```{code-cell} python
import numpy as np
import gotranx
from gotranx.schemes import Scheme

ode = gotranx.load.ode_from_string(
    """
    parameters(alpha=2.0, beta=0.1)
    states(A=1.0, B=0.0)
    dA_dt = -alpha*A + beta*B
    dB_dt = alpha*A - beta*B
    """
)
code = gotranx.cli.gotran2py.get_code(
    ode, scheme=[Scheme.rush_larsen, Scheme.conservative_rush_larsen]
)
model = {}
exec(code, model)

for scheme in ["rush_larsen", "conservative_rush_larsen"]:
    y, p = model["init_state_values"](), model["init_parameter_values"]()
    for n in range(10):
        y = model[scheme](y, n * 0.5, 0.5, p)
    print(f"{scheme:26s} A + B = {y.sum():.15f}")
```

In a cell model the rates depend on the membrane potential, so the drift does not cancel over a beat. With `rush_larsen_2` at $\Delta t = 0.05$ ms, the five states of ToR-ORd's $I_\mathrm{Kr}$ chain lose about 0.12 % of their probability per beat at a cycle length of 1000 ms, and after 200 beats they sum to 0.78.

## The scheme

A **conservation group** $G$ is a set of states whose derivatives sum to zero and are each linear in the states of $G$. The coefficients may depend on anything else: the membrane potential, other states, parameters. A Markov chain is one.

`conservative_rush_larsen` takes the step of {doc}`rush_larsen`. Call its result $\tilde y$. The scheme then rescales the states of each group to the group's sum at the start of the step:

```{math}
y_i^{n+1} = \tilde y_i \, \frac{\sum_{j \in G} y_j^n}{\sum_{j \in G} \tilde y_j}, \qquad i \in G,
```

where the factor is 1 if the denominator is 0. If the members differ in sign, the denominator can be round-off and the rescaling would wipe them out. These members get $\tilde y_i + |\tilde y_i| (\sum_G y^n_j - \sum_G \tilde y_j)/\sum_G |\tilde y_j|$ instead, which also conserves the sum and equals the rescaling when every member has the same sign. States outside every group keep $\tilde y$. `conservative_rush_larsen_2` does the same with the step of `rush_larsen_2`. Only the final result is rescaled, not the midpoint.

### Properties

- **Exact conservation.** The sum of every group is the same after the step as before it, at any time step, up to round-off.
- **The accuracy of Rush–Larsen.** The unscaled sum differs from the conserved one by the step's local error, so the factor is $1 + \mathcal{O}(\Delta t^2)$, and the order and the error of the scheme are those of `rush_larsen` (order 1) or `rush_larsen_2` (order 2).
- **Nonnegative and bounded states, order 1.** For a chain state, $f_i = a_{ii} y_i + b_i$ with $a_{ii} \le 0$ and $b_i = \sum_{j \ne i} a_{ij} y_j \ge 0$ when every $y_j \ge 0$. The Rush–Larsen update $y_i e^{a_{ii} \Delta t} + b_i \varphi(a_{ii}, \Delta t)$ is then nonnegative, and so is forward Euler's $y_i + \Delta t \, b_i$ for an absorbing state ($a_{ii} = 0$). The factor is positive, so the new states are nonnegative and, with their sum fixed, at most the group's sum. This holds at any time step, without freezing the rates.
- **Order 2.** The full step of `rush_larsen_2` uses the midpoint linearization $f_i^* + a_{ii}^* (y_i - y_i^*)$, which can be negative. That the states stay nonnegative is measured (on random chains, at time steps up to $10^3$ times the fastest time scale), not proven.
- **Cost.** Two sums and one division per group per step.

### Why not one shared rate

Stepping every state of a group with the same factor $\varphi(\bar a, \Delta t)$, for example with $\bar a$ the most negative $a_{ii}$ of the group, also conserves the sum exactly. It was tried first, and it is much less accurate. The whole group then moves with its fastest rate, so every slower transition is slowed by the factor $\Delta t\,|\bar a| / (1 - e^{\Delta t \bar a})$. On one ToR-ORd beat at $\Delta t = 0.05$ ms, the largest error in the $I_\mathrm{Kr}$ open probability (which peaks at 0.78) was 0.30, against 0.0087 for `rush_larsen`.

## Finding the groups

By default the schemes detect the groups with {py:func}`gotranx.linearization.conservation_groups`. The candidates are the states whose derivative is affine in the state itself; an absorbing state, whose derivative does not depend on itself, counts as one. Candidates are joined where one state's derivative depends on another state. In each component, the largest subset whose derivatives are linear in its own states and sum to zero is a group, and the rest of the component is searched in the same way. A gate that only reads the chain's open state is therefore left out of the chain's group. A sum that does not expand to zero is evaluated at a few random points near the model's values, and only simplified if it is zero at all of them. Components of more than 14 candidates are only tested whole. A warning says when a component was too large to search, and when no group was found, in which case the conservative schemes are the same as `rush_larsen` and `rush_larsen_2`. Each group is logged at info level, and the generated module lists them:

```{code-cell} python
print(gotranx.linearization.conservation_groups(ode))
print(model["conservation_groups"])
```

You can also give the groups yourself, from Python:

```python
gotranx.cli.gotran2py.get_code(
    ode, scheme=[Scheme.conservative_rush_larsen_2], conservation_groups=[["A", "B"]]
)
```

or from the command line, with `;` between groups and `,` within a group:

```shell
gotranx ode2py model.ode --scheme conservative_rush_larsen_2 --conservation-groups "C1,C2,C3,I,O" -o model.py
```

or in the [configuration](../config.md), as `conservation_groups = [["C1", "C2", "C3", "I", "O"]]` (or the same string as on the command line) under `[tool.gotranx]`.

A group you give is checked: it needs at least two states of the model, a state may be named only once, and the derivatives must sum to zero. A group whose derivatives are not linear in its states is accepted with a warning; its sum is still conserved, but the positivity argument above does not apply.

## When to use them

Use the conservative schemes for any model with a Markov chain, in place of `rush_larsen` and `rush_larsen_2`. Paced for 200 beats at a cycle length of 1000 ms and $\Delta t = 0.05$ ms, ToR-ORd under `conservative_rush_larsen_2` kept its $I_\mathrm{Kr}$ chain's sum at 1 and its APD90 within 0.2 ms of a $\Delta t = 0.001$ ms reference on every beat, at the same cost per step as `rush_larsen_2`, which ended at a sum of 0.78 and 56 ms off. Without a group they generate the same step as those two. The numpy, C and UFL code generators support them.
