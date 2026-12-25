# Backends: command, generated API, how to call it

The code generators `ode2py`, `ode2c`, `ode2cpp`, `ode2cuda`, `ode2julia` and `ode2ufl` accept
`--scheme` (repeatable), `--remove-unused`, `--no-remove-singularities`, `-o/--outname` and
`-c/--config`. `ode2mtk` and `ode2cytozoo` generate no scheme (no `--scheme`), and `ode2md` has
neither `--remove-unused` nor `-c/--config`. Check the rest with `gotranx <command> --help`. The CLI
guide: https://finsberg.github.io/gotranx/docs/cli.html.

## Python (numpy) — `gotranx ode2py`

```bash
gotranx ode2py model.ode --scheme rush_larsen_2 -o model.py
```

Python API: `gotranx.cli.gotran2py.get_code(ode, scheme=[...], stiff_states=..., delta=..., cse=...,
format=..., missing_values=..., missing_values_increment=..., shape=...,
backend=...)` returns the source as a string (write it to a
file, or `exec` it into a dict). Singularity removal is chosen when loading, not here:
`gotranx.load_ode(path, remove_singularities=False)`.

The generated module contains:

| Name | What |
|---|---|
| `parameter`, `state`, `monitor` | dicts name → index |
| `parameter_index(name)`, `state_index(name)`, `monitor_index(name)` | index lookup (raises `KeyError` for unknown names) |
| `init_parameter_values(**values)`, `init_state_values(**values)` | default arrays, with overrides by name (unknown names raise `KeyError`) |
| `rhs(t, states, parameters)` | right-hand side — note: **`t` first** |
| `monitor_values(t, states, parameters)` | all intermediates (currents, active tension, …), index with `monitor_index` |
| `<scheme>(states, t, dt, parameters)` | one step — note: **`states` first** |
| `missing_values(...)` | only for split models: what the other half needs |
| `missing_values_increment(states_old, states_new, t, dt, parameters, missing_variables)` | only with `missing_values_increment=True`: `missing_values` as applied over the step (a flux `c*dX_dt` becomes `c*(X_new - X_old)/dt`; see [composition.md](composition.md)) |

Split models (see [composition.md](composition.md)) take the missing variables as an extra last
argument: `rhs(t, states, parameters, missing_variables)`,
`<scheme>(states, t, dt, parameters, missing_variables)`.

**Vectorized:** with the default `--shape dynamic`, `states` can be 1D `(num_states,)` or 2D
`(num_states, n_cells)` (state-major: one column per cell); parameters can be 1D (shared) or 2D.

```python
import numpy as np
import model

# names are the model's own: list them with [k for k in model.parameter if "stim" in k.lower()]
p = model.init_parameter_values(i_Stim_Amplitude=0.0)  # ToR-ORd's stimulus amplitude
y = model.init_state_values()
t, dt = 0.0, 0.05
for _ in range(int(1000 / dt)):
    y = model.rush_larsen_2(y, t, dt, p)
    t += dt
v = y[model.state_index("v")]
```

**numba:** generate with `--shape single` (the dynamic shape check is not numba-compatible), then
`numba.njit(model.rush_larsen_2)`. Example:
https://finsberg.github.io/gotranx/examples/run-python/main_numba.html (source:
[examples/run-python/main_numba.py](https://github.com/finsberg/gotranx/blob/main/examples/run-python/main_numba.py)).

**JAX:** `gotranx ode2py model.ode --backend jax ...`.

**Handing the module to a tissue or network solver:** see
[Handing the code to a downstream solver](#handing-the-code-to-a-downstream-solver) below.

## C — `gotranx ode2c`

```bash
gotranx ode2c model.ode --scheme rush_larsen_2 --to .h -o model.h
```

Functions: `init_parameter_values(double *parameters)`, `init_state_values(double *states)`,
`rhs(t, states, parameters, values)`, `monitor_values(t, states, parameters, values)`,
`<scheme>(states, t, dt, parameters, values)` (writes the new states into `values`), index lookups,
and globals `NUM_STATES`, `NUM_PARAMS`, `NUM_MONITORED`.

The header defines non-`static` globals and functions: **include it in exactly one translation
unit**, or linking fails with "multiple definition of `NUM_STATES`". For several translation units
use C++ (`ode2cpp`, everything `inline` in a namespace). Examples: single-cell program
[examples/c-single-cell](https://github.com/finsberg/gotranx/tree/main/examples/c-single-cell),
JIT-compiled Python extension
[examples/compile-c-extension](https://github.com/finsberg/gotranx/tree/main/examples/compile-c-extension).

## C++ — `gotranx ode2cpp`

```bash
gotranx ode2cpp model.ode --scheme rush_larsen_2 --namespace mymodel -o model.hpp
```

A C++17 header, everything `inline`/`constexpr` in a namespace (default: the ODE's name);
`--float-type float` for single precision. Example:
[examples/cpp-single-cell](https://github.com/finsberg/gotranx/tree/main/examples/cpp-single-cell).

## CUDA — `gotranx ode2cuda`

```bash
gotranx ode2cuda model.ode --scheme generalized_rush_larsen -o model.cuh
```

One kernel per function, one thread per cell, `n_cells` as the last argument, state-major layout
(`states[i * n_cells + cell]`), parameters shared by all cells. Only includable from `.cu` files
compiled with `nvcc`. With single precision (`--float-type float`) compare a few cells against
double precision (or the Python backend) before trusting it. Example:
[examples/cuda-cable](https://github.com/finsberg/gotranx/tree/main/examples/cuda-cable).

## Julia, ModelingToolkit, CytoZoo — `gotranx ode2julia`, `ode2mtk`, `ode2cytozoo`

```bash
gotranx ode2julia model.ode --scheme generalized_rush_larsen -o model.jl
gotranx ode2cytozoo model.ode --v-name V -o model_cz.jl
```

`ode2cytozoo` output needs a CytoZoo.jl version that provides `resolve_parameter` and
`CytoZoo.primal`, **not yet released** — use a development checkout (see the CLI guide).

## UFL — `gotranx ode2ufl`

UFL expressions for writing the ODE into a FEniCSx variational form (and differentiating it with
`ufl.diff`). UFL has no `floor`, `ceiling` or `Mod`: a model using them — including the periodic
stimulus of most CellML models — fails (currently with a `KeyError` from sympy). Remove the
periodic stimulus from the model first. Example:
https://finsberg.github.io/gotranx/examples/ufl_backend.html (source:
[examples/ufl_backend.py](https://github.com/finsberg/gotranx/blob/main/examples/ufl_backend.py)).

## Markdown — `gotranx ode2md`

```bash
gotranx ode2md model.ode -o model.md
```

Equations and parameter tables for documentation.

## Handing the code to a downstream solver

Whatever the solver is (fenicsx-beat, sknm, simcardemsx, another library, or the user's own code,
in Python or another language), settle these from its documentation or source, or ask the user,
before generating:

1. **Language and backend.** A Python solver takes the numpy module (numba with `--shape single` if
   it loops over cells in compiled code); a C, C++, CUDA or Julia solver takes that backend.
2. **Which function, which argument order.** Most solvers take the scheme function; does it call
   positionally (`states, t, dt, parameters`) or by keyword? A solver that integrates itself takes
   `rhs`, which has `t` first ([gotchas.md](gotchas.md)).
3. **Array layout.** The generated numpy code is state-major, `(num_states, n_cells)`; check
   whether the solver expects that, cell-major arrays, or one cell per call.
4. **Membrane potential.** The solver needs its index or name; look it up in the generated module
   (`model.state_index(...)`) and pass it explicitly, never rely on a default `v`
   ([models.md](models.md)).
5. **Stimulus.** If the solver stimulates the tissue, set the model's own stimulus amplitude to 0
   ([gotchas.md](gotchas.md)).
6. **Parameters and outputs.** Which parameters vary per cell or per run (arrays from
   `init_parameter_values`), and which monitored values the solver reads (`monitor_values`,
   `monitor_index`).
7. **Splitting and `dt`.** Godunov or Strang splitting, and the solver's `dt`: they drive the
   scheme choice ([schemes.md](schemes.md)).

Three solvers filled in, as examples. Their names are not checked against their releases here:
confirm them in the installed version (`inspect.signature`, its docs) or with its own skill.

- **fenicsx-beat** (Python, calls by keyword): `exec` the code from `get_code` into a dict (or
  import the generated file) and pass the scheme function as `fun=` to
  `beat.odesolver.DolfinODESolver`, with `init_states=`, `parameters=`, `num_states=` and
  `v_index=`; beat calls `fun(states=..., t=..., parameters=..., dt=...)`. beat also has a C
  backend that runs gotranx itself. More: the beat-simulation skill, or
  https://finsberg.github.io/fenicsx-beat.
- **sknm** (Python, cell networks, Godunov splitting): wraps a generated numpy module
  (`sknm.membrane.from_gotranx(module, v_name=...)`). More: the sknm-simulation skill, or
  https://github.com/ComputationalPhysiology/sknm.
- **simcardemsx** (Python, electromechanics): takes composed EP + contraction models, as split
  halves when the contraction part runs at the mechanics solver's quadrature points
  ([composition.md](composition.md)). More: the simcardemsx-simulation skill, or
  https://computationalphysiology.github.io/simcardemsx.
