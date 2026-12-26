# Changelog

## Unreleased

### Added

- The schemes `conservative_rush_larsen` and `conservative_rush_larsen_2`: the
  `rush_larsen` and `rush_larsen_2` step, after which each conservation group
  (a set of states whose derivatives sum to zero and are linear in each other,
  such as the states of a Markov chain) is rescaled to its sum at the start of
  the step. The sum is conserved exactly at any time step, with the order and
  accuracy of the scheme it rescales (finsberg/gotranx#322). The other
  Rush-Larsen schemes step each chain state with its own exponential, so the
  sum drifts. `gotranx.linearization.conservation_groups(ode)` finds the
  groups, `--conservation-groups` (or `conservation_groups=` in `get_code`)
  gives them by hand, and the generated numpy, UFL and C code lists them as
  `conservation_groups`.
- `missing_values_increment`, generated next to `missing_values` with
  `get_code(..., missing_values=..., missing_values_increment=True)` (numpy,
  JAX, C, C++, CUDA and UFL). For a split model, it returns what a module
  applied over a step: an output that is linear in derivatives of the module's
  own states, such as `J = 0.07*dCaTRPN_dt`, becomes
  `0.07*(CaTRPN_new - CaTRPN_old)/dt`, so the module on the other side is sent
  exactly what this one moved (how much it removes depends on its own scheme,
  as in the unsplit model); an output without a derivative is its value at
  `(t + dt, states_new)`. Any other output raises a `ValueError`. The
  coefficients are evaluated at `t + dt`, so the increment is exact for
  coefficients that do not change over the step.
  `gotranx.increments.increment_expressions` gives the expressions. Opt-in: no
  existing function or scheme changes.

### Changed

- Python 3.12 or newer is now required; CI tests every Python version from 3.12
  that has not reached end of life.
- `get_scheme("rush_larsen")` (and the deprecated `forward_rush_larsen`) now
  returns the new automatic `rush_larsen` scheme instead of
  `hybrid_rush_larsen`, which without `stiff_states` was plain forward Euler.
  The new scheme detects the gating states itself and no longer accepts
  `stiff_states`; use `hybrid_rush_larsen` to pass an explicit list.
- A dot in a component name nests it under every prefix that ends before a
  dot: `"ep.gate"` is under `"ep"`, and `"a.b.c"` under `"a.b"` and `"a"`.
  `ODE.get_component("ep")` returns the atoms of `ep` and of every component
  nested under it, in a new `Component` when there is more than one, and
  `ode - component` removes the component and everything nested under it,
  matched by name rather than by equality. `rescale_time(components=...)` and
  `--keep-component`/`--remove-component` select the same way. A model without
  dots in its component names behaves as before.

### Changed — this changes generated code

Removable singularities are now guarded by default, in the right-hand side as
well as in the Rush-Larsen linearization. Every assignment with a removable
pole in a state variable -- a gate rate such as
`(V + 10)/(exp((V + 10)/10) - 1)`, or a GHK flux divided by `exp(vfrt) - 1` --
is rewritten in that state and wrapped in a `Piecewise` whose other branch is
a truncated Taylor series of order 3 over a small window around the pole.

This matters most for the linearization. Since 2.0.0 the Rush-Larsen schemes
differentiate through intermediates, which turns a removable pole into a
double pole: ToRORd's `d(dv_dt)/dv` was +30.1 at `v = -1e-9` and raised at
`v = 0`, against a true value near -0.0405, and every action potential
crosses `v = 0` twice. A positive linearization turns the exponential update
from decaying to growing.

**If you regenerate a model with such a pole, its output changes** -- including
`rhs`, for ToRORd_dyn_chloride and ORdmm_Land, whose GHK poles were not guarded
before. Pass `--no-remove-singularities` (or `remove_singularities=False` to
`load_ode`, or `remove_singularities = false` in the config file) to emit the
expressions exactly as written. `ode2cellml` never guards: it exports a model,
not code.

A pole inside a branch of a `Conditional` is guarded within that branch, and
the condition is kept. A branch is evaluated only where its condition holds,
so this is right wherever the condition changes. Such a pole used to be
dropped with a warning, because sympy expands a `Piecewise` branch by branch,
and a `Piecewise` of series is not the polynomial a guard needs. For a pole
outside a conditional, each conditional on the pole's variable is reduced to
its branch at the pole before expanding, when no condition changes within
the widest window (0.1); when one does, or depends on another state, the
pole is left alone.

`ode2cytozoo` now converts every parameter, and every missing variable, with
a helper emitted once per generated file instead of `TYPE(...)`:

```julia
@inline _cz_param(::Type{T}, v::Union{AbstractFloat, Integer}) where {T} = T(v)
@inline _cz_param(::Type{T}, v) where {T} = v
```

Each parameter line is now
`GNa = _cz_param(TYPE, resolve_parameter(parameters[1], _cz_overrides, Val(:GNa), _cz_x, t))`.
Plain numbers still become `TYPE`, so Float32 models still compute in Float32
without allocating. Anything else passes through, which fixes Rosenbrock
solvers (`Rodas5P()`) and parameter sensitivities on a model with a
time-dependent override: ForwardDiff hands the right-hand side a dual `t`, the
override returns a dual, and `Float64(dual)` threw. **If you regenerate a
model, every parameter line changes.** Models generated before keep working.
A state, parameter or intermediate named `_cz_param` is now rejected with
`ReservedName`. `ode2julia` output does not change.

Comparisons in `ode2cytozoo` output now go through `CytoZoo.primal`, so they
decide on plain values under ForwardDiff >= 1.0. ForwardDiff 1.0 orders duals
by value and then by partials, so `Dual(0.0, 1.0) > 0` is true: a guard such as
`Conditional(Gt(S, 0), A/S, 0)`, printed `(S > 0) ? A ./ S : TYPE(0.0)`, took
the 0/0 branch under automatic differentiation at a state where `S` is exactly
0. Contraction.jl's RDQ20MF, with 20 such guards, had an all-NaN Jacobian at its
resting state, and every solver that builds its Jacobian with ForwardDiff
(`FBDF()`, `Rodas5P()`) aborted at `t = 0`. Each operand that is not a
constant is now wrapped, `(CytoZoo.primal(S) > 0)`; a constant such as `0`,
`TYPE(1e-12)` or `pi` stays bare. This covers every comparison the backend
prints: the conditions of a `Conditional`, nested or joined with `And`/`Or`,
and `Min` and `Max`, which are printed as conditionals, in `rhs` and
`monitor_values` alike. `==`, `!=` and `Min`/`Max` at an exact tie also decide
on values only again, as under ForwardDiff < 1.0: ForwardDiff 1.x made
`Dual == x` require zero partials and picks a `Min`/`Max` tie by partials.
**If you regenerate a model with a comparison, those lines change, and the
module needs a CytoZoo.jl providing `primal`** (not yet released; the banner
says so). `ode2julia` output does not change.

### Fixed

- A trailing comment containing an apostrophe (or other text that pint cannot
  parse) no longer stops a `.ode` file from loading.
- Saving a model that mixes headerless and named expression blocks no longer
  moves the headerless block's expressions into the named component.
- Negative numbers are saved as written (`-84.624`, not `-1*84.624`), so
  save, load and save again is stable.
- A plain `.ode` file that uses `part.name`, `replace` or `+=`, which only glue
  files accept, now fails with `GlueOnlyConstruct`, and one with a statement
  `<word> name = ...` with `UnknownStatement`. Both say what is wrong, where
  lark's `UnexpectedToken` was raised before.
- Singularity removal could replace a pole that a model guards itself with
  the value of that guard, across a far wider window.
  `xB = Conditional(Gt(B, 1e-12), B_xB/B, 0)`, a mean strain over an
  occupancy, was emitted as `0` wherever `|B| < 0.1`, silently. Two checks let
  it through. The Taylor series about `B = 0` took the branch that holds just
  above it, the `0` below 1e-12, so the pole looked removable; the branch
  `B_xB/B` is now judged on its own (see above), and its pole is genuine. And
  the numeric spot check of the replacement ran only at the initial state,
  where `B_xB = 0` makes `B_xB/B` zero at every `B`; it is now repeated with
  every other state moved off its initial value. No bundled model's guards
  change.
- The command line needed black, which only the `formatters` extra installs:
  without `--config`, every `ode2*` command looked for `pyproject.toml` through
  `black.files.find_pyproject_toml`, so after a plain `pip install gotranx`,
  `gotranx ode2julia model.ode` failed with `ModuleNotFoundError: No module
  named 'black'`. gotranx now looks for the file itself: the nearest
  `pyproject.toml` with a `[tool.gotranx]` table, from the current directory
  up. Black's search stopped at the repository root, skipped a
  `pyproject.toml` without a `[tool.black]` table, and crashed on one it could
  not parse. A file that cannot be parsed is now reported, and the defaults
  are used.
- The C and Julia backends could not run a model with missing variables (an
  ODE with a component subtracted away, e.g. `ode - ode.get_component("x")`).
  `missing_index` was emitted as a second `monitor_index`: a redefinition in
  C, and in Julia a method that replaced the real one, so `monitor_index`
  returned -1 for every monitor. The functions declared a `missing_variables`
  argument but never read it, so their bodies used undefined names (a compile
  error in C, `UndefVarError` in Julia), and C declared it without a type.
  They now take `const double *__restrict missing_variables` in C, unpack it
  like the parameters, and emit `missing_index`. Code for a model without
  missing variables is unchanged.
- `import gotranx` imported myokit, and lxml with it, although only reading and
  writing CellML and `.mmt` files uses it. The functions in `gotranx.myokit`
  now import it when called, and raise `GotranxImportError` as before when it
  is missing. `import gotranx` loads about 160 fewer modules and takes about
  50 ms less (0.29 to 0.23 s in one environment); numpy is still imported, by
  sympy.
- black is now a dependency. `ode2py` formats its output with black by
  default, and without it wrote unformatted code, saying so only in a debug
  message. The `formatters` extra still lists it, so installing that extra
  works as before.
- The numpy and JAX backends printed a `Max` or `Min` that reached them (for
  instance from a CellML import) as `numpy.max(a, b)`, which takes `b` as an
  axis. They are printed as `numpy.maximum`/`numpy.minimum`.
- `ode2cellml` and `gotran_to_myokit` could not export `Min`, `Max`, or an
  `And`/`Or` of more than two conditions: myokit has no min or max, and its
  `And` and `Or` take exactly two operands. `Min` and `Max` are now exported as
  nested myokit `If` expressions, nested in each other or in a `Conditional` as
  well, and `And`/`Or` as nested binary ones.
- The UFL backend printed comparisons as Python operators, so any condition
  whose operands were both numbers -- for instance the Rush-Larsen
  zero-division guard `|dx_dt_linearized| > delta` when the linearized rate
  is a parameter passed as a float -- became a Python `bool`, which
  `ufl.conditional`, `ufl.And` and `ufl.Or` reject. Comparisons are now
  printed as `ufl.lt`, `ufl.gt`, `ufl.eq`, ..., which convert their operands to
  UFL first. This also makes `Eq` usable in the UFL backend: `==` on UFL
  expressions tests structural equality and returns a `bool` as well.
- The previous mechanism (`ODE.remove_singularities`, reachable only from
  Python) discarded every GHK pole as infinite, because it looked for poles in
  whatever intermediate the model author had named; replaced a pole by a
  constant, which differentiates to zero and left the linearization wrong;
  used `sympy.limit`, which returns 0 for float-coefficient gate rates such as
  `0.2*(V + 23)/(1 - exp(-0.04*(V + 23)))` where the true limit is 5; and
  tested for the pole with exact equality. It has been removed.
- `sympy.cse` in the Rush-Larsen schemes no longer hoists subexpressions out of
  `Piecewise` branches, where a hoisted temporary could be `nan` at exactly
  the value the branch exists to avoid.
- Removing singularities took time quadratic in the size of a model: finding
  the assignments that depend on a state swept every assignment to a fixed
  point, once per state, and evaluating default values converted every default
  in the model for each assignment. A model of 2000 states, each dividing by a
  sum of states, now loads in 3.0 s instead of 129 s. Generated code is
  unchanged.

### Added

- Model composition. `gotranx.compose(recipe)` builds one `ODE` from parts
  (`.ode` or `.cellml`) named in a TOML recipe and coupled by a glue file,
  which uses the `.ode` grammar plus `part.name`, `replace` and `+=` on a state
  derivative. Each part keeps its components, as `part.component`, so
  `get_component("ep")` takes the whole part. The recipe's optional
  `[components.<name>]` tables split the result with `ODE.split`, in which what
  moves keeps its place: `land.crossbridges` becomes `mechanics.crossbridges`.
  Also new: `ODE.split(name, inputs, outputs)`, `ODE.rename` (every rename it
  refuses is reported in one `RenameError`, a `ValueError`),
  `ODE.rescale_time`, and the command `gotranx compose RECIPE [-o OUT]`, which
  writes the model and prints what each part or split needs from the others.
  Like every other `.ode` file, the model it writes is not guarded against
  singularities: loading it guards them, once. See the how-to guide on
  composition.
- `gotranx.atoms.Comment(text, verbatim=True)`, a comment saved as one line,
  exactly as it is, where other comments are wrapped at 80 columns. A composed
  model's header, the recipe and the sha256 of every file read, is verbatim.
  Loading a saved model reads its comments back as ordinary ones.
- `ode2cytozoo --supertype NAME` and `--no-potential` (configuration keys
  `supertype` and `no_potential` under `[tool.gotranx.cytozoo]`), for models that
  are not cardiac cells, such as contraction models: the generated struct can
  subtype any CytoZoo abstract type, and a model without a transmembrane
  potential emits no `transmembrane_potential_index`. The defaults leave
  existing output unchanged.
- `gotranx.singularities`, and `--remove-singularities/--no-remove-singularities`
  on `ode2py`, `ode2c`, `ode2julia`, `ode2mtk`, `ode2ufl` and `ode2md`.
- `ode2cytozoo`, which emits a [CytoZoo](https://github.com/finsberg/CytoZoo.jl)
  cell-model adapter: the Julia backend's right-hand side plus a
  `<: AbstractCardiacCellModel` struct, symbol-keyed state and parameter index
  lookups that raise rather than returning `-1`, the monitor hooks, and a
  `SpatialContext` dispatch that resolves every parameter against per-cell
  spatial overrides. `--model-name` names the struct, `--v-name` names the
  state carrying the transmembrane potential, and `--config` reads
  `model_name`/`v_name` from `[tool.gotranx.cytozoo]`.

  **The generated code requires a CytoZoo version providing
  `resolve_parameter`, which is not yet released.** Every emitted parameter
  assignment calls it, so the module will not load against any CytoZoo
  currently on the registry; it needs a development checkout until a release
  carrying that function is tagged.
- `ode2cytozoo` supports models with missing variables, which before failed
  with a `MethodError` on the first call. They are appended to the parameter
  vector after the parameters, in `missing_index` order, so a CytoZoo
  `connect` edge supplies them by name, and `num_parameters` counts them. They
  start as `NaN`, so an input nothing is connected to makes the right-hand
  side `NaN` instead of silently reading 0. `rhs` and `monitor_values` receive
  them as a view of that trailing slice and convert them to the state's
  element type, as they do the parameters. Code for a model without missing
  variables is unchanged.
- `ode2cytozoo --remove-component NAME` (repeatable) and `--keep-component
  NAME` generate an adapter for part of a model, as `ode - ode.get_component(NAME)`
  and `ode.get_component(NAME).to_ode()` do in Python, so a split model no
  longer needs a script. By default, a model with components removed is
  named `<ode>_without_<components>`: `ode - component` is named
  `"<ode> - <component>"`, which is not a valid struct name.
- `Min` and `Max`, with any number of arguments. C prints them as
  `fmin`/`fmax`, UFL as `ufl.min_value`/`ufl.max_value`, numpy and JAX as
  `numpy.minimum`/`numpy.maximum`, Julia and ModelingToolkit as conditionals.
  Only the capitalised names are functions, like `Mod`, so `min` and `max` can
  still be variable names, as can names that start with `Min` or `Max`. **A
  variable named exactly `Min` or `Max` can no longer be used in an
  expression**: the model fails to parse.
- Second-order Rush-Larsen schemes `generalized_rush_larsen_2`, `rush_larsen_2`
  and `hybrid_rush_larsen_2`: a half step to a midpoint, then a full step with
  the linearization taken at the midpoint (Sundnes et al. 2009; Perego &
  Veneziani 2009). Unlike goss's `GRL2`, the full step uses
  `f(y*) + a*(y - y*)` and evaluates the model at `t + dt/2`, which is what
  makes it second order on stiff, time-dependent models.
- `rush_larsen`: the first-order Rush-Larsen scheme applied to the gating
  states, detected by the new `gotranx.linearization.gating_states`.
- Tutorial "Second-order Rush-Larsen schemes".

## 2.0.0

### Changed — this changes the numerics of generated code

`generalized_rush_larsen` and `hybrid_rush_larsen` now linearize on the true
diagonal of the Jacobian, `∂f_i/∂y_i`, differentiating through intermediate
expressions.

Previously the linearization was the derivative of the state derivative
*expression as written*. When a derivative was routed through an intermediate —
which is how essentially every cardiac model is written —
`sympy` correctly returned zero and the scheme silently emitted forward Euler
for that state. In practice this meant the exponential update reached the gating
variables only, and `generalized_rush_larsen` degenerated to the original 1978
Rush-Larsen method rather than the generalization of Sundnes et al. (2009) that
it cites.

`∂f_i/∂y_i` is a property of the right-hand side, not of how it is spelled, so
`I = g*(V - E); dV_dt = -I` and `dV_dt = -(g*(V - E))` now generate the same
scheme. They previously did not.

**If you regenerate an existing model, its numerics will change.** They will be
more accurate and considerably more stable — models with fast calcium buffering
could previously require a time step 20-40x smaller than the literature value —
but the output is not bit-identical to 1.8.0. There is no opt-out flag; pin
`gotranx==1.8.0` if you need to reproduce earlier output exactly.

Affected states in the bundled models, as a guide to the scale of the change:

| model | states linearized before | after |
|---|---|---|
| `ORdmm_Land` | 39/48 | 48/48 |
| `ToRORd_dyn_chloride` | 41/52 | 52/52 |
| `tentusscher_panfilov_2006_M_cell` | 13/19 | 19/19 |
| `beeler_reuter_1977` | 7/8 | 8/8 |
| `fitzhughnagumo` | 1/2 | 2/2 |
| `lorentz` | 3/3 | 3/3 (unchanged) |

### Fixed

- `hybrid_rush_larsen` applied its zero-derivative test after the stiff-state
  test and skipped the bookkeeping, so `--stiff-states V` produced forward Euler
  and then reported that `V` was "not found in the ODE". States that are present
  are now always reported as found, and an explicitly stiff state whose
  derivative is genuinely zero produces a warning instead.
- The diagnostic message read "where marked as stiff" and passed the state set
  as a `structlog` `extra=` key rather than formatting it into the message.

### Added

- `gotranx.linearization.diagonal_jacobian(ode, remove_unused=False)`, which
  returns `∂f_i/∂y_i` for every state by forward-mode automatic differentiation
  over the assignment graph.

### Notes for the generated code

Deep linearization makes the generated scheme measurably bigger and slower to
generate. Measured on `ToRORd_dyn_chloride`'s Python `generalized_rush_larsen`:

- Generated source: **1052 → 2754 lines**; zero-division guards **54 → 66**.
  A `d<state>_dt_linearized` local now appears for every state, alongside
  `_linearization_temp_<k>` CSE temporaries. Relevant if you post-process
  generated sources.
- Code generation time: **~3.6x slower** (0.79 s → 2.84 s; 0.59 s of that is
  the AD sweep and most of the rest is CSE). Fine for a one-off codegen step,
  but CI benchmarks that time code generation itself will notice.
- **Peak live temporaries on the plain-numpy backend.** CSE introduces named
  locals for every factored-out subexpression, and CPython keeps every local
  bound until the function returns (unlike C, Julia, and JAX-under-`jit`,
  which reuse buffers once a compiler's own liveness analysis says a value is
  dead). Measured: distinct locals in the generated ToRORd function go
  **595 → 1011** (+70%) once deep linearization's CSE'd temporaries are
  added. For vectorized use over many cells (see
  `docs/vectorized_computations.md`) that is a real memory increase, and
  `cse=False` below is the way out of it.
- **CSE can now be turned off.** Both `generalized_rush_larsen` and
  `hybrid_rush_larsen` take a `cse` parameter, default `True`, exposed on the
  CLI as `--cse` / `--no-cse` for `ode2py`, `ode2c`, `ode2julia` and
  `ode2ufl`, and as `cse` under `[tool.gotranx]` in `pyproject.toml`.

  `True` runs one `sympy.cse` across every state being linearized at once, so
  a subexpression shared *between* states is computed once. `False` performs
  no CSE at all: every `d<state>_dt_linearized` becomes one fully inlined
  expression, which emits no temporaries whatsoever — the option that avoids
  the memory cost described above — at the price of far more arithmetic.

  Measured operation count for the linearization block relative to the plain
  rhs, and number of temporaries:

  | model | `cse=True` ops / temps | `cse=False` ops / temps |
  |---|---|---|
  | `fitzhughnagumo` | 0.51x / 2 | 0.62x / 0 |
  | `lorentz` | 0.38x / 0 | 0.38x / 0 |
  | `beeler_reuter_1977` | 0.34x / 7 | 0.59x / 0 |
  | `tentusscher_panfilov_2006_M_cell` | 0.67x / 74 | 1.38x / 0 |
  | `ORdmm_Land` | 1.23x / 381 | 12.65x / 0 |
  | `ToRORd_dyn_chloride` | 1.08x / 430 | 9.43x / 0 |

  Note that 1.8.0 already ran CSE, but one pass per state rather than one
  across all of them. That per-state strategy was briefly kept as a third
  option and then dropped: it never saved more than 11% of the temporaries
  and always cost 18–31% more operations than a joint pass, so no preference
  selected it. If a future change starts emitting `del` for a temporary once
  it is dead — which nothing does today, in any backend — per-state becomes
  worth reconsidering, since a per-state temporary is provably dead at the
  end of that state's own update where a shared one may not be.

  If you diff generated output across gotranx versions: regenerating an
  existing model now produces different temporary names than 1.8.0 (the
  shared pool is `_linearization_temp_<k>`, not `_<derivative>_linearized_<k>`),
  and the different factoring reassociates floating-point operations, which
  can shift results at the ~1e-14 level.
