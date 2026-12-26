from __future__ import annotations
from typing import Any
from pathlib import Path

import typer

from ..codegen import CodeGenerator
from ..ode import ODE, in_subtree
from ..schemes import Scheme, get_scheme


def missing_values_increment_code(
    codegen: CodeGenerator,
    missing_values: dict[str, int] | None,
    missing_values_increment: bool,
) -> list[str]:
    """The code of `missing_values_increment` for the outputs in `missing_values`, if asked for."""
    if not missing_values_increment:
        return []
    if missing_values is None:
        raise ValueError(
            "missing_values_increment=True needs missing_values: the outputs to generate it for"
        )
    return [codegen.missing_values_increment(missing_values)]


def add_schemes(
    codegen: CodeGenerator,
    scheme: list[Scheme] | None = None,
    delta: float = 1e-8,
    stiff_states: list[str] | None = None,
    cse: bool = True,
    conservation_groups: list[list[str]] | None = None,
) -> list[str]:
    comp = []
    if scheme is not None:
        for s in scheme:
            kwargs: dict[str, Any] = {}
            if "rush_larsen" in s.value:
                kwargs["delta"] = delta
                kwargs["cse"] = cse
            if s.value.startswith("hybrid_rush_larsen"):
                kwargs["stiff_states"] = stiff_states
            if s.value.startswith("conservative_rush_larsen"):
                kwargs["conservation_groups"] = conservation_groups

            comp.append(codegen.scheme(get_scheme(s.value), **kwargs))
    return comp


def parse_conservation_groups(text: str | None) -> list[list[str]] | None:
    """Parse ``--conservation-groups``: ``;`` between groups, ``,`` within one."""
    if text is None:
        return None
    groups = [
        [name.strip() for name in group.split(",") if name.strip()] for group in text.split(";")
    ]
    return [group for group in groups if group]


def conservation_groups_option(config_data: dict[str, Any], text: str | None) -> Any:
    """The conservation groups: the configuration's ``conservation_groups``
    if it has one, otherwise ``--conservation-groups``. A string, in the
    configuration or on the command line, is parsed like the command-line
    option; a list of groups is passed on as it is, and checked later."""
    value = config_data.get("conservation_groups", text)
    if isinstance(value, str):
        return parse_conservation_groups(value)
    return value


def _toml_loads(text: str) -> dict[str, Any]:
    import tomllib

    return tomllib.loads(text)


def find_pyproject_toml_config(start: Path | None = None) -> Path | None:
    """The nearest `pyproject.toml` with a `[tool.gotranx]` table, searching from
    `start` (by default the current directory) up to the root of the file system.

    A `pyproject.toml` that cannot be parsed is returned too, so that
    `read_config` reports it rather than skipping it silently.
    """
    start = Path.cwd() if start is None else start
    for directory in (start, *start.parents):
        path = directory / "pyproject.toml"
        if not path.is_file():
            continue
        try:
            config = _toml_loads(path.read_text())
        except Exception:
            return path
        if "gotranx" in config.get("tool", {}):
            return path
    return None


def read_config(path: Path | None) -> dict[str, Any]:
    """Read the configuration file."""

    # If no path is given, try to find the pyproject.toml file
    if path is None:
        path = find_pyproject_toml_config()

    # Return empty dict if no path is found
    if path is None:
        return {}

    try:
        config = _toml_loads(Path(path).read_text())
    except Exception:
        typer.echo(f"Could not read configuration file {path}")
        return {}
    else:
        return config.get("tool", {}).get("gotranx", {})


def validate_cse(cse: Any) -> bool:
    """Reject a non-boolean `cse`, which can only reach here from a config file.

    `cse` used to name a strategy (`"joint"` / `"per_state"` / `"none"`).
    Every non-empty string is truthy, so a stale `cse = "none"` -- the
    spelling that used to ask for *no* CSE -- would otherwise silently turn
    CSE on, the exact opposite of what it says.
    """
    if not isinstance(cse, bool):
        raise typer.BadParameter(
            f"cse must be true or false, got {cse!r}. "
            "It was previously a strategy name; use true for the old "
            "'joint' or 'per_state', and false for the old 'none'.",
            param_hint="cse",
        )
    return cse


def validate_remove_singularities(remove_singularities: Any) -> bool:
    """Reject a non-boolean `remove_singularities`, which can only reach here
    from a config file -- where a string such as "false" is truthy and would
    silently do the opposite of what it says."""
    if not isinstance(remove_singularities, bool):
        raise typer.BadParameter(
            f"remove_singularities must be true or false, got {remove_singularities!r}",
            param_hint="remove_singularities",
        )
    return remove_singularities


def validate_no_potential(no_potential: Any) -> bool:
    """Reject a non-boolean `no_potential`, which can only reach here from a
    config file -- where a string such as "false" is truthy and would silently
    do the opposite of what it says."""
    if not isinstance(no_potential, bool):
        raise typer.BadParameter(
            f"no_potential must be true or false, got {no_potential!r}",
            param_hint="no_potential",
        )
    return no_potential


def validate_scheme(scheme: list[Scheme] | list[str]) -> list[Scheme]:
    lst = []
    for s in scheme:
        if isinstance(s, str):
            lst.append(Scheme(s))
        else:
            lst.append(s)
    return lst


def select_components(ode: ODE, remove: list[str] | None = None, keep: str | None = None) -> ODE:
    """The part of `ode` to generate code for: without the components in `remove`
    (`ode - ode.get_component(name)` for each), or only the component `keep`
    (`ode.get_component(keep).to_ode()`). Names the parts share become missing
    variables of the result. A name takes the components nested under it too: `ep`
    takes `ep.gate`."""
    if remove and keep is not None:
        raise typer.BadParameter("give --remove-component or --keep-component, not both")
    names = [c.name for c in ode.components]
    for name in [*(remove or []), *([keep] if keep is not None else [])]:
        if not any(in_subtree(n, name) for n in names):
            raise typer.BadParameter(
                f"no component {name!r} in {ode.name}; it has {', '.join(names)}",
                param_hint="--remove-component" if keep is None else "--keep-component",
            )
    if keep is not None:
        return ode.get_component(keep).to_ode()
    if not remove:
        return ode
    # `ode - component` is named "<ode> - <component>", which is not a valid default
    # model name (ode2cytozoo derives the struct name from it).
    name = f"{ode.name}_without_{'_'.join(remove)}"
    for comp in remove:
        if not any(in_subtree(c.name, comp) for c in ode.components):
            continue  # inside a subtree that an earlier name already removed
        ode = ode - ode.get_component(comp)
    return ODE(components=ode.components, t=ode.t, name=name, comments=ode.comments)


def resolve_groups_for(
    codegen: CodeGenerator,
    scheme: list[Scheme] | None,
    conservation_groups: list[list[str]] | None,
) -> tuple[list[list[str]] | None, str]:
    """For a list of schemes with a conservative one: the conservation groups,
    resolved once, and the module's list of them. Otherwise the given groups,
    unchanged, and no code."""
    if not any(s.value.startswith("conservative_rush_larsen") for s in scheme or []):
        return conservation_groups, ""
    from ..schemes import resolve_conservation_groups

    groups = resolve_conservation_groups(
        codegen.ode, conservation_groups, remove_unused=codegen.remove_unused
    )
    return groups, codegen.conservation_groups(groups)
