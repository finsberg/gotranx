from __future__ import annotations
from pathlib import Path
import logging
import structlog

from ..codegen.base import Shape
from ..codegen.ufl import UFLCodeGenerator
from ..codegen.python import get_formatter, Format
from ..load import load_ode
from ..schemes import Scheme
from ..ode import ODE

from .utils import add_schemes, missing_values_increment_code, resolve_groups_for

logger = structlog.get_logger()


def get_code(
    ode: ODE,
    scheme: list[Scheme] | None = None,
    format: Format = Format.black,
    remove_unused: bool = False,
    missing_values: dict[str, int] | None = None,
    missing_values_increment: bool = False,
    delta: float = 1e-8,
    stiff_states: list[str] | None = None,
    cse: bool = True,
    conservation_groups: list[list[str]] | None = None,
    shape: Shape = Shape.dynamic,
) -> str:
    """Generate the UFL code for the ODE"""
    codegen = UFLCodeGenerator(
        ode,
        format=Format.none,
        remove_unused=remove_unused,
        shape=shape,
    )
    formatter = get_formatter(format=format)
    if missing_values is not None:
        _missing_values = codegen.missing_values(missing_values)
    else:
        _missing_values = ""
    _increment = missing_values_increment_code(codegen, missing_values, missing_values_increment)

    groups, groups_code = resolve_groups_for(codegen, scheme, conservation_groups)
    comp = [
        codegen.imports(),
        codegen.parameter_index(),
        codegen.state_index(),
        codegen.monitor_index(),
        codegen.missing_index(),
        *([groups_code] if groups_code else []),
        codegen.initial_parameter_values(),
        codegen.initial_state_values(),
        codegen.rhs(),
        codegen.monitor_values(),
        _missing_values,
        *_increment,
    ] + add_schemes(
        codegen,
        scheme=scheme,
        delta=delta,
        stiff_states=stiff_states,
        cse=cse,
        conservation_groups=groups,
    )
    code = codegen._format("\n".join(comp))

    if format != Format.none:
        # Run the formatter only once
        logger.debug("Applying formatter", format=format)
        code = formatter(code)
    return code


def main(
    fname: Path,
    outname: Path | str | None = None,
    format: Format = Format.black,
    scheme: list[Scheme] | None = None,
    remove_unused: bool = False,
    remove_singularities: bool = True,
    verbose: bool = True,
    stiff_states: list[str] | None = None,
    cse: bool = True,
    conservation_groups: list[list[str]] | None = None,
    delta: float = 1e-8,
    suffix: str = ".py",
    shape: Shape = Shape.dynamic,
) -> None:
    loglevel = logging.DEBUG if verbose else logging.INFO
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(loglevel),
    )

    ode = load_ode(fname, remove_singularities=remove_singularities)

    code = get_code(
        ode,
        scheme=scheme,
        format=format,
        remove_unused=remove_unused,
        stiff_states=stiff_states,
        cse=cse,
        conservation_groups=conservation_groups,
        delta=delta,
        shape=shape,
    )
    out = fname if outname is None else Path(outname)
    out_name = out.with_suffix(suffix=suffix)
    out_name.write_text(code)
    logger.info(f"Wrote {out_name}")
